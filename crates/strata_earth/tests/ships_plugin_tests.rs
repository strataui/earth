#![cfg(feature = "ships")]

use std::path::{Path, PathBuf};

use strata_earth::{
    offset_geodetic_enu_m, parse_glb_mesh, parse_glb_submeshes, EarthCamera,
    EarthDefaultTileSource, EarthInput, EarthPlugin, EarthViewport, EarthWorld,
    EarthWorldSyncContext, Geodetic, ShipModelAsset, ShipModelQuality, ShipSeaClass, ShipsConfig,
    ShipsPlugin, SurfaceDistanceField,
};

fn workspace_example_ships_dir() -> Option<PathBuf> {
    let dir =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/earth_preview/assets/ships");
    if dir.join("high").is_dir() && dir.join("low").is_dir() {
        Some(dir)
    } else {
        None
    }
}

/// Builds a minimal valid glTF 2.0 `.glb` triangle mesh with an arbitrary horizontal length
/// (used as a standalone fallback if running outside the monorepo workspace, e.g. `cargo package`).
fn synthetic_valid_glb(scale: f32) -> Vec<u8> {
    let positions: [[f32; 3]; 3] = [
        [0.0, 0.0, -0.5 * scale],
        [-0.2 * scale, 0.0, 0.5 * scale],
        [0.2 * scale, 0.0, 0.5 * scale],
    ];
    let normals: [[f32; 3]; 3] = [[0.0, 1.0, 0.0]; 3];
    let uvs: [[f32; 2]; 3] = [[0.5, 0.0], [0.0, 1.0], [1.0, 1.0]];
    let indices: [u16; 3] = [0, 1, 2];

    let mut bin = Vec::new();
    for p in positions {
        for c in p {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    let pos_len = bin.len();
    for n in normals {
        for c in n {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    let norm_offset = pos_len;
    let norm_len = bin.len() - norm_offset;
    for uv in uvs {
        for c in uv {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    let uv_offset = norm_offset + norm_len;
    let uv_len = bin.len() - uv_offset;
    for i in indices {
        bin.extend_from_slice(&i.to_le_bytes());
    }
    let idx_offset = uv_offset + uv_len;
    let idx_len = bin.len() - idx_offset;
    while bin.len() % 4 != 0 {
        bin.push(0);
    }

    let json = format!(
        r#"{{"asset":{{"version":"2.0"}},"scene":0,"scenes":[{{"nodes":[0]}}],"nodes":[{{"mesh":0}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2}},"indices":3}}]}}],"buffers":[{{"byteLength":{bin_len}}}],"bufferViews":[{{"buffer":0,"byteOffset":0,"byteLength":{pos_len}}},{{"buffer":0,"byteOffset":{norm_offset},"byteLength":{norm_len}}},{{"buffer":0,"byteOffset":{uv_offset},"byteLength":{uv_len}}},{{"buffer":0,"byteOffset":{idx_offset},"byteLength":{idx_len}}}],"accessors":[{{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[{min_x},0.0,{min_z}],"max":[{max_x},0.0,{max_z}]}},{{"bufferView":1,"componentType":5126,"count":3,"type":"VEC3"}},{{"bufferView":2,"componentType":5126,"count":3,"type":"VEC2"}},{{"bufferView":3,"componentType":5123,"count":3,"type":"SCALAR"}}]}}"#,
        bin_len = bin.len(),
        pos_len = pos_len,
        norm_offset = norm_offset,
        norm_len = norm_len,
        uv_offset = uv_offset,
        uv_len = uv_len,
        idx_offset = idx_offset,
        idx_len = idx_len,
        min_x = -0.2 * scale,
        max_x = 0.2 * scale,
        min_z = -0.5 * scale,
        max_z = 0.5 * scale,
    );
    let mut json_bytes = json.into_bytes();
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut glb = Vec::with_capacity(total_len);
    glb.extend_from_slice(b"glTF");
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&(total_len as u32).to_le_bytes());
    glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    glb.extend_from_slice(&json_bytes);
    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x004E_4942u32.to_le_bytes());
    glb.extend_from_slice(&bin);
    glb
}

fn load_test_ship_models() -> Vec<ShipModelAsset> {
    if let Some(dir) = workspace_example_ships_dir() {
        vec![
            ShipModelAsset::from_glb_file("sailboat", dir.join("high/sailboat.glb"))
                .expect("load high sailboat")
                .with_low_res_glb_file(dir.join("low/sailboat.glb"))
                .expect("load low sailboat")
                .with_sea_class(ShipSeaClass::Coastal)
                .with_target_length_m(14.0)
                .with_draft_offset_m(-0.9)
                .with_speed_range_mps(1.1, 1.9)
                .with_land_fade_band(250.0, 450.0)
                .with_spawn_weight(1.4),
            ShipModelAsset::from_glb_file("yacht", dir.join("high/yacht.glb"))
                .expect("load high yacht")
                .with_low_res_glb_file(dir.join("low/yacht.glb"))
                .expect("load low yacht")
                .with_sea_class(ShipSeaClass::Coastal)
                .with_target_length_m(26.0)
                .with_draft_offset_m(-1.1)
                .with_speed_range_mps(1.4, 2.3)
                .with_land_fade_band(280.0, 480.0)
                .with_spawn_weight(1.1),
            ShipModelAsset::from_glb_file("yacht_i", dir.join("high/yacht_i.glb"))
                .expect("load high yacht_i")
                .with_low_res_glb_file(dir.join("low/yacht_i.glb"))
                .expect("load low yacht_i")
                .with_sea_class(ShipSeaClass::Coastal)
                .with_target_length_m(44.0)
                .with_draft_offset_m(-1.5)
                .with_speed_range_mps(1.6, 2.6)
                .with_land_fade_band(300.0, 520.0)
                .with_spawn_weight(0.9),
            ShipModelAsset::from_glb_file("cargo_ship", dir.join("high/cargo_ship.glb"))
                .expect("load high cargo_ship")
                .with_low_res_glb_file(dir.join("low/cargo_ship.glb"))
                .expect("load low cargo_ship")
                .with_sea_class(ShipSeaClass::OpenSea)
                .with_target_length_m(165.0)
                .with_draft_offset_m(-4.2)
                .with_speed_range_mps(2.0, 3.1)
                .with_land_fade_band(900.0, 1_700.0)
                .with_max_global_land_mask(0.25)
                .with_spawn_weight(1.2),
            ShipModelAsset::from_glb_file("container_ship", dir.join("high/container_ship.glb"))
                .expect("load high container_ship")
                .with_low_res_glb_file(dir.join("low/container_ship.glb"))
                .expect("load low container_ship")
                .with_sea_class(ShipSeaClass::OpenSea)
                .with_target_length_m(295.0)
                .with_draft_offset_m(-7.5)
                .with_speed_range_mps(2.2, 3.5)
                .with_land_fade_band(1_400.0, 2_200.0)
                .with_max_global_land_mask(0.25)
                .with_spawn_weight(1.0),
        ]
    } else {
        vec![
            ShipModelAsset::coastal_preset("sailboat", synthetic_valid_glb(1.0))
                .with_low_res_glb_bytes(synthetic_valid_glb(0.99))
                .with_target_length_m(14.0)
                .with_land_fade_band(250.0, 450.0),
            ShipModelAsset::coastal_preset("yacht", synthetic_valid_glb(1.0))
                .with_low_res_glb_bytes(synthetic_valid_glb(0.99))
                .with_target_length_m(26.0)
                .with_land_fade_band(280.0, 480.0),
            ShipModelAsset::open_sea_preset("cargo_ship", synthetic_valid_glb(1.0))
                .with_low_res_glb_bytes(synthetic_valid_glb(0.99))
                .with_target_length_m(165.0)
                .with_land_fade_band(900.0, 1_700.0)
                .with_max_global_land_mask(0.25),
            ShipModelAsset::open_sea_preset("container_ship", synthetic_valid_glb(1.0))
                .with_low_res_glb_bytes(synthetic_valid_glb(0.99))
                .with_target_length_m(295.0)
                .with_land_fade_band(1_400.0, 2_200.0)
                .with_max_global_land_mask(0.25),
        ]
    }
}

fn make_coastal_open_ocean_field(center: Geodetic, half_span_m: f32) -> SurfaceDistanceField {
    // 128x128 grid: western 16 columns are coastline land, remaining 112 columns are open ocean.
    let w = 128usize;
    let h = 128usize;
    let mut water = vec![1.0f32; w * h];
    for y in 0..h {
        for x in 0..16 {
            water[y * w + x] = 0.0;
        }
    }
    SurfaceDistanceField::from_water_mask(center, half_span_m, w, h, &water)
}

fn make_input_at(focus: Geodetic, altitude_m: f64) -> EarthInput {
    let mut input = EarthInput::globe();
    input.camera = EarthCamera {
        focus,
        eye_offset_m: [0.0, -altitude_m * 0.4, altitude_m],
        aim_offset_m: [0.0, 0.0, 0.0],
        fov_y_deg: 45.0,
        ..input.camera
    };
    input
}

#[test]
fn all_example_ship_glbs_high_and_low_parse_cleanly_with_textures() {
    let Some(dir) = workspace_example_ships_dir() else {
        // Standalone crate package verification runs outside the monorepo root.
        return;
    };

    for name in [
        "sailboat",
        "yacht",
        "yacht_i",
        "cargo_ship",
        "container_ship",
    ] {
        let high_bytes = std::fs::read(dir.join("high").join(format!("{name}.glb")))
            .unwrap_or_else(|e| panic!("missing high/{name}.glb: {e}"));
        let low_bytes = std::fs::read(dir.join("low").join(format!("{name}.glb")))
            .unwrap_or_else(|e| panic!("missing low/{name}.glb: {e}"));

        assert!(
            low_bytes.len() < high_bytes.len(),
            "{name}: low GLB ({} B) must be smaller than high GLB ({} B)",
            low_bytes.len(),
            high_bytes.len()
        );

        for (tier, bytes) in [("high", &high_bytes), ("low", &low_bytes)] {
            let mesh = parse_glb_mesh(bytes)
                .unwrap_or_else(|e| panic!("parse_glb_mesh failed for {tier}/{name}.glb: {e}"));
            assert!(
                !mesh.positions.is_empty(),
                "{tier}/{name}.glb empty positions"
            );
            assert!(!mesh.indices.is_empty(), "{tier}/{name}.glb empty indices");
            assert_eq!(mesh.positions.len(), mesh.normals.len());
            assert_eq!(mesh.positions.len(), mesh.uvs.len());

            let tex = mesh
                .albedo_texture
                .as_ref()
                .unwrap_or_else(|| panic!("{tier}/{name}.glb missing embedded albedo texture"));
            assert!(
                tex.width >= 512 && tex.height >= 512,
                "{tier}/{name}.glb texture too small: {}x{}",
                tex.width,
                tex.height
            );
            if tier == "high" {
                assert!(
                    tex.width >= 2048 || tex.height >= 2048,
                    "high/{name}.glb expected 2K albedo texture, got {}x{}",
                    tex.width,
                    tex.height
                );
            }

            let submeshes = parse_glb_submeshes(bytes).unwrap_or_else(|e| {
                panic!("parse_glb_submeshes failed for {tier}/{name}.glb: {e}")
            });
            assert!(
                !submeshes.is_empty(),
                "{tier}/{name}.glb expected >= 1 submesh"
            );

            // Verify canonical unit horizontal normalization & base Z=0 grounding.
            let mut min_x = f32::INFINITY;
            let mut max_x = f32::NEG_INFINITY;
            let mut min_y = f32::INFINITY;
            let mut max_y = f32::NEG_INFINITY;
            let mut min_z = f32::INFINITY;
            for p in &mesh.positions {
                min_x = min_x.min(p[0]);
                max_x = max_x.max(p[0]);
                min_y = min_y.min(p[1]);
                max_y = max_y.max(p[1]);
                min_z = min_z.min(p[2]);
            }
            let horiz = (max_x - min_x).max(max_y - min_y);
            assert!(
                (horiz - 1.0).abs() < 0.08,
                "{tier}/{name}.glb expected unit horizontal span ~1.0, got {horiz:.3}"
            );
            assert!(
                min_z.abs() < 0.05,
                "{tier}/{name}.glb expected base grounded near Z=0, got min_z={min_z:.4}"
            );
        }
    }
}

#[test]
fn ships_plugin_deterministic_zoom_cycle_land_clearance_and_slow_motion() {
    // Mid-Pacific synthetic coastline: global Natural Earth mask == 0.0 everywhere here.
    let center = Geodetic::new(0.0, -150.0, 0.0);
    let field = make_coastal_open_ocean_field(center, 7_000.0);
    let mut world = EarthWorld::new();
    let cfg = ShipsConfig {
        coastal_spawn_probability: 0.85,
        open_sea_spawn_probability: 0.90,
        max_active_ships: 64,
        ..ShipsConfig::default()
    };
    let mut plugin = ShipsPlugin::new(load_test_ship_models(), cfg);

    // 1. Low-altitude sync at t = 100.0 s spawns both Coastal and OpenSea ships safely offshore.
    let low_input = make_input_at(center, 3_500.0);
    let low_ll = low_input.low_level_state();
    let mut ctx = EarthWorldSyncContext {
        input: &low_input,
        low_level: low_ll,
        altitude_m: 3_500.0,
        dt_s: 0.0,
        sim_time_s: 100.0,
        is_dragging: false,
        camera_eye_geo: low_input.camera.eye_pose_ecef(None).0,
        camera_eye_ecef: low_input.camera.eye_pose_ecef(None).1,
        camera_forward_ecef: low_input.camera.eye_pose_ecef(None).2,
        camera_right_ecef: low_input.camera.eye_pose_ecef(None).3,
        camera_up_ecef: low_input.camera.eye_pose_ecef(None).4,
        surface_field: Some(&field),
        world: &mut world,
    };
    assert!(plugin.on_world_sync(&mut ctx));
    let snap_t100 = plugin.active_ships_snapshot();
    assert!(
        !snap_t100.is_empty(),
        "expected ships to spawn over open coastal ocean"
    );
    assert!(
        snap_t100
            .iter()
            .any(|s| s.sea_class == ShipSeaClass::Coastal),
        "expected coastal craft (sailboat/yacht) to spawn"
    );
    assert!(
        snap_t100
            .iter()
            .any(|s| s.sea_class == ShipSeaClass::OpenSea),
        "expected open-sea ships (cargo/container) to spawn in wide open ocean"
    );
    for ship in &snap_t100 {
        let model = plugin
            .models()
            .iter()
            .find(|m| m.name == ship.model_name)
            .expect("ship model lookup");
        let dist = ship
            .distance_to_land_m
            .expect("coastal field has land so distance must be Some");
        assert!(
            dist >= model.land_cutoff_m,
            "ship {} spawned closer than land_cutoff_m ({dist} < {})",
            ship.model_name,
            model.land_cutoff_m
        );
        assert!(ship.alpha > 0.015 && ship.alpha <= 1.0);
    }

    // 2. Advance 25 seconds -> ships move slowly (realistic 1..4 m/s drift).
    let mut ctx2 = EarthWorldSyncContext {
        input: &low_input,
        low_level: low_ll,
        altitude_m: 3_500.0,
        dt_s: 0.0,
        sim_time_s: 125.0,
        is_dragging: false,
        camera_eye_geo: low_input.camera.eye_pose_ecef(None).0,
        camera_eye_ecef: low_input.camera.eye_pose_ecef(None).1,
        camera_forward_ecef: low_input.camera.eye_pose_ecef(None).2,
        camera_right_ecef: low_input.camera.eye_pose_ecef(None).3,
        camera_up_ecef: low_input.camera.eye_pose_ecef(None).4,
        surface_field: Some(&field),
        world: &mut world,
    };
    assert!(plugin.on_world_sync(&mut ctx2));
    let snap_t125 = plugin.active_ships_snapshot();
    let mut moved_any = false;
    for s1 in &snap_t100 {
        if let Some(s2) = snap_t125.iter().find(|x| x.id == s1.id) {
            let d = strata_earth::geodetic_distance_m(s1.position, s2.position);
            assert!(
                (15.0..=120.0).contains(&d),
                "ship {} expected slow 25s displacement in 15..120m, got {d:.2}m",
                s1.model_name
            );
            moved_any = true;
        }
    }
    assert!(moved_any, "expected active ships to cruise slowly over 25s");

    // 3. Zoom out to 80 km -> all ship instances despawn cleanly while pinned GPU meshes persist!
    let meshes_before_zoom_out = world.mesh_count();
    assert!(meshes_before_zoom_out > 0);
    let high_input = make_input_at(center, 80_000.0);
    let high_ll = high_input.low_level_state();
    let mut ctx_out = EarthWorldSyncContext {
        input: &high_input,
        low_level: high_ll,
        altitude_m: 80_000.0,
        dt_s: 0.0,
        sim_time_s: 125.0,
        is_dragging: false,
        camera_eye_geo: high_input.camera.eye_pose_ecef(None).0,
        camera_eye_ecef: high_input.camera.eye_pose_ecef(None).1,
        camera_forward_ecef: high_input.camera.eye_pose_ecef(None).2,
        camera_right_ecef: high_input.camera.eye_pose_ecef(None).3,
        camera_up_ecef: high_input.camera.eye_pose_ecef(None).4,
        surface_field: Some(&field),
        world: &mut world,
    };
    assert!(plugin.on_world_sync(&mut ctx_out));
    assert_eq!(plugin.active_ship_count(), 0);
    assert!(world.is_empty(), "all ship instances must despawn at orbit");
    assert_eq!(
        world.mesh_count(),
        meshes_before_zoom_out,
        "pinned GLB meshes must stay cached across zoom-out despawn"
    );

    // 4. Zoom back in at the exact same sim_time_s = 125.0 -> 100% deterministic respawn!
    let mut ctx_back = EarthWorldSyncContext {
        input: &low_input,
        low_level: low_ll,
        altitude_m: 3_500.0,
        dt_s: 0.0,
        sim_time_s: 125.0,
        is_dragging: false,
        camera_eye_geo: low_input.camera.eye_pose_ecef(None).0,
        camera_eye_ecef: low_input.camera.eye_pose_ecef(None).1,
        camera_forward_ecef: low_input.camera.eye_pose_ecef(None).2,
        camera_right_ecef: low_input.camera.eye_pose_ecef(None).3,
        camera_up_ecef: low_input.camera.eye_pose_ecef(None).4,
        surface_field: Some(&field),
        world: &mut world,
    };
    assert!(plugin.on_world_sync(&mut ctx_back));
    let snap_respawned = plugin.active_ships_snapshot();
    assert_eq!(
        snap_t125, snap_respawned,
        "zoom-out -> zoom-in respawn must reproduce identical deterministic ship IDs, poses, headings, and alpha"
    );
}

#[test]
fn ships_plugin_live_quality_switch_preserves_determinism_and_swaps_meshes() {
    let center = Geodetic::new(0.0, -150.0, 0.0);
    let field = make_coastal_open_ocean_field(center, 6_000.0);
    let mut world = EarthWorld::new();
    let cfg = ShipsConfig {
        coastal_spawn_probability: 0.90,
        open_sea_spawn_probability: 0.90,
        lod_3d_high_max_m: 1_800.0,
        lod_3d_low_max_m: 1_800.0,
        lod_impostor_max_m: 1_800.0,
        ..ShipsConfig::default()
    };
    let mut plugin = ShipsPlugin::new(load_test_ship_models(), cfg);
    let input = make_input_at(center, 750.0);
    let ll = input.low_level_state();

    {
        let mut ctx = EarthWorldSyncContext {
            input: &input,
            low_level: ll,
            altitude_m: 750.0,
            dt_s: 0.0,
            sim_time_s: 42.0,
            is_dragging: false,
            camera_eye_geo: input.camera.eye_pose_ecef(None).0,
            camera_eye_ecef: input.camera.eye_pose_ecef(None).1,
            camera_forward_ecef: input.camera.eye_pose_ecef(None).2,
            camera_right_ecef: input.camera.eye_pose_ecef(None).3,
            camera_up_ecef: input.camera.eye_pose_ecef(None).4,
            surface_field: Some(&field),
            world: &mut world,
        };
        assert!(plugin.on_world_sync(&mut ctx));
    }
    let high_snap = plugin.active_ships_snapshot();
    assert!(!high_snap.is_empty());
    assert!(high_snap
        .iter()
        .all(|s| s.quality == ShipModelQuality::High));
    let meshes_high = world.mesh_count();

    // Switch live to Low quality: identical IDs & poses, new distinct Low-tier meshes registered.
    plugin.set_quality(ShipModelQuality::Low);
    {
        let mut ctx = EarthWorldSyncContext {
            input: &input,
            low_level: ll,
            altitude_m: 750.0,
            dt_s: 0.0,
            sim_time_s: 42.0,
            is_dragging: false,
            camera_eye_geo: input.camera.eye_pose_ecef(None).0,
            camera_eye_ecef: input.camera.eye_pose_ecef(None).1,
            camera_forward_ecef: input.camera.eye_pose_ecef(None).2,
            camera_right_ecef: input.camera.eye_pose_ecef(None).3,
            camera_up_ecef: input.camera.eye_pose_ecef(None).4,
            surface_field: Some(&field),
            world: &mut world,
        };
        assert!(plugin.on_world_sync(&mut ctx));
    }
    let low_snap = plugin.active_ships_snapshot();
    assert_eq!(high_snap.len(), low_snap.len());
    assert!(low_snap.iter().all(|s| s.quality == ShipModelQuality::Low));
    assert!(
        world.mesh_count() > meshes_high,
        "switching to Low quality with distinct low-res GLBs must register Low-tier meshes"
    );
    for (h, l) in high_snap.iter().zip(low_snap.iter()) {
        assert_eq!(h.id, l.id);
        assert_eq!(h.model_name, l.model_name);
        assert_eq!(h.position, l.position);
        assert_eq!(h.heading_deg, l.heading_deg);
    }
}

#[test]
fn open_sea_ships_never_spawn_in_inland_waters() {
    // Deep inland Kansas with a synthetic local water body (simulating a lake/reservoir).
    let inland = Geodetic::new(39.0, -98.0, 0.0);
    let field =
        SurfaceDistanceField::from_water_mask(inland, 6_000.0, 64, 64, &vec![1.0f32; 64 * 64]);
    let mut world = EarthWorld::new();
    let mut plugin = ShipsPlugin::new(
        load_test_ship_models(),
        ShipsConfig {
            coastal_spawn_probability: 1.0,
            open_sea_spawn_probability: 1.0,
            ..ShipsConfig::default()
        },
    );
    let input = make_input_at(inland, 3_500.0);
    let ll = input.low_level_state();
    let mut ctx = EarthWorldSyncContext {
        input: &input,
        low_level: ll,
        altitude_m: 3_500.0,
        dt_s: 0.0,
        sim_time_s: 10.0,
        is_dragging: false,
        camera_eye_geo: input.camera.eye_pose_ecef(None).0,
        camera_eye_ecef: input.camera.eye_pose_ecef(None).1,
        camera_forward_ecef: input.camera.eye_pose_ecef(None).2,
        camera_right_ecef: input.camera.eye_pose_ecef(None).3,
        camera_up_ecef: input.camera.eye_pose_ecef(None).4,
        surface_field: Some(&field),
        world: &mut world,
    };
    let _ = plugin.on_world_sync(&mut ctx);
    let snap = plugin.active_ships_snapshot();
    assert!(
        snap.iter().all(|s| s.sea_class != ShipSeaClass::OpenSea),
        "OpenSea vessels (cargo/container) must never spawn in inland high-land-mask waters"
    );
}

#[test]
fn viewport_auto_activates_surface_field_for_ships_plugin_and_cleans_up_on_disable() {
    let focus = offset_geodetic_enu_m(Geodetic::new(37.795, -122.585, 0.0), 0.0, 0.0, 0.0);
    let input = make_input_at(focus, 4_000.0);
    let mut vp = EarthViewport::new(&input, Box::new(EarthDefaultTileSource::offline_basemap()));
    assert!(
        !vp.surface_distance_field_enabled(),
        "SDF should start off by default before ShipsPlugin is registered"
    );

    vp.register_plugin(ShipsPlugin::new(
        load_test_ship_models(),
        ShipsConfig::default(),
    ));
    assert!(
        vp.surface_distance_field_enabled(),
        "registering ShipsPlugin must automatically activate background SurfaceDistanceField"
    );

    assert!(vp.set_plugin_enabled(ShipsPlugin::ID, false));
    assert!(
        !vp.surface_distance_field_enabled(),
        "disabling ShipsPlugin must release auto-activated SurfaceDistanceField"
    );
    let active_after_disable = vp
        .plugins()
        .with_plugin::<ShipsPlugin, _>(ShipsPlugin::ID, |p| p.active_ship_count())
        .unwrap_or(999);
    assert_eq!(active_after_disable, 0);

    assert!(vp.set_plugin_enabled(ShipsPlugin::ID, true));
    assert!(vp.surface_distance_field_enabled());
    assert!(vp.remove_plugin(ShipsPlugin::ID));
    assert!(!vp.surface_distance_field_enabled());
}

#[test]
fn ships_plugin_cruises_solid_opaque_and_fades_out_over_two_to_three_seconds() {
    let center = Geodetic::new(0.0, -150.0, 0.0);
    let field = make_coastal_open_ocean_field(center, 7_000.0);
    let mut world = EarthWorld::new();
    let cfg = ShipsConfig {
        coastal_spawn_probability: 0.90,
        open_sea_spawn_probability: 0.90,
        fade_duration_s: 2.5,
        ..ShipsConfig::default()
    };
    let mut plugin = ShipsPlugin::new(load_test_ship_models(), cfg);
    let low_input = make_input_at(center, 3_500.0);
    let low_ll = low_input.low_level_state();

    // 1. Spawn via instant sync (dt = 0) -> cruising ships are strictly 1.0 solid opaque.
    {
        let mut ctx = EarthWorldSyncContext {
            input: &low_input,
            low_level: low_ll,
            altitude_m: 3_500.0,
            dt_s: 0.0,
            sim_time_s: 100.0,
            is_dragging: false,
            camera_eye_geo: low_input.camera.eye_pose_ecef(None).0,
            camera_eye_ecef: low_input.camera.eye_pose_ecef(None).1,
            camera_forward_ecef: low_input.camera.eye_pose_ecef(None).2,
            camera_right_ecef: low_input.camera.eye_pose_ecef(None).3,
            camera_up_ecef: low_input.camera.eye_pose_ecef(None).4,
            surface_field: Some(&field),
            world: &mut world,
        };
        assert!(plugin.on_world_sync(&mut ctx));
    }
    let initial = plugin.active_ships_snapshot();
    assert!(!initial.is_empty());
    assert!(
        initial.iter().all(|s| (s.alpha - 1.0).abs() < 1e-4),
        "cruising ships must be strictly 1.0 solid opaque (not semi-transparent)"
    );

    // 2. Trigger disappearance (altitude crosses max_camera_altitude_m = 45km while still below far_orbit 67.5km)
    //    and step 1.25s (half of 2.5s fade_duration_s) -> ships are mid-fade around alpha ~ 0.5!
    let fade_input = make_input_at(center, 48_000.0);
    let fade_ll = fade_input.low_level_state();
    let mut sim_t = 100.0;
    for _ in 0..25 {
        sim_t += 0.05;
        let mut ctx = EarthWorldSyncContext {
            input: &fade_input,
            low_level: fade_ll,
            altitude_m: 48_000.0,
            dt_s: 0.05,
            sim_time_s: sim_t,
            is_dragging: false,
            camera_eye_geo: fade_input.camera.eye_pose_ecef(None).0,
            camera_eye_ecef: fade_input.camera.eye_pose_ecef(None).1,
            camera_forward_ecef: fade_input.camera.eye_pose_ecef(None).2,
            camera_right_ecef: fade_input.camera.eye_pose_ecef(None).3,
            camera_up_ecef: fade_input.camera.eye_pose_ecef(None).4,
            surface_field: Some(&field),
            world: &mut world,
        };
        let _ = plugin.on_world_sync(&mut ctx);
    }
    let mid_fade = plugin.active_ships_snapshot();
    assert_eq!(
        mid_fade.len(),
        initial.len(),
        "ships should still be smoothly fading out at t = 1.25s of a 2.5s fade"
    );
    for s in &mid_fade {
        assert!(
            (0.35..=0.65).contains(&s.alpha),
            "at halfway through 2.5s fade expected alpha ~0.5, got {}",
            s.alpha
        );
    }

    // 3. Step another 1.35s (total 2.60s > 2.5s) -> all ships finish fading and despawn cleanly!
    for _ in 0..27 {
        sim_t += 0.05;
        let mut ctx = EarthWorldSyncContext {
            input: &fade_input,
            low_level: fade_ll,
            altitude_m: 48_000.0,
            dt_s: 0.05,
            sim_time_s: sim_t,
            is_dragging: false,
            camera_eye_geo: fade_input.camera.eye_pose_ecef(None).0,
            camera_eye_ecef: fade_input.camera.eye_pose_ecef(None).1,
            camera_forward_ecef: fade_input.camera.eye_pose_ecef(None).2,
            camera_right_ecef: fade_input.camera.eye_pose_ecef(None).3,
            camera_up_ecef: fade_input.camera.eye_pose_ecef(None).4,
            surface_field: Some(&field),
            world: &mut world,
        };
        let _ = plugin.on_world_sync(&mut ctx);
    }
    assert_eq!(
        plugin.active_ship_count(),
        0,
        "all fading ships must despawn after 2.5s fade_duration_s"
    );
    assert!(world.is_empty());
}

#[test]
fn three_tier_lod_routes_far_ships_to_2d_impostors_and_anchors_around_camera_eye() {
    use strata_earth::{EarthCamera, EarthInput, EarthWorld, ObjectAnchor, SurfaceMode};

    let center = Geodetic::new(37.72, -122.72, 0.0);
    let field =
        SurfaceDistanceField::from_water_mask(center, 8_000.0, 128, 128, &vec![1.0f32; 128 * 128]);
    let mut world = EarthWorld::new();
    let cfg = ShipsConfig {
        coastal_spawn_probability: 0.85,
        open_sea_spawn_probability: 0.85,
        ..ShipsConfig::default()
    };
    let mut plugin = ShipsPlugin::new(load_test_ship_models(), cfg);

    // Oblique tilted camera whose eye is ~3 km away from orbit focus (camera-centered streaming!).
    let mut input = EarthInput::default();
    input.surface_mode = SurfaceMode::QuadtreeLod;
    input.camera = EarthCamera {
        focus: center,
        eye_offset_m: [0.0, -3_000.0, 500.0],
        ..Default::default()
    };
    let ll = input.low_level_state();
    let (eye_geo, eye_ecef, fwd_ecef, right_ecef, up_ecef) = input.camera.eye_pose_ecef(None);
    {
        let mut ctx = EarthWorldSyncContext {
            input: &input,
            low_level: ll,
            altitude_m: 500.0,
            dt_s: 0.0,
            sim_time_s: 12.0,
            is_dragging: false,
            camera_eye_geo: eye_geo,
            camera_eye_ecef: eye_ecef,
            camera_forward_ecef: fwd_ecef,
            camera_right_ecef: right_ecef,
            camera_up_ecef: up_ecef,
            surface_field: Some(&field),
            world: &mut world,
        };
        assert!(plugin.on_world_sync(&mut ctx));
    }

    assert!(
        plugin.active_ship_count() > 0,
        "expected close/mid 3D ships around camera eye"
    );
    assert!(
        plugin.active_impostor_count() > 0,
        "expected far 2D 8-angle impostor ships in 4.5..26 km band"
    );
    let imp_frame = plugin.impostor_frame();
    let atlas = imp_frame.atlas.as_ref().expect("impostor atlas baked");
    assert_eq!(atlas.width, 512);
    assert_eq!(atlas.model_count, 5);
    assert_eq!(imp_frame.instances.len(), plugin.active_impostor_count());

    // Verify Waterline anchor shifts keel below local z = 0.0.
    let sailboat = &load_test_ship_models()[0];
    let submeshes = world
        .register_glb_submeshes_with_materials(
            &sailboat.glb_bytes,
            1.0,
            ObjectAnchor::Waterline(0.141),
        )
        .expect("register waterline sailboat");
    let min_z = submeshes
        .iter()
        .filter_map(|(mid, _)| world.mesh_local_bounds(*mid))
        .map(|(lo, _)| lo[2])
        .fold(f32::INFINITY, f32::min);
    assert!(
        min_z < -0.10,
        "ObjectAnchor::Waterline(0.141) must submerge keel below local z=0, got min_z={min_z}"
    );
}
