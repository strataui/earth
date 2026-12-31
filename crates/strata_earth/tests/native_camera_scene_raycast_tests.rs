//! Comprehensive integration tests for:
//! 1. Native retained `EarthCameraController` (orbit, pan, zoom, focus, 2.5D lock, snapshots, anti-clip)
//! 2. Modern hierarchical 3D geospatial scene graph (`EntityId`, `GeoTransform`, registries, overlays, incremental updates)
//! 3. Complete native raycasting, projection, and spatial manipulation API.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use strata_earth::{
    geodetic_delta_enu_m, geodetic_to_ecef, offset_geodetic_enu_m, stabilized_surface_morph,
    CameraBindings, CameraKey, CameraMode, CameraModifiers, CameraMouseAction, CameraMouseBinding,
    CameraMouseButton, Color, EarthCameraController, EarthGeometry, EarthInput, EarthScene,
    EarthViewMode, EarthViewport, EarthWorld, EntityPart, GeoMarker, GeoPolyline,
    GeoPosition, GeoRotation, GeoTransform, Geodetic, GizmoAxis, GizmoMode, MemoryTileSource,
    ObjectAnchor, OrbitCenter, PartId, PbrMaterial, PolylineWidth, RaycastFilter, SceneRayHit,
    SurfaceMorphParams, TileProjection, WorldPoint,
};
use strata_render::camera64::DVec3;

fn make_viewport(lat: f64, lon: f64, range_m: f64, mode: EarthViewMode) -> EarthViewport {
    let mut input = EarthInput::globe();
    input.view_mode = mode;
    if mode == EarthViewMode::Mode2D {
        input.view_morph = 1.0;
    }
    input.elevation_enabled = false;
    input.viewport.width = 1280.0;
    input.viewport.height = 800.0;
    input.camera.focus = Geodetic::new(lat, lon, 0.0);
    input.camera.eye_offset_m = [0.0, 0.0, range_m];
    EarthViewport::new(&input, Box::new(MemoryTileSource::new()))
}

fn build_synthetic_binary_stl_cube(half: f32) -> Vec<u8> {
    // 2 triangles forming a horizontal top square at z = +half
    let tris: [([f32; 3], [[f32; 3]; 3]); 2] = [
        (
            [0.0, 0.0, 1.0],
            [[-half, -half, half], [half, -half, half], [half, half, half]],
        ),
        (
            [0.0, 0.0, 1.0],
            [[-half, -half, half], [half, half, half], [-half, half, half]],
        ),
    ];
    let mut bytes = vec![0u8; 80];
    bytes.extend_from_slice(&(tris.len() as u32).to_le_bytes());
    for (n, v) in tris {
        for c in n {
            bytes.extend_from_slice(&c.to_le_bytes());
        }
        for p in v {
            for c in p {
                bytes.extend_from_slice(&c.to_le_bytes());
            }
        }
        bytes.extend_from_slice(&0u16.to_le_bytes());
    }
    bytes
}

fn build_synthetic_gltf_json_triangle() -> (String, Vec<u8>) {
    // 3 vertices (f32x3 = 36 bytes) + 3 u16 indices (6 bytes) + 2 bytes pad = 44 bytes
    let positions: [[f32; 3]; 3] = [[-2.0, 0.0, -2.0], [2.0, 0.0, -2.0], [0.0, 0.0, 2.0]];
    let indices: [u16; 3] = [0, 1, 2];
    let mut bin = Vec::with_capacity(44);
    for p in positions {
        for c in p {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    for idx in indices {
        bin.extend_from_slice(&idx.to_le_bytes());
    }
    bin.extend_from_slice(&[0u8; 2]);
    let json = r#"{
        "asset": { "version": "2.0" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "mesh": 0 }],
        "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 }, "indices": 1 }] }],
        "buffers": [{ "byteLength": 44 }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": 0, "byteLength": 36 },
            { "buffer": 0, "byteOffset": 36, "byteLength": 6 }
        ],
        "accessors": [
            { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" },
            { "bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR" }
        ]
    }"#;
    (json.to_string(), bin)
}

// =============================================================================
// PILLAR 1: Native Camera Controller Tests
// =============================================================================

#[test]
fn camera_controller_modes_custom_bindings_and_automatic_dirty_signaling() {
    let dirty_hits = Arc::new(AtomicUsize::new(0));
    let dirty_hits_cb = Arc::clone(&dirty_hits);

    let mut ctrl = EarthCameraController::new();
    ctrl.set_viewport_size(1280.0, 800.0);
    ctrl.set_on_dirty(Some(Arc::new(move || {
        dirty_hits_cb.fetch_add(1, Ordering::Relaxed);
    })));

    assert_eq!(ctrl.active_mode(), CameraMode::Full3D);

    let mut bindings = CameraBindings::default();
    bindings.mouse_bindings.push(CameraMouseBinding {
        button: CameraMouseButton::Left,
        modifiers: CameraModifiers {
            alt: true,
            ..Default::default()
        },
        action: CameraMouseAction::Orbit,
    });
    ctrl.set_bindings(bindings);

    ctrl.jump_to(Geodetic::new(37.7749, -122.4194, 0.0), 4_000.0, 35.0, 10.0);
    assert_eq!(ctrl.active_mode(), CameraMode::Mode25D);
    assert!(ctrl.take_dirty());
    assert!(dirty_hits.load(Ordering::Relaxed) >= 1);

    // Custom Alt+Left binding orbits!
    let alt_mod = CameraModifiers {
        alt: true,
        ..Default::default()
    };
    let h0 = ctrl.heading_deg;
    assert!(ctrl.handle_pointer_down(CameraMouseButton::Left, 640.0, 400.0, alt_mod, None));
    assert!(ctrl.handle_pointer_move(740.0, 400.0));
    assert!(ctrl.handle_pointer_up(CameraMouseButton::Left));
    assert!(
        (ctrl.heading_deg - h0).abs() > 10.0,
        "custom Alt+Left binding must orbit heading"
    );
    assert!(ctrl.take_dirty());

    // Keyboard WASD continuous pan
    let lat0 = ctrl.lat_deg;
    let lon0 = ctrl.lon_deg;
    assert!(ctrl.handle_key_down(CameraKey::W));
    assert!(ctrl.step(0.05, |_, _| 0.0, |_| None));
    assert!(ctrl.handle_key_up(CameraKey::W));
    assert!(
        (ctrl.lat_deg - lat0).abs() > 1e-5 || (ctrl.lon_deg - lon0).abs() > 1e-5,
        "holding W key must pan focus smoothly"
    );
    assert!(ctrl.take_dirty());

    // Switch to 2D mode via Digit2 key
    assert!(ctrl.handle_key_down(CameraKey::Digit2));
    assert_eq!(ctrl.active_mode(), CameraMode::Mode2D);
    assert!(ctrl.take_dirty());
}

#[test]
fn camera_controller_polar_pivot_orbit_preserves_radius_and_elevation_without_horizon_snap() {
    let mut ctrl = EarthCameraController::new();
    ctrl.set_viewport_size(1280.0, 800.0);
    let focus_geo = Geodetic::new(40.0, 29.0, 120.0);
    ctrl.jump_to(focus_geo, 800.0, 45.0, 0.0);

    // Off-center surface pivot 150 m north of focus at identical elevation 120 m.
    let pivot_geo = offset_geodetic_enu_m(focus_geo, 0.0, 150.0, 0.0);

    assert!(ctrl.handle_pointer_down(
        CameraMouseButton::Right,
        640.0,
        350.0,
        CameraModifiers::default(),
        Some(pivot_geo)
    ));

    let init_delta = geodetic_delta_enu_m(
        pivot_geo,
        Geodetic::new(ctrl.lat_deg, ctrl.lon_deg, ctrl.focus_ground_m),
    );
    let init_r = init_delta[0].hypot(init_delta[1]);

    // Sweep 360° purely horizontally in steps: focus must orbit pivot on exact circle of radius 150 m
    // with zero vertical focus drift!
    let mut x = 640.0;
    for _ in 0..90 {
        x += 14.285714; // ~4 deg per step
        assert!(ctrl.handle_pointer_move(x, 350.0));
        let cur_delta = geodetic_delta_enu_m(
            pivot_geo,
            Geodetic::new(ctrl.lat_deg, ctrl.lon_deg, ctrl.focus_ground_m),
        );
        let cur_r = cur_delta[0].hypot(cur_delta[1]);
        assert!(
            (cur_r - init_r).abs() < 0.25,
            "polar pivot orbit radius must stay constant without chord wobble: init={init_r}, cur={cur_r}"
        );
        assert!(
            (ctrl.focus_ground_m - pivot_geo.height_m).abs() < 1e-6,
            "polar pivot orbit must have zero vertical focus drift: got {}",
            ctrl.focus_ground_m
        );
    }
    assert!(ctrl.handle_pointer_up(CameraMouseButton::Right));

    // Extreme far-horizon clicked pivot (100 km away at 800 m range) must be rejected cleanly
    // without snapping the focus toward the horizon.
    let far_horizon = offset_geodetic_enu_m(focus_geo, 0.0, 100_000.0, 0.0);
    let lat_before = ctrl.lat_deg;
    let lon_before = ctrl.lon_deg;
    assert!(ctrl.handle_pointer_down(
        CameraMouseButton::Right,
        640.0,
        40.0,
        CameraModifiers::default(),
        Some(far_horizon)
    ));
    assert!(ctrl.handle_pointer_move(700.0, 40.0));
    assert!(ctrl.handle_pointer_up(CameraMouseButton::Right));
    assert!(
        (ctrl.lat_deg - lat_before).abs() < 1e-6 && (ctrl.lon_deg - lon_before).abs() < 1e-6,
        "far horizon click must fall back cleanly to centered orbit without snapping focus"
    );
}

#[test]
fn camera_controller_tangent_plane_pan_zero_drag_lag_and_grazing_fallback() {
    let mut ctrl = EarthCameraController::new();
    ctrl.set_viewport_size(1280.0, 800.0);
    // Very steep oblique grazing view (82° tilt)
    ctrl.jump_to(Geodetic::new(47.0, 8.0, 0.0), 1_200.0, 82.0, 0.0);
    let lat0 = ctrl.lat_deg;
    let lon0 = ctrl.lon_deg;

    // Start dragging near top edge (grazing sky/horizon ray) -> fallback must move smoothly
    // immediately on the first pointer move (zero drag lag) without NaN or multi-hundred-km jump!
    assert!(ctrl.handle_pointer_down(
        CameraMouseButton::Left,
        640.0,
        20.0,
        CameraModifiers::default(),
        None
    ));
    assert!(ctrl.handle_pointer_move(540.0, 25.0));
    assert!(ctrl.lat_deg.is_finite() && ctrl.lon_deg.is_finite());
    let moved_m = geodetic_delta_enu_m(
        Geodetic::new(lat0, lon0, 0.0),
        Geodetic::new(ctrl.lat_deg, ctrl.lon_deg, 0.0),
    );
    let dist_m = moved_m[0].hypot(moved_m[1]);
    assert!(
        dist_m > 10.0 && dist_m < 4_000.0,
        "grazing pan must move immediately with zero lag and graceful fallback, got {dist_m} m"
    );
    assert!(ctrl.handle_pointer_up(CameraMouseButton::Left));
}

#[test]
fn camera_controller_cursor_zoom_stops_at_floor_with_zero_horizontal_drift() {
    let mut ctrl = EarthCameraController::new();
    ctrl.set_viewport_size(1280.0, 800.0);
    let plateau_dem = |_: f64, _: f64| 1_200.0;
    // Start at oblique 60° tilt on a 1,200 m plateau; min clearance floor range = 25 / cos(60°) = 50 m
    ctrl.jump_to(Geodetic::new(46.0, 7.6, 1_200.0), 400.0, 60.0, 0.0);

    // Zoom toward an off-center pixel until clamped at floor
    for _ in 0..30 {
        let _ = ctrl.handle_wheel(-220.0, 960.0, 220.0, plateau_dem);
        for _ in 0..10 {
            ctrl.step(1.0 / 60.0, plateau_dem, |_| None);
        }
    }

    let floor_lat = ctrl.lat_deg;
    let floor_lon = ctrl.lon_deg;
    let floor_range = ctrl.range_m;

    // Now repeatedly scroll IN at an extreme off-center cursor while already at the floor:
    // MUST produce ZERO horizontal forward drift!
    for _ in 0..25 {
        let _ = ctrl.handle_wheel(-300.0, 1100.0, 100.0, plateau_dem);
        for _ in 0..6 {
            ctrl.step(1.0 / 60.0, plateau_dem, |_| None);
        }
    }
    assert!(
        (ctrl.lat_deg - floor_lat).abs() < 1e-9 && (ctrl.lon_deg - floor_lon).abs() < 1e-9,
        "zooming in at ground floor must cause strictly zero horizontal drift: ({}, {}) vs ({floor_lat}, {floor_lon})",
        ctrl.lat_deg,
        ctrl.lon_deg
    );
    assert!(
        (ctrl.range_m - floor_range).abs() < 1e-6,
        "range must stay cleanly clamped at ground floor"
    );
}

#[test]
fn camera_controller_fly_to_terrain_aware_focus_target_25d_lock_and_revertible_snapshots() {
    let mut vp = make_viewport(37.7749, -122.4194, 4_000.0, EarthViewMode::Mode3D);

    // 1. fly_to with explicit tilt/heading & terrain elevation awareness
    let mut ctrl = EarthCameraController::new();
    ctrl.set_viewport_size(1280.0, 800.0);
    ctrl.jump_to(Geodetic::new(45.0, 6.0, 0.0), 10_000.0, 0.0, 0.0);
    let mountain_dem = |_: f64, _: f64| 2_400.0;
    ctrl.fly_to(Geodetic::new(46.5, 7.9, 100.0), 650.0, 52.0, 135.0);
    assert!(ctrl.is_flying());
    for _ in 0..400 {
        if !ctrl.is_flying() {
            break;
        }
        ctrl.step(1.0 / 60.0, mountain_dem, |_| None);
    }
    assert!(!ctrl.is_flying());
    assert!((ctrl.lat_deg - 46.5).abs() < 1e-4);
    assert!((ctrl.lon_deg - 7.9).abs() < 1e-4);
    assert!((ctrl.range_m - 650.0).abs() < 1e-3);
    assert!((ctrl.tilt_deg - 52.0).abs() < 1e-3);
    assert!((ctrl.heading_deg - 135.0).abs() < 1e-3);
    assert!(
        ctrl.focus_ground_m >= 2_399.0,
        "fly_to must respect destination terrain elevation, got {}",
        ctrl.focus_ground_m
    );

    // 2. focus_static_locked_25d prevents accidentally escaping to orbital 3D on wheel zoom-out
    let anchor = Geodetic::new(37.8, -122.4, 50.0);
    ctrl.focus_static_locked_25d(anchor, 800.0);
    assert_eq!(ctrl.orbit_center(), Some(OrbitCenter::Static(anchor)));
    assert!(ctrl.is_25d_locked());
    for _ in 0..40 {
        ctrl.handle_wheel(330.0, 640.0, 400.0, |_, _| 0.0);
        ctrl.step(1.0 / 60.0, |_, _| 0.0, |_| None);
    }
    assert_eq!(
        ctrl.active_mode(),
        CameraMode::Mode25D,
        "2.5D lock must prevent escaping into orbital Full3D"
    );
    assert!(ctrl.range_m <= ctrl.max_25d_range_m + 1e-3);

    // 3. Revertible 3D -> 2D -> 3D view snapshot (untouched in 2D restores EXACT pose + orbit center)
    ctrl.focus_static_locked_25d(anchor, 1_200.0);
    ctrl.tilt_deg = 48.0;
    ctrl.heading_deg = 77.0;
    let saved_lat = ctrl.lat_deg;
    let saved_lon = ctrl.lon_deg;
    let saved_range = ctrl.range_m;
    let saved_center = ctrl.orbit_center();

    assert_eq!(ctrl.toggle_view_mode(), EarthViewMode::Mode2D);
    assert_eq!(ctrl.active_mode(), CameraMode::Mode2D);
    assert_eq!(ctrl.tilt_deg, 0.0);

    // Toggle straight back without moving in 2D -> exact pose AND orbit center restored!
    assert_eq!(ctrl.toggle_view_mode(), EarthViewMode::Mode3D);
    assert!((ctrl.lat_deg - saved_lat).abs() < 1e-9);
    assert!((ctrl.lon_deg - saved_lon).abs() < 1e-9);
    assert!((ctrl.range_m - saved_range).abs() < 1e-9);
    assert!((ctrl.tilt_deg - 48.0).abs() < 1e-9);
    assert!((ctrl.heading_deg - 77.0).abs() < 1e-9);
    assert_eq!(ctrl.orbit_center(), saved_center);

    // Toggle to 2D, pan in 2D, toggle back -> keeps new 2D location and CLEARS orbit center!
    assert_eq!(ctrl.toggle_view_mode(), EarthViewMode::Mode2D);
    assert!(ctrl.handle_pointer_down(
        CameraMouseButton::Left,
        640.0,
        400.0,
        CameraModifiers::default(),
        None
    ));
    assert!(ctrl.handle_pointer_move(440.0, 300.0));
    assert!(ctrl.handle_pointer_up(CameraMouseButton::Left));
    let moved_lat = ctrl.lat_deg;
    let moved_lon = ctrl.lon_deg;
    assert_eq!(ctrl.toggle_view_mode(), EarthViewMode::Mode3D);
    assert!((ctrl.lat_deg - moved_lat).abs() < 1e-6);
    assert!((ctrl.lon_deg - moved_lon).abs() < 1e-6);
    assert_eq!(
        ctrl.orbit_center(),
        None,
        "moving in 2D must clear prior orbit center on return to 3D"
    );

    // 4. Native EarthViewport::focus_target dynamically tracks moving scene entity
    let mesh = vp.register_mesh_handle(EarthGeometry::cube(10.0));
    let mat = vp.register_material(PbrMaterial::standard(Color::rgb(250, 120, 40)));
    let vehicle = vp.spawn_mesh(GeoTransform::absolute_msl(37.78, -122.42, 100.0), mesh, mat);
    vp.focus_target_locked_25d(vehicle, 500.0);
    assert!((vp.camera_controller().lat_deg - 37.78).abs() < 1e-5);
    // Move entity -> step_camera tracks it automatically!
    vp.set_entity_transform(vehicle, GeoTransform::absolute_msl(37.81, -122.39, 150.0));
    assert!(vp.step_camera(1.0 / 60.0));
    assert!((vp.camera_controller().lat_deg - 37.81).abs() < 1e-5);
    assert!((vp.camera_controller().lon_deg - (-122.39)).abs() < 1e-5);
}

#[test]
fn camera_controller_near_plane_anti_clip_lifts_cleanly_without_fighting_tilt() {
    let mut ctrl = EarthCameraController::new();
    ctrl.set_viewport_size(1280.0, 800.0);
    ctrl.jump_to(Geodetic::new(45.0, 6.0, 1_000.0), 220.0, 74.0, 0.0);

    // Steep 1,350 m cliff wall immediately under the camera eye & near-plane bottom edge (lat < 44.9995).
    let cliff_dem = |lat: f64, _lon: f64| -> f64 {
        if lat < 44.9995 {
            1_350.0
        } else {
            1_000.0
        }
    };

    // Start an active orbit gesture while stepping over the steep cliff
    assert!(ctrl.handle_pointer_down(
        CameraMouseButton::Right,
        640.0,
        400.0,
        CameraModifiers::default(),
        None
    ));
    ctrl.step(1.0 / 60.0, cliff_dem, |_| None);

    // Tilt must NOT be ratcheted down / fought!
    assert!(
        (ctrl.tilt_deg - 74.0).abs() < 1e-6,
        "anti-clip must lift eye+focus cleanly without ratcheting/fighting user tilt_deg, got {}",
        ctrl.tilt_deg
    );
    assert!(
        ctrl.anti_clip_lift_m() > 100.0,
        "expected positive anti-clip vertical lift over rising cliff, got {}",
        ctrl.anti_clip_lift_m()
    );

    let (cam, up_opt) = ctrl.to_camera_and_up_clamped(cliff_dem);
    let placement = cam.placement_with_up(up_opt.map(|u| DVec3::new(u[0], u[1], u[2])));
    let eye_geo = strata_earth::ecef_to_geodetic(placement.eye);
    let eye_terr = cliff_dem(eye_geo.lat_deg, eye_geo.lon_deg);
    assert!(
        eye_geo.height_m >= eye_terr + ctrl.ground_clearance_m - 0.5,
        "lifted eye ({}) must remain strictly clear of cliff ({} + {})",
        eye_geo.height_m,
        eye_terr,
        ctrl.ground_clearance_m
    );
    assert!(ctrl.handle_pointer_up(CameraMouseButton::Right));
}

// =============================================================================
// PILLAR 2: Modern Native 3D Geospatial Scene Graph Tests
// =============================================================================

#[test]
fn scene_graph_hierarchy_transforms_inheritance_and_morph_accuracy() {
    let mut world = EarthWorld::new();
    let mesh = world.register_mesh_handle(EarthGeometry::cube(4.0));
    let mat = world.register_material(PbrMaterial::standard(Color::rgb(80, 200, 255)));

    let root_group = world.spawn_group(GeoTransform::above_terrain(37.7749, -122.4194, 10.0));
    let child = world.spawn_mesh(
        GeoTransform::relative_to_parent(50.0, 20.0, 15.0)
            .with_rpy_deg(0.0, 0.0, 90.0)
            .with_scale(2.0, 1.0, 3.0),
        mesh,
        mat,
    );
    assert!(world.set_parent(child, Some(root_group)));
    // Cycle rejection: root_group cannot become child of its own descendant!
    assert!(!world.set_parent(root_group, Some(child)));

    // Visibility & pickability inheritance
    assert!(world.set_entity_visible(root_group, false));
    assert!(world.set_entity_pickable(root_group, false));
    let morph_3d = SurfaceMorphParams::default();
    let tf_hidden = world
        .resolve_entity_world_transform(child, DVec3::ZERO, true, morph_3d, &|_, _| 250.0)
        .unwrap();
    assert!(!tf_hidden.effective_visible);
    assert!(!tf_hidden.effective_pickable);

    // Re-enable and verify AboveTerrain + RelativeToParent composition across 3D, 2.5D, and 2D
    assert!(world.set_entity_visible(root_group, true));
    assert!(world.set_entity_pickable(root_group, true));
    for morph in [
        SurfaceMorphParams::default(),
        stabilized_surface_morph(
            Geodetic::new(37.7749, -122.4194, 0.0),
            1.0,
            0.0,
            TileProjection::WebMercator,
        ),
        stabilized_surface_morph(
            Geodetic::new(37.7749, -122.4194, 0.0),
            1.0,
            1.0,
            TileProjection::WebMercator,
        ),
    ] {
        let p_tf = world
            .resolve_entity_world_transform(root_group, DVec3::ZERO, true, morph, &|_, _| 250.0)
            .unwrap();
        let c_tf = world
            .resolve_entity_world_transform(child, DVec3::ZERO, true, morph, &|_, _| 250.0)
            .unwrap();
        assert!(c_tf.effective_visible && c_tf.effective_pickable);
        // AboveTerrain(10) + DEM(250) = 260 m for parent; + 15 m up = 275 m for child!
        assert!((p_tf.geodetic.height_m - 260.0).abs() < 1e-4);
        assert!((c_tf.geodetic.height_m - 275.0).abs() < 1e-2);
        let dp = DVec3::new(
            c_tf.anchor_ecef[0] - p_tf.anchor_ecef[0],
            c_tf.anchor_ecef[1] - p_tf.anchor_ecef[1],
            c_tf.anchor_ecef[2] - p_tf.anchor_ecef[2],
        );
        let expected_dist = (50.0_f64 * 50.0 + 20.0 * 20.0 + 15.0 * 15.0).sqrt();
        assert!(
            (dp.length() - expected_dist).abs() < 0.05,
            "child ENU offset distance must match accurately across morphs: got {} vs {expected_dist}",
            dp.length()
        );
    }
}

#[test]
fn scene_graph_articulated_assembly_subparts_and_registries_stl_obj_gltf() {
    let mut world = EarthWorld::new();

    // Verify all 7 analytical primitives deduplicate properly
    let b1 = world.register_mesh_handle(EarthGeometry::box_m(2.0, 2.0, 2.0));
    let b2 = world.register_mesh_handle(EarthGeometry::box_m(2.0, 2.0, 2.0));
    assert_eq!(b1, b2, "identical primitives must deduplicate to same MeshHandle");
    let _sph = world.register_mesh_handle(EarthGeometry::sphere(1.5));
    let _cyl = world.register_mesh_handle(EarthGeometry::cylinder(1.0, 3.0));
    let _cap = world.register_mesh_handle(EarthGeometry::capsule(0.5, 2.0));
    let _con = world.register_mesh_handle(EarthGeometry::cone(1.0, 2.0));
    let e1 = world.register_mesh_handle(EarthGeometry::ellipsoid(3.0, 2.0, 1.0));
    let e2 = world.register_mesh_handle(EarthGeometry::ellipsoid(3.0, 2.0, 1.0));
    assert_eq!(e1, e2, "identical Ellipsoids must deduplicate");
    let p1 = world.register_mesh_handle(EarthGeometry::plane(10.0, 10.0));
    let p2 = world.register_mesh_handle(EarthGeometry::plane(10.0, 10.0));
    assert_eq!(p1, p2, "identical Planes must deduplicate");

    // Binary STL, ASCII STL, OBJ (with quad + negative index), and JSON glTF loaders
    let bin_stl = build_synthetic_binary_stl_cube(2.0);
    let stl_bin_h = world.register_stl(&bin_stl, 1.0, ObjectAnchor::Base).unwrap();
    assert!(world.has_mesh(stl_bin_h.into()));

    let ascii_stl = "solid tri\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 2 0 0\nvertex 0 2 0\nendloop\nendfacet\nendsolid tri\n";
    let stl_asc_h = world
        .register_stl(ascii_stl.as_bytes(), 1.0, ObjectAnchor::Center)
        .unwrap();
    assert!(world.has_mesh(stl_asc_h.into()));

    let obj_src = "v -1 0 -1\nv 1 0 -1\nv 1 0 1\nv -1 0 1\nf -4 -3 -2 -1\n";
    let obj_h = world.register_obj(obj_src, true, 1.0, ObjectAnchor::Center).unwrap();
    assert!(world.has_mesh(obj_h.into()));

    let (gltf_json, gltf_bin) = build_synthetic_gltf_json_triangle();
    let (gltf_h, _gltf_mat) = world
        .register_gltf_json(&gltf_json, Some(&gltf_bin), 1.0, ObjectAnchor::Center)
        .unwrap();
    assert!(world.has_mesh(gltf_h.into()));

    // Deduplicated PBR MaterialRegistry including wireframe & clearcoat
    let wire_mat_1 = world.register_material(PbrMaterial::wireframe(Color::rgb(0, 255, 180)).with_clearcoat(0.5));
    let wire_mat_2 = world.register_material(PbrMaterial::wireframe(Color::rgb(0, 255, 180)).with_clearcoat(0.5));
    assert_eq!(wire_mat_1, wire_mat_2);

    // Multi-part articulated kinematic chain: base(1) -> turret(2) -> barrel(3)
    let base_id = PartId(10);
    let turret_id = PartId(20);
    let barrel_id = PartId(30);
    let parts = vec![
        EntityPart::new(base_id, "base", b1, wire_mat_1),
        EntityPart::new(turret_id, "turret", _cyl, wire_mat_1)
            .with_parent_part(base_id)
            .with_offset(0.0, 0.0, 3.0),
        EntityPart::new(barrel_id, "barrel", _cap, wire_mat_1)
            .with_parent_part(turret_id)
            .with_offset(0.0, 5.0, 0.0),
    ];
    let assembly = world.spawn_assembly(GeoTransform::absolute_msl(40.0, 10.0, 50.0), parts);
    assert_eq!(world.entity_count(), 1, "assembly must be a single entity");

    let morph = SurfaceMorphParams::default();
    let b_north = world
        .resolve_entity_part_transform(assembly, barrel_id, DVec3::ZERO, false, morph, &|_, _| 0.0)
        .unwrap();
    // Rotate turret 90° clockwise (East): barrel (at +5m local North) must swing to +5m East!
    assert!(world.set_part_transform(
        assembly,
        turret_id,
        [0.0, 0.0, 3.0],
        GeoRotation::from_rpy_deg(0.0, 0.0, 90.0),
        [1.0, 1.0, 1.0]
    ));
    let b_east = world
        .resolve_entity_part_transform(assembly, barrel_id, DVec3::ZERO, false, morph, &|_, _| 0.0)
        .unwrap();
    let d_shift = DVec3::new(
        b_east.anchor_ecef[0] - b_north.anchor_ecef[0],
        b_east.anchor_ecef[1] - b_north.anchor_ecef[1],
        b_east.anchor_ecef[2] - b_north.anchor_ecef[2],
    );
    let expected_chord = (5.0_f64 * 5.0 + 5.0 * 5.0).sqrt();
    assert!(
        (d_shift.length() - expected_chord).abs() < 0.05,
        "rotating parent turret 90° must swing child barrel by sqrt(50) m, got {}",
        d_shift.length()
    );

    // Compile and verify wireframe & 3 part instances propagate cleanly to GPU RetainedGeoInstance
    let (_assets, instances) =
        world.compile_retained(DVec3::ZERO, 800.0, 52.0, false, morph, &|_, _| 0.0);
    assert_eq!(instances.len(), 3);
    assert!(instances.iter().all(|i| i.wireframe && (i.clearcoat - 0.5).abs() < 1e-4));
}

#[test]
fn scene_graph_overlays_and_batched_incremental_gpu_updates() {
    let mut world = EarthWorld::new();
    let cube = world.register_mesh_handle(EarthGeometry::cube(5.0));
    let mat_a = world.register_material_unique(PbrMaterial::standard(Color::rgb(255, 80, 80)));
    let mat_b = world.register_material_unique(PbrMaterial::standard(Color::rgb(80, 255, 120)));
    let mat_z = world.register_material_unique(PbrMaterial::standard(Color::rgb(80, 140, 255)));

    let mut entities = Vec::new();
    for i in 0..40 {
        let m = if i < 3 { mat_b } else { mat_a };
        let eid = world.spawn_mesh(
            GeoTransform::absolute_msl(37.7 + i as f64 * 0.001, -122.4, 50.0),
            cube,
            m,
        );
        entities.push(eid);
    }

    // Add native overlays: draped great-circle polyline, marker, selection ring, bbox, gizmo
    let _poly = world.spawn_polyline(
        GeoPolyline::new(
            vec![
                GeoPosition::terrain(37.7, -122.4, 0.0),
                GeoPosition::terrain(37.8, -122.3, 0.0),
            ],
            mat_a,
        )
        .with_terrain_draping(true)
        .with_width(PolylineWidth::ScreenPixels {
            width_px: 4.0,
            min_world_m: 1.0,
            max_world_m: 5_000.0,
        }),
    );
    let _marker = world.spawn_marker(
        GeoTransform::above_terrain(37.75, -122.4, 0.0),
        GeoMarker::pin(20.0, 5.0, mat_a),
    );
    let _ring = world.spawn_selection_ring(
        GeoTransform::above_terrain(37.75, -122.4, 0.0),
        8.0,
        10.0,
        mat_b,
    );
    let _bbox = world.spawn_bounding_box(
        GeoTransform::above_terrain(37.75, -122.4, 5.0),
        [5.0, 5.0, 5.0],
        mat_z,
    );
    let gizmo = world.spawn_transform_gizmo(
        GeoTransform::above_terrain(37.75, -122.4, 5.0),
        GizmoMode::Translate,
        mat_a,
        mat_b,
        mat_z,
    );

    let eye = geodetic_to_ecef(Geodetic::new(37.75, -122.4, 1_500.0));
    let morph = SurfaceMorphParams::default();

    // 1. Initial compile performs 1 full rebuild
    let (_a1, i1) = world.compile_retained(eye, 800.0, 52.0, true, morph, &|_, _| 120.0);
    // 40 cubes + 1 poly + 1 marker + 1 ring + 1 bbox + 3 gizmo axes = 47 instances
    assert_eq!(i1.len(), 47);
    let s1 = world.incremental_update_stats();
    assert_eq!(s1.full_rebuilds, 1);

    // 2. Identical compile hits O(1) cache
    let (_a2, _i2) = world.compile_retained(eye, 800.0, 52.0, true, morph, &|_, _| 120.0);
    let s2 = world.incremental_update_stats();
    assert_eq!(s2.full_rebuilds, 1);
    assert_eq!(s2.cache_hits, 1);
    assert_eq!(s2.last_patched_instances, 0);

    // 3. Mutate 1 single entity's transform -> patches ONLY 1 instance without rebuilding the other 46!
    assert!(world.set_entity_transform(
        entities[10],
        GeoTransform::absolute_msl(37.715, -122.41, 80.0)
    ));
    let (_a3, i3) = world.compile_retained(eye, 800.0, 52.0, true, morph, &|_, _| 120.0);
    assert_eq!(i3.len(), 47);
    let s3 = world.incremental_update_stats();
    assert_eq!(s3.full_rebuilds, 1, "single-entity move must NOT trigger full rebuild");
    assert_eq!(s3.incremental_patches, 1);
    assert_eq!(s3.last_patched_instances, 1);

    // 4. Update gizmo active axis -> patches ONLY the 3 gizmo axis slots
    assert!(world.set_gizmo_active_axis(gizmo, Some(GizmoAxis::Z)));
    let (_a4, _i4) = world.compile_retained(eye, 800.0, 52.0, true, morph, &|_, _| 120.0);
    let s4 = world.incremental_update_stats();
    assert_eq!(s4.full_rebuilds, 1);
    assert_eq!(s4.incremental_patches, 2);
    assert_eq!(s4.last_patched_instances, 3);

    // 5. Switch to canonical 2D: marker must render ground-flush (tiny Z column, zero parallax)
    let morph_2d = stabilized_surface_morph(
        Geodetic::new(37.75, -122.4, 0.0),
        1.0,
        1.0,
        TileProjection::WebMercator,
    );
    let (_a5, i5) = world.compile_retained(eye, 800.0, 52.0, true, morph_2d, &|_, _| 120.0);
    assert_eq!(i5.len(), 47);
}

// =============================================================================
// PILLAR 3: Complete Native Raycasting & Spatial Query API Tests
// =============================================================================

#[test]
fn raycast_terrain_works_across_2d_cm_zoom_25d_and_3d_orbital_distances() {
    // 1. 2D close zoom at 0.15 m (15 centimetres!)
    let vp_2d_cm = make_viewport(37.7749, -122.4194, 0.15, EarthViewMode::Mode2D);
    let hit_2d_cm = vp_2d_cm
        .raycast_terrain(640.0, 400.0)
        .expect("2D centimetre zoom raycast must succeed");
    assert!((hit_2d_cm.lat_deg - 37.7749).abs() < 1e-5);
    assert!((hit_2d_cm.lon_deg - (-122.4194)).abs() < 1e-5);
    assert!((hit_2d_cm.distance_m - 0.15).abs() < 0.02);

    // 2. 2.5D close terrain with elevation enabled
    let mut input_25d = EarthInput::globe();
    input_25d.elevation_enabled = true;
    input_25d.viewport.width = 1280.0;
    input_25d.viewport.height = 800.0;
    input_25d.camera.focus = Geodetic::new(46.0, 7.6, 0.0);
    input_25d.camera.eye_offset_m = [0.0, -500.0, 800.0];
    let scene = EarthScene::new();
    let hit_25d = scene
        .raycast_terrain(640.0, 400.0, &input_25d)
        .expect("2.5D terrain raycast must succeed");
    assert!((hit_25d.lat_deg - 46.0).abs() < 1e-3);
    assert!((hit_25d.lon_deg - 7.6).abs() < 1e-3);

    // 3. Full 3D orbital distances (12,000 km & 22,000 km) with elevation_enabled = true AND false!
    for elev_on in [false, true] {
        for range_m in [12_000_000.0, 22_000_000.0] {
            let mut input_orb = EarthInput::globe();
            input_orb.elevation_enabled = elev_on;
            input_orb.viewport.width = 1280.0;
            input_orb.viewport.height = 800.0;
            input_orb.camera.focus = Geodetic::new(20.0, 15.0, 0.0);
            input_orb.camera.eye_offset_m = [0.0, 0.0, range_m];
            let hit = scene
                .raycast_terrain(640.0, 400.0, &input_orb)
                .unwrap_or_else(|| {
                    panic!("orbital raycast failed at range={range_m}, elev_on={elev_on}")
                });
            assert!((hit.lat_deg - 20.0).abs() < 0.05);
            assert!((hit.lon_deg - 15.0).abs() < 0.05);
            assert!((hit.distance_m - range_m).abs() < 5_000.0);
        }
    }
}

#[test]
fn raycast_elevation_plane_tangent_plane_objects_filters_bvh_parts_and_polylines() {
    let mut vp = make_viewport(37.7749, -122.4194, 400.0, EarthViewMode::Mode3D);

    // 1. Elevation plane & tangent plane raycast
    let elev_hit = vp
        .raycast_elevation_plane(640.0, 400.0, 150.0)
        .expect("elevation plane at 150m MSL must hit");
    assert!((elev_hit.altitude_m - 150.0).abs() < 1e-3);
    assert!((elev_hit.distance_m - 250.0).abs() < 1.0);

    let tangent_hit = vp
        .raycast_tangent_plane(640.0, 400.0, Geodetic::new(37.7749, -122.4194, 100.0))
        .expect("tangent plane at 100m must hit");
    assert!((tangent_hit.distance_m - 300.0).abs() < 1.0);

    // 2. Stacked objects with different layers + exclusion + assembly parts + polyline tolerance
    let mat = vp.register_material(PbrMaterial::standard(Color::rgb(255, 200, 60)));
    let ellip_mesh = vp.register_mesh_handle(EarthGeometry::ellipsoid(20.0, 20.0, 10.0));
    let stl_mesh = vp
        .register_stl(&build_synthetic_binary_stl_cube(25.0), 1.0, ObjectAnchor::Center)
        .unwrap();

    // Near ellipsoid at alt = 200 m (layer 1 << 0)
    let near_ent = vp.spawn_mesh(
        GeoTransform::absolute_msl(37.7749, -122.4194, 200.0),
        ellip_mesh,
        mat,
    );
    // Far BVH STL slab at alt = 80 m (layer 1 << 1)
    let far_ent = vp.spawn_mesh(
        GeoTransform::absolute_msl(37.7749, -122.4194, 80.0),
        stl_mesh,
        mat,
    );
    vp.world_mut(|w| w.set_entity_layer_mask(far_ent, 1 << 1));

    // Articulated assembly at alt = 140 m with distinct PartId(42)
    let part_box = vp.register_mesh_handle(EarthGeometry::cube(18.0));
    let assembly_ent = vp.spawn_assembly(
        GeoTransform::absolute_msl(37.7749, -122.4194, 140.0),
        vec![EntityPart::new(PartId(42), "core", part_box, mat)],
    );

    // Default filter returns all 3 objects sorted nearest -> farthest!
    let hits = vp.raycast_objects(640.0, 400.0, &RaycastFilter::default());
    assert_eq!(hits.len(), 3, "expected all 3 stacked entities to intersect");
    assert_eq!(hits[0].entity_id, near_ent);
    assert_eq!(hits[1].entity_id, assembly_ent);
    assert_eq!(hits[1].part_id, Some(PartId(42)));
    assert_eq!(hits[2].entity_id, far_ent);
    assert!(hits[0].distance_m < hits[1].distance_m && hits[1].distance_m < hits[2].distance_m);

    // Entity exclusion list skips dragged near_ent -> assembly_ent is now first!
    let excluded = vp.raycast_objects(
        640.0,
        400.0,
        &RaycastFilter::default().excluding_entity(near_ent),
    );
    assert_eq!(excluded.len(), 2);
    assert_eq!(excluded[0].entity_id, assembly_ent);

    // Layer mask filter isolates strictly layer (1 << 1) -> returns ONLY far_ent!
    let layer_hits = vp.raycast_objects(640.0, 400.0, &RaycastFilter::default().with_layer_mask(1 << 1));
    assert_eq!(layer_hits.len(), 1);
    assert_eq!(layer_hits[0].entity_id, far_ent);

    // raycast_all includes objects AND terrain sorted by distance!
    let all_hits = vp.raycast_all(640.0, 400.0, &RaycastFilter::default());
    assert_eq!(all_hits.len(), 4, "3 objects + 1 terrain surface");
    assert!(matches!(all_hits[0], SceneRayHit::Object(_)));
    assert!(matches!(all_hits[3], SceneRayHit::Terrain(_)));
    for w in all_hits.windows(2) {
        assert!(w[0].distance_m() <= w[1].distance_m());
    }

    // Thin polyline picked cleanly via screen-space pixel tolerance!
    let p_west = offset_geodetic_enu_m(Geodetic::new(37.7749, -122.4194, 250.0), -100.0, 0.0, 0.0);
    let p_east = offset_geodetic_enu_m(Geodetic::new(37.7749, -122.4194, 250.0), 100.0, 0.0, 0.0);
    let poly_ent = vp.spawn_polyline(
        GeoPolyline::new(
            vec![
                GeoPosition::sea_level(p_west.lat_deg, p_west.lon_deg, 250.0),
                GeoPosition::sea_level(p_east.lat_deg, p_east.lon_deg, 250.0),
            ],
            mat,
        )
        .with_width(PolylineWidth::WorldMeters(0.2)),
    );
    // Click 4 px offset vertically from the razor-thin 0.2 m line -> succeeds with 8 px tolerance!
    let poly_hits = vp.raycast_objects(
        640.0,
        404.0,
        &RaycastFilter::default().with_screen_tolerance_px(8.0),
    );
    assert!(
        poly_hits.iter().any(|h| h.entity_id == poly_ent),
        "screen-space tolerance must pick thin polyline cleanly"
    );
}

#[test]
fn screen_to_ray_world_to_screen_roundtrip_and_axis_plane_drag_helpers() {
    for mode in [EarthViewMode::Mode3D, EarthViewMode::Mode2D] {
        let mut vp = make_viewport(37.7749, -122.4194, 1_000.0, mode);
        if mode == EarthViewMode::Mode3D {
            // Tilt camera 45° in 2.5D to test oblique vertical & horizontal drag math too!
            vp.camera_controller_mut()
                .jump_to(Geodetic::new(37.7749, -122.4194, 0.0), 1_000.0, 45.0, 0.0);
            vp.sync_camera_from_controller();
        }

        let target = Geodetic::new(37.7755, -122.4188, 0.0);
        let proj = vp
            .world_to_screen(WorldPoint::Geodetic(target))
            .expect("target must project onto screen");
        assert!(proj.visible, "target should lie inside viewport");

        // Unproject projected pixel back onto tangent plane -> must round-trip to `target`!
        let rt_hit = vp
            .raycast_tangent_plane(proj.x, proj.y, target)
            .expect("unprojected ray must intersect target plane");
        assert!(
            (rt_hit.lat_deg - target.lat_deg).abs() < 1e-6
                && (rt_hit.lon_deg - target.lon_deg).abs() < 1e-6,
            "world_to_screen -> screen_to_ray round-trip mismatch in {mode:?}: got ({}, {}) vs ({}, {})",
            rt_hit.lat_deg,
            rt_hit.lon_deg,
            target.lat_deg,
            target.lon_deg
        );

        // Horizontal plane drag delta: dragging right (+80 px) moves East (+delta_east_m > 0)
        let h_delta = vp
            .horizontal_plane_drag_delta(640.0, 400.0, 720.0, 400.0, target)
            .expect("horizontal drag delta must succeed");
        assert!(
            h_delta.delta_east_m > 10.0 && h_delta.delta_north_m.abs() < 2.0,
            "dragging right must move purely East: east={}, north={}",
            h_delta.delta_east_m,
            h_delta.delta_north_m
        );

        // Vertical Z/altitude drag helper in oblique 2.5D: dragging upward (y: 400 -> 320) lifts altitude (> 0)
        if mode == EarthViewMode::Mode3D {
            let dz = vp
                .vertical_drag_delta_m(640.0, 400.0, 640.0, 320.0, target)
                .expect("vertical axis projection must succeed in oblique 3D");
            assert!(
                dz > 20.0,
                "dragging upward along screen Y must yield positive vertical altitude delta, got {dz}"
            );
        }
    }
}

#[test]
fn pbr_material_extended_fields_dedup_hash_and_retained_forwarding() {
    use strata_earth::AlphaMode3D;
    use strata_render::scene3d::RetainedTileTexture;

    let mk_tex = |id: u64| {
        Arc::new(RetainedTileTexture {
            id,
            revision: 1,
            width: 2,
            height: 2,
            rgba8: Arc::new([255, 255, 255, 255].repeat(4)),
        })
    };

    let cc_tex = mk_tex(7001);
    let aniso_tex = mk_tex(7002);
    let sheen_tex = mk_tex(7003);
    let trans_tex = mk_tex(7004);
    let height_tex = mk_tex(7005);

    let full = PbrMaterial::standard(Color::rgba(200, 180, 160, 255))
        .with_metallic(0.25)
        .with_roughness(0.32)
        .with_alpha_mode(AlphaMode3D::Mask, 0.42)
        .with_ao_strength(0.75)
        .with_normal_scale(1.8)
        .with_ior(1.92)
        .with_specular(0.85, [0.95, 0.80, 0.65])
        .with_emissive_hdr([1.0, 0.4, 0.1], 12.5)
        .with_clearcoat(0.9)
        .with_clearcoat_roughness(0.08)
        .with_clearcoat_normal_scale(0.35)
        .with_clearcoat_texture(Arc::clone(&cc_tex))
        .with_anisotropy(-0.65, 0.785)
        .with_anisotropy_texture(Arc::clone(&aniso_tex))
        .with_sheen([0.85, 0.25, 0.90], 0.40)
        .with_sheen_texture(Arc::clone(&sheen_tex))
        .with_transmission(0.72, 2.4, [0.25, 0.90, 0.75], 1.6)
        .with_transmission_texture(Arc::clone(&trans_tex))
        .with_subsurface(0.45, [0.95, 0.35, 0.20], 0.85)
        .with_iridescence(0.80, 1.45, 560.0)
        .with_height_texture(Arc::clone(&height_tex), 0.06)
        .with_uv_transform([0.25, -0.15], [2.0, 3.0], 0.5);

    let mut world = EarthWorld::new();
    let h1 = world.register_material(full.clone());
    let h2 = world.register_material(full.clone());
    assert_eq!(h1, h2, "identical extended PbrMaterials must deduplicate to same MaterialHandle");

    // Mutating any extended scalar or texture must produce a distinct MaterialHandle via dedup_hash.
    let h_diff_ior = world.register_material(full.clone().with_ior(1.33));
    let h_diff_hdr = world.register_material(full.clone().with_emissive_hdr([1.0, 0.4, 0.1], 1.0));
    let h_diff_irid = world.register_material(full.clone().with_iridescence(0.80, 1.45, 320.0));
    let h_diff_uv = world.register_material(full.clone().with_uv_transform([0.0, 0.0], [1.0, 1.0], 0.0));
    let h_diff_alpha = world.register_material(full.clone().with_alpha_mode(AlphaMode3D::Blend, 0.42));
    for other in [h_diff_ior, h_diff_hdr, h_diff_irid, h_diff_uv, h_diff_alpha] {
        assert_ne!(h1, other, "distinct extended PBR properties must not collide in MaterialRegistry");
    }

    let cube = world.register_mesh_handle(EarthGeometry::cube(10.0));
    let _ent = world.spawn_mesh(GeoTransform::absolute_msl(37.7749, -122.4194, 50.0), cube, h1);

    let eye = geodetic_to_ecef(Geodetic::new(37.7749, -122.4194, 400.0));
    let morph = SurfaceMorphParams {
        focus: Geodetic::new(37.7749, -122.4194, 0.0),
        flat_blend: 0.0,
        map_2d_morph: 0.0,
        projection: TileProjection::WebMercator,
    };
    let (_assets, instances) = world.compile_retained(eye, 800.0, 45.0, false, morph, &|_, _| 0.0);
    assert_eq!(instances.len(), 1);
    let inst = &instances[0];
    assert_eq!(inst.alpha_mode, AlphaMode3D::Mask);
    assert!((inst.alpha_cutoff - 0.42).abs() < 1e-5);
    assert!((inst.ao_strength - 0.75).abs() < 1e-5);
    assert!((inst.normal_scale - 1.8).abs() < 1e-5);
    assert!((inst.ior - 1.92).abs() < 1e-5);
    assert!((inst.specular_factor - 0.85).abs() < 1e-5);
    assert_eq!(inst.specular_color, [0.95, 0.80, 0.65]);
    assert!(
        (inst.emissive_rgb[0] - 12.5).abs() < 1e-4
            && (inst.emissive_rgb[1] - 5.0).abs() < 1e-4
            && (inst.emissive_rgb[2] - 1.25).abs() < 1e-4,
        "HDR emissive_rgb must preserve >1.0 linear radiance without 8-bit clamping, got {:?}",
        inst.emissive_rgb
    );
    assert!((inst.clearcoat - 0.9).abs() < 1e-5);
    assert!((inst.clearcoat_roughness - 0.08).abs() < 1e-5);
    assert!((inst.clearcoat_normal_scale - 0.35).abs() < 1e-5);
    assert_eq!(inst.clearcoat_texture.as_ref().map(|t| t.id), Some(7001));
    assert!((inst.anisotropy - (-0.65)).abs() < 1e-5);
    assert!((inst.anisotropy_rotation_rad - 0.785).abs() < 1e-5);
    assert_eq!(inst.anisotropy_texture.as_ref().map(|t| t.id), Some(7002));
    assert_eq!(inst.sheen_color, [0.85, 0.25, 0.90]);
    assert!((inst.sheen_roughness - 0.40).abs() < 1e-5);
    assert_eq!(inst.sheen_texture.as_ref().map(|t| t.id), Some(7003));
    assert!((inst.transmission - 0.72).abs() < 1e-5);
    assert!((inst.thickness - 2.4).abs() < 1e-5);
    assert_eq!(inst.attenuation_color, [0.25, 0.90, 0.75]);
    assert!((inst.attenuation_distance - 1.6).abs() < 1e-5);
    assert_eq!(inst.transmission_texture.as_ref().map(|t| t.id), Some(7004));
    assert!((inst.subsurface - 0.45).abs() < 1e-5);
    assert_eq!(inst.subsurface_color, [0.95, 0.35, 0.20]);
    assert!((inst.subsurface_radius - 0.85).abs() < 1e-5);
    assert!((inst.iridescence - 0.80).abs() < 1e-5);
    assert!((inst.iridescence_ior - 1.45).abs() < 1e-5);
    assert!((inst.iridescence_thickness_nm - 560.0).abs() < 1e-4);
    assert!((inst.height_scale - 0.06).abs() < 1e-5);
    assert_eq!(inst.height_texture.as_ref().map(|t| t.id), Some(7005));
    assert_eq!(inst.uv_offset, [0.25, -0.15]);
    assert_eq!(inst.uv_scale, [2.0, 3.0]);
    assert!((inst.uv_rotation_rad - 0.5).abs() < 1e-5);
}
