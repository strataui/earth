mod dem_morph_tests {
    use super::super::{EarthViewport, RetainedTerrainBuilder};
    use crate::geodesy::{Geodetic, TileKey};
    use crate::scene::{EarthInput, SurfaceMode};
    use crate::tiles::{MemoryTileSource, TileElevation};
    use std::collections::HashSet;
    use std::time::Duration;

    #[test]
    fn dem_upgrade_morphs_smoothly_over_250ms_and_bumps_elev_rev() {
        let mut builder = RetainedTerrainBuilder::new();
        let mut src = MemoryTileSource::new();
        let mut input = EarthInput::default();
        input.surface_mode = SurfaceMode::QuadtreeLod;
        input.elevation_enabled = true;
        input.camera.focus = Geodetic::new(37.82, -122.50, 0.0);
        input.camera.eye_offset_m = [0.0, -3_000.0, 4_000.0];
        input.max_tile_level = 10;

        // Frame 1: no DEMs loaded yet -> flat tiles, no active morphs.
        let (f1, _) = builder.build_frame(&input, &mut src, 1, true);
        assert!(!f1.instances.is_empty(), "expected visible tiles");
        assert!(!builder.has_active_elev_morphs());
        let rev_flat = builder.elev_revision();

        // Populate a 240 m coastal ridge DEM for every currently visible leaf.
        let ridge = TileElevation {
            width: 4,
            height: 4,
            heights_m: vec![240.0; 16],
        };
        for inst in &f1.instances {
            src.insert_elevation(
                TileKey::new(inst.key.level, inst.key.col, inst.key.row),
                ridge.clone(),
            );
        }

        // Frame 2 (t ~= 0 ms): morph starts immediately, intermediate heights, elev_rev bumps.
        let (_f2, _) = builder.build_frame(&input, &mut src, 2, true);
        assert!(
            builder.has_active_elev_morphs(),
            "expected smooth DEM morph to start on 0 m -> 240 m upgrade"
        );
        assert!(
            !builder.frame_cache_valid_for_fast_path(&input),
            "fast path must stay disabled while DEM morph is active"
        );
        let rev_morphing = builder.elev_revision();
        assert!(rev_morphing > rev_flat);

        // Wait past the 250 ms morph duration and rebuild: morph settles cleanly to target.
        std::thread::sleep(Duration::from_millis(265));
        let (_f3, _) = builder.build_frame(&input, &mut src, 3, true);
        assert!(
            !builder.has_active_elev_morphs(),
            "DEM morph must settle after 250 ms"
        );
        let rev_settled = builder.elev_revision();
        assert!(rev_settled >= rev_morphing);
        let snap = builder
            .ground_snapshot
            .as_ref()
            .unwrap()
            .read()
            .unwrap()
            .clone();
        assert!(
            snap.sample_elevation_m(37.82, -122.50) > 200.0,
            "settled ground snapshot must reflect live 240 m DEM"
        );
    }

    #[test]
    fn ocean_off_disables_gpu_ocean_and_splashes_even_when_plugin_is_registered() {
        let mut input = EarthInput::default();
        input.ocean_waves.enabled = false;
        let mut vp = EarthViewport::new(&input, Box::new(crate::tiles::MemoryTileSource::new()));
        // Standard plugin registry registers OceanWavesPlugin with enabled=true,
        // yet Ocean: Off (input.ocean_waves.enabled == false) MUST keep GPU ocean disabled!
        vp.sync_gpu_extension_state(None);
        {
            let st = vp.gpu_ext_state.read().unwrap();
            assert!(
                !st.ocean.enabled,
                "GPU ocean must remain OFF when ocean_waves.enabled == false"
            );
            assert!(
                !st.splashes.enabled,
                "GPU cliff splashes must remain OFF when ocean_waves.enabled == false"
            );
        }

        vp.set_ocean_waves_enabled(true);
        {
            let st = vp.gpu_ext_state.read().unwrap();
            assert!(st.ocean.enabled, "GPU ocean must enable on toggle ON");
            assert!(st.splashes.enabled, "GPU splashes must enable on toggle ON");
        }

        vp.set_ocean_waves_enabled(false);
        {
            let st = vp.gpu_ext_state.read().unwrap();
            assert!(
                !st.ocean.enabled,
                "GPU ocean must immediately turn OFF on toggle OFF"
            );
            assert!(
                !st.splashes.enabled,
                "GPU splashes must immediately turn OFF on toggle OFF"
            );
        }
    }

    #[test]
    fn passive_ground_elevation_refinement_never_resets_idle_high_res() {
        let mut input = EarthInput::default();
        input.idle_high_res.enabled = true;
        input.idle_high_res.idle_delay_s = 0.45;
        let mut orbit = crate::controller::EarthOrbitController::new();
        orbit.set_viewport_size(1440.0, 900.0);
        orbit.jump_to(17.6165, -101.5453, 8_000.0, 20.0, 55.0);
        let (init_cam, init_up) = orbit.to_camera_and_up(false, 120.0);
        input.camera = init_cam;
        input.camera_up_ecef = init_up;

        let mut vp = EarthViewport::new(&input, Box::new(crate::tiles::MemoryTileSource::new()));
        // Settle focus_ground_m to coarse DEM height (120 m).
        for _ in 0..30 {
            let _ = orbit.step_damping_detailed(0.05, false, |_, _| 120.0);
        }
        // Advance stationary idle refinement through stage 1 -> stage 2.
        for _ in 0..10 {
            vp.step_idle_refinement(0.15, false);
        }
        assert_eq!(vp.idle_refinement_stage(), 2);

        // Now a finer z14 DEM tile arrives and refines focus ground elevation from 120 m -> 128.5 m!
        let (dirty, motion_active) = orbit.step_damping_detailed(0.016, false, |_, _| 128.5);
        assert!(dirty, "ground height easing must still repaint GPU camera");
        assert!(
            !motion_active,
            "passive DEM ground settling must NOT be classified as active user camera motion"
        );

        let (refined_cam, refined_up) = orbit.to_camera_and_up(false, orbit.focus_ground_m);
        vp.update_camera_with_up(&refined_cam, refined_up, 1440.0, 900.0);
        vp.step_idle_refinement(0.016, false);
        assert_eq!(
            vp.idle_refinement_stage(),
            2,
            "passive focus.height_m refinement must NEVER reset Idle Hi-Res back to stage 0"
        );

        // Actual user pan (lat_deg change) MUST still reset Idle Hi-Res back to stage 0 immediately.
        let mut panned_cam = refined_cam;
        panned_cam.focus.lat_deg += 0.01;
        vp.update_camera_with_up(&panned_cam, refined_up, 1440.0, 900.0);
        assert_eq!(
            vp.idle_refinement_stage(),
            0,
            "real geographic pan must immediately reset Idle Hi-Res stage to 0"
        );
    }

    fn solid_tile_image(rgba: [u8; 4]) -> crate::tiles::TileImage {
        let mut pixels = Vec::with_capacity(4 * 4 * 4);
        for _ in 0..16 {
            pixels.extend_from_slice(&rgba);
        }
        crate::tiles::TileImage {
            width: 4,
            height: 4,
            pixels,
        }
    }

    #[test]
    fn gpu_tile_crossfade_enabled_by_default_blends_and_settles() {
        let default_input = EarthInput::default();
        assert!(
            default_input.tile_crossfade_enabled,
            "GPU tile crossfade must be enabled by default"
        );
        assert_eq!(default_input.tile_crossfade_ms, 280);

        let mut input = EarthInput::globe().with_tile_crossfade_ms(60);
        input.elevation_enabled = false;
        input.camera.focus = Geodetic::new(37.82, -122.50, 0.0);
        input.camera.eye_offset_m = [0.0, 0.0, 45_000.0];

        let mut src = crate::tiles::MemoryTileSource::new();
        src.insert_imagery(TileKey::new(0, 0, 0), solid_tile_image([220, 40, 40, 255]));

        let mut builder = RetainedTerrainBuilder::new();
        // Frame 1: every visible leaf resolves the z=0 ancestor fallback.
        let (f1, _) = builder.build_frame(&input, &mut src, 1, true);
        assert!(!f1.instances.is_empty());
        assert!(!builder.has_active_imagery_crossfades());
        let parent_tex_id = f1.instances[0].texture_id.expect("z=0 texture present");
        assert!(f1
            .instances
            .iter()
            .all(|i| i.blend_texture_id.is_none() && (i.blend_alpha - 1.0).abs() < 1e-6));

        // Now deliver finer leaf imagery for every visible tile.
        for inst in &f1.instances {
            let k = TileKey::new(inst.key.level, inst.key.col, inst.key.row);
            if k.level > 0 {
                src.insert_imagery(k, solid_tile_image([40, 120, 240, 255]));
            }
        }

        // Frame 2 (t ~= 0 ms): crossfade starts cleanly from z=0 parent to child imagery.
        let (f2, _) = builder.build_frame(&input, &mut src, 2, true);
        assert!(
            builder.has_active_imagery_crossfades(),
            "upgrading ancestor fallback to exact leaf must start GPU crossfade"
        );
        assert!(
            !builder.frame_cache_valid_for_fast_path(&input),
            "fast path must stay disabled while GPU crossfade is active"
        );
        let fading: Vec<_> = f2
            .instances
            .iter()
            .filter(|i| i.blend_texture_id.is_some())
            .collect();
        assert!(
            !fading.is_empty(),
            "upgraded instances must carry blend_texture_id"
        );
        assert!(
            fading
                .iter()
                .all(|i| i.blend_texture_id == Some(parent_tex_id) && i.blend_alpha < 0.99),
            "fading instances must reference outgoing parent texture with alpha < 1"
        );
        assert!(
            f2.textures.iter().any(|t| t.id == parent_tex_id),
            "outgoing parent texture must stay resident in frame.textures while fading"
        );
        let alpha_start = fading[0].blend_alpha;

        // Mid-fade progression (~30 ms of 60 ms).
        std::thread::sleep(Duration::from_millis(30));
        let (f3, _) = builder.build_frame(&input, &mut src, 3, true);
        let mid_inst = f3
            .instances
            .iter()
            .find(|i| i.key == fading[0].key)
            .expect("tracked tile still visible");
        assert!(
            mid_inst.blend_alpha > alpha_start,
            "crossfade alpha must progress smoothly over time: start={alpha_start}, mid={}",
            mid_inst.blend_alpha
        );

        // Wait past duration -> settles cleanly with zero active crossfades.
        std::thread::sleep(Duration::from_millis(55));
        let (f4, _) = builder.build_frame(&input, &mut src, 4, true);
        assert!(
            !builder.has_active_imagery_crossfades(),
            "GPU crossfade must settle cleanly once duration elapses"
        );
        assert!(
            f4.instances
                .iter()
                .all(|i| i.blend_texture_id.is_none() && (i.blend_alpha - 1.0).abs() < 1e-6),
            "settled tiles must emit blend_texture_id=None and blend_alpha=1.0"
        );
    }

    #[test]
    fn gpu_tile_crossfade_disabled_swaps_instantaneously() {
        let mut input = EarthInput::globe().with_tile_crossfade(false);
        input.elevation_enabled = false;
        input.camera.focus = Geodetic::new(37.82, -122.50, 0.0);
        input.camera.eye_offset_m = [0.0, 0.0, 45_000.0];

        let mut src = crate::tiles::MemoryTileSource::new();
        src.insert_imagery(TileKey::new(0, 0, 0), solid_tile_image([220, 40, 40, 255]));

        let mut builder = RetainedTerrainBuilder::new();
        let (f1, _) = builder.build_frame(&input, &mut src, 1, true);
        for inst in &f1.instances {
            let k = TileKey::new(inst.key.level, inst.key.col, inst.key.row);
            if k.level > 0 {
                src.insert_imagery(k, solid_tile_image([40, 120, 240, 255]));
            }
        }

        let (f2, _) = builder.build_frame(&input, &mut src, 2, true);
        assert!(
            !builder.has_active_imagery_crossfades(),
            "disabling tile_crossfade_enabled must never start crossfades"
        );
        assert!(
            f2.instances
                .iter()
                .all(|i| i.blend_texture_id.is_none() && (i.blend_alpha - 1.0).abs() < 1e-6),
            "disabled crossfade must swap instantaneously with blend_alpha=1.0"
        );
    }

    #[test]
    fn gpu_tile_crossfade_triggers_on_quadtree_subdivision_split() {
        let mut input = EarthInput::globe().with_tile_crossfade_ms(200);
        input.elevation_enabled = false;
        input.camera.focus = Geodetic::new(37.82, -122.50, 0.0);
        input.camera.eye_offset_m = [0.0, 0.0, 120_000.0];

        let mut src = crate::tiles::MemoryTileSource::new();
        src.insert_imagery(TileKey::new(0, 0, 0), solid_tile_image([80, 80, 80, 255]));

        let mut builder = RetainedTerrainBuilder::new();
        // Discover coarse leaves at 120 km altitude and populate exact parent imagery + cached child imagery.
        let (probe_frame, _) = builder.build_frame(&input, &mut src, 1, true);
        for inst in &probe_frame.instances {
            let parent = TileKey::new(inst.key.level, inst.key.col, inst.key.row);
            src.insert_imagery(parent, solid_tile_image([200, 60, 40, 255]));
            for q in 0..4u8 {
                if let Some(child) = parent.child(q) {
                    src.insert_imagery(child, solid_tile_image([40, 200, 110, 255]));
                }
            }
        }
        // Rebuild cleanly with a fresh builder so Frame 1 settles on parent leaves with red imagery.
        let mut builder = RetainedTerrainBuilder::new();
        let (f1, _) = builder.build_frame(&input, &mut src, 1, true);
        assert!(!builder.has_active_imagery_crossfades());
        let parent_tex_ids: HashSet<u64> =
            f1.instances.iter().filter_map(|i| i.texture_id).collect();
        let max_z1 = f1.instances.iter().map(|i| i.key.level).max().unwrap_or(0);

        // Zoom in 2x so quadtree subdivides parent leaves into already-cached child leaves.
        input.camera.eye_offset_m = [0.0, 0.0, 55_000.0];
        let (f2, _) = builder.build_frame(&input, &mut src, 2, true);
        let max_z2 = f2.instances.iter().map(|i| i.key.level).max().unwrap_or(0);
        assert!(
            max_z2 > max_z1,
            "zooming in must subdivide quadtree leaves: z1={max_z1}, z2={max_z2}"
        );
        assert!(
            builder.has_active_imagery_crossfades(),
            "quadtree subdivision into cached children must trigger parent->child GPU crossfade"
        );
        let split_fading = f2.instances.iter().any(|i| {
            i.key.level > max_z1
                && i.blend_texture_id
                    .is_some_and(|bt| parent_tex_ids.contains(&bt))
                && i.blend_alpha < 0.99
        });
        assert!(
            split_fading,
            "subdivided children must blend from their previous-frame parent leaf texture"
        );
    }
}
