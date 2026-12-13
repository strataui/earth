use std::sync::{Arc, Mutex};

use strata_earth::{
    classify_non_land_water, CelestialPlugin, CityLightsPlugin, EarthCamera,
    EarthDynamicOverlayContext, EarthInput, EarthPlugin, EarthPluginFrameContext, EarthPluginHooks,
    EarthPluginRegistry, EarthTextureInjector, EarthTileBuildContext, EarthViewport,
    EarthWorldBuildContext, Geodetic, LoadedTileImagerySnapshot, MemoryTileSource,
    OceanWavesConfig, OceanWavesPlugin, PrecipitationConfig, PrecipitationMode,
    PrecipitationPlugin, RetainedTerrainBuilder, SatellitesPlugin, TileKey, TileProjection,
    TileSource, WeatherPlugin,
};
use strata_render::scene3d::{
    RetainedCameraUniforms, RetainedDynamicMesh, RetainedEnvironmentAssets, RetainedTileInstance,
    RetainedTileTexture, RteTileVertex,
};

struct NightTrackingSource {
    inner: MemoryTileSource,
    night_requests: Arc<Mutex<Vec<TileKey>>>,
}

impl TileSource for NightTrackingSource {
    fn imagery(
        &mut self,
        key: TileKey,
    ) -> Result<Option<strata_earth::TileImage>, strata_earth::TileError> {
        self.inner.imagery(key)
    }

    fn night_lights(
        &mut self,
        key: TileKey,
    ) -> Result<Option<strata_earth::TileImage>, strata_earth::TileError> {
        self.night_requests.lock().unwrap().push(key);
        self.inner.night_lights(key)
    }

    fn elevation(
        &mut self,
        key: TileKey,
    ) -> Result<Option<strata_earth::TileElevation>, strata_earth::TileError> {
        self.inner.elevation(key)
    }

    fn peek_cached_imagery(&self, key: TileKey) -> Option<strata_earth::TileImage> {
        self.inner.peek_cached_imagery(key)
    }

    fn peek_cached_night_lights(&self, key: TileKey) -> Option<strata_earth::TileImage> {
        self.inner.peek_cached_night_lights(key)
    }

    fn peek_cached_elevation(&self, key: TileKey) -> Option<strata_earth::TileElevation> {
        self.inner.peek_cached_elevation(key)
    }
}

fn input_at(lat_deg: f64, lon_deg: f64, range_m: f64) -> EarthInput {
    let mut input = EarthInput::default();
    input.camera = EarthCamera {
        focus: Geodetic::new(lat_deg, lon_deg, 0.0),
        eye_offset_m: [0.0, 0.0, range_m],
        ..Default::default()
    };
    input.elevation_enabled = false;
    input.layers.labels = false;
    input
}

#[test]
fn ocean_waves_emit_animated_gerstner_meshes_over_sea_and_skip_inland() {
    // Open Pacific Ocean near Hawaii
    let mut sea_input = input_at(24.0, -156.0, 8_000.0);
    sea_input.ocean_waves = OceanWavesConfig::enabled().with_wind(12.0, 90.0);
    let mut vp = EarthViewport::new(&sea_input, Box::new(MemoryTileSource::default()));
    vp.sync_now();

    let frame0 = vp
        .retained_scene()
        .snapshot_terrain()
        .expect("retained frame");
    let ocean0 = frame0
        .ocean
        .as_ref()
        .expect("GPU RetainedOceanSurface must be emitted over open Pacific");
    assert!(ocean0.enabled);
    assert!(ocean0.alt_fade > 0.9);
    assert!((ocean0.train_a.wind_speed_mps - 12.0).abs() < 0.05);
    assert!(
        frame0
            .dynamic_meshes
            .iter()
            .all(|m| m.id != 0xE47A_0C01 && m.id != 0xE47A_0C02 && m.id != 0xE47A_0C03),
        "legacy CPU polygon ocean meshes must not be emitted"
    );
    let phase0 = ocean0.train_a.phase_time_s;

    // Ticking animation advances GPU wave phase in O(1) without rebuilding dynamic meshes
    assert!(vp.step_dynamic_overlays(0.25, false));
    let frame1 = vp
        .retained_scene()
        .snapshot_terrain()
        .expect("updated frame");
    let ocean1 = frame1
        .ocean
        .as_ref()
        .expect("GPU ocean surface after animation step");
    assert!(
        ocean1.train_a.phase_time_s > phase0,
        "GPU ocean wave train phase must advance across animation ticks ({} -> {})",
        phase0,
        ocean1.train_a.phase_time_s
    );

    // Turning ocean waves off clears GPU ocean surface immediately
    vp.set_ocean_waves_enabled(false);
    let frame_off = vp
        .retained_scene()
        .snapshot_terrain()
        .expect("frame after disable");
    assert!(
        frame_off.ocean.is_none(),
        "disabling OceanWaves must clear RetainedTerrainFrame::ocean cleanly"
    );

    // Deep inland North America (Denver) must skip GPU ocean shading cleanly even when enabled
    let mut land_input = input_at(39.7392, -104.9903, 8_000.0);
    land_input.ocean_waves = OceanWavesConfig::enabled();
    let vp_land = EarthViewport::new(&land_input, Box::new(MemoryTileSource::default()));
    vp_land.sync_now();
    let land_frame = vp_land
        .retained_scene()
        .snapshot_terrain()
        .expect("inland frame");
    assert!(
        land_frame.ocean.is_none(),
        "deep inland continent must skip GPU ocean surface cleanly"
    );
}

#[test]
fn coastal_imagery_and_elevation_refine_non_land_wave_masking() {
    // Construct a coastal tile with blue water on West half and green/sandy land on East half
    let tile = TileKey::new(12, 655, 1582); // near San Francisco / Marin coast
    let w = 16u32;
    let h = 16u32;
    let mut rgba = vec![0u8; (w * h * 4) as usize];
    for py in 0..h {
        for px in 0..w {
            let idx = ((py * w + px) * 4) as usize;
            if px < w / 2 {
                // Ocean / Bay water pixel (blue/teal)
                rgba[idx] = 24;
                rgba[idx + 1] = 66;
                rgba[idx + 2] = 104;
                rgba[idx + 3] = 255;
            } else {
                // Land pixel (warm tan / coastal bluff)
                rgba[idx] = 152;
                rgba[idx + 1] = 136;
                rgba[idx + 2] = 98;
                rgba[idx + 3] = 255;
            }
        }
    }
    let snap = LoadedTileImagerySnapshot {
        projection: TileProjection::WebMercator,
        tiles: vec![(
            tile,
            Arc::new(RetainedTileTexture {
                id: 42,
                revision: 1,
                width: w,
                height: h,
                rgba8: Arc::new(rgba),
            }),
        )],
    };

    let b = strata_earth::tile_bounds_mercator(tile);
    let mid_lat = (b.lat0 + b.lat1) * 0.5;
    let west_lon = b.lon0 + (b.lon1 - b.lon0) * 0.20;
    let east_lon = b.lon0 + (b.lon1 - b.lon0) * 0.80;

    let water_score = classify_non_land_water(mid_lat, west_lon, 0.0, Some(&snap));
    let land_score_color = classify_non_land_water(mid_lat, east_lon, 0.0, Some(&snap));
    let land_score_elev = classify_non_land_water(mid_lat, west_lon, 18.0, Some(&snap));

    assert!(
        water_score > 0.6,
        "coastal ocean pixels at 0m elevation must classify as water, got {water_score}"
    );
    assert!(
        land_score_color < 0.05,
        "coastal tan/land imagery pixels must reject ocean waves, got {land_score_color}"
    );
    assert!(
        land_score_elev < 0.01,
        "elevated terrain above sea level must reject ocean waves, got {land_score_elev}"
    );
}

#[test]
fn city_lights_plugin_controls_gpu_intensity_and_skips_night_tile_requests_when_unplugged() {
    let night_requests = Arc::new(Mutex::new(Vec::new()));
    let mut source = NightTrackingSource {
        inner: MemoryTileSource::default(),
        night_requests: Arc::clone(&night_requests),
    };
    let mut input = input_at(35.0, -100.0, 1_200_000.0);
    input.space.day_night_lighting = true;
    input.space.city_lights = true;
    input.space.city_lights_intensity = 1.1;

    let mut builder = RetainedTerrainBuilder::new();
    let (frame_on, _) = builder.build_frame(&input, &mut source, 1, true);
    assert!(
        frame_on.camera.city_lights_intensity > 0.5,
        "CityLightsPlugin active should enable shader city lights intensity"
    );
    assert!(
        !night_requests.lock().unwrap().is_empty(),
        "CityLightsPlugin active should resolve/request night tiles"
    );

    // Disable or unplug CityLightsPlugin: shader uniform drops to 0.0 AND zero night tile requests fire
    night_requests.lock().unwrap().clear();
    assert!(builder.remove_plugin(CityLightsPlugin::ID));
    let (frame_unplugged, _) = builder.build_frame(&input, &mut source, 2, true);
    assert_eq!(
        frame_unplugged.camera.city_lights_intensity, 0.0,
        "Unplugging CityLightsPlugin must zero out city_lights_intensity"
    );
    assert!(
        night_requests.lock().unwrap().is_empty(),
        "Unplugging CityLightsPlugin must prevent night tile fetches cleanly"
    );
    assert!(
        frame_unplugged
            .instances
            .iter()
            .all(|inst| inst.night_texture_id.is_none()),
        "Unplugged CityLightsPlugin must not bind night textures"
    );

    // Re-plugging CityLightsPlugin restores normal night-light operation immediately
    builder.register_plugin(CityLightsPlugin::new(true, 1.5));
    let (frame_replugged, _) = builder.build_frame(&input, &mut source, 3, true);
    assert!(frame_replugged.camera.city_lights_intensity > frame_on.camera.city_lights_intensity);
}

#[test]
fn custom_plugin_mid_work_injection_hooks_every_world_pipeline_stage() {
    #[derive(Clone)]
    struct TracePlugin {
        stages: Arc<Mutex<Vec<&'static str>>>,
        custom_mesh_id: u64,
    }

    impl EarthPlugin for TracePlugin {
        fn id(&self) -> &'static str {
            "custom_trace_injector"
        }

        fn hooks(&self) -> EarthPluginHooks {
            EarthPluginHooks::ALL
        }

        fn wants_animation_tick(&self, _ctx: &EarthPluginFrameContext<'_>) -> bool {
            true
        }

        fn on_tick(&mut self, _dt_s: f64, _ctx: &EarthPluginFrameContext<'_>) -> bool {
            self.stages.lock().unwrap().push("TICK");
            true
        }

        fn on_prepare_camera(
            &mut self,
            _ctx: &EarthPluginFrameContext<'_>,
            camera: &mut RetainedCameraUniforms,
        ) {
            self.stages.lock().unwrap().push("CAMERA");
            camera.stars_intensity *= 1.25;
        }

        fn on_prepare_environment(
            &mut self,
            _ctx: &EarthPluginFrameContext<'_>,
            _env: &mut RetainedEnvironmentAssets,
        ) {
            self.stages.lock().unwrap().push("ENVIRONMENT");
        }

        fn on_tile_begin(&mut self, ctx: &mut EarthTileBuildContext<'_>) {
            let mut st = self.stages.lock().unwrap();
            if st.last().copied() != Some("TILE_BEGIN") {
                st.push("TILE_BEGIN");
            }
            ctx.elevation_enabled = false;
        }

        fn on_tile_instance(
            &mut self,
            ctx: &EarthTileBuildContext<'_>,
            instance: &mut RetainedTileInstance,
            textures: &mut EarthTextureInjector<'_>,
        ) {
            let mut st = self.stages.lock().unwrap();
            if st.last().copied() != Some("TILE_INSTANCE") {
                st.push("TILE_INSTANCE");
            }
            let (tid, trev) = textures.inject_texture(
                0xABCD_0001,
                2,
                2,
                vec![
                    255, 64, 32, 255, 255, 64, 32, 255, 255, 64, 32, 255, 255, 64, 32, 255,
                ],
            );
            if ctx.key.x % 2 == 0 {
                instance.texture_id = Some(tid);
                instance.texture_revision = trev;
                instance.tint = [0.25, 0.85, 0.95, 1.0];
            }
        }

        fn on_world_build(&mut self, ctx: &mut EarthWorldBuildContext<'_>) {
            self.stages.lock().unwrap().push("WORLD_BUILD");
            assert!(!ctx.visible_leaves.is_empty());
            ctx.dynamic_meshes.push(RetainedDynamicMesh {
                id: self.custom_mesh_id,
                revision: 1,
                anchor_ecef: [0.0, 0.0, 6_378_137.0],
                vertices: Arc::new(vec![RteTileVertex {
                    pos_u: [0.0, 0.0, 10.0, 0.0],
                    norm_v: [0.0, 0.0, 1.0, 0.0],
                }]),
                indices: Arc::new(vec![0, 0, 0]),
                color: [1.0, 0.2, 0.4, 1.0],
                unlit: true,
            });
        }

        fn on_dynamic_overlays(
            &mut self,
            _ctx: &mut EarthDynamicOverlayContext<'_>,
            dynamic_meshes: &mut Vec<RetainedDynamicMesh>,
        ) {
            self.stages.lock().unwrap().push("DYNAMIC_OVERLAYS");
            dynamic_meshes.push(RetainedDynamicMesh {
                id: self.custom_mesh_id + 1,
                revision: 1,
                anchor_ecef: [0.0, 0.0, 6_378_137.0],
                vertices: Arc::new(vec![RteTileVertex {
                    pos_u: [1.0, 0.0, 10.0, 0.0],
                    norm_v: [0.0, 0.0, 1.0, 0.0],
                }]),
                indices: Arc::new(vec![0, 0, 0]),
                color: [0.2, 1.0, 0.4, 1.0],
                unlit: true,
            });
        }
    }

    let stages = Arc::new(Mutex::new(Vec::new()));
    let plugin = TracePlugin {
        stages: Arc::clone(&stages),
        custom_mesh_id: 0xDEAD_BEEF_0000,
    };

    let mut builder = RetainedTerrainBuilder::new();
    builder.register_plugin(plugin);
    let mut source = MemoryTileSource::default();
    let input = input_at(37.7749, -122.4194, 5_000_000.0);
    let (frame, _) = builder.build_frame(&input, &mut source, 1, true);

    let recorded = stages.lock().unwrap().clone();
    assert_eq!(
        recorded,
        vec![
            "CAMERA",
            "ENVIRONMENT",
            "TILE_BEGIN",
            "TILE_INSTANCE",
            "WORLD_BUILD",
            "DYNAMIC_OVERLAYS"
        ],
        "expected exact mid-work pipeline stage execution order"
    );
    assert!(
        frame
            .instances
            .iter()
            .any(|inst| inst.tint == [0.25, 0.85, 0.95, 1.0] && inst.texture_id.is_some()),
        "mid-work TILE_INSTANCE texture & tint injection must apply cleanly"
    );
    assert!(
        frame
            .textures
            .iter()
            .any(|t| t.width == 2 && t.height == 2 && t.rgba8[0] == 255 && t.rgba8[1] == 64),
        "injected plugin texture must be uploaded with RetainedTerrainFrame"
    );
    assert!(
        frame
            .dynamic_meshes
            .iter()
            .any(|m| m.id == 0xDEAD_BEEF_0000)
            && frame
                .dynamic_meshes
                .iter()
                .any(|m| m.id == 0xDEAD_BEEF_0001),
        "mid-work WORLD_BUILD and DYNAMIC_OVERLAYS meshes must both appear in frame"
    );
}

#[test]
fn empty_plugin_registry_starts_clean_and_allows_selective_composition() {
    let input = {
        let mut inp = input_at(37.7749, -122.4194, 2_500.0);
        inp.view_morph = 0.0;
        inp.seamless_25d = true;
        inp.space.stars_visible = true;
        inp.space.city_lights = true;
        inp.precipitation = PrecipitationConfig {
            enabled: true,
            mode: PrecipitationMode::Rain,
            ..PrecipitationConfig::default()
        };
        inp.ocean_waves = OceanWavesConfig::enabled();
        inp
    };

    let empty = EarthPluginRegistry::empty();
    let mut bare_builder = RetainedTerrainBuilder::new();
    bare_builder.set_plugins(empty.clone());
    let mut source = MemoryTileSource::default();
    let (bare_frame, _) = bare_builder.build_frame(&input, &mut source, 1, true);
    assert_eq!(bare_frame.camera.day_night_strength, 0.0);
    assert_eq!(bare_frame.camera.city_lights_intensity, 0.0);
    assert_eq!(bare_frame.camera.local_cloud_opacity, 0.0);
    assert!(!bare_frame.camera.stars_visible);
    assert!(bare_frame.dynamic_meshes.is_empty());
    assert!(bare_frame.particle_layers.is_empty());

    // Plug in ONLY WeatherPlugin + PrecipitationPlugin + OceanWavesPlugin + SatellitesPlugin + CelestialPlugin selectively
    empty.register(CelestialPlugin::default());
    empty.register(WeatherPlugin::default());
    empty.register(PrecipitationPlugin::default());
    empty.register(SatellitesPlugin::default());
    empty.register(OceanWavesPlugin::default());
    let (composed, _) = bare_builder.build_frame(&input, &mut source, 2, true);
    assert!(composed.camera.stars_visible);
    assert_eq!(composed.camera.city_lights_intensity, 0.0);
    assert!(
        composed.camera.local_cloud_opacity > 0.5,
        "WeatherPlugin should activate 2.5D cloud texture layer when selectively plugged"
    );
    assert!(
        !composed.particle_layers.is_empty(),
        "PrecipitationPlugin should emit GPU 2D rain particle layers when selectively plugged"
    );
}

#[cfg(feature = "widget")]
#[test]
fn earth_view_component_supports_world_plugins_and_ui_overlay_plugins() {
    use strata::prelude::*;
    use strata_earth::{EarthOverlayContext, EarthOverlayPlugin, EarthView};

    struct CustomPinOverlay {
        rendered_coords: Arc<Mutex<Option<(f32, f32)>>>,
    }

    impl EarthOverlayPlugin for CustomPinOverlay {
        fn id(&self) -> &'static str {
            "custom_sf_pin"
        }

        fn render(&self, ctx: &EarthOverlayContext<'_>) -> Option<View> {
            let (sx, sy) = ctx.project_geodetic(37.7749, -122.4194, 0.0)?;
            *self.rendered_coords.lock().unwrap() = Some((sx, sy));
            Some(rsx! {
                <div
                    class="absolute px-2 py-1 rounded bg-emerald-500 text-white text-xs"
                    style={format!("left: {:.1}px; top: {:.1}px;", sx, sy)}
                >
                    <span>"Custom Beacon"</span>
                </div>
            })
        }
    }

    let coords = Arc::new(Mutex::new(None));
    let mut input = input_at(37.7749, -122.4194, 4_000.0);
    input.viewport = strata::layout::Rect::new(0.0, 0.0, 1024.0, 768.0);
    let earth = EarthView::new(&input, Box::new(MemoryTileSource::default()))
        .with_ocean_waves(OceanWavesConfig::enabled())
        .with_overlay_plugin(CustomPinOverlay {
            rendered_coords: Arc::clone(&coords),
        });
    earth.with_state_mut(|st| {
        st.orbit.set_viewport_size(1024.0, 768.0);
        st.orbit.jump_to(37.7749, -122.4194, 4_000.0, 0.0, 0.0);
        st.sync_camera();
    });

    let _view = earth.view();
    let projected = coords
        .lock()
        .unwrap()
        .expect("custom overlay plugin must project center pin");
    assert!(
        (projected.0 - 512.0).abs() < 4.0 && (projected.1 - 384.0).abs() < 4.0,
        "center coordinate must project near viewport center (512, 384), got {projected:?}"
    );
    assert_eq!(earth.is_plugin_enabled("ocean_waves"), Some(true));
    assert!(earth.remove_plugin("city_lights"));
    assert_eq!(earth.is_plugin_enabled("city_lights"), None);
}

#[test]
fn standard_plugins_preserve_space_and_terrain_parity() {
    let input = input_at(26.0, 16.0, 13_500_000.0);
    let cam_stateless = RetainedTerrainBuilder::camera_from_input(&input);
    let std_reg = EarthPluginRegistry::standard();
    let cam_plugins = RetainedTerrainBuilder::camera_from_input_with_plugins(
        &input,
        &std_reg,
        input.weather.weather_time_s,
        0,
        false,
    );
    assert_eq!(cam_stateless, cam_plugins);
    assert!(cam_plugins.stars_visible);
    assert!(cam_plugins.day_night_strength > 0.9);
    assert!(cam_plugins.city_lights_intensity > 0.9);
    assert!(cam_plugins.cloud_layer_opacity > 0.1);

    let vp = EarthViewport::new(&input, Box::new(MemoryTileSource::default()));
    vp.sync_now();
    let frame = vp
        .retained_scene()
        .snapshot_terrain()
        .expect("default EarthViewport frame");
    assert_eq!(frame.camera, cam_stateless);
    assert!(!frame.instances.is_empty(), "terrain tiles must emit");
    let env = frame.environment.as_ref().expect("environment assets");
    assert!(env.land_mask.is_some());
    assert!(env.cloud_map.is_some());
    assert!(env.stars.as_ref().is_some_and(|s| s.len() > 8_000));
}

#[test]
fn mode_2d_separates_lighting_sets_tiles_unlit_and_bypasses_ocean_while_3d_ocean_reaches_high_altitude(
) {
    let mut input = input_at(24.0, -156.0, 2_000.0);
    input.ocean_waves = OceanWavesConfig::enabled();
    let mut vp = EarthViewport::new(&input, Box::new(MemoryTileSource::default()));
    vp.sync_now();

    let frame_3d = vp
        .retained_scene()
        .snapshot_terrain()
        .expect("3d local frame");
    assert!(frame_3d.camera.local_25d_blend > 0.9);
    assert_eq!(frame_3d.camera.map_2d_morph, 0.0);
    assert!(
        frame_3d.ocean.is_some(),
        "3D local ocean must emit wave surface"
    );
    assert!(frame_3d.instances.iter().all(|i| !i.unlit));

    // Higher orbital/regional 3D altitude (~900km) still renders 3D ocean waves cleanly
    let mut orb = input_at(24.0, -156.0, 900_000.0);
    orb.ocean_waves = OceanWavesConfig::enabled();
    let vp_orb = EarthViewport::new(&orb, Box::new(MemoryTileSource::default()));
    vp_orb.sync_now();
    let frame_orb = vp_orb
        .retained_scene()
        .snapshot_terrain()
        .expect("orbital ocean frame");
    assert!(
        frame_orb.ocean.is_some(),
        "3D/2.5D ocean wave pass must remain visible up to high regional/orbital altitude (~900km)"
    );

    // Switching to Mode2D separates map_2d_morph=1.0 from lighting local_25d_blend=0.0,
    // marks all tiles unlit, and disables OceanWavesPlugin completely.
    vp.set_view_mode_immediate(strata_earth::EarthViewMode::Mode2D);
    vp.sync_now();
    let frame_2d = vp.retained_scene().snapshot_terrain().expect("2d frame");
    assert_eq!(frame_2d.camera.map_2d_morph, 1.0);
    assert_eq!(
        frame_2d.camera.local_25d_blend, 0.0,
        "Mode2D must zero lighting local_25d_blend so aerial_haze never darkens 2D imagery"
    );
    assert!(
        frame_2d.ocean.is_none(),
        "Mode2D must bypass OceanWavesPlugin"
    );
    assert!(!frame_2d.instances.is_empty());
    assert!(
        frame_2d.instances.iter().all(|i| i.unlit),
        "all tiles in Mode2D must be marked unlit=true"
    );
}

#[test]
fn close_ground_below_50m_sharpened_lod_and_runtime_set_seamless_25d_toggle() {
    let mut input = EarthInput::globe();
    input.camera = EarthCamera {
        focus: Geodetic::new(37.7749, -122.4194, 0.0),
        eye_offset_m: [0.0, 0.0, 35.0],
        ..Default::default()
    };
    input.elevation_enabled = false;
    input.layers.labels = false;
    input.tile_grid = 9;
    let mut vp = EarthViewport::new(&input, Box::new(MemoryTileSource::default()));
    assert!(vp.seamless_25d());
    vp.sync_now();

    let f_25d = vp
        .retained_scene()
        .snapshot_terrain()
        .expect("close ground 2.5d frame");
    assert!(
        f_25d.camera.local_25d_blend > 0.95,
        "with seamless_25d enabled at 35m altitude, local_25d_blend must be active"
    );
    let max_verts = f_25d
        .meshes
        .iter()
        .map(|m| m.vertices.len())
        .max()
        .unwrap_or(0);
    assert!(
        max_verts >= 33 * 33,
        "close-ground (<50m) leaves near eye must subdivide mesh grid >= 33x33 even when tile_grid=9 (got max {max_verts} verts)"
    );

    // Disabling seamless_25d at runtime takes effect cleanly without rebuilding EarthViewport
    vp.set_seamless_25d(false);
    assert!(!vp.seamless_25d());
    vp.sync_now();
    let f_no_25d = vp
        .retained_scene()
        .snapshot_terrain()
        .expect("3d without 25d");
    assert_eq!(f_no_25d.camera.local_25d_blend, 0.0);

    vp.set_seamless_25d(true);
    assert!(vp.seamless_25d());
    vp.sync_now();
    let f_re_enabled = vp
        .retained_scene()
        .snapshot_terrain()
        .expect("re-enabled 25d");
    assert!(f_re_enabled.camera.local_25d_blend > 0.95);
}

#[test]
fn ocean_pan_zoom_determinism_and_mountain_close_ground_near_plane_clamping() {
    // 1. Over Hawaii coastal water at 130m..600m range: coastal SDF keeps stable 128x128 2048m tier
    let mut input = input_at(21.27, -157.83, 130.0);
    input.ocean_waves = OceanWavesConfig::enabled().with_coastal_shoaling(true);
    let mut vp = EarthViewport::new(&input, Box::new(MemoryTileSource::default()));
    vp.sync_now();
    let f0 = vp
        .retained_scene()
        .snapshot_terrain()
        .expect("close coastal ocean");
    let oc0 = f0.ocean.as_ref().expect("ocean active at 130m");
    assert!(
        oc0.world_origin_merc_m[0].abs() > 1_000_000.0
            && oc0.world_origin_merc_m[1].abs() > 1_000_000.0,
        "world_origin_merc_m must encode global Mercator metres for invariant wave phase"
    );
    assert!(oc0.east_scale > 0.85 && oc0.east_scale < 1.0);
    assert_eq!(oc0.sdf_half_span_m, 1_024.0);
    if let Some(ref sdf) = oc0.coastal_sdf {
        assert_eq!(sdf.width, 256);
        assert_eq!(sdf.height, 256);
    }

    // Zooming from 130m -> 600m keeps exact same 2048m SDF tier without re-rasterizing or resizing
    let mut cam600 = input.camera;
    cam600.eye_offset_m = [0.0, 0.0, 600.0];
    vp.update_camera(&cam600, 1280.0, 720.0);
    let f1 = vp
        .retained_scene()
        .snapshot_terrain()
        .expect("600m coastal ocean");
    let oc1 = f1.ocean.as_ref().expect("ocean at 600m");
    assert_eq!(oc1.sdf_half_span_m, 1_024.0);

    // 2. Oblique mountain close-up at 2500m elevation must keep near plane tight (<= 3.0m)
    let mut ctrl = strata_earth::EarthOrbitController::new();
    ctrl.jump_to(45.83, 6.86, 1_000.0, 0.0, 82.0);
    let (cam, up_opt) = ctrl.to_camera_and_up_clamped(false, |_, _| 2_500.0);
    let placement =
        cam.placement_with_up(up_opt.map(|[x, y, z]| strata_render::camera64::DVec3::new(x, y, z)));
    assert!(
        placement.near_m <= 3.0,
        "high-elevation tilted camera near ground must keep near_m tight (got {})",
        placement.near_m
    );
}

#[test]
fn gpu_ocean_never_overdraws_coastal_land_beyond_sdf_and_respects_ocean_off() {
    use strata_earth::{TileElevation, TileError, TileImage, TileKey, TileSource};
    use strata_render::scene3d::Scene3D;
    use strata_render::Wgpu3DRenderer;

    struct SplitLandSeaSource;
    impl TileSource for SplitLandSeaSource {
        fn imagery(&mut self, _key: TileKey) -> Result<Option<TileImage>, TileError> {
            let w = 16u32;
            let h = 16u32;
            let mut px = vec![0u8; (w * h * 4) as usize];
            for y in 0..h {
                for x in 0..w {
                    let i = ((y * w + x) * 4) as usize;
                    if (x / 4) % 2 == 0 {
                        // Warm coastal/island sand & soil (R >> B)
                        px[i] = 168;
                        px[i + 1] = 126;
                        px[i + 2] = 82;
                        px[i + 3] = 255;
                    } else {
                        // Deep pelagic ocean blue (B >> R)
                        px[i] = 18;
                        px[i + 1] = 52;
                        px[i + 2] = 122;
                        px[i + 3] = 255;
                    }
                }
            }
            Ok(Some(TileImage {
                width: w,
                height: h,
                pixels: px,
            }))
        }

        fn elevation(&mut self, _key: TileKey) -> Result<Option<TileElevation>, TileError> {
            Ok(None)
        }
    }

    let Ok(mut renderer) = Wgpu3DRenderer::new_headless_rgba8() else {
        return;
    };

    // Mid-Pacific location (coarse 39 km/px land_mask == 0.0) with NO coastal SDF and NO elevation:
    // proves full-horizon `terrain_water_mask_view` protects flat land/islands outside SDF bounds!
    let mut input = input_at(20.0, -150.0, 2_500.0);
    input.viewport.width = 128.0;
    input.viewport.height = 128.0;
    input.elevation_enabled = false;
    input.daylight = 0.0;
    input.ocean_waves = OceanWavesConfig::default();

    let mut vp = EarthViewport::new(&input, Box::new(SplitLandSeaSource));
    vp.sync_now();

    let scene = Scene3D::new().with_retained_handle(vp.retained_scene());
    // 1. Render baseline with Ocean: Off
    let px_ocean_off = renderer
        .render_offscreen(&scene, 128, 128, true, true)
        .expect("GPU render with ocean OFF");

    // 2. Enable Ocean: On (no coastal SDF) and render 2 frames so FFT compute initializes & draws
    vp.set_ocean_waves_config(OceanWavesConfig::enabled().with_coastal_shoaling(false));
    let _ = renderer.render_offscreen(&scene, 128, 128, true, true);
    let px_ocean_on = renderer
        .render_offscreen(&scene, 128, 128, true, true)
        .expect("GPU render with ocean ON");

    let mut total_land_off = 0usize;
    let mut land_preserved = 0usize;
    let mut total_sea_off = 0usize;
    let mut sea_shaded_by_ocean = 0usize;
    for (off, on) in px_ocean_off
        .chunks_exact(4)
        .zip(px_ocean_on.chunks_exact(4))
    {
        if off[0] > off[2].saturating_add(15) {
            total_land_off += 1;
            let dr = off[0].abs_diff(on[0]);
            let dg = off[1].abs_diff(on[1]);
            let db = off[2].abs_diff(on[2]);
            if dr <= 3 && dg <= 3 && db <= 3 {
                land_preserved += 1;
            }
        } else if off[2] > off[0].saturating_add(15) {
            total_sea_off += 1;
            let dr = off[0].abs_diff(on[0]);
            let dg = off[1].abs_diff(on[1]);
            let db = off[2].abs_diff(on[2]);
            if dr > 4 || dg > 4 || db > 4 {
                sea_shaded_by_ocean += 1;
            }
        }
    }
    assert!(
        total_land_off > 1_000 && total_sea_off > 1_000,
        "expected balanced split land/sea test frame (land={total_land_off}, sea={total_sea_off})"
    );
    let land_ratio = (land_preserved as f32) / (total_land_off as f32);
    assert!(
        land_ratio > 0.99,
        "GPU ocean must NOT overwrite flat land/islands outside SDF bounds (preserved {land_preserved}/{total_land_off} = {:.1}%)",
        land_ratio * 100.0
    );
    let sea_ratio = (sea_shaded_by_ocean as f32) / (total_sea_off as f32);
    assert!(
        sea_ratio > 0.95,
        "GPU ocean must shade the sea half cleanly (shaded {sea_shaded_by_ocean}/{total_sea_off} = {:.1}%)",
        sea_ratio * 100.0
    );

    // 3. Toggling Ocean: Off again must restore exact bare terrain pixels!
    vp.set_ocean_waves_enabled(false);
    let px_ocean_off_again = renderer
        .render_offscreen(&scene, 128, 128, true, true)
        .expect("GPU render after toggling ocean OFF");
    let residual_diff = px_ocean_off
        .chunks_exact(4)
        .zip(px_ocean_off_again.chunks_exact(4))
        .filter(|(a, b)| {
            a[0].abs_diff(b[0]) > 2 || a[1].abs_diff(b[1]) > 2 || a[2].abs_diff(b[2]) > 2
        })
        .count();
    assert_eq!(
        residual_diff, 0,
        "toggling Ocean: Off must cleanly remove all GPU ocean rendering"
    );
}

#[test]
fn earth_gpu_extension_multi_device_ocean_splashes_impostors_survive_secondary_renderer_and_prune()
{
    use std::sync::{Arc, Mutex, RwLock};
    use strata_earth::{
        bake_ship_impostor_atlas, geodetic_to_ecef, CliffSplashEmitter, CliffSplashFrameInput,
        CoastalReliefSnapshot, EarthGpuExtension, EarthGpuFrameState, EarthQualityPreset,
        OceanGpuFrameInput, ShipImpostorFrameInput, ShipImpostorInstance, ShipImpostorModelSpec,
    };
    use strata_render::scene3d::{
        RetainedCameraUniforms, RetainedScene3D, RetainedTerrainFrame, Scene3D,
    };
    use strata_render::wgpu;
    use strata_render::Wgpu3DRenderer;

    let Ok(mut renderer_primary) = Wgpu3DRenderer::new_headless(wgpu::TextureFormat::Bgra8Unorm)
    else {
        return;
    };
    let Ok(mut renderer_screenshot) = Wgpu3DRenderer::new_headless_rgba8() else {
        return;
    };
    let Ok(mut renderer_pdf) = Wgpu3DRenderer::new_headless(wgpu::TextureFormat::Bgra8Unorm) else {
        return;
    };

    // Primary window uses 4x MSAA (when adapter supports it); screenshot & PDF renderers use 1x.
    renderer_primary.set_sample_count(4);

    let lat = 37.826;
    let lon = -122.525;
    let surface_ecef = geodetic_to_ecef(Geodetic::new(lat, lon, 0.0));
    let eye = geodetic_to_ecef(Geodetic::new(lat, lon - 0.002, 220.0));
    let mut cam = RetainedCameraUniforms::default();
    cam.eye_ecef = [eye.x, eye.y, eye.z];
    cam.sun_dir = [0.4, 0.5, 0.76];
    cam.sun_color = [1.0, 0.96, 0.90];
    cam.ambient_color = [0.26, 0.32, 0.42];
    cam.view_proj_rte = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0001, 0.0],
        [0.0, 0.0, 0.5, 1.0],
    ];

    let relief = Arc::new(CoastalReliefSnapshot {
        revision: 11,
        resolution: 4,
        center_geo: (lat, lon),
        half_span_m: 1024.0,
        relief_rgba8: Arc::new(vec![0u8; 64]),
        cliff_emitters: Arc::new(vec![CliffSplashEmitter {
            lat_deg: lat,
            lon_deg: lon,
            ecef_pos: [surface_ecef.x, surface_ecef.y, surface_ecef.z],
            seaward_en: [-1.0, 0.0],
            steepness: 0.92,
            cliff_height_m: 55.0,
            wave_exposure: 0.88,
            phase_seed: 0.3,
        }]),
    });

    let atlas = Arc::new(bake_ship_impostor_atlas(&[ShipImpostorModelSpec {
        glb_bytes: Arc::from([] as [u8; 0]),
        target_length_m: 24.0,
        waterline_y_norm: 0.15,
        bow_heading_offset_deg: 0.0,
    }]));
    let meta = atlas.models[0];
    let ship = ShipImpostorInstance {
        ecef_pos: [surface_ecef.x, surface_ecef.y, surface_ecef.z],
        heading_deg: 35.0,
        model_row: 0,
        width_m: meta.full_width_m,
        height_m: meta.above_water_height_m,
        length_m: meta.length_m,
        alpha: 1.0,
        speed_mps: 4.5,
    };

    let mut ocean = OceanGpuFrameInput::default();
    ocean.enabled = true;
    ocean.elevation_enabled = true;
    ocean.quality = EarthQualityPreset::Low;
    ocean.config = OceanWavesConfig::enabled();
    ocean.wind_speed_mps = 11.0;
    ocean.wind_angle_deg = 240.0;
    ocean.sim_time_s = 3.5;
    ocean.focus = Geodetic::new(lat, lon, 0.0);
    ocean.coastal_relief = Some(Arc::clone(&relief));

    let state = Arc::new(RwLock::new(EarthGpuFrameState {
        ocean,
        splashes: CliffSplashFrameInput {
            enabled: true,
            elevation_enabled: true,
            quality: EarthQualityPreset::Low,
            wind_speed_mps: 11.0,
            wind_angle_deg: 240.0,
            sim_time_s: 3.5,
            map_2d_morph: 0.0,
            relief: Some(relief),
        },
        impostors: ShipImpostorFrameInput {
            atlas: Some(atlas),
            instances: Arc::new(vec![ship]),
            map_2d_morph: 0.0,
        },
    }));

    let ext = Arc::new(Mutex::new(EarthGpuExtension::new(state)));
    let retained = RetainedScene3D::new(cam.clone());
    retained.update_terrain(Arc::new(RetainedTerrainFrame {
        camera: cam,
        geometry_revision: 1,
        ..Default::default()
    }));
    retained.attach_gpu_extension(ext.clone());
    let scene = Scene3D::new().with_retained_handle(retained);

    // 1. Primary renderer (Bgra8Unorm, up to 4x MSAA)
    let px1 = renderer_primary
        .render_offscreen(&scene, 64, 64, true, true)
        .expect("primary device render must succeed");
    assert_eq!(px1.len(), 64 * 64 * 4);
    assert_eq!(ext.lock().unwrap().cached_device_counts(), (1, 1, 1));

    // 2. Secondary screenshot renderer (Rgba8Unorm, 1x MSAA) sharing the exact same RetainedScene3D
    let px_shot = renderer_screenshot
        .render_offscreen(&scene, 64, 64, true, true)
        .expect("secondary screenshot device must not crash on primary device handles");
    assert_eq!(px_shot.len(), 64 * 64 * 4);
    assert_eq!(ext.lock().unwrap().cached_device_counts(), (2, 2, 2));

    // 3. Third transient PDF renderer
    let px_pdf = renderer_pdf
        .render_offscreen(&scene, 32, 32, true, true)
        .expect("third PDF device must render cleanly");
    assert_eq!(px_pdf.len(), 32 * 32 * 4);
    assert_eq!(ext.lock().unwrap().cached_device_counts(), (3, 3, 3));

    // 4. Drop transient secondary devices and render back on primary device:
    // primary state remains intact and both dropped devices are pruned automatically!
    drop(renderer_screenshot);
    drop(renderer_pdf);

    let px1_again = renderer_primary
        .render_offscreen(&scene, 64, 64, true, true)
        .expect("primary device must continue rendering cleanly after secondary devices drop");
    assert_eq!(px1_again.len(), 64 * 64 * 4);
    assert_eq!(
        ext.lock().unwrap().cached_device_counts(),
        (1, 1, 1),
        "dropped secondary devices must be pruned automatically from ocean, splash, and impostor caches"
    );
}

#[test]
fn earth_viewport_live_ocean_survives_secondary_screenshot_renderer() {
    use strata_render::scene3d::Scene3D;
    use strata_render::wgpu;
    use strata_render::Wgpu3DRenderer;

    let Ok(mut window_renderer) = Wgpu3DRenderer::new_headless(wgpu::TextureFormat::Bgra8Unorm)
    else {
        return;
    };
    let Ok(mut screenshot_renderer) = Wgpu3DRenderer::new_headless_rgba8() else {
        return;
    };

    let mut input = input_at(21.27, -157.83, 600.0);
    input.ocean_waves = OceanWavesConfig::enabled();
    let vp = EarthViewport::new(&input, Box::new(MemoryTileSource::default()));
    vp.sync_now();

    let scene = Scene3D::new().with_retained_handle(vp.retained_scene());
    let win_px_1 = window_renderer
        .render_offscreen(&scene, 64, 64, true, true)
        .expect("window device ocean frame 1");
    assert_eq!(win_px_1.len(), 64 * 64 * 4);

    // Simulates live MCP take_screenshot creating/using a secondary Wgpu3DRenderer device.
    let shot_px = screenshot_renderer
        .render_offscreen(&scene, 64, 64, true, true)
        .expect("screenshot device ocean frame must succeed without wgpu-core buffer panic");
    assert_eq!(shot_px.len(), 64 * 64 * 4);

    let win_px_2 = window_renderer
        .render_offscreen(&scene, 64, 64, true, true)
        .expect("window device ocean frame 2 after screenshot");
    assert_eq!(win_px_2.len(), 64 * 64 * 4);
}
