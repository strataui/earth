use crate::geodesy::{is_canonical_2d_morph, EarthCamera, SurfaceMorphParams, CANONICAL_2D_MORPH_THRESHOLD};
use crate::plugins::{EarthDynamicOverlayContext, EarthOceanContext, EarthParticleContext, EarthPlugin, EarthPluginHooks, EarthPluginRegistry, OceanWavesPlugin};
use crate::precipitation::PrecipitationPlugin;
use crate::scene::{EarthInput, EarthViewMode};
use crate::tiles::{TileProviderConfig, TileSource};
use crate::weather_api::{OpenMeteoWeatherProvider, WeatherProvider, WeatherSnapshot};
use crate::world::EarthWorld;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use strata_render::camera64::DVec3;
use strata_render::scene3d::{RetainedCameraUniforms, RetainedDynamicMesh, RetainedOceanSurface, RetainedParticleLayer, RetainedScene3D, RetainedTileTexture};
use super::types::{evaluate_base_weather_snapshot, stabilized_morph_params, mesh_morph_signature};
use super::builder::RetainedTerrainBuilder;
use super::dynamic_meshes::build_graticule_dynamic_mesh;
use super::tile_worker::EarthTileWorker;

/// High-frequency retained 3D/2D globe controller pairing O(1) GPU camera updates with
/// background LOD streaming, seamless ground-proximity 2.5D flattening, and smooth 3D/2D morphs.
pub struct EarthViewport {
    pub(super) retained: RetainedScene3D,
    pub(super) gpu_ext_state: Arc<RwLock<crate::gpu_extension::EarthGpuFrameState>>,
    pub(super) worker: EarthTileWorker,
    pub(super) world: Arc<RwLock<EarthWorld>>,
    pub(super) camera_controller: crate::camera_controller::EarthCameraController,
    pub(super) input: EarthInput,
    pub(super) plugins: EarthPluginRegistry,
    pub(super) active_provider: TileProviderConfig,
    pub(super) weather_provider: Option<Arc<dyn WeatherProvider>>,
    pub(super) live_weather: OpenMeteoWeatherProvider,
    pub(super) last_weather_snapshot: Option<WeatherSnapshot>,
    pub(super) target_morph: f32,
    pub(super) linear_morph: f32,
    pub(super) transition_duration_s: f64,
    pub(super) had_active_particles: bool,
    pub(super) had_active_ocean: bool,
    pub(super) weather_ids: HashMap<u64, u64>,
    pub(super) overlay_rev: u64,
    pub(super) last_overlay_flat_t: f32,
    pub(super) last_geo_morph_sig: u64,
    pub(super) last_geo_eye_dist_m: f64,
    pub(super) last_geo_lon_sector: i32,
    pub(super) idle_elapsed_s: f64,
    pub(super) idle_stage: u8,
    pub(super) coastal_settle_elapsed_s: f64,
    pub(super) coastal_settle_dispatched: bool,
    pub(super) pending_overlay_publish: bool,
    pub(super) pending_particle_publish: bool,
    pub(super) pending_ocean_publish: bool,
    pub(super) pending_world_publish: bool,
    pub(super) user_surface_distance_field_enabled: bool,
    pub(super) world_sync_time_s: f64,
    pub(super) last_camera_pose_sig: u64,
    pub(super) stopped: Arc<AtomicBool>,
}

impl EarthViewport {
    #[inline]
    pub(super) fn is_input_canonical_2d(input: &EarthInput) -> bool {
        let ll = input.low_level_state();
        is_canonical_2d_morph(ll.map_2d_morph as f64)
            && (ll.local_25d_blend.max(ll.map_2d_morph) as f64) >= CANONICAL_2D_MORPH_THRESHOLD
    }

    #[inline]
    pub(super) fn camera_pose_signature(input: &EarthInput) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut mix = |v: u64| {
            h ^= v;
            h = h.wrapping_mul(0x100_0000_01b3);
        };
        let c = &input.camera;
        mix((c.focus.lat_deg * 1e6).round() as i64 as u64);
        mix((c.focus.lon_deg * 1e6).round() as i64 as u64);
        // Intentionally omit `c.focus.height_m`: when Idle Hi-Res streams finer DEM tiles under
        // a stationary camera, focus ground elevation refines by a few metres while the user's
        // geographic focus, range, heading, tilt, and FOV are unchanged. Hashing `focus.height_m`
        // caused a 1 Hz feedback loop that repeatedly reset `idle_stage` back to 0 and cancelled
        // queued refinement tiles.
        for v in c.eye_offset_m {
            mix((v * 100.0).round() as i64 as u64);
        }
        for v in c.aim_offset_m {
            mix((v * 100.0).round() as i64 as u64);
        }
        mix((c.fov_y_deg * 1_000.0).round() as i64 as u64);
        mix((input.viewport.width as f64 * 10.0).round() as u64);
        mix((input.viewport.height as f64 * 10.0).round() as u64);
        mix((input.view_morph as f64 * 1_000.0).round() as u64);
        mix(match input.view_mode {
            EarthViewMode::Mode3D => 3,
            EarthViewMode::Mode2D => 2,
        });
        if let Some(up) = input.camera_up_ecef {
            for v in up {
                mix((v * 1e4).round() as i64 as u64);
            }
        }
        h
    }

    /// Creates an [`EarthViewport`] and immediately schedules the initial retained tile frame.
    pub fn new(input: &EarthInput, source: Box<dyn TileSource + Send>) -> Self {
        Self::with_wakeup(input, source, None)
    }

    pub fn with_wakeup(
        input: &EarthInput,
        source: Box<dyn TileSource + Send>,
        wakeup: Option<Arc<dyn Fn() + Send + Sync>>,
    ) -> Self {
        Self::with_plugins(input, source, wakeup, EarthPluginRegistry::standard())
    }

    /// Creates an [`EarthViewport`] backed by a custom [`EarthPluginRegistry`].
    pub fn with_plugins(
        input: &EarthInput,
        source: Box<dyn TileSource + Send>,
        wakeup: Option<Arc<dyn Fn() + Send + Sync>>,
        plugins: EarthPluginRegistry,
    ) -> Self {
        Self::with_plugins_and_bootstrap(input, source, wakeup, plugins, input.frame_zero_bootstrap)
    }

    /// Creates an [`EarthViewport`] and synchronously installs a Frame-0 root tile plus
    /// procedural skybox when `bootstrap_frame_zero` is `true`, before the background worker completes.
    pub fn new_with_bootstrap(
        input: &EarthInput,
        source: Box<dyn TileSource + Send>,
        bootstrap_frame_zero: bool,
    ) -> Self {
        Self::with_wakeup_and_bootstrap(input, source, None, bootstrap_frame_zero)
    }

    /// Creates an [`EarthViewport`] with a wakeup callback and optional synchronous Frame-0 bootstrap.
    pub fn with_wakeup_and_bootstrap(
        input: &EarthInput,
        source: Box<dyn TileSource + Send>,
        wakeup: Option<Arc<dyn Fn() + Send + Sync>>,
        bootstrap_frame_zero: bool,
    ) -> Self {
        Self::with_plugins_and_bootstrap(
            input,
            source,
            wakeup,
            EarthPluginRegistry::standard(),
            bootstrap_frame_zero,
        )
    }

    /// Creates an [`EarthViewport`] backed by a custom [`EarthPluginRegistry`] with optional
    /// synchronous Frame-0 root-tile and procedural skybox bootstrap.
    pub fn with_plugins_and_bootstrap(
        input: &EarthInput,
        source: Box<dyn TileSource + Send>,
        wakeup: Option<Arc<dyn Fn() + Send + Sync>>,
        plugins: EarthPluginRegistry,
        bootstrap_frame_zero: bool,
    ) -> Self {
        let ll = input.low_level_state();
        let initial_morph = ll.map_2d_morph;
        let initial_flat_t = ll.local_25d_blend.max(ll.map_2d_morph);
        let cam_uniforms = RetainedTerrainBuilder::camera_from_input_with_plugins(
            input,
            &plugins,
            input.weather.weather_time_s,
            1,
            false,
        );
        let retained = RetainedScene3D::new(cam_uniforms);
        let gpu_ext_state = Arc::new(RwLock::new(
            crate::gpu_extension::EarthGpuFrameState::default(),
        ));
        retained.attach_gpu_extension(Arc::new(Mutex::new(
            crate::gpu_extension::EarthGpuExtension::new(Arc::clone(&gpu_ext_state)),
        )));
        if bootstrap_frame_zero {
            let (frame, _) =
                RetainedTerrainBuilder::build_frame_zero_bootstrap(input, Some(&*source), &plugins);
            retained.update_terrain_preserving_camera(frame);
        }
        let world = Arc::new(RwLock::new(EarthWorld::new()));
        let mut camera_controller = crate::camera_controller::EarthCameraController::from_camera(
            &input.camera,
            input.view_mode,
            input.viewport.width as f64,
            input.viewport.height as f64,
        );
        camera_controller.set_on_dirty(wakeup.clone());
        let mut worker = EarthTileWorker::spawn_with_plugins_and_world(
            retained.clone(),
            source,
            wakeup,
            plugins.clone(),
            Arc::clone(&world),
        );
        if plugins.any_requires_surface_distance_field() {
            let _ = worker.set_surface_distance_field_enabled(true);
        }
        worker.request_update(input.clone());
        let initial_pose_sig = Self::camera_pose_signature(input);
        let mut vp = Self {
            retained,
            gpu_ext_state,
            worker,
            world,
            camera_controller,
            input: input.clone(),
            plugins,
            active_provider: TileProviderConfig::default(),
            weather_provider: None,
            live_weather: OpenMeteoWeatherProvider::new(),
            last_weather_snapshot: None,
            target_morph: initial_morph,
            linear_morph: initial_morph,
            transition_duration_s: 0.45,
            had_active_particles: false,
            had_active_ocean: false,
            weather_ids: HashMap::new(),
            overlay_rev: 1,
            last_overlay_flat_t: initial_flat_t,
            last_geo_morph_sig: 0,
            last_geo_eye_dist_m: input.camera.eye_distance_m(),
            last_geo_lon_sector: (crate::geodesy::wrap_longitude(input.camera.focus.lon_deg) / 30.0)
                .round() as i32,
            idle_elapsed_s: 0.0,
            idle_stage: 0,
            coastal_settle_elapsed_s: 0.0,
            coastal_settle_dispatched: false,
            pending_overlay_publish: false,
            pending_particle_publish: false,
            pending_ocean_publish: false,
            pending_world_publish: false,
            user_surface_distance_field_enabled: false,
            world_sync_time_s: 0.0,
            last_camera_pose_sig: initial_pose_sig,
            stopped: Arc::new(AtomicBool::new(false)),
        };
        if input.precipitation.enabled || input.ocean_waves.enabled || input.base_weather.enabled {
            vp.publish_camera_and_particles_and_ocean();
        }
        vp.sync_gpu_extension_state(None);
        vp
    }

    /// Updates `EarthViewport`'s camera input and viewport dimensions without triggering an
    /// immediate retained-scene publish so `step_dynamic_overlays_coalesced` sees the exact
    /// current frame's camera pose with zero 1-frame lag before a single coalesced publish.
    pub fn set_camera_input_only(
        &mut self,
        camera: &EarthCamera,
        camera_up_ecef: Option<[f64; 3]>,
        viewport_w: f64,
        viewport_h: f64,
    ) {
        self.input.camera = *camera;
        self.input.camera_up_ecef = camera_up_ecef;
        self.input.viewport.width = viewport_w.max(1.0) as f32;
        self.input.viewport.height = viewport_h.max(1.0) as f32;
    }

    pub(super) fn sync_gpu_extension_state(&self, ws: Option<WeatherSnapshot>) {
        let ll = self.input.low_level_state();
        let (ocean_cfg, ocean_active) = self
            .plugins
            .with_plugin::<OceanWavesPlugin, _>(OceanWavesPlugin::ID, |p| {
                let cfg = p
                    .config_override
                    .as_ref()
                    .unwrap_or(&self.input.ocean_waves)
                    .clone();
                let active = p.is_enabled() && cfg.enabled;
                (cfg, active)
            })
            .unwrap_or_else(|| {
                (
                    self.input.ocean_waves.clone(),
                    self.input.ocean_waves.enabled,
                )
            });
        let ocean_on = self.input.layers.terrain && ocean_active;
        let (wind_speed_mps, wind_angle_deg) = if ocean_cfg.sync_with_weather {
            if let Some(w) = ws {
                (w.wind.speed_mps, w.wind.angle_deg)
            } else {
                (ocean_cfg.wind_speed_mps, ocean_cfg.wind_angle_deg)
            }
        } else {
            (ocean_cfg.wind_speed_mps, ocean_cfg.wind_angle_deg)
        };
        let sdf_snap = self.worker.coastal_sdf_snapshot();
        let relief_snap = sdf_snap.as_ref().and_then(|s| s.relief.clone());

        #[cfg(feature = "ships")]
        let impostor_frame = self
            .plugins
            .with_plugin::<crate::ships::ShipsPlugin, _>(crate::ships::ShipsPlugin::ID, |p| {
                p.impostor_frame()
            })
            .unwrap_or_default();
        #[cfg(not(feature = "ships"))]
        let impostor_frame = crate::ship_impostors::ShipImpostorFrameInput::default();

        if let Ok(mut g) = self.gpu_ext_state.write() {
            g.ocean = crate::gpu_ocean::OceanGpuFrameInput {
                enabled: ocean_on,
                quality: self.input.quality_preset(),
                config: ocean_cfg,
                wind_speed_mps,
                wind_angle_deg,
                sim_time_s: self.world_sync_time_s + self.input.weather.weather_time_s,
                focus: self.input.camera.focus,
                flat_blend: ll.local_25d_blend,
                map_2d_morph: ll.map_2d_morph,
                projection: self.input.tile_projection,
                elevation_enabled: self.input.elevation_enabled,
                coastal_sdf: sdf_snap,
                coastal_relief: relief_snap.clone(),
            };
            g.splashes = crate::gpu_splashes::CliffSplashFrameInput {
                enabled: ocean_on,
                elevation_enabled: self.input.elevation_enabled,
                quality: self.input.quality_preset(),
                wind_speed_mps,
                wind_angle_deg,
                sim_time_s: self.world_sync_time_s + self.input.weather.weather_time_s,
                map_2d_morph: ll.map_2d_morph,
                relief: relief_snap,
            };
            g.impostors = impostor_frame;
        }
    }

    /// Installs a synchronous Frame-0 root-tile + procedural skybox frame on demand if no terrain
    /// frame has been published yet. Returns `true` if a bootstrap frame was installed.
    pub fn bootstrap_frame_zero(&mut self) -> bool {
        if self.retained.snapshot_terrain().is_some() {
            return false;
        }
        let (frame, _) =
            RetainedTerrainBuilder::build_frame_zero_bootstrap(&self.input, None, &self.plugins);
        self.retained.update_terrain_preserving_camera(frame);
        if !self.stopped.load(Ordering::Relaxed) {
            let idle_f = self.idle_refinement_factor();
            self.worker
                .request_update_with_idle(self.input.clone(), idle_f);
        }
        true
    }

    #[inline]
    pub fn plugins(&self) -> &EarthPluginRegistry {
        &self.plugins
    }

    pub(super) fn sync_effective_surface_distance_field(&mut self) {
        let eff = self.user_surface_distance_field_enabled
            || self.plugins.any_requires_surface_distance_field();
        let changed = self.worker.set_surface_distance_field_enabled(eff);
        if changed && eff && !self.stopped.load(Ordering::Relaxed) {
            let idle_f = self.idle_refinement_factor();
            self.worker
                .request_update_with_idle(self.input.clone(), idle_f);
        }
    }

    pub(super) fn sync_world_plugins(&mut self, dt_s: f64, is_dragging: bool) -> bool {
        if !self
            .plugins
            .active_hooks()
            .intersects(EarthPluginHooks::WORLD_SYNC)
        {
            return false;
        }
        let surface_field = self.worker.surface_distance_field();
        let ll = self.input.low_level_state();
        let altitude_m = self.input.camera.altitude_m();
        let sim_time_s = self.world_sync_time_s;
        let Ok(mut world_guard) = self.world.write() else {
            return false;
        };
        let (
            camera_eye_geo,
            camera_eye_ecef,
            camera_forward_ecef,
            camera_right_ecef,
            camera_up_ecef,
        ) = self.input.camera.eye_pose_ecef(self.camera_up_dvec());
        let mut ctx = crate::plugins::EarthWorldSyncContext {
            input: &self.input,
            low_level: ll,
            altitude_m,
            dt_s,
            sim_time_s,
            is_dragging,
            camera_eye_geo,
            camera_eye_ecef,
            camera_forward_ecef,
            camera_right_ecef,
            camera_up_ecef,
            surface_field: surface_field.as_ref(),
            world: &mut world_guard,
        };
        self.plugins.run_world_sync(&mut ctx)
    }

    /// Returns the cumulative simulation clock (in seconds) supplied to `WORLD_SYNC` plugins.
    #[inline]
    pub fn world_sync_time_s(&self) -> f64 {
        self.world_sync_time_s
    }

    /// Sets the simulation clock (in seconds) supplied to `WORLD_SYNC` plugins.
    pub fn set_world_sync_time_s(&mut self, sim_time_s: f64) {
        if sim_time_s.is_finite() {
            self.world_sync_time_s = sim_time_s;
        }
    }

    /// Registers (or replaces) a plugin in the live world-rendering pipeline and refreshes the scene.
    pub fn register_plugin<P: EarthPlugin>(&mut self, plugin: P) {
        let id = plugin.id();
        if self.plugins.contains(id) {
            if let Ok(mut world_guard) = self.world.write() {
                let _ = self.plugins.run_world_cleanup_for(id, &mut world_guard);
            }
        }
        self.plugins.register(plugin);
        self.sync_effective_surface_distance_field();
        let _ = self.sync_world_plugins(0.0, false);
        self.refresh_after_plugin_change();
    }

    /// Inserts a plugin immediately before `target_id` in execution order.
    pub fn insert_plugin_before<P: EarthPlugin>(&mut self, target_id: &str, plugin: P) {
        let id = plugin.id();
        if self.plugins.contains(id) {
            if let Ok(mut world_guard) = self.world.write() {
                let _ = self.plugins.run_world_cleanup_for(id, &mut world_guard);
            }
        }
        self.plugins.insert_before(target_id, plugin);
        self.sync_effective_surface_distance_field();
        let _ = self.sync_world_plugins(0.0, false);
        self.refresh_after_plugin_change();
    }

    /// Removes a plugin by `id`, returning `true` if one was unplugged.
    pub fn remove_plugin(&mut self, id: &str) -> bool {
        if self.plugins.contains(id) {
            if let Ok(mut world_guard) = self.world.write() {
                let _ = self.plugins.run_world_cleanup_for(id, &mut world_guard);
            }
        }
        let removed = self.plugins.remove(id);
        if removed {
            if id == OceanWavesPlugin::ID {
                self.input.ocean_waves.enabled = false;
            } else if id == PrecipitationPlugin::ID {
                self.input.precipitation.enabled = false;
            }
            self.sync_effective_surface_distance_field();
            self.refresh_after_plugin_change();
        }
        removed
    }

    /// Removes all currently plugged-in plugins cleanly (`EarthPluginRegistry::empty()` parity).
    pub fn without_default_plugins(&mut self) {
        if let Ok(mut world_guard) = self.world.write() {
            let _ = self.plugins.run_world_cleanup_all(&mut world_guard);
        }
        for (id, _) in self.plugins.list_ids() {
            let _ = self.plugins.remove(id);
        }
        self.input.ocean_waves.enabled = false;
        self.input.precipitation.enabled = false;
        self.sync_effective_surface_distance_field();
        self.refresh_after_plugin_change();
    }

    /// Enables or disables a registered plugin by `id`.
    pub fn set_plugin_enabled(&mut self, id: &str, enabled: bool) -> bool {
        let updated = self.plugins.set_enabled(id, enabled);
        if updated {
            if !enabled {
                if let Ok(mut world_guard) = self.world.write() {
                    let _ = self.plugins.run_world_cleanup_for(id, &mut world_guard);
                }
            }
            if id == OceanWavesPlugin::ID {
                self.input.ocean_waves.enabled = enabled;
            } else if id == PrecipitationPlugin::ID {
                self.input.precipitation.enabled = enabled;
            }
            self.sync_effective_surface_distance_field();
            if enabled {
                let _ = self.sync_world_plugins(0.0, false);
            }
            self.refresh_after_plugin_change();
        }
        updated
    }

    #[inline]
    pub fn is_plugin_enabled(&self, id: &str) -> Option<bool> {
        self.plugins.is_enabled(id)
    }

    pub(super) fn refresh_after_plugin_change(&mut self) {
        self.publish_camera_and_overlays();
        if !self.stopped.load(Ordering::Relaxed) {
            self.worker.request_update(self.input.clone());
        }
    }

    /// Returns the active [`SurfaceMorphParams`] matching the current terrain tile projection & morph.
    #[inline]
    pub fn current_surface_morph(&self) -> SurfaceMorphParams {
        let ll = self.input.low_level_state();
        let flat_t = ll.local_25d_blend.max(ll.map_2d_morph);
        stabilized_morph_params(
            self.input.camera.focus,
            flat_t as f64,
            ll.map_2d_morph as f64,
            self.input.tile_projection,
        )
    }

    #[inline]
    pub(super) fn camera_up_dvec(&self) -> Option<DVec3> {
        self.input
            .camera_up_ecef
            .map(|[x, y, z]| DVec3::new(x, y, z))
    }

    pub(super) fn compile_world_retained(
        &mut self,
    ) -> (
        Arc<Vec<Arc<strata_render::scene3d::RetainedMeshAsset>>>,
        Arc<Vec<strata_render::scene3d::RetainedGeoInstance>>,
    ) {
        let morph = self.current_surface_morph();
        self.last_geo_morph_sig = mesh_morph_signature(morph);
        self.last_geo_eye_dist_m = self.input.camera.eye_distance_m();
        self.last_geo_lon_sector =
            (crate::geodesy::wrap_longitude(self.input.camera.focus.lon_deg) / 30.0).round() as i32;
        let placement = self
            .input
            .camera
            .placement_for_morph(morph, self.camera_up_dvec());
        let vp_h = self.input.viewport.height.max(1.0) as f64;
        let fov_y = self.input.camera.fov_y_deg;
        let elev_on = self.input.elevation_enabled;
        let worker_ref = &self.worker;
        if let Ok(mut w) = self.world.write() {
            if w.is_empty() {
                return (Arc::default(), Arc::default());
            }
            w.compile_retained(placement.eye, vp_h, fov_y, elev_on, morph, &|lat, lon| {
                if elev_on {
                    worker_ref.sample_ground_elevation_m(lat, lon)
                } else {
                    0.0
                }
            })
        } else {
            (Arc::default(), Arc::default())
        }
    }

    /// Immediately recompiles and publishes [`EarthWorld`] instances to the GPU retained scene
    /// in microseconds without rebuilding terrain tiles.
    pub fn refresh_world_objects(&mut self) {
        let (assets, instances) = self.compile_world_retained();
        self.retained.update_geo_objects(assets, instances);
    }

    pub(super) fn build_dynamic_overlays(&mut self) -> Vec<RetainedDynamicMesh> {
        self.overlay_rev = self.overlay_rev.wrapping_add(1).max(1);
        let ll = self.input.low_level_state();
        let flat_t = ll.local_25d_blend.max(ll.map_2d_morph);
        self.last_overlay_flat_t = flat_t;
        let mut out = Vec::new();
        if self
            .plugins
            .active_hooks()
            .intersects(EarthPluginHooks::DYNAMIC_OVERLAYS)
        {
            let (_, elements) = self.worker.satellite_store.snapshot();
            let mut ctx = EarthDynamicOverlayContext {
                input: &self.input,
                low_level: ll,
                flat_t,
                time_s: self.input.weather.weather_time_s,
                overlay_rev: self.overlay_rev,
                satellite_elements: &elements,
                weather_ids: &mut self.weather_ids,
                ground_snapshot: Some(self.worker.ground_snapshot.as_ref()),
            };
            self.plugins.run_dynamic_overlays(&mut ctx, &mut out);
        }
        if self.input.layers.buildings {
            if let Some(bldg) = self.worker.last_buildings_mesh() {
                out.push(bldg);
            }
        }
        if self.input.layers.graticule {
            let morph = self.current_surface_morph();
            let placement = self
                .input
                .camera
                .placement_for_morph(morph, self.camera_up_dvec());
            if let Some(grat) = build_graticule_dynamic_mesh(
                self.worker.dynamic_mesh_id_base() + 2,
                self.overlay_rev,
                &self.input,
                morph,
                placement.eye,
            ) {
                out.push(grat);
            }
        }
        out
    }

    pub(super) fn resolve_weather_snapshot(&mut self) -> Option<WeatherSnapshot> {
        let ground_elev = if self.input.elevation_enabled {
            self.worker.sample_ground_elevation_m(
                self.input.camera.focus.lat_deg,
                self.input.camera.focus.lon_deg,
            )
        } else {
            0.0
        };
        let snap = evaluate_base_weather_snapshot(
            &self.input,
            ground_elev,
            self.weather_provider.as_ref(),
            Some(&self.live_weather),
        );
        self.last_weather_snapshot = snap;
        snap
    }

    pub(super) fn build_particle_layers(
        &mut self,
        weather_snapshot: Option<WeatherSnapshot>,
    ) -> (
        Arc<Vec<RetainedParticleLayer>>,
        Arc<Vec<Arc<RetainedTileTexture>>>,
    ) {
        let mut layers = Vec::new();
        let mut textures = Vec::new();
        if self
            .plugins
            .active_hooks()
            .intersects(EarthPluginHooks::PARTICLES)
        {
            let ll = self.input.low_level_state();
            let mut ctx = EarthParticleContext {
                input: &self.input,
                low_level: ll,
                time_s: self.input.weather.weather_time_s,
                weather_snapshot,
                ground_snapshot: Some(self.worker.ground_snapshot.as_ref()),
            };
            self.plugins
                .run_particle_layers(&mut ctx, &mut layers, &mut textures);
        }
        self.had_active_particles = !layers.is_empty();
        (Arc::new(layers), Arc::new(textures))
    }

    pub(super) fn build_ocean_surface(
        &mut self,
        weather_snapshot: Option<WeatherSnapshot>,
    ) -> Option<Arc<RetainedOceanSurface>> {
        let surf = if self
            .plugins
            .active_hooks()
            .intersects(EarthPluginHooks::OCEAN)
        {
            let ll = self.input.low_level_state();
            let mut ctx = EarthOceanContext {
                input: &self.input,
                low_level: ll,
                time_s: self.input.weather.weather_time_s,
                overlay_rev: self.overlay_rev,
                weather_snapshot,
                ground_snapshot: Some(self.worker.ground_snapshot.as_ref()),
            };
            self.plugins.run_ocean_surface(&mut ctx).map(Arc::new)
        } else {
            None
        };
        self.had_active_ocean = surf.is_some();
        surf
    }

    pub(super) fn camera_uniforms_with_weather(
        &self,
        weather_snapshot: Option<WeatherSnapshot>,
    ) -> RetainedCameraUniforms {
        let ground_elev = self.sample_ground_elevation_m(
            self.input.camera.focus.lat_deg,
            self.input.camera.focus.lon_deg,
        );
        RetainedTerrainBuilder::camera_from_input_with_plugins_weather_and_ground(
            &self.input,
            &self.plugins,
            self.input.weather.weather_time_s,
            self.overlay_rev,
            false,
            weather_snapshot,
            ground_elev,
        )
    }

    pub(super) fn publish_camera_and_particles(&mut self) {
        let ws = self.resolve_weather_snapshot();
        let cam_u = self.camera_uniforms_with_weather(ws);
        let (p_layers, p_textures) = self.build_particle_layers(ws);
        self.retained
            .update_camera_and_particles(cam_u, p_layers, p_textures);
    }

    pub(super) fn publish_camera_and_ocean(&mut self) {
        let ws = self.resolve_weather_snapshot();
        self.sync_gpu_extension_state(ws);
        let cam_u = self.camera_uniforms_with_weather(ws);
        let ocean = self.build_ocean_surface(ws);
        self.retained.update_camera_and_ocean(cam_u, ocean);
    }

    pub(super) fn publish_camera_and_particles_and_ocean(&mut self) {
        let ws = self.resolve_weather_snapshot();
        self.sync_gpu_extension_state(ws);
        let cam_u = self.camera_uniforms_with_weather(ws);
        let (p_layers, p_textures) = self.build_particle_layers(ws);
        let ocean = self.build_ocean_surface(ws);
        self.retained
            .update_camera_and_particles_and_ocean(cam_u, p_layers, p_textures, ocean);
    }

    pub(super) fn publish_camera_and_overlays(&mut self) {
        let ws = self.resolve_weather_snapshot();
        self.sync_gpu_extension_state(ws);
        let cam_u = self.camera_uniforms_with_weather(ws);
        let dyn_meshes = self.build_dynamic_overlays();
        let (p_layers, p_textures) = self.build_particle_layers(ws);
        let ocean = self.build_ocean_surface(ws);
        let has_world = self.world.read().map(|w| !w.is_empty()).unwrap_or(false);
        if has_world {
            let (assets, instances) = self.compile_world_retained();
            self.retained
                .update_camera_and_world_and_particles_and_ocean(
                    cam_u, dyn_meshes, assets, instances, p_layers, p_textures, ocean,
                );
        } else {
            self.retained
                .update_camera_and_world_and_particles_and_ocean(
                    cam_u,
                    dyn_meshes,
                    Arc::default(),
                    Arc::default(),
                    p_layers,
                    p_textures,
                    ocean,
                );
        }
    }

}
