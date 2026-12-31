use crate::geodesy::{EarthCamera, CANONICAL_2D_MORPH_THRESHOLD};
use crate::plugins::EarthPluginHooks;
use crate::scene::{EarthLowLevelState, EarthViewMode, IdleHighResConfig};
use std::sync::atomic::Ordering;
use super::types::mesh_morph_signature;
use super::viewport::EarthViewport;

impl EarthViewport {
    /// Returns the high-level view mode (`Mode3D` or `Mode2D`).
    #[inline]
    pub fn view_mode(&self) -> EarthViewMode {
        self.input.view_mode
    }

    /// Returns the low-level internal surface regime and blend weights (`local_25d_blend`, `map_2d_morph`).
    #[inline]
    pub fn low_level_state(&self) -> EarthLowLevelState {
        self.input.low_level_state()
    }

    /// Programmatically initiates a smooth animated transition between `Mode3D` (with automatic
    /// seamless 2.5D ground transition) and `Mode2D`.
    pub fn set_view_mode(&mut self, mode: EarthViewMode) {
        self.input.view_mode = mode;
        self.target_morph = match mode {
            EarthViewMode::Mode3D => 0.0,
            EarthViewMode::Mode2D => 1.0,
        };
        // Avoid a 1-frame jump to map_2d_morph=1.0 when initiating 3D -> 2D animation
        // (since `low_level_state` falls back to view_mode when `view_morph == 0.0`).
        if mode == EarthViewMode::Mode2D && self.linear_morph < 1e-4 && self.input.view_morph <= 0.0
        {
            self.input.view_morph = 1e-5;
        }
    }

    /// Programmatically switches between `Mode3D` and `Mode2D` immediately without animation.
    pub fn set_view_mode_immediate(&mut self, mode: EarthViewMode) {
        let prev_canon = Self::is_input_canonical_2d(&self.input);
        self.input.view_mode = mode;
        let val = match mode {
            EarthViewMode::Mode3D => 0.0,
            EarthViewMode::Mode2D => 1.0,
        };
        self.target_morph = val;
        self.linear_morph = val;
        self.input.view_morph = val;
        let next_canon = Self::is_input_canonical_2d(&self.input);
        if prev_canon != next_canon {
            if !self.stopped.load(Ordering::Relaxed) {
                self.worker.request_update(self.input.clone());
                self.worker.flush();
            }
            self.publish_camera_and_overlays();
        } else {
            self.publish_camera_and_overlays();
            if !self.stopped.load(Ordering::Relaxed) {
                self.worker.request_update(self.input.clone());
            }
        }
    }

    /// Returns whether automatic seamless 3D -> 2.5D ground transition is enabled.
    #[inline]
    pub fn seamless_25d(&self) -> bool {
        self.input.seamless_25d
    }

    /// Enables or disables automatic seamless 3D -> 2.5D ground flattening at runtime.
    pub fn set_seamless_25d(&mut self, enabled: bool) {
        if self.input.seamless_25d == enabled {
            return;
        }
        self.input.seamless_25d = enabled;
        if !self.stopped.load(Ordering::Relaxed) {
            self.worker.request_update(self.input.clone());
        }
        self.publish_camera_and_overlays();
    }

    /// Returns `true` while a programmatic 3D <-> 2D morph transition is still in progress.
    #[inline]
    pub fn is_transitioning(&self) -> bool {
        (self.linear_morph - self.target_morph).abs() > 1e-4
    }

    /// Advances any active programmatic 3D <-> 2D transition by `dt_s` seconds.
    ///
    /// Returns `true` if a frame update was produced.
    pub fn step_transition(&mut self, dt_s: f64) -> bool {
        let prev_canon = Self::is_input_canonical_2d(&self.input);
        let diff = self.target_morph - self.linear_morph;
        if diff.abs() <= 1e-4 {
            if (self.input.view_morph - self.target_morph).abs() > 1e-4 {
                self.linear_morph = self.target_morph;
                self.input.view_morph = self.target_morph;
                let next_canon = Self::is_input_canonical_2d(&self.input);
                if prev_canon != next_canon {
                    if !self.stopped.load(Ordering::Relaxed) {
                        self.worker.request_update(self.input.clone());
                        self.worker.flush();
                    }
                    self.publish_camera_and_overlays();
                } else {
                    self.publish_camera_and_overlays();
                    if !self.stopped.load(Ordering::Relaxed) {
                        self.worker.request_update(self.input.clone());
                    }
                }
                return true;
            }
            return false;
        }
        let step = (dt_s.max(0.001) / self.transition_duration_s.max(0.05)) as f32;
        if diff > 0.0 {
            self.linear_morph = (self.linear_morph + step).min(self.target_morph);
        } else {
            self.linear_morph = (self.linear_morph - step).max(self.target_morph);
        }
        let t = self.linear_morph.clamp(0.0, 1.0);
        // Cubic Hermite ease-in-out. When stepping from 2D -> 3D (`target_morph == 0.0`),
        // immediately drop below `CANONICAL_2D_MORPH_THRESHOLD` on the first step so the
        // worker synchronously flushes full polar-cap globe tiles instead of lingering in
        // canonical 2D tile culling for the first 1-2 frames.
        let mut eased = t * t * (3.0 - 2.0 * t);
        if self.target_morph < 0.5 && self.linear_morph < 1.0 - 1e-5 {
            eased = eased.min((CANONICAL_2D_MORPH_THRESHOLD - 1e-3) as f32);
        }
        self.input.view_morph = eased;
        let next_canon = Self::is_input_canonical_2d(&self.input);
        if prev_canon != next_canon {
            if !self.stopped.load(Ordering::Relaxed) {
                self.worker.request_update(self.input.clone());
                self.worker.flush();
            }
            self.publish_camera_and_overlays();
        } else {
            self.publish_camera_and_overlays();
            if !self.stopped.load(Ordering::Relaxed) {
                self.worker.request_update(self.input.clone());
            }
        }
        true
    }

    /// Updates camera uniforms in O(1) (`camera_generation += 1`) with zero mesh/DOM/layout rebuild,
    /// and notifies the background worker to update LOD tiles asynchronously.
    pub fn update_camera(&mut self, camera: &EarthCamera, viewport_w: f64, viewport_h: f64) {
        self.update_camera_with_up(camera, self.input.camera_up_ecef, viewport_w, viewport_h);
    }

    pub(super) fn publish_camera_and_world(&mut self) {
        let ws = self.resolve_weather_snapshot();
        self.sync_gpu_extension_state(ws);
        let cam_u = self.camera_uniforms_with_weather(ws);
        let (assets, instances) = self.compile_world_retained();
        self.retained
            .update_camera_and_geo_objects(cam_u, assets, instances);
    }

    /// Updates camera and optional explicit ECEF camera-up hint in O(1) on the GPU without
    /// resetting idle high-resolution refinement or queuing a full terrain LOD rebuild.
    ///
    /// Used for passive focus-ground-elevation settling when finer DEM tiles stream in under
    /// a stationary camera.
    pub(crate) fn update_camera_gpu_only_with_up(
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
        let ws_gpu = self.resolve_weather_snapshot();
        self.sync_gpu_extension_state(ws_gpu);
        let ll = self.input.low_level_state();
        let flat_t = ll.local_25d_blend.max(ll.map_2d_morph);
        let pending_overlays = std::mem::take(&mut self.pending_overlay_publish);
        let pending_particles = std::mem::take(&mut self.pending_particle_publish);
        let pending_ocean = std::mem::take(&mut self.pending_ocean_publish);
        let pending_world = std::mem::take(&mut self.pending_world_publish);
        let ocean_hooked = self
            .plugins
            .active_hooks()
            .intersects(EarthPluginHooks::OCEAN);
        let need_ocean = pending_ocean
            || (ocean_hooked && (self.input.ocean_waves.enabled || self.had_active_ocean));
        let particles_hooked = self
            .plugins
            .active_hooks()
            .intersects(EarthPluginHooks::PARTICLES);
        let need_particles = pending_particles
            || (particles_hooked
                && (self.input.precipitation.enabled
                    || self.had_active_particles
                    || (self.input.base_weather.enabled
                        && self.input.precipitation.sync_with_base_weather)));

        let (has_world, has_px_sized) = self
            .world
            .read()
            .map(|w| (!w.is_empty(), w.has_pixel_sized_objects()))
            .unwrap_or((false, false));
        let need_geo_refresh = pending_world
            || if has_world {
                let cur_sig = mesh_morph_signature(self.current_surface_morph());
                let cur_dist = camera.eye_distance_m();
                let cur_lon_sector =
                    (crate::geodesy::wrap_longitude(camera.focus.lon_deg) / 30.0).round() as i32;
                let wrap_sector_changed = Self::is_input_canonical_2d(&self.input)
                    && cur_lon_sector != self.last_geo_lon_sector;
                cur_sig != self.last_geo_morph_sig
                    || wrap_sector_changed
                    || (has_px_sized
                        && (cur_dist - self.last_geo_eye_dist_m).abs()
                            > self.last_geo_eye_dist_m.max(1.0) * 0.025)
            } else {
                false
            };

        if pending_overlays || (flat_t - self.last_overlay_flat_t).abs() > 0.015 {
            self.publish_camera_and_overlays();
        } else if need_geo_refresh && (need_particles || need_ocean) {
            let ws = self.resolve_weather_snapshot();
            let cam_u = self.camera_uniforms_with_weather(ws);
            let dyn_meshes = self.build_dynamic_overlays();
            let (assets, instances) = self.compile_world_retained();
            let (p_layers, p_textures) = self.build_particle_layers(ws);
            let ocean = self.build_ocean_surface(ws);
            self.retained
                .update_camera_and_world_and_particles_and_ocean(
                    cam_u, dyn_meshes, assets, instances, p_layers, p_textures, ocean,
                );
        } else if need_geo_refresh {
            self.publish_camera_and_world();
        } else if need_particles && need_ocean {
            self.publish_camera_and_particles_and_ocean();
        } else if need_particles {
            self.publish_camera_and_particles();
        } else if need_ocean {
            self.publish_camera_and_ocean();
        } else {
            let ws = self.resolve_weather_snapshot();
            let cam_u = self.camera_uniforms_with_weather(ws);
            self.retained.update_camera(cam_u);
        }
    }

    /// Updates camera and optional explicit ECEF camera-up hint in O(1).
    pub fn update_camera_with_up(
        &mut self,
        camera: &EarthCamera,
        camera_up_ecef: Option<[f64; 3]>,
        viewport_w: f64,
        viewport_h: f64,
    ) {
        self.update_camera_gpu_only_with_up(camera, camera_up_ecef, viewport_w, viewport_h);
        let pose_sig = Self::camera_pose_signature(&self.input);
        if pose_sig != self.last_camera_pose_sig {
            self.last_camera_pose_sig = pose_sig;
            self.idle_elapsed_s = 0.0;
            self.idle_stage = 0;
            self.coastal_settle_elapsed_s = 0.0;
            self.coastal_settle_dispatched = false;
        }
        if !self.stopped.load(Ordering::Relaxed) {
            let idle_f = self.idle_refinement_factor();
            self.worker
                .request_update_with_idle(self.input.clone(), idle_f);
        }
    }

    /// Returns the active [`IdleHighResConfig`] (`enabled: false` by default).
    #[inline]
    pub fn idle_high_res_config(&self) -> IdleHighResConfig {
        self.input.idle_high_res
    }

    /// Updates opt-in idle high-resolution view refinement settings.
    pub fn set_idle_high_res_config(&mut self, config: IdleHighResConfig) {
        let changed = self.input.idle_high_res != config;
        self.input.idle_high_res = config;
        if !config.enabled {
            let was_refined = self.idle_stage != 0;
            self.idle_elapsed_s = 0.0;
            self.idle_stage = 0;
            if was_refined && !self.stopped.load(Ordering::Relaxed) {
                self.worker
                    .request_update_with_idle(self.input.clone(), 0.0);
            }
        } else if changed {
            self.idle_elapsed_s = 0.0;
            self.idle_stage = 0;
        }
    }

    /// Convenience toggle enabling or disabling optional idle high-resolution refinement.
    pub fn set_idle_high_res_enabled(&mut self, enabled: bool) {
        let mut cfg = self.input.idle_high_res;
        cfg.enabled = enabled;
        self.set_idle_high_res_config(cfg);
    }

    /// Returns whether GPU parent-to-child tile imagery crossfade is enabled (`true` by default).
    #[inline]
    pub fn tile_crossfade_enabled(&self) -> bool {
        self.input.tile_crossfade_enabled
    }

    /// Enables or disables smooth GPU parent-to-child tile imagery crossfade at runtime.
    pub fn set_tile_crossfade_enabled(&mut self, enabled: bool) {
        if self.input.tile_crossfade_enabled != enabled {
            self.input.tile_crossfade_enabled = enabled;
            if !self.stopped.load(Ordering::Relaxed) {
                let idle_f = self.idle_refinement_factor();
                self.worker
                    .request_update_with_idle(self.input.clone(), idle_f);
            }
        }
    }

    /// Returns the configured GPU tile imagery crossfade duration in milliseconds (`280` ms by default).
    #[inline]
    pub fn tile_crossfade_ms(&self) -> u32 {
        self.input.tile_crossfade_ms
    }

    /// Updates the GPU tile imagery crossfade duration in milliseconds (`30..=2000` ms when active).
    pub fn set_tile_crossfade_ms(&mut self, duration_ms: u32) {
        if self.input.tile_crossfade_ms != duration_ms {
            self.input.tile_crossfade_ms = duration_ms;
            if !self.stopped.load(Ordering::Relaxed) {
                let idle_f = self.idle_refinement_factor();
                self.worker
                    .request_update_with_idle(self.input.clone(), idle_f);
            }
        }
    }

    /// Returns the live unified [`crate::scene::EarthRenderQuality`] profile extracted from this viewport.
    #[inline]
    pub fn render_quality(&self) -> crate::scene::EarthRenderQuality {
        crate::scene::EarthRenderQuality::from_input(&self.input)
    }

    /// Returns the matching canonical [`crate::scene::EarthQualityPreset`] (or `Custom` if diverged).
    #[inline]
    pub fn quality_preset(&self) -> crate::scene::EarthQualityPreset {
        self.render_quality().matching_preset()
    }

    /// Applies a unified [`crate::scene::EarthRenderQuality`] profile live on this viewport,
    /// refreshing camera uniforms, shadows, ocean/sky state, and waking the background worker
    /// only when mesh/asset parameters changed.
    pub fn set_render_quality(&mut self, quality: crate::scene::EarthRenderQuality) {
        let prev = self.render_quality();
        let prev_night_tiles = self.input.local_atmosphere.night_stars_sync
            && self.input.local_atmosphere.terrain_lighting;
        let next_night_tiles = quality.realistic_sky_25d && quality.terrain_lighting_25d;
        let idle_changed = prev.idle_high_res != quality.idle_high_res
            || prev.idle_extra_leaf_budget != quality.idle_extra_leaf_budget;
        let was_refined = self.idle_stage != 0;

        let need_worker = prev.tile_grid != quality.tile_grid
            || (prev.sse_threshold - quality.sse_threshold).abs() > 1e-4
            || prev.max_tile_level != quality.max_tile_level
            || prev.skybox_quality != quality.skybox_quality
            || prev.cloud_resolution != quality.cloud_resolution
            || prev_night_tiles != next_night_tiles
            || (!prev.ocean_coastal_shoaling && quality.ocean_coastal_shoaling)
            || (!quality.idle_high_res && was_refined);

        quality.apply_to_input(&mut self.input);

        if idle_changed {
            self.idle_elapsed_s = 0.0;
            self.idle_stage = 0;
        }

        self.publish_camera_and_overlays();
        if need_worker && !self.stopped.load(Ordering::Relaxed) {
            let idle_f = self.idle_refinement_factor();
            self.worker
                .request_update_with_idle(self.input.clone(), idle_f);
        }
    }

    /// Applies one of the canonical [`crate::scene::EarthQualityPreset`] profiles live.
    pub fn set_quality_preset(&mut self, preset: crate::scene::EarthQualityPreset) {
        self.set_render_quality(crate::scene::EarthRenderQuality::from_preset(preset));
    }

    /// Returns the active terrain tile subdivision grid density.
    #[inline]
    pub fn tile_grid(&self) -> u32 {
        self.input.tile_grid
    }

    /// Updates terrain mesh tile subdivision density (`5..=65`) and triggers a background rebuild.
    pub fn set_tile_grid(&mut self, tile_grid: u32) {
        let clamped = tile_grid.clamp(5, 65);
        if self.input.tile_grid == clamped {
            return;
        }
        self.input.tile_grid = clamped;
        if !self.stopped.load(Ordering::Relaxed) {
            let idle_f = self.idle_refinement_factor();
            self.worker
                .request_update_with_idle(self.input.clone(), idle_f);
        }
    }

    /// Returns the active quadtree SSE threshold in pixels.
    #[inline]
    pub fn sse_threshold(&self) -> f64 {
        self.input.sse_threshold
    }

    /// Updates quadtree SSE threshold (`0.5..=12.0` px) and triggers a background LOD refresh.
    pub fn set_sse_threshold(&mut self, sse_threshold: f64) {
        let clamped = sse_threshold.clamp(0.5, 12.0);
        if (self.input.sse_threshold - clamped).abs() <= 1e-6 {
            return;
        }
        self.input.sse_threshold = clamped;
        if !self.stopped.load(Ordering::Relaxed) {
            let idle_f = self.idle_refinement_factor();
            self.worker
                .request_update_with_idle(self.input.clone(), idle_f);
        }
    }

    /// Returns the active maximum quadtree tile zoom level.
    #[inline]
    pub fn max_tile_level(&self) -> u8 {
        self.input.max_tile_level
    }

    /// Updates maximum quadtree tile zoom level (`4..=21`) and triggers a background LOD refresh.
    pub fn set_max_tile_level(&mut self, max_tile_level: u8) {
        let clamped = max_tile_level.clamp(4, 21);
        if self.input.max_tile_level == clamped {
            return;
        }
        self.input.max_tile_level = clamped;
        if !self.stopped.load(Ordering::Relaxed) {
            let idle_f = self.idle_refinement_factor();
            self.worker
                .request_update_with_idle(self.input.clone(), idle_f);
        }
    }

}
