use crate::gltf::WeatherConfig;
use crate::plugins::{EarthPluginFrameContext, EarthPluginHooks, OceanWavesPlugin, WeatherPlugin};
use crate::precipitation::{AtmosphereSample, PrecipitationConfig, PrecipitationEvaluator, PrecipitationPlugin, TemperatureProvider};
use crate::scene::{EarthInput, LocalAtmosphereConfig, OceanWavesConfig, SpaceEnvironmentConfig};
use crate::weather_api::{BaseWeatherConfig, WeatherProvider, WeatherSnapshot};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use strata_render::scene3d::RetainedScene3D;
use super::viewport::EarthViewport;

impl EarthViewport {
    #[inline]
    pub fn retained_scene(&self) -> RetainedScene3D {
        self.retained.clone()
    }

    #[inline]
    pub fn input(&self) -> &EarthInput {
        &self.input
    }

    #[inline]
    pub fn elevation_enabled(&self) -> bool {
        self.input.elevation_enabled
    }

    #[inline]
    pub fn labels_enabled(&self) -> bool {
        self.input.layers.labels
    }

    /// Toggles geographic map labels in O(1) without rebuilding terrain geometry.
    pub fn set_labels_enabled(&mut self, enabled: bool) {
        self.input.layers.labels = enabled;
    }

    #[inline]
    pub fn buildings_enabled(&self) -> bool {
        self.input.layers.buildings
    }

    /// Toggles extruded 3D building rendering from the configured [`crate::scene::BuildingSource`].
    pub fn set_buildings_enabled(&mut self, enabled: bool) {
        if self.input.layers.buildings == enabled {
            return;
        }
        self.input.layers.buildings = enabled;
        self.publish_camera_and_overlays();
        if !self.stopped.load(Ordering::Relaxed) {
            let idle_f = self.idle_refinement_factor();
            self.worker
                .request_update_with_idle(self.input.clone(), idle_f);
        }
    }

    /// Installs or clears a [`crate::scene::BuildingSource`] on the background worker and refreshes the view.
    pub fn set_building_source(
        &mut self,
        source: Option<Box<dyn crate::scene::BuildingSource + Send>>,
    ) {
        self.worker.set_building_source(source);
        if !self.stopped.load(Ordering::Relaxed) {
            let idle_f = self.idle_refinement_factor();
            self.worker
                .request_update_with_idle(self.input.clone(), idle_f);
        }
    }

    #[inline]
    pub fn graticule_enabled(&self) -> bool {
        self.input.layers.graticule
    }

    /// Toggles the geodetic meridian/parallel graticule overlay in O(1).
    pub fn set_graticule_enabled(&mut self, enabled: bool) {
        if self.input.layers.graticule == enabled {
            return;
        }
        self.input.layers.graticule = enabled;
        self.publish_camera_and_overlays();
        if !self.stopped.load(Ordering::Relaxed) {
            let idle_f = self.idle_refinement_factor();
            self.worker
                .request_update_with_idle(self.input.clone(), idle_f);
        }
    }

    /// Toggles live heightmap (DEM) fetching and terrain relief displacement cleanly.
    ///
    /// Immediately re-evaluates all [`crate::geodesy::AltitudeMode::Terrain`] objects in
    /// [`EarthWorld`] (`DEM + altitude_m` when `true`; `0.0 + altitude_m` above sea level when `false`).
    pub fn set_elevation_enabled(&mut self, enabled: bool) {
        if self.input.elevation_enabled == enabled {
            return;
        }
        self.input.elevation_enabled = enabled;
        self.refresh_world_objects();
        if self.input.precipitation.enabled
            || self.had_active_particles
            || self.input.ocean_waves.enabled
            || self.had_active_ocean
        {
            self.publish_camera_and_particles_and_ocean();
        }
        if !self.stopped.load(Ordering::Relaxed) {
            self.worker.request_update(self.input.clone());
        }
    }

    #[inline]
    pub fn space_config(&self) -> &SpaceEnvironmentConfig {
        &self.input.space
    }

    /// Updates planetary lighting, starfield, Sun/Moon, satellites, and city-light configuration in O(1).
    pub fn set_space_config(&mut self, space: SpaceEnvironmentConfig) {
        let need_worker = self.input.space.city_lights != space.city_lights
            || self.input.space.satellites_visible != space.satellites_visible
            || self.input.space.stars_visible != space.stars_visible
            || self.input.space.skybox_survey != space.skybox_survey
            || self.input.space.skybox_quality != space.skybox_quality;
        self.input.space = space;
        self.publish_camera_and_overlays();
        if need_worker && !self.stopped.load(Ordering::Relaxed) {
            self.worker.request_update(self.input.clone());
        }
    }

    #[inline]
    pub fn local_atmosphere_config(&self) -> &LocalAtmosphereConfig {
        &self.input.local_atmosphere
    }

    /// Updates optional realistic 2.5D sky, Sun, night stars, terrain lighting, and mountain shadow config in O(1).
    pub fn set_local_atmosphere_config(&mut self, config: LocalAtmosphereConfig) {
        let need_night_tiles = (self.input.local_atmosphere.night_stars_sync
            && self.input.local_atmosphere.terrain_lighting)
            != (config.night_stars_sync && config.terrain_lighting);
        self.input.local_atmosphere = config;
        self.publish_camera_and_particles_and_ocean();
        if need_night_tiles && !self.stopped.load(Ordering::Relaxed) {
            self.worker.request_update(self.input.clone());
        }
    }

    #[inline]
    pub fn base_weather_config(&self) -> &BaseWeatherConfig {
        &self.input.base_weather
    }

    /// Updates the unified Base Weather API configuration in O(1), propagating coherently to
    /// 2.5D sky/haze, 2.5D/3D cloud darkening, precipitation, and GPU ocean wave trains.
    pub fn set_base_weather_config(&mut self, config: BaseWeatherConfig) {
        self.input.base_weather = config;
        self.publish_camera_and_particles_and_ocean();
    }

    /// Installs or clears a custom unified [`WeatherProvider`] driving precipitation, clouds,
    /// sky darkening, and ocean wind transitions coherently.
    pub fn set_weather_provider(&mut self, provider: Option<Arc<dyn WeatherProvider>>) {
        self.weather_provider = provider.clone();
        self.worker.set_weather_provider(provider);
        self.publish_camera_and_particles_and_ocean();
        if !self.stopped.load(Ordering::Relaxed) {
            let idle_f = self.idle_refinement_factor();
            self.worker
                .request_update_with_idle(self.input.clone(), idle_f);
        }
    }

    /// Returns the most recently evaluated unified [`WeatherSnapshot`], if `base_weather.enabled` is active.
    #[inline]
    pub fn last_weather_snapshot(&self) -> Option<WeatherSnapshot> {
        self.last_weather_snapshot
    }

    #[inline]
    pub fn weather_config(&self) -> &WeatherConfig {
        &self.input.weather
    }

    /// Updates global & local cloud-shell configuration in O(1) without terrain rebuilds.
    pub fn set_weather_config(&mut self, weather: WeatherConfig) {
        let need_worker = self.input.weather.global_cloud_map != weather.global_cloud_map
            || self.input.weather.cloud_resolution != weather.cloud_resolution;
        self.input.weather = weather;
        self.publish_camera_and_overlays();
        if need_worker && !self.stopped.load(Ordering::Relaxed) {
            self.worker.request_update(self.input.clone());
        }
    }

    #[inline]
    pub fn precipitation_config(&self) -> &PrecipitationConfig {
        &self.input.precipitation
    }

    /// Updates GPU-instanced 2D camera-local precipitation & atmospheric configuration in O(1).
    pub fn set_precipitation_config(&mut self, precipitation: PrecipitationConfig) {
        let enabled = precipitation.enabled;
        self.input.precipitation = precipitation;
        if enabled {
            if self.plugins.contains(PrecipitationPlugin::ID) {
                let _ = self.plugins.set_enabled(PrecipitationPlugin::ID, true);
            } else {
                self.plugins.register(PrecipitationPlugin::new());
            }
        }
        self.publish_camera_and_particles();
    }

    /// Convenience toggle enabling or disabling [`PrecipitationPlugin`] rendering in O(1).
    pub fn set_precipitation_enabled(&mut self, enabled: bool) {
        let mut cfg = self.input.precipitation.clone();
        cfg.enabled = enabled;
        self.set_precipitation_config(cfg);
    }

    /// Installs a custom functional [`PrecipitationEvaluator`] on the active [`PrecipitationPlugin`].
    pub fn set_precipitation_evaluator(&mut self, evaluator: PrecipitationEvaluator) {
        if !self.plugins.contains(PrecipitationPlugin::ID) {
            self.plugins.register(PrecipitationPlugin::new());
        }
        let _ =
            self.plugins
                .with_plugin_mut::<PrecipitationPlugin, _>(PrecipitationPlugin::ID, |p| {
                    p.set_evaluator(evaluator);
                });
        self.publish_camera_and_particles();
    }

    /// Installs or clears a custom [`TemperatureProvider`] on the active [`PrecipitationPlugin`].
    pub fn set_temperature_provider(&mut self, provider: Option<Arc<dyn TemperatureProvider>>) {
        if !self.plugins.contains(PrecipitationPlugin::ID) {
            self.plugins.register(PrecipitationPlugin::new());
        }
        let _ =
            self.plugins
                .with_plugin_mut::<PrecipitationPlugin, _>(PrecipitationPlugin::ID, |p| {
                    p.set_temperature_provider(provider);
                });
        self.publish_camera_and_particles();
    }

    /// Returns the most recently evaluated [`AtmosphereSample`] from [`PrecipitationPlugin`], if any.
    pub fn last_atmosphere_sample(&self) -> Option<AtmosphereSample> {
        self.plugins
            .with_plugin::<PrecipitationPlugin, _>(PrecipitationPlugin::ID, |p| {
                p.last_atmosphere_sample()
            })
            .flatten()
    }

    #[inline]
    pub fn ocean_waves_config(&self) -> &OceanWavesConfig {
        &self.input.ocean_waves
    }

    /// Updates optional GPU-native physical ocean waves & coastal surf configuration in O(1).
    pub fn set_ocean_waves_config(&mut self, ocean_waves: OceanWavesConfig) {
        let was_enabled = self.input.ocean_waves.enabled;
        let enabled = ocean_waves.enabled;
        let coastal_turned_on =
            !self.input.ocean_waves.coastal_shoaling && ocean_waves.coastal_shoaling;
        self.input.ocean_waves = ocean_waves;
        if enabled {
            if self.plugins.contains(OceanWavesPlugin::ID) {
                let _ = self.plugins.set_enabled(OceanWavesPlugin::ID, true);
            } else {
                self.plugins.register(OceanWavesPlugin::new());
            }
        }
        self.publish_camera_and_ocean();
        if ((!was_enabled && enabled) || coastal_turned_on) && !self.stopped.load(Ordering::Relaxed)
        {
            self.worker.request_update(self.input.clone());
        }
    }

    /// Convenience toggle enabling or disabling animated wavy ocean renders on non-land surfaces.
    pub fn set_ocean_waves_enabled(&mut self, enabled: bool) {
        let mut cfg = self.input.ocean_waves.clone();
        cfg.enabled = enabled;
        self.set_ocean_waves_config(cfg);
    }

    /// Updates simulation UNIX UTC timestamp (O(1) solar/lunar/sidereal/satellite uniform update).
    pub fn set_sim_time_unix_s(&mut self, unix_utc_s: f64) {
        self.input.sim_time_unix_s = unix_utc_s;
        self.publish_camera_and_overlays();
    }

    /// Returns `true` when global cloud spin, active precipitation, or unified weather precipitation need ticks.
    pub fn has_active_weather_animation(&self) -> bool {
        let ll = self.input.low_level_state();
        let flat_t = ll.local_25d_blend.max(ll.map_2d_morph);
        let w = &self.input.weather;
        let spin_3d = self.plugins.is_active(WeatherPlugin::ID)
            && w.global_cloud_map
            && self.input.layers.clouds
            && flat_t < 0.85
            && w.global_cloud_spin_rad_s.abs() > 1e-9;
        let precip = self.plugins.is_active(PrecipitationPlugin::ID)
            && ((self.input.precipitation.enabled && self.input.precipitation.intensity > 0.002)
                || (self.input.base_weather.enabled
                    && self.input.precipitation.sync_with_base_weather));
        spin_3d || precip
    }

    /// Advances active weather & precipitation animations by `dt_s` seconds synchronously in O(1).
    pub fn step_weather(&mut self, dt_s: f64) -> bool {
        if !self.has_active_weather_animation() {
            return false;
        }
        let ws = self.resolve_weather_snapshot();
        let ground_elevation_m = self.sample_ground_elevation_m(
            self.input.camera.focus.lat_deg,
            self.input.camera.focus.lon_deg,
        );
        let ctx = EarthPluginFrameContext {
            input: &self.input,
            low_level: self.input.low_level_state(),
            altitude_m: self.input.camera.altitude_m(),
            ground_elevation_m,
            time_s: self.input.weather.weather_time_s,
            overlay_rev: self.overlay_rev,
            is_dragging: false,
            weather_snapshot: ws,
        };
        let (other_dirty, particle_dirty, ocean_dirty) = self.plugins.run_tick_detailed(dt_s, &ctx);
        if other_dirty {
            self.publish_camera_and_overlays();
            true
        } else if particle_dirty && ocean_dirty {
            self.publish_camera_and_particles_and_ocean();
            true
        } else if particle_dirty {
            self.publish_camera_and_particles();
            true
        } else if ocean_dirty {
            self.publish_camera_and_ocean();
            true
        } else {
            false
        }
    }

    /// Advances all animated plugins (precipitation, GPU ocean waves, cloud spin, satellites, custom plugins) in O(1).
    pub fn step_dynamic_overlays(&mut self, dt_s: f64, tick_satellites: bool) -> bool {
        self.step_dynamic_overlays_coalesced(dt_s, tick_satellites, false)
    }

    /// Advances all animated plugins in O(1), optionally deferring retained-scene publication
    /// into an immediately following [`Self::update_camera`] or [`Self::update_camera_with_up`]
    /// call so active camera motion publishes camera + ocean/overlay state at most once per frame.
    pub fn step_dynamic_overlays_coalesced(
        &mut self,
        dt_s: f64,
        tick_satellites: bool,
        defer_publish: bool,
    ) -> bool {
        let clamped_dt = if dt_s.is_finite() {
            dt_s.clamp(0.0, 0.25)
        } else {
            0.0
        };
        self.world_sync_time_s += clamped_dt;

        let ll = self.input.low_level_state();
        let ws = self.resolve_weather_snapshot();
        let ground_elevation_m = self.sample_ground_elevation_m(
            self.input.camera.focus.lat_deg,
            self.input.camera.focus.lon_deg,
        );
        let ctx = EarthPluginFrameContext {
            input: &self.input,
            low_level: ll,
            altitude_m: self.input.camera.altitude_m(),
            ground_elevation_m,
            time_s: self.input.weather.weather_time_s,
            overlay_rev: self.overlay_rev,
            is_dragging: !tick_satellites,
            weather_snapshot: ws,
        };
        let has_world_sync = self
            .plugins
            .active_hooks()
            .intersects(EarthPluginHooks::WORLD_SYNC);
        let wants_tick = self.plugins.any_wants_animation_tick(&ctx);
        if !wants_tick && !has_world_sync {
            return false;
        }
        let (other_dirty, particle_dirty, ocean_dirty) = if wants_tick {
            self.plugins.run_tick_detailed(dt_s, &ctx)
        } else {
            (false, false, false)
        };
        let world_dirty = if has_world_sync {
            self.sync_world_plugins(clamped_dt, !tick_satellites)
        } else {
            false
        };
        self.sync_gpu_extension_state(ws);
        if defer_publish {
            if other_dirty {
                self.pending_overlay_publish = true;
            }
            if particle_dirty {
                self.pending_particle_publish = true;
            }
            if ocean_dirty {
                self.pending_ocean_publish = true;
            }
            if world_dirty {
                self.pending_world_publish = true;
            }
            return other_dirty || particle_dirty || ocean_dirty || world_dirty;
        }
        if other_dirty {
            self.publish_camera_and_overlays();
            true
        } else if world_dirty && (particle_dirty || ocean_dirty) {
            let cam_u = self.camera_uniforms_with_weather(ws);
            let dyn_meshes = self.build_dynamic_overlays();
            let (assets, instances) = self.compile_world_retained();
            let (p_layers, p_textures) = self.build_particle_layers(ws);
            let ocean = self.build_ocean_surface(ws);
            self.retained
                .update_camera_and_world_and_particles_and_ocean(
                    cam_u, dyn_meshes, assets, instances, p_layers, p_textures, ocean,
                );
            true
        } else if world_dirty {
            self.publish_camera_and_world();
            true
        } else if particle_dirty && ocean_dirty {
            self.publish_camera_and_particles_and_ocean();
            true
        } else if particle_dirty {
            self.publish_camera_and_particles();
            true
        } else if ocean_dirty {
            self.publish_camera_and_ocean();
            true
        } else {
            false
        }
    }

}
