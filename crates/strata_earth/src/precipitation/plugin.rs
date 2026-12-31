use std::any::Any;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, RwLock};

use strata_render::camera64::DVec3;
use strata_render::scene3d::{
    RetainedParticleBillboard, RetainedParticleLayer, RetainedParticleSprite, RetainedTileTexture,
};

use crate::geodesy::{
    ecef_to_geodetic, project_morphed_point_and_frame, stabilized_surface_morph, Geodetic,
};
use crate::plugins::{
    EarthParticleContext, EarthPlugin, EarthPluginFrameContext, EarthPluginHooks,
};

use super::atmosphere::{smoothstep_f64, CloudCeiling, CLOUD_SHELL_ALTITUDE_M};
use super::layers::{
    physical_precipitation_evaluator, ParticleBillboard, ParticleSprite, PrecipitationConfig,
    PrecipitationEvalContext, PrecipitationEvaluator, PrecipitationLayer,
};
use super::providers::{
    AtmosphereQuery, AtmosphereSample, OpenMeteoTemperatureProvider, StaticAtmosphereProvider,
    TemperatureProvider,
};

// ---------------------------------------------------------------------------
// PrecipitationPlugin (First-Class EarthPlugin)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, Default)]
struct LayerToroidalPhase {
    phase_e: f64,
    phase_n: f64,
    phase_z: f64,
}

/// First-class `strata_earth` plugin rendering physically accurate, multi-shell 2D precipitation
/// (rain, sleet, mathematical 2D snowflakes, regional curtains, and custom 2D textured layers) on the GPU.
pub struct PrecipitationPlugin {
    pub enabled: bool,
    config_override: Option<PrecipitationConfig>,
    evaluator: PrecipitationEvaluator,
    temperature_provider: Option<Arc<dyn TemperatureProvider>>,
    live_meteo: OpenMeteoTemperatureProvider,
    sim_time_s: f64,
    pending_dt_s: f64,
    last_eye_world: Option<DVec3>,
    layer_phases: HashMap<u64, LayerToroidalPhase>,
    last_sample: Arc<RwLock<Option<AtmosphereSample>>>,
}

impl Default for PrecipitationPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl PrecipitationPlugin {
    pub const ID: &'static str = "precipitation";

    /// Creates a new `PrecipitationPlugin` using [`physical_precipitation_evaluator`] and
    /// standard ISA sea-level atmospheric thermodynamics.
    pub fn new() -> Self {
        Self {
            enabled: true,
            config_override: None,
            evaluator: Arc::new(physical_precipitation_evaluator),
            temperature_provider: None,
            live_meteo: OpenMeteoTemperatureProvider::new(),
            sim_time_s: 0.0,
            pending_dt_s: 0.0,
            last_eye_world: None,
            layer_phases: HashMap::new(),
            last_sample: Arc::new(RwLock::new(None)),
        }
    }

    /// Attaches a custom [`PrecipitationConfig`] override directly on this plugin instance.
    pub fn with_config(mut self, config: PrecipitationConfig) -> Self {
        self.config_override = Some(config);
        self
    }

    /// Installs a custom functional [`PrecipitationEvaluator`] controlling which 2D layers render.
    pub fn with_evaluator<F>(mut self, evaluator: F) -> Self
    where
        F: Fn(&PrecipitationEvalContext<'_>) -> Vec<PrecipitationLayer> + Send + Sync + 'static,
    {
        self.evaluator = Arc::new(evaluator);
        self
    }

    /// Replaces the active evaluator at runtime.
    pub fn set_evaluator(&mut self, evaluator: PrecipitationEvaluator) {
        self.evaluator = evaluator;
    }

    /// Installs a custom [`TemperatureProvider`] (e.g., [`OpenMeteoTemperatureProvider`] or
    /// [`FnTemperatureProvider`]).
    pub fn with_temperature_provider<P: TemperatureProvider>(mut self, provider: P) -> Self {
        self.temperature_provider = Some(Arc::new(provider));
        self
    }

    /// Replaces or clears the custom [`TemperatureProvider`] at runtime.
    pub fn set_temperature_provider(&mut self, provider: Option<Arc<dyn TemperatureProvider>>) {
        self.temperature_provider = provider;
    }

    /// Returns the most recently evaluated [`AtmosphereSample`] at the camera's position & altitude.
    pub fn last_atmosphere_sample(&self) -> Option<AtmosphereSample> {
        self.last_sample.read().ok().and_then(|g| *g)
    }

    #[inline]
    fn active_config<'a>(&'a self, input_cfg: &'a PrecipitationConfig) -> &'a PrecipitationConfig {
        self.config_override.as_ref().unwrap_or(input_cfg)
    }

    fn compute_camera_geo_and_basis(
        ctx: &EarthParticleContext<'_>,
    ) -> (DVec3, DVec3, Geodetic, DVec3, DVec3, DVec3) {
        let up_hint = ctx
            .input
            .camera_up_ecef
            .map(|[x, y, z]| DVec3::new(x, y, z));
        let flat_t = ctx
            .low_level
            .local_25d_blend
            .max(ctx.low_level.map_2d_morph);
        let morph = stabilized_surface_morph(
            ctx.input.camera.focus,
            flat_t as f64,
            ctx.low_level.map_2d_morph as f64,
            ctx.input.tile_projection,
        );
        let placement = ctx.input.camera.placement_for_morph(morph, up_hint);
        let eye_world = placement.eye;
        let aim_world = placement.aim;

        let focus_geo = ctx.input.camera.focus;
        let (focus_origin, focus_frame) =
            project_morphed_point_and_frame(focus_geo.lat_deg, focus_geo.lon_deg, 0.0, morph);

        let eye_geo = if flat_t > 0.05 {
            // In 2.5D/2D morphed space, compute exact height & local lat/lon relative to morphed focus frame.
            let rel = eye_world.sub(focus_origin);
            let rel_e = rel.dot(focus_frame.east);
            let rel_n = rel.dot(focus_frame.north);
            let rel_u = rel.dot(focus_frame.up).max(0.0);
            let m_per_deg = crate::geodesy::wgs84::A.to_radians();
            let lat = (focus_geo.lat_deg + rel_n / m_per_deg).clamp(-89.95, 89.95);
            let cos_lat = if crate::geodesy::is_canonical_2d_morph(morph.map_2d_morph) {
                1.0
            } else {
                lat.to_radians().cos().abs().max(0.15)
            };
            let lon = ((focus_geo.lon_deg + rel_e / (m_per_deg * cos_lat)) + 180.0)
                .rem_euclid(360.0)
                - 180.0;
            Geodetic::new(lat, lon, rel_u)
        } else {
            ecef_to_geodetic(eye_world)
        };

        let (_, eye_frame) = project_morphed_point_and_frame(
            eye_geo.lat_deg,
            eye_geo.lon_deg,
            eye_geo.height_m,
            morph,
        );
        (
            eye_world,
            aim_world,
            eye_geo,
            eye_frame.east,
            eye_frame.north,
            eye_frame.up,
        )
    }

    fn effective_intensity(
        cfg: &PrecipitationConfig,
        weather_snapshot: Option<&crate::weather_api::WeatherSnapshot>,
    ) -> f32 {
        let base_p = if cfg.sync_with_base_weather {
            weather_snapshot
                .map(|ws| ws.precipitation_intensity.clamp(0.0, 2.5))
                .unwrap_or(0.0)
        } else {
            0.0
        };
        if cfg.enabled {
            if base_p > 0.02 {
                base_p
            } else {
                cfg.intensity.clamp(0.0, 2.5)
            }
        } else if base_p > 0.02 {
            base_p
        } else {
            0.0
        }
    }

    fn is_below_ceiling_for_tick(&self, ctx: &EarthPluginFrameContext<'_>) -> bool {
        if !self.enabled {
            return false;
        }
        let cfg = self.active_config(&ctx.input.precipitation);
        let eff_int = Self::effective_intensity(cfg, ctx.weather_snapshot.as_ref());
        if eff_int <= 0.002 {
            return false;
        }
        if !cfg.respect_cloud_ceiling {
            return true;
        }
        let max_ceiling = if cfg.sync_with_base_weather {
            ctx.weather_snapshot
                .map(|ws| ws.atmosphere.cloud_ceiling_msl_m)
                .unwrap_or_else(|| match cfg.atmosphere.cloud_ceiling {
                    CloudCeiling::FixedMsl(alt) => alt,
                    CloudCeiling::AboveGround(agl) => agl + 9_000.0,
                    CloudCeiling::CloudShell => CLOUD_SHELL_ALTITUDE_M,
                })
        } else {
            match cfg.atmosphere.cloud_ceiling {
                CloudCeiling::FixedMsl(alt) => alt,
                CloudCeiling::AboveGround(agl) => agl + 9_000.0,
                CloudCeiling::CloudShell => CLOUD_SHELL_ALTITUDE_M,
            }
        };
        ctx.altitude_m <= max_ceiling + 250.0
    }
}

impl EarthPlugin for PrecipitationPlugin {
    fn id(&self) -> &'static str {
        Self::ID
    }

    fn hooks(&self) -> EarthPluginHooks {
        EarthPluginHooks::TICK | EarthPluginHooks::PARTICLES
    }

    fn is_enabled(&self) -> bool {
        self.enabled
    }

    fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    fn wants_animation_tick(&self, ctx: &EarthPluginFrameContext<'_>) -> bool {
        self.is_below_ceiling_for_tick(ctx)
    }

    fn on_tick(&mut self, dt_s: f64, ctx: &EarthPluginFrameContext<'_>) -> bool {
        if !self.is_below_ceiling_for_tick(ctx) {
            return false;
        }
        let dt = dt_s.clamp(0.0, 0.1);
        self.sim_time_s += dt;
        self.pending_dt_s += dt;
        true
    }

    fn on_particle_layers(
        &mut self,
        ctx: &mut EarthParticleContext<'_>,
        layers_out: &mut Vec<RetainedParticleLayer>,
        textures_out: &mut Vec<Arc<RetainedTileTexture>>,
    ) {
        let cfg = self.active_config(&ctx.input.precipitation).clone();
        let eff_intensity = Self::effective_intensity(&cfg, ctx.weather_snapshot.as_ref());
        if !self.enabled || eff_intensity <= 0.002 {
            self.pending_dt_s = 0.0;
            self.last_eye_world = None;
            return;
        }

        let (eye_world, aim_world, eye_geo, east, north, up) =
            Self::compute_camera_geo_and_basis(ctx);
        let ground_elev_m = if ctx.input.elevation_enabled {
            ctx.sample_ground_elevation_m(eye_geo.lat_deg, eye_geo.lon_deg)
                .max(0.0)
        } else {
            0.0
        };
        let eye_alt_msl = eye_geo.height_m.max(0.0);
        let camera_agl_m = (eye_alt_msl - ground_elev_m).max(0.0);

        let sample = self.sample_atmosphere(ctx, &cfg, eye_geo, eye_alt_msl, ground_elev_m);
        if let Ok(mut guard) = self.last_sample.write() {
            *guard = Some(sample);
        }

        let ceiling_msl = sample.cloud_ceiling_msl_m;
        let fade_band = cfg.atmosphere.cloud_fade_band_m.max(50.0);
        let cloud_envelope = if cfg.respect_cloud_ceiling {
            (1.0 - smoothstep_f64(ceiling_msl - fade_band, ceiling_msl, eye_alt_msl)) as f32
        } else {
            1.0
        };

        // Compute world-locked ENU camera displacement since last emission (panning right -> +delta_e).
        let (delta_e, delta_n, delta_u) = match self.last_eye_world {
            Some(prev) => {
                let d = eye_world.sub(prev);
                if d.length() < 50_000.0 {
                    (d.dot(east), d.dot(north), d.dot(up))
                } else {
                    (0.0, 0.0, 0.0)
                }
            }
            None => (0.0, 0.0, 0.0),
        };
        self.last_eye_world = Some(eye_world);
        let dt_step = self.pending_dt_s;
        self.pending_dt_s = 0.0;

        if cfg.respect_cloud_ceiling && cloud_envelope <= 0.002 {
            return;
        }

        // Resolve wind velocity cleanly: unified Base Weather snapshot -> live sounding -> configured wind speed/angle.
        let eff_wind = if cfg.sync_with_base_weather {
            ctx.weather_snapshot
                .map(|ws| ws.wind.to_enu_mps())
                .or(sample.wind_mps)
                .unwrap_or_else(|| cfg.resolved_wind_enu())
        } else {
            sample.wind_mps.unwrap_or_else(|| cfg.resolved_wind_enu())
        };

        let forward_horiz = Self::compute_forward_horiz(eye_world, aim_world, east, north);

        let eval_ctx = PrecipitationEvalContext {
            config: &cfg,
            camera_lat_deg: eye_geo.lat_deg,
            camera_lon_deg: eye_geo.lon_deg,
            camera_altitude_msl_m: eye_alt_msl,
            ground_elevation_m: ground_elev_m,
            camera_agl_m,
            atmosphere: sample,
            cloud_envelope,
            intensity: eff_intensity,
            time_s: self.sim_time_s,
            wind_mps: eff_wind,
            view_mode: ctx.input.view_mode,
            map_2d_morph: ctx.low_level.map_2d_morph,
        };

        let layers = (self.evaluator)(&eval_ctx);
        let mut seen_tex_ids: HashSet<u64> = HashSet::new();
        let wrapped_time_s = (self.sim_time_s % 3_600.0) as f32;

        for layer in layers {
            if let Some(retained) = self.build_retained_layer(
                layer,
                &cfg,
                (delta_e, delta_n, delta_u),
                dt_step,
                wrapped_time_s,
                (east, north, up),
                forward_horiz,
                eye_alt_msl,
                ground_elev_m,
                ceiling_msl,
                fade_band,
                &mut seen_tex_ids,
                textures_out,
            ) {
                layers_out.push(retained);
            }
        }
    }

    fn as_any(&self) -> Option<&dyn Any> {
        Some(self)
    }

    fn as_any_mut(&mut self) -> Option<&mut dyn Any> {
        Some(self)
    }
}

impl PrecipitationPlugin {
    fn sample_atmosphere(
        &self,
        ctx: &EarthParticleContext<'_>,
        cfg: &PrecipitationConfig,
        eye_geo: Geodetic,
        eye_alt_msl: f64,
        ground_elev_m: f64,
    ) -> AtmosphereSample {
        let query = AtmosphereQuery {
            lat_deg: eye_geo.lat_deg,
            lon_deg: eye_geo.lon_deg,
            altitude_msl_m: eye_alt_msl,
            ground_elevation_m: ground_elev_m,
        };
        let sample = if let Some(ref custom_provider) = self.temperature_provider {
            custom_provider.sample(query, &cfg.atmosphere)
        } else if cfg.sync_with_base_weather {
            if let Some(ws) = ctx.weather_snapshot {
                ws.atmosphere
            } else if cfg.use_live_temperature {
                self.live_meteo.sample(query, &cfg.atmosphere)
            } else {
                StaticAtmosphereProvider.sample(query, &cfg.atmosphere)
            }
        } else if cfg.use_live_temperature {
            self.live_meteo.sample(query, &cfg.atmosphere)
        } else {
            StaticAtmosphereProvider.sample(query, &cfg.atmosphere)
        };
        sample
    }

    fn compute_forward_horiz(
        eye_world: DVec3,
        aim_world: DVec3,
        east: DVec3,
        north: DVec3,
    ) -> DVec3 {
        // Ground-projected horizontal forward vector for forward-biased frustum filling (fades cleanly to 0 at nadir).
        let look_vec = aim_world.sub(eye_world);
        let look_len = look_vec.length().max(1e-6);
        let look_dir = look_vec.scale(1.0 / look_len);
        let look_e = look_dir.dot(east);
        let look_n = look_dir.dot(north);
        let horiz_len = (look_e * look_e + look_n * look_n).sqrt();
        let forward_horiz = if horiz_len > 0.04 {
            let ramp = smoothstep_f64(0.04, 0.25, horiz_len);
            let scale = ramp / horiz_len;
            east.scale(look_e * scale).add(north.scale(look_n * scale))
        } else {
            DVec3::new(0.0, 0.0, 0.0)
        };
        forward_horiz
    }

    #[allow(clippy::too_many_arguments)]
    fn build_retained_layer(
        &mut self,
        layer: PrecipitationLayer,
        cfg: &PrecipitationConfig,
        delta_enu: (f64, f64, f64),
        dt_step: f64,
        wrapped_time_s: f32,
        basis: (DVec3, DVec3, DVec3),
        forward_horiz: DVec3,
        eye_alt_msl: f64,
        ground_elev_m: f64,
        ceiling_msl: f64,
        fade_band: f64,
        seen_tex_ids: &mut HashSet<u64>,
        textures_out: &mut Vec<Arc<RetainedTileTexture>>,
    ) -> Option<RetainedParticleLayer> {
        let (delta_e, delta_n, delta_u) = delta_enu;
        let (east, north, up) = basis;
        if layer.intensity <= 0.002 || layer.color[3] <= 0.002 || layer.max_particles == 0 {
            return None;
        }
        let particle_count = ((layer.max_particles as f32) * layer.intensity.min(2.0))
            .round()
            .clamp(1.0, 16_384.0) as u32;
        let extent_xy = (layer.volume_size_m[0] as f64).max(4.0);
        let extent_z = (layer.volume_size_m[1] as f64).max(4.0);

        // Incremental f64 toroidal phase update in normalized [0, 1) cycles with sub-Nyquist
        // pan clamping on tight near-camera shells to prevent wrap-aliasing / perceived state
        // resets during fast high-altitude panning while preserving exact opposite-direction flow!
        let max_pan_cycle = if extent_xy < 240.0 { 0.16 } else { 0.35 };
        let pan_e = (-delta_e / extent_xy).clamp(-max_pan_cycle, max_pan_cycle);
        let pan_n = (-delta_n / extent_xy).clamp(-max_pan_cycle, max_pan_cycle);
        let pan_u = (-delta_u / extent_z).clamp(-0.24, 0.24);

        let state = self.layer_phases.entry(layer.id).or_default();
        state.phase_e =
            (state.phase_e + ((layer.wind_mps[0] as f64) * dt_step) / extent_xy + pan_e)
                .rem_euclid(1.0);
        state.phase_n =
            (state.phase_n + ((layer.wind_mps[1] as f64) * dt_step) / extent_xy + pan_n)
                .rem_euclid(1.0);
        state.phase_z = (state.phase_z - ((layer.fall_speed_mps as f64) * dt_step) / extent_z
            + pan_u)
            .rem_euclid(1.0);

        let sprite = match &layer.sprite {
            ParticleSprite::RainStreak => RetainedParticleSprite::ProceduralStreak,
            ParticleSprite::Snowflake => RetainedParticleSprite::ProceduralSnowflake,
            ParticleSprite::SleetPellet => RetainedParticleSprite::ProceduralPellet,
            ParticleSprite::Curtain => RetainedParticleSprite::ProceduralCurtain,
            ParticleSprite::Texture {
                id,
                revision,
                width,
                height,
                rgba8,
            } => {
                if seen_tex_ids.insert(*id) {
                    textures_out.push(Arc::new(RetainedTileTexture {
                        id: *id,
                        revision: *revision,
                        width: *width,
                        height: *height,
                        rgba8: Arc::clone(rgba8),
                    }));
                }
                RetainedParticleSprite::Textured(*id)
            }
        };

        let billboard = match layer.billboard {
            ParticleBillboard::VelocityAligned => RetainedParticleBillboard::VelocityAligned,
            ParticleBillboard::CameraFacing => RetainedParticleBillboard::CameraFacing,
        };

        let ceiling_for_shader = if cfg.respect_cloud_ceiling {
            ceiling_msl as f32
        } else {
            1.0e9_f32
        };

        let bias_m = layer.forward_bias_frac.clamp(0.0, 0.65) * (extent_xy as f32);
        let forward_bias_world = [
            (forward_horiz.x as f32) * bias_m,
            (forward_horiz.y as f32) * bias_m,
            (forward_horiz.z as f32) * bias_m,
        ];
        let near_clip = if matches!(layer.sprite, ParticleSprite::Curtain) {
            (extent_xy as f32 * 0.14).clamp(45.0, 320.0)
        } else if extent_xy > 240.0 {
            (extent_xy as f32 * 0.06).clamp(8.0, 65.0)
        } else {
            (extent_xy as f32 * 0.032).clamp(0.8, 3.5)
        };

        Some(RetainedParticleLayer {
            id: layer.id,
            particle_count,
            sprite,
            billboard,
            basis_east: [east.x as f32, east.y as f32, east.z as f32],
            basis_north: [north.x as f32, north.y as f32, north.z as f32],
            basis_up: [up.x as f32, up.y as f32, up.z as f32],
            forward_bias_world,
            wrapped_phase: [
                state.phase_e as f32,
                state.phase_n as f32,
                state.phase_z as f32,
            ],
            altitude_bounds: [
                eye_alt_msl as f32,
                ground_elev_m as f32,
                ceiling_for_shader,
                fade_band as f32,
            ],
            volume_params: [extent_xy as f32, extent_z as f32, 0.24, near_clip],
            motion_params: [
                layer.fall_speed_mps,
                layer.wind_mps[0],
                layer.wind_mps[1],
                wrapped_time_s,
            ],
            size_params: [
                layer.particle_size_m[0],
                layer.particle_size_m[1],
                layer.velocity_stretch,
                layer.spin_rad_s,
            ],
            flutter_clamp: [
                layer.flutter[0],
                layer.flutter[1],
                layer.screen_px_clamp[0],
                layer.screen_px_clamp[1],
            ],
            color: layer.color,
            seed: layer.seed,
        })
    }
}
