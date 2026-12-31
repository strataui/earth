use std::any::Any;
use std::sync::Arc;

use strata_render::scene3d::{RetainedOceanSurface, RetainedOceanWaveTrain};

use crate::geodesy::{wgs84, wrap_longitude, Geodetic};
use crate::plugins::{
    sample_land_mask_at, EarthOceanContext, EarthPlugin, EarthPluginFrameContext, EarthPluginHooks,
    EarthWorldBuildContext, IndexedTileImagery,
};
use crate::scene::{EarthInput, OceanWavesConfig};
use crate::weather_api::WindVector;
use crate::worker::{tile_grid_x, tile_grid_y};

use super::classify::{alloc_coastal_sdf_tex_id, classify_non_land_water_indexed, smoothstep_f32};
use super::sdf_state::{
    geo_distance_approx_m, quantized_coastal_sdf_region, CoastalSdfStore, CoastalSdfWorkerHandle,
    CoastalSdfWorkerState,
};
use super::sdf_worker::update_coastal_sdf_off_thread;

#[derive(Debug, Clone, Copy)]
struct WaveTrainState {
    dir_en: [f32; 2],
    wind_speed_mps: f32,
    phase_time_s: f64,
}

impl WaveTrainState {
    fn from_wind(wind: WindVector) -> Self {
        let rad = wind.angle_deg.to_radians();
        Self {
            dir_en: [rad.sin(), rad.cos()],
            wind_speed_mps: wind.speed_mps.clamp(0.2, 60.0),
            phase_time_s: 0.0,
        }
    }
}

/// GPU-native physical ocean wave spectrum plugin with smooth dual-state wind cross-fading
/// and optional coastal shoreline shoaling & periodic breaking surf.
pub struct OceanWavesPlugin {
    pub enabled: bool,
    pub config_override: Option<OceanWavesConfig>,
    initialized_wind: bool,
    train_a: WaveTrainState,
    train_b: WaveTrainState,
    /// Cross-fade progress (`0.0` = 100% `train_a`, `1.0` = 100% `train_b`).
    blend_t: f32,
    transition_active: bool,
    coastal_sdf_tex_id: u64,
    sdf_store: Arc<CoastalSdfStore>,
}

impl Default for OceanWavesPlugin {
    fn default() -> Self {
        let def_w = WindVector::default();
        let train = WaveTrainState::from_wind(def_w);
        Self {
            enabled: true,
            config_override: None,
            initialized_wind: false,
            train_a: train,
            train_b: train,
            blend_t: 0.0,
            transition_active: false,
            coastal_sdf_tex_id: alloc_coastal_sdf_tex_id(),
            sdf_store: Arc::new(CoastalSdfStore::default()),
        }
    }
}

impl OceanWavesPlugin {
    pub const ID: &'static str = "ocean_waves";

    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_config(mut self, config: OceanWavesConfig) -> Self {
        self.config_override = Some(config);
        self
    }

    fn effective_config<'a>(&'a self, input: &'a EarthInput) -> &'a OceanWavesConfig {
        self.config_override.as_ref().unwrap_or(&input.ocean_waves)
    }

    pub(crate) fn worker_sdf_handle(&self, input: &EarthInput) -> CoastalSdfWorkerHandle {
        let cfg = self.effective_config(input).clone();
        CoastalSdfWorkerHandle {
            enabled: self.enabled && cfg.enabled,
            allow_2d: false,
            config: cfg,
            tex_id: self.coastal_sdf_tex_id,
            store: Arc::clone(&self.sdf_store),
        }
    }

    #[inline]
    pub(crate) fn needs_coastal_sdf_refinement(&self) -> bool {
        self.sdf_store.refinement_pending()
    }

    fn altitude_visibility(alt_m: f64, map_2d_morph: f32) -> f32 {
        if map_2d_morph > 0.05 {
            return 0.0;
        }
        let alt = alt_m as f32;
        1.0 - smoothstep_f32(1_200_000.0, 3_200_000.0, alt)
    }

    fn target_wind(
        &self,
        cfg: &OceanWavesConfig,
        ctx_weather: Option<&crate::weather_api::WeatherSnapshot>,
    ) -> WindVector {
        if cfg.sync_with_weather {
            if let Some(ws) = ctx_weather {
                return ws.wind;
            }
        }
        WindVector::new(cfg.wind_speed_mps, cfg.wind_angle_deg)
    }

    /// Smoothly advances wave phase clocks and cross-fades toward `target` wind with zero phase spin.
    pub fn step_wind_state(
        &mut self,
        dt_s: f64,
        speed_mul: f32,
        transition_s: f32,
        target: WindVector,
    ) {
        let dt = dt_s.clamp(0.0, 0.15);
        let rate = speed_mul.max(0.05) as f64;
        let t_dir = {
            let rad = target.angle_deg.to_radians();
            [rad.sin(), rad.cos()]
        };
        let t_speed = target.speed_mps.clamp(0.2, 60.0);

        if !self.initialized_wind {
            let init = WaveTrainState {
                dir_en: t_dir,
                wind_speed_mps: t_speed,
                phase_time_s: 0.0,
            };
            self.train_a = init;
            self.train_b = init;
            self.blend_t = 0.0;
            self.transition_active = false;
            self.initialized_wind = true;
        }

        // Advance phase clocks continuously (wrap cleanly at 1 hour so f32 stays razor sharp).
        self.train_a.phase_time_s = (self.train_a.phase_time_s + dt * rate).rem_euclid(3_600.0);
        self.train_b.phase_time_s = (self.train_b.phase_time_s + dt * rate).rem_euclid(3_600.0);

        // Compare target against the currently active destination train.
        let dest = if self.transition_active {
            self.train_b
        } else {
            self.train_a
        };
        let dot_dir = (dest.dir_en[0] * t_dir[0] + dest.dir_en[1] * t_dir[1]).clamp(-1.0, 1.0);
        let ang_diff = dot_dir.acos();
        let speed_diff = (dest.wind_speed_mps - t_speed).abs();

        // Trigger a clean dual-state cross-fade when wind direction rotates > 2.5 deg or speed shifts > 0.6 m/s.
        if !self.transition_active && (ang_diff > 0.044 || speed_diff > 0.6) {
            self.train_b = WaveTrainState {
                dir_en: t_dir,
                wind_speed_mps: t_speed,
                phase_time_s: self.train_a.phase_time_s,
            };
            self.blend_t = 0.0;
            self.transition_active = true;
        } else if self.transition_active {
            // Smoothly update destination speed while cross-fading; if direction jumps again mid-fade,
            // commit current dominant state as train_a only once blend passes 0.5.
            let tau = transition_s.clamp(0.4, 20.0) as f64;
            self.blend_t = (self.blend_t as f64 + dt / tau).clamp(0.0, 1.0) as f32;
            if self.blend_t >= 1.0 - 1e-4 {
                self.train_a = self.train_b;
                self.blend_t = 0.0;
                self.transition_active = false;
            } else if ang_diff > 0.25 && self.blend_t > 0.55 {
                self.train_a = self.train_b;
                self.train_b = WaveTrainState {
                    dir_en: t_dir,
                    wind_speed_mps: t_speed,
                    phase_time_s: self.train_a.phase_time_s,
                };
                self.blend_t = 0.0;
            }
        }
    }

    /// Returns `(weight_a, weight_b)` smoothstep blend weights for the dual wave trains.
    #[inline]
    pub fn current_train_weights(&self) -> (f32, f32) {
        if !self.transition_active {
            (1.0, 0.0)
        } else {
            let b = smoothstep_f32(0.0, 1.0, self.blend_t);
            (1.0 - b, b)
        }
    }

    fn is_currently_active(&self, ctx: &EarthPluginFrameContext<'_>) -> bool {
        let cfg = self.effective_config(ctx.input);
        self.enabled
            && cfg.enabled
            && ctx.input.layers.terrain
            && Self::altitude_visibility(ctx.altitude_m, ctx.low_level.map_2d_morph) > 0.01
    }
}

impl EarthPlugin for OceanWavesPlugin {
    fn id(&self) -> &'static str {
        Self::ID
    }

    fn hooks(&self) -> EarthPluginHooks {
        EarthPluginHooks::TICK | EarthPluginHooks::WORLD_BUILD | EarthPluginHooks::OCEAN
    }

    fn is_enabled(&self) -> bool {
        self.enabled
    }

    fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    fn wants_animation_tick(&self, ctx: &EarthPluginFrameContext<'_>) -> bool {
        self.is_currently_active(ctx)
    }

    fn on_tick(&mut self, dt_s: f64, ctx: &EarthPluginFrameContext<'_>) -> bool {
        if !self.is_currently_active(ctx) {
            return false;
        }
        let cfg = self.effective_config(ctx.input).clone();
        let target = self.target_wind(&cfg, ctx.weather_snapshot.as_ref());
        self.step_wind_state(dt_s, cfg.speed, cfg.wind_transition_s, target);
        true
    }

    fn on_world_build(&mut self, ctx: &mut EarthWorldBuildContext<'_>) {
        // In the standard worker pipeline (`RetainedTerrainBuilder::build_frame_with_idle`),
        // coastal SDF generation runs outside all plugin locks right before `run_world_build`
        // so the main UI thread never blocks on the plugin mutex.
        if ctx.coastal_sdf_handled_off_thread {
            return;
        }
        let handle = self.worker_sdf_handle(ctx.input);
        if !handle.enabled {
            return;
        }
        let owned_idx = ctx
            .imagery_snapshot
            .map(|s| Arc::new(IndexedTileImagery::from_snapshot(s)));
        let mut local_state = CoastalSdfWorkerState::default();
        update_coastal_sdf_off_thread(
            &handle,
            &mut local_state,
            ctx.input,
            ctx.low_level,
            1.0,
            ctx.ground_snapshot,
            owned_idx.as_ref(),
        );
    }

    fn on_ocean_surface(
        &mut self,
        ctx: &mut EarthOceanContext<'_>,
    ) -> Option<RetainedOceanSurface> {
        let cfg = self.effective_config(ctx.input).clone();
        if !self.enabled || !cfg.enabled || !ctx.input.layers.terrain {
            return None;
        }

        let alt_m = ctx.input.camera.altitude_m().max(2.0);
        let alt_fade = Self::altitude_visibility(alt_m, ctx.low_level.map_2d_morph);
        if alt_fade <= 0.01 {
            return None;
        }

        let target = self.target_wind(&cfg, ctx.weather_snapshot.as_ref());
        if !self.initialized_wind {
            self.step_wind_state(0.0, cfg.speed, cfg.wind_transition_s, target);
        }

        let focus = Geodetic::new(
            ctx.input.camera.focus.lat_deg.clamp(-84.5, 84.5),
            wrap_longitude(ctx.input.camera.focus.lon_deg),
            0.0,
        );
        let flat_t = ctx
            .low_level
            .local_25d_blend
            .max(ctx.low_level.map_2d_morph)
            .clamp(0.0, 1.0) as f64;
        let morph = crate::geodesy::stabilized_surface_morph(
            ctx.input.camera.focus,
            flat_t,
            ctx.low_level.map_2d_morph as f64,
            ctx.input.tile_projection,
        );
        // Quantize ocean RTE origin to ~0.05 deg cells (~5.5 km) while passing exact conformal world
        // Mercator coordinates so GPU wave phases & noise never jump across origin cells or zoom.
        let q_lat = (focus.lat_deg * 20.0).round() / 20.0;
        let q_lon = wrap_longitude((focus.lon_deg * 20.0).round() / 20.0);
        let (origin_ecef, frame) =
            crate::geodesy::project_morphed_point_and_frame(q_lat, q_lon, 0.0, morph);
        let q_lat_rad = q_lat.clamp(-84.9, 84.9).to_radians();
        let q_lon_rad = q_lon.to_radians();
        let wx_origin_m = wgs84::A * q_lon_rad;
        let wy_origin_m = wgs84::A * (std::f64::consts::FRAC_PI_4 + q_lat_rad * 0.5).tan().ln();
        let cos_focus = morph.focus.lat_deg.to_radians().cos().abs().max(0.25);
        let cos_scale_25d = cos_focus + (1.0 - cos_focus) * morph.map_2d_morph.clamp(0.0, 1.0);
        let cos_lat = q_lat_rad.cos().abs().max(0.20);
        let east_scale = ((1.0 - flat_t) * cos_lat + flat_t * cos_scale_25d) as f32;

        let dist_to_focus = ctx.input.camera.eye_distance_m().max(alt_m);
        let shoaling_range_m = cfg.shoaling_range_m.clamp(40.0, 2_000.0);
        let (_c_lat, _c_lon, mut sdf_half_span_m) =
            quantized_coastal_sdf_region(focus, dist_to_focus);

        // Strictly O(1) main-thread read of the latest worker-published coastal SDF snapshot.
        // Rasterization & EDT never run on the UI thread.
        let mut coastal_sdf = None;
        let mut sdf_center_en_m = [0.0f32, 0.0f32];

        if cfg.coastal_shoaling && alt_m < 45_000.0 {
            if let Some(snap) = self.sdf_store.snapshot() {
                let dist_m = geo_distance_approx_m(snap.center_geo, (focus.lat_deg, focus.lon_deg));
                if dist_m <= (snap.half_span_m as f64) * 2.5 {
                    if snap.has_water {
                        let (c_lat, c_lon) = snap.center_geo;
                        let (c_world, _) = crate::geodesy::project_morphed_point_and_frame(
                            c_lat, c_lon, 0.0, morph,
                        );
                        let rel_c = c_world.sub(origin_ecef);
                        let mut rel_e = rel_c.dot(frame.east);
                        if crate::geodesy::is_canonical_2d_morph(morph.map_2d_morph) {
                            let world_circ = 2.0 * std::f64::consts::PI * wgs84::A;
                            rel_e -= (rel_e / world_circ).round() * world_circ;
                        }
                        sdf_center_en_m = [rel_e as f32, rel_c.dot(frame.north) as f32];
                        sdf_half_span_m = snap.half_span_m;
                        coastal_sdf = snap.tex.clone();
                    } else if dist_m <= (snap.half_span_m as f64) * 0.85
                        && sample_land_mask_at(focus.lat_deg, focus.lon_deg) >= 0.92
                    {
                        // Worker SDF + global landmass mask verified genuinely inland dry terrain.
                        return None;
                    }
                }
            }
        }

        if coastal_sdf.is_none() {
            // Fast O(1) 5-point inland rejection check when coastal SDF is off or warming up.
            // Check the lock-free embedded land mask first before touching any shared snapshot.
            let span_deg = ((dist_to_focus * 2.5) / wgs84::A)
                .to_degrees()
                .clamp(0.28, 8.0);
            let probe_pts = [
                (focus.lat_deg, focus.lon_deg),
                ((focus.lat_deg + span_deg).clamp(-84.9, 84.9), focus.lon_deg),
                ((focus.lat_deg - span_deg).clamp(-84.9, 84.9), focus.lon_deg),
                (
                    focus.lat_deg,
                    wrap_longitude(focus.lon_deg + span_deg / cos_lat),
                ),
                (
                    focus.lat_deg,
                    wrap_longitude(focus.lon_deg - span_deg / cos_lat),
                ),
            ];
            let mut any_sea = probe_pts
                .iter()
                .any(|&(la, lo)| sample_land_mask_at(la, lo) < 0.92);
            if !any_sea {
                if let Some(img_idx) = self.sdf_store.imagery_index() {
                    let elev_snap = ctx
                        .ground_snapshot
                        .and_then(|l| l.read().ok().map(|g| Arc::clone(&*g)));
                    let elev_ref = elev_snap.as_deref();
                    any_sea = probe_pts.iter().any(|&(la, lo)| {
                        let gx = tile_grid_x(lo);
                        let gy = tile_grid_y(img_idx.projection, la);
                        let elev = elev_ref
                            .map(|s| s.sample_elevation_at_grid_m(gx, gy))
                            .unwrap_or(0.0);
                        classify_non_land_water_indexed(la, lo, gx, gy, elev, Some(&img_idx)) > 0.08
                    });
                }
            }
            if !any_sea {
                return None;
            }
        }

        let (wa, wb) = self.current_train_weights();
        Some(RetainedOceanSurface {
            enabled: true,
            origin_ecef: [origin_ecef.x, origin_ecef.y, origin_ecef.z],
            basis_east: [
                frame.east.x as f32,
                frame.east.y as f32,
                frame.east.z as f32,
            ],
            basis_north: [
                frame.north.x as f32,
                frame.north.y as f32,
                frame.north.z as f32,
            ],
            basis_up: [frame.up.x as f32, frame.up.y as f32, frame.up.z as f32],
            train_a: RetainedOceanWaveTrain {
                dir_en: self.train_a.dir_en,
                wind_speed_mps: self.train_a.wind_speed_mps,
                phase_time_s: self.train_a.phase_time_s as f32,
                weight: wa,
            },
            train_b: RetainedOceanWaveTrain {
                dir_en: self.train_b.dir_en,
                wind_speed_mps: self.train_b.wind_speed_mps,
                phase_time_s: self.train_b.phase_time_s as f32,
                weight: wb,
            },
            wave_strength: cfg.wave_strength,
            wave_scale: cfg.wave_scale,
            glint_intensity: cfg.glint_intensity,
            opacity: cfg.opacity.clamp(0.05, 1.0),
            alt_fade,
            coastal_shoaling: cfg.coastal_shoaling && coastal_sdf.is_some(),
            shoaling_range_m,
            sdf_half_span_m,
            sdf_center_en_m,
            coastal_sdf,
            world_origin_merc_m: [wx_origin_m, wy_origin_m],
            origin_lat_rad: q_lat_rad as f32,
            east_scale,
        })
    }

    fn as_any(&self) -> Option<&dyn Any> {
        Some(self)
    }

    fn as_any_mut(&mut self) -> Option<&mut dyn Any> {
        Some(self)
    }
}
