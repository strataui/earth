use std::any::Any;

use strata_render::scene3d::{RetainedCameraUniforms, RetainedDynamicMesh};

use crate::satellites::build_3d_satellites_meshes;

use super::{
    smoothstep_f32, EarthDynamicOverlayContext, EarthPlugin, EarthPluginFrameContext,
    EarthPluginHooks, EarthTileBuildContext,
};

// ---------------------------------------------------------------------------
// Built-in World Plugins (zero visual or runtime degradation)
// ---------------------------------------------------------------------------

fn resolve_weather_optics(ctx: &EarthPluginFrameContext<'_>) -> (f32, f32, f32) {
    let mut darkness = 0.0f32;
    let mut cloud_cover = ctx.input.cloud_cover.clamp(0.0, 1.0);
    let mut haze = 0.0f32;

    if let Some(ws) = ctx.weather_snapshot {
        darkness = darkness.max(ws.storm_darkness.clamp(0.0, 1.0));
        cloud_cover = cloud_cover.max(ws.cloud_cover.clamp(0.0, 1.0));
        haze = haze.max(ws.normalized_haze());
    }

    let precip = &ctx.input.precipitation;
    if precip.enabled && precip.intensity > 0.01 {
        let ceiling_m = precip
            .atmosphere
            .cloud_ceiling
            .resolve_msl_m(ctx.ground_elevation_m);
        let fade_band = precip.atmosphere.cloud_fade_band_m.max(150.0);
        let below_ceil = if precip.respect_cloud_ceiling {
            1.0 - smoothstep_f32(
                (ceiling_m - fade_band) as f32,
                ceiling_m as f32,
                ctx.altitude_m as f32,
            )
        } else {
            1.0
        };
        if below_ceil > 0.002 {
            let p_t = (precip.intensity / 1.15).clamp(0.0, 1.0);
            darkness = darkness.max((0.26 + 0.56 * p_t) * below_ceil);
            cloud_cover = cloud_cover.max((0.48 + 0.46 * p_t) * below_ceil);
            haze = haze.max((0.20 + 0.48 * p_t) * below_ceil);
        }
    }

    (
        darkness.clamp(0.0, 1.0),
        cloud_cover.clamp(0.0, 1.0),
        haze.clamp(0.0, 1.0),
    )
}

/// Built-in plugin controlling physical solar/lunar ephemeris, terminator shadows,
/// deep-space starfield, telescope skybox, and opt-in realistic 2.5D atmosphere/shadows.
#[derive(Debug, Clone)]
pub struct CelestialPlugin {
    pub enabled: bool,
    pub sun_intensity: f32,
}

impl Default for CelestialPlugin {
    fn default() -> Self {
        Self {
            enabled: true,
            sun_intensity: 1.0,
        }
    }
}

impl CelestialPlugin {
    pub const ID: &'static str = "celestial";

    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            sun_intensity: 1.0,
        }
    }
}

impl EarthPlugin for CelestialPlugin {
    fn id(&self) -> &'static str {
        Self::ID
    }

    fn hooks(&self) -> EarthPluginHooks {
        EarthPluginHooks::CAMERA
    }

    fn is_enabled(&self) -> bool {
        self.enabled
    }

    fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    fn on_prepare_camera(
        &mut self,
        ctx: &EarthPluginFrameContext<'_>,
        camera: &mut RetainedCameraUniforms,
    ) {
        let sp = &ctx.input.space;
        let la = &ctx.input.local_atmosphere;
        let ll = ctx.low_level;
        let flat_t = ll.local_25d_blend.max(ll.map_2d_morph).clamp(0.0, 1.0);
        let morph_fade = 1.0 - smoothstep_f32(0.0, 0.85, ll.map_2d_morph);
        let vis_2d_ok = morph_fade > 0.005;
        let space_factor = 1.0 - smoothstep_f32(0.0, 0.85, flat_t);
        let (sun_dir, moon_dir, unix_utc_s) = ctx.input.resolved_celestial_state();
        camera.sun_dir = sun_dir;
        camera.moon_dir = if let Some(cm) = sp.custom_moon_dir {
            let len = (cm[0] * cm[0] + cm[1] * cm[1] + cm[2] * cm[2])
                .sqrt()
                .max(1e-6);
            [cm[0] / len, cm[1] / len, cm[2] / len]
        } else {
            moon_dir
        };
        camera.ecef_from_icrf = crate::astro::icrf_to_ecef_matrix(unix_utc_s);
        let si = self.sun_intensity.max(0.0);
        camera.sun_color = [si, 0.97 * si, 0.92 * si];
        camera.day_night_strength = if sp.day_night_lighting && vis_2d_ok {
            sp.shadow_contrast.clamp(0.0, 1.0) * space_factor * morph_fade
        } else {
            0.0
        };
        camera.sun_visible = ctx.input.layers.celestial && sp.sun_visible && vis_2d_ok;
        camera.sun_angular_radius_rad = sp.sun_angular_radius_rad.max(1e-4);
        camera.moon_visible = ctx.input.layers.celestial && sp.moon_visible && vis_2d_ok;
        camera.moon_angular_radius_rad = sp.moon_angular_radius_rad.max(1e-4);
        camera.stars_visible = sp.stars_visible && vis_2d_ok;
        camera.stars_intensity = sp.stars_intensity.max(0.0) * morph_fade;
        camera.skybox_intensity = sp.skybox_intensity.max(0.0) * morph_fade;

        // Optional realistic 2.5D atmosphere, night stars, directional terrain lighting & mountain shadows.
        camera.realistic_25d_sky = if la.realistic_sky { morph_fade } else { 0.0 };
        camera.night_stars_25d = if la.night_stars_sync && sp.stars_visible {
            morph_fade
        } else {
            0.0
        };
        camera.terrain_25d_lighting = if la.terrain_lighting { morph_fade } else { 0.0 };
        camera.terrain_25d_shadows = if la.terrain_shadows && la.terrain_lighting {
            la.shadow_strength.clamp(0.0, 1.0) * morph_fade
        } else {
            0.0
        };
        camera.shadow_map_size = la.shadow_map_size.clamp(512, 4096);

        if la.sync_with_weather && vis_2d_ok {
            let (dark, cov, haze) = resolve_weather_optics(ctx);
            camera.weather_darkness = dark * morph_fade;
            camera.weather_cloud_cover = cov * morph_fade;
            camera.weather_haze = haze * morph_fade;
        } else {
            camera.weather_darkness = 0.0;
            camera.weather_cloud_cover = 0.0;
            camera.weather_haze = 0.0;
        }
    }

    fn as_any(&self) -> Option<&dyn Any> {
        Some(self)
    }

    fn as_any_mut(&mut self) -> Option<&mut dyn Any> {
        Some(self)
    }
}

/// Built-in plugin controlling Black Marble night-side city lights & night tile streaming.
///
/// Leaves GPU fragment shading inside `strata_render` untouched so there is zero visual or FPS loss,
/// while letting hosts configure, disable, or unplug city lights and avoid night-tile fetches completely.
#[derive(Debug, Clone)]
pub struct CityLightsPlugin {
    pub enabled: bool,
    pub intensity_scale: f32,
}

impl Default for CityLightsPlugin {
    fn default() -> Self {
        Self {
            enabled: true,
            intensity_scale: 1.0,
        }
    }
}

impl CityLightsPlugin {
    pub const ID: &'static str = "city_lights";

    pub fn new(enabled: bool, intensity_scale: f32) -> Self {
        Self {
            enabled,
            intensity_scale: intensity_scale.max(0.0),
        }
    }

    fn effective_intensity(&self, ctx: &EarthPluginFrameContext<'_>) -> f32 {
        let sp = &ctx.input.space;
        let la = &ctx.input.local_atmosphere;
        let flat_t = ctx
            .low_level
            .local_25d_blend
            .max(ctx.low_level.map_2d_morph)
            .clamp(0.0, 1.0);
        let morph_fade = 1.0 - smoothstep_f32(0.0, 0.85, ctx.low_level.map_2d_morph);
        if !self.enabled || !sp.day_night_lighting || !sp.city_lights || morph_fade <= 0.005 {
            return 0.0;
        }
        let space_factor = 1.0 - smoothstep_f32(0.0, 0.85, flat_t);
        let allow_25d_night = if la.night_stars_sync && la.terrain_lighting {
            1.0
        } else {
            0.0
        };
        sp.city_lights_intensity.max(0.0)
            * self.intensity_scale.max(0.0)
            * space_factor.max(allow_25d_night)
            * morph_fade
    }
}

impl EarthPlugin for CityLightsPlugin {
    fn id(&self) -> &'static str {
        Self::ID
    }

    fn hooks(&self) -> EarthPluginHooks {
        EarthPluginHooks::CAMERA | EarthPluginHooks::TILE
    }

    fn is_enabled(&self) -> bool {
        self.enabled
    }

    fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    fn on_prepare_camera(
        &mut self,
        ctx: &EarthPluginFrameContext<'_>,
        camera: &mut RetainedCameraUniforms,
    ) {
        camera.city_lights_intensity = self.effective_intensity(ctx);
    }

    fn on_tile_begin(&mut self, ctx: &mut EarthTileBuildContext<'_>) {
        let ll = ctx.input.low_level_state();
        let la = &ctx.input.local_atmosphere;
        let allow_25d_night = la.night_stars_sync && la.terrain_lighting;
        let active = self.enabled
            && ctx.input.space.day_night_lighting
            && ctx.input.space.city_lights
            && ctx.input.layers.terrain
            && ll.map_2d_morph < 0.90
            && (ll.local_25d_blend < 0.70 || allow_25d_night);
        ctx.want_night_tiles = active;
    }

    fn as_any(&self) -> Option<&dyn Any> {
        Some(self)
    }

    fn as_any_mut(&mut self) -> Option<&mut dyn Any> {
        Some(self)
    }
}

/// Built-in plugin driving global and local 2.5D cloud-layer rotation, opacity, and
/// unified weather storm darkening/tinting uniforms.
///
/// Camera-local 2D precipitation (rain, sleet, mathematical 2D snowflakes, and custom textures)
/// is handled separately by [`crate::precipitation::PrecipitationPlugin`].
#[derive(Debug, Clone)]
pub struct WeatherPlugin {
    pub enabled: bool,
    pub clock_offset_s: f64,
}

impl Default for WeatherPlugin {
    fn default() -> Self {
        Self {
            enabled: true,
            clock_offset_s: 0.0,
        }
    }
}

impl WeatherPlugin {
    pub const ID: &'static str = "weather";

    fn is_animating(&self, ctx: &EarthPluginFrameContext<'_>) -> bool {
        if !self.enabled {
            return false;
        }
        let flat_t = ctx
            .low_level
            .local_25d_blend
            .max(ctx.low_level.map_2d_morph);
        let w = &ctx.input.weather;
        w.global_cloud_map
            && ctx.input.layers.clouds
            && flat_t < 0.85
            && w.global_cloud_spin_rad_s.abs() > 1e-9
    }
}

impl EarthPlugin for WeatherPlugin {
    fn id(&self) -> &'static str {
        Self::ID
    }

    fn hooks(&self) -> EarthPluginHooks {
        EarthPluginHooks::TICK | EarthPluginHooks::CAMERA
    }

    fn is_enabled(&self) -> bool {
        self.enabled
    }

    fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    fn wants_animation_tick(&self, ctx: &EarthPluginFrameContext<'_>) -> bool {
        self.is_animating(ctx)
    }

    fn on_tick(&mut self, dt_s: f64, ctx: &EarthPluginFrameContext<'_>) -> bool {
        if !self.is_animating(ctx) {
            return false;
        }
        self.clock_offset_s += dt_s.max(0.0);
        true
    }

    fn on_prepare_camera(
        &mut self,
        ctx: &EarthPluginFrameContext<'_>,
        camera: &mut RetainedCameraUniforms,
    ) {
        let morph_fade = 1.0 - smoothstep_f32(0.0, 0.85, ctx.low_level.map_2d_morph);
        let space_factor = (1.0 - ctx.low_level.local_25d_blend).clamp(0.0, 1.0);
        let cloud_alt_fade = smoothstep_f32(450_000.0, 2_000_000.0, ctx.altitude_m as f32);
        let w = &ctx.input.weather;
        let cloud_on =
            self.enabled && w.global_cloud_map && ctx.input.layers.clouds && morph_fade > 0.005;
        let base_cloud_op = if cloud_on {
            w.global_cloud_opacity.clamp(0.0, 1.0)
        } else {
            0.0
        };

        let (cloud_dark, cover_boost) = if !cloud_on {
            (0.0, 0.0)
        } else if let Some(ovr) = w.cloud_darkness_override {
            let d = ovr.clamp(0.0, 1.0);
            (d, (d * 0.85).clamp(0.0, 1.0))
        } else if w.sync_with_base_weather {
            let (opt_dark, opt_cov, _) = resolve_weather_optics(ctx);
            let boost = ((opt_cov - 0.25) / 0.75).clamp(0.0, 1.0);
            (opt_dark, boost)
        } else {
            (0.0, 0.0)
        };

        let eff_t = w.weather_time_s + self.clock_offset_s;
        let local_op = if cloud_on {
            (base_cloud_op + (0.94 - base_cloud_op).max(0.0) * cover_boost * 0.65).clamp(0.0, 1.0)
        } else {
            0.0
        };
        camera.cloud_layer_opacity = base_cloud_op * space_factor * cloud_alt_fade * morph_fade;
        camera.local_cloud_opacity = local_op * (1.0 - cloud_alt_fade) * morph_fade;
        camera.cloud_lon_offset_rad = (w.global_cloud_spin_rad_s * eff_t) as f32;
        camera.time_s = eff_t as f32;

        // Tint clouds smoothly from sunlit white [1.0, 1.0, 1.0] to moody storm slate [0.42, 0.46, 0.54].
        let eff_cloud_dark = cloud_dark * morph_fade;
        camera.cloud_tint_rgb = [
            1.0 - 0.58 * eff_cloud_dark,
            1.0 - 0.54 * eff_cloud_dark,
            1.0 - 0.46 * eff_cloud_dark,
        ];
        camera.cloud_25d_cover_boost = cover_boost * morph_fade;
        if w.cloud_darkness_override.is_some() && morph_fade > 0.005 {
            camera.weather_darkness = camera.weather_darkness.max(eff_cloud_dark);
        }
    }

    fn as_any(&self) -> Option<&dyn Any> {
        Some(self)
    }

    fn as_any_mut(&mut self) -> Option<&mut dyn Any> {
        Some(self)
    }
}

/// Built-in plugin rendering orbital spacecraft beacons & ground-track ribbons.
#[derive(Debug, Clone)]
pub struct SatellitesPlugin {
    pub enabled: bool,
}

impl Default for SatellitesPlugin {
    fn default() -> Self {
        Self { enabled: true }
    }
}

impl EarthPlugin for SatellitesPlugin {
    fn id(&self) -> &'static str {
        "satellites"
    }

    fn hooks(&self) -> EarthPluginHooks {
        EarthPluginHooks::TICK | EarthPluginHooks::DYNAMIC_OVERLAYS
    }

    fn is_enabled(&self) -> bool {
        self.enabled
    }

    fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    fn wants_animation_tick(&self, ctx: &EarthPluginFrameContext<'_>) -> bool {
        let flat_t = ctx
            .low_level
            .local_25d_blend
            .max(ctx.low_level.map_2d_morph);
        self.enabled && !ctx.is_dragging && ctx.input.space.satellites_visible && flat_t < 0.85
    }

    fn on_tick(&mut self, _dt_s: f64, ctx: &EarthPluginFrameContext<'_>) -> bool {
        self.wants_animation_tick(ctx)
    }

    fn on_dynamic_overlays(
        &mut self,
        ctx: &mut EarthDynamicOverlayContext<'_>,
        dynamic_meshes: &mut Vec<RetainedDynamicMesh>,
    ) {
        if !self.enabled || !ctx.input.space.satellites_visible || ctx.flat_t >= 0.85 {
            return;
        }
        let (sun_dir, _, unix_utc_s) = ctx.input.resolved_celestial_state();
        let sats = build_3d_satellites_meshes(
            unix_utc_s,
            sun_dir,
            ctx.input.camera.eye_distance_m(),
            ctx.flat_t,
            ctx.input.space.satellites_visible,
            ctx.input.space.satellite_orbits_visible,
            ctx.input.space.satellite_scale_m,
            ctx.satellite_elements,
            ctx.overlay_rev,
        );
        dynamic_meshes.extend(sats);
    }

    fn as_any(&self) -> Option<&dyn Any> {
        Some(self)
    }

    fn as_any_mut(&mut self) -> Option<&mut dyn Any> {
        Some(self)
    }
}
