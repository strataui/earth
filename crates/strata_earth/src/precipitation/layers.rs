use std::sync::Arc;

use crate::scene::EarthViewMode;

use super::atmosphere::{smoothstep_f32, AtmosphereConfig, CloudCeiling};
use super::providers::AtmosphereSample;

// ---------------------------------------------------------------------------
// Generalized 2D Particle Layer Config & Custom Evaluator API
// ---------------------------------------------------------------------------

/// 2D visual model for a [`PrecipitationLayer`].
#[derive(Debug, Clone, PartialEq)]
pub enum ParticleSprite {
    /// Pure mathematical 2D motion-tapered raindrop streak (zero asset files).
    RainStreak,
    /// Pure mathematical simplistic 6-fold geometric 2D snowflake crystal (zero asset files).
    Snowflake,
    /// Pure mathematical translucent sleet / ice pellet (zero asset files).
    SleetPellet,
    /// Pure mathematical multi-streak distant virga rain-shaft / snow-squall curtain veil.
    Curtain,
    /// Arbitrary user-supplied 2D RGBA8 texture (cached on GPU by `(id, revision)`).
    Texture {
        id: u64,
        revision: u64,
        width: u32,
        height: u32,
        rgba8: Arc<Vec<u8>>,
    },
}

/// 2D billboard orientation mode for a [`PrecipitationLayer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ParticleBillboard {
    /// Aligns quad vertical axis with 3D apparent velocity vector (`wind - gravity`),
    /// stretching cleanly with drop speed and foreshortening naturally when looking downward.
    VelocityAligned,
    /// Camera-facing 2D sprite aligned with camera right/up vectors with per-particle 2D spin.
    CameraFacing,
}

/// Generalized configuration for one GPU-instanced camera-local 2D precipitation particle layer.
///
/// Works identically for fast 2D rain streaks, mathematical 2D snowflakes, sleet pellets,
/// distant regional rain/snow curtains, ash, petals, dust, or any custom 2D RGBA8 texture.
#[derive(Debug, Clone, PartialEq)]
pub struct PrecipitationLayer {
    /// Stable unique layer identifier (drives GPU hash seed and toroidal phase tracking).
    pub id: u64,
    /// 2D visual sprite (mathematical SDF or custom 2D RGBA8 texture).
    pub sprite: ParticleSprite,
    /// 2D billboard alignment mode.
    pub billboard: ParticleBillboard,
    /// Normalized intensity/amount scalar (`0.0..=2.0`); scales active particle count & opacity.
    pub intensity: f32,
    /// Maximum GPU-instanced particles in the camera-local wrap box at `intensity = 1.0`.
    pub max_particles: u32,
    /// Downward vertical fall speed in metres per second.
    pub fall_speed_mps: f32,
    /// Horizontal wind velocity `[east_mps, north_mps]` in metres per second.
    pub wind_mps: [f32; 2],
    /// Base 2D particle quad dimensions `[width_m, height_m]` in metres.
    pub particle_size_m: [f32; 2],
    /// Motion elongation multiplier along 3D velocity vector (for `VelocityAligned`).
    pub velocity_stretch: f32,
    /// Horizontal sinusoidal flutter `[amplitude_m, frequency_hz]`.
    pub flutter: [f32; 2],
    /// Per-particle 2D angular spin speed in rad/s (for `CameraFacing`).
    pub spin_rad_s: f32,
    /// Base camera-local toroidal wrap box dimensions `[extent_xy_m, extent_z_m]`.
    pub volume_size_m: [f32; 2],
    /// Fraction of `volume_size_m[0]` to shift the wrap box forward along the camera's ground-projected
    /// view direction (`0.0` = centered on eye, `0.28..0.44` = dense forward vista ahead of the lens).
    pub forward_bias_frac: f32,
    /// Screen-space pixel size clamps `[min_px, max_px]` preserving crispness across altitudes.
    pub screen_px_clamp: [f32; 2],
    /// Multiplicative RGBA tint (`alpha` scales layer opacity).
    pub color: [f32; 4],
    /// Deterministic hash seed offset.
    pub seed: u32,
}

impl PrecipitationLayer {
    /// Creates a fast, crisp, mathematical 2D rain streak layer (`VelocityAligned`).
    pub fn rain(intensity: f32) -> Self {
        Self {
            id: 0x5052_0001,
            sprite: ParticleSprite::RainStreak,
            billboard: ParticleBillboard::VelocityAligned,
            intensity: intensity.clamp(0.0, 2.5),
            max_particles: 7_500,
            fall_speed_mps: 28.0,
            wind_mps: [3.5, 1.0],
            particle_size_m: [0.052, 1.05],
            velocity_stretch: 0.038,
            flutter: [0.0, 0.0],
            spin_rad_s: 0.0,
            volume_size_m: [42.0, 32.0],
            forward_bias_frac: 0.24,
            screen_px_clamp: [1.8, 62.0],
            color: [0.84, 0.92, 1.0, 0.86],
            seed: 101,
        }
    }

    /// Creates a simplistic, pure mathematical 6-fold 2D snowflake crystal layer (`CameraFacing`).
    pub fn snow(intensity: f32) -> Self {
        Self {
            id: 0x5052_0002,
            sprite: ParticleSprite::Snowflake,
            billboard: ParticleBillboard::CameraFacing,
            intensity: intensity.clamp(0.0, 2.5),
            max_particles: 5_200,
            fall_speed_mps: 2.2,
            wind_mps: [2.2, 0.8],
            particle_size_m: [0.18, 0.18],
            velocity_stretch: 0.0,
            flutter: [0.70, 1.35],
            spin_rad_s: 1.45,
            volume_size_m: [40.0, 28.0],
            forward_bias_frac: 0.22,
            screen_px_clamp: [3.8, 16.0],
            color: [0.98, 0.99, 1.0, 0.95],
            seed: 211,
        }
    }

    /// Creates a compact translucent sleet / ice-pellet layer for the freezing-level melting zone.
    pub fn sleet(intensity: f32) -> Self {
        Self {
            id: 0x5052_0003,
            sprite: ParticleSprite::SleetPellet,
            billboard: ParticleBillboard::CameraFacing,
            intensity: intensity.clamp(0.0, 2.5),
            max_particles: 3_600,
            fall_speed_mps: 11.5,
            wind_mps: [3.0, 1.0],
            particle_size_m: [0.10, 0.14],
            velocity_stretch: 0.0,
            flutter: [0.18, 2.1],
            spin_rad_s: 0.6,
            volume_size_m: [40.0, 30.0],
            forward_bias_frac: 0.24,
            screen_px_clamp: [2.5, 11.0],
            color: [0.90, 0.96, 1.0, 0.88],
            seed: 307,
        }
    }

    /// Creates a sweeping regional far-field rain-shaft / virga curtain veil (`ParticleSprite::Curtain`).
    pub fn rain_curtain(intensity: f32) -> Self {
        Self {
            id: 0x5052_0201,
            sprite: ParticleSprite::Curtain,
            billboard: ParticleBillboard::VelocityAligned,
            intensity: intensity.clamp(0.0, 2.5),
            max_particles: 160,
            fall_speed_mps: 24.0,
            wind_mps: [3.5, 1.0],
            particle_size_m: [72.0, 230.0],
            velocity_stretch: 0.012,
            flutter: [0.0, 0.0],
            spin_rad_s: 0.0,
            volume_size_m: [900.0, 420.0],
            forward_bias_frac: 0.44,
            screen_px_clamp: [28.0, 240.0],
            color: [0.74, 0.82, 0.92, 0.13],
            seed: 503,
        }
    }

    /// Creates a billowing regional far-field snow-squall mist veil (`ParticleSprite::Curtain`).
    pub fn snow_curtain(intensity: f32) -> Self {
        Self {
            id: 0x5052_0202,
            sprite: ParticleSprite::Curtain,
            billboard: ParticleBillboard::CameraFacing,
            intensity: intensity.clamp(0.0, 2.5),
            max_particles: 150,
            fall_speed_mps: 2.8,
            wind_mps: [2.6, 0.8],
            particle_size_m: [92.0, 92.0],
            velocity_stretch: 0.0,
            flutter: [10.0, 0.24],
            spin_rad_s: 0.0,
            volume_size_m: [900.0, 420.0],
            forward_bias_frac: 0.44,
            screen_px_clamp: [32.0, 220.0],
            color: [0.92, 0.95, 0.99, 0.14],
            seed: 607,
        }
    }

    /// Creates a generalized custom 2D textured precipitation particle layer.
    pub fn custom_texture(
        id: u64,
        width: u32,
        height: u32,
        rgba8: Arc<Vec<u8>>,
        intensity: f32,
    ) -> Self {
        Self {
            id,
            sprite: ParticleSprite::Texture {
                id,
                revision: 1,
                width,
                height,
                rgba8,
            },
            billboard: ParticleBillboard::CameraFacing,
            intensity: intensity.clamp(0.0, 2.5),
            max_particles: 1_800,
            fall_speed_mps: 6.0,
            wind_mps: [2.0, 0.5],
            particle_size_m: [0.22, 0.22],
            velocity_stretch: 0.0,
            flutter: [0.35, 1.1],
            spin_rad_s: 0.8,
            volume_size_m: [42.0, 30.0],
            forward_bias_frac: 0.22,
            screen_px_clamp: [4.0, 24.0],
            color: [1.0, 1.0, 1.0, 0.90],
            seed: (id as u32).wrapping_mul(31).wrapping_add(17),
        }
    }

    pub fn with_speed(mut self, fall_speed_mps: f32) -> Self {
        self.fall_speed_mps = fall_speed_mps.max(0.0);
        self
    }

    pub fn with_intensity(mut self, intensity: f32) -> Self {
        self.intensity = intensity.clamp(0.0, 2.5);
        self
    }

    pub fn with_wind(mut self, east_mps: f32, north_mps: f32) -> Self {
        self.wind_mps = [east_mps, north_mps];
        self
    }

    pub fn with_forward_bias(mut self, frac: f32) -> Self {
        self.forward_bias_frac = frac.clamp(0.0, 0.65);
        self
    }

    pub fn with_color(mut self, rgba: [f32; 4]) -> Self {
        self.color = rgba;
        self
    }

    pub fn with_size(mut self, width_m: f32, height_m: f32) -> Self {
        self.particle_size_m = [width_m.max(0.005), height_m.max(0.005)];
        self
    }

    pub fn with_flutter(mut self, amplitude_m: f32, freq_hz: f32) -> Self {
        self.flutter = [amplitude_m.max(0.0), freq_hz.max(0.0)];
        self
    }

    pub fn with_max_particles(mut self, max_particles: u32) -> Self {
        self.max_particles = max_particles.min(16_384);
        self
    }

    pub fn with_billboard(mut self, billboard: ParticleBillboard) -> Self {
        self.billboard = billboard;
        self
    }
}

/// High-level operating mode for [`PrecipitationConfig`].
#[derive(Debug, Clone, PartialEq, Default)]
pub enum PrecipitationMode {
    /// Automatically determines Rain / Sleet / Snow blend from physical atmospheric temperature
    /// and wet-bulb lapse rate at the camera's exact altitude, stopping above the cloud ceiling.
    #[default]
    Physical,
    /// Forces fast 2D rain streaks (still respecting altitude adaptation & cloud ceiling).
    Rain,
    /// Forces simplistic mathematical 2D snowflakes (still respecting altitude adaptation & cloud ceiling).
    Snow,
    /// Emits explicit user-configured custom 2D particle layers (any sprites, textures, speeds).
    CustomLayers(Vec<PrecipitationLayer>),
}

/// Declarative precipitation configuration stored on [`crate::scene::EarthInput`].
#[derive(Debug, Clone, PartialEq)]
pub struct PrecipitationConfig {
    /// Master enable toggle (`false` by default; zero overhead when off unless driven by `base_weather`).
    pub enabled: bool,
    /// Precipitation selection mode (`Physical`, `Rain`, `Snow`, or `CustomLayers`).
    pub mode: PrecipitationMode,
    /// Overall precipitation intensity / amount multiplier (`0.0..=2.0`, default `0.85`).
    pub intensity: f32,
    /// Default raindrop fall speed in m/s (`28.0 m/s` default for crisp, fast rain streaks).
    pub rain_speed_mps: f32,
    /// Default snowflake fall speed in m/s (`2.2 m/s` default for gentle drifting flakes).
    pub snow_speed_mps: f32,
    /// Ambient horizontal wind vector `[east_mps, north_mps]` (kept synchronized with [`Self::wind_speed_mps`] / [`Self::wind_angle_deg`]).
    pub wind_mps: [f32; 2],
    /// Explicit wind speed in m/s (default `3.64 m/s`).
    pub wind_speed_mps: f32,
    /// Explicit wind compass direction in degrees (`0°=N, 90°=E, 180°=S, 270°=W`, blowing TO; default `74.0°`).
    pub wind_angle_deg: f32,
    /// Atmospheric column model (base temperature, MSL/Terrain anchor, lapse rate, humidity, cloud ceiling).
    pub atmosphere: AtmosphereConfig,
    /// When `true` (default), precipitation fades smoothly into and stops completely above the cloud ceiling.
    pub respect_cloud_ceiling: bool,
    /// When `true`, enables the built-in non-blocking [`OpenMeteoTemperatureProvider`] to fetch real
    /// vertical pressure-level temperatures and wind at the camera's geographic location & altitude.
    pub use_live_temperature: bool,
    /// Synchronize temperature column, wind speed/angle, and intensity with [`crate::scene::EarthInput::base_weather`] (`true` default).
    pub sync_with_base_weather: bool,
    /// Emit altitude-scaled mid-field particles and regional far-field rain-shaft / snow-squall curtains
    /// so precipitation visibly spans the full landscape when zoomed out (`true` default).
    pub far_field_curtains: bool,
}

impl Default for PrecipitationConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            mode: PrecipitationMode::Physical,
            intensity: 0.85,
            rain_speed_mps: 28.0,
            snow_speed_mps: 2.2,
            wind_mps: [3.5, 1.0],
            wind_speed_mps: 3.64,
            wind_angle_deg: 74.0,
            atmosphere: AtmosphereConfig::default(),
            respect_cloud_ceiling: true,
            use_live_temperature: false,
            sync_with_base_weather: true,
            far_field_curtains: true,
        }
    }
}

impl PrecipitationConfig {
    pub fn enabled(mut self) -> Self {
        self.enabled = true;
        self
    }

    pub fn with_mode(mut self, mode: PrecipitationMode) -> Self {
        self.mode = mode;
        self
    }

    pub fn with_intensity(mut self, intensity: f32) -> Self {
        self.intensity = intensity.clamp(0.0, 2.5);
        self
    }

    pub fn with_base_temp_c(mut self, temp_c: f64) -> Self {
        self.atmosphere.base_temp_c = temp_c;
        self
    }

    pub fn with_cloud_ceiling(mut self, ceiling: CloudCeiling) -> Self {
        self.atmosphere.cloud_ceiling = ceiling;
        self
    }

    pub fn with_live_temperature(mut self, live: bool) -> Self {
        self.use_live_temperature = live;
        self
    }

    /// Sets wind velocity by `(speed_mps, angle_deg)` (`0°=N, 90°=E`, direction blowing TO)
    /// and synchronizes [`Self::wind_mps`].
    pub fn with_wind_angle(mut self, speed_mps: f32, angle_deg: f32) -> Self {
        let w = crate::weather_api::WindVector::new(speed_mps, angle_deg);
        self.wind_speed_mps = w.speed_mps;
        self.wind_angle_deg = w.angle_deg;
        self.wind_mps = w.to_enu_mps();
        self
    }

    /// Sets wind velocity in local ENU metres per second and synchronizes speed & angle.
    pub fn with_wind_enu(mut self, east_mps: f32, north_mps: f32) -> Self {
        self.wind_mps = [east_mps, north_mps];
        let w = crate::weather_api::WindVector::from_enu_mps([east_mps, north_mps]);
        self.wind_speed_mps = w.speed_mps;
        self.wind_angle_deg = w.angle_deg;
        self
    }

    pub fn with_sync_with_base_weather(mut self, sync: bool) -> Self {
        self.sync_with_base_weather = sync;
        self
    }

    pub fn with_far_field_curtains(mut self, enabled: bool) -> Self {
        self.far_field_curtains = enabled;
        self
    }

    /// Resolves configured wind velocity in `[east_mps, north_mps]`, honoring both direct
    /// `(wind_speed_mps, wind_angle_deg)` edits and direct `wind_mps` overrides.
    pub fn resolved_wind_enu(&self) -> [f32; 2] {
        let enu_changed =
            (self.wind_mps[0] - 3.5).abs() > 1e-3 || (self.wind_mps[1] - 1.0).abs() > 1e-3;
        let polar_default =
            (self.wind_speed_mps - 3.64).abs() < 0.02 && (self.wind_angle_deg - 74.0).abs() < 0.15;
        if enu_changed && polar_default {
            self.wind_mps
        } else {
            crate::weather_api::WindVector::new(self.wind_speed_mps, self.wind_angle_deg)
                .to_enu_mps()
        }
    }
}

/// Complete physical & camera context supplied to a [`PrecipitationEvaluator`] every frame.
#[derive(Debug, Clone)]
pub struct PrecipitationEvalContext<'a> {
    pub config: &'a PrecipitationConfig,
    pub camera_lat_deg: f64,
    pub camera_lon_deg: f64,
    pub camera_altitude_msl_m: f64,
    pub ground_elevation_m: f64,
    pub camera_agl_m: f64,
    pub atmosphere: AtmosphereSample,
    /// Smooth cloud-ceiling envelope (`1.0` well below cloud deck, fading to `0.0` at cloud ceiling).
    pub cloud_envelope: f32,
    pub intensity: f32,
    pub time_s: f64,
    pub wind_mps: [f32; 2],
    pub view_mode: EarthViewMode,
    pub map_2d_morph: f32,
}

/// Functional evaluator transforming physical camera & atmosphere state into 0..N 2D particle layers.
pub type PrecipitationEvaluator =
    Arc<dyn Fn(&PrecipitationEvalContext<'_>) -> Vec<PrecipitationLayer> + Send + Sync>;

fn push_rain_shells(
    out: &mut Vec<PrecipitationLayer>,
    eff_intensity: f32,
    phase_weight: f32,
    env: f32,
    agl_m: f32,
    fall_speed: f32,
    wind: [f32; 2],
    far_field: bool,
) {
    if phase_weight <= 0.015 {
        return;
    }
    let alpha_phase = phase_weight.sqrt();
    // Shell 0: Near foreground crisp streaks (scaled gently with AGL, thinning smoothly at very high altitude).
    let near_w = 1.0 - smoothstep_f32(750.0, 2_400.0, agl_m) * 0.58;
    let near_xy = (42.0 + 0.08 * agl_m).clamp(42.0, 185.0);
    let near_z = (32.0 + 0.05 * agl_m).clamp(32.0, 125.0);
    let near_scale = (near_xy / 42.0).sqrt();
    let mut near = PrecipitationLayer::rain(eff_intensity * phase_weight * near_w)
        .with_speed(fall_speed)
        .with_wind(wind[0], wind[1])
        .with_forward_bias(0.24);
    near.volume_size_m = [near_xy, near_z];
    near.particle_size_m = [0.052 * near_scale, 1.08 * near_scale];
    near.max_particles = ((5_000.0 * (0.85 + 0.22 * near_scale)).min(7_000.0)) as u32;
    near.color[3] *= (0.45 + 0.55 * env).clamp(0.0, 1.0) * alpha_phase * near_w;
    out.push(near);

    if !far_field {
        return;
    }

    // Shell 1: Mid-field city/valley-scale streaks spanning 140m .. 1,650m ahead of the camera.
    let mid_in = smoothstep_f32(35.0, 260.0, agl_m);
    if mid_in > 0.02 {
        let mid_xy = (145.0 + 0.54 * agl_m).clamp(145.0, 1_650.0);
        let mid_z = (95.0 + 0.34 * agl_m).clamp(95.0, 920.0);
        let ms = (mid_xy / 145.0).powf(0.75);
        let mut mid = PrecipitationLayer::rain(eff_intensity * phase_weight * mid_in)
            .with_speed(fall_speed * 0.96)
            .with_wind(wind[0], wind[1])
            .with_forward_bias(0.36);
        mid.id = 0x5052_0101;
        mid.seed = 419;
        mid.volume_size_m = [mid_xy, mid_z];
        mid.particle_size_m = [0.18 * ms, 4.2 * ms];
        mid.velocity_stretch = 0.045;
        mid.max_particles = 2_400;
        mid.screen_px_clamp = [1.4, 24.0];
        mid.color = [0.78, 0.87, 0.97, 0.46 * env * alpha_phase * mid_in];
        out.push(mid);
    }

    // Shell 2: Far regional virga rain-shaft curtains spanning 520m .. 5,600m across valleys & peaks.
    let far_in = smoothstep_f32(140.0, 520.0, agl_m);
    if far_in > 0.02 {
        let far_xy = (520.0 + 1.55 * agl_m).clamp(520.0, 5_600.0);
        let far_z = (300.0 + 0.72 * agl_m).clamp(300.0, 2_400.0);
        let fs = (far_xy / 900.0).clamp(0.65, 3.6);
        let mut far = PrecipitationLayer::rain_curtain(eff_intensity * phase_weight * far_in)
            .with_speed(fall_speed * 0.85)
            .with_wind(wind[0], wind[1])
            .with_forward_bias(0.44);
        far.volume_size_m = [far_xy, far_z];
        far.particle_size_m = [72.0 * fs, 230.0 * fs];
        far.color[3] *= (0.40 + 0.60 * env).clamp(0.0, 1.0) * alpha_phase * far_in;
        out.push(far);
    }
}

fn push_snow_shells(
    out: &mut Vec<PrecipitationLayer>,
    eff_intensity: f32,
    phase_weight: f32,
    env: f32,
    agl_m: f32,
    fall_speed: f32,
    wind: [f32; 2],
    far_field: bool,
) {
    if phase_weight <= 0.015 {
        return;
    }
    let alpha_phase = phase_weight.sqrt();
    // Shell 0: Near foreground mathematical 6-fold snowflakes.
    let near_w = 1.0 - smoothstep_f32(700.0, 2_200.0, agl_m) * 0.55;
    let near_xy = (42.0 + 0.075 * agl_m).clamp(42.0, 180.0);
    let near_z = (28.0 + 0.048 * agl_m).clamp(28.0, 120.0);
    let near_scale = (near_xy / 42.0).powf(0.45);
    let mut near = PrecipitationLayer::snow(eff_intensity * phase_weight * near_w)
        .with_speed(fall_speed)
        .with_wind(wind[0] * 0.78, wind[1] * 0.78)
        .with_forward_bias(0.22);
    near.volume_size_m = [near_xy, near_z];
    near.particle_size_m = [0.18 * near_scale, 0.18 * near_scale];
    near.max_particles = ((4_200.0 * (0.88 + 0.18 * near_scale)).min(5_800.0)) as u32;
    near.color[3] *= (0.45 + 0.55 * env).clamp(0.0, 1.0) * alpha_phase * near_w;
    out.push(near);

    if !far_field {
        return;
    }

    // Shell 1: Mid-field valley snow flurries spanning 140m .. 1,550m (zero panning wrap aliasing!).
    let mid_in = smoothstep_f32(35.0, 240.0, agl_m);
    if mid_in > 0.02 {
        let mid_xy = (140.0 + 0.52 * agl_m).clamp(140.0, 1_550.0);
        let mid_z = (90.0 + 0.32 * agl_m).clamp(90.0, 880.0);
        let ms = (mid_xy / 140.0).powf(0.68);
        let mut mid = PrecipitationLayer::snow(eff_intensity * phase_weight * mid_in)
            .with_speed(fall_speed * 1.15)
            .with_wind(wind[0] * 0.82, wind[1] * 0.82)
            .with_forward_bias(0.35);
        mid.id = 0x5052_0102;
        mid.seed = 433;
        mid.volume_size_m = [mid_xy, mid_z];
        mid.particle_size_m = [0.58 * ms, 0.58 * ms];
        mid.flutter = [1.8 * ms, 0.95];
        mid.max_particles = 2_200;
        mid.screen_px_clamp = [2.2, 8.8];
        mid.color = [0.95, 0.97, 1.0, 0.56 * env * alpha_phase * mid_in];
        out.push(mid);
    }

    // Shell 2: Far regional snow-squall mist clouds spanning 520m .. 5,600m across valleys & ridges.
    let far_in = smoothstep_f32(140.0, 500.0, agl_m);
    if far_in > 0.02 {
        let far_xy = (520.0 + 1.55 * agl_m).clamp(520.0, 5_600.0);
        let far_z = (300.0 + 0.72 * agl_m).clamp(300.0, 2_400.0);
        let fs = (far_xy / 900.0).clamp(0.65, 3.6);
        let mut far = PrecipitationLayer::snow_curtain(eff_intensity * phase_weight * far_in)
            .with_speed((fall_speed * 1.4).max(2.6))
            .with_wind(wind[0] * 0.85, wind[1] * 0.85)
            .with_forward_bias(0.44);
        far.volume_size_m = [far_xy, far_z];
        far.particle_size_m = [95.0 * fs, 95.0 * fs];
        far.color[3] *= (0.42 + 0.58 * env).clamp(0.0, 1.0) * alpha_phase * far_in;
        out.push(far);
    }
}

/// Default physically accurate multi-shell precipitation evaluator.
///
/// - Stops cleanly above the precipitating cloud ceiling (`cloud_envelope <= 0.002`).
/// - Emits 3 altitude-proportional world-locked shells (Near crisp drops/flakes, Mid city/valley
///   streaks/flakes, and Far regional `Curtain` virga rain-shaft / snow-squall veils up to `5.6 km`)
///   so zoomed-out vistas show precipitation falling across the entire landscape rather than only
///   immediately around the lens.
/// - In [`PrecipitationMode::Physical`], smoothly transitions between fast 2D rain streaks,
///   sleet/mixed pellets, and simplistic mathematical 2D snowflakes across the wet-bulb melting layer.
pub fn physical_precipitation_evaluator(
    ctx: &PrecipitationEvalContext<'_>,
) -> Vec<PrecipitationLayer> {
    if ctx.intensity <= 0.002 {
        return Vec::new();
    }
    let env = if ctx.config.respect_cloud_ceiling {
        ctx.cloud_envelope
    } else {
        1.0
    };
    if env <= 0.002 {
        return Vec::new();
    }

    let agl = ctx.camera_agl_m.max(0.0) as f32;
    let eff_intensity = (ctx.intensity * env).clamp(0.0, 2.5);
    let wind = ctx.wind_mps;
    let far_field = ctx.config.far_field_curtains;

    let mut out = Vec::with_capacity(7);
    match &ctx.config.mode {
        PrecipitationMode::Physical => {
            let phase = ctx.atmosphere.phase;
            push_rain_shells(
                &mut out,
                eff_intensity,
                phase.rain,
                env,
                agl,
                ctx.config.rain_speed_mps,
                wind,
                far_field,
            );
            if phase.sleet > 0.04 {
                let near_xy = (40.0 + 0.075 * agl).clamp(40.0, 175.0);
                let near_z = (30.0 + 0.05 * agl).clamp(30.0, 120.0);
                let mut sleet = PrecipitationLayer::sleet(eff_intensity * phase.sleet)
                    .with_wind(wind[0] * 0.9, wind[1] * 0.9)
                    .with_forward_bias(0.24);
                sleet.volume_size_m = [near_xy, near_z];
                sleet.color[3] *= (0.45 + 0.55 * env).clamp(0.0, 1.0) * phase.sleet.sqrt();
                out.push(sleet);
            }
            push_snow_shells(
                &mut out,
                eff_intensity,
                phase.snow,
                env,
                agl,
                ctx.config.snow_speed_mps,
                wind,
                far_field,
            );
        }
        PrecipitationMode::Rain => {
            push_rain_shells(
                &mut out,
                eff_intensity,
                1.0,
                env,
                agl,
                ctx.config.rain_speed_mps,
                wind,
                far_field,
            );
        }
        PrecipitationMode::Snow => {
            push_snow_shells(
                &mut out,
                eff_intensity,
                1.0,
                env,
                agl,
                ctx.config.snow_speed_mps,
                wind,
                far_field,
            );
        }
        PrecipitationMode::CustomLayers(layers) => {
            for layer in layers {
                let mut l = layer.clone();
                l.intensity *= eff_intensity;
                l.color[3] *= env;
                if l.intensity > 0.002 && l.color[3] > 0.002 {
                    out.push(l);
                }
            }
        }
    }
    out
}
