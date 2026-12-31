use strata_layout::Rect;
use strata_style::types::Color;

use crate::geodesy::EarthCamera;

use super::quality::{EarthQualityPreset, EarthRenderQuality};

/// Which layers a frame draws.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LayerToggles {
    pub terrain: bool,
    pub buildings: bool,
    pub graticule: bool,
    pub labels: bool,
    pub clouds: bool,
    pub celestial: bool,
}

impl Default for LayerToggles {
    fn default() -> Self {
        Self {
            terrain: true,
            buildings: false,
            graticule: true,
            labels: true,
            clouds: true,
            celestial: true,
        }
    }
}

/// High-level view mode exposed to application callers.
///
/// Inside [`EarthViewMode::Mode3D`], `strata_earth` seamlessly blends from curved
/// WGS84 globe geometry down to a flat local 2.5D tangent plane when approaching
/// the ground; inspectable via the low-level attribute ([`EarthLowLevelState`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EarthViewMode {
    /// 3D WGS84 globe with automatic seamless 2.5D flattening near ground level.
    #[default]
    Mode3D,
    /// Flat 2D map plane (programmatically morphed smoothly from/to 3D).
    Mode2D,
}

/// Low-level internal surface state inside 3D/2D rendering.
///
/// Exposed for diagnostics or explicit low-level override via [`EarthInput::low_level_surface_override`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct EarthLowLevelState {
    pub active_surface_mode: SurfaceMode,
    /// Seamless 3D-to-2.5D ground-proximity flatness blend (`0.0` = curved 3D, `1.0` = local 2.5D plane).
    pub local_25d_blend: f32,
    /// Smooth 3D-to-2D map morph progress (`0.0` = 3D/2.5D, `1.0` = flattened 2D map).
    pub map_2d_morph: f32,
}

/// Selectable astronomical or custom solar lighting source.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SunDirectionMode {
    /// Dynamically computes solar ephemeris & sidereal rotation using OS wall-clock UTC and timezone offset.
    SystemClock,
    /// Computes astronomical solar position from [`EarthInput::sim_time_unix_s`].
    SimulationTime,
    /// Computes solar position from an explicit local timestamp and UTC offset (ready for time handlers).
    LocalTimeOffset {
        local_unix_s: f64,
        utc_offset_s: i32,
    },
    /// Places noon directly overhead a chosen geodetic `(lat_deg, lon_deg)`.
    SubsolarPoint { lat_deg: f64, lon_deg: f64 },
    /// Explicit normalized ECEF sunlight vector `[x, y, z]`.
    CustomEcef([f32; 3]),
}

/// Toggleable and customizable planetary lighting, space skybox, Sun/Moon, and land-masked city lights.
#[derive(Debug, Clone, PartialEq)]
pub struct SpaceEnvironmentConfig {
    /// Enables physical day/night terminator shadows (`true` by default; auto-fades to shadowless daylight in 2.5D).
    pub day_night_lighting: bool,
    /// Day/night shadow contrast `[0.0..=1.0]` (`1.0` default).
    pub shadow_contrast: f32,
    /// Enables deterministic night city lights masked strictly to landmass (`true` default).
    pub city_lights: bool,
    /// Brightness multiplier for deterministic city lights (`1.0` default).
    pub city_lights_intensity: f32,
    /// Solar position & lighting source mode (defaults to [`SunDirectionMode::SimulationTime`]).
    pub sun_direction: SunDirectionMode,
    /// Render physical limb-darkened Sun disc & solar corona (`true` default).
    pub sun_visible: bool,
    /// Apparent Sun angular radius in radians (default `0.018`).
    pub sun_angular_radius_rad: f32,
    /// Render NASA LRO textured Moon with accurate orbital lunar phase (`true` default).
    pub moon_visible: bool,
    /// Apparent Moon angular radius in radians (default `0.022`).
    pub moon_angular_radius_rad: f32,
    /// Optional custom ECEF direction for Moon; `None` computes astronomical lunar ephemeris.
    pub custom_moon_dir: Option<[f32; 3]>,
    /// Render pitch-black deep-space skybox with Yale BSC5 scientific stars & Milky Way (`true` default).
    pub stars_visible: bool,
    /// Starfield & Milky Way brightness multiplier (`1.0` default).
    pub stars_intensity: f32,
    /// Real telescope skybox survey preset (`CompositeOptical` default).
    pub skybox_survey: crate::skybox::SpaceSkyboxSurvey,
    /// Programmatic skybox cubemap resolution (`High` `2048^2` default; `Ultra` `4096^2` for 4K).
    pub skybox_quality: crate::skybox::SpaceSkyboxQuality,
    /// Brightness multiplier for real telescope skybox cubemap (`1.0` default).
    pub skybox_intensity: f32,
    /// Remote CDN / GitHub rolling-release (`assets` & `assets-legacy`) asset configuration.
    pub assets: crate::assets_cdn::AssetSourceConfig,
    /// Render live / propagated real orbital satellites (ISS, Hubble, NOAA, GPS, etc.) in 3D space (fades out in 2.5D).
    pub satellites_visible: bool,
    /// Render orbital ground-track arcs for flagship spacecraft in 3D space.
    pub satellite_orbits_visible: bool,
    /// Base radius scale in metres for 3D spacecraft beacons from orbital distance.
    pub satellite_scale_m: f32,
}

impl Default for SpaceEnvironmentConfig {
    fn default() -> Self {
        Self {
            day_night_lighting: true,
            shadow_contrast: 1.0,
            city_lights: true,
            city_lights_intensity: 1.0,
            sun_direction: SunDirectionMode::SimulationTime,
            sun_visible: true,
            sun_angular_radius_rad: 0.018,
            moon_visible: true,
            moon_angular_radius_rad: 0.022,
            custom_moon_dir: None,
            stars_visible: true,
            stars_intensity: 1.0,
            skybox_survey: crate::skybox::SpaceSkyboxSurvey::default(),
            skybox_quality: crate::skybox::SpaceSkyboxQuality::default(),
            skybox_intensity: 1.0,
            assets: crate::assets_cdn::AssetSourceConfig::default(),
            satellites_visible: true,
            satellite_orbits_visible: true,
            satellite_scale_m: 38_000.0,
        }
    }
}

impl SpaceEnvironmentConfig {
    /// Sets the telescope skybox survey and programmatic resolution tier.
    pub fn with_skybox(
        mut self,
        survey: crate::skybox::SpaceSkyboxSurvey,
        quality: crate::skybox::SpaceSkyboxQuality,
    ) -> Self {
        self.skybox_survey = survey;
        self.skybox_quality = quality;
        self
    }

    /// Overrides the remote CDN base URL for downloadable assets (e.g. `https://cdn.strata.larvance.com/earth`).
    pub fn with_asset_cdn(mut self, cdn_base: Option<impl Into<String>>) -> Self {
        self.assets = self.assets.with_cdn_base(cdn_base);
        self
    }

    /// Uses the host OS wall clock and local UTC offset to compute solar/lunar direction.
    pub fn with_system_clock(mut self) -> Self {
        self.sun_direction = SunDirectionMode::SystemClock;
        self
    }

    /// Pre-ready helper to wire local timestamp and UTC offset directly from a time handler.
    pub fn with_local_time(mut self, local_unix_s: f64, utc_offset_s: i32) -> Self {
        self.sun_direction = SunDirectionMode::LocalTimeOffset {
            local_unix_s,
            utc_offset_s,
        };
        self
    }

    /// Pre-ready helper to wire UTC timestamp and OS/explicit UTC offset directly from a time handler.
    pub fn with_utc_and_offset(mut self, unix_utc_s: f64, utc_offset_s: i32) -> Self {
        self.sun_direction = SunDirectionMode::LocalTimeOffset {
            local_unix_s: unix_utc_s + utc_offset_s as f64,
            utc_offset_s,
        };
        self
    }
}

/// Optional realistic 2.5D atmosphere, visible Sun, horizon-synced night stars, weather
/// darkening, and real-time GPU mountain/terrain directional shadows.
///
/// Defaults keep heavy passes opt-in (`false`) for lightweight embedded maps; call
/// [`Self::realistic()`] to enable the complete physical 2.5D atmosphere & shadow suite.
#[derive(Debug, Clone, PartialEq)]
pub struct LocalAtmosphereConfig {
    /// Physical Rayleigh + Henyey-Greenstein Mie 2.5D sky & visible Sun disc reacting to solar angle.
    pub realistic_sky: bool,
    /// Show Yale BSC5 constellations, Milky Way skybox, and Moon above the 2.5D horizon at night.
    pub night_stars_sync: bool,
    /// Enable directional solar/twilight hillshading on 2.5D terrain slopes & mountains.
    pub terrain_lighting: bool,
    /// Enable real-time GPU directional shadow mapping (texel-snapped PCF) so mountains and 3D geo
    /// objects cast shadows across terrain valleys.
    pub terrain_shadows: bool,
    /// Directional shadow darkness multiplier `[0.0..=1.0]` (`0.88` default).
    pub shadow_strength: f32,
    /// Shadow map resolution in pixels (`2048` default; clamped `512..=4096`).
    pub shadow_map_size: u32,
    /// Synchronize 2.5D sky darkening, solar attenuation, and precipitation mist haze with
    /// [`EarthInput::base_weather`] and active [`EarthInput::precipitation`] (`true` default).
    pub sync_with_weather: bool,
}

impl Default for LocalAtmosphereConfig {
    fn default() -> Self {
        Self {
            realistic_sky: false,
            night_stars_sync: false,
            terrain_lighting: false,
            terrain_shadows: false,
            shadow_strength: 0.88,
            shadow_map_size: 2048,
            sync_with_weather: true,
        }
    }
}

impl LocalAtmosphereConfig {
    /// Returns a preset enabling the full physical 2.5D sky, Sun, night stars, terrain lighting,
    /// real-time mountain shadows, and unified weather synchronization.
    pub fn realistic() -> Self {
        Self {
            realistic_sky: true,
            night_stars_sync: true,
            terrain_lighting: true,
            terrain_shadows: true,
            shadow_strength: 0.88,
            shadow_map_size: 2048,
            sync_with_weather: true,
        }
    }

    pub fn with_realistic_sky(mut self, enabled: bool) -> Self {
        self.realistic_sky = enabled;
        self
    }

    pub fn with_night_stars_sync(mut self, enabled: bool) -> Self {
        self.night_stars_sync = enabled;
        self
    }

    pub fn with_terrain_lighting(mut self, enabled: bool) -> Self {
        self.terrain_lighting = enabled;
        self
    }

    pub fn with_terrain_shadows(mut self, enabled: bool) -> Self {
        self.terrain_shadows = enabled;
        self
    }

    pub fn with_shadow_strength(mut self, strength: f32) -> Self {
        self.shadow_strength = strength.clamp(0.0, 1.0);
        self
    }

    pub fn with_shadow_map_size(mut self, size: u32) -> Self {
        self.shadow_map_size = size.clamp(512, 4096);
        self
    }

    pub fn with_sync_with_weather(mut self, sync: bool) -> Self {
        self.sync_with_weather = sync;
        self
    }
}

/// Optional GPU-native physical wavy ocean rendering on non-land water surfaces.
#[derive(Debug, Clone, PartialEq)]
pub struct OceanWavesConfig {
    /// Enables per-pixel 8-octave directional Gerstner waves, sky reflections, and sun/moon glitter (`false` default).
    pub enabled: bool,
    /// Wave height / slope amplitude multiplier (`1.0` default).
    pub wave_strength: f32,
    /// Spatial wave frequency multiplier (`1.0` default; higher = tighter waves).
    pub wave_scale: f32,
    /// Specular sun-glint & whitecap crest highlight intensity (`1.0` default).
    pub glint_intensity: f32,
    /// Animation speed multiplier (`1.0` default).
    pub speed: f32,
    /// Ocean shading blend opacity over underlying water imagery (`0.82` default).
    pub opacity: f32,
    /// Fallback wind speed in m/s when not synchronized with unified weather (`8.0` default).
    pub wind_speed_mps: f32,
    /// Fallback compass heading in degrees (`0°=N, 90°=E`) that waves travel toward (`60.0°` default).
    pub wind_angle_deg: f32,
    /// Synchronize wave direction & Beaufort sea state smoothly with [`EarthInput::base_weather`] (`true` default).
    pub sync_with_weather: bool,
    /// Opt-in coastal shoreline context: computes a cached O(N) Euclidean Distance-to-Shore SDF
    /// for Snell's-law wave refraction, periodic breaking surf lines, and rhythmic beach swash (`false` default).
    pub coastal_shoaling: bool,
    /// Distance from shoreline in metres over which waves refract, shoal, and break (`360.0 m` default).
    pub shoaling_range_m: f32,
    /// Smooth dual-train wind cross-fade duration in seconds (`4.0 s` default).
    pub wind_transition_s: f32,
}

impl Default for OceanWavesConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            wave_strength: 1.0,
            wave_scale: 1.0,
            glint_intensity: 1.0,
            speed: 1.0,
            opacity: 0.82,
            wind_speed_mps: 8.0,
            wind_angle_deg: 60.0,
            sync_with_weather: true,
            coastal_shoaling: false,
            shoaling_range_m: 360.0,
            wind_transition_s: 4.0,
        }
    }
}

impl OceanWavesConfig {
    /// Returns a preset with wavy ocean rendering enabled at nominal strength.
    pub fn enabled() -> Self {
        Self {
            enabled: true,
            ..Self::default()
        }
    }

    pub fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    pub fn with_strength(mut self, strength: f32) -> Self {
        self.wave_strength = strength.max(0.0);
        self
    }

    pub fn with_scale(mut self, scale: f32) -> Self {
        self.wave_scale = scale.max(0.1);
        self
    }

    pub fn with_speed(mut self, speed: f32) -> Self {
        self.speed = speed.max(0.0);
        self
    }

    pub fn with_glint(mut self, glint: f32) -> Self {
        self.glint_intensity = glint.max(0.0);
        self
    }

    pub fn with_opacity(mut self, opacity: f32) -> Self {
        self.opacity = opacity.clamp(0.0, 1.0);
        self
    }

    pub fn with_wind(mut self, speed_mps: f32, angle_deg: f32) -> Self {
        self.wind_speed_mps = speed_mps.clamp(0.0, 60.0);
        self.wind_angle_deg = angle_deg.rem_euclid(360.0);
        self
    }

    pub fn with_coastal_shoaling(mut self, enabled: bool) -> Self {
        self.coastal_shoaling = enabled;
        self
    }

    pub fn with_sync_with_weather(mut self, sync: bool) -> Self {
        self.sync_with_weather = sync;
        self
    }

    pub fn with_shoaling_range_m(mut self, range_m: f32) -> Self {
        self.shoaling_range_m = range_m.clamp(40.0, 2_000.0);
        self
    }

    pub fn with_wind_transition_s(mut self, transition_s: f32) -> Self {
        self.wind_transition_s = transition_s.clamp(0.4, 20.0);
        self
    }
}

/// Low-level surface geometry mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SurfaceMode {
    /// 3x3 planar terrain patches tangential to the camera focus point (default).
    #[default]
    FlatPatches,
    /// True spherical Earth globe geometry at WGS84 radius.
    SphericalGlobe,
    /// Continuous hierarchical WGS84 ellipsoid quadtree tile LOD pyramid with horizon culling and SSE subdivision.
    QuadtreeLod,
}

/// Everything a frame needs.
#[derive(Debug, Clone, PartialEq)]
pub struct EarthInput {
    pub camera: EarthCamera,
    /// Optional explicit ECEF camera-up vector for gimbal-free 3D arcball/trackball orientation.
    pub camera_up_ecef: Option<[f64; 3]>,
    pub viewport: Rect,
    /// High-level view mode (`Mode3D` or `Mode2D`).
    pub view_mode: EarthViewMode,
    /// Programmatic transition morph factor (`0.0` = 3D, `1.0` = 2D map).
    pub view_morph: f32,
    /// Enables seamless transition between curved 3D globe and flat 2.5D tangent plane near ground.
    pub seamless_25d: bool,
    /// Tile latitude projection (`WebMercator` default for standard Slippy/XYZ tiles).
    pub tile_projection: crate::geodesy::TileProjection,
    /// Simulation time in Unix seconds, used for sun, moon, and sidereal rotation.
    pub sim_time_unix_s: f64,
    /// Cloud coverage, 0..=1.
    pub cloud_cover: f32,
    /// Daylight factor, 0..=1; the caller may derive it from `sim_time_unix_s`.
    pub daylight: f32,
    pub layers: LayerToggles,
    pub graticule_step_deg: f64,
    /// Highest tile level the view may request.
    pub max_tile_level: u8,
    /// Grid resolution of one terrain tile patch.
    pub tile_grid: u32,
    /// Patch size multiplier relative to the camera's ground coverage. Larger
    /// values mean fewer, bigger patches.
    pub patch_scale: f64,
    /// Geometry mode for surface rendering.
    pub surface_mode: SurfaceMode,
    /// Low-level attribute allowing explicit internal surface regime override/inspection.
    pub low_level_surface_override: Option<SurfaceMode>,
    /// Target Screen-Space Error threshold in pixels for quadtree subdivision.
    pub sse_threshold: f64,
    /// Whether to generate adaptive terrain skirts around tile borders to eliminate LOD cracks.
    ///
    /// When `None` (the default), skirts are automatically generated for multi-resolution
    /// LOD modes such as [`SurfaceMode::QuadtreeLod`]. When `Some(true)` or `Some(false)`,
    /// skirt generation is explicitly forced on or off for all surface modes.
    pub terrain_skirts: Option<bool>,
    /// Tint applied to terrain patches that have no imagery loaded. Neutral
    /// mid-gray by default so hosts can theme it.
    pub fallback_tint: Color,
    /// Enable heightmap (DEM) fetching and terrain elevation displacement (`true` default).
    pub elevation_enabled: bool,
    /// Toggleable space skybox, Sun/Moon, day/night terminator, satellites, and city lights.
    pub space: SpaceEnvironmentConfig,
    /// Optional realistic 2.5D atmosphere, visible Sun, horizon-synced night stars, weather
    /// darkening, and directional terrain/mountain shadow mapping.
    pub local_atmosphere: LocalAtmosphereConfig,
    /// Optional unified Base Weather API configuration shared across precipitation, clouds,
    /// 2.5D sky/haze, and ocean waves.
    pub base_weather: crate::weather_api::BaseWeatherConfig,
    /// Toggleable global and local 2.5D cloud-shell map configuration.
    pub weather: crate::gltf::WeatherConfig,
    /// Physically accurate, GPU-instanced 2D camera-local precipitation configuration.
    pub precipitation: crate::precipitation::PrecipitationConfig,
    /// Optional GPU-native physical wavy ocean renders on non-land water surfaces.
    pub ocean_waves: OceanWavesConfig,
    /// Optional idle high-resolution refinement loading sharper tiles in the current view when
    /// the camera rests stationary (`enabled: false` by default).
    pub idle_high_res: IdleHighResConfig,
    /// Opt-in synchronous Frame-0 root-tile and procedural skybox bootstrap when constructing
    /// an [`EarthViewport`] (`false` by default so async worker behavior stays unchanged unless enabled).
    pub frame_zero_bootstrap: bool,
    /// Smooth GPU parent-to-child tile texture crossfade when higher-resolution imagery arrives
    /// (`true` by default; set to `false` for instantaneous tile swaps).
    pub tile_crossfade_enabled: bool,
    /// Duration in milliseconds of the GPU parent-to-child tile crossfade (`280` ms by default,
    /// clamped to `30..=2000` ms when active).
    pub tile_crossfade_ms: u32,
}

/// Opt-in configuration for progressive high-resolution tile refinement while the camera is idle.
///
/// Disabled by default (`enabled: false`) so tile bandwidth and GPU memory stay minimal unless
/// explicitly opted in. When enabled and the camera remains stationary on a view, visible tiles
/// near the center of the view frustum progressively refine to higher detail levels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IdleHighResConfig {
    /// Master opt-in toggle (`false` by default).
    pub enabled: bool,
    /// Stationary idle delay in seconds before refinement starts (default `0.45 s`).
    pub idle_delay_s: f64,
    /// Effective SSE threshold scale while fully idle (`< 1.0` loads finer zoom levels; default `0.42`).
    pub sse_scale: f64,
    /// Additional quadtree leaf tile budget granted while idle (default `192`).
    pub extra_leaf_budget: usize,
    /// Maximum extra zoom levels above normal moving LOD permitted while idle (default `2`).
    pub max_extra_levels: u8,
    /// Priority weight `[0.0..=1.0]` biasing idle refinement toward the center of the camera gaze (default `0.65`).
    pub view_center_bias: f64,
}

impl Default for IdleHighResConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            idle_delay_s: 0.45,
            sse_scale: 0.42,
            extra_leaf_budget: 192,
            max_extra_levels: 2,
            view_center_bias: 0.65,
        }
    }
}

impl IdleHighResConfig {
    /// Enables idle high-resolution refinement with balanced defaults.
    pub fn enabled() -> Self {
        Self {
            enabled: true,
            ..Self::default()
        }
    }

    pub fn with_idle_delay_s(mut self, delay_s: f64) -> Self {
        self.idle_delay_s = delay_s.clamp(0.05, 10.0);
        self
    }

    pub fn with_sse_scale(mut self, sse_scale: f64) -> Self {
        self.sse_scale = sse_scale.clamp(0.18, 1.0);
        self
    }

    pub fn with_extra_leaf_budget(mut self, extra_leaves: usize) -> Self {
        self.extra_leaf_budget = extra_leaves.min(512);
        self
    }

    pub fn with_max_extra_levels(mut self, extra_levels: u8) -> Self {
        self.max_extra_levels = extra_levels.min(4);
        self
    }

    pub fn with_view_center_bias(mut self, bias: f64) -> Self {
        self.view_center_bias = bias.clamp(0.0, 1.0);
        self
    }

    /// Converts this config and an active progressive idle factor (`0.0..=1.0`) into LOD traversal parameters.
    #[inline]
    pub fn to_lod_params(&self, idle_factor: f32) -> crate::geodesy::IdleLodParams {
        let t = (idle_factor as f64).clamp(0.0, 1.0);
        if !self.enabled || t <= 1e-4 {
            return crate::geodesy::IdleLodParams::inactive();
        }
        let target_scale = self.sse_scale.clamp(0.18, 1.0);
        let eff_scale = 1.0 + (target_scale - 1.0) * t;
        let extra_leaves = ((self.extra_leaf_budget.min(512) as f64) * t).round() as usize;
        let max_extra = ((self.max_extra_levels.min(4) as f64) * t)
            .ceil()
            .clamp(1.0, self.max_extra_levels.max(1).min(4) as f64) as u8;
        crate::geodesy::IdleLodParams {
            sse_scale: eff_scale,
            view_center_bias: self.view_center_bias.clamp(0.0, 1.0),
            extra_leaves,
            max_extra_levels: max_extra,
        }
    }
}

impl EarthInput {
    /// Returns the effective internal [`SurfaceMode`] respecting [`Self::low_level_surface_override`].
    #[inline]
    pub fn effective_surface_mode(&self) -> SurfaceMode {
        self.low_level_surface_override.unwrap_or(self.surface_mode)
    }

    /// Resolves `(sun_dir_ecef, moon_dir_ecef, unix_utc_s)` for the current configuration.
    pub fn resolved_celestial_state(&self) -> ([f32; 3], [f32; 3], f64) {
        let (sun_dir, unix_utc_s) = match self.space.sun_direction {
            SunDirectionMode::SystemClock => {
                let clock = crate::astro::system_clock_time();
                (
                    crate::astro::sun_direction_from_local_time(
                        clock.local_unix_s,
                        clock.utc_offset_s,
                    ),
                    clock.unix_utc_s,
                )
            }
            SunDirectionMode::SimulationTime => (
                crate::astro::sun_direction_from_unix_utc(self.sim_time_unix_s),
                self.sim_time_unix_s,
            ),
            SunDirectionMode::LocalTimeOffset {
                local_unix_s,
                utc_offset_s,
            } => (
                crate::astro::sun_direction_from_local_time(local_unix_s, utc_offset_s),
                local_unix_s - utc_offset_s as f64,
            ),
            SunDirectionMode::SubsolarPoint { lat_deg, lon_deg } => (
                crate::astro::sun_direction_from_subsolar_lat_lon(lat_deg, lon_deg),
                self.sim_time_unix_s,
            ),
            SunDirectionMode::CustomEcef(v) => {
                let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                let dir = if len > 1e-6 {
                    [v[0] / len, v[1] / len, v[2] / len]
                } else {
                    [1.0, 0.0, 0.0]
                };
                (dir, self.sim_time_unix_s)
            }
        };
        let moon_dir = match self.space.custom_moon_dir {
            Some(v) => {
                let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                if len > 1e-6 {
                    [v[0] / len, v[1] / len, v[2] / len]
                } else {
                    crate::astro::moon_direction_from_unix_utc(unix_utc_s)
                }
            }
            None => crate::astro::moon_direction_from_unix_utc(unix_utc_s),
        };
        (sun_dir, moon_dir, unix_utc_s)
    }

    /// Computes the current low-level internal surface state (3D vs seamless 2.5D vs 2D morph).
    pub fn low_level_state(&self) -> EarthLowLevelState {
        let mode = self.effective_surface_mode();
        let map_2d_morph = if self.view_morph > 0.0 {
            self.view_morph.clamp(0.0, 1.0)
        } else {
            match self.view_mode {
                EarthViewMode::Mode3D => 0.0,
                EarthViewMode::Mode2D => 1.0,
            }
        };
        let local_25d_blend = if !self.seamless_25d {
            if mode == SurfaceMode::FlatPatches {
                1.0
            } else {
                0.0
            }
        } else {
            crate::geodesy::compute_seamless_25d_blend(self.camera.altitude_m())
        };
        EarthLowLevelState {
            active_surface_mode: mode,
            local_25d_blend,
            map_2d_morph,
        }
    }
}

impl Default for EarthInput {
    fn default() -> Self {
        Self {
            camera: EarthCamera::default(),
            camera_up_ecef: None,
            viewport: Rect::new(0.0, 0.0, 1440.0, 900.0),
            view_mode: EarthViewMode::Mode3D,
            view_morph: 0.0,
            seamless_25d: true,
            tile_projection: crate::geodesy::TileProjection::WebMercator,
            sim_time_unix_s: 0.0,
            cloud_cover: 0.0,
            daylight: 1.0,
            layers: LayerToggles::default(),
            graticule_step_deg: 30.0,
            max_tile_level: 18,
            tile_grid: 5,
            patch_scale: 0.25,
            surface_mode: SurfaceMode::default(),
            low_level_surface_override: None,
            sse_threshold: 4.0,
            terrain_skirts: None,
            fallback_tint: Color::rgba(128, 128, 128, 255),
            elevation_enabled: true,
            space: SpaceEnvironmentConfig::default(),
            local_atmosphere: LocalAtmosphereConfig::default(),
            base_weather: crate::weather_api::BaseWeatherConfig::default(),
            weather: crate::gltf::WeatherConfig::default(),
            precipitation: crate::precipitation::PrecipitationConfig::default(),
            ocean_waves: OceanWavesConfig::default(),
            idle_high_res: IdleHighResConfig::default(),
            frame_zero_bootstrap: false,
            tile_crossfade_enabled: true,
            tile_crossfade_ms: 280,
        }
    }
}

impl EarthInput {
    /// Returns a full-globe spherical LOD preset (`SurfaceMode::QuadtreeLod`) suitable for
    /// interactive 3D/2.5D/2D `<EarthView>` components across planetary and local scales.
    pub fn globe() -> Self {
        Self {
            surface_mode: SurfaceMode::QuadtreeLod,
            tile_grid: 25,
            sse_threshold: 2.3,
            ..Self::default()
        }
    }

    /// Enables or disables optional synchronous Frame-0 root-tile and procedural skybox bootstrap
    /// on [`EarthViewport`] construction.
    pub fn with_frame_zero_bootstrap(mut self, enabled: bool) -> Self {
        self.frame_zero_bootstrap = enabled;
        self
    }

    /// Enables or disables smooth GPU parent-to-child tile texture crossfade (`true` by default).
    pub fn with_tile_crossfade(mut self, enabled: bool) -> Self {
        self.tile_crossfade_enabled = enabled;
        self
    }

    /// Sets the GPU parent-to-child tile texture crossfade duration in milliseconds (`280` ms by default).
    pub fn with_tile_crossfade_ms(mut self, duration_ms: u32) -> Self {
        self.tile_crossfade_ms = duration_ms;
        self
    }

    /// Extracts the unified [`EarthRenderQuality`] snapshot from this [`EarthInput`].
    #[inline]
    pub fn render_quality(&self) -> EarthRenderQuality {
        EarthRenderQuality::from_input(self)
    }

    /// Detects which canonical [`EarthQualityPreset`] matches this input (or [`EarthQualityPreset::Custom`]).
    #[inline]
    pub fn quality_preset(&self) -> EarthQualityPreset {
        self.render_quality().matching_preset()
    }

    /// Applies an [`EarthRenderQuality`] profile onto this [`EarthInput`].
    #[inline]
    pub fn set_render_quality(&mut self, quality: EarthRenderQuality) {
        quality.apply_to_input(self);
    }

    /// Applies a canonical [`EarthQualityPreset`] onto this [`EarthInput`].
    #[inline]
    pub fn set_quality_preset(&mut self, preset: EarthQualityPreset) {
        EarthRenderQuality::from_preset(preset).apply_to_input(self);
    }

    /// Builder-style helper applying an [`EarthRenderQuality`] profile.
    #[inline]
    pub fn with_render_quality(mut self, quality: EarthRenderQuality) -> Self {
        self.set_render_quality(quality);
        self
    }

    /// Builder-style helper applying a canonical [`EarthQualityPreset`].
    #[inline]
    pub fn with_quality_preset(mut self, preset: EarthQualityPreset) -> Self {
        self.set_quality_preset(preset);
        self
    }
}
