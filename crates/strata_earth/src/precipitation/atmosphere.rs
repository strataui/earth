use super::providers::AtmosphereSample;


/// Standard ISA mean sea-level atmospheric pressure in hPa (mbar).
pub const ISA_SEA_LEVEL_PRESSURE_HPA: f64 = 1013.25;
/// Standard ISA tropospheric environmental lapse rate in K/km (`6.5 °C/km`).
pub const ISA_LAPSE_RATE_K_PER_KM: f64 = 6.5;
/// Standard ISA tropopause altitude in metres MSL (`11 km`).
pub const ISA_TROPOPAUSE_ALT_M: f64 = 11_000.0;
/// Altitude of the GPU global/local cloud shell (`6,391,500 m - 6,378,137 m = 13,363 m`).
pub const CLOUD_SHELL_ALTITUDE_M: f64 = 13_363.0;
/// Default precipitating cloud deck ceiling altitude in metres MSL (`5,500 m`).
pub const DEFAULT_CLOUD_CEILING_MSL_M: f64 = 5_500.0;
/// Default cloud-base smooth fade transition thickness in metres (`900 m`).
pub const DEFAULT_CLOUD_FADE_BAND_M: f64 = 900.0;

#[inline]
pub(super) fn smoothstep_f64(edge0: f64, edge1: f64, x: f64) -> f64 {
    if (edge1 - edge0).abs() < 1e-12 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
pub(super) fn smoothstep_f32(edge0: f32, edge1: f32, x: f32) -> f32 {
    smoothstep_f64(edge0 as f64, edge1 as f64, x as f64) as f32
}

// ---------------------------------------------------------------------------
// Atmospheric Physics & Thermodynamics
// ---------------------------------------------------------------------------

/// Altitude reference frame used to anchor base surface temperature.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TemperatureAnchor {
    /// Base temperature is specified at Mean Sea Level (`z = 0 m` MSL / WGS84 ellipsoid).
    ///
    /// Physically accurate across varied topography (ISO 2533 / ISA standard): moving from a
    /// sea-level valley onto a high mountain automatically cools through the freezing level.
    #[default]
    SeaLevel,
    /// Base temperature is specified at the local terrain surface beneath the camera
    /// (`z = ground_elevation_m`), lapsing with height Above Ground Level (`z - ground_elevation_m`).
    TerrainSurface,
}

/// Vertical tropospheric temperature lapse-rate model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LapseRateModel {
    /// International Standard Atmosphere (`6.5 K/km` up to `11 km` tropopause, isothermal above).
    StandardIsa,
    /// Exact Clausius-Clapeyron saturated (moist) adiabatic lapse rate $\Gamma_m(T, P)$ integrated
    /// vertically — physically authentic inside precipitating saturated air columns.
    MoistAdiabatic,
    /// Custom constant tropospheric lapse rate in `K/km` (positive = cooling with altitude).
    Custom(f64),
}

impl Default for LapseRateModel {
    fn default() -> Self {
        Self::StandardIsa
    }
}

/// Vertical ceiling above which precipitation fades out and stops completely.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CloudCeiling {
    /// Fixed precipitating cloud ceiling in metres above Mean Sea Level (default `5,500 m`).
    FixedMsl(f64),
    /// Precipitating cloud ceiling in metres Above Ground Level (`ground_elevation_m + offset`).
    AboveGround(f64),
    /// Synchronized with the GPU cloud shell altitude (`13,363 m` MSL).
    CloudShell,
}

impl Default for CloudCeiling {
    fn default() -> Self {
        Self::FixedMsl(DEFAULT_CLOUD_CEILING_MSL_M)
    }
}

impl CloudCeiling {
    /// Resolves the active precipitating cloud ceiling altitude in metres MSL.
    #[inline]
    pub fn resolve_msl_m(self, ground_elevation_m: f64) -> f64 {
        match self {
            Self::FixedMsl(alt) => alt.max(50.0),
            Self::AboveGround(agl) => ground_elevation_m.max(0.0) + agl.max(50.0),
            Self::CloudShell => CLOUD_SHELL_ALTITUDE_M,
        }
    }
}

/// Smooth hydrometeor phase distribution across the melting layer (`rain + sleet + snow == 1.0`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PrecipitationPhase {
    pub rain: f32,
    pub sleet: f32,
    pub snow: f32,
}

impl Default for PrecipitationPhase {
    fn default() -> Self {
        Self {
            rain: 1.0,
            sleet: 0.0,
            snow: 0.0,
        }
    }
}

impl PrecipitationPhase {
    /// Concise human-readable phase label for HUD/telemetry displays.
    pub fn label(self) -> &'static str {
        if self.snow >= 0.85 {
            "Snow"
        } else if self.rain >= 0.85 {
            "Rain"
        } else if self.sleet >= 0.25 {
            "Mixed / Sleet"
        } else if self.snow > self.rain {
            "Wet Snow"
        } else {
            "Rain / Mix"
        }
    }
}

/// Computes International Standard Atmosphere barometric pressure in hPa (mbar) at `altitude_msl_m`.
#[inline]
pub fn isa_pressure_hpa(altitude_msl_m: f64) -> f64 {
    let z = altitude_msl_m.clamp(-500.0, 47_000.0);
    if z <= ISA_TROPOPAUSE_ALT_M {
        ISA_SEA_LEVEL_PRESSURE_HPA * (1.0 - (0.0065 * z) / 288.15).max(1e-4).powf(5.255_88)
    } else {
        let p_trop = ISA_SEA_LEVEL_PRESSURE_HPA
            * (1.0 - (0.0065 * ISA_TROPOPAUSE_ALT_M) / 288.15).powf(5.255_88);
        p_trop * (-9.806_65 * (z - ISA_TROPOPAUSE_ALT_M) / (287.058 * 216.65)).exp()
    }
}

/// Computes saturation vapor pressure $e_s(T)$ in Pascals using the Alduchov–Eskridge / Magnus
/// formulation (over liquid water for $T \ge 0^\circ\text{C}$, over ice for $T < 0^\circ\text{C}$).
#[inline]
pub fn saturation_vapor_pressure_pa(temp_c: f64) -> f64 {
    let t = temp_c.clamp(-90.0, 60.0);
    if t >= 0.0 {
        610.94 * ((17.625 * t) / (t + 243.04)).exp()
    } else {
        611.21 * ((22.587 * t) / (t + 273.86)).exp()
    }
}

/// Computes the exact Clausius-Clapeyron saturated (moist) adiabatic lapse rate $\Gamma_m(T, P)$
/// in `K/km` (positive = cooling with height).
#[inline]
pub fn moist_adiabatic_lapse_rate_k_per_km(temp_c: f64, pressure_hpa: f64) -> f64 {
    const G: f64 = 9.806_65;
    const CP: f64 = 1004.685;
    const RD: f64 = 287.058;
    const EPS: f64 = 0.621_98;

    let t_k = (temp_c + 273.15).max(180.0);
    let p_pa = (pressure_hpa * 100.0).max(5_000.0);
    let es = saturation_vapor_pressure_pa(temp_c).min(0.45 * p_pa);
    let rs = EPS * es / (p_pa - es);
    let latent = if temp_c >= 0.0 { 2.501e6 } else { 2.834e6 };

    let num = 1.0 + (latent * rs) / (RD * t_k);
    let den = CP + (latent * latent * rs * EPS) / (RD * t_k * t_k);
    (G * (num / den) * 1_000.0).clamp(3.0, 9.8)
}

/// Computes wet-bulb temperature $T_w$ (°C) using Stull's (2011) closed-form empirical equation,
/// accurate to within $\pm 0.3^\circ\text{C}$ across relative humidity `5%..=100%`.
#[inline]
pub fn wet_bulb_temp_c(temp_c: f64, relative_humidity: f64) -> f64 {
    let rh = (relative_humidity.clamp(0.05, 1.0)) * 100.0;
    let t = temp_c.clamp(-80.0, 60.0);
    let tw = t * (0.151_977 * (rh + 8.313_659).sqrt()).atan() + (t + rh).atan()
        - (rh - 1.676_331).atan()
        + 0.003_918_38 * rh.powf(1.5) * (0.023_101 * rh).atan()
        - 4.686_035;
    // Wet-bulb temperature can never physically exceed dry-bulb air temperature.
    tw.min(t)
}

/// Smoothly partitions precipitation between rain, sleet/mixed, and snow across the physical
/// wet-bulb melting layer ($T_w \in [-1.5^\circ\text{C}, +2.5^\circ\text{C}]$).
#[inline]
pub fn compute_precipitation_phase(wet_bulb_c: f64) -> PrecipitationPhase {
    // Snow rises smoothly from 0 at +2.5°C to 1 at -1.5°C.
    let snow_raw = smoothstep_f64(2.5, -1.5, wet_bulb_c) as f32;
    let rain_raw = (1.0 - snow_raw).clamp(0.0, 1.0);
    // Sleet/mixed ice pellets peak cleanly at the center of the melting band (~+0.5°C Tw).
    let sleet = (4.0 * rain_raw * snow_raw * 0.42).clamp(0.0, 0.42);
    let rem = (1.0 - sleet).max(0.0);
    PrecipitationPhase {
        rain: rain_raw * rem,
        sleet,
        snow: snow_raw * rem,
    }
}

/// Climatological annual-mean sea-level surface temperature approximation by latitude (°C).
///
/// Ranges smoothly from ~`+27°C` at the equator to ~`+12°C` at mid-latitudes (`45°`) and
/// ~`-16°C` at the poles.
#[inline]
pub fn climatological_sea_level_temp_c(lat_deg: f64) -> f64 {
    let cos_lat = lat_deg.clamp(-90.0, 90.0).to_radians().cos();
    let cos2 = cos_lat * cos_lat;
    -16.0 + 43.0 * cos2.powf(0.85)
}

/// Parameters governing the vertical atmospheric temperature column & precipitating cloud ceiling.
#[derive(Debug, Clone, PartialEq)]
pub struct AtmosphereConfig {
    /// Base air temperature in °C at [`Self::anchor`] (`12.0°C` at Sea Level by default).
    pub base_temp_c: f64,
    /// Whether [`Self::base_temp_c`] is defined at Mean Sea Level (`SeaLevel`, physically accurate
    /// default) or local ground level (`TerrainSurface`).
    pub anchor: TemperatureAnchor,
    /// Vertical lapse-rate model (`StandardIsa`, `MoistAdiabatic`, or `Custom(K/km)`).
    pub lapse_rate: LapseRateModel,
    /// Relative humidity (`0.05..=1.0`, default `0.85` during precipitation) used for wet-bulb $T_w$.
    pub relative_humidity: f64,
    /// Cloud deck ceiling above which precipitation fades out and stops completely.
    pub cloud_ceiling: CloudCeiling,
    /// Vertical thickness in metres of the smooth fade-out band approaching [`Self::cloud_ceiling`].
    pub cloud_fade_band_m: f64,
    /// When `true`, offsets `base_temp_c` automatically using latitude climatology (warm tropics,
    /// freezing poles) instead of a globally uniform base temperature.
    pub latitude_climatology: bool,
}

impl Default for AtmosphereConfig {
    fn default() -> Self {
        Self {
            base_temp_c: 12.0,
            anchor: TemperatureAnchor::SeaLevel,
            lapse_rate: LapseRateModel::StandardIsa,
            relative_humidity: 0.85,
            cloud_ceiling: CloudCeiling::default(),
            cloud_fade_band_m: DEFAULT_CLOUD_FADE_BAND_M,
            latitude_climatology: false,
        }
    }
}

impl AtmosphereConfig {
    /// Evaluates the full physical atmospheric column at `(lat_deg, altitude_msl_m, ground_elev_m)`.
    pub fn evaluate(
        &self,
        lat_deg: f64,
        altitude_msl_m: f64,
        ground_elev_m: f64,
    ) -> AtmosphereSample {
        let base_t = if self.latitude_climatology {
            climatological_sea_level_temp_c(lat_deg)
        } else {
            self.base_temp_c
        };
        let ref_alt = match self.anchor {
            TemperatureAnchor::SeaLevel => 0.0,
            TemperatureAnchor::TerrainSurface => ground_elev_m.max(0.0),
        };
        let target_alt = altitude_msl_m;
        let pressure_hpa = isa_pressure_hpa(target_alt);
        let rh = self.relative_humidity.clamp(0.05, 1.0);

        let (temp_c, active_lapse, freezing_level_msl_m) = match self.lapse_rate {
            LapseRateModel::StandardIsa => {
                let z_eff = target_alt.min(ISA_TROPOPAUSE_ALT_M);
                let dz = z_eff - ref_alt.min(ISA_TROPOPAUSE_ALT_M);
                let lapse = ISA_LAPSE_RATE_K_PER_KM;
                let t = base_t - (lapse * 1e-3) * dz;
                let freeze_z = ref_alt + base_t / (lapse * 1e-3);
                (
                    t,
                    if target_alt > ISA_TROPOPAUSE_ALT_M {
                        0.0
                    } else {
                        lapse
                    },
                    freeze_z,
                )
            }
            LapseRateModel::Custom(custom_lapse) => {
                let lapse = custom_lapse.clamp(0.1, 15.0);
                let z_eff = target_alt.min(ISA_TROPOPAUSE_ALT_M);
                let dz = z_eff - ref_alt.min(ISA_TROPOPAUSE_ALT_M);
                let t = base_t - (lapse * 1e-3) * dz;
                let freeze_z = ref_alt + base_t / (lapse * 1e-3);
                (
                    t,
                    if target_alt > ISA_TROPOPAUSE_ALT_M {
                        0.0
                    } else {
                        lapse
                    },
                    freeze_z,
                )
            }
            LapseRateModel::MoistAdiabatic => {
                integrate_moist_adiabatic(base_t, ref_alt, target_alt)
            }
        };

        let wet_bulb = wet_bulb_temp_c(temp_c, rh);
        let phase = compute_precipitation_phase(wet_bulb);
        let cloud_ceiling_msl_m = self.cloud_ceiling.resolve_msl_m(ground_elev_m);

        AtmosphereSample {
            temperature_c: temp_c,
            wet_bulb_c: wet_bulb,
            pressure_hpa,
            relative_humidity: rh,
            lapse_rate_k_per_km: active_lapse,
            freezing_level_msl_m,
            cloud_ceiling_msl_m,
            phase,
            wind_mps: None,
            source_live: false,
        }
    }
}

/// Integrates the Clausius-Clapeyron moist adiabatic lapse rate with 50 m midpoint RK2 steps
/// from `ref_alt` to `target_alt`, simultaneously solving for the exact `0°C` freezing level.
fn integrate_moist_adiabatic(base_temp_c: f64, ref_alt: f64, target_alt: f64) -> (f64, f64, f64) {
    let clamped_target = target_alt.min(ISA_TROPOPAUSE_ALT_M);
    let clamped_ref = ref_alt.min(ISA_TROPOPAUSE_ALT_M);
    let integrate_to = |z_end: f64| -> (f64, f64) {
        let total_dz = z_end - clamped_ref;
        if total_dz.abs() < 1e-6 {
            let l0 =
                moist_adiabatic_lapse_rate_k_per_km(base_temp_c, isa_pressure_hpa(clamped_ref));
            return (base_temp_c, l0);
        }
        let steps = ((total_dz.abs() / 50.0).ceil() as usize).clamp(1, 300);
        let step_dz = total_dz / (steps as f64);
        let mut z = clamped_ref;
        let mut t = base_temp_c;
        for _ in 0..steps {
            let g1 = moist_adiabatic_lapse_rate_k_per_km(t, isa_pressure_hpa(z)) * 1e-3;
            let t_mid = t - 0.5 * step_dz * g1;
            let z_mid = z + 0.5 * step_dz;
            let g2 = moist_adiabatic_lapse_rate_k_per_km(t_mid, isa_pressure_hpa(z_mid)) * 1e-3;
            t -= step_dz * g2;
            z += step_dz;
        }
        let end_lapse = moist_adiabatic_lapse_rate_k_per_km(t, isa_pressure_hpa(z));
        (t, end_lapse)
    };

    let (t_out, end_lapse) = integrate_to(clamped_target);
    let active_lapse = if target_alt > ISA_TROPOPAUSE_ALT_M {
        0.0
    } else {
        end_lapse
    };

    // Solve freezing level (0°C isotherm) by walking from ref_alt in 100 m steps.
    let freeze_z = if base_temp_c <= 0.0 {
        let l0 = moist_adiabatic_lapse_rate_k_per_km(base_temp_c, isa_pressure_hpa(clamped_ref));
        clamped_ref + base_temp_c / (l0 * 1e-3)
    } else {
        let mut z = clamped_ref;
        let mut t = base_temp_c;
        let mut found = ISA_TROPOPAUSE_ALT_M;
        while z < ISA_TROPOPAUSE_ALT_M {
            let step = 100.0;
            let g = moist_adiabatic_lapse_rate_k_per_km(t, isa_pressure_hpa(z + 50.0)) * 1e-3;
            let t_next = t - step * g;
            if t_next <= 0.0 {
                let frac = (t / (t - t_next).max(1e-9)).clamp(0.0, 1.0);
                found = z + step * frac;
                break;
            }
            t = t_next;
            z += step;
        }
        found
    };

    (t_out, active_lapse, freeze_z)
}
