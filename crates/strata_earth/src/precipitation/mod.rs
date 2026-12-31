//! Physically accurate atmospheric thermodynamics, optional live altitude temperature soundings,
//! generalized 2D camera-local precipitation layers, and [`PrecipitationPlugin`] for `strata_earth`.
//!
//! # Architecture
//! - **Atmosphere & Thermodynamics**: Evaluates air temperature $T(z)$, barometric pressure $P(z)$,
//!   Stull wet-bulb temperature $T_w(z)$, $0^\circ\text{C}$ freezing level, and precipitating cloud
//!   ceiling across the vertical atmospheric column using either Mean Sea Level (`SeaLevel`, ISA
//!   standard default) or `TerrainSurface` anchoring, with `StandardIsa` (`6.5 K/km`) or exact
//!   Clausius-Clapeyron `MoistAdiabatic` lapse rates.
//! - **Pluggable Temperature Providers**: Supply [`StaticAtmosphereProvider`] (zero-network
//!   default), [`OpenMeteoTemperatureProvider`] (optional live pressure-level atmospheric sounding),
//!   or any custom [`TemperatureProvider`] / [`FnTemperatureProvider`].
//! - **Generalized 2D GPU Particle Layers & Custom Evaluator**: Every precipitation type (fast 2D
//!   rain streaks, simplistic mathematical 6-fold 2D snowflakes, sleet pellets, or arbitrary custom
//!   2D RGBA8 sprite textures) is expressed as a [`PrecipitationLayer`] evaluated per frame by a
//!   composable [`PrecipitationEvaluator`] function and rendered in one GPU-instanced draw call per
//!   layer with world-locked toroidal camera-local panning.

mod atmosphere;
mod layers;
mod plugin;
mod providers;

pub use atmosphere::{
    climatological_sea_level_temp_c, compute_precipitation_phase, isa_pressure_hpa,
    moist_adiabatic_lapse_rate_k_per_km, saturation_vapor_pressure_pa, wet_bulb_temp_c,
    AtmosphereConfig, CloudCeiling, LapseRateModel, PrecipitationPhase, TemperatureAnchor,
    CLOUD_SHELL_ALTITUDE_M, DEFAULT_CLOUD_CEILING_MSL_M, DEFAULT_CLOUD_FADE_BAND_M,
    ISA_LAPSE_RATE_K_PER_KM, ISA_SEA_LEVEL_PRESSURE_HPA, ISA_TROPOPAUSE_ALT_M,
};
pub use layers::{
    physical_precipitation_evaluator, ParticleBillboard, ParticleSprite, PrecipitationConfig,
    PrecipitationEvalContext, PrecipitationEvaluator, PrecipitationLayer, PrecipitationMode,
};
pub use plugin::PrecipitationPlugin;
pub use providers::{
    parse_open_meteo_sounding_json, AtmosphereQuery, AtmosphereSample, FnTemperatureProvider,
    OpenMeteoSounding, OpenMeteoTemperatureProvider, StaticAtmosphereProvider,
    TemperatureProvider,
};
