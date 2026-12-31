//! GPU-native physical ocean wave spectrum plugin with smooth dual-state wind transitions
//! and opt-in O(N) Euclidean Distance Transform coastal shoreline shoaling & periodic surf.

mod classify;
mod plugin;
mod sdf_state;
mod sdf_worker;
#[cfg(test)]
mod tests;

pub use classify::{
    classify_non_land_water, compute_coastal_sdf_grid, COASTAL_SDF_SPAN_TIERS_M,
    MAX_CLIFF_SPLASH_EMITTERS,
};
pub(crate) use classify::classify_non_land_water_indexed;
#[cfg(test)]
use classify::{COASTAL_SDF_DRAFT_RES, COASTAL_SDF_RES};

pub use plugin::OceanWavesPlugin;

pub use sdf_state::{select_coastal_sdf_span_tier, CliffSplashEmitter, CoastalReliefSnapshot};
pub(crate) use sdf_state::{
    CoastalSdfSnapshot, CoastalSdfStore, CoastalSdfWorkerHandle, CoastalSdfWorkerState,
};

pub(crate) use sdf_worker::update_coastal_sdf_off_thread;
