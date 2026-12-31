//! Modular world-pipeline plugins and mid-work injection hooks for `strata_earth`.
//!
//! Plugins intercept and extend every phase of Earth world construction without modifying
//! the underlying general-purpose `strata_render` engine:
//! - `on_tick`: advance animated simulation state in O(1) per frame.
//! - `on_prepare_camera`: adjust camera lighting/uniforms before draw.
//! - `on_prepare_environment`: inspect or replace global masks, cloud maps, stars, skyboxes.
//! - `on_tile_begin`: decide per-tile build options mid-traversal (e.g. night tiles, elevation).
//! - `on_tile_instance`: rewrite instances or inject custom tile/night textures in-flight.
//! - `on_world_build`: inject or mutate meshes, instances, textures, or dynamic geometry after traversal.
//! - `on_dynamic_overlays`: emit fast 60 FPS animated dynamic overlays without rebuilding terrain.

pub use crate::ocean::{classify_non_land_water, OceanWavesPlugin};

mod builtins;
mod context;
mod imagery;
mod registry;

pub use builtins::{CelestialPlugin, CityLightsPlugin, SatellitesPlugin, WeatherPlugin};
pub use context::{
    EarthDynamicOverlayContext, EarthOceanContext, EarthParticleContext,
    EarthPluginFrameContext, EarthTileBuildContext, EarthWorldBuildContext,
    EarthWorldSyncContext,
};
pub(crate) use imagery::{CachedPluginTexEntry, IndexedTileImagery};
pub use imagery::{sample_land_mask_at, EarthTextureInjector, LoadedTileImagerySnapshot};
pub use registry::{EarthPlugin, EarthPluginRegistry};

/// Bitmask declaring which pipeline stages an [`EarthPlugin`] participates in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct EarthPluginHooks(u32);

impl EarthPluginHooks {
    pub const EMPTY: Self = Self(0);
    pub const CAMERA: Self = Self(1 << 0);
    pub const ENVIRONMENT: Self = Self(1 << 1);
    pub const TILE: Self = Self(1 << 2);
    pub const WORLD_BUILD: Self = Self(1 << 3);
    pub const DYNAMIC_OVERLAYS: Self = Self(1 << 4);
    pub const TICK: Self = Self(1 << 5);
    pub const PARTICLES: Self = Self(1 << 6);
    pub const OCEAN: Self = Self(1 << 7);
    pub const WORLD_SYNC: Self = Self(1 << 8);
    pub const ALL: Self = Self((1 << 9) - 1);

    #[inline]
    pub const fn empty() -> Self {
        Self::EMPTY
    }

    #[inline]
    pub const fn from_bits_truncate(bits: u32) -> Self {
        Self(bits & Self::ALL.0)
    }

    #[inline]
    pub const fn bits(self) -> u32 {
        self.0
    }

    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    #[inline]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

impl std::ops::BitOr for EarthPluginHooks {
    type Output = Self;
    #[inline]
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl std::ops::BitOrAssign for EarthPluginHooks {
    #[inline]
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

#[inline]
fn smoothstep_f32(edge0: f32, edge1: f32, x: f32) -> f32 {
    if (edge1 - edge0).abs() < 1e-6 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn hash_rgba_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let step = (bytes.len() / 256).max(1);
    let mut i = 0;
    while i < bytes.len() {
        h ^= bytes[i] as u64;
        h = h.wrapping_mul(0x1000_0000_1b3);
        i += step;
    }
    h ^= bytes.len() as u64;
    h
}
