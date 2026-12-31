use std::collections::{HashMap, HashSet};
use std::sync::{Arc, RwLock};

use strata_render::scene3d::{
    RetainedCameraUniforms, RetainedDynamicMesh, RetainedTileInstance, RetainedTileMesh,
    RetainedTileTexture, TileKeyId,
};

use crate::geodesy::{PatchBounds, TileKey};
use crate::satellites::SatelliteElement;
use crate::scene::{EarthInput, EarthLowLevelState};
use crate::weather_api::WeatherSnapshot;
use crate::worker::GroundElevSnapshot;

use super::{
    sample_land_mask_at, CachedPluginTexEntry, EarthTextureInjector, IndexedTileImagery,
    LoadedTileImagerySnapshot,
};

/// Lightweight per-frame metadata passed to camera/tick/environment plugin hooks.
pub struct EarthPluginFrameContext<'a> {
    pub input: &'a EarthInput,
    pub low_level: EarthLowLevelState,
    pub altitude_m: f64,
    /// Ground elevation (meters above WGS-84 sea level) beneath the camera/focus point.
    pub ground_elevation_m: f64,
    pub time_s: f64,
    pub overlay_rev: u64,
    pub is_dragging: bool,
    /// Single coherent weather snapshot evaluated from [`crate::weather_api::BaseWeatherConfig`], if enabled.
    pub weather_snapshot: Option<WeatherSnapshot>,
}

/// Mid-traversal per-tile decision & customization context inside [`RetainedTerrainBuilder::build_frame`].
pub struct EarthTileBuildContext<'a> {
    pub input: &'a EarthInput,
    pub key: TileKey,
    pub key_id: TileKeyId,
    pub bounds: PatchBounds,
    /// Plugins may enable or suppress night-light tile streaming/attachment per tile.
    pub want_night_tiles: bool,
    /// Plugins may enable or disable elevation displacement per tile.
    pub elevation_enabled: bool,
}

/// Mid-work world-assembly context after tile generation and before finalizing [`RetainedTerrainFrame`].
pub struct EarthWorldBuildContext<'a> {
    pub input: &'a EarthInput,
    pub camera: &'a RetainedCameraUniforms,
    pub low_level: EarthLowLevelState,
    pub visible_leaves: &'a [TileKey],
    pub meshes: &'a mut Vec<Arc<RetainedTileMesh>>,
    pub instances: &'a mut Vec<RetainedTileInstance>,
    pub textures: &'a mut Vec<Arc<RetainedTileTexture>>,
    pub dynamic_meshes: &'a mut Vec<RetainedDynamicMesh>,
    pub(crate) ground_snapshot: Option<&'a GroundElevSnapshot>,
    pub(crate) imagery_snapshot: Option<&'a LoadedTileImagerySnapshot>,
    pub(crate) indexed_imagery: Option<&'a IndexedTileImagery>,
    pub(crate) coastal_sdf_handled_off_thread: bool,
    pub(crate) tex_seen_ids: &'a mut HashSet<u64>,
    pub(crate) plugin_tex_cache: &'a mut HashMap<u64, CachedPluginTexEntry>,
    pub(crate) next_tex_id: &'a mut u64,
    pub(crate) frame_counter: u64,
}

impl<'a> EarthWorldBuildContext<'a> {
    #[inline]
    pub fn sample_ground_elevation_m(&self, lat_deg: f64, lon_deg: f64) -> f64 {
        self.ground_snapshot
            .map(|s| s.sample_elevation_m(lat_deg, lon_deg))
            .unwrap_or(0.0)
    }

    #[inline]
    pub fn sample_land_mask(&self, lat_deg: f64, lon_deg: f64) -> f32 {
        sample_land_mask_at(lat_deg, lon_deg)
    }

    #[inline]
    pub fn sample_imagery_rgba(&self, lat_deg: f64, lon_deg: f64) -> Option<[u8; 4]> {
        if let Some(idx) = self.indexed_imagery {
            return idx.sample_rgba(lat_deg, lon_deg);
        }
        self.imagery_snapshot
            .and_then(|s| s.sample_rgba(lat_deg, lon_deg))
    }

    pub fn inject_texture(
        &mut self,
        cache_key: u64,
        width: u32,
        height: u32,
        rgba8: Vec<u8>,
    ) -> (u64, u64) {
        let mut inj = EarthTextureInjector {
            textures_out: self.textures,
            seen_tex_ids: self.tex_seen_ids,
            cache: self.plugin_tex_cache,
            next_tex_id: self.next_tex_id,
            frame_counter: self.frame_counter,
        };
        inj.inject_texture(cache_key, width, height, rgba8)
    }
}

/// Fast O(1) dynamic overlay emission context (called every interactive frame & rebuild).
pub struct EarthDynamicOverlayContext<'a> {
    pub input: &'a EarthInput,
    pub low_level: EarthLowLevelState,
    pub flat_t: f32,
    pub time_s: f64,
    pub overlay_rev: u64,
    pub satellite_elements: &'a [SatelliteElement],
    pub weather_ids: &'a mut HashMap<u64, u64>,
    pub(crate) ground_snapshot: Option<&'a RwLock<Arc<GroundElevSnapshot>>>,
}

impl<'a> EarthDynamicOverlayContext<'a> {
    #[inline]
    pub fn sample_ground_elevation_m(&self, lat_deg: f64, lon_deg: f64) -> f64 {
        let snap = self
            .ground_snapshot
            .and_then(|lock| lock.read().ok().map(|s| Arc::clone(&*s)));
        snap.map(|s| s.sample_elevation_m(lat_deg, lon_deg))
            .unwrap_or(0.0)
    }

    #[inline]
    pub fn sample_land_mask(&self, lat_deg: f64, lon_deg: f64) -> f32 {
        sample_land_mask_at(lat_deg, lon_deg)
    }
}

/// Fast O(1) GPU-instanced 2D camera-local particle volume emission context.
pub struct EarthParticleContext<'a> {
    pub input: &'a EarthInput,
    pub low_level: EarthLowLevelState,
    pub time_s: f64,
    /// Single coherent weather snapshot evaluated from [`crate::weather_api::BaseWeatherConfig`], if enabled.
    pub weather_snapshot: Option<WeatherSnapshot>,
    pub(crate) ground_snapshot: Option<&'a RwLock<Arc<GroundElevSnapshot>>>,
}

impl<'a> EarthParticleContext<'a> {
    #[inline]
    pub fn sample_ground_elevation_m(&self, lat_deg: f64, lon_deg: f64) -> f64 {
        let snap = self
            .ground_snapshot
            .and_then(|lock| lock.read().ok().map(|s| Arc::clone(&*s)));
        snap.map(|s| s.sample_elevation_m(lat_deg, lon_deg))
            .unwrap_or(0.0)
    }

    #[inline]
    pub fn sample_land_mask(&self, lat_deg: f64, lon_deg: f64) -> f32 {
        sample_land_mask_at(lat_deg, lon_deg)
    }
}

/// Fast O(1) GPU-native ocean wave spectrum emission context (zero CPU ocean polygon meshing).
pub struct EarthOceanContext<'a> {
    pub input: &'a EarthInput,
    pub low_level: EarthLowLevelState,
    pub time_s: f64,
    pub overlay_rev: u64,
    /// Single coherent weather snapshot evaluated from [`crate::weather_api::BaseWeatherConfig`], if enabled.
    pub weather_snapshot: Option<WeatherSnapshot>,
    pub(crate) ground_snapshot: Option<&'a RwLock<Arc<GroundElevSnapshot>>>,
}

impl<'a> EarthOceanContext<'a> {
    #[inline]
    pub fn sample_ground_elevation_m(&self, lat_deg: f64, lon_deg: f64) -> f64 {
        let snap = self
            .ground_snapshot
            .and_then(|lock| lock.read().ok().map(|s| Arc::clone(&*s)));
        snap.map(|s| s.sample_elevation_m(lat_deg, lon_deg))
            .unwrap_or(0.0)
    }

    #[inline]
    pub fn sample_land_mask(&self, lat_deg: f64, lon_deg: f64) -> f32 {
        sample_land_mask_at(lat_deg, lon_deg)
    }
}

/// Context passed to [`EarthPlugin::on_world_sync`] for synchronizing plugin-managed
/// [`crate::world::EarthWorld`] objects on each frame tick.
pub struct EarthWorldSyncContext<'a> {
    pub input: &'a EarthInput,
    pub low_level: EarthLowLevelState,
    pub altitude_m: f64,
    pub dt_s: f64,
    pub sim_time_s: f64,
    pub is_dragging: bool,
    /// Geodetic position of the active camera eye (WGS84 lat/lon + ellipsoid height).
    pub camera_eye_geo: crate::geodesy::Geodetic,
    /// Active camera eye position in ECEF metres.
    pub camera_eye_ecef: [f64; 3],
    /// Unit camera forward vector in ECEF.
    pub camera_forward_ecef: [f64; 3],
    /// Unit camera right vector in ECEF.
    pub camera_right_ecef: [f64; 3],
    /// Unit camera up vector in ECEF.
    pub camera_up_ecef: [f64; 3],
    pub surface_field: Option<&'a crate::surface_field::SurfaceDistanceField>,
    pub world: &'a mut crate::world::EarthWorld,
}
