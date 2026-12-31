//! Frame assembly: turn an [`EarthInput`] into a renderer-ready scene.

mod build;
mod buildings;
mod config;
mod earth_scene;
mod graticule;
mod patch;
mod quality;
mod queries;

pub use crate::geodesy::{tile_bounds, PatchBounds};

pub use buildings::{
    parse_overpass_buildings, BuildingFootprint, BuildingSource, MemoryBuildingSource,
    NetworkBuildingSource,
};
pub use config::{
    EarthInput, EarthLowLevelState, EarthViewMode, IdleHighResConfig, LayerToggles,
    LocalAtmosphereConfig, OceanWavesConfig, SpaceEnvironmentConfig, SunDirectionMode, SurfaceMode,
};
pub use earth_scene::{EarthScene, FrameStats};
pub use graticule::push_graticule;
pub use patch::{
    building_triangle_count, celestial_bodies, compute_adaptive_skirt_depth, horizontal_fov_deg,
    requested_tile, sky_gradient, surrounding_patches, surrounding_tiles,
    terrain_skirt_triangle_count, terrain_triangle_count, terrain_triangle_count_with_skirts,
    tile_patch_span_deg, uv_in_tile, vertical_fov_deg, PatchFrame,
};
pub use quality::{EarthQualityPreset, EarthRenderQuality};
