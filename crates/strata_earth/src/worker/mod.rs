//! Asynchronous tile streaming, frustum-culled LOD selection, and retained GPU mesh builder.

mod builder;
mod builder_cache;
mod builder_elev_pass;
mod builder_frame;
mod builder_render;
mod dynamic_meshes;
mod elevation;
mod elevation_neighbors;
mod tile_worker;
mod types;
mod viewport;
mod viewport_camera;
mod viewport_input;
mod viewport_scene;
mod viewport_state;

#[cfg(test)]
mod tests;

pub use builder::RetainedTerrainBuilder;
pub(crate) use elevation::{sample_tile_uv_at_grid, tile_grid_x, tile_grid_y, GroundElevSnapshot};
pub use tile_worker::{EarthTileWorker, EarthViewportStats};
pub use types::{EarthFetchDebugSnapshot, RetainedBuildStats, TerrainBuildDebugSummary};
pub use viewport::EarthViewport;
