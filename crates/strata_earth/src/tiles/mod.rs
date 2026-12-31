//! Tile imagery and elevation sourcing.
//!
//! The reference app couples tile loading to two app-specific things: an
//! `egui` texture upload and a `curl` subprocess. Neither belongs in the
//! engine. Here the two halves are separated:
//!
//! - [`TileSource`] is the decision layer: given a [`TileKey`], return the
//!   decoded pixels and where they came from. Implementations decide cache
//!   layout, transport, and format.
//! - [`TileRegistry`] is the upload layer: it owns the [`TextureStore`] and maps
//!   source identities to stable texture handles.
//!
//! Because the transport sits behind a trait, the plugin has no shell
//! dependency and tests can use an in-memory source.

mod cache;
mod codec;
mod data;
mod fetch_queue;
mod network;
mod network_fetch;
mod provider;
mod source;
mod transport;

pub use cache::{CachedTileData, LruTileCache, LruTileCacheSource, TileDataKey, DEFAULT_MAX_CACHE_BYTES};
pub use codec::{
    decode_png_to_rgba, decode_terrain_rgb, decode_terrarium, format_slippy_url, format_tile_url,
    is_unavailable_placeholder_tile, tile_key_to_quadkey,
};
pub use data::{
    stitch_elevation_with_neighbors, synthesize_elevation_from_neighbors, NeighborElevationEdges,
    TileElevation, TileImage,
};
pub use fetch_queue::{
    fetch_kind_weight, CompletedTileFetch, InFlightTileFetch, QueuedTileFetch,
    TileFetchDebugSnapshot, TileFetchKind, TileFetchMonitor, TileFetchOutcome, TileWorkerLane,
    ELEVATION_LANE_WORKERS, FETCH_WEIGHT_COARSE_ELEVATION, FETCH_WEIGHT_COARSE_IMAGERY,
    FETCH_WEIGHT_FINE_ELEVATION, FETCH_WEIGHT_FINE_IMAGERY, FETCH_WEIGHT_NIGHT_LIGHTS,
    FETCH_WORKER_COUNT, IMAGERY_LANE_WORKERS,
};
pub use network::{NetworkTileSource, DEFAULT_NASA_BLACK_MARBLE_URL};
pub use provider::{ElevationEncoding, TileElevationPreset, TileProviderConfig, TileProviderPreset};
pub use source::{
    tile_sampler, DirectoryTileSource, MemoryTileSource, TextureSlot, TileError, TileRegistry,
    TileSource,
};
pub use transport::{HttpTransport, MockHttpTransport, NetworkTileStats, StandardHttpTransport};
