use crate::geodesy::{stabilized_surface_morph, Geodetic, PatchBounds, SurfaceMorphParams, TileKey, TileProjection};
use crate::scene::EarthInput;
use crate::tiles::TileElevation;
use crate::weather_api::{OpenMeteoWeatherProvider, StaticWeatherProvider, WeatherProvider, WeatherQuery, WeatherSnapshot};
use std::sync::Arc;
use strata_render::scene3d::{RetainedTileMesh, RetainedTileTexture, TileKeyId};

pub(super) fn evaluate_base_weather_snapshot(
    input: &EarthInput,
    ground_elev_m: f64,
    custom_provider: Option<&Arc<dyn WeatherProvider>>,
    live_provider: Option<&OpenMeteoWeatherProvider>,
) -> Option<WeatherSnapshot> {
    if !input.base_weather.enabled {
        return None;
    }
    let (_, _, unix_utc_s) = input.resolved_celestial_state();
    let query = WeatherQuery {
        lat_deg: input.camera.focus.lat_deg,
        lon_deg: input.camera.focus.lon_deg,
        altitude_msl_m: input.camera.altitude_m().max(0.0),
        ground_elevation_m: ground_elev_m.max(0.0),
        unix_utc_s,
    };
    let snap = if let Some(provider) = custom_provider {
        provider.sample(query, &input.base_weather)
    } else if input.base_weather.use_live_api {
        if let Some(live) = live_provider {
            live.sample(query, &input.base_weather)
        } else {
            StaticWeatherProvider.sample(query, &input.base_weather)
        }
    } else {
        StaticWeatherProvider.sample(query, &input.base_weather)
    };
    Some(snap)
}

#[inline]
pub(super) fn hash_bytes_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    // Sample stride keeps hashing O(1) (~256 samples max) on large tiles while catching edits.
    let step = (bytes.len() / 256).max(1);
    let mut i = 0;
    while i < bytes.len() {
        h ^= bytes[i] as u64;
        h = h.wrapping_mul(0x100000001b3);
        i += step;
    }
    h ^= bytes.len() as u64;
    h
}

#[inline]
pub(super) fn hash_elevation_64(elev: Option<&TileElevation>) -> u64 {
    let Some(e) = elev else {
        return 0;
    };
    let mut h: u64 = 0xcbf29ce484222325 ^ ((e.width as u64) << 32) ^ (e.height as u64);
    let step = (e.heights_m.len() / 64).max(1);
    let mut i = 0;
    while i < e.heights_m.len() {
        h ^= e.heights_m[i].to_bits() as u64;
        h = h.wrapping_mul(0x100000001b3);
        i += step;
    }
    h
}

#[inline]
pub(super) fn flat_patch_key_id(bounds: PatchBounds, level: u8) -> TileKeyId {
    let bits = [
        bounds.lat0.to_bits(),
        bounds.lat1.to_bits(),
        bounds.lon0.to_bits(),
        bounds.lon1.to_bits(),
    ];
    let mut h: u64 = 0xcbf29ce484222325;
    for b in bits {
        h ^= b;
        h = h.wrapping_mul(0x100000001b3);
    }
    TileKeyId::new(level, (h >> 32) as u32, h as u32, 1)
}

#[inline]
pub(super) fn elevation_range(elev: Option<&TileElevation>) -> f64 {
    let Some(grid) = elev else {
        return 0.0;
    };
    let mut min_h = f32::MAX;
    let mut max_h = f32::MIN;
    for &raw_h in &grid.heights_m {
        let h = if raw_h.is_finite() && raw_h > 0.0 {
            raw_h
        } else {
            0.0
        };
        if h < min_h {
            min_h = h;
        }
        if h > max_h {
            max_h = h;
        }
    }
    if max_h >= min_h {
        (max_h - min_h) as f64
    } else {
        0.0
    }
}

/// Statistics from a single retained terrain build pass.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RetainedBuildStats {
    pub visible_tiles: usize,
    pub mesh_cache_hits: usize,
    pub mesh_cache_misses: usize,
    pub texture_cache_hits: usize,
    pub texture_cache_misses: usize,
    pub ancestor_fallbacks: usize,
}

/// Per-frame terrain tile resolution summary exposed by [`EarthFetchDebugSnapshot`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TerrainBuildDebugSummary {
    pub visible_tiles: usize,
    pub visible_min_z: u8,
    pub visible_max_z: u8,
    pub exact_imagery_tiles: usize,
    pub fallback_imagery_tiles: usize,
    pub missing_imagery_tiles: usize,
    pub elevation_enabled: bool,
    pub exact_elevation_tiles: usize,
    pub fallback_elevation_tiles: usize,
    pub missing_elevation_tiles: usize,
    pub last_build_ms: f32,
    pub worker_builds: u64,
}

/// Combined live terrain-resolution and streaming-fetch debug snapshot.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EarthFetchDebugSnapshot {
    pub terrain: TerrainBuildDebugSummary,
    pub network: Option<crate::tiles::TileFetchDebugSnapshot>,
}

#[inline]
pub(super) fn stabilized_morph_params(
    focus: Geodetic,
    flat_blend: f64,
    map_2d_morph: f64,
    projection: TileProjection,
) -> SurfaceMorphParams {
    stabilized_surface_morph(focus, flat_blend, map_2d_morph, projection)
}

#[inline]
pub(super) fn mesh_morph_signature(morph: SurfaceMorphParams) -> u64 {
    let proj_bit = match morph.projection {
        TileProjection::WebMercator => 1u64,
        TileProjection::Geographic4326 => 2u64,
    };
    if morph.flat_blend <= 1e-6 {
        return proj_bit;
    }
    let flat_q = (morph.flat_blend.clamp(0.0, 1.0) * 500.0).round() as u64;
    let map_q = (morph.map_2d_morph.clamp(0.0, 1.0) * 500.0).round() as u64;
    let lat_q = ((morph.focus.lat_deg + 90.0) * 1_000.0).round() as u64;
    let lon_q = ((morph.focus.lon_deg + 180.0) * 1_000.0).round() as u64;
    let mut h = 0xcbf29ce484222325u64 ^ proj_bit;
    for v in [flat_q, map_q, lat_q, lon_q] {
        h ^= v;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

pub(super) struct CachedMeshEntry {
    pub(super) elev_tile: TileKey,
    pub(super) elev_hash: u64,
    pub(super) morph_sig: u64,
    pub(super) last_used_frame: u64,
    pub(super) mesh: Arc<RetainedTileMesh>,
}

pub(super) struct CachedTexEntry {
    pub(super) id: u64,
    pub(super) pixel_hash: u64,
    pub(super) revision: u64,
    pub(super) last_used_frame: u64,
    pub(super) texture: Arc<RetainedTileTexture>,
}

