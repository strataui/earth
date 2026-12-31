use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Instant;

use strata_render::scene3d::RetainedTileTexture;

use crate::geodesy::{
    offset_geodetic_enu_m, tile_bounds, tile_bounds_mercator, wgs84, wrap_longitude, Geodetic,
    LocalFrame, TileKey, TileProjection,
};
use crate::plugins::IndexedTileImagery;
use crate::scene::{EarthInput, OceanWavesConfig};
use crate::surface_field::SurfaceDistanceField;
use crate::worker::GroundElevSnapshot;

use super::classify::{
    COASTAL_SDF_HYSTERESIS_FACTOR, COASTAL_SDF_SPAN_TIERS_M, COASTAL_SDF_TIER_MIDPOINTS_M,
};

/// Single coastal cliff / mountain-side wave-impact emitter extracted dynamically from
/// live heightmap relief at the shoreline interface.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CliffSplashEmitter {
    /// Geodetic latitude (degrees) at the shoreline-cliff base.
    pub lat_deg: f64,
    /// Geodetic longitude (degrees) at the shoreline-cliff base.
    pub lon_deg: f64,
    /// ECEF world position (metres) at `0.0 m` sea level.
    pub ecef_pos: [f64; 3],
    /// Outward seaward horizontal unit normal in local ENU `[east, north]`.
    pub seaward_en: [f32; 2],
    /// Normalized cliff steepness in `[0.0..=1.0]`.
    pub steepness: f32,
    /// Detected inland rise height in metres (`>= 8.0 m`).
    pub cliff_height_m: f32,
    /// Swell exposure factor in `[0.0..=1.0]`.
    pub wave_exposure: f32,
    /// Deterministic phase offset in `[0.0..=1.0]` for natural wave-burst staggering.
    pub phase_seed: f32,
}

/// Packed `256x256` coastal relief map paired with up to 256 Poisson-spaced cliff wave-impact
/// emitters. Strictly zeroed/empty whenever heightmap elevation is disabled.
#[derive(Clone)]
pub struct CoastalReliefSnapshot {
    pub revision: u64,
    pub resolution: u32,
    pub center_geo: (f64, f64),
    pub half_span_m: f32,
    /// Packed RGBA8 texels matching the active coastal SDF bounds:
    /// `R` = cliff steepness, `G` = cliff height (`120 m -> 255`),
    /// `B` = wave exposure, `A` = beach slope.
    pub relief_rgba8: Arc<Vec<u8>>,
    /// Poisson-spaced cliff impact points (`inland_rise_m >= 8 m`, `slope >= 22 deg`).
    pub cliff_emitters: Arc<Vec<CliffSplashEmitter>>,
}

/// Immutable snapshot of a completed coastal distance-to-shore SDF texture and CPU query field
/// built off-thread in a single O(N) EDT pass.
#[derive(Clone)]
pub(crate) struct CoastalSdfSnapshot {
    pub(crate) bbox_sig: u64,
    pub(crate) resolution: u32,
    pub(crate) center_geo: (f64, f64),
    pub(crate) half_span_m: f32,
    pub(crate) has_water: bool,
    pub(crate) tex: Option<Arc<RetainedTileTexture>>,
    pub(crate) relief: Option<Arc<CoastalReliefSnapshot>>,
    pub(crate) field: SurfaceDistanceField,
    pub(crate) built_at: Instant,
}

/// Lock-minimal atomic publication store bridging background worker SDF builds and
/// the strictly O(1) main-thread `on_ocean_surface` hook.
///
/// Write locks are held ONLY for an `Arc` pointer swap (~50 ns); rasterization and old-buffer
/// deallocation always run completely outside every lock.
#[derive(Default)]
pub(crate) struct CoastalSdfStore {
    snapshot: RwLock<Option<Arc<CoastalSdfSnapshot>>>,
    imagery_index: RwLock<Option<Arc<IndexedTileImagery>>>,
    imagery_content_sig: AtomicU64,
    published_rev: AtomicU64,
    refinement_pending: AtomicBool,
}

impl CoastalSdfStore {
    #[inline]
    pub(crate) fn snapshot(&self) -> Option<Arc<CoastalSdfSnapshot>> {
        self.snapshot.read().ok().and_then(|g| g.clone())
    }

    #[inline]
    pub(crate) fn imagery_index(&self) -> Option<Arc<IndexedTileImagery>> {
        self.imagery_index.read().ok().and_then(|g| g.clone())
    }

    #[inline]
    pub(crate) fn publish_imagery_if_changed(&self, indexed: &Arc<IndexedTileImagery>) {
        let sig = indexed.content_sig;
        if self.imagery_content_sig.load(Ordering::Acquire) == sig
            && self.imagery_index.read().ok().is_some_and(|g| g.is_some())
        {
            return;
        }
        let old = if let Ok(mut guard) = self.imagery_index.write() {
            self.imagery_content_sig.store(sig, Ordering::Release);
            guard.replace(Arc::clone(indexed))
        } else {
            None
        };
        drop(old);
    }

    #[inline]
    pub(crate) fn publish_snapshot(&self, snap: Arc<CoastalSdfSnapshot>, pending_refine: bool) {
        let old = if let Ok(mut guard) = self.snapshot.write() {
            guard.replace(snap)
        } else {
            None
        };
        self.refinement_pending
            .store(pending_refine, Ordering::Release);
        drop(old);
    }

    #[inline]
    pub(crate) fn next_revision(&self) -> u64 {
        self.published_rev.fetch_add(1, Ordering::AcqRel) + 1
    }

    #[inline]
    pub(crate) fn refinement_pending(&self) -> bool {
        self.refinement_pending.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn set_refinement_pending(&self, pending: bool) {
        self.refinement_pending.store(pending, Ordering::Release);
    }
}

/// Lightweight handle cloned out of [`OceanWavesPlugin`] (or created standalone for
/// [`SurfaceDistanceField`] queries) in <100 ns so the background worker can compute and
/// publish the distance field completely outside `EarthPluginRegistry` locks.
pub(crate) struct CoastalSdfWorkerHandle {
    pub(crate) enabled: bool,
    pub(crate) allow_2d: bool,
    pub(crate) config: OceanWavesConfig,
    pub(crate) tex_id: u64,
    pub(crate) store: Arc<CoastalSdfStore>,
}

impl CoastalSdfWorkerHandle {
    pub(crate) fn standalone_for_surface_field(
        store: Arc<CoastalSdfStore>,
        mut config: OceanWavesConfig,
    ) -> Self {
        config.coastal_shoaling = true;
        Self {
            enabled: true,
            allow_2d: true,
            config,
            tex_id: 0,
            store,
        }
    }
}

/// Worker-private motion-tracking & zoom-hysteresis state for deterministic coastal SDF builds.
#[derive(Default)]
pub(crate) struct CoastalSdfWorkerState {
    pub(super) last_pose_sig: u64,
    pub(super) last_move_at: Option<Instant>,
    pub(super) move_streak: u32,
    pub(super) last_span_tier: Option<usize>,
}

/// Deterministic `1.28x`-hysteresis tier selection across `[1024, 2560, 6144, 16384] m` half-spans.
pub fn select_coastal_sdf_span_tier(raw_span_m: f64, prev_tier: Option<usize>) -> (usize, f32) {
    let span = raw_span_m.max(1.0);
    let mut tier = match prev_tier {
        Some(t) => t.min(COASTAL_SDF_SPAN_TIERS_M.len() - 1),
        None => {
            if span <= COASTAL_SDF_TIER_MIDPOINTS_M[0] {
                0
            } else if span <= COASTAL_SDF_TIER_MIDPOINTS_M[1] {
                1
            } else if span <= COASTAL_SDF_TIER_MIDPOINTS_M[2] {
                2
            } else {
                3
            }
        }
    };
    while tier + 1 < COASTAL_SDF_SPAN_TIERS_M.len()
        && span > COASTAL_SDF_TIER_MIDPOINTS_M[tier] * COASTAL_SDF_HYSTERESIS_FACTOR
    {
        tier += 1;
    }
    while tier > 0 && span < COASTAL_SDF_TIER_MIDPOINTS_M[tier - 1] / COASTAL_SDF_HYSTERESIS_FACTOR
    {
        tier -= 1;
    }
    (tier, COASTAL_SDF_SPAN_TIERS_M[tier])
}

/// Anchors the coastal SDF around the camera eye advanced forward along horizontal view direction
/// by `(eye_alt_m * tan(tilt)).clamp(0.0, half_span_m * 0.42)` so the camera eye stays inside
/// the high-resolution core while looking across beaches and sea cliffs.
pub(crate) fn camera_anchored_coastal_sdf_center(input: &EarthInput, half_span_m: f32) -> Geodetic {
    let (eye_geo, _eye_ecef, fwd_ecef, _right_ecef, _up_ecef) = input.camera.eye_pose_ecef(None);
    let base_lat = eye_geo.lat_deg.clamp(-84.5, 84.5);
    let base_lon = wrap_longitude(eye_geo.lon_deg);
    let frame = LocalFrame::at(base_lat, base_lon);
    let fe = fwd_ecef[0] * frame.east.x + fwd_ecef[1] * frame.east.y + fwd_ecef[2] * frame.east.z;
    let fn_ =
        fwd_ecef[0] * frame.north.x + fwd_ecef[1] * frame.north.y + fwd_ecef[2] * frame.north.z;
    let fu = fwd_ecef[0] * frame.up.x + fwd_ecef[1] * frame.up.y + fwd_ecef[2] * frame.up.z;
    let horiz = fe.hypot(fn_);
    let base = Geodetic::new(base_lat, base_lon, 0.0);
    if horiz <= 1e-4 {
        return base;
    }
    let eye_alt_m = eye_geo.height_m.max(input.camera.altitude_m()).max(2.0);
    let tan_tilt = (horiz / (-fu).max(0.22)).clamp(0.0, 4.5);
    let lead_m = (eye_alt_m * tan_tilt).clamp(0.0, (half_span_m as f64) * 0.42);
    let shifted = offset_geodetic_enu_m(base, (fe / horiz) * lead_m, (fn_ / horiz) * lead_m, 0.0);
    Geodetic::new(
        shifted.lat_deg.clamp(-84.5, 84.5),
        wrap_longitude(shifted.lon_deg),
        0.0,
    )
}

#[inline]
pub(super) fn quantized_coastal_sdf_region_with_tier(
    anchor: Geodetic,
    raw_span_m: f64,
    prev_tier: Option<usize>,
) -> (f64, f64, f32, usize) {
    let (tier, span_q) = select_coastal_sdf_span_tier(raw_span_m, prev_tier);
    // World-locked SDF grid quantization prevents pan/zoom shoreline jumping across cells.
    let step_deg_lat = ((span_q as f64 * 0.25) / wgs84::A).to_degrees().max(1e-4);
    let c_lat = (anchor.lat_deg / step_deg_lat).round() * step_deg_lat;
    let c_cos = c_lat.to_radians().cos().abs().max(0.20);
    let step_deg_lon = (step_deg_lat / c_cos).max(1e-4);
    let c_lon = wrap_longitude((anchor.lon_deg / step_deg_lon).round() * step_deg_lon);
    (c_lat, c_lon, span_q, tier)
}

#[inline]
pub(super) fn quantized_coastal_sdf_region(focus: Geodetic, dist_to_focus_m: f64) -> (f64, f64, f32) {
    let (c_lat, c_lon, span_q, _) =
        quantized_coastal_sdf_region_with_tier(focus, dist_to_focus_m * 2.4, None);
    (c_lat, c_lon, span_q)
}

#[inline]
pub(super) fn geo_distance_approx_m(a: (f64, f64), b: (f64, f64)) -> f64 {
    let dlat = (a.0 - b.0).to_radians() * wgs84::A;
    let dlon_deg = wrap_longitude(a.1 - b.1);
    let mean_cos = ((a.0 + b.0) * 0.5).to_radians().cos().abs().max(0.20);
    let dlon = dlon_deg.to_radians() * wgs84::A * mean_cos;
    dlat.hypot(dlon)
}

#[inline]
pub(super) fn lon_intervals_intersect(tile_lon0: f64, tile_lon1: f64, c_lon: f64, half_dlon: f64) -> bool {
    if half_dlon >= 179.999 {
        return true;
    }
    let lo = c_lon - half_dlon;
    let hi = c_lon + half_dlon;
    if lo < -180.0 {
        (tile_lon1 >= -180.0 && tile_lon0 <= hi) || (tile_lon1 >= lo + 360.0 && tile_lon0 <= 180.0)
    } else if hi > 180.0 {
        (tile_lon1 >= lo && tile_lon0 <= 180.0) || (tile_lon1 >= -180.0 && tile_lon0 <= hi - 360.0)
    } else {
        tile_lon1 >= lo && tile_lon0 <= hi
    }
}

#[inline]
pub(super) fn tile_intersects_coastal_bbox(
    key: TileKey,
    projection: TileProjection,
    lat_min: f64,
    lat_max: f64,
    c_lon: f64,
    half_dlon: f64,
) -> bool {
    let b = match projection {
        TileProjection::WebMercator => tile_bounds_mercator(key),
        TileProjection::Geographic4326 => tile_bounds(key),
    };
    if b.lat1 < lat_min || b.lat0 > lat_max {
        return false;
    }
    lon_intervals_intersect(b.lon0, b.lon1, c_lon, half_dlon)
}

pub(super) fn compute_coastal_sdf_bbox_sig(
    c_lat: f64,
    c_lon: f64,
    span_q: f32,
    shoaling_range_m: f32,
    projection: TileProjection,
    elevation_enabled: bool,
    max_imagery_level: u8,
    ground: Option<&GroundElevSnapshot>,
    imagery: Option<&IndexedTileImagery>,
) -> u64 {
    let c_cos_lat = c_lat.to_radians().cos().abs().max(0.20);
    let half_dlat = ((span_q as f64) / wgs84::A).to_degrees();
    let half_dlon = ((span_q as f64) / (wgs84::A * c_cos_lat))
        .to_degrees()
        .min(180.0);
    let lat_min = (c_lat - half_dlat).clamp(-84.9, 84.9);
    let lat_max = (c_lat + half_dlat).clamp(-84.9, 84.9);

    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut mix = |v: u64| {
        h ^= v;
        h = h.wrapping_mul(0x1000_0000_1b3);
    };
    mix((c_lat * 10_000.0).round() as i64 as u64);
    mix((c_lon * 10_000.0).round() as i64 as u64);
    mix((span_q * 10.0).round() as u64);
    mix((shoaling_range_m * 10.0).round() as u64);
    mix(match projection {
        TileProjection::WebMercator => 1,
        TileProjection::Geographic4326 => 2,
    });
    mix(u64::from(elevation_enabled));
    mix(max_imagery_level as u64);

    // Hash ONLY imagery tiles intersecting the active SDF bbox up to the deterministic
    // cell-footprint level cap so streaming z=18 tiles never thrash or flip coarse SDF cells.
    mix(0x494D_4731);
    if let Some(img) = imagery {
        let mut any_at_or_below = false;
        let mut min_over_level = u8::MAX;
        for (key, _) in &img.tiles {
            if tile_intersects_coastal_bbox(*key, projection, lat_min, lat_max, c_lon, half_dlon) {
                if key.level <= max_imagery_level {
                    any_at_or_below = true;
                } else {
                    min_over_level = min_over_level.min(key.level);
                }
            }
        }
        let eff_cap = if any_at_or_below || min_over_level == u8::MAX {
            max_imagery_level
        } else {
            min_over_level
        };
        for (key, tex) in &img.tiles {
            if key.level <= eff_cap
                && tile_intersects_coastal_bbox(
                    *key, projection, lat_min, lat_max, c_lon, half_dlon,
                )
            {
                mix(((key.level as u64) << 56) | ((key.x as u64) << 28) | (key.y as u64));
                mix(tex.id);
                mix(tex.revision);
            }
        }
    }

    // Hash ONLY elevation patches intersecting the active SDF bounding box when elevation is enabled.
    mix(0x454C_4556);
    if elevation_enabled {
        if let Some(g) = ground {
            for (key, elev_hash, _elev) in &g.patches {
                if tile_intersects_coastal_bbox(
                    *key, projection, lat_min, lat_max, c_lon, half_dlon,
                ) {
                    mix(((key.level as u64) << 56) | ((key.x as u64) << 28) | (key.y as u64));
                    mix(*elev_hash);
                }
            }
        }
    }

    h
}

#[inline]
pub(super) fn camera_pose_sig_for_sdf(focus: Geodetic, dist_to_focus_m: f64) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for v in [
        (focus.lat_deg * 100_000.0).round() as i64 as u64,
        (focus.lon_deg * 100_000.0).round() as i64 as u64,
        (dist_to_focus_m * 10.0).round() as u64,
    ] {
        h ^= v;
        h = h.wrapping_mul(0x1000_0000_1b3);
    }
    h
}
