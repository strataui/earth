//! GPU-native physical ocean wave spectrum plugin with smooth dual-state wind transitions
//! and opt-in O(N) Euclidean Distance Transform coastal shoreline shoaling & periodic surf.

use std::any::Any;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

use strata_render::scene3d::{RetainedOceanSurface, RetainedOceanWaveTrain, RetainedTileTexture};

use crate::geodesy::{
    geodetic_to_ecef, offset_geodetic_enu_m, tile_bounds, tile_bounds_mercator, wgs84,
    wrap_longitude, Geodetic, LocalFrame, TileKey, TileProjection,
};
use crate::plugins::{
    sample_land_mask_at, EarthOceanContext, EarthPlugin, EarthPluginFrameContext, EarthPluginHooks,
    EarthWorldBuildContext, IndexedTileImagery, LoadedTileImagerySnapshot,
};
use crate::scene::{EarthInput, EarthLowLevelState, OceanWavesConfig};
use crate::weather_api::WindVector;
use crate::worker::{tile_grid_x, tile_grid_y, GroundElevSnapshot};

static NEXT_COASTAL_SDF_TEX_ID: AtomicU64 = AtomicU64::new(0xE47A_1000);
pub(crate) const COASTAL_SDF_RES: u32 = 256;
const COASTAL_SDF_DRAFT_RES: u32 = 128;
/// World-locked coastal SDF half-span tiers (metres). At 256x256, Tier 0 yields 8 m/texel.
pub const COASTAL_SDF_SPAN_TIERS_M: [f32; 4] = [1_024.0, 2_560.0, 6_144.0, 16_384.0];
const COASTAL_SDF_TIER_MIDPOINTS_M: [f64; 3] = [1_600.0, 4_000.0, 10_240.0];
/// 1.132 up / (1 / 1.132) down = 1.281x deadband preventing zoom-boundary oscillation.
const COASTAL_SDF_HYSTERESIS_FACTOR: f64 = 1.132;
/// Maximum number of Poisson-spaced coastal cliff wave-impact emitters extracted per SDF frame.
pub const MAX_CLIFF_SPLASH_EMITTERS: usize = 256;
const COASTAL_SDF_MOTION_COOLDOWN: Duration = Duration::from_millis(180);
const COASTAL_SDF_MOTION_WINDOW: Duration = Duration::from_millis(220);

fn alloc_coastal_sdf_tex_id() -> u64 {
    NEXT_COASTAL_SDF_TEX_ID.fetch_add(1, Ordering::Relaxed)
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
fn classify_water_pixel(land_r: f32, elev_m: f64, elev_fade: f32, rgba: Option<[u8; 4]>) -> f32 {
    if let Some([r, g, b, _a]) = rgba {
        let max_rgb = r.max(g).max(b);
        let min_rgb = r.min(g).min(b);
        let cool_water =
            b >= r && b as i32 + 6 >= g as i32 && (b as i32 - r as i32 >= 3 || max_rgb < 110);
        let emerald_water = (b as i32 >= r as i32 + 4) && (g as i32 >= r as i32 + 4) && r < 118;
        let surf_foam =
            min_rgb > 142 && (b as i32 >= r as i32 - 3) && elev_m < 0.85 && land_r < 0.72;
        let warm_or_foliage_land =
            (r as i32 - b as i32 >= 6) || (min_rgb > 164 && r as i32 > b as i32 + 2);
        let px_water = if warm_or_foliage_land {
            0.0
        } else if cool_water || emerald_water || surf_foam {
            1.0
        } else {
            0.0
        };
        let mask_water = 1.0 - smoothstep_f32(0.18, 0.72, land_r);
        let blended = if land_r < 0.30 {
            px_water * 0.72 + mask_water * 0.28
        } else {
            px_water
        };
        return (blended * elev_fade).clamp(0.0, 1.0);
    }

    let mask_water = 1.0 - smoothstep_f32(0.16, 0.62, land_r);
    (mask_water * elev_fade).clamp(0.0, 1.0)
}

/// Determines non-land water weight in `[0.0 .. 1.0]` combining global landmass mask,
/// loaded terrain elevation, and coastal tile pixel classification.
#[inline]
pub fn classify_non_land_water(
    lat_deg: f64,
    lon_deg: f64,
    elev_m: f64,
    imagery: Option<&LoadedTileImagerySnapshot>,
) -> f32 {
    let land_r = sample_land_mask_at(lat_deg, lon_deg);
    if land_r >= 0.95 && elev_m > 1.2 {
        return 0.0;
    }
    if elev_m > 2.2 {
        return 0.0;
    }
    let elev_fade = 1.0 - smoothstep_f32(0.25, 1.9, elev_m as f32);
    if elev_fade <= 0.01 {
        return 0.0;
    }

    // Open deep ocean far from continents: trust landmass mask so offshore satellite clouds
    // don't punch dry holes in ocean waves.
    if land_r <= 0.07 {
        return elev_fade;
    }

    // Coastal transition & inland harbors/bays: refine sharply against loaded tile imagery.
    // Physically, chlorophyll foliage & tan beach sand absorb blue (R > B), whereas both deep blue
    // pelagic water and emerald/kelp coastal seawater absorb red (B > R).
    let rgba = imagery.and_then(|snap| snap.sample_rgba(lat_deg, lon_deg));
    classify_water_pixel(land_r, elev_m, elev_fade, rgba)
}

/// O(1) water classifier using precomputed normalized tile-grid coordinates `(gx, gy)`
/// and an indexed tile imagery pyramid (zero trig, zero linear scans).
#[inline]
pub(crate) fn classify_non_land_water_indexed(
    lat_deg: f64,
    lon_deg: f64,
    gx: f64,
    gy: f64,
    elev_m: f64,
    imagery: Option<&IndexedTileImagery>,
) -> f32 {
    let land_r = sample_land_mask_at(lat_deg, lon_deg);
    if land_r >= 0.95 && elev_m > 1.2 {
        return 0.0;
    }
    if elev_m > 2.2 {
        return 0.0;
    }
    let elev_fade = 1.0 - smoothstep_f32(0.25, 1.9, elev_m as f32);
    if elev_fade <= 0.01 {
        return 0.0;
    }
    if land_r <= 0.07 {
        return elev_fade;
    }
    let rgba = imagery.and_then(|snap| snap.sample_rgba_at_grid(gx, gy));
    classify_water_pixel(land_r, elev_m, elev_fade, rgba)
}

/// Deterministic scale-capped 4-tap filtered water classifier used for 256x256 coastal SDF builds.
#[inline]
pub(crate) fn classify_non_land_water_filtered(
    lat_deg: f64,
    lon_deg: f64,
    gx: f64,
    gy: f64,
    elev_m: f64,
    imagery: Option<&IndexedTileImagery>,
    max_imagery_level: u8,
) -> f32 {
    let land_r = sample_land_mask_at(lat_deg, lon_deg);
    if land_r >= 0.95 && elev_m > 1.2 {
        return 0.0;
    }
    if elev_m > 2.2 {
        return 0.0;
    }
    let elev_fade = 1.0 - smoothstep_f32(0.25, 1.9, elev_m as f32);
    if elev_fade <= 0.01 {
        return 0.0;
    }
    if land_r <= 0.07 {
        return elev_fade;
    }
    let rgba =
        imagery.and_then(|snap| snap.sample_rgba_filtered_at_level(gx, gy, max_imagery_level));
    classify_water_pixel(land_r, elev_m, elev_fade, rgba)
}

/// Computes the deterministic maximum imagery zoom level appropriate for an SDF texel footprint.
#[inline]
pub(crate) fn sdf_imagery_level_cap(c_lat_deg: f64, cell_size_m: f32) -> u8 {
    let cos_lat = c_lat_deg.to_radians().cos().abs().max(0.20);
    let meters_per_tile_px_z0 = (2.0 * std::f64::consts::PI * wgs84::A * cos_lat) / 256.0;
    let ratio = (meters_per_tile_px_z0 / (cell_size_m as f64).max(1.0)).max(1.0);
    (ratio.log2().ceil() as i32).clamp(2, 18) as u8
}

use crate::surface_field::{compute_surface_edt, SurfaceDistanceField, SurfaceEdtOutput};

fn encode_edt_to_rgba8(edt: &SurfaceEdtOutput, shoaling_range_m: f32) -> Vec<u8> {
    let n = edt.water_mask.len();
    let inv_range = 1.0 / shoaling_range_m.max(10.0);
    let mut rgba = vec![0u8; n * 4];
    for idx in 0..n {
        let w = edt.water_mask[idx].clamp(0.0, 1.0);
        let dm = edt.dist_m[idx];
        let d_norm = if dm.is_finite() {
            (dm * inv_range).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let [dir_e, dir_n] = edt.toward_land_en[idx];
        let o = idx * 4;
        rgba[o] = (w * 255.0).round() as u8;
        rgba[o + 1] = (d_norm * 255.0).round() as u8;
        rgba[o + 2] = ((dir_e * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
        rgba[o + 3] = ((dir_n * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
    }
    rgba
}

/// Computes an exact O(N) Euclidean Distance-to-Shore RGBA8 texture from a `width x height`
/// water-mask grid (`water_grid[y * width + x] in [0.0..=1.0]`, where `x` increases East and
/// `y` increases North).
///
/// Output RGBA8 channels per texel:
/// - `R`: water mask (`0` = land, `255` = water)
/// - `G`: normalized distance to nearest land cell (`0` = shoreline edge, `255` = `>= shoaling_range_m`)
/// - `B`: unit shoreward direction East component (`128 + 127 * dir_e`, pointing TOWARD land)
/// - `A`: unit shoreward direction North component (`128 + 127 * dir_n`, pointing TOWARD land)
pub fn compute_coastal_sdf_grid(
    water_grid: &[f32],
    width: usize,
    height: usize,
    cell_size_m: f32,
    shoaling_range_m: f32,
) -> Vec<u8> {
    let edt = compute_surface_edt(water_grid, width, height, cell_size_m, cell_size_m);
    encode_edt_to_rgba8(&edt, shoaling_range_m)
}

#[derive(Debug, Clone, Copy)]
struct WaveTrainState {
    dir_en: [f32; 2],
    wind_speed_mps: f32,
    phase_time_s: f64,
}

impl WaveTrainState {
    fn from_wind(wind: WindVector) -> Self {
        let rad = wind.angle_deg.to_radians();
        Self {
            dir_en: [rad.sin(), rad.cos()],
            wind_speed_mps: wind.speed_mps.clamp(0.2, 60.0),
            phase_time_s: 0.0,
        }
    }
}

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
    last_pose_sig: u64,
    last_move_at: Option<Instant>,
    move_streak: u32,
    last_span_tier: Option<usize>,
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
fn quantized_coastal_sdf_region_with_tier(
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
fn quantized_coastal_sdf_region(focus: Geodetic, dist_to_focus_m: f64) -> (f64, f64, f32) {
    let (c_lat, c_lon, span_q, _) =
        quantized_coastal_sdf_region_with_tier(focus, dist_to_focus_m * 2.4, None);
    (c_lat, c_lon, span_q)
}

#[inline]
fn geo_distance_approx_m(a: (f64, f64), b: (f64, f64)) -> f64 {
    let dlat = (a.0 - b.0).to_radians() * wgs84::A;
    let dlon_deg = wrap_longitude(a.1 - b.1);
    let mean_cos = ((a.0 + b.0) * 0.5).to_radians().cos().abs().max(0.20);
    let dlon = dlon_deg.to_radians() * wgs84::A * mean_cos;
    dlat.hypot(dlon)
}

#[inline]
fn lon_intervals_intersect(tile_lon0: f64, tile_lon1: f64, c_lon: f64, half_dlon: f64) -> bool {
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
fn tile_intersects_coastal_bbox(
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

fn compute_coastal_sdf_bbox_sig(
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
fn camera_pose_sig_for_sdf(focus: Geodetic, dist_to_focus_m: f64) -> u64 {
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

/// Rasterizes a `target_res x target_res` coastal shoreline SDF completely lock-free using
/// precomputed per-row Web Mercator `gy` (`target_res` trig calls total) and per-column `gx`
/// combined with O(1) `HashMap` + zoom-bitmask elevation & imagery probing.
/// Builds the packed coastal relief RGBA8 texture and up to `MAX_CLIFF_SPLASH_EMITTERS`
/// Poisson-spaced sea-cliff wave-impact emitters from live DEM samples along the shoreline.
///
/// Strictly returns an empty/zeroed snapshot whenever `elevation_enabled == false` or no DEM
/// data is resident.
fn build_coastal_relief_snapshot(
    c_lat: f64,
    c_lon: f64,
    span_q: f32,
    res: usize,
    cell_size_m: f32,
    revision: u64,
    elevation_enabled: bool,
    any_water: bool,
    row_lat: &[f64],
    col_lon: &[f64],
    edt: &SurfaceEdtOutput,
    ground: Option<&GroundElevSnapshot>,
    swell_dir_en: [f32; 2],
) -> CoastalReliefSnapshot {
    let mut relief_rgba8 = vec![0u8; res * res * 4];
    let mut emitters = Vec::new();

    let Some(g) = ground.filter(|g| elevation_enabled && any_water && g.has_elevation_data())
    else {
        return CoastalReliefSnapshot {
            revision,
            resolution: res as u32,
            center_geo: (c_lat, c_lon),
            half_span_m: span_q,
            relief_rgba8: Arc::new(relief_rgba8),
            cliff_emitters: Arc::new(emitters),
        };
    };

    let c_cos_lat = c_lat.to_radians().cos().abs().max(0.20);
    let deg_per_m_lat = (1.0 / wgs84::A).to_degrees();
    let deg_per_m_lon = (1.0 / (wgs84::A * c_cos_lat)).to_degrees();
    let swell_len = swell_dir_en[0].hypot(swell_dir_en[1]).max(1e-4);
    let swell_unit = [swell_dir_en[0] / swell_len, swell_dir_en[1] / swell_len];

    struct Candidate {
        score: f32,
        x: usize,
        y: usize,
        e_m: f32,
        n_m: f32,
        emitter: CliffSplashEmitter,
    }
    let mut candidates: Vec<Candidate> = Vec::new();
    let interface_max_dist_m = (cell_size_m * 1.85).clamp(16.0, 56.0);

    for y in 0..res {
        let lat = row_lat[y];
        let row_off = y * res;
        let vn_m = ((y as f32 + 0.5) / (res as f32) - 0.5) * 2.0 * span_q;
        for x in 0..res {
            let idx = row_off + x;
            let dist_m = edt.dist_m[idx];
            if !dist_m.is_finite() || dist_m > 120.0 {
                continue;
            }
            let [de, dn] = edt.toward_land_en[idx];
            let dir_len = de.hypot(dn);
            if dir_len < 0.1 {
                continue;
            }
            let ux = (de / dir_len) as f64;
            let uy = (dn / dir_len) as f64;
            let lon = col_lon[x];

            // Probe live DEM 15 m, 30 m, and 55 m inland BEYOND the shoreline edge along `toward_land_en`.
            let shore_d = dist_m.max(0.0) as f64;
            let sample_at_d = |d_m: f64| -> f32 {
                let total_d = shore_d + d_m;
                let p_lat = (lat + uy * total_d * deg_per_m_lat).clamp(-84.9, 84.9);
                let p_lon = wrap_longitude(lon + ux * total_d * deg_per_m_lon);
                (g.sample_elevation_m(p_lat, p_lon) as f32).max(0.0)
            };
            let h15 = sample_at_d(15.0);
            let h30 = sample_at_d(30.0);
            let h55 = sample_at_d(55.0);
            let max_rise_m = h15.max(h30).max(h55);
            let tan_slope = (h15 / 15.0).max(h30 / 30.0).max(h55 / 55.0);
            let slope_deg = tan_slope.atan().to_degrees();

            let cliff_steepness =
                smoothstep_f32(18.0, 50.0, slope_deg) * smoothstep_f32(6.0, 22.0, max_rise_m);
            let cliff_height_norm = (max_rise_m / 120.0).clamp(0.0, 1.0);
            let beach_slope_norm = (slope_deg / 30.0).clamp(0.0, 1.0);

            // Wave exposure: incoming swell dot product into the cliff face (toward_land_en).
            let dot_swell = swell_unit[0] * (ux as f32) + swell_unit[1] * (uy as f32);
            let wave_exposure = (dot_swell * 0.45 + 0.55).clamp(0.20, 1.0);

            let o = idx * 4;
            relief_rgba8[o] = (cliff_steepness * 255.0).round() as u8;
            relief_rgba8[o + 1] = (cliff_height_norm * 255.0).round() as u8;
            relief_rgba8[o + 2] = (wave_exposure * 255.0).round() as u8;
            relief_rgba8[o + 3] = (beach_slope_norm * 255.0).round() as u8;

            // Emit cliff splash candidates strictly at the water-cliff interface (`rise >= 8m`, `slope >= 22 deg`).
            if edt.water_mask[idx] >= 0.45
                && dist_m <= interface_max_dist_m
                && max_rise_m >= 8.0
                && slope_deg >= 22.0
            {
                let ve_m = ((x as f32 + 0.5) / (res as f32) - 0.5) * 2.0 * span_q;
                let ecef = geodetic_to_ecef(Geodetic::new(lat, lon, 0.0));
                // Deterministic phase seed from world-quantized lat/lon (never flickers on SDF pan).
                let qlat = (lat * 10_000.0).round() as i64 as u64;
                let qlon = (lon * 10_000.0).round() as i64 as u64;
                let mut h = qlat.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    ^ qlon.wrapping_mul(0xBF58_476D_1CE4_E5B9);
                h ^= h >> 30;
                h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
                let phase_seed = ((h >> 40) as f32) / ((1u32 << 24) as f32);
                let score =
                    cliff_steepness * 0.55 + cliff_height_norm * 0.30 + wave_exposure * 0.15;
                candidates.push(Candidate {
                    score,
                    x,
                    y,
                    e_m: ve_m,
                    n_m: vn_m,
                    emitter: CliffSplashEmitter {
                        lat_deg: lat,
                        lon_deg: lon,
                        ecef_pos: [ecef.x, ecef.y, ecef.z],
                        seaward_en: [-(ux as f32), -(uy as f32)],
                        steepness: cliff_steepness.max(0.25),
                        cliff_height_m: max_rise_m.clamp(8.0, 250.0),
                        wave_exposure,
                        phase_seed,
                    },
                });
            }
        }
    }

    // Deterministic Poisson-disk thinning along the cliff shoreline (cap at 256 emitters).
    candidates.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.y.cmp(&b.y))
            .then_with(|| a.x.cmp(&b.x))
    });
    let min_spacing_m = (cell_size_m * 2.4).clamp(24.0, 96.0);
    let min_spacing_sq = min_spacing_m * min_spacing_m;
    let mut accepted_xy: Vec<(f32, f32)> = Vec::with_capacity(MAX_CLIFF_SPLASH_EMITTERS);
    for c in candidates {
        if emitters.len() >= MAX_CLIFF_SPLASH_EMITTERS {
            break;
        }
        let too_close = accepted_xy.iter().any(|&(ae, an)| {
            let de = c.e_m - ae;
            let dn = c.n_m - an;
            de * de + dn * dn < min_spacing_sq
        });
        if !too_close {
            accepted_xy.push((c.e_m, c.n_m));
            emitters.push(c.emitter);
        }
    }

    CoastalReliefSnapshot {
        revision,
        resolution: res as u32,
        center_geo: (c_lat, c_lon),
        half_span_m: span_q,
        relief_rgba8: Arc::new(relief_rgba8),
        cliff_emitters: Arc::new(emitters),
    }
}

#[allow(clippy::too_many_arguments)]
fn rasterize_coastal_sdf_snapshot(
    c_lat: f64,
    c_lon: f64,
    span_q: f32,
    shoaling_range_m: f32,
    target_res: u32,
    bbox_sig: u64,
    tex_id: u64,
    revision: u64,
    projection: TileProjection,
    elevation_enabled: bool,
    max_imagery_level: u8,
    swell_dir_en: [f32; 2],
    ground: Option<&GroundElevSnapshot>,
    imagery: Option<&IndexedTileImagery>,
    built_at: Instant,
) -> CoastalSdfSnapshot {
    let res = target_res as usize;
    let c_cos_lat = c_lat.to_radians().cos().abs().max(0.20);
    let cell_size_m = (2.0 * span_q) / (res as f32);

    // Precompute latitude & normalized projection Y once per row (only `res` sin/ln calls total!).
    let mut row_lat = vec![0.0f64; res];
    let mut row_gy = vec![0.0f64; res];
    for y in 0..res {
        let vn = ((y as f64 + 0.5) / (res as f64) - 0.5) * 2.0 * (span_q as f64);
        let lat = (c_lat + (vn / wgs84::A).to_degrees()).clamp(-84.9, 84.9);
        row_lat[y] = lat;
        row_gy[y] = tile_grid_y(projection, lat);
    }

    // Precompute longitude & normalized projection X once per column.
    let mut col_lon = vec![0.0f64; res];
    let mut col_gx = vec![0.0f64; res];
    for x in 0..res {
        let ve = ((x as f64 + 0.5) / (res as f64) - 0.5) * 2.0 * (span_q as f64);
        let lon = wrap_longitude(c_lon + (ve / (wgs84::A * c_cos_lat)).to_degrees());
        col_lon[x] = lon;
        col_gx[x] = tile_grid_x(lon);
    }

    let mut water_grid = vec![0.0f32; res * res];
    let mut any_water = false;
    for y in 0..res {
        let lat = row_lat[y];
        let gy = row_gy[y];
        let row_off = y * res;
        for x in 0..res {
            let lon = col_lon[x];
            let gx = col_gx[x];
            let elev = if elevation_enabled {
                ground
                    .map(|s| s.sample_elevation_at_grid_m(gx, gy))
                    .unwrap_or(0.0)
            } else {
                0.0
            };
            let w = classify_non_land_water_filtered(
                lat,
                lon,
                gx,
                gy,
                elev,
                imagery,
                max_imagery_level,
            );
            if w > 0.05 {
                any_water = true;
            }
            water_grid[row_off + x] = w;
        }
    }

    let (tex, edt) = if any_water {
        // Fast 3x3 majority despeckling preserves exact coastlines while healing isolated
        // 1-2px surf-foam / shadow speckles that would otherwise introduce false distance spikes.
        let mut cleaned = water_grid.clone();
        for y in 1..res.saturating_sub(1) {
            for x in 1..res.saturating_sub(1) {
                let mut w_cnt = 0u8;
                for dy in [y - 1, y, y + 1] {
                    let row = dy * res;
                    for dx in [x - 1, x, x + 1] {
                        if water_grid[row + dx] >= 0.45 {
                            w_cnt += 1;
                        }
                    }
                }
                let idx = y * res + x;
                if w_cnt >= 6 {
                    cleaned[idx] = water_grid[idx].max(0.88);
                } else if w_cnt <= 3 {
                    cleaned[idx] = water_grid[idx].min(0.12);
                }
            }
        }
        let edt = compute_surface_edt(&cleaned, res, res, cell_size_m, cell_size_m);
        let tex = if tex_id != 0 {
            let rgba = encode_edt_to_rgba8(&edt, shoaling_range_m);
            Some(Arc::new(RetainedTileTexture {
                id: tex_id,
                revision,
                width: target_res,
                height: target_res,
                rgba8: Arc::new(rgba),
            }))
        } else {
            None
        };
        (tex, edt)
    } else {
        let edt = compute_surface_edt(&water_grid, res, res, cell_size_m, cell_size_m);
        (None, edt)
    };

    let relief = Some(Arc::new(build_coastal_relief_snapshot(
        c_lat,
        c_lon,
        span_q,
        res,
        cell_size_m,
        revision,
        elevation_enabled,
        any_water,
        &row_lat,
        &col_lon,
        &edt,
        ground,
        swell_dir_en,
    )));

    let field = SurfaceDistanceField::from_edt_output(
        c_lat,
        c_lon,
        span_q,
        res,
        res,
        revision,
        target_res < COASTAL_SDF_RES,
        edt,
    );

    CoastalSdfSnapshot {
        bbox_sig,
        resolution: target_res,
        center_geo: (c_lat, c_lon),
        half_span_m: span_q,
        has_water: any_water,
        tex,
        relief,
        field,
        built_at,
    }
}

/// Runs coastal SDF evaluation & off-thread rasterization on the background worker thread
/// **without holding any plugin mutex or ground-snapshot lock**.
///
/// Returns `true` ONLY when a brand-new [`CoastalSdfSnapshot`] was published to `handle.store`.
pub(crate) fn update_coastal_sdf_off_thread(
    handle: &CoastalSdfWorkerHandle,
    worker_state: &mut CoastalSdfWorkerState,
    input: &EarthInput,
    ll: EarthLowLevelState,
    idle_factor: f32,
    ground: Option<&GroundElevSnapshot>,
    imagery: Option<&Arc<IndexedTileImagery>>,
) -> bool {
    if !handle.enabled || !input.layers.terrain {
        handle.store.set_refinement_pending(false);
        return false;
    }
    if let Some(img) = imagery {
        handle.store.publish_imagery_if_changed(img);
    }

    let alt_m = input.camera.altitude_m().max(2.0);
    if !handle.config.coastal_shoaling
        || alt_m >= 45_000.0
        || (!handle.allow_2d && ll.map_2d_morph > 0.05)
    {
        handle.store.set_refinement_pending(false);
        return false;
    }

    let dist_to_focus = input.camera.eye_distance_m().max(alt_m);
    let shoaling_range_m = handle.config.shoaling_range_m.clamp(40.0, 2_000.0);
    let (tier_idx, span_preview) =
        select_coastal_sdf_span_tier(dist_to_focus * 2.4, worker_state.last_span_tier);
    let anchor = camera_anchored_coastal_sdf_center(input, span_preview);
    let (c_lat, c_lon, span_q, resolved_tier) =
        quantized_coastal_sdf_region_with_tier(anchor, dist_to_focus * 2.4, Some(tier_idx));
    worker_state.last_span_tier = Some(resolved_tier);

    let cell_size_m_full = (2.0 * span_q) / (COASTAL_SDF_RES as f32);
    let max_imagery_level = sdf_imagery_level_cap(c_lat, cell_size_m_full);
    let elev_enabled = input.elevation_enabled;
    let bbox_sig = compute_coastal_sdf_bbox_sig(
        c_lat,
        c_lon,
        span_q,
        shoaling_range_m,
        input.tile_projection,
        elev_enabled,
        max_imagery_level,
        ground,
        imagery.map(|a| a.as_ref()),
    );

    let now = Instant::now();
    let pose_sig = camera_pose_sig_for_sdf(anchor, dist_to_focus);
    if pose_sig != worker_state.last_pose_sig {
        if worker_state
            .last_move_at
            .is_some_and(|t| now.saturating_duration_since(t) < COASTAL_SDF_MOTION_WINDOW)
        {
            worker_state.move_streak = worker_state.move_streak.saturating_add(1);
        } else {
            worker_state.move_streak = 1;
        }
        worker_state.last_pose_sig = pose_sig;
        worker_state.last_move_at = Some(now);
    } else if idle_factor > 0.0
        || worker_state
            .last_move_at
            .is_some_and(|t| now.saturating_duration_since(t) >= COASTAL_SDF_MOTION_COOLDOWN)
    {
        worker_state.move_streak = 0;
    }

    let continuous_motion = worker_state.move_streak >= 2
        && idle_factor <= 0.0
        && worker_state
            .last_move_at
            .is_some_and(|t| now.saturating_duration_since(t) < COASTAL_SDF_MOTION_COOLDOWN);

    let prev = handle.store.snapshot();
    if let Some(ref p) = prev {
        if p.bbox_sig == bbox_sig && p.resolution == COASTAL_SDF_RES {
            handle.store.set_refinement_pending(false);
            return false;
        }
    }

    let target_res = match prev {
        // Cold start / sync_now(): always build full 128x128 immediately on worker thread.
        None => COASTAL_SDF_RES,
        Some(ref p) if continuous_motion => {
            let dist_from_cached =
                geo_distance_approx_m(p.center_geo, (anchor.lat_deg, anchor.lon_deg));
            let still_covered = (p.half_span_m - span_q).abs() < 1.0
                && dist_from_cached < (p.half_span_m as f64) * 0.72;
            if still_covered
                && now.saturating_duration_since(p.built_at) < COASTAL_SDF_MOTION_COOLDOWN
            {
                // Throttled while actively moving and current cached 256x256 SDF still covers anchor.
                handle.store.set_refinement_pending(true);
                return false;
            }
            if still_covered && p.resolution == COASTAL_SDF_RES {
                // Zero 256 -> draft downgrades while the camera remains covered.
                COASTAL_SDF_RES
            } else if p.bbox_sig == bbox_sig && p.resolution == COASTAL_SDF_DRAFT_RES {
                handle.store.set_refinement_pending(true);
                return false;
            } else {
                COASTAL_SDF_DRAFT_RES
            }
        }
        Some(_) => COASTAL_SDF_RES,
    };

    let revision = handle.store.next_revision();
    let swell_rad = handle.config.wind_angle_deg.to_radians();
    let swell_dir_en = [swell_rad.sin(), swell_rad.cos()];
    let mut snap_val = rasterize_coastal_sdf_snapshot(
        c_lat,
        c_lon,
        span_q,
        shoaling_range_m,
        target_res,
        bbox_sig,
        handle.tex_id,
        revision,
        input.tile_projection,
        elev_enabled,
        max_imagery_level,
        swell_dir_en,
        ground,
        imagery.map(|a| a.as_ref()),
        now,
    );
    let completed_at = Instant::now();
    snap_val.built_at = completed_at;
    if worker_state.last_move_at.is_some() {
        worker_state.last_move_at = Some(completed_at);
    }
    let snap = Arc::new(snap_val);
    let pending_refine = target_res < COASTAL_SDF_RES;
    handle.store.publish_snapshot(snap, pending_refine);
    true
}

/// GPU-native physical ocean wave spectrum plugin with smooth dual-state wind cross-fading
/// and optional coastal shoreline shoaling & periodic breaking surf.
pub struct OceanWavesPlugin {
    pub enabled: bool,
    pub config_override: Option<OceanWavesConfig>,
    initialized_wind: bool,
    train_a: WaveTrainState,
    train_b: WaveTrainState,
    /// Cross-fade progress (`0.0` = 100% `train_a`, `1.0` = 100% `train_b`).
    blend_t: f32,
    transition_active: bool,
    coastal_sdf_tex_id: u64,
    sdf_store: Arc<CoastalSdfStore>,
}

impl Default for OceanWavesPlugin {
    fn default() -> Self {
        let def_w = WindVector::default();
        let train = WaveTrainState::from_wind(def_w);
        Self {
            enabled: true,
            config_override: None,
            initialized_wind: false,
            train_a: train,
            train_b: train,
            blend_t: 0.0,
            transition_active: false,
            coastal_sdf_tex_id: alloc_coastal_sdf_tex_id(),
            sdf_store: Arc::new(CoastalSdfStore::default()),
        }
    }
}

impl OceanWavesPlugin {
    pub const ID: &'static str = "ocean_waves";

    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_config(mut self, config: OceanWavesConfig) -> Self {
        self.config_override = Some(config);
        self
    }

    fn effective_config<'a>(&'a self, input: &'a EarthInput) -> &'a OceanWavesConfig {
        self.config_override.as_ref().unwrap_or(&input.ocean_waves)
    }

    pub(crate) fn worker_sdf_handle(&self, input: &EarthInput) -> CoastalSdfWorkerHandle {
        let cfg = self.effective_config(input).clone();
        CoastalSdfWorkerHandle {
            enabled: self.enabled && cfg.enabled,
            allow_2d: false,
            config: cfg,
            tex_id: self.coastal_sdf_tex_id,
            store: Arc::clone(&self.sdf_store),
        }
    }

    #[inline]
    pub(crate) fn needs_coastal_sdf_refinement(&self) -> bool {
        self.sdf_store.refinement_pending()
    }

    fn altitude_visibility(alt_m: f64, map_2d_morph: f32) -> f32 {
        if map_2d_morph > 0.05 {
            return 0.0;
        }
        let alt = alt_m as f32;
        1.0 - smoothstep_f32(1_200_000.0, 3_200_000.0, alt)
    }

    fn target_wind(
        &self,
        cfg: &OceanWavesConfig,
        ctx_weather: Option<&crate::weather_api::WeatherSnapshot>,
    ) -> WindVector {
        if cfg.sync_with_weather {
            if let Some(ws) = ctx_weather {
                return ws.wind;
            }
        }
        WindVector::new(cfg.wind_speed_mps, cfg.wind_angle_deg)
    }

    /// Smoothly advances wave phase clocks and cross-fades toward `target` wind with zero phase spin.
    pub fn step_wind_state(
        &mut self,
        dt_s: f64,
        speed_mul: f32,
        transition_s: f32,
        target: WindVector,
    ) {
        let dt = dt_s.clamp(0.0, 0.15);
        let rate = speed_mul.max(0.05) as f64;
        let t_dir = {
            let rad = target.angle_deg.to_radians();
            [rad.sin(), rad.cos()]
        };
        let t_speed = target.speed_mps.clamp(0.2, 60.0);

        if !self.initialized_wind {
            let init = WaveTrainState {
                dir_en: t_dir,
                wind_speed_mps: t_speed,
                phase_time_s: 0.0,
            };
            self.train_a = init;
            self.train_b = init;
            self.blend_t = 0.0;
            self.transition_active = false;
            self.initialized_wind = true;
        }

        // Advance phase clocks continuously (wrap cleanly at 1 hour so f32 stays razor sharp).
        self.train_a.phase_time_s = (self.train_a.phase_time_s + dt * rate).rem_euclid(3_600.0);
        self.train_b.phase_time_s = (self.train_b.phase_time_s + dt * rate).rem_euclid(3_600.0);

        // Compare target against the currently active destination train.
        let dest = if self.transition_active {
            self.train_b
        } else {
            self.train_a
        };
        let dot_dir = (dest.dir_en[0] * t_dir[0] + dest.dir_en[1] * t_dir[1]).clamp(-1.0, 1.0);
        let ang_diff = dot_dir.acos();
        let speed_diff = (dest.wind_speed_mps - t_speed).abs();

        // Trigger a clean dual-state cross-fade when wind direction rotates > 2.5 deg or speed shifts > 0.6 m/s.
        if !self.transition_active && (ang_diff > 0.044 || speed_diff > 0.6) {
            self.train_b = WaveTrainState {
                dir_en: t_dir,
                wind_speed_mps: t_speed,
                phase_time_s: self.train_a.phase_time_s,
            };
            self.blend_t = 0.0;
            self.transition_active = true;
        } else if self.transition_active {
            // Smoothly update destination speed while cross-fading; if direction jumps again mid-fade,
            // commit current dominant state as train_a only once blend passes 0.5.
            let tau = transition_s.clamp(0.4, 20.0) as f64;
            self.blend_t = (self.blend_t as f64 + dt / tau).clamp(0.0, 1.0) as f32;
            if self.blend_t >= 1.0 - 1e-4 {
                self.train_a = self.train_b;
                self.blend_t = 0.0;
                self.transition_active = false;
            } else if ang_diff > 0.25 && self.blend_t > 0.55 {
                self.train_a = self.train_b;
                self.train_b = WaveTrainState {
                    dir_en: t_dir,
                    wind_speed_mps: t_speed,
                    phase_time_s: self.train_a.phase_time_s,
                };
                self.blend_t = 0.0;
            }
        }
    }

    /// Returns `(weight_a, weight_b)` smoothstep blend weights for the dual wave trains.
    #[inline]
    pub fn current_train_weights(&self) -> (f32, f32) {
        if !self.transition_active {
            (1.0, 0.0)
        } else {
            let b = smoothstep_f32(0.0, 1.0, self.blend_t);
            (1.0 - b, b)
        }
    }

    fn is_currently_active(&self, ctx: &EarthPluginFrameContext<'_>) -> bool {
        let cfg = self.effective_config(ctx.input);
        self.enabled
            && cfg.enabled
            && ctx.input.layers.terrain
            && Self::altitude_visibility(ctx.altitude_m, ctx.low_level.map_2d_morph) > 0.01
    }
}

impl EarthPlugin for OceanWavesPlugin {
    fn id(&self) -> &'static str {
        Self::ID
    }

    fn hooks(&self) -> EarthPluginHooks {
        EarthPluginHooks::TICK | EarthPluginHooks::WORLD_BUILD | EarthPluginHooks::OCEAN
    }

    fn is_enabled(&self) -> bool {
        self.enabled
    }

    fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    fn wants_animation_tick(&self, ctx: &EarthPluginFrameContext<'_>) -> bool {
        self.is_currently_active(ctx)
    }

    fn on_tick(&mut self, dt_s: f64, ctx: &EarthPluginFrameContext<'_>) -> bool {
        if !self.is_currently_active(ctx) {
            return false;
        }
        let cfg = self.effective_config(ctx.input).clone();
        let target = self.target_wind(&cfg, ctx.weather_snapshot.as_ref());
        self.step_wind_state(dt_s, cfg.speed, cfg.wind_transition_s, target);
        true
    }

    fn on_world_build(&mut self, ctx: &mut EarthWorldBuildContext<'_>) {
        // In the standard worker pipeline (`RetainedTerrainBuilder::build_frame_with_idle`),
        // coastal SDF generation runs outside all plugin locks right before `run_world_build`
        // so the main UI thread never blocks on the plugin mutex.
        if ctx.coastal_sdf_handled_off_thread {
            return;
        }
        let handle = self.worker_sdf_handle(ctx.input);
        if !handle.enabled {
            return;
        }
        let owned_idx = ctx
            .imagery_snapshot
            .map(|s| Arc::new(IndexedTileImagery::from_snapshot(s)));
        let mut local_state = CoastalSdfWorkerState::default();
        update_coastal_sdf_off_thread(
            &handle,
            &mut local_state,
            ctx.input,
            ctx.low_level,
            1.0,
            ctx.ground_snapshot,
            owned_idx.as_ref(),
        );
    }

    fn on_ocean_surface(
        &mut self,
        ctx: &mut EarthOceanContext<'_>,
    ) -> Option<RetainedOceanSurface> {
        let cfg = self.effective_config(ctx.input).clone();
        if !self.enabled || !cfg.enabled || !ctx.input.layers.terrain {
            return None;
        }

        let alt_m = ctx.input.camera.altitude_m().max(2.0);
        let alt_fade = Self::altitude_visibility(alt_m, ctx.low_level.map_2d_morph);
        if alt_fade <= 0.01 {
            return None;
        }

        let target = self.target_wind(&cfg, ctx.weather_snapshot.as_ref());
        if !self.initialized_wind {
            self.step_wind_state(0.0, cfg.speed, cfg.wind_transition_s, target);
        }

        let focus = Geodetic::new(
            ctx.input.camera.focus.lat_deg.clamp(-84.5, 84.5),
            wrap_longitude(ctx.input.camera.focus.lon_deg),
            0.0,
        );
        let flat_t = ctx
            .low_level
            .local_25d_blend
            .max(ctx.low_level.map_2d_morph)
            .clamp(0.0, 1.0) as f64;
        let morph = crate::geodesy::stabilized_surface_morph(
            ctx.input.camera.focus,
            flat_t,
            ctx.low_level.map_2d_morph as f64,
            ctx.input.tile_projection,
        );
        // Quantize ocean RTE origin to ~0.05 deg cells (~5.5 km) while passing exact conformal world
        // Mercator coordinates so GPU wave phases & noise never jump across origin cells or zoom.
        let q_lat = (focus.lat_deg * 20.0).round() / 20.0;
        let q_lon = wrap_longitude((focus.lon_deg * 20.0).round() / 20.0);
        let (origin_ecef, frame) =
            crate::geodesy::project_morphed_point_and_frame(q_lat, q_lon, 0.0, morph);
        let q_lat_rad = q_lat.clamp(-84.9, 84.9).to_radians();
        let q_lon_rad = q_lon.to_radians();
        let wx_origin_m = wgs84::A * q_lon_rad;
        let wy_origin_m = wgs84::A * (std::f64::consts::FRAC_PI_4 + q_lat_rad * 0.5).tan().ln();
        let cos_focus = morph.focus.lat_deg.to_radians().cos().abs().max(0.25);
        let cos_scale_25d = cos_focus + (1.0 - cos_focus) * morph.map_2d_morph.clamp(0.0, 1.0);
        let cos_lat = q_lat_rad.cos().abs().max(0.20);
        let east_scale = ((1.0 - flat_t) * cos_lat + flat_t * cos_scale_25d) as f32;

        let dist_to_focus = ctx.input.camera.eye_distance_m().max(alt_m);
        let shoaling_range_m = cfg.shoaling_range_m.clamp(40.0, 2_000.0);
        let (_c_lat, _c_lon, mut sdf_half_span_m) =
            quantized_coastal_sdf_region(focus, dist_to_focus);

        // Strictly O(1) main-thread read of the latest worker-published coastal SDF snapshot.
        // Rasterization & EDT never run on the UI thread.
        let mut coastal_sdf = None;
        let mut sdf_center_en_m = [0.0f32, 0.0f32];

        if cfg.coastal_shoaling && alt_m < 45_000.0 {
            if let Some(snap) = self.sdf_store.snapshot() {
                let dist_m = geo_distance_approx_m(snap.center_geo, (focus.lat_deg, focus.lon_deg));
                if dist_m <= (snap.half_span_m as f64) * 2.5 {
                    if snap.has_water {
                        let (c_lat, c_lon) = snap.center_geo;
                        let (c_world, _) = crate::geodesy::project_morphed_point_and_frame(
                            c_lat, c_lon, 0.0, morph,
                        );
                        let rel_c = c_world.sub(origin_ecef);
                        let mut rel_e = rel_c.dot(frame.east);
                        if crate::geodesy::is_canonical_2d_morph(morph.map_2d_morph) {
                            let world_circ = 2.0 * std::f64::consts::PI * wgs84::A;
                            rel_e -= (rel_e / world_circ).round() * world_circ;
                        }
                        sdf_center_en_m = [rel_e as f32, rel_c.dot(frame.north) as f32];
                        sdf_half_span_m = snap.half_span_m;
                        coastal_sdf = snap.tex.clone();
                    } else if dist_m <= (snap.half_span_m as f64) * 0.85
                        && sample_land_mask_at(focus.lat_deg, focus.lon_deg) >= 0.92
                    {
                        // Worker SDF + global landmass mask verified genuinely inland dry terrain.
                        return None;
                    }
                }
            }
        }

        if coastal_sdf.is_none() {
            // Fast O(1) 5-point inland rejection check when coastal SDF is off or warming up.
            // Check the lock-free embedded land mask first before touching any shared snapshot.
            let span_deg = ((dist_to_focus * 2.5) / wgs84::A)
                .to_degrees()
                .clamp(0.28, 8.0);
            let probe_pts = [
                (focus.lat_deg, focus.lon_deg),
                ((focus.lat_deg + span_deg).clamp(-84.9, 84.9), focus.lon_deg),
                ((focus.lat_deg - span_deg).clamp(-84.9, 84.9), focus.lon_deg),
                (
                    focus.lat_deg,
                    wrap_longitude(focus.lon_deg + span_deg / cos_lat),
                ),
                (
                    focus.lat_deg,
                    wrap_longitude(focus.lon_deg - span_deg / cos_lat),
                ),
            ];
            let mut any_sea = probe_pts
                .iter()
                .any(|&(la, lo)| sample_land_mask_at(la, lo) < 0.92);
            if !any_sea {
                if let Some(img_idx) = self.sdf_store.imagery_index() {
                    let elev_snap = ctx
                        .ground_snapshot
                        .and_then(|l| l.read().ok().map(|g| Arc::clone(&*g)));
                    let elev_ref = elev_snap.as_deref();
                    any_sea = probe_pts.iter().any(|&(la, lo)| {
                        let gx = tile_grid_x(lo);
                        let gy = tile_grid_y(img_idx.projection, la);
                        let elev = elev_ref
                            .map(|s| s.sample_elevation_at_grid_m(gx, gy))
                            .unwrap_or(0.0);
                        classify_non_land_water_indexed(la, lo, gx, gy, elev, Some(&img_idx)) > 0.08
                    });
                }
            }
            if !any_sea {
                return None;
            }
        }

        let (wa, wb) = self.current_train_weights();
        Some(RetainedOceanSurface {
            enabled: true,
            origin_ecef: [origin_ecef.x, origin_ecef.y, origin_ecef.z],
            basis_east: [
                frame.east.x as f32,
                frame.east.y as f32,
                frame.east.z as f32,
            ],
            basis_north: [
                frame.north.x as f32,
                frame.north.y as f32,
                frame.north.z as f32,
            ],
            basis_up: [frame.up.x as f32, frame.up.y as f32, frame.up.z as f32],
            train_a: RetainedOceanWaveTrain {
                dir_en: self.train_a.dir_en,
                wind_speed_mps: self.train_a.wind_speed_mps,
                phase_time_s: self.train_a.phase_time_s as f32,
                weight: wa,
            },
            train_b: RetainedOceanWaveTrain {
                dir_en: self.train_b.dir_en,
                wind_speed_mps: self.train_b.wind_speed_mps,
                phase_time_s: self.train_b.phase_time_s as f32,
                weight: wb,
            },
            wave_strength: cfg.wave_strength,
            wave_scale: cfg.wave_scale,
            glint_intensity: cfg.glint_intensity,
            opacity: cfg.opacity.clamp(0.05, 1.0),
            alt_fade,
            coastal_shoaling: cfg.coastal_shoaling && coastal_sdf.is_some(),
            shoaling_range_m,
            sdf_half_span_m,
            sdf_center_en_m,
            coastal_sdf,
            world_origin_merc_m: [wx_origin_m, wy_origin_m],
            origin_lat_rad: q_lat_rad as f32,
            east_scale,
        })
    }

    fn as_any(&self) -> Option<&dyn Any> {
        Some(self)
    }

    fn as_any_mut(&mut self) -> Option<&mut dyn Any> {
        Some(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geodesy::EarthCamera;
    use crate::scene::{EarthInput, SurfaceMode};
    use crate::TileElevation;

    fn solid_tex(id: u64, revision: u64, rgba: [u8; 4]) -> Arc<RetainedTileTexture> {
        Arc::new(RetainedTileTexture {
            id,
            revision,
            width: 4,
            height: 4,
            rgba8: Arc::new(rgba.repeat(16)),
        })
    }

    fn coastal_input(lat: f64, lon: f64, alt_m: f64) -> EarthInput {
        let mut input = EarthInput::default();
        input.surface_mode = SurfaceMode::QuadtreeLod;
        input.camera = EarthCamera {
            focus: Geodetic::new(lat, lon, 0.0),
            eye_offset_m: [0.0, 0.0, alt_m],
            ..Default::default()
        };
        input.ocean_waves = OceanWavesConfig::enabled().with_coastal_shoaling(true);
        input
    }

    #[test]
    fn indexed_imagery_and_elevation_match_linear_scan_across_zoom_hierarchy() {
        for projection in [TileProjection::WebMercator, TileProjection::Geographic4326] {
            let root = TileKey::new(0, 0, 0);
            let z2 = TileKey::new(2, 0, 1);
            let z5 = TileKey::new(5, 5, 12);
            let z8_antimeridian = TileKey::new(8, 255, 110);

            let mut tiles = vec![
                (root, solid_tex(1, 1, [10, 20, 30, 255])),
                (z2, solid_tex(2, 1, [40, 50, 60, 255])),
                (z5, solid_tex(3, 1, [70, 80, 90, 255])),
                (z8_antimeridian, solid_tex(4, 1, [100, 110, 120, 255])),
            ];
            tiles.sort_by_key(|(k, _)| (std::cmp::Reverse(k.level), k.x, k.y));

            let linear_snap = LoadedTileImagerySnapshot {
                projection,
                tiles: tiles.clone(),
            };
            let indexed = IndexedTileImagery::from_tiles(projection, tiles);

            let elev_patches = vec![
                (
                    root,
                    11u64,
                    Arc::new(TileElevation {
                        width: 2,
                        height: 2,
                        heights_m: vec![10.0; 4],
                    }),
                ),
                (
                    z5,
                    22u64,
                    Arc::new(TileElevation {
                        width: 2,
                        height: 2,
                        heights_m: vec![250.0; 4],
                    }),
                ),
            ];
            let ground = GroundElevSnapshot::from_patches(projection, elev_patches);

            for i in 0..100 {
                let lat = -80.0 + (i as f64) * 1.6;
                let lon = -179.8 + ((i * 37) % 360) as f64;
                let expected = linear_snap.sample_rgba(lat, lon);
                let actual = indexed.sample_rgba(lat, lon);
                assert_eq!(
                    actual, expected,
                    "indexed imagery mismatch for {:?} at ({lat}, {lon})",
                    projection
                );
                let gx = tile_grid_x(lon);
                let gy = tile_grid_y(projection, lat);
                assert_eq!(indexed.sample_rgba_at_grid(gx, gy), expected);

                let elev = ground.sample_elevation_m(lat, lon);
                assert_eq!(elev, ground.sample_elevation_at_grid_m(gx, gy));
                // Inside z5, finer 250m elevation must win over root 10m.
                if actual == Some([70, 80, 90, 255]) {
                    assert!(
                        (elev - 250.0).abs() < 1e-3,
                        "finer elevation tile must override ancestor, got {elev}"
                    );
                } else {
                    assert!((elev - 10.0).abs() < 1e-3);
                }
            }
        }
    }

    #[test]
    fn coastal_sdf_bbox_hash_skips_unchanged_and_non_intersecting_tiles() {
        let plugin = OceanWavesPlugin::new();
        let input = coastal_input(37.77, -122.65, 2_200.0);
        let ll = input.low_level_state();
        let handle = plugin.worker_sdf_handle(&input);
        let mut state = CoastalSdfWorkerState::default();

        // Tile intersecting San Francisco Bay (z=8, x=40, y=98) vs distant tile in Europe (z=8, x=132, y=88).
        let sf_tile = TileKey::new(8, 40, 98);
        let distant_tile = TileKey::new(8, 132, 88);
        let ground = GroundElevSnapshot::default();

        let img1 = Arc::new(IndexedTileImagery::from_tiles(
            TileProjection::WebMercator,
            vec![(sf_tile, solid_tex(100, 1, [20, 60, 110, 255]))],
        ));
        assert!(
            update_coastal_sdf_off_thread(
                &handle,
                &mut state,
                &input,
                ll,
                0.0,
                Some(&ground),
                Some(&img1),
            ),
            "initial build must generate 128x128 coastal SDF"
        );
        let snap1 = handle.store.snapshot().expect("initial sdf");
        assert_eq!(snap1.resolution, COASTAL_SDF_RES);
        let rev1 = snap1.tex.as_ref().expect("water tex").revision;

        // Adding an unrelated distant tile outside the SDF bbox must NOT rebuild the SDF.
        let mut tiles2 = vec![
            (sf_tile, solid_tex(100, 1, [20, 60, 110, 255])),
            (distant_tile, solid_tex(200, 7, [150, 130, 90, 255])),
        ];
        tiles2.sort_by_key(|(k, _)| (std::cmp::Reverse(k.level), k.x, k.y));
        let img2 = Arc::new(IndexedTileImagery::from_tiles(
            TileProjection::WebMercator,
            tiles2,
        ));
        assert!(
            !update_coastal_sdf_off_thread(
                &handle,
                &mut state,
                &input,
                ll,
                0.0,
                Some(&ground),
                Some(&img2),
            ),
            "non-intersecting tile changes must hit coastal SDF bbox cache"
        );
        assert_eq!(
            handle
                .store
                .snapshot()
                .unwrap()
                .tex
                .as_ref()
                .unwrap()
                .revision,
            rev1
        );

        // Updating the intersecting tile's revision MUST invalidate the bbox hash and rebuild.
        let img3 = Arc::new(IndexedTileImagery::from_tiles(
            TileProjection::WebMercator,
            vec![(sf_tile, solid_tex(100, 2, [20, 60, 110, 255]))],
        ));
        assert!(
            update_coastal_sdf_off_thread(
                &handle,
                &mut state,
                &input,
                ll,
                0.0,
                Some(&ground),
                Some(&img3),
            ),
            "intersecting tile revision bump must rebuild coastal SDF"
        );
        let rev3 = handle
            .store
            .snapshot()
            .unwrap()
            .tex
            .as_ref()
            .unwrap()
            .revision;
        assert!(rev3 > rev1);
    }

    #[test]
    fn coastal_sdf_motion_throttling_builds_draft_and_refines_on_settle() {
        let plugin = OceanWavesPlugin::new();
        let input0 = coastal_input(37.77, -122.65, 2_200.0);
        let handle = plugin.worker_sdf_handle(&input0);
        let mut state = CoastalSdfWorkerState::default();
        let ground = GroundElevSnapshot::default();
        let empty_img = Arc::new(IndexedTileImagery::from_tiles(
            TileProjection::WebMercator,
            Vec::new(),
        ));

        // 1. Cold start produces full 128x128 immediately.
        assert!(update_coastal_sdf_off_thread(
            &handle,
            &mut state,
            &input0,
            input0.low_level_state(),
            0.0,
            Some(&ground),
            Some(&empty_img),
        ));
        assert_eq!(handle.store.snapshot().unwrap().resolution, COASTAL_SDF_RES);
        assert!(!handle.store.refinement_pending());

        // 2. Second immediate camera move crossing cell while still inside coverage of prev SDF
        //    is throttled (< 180ms cooldown) and marks refinement_pending.
        let input_near = coastal_input(37.785, -122.65, 2_200.0);
        let rebuilt_near = update_coastal_sdf_off_thread(
            &handle,
            &mut state,
            &input_near,
            input_near.low_level_state(),
            0.0,
            Some(&ground),
            Some(&empty_img),
        );
        assert!(
            !rebuilt_near,
            "nearby motion within cooldown must throttle SDF rebuild"
        );
        assert!(handle.store.refinement_pending());

        // 3. Rapidly panning out of cached SDF coverage during continuous motion builds fast 64x64 draft.
        let input_far = coastal_input(37.90, -122.85, 2_200.0);
        assert!(update_coastal_sdf_off_thread(
            &handle,
            &mut state,
            &input_far,
            input_far.low_level_state(),
            0.0,
            Some(&ground),
            Some(&empty_img),
        ));
        let draft = handle.store.snapshot().unwrap();
        assert_eq!(draft.resolution, COASTAL_SDF_DRAFT_RES);
        assert!(handle.store.refinement_pending());

        // 4. Settling (idle_factor > 0.0) refines the 64x64 draft back to full 128x128 cleanly.
        assert!(update_coastal_sdf_off_thread(
            &handle,
            &mut state,
            &input_far,
            input_far.low_level_state(),
            0.5,
            Some(&ground),
            Some(&empty_img),
        ));
        let refined = handle.store.snapshot().unwrap();
        assert_eq!(refined.resolution, COASTAL_SDF_RES);
        assert!(!handle.store.refinement_pending());
    }

    #[test]
    fn coastal_sdf_zoom_hysteresis_eliminates_tier_oscillation() {
        // Start in Tier 0 (1024 m); crossing nominal 1600 m midpoint up to 1750 m must stay in Tier 0.
        let (t0, s0) = select_coastal_sdf_span_tier(1_200.0, None);
        assert_eq!((t0, s0), (0, 1_024.0));
        let (t_hold_up, _) = select_coastal_sdf_span_tier(1_750.0, Some(t0));
        assert_eq!(t_hold_up, 0, "1.28x hysteresis band must hold Tier 0");

        // Crossing above 1600 * 1.132 = 1811 m promotes cleanly to Tier 1 (2560 m).
        let (t1, s1) = select_coastal_sdf_span_tier(1_900.0, Some(t0));
        assert_eq!((t1, s1), (1, 2_560.0));

        // Zooming back to 1500 m (below nominal 1600 m, above 1600 / 1.132 = 1413 m) holds Tier 1.
        let (t_hold_dn, _) = select_coastal_sdf_span_tier(1_500.0, Some(t1));
        assert_eq!(t_hold_dn, 1, "1.28x hysteresis band must hold Tier 1");

        // Zooming below 1400 m cleanly demotes back to Tier 0.
        let (t0_back, _) = select_coastal_sdf_span_tier(1_380.0, Some(t1));
        assert_eq!(t0_back, 0);
    }

    #[test]
    fn coastal_cliff_detector_requires_heightmap_and_detects_steep_sea_cliffs() {
        // Synthetic ocean-to-cliff heightmap: west half = sea (0 m), east half = 65 m cliff!
        // Place camera over open Pacific / Marin Headlands area (lat=37.82, lon=-122.52).
        let lat = 37.82;
        let lon = -122.52;
        let mut input_on = coastal_input(lat, lon, 900.0);
        input_on.elevation_enabled = true;
        let mut input_off = input_on.clone();
        input_off.elevation_enabled = false;

        // Build a synthetic tile at z=12 covering (lat, lon) with steep east cliff + west water.
        let gx = tile_grid_x(lon);
        let gy = tile_grid_y(TileProjection::WebMercator, lat);
        let z = 12u8;
        let n = 1u32 << z;
        let tx = (gx * n as f64).floor() as u32;
        let ty = (gy * n as f64).floor() as u32;
        let key = TileKey::new(z, tx, ty);

        // Build a 256x256 tile (matching Terrarium DEM): left half water (blue), right half tan rock + 75 m cliff.
        let w = 256usize;
        let mut rgba = vec![0u8; w * w * 4];
        let mut heights = vec![0.0f32; w * w];
        for r in 0..w {
            for c in 0..w {
                let idx = r * w + c;
                if c < w / 2 {
                    rgba[idx * 4..idx * 4 + 4].copy_from_slice(&[18, 52, 96, 255]);
                    heights[idx] = -5.0;
                } else {
                    rgba[idx * 4..idx * 4 + 4].copy_from_slice(&[135, 118, 92, 255]);
                    heights[idx] = 75.0;
                }
            }
        }
        let tile_tex = Arc::new(RetainedTileTexture {
            id: 9001,
            revision: 1,
            width: w as u32,
            height: w as u32,
            rgba8: Arc::new(rgba),
        });
        let img = Arc::new(IndexedTileImagery::from_tiles(
            TileProjection::WebMercator,
            vec![(key, tile_tex)],
        ));
        let elev = Arc::new(TileElevation {
            width: w as u32,
            height: w as u32,
            heights_m: heights,
        });
        let ground =
            GroundElevSnapshot::from_patches(TileProjection::WebMercator, vec![(key, 4242, elev)]);

        let b = tile_bounds_mercator(key);
        let mid_lat = (b.lat0 + b.lat1) * 0.5;
        let mid_lon = (b.lon0 + b.lon1) * 0.5;
        input_on.camera.focus = Geodetic::new(mid_lat, mid_lon, 0.0);
        input_off.camera.focus = input_on.camera.focus;

        let plugin = OceanWavesPlugin::new();
        let handle = plugin.worker_sdf_handle(&input_on);
        let mut state = CoastalSdfWorkerState::default();

        // 1. With heightmap OFF -> strictly zero cliff emitters & zero relief.
        assert!(update_coastal_sdf_off_thread(
            &handle,
            &mut state,
            &input_off,
            input_off.low_level_state(),
            1.0,
            Some(&ground),
            Some(&img),
        ));
        let snap_off = handle.store.snapshot().unwrap();
        let relief_off = snap_off.relief.as_ref().unwrap();
        assert!(
            relief_off.cliff_emitters.is_empty(),
            "heightmap OFF must yield zero cliff splash emitters"
        );
        assert!(relief_off.relief_rgba8.iter().all(|&b| b == 0));

        // 2. With heightmap ON -> detects Poisson-spaced cliff emitters along the sea-cliff interface!
        assert!(update_coastal_sdf_off_thread(
            &handle,
            &mut state,
            &input_on,
            input_on.low_level_state(),
            1.0,
            Some(&ground),
            Some(&img),
        ));
        let snap_on = handle.store.snapshot().unwrap();
        let relief_on = snap_on.relief.as_ref().unwrap();
        assert!(
            !relief_on.cliff_emitters.is_empty(),
            "expected cliff emitters along 75 m vertical sea cliff"
        );
        assert!(relief_on.cliff_emitters.len() <= MAX_CLIFF_SPLASH_EMITTERS);
        assert!(
            relief_on
                .cliff_emitters
                .iter()
                .all(|e| e.cliff_height_m >= 8.0 && e.steepness > 0.2),
            "all cliff emitters must satisfy height/steepness thresholds"
        );
    }
}
