use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use crate::geodesy::wgs84;
use crate::plugins::{sample_land_mask_at, IndexedTileImagery, LoadedTileImagerySnapshot};
use crate::surface_field::{compute_surface_edt, SurfaceEdtOutput};

static NEXT_COASTAL_SDF_TEX_ID: AtomicU64 = AtomicU64::new(0xE47A_1000);
pub(crate) const COASTAL_SDF_RES: u32 = 256;
pub(super) const COASTAL_SDF_DRAFT_RES: u32 = 128;
/// World-locked coastal SDF half-span tiers (metres). At 256x256, Tier 0 yields 8 m/texel.
pub const COASTAL_SDF_SPAN_TIERS_M: [f32; 4] = [1_024.0, 2_560.0, 6_144.0, 16_384.0];
pub(super) const COASTAL_SDF_TIER_MIDPOINTS_M: [f64; 3] = [1_600.0, 4_000.0, 10_240.0];
/// 1.132 up / (1 / 1.132) down = 1.281x deadband preventing zoom-boundary oscillation.
pub(super) const COASTAL_SDF_HYSTERESIS_FACTOR: f64 = 1.132;
/// Maximum number of Poisson-spaced coastal cliff wave-impact emitters extracted per SDF frame.
pub const MAX_CLIFF_SPLASH_EMITTERS: usize = 256;
pub(super) const COASTAL_SDF_MOTION_COOLDOWN: Duration = Duration::from_millis(180);
pub(super) const COASTAL_SDF_MOTION_WINDOW: Duration = Duration::from_millis(220);

pub(super) fn alloc_coastal_sdf_tex_id() -> u64 {
    NEXT_COASTAL_SDF_TEX_ID.fetch_add(1, Ordering::Relaxed)
}

#[inline]
pub(super) fn smoothstep_f32(edge0: f32, edge1: f32, x: f32) -> f32 {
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

pub(super) fn encode_edt_to_rgba8(edt: &SurfaceEdtOutput, shoaling_range_m: f32) -> Vec<u8> {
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
