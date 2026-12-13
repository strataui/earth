//! General-purpose world-locked deterministic geospatial grids, seamless 3D ECEF coherent
//! noise, cross-cell blue-noise scatter, and stateless time-parameterized motion evaluators.
//!
//! Every helper in this module is a pure deterministic function of world coordinates, seeds,
//! and simulation time — independent of camera position, zoom history, or despawn/respawn order.

use std::f64::consts::PI;

use crate::geodesy::{
    clamp_latitude, geodetic_bearing_deg, geodetic_delta_enu_m, geodetic_distance_m,
    geodetic_to_ecef, heading_deg_from_enu, offset_geodetic_enu_m, wgs84, wrap_longitude, Geodetic,
};
use crate::scene::PatchBounds;

const MEAN_WGS84_RADIUS_M: f64 = (2.0 * wgs84::A + wgs84::B) / 3.0;

// ---------------------------------------------------------------------------
// 1. Deterministic hashing & unit-range mapping
// ---------------------------------------------------------------------------

/// SplitMix64 bijective 64-bit mixing function for deterministic procedural seeding.
#[inline]
pub fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Combines a `world_seed`, cell coordinates `(row, col)`, and `salt` into a well-distributed 64-bit seed.
#[inline]
pub fn hash_geo_seed(world_seed: u64, row: i64, col: u64, salt: u64) -> u64 {
    let mut h = splitmix64(world_seed ^ 0xA076_1D64_78BD_642F);
    h = splitmix64(h ^ (row as u64).wrapping_mul(0xE703_7ED1_A0B4_28DB));
    h = splitmix64(h ^ col.wrapping_mul(0x8EBC_6AF0_9C88_C6E3));
    splitmix64(h ^ salt.wrapping_mul(0x5899_65CC_7537_4CC3))
}

/// Maps a 64-bit seed uniformly into `[0.0, 1.0)` with full 53-bit `f64` mantissa precision.
#[inline]
pub fn seed_unit_f64(seed: u64) -> f64 {
    ((seed >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

/// Maps a 64-bit seed uniformly into `[min, max)`.
#[inline]
pub fn seed_range_f64(seed: u64, min: f64, max: f64) -> f64 {
    min + (max - min) * seed_unit_f64(seed)
}

// ---------------------------------------------------------------------------
// 2. Seamless 3D ECEF coherent gradient & fBm noise (zero seams worldwide)
// ---------------------------------------------------------------------------

#[inline]
fn quintic_fade(t: f64) -> f64 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline]
fn lattice_grad_dot(ix: i64, iy: i64, iz: i64, seed: u64, dx: f64, dy: f64, dz: f64) -> f64 {
    let mut h = splitmix64(seed ^ (ix as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    h = splitmix64(h ^ (iy as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
    h = splitmix64(h ^ (iz as u64).wrapping_mul(0x94D0_49BB_1331_11EB));
    // 12 canonical Perlin cube-edge gradient directions (isotropic, zero trig drift).
    match (h % 12) as u8 {
        0 => dx + dy,
        1 => -dx + dy,
        2 => dx - dy,
        3 => -dx - dy,
        4 => dx + dz,
        5 => -dx + dz,
        6 => dx - dz,
        7 => -dx - dz,
        8 => dy + dz,
        9 => -dy + dz,
        10 => dy - dz,
        _ => -dy - dz,
    }
}

fn gradient_noise_3d(x: f64, y: f64, z: f64, seed: u64) -> f64 {
    let ix = x.floor() as i64;
    let iy = y.floor() as i64;
    let iz = z.floor() as i64;
    let fx = x - ix as f64;
    let fy = y - iy as f64;
    let fz = z - iz as f64;

    let u = quintic_fade(fx);
    let v = quintic_fade(fy);
    let w = quintic_fade(fz);

    let n000 = lattice_grad_dot(ix, iy, iz, seed, fx, fy, fz);
    let n100 = lattice_grad_dot(ix + 1, iy, iz, seed, fx - 1.0, fy, fz);
    let n010 = lattice_grad_dot(ix, iy + 1, iz, seed, fx, fy - 1.0, fz);
    let n110 = lattice_grad_dot(ix + 1, iy + 1, iz, seed, fx - 1.0, fy - 1.0, fz);
    let n001 = lattice_grad_dot(ix, iy, iz + 1, seed, fx, fy, fz - 1.0);
    let n101 = lattice_grad_dot(ix + 1, iy, iz + 1, seed, fx - 1.0, fy, fz - 1.0);
    let n011 = lattice_grad_dot(ix, iy + 1, iz + 1, seed, fx, fy - 1.0, fz - 1.0);
    let n111 = lattice_grad_dot(ix + 1, iy + 1, iz + 1, seed, fx - 1.0, fy - 1.0, fz - 1.0);

    let nx00 = n000 + u * (n100 - n000);
    let nx10 = n010 + u * (n110 - n010);
    let nx01 = n001 + u * (n101 - n001);
    let nx11 = n011 + u * (n111 - n011);

    let nxy0 = nx00 + v * (nx10 - nx00);
    let nxy1 = nx01 + v * (nx11 - nx01);

    // 12-edge 3D gradient noise amplitude is bounded by ~0.866; normalize to [-1, 1].
    ((nxy0 + w * (nxy1 - nxy0)) * 1.154_700_538).clamp(-1.0, 1.0)
}

/// Evaluates seamless 3D ECEF gradient noise in `[-1.0, 1.0]` at `(lat_deg, lon_deg)`.
///
/// Because noise is sampled on the WGS84 surface in 3D Cartesian ECEF metres divided by
/// `wavelength_m`, it has uniform metric scale everywhere on Earth with zero seams at the
/// `±180°` antimeridian or near the poles.
pub fn geo_gradient_noise(lat_deg: f64, lon_deg: f64, wavelength_m: f64, seed: u64) -> f32 {
    let wl = wavelength_m.max(1.0);
    let p = geodetic_to_ecef(Geodetic::new(
        clamp_latitude(lat_deg),
        wrap_longitude(lon_deg),
        0.0,
    ));
    gradient_noise_3d(p.x / wl, p.y / wl, p.z / wl, seed) as f32
}

/// Evaluates seamless multi-octave fractional Brownian motion (fBm) noise normalized to `[0.0, 1.0]`
/// on the WGS84 surface in 3D ECEF space (lacunarity `2.0`, persistence `0.5`, `1..=8` octaves).
pub fn geo_fbm_noise(
    lat_deg: f64,
    lon_deg: f64,
    wavelength_m: f64,
    octaves: u32,
    seed: u64,
) -> f32 {
    let oct_count = octaves.clamp(1, 8);
    let base_wl = wavelength_m.max(1.0);
    let p = geodetic_to_ecef(Geodetic::new(
        clamp_latitude(lat_deg),
        wrap_longitude(lon_deg),
        0.0,
    ));
    let mut amp = 1.0f64;
    let mut freq = 1.0 / base_wl;
    let mut sum = 0.0f64;
    let mut norm = 0.0f64;
    for oct in 0..oct_count {
        let oct_seed = splitmix64(seed ^ (oct as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        sum += amp * gradient_noise_3d(p.x * freq, p.y * freq, p.z * freq, oct_seed);
        norm += amp;
        amp *= 0.5;
        freq *= 2.0;
    }
    ((sum / norm.max(1e-12)) * 0.5 + 0.5).clamp(0.0, 1.0) as f32
}

// ---------------------------------------------------------------------------
// 3. World-locked equal-metric latitude-band geodetic cell grid
// ---------------------------------------------------------------------------

/// Canonical world-locked identifier of a single equal-metric latitude-band cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GeoCellId {
    /// Latitude band index (`floor(lat_deg / dlat_deg)`).
    pub row: i64,
    /// Longitude column index in `0..cols_in_row(row)`, wrapping seamlessly across `±180°`.
    pub col: u64,
}

/// World-locked equal-metric latitude-band geodetic grid (`cell_size_m x ~cell_size_m`).
///
/// Every latitude row subdivides `360°` into an exact integer number of columns scaled by
/// `cos(row_center_lat)`, maintaining uniform metric area worldwide with zero seams across
/// the `±180°` antimeridian and complete independence from camera zoom or pan history.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GeoCellGrid {
    cell_size_m: f64,
    dlat_deg: f64,
}

impl GeoCellGrid {
    /// Creates a world-locked grid whose cells have approximate side length `cell_size_m` (`>= 1.0`).
    pub fn new(cell_size_m: f64) -> Self {
        let size = cell_size_m.max(1.0);
        let dlat_deg = (size / MEAN_WGS84_RADIUS_M).to_degrees().max(1e-7);
        Self {
            cell_size_m: size,
            dlat_deg,
        }
    }

    /// Configured nominal cell side length in metres.
    #[inline]
    pub fn cell_size_m(&self) -> f64 {
        self.cell_size_m
    }

    /// Number of longitudinal columns wrapping `360°` along `row`.
    #[inline]
    pub fn cols_in_row(&self, row: i64) -> u64 {
        let lat_center = ((row as f64) + 0.5) * self.dlat_deg;
        let cos_lat = lat_center.clamp(-89.5, 89.5).to_radians().cos().abs();
        let circumference_m = 2.0 * PI * MEAN_WGS84_RADIUS_M * cos_lat;
        (circumference_m / self.cell_size_m).round().max(1.0) as u64
    }

    /// Returns the canonical [`GeoCellId`] containing `(lat_deg, lon_deg)`.
    pub fn cell_at(&self, lat_deg: f64, lon_deg: f64) -> GeoCellId {
        let lat = clamp_latitude(lat_deg).clamp(-89.5, 89.5);
        let lon = wrap_longitude(lon_deg);
        let row = (lat / self.dlat_deg).floor() as i64;
        let cols = self.cols_in_row(row);
        let dlon_deg = 360.0 / (cols as f64);
        let raw_col = ((lon + 180.0) / dlon_deg).floor() as i64;
        let col = raw_col.rem_euclid(cols as i64) as u64;
        GeoCellId { row, col }
    }

    /// Returns the exact geodetic [`PatchBounds`] covered by `cell`.
    pub fn cell_bounds(&self, cell: GeoCellId) -> PatchBounds {
        let lat0 = ((cell.row as f64) * self.dlat_deg).clamp(-89.9, 89.9);
        let lat1 = (((cell.row + 1) as f64) * self.dlat_deg).clamp(-89.9, 89.9);
        let cols = self.cols_in_row(cell.row);
        let col = cell.col % cols;
        let dlon_deg = 360.0 / (cols as f64);
        let lon0 = -180.0 + (col as f64) * dlon_deg;
        let lon1 = -180.0 + ((col + 1) as f64) * dlon_deg;
        PatchBounds {
            lat0,
            lat1,
            lon0,
            lon1,
        }
    }

    /// Returns the geodetic center of `cell` at `height_m = 0.0`.
    pub fn cell_center(&self, cell: GeoCellId) -> Geodetic {
        let b = self.cell_bounds(cell);
        Geodetic::new(
            0.5 * (b.lat0 + b.lat1),
            wrap_longitude(0.5 * (b.lon0 + b.lon1)),
            0.0,
        )
    }

    /// Deterministically derives a 64-bit seed unique to `(world_seed, cell)`.
    #[inline]
    pub fn cell_seed(&self, world_seed: u64, cell: GeoCellId) -> u64 {
        hash_geo_seed(world_seed, cell.row, cell.col, 0x4345_4C4C)
    }

    /// Enumerates every [`GeoCellId`] intersecting the horizontal circle of radius `radius_m`
    /// centered at `(center_lat, center_lon)` (antimeridian-safe, deterministic sorted order).
    pub fn cells_in_radius(
        &self,
        center_lat: f64,
        center_lon: f64,
        radius_m: f64,
    ) -> Vec<GeoCellId> {
        if !center_lat.is_finite()
            || !center_lon.is_finite()
            || !radius_m.is_finite()
            || radius_m <= 0.0
        {
            return Vec::new();
        }
        let c_lat = clamp_latitude(center_lat).clamp(-89.5, 89.5);
        let c_lon = wrap_longitude(center_lon);
        let dlat_r_deg = (radius_m / MEAN_WGS84_RADIUS_M).to_degrees();
        let lat_min = (c_lat - dlat_r_deg).clamp(-89.5, 89.5);
        let lat_max = (c_lat + dlat_r_deg).clamp(-89.5, 89.5);
        let row_min = (lat_min / self.dlat_deg).floor() as i64;
        let row_max = (lat_max / self.dlat_deg).floor() as i64;

        let mut out = Vec::new();
        for row in row_min..=row_max {
            let lat0 = ((row as f64) * self.dlat_deg).clamp(-89.9, 89.9);
            let lat1 = (((row + 1) as f64) * self.dlat_deg).clamp(-89.9, 89.9);
            let closest_lat = c_lat.clamp(lat0, lat1);
            let dy_m = (closest_lat - c_lat).abs().to_radians() * MEAN_WGS84_RADIUS_M;
            if dy_m > radius_m + 1.0 {
                continue;
            }
            let cols = self.cols_in_row(row);
            let dlon_deg = 360.0 / (cols as f64);
            let min_cos = lat0
                .to_radians()
                .cos()
                .abs()
                .min(lat1.to_radians().cos().abs())
                .max(1e-4);
            let max_dx_m = (radius_m * radius_m - dy_m * dy_m).max(0.0).sqrt();
            let dlon_span_deg = (max_dx_m / (MEAN_WGS84_RADIUS_M * min_cos)).to_degrees();

            if dlon_span_deg >= 180.0 || cols <= 2 {
                for col in 0..cols {
                    out.push(GeoCellId { row, col });
                }
            } else {
                let c_shifted = c_lon + 180.0;
                let col_lo = ((c_shifted - dlon_span_deg) / dlon_deg).floor() as i64;
                let col_hi = ((c_shifted + dlon_span_deg) / dlon_deg).floor() as i64;
                let span_count = (col_hi - col_lo + 1).min(cols as i64);
                let mut row_cols = Vec::with_capacity(span_count as usize);
                for raw in col_lo..(col_lo + span_count) {
                    let col = raw.rem_euclid(cols as i64) as u64;
                    row_cols.push(col);
                }
                row_cols.sort_unstable();
                row_cols.dedup();
                for col in row_cols {
                    out.push(GeoCellId { row, col });
                }
            }
        }
        out
    }

    /// Enumerates every [`GeoCellId`] intersecting `bounds` (supports antimeridian-crossing
    /// ranges where `bounds.lon0 > bounds.lon1`, deterministic sorted order).
    pub fn cells_in_bounds(&self, bounds: PatchBounds) -> Vec<GeoCellId> {
        let lat_lo = bounds.lat0.min(bounds.lat1).clamp(-89.5, 89.5);
        let lat_hi = bounds.lat0.max(bounds.lat1).clamp(-89.5, 89.5);
        let row_min = (lat_lo / self.dlat_deg).floor() as i64;
        let row_max = (lat_hi / self.dlat_deg).floor() as i64;

        let lon0 = wrap_longitude(bounds.lon0);
        let lon1 = wrap_longitude(bounds.lon1);
        let full_lon = (bounds.lon1 - bounds.lon0).abs() >= 359.999;

        let mut out = Vec::new();
        for row in row_min..=row_max {
            let cols = self.cols_in_row(row);
            let dlon_deg = 360.0 / (cols as f64);
            if full_lon || cols == 1 {
                for col in 0..cols {
                    out.push(GeoCellId { row, col });
                }
                continue;
            }
            let ranges: &[(f64, f64)] = if lon0 <= lon1 {
                &[(lon0, lon1)]
            } else {
                &[(lon0, 180.0), (-180.0, lon1)]
            };
            let mut row_cols = Vec::new();
            for &(a, b) in ranges {
                let c0 = (((a + 180.0) / dlon_deg).floor() as i64).clamp(0, cols as i64 - 1);
                let c1 = (((b + 180.0) / dlon_deg).floor() as i64).clamp(0, cols as i64 - 1);
                for c in c0..=c1 {
                    row_cols.push(c as u64);
                }
            }
            row_cols.sort_unstable();
            row_cols.dedup();
            for col in row_cols {
                out.push(GeoCellId { row, col });
            }
        }
        out
    }
}

// ---------------------------------------------------------------------------
// 4. Stratified cross-cell blue-noise scatter with coherent density modulation
// ---------------------------------------------------------------------------

/// Configuration for deterministic world-locked stratified point scatter.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GeoScatterConfig {
    /// Global deterministic seed.
    pub world_seed: u64,
    /// Nominal side length of each [`GeoCellGrid`] cell in metres.
    pub cell_size_m: f64,
    /// Stratified sub-grid count per axis inside each cell (`1..=8`, yielding up to `subdivisions^2` slots).
    pub subdivisions: u32,
    /// Guaranteed minimum pairwise surface separation in metres (enforced globally across all
    /// adjacent cells via deterministic sub-cell border insets whenever `min_spacing_m <= sub_cell_size`).
    pub min_spacing_m: f64,
    /// Jitter factor in `[0.0, 1.0]` within the border-inset sub-cell interior (`0.0` = centered, `1.0` = full range).
    pub jitter: f64,
    /// Wavelength in metres of macro 3D ECEF fBm density noise (`<= 0.0` disables noise gating).
    pub density_noise_wavelength_m: f64,
    /// Octave count (`1..=8`) for macro density fBm noise.
    pub density_octaves: u32,
    /// Minimum macro density noise value in `[0.0, 1.0]` required for a slot to emit a sample.
    pub density_threshold: f32,
    /// Per-slot deterministic acceptance probability in `[0.0, 1.0]`.
    pub spawn_probability: f64,
}

impl Default for GeoScatterConfig {
    fn default() -> Self {
        Self {
            world_seed: 0x57A7_A001,
            cell_size_m: 400.0,
            subdivisions: 1,
            min_spacing_m: 120.0,
            jitter: 0.80,
            density_noise_wavelength_m: 2_500.0,
            density_octaves: 3,
            density_threshold: 0.35,
            spawn_probability: 1.0,
        }
    }
}

/// A single world-locked, deterministically seeded scatter sample.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GeoScatterSample {
    /// Globally unique deterministic identifier derived from `(world_seed, cell, slot)`.
    pub id: u64,
    /// Deterministic per-sample 64-bit seed for choosing attributes, phase, scale, or motion parameters.
    pub seed: u64,
    /// Owning world-locked cell.
    pub cell: GeoCellId,
    /// Sub-cell slot index within `cell`.
    pub slot: u32,
    /// Deterministic geodetic anchor position (`height_m = 0.0`).
    pub position: Geodetic,
    /// Macro density noise value in `[0.0, 1.0]` evaluated at `position`.
    pub noise_value: f32,
}

/// Generates all deterministic, well-spaced [`GeoScatterSample`]s inside a single `cell`.
///
/// Each cell is evaluated in strict `O(subdivisions^2)` with zero neighbor lookups while still
/// guaranteeing pairwise separation `>= cfg.min_spacing_m` across adjacent cell and latitude-band
/// boundaries whenever `cfg.min_spacing_m <= cell_size_m`.
pub fn scatter_cell_points(
    grid: &GeoCellGrid,
    cell: GeoCellId,
    cfg: &GeoScatterConfig,
) -> Vec<GeoScatterSample> {
    let bounds = grid.cell_bounds(cell);
    let lat_span_deg = (bounds.lat1 - bounds.lat0).max(1e-9);
    let lon_span_deg = (bounds.lon1 - bounds.lon0).max(1e-9);
    let poleward_lat = bounds.lat0.abs().max(bounds.lat1.abs()).clamp(0.0, 89.5);
    let cos_poleward = poleward_lat.to_radians().cos().abs().max(1e-4);

    let cell_h_m = lat_span_deg.to_radians() * MEAN_WGS84_RADIUS_M;
    let cell_w_min_m = lon_span_deg.to_radians() * MEAN_WGS84_RADIUS_M * cos_poleward;
    let min_spacing = cfg.min_spacing_m.max(0.0);

    // Ensure effective subdivisions respect `min_spacing_m` so cross-border separation holds strictly.
    let requested_sub = cfg.subdivisions.clamp(1, 8);
    let eff_sub = if min_spacing > 1e-6 {
        let max_by_h = (cell_h_m / (min_spacing * 1.005)).floor().max(1.0) as u32;
        let max_by_w = (cell_w_min_m / (min_spacing * 1.005)).floor().max(1.0) as u32;
        requested_sub.min(max_by_h).min(max_by_w).max(1)
    } else {
        requested_sub
    };

    let sub_lat_deg = lat_span_deg / (eff_sub as f64);
    let sub_lon_deg = lon_span_deg / (eff_sub as f64);
    let sub_h_m = cell_h_m / (eff_sub as f64);
    let sub_w_min_m = cell_w_min_m / (eff_sub as f64);

    // Half-spacing inset on EVERY side guarantees >= min_spacing_m across any shared border.
    let safe_half_spacing = min_spacing * 0.5025;
    let inset_frac_lat = (safe_half_spacing / sub_h_m.max(1e-6)).clamp(0.0, 0.5);
    let inset_frac_lon = (safe_half_spacing / sub_w_min_m.max(1e-6)).clamp(0.0, 0.5);

    let jitter = cfg.jitter.clamp(0.0, 1.0);
    let jitter_half_lat = (0.5 - inset_frac_lat).max(0.0) * jitter;
    let jitter_half_lon = (0.5 - inset_frac_lon).max(0.0) * jitter;

    let spawn_prob = cfg.spawn_probability.clamp(0.0, 1.0);
    let use_noise = cfg.density_noise_wavelength_m > 0.0;
    let noise_seed = splitmix64(cfg.world_seed ^ 0x4E4F_4953_4530_3031);

    let mut out = Vec::with_capacity((eff_sub * eff_sub) as usize);
    for sy in 0..eff_sub {
        for sx in 0..eff_sub {
            let slot = sy * eff_sub + sx;
            let base_seed = hash_geo_seed(cfg.world_seed, cell.row, cell.col, slot as u64 + 1);
            let accept_u = seed_unit_f64(splitmix64(base_seed ^ 0x1111_2222_3333_4444));
            if accept_u >= spawn_prob {
                continue;
            }
            let u_lon = seed_unit_f64(splitmix64(base_seed ^ 0x5555_6666_7777_8888));
            let u_lat = seed_unit_f64(splitmix64(base_seed ^ 0x9999_AAAA_BBBB_CCCC));
            let frac_lon = 0.5 + (u_lon * 2.0 - 1.0) * jitter_half_lon;
            let frac_lat = 0.5 + (u_lat * 2.0 - 1.0) * jitter_half_lat;

            let lat_deg = bounds.lat0 + (sy as f64 + frac_lat) * sub_lat_deg;
            let lon_deg = wrap_longitude(bounds.lon0 + (sx as f64 + frac_lon) * sub_lon_deg);

            let noise_value = if use_noise {
                geo_fbm_noise(
                    lat_deg,
                    lon_deg,
                    cfg.density_noise_wavelength_m,
                    cfg.density_octaves,
                    noise_seed,
                )
            } else {
                1.0
            };
            if use_noise && noise_value < cfg.density_threshold {
                continue;
            }

            let id = splitmix64(base_seed ^ 0xD1B5_4A32_D192_ED03);
            let item_seed = splitmix64(base_seed ^ 0x94D0_49BB_1331_11EB);
            out.push(GeoScatterSample {
                id,
                seed: item_seed,
                cell,
                slot,
                position: Geodetic::new(lat_deg, lon_deg, 0.0),
                noise_value,
            });
        }
    }
    out
}

/// Generates all world-locked [`GeoScatterSample`]s within `radius_m` of `(center_lat, center_lon)`.
pub fn scatter_points_in_radius(
    center_lat: f64,
    center_lon: f64,
    radius_m: f64,
    cfg: &GeoScatterConfig,
) -> Vec<GeoScatterSample> {
    if radius_m <= 0.0 {
        return Vec::new();
    }
    let grid = GeoCellGrid::new(cfg.cell_size_m);
    let center = Geodetic::new(clamp_latitude(center_lat), wrap_longitude(center_lon), 0.0);
    let cells = grid.cells_in_radius(center.lat_deg, center.lon_deg, radius_m);
    let mut out = Vec::new();
    for cell in cells {
        for sample in scatter_cell_points(&grid, cell, cfg) {
            if geodetic_distance_m(center, sample.position) <= radius_m {
                out.push(sample);
            }
        }
    }
    out
}

/// Generates all world-locked [`GeoScatterSample`]s inside `bounds`.
pub fn scatter_points_in_bounds(
    bounds: PatchBounds,
    cfg: &GeoScatterConfig,
) -> Vec<GeoScatterSample> {
    let grid = GeoCellGrid::new(cfg.cell_size_m);
    let cells = grid.cells_in_bounds(bounds);
    let lat_lo = bounds.lat0.min(bounds.lat1);
    let lat_hi = bounds.lat0.max(bounds.lat1);
    let lon0 = wrap_longitude(bounds.lon0);
    let lon1 = wrap_longitude(bounds.lon1);
    let full_lon = (bounds.lon1 - bounds.lon0).abs() >= 359.999;

    let mut out = Vec::new();
    for cell in cells {
        for sample in scatter_cell_points(&grid, cell, cfg) {
            let lat = sample.position.lat_deg;
            let lon = sample.position.lon_deg;
            if lat < lat_lo || lat > lat_hi {
                continue;
            }
            let lon_ok = full_lon
                || if lon0 <= lon1 {
                    lon >= lon0 && lon <= lon1
                } else {
                    lon >= lon0 || lon <= lon1
                };
            if lon_ok {
                out.push(sample);
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// 5. Stateless deterministic time-propagated geodetic motion evaluators
// ---------------------------------------------------------------------------

/// Evaluated instantaneous geodetic position, compass heading, and speed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GeoPose {
    /// Instantaneous geodetic position.
    pub position: Geodetic,
    /// Compass heading in degrees `[0.0, 360.0)` clockwise from true North.
    pub heading_deg: f64,
    /// Instantaneous horizontal ground speed in metres per second.
    pub speed_mps: f64,
}

/// Parameters for [`evaluate_closed_loop_pose`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClosedLoopMotionConfig {
    /// Strict maximum radial excursion in metres from `anchor` (guaranteed for all `sim_time_s`).
    pub max_radius_m: f64,
    /// Minimum ellipse minor/major aspect ratio in `[0.15, 1.0]`.
    pub min_aspect_ratio: f64,
    /// Nominal travel speed along the loop in metres per second.
    pub speed_mps: f64,
    /// Optional 2nd-harmonic shape perturbation in `[0.0, 0.25]` for organic non-circular paths.
    pub harmonic_perturbation: f64,
}

impl Default for ClosedLoopMotionConfig {
    fn default() -> Self {
        Self {
            max_radius_m: 40.0,
            min_aspect_ratio: 0.45,
            speed_mps: 2.5,
            harmonic_perturbation: 0.12,
        }
    }
}

/// Evaluates a smooth, organic closed-loop pose strictly bounded inside `cfg.max_radius_m`
/// of `anchor` as a pure deterministic function of `(seed, anchor, sim_time_s)`.
///
/// Because excursion is mathematically bounded by `cfg.max_radius_m`, placing `anchor` at
/// `distance_to_land_m >= min_clearance_m + cfg.max_radius_m` guarantees the trajectory never
/// enters land for any `sim_time_s`.
pub fn evaluate_closed_loop_pose(
    seed: u64,
    anchor: Geodetic,
    sim_time_s: f64,
    cfg: &ClosedLoopMotionConfig,
) -> GeoPose {
    let max_r = cfg.max_radius_m.max(0.0);
    let orient_rad = seed_range_f64(splitmix64(seed ^ 0x01A2_B3C4), 0.0, 2.0 * PI);
    if max_r < 1e-6 {
        return GeoPose {
            position: anchor,
            heading_deg: orient_rad.to_degrees().rem_euclid(360.0),
            speed_mps: 0.0,
        };
    }

    let min_aspect = cfg.min_aspect_ratio.clamp(0.15, 1.0);
    let aspect = seed_range_f64(splitmix64(seed ^ 0x1234_5678), min_aspect, 1.0);
    let dir = if (splitmix64(seed ^ 0x8765_4321) & 1) == 0 {
        1.0
    } else {
        -1.0
    };
    let phase0 = seed_range_f64(splitmix64(seed ^ 0xCAFE_BABE), 0.0, 2.0 * PI);
    let harm_cap = cfg.harmonic_perturbation.clamp(0.0, 0.25);
    let harm_amp = harm_cap * seed_range_f64(splitmix64(seed ^ 0xDEAD_BEEF), 0.35, 1.0);
    let harm_phase = seed_range_f64(splitmix64(seed ^ 0xFACE_FEED), 0.0, 2.0 * PI);

    // `a * (1 + harm_amp) == max_r` and `b <= a`, so `hypot(u, v) <= max_r` holds strictly.
    let a = max_r / (1.0 + harm_amp);
    let b = a * aspect;
    let mean_r = (0.5 * (a * a + b * b)).sqrt().max(1e-6);
    let omega = dir * cfg.speed_mps.max(0.0) / mean_r;
    let phi = (phase0 + omega * sim_time_s).rem_euclid(2.0 * PI);
    let phi2 = (2.0 * phi + harm_phase).rem_euclid(2.0 * PI);

    let (sin_p, cos_p) = phi.sin_cos();
    let (sin_2, cos_2) = phi2.sin_cos();

    let u = a * (cos_p + harm_amp * cos_2);
    let v = b * (sin_p + harm_amp * sin_2);

    // Analytical tangent derivatives (exact heading even when `speed_mps == 0.0`).
    let du_dphi = a * (-sin_p - 2.0 * harm_amp * sin_2);
    let dv_dphi = b * (cos_p + 2.0 * harm_amp * cos_2);
    let du_dt = du_dphi * omega;
    let dv_dt = dv_dphi * omega;

    let (sin_o, cos_o) = orient_rad.sin_cos();
    let east_m = u * cos_o - v * sin_o;
    let north_m = u * sin_o + v * cos_o;

    let tan_u = du_dphi * dir;
    let tan_v = dv_dphi * dir;
    let te = tan_u * cos_o - tan_v * sin_o;
    let tn = tan_u * sin_o + tan_v * cos_o;

    GeoPose {
        position: offset_geodetic_enu_m(anchor, east_m, north_m, 0.0),
        heading_deg: heading_deg_from_enu(te, tn),
        speed_mps: du_dt.hypot(dv_dt),
    }
}

/// Parameters for [`evaluate_corridor_loop_pose`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CorridorMotionConfig {
    /// Half-length of the rounded corridor along `tangent_en` in metres.
    pub half_length_m: f64,
    /// Half-width of the rounded corridor perpendicular to `tangent_en` in metres.
    pub half_width_m: f64,
    /// Constant travel speed in metres per second along both straightaways and U-turns.
    pub speed_mps: f64,
}

impl Default for CorridorMotionConfig {
    fn default() -> Self {
        Self {
            half_length_m: 120.0,
            half_width_m: 15.0,
            speed_mps: 3.0,
        }
    }
}

/// Evaluates a smooth constant-speed rounded-corridor (stadium) loop aligned with `tangent_en`
/// as a pure deterministic function of `(seed, anchor, tangent_en, sim_time_s)`.
///
/// Maximum excursion along `tangent_en` is strictly `<= cfg.half_length_m`, and perpendicular
/// excursion is strictly `<= cfg.half_width_m`, preserving land clearance when aligned with
/// [`crate::surface_field::SurfaceProximitySample::contour_tangent_en`].
pub fn evaluate_corridor_loop_pose(
    seed: u64,
    anchor: Geodetic,
    tangent_en: [f32; 2],
    sim_time_s: f64,
    cfg: &CorridorMotionConfig,
) -> GeoPose {
    let t_len = (tangent_en[0] as f64).hypot(tangent_en[1] as f64);
    let (te_axis, tn_axis) = if t_len > 1e-4 {
        (tangent_en[0] as f64 / t_len, tangent_en[1] as f64 / t_len)
    } else {
        let ang = seed_range_f64(splitmix64(seed ^ 0x3141_5926), 0.0, 2.0 * PI);
        (ang.sin(), ang.cos())
    };
    let (ne_axis, nn_axis) = (-tn_axis, te_axis);

    let half_len = cfg.half_length_m.max(0.0);
    let r = cfg.half_width_m.max(0.5).min(half_len.max(0.5));
    let straight = 2.0 * (half_len - r).max(0.0);
    let arc_len = PI * r;
    let perimeter = (2.0 * straight + 2.0 * arc_len).max(1e-6);

    let dir = if (splitmix64(seed ^ 0x2718_2818) & 1) == 0 {
        1.0
    } else {
        -1.0
    };
    let phase0 = seed_unit_f64(splitmix64(seed ^ 0x1618_0339));
    let speed = cfg.speed_mps.max(0.0);
    let s = (phase0 * perimeter + dir * speed * sim_time_s).rem_euclid(perimeter);
    let half_s = straight * 0.5;

    let (u, v, mut du, mut dv) = if s < straight {
        (-half_s + s, r, 1.0, 0.0)
    } else if s < straight + arc_len {
        let ds = s - straight;
        let a = PI * 0.5 - ds / r;
        let (sa, ca) = a.sin_cos();
        (half_s + r * ca, r * sa, sa, -ca)
    } else if s < 2.0 * straight + arc_len {
        let ds = s - straight - arc_len;
        (half_s - ds, -r, -1.0, 0.0)
    } else {
        let ds = s - 2.0 * straight - arc_len;
        let a = -PI * 0.5 - ds / r;
        let (sa, ca) = a.sin_cos();
        (-half_s + r * ca, r * sa, sa, -ca)
    };

    if dir < 0.0 {
        du = -du;
        dv = -dv;
    }

    let east_m = u * te_axis + v * ne_axis;
    let north_m = u * tn_axis + v * nn_axis;
    let dir_e = du * te_axis + dv * ne_axis;
    let dir_n = du * tn_axis + dv * nn_axis;

    GeoPose {
        position: offset_geodetic_enu_m(anchor, east_m, north_m, 0.0),
        heading_deg: heading_deg_from_enu(dir_e, dir_n),
        speed_mps: speed,
    }
}

/// Evaluates an arc-length-parameterized pose along `waypoints` at `sim_time_s` with constant
/// `speed_mps` and normalized initial phase `phase_offset` (`0.0..1.0`).
///
/// When `closed` is `true`, wraps continuously from the last waypoint back to the first;
/// when `closed` is `false`, reverses smoothly back and forth (ping-pong) along the polyline.
pub fn evaluate_polyline_motion_pose(
    waypoints: &[Geodetic],
    closed: bool,
    sim_time_s: f64,
    speed_mps: f64,
    phase_offset: f64,
) -> Option<GeoPose> {
    if waypoints.is_empty() {
        return None;
    }
    if waypoints.len() == 1 {
        return Some(GeoPose {
            position: waypoints[0],
            heading_deg: 0.0,
            speed_mps: 0.0,
        });
    }

    let seg_count = if closed {
        waypoints.len()
    } else {
        waypoints.len() - 1
    };
    let mut cum = Vec::with_capacity(seg_count + 1);
    cum.push(0.0f64);
    let mut total_len = 0.0f64;
    for i in 0..seg_count {
        let a = waypoints[i];
        let b = waypoints[(i + 1) % waypoints.len()];
        total_len += geodetic_distance_m(a, b);
        cum.push(total_len);
    }
    if total_len < 1e-6 {
        return Some(GeoPose {
            position: waypoints[0],
            heading_deg: 0.0,
            speed_mps: 0.0,
        });
    }

    let speed = speed_mps.max(0.0);
    let (s, forward) = if closed {
        (
            (phase_offset * total_len + speed * sim_time_s).rem_euclid(total_len),
            true,
        )
    } else {
        let cycle = 2.0 * total_len;
        let u = (phase_offset * cycle + speed * sim_time_s).rem_euclid(cycle);
        if u <= total_len {
            (u, true)
        } else {
            (cycle - u, false)
        }
    };

    // Binary search for segment `idx` such that `cum[idx] <= s <= cum[idx + 1]`.
    let idx = match cum.binary_search_by(|v| v.total_cmp(&s)) {
        Ok(i) => i.min(seg_count - 1),
        Err(i) => i.saturating_sub(1).min(seg_count - 1),
    };
    let seg_start = cum[idx];
    let seg_len = (cum[idx + 1] - seg_start).max(1e-9);
    let t = ((s - seg_start) / seg_len).clamp(0.0, 1.0);

    let p0 = waypoints[idx];
    let p1 = waypoints[(idx + 1) % waypoints.len()];
    let delta = geodetic_delta_enu_m(p0, p1);
    let pos = offset_geodetic_enu_m(p0, delta[0] * t, delta[1] * t, delta[2] * t);
    let raw_bearing = geodetic_bearing_deg(p0, p1);
    let heading_deg = if forward {
        raw_bearing
    } else {
        (raw_bearing + 180.0).rem_euclid(360.0)
    };

    Some(GeoPose {
        position: pos,
        heading_deg,
        speed_mps: speed,
    })
}

/// Evaluates constant-velocity straight-line geodetic drift from `anchor` along initial
/// `heading_deg` at `speed_mps` evaluated at `sim_time_s`.
pub fn evaluate_linear_drift_pose(
    anchor: Geodetic,
    heading_deg: f64,
    speed_mps: f64,
    sim_time_s: f64,
) -> GeoPose {
    let rad = heading_deg.to_radians();
    let (sh, ch) = rad.sin_cos();
    let dist = speed_mps * sim_time_s;
    let position = offset_geodetic_enu_m(anchor, dist * sh, dist * ch, 0.0);
    let resolved_heading = if dist.abs() > 10.0 {
        let ahead = offset_geodetic_enu_m(anchor, (dist + 1.0) * sh, (dist + 1.0) * ch, 0.0);
        geodetic_bearing_deg(position, ahead)
    } else {
        heading_deg.rem_euclid(360.0)
    };
    GeoPose {
        position,
        heading_deg: resolved_heading,
        speed_mps: speed_mps.abs(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cell_grid_is_antimeridian_safe_and_metric_uniform() {
        let grid = GeoCellGrid::new(500.0);
        // Antimeridian continuity: cells on both sides of +/-180 deg wrap cleanly.
        let near_east = grid.cell_at(20.0, 179.999);
        let near_west = grid.cell_at(20.0, -179.999);
        assert_eq!(near_east.row, near_west.row);
        let cols = grid.cols_in_row(near_east.row);
        assert_eq!((near_east.col + 1) % cols, near_west.col);

        let cells = grid.cells_in_radius(20.0, 179.999, 1_000.0);
        assert!(cells.contains(&near_east));
        assert!(cells.contains(&near_west));

        // Metric area consistency between Equator and 65 deg latitude.
        for lat in [0.0, 35.0, 65.0] {
            let c = grid.cell_at(lat, 10.0);
            let b = grid.cell_bounds(c);
            let sw = Geodetic::new(b.lat0, b.lon0, 0.0);
            let nw = Geodetic::new(b.lat1, b.lon0, 0.0);
            let se = Geodetic::new(b.lat0, b.lon1, 0.0);
            let h = geodetic_distance_m(sw, nw);
            let w = geodetic_distance_m(sw, se);
            assert!(
                (h - 500.0).abs() < 2.0,
                "cell height mismatch at lat {lat}: {h}"
            );
            assert!(
                (w - 500.0).abs() < 5.0,
                "cell width mismatch at lat {lat}: {w}"
            );
        }
    }

    #[test]
    fn ecef_noise_is_seamless_across_antimeridian_and_deterministic() {
        let a = geo_fbm_noise(30.0, 179.9999, 2_000.0, 4, 42);
        let b = geo_fbm_noise(30.0, -179.9999, 2_000.0, 4, 42);
        assert!((0.0..=1.0).contains(&a));
        assert!(
            (a - b).abs() < 0.01,
            "antimeridian seam detected in 3D ECEF fBm noise: {a} vs {b}"
        );
        assert_eq!(a, geo_fbm_noise(30.0, 179.9999, 2_000.0, 4, 42));
    }

    #[test]
    fn scatter_enforces_cross_cell_min_spacing_and_zoom_respawn_determinism() {
        let cfg = GeoScatterConfig {
            world_seed: 0x1357_2468,
            cell_size_m: 400.0,
            subdivisions: 2,
            min_spacing_m: 150.0,
            jitter: 0.9,
            density_noise_wavelength_m: 2_000.0,
            density_octaves: 3,
            density_threshold: 0.20,
            spawn_probability: 1.0,
        };
        let grid = GeoCellGrid::new(cfg.cell_size_m);
        let center_cell = grid.cell_at(48.5, 179.998);
        let mut all_samples = Vec::new();
        for dr in -2..=2 {
            let row = center_cell.row + dr;
            let cols = grid.cols_in_row(row);
            let base_col = grid
                .cell_at(grid.cell_center(GeoCellId { row, col: 0 }).lat_deg, 179.998)
                .col;
            for dc in -2i64..=2 {
                let col = (base_col as i64 + dc).rem_euclid(cols as i64) as u64;
                all_samples.extend(scatter_cell_points(&grid, GeoCellId { row, col }, &cfg));
            }
        }
        assert!(
            all_samples.len() >= 15,
            "expected populated scatter block, got {}",
            all_samples.len()
        );
        for i in 0..all_samples.len() {
            for j in (i + 1)..all_samples.len() {
                assert_ne!(all_samples[i].id, all_samples[j].id);
                let d = geodetic_distance_m(all_samples[i].position, all_samples[j].position);
                assert!(
                    d >= cfg.min_spacing_m - 1e-3,
                    "cross-cell minimum spacing violated: {d:.3} m < {} m",
                    cfg.min_spacing_m
                );
            }
        }

        // Zoom-out despawn / zoom-in respawn determinism from two different camera centers
        // overlapping a shared region at t = 1234.5 s:
        let motion_cfg = ClosedLoopMotionConfig::default();
        let view_a = scatter_points_in_radius(37.78, -122.42, 1_500.0, &cfg);
        let view_b = scatter_points_in_radius(37.784, -122.415, 1_500.0, &cfg);
        let mut shared_count = 0usize;
        for sa in &view_a {
            if let Some(sb) = view_b.iter().find(|s| s.id == sa.id) {
                shared_count += 1;
                assert_eq!(sa.position, sb.position);
                assert_eq!(sa.seed, sb.seed);
                let pa = evaluate_closed_loop_pose(sa.seed, sa.position, 1_234.5, &motion_cfg);
                let pb = evaluate_closed_loop_pose(sb.seed, sb.position, 1_234.5, &motion_cfg);
                assert_eq!(pa, pb);
            }
        }
        assert!(
            shared_count > 0,
            "overlapping camera radii must share deterministic IDs"
        );
    }

    #[test]
    fn closed_loop_pose_stays_bounded_and_heading_tracks_velocity() {
        let anchor = Geodetic::new(37.8, -122.4, 0.0);
        let cfg = ClosedLoopMotionConfig {
            max_radius_m: 45.0,
            min_aspect_ratio: 0.4,
            speed_mps: 3.0,
            harmonic_perturbation: 0.18,
        };
        for seed in [1u64, 42, 9_999, 0xDEAD_BEEF] {
            for step in 0..80 {
                let t = step as f64 * 2.5;
                let p0 = evaluate_closed_loop_pose(seed, anchor, t, &cfg);
                let p1 = evaluate_closed_loop_pose(seed, anchor, t + 0.05, &cfg);
                let radial = geodetic_distance_m(anchor, p0.position);
                assert!(
                    radial <= cfg.max_radius_m + 0.15,
                    "closed-loop excursion exceeded max_radius_m: {radial}"
                );
                let fd_bearing = geodetic_bearing_deg(p0.position, p1.position);
                let diff = ((p0.heading_deg - fd_bearing + 540.0).rem_euclid(360.0) - 180.0).abs();
                assert!(
                    diff < 3.5,
                    "analytical heading ({}) diverged from velocity bearing ({})",
                    p0.heading_deg,
                    fd_bearing
                );
            }
        }
    }

    #[test]
    fn corridor_loop_and_polyline_motion_are_continuous_and_bounded() {
        let anchor = Geodetic::new(36.0, -121.9, 0.0);
        let cfg = CorridorMotionConfig {
            half_length_m: 120.0,
            half_width_m: 14.0,
            speed_mps: 4.0,
        };
        // Corridor oriented Northeast (45 deg).
        let tangent = [
            std::f32::consts::FRAC_1_SQRT_2,
            std::f32::consts::FRAC_1_SQRT_2,
        ];
        for step in 0..100 {
            let t = step as f64 * 1.5;
            let p0 = evaluate_corridor_loop_pose(777, anchor, tangent, t, &cfg);
            let p1 = evaluate_corridor_loop_pose(777, anchor, tangent, t + 0.05, &cfg);
            let enu = geodetic_delta_enu_m(anchor, p0.position);
            let along = (enu[0] * tangent[0] as f64 + enu[1] * tangent[1] as f64).abs();
            let across = (-enu[0] * tangent[1] as f64 + enu[1] * tangent[0] as f64).abs();
            assert!(along <= cfg.half_length_m + 0.2, "corridor along={along}");
            assert!(across <= cfg.half_width_m + 0.2, "corridor across={across}");
            let fd_bearing = geodetic_bearing_deg(p0.position, p1.position);
            let diff = ((p0.heading_deg - fd_bearing + 540.0).rem_euclid(360.0) - 180.0).abs();
            assert!(
                diff < 4.0,
                "corridor heading mismatch: {} vs {}",
                p0.heading_deg,
                fd_bearing
            );
        }

        // Open ping-pong polyline motion reverses cleanly at endpoints.
        let pts = vec![
            anchor,
            offset_geodetic_enu_m(anchor, 0.0, 100.0, 0.0),
            offset_geodetic_enu_m(anchor, 0.0, 200.0, 0.0),
        ];
        let fwd = evaluate_polyline_motion_pose(&pts, false, 10.0, 5.0, 0.0).unwrap();
        let rev = evaluate_polyline_motion_pose(&pts, false, 50.0, 5.0, 0.0).unwrap();
        assert!((fwd.heading_deg - 0.0).abs() < 0.5);
        assert!((rev.heading_deg - 180.0).abs() < 0.5);

        // Linear drift deterministic check.
        let drift = evaluate_linear_drift_pose(anchor, 90.0, 5.0, 20.0);
        let d = geodetic_distance_m(anchor, drift.position);
        assert!((d - 100.0).abs() < 0.5);
        assert!((drift.heading_deg - 90.0).abs() < 0.2);
    }
}
