use std::f64::consts::PI;

use crate::geodesy::{clamp_latitude, geodetic_distance_m, wrap_longitude, Geodetic};
use crate::scene::PatchBounds;

use super::{
    geo_fbm_noise, hash_geo_seed, seed_unit_f64, splitmix64, MEAN_WGS84_RADIUS_M,
};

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
