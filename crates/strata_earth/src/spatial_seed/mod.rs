//! General-purpose world-locked deterministic geospatial grids, seamless 3D ECEF coherent
//! noise, cross-cell blue-noise scatter, and stateless time-parameterized motion evaluators.
//!
//! Every helper in this module is a pure deterministic function of world coordinates, seeds,
//! and simulation time — independent of camera position, zoom history, or despawn/respawn order.

mod grid_scatter;
mod motion;
#[cfg(test)]
mod tests;

use crate::geodesy::{clamp_latitude, geodetic_to_ecef, wgs84, wrap_longitude, Geodetic};

pub use self::grid_scatter::{
    scatter_cell_points, scatter_points_in_bounds, scatter_points_in_radius, GeoCellGrid,
    GeoCellId, GeoScatterConfig, GeoScatterSample,
};
pub use self::motion::{
    evaluate_closed_loop_pose, evaluate_corridor_loop_pose, evaluate_linear_drift_pose,
    evaluate_polyline_motion_pose, ClosedLoopMotionConfig, CorridorMotionConfig, GeoPose,
};

pub(super) const MEAN_WGS84_RADIUS_M: f64 = (2.0 * wgs84::A + wgs84::B) / 3.0;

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
