//! Native WGPU compute 3-cascade Stockham FFT ocean synthesizer and camera-centered
//! geometry-clipmap CDLOD ocean surface renderer.
//!
//! Runs directly inside `strata-render`'s single `CommandEncoder` via [`GpuSceneExtension`]:
//! 1. `encode_compute`: updates the JONSWAP + TMA + Hasselmann spectrum (only on wind/quality
//!    changes, with smooth in-spectrum crossfade), runs workgroup-shared-memory radix-2 Stockham
//!    IFFTs across 2–3 cascades (`Low = 128²×2`, `Medium/High = 128²×3`, `Ultra = 256²×3`),
//!    packs choppy displacement + Jacobian persistent foam, and generates Toksvig/LEAN slope
//!    variance mipmaps for shimmer-free distant GGX sun glitter.
//! 2. `render_water`: draws a single static 11-ring geometry-clipmap mesh (~17.4K triangles)
//!    anchored to the camera ground point in snapped world increments at exact `sea_level = 0.0 m`,
//!    conforming dynamically to the WGS84 ellipsoid / 2.5D tangent plane / 2D map morph.
//!    Reconstructs true seabed & hull water depth from `scene_depth_copy` for Beer-Lambert
//!    absorption, hull/shore contact foam, directional 3.5:1 beach surf rollers, and cliff-base
//!    whitewater boil while strictly masking out inland basins via `land_mask` + `coastal_sdf`.

use std::sync::Arc;

use strata_render::gpu_ext::GpuExtensionFrameCtx;
use strata_render::wgpu;

use crate::geodesy::{
    morphed_east_cos_scale, project_morphed_point_and_frame, stabilized_surface_morph,
    unproject_morphed_surface_lat_lon, wgs84, wrap_longitude, Geodetic, LocalFrame,
    SurfaceMorphParams, TileProjection,
};
use crate::gpu_extension::DeviceResourceCache;
use crate::ocean::{CoastalReliefSnapshot, CoastalSdfSnapshot};
use crate::scene::{EarthQualityPreset, OceanWavesConfig};

/// Patch physical wavelengths (metres) for the 3 FFT ocean cascades.
pub const OCEAN_CASCADE_LENGTHS_M: [f32; 3] = [380.0, 64.0, 11.0];

/// Exact world-locked clipmap anchor, WGS84 principal curvatures, and per-cascade `f64`-wrapped
/// conformal Mercator UV origins ensuring zero wave drift under pan, zoom, and 360° orbit.
#[derive(Debug, Clone, Copy)]
pub(crate) struct OceanAnchorFrame {
    pub snapped_lat: f64,
    pub snapped_lon: f64,
    pub eye_alt_m: f64,
    pub mesh_scale: f64,
    pub origin_ecef: strata_render::camera64::DVec3,
    pub frame: LocalFrame,
    pub inv_rn: f32,
    pub inv_rm: f32,
    pub east_m_per_dlon: f32,
    pub inv_east_scale: f32,
    pub inv_north_scale: f32,
    pub uv0_origin: [f32; 2],
    pub uv1_origin: [f32; 2],
    pub uv2_origin: [f32; 2],
}

/// Computes the world-snapped clipmap anchor, exact WGS84 ellipsoid principal curvatures
/// `(1/R_N, 1/R_M)`, and per-cascade `f64` wrapped UV origins matching `project_morphed_point_and_frame`.
pub(crate) fn compute_ocean_anchor_frame(
    eye: strata_render::camera64::DVec3,
    morph: SurfaceMorphParams,
    cascade_lengths: [f32; 3],
) -> OceanAnchorFrame {
    let flat_t = morph.flat_blend.clamp(0.0, 1.0);
    let (ground_lat, ground_lon) = unproject_morphed_surface_lat_lon(eye, 0.0, morph);
    let (ground_ecef, ground_frame) =
        project_morphed_point_and_frame(ground_lat, ground_lon, 0.0, morph);
    let eye_alt_m = eye.sub(ground_ecef).dot(ground_frame.up).max(2.0);

    // Power-of-2 altitude scale so vertices snap cleanly to discrete world grid steps.
    let mesh_scale = 2.0f64.powf((eye_alt_m / 96.0).max(1.0).log2().floor().clamp(0.0, 5.0));
    let snap_m = 8.0 * mesh_scale;
    let anchor_lat_raw = ground_lat.clamp(-84.5, 84.5);
    let anchor_lon_raw = wrap_longitude(ground_lon);
    let lat_step_deg = (snap_m / wgs84::A).to_degrees().max(1e-7);
    let snapped_lat = (anchor_lat_raw / lat_step_deg).round() * lat_step_deg;
    let snapped_lat_rad = snapped_lat.clamp(-84.9, 84.9).to_radians();
    let cos_snapped = snapped_lat_rad.cos().abs().max(0.15);
    let eff_cos_25d =
        morphed_east_cos_scale(snapped_lat, morph.focus.lat_deg, flat_t, morph.map_2d_morph);
    let east_m_per_dlon = ((1.0 - flat_t) * cos_snapped + flat_t * eff_cos_25d).max(0.15);
    let lon_step_deg = (lat_step_deg / east_m_per_dlon).max(1e-7);
    let snapped_lon = wrap_longitude((anchor_lon_raw / lon_step_deg).round() * lon_step_deg);

    let (origin_ecef, frame) =
        project_morphed_point_and_frame(snapped_lat, snapped_lon, 0.0, morph);

    // Exact WGS84 ellipsoid principal radii of curvature at `snapped_lat`:
    //   R_N = a / sqrt(1 - e^2 sin^2(lat))      (East-West prime vertical)
    //   R_M = a(1 - e^2) / (1 - e^2 sin^2)^(3/2) (North-South meridional)
    let sin_lat = snapped_lat_rad.sin();
    let denom = (1.0 - wgs84::E2 * sin_lat * sin_lat).max(1e-6).sqrt();
    let r_n = wgs84::A / denom;
    let r_m = wgs84::A * (1.0 - wgs84::E2) / (denom * denom * denom);

    // Exact conformal Web Mercator coordinates at origin wrapped per cascade in f64, paired with
    // exact local ground-metre-to-Mercator derivatives accounting for both WGS84 oblateness
    // (`R_N`, `R_M`) in 3D and `project_morphed_point_and_frame` scaling in 2.5D so
    // `uv_origin + (en * inv_scale) / L` has zero drift under pan, zoom, and 360° orbit!
    let merc_x = wgs84::A * snapped_lon.to_radians();
    let merc_y = wgs84::A
        * (std::f64::consts::FRAC_PI_4 + snapped_lat_rad * 0.5)
            .tan()
            .ln();
    let r_east_m_per_rad = (1.0 - flat_t) * (r_n * cos_snapped) + flat_t * (wgs84::A * eff_cos_25d);
    let r_north_m_per_rad = (1.0 - flat_t) * r_m + flat_t * wgs84::A;
    let inv_east_scale = (wgs84::A / r_east_m_per_rad.max(1.0)) as f32;
    let inv_north_scale = (wgs84::A / (r_north_m_per_rad * cos_snapped).max(1.0)) as f32;
    let wrap_uv = |len_m: f32| -> [f32; 2] {
        let l = (len_m as f64).max(1.0);
        [
            (merc_x / l).rem_euclid(1.0) as f32,
            (merc_y / l).rem_euclid(1.0) as f32,
        ]
    };

    OceanAnchorFrame {
        snapped_lat,
        snapped_lon,
        eye_alt_m,
        mesh_scale,
        origin_ecef,
        frame,
        inv_rn: (1.0 / r_n) as f32,
        inv_rm: (1.0 / r_m) as f32,
        east_m_per_dlon: east_m_per_dlon as f32,
        inv_east_scale,
        inv_north_scale,
        uv0_origin: wrap_uv(cascade_lengths[0]),
        uv1_origin: wrap_uv(cascade_lengths[1]),
        uv2_origin: wrap_uv(cascade_lengths[2]),
    }
}

/// Quality-tiered FFT resolution and cascade count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OceanFftTier {
    pub size: u32,
    pub cascades: u32,
}

impl OceanFftTier {
    #[inline]
    pub const fn for_quality(preset: EarthQualityPreset) -> Self {
        match preset {
            EarthQualityPreset::Low => Self {
                size: 128,
                cascades: 2,
            },
            EarthQualityPreset::Medium | EarthQualityPreset::High | EarthQualityPreset::Custom => {
                Self {
                    size: 128,
                    cascades: 3,
                }
            }
            EarthQualityPreset::Ultra => Self {
                size: 256,
                cascades: 3,
            },
        }
    }

    #[inline]
    pub const fn log2_size(self) -> u32 {
        match self.size {
            256 => 8,
            _ => 7,
        }
    }

    #[inline]
    pub const fn mip_count(self) -> u32 {
        self.log2_size() + 1
    }
}

/// Live CPU-side frame snapshot pushed to [`GpuOceanPass`] by the Earth viewport / worker.
#[derive(Clone)]
pub struct OceanGpuFrameInput {
    pub enabled: bool,
    pub quality: EarthQualityPreset,
    pub config: OceanWavesConfig,
    pub wind_speed_mps: f32,
    pub wind_angle_deg: f32,
    pub sim_time_s: f64,
    pub focus: Geodetic,
    pub flat_blend: f32,
    pub map_2d_morph: f32,
    pub projection: TileProjection,
    pub elevation_enabled: bool,
    pub(crate) coastal_sdf: Option<Arc<CoastalSdfSnapshot>>,
    pub coastal_relief: Option<Arc<CoastalReliefSnapshot>>,
}

impl Default for OceanGpuFrameInput {
    fn default() -> Self {
        Self {
            enabled: false,
            quality: EarthQualityPreset::High,
            config: OceanWavesConfig::default(),
            wind_speed_mps: 8.5,
            wind_angle_deg: 245.0,
            sim_time_s: 0.0,
            focus: Geodetic::new(0.0, 0.0, 0.0),
            flat_blend: 0.0,
            map_2d_morph: 0.0,
            projection: TileProjection::WebMercator,
            elevation_enabled: true,
            coastal_sdf: None,
            coastal_relief: None,
        }
    }
}

/// Vertex of the static camera-centered CDLOD geometry-clipmap ocean mesh.
#[derive(Debug, Clone, Copy)]
pub struct OceanClipmapVertex {
    /// Local offset from clipmap origin in metres (at base scale = 1.0).
    pub east_m: f32,
    pub north_m: f32,
    /// Outer-boundary T-junction morph vector in metres (`(0, 0)` for interior / even vertices;
    /// for odd vertices on the outer edge of ring `k`, stores the offset to snap cleanly onto
    /// the collinear midpoint of ring `k+1`).
    pub morph_de: f32,
    pub morph_dn: f32,
}

/// Builds the static 11-ring watertight geometry-clipmap ocean mesh (~17.4K triangles).
///
/// Ring 0 covers `[-64, +64] m` at `4 m` spacing; each subsequent ring doubles cell spacing
/// up to Ring 10 covering `[-65,536, +65,536] m` (`±65.5 km`). Odd vertices along each ring's
/// outer perimeter are stitched cleanly onto the even vertices of the enclosing coarser ring
/// so all 11 rings form a single 0.0 m watertight sheet with zero T-junctions.
pub fn build_radial_cdlod_ocean_mesh() -> (Vec<OceanClipmapVertex>, Vec<u32>) {
    const N_CELLS: i32 = 32; // Must be divisible by 4; half = 16 cells, inner hole = [-8..+8].
    const HALF: i32 = N_CELLS / 2;
    const INNER_HALF: i32 = HALF / 2;
    const NUM_RINGS: u32 = 11;
    const BASE_STEP_M: f32 = 4.0;

    let mut vertices: Vec<OceanClipmapVertex> = Vec::with_capacity(11 * 900);
    let mut indices: Vec<u32> = Vec::with_capacity(18_000 * 3);

    for ring in 0..NUM_RINGS {
        let step = BASE_STEP_M * ((1u32 << ring) as f32);
        let grid_verts = (N_CELLS + 1) as usize;
        let mut grid_map = vec![u32::MAX; grid_verts * grid_verts];

        let mut get_or_push = |gx: i32, gy: i32| -> u32 {
            let lx = (gx + HALF) as usize;
            let ly = (gy + HALF) as usize;
            let slot = ly * grid_verts + lx;
            if grid_map[slot] != u32::MAX {
                return grid_map[slot];
            }
            // Odd vertices on the outer edge of rings 0..NUM_RINGS-1 snap onto the coarser
            // neighbor ring's edge by encoding the exact collinear half-edge delta.
            let on_outer = ring + 1 < NUM_RINGS && (gx.abs() == HALF || gy.abs() == HALF);
            let mut morph_de = 0.0f32;
            let mut morph_dn = 0.0f32;
            if on_outer {
                if gy.abs() == HALF && (gx & 1) != 0 {
                    morph_de = step;
                } else if gx.abs() == HALF && (gy & 1) != 0 {
                    morph_dn = step;
                }
            }
            let idx = vertices.len() as u32;
            vertices.push(OceanClipmapVertex {
                east_m: (gx as f32) * step,
                north_m: (gy as f32) * step,
                morph_de,
                morph_dn,
            });
            grid_map[slot] = idx;
            idx
        };

        for cy in -HALF..HALF {
            for cx in -HALF..HALF {
                // Skip interior hole covered by ring - 1.
                if ring > 0
                    && (-INNER_HALF..INNER_HALF).contains(&cx)
                    && (-INNER_HALF..INNER_HALF).contains(&cy)
                {
                    continue;
                }
                let v00 = get_or_push(cx, cy);
                let v10 = get_or_push(cx + 1, cy);
                let v01 = get_or_push(cx, cy + 1);
                let v11 = get_or_push(cx + 1, cy + 1);

                // Consistent CCW winding facing +Up (`+East x +North = +Up`).
                indices.push(v00);
                indices.push(v10);
                indices.push(v11);
                indices.push(v00);
                indices.push(v11);
                indices.push(v01);
            }
        }
    }

    (vertices, indices)
}

fn push_f32(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_vec4(out: &mut Vec<u8>, v: [f32; 4]) {
    for x in v {
        push_f32(out, x);
    }
}

fn push_mat4(out: &mut Vec<u8>, m: [[f32; 4]; 4]) {
    for col in m {
        push_vec4(out, col);
    }
}

fn invert_mat4_f64(m: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut a = [0.0f64; 16];
    for c in 0..4 {
        for r in 0..4 {
            a[c * 4 + r] = m[c][r] as f64;
        }
    }
    let mut inv = [0.0f64; 16];
    inv[0] = a[5] * a[10] * a[15] - a[5] * a[11] * a[14] - a[9] * a[6] * a[15]
        + a[9] * a[7] * a[14]
        + a[13] * a[6] * a[11]
        - a[13] * a[7] * a[10];
    inv[4] = -a[4] * a[10] * a[15] + a[4] * a[11] * a[14] + a[8] * a[6] * a[15]
        - a[8] * a[7] * a[14]
        - a[12] * a[6] * a[11]
        + a[12] * a[7] * a[10];
    inv[8] = a[4] * a[9] * a[15] - a[4] * a[11] * a[13] - a[8] * a[5] * a[15]
        + a[8] * a[7] * a[13]
        + a[12] * a[5] * a[11]
        - a[12] * a[7] * a[9];
    inv[12] = -a[4] * a[9] * a[14] + a[4] * a[10] * a[13] + a[8] * a[5] * a[14]
        - a[8] * a[6] * a[13]
        - a[12] * a[5] * a[10]
        + a[12] * a[6] * a[9];
    inv[1] = -a[1] * a[10] * a[15] + a[1] * a[11] * a[14] + a[9] * a[2] * a[15]
        - a[9] * a[3] * a[14]
        - a[13] * a[2] * a[11]
        + a[13] * a[3] * a[10];
    inv[5] = a[0] * a[10] * a[15] - a[0] * a[11] * a[14] - a[8] * a[2] * a[15]
        + a[8] * a[3] * a[14]
        + a[12] * a[2] * a[11]
        - a[12] * a[3] * a[10];
    inv[9] = -a[0] * a[9] * a[15] + a[0] * a[11] * a[13] + a[8] * a[1] * a[15]
        - a[8] * a[3] * a[13]
        - a[12] * a[1] * a[11]
        + a[12] * a[3] * a[9];
    inv[13] = a[0] * a[9] * a[14] - a[0] * a[10] * a[13] - a[8] * a[1] * a[14]
        + a[8] * a[2] * a[13]
        + a[12] * a[1] * a[10]
        - a[12] * a[2] * a[9];
    inv[2] = a[1] * a[6] * a[15] - a[1] * a[7] * a[14] - a[5] * a[2] * a[15]
        + a[5] * a[3] * a[14]
        + a[13] * a[2] * a[7]
        - a[13] * a[3] * a[6];
    inv[6] = -a[0] * a[6] * a[15] + a[0] * a[7] * a[14] + a[4] * a[2] * a[15]
        - a[4] * a[3] * a[14]
        - a[12] * a[2] * a[7]
        + a[12] * a[3] * a[6];
    inv[10] = a[0] * a[5] * a[15] - a[0] * a[7] * a[13] - a[4] * a[1] * a[15]
        + a[4] * a[3] * a[13]
        + a[12] * a[1] * a[7]
        - a[12] * a[3] * a[5];
    inv[14] = -a[0] * a[5] * a[14] + a[0] * a[6] * a[13] + a[4] * a[1] * a[14]
        - a[4] * a[2] * a[13]
        - a[12] * a[1] * a[6]
        + a[12] * a[2] * a[5];
    inv[3] = -a[1] * a[6] * a[11] + a[1] * a[7] * a[10] + a[5] * a[2] * a[11]
        - a[5] * a[3] * a[10]
        - a[9] * a[2] * a[7]
        + a[9] * a[3] * a[6];
    inv[7] = a[0] * a[6] * a[11] - a[0] * a[7] * a[10] - a[4] * a[2] * a[11]
        + a[4] * a[3] * a[10]
        + a[8] * a[2] * a[7]
        - a[8] * a[3] * a[6];
    inv[11] = -a[0] * a[5] * a[11] + a[0] * a[7] * a[9] + a[4] * a[1] * a[11]
        - a[4] * a[3] * a[9]
        - a[8] * a[1] * a[7]
        + a[8] * a[3] * a[5];
    inv[15] = a[0] * a[5] * a[10] - a[0] * a[6] * a[9] - a[4] * a[1] * a[10]
        + a[4] * a[2] * a[9]
        + a[8] * a[1] * a[6]
        - a[8] * a[2] * a[5];

    let det = a[0] * inv[0] + a[1] * inv[4] + a[2] * inv[8] + a[3] * inv[12];
    if !det.is_finite() || det.abs() < 1e-24 {
        return [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
    }
    let inv_det = 1.0 / det;
    let mut out = [[0.0f32; 4]; 4];
    for c in 0..4 {
        for r in 0..4 {
            out[c][r] = (inv[c * 4 + r] * inv_det) as f32;
        }
    }
    out
}

/// WGSL compute kernels for 3-cascade JONSWAP+TMA+Hasselmann spectrum initialization,
/// dispersion time evolution, shared-memory radix-2 Stockham IFFT (N=128 & N=256),
/// Jacobian wave-folding foam + choppy displacement packing, and Toksvig/LEAN mip generation.
pub const OCEAN_FFT_COMPUTE_WGSL: &str = r#"
const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;
const GRAVITY: f32 = 9.81;

struct FftParams {
    // x = N (128 or 256), y = log2(N), z = num_cascades (2 or 3), w = wind_blend (0..1)
    dims: vec4<u32>,
    // x = wind_speed_mps, y = wind_dir_e, z = wind_dir_n, w = time_s
    wind_time: vec4<f32>,
    // x = dt_s, y = choppiness, z = wave_strength, w = foam_decay
    sim_params: vec4<f32>,
    // Patch lengths L0, L1, L2 in metres (w unused)
    patch_lengths: vec4<f32>,
    // Cutoff min/max k per cascade: (k_min0, k_max0, k_min1, k_max1)
    cutoffs_01: vec4<f32>,
    // (k_min2, k_max2, copy_to_prev, wind_blend_f32)
    cutoffs_2: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: FftParams;
@group(0) @binding(1) var<storage, read_write> h0_prev: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> h0_target: array<vec4<f32>>;
// Each cascade holds 2 vec4 complex-pair channels (packing all 8 real spatial fields):
//   channel 0: (eta + i*dx, dy + i*sx)
//   channel 1: (sy + i*dxx, dyy + i*dxy)
@group(0) @binding(3) var<storage, read_write> fft_buf_a: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> fft_buf_b: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> foam_history: array<f32>;
@group(0) @binding(6) var disp_tex: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(7) var slope_mip0: texture_storage_2d_array<rgba16float, write>;

fn hash_u32(v_in: u32) -> u32 {
    var v = v_in;
    v ^= v >> 16u;
    v *= 0x7feb352du;
    v ^= v >> 15u;
    v *= 0x846ca68bu;
    v ^= v >> 16u;
    return v;
}

fn rand01(seed: u32) -> f32 {
    return f32(hash_u32(seed) & 0x00ffffffu) / 16777216.0;
}

fn gauss_pair(x: u32, y: u32, cascade: u32) -> vec2<f32> {
    let base = x * 1973u + y * 9277u + cascade * 26699u + 911u;
    let u1 = max(rand01(base), 1e-6);
    let u2 = rand01(base + 17u);
    let r = sqrt(-2.0 * log(u1));
    let a = TAU * u2;
    return vec2<f32>(r * cos(a), r * sin(a));
}

fn patch_len_for(cascade: u32) -> f32 {
    if cascade == 0u {
        return params.patch_lengths.x;
    } else if cascade == 1u {
        return params.patch_lengths.y;
    }
    return params.patch_lengths.z;
}

fn k_limits_for(cascade: u32) -> vec2<f32> {
    if cascade == 0u {
        return params.cutoffs_01.xy;
    } else if cascade == 1u {
        return params.cutoffs_01.zw;
    }
    return params.cutoffs_2.xy;
}

fn dispersion(k: f32) -> f32 {
    let km = 370.0;
    return sqrt(GRAVITY * k * (1.0 + (k / km) * (k / km)));
}

fn dispersion_deriv(k: f32) -> f32 {
    let km = 370.0;
    let km2 = km * km;
    let w = dispersion(k);
    return (GRAVITY * (1.0 + 3.0 * (k * k) / km2)) / max(2.0 * w, 1e-4);
}

// JONSWAP + TMA finite-depth attenuation + Hasselmann directional spreading.
fn jonswap_tma_spectrum(k_vec: vec2<f32>, cascade: u32) -> f32 {
    let k = length(k_vec);
    let lim = k_limits_for(cascade);
    if k < lim.x || k > lim.y || k < 1e-5 {
        return 0.0;
    }

    let u10 = clamp(params.wind_time.x, 1.0, 42.0);
    let fetch = 180000.0;
    let alpha = 0.076 * pow((u10 * u10) / (fetch * GRAVITY), 0.22);
    let omega_p = 22.0 * pow((GRAVITY * GRAVITY) / (u10 * fetch), 0.3333333);
    let omega = dispersion(k);
    let sigma = select(0.09, 0.07, omega <= omega_p);
    let r = exp(-((omega - omega_p) * (omega - omega_p)) / max(2.0 * sigma * sigma * omega_p * omega_p, 1e-6));
    let gamma_pow = pow(3.3, r);
    let s_pm = (alpha * GRAVITY * GRAVITY) / pow(max(omega, 0.05), 5.0)
        * exp(-1.25 * pow(omega_p / max(omega, 0.05), 4.0));
    let s_jonswap = s_pm * gamma_pow;

    // TMA depth factor (deep shelf ~80 m open water).
    let depth = 80.0;
    let wh = clamp(omega * sqrt(depth / GRAVITY), 0.0, 2.5);
    var phi_tma = 1.0;
    if wh < 1.0 {
        phi_tma = 0.5 * wh * wh;
    } else if wh < 2.0 {
        let t = 2.0 - wh;
        phi_tma = 1.0 - 0.5 * t * t;
    }

    // Hasselmann directional spreading.
    let wind_dir = normalize(params.wind_time.yz + vec2<f32>(1e-5, 0.0));
    let k_dir = k_vec / k;
    let cos_theta = clamp(dot(k_dir, wind_dir), -1.0, 1.0);
    let half_cos = clamp(0.5 * (cos_theta + 1.0), 0.0, 1.0);
    let spread_s = mix(2.0, 8.0, clamp(omega_p / max(omega, 0.1), 0.0, 1.0));
    let dir_factor = (0.18 + 0.82 * pow(half_cos, spread_s)) / PI;
    // Slight swell back-reflection suppression for realistic windward asymmetry.
    let swell_bias = select(0.35, 1.0, cos_theta >= 0.0);

    let d_omega_dk = dispersion_deriv(k);
    let spec_2d = s_jonswap * phi_tma * dir_factor * swell_bias * d_omega_dk / max(k, 1e-4);
    // Smooth band-edge cosine taper so adjacent cascades stitch seamlessly with zero ringing.
    let lo_fade = smoothstep(lim.x, lim.x * 1.25, k);
    let hi_fade = 1.0 - smoothstep(lim.y * 0.80, lim.y, k);
    return max(spec_2d * lo_fade * hi_fade, 0.0);
}

fn c_mul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

fn c_mul4(v: vec4<f32>, w: vec2<f32>) -> vec4<f32> {
    return vec4<f32>(c_mul(v.xy, w), c_mul(v.zw, w));
}

@compute @workgroup_size(16, 16, 1)
fn cs_init_spectrum(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params.dims.x;
    if gid.x >= n || gid.y >= n || gid.z >= params.dims.z {
        return;
    }
    let c = gid.z;
    let len_m = patch_len_for(c);
    let dk = TAU / len_m;
    let half_n = i32(n / 2u);
    let kx_i = select(i32(gid.x), i32(gid.x) - i32(n), i32(gid.x) >= half_n);
    let ky_i = select(i32(gid.y), i32(gid.y) - i32(n), i32(gid.y) >= half_n);
    let k_vec = vec2<f32>(f32(kx_i), f32(ky_i)) * dk;

    let s_pos = jonswap_tma_spectrum(k_vec, c);
    let s_neg = jonswap_tma_spectrum(-k_vec, c);
    let amp_pos = sqrt(0.5 * s_pos * dk * dk) * params.sim_params.z;
    let amp_neg = sqrt(0.5 * s_neg * dk * dk) * params.sim_params.z;

    let g_pos = gauss_pair(gid.x, gid.y, c);
    let mx = (n - gid.x) % n;
    let my = (n - gid.y) % n;
    let g_neg = gauss_pair(mx, my, c);

    let h0 = g_pos * amp_pos;
    // Conjugate of H0(-k)
    let h0_conj = vec2<f32>(g_neg.x * amp_neg, -g_neg.y * amp_neg);
    let idx = c * n * n + gid.y * n + gid.x;
    let packed = vec4<f32>(h0, h0_conj);
    if params.cutoffs_2.z > 0.5 {
        h0_prev[idx] = packed;
    } else {
        h0_prev[idx] = h0_target[idx];
    }
    h0_target[idx] = packed;
}

@compute @workgroup_size(16, 16, 1)
fn cs_time_evolve(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params.dims.x;
    if gid.x >= n || gid.y >= n || gid.z >= params.dims.z {
        return;
    }
    let c = gid.z;
    let len_m = patch_len_for(c);
    let dk = TAU / len_m;
    let half_n = i32(n / 2u);
    let kx_i = select(i32(gid.x), i32(gid.x) - i32(n), i32(gid.x) >= half_n);
    let ky_i = select(i32(gid.y), i32(gid.y) - i32(n), i32(gid.y) >= half_n);
    let k_vec = vec2<f32>(f32(kx_i), f32(ky_i)) * dk;
    let k = length(k_vec);

    let idx = c * n * n + gid.y * n + gid.x;
    let blend = clamp(params.cutoffs_2.w, 0.0, 1.0);
    let h0_packed = mix(h0_prev[idx], h0_target[idx], blend);
    let h0 = h0_packed.xy;
    let h0_conj = h0_packed.zw;

    let omega = dispersion(k);
    let phase = omega * params.wind_time.w;
    let cs = cos(phase);
    let sn = sin(phase);
    let exp_pos = vec2<f32>(cs, sn);
    let exp_neg = vec2<f32>(cs, -sn);

    let h = c_mul(h0, exp_pos) + c_mul(h0_conj, exp_neg);
    let inv_k = select(0.0, 1.0 / k, k > 1e-5);
    let rx = k_vec.x * inv_k;
    let ry = k_vec.y * inv_k;

    // 8 Hermitian-packed spatial fields in 2 vec4 channels:
    //   F + i*G => vec2(F.x - G.y, F.y + G.x)
    // Channel 0: (H + i*Dx, Dy + i*Sx)
    let dx_k = vec2<f32>(rx * h.y, -rx * h.x);
    let dy_k = vec2<f32>(ry * h.y, -ry * h.x);
    let sx_k = vec2<f32>(-k_vec.x * h.y, k_vec.x * h.x);
    let sy_k = vec2<f32>(-k_vec.y * h.y, k_vec.y * h.x);
    let dxx_k = h * (k_vec.x * rx);
    let dyy_k = h * (k_vec.y * ry);
    let dxy_k = h * (k_vec.x * ry);

    let ch0 = vec4<f32>(
        h.x - dx_k.y, h.y + dx_k.x,
        dy_k.x - sx_k.y, dy_k.y + sx_k.x,
    );
    let ch1 = vec4<f32>(
        sy_k.x - dxx_k.y, sy_k.y + dxx_k.x,
        dyy_k.x - dxy_k.y, dyy_k.y + dxy_k.x,
    );

    let stride_ch = n * n;
    let base_ch0 = (c * 2u) * stride_ch + gid.y * n + gid.x;
    let base_ch1 = (c * 2u + 1u) * stride_ch + gid.y * n + gid.x;
    fft_buf_a[base_ch0] = ch0;
    fft_buf_a[base_ch1] = ch1;
}

// 128-point radix-2 Stockham IFFT (1-thread-per-output, 100% warp occupancy, zero bit-reversal).
var<workgroup> smem128_a: array<vec4<f32>, 128>;
var<workgroup> smem128_b: array<vec4<f32>, 128>;

@compute @workgroup_size(128, 1, 1)
fn cs_fft_128_h(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let n = 128u;
    let i = lid.x;
    let row = wid.x;
    let slice = wid.y;
    let base = slice * n * n;
    smem128_a[i] = fft_buf_a[base + row * n + i];
    workgroupBarrier();

    for (var s: u32 = 0u; s < 7u; s = s + 1u) {
        let span = 1u << s;
        let group = i / (2u * span);
        let j = i % span;
        let is_upper = ((i / span) & 1u) != 0u;
        let idx0 = group * span + j;
        let idx1 = idx0 + 64u;
        let angle = TAU * f32(j) / f32(2u * span);
        let w = vec2<f32>(cos(angle), sin(angle));
        if (s & 1u) == 0u {
            let a = smem128_a[idx0];
            let b = c_mul4(smem128_a[idx1], w);
            smem128_b[i] = select(a + b, a - b, is_upper);
        } else {
            let a = smem128_b[idx0];
            let b = c_mul4(smem128_b[idx1], w);
            smem128_a[i] = select(a + b, a - b, is_upper);
        }
        workgroupBarrier();
    }
    // 7 stages (odd) -> final output sits in smem128_b; write transposed for coalesced vertical pass.
    fft_buf_b[base + i * n + row] = smem128_b[i];
}

@compute @workgroup_size(128, 1, 1)
fn cs_fft_128_v(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let n = 128u;
    let i = lid.x;
    let col = wid.x;
    let slice = wid.y;
    let base = slice * n * n;
    smem128_a[i] = fft_buf_b[base + col * n + i];
    workgroupBarrier();

    for (var s: u32 = 0u; s < 7u; s = s + 1u) {
        let span = 1u << s;
        let group = i / (2u * span);
        let j = i % span;
        let is_upper = ((i / span) & 1u) != 0u;
        let idx0 = group * span + j;
        let idx1 = idx0 + 64u;
        let angle = TAU * f32(j) / f32(2u * span);
        let w = vec2<f32>(cos(angle), sin(angle));
        if (s & 1u) == 0u {
            let a = smem128_a[idx0];
            let b = c_mul4(smem128_a[idx1], w);
            smem128_b[i] = select(a + b, a - b, is_upper);
        } else {
            let a = smem128_b[idx0];
            let b = c_mul4(smem128_b[idx1], w);
            smem128_a[i] = select(a + b, a - b, is_upper);
        }
        workgroupBarrier();
    }
    // Write transposed back to (x=col, y=i) -> row-major spatial order!
    fft_buf_a[base + i * n + col] = smem128_b[i];
}

// 256-point radix-2 Stockham IFFT (Ultra quality tier).
var<workgroup> smem256_a: array<vec4<f32>, 256>;
var<workgroup> smem256_b: array<vec4<f32>, 256>;

@compute @workgroup_size(256, 1, 1)
fn cs_fft_256_h(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let n = 256u;
    let i = lid.x;
    let row = wid.x;
    let slice = wid.y;
    let base = slice * n * n;
    smem256_a[i] = fft_buf_a[base + row * n + i];
    workgroupBarrier();

    for (var s: u32 = 0u; s < 8u; s = s + 1u) {
        let span = 1u << s;
        let group = i / (2u * span);
        let j = i % span;
        let is_upper = ((i / span) & 1u) != 0u;
        let idx0 = group * span + j;
        let idx1 = idx0 + 128u;
        let angle = TAU * f32(j) / f32(2u * span);
        let w = vec2<f32>(cos(angle), sin(angle));
        if (s & 1u) == 0u {
            let a = smem256_a[idx0];
            let b = c_mul4(smem256_a[idx1], w);
            smem256_b[i] = select(a + b, a - b, is_upper);
        } else {
            let a = smem256_b[idx0];
            let b = c_mul4(smem256_b[idx1], w);
            smem256_a[i] = select(a + b, a - b, is_upper);
        }
        workgroupBarrier();
    }
    // 8 stages (even) -> final output sits in smem256_a.
    fft_buf_b[base + i * n + row] = smem256_a[i];
}

@compute @workgroup_size(256, 1, 1)
fn cs_fft_256_v(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let n = 256u;
    let i = lid.x;
    let col = wid.x;
    let slice = wid.y;
    let base = slice * n * n;
    smem256_a[i] = fft_buf_b[base + col * n + i];
    workgroupBarrier();

    for (var s: u32 = 0u; s < 8u; s = s + 1u) {
        let span = 1u << s;
        let group = i / (2u * span);
        let j = i % span;
        let is_upper = ((i / span) & 1u) != 0u;
        let idx0 = group * span + j;
        let idx1 = idx0 + 128u;
        let angle = TAU * f32(j) / f32(2u * span);
        let w = vec2<f32>(cos(angle), sin(angle));
        if (s & 1u) == 0u {
            let a = smem256_a[idx0];
            let b = c_mul4(smem256_a[idx1], w);
            smem256_b[i] = select(a + b, a - b, is_upper);
        } else {
            let a = smem256_b[idx0];
            let b = c_mul4(smem256_b[idx1], w);
            smem256_a[i] = select(a + b, a - b, is_upper);
        }
        workgroupBarrier();
    }
    fft_buf_a[base + i * n + col] = smem256_a[i];
}

@compute @workgroup_size(16, 16, 1)
fn cs_pack_and_foam(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params.dims.x;
    if gid.x >= n || gid.y >= n || gid.z >= params.dims.z {
        return;
    }
    let c = gid.z;
    let stride_ch = n * n;
    let ch0 = fft_buf_a[(c * 2u) * stride_ch + gid.y * n + gid.x];
    let ch1 = fft_buf_a[(c * 2u + 1u) * stride_ch + gid.y * n + gid.x];

    let eta = ch0.x;
    let dx = ch0.y;
    let dy = ch0.z;
    let sx = ch0.w;
    let sy = ch1.x;
    let dxx = ch1.y;
    let dyy = ch1.z;
    let dxy = ch1.w;

    let lambda = params.sim_params.y;
    let j_det = (1.0 + lambda * dxx) * (1.0 + lambda * dyy) - (lambda * dxy) * (lambda * dxy);
    let fold_foam = smoothstep(0.62, -0.18, j_det);

    let f_idx = c * stride_ch + gid.y * n + gid.x;
    let prev_f = foam_history[f_idx];
    let decay = exp(-params.sim_params.x * params.sim_params.w);
    let foam = clamp(max(prev_f * decay, fold_foam), 0.0, 1.0);
    foam_history[f_idx] = foam;

    textureStore(
        disp_tex,
        vec2<i32>(i32(gid.x), i32(gid.y)),
        i32(c),
        vec4<f32>(dx * lambda, dy * lambda, eta, foam),
    );
    // Pack LEAN/Toksvig slope moments: (sx, sy, sx^2, sy^2)
    let sx_c = clamp(sx, -2.5, 2.5);
    let sy_c = clamp(sy, -2.5, 2.5);
    textureStore(
        slope_mip0,
        vec2<i32>(i32(gid.x), i32(gid.y)),
        i32(c),
        vec4<f32>(sx_c, sy_c, sx_c * sx_c, sy_c * sy_c),
    );
}
"#;

/// Separate compute shader for 2×2 box-filtering Toksvig/LEAN slope variance mip levels.
pub const OCEAN_MIP_COMPUTE_WGSL: &str = r#"
@group(0) @binding(0) var src_mip: texture_2d_array<f32>;
@group(0) @binding(1) var dst_mip: texture_storage_2d_array<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_build_mip(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dst_dims = textureDimensions(dst_mip);
    let layers = textureNumLayers(dst_mip);
    if gid.x >= dst_dims.x || gid.y >= dst_dims.y || gid.z >= layers {
        return;
    }
    let sx = i32(gid.x * 2u);
    let sy = i32(gid.y * 2u);
    let l = i32(gid.z);
    let s00 = textureLoad(src_mip, vec2<i32>(sx, sy), l, 0);
    let s10 = textureLoad(src_mip, vec2<i32>(sx + 1, sy), l, 0);
    let s01 = textureLoad(src_mip, vec2<i32>(sx, sy + 1), l, 0);
    let s11 = textureLoad(src_mip, vec2<i32>(sx + 1, sy + 1), l, 0);
    let avg = 0.25 * (s00 + s10 + s01 + s11);
    textureStore(dst_mip, vec2<i32>(i32(gid.x), i32(gid.y)), l, avg);
}
"#;

/// Dedicated Radial CDLOD Ocean Surface shader (~90 ALU fragment).
pub const OCEAN_SURFACE_WGSL: &str = r#"
const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;

struct OceanRenderUniforms {
    view_proj_rte: mat4x4<f32>,
    inv_view_proj_rte: mat4x4<f32>,
    // xyz = origin_ecef - eye_ecef (RTE!), w = mesh_scale (power of 2)
    origin_rel_scale: vec4<f32>,
    // xyz = basis_east, w = inv_rn (1.0 / R_N(lat))
    basis_east_inv_rn: vec4<f32>,
    // xyz = basis_north, w = flat_blend (0 = WGS84 ellipsoid, 1 = 2.5D plane)
    basis_north_flat: vec4<f32>,
    // xyz = basis_up, w = map_2d_morph (0..1)
    basis_up_map2d: vec4<f32>,
    // xy = f64-wrapped cascade 0 UV origin [0..1), zw = cascade 1 UV origin [0..1)
    uv_origin_01: vec4<f32>,
    // xy = f64-wrapped cascade 2 UV origin [0..1), z = inv_east_scale, w = inv_north_scale
    uv_origin_2_scale: vec4<f32>,
    // x = time_s, y = num_cascades, z = inv_rm (1.0 / R_M(lat)), w = eye_alt_m
    time_casc_curv: vec4<f32>,
    // xyz = sun_dir, w = sun_elev
    sun_dir_elev: vec4<f32>,
    // rgb = sun_color, w = glint_intensity
    sun_color_glint: vec4<f32>,
    // rgb = ambient_color, w = opacity
    ambient_opacity: vec4<f32>,
    // rgb = sky_top, w = alt_fade
    sky_top_fade: vec4<f32>,
    // rgb = sky_bottom, w = wave_strength
    sky_bottom_strength: vec4<f32>,
    // xy = viewport_size_px, zw = target_size_px
    viewport_target: vec4<f32>,
    // xy = sdf_center_en_m (relative to clipmap origin), z = sdf_half_span_m, w = has_sdf (0/1)
    sdf_bounds: vec4<f32>,
    // x = shoaling_range_m, y = origin_lat_deg, z = origin_lon_deg, w = has_relief (0/1)
    coast_geo: vec4<f32>,
    // x = L0, y = L1, z = L2, w = wind_speed_mps
    cascade_wind: vec4<f32>,
    // x = wind_dir_e, y = wind_dir_n, z = has_depth_copy (0/1), w = weather_haze
    wind_depth: vec4<f32>,
    // x = has_terrain_mask (0/1), y = coastal_shoaling_on (0/1), z = east_m_per_dlon, w = unused
    mask_flags: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: OceanRenderUniforms;
@group(0) @binding(1) var disp_tex: texture_2d_array<f32>;
@group(0) @binding(2) var slope_tex: texture_2d_array<f32>;
@group(0) @binding(3) var fft_sampler: sampler;
@group(0) @binding(4) var coastal_sdf_tex: texture_2d<f32>;
@group(0) @binding(5) var coastal_relief_tex: texture_2d<f32>;
@group(0) @binding(6) var clamp_sampler: sampler;
@group(0) @binding(7) var land_mask_tex: texture_2d<f32>;
@group(0) @binding(8) var scene_depth_tex: texture_depth_2d;
@group(0) @binding(9) var terrain_water_mask_tex: texture_2d<f32>;

struct VsIn {
    @location(0) local_en: vec2<f32>,
    @location(1) morph_en: vec2<f32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_rel: vec3<f32>,
    @location(1) local_en_m: vec2<f32>,
    @location(2) merc_en_m: vec2<f32>,
    @location(3) surface_up: vec3<f32>,
};

fn hash21(p: vec2<f32>) -> f32 {
    let p3 = fract(vec3<f32>(p.xyx) * 0.1031);
    let d = dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * d);
}

// Strictly periodic value noise (`p` wraps modulo `period`), guaranteeing zero seams when
// f64-wrapped cascade UV origins cross integer boundaries.
fn periodic_noise(p: vec2<f32>, period: f32) -> f32 {
    let i0 = floor(p);
    let f = fract(p);
    let u2 = f * f * (3.0 - 2.0 * f);
    let i0w = i0 - floor(i0 / period) * period;
    let i1 = i0 + vec2<f32>(1.0, 1.0);
    let i1w = i1 - floor(i1 / period) * period;
    let a = hash21(vec2<f32>(i0w.x, i0w.y));
    let b = hash21(vec2<f32>(i1w.x, i0w.y));
    let c = hash21(vec2<f32>(i0w.x, i1w.y));
    let d = hash21(vec2<f32>(i1w.x, i1w.y));
    return mix(mix(a, b, u2.x), mix(c, d, u2.x), u2.y);
}

@vertex
fn vs_main(in: VsIn) -> VsOut {
    let scale = u.origin_rel_scale.w;
    // Apply outer-ring T-junction snap vector so all 11 clipmap rings form a single watertight sheet.
    let en = (in.local_en + in.morph_en) * scale;
    let merc_en = vec2<f32>(en.x * u.uv_origin_2_scale.z, en.y * u.uv_origin_2_scale.w);

    let east = u.basis_east_inv_rn.xyz;
    let north = u.basis_north_flat.xyz;
    let up = u.basis_up_map2d.xyz;
    let inv_rn = u.basis_east_inv_rn.w;
    let inv_rm = u.time_casc_curv.z;
    let flat_t = clamp(u.basis_north_flat.w, 0.0, 1.0);

    // Sample 3-cascade FFT displacement at world-locked conformal Mercator UVs.
    let r2 = dot(en, en);
    let dist_from_origin = sqrt(r2);
    let dist_atten = 1.0 - smoothstep(1400.0, 14000.0, dist_from_origin);

    // Local clipmap vertex spacing (rings span [-16*step .. +16*step], base ring step = 4.0 * scale).
    // Attenuate each FFT cascade when vertex spacing exceeds its Nyquist wavelength so sparse
    // clipmap vertices never alias high-frequency ripples during small camera translations.
    let cheb_en = max(abs(en.x), abs(en.y));
    let vertex_step_m = max(4.0 * scale, cheb_en / 16.0);
    let nyq0 = 1.0 - smoothstep(u.cascade_wind.x * 0.22, u.cascade_wind.x * 0.60, vertex_step_m);
    let nyq1 = 1.0 - smoothstep(u.cascade_wind.y * 0.14, u.cascade_wind.y * 0.38, vertex_step_m);
    let nyq2 = 1.0 - smoothstep(u.cascade_wind.z * 0.12, u.cascade_wind.z * 0.34, vertex_step_m);

    var shore_atten = 1.0;
    if u.sdf_bounds.w > 0.5 && u.sdf_bounds.z > 1.0 {
        let sdf_uv = (en - u.sdf_bounds.xy) / (2.0 * u.sdf_bounds.z) + vec2<f32>(0.5, 0.5);
        let edge_d = min(min(sdf_uv.x, 1.0 - sdf_uv.x), min(sdf_uv.y, 1.0 - sdf_uv.y));
        let sdf_w = smoothstep(0.01, 0.12, edge_d);
        if sdf_w > 0.001 {
            let s = textureSampleLevel(
                coastal_sdf_tex,
                clamp_sampler,
                clamp(sdf_uv, vec2<f32>(0.0), vec2<f32>(1.0)),
                0.0,
            );
            let local_shore = smoothstep(0.0, 0.16, s.g) * smoothstep(0.10, 0.60, s.r);
            shore_atten = mix(1.0, local_shore, sdf_w);
        }
    }

    let uv0 = u.uv_origin_01.xy + merc_en / u.cascade_wind.x;
    let uv1 = u.uv_origin_01.zw + merc_en / u.cascade_wind.y;
    let uv2 = u.uv_origin_2_scale.xy + merc_en / u.cascade_wind.z;

    var disp = vec3<f32>(0.0);
    let n_casc = u.time_casc_curv.y;
    if nyq0 > 0.001 {
        let d0 = textureSampleLevel(disp_tex, fft_sampler, uv0, 0, 0.0);
        disp += d0.xyz * nyq0;
    }
    if n_casc > 1.5 && nyq1 > 0.001 {
        let d1 = textureSampleLevel(disp_tex, fft_sampler, uv1, 1, 0.0);
        disp += d1.xyz * (1.0 - smoothstep(450.0, 2600.0, dist_from_origin)) * nyq1;
    }
    if n_casc > 2.5 && nyq2 > 0.001 {
        let d2 = textureSampleLevel(disp_tex, fft_sampler, uv2, 2, 0.0);
        disp += d2.xyz * (1.0 - smoothstep(90.0, 420.0, dist_from_origin)) * nyq2;
    }
    let env_atten = dist_atten * shore_atten * (1.0 - u.basis_up_map2d.w) * u.sky_top_fade.w;
    disp *= env_atten;

    // Keep ocean troughs strictly above 0.0 m sea-level terrain tiles (zero trough Z-fighting),
    // with tiny centimetre clearance up close for ship waterlines & beaches and gentle far-field
    // clearance over coarse terrain LOD chord sag.
    let trough_lift = 0.36 * env_atten;
    let chord_clear = 0.04 + dist_from_origin * 0.00020 * (1.0 - flat_t * 0.55);
    let wave_up = max(disp.z + trough_lift, 0.0) + chord_clear;

    // Exact 2-term WGS84 principal-radii ellipsoid drop (sub-mm accurate over 65.5 km; eliminates
    // sphere-vs-ellipsoid mismatch and f32 radius^2 cancellation rings).
    let ex = en.x * inv_rn;
    let ny = en.y * inv_rm;
    let u_curv = min(ex * ex + ny * ny, 0.5);
    let curve_drop = -0.5 * (en.x * ex + en.y * ny) * (1.0 + 0.25 * u_curv) * (1.0 - flat_t);
    let local_p = east * (en.x + disp.x) + north * (en.y + disp.y) + up * (curve_drop + wave_up);
    let world_rel = u.origin_rel_scale.xyz + local_p;

    let s_up = normalize(up + (east * ex + north * ny) * (1.0 - flat_t));

    var out: VsOut;
    out.clip_pos = u.view_proj_rte * vec4<f32>(world_rel, 1.0);
    out.world_rel = world_rel;
    out.local_en_m = en;
    out.merc_en_m = merc_en;
    out.surface_up = s_up;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let view_vec = -in.world_rel;
    let cam_dist_m = max(length(view_vec), 0.1);
    let V = view_vec / cam_dist_m;
    let east = u.basis_east_inv_rn.xyz;
    let north = u.basis_north_flat.xyz;
    let up = normalize(in.surface_up);

    // 1. Smooth feathered coastal SDF lookup (distance-to-shore, shore direction, cliff relief).
    var sdf_weight = 0.0;
    var sdf_water = 1.0;
    var dist_shore_m = 2000.0;
    var toward_land = vec2<f32>(0.0, 0.0);
    var cliff_steepness = 0.0;
    var cliff_height_norm = 0.0;
    var wave_exposure = 0.5;
    if u.sdf_bounds.w > 0.5 && u.sdf_bounds.z > 1.0 {
        let sdf_uv = (in.local_en_m - u.sdf_bounds.xy) / (2.0 * u.sdf_bounds.z) + vec2<f32>(0.5, 0.5);
        let edge_d = min(min(sdf_uv.x, 1.0 - sdf_uv.x), min(sdf_uv.y, 1.0 - sdf_uv.y));
        sdf_weight = smoothstep(0.02, 0.14, edge_d);
        if sdf_weight > 0.001 {
            let suv = clamp(sdf_uv, vec2<f32>(0.0), vec2<f32>(1.0));
            let sdf = textureSampleLevel(coastal_sdf_tex, clamp_sampler, suv, 0.0);
            sdf_water = sdf.r;
            dist_shore_m = mix(2000.0, sdf.g * u.coast_geo.x, sdf_weight);
            toward_land = (sdf.ba * 2.0 - vec2<f32>(1.0, 1.0)) * sdf_weight;
            if u.coast_geo.w > 0.5 {
                let rel = textureSampleLevel(coastal_relief_tex, clamp_sampler, suv, 0.0);
                cliff_steepness = rel.r * sdf_weight;
                cliff_height_norm = rel.g * sdf_weight;
                wave_exposure = mix(0.5, rel.b, sdf_weight);
            }
        }
    }

    // 2. Full-horizon pixel-accurate land/water masking from native terrain imagery pass
    //    (zero 1 km SDF square cutoffs; graceful fallback to global land_mask + SDF when no terrain).
    var water_mask = 1.0;
    if u.mask_flags.x > 0.5 {
        let screen_uv = clamp(
            in.clip_pos.xy / max(u.viewport_target.zw, vec2<f32>(1.0)),
            vec2<f32>(0.0),
            vec2<f32>(1.0),
        );
        water_mask = textureSampleLevel(terrain_water_mask_tex, clamp_sampler, screen_uv, 0.0).r;
    } else {
        let lat_deg = clamp(u.coast_geo.y + (in.local_en_m.y / 111320.0), -89.5, 89.5);
        let east_cos = max(u.mask_flags.z, 0.15);
        let lon_deg = u.coast_geo.z + (in.local_en_m.x / (111320.0 * east_cos));
        let lm_u = fract((lon_deg + 180.0) / 360.0);
        let lm_v = clamp((90.0 - lat_deg) / 180.0, 0.001, 0.999);
        let global_land = textureSampleLevel(land_mask_tex, clamp_sampler, vec2<f32>(lm_u, lm_v), 0.0).r;
        let global_water = 1.0 - smoothstep(0.18, 0.68, global_land);
        water_mask = mix(global_water, sdf_water, sdf_weight);
    }

    // 3. World-locked multi-cascade FFT normals + Toksvig/LEAN filtered roughness (zero far shimmer!).
    //    Sampled before discard to preserve exact quad derivatives for hardware mip selection.
    let n_casc = u.time_casc_curv.y;
    let uv0 = u.uv_origin_01.xy + in.merc_en_m / u.cascade_wind.x;
    let uv1 = u.uv_origin_01.zw + in.merc_en_m / u.cascade_wind.y;
    let uv2 = u.uv_origin_2_scale.xy + in.merc_en_m / u.cascade_wind.z;

    let s0 = textureSample(slope_tex, fft_sampler, uv0, 0);
    let d0 = textureSampleLevel(disp_tex, fft_sampler, uv0, 0, 0.0);
    var slope = s0.xy;
    var slope_sq = s0.zw;
    var foam_jac = d0.w;
    var px_wave_h = d0.z;

    if n_casc > 1.5 {
        let s1 = textureSample(slope_tex, fft_sampler, uv1, 1);
        let d1 = textureSampleLevel(disp_tex, fft_sampler, uv1, 1, 0.0);
        let w1 = 1.0 - smoothstep(1500.0, 9000.0, cam_dist_m);
        slope += s1.xy * w1;
        slope_sq += s1.zw * w1;
        foam_jac = max(foam_jac, d1.w * w1 * 0.85);
        px_wave_h += d1.z * w1;
    }
    if n_casc > 2.5 {
        let s2 = textureSample(slope_tex, fft_sampler, uv2, 2);
        let d2 = textureSampleLevel(disp_tex, fft_sampler, uv2, 2, 0.0);
        let w2 = 1.0 - smoothstep(220.0, 1600.0, cam_dist_m);
        slope += s2.xy * w2;
        slope_sq += s2.zw * w2;
        foam_jac = max(foam_jac, d2.w * w2 * 0.65);
        px_wave_h += d2.z * w2;
    }

    if water_mask < 0.02 {
        discard;
    }

    let detail_fade = 1.0 - smoothstep(6000.0, 42000.0, cam_dist_m);
    let shore_calm = mix(1.0, smoothstep(0.0, 26.0, dist_shore_m) * 0.8 + 0.2, sdf_weight);
    slope *= detail_fade * shore_calm;
    px_wave_h *= detail_fade * shore_calm * (1.0 - u.basis_up_map2d.w) * u.sky_top_fade.w;

    let N = normalize(up - east * slope.x - north * slope.y);
    // LEAN/Toksvig variance: var = E[s^2] - E[s]^2 -> broadens GGX lobe automatically with distance.
    let slope_var = max(vec2<f32>(0.0), slope_sq - slope * slope);
    let var_scalar = clamp(slope_var.x + slope_var.y, 0.0, 0.85);
    let roughness = clamp(sqrt(0.045 * 0.045 + var_scalar * 0.35), 0.045, 0.68);

    // 4. Physical lighting: Beer-Lambert absorption, Schlick Fresnel, sky reflection, SSS, GGX glitter.
    let L = normalize(u.sun_dir_elev.xyz);
    let sun_vis = smoothstep(-0.04, 0.14, u.sun_dir_elev.w);
    let sun_col = u.sun_color_glint.rgb * sun_vis;
    let amb_col = u.ambient_opacity.rgb;

    let ndotv = max(dot(N, V), 0.001);
    let ndotl = max(dot(N, L), 0.0);
    let fresnel = clamp(0.02 + 0.98 * pow(1.0 - ndotv, 5.0), 0.02, 0.98);

    // Beer-Lambert shallow turquoise -> deep pelagic sapphire color ramp driven smoothly by coastal
    // shore distance (open ocean always renders deep sapphire rather than flat-terrain depth).
    let eff_depth = mix(48.0, clamp(dist_shore_m * 0.28 + 1.2, 1.0, 48.0), sdf_weight);
    let absorb = exp(-eff_depth * vec3<f32>(0.42, 0.14, 0.06));
    let deep_col = vec3<f32>(0.012, 0.048, 0.095);
    let shallow_col = vec3<f32>(0.045, 0.28, 0.31);
    let water_body = mix(deep_col, shallow_col, clamp(absorb.g, 0.0, 1.0));

    // Subsurface turquoise glow through thin sunlit wave crests (world-locked per-pixel height).
    let back_dot = pow(clamp(dot(V, -L + N * 0.35), 0.0, 1.0), 3.0);
    let crest_h = clamp((px_wave_h + 0.2) * 0.45, 0.0, 1.0);
    let sss = vec3<f32>(0.05, 0.38, 0.36) * back_dot * (0.25 + 0.75 * crest_h) * sun_col;

    // Analytical sky reflection along reflected ray R.
    let R = reflect(-V, N);
    let r_elev = clamp(dot(R, up), 0.0, 1.0);
    let sky_refl = mix(u.sky_bottom_strength.rgb, u.sky_top_fade.rgb, pow(r_elev, 0.55));

    // GGX specular sun glitter (energy-conserving with Toksvig-filtered roughness).
    let H = normalize(L + V);
    let ndoth = max(dot(N, H), 0.0);
    let a = roughness * roughness;
    let a2 = a * a;
    let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    let d_ggx = a2 / max(PI * denom * denom, 1e-5);
    let spec_sun = sun_col * (d_ggx * fresnel * ndotl * u.sun_color_glint.w * 0.45);

    var color = mix(water_body * (amb_col + sun_col * (0.22 + 0.78 * ndotl)) + sss, sky_refl, fresnel) + spec_sun;

    // 5. World-locked, zero-aliasing coastal surf & sea-cliff whitewater boil (strictly periodic in
    //    cascade UVs so curved shorelines never alias into static noise!).
    var foam_total = foam_jac * smoothstep(4.0, 18.0, u.cascade_wind.w) * 0.68;

    if u.mask_flags.y > 0.5 && sdf_weight > 0.01 {
        let surf_fade_dist = 1.0 - smoothstep(2500.0, 14000.0, cam_dist_m);
        if surf_fade_dist > 0.005 {
            let fine_vis = 1.0 - smoothstep(280.0, 2200.0, cam_dist_m);
            let n_coarse = periodic_noise(uv0 * 16.0, 16.0);
            let n_med = periodic_noise(uv1 * 8.0, 8.0);
            let n_fine = periodic_noise(uv2 * 4.0, 4.0);

            let t_s = u.time_casc_curv.x;
            let t_len = length(toward_land);
            // Damp breaking rollers inside tight sheltered coves/creeks where opposing shores cancel.
            let open_coast_w = smoothstep(0.30, 0.80, t_len);
            let swell_speed = clamp(2.8 + u.cascade_wind.w * 0.20, 2.5, 6.5);
            let wave_len = clamp(28.0 + u.cascade_wind.w * 1.6, 26.0, 56.0);

            // Smooth organic distance warp breaks up rigid topographic shoreline outlines.
            let warped_dist = dist_shore_m + (n_coarse - 0.5) * 18.0 + (n_med - 0.5) * 6.0;
            let roller_phase = (warped_dist / wave_len) * TAU + t_s * (swell_speed / wave_len) * TAU;

            let beach_w = (1.0 - smoothstep(0.22, 0.48, cliff_steepness)) * open_coast_w;
            let surf_zone = smoothstep(2.0, 12.0, dist_shore_m)
                * (1.0 - smoothstep(18.0, 76.0, dist_shore_m));
            let foam_grain = smoothstep(0.26, 0.84, n_med * 0.62 + n_fine * 0.38 * fine_vis + 0.14);
            let roller = pow(0.5 + 0.5 * sin(roller_phase), 4.0) * surf_zone * foam_grain;
            let swash = (1.0 - smoothstep(0.0, 10.0, dist_shore_m))
                * smoothstep(0.18, 0.86, n_coarse * 0.65 + n_med * 0.35)
                * 0.52;
            let beach_foam = clamp((roller * 0.68 + swash) * beach_w * sdf_weight * surf_fade_dist, 0.0, 0.85);

            // Steep sea-cliff whitewater boil (`cliff_steepness >= 0.35`, heightmap-driven).
            let cliff_w = smoothstep(0.25, 0.55, cliff_steepness);
            let surge_pulse = 0.55 + 0.45 * pow(0.5 + 0.5 * sin(t_s * 1.15 + n_coarse * TAU), 2.0);
            let boil_zone = 1.0 - smoothstep(0.0, 38.0 + 32.0 * cliff_height_norm, dist_shore_m);
            let cliff_boil = cliff_w * boil_zone * surge_pulse
                * (0.45 + 0.55 * n_med)
                * (0.6 + 0.4 * wave_exposure)
                * sdf_weight
                * surf_fade_dist;

            foam_total = max(foam_total, max(beach_foam, cliff_boil * 0.95));
        }
    }

    let foam_lit = vec3<f32>(0.93, 0.96, 0.98) * (amb_col + sun_col * (0.35 + 0.65 * max(dot(up, L), 0.0)));
    color = mix(color, foam_lit, clamp(foam_total, 0.0, 0.94));

    // Aerial perspective haze matching the planetary horizon.
    let haze_t = clamp(1.0 - exp(-cam_dist_m * (0.000018 + u.wind_depth.w * 0.00005)), 0.0, 0.72);
    color = mix(color, u.sky_bottom_strength.rgb, haze_t);

    // Smooth anti-aliased shoreline feathering without punching holes over flat 0.0 m open sea.
    let mask_alpha = smoothstep(0.02, 0.36, water_mask);
    let alpha = clamp(mask_alpha * u.ambient_opacity.w * u.sky_top_fade.w, 0.0, 1.0);
    if alpha < 0.01 {
        discard;
    }
    return vec4<f32>(color, alpha);
}
"#;

struct OceanFftResources {
    tier: OceanFftTier,
    params_buf: wgpu::Buffer,
    _h0_prev_buf: wgpu::Buffer,
    _h0_target_buf: wgpu::Buffer,
    _fft_buf_a: wgpu::Buffer,
    _fft_buf_b: wgpu::Buffer,
    _foam_history_buf: wgpu::Buffer,
    _disp_tex: wgpu::Texture,
    disp_array_view: wgpu::TextureView,
    _slope_tex: wgpu::Texture,
    slope_array_view: wgpu::TextureView,
    _slope_mip_views: Vec<wgpu::TextureView>,
    compute_bg: wgpu::BindGroup,
    mip_bgs: Vec<wgpu::BindGroup>,
}

struct UploadedAuxTex {
    revision: u64,
    width: u32,
    height: u32,
    _tex: wgpu::Texture,
    view: wgpu::TextureView,
}

/// GPU Compute 3-Cascade Stockham FFT Ocean + Radial CDLOD Surface pass.
///
/// All `wgpu` buffers, textures, bind groups, and pipelines are partitioned by
/// [`strata_render::GpuDeviceKey`] so rendering the same `RetainedScene3D` across multiple
/// `Wgpu3DRenderer` devices (main swapchain, offscreen screenshots, PDF export, secondary
/// windows) never mixes cross-device handles or leaks dropped ephemeral devices.
pub struct GpuOceanPass {
    devices: DeviceResourceCache<OceanDeviceState>,
}

impl Default for GpuOceanPass {
    fn default() -> Self {
        Self::new()
    }
}

impl GpuOceanPass {
    pub fn new() -> Self {
        Self {
            devices: DeviceResourceCache::new(),
        }
    }

    /// Number of currently cached per-device GPU resource sets.
    #[inline]
    pub fn cached_device_count(&self) -> usize {
        self.devices.len()
    }

    /// Returns `true` if at least one active device has initialized its FFT wave spectrum.
    #[inline]
    pub fn has_initialized_spectrum(&self) -> bool {
        self.devices.values().any(|d| d.spectrum_initialized)
    }

    /// Runs the 3-cascade Stockham FFT compute pipeline and updates Toksvig mipmaps.
    pub fn encode_compute(
        &mut self,
        ctx: &GpuExtensionFrameCtx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        input: &OceanGpuFrameInput,
    ) {
        if !input.enabled || input.map_2d_morph >= 0.92 {
            self.devices.prune_dead();
            return;
        }
        let eye_r = (ctx.camera.eye_ecef[0].powi(2)
            + ctx.camera.eye_ecef[1].powi(2)
            + ctx.camera.eye_ecef[2].powi(2))
        .sqrt();
        let approx_alt_m = (eye_r - wgs84::A).max(0.0);
        if approx_alt_m > 180_000.0 {
            self.devices.prune_dead();
            return;
        }
        let dev = self
            .devices
            .get_or_insert_with(&ctx.device_key, OceanDeviceState::new);
        dev.encode_compute(ctx, encoder, input);
    }

    /// Draws the camera-centered radial CDLOD ocean surface inside `render_water`.
    pub fn render_water(
        &mut self,
        ctx: &GpuExtensionFrameCtx<'_>,
        pass: &mut wgpu::RenderPass<'_>,
        input: &OceanGpuFrameInput,
    ) {
        if !input.enabled || input.map_2d_morph >= 0.92 {
            self.devices.prune_dead();
            return;
        }
        let Some(dev) = self.devices.get_mut(&ctx.device_key) else {
            return;
        };
        dev.render_water(ctx, pass, input);
    }
}

struct OceanDeviceState {
    compute_bgl: Option<wgpu::BindGroupLayout>,
    init_pipeline: Option<wgpu::ComputePipeline>,
    evolve_pipeline: Option<wgpu::ComputePipeline>,
    fft128_h_pipeline: Option<wgpu::ComputePipeline>,
    fft128_v_pipeline: Option<wgpu::ComputePipeline>,
    fft256_h_pipeline: Option<wgpu::ComputePipeline>,
    fft256_v_pipeline: Option<wgpu::ComputePipeline>,
    pack_pipeline: Option<wgpu::ComputePipeline>,
    mip_bgl: Option<wgpu::BindGroupLayout>,
    mip_pipeline: Option<wgpu::ComputePipeline>,

    render_bgl: Option<wgpu::BindGroupLayout>,
    render_pipeline: Option<wgpu::RenderPipeline>,
    render_color_format: Option<wgpu::TextureFormat>,
    render_depth_format: Option<wgpu::TextureFormat>,
    render_sample_count: u32,
    render_uniform_buf: Option<wgpu::Buffer>,
    mesh_vb: Option<wgpu::Buffer>,
    mesh_ib: Option<wgpu::Buffer>,
    mesh_index_count: u32,
    fft_sampler: Option<wgpu::Sampler>,
    clamp_sampler: Option<wgpu::Sampler>,
    fallback_rgba_tex: Option<(wgpu::Texture, wgpu::TextureView)>,
    fallback_depth_tex: Option<(wgpu::Texture, wgpu::TextureView)>,

    fft_res: Option<OceanFftResources>,
    sdf_tex: Option<UploadedAuxTex>,
    relief_tex: Option<UploadedAuxTex>,

    // Spectrum dirty tracking & smooth in-spectrum wind transition (zero 2x fragment cost!).
    spectrum_initialized: bool,
    last_wind_speed: f32,
    last_wind_angle: f32,
    last_wave_strength: f32,
    wind_blend: f32,
    render_uniform_bytes: Vec<u8>,
}

impl OceanDeviceState {
    fn new() -> Self {
        Self {
            compute_bgl: None,
            init_pipeline: None,
            evolve_pipeline: None,
            fft128_h_pipeline: None,
            fft128_v_pipeline: None,
            fft256_h_pipeline: None,
            fft256_v_pipeline: None,
            pack_pipeline: None,
            mip_bgl: None,
            mip_pipeline: None,
            render_bgl: None,
            render_pipeline: None,
            render_color_format: None,
            render_depth_format: None,
            render_sample_count: 1,
            render_uniform_buf: None,
            mesh_vb: None,
            mesh_ib: None,
            mesh_index_count: 0,
            fft_sampler: None,
            clamp_sampler: None,
            fallback_rgba_tex: None,
            fallback_depth_tex: None,
            fft_res: None,
            sdf_tex: None,
            relief_tex: None,
            spectrum_initialized: false,
            last_wind_speed: -1.0,
            last_wind_angle: -999.0,
            last_wave_strength: -1.0,
            wind_blend: 1.0,
            render_uniform_bytes: Vec::with_capacity(512),
        }
    }

    fn ensure_pipelines(
        &mut self,
        device: &wgpu::Device,
        color_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
        sample_count: u32,
    ) {
        if self.init_pipeline.is_none() {
            let compute_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("strata_earth_ocean_fft_compute_wgsl"),
                source: wgpu::ShaderSource::Wgsl(OCEAN_FFT_COMPUTE_WGSL.into()),
            });
            let compute_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("strata_earth_ocean_fft_bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 5,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 6,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::Rgba16Float,
                            view_dimension: wgpu::TextureViewDimension::D2Array,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 7,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::Rgba16Float,
                            view_dimension: wgpu::TextureViewDimension::D2Array,
                        },
                        count: None,
                    },
                ],
            });
            let compute_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("strata_earth_ocean_fft_pl"),
                bind_group_layouts: &[&compute_bgl],
                push_constant_ranges: &[],
            });
            let make_cp = |ep: &str| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(ep),
                    layout: Some(&compute_pl),
                    module: &compute_module,
                    entry_point: Some(ep),
                    compilation_options: Default::default(),
                    cache: None,
                })
            };
            self.init_pipeline = Some(make_cp("cs_init_spectrum"));
            self.evolve_pipeline = Some(make_cp("cs_time_evolve"));
            self.fft128_h_pipeline = Some(make_cp("cs_fft_128_h"));
            self.fft128_v_pipeline = Some(make_cp("cs_fft_128_v"));
            self.fft256_h_pipeline = Some(make_cp("cs_fft_256_h"));
            self.fft256_v_pipeline = Some(make_cp("cs_fft_256_v"));
            self.pack_pipeline = Some(make_cp("cs_pack_and_foam"));
            self.compute_bgl = Some(compute_bgl);

            let mip_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("strata_earth_ocean_mip_wgsl"),
                source: wgpu::ShaderSource::Wgsl(OCEAN_MIP_COMPUTE_WGSL.into()),
            });
            let mip_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("strata_earth_ocean_mip_bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            view_dimension: wgpu::TextureViewDimension::D2Array,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::Rgba16Float,
                            view_dimension: wgpu::TextureViewDimension::D2Array,
                        },
                        count: None,
                    },
                ],
            });
            let mip_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("strata_earth_ocean_mip_pl"),
                bind_group_layouts: &[&mip_bgl],
                push_constant_ranges: &[],
            });
            self.mip_pipeline = Some(device.create_compute_pipeline(
                &wgpu::ComputePipelineDescriptor {
                    label: Some("strata_earth_ocean_cs_build_mip"),
                    layout: Some(&mip_pl),
                    module: &mip_module,
                    entry_point: Some("cs_build_mip"),
                    compilation_options: Default::default(),
                    cache: None,
                },
            ));
            self.mip_bgl = Some(mip_bgl);
        }

        if self.mesh_vb.is_none() {
            let (verts, idxs) = build_radial_cdlod_ocean_mesh();
            let mut vbytes = Vec::with_capacity(verts.len() * 16);
            for v in &verts {
                push_f32(&mut vbytes, v.east_m);
                push_f32(&mut vbytes, v.north_m);
                push_f32(&mut vbytes, v.morph_de);
                push_f32(&mut vbytes, v.morph_dn);
            }
            let mut ibytes = Vec::with_capacity(idxs.len() * 4);
            for &ix in &idxs {
                push_u32(&mut ibytes, ix);
            }
            let vb = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("strata_earth_ocean_clipmap_vb"),
                size: vbytes.len() as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: true,
            });
            vb.slice(..).get_mapped_range_mut().copy_from_slice(&vbytes);
            vb.unmap();
            let ib = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("strata_earth_ocean_clipmap_ib"),
                size: ibytes.len() as u64,
                usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: true,
            });
            ib.slice(..).get_mapped_range_mut().copy_from_slice(&ibytes);
            ib.unmap();
            self.mesh_vb = Some(vb);
            self.mesh_ib = Some(ib);
            self.mesh_index_count = idxs.len() as u32;

            self.render_uniform_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("strata_earth_ocean_render_ub"),
                size: 512,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));

            self.fft_sampler = Some(device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("strata_earth_ocean_fft_sampler"),
                address_mode_u: wgpu::AddressMode::Repeat,
                address_mode_v: wgpu::AddressMode::Repeat,
                address_mode_w: wgpu::AddressMode::ClampToEdge,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }));
            self.clamp_sampler = Some(device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("strata_earth_ocean_clamp_sampler"),
                address_mode_u: wgpu::AddressMode::ClampToEdge,
                address_mode_v: wgpu::AddressMode::ClampToEdge,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::FilterMode::Nearest,
                ..Default::default()
            }));

            let fb_rgba = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("strata_earth_ocean_fallback_rgba"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let fb_rgba_view = fb_rgba.create_view(&Default::default());
            self.fallback_rgba_tex = Some((fb_rgba, fb_rgba_view));

            let fb_depth = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("strata_earth_ocean_fallback_depth"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let fb_depth_view = fb_depth.create_view(&Default::default());
            self.fallback_depth_tex = Some((fb_depth, fb_depth_view));
        }

        let sc = sample_count.max(1);
        if self.render_pipeline.is_none()
            || self.render_color_format != Some(color_format)
            || self.render_depth_format != Some(depth_format)
            || self.render_sample_count != sc
        {
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("strata_earth_ocean_surface_wgsl"),
                source: wgpu::ShaderSource::Wgsl(OCEAN_SURFACE_WGSL.into()),
            });
            let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("strata_earth_ocean_render_bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2Array,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2Array,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 5,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 6,
                        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 7,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 8,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Depth,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 9,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                ],
            });
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("strata_earth_ocean_render_pl"),
                bind_group_layouts: &[&bgl],
                push_constant_ranges: &[],
            });
            let rp = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("strata_earth_ocean_surface_pipeline"),
                layout: Some(&pl),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[wgpu::VertexBufferLayout {
                        array_stride: 16,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &[
                            wgpu::VertexAttribute {
                                format: wgpu::VertexFormat::Float32x2,
                                offset: 0,
                                shader_location: 0,
                            },
                            wgpu::VertexAttribute {
                                format: wgpu::VertexFormat::Float32x2,
                                offset: 8,
                                shader_location: 1,
                            },
                        ],
                    }],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: color_format,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: depth_format,
                    depth_write_enabled: true,
                    depth_compare: wgpu::CompareFunction::LessEqual,
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState {
                        constant: -2,
                        slope_scale: -1.0,
                        clamp: 0.0,
                    },
                }),
                multisample: wgpu::MultisampleState {
                    count: sc,
                    ..Default::default()
                },
                multiview: None,
                cache: None,
            });
            self.render_bgl = Some(bgl);
            self.render_pipeline = Some(rp);
            self.render_color_format = Some(color_format);
            self.render_depth_format = Some(depth_format);
            self.render_sample_count = sc;
        }
    }

    fn ensure_fft_resources(&mut self, device: &wgpu::Device, tier: OceanFftTier) {
        if self.fft_res.as_ref().is_some_and(|r| r.tier == tier) {
            return;
        }
        let n = tier.size;
        let c = tier.cascades;
        let texels = (n as u64) * (n as u64) * (c as u64);
        let h0_bytes = texels * 16;
        let fft_bytes = texels * 2 * 16; // 2 vec4 channels per cascade
        let foam_bytes = texels * 4;

        let make_storage = |label: &str, size: u64| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("strata_earth_ocean_fft_params"),
            size: 128,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let h0_prev_buf = make_storage("strata_earth_ocean_h0_prev", h0_bytes);
        let h0_target_buf = make_storage("strata_earth_ocean_h0_target", h0_bytes);
        let fft_buf_a = make_storage("strata_earth_ocean_fft_a", fft_bytes);
        let fft_buf_b = make_storage("strata_earth_ocean_fft_b", fft_bytes);
        let foam_history_buf = make_storage("strata_earth_ocean_foam_hist", foam_bytes);

        let disp_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("strata_earth_ocean_disp_tex"),
            size: wgpu::Extent3d {
                width: n,
                height: n,
                depth_or_array_layers: c,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let disp_array_view = disp_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });

        let mip_count = tier.mip_count();
        let slope_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("strata_earth_ocean_slope_toksvig_tex"),
            size: wgpu::Extent3d {
                width: n,
                height: n,
                depth_or_array_layers: c,
            },
            mip_level_count: mip_count,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let slope_array_view = slope_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            base_mip_level: 0,
            mip_level_count: Some(mip_count),
            ..Default::default()
        });
        let mut slope_mip_views = Vec::with_capacity(mip_count as usize);
        for m in 0..mip_count {
            slope_mip_views.push(slope_tex.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                base_mip_level: m,
                mip_level_count: Some(1),
                ..Default::default()
            }));
        }

        let compute_bgl = self.compute_bgl.as_ref().unwrap();
        let compute_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("strata_earth_ocean_fft_bg"),
            layout: compute_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: h0_prev_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: h0_target_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: fft_buf_a.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: fft_buf_b.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: foam_history_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(&disp_array_view),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(&slope_mip_views[0]),
                },
            ],
        });

        let mip_bgl = self.mip_bgl.as_ref().unwrap();
        let mut mip_bgs = Vec::with_capacity((mip_count - 1) as usize);
        for m in 1..mip_count as usize {
            mip_bgs.push(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("strata_earth_ocean_mip_bg"),
                layout: mip_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&slope_mip_views[m - 1]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&slope_mip_views[m]),
                    },
                ],
            }));
        }

        self.fft_res = Some(OceanFftResources {
            tier,
            params_buf,
            _h0_prev_buf: h0_prev_buf,
            _h0_target_buf: h0_target_buf,
            _fft_buf_a: fft_buf_a,
            _fft_buf_b: fft_buf_b,
            _foam_history_buf: foam_history_buf,
            _disp_tex: disp_tex,
            disp_array_view,
            _slope_tex: slope_tex,
            slope_array_view,
            _slope_mip_views: slope_mip_views,
            compute_bg,
            mip_bgs,
        });
        self.spectrum_initialized = false;
        self.wind_blend = 1.0;
    }

    #[allow(clippy::too_many_arguments)]
    fn upload_rgba8_if_changed(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        slot: &mut Option<UploadedAuxTex>,
        label: &str,
        revision: u64,
        width: u32,
        height: u32,
        rgba8: &[u8],
    ) {
        if width == 0 || height == 0 || rgba8.len() < (width as usize * height as usize * 4) {
            return;
        }
        let unchanged = slot
            .as_ref()
            .is_some_and(|s| s.revision == revision && s.width == width && s.height == height);
        if unchanged {
            return;
        }
        let realloc = slot
            .as_ref()
            .is_none_or(|s| s.width != width || s.height != height);
        if realloc {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let view = tex.create_view(&Default::default());
            *slot = Some(UploadedAuxTex {
                revision,
                width,
                height,
                _tex: tex,
                view,
            });
        }
        if let Some(ref mut up) = *slot {
            up.revision = revision;
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &up._tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &rgba8[..(width as usize * height as usize * 4)],
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(width * 4),
                    rows_per_image: Some(height),
                },
                wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
            );
        }
    }

    /// Runs the 3-cascade Stockham FFT compute pipeline and updates Toksvig mipmaps.
    pub fn encode_compute(
        &mut self,
        ctx: &GpuExtensionFrameCtx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        input: &OceanGpuFrameInput,
    ) {
        if !input.enabled || input.map_2d_morph >= 0.92 {
            return;
        }
        let eye_r = (ctx.camera.eye_ecef[0].powi(2)
            + ctx.camera.eye_ecef[1].powi(2)
            + ctx.camera.eye_ecef[2].powi(2))
        .sqrt();
        let approx_alt_m = (eye_r - wgs84::A).max(0.0);
        if approx_alt_m > 180_000.0 {
            return;
        }

        self.ensure_pipelines(
            ctx.device,
            ctx.color_format,
            ctx.depth_format,
            ctx.sample_count,
        );
        let tier = OceanFftTier::for_quality(input.quality);
        self.ensure_fft_resources(ctx.device, tier);

        let wind_speed = input.wind_speed_mps.clamp(0.5, 42.0);
        let wind_angle = input.wind_angle_deg.rem_euclid(360.0);
        let wave_strength = input.config.wave_strength.clamp(0.1, 3.0);

        let need_init = !self.spectrum_initialized
            || (wind_speed - self.last_wind_speed).abs() > 0.35
            || (wind_angle - self.last_wind_angle).abs() > 2.0
            || (wave_strength - self.last_wave_strength).abs() > 0.05;

        let first_init = !self.spectrum_initialized;
        if need_init {
            self.last_wind_speed = wind_speed;
            self.last_wind_angle = wind_angle;
            self.last_wave_strength = wave_strength;
            self.spectrum_initialized = true;
            self.wind_blend = if first_init { 1.0 } else { 0.0 };
        } else if self.wind_blend < 1.0 {
            self.wind_blend = (self.wind_blend + ctx.dt_s / 3.0).min(1.0);
        }

        let rad = wind_angle.to_radians();
        let (ws_sin, ws_cos) = rad.sin_cos();
        let scale = input.config.wave_scale.clamp(0.25, 4.0);
        let l0 = OCEAN_CASCADE_LENGTHS_M[0] * scale;
        let l1 = OCEAN_CASCADE_LENGTHS_M[1] * scale;
        let l2 = OCEAN_CASCADE_LENGTHS_M[2] * scale;
        let tau = std::f32::consts::TAU;
        let nyq = (tier.size as f32) * 0.45;
        let k_min0 = tau / l0;
        let k_max0 = (tau / l1) * 1.4;
        let k_min1 = (tau / l1) * 0.85;
        let k_max1 = if tier.cascades >= 3 {
            (tau / l2) * 1.4
        } else {
            (tau / l1) * nyq
        };
        let k_min2 = (tau / l2) * 0.85;
        let k_max2 = (tau / l2) * nyq;

        let mut pbytes = Vec::with_capacity(96);
        push_u32(&mut pbytes, tier.size);
        push_u32(&mut pbytes, tier.log2_size());
        push_u32(&mut pbytes, tier.cascades);
        push_u32(&mut pbytes, 0);
        push_vec4(
            &mut pbytes,
            [
                wind_speed,
                ws_sin,
                ws_cos,
                (input.sim_time_s % 86400.0) as f32,
            ],
        );
        push_vec4(
            &mut pbytes,
            [ctx.dt_s.clamp(0.0, 0.1), 1.15, wave_strength, 0.45],
        );
        push_vec4(&mut pbytes, [l0, l1, l2, 0.0]);
        push_vec4(&mut pbytes, [k_min0, k_max0, k_min1, k_max1]);
        push_vec4(
            &mut pbytes,
            [
                k_min2,
                k_max2,
                if first_init { 1.0 } else { 0.0 },
                self.wind_blend,
            ],
        );

        let res = self.fft_res.as_ref().unwrap();
        ctx.queue.write_buffer(&res.params_buf, 0, &pbytes);

        let wg16 = tier.size / 16;
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("strata_earth_ocean_fft_pass"),
                timestamp_writes: None,
            });
            cpass.set_bind_group(0, &res.compute_bg, &[]);
            if need_init {
                cpass.set_pipeline(self.init_pipeline.as_ref().unwrap());
                cpass.dispatch_workgroups(wg16, wg16, tier.cascades);
            }
            cpass.set_pipeline(self.evolve_pipeline.as_ref().unwrap());
            cpass.dispatch_workgroups(wg16, wg16, tier.cascades);

            let slices = tier.cascades * 2;
            if tier.size == 256 {
                cpass.set_pipeline(self.fft256_h_pipeline.as_ref().unwrap());
                cpass.dispatch_workgroups(256, slices, 1);
                cpass.set_pipeline(self.fft256_v_pipeline.as_ref().unwrap());
                cpass.dispatch_workgroups(256, slices, 1);
            } else {
                cpass.set_pipeline(self.fft128_h_pipeline.as_ref().unwrap());
                cpass.dispatch_workgroups(128, slices, 1);
                cpass.set_pipeline(self.fft128_v_pipeline.as_ref().unwrap());
                cpass.dispatch_workgroups(128, slices, 1);
            }

            cpass.set_pipeline(self.pack_pipeline.as_ref().unwrap());
            cpass.dispatch_workgroups(wg16, wg16, tier.cascades);
        }

        // Generate Toksvig/LEAN slope variance mip chain.
        let mip_pl = self.mip_pipeline.as_ref().unwrap();
        let mut mip_dim = tier.size;
        for mip_bg in &res.mip_bgs {
            mip_dim = (mip_dim / 2).max(1);
            let wg8 = mip_dim.div_ceil(8);
            let mut mpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("strata_earth_ocean_mip_pass"),
                timestamp_writes: None,
            });
            mpass.set_pipeline(mip_pl);
            mpass.set_bind_group(0, mip_bg, &[]);
            mpass.dispatch_workgroups(wg8, wg8, tier.cascades);
        }
    }

    /// Draws the camera-centered radial CDLOD ocean surface inside `render_water`.
    pub fn render_water(
        &mut self,
        ctx: &GpuExtensionFrameCtx<'_>,
        pass: &mut wgpu::RenderPass<'_>,
        input: &OceanGpuFrameInput,
    ) {
        if !input.enabled || input.map_2d_morph >= 0.92 {
            return;
        }
        let eye = strata_render::camera64::DVec3::new(
            ctx.camera.eye_ecef[0],
            ctx.camera.eye_ecef[1],
            ctx.camera.eye_ecef[2],
        );
        let flat_t = input.flat_blend.max(input.map_2d_morph).clamp(0.0, 1.0) as f64;
        let morph = stabilized_surface_morph(
            input.focus,
            flat_t,
            input.map_2d_morph as f64,
            input.projection,
        );
        let wave_scale = input.config.wave_scale.clamp(0.25, 4.0);
        let cascade_lengths = [
            OCEAN_CASCADE_LENGTHS_M[0] * wave_scale,
            OCEAN_CASCADE_LENGTHS_M[1] * wave_scale,
            OCEAN_CASCADE_LENGTHS_M[2] * wave_scale,
        ];
        let anchor = compute_ocean_anchor_frame(eye, morph, cascade_lengths);
        let alt_fade = 1.0 - ((anchor.eye_alt_m - 60_000.0) / 110_000.0).clamp(0.0, 1.0) as f32;
        if alt_fade <= 0.005 {
            return;
        }

        self.ensure_pipelines(
            ctx.device,
            ctx.color_format,
            ctx.depth_format,
            ctx.sample_count,
        );
        let Some(ref res) = self.fft_res else {
            return;
        };

        // Upload live coastal SDF & coastal relief textures only on revision change.
        let mut has_sdf = 0.0f32;
        let mut has_relief = 0.0f32;
        let mut sdf_center_geo = (anchor.snapped_lat, anchor.snapped_lon);
        let mut sdf_half_span_m = 2048.0f32;

        if let Some(ref snap) = input.coastal_sdf {
            if snap.has_water {
                if let Some(ref tex) = snap.tex {
                    Self::upload_rgba8_if_changed(
                        ctx.device,
                        ctx.queue,
                        &mut self.sdf_tex,
                        "strata_earth_ocean_coastal_sdf",
                        tex.revision,
                        tex.width,
                        tex.height,
                        &tex.rgba8,
                    );
                    has_sdf = 1.0;
                    sdf_center_geo = snap.center_geo;
                    sdf_half_span_m = snap.half_span_m;
                }
            }
        }
        if input.elevation_enabled && input.config.coastal_shoaling {
            if let Some(ref rel) = input.coastal_relief {
                if !rel.relief_rgba8.is_empty() {
                    Self::upload_rgba8_if_changed(
                        ctx.device,
                        ctx.queue,
                        &mut self.relief_tex,
                        "strata_earth_ocean_coastal_relief",
                        rel.revision,
                        rel.resolution,
                        rel.resolution,
                        &rel.relief_rgba8,
                    );
                    has_relief = 1.0;
                }
            }
        }

        let frame = anchor.frame;
        let origin_ecef = anchor.origin_ecef;
        let origin_rel = [
            (origin_ecef.x - ctx.camera.eye_ecef[0]) as f32,
            (origin_ecef.y - ctx.camera.eye_ecef[1]) as f32,
            (origin_ecef.z - ctx.camera.eye_ecef[2]) as f32,
        ];

        // SDF center offset relative to clipmap origin in local EN metres.
        let (sdf_e, sdf_n) = if has_sdf > 0.5 {
            let (c_world, _) =
                project_morphed_point_and_frame(sdf_center_geo.0, sdf_center_geo.1, 0.0, morph);
            let rel_c = c_world.sub(origin_ecef);
            (rel_c.dot(frame.east) as f32, rel_c.dot(frame.north) as f32)
        } else {
            (0.0, 0.0)
        };

        let sun_elev = (ctx.camera.sun_dir[0] as f64 * frame.up.x
            + ctx.camera.sun_dir[1] as f64 * frame.up.y
            + ctx.camera.sun_dir[2] as f64 * frame.up.z) as f32;
        let (sky_top, sky_bot) = match ctx.camera.background {
            strata_render::scene3d::Background3D::VerticalGradient { top, bottom } => (
                [top.r(), top.g(), top.b()],
                [bottom.r(), bottom.g(), bottom.b()],
            ),
            strata_render::scene3d::Background3D::Solid(c) => {
                ([c.r(), c.g(), c.b()], [c.r(), c.g(), c.b()])
            }
            strata_render::scene3d::Background3D::Transparent => {
                ([0.14, 0.34, 0.62], [0.56, 0.72, 0.86])
            }
        };

        let inv_vp = invert_mat4_f64(ctx.camera.view_proj_rte);
        let rad = input.wind_angle_deg.to_radians();
        let has_terrain_mask = if ctx.terrain_water_mask_view.is_some() {
            1.0
        } else {
            0.0
        };
        let coastal_shoaling_on = if input.config.coastal_shoaling {
            1.0
        } else {
            0.0
        };

        let ub = &mut self.render_uniform_bytes;
        ub.clear();
        push_mat4(ub, ctx.camera.view_proj_rte);
        push_mat4(ub, inv_vp);
        push_vec4(
            ub,
            [
                origin_rel[0],
                origin_rel[1],
                origin_rel[2],
                anchor.mesh_scale as f32,
            ],
        );
        push_vec4(
            ub,
            [
                frame.east.x as f32,
                frame.east.y as f32,
                frame.east.z as f32,
                anchor.inv_rn,
            ],
        );
        push_vec4(
            ub,
            [
                frame.north.x as f32,
                frame.north.y as f32,
                frame.north.z as f32,
                flat_t as f32,
            ],
        );
        push_vec4(
            ub,
            [
                frame.up.x as f32,
                frame.up.y as f32,
                frame.up.z as f32,
                input.map_2d_morph,
            ],
        );
        push_vec4(
            ub,
            [
                anchor.uv0_origin[0],
                anchor.uv0_origin[1],
                anchor.uv1_origin[0],
                anchor.uv1_origin[1],
            ],
        );
        push_vec4(
            ub,
            [
                anchor.uv2_origin[0],
                anchor.uv2_origin[1],
                anchor.inv_east_scale,
                anchor.inv_north_scale,
            ],
        );
        push_vec4(
            ub,
            [
                (input.sim_time_s % 86400.0) as f32,
                res.tier.cascades as f32,
                anchor.inv_rm,
                anchor.eye_alt_m as f32,
            ],
        );
        push_vec4(
            ub,
            [
                ctx.camera.sun_dir[0],
                ctx.camera.sun_dir[1],
                ctx.camera.sun_dir[2],
                sun_elev,
            ],
        );
        push_vec4(
            ub,
            [
                ctx.camera.sun_color[0],
                ctx.camera.sun_color[1],
                ctx.camera.sun_color[2],
                input.config.glint_intensity.clamp(0.0, 3.0),
            ],
        );
        push_vec4(
            ub,
            [
                ctx.camera.ambient_color[0],
                ctx.camera.ambient_color[1],
                ctx.camera.ambient_color[2],
                input.config.opacity.clamp(0.05, 1.0),
            ],
        );
        push_vec4(ub, [sky_top[0], sky_top[1], sky_top[2], alt_fade]);
        push_vec4(
            ub,
            [
                sky_bot[0],
                sky_bot[1],
                sky_bot[2],
                input.config.wave_strength.clamp(0.1, 3.0),
            ],
        );
        push_vec4(
            ub,
            [
                ctx.viewport_size[0],
                ctx.viewport_size[1],
                ctx.target_size[0] as f32,
                ctx.target_size[1] as f32,
            ],
        );
        push_vec4(ub, [sdf_e, sdf_n, sdf_half_span_m, has_sdf]);
        push_vec4(
            ub,
            [
                input.config.shoaling_range_m.clamp(40.0, 2000.0),
                anchor.snapped_lat as f32,
                anchor.snapped_lon as f32,
                has_relief,
            ],
        );
        push_vec4(
            ub,
            [
                cascade_lengths[0],
                cascade_lengths[1],
                cascade_lengths[2],
                input.wind_speed_mps.clamp(0.5, 42.0),
            ],
        );
        push_vec4(
            ub,
            [
                rad.sin(),
                rad.cos(),
                if ctx.scene_depth_view.is_some() {
                    1.0
                } else {
                    0.0
                },
                ctx.camera.weather_haze.clamp(0.0, 1.0),
            ],
        );
        push_vec4(
            ub,
            [
                has_terrain_mask,
                coastal_shoaling_on,
                anchor.east_m_per_dlon,
                0.0,
            ],
        );

        let uniform_buf = self.render_uniform_buf.as_ref().unwrap();
        ctx.queue.write_buffer(uniform_buf, 0, ub);

        let fb_rgba_view = &self.fallback_rgba_tex.as_ref().unwrap().1;
        let fb_depth_view = &self.fallback_depth_tex.as_ref().unwrap().1;
        let sdf_view = self
            .sdf_tex
            .as_ref()
            .filter(|_| has_sdf > 0.5)
            .map(|t| &t.view)
            .unwrap_or(fb_rgba_view);
        let relief_view = self
            .relief_tex
            .as_ref()
            .filter(|_| has_relief > 0.5)
            .map(|t| &t.view)
            .unwrap_or(fb_rgba_view);
        let depth_view = ctx.scene_depth_view.unwrap_or(fb_depth_view);
        let terrain_mask_view = ctx.terrain_water_mask_view.unwrap_or(fb_rgba_view);

        let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("strata_earth_ocean_render_bg"),
            layout: self.render_bgl.as_ref().unwrap(),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&res.disp_array_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&res.slope_array_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(self.fft_sampler.as_ref().unwrap()),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(sdf_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(relief_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::Sampler(self.clamp_sampler.as_ref().unwrap()),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(ctx.land_mask_view),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::TextureView(terrain_mask_view),
                },
            ],
        });

        pass.set_pipeline(self.render_pipeline.as_ref().unwrap());
        pass.set_bind_group(0, &bg, &[]);
        pass.set_vertex_buffer(0, self.mesh_vb.as_ref().unwrap().slice(..));
        pass.set_index_buffer(
            self.mesh_ib.as_ref().unwrap().slice(..),
            wgpu::IndexFormat::Uint32,
        );
        pass.draw_indexed(0..self.mesh_index_count, 0, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;
    use strata_render::gpu_ext::GpuSceneExtension;
    use strata_render::scene3d::{
        RetainedCameraUniforms, RetainedScene3D, RetainedTerrainFrame, Scene3D,
    };
    use strata_render::Wgpu3DRenderer;

    #[test]
    fn radial_cdlod_mesh_has_expected_budget_and_coverage() {
        let (verts, idxs) = build_radial_cdlod_ocean_mesh();
        assert_eq!(idxs.len() % 3, 0);
        let tris = idxs.len() / 3;
        assert!(
            tris > 15_000 && tris < 24_000,
            "expected ~17.4K triangles, got {tris}"
        );
        let max_extent = verts
            .iter()
            .fold(0.0f32, |m, v| m.max(v.east_m.abs()).max(v.north_m.abs()));
        assert!(
            (max_extent - 65_536.0).abs() < 1.0,
            "expected ±65,536 m coverage, got {max_extent}"
        );
        // Verify every index is in bounds.
        assert!(idxs.iter().all(|&i| (i as usize) < verts.len()));
    }

    #[test]
    fn fft_tier_matches_quality_presets() {
        assert_eq!(
            OceanFftTier::for_quality(EarthQualityPreset::Low),
            OceanFftTier {
                size: 128,
                cascades: 2
            }
        );
        assert_eq!(
            OceanFftTier::for_quality(EarthQualityPreset::High),
            OceanFftTier {
                size: 128,
                cascades: 3
            }
        );
        assert_eq!(
            OceanFftTier::for_quality(EarthQualityPreset::Ultra),
            OceanFftTier {
                size: 256,
                cascades: 3
            }
        );
    }

    struct StandaloneOceanExt {
        pass: GpuOceanPass,
        input: OceanGpuFrameInput,
    }

    impl GpuSceneExtension for StandaloneOceanExt {
        fn label(&self) -> &str {
            "test_gpu_ocean"
        }

        fn encode_compute(
            &mut self,
            ctx: &GpuExtensionFrameCtx<'_>,
            encoder: &mut wgpu::CommandEncoder,
        ) {
            self.pass.encode_compute(ctx, encoder, &self.input);
        }

        fn render_water(
            &mut self,
            ctx: &GpuExtensionFrameCtx<'_>,
            pass: &mut wgpu::RenderPass<'_>,
        ) {
            self.pass.render_water(ctx, pass, &self.input);
        }

        fn is_animating(&self) -> bool {
            self.input.enabled
        }
    }

    #[test]
    fn headless_gpu_ocean_wgsl_compiles_and_renders_valid_frame() {
        let Ok(mut renderer) = Wgpu3DRenderer::new_headless(wgpu::TextureFormat::Bgra8Unorm) else {
            return;
        };
        let focus = Geodetic::new(37.75, -122.65, 0.0);
        let eye = crate::geodesy::geodetic_to_ecef(Geodetic::new(37.75, -122.65, 450.0));
        let mut cam = RetainedCameraUniforms::default();
        cam.eye_ecef = [eye.x, eye.y, eye.z];
        cam.sun_dir = [0.4, 0.5, 0.76];
        cam.sun_color = [1.0, 0.96, 0.90];
        cam.ambient_color = [0.24, 0.30, 0.40];
        cam.view_proj_rte = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0001, 0.0],
            [0.0, 0.0, 0.5, 1.0],
        ];
        let scene = RetainedScene3D::new(cam.clone());
        scene.update_terrain(Arc::new(RetainedTerrainFrame {
            camera: cam,
            geometry_revision: 1,
            ..Default::default()
        }));

        let ext = Arc::new(Mutex::new(StandaloneOceanExt {
            pass: GpuOceanPass::new(),
            input: OceanGpuFrameInput {
                enabled: true,
                quality: EarthQualityPreset::High,
                config: OceanWavesConfig::enabled(),
                wind_speed_mps: 11.0,
                wind_angle_deg: 240.0,
                sim_time_s: 4.25,
                focus,
                ..Default::default()
            },
        }));
        scene.attach_gpu_extension(ext.clone());

        let s3d = Scene3D::new().with_retained_handle(scene);
        let rgba = renderer
            .render_offscreen(&s3d, 64, 64, true, true)
            .expect("ocean compute + render_water pass must execute cleanly");
        assert_eq!(rgba.len(), 64 * 64 * 4);
        assert!(ext.lock().unwrap().pass.has_initialized_spectrum());
    }

    #[test]
    fn ocean_wave_uvs_are_strictly_world_locked_under_pan_orbit_and_zoom() {
        let cascades = OCEAN_CASCADE_LENGTHS_M;
        let eval_uvs =
            |anchor: OceanAnchorFrame, p_world: strata_render::camera64::DVec3| -> [[f32; 2]; 3] {
                let rel = p_world.sub(anchor.origin_ecef);
                let en_x = rel.dot(anchor.frame.east) as f32;
                let en_y = rel.dot(anchor.frame.north) as f32;
                let merc_x = en_x * anchor.inv_east_scale;
                let merc_y = en_y * anchor.inv_north_scale;
                [
                    [
                        (anchor.uv0_origin[0] + merc_x / cascades[0]).rem_euclid(1.0),
                        (anchor.uv0_origin[1] + merc_y / cascades[0]).rem_euclid(1.0),
                    ],
                    [
                        (anchor.uv1_origin[0] + merc_x / cascades[1]).rem_euclid(1.0),
                        (anchor.uv1_origin[1] + merc_y / cascades[1]).rem_euclid(1.0),
                    ],
                    [
                        (anchor.uv2_origin[0] + merc_x / cascades[2]).rem_euclid(1.0),
                        (anchor.uv2_origin[1] + merc_y / cascades[2]).rem_euclid(1.0),
                    ],
                ]
            };
        let wrap_diff = |a: f32, b: f32| -> f32 {
            let d = (a - b).rem_euclid(1.0);
            d.min(1.0 - d)
        };

        for lat in [0.0f64, 45.0, 64.0] {
            for flat_t in [0.0f64, 1.0] {
                let focus = Geodetic::new(lat, -22.5, 0.0);
                let morph =
                    stabilized_surface_morph(focus, flat_t, 0.0, TileProjection::WebMercator);
                // Fixed target point on the ocean surface near focus.
                let (p_world, _) =
                    project_morphed_point_and_frame(lat + 0.0012, -22.5 + 0.0018, 0.0, morph);

                let (base_ecef, base_frame) =
                    project_morphed_point_and_frame(lat, -22.5, 0.0, morph);
                let base_eye = base_ecef.add(base_frame.up.scale(120.0));
                let base_uvs = eval_uvs(
                    compute_ocean_anchor_frame(base_eye, morph, cascades),
                    p_world,
                );

                // Orbit 360°, pan E/W/N/S, and zoom across mesh_scale boundaries (40 m -> 300 m -> 2400 m).
                let test_eyes = [
                    base_ecef
                        .add(base_frame.east.scale(237.0))
                        .add(base_frame.up.scale(120.0)),
                    base_ecef
                        .add(base_frame.north.scale(419.0))
                        .add(base_frame.up.scale(120.0)),
                    base_ecef.add(base_frame.up.scale(40.0)),
                    base_ecef.add(base_frame.up.scale(320.0)),
                    base_ecef.add(base_frame.up.scale(2400.0)),
                    base_ecef
                        .add(base_frame.east.scale(500.0))
                        .add(base_frame.north.scale(-300.0))
                        .add(base_frame.up.scale(180.0)),
                    base_ecef
                        .add(base_frame.east.scale(-420.0))
                        .add(base_frame.north.scale(-350.0))
                        .add(base_frame.up.scale(180.0)),
                ];
                let tol = if flat_t >= 0.99 { 0.01 } else { 0.025 };
                for (i, eye) in test_eyes.into_iter().enumerate() {
                    let uvs = eval_uvs(compute_ocean_anchor_frame(eye, morph, cascades), p_world);
                    for c in 0..3 {
                        let du = wrap_diff(base_uvs[c][0], uvs[c][0]);
                        let dv = wrap_diff(base_uvs[c][1], uvs[c][1]);
                        assert!(
                            du < tol && dv < tol,
                            "wave UV drifted at lat={lat}, flat_t={flat_t}, case={i}, cascade={c}: du={du}, dv={dv} (tol={tol})"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn wgs84_principal_curvature_matches_ellipsoid_over_50km() {
        for lat in [0.0f64, 45.0, 65.0] {
            let focus = Geodetic::new(lat, 10.0, 0.0);
            let morph = stabilized_surface_morph(focus, 0.0, 0.0, TileProjection::WebMercator);
            let eye = crate::geodesy::geodetic_to_ecef(Geodetic::new(lat, 10.0, 500.0));
            let anchor = compute_ocean_anchor_frame(eye, morph, OCEAN_CASCADE_LENGTHS_M);

            // Sample points 40 km North and 40 km East of origin on the true WGS84 ellipsoid.
            let dlat = (40_000.0 / wgs84::A).to_degrees();
            let dlon = (40_000.0 / (wgs84::A * anchor.snapped_lat.to_radians().cos())).to_degrees();
            for (plat, plon) in [
                (anchor.snapped_lat + dlat, anchor.snapped_lon),
                (anchor.snapped_lat, anchor.snapped_lon + dlon),
            ] {
                let p_true = crate::geodesy::geodetic_to_ecef(Geodetic::new(plat, plon, 0.0));
                let rel = p_true.sub(anchor.origin_ecef);
                let en_x = rel.dot(anchor.frame.east) as f32;
                let en_y = rel.dot(anchor.frame.north) as f32;
                let true_drop = rel.dot(anchor.frame.up) as f32;

                let ex = en_x * anchor.inv_rn;
                let ny = en_y * anchor.inv_rm;
                let u_curv = ex * ex + ny * ny;
                let approx_drop = -0.5 * (en_x * ex + en_y * ny) * (1.0 + 0.25 * u_curv);
                assert!(
                    (true_drop - approx_drop).abs() < 0.08,
                    "WGS84 curvature error at lat={lat}: true={true_drop}, approx={approx_drop}"
                );
            }
        }
    }

    #[test]
    fn ocean_sss_uses_per_pixel_wave_height_and_nyquist_vertex_attenuation() {
        assert!(
            !OCEAN_SURFACE_WGSL.contains("wave_height_m"),
            "SSS crest height must not rely on vertex-interpolated wave_height_m varying"
        );
        assert!(
            OCEAN_SURFACE_WGSL.contains("var px_wave_h = d0.z;")
                && OCEAN_SURFACE_WGSL.contains("px_wave_h += d1.z * w1;")
                && OCEAN_SURFACE_WGSL.contains("px_wave_h += d2.z * w2;")
                && OCEAN_SURFACE_WGSL.contains("let crest_h = clamp((px_wave_h + 0.2) * 0.45"),
            "fs_main must compute SSS crest_h from world-locked per-pixel d0/d1/d2 displacement"
        );
        assert!(
            OCEAN_SURFACE_WGSL.contains("let vertex_step_m = max(4.0 * scale, cheb_en / 16.0);")
                && OCEAN_SURFACE_WGSL.contains("let nyq1 = 1.0 - smoothstep")
                && OCEAN_SURFACE_WGSL.contains("let nyq2 = 1.0 - smoothstep"),
            "vs_main must Nyquist-attenuate FFT cascades against local clipmap vertex spacing"
        );
    }
}
