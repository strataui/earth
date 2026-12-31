use std::sync::Arc;

use crate::geodesy::{
    morphed_east_cos_scale, project_morphed_point_and_frame, unproject_morphed_surface_lat_lon,
    wgs84, wrap_longitude, Geodetic, LocalFrame, SurfaceMorphParams, TileProjection,
};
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
