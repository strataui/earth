//! General-purpose 2D Euclidean surface-proximity & land-distance field queries.
//!
//! Backed by an exact O(N) Felzenszwalb-Huttenlocher 2D Euclidean Distance Transform (EDT)
//! over a local geodetic window. Provides lock-free, O(1) bilinear distance-to-land sampling,
//! shoreward/offshore/contour-tangent unit vectors, distance-band verification and projection,
//! and deterministic land-distance contour tracing.

use std::sync::Arc;

use crate::geodesy::{offset_geodetic_enu_m, wgs84, wrap_longitude, Geodetic};

/// Point sample describing local surface water classification, terrain height, and
/// proximity/orientation relative to the nearest land boundary.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfaceProximitySample {
    /// Non-land water confidence in `[0.0, 1.0]`.
    pub water_weight: f32,
    /// Terrain elevation in metres above the WGS84 ellipsoid (`0.0` when unavailable).
    pub elevation_m: f64,
    /// Bilinearly interpolated Euclidean distance to nearest land in metres, or `None`
    /// when no land exists within the backing field window (or no field is available).
    pub distance_to_land_m: Option<f32>,
    /// Distance in metres from the queried point to the nearest edge of the backing field window.
    pub edge_margin_m: f32,
    /// `true` when `distance_to_land_m` is strictly less than `edge_margin_m`, guaranteeing
    /// the nearest land point lies inside the window and is not clipped by the boundary.
    pub is_interior_exact: bool,
    /// Unit horizontal EN vector `[east, north]` pointing TOWARD the nearest land cell
    /// (`[0.0, 0.0]` when undefined).
    pub toward_land_en: [f32; 2],
    /// Unit horizontal EN vector `[east, north]` pointing AWAY from the nearest land cell.
    pub away_from_land_en: [f32; 2],
    /// Unit horizontal EN vector `[east, north]` tangent (parallel) to the nearest land boundary.
    pub contour_tangent_en: [f32; 2],
    /// Grid cell spacing of the backing distance field in metres (`0.0` for point-only fallbacks).
    pub cell_size_m: f32,
    /// `true` when backed by a lower-resolution motion-draft field awaiting settle refinement.
    pub is_draft: bool,
}

impl SurfaceProximitySample {
    /// Returns `true` when `water_weight >= 0.5`.
    #[inline]
    pub fn is_water(&self) -> bool {
        self.water_weight >= 0.5
    }
}

/// Output of the shared O(N) 2D Euclidean Distance Transform pass.
pub(crate) struct SurfaceEdtOutput {
    pub(crate) water_mask: Vec<f32>,
    pub(crate) dist_m: Vec<f32>,
    pub(crate) toward_land_en: Vec<[f32; 2]>,
    pub(crate) has_water: bool,
    pub(crate) has_land: bool,
}

/// 1D squared Euclidean Distance Transform (Felzenszwalb & Huttenlocher, O(N) exact).
pub(crate) fn edt_1d(f: &[f32], out: &mut [f32], v: &mut [usize], z: &mut [f32]) {
    let n = f.len();
    if n == 0 {
        return;
    }
    let mut k = 0usize;
    v[0] = 0;
    z[0] = f32::NEG_INFINITY;
    z[1] = f32::INFINITY;

    for q in 1..n {
        let fq = f[q];
        loop {
            let vk = v[k];
            let s = ((fq + (q * q) as f32) - (f[vk] + (vk * vk) as f32))
                / (2.0 * (q as f32 - vk as f32));
            if s <= z[k] {
                if k == 0 {
                    z[0] = f32::NEG_INFINITY;
                    break;
                }
                k -= 1;
            } else {
                k += 1;
                v[k] = q;
                z[k] = s;
                z[k + 1] = f32::INFINITY;
                break;
            }
        }
    }

    let mut k = 0usize;
    for (q, dst) in out.iter_mut().enumerate().take(n) {
        while z[k + 1] < q as f32 {
            k += 1;
        }
        let d = q as f32 - v[k] as f32;
        *dst = d * d + f[v[k]];
    }
}

/// Computes exact O(N) Euclidean distances to nearest land (`water_grid[idx] < 0.45`) in metres
/// and normalized shoreward gradient vectors over a `width x height` grid (`x` East, `y` North).
pub(crate) fn compute_surface_edt(
    water_grid: &[f32],
    width: usize,
    height: usize,
    cell_size_x_m: f32,
    cell_size_y_m: f32,
) -> SurfaceEdtOutput {
    let n = width.saturating_mul(height);
    if n == 0 || water_grid.len() < n {
        return SurfaceEdtOutput {
            water_mask: Vec::new(),
            dist_m: Vec::new(),
            toward_land_en: Vec::new(),
            has_water: false,
            has_land: false,
        };
    }

    const INF: f32 = 1.0e14;
    let dx = cell_size_x_m.max(1e-3);
    let dy = cell_size_y_m.max(1e-3);
    let dx2 = dx * dx;
    let dy2 = dy * dy;
    let inv_dy2 = 1.0 / dy2;

    let mut water_mask = Vec::with_capacity(n);
    let mut has_water = false;
    let mut has_land = false;
    for &raw in &water_grid[..n] {
        let w = raw.clamp(0.0, 1.0);
        if w > 0.05 {
            has_water = true;
        }
        if w < 0.45 {
            has_land = true;
        }
        water_mask.push(w);
    }

    if !has_land {
        return SurfaceEdtOutput {
            water_mask,
            dist_m: vec![f32::INFINITY; n],
            toward_land_en: vec![[0.0, 0.0]; n],
            has_water,
            has_land: false,
        };
    }

    let max_dim = width.max(height);
    let mut row_in = vec![0.0f32; max_dim];
    let mut row_out = vec![0.0f32; max_dim];
    let mut v_buf = vec![0usize; max_dim + 1];
    let mut z_buf = vec![0.0f32; max_dim + 2];

    let mut d2_m = vec![INF; n];
    // Pass 1: horizontal 1D EDT per row (land cells have initial squared distance 0).
    for y in 0..height {
        let base = y * width;
        for x in 0..width {
            row_in[x] = if water_mask[base + x] < 0.45 {
                0.0
            } else {
                INF
            };
        }
        edt_1d(
            &row_in[..width],
            &mut row_out[..width],
            &mut v_buf,
            &mut z_buf,
        );
        for x in 0..width {
            let sq = row_out[x];
            d2_m[base + x] = if sq >= INF * 0.5 { INF } else { sq * dx2 };
        }
    }

    // Pass 2: vertical 1D EDT per column (scaled to metres via dy^2).
    let mut dist_m = vec![0.0f32; n];
    for x in 0..width {
        for y in 0..height {
            let sq_m = d2_m[y * width + x];
            row_in[y] = if sq_m >= INF * 0.5 {
                INF
            } else {
                sq_m * inv_dy2
            };
        }
        edt_1d(
            &row_in[..height],
            &mut row_out[..height],
            &mut v_buf,
            &mut z_buf,
        );
        for y in 0..height {
            let sq = row_out[y];
            dist_m[y * width + x] = if sq >= INF * 0.5 {
                f32::INFINITY
            } else {
                (sq.max(0.0) * dy2).sqrt()
            };
        }
    }

    let mut toward_land_en = vec![[0.0f32; 2]; n];
    for y in 0..height {
        let y0 = y.saturating_sub(1);
        let y1 = (y + 1).min(height - 1);
        let span_y = ((y1 - y0).max(1) as f32) * dy;
        for x in 0..width {
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(width - 1);
            let span_x = ((x1 - x0).max(1) as f32) * dx;
            let idx = y * width + x;
            let d_x0 = dist_m[y * width + x0];
            let d_x1 = dist_m[y * width + x1];
            let d_y0 = dist_m[y0 * width + x];
            let d_y1 = dist_m[y1 * width + x];
            if !d_x0.is_finite() || !d_x1.is_finite() || !d_y0.is_finite() || !d_y1.is_finite() {
                continue;
            }
            // Gradient points AWAY from land -> negate to obtain unit vector TOWARD nearest land.
            let gx = (d_x1 - d_x0) / span_x;
            let gy = (d_y1 - d_y0) / span_y;
            let glen = gx.hypot(gy);
            if glen > 1e-4 {
                toward_land_en[idx] = [-gx / glen, -gy / glen];
            }
        }
    }

    SurfaceEdtOutput {
        water_mask,
        dist_m,
        toward_land_en,
        has_water,
        has_land,
    }
}

struct SurfaceDistanceFieldData {
    center_lat_deg: f64,
    center_lon_deg: f64,
    center_cos_lat: f64,
    half_span_m: f32,
    width: usize,
    height: usize,
    cell_size_m: f32,
    revision: u64,
    is_draft: bool,
    has_water: bool,
    has_land: bool,
    water_mask: Vec<f32>,
    dist_m: Vec<f32>,
    toward_land_en: Vec<[f32; 2]>,
}

/// Immutable, cheaply cloneable (`Arc`-backed) read-only handle to a 2D Euclidean
/// distance-to-land field covering a local geodetic window.
#[derive(Clone)]
pub struct SurfaceDistanceField {
    inner: Arc<SurfaceDistanceFieldData>,
}

impl std::fmt::Debug for SurfaceDistanceField {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SurfaceDistanceField")
            .field("center_geo", &self.center_geo())
            .field("half_span_m", &self.half_span_m())
            .field("resolution", &self.resolution())
            .field("cell_size_m", &self.cell_size_m())
            .field("revision", &self.revision())
            .field("is_draft", &self.is_draft())
            .field("has_water", &self.has_water())
            .field("has_land", &self.has_land())
            .finish()
    }
}

impl SurfaceDistanceField {
    /// Internal constructor wrapping an already-computed [`SurfaceEdtOutput`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_edt_output(
        center_lat_deg: f64,
        center_lon_deg: f64,
        half_span_m: f32,
        width: usize,
        height: usize,
        revision: u64,
        is_draft: bool,
        edt: SurfaceEdtOutput,
    ) -> Self {
        let clamped_lat = center_lat_deg.clamp(-84.9, 84.9);
        let wrapped_lon = wrap_longitude(center_lon_deg);
        let cos_lat = clamped_lat.to_radians().cos().abs().max(0.20);
        let safe_half = half_span_m.max(1.0);
        let min_dim = width.min(height).max(1) as f32;
        let cell_size_m = (2.0 * safe_half) / min_dim;
        Self {
            inner: Arc::new(SurfaceDistanceFieldData {
                center_lat_deg: clamped_lat,
                center_lon_deg: wrapped_lon,
                center_cos_lat: cos_lat,
                half_span_m: safe_half,
                width,
                height,
                cell_size_m,
                revision,
                is_draft,
                has_water: edt.has_water,
                has_land: edt.has_land,
                water_mask: edt.water_mask,
                dist_m: edt.dist_m,
                toward_land_en: edt.toward_land_en,
            }),
        }
    }

    /// Constructs a standalone [`SurfaceDistanceField`] from any `width x height` water-mask
    /// grid (`water_mask[y * width + x] in [0.0..=1.0]`, `x` increasing East, `y` increasing North).
    pub fn from_water_mask(
        center: Geodetic,
        half_span_m: f32,
        width: usize,
        height: usize,
        water_mask: &[f32],
    ) -> Self {
        let safe_half = half_span_m.max(1.0);
        let dx = if width > 0 {
            (2.0 * safe_half) / (width as f32)
        } else {
            1.0
        };
        let dy = if height > 0 {
            (2.0 * safe_half) / (height as f32)
        } else {
            1.0
        };
        let edt = compute_surface_edt(water_mask, width, height, dx, dy);
        Self::from_edt_output(
            center.lat_deg,
            center.lon_deg,
            safe_half,
            width,
            height,
            1,
            false,
            edt,
        )
    }

    /// Returns `(center_lat_deg, center_lon_deg)` of the field window.
    #[inline]
    pub fn center_geo(&self) -> (f64, f64) {
        (self.inner.center_lat_deg, self.inner.center_lon_deg)
    }

    /// Half-width / half-height of the square window in metres.
    #[inline]
    pub fn half_span_m(&self) -> f32 {
        self.inner.half_span_m
    }

    /// Grid dimensions `(width, height)`.
    #[inline]
    pub fn resolution(&self) -> (u32, u32) {
        (self.inner.width as u32, self.inner.height as u32)
    }

    /// Spatial resolution of one grid cell in metres.
    #[inline]
    pub fn cell_size_m(&self) -> f32 {
        self.inner.cell_size_m
    }

    /// Monotonically increasing revision number published by the producer.
    #[inline]
    pub fn revision(&self) -> u64 {
        self.inner.revision
    }

    /// Returns `true` when this snapshot is a motion-throttled draft awaiting settle refinement.
    #[inline]
    pub fn is_draft(&self) -> bool {
        self.inner.is_draft
    }

    /// Returns `true` when at least one water cell was observed in the window.
    #[inline]
    pub fn has_water(&self) -> bool {
        self.inner.has_water
    }

    /// Returns `true` when at least one land cell was observed in the window.
    #[inline]
    pub fn has_land(&self) -> bool {
        self.inner.has_land
    }

    /// Returns `true` when `(lat_deg, lon_deg)` falls inside this field's spatial window.
    #[inline]
    pub fn contains(&self, lat_deg: f64, lon_deg: f64) -> bool {
        if self.inner.width == 0 || self.inner.height == 0 {
            return false;
        }
        let dlat_m = (lat_deg - self.inner.center_lat_deg).to_radians() * wgs84::A;
        let dlon_m = wrap_longitude(lon_deg - self.inner.center_lon_deg).to_radians()
            * wgs84::A
            * self.inner.center_cos_lat;
        let half = self.inner.half_span_m as f64;
        dlat_m.abs() <= half && dlon_m.abs() <= half
    }

    /// Performs an O(1) lock-free bilinear surface-proximity query at `(lat_deg, lon_deg)`.
    ///
    /// Returns `None` if `(lat_deg, lon_deg)` lies outside this field's window.
    pub fn sample(&self, lat_deg: f64, lon_deg: f64) -> Option<SurfaceProximitySample> {
        let d = &self.inner;
        if d.width == 0 || d.height == 0 || d.water_mask.len() < d.width * d.height {
            return None;
        }

        let dlat_m = (lat_deg - d.center_lat_deg).to_radians() * wgs84::A;
        let dlon_m =
            wrap_longitude(lon_deg - d.center_lon_deg).to_radians() * wgs84::A * d.center_cos_lat;
        let half = d.half_span_m as f64;
        if !dlat_m.is_finite() || !dlon_m.is_finite() || dlat_m.abs() > half || dlon_m.abs() > half
        {
            return None;
        }

        let edge_margin_m = (half - dlat_m.abs()).min(half - dlon_m.abs()).max(0.0) as f32;

        let u = (dlon_m / (2.0 * half) + 0.5) * (d.width as f64) - 0.5;
        let v = (dlat_m / (2.0 * half) + 0.5) * (d.height as f64) - 0.5;
        let fx = u.clamp(0.0, (d.width - 1) as f64);
        let fy = v.clamp(0.0, (d.height - 1) as f64);
        let x0 = fx.floor() as usize;
        let y0 = fy.floor() as usize;
        let x1 = (x0 + 1).min(d.width - 1);
        let y1 = (y0 + 1).min(d.height - 1);
        let tx = (fx - x0 as f64) as f32;
        let ty = (fy - y0 as f64) as f32;

        let w00 = (1.0 - tx) * (1.0 - ty);
        let w10 = tx * (1.0 - ty);
        let w01 = (1.0 - tx) * ty;
        let w11 = tx * ty;

        let i00 = y0 * d.width + x0;
        let i10 = y0 * d.width + x1;
        let i01 = y1 * d.width + x0;
        let i11 = y1 * d.width + x1;

        let water_weight = (d.water_mask[i00] * w00
            + d.water_mask[i10] * w10
            + d.water_mask[i01] * w01
            + d.water_mask[i11] * w11)
            .clamp(0.0, 1.0);

        let (distance_to_land_m, is_interior_exact, toward_land_en) = if d.has_land {
            let d00 = d.dist_m[i00];
            let d10 = d.dist_m[i10];
            let d01 = d.dist_m[i01];
            let d11 = d.dist_m[i11];
            let dist = if d00.is_finite() && d10.is_finite() && d01.is_finite() && d11.is_finite() {
                Some((d00 * w00 + d10 * w10 + d01 * w01 + d11 * w11).max(0.0))
            } else {
                None
            };
            let g00 = d.toward_land_en[i00];
            let g10 = d.toward_land_en[i10];
            let g01 = d.toward_land_en[i01];
            let g11 = d.toward_land_en[i11];
            let ge = g00[0] * w00 + g10[0] * w10 + g01[0] * w01 + g11[0] * w11;
            let gn = g00[1] * w00 + g10[1] * w10 + g01[1] * w01 + g11[1] * w11;
            let glen = ge.hypot(gn);
            let dir = if glen > 1e-4 {
                [ge / glen, gn / glen]
            } else {
                [0.0, 0.0]
            };
            let exact = dist.is_some_and(|dm| dm < edge_margin_m);
            (dist, exact, dir)
        } else {
            (None, false, [0.0, 0.0])
        };

        let away_from_land_en = [-toward_land_en[0], -toward_land_en[1]];
        let contour_tangent_en = [-toward_land_en[1], toward_land_en[0]];

        Some(SurfaceProximitySample {
            water_weight,
            elevation_m: 0.0,
            distance_to_land_m,
            edge_margin_m,
            is_interior_exact,
            toward_land_en,
            away_from_land_en,
            contour_tangent_en,
            cell_size_m: d.cell_size_m,
            is_draft: d.is_draft,
        })
    }

    /// Returns `true` when `(lat_deg, lon_deg)` lies strictly interior to the field, has
    /// `water_weight >= min_water_weight`, and has distance to nearest land in
    /// `[min_dist_m, max_dist_m]`.
    #[inline]
    pub fn is_in_land_distance_band(
        &self,
        lat_deg: f64,
        lon_deg: f64,
        min_dist_m: f32,
        max_dist_m: f32,
        min_water_weight: f32,
    ) -> bool {
        let Some(s) = self.sample(lat_deg, lon_deg) else {
            return false;
        };
        let min_d = min_dist_m.max(0.0);
        let max_d = max_dist_m.max(min_d);
        s.water_weight >= min_water_weight
            && s.is_interior_exact
            && s.distance_to_land_m
                .is_some_and(|dm| dm >= min_d && dm <= max_d)
    }

    /// Deterministically projects `candidate` into `[min_dist_m, max_dist_m]` from the nearest
    /// land boundary by following the field's distance gradient for up to `max_steps` iterations.
    ///
    /// Returns `Some((projected_position, sample))` when the final position satisfies
    /// `water_weight >= min_water_weight`, `is_interior_exact`, and `distance_to_land_m` in
    /// `[min_dist_m, max_dist_m]`. Returns `None` if the candidate cannot be projected within
    /// `max_steps` or lies in a pure-land or open-water-only window.
    pub fn project_to_land_distance_band(
        &self,
        candidate: Geodetic,
        min_dist_m: f32,
        max_dist_m: f32,
        min_water_weight: f32,
        max_steps: u32,
    ) -> Option<(Geodetic, SurfaceProximitySample)> {
        if !self.inner.has_land || !self.inner.has_water {
            return None;
        }
        let min_d = min_dist_m.max(0.0);
        let max_d = max_dist_m.max(min_d);
        let target_d = if max_d.is_finite() && max_d <= self.inner.half_span_m {
            0.5 * (min_d + max_d)
        } else {
            min_d + self.inner.cell_size_m.max(10.0)
        };

        let mut pos = candidate;
        let max_step_m = (self.inner.half_span_m * 0.45).max(self.inner.cell_size_m);
        let diag = std::f64::consts::FRAC_1_SQRT_2;
        let probe_dirs: [[f64; 2]; 8] = [
            [1.0, 0.0],
            [diag, diag],
            [0.0, 1.0],
            [-diag, diag],
            [-1.0, 0.0],
            [-diag, -diag],
            [0.0, -1.0],
            [diag, -diag],
        ];

        for _ in 0..=max_steps {
            let s = self.sample(pos.lat_deg, pos.lon_deg)?;
            let dm = s.distance_to_land_m?;
            if s.water_weight >= min_water_weight
                && s.is_interior_exact
                && dm >= min_d
                && dm <= max_d
            {
                return Some((pos, s));
            }
            if max_steps == 0 {
                return None;
            }

            let need_offshore = dm < min_d || s.water_weight < min_water_weight;
            let raw_dir = if need_offshore {
                s.away_from_land_en
            } else {
                s.toward_land_en
            };
            let dir_len = raw_dir[0].hypot(raw_dir[1]);

            let (dir_e, dir_n, step_m) = if dir_len > 1e-3 {
                let desired = if need_offshore {
                    (target_d - dm).max(self.inner.cell_size_m * 0.65)
                } else {
                    (dm - target_d).max(self.inner.cell_size_m * 0.5)
                };
                (
                    (raw_dir[0] / dir_len) as f64,
                    (raw_dir[1] / dir_len) as f64,
                    desired.min(max_step_m) as f64,
                )
            } else if need_offshore {
                // Candidate sits directly on land (`dist == 0`): probe 8 deterministic directions
                // to find the steepest ascent into water.
                let probe_r = (self.inner.cell_size_m * 1.5).max(15.0) as f64;
                let mut best: Option<([f64; 2], f32)> = None;
                for dir in probe_dirs {
                    let p = offset_geodetic_enu_m(pos, dir[0] * probe_r, dir[1] * probe_r, 0.0);
                    if let Some(ps) = self.sample(p.lat_deg, p.lon_deg) {
                        let score = ps.distance_to_land_m.unwrap_or(0.0) + ps.water_weight * 5.0;
                        if score > 0.5 && best.is_none_or(|(_, bs)| score > bs) {
                            best = Some((dir, score));
                        }
                    }
                }
                let (best_dir, _) = best?;
                (best_dir[0], best_dir[1], probe_r)
            } else {
                return None;
            };

            pos = offset_geodetic_enu_m(pos, dir_e * step_m, dir_n * step_m, 0.0);
        }

        let final_s = self.sample(pos.lat_deg, pos.lon_deg)?;
        let dm = final_s.distance_to_land_m?;
        if final_s.water_weight >= min_water_weight
            && final_s.is_interior_exact
            && dm >= min_d
            && dm <= max_d
        {
            Some((pos, final_s))
        } else {
            None
        }
    }

    /// Traces a deterministic polyline parallel to the nearest land boundary through `start`,
    /// marching up to `steps_each_side` segments of length `step_m` in both directions while
    /// maintaining `target_dist_m ± band_tolerance_m` from nearest land and
    /// `water_weight >= min_water_weight`.
    pub fn trace_land_distance_contour(
        &self,
        start: Geodetic,
        target_dist_m: f32,
        band_tolerance_m: f32,
        step_m: f64,
        steps_each_side: usize,
        min_water_weight: f32,
    ) -> Vec<Geodetic> {
        if !self.inner.has_land || !self.inner.has_water || step_m <= 1e-3 {
            return Vec::new();
        }
        let target = target_dist_m.max(0.0);
        let tol = band_tolerance_m.max(self.inner.cell_size_m * 0.5).max(1.0);
        let min_d = (target - tol).max(0.0);
        let max_d = target + tol;

        let Some(start_s) = self.sample(start.lat_deg, start.lon_deg) else {
            return Vec::new();
        };
        let Some(start_dm) = start_s.distance_to_land_m else {
            return Vec::new();
        };
        if start_s.water_weight < min_water_weight
            || !start_s.is_interior_exact
            || start_dm < min_d
            || start_dm > max_d
        {
            return Vec::new();
        }
        let start_tan = start_s.contour_tangent_en;
        if start_tan[0].hypot(start_tan[1]) < 1e-3 {
            return vec![start];
        }

        let march = |sign: f64| -> Vec<Geodetic> {
            let mut pts = Vec::with_capacity(steps_each_side);
            let mut cur = start;
            let mut prev_dir = [start_tan[0] as f64 * sign, start_tan[1] as f64 * sign];
            for _ in 0..steps_each_side {
                let Some(s) = self.sample(cur.lat_deg, cur.lon_deg) else {
                    break;
                };
                let mut te = s.contour_tangent_en[0] as f64 * sign;
                let mut tn = s.contour_tangent_en[1] as f64 * sign;
                let tlen = te.hypot(tn);
                if tlen < 1e-3 {
                    break;
                }
                te /= tlen;
                tn /= tlen;
                // Keep consistent march orientation across smooth bends, stop on sharp cusps.
                let dot = te * prev_dir[0] + tn * prev_dir[1];
                if dot < 0.0 {
                    te = -te;
                    tn = -tn;
                }
                if (te * prev_dir[0] + tn * prev_dir[1]) < 0.25 {
                    break;
                }

                // Midpoint RK2 tangent step for smooth curvature tracking.
                let mid = offset_geodetic_enu_m(cur, te * step_m * 0.5, tn * step_m * 0.5, 0.0);
                let (step_e, step_n) = if let Some(ms) = self.sample(mid.lat_deg, mid.lon_deg) {
                    let mut mte = ms.contour_tangent_en[0] as f64 * sign;
                    let mut mtn = ms.contour_tangent_en[1] as f64 * sign;
                    let mlen = mte.hypot(mtn);
                    if mlen > 1e-3 {
                        mte /= mlen;
                        mtn /= mlen;
                        if mte * te + mtn * tn < 0.0 {
                            mte = -mte;
                            mtn = -mtn;
                        }
                        if mte * prev_dir[0] + mtn * prev_dir[1] >= 0.25 {
                            (mte, mtn)
                        } else {
                            (te, tn)
                        }
                    } else {
                        (te, tn)
                    }
                } else {
                    (te, tn)
                };

                let mut next = offset_geodetic_enu_m(cur, step_e * step_m, step_n * step_m, 0.0);
                // Radial correction back toward `target_dist_m`.
                if let Some(ns) = self.sample(next.lat_deg, next.lon_deg) {
                    if let Some(ndm) = ns.distance_to_land_m {
                        let err = (ndm - target) as f64;
                        let corr = err.clamp(-step_m * 0.65, step_m * 0.65);
                        let g = ns.toward_land_en;
                        if g[0].hypot(g[1]) > 1e-3 && corr.abs() > 0.25 {
                            next = offset_geodetic_enu_m(
                                next,
                                g[0] as f64 * corr,
                                g[1] as f64 * corr,
                                0.0,
                            );
                        }
                    }
                }

                let Some(ver) = self.sample(next.lat_deg, next.lon_deg) else {
                    break;
                };
                let Some(vdm) = ver.distance_to_land_m else {
                    break;
                };
                if ver.water_weight < min_water_weight
                    || !ver.is_interior_exact
                    || vdm < min_d
                    || vdm > max_d
                {
                    break;
                }
                pts.push(next);
                prev_dir = [step_e, step_n];
                cur = next;
            }
            pts
        };

        let mut backward = march(-1.0);
        let forward = march(1.0);
        backward.reverse();
        let mut out = Vec::with_capacity(backward.len() + 1 + forward.len());
        out.extend(backward);
        out.push(start);
        out.extend(forward);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geodesy::geodetic_distance_m;

    #[test]
    fn straight_shoreline_distance_and_vectors_are_exact() {
        let res = 128usize;
        let half_span_m = 1_280.0f32; // cell_size_m = 20 m
        let center = Geodetic::new(37.8, -122.4, 0.0);
        // West half (x < 64) is land (0.0); East half (x >= 64) is water (1.0).
        let mut mask = vec![0.0f32; res * res];
        for y in 0..res {
            for x in 64..res {
                mask[y * res + x] = 1.0;
            }
        }
        let field = SurfaceDistanceField::from_water_mask(center, half_span_m, res, res, &mask);
        assert!(field.has_land());
        assert!(field.has_water());
        assert!((field.cell_size_m() - 20.0).abs() < 1e-4);

        // Query 160 m east of center (land edge sits at x=63 center = -10 m, so distance ~ 170 m).
        let pt = offset_geodetic_enu_m(center, 160.0, 0.0, 0.0);
        let sample = field.sample(pt.lat_deg, pt.lon_deg).expect("inside field");
        assert!(sample.is_water());
        assert!(sample.is_interior_exact);
        let dist = sample.distance_to_land_m.expect("distance present");
        assert!(
            (dist - 170.0).abs() <= 12.0,
            "expected ~170 m from shoreline, got {dist}"
        );
        // Nearest land is directly West (-X), so away is East (+X), contour tangent is North/South.
        assert!(
            sample.toward_land_en[0] < -0.95 && sample.toward_land_en[1].abs() < 0.1,
            "toward_land_en should point West: {:?}",
            sample.toward_land_en
        );
        assert!(
            sample.away_from_land_en[0] > 0.95 && sample.away_from_land_en[1].abs() < 0.1,
            "away_from_land_en should point East: {:?}",
            sample.away_from_land_en
        );
        assert!(
            sample.contour_tangent_en[1].abs() > 0.95 && sample.contour_tangent_en[0].abs() < 0.1,
            "contour_tangent_en should align North/South: {:?}",
            sample.contour_tangent_en
        );

        // Query near far eastern edge (1220 m east): edge_margin ~ 60 m < dist ~ 1230 m -> not interior exact.
        let near_edge = offset_geodetic_enu_m(center, 1_220.0, 0.0, 0.0);
        let edge_s = field.sample(near_edge.lat_deg, near_edge.lon_deg).unwrap();
        assert!(!edge_s.is_interior_exact);
    }

    #[test]
    fn project_to_land_distance_band_converges_from_near_and_far() {
        let res = 128usize;
        let half_span_m = 1_280.0f32;
        let center = Geodetic::new(37.8, -122.4, 0.0);
        let mut mask = vec![0.0f32; res * res];
        for y in 0..res {
            for x in 64..res {
                mask[y * res + x] = 1.0;
            }
        }
        let field = SurfaceDistanceField::from_water_mask(center, half_span_m, res, res, &mask);

        // Candidate too close to shore (~30 m offshore)
        let too_close = offset_geodetic_enu_m(center, 20.0, 100.0, 0.0);
        let (proj_a, samp_a) = field
            .project_to_land_distance_band(too_close, 100.0, 200.0, 0.7, 6)
            .expect("should project offshore into 100..200 m band");
        let dist_a = samp_a.distance_to_land_m.unwrap();
        assert!(
            (100.0..=200.0).contains(&dist_a),
            "projected distance out of band: {dist_a}"
        );
        assert!(field.is_in_land_distance_band(proj_a.lat_deg, proj_a.lon_deg, 100.0, 200.0, 0.7));

        // Candidate too far offshore (~500 m offshore)
        let too_far = offset_geodetic_enu_m(center, 490.0, -80.0, 0.0);
        let (proj_b, samp_b) = field
            .project_to_land_distance_band(too_far, 100.0, 200.0, 0.7, 6)
            .expect("should project shoreward into 100..200 m band");
        let dist_b = samp_b.distance_to_land_m.unwrap();
        assert!(
            (100.0..=200.0).contains(&dist_b),
            "projected distance out of band: {dist_b}"
        );
        assert!(field.is_in_land_distance_band(proj_b.lat_deg, proj_b.lon_deg, 100.0, 200.0, 0.7));

        // Pure open water field has no land -> projection returns None cleanly.
        let open_water = SurfaceDistanceField::from_water_mask(
            center,
            half_span_m,
            32,
            32,
            &vec![1.0f32; 32 * 32],
        );
        assert!(!open_water.has_land());
        assert!(open_water
            .project_to_land_distance_band(center, 100.0, 200.0, 0.7, 4)
            .is_none());
    }

    #[test]
    fn trace_land_distance_contour_follows_circular_island() {
        let res = 128usize;
        let half_span_m = 1_280.0f32; // cell = 20 m
        let center = Geodetic::new(20.0, -156.0, 0.0);
        // Circular island of radius 300 m centered at `center`.
        let mut mask = vec![1.0f32; res * res];
        let cell = (2.0 * half_span_m) / (res as f32);
        for y in 0..res {
            let yn = (y as f32 + 0.5 - res as f32 * 0.5) * cell;
            for x in 0..res {
                let xe = (x as f32 + 0.5 - res as f32 * 0.5) * cell;
                if xe.hypot(yn) <= 300.0 {
                    mask[y * res + x] = 0.0;
                }
            }
        }
        let field = SurfaceDistanceField::from_water_mask(center, half_span_m, res, res, &mask);
        // Start 150 m offshore east of the island edge (450 m from center).
        let start = offset_geodetic_enu_m(center, 450.0, 0.0, 0.0);
        let contour = field.trace_land_distance_contour(start, 150.0, 50.0, 40.0, 12, 0.7);
        assert!(
            contour.len() >= 15,
            "expected smooth curved contour polyline, got {} pts",
            contour.len()
        );
        for pt in &contour {
            let s = field.sample(pt.lat_deg, pt.lon_deg).unwrap();
            let d = s.distance_to_land_m.unwrap();
            assert!(
                (100.0..=200.0).contains(&d),
                "contour vertex drifted outside 100..200 m band: {d}"
            );
            let r_from_center = geodetic_distance_m(center, *pt);
            assert!(
                (r_from_center - 450.0).abs() <= 55.0,
                "contour should stay concentric around island at ~450 m radius, got {r_from_center}"
            );
        }
    }
}
