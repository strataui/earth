use strata_render::camera64::DVec3;

use super::camera::EarthCamera;
use super::coords::wgs84;
use super::culling::{
    compute_tile_sse, is_tile_horizon_culled, tile_bounding_sphere,
    tile_bounding_sphere_projected_with_altitude,
};
use super::rte::Frustum6;
use super::tiles::{tile_bounds, tile_bounds_mercator, wrap_longitude, TileKey, TileProjection};

/// Default hard ceiling on visible quadtree leaves emitted per frame so GPU texture atlas capacity is never exceeded.
pub const MAX_QUADTREE_LEAVES: usize = 256;

#[derive(Clone, Copy)]
struct LodCandidate {
    sse: f64,
    key: TileKey,
}

impl PartialEq for LodCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.key == other.key
    }
}

impl Eq for LodCandidate {}

impl Ord for LodCandidate {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.sse
            .total_cmp(&other.sse)
            .then_with(|| other.key.level.cmp(&self.key.level))
    }
}

impl PartialOrd for LodCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Traverses the planetary quadtree using exact 6-plane frustum culling, horizon occlusion,
/// and SSE-prioritized subdivision using `projection` bounds (`WebMercator` or `Geographic4326`).
#[allow(clippy::too_many_arguments)]
pub fn traverse_quadtree_lod_frustum6_projected(
    camera: &EarthCamera,
    viewport_width_px: f64,
    viewport_height_px: f64,
    sse_threshold_px: f64,
    max_level: u8,
    tile_grid: u32,
    horizon_cull: bool,
    max_leaves: usize,
    projection: TileProjection,
) -> Vec<TileKey> {
    traverse_quadtree_lod_frustum6_projected_with_up(
        camera,
        None,
        viewport_width_px,
        viewport_height_px,
        sse_threshold_px,
        max_level,
        tile_grid,
        horizon_cull,
        max_leaves,
        projection,
    )
}

/// Runtime LOD refinement parameters applied while the camera is idle and
/// [`crate::scene::IdleHighResConfig`] is enabled.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IdleLodParams {
    /// Effective SSE threshold scale (`1.0` = normal moving LOD; `< 1.0` = finer detail).
    pub sse_scale: f64,
    /// Gaze-center priority weight in `[0.0..=1.0]` favoring tiles directly in front of the camera.
    pub view_center_bias: f64,
    /// Additional leaf tiles allowed beyond `max_leaves` while idle.
    pub extra_leaves: usize,
    /// Maximum extra zoom levels permitted above normal moving LOD (`0..=4`).
    pub max_extra_levels: u8,
}

impl Default for IdleLodParams {
    fn default() -> Self {
        Self::inactive()
    }
}

impl IdleLodParams {
    /// Disabled / moving-camera LOD parameters (zero overhead).
    #[inline]
    pub const fn inactive() -> Self {
        Self {
            sse_scale: 1.0,
            view_center_bias: 0.0,
            extra_leaves: 0,
            max_extra_levels: 0,
        }
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        self.sse_scale < 0.999 && self.max_extra_levels > 0
    }
}

/// Same as [`traverse_quadtree_lod_frustum6_projected`] with an optional explicit camera up hint.
#[allow(clippy::too_many_arguments)]
pub fn traverse_quadtree_lod_frustum6_projected_with_up(
    camera: &EarthCamera,
    up_override: Option<DVec3>,
    viewport_width_px: f64,
    viewport_height_px: f64,
    sse_threshold_px: f64,
    max_level: u8,
    tile_grid: u32,
    horizon_cull: bool,
    max_leaves: usize,
    projection: TileProjection,
) -> Vec<TileKey> {
    traverse_quadtree_lod_frustum6_with_elevation(
        camera,
        up_override,
        viewport_width_px,
        viewport_height_px,
        sse_threshold_px,
        max_level,
        tile_grid,
        horizon_cull,
        max_leaves,
        projection,
        IdleLodParams::inactive(),
        0.0,
        |_| 0.0,
    )
}

/// Traverses the planetary quadtree using exact 6-plane frustum culling, horizon occlusion,
/// heightmap average-altitude tile proximity (`tile_avg_altitude_m`, returning `0.0` for sea level
/// when heightmaps are off), and optional gaze-centered idle high-resolution refinement (`idle_lod`).
#[allow(clippy::too_many_arguments)]
pub fn traverse_quadtree_lod_frustum6_with_elevation<F>(
    camera: &EarthCamera,
    up_override: Option<DVec3>,
    viewport_width_px: f64,
    viewport_height_px: f64,
    sse_threshold_px: f64,
    max_level: u8,
    tile_grid: u32,
    horizon_cull: bool,
    max_leaves: usize,
    projection: TileProjection,
    idle_lod: IdleLodParams,
    focus_elevation_m: f64,
    tile_avg_altitude_m: F,
) -> Vec<TileKey>
where
    F: FnMut(TileKey) -> f64,
{
    traverse_quadtree_lod_frustum6_with_relief(
        camera,
        up_override,
        viewport_width_px,
        viewport_height_px,
        sse_threshold_px,
        max_level,
        tile_grid,
        horizon_cull,
        max_leaves,
        projection,
        idle_lod,
        true,
        focus_elevation_m,
        tile_avg_altitude_m,
    )
}

/// Traverses the planetary quadtree with explicit control over grazing-pitch vertical terrain-relief
/// SSE preservation (`terrain_relief_enabled`). When `true`, vertical heightmap relief projects
/// proportional to `sin(incidence)` along the gaze corridor rather than suffering flat-imagery
/// `cos(incidence)` grazing foreshortening.
#[allow(clippy::too_many_arguments)]
pub fn traverse_quadtree_lod_frustum6_with_relief<F>(
    camera: &EarthCamera,
    up_override: Option<DVec3>,
    viewport_width_px: f64,
    viewport_height_px: f64,
    sse_threshold_px: f64,
    max_level: u8,
    tile_grid: u32,
    horizon_cull: bool,
    max_leaves: usize,
    projection: TileProjection,
    idle_lod: IdleLodParams,
    terrain_relief_enabled: bool,
    focus_elevation_m: f64,
    mut tile_avg_altitude_m: F,
) -> Vec<TileKey>
where
    F: FnMut(TileKey) -> f64,
{
    let idle_active = idle_lod.is_active();
    let cap = max_leaves
        .saturating_add(if idle_active {
            idle_lod.extra_leaves
        } else {
            0
        })
        .max(4);
    let placement = camera.placement_with_up(up_override);
    let eye = placement.eye;
    let cam_forward = placement.aim.sub(eye).normalize();
    let frustum =
        Frustum6::from_camera_with_up(camera, up_override, viewport_width_px, viewport_height_px);
    let mut heap = std::collections::BinaryHeap::<LodCandidate>::with_capacity(cap * 2);
    let mut leaves = Vec::with_capacity(cap);

    let lod_grid = tile_grid.max(65);
    let root = TileKey::new(0, 0, 0);
    let root_span_m = 2.0 * std::f64::consts::PI * wgs84::A;
    let root_sse = compute_tile_sse(
        root_span_m,
        lod_grid,
        eye.length().max(1.0),
        viewport_height_px,
        camera.fov_y_deg,
    );
    heap.push(LodCandidate {
        sse: root_sse,
        key: root,
    });

    let focus_h = if focus_elevation_m.is_finite() {
        focus_elevation_m.max(0.0)
    } else {
        0.0
    };
    let eye_alt = (eye.length() - (wgs84::A + focus_h)).max(1.0);
    let max_idle_boost = if idle_active {
        (1.0 / idle_lod.sse_scale.clamp(0.15, 1.0))
            .min(2.0f64.powi(idle_lod.max_extra_levels.min(4) as i32))
    } else {
        1.0
    };
    let center_bias = idle_lod.view_center_bias.clamp(0.0, 1.0);

    let north_pole = DVec3::new(0.0, 0.0, wgs84::B);
    let south_pole = DVec3::new(0.0, 0.0, -wgs84::B);
    let north_pole_visible = !horizon_cull
        || (!is_tile_horizon_culled(north_pole, wgs84::A * 0.15, eye)
            && frustum.intersects_sphere(north_pole, wgs84::A * 0.30));
    let south_pole_visible = !horizon_cull
        || (!is_tile_horizon_culled(south_pole, wgs84::A * 0.15, eye)
            && frustum.intersects_sphere(south_pole, wgs84::A * 0.30));

    while let Some(node) = heap.pop() {
        let key = node.key;
        if key.level < max_level && node.sse > sse_threshold_px {
            let mut visible_children = [None, None, None, None];
            let mut vis_count = 0usize;
            for q in 0..4u8 {
                let Some(child) = key.child(q) else {
                    continue;
                };
                let avg_alt_m = tile_avg_altitude_m(child);
                if let Some(cand) = evaluate_relief_child_candidate(
                    child,
                    avg_alt_m,
                    projection,
                    horizon_cull,
                    north_pole_visible,
                    south_pole_visible,
                    eye,
                    cam_forward,
                    &frustum,
                    lod_grid,
                    viewport_height_px,
                    camera.fov_y_deg,
                    eye_alt,
                    idle_active,
                    terrain_relief_enabled,
                    center_bias,
                    max_idle_boost,
                ) {
                    visible_children[q as usize] = Some(cand);
                    vis_count += 1;
                }
            }
            if vis_count == 0 {
                continue;
            }
            if leaves.len() + heap.len() + vis_count <= cap {
                for ch in visible_children.into_iter().flatten() {
                    heap.push(ch);
                }
            } else {
                leaves.push(key);
                break;
            }
        } else {
            leaves.push(key);
            if leaves.len() + heap.len() >= cap {
                break;
            }
        }
    }
    while let Some(rem) = heap.pop() {
        let is_polar = rem.key.y == 0 || rem.key.y + 1 == rem.key.tiles_per_axis();
        if leaves.len() < cap || is_polar {
            leaves.push(rem.key);
        }
    }
    leaves.sort();
    leaves
}

/// Traverses the planetary quadtree for a flat 2D horizontal map with seamless East/West
/// world-wrapping copies (`wrap_x`) and strict North/South pole bounds.
#[allow(clippy::too_many_arguments)]
pub fn traverse_quadtree_lod_2d_flat(
    camera: &EarthCamera,
    viewport_width_px: f64,
    viewport_height_px: f64,
    sse_threshold_px: f64,
    max_level: u8,
    tile_grid: u32,
    max_leaves: usize,
    projection: TileProjection,
) -> Vec<(TileKey, i32)> {
    let cap = max_leaves.max(16);
    let lod_grid = tile_grid.max(65);
    let alt_m = camera.altitude_m().max(45.0);
    let focus_lat = camera.focus.lat_deg.clamp(-85.051129, 85.051129);
    let focus_lon = wrap_longitude(camera.focus.lon_deg);
    let aspect = (viewport_width_px.max(1.0) / viewport_height_px.max(1.0)).max(0.01);
    let tan_half_y = (camera.fov_y_deg.to_radians() * 0.5).tan().max(1e-4);
    let half_h_m = alt_m * tan_half_y * 1.15;
    let half_w_m = half_h_m * aspect * 1.15;
    let m_per_deg = (std::f64::consts::PI * wgs84::A) / 180.0;
    let half_lat_deg = half_h_m / m_per_deg;
    let half_lon_deg = half_w_m / m_per_deg;
    let max_wrap = ((half_lon_deg / 360.0).ceil() as i32 + 2).clamp(1, 4);
    let mirror_shift: Option<i32> = if focus_lon > 135.0 {
        Some(-1)
    } else if focus_lon < -135.0 {
        Some(1)
    } else {
        None
    };

    let tile_eval = |key: TileKey| -> Option<(f64, Vec<i32>)> {
        let bounds = match projection {
            TileProjection::WebMercator => tile_bounds_mercator(key),
            TileProjection::Geographic4326 => tile_bounds(key),
        };
        if bounds.lat1 < focus_lat - half_lat_deg || bounds.lat0 > focus_lat + half_lat_deg {
            return None;
        }
        let tile_mid_lon = (bounds.lon0 + bounds.lon1) * 0.5;
        let half_span_lon = (bounds.lon1 - bounds.lon0) * 0.5;
        // Base 2D tile meshes live in the fixed canonical (0°, 0°) plane at `tile_mid_lon ∈ [-180°, +180°]`.
        // Copy `w` shifts the tile by `w * 360°`, placing it at `tile_mid_lon + w*360 - focus_lon` relative to camera.
        let raw_dlon = tile_mid_lon - focus_lon;
        let mut wraps = Vec::new();
        let mut min_dlon_abs = f64::INFINITY;
        for w in -max_wrap..=max_wrap {
            let dlon = raw_dlon + (w as f64) * 360.0;
            if dlon + half_span_lon >= -half_lon_deg && dlon - half_span_lon <= half_lon_deg {
                wraps.push(w);
                let edge_gap_lon = (dlon.abs() - half_span_lon).max(0.0);
                min_dlon_abs = min_dlon_abs.min(edge_gap_lon);
            }
        }
        if wraps.is_empty() {
            return None;
        }
        let mid_lat = (bounds.lat0 + bounds.lat1) * 0.5;
        let half_span_lat = (bounds.lat1 - bounds.lat0) * 0.5;
        let dlat_gap = ((mid_lat - focus_lat).abs() - half_span_lat).max(0.0);
        let dx_m = min_dlon_abs * m_per_deg;
        let dy_m = dlat_gap * m_per_deg;
        let dist_to_eye = (alt_m * alt_m + dx_m * dx_m + dy_m * dy_m).sqrt();
        let per_axis = key.tiles_per_axis() as f64;
        let lat_cos = if projection == TileProjection::WebMercator {
            mid_lat.to_radians().cos().abs().clamp(0.25, 1.0)
        } else {
            1.0
        };
        let ground_span_m = ((2.0 * std::f64::consts::PI * wgs84::A) / per_axis) * lat_cos;
        let dist_ratio = dist_to_eye / alt_m;
        let dist_falloff = (1.0 / (1.0 + 0.20 * (dist_ratio - 1.5).max(0.0))).max(0.32);
        let sse = compute_tile_sse(
            ground_span_m,
            lod_grid,
            dist_to_eye,
            viewport_height_px,
            camera.fov_y_deg,
        ) * dist_falloff;
        Some((sse, wraps))
    };

    let mut heap = std::collections::BinaryHeap::<LodCandidate>::with_capacity(cap * 2);
    let mut leaves: Vec<TileKey> = Vec::with_capacity(cap);
    let root = TileKey::new(0, 0, 0);
    let root_span_m = 2.0 * std::f64::consts::PI * wgs84::A;
    let root_sse = compute_tile_sse(
        root_span_m,
        lod_grid,
        alt_m,
        viewport_height_px,
        camera.fov_y_deg,
    );
    heap.push(LodCandidate {
        sse: root_sse,
        key: root,
    });

    while let Some(node) = heap.pop() {
        let key = node.key;
        if key.level < max_level && (key.level == 0 || node.sse > sse_threshold_px) {
            let mut children = [None, None, None, None];
            let mut vis_count = 0usize;
            for q in 0..4u8 {
                let Some(child) = key.child(q) else {
                    continue;
                };
                if let Some((child_sse, _)) = tile_eval(child) {
                    children[q as usize] = Some(LodCandidate {
                        sse: child_sse,
                        key: child,
                    });
                    vis_count += 1;
                }
            }
            if vis_count == 0 {
                continue;
            }
            if leaves.len() + heap.len() + vis_count <= cap {
                for ch in children.into_iter().flatten() {
                    heap.push(ch);
                }
            } else {
                leaves.push(key);
                break;
            }
        } else {
            leaves.push(key);
            if leaves.len() + heap.len() >= cap {
                break;
            }
        }
    }
    while let Some(rem) = heap.pop() {
        if leaves.len() < cap {
            leaves.push(rem.key);
        } else {
            break;
        }
    }
    leaves.sort();

    let mut out = Vec::with_capacity(leaves.len() * 2);
    for key in leaves {
        if let Some((_, mut wraps)) = tile_eval(key) {
            if let Some(shift) = mirror_shift {
                let base_len = wraps.len();
                for i in 0..base_len {
                    let mw = wraps[i] + shift;
                    if !wraps.contains(&mw) {
                        wraps.push(mw);
                    }
                }
            }
            for w in wraps {
                out.push((key, w));
            }
        }
    }
    out
}

/// Traverses the planetary quadtree using exact 6-plane frustum culling, horizon occlusion,
/// and SSE-prioritized subdivision capped safely to [`MAX_QUADTREE_LEAVES`].
pub fn traverse_quadtree_lod_frustum6(
    camera: &EarthCamera,
    viewport_width_px: f64,
    viewport_height_px: f64,
    sse_threshold_px: f64,
    max_level: u8,
    tile_grid: u32,
) -> Vec<TileKey> {
    traverse_quadtree_lod_frustum6_with_options(
        camera,
        viewport_width_px,
        viewport_height_px,
        sse_threshold_px,
        max_level,
        tile_grid,
        true,
        MAX_QUADTREE_LEAVES,
    )
}

/// Extended quadtree traversal with explicit horizon-cull toggle (for 2D map morph) and leaf budget.
#[allow(clippy::too_many_arguments)]
pub fn traverse_quadtree_lod_frustum6_with_options(
    camera: &EarthCamera,
    viewport_width_px: f64,
    viewport_height_px: f64,
    sse_threshold_px: f64,
    max_level: u8,
    tile_grid: u32,
    horizon_cull: bool,
    max_leaves: usize,
) -> Vec<TileKey> {
    let placement = camera.placement();
    let frustum = Frustum6::from_camera(camera, viewport_width_px, viewport_height_px);
    let threshold = sse_threshold_px.max(0.5);
    let leaf_cap = max_leaves.max(16);
    let north_pole = DVec3::new(0.0, 0.0, wgs84::B);
    let south_pole = DVec3::new(0.0, 0.0, -wgs84::B);
    let north_pole_visible = !horizon_cull
        || (!is_tile_horizon_culled(north_pole, wgs84::A * 0.15, placement.eye)
            && frustum.intersects_sphere(north_pole, wgs84::A * 0.30));
    let south_pole_visible = !horizon_cull
        || (!is_tile_horizon_culled(south_pole, wgs84::A * 0.15, placement.eye)
            && frustum.intersects_sphere(south_pole, wgs84::A * 0.30));

    let eval_candidate = |key: TileKey| -> Option<LodCandidate> {
        let (center, radius) = tile_bounding_sphere(key);
        let keep_polar = (key.y == 0 && north_pole_visible)
            || (key.y + 1 == key.tiles_per_axis() && south_pole_visible);
        if horizon_cull && !keep_polar && is_tile_horizon_culled(center, radius, placement.eye) {
            return None;
        }
        if horizon_cull && !keep_polar && !frustum.intersects_sphere(center, radius * 1.15) {
            return None;
        }
        let dist_to_eye = (center.sub(placement.eye).length() - radius).max(1.0);
        let per_axis = key.tiles_per_axis() as f64;
        let ground_span_m = (2.0 * std::f64::consts::PI * wgs84::A) / per_axis;
        let sse = if key.level < max_level {
            compute_tile_sse(
                ground_span_m,
                tile_grid,
                dist_to_eye,
                viewport_height_px,
                placement.fov_y_deg,
            )
        } else {
            0.0
        };
        Some(LodCandidate { sse, key })
    };

    let mut heap = std::collections::BinaryHeap::new();
    let mut leaves = Vec::new();
    if let Some(root) = eval_candidate(TileKey::new(0, 0, 0)) {
        heap.push(root);
    }

    while let Some(top) = heap.pop() {
        let can_subdivide = top.key.level < max_level
            && top.sse > threshold
            && (leaves.len() + heap.len() + 4 <= leaf_cap || top.key.level < 2);
        if can_subdivide {
            let mut pushed = 0usize;
            for q in 0..4 {
                if let Some(child) = top.key.child(q) {
                    if let Some(cand) = eval_candidate(child) {
                        heap.push(cand);
                        pushed += 1;
                    }
                }
            }
            if pushed == 0 && !horizon_cull {
                leaves.push(top.key);
            }
        } else {
            leaves.push(top.key);
        }
    }

    leaves.sort_by(|a, b| {
        a.level
            .cmp(&b.level)
            .then_with(|| a.x.cmp(&b.x))
            .then_with(|| a.y.cmp(&b.y))
    });
    leaves
}

#[allow(clippy::too_many_arguments)]
fn evaluate_relief_child_candidate(
    child: TileKey,
    avg_alt_m: f64,
    projection: TileProjection,
    horizon_cull: bool,
    north_pole_visible: bool,
    south_pole_visible: bool,
    eye: DVec3,
    cam_forward: DVec3,
    frustum: &Frustum6,
    lod_grid: u32,
    viewport_height_px: f64,
    fov_y_deg: f64,
    eye_alt: f64,
    idle_active: bool,
    terrain_relief_enabled: bool,
    center_bias: f64,
    max_idle_boost: f64,
) -> Option<LodCandidate> {
    let (center, radius) =
        tile_bounding_sphere_projected_with_altitude(child, projection, avg_alt_m);
    let keep_polar = (child.y == 0 && north_pole_visible)
        || (child.y + 1 == child.tiles_per_axis() && south_pole_visible);
    if horizon_cull && !keep_polar && is_tile_horizon_culled(center, radius, eye) {
        return None;
    }
    if horizon_cull && !keep_polar && !frustum.intersects_sphere(center, radius * 1.15) {
        return None;
    }
    let surface_r = (radius - 5_000.0).max(0.0);
    let to_center = center.sub(eye);
    let center_dist = to_center.length().max(1.0);
    let dist_to_eye = (center_dist - surface_r).max(1.0);
    let per_axis = child.tiles_per_axis() as f64;
    let lat_cos = if projection == TileProjection::WebMercator {
        let horiz_r = (center.x * center.x + center.y * center.y).sqrt();
        (horiz_r / center.length().max(1.0)).clamp(0.25, 1.0)
    } else {
        1.0
    };
    let ground_span_m = ((2.0 * std::f64::consts::PI * wgs84::A) / per_axis) * lat_cos;
    let mut child_sse = compute_tile_sse(
        ground_span_m,
        lod_grid,
        dist_to_eye,
        viewport_height_px,
        fov_y_deg,
    );
    let gaze_cos = (to_center.dot(cam_forward) / center_dist).clamp(0.0, 1.0);
    if eye_alt < 450_000.0 {
        let surf_up = center.scale(1.0 / center.length().max(1.0));
        let cos_inc_raw = (-to_center.dot(surf_up) / center_dist).clamp(0.0, 1.0);
        let cos_inc = cos_inc_raw.max(0.16);
        let sin_inc = (1.0 - cos_inc_raw * cos_inc_raw).max(0.0).sqrt();
        let mut foreshorten = cos_inc.sqrt().clamp(0.42, 1.0);
        let dist_ratio = dist_to_eye / eye_alt;
        let mut dist_falloff = (1.0 / (1.0 + 0.24 * (dist_ratio - 2.0).max(0.0))).max(0.22);
        if idle_active {
            // While idle, relax grazing foreshortening & distant-valley falloff on tiles
            // directly in front of the view ray so mountains & vistas sharpen visibly.
            let gaze_w = gaze_cos.powf(3.0);
            let relax = 0.42 + 0.45 * gaze_w;
            foreshorten += (1.0 - foreshorten) * relax;
            dist_falloff += (1.0 - dist_falloff) * (relax * 0.74);
        }
        let flat_imagery_factor = foreshorten * dist_falloff;

        let effective_factor = if terrain_relief_enabled {
            // Vertical terrain relief (ridges, peaks, cliffs) projects on screen
            // proportional to `sin(incidence)` — remaining near 1.0 along horizontal
            // and grazing sightlines even as flat imagery foreshortens by `cos(inc)`.
            // Protect vertical relief SSE along the gaze corridor while still tapering
            // gracefully with distance and altitude so peripheral tiles stay bounded.
            let gaze_corridor = 0.35 + 0.65 * gaze_cos.powf(2.0);
            let relief_dist_falloff = (1.0 / (1.0 + 0.035 * (dist_ratio - 4.0).max(0.0))).max(0.45);
            let low_alt_w = (1.0 - (eye_alt / 80_000.0)).clamp(0.25, 1.0);
            let relief_factor = sin_inc * gaze_corridor * relief_dist_falloff * low_alt_w;
            flat_imagery_factor.max(relief_factor)
        } else {
            flat_imagery_factor
        };
        child_sse *= effective_factor;
    }
    if eye_alt < 1_800.0 {
        let close_w = (1.0 - eye_alt / 1_800.0).clamp(0.0, 1.0);
        let prox_w = (1.0 - dist_to_eye / 2_400.0).clamp(0.0, 1.0);
        let gaze_boost = 0.70 + 0.55 * gaze_cos.powf(2.0);
        child_sse *= 1.0 + 1.85 * close_w * prox_w * gaze_boost;
    }
    if idle_active {
        let gaze_focus = gaze_cos.powf(4.0);
        // Prioritize tiles directly near the camera gaze center before peripheral edges.
        let boost_blend = (1.0 - center_bias) + center_bias * (0.28 + 0.72 * gaze_focus);
        let eff_boost = 1.0 + (max_idle_boost - 1.0) * boost_blend;
        child_sse *= eff_boost;
    }
    Some(LodCandidate {
        sse: child_sse,
        key: child,
    })
}
