use strata_render::camera64::DVec3;

use super::coords::{geodetic_to_ecef, wgs84, Geodetic};
use super::tiles::{tile_bounds, tile_bounds_mercator, PatchBounds, TileKey, TileProjection};

/// Computes the 3D bounding sphere center (ECEF `DVec3`) and radius (metres)
/// for a `TileKey` on the WGS84 ellipsoid at `avg_altitude_m` (use `0.0` for sea level
/// when heightmaps are disabled) using the requested tile projection.
pub fn tile_bounding_sphere_projected_with_altitude(
    key: TileKey,
    projection: TileProjection,
    avg_altitude_m: f64,
) -> (DVec3, f64) {
    if key.level == 0 {
        return (DVec3::new(0.0, 0.0, 0.0), wgs84::A * 1.08);
    }
    let bounds = match projection {
        TileProjection::WebMercator => tile_bounds_mercator(key),
        TileProjection::Geographic4326 => tile_bounds(key),
    };
    let h = if avg_altitude_m.is_finite() {
        avg_altitude_m.clamp(-12_000.0, 12_000.0)
    } else {
        0.0
    };
    let mid_lon = (bounds.lon0 + bounds.lon1) * 0.5;
    let mid_lat = (bounds.lat0 + bounds.lat1) * 0.5;
    let center = geodetic_to_ecef(Geodetic::new(mid_lat, mid_lon, h));

    let sample_points = [
        Geodetic::new(bounds.lat0, bounds.lon0, h),
        Geodetic::new(bounds.lat0, bounds.lon1, h),
        Geodetic::new(bounds.lat1, bounds.lon0, h),
        Geodetic::new(bounds.lat1, bounds.lon1, h),
        Geodetic::new(bounds.lat0, mid_lon, h),
        Geodetic::new(bounds.lat1, mid_lon, h),
        Geodetic::new(mid_lat, bounds.lon0, h),
        Geodetic::new(mid_lat, bounds.lon1, h),
    ];

    let mut max_dist_sq = 0.0f64;
    for pt in &sample_points {
        let ecef = geodetic_to_ecef(*pt);
        let diff = ecef.sub(center);
        let dist_sq = diff.dot(diff);
        if dist_sq > max_dist_sq {
            max_dist_sq = dist_sq;
        }
    }

    // Include 5000 metres margin for topography relief and curvature
    let radius = max_dist_sq.sqrt() + 5000.0;
    (center, radius)
}

/// Computes the 3D bounding sphere center (ECEF `DVec3`) and radius (metres)
/// for a `TileKey` on the WGS84 ellipsoid at sea level (`0.0 m`) using the requested tile projection.
pub fn tile_bounding_sphere_projected(key: TileKey, projection: TileProjection) -> (DVec3, f64) {
    tile_bounding_sphere_projected_with_altitude(key, projection, 0.0)
}

/// Computes the 3D bounding sphere center (ECEF `DVec3`) and radius (metres)
/// for a Geographic4326 `TileKey` on the WGS84 ellipsoid.
pub fn tile_bounding_sphere(key: TileKey) -> (DVec3, f64) {
    tile_bounding_sphere_projected(key, TileProjection::Geographic4326)
}

/// Tests whether a tile bounding sphere is occluded behind the WGS84 ellipsoid horizon.
pub fn is_tile_horizon_culled(center: DVec3, radius: f64, eye: DVec3) -> bool {
    let eye_dist = eye.length();
    let b = wgs84::B;
    if eye_dist <= b {
        return false;
    }
    let eye_dir = eye.scale(1.0 / eye_dist);
    let horizon_plane_dist = (b * b) / eye_dist;
    let proj = center.dot(eye_dir);
    (proj + radius) < horizon_plane_dist
}

/// Tests whether a tile bounding sphere intersects the camera view frustum cone.
pub fn is_tile_in_frustum(
    center: DVec3,
    radius: f64,
    eye: DVec3,
    aim: DVec3,
    fov_y_deg: f64,
    aspect: f64,
) -> bool {
    let to_aim = aim.sub(eye);
    if to_aim.length() < 1e-6 {
        return true;
    }
    let forward = to_aim.normalize();
    let to_center = center.sub(eye);
    let center_dist = to_center.length();

    if center_dist <= radius {
        return true;
    }

    let forward_dist = to_center.dot(forward);
    if forward_dist + radius < 0.0 {
        return false;
    }

    let half_fov_y = (fov_y_deg.to_radians() * 0.5).tan();
    let half_fov_x = half_fov_y * aspect.max(1e-6);
    let frustum_half_angle = (half_fov_x * half_fov_x + half_fov_y * half_fov_y)
        .sqrt()
        .atan();
    let max_angle = frustum_half_angle * 1.35;

    let center_dir = to_center.scale(1.0 / center_dist);
    let cos_angle = center_dir.dot(forward).clamp(-1.0, 1.0);
    let angle = cos_angle.acos();
    let angular_radius = (radius / center_dist).min(1.0).asin();

    angle - angular_radius <= max_angle
}

/// Computes the Screen-Space Error (SSE) in pixels for a tile viewed from distance `dist_to_eye`.
pub fn compute_tile_sse(
    tile_span_m: f64,
    grid_resolution: u32,
    dist_to_eye: f64,
    viewport_height: f64,
    fov_y_deg: f64,
) -> f64 {
    let grid = grid_resolution.max(2) as f64;
    let geometric_error_m = tile_span_m / (grid - 1.0);
    let fov_rad = fov_y_deg.to_radians();
    let tan_half_fov = (fov_rad * 0.5).tan().max(1e-6);
    let dist = dist_to_eye.max(1.0);

    (geometric_error_m * viewport_height) / (2.0 * dist * tan_half_fov)
}

/// Hierarchical quadtree LOD traversal over the WGS84 planetary ellipsoid.
///
/// Subdivides nodes from Level 0 down to `max_level` based on horizon culling,
/// frustum culling, and Screen-Space Error (SSE) thresholds. Emits all visible
/// leaf tiles to `on_leaf_tile`.
#[allow(clippy::too_many_arguments)]
pub fn traverse_quadtree_lod(
    eye: DVec3,
    aim: DVec3,
    fov_y_deg: f64,
    aspect: f64,
    viewport_height: f64,
    sse_threshold: f64,
    max_level: u8,
    tile_grid: u32,
    mut on_leaf_tile: impl FnMut(TileKey, PatchBounds),
) {
    let mut stack = Vec::with_capacity(64);
    stack.push(TileKey::new(0, 0, 0));

    while let Some(key) = stack.pop() {
        let (center, radius) = tile_bounding_sphere(key);

        // 1. Horizon culling
        if is_tile_horizon_culled(center, radius, eye) {
            continue;
        }

        // 2. Frustum culling
        if !is_tile_in_frustum(center, radius, eye, aim, fov_y_deg, aspect) {
            continue;
        }

        // 3. Screen-Space Error calculation
        let bounds = tile_bounds(key);
        let dist_to_eye = (center.sub(eye).length() - radius).max(1.0);
        let per_axis = key.tiles_per_axis() as f64;
        let ground_span_m = (2.0 * std::f64::consts::PI * wgs84::A) / per_axis;
        let sse = compute_tile_sse(
            ground_span_m,
            tile_grid,
            dist_to_eye,
            viewport_height,
            fov_y_deg,
        );

        // 4. Subdivide if SSE > threshold and not at leaf limit
        if sse > sse_threshold && key.level < max_level {
            for q in 0..4 {
                if let Some(child) = key.child(q) {
                    stack.push(child);
                }
            }
        } else {
            on_leaf_tile(key, bounds);
        }
    }
}
