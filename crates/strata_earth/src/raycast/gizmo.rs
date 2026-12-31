use strata_render::camera64::DVec3;

use crate::geodesy::{
    ecef_to_geodetic, geodetic_to_ecef, project_morphed_point_and_frame,
    unproject_morphed_surface_lat_lon, wgs84, wrap_longitude, EarthCamera, Geodetic, LocalFrame,
    SurfaceMorphParams,
};

use super::surface::{ray_ellipsoid_interval, raycast_surface_ray};
use super::{
    AxisProjection, EarthRayHit, PlaneDragDelta, ProjectedScreenPoint, Ray3D, WorldPoint,
    RAY_NEAR_EPS,
};

// -----------------------------------------------------------------------------
// Projection & Manipulation Utilities
// -----------------------------------------------------------------------------

/// Projects a [`Geodetic`] or ECEF [`DVec3`] point to viewport screen coordinates consistent with
/// `camera`, `morph`, and `up_override` (exact inverse of [`crate::geodesy::screen_to_ray_for_morph`]).
pub fn world_to_screen_for_morph(
    point: impl Into<WorldPoint>,
    viewport_width: f64,
    viewport_height: f64,
    camera: &EarthCamera,
    morph: SurfaceMorphParams,
    up_override: Option<DVec3>,
) -> Option<ProjectedScreenPoint> {
    if viewport_width <= 0.0 || viewport_height <= 0.0 {
        return None;
    }
    let placement = camera.placement_for_morph(morph, up_override);
    let eye = placement.eye;
    let aim = placement.aim;

    let forward = aim.sub(eye).normalize();
    if forward.length() < 1e-9 {
        return None;
    }
    let cam_up = if forward.cross(placement.up).length() < 1e-6 {
        let frame = LocalFrame::at(camera.focus.lat_deg, camera.focus.lon_deg);
        if forward.cross(frame.north).length() > 1e-6 {
            frame.north
        } else if forward.cross(frame.east).length() > 1e-6 {
            frame.east
        } else if forward.cross(DVec3::new(0.0, 0.0, 1.0)).length() > 1e-6 {
            DVec3::new(0.0, 0.0, 1.0)
        } else {
            DVec3::new(0.0, 1.0, 0.0)
        }
    } else {
        placement.up
    };
    let right = forward.cross(cam_up).normalize();
    let up = right.cross(forward).normalize();

    let world_pt = match point.into() {
        WorldPoint::Ecef(p) => p,
        WorldPoint::Geodetic(g) => {
            let (mut p, frame) =
                project_morphed_point_and_frame(g.lat_deg, g.lon_deg, g.height_m, morph);
            let map_2d = morph.map_2d_morph.clamp(0.0, 1.0);
            if crate::geodesy::is_canonical_2d_morph(map_2d)
                && morph.flat_blend >= crate::geodesy::CANONICAL_2D_MORPH_THRESHOLD
            {
                let world_circ = 2.0 * std::f64::consts::PI * wgs84::A;
                let delta_e = eye.sub(p).dot(frame.east);
                let wrap_shift = (delta_e / world_circ).round();
                if wrap_shift.abs() > 0.5 {
                    p = p.add(frame.east.scale(wrap_shift * world_circ));
                }
            }
            p
        }
    };

    let rel = world_pt.sub(eye);
    let depth_m = rel.dot(forward);
    if depth_m.abs() < 1e-9 {
        return None;
    }
    let in_front = depth_m > 0.0;
    let aspect = viewport_width / viewport_height.max(1.0);
    let tan_half_y = (placement.fov_y_deg.to_radians() * 0.5).tan();
    let tan_half_x = tan_half_y * aspect;

    let ndc_x = rel.dot(right) / (depth_m * tan_half_x.max(1e-9));
    let ndc_y = rel.dot(up) / (depth_m * tan_half_y.max(1e-9));
    let x = (ndc_x + 1.0) * 0.5 * viewport_width;
    let y = (1.0 - ndc_y) * 0.5 * viewport_height;
    let visible = in_front && (-1.0..=1.0).contains(&ndc_x) && (-1.0..=1.0).contains(&ndc_y);

    Some(ProjectedScreenPoint {
        x,
        y,
        ndc_x,
        ndc_y,
        depth_m,
        in_front,
        visible,
    })
}

/// Projects `ray` to the closest point on the infinite 3D line `(axis_origin_ecef, axis_dir_ecef)`.
///
/// Returns `None` when the ray is parallel to the axis or the closest intersection lies behind
/// the ray origin. Ideal for vertical altitude dragging and 3-axis transform gizmos.
pub fn project_ray_to_axis(
    ray: Ray3D,
    axis_origin_ecef: DVec3,
    axis_dir_ecef: DVec3,
) -> Option<AxisProjection> {
    let d_ray = ray.direction.normalize();
    let d_axis = axis_dir_ecef.normalize();
    if d_ray.length() < 1e-9 || d_axis.length() < 1e-9 {
        return None;
    }
    let w0 = ray.origin.sub(axis_origin_ecef);
    let b = d_ray.dot(d_axis);
    let denom = 1.0 - b * b;
    if denom < 1e-8 {
        return None;
    }
    let d = d_ray.dot(w0);
    let e = d_axis.dot(w0);
    let ray_t_m = (b * e - d) / denom;
    let axis_t_m = (e - b * d) / denom;
    if !ray_t_m.is_finite() || !axis_t_m.is_finite() || ray_t_m <= RAY_NEAR_EPS {
        return None;
    }
    let ray_point_ecef = ray.origin.add(d_ray.scale(ray_t_m));
    let axis_point_ecef = axis_origin_ecef.add(d_axis.scale(axis_t_m));
    let separation_m = ray_point_ecef.sub(axis_point_ecef).length();
    Some(AxisProjection {
        axis_t_m,
        ray_t_m,
        axis_point_ecef,
        ray_point_ecef,
        separation_m,
    })
}

/// Computes the signed drag displacement in metres along `(axis_origin_ecef, axis_dir_ecef)`
/// between `ray_start` and `ray_end`.
pub fn ray_axis_drag_delta_m(
    ray_start: Ray3D,
    ray_end: Ray3D,
    axis_origin_ecef: DVec3,
    axis_dir_ecef: DVec3,
) -> Option<f64> {
    let p0 = project_ray_to_axis(ray_start, axis_origin_ecef, axis_dir_ecef)?;
    let p1 = project_ray_to_axis(ray_end, axis_origin_ecef, axis_dir_ecef)?;
    Some(p1.axis_t_m - p0.axis_t_m)
}

/// Computes signed vertical Z/altitude drag displacement in metres at `origin_geodetic` under `morph`.
pub fn vertical_altitude_drag_delta_m(
    ray_start: Ray3D,
    ray_end: Ray3D,
    origin_geodetic: Geodetic,
    morph: SurfaceMorphParams,
) -> Option<f64> {
    let (origin_ecef, frame) = project_morphed_point_and_frame(
        origin_geodetic.lat_deg,
        origin_geodetic.lon_deg,
        origin_geodetic.height_m,
        morph,
    );
    ray_axis_drag_delta_m(ray_start, ray_end, origin_ecef, frame.up)
}

/// Computes exact horizontal tangent-plane drag displacement between `ray_start` and `ray_end`
/// on the local horizontal plane passing through `origin_geodetic` under `morph`.
pub fn horizontal_plane_drag_delta(
    ray_start: Ray3D,
    ray_end: Ray3D,
    origin_geodetic: Geodetic,
    morph: SurfaceMorphParams,
) -> Option<PlaneDragDelta> {
    let h0 = raycast_tangent_plane_ray(ray_start, origin_geodetic, morph)?;
    let h1 = raycast_tangent_plane_ray(ray_end, origin_geodetic, morph)?;
    let p0 = DVec3::new(h0.world_ecef[0], h0.world_ecef[1], h0.world_ecef[2]);
    let p1 = DVec3::new(h1.world_ecef[0], h1.world_ecef[1], h1.world_ecef[2]);
    let delta_ecef = p1.sub(p0);
    let (_, frame) = project_morphed_point_and_frame(
        origin_geodetic.lat_deg,
        origin_geodetic.lon_deg,
        origin_geodetic.height_m,
        morph,
    );
    Some(PlaneDragDelta {
        delta_ecef,
        delta_east_m: delta_ecef.dot(frame.east),
        delta_north_m: delta_ecef.dot(frame.north),
        start_geodetic: h0.geodetic(),
        end_geodetic: h1.geodetic(),
    })
}

// -----------------------------------------------------------------------------
// Elevation Plane & Tangent Plane Raycasting
// -----------------------------------------------------------------------------

/// Raycasts a world-space [`Ray3D`] against the constant-elevation surface `alt_msl_m` (metres
/// above WGS84 sea level) across 2D, 2.5D, and Full 3D.
pub fn raycast_elevation_plane_ray(
    ray: Ray3D,
    alt_msl_m: f64,
    morph: SurfaceMorphParams,
) -> Option<EarthRayHit> {
    let dir = ray.direction.normalize();
    if dir.length() < 1e-6 || !alt_msl_m.is_finite() {
        return None;
    }
    let flat_t = morph.flat_blend.clamp(0.0, 1.0);
    let map_2d = morph.map_2d_morph.clamp(0.0, 1.0);

    // 2D flat map or pure 2.5D plane
    if flat_t >= 1.0 - 1e-6 {
        let focus_surface = Geodetic::new(morph.focus.lat_deg, morph.focus.lon_deg, 0.0);
        let focus_frame = LocalFrame::at(focus_surface.lat_deg, focus_surface.lon_deg);
        let focus_ecef = geodetic_to_ecef(focus_surface);
        let plane_z = alt_msl_m * (1.0 - map_2d);
        let plane_origin = focus_ecef.add(focus_frame.up.scale(plane_z));
        let denom = dir.dot(focus_frame.up);
        if denom.abs() < 1e-9 {
            return None;
        }
        let t = plane_origin.sub(ray.origin).dot(focus_frame.up) / denom;
        if t <= RAY_NEAR_EPS {
            return None;
        }
        let hit_pt = ray.origin.add(dir.scale(t));
        let (lat_deg, lon_deg) = unproject_morphed_surface_lat_lon(hit_pt, alt_msl_m, morph);
        if !(-89.95..=89.95).contains(&lat_deg) {
            return None;
        }
        return Some(EarthRayHit {
            lat_deg,
            lon_deg,
            altitude_m: alt_msl_m,
            terrain_elevation_m: 0.0,
            world_ecef: [hit_pt.x, hit_pt.y, hit_pt.z],
            surface_normal_ecef: [focus_frame.up.x, focus_frame.up.y, focus_frame.up.z],
            distance_m: t,
            object_id: None,
        });
    }

    // Pure curved 3D ellipsoid at `alt_msl_m`
    if flat_t <= 1e-6 {
        let (t0, t1) = ray_ellipsoid_interval(ray.origin, dir, alt_msl_m)?;
        let t = if t0 > RAY_NEAR_EPS {
            t0
        } else if t1 > RAY_NEAR_EPS {
            t1
        } else {
            return None;
        };
        let hit_pt = ray.origin.add(dir.scale(t));
        let g = ecef_to_geodetic(hit_pt);
        let lon_deg = wrap_longitude(g.lon_deg);
        let frame = LocalFrame::at(g.lat_deg, lon_deg);
        return Some(EarthRayHit {
            lat_deg: g.lat_deg,
            lon_deg,
            altitude_m: alt_msl_m,
            terrain_elevation_m: 0.0,
            world_ecef: [hit_pt.x, hit_pt.y, hit_pt.z],
            surface_normal_ecef: [frame.up.x, frame.up.y, frame.up.z],
            distance_m: t,
            object_id: None,
        });
    }

    // Intermediate morph: solve against constant-altitude surface `alt_msl_m`.
    raycast_surface_ray(ray.origin, dir, true, morph, &|_, _| alt_msl_m)
}

/// Raycasts a world-space [`Ray3D`] against the local horizontal tangent plane passing through
/// `origin_geodetic` under `morph` (ideal for planar placement, dragging, and panning).
pub fn raycast_tangent_plane_ray(
    ray: Ray3D,
    origin_geodetic: Geodetic,
    morph: SurfaceMorphParams,
) -> Option<EarthRayHit> {
    let dir = ray.direction.normalize();
    if dir.length() < 1e-6 {
        return None;
    }
    let (mut plane_origin, plane_frame) = project_morphed_point_and_frame(
        origin_geodetic.lat_deg,
        origin_geodetic.lon_deg,
        origin_geodetic.height_m,
        morph,
    );
    let map_2d = morph.map_2d_morph.clamp(0.0, 1.0);
    if crate::geodesy::is_canonical_2d_morph(map_2d)
        && morph.flat_blend >= crate::geodesy::CANONICAL_2D_MORPH_THRESHOLD
    {
        let world_circ = 2.0 * std::f64::consts::PI * wgs84::A;
        let delta_e = ray.origin.sub(plane_origin).dot(plane_frame.east);
        let wrap_shift = (delta_e / world_circ).round();
        if wrap_shift.abs() > 0.5 {
            plane_origin = plane_origin.add(plane_frame.east.scale(wrap_shift * world_circ));
        }
    }
    let denom = dir.dot(plane_frame.up);
    if denom.abs() < 1e-9 {
        return None;
    }
    let t = plane_origin.sub(ray.origin).dot(plane_frame.up) / denom;
    if !t.is_finite() || t <= RAY_NEAR_EPS {
        return None;
    }
    let hit_pt = ray.origin.add(dir.scale(t));
    let (lat_deg, lon_deg, altitude_m) = if morph.flat_blend <= 1e-6 {
        let g = ecef_to_geodetic(hit_pt);
        (g.lat_deg, wrap_longitude(g.lon_deg), g.height_m)
    } else {
        let (lat, lon) = unproject_morphed_surface_lat_lon(hit_pt, origin_geodetic.height_m, morph);
        (lat, lon, origin_geodetic.height_m)
    };
    Some(EarthRayHit {
        lat_deg,
        lon_deg,
        altitude_m,
        terrain_elevation_m: 0.0,
        world_ecef: [hit_pt.x, hit_pt.y, hit_pt.z],
        surface_normal_ecef: [plane_frame.up.x, plane_frame.up.y, plane_frame.up.z],
        distance_m: t,
        object_id: None,
    })
}
