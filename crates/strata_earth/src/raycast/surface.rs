use strata_render::camera64::DVec3;

use crate::geodesy::{
    ecef_to_geodetic, geodetic_to_ecef, project_morphed_point_and_frame, raycast_ellipsoid,
    unproject_morphed_surface_lat_lon, wgs84, wrap_longitude, Geodetic, LocalFrame,
    SurfaceMorphParams,
};

use super::{EarthRayHit, RAY_NEAR_EPS};

const MAX_TERRAIN_CEILING_M: f64 = 9_200.0;
const MIN_TERRAIN_FLOOR_M: f64 = -600.0;

/// Raycasts strictly against the planetary surface (ignoring [`crate::world::EarthWorld`] objects),
/// robust across 2D close zoom (centimetres), 2.5D tilted terrain, and Full 3D orbital range.
pub fn raycast_surface_ray(
    ray_origin: DVec3,
    ray_dir: DVec3,
    elevation_enabled: bool,
    morph: SurfaceMorphParams,
    dem_sampler: &dyn Fn(f64, f64) -> f64,
) -> Option<EarthRayHit> {
    let dir = ray_dir.normalize();
    if dir.length() < 1e-6 {
        return None;
    }

    let flat_t = morph.flat_blend.clamp(0.0, 1.0);
    let map_2d = morph.map_2d_morph.clamp(0.0, 1.0);

    // 1. Pure 2D flat map mode (`map_2d_morph ~ 1.0`, `flat_blend ~ 1.0`).
    if map_2d >= 0.999 && flat_t >= 0.999 {
        return raycast_flat_plane_hit(ray_origin, dir, elevation_enabled, morph, dem_sampler);
    }

    // 2. Smooth 0.0m sea-level surface when heightmap is disabled.
    if !elevation_enabled {
        if flat_t <= 1e-6 {
            let hit_pt = raycast_ellipsoid(ray_origin, dir)?;
            let t = hit_pt.sub(ray_origin).dot(dir);
            if !t.is_finite() || t <= RAY_NEAR_EPS {
                return None;
            }
            let g = ecef_to_geodetic(hit_pt);
            let lon_deg = wrap_longitude(g.lon_deg);
            let frame = LocalFrame::at(g.lat_deg, lon_deg);
            return Some(EarthRayHit {
                lat_deg: g.lat_deg,
                lon_deg,
                altitude_m: 0.0,
                terrain_elevation_m: 0.0,
                world_ecef: [hit_pt.x, hit_pt.y, hit_pt.z],
                surface_normal_ecef: [frame.up.x, frame.up.y, frame.up.z],
                distance_m: t,
                object_id: None,
            });
        }

        if flat_t >= 1.0 - 1e-6 {
            return raycast_flat_plane_hit(ray_origin, dir, false, morph, dem_sampler);
        }
    }

    // 3. General terrain-aware (and intermediate-morph) bracketed ray-march + bisection.
    raycast_terrain_marched(ray_origin, dir, elevation_enabled, morph, dem_sampler)
}

fn raycast_flat_plane_hit(
    ray_origin: DVec3,
    dir: DVec3,
    sample_elevation: bool,
    morph: SurfaceMorphParams,
    dem_sampler: &dyn Fn(f64, f64) -> f64,
) -> Option<EarthRayHit> {
    let focus_surface = Geodetic::new(morph.focus.lat_deg, morph.focus.lon_deg, 0.0);
    let focus_frame = LocalFrame::at(focus_surface.lat_deg, focus_surface.lon_deg);
    let focus_ecef = geodetic_to_ecef(focus_surface);
    let denom = dir.dot(focus_frame.up);
    if denom.abs() < 1e-9 {
        return None;
    }
    let t = focus_ecef.sub(ray_origin).dot(focus_frame.up) / denom;
    if !t.is_finite() || t <= RAY_NEAR_EPS {
        return None;
    }
    let hit_pt = ray_origin.add(dir.scale(t));
    let (lat_deg, lon_deg) = unproject_morphed_surface_lat_lon(hit_pt, 0.0, morph);
    if !(-89.95..=89.95).contains(&lat_deg) {
        return None;
    }
    let terrain_elev = if sample_elevation {
        dem_sampler(lat_deg, lon_deg)
    } else {
        0.0
    };
    Some(EarthRayHit {
        lat_deg,
        lon_deg,
        altitude_m: terrain_elev,
        terrain_elevation_m: terrain_elev,
        world_ecef: [hit_pt.x, hit_pt.y, hit_pt.z],
        surface_normal_ecef: [focus_frame.up.x, focus_frame.up.y, focus_frame.up.z],
        distance_m: t,
        object_id: None,
    })
}

fn raycast_terrain_marched(
    ray_origin: DVec3,
    dir: DVec3,
    elevation_enabled: bool,
    morph: SurfaceMorphParams,
    dem_sampler: &dyn Fn(f64, f64) -> f64,
) -> Option<EarthRayHit> {
    let flat_t = morph.flat_blend.clamp(0.0, 1.0);
    let map_2d = morph.map_2d_morph.clamp(0.0, 1.0);

    let ceil_m = if elevation_enabled {
        MAX_TERRAIN_CEILING_M
    } else {
        50.0
    };
    let floor_m = if elevation_enabled {
        MIN_TERRAIN_FLOOR_M
    } else {
        -50.0
    };

    let (t_start, t_end) = compute_ray_search_bracket(ray_origin, dir, morph, ceil_m, floor_m)?;
    if t_end <= t_start {
        return None;
    }

    let eval_point = |t: f64| -> (f64, f64, f64, f64, DVec3) {
        let p = ray_origin.add(dir.scale(t));
        if flat_t <= 1e-6 {
            let g = ecef_to_geodetic(p);
            let lon = wrap_longitude(g.lon_deg);
            let terr = if elevation_enabled {
                dem_sampler(g.lat_deg, lon)
            } else {
                0.0
            };
            let up = LocalFrame::at(g.lat_deg, lon).up;
            return (g.height_m - terr, g.lat_deg, lon, terr, up);
        }
        if flat_t >= 1.0 - 1e-6 {
            let focus_surface = Geodetic::new(morph.focus.lat_deg, morph.focus.lon_deg, 0.0);
            let focus_frame = LocalFrame::at(focus_surface.lat_deg, focus_surface.lon_deg);
            let focus_ecef = geodetic_to_ecef(focus_surface);
            let plane_up = p.sub(focus_ecef).dot(focus_frame.up);
            let relief_scale = (1.0 - map_2d).max(1e-4);
            let ray_h = plane_up / relief_scale;
            let (lat, lon) = unproject_morphed_surface_lat_lon(p, ray_h, morph);
            let terr = if elevation_enabled {
                dem_sampler(lat, lon)
            } else {
                0.0
            };
            return (ray_h - terr, lat, lon, terr, focus_frame.up);
        }

        let (lat0, lon0) = unproject_morphed_surface_lat_lon(p, 0.0, morph);
        let (p0, frame0) = project_morphed_point_and_frame(lat0, lon0, 0.0, morph);
        let approx_h = p.sub(p0).dot(frame0.up) / (1.0 - map_2d * flat_t).max(0.05);
        let (lat, lon) = unproject_morphed_surface_lat_lon(p, approx_h, morph);
        let terr = if elevation_enabled {
            dem_sampler(lat, lon)
        } else {
            0.0
        };
        let (p_surf, surf_frame) = project_morphed_point_and_frame(lat, lon, terr, morph);
        let res = p.sub(p_surf).dot(surf_frame.up);
        (res, lat, lon, terr, surf_frame.up)
    };

    const MARCH_STEPS: usize = 128;
    let span = t_end - t_start;
    let sample_t = |i: usize| -> f64 {
        let u = i as f64 / MARCH_STEPS as f64;
        // Quadratic bias near t_start only when near-field span is moderate; use uniform steps
        // at orbital distances where the surface lies near the middle/end of the shell bracket.
        let s = if span > 50_000.0 && t_start < 500_000.0 {
            0.35 * u + 0.65 * u * u
        } else {
            u
        };
        t_start + span * s
    };

    let mut prev_t = t_start;
    let (mut prev_res, _, _, _, _) = eval_point(prev_t);
    let mut bracket: Option<(f64, f64, f64, f64)> = None;

    // Handle starting right at surface level (e.g., cm zoom just above DEM or slight rounding)
    if prev_res <= 0.0 && prev_res > -2.0 {
        bracket = Some((prev_t, prev_t, prev_res, prev_res));
    }

    if bracket.is_none() {
        for step in 1..=MARCH_STEPS {
            let curr_t = sample_t(step);
            let (curr_res, _, _, _, _) = eval_point(curr_t);
            if prev_res >= 0.0 && curr_res <= 0.0 {
                bracket = Some((prev_t, curr_t, prev_res, curr_res));
                break;
            }
            prev_t = curr_t;
            prev_res = curr_res;
        }
    }

    // Orbital / grazing ellipsoid safety net: if the coarse shell march stepped over a grazing
    // hit on the WGS84 ellipsoid in 3D mode, explicitly bracket around the exact ellipsoid hit!
    if bracket.is_none() && flat_t <= 1e-6 {
        if let Some(ellip_pt) = raycast_ellipsoid(ray_origin, dir) {
            let t_el = ellip_pt.sub(ray_origin).dot(dir);
            if t_el > RAY_NEAR_EPS {
                let (r_el, _, _, _, _) = eval_point(t_el);
                if r_el <= 0.0 {
                    let lo = t_start.min(t_el);
                    let (r_lo, _, _, _, _) = eval_point(lo);
                    if r_lo >= 0.0 {
                        bracket = Some((lo, t_el, r_lo, r_el));
                    } else {
                        bracket = Some((t_el, t_el, r_el, r_el));
                    }
                } else {
                    // Terrain at ellip hit is below sea level (e.g. depression): search slightly deeper
                    let hi = t_end.max(t_el + 25_000.0);
                    let (r_hi, _, _, _, _) = eval_point(hi);
                    if r_hi <= 0.0 {
                        bracket = Some((t_el, hi, r_el, r_hi));
                    }
                }
            }
        }
    }

    let (mut lo_t, mut hi_t, mut lo_res, mut hi_res) = bracket?;
    if hi_t > lo_t {
        for _ in 0..20 {
            let mid_t = 0.5 * (lo_t + hi_t);
            let (mid_res, _, _, _, _) = eval_point(mid_t);
            if mid_res > 0.0 {
                lo_t = mid_t;
                lo_res = mid_res;
            } else {
                hi_t = mid_t;
                hi_res = mid_res;
            }
        }
    }

    let denom = lo_res - hi_res;
    let hit_t = if denom.abs() > 1e-9 && hi_t > lo_t {
        (lo_t + (hi_t - lo_t) * (lo_res / denom)).clamp(lo_t, hi_t)
    } else {
        0.5 * (lo_t + hi_t)
    };

    let (_res, lat_deg, lon_deg, terrain_elev, surf_up) = eval_point(hit_t);
    if !(-89.95..=89.95).contains(&lat_deg) {
        return None;
    }

    let (exact_world, exact_frame) =
        project_morphed_point_and_frame(lat_deg, lon_deg, terrain_elev, morph);
    let normal = if elevation_enabled {
        estimate_terrain_normal(lat_deg, lon_deg, terrain_elev, morph, dem_sampler)
            .unwrap_or(exact_frame.up)
    } else {
        surf_up
    };

    Some(EarthRayHit {
        lat_deg,
        lon_deg,
        altitude_m: terrain_elev,
        terrain_elevation_m: terrain_elev,
        world_ecef: [exact_world.x, exact_world.y, exact_world.z],
        surface_normal_ecef: [normal.x, normal.y, normal.z],
        distance_m: hit_t,
        object_id: None,
    })
}

fn estimate_terrain_normal(
    lat_deg: f64,
    lon_deg: f64,
    center_elev_m: f64,
    morph: SurfaceMorphParams,
    dem_sampler: &dyn Fn(f64, f64) -> f64,
) -> Option<DVec3> {
    let eps_deg = 0.00025; // ~28m finite-difference baseline
    let lat_n = (lat_deg + eps_deg).clamp(-89.94, 89.94);
    let lon_e = wrap_longitude(lon_deg + eps_deg);
    let h_n = dem_sampler(lat_n, lon_deg);
    let h_e = dem_sampler(lat_deg, lon_e);
    let (p0, _) = project_morphed_point_and_frame(lat_deg, lon_deg, center_elev_m, morph);
    let (pe, _) = project_morphed_point_and_frame(lat_deg, lon_e, h_e, morph);
    let (pn, _) = project_morphed_point_and_frame(lat_n, lon_deg, h_n, morph);
    let n = pe.sub(p0).cross(pn.sub(p0));
    if n.length() > 1e-6 {
        Some(n.normalize())
    } else {
        None
    }
}

pub(super) fn ray_ellipsoid_interval(
    ray_origin: DVec3,
    dir: DVec3,
    inflate_m: f64,
) -> Option<(f64, f64)> {
    let inv_a = 1.0 / (wgs84::A + inflate_m);
    let inv_b = 1.0 / (wgs84::B + inflate_m);
    let p0 = DVec3::new(
        ray_origin.x * inv_a,
        ray_origin.y * inv_a,
        ray_origin.z * inv_b,
    );
    let d = DVec3::new(dir.x * inv_a, dir.y * inv_a, dir.z * inv_b);
    let a = d.x * d.x + d.y * d.y + d.z * d.z;
    let b = 2.0 * (p0.x * d.x + p0.y * d.y + p0.z * d.z);
    let c = p0.x * p0.x + p0.y * p0.y + p0.z * p0.z - 1.0;
    let disc = b * b - 4.0 * a * c;
    if disc < 0.0 {
        return None;
    }
    let s = disc.sqrt();
    let t0 = (-b - s) / (2.0 * a);
    let t1 = (-b + s) / (2.0 * a);
    if t1 <= RAY_NEAR_EPS {
        return None;
    }
    Some((t0, t1))
}

fn ray_flat_band_interval(
    ray_origin: DVec3,
    dir: DVec3,
    morph: SurfaceMorphParams,
    ceil_m: f64,
    floor_m: f64,
) -> Option<(f64, f64)> {
    let focus_surface = Geodetic::new(morph.focus.lat_deg, morph.focus.lon_deg, 0.0);
    let focus_frame = LocalFrame::at(focus_surface.lat_deg, focus_surface.lon_deg);
    let focus_ecef = geodetic_to_ecef(focus_surface);
    let relief_scale = (1.0 - morph.map_2d_morph.clamp(0.0, 1.0)).max(1e-4);
    let z_ceil = ceil_m * relief_scale;
    let z_floor = floor_m * relief_scale;
    let u0 = ray_origin.sub(focus_ecef).dot(focus_frame.up);
    let du = dir.dot(focus_frame.up);

    if du < -1e-7 {
        let t_enter = if u0 > z_ceil {
            (z_ceil - u0) / du
        } else {
            RAY_NEAR_EPS
        };
        let t_exit = (z_floor - u0) / du;
        if t_exit <= RAY_NEAR_EPS {
            return None;
        }
        let start = t_enter.max(RAY_NEAR_EPS);
        Some((start, t_exit.max(start + 1e-3)))
    } else if du > 1e-7 {
        if u0 > z_ceil {
            return None;
        }
        let t_enter = if u0 < z_floor {
            ((z_floor - u0) / du).max(RAY_NEAR_EPS)
        } else {
            RAY_NEAR_EPS
        };
        let t_exit = ((z_ceil - u0) / du).min(200_000.0);
        if t_exit <= t_enter {
            return None;
        }
        Some((t_enter, t_exit))
    } else if u0 >= z_floor && u0 <= z_ceil {
        Some((RAY_NEAR_EPS, 150_000.0))
    } else {
        None
    }
}

fn compute_ray_search_bracket(
    ray_origin: DVec3,
    dir: DVec3,
    morph: SurfaceMorphParams,
    ceil_m: f64,
    floor_m: f64,
) -> Option<(f64, f64)> {
    let flat_t = morph.flat_blend.clamp(0.0, 1.0);
    if flat_t >= 1.0 - 1e-6 {
        return ray_flat_band_interval(ray_origin, dir, morph, ceil_m, floor_m);
    }

    let curved = ray_ellipsoid_interval(ray_origin, dir, ceil_m).map(|(outer_t0, outer_t1)| {
        let t_start = outer_t0.max(RAY_NEAR_EPS);
        let t_end = match ray_ellipsoid_interval(ray_origin, dir, floor_m) {
            Some((inner_t0, _)) if inner_t0 > t_start => inner_t0,
            _ => outer_t1,
        };
        (t_start, t_end)
    });

    if flat_t <= 1e-6 {
        return curved;
    }

    let flat = ray_flat_band_interval(ray_origin, dir, morph, ceil_m + 5_000.0, floor_m - 5_000.0);
    match (curved, flat) {
        (Some((c0, c1)), Some((f0, f1))) => Some((c0.min(f0).max(RAY_NEAR_EPS), c1.max(f1))),
        (Some(c), None) => Some(c),
        (None, Some(f)) => Some(f),
        (None, None) => None,
    }
}
