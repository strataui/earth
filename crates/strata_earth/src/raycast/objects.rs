use strata_render::camera64::DVec3;

use crate::geodesy::{
    ecef_to_geodetic, project_morphed_point_and_frame, screen_to_ray_for_morph,
    unproject_morphed_surface_lat_lon, wrap_longitude, EarthCamera, Geodetic, SurfaceMorphParams,
};
use crate::world::{CompiledMeshEntry, EarthWorld, PickableItemKind, ResolvedObjectTransform};

use super::surface::raycast_surface_ray;
use super::{EarthRayHit, ObjectRayHit, Ray3D, RaycastFilter, SceneRayHit, RAY_NEAR_EPS};

// -----------------------------------------------------------------------------
// Exact Multi-Object & Unified Scene Raycasting
// -----------------------------------------------------------------------------

/// Raycasts `ray` against all visible scene objects/entities/assemblies/markers/polylines/overlays
/// matching `filter`, returning hits sorted nearest-first by `distance_m`.
#[allow(clippy::too_many_arguments)]
pub fn raycast_objects_ray(
    ray: Ray3D,
    viewport_height: f64,
    fov_y_deg: f64,
    elevation_enabled: bool,
    morph: SurfaceMorphParams,
    world: &EarthWorld,
    filter: &RaycastFilter,
    dem_sampler: &dyn Fn(f64, f64) -> f64,
) -> Vec<ObjectRayHit> {
    let dir = ray.direction.normalize();
    if dir.length() < 1e-6 || world.is_empty() {
        return Vec::new();
    }
    let items = world.collect_pickable_items(
        ray.origin,
        viewport_height,
        fov_y_deg,
        elevation_enabled,
        morph,
        dem_sampler,
    );
    let tan_half_fov = (fov_y_deg.to_radians() * 0.5).tan();
    let vp_h = viewport_height.max(1.0);
    let mut hits = Vec::new();

    for item in items {
        if filter.pickable_only && !item.pickable {
            continue;
        }
        if (item.layer_mask & filter.layer_mask) == 0 {
            continue;
        }
        if filter.exclude_entities.contains(&item.entity_id) {
            continue;
        }

        match item.kind {
            PickableItemKind::Mesh {
                mesh_id,
                anchor_ecef,
                model_cols,
                local_aabb_min,
                local_aabb_max,
                world_bounding_radius_m,
                geodetic,
                is_marker,
                is_overlay,
            } => {
                if is_marker && !filter.include_markers {
                    continue;
                }
                if is_overlay && !filter.include_overlays {
                    continue;
                }
                let anchor = DVec3::new(anchor_ecef[0], anchor_ecef[1], anchor_ecef[2]);
                let oc = anchor.sub(ray.origin);
                let proj = oc.dot(dir);
                let tol_m = if is_marker && filter.screen_tolerance_px > 0.0 {
                    let approx_d = proj.max(0.05);
                    filter.screen_tolerance_px * (2.0 * approx_d * tan_half_fov) / vp_h
                } else {
                    0.0
                };
                let r = world_bounding_radius_m.max(0.05) + tol_m;
                if proj + r < 0.0 || proj - r > filter.max_distance_m {
                    continue;
                }
                let perp_sq = (oc.dot(oc) - proj * proj).max(0.0);
                if perp_sq > r * r * 1.25 {
                    continue;
                }

                let mut mesh_hit: Option<(f64, DVec3)> = None;
                if let Some(entry) = world.compiled_mesh(mesh_id) {
                    mesh_hit = intersect_mesh_with_bvh(
                        ray.origin,
                        dir,
                        anchor_ecef,
                        model_cols,
                        local_aabb_min,
                        local_aabb_max,
                        entry,
                        filter.max_distance_m,
                    );
                }
                // Screen-space pixel tolerance fallback for markers/pins so small pins stay easy to pick
                if mesh_hit.is_none() && is_marker && tol_m > 0.0 && proj > RAY_NEAR_EPS {
                    let hit_r = world_bounding_radius_m.max(0.05) + tol_m;
                    if perp_sq <= hit_r * hit_r && proj <= filter.max_distance_m {
                        let t_sphere = (proj - (hit_r * hit_r - perp_sq).sqrt()).max(RAY_NEAR_EPS);
                        let n = dir.scale(-1.0);
                        mesh_hit = Some((t_sphere, n));
                    }
                }

                if let Some((t_hit, wn)) = mesh_hit {
                    if t_hit > RAY_NEAR_EPS && t_hit <= filter.max_distance_m {
                        let hit_pt = ray.origin.add(dir.scale(t_hit));
                        let hit_geo = world_hit_to_geodetic(hit_pt, geodetic.height_m, morph);
                        hits.push(ObjectRayHit {
                            entity_id: item.entity_id,
                            part_id: item.part_id,
                            geodetic: hit_geo,
                            world_ecef: [hit_pt.x, hit_pt.y, hit_pt.z],
                            surface_normal_ecef: [wn.x, wn.y, wn.z],
                            distance_m: t_hit,
                        });
                    }
                }
            }
            PickableItemKind::Polyline {
                world_points,
                radius_m,
            } => {
                if !filter.include_polylines || world_points.len() < 2 {
                    continue;
                }
                let mut best_t = filter.max_distance_m;
                let mut best_hit: Option<(DVec3, DVec3, Geodetic)> = None;

                for seg in world_points.windows(2) {
                    let (a, ga, fa) = seg[0];
                    let (b, gb, _) = seg[1];
                    let Some((t_ray, u_seg, pt_ray, pt_seg)) =
                        closest_ray_to_segment(ray.origin, dir, a, b)
                    else {
                        continue;
                    };
                    if t_ray <= RAY_NEAR_EPS || t_ray >= best_t {
                        continue;
                    }
                    let mpp = (2.0 * t_ray * tan_half_fov) / vp_h;
                    let hit_r = radius_m + filter.screen_tolerance_px * mpp;
                    let sep = pt_ray.sub(pt_seg);
                    let dist = sep.length();
                    if dist <= hit_r {
                        best_t = t_ray;
                        let n = if dist > 1e-6 {
                            sep.scale(1.0 / dist)
                        } else {
                            fa.up
                        };
                        let dlon = wrap_longitude(gb.lon_deg - ga.lon_deg);
                        let interp_geo = Geodetic::new(
                            ga.lat_deg + (gb.lat_deg - ga.lat_deg) * u_seg,
                            wrap_longitude(ga.lon_deg + dlon * u_seg),
                            ga.height_m + (gb.height_m - ga.height_m) * u_seg,
                        );
                        best_hit = Some((pt_seg, n, interp_geo));
                    }
                }

                if let Some((pt, n, geo)) = best_hit {
                    hits.push(ObjectRayHit {
                        entity_id: item.entity_id,
                        part_id: item.part_id,
                        geodetic: geo,
                        world_ecef: [pt.x, pt.y, pt.z],
                        surface_normal_ecef: [n.x, n.y, n.z],
                        distance_m: best_t,
                    });
                }
            }
        }
    }

    hits.sort_by(|a, b| {
        a.distance_m
            .partial_cmp(&b.distance_m)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    hits
}

/// Raycasts `ray` against BOTH matching scene objects and the planetary terrain surface,
/// returning all intersections sorted front-to-back by `distance_m`.
#[allow(clippy::too_many_arguments)]
pub fn raycast_all_ray(
    ray: Ray3D,
    viewport_height: f64,
    fov_y_deg: f64,
    elevation_enabled: bool,
    morph: SurfaceMorphParams,
    world: Option<&EarthWorld>,
    filter: &RaycastFilter,
    dem_sampler: &dyn Fn(f64, f64) -> f64,
) -> Vec<SceneRayHit> {
    let mut out = Vec::new();
    if let Some(w) = world {
        for obj_hit in raycast_objects_ray(
            ray,
            viewport_height,
            fov_y_deg,
            elevation_enabled,
            morph,
            w,
            filter,
            dem_sampler,
        ) {
            out.push(SceneRayHit::Object(obj_hit));
        }
    }
    if let Some(terr_hit) =
        raycast_surface_ray(ray.origin, ray.direction, elevation_enabled, morph, dem_sampler)
    {
        if terr_hit.distance_m <= filter.max_distance_m {
            out.push(SceneRayHit::Terrain(terr_hit));
        }
    }
    out.sort_by(|a, b| {
        a.distance_m()
            .partial_cmp(&b.distance_m())
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    out
}

// -----------------------------------------------------------------------------
// Legacy Backwards-Compatible Entry Points
// -----------------------------------------------------------------------------

/// Raycasts a viewport pixel `(screen_x, screen_y)` against both pickable [`EarthWorld`] objects
/// and the planetary surface (terrain heightmap when `elevation_enabled`, sea level when disabled).
#[allow(clippy::too_many_arguments)]
pub fn raycast_viewport(
    screen_x: f64,
    screen_y: f64,
    viewport_width: f64,
    viewport_height: f64,
    camera: &EarthCamera,
    up_override: Option<DVec3>,
    elevation_enabled: bool,
    morph: SurfaceMorphParams,
    world: Option<&EarthWorld>,
    dem_sampler: &dyn Fn(f64, f64) -> f64,
) -> Option<EarthRayHit> {
    if viewport_width <= 0.0 || viewport_height <= 0.0 {
        return None;
    }
    let (ray_origin, ray_dir) = screen_to_ray_for_morph(
        screen_x,
        screen_y,
        viewport_width,
        viewport_height,
        camera,
        morph,
        up_override,
    );
    raycast_ray(
        ray_origin,
        ray_dir,
        viewport_height,
        camera.fov_y_deg,
        elevation_enabled,
        morph,
        world,
        dem_sampler,
    )
}

/// Raycasts a world-space ray `(ray_origin, ray_dir)` against pickable [`EarthWorld`] objects and
/// the planetary surface.
#[allow(clippy::too_many_arguments)]
pub fn raycast_ray(
    ray_origin: DVec3,
    ray_dir: DVec3,
    viewport_height: f64,
    fov_y_deg: f64,
    elevation_enabled: bool,
    morph: SurfaceMorphParams,
    world: Option<&EarthWorld>,
    dem_sampler: &dyn Fn(f64, f64) -> f64,
) -> Option<EarthRayHit> {
    let dir = ray_dir.normalize();
    if dir.length() < 1e-6 {
        return None;
    }

    let terrain_hit = raycast_surface_ray(ray_origin, dir, elevation_enabled, morph, dem_sampler);
    let max_t = terrain_hit.map(|h| h.distance_m).unwrap_or(f64::INFINITY);

    if let Some(w) = world {
        if !w.is_empty() {
            if let Some(obj_hit) = raycast_world_objects(
                ray_origin,
                dir,
                max_t,
                viewport_height,
                fov_y_deg,
                elevation_enabled,
                morph,
                w,
                dem_sampler,
            ) {
                return Some(obj_hit);
            }
        }
    }

    terrain_hit
}

#[allow(clippy::too_many_arguments)]
fn raycast_world_objects(
    ray_origin: DVec3,
    dir: DVec3,
    max_t: f64,
    viewport_height: f64,
    fov_y_deg: f64,
    elevation_enabled: bool,
    morph: SurfaceMorphParams,
    world: &EarthWorld,
    dem_sampler: &dyn Fn(f64, f64) -> f64,
) -> Option<EarthRayHit> {
    let mut best_t = max_t;
    let mut best_hit: Option<(ResolvedObjectTransform, DVec3)> = None;

    for (tf, mesh) in world.iter_pickable_resolved(
        ray_origin,
        viewport_height,
        fov_y_deg,
        elevation_enabled,
        morph,
        dem_sampler,
    ) {
        let anchor = DVec3::new(tf.anchor_ecef[0], tf.anchor_ecef[1], tf.anchor_ecef[2]);
        let oc = anchor.sub(ray_origin);
        let proj = oc.dot(dir);
        let r = tf.world_bounding_radius_m.max(0.1);
        if proj + r < 0.0 || proj - r > best_t {
            continue;
        }
        let perp_sq = oc.dot(oc) - proj * proj;
        if perp_sq > r * r * 1.15 {
            continue;
        }

        if let Some((t_hit, world_normal)) = intersect_mesh_with_bvh(
            ray_origin,
            dir,
            tf.anchor_ecef,
            tf.model_cols,
            tf.local_aabb_min,
            tf.local_aabb_max,
            mesh,
            best_t,
        ) {
            if t_hit < best_t {
                best_t = t_hit;
                best_hit = Some((tf, world_normal));
            }
        }
    }

    let (tf, normal) = best_hit?;
    let hit_pt = ray_origin.add(dir.scale(best_t));
    let (lat_deg, lon_deg) =
        unproject_morphed_surface_lat_lon(hit_pt, tf.resolved_altitude_m, morph);
    let terrain_elev = if elevation_enabled {
        dem_sampler(lat_deg, lon_deg)
    } else {
        0.0
    };
    let (p_zero, frame_zero) = project_morphed_point_and_frame(lat_deg, lon_deg, 0.0, morph);
    let relief_scale = (1.0 - morph.map_2d_morph.clamp(0.0, 1.0)).max(0.05);
    let altitude_m = if morph.map_2d_morph >= 0.999 {
        tf.resolved_altitude_m
    } else {
        hit_pt.sub(p_zero).dot(frame_zero.up) / relief_scale
    };

    Some(EarthRayHit {
        lat_deg,
        lon_deg,
        altitude_m,
        terrain_elevation_m: terrain_elev,
        world_ecef: [hit_pt.x, hit_pt.y, hit_pt.z],
        surface_normal_ecef: [normal.x, normal.y, normal.z],
        distance_m: best_t,
        object_id: Some(tf.object_id),
    })
}

#[allow(clippy::too_many_arguments)]
fn intersect_mesh_with_bvh(
    ray_origin: DVec3,
    dir: DVec3,
    anchor_ecef: [f64; 3],
    model_cols: [[f64; 3]; 3],
    local_aabb_min: [f32; 3],
    local_aabb_max: [f32; 3],
    mesh: &CompiledMeshEntry,
    max_t: f64,
) -> Option<(f64, DVec3)> {
    let c0 = DVec3::new(model_cols[0][0], model_cols[0][1], model_cols[0][2]);
    let c1 = DVec3::new(model_cols[1][0], model_cols[1][1], model_cols[1][2]);
    let c2 = DVec3::new(model_cols[2][0], model_cols[2][1], model_cols[2][2]);

    let r0 = c1.cross(c2);
    let det = c0.dot(r0);
    if det.abs() < 1e-14 {
        return None;
    }
    let inv_det = 1.0 / det;
    let r1 = c2.cross(c0);
    let r2 = c0.cross(c1);

    let anchor = DVec3::new(anchor_ecef[0], anchor_ecef[1], anchor_ecef[2]);
    let rel_o = ray_origin.sub(anchor);
    let lo = [
        r0.dot(rel_o) * inv_det,
        r1.dot(rel_o) * inv_det,
        r2.dot(rel_o) * inv_det,
    ];
    let ld = [
        r0.dot(dir) * inv_det,
        r1.dot(dir) * inv_det,
        r2.dot(dir) * inv_det,
    ];

    if !ray_intersects_aabb(lo, ld, local_aabb_min, local_aabb_max, max_t) {
        return None;
    }

    let (best_t, ln) = mesh
        .bvh
        .intersect_ray(lo, ld, &mesh.asset.vertices, &mesh.asset.indices, max_t)?;

    let wn_raw = r0
        .scale(ln[0] * det.signum())
        .add(r1.scale(ln[1] * det.signum()))
        .add(r2.scale(ln[2] * det.signum()));
    let wn = if wn_raw.length() > 1e-9 {
        let mut n = wn_raw.normalize();
        if n.dot(dir) > 0.0 {
            n = n.scale(-1.0);
        }
        n
    } else {
        dir.scale(-1.0)
    };
    Some((best_t, wn))
}

fn world_hit_to_geodetic(hit_pt: DVec3, fallback_alt_m: f64, morph: SurfaceMorphParams) -> Geodetic {
    let (lat_deg, lon_deg) = unproject_morphed_surface_lat_lon(hit_pt, fallback_alt_m, morph);
    let altitude_m = if morph.map_2d_morph >= 0.999 {
        fallback_alt_m
    } else if morph.flat_blend <= 1e-6 {
        ecef_to_geodetic(hit_pt).height_m
    } else {
        let (p_zero, frame_zero) = project_morphed_point_and_frame(lat_deg, lon_deg, 0.0, morph);
        let relief_scale = (1.0 - morph.map_2d_morph.clamp(0.0, 1.0)).max(0.05);
        hit_pt.sub(p_zero).dot(frame_zero.up) / relief_scale
    };
    Geodetic::new(lat_deg, lon_deg, altitude_m)
}

/// Closest approach between a ray `(ray_origin, ray_dir)` (`t >= 0`) and finite 3D segment `[a, b]`
/// (`u in [0, 1]`). Returns `(t_ray, u_seg, point_on_ray, point_on_segment)`.
fn closest_ray_to_segment(
    ray_origin: DVec3,
    ray_dir: DVec3,
    a: DVec3,
    b: DVec3,
) -> Option<(f64, f64, DVec3, DVec3)> {
    let seg = b.sub(a);
    let c = seg.dot(seg);
    let w0 = ray_origin.sub(a);
    if c < 1e-12 {
        let t = (-ray_dir.dot(w0)).max(0.0);
        let pr = ray_origin.add(ray_dir.scale(t));
        return Some((t, 0.0, pr, a));
    }
    let a_dot = 1.0; // ray_dir is unit length
    let b_dot = ray_dir.dot(seg);
    let d = ray_dir.dot(w0);
    let e = seg.dot(w0);
    let denom = a_dot * c - b_dot * b_dot;

    let (mut t_ray, mut u_seg) = if denom.abs() > 1e-12 {
        let u = ((a_dot * e - b_dot * d) / denom).clamp(0.0, 1.0);
        let t = (b_dot * u - d).max(0.0);
        (t, u)
    } else {
        // Nearly parallel: clamp endpoint closest to ray
        let u = (e / c).clamp(0.0, 1.0);
        let t = (b_dot * u - d).max(0.0);
        (t, u)
    };
    // Re-clamp u against final t_ray if t_ray hit 0.0
    if t_ray == 0.0 {
        u_seg = (e / c).clamp(0.0, 1.0);
        t_ray = (b_dot * u_seg - d).max(0.0);
    }

    let pr = ray_origin.add(ray_dir.scale(t_ray));
    let ps = a.add(seg.scale(u_seg));
    Some((t_ray, u_seg, pr, ps))
}

#[inline]
fn ray_intersects_aabb(
    lo: [f64; 3],
    ld: [f64; 3],
    min_b: [f32; 3],
    max_b: [f32; 3],
    max_t: f64,
) -> bool {
    let mut t_min = 0.0_f64;
    let mut t_max = max_t;
    for k in 0..3 {
        let b0 = min_b[k] as f64 - 1e-4;
        let b1 = max_b[k] as f64 + 1e-4;
        if ld[k].abs() < 1e-12 {
            if lo[k] < b0 || lo[k] > b1 {
                return false;
            }
        } else {
            let inv = 1.0 / ld[k];
            let mut t1 = (b0 - lo[k]) * inv;
            let mut t2 = (b1 - lo[k]) * inv;
            if t1 > t2 {
                std::mem::swap(&mut t1, &mut t2);
            }
            t_min = t_min.max(t1);
            t_max = t_max.min(t2);
            if t_min > t_max {
                return false;
            }
        }
    }
    t_max > RAY_NEAR_EPS
}
