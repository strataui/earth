use strata_render::camera64::DVec3;
use strata_render::scene3d::RteTileVertex;

use crate::geodesy::{
    geodetic_to_ecef, wgs84, wrap_longitude, AltitudeMode, GeoPosition, Geodetic, LocalFrame,
    SurfaceMorphParams,
};

use super::internal::CompiledMeshEntry;
use super::mesh_builders::finalize_mesh_entry;

pub(super) fn build_polyline_world_mesh(
    id: u64,
    revision: u64,
    points: &[GeoPosition],
    radius_m: f64,
    elevation_enabled: bool,
    morph: SurfaceMorphParams,
    dem_sampler: &dyn Fn(f64, f64) -> f64,
) -> CompiledMeshEntry {
    if points.len() < 2 {
        return finalize_mesh_entry(id, revision, Vec::new(), Vec::new(), 0.0);
    }
    let flat_t = morph.flat_blend.clamp(0.0, 1.0);
    let map_2d = morph.map_2d_morph.clamp(0.0, 1.0);

    let resolve_height = |gp: &GeoPosition| -> f64 {
        let terr = match gp.altitude_mode {
            AltitudeMode::Terrain if elevation_enabled => dem_sampler(gp.lat_deg, gp.lon_deg),
            _ => 0.0,
        };
        gp.resolve_height_m(elevation_enabled, terr)
    };

    let p0 = points[0];
    let h0 = resolve_height(&p0);
    let frame0 = LocalFrame::at(p0.lat_deg, p0.lon_deg);
    let ecef0 = geodetic_to_ecef(Geodetic::new(p0.lat_deg, p0.lon_deg, h0));
    let cos_p0 = p0.lat_deg.to_radians().cos().abs().max(0.25);
    let cos_scale_0 = cos_p0 + (1.0 - cos_p0) * map_2d;

    // Express every waypoint in `p0`'s focus-independent local ENU / flat frame `(east_m, north_m, up_m)`.
    // `compute_object_transform` rotates & scales `[col0, col1, col2]` into world space and applies
    // 2D periodic east-wrapping and altitude lift to `anchor_dvec` in lockstep.
    let resolve_local_pt = |gp: &GeoPosition| -> (DVec3, DVec3) {
        let h = resolve_height(gp);
        let ecef = geodetic_to_ecef(Geodetic::new(gp.lat_deg, gp.lon_deg, h));
        let rel_ecef = ecef.sub(ecef0);
        let curved_local = DVec3::new(
            rel_ecef.dot(frame0.east),
            rel_ecef.dot(frame0.north),
            rel_ecef.dot(frame0.up),
        );
        let curved_frame = LocalFrame::at(gp.lat_deg, gp.lon_deg);
        let curved_up_local = DVec3::new(
            curved_frame.up.dot(frame0.east),
            curved_frame.up.dot(frame0.north),
            curved_frame.up.dot(frame0.up),
        );

        let dlon_deg = wrap_longitude(gp.lon_deg - p0.lon_deg);
        let dlat_deg = gp.lat_deg - p0.lat_deg;
        let flat_east = dlon_deg.to_radians() * wgs84::A * cos_scale_0;
        let flat_north = dlat_deg.to_radians() * wgs84::A;
        let rel_lift_2d = (h.max(0.0) - h0.max(0.0)) * 0.02 * map_2d;
        let flat_up = (h - h0) * (1.0 - map_2d) + rel_lift_2d;

        let local_pos = DVec3::new(
            curved_local.x + (flat_east - curved_local.x) * flat_t,
            curved_local.y + (flat_north - curved_local.y) * flat_t,
            curved_local.z + (flat_up - curved_local.z) * flat_t,
        );
        let local_up = DVec3::new(
            curved_up_local.x * (1.0 - flat_t),
            curved_up_local.y * (1.0 - flat_t),
            curved_up_local.z + (1.0 - curved_up_local.z) * flat_t,
        )
        .normalize();
        (local_pos, local_up)
    };

    let r = radius_m.max(0.05);
    let sides = 8usize;
    let mut verts = Vec::with_capacity(points.len() * sides);
    let mut inds = Vec::with_capacity((points.len() - 1) * sides * 6);

    let local_pts: Vec<(DVec3, DVec3)> = points.iter().map(resolve_local_pt).collect();

    for (i, &(pt, up_vec)) in local_pts.iter().enumerate() {
        let tangent = if i == 0 {
            local_pts[1].0.sub(pt)
        } else if i + 1 == local_pts.len() {
            pt.sub(local_pts[i - 1].0)
        } else {
            local_pts[i + 1].0.sub(local_pts[i - 1].0)
        };
        let t_dir = if tangent.length() > 1e-6 {
            tangent.normalize()
        } else {
            DVec3::new(0.0, 1.0, 0.0)
        };
        let side_a_raw = t_dir.cross(up_vec);
        let side_a = if side_a_raw.length() > 1e-6 {
            side_a_raw.normalize()
        } else {
            DVec3::new(1.0, 0.0, 0.0)
        };
        let side_b = side_a.cross(t_dir).normalize();

        for s in 0..sides {
            let u = s as f32 / sides as f32;
            let (sn, cs) = (u * std::f32::consts::TAU).sin_cos();
            let n = side_a.scale(cs as f64).add(side_b.scale(sn as f64));
            let pos = pt.add(n.scale(r));
            verts.push(RteTileVertex::new(
                [pos.x as f32, pos.y as f32, pos.z as f32],
                [n.x as f32, n.y as f32, n.z as f32],
                [u, i as f32 / (local_pts.len() - 1) as f32],
            ));
        }
    }

    let stride = sides as u32;
    for i in 0..(local_pts.len() as u32 - 1) {
        for s in 0..stride {
            let s_next = (s + 1) % stride;
            let i00 = i * stride + s;
            let i10 = i * stride + s_next;
            let i01 = (i + 1) * stride + s;
            let i11 = (i + 1) * stride + s_next;
            inds.extend_from_slice(&[i00, i10, i11, i00, i11, i01]);
        }
    }

    finalize_mesh_entry(id, revision, verts, inds, 0.0)
}

/// Builds a world-aligned polyline mesh (flat ribbon strip in 2D, smooth 8-sided tube in 2.5D/3D)
/// anchored at `world_pts[0].0`.
pub(super) fn build_entity_polyline_mesh(
    id: u64,
    revision: u64,
    world_pts: &[(DVec3, Geodetic, LocalFrame)],
    radius_m: f64,
    is_canon_2d: bool,
) -> CompiledMeshEntry {
    if world_pts.len() < 2 {
        return finalize_mesh_entry(id, revision, Vec::new(), Vec::new(), 0.0);
    }
    let anchor = world_pts[0].0;
    let r = radius_m.max(0.005);

    if is_canon_2d {
        // Flat ground-flush ribbon strip on the 2D plane (zero parallax offset).
        let mut verts = Vec::with_capacity(world_pts.len() * 2);
        let mut inds = Vec::with_capacity((world_pts.len() - 1) * 6);
        for (i, &(pt, _, frame)) in world_pts.iter().enumerate() {
            let tangent = if i == 0 {
                world_pts[1].0.sub(pt)
            } else if i + 1 == world_pts.len() {
                pt.sub(world_pts[i - 1].0)
            } else {
                world_pts[i + 1].0.sub(world_pts[i - 1].0)
            };
            let t_dir = if tangent.length() > 1e-6 {
                tangent.normalize()
            } else {
                frame.north
            };
            let side_raw = t_dir.cross(frame.up);
            let side = if side_raw.length() > 1e-6 {
                side_raw.normalize()
            } else {
                frame.east
            };
            let rel = pt.sub(anchor);
            let left = rel.sub(side.scale(r));
            let right = rel.add(side.scale(r));
            let v_uv = i as f32 / (world_pts.len() - 1) as f32;
            let n = [frame.up.x as f32, frame.up.y as f32, frame.up.z as f32];
            verts.push(RteTileVertex::new(
                [left.x as f32, left.y as f32, left.z as f32],
                n,
                [0.0, v_uv],
            ));
            verts.push(RteTileVertex::new(
                [right.x as f32, right.y as f32, right.z as f32],
                n,
                [1.0, v_uv],
            ));
        }
        for i in 0..(world_pts.len() as u32 - 1) {
            let i0 = i * 2;
            inds.extend_from_slice(&[i0, i0 + 1, i0 + 3, i0, i0 + 3, i0 + 2]);
        }
        return finalize_mesh_entry(id, revision, verts, inds, 0.0);
    }

    let sides = 8usize;
    let mut verts = Vec::with_capacity(world_pts.len() * sides);
    let mut inds = Vec::with_capacity((world_pts.len() - 1) * sides * 6);
    for (i, &(pt, _, frame)) in world_pts.iter().enumerate() {
        let tangent = if i == 0 {
            world_pts[1].0.sub(pt)
        } else if i + 1 == world_pts.len() {
            pt.sub(world_pts[i - 1].0)
        } else {
            world_pts[i + 1].0.sub(world_pts[i - 1].0)
        };
        let t_dir = if tangent.length() > 1e-6 {
            tangent.normalize()
        } else {
            frame.north
        };
        let side_a_raw = t_dir.cross(frame.up);
        let side_a = if side_a_raw.length() > 1e-6 {
            side_a_raw.normalize()
        } else {
            frame.east
        };
        let side_b = side_a.cross(t_dir).normalize();
        let rel = pt.sub(anchor);
        let v_uv = i as f32 / (world_pts.len() - 1) as f32;
        for s in 0..sides {
            let u = s as f32 / sides as f32;
            let (sn, cs) = (u * std::f32::consts::TAU).sin_cos();
            let n = side_a.scale(cs as f64).add(side_b.scale(sn as f64));
            let pos = rel.add(n.scale(r));
            verts.push(RteTileVertex::new(
                [pos.x as f32, pos.y as f32, pos.z as f32],
                [n.x as f32, n.y as f32, n.z as f32],
                [u, v_uv],
            ));
        }
    }
    let stride = sides as u32;
    for i in 0..(world_pts.len() as u32 - 1) {
        for s in 0..stride {
            let sn = (s + 1) % stride;
            let i00 = i * stride + s;
            let i10 = i * stride + sn;
            let i01 = (i + 1) * stride + s;
            let i11 = (i + 1) * stride + sn;
            inds.extend_from_slice(&[i00, i10, i11, i00, i11, i01]);
        }
    }
    finalize_mesh_entry(id, revision, verts, inds, 0.0)
}
