use strata_render::scene3d::RteTileVertex;

use crate::bvh::AnalyticalShape;

use super::internal::CompiledMeshEntry;
use super::mesh_builders::{finalize_mesh_entry, finalize_mesh_entry_with_shape};
use super::types::ObjectAnchor;

pub(super) fn build_box_mesh(
    id: u64,
    revision: u64,
    width_m: f64,
    depth_m: f64,
    height_m: f64,
    anchor: ObjectAnchor,
) -> CompiledMeshEntry {
    let hx = (width_m.max(0.01) * 0.5) as f32;
    let hy = (depth_m.max(0.01) * 0.5) as f32;
    let h = height_m.max(0.01) as f32;
    let (z0, z1) = match anchor {
        ObjectAnchor::Center => (-h * 0.5, h * 0.5),
        ObjectAnchor::Base => (0.0, h),
        ObjectAnchor::Waterline(w) => (-w, h - w),
    };
    let mut verts = Vec::with_capacity(24);
    let mut inds = Vec::with_capacity(36);
    let mut push_quad = |p: [[f32; 3]; 4], n: [f32; 3]| {
        let base = verts.len() as u32;
        verts.push(RteTileVertex::new(p[0], n, [0.0, 0.0]));
        verts.push(RteTileVertex::new(p[1], n, [1.0, 0.0]));
        verts.push(RteTileVertex::new(p[2], n, [1.0, 1.0]));
        verts.push(RteTileVertex::new(p[3], n, [0.0, 1.0]));
        inds.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    };
    // +Z Top
    push_quad(
        [[-hx, -hy, z1], [hx, -hy, z1], [hx, hy, z1], [-hx, hy, z1]],
        [0.0, 0.0, 1.0],
    );
    // -Z Bottom
    push_quad(
        [[-hx, hy, z0], [hx, hy, z0], [hx, -hy, z0], [-hx, -hy, z0]],
        [0.0, 0.0, -1.0],
    );
    // +X East
    push_quad(
        [[hx, -hy, z0], [hx, hy, z0], [hx, hy, z1], [hx, -hy, z1]],
        [1.0, 0.0, 0.0],
    );
    // -X West
    push_quad(
        [[-hx, hy, z0], [-hx, -hy, z0], [-hx, -hy, z1], [-hx, hy, z1]],
        [-1.0, 0.0, 0.0],
    );
    // +Y North
    push_quad(
        [[hx, hy, z0], [-hx, hy, z0], [-hx, hy, z1], [hx, hy, z1]],
        [0.0, 1.0, 0.0],
    );
    // -Y South
    push_quad(
        [[-hx, -hy, z0], [hx, -hy, z0], [hx, -hy, z1], [-hx, -hy, z1]],
        [0.0, -1.0, 0.0],
    );
    finalize_mesh_entry_with_shape(
        id,
        revision,
        verts,
        inds,
        0.0,
        AnalyticalShape::Box {
            min: [-hx as f64, -hy as f64, z0 as f64],
            max: [hx as f64, hy as f64, z1 as f64],
        },
    )
}

pub(super) fn build_sphere_mesh(
    id: u64,
    revision: u64,
    radius_m: f64,
    segments: u32,
    rings: u32,
    anchor: ObjectAnchor,
) -> CompiledMeshEntry {
    let r = radius_m.max(0.01) as f32;
    let seg = segments.max(8);
    let rng = rings.max(6);
    let z_off = match anchor {
        ObjectAnchor::Center => 0.0,
        ObjectAnchor::Base => r,
        ObjectAnchor::Waterline(w) => r - w,
    };
    let mut verts = Vec::with_capacity(((seg + 1) * (rng + 1)) as usize);
    let mut inds = Vec::with_capacity((seg * rng * 6) as usize);
    for iy in 0..=rng {
        let v = iy as f32 / rng as f32;
        let phi = v * std::f32::consts::PI;
        let (sp, cp) = phi.sin_cos();
        for ix in 0..=seg {
            let u = ix as f32 / seg as f32;
            let theta = u * std::f32::consts::TAU;
            let (st, ct) = theta.sin_cos();
            let nx = sp * ct;
            let ny = sp * st;
            let nz = cp;
            verts.push(RteTileVertex::new(
                [nx * r, ny * r, nz * r + z_off],
                [nx, ny, nz],
                [u, v],
            ));
        }
    }
    let stride = seg + 1;
    for iy in 0..rng {
        for ix in 0..seg {
            let i00 = iy * stride + ix;
            let i10 = i00 + 1;
            let i01 = (iy + 1) * stride + ix;
            let i11 = i01 + 1;
            inds.extend_from_slice(&[i00, i01, i11, i00, i11, i10]);
        }
    }
    finalize_mesh_entry_with_shape(
        id,
        revision,
        verts,
        inds,
        0.0,
        AnalyticalShape::Ellipsoid {
            center: [0.0, 0.0, z_off as f64],
            radii: [r as f64, r as f64, r as f64],
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_ellipsoid_mesh(
    id: u64,
    revision: u64,
    radius_x_m: f64,
    radius_y_m: f64,
    radius_z_m: f64,
    segments: u32,
    rings: u32,
    anchor: ObjectAnchor,
) -> CompiledMeshEntry {
    let rx = radius_x_m.max(0.01) as f32;
    let ry = radius_y_m.max(0.01) as f32;
    let rz = radius_z_m.max(0.01) as f32;
    let seg = segments.max(8);
    let rng = rings.max(6);
    let z_off = match anchor {
        ObjectAnchor::Center => 0.0,
        ObjectAnchor::Base => rz,
        ObjectAnchor::Waterline(w) => rz - w,
    };
    let mut verts = Vec::with_capacity(((seg + 1) * (rng + 1)) as usize);
    let mut inds = Vec::with_capacity((seg * rng * 6) as usize);
    for iy in 0..=rng {
        let v = iy as f32 / rng as f32;
        let phi = v * std::f32::consts::PI;
        let (sp, cp) = phi.sin_cos();
        for ix in 0..=seg {
            let u = ix as f32 / seg as f32;
            let theta = u * std::f32::consts::TAU;
            let (st, ct) = theta.sin_cos();
            let dx = sp * ct;
            let dy = sp * st;
            let dz = cp;
            let n_raw = [dx / rx, dy / ry, dz / rz];
            let n_len = (n_raw[0] * n_raw[0] + n_raw[1] * n_raw[1] + n_raw[2] * n_raw[2])
                .sqrt()
                .max(1e-6);
            verts.push(RteTileVertex::new(
                [dx * rx, dy * ry, dz * rz + z_off],
                [n_raw[0] / n_len, n_raw[1] / n_len, n_raw[2] / n_len],
                [u, v],
            ));
        }
    }
    let stride = seg + 1;
    for iy in 0..rng {
        for ix in 0..seg {
            let i00 = iy * stride + ix;
            let i10 = i00 + 1;
            let i01 = (iy + 1) * stride + ix;
            let i11 = i01 + 1;
            inds.extend_from_slice(&[i00, i01, i11, i00, i11, i10]);
        }
    }
    finalize_mesh_entry_with_shape(
        id,
        revision,
        verts,
        inds,
        0.0,
        AnalyticalShape::Ellipsoid {
            center: [0.0, 0.0, z_off as f64],
            radii: [rx as f64, ry as f64, rz as f64],
        },
    )
}

pub(super) fn build_plane_mesh(
    id: u64,
    revision: u64,
    width_m: f64,
    depth_m: f64,
    subdivisions_x: u32,
    subdivisions_y: u32,
) -> CompiledMeshEntry {
    let w = width_m.max(0.01) as f32;
    let d = depth_m.max(0.01) as f32;
    let sx = subdivisions_x.max(1);
    let sy = subdivisions_y.max(1);
    let mut verts = Vec::with_capacity(((sx + 1) * (sy + 1)) as usize);
    let mut inds = Vec::with_capacity((sx * sy * 6) as usize);
    for iy in 0..=sy {
        let v = iy as f32 / sy as f32;
        let y = (v - 0.5) * d;
        for ix in 0..=sx {
            let u = ix as f32 / sx as f32;
            let x = (u - 0.5) * w;
            verts.push(RteTileVertex::new([x, y, 0.0], [0.0, 0.0, 1.0], [u, v]));
        }
    }
    let stride = sx + 1;
    for iy in 0..sy {
        for ix in 0..sx {
            let i00 = iy * stride + ix;
            let i10 = i00 + 1;
            let i01 = (iy + 1) * stride + ix;
            let i11 = i01 + 1;
            inds.extend_from_slice(&[i00, i10, i11, i00, i11, i01]);
        }
    }
    finalize_mesh_entry_with_shape(
        id,
        revision,
        verts,
        inds,
        0.0,
        AnalyticalShape::Plane {
            half_w: (w as f64) * 0.5,
            half_d: (d as f64) * 0.5,
        },
    )
}

pub(super) fn build_capsule_mesh(
    id: u64,
    revision: u64,
    radius_m: f64,
    length_m: f64,
    segments: u32,
    anchor: ObjectAnchor,
) -> CompiledMeshEntry {
    let r = radius_m.max(0.01) as f32;
    let half_l = (length_m.max(0.0) * 0.5) as f32;
    let seg = segments.max(8);
    let hemi_rings = 6u32;
    let total_rings = hemi_rings * 2 + 1;
    let z_shift = match anchor {
        ObjectAnchor::Center => 0.0,
        ObjectAnchor::Base => half_l + r,
        ObjectAnchor::Waterline(w) => half_l + r - w,
    };
    let mut verts = Vec::with_capacity(((seg + 1) * (total_rings + 1)) as usize);
    let mut inds = Vec::with_capacity((seg * total_rings * 6) as usize);
    for ir in 0..=total_rings {
        let (phi, cz) = if ir <= hemi_rings {
            let t = ir as f32 / hemi_rings as f32;
            (t * std::f32::consts::FRAC_PI_2, half_l)
        } else {
            let t = (ir - hemi_rings - 1) as f32 / hemi_rings as f32;
            (
                std::f32::consts::FRAC_PI_2 + t * std::f32::consts::FRAC_PI_2,
                -half_l,
            )
        };
        let (sp, cp) = phi.sin_cos();
        let v = ir as f32 / total_rings as f32;
        for ix in 0..=seg {
            let u = ix as f32 / seg as f32;
            let (st, ct) = (u * std::f32::consts::TAU).sin_cos();
            let nx = sp * ct;
            let ny = sp * st;
            let nz = cp;
            verts.push(RteTileVertex::new(
                [nx * r, ny * r, cz + nz * r + z_shift],
                [nx, ny, nz],
                [u, v],
            ));
        }
    }
    let stride = seg + 1;
    for ir in 0..total_rings {
        for ix in 0..seg {
            let i00 = ir * stride + ix;
            let i10 = i00 + 1;
            let i01 = (ir + 1) * stride + ix;
            let i11 = i01 + 1;
            inds.extend_from_slice(&[i00, i01, i11, i00, i11, i10]);
        }
    }
    finalize_mesh_entry_with_shape(
        id,
        revision,
        verts,
        inds,
        0.0,
        AnalyticalShape::Capsule {
            radius: r as f64,
            z_a: (-half_l + z_shift) as f64,
            z_b: (half_l + z_shift) as f64,
        },
    )
}

pub(super) fn build_frustum_mesh(
    id: u64,
    revision: u64,
    r_top: f32,
    r_bot: f32,
    height: f32,
    seg: u32,
    anchor: ObjectAnchor,
) -> CompiledMeshEntry {
    let (z0, z1) = match anchor {
        ObjectAnchor::Center => (-height * 0.5, height * 0.5),
        ObjectAnchor::Base => (0.0, height),
        ObjectAnchor::Waterline(w) => (-w, height - w),
    };
    let mut verts = Vec::new();
    let mut inds = Vec::new();
    let slope_z = (r_bot - r_top) / height.max(1e-5);

    let side_base = 0u32;
    for ix in 0..=seg {
        let u = ix as f32 / seg as f32;
        let (st, ct) = (u * std::f32::consts::TAU).sin_cos();
        let n_len = (1.0 + slope_z * slope_z).sqrt();
        let n = [ct / n_len, st / n_len, slope_z / n_len];
        verts.push(RteTileVertex::new(
            [ct * r_bot, st * r_bot, z0],
            n,
            [u, 0.0],
        ));
        verts.push(RteTileVertex::new(
            [ct * r_top, st * r_top, z1],
            n,
            [u, 1.0],
        ));
    }
    for ix in 0..seg {
        let b0 = side_base + ix * 2;
        let t0 = b0 + 1;
        let b1 = b0 + 2;
        let t1 = b0 + 3;
        inds.extend_from_slice(&[b0, b1, t1, b0, t1, t0]);
    }

    if r_top > 1e-5 {
        let center_idx = verts.len() as u32;
        verts.push(RteTileVertex::new(
            [0.0, 0.0, z1],
            [0.0, 0.0, 1.0],
            [0.5, 0.5],
        ));
        for ix in 0..=seg {
            let (st, ct) = ((ix as f32 / seg as f32) * std::f32::consts::TAU).sin_cos();
            verts.push(RteTileVertex::new(
                [ct * r_top, st * r_top, z1],
                [0.0, 0.0, 1.0],
                [0.5 + 0.5 * ct, 0.5 + 0.5 * st],
            ));
        }
        for ix in 0..seg {
            inds.extend_from_slice(&[center_idx, center_idx + 1 + ix, center_idx + 2 + ix]);
        }
    }

    if r_bot > 1e-5 {
        let center_idx = verts.len() as u32;
        verts.push(RteTileVertex::new(
            [0.0, 0.0, z0],
            [0.0, 0.0, -1.0],
            [0.5, 0.5],
        ));
        for ix in 0..=seg {
            let (st, ct) = ((ix as f32 / seg as f32) * std::f32::consts::TAU).sin_cos();
            verts.push(RteTileVertex::new(
                [ct * r_bot, st * r_bot, z0],
                [0.0, 0.0, -1.0],
                [0.5 + 0.5 * ct, 0.5 + 0.5 * st],
            ));
        }
        for ix in 0..seg {
            inds.extend_from_slice(&[center_idx, center_idx + 2 + ix, center_idx + 1 + ix]);
        }
    }

    finalize_mesh_entry_with_shape(
        id,
        revision,
        verts,
        inds,
        0.0,
        AnalyticalShape::Cylinder {
            radius_top: r_top as f64,
            radius_bottom: r_bot as f64,
            z_min: z0 as f64,
            z_max: z1 as f64,
        },
    )
}

/// Builds a precision 3D surveyor beacon pin whose tip touches `(0, 0, 0)` and rises to `height`.
/// Includes a bright collar band (`uv.y = 1.0`) for crisp legibility against both bright snow and dark ocean.
pub(super) fn build_beacon_pin_mesh(
    id: u64,
    revision: u64,
    height: f32,
    radius: f32,
) -> CompiledMeshEntry {
    let seg = 20u32;
    // Profile rings `(z_frac, r_frac, accent_v)` from sharp ground tip `(0.0)` up to crown `(1.0)`:
    let profile: &[(f32, f32, f32)] = &[
        (0.00, 0.00, 0.0),
        (0.42, 0.34, 0.0),
        (0.56, 0.72, 0.0),
        (0.63, 0.88, 1.0), // crisp white surveyor ring
        (0.71, 0.98, 1.0), // crisp white surveyor ring
        (0.78, 1.00, 0.0),
        (0.88, 0.86, 0.0),
        (0.95, 0.54, 0.25),
        (1.00, 0.00, 0.45),
    ];

    let rings = profile.len();
    let mut verts = Vec::with_capacity(rings * (seg as usize + 1));
    let mut inds = Vec::with_capacity((rings - 1) * seg as usize * 6);

    for (ir, &(zf, rf, accent_v)) in profile.iter().enumerate() {
        let z = zf * height;
        let r = rf * radius;
        let prev = profile[ir.saturating_sub(1)];
        let next = profile[(ir + 1).min(rings - 1)];
        let dz = ((next.0 - prev.0) * height).max(1e-4);
        let dr = (prev.1 - next.1) * radius;
        let n_len = (dz * dz + dr * dr).sqrt().max(1e-5);
        let nr = dz / n_len;
        let nz = dr / n_len;

        for ix in 0..=seg {
            let u = ix as f32 / seg as f32;
            let (st, ct) = (u * std::f32::consts::TAU).sin_cos();
            let normal = if ir + 1 == rings {
                [0.0, 0.0, 1.0]
            } else {
                [ct * nr, st * nr, nz]
            };
            verts.push(RteTileVertex::new(
                [ct * r, st * r, z],
                normal,
                [u, accent_v],
            ));
        }
    }

    let stride = seg + 1;
    for ir in 0..(rings as u32 - 1) {
        for ix in 0..seg {
            let i00 = ir * stride + ix;
            let i10 = i00 + 1;
            let i01 = (ir + 1) * stride + ix;
            let i11 = i01 + 1;
            inds.extend_from_slice(&[i00, i10, i11, i00, i11, i01]);
        }
    }

    finalize_mesh_entry(id, revision, verts, inds, 0.88)
}

pub(super) fn build_extruded_polygon_mesh(
    id: u64,
    revision: u64,
    footprint: &[[f64; 2]],
    height: f32,
) -> CompiledMeshEntry {
    if footprint.len() < 3 {
        return finalize_mesh_entry(id, revision, Vec::new(), Vec::new(), 0.0);
    }
    let pts: Vec<[f32; 2]> = footprint
        .iter()
        .map(|p| [p[0] as f32, p[1] as f32])
        .collect();

    // Ensure counter-clockwise winding in XY.
    let mut signed_area2 = 0.0f32;
    for i in 0..pts.len() {
        let a = pts[i];
        let b = pts[(i + 1) % pts.len()];
        signed_area2 += a[0] * b[1] - b[0] * a[1];
    }
    let ccw_pts: Vec<[f32; 2]> = if signed_area2 >= 0.0 {
        pts
    } else {
        pts.into_iter().rev().collect()
    };

    let mut verts = Vec::new();
    let mut inds = Vec::new();

    // Perimeter walls
    for i in 0..ccw_pts.len() {
        let a = ccw_pts[i];
        let b = ccw_pts[(i + 1) % ccw_pts.len()];
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let len = (dx * dx + dy * dy).sqrt().max(1e-5);
        let n = [dy / len, -dx / len, 0.0];
        let base = verts.len() as u32;
        verts.push(RteTileVertex::new([a[0], a[1], 0.0], n, [0.0, 0.0]));
        verts.push(RteTileVertex::new([b[0], b[1], 0.0], n, [1.0, 0.0]));
        verts.push(RteTileVertex::new([b[0], b[1], height], n, [1.0, 1.0]));
        verts.push(RteTileVertex::new([a[0], a[1], height], n, [0.0, 1.0]));
        inds.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    // Ear-clipping triangulation for roof (+Z) and floor (-Z)
    let roof_base = verts.len() as u32;
    for p in &ccw_pts {
        verts.push(RteTileVertex::new(
            [p[0], p[1], height],
            [0.0, 0.0, 1.0],
            [0.0, 0.0],
        ));
    }
    let floor_base = verts.len() as u32;
    for p in &ccw_pts {
        verts.push(RteTileVertex::new(
            [p[0], p[1], 0.0],
            [0.0, 0.0, -1.0],
            [0.0, 0.0],
        ));
    }

    let mut rem: Vec<usize> = (0..ccw_pts.len()).collect();
    let mut guard = 0usize;
    while rem.len() >= 3 && guard < ccw_pts.len() * ccw_pts.len() + 8 {
        guard += 1;
        let mut clipped = false;
        for ri in 0..rem.len() {
            let i_prev = rem[(ri + rem.len() - 1) % rem.len()];
            let i_curr = rem[ri];
            let i_next = rem[(ri + 1) % rem.len()];
            let a = ccw_pts[i_prev];
            let b = ccw_pts[i_curr];
            let c = ccw_pts[i_next];
            let cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
            if cross <= 1e-6 {
                continue;
            }
            let any_inside = rem.iter().any(|&k| {
                k != i_prev && k != i_curr && k != i_next && point_in_tri_2d(ccw_pts[k], a, b, c)
            });
            if !any_inside {
                inds.extend_from_slice(&[
                    roof_base + i_prev as u32,
                    roof_base + i_curr as u32,
                    roof_base + i_next as u32,
                ]);
                inds.extend_from_slice(&[
                    floor_base + i_prev as u32,
                    floor_base + i_next as u32,
                    floor_base + i_curr as u32,
                ]);
                rem.remove(ri);
                clipped = true;
                break;
            }
        }
        if !clipped {
            let i0 = rem[0] as u32;
            for k in 1..(rem.len() - 1) {
                let i1 = rem[k] as u32;
                let i2 = rem[k + 1] as u32;
                inds.extend_from_slice(&[roof_base + i0, roof_base + i1, roof_base + i2]);
                inds.extend_from_slice(&[floor_base + i0, floor_base + i2, floor_base + i1]);
            }
            break;
        }
    }

    finalize_mesh_entry(id, revision, verts, inds, 0.0)
}

#[inline]
fn point_in_tri_2d(p: [f32; 2], a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> bool {
    let e0 = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
    let e1 = (c[0] - b[0]) * (p[1] - b[1]) - (c[1] - b[1]) * (p[0] - b[0]);
    let e2 = (a[0] - c[0]) * (p[1] - c[1]) - (a[1] - c[1]) * (p[0] - c[0]);
    e0 >= -1e-5 && e1 >= -1e-5 && e2 >= -1e-5
}
