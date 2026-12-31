use strata_render::scene3d::RteTileVertex;

use super::internal::CompiledMeshEntry;
use super::mesh_builders::finalize_mesh_entry;

pub(super) fn build_flat_disc_mesh(id: u64, revision: u64, radius: f32, seg: u32) -> CompiledMeshEntry {
    let seg = seg.max(8);
    let r = radius.max(0.01);
    let mut verts = Vec::with_capacity((seg + 2) as usize);
    let mut inds = Vec::with_capacity((seg * 3) as usize);
    verts.push(RteTileVertex::new(
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.5, 0.5],
    ));
    for i in 0..=seg {
        let a = (i as f32 / seg as f32) * std::f32::consts::TAU;
        let (sa, ca) = a.sin_cos();
        verts.push(RteTileVertex::new(
            [ca * r, sa * r, 0.0],
            [0.0, 0.0, 1.0],
            [0.5 + 0.5 * ca, 0.5 + 0.5 * sa],
        ));
    }
    for i in 0..seg {
        inds.extend_from_slice(&[0, 1 + i, 2 + i]);
    }
    finalize_mesh_entry(id, revision, verts, inds, 0.0)
}

pub(super) fn build_diamond_mesh(id: u64, revision: u64, size: f32) -> CompiledMeshEntry {
    let r = (size * 0.5).max(0.01);
    let h = size.max(0.02);
    let mid = h * 0.5;
    let ring = [[r, 0.0, mid], [0.0, r, mid], [-r, 0.0, mid], [0.0, -r, mid]];
    let bot = [0.0, 0.0, 0.0];
    let top = [0.0, 0.0, h];
    let mut verts = Vec::with_capacity(24);
    let mut inds = Vec::with_capacity(24);
    let mut push_tri = |a: [f32; 3], b: [f32; 3], c: [f32; 3]| {
        let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let n_raw = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        let nl = (n_raw[0] * n_raw[0] + n_raw[1] * n_raw[1] + n_raw[2] * n_raw[2])
            .sqrt()
            .max(1e-6);
        let n = [n_raw[0] / nl, n_raw[1] / nl, n_raw[2] / nl];
        let base = verts.len() as u32;
        verts.push(RteTileVertex::new(a, n, [0.0, 0.0]));
        verts.push(RteTileVertex::new(b, n, [1.0, 0.0]));
        verts.push(RteTileVertex::new(c, n, [0.5, 1.0]));
        inds.extend_from_slice(&[base, base + 1, base + 2]);
    };
    for i in 0..4 {
        let p0 = ring[i];
        let p1 = ring[(i + 1) % 4];
        push_tri(p0, p1, top);
        push_tri(p1, p0, bot);
    }
    finalize_mesh_entry(id, revision, verts, inds, 0.0)
}

pub(super) fn build_selection_ring_mesh(
    id: u64,
    revision: u64,
    inner_r: f32,
    outer_r: f32,
    seg: u32,
) -> CompiledMeshEntry {
    let seg = seg.max(12);
    let ri = inner_r.max(0.01);
    let ro = outer_r.max(ri + 0.01);
    let mut verts = Vec::with_capacity(((seg + 1) * 2) as usize);
    let mut inds = Vec::with_capacity((seg * 6) as usize);
    for i in 0..=seg {
        let u = i as f32 / seg as f32;
        let (sa, ca) = (u * std::f32::consts::TAU).sin_cos();
        verts.push(RteTileVertex::new(
            [ca * ri, sa * ri, 0.0],
            [0.0, 0.0, 1.0],
            [u, 0.0],
        ));
        verts.push(RteTileVertex::new(
            [ca * ro, sa * ro, 0.0],
            [0.0, 0.0, 1.0],
            [u, 1.0],
        ));
    }
    for i in 0..seg {
        let b = i * 2;
        inds.extend_from_slice(&[b, b + 1, b + 3, b, b + 3, b + 2]);
    }
    finalize_mesh_entry(id, revision, verts, inds, 0.0)
}

fn append_beam_box(
    verts: &mut Vec<RteTileVertex>,
    inds: &mut Vec<u32>,
    a: [f32; 3],
    b: [f32; 3],
    half_thick: f32,
) {
    let dir = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
    if len < 1e-6 {
        return;
    }
    let d = [dir[0] / len, dir[1] / len, dir[2] / len];
    let up = if d[2].abs() < 0.9 {
        [0.0, 0.0, 1.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let s1_raw = [
        d[1] * up[2] - d[2] * up[1],
        d[2] * up[0] - d[0] * up[2],
        d[0] * up[1] - d[1] * up[0],
    ];
    let s1_l = (s1_raw[0] * s1_raw[0] + s1_raw[1] * s1_raw[1] + s1_raw[2] * s1_raw[2])
        .sqrt()
        .max(1e-6);
    let s1 = [
        s1_raw[0] / s1_l * half_thick,
        s1_raw[1] / s1_l * half_thick,
        s1_raw[2] / s1_l * half_thick,
    ];
    let s2 = [
        (d[1] * s1[2] - d[2] * s1[1]),
        (d[2] * s1[0] - d[0] * s1[2]),
        (d[0] * s1[1] - d[1] * s1[0]),
    ];
    let offsets = [
        [-s1[0] - s2[0], -s1[1] - s2[1], -s1[2] - s2[2]],
        [s1[0] - s2[0], s1[1] - s2[1], s1[2] - s2[2]],
        [s1[0] + s2[0], s1[1] + s2[1], s1[2] + s2[2]],
        [-s1[0] + s2[0], -s1[1] + s2[1], -s1[2] + s2[2]],
    ];
    let base = verts.len() as u32;
    for off in offsets {
        let n_l = (off[0] * off[0] + off[1] * off[1] + off[2] * off[2])
            .sqrt()
            .max(1e-6);
        let n = [off[0] / n_l, off[1] / n_l, off[2] / n_l];
        verts.push(RteTileVertex::new(
            [a[0] + off[0], a[1] + off[1], a[2] + off[2]],
            n,
            [0.0, 0.0],
        ));
    }
    for off in offsets {
        let n_l = (off[0] * off[0] + off[1] * off[1] + off[2] * off[2])
            .sqrt()
            .max(1e-6);
        let n = [off[0] / n_l, off[1] / n_l, off[2] / n_l];
        verts.push(RteTileVertex::new(
            [b[0] + off[0], b[1] + off[1], b[2] + off[2]],
            n,
            [1.0, 1.0],
        ));
    }
    for side in 0..4u32 {
        let next = (side + 1) % 4;
        inds.extend_from_slice(&[
            base + side,
            base + next,
            base + 4 + next,
            base + side,
            base + 4 + next,
            base + 4 + side,
        ]);
    }
}

pub(super) fn build_bounding_box_beams_mesh(
    id: u64,
    revision: u64,
    half_extents_m: [f64; 3],
    thickness: f32,
) -> CompiledMeshEntry {
    let hx = half_extents_m[0].abs().max(0.01) as f32;
    let hy = half_extents_m[1].abs().max(0.01) as f32;
    let hz = half_extents_m[2].abs().max(0.01) as f32;
    let ht = (thickness * 0.5).max(0.005);
    let c = [
        [-hx, -hy, -hz],
        [hx, -hy, -hz],
        [hx, hy, -hz],
        [-hx, hy, -hz],
        [-hx, -hy, hz],
        [hx, -hy, hz],
        [hx, hy, hz],
        [-hx, hy, hz],
    ];
    let edges = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ];
    let mut verts = Vec::with_capacity(96);
    let mut inds = Vec::with_capacity(288);
    for (i0, i1) in edges {
        append_beam_box(&mut verts, &mut inds, c[i0], c[i1], ht);
    }
    finalize_mesh_entry(id, revision, verts, inds, 0.0)
}

fn map_axis_vec(axis: u8, v: [f32; 3]) -> [f32; 3] {
    match axis {
        0 => [v[2], v[0], v[1]], // +Z -> +X
        1 => [v[1], v[2], v[0]], // +Z -> +Y
        _ => v,                  // +Z -> +Z
    }
}

pub(super) fn build_gizmo_translate_axis(id: u64, revision: u64, axis: u8) -> CompiledMeshEntry {
    let seg = 12u32;
    let shaft_r = 0.035f32;
    let shaft_h = 0.78f32;
    let head_r = 0.10f32;
    let head_h = 1.0f32;
    let mut verts = Vec::new();
    let mut inds = Vec::new();

    // Shaft cylinder along +Z (0 .. shaft_h), then remapped onto `axis`.
    let base_s = verts.len() as u32;
    for i in 0..=seg {
        let u = i as f32 / seg as f32;
        let (st, ct) = (u * std::f32::consts::TAU).sin_cos();
        let n = map_axis_vec(axis, [ct, st, 0.0]);
        verts.push(RteTileVertex::new(
            map_axis_vec(axis, [ct * shaft_r, st * shaft_r, 0.0]),
            n,
            [u, 0.0],
        ));
        verts.push(RteTileVertex::new(
            map_axis_vec(axis, [ct * shaft_r, st * shaft_r, shaft_h]),
            n,
            [u, 1.0],
        ));
    }
    for i in 0..seg {
        let b0 = base_s + i * 2;
        inds.extend_from_slice(&[b0, b0 + 2, b0 + 3, b0, b0 + 3, b0 + 1]);
    }

    // Arrowhead cone (shaft_h .. head_h)
    let base_c = verts.len() as u32;
    for i in 0..=seg {
        let u = i as f32 / seg as f32;
        let (st, ct) = (u * std::f32::consts::TAU).sin_cos();
        let n = map_axis_vec(axis, [ct * 0.92, st * 0.92, 0.39]);
        verts.push(RteTileVertex::new(
            map_axis_vec(axis, [ct * head_r, st * head_r, shaft_h]),
            n,
            [u, 0.0],
        ));
        verts.push(RteTileVertex::new(
            map_axis_vec(axis, [0.0, 0.0, head_h]),
            n,
            [u, 1.0],
        ));
    }
    for i in 0..seg {
        let b0 = base_c + i * 2;
        inds.extend_from_slice(&[b0, b0 + 2, b0 + 3, b0, b0 + 3, b0 + 1]);
    }
    finalize_mesh_entry(id, revision, verts, inds, 0.0)
}

pub(super) fn build_gizmo_rotate_axis(id: u64, revision: u64, axis: u8) -> CompiledMeshEntry {
    let major_seg = 32u32;
    let minor_seg = 8u32;
    let major_r = 0.85f32;
    let minor_r = 0.032f32;
    let mut verts = Vec::with_capacity(((major_seg + 1) * (minor_seg + 1)) as usize);
    let mut inds = Vec::with_capacity((major_seg * minor_seg * 6) as usize);
    for i in 0..=major_seg {
        let u = i as f32 / major_seg as f32;
        let (su, cu) = (u * std::f32::consts::TAU).sin_cos();
        for j in 0..=minor_seg {
            let v = j as f32 / minor_seg as f32;
            let (sv, cv) = (v * std::f32::consts::TAU).sin_cos();
            let r = major_r + minor_r * cv;
            let p_z = [r * cu, r * su, minor_r * sv];
            let n_z = [cv * cu, cv * su, sv];
            verts.push(RteTileVertex::new(
                map_axis_vec(axis, p_z),
                map_axis_vec(axis, n_z),
                [u, v],
            ));
        }
    }
    let stride = minor_seg + 1;
    for i in 0..major_seg {
        for j in 0..minor_seg {
            let i00 = i * stride + j;
            let i10 = i00 + 1;
            let i01 = (i + 1) * stride + j;
            let i11 = i01 + 1;
            inds.extend_from_slice(&[i00, i01, i11, i00, i11, i10]);
        }
    }
    finalize_mesh_entry(id, revision, verts, inds, 0.0)
}

pub(super) fn build_gizmo_scale_axis(id: u64, revision: u64, axis: u8) -> CompiledMeshEntry {
    let mut verts = Vec::new();
    let mut inds = Vec::new();
    let a = [0.0, 0.0, 0.0];
    let b = map_axis_vec(axis, [0.0, 0.0, 0.85]);
    append_beam_box(&mut verts, &mut inds, a, b, 0.032);
    // End cube handle
    let c0 = map_axis_vec(axis, [0.0, 0.0, 0.82]);
    let c1 = map_axis_vec(axis, [0.0, 0.0, 1.0]);
    append_beam_box(&mut verts, &mut inds, c0, c1, 0.09);
    finalize_mesh_entry(id, revision, verts, inds, 0.0)
}
