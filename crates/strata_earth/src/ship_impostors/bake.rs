use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use crate::gltf::{parse_glb_submeshes, WeatherMesh};

use super::{
    ShipImpostorAtlas, ShipImpostorModelMeta, ShipImpostorModelSpec, IMPOSTOR_ATLAS_W,
    IMPOSTOR_AZIMUTH_SLICES, IMPOSTOR_CELL_H, IMPOSTOR_CELL_W,
};

static NEXT_IMPOSTOR_ATLAS_REV: AtomicU64 = AtomicU64::new(1);

#[inline]
fn sample_albedo(mesh: &WeatherMesh, uv: [f32; 2], vcol: [f32; 4]) -> [f32; 4] {
    let mut c = [
        mesh.base_color_factor[0] * vcol[0],
        mesh.base_color_factor[1] * vcol[1],
        mesh.base_color_factor[2] * vcol[2],
        mesh.base_color_factor[3] * vcol[3],
    ];
    if let Some(ref tex) = mesh.albedo_texture {
        if tex.width > 0
            && tex.height > 0
            && tex.rgba8.len() >= (tex.width * tex.height * 4) as usize
        {
            let u = uv[0].rem_euclid(1.0);
            let v = uv[1].rem_euclid(1.0);
            let px = ((u * (tex.width as f32 - 1.0)).round() as usize).min(tex.width as usize - 1);
            let py =
                ((v * (tex.height as f32 - 1.0)).round() as usize).min(tex.height as usize - 1);
            let o = (py * tex.width as usize + px) * 4;
            c[0] *= tex.rgba8[o] as f32 / 255.0;
            c[1] *= tex.rgba8[o + 1] as f32 / 255.0;
            c[2] *= tex.rgba8[o + 2] as f32 / 255.0;
            c[3] *= tex.rgba8[o + 3] as f32 / 255.0;
        }
    }
    c
}

#[inline]
fn edge_fn(a: [f32; 2], b: [f32; 2], p: [f32; 2]) -> f32 {
    (p[0] - a[0]) * (b[1] - a[1]) - (p[1] - a[1]) * (b[0] - a[0])
}

struct NormalizedModelFrame {
    cx: f32,
    cy: f32,
    z_water_raw: f32,
    scale: f32,
    bow_sin: f32,
    bow_cos: f32,
    full_width_m: f32,
    above_water_height_m: f32,
}

impl NormalizedModelFrame {
    fn from_meshes(parsed: &[WeatherMesh], spec: &ShipImpostorModelSpec) -> Self {
        let mut min_p = [f32::INFINITY; 3];
        let mut max_p = [f32::NEG_INFINITY; 3];
        for m in parsed {
            for &p in &m.positions {
                for a in 0..3 {
                    min_p[a] = min_p[a].min(p[a]);
                    max_p[a] = max_p[a].max(p[a]);
                }
            }
        }
        let has_geo = min_p[0].is_finite() && max_p[0].is_finite();
        let span_x = if has_geo {
            (max_p[0] - min_p[0]).max(0.0)
        } else {
            1.0
        };
        let span_y = if has_geo {
            (max_p[1] - min_p[1]).max(0.0)
        } else {
            1.0
        };
        let major = span_x.max(span_y).max(1e-4);
        let scale = (spec.target_length_m.max(1.0) as f32) / major;
        let cx = if has_geo {
            0.5 * (min_p[0] + max_p[0])
        } else {
            0.0
        };
        let cy = if has_geo {
            0.5 * (min_p[1] + max_p[1])
        } else {
            0.0
        };
        let z_water_raw = if has_geo {
            min_p[2] + spec.waterline_y_norm
        } else {
            0.0
        };
        let (bow_sin, bow_cos) = (spec.bow_heading_offset_deg as f32).to_radians().sin_cos();

        let mut frame = Self {
            cx,
            cy,
            z_water_raw,
            scale,
            bow_sin,
            bow_cos,
            full_width_m: 0.0,
            above_water_height_m: 0.0,
        };

        // Measure maximum above-water horizontal radius and vertical height across all angles.
        let mut max_r_horiz = (spec.target_length_m as f32) * 0.52;
        let mut max_z_above = (spec.target_length_m as f32) * 0.22;
        for m in parsed {
            for &p in &m.positions {
                let tp = frame.xform_pos(p);
                if tp[2] >= -0.2 {
                    max_r_horiz = max_r_horiz.max(tp[0].hypot(tp[1]) * 1.06);
                    max_z_above = max_z_above.max(tp[2] * 1.08);
                }
            }
        }
        // Keep aspect well-proportioned inside 64x32 (2:1 cell) so tall masts (sailboats) fit cleanly.
        frame.full_width_m = (max_r_horiz * 2.0).max(max_z_above * 1.15).max(4.0);
        frame.above_water_height_m = max_z_above.max(frame.full_width_m * 0.25).max(2.0);
        frame
    }

    #[inline]
    fn xform_pos(&self, p: [f32; 3]) -> [f32; 3] {
        let lx = (p[0] - self.cx) * self.scale;
        let ly = (p[1] - self.cy) * self.scale;
        let lz = (p[2] - self.z_water_raw) * self.scale;
        // Apply bow heading offset clockwise around +Z so bow aligns with +Y.
        [
            lx * self.bow_cos + ly * self.bow_sin,
            -lx * self.bow_sin + ly * self.bow_cos,
            lz,
        ]
    }

    #[inline]
    fn xform_norm(&self, n: [f32; 3]) -> [f32; 3] {
        let nx = n[0] * self.bow_cos + n[1] * self.bow_sin;
        let ny = -n[0] * self.bow_sin + n[1] * self.bow_cos;
        let nz = n[2];
        let l = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-5);
        [nx / l, ny / l, nz / l]
    }
}

#[allow(clippy::too_many_arguments)]
fn rasterize_azimuth_slice(
    parsed: &[WeatherMesh],
    frame: &NormalizedModelFrame,
    slice: u32,
    sin_e: f32,
    cos_e: f32,
    light_v: [f32; 3],
    ss_w: usize,
    ss_h: usize,
    ss_color: &mut [[f32; 4]],
    ss_depth: &mut [f32],
) {
    ss_color.fill([0.0; 4]);
    ss_depth.fill(f32::NEG_INFINITY);

    // View direction FROM object TOWARD camera at azimuth `slice * 45°` (0° = looking at bow +Y).
    let az = ((slice as f32) * 45.0).to_radians();
    let (sa, ca) = az.sin_cos();
    let cam_dir = [sa * cos_e, ca * cos_e, sin_e];
    // Right vector in horizontal plane perpendicular to camera view direction.
    let cam_right = [ca, -sa, 0.0];
    // Up vector perpendicular to cam_dir & cam_right.
    let cam_up = [-sa * sin_e, -ca * sin_e, cos_e];
    let half_w = frame.full_width_m * 0.5;

    let project = |p: [f32; 3]| -> [f32; 3] {
        let vx = p[0] * cam_right[0] + p[1] * cam_right[1] + p[2] * cam_right[2];
        let vy = p[0] * cam_up[0] + p[1] * cam_up[1] + p[2] * cam_up[2];
        let vz = p[0] * cam_dir[0] + p[1] * cam_dir[1] + p[2] * cam_dir[2];
        let sx = ((vx / half_w) * 0.5 + 0.5) * (ss_w as f32);
        // Bottom row (`sy = ss_h - 1`) corresponds to `vy = 0` (exact waterline!).
        let sy = (1.0 - (vy / frame.above_water_height_m)) * (ss_h as f32);
        [sx, sy, vz]
    };

    for m in parsed {
        let tri_count = m.indices.len() / 3;
        for t in 0..tri_count {
            let i0 = m.indices[t * 3] as usize;
            let i1 = m.indices[t * 3 + 1] as usize;
            let i2 = m.indices[t * 3 + 2] as usize;
            if i0 >= m.positions.len() || i1 >= m.positions.len() || i2 >= m.positions.len() {
                continue;
            }
            let p0 = frame.xform_pos(m.positions[i0]);
            let p1 = frame.xform_pos(m.positions[i1]);
            let p2 = frame.xform_pos(m.positions[i2]);
            // Skip fully submerged underwater hull/keel triangles.
            if p0[2] < -0.05 && p1[2] < -0.05 && p2[2] < -0.05 {
                continue;
            }
            let n0 = frame.xform_norm(m.normals.get(i0).copied().unwrap_or([0.0, 0.0, 1.0]));
            let n1 = frame.xform_norm(m.normals.get(i1).copied().unwrap_or([0.0, 0.0, 1.0]));
            let n2 = frame.xform_norm(m.normals.get(i2).copied().unwrap_or([0.0, 0.0, 1.0]));
            let uv0 = m.uvs.get(i0).copied().unwrap_or([0.0, 0.0]);
            let uv1 = m.uvs.get(i1).copied().unwrap_or([0.0, 0.0]);
            let uv2 = m.uvs.get(i2).copied().unwrap_or([0.0, 0.0]);
            let vc0 = m
                .vertex_colors
                .as_ref()
                .and_then(|v| v.get(i0).copied())
                .unwrap_or([1.0; 4]);
            let vc1 = m
                .vertex_colors
                .as_ref()
                .and_then(|v| v.get(i1).copied())
                .unwrap_or([1.0; 4]);
            let vc2 = m
                .vertex_colors
                .as_ref()
                .and_then(|v| v.get(i2).copied())
                .unwrap_or([1.0; 4]);

            let s0 = project(p0);
            let s1 = project(p1);
            let s2 = project(p2);
            let area = edge_fn([s0[0], s0[1]], [s1[0], s1[1]], [s2[0], s2[1]]);
            if area.abs() < 1e-4 {
                continue;
            }
            let inv_area = 1.0 / area;

            let min_x = s0[0].min(s1[0]).min(s2[0]).floor().max(0.0) as usize;
            let max_x = s0[0].max(s1[0]).max(s2[0]).ceil().min((ss_w - 1) as f32) as usize;
            let min_y = s0[1].min(s1[1]).min(s2[1]).floor().max(0.0) as usize;
            let max_y = s0[1].max(s1[1]).max(s2[1]).ceil().min((ss_h - 1) as f32) as usize;

            for py in min_y..=max_y {
                for px in min_x..=max_x {
                    let pt = [px as f32 + 0.5, py as f32 + 0.5];
                    let w0 = edge_fn([s1[0], s1[1]], [s2[0], s2[1]], pt) * inv_area;
                    let w1 = edge_fn([s2[0], s2[1]], [s0[0], s0[1]], pt) * inv_area;
                    let w2 = 1.0 - w0 - w1;
                    if w0 < -1e-4 || w1 < -1e-4 || w2 < -1e-4 {
                        continue;
                    }
                    // Exact per-pixel waterline clipping (`z >= -0.02 m`).
                    let z_m = w0 * p0[2] + w1 * p1[2] + w2 * p2[2];
                    if z_m < -0.02 {
                        continue;
                    }
                    let depth = w0 * s0[2] + w1 * s1[2] + w2 * s2[2];
                    let pidx = py * ss_w + px;
                    if depth <= ss_depth[pidx] {
                        continue;
                    }
                    let uv = [
                        w0 * uv0[0] + w1 * uv1[0] + w2 * uv2[0],
                        w0 * uv0[1] + w1 * uv1[1] + w2 * uv2[1],
                    ];
                    let vc = [
                        w0 * vc0[0] + w1 * vc1[0] + w2 * vc2[0],
                        w0 * vc0[1] + w1 * vc1[1] + w2 * vc2[1],
                        w0 * vc0[2] + w1 * vc1[2] + w2 * vc2[2],
                        w0 * vc0[3] + w1 * vc1[3] + w2 * vc2[3],
                    ];
                    let albedo = sample_albedo(m, uv, vc);
                    if albedo[3] < 0.25 {
                        continue;
                    }
                    let nw = [
                        w0 * n0[0] + w1 * n1[0] + w2 * n2[0],
                        w0 * n0[1] + w1 * n1[1] + w2 * n2[1],
                        w0 * n0[2] + w1 * n1[2] + w2 * n2[2],
                    ];
                    // Transform normal into view space for baked form shading.
                    let nv = [
                        nw[0] * cam_right[0] + nw[1] * cam_right[1] + nw[2] * cam_right[2],
                        nw[0] * cam_up[0] + nw[1] * cam_up[1] + nw[2] * cam_up[2],
                        nw[0] * cam_dir[0] + nw[1] * cam_dir[1] + nw[2] * cam_dir[2],
                    ];
                    let nl = (nv[0] * nv[0] + nv[1] * nv[1] + nv[2] * nv[2])
                        .sqrt()
                        .max(1e-5);
                    let ndotl = ((nv[0] * light_v[0] + nv[1] * light_v[1] + nv[2] * light_v[2])
                        / nl)
                        .max(0.0);
                    let shade = 0.56 + 0.44 * ndotl;

                    ss_depth[pidx] = depth;
                    ss_color[pidx] = [
                        (albedo[0] * shade + m.emissive_factor[0]).clamp(0.0, 1.0),
                        (albedo[1] * shade + m.emissive_factor[1]).clamp(0.0, 1.0),
                        (albedo[2] * shade + m.emissive_factor[2]).clamp(0.0, 1.0),
                        1.0,
                    ];
                }
            }
        }
    }
}

fn downsample_cell_into_atlas(
    ss_color: &[[f32; 4]],
    ss_w: usize,
    row_idx: usize,
    slice: u32,
    atlas_rgba: &mut [u8],
) {
    // Box-filter 2x2 supersamples into final 64x32 atlas cell (premultiplied-aware color).
    let dst_x0 = (slice * IMPOSTOR_CELL_W) as usize;
    let dst_y0 = row_idx * (IMPOSTOR_CELL_H as usize);
    for cy in 0..IMPOSTOR_CELL_H as usize {
        for cx in 0..IMPOSTOR_CELL_W as usize {
            let mut rgb = [0.0f32; 3];
            let mut a_sum = 0.0f32;
            for dy in 0..2 {
                for dx in 0..2 {
                    let s = ss_color[(cy * 2 + dy) * ss_w + (cx * 2 + dx)];
                    if s[3] > 0.0 {
                        rgb[0] += s[0] * s[3];
                        rgb[1] += s[1] * s[3];
                        rgb[2] += s[2] * s[3];
                        a_sum += s[3];
                    }
                }
            }
            let out_o = ((dst_y0 + cy) * (IMPOSTOR_ATLAS_W as usize) + (dst_x0 + cx)) * 4;
            if a_sum > 0.0 {
                let inv_a = 1.0 / a_sum;
                atlas_rgba[out_o] = ((rgb[0] * inv_a).clamp(0.0, 1.0) * 255.0).round() as u8;
                atlas_rgba[out_o + 1] = ((rgb[1] * inv_a).clamp(0.0, 1.0) * 255.0).round() as u8;
                atlas_rgba[out_o + 2] = ((rgb[2] * inv_a).clamp(0.0, 1.0) * 255.0).round() as u8;
                atlas_rgba[out_o + 3] = ((a_sum * 0.25).clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }
    }
}

/// Bakes an 8-angle (`0°..315°` @ 45°, `12°` elevation) `512 × (32 * N)` RGBA8 impostor atlas
/// from any list of caller-supplied `.glb` ship models.
///
/// Submerged underwater hull geometry below `waterline_y_norm` is cleanly clipped so every cell's
/// bottom row sits flush on `sea_level = 0.0 m`.
pub fn bake_ship_impostor_atlas(specs: &[ShipImpostorModelSpec]) -> ShipImpostorAtlas {
    let model_count = specs.len() as u32;
    let atlas_h = (model_count.max(1)) * IMPOSTOR_CELL_H;
    let mut atlas_rgba = vec![0u8; (IMPOSTOR_ATLAS_W * atlas_h * 4) as usize];
    let mut metas = Vec::with_capacity(specs.len());

    // 2x2 supersampled cell scratch buffer (128x64 -> downsampled cleanly to 64x32).
    let ss_w = (IMPOSTOR_CELL_W * 2) as usize;
    let ss_h = (IMPOSTOR_CELL_H * 2) as usize;
    let mut ss_color = vec![[0.0f32; 4]; ss_w * ss_h];
    let mut ss_depth = vec![f32::NEG_INFINITY; ss_w * ss_h];

    let elev_rad = 12.0f32.to_radians();
    let (sin_e, cos_e) = elev_rad.sin_cos();

    // Neutral top-front-right light in camera view space so baked pixels preserve 3D form.
    let light_v = {
        let l = [0.35f32, 0.72, 0.60];
        let len = (l[0] * l[0] + l[1] * l[1] + l[2] * l[2]).sqrt();
        [l[0] / len, l[1] / len, l[2] / len]
    };

    for (row_idx, spec) in specs.iter().enumerate() {
        let parsed = parse_glb_submeshes(&spec.glb_bytes).unwrap_or_default();
        let frame = NormalizedModelFrame::from_meshes(&parsed, spec);

        for slice in 0..IMPOSTOR_AZIMUTH_SLICES {
            rasterize_azimuth_slice(
                &parsed,
                &frame,
                slice,
                sin_e,
                cos_e,
                light_v,
                ss_w,
                ss_h,
                &mut ss_color,
                &mut ss_depth,
            );
            downsample_cell_into_atlas(&ss_color, ss_w, row_idx, slice, &mut atlas_rgba);
        }

        metas.push(ShipImpostorModelMeta {
            row_index: row_idx as u32,
            full_width_m: frame.full_width_m,
            above_water_height_m: frame.above_water_height_m,
            length_m: spec.target_length_m as f32,
        });
    }

    ShipImpostorAtlas {
        revision: NEXT_IMPOSTOR_ATLAS_REV.fetch_add(1, Ordering::Relaxed),
        width: IMPOSTOR_ATLAS_W,
        height: atlas_h,
        model_count,
        rgba8: Arc::new(atlas_rgba),
        models: Arc::new(metas),
    }
}
