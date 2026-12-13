//! Runtime 8-angle orthographic 2D ship impostor baker and 1-draw-call instanced far-ship
//! billboard + Kelvin stern-wake renderer.
//!
//! At model registration, [`bake_ship_impostor_atlas`] renders **8 orthographic azimuth views**
//! (`0°, 45°, …, 315°` at `12°` elevation) at `64×32 px` (2×2 supersampled) from any caller-supplied
//! glTF 2.0 `.glb` asset, clipping submerged hull geometry below `waterline_y_norm` and packing
//! all models into a single `512 × (32 * N)` RGBA8 GPU atlas (~320 KB VRAM for 5 ship classes).
//!
//! [`GpuShipImpostorPass`] renders up to **250 far vessels (`4.5–26 km`)** in **1 instanced draw
//! call** inside `render_transparent` (`2` upright impostor tris + `2` water-plane Kelvin stern
//! wake tris per vessel), selecting the exact azimuth slice dynamically from the camera-to-ship
//! view angle relative to each vessel's heading, lit with daylight sun/sky + aerial perspective.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use strata_render::gpu_ext::GpuExtensionFrameCtx;
use strata_render::wgpu;

use crate::geodesy::{ecef_to_geodetic, LocalFrame};
use crate::gltf::{parse_glb_submeshes, WeatherMesh};
use crate::gpu_extension::DeviceResourceCache;

/// Number of azimuth views baked around each ship (`0°, 45°, ..., 315°`).
pub const IMPOSTOR_AZIMUTH_SLICES: u32 = 8;
/// Width of one baked azimuth cell in pixels.
pub const IMPOSTOR_CELL_W: u32 = 64;
/// Height of one baked azimuth cell in pixels.
pub const IMPOSTOR_CELL_H: u32 = 32;
/// Packed atlas width (`8 × 64 = 512 px`).
pub const IMPOSTOR_ATLAS_W: u32 = IMPOSTOR_AZIMUTH_SLICES * IMPOSTOR_CELL_W;
/// Maximum far-tier impostor vessels drawn in the single instanced draw call.
pub const MAX_SHIP_IMPOSTORS: usize = 250;

static NEXT_IMPOSTOR_ATLAS_REV: AtomicU64 = AtomicU64::new(1);

/// Input specification for baking one ship class into a [`ShipImpostorAtlas`].
#[derive(Clone)]
pub struct ShipImpostorModelSpec {
    pub glb_bytes: Arc<[u8]>,
    pub target_length_m: f64,
    pub waterline_y_norm: f32,
    pub bow_heading_offset_deg: f64,
}

/// Physical dimensions of one baked model row (in metres) so far impostors match exact 1:1 scale.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShipImpostorModelMeta {
    pub row_index: u32,
    /// Horizontal projection half-extent across the `64 px` cell width (metres).
    pub full_width_m: f32,
    /// Vertical above-water projection height across the `32 px` cell height (metres).
    pub above_water_height_m: f32,
    /// Physical vessel LOA in metres (used for stern Kelvin wake sizing).
    pub length_m: f32,
}

/// Packed `512 × (32 * N)` RGBA8 8-angle impostor atlas for `N` ship classes.
#[derive(Clone)]
pub struct ShipImpostorAtlas {
    pub revision: u64,
    pub width: u32,
    pub height: u32,
    pub model_count: u32,
    pub rgba8: Arc<Vec<u8>>,
    pub models: Arc<Vec<ShipImpostorModelMeta>>,
}

/// Single far-tier ship instance drawn in 1 instanced draw call (`4.5–26 km`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShipImpostorInstance {
    /// Sea-level (`0.0 m`) ECEF position of the ship's waterline anchor.
    pub ecef_pos: [f64; 3],
    /// Compass heading in degrees clockwise from true North (`0° = North, 90° = East`).
    pub heading_deg: f32,
    /// Row index into [`ShipImpostorAtlas`].
    pub model_row: u32,
    /// Physical impostor billboard width in metres.
    pub width_m: f32,
    /// Physical impostor billboard above-water height in metres.
    pub height_m: f32,
    /// Physical hull length in metres (scales stern wake length).
    pub length_m: f32,
    /// Smooth fade alpha (`0..1`, handles 4.2–4.7 km 3D<->2D crossfade & 2.5 s horizon/land fade).
    pub alpha: f32,
    /// Cruise speed in m/s (modulates stern wake intensity).
    pub speed_mps: f32,
}

/// Per-frame GPU upload snapshot for [`GpuShipImpostorPass`].
#[derive(Clone, Default)]
pub struct ShipImpostorFrameInput {
    pub atlas: Option<Arc<ShipImpostorAtlas>>,
    pub instances: Arc<Vec<ShipImpostorInstance>>,
    pub map_2d_morph: f32,
}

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

    for (row_idx, spec) in specs.iter().enumerate() {
        let parsed = parse_glb_submeshes(&spec.glb_bytes).unwrap_or_default();

        // Measure model bounds & align bow with +Y, waterline with z = 0.0, 1 unit = 1 metre.
        let mut min_p = [f32::INFINITY; 3];
        let mut max_p = [f32::NEG_INFINITY; 3];
        for m in &parsed {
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

        let xform_pos = |p: [f32; 3]| -> [f32; 3] {
            let lx = (p[0] - cx) * scale;
            let ly = (p[1] - cy) * scale;
            let lz = (p[2] - z_water_raw) * scale;
            // Apply bow heading offset clockwise around +Z so bow aligns with +Y.
            [
                lx * bow_cos + ly * bow_sin,
                -lx * bow_sin + ly * bow_cos,
                lz,
            ]
        };
        let xform_norm = |n: [f32; 3]| -> [f32; 3] {
            let nx = n[0] * bow_cos + n[1] * bow_sin;
            let ny = -n[0] * bow_sin + n[1] * bow_cos;
            let nz = n[2];
            let l = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-5);
            [nx / l, ny / l, nz / l]
        };

        // Measure maximum above-water horizontal radius and vertical height across all angles.
        let mut max_r_horiz = (spec.target_length_m as f32) * 0.52;
        let mut max_z_above = (spec.target_length_m as f32) * 0.22;
        for m in &parsed {
            for &p in &m.positions {
                let tp = xform_pos(p);
                if tp[2] >= -0.2 {
                    max_r_horiz = max_r_horiz.max(tp[0].hypot(tp[1]) * 1.06);
                    max_z_above = max_z_above.max(tp[2] * 1.08);
                }
            }
        }
        // Keep aspect well-proportioned inside 64x32 (2:1 cell) so tall masts (sailboats) fit cleanly.
        let full_width_m = (max_r_horiz * 2.0).max(max_z_above * 1.15).max(4.0);
        let above_water_height_m = max_z_above.max(full_width_m * 0.25).max(2.0);
        let half_w = full_width_m * 0.5;

        // Neutral top-front-right light in camera view space so baked pixels preserve 3D form.
        let light_v = {
            let l = [0.35f32, 0.72, 0.60];
            let len = (l[0] * l[0] + l[1] * l[1] + l[2] * l[2]).sqrt();
            [l[0] / len, l[1] / len, l[2] / len]
        };

        for slice in 0..IMPOSTOR_AZIMUTH_SLICES {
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

            let project = |p: [f32; 3]| -> [f32; 3] {
                let vx = p[0] * cam_right[0] + p[1] * cam_right[1] + p[2] * cam_right[2];
                let vy = p[0] * cam_up[0] + p[1] * cam_up[1] + p[2] * cam_up[2];
                let vz = p[0] * cam_dir[0] + p[1] * cam_dir[1] + p[2] * cam_dir[2];
                let sx = ((vx / half_w) * 0.5 + 0.5) * (ss_w as f32);
                // Bottom row (`sy = ss_h - 1`) corresponds to `vy = 0` (exact waterline!).
                let sy = (1.0 - (vy / above_water_height_m)) * (ss_h as f32);
                [sx, sy, vz]
            };

            for m in &parsed {
                let tri_count = m.indices.len() / 3;
                for t in 0..tri_count {
                    let i0 = m.indices[t * 3] as usize;
                    let i1 = m.indices[t * 3 + 1] as usize;
                    let i2 = m.indices[t * 3 + 2] as usize;
                    if i0 >= m.positions.len() || i1 >= m.positions.len() || i2 >= m.positions.len()
                    {
                        continue;
                    }
                    let p0 = xform_pos(m.positions[i0]);
                    let p1 = xform_pos(m.positions[i1]);
                    let p2 = xform_pos(m.positions[i2]);
                    // Skip fully submerged underwater hull/keel triangles.
                    if p0[2] < -0.05 && p1[2] < -0.05 && p2[2] < -0.05 {
                        continue;
                    }
                    let n0 = xform_norm(m.normals.get(i0).copied().unwrap_or([0.0, 0.0, 1.0]));
                    let n1 = xform_norm(m.normals.get(i1).copied().unwrap_or([0.0, 0.0, 1.0]));
                    let n2 = xform_norm(m.normals.get(i2).copied().unwrap_or([0.0, 0.0, 1.0]));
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
                            let ndotl =
                                ((nv[0] * light_v[0] + nv[1] * light_v[1] + nv[2] * light_v[2])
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
                        atlas_rgba[out_o] =
                            ((rgb[0] * inv_a).clamp(0.0, 1.0) * 255.0).round() as u8;
                        atlas_rgba[out_o + 1] =
                            ((rgb[1] * inv_a).clamp(0.0, 1.0) * 255.0).round() as u8;
                        atlas_rgba[out_o + 2] =
                            ((rgb[2] * inv_a).clamp(0.0, 1.0) * 255.0).round() as u8;
                        atlas_rgba[out_o + 3] =
                            ((a_sum * 0.25).clamp(0.0, 1.0) * 255.0).round() as u8;
                    }
                }
            }
        }

        metas.push(ShipImpostorModelMeta {
            row_index: row_idx as u32,
            full_width_m,
            above_water_height_m,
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

fn push_f32(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_vec4(out: &mut Vec<u8>, v: [f32; 4]) {
    for x in v {
        push_f32(out, x);
    }
}

fn push_mat4(out: &mut Vec<u8>, m: [[f32; 4]; 4]) {
    for col in m {
        push_vec4(out, col);
    }
}

/// 1-draw-call WGSL shader rendering up to 250 far-tier 8-angle ship impostors + Kelvin stern wakes.
pub const SHIP_IMPOSTOR_WGSL: &str = r#"
const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;

struct ImpostorUniforms {
    view_proj_rte: mat4x4<f32>,
    // xyz = sun_dir, w = sun_elev
    sun_dir_elev: vec4<f32>,
    // rgb = sun_color, w = model_count_f32
    sun_color_models: vec4<f32>,
    // rgb = ambient_color, w = weather_haze
    ambient_haze: vec4<f32>,
    // rgb = sky_horizon_color, w = map_2d_morph
    sky_horizon_2d: vec4<f32>,
};

struct GpuShipImpostor {
    // xyz = pos_rel_eye (RTE metres), w = alpha
    pos_alpha: vec4<f32>,
    // xyz = bow_fwd_ecef (unit tangent vector), w = width_m
    fwd_width: vec4<f32>,
    // xyz = starboard_right_ecef (unit tangent vector), w = height_m
    right_height: vec4<f32>,
    // xyz = surface_up_ecef (unit), w = length_m
    up_length: vec4<f32>,
    // x = model_row_f32, y = speed_mps, z = 0, w = 0
    imeta: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: ImpostorUniforms;
@group(0) @binding(1) var<storage, read> ships: array<GpuShipImpostor>;
@group(0) @binding(2) var atlas_tex: texture_2d<f32>;
@group(0) @binding(3) var atlas_sampler: sampler;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) world_rel: vec3<f32>,
    // x = is_wake (0 or 1), y = alpha, z = wake_strength, w = 0
    @location(2) flags: vec4<f32>,
};

@vertex
fn vs_main(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> VsOut {
    let s = ships[iid];
    let pos_rel = s.pos_alpha.xyz;
    let alpha = s.pos_alpha.w;
    let fwd = s.fwd_width.xyz;
    let width_m = s.fwd_width.w;
    let stbd = s.right_height.xyz;
    let height_m = s.right_height.w;
    let up = s.up_length.xyz;
    let length_m = s.up_length.w;

    let is_wake = vid >= 6u;
    let qv = vid % 6u;
    var corner = vec2<f32>(0.0, 0.0);
    if qv == 1u || qv == 3u {
        corner = vec2<f32>(1.0, 0.0);
    } else if qv == 2u || qv == 4u {
        corner = vec2<f32>(1.0, 1.0);
    } else if qv == 5u {
        corner = vec2<f32>(0.0, 1.0);
    }

    var world_rel = pos_rel;
    var uv = corner;
    var wake_strength = 0.0;

    if !is_wake {
        // Upright cylindrical billboard facing camera horizontally around local `up`.
        let to_cam = -pos_rel;
        let to_cam_horiz = to_cam - up * dot(to_cam, up);
        let h_len = max(length(to_cam_horiz), 1e-4);
        let view_dir = to_cam_horiz / h_len;
        let bb_right = normalize(cross(up, view_dir));

        // Select exact 8-angle azimuth slice from view_dir projected onto ship (stbd, fwd) frame.
        let vx = dot(view_dir, stbd);
        let vy = dot(view_dir, fwd);
        let az = atan2(vx, vy); // 0 = bow (+fwd), +PI/2 = starboard (+stbd)
        let norm_az = fract((az / TAU) + 1.0);
        let slice_idx = floor(norm_az * 8.0 + 0.5) % 8.0;

        let u0 = slice_idx / 8.0;
        let u1 = (slice_idx + 1.0) / 8.0;
        let n_models = max(u.sun_color_models.w, 1.0);
        let v_top = s.imeta.x / n_models;
        let v_bot = (s.imeta.x + 1.0) / n_models;

        // corner.y = 0 -> bottom (waterline z=0), corner.y = 1 -> top (`height_m`).
        world_rel = pos_rel
            + bb_right * ((corner.x - 0.5) * width_m)
            + up * (corner.y * height_m);
        uv = vec2<f32>(mix(u0, u1, corner.x), mix(v_bot, v_top, corner.y));
    } else {
        // Flat sea-level Kelvin V-wake trailing astern (`-fwd`).
        let wake_len = clamp(length_m * 1.9, 24.0, 420.0);
        let wake_w = clamp(length_m * 0.42, 6.0, 95.0);
        let along = corner.y; // 0 = stern, 1 = far wake tail
        let across = corner.x * 2.0 - 1.0; // -1 .. +1
        world_rel = pos_rel
            - fwd * (length_m * 0.35 + along * wake_len)
            + stbd * (across * wake_w * (0.28 + 0.72 * along))
            + up * 0.25;
        uv = vec2<f32>(across, along);
        wake_strength = clamp(s.imeta.y / 3.0, 0.25, 1.0);
    }

    var out: VsOut;
    out.clip_pos = u.view_proj_rte * vec4<f32>(world_rel, 1.0);
    out.uv = uv;
    out.world_rel = world_rel;
    out.flags = vec4<f32>(select(0.0, 1.0, is_wake), alpha, wake_strength, 0.0);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let cam_dist = max(length(in.world_rel), 1.0);
    let sun_vis = smoothstep(-0.04, 0.14, u.sun_dir_elev.w);
    let light_col = u.ambient_haze.rgb * 1.05 + u.sun_color_models.rgb * (0.78 * sun_vis);
    let haze_t = clamp(1.0 - exp(-cam_dist * (0.000018 + u.ambient_haze.w * 0.00005)), 0.0, 0.76);

    if in.flags.x > 0.5 {
        // Procedural Kelvin V-wake arms + central turbulent foam streak.
        let across = abs(in.uv.x);
        let along = in.uv.y;
        let arm_center = 0.22 + 0.62 * along;
        let arm = exp(-pow((across - arm_center) * 5.2, 2.0));
        let core = exp(-pow(across * 3.8, 2.0)) * (1.0 - along) * 0.75;
        let fade_tail = (1.0 - smoothstep(0.15, 1.0, along)) * smoothstep(0.0, 0.08, along);
        let wake_a = clamp((arm * 0.85 + core) * fade_tail * in.flags.z * in.flags.y * 0.42, 0.0, 0.65);
        if wake_a < 0.01 {
            discard;
        }
        let wake_col = mix(vec3<f32>(0.90, 0.95, 0.98) * light_col, u.sky_horizon_2d.rgb, haze_t);
        return vec4<f32>(wake_col, wake_a);
    }

    let texel = textureSample(atlas_tex, atlas_sampler, in.uv);
    let alpha = texel.a * in.flags.y;
    if alpha < 0.05 {
        discard;
    }
    var color = texel.rgb * light_col;
    color = mix(color, u.sky_horizon_2d.rgb, haze_t);
    return vec4<f32>(color, alpha);
}
"#;

/// 1-draw-call GPU instanced far-ship impostor + Kelvin wake pass.
///
/// All `wgpu` buffers, textures, samplers, bind groups, and pipelines are partitioned by
/// [`strata_render::GpuDeviceKey`] so multi-device rendering never mixes cross-device handles.
pub struct GpuShipImpostorPass {
    devices: DeviceResourceCache<ShipImpostorDeviceState>,
}

impl Default for GpuShipImpostorPass {
    fn default() -> Self {
        Self::new()
    }
}

impl GpuShipImpostorPass {
    pub fn new() -> Self {
        Self {
            devices: DeviceResourceCache::new(),
        }
    }

    /// Number of currently cached per-device GPU resource sets.
    #[inline]
    pub fn cached_device_count(&self) -> usize {
        self.devices.len()
    }

    /// Renders up to 250 far-tier ship impostors + Kelvin stern wakes in 1 instanced draw call.
    pub fn render_transparent(
        &mut self,
        ctx: &GpuExtensionFrameCtx<'_>,
        pass: &mut wgpu::RenderPass<'_>,
        input: &ShipImpostorFrameInput,
    ) {
        if input.instances.is_empty()
            || input.map_2d_morph >= 0.85
            || input.atlas.as_ref().is_none_or(|a| a.model_count == 0)
        {
            self.devices.prune_dead();
            return;
        }
        let dev = self
            .devices
            .get_or_insert_with(&ctx.device_key, ShipImpostorDeviceState::new);
        dev.render_transparent(ctx, pass, input);
    }
}

struct ShipImpostorDeviceState {
    bgl: Option<wgpu::BindGroupLayout>,
    pipeline: Option<wgpu::RenderPipeline>,
    color_format: Option<wgpu::TextureFormat>,
    depth_format: Option<wgpu::TextureFormat>,
    sample_count: u32,
    uniform_buf: Option<wgpu::Buffer>,
    instance_buf: Option<wgpu::Buffer>,
    sampler: Option<wgpu::Sampler>,
    atlas_rev: u64,
    atlas_model_count: u32,
    atlas_tex: Option<(wgpu::Texture, wgpu::TextureView)>,
    instance_bytes: Vec<u8>,
    uniform_bytes: Vec<u8>,
}

impl ShipImpostorDeviceState {
    fn new() -> Self {
        Self {
            bgl: None,
            pipeline: None,
            color_format: None,
            depth_format: None,
            sample_count: 1,
            uniform_buf: None,
            instance_buf: None,
            sampler: None,
            atlas_rev: 0,
            atlas_model_count: 0,
            atlas_tex: None,
            instance_bytes: Vec::with_capacity(MAX_SHIP_IMPOSTORS * 80),
            uniform_bytes: Vec::with_capacity(144),
        }
    }

    fn ensure_pipeline(
        &mut self,
        device: &wgpu::Device,
        color_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
        sample_count: u32,
    ) {
        if self.uniform_buf.is_none() {
            self.uniform_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("strata_earth_ship_impostor_ub"),
                size: 160,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.instance_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("strata_earth_ship_impostor_sb"),
                size: (MAX_SHIP_IMPOSTORS * 80) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.sampler = Some(device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("strata_earth_ship_impostor_sampler"),
                address_mode_u: wgpu::AddressMode::ClampToEdge,
                address_mode_v: wgpu::AddressMode::ClampToEdge,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::FilterMode::Nearest,
                ..Default::default()
            }));
        }

        let sc = sample_count.max(1);
        if self.pipeline.is_none()
            || self.color_format != Some(color_format)
            || self.depth_format != Some(depth_format)
            || self.sample_count != sc
        {
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("strata_earth_ship_impostor_wgsl"),
                source: wgpu::ShaderSource::Wgsl(SHIP_IMPOSTOR_WGSL.into()),
            });
            let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("strata_earth_ship_impostor_bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            });
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("strata_earth_ship_impostor_pl"),
                bind_group_layouts: &[&bgl],
                push_constant_ranges: &[],
            });
            let rp = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("strata_earth_ship_impostor_pipeline"),
                layout: Some(&pl),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: color_format,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: depth_format,
                    depth_write_enabled: false,
                    depth_compare: wgpu::CompareFunction::LessEqual,
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: sc,
                    ..Default::default()
                },
                multiview: None,
                cache: None,
            });
            self.bgl = Some(bgl);
            self.pipeline = Some(rp);
            self.color_format = Some(color_format);
            self.depth_format = Some(depth_format);
            self.sample_count = sc;
        }
    }

    fn ensure_atlas_uploaded(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        atlas: &ShipImpostorAtlas,
    ) {
        if self.atlas_rev == atlas.revision && self.atlas_tex.is_some() {
            return;
        }
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("strata_earth_ship_impostor_atlas"),
            size: wgpu::Extent3d {
                width: atlas.width.max(1),
                height: atlas.height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &atlas.rgba8,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(atlas.width * 4),
                rows_per_image: Some(atlas.height),
            },
            wgpu::Extent3d {
                width: atlas.width,
                height: atlas.height,
                depth_or_array_layers: 1,
            },
        );
        let view = tex.create_view(&Default::default());
        self.atlas_tex = Some((tex, view));
        self.atlas_rev = atlas.revision;
        self.atlas_model_count = atlas.model_count.max(1);
    }

    /// Renders up to 250 far-tier ship impostors + Kelvin stern wakes in 1 instanced draw call.
    pub fn render_transparent(
        &mut self,
        ctx: &GpuExtensionFrameCtx<'_>,
        pass: &mut wgpu::RenderPass<'_>,
        input: &ShipImpostorFrameInput,
    ) {
        if input.instances.is_empty() || input.map_2d_morph >= 0.85 {
            return;
        }
        let Some(ref atlas) = input.atlas else {
            return;
        };
        if atlas.model_count == 0 {
            return;
        }

        self.ensure_pipeline(
            ctx.device,
            ctx.color_format,
            ctx.depth_format,
            ctx.sample_count,
        );
        self.ensure_atlas_uploaded(ctx.device, ctx.queue, atlas);

        let count = input.instances.len().min(MAX_SHIP_IMPOSTORS);
        let eye = ctx.camera.eye_ecef;
        let ib = &mut self.instance_bytes;
        ib.clear();
        for inst in input.instances.iter().take(count) {
            let p_dvec = strata_render::camera64::DVec3::new(
                inst.ecef_pos[0],
                inst.ecef_pos[1],
                inst.ecef_pos[2],
            );
            let geo = ecef_to_geodetic(p_dvec);
            let lf = LocalFrame::at(geo.lat_deg, geo.lon_deg);
            let (sh, ch) = (inst.heading_deg as f64).to_radians().sin_cos();
            let fwd = lf.east.scale(sh).add(lf.north.scale(ch)).normalize();
            let stbd = lf.east.scale(ch).add(lf.north.scale(-sh)).normalize();

            push_vec4(
                ib,
                [
                    (inst.ecef_pos[0] - eye[0]) as f32,
                    (inst.ecef_pos[1] - eye[1]) as f32,
                    (inst.ecef_pos[2] - eye[2]) as f32,
                    inst.alpha.clamp(0.0, 1.0),
                ],
            );
            push_vec4(ib, [fwd.x as f32, fwd.y as f32, fwd.z as f32, inst.width_m]);
            push_vec4(
                ib,
                [stbd.x as f32, stbd.y as f32, stbd.z as f32, inst.height_m],
            );
            push_vec4(
                ib,
                [
                    lf.up.x as f32,
                    lf.up.y as f32,
                    lf.up.z as f32,
                    inst.length_m,
                ],
            );
            push_vec4(ib, [inst.model_row as f32, inst.speed_mps, 0.0, 0.0]);
        }

        let eye_geo = ecef_to_geodetic(strata_render::camera64::DVec3::new(eye[0], eye[1], eye[2]));
        let eye_lf = LocalFrame::at(eye_geo.lat_deg, eye_geo.lon_deg);
        let sun_elev = (ctx.camera.sun_dir[0] as f64 * eye_lf.up.x
            + ctx.camera.sun_dir[1] as f64 * eye_lf.up.y
            + ctx.camera.sun_dir[2] as f64 * eye_lf.up.z) as f32;
        let sky_horizon = match ctx.camera.background {
            strata_render::scene3d::Background3D::VerticalGradient { bottom, .. } => {
                [bottom.r(), bottom.g(), bottom.b()]
            }
            strata_render::scene3d::Background3D::Solid(c) => [c.r(), c.g(), c.b()],
            strata_render::scene3d::Background3D::Transparent => [0.56, 0.72, 0.86],
        };

        let ub = &mut self.uniform_bytes;
        ub.clear();
        push_mat4(ub, ctx.camera.view_proj_rte);
        push_vec4(
            ub,
            [
                ctx.camera.sun_dir[0],
                ctx.camera.sun_dir[1],
                ctx.camera.sun_dir[2],
                sun_elev,
            ],
        );
        push_vec4(
            ub,
            [
                ctx.camera.sun_color[0],
                ctx.camera.sun_color[1],
                ctx.camera.sun_color[2],
                self.atlas_model_count as f32,
            ],
        );
        push_vec4(
            ub,
            [
                ctx.camera.ambient_color[0],
                ctx.camera.ambient_color[1],
                ctx.camera.ambient_color[2],
                ctx.camera.weather_haze.clamp(0.0, 1.0),
            ],
        );
        push_vec4(
            ub,
            [
                sky_horizon[0],
                sky_horizon[1],
                sky_horizon[2],
                input.map_2d_morph,
            ],
        );

        let ubuf = self.uniform_buf.as_ref().unwrap();
        let ibuf = self.instance_buf.as_ref().unwrap();
        ctx.queue.write_buffer(ubuf, 0, ub);
        ctx.queue.write_buffer(ibuf, 0, ib);

        let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("strata_earth_ship_impostor_bg"),
            layout: self.bgl.as_ref().unwrap(),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ubuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: ibuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(
                        &self.atlas_tex.as_ref().unwrap().1,
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(self.sampler.as_ref().unwrap()),
                },
            ],
        });

        pass.set_pipeline(self.pipeline.as_ref().unwrap());
        pass.set_bind_group(0, &bg, &[]);
        // 12 vertices per instance = 6 (impostor billboard) + 6 (Kelvin stern wake).
        pass.draw(0..12, 0..count as u32);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geodesy::{geodetic_to_ecef, Geodetic};
    use std::sync::Mutex;
    use strata_render::gpu_ext::GpuSceneExtension;
    use strata_render::scene3d::{
        RetainedCameraUniforms, RetainedScene3D, RetainedTerrainFrame, Scene3D,
    };
    use strata_render::Wgpu3DRenderer;

    struct StandaloneImpostorExt {
        pass: GpuShipImpostorPass,
        input: ShipImpostorFrameInput,
    }

    impl GpuSceneExtension for StandaloneImpostorExt {
        fn render_transparent(
            &mut self,
            ctx: &GpuExtensionFrameCtx<'_>,
            pass: &mut wgpu::RenderPass<'_>,
        ) {
            self.pass.render_transparent(ctx, pass, &self.input);
        }
    }

    #[test]
    fn bake_real_ship_glb_into_8_angle_atlas_and_render_in_1_draw_call() {
        // Load real sailboat GLB from repo assets if present, otherwise use an empty placeholder.
        let glb_path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../examples/earth_preview/assets/ships/low/sailboat.glb"
        );
        let bytes: Arc<[u8]> = std::fs::read(glb_path).unwrap_or_default().into();
        let has_asset = !bytes.is_empty();
        let atlas = Arc::new(bake_ship_impostor_atlas(&[ShipImpostorModelSpec {
            glb_bytes: bytes,
            target_length_m: 16.0,
            waterline_y_norm: 0.141,
            bow_heading_offset_deg: 0.0,
        }]));
        assert_eq!(atlas.width, 512);
        assert_eq!(atlas.height, 32);
        assert_eq!(atlas.model_count, 1);
        assert_eq!(atlas.rgba8.len(), 512 * 32 * 4);
        if has_asset {
            let opaque_px = atlas.rgba8.chunks_exact(4).filter(|p| p[3] > 20).count();
            assert!(
                opaque_px > 40,
                "expected 8-angle baked sailboat silhouette pixels, got {opaque_px}"
            );
        }

        let Ok(mut renderer) = Wgpu3DRenderer::new_headless(wgpu::TextureFormat::Bgra8Unorm) else {
            return;
        };
        let pos = geodetic_to_ecef(Geodetic::new(37.75, -122.65, 0.0));
        let eye = geodetic_to_ecef(Geodetic::new(37.75, -122.66, 200.0));
        let mut cam = RetainedCameraUniforms::default();
        cam.eye_ecef = [eye.x, eye.y, eye.z];
        cam.sun_dir = [0.4, 0.5, 0.76];
        cam.sun_color = [1.0, 0.96, 0.90];
        cam.ambient_color = [0.28, 0.34, 0.42];
        cam.view_proj_rte = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0001, 0.0],
            [0.0, 0.0, 0.5, 1.0],
        ];
        let retained = RetainedScene3D::new(cam.clone());
        retained.update_terrain(Arc::new(RetainedTerrainFrame {
            camera: cam,
            geometry_revision: 1,
            ..Default::default()
        }));
        let meta = atlas.models[0];
        let inst = ShipImpostorInstance {
            ecef_pos: [pos.x, pos.y, pos.z],
            heading_deg: 45.0,
            model_row: 0,
            width_m: meta.full_width_m,
            height_m: meta.above_water_height_m,
            length_m: meta.length_m,
            alpha: 1.0,
            speed_mps: 2.2,
        };
        retained.attach_gpu_extension(Arc::new(Mutex::new(StandaloneImpostorExt {
            pass: GpuShipImpostorPass::new(),
            input: ShipImpostorFrameInput {
                atlas: Some(atlas),
                instances: Arc::new(vec![inst]),
                map_2d_morph: 0.0,
            },
        })));
        let s3d = Scene3D::new().with_retained_handle(retained);
        let rgba = renderer
            .render_offscreen(&s3d, 32, 32, true, true)
            .expect("ship impostor 1-draw pass must execute cleanly");
        assert_eq!(rgba.len(), 32 * 32 * 4);
    }
}
