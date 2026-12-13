//! GPU-compute 3D volumetric coastal cliff-splash plume simulator and indirect billboard renderer.
//!
//! Consumes live Poisson-spaced [`CliffSplashEmitter`] points extracted by [`crate::ocean`]
//! whenever heightmap elevation is enabled along steep sea cliffs (`inland_rise_m >= 8 m`,
//! `slope >= 22°`).
//!
//! Performance guarantees:
//! - **Zero emitters -> 0.00 ms GPU cost** (skips both compute dispatch and render draw call).
//! - **4,096–16,384 particles** simulated entirely in WGSL compute (`cs_simulate_cliff_splashes`),
//!   compacting live particle indices into `DrawIndirectArgs` for a single `draw_indirect` pass.
//! - Synchronizes explosive bursts to incoming swell wave phase: **65% dense upward-erupting
//!   whitewater jets** (`6..20 m/s` + seaward kick + gravity + drag) and **35% billowing downwind
//!   sea-spray mist veils**.
//! - Renders with procedural droplet/cloud alpha erosion, **hardware `scene_depth_copy` soft
//!   rock-contact feathering**, backlit silver-turquoise SSS rim lighting, and aerial haze.

use std::sync::Arc;

use strata_render::gpu_ext::GpuExtensionFrameCtx;
use strata_render::wgpu;

use crate::geodesy::{geodetic_to_ecef, Geodetic, LocalFrame};
use crate::gpu_extension::DeviceResourceCache;
use crate::ocean::{CoastalReliefSnapshot, MAX_CLIFF_SPLASH_EMITTERS};
use crate::scene::EarthQualityPreset;

/// Particle pool size per quality preset.
#[inline]
pub const fn cliff_splash_particle_budget(quality: EarthQualityPreset) -> u32 {
    match quality {
        EarthQualityPreset::Low => 4_096,
        EarthQualityPreset::Medium | EarthQualityPreset::High | EarthQualityPreset::Custom => 8_192,
        EarthQualityPreset::Ultra => 16_384,
    }
}

/// Live CPU-side frame input pushed into [`GpuCliffSplashPass`].
#[derive(Clone)]
pub struct CliffSplashFrameInput {
    pub enabled: bool,
    pub elevation_enabled: bool,
    pub quality: EarthQualityPreset,
    pub wind_speed_mps: f32,
    pub wind_angle_deg: f32,
    pub sim_time_s: f64,
    pub map_2d_morph: f32,
    pub relief: Option<Arc<CoastalReliefSnapshot>>,
}

impl Default for CliffSplashFrameInput {
    fn default() -> Self {
        Self {
            enabled: false,
            elevation_enabled: false,
            quality: EarthQualityPreset::High,
            wind_speed_mps: 9.0,
            wind_angle_deg: 245.0,
            sim_time_s: 0.0,
            map_2d_morph: 0.0,
            relief: None,
        }
    }
}

fn push_f32(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_u32(out: &mut Vec<u8>, v: u32) {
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

fn invert_mat4_f64(m: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut a = [0.0f64; 16];
    for c in 0..4 {
        for r in 0..4 {
            a[c * 4 + r] = m[c][r] as f64;
        }
    }
    let mut inv = [0.0f64; 16];
    inv[0] = a[5] * a[10] * a[15] - a[5] * a[11] * a[14] - a[9] * a[6] * a[15]
        + a[9] * a[7] * a[14]
        + a[13] * a[6] * a[11]
        - a[13] * a[7] * a[10];
    inv[4] = -a[4] * a[10] * a[15] + a[4] * a[11] * a[14] + a[8] * a[6] * a[15]
        - a[8] * a[7] * a[14]
        - a[12] * a[6] * a[11]
        + a[12] * a[7] * a[10];
    inv[8] = a[4] * a[9] * a[15] - a[4] * a[11] * a[13] - a[8] * a[5] * a[15]
        + a[8] * a[7] * a[13]
        + a[12] * a[5] * a[11]
        - a[12] * a[7] * a[9];
    inv[12] = -a[4] * a[9] * a[14] + a[4] * a[10] * a[13] + a[8] * a[5] * a[14]
        - a[8] * a[6] * a[13]
        - a[12] * a[5] * a[10]
        + a[12] * a[6] * a[9];
    inv[1] = -a[1] * a[10] * a[15] + a[1] * a[11] * a[14] + a[9] * a[2] * a[15]
        - a[9] * a[3] * a[14]
        - a[13] * a[2] * a[11]
        + a[13] * a[3] * a[10];
    inv[5] = a[0] * a[10] * a[15] - a[0] * a[11] * a[14] - a[8] * a[2] * a[15]
        + a[8] * a[3] * a[14]
        + a[12] * a[2] * a[11]
        - a[12] * a[3] * a[10];
    inv[9] = -a[0] * a[9] * a[15] + a[0] * a[11] * a[13] + a[8] * a[1] * a[15]
        - a[8] * a[3] * a[13]
        - a[12] * a[1] * a[11]
        + a[12] * a[3] * a[9];
    inv[13] = a[0] * a[9] * a[14] - a[0] * a[10] * a[13] - a[8] * a[1] * a[14]
        + a[8] * a[2] * a[13]
        + a[12] * a[1] * a[10]
        - a[12] * a[2] * a[9];
    inv[2] = a[1] * a[6] * a[15] - a[1] * a[7] * a[14] - a[5] * a[2] * a[15]
        + a[5] * a[3] * a[14]
        + a[13] * a[2] * a[7]
        - a[13] * a[3] * a[6];
    inv[6] = -a[0] * a[6] * a[15] + a[0] * a[7] * a[14] + a[4] * a[2] * a[15]
        - a[4] * a[3] * a[14]
        - a[12] * a[2] * a[7]
        + a[12] * a[3] * a[6];
    inv[10] = a[0] * a[5] * a[15] - a[0] * a[7] * a[13] - a[4] * a[1] * a[15]
        + a[4] * a[3] * a[13]
        + a[12] * a[1] * a[7]
        - a[12] * a[3] * a[5];
    inv[14] = -a[0] * a[5] * a[14] + a[0] * a[6] * a[13] + a[4] * a[1] * a[14]
        - a[4] * a[2] * a[13]
        - a[12] * a[1] * a[6]
        + a[12] * a[2] * a[5];
    inv[3] = -a[1] * a[6] * a[11] + a[1] * a[7] * a[10] + a[5] * a[2] * a[11]
        - a[5] * a[3] * a[10]
        - a[9] * a[2] * a[7]
        + a[9] * a[3] * a[6];
    inv[7] = a[0] * a[6] * a[11] - a[0] * a[7] * a[10] - a[4] * a[2] * a[11]
        + a[4] * a[3] * a[10]
        + a[8] * a[2] * a[7]
        - a[8] * a[3] * a[6];
    inv[11] = -a[0] * a[5] * a[11] + a[0] * a[7] * a[9] + a[4] * a[1] * a[11]
        - a[4] * a[3] * a[9]
        - a[8] * a[1] * a[7]
        + a[8] * a[3] * a[5];
    inv[15] = a[0] * a[5] * a[10] - a[0] * a[6] * a[9] - a[4] * a[1] * a[10]
        + a[4] * a[2] * a[9]
        + a[8] * a[1] * a[6]
        - a[8] * a[2] * a[5];
    let det = a[0] * inv[0] + a[1] * inv[4] + a[2] * inv[8] + a[3] * inv[12];
    if !det.is_finite() || det.abs() < 1e-24 {
        return [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
    }
    let inv_det = 1.0 / det;
    let mut out = [[0.0f32; 4]; 4];
    for c in 0..4 {
        for r in 0..4 {
            out[c][r] = (inv[c * 4 + r] * inv_det) as f32;
        }
    }
    out
}

/// WGSL compute shader simulating volumetric sea-cliff wave splashes and compacting
/// live particle indices into `DrawIndirectArgs`.
pub const CLIFF_SPLASH_COMPUTE_WGSL: &str = r#"
const TAU: f32 = 6.28318530718;

struct SplashSimParams {
    // x = max_particles, y = emitter_count, z = frame_index_lo, w = reset_all (0/1)
    counts: vec4<u32>,
    // x = dt_s, y = time_s, z = wind_speed_mps, w = swell_omega
    timing: vec4<f32>,
    // xyz = wind_vel_ecef (m/s), w = 0
    wind_ecef: vec4<f32>,
    // xyz = anchor_up_ecef, w = 0
    up_ecef: vec4<f32>,
};

struct GpuCliffEmitter {
    // xyz = pos relative to relief anchor ECEF (m), w = cliff_height_m
    pos_height: vec4<f32>,
    // xyz = seaward horizontal unit dir in ECEF, w = steepness (0..1)
    seaward_steep: vec4<f32>,
    // xyz = tangent horizontal unit dir in ECEF, w = wave_exposure (0..1)
    tangent_exp: vec4<f32>,
    // x = phase_seed (0..1), yzw = reserved
    misc: vec4<f32>,
};

struct SplashParticle {
    // xyz = pos relative to relief anchor ECEF (m), w = age_s
    pos_age: vec4<f32>,
    // xyz = vel (m/s), w = max_life_s (<= 0 means dead)
    vel_life: vec4<f32>,
    // x = base_size_m, y = kind (0 = dense jet, 1 = spray mist), z = seed, w = intensity
    pmeta: vec4<f32>,
};

struct DrawIndirectArgs {
    vertex_count: u32,
    instance_count: atomic<u32>,
    first_vertex: u32,
    first_instance: u32,
};

@group(0) @binding(0) var<uniform> sim: SplashSimParams;
@group(0) @binding(1) var<storage, read> emitters: array<GpuCliffEmitter>;
@group(0) @binding(2) var<storage, read_write> particles: array<SplashParticle>;
@group(0) @binding(3) var<storage, read_write> live_indices: array<u32>;
@group(0) @binding(4) var<storage, read_write> indirect: DrawIndirectArgs;

fn hash_u32(v_in: u32) -> u32 {
    var v = v_in;
    v ^= v >> 16u;
    v *= 0x7feb352du;
    v ^= v >> 15u;
    v *= 0x846ca68bu;
    v ^= v >> 16u;
    return v;
}

fn rand01(seed: u32) -> f32 {
    return f32(hash_u32(seed) & 0x00ffffffu) / 16777216.0;
}

@compute @workgroup_size(1, 1, 1)
fn cs_reset_indirect() {
    indirect.vertex_count = 6u;
    atomicStore(&indirect.instance_count, 0u);
    indirect.first_vertex = 0u;
    indirect.first_instance = 0u;
}

@compute @workgroup_size(128, 1, 1)
fn cs_simulate_cliff_splashes(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if idx >= sim.counts.x {
        return;
    }
    let dt = clamp(sim.timing.x, 0.0, 0.1);
    var p = particles[idx];

    if sim.counts.w != 0u {
        p.vel_life.w = 0.0;
        p.pos_age.w = 0.0;
    }

    var alive = p.vel_life.w > 0.0 && p.pos_age.w < p.vel_life.w;
    if alive {
        let is_mist = p.pmeta.y > 0.5;
        let g = select(9.81, 2.35, is_mist);
        let drag = select(0.55, 1.35, is_mist);
        var vel = p.vel_life.xyz;
        vel -= sim.up_ecef.xyz * (g * dt);
        let wind_pull = select(0.18, 0.82, is_mist);
        vel += (sim.wind_ecef.xyz - vel) * clamp(wind_pull * drag * dt, 0.0, 0.6);
        let pos = p.pos_age.xyz + vel * dt;
        let age = p.pos_age.w + dt;

        p.pos_age = vec4<f32>(pos, age);
        p.vel_life = vec4<f32>(vel, p.vel_life.w);
        alive = age < p.vel_life.w;
    }

    if !alive && sim.counts.y > 0u {
        let seed_base = idx * 1664525u + sim.counts.z * 1013904223u + 374761393u;
        let em_idx = idx % sim.counts.y;
        let em = emitters[em_idx];

        // Explosive burst gate synchronized to incoming swell phase at each cliff emitter.
        let phase = sim.timing.y * sim.timing.w + em.misc.x * TAU;
        let swell_burst = pow(0.5 + 0.5 * sin(phase), 4.0);
        let r_gate = rand01(seed_base + 1u);
        let wind_boost = clamp(0.45 + sim.timing.z / 16.0, 0.45, 1.65);
        let spawn_prob = clamp(
            (0.06 + 0.72 * swell_burst) * em.seaward_steep.w * em.tangent_exp.w * wind_boost * (dt * 24.0 + 0.12),
            0.0,
            0.95,
        );

        if r_gate < spawn_prob {
            let r_kind = rand01(seed_base + 2u);
            let r_up = rand01(seed_base + 3u);
            let r_sea = rand01(seed_base + 4u);
            let r_tan = rand01(seed_base + 5u) * 2.0 - 1.0;
            let r_off = rand01(seed_base + 6u) * 2.0 - 1.0;
            let r_life = rand01(seed_base + 7u);
            let r_size = rand01(seed_base + 8u);

            // 65% dense upward-erupting whitewater jets + 35% billowing sea-spray mist veils.
            let is_mist = r_kind >= 0.65;
            let height_scale = clamp(0.65 + em.pos_height.w / 65.0, 0.65, 1.75);
            let burst_energy = (0.55 + 0.65 * swell_burst) * height_scale * em.tangent_exp.w;

            let v_up = select(
                (6.0 + 14.0 * r_up) * burst_energy,
                (3.0 + 7.5 * r_up) * burst_energy,
                is_mist,
            );
            let v_sea = select(
                (2.2 + 6.8 * r_sea) * (0.6 + 0.4 * burst_energy),
                (1.0 + 3.5 * r_sea),
                is_mist,
            );
            let v_tan = r_tan * select(4.8, 3.2, is_mist);

            let vel = sim.up_ecef.xyz * v_up
                + em.seaward_steep.xyz * v_sea
                + em.tangent_exp.xyz * v_tan
                + sim.wind_ecef.xyz * select(0.15, 0.55, is_mist);

            let spawn_pos = em.pos_height.xyz
                + em.tangent_exp.xyz * (r_off * 6.5)
                + em.seaward_steep.xyz * (1.0 + r_sea * 3.5)
                + sim.up_ecef.xyz * (0.4 + r_up * 1.4);

            let life = select(1.25 + 1.75 * r_life, 2.5 + 2.8 * r_life, is_mist);
            let base_size = select(1.6 + 2.4 * r_size, 4.8 + 6.5 * r_size, is_mist);
            let intensity = clamp(0.55 + 0.45 * swell_burst * em.seaward_steep.w, 0.35, 1.0);

            p.pos_age = vec4<f32>(spawn_pos, 0.0);
            p.vel_life = vec4<f32>(vel, life);
            p.pmeta = vec4<f32>(base_size, select(0.0, 1.0, is_mist), rand01(seed_base + 9u), intensity);
            alive = true;
        }
    }

    particles[idx] = p;
    if alive {
        let slot = atomicAdd(&indirect.instance_count, 1u);
        if slot < sim.counts.x {
            live_indices[slot] = idx;
        }
    }
}
"#;

/// Single-indirect-draw volumetric cliff splash billboard shader with procedural droplet/cloud
/// alpha erosion, hardware `scene_depth_copy` soft rock-contact feathering, and backlit SSS rim.
pub const CLIFF_SPLASH_RENDER_WGSL: &str = r#"
struct SplashRenderUniforms {
    view_proj_rte: mat4x4<f32>,
    inv_view_proj_rte: mat4x4<f32>,
    // xyz = anchor_ecef - eye_ecef (RTE), w = has_depth_copy (0/1)
    anchor_rel_depth: vec4<f32>,
    // xyz = cam_right_ecef, w = weather_haze
    cam_right_haze: vec4<f32>,
    // xyz = cam_up_ecef, w = opacity_scale
    cam_up_opacity: vec4<f32>,
    // xyz = sun_dir_ecef, w = sun_elev
    sun_dir_elev: vec4<f32>,
    // rgb = sun_color, w = 0
    sun_color: vec4<f32>,
    // rgb = ambient_color, w = 0
    ambient_color: vec4<f32>,
    // rgb = sky_horizon_color, w = 0
    sky_horizon: vec4<f32>,
    // xy = viewport_size_px, zw = target_size_px
    viewport_target: vec4<f32>,
};

struct SplashParticle {
    pos_age: vec4<f32>,
    vel_life: vec4<f32>,
    pmeta: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: SplashRenderUniforms;
@group(0) @binding(1) var<storage, read> particles: array<SplashParticle>;
@group(0) @binding(2) var<storage, read> live_indices: array<u32>;
@group(0) @binding(3) var scene_depth_tex: texture_depth_2d;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) world_rel: vec3<f32>,
    // x = age_norm, y = is_mist, z = seed, w = intensity
    @location(2) pmeta: vec4<f32>,
};

@vertex
fn vs_main(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> VsOut {
    let p_idx = live_indices[iid];
    let p = particles[p_idx];
    let age_norm = clamp(p.pos_age.w / max(p.vel_life.w, 0.01), 0.0, 1.0);
    let is_mist = p.pmeta.y;

    // Corner offsets for 2 triangles forming a camera-facing billboard quad.
    var corner = vec2<f32>(-1.0, -1.0);
    if vid == 1u || vid == 3u {
        corner = vec2<f32>(1.0, -1.0);
    } else if vid == 2u || vid == 4u {
        corner = vec2<f32>(1.0, 1.0);
    } else if vid == 5u {
        corner = vec2<f32>(-1.0, 1.0);
    }

    // Rotate each sprite deterministically by particle seed + gentle swirl over life.
    let angle = p.pmeta.z * 6.283185 + age_norm * select(1.1, 0.65, is_mist > 0.5);
    let cs = cos(angle);
    let sn = sin(angle);
    let rot_c = vec2<f32>(corner.x * cs - corner.y * sn, corner.x * sn + corner.y * cs);

    let grow = mix(0.65, select(2.1, 3.2, is_mist > 0.5), sqrt(age_norm));
    let radius = p.pmeta.x * grow;

    let center_rel = u.anchor_rel_depth.xyz + p.pos_age.xyz;
    let world_rel = center_rel
        + u.cam_right_haze.xyz * (rot_c.x * radius)
        + u.cam_up_opacity.xyz * (rot_c.y * radius);

    var out: VsOut;
    out.clip_pos = u.view_proj_rte * vec4<f32>(world_rel, 1.0);
    out.uv = corner;
    out.world_rel = world_rel;
    out.pmeta = vec4<f32>(age_norm, is_mist, p.pmeta.z, p.pmeta.w);
    return out;
}

fn hash21(p: vec2<f32>) -> f32 {
    let p3 = fract(vec3<f32>(p.xyx) * 0.1031);
    let d = dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * d);
}

fn vnoise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u2 = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(hash21(i), hash21(i + vec2<f32>(1.0, 0.0)), u2.x),
        mix(hash21(i + vec2<f32>(0.0, 1.0)), hash21(i + vec2<f32>(1.0, 1.0)), u2.x),
        u2.y,
    );
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let r2 = dot(in.uv, in.uv);
    if r2 >= 1.0 {
        discard;
    }
    let age_norm = in.pmeta.x;
    let is_mist = in.pmeta.y > 0.5;
    let seed = in.pmeta.z;

    // Multi-lobe procedural droplet/cloud erosion (organic sea-spray breakup, zero flat discs).
    let n_uv = in.uv * select(3.6, 2.2, is_mist) + vec2<f32>(seed * 19.3, seed * 7.7 + age_norm * 1.4);
    let n0 = vnoise(n_uv);
    let n1 = vnoise(n_uv * 2.15 + vec2<f32>(4.1, 8.9));
    let fbm = n0 * 0.62 + n1 * 0.38;

    let radial = 1.0 - r2;
    let erode = smoothstep(0.18 + age_norm * 0.42, 0.82, radial * (0.45 + 0.95 * fbm));
    let life_env = smoothstep(0.0, 0.09, age_norm) * (1.0 - smoothstep(0.45, 1.0, age_norm));
    let base_alpha = erode * life_env * select(0.78, 0.34, is_mist) * in.pmeta.w * u.cam_up_opacity.w;
    if base_alpha < 0.01 {
        discard;
    }

    // Hardware scene_depth_copy soft rock-contact feathering (1.6 m soft wrap around cliffs).
    let cam_dist = max(length(in.world_rel), 0.1);
    var soft_fade = 1.0;
    if u.anchor_rel_depth.w > 0.5 {
        let px = clamp(
            vec2<i32>(floor(in.clip_pos.xy)),
            vec2<i32>(0, 0),
            vec2<i32>(max(i32(u.viewport_target.z) - 1, 0), max(i32(u.viewport_target.w) - 1, 0)),
        );
        let d_bg = textureLoad(scene_depth_tex, px, 0);
        if d_bg < 0.99999 {
            let uv_s = in.clip_pos.xy / max(u.viewport_target.xy, vec2<f32>(1.0));
            let ndc = vec2<f32>(uv_s.x * 2.0 - 1.0, 1.0 - uv_s.y * 2.0);
            let bg_h = u.inv_view_proj_rte * vec4<f32>(ndc, d_bg, 1.0);
            let bg_rel = bg_h.xyz / max(abs(bg_h.w), 1e-6);
            let soft_dist = length(bg_rel) - cam_dist;
            soft_fade = smoothstep(-0.35, 1.65, soft_dist);
        }
    }
    let alpha = base_alpha * soft_fade;
    if alpha < 0.01 {
        discard;
    }

    // Backlit silver-turquoise subsurface rim lighting + daylight sky ambient + aerial haze.
    let V = normalize(-in.world_rel);
    let L = normalize(u.sun_dir_elev.xyz);
    let sun_vis = smoothstep(-0.04, 0.14, u.sun_dir_elev.w);
    let sun_col = u.sun_color.rgb * sun_vis;
    let back_rim = pow(clamp(dot(-V, L), 0.0, 1.0), 3.0) * (1.0 - radial * 0.5);
    let spray_albedo = mix(vec3<f32>(0.88, 0.94, 0.97), vec3<f32>(0.96, 0.98, 1.0), fbm);
    let sss_rim = vec3<f32>(0.72, 0.94, 0.98) * back_rim * sun_col * 0.85;
    var color = spray_albedo * (u.ambient_color.rgb * 1.15 + sun_col * (0.45 + 0.55 * fbm)) + sss_rim;

    let haze_t = clamp(1.0 - exp(-cam_dist * (0.000018 + u.cam_right_haze.w * 0.00005)), 0.0, 0.72);
    color = mix(color, u.sky_horizon.rgb, haze_t);
    return vec4<f32>(color, alpha);
}
"#;

struct SplashPoolResources {
    max_particles: u32,
    sim_params_buf: wgpu::Buffer,
    emitters_buf: wgpu::Buffer,
    particles_buf: wgpu::Buffer,
    live_indices_buf: wgpu::Buffer,
    indirect_buf: wgpu::Buffer,
    compute_bg: wgpu::BindGroup,
}

/// GPU-compute coastal cliff-splash particle simulator + single-draw indirect billboard pass.
///
/// All `wgpu` buffers, textures, bind groups, and pipelines are partitioned by
/// [`strata_render::GpuDeviceKey`] so multi-device rendering (main swapchain + offscreen
/// screenshots, PDF export, or secondary windows) never mixes cross-device handles.
pub struct GpuCliffSplashPass {
    devices: DeviceResourceCache<CliffSplashDeviceState>,
    last_active_emitter_count: u32,
}

impl Default for GpuCliffSplashPass {
    fn default() -> Self {
        Self::new()
    }
}

impl GpuCliffSplashPass {
    pub fn new() -> Self {
        Self {
            devices: DeviceResourceCache::new(),
            last_active_emitter_count: 0,
        }
    }

    #[inline]
    pub fn active_emitter_count(&self) -> u32 {
        self.last_active_emitter_count
    }

    /// Number of currently cached per-device GPU resource sets.
    #[inline]
    pub fn cached_device_count(&self) -> usize {
        self.devices.len()
    }

    /// Simulates active cliff splash particles in compute (0.00 ms early-out when 0 emitters).
    pub fn encode_compute(
        &mut self,
        ctx: &GpuExtensionFrameCtx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        input: &CliffSplashFrameInput,
    ) {
        let active = input.relief.as_ref().is_some_and(|r| {
            input.enabled
                && input.elevation_enabled
                && input.map_2d_morph < 0.25
                && !r.cliff_emitters.is_empty()
        });
        if !active {
            if let Some(dev) = self.devices.get_mut(&ctx.device_key) {
                dev.active_emitter_count = 0;
            }
            self.last_active_emitter_count = 0;
            return;
        }
        let dev = self
            .devices
            .get_or_insert_with(&ctx.device_key, CliffSplashDeviceState::new);
        dev.encode_compute(ctx, encoder, input);
        self.last_active_emitter_count = dev.active_emitter_count;
    }

    /// Draws all live cliff splash plumes in a single `draw_indirect` call inside `render_transparent`.
    pub fn render_transparent(
        &mut self,
        ctx: &GpuExtensionFrameCtx<'_>,
        pass: &mut wgpu::RenderPass<'_>,
        input: &CliffSplashFrameInput,
    ) {
        if !input.enabled || !input.elevation_enabled || input.map_2d_morph >= 0.25 {
            self.devices.prune_dead();
            return;
        }
        let Some(dev) = self.devices.get_mut(&ctx.device_key) else {
            return;
        };
        dev.render_transparent(ctx, pass, input);
    }
}

struct CliffSplashDeviceState {
    compute_bgl: Option<wgpu::BindGroupLayout>,
    reset_pipeline: Option<wgpu::ComputePipeline>,
    sim_pipeline: Option<wgpu::ComputePipeline>,

    render_bgl: Option<wgpu::BindGroupLayout>,
    render_pipeline: Option<wgpu::RenderPipeline>,
    render_color_format: Option<wgpu::TextureFormat>,
    render_depth_format: Option<wgpu::TextureFormat>,
    render_sample_count: u32,
    render_uniform_buf: Option<wgpu::Buffer>,
    fallback_depth_tex: Option<(wgpu::Texture, wgpu::TextureView)>,

    pool: Option<SplashPoolResources>,
    uploaded_relief_rev: u64,
    active_emitter_count: u32,
    anchor_ecef: [f64; 3],
    anchor_up: [f32; 3],
    need_particle_reset: bool,
    render_uniform_bytes: Vec<u8>,
}

impl CliffSplashDeviceState {
    fn new() -> Self {
        Self {
            compute_bgl: None,
            reset_pipeline: None,
            sim_pipeline: None,
            render_bgl: None,
            render_pipeline: None,
            render_color_format: None,
            render_depth_format: None,
            render_sample_count: 1,
            render_uniform_buf: None,
            fallback_depth_tex: None,
            pool: None,
            uploaded_relief_rev: 0,
            active_emitter_count: 0,
            anchor_ecef: [0.0; 3],
            anchor_up: [0.0, 0.0, 1.0],
            need_particle_reset: true,
            render_uniform_bytes: Vec::with_capacity(288),
        }
    }

    fn ensure_pipelines(
        &mut self,
        device: &wgpu::Device,
        color_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
        sample_count: u32,
    ) {
        if self.sim_pipeline.is_none() {
            let cmod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("strata_earth_cliff_splash_compute_wgsl"),
                source: wgpu::ShaderSource::Wgsl(CLIFF_SPLASH_COMPUTE_WGSL.into()),
            });
            let cbgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("strata_earth_cliff_splash_cbgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });
            let cpl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("strata_earth_cliff_splash_cpl"),
                bind_group_layouts: &[&cbgl],
                push_constant_ranges: &[],
            });
            self.reset_pipeline = Some(device.create_compute_pipeline(
                &wgpu::ComputePipelineDescriptor {
                    label: Some("cs_reset_indirect"),
                    layout: Some(&cpl),
                    module: &cmod,
                    entry_point: Some("cs_reset_indirect"),
                    compilation_options: Default::default(),
                    cache: None,
                },
            ));
            self.sim_pipeline = Some(device.create_compute_pipeline(
                &wgpu::ComputePipelineDescriptor {
                    label: Some("cs_simulate_cliff_splashes"),
                    layout: Some(&cpl),
                    module: &cmod,
                    entry_point: Some("cs_simulate_cliff_splashes"),
                    compilation_options: Default::default(),
                    cache: None,
                },
            ));
            self.compute_bgl = Some(cbgl);

            self.render_uniform_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("strata_earth_cliff_splash_ub"),
                size: 320,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            let fb_depth = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("strata_earth_cliff_splash_fb_depth"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let fb_depth_view = fb_depth.create_view(&Default::default());
            self.fallback_depth_tex = Some((fb_depth, fb_depth_view));
        }

        let sc = sample_count.max(1);
        if self.render_pipeline.is_none()
            || self.render_color_format != Some(color_format)
            || self.render_depth_format != Some(depth_format)
            || self.render_sample_count != sc
        {
            let rmod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("strata_earth_cliff_splash_render_wgsl"),
                source: wgpu::ShaderSource::Wgsl(CLIFF_SPLASH_RENDER_WGSL.into()),
            });
            let rbgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("strata_earth_cliff_splash_rbgl"),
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
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Depth,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                ],
            });
            let rpl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("strata_earth_cliff_splash_rpl"),
                bind_group_layouts: &[&rbgl],
                push_constant_ranges: &[],
            });
            let rp = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("strata_earth_cliff_splash_pipeline"),
                layout: Some(&rpl),
                vertex: wgpu::VertexState {
                    module: &rmod,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &rmod,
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
            self.render_bgl = Some(rbgl);
            self.render_pipeline = Some(rp);
            self.render_color_format = Some(color_format);
            self.render_depth_format = Some(depth_format);
            self.render_sample_count = sc;
        }
    }

    fn ensure_pool(&mut self, device: &wgpu::Device, max_particles: u32) {
        if self
            .pool
            .as_ref()
            .is_some_and(|p| p.max_particles == max_particles)
        {
            return;
        }
        let sim_params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("strata_earth_cliff_splash_sim_params"),
            size: 64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let emitters_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("strata_earth_cliff_splash_emitters"),
            size: (MAX_CLIFF_SPLASH_EMITTERS as u64) * 64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let particles_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("strata_earth_cliff_splash_particles"),
            size: (max_particles as u64) * 48,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let live_indices_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("strata_earth_cliff_splash_live_indices"),
            size: (max_particles as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let indirect_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("strata_earth_cliff_splash_indirect"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let compute_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("strata_earth_cliff_splash_cbg"),
            layout: self.compute_bgl.as_ref().unwrap(),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: sim_params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: emitters_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: particles_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: live_indices_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: indirect_buf.as_entire_binding(),
                },
            ],
        });
        self.pool = Some(SplashPoolResources {
            max_particles,
            sim_params_buf,
            emitters_buf,
            particles_buf,
            live_indices_buf,
            indirect_buf,
            compute_bg,
        });
        self.need_particle_reset = true;
    }

    /// Simulates active cliff splash particles in compute (0.00 ms early-out when 0 emitters).
    pub fn encode_compute(
        &mut self,
        ctx: &GpuExtensionFrameCtx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        input: &CliffSplashFrameInput,
    ) {
        let Some(relief) = input.relief.as_ref().filter(|r| {
            input.enabled
                && input.elevation_enabled
                && input.map_2d_morph < 0.25
                && !r.cliff_emitters.is_empty()
        }) else {
            self.active_emitter_count = 0;
            return;
        };

        self.ensure_pipelines(
            ctx.device,
            ctx.color_format,
            ctx.depth_format,
            ctx.sample_count,
        );
        let budget = cliff_splash_particle_budget(input.quality);
        self.ensure_pool(ctx.device, budget);

        let pool = self.pool.as_ref().unwrap();
        let emitter_count = relief.cliff_emitters.len().min(MAX_CLIFF_SPLASH_EMITTERS);

        if relief.revision != self.uploaded_relief_rev {
            let (c_lat, c_lon) = relief.center_geo;
            let next_anchor = geodetic_to_ecef(Geodetic::new(c_lat, c_lon, 0.0));
            let next_anchor_arr = [next_anchor.x, next_anchor.y, next_anchor.z];
            let anchor_moved = (next_anchor_arr[0] - self.anchor_ecef[0]).abs()
                + (next_anchor_arr[1] - self.anchor_ecef[1]).abs()
                + (next_anchor_arr[2] - self.anchor_ecef[2]).abs()
                > 1.0;
            if anchor_moved {
                self.anchor_ecef = next_anchor_arr;
                self.need_particle_reset = true;
            }
            let c_frame = LocalFrame::at(c_lat, c_lon);
            self.anchor_up = [
                c_frame.up.x as f32,
                c_frame.up.y as f32,
                c_frame.up.z as f32,
            ];

            let mut ebytes = Vec::with_capacity(emitter_count * 64);
            for em in relief.cliff_emitters.iter().take(emitter_count) {
                let lf = LocalFrame::at(em.lat_deg, em.lon_deg);
                let sea_e = em.seaward_en[0] as f64;
                let sea_n = em.seaward_en[1] as f64;
                let sea_ecef = lf.east.scale(sea_e).add(lf.north.scale(sea_n)).normalize();
                let tan_ecef = lf.east.scale(-sea_n).add(lf.north.scale(sea_e)).normalize();
                push_vec4(
                    &mut ebytes,
                    [
                        (em.ecef_pos[0] - self.anchor_ecef[0]) as f32,
                        (em.ecef_pos[1] - self.anchor_ecef[1]) as f32,
                        (em.ecef_pos[2] - self.anchor_ecef[2]) as f32,
                        em.cliff_height_m,
                    ],
                );
                push_vec4(
                    &mut ebytes,
                    [
                        sea_ecef.x as f32,
                        sea_ecef.y as f32,
                        sea_ecef.z as f32,
                        em.steepness,
                    ],
                );
                push_vec4(
                    &mut ebytes,
                    [
                        tan_ecef.x as f32,
                        tan_ecef.y as f32,
                        tan_ecef.z as f32,
                        em.wave_exposure,
                    ],
                );
                push_vec4(&mut ebytes, [em.phase_seed, 0.0, 0.0, 0.0]);
            }
            ctx.queue.write_buffer(&pool.emitters_buf, 0, &ebytes);
            self.uploaded_relief_rev = relief.revision;
        }
        self.active_emitter_count = emitter_count as u32;

        let (c_lat, c_lon) = relief.center_geo;
        let lf = LocalFrame::at(c_lat, c_lon);
        let rad = input.wind_angle_deg.to_radians() as f64;
        let ws = input.wind_speed_mps.clamp(0.5, 42.0) as f64;
        let wind_ecef = lf
            .east
            .scale(rad.sin() * ws)
            .add(lf.north.scale(rad.cos() * ws));

        let mut pbytes = Vec::with_capacity(64);
        push_u32(&mut pbytes, pool.max_particles);
        push_u32(&mut pbytes, self.active_emitter_count);
        push_u32(&mut pbytes, (ctx.frame_index & 0xffff_ffff) as u32);
        push_u32(&mut pbytes, u32::from(self.need_particle_reset));
        let swell_omega = 0.65 + (input.wind_speed_mps.clamp(1.0, 30.0) / 30.0) * 0.65;
        push_vec4(
            &mut pbytes,
            [
                ctx.dt_s.clamp(0.001, 0.1),
                (input.sim_time_s % 86400.0) as f32,
                input.wind_speed_mps.clamp(0.5, 42.0),
                swell_omega,
            ],
        );
        push_vec4(
            &mut pbytes,
            [
                wind_ecef.x as f32,
                wind_ecef.y as f32,
                wind_ecef.z as f32,
                0.0,
            ],
        );
        push_vec4(
            &mut pbytes,
            [self.anchor_up[0], self.anchor_up[1], self.anchor_up[2], 0.0],
        );
        ctx.queue.write_buffer(&pool.sim_params_buf, 0, &pbytes);
        self.need_particle_reset = false;

        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("strata_earth_cliff_splash_sim_pass"),
            timestamp_writes: None,
        });
        cpass.set_bind_group(0, &pool.compute_bg, &[]);
        cpass.set_pipeline(self.reset_pipeline.as_ref().unwrap());
        cpass.dispatch_workgroups(1, 1, 1);
        cpass.set_pipeline(self.sim_pipeline.as_ref().unwrap());
        cpass.dispatch_workgroups(pool.max_particles.div_ceil(128), 1, 1);
    }

    /// Draws all live cliff splash plumes in a single `draw_indirect` call inside `render_transparent`.
    pub fn render_transparent(
        &mut self,
        ctx: &GpuExtensionFrameCtx<'_>,
        pass: &mut wgpu::RenderPass<'_>,
        input: &CliffSplashFrameInput,
    ) {
        if self.active_emitter_count == 0
            || !input.enabled
            || !input.elevation_enabled
            || input.map_2d_morph >= 0.25
        {
            return;
        }
        self.ensure_pipelines(
            ctx.device,
            ctx.color_format,
            ctx.depth_format,
            ctx.sample_count,
        );
        let Some(ref pool) = self.pool else {
            return;
        };

        let anchor_rel = [
            (self.anchor_ecef[0] - ctx.camera.eye_ecef[0]) as f32,
            (self.anchor_ecef[1] - ctx.camera.eye_ecef[1]) as f32,
            (self.anchor_ecef[2] - ctx.camera.eye_ecef[2]) as f32,
        ];
        // Camera right and up in ECEF are rows 0 and 1 of column-major `view_rot`.
        let vr = ctx.camera.view_rot;
        let cam_right = [vr[0][0], vr[1][0], vr[2][0]];
        let cam_up = [vr[0][1], vr[1][1], vr[2][1]];
        let sun_elev = ctx.camera.sun_dir[0] * self.anchor_up[0]
            + ctx.camera.sun_dir[1] * self.anchor_up[1]
            + ctx.camera.sun_dir[2] * self.anchor_up[2];
        let sky_horizon = match ctx.camera.background {
            strata_render::scene3d::Background3D::VerticalGradient { bottom, .. } => {
                [bottom.r(), bottom.g(), bottom.b()]
            }
            strata_render::scene3d::Background3D::Solid(c) => [c.r(), c.g(), c.b()],
            strata_render::scene3d::Background3D::Transparent => [0.56, 0.72, 0.86],
        };

        let inv_vp = invert_mat4_f64(ctx.camera.view_proj_rte);
        let ub = &mut self.render_uniform_bytes;
        ub.clear();
        push_mat4(ub, ctx.camera.view_proj_rte);
        push_mat4(ub, inv_vp);
        push_vec4(
            ub,
            [
                anchor_rel[0],
                anchor_rel[1],
                anchor_rel[2],
                if ctx.scene_depth_view.is_some() {
                    1.0
                } else {
                    0.0
                },
            ],
        );
        push_vec4(
            ub,
            [
                cam_right[0],
                cam_right[1],
                cam_right[2],
                ctx.camera.weather_haze.clamp(0.0, 1.0),
            ],
        );
        push_vec4(
            ub,
            [
                cam_up[0],
                cam_up[1],
                cam_up[2],
                (1.0 - input.map_2d_morph * 4.0).clamp(0.0, 1.0),
            ],
        );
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
                0.0,
            ],
        );
        push_vec4(
            ub,
            [
                ctx.camera.ambient_color[0],
                ctx.camera.ambient_color[1],
                ctx.camera.ambient_color[2],
                0.0,
            ],
        );
        push_vec4(ub, [sky_horizon[0], sky_horizon[1], sky_horizon[2], 0.0]);
        push_vec4(
            ub,
            [
                ctx.viewport_size[0],
                ctx.viewport_size[1],
                ctx.target_size[0] as f32,
                ctx.target_size[1] as f32,
            ],
        );

        let ubuf = self.render_uniform_buf.as_ref().unwrap();
        ctx.queue.write_buffer(ubuf, 0, ub);

        let depth_view = ctx
            .scene_depth_view
            .unwrap_or(&self.fallback_depth_tex.as_ref().unwrap().1);
        let rbg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("strata_earth_cliff_splash_rbg"),
            layout: self.render_bgl.as_ref().unwrap(),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ubuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: pool.particles_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: pool.live_indices_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(depth_view),
                },
            ],
        });

        pass.set_pipeline(self.render_pipeline.as_ref().unwrap());
        pass.set_bind_group(0, &rbg, &[]);
        pass.draw_indirect(&pool.indirect_buf, 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ocean::CliffSplashEmitter;
    use std::sync::Mutex;
    use strata_render::gpu_ext::GpuSceneExtension;
    use strata_render::scene3d::{
        RetainedCameraUniforms, RetainedScene3D, RetainedTerrainFrame, Scene3D,
    };
    use strata_render::Wgpu3DRenderer;

    struct StandaloneSplashExt {
        pass: GpuCliffSplashPass,
        input: CliffSplashFrameInput,
    }

    impl GpuSceneExtension for StandaloneSplashExt {
        fn encode_compute(
            &mut self,
            ctx: &GpuExtensionFrameCtx<'_>,
            encoder: &mut wgpu::CommandEncoder,
        ) {
            self.pass.encode_compute(ctx, encoder, &self.input);
        }

        fn render_transparent(
            &mut self,
            ctx: &GpuExtensionFrameCtx<'_>,
            pass: &mut wgpu::RenderPass<'_>,
        ) {
            self.pass.render_transparent(ctx, pass, &self.input);
        }

        fn is_animating(&self) -> bool {
            true
        }
    }

    #[test]
    fn headless_gpu_cliff_splashes_compile_simulate_and_indirect_draw() {
        let Ok(mut renderer) = Wgpu3DRenderer::new_headless(wgpu::TextureFormat::Bgra8Unorm) else {
            return;
        };
        let lat = 37.826;
        let lon = -122.525;
        let ecef = geodetic_to_ecef(Geodetic::new(lat, lon, 0.0));
        let eye = geodetic_to_ecef(Geodetic::new(lat, lon - 0.002, 120.0));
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

        let relief = Arc::new(CoastalReliefSnapshot {
            revision: 7,
            resolution: 4,
            center_geo: (lat, lon),
            half_span_m: 1024.0,
            relief_rgba8: Arc::new(vec![0u8; 64]),
            cliff_emitters: Arc::new(vec![CliffSplashEmitter {
                lat_deg: lat,
                lon_deg: lon,
                ecef_pos: [ecef.x, ecef.y, ecef.z],
                seaward_en: [-1.0, 0.0],
                steepness: 0.95,
                cliff_height_m: 65.0,
                wave_exposure: 0.92,
                phase_seed: 0.25,
            }]),
        });

        let ext = Arc::new(Mutex::new(StandaloneSplashExt {
            pass: GpuCliffSplashPass::new(),
            input: CliffSplashFrameInput {
                enabled: true,
                elevation_enabled: true,
                quality: EarthQualityPreset::Low,
                wind_speed_mps: 12.0,
                wind_angle_deg: 250.0,
                sim_time_s: 1.5,
                map_2d_morph: 0.0,
                relief: Some(relief),
            },
        }));
        retained.attach_gpu_extension(ext.clone());
        let s3d = Scene3D::new().with_retained_handle(retained);
        let rgba = renderer
            .render_offscreen(&s3d, 32, 32, true, true)
            .expect("cliff splash compute + indirect draw must execute cleanly");
        assert_eq!(rgba.len(), 32 * 32 * 4);
        assert_eq!(ext.lock().unwrap().pass.active_emitter_count(), 1);
    }
}
