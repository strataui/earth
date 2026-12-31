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
