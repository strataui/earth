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
