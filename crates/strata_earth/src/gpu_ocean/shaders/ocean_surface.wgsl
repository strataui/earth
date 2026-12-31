
const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;

struct OceanRenderUniforms {
    view_proj_rte: mat4x4<f32>,
    inv_view_proj_rte: mat4x4<f32>,
    // xyz = origin_ecef - eye_ecef (RTE!), w = mesh_scale (power of 2)
    origin_rel_scale: vec4<f32>,
    // xyz = basis_east, w = inv_rn (1.0 / R_N(lat))
    basis_east_inv_rn: vec4<f32>,
    // xyz = basis_north, w = flat_blend (0 = WGS84 ellipsoid, 1 = 2.5D plane)
    basis_north_flat: vec4<f32>,
    // xyz = basis_up, w = map_2d_morph (0..1)
    basis_up_map2d: vec4<f32>,
    // xy = f64-wrapped cascade 0 UV origin [0..1), zw = cascade 1 UV origin [0..1)
    uv_origin_01: vec4<f32>,
    // xy = f64-wrapped cascade 2 UV origin [0..1), z = inv_east_scale, w = inv_north_scale
    uv_origin_2_scale: vec4<f32>,
    // x = time_s, y = num_cascades, z = inv_rm (1.0 / R_M(lat)), w = eye_alt_m
    time_casc_curv: vec4<f32>,
    // xyz = sun_dir, w = sun_elev
    sun_dir_elev: vec4<f32>,
    // rgb = sun_color, w = glint_intensity
    sun_color_glint: vec4<f32>,
    // rgb = ambient_color, w = opacity
    ambient_opacity: vec4<f32>,
    // rgb = sky_top, w = alt_fade
    sky_top_fade: vec4<f32>,
    // rgb = sky_bottom, w = wave_strength
    sky_bottom_strength: vec4<f32>,
    // xy = viewport_size_px, zw = target_size_px
    viewport_target: vec4<f32>,
    // xy = sdf_center_en_m (relative to clipmap origin), z = sdf_half_span_m, w = has_sdf (0/1)
    sdf_bounds: vec4<f32>,
    // x = shoaling_range_m, y = origin_lat_deg, z = origin_lon_deg, w = has_relief (0/1)
    coast_geo: vec4<f32>,
    // x = L0, y = L1, z = L2, w = wind_speed_mps
    cascade_wind: vec4<f32>,
    // x = wind_dir_e, y = wind_dir_n, z = has_depth_copy (0/1), w = weather_haze
    wind_depth: vec4<f32>,
    // x = has_terrain_mask (0/1), y = coastal_shoaling_on (0/1), z = east_m_per_dlon, w = unused
    mask_flags: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: OceanRenderUniforms;
@group(0) @binding(1) var disp_tex: texture_2d_array<f32>;
@group(0) @binding(2) var slope_tex: texture_2d_array<f32>;
@group(0) @binding(3) var fft_sampler: sampler;
@group(0) @binding(4) var coastal_sdf_tex: texture_2d<f32>;
@group(0) @binding(5) var coastal_relief_tex: texture_2d<f32>;
@group(0) @binding(6) var clamp_sampler: sampler;
@group(0) @binding(7) var land_mask_tex: texture_2d<f32>;
@group(0) @binding(8) var scene_depth_tex: texture_depth_2d;
@group(0) @binding(9) var terrain_water_mask_tex: texture_2d<f32>;

struct VsIn {
    @location(0) local_en: vec2<f32>,
    @location(1) morph_en: vec2<f32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_rel: vec3<f32>,
    @location(1) local_en_m: vec2<f32>,
    @location(2) merc_en_m: vec2<f32>,
    @location(3) surface_up: vec3<f32>,
};

fn hash21(p: vec2<f32>) -> f32 {
    let p3 = fract(vec3<f32>(p.xyx) * 0.1031);
    let d = dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * d);
}

// Strictly periodic value noise (`p` wraps modulo `period`), guaranteeing zero seams when
// f64-wrapped cascade UV origins cross integer boundaries.
fn periodic_noise(p: vec2<f32>, period: f32) -> f32 {
    let i0 = floor(p);
    let f = fract(p);
    let u2 = f * f * (3.0 - 2.0 * f);
    let i0w = i0 - floor(i0 / period) * period;
    let i1 = i0 + vec2<f32>(1.0, 1.0);
    let i1w = i1 - floor(i1 / period) * period;
    let a = hash21(vec2<f32>(i0w.x, i0w.y));
    let b = hash21(vec2<f32>(i1w.x, i0w.y));
    let c = hash21(vec2<f32>(i0w.x, i1w.y));
    let d = hash21(vec2<f32>(i1w.x, i1w.y));
    return mix(mix(a, b, u2.x), mix(c, d, u2.x), u2.y);
}

@vertex
fn vs_main(in: VsIn) -> VsOut {
    let scale = u.origin_rel_scale.w;
    // Apply outer-ring T-junction snap vector so all 11 clipmap rings form a single watertight sheet.
    let en = (in.local_en + in.morph_en) * scale;
    let merc_en = vec2<f32>(en.x * u.uv_origin_2_scale.z, en.y * u.uv_origin_2_scale.w);

    let east = u.basis_east_inv_rn.xyz;
    let north = u.basis_north_flat.xyz;
    let up = u.basis_up_map2d.xyz;
    let inv_rn = u.basis_east_inv_rn.w;
    let inv_rm = u.time_casc_curv.z;
    let flat_t = clamp(u.basis_north_flat.w, 0.0, 1.0);

    // Sample 3-cascade FFT displacement at world-locked conformal Mercator UVs.
    let r2 = dot(en, en);
    let dist_from_origin = sqrt(r2);
    let dist_atten = 1.0 - smoothstep(1400.0, 14000.0, dist_from_origin);

    // Local clipmap vertex spacing (rings span [-16*step .. +16*step], base ring step = 4.0 * scale).
    // Attenuate each FFT cascade when vertex spacing exceeds its Nyquist wavelength so sparse
    // clipmap vertices never alias high-frequency ripples during small camera translations.
    let cheb_en = max(abs(en.x), abs(en.y));
    let vertex_step_m = max(4.0 * scale, cheb_en / 16.0);
    let nyq0 = 1.0 - smoothstep(u.cascade_wind.x * 0.22, u.cascade_wind.x * 0.60, vertex_step_m);
    let nyq1 = 1.0 - smoothstep(u.cascade_wind.y * 0.14, u.cascade_wind.y * 0.38, vertex_step_m);
    let nyq2 = 1.0 - smoothstep(u.cascade_wind.z * 0.12, u.cascade_wind.z * 0.34, vertex_step_m);

    var shore_atten = 1.0;
    if u.sdf_bounds.w > 0.5 && u.sdf_bounds.z > 1.0 {
        let sdf_uv = (en - u.sdf_bounds.xy) / (2.0 * u.sdf_bounds.z) + vec2<f32>(0.5, 0.5);
        let edge_d = min(min(sdf_uv.x, 1.0 - sdf_uv.x), min(sdf_uv.y, 1.0 - sdf_uv.y));
        let sdf_w = smoothstep(0.01, 0.12, edge_d);
        if sdf_w > 0.001 {
            let s = textureSampleLevel(
                coastal_sdf_tex,
                clamp_sampler,
                clamp(sdf_uv, vec2<f32>(0.0), vec2<f32>(1.0)),
                0.0,
            );
            let local_shore = smoothstep(0.0, 0.16, s.g) * smoothstep(0.10, 0.60, s.r);
            shore_atten = mix(1.0, local_shore, sdf_w);
        }
    }

    let uv0 = u.uv_origin_01.xy + merc_en / u.cascade_wind.x;
    let uv1 = u.uv_origin_01.zw + merc_en / u.cascade_wind.y;
    let uv2 = u.uv_origin_2_scale.xy + merc_en / u.cascade_wind.z;

    var disp = vec3<f32>(0.0);
    let n_casc = u.time_casc_curv.y;
    if nyq0 > 0.001 {
        let d0 = textureSampleLevel(disp_tex, fft_sampler, uv0, 0, 0.0);
        disp += d0.xyz * nyq0;
    }
    if n_casc > 1.5 && nyq1 > 0.001 {
        let d1 = textureSampleLevel(disp_tex, fft_sampler, uv1, 1, 0.0);
        disp += d1.xyz * (1.0 - smoothstep(450.0, 2600.0, dist_from_origin)) * nyq1;
    }
    if n_casc > 2.5 && nyq2 > 0.001 {
        let d2 = textureSampleLevel(disp_tex, fft_sampler, uv2, 2, 0.0);
        disp += d2.xyz * (1.0 - smoothstep(90.0, 420.0, dist_from_origin)) * nyq2;
    }
    let env_atten = dist_atten * shore_atten * (1.0 - u.basis_up_map2d.w) * u.sky_top_fade.w;
    disp *= env_atten;

    // Keep ocean troughs strictly above 0.0 m sea-level terrain tiles (zero trough Z-fighting),
    // with tiny centimetre clearance up close for ship waterlines & beaches and gentle far-field
    // clearance over coarse terrain LOD chord sag.
    let trough_lift = 0.36 * env_atten;
    let chord_clear = 0.04 + dist_from_origin * 0.00020 * (1.0 - flat_t * 0.55);
    let wave_up = max(disp.z + trough_lift, 0.0) + chord_clear;

    // Exact 2-term WGS84 principal-radii ellipsoid drop (sub-mm accurate over 65.5 km; eliminates
    // sphere-vs-ellipsoid mismatch and f32 radius^2 cancellation rings).
    let ex = en.x * inv_rn;
    let ny = en.y * inv_rm;
    let u_curv = min(ex * ex + ny * ny, 0.5);
    let curve_drop = -0.5 * (en.x * ex + en.y * ny) * (1.0 + 0.25 * u_curv) * (1.0 - flat_t);
    let local_p = east * (en.x + disp.x) + north * (en.y + disp.y) + up * (curve_drop + wave_up);
    let world_rel = u.origin_rel_scale.xyz + local_p;

    let s_up = normalize(up + (east * ex + north * ny) * (1.0 - flat_t));

    var out: VsOut;
    out.clip_pos = u.view_proj_rte * vec4<f32>(world_rel, 1.0);
    out.world_rel = world_rel;
    out.local_en_m = en;
    out.merc_en_m = merc_en;
    out.surface_up = s_up;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let view_vec = -in.world_rel;
    let cam_dist_m = max(length(view_vec), 0.1);
    let V = view_vec / cam_dist_m;
    let east = u.basis_east_inv_rn.xyz;
    let north = u.basis_north_flat.xyz;
    let up = normalize(in.surface_up);

    // 1. Smooth feathered coastal SDF lookup (distance-to-shore, shore direction, cliff relief).
    var sdf_weight = 0.0;
    var sdf_water = 1.0;
    var dist_shore_m = 2000.0;
    var toward_land = vec2<f32>(0.0, 0.0);
    var cliff_steepness = 0.0;
    var cliff_height_norm = 0.0;
    var wave_exposure = 0.5;
    if u.sdf_bounds.w > 0.5 && u.sdf_bounds.z > 1.0 {
        let sdf_uv = (in.local_en_m - u.sdf_bounds.xy) / (2.0 * u.sdf_bounds.z) + vec2<f32>(0.5, 0.5);
        let edge_d = min(min(sdf_uv.x, 1.0 - sdf_uv.x), min(sdf_uv.y, 1.0 - sdf_uv.y));
        sdf_weight = smoothstep(0.02, 0.14, edge_d);
        if sdf_weight > 0.001 {
            let suv = clamp(sdf_uv, vec2<f32>(0.0), vec2<f32>(1.0));
            let sdf = textureSampleLevel(coastal_sdf_tex, clamp_sampler, suv, 0.0);
            sdf_water = sdf.r;
            dist_shore_m = mix(2000.0, sdf.g * u.coast_geo.x, sdf_weight);
            toward_land = (sdf.ba * 2.0 - vec2<f32>(1.0, 1.0)) * sdf_weight;
            if u.coast_geo.w > 0.5 {
                let rel = textureSampleLevel(coastal_relief_tex, clamp_sampler, suv, 0.0);
                cliff_steepness = rel.r * sdf_weight;
                cliff_height_norm = rel.g * sdf_weight;
                wave_exposure = mix(0.5, rel.b, sdf_weight);
            }
        }
    }

    // 2. Full-horizon pixel-accurate land/water masking from native terrain imagery pass
    //    (zero 1 km SDF square cutoffs; graceful fallback to global land_mask + SDF when no terrain).
    var water_mask = 1.0;
    if u.mask_flags.x > 0.5 {
        let screen_uv = clamp(
            in.clip_pos.xy / max(u.viewport_target.zw, vec2<f32>(1.0)),
            vec2<f32>(0.0),
            vec2<f32>(1.0),
        );
        water_mask = textureSampleLevel(terrain_water_mask_tex, clamp_sampler, screen_uv, 0.0).r;
    } else {
        let lat_deg = clamp(u.coast_geo.y + (in.local_en_m.y / 111320.0), -89.5, 89.5);
        let east_cos = max(u.mask_flags.z, 0.15);
        let lon_deg = u.coast_geo.z + (in.local_en_m.x / (111320.0 * east_cos));
        let lm_u = fract((lon_deg + 180.0) / 360.0);
        let lm_v = clamp((90.0 - lat_deg) / 180.0, 0.001, 0.999);
        let global_land = textureSampleLevel(land_mask_tex, clamp_sampler, vec2<f32>(lm_u, lm_v), 0.0).r;
        let global_water = 1.0 - smoothstep(0.18, 0.68, global_land);
        water_mask = mix(global_water, sdf_water, sdf_weight);
    }

    // 3. World-locked multi-cascade FFT normals + Toksvig/LEAN filtered roughness (zero far shimmer!).
    //    Sampled before discard to preserve exact quad derivatives for hardware mip selection.
    let n_casc = u.time_casc_curv.y;
    let uv0 = u.uv_origin_01.xy + in.merc_en_m / u.cascade_wind.x;
    let uv1 = u.uv_origin_01.zw + in.merc_en_m / u.cascade_wind.y;
    let uv2 = u.uv_origin_2_scale.xy + in.merc_en_m / u.cascade_wind.z;

    let s0 = textureSample(slope_tex, fft_sampler, uv0, 0);
    let d0 = textureSampleLevel(disp_tex, fft_sampler, uv0, 0, 0.0);
    var slope = s0.xy;
    var slope_sq = s0.zw;
    var foam_jac = d0.w;
    var px_wave_h = d0.z;

    if n_casc > 1.5 {
        let s1 = textureSample(slope_tex, fft_sampler, uv1, 1);
        let d1 = textureSampleLevel(disp_tex, fft_sampler, uv1, 1, 0.0);
        let w1 = 1.0 - smoothstep(1500.0, 9000.0, cam_dist_m);
        slope += s1.xy * w1;
        slope_sq += s1.zw * w1;
        foam_jac = max(foam_jac, d1.w * w1 * 0.85);
        px_wave_h += d1.z * w1;
    }
    if n_casc > 2.5 {
        let s2 = textureSample(slope_tex, fft_sampler, uv2, 2);
        let d2 = textureSampleLevel(disp_tex, fft_sampler, uv2, 2, 0.0);
        let w2 = 1.0 - smoothstep(220.0, 1600.0, cam_dist_m);
        slope += s2.xy * w2;
        slope_sq += s2.zw * w2;
        foam_jac = max(foam_jac, d2.w * w2 * 0.65);
        px_wave_h += d2.z * w2;
    }

    if water_mask < 0.02 {
        discard;
    }

    let detail_fade = 1.0 - smoothstep(6000.0, 42000.0, cam_dist_m);
    let shore_calm = mix(1.0, smoothstep(0.0, 26.0, dist_shore_m) * 0.8 + 0.2, sdf_weight);
    slope *= detail_fade * shore_calm;
    px_wave_h *= detail_fade * shore_calm * (1.0 - u.basis_up_map2d.w) * u.sky_top_fade.w;

    let N = normalize(up - east * slope.x - north * slope.y);
    // LEAN/Toksvig variance: var = E[s^2] - E[s]^2 -> broadens GGX lobe automatically with distance.
    let slope_var = max(vec2<f32>(0.0), slope_sq - slope * slope);
    let var_scalar = clamp(slope_var.x + slope_var.y, 0.0, 0.85);
    let roughness = clamp(sqrt(0.045 * 0.045 + var_scalar * 0.35), 0.045, 0.68);

    // 4. Physical lighting: Beer-Lambert absorption, Schlick Fresnel, sky reflection, SSS, GGX glitter.
    let L = normalize(u.sun_dir_elev.xyz);
    let sun_vis = smoothstep(-0.04, 0.14, u.sun_dir_elev.w);
    let sun_col = u.sun_color_glint.rgb * sun_vis;
    let amb_col = u.ambient_opacity.rgb;

    let ndotv = max(dot(N, V), 0.001);
    let ndotl = max(dot(N, L), 0.0);
    let fresnel = clamp(0.02 + 0.98 * pow(1.0 - ndotv, 5.0), 0.02, 0.98);

    // Beer-Lambert shallow turquoise -> deep pelagic sapphire color ramp driven smoothly by coastal
    // shore distance (open ocean always renders deep sapphire rather than flat-terrain depth).
    let eff_depth = mix(48.0, clamp(dist_shore_m * 0.28 + 1.2, 1.0, 48.0), sdf_weight);
    let absorb = exp(-eff_depth * vec3<f32>(0.42, 0.14, 0.06));
    let deep_col = vec3<f32>(0.012, 0.048, 0.095);
    let shallow_col = vec3<f32>(0.045, 0.28, 0.31);
    let water_body = mix(deep_col, shallow_col, clamp(absorb.g, 0.0, 1.0));

    // Subsurface turquoise glow through thin sunlit wave crests (world-locked per-pixel height).
    let back_dot = pow(clamp(dot(V, -L + N * 0.35), 0.0, 1.0), 3.0);
    let crest_h = clamp((px_wave_h + 0.2) * 0.45, 0.0, 1.0);
    let sss = vec3<f32>(0.05, 0.38, 0.36) * back_dot * (0.25 + 0.75 * crest_h) * sun_col;

    // Analytical sky reflection along reflected ray R.
    let R = reflect(-V, N);
    let r_elev = clamp(dot(R, up), 0.0, 1.0);
    let sky_refl = mix(u.sky_bottom_strength.rgb, u.sky_top_fade.rgb, pow(r_elev, 0.55));

    // GGX specular sun glitter (energy-conserving with Toksvig-filtered roughness).
    let H = normalize(L + V);
    let ndoth = max(dot(N, H), 0.0);
    let a = roughness * roughness;
    let a2 = a * a;
    let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    let d_ggx = a2 / max(PI * denom * denom, 1e-5);
    let spec_sun = sun_col * (d_ggx * fresnel * ndotl * u.sun_color_glint.w * 0.45);

    var color = mix(water_body * (amb_col + sun_col * (0.22 + 0.78 * ndotl)) + sss, sky_refl, fresnel) + spec_sun;

    // 5. World-locked, zero-aliasing coastal surf & sea-cliff whitewater boil (strictly periodic in
    //    cascade UVs so curved shorelines never alias into static noise!).
    var foam_total = foam_jac * smoothstep(4.0, 18.0, u.cascade_wind.w) * 0.68;

    if u.mask_flags.y > 0.5 && sdf_weight > 0.01 {
        let surf_fade_dist = 1.0 - smoothstep(2500.0, 14000.0, cam_dist_m);
        if surf_fade_dist > 0.005 {
            let fine_vis = 1.0 - smoothstep(280.0, 2200.0, cam_dist_m);
            let n_coarse = periodic_noise(uv0 * 16.0, 16.0);
            let n_med = periodic_noise(uv1 * 8.0, 8.0);
            let n_fine = periodic_noise(uv2 * 4.0, 4.0);

            let t_s = u.time_casc_curv.x;
            let t_len = length(toward_land);
            // Damp breaking rollers inside tight sheltered coves/creeks where opposing shores cancel.
            let open_coast_w = smoothstep(0.30, 0.80, t_len);
            let swell_speed = clamp(2.8 + u.cascade_wind.w * 0.20, 2.5, 6.5);
            let wave_len = clamp(28.0 + u.cascade_wind.w * 1.6, 26.0, 56.0);

            // Smooth organic distance warp breaks up rigid topographic shoreline outlines.
            let warped_dist = dist_shore_m + (n_coarse - 0.5) * 18.0 + (n_med - 0.5) * 6.0;
            let roller_phase = (warped_dist / wave_len) * TAU + t_s * (swell_speed / wave_len) * TAU;

            let beach_w = (1.0 - smoothstep(0.22, 0.48, cliff_steepness)) * open_coast_w;
            let surf_zone = smoothstep(2.0, 12.0, dist_shore_m)
                * (1.0 - smoothstep(18.0, 76.0, dist_shore_m));
            let foam_grain = smoothstep(0.26, 0.84, n_med * 0.62 + n_fine * 0.38 * fine_vis + 0.14);
            let roller = pow(0.5 + 0.5 * sin(roller_phase), 4.0) * surf_zone * foam_grain;
            let swash = (1.0 - smoothstep(0.0, 10.0, dist_shore_m))
                * smoothstep(0.18, 0.86, n_coarse * 0.65 + n_med * 0.35)
                * 0.52;
            let beach_foam = clamp((roller * 0.68 + swash) * beach_w * sdf_weight * surf_fade_dist, 0.0, 0.85);

            // Steep sea-cliff whitewater boil (`cliff_steepness >= 0.35`, heightmap-driven).
            let cliff_w = smoothstep(0.25, 0.55, cliff_steepness);
            let surge_pulse = 0.55 + 0.45 * pow(0.5 + 0.5 * sin(t_s * 1.15 + n_coarse * TAU), 2.0);
            let boil_zone = 1.0 - smoothstep(0.0, 38.0 + 32.0 * cliff_height_norm, dist_shore_m);
            let cliff_boil = cliff_w * boil_zone * surge_pulse
                * (0.45 + 0.55 * n_med)
                * (0.6 + 0.4 * wave_exposure)
                * sdf_weight
                * surf_fade_dist;

            foam_total = max(foam_total, max(beach_foam, cliff_boil * 0.95));
        }
    }

    let foam_lit = vec3<f32>(0.93, 0.96, 0.98) * (amb_col + sun_col * (0.35 + 0.65 * max(dot(up, L), 0.0)));
    color = mix(color, foam_lit, clamp(foam_total, 0.0, 0.94));

    // Aerial perspective haze matching the planetary horizon.
    let haze_t = clamp(1.0 - exp(-cam_dist_m * (0.000018 + u.wind_depth.w * 0.00005)), 0.0, 0.72);
    color = mix(color, u.sky_bottom_strength.rgb, haze_t);

    // Smooth anti-aliased shoreline feathering without punching holes over flat 0.0 m open sea.
    let mask_alpha = smoothstep(0.02, 0.36, water_mask);
    let alpha = clamp(mask_alpha * u.ambient_opacity.w * u.sky_top_fade.w, 0.0, 1.0);
    if alpha < 0.01 {
        discard;
    }
    return vec4<f32>(color, alpha);
}
