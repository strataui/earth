
const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;
const GRAVITY: f32 = 9.81;

struct FftParams {
    // x = N (128 or 256), y = log2(N), z = num_cascades (2 or 3), w = wind_blend (0..1)
    dims: vec4<u32>,
    // x = wind_speed_mps, y = wind_dir_e, z = wind_dir_n, w = time_s
    wind_time: vec4<f32>,
    // x = dt_s, y = choppiness, z = wave_strength, w = foam_decay
    sim_params: vec4<f32>,
    // Patch lengths L0, L1, L2 in metres (w unused)
    patch_lengths: vec4<f32>,
    // Cutoff min/max k per cascade: (k_min0, k_max0, k_min1, k_max1)
    cutoffs_01: vec4<f32>,
    // (k_min2, k_max2, copy_to_prev, wind_blend_f32)
    cutoffs_2: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: FftParams;
@group(0) @binding(1) var<storage, read_write> h0_prev: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> h0_target: array<vec4<f32>>;
// Each cascade holds 2 vec4 complex-pair channels (packing all 8 real spatial fields):
//   channel 0: (eta + i*dx, dy + i*sx)
//   channel 1: (sy + i*dxx, dyy + i*dxy)
@group(0) @binding(3) var<storage, read_write> fft_buf_a: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> fft_buf_b: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> foam_history: array<f32>;
@group(0) @binding(6) var disp_tex: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(7) var slope_mip0: texture_storage_2d_array<rgba16float, write>;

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

fn gauss_pair(x: u32, y: u32, cascade: u32) -> vec2<f32> {
    let base = x * 1973u + y * 9277u + cascade * 26699u + 911u;
    let u1 = max(rand01(base), 1e-6);
    let u2 = rand01(base + 17u);
    let r = sqrt(-2.0 * log(u1));
    let a = TAU * u2;
    return vec2<f32>(r * cos(a), r * sin(a));
}

fn patch_len_for(cascade: u32) -> f32 {
    if cascade == 0u {
        return params.patch_lengths.x;
    } else if cascade == 1u {
        return params.patch_lengths.y;
    }
    return params.patch_lengths.z;
}

fn k_limits_for(cascade: u32) -> vec2<f32> {
    if cascade == 0u {
        return params.cutoffs_01.xy;
    } else if cascade == 1u {
        return params.cutoffs_01.zw;
    }
    return params.cutoffs_2.xy;
}

fn dispersion(k: f32) -> f32 {
    let km = 370.0;
    return sqrt(GRAVITY * k * (1.0 + (k / km) * (k / km)));
}

fn dispersion_deriv(k: f32) -> f32 {
    let km = 370.0;
    let km2 = km * km;
    let w = dispersion(k);
    return (GRAVITY * (1.0 + 3.0 * (k * k) / km2)) / max(2.0 * w, 1e-4);
}

// JONSWAP + TMA finite-depth attenuation + Hasselmann directional spreading.
fn jonswap_tma_spectrum(k_vec: vec2<f32>, cascade: u32) -> f32 {
    let k = length(k_vec);
    let lim = k_limits_for(cascade);
    if k < lim.x || k > lim.y || k < 1e-5 {
        return 0.0;
    }

    let u10 = clamp(params.wind_time.x, 1.0, 42.0);
    let fetch = 180000.0;
    let alpha = 0.076 * pow((u10 * u10) / (fetch * GRAVITY), 0.22);
    let omega_p = 22.0 * pow((GRAVITY * GRAVITY) / (u10 * fetch), 0.3333333);
    let omega = dispersion(k);
    let sigma = select(0.09, 0.07, omega <= omega_p);
    let r = exp(-((omega - omega_p) * (omega - omega_p)) / max(2.0 * sigma * sigma * omega_p * omega_p, 1e-6));
    let gamma_pow = pow(3.3, r);
    let s_pm = (alpha * GRAVITY * GRAVITY) / pow(max(omega, 0.05), 5.0)
        * exp(-1.25 * pow(omega_p / max(omega, 0.05), 4.0));
    let s_jonswap = s_pm * gamma_pow;

    // TMA depth factor (deep shelf ~80 m open water).
    let depth = 80.0;
    let wh = clamp(omega * sqrt(depth / GRAVITY), 0.0, 2.5);
    var phi_tma = 1.0;
    if wh < 1.0 {
        phi_tma = 0.5 * wh * wh;
    } else if wh < 2.0 {
        let t = 2.0 - wh;
        phi_tma = 1.0 - 0.5 * t * t;
    }

    // Hasselmann directional spreading.
    let wind_dir = normalize(params.wind_time.yz + vec2<f32>(1e-5, 0.0));
    let k_dir = k_vec / k;
    let cos_theta = clamp(dot(k_dir, wind_dir), -1.0, 1.0);
    let half_cos = clamp(0.5 * (cos_theta + 1.0), 0.0, 1.0);
    let spread_s = mix(2.0, 8.0, clamp(omega_p / max(omega, 0.1), 0.0, 1.0));
    let dir_factor = (0.18 + 0.82 * pow(half_cos, spread_s)) / PI;
    // Slight swell back-reflection suppression for realistic windward asymmetry.
    let swell_bias = select(0.35, 1.0, cos_theta >= 0.0);

    let d_omega_dk = dispersion_deriv(k);
    let spec_2d = s_jonswap * phi_tma * dir_factor * swell_bias * d_omega_dk / max(k, 1e-4);
    // Smooth band-edge cosine taper so adjacent cascades stitch seamlessly with zero ringing.
    let lo_fade = smoothstep(lim.x, lim.x * 1.25, k);
    let hi_fade = 1.0 - smoothstep(lim.y * 0.80, lim.y, k);
    return max(spec_2d * lo_fade * hi_fade, 0.0);
}

fn c_mul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

fn c_mul4(v: vec4<f32>, w: vec2<f32>) -> vec4<f32> {
    return vec4<f32>(c_mul(v.xy, w), c_mul(v.zw, w));
}

@compute @workgroup_size(16, 16, 1)
fn cs_init_spectrum(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params.dims.x;
    if gid.x >= n || gid.y >= n || gid.z >= params.dims.z {
        return;
    }
    let c = gid.z;
    let len_m = patch_len_for(c);
    let dk = TAU / len_m;
    let half_n = i32(n / 2u);
    let kx_i = select(i32(gid.x), i32(gid.x) - i32(n), i32(gid.x) >= half_n);
    let ky_i = select(i32(gid.y), i32(gid.y) - i32(n), i32(gid.y) >= half_n);
    let k_vec = vec2<f32>(f32(kx_i), f32(ky_i)) * dk;

    let s_pos = jonswap_tma_spectrum(k_vec, c);
    let s_neg = jonswap_tma_spectrum(-k_vec, c);
    let amp_pos = sqrt(0.5 * s_pos * dk * dk) * params.sim_params.z;
    let amp_neg = sqrt(0.5 * s_neg * dk * dk) * params.sim_params.z;

    let g_pos = gauss_pair(gid.x, gid.y, c);
    let mx = (n - gid.x) % n;
    let my = (n - gid.y) % n;
    let g_neg = gauss_pair(mx, my, c);

    let h0 = g_pos * amp_pos;
    // Conjugate of H0(-k)
    let h0_conj = vec2<f32>(g_neg.x * amp_neg, -g_neg.y * amp_neg);
    let idx = c * n * n + gid.y * n + gid.x;
    let packed = vec4<f32>(h0, h0_conj);
    if params.cutoffs_2.z > 0.5 {
        h0_prev[idx] = packed;
    } else {
        h0_prev[idx] = h0_target[idx];
    }
    h0_target[idx] = packed;
}

@compute @workgroup_size(16, 16, 1)
fn cs_time_evolve(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params.dims.x;
    if gid.x >= n || gid.y >= n || gid.z >= params.dims.z {
        return;
    }
    let c = gid.z;
    let len_m = patch_len_for(c);
    let dk = TAU / len_m;
    let half_n = i32(n / 2u);
    let kx_i = select(i32(gid.x), i32(gid.x) - i32(n), i32(gid.x) >= half_n);
    let ky_i = select(i32(gid.y), i32(gid.y) - i32(n), i32(gid.y) >= half_n);
    let k_vec = vec2<f32>(f32(kx_i), f32(ky_i)) * dk;
    let k = length(k_vec);

    let idx = c * n * n + gid.y * n + gid.x;
    let blend = clamp(params.cutoffs_2.w, 0.0, 1.0);
    let h0_packed = mix(h0_prev[idx], h0_target[idx], blend);
    let h0 = h0_packed.xy;
    let h0_conj = h0_packed.zw;

    let omega = dispersion(k);
    let phase = omega * params.wind_time.w;
    let cs = cos(phase);
    let sn = sin(phase);
    let exp_pos = vec2<f32>(cs, sn);
    let exp_neg = vec2<f32>(cs, -sn);

    let h = c_mul(h0, exp_pos) + c_mul(h0_conj, exp_neg);
    let inv_k = select(0.0, 1.0 / k, k > 1e-5);
    let rx = k_vec.x * inv_k;
    let ry = k_vec.y * inv_k;

    // 8 Hermitian-packed spatial fields in 2 vec4 channels:
    //   F + i*G => vec2(F.x - G.y, F.y + G.x)
    // Channel 0: (H + i*Dx, Dy + i*Sx)
    let dx_k = vec2<f32>(rx * h.y, -rx * h.x);
    let dy_k = vec2<f32>(ry * h.y, -ry * h.x);
    let sx_k = vec2<f32>(-k_vec.x * h.y, k_vec.x * h.x);
    let sy_k = vec2<f32>(-k_vec.y * h.y, k_vec.y * h.x);
    let dxx_k = h * (k_vec.x * rx);
    let dyy_k = h * (k_vec.y * ry);
    let dxy_k = h * (k_vec.x * ry);

    let ch0 = vec4<f32>(
        h.x - dx_k.y, h.y + dx_k.x,
        dy_k.x - sx_k.y, dy_k.y + sx_k.x,
    );
    let ch1 = vec4<f32>(
        sy_k.x - dxx_k.y, sy_k.y + dxx_k.x,
        dyy_k.x - dxy_k.y, dyy_k.y + dxy_k.x,
    );

    let stride_ch = n * n;
    let base_ch0 = (c * 2u) * stride_ch + gid.y * n + gid.x;
    let base_ch1 = (c * 2u + 1u) * stride_ch + gid.y * n + gid.x;
    fft_buf_a[base_ch0] = ch0;
    fft_buf_a[base_ch1] = ch1;
}

// 128-point radix-2 Stockham IFFT (1-thread-per-output, 100% warp occupancy, zero bit-reversal).
var<workgroup> smem128_a: array<vec4<f32>, 128>;
var<workgroup> smem128_b: array<vec4<f32>, 128>;

@compute @workgroup_size(128, 1, 1)
fn cs_fft_128_h(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let n = 128u;
    let i = lid.x;
    let row = wid.x;
    let slice = wid.y;
    let base = slice * n * n;
    smem128_a[i] = fft_buf_a[base + row * n + i];
    workgroupBarrier();

    for (var s: u32 = 0u; s < 7u; s = s + 1u) {
        let span = 1u << s;
        let group = i / (2u * span);
        let j = i % span;
        let is_upper = ((i / span) & 1u) != 0u;
        let idx0 = group * span + j;
        let idx1 = idx0 + 64u;
        let angle = TAU * f32(j) / f32(2u * span);
        let w = vec2<f32>(cos(angle), sin(angle));
        if (s & 1u) == 0u {
            let a = smem128_a[idx0];
            let b = c_mul4(smem128_a[idx1], w);
            smem128_b[i] = select(a + b, a - b, is_upper);
        } else {
            let a = smem128_b[idx0];
            let b = c_mul4(smem128_b[idx1], w);
            smem128_a[i] = select(a + b, a - b, is_upper);
        }
        workgroupBarrier();
    }
    // 7 stages (odd) -> final output sits in smem128_b; write transposed for coalesced vertical pass.
    fft_buf_b[base + i * n + row] = smem128_b[i];
}

@compute @workgroup_size(128, 1, 1)
fn cs_fft_128_v(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let n = 128u;
    let i = lid.x;
    let col = wid.x;
    let slice = wid.y;
    let base = slice * n * n;
    smem128_a[i] = fft_buf_b[base + col * n + i];
    workgroupBarrier();

    for (var s: u32 = 0u; s < 7u; s = s + 1u) {
        let span = 1u << s;
        let group = i / (2u * span);
        let j = i % span;
        let is_upper = ((i / span) & 1u) != 0u;
        let idx0 = group * span + j;
        let idx1 = idx0 + 64u;
        let angle = TAU * f32(j) / f32(2u * span);
        let w = vec2<f32>(cos(angle), sin(angle));
        if (s & 1u) == 0u {
            let a = smem128_a[idx0];
            let b = c_mul4(smem128_a[idx1], w);
            smem128_b[i] = select(a + b, a - b, is_upper);
        } else {
            let a = smem128_b[idx0];
            let b = c_mul4(smem128_b[idx1], w);
            smem128_a[i] = select(a + b, a - b, is_upper);
        }
        workgroupBarrier();
    }
    // Write transposed back to (x=col, y=i) -> row-major spatial order!
    fft_buf_a[base + i * n + col] = smem128_b[i];
}

// 256-point radix-2 Stockham IFFT (Ultra quality tier).
var<workgroup> smem256_a: array<vec4<f32>, 256>;
var<workgroup> smem256_b: array<vec4<f32>, 256>;

@compute @workgroup_size(256, 1, 1)
fn cs_fft_256_h(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let n = 256u;
    let i = lid.x;
    let row = wid.x;
    let slice = wid.y;
    let base = slice * n * n;
    smem256_a[i] = fft_buf_a[base + row * n + i];
    workgroupBarrier();

    for (var s: u32 = 0u; s < 8u; s = s + 1u) {
        let span = 1u << s;
        let group = i / (2u * span);
        let j = i % span;
        let is_upper = ((i / span) & 1u) != 0u;
        let idx0 = group * span + j;
        let idx1 = idx0 + 128u;
        let angle = TAU * f32(j) / f32(2u * span);
        let w = vec2<f32>(cos(angle), sin(angle));
        if (s & 1u) == 0u {
            let a = smem256_a[idx0];
            let b = c_mul4(smem256_a[idx1], w);
            smem256_b[i] = select(a + b, a - b, is_upper);
        } else {
            let a = smem256_b[idx0];
            let b = c_mul4(smem256_b[idx1], w);
            smem256_a[i] = select(a + b, a - b, is_upper);
        }
        workgroupBarrier();
    }
    // 8 stages (even) -> final output sits in smem256_a.
    fft_buf_b[base + i * n + row] = smem256_a[i];
}

@compute @workgroup_size(256, 1, 1)
fn cs_fft_256_v(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let n = 256u;
    let i = lid.x;
    let col = wid.x;
    let slice = wid.y;
    let base = slice * n * n;
    smem256_a[i] = fft_buf_b[base + col * n + i];
    workgroupBarrier();

    for (var s: u32 = 0u; s < 8u; s = s + 1u) {
        let span = 1u << s;
        let group = i / (2u * span);
        let j = i % span;
        let is_upper = ((i / span) & 1u) != 0u;
        let idx0 = group * span + j;
        let idx1 = idx0 + 128u;
        let angle = TAU * f32(j) / f32(2u * span);
        let w = vec2<f32>(cos(angle), sin(angle));
        if (s & 1u) == 0u {
            let a = smem256_a[idx0];
            let b = c_mul4(smem256_a[idx1], w);
            smem256_b[i] = select(a + b, a - b, is_upper);
        } else {
            let a = smem256_b[idx0];
            let b = c_mul4(smem256_b[idx1], w);
            smem256_a[i] = select(a + b, a - b, is_upper);
        }
        workgroupBarrier();
    }
    fft_buf_a[base + i * n + col] = smem256_a[i];
}

@compute @workgroup_size(16, 16, 1)
fn cs_pack_and_foam(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params.dims.x;
    if gid.x >= n || gid.y >= n || gid.z >= params.dims.z {
        return;
    }
    let c = gid.z;
    let stride_ch = n * n;
    let ch0 = fft_buf_a[(c * 2u) * stride_ch + gid.y * n + gid.x];
    let ch1 = fft_buf_a[(c * 2u + 1u) * stride_ch + gid.y * n + gid.x];

    let eta = ch0.x;
    let dx = ch0.y;
    let dy = ch0.z;
    let sx = ch0.w;
    let sy = ch1.x;
    let dxx = ch1.y;
    let dyy = ch1.z;
    let dxy = ch1.w;

    let lambda = params.sim_params.y;
    let j_det = (1.0 + lambda * dxx) * (1.0 + lambda * dyy) - (lambda * dxy) * (lambda * dxy);
    let fold_foam = smoothstep(0.62, -0.18, j_det);

    let f_idx = c * stride_ch + gid.y * n + gid.x;
    let prev_f = foam_history[f_idx];
    let decay = exp(-params.sim_params.x * params.sim_params.w);
    let foam = clamp(max(prev_f * decay, fold_foam), 0.0, 1.0);
    foam_history[f_idx] = foam;

    textureStore(
        disp_tex,
        vec2<i32>(i32(gid.x), i32(gid.y)),
        i32(c),
        vec4<f32>(dx * lambda, dy * lambda, eta, foam),
    );
    // Pack LEAN/Toksvig slope moments: (sx, sy, sx^2, sy^2)
    let sx_c = clamp(sx, -2.5, 2.5);
    let sy_c = clamp(sy, -2.5, 2.5);
    textureStore(
        slope_mip0,
        vec2<i32>(i32(gid.x), i32(gid.y)),
        i32(c),
        vec4<f32>(sx_c, sy_c, sx_c * sx_c, sy_c * sy_c),
    );
}
