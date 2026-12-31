use crate::json::Json;

pub(super) fn j_field<'a>(obj: &'a [(String, Json)], key: &str) -> Option<&'a Json> {
    obj.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

pub(super) fn j_usize(val: Option<&Json>) -> Option<usize> {
    match val? {
        Json::Number(n) if *n >= 0.0 => Some(*n as usize),
        _ => None,
    }
}

pub(super) fn j_f32(val: Option<&Json>) -> Option<f32> {
    match val? {
        Json::Number(n) if n.is_finite() => Some(*n as f32),
        _ => None,
    }
}

pub(super) fn j_str(val: Option<&Json>) -> Option<&str> {
    match val? {
        Json::String(s) => Some(s.as_str()),
        _ => None,
    }
}

pub(super) fn j_f32_array<const N: usize>(val: Option<&Json>) -> Option<[f32; N]> {
    let Json::Array(arr) = val? else {
        return None;
    };
    if arr.len() < N {
        return None;
    }
    let mut out = [0.0f32; N];
    for i in 0..N {
        out[i] = j_f32(arr.get(i))?;
    }
    Some(out)
}

pub(super) const MAT4_IDENTITY: [f32; 16] = [
    1.0, 0.0, 0.0, 0.0, // col 0
    0.0, 1.0, 0.0, 0.0, // col 1
    0.0, 0.0, 1.0, 0.0, // col 2
    0.0, 0.0, 0.0, 1.0, // col 3
];

pub(super) fn mat4_mul(a: [f32; 16], b: [f32; 16]) -> [f32; 16] {
    let mut out = [0.0f32; 16];
    for c in 0..4 {
        for r in 0..4 {
            out[c * 4 + r] = a[r] * b[c * 4]
                + a[4 + r] * b[c * 4 + 1]
                + a[8 + r] * b[c * 4 + 2]
                + a[12 + r] * b[c * 4 + 3];
        }
    }
    out
}

pub(super) fn mat4_from_trs(t: [f32; 3], q: [f32; 4], s: [f32; 3]) -> [f32; 16] {
    let (qx, qy, qz, qw) = {
        let len = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
        if len > 1e-8 {
            (q[0] / len, q[1] / len, q[2] / len, q[3] / len)
        } else {
            (0.0, 0.0, 0.0, 1.0)
        }
    };
    let xx = qx * qx;
    let yy = qy * qy;
    let zz = qz * qz;
    let xy = qx * qy;
    let xz = qx * qz;
    let yz = qy * qz;
    let wx = qw * qx;
    let wy = qw * qy;
    let wz = qw * qz;

    let r00 = (1.0 - 2.0 * (yy + zz)) * s[0];
    let r10 = (2.0 * (xy + wz)) * s[0];
    let r20 = (2.0 * (xz - wy)) * s[0];

    let r01 = (2.0 * (xy - wz)) * s[1];
    let r11 = (1.0 - 2.0 * (xx + zz)) * s[1];
    let r21 = (2.0 * (yz + wx)) * s[1];

    let r02 = (2.0 * (xz + wy)) * s[2];
    let r12 = (2.0 * (yz - wx)) * s[2];
    let r22 = (1.0 - 2.0 * (xx + yy)) * s[2];

    [
        r00, r10, r20, 0.0, r01, r11, r21, 0.0, r02, r12, r22, 0.0, t[0], t[1], t[2], 1.0,
    ]
}

pub(super) fn parse_node_local_matrix(node_obj: &[(String, Json)]) -> [f32; 16] {
    if let Some(m) = j_f32_array::<16>(j_field(node_obj, "matrix")) {
        return m;
    }
    let t = j_f32_array::<3>(j_field(node_obj, "translation")).unwrap_or([0.0, 0.0, 0.0]);
    let r = j_f32_array::<4>(j_field(node_obj, "rotation")).unwrap_or([0.0, 0.0, 0.0, 1.0]);
    let s = j_f32_array::<3>(j_field(node_obj, "scale")).unwrap_or([1.0, 1.0, 1.0]);
    mat4_from_trs(t, r, s)
}

#[inline]
pub(super) fn transform_point_gltf_to_enu(m: &[f32; 16], p: [f32; 3]) -> [f32; 3] {
    let gx = m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12];
    let gy = m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13];
    let gz = m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14];
    // glTF (+X right, +Y up, -Z forward) -> ENU (+X East, +Y North, +Z Up)
    [gx, -gz, gy]
}

#[inline]
pub(super) fn transform_normal_gltf_to_enu(m: &[f32; 16], n: [f32; 3]) -> [f32; 3] {
    let c0 = [m[0], m[1], m[2]];
    let c1 = [m[4], m[5], m[6]];
    let c2 = [m[8], m[9], m[10]];
    let cross = |a: [f32; 3], b: [f32; 3]| -> [f32; 3] {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let adj0 = cross(c1, c2);
    let adj1 = cross(c2, c0);
    let adj2 = cross(c0, c1);
    let mut gx = adj0[0] * n[0] + adj1[0] * n[1] + adj2[0] * n[2];
    let mut gy = adj0[1] * n[0] + adj1[1] * n[1] + adj2[1] * n[2];
    let mut gz = adj0[2] * n[0] + adj1[2] * n[1] + adj2[2] * n[2];
    let len2 = gx * gx + gy * gy + gz * gz;
    if len2 < 1e-12 {
        gx = c0[0] * n[0] + c1[0] * n[1] + c2[0] * n[2];
        gy = c0[1] * n[0] + c1[1] * n[1] + c2[1] * n[2];
        gz = c0[2] * n[0] + c1[2] * n[1] + c2[2] * n[2];
    }
    let ex = gx;
    let ey = -gz;
    let ez = gy;
    let len = (ex * ex + ey * ey + ez * ez).sqrt();
    if len > 1e-6 {
        [ex / len, ey / len, ez / len]
    } else {
        [0.0, 0.0, 1.0]
    }
}

pub(super) fn decode_base64_bytes(b64: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(b64.len() * 3 / 4);
    let mut buf = 0u32;
    let mut bits = 0u32;
    for byte in b64.bytes() {
        let val = match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => break,
            b' ' | b'\n' | b'\r' | b'\t' => continue,
            _ => return None,
        };
        buf = (buf << 6) | (val as u32);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    Some(out)
}

#[derive(Clone)]
pub(super) struct ParsedGlbMaterial {
    pub(super) base_color_factor: [f32; 4],
    pub(super) metallic_factor: f32,
    pub(super) roughness_factor: f32,
    pub(super) emissive_factor: [f32; 3],
    pub(super) base_color_tex_idx: Option<usize>,
}

impl Default for ParsedGlbMaterial {
    fn default() -> Self {
        Self {
            base_color_factor: [1.0, 1.0, 1.0, 1.0],
            metallic_factor: 0.15,
            roughness_factor: 0.45,
            emissive_factor: [0.0, 0.0, 0.0],
            base_color_tex_idx: None,
        }
    }
}
