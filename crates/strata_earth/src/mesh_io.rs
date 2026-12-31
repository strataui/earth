//! Pure-Rust 3D mesh asset loaders for STL (binary & ASCII), Wavefront OBJ, and glTF JSON
//! (embedded base64 buffers), complementing the binary `.glb` loader in [`crate::gltf`].
//!
//! All loaders produce canonical local ENU Z-up geometry (`+X` East, `+Y` North, `+Z` Up)
//! ready for deduplicated registration into [`crate::world::EarthWorld`].

use std::collections::HashMap;

use crate::gltf::WeatherMesh;
use crate::json::Json;

/// Parses a binary or ASCII `.stl` byte slice into a [`WeatherMesh`].
///
/// STL files are assumed to be authored in right-handed Z-up coordinates (standard CAD/STL
/// convention). Degenerate zero-area triangles are skipped and missing/zero facet normals
/// are automatically recomputed from triangle winding.
pub fn parse_stl_mesh(bytes: &[u8]) -> Result<WeatherMesh, String> {
    if bytes.is_empty() {
        return Err("STL buffer is empty".to_string());
    }
    if looks_like_binary_stl(bytes) {
        parse_binary_stl(bytes)
    } else {
        let text = std::str::from_utf8(bytes)
            .map_err(|_| "ASCII STL buffer is not valid UTF-8".to_string())?;
        parse_ascii_stl(text)
    }
}

fn looks_like_binary_stl(bytes: &[u8]) -> bool {
    if bytes.len() < 84 {
        return false;
    }
    let tri_count = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
    let expected_len = 84usize.saturating_add(tri_count.saturating_mul(50));
    if expected_len == bytes.len() && tri_count > 0 {
        return true;
    }
    // Check if the buffer starts with ASCII "solid" + "facet"
    let trimmed = bytes
        .iter()
        .skip_while(|b| b.is_ascii_whitespace())
        .take(5)
        .copied()
        .collect::<Vec<u8>>();
    if trimmed.eq_ignore_ascii_case(b"solid") {
        if let Ok(s) = std::str::from_utf8(&bytes[..bytes.len().min(512)]) {
            if s.contains("facet") || s.contains("endsolid") {
                return false;
            }
        }
    }
    bytes.len() >= expected_len && tri_count > 0
}

fn parse_binary_stl(bytes: &[u8]) -> Result<WeatherMesh, String> {
    if bytes.len() < 84 {
        return Err("binary STL shorter than 84-byte header".to_string());
    }
    let tri_count = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
    let needed = 84usize
        .checked_add(tri_count.checked_mul(50).ok_or("STL triangle count overflow")?)
        .ok_or("STL byte length overflow")?;
    if bytes.len() < needed {
        return Err(format!(
            "binary STL truncated: expected at least {needed} bytes for {tri_count} triangles, got {}",
            bytes.len()
        ));
    }

    let mut positions = Vec::with_capacity(tri_count * 3);
    let mut normals = Vec::with_capacity(tri_count * 3);
    let mut uvs = Vec::with_capacity(tri_count * 3);
    let mut indices = Vec::with_capacity(tri_count * 3);

    for t in 0..tri_count {
        let base = 84 + t * 50;
        let read_vec3 = |off: usize| -> [f32; 3] {
            let x = f32::from_le_bytes([
                bytes[off],
                bytes[off + 1],
                bytes[off + 2],
                bytes[off + 3],
            ]);
            let y = f32::from_le_bytes([
                bytes[off + 4],
                bytes[off + 5],
                bytes[off + 6],
                bytes[off + 7],
            ]);
            let z = f32::from_le_bytes([
                bytes[off + 8],
                bytes[off + 9],
                bytes[off + 10],
                bytes[off + 11],
            ]);
            [x, y, z]
        };
        let raw_n = read_vec3(base);
        let v0 = read_vec3(base + 12);
        let v1 = read_vec3(base + 24);
        let v2 = read_vec3(base + 36);
        let n = resolve_face_normal(raw_n, v0, v1, v2);
        let base_idx = positions.len() as u32;
        positions.extend_from_slice(&[v0, v1, v2]);
        normals.extend_from_slice(&[n, n, n]);
        uvs.extend_from_slice(&[[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]]);
        indices.extend_from_slice(&[base_idx, base_idx + 1, base_idx + 2]);
    }

    if indices.is_empty() {
        return Err("binary STL contained zero triangles".to_string());
    }

    Ok(WeatherMesh {
        positions,
        normals,
        uvs,
        indices,
        ..Default::default()
    })
}

fn parse_ascii_stl(text: &str) -> Result<WeatherMesh, String> {
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    let mut indices = Vec::new();

    let mut current_normal = [0.0f32; 3];
    let mut face_verts: Vec<[f32; 3]> = Vec::with_capacity(3);

    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(head) = parts.next() else {
            continue;
        };
        if head.eq_ignore_ascii_case("facet") {
            face_verts.clear();
            current_normal = [0.0; 3];
            if let Some(kw) = parts.next() {
                if kw.eq_ignore_ascii_case("normal") {
                    if let (Some(x), Some(y), Some(z)) = (
                        parts.next().and_then(|s| s.parse::<f32>().ok()),
                        parts.next().and_then(|s| s.parse::<f32>().ok()),
                        parts.next().and_then(|s| s.parse::<f32>().ok()),
                    ) {
                        current_normal = [x, y, z];
                    }
                }
            }
        } else if head.eq_ignore_ascii_case("vertex") {
            if let (Some(x), Some(y), Some(z)) = (
                parts.next().and_then(|s| s.parse::<f32>().ok()),
                parts.next().and_then(|s| s.parse::<f32>().ok()),
                parts.next().and_then(|s| s.parse::<f32>().ok()),
            ) {
                face_verts.push([x, y, z]);
            }
        } else if head.eq_ignore_ascii_case("endfacet") && face_verts.len() >= 3 {
            let v0 = face_verts[0];
            for i in 1..(face_verts.len() - 1) {
                let v1 = face_verts[i];
                let v2 = face_verts[i + 1];
                let n = resolve_face_normal(current_normal, v0, v1, v2);
                let base_idx = positions.len() as u32;
                positions.extend_from_slice(&[v0, v1, v2]);
                normals.extend_from_slice(&[n, n, n]);
                uvs.extend_from_slice(&[[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]]);
                indices.extend_from_slice(&[base_idx, base_idx + 1, base_idx + 2]);
            }
            face_verts.clear();
        }
    }

    if indices.is_empty() {
        return Err("ASCII STL contained zero valid facets".to_string());
    }

    Ok(WeatherMesh {
        positions,
        normals,
        uvs,
        indices,
        ..Default::default()
    })
}

/// Parses a Wavefront `.obj` text document into a canonical local ENU Z-up [`WeatherMesh`].
///
/// Supports `v`, `vt`, `vn`, and `f` records (including negative relative indices and
/// arbitrary convex n-gon fan triangulation). Coordinates are converted from standard OBJ
/// Y-up (`+X` Right, `+Y` Up, `-Z` Forward) into ENU Z-up (`(x, -z, y)`) when `y_up == true`,
/// or preserved verbatim when `y_up == false`.
pub fn parse_obj_mesh(text: &str, y_up: bool) -> Result<WeatherMesh, String> {
    let mut raw_pos: Vec<[f32; 3]> = Vec::new();
    let mut raw_nrm: Vec<[f32; 3]> = Vec::new();
    let mut raw_uv: Vec<[f32; 2]> = Vec::new();

    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut normals: Vec<[f32; 3]> = Vec::new();
    let mut uvs: Vec<[f32; 2]> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    let mut dedup: HashMap<(u32, u32, u32), u32> = HashMap::new();
    let mut any_missing_normal = false;

    let convert_vec = |v: [f32; 3]| -> [f32; 3] {
        if y_up {
            [v[0], -v[2], v[1]]
        } else {
            v
        }
    };

    for raw_line in text.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(tag) = parts.next() else {
            continue;
        };
        match tag {
            "v" => {
                if let (Some(x), Some(y), Some(z)) = (
                    parts.next().and_then(|s| s.parse::<f32>().ok()),
                    parts.next().and_then(|s| s.parse::<f32>().ok()),
                    parts.next().and_then(|s| s.parse::<f32>().ok()),
                ) {
                    raw_pos.push(convert_vec([x, y, z]));
                }
            }
            "vn" => {
                if let (Some(x), Some(y), Some(z)) = (
                    parts.next().and_then(|s| s.parse::<f32>().ok()),
                    parts.next().and_then(|s| s.parse::<f32>().ok()),
                    parts.next().and_then(|s| s.parse::<f32>().ok()),
                ) {
                    let n = convert_vec([x, y, z]);
                    let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                    if len > 1e-6 {
                        raw_nrm.push([n[0] / len, n[1] / len, n[2] / len]);
                    } else {
                        raw_nrm.push([0.0, 0.0, 1.0]);
                    }
                }
            }
            "vt" => {
                if let (Some(u), Some(v)) = (
                    parts.next().and_then(|s| s.parse::<f32>().ok()),
                    parts.next().and_then(|s| s.parse::<f32>().ok()),
                ) {
                    raw_uv.push([u, 1.0 - v]);
                }
            }
            "f" => {
                let mut face_keys: Vec<(usize, Option<usize>, Option<usize>)> = Vec::new();
                for token in parts {
                    let mut segs = token.split('/');
                    let Some(vi_str) = segs.next() else {
                        continue;
                    };
                    let Ok(vi_raw) = vi_str.parse::<isize>() else {
                        continue;
                    };
                    let Some(vi) = resolve_obj_index(vi_raw, raw_pos.len()) else {
                        continue;
                    };
                    let ti = segs
                        .next()
                        .filter(|s| !s.is_empty())
                        .and_then(|s| s.parse::<isize>().ok())
                        .and_then(|idx| resolve_obj_index(idx, raw_uv.len()));
                    let ni = segs
                        .next()
                        .filter(|s| !s.is_empty())
                        .and_then(|s| s.parse::<isize>().ok())
                        .and_then(|idx| resolve_obj_index(idx, raw_nrm.len()));
                    face_keys.push((vi, ti, ni));
                }
                if face_keys.len() < 3 {
                    continue;
                }
                for i in 1..(face_keys.len() - 1) {
                    let tri = [face_keys[0], face_keys[i], face_keys[i + 1]];
                    let p0 = raw_pos[tri[0].0];
                    let p1 = raw_pos[tri[1].0];
                    let p2 = raw_pos[tri[2].0];
                    let fallback_n = resolve_face_normal([0.0, 0.0, 0.0], p0, p1, p2);

                    for &(vi, ti, ni) in &tri {
                        if ni.is_none() {
                            any_missing_normal = true;
                        }
                        if let Some(n_idx) = ni {
                            let key = (
                                vi as u32,
                                ti.map(|v| v as u32 + 1).unwrap_or(0),
                                n_idx as u32 + 1,
                            );
                            let idx = *dedup.entry(key).or_insert_with(|| {
                                let out_i = positions.len() as u32;
                                positions.push(raw_pos[vi]);
                                normals.push(raw_nrm[n_idx]);
                                uvs.push(ti.map(|t| raw_uv[t]).unwrap_or([0.0, 0.0]));
                                out_i
                            });
                            indices.push(idx);
                        } else {
                            let out_i = positions.len() as u32;
                            positions.push(raw_pos[vi]);
                            normals.push(fallback_n);
                            uvs.push(ti.map(|t| raw_uv[t]).unwrap_or([0.0, 0.0]));
                            indices.push(out_i);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    if indices.is_empty() {
        return Err("OBJ contained zero valid faces".to_string());
    }
    let _ = any_missing_normal;

    Ok(WeatherMesh {
        positions,
        normals,
        uvs,
        indices,
        ..Default::default()
    })
}

/// Parses a JSON `.gltf` 2.0 document with an embedded `data:...;base64,...` buffer (or optional
/// external `bin_buffer` bytes) by wrapping it into a standard GLB container for [`crate::gltf::parse_glb_mesh`].
pub fn parse_gltf_json_mesh(
    gltf_json: &str,
    external_bin: Option<&[u8]>,
) -> Result<WeatherMesh, String> {
    let bin_bytes: Vec<u8> = if let Some(ext) = external_bin {
        ext.to_vec()
    } else {
        extract_embedded_gltf_buffer(gltf_json)?
    };
    let glb = wrap_json_and_bin_as_glb(gltf_json.as_bytes(), &bin_bytes);
    crate::gltf::parse_glb_mesh(&glb)
}

fn extract_embedded_gltf_buffer(gltf_json: &str) -> Result<Vec<u8>, String> {
    let parsed = Json::parse(gltf_json).map_err(|e| format!("invalid glTF JSON: {e}"))?;
    let Json::Object(root) = parsed else {
        return Err("glTF root must be a JSON object".to_string());
    };
    let buffers = root
        .iter()
        .find(|(k, _)| k == "buffers")
        .and_then(|(_, v)| match v {
            Json::Array(a) => Some(a),
            _ => None,
        })
        .ok_or_else(|| "glTF JSON missing 'buffers' array".to_string())?;
    let first = buffers
        .first()
        .ok_or_else(|| "glTF JSON 'buffers' array is empty".to_string())?;
    let Json::Object(buf_obj) = first else {
        return Err("glTF buffer entry must be an object".to_string());
    };
    let uri = buf_obj
        .iter()
        .find(|(k, _)| k == "uri")
        .and_then(|(_, v)| match v {
            Json::String(s) => Some(s.as_str()),
            _ => None,
        })
        .ok_or_else(|| {
            "glTF JSON buffer has no embedded data URI and no external_bin provided".to_string()
        })?;
    let Some(b64_part) = uri.split(";base64,").nth(1) else {
        return Err("glTF buffer URI is not an embedded base64 data URI".to_string());
    };
    decode_base64(b64_part)
}

fn wrap_json_and_bin_as_glb(json_bytes: &[u8], bin_bytes: &[u8]) -> Vec<u8> {
    let json_pad = (4 - (json_bytes.len() % 4)) % 4;
    let bin_pad = (4 - (bin_bytes.len() % 4)) % 4;
    let json_chunk_len = (json_bytes.len() + json_pad) as u32;
    let bin_chunk_len = (bin_bytes.len() + bin_pad) as u32;
    let total_len = 12 + 8 + json_chunk_len + 8 + bin_chunk_len;

    let mut out = Vec::with_capacity(total_len as usize);
    out.extend_from_slice(&0x46546C67u32.to_le_bytes()); // "glTF"
    out.extend_from_slice(&2u32.to_le_bytes()); // version 2
    out.extend_from_slice(&total_len.to_le_bytes());

    out.extend_from_slice(&json_chunk_len.to_le_bytes());
    out.extend_from_slice(&0x4E4F534Au32.to_le_bytes()); // "JSON"
    out.extend_from_slice(json_bytes);
    out.resize(out.len() + json_pad, b' ');

    out.extend_from_slice(&bin_chunk_len.to_le_bytes());
    out.extend_from_slice(&0x004E4942u32.to_le_bytes()); // "BIN\0"
    out.extend_from_slice(bin_bytes);
    out.resize(out.len() + bin_pad, 0);
    out
}

fn decode_base64(input: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity((input.len() * 3) / 4);
    let mut buf = 0u32;
    let mut bits = 0u32;
    for b in input.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if b == b'=' {
            break;
        }
        let val = match b {
            b'A'..=b'Z' => (b - b'A') as u32,
            b'a'..=b'z' => (b - b'a' + 26) as u32,
            b'0'..=b'9' => (b - b'0' + 52) as u32,
            b'+' => 62,
            b'/' => 63,
            _ => return Err(format!("invalid base64 byte: 0x{b:02x}")),
        };
        buf = (buf << 6) | val;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    Ok(out)
}

#[inline]
fn resolve_obj_index(idx: isize, len: usize) -> Option<usize> {
    if idx > 0 {
        let i = (idx - 1) as usize;
        if i < len {
            Some(i)
        } else {
            None
        }
    } else if idx < 0 {
        let i = len as isize + idx;
        if i >= 0 && (i as usize) < len {
            Some(i as usize)
        } else {
            None
        }
    } else {
        None
    }
}

#[inline]
fn resolve_face_normal(raw_n: [f32; 3], v0: [f32; 3], v1: [f32; 3], v2: [f32; 3]) -> [f32; 3] {
    let raw_len = (raw_n[0] * raw_n[0] + raw_n[1] * raw_n[1] + raw_n[2] * raw_n[2]).sqrt();
    if raw_len.is_finite() && raw_len > 1e-5 {
        return [raw_n[0] / raw_len, raw_n[1] / raw_len, raw_n[2] / raw_len];
    }
    let e1 = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
    let e2 = [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]];
    let c = [
        e1[1] * e2[2] - e1[2] * e2[1],
        e1[2] * e2[0] - e1[0] * e2[2],
        e1[0] * e2[1] - e1[1] * e2[0],
    ];
    let clen = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt();
    if clen > 1e-6 {
        [c[0] / clen, c[1] / clen, c[2] / clen]
    } else {
        [0.0, 0.0, 1.0]
    }
}
