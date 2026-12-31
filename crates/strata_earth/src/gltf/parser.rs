use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use strata_render::scene3d::RetainedTileTexture;

use crate::json::Json;

use super::math::{
    decode_base64_bytes, j_f32, j_f32_array, j_field, j_str, j_usize, mat4_mul,
    parse_node_local_matrix, transform_normal_gltf_to_enu, transform_point_gltf_to_enu,
    ParsedGlbMaterial, MAT4_IDENTITY,
};
use super::{alloc_earth_material_texture_id, WeatherMesh};

type AccessorSlice<'a> = (&'a [u8], usize, usize, usize, usize, &'a str);

fn extract_glb_chunks(bytes: &[u8]) -> Result<(&[u8], &[u8]), String> {
    if bytes.len() < 20 || &bytes[0..4] != b"glTF" {
        return Err("invalid GLB header".to_string());
    }
    let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if version != 2 {
        return Err(format!("unsupported GLB version {version}"));
    }

    let mut offset = 12usize;
    let mut json_bytes: Option<&[u8]> = None;
    let mut bin_bytes: Option<&[u8]> = None;

    while offset + 8 <= bytes.len() {
        let chunk_len = u32::from_le_bytes([
            bytes[offset],
            bytes[offset + 1],
            bytes[offset + 2],
            bytes[offset + 3],
        ]) as usize;
        let chunk_type = &bytes[offset + 4..offset + 8];
        offset += 8;
        if offset + chunk_len > bytes.len() {
            return Err("truncated GLB chunk".to_string());
        }
        let payload = &bytes[offset..offset + chunk_len];
        if chunk_type == b"JSON" && json_bytes.is_none() {
            json_bytes = Some(payload);
        } else if chunk_type == b"BIN\0" && bin_bytes.is_none() {
            bin_bytes = Some(payload);
        }
        offset += chunk_len;
    }

    let json = json_bytes.ok_or("missing JSON chunk")?;
    Ok((json, bin_bytes.unwrap_or(&[])))
}

fn parse_materials(root: &[(String, Json)]) -> Vec<ParsedGlbMaterial> {
    let mut parsed_materials = Vec::new();
    if let Some(Json::Array(mats)) = j_field(root, "materials") {
        for mat_val in mats {
            let mut m = ParsedGlbMaterial::default();
            if let Json::Object(m_obj) = mat_val {
                if let Some(ef) = j_f32_array::<3>(j_field(m_obj, "emissiveFactor")) {
                    m.emissive_factor = ef;
                }
                if let Some(Json::Object(pbr)) = j_field(m_obj, "pbrMetallicRoughness") {
                    if let Some(bcf) = j_f32_array::<4>(j_field(pbr, "baseColorFactor")) {
                        m.base_color_factor = bcf;
                    }
                    if let Some(mf) = j_f32(j_field(pbr, "metallicFactor")) {
                        m.metallic_factor = mf.clamp(0.0, 1.0);
                    }
                    if let Some(rf) = j_f32(j_field(pbr, "roughnessFactor")) {
                        m.roughness_factor = rf.clamp(0.04, 1.0);
                    }
                    if let Some(Json::Object(bct)) = j_field(pbr, "baseColorTexture") {
                        m.base_color_tex_idx = j_usize(j_field(bct, "index"));
                    }
                }
            }
            parsed_materials.push(m);
        }
    }
    parsed_materials
}

fn decode_gltf_texture(
    root: &[(String, Json)],
    buffer_views: &[Json],
    bin: &[u8],
    tex_idx: usize,
) -> Option<Arc<RetainedTileTexture>> {
    let Json::Array(textures) = j_field(root, "textures")? else {
        return None;
    };
    let Json::Object(tex_obj) = textures.get(tex_idx)? else {
        return None;
    };
    let img_idx = j_usize(j_field(tex_obj, "source"))?;
    let Json::Array(images) = j_field(root, "images")? else {
        return None;
    };
    let Json::Object(img_obj) = images.get(img_idx)? else {
        return None;
    };
    let owned_bytes: Option<Vec<u8>>;
    let raw_bytes: &[u8] = if let Some(bv_idx) = j_usize(j_field(img_obj, "bufferView")) {
        let Json::Object(bv) = buffer_views.get(bv_idx)? else {
            return None;
        };
        let bv_off = j_usize(j_field(bv, "byteOffset")).unwrap_or(0);
        let bv_len = j_usize(j_field(bv, "byteLength"))?;
        if bv_off + bv_len > bin.len() {
            return None;
        }
        &bin[bv_off..bv_off + bv_len]
    } else if let Some(uri) = j_str(j_field(img_obj, "uri")) {
        let (_, b64_part) = uri.split_once(";base64,")?;
        owned_bytes = decode_base64_bytes(b64_part);
        owned_bytes.as_deref()?
    } else {
        return None;
    };

    let dyn_img = image::load_from_memory(raw_bytes).ok()?;
    let rgba = dyn_img.to_rgba8();
    let (w, h) = rgba.dimensions();
    if w == 0 || h == 0 {
        return None;
    }
    Some(Arc::new(RetainedTileTexture {
        id: alloc_earth_material_texture_id(),
        revision: 1,
        width: w,
        height: h,
        rgba8: Arc::new(rgba.into_raw()),
    }))
}

fn collect_mesh_instances(root: &[(String, Json)], mesh_count: usize) -> Vec<(usize, [f32; 16])> {
    let mut mesh_instances = Vec::new();
    if let Some(Json::Array(nodes)) = j_field(root, "nodes") {
        let mut root_node_indices = Vec::new();
        if let Some(Json::Array(scenes)) = j_field(root, "scenes") {
            let scene_idx = j_usize(j_field(root, "scene")).unwrap_or(0);
            if let Some(Json::Object(sc_obj)) = scenes.get(scene_idx) {
                if let Some(Json::Array(sc_nodes)) = j_field(sc_obj, "nodes") {
                    for sn in sc_nodes {
                        if let Some(idx) = j_usize(Some(sn)) {
                            root_node_indices.push(idx);
                        }
                    }
                }
            }
        }
        if root_node_indices.is_empty() {
            let mut is_child = vec![false; nodes.len()];
            for node_val in nodes {
                if let Json::Object(n_obj) = node_val {
                    if let Some(Json::Array(ch)) = j_field(n_obj, "children") {
                        for c in ch {
                            if let Some(ci) = j_usize(Some(c)) {
                                if ci < is_child.len() {
                                    is_child[ci] = true;
                                }
                            }
                        }
                    }
                }
            }
            for (ni, &child) in is_child.iter().enumerate() {
                if !child {
                    root_node_indices.push(ni);
                }
            }
        }

        let mut stack: Vec<(usize, [f32; 16], usize)> = root_node_indices
            .into_iter()
            .rev()
            .map(|ni| (ni, MAT4_IDENTITY, 0))
            .collect();
        while let Some((node_idx, parent_mat, depth)) = stack.pop() {
            if depth > 64 {
                continue;
            }
            let Some(Json::Object(node_obj)) = nodes.get(node_idx) else {
                continue;
            };
            let world_mat = mat4_mul(parent_mat, parse_node_local_matrix(node_obj));
            if let Some(mesh_idx) = j_usize(j_field(node_obj, "mesh")) {
                if mesh_idx < mesh_count {
                    mesh_instances.push((mesh_idx, world_mat));
                }
            }
            if let Some(Json::Array(children)) = j_field(node_obj, "children") {
                for c in children.iter().rev() {
                    if let Some(ci) = j_usize(Some(c)) {
                        stack.push((ci, world_mat, depth + 1));
                    }
                }
            }
        }
    }
    if mesh_instances.is_empty() {
        for mi in 0..mesh_count {
            mesh_instances.push((mi, MAT4_IDENTITY));
        }
    }
    mesh_instances
}

fn read_accessor<'a>(
    accessors: &'a [Json],
    buffer_views: &[Json],
    bin: &'a [u8],
    acc_idx: usize,
) -> Result<AccessorSlice<'a>, String> {
    let Some(Json::Object(acc)) = accessors.get(acc_idx) else {
        return Err("invalid accessor index".to_string());
    };
    let bv_idx = j_usize(j_field(acc, "bufferView")).ok_or("accessor missing bufferView")?;
    let Some(Json::Object(bv)) = buffer_views.get(bv_idx) else {
        return Err("invalid bufferView index".to_string());
    };
    let bv_offset = j_usize(j_field(bv, "byteOffset")).unwrap_or(0);
    let acc_offset = j_usize(j_field(acc, "byteOffset")).unwrap_or(0);
    let base = bv_offset + acc_offset;
    let count = j_usize(j_field(acc, "count")).ok_or("accessor missing count")?;
    let comp = j_usize(j_field(acc, "componentType")).ok_or("missing componentType")?;
    let stride = j_usize(j_field(bv, "byteStride")).unwrap_or(0);
    let acc_type = j_str(j_field(acc, "type")).unwrap_or("SCALAR");
    Ok((bin, base, count, comp, stride, acc_type))
}

fn read_primitive_indices(
    prim: &[(String, Json)],
    pcount: usize,
    accessors: &[Json],
    buffer_views: &[Json],
    bin: &[u8],
) -> Result<Vec<u32>, String> {
    let raw_indices: Vec<u32> = if let Some(i_idx) = j_usize(j_field(prim, "indices")) {
        let (ibin, ibase, icount, icomp, istride, _) =
            read_accessor(accessors, buffer_views, bin, i_idx)?;
        let mut out = Vec::with_capacity(icount);
        match icomp {
            5123 => {
                let step = istride.max(2);
                for i in 0..icount {
                    let o = ibase + i * step;
                    if o + 2 > ibin.len() {
                        return Err("index buffer out of bounds".to_string());
                    }
                    out.push(u16::from_le_bytes([ibin[o], ibin[o + 1]]) as u32);
                }
            }
            5125 => {
                let step = istride.max(4);
                for i in 0..icount {
                    let o = ibase + i * step;
                    if o + 4 > ibin.len() {
                        return Err("index buffer out of bounds".to_string());
                    }
                    out.push(u32::from_le_bytes([
                        ibin[o],
                        ibin[o + 1],
                        ibin[o + 2],
                        ibin[o + 3],
                    ]));
                }
            }
            5121 => {
                let step = istride.max(1);
                for i in 0..icount {
                    let o = ibase + i * step;
                    if o >= ibin.len() {
                        return Err("index buffer out of bounds".to_string());
                    }
                    out.push(ibin[o] as u32);
                }
            }
            _ => return Err("unsupported index componentType".to_string()),
        }
        out
    } else {
        (0..pcount as u32).collect()
    };

    for &idx in &raw_indices {
        if (idx as usize) >= pcount {
            return Err(format!(
                "primitive triangle index {idx} out of bounds for {pcount} vertices"
            ));
        }
    }
    Ok(raw_indices)
}

fn expand_triangle_indices(mode: usize, raw_indices: Vec<u32>) -> Vec<u32> {
    match mode {
        4 => raw_indices,
        5 => {
            let mut tris = Vec::new();
            if raw_indices.len() >= 3 {
                for i in 0..(raw_indices.len() - 2) {
                    if i % 2 == 0 {
                        tris.extend_from_slice(&[
                            raw_indices[i],
                            raw_indices[i + 1],
                            raw_indices[i + 2],
                        ]);
                    } else {
                        tris.extend_from_slice(&[
                            raw_indices[i + 1],
                            raw_indices[i],
                            raw_indices[i + 2],
                        ]);
                    }
                }
            }
            tris
        }
        6 => {
            let mut tris = Vec::new();
            if raw_indices.len() >= 3 {
                let i0 = raw_indices[0];
                for i in 1..(raw_indices.len() - 1) {
                    tris.extend_from_slice(&[i0, raw_indices[i], raw_indices[i + 1]]);
                }
            }
            tris
        }
        _ => Vec::new(),
    }
}

fn read_or_compute_normals(
    attrs: &[(String, Json)],
    world_mat: &[f32; 16],
    prim_positions: &[[f32; 3]],
    prim_tri_indices: &[u32],
    accessors: &[Json],
    buffer_views: &[Json],
    bin: &[u8],
) -> Result<Vec<[f32; 3]>, String> {
    let pcount = prim_positions.len();
    let mut prim_normals: Vec<[f32; 3]> = if let Some(n_idx) = j_usize(j_field(attrs, "NORMAL")) {
        let (nbin, nbase, ncount, ncomp, nstride, _) =
            read_accessor(accessors, buffer_views, bin, n_idx)?;
        if ncomp == 5126 && ncount == pcount {
            let nstep = nstride.max(12);
            let mut out = Vec::with_capacity(ncount);
            for i in 0..ncount {
                let o = nbase + i * nstep;
                if o + 12 > nbin.len() {
                    break;
                }
                let x = f32::from_le_bytes([nbin[o], nbin[o + 1], nbin[o + 2], nbin[o + 3]]);
                let y = f32::from_le_bytes([nbin[o + 4], nbin[o + 5], nbin[o + 6], nbin[o + 7]]);
                let z = f32::from_le_bytes([nbin[o + 8], nbin[o + 9], nbin[o + 10], nbin[o + 11]]);
                out.push(transform_normal_gltf_to_enu(world_mat, [x, y, z]));
            }
            out
        } else {
            Vec::new()
        }
    } else {
        Vec::new()
    };
    if prim_normals.len() != pcount {
        let mut acc = vec![[0.0f32; 3]; pcount];
        for tri in prim_tri_indices.chunks_exact(3) {
            let i0 = tri[0] as usize;
            let i1 = tri[1] as usize;
            let i2 = tri[2] as usize;
            let p0 = prim_positions[i0];
            let p1 = prim_positions[i1];
            let p2 = prim_positions[i2];
            let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
            let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
            let fn_v = [
                e1[1] * e2[2] - e1[2] * e2[1],
                e1[2] * e2[0] - e1[0] * e2[2],
                e1[0] * e2[1] - e1[1] * e2[0],
            ];
            for &vi in &[i0, i1, i2] {
                acc[vi][0] += fn_v[0];
                acc[vi][1] += fn_v[1];
                acc[vi][2] += fn_v[2];
            }
        }
        prim_normals = acc
            .into_iter()
            .map(|n| {
                let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                if l > 1e-6 {
                    [n[0] / l, n[1] / l, n[2] / l]
                } else {
                    [0.0, 0.0, 1.0]
                }
            })
            .collect();
    }
    Ok(prim_normals)
}

fn read_primitive_uvs(
    attrs: &[(String, Json)],
    pcount: usize,
    accessors: &[Json],
    buffer_views: &[Json],
    bin: &[u8],
) -> Result<Vec<[f32; 2]>, String> {
    let mut prim_uvs: Vec<[f32; 2]> = if let Some(uv_idx) = j_usize(j_field(attrs, "TEXCOORD_0")) {
        let (ubin, ubase, ucount, ucomp, ustride, _) =
            read_accessor(accessors, buffer_views, bin, uv_idx)?;
        let mut out = Vec::with_capacity(ucount.min(pcount));
        if ucount == pcount {
            match ucomp {
                5126 => {
                    let step = ustride.max(8);
                    for i in 0..pcount {
                        let o = ubase + i * step;
                        if o + 8 > ubin.len() {
                            break;
                        }
                        let u =
                            f32::from_le_bytes([ubin[o], ubin[o + 1], ubin[o + 2], ubin[o + 3]]);
                        let v = f32::from_le_bytes([
                            ubin[o + 4],
                            ubin[o + 5],
                            ubin[o + 6],
                            ubin[o + 7],
                        ]);
                        out.push([u, v]);
                    }
                }
                5121 => {
                    let step = ustride.max(2);
                    for i in 0..pcount {
                        let o = ubase + i * step;
                        if o + 2 > ubin.len() {
                            break;
                        }
                        out.push([ubin[o] as f32 / 255.0, ubin[o + 1] as f32 / 255.0]);
                    }
                }
                5123 => {
                    let step = ustride.max(4);
                    for i in 0..pcount {
                        let o = ubase + i * step;
                        if o + 4 > ubin.len() {
                            break;
                        }
                        let u = u16::from_le_bytes([ubin[o], ubin[o + 1]]) as f32 / 65535.0;
                        let v = u16::from_le_bytes([ubin[o + 2], ubin[o + 3]]) as f32 / 65535.0;
                        out.push([u, v]);
                    }
                }
                _ => {}
            }
        }
        out
    } else {
        Vec::new()
    };
    if prim_uvs.len() != pcount {
        prim_uvs.resize(pcount, [0.0, 0.0]);
    }
    Ok(prim_uvs)
}

#[allow(clippy::too_many_arguments)]
fn read_primitive_colors(
    attrs: &[(String, Json)],
    pcount: usize,
    bcf: [f32; 4],
    has_any_custom_color: &mut bool,
    accessors: &[Json],
    buffer_views: &[Json],
    bin: &[u8],
) -> Result<Vec<[f32; 4]>, String> {
    let mut prim_colors: Vec<[f32; 4]> = if let Some(c_idx) = j_usize(j_field(attrs, "COLOR_0")) {
        let (cbin, cbase, ccount, ccomp, cstride, ctype) =
            read_accessor(accessors, buffer_views, bin, c_idx)?;
        let is_vec4 = ctype == "VEC4";
        let mut out = Vec::with_capacity(ccount.min(pcount));
        if ccount == pcount {
            *has_any_custom_color = true;
            match ccomp {
                5126 => {
                    let min_s = if is_vec4 { 16 } else { 12 };
                    let step = cstride.max(min_s);
                    for i in 0..pcount {
                        let o = cbase + i * step;
                        if o + min_s > cbin.len() {
                            break;
                        }
                        let r =
                            f32::from_le_bytes([cbin[o], cbin[o + 1], cbin[o + 2], cbin[o + 3]]);
                        let g = f32::from_le_bytes([
                            cbin[o + 4],
                            cbin[o + 5],
                            cbin[o + 6],
                            cbin[o + 7],
                        ]);
                        let b = f32::from_le_bytes([
                            cbin[o + 8],
                            cbin[o + 9],
                            cbin[o + 10],
                            cbin[o + 11],
                        ]);
                        let a = if is_vec4 {
                            f32::from_le_bytes([
                                cbin[o + 12],
                                cbin[o + 13],
                                cbin[o + 14],
                                cbin[o + 15],
                            ])
                        } else {
                            1.0
                        };
                        out.push([r * bcf[0], g * bcf[1], b * bcf[2], a * bcf[3]]);
                    }
                }
                5121 => {
                    let min_s = if is_vec4 { 4 } else { 3 };
                    let step = cstride.max(min_s);
                    for i in 0..pcount {
                        let o = cbase + i * step;
                        if o + min_s > cbin.len() {
                            break;
                        }
                        let r = (cbin[o] as f32 / 255.0) * bcf[0];
                        let g = (cbin[o + 1] as f32 / 255.0) * bcf[1];
                        let b = (cbin[o + 2] as f32 / 255.0) * bcf[2];
                        let a = if is_vec4 {
                            (cbin[o + 3] as f32 / 255.0) * bcf[3]
                        } else {
                            bcf[3]
                        };
                        out.push([r, g, b, a]);
                    }
                }
                5123 => {
                    let min_s = if is_vec4 { 8 } else { 6 };
                    let step = cstride.max(min_s);
                    for i in 0..pcount {
                        let o = cbase + i * step;
                        if o + min_s > cbin.len() {
                            break;
                        }
                        let r =
                            (u16::from_le_bytes([cbin[o], cbin[o + 1]]) as f32 / 65535.0) * bcf[0];
                        let g = (u16::from_le_bytes([cbin[o + 2], cbin[o + 3]]) as f32 / 65535.0)
                            * bcf[1];
                        let b = (u16::from_le_bytes([cbin[o + 4], cbin[o + 5]]) as f32 / 65535.0)
                            * bcf[2];
                        let a = if is_vec4 {
                            (u16::from_le_bytes([cbin[o + 6], cbin[o + 7]]) as f32 / 65535.0)
                                * bcf[3]
                        } else {
                            bcf[3]
                        };
                        out.push([r, g, b, a]);
                    }
                }
                _ => {}
            }
        }
        out
    } else {
        Vec::new()
    };
    if prim_colors.len() != pcount {
        prim_colors.resize(pcount, bcf);
    }
    Ok(prim_colors)
}

struct GlbBucket {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    colors: Vec<[f32; 4]>,
    has_any_custom_color: bool,
    indices: Vec<u32>,
    primary_mat: Option<ParsedGlbMaterial>,
    primary_tex: Option<Arc<RetainedTileTexture>>,
}

pub(super) fn parse_glb_internal(
    bytes: &[u8],
    split_by_material: bool,
) -> Result<Vec<WeatherMesh>, String> {
    let (json_bytes, bin) = extract_glb_chunks(bytes)?;
    let json_text =
        std::str::from_utf8(json_bytes).map_err(|e| format!("invalid glTF UTF-8: {e}"))?;
    let Json::Object(root) = Json::parse(json_text).map_err(|e| format!("glTF JSON parse: {e}"))?
    else {
        return Err("glTF root not an object".to_string());
    };

    let Some(Json::Array(meshes)) = j_field(&root, "meshes") else {
        return Err("no meshes in glTF".to_string());
    };
    if meshes.is_empty() {
        return Err("empty meshes array".to_string());
    }
    let Some(Json::Array(accessors)) = j_field(&root, "accessors") else {
        return Err("no accessors in glTF".to_string());
    };
    let Some(Json::Array(buffer_views)) = j_field(&root, "bufferViews") else {
        return Err("no bufferViews in glTF".to_string());
    };

    let parsed_materials = parse_materials(&root);
    let mesh_instances = collect_mesh_instances(&root, meshes.len());

    let mut buckets: BTreeMap<usize, GlbBucket> = BTreeMap::new();
    let mut tex_cache: HashMap<usize, Option<Arc<RetainedTileTexture>>> = HashMap::new();

    for (mesh_idx, world_mat) in mesh_instances {
        let Some(Json::Object(mesh_obj)) = meshes.get(mesh_idx) else {
            continue;
        };
        let Some(Json::Array(primitives)) = j_field(mesh_obj, "primitives") else {
            return Err("no primitives in mesh".to_string());
        };
        if primitives.is_empty() {
            return Err("empty primitives".to_string());
        }

        for prim_val in primitives {
            let Json::Object(prim) = prim_val else {
                continue;
            };
            let mode = j_usize(j_field(prim, "mode")).unwrap_or(4);
            if !matches!(mode, 4..=6) {
                continue;
            }
            let Some(Json::Object(attrs)) = j_field(prim, "attributes") else {
                return Err("no attributes in primitive".to_string());
            };

            let pos_idx =
                j_usize(j_field(attrs, "POSITION")).ok_or("primitive missing POSITION")?;
            let (pbin, pbase, pcount, pcomp, pstride, _) =
                read_accessor(accessors, buffer_views, bin, pos_idx)?;
            if pcomp != 5126 {
                return Err("POSITION componentType must be f32".to_string());
            }
            if pcount == 0 {
                continue;
            }
            let pstep = pstride.max(12);
            let mut prim_positions = Vec::with_capacity(pcount);
            for i in 0..pcount {
                let o = pbase + i * pstep;
                if o + 12 > pbin.len() {
                    return Err("POSITION out of bounds".to_string());
                }
                let x = f32::from_le_bytes([pbin[o], pbin[o + 1], pbin[o + 2], pbin[o + 3]]);
                let y = f32::from_le_bytes([pbin[o + 4], pbin[o + 5], pbin[o + 6], pbin[o + 7]]);
                let z = f32::from_le_bytes([pbin[o + 8], pbin[o + 9], pbin[o + 10], pbin[o + 11]]);
                prim_positions.push(transform_point_gltf_to_enu(&world_mat, [x, y, z]));
            }

            let raw_indices = read_primitive_indices(prim, pcount, accessors, buffer_views, bin)?;
            let prim_tri_indices = expand_triangle_indices(mode, raw_indices);
            let prim_normals = read_or_compute_normals(
                attrs,
                &world_mat,
                &prim_positions,
                &prim_tri_indices,
                accessors,
                buffer_views,
                bin,
            )?;
            let prim_uvs = read_primitive_uvs(attrs, pcount, accessors, buffer_views, bin)?;

            let mat_idx_opt = j_usize(j_field(prim, "material"));
            let mat = mat_idx_opt
                .and_then(|mi| parsed_materials.get(mi).cloned())
                .unwrap_or_default();
            let bucket_key = if split_by_material {
                mat_idx_opt.unwrap_or(usize::MAX)
            } else {
                0
            };
            let bucket = buckets.entry(bucket_key).or_insert_with(|| GlbBucket {
                positions: Vec::new(),
                normals: Vec::new(),
                uvs: Vec::new(),
                colors: Vec::new(),
                has_any_custom_color: false,
                indices: Vec::new(),
                primary_mat: None,
                primary_tex: None,
            });
            if bucket.primary_mat.is_none() {
                bucket.primary_mat = Some(mat.clone());
            }
            if bucket.primary_tex.is_none() {
                if let Some(ti) = mat.base_color_tex_idx {
                    let cached = tex_cache
                        .entry(ti)
                        .or_insert_with(|| decode_gltf_texture(&root, buffer_views, bin, ti))
                        .clone();
                    bucket.primary_tex = cached;
                }
            }
            let bcf = mat.base_color_factor;
            if (bcf[0] - 1.0).abs() > 1e-4
                || (bcf[1] - 1.0).abs() > 1e-4
                || (bcf[2] - 1.0).abs() > 1e-4
                || (bcf[3] - 1.0).abs() > 1e-4
            {
                bucket.has_any_custom_color = true;
            }

            let prim_colors = read_primitive_colors(
                attrs,
                pcount,
                bcf,
                &mut bucket.has_any_custom_color,
                accessors,
                buffer_views,
                bin,
            )?;

            let base_v = bucket.positions.len() as u32;
            bucket.positions.extend_from_slice(&prim_positions);
            bucket.normals.extend_from_slice(&prim_normals);
            bucket.uvs.extend_from_slice(&prim_uvs);
            bucket.colors.extend_from_slice(&prim_colors);
            bucket
                .indices
                .extend(prim_tri_indices.into_iter().map(|i| base_v + i));
        }
    }

    let mut meshes_out = Vec::with_capacity(buckets.len());
    for (_, bucket) in buckets {
        if bucket.positions.is_empty() || bucket.indices.is_empty() {
            continue;
        }
        let pmat = bucket.primary_mat.unwrap_or_default();
        meshes_out.push(WeatherMesh {
            positions: bucket.positions,
            normals: bucket.normals,
            uvs: bucket.uvs,
            vertex_colors: if bucket.has_any_custom_color {
                Some(bucket.colors)
            } else {
                None
            },
            indices: bucket.indices,
            albedo_texture: bucket.primary_tex,
            base_color_factor: pmat.base_color_factor,
            metallic_factor: pmat.metallic_factor,
            roughness_factor: pmat.roughness_factor,
            emissive_factor: pmat.emissive_factor,
        });
    }

    if meshes_out.is_empty() {
        return Err("glTF contained no valid triangle primitives".to_string());
    }

    Ok(meshes_out)
}
