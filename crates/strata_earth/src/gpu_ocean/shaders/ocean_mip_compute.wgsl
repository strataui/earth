
@group(0) @binding(0) var src_mip: texture_2d_array<f32>;
@group(0) @binding(1) var dst_mip: texture_storage_2d_array<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_build_mip(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dst_dims = textureDimensions(dst_mip);
    let layers = textureNumLayers(dst_mip);
    if gid.x >= dst_dims.x || gid.y >= dst_dims.y || gid.z >= layers {
        return;
    }
    let sx = i32(gid.x * 2u);
    let sy = i32(gid.y * 2u);
    let l = i32(gid.z);
    let s00 = textureLoad(src_mip, vec2<i32>(sx, sy), l, 0);
    let s10 = textureLoad(src_mip, vec2<i32>(sx + 1, sy), l, 0);
    let s01 = textureLoad(src_mip, vec2<i32>(sx, sy + 1), l, 0);
    let s11 = textureLoad(src_mip, vec2<i32>(sx + 1, sy + 1), l, 0);
    let avg = 0.25 * (s00 + s10 + s01 + s11);
    textureStore(dst_mip, vec2<i32>(i32(gid.x), i32(gid.y)), l, avg);
}
