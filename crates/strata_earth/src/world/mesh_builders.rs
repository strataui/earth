use std::sync::Arc;

use strata_render::scene3d::{RetainedMeshAsset, RetainedTileTexture, RteTileVertex};

use crate::bvh::{AnalyticalShape, MeshBvh};
use crate::geodesy::SurfaceMorphParams;

use super::geometry::EarthGeometry;
use super::internal::CompiledMeshEntry;
use super::mesh_polylines::build_polyline_world_mesh;
use super::mesh_primitives::{
    build_beacon_pin_mesh, build_box_mesh, build_capsule_mesh, build_ellipsoid_mesh,
    build_extruded_polygon_mesh, build_frustum_mesh, build_plane_mesh, build_sphere_mesh,
};
use super::types::ObjectAnchor;

pub(super) fn finalize_mesh_entry(
    id: u64,
    revision: u64,
    vertices: Vec<RteTileVertex>,
    indices: Vec<u32>,
    accent_mix: f32,
) -> CompiledMeshEntry {
    finalize_mesh_entry_full(id, revision, vertices, indices, None, None, accent_mix, None)
}

pub(super) fn finalize_mesh_entry_with_shape(
    id: u64,
    revision: u64,
    vertices: Vec<RteTileVertex>,
    indices: Vec<u32>,
    accent_mix: f32,
    shape: AnalyticalShape,
) -> CompiledMeshEntry {
    finalize_mesh_entry_full(
        id,
        revision,
        vertices,
        indices,
        None,
        None,
        accent_mix,
        Some(shape),
    )
}

pub(super) fn finalize_mesh_entry_with_extras(
    id: u64,
    revision: u64,
    vertices: Vec<RteTileVertex>,
    indices: Vec<u32>,
    vertex_colors: Option<Arc<Vec<[f32; 4]>>>,
    albedo_texture: Option<Arc<RetainedTileTexture>>,
    accent_mix: f32,
) -> CompiledMeshEntry {
    finalize_mesh_entry_full(
        id,
        revision,
        vertices,
        indices,
        vertex_colors,
        albedo_texture,
        accent_mix,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn finalize_mesh_entry_full(
    id: u64,
    revision: u64,
    vertices: Vec<RteTileVertex>,
    indices: Vec<u32>,
    vertex_colors: Option<Arc<Vec<[f32; 4]>>>,
    albedo_texture: Option<Arc<RetainedTileTexture>>,
    accent_mix: f32,
    analytical: Option<AnalyticalShape>,
) -> CompiledMeshEntry {
    let vlen = vertices.len() as u32;
    let valid_indices: Vec<u32> = if indices
        .chunks_exact(3)
        .all(|t| t[0] < vlen && t[1] < vlen && t[2] < vlen)
        && indices.len() % 3 == 0
    {
        indices
    } else {
        indices
            .chunks_exact(3)
            .filter(|t| t[0] < vlen && t[1] < vlen && t[2] < vlen)
            .flat_map(|t| [t[0], t[1], t[2]])
            .collect()
    };
    let mut min_b = [f32::INFINITY; 3];
    let mut max_b = [f32::NEG_INFINITY; 3];
    let mut max_r2 = 0.0_f64;
    for v in &vertices {
        let p = v.position();
        for k in 0..3 {
            min_b[k] = min_b[k].min(p[k]);
            max_b[k] = max_b[k].max(p[k]);
        }
        let r2 = (p[0] as f64) * (p[0] as f64)
            + (p[1] as f64) * (p[1] as f64)
            + (p[2] as f64) * (p[2] as f64);
        if r2 > max_r2 {
            max_r2 = r2;
        }
    }
    if !min_b[0].is_finite() {
        min_b = [0.0; 3];
        max_b = [0.0; 3];
    }
    let bvh = MeshBvh::build(&vertices, &valid_indices, analytical);
    CompiledMeshEntry {
        asset: Arc::new(RetainedMeshAsset {
            id,
            revision,
            vertices: Arc::new(vertices),
            indices: Arc::new(valid_indices),
            vertex_colors,
            albedo_texture,
        }),
        local_aabb_min: min_b,
        local_aabb_max: max_b,
        local_radius_m: max_r2.sqrt().max(0.05),
        accent_mix,
        bvh,
    }
}

pub(super) fn build_glb_mesh_entry(
    id: u64,
    revision: u64,
    parsed: crate::gltf::WeatherMesh,
    unit_scale_m: f64,
    anchor: ObjectAnchor,
) -> CompiledMeshEntry {
    let scale = unit_scale_m.max(1e-4) as f32;
    let min_z = parsed
        .positions
        .iter()
        .map(|p| p[2])
        .fold(f32::INFINITY, f32::min);
    let z_shift = match anchor {
        ObjectAnchor::Center => 0.0,
        ObjectAnchor::Base => {
            if min_z.is_finite() {
                -min_z * scale
            } else {
                0.0
            }
        }
        ObjectAnchor::Waterline(waterline_y_norm) => {
            if min_z.is_finite() {
                -(min_z + waterline_y_norm) * scale
            } else {
                0.0
            }
        }
    };
    build_glb_mesh_entry_with_z_shift(id, revision, parsed, scale, z_shift)
}

pub(super) fn build_glb_mesh_entry_with_z_shift(
    id: u64,
    revision: u64,
    parsed: crate::gltf::WeatherMesh,
    scale: f32,
    z_shift: f32,
) -> CompiledMeshEntry {
    let verts: Vec<RteTileVertex> = parsed
        .positions
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let n = parsed.normals.get(i).copied().unwrap_or([0.0, 0.0, 1.0]);
            let uv = parsed.uvs.get(i).copied().unwrap_or([0.0, 0.0]);
            RteTileVertex::new([p[0] * scale, p[1] * scale, p[2] * scale + z_shift], n, uv)
        })
        .collect();
    finalize_mesh_entry_with_extras(
        id,
        revision,
        verts,
        parsed.indices,
        parsed.vertex_colors.map(Arc::new),
        parsed.albedo_texture,
        0.0,
    )
}

fn placeholder_fallback_mesh() -> crate::gltf::WeatherMesh {
    crate::gltf::WeatherMesh {
        positions: vec![[0.0, 0.0, 0.5], [-0.5, -0.5, -0.5], [0.5, -0.5, -0.5]],
        normals: vec![[0.0, 0.0, 1.0]; 3],
        uvs: vec![[0.5, 1.0], [0.0, 0.0], [1.0, 0.0]],
        indices: vec![0, 1, 2],
        ..Default::default()
    }
}

pub(super) fn build_mesh_entry(id: u64, revision: u64, geometry: &EarthGeometry) -> CompiledMeshEntry {
    match geometry {
        EarthGeometry::Box {
            width_m,
            depth_m,
            height_m,
            anchor,
        } => build_box_mesh(id, revision, *width_m, *depth_m, *height_m, *anchor),
        EarthGeometry::Sphere {
            radius_m,
            segments,
            rings,
            anchor,
        } => build_sphere_mesh(id, revision, *radius_m, *segments, *rings, *anchor),
        EarthGeometry::Ellipsoid {
            radius_x_m,
            radius_y_m,
            radius_z_m,
            segments,
            rings,
            anchor,
        } => build_ellipsoid_mesh(
            id,
            revision,
            *radius_x_m,
            *radius_y_m,
            *radius_z_m,
            *segments,
            *rings,
            *anchor,
        ),
        EarthGeometry::Plane {
            width_m,
            depth_m,
            subdivisions_x,
            subdivisions_y,
        } => build_plane_mesh(id, revision, *width_m, *depth_m, *subdivisions_x, *subdivisions_y),
        EarthGeometry::Cylinder {
            radius_top_m,
            radius_bottom_m,
            height_m,
            segments,
            anchor,
        } => build_frustum_mesh(
            id,
            revision,
            radius_top_m.max(0.0) as f32,
            radius_bottom_m.max(0.0) as f32,
            height_m.max(0.01) as f32,
            (*segments).max(6),
            *anchor,
        ),
        EarthGeometry::Cone {
            radius_m,
            height_m,
            segments,
            anchor,
        } => build_frustum_mesh(
            id,
            revision,
            0.0,
            radius_m.max(0.01) as f32,
            height_m.max(0.01) as f32,
            (*segments).max(6),
            *anchor,
        ),
        EarthGeometry::Capsule {
            radius_m,
            length_m,
            segments,
            anchor,
        } => build_capsule_mesh(id, revision, *radius_m, *length_m, *segments, *anchor),
        EarthGeometry::BeaconPin { height_m, radius_m } => build_beacon_pin_mesh(
            id,
            revision,
            height_m.max(0.1) as f32,
            radius_m.max(0.05) as f32,
        ),
        EarthGeometry::Polyline { points, radius_m } => build_polyline_world_mesh(
            id,
            revision,
            points,
            *radius_m,
            true,
            SurfaceMorphParams::default(),
            &|_, _| 0.0,
        ),
        EarthGeometry::ExtrudedPolygon {
            footprint_enu_m,
            height_m,
        } => build_extruded_polygon_mesh(id, revision, footprint_enu_m, height_m.max(0.01) as f32),
        EarthGeometry::CustomMesh { vertices, indices } => {
            let verts = vertices
                .iter()
                .map(|v| RteTileVertex::new(v.position, v.normal, v.uv))
                .collect();
            finalize_mesh_entry(id, revision, verts, indices.clone(), 0.0)
        }
        EarthGeometry::Glb {
            bytes,
            unit_scale_m,
            anchor,
        } => {
            let parsed = match crate::gltf::parse_glb_mesh(bytes) {
                Ok(mesh) => mesh,
                Err(err) => {
                    eprintln!("[strata-earth] warning: failed to parse EarthGeometry::Glb ({err}); using fallback placeholder triangle");
                    placeholder_fallback_mesh()
                }
            };
            build_glb_mesh_entry(id, revision, parsed, *unit_scale_m, *anchor)
        }
        EarthGeometry::Stl {
            bytes,
            unit_scale_m,
            anchor,
        } => {
            let parsed = crate::mesh_io::parse_stl_mesh(bytes)
                .unwrap_or_else(|_| placeholder_fallback_mesh());
            build_glb_mesh_entry(id, revision, parsed, *unit_scale_m, *anchor)
        }
        EarthGeometry::Obj {
            source,
            y_up,
            unit_scale_m,
            anchor,
        } => {
            let parsed = crate::mesh_io::parse_obj_mesh(source, *y_up)
                .unwrap_or_else(|_| placeholder_fallback_mesh());
            build_glb_mesh_entry(id, revision, parsed, *unit_scale_m, *anchor)
        }
    }
}
