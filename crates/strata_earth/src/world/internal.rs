use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use strata_render::camera64::DVec3;
use strata_render::scene3d::{RetainedGeoInstance, RetainedMeshAsset};
use strata_style::Color;

use crate::bvh::MeshBvh;
use crate::geodesy::{AltitudeMode, GeoPosition, Geodetic, LocalFrame, SurfaceMorphParams};
use crate::scene_graph::{
    local_rot_scale_mat3, mat3_mul, mat3_transform_vec, resolve_relative_geodetic, EntityId,
    EntityKind, EntityPart, GeoMarker, GeoOverlayPrimitive, PartId, PbrMaterial, PolylineWidth,
    ResolvedEntityWorldTransform, SceneEntity,
};

use super::geometry::EarthGeometry;
use super::types::{EarthMaterial, EarthMeshId, EarthObject, EarthObjectId, ObjectAnchor};

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(super) enum PrimitiveCacheKey {
    Box {
        w: u64,
        d: u64,
        h: u64,
        anchor: ObjectAnchor,
    },
    Sphere {
        r: u64,
        seg: u32,
        rings: u32,
        anchor: ObjectAnchor,
    },
    Cylinder {
        rt: u64,
        rb: u64,
        h: u64,
        seg: u32,
        anchor: ObjectAnchor,
    },
    Cone {
        r: u64,
        h: u64,
        seg: u32,
        anchor: ObjectAnchor,
    },
    Capsule {
        r: u64,
        l: u64,
        seg: u32,
        anchor: ObjectAnchor,
    },
    Ellipsoid {
        rx: u64,
        ry: u64,
        rz: u64,
        seg: u32,
        rings: u32,
        anchor: ObjectAnchor,
    },
    Plane {
        w: u64,
        d: u64,
        sx: u32,
        sy: u32,
    },
    BeaconPin {
        h: u64,
        r: u64,
    },
    FlatDisc {
        r: u64,
        seg: u32,
    },
    Diamond {
        s: u64,
    },
    SelectionRing {
        ri: u64,
        ro: u64,
        seg: u32,
    },
    GizmoTranslateAxis(u8),
    GizmoRotateAxis(u8),
    GizmoScaleAxis(u8),
}

impl PrimitiveCacheKey {
    pub(super) fn from_geometry(geom: &EarthGeometry) -> Option<Self> {
        match *geom {
            EarthGeometry::Box {
                width_m,
                depth_m,
                height_m,
                anchor,
            } => Some(Self::Box {
                w: width_m.to_bits(),
                d: depth_m.to_bits(),
                h: height_m.to_bits(),
                anchor,
            }),
            EarthGeometry::Sphere {
                radius_m,
                segments,
                rings,
                anchor,
            } => Some(Self::Sphere {
                r: radius_m.to_bits(),
                seg: segments,
                rings,
                anchor,
            }),
            EarthGeometry::Cylinder {
                radius_top_m,
                radius_bottom_m,
                height_m,
                segments,
                anchor,
            } => Some(Self::Cylinder {
                rt: radius_top_m.to_bits(),
                rb: radius_bottom_m.to_bits(),
                h: height_m.to_bits(),
                seg: segments,
                anchor,
            }),
            EarthGeometry::Cone {
                radius_m,
                height_m,
                segments,
                anchor,
            } => Some(Self::Cone {
                r: radius_m.to_bits(),
                h: height_m.to_bits(),
                seg: segments,
                anchor,
            }),
            EarthGeometry::Capsule {
                radius_m,
                length_m,
                segments,
                anchor,
            } => Some(Self::Capsule {
                r: radius_m.to_bits(),
                l: length_m.to_bits(),
                seg: segments,
                anchor,
            }),
            EarthGeometry::Ellipsoid {
                radius_x_m,
                radius_y_m,
                radius_z_m,
                segments,
                rings,
                anchor,
            } => Some(Self::Ellipsoid {
                rx: radius_x_m.to_bits(),
                ry: radius_y_m.to_bits(),
                rz: radius_z_m.to_bits(),
                seg: segments,
                rings,
                anchor,
            }),
            EarthGeometry::Plane {
                width_m,
                depth_m,
                subdivisions_x,
                subdivisions_y,
            } => Some(Self::Plane {
                w: width_m.to_bits(),
                d: depth_m.to_bits(),
                sx: subdivisions_x,
                sy: subdivisions_y,
            }),
            EarthGeometry::BeaconPin { height_m, radius_m } => Some(Self::BeaconPin {
                h: height_m.to_bits(),
                r: radius_m.to_bits(),
            }),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct CompiledMeshEntry {
    pub asset: Arc<RetainedMeshAsset>,
    pub local_aabb_min: [f32; 3],
    pub local_aabb_max: [f32; 3],
    pub local_radius_m: f64,
    pub accent_mix: f32,
    pub bvh: MeshBvh,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum InstanceSlotKey {
    Legacy(EarthObjectId),
    Entity(EntityId, Option<PartId>),
}

/// Resolved pickable item yielded by [`EarthWorld::collect_pickable_items`] for exact raycasting.
#[derive(Debug, Clone)]
pub(crate) enum PickableItemKind {
    Mesh {
        mesh_id: EarthMeshId,
        anchor_ecef: [f64; 3],
        model_cols: [[f64; 3]; 3],
        local_aabb_min: [f32; 3],
        local_aabb_max: [f32; 3],
        world_bounding_radius_m: f64,
        geodetic: Geodetic,
        is_marker: bool,
        is_overlay: bool,
    },
    Polyline {
        world_points: Vec<(DVec3, Geodetic, LocalFrame)>,
        radius_m: f64,
    },
}

#[derive(Debug, Clone)]
pub(crate) struct PickableSceneItem {
    pub entity_id: EntityId,
    pub part_id: Option<PartId>,
    pub layer_mask: u32,
    pub pickable: bool,
    pub kind: PickableItemKind,
}

#[derive(Debug, Clone)]
pub(super) struct StoredObject {
    pub(super) object: EarthObject,
    pub(super) mesh_id: EarthMeshId,
    pub(super) dynamic_polyline: Option<(Vec<GeoPosition>, f64, u64)>,
}

static NEXT_GLOBAL_MESH_ID: AtomicU64 = AtomicU64::new(1);

#[inline]
pub(super) fn alloc_global_mesh_id() -> EarthMeshId {
    EarthMeshId(NEXT_GLOBAL_MESH_ID.fetch_add(1, Ordering::Relaxed))
}

pub(super) fn extract_glb_material(parsed: &crate::gltf::WeatherMesh) -> EarthMaterial {
    EarthMaterial {
        color: Color::rgba(
            (parsed.base_color_factor[0].clamp(0.0, 1.0) * 255.0).round() as u8,
            (parsed.base_color_factor[1].clamp(0.0, 1.0) * 255.0).round() as u8,
            (parsed.base_color_factor[2].clamp(0.0, 1.0) * 255.0).round() as u8,
            (parsed.base_color_factor[3].clamp(0.0, 1.0) * 255.0).round() as u8,
        ),
        roughness: parsed.roughness_factor,
        metalness: parsed.metallic_factor,
        emissive: Color::rgba(
            (parsed.emissive_factor[0].clamp(0.0, 1.0) * 255.0).round() as u8,
            (parsed.emissive_factor[1].clamp(0.0, 1.0) * 255.0).round() as u8,
            (parsed.emissive_factor[2].clamp(0.0, 1.0) * 255.0).round() as u8,
            if parsed.emissive_factor.iter().any(|&c| c > 1e-4) {
                255
            } else {
                0
            },
        ),
        unlit: false,
        albedo_texture: parsed.albedo_texture.clone(),
    }
}

pub(super) fn polyline_state_hash(
    points: &[GeoPosition],
    radius_m: f64,
    elevation_enabled: bool,
    morph: SurfaceMorphParams,
    dem_sampler: &dyn Fn(f64, f64) -> f64,
) -> u64 {
    let mut h = 0xcbf29ce484222325_u64 ^ radius_m.to_bits() ^ u64::from(elevation_enabled);
    h = h.wrapping_mul(0x100000001b3) ^ morph.flat_blend.to_bits();
    h = h.wrapping_mul(0x100000001b3) ^ morph.map_2d_morph.to_bits();
    for p in points {
        let terr = match p.altitude_mode {
            AltitudeMode::Terrain if elevation_enabled => dem_sampler(p.lat_deg, p.lon_deg),
            _ => 0.0,
        };
        let resolved_q = (p.resolve_height_m(elevation_enabled, terr) * 100.0).round() as i64;
        h = h.wrapping_mul(0x100000001b3) ^ p.lat_deg.to_bits();
        h = h.wrapping_mul(0x100000001b3) ^ p.lon_deg.to_bits();
        h = h.wrapping_mul(0x100000001b3) ^ (resolved_q as u64);
    }
    h
}

pub(super) fn entity_is_screen_sized(e: &SceneEntity) -> bool {
    if e.min_pixel_size > 0.0 {
        return true;
    }
    match &e.kind {
        EntityKind::Polyline(p) => !matches!(p.width, PolylineWidth::WorldMeters(_)),
        EntityKind::Marker(m) => m.size_px > 0.0,
        EntityKind::Overlay(GeoOverlayPrimitive::SelectionRing {
            screen_thickness_px,
            ..
        }) => *screen_thickness_px > 0.0,
        EntityKind::Overlay(GeoOverlayPrimitive::BoundingBoxHighlight {
            line_thickness_px,
            ..
        }) => *line_thickness_px > 0.0,
        EntityKind::Overlay(GeoOverlayPrimitive::TransformGizmo { size_px, .. }) => *size_px > 0.0,
        _ => false,
    }
}

#[inline]
pub(super) fn mat3_f64_to_f32(cols: [[f64; 3]; 3]) -> [[f32; 3]; 3] {
    [
        [cols[0][0] as f32, cols[0][1] as f32, cols[0][2] as f32],
        [cols[1][0] as f32, cols[1][1] as f32, cols[1][2] as f32],
        [cols[2][0] as f32, cols[2][1] as f32, cols[2][2] as f32],
    ]
}

#[inline]
pub(super) fn scale_mat3_cols(cols: [[f64; 3]; 3], sx: f64, sy: f64, sz: f64) -> [[f64; 3]; 3] {
    [
        [cols[0][0] * sx, cols[0][1] * sx, cols[0][2] * sx],
        [cols[1][0] * sy, cols[1][1] * sy, cols[1][2] * sy],
        [cols[2][0] * sz, cols[2][1] * sz, cols[2][2] * sz],
    ]
}

#[inline]
pub(super) fn max_col_scale(cols: [[f64; 3]; 3]) -> f64 {
    let l0 = (cols[0][0] * cols[0][0] + cols[0][1] * cols[0][1] + cols[0][2] * cols[0][2]).sqrt();
    let l1 = (cols[1][0] * cols[1][0] + cols[1][1] * cols[1][1] + cols[1][2] * cols[1][2]).sqrt();
    let l2 = (cols[2][0] * cols[2][0] + cols[2][1] * cols[2][1] + cols[2][2] * cols[2][2]).sqrt();
    l0.max(l1).max(l2).max(1e-6)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn apply_entity_pixel_scale(
    anchor_ecef: [f64; 3],
    model_cols: [[f64; 3]; 3],
    local_radius_m: f64,
    min_pixel_size: f32,
    camera_eye_ecef: DVec3,
    viewport_h: f64,
    fov_y_deg: f64,
    map_2d: f64,
    flatten_2d_strict: bool,
) -> ([[f64; 3]; 3], f64) {
    let max_s = max_col_scale(model_cols);
    let phys_r = (local_radius_m * max_s).max(0.05);
    let mut boost = 1.0_f64;
    if min_pixel_size > 0.0 && viewport_h > 1.0 {
        let dist_m = DVec3::new(anchor_ecef[0], anchor_ecef[1], anchor_ecef[2])
            .sub(camera_eye_ecef)
            .length()
            .max(0.05);
        let mpp = (2.0 * dist_m * (fov_y_deg.to_radians() * 0.5).tan()) / viewport_h.max(1.0);
        let min_diam = (min_pixel_size as f64) * mpp;
        let phys_diam = (phys_r * 2.0).max(1e-4);
        if min_diam > phys_diam {
            boost = min_diam / phys_diam;
        }
    }
    let sz_factor = if flatten_2d_strict {
        1.0 - 0.98 * map_2d
    } else {
        1.0 - 0.72 * map_2d
    };
    let cols = scale_mat3_cols(model_cols, boost, boost, boost * sz_factor);
    (cols, phys_r * boost)
}

pub(super) fn compute_marker_world_scale(
    marker: &GeoMarker,
    anchor_ecef: [f64; 3],
    local_radius_m: f64,
    camera_eye_ecef: DVec3,
    viewport_h: f64,
    fov_y_deg: f64,
) -> f64 {
    if marker.size_px <= 0.0 || viewport_h <= 1.0 {
        return 1.0;
    }
    let dist_m = DVec3::new(anchor_ecef[0], anchor_ecef[1], anchor_ecef[2])
        .sub(camera_eye_ecef)
        .length()
        .max(0.05);
    let mpp = (2.0 * dist_m * (fov_y_deg.to_radians() * 0.5).tan()) / viewport_h.max(1.0);
    let target_diam_m =
        ((marker.size_px as f64) * mpp).clamp(marker.min_world_m, marker.max_world_m);
    let base_diam_m = (local_radius_m * 2.0).max(1e-3);
    (target_diam_m / base_diam_m).max(1e-4)
}

pub(super) fn resolve_assembly_part_world(
    root_tf: &ResolvedEntityWorldTransform,
    parts: &[EntityPart],
    target_part_id: PartId,
) -> Option<ResolvedEntityWorldTransform> {
    let mut chain = Vec::with_capacity(8);
    let mut cur = Some(target_part_id);
    let limit = parts.len().max(1);
    while let Some(pid) = cur {
        if chain.len() > limit {
            return None;
        }
        let part = parts.iter().find(|p| p.id == pid)?;
        chain.push(part);
        cur = part.parent_part;
    }
    chain.reverse();

    let mut anchor = DVec3::new(
        root_tf.anchor_ecef[0],
        root_tf.anchor_ecef[1],
        root_tf.anchor_ecef[2],
    );
    let mut cols = root_tf.model_cols;
    let mut eff_vis = root_tf.effective_visible;
    let mut eff_pick = root_tf.effective_pickable;
    let frame = LocalFrame::at(root_tf.geodetic.lat_deg, root_tf.geodetic.lon_deg);
    let mut geo = root_tf.geodetic;

    for part in chain {
        eff_vis = eff_vis && part.visible;
        eff_pick = eff_pick && part.pickable;
        let off_world = mat3_transform_vec(cols, part.local_offset_m);
        anchor = anchor.add(off_world);
        geo = resolve_relative_geodetic(geo, cols, frame, part.local_offset_m);
        let local_rs = local_rot_scale_mat3(part.local_rotation, part.local_scale);
        cols = mat3_mul(cols, local_rs);
    }

    Some(ResolvedEntityWorldTransform {
        entity_id: root_tf.entity_id,
        part_id: Some(target_part_id),
        geodetic: geo,
        terrain_elevation_m: root_tf.terrain_elevation_m,
        anchor_ecef: [anchor.x, anchor.y, anchor.z],
        model_cols: cols,
        effective_visible: eff_vis,
        effective_pickable: eff_pick,
        effective_layer_mask: root_tf.effective_layer_mask,
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn pbr_to_retained_instance(
    mesh_id: u64,
    anchor_ecef: [f64; 3],
    model_cols: [[f64; 3]; 3],
    mat: &PbrMaterial,
    accent_mix: f32,
    cast_shadows: bool,
    receive_shadows: bool,
) -> RetainedGeoInstance {
    let base_color = [
        mat.base_color.r(),
        mat.base_color.g(),
        mat.base_color.b(),
        mat.base_color.a(),
    ];
    let emissive_rgb = mat.emissive_rgb_hdr();
    RetainedGeoInstance {
        mesh_id,
        anchor_ecef,
        model_cols: mat3_f64_to_f32(model_cols),
        base_color,
        emissive_rgb,
        roughness: mat.roughness,
        metalness: mat.metallic,
        unlit: mat.unlit,
        accent_mix,
        alpha_mode: mat.alpha_mode,
        alpha_cutoff: mat.alpha_cutoff,
        ao_strength: mat.ao_strength,
        normal_scale: mat.normal_scale,
        ior: mat.ior,
        specular_factor: mat.specular_factor,
        specular_color: mat.specular_color,
        albedo_texture: mat.albedo_texture.clone(),
        normal_texture: mat.normal_texture.clone(),
        metallic_roughness_texture: mat.metallic_roughness_texture.clone(),
        ao_texture: mat.ao_texture.clone(),
        emissive_texture: mat.emissive_texture.clone(),
        clearcoat: mat.clearcoat,
        clearcoat_roughness: mat.clearcoat_roughness,
        clearcoat_normal_scale: mat.clearcoat_normal_scale,
        clearcoat_texture: mat.clearcoat_texture.clone(),
        anisotropy: mat.anisotropy,
        anisotropy_rotation_rad: mat.anisotropy_rotation_rad,
        anisotropy_texture: mat.anisotropy_texture.clone(),
        sheen_color: mat.sheen_color,
        sheen_roughness: mat.sheen_roughness,
        sheen_texture: mat.sheen_texture.clone(),
        transmission: mat.transmission,
        thickness: mat.thickness,
        attenuation_color: mat.attenuation_color,
        attenuation_distance: mat.attenuation_distance,
        transmission_texture: mat.transmission_texture.clone(),
        subsurface: mat.subsurface,
        subsurface_color: mat.subsurface_color,
        subsurface_radius: mat.subsurface_radius,
        iridescence: mat.iridescence,
        iridescence_ior: mat.iridescence_ior,
        iridescence_thickness_nm: mat.iridescence_thickness_nm,
        height_scale: mat.height_scale,
        height_texture: mat.height_texture.clone(),
        uv_offset: mat.uv_offset,
        uv_scale: mat.uv_scale,
        uv_rotation_rad: mat.uv_rotation_rad,
        wireframe: mat.wireframe,
        double_sided: mat.double_sided,
        cast_shadows,
        receive_shadows,
    }
}

pub(super) fn compute_morph_compile_sig(morph: SurfaceMorphParams) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut mix = |v: u64| {
        h ^= v;
        h = h.wrapping_mul(0x100_0000_01b3);
    };
    mix(morph.flat_blend.to_bits());
    mix(morph.map_2d_morph.to_bits());
    mix((morph.focus.lat_deg * 1e4).round() as i64 as u64);
    mix((morph.focus.lon_deg * 1e4).round() as i64 as u64);
    mix(morph.projection as u64);
    h
}

pub(super) fn hash_entity_polyline(
    world_pts: &[(DVec3, Geodetic, LocalFrame)],
    radius_m: f64,
    is_canon_2d: bool,
) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ u64::from(is_canon_2d);
    let r_q = (radius_m * 100.0).round() as u64;
    h = h.wrapping_mul(0x100_0000_01b3) ^ r_q;
    h = h.wrapping_mul(0x100_0000_01b3) ^ (world_pts.len() as u64);
    for (p, _, _) in world_pts {
        h = h.wrapping_mul(0x100_0000_01b3) ^ ((p.x * 10.0).round() as i64 as u64);
        h = h.wrapping_mul(0x100_0000_01b3) ^ ((p.y * 10.0).round() as i64 as u64);
        h = h.wrapping_mul(0x100_0000_01b3) ^ ((p.z * 10.0).round() as i64 as u64);
    }
    h
}
