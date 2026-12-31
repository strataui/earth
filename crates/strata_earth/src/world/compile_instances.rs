use strata_render::camera64::DVec3;
use strata_render::scene3d::RetainedGeoInstance;
use strata_style::Color;

use crate::geodesy::SurfaceMorphParams;
use crate::scene_graph::{
    evaluate_polyline_world_points, resolve_polyline_radius_m, EntityId, EntityKind, EntityPart,
    GeoMarker, GeoOverlayPrimitive, GeoPolyline, GizmoAxis, GizmoMode, MarkerStyle, PartId,
    ResolvedEntityWorldTransform, SceneEntity,
};

use super::internal::{
    alloc_global_mesh_id, apply_entity_pixel_scale, compute_marker_world_scale,
    hash_entity_polyline, mat3_f64_to_f32, pbr_to_retained_instance, resolve_assembly_part_world,
    scale_mat3_cols, InstanceSlotKey, PrimitiveCacheKey,
};
use super::mesh_overlays::{
    build_bounding_box_beams_mesh, build_diamond_mesh, build_flat_disc_mesh,
    build_gizmo_rotate_axis, build_gizmo_scale_axis, build_gizmo_translate_axis,
    build_selection_ring_mesh,
};
use super::mesh_polylines::build_entity_polyline_mesh;
use super::mesh_primitives::build_beacon_pin_mesh;
use super::objects::EarthWorld;
use super::transforms::compute_object_transform;
use super::types::{EarthMeshId, EarthObjectId};

impl EarthWorld {
    fn ensure_marker_mesh_id(&mut self, marker: &GeoMarker, is_canon_2d: bool) -> EarthMeshId {
        match marker.style {
            MarkerStyle::Pin { height_m, radius_m } => {
                if is_canon_2d {
                    let r = radius_m.max(0.05);
                    self.ensure_cached_primitive(
                        PrimitiveCacheKey::FlatDisc {
                            r: r.to_bits(),
                            seg: 24,
                        },
                        |id| build_flat_disc_mesh(id, 1, r as f32, 24),
                    )
                } else {
                    let h = height_m.max(0.1);
                    let r = radius_m.max(0.05);
                    self.ensure_cached_primitive(
                        PrimitiveCacheKey::BeaconPin {
                            h: h.to_bits(),
                            r: r.to_bits(),
                        },
                        |id| build_beacon_pin_mesh(id, 1, h as f32, r as f32),
                    )
                }
            }
            MarkerStyle::Disc { radius_m } => {
                let r = radius_m.max(0.05);
                self.ensure_cached_primitive(
                    PrimitiveCacheKey::FlatDisc {
                        r: r.to_bits(),
                        seg: 24,
                    },
                    |id| build_flat_disc_mesh(id, 1, r as f32, 24),
                )
            }
            MarkerStyle::Diamond { size_m } => {
                let s = size_m.max(0.05);
                self.ensure_cached_primitive(
                    PrimitiveCacheKey::Diamond { s: s.to_bits() },
                    |id| build_diamond_mesh(id, 1, s as f32),
                )
            }
            MarkerStyle::CustomMesh(h) => EarthMeshId::from(h),
        }
    }

    pub(super) fn upsert_cached_instance(&mut self, key: InstanceSlotKey, inst: RetainedGeoInstance) {
        if let Some(&slot) = self.instance_slot_map.get(&key) {
            self.cached_instances[slot] = inst;
        } else {
            let slot = self.cached_instances.len();
            self.cached_instances.push(inst);
            self.cached_slot_keys.push(key);
            self.instance_slot_map.insert(key, slot);
        }
    }

    pub(super) fn remove_cached_instance(&mut self, key: InstanceSlotKey) {
        if let Some(slot) = self.instance_slot_map.remove(&key) {
            let last = self.cached_instances.len() - 1;
            self.cached_instances.swap_remove(slot);
            self.cached_slot_keys.swap_remove(slot);
            if slot < last {
                let moved_key = self.cached_slot_keys[slot];
                self.instance_slot_map.insert(moved_key, slot);
            }
        }
    }

    pub(super) fn remove_all_slots_for_entity(&mut self, eid: EntityId) {
        let keys: Vec<InstanceSlotKey> = self
            .cached_slot_keys
            .iter()
            .copied()
            .filter(|k| matches!(k, InstanceSlotKey::Entity(id, _) if *id == eid))
            .collect();
        for k in keys {
            self.remove_cached_instance(k);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn build_legacy_instance(
        &self,
        id: EarthObjectId,
        camera_eye_ecef: DVec3,
        viewport_h: f64,
        fov_y_deg: f64,
        elevation_enabled: bool,
        morph: SurfaceMorphParams,
        dem_sampler: &dyn Fn(f64, f64) -> f64,
    ) -> Option<RetainedGeoInstance> {
        let stored = self.objects.get(&id)?;
        if !stored.object.visible {
            return None;
        }
        let mesh = self.meshes.get(&stored.mesh_id)?;
        let tf = compute_object_transform(
            id,
            stored,
            mesh,
            camera_eye_ecef,
            viewport_h,
            fov_y_deg,
            elevation_enabled,
            morph,
            dem_sampler,
        );
        let mat = &stored.object.material;
        let base_color = [mat.color.r(), mat.color.g(), mat.color.b(), mat.color.a()];
        let emissive_scale = mat.emissive.a();
        let emissive_rgb = [
            mat.emissive.r() * emissive_scale,
            mat.emissive.g() * emissive_scale,
            mat.emissive.b() * emissive_scale,
        ];
        let accent_mix = stored
            .object
            .geometry()
            .map(|g| g.default_accent_mix())
            .unwrap_or(mesh.accent_mix);

        Some(RetainedGeoInstance {
            mesh_id: stored.mesh_id.0,
            anchor_ecef: tf.anchor_ecef,
            model_cols: mat3_f64_to_f32(tf.model_cols),
            base_color,
            emissive_rgb,
            roughness: mat.roughness,
            metalness: mat.metalness,
            unlit: mat.unlit,
            accent_mix,
            albedo_texture: mat.albedo_texture.clone(),
            cast_shadows: stored.object.cast_shadows,
            ..Default::default()
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn build_entity_instances(
        &mut self,
        eid: EntityId,
        camera_eye_ecef: DVec3,
        viewport_h: f64,
        fov_y_deg: f64,
        elevation_enabled: bool,
        morph: SurfaceMorphParams,
        dem_sampler: &dyn Fn(f64, f64) -> f64,
    ) -> Vec<(InstanceSlotKey, RetainedGeoInstance)> {
        let Some(ent) = self.entities.get(&eid).cloned() else {
            return Vec::new();
        };
        let Some(tf) = self.resolve_entity_world_transform(
            eid,
            camera_eye_ecef,
            elevation_enabled,
            morph,
            dem_sampler,
        ) else {
            return Vec::new();
        };
        if !tf.effective_visible {
            return Vec::new();
        }

        let map_2d = morph.map_2d_morph.clamp(0.0, 1.0);
        let is_canon_2d = crate::geodesy::is_canonical_2d_morph(map_2d)
            && morph.flat_blend >= crate::geodesy::CANONICAL_2D_MORPH_THRESHOLD;

        let mut out = Vec::new();
        match ent.kind {
            EntityKind::Group => {}
            EntityKind::Mesh { mesh, material } => {
                let mid = EarthMeshId::from(mesh);
                if let Some(entry) = self.meshes.get(&mid) {
                    let (cols, _) = apply_entity_pixel_scale(
                        tf.anchor_ecef,
                        tf.model_cols,
                        entry.local_radius_m,
                        ent.min_pixel_size,
                        camera_eye_ecef,
                        viewport_h,
                        fov_y_deg,
                        map_2d,
                        false,
                    );
                    let mat = self.materials.get(material).cloned().unwrap_or_default();
                    out.push((
                        InstanceSlotKey::Entity(eid, None),
                        pbr_to_retained_instance(
                            mid.0,
                            tf.anchor_ecef,
                            cols,
                            &mat,
                            entry.accent_mix,
                            ent.cast_shadows,
                            ent.receive_shadows,
                        ),
                    ));
                }
            }
            EntityKind::Assembly { ref parts } => {
                self.build_assembly_instances(
                    &mut out,
                    eid,
                    &ent,
                    &tf,
                    parts,
                    camera_eye_ecef,
                    viewport_h,
                    fov_y_deg,
                    map_2d,
                );
            }
            EntityKind::Polyline(ref poly) => {
                self.build_polyline_instance(
                    &mut out,
                    eid,
                    &ent,
                    poly,
                    camera_eye_ecef,
                    viewport_h,
                    fov_y_deg,
                    elevation_enabled,
                    morph,
                    is_canon_2d,
                    dem_sampler,
                );
            }
            EntityKind::Marker(ref marker) => {
                self.build_marker_instance(
                    &mut out,
                    eid,
                    &ent,
                    &tf,
                    marker,
                    camera_eye_ecef,
                    viewport_h,
                    fov_y_deg,
                    is_canon_2d,
                );
            }
            EntityKind::Overlay(ref ov) => {
                self.build_overlay_instances(
                    &mut out,
                    eid,
                    &tf,
                    ov,
                    camera_eye_ecef,
                    viewport_h,
                    fov_y_deg,
                );
            }
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn build_assembly_instances(
        &self,
        out: &mut Vec<(InstanceSlotKey, RetainedGeoInstance)>,
        eid: EntityId,
        ent: &SceneEntity,
        tf: &ResolvedEntityWorldTransform,
        parts: &[EntityPart],
        camera_eye_ecef: DVec3,
        viewport_h: f64,
        fov_y_deg: f64,
        map_2d: f64,
    ) {
        for part in parts {
            if !part.visible {
                continue;
            }
            let mid = EarthMeshId::from(part.mesh);
            let Some(entry) = self.meshes.get(&mid) else {
                continue;
            };
            let Some(part_tf) = resolve_assembly_part_world(tf, parts, part.id) else {
                continue;
            };
            if !part_tf.effective_visible {
                continue;
            }
            let (cols, _) = apply_entity_pixel_scale(
                part_tf.anchor_ecef,
                part_tf.model_cols,
                entry.local_radius_m,
                ent.min_pixel_size,
                camera_eye_ecef,
                viewport_h,
                fov_y_deg,
                map_2d,
                false,
            );
            let mat = self
                .materials
                .get(part.material)
                .cloned()
                .unwrap_or_default();
            out.push((
                InstanceSlotKey::Entity(eid, Some(part.id)),
                pbr_to_retained_instance(
                    mid.0,
                    part_tf.anchor_ecef,
                    cols,
                    &mat,
                    entry.accent_mix,
                    ent.cast_shadows && part.cast_shadows,
                    ent.receive_shadows && part.receive_shadows,
                ),
            ));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_polyline_instance(
        &mut self,
        out: &mut Vec<(InstanceSlotKey, RetainedGeoInstance)>,
        eid: EntityId,
        ent: &SceneEntity,
        poly: &GeoPolyline,
        camera_eye_ecef: DVec3,
        viewport_h: f64,
        fov_y_deg: f64,
        elevation_enabled: bool,
        morph: SurfaceMorphParams,
        is_canon_2d: bool,
        dem_sampler: &dyn Fn(f64, f64) -> f64,
    ) {
        let world_pts = evaluate_polyline_world_points(
            poly,
            camera_eye_ecef,
            elevation_enabled,
            morph,
            dem_sampler,
        );
        if world_pts.len() < 2 {
            return;
        }
        let min_dist = world_pts
            .iter()
            .map(|(p, _, _)| p.sub(camera_eye_ecef).length())
            .fold(f64::INFINITY, f64::min)
            .max(0.05);
        let radius_m = resolve_polyline_radius_m(poly.width, min_dist, viewport_h, fov_y_deg);
        let anchor = world_pts[0].0;
        let sig = hash_entity_polyline(&world_pts, radius_m, is_canon_2d);
        let mesh_id = match self.entity_dynamic_meshes.get(&eid).copied() {
            Some((mid, old_sig)) if old_sig == sig && self.meshes.contains_key(&mid) => mid,
            Some((mid, _)) => {
                let prev_rev = self
                    .meshes
                    .get(&mid)
                    .map(|m| m.asset.revision)
                    .unwrap_or(1);
                let entry = build_entity_polyline_mesh(
                    mid.0,
                    prev_rev.wrapping_add(1),
                    &world_pts,
                    radius_m,
                    is_canon_2d,
                );
                self.meshes.insert(mid, entry);
                self.entity_dynamic_meshes.insert(eid, (mid, sig));
                self.meshes_revision = self.meshes_revision.wrapping_add(1);
                self.cached_asset_list = None;
                mid
            }
            None => {
                let mid = alloc_global_mesh_id();
                let entry = build_entity_polyline_mesh(mid.0, 1, &world_pts, radius_m, is_canon_2d);
                self.meshes.insert(mid, entry);
                self.entity_dynamic_meshes.insert(eid, (mid, sig));
                self.meshes_revision = self.meshes_revision.wrapping_add(1);
                self.cached_asset_list = None;
                mid
            }
        };
        let mat = self
            .materials
            .get(poly.material)
            .cloned()
            .unwrap_or_default();
        out.push((
            InstanceSlotKey::Entity(eid, None),
            pbr_to_retained_instance(
                mesh_id.0,
                [anchor.x, anchor.y, anchor.z],
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                &mat,
                0.0,
                false,
                ent.receive_shadows,
            ),
        ));
    }

    #[allow(clippy::too_many_arguments)]
    fn build_marker_instance(
        &mut self,
        out: &mut Vec<(InstanceSlotKey, RetainedGeoInstance)>,
        eid: EntityId,
        ent: &SceneEntity,
        tf: &ResolvedEntityWorldTransform,
        marker: &GeoMarker,
        camera_eye_ecef: DVec3,
        viewport_h: f64,
        fov_y_deg: f64,
        is_canon_2d: bool,
    ) {
        let mid = self.ensure_marker_mesh_id(marker, is_canon_2d);
        if let Some(entry) = self.meshes.get(&mid) {
            let marker_scale = compute_marker_world_scale(
                marker,
                tf.anchor_ecef,
                entry.local_radius_m,
                camera_eye_ecef,
                viewport_h,
                fov_y_deg,
            );
            let cols = scale_mat3_cols(
                tf.model_cols,
                marker_scale,
                marker_scale,
                if is_canon_2d {
                    (marker_scale * 0.02).max(1e-4)
                } else {
                    marker_scale
                },
            );
            let mat = self
                .materials
                .get(marker.material)
                .cloned()
                .unwrap_or_default();
            out.push((
                InstanceSlotKey::Entity(eid, None),
                pbr_to_retained_instance(
                    mid.0,
                    tf.anchor_ecef,
                    cols,
                    &mat,
                    entry.accent_mix,
                    !is_canon_2d && ent.cast_shadows,
                    ent.receive_shadows,
                ),
            ));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_overlay_instances(
        &mut self,
        out: &mut Vec<(InstanceSlotKey, RetainedGeoInstance)>,
        eid: EntityId,
        tf: &ResolvedEntityWorldTransform,
        ov: &GeoOverlayPrimitive,
        camera_eye_ecef: DVec3,
        viewport_h: f64,
        fov_y_deg: f64,
    ) {
        let dist_m = DVec3::new(tf.anchor_ecef[0], tf.anchor_ecef[1], tf.anchor_ecef[2])
            .sub(camera_eye_ecef)
            .length()
            .max(0.05);
        let mpp = (2.0 * dist_m * (fov_y_deg.to_radians() * 0.5).tan()) / viewport_h.max(1.0);

        match ov {
            GeoOverlayPrimitive::SelectionRing {
                inner_radius_m,
                outer_radius_m,
                segments,
                screen_thickness_px,
                material,
            } => {
                let min_thick = if *screen_thickness_px > 0.0 {
                    (*screen_thickness_px as f64) * mpp
                } else {
                    0.0
                };
                let ri = inner_radius_m.max(0.01);
                let ro = outer_radius_m.max(ri + 0.02).max(ri + min_thick);
                let seg = (*segments).max(12);
                let key = PrimitiveCacheKey::SelectionRing {
                    ri: ri.to_bits(),
                    ro: ro.to_bits(),
                    seg,
                };
                let mid = self.ensure_cached_primitive(key, |id| {
                    build_selection_ring_mesh(id, 1, ri as f32, ro as f32, seg)
                });
                let mat = self.materials.get(*material).cloned().unwrap_or_default();
                out.push((
                    InstanceSlotKey::Entity(eid, None),
                    pbr_to_retained_instance(
                        mid.0,
                        tf.anchor_ecef,
                        tf.model_cols,
                        &mat,
                        0.0,
                        false,
                        false,
                    ),
                ));
            }
            GeoOverlayPrimitive::BoundingBoxHighlight {
                half_extents_m,
                line_thickness_px,
                min_line_m,
                material,
            } => {
                let thick = if *line_thickness_px > 0.0 {
                    ((*line_thickness_px as f64) * mpp).max(*min_line_m)
                } else {
                    min_line_m.max(0.01)
                };
                let thick_q = (thick * 100.0).round() as u64;
                let sig = half_extents_m[0].to_bits()
                    ^ half_extents_m[1].to_bits().rotate_left(17)
                    ^ half_extents_m[2].to_bits().rotate_left(33)
                    ^ thick_q.rotate_left(49);
                let mesh_id = match self.entity_dynamic_meshes.get(&eid).copied() {
                    Some((mid, old_sig)) if old_sig == sig && self.meshes.contains_key(&mid) => mid,
                    Some((mid, _)) => {
                        let prev_rev = self
                            .meshes
                            .get(&mid)
                            .map(|m| m.asset.revision)
                            .unwrap_or(1);
                        let entry = build_bounding_box_beams_mesh(
                            mid.0,
                            prev_rev.wrapping_add(1),
                            *half_extents_m,
                            thick as f32,
                        );
                        self.meshes.insert(mid, entry);
                        self.entity_dynamic_meshes.insert(eid, (mid, sig));
                        self.meshes_revision = self.meshes_revision.wrapping_add(1);
                        self.cached_asset_list = None;
                        mid
                    }
                    None => {
                        let mid = alloc_global_mesh_id();
                        let entry = build_bounding_box_beams_mesh(
                            mid.0,
                            1,
                            *half_extents_m,
                            thick as f32,
                        );
                        self.meshes.insert(mid, entry);
                        self.entity_dynamic_meshes.insert(eid, (mid, sig));
                        self.meshes_revision = self.meshes_revision.wrapping_add(1);
                        self.cached_asset_list = None;
                        mid
                    }
                };
                let mat = self.materials.get(*material).cloned().unwrap_or_default();
                out.push((
                    InstanceSlotKey::Entity(eid, None),
                    pbr_to_retained_instance(
                        mesh_id.0,
                        tf.anchor_ecef,
                        tf.model_cols,
                        &mat,
                        0.0,
                        false,
                        false,
                    ),
                ));
            }
            GeoOverlayPrimitive::TransformGizmo {
                mode,
                size_px,
                min_size_m,
                active_axis,
                x_material,
                y_material,
                z_material,
            } => {
                let scale = if *size_px > 0.0 {
                    ((*size_px as f64) * mpp).max(*min_size_m)
                } else {
                    min_size_m.max(0.1)
                };
                let cols = scale_mat3_cols(tf.model_cols, scale, scale, scale);
                let axes = [
                    (0u8, GizmoAxis::X, PartId::GIZMO_X, *x_material),
                    (1u8, GizmoAxis::Y, PartId::GIZMO_Y, *y_material),
                    (2u8, GizmoAxis::Z, PartId::GIZMO_Z, *z_material),
                ];
                for (axis_idx, axis, part_id, mat_h) in axes {
                    let key = match mode {
                        GizmoMode::Translate => PrimitiveCacheKey::GizmoTranslateAxis(axis_idx),
                        GizmoMode::Rotate => PrimitiveCacheKey::GizmoRotateAxis(axis_idx),
                        GizmoMode::Scale => PrimitiveCacheKey::GizmoScaleAxis(axis_idx),
                    };
                    let mid = self.ensure_cached_primitive(key, |id| match mode {
                        GizmoMode::Translate => build_gizmo_translate_axis(id, 1, axis_idx),
                        GizmoMode::Rotate => build_gizmo_rotate_axis(id, 1, axis_idx),
                        GizmoMode::Scale => build_gizmo_scale_axis(id, 1, axis_idx),
                    });
                    let mut mat = self.materials.get(mat_h).cloned().unwrap_or_default();
                    if *active_axis == Some(axis) {
                        mat = mat.with_emissive(Color::rgb(255, 255, 180));
                        mat.unlit = true;
                    }
                    out.push((
                        InstanceSlotKey::Entity(eid, Some(part_id)),
                        pbr_to_retained_instance(
                            mid.0,
                            tf.anchor_ecef,
                            cols,
                            &mat,
                            0.0,
                            false,
                            false,
                        ),
                    ));
                }
            }
        }
    }
}
