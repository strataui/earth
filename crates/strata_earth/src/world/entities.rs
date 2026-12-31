use crate::geodesy::GeoPosition;
use crate::scene_graph::{
    EntityId, EntityKind, EntityPart, GeoMarker, GeoOverlayPrimitive, GeoPolyline, GeoRotation,
    GeoTransform, GizmoAxis, GizmoMode, MaterialHandle, MeshHandle, PartId, PbrMaterial,
    SceneEntity, DEFAULT_ENTITY_LAYER_MASK,
};

use super::geometry::EarthGeometry;
use super::internal::{alloc_global_mesh_id, extract_glb_material, InstanceSlotKey};
use super::mesh_builders::build_glb_mesh_entry;
use super::objects::EarthWorld;
use super::types::ObjectAnchor;

impl EarthWorld {
    // -------------------------------------------------------------------------
    // Modern Retained Hierarchical Geospatial Scene Graph API (Pillar 2)
    // -------------------------------------------------------------------------

    /// Registers and pins a deduplicated [`MeshHandle`] from an [`EarthGeometry`] primitive or mesh.
    pub fn register_mesh_handle(&mut self, geometry: EarthGeometry) -> MeshHandle {
        MeshHandle::from(self.register_mesh(geometry))
    }

    /// Parses, registers, and pins a binary or ASCII `.stl` mesh asset and returns its [`MeshHandle`].
    pub fn register_stl(
        &mut self,
        bytes: &[u8],
        unit_scale_m: f64,
        anchor: ObjectAnchor,
    ) -> Result<MeshHandle, String> {
        let parsed = crate::mesh_io::parse_stl_mesh(bytes)?;
        let id = alloc_global_mesh_id();
        let entry = build_glb_mesh_entry(id.0, 1, parsed, unit_scale_m, anchor);
        self.meshes.insert(id, entry);
        self.pinned_meshes.insert(id);
        self.meshes_revision = self.meshes_revision.wrapping_add(1);
        self.cached_asset_list = None;
        Ok(MeshHandle::from(id))
    }

    /// Parses, registers, and pins a Wavefront `.obj` mesh asset and returns its [`MeshHandle`].
    pub fn register_obj(
        &mut self,
        obj_text: &str,
        y_up: bool,
        unit_scale_m: f64,
        anchor: ObjectAnchor,
    ) -> Result<MeshHandle, String> {
        let parsed = crate::mesh_io::parse_obj_mesh(obj_text, y_up)?;
        let id = alloc_global_mesh_id();
        let entry = build_glb_mesh_entry(id.0, 1, parsed, unit_scale_m, anchor);
        self.meshes.insert(id, entry);
        self.pinned_meshes.insert(id);
        self.meshes_revision = self.meshes_revision.wrapping_add(1);
        self.cached_asset_list = None;
        Ok(MeshHandle::from(id))
    }

    /// Parses, registers, and pins a glTF 2.0 `.glb` asset, returning deduplicated [`MeshHandle`]
    /// and [`MaterialHandle`].
    pub fn register_glb_handle(
        &mut self,
        bytes: &[u8],
        unit_scale_m: f64,
        anchor: ObjectAnchor,
    ) -> Result<(MeshHandle, MaterialHandle), String> {
        let (mid, mat) = self.register_glb_with_material(bytes, unit_scale_m, anchor)?;
        let mh = self.materials.register_dedup(PbrMaterial::from(mat));
        Ok((MeshHandle::from(mid), mh))
    }

    /// Parses, registers, and pins a JSON `.gltf` asset (with embedded base64 buffer or optional
    /// external binary slice), returning [`MeshHandle`] and [`MaterialHandle`].
    pub fn register_gltf_json(
        &mut self,
        gltf_json: &str,
        external_bin: Option<&[u8]>,
        unit_scale_m: f64,
        anchor: ObjectAnchor,
    ) -> Result<(MeshHandle, MaterialHandle), String> {
        let parsed = crate::mesh_io::parse_gltf_json_mesh(gltf_json, external_bin)?;
        let mat = extract_glb_material(&parsed);
        let id = alloc_global_mesh_id();
        let entry = build_glb_mesh_entry(id.0, 1, parsed, unit_scale_m, anchor);
        self.meshes.insert(id, entry);
        self.pinned_meshes.insert(id);
        self.meshes_revision = self.meshes_revision.wrapping_add(1);
        self.cached_asset_list = None;
        let mh = self.materials.register_dedup(PbrMaterial::from(mat));
        Ok((MeshHandle::from(id), mh))
    }

    /// Registers a deduplicated [`PbrMaterial`] and returns its shared [`MaterialHandle`].
    pub fn register_material(&mut self, material: PbrMaterial) -> MaterialHandle {
        self.materials.register_dedup(material)
    }

    /// Registers a unique mutable [`PbrMaterial`] handle (not merged with identical materials).
    pub fn register_material_unique(&mut self, material: PbrMaterial) -> MaterialHandle {
        self.materials.register_unique(material)
    }

    /// Reads a registered [`PbrMaterial`] by handle.
    #[inline]
    pub fn material(&self, handle: MaterialHandle) -> Option<&PbrMaterial> {
        self.materials.get(handle)
    }

    /// Updates a registered [`PbrMaterial`] in place, marking only entities referencing `handle`
    /// dirty for incremental GPU buffer updates.
    pub fn update_material(&mut self, handle: MaterialHandle, material: PbrMaterial) -> bool {
        if !self.materials.update(handle, material) {
            return false;
        }
        let affected: Vec<EntityId> = self
            .entities
            .iter()
            .filter_map(|(&eid, ent)| {
                let uses = match &ent.kind {
                    EntityKind::Group => false,
                    EntityKind::Mesh { material: m, .. } => *m == handle,
                    EntityKind::Assembly { parts } => parts.iter().any(|p| p.material == handle),
                    EntityKind::Polyline(p) => p.material == handle,
                    EntityKind::Marker(m) => m.material == handle,
                    EntityKind::Overlay(ov) => match ov {
                        GeoOverlayPrimitive::SelectionRing { material: m, .. } => *m == handle,
                        GeoOverlayPrimitive::BoundingBoxHighlight { material: m, .. } => {
                            *m == handle
                        }
                        GeoOverlayPrimitive::TransformGizmo {
                            x_material,
                            y_material,
                            z_material,
                            ..
                        } => *x_material == handle || *y_material == handle || *z_material == handle,
                    },
                };
                if uses {
                    Some(eid)
                } else {
                    None
                }
            })
            .collect();
        for eid in affected {
            self.dirty_entities.insert(eid);
        }
        self.cached_sorted_instances = None;
        self.revision = self.revision.wrapping_add(1);
        true
    }

    /// Spawns a hierarchical [`SceneEntity`] with `transform` and `kind`.
    pub fn spawn_entity(&mut self, transform: GeoTransform, kind: EntityKind) -> EntityId {
        let id = EntityId(self.next_object_id);
        self.next_object_id += 1;
        let entity = SceneEntity {
            id,
            name: None,
            parent: None,
            children: Vec::new(),
            transform,
            kind,
            visible: true,
            pickable: true,
            layer_mask: DEFAULT_ENTITY_LAYER_MASK,
            cast_shadows: true,
            receive_shadows: true,
            min_pixel_size: 0.0,
            label: None,
        };
        self.entities.insert(id, entity);
        self.dirty_entities.insert(id);
        self.cached_sorted_instances = None;
        self.revision = self.revision.wrapping_add(1);
        id
    }

    /// Spawns a transform-only group container entity (no mesh).
    pub fn spawn_group(&mut self, transform: GeoTransform) -> EntityId {
        self.spawn_entity(transform, EntityKind::Group)
    }

    /// Spawns an instanced mesh entity referencing deduplicated [`MeshHandle`] and [`MaterialHandle`].
    pub fn spawn_mesh(
        &mut self,
        transform: GeoTransform,
        mesh: MeshHandle,
        material: MaterialHandle,
    ) -> EntityId {
        self.spawn_entity(transform, EntityKind::Mesh { mesh, material })
    }

    /// Spawns a multi-part articulated assembly entity whose sub-parts update via local transforms.
    pub fn spawn_assembly(&mut self, transform: GeoTransform, parts: Vec<EntityPart>) -> EntityId {
        self.spawn_entity(transform, EntityKind::Assembly { parts })
    }

    /// Spawns a screen-space-consistent / great-circle / terrain-draped [`GeoPolyline`] entity.
    pub fn spawn_polyline(&mut self, polyline: GeoPolyline) -> EntityId {
        let tf = polyline
            .points
            .first()
            .copied()
            .map(GeoTransform::from_geo_position)
            .unwrap_or_default();
        self.spawn_entity(tf, EntityKind::Polyline(polyline))
    }

    /// Spawns a ground-flush 2D / 3D-anchored [`GeoMarker`] pin entity.
    pub fn spawn_marker(&mut self, transform: GeoTransform, marker: GeoMarker) -> EntityId {
        self.spawn_entity(transform, EntityKind::Marker(marker))
    }

    /// Spawns a native screen-space-consistent selection ring overlay.
    pub fn spawn_selection_ring(
        &mut self,
        transform: GeoTransform,
        inner_radius_m: f64,
        outer_radius_m: f64,
        material: MaterialHandle,
    ) -> EntityId {
        self.spawn_entity(
            transform,
            EntityKind::Overlay(GeoOverlayPrimitive::SelectionRing {
                inner_radius_m,
                outer_radius_m,
                segments: 48,
                screen_thickness_px: 2.5,
                material,
            }),
        )
    }

    /// Spawns a native 12-edge 3D wireframe bounding-box highlight overlay.
    pub fn spawn_bounding_box(
        &mut self,
        transform: GeoTransform,
        half_extents_m: [f64; 3],
        material: MaterialHandle,
    ) -> EntityId {
        self.spawn_entity(
            transform,
            EntityKind::Overlay(GeoOverlayPrimitive::BoundingBoxHighlight {
                half_extents_m,
                line_thickness_px: 2.0,
                min_line_m: 0.05,
                material,
            }),
        )
    }

    /// Spawns a native interactive 3-axis transform gizmo (`PartId::GIZMO_X/Y/Z`).
    pub fn spawn_transform_gizmo(
        &mut self,
        transform: GeoTransform,
        mode: GizmoMode,
        x_material: MaterialHandle,
        y_material: MaterialHandle,
        z_material: MaterialHandle,
    ) -> EntityId {
        self.spawn_entity(
            transform,
            EntityKind::Overlay(GeoOverlayPrimitive::TransformGizmo {
                mode,
                size_px: 72.0,
                min_size_m: 2.0,
                active_axis: None,
                x_material,
                y_material,
                z_material,
            }),
        )
    }

    #[inline]
    pub fn entity(&self, id: EntityId) -> Option<&SceneEntity> {
        self.entities.get(&id)
    }

    fn collect_subtree_ids(&self, root: EntityId, out: &mut Vec<EntityId>) {
        out.push(root);
        if let Some(ent) = self.entities.get(&root) {
            for &child in &ent.children {
                self.collect_subtree_ids(child, out);
            }
        }
    }

    fn mark_entity_subtree_dirty(&mut self, root: EntityId) {
        let mut stack = vec![root];
        while let Some(eid) = stack.pop() {
            if self.dirty_entities.insert(eid) {
                if let Some(ent) = self.entities.get(&eid) {
                    for &c in &ent.children {
                        stack.push(c);
                    }
                }
            }
        }
        self.cached_sorted_instances = None;
    }

    /// Reparents `child` under `parent` (or detaches to root when `None`), rejecting cycles.
    pub fn set_parent(&mut self, child: EntityId, parent: Option<EntityId>) -> bool {
        if !self.entities.contains_key(&child) {
            return false;
        }
        if let Some(p) = parent {
            if p == child || !self.entities.contains_key(&p) {
                return false;
            }
            // Cycle check: walk up from p; must never encounter child.
            let mut cur = Some(p);
            let mut depth = 0usize;
            while let Some(cid) = cur {
                if cid == child || depth > self.entities.len() {
                    return false;
                }
                cur = self.entities.get(&cid).and_then(|e| e.parent);
                depth += 1;
            }
        }
        let old_parent = self.entities.get(&child).and_then(|e| e.parent);
        if old_parent == parent {
            return true;
        }
        if let Some(op) = old_parent {
            if let Some(p_ent) = self.entities.get_mut(&op) {
                p_ent.children.retain(|&c| c != child);
            }
        }
        if let Some(ent) = self.entities.get_mut(&child) {
            ent.parent = parent;
        }
        if let Some(np) = parent {
            if let Some(p_ent) = self.entities.get_mut(&np) {
                if !p_ent.children.contains(&child) {
                    p_ent.children.push(child);
                }
            }
        }
        self.mark_entity_subtree_dirty(child);
        self.revision = self.revision.wrapping_add(1);
        true
    }

    /// Removes `id` and all of its descendants from the scene graph cleanly.
    pub fn remove_entity(&mut self, id: EntityId) -> bool {
        if !self.entities.contains_key(&id) {
            return false;
        }
        if let Some(parent) = self.entities.get(&id).and_then(|e| e.parent) {
            if let Some(p_ent) = self.entities.get_mut(&parent) {
                p_ent.children.retain(|&c| c != id);
            }
        }
        let mut to_remove = Vec::new();
        self.collect_subtree_ids(id, &mut to_remove);
        for eid in to_remove {
            if let Some(removed) = self.entities.remove(&eid) {
                self.dirty_entities.remove(&eid);
                self.queue_entity_slot_removals(eid, &removed.kind);
                if let Some((dyn_mid, _)) = self.entity_dynamic_meshes.remove(&eid) {
                    self.evict_mesh_if_unreferenced(dyn_mid);
                }
            }
        }
        self.cached_sorted_instances = None;
        self.revision = self.revision.wrapping_add(1);
        true
    }

    fn queue_entity_slot_removals(&mut self, eid: EntityId, kind: &EntityKind) {
        match kind {
            EntityKind::Group => {}
            EntityKind::Assembly { parts } => {
                for p in parts {
                    self.removed_slots
                        .push(InstanceSlotKey::Entity(eid, Some(p.id)));
                }
            }
            EntityKind::Overlay(GeoOverlayPrimitive::TransformGizmo { .. }) => {
                self.removed_slots
                    .push(InstanceSlotKey::Entity(eid, Some(PartId::GIZMO_X)));
                self.removed_slots
                    .push(InstanceSlotKey::Entity(eid, Some(PartId::GIZMO_Y)));
                self.removed_slots
                    .push(InstanceSlotKey::Entity(eid, Some(PartId::GIZMO_Z)));
            }
            _ => {
                self.removed_slots.push(InstanceSlotKey::Entity(eid, None));
            }
        }
    }

    pub fn set_entity_transform(&mut self, id: EntityId, transform: GeoTransform) -> bool {
        if let Some(ent) = self.entities.get_mut(&id) {
            ent.transform = transform;
            self.mark_entity_subtree_dirty(id);
            self.revision = self.revision.wrapping_add(1);
            true
        } else {
            false
        }
    }

    pub fn set_entity_visible(&mut self, id: EntityId, visible: bool) -> bool {
        if let Some(ent) = self.entities.get_mut(&id) {
            if ent.visible == visible {
                return true;
            }
            ent.visible = visible;
            self.mark_entity_subtree_dirty(id);
            self.revision = self.revision.wrapping_add(1);
            true
        } else {
            false
        }
    }

    pub fn set_entity_pickable(&mut self, id: EntityId, pickable: bool) -> bool {
        if let Some(ent) = self.entities.get_mut(&id) {
            ent.pickable = pickable;
            self.revision = self.revision.wrapping_add(1);
            true
        } else {
            false
        }
    }

    pub fn set_entity_layer_mask(&mut self, id: EntityId, layer_mask: u32) -> bool {
        if let Some(ent) = self.entities.get_mut(&id) {
            ent.layer_mask = layer_mask;
            self.revision = self.revision.wrapping_add(1);
            true
        } else {
            false
        }
    }

    pub fn set_entity_name(&mut self, id: EntityId, name: Option<String>) -> bool {
        if let Some(ent) = self.entities.get_mut(&id) {
            ent.name = name;
            self.revision = self.revision.wrapping_add(1);
            true
        } else {
            false
        }
    }

    pub fn set_entity_label(&mut self, id: EntityId, label: Option<String>) -> bool {
        if let Some(ent) = self.entities.get_mut(&id) {
            ent.label = label;
            self.revision = self.revision.wrapping_add(1);
            true
        } else {
            false
        }
    }

    pub fn set_entity_min_pixel_size(&mut self, id: EntityId, min_px: f32) -> bool {
        if let Some(ent) = self.entities.get_mut(&id) {
            ent.min_pixel_size = min_px.max(0.0);
            self.dirty_entities.insert(id);
            self.cached_sorted_instances = None;
            self.revision = self.revision.wrapping_add(1);
            true
        } else {
            false
        }
    }

    pub fn set_entity_material(&mut self, id: EntityId, material: MaterialHandle) -> bool {
        let Some(ent) = self.entities.get_mut(&id) else {
            return false;
        };
        match &mut ent.kind {
            EntityKind::Mesh { material: m, .. } => *m = material,
            EntityKind::Polyline(p) => p.material = material,
            EntityKind::Marker(m) => m.material = material,
            EntityKind::Overlay(GeoOverlayPrimitive::SelectionRing { material: m, .. }) => {
                *m = material
            }
            EntityKind::Overlay(GeoOverlayPrimitive::BoundingBoxHighlight {
                material: m, ..
            }) => *m = material,
            _ => return false,
        }
        self.dirty_entities.insert(id);
        self.cached_sorted_instances = None;
        self.revision = self.revision.wrapping_add(1);
        true
    }

    /// Updates waypoints of a [`EntityKind::Polyline`] entity in place.
    pub fn set_entity_polyline_points(&mut self, id: EntityId, points: Vec<GeoPosition>) -> bool {
        let Some(ent) = self.entities.get_mut(&id) else {
            return false;
        };
        if let EntityKind::Polyline(ref mut poly) = ent.kind {
            if let Some(first) = points.first() {
                ent.transform = GeoTransform::from_geo_position(*first);
            }
            poly.points = points;
            if let Some((_, sig)) = self.entity_dynamic_meshes.get_mut(&id) {
                *sig = 0;
            }
            self.dirty_entities.insert(id);
            self.cached_sorted_instances = None;
            self.revision = self.revision.wrapping_add(1);
            true
        } else {
            false
        }
    }

    /// Updates a single articulated sub-part's local transform inside an [`EntityKind::Assembly`]
    /// in place without spawning or replacing flat objects.
    pub fn set_part_transform(
        &mut self,
        entity_id: EntityId,
        part_id: PartId,
        local_offset_m: [f64; 3],
        local_rotation: GeoRotation,
        local_scale: [f64; 3],
    ) -> bool {
        let Some(ent) = self.entities.get_mut(&entity_id) else {
            return false;
        };
        let EntityKind::Assembly { ref mut parts } = ent.kind else {
            return false;
        };
        let Some(part) = parts.iter_mut().find(|p| p.id == part_id) else {
            return false;
        };
        part.local_offset_m = local_offset_m;
        part.local_rotation = local_rotation;
        part.local_scale = local_scale;
        self.dirty_entities.insert(entity_id);
        self.cached_sorted_instances = None;
        self.revision = self.revision.wrapping_add(1);
        true
    }

    pub fn set_part_visible(
        &mut self,
        entity_id: EntityId,
        part_id: PartId,
        visible: bool,
    ) -> bool {
        let Some(ent) = self.entities.get_mut(&entity_id) else {
            return false;
        };
        let EntityKind::Assembly { ref mut parts } = ent.kind else {
            return false;
        };
        let Some(part) = parts.iter_mut().find(|p| p.id == part_id) else {
            return false;
        };
        part.visible = visible;
        self.dirty_entities.insert(entity_id);
        self.cached_sorted_instances = None;
        self.revision = self.revision.wrapping_add(1);
        true
    }

    pub fn set_part_material(
        &mut self,
        entity_id: EntityId,
        part_id: PartId,
        material: MaterialHandle,
    ) -> bool {
        let Some(ent) = self.entities.get_mut(&entity_id) else {
            return false;
        };
        let EntityKind::Assembly { ref mut parts } = ent.kind else {
            return false;
        };
        let Some(part) = parts.iter_mut().find(|p| p.id == part_id) else {
            return false;
        };
        part.material = material;
        self.dirty_entities.insert(entity_id);
        self.cached_sorted_instances = None;
        self.revision = self.revision.wrapping_add(1);
        true
    }

    pub fn set_gizmo_active_axis(
        &mut self,
        entity_id: EntityId,
        active_axis: Option<GizmoAxis>,
    ) -> bool {
        let Some(ent) = self.entities.get_mut(&entity_id) else {
            return false;
        };
        if let EntityKind::Overlay(GeoOverlayPrimitive::TransformGizmo {
            active_axis: ref mut cur,
            ..
        }) = ent.kind
        {
            *cur = active_axis;
            self.dirty_entities.insert(entity_id);
            self.cached_sorted_instances = None;
            self.revision = self.revision.wrapping_add(1);
            true
        } else {
            false
        }
    }

    pub fn set_gizmo_mode(&mut self, entity_id: EntityId, mode: GizmoMode) -> bool {
        let Some(ent) = self.entities.get_mut(&entity_id) else {
            return false;
        };
        if let EntityKind::Overlay(GeoOverlayPrimitive::TransformGizmo {
            mode: ref mut cur,
            ..
        }) = ent.kind
        {
            *cur = mode;
            self.dirty_entities.insert(entity_id);
            self.cached_sorted_instances = None;
            self.revision = self.revision.wrapping_add(1);
            true
        } else {
            false
        }
    }
}
