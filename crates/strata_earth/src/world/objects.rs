use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use strata_render::camera64::DVec3;
use strata_render::scene3d::{RetainedGeoInstance, RetainedMeshAsset};

use crate::geodesy::GeoPosition;
use crate::scene_graph::{
    EntityId, EntityKind, IncrementalUpdateStats, MarkerStyle, MaterialRegistry, SceneEntity,
};

use super::geometry::EarthGeometry;
use super::internal::{
    alloc_global_mesh_id, extract_glb_material, CompiledMeshEntry, InstanceSlotKey,
    PrimitiveCacheKey, StoredObject,
};
use super::mesh_builders::{build_glb_mesh_entry, build_glb_mesh_entry_with_z_shift, build_mesh_entry};
use super::types::{
    normalize_local_quat, EarthMaterial, EarthMeshId, EarthObject, EarthObjectId, GeoOrientation,
    ObjectAnchor, ObjectMeshBinding,
};

/// Self-contained planetary 3D object & hierarchical geospatial scene graph for `strata_earth`.
#[derive(Debug, Clone)]
pub struct EarthWorld {
    pub(super) next_object_id: u64,
    pub(super) revision: u64,
    pub(super) meshes: BTreeMap<EarthMeshId, CompiledMeshEntry>,
    pub(super) pinned_meshes: HashSet<EarthMeshId>,
    pub(super) primitive_cache: HashMap<PrimitiveCacheKey, EarthMeshId>,
    pub(super) objects: BTreeMap<EarthObjectId, StoredObject>,
    /// Modern hierarchical scene entities (`EntityId`).
    pub(super) entities: BTreeMap<EntityId, SceneEntity>,
    /// Deduplicated PBR material registry (`MaterialHandle`).
    pub(super) materials: MaterialRegistry,
    /// Dynamic mesh IDs owned by polyline / bounding-box entities `(mesh_id, state_sig)`.
    pub(super) entity_dynamic_meshes: HashMap<EntityId, (EarthMeshId, u64)>,
    pub(super) cached_asset_list: Option<(u64, Arc<Vec<Arc<RetainedMeshAsset>>>)>,
    pub(super) meshes_revision: u64,
    // Incremental dirty-tracked GPU instance cache:
    pub(super) cached_instances: Vec<RetainedGeoInstance>,
    pub(super) cached_slot_keys: Vec<InstanceSlotKey>,
    pub(super) instance_slot_map: HashMap<InstanceSlotKey, usize>,
    pub(super) cached_sorted_instances: Option<Arc<Vec<RetainedGeoInstance>>>,
    pub(super) dirty_legacy: HashSet<EarthObjectId>,
    pub(super) dirty_entities: HashSet<EntityId>,
    pub(super) removed_slots: Vec<InstanceSlotKey>,
    pub(super) full_rebuild_needed: bool,
    pub(super) last_compile_morph_sig: u64,
    pub(super) last_compile_elev_on: bool,
    pub(super) last_compile_meshes_rev: u64,
    pub(super) last_compile_eye: DVec3,
    pub(super) last_compile_vp_h: f64,
    pub(super) last_compile_fov_y: f64,
    pub(super) incremental_stats: IncrementalUpdateStats,
}

impl Default for EarthWorld {
    fn default() -> Self {
        Self::new()
    }
}

impl EarthWorld {
    /// Creates an empty [`EarthWorld`].
    pub fn new() -> Self {
        Self {
            next_object_id: 1,
            revision: 1,
            meshes: BTreeMap::new(),
            pinned_meshes: HashSet::new(),
            primitive_cache: HashMap::new(),
            objects: BTreeMap::new(),
            entities: BTreeMap::new(),
            materials: MaterialRegistry::new(),
            entity_dynamic_meshes: HashMap::new(),
            cached_asset_list: None,
            meshes_revision: 1,
            cached_instances: Vec::new(),
            cached_slot_keys: Vec::new(),
            instance_slot_map: HashMap::new(),
            cached_sorted_instances: None,
            dirty_legacy: HashSet::new(),
            dirty_entities: HashSet::new(),
            removed_slots: Vec::new(),
            full_rebuild_needed: true,
            last_compile_morph_sig: 0,
            last_compile_elev_on: false,
            last_compile_meshes_rev: 0,
            last_compile_eye: DVec3::ZERO,
            last_compile_vp_h: 0.0,
            last_compile_fov_y: 0.0,
            incremental_stats: IncrementalUpdateStats::default(),
        }
    }

    /// Monotonically increasing world mutation revision.
    #[inline]
    pub fn revision(&self) -> u64 {
        self.revision
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.objects.len() + self.entities.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.objects.is_empty() && self.entities.is_empty()
    }

    /// Returns the number of hierarchical [`SceneEntity`] nodes currently in this world.
    #[inline]
    pub fn entity_count(&self) -> usize {
        self.entities.len()
    }

    /// Returns the number of registered PBR materials in [`MaterialRegistry`].
    #[inline]
    pub fn material_count(&self) -> usize {
        self.materials.len()
    }

    /// Returns incremental GPU instance update diagnostics.
    #[inline]
    pub fn incremental_update_stats(&self) -> IncrementalUpdateStats {
        self.incremental_stats
    }

    /// Returns the number of compiled [`EarthMeshId`] assets currently resident in this world.
    #[inline]
    pub fn mesh_count(&self) -> usize {
        self.meshes.len()
    }

    /// Returns `true` if `mesh_id` is currently resident in this world's mesh table.
    #[inline]
    pub fn has_mesh(&self, mesh_id: EarthMeshId) -> bool {
        self.meshes.contains_key(&mesh_id)
    }

    /// Returns the compiled local-space `(min, max)` AABB for `mesh_id`, if resident.
    #[inline]
    pub fn mesh_local_bounds(&self, mesh_id: EarthMeshId) -> Option<([f32; 3], [f32; 3])> {
        self.meshes
            .get(&mesh_id)
            .map(|m| (m.local_aabb_min, m.local_aabb_max))
    }

    /// Pins a resident [`EarthMeshId`] so removing its last active object does not evict it.
    pub fn pin_mesh(&mut self, mesh_id: EarthMeshId) -> bool {
        if self.meshes.contains_key(&mesh_id) {
            self.pinned_meshes.insert(mesh_id);
            true
        } else {
            false
        }
    }

    /// Unpins `mesh_id` and immediately evicts it if no live objects currently reference it.
    pub fn unregister_mesh(&mut self, mesh_id: EarthMeshId) -> bool {
        let existed = self.meshes.contains_key(&mesh_id);
        self.pinned_meshes.remove(&mesh_id);
        self.evict_mesh_if_unreferenced(mesh_id);
        existed
    }

    pub(super) fn register_inline_mesh(&mut self, geometry: EarthGeometry) -> EarthMeshId {
        if let Some(key) = PrimitiveCacheKey::from_geometry(&geometry) {
            if let Some(&existing) = self.primitive_cache.get(&key) {
                if self.meshes.contains_key(&existing) {
                    return existing;
                }
            }
            let id = self.insert_compiled_mesh(&geometry);
            self.primitive_cache.insert(key, id);
            return id;
        }
        self.insert_compiled_mesh(&geometry)
    }

    /// Registers and pins a reusable local-space [`EarthGeometry`] and returns its [`EarthMeshId`].
    ///
    /// Explicitly registered meshes stay resident even when all active instances referencing them
    /// are temporarily removed, until [`Self::unregister_mesh`] or [`Self::clear`] is called.
    pub fn register_mesh(&mut self, geometry: EarthGeometry) -> EarthMeshId {
        let id = self.register_inline_mesh(geometry);
        self.pinned_meshes.insert(id);
        id
    }

    /// Parses, registers, and pins a glTF 2.0 `.glb` mesh, returning an explicit error instead of
    /// falling back to a placeholder triangle when the binary asset is malformed.
    pub fn register_glb_checked(
        &mut self,
        bytes: &[u8],
        unit_scale_m: f64,
        anchor: ObjectAnchor,
    ) -> Result<EarthMeshId, String> {
        let (id, _) = self.register_glb_with_material(bytes, unit_scale_m, anchor)?;
        Ok(id)
    }

    /// Parses, registers, and pins a glTF 2.0 `.glb` mesh once, returning both its reusable
    /// [`EarthMeshId`] and its extracted PBR [`EarthMaterial`] for instanced spawning.
    pub fn register_glb_with_material(
        &mut self,
        bytes: &[u8],
        unit_scale_m: f64,
        anchor: ObjectAnchor,
    ) -> Result<(EarthMeshId, EarthMaterial), String> {
        let parsed = crate::gltf::parse_glb_mesh(bytes)?;
        let mat = extract_glb_material(&parsed);
        let id = alloc_global_mesh_id();
        let entry = build_glb_mesh_entry(id.0, 1, parsed, unit_scale_m, anchor);
        self.meshes.insert(id, entry);
        self.pinned_meshes.insert(id);
        self.meshes_revision = self.meshes_revision.wrapping_add(1);
        self.cached_asset_list = None;
        Ok((id, mat))
    }

    /// Parses, registers, and pins every distinct material submesh of a glTF 2.0 `.glb` asset
    /// using a shared bounding-box vertical anchor shift so multi-material parts stay aligned.
    pub fn register_glb_submeshes_with_materials(
        &mut self,
        bytes: &[u8],
        unit_scale_m: f64,
        anchor: ObjectAnchor,
    ) -> Result<Vec<(EarthMeshId, EarthMaterial)>, String> {
        let submeshes = crate::gltf::parse_glb_submeshes(bytes)?;
        let scale = unit_scale_m.max(1e-4) as f32;
        let min_z = submeshes
            .iter()
            .flat_map(|m| m.positions.iter().map(|p| p[2]))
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
        let mut out = Vec::with_capacity(submeshes.len());
        for parsed in submeshes {
            let mat = extract_glb_material(&parsed);
            let id = alloc_global_mesh_id();
            let entry = build_glb_mesh_entry_with_z_shift(id.0, 1, parsed, scale, z_shift);
            self.meshes.insert(id, entry);
            self.pinned_meshes.insert(id);
            out.push((id, mat));
        }
        self.meshes_revision = self.meshes_revision.wrapping_add(1);
        self.cached_asset_list = None;
        Ok(out)
    }

    /// Parses and spawns a glTF 2.0 `.glb` object at `position`, returning an error if parsing fails.
    pub fn spawn_glb(
        &mut self,
        position: GeoPosition,
        bytes: &[u8],
        unit_scale_m: f64,
        anchor: ObjectAnchor,
    ) -> Result<EarthObjectId, String> {
        let parsed = crate::gltf::parse_glb_mesh(bytes)?;
        let mat = extract_glb_material(&parsed);
        let id = alloc_global_mesh_id();
        let entry = build_glb_mesh_entry(id.0, 1, parsed, unit_scale_m, anchor);
        self.meshes.insert(id, entry);
        self.meshes_revision = self.meshes_revision.wrapping_add(1);
        self.cached_asset_list = None;
        Ok(self.spawn(EarthObject::instanced(position, id).with_material(mat)))
    }

    pub(super) fn insert_compiled_mesh(&mut self, geometry: &EarthGeometry) -> EarthMeshId {
        let id = alloc_global_mesh_id();
        let entry = build_mesh_entry(id.0, 1, geometry);
        self.meshes.insert(id, entry);
        self.meshes_revision = self.meshes_revision.wrapping_add(1);
        self.cached_asset_list = None;
        id
    }

    pub(super) fn evict_mesh_if_unreferenced(&mut self, mesh_id: EarthMeshId) {
        if self.pinned_meshes.contains(&mesh_id) {
            return;
        }
        let still_referenced = self.objects.values().any(|s| s.mesh_id == mesh_id)
            || self.entity_dynamic_meshes.values().any(|&(m, _)| m == mesh_id)
            || self.entities.values().any(|e| match &e.kind {
                EntityKind::Mesh { mesh, .. } => EarthMeshId::from(*mesh) == mesh_id,
                EntityKind::Assembly { parts } => {
                    parts.iter().any(|p| EarthMeshId::from(p.mesh) == mesh_id)
                }
                EntityKind::Marker(m) => {
                    matches!(m.style, MarkerStyle::CustomMesh(h) if EarthMeshId::from(h) == mesh_id)
                }
                _ => false,
            });
        if !still_referenced && self.meshes.remove(&mesh_id).is_some() {
            self.primitive_cache.retain(|_, &mut mid| mid != mesh_id);
            self.meshes_revision = self.meshes_revision.wrapping_add(1);
            self.cached_asset_list = None;
        }
    }

    pub(super) fn ensure_cached_primitive(
        &mut self,
        key: PrimitiveCacheKey,
        build: impl FnOnce(u64) -> CompiledMeshEntry,
    ) -> EarthMeshId {
        if let Some(&existing) = self.primitive_cache.get(&key) {
            if self.meshes.contains_key(&existing) {
                return existing;
            }
        }
        let id = alloc_global_mesh_id();
        let entry = build(id.0);
        self.meshes.insert(id, entry);
        self.pinned_meshes.insert(id);
        self.primitive_cache.insert(key, id);
        self.meshes_revision = self.meshes_revision.wrapping_add(1);
        self.cached_asset_list = None;
        id
    }

    /// Spawns an [`EarthObject`] into the world and returns its stable [`EarthObjectId`].
    pub fn spawn(&mut self, mut object: EarthObject) -> EarthObjectId {
        let id = EarthObjectId(self.next_object_id);
        self.next_object_id += 1;

        let mut dynamic_polyline = None;
        let mesh_id = match &object.mesh_binding {
            ObjectMeshBinding::Shared(mid) => *mid,
            ObjectMeshBinding::Inline(geom) => {
                if let EarthGeometry::Polyline { points, radius_m } = geom {
                    if let Some(first) = points.first() {
                        object.position = *first;
                    }
                    dynamic_polyline = Some((points.clone(), *radius_m, 0));
                }
                self.register_inline_mesh(geom.clone())
            }
        };

        self.objects.insert(
            id,
            StoredObject {
                object,
                mesh_id,
                dynamic_polyline,
            },
        );
        self.dirty_legacy.insert(id);
        self.cached_sorted_instances = None;
        self.revision = self.revision.wrapping_add(1);
        id
    }

    /// Spawns an instanced object referencing a pre-registered [`EarthMeshId`].
    pub fn spawn_instanced(
        &mut self,
        mesh_id: EarthMeshId,
        position: GeoPosition,
    ) -> EarthObjectId {
        self.spawn(EarthObject::instanced(position, mesh_id))
    }

    pub fn get(&self, id: EarthObjectId) -> Option<&EarthObject> {
        self.objects.get(&id).map(|s| &s.object)
    }

    /// Mutates an [`EarthObject`] in place and increments the world revision when `id` exists.
    pub fn get_mut(&mut self, id: EarthObjectId) -> Option<&mut EarthObject> {
        if let Some(s) = self.objects.get_mut(&id) {
            self.dirty_legacy.insert(id);
            self.cached_sorted_instances = None;
            self.revision = self.revision.wrapping_add(1);
            Some(&mut s.object)
        } else {
            None
        }
    }

    pub fn set_position(&mut self, id: EarthObjectId, position: GeoPosition) -> bool {
        if let Some(s) = self.objects.get_mut(&id) {
            s.object.position = position;
            self.dirty_legacy.insert(id);
            self.cached_sorted_instances = None;
            self.revision = self.revision.wrapping_add(1);
            true
        } else {
            false
        }
    }

    pub fn set_orientation(&mut self, id: EarthObjectId, orientation: GeoOrientation) -> bool {
        if let Some(s) = self.objects.get_mut(&id) {
            s.object.orientation = orientation;
            s.object.orientation_quat = None;
            self.dirty_legacy.insert(id);
            self.cached_sorted_instances = None;
            self.revision = self.revision.wrapping_add(1);
            true
        } else {
            false
        }
    }

    /// Sets a singularity-free local-ENU orientation quaternion `[x, y, z, w]` (`+X` East,
    /// `+Y` North, `+Z` Up) on `id`, avoiding gimbal lock at `±90°` pitch.
    pub fn set_orientation_quat(&mut self, id: EarthObjectId, quat: [f32; 4]) -> bool {
        if let Some(s) = self.objects.get_mut(&id) {
            s.object.orientation_quat = Some(normalize_local_quat(quat));
            self.dirty_legacy.insert(id);
            self.cached_sorted_instances = None;
            self.revision = self.revision.wrapping_add(1);
            true
        } else {
            false
        }
    }

    /// Updates both position and Euler orientation of `id` in a single lookup.
    pub fn set_pose(
        &mut self,
        id: EarthObjectId,
        position: GeoPosition,
        orientation: GeoOrientation,
    ) -> bool {
        if let Some(s) = self.objects.get_mut(&id) {
            s.object.position = position;
            s.object.orientation = orientation;
            s.object.orientation_quat = None;
            self.dirty_legacy.insert(id);
            self.cached_sorted_instances = None;
            self.revision = self.revision.wrapping_add(1);
            true
        } else {
            false
        }
    }

    /// Updates both position and singularity-free local-ENU quaternion `[x, y, z, w]` of `id`
    /// in a single lookup.
    pub fn set_pose_quat(
        &mut self,
        id: EarthObjectId,
        position: GeoPosition,
        quat: [f32; 4],
    ) -> bool {
        if let Some(s) = self.objects.get_mut(&id) {
            s.object.position = position;
            s.object.orientation_quat = Some(normalize_local_quat(quat));
            self.dirty_legacy.insert(id);
            self.cached_sorted_instances = None;
            self.revision = self.revision.wrapping_add(1);
            true
        } else {
            false
        }
    }

    pub fn set_scale(&mut self, id: EarthObjectId, scale: [f64; 3]) -> bool {
        if let Some(s) = self.objects.get_mut(&id) {
            s.object.scale = scale;
            self.dirty_legacy.insert(id);
            self.cached_sorted_instances = None;
            self.revision = self.revision.wrapping_add(1);
            true
        } else {
            false
        }
    }

    pub fn set_material(&mut self, id: EarthObjectId, material: EarthMaterial) -> bool {
        if let Some(s) = self.objects.get_mut(&id) {
            s.object.material = material;
            self.dirty_legacy.insert(id);
            self.cached_sorted_instances = None;
            self.revision = self.revision.wrapping_add(1);
            true
        } else {
            false
        }
    }

    pub fn set_visible(&mut self, id: EarthObjectId, visible: bool) -> bool {
        if let Some(s) = self.objects.get_mut(&id) {
            s.object.visible = visible;
            if visible {
                self.dirty_legacy.insert(id);
            } else {
                self.removed_slots.push(InstanceSlotKey::Legacy(id));
                self.dirty_legacy.remove(&id);
            }
            self.cached_sorted_instances = None;
            self.revision = self.revision.wrapping_add(1);
            true
        } else {
            false
        }
    }

    /// Updates the waypoints of an existing `Polyline` object in place without allocating a new
    /// [`EarthObjectId`] or [`EarthMeshId`], eliminating CPU and GPU buffer leaks on streaming tracks.
    pub fn set_polyline_points(&mut self, id: EarthObjectId, points: Vec<GeoPosition>) -> bool {
        let Some(old_mesh_id) = self.objects.get(&id).map(|s| s.mesh_id) else {
            return false;
        };
        let is_shared = self
            .objects
            .iter()
            .any(|(&oid, s)| oid != id && s.mesh_id == old_mesh_id);
        let radius_m = self
            .objects
            .get(&id)
            .and_then(|s| s.dynamic_polyline.as_ref().map(|(_, r, _)| *r))
            .unwrap_or(2.0);
        let new_geom = EarthGeometry::Polyline {
            points: points.clone(),
            radius_m,
        };
        if is_shared {
            let new_mid = self.insert_compiled_mesh(&new_geom);
            if let Some(s) = self.objects.get_mut(&id) {
                if let Some(first) = points.first() {
                    s.object.position = *first;
                }
                s.object.mesh_binding = ObjectMeshBinding::Inline(new_geom);
                s.mesh_id = new_mid;
                s.dynamic_polyline = Some((points, radius_m, 0));
            }
            self.evict_mesh_if_unreferenced(old_mesh_id);
        } else if let Some(s) = self.objects.get_mut(&id) {
            if let Some(first) = points.first() {
                s.object.position = *first;
            }
            s.object.mesh_binding = ObjectMeshBinding::Inline(new_geom);
            s.dynamic_polyline = Some((points, radius_m, 0));
        }
        self.dirty_legacy.insert(id);
        self.cached_sorted_instances = None;
        self.revision = self.revision.wrapping_add(1);
        true
    }

    /// Updates the tube radius (in metres) of an existing `Polyline` object in place.
    pub fn set_polyline_radius(&mut self, id: EarthObjectId, radius_m: f64) -> bool {
        let Some(pts) = self
            .objects
            .get(&id)
            .and_then(|s| s.dynamic_polyline.as_ref().map(|(pts, _, _)| pts.clone()))
        else {
            return false;
        };
        if let Some(s) = self.objects.get_mut(&id) {
            s.object.mesh_binding = ObjectMeshBinding::Inline(EarthGeometry::Polyline {
                points: pts.clone(),
                radius_m,
            });
            s.dynamic_polyline = Some((pts, radius_m, 0));
        }
        self.dirty_legacy.insert(id);
        self.cached_sorted_instances = None;
        self.revision = self.revision.wrapping_add(1);
        true
    }

    /// Replaces the [`EarthGeometry`] of an existing object in place and garbage-collects its
    /// previous [`EarthMeshId`] when no longer referenced.
    pub fn replace_geometry(&mut self, id: EarthObjectId, geometry: EarthGeometry) -> bool {
        if let EarthGeometry::Polyline { points, radius_m } = &geometry {
            let Some(old_mesh_id) = self.objects.get(&id).map(|s| s.mesh_id) else {
                return false;
            };
            let is_unique_polyline = self
                .objects
                .get(&id)
                .is_some_and(|s| s.dynamic_polyline.is_some())
                && !self
                    .objects
                    .iter()
                    .any(|(&oid, s)| oid != id && s.mesh_id == old_mesh_id);
            if is_unique_polyline {
                if let Some(s) = self.objects.get_mut(&id) {
                    if let Some(first) = points.first() {
                        s.object.position = *first;
                    }
                    s.dynamic_polyline = Some((points.clone(), *radius_m, 0));
                    s.object.mesh_binding = ObjectMeshBinding::Inline(geometry);
                }
                self.dirty_legacy.insert(id);
                self.cached_sorted_instances = None;
                self.revision = self.revision.wrapping_add(1);
                return true;
            }
        }
        let Some(old_mesh_id) = self.objects.get(&id).map(|s| s.mesh_id) else {
            return false;
        };
        let mut dynamic_polyline = None;
        let mut first_pos = None;
        if let EarthGeometry::Polyline { points, radius_m } = &geometry {
            first_pos = points.first().copied();
            dynamic_polyline = Some((points.clone(), *radius_m, 0));
        }
        let new_mesh_id = self.register_inline_mesh(geometry.clone());
        if let Some(s) = self.objects.get_mut(&id) {
            if let Some(first) = first_pos {
                s.object.position = first;
            }
            s.object.mesh_binding = ObjectMeshBinding::Inline(geometry);
            s.mesh_id = new_mesh_id;
            s.dynamic_polyline = dynamic_polyline;
        }
        if old_mesh_id != new_mesh_id {
            self.evict_mesh_if_unreferenced(old_mesh_id);
        }
        self.dirty_legacy.insert(id);
        self.cached_sorted_instances = None;
        self.revision = self.revision.wrapping_add(1);
        true
    }

    pub fn remove(&mut self, id: EarthObjectId) -> bool {
        if let Some(removed) = self.objects.remove(&id) {
            self.evict_mesh_if_unreferenced(removed.mesh_id);
            self.dirty_legacy.remove(&id);
            self.removed_slots.push(InstanceSlotKey::Legacy(id));
            self.cached_sorted_instances = None;
            self.revision = self.revision.wrapping_add(1);
            true
        } else {
            false
        }
    }

    pub fn clear(&mut self) {
        if !self.objects.is_empty()
            || !self.entities.is_empty()
            || !self.meshes.is_empty()
            || !self.materials.is_empty()
        {
            self.objects.clear();
            self.entities.clear();
            self.entity_dynamic_meshes.clear();
            self.materials.clear();
            self.meshes.clear();
            self.pinned_meshes.clear();
            self.primitive_cache.clear();
            self.cached_asset_list = None;
            self.cached_instances.clear();
            self.cached_slot_keys.clear();
            self.instance_slot_map.clear();
            self.cached_sorted_instances = None;
            self.dirty_legacy.clear();
            self.dirty_entities.clear();
            self.removed_slots.clear();
            self.full_rebuild_needed = true;
            self.meshes_revision = self.meshes_revision.wrapping_add(1);
            self.revision = self.revision.wrapping_add(1);
        }
    }

    /// Removes all spawned objects and entities and evicts unreferenced inline meshes while keeping
    /// explicitly registered/pinned [`EarthMeshId`]/[`MeshHandle`] and [`MaterialHandle`] assets resident.
    pub fn clear_objects_preserving_meshes(&mut self) {
        if self.objects.is_empty() && self.entities.is_empty() {
            return;
        }
        self.objects.clear();
        self.entities.clear();
        self.entity_dynamic_meshes.clear();
        self.cached_instances.clear();
        self.cached_slot_keys.clear();
        self.instance_slot_map.clear();
        self.cached_sorted_instances = None;
        self.dirty_legacy.clear();
        self.dirty_entities.clear();
        self.removed_slots.clear();
        self.full_rebuild_needed = true;
        let prev_mesh_len = self.meshes.len();
        self.meshes.retain(|id, _| self.pinned_meshes.contains(id));
        if self.meshes.len() != prev_mesh_len {
            self.primitive_cache
                .retain(|_, mid| self.meshes.contains_key(mid));
            self.cached_asset_list = None;
            self.meshes_revision = self.meshes_revision.wrapping_add(1);
        }
        self.revision = self.revision.wrapping_add(1);
    }

    pub fn iter(&self) -> impl Iterator<Item = (EarthObjectId, &EarthObject)> {
        self.objects.iter().map(|(&id, s)| (id, &s.object))
    }

    /// Iterates all hierarchical [`SceneEntity`] nodes in deterministic ID order.
    pub fn iter_entities(&self) -> impl Iterator<Item = (EntityId, &SceneEntity)> {
        self.entities.iter().map(|(&id, e)| (id, e))
    }


    /// Looks up a compiled mesh entry (including its local [`MeshBvh`]) by ID.
    #[inline]
    pub(crate) fn compiled_mesh(&self, id: EarthMeshId) -> Option<&CompiledMeshEntry> {
        self.meshes.get(&id)
    }

    pub(super) fn cached_assets_arc(&mut self) -> Arc<Vec<Arc<RetainedMeshAsset>>> {
        match &self.cached_asset_list {
            Some((rev, arc)) if *rev == self.meshes_revision => Arc::clone(arc),
            _ => {
                let list: Vec<Arc<RetainedMeshAsset>> =
                    self.meshes.values().map(|m| Arc::clone(&m.asset)).collect();
                let arc = Arc::new(list);
                self.cached_asset_list = Some((self.meshes_revision, Arc::clone(&arc)));
                arc
            }
        }
    }
}
