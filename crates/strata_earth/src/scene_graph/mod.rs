//! Modern hierarchical 3D geospatial scene graph types for `strata_earth`.
//!
//! Provides first-class [`EntityId`], [`PartId`], [`MeshHandle`], and [`MaterialHandle`] handles,
//! unified [`GeoTransform`] (`AbsoluteMsl`, `AboveTerrain`, `RelativeToParent` ENU offsets,
//! quaternion or intrinsic RPY orientation, non-uniform 3D scale), multi-part articulated
//! assemblies, deduplicated PBR [`MaterialRegistry`], screen-space-consistent polylines/markers,
//! and native selection ring, bounding-box, and 3-axis transform gizmo overlays.

mod material;
mod overlays;
mod transform;

use std::collections::HashMap;

pub use strata_render::scene3d::AlphaMode3D;

use crate::geodesy::Geodetic;
use crate::world::{EarthMeshId, EarthObjectId};

pub use self::material::PbrMaterial;
pub use self::overlays::{
    GeoMarker, GeoOverlayPrimitive, GeoPolyline, GizmoAxis, GizmoMode, MarkerStyle, PolylineWidth,
};
pub use self::transform::{EntityPart, GeoPositionAnchor, GeoRotation, GeoTransform};

pub(crate) use self::overlays::{evaluate_polyline_world_points, resolve_polyline_radius_m};
pub(crate) use self::transform::{
    local_rot_scale_mat3, mat3_mul, mat3_transform_vec, resolve_relative_geodetic,
};

/// Default visibility/raycast layer mask bit for entities (`layer 0`).
pub const DEFAULT_ENTITY_LAYER_MASK: u32 = 1;

/// First-class stable handle to a hierarchical scene entity in [`crate::world::EarthWorld`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EntityId(pub u64);

impl EntityId {
    #[inline]
    pub const fn raw(self) -> u64 {
        self.0
    }
}

impl From<EarthObjectId> for EntityId {
    #[inline]
    fn from(id: EarthObjectId) -> Self {
        Self(id.0)
    }
}

/// Stable identifier for a sub-part / articulated link inside an entity assembly or gizmo.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PartId(pub u64);

impl PartId {
    /// Reserved part ID for the X-axis handle of a [`GeoOverlayPrimitive::TransformGizmo`].
    pub const GIZMO_X: Self = Self(1);
    /// Reserved part ID for the Y-axis handle of a [`GeoOverlayPrimitive::TransformGizmo`].
    pub const GIZMO_Y: Self = Self(2);
    /// Reserved part ID for the Z-axis handle of a [`GeoOverlayPrimitive::TransformGizmo`].
    pub const GIZMO_Z: Self = Self(3);

    #[inline]
    pub const fn raw(self) -> u64 {
        self.0
    }
}

/// Deduplicated handle to a registered canonical local-space 3D mesh asset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MeshHandle(pub u64);

impl MeshHandle {
    #[inline]
    pub const fn raw(self) -> u64 {
        self.0
    }
}

impl From<EarthMeshId> for MeshHandle {
    #[inline]
    fn from(id: EarthMeshId) -> Self {
        Self(id.0)
    }
}

impl From<MeshHandle> for EarthMeshId {
    #[inline]
    fn from(h: MeshHandle) -> Self {
        Self(h.0)
    }
}

/// Deduplicated handle to a registered PBR material in [`crate::world::EarthWorld`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MaterialHandle(pub u64);

impl MaterialHandle {
    #[inline]
    pub const fn raw(self) -> u64 {
        self.0
    }
}

/// Content kind attached to a [`SceneEntity`].
#[derive(Debug, Clone, PartialEq)]
pub enum EntityKind {
    /// Transform-only group container (no rendered geometry; children inherit transform/visibility/pickability).
    Group,
    /// Single instanced mesh referencing deduplicated [`MeshHandle`] and [`MaterialHandle`].
    Mesh {
        mesh: MeshHandle,
        material: MaterialHandle,
    },
    /// Multi-part articulated assembly updated in place via local sub-part transforms.
    Assembly { parts: Vec<EntityPart> },
    /// Screen-space-consistent / terrain-draped / great-circle polyline.
    Polyline(GeoPolyline),
    /// Ground-flush 2D / 3D-anchored marker pin.
    Marker(GeoMarker),
    /// Native selection ring, bounding-box highlight, or 3-axis transform gizmo.
    Overlay(GeoOverlayPrimitive),
}

/// Hierarchical scene entity in [`crate::world::EarthWorld`].
#[derive(Debug, Clone, PartialEq)]
pub struct SceneEntity {
    pub id: EntityId,
    pub name: Option<String>,
    pub parent: Option<EntityId>,
    pub children: Vec<EntityId>,
    pub transform: GeoTransform,
    pub kind: EntityKind,
    pub visible: bool,
    pub pickable: bool,
    /// Bitmask of scene layers (`0` = inherit parent's effective layer mask; default `1`).
    pub layer_mask: u32,
    pub cast_shadows: bool,
    pub receive_shadows: bool,
    /// Minimum apparent screen diameter in pixels (`0.0` = strictly physical scale).
    pub min_pixel_size: f32,
    pub label: Option<String>,
}

/// Resolved world-space transform of a scene entity (or articulated sub-part) for rendering and raycasting.
#[derive(Debug, Clone)]
pub struct ResolvedEntityWorldTransform {
    pub entity_id: EntityId,
    pub part_id: Option<PartId>,
    pub geodetic: Geodetic,
    pub terrain_elevation_m: f64,
    pub anchor_ecef: [f64; 3],
    /// Column-major 3×3 matrix `[col_x, col_y, col_z]` mapping local metres to world ECEF/morphed metres.
    pub model_cols: [[f64; 3]; 3],
    pub effective_visible: bool,
    pub effective_pickable: bool,
    pub effective_layer_mask: u32,
}

/// Diagnostic counters proving incremental dirty-tracked GPU updates avoid full scene rebuilds.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IncrementalUpdateStats {
    pub full_rebuilds: u64,
    pub incremental_patches: u64,
    pub cache_hits: u64,
    pub last_patched_instances: usize,
}

/// Deduplicated PBR material registry keyed by [`MaterialHandle`].
#[derive(Debug, Clone, Default)]
pub struct MaterialRegistry {
    next_id: u64,
    materials: HashMap<MaterialHandle, PbrMaterial>,
    dedup_hashes: HashMap<u64, Vec<MaterialHandle>>,
}

impl MaterialRegistry {
    pub fn new() -> Self {
        Self {
            next_id: 1,
            materials: HashMap::new(),
            dedup_hashes: HashMap::new(),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.materials.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.materials.is_empty()
    }

    /// Registers a [`PbrMaterial`], reusing an existing handle if an identical descriptor already exists.
    pub fn register_dedup(&mut self, material: PbrMaterial) -> MaterialHandle {
        let h = material.dedup_hash();
        if let Some(bucket) = self.dedup_hashes.get(&h) {
            for &existing in bucket {
                if self.materials.get(&existing) == Some(&material) {
                    return existing;
                }
            }
        }
        let handle = self.register_unique(material);
        self.dedup_hashes.entry(h).or_default().push(handle);
        handle
    }

    /// Registers a fresh mutable [`PbrMaterial`] with a unique [`MaterialHandle`].
    pub fn register_unique(&mut self, material: PbrMaterial) -> MaterialHandle {
        let id = MaterialHandle(self.next_id);
        self.next_id += 1;
        self.materials.insert(id, material);
        id
    }

    #[inline]
    pub fn get(&self, handle: MaterialHandle) -> Option<&PbrMaterial> {
        self.materials.get(&handle)
    }

    /// Updates a registered material in place, returning `true` if `handle` existed.
    pub fn update(&mut self, handle: MaterialHandle, material: PbrMaterial) -> bool {
        if let Some(slot) = self.materials.get_mut(&handle) {
            let old_h = slot.dedup_hash();
            if let Some(bucket) = self.dedup_hashes.get_mut(&old_h) {
                bucket.retain(|&x| x != handle);
            }
            let new_h = material.dedup_hash();
            *slot = material;
            self.dedup_hashes.entry(new_h).or_default().push(handle);
            true
        } else {
            false
        }
    }

    pub fn remove(&mut self, handle: MaterialHandle) -> bool {
        if let Some(old) = self.materials.remove(&handle) {
            let h = old.dedup_hash();
            if let Some(bucket) = self.dedup_hashes.get_mut(&h) {
                bucket.retain(|&x| x != handle);
            }
            true
        } else {
            false
        }
    }

    pub fn clear(&mut self) {
        self.materials.clear();
        self.dedup_hashes.clear();
    }
}
