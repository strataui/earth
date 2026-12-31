//! Native geodetic 3D scene graph (`EarthWorld` & `EarthObject`) for `strata_earth`.
//!
//! Stores every object natively in double-precision geodetic coordinates (`lat_deg`, `lon_deg`,
//! `altitude_m`, [`AltitudeMode`]) rather than Cartesian `[x, y, z]`. Canonical local-space meshes
//! (`+X` East, `+Y` North, `+Z` Up) are deduplicated and uploaded to GPU VRAM once per unique
//! [`EarthMeshId`], while per-object placement, orientation, scale, live terrain clamping, and
//! 3D/2.5D/2D surface morphing compile in `O(N)` into hardware-instanced [`RetainedGeoInstance`]s.

mod compile;
mod compile_instances;
mod entities;
mod geometry;
mod internal;
mod mesh_builders;
mod mesh_overlays;
mod mesh_polylines;
mod mesh_primitives;
mod objects;
mod picking;
mod transforms;
mod types;

pub use geometry::{EarthGeometry, EarthVertex};
pub(crate) use internal::{CompiledMeshEntry, PickableItemKind};
pub use objects::EarthWorld;
pub use types::{
    normalize_local_quat, quat_to_local_basis_enu, EarthMaterial, EarthMeshId, EarthObject,
    EarthObjectId, GeoOrientation, ObjectAnchor, ResolvedObjectTransform,
};

#[cfg(test)]
#[path = "tests.rs"]
mod quat_orientation_tests;
