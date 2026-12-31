//! Complete terrain-, mode-, and scene-graph-aware 3D world raycasting, projection, and
//! manipulation helpers for `strata_earth`.
//!
//! Works consistently across **2D Flat Map**, **2.5D Local Tangent Plane**, and **Full 3D Curved Globe**
//! from centimetre-level zoom to orbital distances, supporting:
//! - Exact terrain & surface raycasting (`raycast_surface_ray`, `raycast_elevation_plane`, `raycast_tangent_plane`)
//! - Filtered multi-object & articulated assembly raycasting via local [`crate::bvh::MeshBvh`]
//!   and analytical primitive solvers, plus screen-space pixel tolerance for markers & polylines
//! - Consistent `screen_to_ray` / `world_to_screen` projection and axis/plane drag math.

mod gizmo;
mod objects;
mod surface;

use strata_render::camera64::DVec3;

use crate::geodesy::{GeoPosition, Geodetic};
use crate::scene_graph::{EntityId, PartId};
use crate::world::EarthObjectId;

pub use self::gizmo::{
    horizontal_plane_drag_delta, project_ray_to_axis, ray_axis_drag_delta_m,
    raycast_elevation_plane_ray, raycast_tangent_plane_ray, vertical_altitude_drag_delta_m,
    world_to_screen_for_morph,
};
pub use self::objects::{
    raycast_all_ray, raycast_objects_ray, raycast_ray, raycast_viewport,
};
pub use self::surface::raycast_surface_ray;

pub(super) const RAY_NEAR_EPS: f64 = 1e-6;

/// 3D world-space ray in ECEF / morphed coordinates (metres).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ray3D {
    pub origin: DVec3,
    pub direction: DVec3,
}

impl Ray3D {
    #[inline]
    pub fn new(origin: DVec3, direction: DVec3) -> Self {
        Self {
            origin,
            direction: direction.normalize(),
        }
    }

    #[inline]
    pub fn at(&self, t: f64) -> DVec3 {
        self.origin.add(self.direction.scale(t))
    }
}

/// World-space coordinate input for [`world_to_screen_for_morph`] and viewport projection helpers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WorldPoint {
    Geodetic(Geodetic),
    Ecef(DVec3),
}

impl From<Geodetic> for WorldPoint {
    #[inline]
    fn from(g: Geodetic) -> Self {
        Self::Geodetic(g)
    }
}

impl From<GeoPosition> for WorldPoint {
    #[inline]
    fn from(p: GeoPosition) -> Self {
        Self::Geodetic(Geodetic::new(p.lat_deg, p.lon_deg, p.altitude_m))
    }
}

impl From<DVec3> for WorldPoint {
    #[inline]
    fn from(v: DVec3) -> Self {
        Self::Ecef(v)
    }
}

impl From<[f64; 3]> for WorldPoint {
    #[inline]
    fn from(v: [f64; 3]) -> Self {
        Self::Ecef(DVec3::new(v[0], v[1], v[2]))
    }
}

/// Screen-space projection result matching the exact active camera & 2D/2.5D/3D surface morph.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProjectedScreenPoint {
    /// Viewport logical X coordinate (`0.0` left .. `viewport_width` right).
    pub x: f64,
    /// Viewport logical Y coordinate (`0.0` top .. `viewport_height` bottom).
    pub y: f64,
    /// Normalized device X (`-1.0..=1.0` inside viewport).
    pub ndc_x: f64,
    /// Normalized device Y (`-1.0..=1.0` inside viewport; `+1` top).
    pub ndc_y: f64,
    /// Forward depth in metres along the camera optical axis (`> 0` in front of eye).
    pub depth_m: f64,
    /// `true` when point lies strictly in front of the camera (`depth_m > 0`).
    pub in_front: bool,
    /// `true` when `in_front` and inside `[-1, 1] × [-1, 1]` viewport bounds.
    pub visible: bool,
}

/// Closest-point projection of a 3D ray onto an arbitrary world axis (e.g., vertical altitude
/// drag or a local transform gizmo handle axis).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AxisProjection {
    /// Signed distance in metres along `axis_dir_ecef` from `axis_origin_ecef`.
    pub axis_t_m: f64,
    /// Forward distance along the camera ray in metres (`> 0`).
    pub ray_t_m: f64,
    /// Closest point on the axis line in world ECEF / morphed coordinates.
    pub axis_point_ecef: DVec3,
    /// Closest point on the camera ray in world ECEF / morphed coordinates.
    pub ray_point_ecef: DVec3,
    /// Perpendicular separation distance in metres between ray and axis.
    pub separation_m: f64,
}

/// Horizontal tangent-plane drag delta computed between two screen rays.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlaneDragDelta {
    /// World-space displacement vector `end - start` in ECEF / morphed metres.
    pub delta_ecef: DVec3,
    /// Local East displacement in metres at `origin_geodetic`.
    pub delta_east_m: f64,
    /// Local North displacement in metres at `origin_geodetic`.
    pub delta_north_m: f64,
    /// Plane intersection coordinate for the start ray.
    pub start_geodetic: Geodetic,
    /// Plane intersection coordinate for the end ray.
    pub end_geodetic: Geodetic,
}

/// Filtering and tolerance parameters for [`raycast_objects_ray`] and [`raycast_all_ray`].
#[derive(Debug, Clone, PartialEq)]
pub struct RaycastFilter {
    /// Bitmask tested via `(entity.layer_mask & filter.layer_mask) != 0` (default `u32::MAX`).
    pub layer_mask: u32,
    /// When `true` (default), skips entities/parts whose effective `pickable` flag is `false`.
    pub pickable_only: bool,
    /// Entities excluded from intersection (e.g. currently dragged object or ghost preview).
    pub exclude_entities: Vec<EntityId>,
    /// Include [`crate::scene_graph::EntityKind::Marker`] entities (default `true`).
    pub include_markers: bool,
    /// Include [`crate::scene_graph::EntityKind::Polyline`] entities (default `true`).
    pub include_polylines: bool,
    /// Include [`crate::scene_graph::EntityKind::Overlay`] entities (default `true`).
    pub include_overlays: bool,
    /// Screen-space pixel tolerance for picking thin polylines and markers (default `6.0 px`).
    pub screen_tolerance_px: f64,
    /// Maximum ray distance in metres (default `f64::INFINITY`).
    pub max_distance_m: f64,
}

impl Default for RaycastFilter {
    fn default() -> Self {
        Self {
            layer_mask: u32::MAX,
            pickable_only: true,
            exclude_entities: Vec::new(),
            include_markers: true,
            include_polylines: true,
            include_overlays: true,
            screen_tolerance_px: 6.0,
            max_distance_m: f64::INFINITY,
        }
    }
}

impl RaycastFilter {
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn with_layer_mask(mut self, mask: u32) -> Self {
        self.layer_mask = mask;
        self
    }

    #[inline]
    pub fn with_pickable_only(mut self, pickable_only: bool) -> Self {
        self.pickable_only = pickable_only;
        self
    }

    #[inline]
    pub fn excluding_entity(mut self, id: EntityId) -> Self {
        self.exclude_entities.push(id);
        self
    }

    pub fn excluding_entities(mut self, ids: impl IntoIterator<Item = EntityId>) -> Self {
        self.exclude_entities.extend(ids);
        self
    }

    #[inline]
    pub fn with_include_markers(mut self, include: bool) -> Self {
        self.include_markers = include;
        self
    }

    #[inline]
    pub fn with_include_polylines(mut self, include: bool) -> Self {
        self.include_polylines = include;
        self
    }

    #[inline]
    pub fn with_include_overlays(mut self, include: bool) -> Self {
        self.include_overlays = include;
        self
    }

    #[inline]
    pub fn with_screen_tolerance_px(mut self, px: f64) -> Self {
        self.screen_tolerance_px = px.max(0.0);
        self
    }

    #[inline]
    pub fn with_max_distance_m(mut self, max_dist_m: f64) -> Self {
        self.max_distance_m = max_dist_m.max(0.0);
        self
    }
}

/// Exact intersection against a scene entity, articulated assembly sub-part, marker, polyline, or overlay.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObjectRayHit {
    pub entity_id: EntityId,
    /// `Some(part_id)` when hitting an articulated assembly sub-part or transform gizmo axis.
    pub part_id: Option<PartId>,
    pub geodetic: Geodetic,
    pub world_ecef: [f64; 3],
    pub surface_normal_ecef: [f64; 3],
    pub distance_m: f64,
}

/// Unified hit returned by `raycast_all`, combining sorted object hits and terrain surface hit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SceneRayHit {
    Object(ObjectRayHit),
    Terrain(EarthRayHit),
}

impl SceneRayHit {
    #[inline]
    pub fn distance_m(&self) -> f64 {
        match self {
            Self::Object(h) => h.distance_m,
            Self::Terrain(h) => h.distance_m,
        }
    }

    #[inline]
    pub fn geodetic(&self) -> Geodetic {
        match self {
            Self::Object(h) => h.geodetic,
            Self::Terrain(h) => Geodetic::new(h.lat_deg, h.lon_deg, h.altitude_m),
        }
    }

    #[inline]
    pub fn world_ecef(&self) -> [f64; 3] {
        match self {
            Self::Object(h) => h.world_ecef,
            Self::Terrain(h) => h.world_ecef,
        }
    }

    #[inline]
    pub fn surface_normal_ecef(&self) -> [f64; 3] {
        match self {
            Self::Object(h) => h.surface_normal_ecef,
            Self::Terrain(h) => h.surface_normal_ecef,
        }
    }

    #[inline]
    pub fn as_object(&self) -> Option<&ObjectRayHit> {
        match self {
            Self::Object(h) => Some(h),
            Self::Terrain(_) => None,
        }
    }

    #[inline]
    pub fn as_terrain(&self) -> Option<&EarthRayHit> {
        match self {
            Self::Terrain(h) => Some(h),
            Self::Object(_) => None,
        }
    }
}

/// Result of raycasting a screen coordinate or 3D ray against the planetary surface and [`EarthWorld`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EarthRayHit {
    /// Geodetic latitude in degrees (`[-90, 90]`).
    pub lat_deg: f64,
    /// Geodetic longitude in degrees (`[-180, 180]`).
    pub lon_deg: f64,
    /// World altitude in metres above WGS84 sea level at the intersection point.
    ///
    /// On ground hits: equals `terrain_elevation_m` when `elevation_enabled == true`, and `0.0`
    /// when `elevation_enabled == false`.
    pub altitude_m: f64,
    /// Sampled DEM terrain elevation at `(lat_deg, lon_deg)` (`0.0` when `elevation_enabled == false`).
    pub terrain_elevation_m: f64,
    /// Intersection position in world ECEF / morphed coordinates (metres).
    pub world_ecef: [f64; 3],
    /// Outward unit surface normal at the intersection in world ECEF / morphed coordinates.
    pub surface_normal_ecef: [f64; 3],
    /// Distance from camera eye along the ray in metres.
    pub distance_m: f64,
    /// `Some(id)` if the ray struck a pickable [`crate::world::EarthObject`] closer than the terrain.
    pub object_id: Option<EarthObjectId>,
}

impl EarthRayHit {
    #[inline]
    pub const fn geodetic(&self) -> Geodetic {
        Geodetic::new(self.lat_deg, self.lon_deg, self.altitude_m)
    }
}
