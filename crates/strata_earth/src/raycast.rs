//! Complete terrain-, mode-, and scene-graph-aware 3D world raycasting, projection, and
//! manipulation helpers for `strata_earth`.
//!
//! Works consistently across **2D Flat Map**, **2.5D Local Tangent Plane**, and **Full 3D Curved Globe**
//! from centimetre-level zoom to orbital distances, supporting:
//! - Exact terrain & surface raycasting (`raycast_surface_ray`, `raycast_elevation_plane`, `raycast_tangent_plane`)
//! - Filtered multi-object & articulated assembly raycasting via local [`crate::bvh::MeshBvh`]
//!   and analytical primitive solvers, plus screen-space pixel tolerance for markers & polylines
//! - Consistent `screen_to_ray` / `world_to_screen` projection and axis/plane drag math.

use strata_render::camera64::DVec3;

use crate::geodesy::{
    ecef_to_geodetic, geodetic_to_ecef, project_morphed_point_and_frame, raycast_ellipsoid,
    screen_to_ray_for_morph, unproject_morphed_surface_lat_lon, wgs84, wrap_longitude, EarthCamera,
    GeoPosition, Geodetic, LocalFrame, SurfaceMorphParams,
};
use crate::scene_graph::{EntityId, PartId};
use crate::world::{
    CompiledMeshEntry, EarthObjectId, EarthWorld, PickableItemKind, ResolvedObjectTransform,
};

const MAX_TERRAIN_CEILING_M: f64 = 9_200.0;
const MIN_TERRAIN_FLOOR_M: f64 = -600.0;
const RAY_NEAR_EPS: f64 = 1e-6;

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

// -----------------------------------------------------------------------------
// Projection & Manipulation Utilities
// -----------------------------------------------------------------------------

/// Projects a [`Geodetic`] or ECEF [`DVec3`] point to viewport screen coordinates consistent with
/// `camera`, `morph`, and `up_override` (exact inverse of [`screen_to_ray_for_morph`]).
pub fn world_to_screen_for_morph(
    point: impl Into<WorldPoint>,
    viewport_width: f64,
    viewport_height: f64,
    camera: &EarthCamera,
    morph: SurfaceMorphParams,
    up_override: Option<DVec3>,
) -> Option<ProjectedScreenPoint> {
    if viewport_width <= 0.0 || viewport_height <= 0.0 {
        return None;
    }
    let placement = camera.placement_for_morph(morph, up_override);
    let eye = placement.eye;
    let aim = placement.aim;

    let forward = aim.sub(eye).normalize();
    if forward.length() < 1e-9 {
        return None;
    }
    let cam_up = if forward.cross(placement.up).length() < 1e-6 {
        let frame = LocalFrame::at(camera.focus.lat_deg, camera.focus.lon_deg);
        if forward.cross(frame.north).length() > 1e-6 {
            frame.north
        } else if forward.cross(frame.east).length() > 1e-6 {
            frame.east
        } else if forward.cross(DVec3::new(0.0, 0.0, 1.0)).length() > 1e-6 {
            DVec3::new(0.0, 0.0, 1.0)
        } else {
            DVec3::new(0.0, 1.0, 0.0)
        }
    } else {
        placement.up
    };
    let right = forward.cross(cam_up).normalize();
    let up = right.cross(forward).normalize();

    let world_pt = match point.into() {
        WorldPoint::Ecef(p) => p,
        WorldPoint::Geodetic(g) => {
            let (mut p, frame) =
                project_morphed_point_and_frame(g.lat_deg, g.lon_deg, g.height_m, morph);
            let map_2d = morph.map_2d_morph.clamp(0.0, 1.0);
            if crate::geodesy::is_canonical_2d_morph(map_2d)
                && morph.flat_blend >= crate::geodesy::CANONICAL_2D_MORPH_THRESHOLD
            {
                let world_circ = 2.0 * std::f64::consts::PI * wgs84::A;
                let delta_e = eye.sub(p).dot(frame.east);
                let wrap_shift = (delta_e / world_circ).round();
                if wrap_shift.abs() > 0.5 {
                    p = p.add(frame.east.scale(wrap_shift * world_circ));
                }
            }
            p
        }
    };

    let rel = world_pt.sub(eye);
    let depth_m = rel.dot(forward);
    if depth_m.abs() < 1e-9 {
        return None;
    }
    let in_front = depth_m > 0.0;
    let aspect = viewport_width / viewport_height.max(1.0);
    let tan_half_y = (placement.fov_y_deg.to_radians() * 0.5).tan();
    let tan_half_x = tan_half_y * aspect;

    let ndc_x = rel.dot(right) / (depth_m * tan_half_x.max(1e-9));
    let ndc_y = rel.dot(up) / (depth_m * tan_half_y.max(1e-9));
    let x = (ndc_x + 1.0) * 0.5 * viewport_width;
    let y = (1.0 - ndc_y) * 0.5 * viewport_height;
    let visible = in_front && (-1.0..=1.0).contains(&ndc_x) && (-1.0..=1.0).contains(&ndc_y);

    Some(ProjectedScreenPoint {
        x,
        y,
        ndc_x,
        ndc_y,
        depth_m,
        in_front,
        visible,
    })
}

/// Projects `ray` to the closest point on the infinite 3D line `(axis_origin_ecef, axis_dir_ecef)`.
///
/// Returns `None` when the ray is parallel to the axis or the closest intersection lies behind
/// the ray origin. Ideal for vertical altitude dragging and 3-axis transform gizmos.
pub fn project_ray_to_axis(
    ray: Ray3D,
    axis_origin_ecef: DVec3,
    axis_dir_ecef: DVec3,
) -> Option<AxisProjection> {
    let d_ray = ray.direction.normalize();
    let d_axis = axis_dir_ecef.normalize();
    if d_ray.length() < 1e-9 || d_axis.length() < 1e-9 {
        return None;
    }
    let w0 = ray.origin.sub(axis_origin_ecef);
    let b = d_ray.dot(d_axis);
    let denom = 1.0 - b * b;
    if denom < 1e-8 {
        return None;
    }
    let d = d_ray.dot(w0);
    let e = d_axis.dot(w0);
    let ray_t_m = (b * e - d) / denom;
    let axis_t_m = (e - b * d) / denom;
    if !ray_t_m.is_finite() || !axis_t_m.is_finite() || ray_t_m <= RAY_NEAR_EPS {
        return None;
    }
    let ray_point_ecef = ray.origin.add(d_ray.scale(ray_t_m));
    let axis_point_ecef = axis_origin_ecef.add(d_axis.scale(axis_t_m));
    let separation_m = ray_point_ecef.sub(axis_point_ecef).length();
    Some(AxisProjection {
        axis_t_m,
        ray_t_m,
        axis_point_ecef,
        ray_point_ecef,
        separation_m,
    })
}

/// Computes the signed drag displacement in metres along `(axis_origin_ecef, axis_dir_ecef)`
/// between `ray_start` and `ray_end`.
pub fn ray_axis_drag_delta_m(
    ray_start: Ray3D,
    ray_end: Ray3D,
    axis_origin_ecef: DVec3,
    axis_dir_ecef: DVec3,
) -> Option<f64> {
    let p0 = project_ray_to_axis(ray_start, axis_origin_ecef, axis_dir_ecef)?;
    let p1 = project_ray_to_axis(ray_end, axis_origin_ecef, axis_dir_ecef)?;
    Some(p1.axis_t_m - p0.axis_t_m)
}

/// Computes signed vertical Z/altitude drag displacement in metres at `origin_geodetic` under `morph`.
pub fn vertical_altitude_drag_delta_m(
    ray_start: Ray3D,
    ray_end: Ray3D,
    origin_geodetic: Geodetic,
    morph: SurfaceMorphParams,
) -> Option<f64> {
    let (origin_ecef, frame) = project_morphed_point_and_frame(
        origin_geodetic.lat_deg,
        origin_geodetic.lon_deg,
        origin_geodetic.height_m,
        morph,
    );
    ray_axis_drag_delta_m(ray_start, ray_end, origin_ecef, frame.up)
}

/// Computes exact horizontal tangent-plane drag displacement between `ray_start` and `ray_end`
/// on the local horizontal plane passing through `origin_geodetic` under `morph`.
pub fn horizontal_plane_drag_delta(
    ray_start: Ray3D,
    ray_end: Ray3D,
    origin_geodetic: Geodetic,
    morph: SurfaceMorphParams,
) -> Option<PlaneDragDelta> {
    let h0 = raycast_tangent_plane_ray(ray_start, origin_geodetic, morph)?;
    let h1 = raycast_tangent_plane_ray(ray_end, origin_geodetic, morph)?;
    let p0 = DVec3::new(h0.world_ecef[0], h0.world_ecef[1], h0.world_ecef[2]);
    let p1 = DVec3::new(h1.world_ecef[0], h1.world_ecef[1], h1.world_ecef[2]);
    let delta_ecef = p1.sub(p0);
    let (_, frame) = project_morphed_point_and_frame(
        origin_geodetic.lat_deg,
        origin_geodetic.lon_deg,
        origin_geodetic.height_m,
        morph,
    );
    Some(PlaneDragDelta {
        delta_ecef,
        delta_east_m: delta_ecef.dot(frame.east),
        delta_north_m: delta_ecef.dot(frame.north),
        start_geodetic: h0.geodetic(),
        end_geodetic: h1.geodetic(),
    })
}

// -----------------------------------------------------------------------------
// Elevation Plane & Tangent Plane Raycasting
// -----------------------------------------------------------------------------

/// Raycasts a world-space [`Ray3D`] against the constant-elevation surface `alt_msl_m` (metres
/// above WGS84 sea level) across 2D, 2.5D, and Full 3D.
pub fn raycast_elevation_plane_ray(
    ray: Ray3D,
    alt_msl_m: f64,
    morph: SurfaceMorphParams,
) -> Option<EarthRayHit> {
    let dir = ray.direction.normalize();
    if dir.length() < 1e-6 || !alt_msl_m.is_finite() {
        return None;
    }
    let flat_t = morph.flat_blend.clamp(0.0, 1.0);
    let map_2d = morph.map_2d_morph.clamp(0.0, 1.0);

    // 2D flat map or pure 2.5D plane
    if flat_t >= 1.0 - 1e-6 {
        let focus_surface = Geodetic::new(morph.focus.lat_deg, morph.focus.lon_deg, 0.0);
        let focus_frame = LocalFrame::at(focus_surface.lat_deg, focus_surface.lon_deg);
        let focus_ecef = geodetic_to_ecef(focus_surface);
        let plane_z = alt_msl_m * (1.0 - map_2d);
        let plane_origin = focus_ecef.add(focus_frame.up.scale(plane_z));
        let denom = dir.dot(focus_frame.up);
        if denom.abs() < 1e-9 {
            return None;
        }
        let t = plane_origin.sub(ray.origin).dot(focus_frame.up) / denom;
        if t <= RAY_NEAR_EPS {
            return None;
        }
        let hit_pt = ray.origin.add(dir.scale(t));
        let (lat_deg, lon_deg) = unproject_morphed_surface_lat_lon(hit_pt, alt_msl_m, morph);
        if !(-89.95..=89.95).contains(&lat_deg) {
            return None;
        }
        return Some(EarthRayHit {
            lat_deg,
            lon_deg,
            altitude_m: alt_msl_m,
            terrain_elevation_m: 0.0,
            world_ecef: [hit_pt.x, hit_pt.y, hit_pt.z],
            surface_normal_ecef: [focus_frame.up.x, focus_frame.up.y, focus_frame.up.z],
            distance_m: t,
            object_id: None,
        });
    }

    // Pure curved 3D ellipsoid at `alt_msl_m`
    if flat_t <= 1e-6 {
        let (t0, t1) = ray_ellipsoid_interval(ray.origin, dir, alt_msl_m)?;
        let t = if t0 > RAY_NEAR_EPS {
            t0
        } else if t1 > RAY_NEAR_EPS {
            t1
        } else {
            return None;
        };
        let hit_pt = ray.origin.add(dir.scale(t));
        let g = ecef_to_geodetic(hit_pt);
        let lon_deg = wrap_longitude(g.lon_deg);
        let frame = LocalFrame::at(g.lat_deg, lon_deg);
        return Some(EarthRayHit {
            lat_deg: g.lat_deg,
            lon_deg,
            altitude_m: alt_msl_m,
            terrain_elevation_m: 0.0,
            world_ecef: [hit_pt.x, hit_pt.y, hit_pt.z],
            surface_normal_ecef: [frame.up.x, frame.up.y, frame.up.z],
            distance_m: t,
            object_id: None,
        });
    }

    // Intermediate morph: solve against constant-altitude surface `alt_msl_m`.
    raycast_surface_ray(ray.origin, dir, true, morph, &|_, _| alt_msl_m)
}

/// Raycasts a world-space [`Ray3D`] against the local horizontal tangent plane passing through
/// `origin_geodetic` under `morph` (ideal for planar placement, dragging, and panning).
pub fn raycast_tangent_plane_ray(
    ray: Ray3D,
    origin_geodetic: Geodetic,
    morph: SurfaceMorphParams,
) -> Option<EarthRayHit> {
    let dir = ray.direction.normalize();
    if dir.length() < 1e-6 {
        return None;
    }
    let (mut plane_origin, plane_frame) = project_morphed_point_and_frame(
        origin_geodetic.lat_deg,
        origin_geodetic.lon_deg,
        origin_geodetic.height_m,
        morph,
    );
    let map_2d = morph.map_2d_morph.clamp(0.0, 1.0);
    if crate::geodesy::is_canonical_2d_morph(map_2d)
        && morph.flat_blend >= crate::geodesy::CANONICAL_2D_MORPH_THRESHOLD
    {
        let world_circ = 2.0 * std::f64::consts::PI * wgs84::A;
        let delta_e = ray.origin.sub(plane_origin).dot(plane_frame.east);
        let wrap_shift = (delta_e / world_circ).round();
        if wrap_shift.abs() > 0.5 {
            plane_origin = plane_origin.add(plane_frame.east.scale(wrap_shift * world_circ));
        }
    }
    let denom = dir.dot(plane_frame.up);
    if denom.abs() < 1e-9 {
        return None;
    }
    let t = plane_origin.sub(ray.origin).dot(plane_frame.up) / denom;
    if !t.is_finite() || t <= RAY_NEAR_EPS {
        return None;
    }
    let hit_pt = ray.origin.add(dir.scale(t));
    let (lat_deg, lon_deg, altitude_m) = if morph.flat_blend <= 1e-6 {
        let g = ecef_to_geodetic(hit_pt);
        (g.lat_deg, wrap_longitude(g.lon_deg), g.height_m)
    } else {
        let (lat, lon) = unproject_morphed_surface_lat_lon(hit_pt, origin_geodetic.height_m, morph);
        (lat, lon, origin_geodetic.height_m)
    };
    Some(EarthRayHit {
        lat_deg,
        lon_deg,
        altitude_m,
        terrain_elevation_m: 0.0,
        world_ecef: [hit_pt.x, hit_pt.y, hit_pt.z],
        surface_normal_ecef: [plane_frame.up.x, plane_frame.up.y, plane_frame.up.z],
        distance_m: t,
        object_id: None,
    })
}

// -----------------------------------------------------------------------------
// Exact Multi-Object & Unified Scene Raycasting
// -----------------------------------------------------------------------------

/// Raycasts `ray` against all visible scene objects/entities/assemblies/markers/polylines/overlays
/// matching `filter`, returning hits sorted nearest-first by `distance_m`.
#[allow(clippy::too_many_arguments)]
pub fn raycast_objects_ray(
    ray: Ray3D,
    viewport_height: f64,
    fov_y_deg: f64,
    elevation_enabled: bool,
    morph: SurfaceMorphParams,
    world: &EarthWorld,
    filter: &RaycastFilter,
    dem_sampler: &dyn Fn(f64, f64) -> f64,
) -> Vec<ObjectRayHit> {
    let dir = ray.direction.normalize();
    if dir.length() < 1e-6 || world.is_empty() {
        return Vec::new();
    }
    let items = world.collect_pickable_items(
        ray.origin,
        viewport_height,
        fov_y_deg,
        elevation_enabled,
        morph,
        dem_sampler,
    );
    let tan_half_fov = (fov_y_deg.to_radians() * 0.5).tan();
    let vp_h = viewport_height.max(1.0);
    let mut hits = Vec::new();

    for item in items {
        if filter.pickable_only && !item.pickable {
            continue;
        }
        if (item.layer_mask & filter.layer_mask) == 0 {
            continue;
        }
        if filter.exclude_entities.contains(&item.entity_id) {
            continue;
        }

        match item.kind {
            PickableItemKind::Mesh {
                mesh_id,
                anchor_ecef,
                model_cols,
                local_aabb_min,
                local_aabb_max,
                world_bounding_radius_m,
                geodetic,
                is_marker,
                is_overlay,
            } => {
                if is_marker && !filter.include_markers {
                    continue;
                }
                if is_overlay && !filter.include_overlays {
                    continue;
                }
                let anchor = DVec3::new(anchor_ecef[0], anchor_ecef[1], anchor_ecef[2]);
                let oc = anchor.sub(ray.origin);
                let proj = oc.dot(dir);
                let tol_m = if is_marker && filter.screen_tolerance_px > 0.0 {
                    let approx_d = proj.max(0.05);
                    filter.screen_tolerance_px * (2.0 * approx_d * tan_half_fov) / vp_h
                } else {
                    0.0
                };
                let r = world_bounding_radius_m.max(0.05) + tol_m;
                if proj + r < 0.0 || proj - r > filter.max_distance_m {
                    continue;
                }
                let perp_sq = (oc.dot(oc) - proj * proj).max(0.0);
                if perp_sq > r * r * 1.25 {
                    continue;
                }

                let mut mesh_hit: Option<(f64, DVec3)> = None;
                if let Some(entry) = world.compiled_mesh(mesh_id) {
                    mesh_hit = intersect_mesh_with_bvh(
                        ray.origin,
                        dir,
                        anchor_ecef,
                        model_cols,
                        local_aabb_min,
                        local_aabb_max,
                        entry,
                        filter.max_distance_m,
                    );
                }
                // Screen-space pixel tolerance fallback for markers/pins so small pins stay easy to pick
                if mesh_hit.is_none() && is_marker && tol_m > 0.0 && proj > RAY_NEAR_EPS {
                    let hit_r = world_bounding_radius_m.max(0.05) + tol_m;
                    if perp_sq <= hit_r * hit_r && proj <= filter.max_distance_m {
                        let t_sphere = (proj - (hit_r * hit_r - perp_sq).sqrt()).max(RAY_NEAR_EPS);
                        let n = dir.scale(-1.0);
                        mesh_hit = Some((t_sphere, n));
                    }
                }

                if let Some((t_hit, wn)) = mesh_hit {
                    if t_hit > RAY_NEAR_EPS && t_hit <= filter.max_distance_m {
                        let hit_pt = ray.origin.add(dir.scale(t_hit));
                        let hit_geo =
                            world_hit_to_geodetic(hit_pt, geodetic.height_m, morph);
                        hits.push(ObjectRayHit {
                            entity_id: item.entity_id,
                            part_id: item.part_id,
                            geodetic: hit_geo,
                            world_ecef: [hit_pt.x, hit_pt.y, hit_pt.z],
                            surface_normal_ecef: [wn.x, wn.y, wn.z],
                            distance_m: t_hit,
                        });
                    }
                }
            }
            PickableItemKind::Polyline {
                world_points,
                radius_m,
            } => {
                if !filter.include_polylines || world_points.len() < 2 {
                    continue;
                }
                let mut best_t = filter.max_distance_m;
                let mut best_hit: Option<(DVec3, DVec3, Geodetic)> = None;

                for seg in world_points.windows(2) {
                    let (a, ga, fa) = seg[0];
                    let (b, gb, _) = seg[1];
                    let Some((t_ray, u_seg, pt_ray, pt_seg)) =
                        closest_ray_to_segment(ray.origin, dir, a, b)
                    else {
                        continue;
                    };
                    if t_ray <= RAY_NEAR_EPS || t_ray >= best_t {
                        continue;
                    }
                    let mpp = (2.0 * t_ray * tan_half_fov) / vp_h;
                    let hit_r = radius_m + filter.screen_tolerance_px * mpp;
                    let sep = pt_ray.sub(pt_seg);
                    let dist = sep.length();
                    if dist <= hit_r {
                        best_t = t_ray;
                        let n = if dist > 1e-6 {
                            sep.scale(1.0 / dist)
                        } else {
                            fa.up
                        };
                        let dlon = wrap_longitude(gb.lon_deg - ga.lon_deg);
                        let interp_geo = Geodetic::new(
                            ga.lat_deg + (gb.lat_deg - ga.lat_deg) * u_seg,
                            wrap_longitude(ga.lon_deg + dlon * u_seg),
                            ga.height_m + (gb.height_m - ga.height_m) * u_seg,
                        );
                        best_hit = Some((pt_seg, n, interp_geo));
                    }
                }

                if let Some((pt, n, geo)) = best_hit {
                    hits.push(ObjectRayHit {
                        entity_id: item.entity_id,
                        part_id: item.part_id,
                        geodetic: geo,
                        world_ecef: [pt.x, pt.y, pt.z],
                        surface_normal_ecef: [n.x, n.y, n.z],
                        distance_m: best_t,
                    });
                }
            }
        }
    }

    hits.sort_by(|a, b| {
        a.distance_m
            .partial_cmp(&b.distance_m)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    hits
}

/// Raycasts `ray` against BOTH matching scene objects and the planetary terrain surface,
/// returning all intersections sorted front-to-back by `distance_m`.
#[allow(clippy::too_many_arguments)]
pub fn raycast_all_ray(
    ray: Ray3D,
    viewport_height: f64,
    fov_y_deg: f64,
    elevation_enabled: bool,
    morph: SurfaceMorphParams,
    world: Option<&EarthWorld>,
    filter: &RaycastFilter,
    dem_sampler: &dyn Fn(f64, f64) -> f64,
) -> Vec<SceneRayHit> {
    let mut out = Vec::new();
    if let Some(w) = world {
        for obj_hit in raycast_objects_ray(
            ray,
            viewport_height,
            fov_y_deg,
            elevation_enabled,
            morph,
            w,
            filter,
            dem_sampler,
        ) {
            out.push(SceneRayHit::Object(obj_hit));
        }
    }
    if let Some(terr_hit) =
        raycast_surface_ray(ray.origin, ray.direction, elevation_enabled, morph, dem_sampler)
    {
        if terr_hit.distance_m <= filter.max_distance_m {
            out.push(SceneRayHit::Terrain(terr_hit));
        }
    }
    out.sort_by(|a, b| {
        a.distance_m()
            .partial_cmp(&b.distance_m())
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    out
}

// -----------------------------------------------------------------------------
// Legacy Backwards-Compatible Entry Points & Terrain Raycaster
// -----------------------------------------------------------------------------

/// Raycasts a viewport pixel `(screen_x, screen_y)` against both pickable [`EarthWorld`] objects
/// and the planetary surface (terrain heightmap when `elevation_enabled`, sea level when disabled).
#[allow(clippy::too_many_arguments)]
pub fn raycast_viewport(
    screen_x: f64,
    screen_y: f64,
    viewport_width: f64,
    viewport_height: f64,
    camera: &EarthCamera,
    up_override: Option<DVec3>,
    elevation_enabled: bool,
    morph: SurfaceMorphParams,
    world: Option<&EarthWorld>,
    dem_sampler: &dyn Fn(f64, f64) -> f64,
) -> Option<EarthRayHit> {
    if viewport_width <= 0.0 || viewport_height <= 0.0 {
        return None;
    }
    let (ray_origin, ray_dir) = screen_to_ray_for_morph(
        screen_x,
        screen_y,
        viewport_width,
        viewport_height,
        camera,
        morph,
        up_override,
    );
    raycast_ray(
        ray_origin,
        ray_dir,
        viewport_height,
        camera.fov_y_deg,
        elevation_enabled,
        morph,
        world,
        dem_sampler,
    )
}

/// Raycasts a world-space ray `(ray_origin, ray_dir)` against pickable [`EarthWorld`] objects and
/// the planetary surface.
#[allow(clippy::too_many_arguments)]
pub fn raycast_ray(
    ray_origin: DVec3,
    ray_dir: DVec3,
    viewport_height: f64,
    fov_y_deg: f64,
    elevation_enabled: bool,
    morph: SurfaceMorphParams,
    world: Option<&EarthWorld>,
    dem_sampler: &dyn Fn(f64, f64) -> f64,
) -> Option<EarthRayHit> {
    let dir = ray_dir.normalize();
    if dir.length() < 1e-6 {
        return None;
    }

    let terrain_hit = raycast_surface_ray(ray_origin, dir, elevation_enabled, morph, dem_sampler);
    let max_t = terrain_hit.map(|h| h.distance_m).unwrap_or(f64::INFINITY);

    if let Some(w) = world {
        if !w.is_empty() {
            if let Some(obj_hit) = raycast_world_objects(
                ray_origin,
                dir,
                max_t,
                viewport_height,
                fov_y_deg,
                elevation_enabled,
                morph,
                w,
                dem_sampler,
            ) {
                return Some(obj_hit);
            }
        }
    }

    terrain_hit
}

/// Raycasts strictly against the planetary surface (ignoring [`EarthWorld`] objects),
/// robust across 2D close zoom (centimetres), 2.5D tilted terrain, and Full 3D orbital range.
pub fn raycast_surface_ray(
    ray_origin: DVec3,
    ray_dir: DVec3,
    elevation_enabled: bool,
    morph: SurfaceMorphParams,
    dem_sampler: &dyn Fn(f64, f64) -> f64,
) -> Option<EarthRayHit> {
    let dir = ray_dir.normalize();
    if dir.length() < 1e-6 {
        return None;
    }

    let flat_t = morph.flat_blend.clamp(0.0, 1.0);
    let map_2d = morph.map_2d_morph.clamp(0.0, 1.0);

    // 1. Pure 2D flat map mode (`map_2d_morph ~ 1.0`, `flat_blend ~ 1.0`).
    if map_2d >= 0.999 && flat_t >= 0.999 {
        let focus_surface = Geodetic::new(morph.focus.lat_deg, morph.focus.lon_deg, 0.0);
        let focus_frame = LocalFrame::at(focus_surface.lat_deg, focus_surface.lon_deg);
        let focus_ecef = geodetic_to_ecef(focus_surface);
        let denom = dir.dot(focus_frame.up);
        if denom.abs() < 1e-9 {
            return None;
        }
        let t = focus_ecef.sub(ray_origin).dot(focus_frame.up) / denom;
        if !t.is_finite() || t <= RAY_NEAR_EPS {
            return None;
        }
        let hit_pt = ray_origin.add(dir.scale(t));
        let (lat_deg, lon_deg) = unproject_morphed_surface_lat_lon(hit_pt, 0.0, morph);
        if !(-89.95..=89.95).contains(&lat_deg) {
            return None;
        }
        let terrain_elev = if elevation_enabled {
            dem_sampler(lat_deg, lon_deg)
        } else {
            0.0
        };
        return Some(EarthRayHit {
            lat_deg,
            lon_deg,
            altitude_m: terrain_elev,
            terrain_elevation_m: terrain_elev,
            world_ecef: [hit_pt.x, hit_pt.y, hit_pt.z],
            surface_normal_ecef: [focus_frame.up.x, focus_frame.up.y, focus_frame.up.z],
            distance_m: t,
            object_id: None,
        });
    }

    // 2. Smooth 0.0m sea-level surface when heightmap is disabled.
    if !elevation_enabled {
        if flat_t <= 1e-6 {
            let hit_pt = raycast_ellipsoid(ray_origin, dir)?;
            let t = hit_pt.sub(ray_origin).dot(dir);
            if !t.is_finite() || t <= RAY_NEAR_EPS {
                return None;
            }
            let g = ecef_to_geodetic(hit_pt);
            let lon_deg = wrap_longitude(g.lon_deg);
            let frame = LocalFrame::at(g.lat_deg, lon_deg);
            return Some(EarthRayHit {
                lat_deg: g.lat_deg,
                lon_deg,
                altitude_m: 0.0,
                terrain_elevation_m: 0.0,
                world_ecef: [hit_pt.x, hit_pt.y, hit_pt.z],
                surface_normal_ecef: [frame.up.x, frame.up.y, frame.up.z],
                distance_m: t,
                object_id: None,
            });
        }

        if flat_t >= 1.0 - 1e-6 {
            let focus_surface = Geodetic::new(morph.focus.lat_deg, morph.focus.lon_deg, 0.0);
            let focus_frame = LocalFrame::at(focus_surface.lat_deg, focus_surface.lon_deg);
            let focus_ecef = geodetic_to_ecef(focus_surface);
            let denom = dir.dot(focus_frame.up);
            if denom.abs() < 1e-9 {
                return None;
            }
            let t = focus_ecef.sub(ray_origin).dot(focus_frame.up) / denom;
            if !t.is_finite() || t <= RAY_NEAR_EPS {
                return None;
            }
            let hit_pt = ray_origin.add(dir.scale(t));
            let (lat_deg, lon_deg) = unproject_morphed_surface_lat_lon(hit_pt, 0.0, morph);
            if !(-89.95..=89.95).contains(&lat_deg) {
                return None;
            }
            return Some(EarthRayHit {
                lat_deg,
                lon_deg,
                altitude_m: 0.0,
                terrain_elevation_m: 0.0,
                world_ecef: [hit_pt.x, hit_pt.y, hit_pt.z],
                surface_normal_ecef: [focus_frame.up.x, focus_frame.up.y, focus_frame.up.z],
                distance_m: t,
                object_id: None,
            });
        }
    }

    // 3. General terrain-aware (and intermediate-morph) bracketed ray-march + bisection.
    let ceil_m = if elevation_enabled {
        MAX_TERRAIN_CEILING_M
    } else {
        50.0
    };
    let floor_m = if elevation_enabled {
        MIN_TERRAIN_FLOOR_M
    } else {
        -50.0
    };

    let (t_start, t_end) = compute_ray_search_bracket(ray_origin, dir, morph, ceil_m, floor_m)?;
    if t_end <= t_start {
        return None;
    }

    let eval_point = |t: f64| -> (f64, f64, f64, f64, DVec3) {
        let p = ray_origin.add(dir.scale(t));
        if flat_t <= 1e-6 {
            let g = ecef_to_geodetic(p);
            let lon = wrap_longitude(g.lon_deg);
            let terr = if elevation_enabled {
                dem_sampler(g.lat_deg, lon)
            } else {
                0.0
            };
            let up = LocalFrame::at(g.lat_deg, lon).up;
            return (g.height_m - terr, g.lat_deg, lon, terr, up);
        }
        if flat_t >= 1.0 - 1e-6 {
            let focus_surface = Geodetic::new(morph.focus.lat_deg, morph.focus.lon_deg, 0.0);
            let focus_frame = LocalFrame::at(focus_surface.lat_deg, focus_surface.lon_deg);
            let focus_ecef = geodetic_to_ecef(focus_surface);
            let plane_up = p.sub(focus_ecef).dot(focus_frame.up);
            let relief_scale = (1.0 - map_2d).max(1e-4);
            let ray_h = plane_up / relief_scale;
            let (lat, lon) = unproject_morphed_surface_lat_lon(p, ray_h, morph);
            let terr = if elevation_enabled {
                dem_sampler(lat, lon)
            } else {
                0.0
            };
            return (ray_h - terr, lat, lon, terr, focus_frame.up);
        }

        let (lat0, lon0) = unproject_morphed_surface_lat_lon(p, 0.0, morph);
        let (p0, frame0) = project_morphed_point_and_frame(lat0, lon0, 0.0, morph);
        let approx_h = p.sub(p0).dot(frame0.up) / (1.0 - map_2d * flat_t).max(0.05);
        let (lat, lon) = unproject_morphed_surface_lat_lon(p, approx_h, morph);
        let terr = if elevation_enabled {
            dem_sampler(lat, lon)
        } else {
            0.0
        };
        let (p_surf, surf_frame) = project_morphed_point_and_frame(lat, lon, terr, morph);
        let res = p.sub(p_surf).dot(surf_frame.up);
        (res, lat, lon, terr, surf_frame.up)
    };

    const MARCH_STEPS: usize = 128;
    let span = t_end - t_start;
    let sample_t = |i: usize| -> f64 {
        let u = i as f64 / MARCH_STEPS as f64;
        // Quadratic bias near t_start only when near-field span is moderate; use uniform steps
        // at orbital distances where the surface lies near the middle/end of the shell bracket.
        let s = if span > 50_000.0 && t_start < 500_000.0 {
            0.35 * u + 0.65 * u * u
        } else {
            u
        };
        t_start + span * s
    };

    let mut prev_t = t_start;
    let (mut prev_res, _, _, _, _) = eval_point(prev_t);
    let mut bracket: Option<(f64, f64, f64, f64)> = None;

    // Handle starting right at surface level (e.g., cm zoom just above DEM or slight rounding)
    if prev_res <= 0.0 && prev_res > -2.0 {
        bracket = Some((prev_t, prev_t, prev_res, prev_res));
    }

    if bracket.is_none() {
        for step in 1..=MARCH_STEPS {
            let curr_t = sample_t(step);
            let (curr_res, _, _, _, _) = eval_point(curr_t);
            if prev_res >= 0.0 && curr_res <= 0.0 {
                bracket = Some((prev_t, curr_t, prev_res, curr_res));
                break;
            }
            prev_t = curr_t;
            prev_res = curr_res;
        }
    }

    // Orbital / grazing ellipsoid safety net: if the coarse shell march stepped over a grazing
    // hit on the WGS84 ellipsoid in 3D mode, explicitly bracket around the exact ellipsoid hit!
    if bracket.is_none() && flat_t <= 1e-6 {
        if let Some(ellip_pt) = raycast_ellipsoid(ray_origin, dir) {
            let t_el = ellip_pt.sub(ray_origin).dot(dir);
            if t_el > RAY_NEAR_EPS {
                let (r_el, _, _, _, _) = eval_point(t_el);
                if r_el <= 0.0 {
                    let lo = t_start.min(t_el);
                    let (r_lo, _, _, _, _) = eval_point(lo);
                    if r_lo >= 0.0 {
                        bracket = Some((lo, t_el, r_lo, r_el));
                    } else {
                        bracket = Some((t_el, t_el, r_el, r_el));
                    }
                } else {
                    // Terrain at ellip hit is below sea level (e.g. depression): search slightly deeper
                    let hi = t_end.max(t_el + 25_000.0);
                    let (r_hi, _, _, _, _) = eval_point(hi);
                    if r_hi <= 0.0 {
                        bracket = Some((t_el, hi, r_el, r_hi));
                    }
                }
            }
        }
    }

    let (mut lo_t, mut hi_t, mut lo_res, mut hi_res) = bracket?;
    if hi_t > lo_t {
        for _ in 0..20 {
            let mid_t = 0.5 * (lo_t + hi_t);
            let (mid_res, _, _, _, _) = eval_point(mid_t);
            if mid_res > 0.0 {
                lo_t = mid_t;
                lo_res = mid_res;
            } else {
                hi_t = mid_t;
                hi_res = mid_res;
            }
        }
    }

    let denom = lo_res - hi_res;
    let hit_t = if denom.abs() > 1e-9 && hi_t > lo_t {
        (lo_t + (hi_t - lo_t) * (lo_res / denom)).clamp(lo_t, hi_t)
    } else {
        0.5 * (lo_t + hi_t)
    };

    let (_res, lat_deg, lon_deg, terrain_elev, surf_up) = eval_point(hit_t);
    if !(-89.95..=89.95).contains(&lat_deg) {
        return None;
    }

    let (exact_world, exact_frame) =
        project_morphed_point_and_frame(lat_deg, lon_deg, terrain_elev, morph);
    let normal = if elevation_enabled {
        estimate_terrain_normal(lat_deg, lon_deg, terrain_elev, morph, dem_sampler)
            .unwrap_or(exact_frame.up)
    } else {
        surf_up
    };

    Some(EarthRayHit {
        lat_deg,
        lon_deg,
        altitude_m: terrain_elev,
        terrain_elevation_m: terrain_elev,
        world_ecef: [exact_world.x, exact_world.y, exact_world.z],
        surface_normal_ecef: [normal.x, normal.y, normal.z],
        distance_m: hit_t,
        object_id: None,
    })
}

fn estimate_terrain_normal(
    lat_deg: f64,
    lon_deg: f64,
    center_elev_m: f64,
    morph: SurfaceMorphParams,
    dem_sampler: &dyn Fn(f64, f64) -> f64,
) -> Option<DVec3> {
    let eps_deg = 0.00025; // ~28m finite-difference baseline
    let lat_n = (lat_deg + eps_deg).clamp(-89.94, 89.94);
    let lon_e = wrap_longitude(lon_deg + eps_deg);
    let h_n = dem_sampler(lat_n, lon_deg);
    let h_e = dem_sampler(lat_deg, lon_e);
    let (p0, _) = project_morphed_point_and_frame(lat_deg, lon_deg, center_elev_m, morph);
    let (pe, _) = project_morphed_point_and_frame(lat_deg, lon_e, h_e, morph);
    let (pn, _) = project_morphed_point_and_frame(lat_n, lon_deg, h_n, morph);
    let n = pe.sub(p0).cross(pn.sub(p0));
    if n.length() > 1e-6 {
        Some(n.normalize())
    } else {
        None
    }
}

fn ray_ellipsoid_interval(ray_origin: DVec3, dir: DVec3, inflate_m: f64) -> Option<(f64, f64)> {
    let inv_a = 1.0 / (wgs84::A + inflate_m);
    let inv_b = 1.0 / (wgs84::B + inflate_m);
    let p0 = DVec3::new(
        ray_origin.x * inv_a,
        ray_origin.y * inv_a,
        ray_origin.z * inv_b,
    );
    let d = DVec3::new(dir.x * inv_a, dir.y * inv_a, dir.z * inv_b);
    let a = d.x * d.x + d.y * d.y + d.z * d.z;
    let b = 2.0 * (p0.x * d.x + p0.y * d.y + p0.z * d.z);
    let c = p0.x * p0.x + p0.y * p0.y + p0.z * p0.z - 1.0;
    let disc = b * b - 4.0 * a * c;
    if disc < 0.0 {
        return None;
    }
    let s = disc.sqrt();
    let t0 = (-b - s) / (2.0 * a);
    let t1 = (-b + s) / (2.0 * a);
    if t1 <= RAY_NEAR_EPS {
        return None;
    }
    Some((t0, t1))
}

fn ray_flat_band_interval(
    ray_origin: DVec3,
    dir: DVec3,
    morph: SurfaceMorphParams,
    ceil_m: f64,
    floor_m: f64,
) -> Option<(f64, f64)> {
    let focus_surface = Geodetic::new(morph.focus.lat_deg, morph.focus.lon_deg, 0.0);
    let focus_frame = LocalFrame::at(focus_surface.lat_deg, focus_surface.lon_deg);
    let focus_ecef = geodetic_to_ecef(focus_surface);
    let relief_scale = (1.0 - morph.map_2d_morph.clamp(0.0, 1.0)).max(1e-4);
    let z_ceil = ceil_m * relief_scale;
    let z_floor = floor_m * relief_scale;
    let u0 = ray_origin.sub(focus_ecef).dot(focus_frame.up);
    let du = dir.dot(focus_frame.up);

    if du < -1e-7 {
        let t_enter = if u0 > z_ceil {
            (z_ceil - u0) / du
        } else {
            RAY_NEAR_EPS
        };
        let t_exit = (z_floor - u0) / du;
        if t_exit <= RAY_NEAR_EPS {
            return None;
        }
        let start = t_enter.max(RAY_NEAR_EPS);
        Some((start, t_exit.max(start + 1e-3)))
    } else if du > 1e-7 {
        if u0 > z_ceil {
            return None;
        }
        let t_enter = if u0 < z_floor {
            ((z_floor - u0) / du).max(RAY_NEAR_EPS)
        } else {
            RAY_NEAR_EPS
        };
        let t_exit = ((z_ceil - u0) / du).min(200_000.0);
        if t_exit <= t_enter {
            return None;
        }
        Some((t_enter, t_exit))
    } else if u0 >= z_floor && u0 <= z_ceil {
        Some((RAY_NEAR_EPS, 150_000.0))
    } else {
        None
    }
}

fn compute_ray_search_bracket(
    ray_origin: DVec3,
    dir: DVec3,
    morph: SurfaceMorphParams,
    ceil_m: f64,
    floor_m: f64,
) -> Option<(f64, f64)> {
    let flat_t = morph.flat_blend.clamp(0.0, 1.0);
    if flat_t >= 1.0 - 1e-6 {
        return ray_flat_band_interval(ray_origin, dir, morph, ceil_m, floor_m);
    }

    let curved = ray_ellipsoid_interval(ray_origin, dir, ceil_m).map(|(outer_t0, outer_t1)| {
        let t_start = outer_t0.max(RAY_NEAR_EPS);
        let t_end = match ray_ellipsoid_interval(ray_origin, dir, floor_m) {
            Some((inner_t0, _)) if inner_t0 > t_start => inner_t0,
            _ => outer_t1,
        };
        (t_start, t_end)
    });

    if flat_t <= 1e-6 {
        return curved;
    }

    let flat = ray_flat_band_interval(ray_origin, dir, morph, ceil_m + 5_000.0, floor_m - 5_000.0);
    match (curved, flat) {
        (Some((c0, c1)), Some((f0, f1))) => Some((c0.min(f0).max(RAY_NEAR_EPS), c1.max(f1))),
        (Some(c), None) => Some(c),
        (None, Some(f)) => Some(f),
        (None, None) => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn raycast_world_objects(
    ray_origin: DVec3,
    dir: DVec3,
    max_t: f64,
    viewport_height: f64,
    fov_y_deg: f64,
    elevation_enabled: bool,
    morph: SurfaceMorphParams,
    world: &EarthWorld,
    dem_sampler: &dyn Fn(f64, f64) -> f64,
) -> Option<EarthRayHit> {
    let mut best_t = max_t;
    let mut best_hit: Option<(ResolvedObjectTransform, DVec3)> = None;

    for (tf, mesh) in world.iter_pickable_resolved(
        ray_origin,
        viewport_height,
        fov_y_deg,
        elevation_enabled,
        morph,
        dem_sampler,
    ) {
        let anchor = DVec3::new(tf.anchor_ecef[0], tf.anchor_ecef[1], tf.anchor_ecef[2]);
        let oc = anchor.sub(ray_origin);
        let proj = oc.dot(dir);
        let r = tf.world_bounding_radius_m.max(0.1);
        if proj + r < 0.0 || proj - r > best_t {
            continue;
        }
        let perp_sq = oc.dot(oc) - proj * proj;
        if perp_sq > r * r * 1.15 {
            continue;
        }

        if let Some((t_hit, world_normal)) = intersect_mesh_with_bvh(
            ray_origin,
            dir,
            tf.anchor_ecef,
            tf.model_cols,
            tf.local_aabb_min,
            tf.local_aabb_max,
            mesh,
            best_t,
        ) {
            if t_hit < best_t {
                best_t = t_hit;
                best_hit = Some((tf, world_normal));
            }
        }
    }

    let (tf, normal) = best_hit?;
    let hit_pt = ray_origin.add(dir.scale(best_t));
    let (lat_deg, lon_deg) =
        unproject_morphed_surface_lat_lon(hit_pt, tf.resolved_altitude_m, morph);
    let terrain_elev = if elevation_enabled {
        dem_sampler(lat_deg, lon_deg)
    } else {
        0.0
    };
    let (p_zero, frame_zero) = project_morphed_point_and_frame(lat_deg, lon_deg, 0.0, morph);
    let relief_scale = (1.0 - morph.map_2d_morph.clamp(0.0, 1.0)).max(0.05);
    let altitude_m = if morph.map_2d_morph >= 0.999 {
        tf.resolved_altitude_m
    } else {
        hit_pt.sub(p_zero).dot(frame_zero.up) / relief_scale
    };

    Some(EarthRayHit {
        lat_deg,
        lon_deg,
        altitude_m,
        terrain_elevation_m: terrain_elev,
        world_ecef: [hit_pt.x, hit_pt.y, hit_pt.z],
        surface_normal_ecef: [normal.x, normal.y, normal.z],
        distance_m: best_t,
        object_id: Some(tf.object_id),
    })
}

#[allow(clippy::too_many_arguments)]
fn intersect_mesh_with_bvh(
    ray_origin: DVec3,
    dir: DVec3,
    anchor_ecef: [f64; 3],
    model_cols: [[f64; 3]; 3],
    local_aabb_min: [f32; 3],
    local_aabb_max: [f32; 3],
    mesh: &CompiledMeshEntry,
    max_t: f64,
) -> Option<(f64, DVec3)> {
    let c0 = DVec3::new(model_cols[0][0], model_cols[0][1], model_cols[0][2]);
    let c1 = DVec3::new(model_cols[1][0], model_cols[1][1], model_cols[1][2]);
    let c2 = DVec3::new(model_cols[2][0], model_cols[2][1], model_cols[2][2]);

    let r0 = c1.cross(c2);
    let det = c0.dot(r0);
    if det.abs() < 1e-14 {
        return None;
    }
    let inv_det = 1.0 / det;
    let r1 = c2.cross(c0);
    let r2 = c0.cross(c1);

    let anchor = DVec3::new(anchor_ecef[0], anchor_ecef[1], anchor_ecef[2]);
    let rel_o = ray_origin.sub(anchor);
    let lo = [
        r0.dot(rel_o) * inv_det,
        r1.dot(rel_o) * inv_det,
        r2.dot(rel_o) * inv_det,
    ];
    let ld = [
        r0.dot(dir) * inv_det,
        r1.dot(dir) * inv_det,
        r2.dot(dir) * inv_det,
    ];

    if !ray_intersects_aabb(lo, ld, local_aabb_min, local_aabb_max, max_t) {
        return None;
    }

    let (best_t, ln) = mesh
        .bvh
        .intersect_ray(lo, ld, &mesh.asset.vertices, &mesh.asset.indices, max_t)?;

    let wn_raw = r0
        .scale(ln[0] * det.signum())
        .add(r1.scale(ln[1] * det.signum()))
        .add(r2.scale(ln[2] * det.signum()));
    let wn = if wn_raw.length() > 1e-9 {
        let mut n = wn_raw.normalize();
        if n.dot(dir) > 0.0 {
            n = n.scale(-1.0);
        }
        n
    } else {
        dir.scale(-1.0)
    };
    Some((best_t, wn))
}

fn world_hit_to_geodetic(hit_pt: DVec3, fallback_alt_m: f64, morph: SurfaceMorphParams) -> Geodetic {
    let (lat_deg, lon_deg) = unproject_morphed_surface_lat_lon(hit_pt, fallback_alt_m, morph);
    let altitude_m = if morph.map_2d_morph >= 0.999 {
        fallback_alt_m
    } else if morph.flat_blend <= 1e-6 {
        ecef_to_geodetic(hit_pt).height_m
    } else {
        let (p_zero, frame_zero) = project_morphed_point_and_frame(lat_deg, lon_deg, 0.0, morph);
        let relief_scale = (1.0 - morph.map_2d_morph.clamp(0.0, 1.0)).max(0.05);
        hit_pt.sub(p_zero).dot(frame_zero.up) / relief_scale
    };
    Geodetic::new(lat_deg, lon_deg, altitude_m)
}

/// Closest approach between a ray `(ray_origin, ray_dir)` (`t >= 0`) and finite 3D segment `[a, b]`
/// (`u in [0, 1]`). Returns `(t_ray, u_seg, point_on_ray, point_on_segment)`.
fn closest_ray_to_segment(
    ray_origin: DVec3,
    ray_dir: DVec3,
    a: DVec3,
    b: DVec3,
) -> Option<(f64, f64, DVec3, DVec3)> {
    let seg = b.sub(a);
    let c = seg.dot(seg);
    let w0 = ray_origin.sub(a);
    if c < 1e-12 {
        let t = (-ray_dir.dot(w0)).max(0.0);
        let pr = ray_origin.add(ray_dir.scale(t));
        return Some((t, 0.0, pr, a));
    }
    let a_dot = 1.0; // ray_dir is unit length
    let b_dot = ray_dir.dot(seg);
    let d = ray_dir.dot(w0);
    let e = seg.dot(w0);
    let denom = a_dot * c - b_dot * b_dot;

    let (mut t_ray, mut u_seg) = if denom.abs() > 1e-12 {
        let u = ((a_dot * e - b_dot * d) / denom).clamp(0.0, 1.0);
        let t = (b_dot * u - d).max(0.0);
        (t, u)
    } else {
        // Nearly parallel: clamp endpoint closest to ray
        let u = (e / c).clamp(0.0, 1.0);
        let t = (b_dot * u - d).max(0.0);
        (t, u)
    };
    // Re-clamp u against final t_ray if t_ray hit 0.0
    if t_ray == 0.0 {
        u_seg = (e / c).clamp(0.0, 1.0);
        t_ray = (b_dot * u_seg - d).max(0.0);
    }

    let pr = ray_origin.add(ray_dir.scale(t_ray));
    let ps = a.add(seg.scale(u_seg));
    Some((t_ray, u_seg, pr, ps))
}

#[inline]
fn ray_intersects_aabb(
    lo: [f64; 3],
    ld: [f64; 3],
    min_b: [f32; 3],
    max_b: [f32; 3],
    max_t: f64,
) -> bool {
    let mut t_min = 0.0_f64;
    let mut t_max = max_t;
    for k in 0..3 {
        let b0 = min_b[k] as f64 - 1e-4;
        let b1 = max_b[k] as f64 + 1e-4;
        if ld[k].abs() < 1e-12 {
            if lo[k] < b0 || lo[k] > b1 {
                return false;
            }
        } else {
            let inv = 1.0 / ld[k];
            let mut t1 = (b0 - lo[k]) * inv;
            let mut t2 = (b1 - lo[k]) * inv;
            if t1 > t2 {
                std::mem::swap(&mut t1, &mut t2);
            }
            t_min = t_min.max(t1);
            t_max = t_max.min(t2);
            if t_min > t_max {
                return false;
            }
        }
    }
    t_max > RAY_NEAR_EPS
}
