use strata_render::camera64::DVec3;

use crate::geodesy::{
    geodetic_distance_m, project_morphed_point_and_frame, wgs84, wrap_longitude, AltitudeMode,
    GeoPosition, Geodetic, LocalFrame, SurfaceMorphParams,
};

use super::{MaterialHandle, MeshHandle, PartId};

/// Thickness mode for [`GeoPolyline`] rendering across street-level to orbital zoom.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PolylineWidth {
    /// Fixed physical world diameter in metres.
    WorldMeters(f64),
    /// Constant apparent screen width in logical pixels, clamped to `[min_world_m, max_world_m]`.
    ScreenPixels {
        width_px: f32,
        min_world_m: f64,
        max_world_m: f64,
    },
    /// Physical `base_m` diameter up close, expanding smoothly to maintain `[min_px, max_px]` on screen.
    RangeAdaptive {
        base_m: f64,
        min_px: f32,
        max_px: f32,
    },
}

impl Default for PolylineWidth {
    fn default() -> Self {
        Self::ScreenPixels {
            width_px: 3.0,
            min_world_m: 0.15,
            max_world_m: 40_000.0,
        }
    }
}

/// Native geospatial polyline with optional great-circle subdivision, DEM terrain draping,
/// 2D flat rendering, and screen-space or range-adaptive thickness.
#[derive(Debug, Clone, PartialEq)]
pub struct GeoPolyline {
    pub points: Vec<GeoPosition>,
    pub width: PolylineWidth,
    /// When `true` (default), long legs are subdivided along WGS84 great-circle arcs.
    pub great_circle: bool,
    /// When `true`, segments are subdivided and draped onto live DEM terrain (`+ terrain_offset_m`).
    pub drape_to_terrain: bool,
    /// Vertical clearance above terrain in metres when `drape_to_terrain == true` (default `0.5 m`).
    pub terrain_offset_m: f64,
    /// Target maximum subdivided leg length in metres (`0.0` = automatic heuristic).
    pub max_segment_length_m: f64,
    pub material: MaterialHandle,
}

impl GeoPolyline {
    pub fn new(points: Vec<GeoPosition>, material: MaterialHandle) -> Self {
        Self {
            points,
            width: PolylineWidth::default(),
            great_circle: true,
            drape_to_terrain: false,
            terrain_offset_m: 0.5,
            max_segment_length_m: 0.0,
            material,
        }
    }

    #[inline]
    pub fn with_width(mut self, width: PolylineWidth) -> Self {
        self.width = width;
        self
    }

    #[inline]
    pub fn with_great_circle(mut self, enabled: bool) -> Self {
        self.great_circle = enabled;
        self
    }

    #[inline]
    pub fn with_terrain_draping(mut self, enabled: bool) -> Self {
        self.drape_to_terrain = enabled;
        self
    }

    #[inline]
    pub fn with_terrain_offset_m(mut self, offset_m: f64) -> Self {
        self.terrain_offset_m = offset_m;
        self
    }

    #[inline]
    pub fn with_max_segment_length_m(mut self, len_m: f64) -> Self {
        self.max_segment_length_m = len_m.max(0.0);
        self
    }
}

/// Visual shape for a [`GeoMarker`] pin/waypoint.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MarkerStyle {
    /// Classic 3D beacon pin in 2.5D/3D; renders as a flat ground-flush disc in 2D (zero parallax).
    Pin { height_m: f64, radius_m: f64 },
    /// Ground-flush circular disc in 2D and 2.5D/3D.
    Disc { radius_m: f64 },
    /// Octahedral diamond marker anchored at tip in 3D, ground-flush in 2D.
    Diamond { size_m: f64 },
    /// User-supplied mesh handle.
    CustomMesh(MeshHandle),
}

impl Default for MarkerStyle {
    fn default() -> Self {
        Self::Pin {
            height_m: 18.0,
            radius_m: 4.5,
        }
    }
}

/// Native geospatial marker / pin rendering ground-flush in 2D (zero perspective parallax)
/// and 3D-anchored in 2.5D/3D.
#[derive(Debug, Clone, PartialEq)]
pub struct GeoMarker {
    pub style: MarkerStyle,
    /// Target screen-space diameter in logical pixels (`0.0` = strictly physical metres).
    pub size_px: f32,
    pub min_world_m: f64,
    pub max_world_m: f64,
    pub material: MaterialHandle,
}

impl GeoMarker {
    pub fn pin(height_m: f64, radius_m: f64, material: MaterialHandle) -> Self {
        Self {
            style: MarkerStyle::Pin { height_m, radius_m },
            size_px: 18.0,
            min_world_m: 0.25,
            max_world_m: 120_000.0,
            material,
        }
    }

    pub fn disc(radius_m: f64, material: MaterialHandle) -> Self {
        Self {
            style: MarkerStyle::Disc { radius_m },
            size_px: 14.0,
            min_world_m: 0.25,
            max_world_m: 120_000.0,
            material,
        }
    }

    #[inline]
    pub fn with_size_px(mut self, size_px: f32) -> Self {
        self.size_px = size_px.max(0.0);
        self
    }

    #[inline]
    pub fn with_world_bounds_m(mut self, min_world_m: f64, max_world_m: f64) -> Self {
        self.min_world_m = min_world_m.max(0.01);
        self.max_world_m = max_world_m.max(self.min_world_m);
        self
    }
}

/// Transform gizmo manipulation mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum GizmoMode {
    #[default]
    Translate,
    Rotate,
    Scale,
}

/// Individual axis of a [`GeoOverlayPrimitive::TransformGizmo`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GizmoAxis {
    X,
    Y,
    Z,
}

impl GizmoAxis {
    #[inline]
    pub const fn part_id(self) -> PartId {
        match self {
            Self::X => PartId::GIZMO_X,
            Self::Y => PartId::GIZMO_Y,
            Self::Z => PartId::GIZMO_Z,
        }
    }

    #[inline]
    pub const fn from_part_id(id: PartId) -> Option<Self> {
        match id.0 {
            1 => Some(Self::X),
            2 => Some(Self::Y),
            3 => Some(Self::Z),
            _ => None,
        }
    }
}

/// Native screen-space-consistent selection & manipulation overlay primitives.
#[derive(Debug, Clone, PartialEq)]
pub enum GeoOverlayPrimitive {
    /// Annular selection ring resting flush around a selected object or location.
    SelectionRing {
        inner_radius_m: f64,
        outer_radius_m: f64,
        segments: u32,
        /// Optional minimum screen-space ring thickness in pixels (`0.0` = physical only).
        screen_thickness_px: f32,
        material: MaterialHandle,
    },
    /// 12-edge 3D wireframe bounding box highlight centered at entity origin.
    BoundingBoxHighlight {
        half_extents_m: [f64; 3],
        /// Apparent edge thickness in logical pixels (`0.0` = use `min_line_m` strictly).
        line_thickness_px: f32,
        min_line_m: f64,
        material: MaterialHandle,
    },
    /// Interactive 3-axis transform gizmo (`PartId::GIZMO_X`, `GIZMO_Y`, `GIZMO_Z`).
    TransformGizmo {
        mode: GizmoMode,
        /// Apparent axis length in logical pixels (`0.0` = use `min_size_m` strictly).
        size_px: f32,
        min_size_m: f64,
        active_axis: Option<GizmoAxis>,
        x_material: MaterialHandle,
        y_material: MaterialHandle,
        z_material: MaterialHandle,
    },
}

/// Subdivides a [`GeoPolyline`]'s waypoints along WGS84 great circles and/or live DEM terrain,
/// returning the expanded list of [`GeoPosition`] vertices.
pub(crate) fn subdivide_polyline_points(
    poly: &GeoPolyline,
    elevation_enabled: bool,
    dem_sampler: &dyn Fn(f64, f64) -> f64,
) -> Vec<GeoPosition> {
    if poly.points.len() < 2 {
        return poly.points.clone();
    }
    let default_seg_len = if poly.drape_to_terrain {
        500.0
    } else if poly.great_circle {
        75_000.0
    } else {
        f64::INFINITY
    };
    let max_seg_m = if poly.max_segment_length_m > 1.0 {
        poly.max_segment_length_m
    } else {
        default_seg_len
    };

    let mut out = Vec::with_capacity(poly.points.len() * 2);
    for w in poly.points.windows(2) {
        let a = w[0];
        let b = w[1];
        let ga = Geodetic::new(a.lat_deg, a.lon_deg, 0.0);
        let gb = Geodetic::new(b.lat_deg, b.lon_deg, 0.0);
        let dist_m = geodetic_distance_m(ga, gb);

        let steps = if !poly.great_circle && !poly.drape_to_terrain {
            1usize
        } else if dist_m > max_seg_m && max_seg_m.is_finite() {
            ((dist_m / max_seg_m).ceil() as usize).clamp(1, 64)
        } else {
            1usize
        };

        let to_sphere_unit = |lat_deg: f64, lon_deg: f64| -> DVec3 {
            let (slat, clat) = lat_deg.clamp(-89.95, 89.95).to_radians().sin_cos();
            let (slon, clon) = lon_deg.to_radians().sin_cos();
            DVec3::new(clat * clon, clat * slon, slat)
        };
        let ua = to_sphere_unit(a.lat_deg, a.lon_deg);
        let ub = to_sphere_unit(b.lat_deg, b.lon_deg);
        let dot = ua.dot(ub).clamp(-1.0, 1.0);
        let omega = dot.acos();
        let sin_omega = omega.sin();

        let start_i = if out.is_empty() { 0 } else { 1 };
        for i in start_i..=steps {
            let t = i as f64 / steps as f64;
            let (lat_deg, lon_deg) = if i == 0 {
                (a.lat_deg.clamp(-89.95, 89.95), wrap_longitude(a.lon_deg))
            } else if i == steps {
                (b.lat_deg.clamp(-89.95, 89.95), wrap_longitude(b.lon_deg))
            } else if poly.great_circle && sin_omega > 1e-6 {
                let s0 = ((1.0 - t) * omega).sin() / sin_omega;
                let s1 = (t * omega).sin() / sin_omega;
                let v = ua.scale(s0).add(ub.scale(s1)).normalize();
                let lat = v.z.clamp(-1.0, 1.0).asin().to_degrees().clamp(-89.95, 89.95);
                let lon = wrap_longitude(v.y.atan2(v.x).to_degrees());
                (lat, lon)
            } else {
                let dlon = wrap_longitude(b.lon_deg - a.lon_deg);
                (
                    (a.lat_deg + (b.lat_deg - a.lat_deg) * t).clamp(-89.95, 89.95),
                    wrap_longitude(a.lon_deg + dlon * t),
                )
            };

            let pt = if poly.drape_to_terrain {
                let base_h = if elevation_enabled {
                    dem_sampler(lat_deg, lon_deg)
                } else {
                    0.0
                };
                GeoPosition::sea_level(lat_deg, lon_deg, base_h + poly.terrain_offset_m)
            } else {
                let alt = a.altitude_m + (b.altitude_m - a.altitude_m) * t;
                let mode = if t < 0.5 {
                    a.altitude_mode
                } else {
                    b.altitude_mode
                };
                GeoPosition::new(lat_deg, lon_deg, alt, mode)
            };
            out.push(pt);
        }
    }
    out
}

/// Evaluates world-space morphed ECEF points for a [`GeoPolyline`] (used identically by
/// mesh compilation and screen-space-tolerance polyline raycasting).
pub(crate) fn evaluate_polyline_world_points(
    poly: &GeoPolyline,
    camera_eye_ecef: DVec3,
    elevation_enabled: bool,
    morph: SurfaceMorphParams,
    dem_sampler: &dyn Fn(f64, f64) -> f64,
) -> Vec<(DVec3, Geodetic, LocalFrame)> {
    let pts = subdivide_polyline_points(poly, elevation_enabled, dem_sampler);
    let map_2d = morph.map_2d_morph.clamp(0.0, 1.0);
    let is_canon_2d = crate::geodesy::is_canonical_2d_morph(map_2d)
        && morph.flat_blend >= crate::geodesy::CANONICAL_2D_MORPH_THRESHOLD;
    let world_circ = 2.0 * std::f64::consts::PI * wgs84::A;

    pts.into_iter()
        .map(|gp| {
            let terr = match gp.altitude_mode {
                AltitudeMode::Terrain if elevation_enabled => dem_sampler(gp.lat_deg, gp.lon_deg),
                _ => 0.0,
            };
            let h = gp.resolve_height_m(elevation_enabled, terr);
            let (mut p, frame) =
                project_morphed_point_and_frame(gp.lat_deg, gp.lon_deg, h, morph);
            if is_canon_2d {
                let delta_e = camera_eye_ecef.sub(p).dot(frame.east);
                let wrap_shift = (delta_e / world_circ).round();
                if wrap_shift.abs() > 0.5 {
                    p = p.add(frame.east.scale(wrap_shift * world_circ));
                }
                // Ground-flush slight z-bias in 2D (zero perspective parallax)
                p = p.add(frame.up.scale(0.08));
            }
            (p, Geodetic::new(gp.lat_deg, gp.lon_deg, h), frame)
        })
        .collect()
}

/// Computes the effective half-width (radius in metres) of a [`PolylineWidth`] at distance `dist_m`.
#[inline]
pub(crate) fn resolve_polyline_radius_m(
    width: PolylineWidth,
    dist_m: f64,
    viewport_h: f64,
    fov_y_deg: f64,
) -> f64 {
    let meters_per_px = (2.0 * dist_m.max(0.05) * (fov_y_deg.to_radians() * 0.5).tan())
        / viewport_h.max(1.0);
    match width {
        PolylineWidth::WorldMeters(w) => (w * 0.5).max(0.005),
        PolylineWidth::ScreenPixels {
            width_px,
            min_world_m,
            max_world_m,
        } => {
            let target = (width_px.max(0.5) as f64) * 0.5 * meters_per_px;
            target.clamp((min_world_m * 0.5).max(0.005), (max_world_m * 0.5).max(0.01))
        }
        PolylineWidth::RangeAdaptive {
            base_m,
            min_px,
            max_px,
        } => {
            let min_r = (min_px.max(0.5) as f64) * 0.5 * meters_per_px;
            let max_r = (max_px.max(min_px) as f64) * 0.5 * meters_per_px;
            (base_m * 0.5).clamp(min_r, max_r).max(0.005)
        }
    }
}
