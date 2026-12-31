use std::sync::Arc;

use crate::geodesy::GeoPosition;

use super::types::ObjectAnchor;

/// Canonical local-space vertex (`+X` East, `+Y` North, `+Z` Up, in metres).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EarthVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
}

impl EarthVertex {
    #[inline]
    pub const fn new(position: [f32; 3], normal: [f32; 3], uv: [f32; 2]) -> Self {
        Self {
            position,
            normal,
            uv,
        }
    }
}

/// Built-in and custom 3D geometries authored in local tangent East-North-Up metres.
#[derive(Debug, Clone, PartialEq)]
pub enum EarthGeometry {
    /// Axis-aligned box (`width_m` East, `depth_m` North, `height_m` Up).
    Box {
        width_m: f64,
        depth_m: f64,
        height_m: f64,
        anchor: ObjectAnchor,
    },
    /// UV sphere with configurable longitudinal `segments` and latitudinal `rings`.
    Sphere {
        radius_m: f64,
        segments: u32,
        rings: u32,
        anchor: ObjectAnchor,
    },
    /// Cylinder or truncated frustum along local `+Z` (Up).
    Cylinder {
        radius_top_m: f64,
        radius_bottom_m: f64,
        height_m: f64,
        segments: u32,
        anchor: ObjectAnchor,
    },
    /// Cone pointing toward local `+Z` (Up).
    Cone {
        radius_m: f64,
        height_m: f64,
        segments: u32,
        anchor: ObjectAnchor,
    },
    /// Vertical capsule (total height = `length_m + 2 * radius_m`).
    Capsule {
        radius_m: f64,
        length_m: f64,
        segments: u32,
        anchor: ObjectAnchor,
    },
    /// Triaxial ellipsoid with independent semi-axes `(radius_x_m, radius_y_m, radius_z_m)`.
    Ellipsoid {
        radius_x_m: f64,
        radius_y_m: f64,
        radius_z_m: f64,
        segments: u32,
        rings: u32,
        anchor: ObjectAnchor,
    },
    /// Horizontal local ENU plane centered at `(0, 0, 0)` with `+Z` normal.
    Plane {
        width_m: f64,
        depth_m: f64,
        subdivisions_x: u32,
        subdivisions_y: u32,
    },
    /// Surveyor / waypoint 3D pin whose tip touches `(0, 0, 0)` and rises to `height_m`.
    BeaconPin { height_m: f64, radius_m: f64 },
    /// 3D tubular polyline connecting geodetic waypoints (`points` evaluated live against terrain/sea-level).
    Polyline {
        points: Vec<GeoPosition>,
        radius_m: f64,
    },
    /// 2D local `(east_m, north_m)` footprint extruded vertically from `z = 0` to `z = height_m`.
    ExtrudedPolygon {
        footprint_enu_m: Vec<[f64; 2]>,
        height_m: f64,
    },
    /// Arbitrary indexed triangle mesh in local ENU metres.
    CustomMesh {
        vertices: Vec<EarthVertex>,
        indices: Vec<u32>,
    },
    /// Binary glTF 2.0 `.glb` model scaled by `unit_scale_m`.
    Glb {
        bytes: Arc<[u8]>,
        unit_scale_m: f64,
        anchor: ObjectAnchor,
    },
    /// Binary or ASCII `.stl` mesh scaled by `unit_scale_m`.
    Stl {
        bytes: Arc<[u8]>,
        unit_scale_m: f64,
        anchor: ObjectAnchor,
    },
    /// Wavefront `.obj` UTF-8 mesh scaled by `unit_scale_m`.
    Obj {
        source: Arc<str>,
        y_up: bool,
        unit_scale_m: f64,
        anchor: ObjectAnchor,
    },
}

impl EarthGeometry {
    #[inline]
    pub const fn box_m(width_m: f64, depth_m: f64, height_m: f64) -> Self {
        Self::Box {
            width_m,
            depth_m,
            height_m,
            anchor: ObjectAnchor::Center,
        }
    }

    #[inline]
    pub const fn cube(size_m: f64) -> Self {
        Self::box_m(size_m, size_m, size_m)
    }

    #[inline]
    pub const fn sphere(radius_m: f64) -> Self {
        Self::Sphere {
            radius_m,
            segments: 24,
            rings: 16,
            anchor: ObjectAnchor::Center,
        }
    }

    #[inline]
    pub const fn cylinder(radius_m: f64, height_m: f64) -> Self {
        Self::Cylinder {
            radius_top_m: radius_m,
            radius_bottom_m: radius_m,
            height_m,
            segments: 24,
            anchor: ObjectAnchor::Center,
        }
    }

    #[inline]
    pub const fn cone(radius_m: f64, height_m: f64) -> Self {
        Self::Cone {
            radius_m,
            height_m,
            segments: 24,
            anchor: ObjectAnchor::Base,
        }
    }

    #[inline]
    pub const fn capsule(radius_m: f64, length_m: f64) -> Self {
        Self::Capsule {
            radius_m,
            length_m,
            segments: 20,
            anchor: ObjectAnchor::Center,
        }
    }

    #[inline]
    pub const fn ellipsoid(radius_x_m: f64, radius_y_m: f64, radius_z_m: f64) -> Self {
        Self::Ellipsoid {
            radius_x_m,
            radius_y_m,
            radius_z_m,
            segments: 24,
            rings: 16,
            anchor: ObjectAnchor::Center,
        }
    }

    #[inline]
    pub const fn plane(width_m: f64, depth_m: f64) -> Self {
        Self::Plane {
            width_m,
            depth_m,
            subdivisions_x: 1,
            subdivisions_y: 1,
        }
    }

    #[inline]
    pub fn stl(bytes: impl Into<Arc<[u8]>>, unit_scale_m: f64) -> Self {
        Self::Stl {
            bytes: bytes.into(),
            unit_scale_m,
            anchor: ObjectAnchor::Base,
        }
    }

    #[inline]
    pub fn obj(source: impl Into<Arc<str>>, y_up: bool, unit_scale_m: f64) -> Self {
        Self::Obj {
            source: source.into(),
            y_up,
            unit_scale_m,
            anchor: ObjectAnchor::Base,
        }
    }

    #[inline]
    pub const fn beacon_pin(height_m: f64, radius_m: f64) -> Self {
        Self::BeaconPin { height_m, radius_m }
    }

    /// Sets the vertical [`ObjectAnchor`] (`Base` vs `Center`) on anchorable geometries.
    #[inline]
    pub fn with_anchor(self, anchor: ObjectAnchor) -> Self {
        match self {
            Self::Box {
                width_m,
                depth_m,
                height_m,
                ..
            } => Self::Box {
                width_m,
                depth_m,
                height_m,
                anchor,
            },
            Self::Sphere {
                radius_m,
                segments,
                rings,
                ..
            } => Self::Sphere {
                radius_m,
                segments,
                rings,
                anchor,
            },
            Self::Cylinder {
                radius_top_m,
                radius_bottom_m,
                height_m,
                segments,
                ..
            } => Self::Cylinder {
                radius_top_m,
                radius_bottom_m,
                height_m,
                segments,
                anchor,
            },
            Self::Cone {
                radius_m,
                height_m,
                segments,
                ..
            } => Self::Cone {
                radius_m,
                height_m,
                segments,
                anchor,
            },
            Self::Capsule {
                radius_m,
                length_m,
                segments,
                ..
            } => Self::Capsule {
                radius_m,
                length_m,
                segments,
                anchor,
            },
            Self::Glb {
                bytes,
                unit_scale_m,
                ..
            } => Self::Glb {
                bytes,
                unit_scale_m,
                anchor,
            },
            Self::Ellipsoid {
                radius_x_m,
                radius_y_m,
                radius_z_m,
                segments,
                rings,
                ..
            } => Self::Ellipsoid {
                radius_x_m,
                radius_y_m,
                radius_z_m,
                segments,
                rings,
                anchor,
            },
            Self::Stl {
                bytes,
                unit_scale_m,
                ..
            } => Self::Stl {
                bytes,
                unit_scale_m,
                anchor,
            },
            Self::Obj {
                source,
                y_up,
                unit_scale_m,
                ..
            } => Self::Obj {
                source,
                y_up,
                unit_scale_m,
                anchor,
            },
            other => other,
        }
    }

    #[inline]
    pub fn glb(bytes: impl Into<Arc<[u8]>>, unit_scale_m: f64) -> Self {
        Self::Glb {
            bytes: bytes.into(),
            unit_scale_m,
            anchor: ObjectAnchor::Base,
        }
    }

    #[inline]
    pub(super) fn default_accent_mix(&self) -> f32 {
        match self {
            EarthGeometry::BeaconPin { .. } => 0.88,
            _ => 0.0,
        }
    }
}
