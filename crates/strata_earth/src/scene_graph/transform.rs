use strata_render::camera64::DVec3;

use crate::geodesy::{offset_geodetic_enu_m, AltitudeMode, GeoPosition, Geodetic, LocalFrame};
use crate::world::{normalize_local_quat, quat_to_local_basis_enu, GeoOrientation};

use super::{MaterialHandle, MeshHandle, PartId};

/// Geospatial anchor mode for a [`GeoTransform`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GeoPositionAnchor {
    /// Exact altitude in metres above WGS84 sea level (`MSL`), independent of DEM toggle.
    AbsoluteMsl(Geodetic),
    /// Altitude in metres above local terrain (`DEM + altitude_agl_m` when elevation is enabled;
    /// `altitude_agl_m` above sea level when disabled).
    AboveTerrain {
        lat_deg: f64,
        lon_deg: f64,
        altitude_agl_m: f64,
    },
    /// Local East-North-Up offset in metres relative to the parent entity's transformed frame.
    RelativeToParent {
        east_m: f64,
        north_m: f64,
        up_m: f64,
    },
}

impl Default for GeoPositionAnchor {
    fn default() -> Self {
        Self::RelativeToParent {
            east_m: 0.0,
            north_m: 0.0,
            up_m: 0.0,
        }
    }
}

/// Orientation in the local ENU frame (`+X` East, `+Y` North, `+Z` Up).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GeoRotation {
    /// Intrinsic roll/pitch/yaw angles in degrees (`yaw_deg`: compass heading clockwise from North,
    /// `pitch_deg`: nose-up pitch around local East, `roll_deg`: bank clockwise around forward).
    RpyDeg {
        roll_deg: f64,
        pitch_deg: f64,
        yaw_deg: f64,
    },
    /// Singularity-free unit quaternion `[x, y, z, w]` in the local ENU frame.
    Quat([f32; 4]),
}

impl Default for GeoRotation {
    fn default() -> Self {
        Self::Quat([0.0, 0.0, 0.0, 1.0])
    }
}

impl GeoRotation {
    #[inline]
    pub const fn identity() -> Self {
        Self::Quat([0.0, 0.0, 0.0, 1.0])
    }

    #[inline]
    pub const fn from_rpy_deg(roll_deg: f64, pitch_deg: f64, yaw_deg: f64) -> Self {
        Self::RpyDeg {
            roll_deg,
            pitch_deg,
            yaw_deg,
        }
    }

    #[inline]
    pub const fn from_heading_pitch_roll_deg(
        heading_deg: f64,
        pitch_deg: f64,
        roll_deg: f64,
    ) -> Self {
        Self::RpyDeg {
            roll_deg,
            pitch_deg,
            yaw_deg: heading_deg,
        }
    }

    #[inline]
    pub fn from_quat(q: [f32; 4]) -> Self {
        Self::Quat(normalize_local_quat(q))
    }

    #[inline]
    pub fn local_basis_enu(self) -> ([f64; 3], [f64; 3], [f64; 3]) {
        match self {
            Self::RpyDeg {
                roll_deg,
                pitch_deg,
                yaw_deg,
            } => GeoOrientation::new(yaw_deg, pitch_deg, roll_deg).local_basis_enu(),
            Self::Quat(q) => quat_to_local_basis_enu(q),
        }
    }

    #[inline]
    pub fn to_quat(self) -> [f32; 4] {
        match self {
            Self::RpyDeg {
                roll_deg,
                pitch_deg,
                yaw_deg,
            } => GeoOrientation::new(yaw_deg, pitch_deg, roll_deg).to_quat(),
            Self::Quat(q) => normalize_local_quat(q),
        }
    }
}

impl From<GeoOrientation> for GeoRotation {
    #[inline]
    fn from(o: GeoOrientation) -> Self {
        Self::RpyDeg {
            roll_deg: o.roll_deg,
            pitch_deg: o.pitch_deg,
            yaw_deg: o.heading_deg,
        }
    }
}

/// Unified geospatial transform supporting absolute MSL, terrain-relative AGL, and hierarchical
/// parent-relative ENU offsets with quaternion/RPY orientation and non-uniform 3D scale.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GeoTransform {
    pub position: GeoPositionAnchor,
    pub rotation: GeoRotation,
    pub scale: [f64; 3],
}

impl Default for GeoTransform {
    fn default() -> Self {
        Self {
            position: GeoPositionAnchor::default(),
            rotation: GeoRotation::identity(),
            scale: [1.0, 1.0, 1.0],
        }
    }
}

impl GeoTransform {
    #[inline]
    pub const fn absolute_msl(lat_deg: f64, lon_deg: f64, alt_msl_m: f64) -> Self {
        Self {
            position: GeoPositionAnchor::AbsoluteMsl(Geodetic::new(lat_deg, lon_deg, alt_msl_m)),
            rotation: GeoRotation::identity(),
            scale: [1.0, 1.0, 1.0],
        }
    }

    #[inline]
    pub const fn above_terrain(lat_deg: f64, lon_deg: f64, altitude_agl_m: f64) -> Self {
        Self {
            position: GeoPositionAnchor::AboveTerrain {
                lat_deg,
                lon_deg,
                altitude_agl_m,
            },
            rotation: GeoRotation::identity(),
            scale: [1.0, 1.0, 1.0],
        }
    }

    #[inline]
    pub const fn relative_to_parent(east_m: f64, north_m: f64, up_m: f64) -> Self {
        Self {
            position: GeoPositionAnchor::RelativeToParent {
                east_m,
                north_m,
                up_m,
            },
            rotation: GeoRotation::identity(),
            scale: [1.0, 1.0, 1.0],
        }
    }

    #[inline]
    pub const fn from_geo_position(pos: GeoPosition) -> Self {
        match pos.altitude_mode {
            AltitudeMode::SeaLevel => Self::absolute_msl(pos.lat_deg, pos.lon_deg, pos.altitude_m),
            AltitudeMode::Terrain => Self::above_terrain(pos.lat_deg, pos.lon_deg, pos.altitude_m),
        }
    }

    #[inline]
    pub fn with_quat(mut self, q: [f32; 4]) -> Self {
        self.rotation = GeoRotation::from_quat(q);
        self
    }

    #[inline]
    pub const fn with_rpy_deg(mut self, roll_deg: f64, pitch_deg: f64, yaw_deg: f64) -> Self {
        self.rotation = GeoRotation::from_rpy_deg(roll_deg, pitch_deg, yaw_deg);
        self
    }

    #[inline]
    pub fn with_rotation(mut self, rotation: GeoRotation) -> Self {
        self.rotation = rotation;
        self
    }

    #[inline]
    pub const fn with_scale(mut self, sx: f64, sy: f64, sz: f64) -> Self {
        self.scale = [sx, sy, sz];
        self
    }

    #[inline]
    pub const fn with_uniform_scale(mut self, s: f64) -> Self {
        self.scale = [s, s, s];
        self
    }
}

/// Rigid articulated sub-part / kinematic link inside an [`super::EntityKind::Assembly`].
#[derive(Debug, Clone, PartialEq)]
pub struct EntityPart {
    pub id: PartId,
    pub name: String,
    /// Optional parent sub-part within the same assembly for articulated kinematic chains.
    pub parent_part: Option<PartId>,
    /// Local ENU translation `[east_m, north_m, up_m]` relative to entity or `parent_part`.
    pub local_offset_m: [f64; 3],
    pub local_rotation: GeoRotation,
    pub local_scale: [f64; 3],
    pub mesh: MeshHandle,
    pub material: MaterialHandle,
    pub visible: bool,
    pub pickable: bool,
    pub cast_shadows: bool,
    pub receive_shadows: bool,
}

impl EntityPart {
    pub fn new(
        id: PartId,
        name: impl Into<String>,
        mesh: MeshHandle,
        material: MaterialHandle,
    ) -> Self {
        Self {
            id,
            name: name.into(),
            parent_part: None,
            local_offset_m: [0.0, 0.0, 0.0],
            local_rotation: GeoRotation::identity(),
            local_scale: [1.0, 1.0, 1.0],
            mesh,
            material,
            visible: true,
            pickable: true,
            cast_shadows: true,
            receive_shadows: true,
        }
    }

    #[inline]
    pub fn with_parent_part(mut self, parent: PartId) -> Self {
        self.parent_part = Some(parent);
        self
    }

    #[inline]
    pub fn with_offset(mut self, east_m: f64, north_m: f64, up_m: f64) -> Self {
        self.local_offset_m = [east_m, north_m, up_m];
        self
    }

    #[inline]
    pub fn with_rotation(mut self, rotation: GeoRotation) -> Self {
        self.local_rotation = rotation;
        self
    }

    #[inline]
    pub fn with_scale(mut self, sx: f64, sy: f64, sz: f64) -> Self {
        self.local_scale = [sx, sy, sz];
        self
    }

    #[inline]
    pub fn with_visible(mut self, visible: bool) -> Self {
        self.visible = visible;
        self
    }

    #[inline]
    pub fn with_pickable(mut self, pickable: bool) -> Self {
        self.pickable = pickable;
        self
    }
}

/// Multiplies two column-major 3×3 matrices `a * b`.
#[inline]
pub(crate) fn mat3_mul(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mul_col = |c: [f64; 3]| -> [f64; 3] {
        [
            a[0][0] * c[0] + a[1][0] * c[1] + a[2][0] * c[2],
            a[0][1] * c[0] + a[1][1] * c[1] + a[2][1] * c[2],
            a[0][2] * c[0] + a[1][2] * c[1] + a[2][2] * c[2],
        ]
    };
    [mul_col(b[0]), mul_col(b[1]), mul_col(b[2])]
}

/// Builds a column-major 3×3 local rotation * scale matrix from [`GeoRotation`] and `[sx, sy, sz]`.
#[inline]
pub(crate) fn local_rot_scale_mat3(rot: GeoRotation, scale: [f64; 3]) -> [[f64; 3]; 3] {
    let (rx, fy, uz) = rot.local_basis_enu();
    [
        [rx[0] * scale[0], rx[1] * scale[0], rx[2] * scale[0]],
        [fy[0] * scale[1], fy[1] * scale[1], fy[2] * scale[1]],
        [uz[0] * scale[2], uz[1] * scale[2], uz[2] * scale[2]],
    ]
}

/// Transforms a local `[x, y, z]` vector by column-major 3×3 `cols`.
#[inline]
pub(crate) fn mat3_transform_vec(cols: [[f64; 3]; 3], v: [f64; 3]) -> DVec3 {
    DVec3::new(
        cols[0][0] * v[0] + cols[1][0] * v[1] + cols[2][0] * v[2],
        cols[0][1] * v[0] + cols[1][1] * v[1] + cols[2][1] * v[2],
        cols[0][2] * v[0] + cols[1][2] * v[1] + cols[2][2] * v[2],
    )
}

/// Computes geodetic position for a child world offset from parent geodetic anchor.
#[inline]
pub(crate) fn resolve_relative_geodetic(
    parent_geo: Geodetic,
    parent_cols: [[f64; 3]; 3],
    parent_frame: LocalFrame,
    local_offset: [f64; 3],
) -> Geodetic {
    let delta_world = mat3_transform_vec(parent_cols, local_offset);
    let de = delta_world.dot(parent_frame.east);
    let dn = delta_world.dot(parent_frame.north);
    let du = delta_world.dot(parent_frame.up);
    offset_geodetic_enu_m(parent_geo, de, dn, du)
}
