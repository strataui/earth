//! Native geodetic 3D scene graph (`EarthWorld` & `EarthObject`) for `strata_earth`.
//!
//! Stores every object natively in double-precision geodetic coordinates (`lat_deg`, `lon_deg`,
//! `altitude_m`, [`AltitudeMode`]) rather than Cartesian `[x, y, z]`. Canonical local-space meshes
//! (`+X` East, `+Y` North, `+Z` Up) are deduplicated and uploaded to GPU VRAM once per unique
//! [`EarthMeshId`], while per-object placement, orientation, scale, live terrain clamping, and
//! 3D/2.5D/2D surface morphing compile in `O(N)` into hardware-instanced [`RetainedGeoInstance`]s.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use strata_render::camera64::DVec3;
use strata_render::scene3d::{
    RetainedGeoInstance, RetainedMeshAsset, RetainedTileTexture, RteTileVertex,
};
use strata_render::terrain3d::MeshBuilder;
use strata_style::Color;

use crate::bvh::{AnalyticalShape, MeshBvh};
use crate::geodesy::{
    geodetic_to_ecef, project_morphed_point_and_frame, wgs84, wrap_longitude, AltitudeMode,
    GeoPosition, Geodetic, LocalFrame, SurfaceMorphParams,
};
use crate::scene_graph::{
    evaluate_polyline_world_points, local_rot_scale_mat3, mat3_mul, mat3_transform_vec,
    resolve_polyline_radius_m, resolve_relative_geodetic, EntityId, EntityKind, EntityPart,
    GeoMarker, GeoOverlayPrimitive, GeoPolyline, GeoPositionAnchor, GeoRotation, GeoTransform,
    GizmoAxis, GizmoMode, IncrementalUpdateStats, MarkerStyle, MaterialHandle, MaterialRegistry,
    MeshHandle, PartId, PbrMaterial, PolylineWidth, ResolvedEntityWorldTransform, SceneEntity,
    DEFAULT_ENTITY_LAYER_MASK,
};

/// Stable handle to an [`EarthObject`] spawned in an [`EarthWorld`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EarthObjectId(pub u64);

/// Stable handle to a reusable canonical local-space 3D mesh asset in an [`EarthWorld`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EarthMeshId(pub u64);

/// Vertical origin convention for built-in primitives and glTF/GLB assets.
#[derive(Debug, Clone, Copy, Default)]
pub enum ObjectAnchor {
    /// Local origin `(0, 0, 0)` is at the geometric center of the primitive.
    #[default]
    Center,
    /// Local origin `(0, 0, 0)` sits at the bottom base of the primitive (`z >= 0`),
    /// so `GeoPosition::terrain(lat, lon, 0.0)` rests flush on the surface.
    Base,
    /// Shifts geometry by `-(min_z + waterline_y_norm) * scale` so local `z = 0.0` aligns
    /// with the painted waterline while keels, propellers, and bulbous bows sit below `z = 0.0`.
    Waterline(f32),
}

impl ObjectAnchor {
    #[inline]
    fn canonical_bits(self) -> (u8, u32) {
        match self {
            Self::Center => (0, 0),
            Self::Base => (1, 0),
            Self::Waterline(w) => {
                let norm = if !w.is_finite() || w == 0.0 { 0.0 } else { w };
                (2, norm.to_bits())
            }
        }
    }
}

impl PartialEq for ObjectAnchor {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.canonical_bits() == other.canonical_bits()
    }
}

impl Eq for ObjectAnchor {}

impl std::hash::Hash for ObjectAnchor {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.canonical_bits().hash(state);
    }
}

/// Intrinsic local tangent-frame orientation in degrees (`+Y` North, `+X` East, `+Z` Up).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct GeoOrientation {
    /// Compass heading in degrees clockwise from true North (`0°` = North, `90°` = East).
    pub heading_deg: f64,
    /// Nose-up pitch in degrees (`+90°` = straight up).
    pub pitch_deg: f64,
    /// Bank/roll clockwise around forward axis in degrees.
    pub roll_deg: f64,
}

impl GeoOrientation {
    #[inline]
    pub const fn new(heading_deg: f64, pitch_deg: f64, roll_deg: f64) -> Self {
        Self {
            heading_deg,
            pitch_deg,
            roll_deg,
        }
    }

    #[inline]
    pub const fn heading(heading_deg: f64) -> Self {
        Self::new(heading_deg, 0.0, 0.0)
    }

    /// Computes the right-handed orthonormal local ENU rotation columns `(right_x, fwd_y, up_z)`.
    #[inline]
    pub fn local_basis_enu(&self) -> ([f64; 3], [f64; 3], [f64; 3]) {
        let (sh, ch) = self.heading_deg.to_radians().sin_cos();
        let (sp, cp) = self.pitch_deg.to_radians().sin_cos();
        let (sr, cr) = self.roll_deg.to_radians().sin_cos();

        // Heading clockwise from +Y (North) around +Z (Up):
        let right0 = [ch, -sh, 0.0];
        let fwd0 = [sh, ch, 0.0];
        let up0 = [0.0, 0.0, 1.0];

        // Pitch around right0:
        let fwd_p = [
            fwd0[0] * cp + up0[0] * sp,
            fwd0[1] * cp + up0[1] * sp,
            fwd0[2] * cp + up0[2] * sp,
        ];
        let up_p = [
            -fwd0[0] * sp + up0[0] * cp,
            -fwd0[1] * sp + up0[1] * cp,
            -fwd0[2] * sp + up0[2] * cp,
        ];

        // Roll around fwd_p:
        let right_pr = [
            right0[0] * cr - up_p[0] * sr,
            right0[1] * cr - up_p[1] * sr,
            right0[2] * cr - up_p[2] * sr,
        ];
        let up_pr = [
            right0[0] * sr + up_p[0] * cr,
            right0[1] * sr + up_p[1] * cr,
            right0[2] * sr + up_p[2] * cr,
        ];

        (right_pr, fwd_p, up_pr)
    }

    /// Converts this Euler local-ENU orientation into an equivalent unit quaternion `[x, y, z, w]`
    /// in the local tangent frame (`+X` East, `+Y` North, `+Z` Up).
    #[inline]
    pub fn to_quat(&self) -> [f32; 4] {
        let (sh, ch) = (-self.heading_deg.to_radians() * 0.5).sin_cos();
        let (sp, cp) = (self.pitch_deg.to_radians() * 0.5).sin_cos();
        let (sr, cr) = (self.roll_deg.to_radians() * 0.5).sin_cos();

        // q_heading = (0, 0, sh, ch)
        // q_pitch   = (sp, 0, 0, cp)
        // q_roll    = (0, sr, 0, cr)
        // q_hp = q_heading * q_pitch
        let hp_x = ch * sp;
        let hp_y = sh * sp;
        let hp_z = sh * cp;
        let hp_w = ch * cp;

        // q = q_hp * q_roll
        let x = hp_x * cr - hp_z * sr;
        let y = hp_y * cr + hp_w * sr;
        let z = hp_z * cr + hp_x * sr;
        let w = hp_w * cr - hp_y * sr;
        normalize_local_quat([x as f32, y as f32, z as f32, w as f32])
    }
}

/// Normalizes a local-ENU quaternion `[x, y, z, w]`, falling back to identity `[0, 0, 0, 1]`
/// for zero or non-finite inputs.
#[inline]
pub fn normalize_local_quat(q: [f32; 4]) -> [f32; 4] {
    let x = q[0] as f64;
    let y = q[1] as f64;
    let z = q[2] as f64;
    let w = q[3] as f64;
    let len_sq = x * x + y * y + z * z + w * w;
    if !len_sq.is_finite() || len_sq < 1e-18 {
        return [0.0, 0.0, 0.0, 1.0];
    }
    let inv = 1.0 / len_sq.sqrt();
    [
        (x * inv) as f32,
        (y * inv) as f32,
        (z * inv) as f32,
        (w * inv) as f32,
    ]
}

/// Converts a local-ENU quaternion `[x, y, z, w]` directly into right-handed orthonormal local
/// ENU rotation columns `(right_x, fwd_y, up_z)` without any Euler conversion or gimbal lock.
#[inline]
pub fn quat_to_local_basis_enu(q: [f32; 4]) -> ([f64; 3], [f64; 3], [f64; 3]) {
    let nq = normalize_local_quat(q);
    let x = nq[0] as f64;
    let y = nq[1] as f64;
    let z = nq[2] as f64;
    let w = nq[3] as f64;

    let xx = x * x;
    let yy = y * y;
    let zz = z * z;
    let xy = x * y;
    let xz = x * z;
    let yz = y * z;
    let wx = w * x;
    let wy = w * y;
    let wz = w * z;

    let right_x = [1.0 - 2.0 * (yy + zz), 2.0 * (xy + wz), 2.0 * (xz - wy)];
    let fwd_y = [2.0 * (xy - wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz + wx)];
    let up_z = [2.0 * (xz + wy), 2.0 * (yz - wx), 1.0 - 2.0 * (xx + yy)];
    (right_x, fwd_y, up_z)
}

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
    fn default_accent_mix(&self) -> f32 {
        match self {
            EarthGeometry::BeaconPin { .. } => 0.88,
            _ => 0.0,
        }
    }
}

/// Surface shading parameters for an [`EarthObject`].
#[derive(Debug, Clone, PartialEq)]
pub struct EarthMaterial {
    pub color: Color,
    pub roughness: f32,
    pub metalness: f32,
    pub emissive: Color,
    pub unlit: bool,
    /// Optional RGBA8 albedo texture multiplied with `color` (`None` = solid color).
    pub albedo_texture: Option<Arc<RetainedTileTexture>>,
}

impl Default for EarthMaterial {
    fn default() -> Self {
        Self::standard(Color::rgb(56, 189, 248))
    }
}

impl EarthMaterial {
    #[inline]
    pub const fn standard(color: Color) -> Self {
        Self {
            color,
            roughness: 0.38,
            metalness: 0.15,
            emissive: Color::rgba(0, 0, 0, 0),
            unlit: false,
            albedo_texture: None,
        }
    }

    #[inline]
    pub const fn metallic(color: Color, roughness: f32) -> Self {
        Self {
            color,
            roughness,
            metalness: 0.78,
            emissive: Color::rgba(0, 0, 0, 0),
            unlit: false,
            albedo_texture: None,
        }
    }

    #[inline]
    pub const fn emissive(color: Color, emissive: Color) -> Self {
        Self {
            color,
            roughness: 0.35,
            metalness: 0.12,
            emissive,
            unlit: false,
            albedo_texture: None,
        }
    }

    #[inline]
    pub const fn unlit(color: Color) -> Self {
        Self {
            color,
            roughness: 1.0,
            metalness: 0.0,
            emissive: Color::rgba(0, 0, 0, 0),
            unlit: true,
            albedo_texture: None,
        }
    }

    /// Attaches a pre-built [`RetainedTileTexture`] as the material's albedo texture.
    #[inline]
    pub fn with_albedo_texture(mut self, texture: Arc<RetainedTileTexture>) -> Self {
        self.albedo_texture = Some(texture);
        self
    }

    /// Creates and attaches an RGBA8 albedo texture with a globally unique GPU texture ID.
    pub fn with_albedo_rgba8(mut self, width: u32, height: u32, rgba8: Vec<u8>) -> Self {
        if width > 0 && height > 0 && rgba8.len() >= (width as usize) * (height as usize) * 4 {
            self.albedo_texture = Some(Arc::new(RetainedTileTexture {
                id: crate::gltf::alloc_earth_material_texture_id(),
                revision: 1,
                width,
                height,
                rgba8: Arc::new(rgba8),
            }));
        }
        self
    }

    /// Decodes an encoded PNG, JPEG, or WebP image buffer and attaches it as the albedo texture.
    pub fn with_albedo_image_bytes(mut self, encoded_bytes: &[u8]) -> Result<Self, String> {
        let img = image::load_from_memory(encoded_bytes)
            .map_err(|e| format!("failed to decode albedo texture image: {e}"))?;
        let rgba = img.to_rgba8();
        let (w, h) = rgba.dimensions();
        if w == 0 || h == 0 {
            return Err("decoded albedo texture has zero dimensions".to_string());
        }
        self.albedo_texture = Some(Arc::new(RetainedTileTexture {
            id: crate::gltf::alloc_earth_material_texture_id(),
            revision: 1,
            width: w,
            height: h,
            rgba8: Arc::new(rgba.into_raw()),
        }));
        Ok(self)
    }
}

#[derive(Debug, Clone, PartialEq)]
enum ObjectMeshBinding {
    Inline(EarthGeometry),
    Shared(EarthMeshId),
}

/// Geodetic 3D object placed inside an [`EarthWorld`].
#[derive(Debug, Clone, PartialEq)]
pub struct EarthObject {
    pub position: GeoPosition,
    pub orientation: GeoOrientation,
    /// Optional singularity-free local-ENU unit quaternion `[x, y, z, w]`.
    /// When `Some`, supersedes Euler [`Self::orientation`] directly in local ENU frame
    /// without gimbal lock at `±90°` pitch.
    pub orientation_quat: Option<[f32; 4]>,
    pub scale: [f64; 3],
    pub material: EarthMaterial,
    pub visible: bool,
    pub pickable: bool,
    /// When `true` (default), casts directional shadows into the shadow map pass.
    pub cast_shadows: bool,
    /// Minimum apparent screen diameter in pixels (`0.0` = strictly physical scale only).
    /// When `> 0.0`, keeps small physical objects legible from orbital distances while rendering
    /// at exact `1:1` physical metre scale when zoomed in close.
    pub min_pixel_size: f32,
    pub label: Option<String>,
    mesh_binding: ObjectMeshBinding,
}

impl EarthObject {
    /// Creates a new 3D object at `position` with `geometry`.
    pub fn new(position: GeoPosition, geometry: EarthGeometry) -> Self {
        Self {
            position,
            orientation: GeoOrientation::default(),
            orientation_quat: None,
            scale: [1.0, 1.0, 1.0],
            material: EarthMaterial::default(),
            visible: true,
            pickable: true,
            cast_shadows: true,
            min_pixel_size: 0.0,
            label: None,
            mesh_binding: ObjectMeshBinding::Inline(geometry),
        }
    }

    /// Creates an instanced 3D object referencing a pre-registered [`EarthMeshId`].
    pub fn instanced(position: GeoPosition, mesh_id: EarthMeshId) -> Self {
        Self {
            position,
            orientation: GeoOrientation::default(),
            orientation_quat: None,
            scale: [1.0, 1.0, 1.0],
            material: EarthMaterial::default(),
            visible: true,
            pickable: true,
            cast_shadows: true,
            min_pixel_size: 0.0,
            label: None,
            mesh_binding: ObjectMeshBinding::Shared(mesh_id),
        }
    }

    #[inline]
    pub fn with_orientation(mut self, orientation: GeoOrientation) -> Self {
        self.orientation = orientation;
        self.orientation_quat = None;
        self
    }

    /// Sets a singularity-free local-ENU orientation quaternion `[x, y, z, w]`
    /// (`+X` East, `+Y` North, `+Z` Up). Non-unit quaternions are normalized automatically.
    #[inline]
    pub fn with_orientation_quat(mut self, quat: [f32; 4]) -> Self {
        self.orientation_quat = Some(normalize_local_quat(quat));
        self
    }

    #[inline]
    pub fn with_heading_deg(mut self, heading_deg: f64) -> Self {
        self.orientation.heading_deg = heading_deg;
        self.orientation_quat = None;
        self
    }

    #[inline]
    pub fn with_scale(mut self, sx: f64, sy: f64, sz: f64) -> Self {
        self.scale = [sx, sy, sz];
        self
    }

    #[inline]
    pub fn with_uniform_scale(mut self, s: f64) -> Self {
        self.scale = [s, s, s];
        self
    }

    #[inline]
    pub fn with_material(mut self, material: EarthMaterial) -> Self {
        self.material = material;
        self
    }

    #[inline]
    pub fn with_color(mut self, color: Color) -> Self {
        self.material.color = color;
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

    #[inline]
    pub fn with_cast_shadows(mut self, cast_shadows: bool) -> Self {
        self.cast_shadows = cast_shadows;
        self
    }

    #[inline]
    pub fn with_min_pixel_size(mut self, min_px: f32) -> Self {
        self.min_pixel_size = min_px.max(0.0);
        self
    }

    #[inline]
    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }

    /// Returns the inline [`EarthGeometry`] if this object was not created from a shared mesh ID.
    pub fn geometry(&self) -> Option<&EarthGeometry> {
        match &self.mesh_binding {
            ObjectMeshBinding::Inline(g) => Some(g),
            ObjectMeshBinding::Shared(_) => None,
        }
    }
}

/// Resolved world-space transform and local bounds for an [`EarthObject`] at a given camera/morph state.
#[derive(Debug, Clone)]
pub struct ResolvedObjectTransform {
    pub object_id: EarthObjectId,
    pub mesh_id: EarthMeshId,
    pub position: GeoPosition,
    /// Resolved world altitude above the WGS84 sea-level surface (`DEM + alt` when `Terrain` &
    /// `elevation_enabled`, else `alt`).
    pub resolved_altitude_m: f64,
    /// Sampled terrain elevation (`0.0` when `elevation_enabled == false`).
    pub terrain_elevation_m: f64,
    pub anchor_ecef: [f64; 3],
    /// Column-major 3x3 world transform `[col_x, col_y, col_z]` mapping local model metres to world metres.
    pub model_cols: [[f64; 3]; 3],
    pub local_aabb_min: [f32; 3],
    pub local_aabb_max: [f32; 3],
    pub world_bounding_radius_m: f64,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum PrimitiveCacheKey {
    Box {
        w: u64,
        d: u64,
        h: u64,
        anchor: ObjectAnchor,
    },
    Sphere {
        r: u64,
        seg: u32,
        rings: u32,
        anchor: ObjectAnchor,
    },
    Cylinder {
        rt: u64,
        rb: u64,
        h: u64,
        seg: u32,
        anchor: ObjectAnchor,
    },
    Cone {
        r: u64,
        h: u64,
        seg: u32,
        anchor: ObjectAnchor,
    },
    Capsule {
        r: u64,
        l: u64,
        seg: u32,
        anchor: ObjectAnchor,
    },
    Ellipsoid {
        rx: u64,
        ry: u64,
        rz: u64,
        seg: u32,
        rings: u32,
        anchor: ObjectAnchor,
    },
    Plane {
        w: u64,
        d: u64,
        sx: u32,
        sy: u32,
    },
    BeaconPin {
        h: u64,
        r: u64,
    },
    FlatDisc {
        r: u64,
        seg: u32,
    },
    Diamond {
        s: u64,
    },
    SelectionRing {
        ri: u64,
        ro: u64,
        seg: u32,
    },
    GizmoTranslateAxis(u8),
    GizmoRotateAxis(u8),
    GizmoScaleAxis(u8),
}

impl PrimitiveCacheKey {
    fn from_geometry(geom: &EarthGeometry) -> Option<Self> {
        match *geom {
            EarthGeometry::Box {
                width_m,
                depth_m,
                height_m,
                anchor,
            } => Some(Self::Box {
                w: width_m.to_bits(),
                d: depth_m.to_bits(),
                h: height_m.to_bits(),
                anchor,
            }),
            EarthGeometry::Sphere {
                radius_m,
                segments,
                rings,
                anchor,
            } => Some(Self::Sphere {
                r: radius_m.to_bits(),
                seg: segments,
                rings,
                anchor,
            }),
            EarthGeometry::Cylinder {
                radius_top_m,
                radius_bottom_m,
                height_m,
                segments,
                anchor,
            } => Some(Self::Cylinder {
                rt: radius_top_m.to_bits(),
                rb: radius_bottom_m.to_bits(),
                h: height_m.to_bits(),
                seg: segments,
                anchor,
            }),
            EarthGeometry::Cone {
                radius_m,
                height_m,
                segments,
                anchor,
            } => Some(Self::Cone {
                r: radius_m.to_bits(),
                h: height_m.to_bits(),
                seg: segments,
                anchor,
            }),
            EarthGeometry::Capsule {
                radius_m,
                length_m,
                segments,
                anchor,
            } => Some(Self::Capsule {
                r: radius_m.to_bits(),
                l: length_m.to_bits(),
                seg: segments,
                anchor,
            }),
            EarthGeometry::Ellipsoid {
                radius_x_m,
                radius_y_m,
                radius_z_m,
                segments,
                rings,
                anchor,
            } => Some(Self::Ellipsoid {
                rx: radius_x_m.to_bits(),
                ry: radius_y_m.to_bits(),
                rz: radius_z_m.to_bits(),
                seg: segments,
                rings,
                anchor,
            }),
            EarthGeometry::Plane {
                width_m,
                depth_m,
                subdivisions_x,
                subdivisions_y,
            } => Some(Self::Plane {
                w: width_m.to_bits(),
                d: depth_m.to_bits(),
                sx: subdivisions_x,
                sy: subdivisions_y,
            }),
            EarthGeometry::BeaconPin { height_m, radius_m } => Some(Self::BeaconPin {
                h: height_m.to_bits(),
                r: radius_m.to_bits(),
            }),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct CompiledMeshEntry {
    pub asset: Arc<RetainedMeshAsset>,
    pub local_aabb_min: [f32; 3],
    pub local_aabb_max: [f32; 3],
    pub local_radius_m: f64,
    pub accent_mix: f32,
    pub bvh: MeshBvh,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum InstanceSlotKey {
    Legacy(EarthObjectId),
    Entity(EntityId, Option<PartId>),
}

/// Resolved pickable item yielded by [`EarthWorld::collect_pickable_items`] for exact raycasting.
#[derive(Debug, Clone)]
pub(crate) enum PickableItemKind {
    Mesh {
        mesh_id: EarthMeshId,
        anchor_ecef: [f64; 3],
        model_cols: [[f64; 3]; 3],
        local_aabb_min: [f32; 3],
        local_aabb_max: [f32; 3],
        world_bounding_radius_m: f64,
        geodetic: Geodetic,
        is_marker: bool,
        is_overlay: bool,
    },
    Polyline {
        world_points: Vec<(DVec3, Geodetic, LocalFrame)>,
        radius_m: f64,
    },
}

#[derive(Debug, Clone)]
pub(crate) struct PickableSceneItem {
    pub entity_id: EntityId,
    pub part_id: Option<PartId>,
    pub layer_mask: u32,
    pub pickable: bool,
    pub kind: PickableItemKind,
}

#[derive(Debug, Clone)]
struct StoredObject {
    object: EarthObject,
    mesh_id: EarthMeshId,
    dynamic_polyline: Option<(Vec<GeoPosition>, f64, u64)>,
}

static NEXT_GLOBAL_MESH_ID: AtomicU64 = AtomicU64::new(1);

#[inline]
fn alloc_global_mesh_id() -> EarthMeshId {
    EarthMeshId(NEXT_GLOBAL_MESH_ID.fetch_add(1, Ordering::Relaxed))
}

/// Self-contained planetary 3D object & hierarchical geospatial scene graph for `strata_earth`.
#[derive(Debug, Clone)]
pub struct EarthWorld {
    next_object_id: u64,
    revision: u64,
    meshes: BTreeMap<EarthMeshId, CompiledMeshEntry>,
    pinned_meshes: HashSet<EarthMeshId>,
    primitive_cache: HashMap<PrimitiveCacheKey, EarthMeshId>,
    objects: BTreeMap<EarthObjectId, StoredObject>,
    /// Modern hierarchical scene entities (`EntityId`).
    entities: BTreeMap<EntityId, SceneEntity>,
    /// Deduplicated PBR material registry (`MaterialHandle`).
    materials: MaterialRegistry,
    /// Dynamic mesh IDs owned by polyline / bounding-box entities `(mesh_id, state_sig)`.
    entity_dynamic_meshes: HashMap<EntityId, (EarthMeshId, u64)>,
    cached_asset_list: Option<(u64, Arc<Vec<Arc<RetainedMeshAsset>>>)>,
    meshes_revision: u64,
    // Incremental dirty-tracked GPU instance cache:
    cached_instances: Vec<RetainedGeoInstance>,
    cached_slot_keys: Vec<InstanceSlotKey>,
    instance_slot_map: HashMap<InstanceSlotKey, usize>,
    cached_sorted_instances: Option<Arc<Vec<RetainedGeoInstance>>>,
    dirty_legacy: HashSet<EarthObjectId>,
    dirty_entities: HashSet<EntityId>,
    removed_slots: Vec<InstanceSlotKey>,
    full_rebuild_needed: bool,
    last_compile_morph_sig: u64,
    last_compile_elev_on: bool,
    last_compile_meshes_rev: u64,
    last_compile_eye: DVec3,
    last_compile_vp_h: f64,
    last_compile_fov_y: f64,
    incremental_stats: IncrementalUpdateStats,
}

impl Default for EarthWorld {
    fn default() -> Self {
        Self::new()
    }
}

fn extract_glb_material(parsed: &crate::gltf::WeatherMesh) -> EarthMaterial {
    EarthMaterial {
        color: Color::rgba(
            (parsed.base_color_factor[0].clamp(0.0, 1.0) * 255.0).round() as u8,
            (parsed.base_color_factor[1].clamp(0.0, 1.0) * 255.0).round() as u8,
            (parsed.base_color_factor[2].clamp(0.0, 1.0) * 255.0).round() as u8,
            (parsed.base_color_factor[3].clamp(0.0, 1.0) * 255.0).round() as u8,
        ),
        roughness: parsed.roughness_factor,
        metalness: parsed.metallic_factor,
        emissive: Color::rgba(
            (parsed.emissive_factor[0].clamp(0.0, 1.0) * 255.0).round() as u8,
            (parsed.emissive_factor[1].clamp(0.0, 1.0) * 255.0).round() as u8,
            (parsed.emissive_factor[2].clamp(0.0, 1.0) * 255.0).round() as u8,
            if parsed.emissive_factor.iter().any(|&c| c > 1e-4) {
                255
            } else {
                0
            },
        ),
        unlit: false,
        albedo_texture: parsed.albedo_texture.clone(),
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

    fn register_inline_mesh(&mut self, geometry: EarthGeometry) -> EarthMeshId {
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

    fn insert_compiled_mesh(&mut self, geometry: &EarthGeometry) -> EarthMeshId {
        let id = alloc_global_mesh_id();
        let entry = build_mesh_entry(id.0, 1, geometry);
        self.meshes.insert(id, entry);
        self.meshes_revision = self.meshes_revision.wrapping_add(1);
        self.cached_asset_list = None;
        id
    }

    fn evict_mesh_if_unreferenced(&mut self, mesh_id: EarthMeshId) {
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

    fn ensure_cached_primitive(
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

    /// Resolves the live world transform and inherited visibility/pickability/layer flags of
    /// hierarchical entity `id` under the active surface morph & DEM sampler.
    pub fn resolve_entity_world_transform(
        &self,
        id: EntityId,
        camera_eye_ecef: DVec3,
        elevation_enabled: bool,
        morph: SurfaceMorphParams,
        dem_sampler: &dyn Fn(f64, f64) -> f64,
    ) -> Option<ResolvedEntityWorldTransform> {
        // Walk ancestry chain root-first (bounded to prevent any hypothetical loop).
        let mut chain = Vec::with_capacity(8);
        let mut cur = Some(id);
        let max_depth = self.entities.len().max(1);
        while let Some(eid) = cur {
            if chain.len() > max_depth {
                return None;
            }
            let ent = self.entities.get(&eid)?;
            chain.push(ent);
            cur = ent.parent;
        }
        chain.reverse();

        let map_2d = morph.map_2d_morph.clamp(0.0, 1.0);
        let is_canon_2d = crate::geodesy::is_canonical_2d_morph(map_2d)
            && morph.flat_blend >= crate::geodesy::CANONICAL_2D_MORPH_THRESHOLD;
        let world_circ = 2.0 * std::f64::consts::PI * crate::geodesy::wgs84::A;

        let mut parent_res: Option<(ResolvedEntityWorldTransform, LocalFrame)> = None;

        for ent in chain {
            let eff_vis = ent.visible
                && parent_res
                    .as_ref()
                    .map(|(p, _)| p.effective_visible)
                    .unwrap_or(true);
            let eff_pick = ent.pickable
                && parent_res
                    .as_ref()
                    .map(|(p, _)| p.effective_pickable)
                    .unwrap_or(true);
            let eff_layer = if ent.layer_mask == 0 {
                parent_res
                    .as_ref()
                    .map(|(p, _)| p.effective_layer_mask)
                    .unwrap_or(DEFAULT_ENTITY_LAYER_MASK)
            } else {
                ent.layer_mask
            };

            let is_marker_or_overlay = matches!(
                ent.kind,
                EntityKind::Marker(_) | EntityKind::Overlay(_) | EntityKind::Polyline(_)
            );
            let local_rs = local_rot_scale_mat3(ent.transform.rotation, ent.transform.scale);

            let (resolved, frame) = match ent.transform.position {
                GeoPositionAnchor::AbsoluteMsl(geo) => {
                    let terr = if elevation_enabled {
                        dem_sampler(geo.lat_deg, geo.lon_deg)
                    } else {
                        0.0
                    };
                    let (mut anchor, frame) = project_morphed_point_and_frame(
                        geo.lat_deg,
                        geo.lon_deg,
                        geo.height_m,
                        morph,
                    );
                    if is_canon_2d {
                        let delta_e = camera_eye_ecef.sub(anchor).dot(frame.east);
                        let wrap_shift = (delta_e / world_circ).round();
                        if wrap_shift.abs() > 0.5 {
                            anchor = anchor.add(frame.east.scale(wrap_shift * world_circ));
                        }
                        if is_marker_or_overlay {
                            anchor = anchor.add(frame.up.scale(0.05));
                        }
                    } else if map_2d > 1e-5 && !is_marker_or_overlay {
                        let lift_m = (2.0 + geo.height_m.max(0.0) * 0.02) * map_2d;
                        anchor = anchor.add(frame.up.scale(lift_m));
                    }
                    let frame_cols = [
                        [frame.east.x, frame.east.y, frame.east.z],
                        [frame.north.x, frame.north.y, frame.north.z],
                        [frame.up.x, frame.up.y, frame.up.z],
                    ];
                    let model_cols = mat3_mul(frame_cols, local_rs);
                    (
                        ResolvedEntityWorldTransform {
                            entity_id: ent.id,
                            part_id: None,
                            geodetic: geo,
                            terrain_elevation_m: terr,
                            anchor_ecef: [anchor.x, anchor.y, anchor.z],
                            model_cols,
                            effective_visible: eff_vis,
                            effective_pickable: eff_pick,
                            effective_layer_mask: eff_layer,
                        },
                        frame,
                    )
                }
                GeoPositionAnchor::AboveTerrain {
                    lat_deg,
                    lon_deg,
                    altitude_agl_m,
                } => {
                    let terr = if elevation_enabled {
                        dem_sampler(lat_deg, lon_deg)
                    } else {
                        0.0
                    };
                    let alt_m = terr + altitude_agl_m;
                    let (mut anchor, frame) =
                        project_morphed_point_and_frame(lat_deg, lon_deg, alt_m, morph);
                    if is_canon_2d {
                        let delta_e = camera_eye_ecef.sub(anchor).dot(frame.east);
                        let wrap_shift = (delta_e / world_circ).round();
                        if wrap_shift.abs() > 0.5 {
                            anchor = anchor.add(frame.east.scale(wrap_shift * world_circ));
                        }
                        if is_marker_or_overlay {
                            anchor = anchor.add(frame.up.scale(0.05));
                        }
                    } else if map_2d > 1e-5 && !is_marker_or_overlay {
                        let lift_m = (2.0 + alt_m.max(0.0) * 0.02) * map_2d;
                        anchor = anchor.add(frame.up.scale(lift_m));
                    }
                    let frame_cols = [
                        [frame.east.x, frame.east.y, frame.east.z],
                        [frame.north.x, frame.north.y, frame.north.z],
                        [frame.up.x, frame.up.y, frame.up.z],
                    ];
                    let model_cols = mat3_mul(frame_cols, local_rs);
                    (
                        ResolvedEntityWorldTransform {
                            entity_id: ent.id,
                            part_id: None,
                            geodetic: Geodetic::new(lat_deg, lon_deg, alt_m),
                            terrain_elevation_m: terr,
                            anchor_ecef: [anchor.x, anchor.y, anchor.z],
                            model_cols,
                            effective_visible: eff_vis,
                            effective_pickable: eff_pick,
                            effective_layer_mask: eff_layer,
                        },
                        frame,
                    )
                }
                GeoPositionAnchor::RelativeToParent {
                    east_m,
                    north_m,
                    up_m,
                } => {
                    if let Some((ref p_res, p_frame)) = parent_res {
                        let p_anchor = DVec3::new(
                            p_res.anchor_ecef[0],
                            p_res.anchor_ecef[1],
                            p_res.anchor_ecef[2],
                        );
                        let offset_world =
                            mat3_transform_vec(p_res.model_cols, [east_m, north_m, up_m]);
                        let anchor = p_anchor.add(offset_world);
                        let model_cols = mat3_mul(p_res.model_cols, local_rs);
                        let geo = resolve_relative_geodetic(
                            p_res.geodetic,
                            p_res.model_cols,
                            p_frame,
                            [east_m, north_m, up_m],
                        );
                        let terr = if elevation_enabled {
                            dem_sampler(geo.lat_deg, geo.lon_deg)
                        } else {
                            0.0
                        };
                        (
                            ResolvedEntityWorldTransform {
                                entity_id: ent.id,
                                part_id: None,
                                geodetic: geo,
                                terrain_elevation_m: terr,
                                anchor_ecef: [anchor.x, anchor.y, anchor.z],
                                model_cols,
                                effective_visible: eff_vis,
                                effective_pickable: eff_pick,
                                effective_layer_mask: eff_layer,
                            },
                            p_frame,
                        )
                    } else {
                        let geo = crate::geodesy::offset_geodetic_enu_m(
                            Geodetic::new(0.0, 0.0, 0.0),
                            east_m,
                            north_m,
                            up_m,
                        );
                        let (anchor, frame) = project_morphed_point_and_frame(
                            geo.lat_deg,
                            geo.lon_deg,
                            geo.height_m,
                            morph,
                        );
                        let frame_cols = [
                            [frame.east.x, frame.east.y, frame.east.z],
                            [frame.north.x, frame.north.y, frame.north.z],
                            [frame.up.x, frame.up.y, frame.up.z],
                        ];
                        let model_cols = mat3_mul(frame_cols, local_rs);
                        (
                            ResolvedEntityWorldTransform {
                                entity_id: ent.id,
                                part_id: None,
                                geodetic: geo,
                                terrain_elevation_m: 0.0,
                                anchor_ecef: [anchor.x, anchor.y, anchor.z],
                                model_cols,
                                effective_visible: eff_vis,
                                effective_pickable: eff_pick,
                                effective_layer_mask: eff_layer,
                            },
                            frame,
                        )
                    }
                }
            };
            parent_res = Some((resolved, frame));
        }

        parent_res.map(|(r, _)| r)
    }

    /// Resolves the live geodetic coordinate of an entity (or legacy [`EarthObjectId`]), used by
    /// [`crate::controller::EarthCameraController::focus_target`].
    pub fn entity_world_geodetic(
        &self,
        id: EntityId,
        elevation_enabled: bool,
        morph: SurfaceMorphParams,
        dem_sampler: &dyn Fn(f64, f64) -> f64,
    ) -> Option<Geodetic> {
        if self.entities.contains_key(&id) {
            return self
                .resolve_entity_world_transform(id, DVec3::ZERO, elevation_enabled, morph, dem_sampler)
                .map(|r| r.geodetic);
        }
        let oid = EarthObjectId(id.0);
        if let Some(stored) = self.objects.get(&oid) {
            let p = stored.object.position;
            let terr = match p.altitude_mode {
                AltitudeMode::Terrain if elevation_enabled => dem_sampler(p.lat_deg, p.lon_deg),
                _ => 0.0,
            };
            let h = p.resolve_height_m(elevation_enabled, terr);
            return Some(Geodetic::new(p.lat_deg, p.lon_deg, h));
        }
        None
    }

    /// Resolves the world-space transform of a specific articulated sub-part `part_id` within
    /// an [`EntityKind::Assembly`] entity, composing nested `parent_part` kinematic chains.
    pub fn resolve_entity_part_transform(
        &self,
        entity_id: EntityId,
        part_id: PartId,
        camera_eye_ecef: DVec3,
        elevation_enabled: bool,
        morph: SurfaceMorphParams,
        dem_sampler: &dyn Fn(f64, f64) -> f64,
    ) -> Option<ResolvedEntityWorldTransform> {
        let ent = self.entities.get(&entity_id)?;
        let EntityKind::Assembly { ref parts } = ent.kind else {
            return None;
        };
        let root_tf = self.resolve_entity_world_transform(
            entity_id,
            camera_eye_ecef,
            elevation_enabled,
            morph,
            dem_sampler,
        )?;
        resolve_assembly_part_world(&root_tf, parts, part_id)
    }

    /// Returns `true` if any visible object or entity uses distance-dependent screen sizing.
    pub fn has_pixel_sized_objects(&self) -> bool {
        let legacy_px = self
            .objects
            .values()
            .any(|s| s.object.visible && s.object.min_pixel_size > 0.0);
        if legacy_px {
            return true;
        }
        self.entities
            .values()
            .any(|e| e.visible && entity_is_screen_sized(e))
    }

    /// Evaluates the exact world transform for a single [`EarthObjectId`] under the given
    /// camera, heightmap toggle, surface morph, and live DEM sampler.
    pub fn resolve_object_transform(
        &self,
        id: EarthObjectId,
        camera_eye_ecef: DVec3,
        viewport_h: f64,
        fov_y_deg: f64,
        elevation_enabled: bool,
        morph: SurfaceMorphParams,
        dem_sampler: &dyn Fn(f64, f64) -> f64,
    ) -> Option<ResolvedObjectTransform> {
        let stored = self.objects.get(&id)?;
        let mesh = self.meshes.get(&stored.mesh_id)?;
        Some(compute_object_transform(
            id,
            stored,
            mesh,
            camera_eye_ecef,
            viewport_h,
            fov_y_deg,
            elevation_enabled,
            morph,
            dem_sampler,
        ))
    }

    /// Iterates all visible, pickable objects with their live world transforms and local meshes.
    pub(crate) fn iter_pickable_resolved<'a>(
        &'a self,
        camera_eye_ecef: DVec3,
        viewport_h: f64,
        fov_y_deg: f64,
        elevation_enabled: bool,
        morph: SurfaceMorphParams,
        dem_sampler: &'a dyn Fn(f64, f64) -> f64,
    ) -> impl Iterator<Item = (ResolvedObjectTransform, &'a CompiledMeshEntry)> + 'a {
        self.objects.iter().filter_map(move |(&id, stored)| {
            if !stored.object.visible || !stored.object.pickable {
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
            Some((tf, mesh))
        })
    }

    /// Looks up a compiled mesh entry (including its local [`MeshBvh`]) by ID.
    #[inline]
    pub(crate) fn compiled_mesh(&self, id: EarthMeshId) -> Option<&CompiledMeshEntry> {
        self.meshes.get(&id)
    }

    /// Collects all visible objects and hierarchical scene entities/parts/polylines/markers/overlays
    /// with their resolved world transforms and effective layer/pickable flags for exact raycasting.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn collect_pickable_items(
        &self,
        camera_eye_ecef: DVec3,
        viewport_h: f64,
        fov_y_deg: f64,
        elevation_enabled: bool,
        morph: SurfaceMorphParams,
        dem_sampler: &dyn Fn(f64, f64) -> f64,
    ) -> Vec<PickableSceneItem> {
        let mut out = Vec::with_capacity(self.objects.len() + self.entities.len());
        let map_2d = morph.map_2d_morph.clamp(0.0, 1.0);
        let is_canon_2d = crate::geodesy::is_canonical_2d_morph(map_2d)
            && morph.flat_blend >= crate::geodesy::CANONICAL_2D_MORPH_THRESHOLD;

        // 1. Legacy EarthObjects
        for (&id, stored) in &self.objects {
            if !stored.object.visible {
                continue;
            }
            if let Some((ref pts, radius_m, _)) = stored.dynamic_polyline {
                let poly = GeoPolyline {
                    points: pts.clone(),
                    width: PolylineWidth::WorldMeters(radius_m * 2.0),
                    great_circle: false,
                    drape_to_terrain: false,
                    terrain_offset_m: 0.0,
                    max_segment_length_m: 0.0,
                    material: MaterialHandle(0),
                };
                let world_points = evaluate_polyline_world_points(
                    &poly,
                    camera_eye_ecef,
                    elevation_enabled,
                    morph,
                    dem_sampler,
                );
                out.push(PickableSceneItem {
                    entity_id: EntityId::from(id),
                    part_id: None,
                    layer_mask: DEFAULT_ENTITY_LAYER_MASK,
                    pickable: stored.object.pickable,
                    kind: PickableItemKind::Polyline {
                        world_points,
                        radius_m: radius_m.max(0.05),
                    },
                });
                continue;
            }
            let Some(mesh) = self.meshes.get(&stored.mesh_id) else {
                continue;
            };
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
            let is_marker = matches!(
                stored.object.geometry(),
                Some(EarthGeometry::BeaconPin { .. })
            );
            out.push(PickableSceneItem {
                entity_id: EntityId::from(id),
                part_id: None,
                layer_mask: DEFAULT_ENTITY_LAYER_MASK,
                pickable: stored.object.pickable,
                kind: PickableItemKind::Mesh {
                    mesh_id: stored.mesh_id,
                    anchor_ecef: tf.anchor_ecef,
                    model_cols: tf.model_cols,
                    local_aabb_min: tf.local_aabb_min,
                    local_aabb_max: tf.local_aabb_max,
                    world_bounding_radius_m: tf.world_bounding_radius_m,
                    geodetic: Geodetic::new(
                        tf.position.lat_deg,
                        tf.position.lon_deg,
                        tf.resolved_altitude_m,
                    ),
                    is_marker,
                    is_overlay: false,
                },
            });
        }

        // 2. Hierarchical SceneEntities
        for (&eid, ent) in &self.entities {
            let Some(tf) = self.resolve_entity_world_transform(
                eid,
                camera_eye_ecef,
                elevation_enabled,
                morph,
                dem_sampler,
            ) else {
                continue;
            };
            if !tf.effective_visible {
                continue;
            }
            match &ent.kind {
                EntityKind::Group => {}
                EntityKind::Mesh { mesh, .. } => {
                    let mid = EarthMeshId::from(*mesh);
                    let Some(entry) = self.meshes.get(&mid) else {
                        continue;
                    };
                    let (cols, br) = apply_entity_pixel_scale(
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
                    out.push(PickableSceneItem {
                        entity_id: eid,
                        part_id: None,
                        layer_mask: tf.effective_layer_mask,
                        pickable: tf.effective_pickable,
                        kind: PickableItemKind::Mesh {
                            mesh_id: mid,
                            anchor_ecef: tf.anchor_ecef,
                            model_cols: cols,
                            local_aabb_min: entry.local_aabb_min,
                            local_aabb_max: entry.local_aabb_max,
                            world_bounding_radius_m: br,
                            geodetic: tf.geodetic,
                            is_marker: false,
                            is_overlay: false,
                        },
                    });
                }
                EntityKind::Assembly { parts } => {
                    for part in parts {
                        if !part.visible {
                            continue;
                        }
                        let mid = EarthMeshId::from(part.mesh);
                        let Some(entry) = self.meshes.get(&mid) else {
                            continue;
                        };
                        let Some(part_tf) = resolve_assembly_part_world(&tf, parts, part.id) else {
                            continue;
                        };
                        if !part_tf.effective_visible {
                            continue;
                        }
                        let (cols, br) = apply_entity_pixel_scale(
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
                        out.push(PickableSceneItem {
                            entity_id: eid,
                            part_id: Some(part.id),
                            layer_mask: tf.effective_layer_mask,
                            pickable: tf.effective_pickable && part_tf.effective_pickable,
                            kind: PickableItemKind::Mesh {
                                mesh_id: mid,
                                anchor_ecef: part_tf.anchor_ecef,
                                model_cols: cols,
                                local_aabb_min: entry.local_aabb_min,
                                local_aabb_max: entry.local_aabb_max,
                                world_bounding_radius_m: br,
                                geodetic: part_tf.geodetic,
                                is_marker: false,
                                is_overlay: false,
                            },
                        });
                    }
                }
                EntityKind::Polyline(poly) => {
                    let world_points = evaluate_polyline_world_points(
                        poly,
                        camera_eye_ecef,
                        elevation_enabled,
                        morph,
                        dem_sampler,
                    );
                    if world_points.len() >= 2 {
                        let min_dist = world_points
                            .iter()
                            .map(|(p, _, _)| p.sub(camera_eye_ecef).length())
                            .fold(f64::INFINITY, f64::min)
                            .max(0.05);
                        let radius_m =
                            resolve_polyline_radius_m(poly.width, min_dist, viewport_h, fov_y_deg);
                        out.push(PickableSceneItem {
                            entity_id: eid,
                            part_id: None,
                            layer_mask: tf.effective_layer_mask,
                            pickable: tf.effective_pickable,
                            kind: PickableItemKind::Polyline {
                                world_points,
                                radius_m,
                            },
                        });
                    }
                }
                EntityKind::Marker(marker) => {
                    let mid = self.lookup_marker_mesh_id(marker, is_canon_2d);
                    let (aabb_min, aabb_max, local_r) = mid
                        .and_then(|m| self.meshes.get(&m))
                        .map(|e| (e.local_aabb_min, e.local_aabb_max, e.local_radius_m))
                        .unwrap_or(([-1.0, -1.0, 0.0], [1.0, 1.0, 2.0], 2.0));
                    let marker_scale = compute_marker_world_scale(
                        marker,
                        tf.anchor_ecef,
                        local_r,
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
                    let mesh_id = mid.unwrap_or(EarthMeshId(0));
                    out.push(PickableSceneItem {
                        entity_id: eid,
                        part_id: None,
                        layer_mask: tf.effective_layer_mask,
                        pickable: tf.effective_pickable,
                        kind: PickableItemKind::Mesh {
                            mesh_id,
                            anchor_ecef: tf.anchor_ecef,
                            model_cols: cols,
                            local_aabb_min: aabb_min,
                            local_aabb_max: aabb_max,
                            world_bounding_radius_m: (local_r * marker_scale).max(0.1),
                            geodetic: tf.geodetic,
                            is_marker: true,
                            is_overlay: false,
                        },
                    });
                }
                EntityKind::Overlay(ov) => match ov {
                    GeoOverlayPrimitive::TransformGizmo {
                        mode,
                        size_px,
                        min_size_m,
                        ..
                    } => {
                        let dist_m = DVec3::new(
                            tf.anchor_ecef[0],
                            tf.anchor_ecef[1],
                            tf.anchor_ecef[2],
                        )
                        .sub(camera_eye_ecef)
                        .length()
                        .max(0.05);
                        let mpp = (2.0 * dist_m * (fov_y_deg.to_radians() * 0.5).tan())
                            / viewport_h.max(1.0);
                        let scale = if *size_px > 0.0 {
                            ((*size_px as f64) * mpp).max(*min_size_m)
                        } else {
                            min_size_m.max(0.1)
                        };
                        let cols = scale_mat3_cols(tf.model_cols, scale, scale, scale);
                        for (axis_idx, part_id) in
                            [(0u8, PartId::GIZMO_X), (1, PartId::GIZMO_Y), (2, PartId::GIZMO_Z)]
                        {
                            let key = match mode {
                                GizmoMode::Translate => {
                                    PrimitiveCacheKey::GizmoTranslateAxis(axis_idx)
                                }
                                GizmoMode::Rotate => PrimitiveCacheKey::GizmoRotateAxis(axis_idx),
                                GizmoMode::Scale => PrimitiveCacheKey::GizmoScaleAxis(axis_idx),
                            };
                            if let Some(&mid) = self.primitive_cache.get(&key) {
                                if let Some(entry) = self.meshes.get(&mid) {
                                    out.push(PickableSceneItem {
                                        entity_id: eid,
                                        part_id: Some(part_id),
                                        layer_mask: tf.effective_layer_mask,
                                        pickable: tf.effective_pickable,
                                        kind: PickableItemKind::Mesh {
                                            mesh_id: mid,
                                            anchor_ecef: tf.anchor_ecef,
                                            model_cols: cols,
                                            local_aabb_min: entry.local_aabb_min,
                                            local_aabb_max: entry.local_aabb_max,
                                            world_bounding_radius_m: entry.local_radius_m * scale,
                                            geodetic: tf.geodetic,
                                            is_marker: false,
                                            is_overlay: true,
                                        },
                                    });
                                }
                            }
                        }
                    }
                    GeoOverlayPrimitive::SelectionRing {
                        inner_radius_m,
                        outer_radius_m,
                        segments,
                        ..
                    } => {
                        let key = PrimitiveCacheKey::SelectionRing {
                            ri: inner_radius_m.to_bits(),
                            ro: outer_radius_m.to_bits(),
                            seg: (*segments).max(12),
                        };
                        if let Some(&mid) = self.primitive_cache.get(&key) {
                            if let Some(entry) = self.meshes.get(&mid) {
                                out.push(PickableSceneItem {
                                    entity_id: eid,
                                    part_id: None,
                                    layer_mask: tf.effective_layer_mask,
                                    pickable: tf.effective_pickable,
                                    kind: PickableItemKind::Mesh {
                                        mesh_id: mid,
                                        anchor_ecef: tf.anchor_ecef,
                                        model_cols: tf.model_cols,
                                        local_aabb_min: entry.local_aabb_min,
                                        local_aabb_max: entry.local_aabb_max,
                                        world_bounding_radius_m: entry.local_radius_m
                                            * max_col_scale(tf.model_cols),
                                        geodetic: tf.geodetic,
                                        is_marker: false,
                                        is_overlay: true,
                                    },
                                });
                            }
                        }
                    }
                    GeoOverlayPrimitive::BoundingBoxHighlight { .. } => {
                        if let Some(&(mid, _)) = self.entity_dynamic_meshes.get(&eid) {
                            if let Some(entry) = self.meshes.get(&mid) {
                                out.push(PickableSceneItem {
                                    entity_id: eid,
                                    part_id: None,
                                    layer_mask: tf.effective_layer_mask,
                                    pickable: tf.effective_pickable,
                                    kind: PickableItemKind::Mesh {
                                        mesh_id: mid,
                                        anchor_ecef: tf.anchor_ecef,
                                        model_cols: tf.model_cols,
                                        local_aabb_min: entry.local_aabb_min,
                                        local_aabb_max: entry.local_aabb_max,
                                        world_bounding_radius_m: entry.local_radius_m
                                            * max_col_scale(tf.model_cols),
                                        geodetic: tf.geodetic,
                                        is_marker: false,
                                        is_overlay: true,
                                    },
                                });
                            }
                        }
                    }
                },
            }
        }
        out
    }

    fn lookup_marker_mesh_id(&self, marker: &GeoMarker, is_canon_2d: bool) -> Option<EarthMeshId> {
        match marker.style {
            MarkerStyle::Pin { height_m, radius_m } => {
                let key = if is_canon_2d {
                    PrimitiveCacheKey::FlatDisc {
                        r: radius_m.max(0.05).to_bits(),
                        seg: 24,
                    }
                } else {
                    PrimitiveCacheKey::BeaconPin {
                        h: height_m.max(0.1).to_bits(),
                        r: radius_m.max(0.05).to_bits(),
                    }
                };
                self.primitive_cache.get(&key).copied()
            }
            MarkerStyle::Disc { radius_m } => self
                .primitive_cache
                .get(&PrimitiveCacheKey::FlatDisc {
                    r: radius_m.max(0.05).to_bits(),
                    seg: 24,
                })
                .copied(),
            MarkerStyle::Diamond { size_m } => self
                .primitive_cache
                .get(&PrimitiveCacheKey::Diamond {
                    s: size_m.max(0.05).to_bits(),
                })
                .copied(),
            MarkerStyle::CustomMesh(h) => Some(EarthMeshId::from(h)),
        }
    }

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

    fn upsert_cached_instance(&mut self, key: InstanceSlotKey, inst: RetainedGeoInstance) {
        if let Some(&slot) = self.instance_slot_map.get(&key) {
            self.cached_instances[slot] = inst;
        } else {
            let slot = self.cached_instances.len();
            self.cached_instances.push(inst);
            self.cached_slot_keys.push(key);
            self.instance_slot_map.insert(key, slot);
        }
    }

    fn remove_cached_instance(&mut self, key: InstanceSlotKey) {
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

    fn remove_all_slots_for_entity(&mut self, eid: EntityId) {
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
    fn build_legacy_instance(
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
    fn build_entity_instances(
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
                for part in parts {
                    if !part.visible {
                        continue;
                    }
                    let mid = EarthMeshId::from(part.mesh);
                    let Some(entry) = self.meshes.get(&mid) else {
                        continue;
                    };
                    let Some(part_tf) = resolve_assembly_part_world(&tf, parts, part.id) else {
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
            EntityKind::Polyline(ref poly) => {
                let world_pts = evaluate_polyline_world_points(
                    poly,
                    camera_eye_ecef,
                    elevation_enabled,
                    morph,
                    dem_sampler,
                );
                if world_pts.len() >= 2 {
                    let min_dist = world_pts
                        .iter()
                        .map(|(p, _, _)| p.sub(camera_eye_ecef).length())
                        .fold(f64::INFINITY, f64::min)
                        .max(0.05);
                    let radius_m =
                        resolve_polyline_radius_m(poly.width, min_dist, viewport_h, fov_y_deg);
                    let anchor = world_pts[0].0;
                    let sig = hash_entity_polyline(&world_pts, radius_m, is_canon_2d);
                    let mesh_id = match self.entity_dynamic_meshes.get(&eid).copied() {
                        Some((mid, old_sig)) if old_sig == sig && self.meshes.contains_key(&mid) => {
                            mid
                        }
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
                            let entry =
                                build_entity_polyline_mesh(mid.0, 1, &world_pts, radius_m, is_canon_2d);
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
            }
            EntityKind::Marker(ref marker) => {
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
            EntityKind::Overlay(ref ov) => match ov {
                GeoOverlayPrimitive::SelectionRing {
                    inner_radius_m,
                    outer_radius_m,
                    segments,
                    screen_thickness_px,
                    material,
                } => {
                    let dist_m = DVec3::new(
                        tf.anchor_ecef[0],
                        tf.anchor_ecef[1],
                        tf.anchor_ecef[2],
                    )
                    .sub(camera_eye_ecef)
                    .length()
                    .max(0.05);
                    let mpp = (2.0 * dist_m * (fov_y_deg.to_radians() * 0.5).tan())
                        / viewport_h.max(1.0);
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
                    let dist_m = DVec3::new(
                        tf.anchor_ecef[0],
                        tf.anchor_ecef[1],
                        tf.anchor_ecef[2],
                    )
                    .sub(camera_eye_ecef)
                    .length()
                    .max(0.05);
                    let mpp = (2.0 * dist_m * (fov_y_deg.to_radians() * 0.5).tan())
                        / viewport_h.max(1.0);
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
                        Some((mid, old_sig)) if old_sig == sig && self.meshes.contains_key(&mid) => {
                            mid
                        }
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
                    let dist_m = DVec3::new(
                        tf.anchor_ecef[0],
                        tf.anchor_ecef[1],
                        tf.anchor_ecef[2],
                    )
                    .sub(camera_eye_ecef)
                    .length()
                    .max(0.05);
                    let mpp = (2.0 * dist_m * (fov_y_deg.to_radians() * 0.5).tan())
                        / viewport_h.max(1.0);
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
            },
        }
        out
    }

    /// Compiles all visible legacy objects and hierarchical [`SceneEntity`]s into GPU-ready
    /// shared [`RetainedMeshAsset`]s and hardware [`RetainedGeoInstance`]s using batched
    /// incremental dirty-tracked updates when only a subset of entities changed.
    pub fn compile_retained(
        &mut self,
        camera_eye_ecef: DVec3,
        viewport_h: f64,
        fov_y_deg: f64,
        elevation_enabled: bool,
        morph: SurfaceMorphParams,
        dem_sampler: &dyn Fn(f64, f64) -> f64,
    ) -> (
        Arc<Vec<Arc<RetainedMeshAsset>>>,
        Arc<Vec<RetainedGeoInstance>>,
    ) {
        if self.objects.is_empty() && self.entities.is_empty() {
            self.cached_instances.clear();
            self.cached_slot_keys.clear();
            self.instance_slot_map.clear();
            self.cached_sorted_instances = None;
            return (Arc::default(), Arc::default());
        }

        // Rebuild dynamic legacy polylines only when their resolved waypoint positions change.
        let mut polylines_dirty = false;
        let poly_updates: Vec<(EarthObjectId, EarthMeshId, Vec<GeoPosition>, f64, u64)> = self
            .objects
            .iter_mut()
            .filter_map(|(&oid, stored)| {
                if !stored.object.visible {
                    return None;
                }
                let (pts, radius_m, last_sig) = stored.dynamic_polyline.as_mut()?;
                let sig =
                    polyline_state_hash(pts, *radius_m, elevation_enabled, morph, dem_sampler);
                if *last_sig == sig {
                    return None;
                }
                *last_sig = sig;
                Some((oid, stored.mesh_id, pts.clone(), *radius_m, sig))
            })
            .collect();

        for (oid, mesh_id, pts, radius_m, _sig) in poly_updates {
            let prev_rev = self
                .meshes
                .get(&mesh_id)
                .map(|m| m.asset.revision)
                .unwrap_or(1);
            let entry = build_polyline_world_mesh(
                mesh_id.0,
                prev_rev.wrapping_add(1),
                &pts,
                radius_m,
                elevation_enabled,
                morph,
                dem_sampler,
            );
            self.meshes.insert(mesh_id, entry);
            self.dirty_legacy.insert(oid);
            polylines_dirty = true;
        }
        if polylines_dirty {
            self.meshes_revision = self.meshes_revision.wrapping_add(1);
            self.cached_asset_list = None;
        }

        let morph_sig = compute_morph_compile_sig(morph);
        let global_changed = self.full_rebuild_needed
            || morph_sig != self.last_compile_morph_sig
            || elevation_enabled != self.last_compile_elev_on;

        let camera_changed = camera_eye_ecef.sub(self.last_compile_eye).length() > 1e-3
            || (viewport_h - self.last_compile_vp_h).abs() > 0.5
            || (fov_y_deg - self.last_compile_fov_y).abs() > 1e-3;

        if !global_changed && camera_changed {
            // Only mark camera-dependent (screen-sized / dynamic-polyline) items dirty!
            let cam_legacy: Vec<EarthObjectId> = self
                .objects
                .iter()
                .filter_map(|(&id, s)| {
                    if s.object.visible && s.object.min_pixel_size > 0.0 {
                        Some(id)
                    } else {
                        None
                    }
                })
                .collect();
            for id in cam_legacy {
                self.dirty_legacy.insert(id);
            }
            let cam_entities: Vec<EntityId> = self
                .entities
                .iter()
                .filter_map(|(&id, e)| {
                    if e.visible && entity_is_screen_sized(e) {
                        Some(id)
                    } else {
                        None
                    }
                })
                .collect();
            for id in cam_entities {
                self.dirty_entities.insert(id);
            }
        }

        if !global_changed
            && self.dirty_legacy.is_empty()
            && self.dirty_entities.is_empty()
            && self.removed_slots.is_empty()
            && self.meshes_revision == self.last_compile_meshes_rev
        {
            if let Some(sorted) = self.cached_sorted_instances.clone() {
                let assets = self.cached_assets_arc();
                self.incremental_stats.cache_hits += 1;
                self.incremental_stats.last_patched_instances = 0;
                return (assets, sorted);
            }
        }

        if global_changed {
            self.cached_instances.clear();
            self.cached_slot_keys.clear();
            self.instance_slot_map.clear();
            self.dirty_legacy.clear();
            self.dirty_entities.clear();
            self.removed_slots.clear();

            let legacy_ids: Vec<EarthObjectId> = self.objects.keys().copied().collect();
            for oid in legacy_ids {
                if let Some(inst) = self.build_legacy_instance(
                    oid,
                    camera_eye_ecef,
                    viewport_h,
                    fov_y_deg,
                    elevation_enabled,
                    morph,
                    dem_sampler,
                ) {
                    self.upsert_cached_instance(InstanceSlotKey::Legacy(oid), inst);
                }
            }
            let entity_ids: Vec<EntityId> = self.entities.keys().copied().collect();
            for eid in entity_ids {
                let built = self.build_entity_instances(
                    eid,
                    camera_eye_ecef,
                    viewport_h,
                    fov_y_deg,
                    elevation_enabled,
                    morph,
                    dem_sampler,
                );
                for (key, inst) in built {
                    self.upsert_cached_instance(key, inst);
                }
            }

            self.full_rebuild_needed = false;
            self.incremental_stats.full_rebuilds += 1;
            self.incremental_stats.last_patched_instances = self.cached_instances.len();
        } else {
            let mut patched = 0usize;
            let removed = std::mem::take(&mut self.removed_slots);
            for key in removed {
                self.remove_cached_instance(key);
                patched += 1;
            }
            let dirty_leg: Vec<EarthObjectId> = self.dirty_legacy.drain().collect();
            for oid in dirty_leg {
                if let Some(inst) = self.build_legacy_instance(
                    oid,
                    camera_eye_ecef,
                    viewport_h,
                    fov_y_deg,
                    elevation_enabled,
                    morph,
                    dem_sampler,
                ) {
                    self.upsert_cached_instance(InstanceSlotKey::Legacy(oid), inst);
                } else {
                    self.remove_cached_instance(InstanceSlotKey::Legacy(oid));
                }
                patched += 1;
            }
            let dirty_ent: Vec<EntityId> = self.dirty_entities.drain().collect();
            for eid in dirty_ent {
                let built = self.build_entity_instances(
                    eid,
                    camera_eye_ecef,
                    viewport_h,
                    fov_y_deg,
                    elevation_enabled,
                    morph,
                    dem_sampler,
                );
                if built.is_empty() {
                    self.remove_all_slots_for_entity(eid);
                    patched += 1;
                } else {
                    // Remove stale sub-part slots if any part became hidden, while updating surviving slots in place.
                    let active_keys: HashSet<InstanceSlotKey> =
                        built.iter().map(|(k, _)| *k).collect();
                    let stale: Vec<InstanceSlotKey> = self
                        .cached_slot_keys
                        .iter()
                        .copied()
                        .filter(|k| {
                            matches!(k, InstanceSlotKey::Entity(id, _) if *id == eid)
                                && !active_keys.contains(k)
                        })
                        .collect();
                    for sk in stale {
                        self.remove_cached_instance(sk);
                    }
                    for (key, inst) in built {
                        self.upsert_cached_instance(key, inst);
                        patched += 1;
                    }
                }
            }
            self.incremental_stats.incremental_patches += 1;
            self.incremental_stats.last_patched_instances = patched;
        }

        self.last_compile_morph_sig = morph_sig;
        self.last_compile_elev_on = elevation_enabled;
        self.last_compile_meshes_rev = self.meshes_revision;
        self.last_compile_eye = camera_eye_ecef;
        self.last_compile_vp_h = viewport_h;
        self.last_compile_fov_y = fov_y_deg;

        let assets = self.cached_assets_arc();
        let mut instances = self.cached_instances.clone();
        let any_transparent = instances.iter().any(|i| i.base_color[3] < 0.999);
        if instances.len() > 1 && any_transparent {
            let eye = [camera_eye_ecef.x, camera_eye_ecef.y, camera_eye_ecef.z];
            instances.sort_by(|a, b| {
                let a_trans = a.base_color[3] < 0.999;
                let b_trans = b.base_color[3] < 0.999;
                match (a_trans, b_trans) {
                    (false, true) => std::cmp::Ordering::Less,
                    (true, false) => std::cmp::Ordering::Greater,
                    (false, false) => std::cmp::Ordering::Equal,
                    (true, true) => {
                        let dax = a.anchor_ecef[0] - eye[0];
                        let day = a.anchor_ecef[1] - eye[1];
                        let daz = a.anchor_ecef[2] - eye[2];
                        let dbx = b.anchor_ecef[0] - eye[0];
                        let dby = b.anchor_ecef[1] - eye[1];
                        let dbz = b.anchor_ecef[2] - eye[2];
                        let dist_a2 = dax * dax + day * day + daz * daz;
                        let dist_b2 = dbx * dbx + dby * dby + dbz * dbz;
                        dist_b2
                            .partial_cmp(&dist_a2)
                            .unwrap_or(std::cmp::Ordering::Equal)
                    }
                }
            });
        }
        let sorted_arc = Arc::new(instances);
        self.cached_sorted_instances = Some(Arc::clone(&sorted_arc));
        (assets, sorted_arc)
    }

    fn cached_assets_arc(&mut self) -> Arc<Vec<Arc<RetainedMeshAsset>>> {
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

    /// Emits software-rasterizable RTC triangles for [`crate::EarthScene::render_to_framebuffer`].
    pub(crate) fn emit_cpu_meshes(
        &mut self,
        rtc_origin: DVec3,
        camera_eye_ecef: DVec3,
        viewport_h: f64,
        fov_y_deg: f64,
        elevation_enabled: bool,
        morph: SurfaceMorphParams,
        dem_sampler: &dyn Fn(f64, f64) -> f64,
    ) -> Vec<(strata_render::scene3d::Geometry3D, EarthMaterial)> {
        let _ = self.compile_retained(
            camera_eye_ecef,
            viewport_h,
            fov_y_deg,
            elevation_enabled,
            morph,
            dem_sampler,
        );
        let mut out = Vec::new();
        for (&id, stored) in &self.objects {
            if !stored.object.visible {
                continue;
            }
            let Some(mesh) = self.meshes.get(&stored.mesh_id) else {
                continue;
            };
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
            let mut builder = MeshBuilder::new();
            builder.set_origin(rtc_origin);
            let verts = &mesh.asset.vertices;
            let inds = &mesh.asset.indices;

            let c0 = DVec3::new(
                tf.model_cols[0][0],
                tf.model_cols[0][1],
                tf.model_cols[0][2],
            );
            let c1 = DVec3::new(
                tf.model_cols[1][0],
                tf.model_cols[1][1],
                tf.model_cols[1][2],
            );
            let c2 = DVec3::new(
                tf.model_cols[2][0],
                tf.model_cols[2][1],
                tf.model_cols[2][2],
            );
            let adj0 = c1.cross(c2);
            let adj1 = c2.cross(c0);
            let adj2 = c0.cross(c1);
            let anchor = DVec3::new(tf.anchor_ecef[0], tf.anchor_ecef[1], tf.anchor_ecef[2]);

            let base_v = builder.vertex_count() as u32;
            for v in verts.iter() {
                let p = v.position();
                let n = v.normal();
                let wp = anchor
                    .add(c0.scale(p[0] as f64))
                    .add(c1.scale(p[1] as f64))
                    .add(c2.scale(p[2] as f64));
                let wn_raw = adj0
                    .scale(n[0] as f64)
                    .add(adj1.scale(n[1] as f64))
                    .add(adj2.scale(n[2] as f64));
                let wn = if wn_raw.length() > 1e-9 {
                    wn_raw.normalize()
                } else {
                    DVec3::new(0.0, 0.0, 1.0)
                };
                builder.push_vertex(wp, [wn.x as f32, wn.y as f32, wn.z as f32], v.uv().into());
            }
            for tri in inds.chunks_exact(3) {
                builder.push_triangle(base_v + tri[0], base_v + tri[1], base_v + tri[2]);
            }
            if let Some(geom) = builder.finish() {
                out.push((geom, stored.object.material.clone()));
            }
        }
        out
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_object_transform(
    id: EarthObjectId,
    stored: &StoredObject,
    mesh: &CompiledMeshEntry,
    camera_eye_ecef: DVec3,
    viewport_h: f64,
    fov_y_deg: f64,
    elevation_enabled: bool,
    morph: SurfaceMorphParams,
    dem_sampler: &dyn Fn(f64, f64) -> f64,
) -> ResolvedObjectTransform {
    let obj = &stored.object;
    let sampled_terrain_m = match obj.position.altitude_mode {
        AltitudeMode::Terrain if elevation_enabled => {
            dem_sampler(obj.position.lat_deg, obj.position.lon_deg)
        }
        _ => 0.0,
    };
    let resolved_altitude_m = obj
        .position
        .resolve_height_m(elevation_enabled, sampled_terrain_m);

    let (mut anchor_dvec, frame) = project_morphed_point_and_frame(
        obj.position.lat_deg,
        obj.position.lon_deg,
        resolved_altitude_m,
        morph,
    );

    let map_2d = morph.map_2d_morph.clamp(0.0, 1.0);
    if crate::geodesy::is_canonical_2d_morph(map_2d)
        && morph.flat_blend >= crate::geodesy::CANONICAL_2D_MORPH_THRESHOLD
    {
        let world_circ = 2.0 * std::f64::consts::PI * crate::geodesy::wgs84::A;
        let delta_e = camera_eye_ecef.sub(anchor_dvec).dot(frame.east);
        let wrap_shift = (delta_e / world_circ).round();
        if wrap_shift.abs() > 0.5 {
            anchor_dvec = anchor_dvec.add(frame.east.scale(wrap_shift * world_circ));
        }
    }
    if map_2d > 1e-5 {
        // Keep 3D objects cleanly above 2D map tiles with deterministic altitude ordering.
        let lift_m = (2.0 + resolved_altitude_m.max(0.0) * 0.02) * map_2d;
        anchor_dvec = anchor_dvec.add(frame.up.scale(lift_m));
    }

    if stored.dynamic_polyline.is_some() {
        let flat_t = morph.flat_blend.clamp(0.0, 1.0);
        let cos_p0 = obj.position.lat_deg.to_radians().cos().abs().max(0.25);
        let cos_scale_0 = (cos_p0 + (1.0 - cos_p0) * map_2d).max(1e-6);
        let cos_focus = morph.focus.lat_deg.to_radians().cos().abs().max(0.25);
        let cos_scale_focus = cos_focus + (1.0 - cos_focus) * map_2d;
        let east_ratio = 1.0 + ((cos_scale_focus / cos_scale_0) - 1.0) * flat_t;
        let col0 = frame.east.scale(east_ratio);
        let col1 = frame.north;
        let col2 = frame.up;
        return ResolvedObjectTransform {
            object_id: id,
            mesh_id: stored.mesh_id,
            position: obj.position,
            resolved_altitude_m,
            terrain_elevation_m: sampled_terrain_m,
            anchor_ecef: [anchor_dvec.x, anchor_dvec.y, anchor_dvec.z],
            model_cols: [
                [col0.x, col0.y, col0.z],
                [col1.x, col1.y, col1.z],
                [col2.x, col2.y, col2.z],
            ],
            local_aabb_min: mesh.local_aabb_min,
            local_aabb_max: mesh.local_aabb_max,
            world_bounding_radius_m: mesh.local_radius_m * east_ratio.max(1.0),
        };
    }

    let max_user_scale = obj.scale[0]
        .abs()
        .max(obj.scale[1].abs())
        .max(obj.scale[2].abs())
        .max(1e-6);
    let phys_radius_m = (mesh.local_radius_m * max_user_scale).max(0.25);

    let mut pixel_boost = 1.0_f64;
    if obj.min_pixel_size > 0.0 && viewport_h > 1.0 {
        let dist_m = anchor_dvec.sub(camera_eye_ecef).length().max(1.0);
        let meters_per_px =
            (2.0 * dist_m * (fov_y_deg.to_radians() * 0.5).tan()) / viewport_h.max(1.0);
        let min_diameter_m = (obj.min_pixel_size as f64) * meters_per_px;
        let phys_diameter_m = (phys_radius_m * 2.0).max(1e-4);
        if min_diameter_m > phys_diameter_m {
            pixel_boost = min_diameter_m / phys_diameter_m;
        }
    }

    let sx = obj.scale[0] * pixel_boost;
    let sy = obj.scale[1] * pixel_boost;
    let sz = obj.scale[2] * pixel_boost * (1.0 - 0.72 * map_2d);

    let (rx, fy, uz) = match obj.orientation_quat {
        Some(q) => quat_to_local_basis_enu(q),
        None => obj.orientation.local_basis_enu(),
    };
    let enu_to_world = |local_enu: [f64; 3], s: f64| -> [f64; 3] {
        let v = frame
            .east
            .scale(local_enu[0] * s)
            .add(frame.north.scale(local_enu[1] * s))
            .add(frame.up.scale(local_enu[2] * s));
        [v.x, v.y, v.z]
    };

    let col0 = enu_to_world(rx, sx);
    let col1 = enu_to_world(fy, sy);
    let col2 = enu_to_world(uz, sz);

    ResolvedObjectTransform {
        object_id: id,
        mesh_id: stored.mesh_id,
        position: obj.position,
        resolved_altitude_m,
        terrain_elevation_m: sampled_terrain_m,
        anchor_ecef: [anchor_dvec.x, anchor_dvec.y, anchor_dvec.z],
        model_cols: [col0, col1, col2],
        local_aabb_min: mesh.local_aabb_min,
        local_aabb_max: mesh.local_aabb_max,
        world_bounding_radius_m: phys_radius_m * pixel_boost,
    }
}

fn polyline_state_hash(
    points: &[GeoPosition],
    radius_m: f64,
    elevation_enabled: bool,
    morph: SurfaceMorphParams,
    dem_sampler: &dyn Fn(f64, f64) -> f64,
) -> u64 {
    let mut h = 0xcbf29ce484222325_u64 ^ radius_m.to_bits() ^ u64::from(elevation_enabled);
    h = h.wrapping_mul(0x100000001b3) ^ morph.flat_blend.to_bits();
    h = h.wrapping_mul(0x100000001b3) ^ morph.map_2d_morph.to_bits();
    for p in points {
        let terr = match p.altitude_mode {
            AltitudeMode::Terrain if elevation_enabled => dem_sampler(p.lat_deg, p.lon_deg),
            _ => 0.0,
        };
        let resolved_q = (p.resolve_height_m(elevation_enabled, terr) * 100.0).round() as i64;
        h = h.wrapping_mul(0x100000001b3) ^ p.lat_deg.to_bits();
        h = h.wrapping_mul(0x100000001b3) ^ p.lon_deg.to_bits();
        h = h.wrapping_mul(0x100000001b3) ^ (resolved_q as u64);
    }
    h
}

fn finalize_mesh_entry(
    id: u64,
    revision: u64,
    vertices: Vec<RteTileVertex>,
    indices: Vec<u32>,
    accent_mix: f32,
) -> CompiledMeshEntry {
    finalize_mesh_entry_full(id, revision, vertices, indices, None, None, accent_mix, None)
}

fn finalize_mesh_entry_with_shape(
    id: u64,
    revision: u64,
    vertices: Vec<RteTileVertex>,
    indices: Vec<u32>,
    accent_mix: f32,
    shape: AnalyticalShape,
) -> CompiledMeshEntry {
    finalize_mesh_entry_full(
        id,
        revision,
        vertices,
        indices,
        None,
        None,
        accent_mix,
        Some(shape),
    )
}

fn finalize_mesh_entry_with_extras(
    id: u64,
    revision: u64,
    vertices: Vec<RteTileVertex>,
    indices: Vec<u32>,
    vertex_colors: Option<Arc<Vec<[f32; 4]>>>,
    albedo_texture: Option<Arc<RetainedTileTexture>>,
    accent_mix: f32,
) -> CompiledMeshEntry {
    finalize_mesh_entry_full(
        id,
        revision,
        vertices,
        indices,
        vertex_colors,
        albedo_texture,
        accent_mix,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn finalize_mesh_entry_full(
    id: u64,
    revision: u64,
    vertices: Vec<RteTileVertex>,
    indices: Vec<u32>,
    vertex_colors: Option<Arc<Vec<[f32; 4]>>>,
    albedo_texture: Option<Arc<RetainedTileTexture>>,
    accent_mix: f32,
    analytical: Option<AnalyticalShape>,
) -> CompiledMeshEntry {
    let vlen = vertices.len() as u32;
    let valid_indices: Vec<u32> = if indices
        .chunks_exact(3)
        .all(|t| t[0] < vlen && t[1] < vlen && t[2] < vlen)
        && indices.len() % 3 == 0
    {
        indices
    } else {
        indices
            .chunks_exact(3)
            .filter(|t| t[0] < vlen && t[1] < vlen && t[2] < vlen)
            .flat_map(|t| [t[0], t[1], t[2]])
            .collect()
    };
    let mut min_b = [f32::INFINITY; 3];
    let mut max_b = [f32::NEG_INFINITY; 3];
    let mut max_r2 = 0.0_f64;
    for v in &vertices {
        let p = v.position();
        for k in 0..3 {
            min_b[k] = min_b[k].min(p[k]);
            max_b[k] = max_b[k].max(p[k]);
        }
        let r2 = (p[0] as f64) * (p[0] as f64)
            + (p[1] as f64) * (p[1] as f64)
            + (p[2] as f64) * (p[2] as f64);
        if r2 > max_r2 {
            max_r2 = r2;
        }
    }
    if !min_b[0].is_finite() {
        min_b = [0.0; 3];
        max_b = [0.0; 3];
    }
    let bvh = MeshBvh::build(&vertices, &valid_indices, analytical);
    CompiledMeshEntry {
        asset: Arc::new(RetainedMeshAsset {
            id,
            revision,
            vertices: Arc::new(vertices),
            indices: Arc::new(valid_indices),
            vertex_colors,
            albedo_texture,
        }),
        local_aabb_min: min_b,
        local_aabb_max: max_b,
        local_radius_m: max_r2.sqrt().max(0.05),
        accent_mix,
        bvh,
    }
}

fn build_glb_mesh_entry(
    id: u64,
    revision: u64,
    parsed: crate::gltf::WeatherMesh,
    unit_scale_m: f64,
    anchor: ObjectAnchor,
) -> CompiledMeshEntry {
    let scale = unit_scale_m.max(1e-4) as f32;
    let min_z = parsed
        .positions
        .iter()
        .map(|p| p[2])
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
    build_glb_mesh_entry_with_z_shift(id, revision, parsed, scale, z_shift)
}

fn build_glb_mesh_entry_with_z_shift(
    id: u64,
    revision: u64,
    parsed: crate::gltf::WeatherMesh,
    scale: f32,
    z_shift: f32,
) -> CompiledMeshEntry {
    let verts: Vec<RteTileVertex> = parsed
        .positions
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let n = parsed.normals.get(i).copied().unwrap_or([0.0, 0.0, 1.0]);
            let uv = parsed.uvs.get(i).copied().unwrap_or([0.0, 0.0]);
            RteTileVertex::new([p[0] * scale, p[1] * scale, p[2] * scale + z_shift], n, uv)
        })
        .collect();
    finalize_mesh_entry_with_extras(
        id,
        revision,
        verts,
        parsed.indices,
        parsed.vertex_colors.map(Arc::new),
        parsed.albedo_texture,
        0.0,
    )
}

fn build_mesh_entry(id: u64, revision: u64, geometry: &EarthGeometry) -> CompiledMeshEntry {
    match geometry {
        EarthGeometry::Box {
            width_m,
            depth_m,
            height_m,
            anchor,
        } => {
            let hx = (width_m.max(0.01) * 0.5) as f32;
            let hy = (depth_m.max(0.01) * 0.5) as f32;
            let h = height_m.max(0.01) as f32;
            let (z0, z1) = match anchor {
                ObjectAnchor::Center => (-h * 0.5, h * 0.5),
                ObjectAnchor::Base => (0.0, h),
                ObjectAnchor::Waterline(w) => (-w, h - w),
            };
            let mut verts = Vec::with_capacity(24);
            let mut inds = Vec::with_capacity(36);
            let mut push_quad = |p: [[f32; 3]; 4], n: [f32; 3]| {
                let base = verts.len() as u32;
                verts.push(RteTileVertex::new(p[0], n, [0.0, 0.0]));
                verts.push(RteTileVertex::new(p[1], n, [1.0, 0.0]));
                verts.push(RteTileVertex::new(p[2], n, [1.0, 1.0]));
                verts.push(RteTileVertex::new(p[3], n, [0.0, 1.0]));
                inds.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
            };
            // +Z Top
            push_quad(
                [[-hx, -hy, z1], [hx, -hy, z1], [hx, hy, z1], [-hx, hy, z1]],
                [0.0, 0.0, 1.0],
            );
            // -Z Bottom
            push_quad(
                [[-hx, hy, z0], [hx, hy, z0], [hx, -hy, z0], [-hx, -hy, z0]],
                [0.0, 0.0, -1.0],
            );
            // +X East
            push_quad(
                [[hx, -hy, z0], [hx, hy, z0], [hx, hy, z1], [hx, -hy, z1]],
                [1.0, 0.0, 0.0],
            );
            // -X West
            push_quad(
                [[-hx, hy, z0], [-hx, -hy, z0], [-hx, -hy, z1], [-hx, hy, z1]],
                [-1.0, 0.0, 0.0],
            );
            // +Y North
            push_quad(
                [[hx, hy, z0], [-hx, hy, z0], [-hx, hy, z1], [hx, hy, z1]],
                [0.0, 1.0, 0.0],
            );
            // -Y South
            push_quad(
                [[-hx, -hy, z0], [hx, -hy, z0], [hx, -hy, z1], [-hx, -hy, z1]],
                [0.0, -1.0, 0.0],
            );
            finalize_mesh_entry_with_shape(
                id,
                revision,
                verts,
                inds,
                0.0,
                AnalyticalShape::Box {
                    min: [-hx as f64, -hy as f64, z0 as f64],
                    max: [hx as f64, hy as f64, z1 as f64],
                },
            )
        }
        EarthGeometry::Sphere {
            radius_m,
            segments,
            rings,
            anchor,
        } => {
            let r = radius_m.max(0.01) as f32;
            let seg = (*segments).max(8);
            let rng = (*rings).max(6);
            let z_off = match anchor {
                ObjectAnchor::Center => 0.0,
                ObjectAnchor::Base => r,
                ObjectAnchor::Waterline(w) => r - w,
            };
            let mut verts = Vec::with_capacity(((seg + 1) * (rng + 1)) as usize);
            let mut inds = Vec::with_capacity((seg * rng * 6) as usize);
            for iy in 0..=rng {
                let v = iy as f32 / rng as f32;
                let phi = v * std::f32::consts::PI;
                let (sp, cp) = phi.sin_cos();
                for ix in 0..=seg {
                    let u = ix as f32 / seg as f32;
                    let theta = u * std::f32::consts::TAU;
                    let (st, ct) = theta.sin_cos();
                    let nx = sp * ct;
                    let ny = sp * st;
                    let nz = cp;
                    verts.push(RteTileVertex::new(
                        [nx * r, ny * r, nz * r + z_off],
                        [nx, ny, nz],
                        [u, v],
                    ));
                }
            }
            let stride = seg + 1;
            for iy in 0..rng {
                for ix in 0..seg {
                    let i00 = iy * stride + ix;
                    let i10 = i00 + 1;
                    let i01 = (iy + 1) * stride + ix;
                    let i11 = i01 + 1;
                    inds.extend_from_slice(&[i00, i01, i11, i00, i11, i10]);
                }
            }
            finalize_mesh_entry_with_shape(
                id,
                revision,
                verts,
                inds,
                0.0,
                AnalyticalShape::Ellipsoid {
                    center: [0.0, 0.0, z_off as f64],
                    radii: [r as f64, r as f64, r as f64],
                },
            )
        }
        EarthGeometry::Ellipsoid {
            radius_x_m,
            radius_y_m,
            radius_z_m,
            segments,
            rings,
            anchor,
        } => {
            let rx = radius_x_m.max(0.01) as f32;
            let ry = radius_y_m.max(0.01) as f32;
            let rz = radius_z_m.max(0.01) as f32;
            let seg = (*segments).max(8);
            let rng = (*rings).max(6);
            let z_off = match anchor {
                ObjectAnchor::Center => 0.0,
                ObjectAnchor::Base => rz,
                ObjectAnchor::Waterline(w) => rz - w,
            };
            let mut verts = Vec::with_capacity(((seg + 1) * (rng + 1)) as usize);
            let mut inds = Vec::with_capacity((seg * rng * 6) as usize);
            for iy in 0..=rng {
                let v = iy as f32 / rng as f32;
                let phi = v * std::f32::consts::PI;
                let (sp, cp) = phi.sin_cos();
                for ix in 0..=seg {
                    let u = ix as f32 / seg as f32;
                    let theta = u * std::f32::consts::TAU;
                    let (st, ct) = theta.sin_cos();
                    let dx = sp * ct;
                    let dy = sp * st;
                    let dz = cp;
                    let n_raw = [dx / rx, dy / ry, dz / rz];
                    let n_len =
                        (n_raw[0] * n_raw[0] + n_raw[1] * n_raw[1] + n_raw[2] * n_raw[2])
                            .sqrt()
                            .max(1e-6);
                    verts.push(RteTileVertex::new(
                        [dx * rx, dy * ry, dz * rz + z_off],
                        [n_raw[0] / n_len, n_raw[1] / n_len, n_raw[2] / n_len],
                        [u, v],
                    ));
                }
            }
            let stride = seg + 1;
            for iy in 0..rng {
                for ix in 0..seg {
                    let i00 = iy * stride + ix;
                    let i10 = i00 + 1;
                    let i01 = (iy + 1) * stride + ix;
                    let i11 = i01 + 1;
                    inds.extend_from_slice(&[i00, i01, i11, i00, i11, i10]);
                }
            }
            finalize_mesh_entry_with_shape(
                id,
                revision,
                verts,
                inds,
                0.0,
                AnalyticalShape::Ellipsoid {
                    center: [0.0, 0.0, z_off as f64],
                    radii: [rx as f64, ry as f64, rz as f64],
                },
            )
        }
        EarthGeometry::Plane {
            width_m,
            depth_m,
            subdivisions_x,
            subdivisions_y,
        } => {
            let w = width_m.max(0.01) as f32;
            let d = depth_m.max(0.01) as f32;
            let sx = (*subdivisions_x).max(1);
            let sy = (*subdivisions_y).max(1);
            let mut verts = Vec::with_capacity(((sx + 1) * (sy + 1)) as usize);
            let mut inds = Vec::with_capacity((sx * sy * 6) as usize);
            for iy in 0..=sy {
                let v = iy as f32 / sy as f32;
                let y = (v - 0.5) * d;
                for ix in 0..=sx {
                    let u = ix as f32 / sx as f32;
                    let x = (u - 0.5) * w;
                    verts.push(RteTileVertex::new([x, y, 0.0], [0.0, 0.0, 1.0], [u, v]));
                }
            }
            let stride = sx + 1;
            for iy in 0..sy {
                for ix in 0..sx {
                    let i00 = iy * stride + ix;
                    let i10 = i00 + 1;
                    let i01 = (iy + 1) * stride + ix;
                    let i11 = i01 + 1;
                    inds.extend_from_slice(&[i00, i10, i11, i00, i11, i01]);
                }
            }
            finalize_mesh_entry_with_shape(
                id,
                revision,
                verts,
                inds,
                0.0,
                AnalyticalShape::Plane {
                    half_w: (w as f64) * 0.5,
                    half_d: (d as f64) * 0.5,
                },
            )
        }
        EarthGeometry::Cylinder {
            radius_top_m,
            radius_bottom_m,
            height_m,
            segments,
            anchor,
        } => build_frustum_mesh(
            id,
            revision,
            radius_top_m.max(0.0) as f32,
            radius_bottom_m.max(0.0) as f32,
            height_m.max(0.01) as f32,
            (*segments).max(6),
            *anchor,
        ),
        EarthGeometry::Cone {
            radius_m,
            height_m,
            segments,
            anchor,
        } => build_frustum_mesh(
            id,
            revision,
            0.0,
            radius_m.max(0.01) as f32,
            height_m.max(0.01) as f32,
            (*segments).max(6),
            *anchor,
        ),
        EarthGeometry::Capsule {
            radius_m,
            length_m,
            segments,
            anchor,
        } => {
            let r = radius_m.max(0.01) as f32;
            let half_l = (length_m.max(0.0) * 0.5) as f32;
            let seg = (*segments).max(8);
            let hemi_rings = 6u32;
            let total_rings = hemi_rings * 2 + 1;
            let z_shift = match anchor {
                ObjectAnchor::Center => 0.0,
                ObjectAnchor::Base => half_l + r,
                ObjectAnchor::Waterline(w) => half_l + r - w,
            };
            let mut verts = Vec::with_capacity(((seg + 1) * (total_rings + 1)) as usize);
            let mut inds = Vec::with_capacity((seg * total_rings * 6) as usize);
            for ir in 0..=total_rings {
                let (phi, cz) = if ir <= hemi_rings {
                    let t = ir as f32 / hemi_rings as f32;
                    (t * std::f32::consts::FRAC_PI_2, half_l)
                } else {
                    let t = (ir - hemi_rings - 1) as f32 / hemi_rings as f32;
                    (
                        std::f32::consts::FRAC_PI_2 + t * std::f32::consts::FRAC_PI_2,
                        -half_l,
                    )
                };
                let (sp, cp) = phi.sin_cos();
                let v = ir as f32 / total_rings as f32;
                for ix in 0..=seg {
                    let u = ix as f32 / seg as f32;
                    let (st, ct) = (u * std::f32::consts::TAU).sin_cos();
                    let nx = sp * ct;
                    let ny = sp * st;
                    let nz = cp;
                    verts.push(RteTileVertex::new(
                        [nx * r, ny * r, cz + nz * r + z_shift],
                        [nx, ny, nz],
                        [u, v],
                    ));
                }
            }
            let stride = seg + 1;
            for ir in 0..total_rings {
                for ix in 0..seg {
                    let i00 = ir * stride + ix;
                    let i10 = i00 + 1;
                    let i01 = (ir + 1) * stride + ix;
                    let i11 = i01 + 1;
                    inds.extend_from_slice(&[i00, i01, i11, i00, i11, i10]);
                }
            }
            finalize_mesh_entry_with_shape(
                id,
                revision,
                verts,
                inds,
                0.0,
                AnalyticalShape::Capsule {
                    radius: r as f64,
                    z_a: (-half_l + z_shift) as f64,
                    z_b: (half_l + z_shift) as f64,
                },
            )
        }
        EarthGeometry::BeaconPin { height_m, radius_m } => build_beacon_pin_mesh(
            id,
            revision,
            height_m.max(0.1) as f32,
            radius_m.max(0.05) as f32,
        ),
        EarthGeometry::Polyline { points, radius_m } => build_polyline_world_mesh(
            id,
            revision,
            points,
            *radius_m,
            true,
            SurfaceMorphParams::default(),
            &|_, _| 0.0,
        ),
        EarthGeometry::ExtrudedPolygon {
            footprint_enu_m,
            height_m,
        } => build_extruded_polygon_mesh(id, revision, footprint_enu_m, height_m.max(0.01) as f32),
        EarthGeometry::CustomMesh { vertices, indices } => {
            let verts = vertices
                .iter()
                .map(|v| RteTileVertex::new(v.position, v.normal, v.uv))
                .collect();
            finalize_mesh_entry(id, revision, verts, indices.clone(), 0.0)
        }
        EarthGeometry::Glb {
            bytes,
            unit_scale_m,
            anchor,
        } => {
            let parsed = match crate::gltf::parse_glb_mesh(bytes) {
                Ok(mesh) => mesh,
                Err(err) => {
                    eprintln!("[strata-earth] warning: failed to parse EarthGeometry::Glb ({err}); using fallback placeholder triangle");
                    crate::gltf::WeatherMesh {
                        positions: vec![[0.0, 0.0, 0.5], [-0.5, -0.5, -0.5], [0.5, -0.5, -0.5]],
                        normals: vec![[0.0, 0.0, 1.0]; 3],
                        uvs: vec![[0.5, 1.0], [0.0, 0.0], [1.0, 0.0]],
                        indices: vec![0, 1, 2],
                        ..Default::default()
                    }
                }
            };
            build_glb_mesh_entry(id, revision, parsed, *unit_scale_m, *anchor)
        }
        EarthGeometry::Stl {
            bytes,
            unit_scale_m,
            anchor,
        } => {
            let parsed = crate::mesh_io::parse_stl_mesh(bytes).unwrap_or_else(|_| {
                crate::gltf::WeatherMesh {
                    positions: vec![[0.0, 0.0, 0.5], [-0.5, -0.5, -0.5], [0.5, -0.5, -0.5]],
                    normals: vec![[0.0, 0.0, 1.0]; 3],
                    uvs: vec![[0.5, 1.0], [0.0, 0.0], [1.0, 0.0]],
                    indices: vec![0, 1, 2],
                    ..Default::default()
                }
            });
            build_glb_mesh_entry(id, revision, parsed, *unit_scale_m, *anchor)
        }
        EarthGeometry::Obj {
            source,
            y_up,
            unit_scale_m,
            anchor,
        } => {
            let parsed = crate::mesh_io::parse_obj_mesh(source, *y_up).unwrap_or_else(|_| {
                crate::gltf::WeatherMesh {
                    positions: vec![[0.0, 0.0, 0.5], [-0.5, -0.5, -0.5], [0.5, -0.5, -0.5]],
                    normals: vec![[0.0, 0.0, 1.0]; 3],
                    uvs: vec![[0.5, 1.0], [0.0, 0.0], [1.0, 0.0]],
                    indices: vec![0, 1, 2],
                    ..Default::default()
                }
            });
            build_glb_mesh_entry(id, revision, parsed, *unit_scale_m, *anchor)
        }
    }
}

fn build_frustum_mesh(
    id: u64,
    revision: u64,
    r_top: f32,
    r_bot: f32,
    height: f32,
    seg: u32,
    anchor: ObjectAnchor,
) -> CompiledMeshEntry {
    let (z0, z1) = match anchor {
        ObjectAnchor::Center => (-height * 0.5, height * 0.5),
        ObjectAnchor::Base => (0.0, height),
        ObjectAnchor::Waterline(w) => (-w, height - w),
    };
    let mut verts = Vec::new();
    let mut inds = Vec::new();
    let slope_z = (r_bot - r_top) / height.max(1e-5);

    let side_base = 0u32;
    for ix in 0..=seg {
        let u = ix as f32 / seg as f32;
        let (st, ct) = (u * std::f32::consts::TAU).sin_cos();
        let n_len = (1.0 + slope_z * slope_z).sqrt();
        let n = [ct / n_len, st / n_len, slope_z / n_len];
        verts.push(RteTileVertex::new(
            [ct * r_bot, st * r_bot, z0],
            n,
            [u, 0.0],
        ));
        verts.push(RteTileVertex::new(
            [ct * r_top, st * r_top, z1],
            n,
            [u, 1.0],
        ));
    }
    for ix in 0..seg {
        let b0 = side_base + ix * 2;
        let t0 = b0 + 1;
        let b1 = b0 + 2;
        let t1 = b0 + 3;
        inds.extend_from_slice(&[b0, b1, t1, b0, t1, t0]);
    }

    if r_top > 1e-5 {
        let center_idx = verts.len() as u32;
        verts.push(RteTileVertex::new(
            [0.0, 0.0, z1],
            [0.0, 0.0, 1.0],
            [0.5, 0.5],
        ));
        for ix in 0..=seg {
            let (st, ct) = ((ix as f32 / seg as f32) * std::f32::consts::TAU).sin_cos();
            verts.push(RteTileVertex::new(
                [ct * r_top, st * r_top, z1],
                [0.0, 0.0, 1.0],
                [0.5 + 0.5 * ct, 0.5 + 0.5 * st],
            ));
        }
        for ix in 0..seg {
            inds.extend_from_slice(&[center_idx, center_idx + 1 + ix, center_idx + 2 + ix]);
        }
    }

    if r_bot > 1e-5 {
        let center_idx = verts.len() as u32;
        verts.push(RteTileVertex::new(
            [0.0, 0.0, z0],
            [0.0, 0.0, -1.0],
            [0.5, 0.5],
        ));
        for ix in 0..=seg {
            let (st, ct) = ((ix as f32 / seg as f32) * std::f32::consts::TAU).sin_cos();
            verts.push(RteTileVertex::new(
                [ct * r_bot, st * r_bot, z0],
                [0.0, 0.0, -1.0],
                [0.5 + 0.5 * ct, 0.5 + 0.5 * st],
            ));
        }
        for ix in 0..seg {
            inds.extend_from_slice(&[center_idx, center_idx + 2 + ix, center_idx + 1 + ix]);
        }
    }

    finalize_mesh_entry_with_shape(
        id,
        revision,
        verts,
        inds,
        0.0,
        AnalyticalShape::Cylinder {
            radius_top: r_top as f64,
            radius_bottom: r_bot as f64,
            z_min: z0 as f64,
            z_max: z1 as f64,
        },
    )
}

/// Builds a precision 3D surveyor beacon pin whose tip touches `(0, 0, 0)` and rises to `height`.
/// Includes a bright collar band (`uv.y = 1.0`) for crisp legibility against both bright snow and dark ocean.
fn build_beacon_pin_mesh(id: u64, revision: u64, height: f32, radius: f32) -> CompiledMeshEntry {
    let seg = 20u32;
    // Profile rings `(z_frac, r_frac, accent_v)` from sharp ground tip `(0.0)` up to crown `(1.0)`:
    let profile: &[(f32, f32, f32)] = &[
        (0.00, 0.00, 0.0),
        (0.42, 0.34, 0.0),
        (0.56, 0.72, 0.0),
        (0.63, 0.88, 1.0), // crisp white surveyor ring
        (0.71, 0.98, 1.0), // crisp white surveyor ring
        (0.78, 1.00, 0.0),
        (0.88, 0.86, 0.0),
        (0.95, 0.54, 0.25),
        (1.00, 0.00, 0.45),
    ];

    let rings = profile.len();
    let mut verts = Vec::with_capacity(rings * (seg as usize + 1));
    let mut inds = Vec::with_capacity((rings - 1) * seg as usize * 6);

    for (ir, &(zf, rf, accent_v)) in profile.iter().enumerate() {
        let z = zf * height;
        let r = rf * radius;
        let prev = profile[ir.saturating_sub(1)];
        let next = profile[(ir + 1).min(rings - 1)];
        let dz = ((next.0 - prev.0) * height).max(1e-4);
        let dr = (prev.1 - next.1) * radius;
        let n_len = (dz * dz + dr * dr).sqrt().max(1e-5);
        let nr = dz / n_len;
        let nz = dr / n_len;

        for ix in 0..=seg {
            let u = ix as f32 / seg as f32;
            let (st, ct) = (u * std::f32::consts::TAU).sin_cos();
            let normal = if ir + 1 == rings {
                [0.0, 0.0, 1.0]
            } else {
                [ct * nr, st * nr, nz]
            };
            verts.push(RteTileVertex::new(
                [ct * r, st * r, z],
                normal,
                [u, accent_v],
            ));
        }
    }

    let stride = seg + 1;
    for ir in 0..(rings as u32 - 1) {
        for ix in 0..seg {
            let i00 = ir * stride + ix;
            let i10 = i00 + 1;
            let i01 = (ir + 1) * stride + ix;
            let i11 = i01 + 1;
            inds.extend_from_slice(&[i00, i10, i11, i00, i11, i01]);
        }
    }

    finalize_mesh_entry(id, revision, verts, inds, 0.88)
}

fn build_extruded_polygon_mesh(
    id: u64,
    revision: u64,
    footprint: &[[f64; 2]],
    height: f32,
) -> CompiledMeshEntry {
    if footprint.len() < 3 {
        return finalize_mesh_entry(id, revision, Vec::new(), Vec::new(), 0.0);
    }
    let pts: Vec<[f32; 2]> = footprint
        .iter()
        .map(|p| [p[0] as f32, p[1] as f32])
        .collect();

    // Ensure counter-clockwise winding in XY.
    let mut signed_area2 = 0.0f32;
    for i in 0..pts.len() {
        let a = pts[i];
        let b = pts[(i + 1) % pts.len()];
        signed_area2 += a[0] * b[1] - b[0] * a[1];
    }
    let ccw_pts: Vec<[f32; 2]> = if signed_area2 >= 0.0 {
        pts
    } else {
        pts.into_iter().rev().collect()
    };

    let mut verts = Vec::new();
    let mut inds = Vec::new();

    // Perimeter walls
    for i in 0..ccw_pts.len() {
        let a = ccw_pts[i];
        let b = ccw_pts[(i + 1) % ccw_pts.len()];
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let len = (dx * dx + dy * dy).sqrt().max(1e-5);
        let n = [dy / len, -dx / len, 0.0];
        let base = verts.len() as u32;
        verts.push(RteTileVertex::new([a[0], a[1], 0.0], n, [0.0, 0.0]));
        verts.push(RteTileVertex::new([b[0], b[1], 0.0], n, [1.0, 0.0]));
        verts.push(RteTileVertex::new([b[0], b[1], height], n, [1.0, 1.0]));
        verts.push(RteTileVertex::new([a[0], a[1], height], n, [0.0, 1.0]));
        inds.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    // Ear-clipping triangulation for roof (+Z) and floor (-Z)
    let roof_base = verts.len() as u32;
    for p in &ccw_pts {
        verts.push(RteTileVertex::new(
            [p[0], p[1], height],
            [0.0, 0.0, 1.0],
            [0.0, 0.0],
        ));
    }
    let floor_base = verts.len() as u32;
    for p in &ccw_pts {
        verts.push(RteTileVertex::new(
            [p[0], p[1], 0.0],
            [0.0, 0.0, -1.0],
            [0.0, 0.0],
        ));
    }

    let mut rem: Vec<usize> = (0..ccw_pts.len()).collect();
    let mut guard = 0usize;
    while rem.len() >= 3 && guard < ccw_pts.len() * ccw_pts.len() + 8 {
        guard += 1;
        let mut clipped = false;
        for ri in 0..rem.len() {
            let i_prev = rem[(ri + rem.len() - 1) % rem.len()];
            let i_curr = rem[ri];
            let i_next = rem[(ri + 1) % rem.len()];
            let a = ccw_pts[i_prev];
            let b = ccw_pts[i_curr];
            let c = ccw_pts[i_next];
            let cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
            if cross <= 1e-6 {
                continue;
            }
            let any_inside = rem.iter().any(|&k| {
                k != i_prev && k != i_curr && k != i_next && point_in_tri_2d(ccw_pts[k], a, b, c)
            });
            if !any_inside {
                inds.extend_from_slice(&[
                    roof_base + i_prev as u32,
                    roof_base + i_curr as u32,
                    roof_base + i_next as u32,
                ]);
                inds.extend_from_slice(&[
                    floor_base + i_prev as u32,
                    floor_base + i_next as u32,
                    floor_base + i_curr as u32,
                ]);
                rem.remove(ri);
                clipped = true;
                break;
            }
        }
        if !clipped {
            let i0 = rem[0] as u32;
            for k in 1..(rem.len() - 1) {
                let i1 = rem[k] as u32;
                let i2 = rem[k + 1] as u32;
                inds.extend_from_slice(&[roof_base + i0, roof_base + i1, roof_base + i2]);
                inds.extend_from_slice(&[floor_base + i0, floor_base + i2, floor_base + i1]);
            }
            break;
        }
    }

    finalize_mesh_entry(id, revision, verts, inds, 0.0)
}

#[inline]
fn point_in_tri_2d(p: [f32; 2], a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> bool {
    let e0 = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
    let e1 = (c[0] - b[0]) * (p[1] - b[1]) - (c[1] - b[1]) * (p[0] - b[0]);
    let e2 = (a[0] - c[0]) * (p[1] - c[1]) - (a[1] - c[1]) * (p[0] - c[0]);
    e0 >= -1e-5 && e1 >= -1e-5 && e2 >= -1e-5
}

fn build_polyline_world_mesh(
    id: u64,
    revision: u64,
    points: &[GeoPosition],
    radius_m: f64,
    elevation_enabled: bool,
    morph: SurfaceMorphParams,
    dem_sampler: &dyn Fn(f64, f64) -> f64,
) -> CompiledMeshEntry {
    if points.len() < 2 {
        return finalize_mesh_entry(id, revision, Vec::new(), Vec::new(), 0.0);
    }
    let flat_t = morph.flat_blend.clamp(0.0, 1.0);
    let map_2d = morph.map_2d_morph.clamp(0.0, 1.0);

    let resolve_height = |gp: &GeoPosition| -> f64 {
        let terr = match gp.altitude_mode {
            AltitudeMode::Terrain if elevation_enabled => dem_sampler(gp.lat_deg, gp.lon_deg),
            _ => 0.0,
        };
        gp.resolve_height_m(elevation_enabled, terr)
    };

    let p0 = points[0];
    let h0 = resolve_height(&p0);
    let frame0 = LocalFrame::at(p0.lat_deg, p0.lon_deg);
    let ecef0 = geodetic_to_ecef(Geodetic::new(p0.lat_deg, p0.lon_deg, h0));
    let cos_p0 = p0.lat_deg.to_radians().cos().abs().max(0.25);
    let cos_scale_0 = cos_p0 + (1.0 - cos_p0) * map_2d;

    // Express every waypoint in `p0`'s focus-independent local ENU / flat frame `(east_m, north_m, up_m)`.
    // `compute_object_transform` rotates & scales `[col0, col1, col2]` into world space and applies
    // 2D periodic east-wrapping and altitude lift to `anchor_dvec` in lockstep.
    let resolve_local_pt = |gp: &GeoPosition| -> (DVec3, DVec3) {
        let h = resolve_height(gp);
        let ecef = geodetic_to_ecef(Geodetic::new(gp.lat_deg, gp.lon_deg, h));
        let rel_ecef = ecef.sub(ecef0);
        let curved_local = DVec3::new(
            rel_ecef.dot(frame0.east),
            rel_ecef.dot(frame0.north),
            rel_ecef.dot(frame0.up),
        );
        let curved_frame = LocalFrame::at(gp.lat_deg, gp.lon_deg);
        let curved_up_local = DVec3::new(
            curved_frame.up.dot(frame0.east),
            curved_frame.up.dot(frame0.north),
            curved_frame.up.dot(frame0.up),
        );

        let dlon_deg = wrap_longitude(gp.lon_deg - p0.lon_deg);
        let dlat_deg = gp.lat_deg - p0.lat_deg;
        let flat_east = dlon_deg.to_radians() * wgs84::A * cos_scale_0;
        let flat_north = dlat_deg.to_radians() * wgs84::A;
        let rel_lift_2d = (h.max(0.0) - h0.max(0.0)) * 0.02 * map_2d;
        let flat_up = (h - h0) * (1.0 - map_2d) + rel_lift_2d;

        let local_pos = DVec3::new(
            curved_local.x + (flat_east - curved_local.x) * flat_t,
            curved_local.y + (flat_north - curved_local.y) * flat_t,
            curved_local.z + (flat_up - curved_local.z) * flat_t,
        );
        let local_up = DVec3::new(
            curved_up_local.x * (1.0 - flat_t),
            curved_up_local.y * (1.0 - flat_t),
            curved_up_local.z + (1.0 - curved_up_local.z) * flat_t,
        )
        .normalize();
        (local_pos, local_up)
    };

    let r = radius_m.max(0.05);
    let sides = 8usize;
    let mut verts = Vec::with_capacity(points.len() * sides);
    let mut inds = Vec::with_capacity((points.len() - 1) * sides * 6);

    let local_pts: Vec<(DVec3, DVec3)> = points.iter().map(resolve_local_pt).collect();

    for (i, &(pt, up_vec)) in local_pts.iter().enumerate() {
        let tangent = if i == 0 {
            local_pts[1].0.sub(pt)
        } else if i + 1 == local_pts.len() {
            pt.sub(local_pts[i - 1].0)
        } else {
            local_pts[i + 1].0.sub(local_pts[i - 1].0)
        };
        let t_dir = if tangent.length() > 1e-6 {
            tangent.normalize()
        } else {
            DVec3::new(0.0, 1.0, 0.0)
        };
        let side_a_raw = t_dir.cross(up_vec);
        let side_a = if side_a_raw.length() > 1e-6 {
            side_a_raw.normalize()
        } else {
            DVec3::new(1.0, 0.0, 0.0)
        };
        let side_b = side_a.cross(t_dir).normalize();

        for s in 0..sides {
            let u = s as f32 / sides as f32;
            let (sn, cs) = (u * std::f32::consts::TAU).sin_cos();
            let n = side_a.scale(cs as f64).add(side_b.scale(sn as f64));
            let pos = pt.add(n.scale(r));
            verts.push(RteTileVertex::new(
                [pos.x as f32, pos.y as f32, pos.z as f32],
                [n.x as f32, n.y as f32, n.z as f32],
                [u, i as f32 / (local_pts.len() - 1) as f32],
            ));
        }
    }

    let stride = sides as u32;
    for i in 0..(local_pts.len() as u32 - 1) {
        for s in 0..stride {
            let s_next = (s + 1) % stride;
            let i00 = i * stride + s;
            let i10 = i * stride + s_next;
            let i01 = (i + 1) * stride + s;
            let i11 = (i + 1) * stride + s_next;
            inds.extend_from_slice(&[i00, i10, i11, i00, i11, i01]);
        }
    }

    finalize_mesh_entry(id, revision, verts, inds, 0.0)
}

fn entity_is_screen_sized(e: &SceneEntity) -> bool {
    if e.min_pixel_size > 0.0 {
        return true;
    }
    match &e.kind {
        EntityKind::Polyline(p) => !matches!(p.width, PolylineWidth::WorldMeters(_)),
        EntityKind::Marker(m) => m.size_px > 0.0,
        EntityKind::Overlay(GeoOverlayPrimitive::SelectionRing {
            screen_thickness_px,
            ..
        }) => *screen_thickness_px > 0.0,
        EntityKind::Overlay(GeoOverlayPrimitive::BoundingBoxHighlight {
            line_thickness_px,
            ..
        }) => *line_thickness_px > 0.0,
        EntityKind::Overlay(GeoOverlayPrimitive::TransformGizmo { size_px, .. }) => *size_px > 0.0,
        _ => false,
    }
}

#[inline]
fn mat3_f64_to_f32(cols: [[f64; 3]; 3]) -> [[f32; 3]; 3] {
    [
        [cols[0][0] as f32, cols[0][1] as f32, cols[0][2] as f32],
        [cols[1][0] as f32, cols[1][1] as f32, cols[1][2] as f32],
        [cols[2][0] as f32, cols[2][1] as f32, cols[2][2] as f32],
    ]
}

#[inline]
fn scale_mat3_cols(cols: [[f64; 3]; 3], sx: f64, sy: f64, sz: f64) -> [[f64; 3]; 3] {
    [
        [cols[0][0] * sx, cols[0][1] * sx, cols[0][2] * sx],
        [cols[1][0] * sy, cols[1][1] * sy, cols[1][2] * sy],
        [cols[2][0] * sz, cols[2][1] * sz, cols[2][2] * sz],
    ]
}

#[inline]
fn max_col_scale(cols: [[f64; 3]; 3]) -> f64 {
    let l0 = (cols[0][0] * cols[0][0] + cols[0][1] * cols[0][1] + cols[0][2] * cols[0][2]).sqrt();
    let l1 = (cols[1][0] * cols[1][0] + cols[1][1] * cols[1][1] + cols[1][2] * cols[1][2]).sqrt();
    let l2 = (cols[2][0] * cols[2][0] + cols[2][1] * cols[2][1] + cols[2][2] * cols[2][2]).sqrt();
    l0.max(l1).max(l2).max(1e-6)
}

#[allow(clippy::too_many_arguments)]
fn apply_entity_pixel_scale(
    anchor_ecef: [f64; 3],
    model_cols: [[f64; 3]; 3],
    local_radius_m: f64,
    min_pixel_size: f32,
    camera_eye_ecef: DVec3,
    viewport_h: f64,
    fov_y_deg: f64,
    map_2d: f64,
    flatten_2d_strict: bool,
) -> ([[f64; 3]; 3], f64) {
    let max_s = max_col_scale(model_cols);
    let phys_r = (local_radius_m * max_s).max(0.05);
    let mut boost = 1.0_f64;
    if min_pixel_size > 0.0 && viewport_h > 1.0 {
        let dist_m = DVec3::new(anchor_ecef[0], anchor_ecef[1], anchor_ecef[2])
            .sub(camera_eye_ecef)
            .length()
            .max(0.05);
        let mpp = (2.0 * dist_m * (fov_y_deg.to_radians() * 0.5).tan()) / viewport_h.max(1.0);
        let min_diam = (min_pixel_size as f64) * mpp;
        let phys_diam = (phys_r * 2.0).max(1e-4);
        if min_diam > phys_diam {
            boost = min_diam / phys_diam;
        }
    }
    let sz_factor = if flatten_2d_strict {
        1.0 - 0.98 * map_2d
    } else {
        1.0 - 0.72 * map_2d
    };
    let cols = scale_mat3_cols(model_cols, boost, boost, boost * sz_factor);
    (cols, phys_r * boost)
}

fn compute_marker_world_scale(
    marker: &GeoMarker,
    anchor_ecef: [f64; 3],
    local_radius_m: f64,
    camera_eye_ecef: DVec3,
    viewport_h: f64,
    fov_y_deg: f64,
) -> f64 {
    if marker.size_px <= 0.0 || viewport_h <= 1.0 {
        return 1.0;
    }
    let dist_m = DVec3::new(anchor_ecef[0], anchor_ecef[1], anchor_ecef[2])
        .sub(camera_eye_ecef)
        .length()
        .max(0.05);
    let mpp = (2.0 * dist_m * (fov_y_deg.to_radians() * 0.5).tan()) / viewport_h.max(1.0);
    let target_diam_m =
        ((marker.size_px as f64) * mpp).clamp(marker.min_world_m, marker.max_world_m);
    let base_diam_m = (local_radius_m * 2.0).max(1e-3);
    (target_diam_m / base_diam_m).max(1e-4)
}

fn resolve_assembly_part_world(
    root_tf: &ResolvedEntityWorldTransform,
    parts: &[EntityPart],
    target_part_id: PartId,
) -> Option<ResolvedEntityWorldTransform> {
    let mut chain = Vec::with_capacity(8);
    let mut cur = Some(target_part_id);
    let limit = parts.len().max(1);
    while let Some(pid) = cur {
        if chain.len() > limit {
            return None;
        }
        let part = parts.iter().find(|p| p.id == pid)?;
        chain.push(part);
        cur = part.parent_part;
    }
    chain.reverse();

    let mut anchor = DVec3::new(
        root_tf.anchor_ecef[0],
        root_tf.anchor_ecef[1],
        root_tf.anchor_ecef[2],
    );
    let mut cols = root_tf.model_cols;
    let mut eff_vis = root_tf.effective_visible;
    let mut eff_pick = root_tf.effective_pickable;
    let frame = LocalFrame::at(root_tf.geodetic.lat_deg, root_tf.geodetic.lon_deg);
    let mut geo = root_tf.geodetic;

    for part in chain {
        eff_vis = eff_vis && part.visible;
        eff_pick = eff_pick && part.pickable;
        let off_world = mat3_transform_vec(cols, part.local_offset_m);
        anchor = anchor.add(off_world);
        geo = resolve_relative_geodetic(geo, cols, frame, part.local_offset_m);
        let local_rs = local_rot_scale_mat3(part.local_rotation, part.local_scale);
        cols = mat3_mul(cols, local_rs);
    }

    Some(ResolvedEntityWorldTransform {
        entity_id: root_tf.entity_id,
        part_id: Some(target_part_id),
        geodetic: geo,
        terrain_elevation_m: root_tf.terrain_elevation_m,
        anchor_ecef: [anchor.x, anchor.y, anchor.z],
        model_cols: cols,
        effective_visible: eff_vis,
        effective_pickable: eff_pick,
        effective_layer_mask: root_tf.effective_layer_mask,
    })
}

#[allow(clippy::too_many_arguments)]
fn pbr_to_retained_instance(
    mesh_id: u64,
    anchor_ecef: [f64; 3],
    model_cols: [[f64; 3]; 3],
    mat: &PbrMaterial,
    accent_mix: f32,
    cast_shadows: bool,
    receive_shadows: bool,
) -> RetainedGeoInstance {
    let base_color = [
        mat.base_color.r(),
        mat.base_color.g(),
        mat.base_color.b(),
        mat.base_color.a(),
    ];
    let emissive_rgb = mat.emissive_rgb_hdr();
    RetainedGeoInstance {
        mesh_id,
        anchor_ecef,
        model_cols: mat3_f64_to_f32(model_cols),
        base_color,
        emissive_rgb,
        roughness: mat.roughness,
        metalness: mat.metallic,
        unlit: mat.unlit,
        accent_mix,
        alpha_mode: mat.alpha_mode,
        alpha_cutoff: mat.alpha_cutoff,
        ao_strength: mat.ao_strength,
        normal_scale: mat.normal_scale,
        ior: mat.ior,
        specular_factor: mat.specular_factor,
        specular_color: mat.specular_color,
        albedo_texture: mat.albedo_texture.clone(),
        normal_texture: mat.normal_texture.clone(),
        metallic_roughness_texture: mat.metallic_roughness_texture.clone(),
        ao_texture: mat.ao_texture.clone(),
        emissive_texture: mat.emissive_texture.clone(),
        clearcoat: mat.clearcoat,
        clearcoat_roughness: mat.clearcoat_roughness,
        clearcoat_normal_scale: mat.clearcoat_normal_scale,
        clearcoat_texture: mat.clearcoat_texture.clone(),
        anisotropy: mat.anisotropy,
        anisotropy_rotation_rad: mat.anisotropy_rotation_rad,
        anisotropy_texture: mat.anisotropy_texture.clone(),
        sheen_color: mat.sheen_color,
        sheen_roughness: mat.sheen_roughness,
        sheen_texture: mat.sheen_texture.clone(),
        transmission: mat.transmission,
        thickness: mat.thickness,
        attenuation_color: mat.attenuation_color,
        attenuation_distance: mat.attenuation_distance,
        transmission_texture: mat.transmission_texture.clone(),
        subsurface: mat.subsurface,
        subsurface_color: mat.subsurface_color,
        subsurface_radius: mat.subsurface_radius,
        iridescence: mat.iridescence,
        iridescence_ior: mat.iridescence_ior,
        iridescence_thickness_nm: mat.iridescence_thickness_nm,
        height_scale: mat.height_scale,
        height_texture: mat.height_texture.clone(),
        uv_offset: mat.uv_offset,
        uv_scale: mat.uv_scale,
        uv_rotation_rad: mat.uv_rotation_rad,
        wireframe: mat.wireframe,
        double_sided: mat.double_sided,
        cast_shadows,
        receive_shadows,
    }
}

fn compute_morph_compile_sig(morph: SurfaceMorphParams) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut mix = |v: u64| {
        h ^= v;
        h = h.wrapping_mul(0x100_0000_01b3);
    };
    mix(morph.flat_blend.to_bits());
    mix(morph.map_2d_morph.to_bits());
    mix((morph.focus.lat_deg * 1e4).round() as i64 as u64);
    mix((morph.focus.lon_deg * 1e4).round() as i64 as u64);
    mix(morph.projection as u64);
    h
}

fn hash_entity_polyline(
    world_pts: &[(DVec3, Geodetic, LocalFrame)],
    radius_m: f64,
    is_canon_2d: bool,
) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ u64::from(is_canon_2d);
    let r_q = (radius_m * 100.0).round() as u64;
    h = h.wrapping_mul(0x100_0000_01b3) ^ r_q;
    h = h.wrapping_mul(0x100_0000_01b3) ^ (world_pts.len() as u64);
    for (p, _, _) in world_pts {
        h = h.wrapping_mul(0x100_0000_01b3) ^ ((p.x * 10.0).round() as i64 as u64);
        h = h.wrapping_mul(0x100_0000_01b3) ^ ((p.y * 10.0).round() as i64 as u64);
        h = h.wrapping_mul(0x100_0000_01b3) ^ ((p.z * 10.0).round() as i64 as u64);
    }
    h
}

/// Builds a world-aligned polyline mesh (flat ribbon strip in 2D, smooth 8-sided tube in 2.5D/3D)
/// anchored at `world_pts[0].0`.
fn build_entity_polyline_mesh(
    id: u64,
    revision: u64,
    world_pts: &[(DVec3, Geodetic, LocalFrame)],
    radius_m: f64,
    is_canon_2d: bool,
) -> CompiledMeshEntry {
    if world_pts.len() < 2 {
        return finalize_mesh_entry(id, revision, Vec::new(), Vec::new(), 0.0);
    }
    let anchor = world_pts[0].0;
    let r = radius_m.max(0.005);

    if is_canon_2d {
        // Flat ground-flush ribbon strip on the 2D plane (zero parallax offset).
        let mut verts = Vec::with_capacity(world_pts.len() * 2);
        let mut inds = Vec::with_capacity((world_pts.len() - 1) * 6);
        for (i, &(pt, _, frame)) in world_pts.iter().enumerate() {
            let tangent = if i == 0 {
                world_pts[1].0.sub(pt)
            } else if i + 1 == world_pts.len() {
                pt.sub(world_pts[i - 1].0)
            } else {
                world_pts[i + 1].0.sub(world_pts[i - 1].0)
            };
            let t_dir = if tangent.length() > 1e-6 {
                tangent.normalize()
            } else {
                frame.north
            };
            let side_raw = t_dir.cross(frame.up);
            let side = if side_raw.length() > 1e-6 {
                side_raw.normalize()
            } else {
                frame.east
            };
            let rel = pt.sub(anchor);
            let left = rel.sub(side.scale(r));
            let right = rel.add(side.scale(r));
            let v_uv = i as f32 / (world_pts.len() - 1) as f32;
            let n = [frame.up.x as f32, frame.up.y as f32, frame.up.z as f32];
            verts.push(RteTileVertex::new(
                [left.x as f32, left.y as f32, left.z as f32],
                n,
                [0.0, v_uv],
            ));
            verts.push(RteTileVertex::new(
                [right.x as f32, right.y as f32, right.z as f32],
                n,
                [1.0, v_uv],
            ));
        }
        for i in 0..(world_pts.len() as u32 - 1) {
            let i0 = i * 2;
            inds.extend_from_slice(&[i0, i0 + 1, i0 + 3, i0, i0 + 3, i0 + 2]);
        }
        return finalize_mesh_entry(id, revision, verts, inds, 0.0);
    }

    let sides = 8usize;
    let mut verts = Vec::with_capacity(world_pts.len() * sides);
    let mut inds = Vec::with_capacity((world_pts.len() - 1) * sides * 6);
    for (i, &(pt, _, frame)) in world_pts.iter().enumerate() {
        let tangent = if i == 0 {
            world_pts[1].0.sub(pt)
        } else if i + 1 == world_pts.len() {
            pt.sub(world_pts[i - 1].0)
        } else {
            world_pts[i + 1].0.sub(world_pts[i - 1].0)
        };
        let t_dir = if tangent.length() > 1e-6 {
            tangent.normalize()
        } else {
            frame.north
        };
        let side_a_raw = t_dir.cross(frame.up);
        let side_a = if side_a_raw.length() > 1e-6 {
            side_a_raw.normalize()
        } else {
            frame.east
        };
        let side_b = side_a.cross(t_dir).normalize();
        let rel = pt.sub(anchor);
        let v_uv = i as f32 / (world_pts.len() - 1) as f32;
        for s in 0..sides {
            let u = s as f32 / sides as f32;
            let (sn, cs) = (u * std::f32::consts::TAU).sin_cos();
            let n = side_a.scale(cs as f64).add(side_b.scale(sn as f64));
            let pos = rel.add(n.scale(r));
            verts.push(RteTileVertex::new(
                [pos.x as f32, pos.y as f32, pos.z as f32],
                [n.x as f32, n.y as f32, n.z as f32],
                [u, v_uv],
            ));
        }
    }
    let stride = sides as u32;
    for i in 0..(world_pts.len() as u32 - 1) {
        for s in 0..stride {
            let sn = (s + 1) % stride;
            let i00 = i * stride + s;
            let i10 = i * stride + sn;
            let i01 = (i + 1) * stride + s;
            let i11 = (i + 1) * stride + sn;
            inds.extend_from_slice(&[i00, i10, i11, i00, i11, i01]);
        }
    }
    finalize_mesh_entry(id, revision, verts, inds, 0.0)
}

fn build_flat_disc_mesh(id: u64, revision: u64, radius: f32, seg: u32) -> CompiledMeshEntry {
    let seg = seg.max(8);
    let r = radius.max(0.01);
    let mut verts = Vec::with_capacity((seg + 2) as usize);
    let mut inds = Vec::with_capacity((seg * 3) as usize);
    verts.push(RteTileVertex::new(
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.5, 0.5],
    ));
    for i in 0..=seg {
        let a = (i as f32 / seg as f32) * std::f32::consts::TAU;
        let (sa, ca) = a.sin_cos();
        verts.push(RteTileVertex::new(
            [ca * r, sa * r, 0.0],
            [0.0, 0.0, 1.0],
            [0.5 + 0.5 * ca, 0.5 + 0.5 * sa],
        ));
    }
    for i in 0..seg {
        inds.extend_from_slice(&[0, 1 + i, 2 + i]);
    }
    finalize_mesh_entry(id, revision, verts, inds, 0.0)
}

fn build_diamond_mesh(id: u64, revision: u64, size: f32) -> CompiledMeshEntry {
    let r = (size * 0.5).max(0.01);
    let h = size.max(0.02);
    let mid = h * 0.5;
    let ring = [[r, 0.0, mid], [0.0, r, mid], [-r, 0.0, mid], [0.0, -r, mid]];
    let bot = [0.0, 0.0, 0.0];
    let top = [0.0, 0.0, h];
    let mut verts = Vec::with_capacity(24);
    let mut inds = Vec::with_capacity(24);
    let mut push_tri = |a: [f32; 3], b: [f32; 3], c: [f32; 3]| {
        let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let n_raw = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        let nl = (n_raw[0] * n_raw[0] + n_raw[1] * n_raw[1] + n_raw[2] * n_raw[2])
            .sqrt()
            .max(1e-6);
        let n = [n_raw[0] / nl, n_raw[1] / nl, n_raw[2] / nl];
        let base = verts.len() as u32;
        verts.push(RteTileVertex::new(a, n, [0.0, 0.0]));
        verts.push(RteTileVertex::new(b, n, [1.0, 0.0]));
        verts.push(RteTileVertex::new(c, n, [0.5, 1.0]));
        inds.extend_from_slice(&[base, base + 1, base + 2]);
    };
    for i in 0..4 {
        let p0 = ring[i];
        let p1 = ring[(i + 1) % 4];
        push_tri(p0, p1, top);
        push_tri(p1, p0, bot);
    }
    finalize_mesh_entry(id, revision, verts, inds, 0.0)
}

fn build_selection_ring_mesh(
    id: u64,
    revision: u64,
    inner_r: f32,
    outer_r: f32,
    seg: u32,
) -> CompiledMeshEntry {
    let seg = seg.max(12);
    let ri = inner_r.max(0.01);
    let ro = outer_r.max(ri + 0.01);
    let mut verts = Vec::with_capacity(((seg + 1) * 2) as usize);
    let mut inds = Vec::with_capacity((seg * 6) as usize);
    for i in 0..=seg {
        let u = i as f32 / seg as f32;
        let (sa, ca) = (u * std::f32::consts::TAU).sin_cos();
        verts.push(RteTileVertex::new(
            [ca * ri, sa * ri, 0.0],
            [0.0, 0.0, 1.0],
            [u, 0.0],
        ));
        verts.push(RteTileVertex::new(
            [ca * ro, sa * ro, 0.0],
            [0.0, 0.0, 1.0],
            [u, 1.0],
        ));
    }
    for i in 0..seg {
        let b = i * 2;
        inds.extend_from_slice(&[b, b + 1, b + 3, b, b + 3, b + 2]);
    }
    finalize_mesh_entry(id, revision, verts, inds, 0.0)
}

fn append_beam_box(
    verts: &mut Vec<RteTileVertex>,
    inds: &mut Vec<u32>,
    a: [f32; 3],
    b: [f32; 3],
    half_thick: f32,
) {
    let dir = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
    if len < 1e-6 {
        return;
    }
    let d = [dir[0] / len, dir[1] / len, dir[2] / len];
    let up = if d[2].abs() < 0.9 {
        [0.0, 0.0, 1.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let s1_raw = [
        d[1] * up[2] - d[2] * up[1],
        d[2] * up[0] - d[0] * up[2],
        d[0] * up[1] - d[1] * up[0],
    ];
    let s1_l = (s1_raw[0] * s1_raw[0] + s1_raw[1] * s1_raw[1] + s1_raw[2] * s1_raw[2])
        .sqrt()
        .max(1e-6);
    let s1 = [
        s1_raw[0] / s1_l * half_thick,
        s1_raw[1] / s1_l * half_thick,
        s1_raw[2] / s1_l * half_thick,
    ];
    let s2 = [
        (d[1] * s1[2] - d[2] * s1[1]),
        (d[2] * s1[0] - d[0] * s1[2]),
        (d[0] * s1[1] - d[1] * s1[0]),
    ];
    let offsets = [
        [-s1[0] - s2[0], -s1[1] - s2[1], -s1[2] - s2[2]],
        [s1[0] - s2[0], s1[1] - s2[1], s1[2] - s2[2]],
        [s1[0] + s2[0], s1[1] + s2[1], s1[2] + s2[2]],
        [-s1[0] + s2[0], -s1[1] + s2[1], -s1[2] + s2[2]],
    ];
    let base = verts.len() as u32;
    for off in offsets {
        let n_l = (off[0] * off[0] + off[1] * off[1] + off[2] * off[2])
            .sqrt()
            .max(1e-6);
        let n = [off[0] / n_l, off[1] / n_l, off[2] / n_l];
        verts.push(RteTileVertex::new(
            [a[0] + off[0], a[1] + off[1], a[2] + off[2]],
            n,
            [0.0, 0.0],
        ));
    }
    for off in offsets {
        let n_l = (off[0] * off[0] + off[1] * off[1] + off[2] * off[2])
            .sqrt()
            .max(1e-6);
        let n = [off[0] / n_l, off[1] / n_l, off[2] / n_l];
        verts.push(RteTileVertex::new(
            [b[0] + off[0], b[1] + off[1], b[2] + off[2]],
            n,
            [1.0, 1.0],
        ));
    }
    for side in 0..4u32 {
        let next = (side + 1) % 4;
        inds.extend_from_slice(&[
            base + side,
            base + next,
            base + 4 + next,
            base + side,
            base + 4 + next,
            base + 4 + side,
        ]);
    }
}

fn build_bounding_box_beams_mesh(
    id: u64,
    revision: u64,
    half_extents_m: [f64; 3],
    thickness: f32,
) -> CompiledMeshEntry {
    let hx = half_extents_m[0].abs().max(0.01) as f32;
    let hy = half_extents_m[1].abs().max(0.01) as f32;
    let hz = half_extents_m[2].abs().max(0.01) as f32;
    let ht = (thickness * 0.5).max(0.005);
    let c = [
        [-hx, -hy, -hz],
        [hx, -hy, -hz],
        [hx, hy, -hz],
        [-hx, hy, -hz],
        [-hx, -hy, hz],
        [hx, -hy, hz],
        [hx, hy, hz],
        [-hx, hy, hz],
    ];
    let edges = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ];
    let mut verts = Vec::with_capacity(96);
    let mut inds = Vec::with_capacity(288);
    for (i0, i1) in edges {
        append_beam_box(&mut verts, &mut inds, c[i0], c[i1], ht);
    }
    finalize_mesh_entry(id, revision, verts, inds, 0.0)
}

fn map_axis_vec(axis: u8, v: [f32; 3]) -> [f32; 3] {
    match axis {
        0 => [v[2], v[0], v[1]], // +Z -> +X
        1 => [v[1], v[2], v[0]], // +Z -> +Y
        _ => v,                  // +Z -> +Z
    }
}

fn build_gizmo_translate_axis(id: u64, revision: u64, axis: u8) -> CompiledMeshEntry {
    let seg = 12u32;
    let shaft_r = 0.035f32;
    let shaft_h = 0.78f32;
    let head_r = 0.10f32;
    let head_h = 1.0f32;
    let mut verts = Vec::new();
    let mut inds = Vec::new();

    // Shaft cylinder along +Z (0 .. shaft_h), then remapped onto `axis`.
    let base_s = verts.len() as u32;
    for i in 0..=seg {
        let u = i as f32 / seg as f32;
        let (st, ct) = (u * std::f32::consts::TAU).sin_cos();
        let n = map_axis_vec(axis, [ct, st, 0.0]);
        verts.push(RteTileVertex::new(
            map_axis_vec(axis, [ct * shaft_r, st * shaft_r, 0.0]),
            n,
            [u, 0.0],
        ));
        verts.push(RteTileVertex::new(
            map_axis_vec(axis, [ct * shaft_r, st * shaft_r, shaft_h]),
            n,
            [u, 1.0],
        ));
    }
    for i in 0..seg {
        let b0 = base_s + i * 2;
        inds.extend_from_slice(&[b0, b0 + 2, b0 + 3, b0, b0 + 3, b0 + 1]);
    }

    // Arrowhead cone (shaft_h .. head_h)
    let base_c = verts.len() as u32;
    for i in 0..=seg {
        let u = i as f32 / seg as f32;
        let (st, ct) = (u * std::f32::consts::TAU).sin_cos();
        let n = map_axis_vec(axis, [ct * 0.92, st * 0.92, 0.39]);
        verts.push(RteTileVertex::new(
            map_axis_vec(axis, [ct * head_r, st * head_r, shaft_h]),
            n,
            [u, 0.0],
        ));
        verts.push(RteTileVertex::new(
            map_axis_vec(axis, [0.0, 0.0, head_h]),
            n,
            [u, 1.0],
        ));
    }
    for i in 0..seg {
        let b0 = base_c + i * 2;
        inds.extend_from_slice(&[b0, b0 + 2, b0 + 3, b0, b0 + 3, b0 + 1]);
    }
    finalize_mesh_entry(id, revision, verts, inds, 0.0)
}

fn build_gizmo_rotate_axis(id: u64, revision: u64, axis: u8) -> CompiledMeshEntry {
    let major_seg = 32u32;
    let minor_seg = 8u32;
    let major_r = 0.85f32;
    let minor_r = 0.032f32;
    let mut verts = Vec::with_capacity(((major_seg + 1) * (minor_seg + 1)) as usize);
    let mut inds = Vec::with_capacity((major_seg * minor_seg * 6) as usize);
    for i in 0..=major_seg {
        let u = i as f32 / major_seg as f32;
        let (su, cu) = (u * std::f32::consts::TAU).sin_cos();
        for j in 0..=minor_seg {
            let v = j as f32 / minor_seg as f32;
            let (sv, cv) = (v * std::f32::consts::TAU).sin_cos();
            let r = major_r + minor_r * cv;
            let p_z = [r * cu, r * su, minor_r * sv];
            let n_z = [cv * cu, cv * su, sv];
            verts.push(RteTileVertex::new(
                map_axis_vec(axis, p_z),
                map_axis_vec(axis, n_z),
                [u, v],
            ));
        }
    }
    let stride = minor_seg + 1;
    for i in 0..major_seg {
        for j in 0..minor_seg {
            let i00 = i * stride + j;
            let i10 = i00 + 1;
            let i01 = (i + 1) * stride + j;
            let i11 = i01 + 1;
            inds.extend_from_slice(&[i00, i01, i11, i00, i11, i10]);
        }
    }
    finalize_mesh_entry(id, revision, verts, inds, 0.0)
}

fn build_gizmo_scale_axis(id: u64, revision: u64, axis: u8) -> CompiledMeshEntry {
    let mut verts = Vec::new();
    let mut inds = Vec::new();
    let a = [0.0, 0.0, 0.0];
    let b = map_axis_vec(axis, [0.0, 0.0, 0.85]);
    append_beam_box(&mut verts, &mut inds, a, b, 0.032);
    // End cube handle
    let c0 = map_axis_vec(axis, [0.0, 0.0, 0.82]);
    let c1 = map_axis_vec(axis, [0.0, 0.0, 1.0]);
    append_beam_box(&mut verts, &mut inds, c0, c1, 0.09);
    finalize_mesh_entry(id, revision, verts, inds, 0.0)
}

#[cfg(test)]
mod quat_orientation_tests {
    use super::*;

    fn vec_approx_eq(a: [f64; 3], b: [f64; 3], eps: f64) -> bool {
        (a[0] - b[0]).abs() < eps && (a[1] - b[1]).abs() < eps && (a[2] - b[2]).abs() < eps
    }

    fn det3(c0: [f64; 3], c1: [f64; 3], c2: [f64; 3]) -> f64 {
        c0[0] * (c1[1] * c2[2] - c1[2] * c2[1]) - c1[0] * (c0[1] * c2[2] - c0[2] * c2[1])
            + c2[0] * (c0[1] * c1[2] - c0[2] * c1[1])
    }

    #[test]
    fn euler_to_quat_matches_local_basis_enu_across_angles() {
        let cases = [
            GeoOrientation::new(0.0, 0.0, 0.0),
            GeoOrientation::new(90.0, 0.0, 0.0),
            GeoOrientation::new(135.0, 25.0, -40.0),
            GeoOrientation::new(-45.0, -60.0, 120.0),
            GeoOrientation::new(270.0, 89.0, 15.0),
        ];
        for euler in cases {
            let (er, ef, eu) = euler.local_basis_enu();
            let q = euler.to_quat();
            let (qr, qf, qu) = quat_to_local_basis_enu(q);
            assert!(
                vec_approx_eq(er, qr, 1e-5)
                    && vec_approx_eq(ef, qf, 1e-5)
                    && vec_approx_eq(eu, qu, 1e-5),
                "Quaternion basis mismatch for {euler:?}: euler=({er:?},{ef:?},{eu:?}) quat=({qr:?},{qf:?},{qu:?})"
            );
            assert!((det3(qr, qf, qu) - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn set_orientation_quat_rotates_smoothly_through_vertical_pitch_without_gimbal_lock() {
        let mut world = EarthWorld::new();
        let pos = GeoPosition::new(37.7749, -122.4194, 500.0, AltitudeMode::SeaLevel);
        let id = world.spawn(EarthObject::new(
            pos,
            EarthGeometry::Box {
                width_m: 10.0,
                depth_m: 10.0,
                height_m: 10.0,
                anchor: ObjectAnchor::Center,
            },
        ));

        let morph = SurfaceMorphParams::default();
        let mut prev_fwd: Option<[f64; 3]> = None;
        for deg in [80.0_f32, 85.0, 90.0, 95.0, 100.0] {
            let half = (deg.to_radians()) * 0.5;
            // Pure pitch around local +X (East): passes smoothly straight over zenith (+90°)!
            let q = [half.sin(), 0.0, 0.0, half.cos()];
            assert!(world.set_orientation_quat(id, q));
            let resolved = world
                .resolve_object_transform(id, DVec3::ZERO, 600.0, 60.0, false, morph, &|_, _| 0.0)
                .expect("object transform must resolve");
            let cols = resolved.model_cols;
            assert!((det3(cols[0], cols[1], cols[2]) - 1.0).abs() < 1e-4);
            if let Some(pf) = prev_fwd {
                let dot = pf[0] * cols[1][0] + pf[1] * cols[1][1] + pf[2] * cols[1][2];
                // 5-degree step => cos(5°) ~ 0.9962 (no sudden 180° flip!)
                assert!(
                    dot > 0.99,
                    "Pitch step to {deg}° must be smooth without gimbal flip (dot={dot})"
                );
            }
            prev_fwd = Some(cols[1]);
        }
    }

    #[test]
    fn non_unit_and_degenerate_quaternions_normalize_safely_and_pose_switches_cleanly() {
        let mut world = EarthWorld::new();
        let pos0 = GeoPosition::new(10.0, 20.0, 100.0, AltitudeMode::SeaLevel);
        let pos1 = GeoPosition::new(11.0, 21.0, 250.0, AltitudeMode::SeaLevel);
        let q_unnorm = [0.0, 0.0, -2.0, 2.0]; // unnormalized -90° around +Z (90° East heading)
        let id = world.spawn(
            EarthObject::new(
                pos0,
                EarthGeometry::Sphere {
                    radius_m: 5.0,
                    segments: 8,
                    rings: 6,
                    anchor: ObjectAnchor::Center,
                },
            )
            .with_orientation_quat(q_unnorm),
        );

        let obj = world.get(id).unwrap();
        let stored_q = obj
            .orientation_quat
            .expect("orientation_quat must be stored");
        let len = (stored_q[0] * stored_q[0]
            + stored_q[1] * stored_q[1]
            + stored_q[2] * stored_q[2]
            + stored_q[3] * stored_q[3])
            .sqrt();
        assert!((len - 1.0).abs() < 1e-5);

        // Degenerate zero quaternion falls back cleanly to identity [0, 0, 0, 1]
        assert_eq!(
            normalize_local_quat([0.0, 0.0, 0.0, 0.0]),
            [0.0, 0.0, 0.0, 1.0]
        );
        assert_eq!(
            normalize_local_quat([f32::NAN, 0.0, 0.0, 1.0]),
            [0.0, 0.0, 0.0, 1.0]
        );

        // set_pose_quat updates position + quaternion atomically
        assert!(world.set_pose_quat(id, pos1, [0.0, 0.0, 0.0, 1.0]));
        assert_eq!(world.get(id).unwrap().position, pos1);
        assert_eq!(
            world.get(id).unwrap().orientation_quat,
            Some([0.0, 0.0, 0.0, 1.0])
        );

        // Switching back to Euler set_orientation clears orientation_quat
        assert!(world.set_orientation(id, GeoOrientation::heading(45.0)));
        assert_eq!(world.get(id).unwrap().orientation_quat, None);
    }
}
