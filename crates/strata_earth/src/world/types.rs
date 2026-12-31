use std::sync::Arc;

use strata_render::scene3d::RetainedTileTexture;
use strata_style::Color;

use crate::geodesy::GeoPosition;

use super::geometry::EarthGeometry;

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
pub(super) enum ObjectMeshBinding {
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
    pub(super) mesh_binding: ObjectMeshBinding,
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
