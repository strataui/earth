//! Modern hierarchical 3D geospatial scene graph types for `strata_earth`.
//!
//! Provides first-class [`EntityId`], [`PartId`], [`MeshHandle`], and [`MaterialHandle`] handles,
//! unified [`GeoTransform`] (`AbsoluteMsl`, `AboveTerrain`, `RelativeToParent` ENU offsets,
//! quaternion or intrinsic RPY orientation, non-uniform 3D scale), multi-part articulated
//! assemblies, deduplicated PBR [`MaterialRegistry`], screen-space-consistent polylines/markers,
//! and native selection ring, bounding-box, and 3-axis transform gizmo overlays.

use std::collections::HashMap;
use std::sync::Arc;

use strata_render::camera64::DVec3;
pub use strata_render::scene3d::AlphaMode3D;
use strata_render::scene3d::RetainedTileTexture;
use strata_style::Color;

use crate::geodesy::{
    geodetic_distance_m, offset_geodetic_enu_m, project_morphed_point_and_frame, wgs84,
    wrap_longitude, AltitudeMode, GeoPosition, Geodetic, LocalFrame, SurfaceMorphParams,
};
use crate::world::{
    normalize_local_quat, quat_to_local_basis_enu, EarthMaterial, EarthMeshId, EarthObjectId,
    GeoOrientation,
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

/// Full PBR surface material descriptor for [`MaterialHandle`] assets.
#[derive(Debug, Clone, PartialEq)]
pub struct PbrMaterial {
    pub base_color: Color,
    pub metallic: f32,
    pub roughness: f32,
    /// Alpha compositing mode (`Opaque`, `Mask`, or `Blend`).
    pub alpha_mode: AlphaMode3D,
    /// Alpha threshold in `[0.0, 1.0]` used when `alpha_mode == AlphaMode3D::Mask` (default `0.5`).
    pub alpha_cutoff: f32,
    /// Ambient occlusion strength in `[0.0, 1.0]` (default `1.0`).
    pub ao_strength: f32,
    /// Tangent-space normal map perturbation scale in `[0.0, 4.0]` (default `1.0`).
    pub normal_scale: f32,
    /// Dielectric index of refraction in `[1.0, 2.5]` (default `1.5`).
    pub ior: f32,
    /// Dielectric specular reflectance factor in `[0.0, 1.0]` (default `1.0`).
    pub specular_factor: f32,
    /// Dielectric specular RGB tint (default `[1.0, 1.0, 1.0]`).
    pub specular_color: [f32; 3],
    /// Linear HDR emissive RGB base color (default `[0.0, 0.0, 0.0]`).
    pub emissive_color: [f32; 3],
    /// HDR emissive intensity multiplier in `[0.0, 50.0]` (default `1.0`).
    pub emissive_intensity: f32,
    pub unlit: bool,
    pub wireframe: bool,
    pub double_sided: bool,
    /// Clearcoat layer intensity in `[0.0, 1.0]` (default `0.0`).
    pub clearcoat: f32,
    /// Clearcoat GGX roughness in `[0.04, 1.0]` (default `0.1`).
    pub clearcoat_roughness: f32,
    /// Normal map perturbation scale applied to clearcoat in `[0.0, 4.0]` (default `1.0`).
    pub clearcoat_normal_scale: f32,
    /// Anisotropic GGX stretch in `[-1.0, 1.0]` (default `0.0`).
    pub anisotropy: f32,
    /// Tangent rotation angle in radians for anisotropy direction (default `0.0`).
    pub anisotropy_rotation_rad: f32,
    /// Charlie sheen grazing retro-reflection RGB color (default `[0.0, 0.0, 0.0]`).
    pub sheen_color: [f32; 3],
    /// Charlie sheen roughness in `[0.04, 1.0]` (default `0.5`).
    pub sheen_roughness: f32,
    /// Optical transmission factor in `[0.0, 1.0]` for glass/optics (default `0.0`).
    pub transmission: f32,
    /// Volume thickness in `[0.0, 10.0]` for Beer-Lambert attenuation (default `0.0`).
    pub thickness: f32,
    /// Beer-Lambert absorption tint color (default `[1.0, 1.0, 1.0]`).
    pub attenuation_color: [f32; 3],
    /// Beer-Lambert attenuation distance (`> 0.0`, default `1.0`).
    pub attenuation_distance: f32,
    /// Subsurface scattering blend weight in `[0.0, 1.0]` (default `0.0`).
    pub subsurface: f32,
    /// Subsurface scattering tint color (default `[1.0, 1.0, 1.0]`).
    pub subsurface_color: [f32; 3],
    /// Subsurface scattering wrap/backlit radius (default `0.5`).
    pub subsurface_radius: f32,
    /// Thin-film iridescence blend weight in `[0.0, 1.0]` (default `0.0`).
    pub iridescence: f32,
    /// Thin-film index of refraction in `[1.0, 2.5]` (default `1.3`).
    pub iridescence_ior: f32,
    /// Thin-film thickness in nanometres in `[100.0, 1200.0]` (default `400.0`).
    pub iridescence_thickness_nm: f32,
    /// Parallax height map displacement scale (default `0.0`).
    pub height_scale: f32,
    /// Affine UV offset `[u, v]` (default `[0.0, 0.0]`).
    pub uv_offset: [f32; 2],
    /// Affine UV scale `[su, sv]` (default `[1.0, 1.0]`).
    pub uv_scale: [f32; 2],
    /// Affine UV rotation angle in radians (default `0.0`).
    pub uv_rotation_rad: f32,
    pub albedo_texture: Option<Arc<RetainedTileTexture>>,
    pub normal_texture: Option<Arc<RetainedTileTexture>>,
    pub metallic_roughness_texture: Option<Arc<RetainedTileTexture>>,
    pub ao_texture: Option<Arc<RetainedTileTexture>>,
    pub emissive_texture: Option<Arc<RetainedTileTexture>>,
    pub clearcoat_texture: Option<Arc<RetainedTileTexture>>,
    pub anisotropy_texture: Option<Arc<RetainedTileTexture>>,
    pub sheen_texture: Option<Arc<RetainedTileTexture>>,
    pub transmission_texture: Option<Arc<RetainedTileTexture>>,
    pub height_texture: Option<Arc<RetainedTileTexture>>,
}

impl Default for PbrMaterial {
    fn default() -> Self {
        Self::standard(Color::rgb(56, 189, 248))
    }
}

impl PbrMaterial {
    #[inline]
    pub const fn standard(base_color: Color) -> Self {
        Self {
            base_color,
            metallic: 0.15,
            roughness: 0.38,
            alpha_mode: AlphaMode3D::Opaque,
            alpha_cutoff: 0.5,
            ao_strength: 1.0,
            normal_scale: 1.0,
            ior: 1.5,
            specular_factor: 1.0,
            specular_color: [1.0, 1.0, 1.0],
            emissive_color: [0.0, 0.0, 0.0],
            emissive_intensity: 1.0,
            unlit: false,
            wireframe: false,
            double_sided: true,
            clearcoat: 0.0,
            clearcoat_roughness: 0.1,
            clearcoat_normal_scale: 1.0,
            anisotropy: 0.0,
            anisotropy_rotation_rad: 0.0,
            sheen_color: [0.0, 0.0, 0.0],
            sheen_roughness: 0.5,
            transmission: 0.0,
            thickness: 0.0,
            attenuation_color: [1.0, 1.0, 1.0],
            attenuation_distance: 1.0,
            subsurface: 0.0,
            subsurface_color: [1.0, 1.0, 1.0],
            subsurface_radius: 0.5,
            iridescence: 0.0,
            iridescence_ior: 1.3,
            iridescence_thickness_nm: 400.0,
            height_scale: 0.0,
            uv_offset: [0.0, 0.0],
            uv_scale: [1.0, 1.0],
            uv_rotation_rad: 0.0,
            albedo_texture: None,
            normal_texture: None,
            metallic_roughness_texture: None,
            ao_texture: None,
            emissive_texture: None,
            clearcoat_texture: None,
            anisotropy_texture: None,
            sheen_texture: None,
            transmission_texture: None,
            height_texture: None,
        }
    }

    #[inline]
    pub const fn unlit(base_color: Color) -> Self {
        let mut m = Self::standard(base_color);
        m.metallic = 0.0;
        m.roughness = 1.0;
        m.unlit = true;
        m
    }

    #[inline]
    pub const fn metallic(base_color: Color, roughness: f32) -> Self {
        let mut m = Self::standard(base_color);
        m.metallic = 0.85;
        m.roughness = roughness;
        m
    }

    #[inline]
    pub fn wireframe(base_color: Color) -> Self {
        let mut m = Self::standard(base_color);
        m.metallic = 0.0;
        m.roughness = 0.8;
        m.emissive_color = [base_color.r(), base_color.g(), base_color.b()];
        m.emissive_intensity = 1.0;
        m.unlit = true;
        m.wireframe = true;
        m
    }

    /// Computes linear HDR emissive RGB radiance (`emissive_color * emissive_intensity`).
    #[inline]
    pub fn emissive_rgb_hdr(&self) -> [f32; 3] {
        let k = self.emissive_intensity.clamp(0.0, 50.0);
        [
            self.emissive_color[0].max(0.0) * k,
            self.emissive_color[1].max(0.0) * k,
            self.emissive_color[2].max(0.0) * k,
        ]
    }

    #[inline]
    pub fn with_metallic(mut self, metallic: f32) -> Self {
        self.metallic = metallic.clamp(0.0, 1.0);
        self
    }

    #[inline]
    pub fn with_roughness(mut self, roughness: f32) -> Self {
        self.roughness = roughness.clamp(0.04, 1.0);
        self
    }

    #[inline]
    pub fn with_alpha_mode(mut self, alpha_mode: AlphaMode3D, alpha_cutoff: f32) -> Self {
        self.alpha_mode = alpha_mode;
        self.alpha_cutoff = alpha_cutoff.clamp(0.0, 1.0);
        self
    }

    #[inline]
    pub fn with_alpha_cutoff(mut self, alpha_cutoff: f32) -> Self {
        self.alpha_cutoff = alpha_cutoff.clamp(0.0, 1.0);
        self
    }

    #[inline]
    pub fn with_ao_strength(mut self, ao_strength: f32) -> Self {
        self.ao_strength = ao_strength.clamp(0.0, 1.0);
        self
    }

    #[inline]
    pub fn with_normal_scale(mut self, normal_scale: f32) -> Self {
        self.normal_scale = normal_scale.clamp(0.0, 4.0);
        self
    }

    #[inline]
    pub fn with_ior(mut self, ior: f32) -> Self {
        self.ior = ior.clamp(1.0, 2.5);
        self
    }

    #[inline]
    pub fn with_specular(mut self, factor: f32, color: [f32; 3]) -> Self {
        self.specular_factor = factor.clamp(0.0, 1.0);
        self.specular_color = [
            color[0].clamp(0.0, 1.0),
            color[1].clamp(0.0, 1.0),
            color[2].clamp(0.0, 1.0),
        ];
        self
    }

    #[inline]
    pub fn with_specular_factor(mut self, factor: f32) -> Self {
        self.specular_factor = factor.clamp(0.0, 1.0);
        self
    }

    #[inline]
    pub fn with_specular_color(mut self, color: [f32; 3]) -> Self {
        self.specular_color = [
            color[0].clamp(0.0, 1.0),
            color[1].clamp(0.0, 1.0),
            color[2].clamp(0.0, 1.0),
        ];
        self
    }

    #[inline]
    pub fn with_emissive(mut self, emissive: Color) -> Self {
        self.emissive_color = [emissive.r(), emissive.g(), emissive.b()];
        self.emissive_intensity = emissive.a().clamp(0.0, 50.0);
        self
    }

    #[inline]
    pub fn with_emissive_hdr(mut self, color: [f32; 3], intensity: f32) -> Self {
        self.emissive_color = [color[0].max(0.0), color[1].max(0.0), color[2].max(0.0)];
        self.emissive_intensity = intensity.clamp(0.0, 50.0);
        self
    }

    #[inline]
    pub fn with_unlit(mut self, unlit: bool) -> Self {
        self.unlit = unlit;
        self
    }

    #[inline]
    pub fn with_wireframe(mut self, wireframe: bool) -> Self {
        self.wireframe = wireframe;
        self
    }

    #[inline]
    pub fn with_double_sided(mut self, double_sided: bool) -> Self {
        self.double_sided = double_sided;
        self
    }

    #[inline]
    pub fn with_clearcoat(mut self, clearcoat: f32) -> Self {
        self.clearcoat = clearcoat.clamp(0.0, 1.0);
        self
    }

    #[inline]
    pub fn with_clearcoat_roughness(mut self, roughness: f32) -> Self {
        self.clearcoat_roughness = roughness.clamp(0.04, 1.0);
        self
    }

    #[inline]
    pub fn with_clearcoat_normal_scale(mut self, scale: f32) -> Self {
        self.clearcoat_normal_scale = scale.clamp(0.0, 4.0);
        self
    }

    #[inline]
    pub fn with_clearcoat_texture(mut self, tex: Arc<RetainedTileTexture>) -> Self {
        self.clearcoat_texture = Some(tex);
        self
    }

    #[inline]
    pub fn with_anisotropy(mut self, anisotropy: f32, rotation_rad: f32) -> Self {
        self.anisotropy = anisotropy.clamp(-1.0, 1.0);
        self.anisotropy_rotation_rad = rotation_rad;
        self
    }

    #[inline]
    pub fn with_anisotropy_texture(mut self, tex: Arc<RetainedTileTexture>) -> Self {
        self.anisotropy_texture = Some(tex);
        self
    }

    #[inline]
    pub fn with_sheen(mut self, color: [f32; 3], roughness: f32) -> Self {
        self.sheen_color = [
            color[0].clamp(0.0, 1.0),
            color[1].clamp(0.0, 1.0),
            color[2].clamp(0.0, 1.0),
        ];
        self.sheen_roughness = roughness.clamp(0.04, 1.0);
        self
    }

    #[inline]
    pub fn with_sheen_texture(mut self, tex: Arc<RetainedTileTexture>) -> Self {
        self.sheen_texture = Some(tex);
        self
    }

    #[inline]
    pub fn with_transmission(
        mut self,
        transmission: f32,
        thickness: f32,
        attenuation_color: [f32; 3],
        attenuation_distance: f32,
    ) -> Self {
        self.transmission = transmission.clamp(0.0, 1.0);
        self.thickness = thickness.clamp(0.0, 10.0);
        self.attenuation_color = [
            attenuation_color[0].clamp(0.0, 1.0),
            attenuation_color[1].clamp(0.0, 1.0),
            attenuation_color[2].clamp(0.0, 1.0),
        ];
        self.attenuation_distance = attenuation_distance.max(1e-4);
        self
    }

    #[inline]
    pub fn with_transmission_texture(mut self, tex: Arc<RetainedTileTexture>) -> Self {
        self.transmission_texture = Some(tex);
        self
    }

    #[inline]
    pub fn with_subsurface(mut self, subsurface: f32, color: [f32; 3], radius: f32) -> Self {
        self.subsurface = subsurface.clamp(0.0, 1.0);
        self.subsurface_color = [
            color[0].clamp(0.0, 1.0),
            color[1].clamp(0.0, 1.0),
            color[2].clamp(0.0, 1.0),
        ];
        self.subsurface_radius = radius.max(0.0);
        self
    }

    #[inline]
    pub fn with_iridescence(mut self, iridescence: f32, ior: f32, thickness_nm: f32) -> Self {
        self.iridescence = iridescence.clamp(0.0, 1.0);
        self.iridescence_ior = ior.clamp(1.0, 2.5);
        self.iridescence_thickness_nm = thickness_nm.clamp(100.0, 1200.0);
        self
    }

    #[inline]
    pub fn with_height_texture(mut self, tex: Arc<RetainedTileTexture>, scale: f32) -> Self {
        self.height_texture = Some(tex);
        self.height_scale = scale.max(0.0);
        self
    }

    #[inline]
    pub fn with_height_scale(mut self, scale: f32) -> Self {
        self.height_scale = scale.max(0.0);
        self
    }

    #[inline]
    pub fn with_uv_transform(
        mut self,
        offset: [f32; 2],
        scale: [f32; 2],
        rotation_rad: f32,
    ) -> Self {
        self.uv_offset = offset;
        self.uv_scale = scale;
        self.uv_rotation_rad = rotation_rad;
        self
    }

    #[inline]
    pub fn with_albedo_texture(mut self, tex: Arc<RetainedTileTexture>) -> Self {
        self.albedo_texture = Some(tex);
        self
    }

    #[inline]
    pub fn with_normal_texture(mut self, tex: Arc<RetainedTileTexture>) -> Self {
        self.normal_texture = Some(tex);
        self
    }

    #[inline]
    pub fn with_metallic_roughness_texture(mut self, tex: Arc<RetainedTileTexture>) -> Self {
        self.metallic_roughness_texture = Some(tex);
        self
    }

    #[inline]
    pub fn with_ao_texture(mut self, tex: Arc<RetainedTileTexture>) -> Self {
        self.ao_texture = Some(tex);
        self
    }

    #[inline]
    pub fn with_emissive_texture(mut self, tex: Arc<RetainedTileTexture>) -> Self {
        self.emissive_texture = Some(tex);
        self
    }

    pub(crate) fn dedup_hash(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut mix = |v: u64| {
            h ^= v;
            h = h.wrapping_mul(0x100_0000_01b3);
        };
        mix(self.base_color.r().to_bits() as u64);
        mix(self.base_color.g().to_bits() as u64);
        mix(self.base_color.b().to_bits() as u64);
        mix(self.base_color.a().to_bits() as u64);
        mix(self.metallic.to_bits() as u64);
        mix(self.roughness.to_bits() as u64);
        mix(self.alpha_mode as u64);
        mix(self.alpha_cutoff.to_bits() as u64);
        mix(self.ao_strength.to_bits() as u64);
        mix(self.normal_scale.to_bits() as u64);
        mix(self.ior.to_bits() as u64);
        mix(self.specular_factor.to_bits() as u64);
        for c in self.specular_color {
            mix(c.to_bits() as u64);
        }
        for c in self.emissive_color {
            mix(c.to_bits() as u64);
        }
        mix(self.emissive_intensity.to_bits() as u64);
        mix(self.unlit as u64);
        mix(self.wireframe as u64);
        mix(self.double_sided as u64);
        mix(self.clearcoat.to_bits() as u64);
        mix(self.clearcoat_roughness.to_bits() as u64);
        mix(self.clearcoat_normal_scale.to_bits() as u64);
        mix(self.anisotropy.to_bits() as u64);
        mix(self.anisotropy_rotation_rad.to_bits() as u64);
        for c in self.sheen_color {
            mix(c.to_bits() as u64);
        }
        mix(self.sheen_roughness.to_bits() as u64);
        mix(self.transmission.to_bits() as u64);
        mix(self.thickness.to_bits() as u64);
        for c in self.attenuation_color {
            mix(c.to_bits() as u64);
        }
        mix(self.attenuation_distance.to_bits() as u64);
        mix(self.subsurface.to_bits() as u64);
        for c in self.subsurface_color {
            mix(c.to_bits() as u64);
        }
        mix(self.subsurface_radius.to_bits() as u64);
        mix(self.iridescence.to_bits() as u64);
        mix(self.iridescence_ior.to_bits() as u64);
        mix(self.iridescence_thickness_nm.to_bits() as u64);
        mix(self.height_scale.to_bits() as u64);
        mix(self.uv_offset[0].to_bits() as u64);
        mix(self.uv_offset[1].to_bits() as u64);
        mix(self.uv_scale[0].to_bits() as u64);
        mix(self.uv_scale[1].to_bits() as u64);
        mix(self.uv_rotation_rad.to_bits() as u64);
        for tex in [
            &self.albedo_texture,
            &self.normal_texture,
            &self.metallic_roughness_texture,
            &self.ao_texture,
            &self.emissive_texture,
            &self.clearcoat_texture,
            &self.anisotropy_texture,
            &self.sheen_texture,
            &self.transmission_texture,
            &self.height_texture,
        ] {
            mix(tex.as_ref().map(|t| t.id).unwrap_or(0));
            mix(tex.as_ref().map(|t| t.revision).unwrap_or(0));
        }
        h
    }
}

impl From<EarthMaterial> for PbrMaterial {
    fn from(m: EarthMaterial) -> Self {
        let mut mat = Self::standard(m.color);
        mat.metallic = m.metalness;
        mat.roughness = m.roughness;
        mat.emissive_color = [m.emissive.r(), m.emissive.g(), m.emissive.b()];
        mat.emissive_intensity = m.emissive.a();
        mat.unlit = m.unlit;
        mat.albedo_texture = m.albedo_texture;
        mat
    }
}

impl From<&PbrMaterial> for EarthMaterial {
    fn from(m: &PbrMaterial) -> Self {
        let hdr = m.emissive_rgb_hdr();
        let max_c = hdr[0].max(hdr[1]).max(hdr[2]);
        let emissive = if max_c <= 1e-6 {
            Color::rgba(0, 0, 0, 0)
        } else {
            let scale = max_c.min(1.0);
            let inv = if max_c > 1.0 { 1.0 / max_c } else { 1.0 };
            Color::rgba(
                ((hdr[0] * inv).clamp(0.0, 1.0) * 255.0).round() as u8,
                ((hdr[1] * inv).clamp(0.0, 1.0) * 255.0).round() as u8,
                ((hdr[2] * inv).clamp(0.0, 1.0) * 255.0).round() as u8,
                (scale * 255.0).round() as u8,
            )
        };
        Self {
            color: m.base_color,
            roughness: m.roughness,
            metalness: m.metallic,
            emissive,
            unlit: m.unlit,
            albedo_texture: m.albedo_texture.clone(),
        }
    }
}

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

/// Rigid articulated sub-part / kinematic link inside an [`EntityKind::Assembly`].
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
    pub fn new(id: PartId, name: impl Into<String>, mesh: MeshHandle, material: MaterialHandle) -> Self {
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

/// Subdivides a [`GeoPolyline`]'s waypoints along WGS84 great circles and/or live DEM terrain,
/// returning the expanded list of `(GeoPosition, resolved_height_m)`.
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
