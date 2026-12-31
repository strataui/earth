use std::sync::Arc;

use strata_render::scene3d::{AlphaMode3D, RetainedTileTexture};
use strata_style::Color;

use crate::world::EarthMaterial;

/// Full PBR surface material descriptor for [`super::MaterialHandle`] assets.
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
