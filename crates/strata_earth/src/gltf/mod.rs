//! Minimal pure-Rust glTF 2.0 `.glb` binary mesh loader and global cloud-layer [`WeatherConfig`].
//!
//! Used by [`crate::world::EarthGeometry::glb`] for custom user-supplied 3D `.glb` assets, while
//! atmospheric precipitation is handled by the GPU-instanced 2D [`crate::precipitation::PrecipitationPlugin`].

mod math;
mod parser;

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use strata_render::scene3d::RetainedTileTexture;

static NEXT_GLB_TEXTURE_ID: AtomicU64 = AtomicU64::new(0x6B47_1000);

/// Allocates a process-wide unique GPU texture ID for a glTF or material albedo texture.
pub fn alloc_earth_material_texture_id() -> u64 {
    NEXT_GLB_TEXTURE_ID.fetch_add(1, Ordering::Relaxed)
}

/// Complete triangle mesh and material attributes extracted from a glTF 2.0 `.glb` asset.
///
/// Vertex coordinates and normals are automatically converted from the glTF 2.0 right-handed
/// Y-up standard (`+X` Right, `+Y` Up, `-Z` Forward) into local ENU Z-up model space
/// (`+X` East, `+Y` North, `+Z` Up) via `(x, y, z)_gltf -> (x, -z, y)_enu` (`det = +1`).
#[derive(Debug, Clone, PartialEq)]
pub struct WeatherMesh {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub vertex_colors: Option<Vec<[f32; 4]>>,
    pub indices: Vec<u32>,
    pub albedo_texture: Option<Arc<RetainedTileTexture>>,
    pub base_color_factor: [f32; 4],
    pub metallic_factor: f32,
    pub roughness_factor: f32,
    pub emissive_factor: [f32; 3],
}

impl Default for WeatherMesh {
    fn default() -> Self {
        Self {
            positions: Vec::new(),
            normals: Vec::new(),
            uvs: Vec::new(),
            vertex_colors: None,
            indices: Vec::new(),
            albedo_texture: None,
            base_color_factor: [1.0, 1.0, 1.0, 1.0],
            metallic_factor: 0.15,
            roughness_factor: 0.45,
            emissive_factor: [0.0, 0.0, 0.0],
        }
    }
}

/// Parses all triangle mesh primitives, node transforms, UV coordinates, vertex colors,
/// PBR materials, and embedded base-color textures from a glTF 2.0 binary `.glb` buffer
/// into a single merged [`WeatherMesh`].
pub fn parse_glb_mesh(bytes: &[u8]) -> Result<WeatherMesh, String> {
    parser::parse_glb_internal(bytes, false)?
        .into_iter()
        .next()
        .ok_or_else(|| "glTF contained no valid triangle primitives".to_string())
}

/// Parses a glTF 2.0 binary `.glb` buffer into one [`WeatherMesh`] per distinct material slot,
/// preserving separate PBR albedo textures and material parameters across multi-material assets.
pub fn parse_glb_submeshes(bytes: &[u8]) -> Result<Vec<WeatherMesh>, String> {
    parser::parse_glb_internal(bytes, true)
}

/// Global and local atmospheric cloud-shell configuration (precipitation is configured separately
/// via [`crate::precipitation::PrecipitationConfig`] and [`crate::precipitation::PrecipitationPlugin`]).
#[derive(Debug, Clone, PartialEq)]
pub struct WeatherConfig {
    /// Render live equirectangular global cloud map in 3D space and overhead in 2.5D.
    pub global_cloud_map: bool,
    /// Opacity of the cloud layer (`0.0..=1.0`).
    pub global_cloud_opacity: f32,
    /// Resolution tier for the live global cloud map (`1K`, `2K`, `4K`, `8K`).
    pub cloud_resolution: crate::astro::CloudMapResolution,
    /// Custom or default live global cloud-map URL (`https://clouds.matteason.co.uk/...`).
    pub cloud_map_url: String,
    /// Global cloud drift offset speed in radians/second (defaults to `0.0`).
    pub global_cloud_spin_rad_s: f64,
    /// Elapsed weather animation seconds (drives global cloud drift).
    pub weather_time_s: f64,
    /// Synchronize 2.5D/3D cloud storm darkening, slate tint, and overcast coverage with
    /// [`crate::scene::EarthInput::base_weather`] and active precipitation (`true` default).
    pub sync_with_base_weather: bool,
    /// Optional explicit cloud storm darkening override `[0.0..=1.0]` (`None` = derive automatically).
    pub cloud_darkness_override: Option<f32>,
}

impl Default for WeatherConfig {
    fn default() -> Self {
        let cloud_resolution = crate::astro::CloudMapResolution::default();
        Self {
            global_cloud_map: true,
            global_cloud_opacity: 0.72,
            cloud_resolution,
            cloud_map_url: cloud_resolution.url().to_string(),
            global_cloud_spin_rad_s: 0.0,
            weather_time_s: 0.0,
            sync_with_base_weather: true,
            cloud_darkness_override: None,
        }
    }
}

impl WeatherConfig {
    /// Selects a cloud map resolution preset and updates [`Self::cloud_map_url`].
    pub fn with_cloud_resolution(mut self, res: crate::astro::CloudMapResolution) -> Self {
        self.cloud_resolution = res;
        if self.cloud_map_url.is_empty()
            || crate::astro::CloudMapResolution::is_preset_url(&self.cloud_map_url)
        {
            self.cloud_map_url = res.url().to_string();
        }
        self
    }

    pub fn with_sync_with_base_weather(mut self, sync: bool) -> Self {
        self.sync_with_base_weather = sync;
        self
    }

    pub fn with_cloud_darkness_override(mut self, darkness: Option<f32>) -> Self {
        self.cloud_darkness_override = darkness.map(|d| d.clamp(0.0, 1.0));
        self
    }

    /// Returns a custom URL if set by caller, otherwise the URL for [`Self::cloud_resolution`].
    pub fn resolved_cloud_map_url(&self) -> &str {
        if !self.cloud_map_url.trim().is_empty()
            && !crate::astro::CloudMapResolution::is_preset_url(&self.cloud_map_url)
        {
            &self.cloud_map_url
        } else {
            self.cloud_resolution.url()
        }
    }
}
