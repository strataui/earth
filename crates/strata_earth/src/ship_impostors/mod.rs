//! Runtime 8-angle orthographic 2D ship impostor baker and 1-draw-call instanced far-ship
//! billboard + Kelvin stern-wake renderer.
//!
//! At model registration, [`bake_ship_impostor_atlas`] renders **8 orthographic azimuth views**
//! (`0°, 45°, …, 315°` at `12°` elevation) at `64×32 px` (2×2 supersampled) from any caller-supplied
//! glTF 2.0 `.glb` asset, clipping submerged hull geometry below `waterline_y_norm` and packing
//! all models into a single `512 × (32 * N)` RGBA8 GPU atlas (~320 KB VRAM for 5 ship classes).
//!
//! [`GpuShipImpostorPass`] renders up to **250 far vessels (`4.5–26 km`)** in **1 instanced draw
//! call** inside `render_transparent` (`2` upright impostor tris + `2` water-plane Kelvin stern
//! wake tris per vessel), selecting the exact azimuth slice dynamically from the camera-to-ship
//! view angle relative to each vessel's heading, lit with daylight sun/sky + aerial perspective.

mod bake;
mod device;
#[cfg(test)]
mod tests;

use std::sync::Arc;

use strata_render::gpu_ext::GpuExtensionFrameCtx;
use strata_render::wgpu;

use crate::gpu_extension::DeviceResourceCache;

use self::device::ShipImpostorDeviceState;

pub use self::bake::bake_ship_impostor_atlas;

/// Number of azimuth views baked around each ship (`0°, 45°, ..., 315°`).
pub const IMPOSTOR_AZIMUTH_SLICES: u32 = 8;
/// Width of one baked azimuth cell in pixels.
pub const IMPOSTOR_CELL_W: u32 = 64;
/// Height of one baked azimuth cell in pixels.
pub const IMPOSTOR_CELL_H: u32 = 32;
/// Packed atlas width (`8 × 64 = 512 px`).
pub const IMPOSTOR_ATLAS_W: u32 = IMPOSTOR_AZIMUTH_SLICES * IMPOSTOR_CELL_W;
/// Maximum far-tier impostor vessels drawn in the single instanced draw call.
pub const MAX_SHIP_IMPOSTORS: usize = 250;

/// Input specification for baking one ship class into a [`ShipImpostorAtlas`].
#[derive(Clone)]
pub struct ShipImpostorModelSpec {
    pub glb_bytes: Arc<[u8]>,
    pub target_length_m: f64,
    pub waterline_y_norm: f32,
    pub bow_heading_offset_deg: f64,
}

/// Physical dimensions of one baked model row (in metres) so far impostors match exact 1:1 scale.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShipImpostorModelMeta {
    pub row_index: u32,
    /// Horizontal projection half-extent across the `64 px` cell width (metres).
    pub full_width_m: f32,
    /// Vertical above-water projection height across the `32 px` cell height (metres).
    pub above_water_height_m: f32,
    /// Physical vessel LOA in metres (used for stern Kelvin wake sizing).
    pub length_m: f32,
}

/// Packed `512 × (32 * N)` RGBA8 8-angle impostor atlas for `N` ship classes.
#[derive(Clone)]
pub struct ShipImpostorAtlas {
    pub revision: u64,
    pub width: u32,
    pub height: u32,
    pub model_count: u32,
    pub rgba8: Arc<Vec<u8>>,
    pub models: Arc<Vec<ShipImpostorModelMeta>>,
}

/// Single far-tier ship instance drawn in 1 instanced draw call (`4.5–26 km`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShipImpostorInstance {
    /// Sea-level (`0.0 m`) ECEF position of the ship's waterline anchor.
    pub ecef_pos: [f64; 3],
    /// Compass heading in degrees clockwise from true North (`0° = North, 90° = East`).
    pub heading_deg: f32,
    /// Row index into [`ShipImpostorAtlas`].
    pub model_row: u32,
    /// Physical impostor billboard width in metres.
    pub width_m: f32,
    /// Physical impostor billboard above-water height in metres.
    pub height_m: f32,
    /// Physical hull length in metres (scales stern wake length).
    pub length_m: f32,
    /// Smooth fade alpha (`0..1`, handles 4.2–4.7 km 3D<->2D crossfade & 2.5 s horizon/land fade).
    pub alpha: f32,
    /// Cruise speed in m/s (modulates stern wake intensity).
    pub speed_mps: f32,
}

/// Per-frame GPU upload snapshot for [`GpuShipImpostorPass`].
#[derive(Clone, Default)]
pub struct ShipImpostorFrameInput {
    pub atlas: Option<Arc<ShipImpostorAtlas>>,
    pub instances: Arc<Vec<ShipImpostorInstance>>,
    pub map_2d_morph: f32,
}

/// 1-draw-call WGSL shader rendering up to 250 far-tier 8-angle ship impostors + Kelvin stern wakes.
pub const SHIP_IMPOSTOR_WGSL: &str = include_str!("ship_impostor.wgsl");

/// 1-draw-call GPU instanced far-ship impostor + Kelvin wake pass.
///
/// All `wgpu` buffers, textures, samplers, bind groups, and pipelines are partitioned by
/// [`strata_render::GpuDeviceKey`] so multi-device rendering never mixes cross-device handles.
pub struct GpuShipImpostorPass {
    devices: DeviceResourceCache<ShipImpostorDeviceState>,
}

impl Default for GpuShipImpostorPass {
    fn default() -> Self {
        Self::new()
    }
}

impl GpuShipImpostorPass {
    pub fn new() -> Self {
        Self {
            devices: DeviceResourceCache::new(),
        }
    }

    /// Number of currently cached per-device GPU resource sets.
    #[inline]
    pub fn cached_device_count(&self) -> usize {
        self.devices.len()
    }

    /// Renders up to 250 far-tier ship impostors + Kelvin stern wakes in 1 instanced draw call.
    pub fn render_transparent(
        &mut self,
        ctx: &GpuExtensionFrameCtx<'_>,
        pass: &mut wgpu::RenderPass<'_>,
        input: &ShipImpostorFrameInput,
    ) {
        if input.instances.is_empty()
            || input.map_2d_morph >= 0.85
            || input.atlas.as_ref().is_none_or(|a| a.model_count == 0)
        {
            self.devices.prune_dead();
            return;
        }
        let dev = self
            .devices
            .get_or_insert_with(&ctx.device_key, ShipImpostorDeviceState::new);
        dev.render_transparent(ctx, pass, input);
    }
}
