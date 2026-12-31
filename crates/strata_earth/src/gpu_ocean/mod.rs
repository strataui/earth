//! Native WGPU compute 3-cascade Stockham FFT ocean synthesizer and camera-centered
//! geometry-clipmap CDLOD ocean surface renderer.
//!
//! Runs directly inside `strata-render`'s single `CommandEncoder` via [`GpuSceneExtension`]:
//! 1. `encode_compute`: updates the JONSWAP + TMA + Hasselmann spectrum (only on wind/quality
//!    changes, with smooth in-spectrum crossfade), runs workgroup-shared-memory radix-2 Stockham
//!    IFFTs across 2–3 cascades (`Low = 128²×2`, `Medium/High = 128²×3`, `Ultra = 256²×3`),
//!    packs choppy displacement + Jacobian persistent foam, and generates Toksvig/LEAN slope
//!    variance mipmaps for shimmer-free distant GGX sun glitter.
//! 2. `render_water`: draws a single static 11-ring geometry-clipmap mesh (~17.4K triangles)
//!    anchored to the camera ground point in snapped world increments at exact `sea_level = 0.0 m`,
//!    conforming dynamically to the WGS84 ellipsoid / 2.5D tangent plane / 2D map morph.
//!    Reconstructs true seabed & hull water depth from `scene_depth_copy` for Beer-Lambert
//!    absorption, hull/shore contact foam, directional 3.5:1 beach surf rollers, and cliff-base
//!    whitewater boil while strictly masking out inland basins via `land_mask` + `coastal_sdf`.

mod anchor;
mod math;
mod pipelines;
mod render;
mod resources;
mod shaders;
#[cfg(test)]
mod tests;

pub use anchor::{
    build_radial_cdlod_ocean_mesh, OceanClipmapVertex, OceanFftTier, OceanGpuFrameInput,
    OCEAN_CASCADE_LENGTHS_M,
};
#[cfg(test)]
pub(crate) use anchor::{compute_ocean_anchor_frame, OceanAnchorFrame};
pub use shaders::{OCEAN_FFT_COMPUTE_WGSL, OCEAN_MIP_COMPUTE_WGSL, OCEAN_SURFACE_WGSL};

use strata_render::gpu_ext::GpuExtensionFrameCtx;
use strata_render::wgpu;

use crate::geodesy::wgs84;
use crate::gpu_extension::DeviceResourceCache;

use self::resources::OceanDeviceState;

/// GPU Compute 3-Cascade Stockham FFT Ocean + Radial CDLOD Surface pass.
///
/// All `wgpu` buffers, textures, bind groups, and pipelines are partitioned by
/// [`strata_render::GpuDeviceKey`] so rendering the same `RetainedScene3D` across multiple
/// `Wgpu3DRenderer` devices (main swapchain, offscreen screenshots, PDF export, secondary
/// windows) never mixes cross-device handles or leaks dropped ephemeral devices.
pub struct GpuOceanPass {
    devices: DeviceResourceCache<OceanDeviceState>,
}

impl Default for GpuOceanPass {
    fn default() -> Self {
        Self::new()
    }
}

impl GpuOceanPass {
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

    /// Returns `true` if at least one active device has initialized its FFT wave spectrum.
    #[inline]
    pub fn has_initialized_spectrum(&self) -> bool {
        self.devices.values().any(|d| d.spectrum_initialized)
    }

    /// Runs the 3-cascade Stockham FFT compute pipeline and updates Toksvig mipmaps.
    pub fn encode_compute(
        &mut self,
        ctx: &GpuExtensionFrameCtx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        input: &OceanGpuFrameInput,
    ) {
        if !input.enabled || input.map_2d_morph >= 0.92 {
            self.devices.prune_dead();
            return;
        }
        let eye_r = (ctx.camera.eye_ecef[0].powi(2)
            + ctx.camera.eye_ecef[1].powi(2)
            + ctx.camera.eye_ecef[2].powi(2))
        .sqrt();
        let approx_alt_m = (eye_r - wgs84::A).max(0.0);
        if approx_alt_m > 180_000.0 {
            self.devices.prune_dead();
            return;
        }
        let dev = self
            .devices
            .get_or_insert_with(&ctx.device_key, OceanDeviceState::new);
        dev.encode_compute(ctx, encoder, input);
    }

    /// Draws the camera-centered radial CDLOD ocean surface inside `render_water`.
    pub fn render_water(
        &mut self,
        ctx: &GpuExtensionFrameCtx<'_>,
        pass: &mut wgpu::RenderPass<'_>,
        input: &OceanGpuFrameInput,
    ) {
        if !input.enabled || input.map_2d_morph >= 0.92 {
            self.devices.prune_dead();
            return;
        }
        let Some(dev) = self.devices.get_mut(&ctx.device_key) else {
            return;
        };
        dev.render_water(ctx, pass, input);
    }
}
