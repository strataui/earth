//! GPU-compute 3D volumetric coastal cliff-splash plume simulator and indirect billboard renderer.
//!
//! Consumes live Poisson-spaced [`CliffSplashEmitter`] points extracted by [`crate::ocean`]
//! whenever heightmap elevation is enabled along steep sea cliffs (`inland_rise_m >= 8 m`,
//! `slope >= 22°`).
//!
//! Performance guarantees:
//! - **Zero emitters -> 0.00 ms GPU cost** (skips both compute dispatch and render draw call).
//! - **4,096–16,384 particles** simulated entirely in WGSL compute (`cs_simulate_cliff_splashes`),
//!   compacting live particle indices into `DrawIndirectArgs` for a single `draw_indirect` pass.
//! - Synchronizes explosive bursts to incoming swell wave phase: **65% dense upward-erupting
//!   whitewater jets** (`6..20 m/s` + seaward kick + gravity + drag) and **35% billowing downwind
//!   sea-spray mist veils**.
//! - Renders with procedural droplet/cloud alpha erosion, **hardware `scene_depth_copy` soft
//!   rock-contact feathering**, backlit silver-turquoise SSS rim lighting, and aerial haze.

mod device;
#[cfg(test)]
mod tests;

use std::sync::Arc;

use strata_render::gpu_ext::GpuExtensionFrameCtx;
use strata_render::wgpu;

use crate::gpu_extension::DeviceResourceCache;
use crate::ocean::CoastalReliefSnapshot;
use crate::scene::EarthQualityPreset;

use self::device::CliffSplashDeviceState;

/// Particle pool size per quality preset.
#[inline]
pub const fn cliff_splash_particle_budget(quality: EarthQualityPreset) -> u32 {
    match quality {
        EarthQualityPreset::Low => 4_096,
        EarthQualityPreset::Medium | EarthQualityPreset::High | EarthQualityPreset::Custom => 8_192,
        EarthQualityPreset::Ultra => 16_384,
    }
}

/// Live CPU-side frame input pushed into [`GpuCliffSplashPass`].
#[derive(Clone)]
pub struct CliffSplashFrameInput {
    pub enabled: bool,
    pub elevation_enabled: bool,
    pub quality: EarthQualityPreset,
    pub wind_speed_mps: f32,
    pub wind_angle_deg: f32,
    pub sim_time_s: f64,
    pub map_2d_morph: f32,
    pub relief: Option<Arc<CoastalReliefSnapshot>>,
}

impl Default for CliffSplashFrameInput {
    fn default() -> Self {
        Self {
            enabled: false,
            elevation_enabled: false,
            quality: EarthQualityPreset::High,
            wind_speed_mps: 9.0,
            wind_angle_deg: 245.0,
            sim_time_s: 0.0,
            map_2d_morph: 0.0,
            relief: None,
        }
    }
}

/// WGSL compute shader simulating volumetric sea-cliff wave splashes and compacting
/// live particle indices into `DrawIndirectArgs`.
pub const CLIFF_SPLASH_COMPUTE_WGSL: &str = include_str!("cliff_splash_compute.wgsl");

/// Single-indirect-draw volumetric cliff splash billboard shader with procedural droplet/cloud
/// alpha erosion, hardware `scene_depth_copy` soft rock-contact feathering, and backlit SSS rim.
pub const CLIFF_SPLASH_RENDER_WGSL: &str = include_str!("cliff_splash_render.wgsl");

/// GPU-compute coastal cliff-splash particle simulator + single-draw indirect billboard pass.
///
/// All `wgpu` buffers, textures, bind groups, and pipelines are partitioned by
/// [`strata_render::GpuDeviceKey`] so multi-device rendering (main swapchain + offscreen
/// screenshots, PDF export, or secondary windows) never mixes cross-device handles.
pub struct GpuCliffSplashPass {
    devices: DeviceResourceCache<CliffSplashDeviceState>,
    last_active_emitter_count: u32,
}

impl Default for GpuCliffSplashPass {
    fn default() -> Self {
        Self::new()
    }
}

impl GpuCliffSplashPass {
    pub fn new() -> Self {
        Self {
            devices: DeviceResourceCache::new(),
            last_active_emitter_count: 0,
        }
    }

    #[inline]
    pub fn active_emitter_count(&self) -> u32 {
        self.last_active_emitter_count
    }

    /// Number of currently cached per-device GPU resource sets.
    #[inline]
    pub fn cached_device_count(&self) -> usize {
        self.devices.len()
    }

    /// Simulates active cliff splash particles in compute (0.00 ms early-out when 0 emitters).
    pub fn encode_compute(
        &mut self,
        ctx: &GpuExtensionFrameCtx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        input: &CliffSplashFrameInput,
    ) {
        let active = input.relief.as_ref().is_some_and(|r| {
            input.enabled
                && input.elevation_enabled
                && input.map_2d_morph < 0.25
                && !r.cliff_emitters.is_empty()
        });
        if !active {
            if let Some(dev) = self.devices.get_mut(&ctx.device_key) {
                dev.active_emitter_count = 0;
            }
            self.last_active_emitter_count = 0;
            return;
        }
        let dev = self
            .devices
            .get_or_insert_with(&ctx.device_key, CliffSplashDeviceState::new);
        dev.encode_compute(ctx, encoder, input);
        self.last_active_emitter_count = dev.active_emitter_count;
    }

    /// Draws all live cliff splash plumes in a single `draw_indirect` call inside `render_transparent`.
    pub fn render_transparent(
        &mut self,
        ctx: &GpuExtensionFrameCtx<'_>,
        pass: &mut wgpu::RenderPass<'_>,
        input: &CliffSplashFrameInput,
    ) {
        if !input.enabled || !input.elevation_enabled || input.map_2d_morph >= 0.25 {
            self.devices.prune_dead();
            return;
        }
        let Some(dev) = self.devices.get_mut(&ctx.device_key) else {
            return;
        };
        dev.render_transparent(ctx, pass, input);
    }
}
