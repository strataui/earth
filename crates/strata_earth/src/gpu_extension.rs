//! Unified [`GpuSceneExtension`] for `strata-earth`, combining:
//! 1. [`GpuOceanPass`] — 3-cascade Stockham FFT compute ocean + camera-centered radial CDLOD mesh
//! 2. [`GpuCliffSplashPass`] — GPU-compute volumetric coastal cliff wave splashes (`draw_indirect`)
//! 3. [`GpuShipImpostorPass`] — 1-draw-call instanced 8-angle far-ship impostors + Kelvin wakes

use std::sync::{Arc, RwLock};

use strata_render::gpu_ext::{GpuExtensionFrameCtx, GpuSceneExtension};
use strata_render::wgpu;

use crate::gpu_ocean::{GpuOceanPass, OceanGpuFrameInput};
use crate::gpu_splashes::{CliffSplashFrameInput, GpuCliffSplashPass};
use crate::ship_impostors::{GpuShipImpostorPass, ShipImpostorFrameInput};

/// Lock-minimal shared frame snapshot written by [`crate::worker::EarthViewport`] and read
/// on the render thread by [`EarthGpuExtension`].
#[derive(Clone, Default)]
pub struct EarthGpuFrameState {
    pub ocean: OceanGpuFrameInput,
    pub splashes: CliffSplashFrameInput,
    pub impostors: ShipImpostorFrameInput,
}

/// Unified low-level WGPU extension attached to `EarthViewport`'s `RetainedScene3D`.
pub struct EarthGpuExtension {
    state: Arc<RwLock<EarthGpuFrameState>>,
    ocean: GpuOceanPass,
    splashes: GpuCliffSplashPass,
    impostors: GpuShipImpostorPass,
}

impl EarthGpuExtension {
    pub fn new(state: Arc<RwLock<EarthGpuFrameState>>) -> Self {
        Self {
            state,
            ocean: GpuOceanPass::new(),
            splashes: GpuCliffSplashPass::new(),
            impostors: GpuShipImpostorPass::new(),
        }
    }

    #[inline]
    fn snapshot(&self) -> EarthGpuFrameState {
        self.state
            .read()
            .map(|g| g.clone())
            .unwrap_or_default()
    }
}

impl GpuSceneExtension for EarthGpuExtension {
    fn label(&self) -> &str {
        "strata_earth_gpu_extension"
    }

    fn encode_compute(
        &mut self,
        ctx: &GpuExtensionFrameCtx<'_>,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        let frame = self.snapshot();
        self.ocean.encode_compute(ctx, encoder, &frame.ocean);
        self.splashes.encode_compute(ctx, encoder, &frame.splashes);
    }

    fn render_water(
        &mut self,
        ctx: &GpuExtensionFrameCtx<'_>,
        pass: &mut wgpu::RenderPass<'_>,
    ) {
        let frame = self.snapshot();
        self.ocean.render_water(ctx, pass, &frame.ocean);
    }

    fn render_transparent(
        &mut self,
        ctx: &GpuExtensionFrameCtx<'_>,
        pass: &mut wgpu::RenderPass<'_>,
    ) {
        let frame = self.snapshot();
        self.splashes.render_transparent(ctx, pass, &frame.splashes);
        self.impostors
            .render_transparent(ctx, pass, &frame.impostors);
    }

    fn is_animating(&self) -> bool {
        let frame = self.snapshot();
        let ocean_active = frame.ocean.enabled && frame.ocean.map_2d_morph < 0.92;
        let splash_active = frame.splashes.enabled
            && frame.splashes.elevation_enabled
            && frame.splashes.map_2d_morph < 0.25
            && frame
                .splashes
                .relief
                .as_ref()
                .is_some_and(|r| !r.cliff_emitters.is_empty());
        let impostor_active =
            frame.impostors.map_2d_morph < 0.85 && !frame.impostors.instances.is_empty();
        ocean_active || splash_active || impostor_active
    }
}
