//! Unified [`GpuSceneExtension`] for `strata-earth`, combining:
//! 1. [`GpuOceanPass`] — 3-cascade Stockham FFT compute ocean + camera-centered radial CDLOD mesh
//! 2. [`GpuCliffSplashPass`] — GPU-compute volumetric coastal cliff wave splashes (`draw_indirect`)
//! 3. [`GpuShipImpostorPass`] — 1-draw-call instanced 8-angle far-ship impostors + Kelvin wakes

use std::collections::HashMap;
use std::sync::{Arc, RwLock};

use strata_render::gpu_ext::{GpuDeviceKey, GpuExtensionFrameCtx, GpuSceneExtension};
use strata_render::wgpu;

use crate::gpu_ocean::{GpuOceanPass, OceanGpuFrameInput};
use crate::gpu_splashes::{CliffSplashFrameInput, GpuCliffSplashPass};
use crate::ship_impostors::{GpuShipImpostorPass, ShipImpostorFrameInput};

/// Maximum number of concurrently live `wgpu::Device` caches retained per pass before LRU eviction.
const MAX_CACHED_GPU_DEVICES: usize = 8;

struct DeviceCacheEntry<T> {
    key: GpuDeviceKey,
    last_used: u64,
    value: T,
}

/// Multi-device GPU resource cache keyed by [`GpuDeviceKey::id`].
///
/// Automatically prunes entries whose owning renderer/device has been dropped
/// (`!key.is_alive()`) and enforces a bounded LRU cap so ephemeral offscreen devices
/// (screenshots, PDF rasterizers, closed windows) never leak GPU memory or crash on
/// cross-device handle reuse.
pub(crate) struct DeviceResourceCache<T> {
    entries: HashMap<u64, DeviceCacheEntry<T>>,
    use_seq: u64,
}

impl<T> Default for DeviceResourceCache<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> DeviceResourceCache<T> {
    pub(crate) fn new() -> Self {
        Self {
            entries: HashMap::new(),
            use_seq: 0,
        }
    }

    #[inline]
    pub(crate) fn prune_dead(&mut self) {
        self.entries.retain(|_, entry| entry.key.is_alive());
    }

    pub(crate) fn get_or_insert_with(
        &mut self,
        key: &GpuDeviceKey,
        create: impl FnOnce() -> T,
    ) -> &mut T {
        self.prune_dead();
        self.use_seq = self.use_seq.wrapping_add(1);
        let seq = self.use_seq;
        let id = key.id();
        if !self.entries.contains_key(&id) {
            if self.entries.len() >= MAX_CACHED_GPU_DEVICES {
                if let Some((&lru_id, _)) = self.entries.iter().min_by_key(|(_, e)| e.last_used) {
                    self.entries.remove(&lru_id);
                }
            }
            self.entries.insert(
                id,
                DeviceCacheEntry {
                    key: key.clone(),
                    last_used: seq,
                    value: create(),
                },
            );
        }
        let entry = self
            .entries
            .get_mut(&id)
            .expect("inserted device cache entry must exist");
        entry.last_used = seq;
        &mut entry.value
    }

    pub(crate) fn get_mut(&mut self, key: &GpuDeviceKey) -> Option<&mut T> {
        self.prune_dead();
        let entry = self.entries.get_mut(&key.id())?;
        self.use_seq = self.use_seq.wrapping_add(1);
        entry.last_used = self.use_seq;
        Some(&mut entry.value)
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub(crate) fn values(&self) -> impl Iterator<Item = &T> {
        self.entries.values().map(|e| &e.value)
    }
}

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

    /// Number of currently cached per-device GPU resource sets for `(ocean, splashes, impostors)`.
    pub fn cached_device_counts(&self) -> (usize, usize, usize) {
        (
            self.ocean.cached_device_count(),
            self.splashes.cached_device_count(),
            self.impostors.cached_device_count(),
        )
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
