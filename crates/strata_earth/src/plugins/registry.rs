use std::any::Any;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use strata_render::scene3d::{
    RetainedCameraUniforms, RetainedDynamicMesh, RetainedEnvironmentAssets,
    RetainedOceanSurface, RetainedParticleLayer, RetainedTileInstance, RetainedTileTexture,
};

use crate::ocean::OceanWavesPlugin;
use crate::precipitation::PrecipitationPlugin;

use super::{
    CelestialPlugin, CityLightsPlugin, EarthDynamicOverlayContext, EarthOceanContext,
    EarthParticleContext, EarthPluginFrameContext, EarthPluginHooks, EarthTextureInjector,
    EarthTileBuildContext, EarthWorldBuildContext, EarthWorldSyncContext, SatellitesPlugin,
    WeatherPlugin,
};

/// Extensible plugin trait for `strata_earth` world rendering and mid-work injection.
pub trait EarthPlugin: Send + 'static {
    /// Stable unique identifier (e.g. `"city_lights"`, `"precipitation"`, `"ocean_waves"`).
    fn id(&self) -> &'static str;

    /// Declares which pipeline stages this plugin participates in (unused stages incur zero cost).
    fn hooks(&self) -> EarthPluginHooks {
        EarthPluginHooks::empty()
    }

    /// Runtime enable toggle. Disabled plugins are skipped during pipeline execution.
    fn is_enabled(&self) -> bool {
        true
    }

    /// Updates the plugin's runtime enabled state.
    fn set_enabled(&mut self, _enabled: bool) {}

    /// Returns `true` if this plugin needs the background [`crate::surface_field::SurfaceDistanceField`].
    fn requires_surface_distance_field(&self) -> bool {
        false
    }

    /// Returns `true` while the plugin needs continuous per-frame animation ticks.
    fn wants_animation_tick(&self, _ctx: &EarthPluginFrameContext<'_>) -> bool {
        false
    }

    /// Advances animated state by `dt_s` seconds; returning `true` schedules redraws.
    fn on_tick(&mut self, _dt_s: f64, _ctx: &EarthPluginFrameContext<'_>) -> bool {
        false
    }

    /// Modifies camera, sun/moon lighting, sky, or shader intensities before rendering.
    fn on_prepare_camera(
        &mut self,
        _ctx: &EarthPluginFrameContext<'_>,
        _camera: &mut RetainedCameraUniforms,
    ) {
    }

    /// Inspects or replaces planetary/space GPU environment assets (`land_mask`, clouds, stars, skybox).
    fn on_prepare_environment(
        &mut self,
        _ctx: &EarthPluginFrameContext<'_>,
        _env: &mut RetainedEnvironmentAssets,
    ) {
    }

    /// Mid-work per-tile interception prior to resolution/meshing.
    fn on_tile_begin(&mut self, _ctx: &mut EarthTileBuildContext<'_>) {}

    /// Mid-work per-tile interception right after `RetainedTileInstance` construction.
    fn on_tile_instance(
        &mut self,
        _ctx: &EarthTileBuildContext<'_>,
        _instance: &mut RetainedTileInstance,
        _textures: &mut EarthTextureInjector<'_>,
    ) {
    }

    /// Mid-work world-assembly hook after terrain leaves are built and before freezing the frame.
    fn on_world_build(&mut self, _ctx: &mut EarthWorldBuildContext<'_>) {}

    /// Fast O(1) dynamic mesh emission hook invoked during world builds and animations.
    fn on_dynamic_overlays(
        &mut self,
        _ctx: &mut EarthDynamicOverlayContext<'_>,
        _dynamic_meshes: &mut Vec<RetainedDynamicMesh>,
    ) {
    }

    /// Fast O(1) GPU-instanced 2D camera-local particle volume emission hook (zero CPU meshing).
    fn on_particle_layers(
        &mut self,
        _ctx: &mut EarthParticleContext<'_>,
        _layers: &mut Vec<RetainedParticleLayer>,
        _textures: &mut Vec<Arc<RetainedTileTexture>>,
    ) {
    }

    /// Fast O(1) GPU-native ocean wave spectrum emission hook (zero CPU ocean polygon meshing).
    fn on_ocean_surface(
        &mut self,
        _ctx: &mut EarthOceanContext<'_>,
    ) -> Option<RetainedOceanSurface> {
        None
    }

    /// Synchronizes plugin-managed [`crate::world::EarthWorld`] objects for the current frame.
    ///
    /// Returning `true` signals [`crate::worker::EarthViewport`] to republish GPU geo instances.
    fn on_world_sync(&mut self, _ctx: &mut EarthWorldSyncContext<'_>) -> bool {
        false
    }

    /// Invoked when a `WORLD_SYNC` plugin is disabled or removed so it can despawn its objects cleanly.
    ///
    /// Returning `true` signals [`crate::worker::EarthViewport`] to republish GPU geo instances.
    fn on_world_cleanup(&mut self, _world: &mut crate::world::EarthWorld) -> bool {
        false
    }

    /// Optional read-only downcast handle for host inspection.
    fn as_any(&self) -> Option<&dyn Any> {
        None
    }

    /// Optional mutable downcast handle for runtime plugin configuration.
    fn as_any_mut(&mut self) -> Option<&mut dyn Any> {
        None
    }
}

pub(crate) struct SharedPluginSlot {
    pub(crate) id: &'static str,
    pub(crate) hooks: AtomicU32,
    pub(crate) enabled: AtomicBool,
    pub(crate) inner: Mutex<Box<dyn EarthPlugin>>,
}

impl SharedPluginSlot {
    fn new(plugin: Box<dyn EarthPlugin>) -> Self {
        let id = plugin.id();
        let hooks = AtomicU32::new(plugin.hooks().bits());
        let enabled = AtomicBool::new(plugin.is_enabled());
        Self {
            id,
            hooks,
            enabled,
            inner: Mutex::new(plugin),
        }
    }
}

struct RegistryInner {
    slots: Vec<Arc<SharedPluginSlot>>,
    hooks_union: u32,
}

impl RegistryInner {
    fn recompute_union(&mut self) {
        let mut u = 0u32;
        for s in &self.slots {
            if s.enabled.load(Ordering::Relaxed) {
                u |= s.hooks.load(Ordering::Relaxed);
            }
        }
        self.hooks_union = u;
    }
}

/// Shareable, thread-safe ordered registry of [`EarthPlugin`] instances.
#[derive(Clone)]
pub struct EarthPluginRegistry {
    inner: Arc<RwLock<RegistryInner>>,
    active_hooks_union: Arc<AtomicU32>,
    revision: Arc<AtomicU64>,
}

impl Default for EarthPluginRegistry {
    fn default() -> Self {
        Self::standard()
    }
}

impl EarthPluginRegistry {
    /// Creates an empty plugin registry with no built-in plugins attached.
    pub fn empty() -> Self {
        Self {
            inner: Arc::new(RwLock::new(RegistryInner {
                slots: Vec::new(),
                hooks_union: 0,
            })),
            active_hooks_union: Arc::new(AtomicU32::new(0)),
            revision: Arc::new(AtomicU64::new(1)),
        }
    }

    /// Creates the default plugin stack matching built-in Earth rendering features
    /// (`CelestialPlugin`, `CityLightsPlugin`, `WeatherPlugin`, `PrecipitationPlugin`,
    /// `SatellitesPlugin`, `OceanWavesPlugin`) with zero visual or performance degradation.
    pub fn standard() -> Self {
        let reg = Self::empty();
        reg.register(CelestialPlugin::default());
        reg.register(CityLightsPlugin::default());
        reg.register(WeatherPlugin::default());
        reg.register(PrecipitationPlugin::default());
        reg.register(SatellitesPlugin::default());
        reg.register(OceanWavesPlugin::default());
        reg
    }

    /// Monotonically incremented whenever plugins are registered, removed, or toggled.
    #[inline]
    pub fn revision(&self) -> u64 {
        self.revision.load(Ordering::Acquire)
    }

    #[inline]
    pub fn active_hooks(&self) -> EarthPluginHooks {
        EarthPluginHooks::from_bits_truncate(self.active_hooks_union.load(Ordering::Acquire))
    }

    fn sync_header(&self, guard: &mut RegistryInner) {
        guard.recompute_union();
        self.active_hooks_union
            .store(guard.hooks_union, Ordering::Release);
        self.revision.fetch_add(1, Ordering::AcqRel);
    }

    /// Registers `plugin`, replacing any existing plugin with the same `id()` in-place or appending.
    pub fn register<P: EarthPlugin>(&self, plugin: P) {
        self.register_boxed(Box::new(plugin));
    }

    /// Registers a boxed plugin, replacing any existing plugin with the same `id()`.
    pub fn register_boxed(&self, plugin: Box<dyn EarthPlugin>) {
        let slot = Arc::new(SharedPluginSlot::new(plugin));
        if let Ok(mut guard) = self.inner.write() {
            if let Some(pos) = guard.slots.iter().position(|s| s.id == slot.id) {
                guard.slots[pos] = slot;
            } else {
                guard.slots.push(slot);
            }
            self.sync_header(&mut guard);
        }
    }

    /// Inserts `plugin` immediately before `target_id` (or appends if `target_id` is absent).
    pub fn insert_before<P: EarthPlugin>(&self, target_id: &str, plugin: P) {
        let slot = Arc::new(SharedPluginSlot::new(Box::new(plugin)));
        if let Ok(mut guard) = self.inner.write() {
            guard.slots.retain(|s| s.id != slot.id);
            if let Some(pos) = guard.slots.iter().position(|s| s.id == target_id) {
                guard.slots.insert(pos, slot);
            } else {
                guard.slots.push(slot);
            }
            self.sync_header(&mut guard);
        }
    }

    /// Removes the plugin with `id`, returning `true` if one was removed.
    pub fn remove(&self, id: &str) -> bool {
        if let Ok(mut guard) = self.inner.write() {
            let before = guard.slots.len();
            guard.slots.retain(|s| s.id != id);
            let removed = guard.slots.len() != before;
            if removed {
                self.sync_header(&mut guard);
            }
            return removed;
        }
        false
    }

    pub fn contains(&self, id: &str) -> bool {
        self.inner
            .read()
            .map(|g| g.slots.iter().any(|s| s.id == id))
            .unwrap_or(false)
    }

    pub fn is_enabled(&self, id: &str) -> Option<bool> {
        let guard = self.inner.read().ok()?;
        let slot = guard.slots.iter().find(|s| s.id == id)?;
        Some(slot.enabled.load(Ordering::Acquire))
    }

    pub fn is_active(&self, id: &str) -> bool {
        self.is_enabled(id).unwrap_or(false)
    }

    /// Enables or disables a registered plugin by `id`, returning `true` if found.
    pub fn set_enabled(&self, id: &str, enabled: bool) -> bool {
        let slot = match self.inner.read() {
            Ok(guard) => guard.slots.iter().find(|s| s.id == id).cloned(),
            Err(_) => None,
        };
        let Some(slot) = slot else {
            return false;
        };
        if let Ok(mut plugin) = slot.inner.lock() {
            plugin.set_enabled(enabled);
            slot.enabled.store(enabled, Ordering::Release);
        }
        if let Ok(mut guard) = self.inner.write() {
            self.sync_header(&mut guard);
        }
        true
    }

    pub fn list_ids(&self) -> Vec<(&'static str, bool)> {
        self.inner
            .read()
            .map(|g| {
                g.slots
                    .iter()
                    .map(|s| (s.id, s.enabled.load(Ordering::Acquire)))
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Borrows a concrete plugin `T` by `id` for inspection.
    pub fn with_plugin<T: 'static, R>(&self, id: &str, f: impl FnOnce(&T) -> R) -> Option<R> {
        let slot = {
            let guard = self.inner.read().ok()?;
            guard.slots.iter().find(|s| s.id == id).cloned()?
        };
        let plugin = slot.inner.lock().ok()?;
        let typed = plugin.as_any()?.downcast_ref::<T>()?;
        Some(f(typed))
    }

    /// Borrows a concrete plugin `T` mutably by `id` and bumps registry revision on update.
    pub fn with_plugin_mut<T: 'static, R>(
        &self,
        id: &str,
        f: impl FnOnce(&mut T) -> R,
    ) -> Option<R> {
        let slot = {
            let guard = self.inner.read().ok()?;
            guard.slots.iter().find(|s| s.id == id).cloned()?
        };
        let out = {
            let mut plugin = slot.inner.lock().ok()?;
            let typed = plugin.as_any_mut()?.downcast_mut::<T>()?;
            let res = f(typed);
            slot.enabled.store(plugin.is_enabled(), Ordering::Release);
            slot.hooks.store(plugin.hooks().bits(), Ordering::Release);
            res
        };
        if let Ok(mut guard) = self.inner.write() {
            self.sync_header(&mut guard);
        }
        Some(out)
    }

    fn collect_matching_slots(&self, hook: EarthPluginHooks) -> Vec<Arc<SharedPluginSlot>> {
        if !self.active_hooks().intersects(hook) {
            return Vec::new();
        }
        let Ok(guard) = self.inner.read() else {
            return Vec::new();
        };
        guard
            .slots
            .iter()
            .filter(|s| {
                s.enabled.load(Ordering::Relaxed)
                    && (s.hooks.load(Ordering::Relaxed) & hook.bits()) != 0
            })
            .cloned()
            .collect()
    }

    pub(crate) fn any_wants_animation_tick(&self, ctx: &EarthPluginFrameContext<'_>) -> bool {
        let slots = self.collect_matching_slots(EarthPluginHooks::TICK);
        for slot in slots {
            if let Ok(plugin) = slot.inner.lock() {
                if plugin.wants_animation_tick(ctx) {
                    return true;
                }
            }
        }
        false
    }

    /// Runs `on_tick` across all tick-enabled plugins, distinguishing CPU dynamic-overlay/camera
    /// ticks from zero-mesh GPU particle and GPU ocean ticks so precipitation and ocean animation
    /// never trigger unnecessary satellite/overlay rebuilds.
    pub(crate) fn run_tick_detailed(
        &self,
        dt_s: f64,
        ctx: &EarthPluginFrameContext<'_>,
    ) -> (bool, bool, bool) {
        let slots = self.collect_matching_slots(EarthPluginHooks::TICK);
        let mut other_dirty = false;
        let mut particle_dirty = false;
        let mut ocean_dirty = false;
        for slot in slots {
            let hooks = EarthPluginHooks::from_bits_truncate(slot.hooks.load(Ordering::Relaxed));
            if let Ok(mut plugin) = slot.inner.lock() {
                if plugin.on_tick(dt_s, ctx) {
                    let touches_other = hooks
                        .intersects(EarthPluginHooks::DYNAMIC_OVERLAYS | EarthPluginHooks::CAMERA);
                    if touches_other {
                        other_dirty = true;
                    } else {
                        let is_p = hooks.intersects(EarthPluginHooks::PARTICLES);
                        let is_o = hooks.intersects(EarthPluginHooks::OCEAN);
                        if is_p {
                            particle_dirty = true;
                        }
                        if is_o {
                            ocean_dirty = true;
                        }
                        if !is_p && !is_o && !hooks.intersects(EarthPluginHooks::WORLD_SYNC) {
                            other_dirty = true;
                        }
                    }
                }
            }
        }
        (other_dirty, particle_dirty, ocean_dirty)
    }

    pub(crate) fn run_prepare_camera(
        &self,
        ctx: &EarthPluginFrameContext<'_>,
        camera: &mut RetainedCameraUniforms,
    ) {
        let slots = self.collect_matching_slots(EarthPluginHooks::CAMERA);
        for slot in slots {
            if let Ok(mut plugin) = slot.inner.lock() {
                plugin.on_prepare_camera(ctx, camera);
            }
        }
    }

    pub(crate) fn run_prepare_environment(
        &self,
        ctx: &EarthPluginFrameContext<'_>,
        env: &mut RetainedEnvironmentAssets,
    ) {
        let slots = self.collect_matching_slots(EarthPluginHooks::ENVIRONMENT);
        for slot in slots {
            if let Ok(mut plugin) = slot.inner.lock() {
                plugin.on_prepare_environment(ctx, env);
            }
        }
    }

    pub(crate) fn has_tile_hooks(&self) -> bool {
        self.active_hooks().intersects(EarthPluginHooks::TILE)
    }

    pub(crate) fn run_tile_begin_batch(&self, contexts: &mut [EarthTileBuildContext<'_>]) {
        let slots = self.collect_matching_slots(EarthPluginHooks::TILE);
        for slot in slots {
            if let Ok(mut plugin) = slot.inner.lock() {
                for ctx in contexts.iter_mut() {
                    plugin.on_tile_begin(ctx);
                }
            }
        }
    }

    pub(crate) fn run_tile_instance_batch(
        &self,
        contexts: &[EarthTileBuildContext<'_>],
        instances: &mut [RetainedTileInstance],
        textures: &mut EarthTextureInjector<'_>,
    ) {
        let slots = self.collect_matching_slots(EarthPluginHooks::TILE);
        for slot in slots {
            if let Ok(mut plugin) = slot.inner.lock() {
                for (ctx, inst) in contexts.iter().zip(instances.iter_mut()) {
                    plugin.on_tile_instance(ctx, inst, textures);
                }
            }
        }
    }

    pub(crate) fn run_world_build(&self, ctx: &mut EarthWorldBuildContext<'_>) {
        let slots = self.collect_matching_slots(EarthPluginHooks::WORLD_BUILD);
        for slot in slots {
            if let Ok(mut plugin) = slot.inner.lock() {
                plugin.on_world_build(ctx);
            }
        }
    }

    pub(crate) fn run_dynamic_overlays(
        &self,
        ctx: &mut EarthDynamicOverlayContext<'_>,
        dynamic_meshes: &mut Vec<RetainedDynamicMesh>,
    ) {
        let slots = self.collect_matching_slots(EarthPluginHooks::DYNAMIC_OVERLAYS);
        for slot in slots {
            if let Ok(mut plugin) = slot.inner.lock() {
                plugin.on_dynamic_overlays(ctx, dynamic_meshes);
            }
        }
    }

    pub(crate) fn run_particle_layers(
        &self,
        ctx: &mut EarthParticleContext<'_>,
        layers: &mut Vec<RetainedParticleLayer>,
        textures: &mut Vec<Arc<RetainedTileTexture>>,
    ) {
        let slots = self.collect_matching_slots(EarthPluginHooks::PARTICLES);
        for slot in slots {
            if let Ok(mut plugin) = slot.inner.lock() {
                plugin.on_particle_layers(ctx, layers, textures);
            }
        }
    }

    pub(crate) fn run_ocean_surface(
        &self,
        ctx: &mut EarthOceanContext<'_>,
    ) -> Option<RetainedOceanSurface> {
        let slots = self.collect_matching_slots(EarthPluginHooks::OCEAN);
        let mut out = None;
        for slot in slots {
            if let Ok(mut plugin) = slot.inner.lock() {
                if let Some(surf) = plugin.on_ocean_surface(ctx) {
                    out = Some(surf);
                }
            }
        }
        out
    }

    /// Returns `true` if any currently enabled plugin requires the background [`crate::surface_field::SurfaceDistanceField`].
    pub(crate) fn any_requires_surface_distance_field(&self) -> bool {
        let slots = self.collect_matching_slots(EarthPluginHooks::ALL);
        for slot in slots {
            if let Ok(plugin) = slot.inner.lock() {
                if plugin.requires_surface_distance_field() {
                    return true;
                }
            }
        }
        false
    }

    /// Runs [`EarthPlugin::on_world_sync`] across all active `WORLD_SYNC` plugins.
    pub(crate) fn run_world_sync(&self, ctx: &mut EarthWorldSyncContext<'_>) -> bool {
        let slots = self.collect_matching_slots(EarthPluginHooks::WORLD_SYNC);
        let mut dirty = false;
        for slot in slots {
            if let Ok(mut plugin) = slot.inner.lock() {
                if plugin.on_world_sync(ctx) {
                    dirty = true;
                }
            }
        }
        dirty
    }

    /// Runs [`EarthPlugin::on_world_cleanup`] for a specific registered plugin `id` (regardless of enabled flag).
    pub(crate) fn run_world_cleanup_for(
        &self,
        id: &str,
        world: &mut crate::world::EarthWorld,
    ) -> bool {
        let slot = self
            .inner
            .read()
            .ok()
            .and_then(|guard| guard.slots.iter().find(|s| s.id == id).cloned());
        if let Some(slot) = slot {
            let hooks = EarthPluginHooks::from_bits_truncate(slot.hooks.load(Ordering::Relaxed));
            if hooks.intersects(EarthPluginHooks::WORLD_SYNC) {
                if let Ok(mut plugin) = slot.inner.lock() {
                    return plugin.on_world_cleanup(world);
                }
            }
        }
        false
    }

    /// Runs [`EarthPlugin::on_world_cleanup`] for every `WORLD_SYNC` plugin currently registered.
    pub(crate) fn run_world_cleanup_all(&self, world: &mut crate::world::EarthWorld) -> bool {
        let slots: Vec<Arc<SharedPluginSlot>> = self
            .inner
            .read()
            .ok()
            .map(|guard| guard.slots.clone())
            .unwrap_or_default();
        let mut dirty = false;
        for slot in slots {
            let hooks = EarthPluginHooks::from_bits_truncate(slot.hooks.load(Ordering::Relaxed));
            if hooks.intersects(EarthPluginHooks::WORLD_SYNC) {
                if let Ok(mut plugin) = slot.inner.lock() {
                    if plugin.on_world_cleanup(world) {
                        dirty = true;
                    }
                }
            }
        }
        dirty
    }
}
