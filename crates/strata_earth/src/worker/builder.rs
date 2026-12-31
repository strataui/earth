use crate::astro::GlobalCloudMapStore;
use crate::geodesy::{is_canonical_2d_morph, retained_camera_uniforms_for_morph, LocalFrame, TileKey};
use crate::plugins::{CachedPluginTexEntry, EarthPlugin, EarthPluginFrameContext, EarthPluginRegistry, WeatherPlugin};
use crate::satellites::SatelliteCatalogStore;
use crate::scene::{sky_gradient, EarthInput, OceanWavesConfig};
use crate::skybox::SpaceSkyboxStore;
use crate::tiles::{TileElevation, TileSource};
use crate::weather_api::{OpenMeteoWeatherProvider, WeatherProvider, WeatherSnapshot};
use crate::world::EarthWorld;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};
use strata_render::camera64::DVec3;
use strata_render::scene3d::{Background3D, RetainedCameraUniforms, RetainedDynamicMesh, RetainedEnvironmentAssets, TileKeyId};
use strata_style::types::Color;
use super::types::{evaluate_base_weather_snapshot, hash_elevation_64, TerrainBuildDebugSummary, stabilized_morph_params, CachedMeshEntry, CachedTexEntry};
use super::elevation::{GroundElevSnapshot, tile_sub_uv_in_ancestor, TileElevMorphState, LastResolvedLeafElev, LastLeafImagery, TileImageryCrossfade};

/// Persistent CPU cache converting visible LOD leaves into GPU-ready tile-local RTC meshes and textures.
pub struct RetainedTerrainBuilder {
    pub(super) meshes: HashMap<(TileKeyId, u32, bool), CachedMeshEntry>,
    pub(super) textures: HashMap<TileKey, CachedTexEntry>,
    pub(super) night_textures: HashMap<TileKey, CachedTexEntry>,
    pub(super) plugin_textures: HashMap<u64, CachedPluginTexEntry>,
    pub(super) cached_elev_arcs: HashMap<TileKey, (u64, Arc<TileElevation>)>,
    pub(super) elev_mean_cache: HashMap<(TileKey, u64), f64>,
    pub(super) tile_elev_morph: HashMap<TileKey, TileElevMorphState>,
    pub(super) last_leaf_elevs: HashMap<TileKey, LastResolvedLeafElev>,
    pub(super) tile_imagery_crossfade: HashMap<TileKey, TileImageryCrossfade>,
    pub(super) prev_frame_leaf_imagery: HashMap<TileKey, LastLeafImagery>,
    pub(super) cur_frame_leaf_imagery: HashMap<TileKey, LastLeafImagery>,
    pub(super) active_crossfade_duration: Option<Duration>,
    pub(super) frame_build_instant: Instant,
    pub(super) elev_rev: u64,
    pub(super) last_elev_content_hash: u64,
    pub(super) ground_snapshot: Option<Arc<RwLock<Arc<GroundElevSnapshot>>>>,
    pub(super) world: Arc<RwLock<EarthWorld>>,
    pub(super) next_tex_id: u64,
    pub(super) next_revision: u64,
    pub(super) frame_counter: u64,
    pub(super) cloud_store: Arc<GlobalCloudMapStore>,
    pub(super) satellite_store: Arc<SatelliteCatalogStore>,
    pub(super) skybox_store: Arc<SpaceSkyboxStore>,
    pub(super) plugins: EarthPluginRegistry,
    pub(super) include_particles: bool,
    pub(super) include_ocean: bool,
    pub(super) weather_provider: Option<Arc<dyn WeatherProvider>>,
    pub(super) building_source: Option<Box<dyn crate::scene::BuildingSource + Send>>,
    pub(super) last_buildings_mesh: Option<Arc<RwLock<Option<RetainedDynamicMesh>>>>,
    pub(super) dynamic_mesh_id_base: u64,
    pub(super) live_weather: OpenMeteoWeatherProvider,
    pub(super) last_plugin_rev: u64,
    pub(super) last_ocean_waves: OceanWavesConfig,
    pub(super) coastal_sdf_worker_state: crate::ocean::CoastalSdfWorkerState,
    pub(super) surface_distance_store: Arc<crate::ocean::CoastalSdfStore>,
    pub(super) surface_distance_enabled: Arc<AtomicBool>,
    pub(super) weather_ids: HashMap<u64, u64>,
    pub(super) weather_rev: u64,
    pub(super) last_cloud_rev: u64,
    pub(super) last_sat_rev: u64,
    pub(super) last_skybox_rev: u64,
    pub(super) cached_env: Option<((u64, u64), Arc<RetainedEnvironmentAssets>)>,
    pub(super) last_build_debug: TerrainBuildDebugSummary,
}

pub(super) static NEXT_BUILDER_TEX_ID_BLOCK: AtomicU64 = AtomicU64::new(1);
pub(super) static NEXT_BUILDER_DYN_MESH_ID_BLOCK: AtomicU64 = AtomicU64::new(0x9E48_0000);

impl std::fmt::Debug for RetainedTerrainBuilder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RetainedTerrainBuilder")
            .field("cached_meshes", &self.meshes.len())
            .field("cached_textures", &self.textures.len())
            .field("cached_night_textures", &self.night_textures.len())
            .field("plugin_textures", &self.plugin_textures.len())
            .field("next_revision", &self.next_revision)
            .finish()
    }
}

impl Default for RetainedTerrainBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl RetainedTerrainBuilder {
    pub fn new() -> Self {
        Self::with_stores(
            Arc::new(GlobalCloudMapStore::new(None, None)),
            Arc::new(SatelliteCatalogStore::new(None, None)),
        )
    }

    pub fn with_cloud_store(cloud_store: Arc<GlobalCloudMapStore>) -> Self {
        Self::with_stores(
            cloud_store,
            Arc::new(SatelliteCatalogStore::new(None, None)),
        )
    }

    pub fn with_stores(
        cloud_store: Arc<GlobalCloudMapStore>,
        satellite_store: Arc<SatelliteCatalogStore>,
    ) -> Self {
        Self::with_all_stores(
            cloud_store,
            satellite_store,
            Arc::new(SpaceSkyboxStore::new(None)),
        )
    }

    pub fn with_all_stores(
        cloud_store: Arc<GlobalCloudMapStore>,
        satellite_store: Arc<SatelliteCatalogStore>,
        skybox_store: Arc<SpaceSkyboxStore>,
    ) -> Self {
        let plugins = EarthPluginRegistry::standard();
        let last_plugin_rev = plugins.revision();
        let next_tex_id = NEXT_BUILDER_TEX_ID_BLOCK.fetch_add(1_000_000_000, Ordering::Relaxed);
        let dynamic_mesh_id_base = NEXT_BUILDER_DYN_MESH_ID_BLOCK.fetch_add(16, Ordering::Relaxed);
        Self {
            meshes: HashMap::new(),
            textures: HashMap::new(),
            night_textures: HashMap::new(),
            plugin_textures: HashMap::new(),
            cached_elev_arcs: HashMap::new(),
            elev_mean_cache: HashMap::new(),
            tile_elev_morph: HashMap::new(),
            last_leaf_elevs: HashMap::new(),
            tile_imagery_crossfade: HashMap::new(),
            prev_frame_leaf_imagery: HashMap::new(),
            cur_frame_leaf_imagery: HashMap::new(),
            active_crossfade_duration: None,
            frame_build_instant: Instant::now(),
            elev_rev: 0,
            last_elev_content_hash: 0,
            ground_snapshot: Some(Arc::new(RwLock::new(Arc::new(
                GroundElevSnapshot::default(),
            )))),
            world: Arc::new(RwLock::new(EarthWorld::new())),
            next_tex_id,
            next_revision: 1,
            frame_counter: 0,
            cloud_store,
            satellite_store,
            skybox_store,
            plugins,
            include_particles: true,
            include_ocean: true,
            weather_provider: None,
            building_source: None,
            last_buildings_mesh: None,
            dynamic_mesh_id_base,
            live_weather: OpenMeteoWeatherProvider::new(),
            last_plugin_rev,
            last_ocean_waves: OceanWavesConfig::default(),
            coastal_sdf_worker_state: crate::ocean::CoastalSdfWorkerState::default(),
            surface_distance_store: Arc::new(crate::ocean::CoastalSdfStore::default()),
            surface_distance_enabled: Arc::new(AtomicBool::new(false)),
            weather_ids: HashMap::new(),
            weather_rev: 0,
            last_cloud_rev: 0,
            last_sat_rev: 0,
            last_skybox_rev: 0,
            cached_env: None,
            last_build_debug: TerrainBuildDebugSummary::default(),
        }
    }

    #[inline]
    pub fn last_build_debug(&self) -> TerrainBuildDebugSummary {
        self.last_build_debug
    }

    #[inline]
    pub fn plugins(&self) -> &EarthPluginRegistry {
        &self.plugins
    }

    pub fn set_plugins(&mut self, plugins: EarthPluginRegistry) {
        self.plugins = plugins;
        self.last_plugin_rev = 0;
        self.cached_env = None;
    }

    pub(crate) fn set_include_particles(&mut self, include: bool) {
        self.include_particles = include;
    }

    pub(crate) fn set_include_ocean(&mut self, include: bool) {
        self.include_ocean = include;
    }

    pub fn set_weather_provider(&mut self, provider: Option<Arc<dyn WeatherProvider>>) {
        self.weather_provider = provider;
    }

    /// Installs or clears a [`crate::scene::BuildingSource`] used when `input.layers.buildings` is `true`.
    pub fn set_building_source(
        &mut self,
        source: Option<Box<dyn crate::scene::BuildingSource + Send>>,
    ) {
        self.building_source = source;
    }

    pub(crate) fn set_last_buildings_mesh(
        &mut self,
        slot: Arc<RwLock<Option<RetainedDynamicMesh>>>,
    ) {
        self.last_buildings_mesh = Some(slot);
    }

    pub(crate) fn set_dynamic_mesh_id_base(&mut self, base: u64) {
        self.dynamic_mesh_id_base = base;
    }

    pub(crate) fn set_deterministic_ids_for_cpu_scene(&mut self) {
        self.next_tex_id = 1;
        self.dynamic_mesh_id_base = 0x9E48_0000;
    }

    pub fn register_plugin<P: EarthPlugin>(&mut self, plugin: P) {
        self.plugins.register(plugin);
    }

    pub fn remove_plugin(&mut self, id: &str) -> bool {
        self.plugins.remove(id)
    }

    pub fn set_plugin_enabled(&mut self, id: &str, enabled: bool) -> bool {
        self.plugins.set_enabled(id, enabled)
    }

    pub(crate) fn set_ground_snapshot(&mut self, snap: Arc<RwLock<Arc<GroundElevSnapshot>>>) {
        self.ground_snapshot = Some(snap);
    }

    pub(crate) fn set_surface_distance_store(&mut self, store: Arc<crate::ocean::CoastalSdfStore>) {
        self.surface_distance_store = store;
    }

    pub(crate) fn set_surface_distance_enabled(&mut self, enabled: Arc<AtomicBool>) {
        self.surface_distance_enabled = enabled;
    }

    /// Returns the latest published [`crate::surface_field::SurfaceDistanceField`], if available.
    pub fn surface_distance_field(&self) -> Option<crate::surface_field::SurfaceDistanceField> {
        self.surface_distance_store
            .snapshot()
            .map(|s| s.field.clone())
    }

    pub(crate) fn set_world(&mut self, world: Arc<RwLock<EarthWorld>>) {
        self.world = world;
    }

    pub fn sample_ground_elevation_m(&self, lat_deg: f64, lon_deg: f64) -> f64 {
        let snap = self
            .ground_snapshot
            .as_ref()
            .and_then(|s| s.read().ok().map(|g| Arc::clone(&*g)));
        snap.map(|g| g.sample_elevation_m(lat_deg, lon_deg))
            .unwrap_or(0.0)
    }

    /// Computes the average heightmap altitude in metres for `key` from already-loaded DEM
    /// tiles (or their nearest loaded ancestor over `key`'s exact UV footprint), returning
    /// `0.0` (sea level) whenever `elevation_enabled == false` or no DEM tile is loaded yet.
    ///
    /// Never triggers network I/O (`peek_cached_elevation` only).
    pub(crate) fn tile_average_altitude_m(
        &mut self,
        key: TileKey,
        elevation_enabled: bool,
        source: &dyn TileSource,
    ) -> f64 {
        if !elevation_enabled {
            return 0.0;
        }
        let mut probe = key;
        loop {
            if let Some((h, elev_arc)) = self.cached_elev_arcs.get(&probe) {
                let h_val = *h;
                let elev_arc = Arc::clone(elev_arc);
                return if probe == key {
                    *self
                        .elev_mean_cache
                        .entry((probe, h_val))
                        .or_insert_with(|| elev_arc.average_elevation_m())
                } else {
                    let (u0, v0, u1, v1) = tile_sub_uv_in_ancestor(key, probe);
                    elev_arc.average_elevation_in_uv_rect_m(u0, v0, u1, v1)
                };
            }
            if let Some(elev) = source.peek_cached_elevation(probe) {
                let h_val = hash_elevation_64(Some(&elev));
                let elev_arc = Arc::new(elev);
                self.cached_elev_arcs
                    .insert(probe, (h_val, Arc::clone(&elev_arc)));
                return if probe == key {
                    let mean = elev_arc.average_elevation_m();
                    self.elev_mean_cache.insert((probe, h_val), mean);
                    mean
                } else {
                    let (u0, v0, u1, v1) = tile_sub_uv_in_ancestor(key, probe);
                    elev_arc.average_elevation_in_uv_rect_m(u0, v0, u1, v1)
                };
            }
            let Some(parent) = probe.parent() else {
                break;
            };
            probe = parent;
        }
        0.0
    }

    /// Clears cached GPU tile textures (and optionally elevation meshes) when switching tile providers.
    pub fn clear_provider_caches(&mut self, clear_elevation: bool) {
        self.textures.clear();
        self.night_textures.clear();
        self.plugin_textures.clear();
        self.tile_imagery_crossfade.clear();
        self.prev_frame_leaf_imagery.clear();
        self.cur_frame_leaf_imagery.clear();
        if clear_elevation {
            self.meshes.clear();
            self.cached_elev_arcs.clear();
            self.elev_mean_cache.clear();
            self.tile_elev_morph.clear();
            self.last_leaf_elevs.clear();
            self.elev_rev = self.elev_rev.wrapping_add(1);
            self.last_elev_content_hash = 0;
            if let Some(ref snap_lock) = self.ground_snapshot {
                let fresh = Arc::new(GroundElevSnapshot::default());
                let old = if let Ok(mut guard) = snap_lock.write() {
                    Some(std::mem::replace(&mut *guard, fresh))
                } else {
                    None
                };
                drop(old);
            }
        }
    }

    #[inline]
    pub fn cloud_revision(&self) -> u64 {
        self.cloud_store.snapshot().0
    }

    #[inline]
    pub fn last_built_cloud_rev(&self) -> u64 {
        self.last_cloud_rev
    }

    /// Returns `true` while any visible tile is mid-way through a smooth 250 ms DEM morph-in.
    #[inline]
    pub fn has_active_elev_morphs(&self) -> bool {
        !self.tile_elev_morph.is_empty()
    }

    /// Returns `true` while any visible tile is mid-way through a smooth GPU imagery crossfade.
    #[inline]
    pub fn has_active_imagery_crossfades(&self) -> bool {
        !self.tile_imagery_crossfade.is_empty()
    }

    /// Monotonically increasing revision bumped whenever resolved elevation data changes.
    #[inline]
    pub fn elev_revision(&self) -> u64 {
        self.elev_rev
    }

    /// Returns `true` when neither background cloudmap/skybox/satellites/plugins nor ocean waves require rebuilding.
    pub fn frame_cache_valid_for_fast_path(&self, input: &EarthInput) -> bool {
        if !self.tile_elev_morph.is_empty() || !self.tile_imagery_crossfade.is_empty() {
            return false;
        }
        if self.last_plugin_rev != self.plugins.revision() {
            return false;
        }
        if self.last_ocean_waves != input.ocean_waves {
            return false;
        }
        if self.last_cloud_rev != self.cloud_store.snapshot().0 {
            return false;
        }
        if self.last_skybox_rev != self.skybox_store.snapshot().0 {
            return false;
        }
        if input.space.satellites_visible && self.last_sat_rev != self.satellite_store.snapshot().0
        {
            return false;
        }
        true
    }

    pub(crate) fn base_camera_from_input(input: &EarthInput) -> RetainedCameraUniforms {
        let ll = input.low_level_state();
        let map_t = ll.map_2d_morph as f64;
        let mut cam = input.camera;
        if map_t > 1e-4 {
            cam.focus.lat_deg = cam.focus.lat_deg.clamp(-85.051129, 85.051129);
            let [ex, ey, ez] = cam.eye_offset_m;
            let dist = (ex * ex + ey * ey + ez * ez).sqrt().max(cam.altitude_m());
            cam.eye_offset_m = [
                ex * (1.0 - map_t),
                ey * (1.0 - map_t),
                ez + (dist - ez) * map_t,
            ];
            cam.aim_offset_m = [
                cam.aim_offset_m[0] * (1.0 - map_t),
                cam.aim_offset_m[1] * (1.0 - map_t),
                cam.aim_offset_m[2] * (1.0 - map_t),
            ];
        }
        let morph_flat_t = ll.local_25d_blend.max(ll.map_2d_morph).clamp(0.0, 1.0);
        let lighting_25d = (ll.local_25d_blend * (1.0 - ll.map_2d_morph)).clamp(0.0, 1.0);
        let mut bg = sky_gradient(input.daylight);
        if map_t > 1e-4 {
            let k = (1.0 - map_t as f32).clamp(0.0, 1.0);
            let scale_col = |c: Color| {
                let to_u8 = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
                Color::rgba(
                    to_u8(c.r() * k),
                    to_u8(c.g() * k),
                    to_u8(c.b() * k),
                    to_u8(c.a()),
                )
            };
            bg = match bg {
                Background3D::VerticalGradient { top, bottom } => Background3D::VerticalGradient {
                    top: scale_col(top),
                    bottom: scale_col(bottom),
                },
                Background3D::Solid(c) => Background3D::Solid(scale_col(c)),
                other => other,
            };
        }
        let sun_color = [1.0, 0.97, 0.92];
        let ambient_color = [0.16, 0.19, 0.24];
        let up_override = if is_canonical_2d_morph(map_t) {
            None
        } else {
            input.camera_up_ecef.map(|u| {
                let u0 = DVec3::new(u[0], u[1], u[2]);
                if map_t > 1e-4 {
                    let target_north = LocalFrame::at(cam.focus.lat_deg, cam.focus.lon_deg).north;
                    let blended = DVec3::new(
                        u0.x + (target_north.x - u0.x) * map_t,
                        u0.y + (target_north.y - u0.y) * map_t,
                        u0.z + (target_north.z - u0.z) * map_t,
                    );
                    if blended.length() > 1e-6 {
                        blended.normalize()
                    } else {
                        target_north
                    }
                } else {
                    u0
                }
            })
        };
        let morph =
            stabilized_morph_params(cam.focus, morph_flat_t as f64, map_t, input.tile_projection);
        let mut u = retained_camera_uniforms_for_morph(
            &cam,
            morph,
            up_override,
            input.viewport.width as f64,
            input.viewport.height as f64,
            [0.577_350_26, 0.577_350_26, 0.577_350_26],
            sun_color,
            ambient_color,
            bg,
        );
        u.local_25d_blend = lighting_25d;
        u.map_2d_morph = ll.map_2d_morph.clamp(0.0, 1.0);
        u.day_night_strength = 0.0;
        u.city_lights_intensity = 0.0;
        u.sun_visible = false;
        u.moon_visible = false;
        u.stars_visible = false;
        u.stars_intensity = 0.0;
        u.skybox_intensity = 0.0;
        u.cloud_layer_opacity = 0.0;
        u.local_cloud_opacity = 0.0;
        u.cloud_lon_offset_rad = 0.0;
        u.time_s = input.weather.weather_time_s as f32;
        u
    }

    pub fn camera_from_input_with_plugins_weather_and_ground(
        input: &EarthInput,
        plugins: &EarthPluginRegistry,
        time_s: f64,
        overlay_rev: u64,
        is_dragging: bool,
        weather_snapshot: Option<WeatherSnapshot>,
        ground_elevation_m: f64,
    ) -> RetainedCameraUniforms {
        let mut u = Self::base_camera_from_input(input);
        let ctx = EarthPluginFrameContext {
            input,
            low_level: input.low_level_state(),
            altitude_m: input.camera.altitude_m(),
            ground_elevation_m,
            time_s,
            overlay_rev,
            is_dragging,
            weather_snapshot,
        };
        plugins.run_prepare_camera(&ctx, &mut u);
        u
    }

    pub fn camera_from_input_with_plugins_and_weather(
        input: &EarthInput,
        plugins: &EarthPluginRegistry,
        time_s: f64,
        overlay_rev: u64,
        is_dragging: bool,
        weather_snapshot: Option<WeatherSnapshot>,
    ) -> RetainedCameraUniforms {
        Self::camera_from_input_with_plugins_weather_and_ground(
            input,
            plugins,
            time_s,
            overlay_rev,
            is_dragging,
            weather_snapshot,
            0.0,
        )
    }

    pub fn camera_from_input_with_plugins(
        input: &EarthInput,
        plugins: &EarthPluginRegistry,
        time_s: f64,
        overlay_rev: u64,
        is_dragging: bool,
    ) -> RetainedCameraUniforms {
        let weather_snapshot = evaluate_base_weather_snapshot(input, 0.0, None, None);
        Self::camera_from_input_with_plugins_and_weather(
            input,
            plugins,
            time_s,
            overlay_rev,
            is_dragging,
            weather_snapshot,
        )
    }

    pub fn camera_from_input(input: &EarthInput) -> RetainedCameraUniforms {
        let mut u = Self::base_camera_from_input(input);
        let weather_snapshot = evaluate_base_weather_snapshot(input, 0.0, None, None);
        let ctx = EarthPluginFrameContext {
            input,
            low_level: input.low_level_state(),
            altitude_m: input.camera.altitude_m(),
            ground_elevation_m: 0.0,
            time_s: input.weather.weather_time_s,
            overlay_rev: 0,
            is_dragging: false,
            weather_snapshot,
        };
        crate::plugins::CelestialPlugin::default().on_prepare_camera(&ctx, &mut u);
        crate::plugins::CityLightsPlugin::default().on_prepare_camera(&ctx, &mut u);
        WeatherPlugin::default().on_prepare_camera(&ctx, &mut u);
        u
    }
}
