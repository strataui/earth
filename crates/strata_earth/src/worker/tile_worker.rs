use crate::astro::GlobalCloudMapStore;
use crate::geodesy::{is_canonical_2d_morph, TileProjection, CANONICAL_2D_MORPH_THRESHOLD};
use crate::plugins::EarthPluginRegistry;
use crate::satellites::SatelliteCatalogStore;
use crate::scene::EarthInput;
use crate::skybox::SpaceSkyboxStore;
use crate::tiles::{TileProviderConfig, TileSource};
use crate::weather_api::WeatherProvider;
use crate::world::EarthWorld;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread::JoinHandle;
use std::time::Duration;
use strata_render::scene3d::{RetainedDynamicMesh, RetainedScene3D};
use super::types::{TerrainBuildDebugSummary, EarthFetchDebugSnapshot};
use super::elevation::{GroundElevSnapshot, tile_grid_x, tile_grid_y};
use super::builder::{RetainedTerrainBuilder, NEXT_BUILDER_DYN_MESH_ID_BLOCK};

pub(super) struct WorkerShared {
    pub(super) latest_input: Option<(u64, EarthInput, f32)>,
    pub(super) last_dispatched: Option<(u64, EarthInput, f32)>,
    pub(super) pending_provider: Option<(TileProviderConfig, bool)>,
    pub(super) pending_source: Option<Box<dyn TileSource + Send>>,
    pub(super) pending_weather_provider: Option<Option<Arc<dyn WeatherProvider>>>,
    pub(super) pending_building_source: Option<Option<Box<dyn crate::scene::BuildingSource + Send>>>,
    pub(super) provider_gen: u64,
    pub(super) aux_gen: u64,
    pub(super) shutdown: bool,
    pub(super) stats: EarthViewportStats,
    pub(super) last_build_debug: TerrainBuildDebugSummary,
}

/// Asynchronous statistics exposed by [`EarthTileWorker`] and [`EarthViewport`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EarthViewportStats {
    pub camera_updates: u64,
    pub worker_builds: u64,
    pub mesh_cache_hits: u64,
    pub mesh_cache_misses: u64,
    pub last_visible_tiles: usize,
    pub ancestor_fallbacks: usize,
}

/// Background worker thread that processes coalesced camera snapshots into retained GPU frames.
pub struct EarthTileWorker {
    pub(super) shared: Arc<(Mutex<WorkerShared>, Condvar)>,
    pub(super) completed_seq: Arc<AtomicU64>,
    pub(super) satellite_store: Arc<SatelliteCatalogStore>,
    pub(super) ground_snapshot: Arc<RwLock<Arc<GroundElevSnapshot>>>,
    pub(super) surface_distance_store: Arc<crate::ocean::CoastalSdfStore>,
    pub(super) surface_distance_enabled: Arc<AtomicBool>,
    pub(super) last_buildings_mesh: Arc<RwLock<Option<RetainedDynamicMesh>>>,
    pub(super) fetch_monitor: Arc<RwLock<Option<Arc<crate::tiles::TileFetchMonitor>>>>,
    pub(super) dynamic_mesh_id_base: u64,
    pub(super) thread: Option<JoinHandle<()>>,
    pub(super) next_seq: u64,
}

impl EarthTileWorker {
    pub fn spawn(
        retained: RetainedScene3D,
        source: Box<dyn TileSource + Send>,
        wakeup: Option<Arc<dyn Fn() + Send + Sync>>,
    ) -> Self {
        Self::spawn_with_plugins(retained, source, wakeup, EarthPluginRegistry::standard())
    }

    pub fn spawn_with_plugins(
        retained: RetainedScene3D,
        source: Box<dyn TileSource + Send>,
        wakeup: Option<Arc<dyn Fn() + Send + Sync>>,
        plugins: EarthPluginRegistry,
    ) -> Self {
        Self::spawn_with_plugins_and_world(
            retained,
            source,
            wakeup,
            plugins,
            Arc::new(RwLock::new(EarthWorld::new())),
        )
    }

    pub fn spawn_with_plugins_and_world(
        retained: RetainedScene3D,
        mut source: Box<dyn TileSource + Send>,
        wakeup: Option<Arc<dyn Fn() + Send + Sync>>,
        plugins: EarthPluginRegistry,
        world: Arc<RwLock<EarthWorld>>,
    ) -> Self {
        let shared = Arc::new((
            Mutex::new(WorkerShared {
                latest_input: None,
                last_dispatched: None,
                pending_provider: None,
                pending_source: None,
                pending_weather_provider: None,
                pending_building_source: None,
                provider_gen: 0,
                aux_gen: 0,
                shutdown: false,
                stats: EarthViewportStats::default(),
                last_build_debug: TerrainBuildDebugSummary::default(),
            }),
            Condvar::new(),
        ));
        let completed_seq = Arc::new(AtomicU64::new(0));
        let ground_snapshot = Arc::new(RwLock::new(Arc::new(GroundElevSnapshot::default())));
        let surface_distance_store = Arc::new(crate::ocean::CoastalSdfStore::default());
        let surface_distance_enabled = Arc::new(AtomicBool::new(false));
        let last_buildings_mesh = Arc::new(RwLock::new(None));
        let fetch_monitor = Arc::new(RwLock::new(source.fetch_monitor()));
        let dynamic_mesh_id_base = NEXT_BUILDER_DYN_MESH_ID_BLOCK.fetch_add(16, Ordering::Relaxed);
        let shared_bg = Arc::clone(&shared);
        let shared_env = Arc::clone(&shared);
        let completed_bg = Arc::clone(&completed_seq);
        let ground_snapshot_bg = Arc::clone(&ground_snapshot);
        let surface_distance_store_bg = Arc::clone(&surface_distance_store);
        let surface_distance_enabled_bg = Arc::clone(&surface_distance_enabled);
        let last_buildings_bg = Arc::clone(&last_buildings_mesh);
        let fetch_monitor_bg = Arc::clone(&fetch_monitor);
        let world_bg = Arc::clone(&world);
        let env_wakeup_outer = wakeup.clone();
        let env_wakeup: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
            {
                let (lock, cv) = &*shared_env;
                if let Ok(mut guard) = lock.lock() {
                    if guard.latest_input.is_none() {
                        if let Some((seq, ref inp, idle_f)) = guard.last_dispatched {
                            guard.latest_input = Some((seq, inp.clone(), idle_f));
                            cv.notify_one();
                        }
                    }
                }
            }
            if let Some(ref w) = env_wakeup_outer {
                w();
            }
        });
        source.set_tile_ready_callback(Some(Arc::clone(&env_wakeup)));
        let tile_wakeup = Arc::clone(&env_wakeup);
        let cloud_store = Arc::new(GlobalCloudMapStore::new(
            None,
            Some(Arc::clone(&env_wakeup)),
        ));
        let satellite_store = Arc::new(SatelliteCatalogStore::new(
            None,
            Some(Arc::clone(&env_wakeup)),
        ));
        let skybox_store = Arc::new(SpaceSkyboxStore::new(Some(env_wakeup)));
        let sat_store_worker = Arc::clone(&satellite_store);

        let handle = std::thread::Builder::new()
            .name("strata-earth-worker".to_string())
            .spawn(move || {
                let mut builder = RetainedTerrainBuilder::with_all_stores(
                    cloud_store,
                    sat_store_worker,
                    skybox_store,
                );
                builder.set_plugins(plugins);
                // Main-thread EarthViewport emits camera-locked 144 Hz particle layers & GPU ocean uniforms synchronously.
                builder.set_include_particles(false);
                builder.set_include_ocean(false);
                builder.set_ground_snapshot(ground_snapshot_bg);
                builder.set_surface_distance_store(surface_distance_store_bg);
                builder.set_surface_distance_enabled(surface_distance_enabled_bg);
                builder.set_last_buildings_mesh(last_buildings_bg);
                builder.set_dynamic_mesh_id_base(dynamic_mesh_id_base);
                builder.set_world(world_bg);
                let mut geom_rev = 0u64;
                let mut seen_provider_gen = 0u64;
                let mut seen_aux_gen = 0u64;
                let mut last_canonical_2d: Option<bool> = None;
                loop {
                    let (
                        seq,
                        input,
                        idle_factor,
                        provider_update,
                        source_update,
                        weather_provider_update,
                        building_source_update,
                    ) = {
                        let (lock, cv) = &*shared_bg;
                        let mut guard = lock.lock().unwrap();
                        while guard.latest_input.is_none() && !guard.shutdown {
                            if builder.has_active_elev_morphs()
                                || builder.has_active_imagery_crossfades()
                            {
                                let (g, wait_res) =
                                    cv.wait_timeout(guard, Duration::from_millis(16)).unwrap();
                                guard = g;
                                if wait_res.timed_out()
                                    && guard.latest_input.is_none()
                                    && !guard.shutdown
                                {
                                    if let Some((seq, ref inp, idle_f)) = guard.last_dispatched {
                                        guard.latest_input = Some((seq, inp.clone(), idle_f));
                                        break;
                                    }
                                }
                            } else {
                                guard = cv.wait(guard).unwrap();
                            }
                        }
                        if guard.shutdown {
                            return;
                        }
                        let (prov_up, src_up) = if guard.provider_gen != seen_provider_gen {
                            seen_provider_gen = guard.provider_gen;
                            (guard.pending_provider.take(), guard.pending_source.take())
                        } else {
                            (None, None)
                        };
                        let (wp_up, bs_up) = if guard.aux_gen != seen_aux_gen {
                            seen_aux_gen = guard.aux_gen;
                            (
                                guard.pending_weather_provider.take(),
                                guard.pending_building_source.take(),
                            )
                        } else {
                            (None, None)
                        };
                        let triple = guard.latest_input.take().unwrap();
                        (triple.0, triple.1, triple.2, prov_up, src_up, wp_up, bs_up)
                    };

                    if let Some(mut new_src) = source_update {
                        new_src.set_tile_ready_callback(Some(Arc::clone(&tile_wakeup)));
                        if let Ok(mut mon) = fetch_monitor_bg.write() {
                            *mon = new_src.fetch_monitor();
                        }
                        source = new_src;
                        builder.clear_provider_caches(true);
                    } else if let Some((cfg, clear_elev)) = provider_update {
                        let _ = source.set_provider(&cfg);
                        builder.clear_provider_caches(clear_elev);
                    }
                    if let Some(wp) = weather_provider_update {
                        builder.set_weather_provider(wp);
                    }
                    if let Some(bs) = building_source_update {
                        builder.set_building_source(bs);
                    }

                    geom_rev += 1;
                    let start_geo_rev = retained.geo_revision();
                    let ll_now = input.low_level_state();
                    let is_canon_2d = is_canonical_2d_morph(ll_now.map_2d_morph as f64)
                        && (ll_now.local_25d_blend.max(ll_now.map_2d_morph) as f64)
                            >= CANONICAL_2D_MORPH_THRESHOLD;
                    let (mut frame, build_stats) = builder.build_frame_with_idle(
                        &input,
                        source.as_mut(),
                        geom_rev,
                        true,
                        idle_factor,
                    );
                    let mut build_debug = builder.last_build_debug();
                    Arc::make_mut(&mut frame).geo_revision = start_geo_rev;
                    if last_canonical_2d.is_some_and(|prev| prev != is_canon_2d) {
                        retained.update_terrain_with_camera_preserving_overlays(frame);
                    } else {
                        retained.update_terrain_preserving_camera(frame);
                    }
                    last_canonical_2d = Some(is_canon_2d);

                    if let Some(ref wake) = wakeup {
                        wake();
                    }
                    {
                        let (lock, cv) = &*shared_bg;
                        let mut guard = lock.lock().unwrap();
                        guard.stats.worker_builds += 1;
                        guard.stats.mesh_cache_hits += build_stats.mesh_cache_hits as u64;
                        guard.stats.mesh_cache_misses += build_stats.mesh_cache_misses as u64;
                        guard.stats.last_visible_tiles = build_stats.visible_tiles;
                        guard.stats.ancestor_fallbacks += build_stats.ancestor_fallbacks;
                        build_debug.worker_builds = guard.stats.worker_builds;
                        guard.last_build_debug = build_debug;
                        completed_bg.store(seq, Ordering::Release);
                        cv.notify_all();
                    }
                }
            })
            .expect("spawn strata-earth-worker thread");

        Self {
            shared,
            completed_seq,
            satellite_store,
            ground_snapshot,
            surface_distance_store,
            surface_distance_enabled,
            last_buildings_mesh,
            fetch_monitor,
            dynamic_mesh_id_base,
            thread: Some(handle),
            next_seq: 0,
        }
    }

    #[inline]
    pub(crate) fn dynamic_mesh_id_base(&self) -> u64 {
        self.dynamic_mesh_id_base
    }

    #[inline]
    pub(crate) fn set_surface_distance_field_enabled(&self, enabled: bool) -> bool {
        self.surface_distance_enabled
            .swap(enabled, Ordering::AcqRel)
            != enabled
    }

    #[inline]
    pub(crate) fn surface_distance_field_enabled(&self) -> bool {
        self.surface_distance_enabled.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn coastal_sdf_snapshot(&self) -> Option<Arc<crate::ocean::CoastalSdfSnapshot>> {
        self.surface_distance_store.snapshot()
    }

    #[inline]
    pub(crate) fn surface_distance_field(
        &self,
    ) -> Option<crate::surface_field::SurfaceDistanceField> {
        self.surface_distance_store
            .snapshot()
            .map(|s| s.field.clone())
    }

    #[inline]
    pub(crate) fn surface_distance_refinement_pending(&self) -> bool {
        self.surface_distance_store.refinement_pending()
    }

    #[inline]
    pub(crate) fn sample_water_weight_fallback(
        &self,
        lat_deg: f64,
        lon_deg: f64,
        elev_m: f64,
        projection: TileProjection,
    ) -> f32 {
        if let Some(img) = self.surface_distance_store.imagery_index() {
            let gx = tile_grid_x(lon_deg);
            let gy = tile_grid_y(projection, lat_deg);
            crate::ocean::classify_non_land_water_indexed(
                lat_deg,
                lon_deg,
                gx,
                gy,
                elev_m,
                Some(&img),
            )
        } else {
            crate::ocean::classify_non_land_water(lat_deg, lon_deg, elev_m, None)
        }
    }

    pub(crate) fn last_buildings_mesh(&self) -> Option<RetainedDynamicMesh> {
        self.last_buildings_mesh.read().ok().and_then(|g| g.clone())
    }

    /// Propagates a [`WeatherProvider`] update to the background tile worker's [`RetainedTerrainBuilder`].
    pub fn set_weather_provider(&mut self, provider: Option<Arc<dyn WeatherProvider>>) {
        let (lock, cv) = &*self.shared;
        if let Ok(mut guard) = lock.lock() {
            guard.pending_weather_provider = Some(provider);
            guard.aux_gen = guard.aux_gen.wrapping_add(1);
            if guard.latest_input.is_none() {
                if let Some((seq, ref inp, idle_f)) = guard.last_dispatched {
                    guard.latest_input = Some((seq, inp.clone(), idle_f));
                }
            }
            cv.notify_one();
        }
    }

    /// Propagates a [`crate::scene::BuildingSource`] update to the background tile worker's [`RetainedTerrainBuilder`].
    pub fn set_building_source(
        &mut self,
        source: Option<Box<dyn crate::scene::BuildingSource + Send>>,
    ) {
        let (lock, cv) = &*self.shared;
        if let Ok(mut guard) = lock.lock() {
            guard.pending_building_source = Some(source);
            guard.aux_gen = guard.aux_gen.wrapping_add(1);
            if guard.latest_input.is_none() {
                if let Some((seq, ref inp, idle_f)) = guard.last_dispatched {
                    guard.latest_input = Some((seq, inp.clone(), idle_f));
                }
            }
            cv.notify_one();
        }
    }

    /// Samples terrain height in metres above WGS84 from the latest worker frame's elevation tiles.
    pub fn sample_ground_elevation_m(&self, lat_deg: f64, lon_deg: f64) -> f64 {
        let snap = self.ground_snapshot.read().ok().map(|s| Arc::clone(&*s));
        snap.map(|s| s.sample_elevation_m(lat_deg, lon_deg))
            .unwrap_or(0.0)
    }

    /// Switches the active [`TileProviderConfig`] on the background tile source and clears stale GPU textures.
    pub fn set_tile_provider(&mut self, config: TileProviderConfig, clear_elevation: bool) {
        let (lock, cv) = &*self.shared;
        if let Ok(mut guard) = lock.lock() {
            guard.pending_provider = Some((config, clear_elevation));
            guard.pending_source = None;
            guard.provider_gen = guard.provider_gen.wrapping_add(1);
            if guard.latest_input.is_none() {
                if let Some((seq, ref inp, idle_f)) = guard.last_dispatched {
                    guard.latest_input = Some((seq, inp.clone(), idle_f));
                }
            }
            cv.notify_one();
        }
    }

    /// Replaces the background [`TileSource`] completely and clears all cached GPU meshes & textures.
    pub fn set_tile_source(&mut self, source: Box<dyn TileSource + Send>) {
        let (lock, cv) = &*self.shared;
        if let Ok(mut guard) = lock.lock() {
            guard.pending_source = Some(source);
            guard.pending_provider = None;
            guard.provider_gen = guard.provider_gen.wrapping_add(1);
            if guard.latest_input.is_none() {
                if let Some((seq, ref inp, idle_f)) = guard.last_dispatched {
                    guard.latest_input = Some((seq, inp.clone(), idle_f));
                }
            }
            cv.notify_one();
        }
    }

    /// Queues `input` for background LOD traversal + tile assembly with explicit `idle_factor` (`0.0..=1.0`).
    pub fn request_update_with_idle(&mut self, input: EarthInput, idle_factor: f32) -> u64 {
        self.next_seq += 1;
        let seq = self.next_seq;
        let clamped_idle = idle_factor.clamp(0.0, 1.0);
        let (lock, cv) = &*self.shared;
        if let Ok(mut guard) = lock.lock() {
            guard.last_dispatched = Some((seq, input.clone(), clamped_idle));
            guard.latest_input = Some((seq, input, clamped_idle));
            guard.stats.camera_updates += 1;
            cv.notify_one();
        }
        seq
    }

    /// Queues `input` for background LOD traversal + tile assembly, coalescing any unstarted request.
    pub fn request_update(&mut self, input: EarthInput) -> u64 {
        self.request_update_with_idle(input, 0.0)
    }

    pub fn flush(&self) {
        let target = self.next_seq;
        let (lock, cv) = &*self.shared;
        let mut guard = lock.lock().unwrap();
        while self.completed_seq.load(Ordering::Acquire) < target && !guard.shutdown {
            guard = cv.wait(guard).unwrap();
        }
    }

    pub fn stats(&self) -> EarthViewportStats {
        self.shared.0.lock().map(|g| g.stats).unwrap_or_default()
    }

    /// Captures a live terrain-resolution and streaming-fetch debug snapshot without blocking
    /// on in-flight HTTP transfers or terrain worker builds.
    pub fn fetch_debug_snapshot(
        &self,
        max_queued: usize,
        max_recent: usize,
    ) -> EarthFetchDebugSnapshot {
        let terrain = self
            .shared
            .0
            .lock()
            .map(|g| g.last_build_debug)
            .unwrap_or_default();
        let monitor = self.fetch_monitor.read().ok().and_then(|g| g.clone());
        let network = monitor.map(|m| m.snapshot(max_queued, max_recent));
        EarthFetchDebugSnapshot { terrain, network }
    }
}

impl Drop for EarthTileWorker {
    fn drop(&mut self) {
        {
            let (lock, cv) = &*self.shared;
            if let Ok(mut guard) = lock.lock() {
                guard.shutdown = true;
                cv.notify_all();
            }
        }
        if let Some(h) = self.thread.take() {
            let _ = h.join();
        }
    }
}

