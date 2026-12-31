use std::path::PathBuf;
use std::sync::{
    mpsc::{channel, Receiver},
    Arc, Condvar, Mutex,
};
use std::time::Instant;

use super::cache::{LruTileCache, TileDataKey, DEFAULT_MAX_CACHE_BYTES};
use super::fetch_queue::{
    CompletedFetchRecord, DynamicFetchQueue, TileFetchDebugSnapshot, TileFetchMonitor,
    TileFetchOutcome, TileReadySlot, TileWorkerLane, WorkerResultMsg, FETCH_WORKER_COUNT,
    MAX_RECENT_FETCH_RECORDS,
};
use super::provider::{ElevationEncoding, TileElevationPreset, TileProviderConfig, TileProviderPreset};
use super::source::TileError;
use super::transport::{HttpTransport, NetworkTileStats, StandardHttpTransport};

pub const DEFAULT_NASA_BLACK_MARBLE_URL: &str =
    "https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/VIIRS_CityLights_2012/default/GoogleMapsCompatible_Level8/{z}/{y}/{x}.jpg";

/// Non-blocking asynchronous network tile streaming source supporting Slippy XYZ, TMS (`{-y}`),
/// WMTS, and Bing QuadKey (`{quadkey}`) protocols with provider-keyed LRU/disk caches.
pub struct NetworkTileSource {
    pub(super) provider: TileProviderConfig,
    pub(super) imagery_cache_ns: String,
    pub(super) elev_cache_ns: Option<String>,
    pub(super) night_cache_ns: Option<String>,
    pub(super) elevation_url_template: Option<String>,
    pub(super) elevation_max_level: u8,
    pub(super) elevation_encoding: ElevationEncoding,
    pub(super) subdomain_counter: usize,
    pub(super) cache: LruTileCache,
    pub(super) disk_cache_dir: Option<PathBuf>,
    pub(super) transport: Arc<dyn HttpTransport>,
    pub(super) uses_default_transport: bool,
    pub(super) queue: Arc<(Mutex<DynamicFetchQueue>, Condvar)>,
    pub(super) monitor: Arc<TileFetchMonitor>,
    pub(super) results_tx: std::sync::mpsc::Sender<WorkerResultMsg>,
    pub(super) results_rx: Receiver<WorkerResultMsg>,
    pub(super) on_tile_ready: TileReadySlot,
    pub(super) stats: NetworkTileStats,
    pub(super) default_tile_size: u32,
    pub(super) sync_imagery_disk_budget: usize,
    pub(super) sync_elev_disk_budget: usize,
}

impl NetworkTileSource {
    /// Creates a new network tile source targeting the specified imagery URL template.
    pub fn new(imagery_url_template: impl Into<String>) -> Self {
        let tpl: String = imagery_url_template.into();
        let cfg = TileProviderConfig::custom("custom", tpl);
        Self::from_provider(cfg)
    }

    /// Creates a [`NetworkTileSource`] from a [`TileProviderConfig`], applying templates,
    /// subdomains, API keys, custom HTTP headers, and elevation configuration.
    pub fn from_provider(provider: TileProviderConfig) -> Self {
        let mut transport = StandardHttpTransport::new();
        if !provider.headers.is_empty() {
            transport = transport.with_headers(provider.headers.clone());
        }
        Self::from_provider_with_transport(
            provider,
            DEFAULT_MAX_CACHE_BYTES,
            None,
            Arc::new(transport),
            true,
        )
    }

    /// Creates a [`NetworkTileSource`] from a built-in [`TileProviderPreset`].
    pub fn from_preset(preset: TileProviderPreset) -> Self {
        Self::from_provider(TileProviderConfig::preset(preset))
    }

    pub(super) fn from_provider_with_transport(
        provider: TileProviderConfig,
        max_cache_bytes: usize,
        disk_cache_dir: Option<PathBuf>,
        transport: Arc<dyn HttpTransport>,
        uses_default_transport: bool,
    ) -> Self {
        let queue = Arc::new((
            Mutex::new(DynamicFetchQueue::new(FETCH_WORKER_COUNT)),
            Condvar::new(),
        ));
        let monitor = Arc::new(TileFetchMonitor::new(Arc::clone(&queue)));
        let (results_tx, results_rx) = channel::<WorkerResultMsg>();
        let on_tile_ready: TileReadySlot = Arc::new(Mutex::new(None));

        Self::spawn_fetch_workers(
            FETCH_WORKER_COUNT,
            Arc::clone(&queue),
            results_tx.clone(),
            Arc::clone(&transport),
            Arc::clone(&on_tile_ready),
        );

        let imagery_cache_ns = provider.imagery_cache_namespace();
        let elev_cache_ns = provider.elevation_cache_namespace();
        let night_cache_ns = provider.night_cache_namespace();
        let (elevation_url_template, elevation_encoding, elevation_max_level) =
            match provider.elevation.resolve() {
                Some((t, e, z)) => (Some(t), e, z),
                None => (None, ElevationEncoding::RawF32, 20),
            };

        Self {
            provider,
            imagery_cache_ns,
            elev_cache_ns,
            night_cache_ns,
            elevation_url_template,
            elevation_max_level,
            elevation_encoding,
            subdomain_counter: 0,
            cache: LruTileCache::new(max_cache_bytes),
            disk_cache_dir,
            transport,
            uses_default_transport,
            queue,
            monitor,
            results_tx,
            results_rx,
            on_tile_ready,
            stats: NetworkTileStats::default(),
            default_tile_size: 256,
            sync_imagery_disk_budget: usize::MAX,
            sync_elev_disk_budget: usize::MAX,
        }
    }

    /// Convenience constructor targeting standard OpenStreetMap tiles.
    pub fn osm() -> Self {
        Self::from_preset(TileProviderPreset::OpenStreetMap)
            .with_elevation_preset(TileElevationPreset::None)
    }

    /// Convenience constructor targeting open satellite world imagery (ArcGIS World Imagery)
    /// paired with global AWS Terrarium DEM heightmaps and streamed NASA Black Marble (`z=0..=8`).
    pub fn world_satellite_with_terrain() -> Self {
        Self::from_preset(TileProviderPreset::ArcGisWorldImagery)
    }

    /// Convenience constructor targeting Mapbox satellite imagery and Terrain-RGB elevation.
    pub fn mapbox(access_token: &str) -> Self {
        Self::from_provider(
            TileProviderConfig::preset(TileProviderPreset::MapboxSatellite)
                .with_mapbox_elevation(access_token)
                .with_nasa_black_marble(),
        )
    }

    pub(super) fn spawn_fetch_workers(
        worker_count: usize,
        queue: Arc<(Mutex<DynamicFetchQueue>, Condvar)>,
        results_tx: std::sync::mpsc::Sender<WorkerResultMsg>,
        transport: Arc<dyn HttpTransport>,
        on_tile_ready: TileReadySlot,
    ) {
        for idx in 0..worker_count.max(1) {
            let q = Arc::clone(&queue);
            let tx = results_tx.clone();
            let worker_transport = Arc::clone(&transport);
            let worker_ready = Arc::clone(&on_tile_ready);
            let _ = std::thread::Builder::new()
                .name(format!("strata-tile-fetcher-{idx}"))
                .spawn(move || loop {
                    let lane = TileWorkerLane::for_worker(idx);
                    let task = {
                        let (lock, cv) = &*q;
                        let mut guard = match lock.lock() {
                            Ok(g) => g,
                            Err(_) => break,
                        };
                        loop {
                            if guard.shutdown {
                                return;
                            }
                            if let Some(t) = guard.pop_best_filtered(idx, lane) {
                                break t;
                            }
                            guard = match cv.wait(guard) {
                                Ok(g) => g,
                                Err(_) => return,
                            };
                        }
                    };
                    let started_at = Instant::now();
                    let raw_result = Self::process_fetch_task(&worker_transport, &task);
                    let duration_ms = started_at.elapsed().as_millis().min(u32::MAX as u128) as u32;
                    let (result, outcome, bytes, detail) = match raw_result {
                        Ok((data, from_disk, nbytes)) => (
                            Ok(data),
                            if from_disk {
                                TileFetchOutcome::DiskHit
                            } else {
                                TileFetchOutcome::NetworkOk
                            },
                            nbytes,
                            String::new(),
                        ),
                        Err(err) => {
                            let is_404 = matches!(
                                &err,
                                TileError::Transport(msg)
                                    if msg.contains("404") || msg.contains("400") || msg.contains("410")
                            );
                            let short_err = match &err {
                                TileError::Transport(m) | TileError::Decode(m) => {
                                    let trimmed = m.trim();
                                    if trimmed.len() > 72 {
                                        format!("{}...", &trimmed[..72])
                                    } else {
                                        trimmed.to_string()
                                    }
                                }
                                TileError::NotCached => "not cached".to_string(),
                            };
                            (
                                Err(err),
                                if is_404 {
                                    TileFetchOutcome::NotFoundOrPlaceholder
                                } else {
                                    TileFetchOutcome::Error
                                },
                                0,
                                short_err,
                            )
                        }
                    };
                    let ok = result.is_ok();
                    let is_permanent_miss = outcome == TileFetchOutcome::NotFoundOrPlaceholder;
                    if let Ok(mut guard) = q.0.lock() {
                        guard.in_flight.remove(&(task.key, task.provider_gen));
                        if let Some(slot) = guard.active_workers.get_mut(idx) {
                            *slot = None;
                        }
                        if is_permanent_miss {
                            if guard.not_found_keys.len() > 2048 {
                                guard.not_found_keys.clear();
                            }
                            guard.not_found_keys.insert((task.key, task.provider_gen));
                        }
                        guard.completed_seq = guard.completed_seq.wrapping_add(1);
                        let seq = guard.completed_seq;
                        match outcome {
                            TileFetchOutcome::NetworkOk => {
                                guard.completed_network_ok += 1;
                                guard.total_bytes_received += bytes as u64;
                            }
                            TileFetchOutcome::DiskHit => {
                                guard.completed_disk_hits += 1;
                            }
                            TileFetchOutcome::NotFoundOrPlaceholder => {
                                guard.completed_not_found += 1;
                            }
                            TileFetchOutcome::Error => {
                                guard.completed_errors += 1;
                            }
                        }
                        if guard.recent.len() >= MAX_RECENT_FETCH_RECORDS {
                            guard.recent.pop_front();
                        }
                        guard.recent.push_back(CompletedFetchRecord {
                            seq,
                            worker_idx: idx,
                            key: task.key,
                            tile: task.tile,
                            outcome,
                            duration_ms,
                            bytes,
                            finished_at: Instant::now(),
                            detail,
                        });
                    }
                    let _ = tx.send((task.key, task.provider_gen, result));
                    if ok || is_permanent_miss {
                        if let Ok(guard) = worker_ready.lock() {
                            if let Some(ref cb) = *guard {
                                cb();
                            }
                        }
                    }
                });
        }
    }

    pub(super) fn respawn_workers(&mut self, transport: Arc<dyn HttpTransport>) {
        if let Ok(mut guard) = self.queue.0.lock() {
            guard.shutdown = true;
            self.queue.1.notify_all();
        }
        let queue = Arc::new((
            Mutex::new(DynamicFetchQueue::new(FETCH_WORKER_COUNT)),
            Condvar::new(),
        ));
        let (results_tx, results_rx) = channel::<WorkerResultMsg>();
        Self::spawn_fetch_workers(
            FETCH_WORKER_COUNT,
            Arc::clone(&queue),
            results_tx.clone(),
            Arc::clone(&transport),
            Arc::clone(&self.on_tile_ready),
        );
        self.monitor.replace_queue(Arc::clone(&queue));
        self.transport = transport;
        self.queue = queue;
        self.results_tx = results_tx;
        self.results_rx = results_rx;
    }

    /// Fully customizable builder constructor.
    pub fn with_options(
        imagery_url_template: impl Into<String>,
        elevation_url_template: Option<String>,
        elevation_is_terrain_rgb: bool,
        max_cache_bytes: usize,
        disk_cache_dir: Option<PathBuf>,
        transport: Arc<dyn HttpTransport>,
    ) -> Self {
        let elev = match elevation_url_template {
            Some(template) => TileElevationPreset::Custom {
                template,
                encoding: if elevation_is_terrain_rgb {
                    ElevationEncoding::TerrainRgb
                } else {
                    ElevationEncoding::RawF32
                },
                max_level: 20,
            },
            None => TileElevationPreset::None,
        };
        let mut cfg = TileProviderConfig::custom("custom", imagery_url_template);
        cfg.elevation = elev;
        Self::from_provider_with_transport(cfg, max_cache_bytes, disk_cache_dir, transport, false)
    }

    /// Returns the active [`TileProviderConfig`].
    pub fn provider_config(&self) -> &TileProviderConfig {
        &self.provider
    }

    /// Returns the active disk-cache namespace derived from the current imagery provider URL/key.
    pub fn imagery_cache_namespace(&self) -> &str {
        &self.imagery_cache_ns
    }

    /// Switches the active tile provider at runtime, clearing stale imagery/night caches and
    /// isolating disk storage per provider hash while preserving elevation caches when unchanged.
    pub fn apply_provider(&mut self, config: &TileProviderConfig) {
        let imagery_changed = self.provider.imagery_url_template != config.imagery_url_template
            || self.provider.api_key != config.api_key
            || self.provider.subdomains != config.subdomains
            || self.provider.headers != config.headers
            || self.provider.night_lights_url_template != config.night_lights_url_template
            || self.provider.id != config.id;
        let elev_changed = self.provider.elevation != config.elevation
            || self.provider.api_key != config.api_key
            || self.provider.headers != config.headers;

        self.provider = config.clone();
        self.imagery_cache_ns = config.imagery_cache_namespace();
        self.elev_cache_ns = config.elevation_cache_namespace();
        self.night_cache_ns = config.night_cache_namespace();

        let (el_tpl, el_enc, el_max) = match config.elevation.resolve() {
            Some((t, e, z)) => (Some(t), e, z),
            None => (None, ElevationEncoding::RawF32, 20),
        };
        self.elevation_url_template = el_tpl;
        self.elevation_encoding = el_enc;
        self.elevation_max_level = el_max;

        if imagery_changed {
            self.cache.clear_imagery();
            self.cache.clear_night_lights();
        }
        if elev_changed {
            self.cache.clear_elevation();
        }

        if let Ok(mut guard) = self.queue.0.lock() {
            if imagery_changed {
                guard.imagery_provider_gen = guard.imagery_provider_gen.wrapping_add(1).max(1);
                guard
                    .tasks
                    .retain(|k, _| matches!(k, TileDataKey::Elevation(_)));
                guard
                    .not_found_keys
                    .retain(|(k, _)| matches!(k, TileDataKey::Elevation(_)));
            }
            if elev_changed {
                guard.elev_provider_gen = guard.elev_provider_gen.wrapping_add(1).max(1);
                guard
                    .tasks
                    .retain(|k, _| !matches!(k, TileDataKey::Elevation(_)));
                guard
                    .not_found_keys
                    .retain(|(k, _)| !matches!(k, TileDataKey::Elevation(_)));
            }
        }

        if !config.headers.is_empty() && self.uses_default_transport {
            let t = Arc::new(StandardHttpTransport::new().with_headers(config.headers.clone()));
            self.respawn_workers(t);
        } else if self.uses_default_transport && imagery_changed {
            let t = Arc::new(StandardHttpTransport::new());
            self.respawn_workers(t);
        }
        self.poll_completed();
    }

    /// Registers a wakeup callback invoked whenever a downloaded tile finishes decoding.
    pub fn set_on_tile_ready(&mut self, cb: Option<Arc<dyn Fn() + Send + Sync>>) {
        if let Ok(mut guard) = self.on_tile_ready.lock() {
            *guard = cb;
        }
    }

    /// Replaces the active HTTP transport (useful for mock injection in tests).
    pub fn with_transport(mut self, transport: impl HttpTransport) -> Self {
        self.uses_default_transport = false;
        let t: Arc<dyn HttpTransport> = Arc::new(transport);
        self.respawn_workers(t);
        self
    }

    /// Sets the API key / token used in URL template substitutions (`{api_key}`, `{access_token}`).
    pub fn with_api_key(mut self, api_key: impl Into<String>) -> Self {
        self.provider.api_key = Some(api_key.into());
        self.imagery_cache_ns = self.provider.imagery_cache_namespace();
        self.elev_cache_ns = self.provider.elevation_cache_namespace();
        self
    }

    /// Adds a custom HTTP header on outgoing requests (uses `StandardHttpTransport`).
    pub fn with_header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.provider.headers.push((name.into(), value.into()));
        if self.uses_default_transport {
            let t =
                Arc::new(StandardHttpTransport::new().with_headers(self.provider.headers.clone()));
            self.respawn_workers(t);
        }
        self
    }

    /// Sets the on-disk cache directory (automatically namespaced per provider template/key hash).
    pub fn with_disk_cache(mut self, path: impl Into<PathBuf>) -> Self {
        self.disk_cache_dir = Some(path.into());
        self
    }

    /// Configures subdomains for load balancing.
    pub fn with_subdomains(mut self, subdomains: &[&str]) -> Self {
        self.provider.subdomains = subdomains.iter().map(|s| s.to_string()).collect();
        self
    }

    /// Sets the elevation preset cleanly.
    pub fn with_elevation_preset(mut self, preset: TileElevationPreset) -> Self {
        self.provider.elevation = preset;
        let (el_tpl, el_enc, el_max) = match self.provider.elevation.resolve() {
            Some((t, e, z)) => (Some(t), e, z),
            None => (None, ElevationEncoding::RawF32, 20),
        };
        self.elevation_url_template = el_tpl;
        self.elevation_encoding = el_enc;
        self.elevation_max_level = el_max;
        self.elev_cache_ns = self.provider.elevation_cache_namespace();
        self
    }

    /// Sets the elevation URL template.
    pub fn with_elevation(self, template: impl Into<String>, is_terrain_rgb: bool) -> Self {
        let tpl = template.into();
        let enc = if is_terrain_rgb {
            ElevationEncoding::TerrainRgb
        } else {
            ElevationEncoding::RawF32
        };
        self.with_elevation_preset(TileElevationPreset::Custom {
            template: tpl,
            encoding: enc,
            max_level: 20,
        })
    }

    /// Enables public-domain global AWS Terrarium DEM heightmaps (`z=0..15`).
    pub fn with_terrarium_elevation(self) -> Self {
        self.with_elevation_preset(TileElevationPreset::AwsTerrarium)
    }

    /// Configures a streamed multi-resolution night city-lights WMTS/XYZ layer up to `max_level`.
    pub fn with_night_lights(mut self, template: impl Into<String>, max_level: u8) -> Self {
        self.provider.night_lights_url_template = Some(template.into());
        self.provider.night_lights_max_level = max_level;
        self.night_cache_ns = self.provider.night_cache_namespace();
        self
    }

    /// Enables public-domain NASA GIBS VIIRS Black Marble streaming (`z=0..=8`, ~611 m/texel).
    pub fn with_nasa_black_marble(self) -> Self {
        self.with_night_lights(DEFAULT_NASA_BLACK_MARBLE_URL, 8)
    }

    /// Inspects the current network tile statistics.
    pub fn stats(&self) -> NetworkTileStats {
        self.stats
    }

    /// Returns a shared live telemetry handle for inspecting active worker slots,
    /// priority queue ordering, and recent fetch completions from any thread.
    pub fn fetch_monitor(&self) -> Arc<TileFetchMonitor> {
        Arc::clone(&self.monitor)
    }

    /// Captures a live fetch debug snapshot directly from this source.
    pub fn fetch_debug_snapshot(
        &self,
        max_queued: usize,
        max_recent: usize,
    ) -> TileFetchDebugSnapshot {
        self.monitor.snapshot(max_queued, max_recent)
    }

    /// Returns the number of queued tile fetch tasks waiting to start.
    pub fn pending_queue_len(&self) -> usize {
        self.queue.0.lock().map(|g| g.tasks.len()).unwrap_or(0)
    }

    /// Accesses the underlying in-memory LRU cache.
    pub fn cache(&self) -> &LruTileCache {
        &self.cache
    }

}

impl Drop for NetworkTileSource {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.queue.0.lock() {
            guard.shutdown = true;
            self.queue.1.notify_all();
        }
    }
}

