use std::collections::{HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::time::Instant;

use super::cache::{CachedTileData, TileDataKey};
use super::provider::ElevationEncoding;
use super::source::TileError;
use super::transport::NetworkTileStats;
use crate::geodesy::{tile_bounds_mercator, TileKey};

/// every scheduling decision.
pub const FETCH_WEIGHT_COARSE_ELEVATION: f64 = 340_000.0;
/// Coarse base imagery (`z <= 9`) keeps continents and coastlines coloured while detail loads.
pub const FETCH_WEIGHT_COARSE_IMAGERY: f64 = 290_000.0;
/// Visible DEM tiles (`z >= 11`) lead fine imagery so geometry never trails texture refinement.
pub const FETCH_WEIGHT_FINE_ELEVATION: f64 = 260_000.0;
/// Fine base imagery (`z >= 10`).
pub const FETCH_WEIGHT_FINE_IMAGERY: f64 = 200_000.0;
/// Night-lights overlay tiles.
pub const FETCH_WEIGHT_NIGHT_LIGHTS: f64 = 50_000.0;
/// Total concurrent streaming tile fetch workers spawned by [`NetworkTileSource`].
pub const FETCH_WORKER_COUNT: usize = 12;
/// Fetch workers reserved exclusively for elevation tiles so a burst of fine imagery requests
/// can never stall heightmap streaming.
pub const ELEVATION_LANE_WORKERS: usize = 4;
/// Fetch workers reserved for non-elevation (imagery / night-lights) tiles so slow DEM servers
/// can never hijack imagery sockets — even when elevation tiles are enqueued earlier in the frame.
pub const IMAGERY_LANE_WORKERS: usize = 4;
/// Coarsest ancestor level pre-warmed when a DEM tile misses every cache.
pub(super) const ELEVATION_PREWARM_MIN_LEVEL: u8 = 6;

/// Scheduling lane assigned to a streaming tile fetch worker thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TileWorkerLane {
    /// Dedicated elevation-only lane (never blocked by imagery bursts).
    ElevationOnly,
    /// Dedicated imagery/overlay lane (never blocked by slow DEM servers).
    ImageryOnly,
    /// General best-score lane across all tile kinds.
    General,
}

impl TileWorkerLane {
    #[inline]
    pub fn for_worker(worker_idx: usize) -> Self {
        if worker_idx < ELEVATION_LANE_WORKERS {
            Self::ElevationOnly
        } else if worker_idx < ELEVATION_LANE_WORKERS + IMAGERY_LANE_WORKERS {
            Self::ImageryOnly
        } else {
            Self::General
        }
    }

    /// Short 4-character lane badge for compact HUD/debug tables.
    #[inline]
    pub fn short_label(self) -> &'static str {
        match self {
            Self::ElevationOnly => "DEM*",
            Self::ImageryOnly => "IMG*",
            Self::General => "ANY ",
        }
    }
}

/// Scheduling weight of a tile fetch. Elevation tasks only exist while the heightmap is
/// enabled, so this makes the priority model elevation-first exactly when it matters.
pub fn fetch_kind_weight(is_elevation: bool, is_night: bool, level: u8) -> f64 {
    if is_elevation {
        if level <= 10 {
            FETCH_WEIGHT_COARSE_ELEVATION
        } else {
            FETCH_WEIGHT_FINE_ELEVATION
        }
    } else if is_night {
        FETCH_WEIGHT_NIGHT_LIGHTS
    } else if level <= 9 {
        FETCH_WEIGHT_COARSE_IMAGERY
    } else {
        FETCH_WEIGHT_FINE_IMAGERY
    }
}

/// Classification of a streaming tile fetch request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TileFetchKind {
    Imagery,
    Elevation,
    NightLights,
}

impl TileFetchKind {
    #[inline]
    fn from_data_key(key: TileDataKey) -> Self {
        match key {
            TileDataKey::Imagery(_) => Self::Imagery,
            TileDataKey::Elevation(_) => Self::Elevation,
            TileDataKey::NightLights(_) => Self::NightLights,
        }
    }

    /// Short 3-character tag for compact HUD/debug tables.
    #[inline]
    pub fn short_label(self) -> &'static str {
        match self {
            Self::Imagery => "IMG",
            Self::Elevation => "DEM",
            Self::NightLights => "NGT",
        }
    }
}

/// Terminal outcome of a completed background tile fetch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TileFetchOutcome {
    NetworkOk,
    DiskHit,
    NotFoundOrPlaceholder,
    Error,
}

impl TileFetchOutcome {
    /// Short 3-4 character tag for compact HUD/debug tables.
    #[inline]
    pub fn short_label(self) -> &'static str {
        match self {
            Self::NetworkOk => "NET",
            Self::DiskHit => "DSK",
            Self::NotFoundOrPlaceholder => "404",
            Self::Error => "ERR",
        }
    }
}

/// Snapshot of a tile fetch currently executing on a background worker thread.
#[derive(Debug, Clone, PartialEq)]
pub struct InFlightTileFetch {
    pub worker_idx: usize,
    pub lane: TileWorkerLane,
    pub elevation_lane: bool,
    pub kind: TileFetchKind,
    pub tile: TileKey,
    pub score: f64,
    pub kind_weight: f64,
    pub norm_dist: f64,
    pub from_disk_queue: bool,
    pub elapsed_ms: u32,
    pub url: String,
}

/// Snapshot of a pending tile fetch waiting in the priority queue.
#[derive(Debug, Clone, PartialEq)]
pub struct QueuedTileFetch {
    pub kind: TileFetchKind,
    pub tile: TileKey,
    pub score: f64,
    pub kind_weight: f64,
    pub norm_dist: f64,
    pub from_disk_queue: bool,
    pub age_ms: u32,
}

/// Snapshot of a recently completed tile fetch.
#[derive(Debug, Clone, PartialEq)]
pub struct CompletedTileFetch {
    pub seq: u64,
    pub worker_idx: usize,
    pub kind: TileFetchKind,
    pub tile: TileKey,
    pub outcome: TileFetchOutcome,
    pub duration_ms: u32,
    pub bytes: usize,
    pub finished_ago_ms: u32,
    pub detail: String,
}

/// Live streaming fetch telemetry snapshot from [`NetworkTileSource`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TileFetchDebugSnapshot {
    pub generation: u64,
    pub worker_count: usize,
    pub elevation_lane_workers: usize,
    pub imagery_lane_workers: usize,
    pub focus_lat: f64,
    pub focus_lon: f64,
    pub focus_alt_m: f64,
    pub queued_imagery: usize,
    pub queued_elevation: usize,
    pub queued_night: usize,
    pub stats: NetworkTileStats,
    pub completed_network_ok: u64,
    pub completed_disk_hits: u64,
    pub completed_not_found: u64,
    pub completed_errors: u64,
    pub total_bytes_received: u64,
    pub last_frame_cancelled: usize,
    pub in_flight: Vec<InFlightTileFetch>,
    pub top_queued: Vec<QueuedTileFetch>,
    pub recent: Vec<CompletedTileFetch>,
}

pub(super) const MAX_RECENT_FETCH_RECORDS: usize = 32;

pub(super) struct FetchTask {
    pub(super) key: TileDataKey,
    pub(super) tile: TileKey,
    pub(super) kind_weight: f64,
    pub(super) generation: u64,
    pub(super) provider_gen: u64,
    pub(super) url: String,
    pub(super) is_elevation: bool,
    pub(super) is_disk_hit: bool,
    pub(super) elevation_encoding: ElevationEncoding,
    pub(super) disk_cache_path: Option<PathBuf>,
    pub(super) enqueued_at: Instant,
}

pub(super) struct ActiveWorkerFetch {
    pub(super) worker_idx: usize,
    pub(super) lane: TileWorkerLane,
    pub(super) key: TileDataKey,
    pub(super) tile: TileKey,
    pub(super) score: f64,
    pub(super) kind_weight: f64,
    pub(super) norm_dist: f64,
    pub(super) from_disk_queue: bool,
    pub(super) started_at: Instant,
    pub(super) url: String,
}

pub(super) struct CompletedFetchRecord {
    pub(super) seq: u64,
    pub(super) worker_idx: usize,
    pub(super) key: TileDataKey,
    pub(super) tile: TileKey,
    pub(super) outcome: TileFetchOutcome,
    pub(super) duration_ms: u32,
    pub(super) bytes: usize,
    pub(super) finished_at: Instant,
    pub(super) detail: String,
}

pub(super) struct DynamicFetchQueue {
    pub(super) tasks: HashMap<TileDataKey, FetchTask>,
    pub(super) in_flight: HashSet<(TileDataKey, u64)>,
    pub(super) not_found_keys: HashSet<(TileDataKey, u64)>,
    pub(super) generation: u64,
    pub(super) imagery_provider_gen: u64,
    pub(super) elev_provider_gen: u64,
    pub(super) focus_lat: f64,
    pub(super) focus_lon: f64,
    pub(super) focus_alt_m: f64,
    pub(super) shutdown: bool,
    pub(super) worker_count: usize,
    pub(super) active_workers: Vec<Option<ActiveWorkerFetch>>,
    pub(super) recent: VecDeque<CompletedFetchRecord>,
    pub(super) completed_seq: u64,
    pub(super) completed_network_ok: u64,
    pub(super) completed_disk_hits: u64,
    pub(super) completed_not_found: u64,
    pub(super) completed_errors: u64,
    pub(super) total_bytes_received: u64,
    pub(super) last_frame_cancelled: usize,
    pub(super) stats_mirror: NetworkTileStats,
}

impl DynamicFetchQueue {
    pub(super) fn new(worker_count: usize) -> Self {
        let count = worker_count.max(1);
        let mut active_workers = Vec::with_capacity(count);
        for _ in 0..count {
            active_workers.push(None);
        }
        Self {
            tasks: HashMap::new(),
            in_flight: HashSet::new(),
            not_found_keys: HashSet::new(),
            generation: 1,
            imagery_provider_gen: 1,
            elev_provider_gen: 1,
            focus_lat: 0.0,
            focus_lon: 0.0,
            focus_alt_m: 1_000_000.0,
            shutdown: false,
            worker_count: count,
            active_workers,
            recent: VecDeque::with_capacity(MAX_RECENT_FETCH_RECORDS),
            completed_seq: 0,
            completed_network_ok: 0,
            completed_disk_hits: 0,
            completed_not_found: 0,
            completed_errors: 0,
            total_bytes_received: 0,
            last_frame_cancelled: 0,
            stats_mirror: NetworkTileStats::default(),
        }
    }

    fn task_score_parts(&self, task: &FetchTask) -> (f64, f64) {
        let gen_score = if task.generation == self.generation {
            1_000_000.0
        } else {
            -100_000.0 * ((self.generation.saturating_sub(task.generation)) as f64).min(10.0)
        };
        let b = tile_bounds_mercator(task.tile);
        let mid_lat = (b.lat0 + b.lat1) * 0.5;
        let mid_lon = (b.lon0 + b.lon1) * 0.5;
        let dlat = (mid_lat - self.focus_lat).abs();
        let mut dlon = (mid_lon - self.focus_lon).abs();
        if dlon > 180.0 {
            dlon = 360.0 - dlon;
        }
        let lon_scale = self.focus_lat.to_radians().cos().abs().max(0.2);
        let ang_dist = dlat.hypot(dlon * lon_scale);
        let view_deg = (self.focus_alt_m.max(100.0) / 6_371_000.0)
            .to_degrees()
            .max(0.02);
        let norm_dist = (ang_dist / view_deg).min(24.0);
        // Keep focus proximity dominant within each tier so close-up center land tiles always
        // outrank distant horizon tiles, while still preferring local stepping-stone ancestors.
        let zoom_bias = -(task.tile.level as f64) * 600.0;
        let score = gen_score + task.kind_weight + zoom_bias - norm_dist * 2_500.0;
        (score, norm_dist)
    }

    fn pick_best_matching(
        &self,
        predicate: impl Fn(TileDataKey, &FetchTask) -> bool,
    ) -> Option<(TileDataKey, f64, f64)> {
        let mut best_key: Option<TileDataKey> = None;
        let mut best_score = f64::NEG_INFINITY;
        let mut best_dist = 0.0;
        for (&k, t) in &self.tasks {
            if !predicate(k, t) {
                continue;
            }
            let (s, d) = self.task_score_parts(t);
            if s > best_score {
                best_score = s;
                best_dist = d;
                best_key = Some(k);
            }
        }
        best_key.map(|k| (k, best_score, best_dist))
    }

    pub(super) fn pop_best_filtered(&mut self, worker_idx: usize, lane: TileWorkerLane) -> Option<FetchTask> {
        let picked = match lane {
            TileWorkerLane::ElevationOnly => self.pick_best_matching(|_, t| t.is_elevation),
            TileWorkerLane::ImageryOnly => self.pick_best_matching(|_, t| !t.is_elevation),
            TileWorkerLane::General => self.pick_best_matching(|_, _| true),
        };
        let (k, best_score, best_dist) = picked?;
        let task = self.tasks.remove(&k)?;
        self.in_flight.insert((k, task.provider_gen));
        if let Some(slot) = self.active_workers.get_mut(worker_idx) {
            *slot = Some(ActiveWorkerFetch {
                worker_idx,
                lane,
                key: k,
                tile: task.tile,
                score: best_score,
                kind_weight: task.kind_weight,
                norm_dist: best_dist,
                from_disk_queue: task.is_disk_hit,
                started_at: Instant::now(),
                url: task.url.clone(),
            });
        }
        Some(task)
    }

    fn snapshot(&self, max_queued: usize, max_recent: usize) -> TileFetchDebugSnapshot {
        let now = Instant::now();
        let mut queued_imagery = 0usize;
        let mut queued_elevation = 0usize;
        let mut queued_night = 0usize;
        let mut scored_queued: Vec<QueuedTileFetch> = if max_queued > 0 {
            Vec::with_capacity(self.tasks.len())
        } else {
            Vec::new()
        };
        for (k, t) in &self.tasks {
            let kind = TileFetchKind::from_data_key(*k);
            match kind {
                TileFetchKind::Imagery => queued_imagery += 1,
                TileFetchKind::Elevation => queued_elevation += 1,
                TileFetchKind::NightLights => queued_night += 1,
            }
            if max_queued > 0 {
                let (score, norm_dist) = self.task_score_parts(t);
                scored_queued.push(QueuedTileFetch {
                    kind,
                    tile: t.tile,
                    score,
                    kind_weight: t.kind_weight,
                    norm_dist,
                    from_disk_queue: t.is_disk_hit,
                    age_ms: now
                        .saturating_duration_since(t.enqueued_at)
                        .as_millis()
                        .min(u32::MAX as u128) as u32,
                });
            }
        }
        if max_queued > 0 && scored_queued.len() > 1 {
            scored_queued.sort_by(|a, b| {
                b.score
                    .partial_cmp(&a.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            scored_queued.truncate(max_queued);
        }

        let mut in_flight = Vec::with_capacity(self.active_workers.len());
        for active in self.active_workers.iter().flatten() {
            in_flight.push(InFlightTileFetch {
                worker_idx: active.worker_idx,
                lane: active.lane,
                elevation_lane: active.lane == TileWorkerLane::ElevationOnly,
                kind: TileFetchKind::from_data_key(active.key),
                tile: active.tile,
                score: active.score,
                kind_weight: active.kind_weight,
                norm_dist: active.norm_dist,
                from_disk_queue: active.from_disk_queue,
                elapsed_ms: now
                    .saturating_duration_since(active.started_at)
                    .as_millis()
                    .min(u32::MAX as u128) as u32,
                url: active.url.clone(),
            });
        }

        let recent_cap = max_recent.min(self.recent.len());
        let mut recent = Vec::with_capacity(recent_cap);
        for rec in self.recent.iter().rev().take(recent_cap) {
            recent.push(CompletedTileFetch {
                seq: rec.seq,
                worker_idx: rec.worker_idx,
                kind: TileFetchKind::from_data_key(rec.key),
                tile: rec.tile,
                outcome: rec.outcome,
                duration_ms: rec.duration_ms,
                bytes: rec.bytes,
                finished_ago_ms: now
                    .saturating_duration_since(rec.finished_at)
                    .as_millis()
                    .min(u32::MAX as u128) as u32,
                detail: rec.detail.clone(),
            });
        }

        let elev_lanes = ELEVATION_LANE_WORKERS.min(self.worker_count);
        let img_lanes = IMAGERY_LANE_WORKERS.min(self.worker_count.saturating_sub(elev_lanes));
        TileFetchDebugSnapshot {
            generation: self.generation,
            worker_count: self.worker_count,
            elevation_lane_workers: elev_lanes,
            imagery_lane_workers: img_lanes,
            focus_lat: self.focus_lat,
            focus_lon: self.focus_lon,
            focus_alt_m: self.focus_alt_m,
            queued_imagery,
            queued_elevation,
            queued_night,
            stats: self.stats_mirror,
            completed_network_ok: self.completed_network_ok,
            completed_disk_hits: self.completed_disk_hits,
            completed_not_found: self.completed_not_found,
            completed_errors: self.completed_errors,
            total_bytes_received: self.total_bytes_received,
            last_frame_cancelled: self.last_frame_cancelled,
            in_flight,
            top_queued: scored_queued,
            recent,
        }
    }
}

/// Thread-safe handle for live inspection of a [`NetworkTileSource`]'s active worker slots,
/// priority queue ordering, and recent fetch completions without blocking on terrain builds.
#[derive(Clone)]
pub struct TileFetchMonitor {
    queue_slot: Arc<RwLock<Arc<(Mutex<DynamicFetchQueue>, Condvar)>>>,
}

impl std::fmt::Debug for TileFetchMonitor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TileFetchMonitor").finish_non_exhaustive()
    }
}

impl TileFetchMonitor {
    pub(super) fn new(queue: Arc<(Mutex<DynamicFetchQueue>, Condvar)>) -> Self {
        Self {
            queue_slot: Arc::new(RwLock::new(queue)),
        }
    }

    pub(super) fn replace_queue(&self, queue: Arc<(Mutex<DynamicFetchQueue>, Condvar)>) {
        if let Ok(mut guard) = self.queue_slot.write() {
            *guard = queue;
        }
    }

    /// Captures a live snapshot of in-flight workers, up to `max_queued` highest-priority pending
    /// requests, and up to `max_recent` most recently completed fetches.
    pub fn snapshot(&self, max_queued: usize, max_recent: usize) -> TileFetchDebugSnapshot {
        let queue = match self.queue_slot.read() {
            Ok(g) => Arc::clone(&*g),
            Err(_) => return TileFetchDebugSnapshot::default(),
        };
        queue
            .0
            .lock()
            .map(|g| g.snapshot(max_queued, max_recent))
            .unwrap_or_default()
    }
}

pub(super) type TileReadyCallback = Arc<dyn Fn() + Send + Sync>;
pub(super) type TileReadySlot = Arc<Mutex<Option<TileReadyCallback>>>;
pub(super) type WorkerResultMsg = (TileDataKey, u64, Result<CachedTileData, TileError>);

