use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use super::cache::{CachedTileData, TileDataKey};
use super::codec::{
    decode_png_to_rgba, decode_terrain_rgb, decode_terrarium, format_tile_url,
    is_unavailable_placeholder_tile, template_requires_api_key,
};
use super::data::{TileElevation, TileImage};
use super::fetch_queue::{
    fetch_kind_weight, FetchTask, TileFetchMonitor, ELEVATION_PREWARM_MIN_LEVEL,
};
use super::network::NetworkTileSource;
use super::provider::{ElevationEncoding, TileProviderConfig};
use super::source::{TileError, TileSource};
use super::transport::HttpTransport;
use crate::geodesy::{Geodetic, TileKey};

impl NetworkTileSource {
    fn imagery_disk_path(&self, key: TileKey) -> Option<PathBuf> {
        self.disk_cache_dir.as_ref().map(|d| {
            d.join("providers")
                .join(&self.imagery_cache_ns)
                .join(format!("{}/{}/{}.png", key.level, key.x, key.y))
        })
    }

    #[inline]
    fn night_disk_path(&self, key: TileKey) -> Option<PathBuf> {
        let ns = self.night_cache_ns.as_deref()?;
        self.disk_cache_dir.as_ref().map(|d| {
            d.join("night")
                .join(ns)
                .join(format!("{}/{}/{}.jpg", key.level, key.x, key.y))
        })
    }

    #[inline]
    fn elevation_disk_path(&self, key: TileKey) -> Option<PathBuf> {
        let ns = self.elev_cache_ns.as_deref()?;
        self.disk_cache_dir.as_ref().map(|d| {
            d.join("elev")
                .join(ns)
                .join(format!("{}/{}/{}.elev", key.level, key.x, key.y))
        })
    }

    /// Drains completed background downloads into the in-memory LRU cache, discarding
    /// stale responses from superseded providers.
    pub fn poll_completed(&mut self) {
        let (exp_img_gen, exp_elev_gen) = self
            .queue
            .0
            .lock()
            .map(|g| (g.imagery_provider_gen, g.elev_provider_gen))
            .unwrap_or((1, 1));
        while let Ok((key, pgen, result)) = self.results_rx.try_recv() {
            let expected = match key {
                TileDataKey::Elevation(_) => exp_elev_gen,
                TileDataKey::Imagery(_) | TileDataKey::NightLights(_) => exp_img_gen,
            };
            if pgen != expected {
                continue;
            }
            match result {
                Ok(data) => match data {
                    CachedTileData::Imagery(img) => match key {
                        TileDataKey::Imagery(k) => self.cache.insert_imagery(k, img),
                        TileDataKey::NightLights(k) => self.cache.insert_night_lights(k, img),
                        TileDataKey::Elevation(_) => {}
                    },
                    CachedTileData::Elevation(elev) => {
                        if let TileDataKey::Elevation(k) = key {
                            self.cache.insert_elevation(k, elev);
                        }
                    }
                },
                Err(e) => {
                    let is_placeholder_or_404 = matches!(
                        &e,
                        TileError::Transport(msg)
                            if msg.contains("404") || msg.contains("400") || msg.contains("410")
                    );
                    if !is_placeholder_or_404 {
                        self.stats.decode_errors += 1;
                    }
                }
            }
        }
    }

    /// Synchronously fetches and caches an imagery tile, blocking until complete.
    pub fn fetch_sync(&mut self, key: TileKey) -> Result<Option<TileImage>, TileError> {
        let url = format_tile_url(
            &self.provider.imagery_url_template,
            key,
            &self.provider.subdomains,
            &mut self.subdomain_counter,
            self.provider.api_key.as_deref(),
        );
        let bytes = self.transport.fetch(&url)?;
        let image = match Self::decode_imagery_bytes(&bytes, self.default_tile_size) {
            Ok(img) => img,
            Err(TileError::Transport(ref msg)) if msg.contains("unavailable placeholder") => {
                if let Ok(mut guard) = self.queue.0.lock() {
                    let pgen = guard.imagery_provider_gen;
                    guard
                        .not_found_keys
                        .insert((TileDataKey::Imagery(key), pgen));
                }
                return Ok(None);
            }
            Err(e) => return Err(e),
        };
        if let Some(path) = self.imagery_disk_path(key) {
            if let Some(parent) = path.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            let _ = std::fs::write(path, &bytes);
        }
        self.cache.insert_imagery(key, image.clone());
        Ok(Some(image))
    }

    /// Synchronously fetches and caches an elevation tile, blocking until complete.
    pub fn fetch_elevation_sync(
        &mut self,
        key: TileKey,
    ) -> Result<Option<TileElevation>, TileError> {
        let template = match &self.elevation_url_template {
            Some(t) => t.clone(),
            None => return Ok(None),
        };
        let url = format_tile_url(
            &template,
            key,
            &self.provider.subdomains,
            &mut self.subdomain_counter,
            self.provider.api_key.as_deref(),
        );
        let bytes = self.transport.fetch(&url)?;
        let elev = Self::decode_elevation_bytes(&bytes, self.elevation_encoding)?;
        if let Some(path) = self.elevation_disk_path(key) {
            if let Some(parent) = path.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            let _ = std::fs::write(path, &bytes);
        }
        self.cache.insert_elevation(key, elev.clone());
        Ok(Some(elev))
    }

    pub(super) fn process_fetch_task(
        transport: &Arc<dyn HttpTransport>,
        task: &FetchTask,
    ) -> Result<(CachedTileData, bool, usize), TileError> {
        if let Some(path) = &task.disk_cache_path {
            if path.is_file() {
                if let Ok(bytes) = std::fs::read(path) {
                    let nbytes = bytes.len();
                    let cached_res = if task.is_elevation {
                        Self::decode_elevation_bytes(&bytes, task.elevation_encoding)
                            .map(CachedTileData::Elevation)
                    } else {
                        Self::decode_imagery_bytes(&bytes, 256).map(CachedTileData::Imagery)
                    };
                    if let Ok(decoded) = cached_res {
                        return Ok((decoded, true, nbytes));
                    }
                    let _ = std::fs::remove_file(path);
                }
            }
        }
        let bytes = transport.fetch(&task.url)?;
        let nbytes = bytes.len();
        let decoded = if task.is_elevation {
            let elev = Self::decode_elevation_bytes(&bytes, task.elevation_encoding)?;
            CachedTileData::Elevation(elev)
        } else {
            let img = Self::decode_imagery_bytes(&bytes, 256)?;
            CachedTileData::Imagery(img)
        };
        if let Some(path) = &task.disk_cache_path {
            if let Some(parent) = path.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            let _ = std::fs::write(path, &bytes);
        }
        Ok((decoded, false, nbytes))
    }

    fn validate_decoded_imagery(img: TileImage) -> Result<TileImage, TileError> {
        if is_unavailable_placeholder_tile(img.width, img.height, &img.pixels) {
            return Err(TileError::Transport(
                "404 unavailable placeholder tile".to_string(),
            ));
        }
        Ok(img)
    }

    fn decode_imagery_bytes(bytes: &[u8], default_size: u32) -> Result<TileImage, TileError> {
        if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
            if let Ok((w, h, rgba)) = decode_png_to_rgba(bytes) {
                return Self::validate_decoded_imagery(TileImage {
                    width: w,
                    height: h,
                    pixels: rgba,
                });
            }
        }
        if let Ok(dyn_img) = image::load_from_memory(bytes) {
            let rgba = dyn_img.to_rgba8();
            return Self::validate_decoded_imagery(TileImage {
                width: rgba.width(),
                height: rgba.height(),
                pixels: rgba.into_raw(),
            });
        }
        if bytes.len() >= 8 {
            let w = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            let h = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
            if w > 0 && h > 0 && bytes.len() == 8 + (w as usize * h as usize * 4) {
                return Self::validate_decoded_imagery(TileImage {
                    width: w,
                    height: h,
                    pixels: bytes[8..].to_vec(),
                });
            }
        }
        if bytes.len() == (default_size as usize * default_size as usize * 4) {
            return Self::validate_decoded_imagery(TileImage {
                width: default_size,
                height: default_size,
                pixels: bytes.to_vec(),
            });
        }
        if bytes.len().is_multiple_of(4) {
            let pixels = bytes.len() / 4;
            let side = (pixels as f64).sqrt().round() as usize;
            if side * side == pixels {
                return Self::validate_decoded_imagery(TileImage {
                    width: side as u32,
                    height: side as u32,
                    pixels: bytes.to_vec(),
                });
            }
        }
        Err(TileError::Decode(format!(
            "unrecognized image data length {}",
            bytes.len()
        )))
    }

    fn decode_elevation_bytes(
        bytes: &[u8],
        encoding: ElevationEncoding,
    ) -> Result<TileElevation, TileError> {
        if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
            let (w, h, rgba) = decode_png_to_rgba(bytes).or_else(|_| {
                image::load_from_memory(bytes)
                    .map(|img| {
                        let r = img.to_rgba8();
                        (r.width(), r.height(), r.into_raw())
                    })
                    .map_err(|e| TileError::Decode(format!("elevation png decode failed: {e}")))
            })?;
            return Ok(match encoding {
                ElevationEncoding::Terrarium => decode_terrarium(w, h, &rgba),
                ElevationEncoding::TerrainRgb | ElevationEncoding::RawF32 => {
                    decode_terrain_rgb(w, h, &rgba)
                }
            });
        }
        if bytes.len() >= 8 {
            let w = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            let h = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
            if w > 0 && h > 0 && bytes.len() == 8 + (w as usize * h as usize * 4) {
                let heights_m: Vec<f32> = bytes[8..]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                    .collect();
                return Ok(TileElevation {
                    width: w,
                    height: h,
                    heights_m,
                });
            }
        }
        Err(TileError::Decode(format!(
            "unrecognized elevation data length {}",
            bytes.len()
        )))
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_fetch(
        &mut self,
        data_key: TileDataKey,
        tile: TileKey,
        kind_weight: f64,
        template: &str,
        is_elevation: bool,
        disk_cache_path: Option<PathBuf>,
        is_disk_hit: bool,
    ) {
        let (lock, cv) = &*self.queue;
        let Ok(mut guard) = lock.lock() else {
            return;
        };
        let gen = guard.generation;
        let pgen = if is_elevation {
            guard.elev_provider_gen
        } else {
            guard.imagery_provider_gen
        };
        if guard.in_flight.contains(&(data_key, pgen))
            || guard.not_found_keys.contains(&(data_key, pgen))
        {
            return;
        }
        if let Some(existing) = guard.tasks.get_mut(&data_key) {
            existing.generation = gen;
            existing.provider_gen = pgen;
            existing.kind_weight = kind_weight.max(existing.kind_weight);
            existing.is_disk_hit |= is_disk_hit;
            cv.notify_all();
            return;
        }
        if !is_disk_hit && template_requires_api_key(template) && !self.provider.has_api_key() {
            return;
        }
        let url = format_tile_url(
            template,
            tile,
            &self.provider.subdomains,
            &mut self.subdomain_counter,
            self.provider.api_key.as_deref(),
        );
        guard.tasks.insert(
            data_key,
            FetchTask {
                key: data_key,
                tile,
                kind_weight,
                generation: gen,
                provider_gen: pgen,
                url,
                is_elevation,
                is_disk_hit,
                elevation_encoding: self.elevation_encoding,
                disk_cache_path,
                enqueued_at: Instant::now(),
            },
        );
        if is_disk_hit {
            self.stats.disk_cache_hits += 1;
        } else {
            self.stats.network_requests += 1;
        }
        guard.stats_mirror = self.stats;
        cv.notify_all();
    }

    fn is_key_not_found(&self, data_key: TileDataKey) -> bool {
        self.queue
            .0
            .lock()
            .map(|g| {
                g.not_found_keys
                    .contains(&(data_key, g.imagery_provider_gen))
            })
            .unwrap_or(false)
    }

    fn mark_key_not_found(&self, data_key: TileDataKey) {
        if let Ok(mut guard) = self.queue.0.lock() {
            let pgen = guard.imagery_provider_gen;
            if guard.not_found_keys.len() > 2048 {
                guard.not_found_keys.clear();
            }
            guard.not_found_keys.insert((data_key, pgen));
        }
    }

    fn warm_or_enqueue_available_ancestor(
        &mut self,
        leaf: TileKey,
        is_night: bool,
        template: &str,
        weight: f64,
    ) {
        let mut anc = leaf.parent();
        while let Some(parent_key) = anc {
            let already_cached = if is_night {
                self.cache.peek_night_lights(parent_key).is_some()
            } else {
                self.cache.peek_imagery(parent_key).is_some()
            };
            if already_cached {
                break;
            }
            let parent_data_key = if is_night {
                TileDataKey::NightLights(parent_key)
            } else {
                TileDataKey::Imagery(parent_key)
            };
            let parent_disk = if is_night {
                self.night_disk_path(parent_key)
            } else {
                self.imagery_disk_path(parent_key)
            };
            if let Some(ref path) = parent_disk {
                if path.is_file() {
                    if self.sync_imagery_disk_budget > 0 {
                        self.sync_imagery_disk_budget =
                            self.sync_imagery_disk_budget.saturating_sub(1);
                        if let Ok(bytes) = std::fs::read(path) {
                            match Self::decode_imagery_bytes(&bytes, self.default_tile_size) {
                                Ok(img) => {
                                    if is_night {
                                        self.cache.insert_night_lights(parent_key, img);
                                    } else {
                                        self.cache.insert_imagery(parent_key, img);
                                    }
                                    self.stats.disk_cache_hits += 1;
                                    break;
                                }
                                Err(_) => {
                                    let _ = std::fs::remove_file(path);
                                    self.mark_key_not_found(parent_data_key);
                                }
                            }
                        }
                    } else {
                        self.enqueue_fetch(
                            parent_data_key,
                            parent_key,
                            weight * 8.0,
                            template,
                            false,
                            parent_disk,
                            true,
                        );
                        break;
                    }
                }
            }
            if self.is_key_not_found(parent_data_key) {
                anc = parent_key.parent();
                continue;
            }
            self.enqueue_fetch(
                parent_data_key,
                parent_key,
                weight,
                template,
                false,
                parent_disk,
                false,
            );
            break;
        }
    }

    /// Coarse-first DEM pre-warm: when a DEM tile misses every cache, queue ancestors on the
    /// canonical even-level ladder (`12, 10, 8, 6` strictly below `leaf.level - 1`), stopping as
    /// soon as a resident cached ancestor is reached. Snapping to even levels prevents odd and
    /// even leaf neighbors from downloading two duplicate DEM pyramids simultaneously.
    fn prewarm_elevation_ancestors(&mut self, leaf: TileKey, template: &str) {
        if leaf.level < ELEVATION_PREWARM_MIN_LEVEL + 2 {
            return;
        }
        // Highest even level <= leaf.level - 2 (e.g. z15 & z14 both start at z12).
        let mut level = (leaf.level - 2) & !1;
        while level >= ELEVATION_PREWARM_MIN_LEVEL {
            let mut anc = leaf;
            while anc.level > level {
                match anc.parent() {
                    Some(p) => anc = p,
                    None => return,
                }
            }
            if anc.level <= self.elevation_max_level {
                if self.cache.has_elevation(anc) {
                    break;
                }
                let data_key = TileDataKey::Elevation(anc);
                let (lock, _) = &*self.queue;
                let skip = lock
                    .lock()
                    .map(|g| {
                        g.in_flight.contains(&(data_key, g.elev_provider_gen))
                            || g.not_found_keys.contains(&(data_key, g.elev_provider_gen))
                    })
                    .unwrap_or(true);
                if !skip {
                    let disk_path = self.elevation_disk_path(anc);
                    self.enqueue_fetch(
                        data_key,
                        anc,
                        fetch_kind_weight(true, false, anc.level),
                        template,
                        true,
                        disk_path,
                        false,
                    );
                }
            }
            if level < 2 {
                break;
            }
            level -= 2;
        }
    }

    fn fetch_image_layer(
        &mut self,
        key: TileKey,
        is_night: bool,
    ) -> Result<Option<TileImage>, TileError> {
        self.poll_completed();

        let cached = if is_night {
            self.cache.get_night_lights(key)
        } else {
            self.cache.get_imagery(key)
        };
        if let Some(img) = cached {
            self.stats.cache_hits += 1;
            return Ok(Some(img));
        }

        let (template, disk_path) = if is_night {
            let Some(ref tpl) = self.provider.night_lights_url_template else {
                return Ok(None);
            };
            if key.level > self.provider.night_lights_max_level {
                return Ok(None);
            }
            (tpl.clone(), self.night_disk_path(key))
        } else {
            if key.level > self.provider.max_imagery_level {
                return Ok(None);
            }
            (
                self.provider.imagery_url_template.clone(),
                self.imagery_disk_path(key),
            )
        };

        let data_key = if is_night {
            TileDataKey::NightLights(key)
        } else {
            TileDataKey::Imagery(key)
        };
        let weight = fetch_kind_weight(false, is_night, key.level);

        if let Some(ref path) = disk_path {
            if path.is_file() {
                if self.sync_imagery_disk_budget > 0 {
                    self.sync_imagery_disk_budget = self.sync_imagery_disk_budget.saturating_sub(1);
                    if let Ok(bytes) = std::fs::read(path) {
                        match Self::decode_imagery_bytes(&bytes, self.default_tile_size) {
                            Ok(img) => {
                                if is_night {
                                    self.cache.insert_night_lights(key, img.clone());
                                } else {
                                    self.cache.insert_imagery(key, img.clone());
                                }
                                self.stats.disk_cache_hits += 1;
                                return Ok(Some(img));
                            }
                            Err(_) => {
                                let _ = std::fs::remove_file(path);
                                self.mark_key_not_found(data_key);
                            }
                        }
                    }
                } else {
                    self.enqueue_fetch(
                        data_key,
                        key,
                        weight * 8.0,
                        &template,
                        false,
                        disk_path,
                        true,
                    );
                    return Ok(None);
                }
            }
        }

        if self.is_key_not_found(data_key) {
            self.warm_or_enqueue_available_ancestor(key, is_night, &template, weight);
            return Ok(None);
        }

        self.stats.cache_misses += 1;
        self.enqueue_fetch(data_key, key, weight, &template, false, disk_path, false);
        Ok(None)
    }
}


impl TileSource for NetworkTileSource {
    fn begin_frame(&mut self, focus: Geodetic, altitude_m: f64) {
        const MAX_SYNC_IMAGERY_DISK_DECODES_PER_FRAME: usize = 12;
        const MAX_SYNC_ELEV_DISK_DECODES_PER_FRAME: usize = 12;
        self.sync_imagery_disk_budget = MAX_SYNC_IMAGERY_DISK_DECODES_PER_FRAME;
        self.sync_elev_disk_budget = MAX_SYNC_ELEV_DISK_DECODES_PER_FRAME;
        if let Ok(mut guard) = self.queue.0.lock() {
            guard.generation = guard.generation.wrapping_add(1).max(1);
            guard.focus_lat = focus.lat_deg;
            guard.focus_lon = focus.lon_deg;
            guard.focus_alt_m = altitude_m.max(100.0);
            guard.stats_mirror = self.stats;
            if guard.tasks.len() > 2048 {
                let min_keep = guard.generation.saturating_sub(1);
                guard.tasks.retain(|_, t| t.generation >= min_keep);
            }
        }
    }

    fn end_frame(&mut self) {
        self.sync_imagery_disk_budget = usize::MAX;
        self.sync_elev_disk_budget = usize::MAX;
        let cancelled = if let Ok(mut guard) = self.queue.0.lock() {
            let gen = guard.generation;
            let before = guard.tasks.len();
            guard.tasks.retain(|_, t| t.generation >= gen);
            let dropped = before.saturating_sub(guard.tasks.len());
            guard.last_frame_cancelled = dropped;
            self.stats.cancelled_requests += dropped as u64;
            guard.stats_mirror = self.stats;
            dropped
        } else {
            0
        };
        let _ = cancelled;
    }

    fn imagery(&mut self, key: TileKey) -> Result<Option<TileImage>, TileError> {
        self.fetch_image_layer(key, false)
    }

    fn peek_cached_imagery(&self, key: TileKey) -> Option<TileImage> {
        self.cache.peek_imagery(key)
    }

    fn night_lights(&mut self, key: TileKey) -> Result<Option<TileImage>, TileError> {
        self.fetch_image_layer(key, true)
    }

    fn peek_cached_night_lights(&self, key: TileKey) -> Option<TileImage> {
        self.cache.peek_night_lights(key)
    }

    fn elevation(&mut self, key: TileKey) -> Result<Option<TileElevation>, TileError> {
        self.poll_completed();

        let template = match &self.elevation_url_template {
            Some(t) => t.clone(),
            None => return Ok(None),
        };
        if key.level > self.elevation_max_level {
            return Ok(None);
        }

        if let Some(elev) = self.cache.get_elevation(key) {
            self.stats.cache_hits += 1;
            return Ok(Some(elev));
        }

        let disk_path = self.elevation_disk_path(key);
        let elev_weight = fetch_kind_weight(true, false, key.level);
        if let Some(ref path) = disk_path {
            if path.is_file() {
                if self.sync_elev_disk_budget > 0 {
                    self.sync_elev_disk_budget = self.sync_elev_disk_budget.saturating_sub(1);
                    if let Ok(bytes) = std::fs::read(path) {
                        if let Ok(elev) =
                            Self::decode_elevation_bytes(&bytes, self.elevation_encoding)
                        {
                            self.cache.insert_elevation(key, elev.clone());
                            self.stats.disk_cache_hits += 1;
                            return Ok(Some(elev));
                        }
                    }
                } else {
                    self.enqueue_fetch(
                        TileDataKey::Elevation(key),
                        key,
                        elev_weight * 8.0,
                        &template,
                        true,
                        disk_path,
                        true,
                    );
                    return Ok(None);
                }
            }
        }

        self.stats.cache_misses += 1;
        self.enqueue_fetch(
            TileDataKey::Elevation(key),
            key,
            elev_weight,
            &template,
            true,
            disk_path,
            false,
        );
        self.prewarm_elevation_ancestors(key, &template);
        Ok(None)
    }

    fn peek_cached_elevation(&self, key: TileKey) -> Option<TileElevation> {
        self.cache.peek_elevation(key)
    }

    fn set_provider(&mut self, config: &TileProviderConfig) -> bool {
        self.apply_provider(config);
        true
    }

    fn set_tile_ready_callback(&mut self, cb: Option<Arc<dyn Fn() + Send + Sync>>) {
        self.set_on_tile_ready(cb);
    }

    fn fetch_monitor(&self) -> Option<Arc<TileFetchMonitor>> {
        Some(Arc::clone(&self.monitor))
    }
}
