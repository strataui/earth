use std::sync::Arc;

use super::data::{TileElevation, TileImage};
use super::fetch_queue::TileFetchMonitor;
use super::source::{TileError, TileSource};
use crate::geodesy::{Geodetic, TileKey};

pub const DEFAULT_MAX_CACHE_BYTES: usize = 256 * 1024 * 1024;

/// Key discriminator for cached tile data.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TileDataKey {
    Imagery(TileKey),
    Elevation(TileKey),
    NightLights(TileKey),
}

/// In-memory cached tile item.
#[derive(Debug, Clone, PartialEq)]
pub enum CachedTileData {
    Imagery(TileImage),
    Elevation(TileElevation),
}

impl CachedTileData {
    pub fn byte_size(&self) -> usize {
        match self {
            Self::Imagery(img) => img.byte_size(),
            Self::Elevation(elev) => elev.byte_size(),
        }
    }
}

#[derive(Debug, Clone)]
struct LruNode {
    key: TileDataKey,
    value: CachedTileData,
    prev: Option<usize>,
    next: Option<usize>,
}

/// Bounded LRU in-memory cache for tile imagery and elevation.
///
/// Tracks cumulative memory consumption in bytes and evicts least recently
/// used entries when exceeding `max_bytes` (defaults to 256 MB).
#[derive(Debug, Clone)]
pub struct LruTileCache {
    max_bytes: usize,
    current_bytes: usize,
    nodes: Vec<Option<LruNode>>,
    free_slots: Vec<usize>,
    map: std::collections::HashMap<TileDataKey, usize>,
    head: Option<usize>,
    tail: Option<usize>,
}

impl Default for LruTileCache {
    fn default() -> Self {
        Self::default_256mb()
    }
}

impl LruTileCache {
    /// Creates a new bounded LRU cache with the specified byte budget.
    pub fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            current_bytes: 0,
            nodes: Vec::new(),
            free_slots: Vec::new(),
            map: std::collections::HashMap::new(),
            head: None,
            tail: None,
        }
    }

    /// Creates a new bounded LRU cache with default 256 MB capacity.
    pub fn default_256mb() -> Self {
        Self::new(DEFAULT_MAX_CACHE_BYTES)
    }

    /// Maximum capacity in bytes.
    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    /// Sets the maximum capacity in bytes, evicting entries if needed.
    pub fn set_max_bytes(&mut self, max_bytes: usize) {
        self.max_bytes = max_bytes;
        self.evict_if_needed();
    }

    /// Current approximate memory consumption in bytes.
    pub fn current_bytes(&self) -> usize {
        self.current_bytes
    }

    /// Number of cached tile entries.
    pub fn len(&self) -> usize {
        self.map.len()
    }

    /// Whether the cache contains zero entries.
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    /// Clears all entries from the cache.
    pub fn clear(&mut self) {
        self.nodes.clear();
        self.free_slots.clear();
        self.map.clear();
        self.head = None;
        self.tail = None;
        self.current_bytes = 0;
    }

    /// Clears only cached imagery tiles, leaving elevation and night-lights intact.
    pub fn clear_imagery(&mut self) {
        let keys: Vec<TileDataKey> = self
            .map
            .keys()
            .copied()
            .filter(|k| matches!(k, TileDataKey::Imagery(_)))
            .collect();
        for k in keys {
            let _ = self.remove(&k);
        }
    }

    /// Clears only cached night-lights tiles.
    pub fn clear_night_lights(&mut self) {
        let keys: Vec<TileDataKey> = self
            .map
            .keys()
            .copied()
            .filter(|k| matches!(k, TileDataKey::NightLights(_)))
            .collect();
        for k in keys {
            let _ = self.remove(&k);
        }
    }

    /// Clears only cached elevation tiles.
    pub fn clear_elevation(&mut self) {
        let keys: Vec<TileDataKey> = self
            .map
            .keys()
            .copied()
            .filter(|k| matches!(k, TileDataKey::Elevation(_)))
            .collect();
        for k in keys {
            let _ = self.remove(&k);
        }
    }

    pub fn contains_imagery(&self, key: TileKey) -> bool {
        self.map.contains_key(&TileDataKey::Imagery(key))
    }

    pub fn contains_night_lights(&self, key: TileKey) -> bool {
        self.map.contains_key(&TileDataKey::NightLights(key))
    }

    pub fn contains_elevation(&self, key: TileKey) -> bool {
        self.map.contains_key(&TileDataKey::Elevation(key))
    }

    fn get_img(&mut self, data_key: TileDataKey) -> Option<TileImage> {
        match self.get(&data_key) {
            Some(CachedTileData::Imagery(img)) => Some(img),
            _ => None,
        }
    }

    fn peek_img(&self, data_key: TileDataKey) -> Option<TileImage> {
        let &idx = self.map.get(&data_key)?;
        match self.nodes.get(idx).and_then(|n| n.as_ref())?.value {
            CachedTileData::Imagery(ref img) => Some(img.clone()),
            CachedTileData::Elevation(_) => None,
        }
    }

    /// Fetches imagery for `key`, marking it as most recently used.
    pub fn get_imagery(&mut self, key: TileKey) -> Option<TileImage> {
        self.get_img(TileDataKey::Imagery(key))
    }

    /// Peeks cached imagery without updating LRU order or needing mutable access.
    pub fn peek_imagery(&self, key: TileKey) -> Option<TileImage> {
        self.peek_img(TileDataKey::Imagery(key))
    }

    /// Inserts imagery for `key`, evicting older entries if exceeding the byte budget.
    pub fn insert_imagery(&mut self, key: TileKey, image: TileImage) {
        self.insert(TileDataKey::Imagery(key), CachedTileData::Imagery(image));
    }

    /// Fetches cached high-res night lights imagery for `key`, marking it as most recently used.
    pub fn get_night_lights(&mut self, key: TileKey) -> Option<TileImage> {
        self.get_img(TileDataKey::NightLights(key))
    }

    /// Peeks cached high-res night lights imagery without mutating LRU order.
    pub fn peek_night_lights(&self, key: TileKey) -> Option<TileImage> {
        self.peek_img(TileDataKey::NightLights(key))
    }

    /// Inserts high-res night lights imagery for `key`.
    pub fn insert_night_lights(&mut self, key: TileKey, image: TileImage) {
        self.insert(
            TileDataKey::NightLights(key),
            CachedTileData::Imagery(image),
        );
    }

    /// Fetches elevation for `key`, marking it as most recently used.
    pub fn get_elevation(&mut self, key: TileKey) -> Option<TileElevation> {
        match self.get(&TileDataKey::Elevation(key)) {
            Some(CachedTileData::Elevation(elev)) => Some(elev),
            _ => None,
        }
    }

    /// Whether elevation for `key` is resident, without cloning it or touching LRU order.
    pub fn has_elevation(&self, key: TileKey) -> bool {
        self.map.contains_key(&TileDataKey::Elevation(key))
    }

    /// Peeks cached elevation without updating LRU order or needing mutable access.
    pub fn peek_elevation(&self, key: TileKey) -> Option<TileElevation> {
        let &idx = self.map.get(&TileDataKey::Elevation(key))?;
        match self.nodes.get(idx).and_then(|n| n.as_ref())?.value {
            CachedTileData::Elevation(ref elev) => Some(elev.clone()),
            CachedTileData::Imagery(_) => None,
        }
    }

    /// Inserts elevation for `key`, evicting older entries if exceeding the byte budget.
    pub fn insert_elevation(&mut self, key: TileKey, elevation: TileElevation) {
        self.insert(
            TileDataKey::Elevation(key),
            CachedTileData::Elevation(elevation),
        );
    }

    /// Removes imagery for `key` if present.
    pub fn remove_imagery(&mut self, key: TileKey) -> Option<TileImage> {
        match self.remove(&TileDataKey::Imagery(key)) {
            Some(CachedTileData::Imagery(img)) => Some(img),
            _ => None,
        }
    }

    /// Removes elevation for `key` if present.
    pub fn remove_elevation(&mut self, key: TileKey) -> Option<TileElevation> {
        match self.remove(&TileDataKey::Elevation(key)) {
            Some(CachedTileData::Elevation(elev)) => Some(elev),
            _ => None,
        }
    }

    fn get(&mut self, key: &TileDataKey) -> Option<CachedTileData> {
        let idx = *self.map.get(key)?;
        self.detach(idx);
        self.push_head(idx);
        self.nodes[idx].as_ref().map(|n| n.value.clone())
    }

    fn insert(&mut self, key: TileDataKey, value: CachedTileData) {
        let item_bytes = value.byte_size();
        if let Some(&idx) = self.map.get(&key) {
            let old_bytes = self.nodes[idx].as_ref().unwrap().value.byte_size();
            self.current_bytes = self.current_bytes.saturating_sub(old_bytes);
            self.nodes[idx].as_mut().unwrap().value = value;
            self.current_bytes += item_bytes;
            self.detach(idx);
            self.push_head(idx);
        } else {
            let idx = if let Some(free_idx) = self.free_slots.pop() {
                self.nodes[free_idx] = Some(LruNode {
                    key,
                    value,
                    prev: None,
                    next: None,
                });
                free_idx
            } else {
                let new_idx = self.nodes.len();
                self.nodes.push(Some(LruNode {
                    key,
                    value,
                    prev: None,
                    next: None,
                }));
                new_idx
            };
            self.current_bytes += item_bytes;
            self.push_head(idx);
            self.map.insert(key, idx);
        }

        self.evict_if_needed();
    }

    fn remove(&mut self, key: &TileDataKey) -> Option<CachedTileData> {
        let idx = self.map.remove(key)?;
        self.detach(idx);
        let node = self.nodes[idx].take()?;
        self.current_bytes = self.current_bytes.saturating_sub(node.value.byte_size());
        self.free_slots.push(idx);
        Some(node.value)
    }

    fn detach(&mut self, idx: usize) {
        let node = self.nodes[idx].as_ref().unwrap();
        let prev = node.prev;
        let next = node.next;

        if let Some(p) = prev {
            self.nodes[p].as_mut().unwrap().next = next;
        } else {
            self.head = next;
        }

        if let Some(n) = next {
            self.nodes[n].as_mut().unwrap().prev = prev;
        } else {
            self.tail = prev;
        }

        let curr = self.nodes[idx].as_mut().unwrap();
        curr.prev = None;
        curr.next = None;
    }

    fn push_head(&mut self, idx: usize) {
        self.nodes[idx].as_mut().unwrap().prev = None;
        self.nodes[idx].as_mut().unwrap().next = self.head;

        if let Some(old_head) = self.head {
            self.nodes[old_head].as_mut().unwrap().prev = Some(idx);
        } else {
            self.tail = Some(idx);
        }

        self.head = Some(idx);
    }

    fn evict_if_needed(&mut self) {
        while self.current_bytes > self.max_bytes && self.tail.is_some() {
            let tail_idx = self.tail.unwrap();
            let tail_node = self.nodes[tail_idx].as_ref().unwrap();
            let key = tail_node.key;
            let bytes = tail_node.value.byte_size();

            self.map.remove(&key);
            self.detach(tail_idx);
            self.nodes[tail_idx] = None;
            self.free_slots.push(tail_idx);
            self.current_bytes = self.current_bytes.saturating_sub(bytes);
        }
    }
}

/// A decorating `TileSource` that provides bounded LRU in-memory caching
/// over an underlying tile source.
#[derive(Debug)]
pub struct LruTileCacheSource<S: TileSource> {
    inner: S,
    cache: LruTileCache,
    hits: u64,
    misses: u64,
}

impl<S: TileSource> LruTileCacheSource<S> {
    /// Wraps `inner` with an LRU cache bounded to `max_bytes`.
    pub fn new(inner: S, max_bytes: usize) -> Self {
        Self {
            inner,
            cache: LruTileCache::new(max_bytes),
            hits: 0,
            misses: 0,
        }
    }

    /// Wraps `inner` with an LRU cache with the default 256 MB ceiling.
    pub fn with_256mb(inner: S) -> Self {
        Self::new(inner, DEFAULT_MAX_CACHE_BYTES)
    }

    pub fn cache(&self) -> &LruTileCache {
        &self.cache
    }

    pub fn cache_mut(&mut self) -> &mut LruTileCache {
        &mut self.cache
    }

    pub fn inner(&self) -> &S {
        &self.inner
    }

    pub fn inner_mut(&mut self) -> &mut S {
        &mut self.inner
    }

    pub fn hits(&self) -> u64 {
        self.hits
    }

    pub fn misses(&self) -> u64 {
        self.misses
    }
}

impl<S: TileSource> TileSource for LruTileCacheSource<S> {
    fn begin_frame(&mut self, focus: Geodetic, altitude_m: f64) {
        self.inner.begin_frame(focus, altitude_m);
    }

    fn end_frame(&mut self) {
        self.inner.end_frame();
    }

    fn imagery(&mut self, key: TileKey) -> Result<Option<TileImage>, TileError> {
        if let Some(image) = self.cache.get_imagery(key) {
            self.hits += 1;
            return Ok(Some(image));
        }
        self.misses += 1;
        let result = self.inner.imagery(key)?;
        if let Some(image) = &result {
            self.cache.insert_imagery(key, image.clone());
        }
        Ok(result)
    }

    fn peek_cached_imagery(&self, key: TileKey) -> Option<TileImage> {
        self.cache
            .peek_imagery(key)
            .or_else(|| self.inner.peek_cached_imagery(key))
    }

    fn elevation(&mut self, key: TileKey) -> Result<Option<TileElevation>, TileError> {
        if let Some(elev) = self.cache.get_elevation(key) {
            self.hits += 1;
            return Ok(Some(elev));
        }
        self.misses += 1;
        let result = self.inner.elevation(key)?;
        if let Some(elev) = &result {
            self.cache.insert_elevation(key, elev.clone());
        }
        Ok(result)
    }

    fn peek_cached_elevation(&self, key: TileKey) -> Option<TileElevation> {
        self.cache
            .peek_elevation(key)
            .or_else(|| self.inner.peek_cached_elevation(key))
    }

    fn fetch_monitor(&self) -> Option<Arc<TileFetchMonitor>> {
        self.inner.fetch_monitor()
    }
}

