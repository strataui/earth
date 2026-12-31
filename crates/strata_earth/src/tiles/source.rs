use std::sync::Arc;

use super::data::{TileElevation, TileImage};
use super::fetch_queue::TileFetchMonitor;
use super::provider::TileProviderConfig;
use crate::geodesy::{Geodetic, TileKey};
use strata_render::texture3d::{
    AddressMode, FilterMode, SamplerDesc, TextureId, TextureStore,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TileError {
    /// The tile is not in the local cache and no transport is configured.
    NotCached,
    /// Transport failed; the message is for logs, not for display.
    Transport(String),
    /// The payload could not be decoded.
    Decode(String),
}

/// Where tile data comes from.
///
/// Implementations must be cheap to call per frame (hits should not block).
/// A miss may block, but callers should treat it as optional and keep drawing
/// the ancestor imagery instead.
pub trait TileSource {
    /// Signals a new frame with active camera focus and altitude so streaming sources
    /// can dynamically reprioritize in-flight download queues.
    fn begin_frame(&mut self, _focus: Geodetic, _altitude_m: f64) {}

    /// Signals that all visible tile requests for the active frame have been submitted,
    /// allowing streaming sources to cancel queued tasks that are no longer visible.
    fn end_frame(&mut self) {}

    /// Returns the imagery for a tile, if available right now.
    fn imagery(&mut self, key: TileKey) -> Result<Option<TileImage>, TileError>;

    /// Non-mutating lookup of imagery already resident in memory/embedded defaults
    /// (must never initiate network I/O). Used when resolving loaded ancestor fallbacks.
    fn peek_cached_imagery(&self, _key: TileKey) -> Option<TileImage> {
        None
    }

    /// Returns high-resolution night city-lights tile imagery if supported and cached/loaded.
    fn night_lights(&mut self, _key: TileKey) -> Result<Option<TileImage>, TileError> {
        Ok(None)
    }

    /// Non-mutating lookup of cached high-res night city-lights imagery.
    fn peek_cached_night_lights(&self, _key: TileKey) -> Option<TileImage> {
        None
    }

    /// Returns the elevation for a tile, if available right now.
    fn elevation(&mut self, key: TileKey) -> Result<Option<TileElevation>, TileError>;

    /// Non-mutating lookup of elevation already resident in memory (must never initiate network I/O).
    /// Used when resolving smooth ancestor elevation fallbacks while finer DEM tiles stream in.
    fn peek_cached_elevation(&self, _key: TileKey) -> Option<TileElevation> {
        None
    }

    /// Updates the active tile API provider configuration at runtime when supported,
    /// returning `true` if the source applied the switch cleanly.
    fn set_provider(&mut self, _config: &TileProviderConfig) -> bool {
        false
    }

    /// Registers an optional wakeup callback invoked on background fetch completion.
    fn set_tile_ready_callback(&mut self, _cb: Option<Arc<dyn Fn() + Send + Sync>>) {}

    /// Returns a shared handle for live inspection of in-flight, queued, and recently
    /// completed streaming tile fetches, when supported by the source.
    fn fetch_monitor(&self) -> Option<Arc<TileFetchMonitor>> {
        None
    }
}

/// Identifies an uploaded tile image so repeated frames reuse one handle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TextureSlot {
    pub key: TileKey,
    /// Bumped when the source replaces an image for the same key.
    pub revision: u32,
}

/// Default sampler for satellite imagery: linear filtering, clamped edges.
pub fn tile_sampler() -> SamplerDesc {
    SamplerDesc {
        filter: FilterMode::Bilinear,
        address_u: AddressMode::ClampToEdge,
        address_v: AddressMode::ClampToEdge,
    }
}

/// Owns uploaded tile textures and hands out stable handles.
#[derive(Debug)]
pub struct TileRegistry {
    store: std::sync::Arc<TextureStore>,
    slots: std::collections::HashMap<TextureSlot, TextureId>,
    /// One-texel neutral texture drawn when a patch has no imagery.
    fallback: TextureId,
}

impl Default for TileRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl TileRegistry {
    pub fn new() -> Self {
        let mut store = TextureStore::new();
        let fallback = store
            .insert_rgba8(1, 1, vec![255u8, 255, 255, 255])
            .expect("a one-texel texture is always valid");
        Self {
            store: std::sync::Arc::new(store),
            slots: std::collections::HashMap::new(),
            fallback,
        }
    }

    /// Neutral texture used for patches that have no imagery yet.
    pub fn fallback_texture(&self) -> TextureId {
        self.fallback
    }

    /// Returns the store the renderer samples from.
    pub fn store(&self) -> &TextureStore {
        &self.store
    }

    /// Returns a shared handle to the store. Cloning is an atomic refcount bump;
    /// attach it to a scene with `Scene3D::set_textures` so every rasterizer
    /// resolves the same imagery.
    pub fn store_arc(&self) -> std::sync::Arc<TextureStore> {
        std::sync::Arc::clone(&self.store)
    }

    /// Uploads an image for a slot if it is not present yet.
    pub fn ensure(&mut self, slot: TextureSlot, image: &TileImage) -> Option<TextureId> {
        if let Some(existing) = self.slots.get(&slot) {
            return Some(*existing);
        }
        let data = image.to_texture_data()?;
        let id = std::sync::Arc::make_mut(&mut self.store).insert(data, tile_sampler())?;
        self.slots.insert(slot, id);
        Some(id)
    }

    /// Looks up a previously uploaded slot.
    pub fn get(&self, slot: TextureSlot) -> Option<TextureId> {
        self.slots.get(&slot).copied()
    }

    /// Drops slots that are not in `keep`, releasing their texture handles.
    ///
    /// Returns the number of evicted slots.
    pub fn retain(&mut self, keep: &std::collections::HashSet<TextureSlot>) -> usize {
        let before = self.slots.len();
        let evicted: Vec<TextureSlot> = self
            .slots
            .keys()
            .copied()
            .filter(|slot| !keep.contains(slot))
            .collect();
        for slot in &evicted {
            if let Some(id) = self.slots.remove(slot) {
                std::sync::Arc::make_mut(&mut self.store).remove(id);
            }
        }
        before - self.slots.len()
    }

    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }
}

/// A tile source backed by an in-memory map, useful for tests and for callers
/// that decode tiles themselves.
#[derive(Debug, Default)]
pub struct MemoryTileSource {
    imagery: std::collections::HashMap<TileKey, TileImage>,
    night_lights: std::collections::HashMap<TileKey, TileImage>,
    elevation: std::collections::HashMap<TileKey, TileElevation>,
    /// Optional revision counter per key, so a test can force a re-upload.
    revisions: std::collections::HashMap<TileKey, u32>,
}

impl MemoryTileSource {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert_imagery(&mut self, key: TileKey, image: TileImage) -> &mut Self {
        self.imagery.insert(key, image);
        self
    }

    pub fn insert_night_lights(&mut self, key: TileKey, image: TileImage) -> &mut Self {
        self.night_lights.insert(key, image);
        self
    }

    pub fn insert_elevation(&mut self, key: TileKey, elevation: TileElevation) -> &mut Self {
        self.elevation.insert(key, elevation);
        self
    }

    pub fn set_revision(&mut self, key: TileKey, revision: u32) -> &mut Self {
        self.revisions.insert(key, revision);
        self
    }

    pub fn revision(&self, key: TileKey) -> u32 {
        self.revisions.get(&key).copied().unwrap_or(0)
    }
}

impl TileSource for MemoryTileSource {
    fn imagery(&mut self, key: TileKey) -> Result<Option<TileImage>, TileError> {
        Ok(self.imagery.get(&key).cloned())
    }

    fn peek_cached_imagery(&self, key: TileKey) -> Option<TileImage> {
        self.imagery.get(&key).cloned()
    }

    fn night_lights(&mut self, key: TileKey) -> Result<Option<TileImage>, TileError> {
        Ok(self.night_lights.get(&key).cloned())
    }

    fn peek_cached_night_lights(&self, key: TileKey) -> Option<TileImage> {
        self.night_lights.get(&key).cloned()
    }

    fn elevation(&mut self, key: TileKey) -> Result<Option<TileElevation>, TileError> {
        Ok(self.elevation.get(&key).cloned())
    }

    fn peek_cached_elevation(&self, key: TileKey) -> Option<TileElevation> {
        self.elevation.get(&key).cloned()
    }
}

/// A tile source backed by a local filesystem directory containing tile files.
///
/// Looks up imagery at `{base_dir}/{z}/{x}/{y}.raw` or `{base_dir}/{z}_{x}_{y}.raw` (or `.rgba`).
/// Looks up elevation at `{base_dir}/{z}/{x}/{y}.elev` or `{base_dir}/{z}_{x}_{y}.elev` (or `.bin`).
#[derive(Debug, Clone)]
pub struct DirectoryTileSource {
    base_dir: std::path::PathBuf,
    default_tile_size: u32,
    max_disk_bytes: u64,
}

impl DirectoryTileSource {
    pub const DEFAULT_MAX_DISK_BYTES: u64 = 256 * 1024 * 1024; // 256 MB

    pub fn new(base_dir: impl Into<std::path::PathBuf>) -> Self {
        Self {
            base_dir: base_dir.into(),
            default_tile_size: 256,
            max_disk_bytes: Self::DEFAULT_MAX_DISK_BYTES,
        }
    }

    pub fn with_tile_size(mut self, size: u32) -> Self {
        self.default_tile_size = size;
        self
    }

    pub fn with_max_disk_bytes(mut self, max_bytes: u64) -> Self {
        self.max_disk_bytes = max_bytes;
        self
    }

    pub fn max_disk_bytes(&self) -> u64 {
        self.max_disk_bytes
    }

    pub fn base_dir(&self) -> &std::path::Path {
        &self.base_dir
    }

    /// Computes the total byte footprint of all tile files within `base_dir`.
    pub fn disk_usage_bytes(&self) -> std::io::Result<u64> {
        let mut total = 0u64;
        if !self.base_dir.exists() {
            return Ok(0);
        }
        for path in walk_files(&self.base_dir)? {
            if let Ok(meta) = path.metadata() {
                if meta.is_file() {
                    total += meta.len();
                }
            }
        }
        Ok(total)
    }

    /// Enforces `max_bytes` ceiling by evicting the oldest modified tile files on disk.
    /// Returns the number of files deleted.
    pub fn evict_disk_cache(&self, max_bytes: u64) -> std::io::Result<usize> {
        if !self.base_dir.exists() {
            return Ok(0);
        }
        let mut files: Vec<(std::path::PathBuf, u64, std::time::SystemTime)> = Vec::new();
        let mut total_bytes = 0u64;

        for path in walk_files(&self.base_dir)? {
            if let Ok(meta) = path.metadata() {
                if meta.is_file() {
                    let len = meta.len();
                    total_bytes += len;
                    let mtime = meta.modified().unwrap_or(std::time::SystemTime::UNIX_EPOCH);
                    files.push((path, len, mtime));
                }
            }
        }

        if total_bytes <= max_bytes {
            return Ok(0);
        }

        // Sort oldest first (LRU order based on file modification timestamp)
        files.sort_by_key(|(_, _, mtime)| *mtime);

        let mut evicted = 0;
        for (path, len, _) in files {
            if total_bytes <= max_bytes {
                break;
            }
            if std::fs::remove_file(&path).is_ok() {
                total_bytes = total_bytes.saturating_sub(len);
                evicted += 1;
            }
        }

        Ok(evicted)
    }

    /// Enforces the configured `max_disk_bytes` ceiling (default 256 MB).
    pub fn enforce_disk_ceiling(&self) -> std::io::Result<usize> {
        self.evict_disk_cache(self.max_disk_bytes)
    }

    /// Writes an image tile to disk at `{base_dir}/{level}/{x}/{y}.raw` with `[w, h]` header,
    /// then enforces the disk cache ceiling.
    pub fn write_imagery(
        &self,
        key: TileKey,
        image: &TileImage,
    ) -> std::io::Result<std::path::PathBuf> {
        let dir = self.base_dir.join(format!("{}/{}", key.level, key.x));
        std::fs::create_dir_all(&dir)?;
        let path = dir.join(format!("{}.raw", key.y));

        let mut data = Vec::with_capacity(8 + image.pixels.len());
        data.extend_from_slice(&image.width.to_le_bytes());
        data.extend_from_slice(&image.height.to_le_bytes());
        data.extend_from_slice(&image.pixels);

        std::fs::write(&path, &data)?;
        let _ = self.enforce_disk_ceiling();
        Ok(path)
    }

    /// Writes an elevation tile to disk at `{base_dir}/{level}/{x}/{y}.elev` with `[w, h]` header,
    /// then enforces the disk cache ceiling.
    pub fn write_elevation(
        &self,
        key: TileKey,
        elevation: &TileElevation,
    ) -> std::io::Result<std::path::PathBuf> {
        let dir = self.base_dir.join(format!("{}/{}", key.level, key.x));
        std::fs::create_dir_all(&dir)?;
        let path = dir.join(format!("{}.elev", key.y));

        let mut data = Vec::with_capacity(8 + elevation.heights_m.len() * 4);
        data.extend_from_slice(&elevation.width.to_le_bytes());
        data.extend_from_slice(&elevation.height.to_le_bytes());
        for h in &elevation.heights_m {
            data.extend_from_slice(&h.to_le_bytes());
        }

        std::fs::write(&path, &data)?;
        let _ = self.enforce_disk_ceiling();
        Ok(path)
    }
}

impl TileSource for DirectoryTileSource {
    fn imagery(&mut self, key: TileKey) -> Result<Option<TileImage>, TileError> {
        let candidates = [
            self.base_dir
                .join(format!("{}/{}/{}.raw", key.level, key.x, key.y)),
            self.base_dir
                .join(format!("{}/{}/{}.rgba", key.level, key.x, key.y)),
            self.base_dir
                .join(format!("{}_{}_{}.raw", key.level, key.x, key.y)),
            self.base_dir
                .join(format!("{}_{}_{}.rgba", key.level, key.x, key.y)),
        ];

        let path = match candidates.into_iter().find(|p| p.is_file()) {
            Some(p) => p,
            None => return Ok(None),
        };

        let bytes = std::fs::read(&path)
            .map_err(|e| TileError::Transport(format!("failed reading {}: {e}", path.display())))?;

        if bytes.is_empty() {
            return Ok(None);
        }

        // Check if prefixed with [u32 width, u32 height] (8 bytes)
        if bytes.len() >= 8 {
            let w = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            let h = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
            if w > 0 && h > 0 && bytes.len() == 8 + (w as usize * h as usize * 4) {
                return Ok(Some(TileImage {
                    width: w,
                    height: h,
                    pixels: bytes[8..].to_vec(),
                }));
            }
        }

        // Check if raw RGBA byte buffer of default_tile_size
        let expected_default =
            self.default_tile_size as usize * self.default_tile_size as usize * 4;
        if bytes.len() == expected_default {
            return Ok(Some(TileImage {
                width: self.default_tile_size,
                height: self.default_tile_size,
                pixels: bytes,
            }));
        }

        // Infer square dimensions if bytes length is a multiple of 4
        if bytes.len().is_multiple_of(4) {
            let pixels = bytes.len() / 4;
            let side = (pixels as f64).sqrt().round() as usize;
            if side * side == pixels {
                return Ok(Some(TileImage {
                    width: side as u32,
                    height: side as u32,
                    pixels: bytes,
                }));
            }
        }

        Err(TileError::Decode(format!(
            "invalid image tile data length {} at {}",
            bytes.len(),
            path.display()
        )))
    }

    fn elevation(&mut self, key: TileKey) -> Result<Option<TileElevation>, TileError> {
        let candidates = [
            self.base_dir
                .join(format!("{}/{}/{}.elev", key.level, key.x, key.y)),
            self.base_dir
                .join(format!("{}/{}/{}.bin", key.level, key.x, key.y)),
            self.base_dir
                .join(format!("{}_{}_{}.elev", key.level, key.x, key.y)),
            self.base_dir
                .join(format!("{}_{}_{}.bin", key.level, key.x, key.y)),
        ];

        let path = match candidates.into_iter().find(|p| p.is_file()) {
            Some(p) => p,
            None => return Ok(None),
        };

        let bytes = std::fs::read(&path)
            .map_err(|e| TileError::Transport(format!("failed reading {}: {e}", path.display())))?;

        if bytes.is_empty() {
            return Ok(None);
        }

        let (w, h, data_bytes) = if bytes.len() >= 8 {
            let w = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            let h = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
            if w > 0 && h > 0 && bytes.len() == 8 + (w as usize * h as usize * 4) {
                (w, h, &bytes[8..])
            } else {
                let count = bytes.len() / 4;
                let side = (count as f64).sqrt().round() as u32;
                if (side as usize * side as usize * 4) == bytes.len() {
                    (side, side, bytes.as_slice())
                } else {
                    return Err(TileError::Decode(format!(
                        "invalid elevation tile data length {} at {}",
                        bytes.len(),
                        path.display()
                    )));
                }
            }
        } else {
            let count = bytes.len() / 4;
            let side = (count as f64).sqrt().round() as u32;
            if side > 0 && (side as usize * side as usize * 4) == bytes.len() {
                (side, side, bytes.as_slice())
            } else {
                return Err(TileError::Decode(format!(
                    "elevation file length {} invalid at {}",
                    bytes.len(),
                    path.display()
                )));
            }
        };

        let heights_m: Vec<f32> = data_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();

        Ok(Some(TileElevation {
            width: w,
            height: h,
            heights_m,
        }))
    }
}

fn walk_files(dir: &std::path::Path) -> std::io::Result<Vec<std::path::PathBuf>> {
    let mut files = Vec::new();
    if dir.is_dir() {
        for entry in std::fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.is_dir() {
                files.extend(walk_files(&path)?);
            } else if path.is_file() {
                files.push(path);
            }
        }
    }
    Ok(files)
}
