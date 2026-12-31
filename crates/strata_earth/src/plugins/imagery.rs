use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use strata_render::scene3d::RetainedTileTexture;

use crate::astro::embedded_land_mask;
use crate::geodesy::{TileKey, TileProjection};
use crate::worker::{sample_tile_uv_at_grid, tile_grid_x, tile_grid_y};

use super::hash_rgba_64;

/// Fast equirectangular sampler backed by the embedded Natural Earth land mask.
#[inline]
pub fn sample_land_mask_at(lat_deg: f64, lon_deg: f64) -> f32 {
    let mask = embedded_land_mask();
    let w = mask.width as usize;
    let h = mask.height as usize;
    if w == 0 || h == 0 || mask.rgba8.len() < w * h * 4 {
        return 0.0;
    }
    let lon_norm = (lon_deg + 180.0).rem_euclid(360.0);
    let u = (lon_norm / 360.0).clamp(0.0, 0.999_999);
    let v = (0.5 - lat_deg.clamp(-89.999, 89.999) / 180.0).clamp(0.0, 0.999_999);
    let fx = u * (w as f64 - 1.0);
    let fy = v * (h as f64 - 1.0);
    let x0 = fx.floor() as usize;
    let y0 = fy.floor() as usize;
    let x1 = (x0 + 1) % w;
    let y1 = (y0 + 1).min(h - 1);
    let tx = (fx - x0 as f64) as f32;
    let ty = (fy - y0 as f64) as f32;

    let r00 = mask.rgba8[(y0 * w + x0) * 4] as f32 / 255.0;
    let r10 = mask.rgba8[(y0 * w + x1) * 4] as f32 / 255.0;
    let r01 = mask.rgba8[(y1 * w + x0) * 4] as f32 / 255.0;
    let r11 = mask.rgba8[(y1 * w + x1) * 4] as f32 / 255.0;

    let top = r00 + (r10 - r00) * tx;
    let bot = r01 + (r11 - r01) * tx;
    (top + (bot - top) * ty).clamp(0.0, 1.0)
}

/// Zero-copy read-only view over cached tile imagery loaded in the latest world build.
#[derive(Clone)]
pub struct LoadedTileImagerySnapshot {
    pub projection: TileProjection,
    /// Sorted highest-zoom-level-first for finest coastal sampling.
    pub tiles: Vec<(TileKey, Arc<RetainedTileTexture>)>,
}

impl Default for LoadedTileImagerySnapshot {
    fn default() -> Self {
        Self {
            projection: TileProjection::WebMercator,
            tiles: Vec::new(),
        }
    }
}

impl LoadedTileImagerySnapshot {
    /// Samples the RGBA8 texel under `(lat_deg, lon_deg)` from the finest loaded tile, if any.
    pub fn sample_rgba(&self, lat_deg: f64, lon_deg: f64) -> Option<[u8; 4]> {
        if self.tiles.is_empty() {
            return None;
        }
        let gx = tile_grid_x(lon_deg);
        let gy = tile_grid_y(self.projection, lat_deg);
        for (tile, tex) in &self.tiles {
            if tex.width == 0 || tex.height == 0 {
                continue;
            }
            if let Some((u, v)) = sample_tile_uv_at_grid(*tile, gx, gy) {
                if let Some(rgba) = sample_tex_rgba(tex, u, v) {
                    return Some(rgba);
                }
            }
        }
        None
    }
}

#[inline]
fn sample_tex_rgba_box4(tex: &RetainedTileTexture, u: f32, v: f32) -> Option<[u8; 4]> {
    if tex.width == 0 || tex.height == 0 {
        return None;
    }
    let du = 0.5 / (tex.width as f32).max(1.0);
    let dv = 0.5 / (tex.height as f32).max(1.0);
    let taps = [
        ((u - du).clamp(0.0, 1.0), (v - dv).clamp(0.0, 1.0)),
        ((u + du).clamp(0.0, 1.0), (v - dv).clamp(0.0, 1.0)),
        ((u - du).clamp(0.0, 1.0), (v + dv).clamp(0.0, 1.0)),
        ((u + du).clamp(0.0, 1.0), (v + dv).clamp(0.0, 1.0)),
    ];
    let mut sum = [0u32; 4];
    let mut cnt = 0u32;
    for (tu, tv) in taps {
        if let Some(c) = sample_tex_rgba(tex, tu, tv) {
            sum[0] += c[0] as u32;
            sum[1] += c[1] as u32;
            sum[2] += c[2] as u32;
            sum[3] += c[3] as u32;
            cnt += 1;
        }
    }
    if cnt == 0 {
        return None;
    }
    Some([
        ((sum[0] + cnt / 2) / cnt) as u8,
        ((sum[1] + cnt / 2) / cnt) as u8,
        ((sum[2] + cnt / 2) / cnt) as u8,
        ((sum[3] + cnt / 2) / cnt) as u8,
    ])
}

#[inline]
fn sample_tex_rgba(tex: &RetainedTileTexture, u: f32, v: f32) -> Option<[u8; 4]> {
    if tex.width == 0 || tex.height == 0 {
        return None;
    }
    let px = ((u * (tex.width as f32 - 1.0)).round() as usize).min(tex.width as usize - 1);
    let py = ((v * (tex.height as f32 - 1.0)).round() as usize).min(tex.height as usize - 1);
    let idx = (py * tex.width as usize + px) * 4;
    if idx + 3 < tex.rgba8.len() {
        Some([
            tex.rgba8[idx],
            tex.rgba8[idx + 1],
            tex.rgba8[idx + 2],
            tex.rgba8[idx + 3],
        ])
    } else {
        None
    }
}

/// O(1) spatially indexed read-only imagery view probed by present zoom-level bitmask.
pub(crate) struct IndexedTileImagery {
    pub(crate) projection: TileProjection,
    pub(crate) tiles: Vec<(TileKey, Arc<RetainedTileTexture>)>,
    index: HashMap<TileKey, usize>,
    level_mask: u32,
    pub(crate) content_sig: u64,
}

impl IndexedTileImagery {
    pub(crate) fn from_tiles(
        projection: TileProjection,
        tiles: Vec<(TileKey, Arc<RetainedTileTexture>)>,
    ) -> Self {
        let mut index = HashMap::with_capacity(tiles.len());
        let mut level_mask = 0u32;
        let mut content_sig = 0xcbf2_9ce4_8422_2325u64;
        for (i, (key, tex)) in tiles.iter().enumerate() {
            if tex.width == 0 || tex.height == 0 {
                continue;
            }
            if key.level < 32 {
                level_mask |= 1u32 << key.level;
                index.entry(*key).or_insert(i);
            }
            let kbits = ((key.level as u64) << 56) | ((key.x as u64) << 28) | (key.y as u64);
            content_sig ^= kbits;
            content_sig = content_sig.wrapping_mul(0x1000_0000_1b3);
            content_sig ^= tex.id;
            content_sig = content_sig.wrapping_mul(0x1000_0000_1b3);
            content_sig ^= tex.revision;
            content_sig = content_sig.wrapping_mul(0x1000_0000_1b3);
        }
        Self {
            projection,
            tiles,
            index,
            level_mask,
            content_sig,
        }
    }

    pub(crate) fn from_snapshot(snap: &LoadedTileImagerySnapshot) -> Self {
        let mut tiles = snap.tiles.clone();
        tiles.sort_by_key(|(k, _)| (std::cmp::Reverse(k.level), k.x, k.y));
        Self::from_tiles(snap.projection, tiles)
    }

    /// O(1) lookup using precomputed normalized grid coordinates `(gx, gy) in [0.0..=1.0]`.
    #[inline]
    pub(crate) fn sample_rgba_at_grid(&self, gx: f64, gy: f64) -> Option<[u8; 4]> {
        let mut mask = self.level_mask;
        while mask != 0 {
            let level = (31 - mask.leading_zeros()) as u8;
            mask &= !(1u32 << level);
            let per_axis_u32 = 1u32 << level;
            let per_axis = per_axis_u32 as f64;
            let fx = gx * per_axis;
            let fy = gy * per_axis;
            let tx = (fx.floor() as u32).min(per_axis_u32 - 1);
            let ty = (fy.floor() as u32).min(per_axis_u32 - 1);
            if let Some(&idx) = self.index.get(&TileKey::new(level, tx, ty)) {
                let u = (fx - tx as f64).clamp(0.0, 1.0) as f32;
                let v = (fy - ty as f64).clamp(0.0, 1.0) as f32;
                if let Some(rgba) = sample_tex_rgba(&self.tiles[idx].1, u, v) {
                    return Some(rgba);
                }
            }
            // Exact tile-edge boundary fallback matching inclusive `[0.0..=1.0]` UV membership.
            let on_x_edge = tx > 0 && (fx - tx as f64) == 0.0;
            let on_y_edge = ty > 0 && (fy - ty as f64) == 0.0;
            if on_x_edge {
                if let Some(&idx) = self.index.get(&TileKey::new(level, tx - 1, ty)) {
                    let v = (fy - ty as f64).clamp(0.0, 1.0) as f32;
                    if let Some(rgba) = sample_tex_rgba(&self.tiles[idx].1, 1.0, v) {
                        return Some(rgba);
                    }
                }
            }
            if on_y_edge {
                if let Some(&idx) = self.index.get(&TileKey::new(level, tx, ty - 1)) {
                    let u = (fx - tx as f64).clamp(0.0, 1.0) as f32;
                    if let Some(rgba) = sample_tex_rgba(&self.tiles[idx].1, u, 1.0) {
                        return Some(rgba);
                    }
                }
            }
        }
        None
    }

    /// Deterministic 4-tap 2x2 box-filtered RGBA8 lookup capped at `max_level` (derived from
    /// SDF `cell_size_m`) so fine streamed imagery never aliases into shoreline speckles.
    /// Falls back to the coarsest resident level above `max_level` if no tile `<= max_level` covers `(gx, gy)`.
    #[inline]
    pub(crate) fn sample_rgba_filtered_at_level(
        &self,
        gx: f64,
        gy: f64,
        max_level: u8,
    ) -> Option<[u8; 4]> {
        let cap = max_level.min(31);
        let cap_mask = if cap >= 31 {
            u32::MAX
        } else {
            (1u32 << (cap + 1)) - 1
        };

        let sample_level = |level: u8| -> Option<[u8; 4]> {
            let per_axis_u32 = 1u32 << level;
            let per_axis = per_axis_u32 as f64;
            let fx = gx * per_axis;
            let fy = gy * per_axis;
            let tx = (fx.floor() as u32).min(per_axis_u32 - 1);
            let ty = (fy.floor() as u32).min(per_axis_u32 - 1);
            if let Some(&idx) = self.index.get(&TileKey::new(level, tx, ty)) {
                let u = (fx - tx as f64).clamp(0.0, 1.0) as f32;
                let v = (fy - ty as f64).clamp(0.0, 1.0) as f32;
                if let Some(rgba) = sample_tex_rgba_box4(&self.tiles[idx].1, u, v) {
                    return Some(rgba);
                }
            }
            let on_x_edge = tx > 0 && (fx - tx as f64) == 0.0;
            let on_y_edge = ty > 0 && (fy - ty as f64) == 0.0;
            if on_x_edge {
                if let Some(&idx) = self.index.get(&TileKey::new(level, tx - 1, ty)) {
                    let v = (fy - ty as f64).clamp(0.0, 1.0) as f32;
                    if let Some(rgba) = sample_tex_rgba_box4(&self.tiles[idx].1, 1.0, v) {
                        return Some(rgba);
                    }
                }
            }
            if on_y_edge {
                if let Some(&idx) = self.index.get(&TileKey::new(level, tx, ty - 1)) {
                    let u = (fx - tx as f64).clamp(0.0, 1.0) as f32;
                    if let Some(rgba) = sample_tex_rgba_box4(&self.tiles[idx].1, u, 1.0) {
                        return Some(rgba);
                    }
                }
            }
            None
        };

        // Prefer the finest available level at or below `max_level`.
        let mut mask = self.level_mask & cap_mask;
        while mask != 0 {
            let level = (31 - mask.leading_zeros()) as u8;
            mask &= !(1u32 << level);
            if let Some(rgba) = sample_level(level) {
                return Some(rgba);
            }
        }

        // Fallback: coarsest available level above `max_level` (keeps coverage even if only fine tiles exist).
        let mut over = self.level_mask & !cap_mask;
        while over != 0 {
            let level = over.trailing_zeros() as u8;
            over &= !(1u32 << level);
            if let Some(rgba) = sample_level(level) {
                return Some(rgba);
            }
        }
        None
    }

    /// O(1) RGBA8 lookup computing normalized projection coordinates once.
    #[inline]
    pub(crate) fn sample_rgba(&self, lat_deg: f64, lon_deg: f64) -> Option<[u8; 4]> {
        if self.level_mask == 0 {
            return None;
        }
        let gx = tile_grid_x(lon_deg);
        let gy = tile_grid_y(self.projection, lat_deg);
        self.sample_rgba_at_grid(gx, gy)
    }
}

/// Cached entry for custom textures injected by plugins mid-work.
#[derive(Clone)]
pub(crate) struct CachedPluginTexEntry {
    pub(crate) id: u64,
    pub(crate) pixel_hash: u64,
    pub(crate) revision: u64,
    pub(crate) last_used_frame: u64,
    pub(crate) texture: Arc<RetainedTileTexture>,
}

/// Texture uploader allowing plugins to inject procedural or overlay textures per frame/tile.
pub struct EarthTextureInjector<'a> {
    pub(crate) textures_out: &'a mut Vec<Arc<RetainedTileTexture>>,
    pub(crate) seen_tex_ids: &'a mut HashSet<u64>,
    pub(crate) cache: &'a mut HashMap<u64, CachedPluginTexEntry>,
    pub(crate) next_tex_id: &'a mut u64,
    pub(crate) frame_counter: u64,
}

impl<'a> EarthTextureInjector<'a> {
    /// Registers or reuses an RGBA8 texture identified by caller `cache_key`, returning `(id, revision)`.
    pub fn inject_texture(
        &mut self,
        cache_key: u64,
        width: u32,
        height: u32,
        rgba8: Vec<u8>,
    ) -> (u64, u64) {
        let pixel_hash = hash_rgba_64(&rgba8);
        if let Some(entry) = self.cache.get_mut(&cache_key) {
            entry.last_used_frame = self.frame_counter;
            if entry.pixel_hash == pixel_hash
                && entry.texture.width == width
                && entry.texture.height == height
            {
                if self.seen_tex_ids.insert(entry.id) {
                    self.textures_out.push(Arc::clone(&entry.texture));
                }
                return (entry.id, entry.revision);
            }
            let rev = entry.revision + 1;
            let tex = Arc::new(RetainedTileTexture {
                id: entry.id,
                revision: rev,
                width,
                height,
                rgba8: Arc::new(rgba8),
            });
            let id = entry.id;
            entry.pixel_hash = pixel_hash;
            entry.revision = rev;
            entry.texture = Arc::clone(&tex);
            if self.seen_tex_ids.insert(id) {
                self.textures_out.push(tex);
            }
            return (id, rev);
        }

        let id = *self.next_tex_id;
        *self.next_tex_id += 1;
        let tex = Arc::new(RetainedTileTexture {
            id,
            revision: 1,
            width,
            height,
            rgba8: Arc::new(rgba8),
        });
        if self.seen_tex_ids.insert(id) {
            self.textures_out.push(Arc::clone(&tex));
        }
        self.cache.insert(
            cache_key,
            CachedPluginTexEntry {
                id,
                pixel_hash,
                revision: 1,
                last_used_frame: self.frame_counter,
                texture: tex,
            },
        );
        (id, 1)
    }
}
