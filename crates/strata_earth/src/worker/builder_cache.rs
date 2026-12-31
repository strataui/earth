use crate::geodesy::TileKey;
use crate::tiles::{TileElevation, TileImage, TileSource};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use strata_render::scene3d::RetainedTileTexture;
use super::types::{hash_bytes_64, RetainedBuildStats, CachedTexEntry};
use super::builder::RetainedTerrainBuilder;
use super::dynamic_meshes::ancestor_uv_point;

impl RetainedTerrainBuilder {
    pub(super) fn cache_tile_texture(
        map: &mut HashMap<TileKey, CachedTexEntry>,
        next_tex_id: &mut u64,
        frame_counter: u64,
        key: TileKey,
        img: &TileImage,
        stats: &mut RetainedBuildStats,
    ) -> (u64, u64, Arc<RetainedTileTexture>) {
        let pixel_hash = hash_bytes_64(&img.pixels);
        if let Some(entry) = map.get_mut(&key) {
            if entry.pixel_hash == pixel_hash
                && entry.texture.width == img.width
                && entry.texture.height == img.height
            {
                entry.last_used_frame = frame_counter;
                stats.texture_cache_hits += 1;
                return (entry.id, entry.revision, Arc::clone(&entry.texture));
            }
            // Allocate a distinct texture ID when pixel content changes (e.g. embedded basemap
            // placeholder replaced by live network imagery at the same z/x/y) so GPU crossfade
            // can keep the outgoing texture resident in a separate atlas layer while fading in.
            let id = *next_tex_id;
            *next_tex_id += 1;
            let rev = entry.revision + 1;
            let tex = Arc::new(RetainedTileTexture {
                id,
                revision: rev,
                width: img.width,
                height: img.height,
                rgba8: Arc::new(img.pixels.clone()),
            });
            map.insert(
                key,
                CachedTexEntry {
                    id,
                    pixel_hash,
                    revision: rev,
                    last_used_frame: frame_counter,
                    texture: Arc::clone(&tex),
                },
            );
            stats.texture_cache_misses += 1;
            return (id, rev, tex);
        }

        let id = *next_tex_id;
        *next_tex_id += 1;
        let tex = Arc::new(RetainedTileTexture {
            id,
            revision: 1,
            width: img.width,
            height: img.height,
            rgba8: Arc::new(img.pixels.clone()),
        });
        map.insert(
            key,
            CachedTexEntry {
                id,
                pixel_hash,
                revision: 1,
                last_used_frame: frame_counter,
                texture: Arc::clone(&tex),
            },
        );
        stats.texture_cache_misses += 1;
        (id, 1, tex)
    }

    pub(super) fn resolve_or_cache_texture(
        &mut self,
        key: TileKey,
        img: &TileImage,
        stats: &mut RetainedBuildStats,
    ) -> (u64, u64, Arc<RetainedTileTexture>) {
        Self::cache_tile_texture(
            &mut self.textures,
            &mut self.next_tex_id,
            self.frame_counter,
            key,
            img,
            stats,
        )
    }

    pub(super) fn ancestor_uv_rect(leaf: TileKey, anc: TileKey) -> [f32; 4] {
        if leaf == anc {
            return [0.0, 0.0, 1.0, 1.0];
        }
        let (u0, v0) = ancestor_uv_point(leaf, anc, 0.0, 0.0);
        let (u1, v1) = ancestor_uv_point(leaf, anc, 1.0, 1.0);
        [u0, v0, u1, v1]
    }

    pub(super) fn ancestor_at_level(mut key: TileKey, target_level: u8) -> Option<TileKey> {
        while key.level > target_level {
            key = key.parent()?;
        }
        Some(key)
    }

    pub(super) fn resolve_imagery_or_ancestor(
        &mut self,
        key: TileKey,
        source: &mut dyn TileSource,
        max_level: u8,
        stats: &mut RetainedBuildStats,
    ) -> Option<(TileKey, u64, u64, [f32; 4], Arc<RetainedTileTexture>)> {
        let probe = Self::ancestor_at_level(key, max_level)?;

        // Request exact leaf once (queues async network download if not cached).
        if let Ok(Some(img)) = source.imagery(probe) {
            if !img.pixels.is_empty() {
                let (id, rev, tex) = self.resolve_or_cache_texture(probe, &img, stats);
                if probe != key {
                    stats.ancestor_fallbacks += 1;
                }
                return Some((probe, id, rev, Self::ancestor_uv_rect(key, probe), tex));
            }
        }
        // Instant placeholder/offline fallback at the exact requested level (e.g. z=0..=4)
        // while the active network provider downloads that tile asynchronously.
        if let Some(img) = source.peek_cached_imagery(probe) {
            if !img.pixels.is_empty() {
                let (id, rev, tex) = self.resolve_or_cache_texture(probe, &img, stats);
                if probe != key {
                    stats.ancestor_fallbacks += 1;
                }
                return Some((probe, id, rev, Self::ancestor_uv_rect(key, probe), tex));
            }
        }

        // Walk ancestors without issuing spurious network fetches for intermediate missing levels,
        // while keeping coarse-to-fine stepping-stone tiers queued whenever the zoom gap > 2 levels.
        let request_steps = |src: &mut dyn TileSource, best_lvl: u8| {
            if probe.level <= best_lvl.saturating_add(2) {
                return;
            }
            let mut step_lvl = best_lvl.saturating_add(3);
            let max_step = probe.level.saturating_sub(2);
            while step_lvl <= max_step {
                if let Some(step) = Self::ancestor_at_level(probe, step_lvl) {
                    let _ = src.imagery(step);
                }
                step_lvl = step_lvl.saturating_add(3);
            }
        };

        let mut anc = probe.parent();
        while let Some(a) = anc {
            if a.level <= crate::basemap::MAX_EMBEDDED_BASE_LEVEL {
                request_steps(source, a.level);
                if let Ok(Some(img)) = source.imagery(a) {
                    if !img.pixels.is_empty() {
                        let (id, rev, tex) = self.resolve_or_cache_texture(a, &img, stats);
                        stats.ancestor_fallbacks += 1;
                        return Some((a, id, rev, Self::ancestor_uv_rect(key, a), tex));
                    }
                }
            }
            if let Some(entry) = self.textures.get_mut(&a) {
                request_steps(source, a.level);
                entry.last_used_frame = self.frame_counter;
                stats.ancestor_fallbacks += 1;
                return Some((
                    a,
                    entry.id,
                    entry.revision,
                    Self::ancestor_uv_rect(key, a),
                    Arc::clone(&entry.texture),
                ));
            }
            if let Some(img) = source.peek_cached_imagery(a) {
                if !img.pixels.is_empty() {
                    request_steps(source, a.level);
                    let (id, rev, tex) = self.resolve_or_cache_texture(a, &img, stats);
                    stats.ancestor_fallbacks += 1;
                    return Some((a, id, rev, Self::ancestor_uv_rect(key, a), tex));
                }
            }
            anc = a.parent();
        }
        None
    }

    pub(super) fn resolve_night_lights_or_ancestor(
        &mut self,
        key: TileKey,
        source: &mut dyn TileSource,
        stats: &mut RetainedBuildStats,
    ) -> Option<(u64, u64, [f32; 4], Arc<RetainedTileTexture>)> {
        let top = Self::ancestor_at_level(key, 8)?;
        if top.level < 5 {
            return None;
        }
        if let Ok(Some(img)) = source.night_lights(top) {
            if !img.pixels.is_empty() {
                let (id, rev, tex) = Self::cache_tile_texture(
                    &mut self.night_textures,
                    &mut self.next_tex_id,
                    self.frame_counter,
                    top,
                    &img,
                    stats,
                );
                return Some((id, rev, Self::ancestor_uv_rect(key, top), tex));
            }
        }
        let mut anc = top.parent();
        while let Some(a) = anc {
            if a.level < 5 {
                break;
            }
            if let Some(entry) = self.night_textures.get_mut(&a) {
                entry.last_used_frame = self.frame_counter;
                return Some((
                    entry.id,
                    entry.revision,
                    Self::ancestor_uv_rect(key, a),
                    Arc::clone(&entry.texture),
                ));
            }
            if let Some(img) = source.peek_cached_night_lights(a) {
                if !img.pixels.is_empty() {
                    let (id, rev, tex) = Self::cache_tile_texture(
                        &mut self.night_textures,
                        &mut self.next_tex_id,
                        self.frame_counter,
                        a,
                        &img,
                        stats,
                    );
                    return Some((id, rev, Self::ancestor_uv_rect(key, a), tex));
                }
            }
            anc = a.parent();
        }
        None
    }

    pub(super) fn resolve_night_for_tile(
        &mut self,
        key: TileKey,
        want_night_tiles: bool,
        source: &mut dyn TileSource,
        stats: &mut RetainedBuildStats,
        textures_out: &mut Vec<Arc<RetainedTileTexture>>,
        seen_tex_ids: &mut HashSet<u64>,
    ) -> (Option<u64>, u64, [f32; 4]) {
        if !want_night_tiles {
            return (None, 0, [0.0, 0.0, 1.0, 1.0]);
        }
        if let Some((nid, nrev, nrect, ntex)) =
            self.resolve_night_lights_or_ancestor(key, source, stats)
        {
            if seen_tex_ids.insert(nid) {
                textures_out.push(ntex);
            }
            (Some(nid), nrev, nrect)
        } else {
            (None, 0, [0.0, 0.0, 1.0, 1.0])
        }
    }

    pub(super) fn prune_lru_caches(&mut self) {
        const MAX_CACHED_MESHES: usize = 768;
        const MAX_CACHED_TEXTURES: usize = 1024;
        const MAX_CACHED_NIGHT: usize = 256;
        const MAX_CACHED_ELEV_MEANS: usize = 1024;

        fn trim_oldest<K: Clone + Eq + std::hash::Hash, V>(
            map: &mut HashMap<K, V>,
            cap: usize,
            frame_of: fn(&V) -> u64,
        ) {
            if map.len() <= cap {
                return;
            }
            let target = cap * 3 / 4;
            let mut entries: Vec<(K, u64)> =
                map.iter().map(|(k, v)| (k.clone(), frame_of(v))).collect();
            entries.sort_by_key(|&(_, f)| f);
            let remove_n = entries.len().saturating_sub(target);
            for (k, _) in entries.into_iter().take(remove_n) {
                map.remove(&k);
            }
        }

        trim_oldest(&mut self.meshes, MAX_CACHED_MESHES, |m| m.last_used_frame);
        trim_oldest(&mut self.textures, MAX_CACHED_TEXTURES, |t| {
            t.last_used_frame
        });
        trim_oldest(&mut self.night_textures, MAX_CACHED_NIGHT, |t| {
            t.last_used_frame
        });
        trim_oldest(&mut self.plugin_textures, MAX_CACHED_TEXTURES, |t| {
            t.last_used_frame
        });
        if self.elev_mean_cache.len() > MAX_CACHED_ELEV_MEANS {
            self.elev_mean_cache.clear();
        }
    }

    pub(super) fn downsample_cached_children(
        key: TileKey,
        res: u32,
        source: &dyn TileSource,
    ) -> Option<TileElevation> {
        if key.level >= 15 {
            return None;
        }
        let mut kids: [Option<TileElevation>; 4] = [None, None, None, None];
        for (q, slot) in kids.iter_mut().enumerate() {
            let ck = key.child(q as u8)?;
            *slot = Some(source.peek_cached_elevation(ck)?);
        }
        let n = res.clamp(2, 65) as usize;
        let denom = (n - 1) as f32;
        let mut heights_m = Vec::with_capacity(n * n);
        for row in 0..n {
            let v = row as f32 / denom;
            let qy = if v >= 0.5 { 1usize } else { 0usize };
            let cv = (v * 2.0 - qy as f32).clamp(0.0, 1.0);
            for col in 0..n {
                let u = col as f32 / denom;
                let qx = if u >= 0.5 { 1usize } else { 0usize };
                let cu = (u * 2.0 - qx as f32).clamp(0.0, 1.0);
                let q_idx = (qy << 1) | qx;
                let h = kids[q_idx]
                    .as_ref()
                    .map(|k| k.sample_surface_bilinear(cu, cv))
                    .unwrap_or(0.0);
                heights_m.push(h);
            }
        }
        Some(TileElevation {
            width: n as u32,
            height: n as u32,
            heights_m,
        })
    }

    pub(super) fn resolve_elevation_or_ancestor(
        &self,
        key: TileKey,
        enabled: bool,
        source: &mut dyn TileSource,
    ) -> Result<(Option<TileElevation>, TileKey), ()> {
        if !enabled {
            return Ok((None, key));
        }
        let mut probe = key;
        if let Ok(Some(elev)) = source.elevation(key) {
            return Ok((Some(elev), key));
        }
        if key.level > 15 {
            if let Some(p15) = Self::ancestor_at_level(key, 15) {
                probe = p15;
                match source.elevation(p15) {
                    Ok(Some(elev)) => return Ok((Some(elev), p15)),
                    Ok(None) => {}
                    Err(_) => return Err(()),
                }
            }
        }
        let mut anc = probe.parent();
        while let Some(a) = anc {
            if let Some(elev) = source.peek_cached_elevation(a) {
                return Ok((Some(elev), a));
            }
            if let Some((_, arc)) = self.cached_elev_arcs.get(&a) {
                return Ok((Some((**arc).clone()), a));
            }
            anc = a.parent();
        }
        if probe.level > 6 {
            let step_lvl = if probe.level > 11 {
                11
            } else {
                probe.level.saturating_sub(3).max(5)
            };
            if let Some(step) = Self::ancestor_at_level(probe, step_lvl) {
                if let Ok(Some(elev)) = source.elevation(step) {
                    return Ok((Some(elev), step));
                }
            }
        }
        Ok((None, key))
    }
}
