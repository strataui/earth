use crate::geodesy::{TileKey, TileProjection};
use crate::tiles::TileElevation;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::{Duration, Instant};
use strata_render::scene3d::RetainedTileTexture;
use super::types::hash_elevation_64;
use super::elevation_neighbors::ResolvedLeafElev;

#[derive(Clone)]
pub(crate) struct GroundElevSnapshot {
    pub(crate) projection: TileProjection,
    /// Deterministically sorted by `(Reverse(level), x, y)` together with each tile's content hash.
    pub(crate) patches: Vec<(TileKey, u64, Arc<TileElevation>)>,
    /// O(1) tile lookup table mapping `TileKey -> index in patches`.
    index: HashMap<TileKey, usize>,
    /// Bitmask of zoom levels present in `patches` (`bit z` set for zoom level `z`).
    level_mask: u32,
    /// Deterministic content hash of all resident elevation patches for O(1) reactivity checks.
    content_hash: u64,
}

impl Default for GroundElevSnapshot {
    fn default() -> Self {
        Self {
            projection: TileProjection::WebMercator,
            patches: Vec::new(),
            index: HashMap::new(),
            level_mask: 0,
            content_hash: 0,
        }
    }
}

/// Maps longitude (degrees, arbitrary wrap) to normalized tile-grid X in `[0.0..=1.0]`.
#[inline]
pub(crate) fn tile_grid_x(lon_deg: f64) -> f64 {
    let lon_norm = (lon_deg + 180.0).rem_euclid(360.0) - 180.0;
    ((lon_norm + 180.0) / 360.0).clamp(0.0, 1.0)
}

/// Maps latitude (degrees) to normalized tile-grid Y in `[0.0..=1.0]` for `projection`.
#[inline]
pub(crate) fn tile_grid_y(projection: TileProjection, lat_deg: f64) -> f64 {
    match projection {
        TileProjection::WebMercator => {
            let sin_lat = lat_deg.clamp(-85.05112878, 85.05112878).to_radians().sin();
            (0.5 - ((1.0 + sin_lat) / (1.0 - sin_lat)).ln() / (4.0 * std::f64::consts::PI))
                .clamp(0.0, 1.0)
        }
        TileProjection::Geographic4326 => {
            ((90.0 - lat_deg.clamp(-90.0, 90.0)) / 180.0).clamp(0.0, 1.0)
        }
    }
}

/// Evaluates local tile `(u, v)` from precomputed normalized tile-grid coordinates `(gx, gy)`.
#[inline]
pub(crate) fn sample_tile_uv_at_grid(key: TileKey, gx: f64, gy: f64) -> Option<(f32, f32)> {
    let per_axis = key.tiles_per_axis() as f64;
    let tx = gx * per_axis - key.x as f64;
    let ty = gy * per_axis - key.y as f64;
    if (0.0..=1.0).contains(&tx) && (0.0..=1.0).contains(&ty) {
        Some((tx as f32, ty as f32))
    } else {
        None
    }
}

impl GroundElevSnapshot {
    pub(crate) fn from_patches(
        projection: TileProjection,
        mut patches: Vec<(TileKey, u64, Arc<TileElevation>)>,
    ) -> Self {
        patches.sort_by_key(|(k, _, _)| (std::cmp::Reverse(k.level), k.x, k.y));
        let mut index = HashMap::with_capacity(patches.len());
        let mut level_mask = 0u32;
        let mut content_hash = 0xcbf2_9ce4_8422_2325u64;
        content_hash ^= match projection {
            TileProjection::WebMercator => 1,
            TileProjection::Geographic4326 => 2,
        };
        content_hash = content_hash.wrapping_mul(0x0000_0100_0000_01b3);
        for (i, (key, h, _)) in patches.iter().enumerate() {
            if key.level < 32 {
                level_mask |= 1u32 << key.level;
                index.entry(*key).or_insert(i);
            }
            for word in [key.level as u64, key.x as u64, key.y as u64, *h] {
                content_hash ^= word;
                content_hash = content_hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        Self {
            projection,
            patches,
            index,
            level_mask,
            content_hash,
        }
    }

    #[inline]
    pub(crate) fn content_hash(&self) -> u64 {
        self.content_hash
    }

    #[inline]
    pub(crate) fn has_elevation_data(&self) -> bool {
        self.level_mask != 0
    }

    /// O(1) elevation lookup using precomputed normalized tile-grid coordinates `(gx, gy)`.
    #[inline]
    pub(crate) fn sample_elevation_at_grid_m(&self, gx: f64, gy: f64) -> f64 {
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
                return self.patches[idx].2.sample_surface_bilinear(u, v) as f64;
            }
            // Exact tile-edge boundary fallback matching inclusive `[0.0..=1.0]` UV membership.
            let on_x_edge = tx > 0 && (fx - tx as f64) == 0.0;
            let on_y_edge = ty > 0 && (fy - ty as f64) == 0.0;
            if on_x_edge {
                if let Some(&idx) = self.index.get(&TileKey::new(level, tx - 1, ty)) {
                    let v = (fy - ty as f64).clamp(0.0, 1.0) as f32;
                    return self.patches[idx].2.sample_surface_bilinear(1.0, v) as f64;
                }
            }
            if on_y_edge {
                if let Some(&idx) = self.index.get(&TileKey::new(level, tx, ty - 1)) {
                    let u = (fx - tx as f64).clamp(0.0, 1.0) as f32;
                    return self.patches[idx].2.sample_surface_bilinear(u, 1.0) as f64;
                }
            }
        }
        0.0
    }

    #[inline]
    pub(crate) fn sample_elevation_m(&self, lat_deg: f64, lon_deg: f64) -> f64 {
        if self.level_mask == 0 {
            return 0.0;
        }
        let gx = tile_grid_x(lon_deg);
        let gy = tile_grid_y(self.projection, lat_deg);
        self.sample_elevation_at_grid_m(gx, gy)
    }
}

pub(super) fn record_frame_elevation(
    arc_cache: &mut HashMap<TileKey, (u64, Arc<TileElevation>)>,
    frame_elevs: &mut HashMap<TileKey, (u64, Arc<TileElevation>)>,
    elev_tile: TileKey,
    elev_hash: u64,
    elev: Option<&TileElevation>,
) {
    let Some(grid) = elev else {
        return;
    };
    if frame_elevs.contains_key(&elev_tile) {
        return;
    }
    let arc = match arc_cache.get(&elev_tile) {
        Some((h, existing)) if *h == elev_hash => Arc::clone(existing),
        _ => {
            let created = Arc::new(grid.clone());
            arc_cache.insert(elev_tile, (elev_hash, Arc::clone(&created)));
            created
        }
    };
    frame_elevs.insert(elev_tile, (elev_hash, arc));
}

#[inline]
pub(super) fn tile_sub_uv_in_ancestor(child: TileKey, ancestor: TileKey) -> (f32, f32, f32, f32) {
    let dl = child.level.saturating_sub(ancestor.level);
    if dl == 0 {
        return (0.0, 0.0, 1.0, 1.0);
    }
    let shift = dl.min(24);
    let scale = (1u64 << shift) as f64;
    let dx = (child.x as u64).saturating_sub((ancestor.x as u64) << shift) as f64;
    let dy = (child.y as u64).saturating_sub((ancestor.y as u64) << shift) as f64;
    let u0 = (dx / scale).clamp(0.0, 1.0) as f32;
    let v0 = (dy / scale).clamp(0.0, 1.0) as f32;
    let u1 = ((dx + 1.0) / scale).clamp(0.0, 1.0) as f32;
    let v1 = ((dy + 1.0) / scale).clamp(0.0, 1.0) as f32;
    (u0, v0, u1, v1)
}

/// Duration of smooth cubic ease-out elevation morph-in when a finer DEM tile arrives.
pub(super) const DEM_MORPH_DURATION: Duration = Duration::from_millis(250);
/// Minimum max height difference (metres) before starting a smooth DEM morph.
pub(super) const DEM_MORPH_MIN_DELTA_M: f32 = 1.5;
/// Quantization steps over the morph window (24 steps over 250 ms ~= 96 Hz granularity).
pub(super) const DEM_MORPH_QUANT_STEPS: f32 = 24.0;

#[derive(Clone)]
pub(super) struct TileElevMorphState {
    pub(super) prev_grid: Vec<f32>,
    pub(super) target_grid: Vec<f32>,
    pub(super) grid: u32,
    pub(super) target_hash: u64,
    pub(super) started_at: Instant,
}

#[derive(Clone)]
pub(super) struct LastResolvedLeafElev {
    pub(super) elev_tile: TileKey,
    pub(super) elev_hash: u64,
    pub(super) elev: Option<Arc<TileElevation>>,
    pub(super) is_exact: bool,
    pub(super) is_synthesized: bool,
    pub(super) last_used_frame: u64,
}

#[derive(Clone)]
pub(super) struct LastLeafImagery {
    pub(super) resolved_key: TileKey,
    pub(super) tex_id: u64,
    pub(super) tex_rev: u64,
    pub(super) texture: Arc<RetainedTileTexture>,
}

#[derive(Clone)]
pub(super) struct TileImageryCrossfade {
    pub(super) prev_key: TileKey,
    pub(super) prev_tex_id: u64,
    pub(super) prev_tex_rev: u64,
    pub(super) prev_texture: Arc<RetainedTileTexture>,
    pub(super) target_key: TileKey,
    pub(super) target_tex_id: u64,
    pub(super) target_tex_rev: u64,
    pub(super) started_at: Instant,
}

pub(super) fn sample_leaf_elev_grid(
    leaf: TileKey,
    elev_tile: TileKey,
    elev: Option<&TileElevation>,
    grid: u32,
) -> Vec<f32> {
    let n = grid.max(2) as usize;
    let Some(e) = elev else {
        return vec![0.0; n * n];
    };
    let (u0, v0, u1, v1) = if leaf.level >= elev_tile.level {
        tile_sub_uv_in_ancestor(leaf, elev_tile)
    } else {
        (0.0, 0.0, 1.0, 1.0)
    };
    let mut out = Vec::with_capacity(n * n);
    let denom = (n - 1) as f32;
    for row in 0..n {
        let tv = row as f32 / denom;
        let sv = v0 + (v1 - v0) * tv;
        for col in 0..n {
            let tu = col as f32 / denom;
            let su = u0 + (u1 - u0) * tu;
            out.push(e.sample_surface_bilinear(su, sv));
        }
    }
    out
}

pub(super) fn max_abs_elev_delta_m(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .fold(0.0f32, |acc, (&x, &y)| acc.max((x - y).abs()))
}

pub(super) fn blend_elev_grids(prev: &[f32], target: &[f32], grid: u32, alpha: f32) -> TileElevation {
    let n = grid.max(2);
    let t = alpha.clamp(0.0, 1.0);
    let heights_m = prev
        .iter()
        .zip(target.iter())
        .map(|(&p, &q)| p + (q - p) * t)
        .collect();
    TileElevation {
        width: n,
        height: n,
        heights_m,
    }
}

/// Ensures adjacent same-level leaves share identical border elevations when either side is
/// mid-morph so morphing tiles stay 0.0 m watertight with zero edge cracks.
pub(super) fn reconcile_same_level_morph_borders(
    working_elevs: &mut HashMap<TileKey, ResolvedLeafElev>,
    morphing_leaves: &HashSet<TileKey>,
    grid: u32,
) {
    if morphing_leaves.is_empty() {
        return;
    }
    let n = grid.max(2) as usize;
    let mut keys: Vec<TileKey> = morphing_leaves.iter().copied().collect();
    keys.sort_by_key(|k| (k.level, k.y, k.x));

    // Snap each morphing leaf's shared edge against any resident same-level neighbor:
    // - If neighbor is settled (not morphing), adopt neighbor's edge directly.
    // - If neighbor is also morphing, average both sides symmetrically.
    let mut edge_patches: HashMap<TileKey, Vec<f32>> = HashMap::new();
    for &leaf in &keys {
        if leaf.level == 0 {
            continue;
        }
        let Some(cur) = working_elevs.get(&leaf) else {
            continue;
        };
        let mut buf = sample_leaf_elev_grid(leaf, cur.elev_tile, cur.elev.as_deref(), grid);
        let max_axis = leaf.tiles_per_axis();
        let mut modified = false;

        // East neighbor (x + 1): our col n-1 <-> neighbor col 0
        if leaf.x + 1 < max_axis {
            let nb = TileKey::new(leaf.level, leaf.x + 1, leaf.y);
            if let Some(nw) = working_elevs.get(&nb) {
                let nb_buf = sample_leaf_elev_grid(nb, nw.elev_tile, nw.elev.as_deref(), grid);
                let both_morph = morphing_leaves.contains(&nb);
                for r in 0..n {
                    let a = buf[r * n + (n - 1)];
                    let b = nb_buf[r * n];
                    buf[r * n + (n - 1)] = if both_morph { 0.5 * (a + b) } else { b };
                }
                modified = true;
            }
        }
        // West neighbor (x - 1): our col 0 <-> neighbor col n-1
        if leaf.x > 0 {
            let nb = TileKey::new(leaf.level, leaf.x - 1, leaf.y);
            if let Some(nw) = working_elevs.get(&nb) {
                let nb_buf = sample_leaf_elev_grid(nb, nw.elev_tile, nw.elev.as_deref(), grid);
                let both_morph = morphing_leaves.contains(&nb);
                for r in 0..n {
                    let a = buf[r * n];
                    let b = nb_buf[r * n + (n - 1)];
                    buf[r * n] = if both_morph { 0.5 * (a + b) } else { b };
                }
                modified = true;
            }
        }
        // North neighbor (y - 1): our row 0 <-> neighbor row n-1
        if leaf.y > 0 {
            let nb = TileKey::new(leaf.level, leaf.x, leaf.y - 1);
            if let Some(nw) = working_elevs.get(&nb) {
                let nb_buf = sample_leaf_elev_grid(nb, nw.elev_tile, nw.elev.as_deref(), grid);
                let both_morph = morphing_leaves.contains(&nb);
                for c in 0..n {
                    let a = buf[c];
                    let b = nb_buf[(n - 1) * n + c];
                    buf[c] = if both_morph { 0.5 * (a + b) } else { b };
                }
                modified = true;
            }
        }
        // South neighbor (y + 1): our row n-1 <-> neighbor row 0
        if leaf.y + 1 < max_axis {
            let nb = TileKey::new(leaf.level, leaf.x, leaf.y + 1);
            if let Some(nw) = working_elevs.get(&nb) {
                let nb_buf = sample_leaf_elev_grid(nb, nw.elev_tile, nw.elev.as_deref(), grid);
                let both_morph = morphing_leaves.contains(&nb);
                for c in 0..n {
                    let a = buf[(n - 1) * n + c];
                    let b = nb_buf[c];
                    buf[(n - 1) * n + c] = if both_morph { 0.5 * (a + b) } else { b };
                }
                modified = true;
            }
        }

        if modified {
            edge_patches.insert(leaf, buf);
        }
    }

    for (leaf, heights_m) in edge_patches {
        let elev = TileElevation {
            width: grid.max(2),
            height: grid.max(2),
            heights_m,
        };
        let h = hash_elevation_64(Some(&elev));
        if let Some(entry) = working_elevs.get_mut(&leaf) {
            entry.elev_tile = leaf;
            entry.elev = Some(Arc::new(elev));
            entry.elev_hash = h;
        }
    }
}

