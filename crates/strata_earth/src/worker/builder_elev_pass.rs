use crate::geodesy::TileKey;
use crate::tiles::{stitch_elevation_with_neighbors, synthesize_elevation_from_neighbors, TileElevation, TileSource};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;
use super::types::hash_elevation_64;
use super::elevation::{record_frame_elevation, tile_sub_uv_in_ancestor, DEM_MORPH_DURATION, DEM_MORPH_MIN_DELTA_M, DEM_MORPH_QUANT_STEPS, TileElevMorphState, LastResolvedLeafElev, sample_leaf_elev_grid, max_abs_elev_delta_m, blend_elev_grids, reconcile_same_level_morph_borders};
use super::elevation_neighbors::{ResolvedLeafElev, sample_neighbor_edges_for_leaf};
use super::builder::RetainedTerrainBuilder;

impl RetainedTerrainBuilder {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn resolve_quadtree_elevations(
        &mut self,
        leaf_items: &[(TileKey, i32)],
        leaf_flags: &[(bool, bool)],
        grid: u32,
        is_flat_2d: bool,
        source: &mut dyn TileSource,
        frame_elevs: &mut HashMap<TileKey, (u64, Arc<TileElevation>)>,
    ) -> (HashMap<TileKey, ResolvedLeafElev>, bool, bool) {
        // Pass 1: resolve native/child/ancestor elevations for every unique visible leaf.
        let mut working_elevs: HashMap<TileKey, ResolvedLeafElev> =
            HashMap::with_capacity(leaf_items.len());
        let mut any_missing_elev = false;
        let mut any_coarse_elev = false;
        for (&(leaf, _), &(_, leaf_elev_enabled)) in
            leaf_items.iter().zip(leaf_flags.iter())
        {
            if working_elevs.contains_key(&leaf) {
                continue;
            }
            if !leaf_elev_enabled {
                working_elevs.insert(
                    leaf,
                    ResolvedLeafElev {
                        elev_tile: leaf,
                        is_exact: true,
                        is_synthesized: false,
                        elev_err: false,
                        elev: None,
                        elev_hash: 0,
                    },
                );
                continue;
            }
            let elev_lookup = self.resolve_elevation_or_ancestor(leaf, true, source);
            let elev_err = elev_lookup.is_err();
            let (mut elev_opt, mut elev_tile) = elev_lookup.unwrap_or((None, leaf));
            let exact_level = leaf.level.min(15);
            let mut is_exact = elev_opt.is_some() && elev_tile.level >= exact_level;
            let mut is_synthesized = false;

            // Zoom-out fast path: if exact DEM isn't loaded yet but all 4 child DEMs are
            // already cached, downsample them directly instead of dropping to coarse/flat.
            if !is_exact && !is_flat_2d {
                if let Some(down) = Self::downsample_cached_children(leaf, grid, source)
                {
                    elev_opt = Some(down);
                    elev_tile = leaf;
                    is_exact = true;
                    is_synthesized = true;
                }
            }

            let elev_hash = hash_elevation_64(elev_opt.as_ref());
            let elev_arc = if let Some(ref e) = elev_opt {
                if !is_synthesized {
                    record_frame_elevation(
                        &mut self.cached_elev_arcs,
                        frame_elevs,
                        elev_tile,
                        elev_hash,
                        Some(e),
                    );
                    frame_elevs
                        .get(&elev_tile)
                        .map(|(_, arc)| Arc::clone(arc))
                        .or_else(|| Some(Arc::new(e.clone())))
                } else {
                    let arc = Arc::new(e.clone());
                    frame_elevs
                        .entry(leaf)
                        .or_insert_with(|| (elev_hash, Arc::clone(&arc)));
                    Some(arc)
                }
            } else {
                None
            };

            if elev_arc.is_none() {
                any_missing_elev = true;
                self.last_build_debug.missing_elevation_tiles += 1;
            } else if is_exact {
                self.last_build_debug.exact_elevation_tiles += 1;
            } else {
                if elev_tile.level < leaf.level {
                    any_coarse_elev = true;
                }
                self.last_build_debug.fallback_elevation_tiles += 1;
            }

            working_elevs.insert(
                leaf,
                ResolvedLeafElev {
                    elev_tile,
                    is_exact,
                    is_synthesized,
                    elev_err,
                    elev: elev_arc,
                    elev_hash,
                },
            );
        }
        (working_elevs, any_missing_elev, any_coarse_elev)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn fill_missing_and_stitch_elevations(
        &self,
        grid: u32,
        is_flat_2d: bool,
        any_missing_elev: bool,
        any_coarse_elev: bool,
        ground_elev_focus: f64,
        source: &dyn TileSource,
        working_elevs: &mut HashMap<TileKey, ResolvedLeafElev>,
        frame_elevs: &mut HashMap<TileKey, (u64, Arc<TileElevation>)>,
    ) {
        // Pass 2: seamlessly adapt unloaded tiles (and coarse-ancestor edges bordering
        // finer neighbors) to surrounding loaded heightmaps via Coons-patch interpolation,
        // making exposed cliff gaps / undermap holes impossible while DEMs stream in.
        if !is_flat_2d && (any_missing_elev || any_coarse_elev) {
            let src_ro: &dyn TileSource = source;
            let mut peek_cache: HashMap<TileKey, Option<Arc<TileElevation>>> =
                HashMap::new();
            let unique_leaves: Vec<TileKey> = working_elevs.keys().copied().collect();

            // Pass 2A: up to 2 wave passes synthesize completely unloaded tiles from loaded
            // cardinal edges & diagonal corners (wave 1 bridges multi-tile missing clusters).
            if any_missing_elev {
                for wave in 0..2u8 {
                    let allow_synth = wave > 0;
                    let mut updates: Vec<(TileKey, Arc<TileElevation>, u64)> =
                        Vec::new();
                    for &leaf in &unique_leaves {
                        if leaf.level == 0 {
                            continue;
                        }
                        let needs_synth = working_elevs
                            .get(&leaf)
                            .is_some_and(|w| !w.is_exact && w.elev.is_none());
                        if !needs_synth {
                            continue;
                        }
                        let edges = sample_neighbor_edges_for_leaf(
                            leaf,
                            grid,
                            0,
                            allow_synth,
                            true,
                            None,
                            &working_elevs,
                            &mut peek_cache,
                            &self.cached_elev_arcs,
                            src_ro,
                        );
                        if let Some(synth) =
                            synthesize_elevation_from_neighbors(grid, &edges)
                        {
                            let h = hash_elevation_64(Some(&synth));
                            updates.push((leaf, Arc::new(synth), h));
                        }
                    }
                    if updates.is_empty() {
                        break;
                    }
                    for (leaf, arc, h) in updates {
                        frame_elevs
                            .entry(leaf)
                            .or_insert_with(|| (h, Arc::clone(&arc)));
                        if let Some(entry) = working_elevs.get_mut(&leaf) {
                            entry.elev_tile = leaf;
                            entry.is_synthesized = true;
                            entry.elev = Some(arc);
                            entry.elev_hash = h;
                        }
                    }
                }

                // Pass 2C safety net: if an isolated tile still has zero touching neighbors
                // while other tiles in the same frame have elevation loaded (or focus ground
                // height is known), lift it smoothly to the regional mean instead of 0.0 m.
                let still_missing: Vec<TileKey> = unique_leaves
                    .iter()
                    .copied()
                    .filter(|k| {
                        working_elevs
                            .get(k)
                            .is_some_and(|w| !w.is_exact && w.elev.is_none())
                    })
                    .collect();
                if !still_missing.is_empty() {
                    let mut sum_m = 0.0f64;
                    let mut cnt = 0u64;
                    for entry in working_elevs.values() {
                        if let Some(ref e) = entry.elev {
                            let avg = e.average_elevation_m();
                            if avg.is_finite() {
                                sum_m += avg;
                                cnt += 1;
                            }
                        }
                    }
                    let fallback_h = if cnt > 0 {
                        Some((sum_m / cnt as f64) as f32)
                    } else if ground_elev_focus.is_finite()
                        && ground_elev_focus.abs() > 1.0
                    {
                        Some(ground_elev_focus as f32)
                    } else {
                        None
                    };
                    if let Some(fh) = fallback_h {
                        let flat_elev = TileElevation {
                            width: 2,
                            height: 2,
                            heights_m: vec![fh; 4],
                        };
                        let h = hash_elevation_64(Some(&flat_elev));
                        let arc = Arc::new(flat_elev);
                        for leaf in still_missing {
                            frame_elevs
                                .entry(leaf)
                                .or_insert_with(|| (h, Arc::clone(&arc)));
                            if let Some(entry) = working_elevs.get_mut(&leaf) {
                                entry.elev_tile = leaf;
                                entry.is_synthesized = true;
                                entry.elev = Some(Arc::clone(&arc));
                                entry.elev_hash = h;
                            }
                        }
                    }
                }
            }

            // Pass 2B: stitch coarse-ancestor tiles along any edge shared with a strictly
            // finer loaded neighbor so LOD/download borders stay 0.0 m watertight while
            // keeping 100% of the ancestor's interior terrain relief.
            if any_coarse_elev {
                let mut stitched_updates: Vec<(TileKey, Arc<TileElevation>, u64)> =
                    Vec::new();
                for &leaf in &unique_leaves {
                    if leaf.level == 0 {
                        continue;
                    }
                    let Some(entry) = working_elevs.get(&leaf) else {
                        continue;
                    };
                    if entry.is_exact || entry.elev_tile.level >= leaf.level {
                        continue;
                    }
                    let Some(ref base_arc) = entry.elev else {
                        continue;
                    };
                    let uv_rect = tile_sub_uv_in_ancestor(leaf, entry.elev_tile);
                    let min_finer = entry.elev_tile.level.saturating_add(1);
                    let edges = sample_neighbor_edges_for_leaf(
                        leaf,
                        grid,
                        min_finer,
                        false,
                        false,
                        Some((base_arc.as_ref(), uv_rect)),
                        &working_elevs,
                        &mut peek_cache,
                        &self.cached_elev_arcs,
                        src_ro,
                    );
                    if edges.has_any_edge() {
                        let stitched = stitch_elevation_with_neighbors(
                            base_arc.as_ref(),
                            uv_rect,
                            grid,
                            &edges,
                        );
                        let h = hash_elevation_64(Some(&stitched));
                        stitched_updates.push((leaf, Arc::new(stitched), h));
                    }
                }
                for (leaf, arc, h) in stitched_updates {
                    frame_elevs.insert(leaf, (h, Arc::clone(&arc)));
                    if let Some(entry) = working_elevs.get_mut(&leaf) {
                        entry.elev_tile = leaf;
                        entry.is_synthesized = true;
                        entry.elev = Some(arc);
                        entry.elev_hash = h;
                    }
                }
            }
        }
    }

    pub(super) fn apply_dem_morph_pass(
        &mut self,
        grid: u32,
        is_flat_2d: bool,
        elevation_enabled: bool,
        working_elevs: &mut HashMap<TileKey, ResolvedLeafElev>,
        frame_elevs: &mut HashMap<TileKey, (u64, Arc<TileElevation>)>,
    ) {
        // Pass 2D: dynamic smooth 250 ms ease-out DEM morph-in whenever a visible tile
        // upgrades from flat/synthesized/coarse elevation to a newly arrived finer DEM.
        if !is_flat_2d && elevation_enabled {
            let now = Instant::now();
            let mut visible_set: HashSet<TileKey> =
                HashSet::with_capacity(working_elevs.len());
            let mut morphing_leaves: HashSet<TileKey> = HashSet::new();
            let unique_leaves: Vec<TileKey> = working_elevs.keys().copied().collect();

            for leaf in unique_leaves {
                visible_set.insert(leaf);
                let Some(entry) = working_elevs.get(&leaf).cloned() else {
                    continue;
                };
                let cur_grid = grid.max(2);

                // Trigger or retarget a smooth morph if this leaf was previously drawn
                // with coarser / missing / synthesized elevation and just upgraded.
                if let Some(prev) = self.last_leaf_elevs.get(&leaf) {
                    let upgraded = entry.elev_hash != prev.elev_hash
                        && ((prev.elev_hash == 0 && entry.elev_hash != 0)
                            || (prev.is_synthesized && !entry.is_synthesized)
                            || (!prev.is_exact && entry.is_exact)
                            || (entry.elev_tile.level > prev.elev_tile.level));
                    if upgraded {
                        let already_targeting =
                            self.tile_elev_morph.get(&leaf).is_some_and(|m| {
                                m.target_hash == entry.elev_hash && m.grid == cur_grid
                            });
                        if !already_targeting {
                            // If another morph was mid-flight, start from its current
                            // interpolated heights so stacked upgrades never pop.
                            let prev_grid = if let Some(active) =
                                self.tile_elev_morph.get(&leaf)
                            {
                                if active.grid == cur_grid {
                                    let raw_t = (now
                                        .saturating_duration_since(active.started_at)
                                        .as_secs_f32()
                                        / DEM_MORPH_DURATION.as_secs_f32())
                                    .clamp(0.0, 1.0);
                                    let ease = 1.0 - (1.0 - raw_t).powi(3);
                                    active
                                        .prev_grid
                                        .iter()
                                        .zip(active.target_grid.iter())
                                        .map(|(&p, &q)| p + (q - p) * ease)
                                        .collect()
                                } else {
                                    sample_leaf_elev_grid(
                                        leaf,
                                        prev.elev_tile,
                                        prev.elev.as_deref(),
                                        cur_grid,
                                    )
                                }
                            } else {
                                sample_leaf_elev_grid(
                                    leaf,
                                    prev.elev_tile,
                                    prev.elev.as_deref(),
                                    cur_grid,
                                )
                            };
                            let target_grid = sample_leaf_elev_grid(
                                leaf,
                                entry.elev_tile,
                                entry.elev.as_deref(),
                                cur_grid,
                            );
                            if max_abs_elev_delta_m(&prev_grid, &target_grid)
                                > DEM_MORPH_MIN_DELTA_M
                            {
                                self.tile_elev_morph.insert(
                                    leaf,
                                    TileElevMorphState {
                                        prev_grid,
                                        target_grid,
                                        grid: cur_grid,
                                        target_hash: entry.elev_hash,
                                        started_at: now,
                                    },
                                );
                            } else {
                                self.tile_elev_morph.remove(&leaf);
                            }
                        }
                    }
                }

                // Evaluate active morph if present.
                let mut finished = false;
                if let Some(morph_state) = self.tile_elev_morph.get(&leaf) {
                    if morph_state.target_hash != entry.elev_hash
                        || morph_state.grid != cur_grid
                    {
                        finished = true;
                    } else {
                        let raw_t = (now
                            .saturating_duration_since(morph_state.started_at)
                            .as_secs_f32()
                            / DEM_MORPH_DURATION.as_secs_f32())
                        .clamp(0.0, 1.0);
                        if raw_t >= 1.0 {
                            finished = true;
                        } else {
                            let ease = 1.0 - (1.0 - raw_t).powi(3);
                            let q_alpha = (ease * DEM_MORPH_QUANT_STEPS).round()
                                / DEM_MORPH_QUANT_STEPS;
                            let blended = blend_elev_grids(
                                &morph_state.prev_grid,
                                &morph_state.target_grid,
                                cur_grid,
                                q_alpha,
                            );
                            let h = hash_elevation_64(Some(&blended));
                            let arc = Arc::new(blended);
                            frame_elevs.insert(leaf, (h, Arc::clone(&arc)));
                            if let Some(w) = working_elevs.get_mut(&leaf) {
                                w.elev_tile = leaf;
                                w.elev = Some(arc);
                                w.elev_hash = h;
                            }
                            morphing_leaves.insert(leaf);
                        }
                    }
                }
                if finished {
                    self.tile_elev_morph.remove(&leaf);
                }
                if !morphing_leaves.contains(&leaf) {
                    self.last_leaf_elevs.insert(
                        leaf,
                        LastResolvedLeafElev {
                            elev_tile: entry.elev_tile,
                            elev_hash: entry.elev_hash,
                            elev: entry.elev,
                            is_exact: entry.is_exact,
                            is_synthesized: entry.is_synthesized,
                            last_used_frame: self.frame_counter,
                        },
                    );
                }
            }

            // Keep morphing tiles watertight along shared borders.
            if !morphing_leaves.is_empty() {
                reconcile_same_level_morph_borders(
                    working_elevs,
                    &morphing_leaves,
                    grid.max(2),
                );
                for &leaf in &morphing_leaves {
                    if let Some(w) = working_elevs.get(&leaf) {
                        if let Some(ref arc) = w.elev {
                            frame_elevs.insert(leaf, (w.elev_hash, Arc::clone(arc)));
                        }
                    }
                }
            }

            // Prune off-screen morph states and bound history map size.
            self.tile_elev_morph.retain(|k, _| visible_set.contains(k));
            if self.last_leaf_elevs.len() > 512 {
                let cutoff = self.frame_counter.saturating_sub(120);
                self.last_leaf_elevs.retain(|k, v| {
                    visible_set.contains(k) || v.last_used_frame >= cutoff
                });
            }
        } else {
            self.tile_elev_morph.clear();
            if !elevation_enabled {
                self.last_leaf_elevs.clear();
            }
        }
    }
}
