use crate::geodesy::TileKey;
use crate::tiles::{NeighborElevationEdges, TileElevation, TileSource};
use std::collections::HashMap;
use std::sync::Arc;
use super::elevation::tile_sub_uv_in_ancestor;

#[derive(Clone)]
pub(super) struct ResolvedLeafElev {
    pub(super) elev_tile: TileKey,
    pub(super) is_exact: bool,
    pub(super) is_synthesized: bool,
    pub(super) elev_err: bool,
    pub(super) elev: Option<Arc<TileElevation>>,
    pub(super) elev_hash: u64,
}

fn fill_partial_edge_samples(
    samples: &[Option<f32>],
    fallback: Option<&[f32]>,
) -> Option<Vec<f32>> {
    let n = samples.len();
    if n < 2 {
        return None;
    }
    let any_present = samples.iter().any(|s| s.is_some());
    if !any_present {
        return None;
    }
    if let Some(fb) = fallback {
        if fb.len() == n {
            return Some(
                samples
                    .iter()
                    .enumerate()
                    .map(|(i, s)| s.unwrap_or(fb[i]))
                    .collect(),
            );
        }
    }
    // Linearly bridge any missing sub-segments along a partially loaded neighbor edge.
    let mut out = vec![0.0f32; n];
    let mut first_valid: Option<usize> = None;
    for (i, s) in samples.iter().enumerate() {
        if let Some(v) = *s {
            out[i] = v;
            if first_valid.is_none() {
                first_valid = Some(i);
            }
        }
    }
    let first = first_valid?;
    for i in 0..first {
        out[i] = out[first];
    }
    let mut prev = first;
    for i in (first + 1)..n {
        if samples[i].is_some() {
            let span = (i - prev) as f32;
            if i > prev + 1 {
                let a = out[prev];
                let b = out[i];
                for j in (prev + 1)..i {
                    let t = (j - prev) as f32 / span;
                    out[j] = a + (b - a) * t;
                }
            }
            prev = i;
        }
    }
    for i in (prev + 1)..n {
        out[i] = out[prev];
    }
    Some(out)
}

#[allow(clippy::too_many_arguments)]
fn peek_source_or_cached_elev<'a>(
    key: TileKey,
    peek_cache: &'a mut HashMap<TileKey, Option<Arc<TileElevation>>>,
    cached_arcs: &HashMap<TileKey, (u64, Arc<TileElevation>)>,
    source: &dyn TileSource,
) -> Option<Arc<TileElevation>> {
    if let Some(entry) = peek_cache.get(&key) {
        return entry.clone();
    }
    let found = source
        .peek_cached_elevation(key)
        .map(Arc::new)
        .or_else(|| cached_arcs.get(&key).map(|(_, a)| Arc::clone(a)));
    peek_cache.insert(key, found.clone());
    found
}

#[allow(clippy::too_many_arguments)]
fn sample_child_hierarchy_uv(
    parent: TileKey,
    u: f32,
    v: f32,
    depth: u8,
    min_level: u8,
    allow_synthesized: bool,
    working: &HashMap<TileKey, ResolvedLeafElev>,
    peek_cache: &mut HashMap<TileKey, Option<Arc<TileElevation>>>,
    cached_arcs: &HashMap<TileKey, (u64, Arc<TileElevation>)>,
    source: &dyn TileSource,
) -> Option<f32> {
    let qx0: u8 = if u >= 0.5 { 1 } else { 0 };
    let qy0: u8 = if v >= 0.5 { 1 } else { 0 };
    let mut candidates = [(qx0, qy0); 4];
    let mut count = 1usize;
    let on_x_mid = (u - 0.5).abs() < 1e-4;
    let on_y_mid = (v - 0.5).abs() < 1e-4;
    if on_x_mid {
        candidates[count] = (1 - qx0, qy0);
        count += 1;
    }
    if on_y_mid {
        candidates[count] = (qx0, 1 - qy0);
        count += 1;
    }
    if on_x_mid && on_y_mid {
        candidates[count] = (1 - qx0, 1 - qy0);
        count += 1;
    }
    for &(qx, qy) in &candidates[..count] {
        let Some(child) = parent.child((qy << 1) | qx) else {
            continue;
        };
        let cu = (u * 2.0 - qx as f32).clamp(0.0, 1.0);
        let cv = (v * 2.0 - qy as f32).clamp(0.0, 1.0);
        if child.level >= min_level {
            if let Some(w) = working.get(&child) {
                if w.elev_tile == child && (allow_synthesized || !w.is_synthesized) {
                    if let Some(ref e) = w.elev {
                        return Some(e.sample_surface_bilinear(cu, cv));
                    }
                }
            }
            if let Some(e) = peek_source_or_cached_elev(child, peek_cache, cached_arcs, source) {
                return Some(e.sample_surface_bilinear(cu, cv));
            }
        }
        if depth > 0 {
            if let Some(h) = sample_child_hierarchy_uv(
                child,
                cu,
                cv,
                depth - 1,
                min_level,
                allow_synthesized,
                working,
                peek_cache,
                cached_arcs,
                source,
            ) {
                return Some(h);
            }
        }
    }
    None
}

/// Samples elevation for neighbor tile `nk` at normalized tile UV `(u, v)` from same-level,
/// finer subdivided child (`z+1..z+2`), or coarser ancestor (`>= min_level`) elevation data.
#[allow(clippy::too_many_arguments)]
fn sample_tile_uv_from_hierarchy(
    nk: TileKey,
    u: f32,
    v: f32,
    min_level: u8,
    allow_synthesized: bool,
    working: &HashMap<TileKey, ResolvedLeafElev>,
    peek_cache: &mut HashMap<TileKey, Option<Arc<TileElevation>>>,
    cached_arcs: &HashMap<TileKey, (u64, Arc<TileElevation>)>,
    source: &dyn TileSource,
) -> Option<f32> {
    // 1. Same-level tile (exact or working frame tile).
    if nk.level >= min_level {
        if let Some(w) = working.get(&nk) {
            if w.elev_tile.level >= min_level && (allow_synthesized || !w.is_synthesized) {
                if let Some(ref e) = w.elev {
                    if w.elev_tile == nk {
                        return Some(e.sample_surface_bilinear(u, v));
                    }
                    let (u0, v0, u1, v1) = tile_sub_uv_in_ancestor(nk, w.elev_tile);
                    return Some(e.sample_surface_bilinear(u0 + (u1 - u0) * u, v0 + (v1 - v0) * v));
                }
            }
        }
        if let Some(e) = peek_source_or_cached_elev(nk, peek_cache, cached_arcs, source) {
            return Some(e.sample_surface_bilinear(u, v));
        }
    }

    // 2. Finer subdivided children (`z+1`, `z+2`) when adjacent LOD is deeper than `leaf`.
    if nk.level < 15 {
        if let Some(h) = sample_child_hierarchy_uv(
            nk,
            u,
            v,
            1,
            min_level,
            allow_synthesized,
            working,
            peek_cache,
            cached_arcs,
            source,
        ) {
            return Some(h);
        }
    }

    // 3. Coarser ancestors (`z-1` down to `min_level`) when adjacent LOD is shallower.
    let mut anc = nk.parent();
    while let Some(a) = anc {
        if a.level < min_level {
            break;
        }
        if let Some(w) = working.get(&a) {
            if w.elev_tile == a && (allow_synthesized || !w.is_synthesized) {
                if let Some(ref e) = w.elev {
                    let (u0, v0, u1, v1) = tile_sub_uv_in_ancestor(nk, a);
                    return Some(e.sample_surface_bilinear(u0 + (u1 - u0) * u, v0 + (v1 - v0) * v));
                }
            }
        }
        if let Some(e) = peek_source_or_cached_elev(a, peek_cache, cached_arcs, source) {
            let (u0, v0, u1, v1) = tile_sub_uv_in_ancestor(nk, a);
            return Some(e.sample_surface_bilinear(u0 + (u1 - u0) * u, v0 + (v1 - v0) * v));
        }
        anc = a.parent();
    }

    None
}

#[allow(clippy::too_many_arguments)]
pub(super) fn sample_neighbor_edges_for_leaf(
    leaf: TileKey,
    res: u32,
    min_level: u8,
    allow_synthesized: bool,
    include_diagonals: bool,
    base_for_partial: Option<(&TileElevation, (f32, f32, f32, f32))>,
    working: &HashMap<TileKey, ResolvedLeafElev>,
    peek_cache: &mut HashMap<TileKey, Option<Arc<TileElevation>>>,
    cached_arcs: &HashMap<TileKey, (u64, Arc<TileElevation>)>,
    source: &dyn TileSource,
) -> NeighborElevationEdges {
    if leaf.level == 0 {
        return NeighborElevationEdges::default();
    }
    let n = res.clamp(2, 65) as usize;
    let denom = (n - 1) as f32;
    let per_axis = leaf.tiles_per_axis();
    let x_w = if leaf.x == 0 {
        per_axis - 1
    } else {
        leaf.x - 1
    };
    let x_e = if leaf.x + 1 >= per_axis {
        0
    } else {
        leaf.x + 1
    };
    let y_n = leaf.y.checked_sub(1);
    let y_s = if leaf.y + 1 < per_axis {
        Some(leaf.y + 1)
    } else {
        None
    };

    let sample_base_edge = |fixed_u: Option<f32>, fixed_v: Option<f32>| -> Option<Vec<f32>> {
        let (base, (u0, v0, u1, v1)) = base_for_partial?;
        Some(
            (0..n)
                .map(|i| {
                    let t = i as f32 / denom;
                    let u = fixed_u.unwrap_or(t);
                    let v = fixed_v.unwrap_or(t);
                    base.sample_surface_bilinear(u0 + (u1 - u0) * u, v0 + (v1 - v0) * v)
                })
                .collect(),
        )
    };

    let mut edges = NeighborElevationEdges::default();

    // West edge: target (u=0, v=0..1) meets West neighbor (u=1, v=0..1).
    let wk = TileKey::new(leaf.level, x_w, leaf.y);
    let w_raw: Vec<Option<f32>> = (0..n)
        .map(|i| {
            sample_tile_uv_from_hierarchy(
                wk,
                1.0,
                i as f32 / denom,
                min_level,
                allow_synthesized,
                working,
                peek_cache,
                cached_arcs,
                source,
            )
        })
        .collect();
    let w_fb = sample_base_edge(Some(0.0), None);
    edges.west = fill_partial_edge_samples(&w_raw, w_fb.as_deref());

    // East edge: target (u=1, v=0..1) meets East neighbor (u=0, v=0..1).
    let ek = TileKey::new(leaf.level, x_e, leaf.y);
    let e_raw: Vec<Option<f32>> = (0..n)
        .map(|i| {
            sample_tile_uv_from_hierarchy(
                ek,
                0.0,
                i as f32 / denom,
                min_level,
                allow_synthesized,
                working,
                peek_cache,
                cached_arcs,
                source,
            )
        })
        .collect();
    let e_fb = sample_base_edge(Some(1.0), None);
    edges.east = fill_partial_edge_samples(&e_raw, e_fb.as_deref());

    // North edge: target (u=0..1, v=0) meets North neighbor (u=0..1, v=1).
    if let Some(yn) = y_n {
        let nk = TileKey::new(leaf.level, leaf.x, yn);
        let n_raw: Vec<Option<f32>> = (0..n)
            .map(|i| {
                sample_tile_uv_from_hierarchy(
                    nk,
                    i as f32 / denom,
                    1.0,
                    min_level,
                    allow_synthesized,
                    working,
                    peek_cache,
                    cached_arcs,
                    source,
                )
            })
            .collect();
        let n_fb = sample_base_edge(None, Some(0.0));
        edges.north = fill_partial_edge_samples(&n_raw, n_fb.as_deref());
    }

    // South edge: target (u=0..1, v=1) meets South neighbor (u=0..1, v=0).
    if let Some(ys) = y_s {
        let sk = TileKey::new(leaf.level, leaf.x, ys);
        let s_raw: Vec<Option<f32>> = (0..n)
            .map(|i| {
                sample_tile_uv_from_hierarchy(
                    sk,
                    i as f32 / denom,
                    0.0,
                    min_level,
                    allow_synthesized,
                    working,
                    peek_cache,
                    cached_arcs,
                    source,
                )
            })
            .collect();
        let s_fb = sample_base_edge(None, Some(1.0));
        edges.south = fill_partial_edge_samples(&s_raw, s_fb.as_deref());
    }

    if include_diagonals {
        if edges.west.is_none() && edges.north.is_none() {
            if let Some(yn) = y_n {
                edges.nw = sample_tile_uv_from_hierarchy(
                    TileKey::new(leaf.level, x_w, yn),
                    1.0,
                    1.0,
                    min_level,
                    allow_synthesized,
                    working,
                    peek_cache,
                    cached_arcs,
                    source,
                );
            }
        }
        if edges.east.is_none() && edges.north.is_none() {
            if let Some(yn) = y_n {
                edges.ne = sample_tile_uv_from_hierarchy(
                    TileKey::new(leaf.level, x_e, yn),
                    0.0,
                    1.0,
                    min_level,
                    allow_synthesized,
                    working,
                    peek_cache,
                    cached_arcs,
                    source,
                );
            }
        }
        if edges.west.is_none() && edges.south.is_none() {
            if let Some(ys) = y_s {
                edges.sw = sample_tile_uv_from_hierarchy(
                    TileKey::new(leaf.level, x_w, ys),
                    1.0,
                    0.0,
                    min_level,
                    allow_synthesized,
                    working,
                    peek_cache,
                    cached_arcs,
                    source,
                );
            }
        }
        if edges.east.is_none() && edges.south.is_none() {
            if let Some(ys) = y_s {
                edges.se = sample_tile_uv_from_hierarchy(
                    TileKey::new(leaf.level, x_e, ys),
                    0.0,
                    0.0,
                    min_level,
                    allow_synthesized,
                    working,
                    peek_cache,
                    cached_arcs,
                    source,
                );
            }
        }
    }

    edges
}

