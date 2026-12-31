use crate::geodesy::{build_tile_local_rtc_mesh_morphed, PatchBounds, SurfaceMorphParams, TileKey};
use crate::scene::{compute_adaptive_skirt_depth, EarthInput};
use crate::tiles::TileElevation;
use std::collections::HashMap;
use std::sync::Arc;
use strata_render::camera64::DVec3;
use strata_render::scene3d::{RetainedDynamicMesh, RetainedTileMesh, TileKeyId};
use super::types::{elevation_range, RetainedBuildStats, CachedMeshEntry};
use super::elevation::GroundElevSnapshot;
use super::builder::RetainedTerrainBuilder;

impl RetainedTerrainBuilder {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn ensure_tile_mesh(
        &mut self,
        tile: TileKey,
        key_id: TileKeyId,
        bounds: PatchBounds,
        grid: u32,
        with_skirts: bool,
        elev: Option<&TileElevation>,
        elev_tile: TileKey,
        elev_hash: u64,
        morph: SurfaceMorphParams,
        morph_sig: u64,
        stats: &mut RetainedBuildStats,
    ) -> Arc<RetainedTileMesh> {
        let frame_now = self.frame_counter;
        if let Some(cached) = self.meshes.get_mut(&(key_id, grid, with_skirts)) {
            if cached.elev_tile == elev_tile
                && cached.elev_hash == elev_hash
                && cached.morph_sig == morph_sig
            {
                cached.last_used_frame = frame_now;
                stats.mesh_cache_hits += 1;
                return Arc::clone(&cached.mesh);
            }
        }
        stats.mesh_cache_misses += 1;
        let rev = self.next_revision;
        self.next_revision += 1;
        let min_skirt = if morph.flat_blend > 0.05 {
            600.0
        } else if elev.is_some() {
            350.0
        } else {
            0.0
        };
        let skirt_depth =
            compute_adaptive_skirt_depth(bounds, elevation_range(elev)).max(min_skirt);
        let mut built = build_tile_local_rtc_mesh_morphed(
            tile,
            bounds,
            grid,
            elev,
            elev_tile,
            with_skirts,
            skirt_depth,
            rev,
            key_id.face,
            morph,
        );
        built.key = key_id;
        let arc = Arc::new(built);
        self.meshes.insert(
            (key_id, grid, with_skirts),
            CachedMeshEntry {
                elev_tile,
                elev_hash,
                morph_sig,
                last_used_frame: frame_now,
                mesh: Arc::clone(&arc),
            },
        );
        arc
    }
}

pub(super) fn ancestor_uv_point(descendant: TileKey, ancestor: TileKey, u: f32, v: f32) -> (f32, f32) {
    if descendant.level <= ancestor.level {
        return (u, v);
    }
    let dl = descendant.level - ancestor.level;
    let scale = (1u32 << dl.min(20)) as f32;
    let dx = (descendant.x - (ancestor.x << dl)) as f32;
    let dy = (descendant.y - (ancestor.y << dl)) as f32;
    ((dx + u) / scale, (dy + v) / scale)
}

pub(super) fn has_resident_ancestor(
    meshes: &HashMap<(TileKeyId, u32, bool), CachedMeshEntry>,
    leaf: TileKey,
    grid: u32,
    skirts: bool,
    morph_sig: u64,
) -> bool {
    let mut cur = leaf.parent();
    while let Some(anc) = cur {
        if meshes
            .get(&(TileKeyId::quadtree(anc.level, anc.x, anc.y), grid, skirts))
            .is_some_and(|e| e.morph_sig == morph_sig)
        {
            return true;
        }
        cur = anc.parent();
    }
    false
}

pub(super) fn find_resident_ancestor(
    meshes: &HashMap<(TileKeyId, u32, bool), CachedMeshEntry>,
    leaf: TileKey,
    grid: u32,
    skirts: bool,
    morph_sig: u64,
) -> Option<(TileKey, Arc<RetainedTileMesh>)> {
    let mut cur = leaf.parent();
    while let Some(anc) = cur {
        if let Some(entry) =
            meshes.get(&(TileKeyId::quadtree(anc.level, anc.x, anc.y), grid, skirts))
        {
            if entry.morph_sig == morph_sig {
                return Some((anc, Arc::clone(&entry.mesh)));
            }
        }
        cur = anc.parent();
    }
    None
}

fn push_dyn_quad(
    verts: &mut Vec<strata_render::scene3d::RteTileVertex>,
    inds: &mut Vec<u32>,
    a: DVec3,
    b: DVec3,
    c: DVec3,
    d: DVec3,
    normal: DVec3,
) {
    let base = verts.len() as u32;
    let n = [normal.x as f32, normal.y as f32, normal.z as f32];
    verts.push(strata_render::scene3d::RteTileVertex::new(
        [a.x as f32, a.y as f32, a.z as f32],
        n,
        [0.0, 0.0],
    ));
    verts.push(strata_render::scene3d::RteTileVertex::new(
        [b.x as f32, b.y as f32, b.z as f32],
        n,
        [1.0, 0.0],
    ));
    verts.push(strata_render::scene3d::RteTileVertex::new(
        [c.x as f32, c.y as f32, c.z as f32],
        n,
        [1.0, 1.0],
    ));
    verts.push(strata_render::scene3d::RteTileVertex::new(
        [d.x as f32, d.y as f32, d.z as f32],
        n,
        [0.0, 1.0],
    ));
    inds.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_buildings_dynamic_mesh(
    id: u64,
    revision: u64,
    input: &EarthInput,
    morph: SurfaceMorphParams,
    emitted_meta: &[(TileKey, TileKeyId, PatchBounds, bool, bool)],
    ground_snap: &GroundElevSnapshot,
    source: &mut dyn crate::scene::BuildingSource,
) -> Option<RetainedDynamicMesh> {
    let (anchor_dvec, _) = crate::project_morphed_point_and_frame(
        input.camera.focus.lat_deg,
        input.camera.focus.lon_deg,
        0.0,
        morph,
    );
    let mut verts = Vec::new();
    let mut inds = Vec::new();
    let mut total_buildings = 0usize;
    'tiles: for &(tile, _, bounds, _, _) in emitted_meta {
        for fp in source.buildings(tile, bounds) {
            if total_buildings >= 4096 {
                break 'tiles;
            }
            total_buildings += 1;
            let ground_m = if input.elevation_enabled {
                ground_snap.sample_elevation_m(fp.lat, fp.lon)
            } else {
                0.0
            };
            let (base_pos, frame) =
                crate::project_morphed_point_and_frame(fp.lat, fp.lon, ground_m, morph);
            let (east, north, up) = (frame.east, frame.north, frame.up);
            let rel = base_pos.sub(anchor_dvec);
            let he = east.scale((fp.size_m.0 as f64).max(1.0) * 0.5);
            let hn = north.scale((fp.size_m.1 as f64).max(1.0) * 0.5);
            let h_vec = up.scale((fp.height_m as f64).max(1.0));
            let b00 = rel.sub(he).sub(hn);
            let b10 = rel.add(he).sub(hn);
            let b11 = rel.add(he).add(hn);
            let b01 = rel.sub(he).add(hn);
            let t00 = b00.add(h_vec);
            let t10 = b10.add(h_vec);
            let t11 = b11.add(h_vec);
            let t01 = b01.add(h_vec);
            push_dyn_quad(&mut verts, &mut inds, t00, t10, t11, t01, up);
            push_dyn_quad(&mut verts, &mut inds, b00, b10, t10, t00, north.scale(-1.0));
            push_dyn_quad(&mut verts, &mut inds, b10, b11, t11, t10, east);
            push_dyn_quad(&mut verts, &mut inds, b11, b01, t01, t11, north);
            push_dyn_quad(&mut verts, &mut inds, b01, b00, t00, t01, east.scale(-1.0));
        }
    }
    if verts.is_empty() {
        return None;
    }
    Some(RetainedDynamicMesh {
        id,
        revision,
        anchor_ecef: [anchor_dvec.x, anchor_dvec.y, anchor_dvec.z],
        vertices: Arc::new(verts),
        indices: Arc::new(inds),
        color: [0.82, 0.85, 0.90, 0.96],
        unlit: false,
    })
}

pub(super) fn build_graticule_dynamic_mesh(
    id: u64,
    revision: u64,
    input: &EarthInput,
    morph: SurfaceMorphParams,
    eye_dvec: DVec3,
) -> Option<RetainedDynamicMesh> {
    let step_deg = input.graticule_step_deg;
    if !(step_deg > 0.0 && step_deg <= 90.0) {
        return None;
    }
    if morph.flat_blend >= 0.85 && morph.map_2d_morph < 0.5 {
        return None;
    }
    let (anchor_dvec, _) = crate::project_morphed_point_and_frame(
        input.camera.focus.lat_deg,
        input.camera.focus.lon_deg,
        0.0,
        morph,
    );
    let cam_dist = input.camera.eye_distance_m().max(200.0);
    let ribbon_half = (cam_dist * 0.0012).clamp(1.5, 18_000.0);
    let alt_lift = (cam_dist * 0.0005).clamp(2.0, 2_500.0);
    let cull_back = morph.flat_blend < 0.85;

    let mut verts = Vec::new();
    let mut inds = Vec::new();
    let mut emit_strip = |samples: &[(f64, f64)]| {
        let mut prev: Option<(DVec3, DVec3)> = None;
        for &(lat, lon) in samples {
            let (p_world, frame) =
                crate::project_morphed_point_and_frame(lat, lon, alt_lift, morph);
            let up = frame.up;
            if cull_back {
                let to_eye = eye_dvec.sub(p_world);
                if up.dot(to_eye) <= 0.0 {
                    prev = None;
                    continue;
                }
            }
            if let Some((p0, up0)) = prev {
                let seg = p_world.sub(p0);
                let seg_len = seg.length();
                if seg_len > 1.0 && seg_len < 3_500_000.0 {
                    let dir = seg.scale(1.0 / seg_len);
                    let side_raw = dir.cross(up0);
                    let side_len = side_raw.length();
                    if side_len > 1e-6 {
                        let side = side_raw.scale(ribbon_half / side_len);
                        let r0 = p0.sub(anchor_dvec);
                        let r1 = p_world.sub(anchor_dvec);
                        push_dyn_quad(
                            &mut verts,
                            &mut inds,
                            r0.sub(side),
                            r0.add(side),
                            r1.add(side),
                            r1.sub(side),
                            up,
                        );
                    }
                }
            }
            prev = Some((p_world, up));
        }
    };

    const MERIDIAN_SAMPLES: usize = 72;
    const PARALLEL_SAMPLES: usize = 96;
    let mut buf = Vec::with_capacity(PARALLEL_SAMPLES + 1);
    let mut emit_meridian = |lon: f64| {
        buf.clear();
        for i in 0..=MERIDIAN_SAMPLES {
            let t = i as f64 / MERIDIAN_SAMPLES as f64;
            let lat = -85.0 + t * 170.0;
            buf.push((lat, lon));
        }
        emit_strip(&buf);
    };
    emit_meridian(0.0);
    emit_meridian(180.0);
    let mut lon = step_deg;
    while lon < 180.0 - 1e-6 {
        emit_meridian(lon);
        emit_meridian(-lon);
        lon += step_deg;
    }

    let mut emit_parallel = |lat: f64| {
        buf.clear();
        for i in 0..=PARALLEL_SAMPLES {
            let t = i as f64 / PARALLEL_SAMPLES as f64;
            let lon = -180.0 + t * 360.0;
            buf.push((lat, lon));
        }
        emit_strip(&buf);
    };
    emit_parallel(0.0);
    let mut lat = step_deg;
    while lat < 90.0 {
        emit_parallel(lat);
        emit_parallel(-lat);
        lat += step_deg;
    }

    if verts.is_empty() {
        return None;
    }
    Some(RetainedDynamicMesh {
        id,
        revision,
        anchor_ecef: [anchor_dvec.x, anchor_dvec.y, anchor_dvec.z],
        vertices: Arc::new(verts),
        indices: Arc::new(inds),
        color: [0.58, 0.64, 0.72, 0.35],
        unlit: true,
    })
}
