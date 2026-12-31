use std::sync::Arc;
use std::time::Instant;

use strata_render::scene3d::RetainedTileTexture;

use crate::geodesy::{geodetic_to_ecef, wgs84, wrap_longitude, Geodetic, TileProjection};
use crate::plugins::IndexedTileImagery;
use crate::scene::{EarthInput, EarthLowLevelState};
use crate::surface_field::{compute_surface_edt, SurfaceDistanceField, SurfaceEdtOutput};
use crate::worker::{tile_grid_x, tile_grid_y, GroundElevSnapshot};

use super::classify::{
    classify_non_land_water_filtered, encode_edt_to_rgba8, sdf_imagery_level_cap, smoothstep_f32,
    COASTAL_SDF_DRAFT_RES, COASTAL_SDF_MOTION_COOLDOWN, COASTAL_SDF_MOTION_WINDOW,
    COASTAL_SDF_RES, MAX_CLIFF_SPLASH_EMITTERS,
};
use super::sdf_state::{
    camera_anchored_coastal_sdf_center, camera_pose_sig_for_sdf, compute_coastal_sdf_bbox_sig,
    geo_distance_approx_m, quantized_coastal_sdf_region_with_tier, select_coastal_sdf_span_tier,
    CliffSplashEmitter, CoastalReliefSnapshot, CoastalSdfSnapshot, CoastalSdfWorkerHandle,
    CoastalSdfWorkerState,
};

/// Builds the packed coastal relief RGBA8 texture and up to `MAX_CLIFF_SPLASH_EMITTERS`
/// Poisson-spaced sea-cliff wave-impact emitters from live DEM samples along the shoreline.
///
/// Strictly returns an empty/zeroed snapshot whenever `elevation_enabled == false` or no DEM
/// data is resident.
fn build_coastal_relief_snapshot(
    c_lat: f64,
    c_lon: f64,
    span_q: f32,
    res: usize,
    cell_size_m: f32,
    revision: u64,
    elevation_enabled: bool,
    any_water: bool,
    row_lat: &[f64],
    col_lon: &[f64],
    edt: &SurfaceEdtOutput,
    ground: Option<&GroundElevSnapshot>,
    swell_dir_en: [f32; 2],
) -> CoastalReliefSnapshot {
    let mut relief_rgba8 = vec![0u8; res * res * 4];
    let mut emitters = Vec::new();

    let Some(g) = ground.filter(|g| elevation_enabled && any_water && g.has_elevation_data())
    else {
        return CoastalReliefSnapshot {
            revision,
            resolution: res as u32,
            center_geo: (c_lat, c_lon),
            half_span_m: span_q,
            relief_rgba8: Arc::new(relief_rgba8),
            cliff_emitters: Arc::new(emitters),
        };
    };

    let c_cos_lat = c_lat.to_radians().cos().abs().max(0.20);
    let deg_per_m_lat = (1.0 / wgs84::A).to_degrees();
    let deg_per_m_lon = (1.0 / (wgs84::A * c_cos_lat)).to_degrees();
    let swell_len = swell_dir_en[0].hypot(swell_dir_en[1]).max(1e-4);
    let swell_unit = [swell_dir_en[0] / swell_len, swell_dir_en[1] / swell_len];

    struct Candidate {
        score: f32,
        x: usize,
        y: usize,
        e_m: f32,
        n_m: f32,
        emitter: CliffSplashEmitter,
    }
    let mut candidates: Vec<Candidate> = Vec::new();
    let interface_max_dist_m = (cell_size_m * 1.85).clamp(16.0, 56.0);

    for y in 0..res {
        let lat = row_lat[y];
        let row_off = y * res;
        let vn_m = ((y as f32 + 0.5) / (res as f32) - 0.5) * 2.0 * span_q;
        for x in 0..res {
            let idx = row_off + x;
            let dist_m = edt.dist_m[idx];
            if !dist_m.is_finite() || dist_m > 120.0 {
                continue;
            }
            let [de, dn] = edt.toward_land_en[idx];
            let dir_len = de.hypot(dn);
            if dir_len < 0.1 {
                continue;
            }
            let ux = (de / dir_len) as f64;
            let uy = (dn / dir_len) as f64;
            let lon = col_lon[x];

            // Probe live DEM 15 m, 30 m, and 55 m inland BEYOND the shoreline edge along `toward_land_en`.
            let shore_d = dist_m.max(0.0) as f64;
            let sample_at_d = |d_m: f64| -> f32 {
                let total_d = shore_d + d_m;
                let p_lat = (lat + uy * total_d * deg_per_m_lat).clamp(-84.9, 84.9);
                let p_lon = wrap_longitude(lon + ux * total_d * deg_per_m_lon);
                (g.sample_elevation_m(p_lat, p_lon) as f32).max(0.0)
            };
            let h15 = sample_at_d(15.0);
            let h30 = sample_at_d(30.0);
            let h55 = sample_at_d(55.0);
            let max_rise_m = h15.max(h30).max(h55);
            let tan_slope = (h15 / 15.0).max(h30 / 30.0).max(h55 / 55.0);
            let slope_deg = tan_slope.atan().to_degrees();

            let cliff_steepness =
                smoothstep_f32(18.0, 50.0, slope_deg) * smoothstep_f32(6.0, 22.0, max_rise_m);
            let cliff_height_norm = (max_rise_m / 120.0).clamp(0.0, 1.0);
            let beach_slope_norm = (slope_deg / 30.0).clamp(0.0, 1.0);

            // Wave exposure: incoming swell dot product into the cliff face (toward_land_en).
            let dot_swell = swell_unit[0] * (ux as f32) + swell_unit[1] * (uy as f32);
            let wave_exposure = (dot_swell * 0.45 + 0.55).clamp(0.20, 1.0);

            let o = idx * 4;
            relief_rgba8[o] = (cliff_steepness * 255.0).round() as u8;
            relief_rgba8[o + 1] = (cliff_height_norm * 255.0).round() as u8;
            relief_rgba8[o + 2] = (wave_exposure * 255.0).round() as u8;
            relief_rgba8[o + 3] = (beach_slope_norm * 255.0).round() as u8;

            // Emit cliff splash candidates strictly at the water-cliff interface (`rise >= 8m`, `slope >= 22 deg`).
            if edt.water_mask[idx] >= 0.45
                && dist_m <= interface_max_dist_m
                && max_rise_m >= 8.0
                && slope_deg >= 22.0
            {
                let ve_m = ((x as f32 + 0.5) / (res as f32) - 0.5) * 2.0 * span_q;
                let ecef = geodetic_to_ecef(Geodetic::new(lat, lon, 0.0));
                // Deterministic phase seed from world-quantized lat/lon (never flickers on SDF pan).
                let qlat = (lat * 10_000.0).round() as i64 as u64;
                let qlon = (lon * 10_000.0).round() as i64 as u64;
                let mut h = qlat.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    ^ qlon.wrapping_mul(0xBF58_476D_1CE4_E5B9);
                h ^= h >> 30;
                h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
                let phase_seed = ((h >> 40) as f32) / ((1u32 << 24) as f32);
                let score =
                    cliff_steepness * 0.55 + cliff_height_norm * 0.30 + wave_exposure * 0.15;
                candidates.push(Candidate {
                    score,
                    x,
                    y,
                    e_m: ve_m,
                    n_m: vn_m,
                    emitter: CliffSplashEmitter {
                        lat_deg: lat,
                        lon_deg: lon,
                        ecef_pos: [ecef.x, ecef.y, ecef.z],
                        seaward_en: [-(ux as f32), -(uy as f32)],
                        steepness: cliff_steepness.max(0.25),
                        cliff_height_m: max_rise_m.clamp(8.0, 250.0),
                        wave_exposure,
                        phase_seed,
                    },
                });
            }
        }
    }

    // Deterministic Poisson-disk thinning along the cliff shoreline (cap at 256 emitters).
    candidates.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.y.cmp(&b.y))
            .then_with(|| a.x.cmp(&b.x))
    });
    let min_spacing_m = (cell_size_m * 2.4).clamp(24.0, 96.0);
    let min_spacing_sq = min_spacing_m * min_spacing_m;
    let mut accepted_xy: Vec<(f32, f32)> = Vec::with_capacity(MAX_CLIFF_SPLASH_EMITTERS);
    for c in candidates {
        if emitters.len() >= MAX_CLIFF_SPLASH_EMITTERS {
            break;
        }
        let too_close = accepted_xy.iter().any(|&(ae, an)| {
            let de = c.e_m - ae;
            let dn = c.n_m - an;
            de * de + dn * dn < min_spacing_sq
        });
        if !too_close {
            accepted_xy.push((c.e_m, c.n_m));
            emitters.push(c.emitter);
        }
    }

    CoastalReliefSnapshot {
        revision,
        resolution: res as u32,
        center_geo: (c_lat, c_lon),
        half_span_m: span_q,
        relief_rgba8: Arc::new(relief_rgba8),
        cliff_emitters: Arc::new(emitters),
    }
}

/// Rasterizes a `target_res x target_res` coastal shoreline SDF completely lock-free using
/// precomputed per-row Web Mercator `gy` (`target_res` trig calls total) and per-column `gx`
/// combined with O(1) `HashMap` + zoom-bitmask elevation & imagery probing.
#[allow(clippy::too_many_arguments)]
fn rasterize_coastal_sdf_snapshot(
    c_lat: f64,
    c_lon: f64,
    span_q: f32,
    shoaling_range_m: f32,
    target_res: u32,
    bbox_sig: u64,
    tex_id: u64,
    revision: u64,
    projection: TileProjection,
    elevation_enabled: bool,
    max_imagery_level: u8,
    swell_dir_en: [f32; 2],
    ground: Option<&GroundElevSnapshot>,
    imagery: Option<&IndexedTileImagery>,
    built_at: Instant,
) -> CoastalSdfSnapshot {
    let res = target_res as usize;
    let c_cos_lat = c_lat.to_radians().cos().abs().max(0.20);
    let cell_size_m = (2.0 * span_q) / (res as f32);

    // Precompute latitude & normalized projection Y once per row (only `res` sin/ln calls total!).
    let mut row_lat = vec![0.0f64; res];
    let mut row_gy = vec![0.0f64; res];
    for y in 0..res {
        let vn = ((y as f64 + 0.5) / (res as f64) - 0.5) * 2.0 * (span_q as f64);
        let lat = (c_lat + (vn / wgs84::A).to_degrees()).clamp(-84.9, 84.9);
        row_lat[y] = lat;
        row_gy[y] = tile_grid_y(projection, lat);
    }

    // Precompute longitude & normalized projection X once per column.
    let mut col_lon = vec![0.0f64; res];
    let mut col_gx = vec![0.0f64; res];
    for x in 0..res {
        let ve = ((x as f64 + 0.5) / (res as f64) - 0.5) * 2.0 * (span_q as f64);
        let lon = wrap_longitude(c_lon + (ve / (wgs84::A * c_cos_lat)).to_degrees());
        col_lon[x] = lon;
        col_gx[x] = tile_grid_x(lon);
    }

    let mut water_grid = vec![0.0f32; res * res];
    let mut any_water = false;
    for y in 0..res {
        let lat = row_lat[y];
        let gy = row_gy[y];
        let row_off = y * res;
        for x in 0..res {
            let lon = col_lon[x];
            let gx = col_gx[x];
            let elev = if elevation_enabled {
                ground
                    .map(|s| s.sample_elevation_at_grid_m(gx, gy))
                    .unwrap_or(0.0)
            } else {
                0.0
            };
            let w = classify_non_land_water_filtered(
                lat,
                lon,
                gx,
                gy,
                elev,
                imagery,
                max_imagery_level,
            );
            if w > 0.05 {
                any_water = true;
            }
            water_grid[row_off + x] = w;
        }
    }

    let (tex, edt) = if any_water {
        // Fast 3x3 majority despeckling preserves exact coastlines while healing isolated
        // 1-2px surf-foam / shadow speckles that would otherwise introduce false distance spikes.
        let mut cleaned = water_grid.clone();
        for y in 1..res.saturating_sub(1) {
            for x in 1..res.saturating_sub(1) {
                let mut w_cnt = 0u8;
                for dy in [y - 1, y, y + 1] {
                    let row = dy * res;
                    for dx in [x - 1, x, x + 1] {
                        if water_grid[row + dx] >= 0.45 {
                            w_cnt += 1;
                        }
                    }
                }
                let idx = y * res + x;
                if w_cnt >= 6 {
                    cleaned[idx] = water_grid[idx].max(0.88);
                } else if w_cnt <= 3 {
                    cleaned[idx] = water_grid[idx].min(0.12);
                }
            }
        }
        let edt = compute_surface_edt(&cleaned, res, res, cell_size_m, cell_size_m);
        let tex = if tex_id != 0 {
            let rgba = encode_edt_to_rgba8(&edt, shoaling_range_m);
            Some(Arc::new(RetainedTileTexture {
                id: tex_id,
                revision,
                width: target_res,
                height: target_res,
                rgba8: Arc::new(rgba),
            }))
        } else {
            None
        };
        (tex, edt)
    } else {
        let edt = compute_surface_edt(&water_grid, res, res, cell_size_m, cell_size_m);
        (None, edt)
    };

    let relief = Some(Arc::new(build_coastal_relief_snapshot(
        c_lat,
        c_lon,
        span_q,
        res,
        cell_size_m,
        revision,
        elevation_enabled,
        any_water,
        &row_lat,
        &col_lon,
        &edt,
        ground,
        swell_dir_en,
    )));

    let field = SurfaceDistanceField::from_edt_output(
        c_lat,
        c_lon,
        span_q,
        res,
        res,
        revision,
        target_res < COASTAL_SDF_RES,
        edt,
    );

    CoastalSdfSnapshot {
        bbox_sig,
        resolution: target_res,
        center_geo: (c_lat, c_lon),
        half_span_m: span_q,
        has_water: any_water,
        tex,
        relief,
        field,
        built_at,
    }
}

/// Runs coastal SDF evaluation & off-thread rasterization on the background worker thread
/// **without holding any plugin mutex or ground-snapshot lock**.
///
/// Returns `true` ONLY when a brand-new [`CoastalSdfSnapshot`] was published to `handle.store`.
pub(crate) fn update_coastal_sdf_off_thread(
    handle: &CoastalSdfWorkerHandle,
    worker_state: &mut CoastalSdfWorkerState,
    input: &EarthInput,
    ll: EarthLowLevelState,
    idle_factor: f32,
    ground: Option<&GroundElevSnapshot>,
    imagery: Option<&Arc<IndexedTileImagery>>,
) -> bool {
    if !handle.enabled || !input.layers.terrain {
        handle.store.set_refinement_pending(false);
        return false;
    }
    if let Some(img) = imagery {
        handle.store.publish_imagery_if_changed(img);
    }

    let alt_m = input.camera.altitude_m().max(2.0);
    if !handle.config.coastal_shoaling
        || alt_m >= 45_000.0
        || (!handle.allow_2d && ll.map_2d_morph > 0.05)
    {
        handle.store.set_refinement_pending(false);
        return false;
    }

    let dist_to_focus = input.camera.eye_distance_m().max(alt_m);
    let shoaling_range_m = handle.config.shoaling_range_m.clamp(40.0, 2_000.0);
    let (tier_idx, span_preview) =
        select_coastal_sdf_span_tier(dist_to_focus * 2.4, worker_state.last_span_tier);
    let anchor = camera_anchored_coastal_sdf_center(input, span_preview);
    let (c_lat, c_lon, span_q, resolved_tier) =
        quantized_coastal_sdf_region_with_tier(anchor, dist_to_focus * 2.4, Some(tier_idx));
    worker_state.last_span_tier = Some(resolved_tier);

    let cell_size_m_full = (2.0 * span_q) / (COASTAL_SDF_RES as f32);
    let max_imagery_level = sdf_imagery_level_cap(c_lat, cell_size_m_full);
    let elev_enabled = input.elevation_enabled;
    let bbox_sig = compute_coastal_sdf_bbox_sig(
        c_lat,
        c_lon,
        span_q,
        shoaling_range_m,
        input.tile_projection,
        elev_enabled,
        max_imagery_level,
        ground,
        imagery.map(|a| a.as_ref()),
    );

    let now = Instant::now();
    let pose_sig = camera_pose_sig_for_sdf(anchor, dist_to_focus);
    if pose_sig != worker_state.last_pose_sig {
        if worker_state
            .last_move_at
            .is_some_and(|t| now.saturating_duration_since(t) < COASTAL_SDF_MOTION_WINDOW)
        {
            worker_state.move_streak = worker_state.move_streak.saturating_add(1);
        } else {
            worker_state.move_streak = 1;
        }
        worker_state.last_pose_sig = pose_sig;
        worker_state.last_move_at = Some(now);
    } else if idle_factor > 0.0
        || worker_state
            .last_move_at
            .is_some_and(|t| now.saturating_duration_since(t) >= COASTAL_SDF_MOTION_COOLDOWN)
    {
        worker_state.move_streak = 0;
    }

    let continuous_motion = worker_state.move_streak >= 2
        && idle_factor <= 0.0
        && worker_state
            .last_move_at
            .is_some_and(|t| now.saturating_duration_since(t) < COASTAL_SDF_MOTION_COOLDOWN);

    let prev = handle.store.snapshot();
    if let Some(ref p) = prev {
        if p.bbox_sig == bbox_sig && p.resolution == COASTAL_SDF_RES {
            handle.store.set_refinement_pending(false);
            return false;
        }
    }

    let target_res = match prev {
        // Cold start / sync_now(): always build full 128x128 immediately on worker thread.
        None => COASTAL_SDF_RES,
        Some(ref p) if continuous_motion => {
            let dist_from_cached =
                geo_distance_approx_m(p.center_geo, (anchor.lat_deg, anchor.lon_deg));
            let still_covered = (p.half_span_m - span_q).abs() < 1.0
                && dist_from_cached < (p.half_span_m as f64) * 0.72;
            if still_covered
                && now.saturating_duration_since(p.built_at) < COASTAL_SDF_MOTION_COOLDOWN
            {
                // Throttled while actively moving and current cached 256x256 SDF still covers anchor.
                handle.store.set_refinement_pending(true);
                return false;
            }
            if still_covered && p.resolution == COASTAL_SDF_RES {
                // Zero 256 -> draft downgrades while the camera remains covered.
                COASTAL_SDF_RES
            } else if p.bbox_sig == bbox_sig && p.resolution == COASTAL_SDF_DRAFT_RES {
                handle.store.set_refinement_pending(true);
                return false;
            } else {
                COASTAL_SDF_DRAFT_RES
            }
        }
        Some(_) => COASTAL_SDF_RES,
    };

    let revision = handle.store.next_revision();
    let swell_rad = handle.config.wind_angle_deg.to_radians();
    let swell_dir_en = [swell_rad.sin(), swell_rad.cos()];
    let mut snap_val = rasterize_coastal_sdf_snapshot(
        c_lat,
        c_lon,
        span_q,
        shoaling_range_m,
        target_res,
        bbox_sig,
        handle.tex_id,
        revision,
        input.tile_projection,
        elev_enabled,
        max_imagery_level,
        swell_dir_en,
        ground,
        imagery.map(|a| a.as_ref()),
        now,
    );
    let completed_at = Instant::now();
    snap_val.built_at = completed_at;
    if worker_state.last_move_at.is_some() {
        worker_state.last_move_at = Some(completed_at);
    }
    let snap = Arc::new(snap_val);
    let pending_refine = target_res < COASTAL_SDF_RES;
    handle.store.publish_snapshot(snap, pending_refine);
    true
}
