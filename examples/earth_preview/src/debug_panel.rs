use strata::prelude::*;
use strata_earth::{
    ecef_to_geodetic, EarthFetchDebugSnapshot, EarthView, EarthViewMode, TileFetchKind,
    TileFetchOutcome, LOCAL_TRANSITION_RANGE_M,
};

fn short_url_host(url: &str) -> String {
    let stripped = url
        .strip_prefix("https://")
        .or_else(|| url.strip_prefix("http://"))
        .unwrap_or(url);
    let host = stripped.split('/').next().unwrap_or(stripped);
    if host.len() > 26 {
        format!("{}..", &host[..24])
    } else {
        host.to_string()
    }
}

fn format_bytes_short(bytes: u64) -> String {
    if bytes >= 1024 * 1024 {
        format!("{:.1}M", bytes as f64 / (1024.0 * 1024.0))
    } else if bytes >= 1024 {
        format!("{:.1}K", bytes as f64 / 1024.0)
    } else {
        format!("{bytes}B")
    }
}

fn format_score_short(score: f64) -> String {
    if score.abs() >= 1_000.0 {
        format!("{:.0}k", score / 1_000.0)
    } else {
        format!("{:.0}", score)
    }
}

fn kind_tone_class(kind: TileFetchKind) -> &'static str {
    match kind {
        TileFetchKind::Imagery => "text-sky-300",
        TileFetchKind::Elevation => "text-amber-300",
        TileFetchKind::NightLights => "text-purple-300",
    }
}

fn outcome_tone_class(outcome: TileFetchOutcome) -> &'static str {
    match outcome {
        TileFetchOutcome::NetworkOk => "text-emerald-300",
        TileFetchOutcome::DiskHit => "text-teal-300",
        TileFetchOutcome::NotFoundOrPlaceholder => "text-orange-300",
        TileFetchOutcome::Error => "text-rose-400",
    }
}

pub(crate) fn fetch_debug_changed(prev: &EarthFetchDebugSnapshot, next: &EarthFetchDebugSnapshot) -> bool {
    if prev.terrain != next.terrain {
        return true;
    }
    match (&prev.network, &next.network) {
        (None, None) => false,
        (Some(_), None) | (None, Some(_)) => true,
        (Some(p), Some(n)) => {
            if !n.in_flight.is_empty()
                || !n.top_queued.is_empty()
                || !p.in_flight.is_empty()
                || !p.top_queued.is_empty()
            {
                return true;
            }
            p.generation != n.generation
                || p.stats != n.stats
                || p.completed_network_ok != n.completed_network_ok
                || p.completed_disk_hits != n.completed_disk_hits
                || p.completed_not_found != n.completed_not_found
                || p.completed_errors != n.completed_errors
                || p.total_bytes_received != n.total_bytes_received
                || p.last_frame_cancelled != n.last_frame_cancelled
                || p.recent.first().map(|r| r.seq) != n.recent.first().map(|r| r.seq)
        }
    }
}

#[derive(Debug, Clone, Default)]
pub(crate) struct CameraDebugSnapshot {
    focus_lat_deg: f64,
    focus_lon_deg: f64,
    ground_elev_m: f64,
    eye_lat_deg: f64,
    eye_lon_deg: f64,
    eye_alt_m: f64,
    range_m: f64,
    heading_deg: f64,
    tilt_deg: f64,
    fov_y_deg: f64,
    mode_label: &'static str,
    flat_blend: f32,
    idle_enabled: bool,
    idle_stage: u8,
    focus_tile_z: u8,
    focus_tile_x: u32,
    focus_tile_y: u32,
}

fn format_dist_short(m: f64) -> String {
    let v = m.abs();
    if v >= 1_000_000.0 {
        format!("{:.2}Mm", m / 1_000_000.0)
    } else if v >= 10_000.0 {
        format!("{:.1}km", m / 1_000.0)
    } else if v >= 1_000.0 {
        format!("{:.2}km", m / 1_000.0)
    } else {
        format!("{:.1}m", m)
    }
}

fn heading_compass(deg: f64) -> &'static str {
    const DIRS: [&str; 16] = [
        "N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW",
        "NW", "NNW",
    ];
    let norm = deg.rem_euclid(360.0);
    let idx = ((norm + 11.25) / 22.5).floor() as usize % 16;
    DIRS[idx]
}

fn mercator_tile_at(lat_deg: f64, lon_deg: f64, level: u8) -> (u32, u32) {
    let n = (1u64 << level.min(22)) as f64;
    let x = (((lon_deg + 180.0) / 360.0) * n)
        .floor()
        .clamp(0.0, n - 1.0) as u32;
    let lat_rad = lat_deg.clamp(-85.05112878, 85.05112878).to_radians();
    let y = (((1.0 - (lat_rad.tan() + 1.0 / lat_rad.cos()).ln() / std::f64::consts::PI) * 0.5) * n)
        .floor()
        .clamp(0.0, n - 1.0) as u32;
    (x, y)
}

pub(crate) fn capture_camera_debug(earth: &EarthView, visible_max_z: u8) -> CameraDebugSnapshot {
    earth.with_state(|st| {
        let inp = st.viewport.input();
        let ll = inp.low_level_state();
        let up_v = inp
            .camera_up_ecef
            .map(|u| strata_render::camera64::DVec3::new(u[0], u[1], u[2]));
        let placement = inp.camera.placement_with_up(up_v);
        let eye_geo = ecef_to_geodetic(placement.eye);
        let ground_m = st
            .viewport
            .sample_ground_elevation_m(st.orbit.lat_deg, st.orbit.lon_deg);
        let mode_label = if st.viewport.view_mode() == EarthViewMode::Mode2D {
            "2D Map"
        } else if st.orbit.range_m < LOCAL_TRANSITION_RANGE_M {
            "2.5D Local"
        } else {
            "3D Globe"
        };
        let z = visible_max_z.clamp(1, 20);
        let (tx, ty) = mercator_tile_at(st.orbit.lat_deg, st.orbit.lon_deg, z);
        CameraDebugSnapshot {
            focus_lat_deg: st.orbit.lat_deg,
            focus_lon_deg: st.orbit.lon_deg,
            ground_elev_m: ground_m,
            eye_lat_deg: eye_geo.lat_deg,
            eye_lon_deg: eye_geo.lon_deg,
            eye_alt_m: eye_geo.height_m.max(0.0),
            range_m: st.orbit.range_m,
            heading_deg: st.orbit.heading_deg.rem_euclid(360.0),
            tilt_deg: st.orbit.tilt_deg,
            fov_y_deg: inp.camera.fov_y_deg,
            mode_label,
            flat_blend: ll.local_25d_blend.max(ll.map_2d_morph),
            idle_enabled: inp.idle_high_res.enabled,
            idle_stage: st.viewport.idle_refinement_stage(),
            focus_tile_z: z,
            focus_tile_x: tx,
            focus_tile_y: ty,
        }
    })
}

pub(crate) fn camera_debug_changed(prev: &CameraDebugSnapshot, next: &CameraDebugSnapshot) -> bool {
    (prev.focus_lat_deg * 1e5).round() != (next.focus_lat_deg * 1e5).round()
        || (prev.focus_lon_deg * 1e5).round() != (next.focus_lon_deg * 1e5).round()
        || (prev.ground_elev_m * 10.0).round() != (next.ground_elev_m * 10.0).round()
        || (prev.eye_alt_m * 10.0).round() != (next.eye_alt_m * 10.0).round()
        || (prev.range_m * 10.0).round() != (next.range_m * 10.0).round()
        || (prev.heading_deg * 10.0).round() != (next.heading_deg * 10.0).round()
        || (prev.tilt_deg * 10.0).round() != (next.tilt_deg * 10.0).round()
        || prev.mode_label != next.mode_label
        || (prev.flat_blend * 100.0).round() != (next.flat_blend * 100.0).round()
        || prev.idle_enabled != next.idle_enabled
        || prev.idle_stage != next.idle_stage
        || prev.focus_tile_z != next.focus_tile_z
        || prev.focus_tile_x != next.focus_tile_x
        || prev.focus_tile_y != next.focus_tile_y
}

pub(crate) fn render_fetch_debug_panel(
    cam: &CameraDebugSnapshot,
    snap: &EarthFetchDebugSnapshot,
    has_atmo_badge: bool,
) -> View {
    let t = &snap.terrain;
    let z_span = if t.visible_tiles > 0 {
        format!("z{}..{}", t.visible_min_z, t.visible_max_z)
    } else {
        "z-".to_string()
    };
    let header_meta = format!(
        "Tiles {} ({}) · Build {:.1}ms (#{})",
        t.visible_tiles, z_span, t.last_build_ms, t.worker_builds
    );
    let dem_summary = if t.elevation_enabled {
        format!(
            "DEM {}/{} exact ({} fb, {} miss)",
            t.exact_elevation_tiles,
            t.visible_tiles,
            t.fallback_elevation_tiles,
            t.missing_elevation_tiles
        )
    } else {
        "DEM off".to_string()
    };
    let tile_summary = format!(
        "IMG {}/{} exact ({} fb, {} miss)  ·  {}",
        t.exact_imagery_tiles,
        t.visible_tiles,
        t.fallback_imagery_tiles,
        t.missing_imagery_tiles,
        dem_summary
    );

    let (queue_line, done_line, active_rows, queued_rows, recent_rows) = match &snap.network {
        Some(net) => {
            let active_n = net.in_flight.len();
            let any_lanes = net
                .worker_count
                .saturating_sub(net.elevation_lane_workers + net.imagery_lane_workers);
            let q_line = format!(
                "Queue: IMG {:>2} | DEM {:>2} | NGT {:>2}  ·  Workers {}/{} ({} DEM*, {} IMG*, {} ANY)",
                net.queued_imagery,
                net.queued_elevation,
                net.queued_night,
                active_n,
                net.worker_count,
                net.elevation_lane_workers,
                net.imagery_lane_workers,
                any_lanes,
            );
            let d_line = format!(
                "Done: NET {} | DSK {} | 404 {} | ERR {} | Cancel {} ({} last) | {}",
                net.completed_network_ok,
                net.completed_disk_hits,
                net.completed_not_found,
                net.completed_errors,
                net.stats.cancelled_requests,
                net.last_frame_cancelled,
                format_bytes_short(net.total_bytes_received),
            );

            let active_nodes: Vec<strata_dom::NodeBlueprint> = if net.in_flight.is_empty() {
                vec![rsx! {
                    <div class="text-neutral-500">
                        <span>{format!("All {} workers idle", net.worker_count)}</span>
                    </div>
                }
                .into_node_blueprint()]
            } else {
                net.in_flight
                    .iter()
                    .map(|f| {
                        let lane = f.lane.short_label();
                        let src_tag = if f.from_disk_queue { "DSK" } else { "NET" };
                        let time_cls = if f.elapsed_ms >= 500 {
                            "text-rose-400 font-semibold"
                        } else if f.elapsed_ms >= 200 {
                            "text-amber-200"
                        } else {
                            "text-neutral-200"
                        };
                        let tile_str = format!(
                            "z{:>2}/{:<6}/{:<6}",
                            f.tile.level, f.tile.x, f.tile.y
                        );
                        let score_str = format!(
                            "sc={:>5} w={:>4} d={:>4.1}",
                            format_score_short(f.score),
                            format_score_short(f.kind_weight),
                            f.norm_dist
                        );
                        let ms_str = format!("{:>4}ms", f.elapsed_ms);
                        let host = short_url_host(&f.url);
                        let kind_cls = kind_tone_class(f.kind);
                        let kind_lbl = f.kind.short_label();
                        let w_lbl = format!("W{:>2} [{}]", f.worker_idx, lane);
                        rsx! {
                            <div class="flex items-center gap-1.5 whitespace-nowrap overflow-hidden">
                                <span class="text-neutral-400">{w_lbl}</span>
                                <span class={format!("font-semibold {}", kind_cls)}>{kind_lbl}</span>
                                <span class="text-neutral-500">{src_tag}</span>
                                <span class="text-neutral-100">{tile_str}</span>
                                <span class="text-neutral-400">{score_str}</span>
                                <span class={time_cls}>{ms_str}</span>
                                <span class="text-neutral-500">{host}</span>
                            </div>
                        }
                        .into_node_blueprint()
                    })
                    .collect()
            };

            let queued_nodes: Vec<strata_dom::NodeBlueprint> = if net.top_queued.is_empty() {
                vec![rsx! {
                    <div class="text-neutral-500">
                        <span>"Queue empty"</span>
                    </div>
                }
                .into_node_blueprint()]
            } else {
                net.top_queued
                    .iter()
                    .enumerate()
                    .map(|(i, q)| {
                        let rank = format!("#{:<2}", i + 1);
                        let kind_cls = kind_tone_class(q.kind);
                        let kind_lbl = q.kind.short_label();
                        let src_tag = if q.from_disk_queue { "DSK" } else { "NET" };
                        let tile_str = format!(
                            "z{:>2}/{:<6}/{:<6}",
                            q.tile.level, q.tile.x, q.tile.y
                        );
                        let score_str = format!(
                            "sc={:>5} w={:>4} d={:>4.1} wait {:>4}ms",
                            format_score_short(q.score),
                            format_score_short(q.kind_weight),
                            q.norm_dist,
                            q.age_ms
                        );
                        rsx! {
                            <div class="flex items-center gap-1.5 whitespace-nowrap overflow-hidden">
                                <span class="text-neutral-500">{rank}</span>
                                <span class={format!("font-semibold {}", kind_cls)}>{kind_lbl}</span>
                                <span class="text-neutral-500">{src_tag}</span>
                                <span class="text-neutral-100">{tile_str}</span>
                                <span class="text-neutral-400">{score_str}</span>
                            </div>
                        }
                        .into_node_blueprint()
                    })
                    .collect()
            };

            let recent_nodes: Vec<strata_dom::NodeBlueprint> = if net.recent.is_empty() {
                vec![rsx! {
                    <div class="text-neutral-500">
                        <span>"No completed fetches yet"</span>
                    </div>
                }
                .into_node_blueprint()]
            } else {
                net.recent
                    .iter()
                    .map(|r| {
                        let out_cls = outcome_tone_class(r.outcome);
                        let out_lbl = r.outcome.short_label();
                        let kind_cls = kind_tone_class(r.kind);
                        let kind_lbl = r.kind.short_label();
                        let w_lbl = format!("W{}", r.worker_idx);
                        let tile_str = format!(
                            "z{:>2}/{:<6}/{:<6}",
                            r.tile.level, r.tile.x, r.tile.y
                        );
                        let meta = format!(
                            "{:>4}ms {:>6} {:>4.1}s ago",
                            r.duration_ms,
                            format_bytes_short(r.bytes as u64),
                            r.finished_ago_ms as f64 / 1000.0
                        );
                        let detail = if r.detail.is_empty() {
                            String::new()
                        } else {
                            format!(" {}", r.detail)
                        };
                        rsx! {
                            <div class="flex items-center gap-1.5 whitespace-nowrap overflow-hidden">
                                <span class={format!("font-semibold {}", out_cls)}>{out_lbl}</span>
                                <span class="text-neutral-500">{w_lbl}</span>
                                <span class={format!("font-semibold {}", kind_cls)}>{kind_lbl}</span>
                                <span class="text-neutral-200">{tile_str}</span>
                                <span class="text-neutral-400">{meta}</span>
                                <span class="text-rose-300">{detail}</span>
                            </div>
                        }
                        .into_node_blueprint()
                    })
                    .collect()
            };

            (
                q_line,
                d_line,
                View::new(strata_dom::NodeBlueprint::fragment(active_nodes)),
                View::new(strata_dom::NodeBlueprint::fragment(queued_nodes)),
                View::new(strata_dom::NodeBlueprint::fragment(recent_nodes)),
            )
        }
        None => (
            "Streaming monitor unavailable (offline / custom TileSource)".to_string(),
            String::new(),
            View::new(strata_dom::NodeBlueprint::fragment(Vec::new())),
            View::new(strata_dom::NodeBlueprint::fragment(Vec::new())),
            View::new(strata_dom::NodeBlueprint::fragment(Vec::new())),
        ),
    };

    let idle_str = if cam.idle_enabled {
        format!("Idle On (S{})", cam.idle_stage)
    } else {
        "Idle Off".to_string()
    };
    let cam_hdr = format!(
        "{} (morph {:.2}) · {}",
        cam.mode_label, cam.flat_blend, idle_str
    );
    let cam_focus_line = format!(
        "Focus  {:+.5}°, {:+.5}° · Ground {:.1}m · Tile z{}/{}/{}",
        cam.focus_lat_deg,
        cam.focus_lon_deg,
        cam.ground_elev_m,
        cam.focus_tile_z,
        cam.focus_tile_x,
        cam.focus_tile_y,
    );
    let cam_eye_line = format!(
        "Eye    {:+.5}°, {:+.5}° · Alt {} · Range {} · FOV {:.0}°",
        cam.eye_lat_deg,
        cam.eye_lon_deg,
        format_dist_short(cam.eye_alt_m),
        format_dist_short(cam.range_m),
        cam.fov_y_deg,
    );
    let cam_orient_line = format!(
        "Orient Hdg {:05.1}° ({}) · Tilt {:4.1}°",
        cam.heading_deg,
        heading_compass(cam.heading_deg),
        cam.tilt_deg,
    );

    let top_cls = if has_atmo_badge { "top-20" } else { "top-12" };
    rsx! {
        <div
            data-earth-fetch-debug="true"
            class={format!("absolute {} left-3 z-20 w-[560px] flex flex-col gap-1.5 px-3 py-2 rounded-xl bg-neutral-950/90 border border-neutral-700/80 text-[10px] leading-tight font-mono select-none pointer-events-none", top_cls)}
        >
            <div class="flex items-center justify-between gap-2 border-b border-neutral-800 pb-1">
                <span class="text-sky-400 font-semibold tracking-wide">"CAMERA & FETCH INSPECTOR (F3)"</span>
                <span class="text-neutral-300">{cam_hdr}</span>
            </div>
            <div class="flex flex-col gap-0.5 text-neutral-200">
                <div><span>{cam_focus_line}</span></div>
                <div><span>{cam_eye_line}</span></div>
                <div class="text-amber-200"><span>{cam_orient_line}</span></div>
            </div>
            <div class="flex items-center justify-between gap-2 pt-1 border-t border-neutral-800/90">
                <span class="text-emerald-400 font-semibold tracking-wide">"STREAMING & LOD"</span>
                <span class="text-neutral-300">{header_meta}</span>
            </div>
            <div class="text-neutral-200">{tile_summary}</div>
            <div class="text-cyan-300">{queue_line}</div>
            <div class="text-neutral-400">{done_line}</div>
            <div class="flex flex-col gap-0.5 pt-1 border-t border-neutral-800/90">
                <span class="text-neutral-400 font-semibold">"IN-FLIGHT WORKERS (live)"</span>
                {active_rows}
            </div>
            <div class="flex flex-col gap-0.5 pt-1 border-t border-neutral-800/90">
                <span class="text-neutral-400 font-semibold">"NEXT IN QUEUE (highest priority first)"</span>
                {queued_rows}
            </div>
            <div class="flex flex-col gap-0.5 pt-1 border-t border-neutral-800/90">
                <span class="text-neutral-400 font-semibold">"RECENT COMPLETIONS"</span>
                {recent_rows}
            </div>
        </div>
    }
}
