use super::*;
use crate::geodesy::{
    geodetic_bearing_deg, geodetic_delta_enu_m, geodetic_distance_m, offset_geodetic_enu_m,
    Geodetic,
};

#[test]
fn cell_grid_is_antimeridian_safe_and_metric_uniform() {
    let grid = GeoCellGrid::new(500.0);
    // Antimeridian continuity: cells on both sides of +/-180 deg wrap cleanly.
    let near_east = grid.cell_at(20.0, 179.999);
    let near_west = grid.cell_at(20.0, -179.999);
    assert_eq!(near_east.row, near_west.row);
    let cols = grid.cols_in_row(near_east.row);
    assert_eq!((near_east.col + 1) % cols, near_west.col);

    let cells = grid.cells_in_radius(20.0, 179.999, 1_000.0);
    assert!(cells.contains(&near_east));
    assert!(cells.contains(&near_west));

    // Metric area consistency between Equator and 65 deg latitude.
    for lat in [0.0, 35.0, 65.0] {
        let c = grid.cell_at(lat, 10.0);
        let b = grid.cell_bounds(c);
        let sw = Geodetic::new(b.lat0, b.lon0, 0.0);
        let nw = Geodetic::new(b.lat1, b.lon0, 0.0);
        let se = Geodetic::new(b.lat0, b.lon1, 0.0);
        let h = geodetic_distance_m(sw, nw);
        let w = geodetic_distance_m(sw, se);
        assert!(
            (h - 500.0).abs() < 2.0,
            "cell height mismatch at lat {lat}: {h}"
        );
        assert!(
            (w - 500.0).abs() < 5.0,
            "cell width mismatch at lat {lat}: {w}"
        );
    }
}

#[test]
fn ecef_noise_is_seamless_across_antimeridian_and_deterministic() {
    let a = geo_fbm_noise(30.0, 179.9999, 2_000.0, 4, 42);
    let b = geo_fbm_noise(30.0, -179.9999, 2_000.0, 4, 42);
    assert!((0.0..=1.0).contains(&a));
    assert!(
        (a - b).abs() < 0.01,
        "antimeridian seam detected in 3D ECEF fBm noise: {a} vs {b}"
    );
    assert_eq!(a, geo_fbm_noise(30.0, 179.9999, 2_000.0, 4, 42));
}

#[test]
fn scatter_enforces_cross_cell_min_spacing_and_zoom_respawn_determinism() {
    let cfg = GeoScatterConfig {
        world_seed: 0x1357_2468,
        cell_size_m: 400.0,
        subdivisions: 2,
        min_spacing_m: 150.0,
        jitter: 0.9,
        density_noise_wavelength_m: 2_000.0,
        density_octaves: 3,
        density_threshold: 0.20,
        spawn_probability: 1.0,
    };
    let grid = GeoCellGrid::new(cfg.cell_size_m);
    let center_cell = grid.cell_at(48.5, 179.998);
    let mut all_samples = Vec::new();
    for dr in -2..=2 {
        let row = center_cell.row + dr;
        let cols = grid.cols_in_row(row);
        let base_col = grid
            .cell_at(grid.cell_center(GeoCellId { row, col: 0 }).lat_deg, 179.998)
            .col;
        for dc in -2i64..=2 {
            let col = (base_col as i64 + dc).rem_euclid(cols as i64) as u64;
            all_samples.extend(scatter_cell_points(&grid, GeoCellId { row, col }, &cfg));
        }
    }
    assert!(
        all_samples.len() >= 15,
        "expected populated scatter block, got {}",
        all_samples.len()
    );
    for i in 0..all_samples.len() {
        for j in (i + 1)..all_samples.len() {
            assert_ne!(all_samples[i].id, all_samples[j].id);
            let d = geodetic_distance_m(all_samples[i].position, all_samples[j].position);
            assert!(
                d >= cfg.min_spacing_m - 1e-3,
                "cross-cell minimum spacing violated: {d:.3} m < {} m",
                cfg.min_spacing_m
            );
        }
    }

    // Zoom-out despawn / zoom-in respawn determinism from two different camera centers
    // overlapping a shared region at t = 1234.5 s:
    let motion_cfg = ClosedLoopMotionConfig::default();
    let view_a = scatter_points_in_radius(37.78, -122.42, 1_500.0, &cfg);
    let view_b = scatter_points_in_radius(37.784, -122.415, 1_500.0, &cfg);
    let mut shared_count = 0usize;
    for sa in &view_a {
        if let Some(sb) = view_b.iter().find(|s| s.id == sa.id) {
            shared_count += 1;
            assert_eq!(sa.position, sb.position);
            assert_eq!(sa.seed, sb.seed);
            let pa = evaluate_closed_loop_pose(sa.seed, sa.position, 1_234.5, &motion_cfg);
            let pb = evaluate_closed_loop_pose(sb.seed, sb.position, 1_234.5, &motion_cfg);
            assert_eq!(pa, pb);
        }
    }
    assert!(
        shared_count > 0,
        "overlapping camera radii must share deterministic IDs"
    );
}

#[test]
fn closed_loop_pose_stays_bounded_and_heading_tracks_velocity() {
    let anchor = Geodetic::new(37.8, -122.4, 0.0);
    let cfg = ClosedLoopMotionConfig {
        max_radius_m: 45.0,
        min_aspect_ratio: 0.4,
        speed_mps: 3.0,
        harmonic_perturbation: 0.18,
    };
    for seed in [1u64, 42, 9_999, 0xDEAD_BEEF] {
        for step in 0..80 {
            let t = step as f64 * 2.5;
            let p0 = evaluate_closed_loop_pose(seed, anchor, t, &cfg);
            let p1 = evaluate_closed_loop_pose(seed, anchor, t + 0.05, &cfg);
            let radial = geodetic_distance_m(anchor, p0.position);
            assert!(
                radial <= cfg.max_radius_m + 0.15,
                "closed-loop excursion exceeded max_radius_m: {radial}"
            );
            let fd_bearing = geodetic_bearing_deg(p0.position, p1.position);
            let diff = ((p0.heading_deg - fd_bearing + 540.0).rem_euclid(360.0) - 180.0).abs();
            assert!(
                diff < 3.5,
                "analytical heading ({}) diverged from velocity bearing ({})",
                p0.heading_deg,
                fd_bearing
            );
        }
    }
}

#[test]
fn corridor_loop_and_polyline_motion_are_continuous_and_bounded() {
    let anchor = Geodetic::new(36.0, -121.9, 0.0);
    let cfg = CorridorMotionConfig {
        half_length_m: 120.0,
        half_width_m: 14.0,
        speed_mps: 4.0,
    };
    // Corridor oriented Northeast (45 deg).
    let tangent = [
        std::f32::consts::FRAC_1_SQRT_2,
        std::f32::consts::FRAC_1_SQRT_2,
    ];
    for step in 0..100 {
        let t = step as f64 * 1.5;
        let p0 = evaluate_corridor_loop_pose(777, anchor, tangent, t, &cfg);
        let p1 = evaluate_corridor_loop_pose(777, anchor, tangent, t + 0.05, &cfg);
        let enu = geodetic_delta_enu_m(anchor, p0.position);
        let along = (enu[0] * tangent[0] as f64 + enu[1] * tangent[1] as f64).abs();
        let across = (-enu[0] * tangent[1] as f64 + enu[1] * tangent[0] as f64).abs();
        assert!(along <= cfg.half_length_m + 0.2, "corridor along={along}");
        assert!(across <= cfg.half_width_m + 0.2, "corridor across={across}");
        let fd_bearing = geodetic_bearing_deg(p0.position, p1.position);
        let diff = ((p0.heading_deg - fd_bearing + 540.0).rem_euclid(360.0) - 180.0).abs();
        assert!(
            diff < 4.0,
            "corridor heading mismatch: {} vs {}",
            p0.heading_deg,
            fd_bearing
        );
    }

    // Open ping-pong polyline motion reverses cleanly at endpoints.
    let pts = vec![
        anchor,
        offset_geodetic_enu_m(anchor, 0.0, 100.0, 0.0),
        offset_geodetic_enu_m(anchor, 0.0, 200.0, 0.0),
    ];
    let fwd = evaluate_polyline_motion_pose(&pts, false, 10.0, 5.0, 0.0).unwrap();
    let rev = evaluate_polyline_motion_pose(&pts, false, 50.0, 5.0, 0.0).unwrap();
    assert!((fwd.heading_deg - 0.0).abs() < 0.5);
    assert!((rev.heading_deg - 180.0).abs() < 0.5);

    // Linear drift deterministic check.
    let drift = evaluate_linear_drift_pose(anchor, 90.0, 5.0, 20.0);
    let d = geodetic_distance_m(anchor, drift.position);
    assert!((d - 100.0).abs() < 0.5);
    assert!((drift.heading_deg - 90.0).abs() < 0.2);
}
