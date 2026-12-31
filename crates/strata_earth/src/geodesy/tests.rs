use super::*;

#[test]
fn bathymetry_clamp_is_monotonic_bounded_and_land_preserving() {
    assert_eq!(clamp_bathymetry_m(0.0), 0.0);
    assert_eq!(clamp_bathymetry_m(1234.5), 1234.5);
    assert_eq!(clamp_bathymetry_m(f64::NAN), 0.0);
    assert_eq!(clamp_bathymetry_m(f64::NEG_INFINITY), 0.0);
    for depth in [
        -0.1, -1.0, -5.0, -25.0, -60.0, -200.0, -1_088.2, -3_800.0, -11_000.0,
    ] {
        let h = clamp_bathymetry_m(depth);
        assert_eq!(
            h, 0.0,
            "ocean bathymetry {depth} m must clamp cleanly to sea level"
        );
    }
    // Adjacent -1088 m ocean bathymetry texel must NOT drag positive beach heights below sea level.
    let coastal = crate::tiles::TileElevation {
        width: 2,
        height: 2,
        heights_m: vec![10.0, -1_088.2, 10.0, -1_088.2],
    };
    let mid = coastal.sample_surface_bilinear(0.5, 0.5);
    assert!(
        (mid - 5.0).abs() < 1e-4,
        "midpoint between +10m beach and -1088m trench must slope smoothly to +5m, got {mid}"
    );
}

#[test]
fn deep_ocean_dem_never_pulls_tile_mesh_below_seabed_limit() {
    let key = TileKey::new(6, 10, 24);
    let bounds = tile_bounds_mercator(key);
    let deep = crate::tiles::TileElevation {
        width: 4,
        height: 4,
        heights_m: vec![-3_800.0; 16],
    };
    let flat = build_tile_local_rtc_mesh(key, bounds, 5, None, key, false, 0.0, 1, 0);
    let mesh = build_tile_local_rtc_mesh(key, bounds, 5, Some(&deep), key, false, 0.0, 1, 0);
    assert_eq!(flat.vertices.len(), mesh.vertices.len());
    let mut max_delta = 0.0f32;
    for (a, b) in flat.vertices.iter().zip(mesh.vertices.iter()) {
        let d = ((a.pos_u[0] - b.pos_u[0]).powi(2)
            + (a.pos_u[1] - b.pos_u[1]).powi(2)
            + (a.pos_u[2] - b.pos_u[2]).powi(2))
        .sqrt();
        max_delta = max_delta.max(d);
    }
    assert!(
        (max_delta as f64) <= SEABED_MAX_DEPTH_M + 1e-3,
        "abyssal bathymetry must stay strictly flush with 0 m sea level, got {max_delta} m"
    );
}

#[test]
fn offset_and_delta_enu_roundtrip_mid_high_and_antimeridian() {
    let origins = [
        Geodetic::new(0.0, 0.0, 0.0),
        Geodetic::new(37.7749, -122.4194, 25.0),
        Geodetic::new(68.25, 179.995, 10.0),
        Geodetic::new(-54.8, -179.995, 0.0),
    ];
    for origin in origins {
        for (de, dn, du) in [
            (150.0, 0.0, 0.0),
            (0.0, -240.0, 0.0),
            (180.0, 220.0, 12.5),
            (-950.0, 420.0, -4.0),
        ] {
            let dst = offset_geodetic_enu_m(origin, de, dn, du);
            assert!(
                dst.lon_deg >= -180.0 && dst.lon_deg <= 180.0,
                "longitude must stay wrapped: {}",
                dst.lon_deg
            );
            assert!(
                (dst.height_m - (origin.height_m + du)).abs() < 1e-9,
                "height_m must preserve vertical offset without curvature drift"
            );
            let delta = geodetic_delta_enu_m(origin, dst);
            assert!(
                (delta[0] - de).abs() < 0.05 && (delta[1] - dn).abs() < 0.05,
                "ENU round-trip error too high at {:?}: expected ({de}, {dn}), got ({}, {})",
                origin,
                delta[0],
                delta[1]
            );
        }
    }
}

#[test]
fn distance_bearing_and_heading_match_cardinal_conventions() {
    let origin = Geodetic::new(35.0, 139.0, 0.0);
    let cases = [
        (0.0, 200.0, 0.0),
        (200.0, 0.0, 90.0),
        (0.0, -200.0, 180.0),
        (-200.0, 0.0, 270.0),
        (200.0, 200.0, 45.0),
    ];
    for (e, n, expected_deg) in cases {
        assert!((heading_deg_from_enu(e, n) - expected_deg).abs() < 1e-9);
        let dst = offset_geodetic_enu_m(origin, e, n, 0.0);
        let d = geodetic_distance_m(origin, dst);
        let expected_d = e.hypot(n);
        assert!(
            (d - expected_d).abs() < 1.0,
            "distance mismatch: got {d}, expected {expected_d}"
        );
        let b = geodetic_bearing_deg(origin, dst);
        let diff = ((b - expected_deg + 540.0).rem_euclid(360.0) - 180.0).abs();
        assert!(
            diff < 0.25,
            "bearing mismatch: got {b}, expected {expected_deg}"
        );
    }
    assert_eq!(geodetic_distance_m(origin, origin), 0.0);
    assert_eq!(heading_deg_from_enu(0.0, 0.0), 0.0);
}
