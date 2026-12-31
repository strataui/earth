use super::*;

fn make_synthetic_coast_field(center: Geodetic, half_span_m: f32) -> SurfaceDistanceField {
    // 128x128 water mask: west 25% is land (water = 0.0), east 75% is open water (water = 1.0).
    let w = 128usize;
    let h = 128usize;
    let mut mask = vec![1.0f32; w * h];
    for y in 0..h {
        for x in 0..32 {
            mask[y * w + x] = 0.0;
        }
    }
    SurfaceDistanceField::from_water_mask(center, half_span_m, w, h, &mask)
}

#[test]
fn coastal_and_open_sea_land_distance_limits_are_strict() {
    // Mid-Pacific location (0°N, -150°W) where global Natural Earth land mask is strictly 0.0.
    let center = Geodetic::new(0.0, -150.0, 0.0);
    let field = make_synthetic_coast_field(center, 4_000.0);

    let coastal = ShipModelAsset::coastal_preset("sailboat", Vec::<u8>::new())
        .with_land_fade_band(250.0, 450.0);
    let container = ShipModelAsset::open_sea_preset("container_ship", Vec::<u8>::new())
        .with_land_fade_band(1_400.0, 2_200.0)
        .with_max_global_land_mask(0.25);

    // Rightmost land cell center is x = 31 -> east = -4000 + 31.5 * (8000 / 128) = -2031.25 m.
    let shore_east_m = -4_000.0 + 31.5 * (8_000.0 / 128.0);
    for dist_from_shore_m in [100.0, 240.0, 350.0, 500.0, 1_200.0, 1_800.0, 2_500.0] {
        let east_m = shore_east_m + dist_from_shore_m;
        let pt = crate::geodesy::offset_geodetic_enu_m(center, east_m, 0.0, 0.0);
        let coastal_ok = evaluate_ship_water_and_land_eligibility(
            &coastal, 0.62, &field, pt.lat_deg, pt.lon_deg,
        )
        .is_some();
        let container_ok = evaluate_ship_water_and_land_eligibility(
            &container, 0.62, &field, pt.lat_deg, pt.lon_deg,
        )
        .is_some();

        if dist_from_shore_m <= 240.0 {
            assert!(
                !coastal_ok,
                "coastal ship must be rejected within 250m cutoff"
            );
        }
        if dist_from_shore_m >= 350.0 {
            assert!(
                coastal_ok,
                "coastal ship must be eligible beyond 250m cutoff"
            );
        }
        if dist_from_shore_m <= 1_200.0 {
            assert!(
                !container_ok,
                "container ship must be rejected within 1400m cutoff"
            );
        }
        if dist_from_shore_m >= 1_800.0 {
            assert!(
                container_ok,
                "container ship must be eligible far offshore beyond 1400m cutoff"
            );
        }
    }
}

#[test]
fn open_sea_ships_are_rejected_over_inland_global_land_mask() {
    // Deep inland location (Kansas, USA: 39.0°N, -98.0°W) where global Natural Earth mask == 1.0,
    // even if a synthetic water patch existed locally (e.g. a lake or reservoir).
    let inland = Geodetic::new(39.0, -98.0, 0.0);
    let water_only =
        SurfaceDistanceField::from_water_mask(inland, 4_000.0, 64, 64, &vec![1.0f32; 64 * 64]);
    let container = ShipModelAsset::open_sea_preset("container_ship", Vec::<u8>::new())
        .with_max_global_land_mask(0.25);

    let res = evaluate_ship_water_and_land_eligibility(
        &container,
        0.62,
        &water_only,
        inland.lat_deg,
        inland.lon_deg,
    );
    assert!(
        res.is_none(),
        "container ships must never spawn in inland lakes where global land mask is high"
    );
}

#[test]
fn fade_progress_maps_solid_cruise_to_exact_opaque_and_animates_smoothly() {
    assert_eq!(fade_progress_to_alpha(1.0), 1.0);
    assert_eq!(fade_progress_to_alpha(0.997), 1.0);
    assert_eq!(fade_progress_to_alpha(0.0), 0.0);
    let mid = fade_progress_to_alpha(0.5);
    assert!(
        (mid - 0.5).abs() < 1e-4,
        "smoothstep(0.5) should equal 0.5, got {mid}"
    );
    assert!(fade_progress_to_alpha(0.25) < mid);
    assert!(fade_progress_to_alpha(0.75) > mid);
}

#[test]
fn ship_model_quality_cycles_and_selects_bytes() {
    assert_eq!(ShipModelQuality::default(), ShipModelQuality::High);
    assert_eq!(ShipModelQuality::High.next(), ShipModelQuality::Low);
    assert_eq!(ShipModelQuality::Low.next(), ShipModelQuality::High);

    let single = ShipModelAsset::from_glb_bytes("single", vec![1, 2, 3]);
    assert!(!single.has_distinct_low_res());
    assert_eq!(single.bytes_for_quality(ShipModelQuality::High), &[1, 2, 3]);
    assert_eq!(single.bytes_for_quality(ShipModelQuality::Low), &[1, 2, 3]);

    let dual = ShipModelAsset::from_glb_bytes("dual", vec![10, 20, 30])
        .with_low_res_glb_bytes(vec![4, 5]);
    assert!(dual.has_distinct_low_res());
    assert_eq!(
        dual.bytes_for_quality(ShipModelQuality::High),
        &[10, 20, 30]
    );
    assert_eq!(dual.bytes_for_quality(ShipModelQuality::Low), &[4, 5]);
}
