use super::*;
use crate::geodesy::EarthCamera;
use crate::scene::{EarthInput, SurfaceMode};
use crate::geodesy::{tile_bounds_mercator, Geodetic, TileKey, TileProjection};
use crate::plugins::{IndexedTileImagery, LoadedTileImagerySnapshot};
use crate::scene::OceanWavesConfig;
use crate::worker::{tile_grid_x, tile_grid_y, GroundElevSnapshot};
use crate::TileElevation;
use std::sync::Arc;
use strata_render::scene3d::RetainedTileTexture;

fn solid_tex(id: u64, revision: u64, rgba: [u8; 4]) -> Arc<RetainedTileTexture> {
    Arc::new(RetainedTileTexture {
        id,
        revision,
        width: 4,
        height: 4,
        rgba8: Arc::new(rgba.repeat(16)),
    })
}

fn coastal_input(lat: f64, lon: f64, alt_m: f64) -> EarthInput {
    let mut input = EarthInput::default();
    input.surface_mode = SurfaceMode::QuadtreeLod;
    input.camera = EarthCamera {
        focus: Geodetic::new(lat, lon, 0.0),
        eye_offset_m: [0.0, 0.0, alt_m],
        ..Default::default()
    };
    input.ocean_waves = OceanWavesConfig::enabled().with_coastal_shoaling(true);
    input
}

#[test]
fn indexed_imagery_and_elevation_match_linear_scan_across_zoom_hierarchy() {
    for projection in [TileProjection::WebMercator, TileProjection::Geographic4326] {
        let root = TileKey::new(0, 0, 0);
        let z2 = TileKey::new(2, 0, 1);
        let z5 = TileKey::new(5, 5, 12);
        let z8_antimeridian = TileKey::new(8, 255, 110);

        let mut tiles = vec![
            (root, solid_tex(1, 1, [10, 20, 30, 255])),
            (z2, solid_tex(2, 1, [40, 50, 60, 255])),
            (z5, solid_tex(3, 1, [70, 80, 90, 255])),
            (z8_antimeridian, solid_tex(4, 1, [100, 110, 120, 255])),
        ];
        tiles.sort_by_key(|(k, _)| (std::cmp::Reverse(k.level), k.x, k.y));

        let linear_snap = LoadedTileImagerySnapshot {
            projection,
            tiles: tiles.clone(),
        };
        let indexed = IndexedTileImagery::from_tiles(projection, tiles);

        let elev_patches = vec![
            (
                root,
                11u64,
                Arc::new(TileElevation {
                    width: 2,
                    height: 2,
                    heights_m: vec![10.0; 4],
                }),
            ),
            (
                z5,
                22u64,
                Arc::new(TileElevation {
                    width: 2,
                    height: 2,
                    heights_m: vec![250.0; 4],
                }),
            ),
        ];
        let ground = GroundElevSnapshot::from_patches(projection, elev_patches);

        for i in 0..100 {
            let lat = -80.0 + (i as f64) * 1.6;
            let lon = -179.8 + ((i * 37) % 360) as f64;
            let expected = linear_snap.sample_rgba(lat, lon);
            let actual = indexed.sample_rgba(lat, lon);
            assert_eq!(
                actual, expected,
                "indexed imagery mismatch for {:?} at ({lat}, {lon})",
                projection
            );
            let gx = tile_grid_x(lon);
            let gy = tile_grid_y(projection, lat);
            assert_eq!(indexed.sample_rgba_at_grid(gx, gy), expected);

            let elev = ground.sample_elevation_m(lat, lon);
            assert_eq!(elev, ground.sample_elevation_at_grid_m(gx, gy));
            // Inside z5, finer 250m elevation must win over root 10m.
            if actual == Some([70, 80, 90, 255]) {
                assert!(
                    (elev - 250.0).abs() < 1e-3,
                    "finer elevation tile must override ancestor, got {elev}"
                );
            } else {
                assert!((elev - 10.0).abs() < 1e-3);
            }
        }
    }
}

#[test]
fn coastal_sdf_bbox_hash_skips_unchanged_and_non_intersecting_tiles() {
    let plugin = OceanWavesPlugin::new();
    let input = coastal_input(37.77, -122.65, 2_200.0);
    let ll = input.low_level_state();
    let handle = plugin.worker_sdf_handle(&input);
    let mut state = CoastalSdfWorkerState::default();

    // Tile intersecting San Francisco Bay (z=8, x=40, y=98) vs distant tile in Europe (z=8, x=132, y=88).
    let sf_tile = TileKey::new(8, 40, 98);
    let distant_tile = TileKey::new(8, 132, 88);
    let ground = GroundElevSnapshot::default();

    let img1 = Arc::new(IndexedTileImagery::from_tiles(
        TileProjection::WebMercator,
        vec![(sf_tile, solid_tex(100, 1, [20, 60, 110, 255]))],
    ));
    assert!(
        update_coastal_sdf_off_thread(
            &handle,
            &mut state,
            &input,
            ll,
            0.0,
            Some(&ground),
            Some(&img1),
        ),
        "initial build must generate 128x128 coastal SDF"
    );
    let snap1 = handle.store.snapshot().expect("initial sdf");
    assert_eq!(snap1.resolution, COASTAL_SDF_RES);
    let rev1 = snap1.tex.as_ref().expect("water tex").revision;

    // Adding an unrelated distant tile outside the SDF bbox must NOT rebuild the SDF.
    let mut tiles2 = vec![
        (sf_tile, solid_tex(100, 1, [20, 60, 110, 255])),
        (distant_tile, solid_tex(200, 7, [150, 130, 90, 255])),
    ];
    tiles2.sort_by_key(|(k, _)| (std::cmp::Reverse(k.level), k.x, k.y));
    let img2 = Arc::new(IndexedTileImagery::from_tiles(
        TileProjection::WebMercator,
        tiles2,
    ));
    assert!(
        !update_coastal_sdf_off_thread(
            &handle,
            &mut state,
            &input,
            ll,
            0.0,
            Some(&ground),
            Some(&img2),
        ),
        "non-intersecting tile changes must hit coastal SDF bbox cache"
    );
    assert_eq!(
        handle
            .store
            .snapshot()
            .unwrap()
            .tex
            .as_ref()
            .unwrap()
            .revision,
        rev1
    );

    // Updating the intersecting tile's revision MUST invalidate the bbox hash and rebuild.
    let img3 = Arc::new(IndexedTileImagery::from_tiles(
        TileProjection::WebMercator,
        vec![(sf_tile, solid_tex(100, 2, [20, 60, 110, 255]))],
    ));
    assert!(
        update_coastal_sdf_off_thread(
            &handle,
            &mut state,
            &input,
            ll,
            0.0,
            Some(&ground),
            Some(&img3),
        ),
        "intersecting tile revision bump must rebuild coastal SDF"
    );
    let rev3 = handle
        .store
        .snapshot()
        .unwrap()
        .tex
        .as_ref()
        .unwrap()
        .revision;
    assert!(rev3 > rev1);
}

#[test]
fn coastal_sdf_motion_throttling_builds_draft_and_refines_on_settle() {
    let plugin = OceanWavesPlugin::new();
    let input0 = coastal_input(37.77, -122.65, 2_200.0);
    let handle = plugin.worker_sdf_handle(&input0);
    let mut state = CoastalSdfWorkerState::default();
    let ground = GroundElevSnapshot::default();
    let empty_img = Arc::new(IndexedTileImagery::from_tiles(
        TileProjection::WebMercator,
        Vec::new(),
    ));

    // 1. Cold start produces full 128x128 immediately.
    assert!(update_coastal_sdf_off_thread(
        &handle,
        &mut state,
        &input0,
        input0.low_level_state(),
        0.0,
        Some(&ground),
        Some(&empty_img),
    ));
    assert_eq!(handle.store.snapshot().unwrap().resolution, COASTAL_SDF_RES);
    assert!(!handle.store.refinement_pending());

    // 2. Second immediate camera move crossing cell while still inside coverage of prev SDF
    //    is throttled (< 180ms cooldown) and marks refinement_pending.
    let input_near = coastal_input(37.785, -122.65, 2_200.0);
    let rebuilt_near = update_coastal_sdf_off_thread(
        &handle,
        &mut state,
        &input_near,
        input_near.low_level_state(),
        0.0,
        Some(&ground),
        Some(&empty_img),
    );
    assert!(
        !rebuilt_near,
        "nearby motion within cooldown must throttle SDF rebuild"
    );
    assert!(handle.store.refinement_pending());

    // 3. Rapidly panning out of cached SDF coverage during continuous motion builds fast 64x64 draft.
    let input_far = coastal_input(37.90, -122.85, 2_200.0);
    assert!(update_coastal_sdf_off_thread(
        &handle,
        &mut state,
        &input_far,
        input_far.low_level_state(),
        0.0,
        Some(&ground),
        Some(&empty_img),
    ));
    let draft = handle.store.snapshot().unwrap();
    assert_eq!(draft.resolution, COASTAL_SDF_DRAFT_RES);
    assert!(handle.store.refinement_pending());

    // 4. Settling (idle_factor > 0.0) refines the 64x64 draft back to full 128x128 cleanly.
    assert!(update_coastal_sdf_off_thread(
        &handle,
        &mut state,
        &input_far,
        input_far.low_level_state(),
        0.5,
        Some(&ground),
        Some(&empty_img),
    ));
    let refined = handle.store.snapshot().unwrap();
    assert_eq!(refined.resolution, COASTAL_SDF_RES);
    assert!(!handle.store.refinement_pending());
}

#[test]
fn coastal_sdf_zoom_hysteresis_eliminates_tier_oscillation() {
    // Start in Tier 0 (1024 m); crossing nominal 1600 m midpoint up to 1750 m must stay in Tier 0.
    let (t0, s0) = select_coastal_sdf_span_tier(1_200.0, None);
    assert_eq!((t0, s0), (0, 1_024.0));
    let (t_hold_up, _) = select_coastal_sdf_span_tier(1_750.0, Some(t0));
    assert_eq!(t_hold_up, 0, "1.28x hysteresis band must hold Tier 0");

    // Crossing above 1600 * 1.132 = 1811 m promotes cleanly to Tier 1 (2560 m).
    let (t1, s1) = select_coastal_sdf_span_tier(1_900.0, Some(t0));
    assert_eq!((t1, s1), (1, 2_560.0));

    // Zooming back to 1500 m (below nominal 1600 m, above 1600 / 1.132 = 1413 m) holds Tier 1.
    let (t_hold_dn, _) = select_coastal_sdf_span_tier(1_500.0, Some(t1));
    assert_eq!(t_hold_dn, 1, "1.28x hysteresis band must hold Tier 1");

    // Zooming below 1400 m cleanly demotes back to Tier 0.
    let (t0_back, _) = select_coastal_sdf_span_tier(1_380.0, Some(t1));
    assert_eq!(t0_back, 0);
}

#[test]
fn coastal_cliff_detector_requires_heightmap_and_detects_steep_sea_cliffs() {
    // Synthetic ocean-to-cliff heightmap: west half = sea (0 m), east half = 65 m cliff!
    // Place camera over open Pacific / Marin Headlands area (lat=37.82, lon=-122.52).
    let lat = 37.82;
    let lon = -122.52;
    let mut input_on = coastal_input(lat, lon, 900.0);
    input_on.elevation_enabled = true;
    let mut input_off = input_on.clone();
    input_off.elevation_enabled = false;

    // Build a synthetic tile at z=12 covering (lat, lon) with steep east cliff + west water.
    let gx = tile_grid_x(lon);
    let gy = tile_grid_y(TileProjection::WebMercator, lat);
    let z = 12u8;
    let n = 1u32 << z;
    let tx = (gx * n as f64).floor() as u32;
    let ty = (gy * n as f64).floor() as u32;
    let key = TileKey::new(z, tx, ty);

    // Build a 256x256 tile (matching Terrarium DEM): left half water (blue), right half tan rock + 75 m cliff.
    let w = 256usize;
    let mut rgba = vec![0u8; w * w * 4];
    let mut heights = vec![0.0f32; w * w];
    for r in 0..w {
        for c in 0..w {
            let idx = r * w + c;
            if c < w / 2 {
                rgba[idx * 4..idx * 4 + 4].copy_from_slice(&[18, 52, 96, 255]);
                heights[idx] = -5.0;
            } else {
                rgba[idx * 4..idx * 4 + 4].copy_from_slice(&[135, 118, 92, 255]);
                heights[idx] = 75.0;
            }
        }
    }
    let tile_tex = Arc::new(RetainedTileTexture {
        id: 9001,
        revision: 1,
        width: w as u32,
        height: w as u32,
        rgba8: Arc::new(rgba),
    });
    let img = Arc::new(IndexedTileImagery::from_tiles(
        TileProjection::WebMercator,
        vec![(key, tile_tex)],
    ));
    let elev = Arc::new(TileElevation {
        width: w as u32,
        height: w as u32,
        heights_m: heights,
    });
    let ground =
        GroundElevSnapshot::from_patches(TileProjection::WebMercator, vec![(key, 4242, elev)]);

    let b = tile_bounds_mercator(key);
    let mid_lat = (b.lat0 + b.lat1) * 0.5;
    let mid_lon = (b.lon0 + b.lon1) * 0.5;
    input_on.camera.focus = Geodetic::new(mid_lat, mid_lon, 0.0);
    input_off.camera.focus = input_on.camera.focus;

    let plugin = OceanWavesPlugin::new();
    let handle = plugin.worker_sdf_handle(&input_on);
    let mut state = CoastalSdfWorkerState::default();

    // 1. With heightmap OFF -> strictly zero cliff emitters & zero relief.
    assert!(update_coastal_sdf_off_thread(
        &handle,
        &mut state,
        &input_off,
        input_off.low_level_state(),
        1.0,
        Some(&ground),
        Some(&img),
    ));
    let snap_off = handle.store.snapshot().unwrap();
    let relief_off = snap_off.relief.as_ref().unwrap();
    assert!(
        relief_off.cliff_emitters.is_empty(),
        "heightmap OFF must yield zero cliff splash emitters"
    );
    assert!(relief_off.relief_rgba8.iter().all(|&b| b == 0));

    // 2. With heightmap ON -> detects Poisson-spaced cliff emitters along the sea-cliff interface!
    assert!(update_coastal_sdf_off_thread(
        &handle,
        &mut state,
        &input_on,
        input_on.low_level_state(),
        1.0,
        Some(&ground),
        Some(&img),
    ));
    let snap_on = handle.store.snapshot().unwrap();
    let relief_on = snap_on.relief.as_ref().unwrap();
    assert!(
        !relief_on.cliff_emitters.is_empty(),
        "expected cliff emitters along 75 m vertical sea cliff"
    );
    assert!(relief_on.cliff_emitters.len() <= MAX_CLIFF_SPLASH_EMITTERS);
    assert!(
        relief_on
            .cliff_emitters
            .iter()
            .all(|e| e.cliff_height_m >= 8.0 && e.steepness > 0.2),
        "all cliff emitters must satisfy height/steepness thresholds"
    );
}
