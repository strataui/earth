use std::time::Duration;
use strata_render::camera64::DVec3;

use crate::geodesy::{ecef_to_geodetic, wgs84};
use super::math::shortest_angle_delta_deg;
use super::*;

    #[test]
    fn closer_zoom_reaches_min_range_45m_and_keeps_eye_above_terrain() {
        let mut ctrl = EarthOrbitController::new();
        ctrl.jump_to(46.0, 7.6, 500.0, 25.0, 72.0);
        ctrl.set_viewport_size(640.0, 400.0);

        // Zoom repeatedly toward focus
        for _ in 0..40 {
            ctrl.handle_scroll(-110.0, 320.0, 200.0);
        }
        let mountain_sampler = |lat: f64, lon: f64| -> f64 {
            // 4,500 m Matterhorn-scale ridge around 46.0N, 7.6E
            let dlat = (lat - 46.0) * 111_000.0;
            let dlon = (lon - 7.6) * 77_000.0;
            4_500.0 - 0.1 * (dlat.abs() + dlon.abs()).min(500.0)
        };

        for _ in 0..120 {
            ctrl.step_damping(1.0 / 60.0, false, mountain_sampler);
        }

        assert!(
            ctrl.range_m <= 60.0 && ctrl.range_m >= MIN_RANGE_M - 1e-6,
            "expected close range near MIN_RANGE_M=45.0, got {}",
            ctrl.range_m
        );

        let (cam, up_opt) = ctrl.to_camera_and_up_clamped(false, mountain_sampler);
        let up_v = up_opt.map(|u| DVec3::new(u[0], u[1], u[2]));
        let placement = cam.placement_with_up(up_v);
        let eye_geo = ecef_to_geodetic(placement.eye);
        let terrain_h = mountain_sampler(eye_geo.lat_deg, eye_geo.lon_deg);

        assert!(
            eye_geo.height_m >= terrain_h + GROUND_CLEARANCE_M - 0.5,
            "eye height ({}) went below terrain + clearance ({} + {})",
            eye_geo.height_m,
            terrain_h,
            GROUND_CLEARANCE_M
        );
        assert!(
            placement.near_m <= 2.5,
            "expected tight near plane for close ground view, got {}",
            placement.near_m
        );
    }

    #[test]
    fn steep_valley_wall_prevents_underground_penetration() {
        let mut ctrl = EarthOrbitController::new();
        ctrl.jump_to(45.0, 6.0, 180.0, 0.0, 82.0);
        // Focus is in a valley at 1,000 m, while surrounding ridge at eye offset rises to 1,500 m.
        let valley_and_cliff = |lat: f64, _lon: f64| -> f64 {
            if lat < 44.999 {
                1_500.0
            } else {
                1_000.0
            }
        };

        for _ in 0..30 {
            ctrl.step_damping(1.0 / 60.0, false, valley_and_cliff);
        }
        let (cam, up_opt) = ctrl.to_camera_and_up_clamped(false, valley_and_cliff);
        let placement = cam.placement_with_up(up_opt.map(|u| DVec3::new(u[0], u[1], u[2])));
        let eye_geo = ecef_to_geodetic(placement.eye);
        let terrain_h = valley_and_cliff(eye_geo.lat_deg, eye_geo.lon_deg);

        assert!(
            eye_geo.height_m >= terrain_h + GROUND_CLEARANCE_M - 0.5,
            "eye height ({}) breached steep cliff floor ({})",
            eye_geo.height_m,
            terrain_h + GROUND_CLEARANCE_M
        );
    }

    #[test]
    fn non_fullscreen_component_viewport_pans_and_orbits_cleanly() {
        let mut ctrl = EarthOrbitController::new();
        ctrl.jump_to(37.7749, -122.4194, 4_000.0, 0.0, 35.0);
        ctrl.set_viewport_size(640.0, 400.0);

        let before_lat = ctrl.lat_deg;
        let before_lon = ctrl.lon_deg;
        assert!(ctrl.handle_mouse_down(0, 320.0, 200.0));
        assert!(ctrl.handle_mouse_move(240.0, 150.0));
        assert!(ctrl.handle_mouse_up(0));

        assert!(
            (ctrl.lat_deg - before_lat).abs() > 1e-5 || (ctrl.lon_deg - before_lon).abs() > 1e-5,
            "left drag inside 640x400 component should pan focus"
        );

        let before_heading = ctrl.heading_deg;
        let before_tilt = ctrl.tilt_deg;
        assert!(ctrl.handle_mouse_down(2, 320.0, 200.0));
        assert!(ctrl.handle_mouse_move(400.0, 160.0));
        assert!(ctrl.handle_mouse_up(2));

        assert!((ctrl.heading_deg - before_heading).abs() > 1.0);
        assert!((ctrl.tilt_deg - before_tilt).abs() > 1.0);
    }

    #[test]
    fn globe_left_drag_across_limb_keeps_vertical_axis_and_zero_roll() {
        let mut ctrl = EarthOrbitController::new();
        ctrl.set_viewport_size(1440.0, 900.0);
        ctrl.jump_to(26.0, 16.0, 13_500_000.0, 0.0, 0.0);

        let start_lat = ctrl.lat_deg;
        assert!(ctrl.handle_mouse_down(0, 720.0, 450.0));
        // Drag straight left from screen center all the way across the limb into deep space (x=720 -> 80)
        let mut x = 720.0;
        let mut prev_lon = ctrl.lon_deg;
        while x > 80.0 {
            x -= 20.0;
            assert!(ctrl.handle_mouse_move(x, 450.0));
            assert!(
                (ctrl.lat_deg - start_lat).abs() < 1e-9,
                "pure horizontal drag must never deflect diagonally in latitude, got lat={}",
                ctrl.lat_deg
            );
            assert!(
                ctrl.heading_deg.abs() < 1e-9,
                "3D globe drag must never roll camera heading, got heading={}",
                ctrl.heading_deg
            );
            assert!(ctrl.lon_deg != prev_lon);
            prev_lon = ctrl.lon_deg;
        }
        assert!(ctrl.handle_mouse_up(0));
    }

    #[test]
    fn double_middle_click_resets_pitch_in_25d_mode() {
        let mut ctrl = EarthOrbitController::new();
        ctrl.set_viewport_size(1440.0, 900.0);
        ctrl.jump_to(37.7749, -122.4194, 4_000.0, 0.0, 0.0);

        // Middle-click and drag upward in 2.5D to increase pitch (tilt_deg).
        assert!(ctrl.handle_mouse_down(1, 720.0, 450.0));
        assert!(ctrl.handle_mouse_move(720.0, 350.0));
        assert!(ctrl.handle_mouse_up(1));
        assert!(
            ctrl.tilt_deg > 10.0,
            "expected positive pitch after 2.5D middle drag"
        );

        // Double middle-click at the same position resets pitch to 0.0.
        assert!(ctrl.handle_mouse_down(1, 720.0, 350.0));
        assert!(ctrl.handle_mouse_up(1));
        assert!(
            ctrl.tilt_deg > 10.0,
            "single middle click must not reset pitch yet"
        );

        assert!(ctrl.handle_mouse_down(1, 722.0, 351.0));
        let _ = ctrl.handle_mouse_up(1);
        assert!(
            ctrl.tilt_deg.abs() < 1e-9,
            "double middle click in 2.5D mode must reset pitch to 0.0, got {}",
            ctrl.tilt_deg
        );
    }

    #[test]
    fn full_3d_mode_disables_middle_click_pitch_and_25d_to_3d_smoothly_levels_pitch() {
        let mut ctrl = EarthOrbitController::new();
        ctrl.set_viewport_size(1440.0, 900.0);
        ctrl.jump_to(26.0, 16.0, 13_500_000.0, 0.0, 0.0);

        // Full 3D orbital mode (>= 250 km): middle-click drag must NOT start pitch orbit or change tilt.
        assert!(
            !ctrl.handle_mouse_down(1, 720.0, 450.0),
            "middle-click pitch drag must be disabled in full 3D orbital mode"
        );
        assert!(!ctrl.handle_mouse_move(720.0, 320.0));
        let _ = ctrl.handle_mouse_up(1);
        assert!(
            ctrl.tilt_deg.abs() < 1e-9,
            "full 3D pitch must remain at initial 0.0°, got {}",
            ctrl.tilt_deg
        );

        // Start tilted in 2.5D (58° at 3.2 km) and zoom out continuously into full 3D (> 350 km).
        ctrl.jump_to(37.7749, -122.4194, 3_200.0, 22.0, 58.0);
        assert!((ctrl.tilt_deg - 58.0).abs() < 1e-6);

        let mut prev_tilt = ctrl.tilt_deg;
        let mut saw_intermediate_tilt = false;
        let dt = 1.0 / 60.0;
        for _ in 0..240 {
            if ctrl.range_m < 600_000.0 {
                ctrl.zoom_by_ln(2.2 * dt);
            }
            let _ = ctrl.step_damping(dt, false, |_, _| 0.0);
            assert!(
                ctrl.tilt_deg <= prev_tilt + 1e-6,
                "pitch must monotonically decrease when transitioning from 2.5D to 3D: prev={prev_tilt}, cur={}",
                ctrl.tilt_deg
            );
            if ctrl.tilt_deg > 5.0 && ctrl.tilt_deg < 50.0 {
                saw_intermediate_tilt = true;
            }
            prev_tilt = ctrl.tilt_deg;
        }
        assert!(
            saw_intermediate_tilt,
            "2.5D -> 3D pitch return must transition smoothly through intermediate angles rather than snapping"
        );
        assert!(
            ctrl.range_m >= FULL_3D_PITCH_CUTOFF_M && ctrl.tilt_deg.abs() < 0.05,
            "full 3D mode must arrive cleanly at initial 0° pitch: range={}, tilt={}",
            ctrl.range_m,
            ctrl.tilt_deg
        );
    }

    #[test]
    fn external_zoom_by_ln_pan_and_orbit_primitives_drive_camera_smoothly() {
        let mut ctrl = EarthOrbitController::new();
        ctrl.set_viewport_size(1440.0, 900.0);
        ctrl.jump_to(38.0, 24.0, 10_000_000.0, 0.0, 0.0);

        // External caller driving zoom_by_ln(-1.95 * dt) for 1.0 second at 144 Hz -> zooms in ~7x closer.
        let dt = 1.0 / 144.0;
        for _ in 0..144 {
            ctrl.zoom_by_ln(-1.95 * dt);
            assert!(ctrl.step_damping(dt, false, |_, _| 0.0));
        }
        assert!(
            ctrl.range_m < 2_200_000.0 && ctrl.range_m > 500_000.0,
            "driving zoom_by_ln(-1.95 * dt) for 1s should zoom smoothly from 10,000 km into ~1,400-1,800 km, got {}",
            ctrl.range_m
        );

        for _ in 0..30 {
            ctrl.step_damping(dt, false, |_, _| 0.0);
        }
        let zoomed_in_range = ctrl.range_m;

        // External caller driving zoom_by_ln(+1.95 * dt) for 1.0 second at 144 Hz -> zooms back out.
        for _ in 0..144 {
            ctrl.zoom_by_ln(1.95 * dt);
            assert!(ctrl.step_damping(dt, false, |_, _| 0.0));
        }
        assert!(
            ctrl.range_m > zoomed_in_range * 4.5,
            "driving zoom_by_ln(+1.95 * dt) for 1s should zoom back out substantially, got {} vs {}",
            ctrl.range_m,
            zoomed_in_range
        );

        ctrl.pan_by_deg(2.5, -4.0);
        assert!((ctrl.lat_deg - 40.5).abs() < 1e-6);
        assert!((ctrl.lon_deg - 20.0).abs() < 1e-6);

        ctrl.jump_to(40.5, 20.0, 4_000.0, 0.0, 10.0);
        ctrl.orbit_by_deg(35.0, 15.0);
        assert!((ctrl.heading_deg - 35.0).abs() < 1e-6);
        assert!((ctrl.tilt_deg - 25.0).abs() < 1e-6);
    }

    #[test]
    fn mouse_flick_coasts_with_momentum_and_repeated_flicks_gain_speed() {
        let mut ctrl = EarthOrbitController::new();
        ctrl.set_viewport_size(1440.0, 900.0);
        ctrl.jump_to(20.0, 0.0, 13_500_000.0, 0.0, 0.0);

        // Simulate a realistic 500 Hz mouse flick (30 packets over 60 ms, plus a tiny 0.5 px finger-lift packet).
        let t0 = Instant::now();
        ctrl.handle_mouse_down_at(0, 720.0, 450.0, t0);
        let mut x = 720.0;
        for i in 1..=30 {
            x -= 8.0;
            ctrl.handle_mouse_move_at(x, 450.0, t0 + Duration::from_millis(i * 2));
        }
        // Tiny slow packet right before button release must NOT wipe out flick velocity.
        ctrl.handle_mouse_move_at(x - 0.5, 450.0, t0 + Duration::from_millis(66));
        ctrl.handle_mouse_up_at(0, t0 + Duration::from_millis(68));

        let vel_after_first_flick = ctrl.pan_vel_gc_deg_s.0;
        assert!(
            vel_after_first_flick > 40.0,
            "expected brisk eastward angular momentum after 500Hz flick, got {vel_after_first_flick}"
        );

        // Coast briefly (80 ms), then flick AGAIN in the same direction -> momentum must build higher!
        let lon_after_release = ctrl.lon_deg;
        for _ in 0..12 {
            assert!(ctrl.step_damping(1.0 / 144.0, false, |_, _| 0.0));
        }
        assert!(
            ctrl.lon_deg > lon_after_release + 2.0,
            "globe should coast smoothly after mouse release"
        );

        let t1 = t0 + Duration::from_millis(150);
        ctrl.handle_mouse_down_at(0, 720.0, 450.0, t1);
        let mut x2 = 720.0;
        for i in 1..=30 {
            x2 -= 8.0;
            ctrl.handle_mouse_move_at(x2, 450.0, t1 + Duration::from_millis(i * 2));
        }
        ctrl.handle_mouse_up_at(0, t1 + Duration::from_millis(65));

        let vel_after_second_flick = ctrl.pan_vel_gc_deg_s.0;
        assert!(
            vel_after_second_flick > vel_after_first_flick * 1.35,
            "consecutive flicks in same direction must gain momentum: first={vel_after_first_flick}, second={vel_after_second_flick}"
        );
    }

    #[test]
    fn pausing_pointer_before_release_stops_without_unwanted_drift() {
        let mut ctrl = EarthOrbitController::new();
        ctrl.set_viewport_size(1440.0, 900.0);
        ctrl.jump_to(20.0, 0.0, 13_500_000.0, 0.0, 0.0);

        let t0 = Instant::now();
        ctrl.handle_mouse_down_at(0, 720.0, 450.0, t0);
        ctrl.handle_mouse_move_at(560.0, 450.0, t0 + Duration::from_millis(25));
        // Hold mouse stationary for 140 ms (> 90 ms window) before releasing button.
        ctrl.handle_mouse_up_at(0, t0 + Duration::from_millis(165));

        assert_eq!(
            ctrl.pan_vel_gc_deg_s,
            (0.0, 0.0),
            "holding pointer still before mouseup must release cleanly with zero drift"
        );
    }

    #[test]
    fn fly_to_default_altitude_pulls_back_to_whole_world_orbits_and_zooms_to_75m() {
        let mut ctrl = EarthOrbitController::new();
        ctrl.set_viewport_size(1440.0, 900.0);
        // Start zoomed close to San Francisco with tilt and heading.
        ctrl.jump_to(37.7749, -122.4194, 420.0, 35.0, 52.0);

        // Transit across the Pacific Date Line to Tokyo with `altitude_m = None` (defaults to 75m).
        fly_to(&mut ctrl, 35.6762, 139.6503, None);
        assert!(ctrl.is_flying());

        let mut peak_range_m = ctrl.range_m;
        let mut steps = 0usize;
        while ctrl.is_flying() && steps < 1000 {
            assert!(ctrl.step_damping(1.0 / 120.0, false, |_, _| 0.0));
            peak_range_m = peak_range_m.max(ctrl.range_m);
            steps += 1;
        }
        assert!(
            !ctrl.is_flying(),
            "fly_to should complete within reasonable duration (steps={steps})"
        );
        assert!(
            peak_range_m >= GLOBAL_OVERVIEW_RANGE_M * 0.99,
            "fly_to must pull all the way back to see the whole world ({}), peak was {}",
            GLOBAL_OVERVIEW_RANGE_M,
            peak_range_m
        );
        assert!(
            (ctrl.lat_deg - 35.6762).abs() < 1e-4 && (ctrl.lon_deg - 139.6503).abs() < 1e-4,
            "expected final destination at Tokyo, got ({}, {})",
            ctrl.lat_deg,
            ctrl.lon_deg
        );
        assert!(
            (ctrl.range_m - DEFAULT_FLY_TO_ALTITUDE_M).abs() < 1e-4
                && (50.0..=100.0).contains(&ctrl.range_m),
            "omitting altitude must land at 50-100m default ({}), got {}",
            DEFAULT_FLY_TO_ALTITUDE_M,
            ctrl.range_m
        );
    }

    #[test]
    fn fly_to_in_2d_mode_converts_altitude_to_zoom_and_roundtrips() {
        for alt in [75.0, 500.0, 4_000.0, 120_000.0, 5_000_000.0, 16_500_000.0] {
            let z = zoom_2d_for_altitude(alt);
            let roundtrip = altitude_for_zoom_2d(z);
            assert!(
                ((roundtrip - alt) / alt).abs() < 1e-6,
                "2D zoom conversion must invert altitude accurately: alt={alt}, z={z}, rt={roundtrip}"
            );
        }

        let mut ctrl = EarthOrbitController::new();
        ctrl.set_viewport_size(1440.0, 900.0);
        ctrl.set_is_2d_hint(true);
        ctrl.jump_to(51.5074, -0.1278, 2_000.0, 0.0, 0.0);

        let custom_alt_m = 1_200.0;
        let expected_zoom = zoom_2d_for_altitude(custom_alt_m);
        ctrl.fly_to(-33.8688, 151.2093, Some(custom_alt_m));

        let mut min_zoom_during_pullback = ctrl.zoom_2d();
        while ctrl.is_flying() {
            ctrl.step_damping(1.0 / 120.0, true, |_, _| 0.0);
            min_zoom_during_pullback = min_zoom_during_pullback.min(ctrl.zoom_2d());
        }
        assert!(
            min_zoom_during_pullback < 2.0,
            "2D fly_to must pull out to whole-world zoom (<2.0), got min zoom {min_zoom_during_pullback}"
        );
        assert!(
            (ctrl.zoom_2d() - expected_zoom).abs() < 1e-4,
            "2D fly_to must land at exact converted zoom {expected_zoom}, got {}",
            ctrl.zoom_2d()
        );
        assert!((ctrl.lat_deg - (-33.8688)).abs() < 1e-4);
        assert!((ctrl.lon_deg - 151.2093).abs() < 1e-4);
    }

    #[test]
    fn fly_to_antipodal_and_manual_interrupt_work_cleanly() {
        let mut ctrl = EarthOrbitController::new();
        ctrl.jump_to(0.0, 0.0, 1_000.0, 0.0, 0.0);
        ctrl.fly_to(0.0, 180.0, Some(90.0));
        for _ in 0..90 {
            ctrl.step_damping(1.0 / 60.0, false, |_, _| 0.0);
            assert!(
                ctrl.lat_deg.is_finite() && ctrl.lon_deg.is_finite() && ctrl.range_m.is_finite()
            );
        }
        assert!(ctrl.is_flying());
        // Manual mouse press cancels fly_to immediately so user retains instant control.
        ctrl.handle_mouse_down(0, 720.0, 450.0);
        assert!(!ctrl.is_flying());
    }

    #[test]
    fn zooming_from_far_orbit_immediately_resets_orbit_and_spin_momentum() {
        let mut ctrl = EarthOrbitController::new();
        ctrl.set_viewport_size(1440.0, 900.0);
        ctrl.jump_to(25.0, 15.0, 15_000_000.0, 0.0, 0.0);

        let t0 = Instant::now();
        ctrl.handle_mouse_down_at(0, 720.0, 450.0, t0);
        ctrl.handle_mouse_move_at(820.0, 450.0, t0 + Duration::from_millis(16));
        ctrl.handle_mouse_move_at(920.0, 450.0, t0 + Duration::from_millis(32));
        ctrl.handle_mouse_up_at(0, t0 + Duration::from_millis(36));

        assert!(
            ctrl.pan_vel_gc_deg_s.0.abs() > 1.0 || ctrl.spin_vel_rad_s.abs() > 0.01,
            "globe fling should have active momentum before zooming"
        );

        // Starting scroll zoom at screen center must immediately arrest coasting momentum.
        ctrl.handle_scroll(-120.0, 720.0, 450.0);
        assert_eq!(ctrl.pan_vel_gc_deg_s, (0.0, 0.0));
        assert_eq!(ctrl.spin_vel_rad_s, 0.0);
        assert_eq!(ctrl.orbit_vel_deg_s, (0.0, 0.0));

        let lon_at_zoom_start = ctrl.lon_deg;
        for _ in 0..20 {
            ctrl.step_damping(1.0 / 120.0, false, |_, _| 0.0);
        }
        assert!(
            (ctrl.lon_deg - lon_at_zoom_start).abs() < 1e-3,
            "focus longitude must not keep drifting sideways once centered zoom begins"
        );
    }

    #[test]
    fn pitch_down_to_nadir_in_25d_keeps_heading_and_allows_horizontal_yaw() {
        let mut ctrl = EarthOrbitController::new();
        ctrl.set_viewport_size(1440.0, 900.0);
        // Start in 2.5D at a non-zero heading (135 deg) and steep oblique pitch (62 deg).
        ctrl.jump_to(46.5775, 7.9850, 3_200.0, 135.0, 62.0);
        let (_, up_before) = ctrl.to_camera_and_up(false, 0.0);
        let up_before = up_before.expect("2.5D camera has explicit heading up vector");

        // Right-mouse-down and drag purely vertically DOWN (dx = 0, dy > 0) all the way to 0 deg nadir
        // (looking straight down at 90 degrees). Must NOT introduce any unintended yaw!
        let t0 = Instant::now();
        ctrl.handle_mouse_down_at(2, 720.0, 200.0, t0);
        for step in 1..=16 {
            let y = 200.0 + (step as f64) * 22.0;
            ctrl.handle_mouse_move_at(720.0, y, t0 + Duration::from_millis(step * 12));
            let eff_h = ctrl.effective_heading_deg(false);
            assert!(
                (eff_h - 135.0).abs() < 1e-6,
                "pure vertical pitch-down in 2.5D must never induce yaw (step={step}, tilt={}, eff_h={eff_h})",
                ctrl.tilt_deg
            );
        }
        assert!(
            ctrl.tilt_deg < 1e-6,
            "dragging down should reach straight-down 0 deg nadir tilt, got {}",
            ctrl.tilt_deg
        );
        let (_, up_at_nadir) = ctrl.to_camera_and_up(false, 0.0);
        let up_at_nadir = up_at_nadir.expect("nadir camera keeps heading up vector");
        let dot_same = up_before[0] * up_at_nadir[0]
            + up_before[1] * up_at_nadir[1]
            + up_before[2] * up_at_nadir[2];
        assert!(
            dot_same > 0.9999,
            "camera heading up vector must remain completely unchanged when pitching straight down, dot={dot_same}"
        );

        // Now, while STILL at 0 deg nadir (looking straight down 90 deg), dragging left/right must smoothly yaw!
        let h_before_yaw = ctrl.heading_deg;
        ctrl.handle_mouse_move_at(840.0, 552.0, t0 + Duration::from_millis(220));
        ctrl.handle_mouse_up_at(2, t0 + Duration::from_millis(240));
        assert!(
            (ctrl.heading_deg - h_before_yaw).abs() > 20.0,
            "right-dragging left/right at 0 deg nadir must smoothly yaw heading (before={h_before_yaw}, after={})",
            ctrl.heading_deg
        );
        let eff_after = ctrl.effective_heading_deg(false);
        assert!(
            (eff_after - ctrl.heading_deg).abs() < 1e-6,
            "effective heading at 0 deg nadir in 2.5D must match heading_deg ({eff_after} vs {})",
            ctrl.heading_deg
        );
        let (_, up_after_yaw) = ctrl.to_camera_and_up(false, 0.0);
        let up_after_yaw = up_after_yaw.expect("yawed nadir camera has heading up vector");
        let dot_turned = up_at_nadir[0] * up_after_yaw[0]
            + up_at_nadir[1] * up_after_yaw[1]
            + up_at_nadir[2] * up_after_yaw[2];
        assert!(
            dot_turned < 0.92,
            "resolved nadir camera up vector must rotate cleanly when dragging left/right, dot={dot_turned}"
        );
    }

    #[test]
    fn wheel_zoom_sensitivity_in_2d_tracks_slippy_zoom_responsively() {
        let mut ctrl_3d = EarthOrbitController::new();
        ctrl_3d.set_viewport_size(1280.0, 800.0);
        ctrl_3d.set_is_2d_hint(false);
        ctrl_3d.jump_to(37.7749, -122.4194, 500_000.0, 0.0, 0.0);

        let mut ctrl_2d = ctrl_3d.clone();
        ctrl_2d.set_is_2d_hint(true);
        let z0 = ctrl_2d.zoom_2d();

        ctrl_3d.handle_scroll(-110.0, 640.0, 400.0);
        ctrl_2d.handle_scroll(-110.0, 640.0, 400.0);
        for _ in 0..60 {
            ctrl_3d.step_damping(1.0 / 60.0, false, |_, _| 0.0);
            ctrl_2d.step_damping(1.0 / 60.0, true, |_, _| 0.0);
        }

        let dz_2d = ctrl_2d.zoom_2d() - z0;
        assert!(
            ctrl_2d.range_m < ctrl_3d.range_m * 0.88,
            "2D scroll tick must zoom noticeably faster in range than 3D: 2D={} vs 3D={}",
            ctrl_2d.range_m,
            ctrl_3d.range_m
        );
        assert!(
            dz_2d >= 0.45 && dz_2d <= 0.65,
            "one 2D wheel tick should advance ~0.5 Slippy zoom level, got {dz_2d}"
        );
    }

    #[test]
    fn orbit_25d_horizontal_drag_traces_perfect_360_circle_at_all_25d_altitudes() {
        use crate::geodesy::{
            compute_seamless_25d_blend, project_morphed_point_and_frame,
            retained_camera_uniforms_for_morph, stabilized_surface_morph, TileProjection,
        };
        use strata_render::scene3d::Background3D;

        let vw = 1280.0;
        let vh = 800.0;

        // Test close tactical 2.5D, city 2.5D, former 40-180km wrap-teleport band, and 180-220km band.
        for (range_m, tilt_deg) in [
            (150.0, 55.0),
            (4_000.0, 48.0),
            (60_000.0, 50.0),
            (110_000.0, 45.0),
            (180_000.0, 18.0),
            (220_000.0, 5.0),
        ] {
            let mut ctrl = EarthOrbitController::new();
            ctrl.set_viewport_size(vw, vh);
            // Deliberately pick an off-grid focus halfway across a 0.02-deg quantization cell
            // so any curved-vs-morphed pivot drift is immediately exposed.
            ctrl.jump_to(40.01, 29.01, range_m, 0.0, tilt_deg);

            let t0 = Instant::now();
            assert!(
                ctrl.handle_mouse_down_at(2, 640.0, 400.0, t0),
                "2.5D orbit must activate at range_m={range_m}"
            );

            let active_tilt = ctrl.tilt_deg;
            let expected_horiz = range_m * active_tilt.to_radians().sin();
            let expected_up = range_m * active_tilt.to_radians().cos();

            // Sweep > 380 degrees horizontally in 10px steps (2.8 deg per step).
            let dx_step = 10.0;
            let expected_dh = dx_step * 0.28;
            let mut prev_h = ctrl.effective_heading_deg(false);
            let mut total_swept = 0.0;

            for step in 1..=140 {
                let x = 640.0 + (step as f64) * dx_step;
                assert!(ctrl.handle_mouse_move_at(x, 400.0, t0 + Duration::from_millis(step * 8)));

                let cur_h = ctrl.effective_heading_deg(false);
                let step_dh = shortest_angle_delta_deg(prev_h, cur_h);
                assert!(
                    (step_dh - expected_dh).abs() < 1e-6,
                    "2.5D orbit at range_m={range_m} jumped or slowed at heading={cur_h:.2}° (step_dh={step_dh:.4}°, expected={expected_dh:.4}°)"
                );
                total_swept += step_dh;
                prev_h = cur_h;

                // Verify exact circular geometry and dead-center projection of the morphed pivot.
                let (cam, up_opt) = ctrl.to_camera_and_up(false, 120.0);
                let flat_blend = compute_seamless_25d_blend(cam.altitude_m()) as f64;
                let morph = stabilized_surface_morph(
                    cam.focus,
                    flat_blend,
                    0.0,
                    TileProjection::WebMercator,
                );
                let up_v = up_opt.map(|u| DVec3::new(u[0], u[1], u[2]));
                let placement = cam.placement_for_morph(morph, up_v);
                let (pivot_world, pivot_frame) = project_morphed_point_and_frame(
                    cam.focus.lat_deg,
                    cam.focus.lon_deg,
                    cam.focus.height_m,
                    morph,
                );

                // 1. Camera aim coincides with morphed terrain/3D object pivot (< 1e-6 m).
                let aim_err_m = placement.aim.sub(pivot_world).length();
                assert!(
                    aim_err_m < 1e-6,
                    "aim must match morphed focus pivot at range={range_m}, heading={cur_h:.1}°, err={aim_err_m}m"
                );

                // 2. Eye lies on an exact horizontal circle of radius `range*sin(tilt)` at height `range*cos(tilt)`.
                let rel = placement.eye.sub(pivot_world);
                let h_r = rel.dot(pivot_frame.east).hypot(rel.dot(pivot_frame.north));
                let v_h = rel.dot(pivot_frame.up);
                assert!(
                    (h_r - expected_horiz).abs() < 1e-4 && (v_h - expected_up).abs() < 1e-4,
                    "eye must trace an exact circle at range={range_m}, heading={cur_h:.1}°: got (r={h_r}, h={v_h}) vs ({expected_horiz}, {expected_up})"
                );

                // 3. Zero camera roll relative to the morphed terrain plane.
                let fwd = placement.aim.sub(placement.eye).normalize();
                let right = fwd.cross(placement.up).normalize();
                assert!(
                    right.dot(pivot_frame.up).abs() < 1e-6,
                    "camera must have zero roll relative to 2.5D horizon at range={range_m}, heading={cur_h:.1}°"
                );

                // 4. Morphed pivot projects to exact screen center (NDC 0, 0).
                let u = retained_camera_uniforms_for_morph(
                    &cam,
                    morph,
                    up_v,
                    vw,
                    vh,
                    [0.0, 0.0, 1.0],
                    [1.0; 3],
                    [0.2; 3],
                    Background3D::Transparent,
                );
                let rel_f32 = [
                    (pivot_world.x - u.eye_ecef[0]) as f32,
                    (pivot_world.y - u.eye_ecef[1]) as f32,
                    (pivot_world.z - u.eye_ecef[2]) as f32,
                    1.0f32,
                ];
                let vp = u.view_proj_rte;
                let cx = vp[0][0] * rel_f32[0]
                    + vp[1][0] * rel_f32[1]
                    + vp[2][0] * rel_f32[2]
                    + vp[3][0];
                let cy = vp[0][1] * rel_f32[0]
                    + vp[1][1] * rel_f32[1]
                    + vp[2][1] * rel_f32[2]
                    + vp[3][1];
                let cw = vp[0][3] * rel_f32[0]
                    + vp[1][3] * rel_f32[1]
                    + vp[2][3] * rel_f32[2]
                    + vp[3][3];
                let px_err_x = (cx / cw) * (vw as f32 * 0.5);
                let px_err_y = (cy / cw) * (vh as f32 * 0.5);
                assert!(
                    px_err_x.abs() < 0.05 && px_err_y.abs() < 0.05,
                    "morphed pivot must stay pinned to screen center at range={range_m}, heading={cur_h:.1}°: err=({px_err_x:.3}, {px_err_y:.3})px"
                );
            }

            assert!(
                total_swept > 360.0,
                "horizontal drag must complete a full 360° orbit at range_m={range_m}, swept {total_swept}°"
            );
            ctrl.handle_mouse_up_at(2, t0 + Duration::from_millis(1200));
        }
    }

    #[test]
    fn active_25d_orbit_over_uneven_ridge_glides_without_ratcheting_tilt_down() {
        let mut ctrl = EarthOrbitController::new();
        ctrl.set_viewport_size(1280.0, 800.0);
        ctrl.jump_to(45.0, 6.0, 220.0, 0.0, 74.0);

        // Tall ridge strictly on the south side of focus (lat < 44.9992); flat valley elsewhere.
        let ridge_sampler = |lat: f64, _lon: f64| -> f64 {
            if lat < 44.9992 {
                1_200.0
            } else {
                1_000.0
            }
        };

        let t0 = Instant::now();
        assert!(ctrl.handle_mouse_down_at(2, 640.0, 400.0, t0));
        // Step damping while eye sits over the south ridge (heading = 0°): eye must stay clear of
        // terrain in to_camera_and_up_clamped, yet ctrl.tilt_deg must NOT ratchet down during drag.
        ctrl.step_damping(1.0 / 60.0, false, ridge_sampler);
        let (cam_ridge, up_ridge) = ctrl.to_camera_and_up_clamped(false, ridge_sampler);
        let eye_geo = ecef_to_geodetic(
            cam_ridge
                .placement_with_up(up_ridge.map(|u| DVec3::new(u[0], u[1], u[2])))
                .eye,
        );
        assert!(
            eye_geo.height_m
                >= ridge_sampler(eye_geo.lat_deg, eye_geo.lon_deg) + GROUND_CLEARANCE_M - 0.5,
            "clamped camera must remain clear of ridge during active orbit"
        );
        assert!(
            (ctrl.tilt_deg - 74.0).abs() < 1e-6,
            "active orbit drag must preserve target tilt over transient hills, got {}",
            ctrl.tilt_deg
        );

        // Orbit 180° around to the flat north side: camera smoothly returns to exact 74° circle tilt.
        ctrl.handle_mouse_move_at(640.0 + 180.0 / 0.28, 400.0, t0 + Duration::from_millis(50));
        ctrl.step_damping(1.0 / 60.0, false, ridge_sampler);
        assert!((ctrl.tilt_deg - 74.0).abs() < 1e-6);
        ctrl.handle_mouse_up_at(2, t0 + Duration::from_millis(200));
    }

    #[test]
    fn zoom_from_full_3d_into_25d_never_adds_automatic_pitch() {
        let mut ctrl = EarthOrbitController::new();
        ctrl.set_viewport_size(1280.0, 800.0);
        ctrl.jump_to(46.0, 7.6, 13_500_000.0, 0.0, 0.0);
        // Simulate any stale residual tilt before zooming in from full 3D
        ctrl.tilt_deg = 25.0;
        ctrl.orbit_vel_deg_s.1 = 15.0;

        for _ in 0..80 {
            ctrl.handle_scroll(-110.0, 640.0, 400.0);
            for _ in 0..4 {
                ctrl.step_damping(1.0 / 60.0, false, |_, _| 0.0);
                assert_eq!(
                    ctrl.tilt_deg, 0.0,
                    "zooming from full 3D must never introduce automatic pitch (range={})",
                    ctrl.range_m
                );
            }
        }
        assert!(ctrl.range_m < 1_000.0);
        assert_eq!(ctrl.tilt_deg, 0.0);
    }

    #[test]
    fn full_3d_transition_preserves_heading_while_active_then_gently_zeros_when_idle() {
        let mut ctrl = EarthOrbitController::new();
        ctrl.set_viewport_size(1280.0, 800.0);
        ctrl.jump_to(46.0, 7.6, 80_000.0, 125.0, 35.0);

        // Zoom out past FULL_3D_PITCH_CUTOFF_M (250 km): heading must stay untouched during active zoom
        ctrl.handle_scroll(110.0 * 3.5, 640.0, 400.0);
        for _ in 0..10 {
            ctrl.handle_scroll(110.0 * 3.5, 640.0, 400.0);
            ctrl.step_damping(1.0 / 60.0, false, |_, _| 0.0);
        }
        assert!(ctrl.range_m >= FULL_3D_PITCH_CUTOFF_M);
        assert!(
            (ctrl.heading_deg - 125.0).abs() < 1e-6,
            "heading must not snap during active zoom-out to full 3D, got {}",
            ctrl.heading_deg
        );

        // Settle zoom completely while continuing to move the mouse: heading must remain paused at 125°
        for _ in 0..60 {
            ctrl.step_damping(1.0 / 60.0, false, |_, _| 0.0);
            ctrl.handle_mouse_move(645.0, 402.0);
        }
        assert!(
            (ctrl.heading_deg - 125.0).abs() < 1e-6,
            "moving the mouse in full 3D must delay automatic roll/heading zeroing, got {}",
            ctrl.heading_deg
        );

        // Now leave the mouse completely untouched past FULL_3D_ROLL_SETTLE_DELAY_S
        for _ in 0..20 {
            ctrl.step_damping(1.0 / 60.0, false, |_, _| 0.0);
        }
        assert!(
            (ctrl.heading_deg - 125.0).abs() < 1e-6,
            "heading should still wait during idle delay ({:.2}s)",
            ctrl.idle_in_full_3d_s
        );
        for _ in 0..20 {
            ctrl.step_damping(1.0 / 60.0, false, |_, _| 0.0);
        }
        assert!(
            ctrl.heading_deg > 1.0 && ctrl.heading_deg < 125.0,
            "heading should smoothly ease toward 0° after idle delay, got {}",
            ctrl.heading_deg
        );

        // Moving the mouse pauses the settle immediately
        let paused_h = ctrl.heading_deg;
        ctrl.handle_mouse_move(650.0, 405.0);
        ctrl.step_damping(1.0 / 60.0, false, |_, _| 0.0);
        assert!(
            (ctrl.heading_deg - paused_h).abs() < 1e-6,
            "mouse move should immediately pause roll/heading zeroing"
        );

        // Leaving untouched finishes cleanly at 0°
        for _ in 0..240 {
            ctrl.step_damping(1.0 / 60.0, false, |_, _| 0.0);
        }
        assert!(
            ctrl.heading_deg.abs() < 0.05,
            "heading should settle cleanly to 0°, got {}",
            ctrl.heading_deg
        );
    }

    #[test]
    fn zoom_in_over_high_terrain_with_nadir_pitch_never_teleports() {
        let mut ctrl = EarthOrbitController::new();
        ctrl.set_viewport_size(1280.0, 800.0);
        ctrl.jump_to(46.0, 7.6, 500.0, 0.0, 0.0);
        let high_terrain = |_: f64, _: f64| 3_500.0;

        // Snap focus ground height to the 3,500 m plateau first.
        ctrl.step_damping(1.0 / 60.0, false, high_terrain);

        for _ in 0..40 {
            ctrl.handle_scroll(-110.0, 960.0, 620.0);
            for _ in 0..3 {
                let (prev_lat, prev_lon, prev_r) = (ctrl.lat_deg, ctrl.lon_deg, ctrl.range_m);
                ctrl.step_damping(1.0 / 60.0, false, high_terrain);
                let d_north_m = (ctrl.lat_deg - prev_lat).to_radians() * wgs84::A;
                let d_east_m = (ctrl.lon_deg - prev_lon).to_radians()
                    * wgs84::A
                    * prev_lat.to_radians().cos().abs().max(0.15);
                let shift_m = d_north_m.hypot(d_east_m);
                let dr = (prev_r - ctrl.range_m).abs();
                assert!(
                    shift_m <= dr * 2.0 + 1.0 && shift_m < 400.0,
                    "zoom over 3500m terrain teleported {shift_m:.1}m in one step (dr={dr:.1}m, range={})",
                    ctrl.range_m
                );
                assert!(ctrl.range_m >= MIN_RANGE_M - 1e-6);
                assert_eq!(ctrl.tilt_deg, 0.0);
            }
        }
    }

    #[test]
    fn zoom_in_from_full_3d_near_globe_limb_never_teleports_hundreds_of_km() {
        let mut ctrl = EarthOrbitController::new();
        ctrl.set_viewport_size(1280.0, 800.0);
        ctrl.jump_to(26.0, 16.0, 400_000.0, 0.0, 0.0);

        for _ in 0..20 {
            ctrl.handle_scroll(-110.0, 1240.0, 40.0);
            for _ in 0..2 {
                let (prev_lat, prev_lon, prev_r) = (ctrl.lat_deg, ctrl.lon_deg, ctrl.range_m);
                ctrl.step_damping(1.0 / 60.0, false, |_, _| 0.0);
                let d_north_m = (ctrl.lat_deg - prev_lat).to_radians() * wgs84::A;
                let d_east_m = (ctrl.lon_deg - prev_lon).to_radians()
                    * wgs84::A
                    * prev_lat.to_radians().cos().abs().max(0.15);
                let shift_m = d_north_m.hypot(d_east_m);
                let dr = (prev_r - ctrl.range_m).abs();
                assert!(
                    shift_m <= dr * 1.6 + 1.0,
                    "full-3D limb zoom jumped {shift_m:.1}m (dr={dr:.1}m, range={})",
                    ctrl.range_m
                );
            }
        }
    }
