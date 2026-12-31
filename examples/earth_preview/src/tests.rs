    use crate::presets::{wire_preview_zoom_keys, PreviewHeldZoom};
    use std::cell::RefCell;
    use std::rc::Rc;
    use strata::platform::{KeyCode, Modifiers, PlatformEvent};
    use strata_earth::{
        ecef_to_geodetic, EarthDefaultTileSource, EarthInput, EarthOrbitController, EarthView,
        LocalFrame, MIN_RANGE_M,
    };
    use strata_render::camera64::DVec3;

    #[test]
    fn preview_k_and_l_hold_events_zoom_in_and_out_smoothly_via_external_callbacks() {
        let input = EarthInput::globe();
        let earth = EarthView::new(&input, Box::new(EarthDefaultTileSource::offline_basemap()));
        let held = Rc::new(RefCell::new(PreviewHeldZoom::default()));
        wire_preview_zoom_keys(&earth, &held);

        let start_range = earth.with_state(|st| st.orbit.range_m);

        earth.dispatch_platform_event(&PlatformEvent::KeyDown {
            key: KeyCode::KeyK,
            modifiers: Modifiers::default(),
        });
        assert!(held.borrow().is_active());
        for _ in 0..60 {
            let dt = 1.0 / 120.0;
            held.borrow().step_earth(&earth, dt);
            let _ = earth.step_frame(dt);
        }
        earth.dispatch_platform_event(&PlatformEvent::KeyUp {
            key: KeyCode::KeyK,
            modifiers: Modifiers::default(),
        });
        assert!(!held.borrow().is_active());
        let zoomed_in = earth.with_state(|st| st.orbit.range_m);
        assert!(
            zoomed_in < start_range * 0.50,
            "holding K for 0.5s should zoom closer quickly: start={start_range}, after={zoomed_in}"
        );

        earth.dispatch_platform_event(&PlatformEvent::KeyDown {
            key: KeyCode::KeyL,
            modifiers: Modifiers::default(),
        });
        assert!(held.borrow().is_active());
        for _ in 0..75 {
            let dt = 1.0 / 120.0;
            held.borrow().step_earth(&earth, dt);
            let _ = earth.step_frame(dt);
        }
        earth.dispatch_platform_event(&PlatformEvent::WindowFocused(false));
        assert!(
            !held.borrow().is_active(),
            "losing window focus must synthesize on_key_up and release held K/L keys"
        );
        let zoomed_out = earth.with_state(|st| st.orbit.range_m);
        assert!(
            zoomed_out > zoomed_in * 1.9,
            "holding L should zoom back out smoothly: in={zoomed_in}, out={zoomed_out}"
        );
    }

    #[test]
    fn orbit_zoom_and_tilt_never_roll_camera() {
        let mut orbit = EarthOrbitController::new();
        orbit.set_viewport_size(1440.0, 900.0);
        orbit.jump_to(37.7749, -122.4194, 4_000.0, 0.0, 20.0);
        orbit.handle_mouse_down(2, 720.0, 450.0);
        orbit.handle_mouse_move(780.0, 410.0);
        orbit.handle_mouse_up(2);

        let before_tilt = orbit.tilt_deg;
        let first_step = orbit.step_damping(1.0 / 60.0, false, |_, _| 0.0);
        assert!(
            first_step,
            "orbit/tilt must damp smoothly rather than snapping"
        );
        assert!(orbit.tilt_deg >= before_tilt - 1.0);

        let (cam, up_opt) = orbit.to_camera_and_up(false, 0.0);
        let up_v = up_opt
            .map(|u| DVec3::new(u[0], u[1], u[2]))
            .expect("3D camera provides up vector");
        let frame = LocalFrame::at(cam.focus.lat_deg, cam.focus.lon_deg);
        let up_dot = up_v.dot(frame.up);
        assert!(
            up_dot.abs() < 0.05,
            "screen-up hint must lie in local tangent plane, got dot={up_dot}"
        );
        assert!(
            cam.focus.lat_deg.abs() <= 89.95,
            "latitude must stay safely away from polar flip singularity"
        );
    }

    #[test]
    fn pivot_orbit_and_pan_in_25d_work_smoothly() {
        let mut orbit = EarthOrbitController::new();
        orbit.set_viewport_size(1440.0, 900.0);
        orbit.jump_to(37.7749, -122.4194, 4_000.0, 0.0, 45.0);

        let h0 = orbit.heading_deg;
        let t0 = orbit.tilt_deg;
        orbit.handle_mouse_down(2, 720.0, 450.0);
        orbit.handle_mouse_move(820.0, 390.0);
        orbit.handle_mouse_up(2);

        assert!(
            (orbit.heading_deg - h0).abs() > 1.0,
            "horizontal pivot drag must orbit azimuth heading cleanly around pivot, got {}",
            orbit.heading_deg
        );
        assert!(
            orbit.tilt_deg > t0,
            "upward drag must increase tilt cleanly around pivot"
        );

        let lat0 = orbit.lat_deg;
        let lon0 = orbit.lon_deg;
        orbit.handle_mouse_down(0, 720.0, 450.0);
        orbit.handle_mouse_move(600.0, 380.0);
        orbit.handle_mouse_up(0);
        assert!(orbit.step_damping(1.0 / 60.0, false, |_, _| 0.0));
        assert!(
            (orbit.lat_deg - lat0).abs() > 1e-5 || (orbit.lon_deg - lon0).abs() > 1e-5,
            "left drag in 2.5D must pan terrain focus cleanly"
        );
    }

    #[test]
    fn close_ground_zoom_stays_above_mountain_elevation() {
        let mut orbit = EarthOrbitController::new();
        orbit.set_viewport_size(800.0, 600.0);
        orbit.jump_to(46.0, 7.6, 80.0, 15.0, 75.0);
        for _ in 0..20 {
            orbit.handle_scroll(-110.0, 400.0, 300.0);
        }
        let peak_m = |_: f64, _: f64| 4_200.0;
        for _ in 0..90 {
            orbit.step_damping(1.0 / 60.0, false, peak_m);
        }
        assert!(orbit.range_m >= MIN_RANGE_M - 1e-6 && orbit.range_m <= 55.0);
        let (cam, up_opt) = orbit.to_camera_and_up_clamped(false, peak_m);
        let p = cam.placement_with_up(up_opt.map(|u| DVec3::new(u[0], u[1], u[2])));
        let eye_geo = ecef_to_geodetic(p.eye);
        assert!(eye_geo.height_m >= 4_200.0 + 24.5);
    }

    #[test]
    fn quality_preset_hud_cycling_and_custom_divergence_reflection() {
        use strata_earth::{EarthQualityPreset, SpaceSkyboxQuality};

        let input = EarthInput::globe().with_quality_preset(EarthQualityPreset::High);
        let earth = EarthView::new(&input, Box::new(EarthDefaultTileSource::offline_basemap()));
        assert_eq!(earth.quality_preset(), EarthQualityPreset::High);

        // Cycle High -> Ultra -> Low -> Medium -> High via next_canonical()
        let seq = [
            EarthQualityPreset::Ultra,
            EarthQualityPreset::Low,
            EarthQualityPreset::Medium,
            EarthQualityPreset::High,
        ];
        for expected in seq {
            let next = earth.quality_preset().next_canonical();
            assert_eq!(next, expected);
            earth.set_quality_preset(next);
            assert_eq!(earth.quality_preset(), expected);
        }

        // 1. Toggle 2.5D Sky off -> immediately reports Custom
        let mut la = earth.local_atmosphere_config();
        la.realistic_sky = false;
        earth.set_local_atmosphere_config(la);
        assert_eq!(earth.quality_preset(), EarthQualityPreset::Custom);

        // Snap back via canonical preset
        earth.set_quality_preset(EarthQualityPreset::High);
        assert_eq!(earth.quality_preset(), EarthQualityPreset::High);

        // 2. Toggle Shadows off -> Custom
        let mut la2 = earth.local_atmosphere_config();
        la2.terrain_shadows = false;
        earth.set_local_atmosphere_config(la2);
        assert_eq!(earth.quality_preset(), EarthQualityPreset::Custom);

        earth.set_quality_preset(EarthQualityPreset::High);

        // 3. Change Skybox resolution -> Custom
        let mut sp = earth.space_config();
        sp.skybox_quality = SpaceSkyboxQuality::Low;
        earth.set_space_config(sp);
        assert_eq!(earth.quality_preset(), EarthQualityPreset::Custom);

        earth.set_quality_preset(EarthQualityPreset::High);

        // 4. Toggle Idle Hi-Res -> Custom, then next_canonical() snaps cleanly back to Low
        earth.set_idle_high_res_enabled(true);
        assert_eq!(earth.quality_preset(), EarthQualityPreset::Custom);
        let snapped = earth.quality_preset().next_canonical();
        assert_eq!(snapped, EarthQualityPreset::Low);
        earth.set_quality_preset(snapped);
        assert_eq!(earth.quality_preset(), EarthQualityPreset::Low);
    }

    #[test]
    fn example_ships_plugin_high_low_toggle_and_model_names_work() {
        use crate::assets::{build_example_ship_models, ShipsHudMode};
        use strata_earth::{ShipModelQuality, ShipsConfig, ShipsPlugin};

        let models = build_example_ship_models();
        let names: Vec<&str> = models.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(
            names,
            vec![
                "sailboat",
                "yacht",
                "yacht_i",
                "cargo_ship",
                "container_ship"
            ]
        );
        assert!(models.iter().all(|m| m.has_distinct_low_res()));

        assert_eq!(ShipsHudMode::High.next(), ShipsHudMode::Low);
        assert_eq!(ShipsHudMode::Low.next(), ShipsHudMode::Off);
        assert_eq!(ShipsHudMode::Off.next(), ShipsHudMode::High);

        let input = EarthInput::globe();
        let earth = EarthView::new(&input, Box::new(EarthDefaultTileSource::offline_basemap()))
            .with_plugin(ShipsPlugin::new(models, ShipsConfig::default()));
        assert_eq!(earth.is_plugin_enabled(ShipsPlugin::ID), Some(true));
        let q = earth
            .plugins()
            .with_plugin::<ShipsPlugin, _>(ShipsPlugin::ID, |p| p.quality());
        assert_eq!(q, Some(ShipModelQuality::High));

        let _ = earth
            .plugins()
            .with_plugin_mut::<ShipsPlugin, _>(ShipsPlugin::ID, |p| {
                p.set_quality(ShipModelQuality::Low);
            });
        let q2 = earth
            .plugins()
            .with_plugin::<ShipsPlugin, _>(ShipsPlugin::ID, |p| p.quality());
        assert_eq!(q2, Some(ShipModelQuality::Low));

        assert!(earth.set_plugin_enabled(ShipsPlugin::ID, false));
        assert_eq!(earth.is_plugin_enabled(ShipsPlugin::ID), Some(false));
    }

    #[test]
    fn provider_dropdown_and_ram_api_key_switching_preserves_multiple_keys() {
        use crate::providers::{
            apply_provider_with_saved_key, render_api_key_bar, render_provider_dropdown_menu,
        };
        use std::cell::RefCell;
        use std::collections::HashMap;
        use std::rc::Rc;
        use strata::prelude::Signal;
        use strata_earth::TileProviderPreset;

        let input = EarthInput::globe();
        let earth = EarthView::new(&input, Box::new(EarthDefaultTileSource::offline_basemap()));
        let active_preset = Signal::new(TileProviderPreset::ArcGisWorldImagery);
        let menu_open = Signal::new(true);
        let api_key_rev = Signal::new(0u64);
        let clear_epoch = Signal::new(0u64);
        let keys: Rc<RefCell<HashMap<TileProviderPreset, String>>> =
            Rc::new(RefCell::new(HashMap::new()));

        // Keyless provider hides the API key bar completely.
        let keyless_bar = render_api_key_bar(
            TileProviderPreset::ArcGisWorldImagery,
            &earth,
            &active_preset,
            &keys,
            &api_key_rev,
            &clear_epoch,
        );
        assert!(
            !format!("{:?}", keyless_bar.root).contains("data-earth-api-key-bar"),
            "keyless provider must hide API key bar"
        );

        // Save distinct API keys in RAM for two different providers.
        keys.borrow_mut().insert(
            TileProviderPreset::MapboxSatellite,
            "pk.mapbox_test_1".to_string(),
        );
        keys.borrow_mut().insert(
            TileProviderPreset::MapTilerSatellite,
            "mt_key_test_2".to_string(),
        );

        // Switching to Mapbox Satellite shows its own key and applies it to EarthView.
        active_preset.set(TileProviderPreset::MapboxSatellite);
        apply_provider_with_saved_key(&earth, TileProviderPreset::MapboxSatellite, &keys.borrow());
        assert_eq!(
            earth.tile_provider().api_key.as_deref(),
            Some("pk.mapbox_test_1")
        );
        let mb_bar = render_api_key_bar(
            TileProviderPreset::MapboxSatellite,
            &earth,
            &active_preset,
            &keys,
            &api_key_rev,
            &clear_epoch,
        );
        let mb_dbg = format!("{:?}", mb_bar.root);
        assert!(mb_dbg.contains("data-earth-api-key-bar"));
        assert!(mb_dbg.contains("pk.mapbox_test_1"));
        assert!(!mb_dbg.contains("mt_key_test_2"));

        // Switching to MapTiler Satellite shows MapTiler's key without losing Mapbox's key.
        active_preset.set(TileProviderPreset::MapTilerSatellite);
        apply_provider_with_saved_key(
            &earth,
            TileProviderPreset::MapTilerSatellite,
            &keys.borrow(),
        );
        assert_eq!(
            earth.tile_provider().api_key.as_deref(),
            Some("mt_key_test_2")
        );
        let mt_bar = render_api_key_bar(
            TileProviderPreset::MapTilerSatellite,
            &earth,
            &active_preset,
            &keys,
            &api_key_rev,
            &clear_epoch,
        );
        let mt_dbg = format!("{:?}", mt_bar.root);
        assert!(mt_dbg.contains("mt_key_test_2"));
        assert!(!mt_dbg.contains("pk.mapbox_test_1"));

        // Switching to a keyless provider hides the bar while keeping both keys in RAM.
        active_preset.set(TileProviderPreset::EoxSentinel2Cloudless);
        apply_provider_with_saved_key(
            &earth,
            TileProviderPreset::EoxSentinel2Cloudless,
            &keys.borrow(),
        );
        assert_eq!(earth.tile_provider().api_key, None);
        let s2_bar = render_api_key_bar(
            TileProviderPreset::EoxSentinel2Cloudless,
            &earth,
            &active_preset,
            &keys,
            &api_key_rev,
            &clear_epoch,
        );
        assert!(!format!("{:?}", s2_bar.root).contains("data-earth-api-key-bar"));

        // Dropdown renders all presets and marks both saved RAM keys as KEY OK.
        let dropdown = render_provider_dropdown_menu(
            TileProviderPreset::EoxSentinel2Cloudless,
            &earth,
            &active_preset,
            &menu_open,
            &keys,
        );
        let dd_dbg = format!("{:?}", dropdown.root);
        assert!(dd_dbg.contains("data-earth-provider-menu"));
        assert!(dd_dbg.contains("Sentinel-2"));
        assert!(dd_dbg.contains("Mapbox Sat"));
        assert!(dd_dbg.contains("MapTiler Sat"));
        assert!(dd_dbg.contains("KEY OK"));
    }
