use std::time::Instant;

use strata::FrameOutcome;

use crate::scene::EarthInput;

use super::*;
    use crate::tiles::MemoryTileSource;
    use strata::platform::{
        MouseButton, PlatformEvent, SoftwareSurfacePresenter, SwapchainCompositor, SwapchainFormat,
    };
    use strata::runtime::platforms::dispatch_native_platform_event;

    #[test]
    fn embedded_earth_view_in_subrect_handles_pan_orbit_zoom_and_cursor() {
        let mut input = EarthInput::default();
        input.elevation_enabled = false;
        input.layers.labels = false;
        let source = Box::new(MemoryTileSource::default());
        let earth = EarthView::new(&input, source);
        earth.with_state_mut(|st| {
            assert_eq!(
                st.viewport.input().effective_surface_mode(),
                crate::scene::SurfaceMode::QuadtreeLod
            );
            st.orbit.jump_to(37.7749, -122.4194, 5_000.0, 0.0, 30.0);
            st.sync_camera();
            st.viewport.sync_now();
        });
        assert!(
            matches!(
                earth.step_frame(1.0 / 60.0),
                FrameOutcome::Unchanged | FrameOutcome::RepaintCanvas3D
            ),
            "with labels and overlay plugins off, pure-3D jump does not require 2D HUD rebuilds"
        );
        assert_eq!(
            earth.step_frame(1.0 / 60.0),
            FrameOutcome::Unchanged,
            "once settled with labels off, steady-state tick is Unchanged"
        );
        earth.with_state_mut(|st| st.viewport.set_labels_enabled(true));
        assert_eq!(
            earth.step_frame(1.0 / 60.0),
            FrameOutcome::Dirty,
            "enabling labels triggers a single 2D HUD overlay rebuild"
        );
        assert_eq!(
            earth.step_frame(1.0 / 60.0),
            FrameOutcome::Unchanged,
            "steady-state weather/orbit tick without label changes must not trigger 2D HUD rebuilds"
        );
        earth.with_state_mut(|st| st.viewport.set_labels_enabled(false));
        assert_eq!(earth.step_frame(1.0 / 60.0), FrameOutcome::Dirty);

        let earth_view = earth.clone();
        let build_root = move || {
            rsx! {
                <div class="w-full h-full flex flex-col bg-slate-950">
                    <div class="w-full h-[120px]">
                        <button class="w-32 h-10">"Header"</button>
                    </div>
                    <div class="flex flex-row w-full h-[400px]">
                        <div class="w-[300px] h-full" />
                        <div class="w-[640px] h-[400px]">
                            {earth_view.view()}
                        </div>
                    </div>
                </div>
            }
        };

        let mut runtime = AppRuntime::new(build_root(), 1280.0, 800.0, 1.0);
        runtime.tick_frame();
        let mut compositor = SwapchainCompositor::new(1280, 800, 1.0);
        let mut presenter = SoftwareSurfacePresenter::new(1280, 800, SwapchainFormat::Bgra8Unorm);
        let mut no_global_hook = |_: &PlatformEvent, _: &mut AppRuntime| false;

        // Moving inside embedded 640x400 subrect (at x=300..940, y=120..520) yields Grab cursor.
        dispatch_native_platform_event(
            &PlatformEvent::MouseMove { x: 600.0, y: 300.0 },
            &mut runtime,
            &mut compositor,
            &mut presenter,
            &mut no_global_hook,
        );
        assert_eq!(runtime.current_cursor, strata::platform::CursorIcon::Grab);

        // Click on outside header should NOT trigger Earth drag or change camera.
        let before_outside = earth.with_state(|st| (st.orbit.lat_deg, st.orbit.lon_deg));
        dispatch_native_platform_event(
            &PlatformEvent::MouseDown {
                button: MouseButton::Left,
                x: 40.0,
                y: 20.0,
            },
            &mut runtime,
            &mut compositor,
            &mut presenter,
            &mut no_global_hook,
        );
        dispatch_native_platform_event(
            &PlatformEvent::MouseMove { x: 100.0, y: 30.0 },
            &mut runtime,
            &mut compositor,
            &mut presenter,
            &mut no_global_hook,
        );
        dispatch_native_platform_event(
            &PlatformEvent::MouseUp {
                button: MouseButton::Left,
                x: 100.0,
                y: 30.0,
            },
            &mut runtime,
            &mut compositor,
            &mut presenter,
            &mut no_global_hook,
        );
        let after_outside = earth.with_state(|st| (st.orbit.lat_deg, st.orbit.lon_deg));
        assert_eq!(before_outside, after_outside);

        // Left drag inside embedded component pans focus & switches cursor to Grabbing then Grab.
        dispatch_native_platform_event(
            &PlatformEvent::MouseDown {
                button: MouseButton::Left,
                x: 620.0,
                y: 320.0,
            },
            &mut runtime,
            &mut compositor,
            &mut presenter,
            &mut no_global_hook,
        );
        assert!(earth.with_state(|st| st.is_grabbing.untracked_get()));
        dispatch_native_platform_event(
            &PlatformEvent::MouseMove { x: 520.0, y: 260.0 },
            &mut runtime,
            &mut compositor,
            &mut presenter,
            &mut no_global_hook,
        );
        dispatch_native_platform_event(
            &PlatformEvent::MouseUp {
                button: MouseButton::Left,
                x: 520.0,
                y: 260.0,
            },
            &mut runtime,
            &mut compositor,
            &mut presenter,
            &mut no_global_hook,
        );
        assert!(!earth.with_state(|st| st.is_grabbing.untracked_get()));
        let (panned_lat, panned_lon, vw, vh) = earth.with_state(|st| {
            (
                st.orbit.lat_deg,
                st.orbit.lon_deg,
                st.orbit.viewport_w,
                st.orbit.viewport_h,
            )
        });
        assert!((vw - 640.0).abs() < 1e-3 && (vh - 400.0).abs() < 1e-3);
        assert!(
            (panned_lat - before_outside.0).abs() > 1e-5
                || (panned_lon - before_outside.1).abs() > 1e-5
        );

        // Right drag orbits heading & tilt inside embedded Canvas3D without any global hook.
        let (h0, t0) = earth.with_state(|st| (st.orbit.heading_deg, st.orbit.tilt_deg));
        dispatch_native_platform_event(
            &PlatformEvent::MouseDown {
                button: MouseButton::Right,
                x: 620.0,
                y: 320.0,
            },
            &mut runtime,
            &mut compositor,
            &mut presenter,
            &mut no_global_hook,
        );
        dispatch_native_platform_event(
            &PlatformEvent::MouseMove { x: 700.0, y: 270.0 },
            &mut runtime,
            &mut compositor,
            &mut presenter,
            &mut no_global_hook,
        );
        dispatch_native_platform_event(
            &PlatformEvent::MouseUp {
                button: MouseButton::Right,
                x: 700.0,
                y: 270.0,
            },
            &mut runtime,
            &mut compositor,
            &mut presenter,
            &mut no_global_hook,
        );
        let (h1, t1) = earth.with_state(|st| (st.orbit.heading_deg, st.orbit.tilt_deg));
        assert!((h1 - h0).abs() > 1.0 && (t1 - t0).abs() > 1.0);

        // Scroll inside component zooms closer.
        let r0 = earth.with_state(|st| st.orbit.target_range_m);
        dispatch_native_platform_event(
            &PlatformEvent::Scroll {
                delta_x: 0.0,
                delta_y: -220.0,
                is_momentum: false,
            },
            &mut runtime,
            &mut compositor,
            &mut presenter,
            &mut no_global_hook,
        );
        let r1 = earth.with_state(|st| st.orbit.target_range_m);
        assert!(
            r1 < r0,
            "wheel up inside EarthView must zoom closer ({r1} < {r0})"
        );
    }

    #[test]
    fn earth_view_detects_window_resize_and_updates_camera_without_mouse_events() {
        let mut input = EarthInput::default();
        input.elevation_enabled = false;
        let source = Box::new(MemoryTileSource::default());
        let earth = EarthView::new(&input, source);

        let earth_view = earth.clone();
        let build_root = move || {
            rsx! {
                <div class="w-full h-full">
                    {earth_view.view()}
                </div>
            }
        };

        let mut runtime = AppRuntime::new(build_root(), 1200.0, 750.0, 1.0);
        // Initial mount fires Canvas3D onresize with (1200, 750) automatically.
        let (init_w, init_h, init_vp_w, init_vp_h) = earth.with_state(|st| {
            let vp = st.viewport.input().viewport;
            (
                st.orbit.viewport_w,
                st.orbit.viewport_h,
                vp.width,
                vp.height,
            )
        });
        assert!((init_w - 1200.0).abs() < 0.5 && (init_h - 750.0).abs() < 0.5);
        assert!((init_vp_w - 1200.0).abs() < 0.5 && (init_vp_h - 750.0).abs() < 0.5);

        let mut compositor = SwapchainCompositor::new(1200, 750, 1.0);
        let mut presenter = SoftwareSurfacePresenter::new(1200, 750, SwapchainFormat::Bgra8Unorm);
        let mut no_global_hook = |_: &PlatformEvent, _: &mut AppRuntime| false;

        // Resize window to 1600x920 with zero mouse events: Canvas3D onresize must fire
        // and mark both rebuild and redraw true.
        let (needs_rebuild, needs_redraw, _) = dispatch_native_platform_event(
            &PlatformEvent::WindowResized {
                width: 1600,
                height: 920,
            },
            &mut runtime,
            &mut compositor,
            &mut presenter,
            &mut no_global_hook,
        );
        assert!(
            needs_rebuild,
            "Canvas3D onresize must request view rebuild on window resize"
        );
        assert!(needs_redraw, "WindowResized must request immediate redraw");

        let (new_w, new_h, new_vp_w, new_vp_h) = earth.with_state(|st| {
            let vp = st.viewport.input().viewport;
            (
                st.orbit.viewport_w,
                st.orbit.viewport_h,
                vp.width,
                vp.height,
            )
        });
        assert!((new_w - 1600.0).abs() < 0.5 && (new_h - 920.0).abs() < 0.5);
        assert!((new_vp_w - 1600.0).abs() < 0.5 && (new_vp_h - 920.0).abs() < 0.5);
    }

    #[test]
    fn bench_earth_view_end_to_end_cpu_and_dom_reconcile() {
        let mut input = EarthInput::globe();
        input.elevation_enabled = false;
        input.layers.labels = true;
        let source = Box::new(MemoryTileSource::default());
        let earth = EarthView::new(&input, source);

        let earth_view = earth.clone();
        let build_root = move || {
            rsx! {
                <div class="relative w-full h-full bg-black overflow-hidden">
                    {earth_view.view()}
                    <div class="absolute top-3 right-3 z-20 flex flex-wrap justify-end gap-1.5 max-w-[440px] p-2 rounded-xl bg-neutral-950/75 border border-neutral-800/80">
                        <button class="px-2.5 py-1 rounded-lg border text-[11px] font-medium">"Mode: 3D"</button>
                        <button class="px-2.5 py-1 rounded-lg border text-[11px] font-medium">"Map: Satellite"</button>
                        <button class="px-2.5 py-1 rounded-lg border text-[11px] font-medium">"View: Space"</button>
                        <button class="px-2.5 py-1 rounded-lg border text-[11px] font-medium">"Sun Light: On"</button>
                        <button class="px-2.5 py-1 rounded-lg border text-[11px] font-medium">"City Lights"</button>
                        <button class="px-2.5 py-1 rounded-lg border text-[11px] font-medium">"Ocean Waves"</button>
                        <button class="px-2.5 py-1 rounded-lg border text-[11px] font-medium">"Sun: OS Clock"</button>
                        <button class="px-2.5 py-1 rounded-lg border text-[11px] font-medium">"Stars/Moon"</button>
                        <button class="px-2.5 py-1 rounded-lg border text-[11px] font-medium">"Sky: Composite"</button>
                        <button class="px-2.5 py-1 rounded-lg border text-[11px] font-medium">"Res: 2K"</button>
                        <button class="px-2.5 py-1 rounded-lg border text-[11px] font-medium">"Satellites"</button>
                        <button class="px-2.5 py-1 rounded-lg border text-[11px] font-medium">"Heightmap"</button>
                        <button class="px-2.5 py-1 rounded-lg border text-[11px] font-medium">"Labels"</button>
                        <button class="px-2.5 py-1 rounded-lg border text-[11px] font-medium">"Clouds"</button>
                        <button class="px-2.5 py-1 rounded-lg border text-[11px] font-medium">"Clouds: 2K"</button>
                        <button class="px-2.5 py-1 rounded-lg border text-[11px] font-medium">"Rain"</button>
                        <button class="px-2.5 py-1 rounded-lg border text-[11px] font-medium">"Snow"</button>
                    </div>
                </div>
            }
        };

        let mut runtime = AppRuntime::new(build_root(), 1440.0, 900.0, 1.0);
        // Warm up 5 frames
        for _ in 0..5 {
            let _ = earth.step_frame(1.0 / 60.0);
            runtime.update_view(build_root());
        }

        // 1. Benchmark 500 pure 3D camera drag/step frames
        let t_step0 = Instant::now();
        earth.with_state_mut(|st| {
            st.orbit.handle_mouse_down(0, 720.0, 450.0);
        });
        for i in 0..500 {
            let x = 720.0 + ((i as f64) * 0.1).sin() * 80.0;
            let y = 450.0 + ((i as f64) * 0.1).cos() * 40.0;
            earth.with_state_mut(|st| {
                if st.orbit.handle_mouse_move(x, y) {
                    st.sync_camera();
                }
            });
            let _ = earth.step_frame(1.0 / 60.0);
        }
        earth.with_state_mut(|st| {
            st.orbit.handle_mouse_up(0);
        });
        let step_ms = t_step0.elapsed().as_secs_f64() * 1000.0;

        // 2. Benchmark 200 full 2D HUD + 36 projected label DOM update_view passes with incremental reconciliation
        let t_dom0 = Instant::now();
        for i in 0..200 {
            earth.with_state_mut(|st| {
                st.orbit.lon_deg += 0.25;
                st.orbit.lat_deg = ((i as f64) * 0.05).sin() * 20.0;
                st.sync_camera();
            });
            runtime.update_view(build_root());
        }
        let dom_ms = t_dom0.elapsed().as_secs_f64() * 1000.0;

        eprintln!(
            "[bench EarthView 1440x900] 500 3D drag+step_frame ticks: {:.2} ms ({:.3} ms/frame, {:.0} FPS) | 200 2D HUD+36-label DOM reconcile passes: {:.2} ms ({:.3} ms/pass)",
            step_ms,
            step_ms / 500.0,
            500_000.0 / step_ms,
            dom_ms,
            dom_ms / 200.0,
        );
    }

    #[test]
    fn orbit_camera_motion_updates_labels_every_frame_smoothly_without_66ms_stepping() {
        let mut orbit = EarthOrbitController::new();
        orbit.jump_to(40.1, 25.5, 580_000.0, 0.0, 0.0);
        orbit.set_viewport_size(1920.0, 1080.0);
        let (cam, up) = orbit.to_camera_and_up(false, 0.0);
        let mut input = EarthInput::globe();
        input.camera = cam;
        input.camera_up_ecef = up;
        input.viewport = strata::layout::Rect {
            x: 0.0,
            y: 0.0,
            width: 1920.0,
            height: 1080.0,
        };
        input.elevation_enabled = false;
        input.layers.labels = true;
        let earth = EarthView::with_orbit(&input, Box::new(MemoryTileSource::default()), orbit);

        // Initial projection populates visible labels.
        let _ = earth.view();
        let tracked_text = earth.with_state(|st| {
            st.compute_projected_labels()
                .first()
                .expect("expected visible labels over Aegean at 580 km")
                .text
                .clone()
        });

        let mut xs = Vec::new();
        for _ in 0..16 {
            earth.with_state_mut(|st| {
                let lat = st.orbit.lat_deg;
                let lon = st.orbit.lon_deg + 0.012;
                let rng = st.orbit.range_m;
                st.orbit.jump_to(lat, lon, rng, 0.0, 0.0);
                st.sync_camera();
            });
            let outcome = earth.step_frame(1.0 / 144.0);
            assert_eq!(
                outcome,
                strata::FrameOutcome::Dirty,
                "144Hz orbit increments must mark overlay Dirty every frame without 66ms throttling"
            );
            let x = earth.with_state(|st| {
                st.compute_projected_labels()
                    .into_iter()
                    .find(|l| l.text == tracked_text)
                    .expect(
                        "tracked label should remain deterministically visible across small orbit",
                    )
                    .screen_x
            });
            xs.push(x);
        }

        for pair in xs.windows(2) {
            let dx = pair[1] - pair[0];
            assert!(
                dx < -0.2 && dx > -12.0,
                "expected smooth subpixel westward motion per 144Hz frame, got dx={dx} ({pair:?})"
            );
        }
    }

    #[test]
    fn orbit_and_zoom_reconciliation_never_renders_black_label_text_or_icons() {
        use strata_render::compositor::DrawCommand;

        let mut input = EarthInput::default();
        input.elevation_enabled = false;
        input.layers.labels = true;
        let source = Box::new(MemoryTileSource::default());
        let earth = EarthView::new(&input, source);

        let mut runtime = strata::runtime::AppRuntime::new(earth.view(), 1920.0, 1080.0, 1.0);

        // Sweep across global oceans/continents, Mediterranean countries/seas,
        // Aegean cities/mountains, and US highways/parks so every EarthLabelIcon
        // variant and horizon-alpha transition exercises DOM reconciliation.
        let camera_keyframes = [
            (20.0, 0.0, 18_000_000.0, 0.0, 0.0),
            (25.0, 15.0, 12_000_000.0, 0.0, 10.0),
            (38.0, 24.0, 3_200_000.0, 12.0, 20.0),
            (38.2, 24.5, 620_000.0, -8.0, 32.0),
            (38.25, 24.8, 580_000.0, 0.0, 35.0),
            (37.7749, -122.4194, 420_000.0, 15.0, 40.0),
            (37.7749, -122.4194, 95_000.0, 0.0, 45.0),
            (38.0, 23.7, 750_000.0, 0.0, 25.0),
        ];

        let mut total_checked_labels = 0usize;
        for &(lat, lon, range_m, heading, tilt) in &camera_keyframes {
            earth.with_state_mut(|st| {
                st.orbit.jump_to(lat, lon, range_m, heading, tilt);
                st.sync_camera();
            });
            let _ = earth.step_frame(1.0 / 144.0);
            runtime.update_view(earth.view());
            assert!(
                runtime.last_update_reconciled(),
                "EarthView HUD updates should reconcile in-place"
            );

            let projected = earth.with_state(|st| st.compute_projected_labels());
            assert!(
                !projected.is_empty(),
                "expected projected labels at ({lat}, {lon}, range={range_m})"
            );

            for lbl in &projected {
                let mut matched = false;
                for cmd in runtime.display_list.commands() {
                    match cmd {
                        DrawCommand::DrawText { text, color, .. } if text == &lbl.text => {
                            matched = true;
                            assert_ne!(
                                (color.r, color.g, color.b),
                                (0, 0, 0),
                                "label {:?} rendered with black DrawText color {color:?}",
                                lbl.text
                            );
                        }
                        DrawCommand::DrawTextFragments { fragments } => {
                            for frag in fragments {
                                if frag.text == lbl.text {
                                    matched = true;
                                    let c = frag.style.color;
                                    assert_ne!(
                                        (c.r, c.g, c.b),
                                        (0, 0, 0),
                                        "label {:?} rendered with black fragment color {c:?}",
                                        lbl.text
                                    );
                                    if lbl.alpha > 0.5
                                        && lbl.icon != crate::labels::EarthLabelIcon::HighwayShield
                                    {
                                        assert!(
                                            c.a >= 100,
                                            "bright label {:?} (alpha={:.2}) stuck at faint alpha {c:?}",
                                            lbl.text,
                                            lbl.alpha
                                        );
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
                assert!(
                    matched,
                    "projected label {:?} missing from compiled DisplayList",
                    lbl.text
                );
                total_checked_labels += 1;
            }

            for cmd in runtime.display_list.commands() {
                if let DrawCommand::DrawSvgPath {
                    fill_color: Some(fill),
                    stroke_color: None,
                    ..
                } = cmd
                {
                    assert_ne!(
                        (fill.r, fill.g, fill.b),
                        (0, 0, 0),
                        "SVG fill='currentColor' icon lost inherited color and turned black: {fill:?}"
                    );
                }
            }
        }
        assert!(total_checked_labels >= 20);
    }

    #[test]
    fn step_frame_returns_repaint_canvas3d_when_async_tile_ready_fires() {
        let mut input = EarthInput::default();
        input.elevation_enabled = false;
        input.layers.labels = false;
        let earth =
            EarthView::new(&input, Box::new(MemoryTileSource::default())).without_default_plugins();
        earth.with_state(|st| st.viewport.sync_now());
        let _ = earth.step_frame(1.0 / 60.0);
        assert_eq!(earth.step_frame(1.0 / 60.0), FrameOutcome::Unchanged);

        earth.with_state(|st| {
            st.tile_ready
                .store(true, std::sync::atomic::Ordering::Release);
        });
        assert_eq!(
            earth.step_frame(1.0 / 60.0),
            FrameOutcome::RepaintCanvas3D,
            "async tile refinement ready must return RepaintCanvas3D even when 2D labels are off"
        );
        assert_eq!(earth.step_frame(1.0 / 60.0), FrameOutcome::Unchanged);
    }

    #[test]
    fn step_frame_during_active_motion_with_coastal_ocean_publishes_once_per_frame() {
        let mut input = EarthInput::default();
        input.surface_mode = crate::scene::SurfaceMode::QuadtreeLod;
        input.layers.labels = false;
        input.camera = crate::geodesy::EarthCamera {
            focus: crate::geodesy::Geodetic::new(37.77, -122.65, 0.0),
            eye_offset_m: [0.0, 0.0, 2_200.0],
            ..Default::default()
        };
        input.ocean_waves = crate::scene::OceanWavesConfig::enabled().with_coastal_shoaling(true);
        let earth = EarthView::new(&input, Box::new(MemoryTileSource::default()));
        earth.with_state_mut(|st| {
            st.orbit.jump_to(37.77, -122.65, 2_200.0, 0.0, 35.0);
            st.sync_camera();
            st.viewport.sync_now();
            // Trigger smooth flight so orbit.step_damping() drives camera_moving == true.
            st.fly_to(37.78, -122.64, Some(2_200.0));
        });

        let retained = earth.with_state(|st| st.viewport.retained_scene());
        for _ in 0..8 {
            let gen_before = retained.camera_generation();
            let outcome = earth.step_frame(1.0 / 60.0);
            let gen_after = retained.camera_generation();
            assert_ne!(outcome, FrameOutcome::Unchanged);
            assert_eq!(
                gen_after - gen_before,
                1,
                "active camera motion with ocean waves must publish camera+ocean ONCE per step_frame, got {}",
                gen_after - gen_before
            );
        }
    }
