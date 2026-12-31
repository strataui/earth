use std::cell::RefCell;
use std::rc::Rc;

use strata::platform::KeyCode;
use strata::prelude::*;
use strata::{launch_with_frame, AppFrameInfo, FrameOutcome, WindowConfig};
use strata_earth::{
    Color, EarthGeometry, EarthMaterial, EarthObject, EarthView, GeoPosition, ShipsConfig,
    ShipsPlugin, TileProviderPreset, LOCAL_TRANSITION_RANGE_M,
};

use crate::assets::{build_example_ship_models, ShipsHudMode};
use crate::debug_panel::{camera_debug_changed, capture_camera_debug, fetch_debug_changed};
use crate::hud::PreviewHudState;
use crate::presets::{format_atmo_status, wire_preview_zoom_keys, PreviewHeldZoom, SunDemoMode};
use crate::providers::seed_provider_api_keys_from_env;
use crate::scene_presets::init_preview_scene;

/// Launches the interactive Earth preview desktop window.
pub fn run() -> Result<(), String> {
    let scene = init_preview_scene();
    let earth = EarthView::with_orbit(&scene.input, Box::new(scene.source), scene.orbit)
        .with_plugin(ShipsPlugin::new(
            build_example_ship_models(),
            ShipsConfig::default(),
        ));
    if std::env::var_os("STRATA_EARTH_CENTER_ON_HOST").is_some()
        && std::env::var_os("STRATA_EARTH_DEMO_PRESET").is_none()
    {
        earth.center_on_host_location_async(Some(45_000.0), true);
    }
    let held_zoom = Rc::new(RefCell::new(PreviewHeldZoom::default()));
    wire_preview_zoom_keys(&earth, &held_zoom);

    let click_place_on = Signal::new(false);
    let placed_count = Signal::new(0usize);
    let last_ray_status: Signal<Option<String>> = Signal::new(None);

    // External click -> world raycast -> geodetic 3D object placement (+5.0m above active terrain/sea level).
    {
        let earth_click = earth.clone();
        let place_sig = click_place_on.clone();
        let count_sig = placed_count.clone();
        let status_sig = last_ray_status.clone();
        earth.on_click(move |ev| {
            if place_sig.untracked_get() || ev.modifiers.shift {
                ev.prevent_default_camera();
                if let Some(hit) = earth_click.raycast(ev.x, ev.y) {
                    earth_click.spawn_object(
                        EarthObject::new(
                            GeoPosition::terrain(hit.lat_deg, hit.lon_deg, 5.0),
                            EarthGeometry::beacon_pin(28.0, 7.5),
                        )
                        .with_material(EarthMaterial::standard(Color::rgb(56, 189, 248)))
                        .with_min_pixel_size(22.0),
                    );
                    let count = earth_click.object_count();
                    count_sig.set(count);
                    status_sig.set(Some(format!(
                        "Object #{count} · {:.4}°, {:.4}° · Surf {:.1}m (+5.0m Terrain)",
                        hit.lat_deg, hit.lon_deg, hit.altitude_m
                    )));
                }
            }
        });
    }

    let sun_demo_mode = Rc::new(RefCell::new(scene.initial_sun_mode));
    let sun_cycle_sim_s = Rc::new(RefCell::new(1_735_689_600.0f64));
    let active_preset = Signal::new(TileProviderPreset::ArcGisWorldImagery);
    let provider_menu_open = Signal::new(false);
    let provider_api_keys = Rc::new(RefCell::new(seed_provider_api_keys_from_env()));
    let api_key_rev = Signal::new(0u64);
    let api_key_clear_epoch = Signal::new(0u64);
    let temp_preset = Rc::new(RefCell::new(scene.initial_temp_preset));
    let wind_preset = Rc::new(RefCell::new(scene.initial_wind_preset));
    let ocean_preset = Rc::new(RefCell::new(scene.initial_ocean_preset));
    let ships_mode = Rc::new(RefCell::new(ShipsHudMode::High));
    let fps_readout = Rc::new(RefCell::new((60u32, 16.7f64)));
    let atmo_readout: Rc<RefCell<Option<String>>> = Rc::new(RefCell::new(None));
    let fetch_debug_on = Signal::new(true);
    let initial_fetch_snap = earth.fetch_debug_snapshot(8, 8);
    let initial_cam_snap = capture_camera_debug(&earth, initial_fetch_snap.terrain.visible_max_z);
    let fetch_debug_snap = Rc::new(RefCell::new(initial_fetch_snap));
    let camera_debug_snap = Rc::new(RefCell::new(initial_cam_snap));
    let fly_target_idx = Rc::new(RefCell::new(0usize));

    let hud = PreviewHudState {
        earth: earth.clone(),
        click_place_on,
        placed_count,
        last_ray_status,
        sun_demo_mode: Rc::clone(&sun_demo_mode),
        sun_cycle_sim_s: Rc::clone(&sun_cycle_sim_s),
        active_preset,
        provider_menu_open: provider_menu_open.clone(),
        provider_api_keys,
        api_key_rev,
        api_key_clear_epoch,
        temp_preset,
        wind_preset,
        ocean_preset,
        ships_mode,
        fps_readout: Rc::clone(&fps_readout),
        atmo_readout: Rc::clone(&atmo_readout),
        fetch_debug_on: fetch_debug_on.clone(),
        fetch_debug_snap: Rc::clone(&fetch_debug_snap),
        camera_debug_snap: Rc::clone(&camera_debug_snap),
        fly_target_idx,
    };
    let build_root = move || -> View { hud.build_root() };

    let config = WindowConfig {
        title: "Strata Earth".to_string(),
        width: 1440,
        height: 900,
        resizable: true,
        ..Default::default()
    };

    let earth_for_events = earth.clone();
    let fetch_debug_on_for_events = fetch_debug_on.clone();
    let provider_menu_open_for_events = provider_menu_open;
    let earth_for_frame = earth;
    let held_for_frame = Rc::clone(&held_zoom);
    let mode_for_frame = sun_demo_mode;
    let sim_for_frame = sun_cycle_sim_s;
    let fps_for_frame = fps_readout;
    let atmo_for_frame = atmo_readout;
    let fetch_debug_on_for_frame = fetch_debug_on;
    let fetch_debug_snap_for_frame = fetch_debug_snap;
    let camera_debug_snap_for_frame = camera_debug_snap;
    let mut fps_frames = 0u32;
    let mut fps_window_start = std::time::Instant::now();
    let mut atmo_refresh_start = std::time::Instant::now();
    let mut fetch_debug_refresh_start = std::time::Instant::now();
    let mut max_dt_ms = 0.0f64;
    let mut max_step_ms = 0.0f64;
    let mut was_flying = false;
    let mut was_local_25d = false;
    let perf_fps = std::env::var_os("STRATA_PERF_LOG").is_some();

    launch_with_frame(
        build_root,
        config,
        move |event, rt| {
            if let strata::platform::PlatformEvent::KeyDown {
                key: KeyCode::F3, ..
            } = event
            {
                fetch_debug_on_for_events.set(!fetch_debug_on_for_events.untracked_get());
                return true;
            }
            if let strata::platform::PlatformEvent::KeyDown {
                key: KeyCode::Escape,
                ..
            } = event
            {
                if provider_menu_open_for_events.untracked_get() {
                    provider_menu_open_for_events.set(false);
                    return true;
                }
            }
            if rt.active_focus.is_none() {
                earth_for_events.dispatch_platform_event(event);
            }
            false
        },
        None,
        move |info: AppFrameInfo, _rt: &mut AppRuntime| -> FrameOutcome {
            let t_s = std::time::Instant::now();
            let dt = info.dt.as_secs_f64();
            max_dt_ms = max_dt_ms.max(dt * 1000.0);
            fps_frames += 1;
            let mut hud_dirty = false;
            let elapsed_s = fps_window_start.elapsed().as_secs_f64();
            if elapsed_s >= 0.45 {
                let fps = ((fps_frames as f64) / elapsed_s).round().clamp(1.0, 999.0) as u32;
                let ms = (elapsed_s * 1000.0) / (fps_frames.max(1) as f64);
                if perf_fps {
                    eprintln!(
                        "[perf] fps={} avg={:.2}ms max_dt={:.2}ms max_step={:.2}ms frames={}",
                        fps, ms, max_dt_ms, max_step_ms, fps_frames
                    );
                }
                max_dt_ms = 0.0;
                max_step_ms = 0.0;
                let prev = *fps_for_frame.borrow();
                if prev.0 != fps || (prev.1 - ms).abs() >= 0.3 {
                    *fps_for_frame.borrow_mut() = (fps, ms);
                    hud_dirty = true;
                }
                fps_frames = 0;
                fps_window_start = std::time::Instant::now();
            }

            let held_now = *held_for_frame.borrow();
            if held_now.is_active() {
                held_now.step_earth(&earth_for_frame, dt);
            }

            if *mode_for_frame.borrow() == SunDemoMode::OrbitalCycle {
                *sim_for_frame.borrow_mut() += dt * 3_600.0;
                let sim_s = *sim_for_frame.borrow();
                earth_for_frame.with_state_mut(|st| {
                    st.viewport.set_sim_time_unix_s(sim_s);
                });
            }
            let outcome = earth_for_frame.step_frame(dt);
            let (now_flying, now_local_25d, precip_cfg, ocean_cfg, eye_alt_m) = earth_for_frame
                .with_state(|st| {
                    let inp = st.viewport.input();
                    (
                        st.orbit.is_flying(),
                        st.orbit.range_m < LOCAL_TRANSITION_RANGE_M,
                        inp.precipitation.clone(),
                        inp.ocean_waves.clone(),
                        inp.camera.altitude_m(),
                    )
                });
            let fly_edge = now_flying != was_flying;
            was_flying = now_flying;
            let view_edge = now_local_25d != was_local_25d;
            was_local_25d = now_local_25d;

            let weather_snap = earth_for_frame.last_weather_snapshot();
            let need_badge = precip_cfg.enabled
                || ocean_cfg.enabled
                || weather_snap.is_some_and(|w| w.precipitation_intensity > 0.02);
            if !need_badge {
                if atmo_for_frame.borrow().is_some() {
                    *atmo_for_frame.borrow_mut() = None;
                    hud_dirty = true;
                }
            } else if atmo_refresh_start.elapsed().as_secs_f64() >= 0.25 || view_edge {
                atmo_refresh_start = std::time::Instant::now();
                let next_msg = format_atmo_status(
                    &precip_cfg,
                    &ocean_cfg,
                    eye_alt_m,
                    earth_for_frame.last_atmosphere_sample(),
                    weather_snap,
                );
                if *atmo_for_frame.borrow() != next_msg {
                    *atmo_for_frame.borrow_mut() = next_msg;
                    hud_dirty = true;
                }
            }

            if fetch_debug_on_for_frame.untracked_get()
                && fetch_debug_refresh_start.elapsed().as_secs_f64() >= 0.08
            {
                fetch_debug_refresh_start = std::time::Instant::now();
                let next_snap = earth_for_frame.fetch_debug_snapshot(8, 8);
                let next_cam =
                    capture_camera_debug(&earth_for_frame, next_snap.terrain.visible_max_z);
                let mut cur_snap = fetch_debug_snap_for_frame.borrow_mut();
                let mut cur_cam = camera_debug_snap_for_frame.borrow_mut();
                let f_changed = fetch_debug_changed(&cur_snap, &next_snap);
                let c_changed = camera_debug_changed(&cur_cam, &next_cam);
                if f_changed {
                    *cur_snap = next_snap;
                }
                if c_changed {
                    *cur_cam = next_cam;
                }
                if f_changed || c_changed {
                    hud_dirty = true;
                }
            }

            max_step_ms = max_step_ms.max(t_s.elapsed().as_secs_f64() * 1000.0);
            if hud_dirty || fly_edge || view_edge {
                FrameOutcome::Dirty
            } else {
                outcome
            }
        },
    )
}
