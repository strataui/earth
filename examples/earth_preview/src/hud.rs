use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use strata::prelude::*;
use strata_earth::{
    EarthFetchDebugSnapshot, EarthQualityPreset, EarthView, EarthViewMode, PrecipitationMode,
    ShipModelQuality, ShipsPlugin, TileProviderPreset, LOCAL_TRANSITION_RANGE_M,
};

use crate::assets::ShipsHudMode;
use crate::debug_panel::{render_fetch_debug_panel, CameraDebugSnapshot};
use crate::presets::{apply_sun_demo_mode, OceanPreset, SunDemoMode, TempPreset, WindPreset};
use crate::providers::{control_btn, render_api_key_bar, render_provider_dropdown_menu};

pub(crate) const FLY_LANDMARKS: &[(&str, f64, f64)] = &[
    ("Alps", 46.5775, 7.9850),
    ("Big Sur", 36.2704, -121.8081),
    ("Tokyo", 35.6762, 139.6503),
    ("Paris", 48.8584, 2.2945),
    ("Rio", -22.9519, -43.2105),
    ("Istanbul", 41.0082, 28.9784),
];

#[derive(Clone)]
pub(crate) struct PreviewHudState {
    pub(crate) earth: EarthView,
    pub(crate) click_place_on: Signal<bool>,
    pub(crate) placed_count: Signal<usize>,
    pub(crate) last_ray_status: Signal<Option<String>>,
    pub(crate) sun_demo_mode: Rc<RefCell<SunDemoMode>>,
    pub(crate) sun_cycle_sim_s: Rc<RefCell<f64>>,
    pub(crate) active_preset: Signal<TileProviderPreset>,
    pub(crate) provider_menu_open: Signal<bool>,
    pub(crate) provider_api_keys: Rc<RefCell<HashMap<TileProviderPreset, String>>>,
    pub(crate) api_key_rev: Signal<u64>,
    pub(crate) api_key_clear_epoch: Signal<u64>,
    pub(crate) temp_preset: Rc<RefCell<TempPreset>>,
    pub(crate) wind_preset: Rc<RefCell<WindPreset>>,
    pub(crate) ocean_preset: Rc<RefCell<OceanPreset>>,
    pub(crate) ships_mode: Rc<RefCell<ShipsHudMode>>,
    pub(crate) fps_readout: Rc<RefCell<(u32, f64)>>,
    pub(crate) atmo_readout: Rc<RefCell<Option<String>>>,
    pub(crate) fetch_debug_on: Signal<bool>,
    pub(crate) fetch_debug_snap: Rc<RefCell<EarthFetchDebugSnapshot>>,
    pub(crate) camera_debug_snap: Rc<RefCell<CameraDebugSnapshot>>,
    pub(crate) fly_target_idx: Rc<RefCell<usize>>,
}

impl PreviewHudState {
    pub(crate) fn build_root(&self) -> View {
        let earth_for_view = self.earth.clone();
        let click_place_on = self.click_place_on.clone();
        let placed_count = self.placed_count.clone();
        let last_ray_status = self.last_ray_status.clone();
        let mode_for_view = Rc::clone(&self.sun_demo_mode);
        let sim_for_view = Rc::clone(&self.sun_cycle_sim_s);
        let preset_for_view = self.active_preset.clone();
        let provider_menu_open_for_view = self.provider_menu_open.clone();
        let provider_api_keys_for_view = Rc::clone(&self.provider_api_keys);
        let api_key_rev_for_view = self.api_key_rev.clone();
        let api_key_clear_epoch_for_view = self.api_key_clear_epoch.clone();
        let temp_for_view = Rc::clone(&self.temp_preset);
        let wind_for_view = Rc::clone(&self.wind_preset);
        let ocean_for_view = Rc::clone(&self.ocean_preset);
        let ships_for_view = Rc::clone(&self.ships_mode);
        let fps_for_view = Rc::clone(&self.fps_readout);
        let atmo_for_view = Rc::clone(&self.atmo_readout);
        let fetch_debug_on_for_view = self.fetch_debug_on.clone();
        let fetch_debug_snap_for_view = Rc::clone(&self.fetch_debug_snap);
        let camera_debug_snap_for_view = Rc::clone(&self.camera_debug_snap);
        let fly_idx_for_view = Rc::clone(&self.fly_target_idx);

        let (
            is_2d,
            at_local_25d,
            is_flying,
            sp,
            la,
            elev_on,
            labels_on,
            w,
            precip,
            idle_hi_res_on,
            tile_crossfade_on,
            cur_quality,
            ocean_cfg_live,
        ) = earth_for_view.with_state(|st| {
            let inp = st.viewport.input();
            (
                st.viewport.view_mode() == EarthViewMode::Mode2D,
                st.orbit.range_m < LOCAL_TRANSITION_RANGE_M,
                st.orbit.is_flying(),
                inp.space.clone(),
                inp.local_atmosphere.clone(),
                inp.elevation_enabled,
                inp.layers.labels,
                inp.weather.clone(),
                inp.precipitation.clone(),
                inp.idle_high_res.enabled,
                inp.tile_crossfade_enabled,
                st.viewport.quality_preset(),
                inp.ocean_waves.clone(),
            )
        });
        let cur_place_on = click_place_on.get();
        let cur_placed_count = placed_count.get();
        let cur_ray_status = last_ray_status.get();
        let cur_sun_mode = *mode_for_view.borrow();
        let cur_preset = preset_for_view.get();
        let cur_provider_menu_open = provider_menu_open_for_view.get();
        let cur_temp_preset = *temp_for_view.borrow();
        let cur_wind_preset = *wind_for_view.borrow();
        let cur_ocean_preset = if !ocean_cfg_live.enabled {
            OceanPreset::Off
        } else if ocean_cfg_live.coastal_shoaling {
            OceanPreset::CoastalSurf
        } else {
            OceanPreset::OpenSea
        };
        *ocean_for_view.borrow_mut() = cur_ocean_preset;
        let (cur_fps, cur_ms) = *fps_for_view.borrow();
        let cur_atmo_status = atmo_for_view.borrow().clone();
        let next_landmark = FLY_LANDMARKS[*fly_idx_for_view.borrow() % FLY_LANDMARKS.len()];

        let e_qual = earth_for_view.clone();
        let btn_quality = control_btn(
            format!("Quality: {}", cur_quality.label()),
            cur_quality == EarthQualityPreset::Ultra || cur_quality == EarthQualityPreset::Custom,
            move |_| {
                let next = e_qual.quality_preset().next_canonical();
                e_qual.set_quality_preset(next);
            },
        );

        let e1 = earth_for_view.clone();
        let btn_mode = control_btn(
            if is_2d { "Mode: 2D" } else { "Mode: 3D" }.to_string(),
            is_2d,
            move |_| {
                e1.with_state_mut(|st| {
                    let next = match st.viewport.view_mode() {
                        EarthViewMode::Mode3D => EarthViewMode::Mode2D,
                        EarthViewMode::Mode2D => EarthViewMode::Mode3D,
                    };
                    st.set_view_mode(next);
                });
            },
        );

        let e2 = earth_for_view.clone();
        let btn_view = control_btn(
            if at_local_25d {
                "View: 2.5D"
            } else {
                "View: Space"
            }
            .to_string(),
            at_local_25d,
            move |_| {
                e2.with_state_mut(|st| {
                    if st.orbit.range_m < LOCAL_TRANSITION_RANGE_M {
                        st.jump_to(26.0, 16.0, 13_500_000.0, 0.0, 0.0);
                    } else {
                        if st.viewport.view_mode() == EarthViewMode::Mode2D {
                            st.viewport.set_view_mode(EarthViewMode::Mode3D);
                            st.orbit.set_is_2d_hint(false);
                        }
                        st.jump_to(37.8199, -122.4980, 2_800.0, 28.0, 66.0);
                    }
                });
            },
        );

        let e_fly = earth_for_view.clone();
        let idx_fly = Rc::clone(&fly_idx_for_view);
        let btn_fly = control_btn(
            format!("Fly To: {}", next_landmark.0),
            is_flying,
            move |_| {
                let idx = *idx_fly.borrow() % FLY_LANDMARKS.len();
                let (_, lat, lon) = FLY_LANDMARKS[idx];
                *idx_fly.borrow_mut() = (idx + 1) % FLY_LANDMARKS.len();
                e_fly.fly_to(lat, lon, None);
            },
        );

        let e_loc = earth_for_view.clone();
        let loc_active = earth_for_view.last_host_location().is_some();
        let btn_locate = control_btn("Locate Me".to_string(), loc_active, move |_| {
            e_loc.fly_to_host_location_async(Some(18_000.0), true);
        });

        let place_toggle_sig = click_place_on.clone();
        let btn_place = control_btn(
            if cur_place_on {
                "Click Place: On (+5m)"
            } else {
                "Click Place: Off"
            }
            .to_string(),
            cur_place_on,
            move |_| {
                place_toggle_sig.set(!place_toggle_sig.untracked_get());
            },
        );

        let e_clear = earth_for_view.clone();
        let clear_count_sig = placed_count.clone();
        let clear_status_sig = last_ray_status.clone();
        let btn_clear = if cur_placed_count > 0 {
            control_btn(format!("Clear ({cur_placed_count})"), false, move |_| {
                e_clear.clear_objects();
                clear_count_sig.set(0);
                clear_status_sig.set(None);
            })
        } else {
            View::new(strata_dom::NodeBlueprint::fragment(Vec::new()))
        };

        let e_sky25 = earth_for_view.clone();
        let btn_sky_25d = control_btn(
            if la.realistic_sky {
                "2.5D Sky: Real"
            } else {
                "2.5D Sky: Flat"
            }
            .to_string(),
            la.realistic_sky,
            move |_| {
                let mut next_la = e_sky25.local_atmosphere_config();
                let next_on = !next_la.realistic_sky;
                next_la.realistic_sky = next_on;
                next_la.night_stars_sync = next_on;
                next_la.terrain_lighting = next_on;
                e_sky25.set_local_atmosphere_config(next_la);
            },
        );

        let e_shd = earth_for_view.clone();
        let btn_shadows = control_btn(
            if la.terrain_shadows {
                "Shadows: On"
            } else {
                "Shadows: Off"
            }
            .to_string(),
            la.terrain_shadows,
            move |_| {
                let mut next_la = e_shd.local_atmosphere_config();
                next_la.terrain_shadows = !next_la.terrain_shadows;
                if next_la.terrain_shadows {
                    next_la.terrain_lighting = true;
                }
                e_shd.set_local_atmosphere_config(next_la);
            },
        );

        let e3 = earth_for_view.clone();
        let btn_sun_lit = control_btn(
            if sp.day_night_lighting {
                "Sun Light: On"
            } else {
                "Sun Light: Unified"
            }
            .to_string(),
            sp.day_night_lighting,
            move |_| {
                e3.with_state_mut(|st| {
                    let mut sp = st.viewport.space_config().clone();
                    sp.day_night_lighting = !sp.day_night_lighting;
                    st.viewport.set_space_config(sp);
                    st.notify_ui_changed();
                });
            },
        );

        let e4 = earth_for_view.clone();
        let btn_city = control_btn("City Lights".to_string(), sp.city_lights, move |_| {
            e4.with_state_mut(|st| {
                let mut sp = st.viewport.space_config().clone();
                sp.city_lights = !sp.city_lights;
                st.viewport.set_space_config(sp);
                st.notify_ui_changed();
            });
        });

        let e5 = earth_for_view.clone();
        let m5 = Rc::clone(&mode_for_view);
        let s5 = Rc::clone(&sim_for_view);
        let btn_sun_mode = control_btn(
            cur_sun_mode.label().to_string(),
            cur_sun_mode != SunDemoMode::SystemClock,
            move |_| {
                let next = m5.borrow().next();
                *m5.borrow_mut() = next;
                let sim_s = *s5.borrow();
                e5.with_state_mut(|st| {
                    let lat = st.orbit.lat_deg;
                    let lon = st.orbit.lon_deg;
                    let hdg = st.orbit.heading_deg;
                    let mut sp = st.viewport.space_config().clone();
                    apply_sun_demo_mode(next, sim_s, lat, lon, hdg, &mut sp);
                    if next == SunDemoMode::OrbitalCycle {
                        st.viewport.set_sim_time_unix_s(sim_s);
                    }
                    st.viewport.set_space_config(sp);
                    st.notify_ui_changed();
                });
            },
        );

        let e6 = earth_for_view.clone();
        let btn_stars = control_btn("Stars/Moon".to_string(), sp.stars_visible, move |_| {
            e6.with_state_mut(|st| {
                let mut sp = st.viewport.space_config().clone();
                sp.stars_visible = !sp.stars_visible;
                sp.sun_visible = sp.stars_visible;
                sp.moon_visible = sp.stars_visible;
                st.viewport.set_space_config(sp);
                st.notify_ui_changed();
            });
        });

        let e7 = earth_for_view.clone();
        let btn_survey = control_btn(
            format!("Sky: {}", sp.skybox_survey.display_label()),
            sp.stars_visible,
            move |_| {
                e7.with_state_mut(|st| {
                    let mut sp = st.viewport.space_config().clone();
                    sp.skybox_survey = sp.skybox_survey.next();
                    st.viewport.set_space_config(sp);
                    st.notify_ui_changed();
                });
            },
        );

        let e8 = earth_for_view.clone();
        let btn_sky_res = control_btn(
            format!("Res: {}", sp.skybox_quality.short_label()),
            sp.stars_visible,
            move |_| {
                e8.with_state_mut(|st| {
                    let mut sp = st.viewport.space_config().clone();
                    sp.skybox_quality = sp.skybox_quality.next();
                    st.viewport.set_space_config(sp);
                    st.notify_ui_changed();
                });
            },
        );

        let e9 = earth_for_view.clone();
        let btn_sats = control_btn("Satellites".to_string(), sp.satellites_visible, move |_| {
            e9.with_state_mut(|st| {
                let mut sp = st.viewport.space_config().clone();
                sp.satellites_visible = !sp.satellites_visible;
                sp.satellite_orbits_visible = sp.satellites_visible;
                st.viewport.set_space_config(sp);
                st.notify_ui_changed();
            });
        });

        let e10 = earth_for_view.clone();
        let btn_elev = control_btn("Heightmap".to_string(), elev_on, move |_| {
            let next = !e10.elevation_enabled();
            e10.set_elevation_enabled(next);
            e10.with_state(|st| st.notify_ui_changed());
        });

        let e11 = earth_for_view.clone();
        let btn_labels = control_btn("Labels".to_string(), labels_on, move |_| {
            e11.with_state_mut(|st| {
                let next = !st.viewport.labels_enabled();
                st.viewport.set_labels_enabled(next);
                st.notify_ui_changed();
            });
        });

        let e12 = earth_for_view.clone();
        let btn_gcloud = control_btn("Clouds".to_string(), w.global_cloud_map, move |_| {
            e12.with_state_mut(|st| {
                let mut w = st.viewport.weather_config().clone();
                w.global_cloud_map = !w.global_cloud_map;
                st.viewport.set_weather_config(w);
                st.notify_ui_changed();
            });
        });

        let e13 = earth_for_view.clone();
        let btn_cloud_res = control_btn(
            format!("Clouds: {}", w.cloud_resolution.short_label()),
            w.global_cloud_map,
            move |_| {
                e13.with_state_mut(|st| {
                    let mut w = st.viewport.weather_config().clone();
                    w.cloud_resolution = w.cloud_resolution.next();
                    st.viewport.set_weather_config(w);
                    st.notify_ui_changed();
                });
            },
        );

        let e14 = earth_for_view.clone();
        let tp14 = Rc::clone(&temp_for_view);
        let precip_label = if !precip.enabled {
            "Precip: Off"
        } else {
            match &precip.mode {
                PrecipitationMode::Physical => "Precip: Auto",
                PrecipitationMode::Rain => "Precip: Rain",
                PrecipitationMode::Snow => "Precip: Snow",
                PrecipitationMode::CustomLayers(_) => "Precip: Custom",
            }
        };
        let btn_precip = control_btn(precip_label.to_string(), precip.enabled, move |_| {
            let mut cfg = e14.precipitation_config();
            let mut base = e14.base_weather_config();
            if !cfg.enabled {
                cfg.enabled = true;
                cfg.mode = PrecipitationMode::Physical;
                tp14.borrow().apply_to(&mut cfg, &mut base);
                base.precipitation_intensity = cfg.intensity;
            } else {
                match cfg.mode {
                    PrecipitationMode::Physical => {
                        cfg.mode = PrecipitationMode::Rain;
                        base.precipitation_intensity = cfg.intensity;
                    }
                    PrecipitationMode::Rain => {
                        cfg.mode = PrecipitationMode::Snow;
                        base.precipitation_intensity = cfg.intensity;
                    }
                    PrecipitationMode::Snow | PrecipitationMode::CustomLayers(_) => {
                        cfg.enabled = false;
                        cfg.mode = PrecipitationMode::Physical;
                        base.precipitation_intensity = 0.0;
                    }
                }
            }
            e14.set_base_weather_config(base);
            e14.set_precipitation_config(cfg);
        });

        let e15 = earth_for_view.clone();
        let tp15 = Rc::clone(&temp_for_view);
        let btn_temp = control_btn(
            cur_temp_preset.label().to_string(),
            precip.enabled && matches!(precip.mode, PrecipitationMode::Physical),
            move |_| {
                let next = tp15.borrow().next();
                *tp15.borrow_mut() = next;
                let mut cfg = e15.precipitation_config();
                let mut base = e15.base_weather_config();
                next.apply_to(&mut cfg, &mut base);
                e15.set_base_weather_config(base);
                e15.set_precipitation_config(cfg);
            },
        );

        let e_wind = earth_for_view.clone();
        let wp_btn = Rc::clone(&wind_for_view);
        let btn_wind = control_btn(
            cur_wind_preset.label().to_string(),
            cur_wind_preset != WindPreset::BreezeEast,
            move |_| {
                let next = wp_btn.borrow().next();
                *wp_btn.borrow_mut() = next;
                let wv = next.vector();
                let mut base = e_wind.base_weather_config();
                base.enabled = true;
                base.wind = wv;
                base.use_live_api = next == WindPreset::LiveApi;
                e_wind.set_base_weather_config(base);

                let cfg = e_wind
                    .precipitation_config()
                    .with_wind_angle(wv.speed_mps, wv.angle_deg);
                e_wind.set_precipitation_config(cfg);

                let ocfg = e_wind
                    .ocean_waves_config()
                    .with_wind(wv.speed_mps, wv.angle_deg);
                e_wind.set_ocean_waves_config(ocfg);
            },
        );

        let menu_open_btn = provider_menu_open_for_view.clone();
        let chevron = if cur_provider_menu_open { "▴" } else { "▾" };
        let btn_provider = control_btn(
            format!("Map: {} {chevron}", cur_preset.display_name()),
            cur_provider_menu_open || cur_preset != TileProviderPreset::ArcGisWorldImagery,
            move |ev| {
                ev.stop_propagation();
                menu_open_btn.set(!menu_open_btn.untracked_get());
            },
        );

        let e17 = earth_for_view.clone();
        let op17 = Rc::clone(&ocean_for_view);
        let btn_ocean = control_btn(
            cur_ocean_preset.label().to_string(),
            cur_ocean_preset != OceanPreset::Off,
            move |_| {
                let next = op17.borrow().next();
                *op17.borrow_mut() = next;
                let mut ocfg = e17.ocean_waves_config();
                match next {
                    OceanPreset::Off => {
                        ocfg.enabled = false;
                        ocfg.coastal_shoaling = false;
                    }
                    OceanPreset::OpenSea => {
                        ocfg.enabled = true;
                        ocfg.coastal_shoaling = false;
                    }
                    OceanPreset::CoastalSurf => {
                        ocfg.enabled = true;
                        ocfg.coastal_shoaling = true;
                    }
                }
                e17.set_ocean_waves_config(ocfg);
            },
        );

        let cur_ships_mode = *ships_for_view.borrow();
        let e_ships = earth_for_view.clone();
        let sm_btn = Rc::clone(&ships_for_view);
        let btn_ships = control_btn(
            cur_ships_mode.label().to_string(),
            cur_ships_mode != ShipsHudMode::Off,
            move |_| {
                let next = sm_btn.borrow().next();
                *sm_btn.borrow_mut() = next;
                match next {
                    ShipsHudMode::High => {
                        let _ = e_ships.plugins().with_plugin_mut::<ShipsPlugin, _>(
                            ShipsPlugin::ID,
                            |p| {
                                p.set_quality(ShipModelQuality::High);
                            },
                        );
                        e_ships.set_plugin_enabled(ShipsPlugin::ID, true);
                    }
                    ShipsHudMode::Low => {
                        let _ = e_ships.plugins().with_plugin_mut::<ShipsPlugin, _>(
                            ShipsPlugin::ID,
                            |p| {
                                p.set_quality(ShipModelQuality::Low);
                            },
                        );
                        e_ships.set_plugin_enabled(ShipsPlugin::ID, true);
                    }
                    ShipsHudMode::Off => {
                        e_ships.set_plugin_enabled(ShipsPlugin::ID, false);
                    }
                }
            },
        );

        let e_idle = earth_for_view.clone();
        let btn_idle_hires = control_btn(
            if idle_hi_res_on {
                "Idle Hi-Res: On"
            } else {
                "Idle Hi-Res: Off"
            }
            .to_string(),
            idle_hi_res_on,
            move |_| {
                let cur = e_idle.idle_high_res_config().enabled;
                e_idle.set_idle_high_res_enabled(!cur);
            },
        );

        let e_xf = earth_for_view.clone();
        let btn_crossfade = control_btn(
            if tile_crossfade_on {
                "Crossfade: On"
            } else {
                "Crossfade: Off"
            }
            .to_string(),
            tile_crossfade_on,
            move |_| {
                let cur = e_xf.tile_crossfade_enabled();
                e_xf.set_tile_crossfade_enabled(!cur);
            },
        );

        let cur_fetch_debug_on = fetch_debug_on_for_view.get();
        let fdbg_btn_sig = fetch_debug_on_for_view.clone();
        let btn_fetch_debug = control_btn(
            if cur_fetch_debug_on {
                "Debug HUD: On"
            } else {
                "Debug HUD: Off"
            }
            .to_string(),
            cur_fetch_debug_on,
            move |_| {
                fdbg_btn_sig.set(!fdbg_btn_sig.untracked_get());
            },
        );

        let fps_text = format!("{cur_fps} FPS · {cur_ms:.1} ms");
        let has_atmo_badge = cur_atmo_status.is_some();
        let atmo_badge = match cur_atmo_status {
            Some(msg) => rsx! {
                <div
                    data-earth-atmo-status="true"
                    class="absolute top-12 left-3 z-20 px-3 py-1.5 rounded-xl bg-neutral-950/85 border border-cyan-500/35 text-cyan-200 text-[11px] font-mono select-none pointer-events-none"
                >
                    <span>{msg}</span>
                </div>
            },
            None => View::new(strata_dom::NodeBlueprint::fragment(Vec::new())),
        };
        let fetch_debug_panel = if cur_fetch_debug_on {
            render_fetch_debug_panel(
                &camera_debug_snap_for_view.borrow(),
                &fetch_debug_snap_for_view.borrow(),
                has_atmo_badge,
            )
        } else {
            View::new(strata_dom::NodeBlueprint::fragment(Vec::new()))
        };
        let status_badge = match cur_ray_status {
            Some(msg) => rsx! {
                <div
                    data-earth-ray-status="true"
                    class="absolute bottom-3 left-3 z-20 px-3 py-1.5 rounded-xl bg-neutral-950/85 border border-sky-500/40 text-sky-300 text-[11px] font-mono select-none pointer-events-none"
                >
                    <span>{msg}</span>
                </div>
            },
            None => View::new(strata_dom::NodeBlueprint::fragment(Vec::new())),
        };

        let api_key_bar = render_api_key_bar(
            cur_preset,
            &earth_for_view,
            &preset_for_view,
            &provider_api_keys_for_view,
            &api_key_rev_for_view,
            &api_key_clear_epoch_for_view,
        );
        let provider_dropdown = if cur_provider_menu_open {
            render_provider_dropdown_menu(
                cur_preset,
                &earth_for_view,
                &preset_for_view,
                &provider_menu_open_for_view,
                &provider_api_keys_for_view,
            )
        } else {
            View::new(strata_dom::NodeBlueprint::fragment(Vec::new()))
        };
        let dismiss_menu_on_globe = provider_menu_open_for_view.clone();

        rsx! {
            <div
                class="relative w-full h-full bg-black overflow-hidden"
                onmousedown={move |_| {
                    if dismiss_menu_on_globe.untracked_get() {
                        dismiss_menu_on_globe.set(false);
                    }
                }}
            >
                {earth_for_view.view()}
                <div
                    data-earth-fps="true"
                    class="absolute top-3 left-3 z-20 flex items-center gap-2 px-3 py-1.5 rounded-xl bg-neutral-950/85 border border-neutral-800/85 text-emerald-400 text-[11px] font-mono font-semibold select-none pointer-events-none"
                >
                    <span>{fps_text}</span>
                </div>
                {atmo_badge}
                {fetch_debug_panel}
                {status_badge}
                <div class="absolute top-3 right-3 z-20 flex flex-col items-end gap-1.5 max-w-[540px]">
                    <div
                        data-earth-controls="true"
                        class="w-full flex flex-wrap justify-end gap-1.5 p-2 rounded-xl bg-neutral-950/85 border border-neutral-800/85"
                        onmousedown={|ev: strata_dom::Event| ev.stop_propagation()}
                    >
                        {btn_quality}
                        {btn_mode}
                        {btn_provider}
                        {btn_view}
                        {btn_fly}
                        {btn_locate}
                        {btn_place}
                        {btn_clear}
                        {btn_sky_25d}
                        {btn_shadows}
                        {btn_sun_mode}
                        {btn_ocean}
                        {btn_ships}
                        {btn_precip}
                        {btn_temp}
                        {btn_wind}
                        {btn_sun_lit}
                        {btn_city}
                        {btn_stars}
                        {btn_survey}
                        {btn_sky_res}
                        {btn_sats}
                        {btn_elev}
                        {btn_idle_hires}
                        {btn_crossfade}
                        {btn_labels}
                        {btn_gcloud}
                        {btn_cloud_res}
                        {btn_fetch_debug}
                        {api_key_bar}
                    </div>
                    {provider_dropdown}
                </div>
            </div>
        }
    }
}
