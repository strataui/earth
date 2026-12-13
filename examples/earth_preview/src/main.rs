// Interactive Earth preview embedding `strata_earth::EarthView` alongside floating
// top-right Strata HUD controls, external keybind handling, realistic 2.5D atmosphere,
// unified weather API controls, GPU ocean waves/coastal surf, and live raycast 3D placement.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use strata::platform::KeyCode;
use strata::prelude::*;
use strata::WindowConfig;
use strata::{launch_with_frame, AppFrameInfo, FrameOutcome};
use strata_earth::{
    ecef_to_geodetic, AtmosphereSample, BaseWeatherConfig, Color, EarthDefaultTileSource,
    EarthFetchDebugSnapshot, EarthGeometry, EarthInput, EarthMaterial, EarthObject,
    EarthOrbitController, EarthQualityPreset, EarthView, EarthViewMode, GeoPosition,
    LocalAtmosphereConfig, LocalFrame, OceanWavesConfig, PrecipitationConfig, PrecipitationMode,
    ShipModelAsset, ShipModelQuality, ShipsConfig, ShipsPlugin, SpaceEnvironmentConfig,
    SunDirectionMode, TileFetchKind, TileFetchOutcome, TileProviderConfig, TileProviderPreset,
    WeatherConfig, WeatherSnapshot, WindVector, LOCAL_TRANSITION_RANGE_M,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ShipsHudMode {
    High,
    Low,
    Off,
}

impl ShipsHudMode {
    fn next(self) -> Self {
        match self {
            Self::High => Self::Low,
            Self::Low => Self::Off,
            Self::Off => Self::High,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::High => "Ships: High",
            Self::Low => "Ships: Low",
            Self::Off => "Ships: Off",
        }
    }
}

fn build_example_ship_models() -> Vec<ShipModelAsset> {
    vec![
        ShipModelAsset::coastal_preset(
            "sailboat",
            include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/assets/ships/high/sailboat.glb"
            ))
            .as_slice(),
        )
        .with_low_res_glb_bytes(
            include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/assets/ships/low/sailboat.glb"
            ))
            .as_slice(),
        )
        .with_target_length_m(16.0)
        .with_waterline_y_norm(0.141)
        .with_speed_range_mps(1.1, 1.9)
        .with_land_fade_band(250.0, 450.0)
        .with_spawn_weight(1.4),
        ShipModelAsset::coastal_preset(
            "yacht",
            include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/assets/ships/high/yacht.glb"
            ))
            .as_slice(),
        )
        .with_low_res_glb_bytes(
            include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/assets/ships/low/yacht.glb"
            ))
            .as_slice(),
        )
        .with_target_length_m(40.0)
        .with_waterline_y_norm(0.065)
        .with_speed_range_mps(1.4, 2.3)
        .with_land_fade_band(280.0, 480.0)
        .with_spawn_weight(1.1),
        ShipModelAsset::coastal_preset(
            "yacht_i",
            include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/assets/ships/high/yacht_i.glb"
            ))
            .as_slice(),
        )
        .with_low_res_glb_bytes(
            include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/assets/ships/low/yacht_i.glb"
            ))
            .as_slice(),
        )
        .with_target_length_m(22.0)
        .with_waterline_y_norm(0.022)
        .with_speed_range_mps(1.6, 2.6)
        .with_land_fade_band(300.0, 520.0)
        .with_spawn_weight(0.9),
        ShipModelAsset::open_sea_preset(
            "cargo_ship",
            include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/assets/ships/high/cargo_ship.glb"
            ))
            .as_slice(),
        )
        .with_low_res_glb_bytes(
            include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/assets/ships/low/cargo_ship.glb"
            ))
            .as_slice(),
        )
        .with_target_length_m(127.0)
        .with_waterline_y_norm(0.049)
        .with_speed_range_mps(2.0, 3.1)
        .with_land_fade_band(900.0, 1_700.0)
        .with_max_global_land_mask(0.25)
        .with_spawn_weight(1.2),
        ShipModelAsset::open_sea_preset(
            "container_ship",
            include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/assets/ships/high/container_ship.glb"
            ))
            .as_slice(),
        )
        .with_low_res_glb_bytes(
            include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/assets/ships/low/container_ship.glb"
            ))
            .as_slice(),
        )
        .with_target_length_m(260.0)
        .with_waterline_y_norm(0.036)
        .with_speed_range_mps(2.2, 3.5)
        .with_land_fade_band(1_400.0, 2_200.0)
        .with_max_global_land_mask(0.25)
        .with_spawn_weight(1.0),
    ]
}

fn resolve_initial_quality_preset() -> EarthQualityPreset {
    std::env::var("STRATA_EARTH_QUALITY")
        .ok()
        .and_then(|v| EarthQualityPreset::from_str_loose(&v))
        .filter(|&p| p != EarthQualityPreset::Custom)
        .unwrap_or(EarthQualityPreset::High)
}

/// Example-local continuous exponential zoom rate (natural-log range units per second) for `K` / `L`.
const PREVIEW_KEY_ZOOM_LN_PER_SEC: f64 = 1.95;

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
struct PreviewHeldZoom {
    zoom_in: bool,
    zoom_out: bool,
    fast: bool,
}

impl PreviewHeldZoom {
    #[inline]
    fn is_active(self) -> bool {
        self.zoom_in != self.zoom_out
    }

    #[inline]
    fn step_earth(self, earth: &EarthView, dt_s: f64) {
        let dir = (self.zoom_out as i32 - self.zoom_in as i32) as f64;
        if dir != 0.0 && dt_s > 0.0 {
            let rate = if self.fast {
                PREVIEW_KEY_ZOOM_LN_PER_SEC * 1.6
            } else {
                PREVIEW_KEY_ZOOM_LN_PER_SEC
            };
            earth.zoom_by_ln(dir * rate * dt_s.clamp(0.0, 0.1));
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SunDemoMode {
    SystemClock,
    LocalNoon,
    GoldenSunset,
    StarryNight,
    OrbitalCycle,
}

impl SunDemoMode {
    fn next(self) -> Self {
        match self {
            Self::SystemClock => Self::LocalNoon,
            Self::LocalNoon => Self::GoldenSunset,
            Self::GoldenSunset => Self::StarryNight,
            Self::StarryNight => Self::OrbitalCycle,
            Self::OrbitalCycle => Self::SystemClock,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::SystemClock => "Sun: OS Clock",
            Self::LocalNoon => "Sun: Noon",
            Self::GoldenSunset => "Sun: Sunset",
            Self::StarryNight => "Sun: Night",
            Self::OrbitalCycle => "Sun: Cycle",
        }
    }
}

fn dir_from_local_az_el(lat_deg: f64, lon_deg: f64, az_deg: f64, el_deg: f64) -> [f32; 3] {
    let f = LocalFrame::at(lat_deg, lon_deg);
    let el = el_deg.to_radians();
    let az = az_deg.to_radians();
    let cos_el = el.cos();
    let v = f
        .east
        .scale(cos_el * az.sin())
        .add(f.north.scale(cos_el * az.cos()))
        .add(f.up.scale(el.sin()))
        .normalize();
    [v.x as f32, v.y as f32, v.z as f32]
}

fn apply_sun_demo_mode(
    mode: SunDemoMode,
    sim_s: f64,
    lat_deg: f64,
    lon_deg: f64,
    heading_deg: f64,
    sp: &mut SpaceEnvironmentConfig,
) {
    match mode {
        SunDemoMode::SystemClock => {
            sp.sun_direction = SunDirectionMode::SystemClock;
            sp.custom_moon_dir = None;
        }
        SunDemoMode::LocalNoon => {
            sp.sun_direction = SunDirectionMode::CustomEcef(dir_from_local_az_el(
                lat_deg,
                lon_deg,
                heading_deg + 115.0,
                50.0,
            ));
            sp.custom_moon_dir = None;
        }
        SunDemoMode::GoldenSunset => {
            // Places low golden Sun +8.5° above horizon slightly ahead-left of camera view for an
            // unobstructed visible Sun disc, Mie aureole, long mountain shadows, and golden ocean glitter!
            sp.sun_direction = SunDirectionMode::CustomEcef(dir_from_local_az_el(
                lat_deg,
                lon_deg,
                heading_deg - 14.0,
                8.5,
            ));
            sp.custom_moon_dir = None;
        }
        SunDemoMode::StarryNight => {
            // Places Sun -28° below local horizon and Moon +8.0° ahead-left for 2.5D stars + moonlight!
            sp.sun_direction = SunDirectionMode::CustomEcef(dir_from_local_az_el(
                lat_deg,
                lon_deg,
                heading_deg + 180.0,
                -28.0,
            ));
            sp.custom_moon_dir = Some(dir_from_local_az_el(
                lat_deg,
                lon_deg,
                heading_deg - 14.0,
                8.0,
            ));
        }
        SunDemoMode::OrbitalCycle => {
            let _ = sim_s;
            sp.sun_direction = SunDirectionMode::SimulationTime;
            sp.custom_moon_dir = None;
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TempPreset {
    Warm12C,
    Cool2C,
    FreezeNeg6C,
    LiveOpenMeteo,
}

impl TempPreset {
    fn next(self) -> Self {
        match self {
            Self::Warm12C => Self::Cool2C,
            Self::Cool2C => Self::FreezeNeg6C,
            Self::FreezeNeg6C => Self::LiveOpenMeteo,
            Self::LiveOpenMeteo => Self::Warm12C,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Warm12C => "Temp: +12°C",
            Self::Cool2C => "Temp: +2°C",
            Self::FreezeNeg6C => "Temp: -6°C",
            Self::LiveOpenMeteo => "Temp: Live",
        }
    }

    fn apply_to(self, precip: &mut PrecipitationConfig, base: &mut BaseWeatherConfig) {
        match self {
            Self::Warm12C => {
                precip.use_live_temperature = false;
                precip.atmosphere.base_temp_c = 12.0;
                base.use_live_api = false;
                base.atmosphere.base_temp_c = 12.0;
            }
            Self::Cool2C => {
                precip.use_live_temperature = false;
                precip.atmosphere.base_temp_c = 2.0;
                base.use_live_api = false;
                base.atmosphere.base_temp_c = 2.0;
            }
            Self::FreezeNeg6C => {
                precip.use_live_temperature = false;
                precip.atmosphere.base_temp_c = -6.0;
                base.use_live_api = false;
                base.atmosphere.base_temp_c = -6.0;
            }
            Self::LiveOpenMeteo => {
                precip.use_live_temperature = true;
                base.use_live_api = true;
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum WindPreset {
    BreezeEast,
    FreshSW,
    GaleNorth,
    LiveApi,
}

impl WindPreset {
    fn next(self) -> Self {
        match self {
            Self::BreezeEast => Self::FreshSW,
            Self::FreshSW => Self::GaleNorth,
            Self::GaleNorth => Self::LiveApi,
            Self::LiveApi => Self::BreezeEast,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::BreezeEast => "Wind: 7m/s E",
            Self::FreshSW => "Wind: 15m/s SW",
            Self::GaleNorth => "Wind: 24m/s N",
            Self::LiveApi => "Wind: Live",
        }
    }

    fn vector(self) -> WindVector {
        match self {
            Self::BreezeEast => WindVector::new(7.0, 90.0),
            Self::FreshSW => WindVector::new(15.0, 225.0),
            Self::GaleNorth => WindVector::new(24.0, 0.0),
            Self::LiveApi => WindVector::new(11.0, 70.0),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum OceanPreset {
    Off,
    OpenSea,
    CoastalSurf,
}

impl OceanPreset {
    fn next(self) -> Self {
        match self {
            Self::Off => Self::OpenSea,
            Self::OpenSea => Self::CoastalSurf,
            Self::CoastalSurf => Self::Off,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Off => "Ocean: Off",
            Self::OpenSea => "Ocean: Sea",
            Self::CoastalSurf => "Ocean: Coastal",
        }
    }
}

fn format_atmo_status(
    cfg: &PrecipitationConfig,
    ocean: &OceanWavesConfig,
    eye_alt_m: f64,
    sample: Option<AtmosphereSample>,
    weather_snap: Option<WeatherSnapshot>,
) -> Option<String> {
    let active_precip =
        cfg.enabled || weather_snap.is_some_and(|w| w.precipitation_intensity > 0.02);
    if !active_precip && !ocean.enabled {
        return None;
    }

    let wind = weather_snap
        .map(|w| w.wind)
        .unwrap_or_else(|| WindVector::from_enu_mps(cfg.resolved_wind_enu()));
    let wind_str = format!("{:.0}m/s {}", wind.speed_mps, wind.compass_label());

    if !active_precip {
        let mode_s = if ocean.coastal_shoaling {
            "Coastal Surf + SDF"
        } else {
            "Open Sea Swells"
        };
        return Some(format!(
            "Ocean {mode_s} · Wind {wind_str} · Alt {:.0}m",
            eye_alt_m.max(0.0)
        ));
    }

    let s = match sample.or_else(|| weather_snap.map(|w| w.atmosphere)) {
        Some(s) => s,
        None => {
            return Some(format!(
                "Precip Active · Wind {wind_str} · Alt {:.0}m",
                eye_alt_m.max(0.0)
            ));
        }
    };
    let src = if s.source_live { "Live" } else { "ISA" };
    if cfg.respect_cloud_ceiling && eye_alt_m > s.cloud_ceiling_msl_m {
        Some(format!(
            "Above Clouds · Alt {:.0}m > {:.0}m · T {:+.1}°C · Wind {wind_str} ({src})",
            eye_alt_m, s.cloud_ceiling_msl_m, s.temperature_c
        ))
    } else {
        let phase_txt = match &cfg.mode {
            PrecipitationMode::Physical => s.phase.label(),
            PrecipitationMode::Rain => "Rain (Forced)",
            PrecipitationMode::Snow => "Snow (Forced)",
            PrecipitationMode::CustomLayers(_) => "Custom 2D",
        };
        let dark_pct = weather_snap
            .map(|w| (w.storm_darkness * 100.0).round() as u32)
            .unwrap_or_else(|| ((cfg.intensity.clamp(0.0, 1.2) / 1.2) * 76.0).round() as u32);
        Some(format!(
            "{phase_txt} · Alt {:.0}m · T {:+.1}°C (Tw {:+.1}°C) · Wind {wind_str} · Sky Dark {dark_pct}% · Ceil {:.0}m ({src})",
            eye_alt_m.max(0.0),
            s.temperature_c,
            s.wet_bulb_c,
            s.cloud_ceiling_msl_m,
        ))
    }
}

fn control_btn<F>(label: String, active: bool, on_click: F) -> View
where
    F: Fn(strata_dom::Event) + 'static,
{
    let tone = if active {
        "bg-indigo-600/90 border-indigo-400/70 text-white"
    } else {
        "bg-neutral-900/80 border-neutral-700/70 text-neutral-300 hover:bg-neutral-800/90 hover:text-white"
    };
    rsx! {
        <button
            class={format!("px-2.5 py-1 rounded-lg border text-[11px] font-medium cursor-pointer select-none whitespace-nowrap transition-colors {}", tone)}
            onclick={on_click}
        >
            <span>{label}</span>
        </button>
    }
}

fn seed_provider_api_keys_from_env() -> HashMap<TileProviderPreset, String> {
    let mut keys = HashMap::new();
    if let Ok(tok) = std::env::var("MAPBOX_ACCESS_TOKEN") {
        let trimmed = tok.trim().to_string();
        if !trimmed.is_empty() {
            keys.insert(TileProviderPreset::MapboxSatellite, trimmed.clone());
            keys.insert(TileProviderPreset::MapboxStreets, trimmed);
        }
    }
    if let Ok(tok) = std::env::var("MAPTILER_API_KEY") {
        let trimmed = tok.trim().to_string();
        if !trimmed.is_empty() {
            keys.insert(TileProviderPreset::MapTilerSatellite, trimmed);
        }
    }
    keys
}

fn apply_provider_with_saved_key(
    earth: &EarthView,
    preset: TileProviderPreset,
    keys: &HashMap<TileProviderPreset, String>,
) {
    let mut cfg = TileProviderConfig::preset(preset);
    if preset.requires_api_key() {
        if let Some(saved) = keys.get(&preset) {
            let trimmed = saved.trim();
            if !trimmed.is_empty() {
                cfg = cfg.with_api_key(trimmed.to_string());
            }
        }
    }
    earth.set_tile_provider(cfg);
}

fn render_provider_dropdown_menu(
    cur_preset: TileProviderPreset,
    earth: &EarthView,
    active_preset: &Signal<TileProviderPreset>,
    menu_open: &Signal<bool>,
    api_keys: &Rc<RefCell<HashMap<TileProviderPreset, String>>>,
) -> View {
    const SECTIONS: &[(&str, &[TileProviderPreset])] = &[
        (
            "SATELLITE",
            &[
                TileProviderPreset::ArcGisWorldImagery,
                TileProviderPreset::GoogleSatellite,
                TileProviderPreset::GoogleHybrid,
                TileProviderPreset::BingAerial,
                TileProviderPreset::EoxSentinel2Cloudless,
            ],
        ),
        (
            "API KEY PROVIDERS",
            &[
                TileProviderPreset::MapboxSatellite,
                TileProviderPreset::MapboxStreets,
                TileProviderPreset::MapTilerSatellite,
            ],
        ),
        (
            "STREET & TOPO",
            &[
                TileProviderPreset::OpenStreetMap,
                TileProviderPreset::ArcGisWorldTopo,
                TileProviderPreset::ArcGisWorldStreet,
                TileProviderPreset::OpenTopoMap,
                TileProviderPreset::CartoVoyager,
                TileProviderPreset::CartoDarkMatter,
                TileProviderPreset::GoogleRoadmap,
            ],
        ),
    ];

    let keys_snap = api_keys.borrow().clone();
    let mut section_nodes: Vec<View> = Vec::with_capacity(SECTIONS.len());
    for &(title, presets) in SECTIONS {
        let mut items: Vec<View> = Vec::with_capacity(presets.len());
        for &preset in presets {
            let is_selected = preset == cur_preset;
            let has_key = keys_snap
                .get(&preset)
                .map(|k| !k.trim().is_empty())
                .unwrap_or(false);
            let e_pick = earth.clone();
            let preset_sig = active_preset.clone();
            let open_sig = menu_open.clone();
            let keys_pick = Rc::clone(api_keys);

            let row_cls = if is_selected {
                "w-full flex items-center justify-between gap-2 px-2.5 py-1.5 rounded-lg bg-indigo-600/85 text-white text-[11px] font-medium cursor-pointer select-none text-left"
            } else {
                "w-full flex items-center justify-between gap-2 px-2.5 py-1.5 rounded-lg text-neutral-200 hover:bg-neutral-800/90 text-[11px] font-medium cursor-pointer select-none text-left"
            };
            let badge = if preset.requires_api_key() {
                if has_key {
                    rsx! {
                        <span class="px-1.5 py-0.5 rounded bg-emerald-500/20 border border-emerald-400/40 text-emerald-300 text-[9px] font-mono">
                            "KEY OK"
                        </span>
                    }
                } else {
                    rsx! {
                        <span class="px-1.5 py-0.5 rounded bg-amber-500/20 border border-amber-400/40 text-amber-300 text-[9px] font-mono">
                            "KEY"
                        </span>
                    }
                }
            } else if preset == TileProviderPreset::EoxSentinel2Cloudless {
                rsx! {
                    <span class="px-1.5 py-0.5 rounded bg-sky-500/15 border border-sky-400/35 text-sky-300 text-[9px] font-mono">
                        "1-SRC"
                    </span>
                }
            } else {
                View::new(strata_dom::NodeBlueprint::fragment(Vec::new()))
            };

            items.push(rsx! {
                <button
                    key={format!("provider-opt-{}", preset.id())}
                    data-provider-option={preset.id()}
                    class={row_cls}
                    onclick={move |ev: strata_dom::Event| {
                        ev.stop_propagation();
                        preset_sig.set(preset);
                        open_sig.set(false);
                        apply_provider_with_saved_key(&e_pick, preset, &keys_pick.borrow());
                    }}
                >
                    <span>{preset.display_name()}</span>
                    {badge}
                </button>
            });
        }
        section_nodes.push(rsx! {
            <div class="flex flex-col gap-0.5">
                <div class="px-2 pt-1.5 pb-0.5 text-[9px] font-mono font-semibold text-neutral-500 select-none">
                    <span>{title}</span>
                </div>
                {items}
            </div>
        });
    }

    rsx! {
        <div
            data-earth-provider-menu="true"
            class="w-[228px] max-h-[420px] overflow-y-auto p-1.5 rounded-xl bg-neutral-950/95 border border-neutral-700/90 flex flex-col gap-1"
            onmousedown={|ev: strata_dom::Event| ev.stop_propagation()}
        >
            {section_nodes}
        </div>
    }
}

fn render_api_key_bar(
    cur_preset: TileProviderPreset,
    earth: &EarthView,
    active_preset: &Signal<TileProviderPreset>,
    api_keys: &Rc<RefCell<HashMap<TileProviderPreset, String>>>,
    api_key_rev: &Signal<u64>,
    clear_epoch: &Signal<u64>,
) -> View {
    if !cur_preset.requires_api_key() {
        return View::new(strata_dom::NodeBlueprint::fragment(Vec::new()));
    }

    let _rev = api_key_rev.get();
    let cur_clear_epoch = clear_epoch.get();
    let saved_key = api_keys
        .borrow()
        .get(&cur_preset)
        .cloned()
        .unwrap_or_default();
    let active_cfg = earth.tile_provider();
    let key_applied = active_cfg.id == cur_preset.id() && active_cfg.has_api_key();

    let status_badge = if key_applied {
        rsx! {
            <span class="px-1.5 py-0.5 rounded bg-emerald-500/20 border border-emerald-400/40 text-emerald-300 text-[9px] font-mono select-none">
                "ACTIVE"
            </span>
        }
    } else if !saved_key.trim().is_empty() {
        rsx! {
            <span class="px-1.5 py-0.5 rounded bg-sky-500/20 border border-sky-400/40 text-sky-300 text-[9px] font-mono select-none">
                "UNAPPLIED"
            </span>
        }
    } else {
        rsx! {
            <span class="px-1.5 py-0.5 rounded bg-amber-500/20 border border-amber-400/40 text-amber-300 text-[9px] font-mono select-none">
                "KEY REQUIRED"
            </span>
        }
    };

    let input_id = format!("earth-api-key-{}-{cur_clear_epoch}", cur_preset.id());
    let placeholder = cur_preset.api_key_placeholder();

    let keys_input = Rc::clone(api_keys);
    let keys_enter = Rc::clone(api_keys);
    let earth_enter = earth.clone();
    let rev_enter = api_key_rev.clone();

    let keys_blur = Rc::clone(api_keys);
    let earth_blur = earth.clone();
    let preset_blur = active_preset.clone();
    let rev_blur = api_key_rev.clone();

    let keys_apply = Rc::clone(api_keys);
    let earth_apply = earth.clone();
    let rev_apply = api_key_rev.clone();

    let keys_clear = Rc::clone(api_keys);
    let earth_clear = earth.clone();
    let rev_clear = api_key_rev.clone();
    let clear_sig = clear_epoch.clone();

    rsx! {
        <div
            data-earth-api-key-bar="true"
            class="w-full pt-1.5 mt-1 border-t border-neutral-800/90 flex flex-col gap-1.5"
            onmousedown={|ev: strata_dom::Event| ev.stop_propagation()}
        >
            <div class="flex items-center justify-between gap-2">
                <span class="text-[10px] font-mono text-neutral-400 select-none">
                    {format!("{} API Key (saved in RAM)", cur_preset.display_name())}
                </span>
                {status_badge}
            </div>
            <div class="flex items-center gap-1.5">
                <input
                    id={input_id.clone()}
                    key={input_id}
                    type="text"
                    value={saved_key}
                    placeholder={placeholder}
                    class="flex-1 min-w-[200px] h-[28px] px-2.5 rounded-lg bg-neutral-900 border border-neutral-700/80 text-neutral-100 placeholder-neutral-500 text-[11px] font-mono outline-none"
                    oninput={move |val: String| {
                        keys_input.borrow_mut().insert(cur_preset, val);
                    }}
                    onkeydown={move |ev: strata_dom::Event| {
                        ev.stop_propagation();
                        if ev.key == "Enter" {
                            apply_provider_with_saved_key(
                                &earth_enter,
                                cur_preset,
                                &keys_enter.borrow(),
                            );
                            rev_enter.set(rev_enter.untracked_get().wrapping_add(1));
                        }
                    }}
                    onblur={move |_| {
                        if preset_blur.untracked_get() == cur_preset {
                            let has_saved = keys_blur
                                .borrow()
                                .get(&cur_preset)
                                .is_some_and(|k| !k.trim().is_empty());
                            if has_saved {
                                apply_provider_with_saved_key(
                                    &earth_blur,
                                    cur_preset,
                                    &keys_blur.borrow(),
                                );
                                rev_blur.set(rev_blur.untracked_get().wrapping_add(1));
                            }
                        }
                    }}
                />
                <button
                    data-earth-api-key-apply="true"
                    class="px-2.5 py-1 rounded-lg border bg-indigo-600/90 border-indigo-400/70 text-white text-[11px] font-medium cursor-pointer select-none whitespace-nowrap"
                    onclick={move |ev: strata_dom::Event| {
                        ev.stop_propagation();
                        apply_provider_with_saved_key(
                            &earth_apply,
                            cur_preset,
                            &keys_apply.borrow(),
                        );
                        rev_apply.set(rev_apply.untracked_get().wrapping_add(1));
                    }}
                >
                    <span>"Apply"</span>
                </button>
                <button
                    data-earth-api-key-clear="true"
                    class="px-2 py-1 rounded-lg border bg-neutral-900/80 border-neutral-700/70 text-neutral-300 hover:bg-neutral-800/90 hover:text-white text-[11px] font-medium cursor-pointer select-none whitespace-nowrap"
                    onclick={move |ev: strata_dom::Event| {
                        ev.stop_propagation();
                        keys_clear.borrow_mut().remove(&cur_preset);
                        apply_provider_with_saved_key(
                            &earth_clear,
                            cur_preset,
                            &keys_clear.borrow(),
                        );
                        clear_sig.set(clear_sig.untracked_get().wrapping_add(1));
                        rev_clear.set(rev_clear.untracked_get().wrapping_add(1));
                    }}
                >
                    <span>"Clear"</span>
                </button>
            </div>
        </div>
    }
}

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

fn fetch_debug_changed(prev: &EarthFetchDebugSnapshot, next: &EarthFetchDebugSnapshot) -> bool {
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
struct CameraDebugSnapshot {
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

fn capture_camera_debug(earth: &EarthView, visible_max_z: u8) -> CameraDebugSnapshot {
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

fn camera_debug_changed(prev: &CameraDebugSnapshot, next: &CameraDebugSnapshot) -> bool {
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

fn render_fetch_debug_panel(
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

fn wire_preview_zoom_keys(earth: &EarthView, held: &Rc<RefCell<PreviewHeldZoom>>) {
    let held_down = Rc::clone(held);
    earth.on_key_down(move |ev| {
        if ev.modifiers.ctrl || ev.modifiers.alt || ev.modifiers.meta {
            return;
        }
        let mut h = held_down.borrow_mut();
        h.fast = ev.modifiers.shift;
        match ev.key {
            KeyCode::KeyK => h.zoom_in = true,
            KeyCode::KeyL => h.zoom_out = true,
            _ => {}
        }
    });

    let held_up = Rc::clone(held);
    earth.on_key_up(move |ev| {
        let mut h = held_up.borrow_mut();
        h.fast = ev.modifiers.shift && !ev.key_str.starts_with("Shift");
        match ev.key {
            KeyCode::KeyK => h.zoom_in = false,
            KeyCode::KeyL => h.zoom_out = false,
            _ => {}
        }
    });
}

fn main() -> Result<(), String> {
    let cache_dir = std::env::temp_dir().join("strata_earth_preview_cache");
    let source = if std::env::var_os("STRATA_EARTH_OFFLINE").is_some() {
        EarthDefaultTileSource::offline_basemap()
    } else {
        EarthDefaultTileSource::world_satellite().with_disk_cache(&cache_dir)
    };

    let mut orbit = EarthOrbitController::new();
    orbit.jump_to(26.0, 16.0, 13_500_000.0, 0.0, 0.0);
    orbit.set_viewport_size(1440.0, 900.0);

    let (init_cam, init_up) = orbit.to_camera_and_up(false, 0.0);
    let mut input = EarthInput::globe();
    input.camera = init_cam;
    input.camera_up_ecef = init_up;
    input.viewport = strata::layout::Rect {
        x: 0.0,
        y: 0.0,
        width: 1440.0,
        height: 900.0,
    };
    input.view_mode = EarthViewMode::Mode3D;
    input.elevation_enabled = true;
    input.layers.graticule = false;
    input.space = SpaceEnvironmentConfig::default().with_system_clock();
    input.local_atmosphere = LocalAtmosphereConfig::realistic();
    input.base_weather = BaseWeatherConfig::default().enabled().with_wind(7.0, 90.0);
    input.weather = WeatherConfig::default();
    input.set_quality_preset(resolve_initial_quality_preset());

    let mut initial_sun_mode = SunDemoMode::SystemClock;
    let mut initial_wind_preset = WindPreset::BreezeEast;
    let mut initial_ocean_preset = OceanPreset::Off;
    let mut initial_temp_preset = TempPreset::Warm12C;

    // Optional headless showcase scene preset via env var for deterministic visual regression capture.
    if let Ok(preset) = std::env::var("STRATA_EARTH_DEMO_PRESET") {
        match preset.as_str() {
            "sunset_alps" => {
                // Swiss Alps (Eiger / Jungfrau valley) with Golden Sunset Sun disc & dramatic mountain shadows!
                orbit.jump_to(46.5775, 7.9850, 4_200.0, 118.0, 74.0);
                initial_sun_mode = SunDemoMode::GoldenSunset;
                apply_sun_demo_mode(
                    initial_sun_mode,
                    1_735_689_600.0,
                    46.5775,
                    7.9850,
                    118.0,
                    &mut input.space,
                );
            }
            "night_sf" => {
                // San Francisco Bay at Starry Night: Yale BSC5 stars, Milky Way, Moon & city lights!
                orbit.jump_to(37.8050, -122.4300, 3_600.0, 35.0, 82.0);
                initial_sun_mode = SunDemoMode::StarryNight;
                apply_sun_demo_mode(
                    initial_sun_mode,
                    1_735_689_600.0,
                    37.8050,
                    -122.4300,
                    35.0,
                    &mut input.space,
                );
                input.base_weather = BaseWeatherConfig::default()
                    .enabled()
                    .with_wind(9.0, 75.0)
                    .with_cloud_cover(0.04);
                input.ocean_waves = OceanWavesConfig::enabled().with_wind(9.0, 75.0);
                initial_ocean_preset = OceanPreset::OpenSea;
            }
            "storm_rain_curtains" => {
                // Zoomed-out 2.5D valley storm: darkened sky & clouds + 3-shell far-field rain curtains!
                orbit.jump_to(46.5775, 7.9850, 2_400.0, 95.0, 68.0);
                initial_sun_mode = SunDemoMode::LocalNoon;
                apply_sun_demo_mode(
                    initial_sun_mode,
                    1_735_689_600.0,
                    46.5775,
                    7.9850,
                    95.0,
                    &mut input.space,
                );
                initial_wind_preset = WindPreset::FreshSW;
                input.base_weather = BaseWeatherConfig::default()
                    .enabled()
                    .with_wind(15.0, 225.0)
                    .with_precipitation(1.15)
                    .with_cloud_cover(0.92)
                    .with_storm_darkness(0.78)
                    .with_base_temp_c(14.0);
                input.precipitation = PrecipitationConfig::default()
                    .enabled()
                    .with_mode(PrecipitationMode::Rain)
                    .with_intensity(1.15)
                    .with_wind_angle(15.0, 225.0);
            }
            "snow_squall_alps" => {
                // Zoomed-out Alpine snow squall: 3-shell snowflakes + far snow curtains + darkened clouds!
                orbit.jump_to(46.5775, 7.9850, 2_200.0, 95.0, 68.0);
                initial_sun_mode = SunDemoMode::LocalNoon;
                apply_sun_demo_mode(
                    initial_sun_mode,
                    1_735_689_600.0,
                    46.5775,
                    7.9850,
                    95.0,
                    &mut input.space,
                );
                initial_temp_preset = TempPreset::FreezeNeg6C;
                initial_wind_preset = WindPreset::FreshSW;
                input.base_weather = BaseWeatherConfig::default()
                    .enabled()
                    .with_wind(12.0, 225.0)
                    .with_precipitation(1.1)
                    .with_cloud_cover(0.88)
                    .with_storm_darkness(0.66)
                    .with_base_temp_c(-6.0);
                input.precipitation = PrecipitationConfig::default()
                    .enabled()
                    .with_mode(PrecipitationMode::Snow)
                    .with_intensity(1.1)
                    .with_base_temp_c(-6.0)
                    .with_wind_angle(12.0, 225.0);
            }
            "coastal_surf_sunset" => {
                // Marin Headlands / Ocean Beach coast: Golden Sunset reflecting on 8-octave GPU swells + coastal surf!
                orbit.jump_to(37.7680, -122.5180, 1_500.0, 250.0, 68.0);
                initial_sun_mode = SunDemoMode::GoldenSunset;
                apply_sun_demo_mode(
                    initial_sun_mode,
                    1_735_689_600.0,
                    37.7680,
                    -122.5180,
                    250.0,
                    &mut input.space,
                );
                initial_wind_preset = WindPreset::FreshSW;
                initial_ocean_preset = OceanPreset::CoastalSurf;
                input.base_weather = BaseWeatherConfig::default()
                    .enabled()
                    .with_wind(14.0, 75.0)
                    .with_cloud_cover(0.18);
                input.ocean_waves = OceanWavesConfig::enabled()
                    .with_wind(14.0, 75.0)
                    .with_coastal_shoaling(true)
                    .with_shoaling_range_m(380.0)
                    .with_strength(1.25);
            }
            "cliffs" => {
                // Marin Headlands / Point Bonita steep Pacific sea cliffs: showcases elevation-first
                // heightmaps, FFT ocean swells, cliff-base whitewater boil, and GPU cliff splash plumes!
                orbit.jump_to(37.8260, -122.5250, 950.0, 52.0, 72.0);
                initial_sun_mode = SunDemoMode::GoldenSunset;
                apply_sun_demo_mode(
                    initial_sun_mode,
                    1_735_689_600.0,
                    37.8260,
                    -122.5250,
                    52.0,
                    &mut input.space,
                );
                initial_wind_preset = WindPreset::FreshSW;
                initial_ocean_preset = OceanPreset::CoastalSurf;
                input.elevation_enabled = true;
                input.base_weather = BaseWeatherConfig::default()
                    .enabled()
                    .with_wind(15.0, 245.0)
                    .with_cloud_cover(0.18);
                input.ocean_waves = OceanWavesConfig::enabled()
                    .with_wind(15.0, 245.0)
                    .with_coastal_shoaling(true)
                    .with_shoaling_range_m(420.0)
                    .with_strength(1.30);
            }
            "ships" => {
                // San Francisco Bay / Golden Gate Pacific approach: showcases both coastal
                // sailboats/yachts and offshore open-sea cargo & container ships over coastal ocean waves!
                orbit.jump_to(37.7950, -122.5850, 3_800.0, 70.0, 64.0);
                initial_sun_mode = SunDemoMode::LocalNoon;
                apply_sun_demo_mode(
                    initial_sun_mode,
                    1_735_689_600.0,
                    37.7950,
                    -122.5850,
                    70.0,
                    &mut input.space,
                );
                initial_ocean_preset = OceanPreset::CoastalSurf;
                input.base_weather = BaseWeatherConfig::default()
                    .enabled()
                    .with_wind(10.0, 260.0)
                    .with_cloud_cover(0.14);
                input.ocean_waves = OceanWavesConfig::enabled()
                    .with_wind(10.0, 260.0)
                    .with_coastal_shoaling(true)
                    .with_shoaling_range_m(420.0)
                    .with_strength(1.0);
            }
            _ => {}
        }
        let (cam, up) = orbit.to_camera_and_up(false, 0.0);
        input.camera = cam;
        input.camera_up_ecef = up;
    }

    let earth = EarthView::with_orbit(&input, Box::new(source), orbit).with_plugin(
        ShipsPlugin::new(build_example_ship_models(), ShipsConfig::default()),
    );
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

    let sun_demo_mode = Rc::new(RefCell::new(initial_sun_mode));
    let sun_cycle_sim_s = Rc::new(RefCell::new(1_735_689_600.0f64));
    let active_preset = Signal::new(TileProviderPreset::ArcGisWorldImagery);
    let provider_menu_open = Signal::new(false);
    let provider_api_keys = Rc::new(RefCell::new(seed_provider_api_keys_from_env()));
    let api_key_rev = Signal::new(0u64);
    let api_key_clear_epoch = Signal::new(0u64);
    let temp_preset = Rc::new(RefCell::new(initial_temp_preset));
    let wind_preset = Rc::new(RefCell::new(initial_wind_preset));
    let ocean_preset = Rc::new(RefCell::new(initial_ocean_preset));
    let ships_mode = Rc::new(RefCell::new(ShipsHudMode::High));
    let fps_readout = Rc::new(RefCell::new((60u32, 16.7f64)));
    let atmo_readout: Rc<RefCell<Option<String>>> = Rc::new(RefCell::new(None));
    let fetch_debug_on = Signal::new(true);
    let initial_fetch_snap = earth.fetch_debug_snapshot(8, 8);
    let initial_cam_snap = capture_camera_debug(&earth, initial_fetch_snap.terrain.visible_max_z);
    let fetch_debug_snap = Rc::new(RefCell::new(initial_fetch_snap));
    let camera_debug_snap = Rc::new(RefCell::new(initial_cam_snap));
    let fly_target_idx = Rc::new(RefCell::new(0usize));

    const FLY_LANDMARKS: &[(&str, f64, f64)] = &[
        ("Alps", 46.5775, 7.9850),
        ("Big Sur", 36.2704, -121.8081),
        ("Tokyo", 35.6762, 139.6503),
        ("Paris", 48.8584, 2.2945),
        ("Rio", -22.9519, -43.2105),
        ("Istanbul", 41.0082, 28.9784),
    ];

    let earth_for_view = earth.clone();
    let mode_for_view = Rc::clone(&sun_demo_mode);
    let sim_for_view = Rc::clone(&sun_cycle_sim_s);
    let preset_for_view = active_preset.clone();
    let provider_menu_open_for_view = provider_menu_open.clone();
    let provider_api_keys_for_view = Rc::clone(&provider_api_keys);
    let api_key_rev_for_view = api_key_rev.clone();
    let api_key_clear_epoch_for_view = api_key_clear_epoch.clone();
    let temp_for_view = Rc::clone(&temp_preset);
    let wind_for_view = Rc::clone(&wind_preset);
    let ocean_for_view = Rc::clone(&ocean_preset);
    let ships_for_view = Rc::clone(&ships_mode);
    let fps_for_view = Rc::clone(&fps_readout);
    let atmo_for_view = Rc::clone(&atmo_readout);
    let fetch_debug_on_for_view = fetch_debug_on.clone();
    let fetch_debug_snap_for_view = Rc::clone(&fetch_debug_snap);
    let camera_debug_snap_for_view = Rc::clone(&camera_debug_snap);
    let fly_idx_for_view = Rc::clone(&fly_target_idx);

    let build_root = move || -> View {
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
    };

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

#[cfg(test)]
mod tests {
    use super::{wire_preview_zoom_keys, PreviewHeldZoom};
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
        use super::{build_example_ship_models, ShipsHudMode};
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
        use super::{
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
}
