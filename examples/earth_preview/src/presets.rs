use std::cell::RefCell;
use std::rc::Rc;

use strata::platform::KeyCode;
use strata_earth::{
    AtmosphereSample, BaseWeatherConfig, EarthView, LocalFrame, OceanWavesConfig,
    PrecipitationConfig, PrecipitationMode, SpaceEnvironmentConfig, SunDirectionMode,
    WeatherSnapshot, WindVector,
};

/// Example-local continuous exponential zoom rate (natural-log range units per second) for `K` / `L`.
const PREVIEW_KEY_ZOOM_LN_PER_SEC: f64 = 1.95;

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PreviewHeldZoom {
    zoom_in: bool,
    zoom_out: bool,
    fast: bool,
}

impl PreviewHeldZoom {
    #[inline]
    pub(crate) fn is_active(self) -> bool {
        self.zoom_in != self.zoom_out
    }

    #[inline]
    pub(crate) fn step_earth(self, earth: &EarthView, dt_s: f64) {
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
pub(crate) enum SunDemoMode {
    SystemClock,
    LocalNoon,
    GoldenSunset,
    StarryNight,
    OrbitalCycle,
}

impl SunDemoMode {
    pub(crate) fn next(self) -> Self {
        match self {
            Self::SystemClock => Self::LocalNoon,
            Self::LocalNoon => Self::GoldenSunset,
            Self::GoldenSunset => Self::StarryNight,
            Self::StarryNight => Self::OrbitalCycle,
            Self::OrbitalCycle => Self::SystemClock,
        }
    }

    pub(crate) fn label(self) -> &'static str {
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

pub(crate) fn apply_sun_demo_mode(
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
pub(crate) enum TempPreset {
    Warm12C,
    Cool2C,
    FreezeNeg6C,
    LiveOpenMeteo,
}

impl TempPreset {
    pub(crate) fn next(self) -> Self {
        match self {
            Self::Warm12C => Self::Cool2C,
            Self::Cool2C => Self::FreezeNeg6C,
            Self::FreezeNeg6C => Self::LiveOpenMeteo,
            Self::LiveOpenMeteo => Self::Warm12C,
        }
    }

    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Warm12C => "Temp: +12°C",
            Self::Cool2C => "Temp: +2°C",
            Self::FreezeNeg6C => "Temp: -6°C",
            Self::LiveOpenMeteo => "Temp: Live",
        }
    }

    pub(crate) fn apply_to(self, precip: &mut PrecipitationConfig, base: &mut BaseWeatherConfig) {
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
pub(crate) enum WindPreset {
    BreezeEast,
    FreshSW,
    GaleNorth,
    LiveApi,
}

impl WindPreset {
    pub(crate) fn next(self) -> Self {
        match self {
            Self::BreezeEast => Self::FreshSW,
            Self::FreshSW => Self::GaleNorth,
            Self::GaleNorth => Self::LiveApi,
            Self::LiveApi => Self::BreezeEast,
        }
    }

    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::BreezeEast => "Wind: 7m/s E",
            Self::FreshSW => "Wind: 15m/s SW",
            Self::GaleNorth => "Wind: 24m/s N",
            Self::LiveApi => "Wind: Live",
        }
    }

    pub(crate) fn vector(self) -> WindVector {
        match self {
            Self::BreezeEast => WindVector::new(7.0, 90.0),
            Self::FreshSW => WindVector::new(15.0, 225.0),
            Self::GaleNorth => WindVector::new(24.0, 0.0),
            Self::LiveApi => WindVector::new(11.0, 70.0),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum OceanPreset {
    Off,
    OpenSea,
    CoastalSurf,
}

impl OceanPreset {
    pub(crate) fn next(self) -> Self {
        match self {
            Self::Off => Self::OpenSea,
            Self::OpenSea => Self::CoastalSurf,
            Self::CoastalSurf => Self::Off,
        }
    }

    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Off => "Ocean: Off",
            Self::OpenSea => "Ocean: Sea",
            Self::CoastalSurf => "Ocean: Coastal",
        }
    }
}

pub(crate) fn format_atmo_status(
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

pub(crate) fn wire_preview_zoom_keys(earth: &EarthView, held: &Rc<RefCell<PreviewHeldZoom>>) {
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
