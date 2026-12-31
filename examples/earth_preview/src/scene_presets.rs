use strata_earth::{
    BaseWeatherConfig, EarthDefaultTileSource, EarthInput, EarthOrbitController,
    EarthViewMode, LocalAtmosphereConfig, OceanWavesConfig, PrecipitationConfig,
    PrecipitationMode, SpaceEnvironmentConfig, WeatherConfig,
};

use crate::assets::resolve_initial_quality_preset;
use crate::presets::{apply_sun_demo_mode, OceanPreset, SunDemoMode, TempPreset, WindPreset};

pub(crate) struct InitialScene {
    pub(crate) source: EarthDefaultTileSource,
    pub(crate) orbit: EarthOrbitController,
    pub(crate) input: EarthInput,
    pub(crate) initial_sun_mode: SunDemoMode,
    pub(crate) initial_wind_preset: WindPreset,
    pub(crate) initial_ocean_preset: OceanPreset,
    pub(crate) initial_temp_preset: TempPreset,
}

pub(crate) fn init_preview_scene() -> InitialScene {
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

    InitialScene {
        source,
        orbit,
        input,
        initial_sun_mode,
        initial_wind_preset,
        initial_ocean_preset,
        initial_temp_preset,
    }
}
