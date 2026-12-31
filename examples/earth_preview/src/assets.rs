use strata_earth::{EarthQualityPreset, ShipModelAsset};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ShipsHudMode {
    High,
    Low,
    Off,
}

impl ShipsHudMode {
    pub(crate) fn next(self) -> Self {
        match self {
            Self::High => Self::Low,
            Self::Low => Self::Off,
            Self::Off => Self::High,
        }
    }

    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::High => "Ships: High",
            Self::Low => "Ships: Low",
            Self::Off => "Ships: Off",
        }
    }
}

pub(crate) fn build_example_ship_models() -> Vec<ShipModelAsset> {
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

pub(crate) fn resolve_initial_quality_preset() -> EarthQualityPreset {
    std::env::var("STRATA_EARTH_QUALITY")
        .ok()
        .and_then(|v| EarthQualityPreset::from_str_loose(&v))
        .filter(|&p| p != EarthQualityPreset::Custom)
        .unwrap_or(EarthQualityPreset::High)
}
