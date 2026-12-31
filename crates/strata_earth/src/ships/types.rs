use std::path::Path;
use std::sync::Arc;

use crate::geodesy::Geodetic;
use crate::ship_impostors::MAX_SHIP_IMPOSTORS;

/// Sea-size operating class controlling scatter grid scale, open-water gating, and land clearance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShipSeaClass {
    /// Coastal craft (sailboats, day yachts, leisure cruisers) allowed in bays, straits, and
    /// coastal waters once beyond their configured land-clearance fade band.
    Coastal,
    /// Large commercial vessels (cargo ships, container ships) restricted to open seas via both
    /// global Natural Earth land-mask gating and large local Euclidean land-distance clearance.
    OpenSea,
}

/// Visual detail tier selecting between primary high-resolution and optional lightweight `.glb`
/// meshes/textures supplied on each [`ShipModelAsset`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ShipModelQuality {
    /// Lightweight geometry and lower-resolution textures (falls back to primary `.glb` if unset).
    Low,
    /// Full-detail geometry and highest-resolution textures.
    #[default]
    High,
}

impl ShipModelQuality {
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Low => "Low",
            Self::High => "High",
        }
    }

    #[inline]
    pub const fn next(self) -> Self {
        match self {
            Self::High => Self::Low,
            Self::Low => Self::High,
        }
    }
}

/// Caller-supplied ship `.glb` asset descriptor passed into [`super::ShipsPlugin::new`].
#[derive(Debug, Clone)]
pub struct ShipModelAsset {
    /// Stable model identifier (e.g. `"sailboat"`, `"yacht"`, `"yacht_i"`, `"cargo_ship"`, `"container_ship"`).
    pub name: String,
    /// Primary (High-resolution) glTF 2.0 binary (`.glb`) payload.
    pub glb_bytes: Arc<[u8]>,
    /// Optional lightweight (Low-resolution) glTF 2.0 binary (`.glb`) payload.
    /// When `None`, [`ShipModelQuality::Low`] reuses [`Self::glb_bytes`] without duplicating GPU buffers.
    pub low_res_glb_bytes: Option<Arc<[u8]>>,
    /// Target physical hull length in metres (scales the model's horizontal major axis uniformly).
    pub target_length_m: f64,
    /// Additional yaw offset in degrees aligning the `.glb` bow with true North (`+Y`).
    /// Canonical repacked models face `+Y` (`0.0`).
    pub bow_heading_offset_deg: f64,
    /// Normalized waterline height in `L = 1` model units above `min_z` (`ObjectAnchor::Waterline`).
    /// Shifts the registered GLB so local `z = 0.0` sits on the painted waterline while keels,
    /// propellers, and bulbous bows extend below `0.0 m`.
    pub waterline_y_norm: f32,
    /// Optional additional vertical trim offset in metres relative to WGS84 sea level (`0.0` default).
    pub draft_offset_m: f64,
    /// Coastal vs OpenSea water-body gating class.
    pub sea_class: ShipSeaClass,
    /// Deterministic slow cruise speed range `[min_mps, max_mps]` in metres per second.
    pub speed_range_mps: [f64; 2],
    /// Distance to nearest land (metres) at or below which ship alpha reaches `0.0` (despawned).
    pub land_cutoff_m: f32,
    /// Distance to nearest land (metres) at or above which ship land-clearance alpha is `1.0`.
    pub land_fade_start_m: f32,
    /// Maximum allowed global Natural Earth land-mask value (`0.0` = open ocean, `1.0` = inland).
    /// Lower values (e.g. `0.25`) confine large vessels to open seas and wide gulfs.
    pub max_global_land_mask: f32,
    /// Relative deterministic spawn weight among models sharing the same [`ShipSeaClass`].
    pub spawn_weight: f32,
}

impl ShipModelAsset {
    /// Creates a coastal ship descriptor from raw glTF 2.0 binary (`.glb`) bytes.
    pub fn from_glb_bytes(name: impl Into<String>, glb_bytes: impl Into<Arc<[u8]>>) -> Self {
        Self::coastal_preset(name, glb_bytes)
    }

    /// Loads a primary glTF 2.0 binary (`.glb`) ship model from disk.
    pub fn from_glb_file(name: impl Into<String>, path: impl AsRef<Path>) -> Result<Self, String> {
        let p = path.as_ref();
        let bytes = std::fs::read(p)
            .map_err(|e| format!("failed to read ship GLB '{}': {e}", p.display()))?;
        Ok(Self::from_glb_bytes(name, bytes))
    }

    /// Coastal preset (`ShipSeaClass::Coastal`, slow `1.2..2.2 m/s`, `260..480 m` land fade band).
    pub fn coastal_preset(name: impl Into<String>, glb_bytes: impl Into<Arc<[u8]>>) -> Self {
        Self {
            name: name.into(),
            glb_bytes: glb_bytes.into(),
            low_res_glb_bytes: None,
            target_length_m: 22.0,
            bow_heading_offset_deg: 0.0,
            waterline_y_norm: 0.065,
            draft_offset_m: 0.0,
            sea_class: ShipSeaClass::Coastal,
            speed_range_mps: [1.2, 2.2],
            land_cutoff_m: 260.0,
            land_fade_start_m: 480.0,
            max_global_land_mask: 0.85,
            spawn_weight: 1.0,
        }
    }

    /// Open-sea preset (`ShipSeaClass::OpenSea`, slow `2.0..3.4 m/s`, `1,000..1,850 m` land fade band,
    /// restricted to bigger seas via `max_global_land_mask = 0.25`).
    pub fn open_sea_preset(name: impl Into<String>, glb_bytes: impl Into<Arc<[u8]>>) -> Self {
        Self {
            name: name.into(),
            glb_bytes: glb_bytes.into(),
            low_res_glb_bytes: None,
            target_length_m: 180.0,
            bow_heading_offset_deg: 0.0,
            waterline_y_norm: 0.042,
            draft_offset_m: 0.0,
            sea_class: ShipSeaClass::OpenSea,
            speed_range_mps: [2.0, 3.4],
            land_cutoff_m: 1_000.0,
            land_fade_start_m: 1_850.0,
            max_global_land_mask: 0.25,
            spawn_weight: 1.0,
        }
    }

    /// Attaches an optional lightweight `.glb` asset used when [`ShipModelQuality::Low`] is active.
    pub fn with_low_res_glb_bytes(mut self, glb_bytes: impl Into<Arc<[u8]>>) -> Self {
        self.low_res_glb_bytes = Some(glb_bytes.into());
        self
    }

    /// Loads and attaches a lightweight `.glb` asset from disk for [`ShipModelQuality::Low`].
    pub fn with_low_res_glb_file(mut self, path: impl AsRef<Path>) -> Result<Self, String> {
        let p = path.as_ref();
        let bytes = std::fs::read(p)
            .map_err(|e| format!("failed to read low-res ship GLB '{}': {e}", p.display()))?;
        self.low_res_glb_bytes = Some(bytes.into());
        Ok(self)
    }

    #[inline]
    pub fn with_target_length_m(mut self, length_m: f64) -> Self {
        self.target_length_m = length_m.max(0.5);
        self
    }

    #[inline]
    pub fn with_bow_heading_offset_deg(mut self, offset_deg: f64) -> Self {
        self.bow_heading_offset_deg = offset_deg;
        self
    }

    #[inline]
    pub fn with_waterline_y_norm(mut self, waterline_y_norm: f32) -> Self {
        self.waterline_y_norm = waterline_y_norm.max(0.0);
        self
    }

    #[inline]
    pub fn with_draft_offset_m(mut self, draft_offset_m: f64) -> Self {
        self.draft_offset_m = draft_offset_m;
        self
    }

    #[inline]
    pub fn with_sea_class(mut self, sea_class: ShipSeaClass) -> Self {
        self.sea_class = sea_class;
        self
    }

    #[inline]
    pub fn with_speed_range_mps(mut self, min_mps: f64, max_mps: f64) -> Self {
        let lo = min_mps.max(0.0);
        let hi = max_mps.max(lo);
        self.speed_range_mps = [lo, hi];
        self
    }

    #[inline]
    pub fn with_land_fade_band(mut self, cutoff_m: f32, fade_start_m: f32) -> Self {
        let c = cutoff_m.max(0.0);
        let f = fade_start_m.max(c + 1.0);
        self.land_cutoff_m = c;
        self.land_fade_start_m = f;
        self
    }

    #[inline]
    pub fn with_max_global_land_mask(mut self, max_mask: f32) -> Self {
        self.max_global_land_mask = max_mask.clamp(0.01, 1.0);
        self
    }

    #[inline]
    pub fn with_spawn_weight(mut self, weight: f32) -> Self {
        self.spawn_weight = weight.max(0.0);
        self
    }

    /// Returns the `.glb` bytes active for `quality` (falling back to primary `glb_bytes`).
    #[inline]
    pub fn bytes_for_quality(&self, quality: ShipModelQuality) -> &[u8] {
        match quality {
            ShipModelQuality::High => &self.glb_bytes,
            ShipModelQuality::Low => self.low_res_glb_bytes.as_deref().unwrap_or(&self.glb_bytes),
        }
    }

    /// Returns `true` when this asset provides a distinct lightweight `.glb` for [`ShipModelQuality::Low`].
    #[inline]
    pub fn has_distinct_low_res(&self) -> bool {
        self.low_res_glb_bytes.is_some()
    }
}

/// Configuration for [`super::ShipsPlugin`].
#[derive(Debug, Clone, PartialEq)]
pub struct ShipsConfig {
    /// Global deterministic seed controlling ship placement, model selection, speed, and heading.
    pub world_seed: u64,
    /// Active visual quality tier (`High` or `Low`).
    pub quality: ShipModelQuality,
    /// World-locked cell size in metres for [`ShipSeaClass::Coastal`] craft.
    pub coastal_cell_size_m: f64,
    /// Minimum guaranteed pairwise spacing in metres for [`ShipSeaClass::Coastal`] anchors.
    pub coastal_min_spacing_m: f64,
    /// Per-cell deterministic spawn probability for [`ShipSeaClass::Coastal`] craft.
    pub coastal_spawn_probability: f64,
    /// World-locked cell size in metres for [`ShipSeaClass::OpenSea`] vessels.
    pub open_sea_cell_size_m: f64,
    /// Minimum guaranteed pairwise spacing in metres for [`ShipSeaClass::OpenSea`] anchors.
    pub open_sea_min_spacing_m: f64,
    /// Per-cell deterministic spawn probability for [`ShipSeaClass::OpenSea`] vessels.
    pub open_sea_spawn_probability: f64,
    /// Camera altitude in metres above which ships fade out and despawn (zero GPU cost from orbit).
    pub max_camera_altitude_m: f64,
    /// Hard cap on simultaneously active ships around the camera.
    pub max_active_ships: usize,
    /// Global multiplier applied to per-model cruise speeds (`1.0` = slow realistic drift).
    pub speed_scale: f64,
    /// Duration in seconds of the smooth fade-in / fade-out animation when a ship enters view,
    /// reaches its land-distance limit, or finishes its voyage leg (default `2.5` s).
    pub fade_duration_s: f32,
    /// Minimum local water confidence (`SurfaceProximitySample::water_weight`) required for eligibility.
    pub min_water_weight: f32,
    /// Minimum apparent screen size in pixels (`0.0` default = strict 1:1 physical metres).
    pub min_pixel_size: f32,
    /// Whether procedural ships cast directional shadows (`false` by default for high FPS).
    pub cast_shadows: bool,
    /// Max 3D Euclidean distance from camera eye (metres) for full-detail 3D `High` GLB tier.
    pub lod_3d_high_max_m: f64,
    /// Max 3D Euclidean distance from camera eye (metres) for lightweight 3D `Low` GLB tier.
    pub lod_3d_low_max_m: f64,
    /// Max 3D Euclidean distance from camera eye (metres) for 2D 8-angle impostor billboard tier.
    pub lod_impostor_max_m: f64,
    /// Hard cap on simultaneously drawn far 2D ship impostors (1 instanced draw call).
    pub max_impostor_ships: usize,
    /// Straight-line periodic voyage leg length in metres for coastal craft.
    pub leg_length_coastal_m: f64,
    /// Straight-line periodic voyage leg length in metres for open-sea vessels.
    pub leg_length_open_sea_m: f64,
}

impl Default for ShipsConfig {
    fn default() -> Self {
        Self {
            world_seed: 0x5348_4950_5300_0001,
            quality: ShipModelQuality::High,
            coastal_cell_size_m: 850.0,
            coastal_min_spacing_m: 260.0,
            coastal_spawn_probability: 0.55,
            open_sea_cell_size_m: 3_200.0,
            open_sea_min_spacing_m: 1_200.0,
            open_sea_spawn_probability: 0.50,
            max_camera_altitude_m: 45_000.0,
            max_active_ships: 96,
            speed_scale: 1.0,
            fade_duration_s: 2.5,
            min_water_weight: 0.62,
            min_pixel_size: 0.0,
            cast_shadows: false,
            lod_3d_high_max_m: 1_800.0,
            lod_3d_low_max_m: 4_500.0,
            lod_impostor_max_m: 26_000.0,
            max_impostor_ships: MAX_SHIP_IMPOSTORS,
            leg_length_coastal_m: 2_400.0,
            leg_length_open_sea_m: 9_000.0,
        }
    }
}

impl ShipsConfig {
    #[inline]
    pub fn with_quality(mut self, quality: ShipModelQuality) -> Self {
        self.quality = quality;
        self
    }

    #[inline]
    pub fn with_world_seed(mut self, seed: u64) -> Self {
        self.world_seed = seed;
        self
    }

    #[inline]
    pub fn with_max_active_ships(mut self, max_ships: usize) -> Self {
        self.max_active_ships = max_ships;
        self
    }

    #[inline]
    pub fn with_speed_scale(mut self, scale: f64) -> Self {
        self.speed_scale = scale.max(0.0);
        self
    }

    #[inline]
    pub fn with_fade_duration_s(mut self, seconds: f32) -> Self {
        self.fade_duration_s = seconds.max(0.0);
        self
    }

    #[inline]
    pub fn with_max_camera_altitude_m(mut self, max_alt_m: f64) -> Self {
        self.max_camera_altitude_m = max_alt_m.max(1_000.0);
        self
    }
}

/// Read-only snapshot of a currently active ship managed by [`super::ShipsPlugin`].
#[derive(Debug, Clone, PartialEq)]
pub struct ActiveShipInfo {
    /// Deterministic global vessel identifier derived from `(world_seed, GeoCellId, slot)`.
    pub id: u64,
    /// Model name from [`ShipModelAsset::name`].
    pub model_name: String,
    /// Operating sea class.
    pub sea_class: ShipSeaClass,
    /// Instantaneous geodetic position.
    pub position: Geodetic,
    /// Instantaneous compass heading in degrees clockwise from true North.
    pub heading_deg: f64,
    /// Instantaneous horizontal cruise speed in metres per second.
    pub speed_mps: f64,
    /// Current rendered opacity in `[0.0, 1.0]` (`1.0` = solid opaque while cruising).
    pub alpha: f32,
    /// Last sampled Euclidean distance to nearest land in metres, if land exists inside the field.
    pub distance_to_land_m: Option<f32>,
    /// Active mesh quality tier currently bound to this ship's world instances.
    pub quality: ShipModelQuality,
}
