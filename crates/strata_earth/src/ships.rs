//! Optional deterministic ocean traffic plugin (`feature = "ships"`) for `strata_earth`.
//!
//! [`ShipsPlugin`] plugs into [`crate::worker::EarthViewport`] / [`crate::widget::EarthView`]
//! via the general-purpose [`EarthPluginHooks::WORLD_SYNC`] hook and spawns slow-moving,
//! hardware-instanced glTF (`.glb`) ships deterministically from world-locked geodetic grids
//! ([`crate::spatial_seed`]) and live background land-distance fields
//! ([`crate::surface_field::SurfaceDistanceField`]).
//!
//! Key guarantees:
//! - **Caller-supplied models & dual quality tiers**: `strata-earth` itself embeds zero ship
//!   binaries; callers pass [`ShipModelAsset`] entries (each with a primary high-res `.glb` and an
//!   optional lightweight low-res `.glb` switchable live via [`ShipsPlugin::set_quality`]).
//! - **Sea-size & large land-distance gating**: [`ShipSeaClass::Coastal`] vessels cruise bays and
//!   approaches while fading out cleanly far from coastlines; [`ShipSeaClass::OpenSea`] vessels
//!   (cargo/container ships) additionally gate on open-sea land-mask thresholds and larger land
//!   clearance bands so they only appear in bigger seas.
//! - **Smooth transparency fade**: ships smoothly fade alpha `1.0 -> 0.0` before reaching their
//!   land-distance cutoff, voyage-leg endpoints, camera active radius, or high-altitude despawn
//!   threshold — never popping or colliding with land.
//! - **Stateless zoom determinism**: ship IDs, positions, and headings are pure functions of
//!   `(world_seed, GeoCellId, sim_time_s)`. Zooming out despawns instances while keeping pinned
//!   GPU meshes resident; zooming back in deterministically restores the exact same vessels.

use std::any::Any;
use std::collections::{BTreeMap, HashSet};
use std::path::Path;
use std::sync::{Arc, RwLock};

use strata_style::types::Color;

use crate::geodesy::{
    geodetic_distance_m, geodetic_to_ecef, offset_geodetic_enu_m, wrap_longitude, GeoPosition,
    Geodetic, LocalFrame,
};
use crate::plugins::{
    sample_land_mask_at, EarthPlugin, EarthPluginFrameContext, EarthPluginHooks,
    EarthWorldSyncContext,
};
use crate::ship_impostors::{
    bake_ship_impostor_atlas, ShipImpostorAtlas, ShipImpostorFrameInput, ShipImpostorInstance,
    ShipImpostorModelSpec, MAX_SHIP_IMPOSTORS,
};
use crate::spatial_seed::{
    evaluate_linear_drift_pose, geo_gradient_noise, scatter_points_in_radius, seed_range_f64,
    seed_unit_f64, splitmix64, GeoScatterConfig,
};
use crate::surface_field::SurfaceDistanceField;
use crate::world::{
    EarthMaterial, EarthMeshId, EarthObject, EarthObjectId, EarthWorld, GeoOrientation,
    ObjectAnchor,
};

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

/// Caller-supplied ship `.glb` asset descriptor passed into [`ShipsPlugin::new`].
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

/// Configuration for [`ShipsPlugin`].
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

/// Read-only snapshot of a currently active ship managed by [`ShipsPlugin`].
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

#[derive(Debug, Clone)]
struct RegisteredModelTier {
    submeshes: Vec<(EarthMeshId, EarthMaterial)>,
    uniform_scale: f64,
}

#[derive(Debug, Clone, Default)]
struct ModelTierCache {
    high: Option<RegisteredModelTier>,
    low: Option<RegisteredModelTier>,
    high_failed: bool,
    low_failed: bool,
}

#[derive(Debug, Clone)]
struct ActiveShipInstance {
    model_idx: usize,
    quality: ShipModelQuality,
    object_ids: Vec<EarthObjectId>,
    position: Geodetic,
    heading_deg: f64,
    speed_mps: f64,
    /// Linear normalized fade progress in `[0.0, 1.0]` driven by `fade_duration_s`.
    fade_progress: f32,
    /// Rendered eased opacity in `[0.0, 1.0]` (`1.0` = strictly opaque depth-writing pipeline).
    alpha: f32,
    distance_to_land_m: Option<f32>,
}

#[derive(Debug, Clone)]
struct ShipCandidate {
    id: u64,
    model_idx: usize,
    position: Geodetic,
    heading_deg: f64,
    speed_mps: f64,
    target_fade: f32,
    distance_to_land_m: Option<f32>,
    cam_dist_m: f64,
}

#[inline]
fn smoothstep_f32(edge0: f32, edge1: f32, x: f32) -> f32 {
    if (edge1 - edge0).abs() < 1e-6 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn fade_progress_to_alpha(progress: f32) -> f32 {
    let p = progress.clamp(0.0, 1.0);
    if p >= 0.996 {
        1.0
    } else if p <= 0.002 {
        0.0
    } else {
        smoothstep_f32(0.0, 1.0, p)
    }
}

#[inline]
fn scale_material_alpha(base: &EarthMaterial, alpha: f32) -> EarthMaterial {
    let mut mat = base.clone();
    let a = if alpha >= 0.999 {
        base.color.a()
    } else {
        (base.color.a() * alpha).clamp(0.0, 1.0)
    };
    mat.color = Color::rgba(
        (base.color.r().clamp(0.0, 1.0) * 255.0).round() as u8,
        (base.color.g().clamp(0.0, 1.0) * 255.0).round() as u8,
        (base.color.b().clamp(0.0, 1.0) * 255.0).round() as u8,
        (a * 255.0).round() as u8,
    );
    mat
}

/// Checks whether `(lat_deg, lon_deg)` is a valid cruising position for `model` against `field`.
///
/// Returns `Some(distance_to_land_m)` when the point is in valid water, passes the global
/// sea-size land-mask gate, and remains strictly outside `model.land_cutoff_m` from land.
/// Ships cruising in valid water remain 100% solid opaque (`alpha = 1.0`) until crossing a
/// disappearance trigger, at which point they animate smoothly out over `fade_duration_s`.
pub(crate) fn evaluate_ship_water_and_land_eligibility(
    model: &ShipModelAsset,
    min_water_weight: f32,
    field: &SurfaceDistanceField,
    lat_deg: f64,
    lon_deg: f64,
) -> Option<Option<f32>> {
    let prox = field.sample(lat_deg, lon_deg)?;
    if prox.water_weight < min_water_weight.clamp(0.05, 0.99) {
        return None;
    }

    let global_land = sample_land_mask_at(lat_deg, lon_deg);
    if global_land > model.max_global_land_mask.clamp(0.01, 1.0) {
        return None;
    }

    let cutoff_m = model.land_cutoff_m.max(0.0);
    match prox.distance_to_land_m {
        Some(dist_m) if dist_m > cutoff_m => Some(Some(dist_m)),
        Some(_) => None,
        None => {
            if !field.has_land() {
                Some(None)
            } else {
                None
            }
        }
    }
}

/// First-class `strata_earth` plugin spawning deterministic, slow-moving ocean ships from
/// caller-supplied `.glb` models with automatic land-distance transparency fading.
struct CachedScatterBucket {
    key: (i64, i64, u32, u8),
    samples: Vec<crate::spatial_seed::GeoScatterSample>,
}

pub struct ShipsPlugin {
    enabled: bool,
    models: Vec<ShipModelAsset>,
    config: ShipsConfig,
    tier_caches: Vec<ModelTierCache>,
    active: BTreeMap<u64, ActiveShipInstance>,
    impostor_atlas: Option<Arc<ShipImpostorAtlas>>,
    impostor_frame: Arc<RwLock<ShipImpostorFrameInput>>,
    active_impostors: usize,
    scatter_cache_coastal: Option<CachedScatterBucket>,
    scatter_cache_open_sea: Option<CachedScatterBucket>,
}

impl ShipsPlugin {
    /// Stable [`EarthPlugin::id`] for [`ShipsPlugin`].
    pub const ID: &'static str = "ships";

    /// Creates a new [`ShipsPlugin`] from caller-supplied [`ShipModelAsset`] entries and [`ShipsConfig`].
    pub fn new(models: Vec<ShipModelAsset>, config: ShipsConfig) -> Self {
        let n = models.len();
        Self {
            enabled: true,
            models,
            config,
            tier_caches: vec![ModelTierCache::default(); n],
            active: BTreeMap::new(),
            impostor_atlas: None,
            impostor_frame: Arc::new(RwLock::new(ShipImpostorFrameInput::default())),
            active_impostors: 0,
            scatter_cache_coastal: None,
            scatter_cache_open_sea: None,
        }
    }

    /// Returns the shared live far-tier impostor frame handle consumed by `EarthGpuExtension`.
    #[inline]
    pub fn impostor_frame_handle(&self) -> Arc<RwLock<ShipImpostorFrameInput>> {
        Arc::clone(&self.impostor_frame)
    }

    /// Returns a snapshot of the current far-tier 2D impostor frame.
    pub fn impostor_frame(&self) -> ShipImpostorFrameInput {
        self.impostor_frame
            .read()
            .map(|g| g.clone())
            .unwrap_or_default()
    }

    /// Returns the number of far-tier (`4.5–26 km`) 2D impostor ships active this frame.
    #[inline]
    pub fn active_impostor_count(&self) -> usize {
        self.active_impostors
    }

    fn ensure_impostor_atlas(&mut self) -> Option<Arc<ShipImpostorAtlas>> {
        if let Some(ref existing) = self.impostor_atlas {
            return Some(Arc::clone(existing));
        }
        if self.models.is_empty() {
            return None;
        }
        let specs: Vec<ShipImpostorModelSpec> = self
            .models
            .iter()
            .map(|m| ShipImpostorModelSpec {
                glb_bytes: m
                    .low_res_glb_bytes
                    .clone()
                    .unwrap_or_else(|| Arc::clone(&m.glb_bytes)),
                target_length_m: m.target_length_m,
                waterline_y_norm: m.waterline_y_norm,
                bow_heading_offset_deg: m.bow_heading_offset_deg,
            })
            .collect();
        let atlas = Arc::new(bake_ship_impostor_atlas(&specs));
        self.impostor_atlas = Some(Arc::clone(&atlas));
        Some(atlas)
    }

    /// Returns the active [`ShipsConfig`].
    #[inline]
    pub fn config(&self) -> &ShipsConfig {
        &self.config
    }

    /// Replaces the [`ShipsConfig`] cleanly (applied on the next `on_world_sync`).
    pub fn set_config(&mut self, config: ShipsConfig) {
        self.config = config;
    }

    /// Returns the active [`ShipModelQuality`] tier (`High` or `Low`).
    #[inline]
    pub fn quality(&self) -> ShipModelQuality {
        self.config.quality
    }

    /// Switches active ships between [`ShipModelQuality::High`] and [`ShipModelQuality::Low`]
    /// on the next frame sync without altering ship IDs, poses, or alpha.
    pub fn set_quality(&mut self, quality: ShipModelQuality) {
        self.config.quality = quality;
    }

    /// Returns the configured ship model catalog.
    #[inline]
    pub fn models(&self) -> &[ShipModelAsset] {
        &self.models
    }

    /// Returns the number of ships currently active in [`EarthWorld`].
    #[inline]
    pub fn active_ship_count(&self) -> usize {
        self.active.len()
    }

    /// Returns a deterministic sorted snapshot of all currently active ships.
    pub fn active_ships_snapshot(&self) -> Vec<ActiveShipInfo> {
        self.active
            .iter()
            .filter_map(|(&id, inst)| {
                let model = self.models.get(inst.model_idx)?;
                Some(ActiveShipInfo {
                    id,
                    model_name: model.name.clone(),
                    sea_class: model.sea_class,
                    position: inst.position,
                    heading_deg: inst.heading_deg,
                    speed_mps: inst.speed_mps,
                    alpha: inst.alpha,
                    distance_to_land_m: inst.distance_to_land_m,
                    quality: inst.quality,
                })
            })
            .collect()
    }

    fn ensure_model_tier_registered(
        &mut self,
        model_idx: usize,
        quality: ShipModelQuality,
        world: &mut EarthWorld,
    ) -> Option<RegisteredModelTier> {
        let model = self.models.get(model_idx)?;
        // If no distinct Low-res asset was provided, share the High-res tier directly.
        let effective_quality = match quality {
            ShipModelQuality::Low if !model.has_distinct_low_res() => ShipModelQuality::High,
            q => q,
        };
        let cache = self.tier_caches.get_mut(model_idx)?;

        let (slot, failed_flag) = match effective_quality {
            ShipModelQuality::High => (&mut cache.high, &mut cache.high_failed),
            ShipModelQuality::Low => (&mut cache.low, &mut cache.low_failed),
        };

        if let Some(existing) = slot.as_ref() {
            if !existing.submeshes.is_empty()
                && existing
                    .submeshes
                    .iter()
                    .all(|(mid, _)| world.has_mesh(*mid))
            {
                return Some(existing.clone());
            }
            // World was cleared externally — re-register pinned meshes cleanly.
            *slot = None;
            *failed_flag = false;
        }
        if *failed_flag {
            return None;
        }

        let bytes = model.bytes_for_quality(effective_quality);
        match world.register_glb_submeshes_with_materials(
            bytes,
            1.0,
            ObjectAnchor::Waterline(model.waterline_y_norm),
        ) {
            Ok(submeshes) if !submeshes.is_empty() => {
                let mut min_x = f32::INFINITY;
                let mut max_x = f32::NEG_INFINITY;
                let mut min_y = f32::INFINITY;
                let mut max_y = f32::NEG_INFINITY;
                for (mid, _) in &submeshes {
                    if let Some((lo, hi)) = world.mesh_local_bounds(*mid) {
                        min_x = min_x.min(lo[0]);
                        max_x = max_x.max(hi[0]);
                        min_y = min_y.min(lo[1]);
                        max_y = max_y.max(hi[1]);
                    }
                }
                let span_x = (max_x - min_x).max(0.0) as f64;
                let span_y = (max_y - min_y).max(0.0) as f64;
                let horiz_extent = span_x.max(span_y);
                let uniform_scale = if horiz_extent.is_finite() && horiz_extent > 1e-4 {
                    model.target_length_m.max(0.5) / horiz_extent
                } else {
                    model.target_length_m.max(0.5)
                };
                let tier = RegisteredModelTier {
                    submeshes,
                    uniform_scale,
                };
                *slot = Some(tier.clone());
                Some(tier)
            }
            _ => {
                *failed_flag = true;
                None
            }
        }
    }

    fn pick_model_index(&self, sea_class: ShipSeaClass, seed: u64) -> Option<usize> {
        let mut total_w = 0.0f64;
        for m in &self.models {
            if m.sea_class == sea_class && m.spawn_weight > 0.0 {
                total_w += m.spawn_weight as f64;
            }
        }
        if total_w <= 0.0 {
            return None;
        }
        let target = seed_unit_f64(splitmix64(seed ^ 0xA1B2_C3D4_E5F6_0001)) * total_w;
        let mut acc = 0.0f64;
        let mut last_valid = None;
        for (idx, m) in self.models.iter().enumerate() {
            if m.sea_class == sea_class && m.spawn_weight > 0.0 {
                last_valid = Some(idx);
                acc += m.spawn_weight as f64;
                if target < acc {
                    return Some(idx);
                }
            }
        }
        last_valid
    }

    fn collect_class_candidates(
        &mut self,
        sea_class: ShipSeaClass,
        query: &CandidateQuery<'_>,
        out: &mut Vec<ShipCandidate>,
    ) {
        let has_any = self
            .models
            .iter()
            .any(|m| m.sea_class == sea_class && m.spawn_weight > 0.0);
        if !has_any {
            return;
        }

        let (scatter_cfg, base_leg_len_m, class_salt) = match sea_class {
            ShipSeaClass::Coastal => (
                GeoScatterConfig {
                    world_seed: splitmix64(self.config.world_seed ^ 0x434F_4153_5441_4C01),
                    cell_size_m: self.config.coastal_cell_size_m.max(100.0),
                    subdivisions: 1,
                    min_spacing_m: self.config.coastal_min_spacing_m.max(20.0),
                    jitter: 0.78,
                    density_noise_wavelength_m: 4_500.0,
                    density_octaves: 3,
                    density_threshold: 0.30,
                    spawn_probability: self.config.coastal_spawn_probability.clamp(0.0, 1.0),
                },
                self.config.leg_length_coastal_m.max(250.0),
                0x1111_0000_0000_0001u64,
            ),
            ShipSeaClass::OpenSea => (
                GeoScatterConfig {
                    world_seed: splitmix64(self.config.world_seed ^ 0x4F50_454E_5345_4102),
                    cell_size_m: self.config.open_sea_cell_size_m.max(250.0),
                    subdivisions: 1,
                    min_spacing_m: self.config.open_sea_min_spacing_m.max(80.0),
                    jitter: 0.76,
                    density_noise_wavelength_m: 14_000.0,
                    density_octaves: 2,
                    density_threshold: 0.28,
                    spawn_probability: self.config.open_sea_spawn_probability.clamp(0.0, 1.0),
                },
                self.config.leg_length_open_sea_m.max(600.0),
                0x2222_0000_0000_0002u64,
            ),
        };

        let max_half_leg_m = base_leg_len_m * 0.58;
        let query_radius_m = query.active_radius_m + max_half_leg_m;

        // Quantize scatter query bucket (~250 m for coastal, ~800 m for open sea) so hovering /
        // slowly orbiting reuses the candidate lattice with zero per-frame scatter churn.
        let q_step_m = match sea_class {
            ShipSeaClass::Coastal => 250.0,
            ShipSeaClass::OpenSea => 800.0,
        };
        let q_lat_step = (q_step_m / crate::geodesy::wgs84::A).to_degrees().max(1e-5);
        let q_lat_i = (query.anchor.lat_deg / q_lat_step).round() as i64;
        let q_lon_i = (query.anchor.lon_deg / q_lat_step).round() as i64;
        let q_rad_u = ((query_radius_m / q_step_m).ceil() as u32).max(1);
        let class_tag = match sea_class {
            ShipSeaClass::Coastal => 0u8,
            ShipSeaClass::OpenSea => 1u8,
        };
        let bucket_key = (q_lat_i, q_lon_i, q_rad_u, class_tag);
        let cache_slot = match sea_class {
            ShipSeaClass::Coastal => &mut self.scatter_cache_coastal,
            ShipSeaClass::OpenSea => &mut self.scatter_cache_open_sea,
        };
        let samples = if let Some(ref hit) = *cache_slot {
            if hit.key == bucket_key {
                hit.samples.clone()
            } else {
                let fresh = scatter_points_in_radius(
                    (q_lat_i as f64) * q_lat_step,
                    wrap_longitude((q_lon_i as f64) * q_lat_step),
                    (q_rad_u as f64) * q_step_m + q_step_m,
                    &scatter_cfg,
                );
                *cache_slot = Some(CachedScatterBucket {
                    key: bucket_key,
                    samples: fresh.clone(),
                });
                fresh
            }
        } else {
            let fresh = scatter_points_in_radius(
                (q_lat_i as f64) * q_lat_step,
                wrap_longitude((q_lon_i as f64) * q_lat_step),
                (q_rad_u as f64) * q_step_m + q_step_m,
                &scatter_cfg,
            );
            *cache_slot = Some(CachedScatterBucket {
                key: bucket_key,
                samples: fresh.clone(),
            });
            fresh
        };

        let lane_seed = splitmix64(self.config.world_seed ^ 0x4C41_4E45_4844_4700 ^ class_salt);
        let fade_s = self.config.fade_duration_s.max(0.0) as f64;

        for sample in samples {
            let Some(model_idx) = self.pick_model_index(sea_class, sample.seed) else {
                continue;
            };
            let model = &self.models[model_idx];

            // Coherent regional shipping-lane heading from 3D ECEF gradient noise + bidirectional traffic.
            let macro_noise = geo_gradient_noise(
                sample.position.lat_deg,
                sample.position.lon_deg,
                18_000.0,
                lane_seed,
            ) as f64;
            let local_jitter_deg =
                seed_range_f64(splitmix64(sample.seed ^ 0x4844_474A_4954_0001), -32.0, 32.0);
            let reverse_lane = if (splitmix64(sample.seed ^ 0x5245_564C_414E_4502) & 1) == 0 {
                0.0
            } else {
                180.0
            };
            let initial_heading_deg =
                (macro_noise * 180.0 + local_jitter_deg + reverse_lane).rem_euclid(360.0);

            let speed_lo = model.speed_range_mps[0].max(0.0);
            let speed_hi = model.speed_range_mps[1].max(speed_lo);
            let speed_mps = seed_range_f64(
                splitmix64(sample.seed ^ 0x5350_4545_4400_0003),
                speed_lo,
                speed_hi,
            ) * self.config.speed_scale.max(0.0);

            let leg_scale =
                seed_range_f64(splitmix64(sample.seed ^ 0x4C45_4753_4341_4C04), 0.85, 1.15);
            let leg_len_m = (base_leg_len_m * leg_scale).max(200.0);
            let phase0 = seed_unit_f64(splitmix64(sample.seed ^ 0x5048_4153_4500_0005));

            // Stateless periodic progress along the straight voyage leg centered on `sample.position`.
            // Mixing `leg_cycle` into `ship_id` ensures a departing vessel fades out cleanly at the
            // end of leg N while the next vessel spawns as a distinct entity fading in at leg N+1
            // (never teleporting an active ship across `leg_len_m`).
            let raw_cycles = phase0 + (speed_mps * query.sim_time_s) / leg_len_m;
            let leg_cycle = raw_cycles.floor() as i64;
            let u = raw_cycles - (leg_cycle as f64);
            let signed_dist_m = (u - 0.5) * leg_len_m;
            let pose = evaluate_linear_drift_pose(
                sample.position,
                initial_heading_deg,
                1.0,
                signed_dist_m,
            );

            // True 3D Euclidean distance from camera eye ECEF so ships stream seamlessly around
            // the viewer (including a 360-deg close safety ring) rather than orbiting only the pivot.
            let pos_ecef = geodetic_to_ecef(Geodetic::new(
                pose.position.lat_deg,
                pose.position.lon_deg,
                0.0,
            ));
            let dx = pos_ecef.x - query.eye_ecef[0];
            let dy = pos_ecef.y - query.eye_ecef[1];
            let dz = pos_ecef.z - query.eye_ecef[2];
            let cam_dist_m = (dx * dx + dy * dy + dz * dz).sqrt();
            if cam_dist_m > query.active_radius_m {
                continue;
            }
            // Keep 360-deg omnidirectional safety ring (0..3.5 km) around the camera eye; beyond
            // that, also enforce anchor distance so far impostors concentrate ahead of the viewer.
            let anchor_dist_m = geodetic_distance_m(query.anchor, pose.position);
            if cam_dist_m > 3_500.0 && anchor_dist_m > query.active_radius_m {
                continue;
            }

            let dist_to_land_m = if let Some(d) = evaluate_ship_water_and_land_eligibility(
                model,
                self.config.min_water_weight,
                query.field,
                pose.position.lat_deg,
                pose.position.lon_deg,
            ) {
                d
            } else if cam_dist_m >= query.impostor_start_m {
                // Far-tier (4.5..26 km) open-sea impostors beyond the local coastal SDF window:
                // verify deep pelagic water via global Natural Earth land mask.
                let gm = sample_land_mask_at(pose.position.lat_deg, pose.position.lon_deg);
                if gm <= model.max_global_land_mask.min(0.16) {
                    Some((model.land_fade_start_m.max(2_000.0)) + 500.0)
                } else {
                    continue;
                }
            } else {
                continue;
            };

            // Strictly solid (`1.0`) throughout the entire cruise; only ramps during the brief
            // `fade_duration_s` (~2.5s) arrival/departure window at voyage leg endpoints.
            let leg_duration_s = leg_len_m / speed_mps.max(0.1);
            let elapsed_s = u * leg_duration_s;
            let remaining_s = (1.0 - u) * leg_duration_s;
            let target_fade = if fade_s > 1e-3 && remaining_s < fade_s {
                (remaining_s / fade_s).clamp(0.0, 1.0) as f32
            } else if fade_s > 1e-3 && elapsed_s < fade_s {
                (elapsed_s / fade_s).clamp(0.0, 1.0) as f32
            } else {
                1.0
            };
            if target_fade <= 0.005 {
                continue;
            }

            // Combine class salt, scatter sample id, and leg cycle so IDs are unique and deterministic.
            let ship_id = splitmix64(
                sample.id ^ class_salt ^ (leg_cycle as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
            );
            out.push(ShipCandidate {
                id: ship_id,
                model_idx,
                position: pose.position,
                heading_deg: pose.heading_deg,
                speed_mps,
                target_fade,
                distance_to_land_m: dist_to_land_m,
                cam_dist_m,
            });
        }
    }

    fn clear_impostors(&mut self) -> bool {
        let had = self.active_impostors > 0;
        self.active_impostors = 0;
        if let Ok(mut g) = self.impostor_frame.write() {
            if !g.instances.is_empty() {
                g.instances = Arc::new(Vec::new());
            }
        }
        had
    }

    fn despawn_all_ships(&mut self, world: &mut EarthWorld) -> bool {
        let cleared_imp = self.clear_impostors();
        if self.active.is_empty() {
            return cleared_imp;
        }
        for (_, inst) in std::mem::take(&mut self.active) {
            for oid in inst.object_ids {
                let _ = world.remove(oid);
            }
        }
        true
    }
}

struct CandidateQuery<'a> {
    anchor: Geodetic,
    eye_ecef: [f64; 3],
    active_radius_m: f64,
    impostor_start_m: f64,
    sim_time_s: f64,
    field: &'a SurfaceDistanceField,
}

impl EarthPlugin for ShipsPlugin {
    fn id(&self) -> &'static str {
        Self::ID
    }

    fn hooks(&self) -> EarthPluginHooks {
        EarthPluginHooks::TICK | EarthPluginHooks::WORLD_SYNC
    }

    fn is_enabled(&self) -> bool {
        self.enabled
    }

    fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    fn requires_surface_distance_field(&self) -> bool {
        self.enabled && !self.models.is_empty()
    }

    fn wants_animation_tick(&self, ctx: &EarthPluginFrameContext<'_>) -> bool {
        self.enabled
            && !self.models.is_empty()
            && (ctx.altitude_m <= self.config.max_camera_altitude_m || !self.active.is_empty())
    }

    fn on_world_sync(&mut self, ctx: &mut EarthWorldSyncContext<'_>) -> bool {
        if !self.enabled || self.models.is_empty() || self.config.max_active_ships == 0 {
            return self.despawn_all_ships(ctx.world);
        }

        let fade_dur = self.config.fade_duration_s.max(0.0);
        let fade_step = if ctx.dt_s > 0.0 && fade_dur > 1e-4 {
            ((ctx.dt_s as f32) / fade_dur).clamp(0.0, 1.0)
        } else {
            1.0
        };

        let far_orbit = ctx.altitude_m > self.config.max_camera_altitude_m * 1.5;
        if far_orbit || (ctx.altitude_m > self.config.max_camera_altitude_m && fade_step >= 1.0) {
            return self.despawn_all_ships(ctx.world);
        }

        let Some(field) = ctx.surface_field else {
            return false;
        };

        let lod_high_max = self.config.lod_3d_high_max_m.max(200.0);
        let lod_low_max = self.config.lod_3d_low_max_m.max(lod_high_max);
        let lod_imp_max = self.config.lod_impostor_max_m.max(lod_low_max);
        let crossfade_lo = (lod_low_max - 300.0).max(0.0);
        let crossfade_hi = lod_low_max;

        let mut all_candidates = Vec::new();
        if ctx.altitude_m <= self.config.max_camera_altitude_m && field.has_water() {
            // Anchor around camera eye advanced forward along horizontal camera look direction.
            let eye_ground = Geodetic::new(
                ctx.camera_eye_geo.lat_deg.clamp(-84.5, 84.5),
                wrap_longitude(ctx.camera_eye_geo.lon_deg),
                0.0,
            );
            let eye_lf = LocalFrame::at(eye_ground.lat_deg, eye_ground.lon_deg);
            let fe = ctx.camera_forward_ecef[0] * eye_lf.east.x
                + ctx.camera_forward_ecef[1] * eye_lf.east.y
                + ctx.camera_forward_ecef[2] * eye_lf.east.z;
            let fn_ = ctx.camera_forward_ecef[0] * eye_lf.north.x
                + ctx.camera_forward_ecef[1] * eye_lf.north.y
                + ctx.camera_forward_ecef[2] * eye_lf.north.z;
            let fu = ctx.camera_forward_ecef[0] * eye_lf.up.x
                + ctx.camera_forward_ecef[1] * eye_lf.up.y
                + ctx.camera_forward_ecef[2] * eye_lf.up.z;
            let horiz = fe.hypot(fn_);
            let active_radius_m = lod_imp_max
                .max((field.half_span_m() as f64) * 0.94)
                .clamp(2_500.0, 28_000.0);
            let anchor = if horiz > 1e-4 {
                let tan_tilt = (horiz / (-fu).max(0.22)).clamp(0.0, 4.5);
                let lead_m =
                    (ctx.altitude_m.max(2.0) * tan_tilt).clamp(0.0, active_radius_m * 0.36);
                let shifted = offset_geodetic_enu_m(
                    eye_ground,
                    (fe / horiz) * lead_m,
                    (fn_ / horiz) * lead_m,
                    0.0,
                );
                Geodetic::new(
                    shifted.lat_deg.clamp(-84.5, 84.5),
                    wrap_longitude(shifted.lon_deg),
                    0.0,
                )
            } else {
                eye_ground
            };

            let query = CandidateQuery {
                anchor,
                eye_ecef: ctx.camera_eye_ecef,
                active_radius_m,
                impostor_start_m: crossfade_lo,
                sim_time_s: ctx.sim_time_s,
                field,
            };
            self.collect_class_candidates(ShipSeaClass::Coastal, &query, &mut all_candidates);
            self.collect_class_candidates(ShipSeaClass::OpenSea, &query, &mut all_candidates);
            all_candidates
                .sort_by(|a, b| a.cam_dist_m.total_cmp(&b.cam_dist_m).then(a.id.cmp(&b.id)));
        }

        // Partition candidates seamlessly into 3D vessels (`<= crossfade_hi`) and far 2D impostors
        // (`>= crossfade_lo`, with smooth crossfade across `4.2–4.7 km` and horizon fade `23–26 km`).
        let mut candidates_3d = Vec::new();
        let mut impostor_list = Vec::new();
        let atlas_opt = if self.config.max_impostor_ships > 0 {
            self.ensure_impostor_atlas()
        } else {
            None
        };
        let outer_fade_start = (lod_imp_max - 3_000.0).max(crossfade_hi + 100.0);

        for cand in all_candidates {
            // Tier 1 & Tier 2: 3D High (0..1.8 km) + 3D Low (1.8..4.5 km) stay 100% solid opaque
            // while cruising; at `> lod_low_max`, the 2D impostor has already ramped to 1.0 behind it.
            if cand.cam_dist_m <= lod_low_max && candidates_3d.len() < self.config.max_active_ships
            {
                candidates_3d.push(cand.clone());
            }
            // Tier 3: GPU 2D 8-angle impostor billboard (4.2..26 km, up to 250 vessels in 1 draw call).
            if lod_imp_max > lod_low_max
                && cand.cam_dist_m >= crossfade_lo
                && cand.cam_dist_m <= lod_imp_max
                && impostor_list.len() < self.config.max_impostor_ships.min(MAX_SHIP_IMPOSTORS)
            {
                if let Some(ref atlas) = atlas_opt {
                    if let Some(meta) = atlas.models.get(cand.model_idx) {
                        let in_fade = ((cand.cam_dist_m - crossfade_lo)
                            / (crossfade_hi - crossfade_lo).max(1.0))
                        .clamp(0.0, 1.0) as f32;
                        let out_fade = if cand.cam_dist_m > outer_fade_start {
                            ((lod_imp_max - cand.cam_dist_m)
                                / (lod_imp_max - outer_fade_start).max(1.0))
                            .clamp(0.0, 1.0) as f32
                        } else {
                            1.0
                        };
                        let alpha = cand.target_fade * in_fade * out_fade;
                        if alpha > 0.01 {
                            let model = &self.models[cand.model_idx];
                            let pos_ecef = geodetic_to_ecef(Geodetic::new(
                                cand.position.lat_deg,
                                cand.position.lon_deg,
                                0.0,
                            ));
                            impostor_list.push(ShipImpostorInstance {
                                ecef_pos: [pos_ecef.x, pos_ecef.y, pos_ecef.z],
                                heading_deg: ((cand.heading_deg + model.bow_heading_offset_deg)
                                    .rem_euclid(360.0))
                                    as f32,
                                model_row: meta.row_index,
                                width_m: meta.full_width_m,
                                height_m: meta.above_water_height_m,
                                length_m: meta.length_m,
                                alpha,
                                speed_mps: cand.speed_mps as f32,
                            });
                        }
                    }
                }
            }
        }

        // Publish far-tier impostors lock-minimally for `EarthGpuExtension`.
        let prev_imp = self.active_impostors;
        self.active_impostors = impostor_list.len();
        if let Ok(mut g) = self.impostor_frame.write() {
            g.atlas = atlas_opt;
            g.instances = Arc::new(impostor_list);
            g.map_2d_morph = ctx.low_level.map_2d_morph;
        }

        let mut dirty = prev_imp != self.active_impostors || self.active_impostors > 0;
        let mut seen_ids = HashSet::with_capacity(candidates_3d.len());

        for cand in candidates_3d {
            seen_ids.insert(cand.id);
            // Distance-driven 3D LOD: High within `lod_3d_high_max_m` (unless forced Low), Low beyond.
            let desired_quality = match self.config.quality {
                ShipModelQuality::Low => ShipModelQuality::Low,
                ShipModelQuality::High => {
                    if cand.cam_dist_m <= lod_high_max {
                        ShipModelQuality::High
                    } else {
                        ShipModelQuality::Low
                    }
                }
            };
            let Some(tier) =
                self.ensure_model_tier_registered(cand.model_idx, desired_quality, ctx.world)
            else {
                continue;
            };
            let model = &self.models[cand.model_idx];
            let geo_pos = GeoPosition::sea_level(
                cand.position.lat_deg,
                cand.position.lon_deg,
                model.draft_offset_m,
            );
            let orient = GeoOrientation::heading(
                (cand.heading_deg + model.bow_heading_offset_deg).rem_euclid(360.0),
            );

            // Verify existing instance is still present in EarthWorld and matches desired quality & model.
            let need_respawn = match self.active.get(&cand.id) {
                Some(existing) => {
                    existing.model_idx != cand.model_idx
                        || existing.quality != desired_quality
                        || existing.object_ids.len() != tier.submeshes.len()
                        || existing
                            .object_ids
                            .iter()
                            .any(|oid| ctx.world.get(*oid).is_none())
                }
                None => true,
            };

            if need_respawn {
                let prev_progress = if let Some(old) = self.active.remove(&cand.id) {
                    for oid in old.object_ids {
                        let _ = ctx.world.remove(oid);
                    }
                    Some(old.fade_progress)
                } else {
                    None
                };
                let next_progress = match prev_progress {
                    Some(pp) => {
                        if cand.target_fade >= pp {
                            (pp + fade_step).min(cand.target_fade)
                        } else {
                            (pp - fade_step).max(cand.target_fade)
                        }
                    }
                    None => {
                        if fade_step >= 1.0 {
                            cand.target_fade
                        } else {
                            fade_step.min(cand.target_fade)
                        }
                    }
                };
                let next_alpha = fade_progress_to_alpha(next_progress);
                let mut object_ids = Vec::with_capacity(tier.submeshes.len());
                for (mesh_id, base_mat) in &tier.submeshes {
                    let obj = EarthObject::instanced(geo_pos, *mesh_id)
                        .with_orientation(orient)
                        .with_uniform_scale(tier.uniform_scale)
                        .with_material(scale_material_alpha(base_mat, next_alpha))
                        .with_min_pixel_size(self.config.min_pixel_size)
                        .with_cast_shadows(self.config.cast_shadows)
                        .with_pickable(false);
                    object_ids.push(ctx.world.spawn(obj));
                }
                self.active.insert(
                    cand.id,
                    ActiveShipInstance {
                        model_idx: cand.model_idx,
                        quality: desired_quality,
                        object_ids,
                        position: cand.position,
                        heading_deg: cand.heading_deg,
                        speed_mps: cand.speed_mps,
                        fade_progress: next_progress,
                        alpha: next_alpha,
                        distance_to_land_m: cand.distance_to_land_m,
                    },
                );
                dirty = true;
            } else if let Some(inst) = self.active.get_mut(&cand.id) {
                let next_progress = if cand.target_fade >= inst.fade_progress {
                    (inst.fade_progress + fade_step).min(cand.target_fade)
                } else {
                    (inst.fade_progress - fade_step).max(cand.target_fade)
                };
                let next_alpha = fade_progress_to_alpha(next_progress);
                let pos_changed = (inst.position.lat_deg - cand.position.lat_deg).abs() > 1e-9
                    || (inst.position.lon_deg - cand.position.lon_deg).abs() > 1e-9
                    || (inst.heading_deg - cand.heading_deg).abs() > 1e-4;
                let alpha_changed = (inst.alpha - next_alpha).abs() > 1e-4;

                if pos_changed || alpha_changed {
                    for (&oid, (_, base_mat)) in inst.object_ids.iter().zip(tier.submeshes.iter()) {
                        if pos_changed {
                            let _ = ctx.world.set_pose(oid, geo_pos, orient);
                        }
                        if alpha_changed {
                            let _ = ctx
                                .world
                                .set_material(oid, scale_material_alpha(base_mat, next_alpha));
                        }
                    }
                    inst.position = cand.position;
                    inst.heading_deg = cand.heading_deg;
                    inst.speed_mps = cand.speed_mps;
                    inst.fade_progress = next_progress;
                    inst.alpha = next_alpha;
                    inst.distance_to_land_m = cand.distance_to_land_m;
                    dirty = true;
                } else {
                    inst.fade_progress = next_progress;
                }
            }
        }

        // Smoothly fade out ships over `fade_duration_s` (~2.5s) once they cross their land limit,
        // finish their leg, leave active range, or zoom past altitude limit, while gently gliding.
        let stale_ids: Vec<u64> = self
            .active
            .keys()
            .copied()
            .filter(|id| !seen_ids.contains(id))
            .collect();

        for id in stale_ids {
            let remove_now = if let Some(inst) = self.active.get_mut(&id) {
                let next_progress = if fade_step >= 1.0 {
                    0.0
                } else {
                    (inst.fade_progress - fade_step).max(0.0)
                };
                let next_alpha = fade_progress_to_alpha(next_progress);
                if next_alpha <= 0.002 {
                    true
                } else {
                    // Continue gliding gently along current heading while dissolving so the vessel
                    // never freezes abruptly mid-fade.
                    if ctx.dt_s > 0.0 && inst.speed_mps > 0.0 {
                        let rad = inst.heading_deg.to_radians();
                        let step_m = inst.speed_mps * ctx.dt_s;
                        inst.position = offset_geodetic_enu_m(
                            inst.position,
                            step_m * rad.sin(),
                            step_m * rad.cos(),
                            0.0,
                        );
                    }
                    inst.fade_progress = next_progress;
                    inst.alpha = next_alpha;
                    let model_idx = inst.model_idx;
                    let quality = inst.quality;
                    let oids = inst.object_ids.clone();
                    let next_pos = inst.position;
                    let next_hdg = inst.heading_deg;
                    if let Some(tier) =
                        self.ensure_model_tier_registered(model_idx, quality, ctx.world)
                    {
                        let model = &self.models[model_idx];
                        let geo_pos = GeoPosition::sea_level(
                            next_pos.lat_deg,
                            next_pos.lon_deg,
                            model.draft_offset_m,
                        );
                        let orient = GeoOrientation::heading(
                            (next_hdg + model.bow_heading_offset_deg).rem_euclid(360.0),
                        );
                        for (&oid, (_, base_mat)) in oids.iter().zip(tier.submeshes.iter()) {
                            let _ = ctx.world.set_pose(oid, geo_pos, orient);
                            let _ = ctx
                                .world
                                .set_material(oid, scale_material_alpha(base_mat, next_alpha));
                        }
                    }
                    dirty = true;
                    false
                }
            } else {
                false
            };

            if remove_now {
                if let Some(removed) = self.active.remove(&id) {
                    for oid in removed.object_ids {
                        let _ = ctx.world.remove(oid);
                    }
                    dirty = true;
                }
            }
        }

        dirty
    }

    fn on_world_cleanup(&mut self, world: &mut EarthWorld) -> bool {
        self.despawn_all_ships(world)
    }

    fn as_any(&self) -> Option<&dyn Any> {
        Some(self)
    }

    fn as_any_mut(&mut self) -> Option<&mut dyn Any> {
        Some(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_synthetic_coast_field(center: Geodetic, half_span_m: f32) -> SurfaceDistanceField {
        // 128x128 water mask: west 25% is land (water = 0.0), east 75% is open water (water = 1.0).
        let w = 128usize;
        let h = 128usize;
        let mut mask = vec![1.0f32; w * h];
        for y in 0..h {
            for x in 0..32 {
                mask[y * w + x] = 0.0;
            }
        }
        SurfaceDistanceField::from_water_mask(center, half_span_m, w, h, &mask)
    }

    #[test]
    fn coastal_and_open_sea_land_distance_limits_are_strict() {
        // Mid-Pacific location (0°N, -150°W) where global Natural Earth land mask is strictly 0.0.
        let center = Geodetic::new(0.0, -150.0, 0.0);
        let field = make_synthetic_coast_field(center, 4_000.0);

        let coastal = ShipModelAsset::coastal_preset("sailboat", Vec::<u8>::new())
            .with_land_fade_band(250.0, 450.0);
        let container = ShipModelAsset::open_sea_preset("container_ship", Vec::<u8>::new())
            .with_land_fade_band(1_400.0, 2_200.0)
            .with_max_global_land_mask(0.25);

        // Rightmost land cell center is x = 31 -> east = -4000 + 31.5 * (8000 / 128) = -2031.25 m.
        let shore_east_m = -4_000.0 + 31.5 * (8_000.0 / 128.0);
        for dist_from_shore_m in [100.0, 240.0, 350.0, 500.0, 1_200.0, 1_800.0, 2_500.0] {
            let east_m = shore_east_m + dist_from_shore_m;
            let pt = crate::geodesy::offset_geodetic_enu_m(center, east_m, 0.0, 0.0);
            let coastal_ok = evaluate_ship_water_and_land_eligibility(
                &coastal, 0.62, &field, pt.lat_deg, pt.lon_deg,
            )
            .is_some();
            let container_ok = evaluate_ship_water_and_land_eligibility(
                &container, 0.62, &field, pt.lat_deg, pt.lon_deg,
            )
            .is_some();

            if dist_from_shore_m <= 240.0 {
                assert!(
                    !coastal_ok,
                    "coastal ship must be rejected within 250m cutoff"
                );
            }
            if dist_from_shore_m >= 350.0 {
                assert!(
                    coastal_ok,
                    "coastal ship must be eligible beyond 250m cutoff"
                );
            }
            if dist_from_shore_m <= 1_200.0 {
                assert!(
                    !container_ok,
                    "container ship must be rejected within 1400m cutoff"
                );
            }
            if dist_from_shore_m >= 1_800.0 {
                assert!(
                    container_ok,
                    "container ship must be eligible far offshore beyond 1400m cutoff"
                );
            }
        }
    }

    #[test]
    fn open_sea_ships_are_rejected_over_inland_global_land_mask() {
        // Deep inland location (Kansas, USA: 39.0°N, -98.0°W) where global Natural Earth mask == 1.0,
        // even if a synthetic water patch existed locally (e.g. a lake or reservoir).
        let inland = Geodetic::new(39.0, -98.0, 0.0);
        let water_only =
            SurfaceDistanceField::from_water_mask(inland, 4_000.0, 64, 64, &vec![1.0f32; 64 * 64]);
        let container = ShipModelAsset::open_sea_preset("container_ship", Vec::<u8>::new())
            .with_max_global_land_mask(0.25);

        let res = evaluate_ship_water_and_land_eligibility(
            &container,
            0.62,
            &water_only,
            inland.lat_deg,
            inland.lon_deg,
        );
        assert!(
            res.is_none(),
            "container ships must never spawn in inland lakes where global land mask is high"
        );
    }

    #[test]
    fn fade_progress_maps_solid_cruise_to_exact_opaque_and_animates_smoothly() {
        assert_eq!(fade_progress_to_alpha(1.0), 1.0);
        assert_eq!(fade_progress_to_alpha(0.997), 1.0);
        assert_eq!(fade_progress_to_alpha(0.0), 0.0);
        let mid = fade_progress_to_alpha(0.5);
        assert!(
            (mid - 0.5).abs() < 1e-4,
            "smoothstep(0.5) should equal 0.5, got {mid}"
        );
        assert!(fade_progress_to_alpha(0.25) < mid);
        assert!(fade_progress_to_alpha(0.75) > mid);
    }

    #[test]
    fn ship_model_quality_cycles_and_selects_bytes() {
        assert_eq!(ShipModelQuality::default(), ShipModelQuality::High);
        assert_eq!(ShipModelQuality::High.next(), ShipModelQuality::Low);
        assert_eq!(ShipModelQuality::Low.next(), ShipModelQuality::High);

        let single = ShipModelAsset::from_glb_bytes("single", vec![1, 2, 3]);
        assert!(!single.has_distinct_low_res());
        assert_eq!(single.bytes_for_quality(ShipModelQuality::High), &[1, 2, 3]);
        assert_eq!(single.bytes_for_quality(ShipModelQuality::Low), &[1, 2, 3]);

        let dual = ShipModelAsset::from_glb_bytes("dual", vec![10, 20, 30])
            .with_low_res_glb_bytes(vec![4, 5]);
        assert!(dual.has_distinct_low_res());
        assert_eq!(
            dual.bytes_for_quality(ShipModelQuality::High),
            &[10, 20, 30]
        );
        assert_eq!(dual.bytes_for_quality(ShipModelQuality::Low), &[4, 5]);
    }
}
