//! Optional deterministic ocean traffic plugin (`feature = "ships"`) for `strata_earth`.
//!
//! [`ShipsPlugin`] plugs into [`crate::worker::EarthViewport`] / [`crate::widget::EarthView`]
//! via the general-purpose [`crate::plugins::EarthPluginHooks::WORLD_SYNC`] hook and spawns
//! slow-moving, hardware-instanced glTF (`.glb`) ships deterministically from world-locked geodetic
//! grids ([`crate::spatial_seed`]) and live background land-distance fields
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

mod sync;
#[cfg(test)]
mod tests;
mod types;

use std::collections::BTreeMap;
use std::sync::{Arc, RwLock};

use strata_style::types::Color;

use crate::geodesy::{geodetic_distance_m, geodetic_to_ecef, wrap_longitude, Geodetic};
use crate::plugins::sample_land_mask_at;
use crate::ship_impostors::{
    bake_ship_impostor_atlas, ShipImpostorAtlas, ShipImpostorFrameInput, ShipImpostorModelSpec,
};
use crate::spatial_seed::{
    evaluate_linear_drift_pose, geo_gradient_noise, scatter_points_in_radius, seed_range_f64,
    seed_unit_f64, splitmix64, GeoScatterConfig,
};
use crate::surface_field::SurfaceDistanceField;
use crate::world::{EarthMaterial, EarthMeshId, EarthObjectId, EarthWorld, ObjectAnchor};

pub use self::types::{
    ActiveShipInfo, ShipModelAsset, ShipModelQuality, ShipSeaClass, ShipsConfig,
};

#[derive(Debug, Clone)]
pub(super) struct RegisteredModelTier {
    pub(super) submeshes: Vec<(EarthMeshId, EarthMaterial)>,
    pub(super) uniform_scale: f64,
}

#[derive(Debug, Clone, Default)]
pub(super) struct ModelTierCache {
    high: Option<RegisteredModelTier>,
    low: Option<RegisteredModelTier>,
    high_failed: bool,
    low_failed: bool,
}

#[derive(Debug, Clone)]
pub(super) struct ActiveShipInstance {
    pub(super) model_idx: usize,
    pub(super) quality: ShipModelQuality,
    pub(super) object_ids: Vec<EarthObjectId>,
    pub(super) position: Geodetic,
    pub(super) heading_deg: f64,
    pub(super) speed_mps: f64,
    /// Linear normalized fade progress in `[0.0, 1.0]` driven by `fade_duration_s`.
    pub(super) fade_progress: f32,
    /// Rendered eased opacity in `[0.0, 1.0]` (`1.0` = strictly opaque depth-writing pipeline).
    pub(super) alpha: f32,
    pub(super) distance_to_land_m: Option<f32>,
}

#[derive(Debug, Clone)]
pub(super) struct ShipCandidate {
    pub(super) id: u64,
    pub(super) model_idx: usize,
    pub(super) position: Geodetic,
    pub(super) heading_deg: f64,
    pub(super) speed_mps: f64,
    pub(super) target_fade: f32,
    pub(super) distance_to_land_m: Option<f32>,
    pub(super) cam_dist_m: f64,
}

pub(super) struct CandidateQuery<'a> {
    pub(super) anchor: Geodetic,
    pub(super) eye_ecef: [f64; 3],
    pub(super) active_radius_m: f64,
    pub(super) impostor_start_m: f64,
    pub(super) sim_time_s: f64,
    pub(super) field: &'a SurfaceDistanceField,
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
pub(super) fn fade_progress_to_alpha(progress: f32) -> f32 {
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
pub(super) fn scale_material_alpha(base: &EarthMaterial, alpha: f32) -> EarthMaterial {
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

struct CachedScatterBucket {
    key: (i64, i64, u32, u8),
    samples: Vec<crate::spatial_seed::GeoScatterSample>,
}

/// First-class `strata_earth` plugin spawning deterministic, slow-moving ocean ships from
/// caller-supplied `.glb` models with automatic land-distance transparency fading.
pub struct ShipsPlugin {
    pub(super) enabled: bool,
    pub(super) models: Vec<ShipModelAsset>,
    pub(super) config: ShipsConfig,
    tier_caches: Vec<ModelTierCache>,
    pub(super) active: BTreeMap<u64, ActiveShipInstance>,
    impostor_atlas: Option<Arc<ShipImpostorAtlas>>,
    pub(super) impostor_frame: Arc<RwLock<ShipImpostorFrameInput>>,
    pub(super) active_impostors: usize,
    scatter_cache_coastal: Option<CachedScatterBucket>,
    scatter_cache_open_sea: Option<CachedScatterBucket>,
}

impl ShipsPlugin {
    /// Stable [`crate::plugins::EarthPlugin::id`] for [`ShipsPlugin`].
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

    pub(super) fn ensure_impostor_atlas(&mut self) -> Option<Arc<ShipImpostorAtlas>> {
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

    pub(super) fn ensure_model_tier_registered(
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

    pub(super) fn collect_class_candidates(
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

    pub(super) fn clear_impostors(&mut self) -> bool {
        let had = self.active_impostors > 0;
        self.active_impostors = 0;
        if let Ok(mut g) = self.impostor_frame.write() {
            if !g.instances.is_empty() {
                g.instances = Arc::new(Vec::new());
            }
        }
        had
    }

    pub(super) fn despawn_all_ships(&mut self, world: &mut EarthWorld) -> bool {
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
