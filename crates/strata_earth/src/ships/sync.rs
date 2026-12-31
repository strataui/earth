use std::any::Any;
use std::collections::HashSet;
use std::sync::Arc;

use crate::geodesy::{
    geodetic_to_ecef, offset_geodetic_enu_m, wrap_longitude, GeoPosition, Geodetic, LocalFrame,
};
use crate::plugins::{
    EarthPlugin, EarthPluginFrameContext, EarthPluginHooks, EarthWorldSyncContext,
};
use crate::ship_impostors::{ShipImpostorInstance, MAX_SHIP_IMPOSTORS};
use crate::surface_field::SurfaceDistanceField;
use crate::world::{EarthObject, EarthWorld, GeoOrientation};

use super::{
    fade_progress_to_alpha, scale_material_alpha, ActiveShipInstance, CandidateQuery,
    ShipCandidate, ShipModelQuality, ShipSeaClass, ShipsPlugin,
};

fn compute_forward_anchor(
    ctx: &EarthWorldSyncContext<'_>,
    field: &SurfaceDistanceField,
    lod_imp_max: f64,
) -> (Geodetic, f64) {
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
        let lead_m = (ctx.altitude_m.max(2.0) * tan_tilt).clamp(0.0, active_radius_m * 0.36);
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
    (anchor, active_radius_m)
}

impl ShipsPlugin {
    fn sync_active_3d_candidates(
        &mut self,
        candidates_3d: Vec<ShipCandidate>,
        lod_high_max: f64,
        fade_step: f32,
        world: &mut EarthWorld,
        dirty: &mut bool,
    ) -> HashSet<u64> {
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
                self.ensure_model_tier_registered(cand.model_idx, desired_quality, world)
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
                            .any(|oid| world.get(*oid).is_none())
                }
                None => true,
            };

            if need_respawn {
                let prev_progress = if let Some(old) = self.active.remove(&cand.id) {
                    for oid in old.object_ids {
                        let _ = world.remove(oid);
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
                    object_ids.push(world.spawn(obj));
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
                *dirty = true;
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
                            let _ = world.set_pose(oid, geo_pos, orient);
                        }
                        if alpha_changed {
                            let _ = world
                                .set_material(oid, scale_material_alpha(base_mat, next_alpha));
                        }
                    }
                    inst.position = cand.position;
                    inst.heading_deg = cand.heading_deg;
                    inst.speed_mps = cand.speed_mps;
                    inst.fade_progress = next_progress;
                    inst.alpha = next_alpha;
                    inst.distance_to_land_m = cand.distance_to_land_m;
                    *dirty = true;
                } else {
                    inst.fade_progress = next_progress;
                }
            }
        }
        seen_ids
    }

    fn fade_out_stale_ships(
        &mut self,
        seen_ids: &HashSet<u64>,
        dt_s: f64,
        fade_step: f32,
        world: &mut EarthWorld,
        dirty: &mut bool,
    ) {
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
                    if dt_s > 0.0 && inst.speed_mps > 0.0 {
                        let rad = inst.heading_deg.to_radians();
                        let step_m = inst.speed_mps * dt_s;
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
                        self.ensure_model_tier_registered(model_idx, quality, world)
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
                            let _ = world.set_pose(oid, geo_pos, orient);
                            let _ = world
                                .set_material(oid, scale_material_alpha(base_mat, next_alpha));
                        }
                    }
                    *dirty = true;
                    false
                }
            } else {
                false
            };

            if remove_now {
                if let Some(removed) = self.active.remove(&id) {
                    for oid in removed.object_ids {
                        let _ = world.remove(oid);
                    }
                    *dirty = true;
                }
            }
        }
    }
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
            let (anchor, active_radius_m) = compute_forward_anchor(ctx, field, lod_imp_max);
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
        let seen_ids =
            self.sync_active_3d_candidates(candidates_3d, lod_high_max, fade_step, ctx.world, &mut dirty);
        self.fade_out_stale_ships(&seen_ids, ctx.dt_s, fade_step, ctx.world, &mut dirty);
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
