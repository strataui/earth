use std::collections::HashSet;
use std::sync::Arc;

use strata_render::camera64::DVec3;
use strata_render::scene3d::{RetainedGeoInstance, RetainedMeshAsset};
use strata_render::terrain3d::MeshBuilder;

use crate::geodesy::{GeoPosition, SurfaceMorphParams};
use crate::scene_graph::EntityId;

use super::internal::{
    compute_morph_compile_sig, entity_is_screen_sized, polyline_state_hash, InstanceSlotKey,
};
use super::mesh_polylines::build_polyline_world_mesh;
use super::objects::EarthWorld;
use super::transforms::compute_object_transform;
use super::types::{EarthMaterial, EarthMeshId, EarthObjectId};

impl EarthWorld {
    /// Compiles all visible legacy objects and hierarchical [`SceneEntity`]s into GPU-ready
    /// shared [`RetainedMeshAsset`]s and hardware [`RetainedGeoInstance`]s using batched
    /// incremental dirty-tracked updates when only a subset of entities changed.
    pub fn compile_retained(
        &mut self,
        camera_eye_ecef: DVec3,
        viewport_h: f64,
        fov_y_deg: f64,
        elevation_enabled: bool,
        morph: SurfaceMorphParams,
        dem_sampler: &dyn Fn(f64, f64) -> f64,
    ) -> (
        Arc<Vec<Arc<RetainedMeshAsset>>>,
        Arc<Vec<RetainedGeoInstance>>,
    ) {
        if self.objects.is_empty() && self.entities.is_empty() {
            self.cached_instances.clear();
            self.cached_slot_keys.clear();
            self.instance_slot_map.clear();
            self.cached_sorted_instances = None;
            return (Arc::default(), Arc::default());
        }

        self.refresh_dynamic_legacy_polylines(elevation_enabled, morph, dem_sampler);

        let morph_sig = compute_morph_compile_sig(morph);
        let global_changed = self.full_rebuild_needed
            || morph_sig != self.last_compile_morph_sig
            || elevation_enabled != self.last_compile_elev_on;

        let camera_changed = camera_eye_ecef.sub(self.last_compile_eye).length() > 1e-3
            || (viewport_h - self.last_compile_vp_h).abs() > 0.5
            || (fov_y_deg - self.last_compile_fov_y).abs() > 1e-3;

        if !global_changed && camera_changed {
            self.mark_camera_dependent_dirty();
        }

        if !global_changed
            && self.dirty_legacy.is_empty()
            && self.dirty_entities.is_empty()
            && self.removed_slots.is_empty()
            && self.meshes_revision == self.last_compile_meshes_rev
        {
            if let Some(sorted) = self.cached_sorted_instances.clone() {
                let assets = self.cached_assets_arc();
                self.incremental_stats.cache_hits += 1;
                self.incremental_stats.last_patched_instances = 0;
                return (assets, sorted);
            }
        }

        if global_changed {
            self.rebuild_all_instances(
                camera_eye_ecef,
                viewport_h,
                fov_y_deg,
                elevation_enabled,
                morph,
                dem_sampler,
            );
        } else {
            self.patch_dirty_instances(
                camera_eye_ecef,
                viewport_h,
                fov_y_deg,
                elevation_enabled,
                morph,
                dem_sampler,
            );
        }

        self.last_compile_morph_sig = morph_sig;
        self.last_compile_elev_on = elevation_enabled;
        self.last_compile_meshes_rev = self.meshes_revision;
        self.last_compile_eye = camera_eye_ecef;
        self.last_compile_vp_h = viewport_h;
        self.last_compile_fov_y = fov_y_deg;

        let assets = self.cached_assets_arc();
        let sorted_arc = Arc::new(sort_instances_for_draw(
            &self.cached_instances,
            camera_eye_ecef,
        ));
        self.cached_sorted_instances = Some(Arc::clone(&sorted_arc));
        (assets, sorted_arc)
    }

    fn refresh_dynamic_legacy_polylines(
        &mut self,
        elevation_enabled: bool,
        morph: SurfaceMorphParams,
        dem_sampler: &dyn Fn(f64, f64) -> f64,
    ) {
        // Rebuild dynamic legacy polylines only when their resolved waypoint positions change.
        let mut polylines_dirty = false;
        let poly_updates: Vec<(EarthObjectId, EarthMeshId, Vec<GeoPosition>, f64, u64)> = self
            .objects
            .iter_mut()
            .filter_map(|(&oid, stored)| {
                if !stored.object.visible {
                    return None;
                }
                let (pts, radius_m, last_sig) = stored.dynamic_polyline.as_mut()?;
                let sig =
                    polyline_state_hash(pts, *radius_m, elevation_enabled, morph, dem_sampler);
                if *last_sig == sig {
                    return None;
                }
                *last_sig = sig;
                Some((oid, stored.mesh_id, pts.clone(), *radius_m, sig))
            })
            .collect();

        for (oid, mesh_id, pts, radius_m, _sig) in poly_updates {
            let prev_rev = self
                .meshes
                .get(&mesh_id)
                .map(|m| m.asset.revision)
                .unwrap_or(1);
            let entry = build_polyline_world_mesh(
                mesh_id.0,
                prev_rev.wrapping_add(1),
                &pts,
                radius_m,
                elevation_enabled,
                morph,
                dem_sampler,
            );
            self.meshes.insert(mesh_id, entry);
            self.dirty_legacy.insert(oid);
            polylines_dirty = true;
        }
        if polylines_dirty {
            self.meshes_revision = self.meshes_revision.wrapping_add(1);
            self.cached_asset_list = None;
        }
    }

    fn mark_camera_dependent_dirty(&mut self) {
        // Only mark camera-dependent (screen-sized / dynamic-polyline) items dirty!
        let cam_legacy: Vec<EarthObjectId> = self
            .objects
            .iter()
            .filter_map(|(&id, s)| {
                if s.object.visible && s.object.min_pixel_size > 0.0 {
                    Some(id)
                } else {
                    None
                }
            })
            .collect();
        for id in cam_legacy {
            self.dirty_legacy.insert(id);
        }
        let cam_entities: Vec<EntityId> = self
            .entities
            .iter()
            .filter_map(|(&id, e)| {
                if e.visible && entity_is_screen_sized(e) {
                    Some(id)
                } else {
                    None
                }
            })
            .collect();
        for id in cam_entities {
            self.dirty_entities.insert(id);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn rebuild_all_instances(
        &mut self,
        camera_eye_ecef: DVec3,
        viewport_h: f64,
        fov_y_deg: f64,
        elevation_enabled: bool,
        morph: SurfaceMorphParams,
        dem_sampler: &dyn Fn(f64, f64) -> f64,
    ) {
        self.cached_instances.clear();
        self.cached_slot_keys.clear();
        self.instance_slot_map.clear();
        self.dirty_legacy.clear();
        self.dirty_entities.clear();
        self.removed_slots.clear();

        let legacy_ids: Vec<EarthObjectId> = self.objects.keys().copied().collect();
        for oid in legacy_ids {
            if let Some(inst) = self.build_legacy_instance(
                oid,
                camera_eye_ecef,
                viewport_h,
                fov_y_deg,
                elevation_enabled,
                morph,
                dem_sampler,
            ) {
                self.upsert_cached_instance(InstanceSlotKey::Legacy(oid), inst);
            }
        }
        let entity_ids: Vec<EntityId> = self.entities.keys().copied().collect();
        for eid in entity_ids {
            let built = self.build_entity_instances(
                eid,
                camera_eye_ecef,
                viewport_h,
                fov_y_deg,
                elevation_enabled,
                morph,
                dem_sampler,
            );
            for (key, inst) in built {
                self.upsert_cached_instance(key, inst);
            }
        }

        self.full_rebuild_needed = false;
        self.incremental_stats.full_rebuilds += 1;
        self.incremental_stats.last_patched_instances = self.cached_instances.len();
    }

    #[allow(clippy::too_many_arguments)]
    fn patch_dirty_instances(
        &mut self,
        camera_eye_ecef: DVec3,
        viewport_h: f64,
        fov_y_deg: f64,
        elevation_enabled: bool,
        morph: SurfaceMorphParams,
        dem_sampler: &dyn Fn(f64, f64) -> f64,
    ) {
        let mut patched = 0usize;
        let removed = std::mem::take(&mut self.removed_slots);
        for key in removed {
            self.remove_cached_instance(key);
            patched += 1;
        }
        let dirty_leg: Vec<EarthObjectId> = self.dirty_legacy.drain().collect();
        for oid in dirty_leg {
            if let Some(inst) = self.build_legacy_instance(
                oid,
                camera_eye_ecef,
                viewport_h,
                fov_y_deg,
                elevation_enabled,
                morph,
                dem_sampler,
            ) {
                self.upsert_cached_instance(InstanceSlotKey::Legacy(oid), inst);
            } else {
                self.remove_cached_instance(InstanceSlotKey::Legacy(oid));
            }
            patched += 1;
        }
        let dirty_ent: Vec<EntityId> = self.dirty_entities.drain().collect();
        for eid in dirty_ent {
            let built = self.build_entity_instances(
                eid,
                camera_eye_ecef,
                viewport_h,
                fov_y_deg,
                elevation_enabled,
                morph,
                dem_sampler,
            );
            if built.is_empty() {
                self.remove_all_slots_for_entity(eid);
                patched += 1;
            } else {
                // Remove stale sub-part slots if any part became hidden, while updating surviving slots in place.
                let active_keys: HashSet<InstanceSlotKey> =
                    built.iter().map(|(k, _)| *k).collect();
                let stale: Vec<InstanceSlotKey> = self
                    .cached_slot_keys
                    .iter()
                    .copied()
                    .filter(|k| {
                        matches!(k, InstanceSlotKey::Entity(id, _) if *id == eid)
                            && !active_keys.contains(k)
                    })
                    .collect();
                for sk in stale {
                    self.remove_cached_instance(sk);
                }
                for (key, inst) in built {
                    self.upsert_cached_instance(key, inst);
                    patched += 1;
                }
            }
        }
        self.incremental_stats.incremental_patches += 1;
        self.incremental_stats.last_patched_instances = patched;
    }

    /// Emits software-rasterizable RTC triangles for [`crate::EarthScene::render_to_framebuffer`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_cpu_meshes(
        &mut self,
        rtc_origin: DVec3,
        camera_eye_ecef: DVec3,
        viewport_h: f64,
        fov_y_deg: f64,
        elevation_enabled: bool,
        morph: SurfaceMorphParams,
        dem_sampler: &dyn Fn(f64, f64) -> f64,
    ) -> Vec<(strata_render::scene3d::Geometry3D, EarthMaterial)> {
        let _ = self.compile_retained(
            camera_eye_ecef,
            viewport_h,
            fov_y_deg,
            elevation_enabled,
            morph,
            dem_sampler,
        );
        let mut out = Vec::new();
        for (&id, stored) in &self.objects {
            if !stored.object.visible {
                continue;
            }
            let Some(mesh) = self.meshes.get(&stored.mesh_id) else {
                continue;
            };
            let tf = compute_object_transform(
                id,
                stored,
                mesh,
                camera_eye_ecef,
                viewport_h,
                fov_y_deg,
                elevation_enabled,
                morph,
                dem_sampler,
            );
            let mut builder = MeshBuilder::new();
            builder.set_origin(rtc_origin);
            let verts = &mesh.asset.vertices;
            let inds = &mesh.asset.indices;

            let c0 = DVec3::new(
                tf.model_cols[0][0],
                tf.model_cols[0][1],
                tf.model_cols[0][2],
            );
            let c1 = DVec3::new(
                tf.model_cols[1][0],
                tf.model_cols[1][1],
                tf.model_cols[1][2],
            );
            let c2 = DVec3::new(
                tf.model_cols[2][0],
                tf.model_cols[2][1],
                tf.model_cols[2][2],
            );
            let adj0 = c1.cross(c2);
            let adj1 = c2.cross(c0);
            let adj2 = c0.cross(c1);
            let anchor = DVec3::new(tf.anchor_ecef[0], tf.anchor_ecef[1], tf.anchor_ecef[2]);

            let base_v = builder.vertex_count() as u32;
            for v in verts.iter() {
                let p = v.position();
                let n = v.normal();
                let wp = anchor
                    .add(c0.scale(p[0] as f64))
                    .add(c1.scale(p[1] as f64))
                    .add(c2.scale(p[2] as f64));
                let wn_raw = adj0
                    .scale(n[0] as f64)
                    .add(adj1.scale(n[1] as f64))
                    .add(adj2.scale(n[2] as f64));
                let wn = if wn_raw.length() > 1e-9 {
                    wn_raw.normalize()
                } else {
                    DVec3::new(0.0, 0.0, 1.0)
                };
                builder.push_vertex(wp, [wn.x as f32, wn.y as f32, wn.z as f32], v.uv().into());
            }
            for tri in inds.chunks_exact(3) {
                builder.push_triangle(base_v + tri[0], base_v + tri[1], base_v + tri[2]);
            }
            if let Some(geom) = builder.finish() {
                out.push((geom, stored.object.material.clone()));
            }
        }
        out
    }
}

fn sort_instances_for_draw(
    cached: &[RetainedGeoInstance],
    camera_eye_ecef: DVec3,
) -> Vec<RetainedGeoInstance> {
    let mut instances = cached.to_vec();
    let any_transparent = instances.iter().any(|i| i.base_color[3] < 0.999);
    if instances.len() > 1 && any_transparent {
        let eye = [camera_eye_ecef.x, camera_eye_ecef.y, camera_eye_ecef.z];
        instances.sort_by(|a, b| {
            let a_trans = a.base_color[3] < 0.999;
            let b_trans = b.base_color[3] < 0.999;
            match (a_trans, b_trans) {
                (false, true) => std::cmp::Ordering::Less,
                (true, false) => std::cmp::Ordering::Greater,
                (false, false) => std::cmp::Ordering::Equal,
                (true, true) => {
                    let dax = a.anchor_ecef[0] - eye[0];
                    let day = a.anchor_ecef[1] - eye[1];
                    let daz = a.anchor_ecef[2] - eye[2];
                    let dbx = b.anchor_ecef[0] - eye[0];
                    let dby = b.anchor_ecef[1] - eye[1];
                    let dbz = b.anchor_ecef[2] - eye[2];
                    let dist_a2 = dax * dax + day * day + daz * daz;
                    let dist_b2 = dbx * dbx + dby * dby + dbz * dbz;
                    dist_b2
                        .partial_cmp(&dist_a2)
                        .unwrap_or(std::cmp::Ordering::Equal)
                }
            }
        });
    }
    instances
}
