use strata_render::camera64::DVec3;

use crate::geodesy::{
    project_morphed_point_and_frame, AltitudeMode, Geodetic, LocalFrame, SurfaceMorphParams,
};
use crate::scene_graph::{
    local_rot_scale_mat3, mat3_mul, mat3_transform_vec, resolve_relative_geodetic, EntityId,
    EntityKind, GeoPositionAnchor, PartId, ResolvedEntityWorldTransform, DEFAULT_ENTITY_LAYER_MASK,
};

use super::internal::{
    entity_is_screen_sized, resolve_assembly_part_world, CompiledMeshEntry, StoredObject,
};
use super::objects::EarthWorld;
use super::types::{quat_to_local_basis_enu, EarthObjectId, ResolvedObjectTransform};

impl EarthWorld {
    /// Resolves the live world transform and inherited visibility/pickability/layer flags of
    /// hierarchical entity `id` under the active surface morph & DEM sampler.
    pub fn resolve_entity_world_transform(
        &self,
        id: EntityId,
        camera_eye_ecef: DVec3,
        elevation_enabled: bool,
        morph: SurfaceMorphParams,
        dem_sampler: &dyn Fn(f64, f64) -> f64,
    ) -> Option<ResolvedEntityWorldTransform> {
        // Walk ancestry chain root-first (bounded to prevent any hypothetical loop).
        let mut chain = Vec::with_capacity(8);
        let mut cur = Some(id);
        let max_depth = self.entities.len().max(1);
        while let Some(eid) = cur {
            if chain.len() > max_depth {
                return None;
            }
            let ent = self.entities.get(&eid)?;
            chain.push(ent);
            cur = ent.parent;
        }
        chain.reverse();

        let map_2d = morph.map_2d_morph.clamp(0.0, 1.0);
        let is_canon_2d = crate::geodesy::is_canonical_2d_morph(map_2d)
            && morph.flat_blend >= crate::geodesy::CANONICAL_2D_MORPH_THRESHOLD;
        let world_circ = 2.0 * std::f64::consts::PI * crate::geodesy::wgs84::A;

        let mut parent_res: Option<(ResolvedEntityWorldTransform, LocalFrame)> = None;

        for ent in chain {
            let eff_vis = ent.visible
                && parent_res
                    .as_ref()
                    .map(|(p, _)| p.effective_visible)
                    .unwrap_or(true);
            let eff_pick = ent.pickable
                && parent_res
                    .as_ref()
                    .map(|(p, _)| p.effective_pickable)
                    .unwrap_or(true);
            let eff_layer = if ent.layer_mask == 0 {
                parent_res
                    .as_ref()
                    .map(|(p, _)| p.effective_layer_mask)
                    .unwrap_or(DEFAULT_ENTITY_LAYER_MASK)
            } else {
                ent.layer_mask
            };

            let is_marker_or_overlay = matches!(
                ent.kind,
                EntityKind::Marker(_) | EntityKind::Overlay(_) | EntityKind::Polyline(_)
            );
            let local_rs = local_rot_scale_mat3(ent.transform.rotation, ent.transform.scale);

            let (resolved, frame) = match ent.transform.position {
                GeoPositionAnchor::AbsoluteMsl(geo) => resolve_geodetic_anchor(
                    ent.id,
                    geo.lat_deg,
                    geo.lon_deg,
                    geo.height_m,
                    local_rs,
                    eff_vis,
                    eff_pick,
                    eff_layer,
                    is_marker_or_overlay,
                    is_canon_2d,
                    map_2d,
                    world_circ,
                    camera_eye_ecef,
                    elevation_enabled,
                    morph,
                    dem_sampler,
                ),
                GeoPositionAnchor::AboveTerrain {
                    lat_deg,
                    lon_deg,
                    altitude_agl_m,
                } => {
                    let terr = if elevation_enabled {
                        dem_sampler(lat_deg, lon_deg)
                    } else {
                        0.0
                    };
                    let alt_m = terr + altitude_agl_m;
                    resolve_geodetic_anchor_with_terrain(
                        ent.id,
                        lat_deg,
                        lon_deg,
                        alt_m,
                        terr,
                        local_rs,
                        eff_vis,
                        eff_pick,
                        eff_layer,
                        is_marker_or_overlay,
                        is_canon_2d,
                        map_2d,
                        world_circ,
                        camera_eye_ecef,
                        morph,
                    )
                }
                GeoPositionAnchor::RelativeToParent {
                    east_m,
                    north_m,
                    up_m,
                } => resolve_relative_anchor(
                    ent.id,
                    parent_res.as_ref(),
                    [east_m, north_m, up_m],
                    local_rs,
                    eff_vis,
                    eff_pick,
                    eff_layer,
                    elevation_enabled,
                    morph,
                    dem_sampler,
                ),
            };
            parent_res = Some((resolved, frame));
        }

        parent_res.map(|(r, _)| r)
    }

    /// Resolves the live geodetic coordinate of an entity (or legacy [`EarthObjectId`]), used by
    /// [`crate::controller::EarthCameraController::focus_target`].
    pub fn entity_world_geodetic(
        &self,
        id: EntityId,
        elevation_enabled: bool,
        morph: SurfaceMorphParams,
        dem_sampler: &dyn Fn(f64, f64) -> f64,
    ) -> Option<Geodetic> {
        if self.entities.contains_key(&id) {
            return self
                .resolve_entity_world_transform(
                    id,
                    DVec3::ZERO,
                    elevation_enabled,
                    morph,
                    dem_sampler,
                )
                .map(|r| r.geodetic);
        }
        let oid = EarthObjectId(id.0);
        if let Some(stored) = self.objects.get(&oid) {
            let p = stored.object.position;
            let terr = match p.altitude_mode {
                AltitudeMode::Terrain if elevation_enabled => dem_sampler(p.lat_deg, p.lon_deg),
                _ => 0.0,
            };
            let h = p.resolve_height_m(elevation_enabled, terr);
            return Some(Geodetic::new(p.lat_deg, p.lon_deg, h));
        }
        None
    }

    /// Resolves the world-space transform of a specific articulated sub-part `part_id` within
    /// an [`EntityKind::Assembly`] entity, composing nested `parent_part` kinematic chains.
    pub fn resolve_entity_part_transform(
        &self,
        entity_id: EntityId,
        part_id: PartId,
        camera_eye_ecef: DVec3,
        elevation_enabled: bool,
        morph: SurfaceMorphParams,
        dem_sampler: &dyn Fn(f64, f64) -> f64,
    ) -> Option<ResolvedEntityWorldTransform> {
        let ent = self.entities.get(&entity_id)?;
        let EntityKind::Assembly { ref parts } = ent.kind else {
            return None;
        };
        let root_tf = self.resolve_entity_world_transform(
            entity_id,
            camera_eye_ecef,
            elevation_enabled,
            morph,
            dem_sampler,
        )?;
        resolve_assembly_part_world(&root_tf, parts, part_id)
    }

    /// Returns `true` if any visible object or entity uses distance-dependent screen sizing.
    pub fn has_pixel_sized_objects(&self) -> bool {
        let legacy_px = self
            .objects
            .values()
            .any(|s| s.object.visible && s.object.min_pixel_size > 0.0);
        if legacy_px {
            return true;
        }
        self.entities
            .values()
            .any(|e| e.visible && entity_is_screen_sized(e))
    }

    /// Evaluates the exact world transform for a single [`EarthObjectId`] under the given
    /// camera, heightmap toggle, surface morph, and live DEM sampler.
    pub fn resolve_object_transform(
        &self,
        id: EarthObjectId,
        camera_eye_ecef: DVec3,
        viewport_h: f64,
        fov_y_deg: f64,
        elevation_enabled: bool,
        morph: SurfaceMorphParams,
        dem_sampler: &dyn Fn(f64, f64) -> f64,
    ) -> Option<ResolvedObjectTransform> {
        let stored = self.objects.get(&id)?;
        let mesh = self.meshes.get(&stored.mesh_id)?;
        Some(compute_object_transform(
            id,
            stored,
            mesh,
            camera_eye_ecef,
            viewport_h,
            fov_y_deg,
            elevation_enabled,
            morph,
            dem_sampler,
        ))
    }

    /// Iterates all visible, pickable objects with their live world transforms and local meshes.
    pub(crate) fn iter_pickable_resolved<'a>(
        &'a self,
        camera_eye_ecef: DVec3,
        viewport_h: f64,
        fov_y_deg: f64,
        elevation_enabled: bool,
        morph: SurfaceMorphParams,
        dem_sampler: &'a dyn Fn(f64, f64) -> f64,
    ) -> impl Iterator<Item = (ResolvedObjectTransform, &'a CompiledMeshEntry)> + 'a {
        self.objects.iter().filter_map(move |(&id, stored)| {
            if !stored.object.visible || !stored.object.pickable {
                return None;
            }
            let mesh = self.meshes.get(&stored.mesh_id)?;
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
            Some((tf, mesh))
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn resolve_geodetic_anchor(
    entity_id: EntityId,
    lat_deg: f64,
    lon_deg: f64,
    alt_m: f64,
    local_rs: [[f64; 3]; 3],
    effective_visible: bool,
    effective_pickable: bool,
    effective_layer_mask: u32,
    is_marker_or_overlay: bool,
    is_canon_2d: bool,
    map_2d: f64,
    world_circ: f64,
    camera_eye_ecef: DVec3,
    elevation_enabled: bool,
    morph: SurfaceMorphParams,
    dem_sampler: &dyn Fn(f64, f64) -> f64,
) -> (ResolvedEntityWorldTransform, LocalFrame) {
    let terr = if elevation_enabled {
        dem_sampler(lat_deg, lon_deg)
    } else {
        0.0
    };
    resolve_geodetic_anchor_with_terrain(
        entity_id,
        lat_deg,
        lon_deg,
        alt_m,
        terr,
        local_rs,
        effective_visible,
        effective_pickable,
        effective_layer_mask,
        is_marker_or_overlay,
        is_canon_2d,
        map_2d,
        world_circ,
        camera_eye_ecef,
        morph,
    )
}

#[allow(clippy::too_many_arguments)]
fn resolve_geodetic_anchor_with_terrain(
    entity_id: EntityId,
    lat_deg: f64,
    lon_deg: f64,
    alt_m: f64,
    terrain_elevation_m: f64,
    local_rs: [[f64; 3]; 3],
    effective_visible: bool,
    effective_pickable: bool,
    effective_layer_mask: u32,
    is_marker_or_overlay: bool,
    is_canon_2d: bool,
    map_2d: f64,
    world_circ: f64,
    camera_eye_ecef: DVec3,
    morph: SurfaceMorphParams,
) -> (ResolvedEntityWorldTransform, LocalFrame) {
    let (mut anchor, frame) = project_morphed_point_and_frame(lat_deg, lon_deg, alt_m, morph);
    if is_canon_2d {
        let delta_e = camera_eye_ecef.sub(anchor).dot(frame.east);
        let wrap_shift = (delta_e / world_circ).round();
        if wrap_shift.abs() > 0.5 {
            anchor = anchor.add(frame.east.scale(wrap_shift * world_circ));
        }
        if is_marker_or_overlay {
            anchor = anchor.add(frame.up.scale(0.05));
        }
    } else if map_2d > 1e-5 && !is_marker_or_overlay {
        let lift_m = (2.0 + alt_m.max(0.0) * 0.02) * map_2d;
        anchor = anchor.add(frame.up.scale(lift_m));
    }
    let frame_cols = [
        [frame.east.x, frame.east.y, frame.east.z],
        [frame.north.x, frame.north.y, frame.north.z],
        [frame.up.x, frame.up.y, frame.up.z],
    ];
    let model_cols = mat3_mul(frame_cols, local_rs);
    (
        ResolvedEntityWorldTransform {
            entity_id,
            part_id: None,
            geodetic: Geodetic::new(lat_deg, lon_deg, alt_m),
            terrain_elevation_m,
            anchor_ecef: [anchor.x, anchor.y, anchor.z],
            model_cols,
            effective_visible,
            effective_pickable,
            effective_layer_mask,
        },
        frame,
    )
}

#[allow(clippy::too_many_arguments)]
fn resolve_relative_anchor(
    entity_id: EntityId,
    parent_res: Option<&(ResolvedEntityWorldTransform, LocalFrame)>,
    offset_enu: [f64; 3],
    local_rs: [[f64; 3]; 3],
    effective_visible: bool,
    effective_pickable: bool,
    effective_layer_mask: u32,
    elevation_enabled: bool,
    morph: SurfaceMorphParams,
    dem_sampler: &dyn Fn(f64, f64) -> f64,
) -> (ResolvedEntityWorldTransform, LocalFrame) {
    let [east_m, north_m, up_m] = offset_enu;
    if let Some(&(ref p_res, p_frame)) = parent_res {
        let p_anchor = DVec3::new(
            p_res.anchor_ecef[0],
            p_res.anchor_ecef[1],
            p_res.anchor_ecef[2],
        );
        let offset_world = mat3_transform_vec(p_res.model_cols, [east_m, north_m, up_m]);
        let anchor = p_anchor.add(offset_world);
        let model_cols = mat3_mul(p_res.model_cols, local_rs);
        let geo = resolve_relative_geodetic(
            p_res.geodetic,
            p_res.model_cols,
            p_frame,
            [east_m, north_m, up_m],
        );
        let terr = if elevation_enabled {
            dem_sampler(geo.lat_deg, geo.lon_deg)
        } else {
            0.0
        };
        (
            ResolvedEntityWorldTransform {
                entity_id,
                part_id: None,
                geodetic: geo,
                terrain_elevation_m: terr,
                anchor_ecef: [anchor.x, anchor.y, anchor.z],
                model_cols,
                effective_visible,
                effective_pickable,
                effective_layer_mask,
            },
            p_frame,
        )
    } else {
        let geo = crate::geodesy::offset_geodetic_enu_m(
            Geodetic::new(0.0, 0.0, 0.0),
            east_m,
            north_m,
            up_m,
        );
        let (anchor, frame) =
            project_morphed_point_and_frame(geo.lat_deg, geo.lon_deg, geo.height_m, morph);
        let frame_cols = [
            [frame.east.x, frame.east.y, frame.east.z],
            [frame.north.x, frame.north.y, frame.north.z],
            [frame.up.x, frame.up.y, frame.up.z],
        ];
        let model_cols = mat3_mul(frame_cols, local_rs);
        (
            ResolvedEntityWorldTransform {
                entity_id,
                part_id: None,
                geodetic: geo,
                terrain_elevation_m: 0.0,
                anchor_ecef: [anchor.x, anchor.y, anchor.z],
                model_cols,
                effective_visible,
                effective_pickable,
                effective_layer_mask,
            },
            frame,
        )
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn compute_object_transform(
    id: EarthObjectId,
    stored: &StoredObject,
    mesh: &CompiledMeshEntry,
    camera_eye_ecef: DVec3,
    viewport_h: f64,
    fov_y_deg: f64,
    elevation_enabled: bool,
    morph: SurfaceMorphParams,
    dem_sampler: &dyn Fn(f64, f64) -> f64,
) -> ResolvedObjectTransform {
    let obj = &stored.object;
    let sampled_terrain_m = match obj.position.altitude_mode {
        AltitudeMode::Terrain if elevation_enabled => {
            dem_sampler(obj.position.lat_deg, obj.position.lon_deg)
        }
        _ => 0.0,
    };
    let resolved_altitude_m = obj
        .position
        .resolve_height_m(elevation_enabled, sampled_terrain_m);

    let (mut anchor_dvec, frame) = project_morphed_point_and_frame(
        obj.position.lat_deg,
        obj.position.lon_deg,
        resolved_altitude_m,
        morph,
    );

    let map_2d = morph.map_2d_morph.clamp(0.0, 1.0);
    if crate::geodesy::is_canonical_2d_morph(map_2d)
        && morph.flat_blend >= crate::geodesy::CANONICAL_2D_MORPH_THRESHOLD
    {
        let world_circ = 2.0 * std::f64::consts::PI * crate::geodesy::wgs84::A;
        let delta_e = camera_eye_ecef.sub(anchor_dvec).dot(frame.east);
        let wrap_shift = (delta_e / world_circ).round();
        if wrap_shift.abs() > 0.5 {
            anchor_dvec = anchor_dvec.add(frame.east.scale(wrap_shift * world_circ));
        }
    }
    if map_2d > 1e-5 {
        // Keep 3D objects cleanly above 2D map tiles with deterministic altitude ordering.
        let lift_m = (2.0 + resolved_altitude_m.max(0.0) * 0.02) * map_2d;
        anchor_dvec = anchor_dvec.add(frame.up.scale(lift_m));
    }

    if stored.dynamic_polyline.is_some() {
        let flat_t = morph.flat_blend.clamp(0.0, 1.0);
        let cos_p0 = obj.position.lat_deg.to_radians().cos().abs().max(0.25);
        let cos_scale_0 = (cos_p0 + (1.0 - cos_p0) * map_2d).max(1e-6);
        let cos_focus = morph.focus.lat_deg.to_radians().cos().abs().max(0.25);
        let cos_scale_focus = cos_focus + (1.0 - cos_focus) * map_2d;
        let east_ratio = 1.0 + ((cos_scale_focus / cos_scale_0) - 1.0) * flat_t;
        let col0 = frame.east.scale(east_ratio);
        let col1 = frame.north;
        let col2 = frame.up;
        return ResolvedObjectTransform {
            object_id: id,
            mesh_id: stored.mesh_id,
            position: obj.position,
            resolved_altitude_m,
            terrain_elevation_m: sampled_terrain_m,
            anchor_ecef: [anchor_dvec.x, anchor_dvec.y, anchor_dvec.z],
            model_cols: [
                [col0.x, col0.y, col0.z],
                [col1.x, col1.y, col1.z],
                [col2.x, col2.y, col2.z],
            ],
            local_aabb_min: mesh.local_aabb_min,
            local_aabb_max: mesh.local_aabb_max,
            world_bounding_radius_m: mesh.local_radius_m * east_ratio.max(1.0),
        };
    }

    let max_user_scale = obj.scale[0]
        .abs()
        .max(obj.scale[1].abs())
        .max(obj.scale[2].abs())
        .max(1e-6);
    let phys_radius_m = (mesh.local_radius_m * max_user_scale).max(0.25);

    let mut pixel_boost = 1.0_f64;
    if obj.min_pixel_size > 0.0 && viewport_h > 1.0 {
        let dist_m = anchor_dvec.sub(camera_eye_ecef).length().max(1.0);
        let meters_per_px =
            (2.0 * dist_m * (fov_y_deg.to_radians() * 0.5).tan()) / viewport_h.max(1.0);
        let min_diameter_m = (obj.min_pixel_size as f64) * meters_per_px;
        let phys_diameter_m = (phys_radius_m * 2.0).max(1e-4);
        if min_diameter_m > phys_diameter_m {
            pixel_boost = min_diameter_m / phys_diameter_m;
        }
    }

    let sx = obj.scale[0] * pixel_boost;
    let sy = obj.scale[1] * pixel_boost;
    let sz = obj.scale[2] * pixel_boost * (1.0 - 0.72 * map_2d);

    let (rx, fy, uz) = match obj.orientation_quat {
        Some(q) => quat_to_local_basis_enu(q),
        None => obj.orientation.local_basis_enu(),
    };
    let enu_to_world = |local_enu: [f64; 3], s: f64| -> [f64; 3] {
        let v = frame
            .east
            .scale(local_enu[0] * s)
            .add(frame.north.scale(local_enu[1] * s))
            .add(frame.up.scale(local_enu[2] * s));
        [v.x, v.y, v.z]
    };

    let col0 = enu_to_world(rx, sx);
    let col1 = enu_to_world(fy, sy);
    let col2 = enu_to_world(uz, sz);

    ResolvedObjectTransform {
        object_id: id,
        mesh_id: stored.mesh_id,
        position: obj.position,
        resolved_altitude_m,
        terrain_elevation_m: sampled_terrain_m,
        anchor_ecef: [anchor_dvec.x, anchor_dvec.y, anchor_dvec.z],
        model_cols: [col0, col1, col2],
        local_aabb_min: mesh.local_aabb_min,
        local_aabb_max: mesh.local_aabb_max,
        world_bounding_radius_m: phys_radius_m * pixel_boost,
    }
}
