use strata_render::camera64::DVec3;

use crate::geodesy::{Geodetic, SurfaceMorphParams};
use crate::scene_graph::{
    evaluate_polyline_world_points, resolve_polyline_radius_m, EntityId, EntityKind, GeoMarker,
    GeoOverlayPrimitive, GeoPolyline, GizmoMode, MarkerStyle, MaterialHandle, PartId,
    PolylineWidth, ResolvedEntityWorldTransform, DEFAULT_ENTITY_LAYER_MASK,
};

use super::geometry::EarthGeometry;
use super::internal::{
    apply_entity_pixel_scale, compute_marker_world_scale, max_col_scale,
    resolve_assembly_part_world, scale_mat3_cols, PickableItemKind, PickableSceneItem,
    PrimitiveCacheKey,
};
use super::objects::EarthWorld;
use super::transforms::compute_object_transform;
use super::types::EarthMeshId;

impl EarthWorld {
    /// Collects all visible objects and hierarchical scene entities/parts/polylines/markers/overlays
    /// with their resolved world transforms and effective layer/pickable flags for exact raycasting.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn collect_pickable_items(
        &self,
        camera_eye_ecef: DVec3,
        viewport_h: f64,
        fov_y_deg: f64,
        elevation_enabled: bool,
        morph: SurfaceMorphParams,
        dem_sampler: &dyn Fn(f64, f64) -> f64,
    ) -> Vec<PickableSceneItem> {
        let mut out = Vec::with_capacity(self.objects.len() + self.entities.len());
        let map_2d = morph.map_2d_morph.clamp(0.0, 1.0);
        let is_canon_2d = crate::geodesy::is_canonical_2d_morph(map_2d)
            && morph.flat_blend >= crate::geodesy::CANONICAL_2D_MORPH_THRESHOLD;

        self.collect_legacy_pickables(
            &mut out,
            camera_eye_ecef,
            viewport_h,
            fov_y_deg,
            elevation_enabled,
            morph,
            dem_sampler,
        );
        self.collect_entity_pickables(
            &mut out,
            camera_eye_ecef,
            viewport_h,
            fov_y_deg,
            elevation_enabled,
            morph,
            map_2d,
            is_canon_2d,
            dem_sampler,
        );
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn collect_legacy_pickables(
        &self,
        out: &mut Vec<PickableSceneItem>,
        camera_eye_ecef: DVec3,
        viewport_h: f64,
        fov_y_deg: f64,
        elevation_enabled: bool,
        morph: SurfaceMorphParams,
        dem_sampler: &dyn Fn(f64, f64) -> f64,
    ) {
        for (&id, stored) in &self.objects {
            if !stored.object.visible {
                continue;
            }
            if let Some((ref pts, radius_m, _)) = stored.dynamic_polyline {
                let poly = GeoPolyline {
                    points: pts.clone(),
                    width: PolylineWidth::WorldMeters(radius_m * 2.0),
                    great_circle: false,
                    drape_to_terrain: false,
                    terrain_offset_m: 0.0,
                    max_segment_length_m: 0.0,
                    material: MaterialHandle(0),
                };
                let world_points = evaluate_polyline_world_points(
                    &poly,
                    camera_eye_ecef,
                    elevation_enabled,
                    morph,
                    dem_sampler,
                );
                out.push(PickableSceneItem {
                    entity_id: EntityId::from(id),
                    part_id: None,
                    layer_mask: DEFAULT_ENTITY_LAYER_MASK,
                    pickable: stored.object.pickable,
                    kind: PickableItemKind::Polyline {
                        world_points,
                        radius_m: radius_m.max(0.05),
                    },
                });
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
            let is_marker = matches!(
                stored.object.geometry(),
                Some(EarthGeometry::BeaconPin { .. })
            );
            out.push(PickableSceneItem {
                entity_id: EntityId::from(id),
                part_id: None,
                layer_mask: DEFAULT_ENTITY_LAYER_MASK,
                pickable: stored.object.pickable,
                kind: PickableItemKind::Mesh {
                    mesh_id: stored.mesh_id,
                    anchor_ecef: tf.anchor_ecef,
                    model_cols: tf.model_cols,
                    local_aabb_min: tf.local_aabb_min,
                    local_aabb_max: tf.local_aabb_max,
                    world_bounding_radius_m: tf.world_bounding_radius_m,
                    geodetic: Geodetic::new(
                        tf.position.lat_deg,
                        tf.position.lon_deg,
                        tf.resolved_altitude_m,
                    ),
                    is_marker,
                    is_overlay: false,
                },
            });
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn collect_entity_pickables(
        &self,
        out: &mut Vec<PickableSceneItem>,
        camera_eye_ecef: DVec3,
        viewport_h: f64,
        fov_y_deg: f64,
        elevation_enabled: bool,
        morph: SurfaceMorphParams,
        map_2d: f64,
        is_canon_2d: bool,
        dem_sampler: &dyn Fn(f64, f64) -> f64,
    ) {
        for (&eid, ent) in &self.entities {
            let Some(tf) = self.resolve_entity_world_transform(
                eid,
                camera_eye_ecef,
                elevation_enabled,
                morph,
                dem_sampler,
            ) else {
                continue;
            };
            if !tf.effective_visible {
                continue;
            }
            match &ent.kind {
                EntityKind::Group => {}
                EntityKind::Mesh { mesh, .. } => {
                    let mid = EarthMeshId::from(*mesh);
                    let Some(entry) = self.meshes.get(&mid) else {
                        continue;
                    };
                    let (cols, br) = apply_entity_pixel_scale(
                        tf.anchor_ecef,
                        tf.model_cols,
                        entry.local_radius_m,
                        ent.min_pixel_size,
                        camera_eye_ecef,
                        viewport_h,
                        fov_y_deg,
                        map_2d,
                        false,
                    );
                    out.push(PickableSceneItem {
                        entity_id: eid,
                        part_id: None,
                        layer_mask: tf.effective_layer_mask,
                        pickable: tf.effective_pickable,
                        kind: PickableItemKind::Mesh {
                            mesh_id: mid,
                            anchor_ecef: tf.anchor_ecef,
                            model_cols: cols,
                            local_aabb_min: entry.local_aabb_min,
                            local_aabb_max: entry.local_aabb_max,
                            world_bounding_radius_m: br,
                            geodetic: tf.geodetic,
                            is_marker: false,
                            is_overlay: false,
                        },
                    });
                }
                EntityKind::Assembly { parts } => {
                    for part in parts {
                        if !part.visible {
                            continue;
                        }
                        let mid = EarthMeshId::from(part.mesh);
                        let Some(entry) = self.meshes.get(&mid) else {
                            continue;
                        };
                        let Some(part_tf) = resolve_assembly_part_world(&tf, parts, part.id) else {
                            continue;
                        };
                        if !part_tf.effective_visible {
                            continue;
                        }
                        let (cols, br) = apply_entity_pixel_scale(
                            part_tf.anchor_ecef,
                            part_tf.model_cols,
                            entry.local_radius_m,
                            ent.min_pixel_size,
                            camera_eye_ecef,
                            viewport_h,
                            fov_y_deg,
                            map_2d,
                            false,
                        );
                        out.push(PickableSceneItem {
                            entity_id: eid,
                            part_id: Some(part.id),
                            layer_mask: tf.effective_layer_mask,
                            pickable: tf.effective_pickable && part_tf.effective_pickable,
                            kind: PickableItemKind::Mesh {
                                mesh_id: mid,
                                anchor_ecef: part_tf.anchor_ecef,
                                model_cols: cols,
                                local_aabb_min: entry.local_aabb_min,
                                local_aabb_max: entry.local_aabb_max,
                                world_bounding_radius_m: br,
                                geodetic: part_tf.geodetic,
                                is_marker: false,
                                is_overlay: false,
                            },
                        });
                    }
                }
                EntityKind::Polyline(poly) => {
                    let world_points = evaluate_polyline_world_points(
                        poly,
                        camera_eye_ecef,
                        elevation_enabled,
                        morph,
                        dem_sampler,
                    );
                    if world_points.len() >= 2 {
                        let min_dist = world_points
                            .iter()
                            .map(|(p, _, _)| p.sub(camera_eye_ecef).length())
                            .fold(f64::INFINITY, f64::min)
                            .max(0.05);
                        let radius_m =
                            resolve_polyline_radius_m(poly.width, min_dist, viewport_h, fov_y_deg);
                        out.push(PickableSceneItem {
                            entity_id: eid,
                            part_id: None,
                            layer_mask: tf.effective_layer_mask,
                            pickable: tf.effective_pickable,
                            kind: PickableItemKind::Polyline {
                                world_points,
                                radius_m,
                            },
                        });
                    }
                }
                EntityKind::Marker(marker) => {
                    let mid = self.lookup_marker_mesh_id(marker, is_canon_2d);
                    let (aabb_min, aabb_max, local_r) = mid
                        .and_then(|m| self.meshes.get(&m))
                        .map(|e| (e.local_aabb_min, e.local_aabb_max, e.local_radius_m))
                        .unwrap_or(([-1.0, -1.0, 0.0], [1.0, 1.0, 2.0], 2.0));
                    let marker_scale = compute_marker_world_scale(
                        marker,
                        tf.anchor_ecef,
                        local_r,
                        camera_eye_ecef,
                        viewport_h,
                        fov_y_deg,
                    );
                    let cols = scale_mat3_cols(
                        tf.model_cols,
                        marker_scale,
                        marker_scale,
                        if is_canon_2d {
                            (marker_scale * 0.02).max(1e-4)
                        } else {
                            marker_scale
                        },
                    );
                    let mesh_id = mid.unwrap_or(EarthMeshId(0));
                    out.push(PickableSceneItem {
                        entity_id: eid,
                        part_id: None,
                        layer_mask: tf.effective_layer_mask,
                        pickable: tf.effective_pickable,
                        kind: PickableItemKind::Mesh {
                            mesh_id,
                            anchor_ecef: tf.anchor_ecef,
                            model_cols: cols,
                            local_aabb_min: aabb_min,
                            local_aabb_max: aabb_max,
                            world_bounding_radius_m: (local_r * marker_scale).max(0.1),
                            geodetic: tf.geodetic,
                            is_marker: true,
                            is_overlay: false,
                        },
                    });
                }
                EntityKind::Overlay(ov) => {
                    self.collect_overlay_pickables(
                        out,
                        eid,
                        ov,
                        &tf,
                        camera_eye_ecef,
                        viewport_h,
                        fov_y_deg,
                    );
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn collect_overlay_pickables(
        &self,
        out: &mut Vec<PickableSceneItem>,
        eid: EntityId,
        ov: &GeoOverlayPrimitive,
        tf: &ResolvedEntityWorldTransform,
        camera_eye_ecef: DVec3,
        viewport_h: f64,
        fov_y_deg: f64,
    ) {
        match ov {
            GeoOverlayPrimitive::TransformGizmo {
                mode,
                size_px,
                min_size_m,
                ..
            } => {
                let dist_m = DVec3::new(tf.anchor_ecef[0], tf.anchor_ecef[1], tf.anchor_ecef[2])
                    .sub(camera_eye_ecef)
                    .length()
                    .max(0.05);
                let mpp = (2.0 * dist_m * (fov_y_deg.to_radians() * 0.5).tan())
                    / viewport_h.max(1.0);
                let scale = if *size_px > 0.0 {
                    ((*size_px as f64) * mpp).max(*min_size_m)
                } else {
                    min_size_m.max(0.1)
                };
                let cols = scale_mat3_cols(tf.model_cols, scale, scale, scale);
                for (axis_idx, part_id) in [
                    (0u8, PartId::GIZMO_X),
                    (1, PartId::GIZMO_Y),
                    (2, PartId::GIZMO_Z),
                ] {
                    let key = match mode {
                        GizmoMode::Translate => PrimitiveCacheKey::GizmoTranslateAxis(axis_idx),
                        GizmoMode::Rotate => PrimitiveCacheKey::GizmoRotateAxis(axis_idx),
                        GizmoMode::Scale => PrimitiveCacheKey::GizmoScaleAxis(axis_idx),
                    };
                    if let Some(&mid) = self.primitive_cache.get(&key) {
                        if let Some(entry) = self.meshes.get(&mid) {
                            out.push(PickableSceneItem {
                                entity_id: eid,
                                part_id: Some(part_id),
                                layer_mask: tf.effective_layer_mask,
                                pickable: tf.effective_pickable,
                                kind: PickableItemKind::Mesh {
                                    mesh_id: mid,
                                    anchor_ecef: tf.anchor_ecef,
                                    model_cols: cols,
                                    local_aabb_min: entry.local_aabb_min,
                                    local_aabb_max: entry.local_aabb_max,
                                    world_bounding_radius_m: entry.local_radius_m * scale,
                                    geodetic: tf.geodetic,
                                    is_marker: false,
                                    is_overlay: true,
                                },
                            });
                        }
                    }
                }
            }
            GeoOverlayPrimitive::SelectionRing {
                inner_radius_m,
                outer_radius_m,
                segments,
                ..
            } => {
                let key = PrimitiveCacheKey::SelectionRing {
                    ri: inner_radius_m.to_bits(),
                    ro: outer_radius_m.to_bits(),
                    seg: (*segments).max(12),
                };
                if let Some(&mid) = self.primitive_cache.get(&key) {
                    if let Some(entry) = self.meshes.get(&mid) {
                        out.push(PickableSceneItem {
                            entity_id: eid,
                            part_id: None,
                            layer_mask: tf.effective_layer_mask,
                            pickable: tf.effective_pickable,
                            kind: PickableItemKind::Mesh {
                                mesh_id: mid,
                                anchor_ecef: tf.anchor_ecef,
                                model_cols: tf.model_cols,
                                local_aabb_min: entry.local_aabb_min,
                                local_aabb_max: entry.local_aabb_max,
                                world_bounding_radius_m: entry.local_radius_m
                                    * max_col_scale(tf.model_cols),
                                geodetic: tf.geodetic,
                                is_marker: false,
                                is_overlay: true,
                            },
                        });
                    }
                }
            }
            GeoOverlayPrimitive::BoundingBoxHighlight { .. } => {
                if let Some(&(mid, _)) = self.entity_dynamic_meshes.get(&eid) {
                    if let Some(entry) = self.meshes.get(&mid) {
                        out.push(PickableSceneItem {
                            entity_id: eid,
                            part_id: None,
                            layer_mask: tf.effective_layer_mask,
                            pickable: tf.effective_pickable,
                            kind: PickableItemKind::Mesh {
                                mesh_id: mid,
                                anchor_ecef: tf.anchor_ecef,
                                model_cols: tf.model_cols,
                                local_aabb_min: entry.local_aabb_min,
                                local_aabb_max: entry.local_aabb_max,
                                world_bounding_radius_m: entry.local_radius_m
                                    * max_col_scale(tf.model_cols),
                                geodetic: tf.geodetic,
                                is_marker: false,
                                is_overlay: true,
                            },
                        });
                    }
                }
            }
        }
    }

    fn lookup_marker_mesh_id(&self, marker: &GeoMarker, is_canon_2d: bool) -> Option<EarthMeshId> {
        match marker.style {
            MarkerStyle::Pin { height_m, radius_m } => {
                let key = if is_canon_2d {
                    PrimitiveCacheKey::FlatDisc {
                        r: radius_m.max(0.05).to_bits(),
                        seg: 24,
                    }
                } else {
                    PrimitiveCacheKey::BeaconPin {
                        h: height_m.max(0.1).to_bits(),
                        r: radius_m.max(0.05).to_bits(),
                    }
                };
                self.primitive_cache.get(&key).copied()
            }
            MarkerStyle::Disc { radius_m } => self
                .primitive_cache
                .get(&PrimitiveCacheKey::FlatDisc {
                    r: radius_m.max(0.05).to_bits(),
                    seg: 24,
                })
                .copied(),
            MarkerStyle::Diamond { size_m } => self
                .primitive_cache
                .get(&PrimitiveCacheKey::Diamond {
                    s: size_m.max(0.05).to_bits(),
                })
                .copied(),
            MarkerStyle::CustomMesh(h) => Some(EarthMeshId::from(h)),
        }
    }
}
