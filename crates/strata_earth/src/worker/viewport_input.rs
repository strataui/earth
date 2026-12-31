use crate::geodesy::screen_to_ray_for_morph;
use crate::raycast::EarthRayHit;
use crate::scene::EarthViewMode;
use std::sync::Arc;
use strata_render::camera64::DVec3;
use super::viewport::EarthViewport;

impl EarthViewport {
    /// Borrows the built-in retained [`crate::camera_controller::EarthCameraController`].
    #[inline]
    pub fn camera_controller(&self) -> &crate::camera_controller::EarthCameraController {
        &self.camera_controller
    }

    /// Mutably borrows the built-in retained [`crate::camera_controller::EarthCameraController`].
    /// Call [`Self::sync_camera_from_controller`] after direct mutations to push them to the GPU.
    #[inline]
    pub fn camera_controller_mut(&mut self) -> &mut crate::camera_controller::EarthCameraController {
        &mut self.camera_controller
    }

    #[inline]
    pub fn camera_dirty(&self) -> bool {
        self.camera_controller.is_dirty()
    }

    #[inline]
    pub fn take_camera_dirty(&mut self) -> bool {
        self.camera_controller.take_dirty()
    }

    #[inline]
    pub fn camera_revision(&self) -> u64 {
        self.camera_controller.revision()
    }

    pub fn set_camera_bindings(&mut self, bindings: crate::camera_controller::CameraBindings) {
        self.camera_controller.set_bindings(bindings);
    }

    /// Pushes the retained [`crate::camera_controller::EarthCameraController`] pose and view mode
    /// into GPU camera uniforms and background tile LOD streaming.
    pub fn sync_camera_from_controller(&mut self) {
        let mode = self.camera_controller.view_mode();
        if self.input.view_mode != mode {
            self.set_view_mode(mode);
        }
        let elev_on = self.input.elevation_enabled;
        let worker_ref = &self.worker;
        let (cam, up_opt) = self.camera_controller.to_camera_and_up_clamped(|lat, lon| {
            if elev_on {
                worker_ref.sample_ground_elevation_m(lat, lon)
            } else {
                0.0
            }
        });
        let vw = self.camera_controller.viewport_w.max(1.0);
        let vh = self.camera_controller.viewport_h.max(1.0);
        self.update_camera_with_up(&cam, up_opt, vw, vh);
    }

    /// Feeds a pointer button press into the built-in camera controller (automatically raycasting
    /// terrain under `(x, y)` for exact polar pivot orbiting).
    pub fn handle_pointer_down(
        &mut self,
        button: crate::camera_controller::CameraMouseButton,
        x: f64,
        y: f64,
        modifiers: crate::camera_controller::CameraModifiers,
    ) -> bool {
        let pivot = self.raycast_terrain(x, y).map(|h| h.geodetic());
        let started = self
            .camera_controller
            .handle_pointer_down(button, x, y, modifiers, pivot);
        if self.camera_controller.is_dirty() {
            self.sync_camera_from_controller();
        }
        started
    }

    /// Feeds pointer drag motion into the built-in camera controller with zero damping lag.
    pub fn handle_pointer_move(&mut self, x: f64, y: f64) -> bool {
        let moved = self.camera_controller.handle_pointer_move(x, y);
        if moved {
            self.sync_camera_from_controller();
        }
        moved
    }

    /// Feeds pointer button release into the built-in camera controller.
    pub fn handle_pointer_up(
        &mut self,
        button: crate::camera_controller::CameraMouseButton,
    ) -> bool {
        self.camera_controller.handle_pointer_up(button)
    }

    /// Feeds scroll wheel zoom into the built-in camera controller with cursor anchoring & floor clamp.
    pub fn handle_wheel(&mut self, delta_y: f64, x: f64, y: f64) -> bool {
        let elev_on = self.input.elevation_enabled;
        let worker_ref = &self.worker;
        let handled = self.camera_controller.handle_wheel(delta_y, x, y, |lat, lon| {
            if elev_on {
                worker_ref.sample_ground_elevation_m(lat, lon)
            } else {
                0.0
            }
        });
        if handled {
            self.sync_camera_from_controller();
        }
        handled
    }

    pub fn handle_key_down(&mut self, key: crate::camera_controller::CameraKey) -> bool {
        let handled = self.camera_controller.handle_key_down(key);
        if self.camera_controller.is_dirty() {
            self.sync_camera_from_controller();
        }
        handled
    }

    pub fn handle_key_up(&mut self, key: crate::camera_controller::CameraKey) -> bool {
        self.camera_controller.handle_key_up(key)
    }

    /// Initiates a smooth terrain-aware flight to `(geodetic, range_m, tilt_deg, heading_deg)`.
    pub fn fly_to(
        &mut self,
        geodetic: crate::geodesy::Geodetic,
        range_m: f64,
        tilt_deg: f64,
        heading_deg: f64,
    ) {
        self.camera_controller
            .fly_to(geodetic, range_m, tilt_deg, heading_deg);
    }

    /// Locks the active orbit center onto a static geodetic point at `range_m`.
    pub fn focus_static(&mut self, geodetic: crate::geodesy::Geodetic, range_m: f64) {
        self.camera_controller.focus_static(geodetic, range_m);
        self.sync_camera_from_controller();
    }

    /// Locks the active orbit center onto a static geodetic point and enables 2.5D lock.
    pub fn focus_static_locked_25d(&mut self, geodetic: crate::geodesy::Geodetic, range_m: f64) {
        self.camera_controller
            .focus_static_locked_25d(geodetic, range_m);
        self.sync_camera_from_controller();
    }

    /// Locks the active orbit center onto a dynamic scene entity (`EntityId`) at `range_m`.
    pub fn focus_target(&mut self, entity_id: crate::scene_graph::EntityId, range_m: f64) {
        self.camera_controller.focus_target(entity_id, range_m);
        let _ = self.step_camera(1.0 / 120.0);
    }

    /// Locks the active orbit center onto a dynamic scene entity and enables 2.5D lock.
    pub fn focus_target_locked_25d(
        &mut self,
        entity_id: crate::scene_graph::EntityId,
        range_m: f64,
    ) {
        self.camera_controller
            .focus_target_locked_25d(entity_id, range_m);
        let _ = self.step_camera(1.0 / 120.0);
    }

    pub fn clear_focus_lock(&mut self) {
        self.camera_controller.clear_focus_lock();
    }

    pub fn set_lock_25d(&mut self, locked: bool) {
        self.camera_controller.set_lock_25d(locked);
        if self.camera_controller.is_dirty() {
            self.sync_camera_from_controller();
        }
    }

    /// Toggles between 3D and 2D using revertible view snapshots and syncs the viewport immediately.
    pub fn toggle_2d_3d(&mut self) -> EarthViewMode {
        let mode = self.camera_controller.toggle_view_mode();
        self.set_view_mode(mode);
        self.sync_camera_from_controller();
        mode
    }

    /// Advances the built-in retained camera controller (entity tracking, flights, keyboard,
    /// momentum, zoom easing, near-plane anti-clip, and 2D/3D morph transitions) by `dt_s`
    /// seconds and publishes GPU camera updates automatically.
    ///
    /// Returns `true` if a redraw is required.
    pub fn step_camera(&mut self, dt_s: f64) -> bool {
        let morph = self.current_surface_morph();
        let elev_on = self.input.elevation_enabled;
        let worker_ref = &self.worker;
        let world_arc = Arc::clone(&self.world);
        let ctrl_dirty = self.camera_controller.step(
            dt_s,
            |lat, lon| {
                if elev_on {
                    worker_ref.sample_ground_elevation_m(lat, lon)
                } else {
                    0.0
                }
            },
            |eid| {
                world_arc.read().ok().and_then(|w| {
                    w.entity_world_geodetic(eid, elev_on, morph, &|lat, lon| {
                        if elev_on {
                            worker_ref.sample_ground_elevation_m(lat, lon)
                        } else {
                            0.0
                        }
                    })
                })
            },
        );
        let trans_dirty = self.step_transition(dt_s);
        if ctrl_dirty {
            self.sync_camera_from_controller();
        }
        ctrl_dirty || trans_dirty
    }

    // -------------------------------------------------------------------------
    // Modern Hierarchical Geospatial Scene Graph Convenience API (Pillar 2)
    // -------------------------------------------------------------------------

    pub fn register_mesh_handle(
        &mut self,
        geometry: crate::world::EarthGeometry,
    ) -> crate::scene_graph::MeshHandle {
        self.world_mut(|w| w.register_mesh_handle(geometry))
    }

    pub fn register_stl(
        &mut self,
        bytes: &[u8],
        unit_scale_m: f64,
        anchor: crate::world::ObjectAnchor,
    ) -> Result<crate::scene_graph::MeshHandle, String> {
        self.world_mut(|w| w.register_stl(bytes, unit_scale_m, anchor))
    }

    pub fn register_obj(
        &mut self,
        obj_text: &str,
        y_up: bool,
        unit_scale_m: f64,
        anchor: crate::world::ObjectAnchor,
    ) -> Result<crate::scene_graph::MeshHandle, String> {
        self.world_mut(|w| w.register_obj(obj_text, y_up, unit_scale_m, anchor))
    }

    pub fn register_gltf_json(
        &mut self,
        gltf_json: &str,
        external_bin: Option<&[u8]>,
        unit_scale_m: f64,
        anchor: crate::world::ObjectAnchor,
    ) -> Result<(crate::scene_graph::MeshHandle, crate::scene_graph::MaterialHandle), String> {
        self.world_mut(|w| w.register_gltf_json(gltf_json, external_bin, unit_scale_m, anchor))
    }

    pub fn register_material(
        &mut self,
        material: crate::scene_graph::PbrMaterial,
    ) -> crate::scene_graph::MaterialHandle {
        self.world_mut(|w| w.register_material(material))
    }

    pub fn update_material(
        &mut self,
        handle: crate::scene_graph::MaterialHandle,
        material: crate::scene_graph::PbrMaterial,
    ) -> bool {
        self.world_mut(|w| w.update_material(handle, material))
    }

    pub fn spawn_entity(
        &mut self,
        transform: crate::scene_graph::GeoTransform,
        kind: crate::scene_graph::EntityKind,
    ) -> crate::scene_graph::EntityId {
        self.world_mut(|w| w.spawn_entity(transform, kind))
    }

    pub fn spawn_group(
        &mut self,
        transform: crate::scene_graph::GeoTransform,
    ) -> crate::scene_graph::EntityId {
        self.world_mut(|w| w.spawn_group(transform))
    }

    pub fn spawn_mesh(
        &mut self,
        transform: crate::scene_graph::GeoTransform,
        mesh: crate::scene_graph::MeshHandle,
        material: crate::scene_graph::MaterialHandle,
    ) -> crate::scene_graph::EntityId {
        self.world_mut(|w| w.spawn_mesh(transform, mesh, material))
    }

    pub fn spawn_assembly(
        &mut self,
        transform: crate::scene_graph::GeoTransform,
        parts: Vec<crate::scene_graph::EntityPart>,
    ) -> crate::scene_graph::EntityId {
        self.world_mut(|w| w.spawn_assembly(transform, parts))
    }

    pub fn spawn_polyline(
        &mut self,
        polyline: crate::scene_graph::GeoPolyline,
    ) -> crate::scene_graph::EntityId {
        self.world_mut(|w| w.spawn_polyline(polyline))
    }

    pub fn spawn_marker(
        &mut self,
        transform: crate::scene_graph::GeoTransform,
        marker: crate::scene_graph::GeoMarker,
    ) -> crate::scene_graph::EntityId {
        self.world_mut(|w| w.spawn_marker(transform, marker))
    }

    pub fn spawn_selection_ring(
        &mut self,
        transform: crate::scene_graph::GeoTransform,
        inner_radius_m: f64,
        outer_radius_m: f64,
        material: crate::scene_graph::MaterialHandle,
    ) -> crate::scene_graph::EntityId {
        self.world_mut(|w| w.spawn_selection_ring(transform, inner_radius_m, outer_radius_m, material))
    }

    pub fn spawn_bounding_box(
        &mut self,
        transform: crate::scene_graph::GeoTransform,
        half_extents_m: [f64; 3],
        material: crate::scene_graph::MaterialHandle,
    ) -> crate::scene_graph::EntityId {
        self.world_mut(|w| w.spawn_bounding_box(transform, half_extents_m, material))
    }

    pub fn spawn_transform_gizmo(
        &mut self,
        transform: crate::scene_graph::GeoTransform,
        mode: crate::scene_graph::GizmoMode,
        x_mat: crate::scene_graph::MaterialHandle,
        y_mat: crate::scene_graph::MaterialHandle,
        z_mat: crate::scene_graph::MaterialHandle,
    ) -> crate::scene_graph::EntityId {
        self.world_mut(|w| w.spawn_transform_gizmo(transform, mode, x_mat, y_mat, z_mat))
    }

    pub fn set_parent(
        &mut self,
        child: crate::scene_graph::EntityId,
        parent: Option<crate::scene_graph::EntityId>,
    ) -> bool {
        self.world_mut(|w| w.set_parent(child, parent))
    }

    pub fn set_entity_transform(
        &mut self,
        id: crate::scene_graph::EntityId,
        transform: crate::scene_graph::GeoTransform,
    ) -> bool {
        self.world_mut(|w| w.set_entity_transform(id, transform))
    }

    pub fn set_entity_visible(&mut self, id: crate::scene_graph::EntityId, visible: bool) -> bool {
        self.world_mut(|w| w.set_entity_visible(id, visible))
    }

    pub fn set_part_transform(
        &mut self,
        entity_id: crate::scene_graph::EntityId,
        part_id: crate::scene_graph::PartId,
        local_offset_m: [f64; 3],
        local_rotation: crate::scene_graph::GeoRotation,
        local_scale: [f64; 3],
    ) -> bool {
        self.world_mut(|w| {
            w.set_part_transform(entity_id, part_id, local_offset_m, local_rotation, local_scale)
        })
    }

    pub fn remove_entity(&mut self, id: crate::scene_graph::EntityId) -> bool {
        self.world_mut(|w| w.remove_entity(id))
    }

    // -------------------------------------------------------------------------
    // Complete Native Raycasting, Projection & Manipulation API (Pillar 3)
    // -------------------------------------------------------------------------

    /// Unprojects viewport pixel `(screen_x, screen_y)` into a world-space [`crate::raycast::Ray3D`]
    /// consistent with the exact active camera and 2D/2.5D/3D surface morph.
    pub fn screen_to_ray(&self, screen_x: f64, screen_y: f64) -> Option<crate::raycast::Ray3D> {
        let vw = self.input.viewport.width as f64;
        let vh = self.input.viewport.height as f64;
        if vw <= 0.0 || vh <= 0.0 {
            return None;
        }
        let morph = self.current_surface_morph();
        let (origin, dir) = screen_to_ray_for_morph(
            screen_x,
            screen_y,
            vw,
            vh,
            &self.input.camera,
            morph,
            self.camera_up_dvec(),
        );
        Some(crate::raycast::Ray3D::new(origin, dir))
    }

    /// Projects a [`crate::geodesy::Geodetic`] or ECEF [`DVec3`] point into viewport screen
    /// coordinates consistent with the exact active camera and 2D/2.5D/3D surface morph.
    pub fn world_to_screen(
        &self,
        point: impl Into<crate::raycast::WorldPoint>,
    ) -> Option<crate::raycast::ProjectedScreenPoint> {
        let morph = self.current_surface_morph();
        crate::raycast::world_to_screen_for_morph(
            point,
            self.input.viewport.width as f64,
            self.input.viewport.height as f64,
            &self.input.camera,
            morph,
            self.camera_up_dvec(),
        )
    }

    /// Raycasts `(screen_x, screen_y)` against a constant-elevation surface `alt_msl_m` (metres MSL).
    pub fn raycast_elevation_plane(
        &self,
        screen_x: f64,
        screen_y: f64,
        alt_msl_m: f64,
    ) -> Option<EarthRayHit> {
        let ray = self.screen_to_ray(screen_x, screen_y)?;
        let morph = self.current_surface_morph();
        crate::raycast::raycast_elevation_plane_ray(ray, alt_msl_m, morph)
    }

    /// Raycasts `(screen_x, screen_y)` against the local horizontal tangent plane at `origin_geodetic`.
    pub fn raycast_tangent_plane(
        &self,
        screen_x: f64,
        screen_y: f64,
        origin_geodetic: crate::geodesy::Geodetic,
    ) -> Option<EarthRayHit> {
        let ray = self.screen_to_ray(screen_x, screen_y)?;
        let morph = self.current_surface_morph();
        crate::raycast::raycast_tangent_plane_ray(ray, origin_geodetic, morph)
    }

    /// Raycasts `(screen_x, screen_y)` against scene objects/entities/assemblies/markers/polylines
    /// matching `filter`, returning all hits sorted nearest-first by distance.
    pub fn raycast_objects(
        &self,
        screen_x: f64,
        screen_y: f64,
        filter: &crate::raycast::RaycastFilter,
    ) -> Vec<crate::raycast::ObjectRayHit> {
        let Some(ray) = self.screen_to_ray(screen_x, screen_y) else {
            return Vec::new();
        };
        let morph = self.current_surface_morph();
        let elev_on = self.input.elevation_enabled;
        let worker_ref = &self.worker;
        let Ok(guard) = self.world.read() else {
            return Vec::new();
        };
        crate::raycast::raycast_objects_ray(
            ray,
            self.input.viewport.height as f64,
            self.input.camera.fov_y_deg,
            elev_on,
            morph,
            &guard,
            filter,
            &|lat, lon| {
                if elev_on {
                    worker_ref.sample_ground_elevation_m(lat, lon)
                } else {
                    0.0
                }
            },
        )
    }

    /// Convenience helper returning the nearest object hit matching `filter`.
    pub fn raycast_object(
        &self,
        screen_x: f64,
        screen_y: f64,
        filter: &crate::raycast::RaycastFilter,
    ) -> Option<crate::raycast::ObjectRayHit> {
        self.raycast_objects(screen_x, screen_y, filter)
            .into_iter()
            .next()
    }

    /// Raycasts `(screen_x, screen_y)` against both matching scene objects AND the planetary
    /// terrain surface, returning all hits sorted nearest-first by distance.
    pub fn raycast_all(
        &self,
        screen_x: f64,
        screen_y: f64,
        filter: &crate::raycast::RaycastFilter,
    ) -> Vec<crate::raycast::SceneRayHit> {
        let Some(ray) = self.screen_to_ray(screen_x, screen_y) else {
            return Vec::new();
        };
        let morph = self.current_surface_morph();
        let elev_on = self.input.elevation_enabled;
        let worker_ref = &self.worker;
        let guard = self.world.read().ok();
        crate::raycast::raycast_all_ray(
            ray,
            self.input.viewport.height as f64,
            self.input.camera.fov_y_deg,
            elev_on,
            morph,
            guard.as_deref(),
            filter,
            &|lat, lon| {
                if elev_on {
                    worker_ref.sample_ground_elevation_m(lat, lon)
                } else {
                    0.0
                }
            },
        )
    }

    /// Projects viewport pixel `(screen_x, screen_y)` onto the closest point on an arbitrary world axis.
    pub fn project_screen_to_axis(
        &self,
        screen_x: f64,
        screen_y: f64,
        axis_origin_ecef: DVec3,
        axis_dir_ecef: DVec3,
    ) -> Option<crate::raycast::AxisProjection> {
        let ray = self.screen_to_ray(screen_x, screen_y)?;
        crate::raycast::project_ray_to_axis(ray, axis_origin_ecef, axis_dir_ecef)
    }

    /// Computes signed vertical Z/altitude drag displacement in metres between two screen pixels.
    pub fn vertical_drag_delta_m(
        &self,
        start_x: f64,
        start_y: f64,
        end_x: f64,
        end_y: f64,
        origin_geodetic: crate::geodesy::Geodetic,
    ) -> Option<f64> {
        let r0 = self.screen_to_ray(start_x, start_y)?;
        let r1 = self.screen_to_ray(end_x, end_y)?;
        let morph = self.current_surface_morph();
        crate::raycast::vertical_altitude_drag_delta_m(r0, r1, origin_geodetic, morph)
    }

    /// Computes exact horizontal tangent-plane drag delta between two screen pixels.
    pub fn horizontal_plane_drag_delta(
        &self,
        start_x: f64,
        start_y: f64,
        end_x: f64,
        end_y: f64,
        origin_geodetic: crate::geodesy::Geodetic,
    ) -> Option<crate::raycast::PlaneDragDelta> {
        let r0 = self.screen_to_ray(start_x, start_y)?;
        let r1 = self.screen_to_ray(end_x, end_y)?;
        let morph = self.current_surface_morph();
        crate::raycast::horizontal_plane_drag_delta(r0, r1, origin_geodetic, morph)
    }
}
