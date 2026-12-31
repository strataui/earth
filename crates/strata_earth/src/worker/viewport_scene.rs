use crate::geodesy::screen_to_ray_for_morph;
use crate::plugins::OceanWavesPlugin;
use crate::raycast::{raycast_surface_ray, raycast_viewport, EarthRayHit};
use crate::scene::EarthInput;
use crate::tiles::{TileProviderConfig, TileProviderPreset, TileSource};
use crate::world::{EarthObject, EarthObjectId, EarthWorld, ResolvedObjectTransform};
use std::sync::atomic::Ordering;
use super::types::EarthFetchDebugSnapshot;
use super::tile_worker::EarthViewportStats;
use super::viewport::EarthViewport;

impl EarthViewport {
    /// Immediately centers the viewport camera focus over `(lat_deg, lon_deg)` at `range_m`
    /// (preserving the current camera range when `None`).
    pub fn center_on_coordinates(&mut self, lat_deg: f64, lon_deg: f64, range_m: Option<f64>) {
        if !lat_deg.is_finite() || !lon_deg.is_finite() {
            return;
        }
        let mut cam = self.input.camera;
        cam.focus = crate::geodesy::Geodetic::new(
            crate::geodesy::clamp_latitude(lat_deg),
            crate::geodesy::wrap_longitude(lon_deg),
            0.0,
        );
        if let Some(r) = range_m.filter(|v| v.is_finite() && *v > 0.0) {
            let target = r.clamp(
                crate::controller::MIN_RANGE_M,
                crate::controller::MAX_RANGE_M,
            );
            let [ex, ey, ez] = cam.eye_offset_m;
            let norm = (ex * ex + ey * ey + ez * ez).sqrt();
            if norm > 1e-3 {
                let s = target / norm;
                cam.eye_offset_m = [ex * s, ey * s, ez * s];
            } else {
                cam.eye_offset_m = [0.0, 0.0, target];
            }
        }
        let vw = self.input.viewport.width.max(1.0) as f64;
        let vh = self.input.viewport.height.max(1.0) as f64;
        self.update_camera_with_up(&cam, None, vw, vh);
    }

    /// Returns the current progressive idle refinement weight (`0.0` moving/off, `0.5` stage 1, `1.0` stage 2).
    #[inline]
    pub fn idle_refinement_factor(&self) -> f32 {
        if !self.input.idle_high_res.enabled {
            0.0
        } else {
            match self.idle_stage {
                0 => 0.0,
                1 => 0.5,
                _ => 1.0,
            }
        }
    }

    /// Returns the current progressive idle refinement stage (`0` moving/off, `1` medium, `2` full).
    #[inline]
    pub fn idle_refinement_stage(&self) -> u8 {
        if !self.input.idle_high_res.enabled {
            0
        } else {
            self.idle_stage
        }
    }

    /// Returns `true` when idle high-res refinement is enabled and currently refining the stationary view.
    #[inline]
    pub fn is_idle_high_res_active(&self) -> bool {
        self.input.idle_high_res.enabled && self.idle_stage > 0
    }

    fn coastal_sdf_refinement_pending(&self) -> bool {
        if self.worker.surface_distance_field_enabled()
            && self.worker.surface_distance_refinement_pending()
        {
            return true;
        }
        if !self.input.ocean_waves.enabled || !self.input.ocean_waves.coastal_shoaling {
            return false;
        }
        self.plugins
            .with_plugin::<OceanWavesPlugin, _>(OceanWavesPlugin::ID, |p| {
                p.needs_coastal_sdf_refinement()
            })
            .unwrap_or(false)
    }

    /// Advances stationary-camera idle high-resolution refinement by `dt_s` seconds.
    ///
    /// Also dispatches a single background coastal SDF settle pass when a motion-throttled
    /// or draft-resolution coastal SDF is pending after the camera stops moving.
    pub fn step_idle_refinement(&mut self, dt_s: f64, is_interacting: bool) -> bool {
        let dt = dt_s.clamp(0.0, 0.25);
        let mut queued_worker = false;
        let mut idle_refined = false;

        if !self.input.idle_high_res.enabled || is_interacting {
            let was_refined = self.idle_stage != 0;
            self.idle_elapsed_s = 0.0;
            self.idle_stage = 0;
            if was_refined && !self.stopped.load(Ordering::Relaxed) {
                self.worker
                    .request_update_with_idle(self.input.clone(), 0.0);
                queued_worker = true;
            }
            idle_refined = was_refined;
        } else {
            self.idle_elapsed_s += dt;
            let delay1 = self.input.idle_high_res.idle_delay_s.clamp(0.05, 10.0);
            let delay2 = delay1 * 2.2;
            let next_stage = if self.idle_elapsed_s >= delay2 {
                2
            } else if self.idle_elapsed_s >= delay1 {
                1
            } else {
                0
            };
            if next_stage != self.idle_stage {
                self.idle_stage = next_stage;
                if !self.stopped.load(Ordering::Relaxed) {
                    let idle_f = self.idle_refinement_factor();
                    self.worker
                        .request_update_with_idle(self.input.clone(), idle_f);
                    queued_worker = true;
                }
                idle_refined = true;
            }
        }

        // Refine any motion-throttled or 64x64 draft coastal SDF to full 128x128 once settled,
        // independently of `idle_high_res.enabled` (e.g. EarthQualityPreset::High).
        if is_interacting {
            self.coastal_settle_elapsed_s = 0.0;
            self.coastal_settle_dispatched = false;
        } else if !self.coastal_settle_dispatched && self.coastal_sdf_refinement_pending() {
            self.coastal_settle_elapsed_s += dt;
            if self.coastal_settle_elapsed_s >= 0.20 {
                self.coastal_settle_dispatched = true;
                if !queued_worker && !self.stopped.load(Ordering::Relaxed) {
                    let idle_f = self.idle_refinement_factor();
                    self.worker
                        .request_update_with_idle(self.input.clone(), idle_f);
                }
                idle_refined = true;
            }
        }

        idle_refined
    }

    /// Updates full [`EarthInput`] configuration (`layers`, `surface_mode`, `camera`, `viewport`, etc.).
    pub fn update_input(&mut self, input: &EarthInput) {
        let prev_canon = Self::is_input_canonical_2d(&self.input);
        self.input = input.clone();
        let target = self.input.low_level_state().map_2d_morph;
        self.target_morph = target;
        self.linear_morph = target;
        let pose_sig = Self::camera_pose_signature(&self.input);
        if pose_sig != self.last_camera_pose_sig || !self.input.idle_high_res.enabled {
            self.last_camera_pose_sig = pose_sig;
            self.idle_elapsed_s = 0.0;
            self.idle_stage = 0;
        }
        let next_canon = Self::is_input_canonical_2d(&self.input);
        if prev_canon != next_canon {
            if !self.stopped.load(Ordering::Relaxed) {
                let idle_f = self.idle_refinement_factor();
                self.worker
                    .request_update_with_idle(self.input.clone(), idle_f);
                self.worker.flush();
            }
            self.publish_camera_and_overlays();
        } else {
            self.publish_camera_and_overlays();
            if !self.stopped.load(Ordering::Relaxed) {
                let idle_f = self.idle_refinement_factor();
                self.worker
                    .request_update_with_idle(self.input.clone(), idle_f);
            }
        }
    }

    /// Returns the active [`TileProviderConfig`] configured on this viewport.
    pub fn tile_provider(&self) -> &TileProviderConfig {
        &self.active_provider
    }

    /// Switches the active Tile API provider at runtime, clearing stale GPU/network imagery
    /// caches while preserving elevation meshes when the elevation source is unchanged.
    pub fn set_tile_provider(&mut self, config: TileProviderConfig) {
        let elev_changed = self.active_provider.elevation != config.elevation
            || self.active_provider.api_key != config.api_key
            || self.active_provider.headers != config.headers;
        self.active_provider = config.clone();
        self.input.max_tile_level = config.max_imagery_level.clamp(4, 19);
        self.idle_elapsed_s = 0.0;
        self.idle_stage = 0;
        self.worker.set_tile_provider(config, elev_changed);
        if !self.stopped.load(Ordering::Relaxed) {
            self.worker
                .request_update_with_idle(self.input.clone(), 0.0);
        }
    }

    /// Switches the active map/satellite preset on this viewport cleanly.
    pub fn set_tile_preset(&mut self, preset: TileProviderPreset) {
        self.set_tile_provider(TileProviderConfig::preset(preset));
    }

    /// Replaces the underlying [`TileSource`] cleanly and rebuilds terrain textures & meshes.
    pub fn set_tile_source(&mut self, source: Box<dyn TileSource + Send>) {
        self.idle_elapsed_s = 0.0;
        self.idle_stage = 0;
        self.worker.set_tile_source(source);
        if !self.stopped.load(Ordering::Relaxed) {
            self.worker
                .request_update_with_idle(self.input.clone(), 0.0);
        }
    }

    /// Blocks until the most recently queued worker request has updated `RetainedScene3D`.
    pub fn sync_now(&self) {
        self.worker.flush();
    }

    pub fn stats(&self) -> EarthViewportStats {
        self.worker.stats()
    }

    /// Captures a live terrain-resolution and streaming-fetch debug snapshot from the
    /// background tile worker and active streaming [`TileSource`].
    pub fn fetch_debug_snapshot(
        &self,
        max_queued: usize,
        max_recent: usize,
    ) -> EarthFetchDebugSnapshot {
        self.worker.fetch_debug_snapshot(max_queued, max_recent)
    }

    /// Samples terrain elevation in metres above the WGS84 ellipsoid at `(lat_deg, lon_deg)`.
    ///
    /// Returns `0.0` when elevation displacement is disabled or no elevation patch covers the point.
    pub fn sample_ground_elevation_m(&self, lat_deg: f64, lon_deg: f64) -> f64 {
        if !self.input.elevation_enabled {
            return 0.0;
        }
        self.worker.sample_ground_elevation_m(lat_deg, lon_deg)
    }

    /// Enables or disables independent background building of the [`crate::surface_field::SurfaceDistanceField`].
    ///
    /// When `ocean_waves.enabled && ocean_waves.coastal_shoaling` is already enabled, the distance
    /// field is shared automatically from the exact same off-thread EDT pass with zero duplicate work.
    /// Enabling this flag additionally builds the distance field when ocean waves / coastal shoaling
    /// are disabled or in low-altitude `Mode2D` views.
    pub fn set_surface_distance_field_enabled(&mut self, enabled: bool) {
        self.user_surface_distance_field_enabled = enabled;
        self.sync_effective_surface_distance_field();
    }

    /// Returns whether independent background [`crate::surface_field::SurfaceDistanceField`] building is enabled.
    #[inline]
    pub fn surface_distance_field_enabled(&self) -> bool {
        self.worker.surface_distance_field_enabled()
    }

    /// Returns a lock-free `Arc`-backed [`crate::surface_field::SurfaceDistanceField`] snapshot
    /// covering the active low-altitude region in O(1), if available.
    #[inline]
    pub fn surface_distance_field(&self) -> Option<crate::surface_field::SurfaceDistanceField> {
        self.worker.surface_distance_field()
    }

    /// Samples local surface water classification, terrain elevation, and proximity/orientation
    /// relative to the nearest land boundary at `(lat_deg, lon_deg)` in O(1).
    ///
    /// When `(lat_deg, lon_deg)` falls inside the active [`crate::surface_field::SurfaceDistanceField`],
    /// returns bilinearly interpolated Euclidean land distance and directional vectors; otherwise
    /// falls back to point-level water classification with `distance_to_land_m: None`.
    pub fn sample_surface_proximity(
        &self,
        lat_deg: f64,
        lon_deg: f64,
    ) -> crate::surface_field::SurfaceProximitySample {
        let elevation_m = self.sample_ground_elevation_m(lat_deg, lon_deg);
        if let Some(field) = self.worker.surface_distance_field() {
            if let Some(mut sample) = field.sample(lat_deg, lon_deg) {
                sample.elevation_m = elevation_m;
                return sample;
            }
        }
        let water_weight = self.worker.sample_water_weight_fallback(
            lat_deg,
            lon_deg,
            elevation_m,
            self.input.tile_projection,
        );
        crate::surface_field::SurfaceProximitySample {
            water_weight,
            elevation_m,
            distance_to_land_m: None,
            edge_margin_m: 0.0,
            is_interior_exact: false,
            toward_land_en: [0.0, 0.0],
            away_from_land_en: [0.0, 0.0],
            contour_tangent_en: [0.0, 0.0],
            cell_size_m: 0.0,
            is_draft: false,
        }
    }

    /// Borrows the geodetic [`EarthWorld`] for read inspection.
    pub fn world<R>(&self, f: impl FnOnce(&EarthWorld) -> R) -> R {
        let guard = self.world.read().expect("EarthWorld lock poisoned");
        f(&guard)
    }

    /// Mutates the geodetic [`EarthWorld`] and immediately publishes updated GPU object instances.
    pub fn world_mut<R>(&mut self, f: impl FnOnce(&mut EarthWorld) -> R) -> R {
        let out = {
            let mut guard = self.world.write().expect("EarthWorld lock poisoned");
            f(&mut guard)
        };
        self.refresh_world_objects();
        out
    }

    /// Spawns a geodetic [`EarthObject`] into the world and immediately publishes its GPU instance.
    pub fn spawn_object(&mut self, object: EarthObject) -> EarthObjectId {
        self.world_mut(|w| w.spawn(object))
    }

    /// Validated convenience wrapper spawning a glTF 2.0 binary (`.glb`) object and returning a `Result`.
    pub fn spawn_glb(
        &mut self,
        position: crate::geodesy::GeoPosition,
        bytes: &[u8],
        unit_scale_m: f64,
        anchor: crate::world::ObjectAnchor,
    ) -> Result<EarthObjectId, String> {
        self.world_mut(|w| w.spawn_glb(position, bytes, unit_scale_m, anchor))
    }

    /// Updates a [`crate::world::EarthGeometry::Polyline`] object's vertices in place without leaking CPU or GPU meshes.
    pub fn set_polyline_points(
        &mut self,
        id: EarthObjectId,
        points: Vec<crate::geodesy::GeoPosition>,
    ) -> bool {
        self.world_mut(|w| w.set_polyline_points(id, points))
    }

    /// Updates a [`crate::world::EarthGeometry::Polyline`] object's tube radius in place without leaking CPU or GPU meshes.
    pub fn set_polyline_radius(&mut self, id: EarthObjectId, radius_m: f64) -> bool {
        self.world_mut(|w| w.set_polyline_radius(id, radius_m))
    }

    /// Replaces `id`'s [`crate::world::EarthGeometry`] in place and evicts any unreferenced mesh buffers.
    pub fn replace_geometry(
        &mut self,
        id: EarthObjectId,
        geometry: crate::world::EarthGeometry,
    ) -> bool {
        self.world_mut(|w| w.replace_geometry(id, geometry))
    }

    /// Removes a geodetic [`EarthObject`] by ID, returning `true` if it existed.
    pub fn remove_object(&mut self, id: EarthObjectId) -> bool {
        self.world_mut(|w| w.remove(id))
    }

    /// Removes all geodetic [`EarthObject`]s from the world.
    pub fn clear_objects(&mut self) {
        self.world_mut(|w| w.clear());
    }

    /// Returns `true` if the world currently contains at least one visible object with a non-empty [`EarthObject::label`].
    pub fn has_labeled_objects(&self) -> bool {
        let Ok(guard) = self.world.read() else {
            return false;
        };
        let has = guard.iter().any(|(_, obj)| {
            obj.visible && obj.label.as_ref().is_some_and(|s| !s.trim().is_empty())
        });
        has
    }

    /// Projects all visible [`EarthObject::label`] annotations into screen coordinates for HUD overlay rendering.
    pub fn project_object_labels(&self) -> Vec<crate::labels::ProjectedEarthLabel> {
        let Ok(guard) = self.world.read() else {
            return Vec::new();
        };
        if guard.is_empty() {
            return Vec::new();
        }
        let morph = self.current_surface_morph();
        let placement = self
            .input
            .camera
            .placement_for_morph(morph, self.camera_up_dvec());
        let vp_h = self.input.viewport.height.max(1.0) as f64;
        let fov_y = self.input.camera.fov_y_deg;
        let elev_on = self.input.elevation_enabled;
        let worker_ref = &self.worker;
        let projector = crate::labels::EarthScreenProjector::from_input(&self.input);
        let vw = self.input.viewport.width.max(1.0);
        let vh = self.input.viewport.height.max(1.0);
        let mut out = Vec::new();
        for (id, obj) in guard.iter() {
            if !obj.visible {
                continue;
            }
            let Some(ref raw_label) = obj.label else {
                continue;
            };
            let text = raw_label.trim();
            if text.is_empty() {
                continue;
            }
            let Some(tf) = guard.resolve_object_transform(
                id,
                placement.eye,
                vp_h,
                fov_y,
                elev_on,
                morph,
                &|lat, lon| {
                    if elev_on {
                        worker_ref.sample_ground_elevation_m(lat, lon)
                    } else {
                        0.0
                    }
                },
            ) else {
                continue;
            };
            let z_col = tf.model_cols[2];
            let z_scale =
                ((z_col[0] as f64).powi(2) + (z_col[1] as f64).powi(2) + (z_col[2] as f64).powi(2))
                    .sqrt();
            let top_lift_m = (tf.local_aabb_max[2].max(0.0) as f64) * z_scale;
            let label_alt_m = tf.resolved_altitude_m + top_lift_m;
            let Some((raw_x, raw_y, ndc_x, ndc_y, horizon_fade)) =
                projector.project_raw(obj.position.lat_deg, obj.position.lon_deg, label_alt_m)
            else {
                continue;
            };
            if horizon_fade <= 0.03 || ndc_x.abs() > 0.98 || ndc_y.abs() > 0.98 {
                continue;
            }
            let c = obj.material.color;
            let rgb = [
                ((c.r().clamp(0.45, 1.0)) * 255.0).round() as u8,
                ((c.g().clamp(0.45, 1.0)) * 255.0).round() as u8,
                ((c.b().clamp(0.45, 1.0)) * 255.0).round() as u8,
            ];
            out.push(crate::labels::ProjectedEarthLabel {
                id: 0xE0B7_0000_0000_0000u64 ^ id.0,
                text: text.to_string(),
                subtitle: None,
                kind: crate::labels::EarthLabelKind::City,
                icon: crate::labels::EarthLabelIcon::CityDot,
                screen_x: raw_x.clamp(16.0, (vw - 16.0).max(16.0)),
                screen_y: (raw_y - 10.0).clamp(14.0, (vh - 14.0).max(14.0)),
                alpha: horizon_fade.clamp(0.0, 1.0),
                rgb,
                font_px: 12.5,
            });
        }
        out
    }

    /// Evaluates the live world transform (including resolved `Terrain` vs `SeaLevel` altitude)
    /// for `id` under the current heightmap and view-morph state.
    pub fn resolve_object_transform(&self, id: EarthObjectId) -> Option<ResolvedObjectTransform> {
        let morph = self.current_surface_morph();
        let placement = self
            .input
            .camera
            .placement_for_morph(morph, self.camera_up_dvec());
        let vp_h = self.input.viewport.height.max(1.0) as f64;
        let fov_y = self.input.camera.fov_y_deg;
        let elev_on = self.input.elevation_enabled;
        let worker_ref = &self.worker;
        let guard = self.world.read().ok()?;
        guard.resolve_object_transform(
            id,
            placement.eye,
            vp_h,
            fov_y,
            elev_on,
            morph,
            &|lat, lon| {
                if elev_on {
                    worker_ref.sample_ground_elevation_m(lat, lon)
                } else {
                    0.0
                }
            },
        )
    }

    /// Raycasts viewport pixel `(screen_x, screen_y)` against pickable [`EarthWorld`] objects
    /// and the active planetary surface (terrain heightmap when `elevation_enabled`, sea level when off).
    pub fn raycast(&self, screen_x: f64, screen_y: f64) -> Option<EarthRayHit> {
        let morph = self.current_surface_morph();
        let elev_on = self.input.elevation_enabled;
        let worker_ref = &self.worker;
        let guard = self.world.read().ok()?;
        raycast_viewport(
            screen_x,
            screen_y,
            self.input.viewport.width as f64,
            self.input.viewport.height as f64,
            &self.input.camera,
            self.camera_up_dvec(),
            elev_on,
            morph,
            Some(&guard),
            &|lat, lon| {
                if elev_on {
                    worker_ref.sample_ground_elevation_m(lat, lon)
                } else {
                    0.0
                }
            },
        )
    }

    /// Raycasts viewport pixel `(screen_x, screen_y)` strictly against the planetary surface
    /// (ignoring pickable [`EarthObject`]s).
    pub fn raycast_terrain(&self, screen_x: f64, screen_y: f64) -> Option<EarthRayHit> {
        let morph = self.current_surface_morph();
        let elev_on = self.input.elevation_enabled;
        let worker_ref = &self.worker;
        let (ray_origin, ray_dir) = screen_to_ray_for_morph(
            screen_x,
            screen_y,
            self.input.viewport.width as f64,
            self.input.viewport.height as f64,
            &self.input.camera,
            morph,
            self.camera_up_dvec(),
        );
        raycast_surface_ray(ray_origin, ray_dir, elev_on, morph, &|lat, lon| {
            if elev_on {
                worker_ref.sample_ground_elevation_m(lat, lon)
            } else {
                0.0
            }
        })
    }

    // -------------------------------------------------------------------------
    // Native Retained Camera Controller Integration (Pillar 1)
    // -------------------------------------------------------------------------

}
