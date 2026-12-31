use std::time::Instant;

use strata_render::camera64::DVec3;

use crate::controller::{
    altitude_for_zoom_2d, zoom_2d_for_altitude, FULL_3D_PITCH_CUTOFF_M,
    FULL_3D_ROLL_SETTLE_DELAY_S,
};
use crate::geodesy::{
    clamp_latitude, ecef_to_geodetic, offset_geodetic_enu_m, screen_to_ray_for_morph,
    stabilized_surface_morph, wgs84, wrap_longitude, EarthCamera, Geodetic, LocalFrame,
    TileProjection,
};
use crate::scene::EarthViewMode;
use crate::scene_graph::EntityId;

use super::math::{
    normalize3, normalize_deg, rotate_axis_angle, shortest_angle_delta_deg, smootherstep01,
    smoothstep01, unit_to_lat_lon,
};
use super::{
    CameraKey, CameraMouseAction, DragSample, EarthCameraController, OrbitCenter, DRAG_VEL_WINDOW,
};

impl EarthCameraController {
    /// Advances dynamic target tracking, terrain-aware `fly_to`, keyboard motion, ground settling,
    /// release momentum, zoom easing, and 6-point near-plane footprint terrain anti-clip.
    ///
    /// Returns `true` if camera state changed and a redraw should be scheduled.
    pub fn step(
        &mut self,
        dt_s: f64,
        ground_sampler: impl Fn(f64, f64) -> f64,
        entity_resolver: impl Fn(EntityId) -> Option<Geodetic>,
    ) -> bool {
        let dt = if dt_s.is_finite() {
            dt_s.clamp(0.0, 0.1)
        } else {
            0.0
        };
        if dt <= 0.0 {
            return false;
        }

        let is_2d = self.view_mode == EarthViewMode::Mode2D;
        let mut changed = false;
        let mut motion_active = false;

        // 1. Dynamic target tracking (`focus_target`)
        if self.step_entity_tracking(&entity_resolver) {
            changed = true;
            motion_active = true;
        }

        // 2. Smooth terrain-aware `fly_to` animation
        if self.step_active_flight(dt, is_2d, &ground_sampler) {
            changed = true;
            motion_active = true;
        }

        // 3. Held keyboard continuous controls
        if self.step_held_keys(dt, is_2d, &ground_sampler) {
            changed = true;
            motion_active = true;
        }

        // 4. Passive focus ground height settling (only when not locked to a static/entity height)
        if self.step_ground_settling(dt, is_2d, &ground_sampler) {
            changed = true;
        }

        // 5. Release momentum damping (STRICTLY when not dragging — zero active-drag lag)
        if self.step_release_momentum(dt, is_2d) {
            changed = true;
            motion_active = true;
        }

        // 6. Smooth log-range zoom easing with strict ground-floor clamp
        if self.step_zoom_easing(dt, &ground_sampler) {
            changed = true;
            motion_active = true;
        }

        // 7-8. Smooth 2.5D -> Full 3D pitch taper, idle roll zeroing, and anti-clip lift
        if !is_2d {
            let (tilt_changed, tilt_active) = self.step_tilt_and_anti_clip(
                dt,
                motion_active,
                &ground_sampler,
            );
            changed |= tilt_changed;
            let _ = tilt_active;
        } else {
            self.anti_clip_lift_m = 0.0;
        }

        if changed {
            self.mark_dirty();
        }
        changed
    }

    fn step_entity_tracking(
        &mut self,
        entity_resolver: &dyn Fn(EntityId) -> Option<Geodetic>,
    ) -> bool {
        if let Some(OrbitCenter::Entity(eid)) = self.orbit_center {
            if let Some(target_geo) = entity_resolver(eid) {
                let target_lat = clamp_latitude(target_geo.lat_deg).clamp(-89.95, 89.95);
                let target_lon = wrap_longitude(target_geo.lon_deg);
                if (target_lat - self.lat_deg).abs() > 1e-9
                    || (target_lon - self.lon_deg).abs() > 1e-9
                    || (target_geo.height_m - self.focus_ground_m).abs() > 1e-4
                {
                    self.lat_deg = target_lat;
                    self.lon_deg = target_lon;
                    self.focus_ground_m = target_geo.height_m;
                    return true;
                }
            }
        }
        false
    }

    fn step_active_flight(
        &mut self,
        dt: f64,
        is_2d: bool,
        ground_sampler: &dyn Fn(f64, f64) -> f64,
    ) -> bool {
        let Some(mut fl) = self.active_flight else {
            return false;
        };
        fl.elapsed_s = (fl.elapsed_s + dt).min(fl.duration_s);
        let u = smootherstep01(fl.elapsed_s / fl.duration_s.max(1e-6));

        if is_2d {
            let s_lat = fl.start_lat_deg.clamp(-85.05112878, 85.05112878);
            let e_lat = fl.target_geo.lat_deg.clamp(-85.05112878, 85.05112878);
            let d_lon = shortest_angle_delta_deg(fl.start_lon_deg, fl.target_geo.lon_deg);
            self.lat_deg = (s_lat + (e_lat - s_lat) * u).clamp(-85.05112878, 85.05112878);
            self.lon_deg = wrap_longitude(fl.start_lon_deg + d_lon * u);
        } else {
            let theta = fl.central_angle_rad;
            let dir = if theta < 1e-6 {
                fl.target_dir
            } else if theta > std::f64::consts::PI - 1e-4 {
                let u0 = DVec3::new(fl.start_dir[0], fl.start_dir[1], fl.start_dir[2]);
                let axis = DVec3::new(
                    fl.antipodal_axis[0],
                    fl.antipodal_axis[1],
                    fl.antipodal_axis[2],
                );
                let v = rotate_axis_angle(u0, axis, u * theta).normalize();
                [v.x, v.y, v.z]
            } else {
                let s = theta.sin();
                let a = ((1.0 - u) * theta).sin() / s;
                let b = (u * theta).sin() / s;
                normalize3([
                    a * fl.start_dir[0] + b * fl.target_dir[0],
                    a * fl.start_dir[1] + b * fl.target_dir[1],
                    a * fl.start_dir[2] + b * fl.target_dir[2],
                ])
            };
            let (lat, lon) = unit_to_lat_lon(dir);
            self.lat_deg = lat;
            self.lon_deg = lon;
        }

        // Parabolic log-range arc: start -> apex -> target
        let ln_start = fl.start_range_m.max(0.05).ln();
        let ln_apex = fl.apex_range_m.max(0.05).ln();
        let ln_end = fl.target_range_m.max(0.05).ln();
        let ln_r = (1.0 - u) * (1.0 - u) * ln_start
            + 2.0 * (1.0 - u) * u * ln_apex
            + u * u * ln_end;
        let max_r = self.effective_max_range_m();
        self.range_m = ln_r.exp().clamp(self.min_range_m, max_r);
        self.target_range_m = self.range_m;

        // Terrain-aware altitude interpolation toward destination terrain or requested height
        let dest_dem = if is_2d {
            0.0
        } else {
            ground_sampler(fl.target_geo.lat_deg, fl.target_geo.lon_deg).max(0.0)
        };
        let dest_alt = fl.target_geo.height_m.max(dest_dem);
        self.focus_ground_m = fl.start_alt_m + (dest_alt - fl.start_alt_m) * u;

        if !is_2d {
            let dh = shortest_angle_delta_deg(fl.start_heading_deg, fl.target_heading_deg);
            self.heading_deg = normalize_deg(fl.start_heading_deg + dh * u);
            let desired_tilt = fl.start_tilt_deg + (fl.target_tilt_deg - fl.start_tilt_deg) * u;
            self.tilt_deg = desired_tilt.clamp(0.0, self.max_tilt_for_range(self.range_m));
        } else {
            self.heading_deg = 0.0;
            self.tilt_deg = 0.0;
        }

        if fl.elapsed_s >= fl.duration_s - 1e-9 {
            self.lat_deg = if is_2d {
                fl.target_geo.lat_deg.clamp(-85.05112878, 85.05112878)
            } else {
                fl.target_geo.lat_deg
            };
            self.lon_deg = fl.target_geo.lon_deg;
            self.focus_ground_m = dest_alt;
            self.range_m = fl.target_range_m;
            self.target_range_m = fl.target_range_m;
            self.heading_deg = fl.target_heading_deg;
            self.tilt_deg = fl.target_tilt_deg;
            self.active_flight = None;
        } else {
            self.active_flight = Some(fl);
        }
        true
    }

    fn step_held_keys(
        &mut self,
        dt: f64,
        is_2d: bool,
        ground_sampler: &dyn Fn(f64, f64) -> f64,
    ) -> bool {
        if !self.bindings.keyboard_enabled || self.held_keys.is_empty() {
            return false;
        }
        let mut active = false;
        let span_m = 2.0 * self.range_m * (self.fov_y_deg.to_radians() * 0.5).tan();
        let pan_step = span_m * self.bindings.key_pan_span_per_s * dt;
        let mut fwd = 0.0;
        let mut right = 0.0;
        if self.held_keys.contains(&self.bindings.pan_forward)
            || self.held_keys.contains(&CameraKey::Up)
        {
            fwd += pan_step;
        }
        if self.held_keys.contains(&self.bindings.pan_backward)
            || self.held_keys.contains(&CameraKey::Down)
        {
            fwd -= pan_step;
        }
        if self.held_keys.contains(&self.bindings.pan_right)
            || self.held_keys.contains(&CameraKey::Right)
        {
            right += pan_step;
        }
        if self.held_keys.contains(&self.bindings.pan_left)
            || self.held_keys.contains(&CameraKey::Left)
        {
            right -= pan_step;
        }
        if fwd.abs() > 1e-6 || right.abs() > 1e-6 {
            self.active_flight = None;
            if is_2d {
                self.note_2d_movement();
            } else if self.unlock_orbit_center_on_pan {
                self.orbit_center = None;
            }
            let h = if is_2d {
                0.0
            } else {
                self.heading_deg.to_radians()
            };
            let d_east = right * h.cos() + fwd * h.sin();
            let d_north = -right * h.sin() + fwd * h.cos();
            let next = offset_geodetic_enu_m(
                Geodetic::new(self.lat_deg, self.lon_deg, 0.0),
                d_east,
                d_north,
                0.0,
            );
            let lat_lim = if is_2d { 85.05112878 } else { 89.95 };
            self.lat_deg = next.lat_deg.clamp(-lat_lim, lat_lim);
            self.lon_deg = wrap_longitude(next.lon_deg);
            active = true;
        }
        if !is_2d && self.bindings.orbit_enabled {
            let mut dh = 0.0;
            if self.held_keys.contains(&self.bindings.orbit_left) {
                dh -= self.bindings.key_orbit_deg_per_s * dt;
            }
            if self.held_keys.contains(&self.bindings.orbit_right) {
                dh += self.bindings.key_orbit_deg_per_s * dt;
            }
            if dh.abs() > 1e-6 {
                self.heading_deg = normalize_deg(self.heading_deg + dh);
                active = true;
            }
        }
        if self.bindings.zoom_enabled {
            let mut d_ln = 0.0;
            if self.held_keys.contains(&self.bindings.zoom_in) {
                d_ln -= self.bindings.key_zoom_ln_per_s * dt;
            }
            if self.held_keys.contains(&self.bindings.zoom_out) {
                d_ln += self.bindings.key_zoom_ln_per_s * dt;
            }
            if d_ln.abs() > 1e-6 {
                if is_2d {
                    self.note_2d_movement();
                }
                let floor_r = self.compute_effective_floor_range_m(ground_sampler);
                let max_r = self.effective_max_range_m();
                let next_r = (self.target_range_m * d_ln.exp()).clamp(floor_r, max_r);
                if (next_r - self.target_range_m).abs() > 1e-6 {
                    self.target_range_m = next_r;
                    active = true;
                }
            }
        }
        active
    }

    fn step_ground_settling(
        &mut self,
        dt: f64,
        is_2d: bool,
        ground_sampler: &dyn Fn(f64, f64) -> f64,
    ) -> bool {
        if self.orbit_center.is_some() || self.active_flight.is_some() {
            return false;
        }
        let sampled_ground = if is_2d {
            0.0
        } else {
            ground_sampler(self.lat_deg, self.lon_deg).max(0.0)
        };
        if self.ground_needs_snap {
            let changed = (sampled_ground - self.focus_ground_m).abs() > 0.05;
            if changed {
                self.focus_ground_m = sampled_ground;
            }
            if sampled_ground > 0.0 || is_2d {
                self.ground_needs_snap = false;
            }
            changed
        } else if (sampled_ground - self.focus_ground_m).abs() > 0.05 {
            let alpha = 1.0 - (-12.0 * dt).exp();
            self.focus_ground_m += (sampled_ground - self.focus_ground_m) * alpha;
            true
        } else {
            self.focus_ground_m = sampled_ground;
            false
        }
    }

    fn step_release_momentum(&mut self, dt: f64, is_2d: bool) -> bool {
        if self.active_action != CameraMouseAction::None || !self.bindings.enable_momentum {
            return false;
        }
        let mut active = false;
        let decay = (-3.2 * dt).exp();
        if self.pan_vel_enu_m_s.0.hypot(self.pan_vel_enu_m_s.1) > (self.range_m * 1e-4).max(0.05) {
            let de = self.pan_vel_enu_m_s.0 * dt;
            let dn = self.pan_vel_enu_m_s.1 * dt;
            if is_2d {
                let deg_per_m = 1.0 / wgs84::A.to_radians();
                self.lon_deg = wrap_longitude(self.lon_deg + de * deg_per_m);
                self.lat_deg = (self.lat_deg + dn * deg_per_m).clamp(-85.05112878, 85.05112878);
            } else {
                let next = offset_geodetic_enu_m(
                    Geodetic::new(self.lat_deg, self.lon_deg, 0.0),
                    de,
                    dn,
                    0.0,
                );
                self.lat_deg = next.lat_deg.clamp(-89.95, 89.95);
                self.lon_deg = wrap_longitude(next.lon_deg);
            }
            self.pan_vel_enu_m_s.0 *= decay;
            self.pan_vel_enu_m_s.1 *= decay;
            active = true;
        } else {
            self.pan_vel_enu_m_s = (0.0, 0.0);
        }

        if !is_2d && (self.orbit_vel_deg_s.0.abs() > 0.05 || self.orbit_vel_deg_s.1.abs() > 0.05) {
            let max_t = self.max_tilt_for_range(self.range_m);
            self.heading_deg = normalize_deg(self.heading_deg + self.orbit_vel_deg_s.0 * dt);
            self.tilt_deg = (self.tilt_deg + self.orbit_vel_deg_s.1 * dt).clamp(0.0, max_t);
            self.orbit_vel_deg_s.0 *= decay;
            self.orbit_vel_deg_s.1 *= decay;
            active = true;
        } else {
            self.orbit_vel_deg_s = (0.0, 0.0);
        }
        active
    }

    fn step_zoom_easing(
        &mut self,
        dt: f64,
        ground_sampler: &dyn Fn(f64, f64) -> f64,
    ) -> bool {
        let floor_range = self.compute_effective_floor_range_m(ground_sampler);
        let max_range = self.effective_max_range_m();
        self.target_range_m = self.target_range_m.clamp(floor_range, max_range);
        let log_diff = (self.target_range_m.max(1e-3).ln() - self.range_m.max(1e-3).ln()).abs();
        if log_diff > 5e-4 {
            let zoom_alpha = 1.0 - (-13.0 * dt).exp();
            let old_range = self.range_m;
            let new_log = old_range.max(1e-3).ln()
                + (self.target_range_m.max(1e-3).ln() - old_range.max(1e-3).ln()) * zoom_alpha;
            let new_range = new_log.exp().clamp(floor_range, max_range);

            if let Some((cx, cy)) = self.zoom_cursor_px {
                if self.active_action == CameraMouseAction::None && new_range < old_range - 1e-5 {
                    self.apply_cursor_zoom_anchor(cx, cy, old_range, new_range, floor_range);
                }
            }
            self.range_m = new_range;
            true
        } else {
            let changed = (self.range_m - self.target_range_m).abs() > 1e-6;
            if changed {
                self.range_m = self.target_range_m;
            }
            self.zoom_cursor_px = None;
            changed
        }
    }

    fn step_tilt_and_anti_clip(
        &mut self,
        dt: f64,
        motion_active_in: bool,
        ground_sampler: &dyn Fn(f64, f64) -> f64,
    ) -> (bool, bool) {
        let mut changed = false;
        let mut motion_active = false;
        let max_t = self.max_tilt_for_range(self.range_m);
        if self.tilt_deg > max_t {
            let alpha = 1.0 - (-11.0 * dt).exp();
            self.tilt_deg += (max_t - self.tilt_deg) * alpha;
            if (self.tilt_deg - max_t).abs() < 0.05 {
                self.tilt_deg = max_t;
            }
            changed = true;
            motion_active = true;
        }
        let interacting = self.is_dragging() || motion_active_in || motion_active;
        if !self.lock_25d && self.range_m >= FULL_3D_PITCH_CUTOFF_M && !interacting {
            self.idle_in_full_3d_s += dt;
            if self.idle_in_full_3d_s >= FULL_3D_ROLL_SETTLE_DELAY_S {
                let dh = shortest_angle_delta_deg(self.heading_deg, 0.0);
                if dh.abs() > 0.05 {
                    let alpha = 1.0 - (-3.5 * dt).exp();
                    self.heading_deg = normalize_deg(self.heading_deg + dh * alpha);
                    if shortest_angle_delta_deg(self.heading_deg, 0.0).abs() < 0.05 {
                        self.heading_deg = 0.0;
                    }
                    changed = true;
                } else if self.heading_deg.abs() > 1e-9 {
                    self.heading_deg = 0.0;
                    changed = true;
                }
            }
        } else {
            self.idle_in_full_3d_s = 0.0;
        }

        // 8. 6-point Near-Plane Footprint Terrain Anti-Clip Clearance:
        // Lifts BOTH eye and focus smoothly over rising terrain via `anti_clip_lift_m`
        // without ever ratcheting `tilt_deg` or fighting active orbit/pan inputs!
        let required_lift = self.probe_near_plane_anti_clip_lift_m(ground_sampler);
        if required_lift > self.anti_clip_lift_m + 0.05 {
            // Lift immediately on rising terrain to guarantee zero clipping.
            self.anti_clip_lift_m = required_lift;
            changed = true;
        } else if self.anti_clip_lift_m > required_lift + 0.05 {
            // Smoothly relax back down once over lower ground.
            let relax = 1.0 - (-8.0 * dt).exp();
            self.anti_clip_lift_m += (required_lift - self.anti_clip_lift_m) * relax;
            if (self.anti_clip_lift_m - required_lift).abs() < 0.05 {
                self.anti_clip_lift_m = required_lift;
            }
            changed = true;
        }
        (changed, motion_active)
    }

    /// Probes 6 terrain points across the camera's near-plane footprint and eye shoulders,
    /// returning the non-negative vertical lift (metres) required so neither the eye nor the
    /// near clip plane intersects rising terrain.
    fn probe_near_plane_anti_clip_lift_m(&self, ground_sampler: &dyn Fn(f64, f64) -> f64) -> f64 {
        if self.view_mode == EarthViewMode::Mode2D || self.range_m > 120_000.0 {
            return 0.0;
        }
        // Evaluate unlifted camera placement to measure exact clearance deficit.
        let unlifted_cam = self.raw_camera_with_lift(0.0);
        let up_v = Some(self.heading_up_dvec());
        let p = unlifted_cam.placement_with_up(up_v);
        let eye = p.eye;
        let fwd = p.aim.sub(eye).normalize();
        let right = {
            let r = fwd.cross(p.up);
            if r.length() > 1e-6 {
                r.normalize()
            } else {
                LocalFrame::at(self.lat_deg, self.lon_deg).east
            }
        };
        let up = right.cross(fwd).normalize();

        let aspect = (self.viewport_w / self.viewport_h.max(1.0)).clamp(0.5, 4.0);
        let probe_d = (p.near_m * 2.5).clamp(2.5, (self.range_m * 0.20).max(2.5)).min(60.0);
        let hh = (probe_d * (self.fov_y_deg.to_radians() * 0.5).tan()).clamp(1.5, 45.0);
        let hw = (hh * aspect).clamp(1.5, 65.0);
        let shoulder = (probe_d * 0.65).clamp(2.0, 35.0);

        let probes = [
            eye,
            eye.add(fwd.scale(probe_d)),
            eye.add(fwd.scale(probe_d))
                .sub(right.scale(hw))
                .sub(up.scale(hh)),
            eye.add(fwd.scale(probe_d))
                .add(right.scale(hw))
                .sub(up.scale(hh)),
            eye.sub(right.scale(shoulder)),
            eye.add(right.scale(shoulder)),
        ];

        let mut max_deficit = 0.0_f64;
        for pt in probes {
            let geo = ecef_to_geodetic(pt);
            let terr = ground_sampler(geo.lat_deg, geo.lon_deg).max(0.0);
            let deficit = (terr + self.ground_clearance_m) - geo.height_m;
            if deficit > max_deficit {
                max_deficit = deficit;
            }
        }
        max_deficit.max(0.0)
    }

    // -------------------------------------------------------------------------
    // Camera Output
    // -------------------------------------------------------------------------

    #[inline]
    pub(super) fn ground_focus_weight(&self) -> f64 {
        if self.view_mode == EarthViewMode::Mode2D {
            0.0
        } else if self.lock_25d {
            1.0
        } else {
            1.0 - smoothstep01((self.range_m - 120_000.0) / (260_000.0 - 120_000.0))
        }
    }

    #[inline]
    fn heading_up_dvec(&self) -> DVec3 {
        let frame = LocalFrame::at(self.lat_deg, self.lon_deg);
        let h = self.heading_deg.to_radians();
        frame
            .north
            .scale(h.cos())
            .add(frame.east.scale(h.sin()))
            .normalize()
    }

    fn raw_camera_with_lift(&self, lift_m: f64) -> EarthCamera {
        let is_2d = self.view_mode == EarthViewMode::Mode2D;
        let lat = if is_2d {
            self.lat_deg.clamp(-85.05112878, 85.05112878)
        } else {
            self.lat_deg.clamp(-89.95, 89.95)
        };
        let eff_tilt = if is_2d {
            0.0
        } else {
            self.tilt_deg.clamp(0.0, self.max_tilt_for_range(self.range_m))
        };
        let eff_heading = if is_2d { 0.0 } else { normalize_deg(self.heading_deg) };
        let t_rad = eff_tilt.to_radians();
        let h_rad = eff_heading.to_radians();
        let horiz = self.range_m * t_rad.sin();
        let up_offset = self.range_m * t_rad.cos();
        let eye_offset_m = [-horiz * h_rad.sin(), -horiz * h_rad.cos(), up_offset];
        let focus_h = (self.focus_ground_m + lift_m) * self.ground_focus_weight();
        let near_m = if is_2d && self.range_m < 5.0 {
            (self.range_m * 0.01).max(1e-4)
        } else {
            (up_offset.min(self.range_m).max(self.ground_clearance_m) * 0.004).clamp(0.15, 20_000.0)
        };
        EarthCamera {
            focus: Geodetic::new(lat, self.lon_deg, focus_h),
            aim_offset_m: [0.0, 0.0, 0.0],
            eye_offset_m,
            fov_y_deg: self.fov_y_deg,
            near_m,
        }
    }

    pub(super) fn raw_camera_and_up(&self) -> (EarthCamera, Option<[f64; 3]>) {
        let cam = self.raw_camera_with_lift(self.anti_clip_lift_m);
        let up_opt = if self.view_mode == EarthViewMode::Mode2D {
            None
        } else {
            let u = self.heading_up_dvec();
            Some([u.x, u.y, u.z])
        };
        (cam, up_opt)
    }

    /// Produces the resolved [`EarthCamera`] and optional ECEF screen-up hint honoring
    /// near-plane footprint terrain anti-clip clearance without mutating controller angles.
    pub fn to_camera_and_up(&self) -> (EarthCamera, Option<[f64; 3]>) {
        self.raw_camera_and_up()
    }

    /// Produces a terrain-clamped [`EarthCamera`] and ECEF up hint evaluated live against `ground_sampler`.
    pub fn to_camera_and_up_clamped(
        &self,
        ground_sampler: impl Fn(f64, f64) -> f64,
    ) -> (EarthCamera, Option<[f64; 3]>) {
        let needed_lift = self.probe_near_plane_anti_clip_lift_m(&ground_sampler);
        let eff_lift = self.anti_clip_lift_m.max(needed_lift);
        let cam = self.raw_camera_with_lift(eff_lift);
        let up_opt = if self.view_mode == EarthViewMode::Mode2D {
            None
        } else {
            let u = self.heading_up_dvec();
            Some([u.x, u.y, u.z])
        };
        (cam, up_opt)
    }

    /// Returns the continuous 2D Slippy/Web Mercator zoom value (`0.0..=22.0`).
    #[inline]
    pub fn zoom_2d(&self) -> f64 {
        zoom_2d_for_altitude(self.range_m)
    }

    /// Sets camera range from a continuous 2D zoom level (`0.0..=22.0`).
    pub fn set_zoom_2d(&mut self, zoom: f64) {
        let r = altitude_for_zoom_2d(zoom).clamp(self.min_range_m, self.effective_max_range_m());
        self.range_m = r;
        self.target_range_m = r;
        self.mark_dirty();
    }

    /// Computes a world-space ray from `(screen_x, screen_y)` using this controller's current pose.
    pub fn screen_to_ray(&self, screen_x: f64, screen_y: f64) -> (DVec3, DVec3) {
        let (cam, up_opt) = self.to_camera_and_up();
        let is_2d = self.view_mode == EarthViewMode::Mode2D;
        let flat_t = if is_2d {
            1.0
        } else {
            crate::geodesy::compute_seamless_25d_blend(cam.altitude_m()) as f64
        };
        let morph = stabilized_surface_morph(
            cam.focus,
            flat_t,
            if is_2d { 1.0 } else { 0.0 },
            TileProjection::WebMercator,
        );
        screen_to_ray_for_morph(
            screen_x,
            screen_y,
            self.viewport_w,
            self.viewport_h,
            &cam,
            morph,
            up_opt.map(|u| DVec3::new(u[0], u[1], u[2])),
        )
    }

    // -------------------------------------------------------------------------
    // Internal Release Momentum Tracking
    // -------------------------------------------------------------------------

    pub(super) fn record_sample(&mut self, now: Instant, dx: f64, dy: f64) {
        self.drag_samples.push_back(DragSample { t: now, dx, dy });
        while self
            .drag_samples
            .front()
            .is_some_and(|s| now.saturating_duration_since(s.t) > DRAG_VEL_WINDOW)
        {
            self.drag_samples.pop_front();
        }
    }

    pub(super) fn commit_release_momentum(&mut self, action: CameraMouseAction, now: Instant) {
        while self
            .drag_samples
            .front()
            .is_some_and(|s| now.saturating_duration_since(s.t) > DRAG_VEL_WINDOW)
        {
            self.drag_samples.pop_front();
        }
        let Some(oldest) = self.drag_samples.front().copied() else {
            return;
        };
        let span = now.saturating_duration_since(oldest.t).as_secs_f64();
        if self.drag_samples.len() <= 1 && span > 0.06 {
            return;
        }
        let (mut sx, mut sy) = (0.0, 0.0);
        for s in &self.drag_samples {
            sx += s.dx;
            sy += s.dy;
        }
        let dt_win = span.max(0.032);
        let vx = (sx / dt_win) * 0.42;
        let vy = (sy / dt_win) * 0.42;
        match action {
            CameraMouseAction::Pan => {
                let max_v = (self.range_m * 6.0).clamp(10.0, 12_000_000.0);
                let mag = vx.hypot(vy);
                if mag > max_v && mag > 1e-6 {
                    let s = max_v / mag;
                    self.pan_vel_enu_m_s = (vx * s, vy * s);
                } else {
                    self.pan_vel_enu_m_s = (vx, vy);
                }
            }
            CameraMouseAction::Orbit => {
                self.orbit_vel_deg_s = (vx.clamp(-420.0, 420.0), vy.clamp(-180.0, 180.0));
            }
            _ => {}
        }
    }
}
