use strata_render::camera64::DVec3;

use crate::geodesy::{
    geodetic_to_ecef, raycast_ellipsoid, screen_to_ray_with_up, wgs84, Geodetic, LocalFrame,
};

use super::math::{
    normalize3, normalize_deg, rotate_vec_axis_angle, shortest_angle_delta_deg, smootherstep01,
    unit_dir_to_lat_lon,
};
use super::{
    altitude_for_zoom_2d, DragAction, EarthOrbitController, DEFAULT_FOV_Y_DEG,
    FULL_3D_PITCH_CUTOFF_M, FULL_3D_ROLL_SETTLE_DELAY_S, LOCAL_TRANSITION_RANGE_M, MAX_RANGE_M,
    MIN_RANGE_M,
};

impl EarthOrbitController {
    fn step_orbital_transit(&mut self, dt: f64, is_2d: bool) -> bool {
        let Some(mut tr) = self.active_transit else {
            return false;
        };
        tr.elapsed_s = (tr.elapsed_s + dt).min(tr.total_s);
        let t = tr.elapsed_s;

        let end_range_m = if is_2d {
            altitude_for_zoom_2d(tr.end_zoom_2d)
        } else {
            tr.end_range_3d_m
        };
        let apex_range_m = if is_2d {
            MAX_RANGE_M
        } else {
            tr.apex_range_m.max(end_range_m)
        };

        // Stage 1 (pull back to whole-world view) & Stage 3 (zoom in to destination altitude)
        if t <= tr.ascent_s {
            let u1 = smootherstep01(t / tr.ascent_s.max(1e-6));
            let ln_r = tr.start_range_m.ln() + (apex_range_m.ln() - tr.start_range_m.ln()) * u1;
            self.range_m = ln_r.exp().clamp(MIN_RANGE_M, MAX_RANGE_M);
            self.tilt_deg = if is_2d {
                0.0
            } else {
                tr.start_tilt_deg * (1.0 - u1)
            };
            let dh = shortest_angle_delta_deg(tr.start_heading_deg, 0.0);
            self.heading_deg = if is_2d {
                0.0
            } else {
                normalize_deg(tr.start_heading_deg + dh * u1)
            };
        } else if t < tr.descent_start_s {
            self.range_m = apex_range_m;
            self.tilt_deg = 0.0;
            self.heading_deg = 0.0;
        } else {
            let u3 = smootherstep01((t - tr.descent_start_s) / tr.descent_s.max(1e-6));
            let ln_r = apex_range_m.ln() + (end_range_m.ln() - apex_range_m.ln()) * u3;
            self.range_m = ln_r.exp().clamp(MIN_RANGE_M, MAX_RANGE_M);
            self.tilt_deg = 0.0;
            self.heading_deg = 0.0;
        }
        self.target_range_m = self.range_m;

        // Stage 2 (global orbit / pan from origin to destination)
        let w = smootherstep01((t - tr.slew_start_s) / tr.slew_s.max(1e-6));
        if is_2d {
            let s_lat = tr.start_lat_deg.clamp(-85.05112878, 85.05112878);
            let e_lat = tr.target_lat_deg.clamp(-85.05112878, 85.05112878);
            let d_lon = shortest_angle_delta_deg(tr.start_lon_deg, tr.target_lon_deg);
            self.lat_deg = (s_lat + (e_lat - s_lat) * w).clamp(-85.05112878, 85.05112878);
            self.lon_deg = ((tr.start_lon_deg + d_lon * w) + 180.0).rem_euclid(360.0) - 180.0;
        } else {
            let theta = tr.central_angle_rad;
            let dir = if theta < 1e-6 {
                tr.target_dir
            } else if theta > std::f64::consts::PI - 1e-4 {
                let u0 = DVec3::new(tr.start_dir[0], tr.start_dir[1], tr.start_dir[2]);
                let axis = DVec3::new(
                    tr.antipodal_axis[0],
                    tr.antipodal_axis[1],
                    tr.antipodal_axis[2],
                );
                let v = rotate_vec_axis_angle(u0, axis, w * theta).normalize();
                [v.x, v.y, v.z]
            } else {
                let sin_theta = theta.sin();
                let a = ((1.0 - w) * theta).sin() / sin_theta;
                let b = (w * theta).sin() / sin_theta;
                normalize3([
                    a * tr.start_dir[0] + b * tr.target_dir[0],
                    a * tr.start_dir[1] + b * tr.target_dir[1],
                    a * tr.start_dir[2] + b * tr.target_dir[2],
                ])
            };
            let (lat, lon) = unit_dir_to_lat_lon(dir);
            self.lat_deg = lat;
            self.lon_deg = lon;
        }

        if tr.elapsed_s >= tr.total_s - 1e-9 {
            let lat_lim = if is_2d { 85.05112878 } else { 89.95 };
            self.lat_deg = tr.target_lat_deg.clamp(-lat_lim, lat_lim);
            self.lon_deg = tr.target_lon_deg;
            self.range_m = end_range_m;
            self.target_range_m = end_range_m;
            self.tilt_deg = 0.0;
            self.heading_deg = 0.0;
            self.active_transit = None;
        } else {
            self.active_transit = Some(tr);
        }
        self.sync_dirs_from_geo();
        true
    }

    /// Advances smooth zoom easing, global [`Self::fly_to`] transits, inertia momentum,
    /// and ground-elevation collision clamping.
    ///
    /// Returns `true` if any camera state changed during this step.
    pub fn step_damping(
        &mut self,
        dt_s: f64,
        is_2d: bool,
        ground_sampler: impl Fn(f64, f64) -> f64,
    ) -> bool {
        self.step_damping_detailed(dt_s, is_2d, ground_sampler).0
    }

    /// Advances smooth damping and passive ground-height easing, returning
    /// `(camera_dirty, motion_active)`.
    ///
    /// `motion_active` is `true` only when real camera motion (orbital transit, inertia, zoom
    /// easing, pitch/heading transition, or terrain collision clamp) occurred — passive
    /// `focus_ground_m` settling when finer DEM tiles stream in while stationary sets
    /// `camera_dirty = true` without falsely flagging active user motion.
    pub(crate) fn step_damping_detailed(
        &mut self,
        dt_s: f64,
        is_2d: bool,
        ground_sampler: impl Fn(f64, f64) -> f64,
    ) -> (bool, bool) {
        let dt = dt_s.clamp(0.0, 0.1);
        if dt <= 0.0 {
            return (false, false);
        }
        self.is_2d_hint = is_2d;
        let mut changed = false;
        let mut motion_active = false;

        if self.step_orbital_transit(dt, is_2d) {
            changed = true;
            motion_active = true;
        }

        // 1. Update smoothed terrain height under focus point (passive ground settling).
        if self.step_focus_ground_height(dt, is_2d, &ground_sampler) {
            changed = true;
        }

        // 2. Momentum damping when pointer is released
        let (mom_changed, mom_active) = self.step_release_momentum(dt, is_2d);
        changed |= mom_changed;
        motion_active |= mom_active;

        // 3. Smooth log-range zoom easing + cursor anchor shift when zooming inward
        let (zoom_changed, zoom_active) = self.step_zoom_easing(dt, is_2d);
        changed |= zoom_changed;
        motion_active |= zoom_active;

        // 4. Smoothly transition pitch (and heading in full 3D >= 250 km) back to initial
        // full-3D north-up nadir orientation when ascending out of 2.5D, and enforce strict
        // ground collision safety.
        if !is_2d {
            let (tilt_changed, tilt_active) =
                self.step_3d_tilt_and_collision(dt, motion_active, &ground_sampler);
            changed |= tilt_changed;
            motion_active |= tilt_active;
        }

        (changed, motion_active)
    }

    fn step_focus_ground_height(
        &mut self,
        dt: f64,
        is_2d: bool,
        ground_sampler: &dyn Fn(f64, f64) -> f64,
    ) -> bool {
        let mut changed = false;
        let sampled_focus_ground = if is_2d {
            0.0
        } else {
            ground_sampler(self.lat_deg, self.lon_deg).max(0.0)
        };
        if self.ground_needs_snap {
            if is_2d || sampled_focus_ground > 0.0 || self.focus_ground_m == 0.0 {
                if (sampled_focus_ground - self.focus_ground_m).abs() > 0.05 {
                    changed = true;
                }
                self.focus_ground_m = sampled_focus_ground;
                if sampled_focus_ground > 0.0 || is_2d {
                    self.ground_needs_snap = false;
                }
            }
        } else {
            let ground_alpha = 1.0 - (-12.0 * dt).exp();
            if (sampled_focus_ground - self.focus_ground_m).abs() > 0.05 {
                self.focus_ground_m += (sampled_focus_ground - self.focus_ground_m) * ground_alpha;
                changed = true;
            } else {
                self.focus_ground_m = sampled_focus_ground;
            }
        }
        changed
    }

    fn step_release_momentum(&mut self, dt: f64, is_2d: bool) -> (bool, bool) {
        if self.drag_action.is_some() {
            return (false, false);
        }
        let mut changed = false;
        let mut motion_active = false;
        let decay = (-2.6 * dt).exp();

        if self.spin_vel_rad_s.abs() > 2.5e-4 {
            let d_angle = self.spin_vel_rad_s * dt;
            let axis = DVec3::new(self.spin_axis[0], self.spin_axis[1], self.spin_axis[2]);
            let cur_eye = DVec3::new(self.eye_dir[0], self.eye_dir[1], self.eye_dir[2]);
            let next_eye = rotate_vec_axis_angle(cur_eye, axis, d_angle).normalize();
            self.eye_dir = [next_eye.x, next_eye.y, next_eye.z];
            self.sync_geo_from_dirs();
            self.spin_vel_rad_s *= decay;
            if self.spin_vel_rad_s.abs() <= 2.5e-4 {
                self.spin_vel_rad_s = 0.0;
            }
            changed = true;
            motion_active = true;
        } else {
            self.spin_vel_rad_s = 0.0;
        }

        let pan_stop = ((self.range_m / wgs84::A).to_degrees() * 0.002).max(1e-5);
        if self.pan_vel_gc_deg_s.0.abs() > pan_stop || self.pan_vel_gc_deg_s.1.abs() > pan_stop {
            let lat_lim = if is_2d { 85.05112878 } else { 89.95 };
            let d_lon = if is_2d {
                self.pan_vel_gc_deg_s.0 * dt
            } else {
                let min_cos = if self.range_m <= LOCAL_TRANSITION_RANGE_M || self.tilt_deg >= 4.0 {
                    0.15
                } else {
                    0.25
                };
                let cos_lat = self.lat_deg.to_radians().cos().abs().max(min_cos);
                (self.pan_vel_gc_deg_s.0 / cos_lat) * dt
            };
            let d_lat = self.pan_vel_gc_deg_s.1 * dt;
            self.lon_deg = ((self.lon_deg + d_lon) + 180.0).rem_euclid(360.0) - 180.0;
            let unclamped_lat = self.lat_deg + d_lat;
            self.lat_deg = unclamped_lat.clamp(-lat_lim, lat_lim);
            if (unclamped_lat - self.lat_deg).abs() > 1e-9 {
                self.pan_vel_gc_deg_s.1 = 0.0;
            }
            self.pan_vel_gc_deg_s.0 *= decay;
            self.pan_vel_gc_deg_s.1 *= decay;
            if self.pan_vel_gc_deg_s.0.abs() <= pan_stop {
                self.pan_vel_gc_deg_s.0 = 0.0;
            }
            if self.pan_vel_gc_deg_s.1.abs() <= pan_stop {
                self.pan_vel_gc_deg_s.1 = 0.0;
            }
            self.sync_dirs_from_geo();
            changed = true;
            motion_active = true;
        } else {
            self.pan_vel_gc_deg_s = (0.0, 0.0);
        }

        if !is_2d && (self.orbit_vel_deg_s.0.abs() > 1e-2 || self.orbit_vel_deg_s.1.abs() > 1e-2) {
            let max_t = Self::max_tilt_for_range(self.range_m);
            self.heading_deg = normalize_deg(self.heading_deg + self.orbit_vel_deg_s.0 * dt);
            let unclamped_t = self.tilt_deg + self.orbit_vel_deg_s.1 * dt;
            self.tilt_deg = unclamped_t.clamp(0.0, max_t);
            if (unclamped_t - self.tilt_deg).abs() > 1e-9 {
                self.orbit_vel_deg_s.1 = 0.0;
            }
            self.orbit_vel_deg_s.0 *= decay;
            self.orbit_vel_deg_s.1 *= decay;
            if self.orbit_vel_deg_s.0.abs() <= 1e-2 {
                self.orbit_vel_deg_s.0 = 0.0;
            }
            if self.orbit_vel_deg_s.1.abs() <= 1e-2 {
                self.orbit_vel_deg_s.1 = 0.0;
            }
            self.sync_dirs_from_geo();
            changed = true;
            motion_active = true;
        } else if !is_2d {
            self.orbit_vel_deg_s = (0.0, 0.0);
        }

        (changed, motion_active)
    }

    fn step_zoom_easing(&mut self, dt: f64, is_2d: bool) -> (bool, bool) {
        let mut changed = false;
        let mut motion_active = false;
        let log_diff = (self.target_range_m.ln() - self.range_m.ln()).abs();
        if log_diff > 5e-4 {
            let zoom_alpha = 1.0 - (-12.5 * dt).exp();
            let old_range = self.range_m;
            let new_log = old_range.ln() + (self.target_range_m.ln() - old_range.ln()) * zoom_alpha;
            let new_range = new_log.exp().clamp(MIN_RANGE_M, MAX_RANGE_M);

            if let Some((cx, cy)) = self.zoom_cursor_px {
                if self.drag_action.is_none() && new_range < old_range {
                    self.apply_cursor_zoom_anchor(cx, cy, old_range, new_range, is_2d);
                }
            }
            self.range_m = new_range;
            changed = true;
            motion_active = true;
        } else {
            if (self.range_m - self.target_range_m).abs() > 1e-6 {
                self.range_m = self.target_range_m.clamp(MIN_RANGE_M, MAX_RANGE_M);
                changed = true;
                motion_active = true;
            }
            self.zoom_cursor_px = None;
        }
        (changed, motion_active)
    }

    fn step_3d_tilt_and_collision(
        &mut self,
        dt: f64,
        motion_active_in: bool,
        ground_sampler: &dyn Fn(f64, f64) -> f64,
    ) -> (bool, bool) {
        let mut changed = false;
        let mut motion_active = false;
        let max_t = Self::max_tilt_for_range(self.range_m);
        if self.tilt_deg > max_t {
            if self.orbit_vel_deg_s.1 > 0.0 {
                self.orbit_vel_deg_s.1 = 0.0;
            }
            let excess = self.tilt_deg - max_t;
            if excess > 0.25 {
                let pitch_alpha = 1.0 - (-11.0 * dt).exp();
                self.tilt_deg += (max_t - self.tilt_deg) * pitch_alpha;
                if (self.tilt_deg - max_t).abs() < 0.05 {
                    self.tilt_deg = max_t;
                }
            } else {
                self.tilt_deg = max_t;
            }
            self.sync_dirs_from_geo();
            changed = true;
            motion_active = true;
        }
        let interacting = self.drag_action.is_some() || motion_active_in || motion_active;
        if self.range_m >= FULL_3D_PITCH_CUTOFF_M && !interacting {
            self.idle_in_full_3d_s += dt;
            if self.idle_in_full_3d_s >= FULL_3D_ROLL_SETTLE_DELAY_S {
                let dh = shortest_angle_delta_deg(self.heading_deg, 0.0);
                if dh.abs() > 0.05 {
                    self.orbit_vel_deg_s.0 = 0.0;
                    let heading_alpha = 1.0 - (-3.5 * dt).exp();
                    self.heading_deg = normalize_deg(self.heading_deg + dh * heading_alpha);
                    if shortest_angle_delta_deg(self.heading_deg, 0.0).abs() < 0.05 {
                        self.heading_deg = 0.0;
                    }
                    self.sync_dirs_from_geo();
                    changed = true;
                    motion_active = true;
                } else if self.heading_deg.abs() > 1e-9 {
                    self.heading_deg = 0.0;
                    self.orbit_vel_deg_s.0 = 0.0;
                    self.sync_dirs_from_geo();
                    changed = true;
                    motion_active = true;
                }
            }
        } else {
            self.idle_in_full_3d_s = 0.0;
        }
        if !matches!(self.drag_action, Some(DragAction::OrbitTilt)) {
            let (mut cam, up_opt) = self.raw_camera_and_up(false, self.focus_ground_m);
            let up_vec = up_opt.map(|u| DVec3::new(u[0], u[1], u[2]));
            if Self::clamp_camera_with_sampler(&mut cam, up_vec, ground_sampler) {
                let dist = cam.eye_distance_m().max(MIN_RANGE_M);
                let cos_t = (cam.eye_offset_m[2] / dist).clamp(-1.0, 1.0);
                let safe_tilt = cos_t.acos().to_degrees().clamp(0.0, max_t);
                if safe_tilt < self.tilt_deg - 1e-3 {
                    self.tilt_deg = safe_tilt;
                    self.orbit_vel_deg_s.1 = 0.0;
                    self.sync_dirs_from_geo();
                    changed = true;
                    motion_active = true;
                }
            }
        }
        (changed, motion_active)
    }

    fn apply_cursor_zoom_anchor(
        &mut self,
        cx: f64,
        cy: f64,
        old_range: f64,
        new_range: f64,
        is_2d: bool,
    ) {
        if old_range <= MIN_RANGE_M + 1e-3 || new_range >= old_range {
            return;
        }
        if is_2d {
            let ratio = new_range / old_range.max(1e-3);
            let dx = cx - self.viewport_w * 0.5;
            let dy = self.viewport_h * 0.5 - cy;
            let visible_m = 2.0 * old_range * (DEFAULT_FOV_Y_DEG.to_radians() * 0.5).tan();
            let m_per_px = visible_m / self.viewport_h.max(1.0);
            let shift_scale = (1.0 - ratio).clamp(0.0, 0.85);
            let deg_per_px = m_per_px / wgs84::A.to_radians();
            let d_lon = dx * deg_per_px * shift_scale;
            let d_lat = dy * deg_per_px * shift_scale;
            self.lon_deg = ((self.lon_deg + d_lon) + 180.0).rem_euclid(360.0) - 180.0;
            self.lat_deg = (self.lat_deg + d_lat).clamp(-85.05112878, 85.05112878);
            self.sync_dirs_from_geo();
            return;
        }

        // Below LOCAL_TRANSITION_RANGE_M (for all tilts, including 0° nadir), anchor against
        // the live local terrain tangent plane rather than sea-level WGS84 ellipsoid rays so
        // zooming with heightmap enabled never causes multi-km jumps.
        if old_range < LOCAL_TRANSITION_RANGE_M {
            let gw = self.ground_focus_weight(false);
            let plane_h = self.focus_ground_m * gw;
            let frame = LocalFrame::at(self.lat_deg, self.lon_deg);
            let origin = geodetic_to_ecef(Geodetic::new(self.lat_deg, self.lon_deg, plane_h));

            let (cam_b, up_b) = self.raw_camera_and_up(false, self.focus_ground_m);
            let (o1, d1) = screen_to_ray_with_up(
                cx,
                cy,
                self.viewport_w,
                self.viewport_h,
                &cam_b,
                up_b.map(|u| DVec3::new(u[0], u[1], u[2])),
            );
            self.range_m = new_range;
            let (cam_a, up_a) = self.raw_camera_and_up(false, self.focus_ground_m);
            let (o2, d2) = screen_to_ray_with_up(
                cx,
                cy,
                self.viewport_w,
                self.viewport_h,
                &cam_a,
                up_a.map(|u| DVec3::new(u[0], u[1], u[2])),
            );
            self.range_m = old_range;

            let denom1 = d1.dot(frame.up);
            let denom2 = d2.dot(frame.up);
            if denom1 < -0.08 && denom2 < -0.08 {
                let t1 = origin.sub(o1).dot(frame.up) / denom1;
                let t2 = origin.sub(o2).dot(frame.up) / denom2;
                let max_t = old_range * 5.0 + 2_000.0;
                if t1 > 0.0 && t2 > 0.0 && t1 < max_t && t2 < max_t {
                    let p1 = o1.add(d1.scale(t1));
                    let p2 = o2.add(d2.scale(t2));
                    let delta = p1.sub(p2);
                    let max_shift_m = (old_range - new_range).abs() * 1.25;
                    let d_east = delta.dot(frame.east).clamp(-max_shift_m, max_shift_m);
                    let d_north = delta.dot(frame.north).clamp(-max_shift_m, max_shift_m);
                    let m_per_deg_lat = wgs84::A.to_radians();
                    let cos_lat = self.lat_deg.to_radians().cos().abs().max(0.15);
                    self.lat_deg = (self.lat_deg + d_north / m_per_deg_lat).clamp(-89.95, 89.95);
                    self.lon_deg = ((self.lon_deg + d_east / (m_per_deg_lat * cos_lat)) + 180.0)
                        .rem_euclid(360.0)
                        - 180.0;
                    self.sync_dirs_from_geo();
                }
            }
            return;
        }

        let (cam_before, up_opt) = self.raw_camera_and_up(false, self.focus_ground_m);
        let up_v = up_opt.map(|u| DVec3::new(u[0], u[1], u[2]));
        let (o_before, d_before) =
            screen_to_ray_with_up(cx, cy, self.viewport_w, self.viewport_h, &cam_before, up_v);
        let Some(hit_before) = raycast_ellipsoid(o_before, d_before) else {
            return;
        };
        let max_hit_dist = old_range * 4.0 + wgs84::A * 1.25;
        if hit_before.dot(o_before) <= 0.0 || hit_before.sub(o_before).length() >= max_hit_dist {
            return;
        }

        self.range_m = new_range;
        let (cam_after, up_after_opt) = self.raw_camera_and_up(false, self.focus_ground_m);
        let up_after_v = up_after_opt.map(|u| DVec3::new(u[0], u[1], u[2]));
        let (o_after, d_after) = screen_to_ray_with_up(
            cx,
            cy,
            self.viewport_w,
            self.viewport_h,
            &cam_after,
            up_after_v,
        );
        let Some(hit_after) = raycast_ellipsoid(o_after, d_after) else {
            self.range_m = old_range;
            return;
        };
        if hit_after.dot(o_after) <= 0.0 || hit_after.sub(o_after).length() >= max_hit_dist {
            self.range_m = old_range;
            return;
        }

        let n_before = hit_before.normalize();
        let n_after = hit_after.normalize();
        let cross = n_after.cross(n_before);
        let sin_a = cross.length();
        let cos_a = n_after.dot(n_before).clamp(-1.0, 1.0);
        let max_angle = (((old_range - new_range).abs() * 1.5) / wgs84::A).clamp(1e-7, 0.25);
        let angle = sin_a.atan2(cos_a).clamp(-max_angle, max_angle);
        if sin_a > 1e-8 && angle.abs() > 1e-7 {
            let axis = cross.scale(1.0 / sin_a);
            let cur_eye = DVec3::new(self.eye_dir[0], self.eye_dir[1], self.eye_dir[2]);
            let next_eye = rotate_vec_axis_angle(cur_eye, axis, angle).normalize();
            self.eye_dir = [next_eye.x, next_eye.y, next_eye.z];
            self.sync_geo_from_dirs();
        }
        self.range_m = old_range;
    }
}
