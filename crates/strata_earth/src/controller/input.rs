use std::time::{Duration, Instant};

use strata_render::camera64::DVec3;

use crate::geodesy::{geodetic_to_ecef, screen_to_ray_with_up, wgs84, Geodetic, LocalFrame};

use super::math::{normalize_deg, DRAG_VELOCITY_WINDOW};
use super::{
    DragAction, DragVelSample, EarthOrbitController, DEFAULT_FOV_Y_DEG, FULL_3D_PITCH_CUTOFF_M,
    LOCAL_TRANSITION_RANGE_M, MAX_RANGE_M, MIN_RANGE_M,
};

impl EarthOrbitController {
    #[inline]
    fn record_drag_sample_at(&mut self, now: Instant, dx: f64, dy: f64) {
        self.drag_samples
            .push_back(DragVelSample { t: now, dx, dy });
        while self
            .drag_samples
            .front()
            .is_some_and(|s| now.saturating_duration_since(s.t) > DRAG_VELOCITY_WINDOW)
        {
            self.drag_samples.pop_front();
        }
    }

    fn commit_release_momentum_at(&mut self, action: DragAction, now: Instant) {
        while self
            .drag_samples
            .front()
            .is_some_and(|s| now.saturating_duration_since(s.t) > DRAG_VELOCITY_WINDOW)
        {
            self.drag_samples.pop_front();
        }
        let Some(oldest) = self.drag_samples.front().copied() else {
            return;
        };

        let mut sum_x = 0.0f64;
        let mut sum_y = 0.0f64;
        for s in &self.drag_samples {
            sum_x += s.dx;
            sum_y += s.dy;
        }

        let raw_span_s = now.saturating_duration_since(oldest.t).as_secs_f64();
        let (dt_window, release_gain) = if self.drag_samples.len() <= 1 && raw_span_s < 0.005 {
            (0.050, 1.0)
        } else {
            (raw_span_s.max(0.028), 0.45)
        };
        let mut vx = (sum_x / dt_window) * release_gain;
        let mut vy = (sum_y / dt_window) * release_gain;

        let stroke_s = self
            .drag_start_instant
            .map(|t0| now.saturating_duration_since(t0).as_secs_f64())
            .unwrap_or(0.0);

        let carry = match action {
            DragAction::PanOrArcball => self.carry_pan_vel,
            DragAction::OrbitTilt => self.carry_orbit_vel,
        };
        if stroke_s < 0.38 {
            let carry_decay = (-1.5 * stroke_s).exp();
            let cx = carry.0 * carry_decay;
            let cy = carry.1 * carry_decay;
            let dot = vx * cx + vy * cy;
            let v_mag_sq = vx * vx + vy * vy;
            if dot > 0.0 && v_mag_sq > 1e-9 {
                let proj_scale = (dot / v_mag_sq).clamp(0.0, 5.0) * 0.90;
                vx += vx * proj_scale;
                vy += vy * proj_scale;
            }
        }

        match action {
            DragAction::PanOrArcball => {
                let max_gc_deg_s =
                    ((self.range_m / wgs84::A).to_degrees() * 11.0).clamp(0.002, 620.0);
                let mag = vx.hypot(vy);
                if mag > max_gc_deg_s && mag > 1e-12 {
                    let s = max_gc_deg_s / mag;
                    vx *= s;
                    vy *= s;
                }
                self.pan_vel_gc_deg_s = (vx, vy);
            }
            DragAction::OrbitTilt => {
                self.orbit_vel_deg_s = (vx.clamp(-620.0, 620.0), vy.clamp(-240.0, 240.0));
            }
        }
    }

    /// Starts a pointer interaction (`0` = Left pan/arcball, `1`/`2` = Middle/Right heading+tilt orbit).
    /// Double middle-clicking (`button == 1`) in 3D mode resets camera pitch (`tilt_deg`) to `0.0`.
    pub fn handle_mouse_down(&mut self, button: u32, x: f64, y: f64) -> bool {
        self.handle_mouse_down_at(button, x, y, Instant::now())
    }

    pub(super) fn handle_mouse_down_at(&mut self, button: u32, x: f64, y: f64, now: Instant) -> bool {
        self.last_pointer = Some((x, y));
        self.active_transit = None;
        self.idle_in_full_3d_s = 0.0;
        self.carry_pan_vel = self.pan_vel_gc_deg_s;
        self.carry_orbit_vel = self.orbit_vel_deg_s;
        self.drag_samples.clear();
        self.drag_start_instant = Some(now);
        self.spin_vel_rad_s = 0.0;
        self.pan_vel_gc_deg_s = (0.0, 0.0);
        self.orbit_vel_deg_s = (0.0, 0.0);
        self.zoom_cursor_px = None;

        let allow_orbit_tilt = !self.is_2d_hint && Self::max_tilt_for_range(self.range_m) > 1e-4;
        if button == 1 && allow_orbit_tilt {
            if let Some((prev_time, px, py)) = self.last_middle_click {
                if now.saturating_duration_since(prev_time) <= Duration::from_millis(450)
                    && (x - px).hypot(y - py) <= 24.0
                {
                    self.last_middle_click = None;
                    self.reset_pitch();
                    return true;
                }
            }
            self.last_middle_click = Some((now, x, y));
            self.middle_press_origin = Some((x, y));
        } else {
            self.last_middle_click = None;
            self.middle_press_origin = None;
        }

        self.drag_action = match button {
            0 => Some(DragAction::PanOrArcball),
            1 | 2 if allow_orbit_tilt => Some(DragAction::OrbitTilt),
            _ => None,
        };
        self.drag_action.is_some()
    }

    /// Releases an active pointer drag interaction, transferring recent flick velocity into smooth momentum.
    pub fn handle_mouse_up(&mut self, button: u32) -> bool {
        self.handle_mouse_up_at(button, Instant::now())
    }

    pub(super) fn handle_mouse_up_at(&mut self, _button: u32, now: Instant) -> bool {
        let prev_action = self.drag_action.take();
        if let Some(action) = prev_action {
            self.commit_release_momentum_at(action, now);
        }
        self.drag_samples.clear();
        self.drag_start_instant = None;
        self.carry_pan_vel = (0.0, 0.0);
        self.carry_orbit_vel = (0.0, 0.0);
        self.last_pointer = None;
        self.middle_press_origin = None;
        self.idle_in_full_3d_s = 0.0;
        prev_action.is_some()
    }

    /// Cancels pointer tracking if the cursor leaves without pointer capture.
    pub fn handle_cursor_left(&mut self) {
        self.drag_action = None;
        self.drag_samples.clear();
        self.drag_start_instant = None;
        self.carry_pan_vel = (0.0, 0.0);
        self.carry_orbit_vel = (0.0, 0.0);
        self.last_pointer = None;
        self.middle_press_origin = None;
    }

    /// Applies pointer drag motion using component-local `(x, y)` coordinates.
    pub fn handle_mouse_move(&mut self, x: f64, y: f64) -> bool {
        self.handle_mouse_move_at(x, y, Instant::now())
    }

    pub(super) fn handle_mouse_move_at(&mut self, x: f64, y: f64, now: Instant) -> bool {
        self.idle_in_full_3d_s = 0.0;
        let Some(action) = self.drag_action else {
            self.last_pointer = Some((x, y));
            return false;
        };
        let Some((px, py)) = self.last_pointer else {
            self.last_pointer = Some((x, y));
            return false;
        };
        if let Some((ox, oy)) = self.middle_press_origin {
            if (x - ox).hypot(y - oy) > 6.0 {
                self.last_middle_click = None;
                self.middle_press_origin = None;
            }
        }
        self.last_pointer = Some((x, y));
        let dx = x - px;
        let dy = y - py;
        if dx.abs() < 1e-6 && dy.abs() < 1e-6 {
            return false;
        }

        match action {
            DragAction::OrbitTilt => {
                self.orbit_25d_around_pivot(dx, dy, now);
            }
            DragAction::PanOrArcball => {
                if self.is_2d_hint {
                    self.pan_2d(dx, dy, now);
                } else if self.range_m > LOCAL_TRANSITION_RANGE_M && self.tilt_deg < 4.0 {
                    self.drag_globe_arcball(px, py, x, y, now);
                } else {
                    self.drag_local_tangent_plane(px, py, x, y, now);
                }
            }
        }
        true
    }

    fn orbit_25d_around_pivot(&mut self, dx: f64, dy: f64, now: Instant) {
        let max_t = if self.is_2d_hint {
            0.0
        } else {
            Self::max_tilt_for_range(self.range_m)
        };
        if max_t <= 1e-4 {
            self.tilt_deg = 0.0;
            self.orbit_vel_deg_s = (0.0, 0.0);
            return;
        }
        let d_tilt = -dy * 0.24;
        let prev_tilt = self.tilt_deg;
        self.tilt_deg = (self.tilt_deg + d_tilt).clamp(0.0, max_t);
        let applied_tilt = self.tilt_deg - prev_tilt;
        let d_heading = dx * 0.28;
        self.heading_deg = normalize_deg(self.heading_deg + d_heading);
        self.record_drag_sample_at(now, d_heading, applied_tilt);
        self.sync_dirs_from_geo();
    }

    fn pan_2d(&mut self, dx: f64, dy: f64, now: Instant) {
        let visible_m = 2.0 * self.range_m * (DEFAULT_FOV_Y_DEG.to_radians() * 0.5).tan();
        let m_per_px = visible_m / self.viewport_h.max(1.0);
        // Flat 2D map uses uniform equirectangular metres (`cos_scale = 1.0` at all latitudes),
        // keeping drag tracking 1:1 with the pointer from Equator to Antarctica.
        let deg_per_px = m_per_px / wgs84::A.to_radians();
        let d_lon = -dx * deg_per_px;
        let d_lat = dy * deg_per_px;
        self.lon_deg = ((self.lon_deg + d_lon) + 180.0).rem_euclid(360.0) - 180.0;
        self.lat_deg = (self.lat_deg + d_lat).clamp(-85.05112878, 85.05112878);
        self.record_drag_sample_at(now, d_lon, d_lat);
        self.sync_dirs_from_geo();
    }

    fn drag_globe_arcball(&mut self, px: f64, py: f64, x: f64, y: f64, now: Instant) {
        let dx = x - px;
        let dy = y - py;
        // Unified roll-free angular rotation calibrated at the sub-camera focus point so
        // dragging inside the sphere, across the horizon limb, and outside the Earth boundary
        // moves smoothly along the exact same screen axes with zero diagonal deflection or roll.
        let fov_rad = DEFAULT_FOV_Y_DEG.to_radians();
        let visible_arc_m = 2.0 * (fov_rad * 0.5).tan() * self.range_m.min(wgs84::A * 2.2);
        let deg_per_px = (visible_arc_m / wgs84::A).to_degrees() / self.viewport_h.max(1.0);
        let h_rad = self.effective_heading_deg(false).to_radians();
        let step_east = -dx * h_rad.cos() + dy * h_rad.sin();
        let step_north = dx * h_rad.sin() + dy * h_rad.cos();
        let d_lat = step_north * deg_per_px;
        let cos_lat = self.lat_deg.to_radians().cos().abs().max(0.25);
        let d_east_gc_deg = step_east * deg_per_px;
        let d_lon = d_east_gc_deg / cos_lat;
        self.lat_deg = (self.lat_deg + d_lat).clamp(-89.95, 89.95);
        self.lon_deg = ((self.lon_deg + d_lon) + 180.0).rem_euclid(360.0) - 180.0;
        self.record_drag_sample_at(now, d_east_gc_deg, d_lat);
        self.spin_vel_rad_s = 0.0;
        self.sync_dirs_from_geo();
    }

    fn drag_local_tangent_plane(&mut self, px: f64, py: f64, x: f64, y: f64, now: Instant) {
        let gw = self.ground_focus_weight(false);
        let plane_h = self.focus_ground_m * gw;
        let (cam, up_opt) = self.raw_camera_and_up(false, self.focus_ground_m);
        let up_v = up_opt.map(|u| DVec3::new(u[0], u[1], u[2]));
        let (o1, d1) = screen_to_ray_with_up(px, py, self.viewport_w, self.viewport_h, &cam, up_v);
        let (o2, d2) = screen_to_ray_with_up(x, y, self.viewport_w, self.viewport_h, &cam, up_v);

        let frame = LocalFrame::at(self.lat_deg, self.lon_deg);
        let origin = geodetic_to_ecef(Geodetic::new(self.lat_deg, self.lon_deg, plane_h));
        let denom1 = d1.dot(frame.up);
        let denom2 = d2.dot(frame.up);

        let (d_east_m, d_north_m) = if denom1 < -0.04 && denom2 < -0.04 {
            let t1 = origin.sub(o1).dot(frame.up) / denom1;
            let t2 = origin.sub(o2).dot(frame.up) / denom2;
            let max_t = self.range_m * 14.0 + 10_000.0;
            if t1 > 0.0 && t2 > 0.0 && t1 < max_t && t2 < max_t {
                let p1 = o1.add(d1.scale(t1));
                let p2 = o2.add(d2.scale(t2));
                let delta = p1.sub(p2);
                (delta.dot(frame.east), delta.dot(frame.north))
            } else {
                self.fallback_tangent_delta_m(x - px, y - py)
            }
        } else {
            self.fallback_tangent_delta_m(x - px, y - py)
        };

        let m_per_deg_lat = wgs84::A.to_radians();
        let cos_lat = self.lat_deg.to_radians().cos().abs().max(0.15);
        let m_per_deg_lon = m_per_deg_lat * cos_lat;
        let max_step_deg = (self.range_m / m_per_deg_lat).max(1e-4) * 3.0;
        let d_lon = (d_east_m / m_per_deg_lon).clamp(-max_step_deg, max_step_deg);
        let d_lat = (d_north_m / m_per_deg_lat).clamp(-max_step_deg, max_step_deg);

        self.lat_deg = (self.lat_deg + d_lat).clamp(-89.95, 89.95);
        self.lon_deg = ((self.lon_deg + d_lon) + 180.0).rem_euclid(360.0) - 180.0;
        self.record_drag_sample_at(now, d_lon * cos_lat, d_lat);
        self.sync_dirs_from_geo();
    }

    fn fallback_tangent_delta_m(&self, dx: f64, dy: f64) -> (f64, f64) {
        let visible_m = 2.0 * self.range_m * (DEFAULT_FOV_Y_DEG.to_radians() * 0.5).tan();
        let m_per_px = visible_m / self.viewport_h.max(1.0);
        let h = self.effective_heading_deg(false).to_radians();
        // Dragging right (dx > 0) shifts camera left along -right; dragging down (dy > 0) shifts forward.
        let right_step = -dx * m_per_px;
        let fwd_step = dy * m_per_px;
        let d_east = right_step * h.cos() + fwd_step * h.sin();
        let d_north = -right_step * h.sin() + fwd_step * h.cos();
        (d_east, d_north)
    }

    /// Processes scroll-wheel zoom (`delta_y < 0` zooms closer, `delta_y > 0` zooms farther)
    /// anchored toward component-local cursor `(x, y)`.
    pub fn handle_scroll(&mut self, delta_y: f64, x: f64, y: f64) {
        if delta_y.abs() < 1e-6 {
            return;
        }
        self.active_transit = None;
        self.stop_momentum();
        self.idle_in_full_3d_s = 0.0;
        if self.range_m >= FULL_3D_PITCH_CUTOFF_M {
            self.tilt_deg = 0.0;
            self.orbit_vel_deg_s.1 = 0.0;
        }
        let steps = (delta_y / 110.0).clamp(-3.5, 3.5);
        let zoom_rate = if self.is_2d_hint { 0.36 } else { 0.18 };
        let factor = (steps * zoom_rate).exp();
        self.target_range_m = (self.target_range_m * factor).clamp(MIN_RANGE_M, MAX_RANGE_M);
        self.zoom_cursor_px = Some((x, y));
    }
}
