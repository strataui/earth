use std::time::{Duration, Instant};

use strata_render::camera64::DVec3;

use crate::controller::{FULL_3D_PITCH_CUTOFF_M, LOCAL_TRANSITION_RANGE_M};
use crate::geodesy::{
    geodetic_delta_enu_m, geodetic_to_ecef, offset_geodetic_enu_m, raycast_ellipsoid,
    screen_to_ray_with_up, wgs84, wrap_longitude, Geodetic, LocalFrame,
};
use crate::scene::EarthViewMode;

use super::math::{
    lat_lon_to_unit, normalize_deg, rotate_axis_angle, smoothstep01, unit_to_lat_lon,
};
use super::{
    CameraKey, CameraModifiers, CameraMouseAction, CameraMouseButton, EarthCameraController,
    OrbitCenter, PivotOrbitAnchor,
};

impl EarthCameraController {
    pub(super) fn note_2d_movement(&mut self) {
        if self.view_mode == EarthViewMode::Mode2D {
            self.moved_in_2d = true;
            self.orbit_center = None;
            if let Some(ref mut snap) = self.saved_3d_snapshot {
                snap.orbit_center = None;
            }
        }
    }

    // -------------------------------------------------------------------------
    // Pointer, Wheel & Keyboard Input Handlers
    // -------------------------------------------------------------------------

    /// Handles pointer button press with an optional surface pivot hit (e.g. from terrain raycast
    /// at `(x, y)`). Returns `true` if a camera gesture started.
    pub fn handle_pointer_down(
        &mut self,
        button: CameraMouseButton,
        x: f64,
        y: f64,
        modifiers: CameraModifiers,
        clicked_surface_pivot: Option<Geodetic>,
    ) -> bool {
        self.handle_pointer_down_at(button, x, y, modifiers, clicked_surface_pivot, Instant::now())
    }

    pub(crate) fn handle_pointer_down_at(
        &mut self,
        button: CameraMouseButton,
        x: f64,
        y: f64,
        modifiers: CameraModifiers,
        clicked_surface_pivot: Option<Geodetic>,
        now: Instant,
    ) -> bool {
        self.last_pointer = Some((x, y));
        self.active_flight = None;
        self.stop_momentum();
        self.zoom_cursor_px = None;
        self.idle_in_full_3d_s = 0.0;
        self.pivot_anchor = None;

        let action = self.bindings.resolve_mouse_action(button, modifiers);
        let is_2d = self.view_mode == EarthViewMode::Mode2D;
        let allow_orbit = !is_2d && self.max_tilt_for_range(self.range_m) > 1e-4;

        // Double middle-click resets pitch in 2.5D
        if button == CameraMouseButton::Middle && allow_orbit {
            if let Some((prev_t, px, py)) = self.last_middle_click {
                if now.saturating_duration_since(prev_t) <= Duration::from_millis(450)
                    && (x - px).hypot(y - py) <= 24.0
                {
                    self.last_middle_click = None;
                    self.middle_press_origin = None;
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

        match action {
            CameraMouseAction::Orbit if allow_orbit => {
                self.active_action = CameraMouseAction::Orbit;
                self.pivot_anchor = Some(self.capture_pivot_orbit_anchor(clicked_surface_pivot));
                true
            }
            CameraMouseAction::Pan => {
                self.active_action = CameraMouseAction::Pan;
                true
            }
            CameraMouseAction::ZoomDrag if self.bindings.zoom_enabled => {
                self.active_action = CameraMouseAction::ZoomDrag;
                true
            }
            _ => {
                self.active_action = CameraMouseAction::None;
                false
            }
        }
    }

    fn capture_pivot_orbit_anchor(&self, clicked_surface_pivot: Option<Geodetic>) -> PivotOrbitAnchor {
        let focus_geo = Geodetic::new(
            self.lat_deg,
            self.lon_deg,
            self.focus_ground_m + self.anti_clip_lift_m,
        );
        // Active locked orbit center always takes precedence over clicked surface pivots.
        if let Some(OrbitCenter::Static(geo)) = self.orbit_center {
            return self.build_centered_pivot_anchor(geo);
        }
        if matches!(self.orbit_center, Some(OrbitCenter::Entity(_))) {
            return self.build_centered_pivot_anchor(focus_geo);
        }

        // Validate clicked surface pivot to prevent horizon-ray snapping:
        // must be within 5x current range horizontally and reasonable vertical delta.
        let valid_pivot = clicked_surface_pivot.and_then(|p| {
            if !p.lat_deg.is_finite() || !p.lon_deg.is_finite() || !p.height_m.is_finite() {
                return None;
            }
            let d_enu = geodetic_delta_enu_m(focus_geo, p);
            let horiz_d = d_enu[0].hypot(d_enu[1]);
            let max_pivot_offset = (self.range_m * 5.0).clamp(150.0, 250_000.0);
            if horiz_d > max_pivot_offset || d_enu[2].abs() > max_pivot_offset * 0.5 {
                return None;
            }
            Some(p)
        });

        let Some(pivot_geo) = valid_pivot else {
            return self.build_centered_pivot_anchor(focus_geo);
        };

        // Express initial eye position in `pivot_geo`'s local ENU frame.
        let (cam, up_opt) = self.raw_camera_and_up();
        let placement = cam.placement_with_up(up_opt.map(|u| DVec3::new(u[0], u[1], u[2])));
        let pivot_ecef = geodetic_to_ecef(pivot_geo);
        let pivot_frame = LocalFrame::at(pivot_geo.lat_deg, pivot_geo.lon_deg);
        let rel = placement.eye.sub(pivot_ecef);
        let eye_rel = [
            rel.dot(pivot_frame.east),
            rel.dot(pivot_frame.north),
            rel.dot(pivot_frame.up),
        ];
        if eye_rel[2] <= 1.0 {
            return self.build_centered_pivot_anchor(focus_geo);
        }
        PivotOrbitAnchor {
            pivot_geo,
            eye_rel_enu_0: eye_rel,
            start_heading_deg: self.heading_deg,
            start_tilt_deg: self.tilt_deg,
            accum_dh_deg: 0.0,
            accum_dt_deg: 0.0,
            centered: false,
        }
    }

    fn build_centered_pivot_anchor(&self, pivot_geo: Geodetic) -> PivotOrbitAnchor {
        let h_rad = self.heading_deg.to_radians();
        let t_rad = self.tilt_deg.to_radians();
        let horiz = self.range_m * t_rad.sin();
        let up = self.range_m * t_rad.cos();
        PivotOrbitAnchor {
            pivot_geo,
            eye_rel_enu_0: [-horiz * h_rad.sin(), -horiz * h_rad.cos(), up],
            start_heading_deg: self.heading_deg,
            start_tilt_deg: self.tilt_deg,
            accum_dh_deg: 0.0,
            accum_dt_deg: 0.0,
            centered: true,
        }
    }

    /// Processes pointer drag motion with **zero damping lag** during active drag.
    pub fn handle_pointer_move(&mut self, x: f64, y: f64) -> bool {
        self.handle_pointer_move_at(x, y, Instant::now())
    }

    pub(crate) fn handle_pointer_move_at(&mut self, x: f64, y: f64, now: Instant) -> bool {
        self.idle_in_full_3d_s = 0.0;
        if self.active_action == CameraMouseAction::None {
            self.last_pointer = Some((x, y));
            return false;
        }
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

        match self.active_action {
            CameraMouseAction::None => return false,
            CameraMouseAction::Orbit => {
                self.apply_polar_pivot_orbit(dx, dy, now);
            }
            CameraMouseAction::Pan => {
                if self.view_mode == EarthViewMode::Mode2D {
                    self.note_2d_movement();
                    self.apply_2d_pan(dx, dy, now);
                } else {
                    if self.unlock_orbit_center_on_pan {
                        self.orbit_center = None;
                    }
                    if !self.lock_25d
                        && self.range_m > LOCAL_TRANSITION_RANGE_M
                        && self.tilt_deg < 4.0
                    {
                        self.apply_globe_pan(dx, dy, now);
                    } else {
                        self.apply_tangent_plane_pan(px, py, x, y, now);
                    }
                }
            }
            CameraMouseAction::ZoomDrag => {
                let sign = if self.bindings.invert_zoom { -1.0 } else { 1.0 };
                let d_ln = (dy / self.viewport_h.max(1.0)) * 3.0 * sign;
                self.apply_zoom_delta_direct(d_ln);
            }
        }
        self.mark_dirty();
        true
    }

    /// Completes an active pointer drag gesture.
    pub fn handle_pointer_up(&mut self, _button: CameraMouseButton) -> bool {
        self.handle_pointer_up_at(Instant::now())
    }

    pub(crate) fn handle_pointer_up_at(&mut self, now: Instant) -> bool {
        let prev = self.active_action;
        self.active_action = CameraMouseAction::None;
        self.pivot_anchor = None;
        self.last_pointer = None;
        self.middle_press_origin = None;
        if prev != CameraMouseAction::None && self.bindings.enable_momentum {
            self.commit_release_momentum(prev, now);
        }
        self.drag_samples.clear();
        self.idle_in_full_3d_s = 0.0;
        prev != CameraMouseAction::None
    }

    pub fn handle_cursor_left(&mut self) {
        self.active_action = CameraMouseAction::None;
        self.pivot_anchor = None;
        self.last_pointer = None;
        self.middle_press_origin = None;
        self.drag_samples.clear();
    }

    /// Handles mouse-wheel zoom anchored toward cursor `(x, y)` with strict ground-floor clamp
    /// (zero horizontal forward drift when already at the floor).
    pub fn handle_wheel(
        &mut self,
        delta_y: f64,
        x: f64,
        y: f64,
        ground_sampler: impl Fn(f64, f64) -> f64,
    ) -> bool {
        if !self.bindings.zoom_enabled || !delta_y.is_finite() || delta_y.abs() < 1e-6 {
            return false;
        }
        let is_2d = self.view_mode == EarthViewMode::Mode2D;
        if is_2d {
            self.note_2d_movement();
        }
        self.active_flight = None;
        self.stop_momentum();
        self.idle_in_full_3d_s = 0.0;

        let signed_dy = if self.bindings.invert_zoom {
            -delta_y
        } else {
            delta_y
        };
        let steps = (signed_dy / 110.0).clamp(-3.5, 3.5);
        let sens = if is_2d {
            self.bindings.zoom_sensitivity_2d
        } else {
            self.bindings.zoom_sensitivity_3d
        };
        let factor = (steps * sens).exp();
        let floor_range = self.compute_effective_floor_range_m(&ground_sampler);
        let max_range = self.effective_max_range_m();

        // If zooming IN while already resting on the ground floor, clamp strictly and do NOT
        // arm cursor anchoring so there is ZERO horizontal drift!
        if factor < 1.0 && self.range_m <= floor_range + 1e-3 {
            self.range_m = floor_range;
            self.target_range_m = floor_range;
            self.zoom_cursor_px = None;
            return false;
        }

        if !is_2d && !self.lock_25d && self.range_m >= FULL_3D_PITCH_CUTOFF_M {
            self.tilt_deg = 0.0;
        }

        let next_target = (self.target_range_m * factor).clamp(floor_range, max_range);
        if (next_target - self.target_range_m).abs() < 1e-6 && (next_target - self.range_m).abs() < 1e-6 {
            self.zoom_cursor_px = None;
            return false;
        }
        self.target_range_m = next_target;
        self.zoom_cursor_px = if factor < 1.0 { Some((x, y)) } else { None };
        self.mark_dirty();
        true
    }

    pub fn handle_key_down(&mut self, key: CameraKey) -> bool {
        if !self.bindings.keyboard_enabled {
            return false;
        }
        if key == self.bindings.reset_pitch_key {
            return self.reset_pitch();
        }
        if key == CameraKey::Digit2 {
            self.set_view_mode(EarthViewMode::Mode2D);
            return true;
        }
        if key == CameraKey::Digit3 {
            self.set_view_mode(EarthViewMode::Mode3D);
            return true;
        }
        self.held_keys.insert(key);
        true
    }

    pub fn handle_key_up(&mut self, key: CameraKey) -> bool {
        self.held_keys.remove(&key)
    }

    pub fn reset_pitch(&mut self) -> bool {
        let changed = self.tilt_deg.abs() > 1e-6 || self.active_flight.is_some();
        self.tilt_deg = 0.0;
        self.orbit_vel_deg_s.1 = 0.0;
        self.active_flight = None;
        if changed {
            self.mark_dirty();
        }
        changed
    }

    // -------------------------------------------------------------------------
    // Core Navigation Math (Polar Pivot Orbit, Tangent-Plane Pan, Floor-Clamped Zoom)
    // -------------------------------------------------------------------------

    fn apply_polar_pivot_orbit(&mut self, dx: f64, dy: f64, now: Instant) {
        let max_t = self.max_tilt_for_range(self.range_m);
        if max_t <= 1e-4 {
            self.tilt_deg = 0.0;
            return;
        }
        let y_sign = if self.bindings.invert_orbit_y { 1.0 } else { -1.0 };
        let dh = dx * self.bindings.orbit_heading_deg_per_px;
        let dt = dy * y_sign * self.bindings.orbit_tilt_deg_per_px;

        let Some(mut anchor) = self.pivot_anchor else {
            // Pure centered polar orbit fallback
            let prev_t = self.tilt_deg;
            self.heading_deg = normalize_deg(self.heading_deg + dh);
            self.tilt_deg = (self.tilt_deg + dt).clamp(0.0, max_t);
            self.record_sample(now, dh, self.tilt_deg - prev_t);
            return;
        };

        let next_tilt_unclamped = anchor.start_tilt_deg + anchor.accum_dt_deg + dt;
        let clamped_tilt = next_tilt_unclamped.clamp(0.0, max_t);
        let applied_dt = clamped_tilt - (anchor.start_tilt_deg + anchor.accum_dt_deg);
        anchor.accum_dh_deg += dh;
        anchor.accum_dt_deg += applied_dt;

        let new_heading = normalize_deg(anchor.start_heading_deg + anchor.accum_dh_deg);
        let new_tilt = (anchor.start_tilt_deg + anchor.accum_dt_deg).clamp(0.0, max_t);

        if anchor.centered {
            self.heading_deg = new_heading;
            self.tilt_deg = new_tilt;
            self.pivot_anchor = Some(anchor);
            self.record_sample(now, dh, applied_dt);
            return;
        }

        // Exact polar 3D rigid rotation around `anchor.pivot_geo` in its local ENU frame:
        // 1. Rotate eye_rel_enu_0 around +Z (Up) by -accum_dh_deg (compass clockwise).
        let yaw_rad = (-anchor.accum_dh_deg).to_radians();
        let (sy, cy) = yaw_rad.sin_cos();
        let v_yaw = [
            anchor.eye_rel_enu_0[0] * cy - anchor.eye_rel_enu_0[1] * sy,
            anchor.eye_rel_enu_0[0] * sy + anchor.eye_rel_enu_0[1] * cy,
            anchor.eye_rel_enu_0[2],
        ];
        // 2. Rotate around camera right axis `[cos(new_heading), -sin(new_heading), 0]` by +accum_dt_deg.
        let h_rad = new_heading.to_radians();
        let right_axis = DVec3::new(h_rad.cos(), -h_rad.sin(), 0.0);
        let v_new = rotate_axis_angle(
            DVec3::new(v_yaw[0], v_yaw[1], v_yaw[2]),
            right_axis,
            anchor.accum_dt_deg.to_radians(),
        );

        let cos_t = new_tilt.to_radians().cos().max(0.08);
        let sin_t = new_tilt.to_radians().sin();
        let min_eye_z = self.ground_clearance_m.max(1.0);
        if v_new.z < min_eye_z {
            // Stop pitching down cleanly once eye reaches ground clearance above pivot plane.
            anchor.accum_dt_deg -= applied_dt;
            self.pivot_anchor = Some(anchor);
            return;
        }

        // Intersect optical axis with pivot horizontal plane (z = 0) -> zero vertical focus drift!
        let max_r = self.effective_max_range_m();
        let new_range = (v_new.z / cos_t).clamp(self.min_range_m, max_r);
        let fwd_enu = DVec3::new(sin_t * h_rad.sin(), sin_t * h_rad.cos(), -cos_t);
        let focus_rel = v_new.add(fwd_enu.scale(new_range));

        // Exact geodesic offset from pivot_geo -> zero linear lat/lon chord wobble!
        let new_focus = offset_geodetic_enu_m(anchor.pivot_geo, focus_rel.x, focus_rel.y, 0.0);
        self.lat_deg = new_focus.lat_deg.clamp(-89.95, 89.95);
        self.lon_deg = wrap_longitude(new_focus.lon_deg);
        self.focus_ground_m = anchor.pivot_geo.height_m;
        self.range_m = new_range;
        self.target_range_m = new_range;
        self.heading_deg = new_heading;
        self.tilt_deg = new_tilt;
        self.pivot_anchor = Some(anchor);
        self.record_sample(now, dh, applied_dt);
    }

    fn apply_2d_pan(&mut self, dx: f64, dy: f64, now: Instant) {
        let visible_m = 2.0 * self.range_m * (self.fov_y_deg.to_radians() * 0.5).tan();
        let m_per_px = visible_m / self.viewport_h.max(1.0);
        let d_east_m = -dx * m_per_px;
        let d_north_m = dy * m_per_px;
        let deg_per_m = 1.0 / wgs84::A.to_radians();
        self.lon_deg = wrap_longitude(self.lon_deg + d_east_m * deg_per_m);
        self.lat_deg = (self.lat_deg + d_north_m * deg_per_m).clamp(-85.05112878, 85.05112878);
        self.record_sample(now, d_east_m, d_north_m);
    }

    fn apply_globe_pan(&mut self, dx: f64, dy: f64, now: Instant) {
        let visible_arc_m =
            2.0 * (self.fov_y_deg.to_radians() * 0.5).tan() * self.range_m.min(wgs84::A * 2.2);
        let m_per_px = visible_arc_m / self.viewport_h.max(1.0);
        let h_rad = self.heading_deg.to_radians();
        let d_east_m = (-dx * h_rad.cos() + dy * h_rad.sin()) * m_per_px;
        let d_north_m = (dx * h_rad.sin() + dy * h_rad.cos()) * m_per_px;
        let next = offset_geodetic_enu_m(
            Geodetic::new(self.lat_deg, self.lon_deg, 0.0),
            d_east_m,
            d_north_m,
            0.0,
        );
        self.lat_deg = next.lat_deg.clamp(-89.95, 89.95);
        self.lon_deg = wrap_longitude(next.lon_deg);
        self.record_sample(now, d_east_m, d_north_m);
    }

    fn apply_tangent_plane_pan(&mut self, px: f64, py: f64, x: f64, y: f64, now: Instant) {
        let plane_h = (self.focus_ground_m + self.anti_clip_lift_m) * self.ground_focus_weight();
        let (cam, up_opt) = self.raw_camera_and_up();
        let up_v = up_opt.map(|u| DVec3::new(u[0], u[1], u[2]));
        let (o1, d1) = screen_to_ray_with_up(px, py, self.viewport_w, self.viewport_h, &cam, up_v);
        let (o2, d2) = screen_to_ray_with_up(x, y, self.viewport_w, self.viewport_h, &cam, up_v);

        let frame = LocalFrame::at(self.lat_deg, self.lon_deg);
        let origin = geodetic_to_ecef(Geodetic::new(self.lat_deg, self.lon_deg, plane_h));
        let denom1 = d1.dot(frame.up);
        let denom2 = d2.dot(frame.up);
        let fb = self.fallback_tangent_delta_m(x - px, y - py);

        // Smooth C1 blend from exact tangent-plane intersection into grazing-angle fallback
        // across `denom in [-0.18, -0.05]` so dragging near the horizon never snaps or diverges.
        let min_down = (-denom1).min(-denom2);
        let exact_weight = smoothstep01((min_down - 0.05) / (0.18 - 0.05));

        let (d_east_m, d_north_m) = if exact_weight > 1e-4 {
            let t1 = origin.sub(o1).dot(frame.up) / denom1;
            let t2 = origin.sub(o2).dot(frame.up) / denom2;
            let max_t = self.range_m * 10.0 + 10_000.0;
            if t1 > 0.0 && t2 > 0.0 && t1 < max_t && t2 < max_t {
                let p1 = o1.add(d1.scale(t1));
                let p2 = o2.add(d2.scale(t2));
                let delta = p1.sub(p2);
                let ex_e = delta.dot(frame.east);
                let ex_n = delta.dot(frame.north);
                (
                    fb.0 + (ex_e - fb.0) * exact_weight,
                    fb.1 + (ex_n - fb.1) * exact_weight,
                )
            } else {
                fb
            }
        } else {
            fb
        };

        let max_step_m = (self.range_m * 3.0).max(5.0);
        let clamped_e = d_east_m.clamp(-max_step_m, max_step_m);
        let clamped_n = d_north_m.clamp(-max_step_m, max_step_m);
        let next = offset_geodetic_enu_m(
            Geodetic::new(self.lat_deg, self.lon_deg, 0.0),
            clamped_e,
            clamped_n,
            0.0,
        );
        self.lat_deg = next.lat_deg.clamp(-89.95, 89.95);
        self.lon_deg = wrap_longitude(next.lon_deg);
        self.record_sample(now, clamped_e, clamped_n);
    }

    fn fallback_tangent_delta_m(&self, dx: f64, dy: f64) -> (f64, f64) {
        let visible_m = 2.0 * self.range_m * (self.fov_y_deg.to_radians() * 0.5).tan();
        let m_per_px = visible_m / self.viewport_h.max(1.0);
        let h = self.heading_deg.to_radians();
        let right_step = -dx * m_per_px;
        let fwd_step = dy * m_per_px;
        let d_east = right_step * h.cos() + fwd_step * h.sin();
        let d_north = -right_step * h.sin() + fwd_step * h.cos();
        (d_east, d_north)
    }

    fn apply_zoom_delta_direct(&mut self, delta_ln: f64) {
        let max_r = self.effective_max_range_m();
        self.range_m = (self.range_m * delta_ln.exp()).clamp(self.min_range_m, max_r);
        self.target_range_m = self.range_m;
    }

    /// Computes the minimum permitted camera range respecting `min_range_m` and `ground_clearance_m`
    /// at the current tilt angle so inward zoom stops cleanly at the floor without fighting
    /// near-plane anti-clip over steep ridges.
    pub(super) fn compute_effective_floor_range_m(&self, _ground_sampler: &dyn Fn(f64, f64) -> f64) -> f64 {
        if self.view_mode == EarthViewMode::Mode2D {
            return self.min_range_m;
        }
        let cos_t = self.tilt_deg.to_radians().cos().max(0.10);
        let clearance_range = self.ground_clearance_m / cos_t;
        self.min_range_m.max(clearance_range)
    }

    pub(super) fn apply_cursor_zoom_anchor(
        &mut self,
        cx: f64,
        cy: f64,
        old_range: f64,
        new_range: f64,
        floor_range: f64,
    ) {
        if old_range <= floor_range + 1e-3 || new_range >= old_range - 1e-5 {
            return;
        }
        // Locked orbit center stays pinned on center during wheel zoom.
        if self.orbit_center.is_some() {
            return;
        }
        let is_2d = self.view_mode == EarthViewMode::Mode2D;
        if is_2d {
            let ratio = new_range / old_range.max(1e-3);
            let dx = cx - self.viewport_w * 0.5;
            let dy = self.viewport_h * 0.5 - cy;
            let visible_m = 2.0 * old_range * (self.fov_y_deg.to_radians() * 0.5).tan();
            let m_per_px = visible_m / self.viewport_h.max(1.0);
            let shift_scale = (1.0 - ratio).clamp(0.0, 0.85);
            let deg_per_px = m_per_px / wgs84::A.to_radians();
            self.lon_deg = wrap_longitude(self.lon_deg + dx * deg_per_px * shift_scale);
            self.lat_deg = (self.lat_deg + dy * deg_per_px * shift_scale).clamp(-85.05112878, 85.05112878);
            return;
        }

        if old_range < LOCAL_TRANSITION_RANGE_M || self.lock_25d {
            let plane_h = (self.focus_ground_m + self.anti_clip_lift_m) * self.ground_focus_weight();
            let frame = LocalFrame::at(self.lat_deg, self.lon_deg);
            let origin = geodetic_to_ecef(Geodetic::new(self.lat_deg, self.lon_deg, plane_h));

            let (cam_b, up_b) = self.raw_camera_and_up();
            let (o1, d1) = screen_to_ray_with_up(
                cx,
                cy,
                self.viewport_w,
                self.viewport_h,
                &cam_b,
                up_b.map(|u| DVec3::new(u[0], u[1], u[2])),
            );
            self.range_m = new_range;
            let (cam_a, up_a) = self.raw_camera_and_up();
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
                    let de = delta.dot(frame.east).clamp(-max_shift_m, max_shift_m);
                    let dn = delta.dot(frame.north).clamp(-max_shift_m, max_shift_m);
                    let next = offset_geodetic_enu_m(
                        Geodetic::new(self.lat_deg, self.lon_deg, 0.0),
                        de,
                        dn,
                        0.0,
                    );
                    self.lat_deg = next.lat_deg.clamp(-89.95, 89.95);
                    self.lon_deg = wrap_longitude(next.lon_deg);
                }
            }
            return;
        }

        // Full 3D curved globe cursor-anchored zoom
        let (cam_b, up_b) = self.raw_camera_and_up();
        let (o1, d1) = screen_to_ray_with_up(
            cx,
            cy,
            self.viewport_w,
            self.viewport_h,
            &cam_b,
            up_b.map(|u| DVec3::new(u[0], u[1], u[2])),
        );
        let Some(hit_b) = raycast_ellipsoid(o1, d1) else {
            return;
        };
        self.range_m = new_range;
        let (cam_a, up_a) = self.raw_camera_and_up();
        let (o2, d2) = screen_to_ray_with_up(
            cx,
            cy,
            self.viewport_w,
            self.viewport_h,
            &cam_a,
            up_a.map(|u| DVec3::new(u[0], u[1], u[2])),
        );
        self.range_m = old_range;
        let Some(hit_a) = raycast_ellipsoid(o2, d2) else {
            return;
        };

        let n_b = hit_b.normalize();
        let n_a = hit_a.normalize();
        let cross = n_a.cross(n_b);
        let sin_a = cross.length();
        let cos_a = n_a.dot(n_b).clamp(-1.0, 1.0);
        let max_angle = (((old_range - new_range).abs() * 1.5) / wgs84::A).clamp(1e-7, 0.25);
        let angle = sin_a.atan2(cos_a).clamp(-max_angle, max_angle);
        if sin_a > 1e-8 && angle.abs() > 1e-7 {
            let axis = cross.scale(1.0 / sin_a);
            let cur_dir = lat_lon_to_unit(self.lat_deg, self.lon_deg);
            let next_dir = rotate_axis_angle(
                DVec3::new(cur_dir[0], cur_dir[1], cur_dir[2]),
                axis,
                angle,
            )
            .normalize();
            let (lat, lon) = unit_to_lat_lon([next_dir.x, next_dir.y, next_dir.z]);
            self.lat_deg = lat;
            self.lon_deg = lon;
        }
    }

    // -------------------------------------------------------------------------
    // Frame Stepping: Entity Tracking, Flight, Keyboard, Momentum, Near-Plane Anti-Clip
    // -------------------------------------------------------------------------

}
