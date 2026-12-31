use strata_render::camera64::DVec3;

use crate::geodesy::{ecef_to_geodetic, EarthCamera, Geodetic};

use super::math::{
    lat_lon_to_unit_dir, normalize_deg, smoothstep, unit_dir_to_lat_lon, up_dir_from_heading,
};
use super::{
    zoom_2d_for_altitude, EarthOrbitController, OrbitalTransit, DEFAULT_FLY_TO_ALTITUDE_M,
    DEFAULT_FOV_Y_DEG, FULL_25D_PITCH_TAPER_START_M, FULL_3D_PITCH_CUTOFF_M,
    GLOBAL_OVERVIEW_RANGE_M, GROUND_CLEARANCE_M, MAX_RANGE_M, MIN_RANGE_M,
};

impl EarthOrbitController {
    /// Creates a new controller initialized to a global hero framing.
    pub fn new() -> Self {
        Self::default()
    }

    /// Maximum permitted camera pitch (`tilt_deg`) for a given range.
    ///
    /// - Full 2.5D (`<= 40 km`): up to `84.0°` oblique tilt.
    /// - 2.5D -> 3D transition (`40 km .. 250 km`): smoothly tapers to `0.0°`.
    /// - Full 3D orbital space (`>= 250 km`): strictly `0.0°` (initial full-3D pitch).
    #[inline]
    pub fn max_tilt_for_range(range_m: f64) -> f64 {
        84.0 * (1.0
            - smoothstep(
                FULL_25D_PITCH_TAPER_START_M,
                FULL_3D_PITCH_CUTOFF_M,
                range_m,
            ))
    }

    #[inline]
    pub(super) fn sync_dirs_from_geo(&mut self) {
        self.eye_dir = lat_lon_to_unit_dir(self.lat_deg, self.lon_deg);
        self.up_dir = up_dir_from_heading(self.lat_deg, self.lon_deg, self.heading_deg);
    }

    #[inline]
    pub(super) fn sync_geo_from_dirs(&mut self) {
        let (lat, lon) = unit_dir_to_lat_lon(self.eye_dir);
        self.lat_deg = lat;
        self.lon_deg = lon;
        self.up_dir = up_dir_from_heading(lat, lon, self.heading_deg);
    }

    #[inline]
    pub fn is_dragging(&self) -> bool {
        self.drag_action.is_some()
    }

    /// Returns `true` while a three-stage [`Self::fly_to`] global transit animation is in progress.
    #[inline]
    pub fn is_flying(&self) -> bool {
        self.active_transit.is_some()
    }

    /// Cancels any active [`Self::fly_to`] transit animation at the current camera pose.
    #[inline]
    pub fn cancel_fly_to(&mut self) {
        self.active_transit = None;
    }

    /// Immediately zeroes any coasting arcball spin, pan inertia, or heading/pitch orbit momentum.
    #[inline]
    pub fn stop_momentum(&mut self) {
        self.spin_vel_rad_s = 0.0;
        self.pan_vel_gc_deg_s = (0.0, 0.0);
        self.orbit_vel_deg_s = (0.0, 0.0);
        self.carry_pan_vel = (0.0, 0.0);
        self.carry_orbit_vel = (0.0, 0.0);
        self.drag_samples.clear();
    }

    /// Applies an exponential natural-log range step (`delta_ln < 0.0` zooms in closer;
    /// `delta_ln > 0.0` zooms out farther) centered on the current focus point.
    #[inline]
    pub fn zoom_by_ln(&mut self, delta_ln: f64) {
        if !delta_ln.is_finite() || delta_ln.abs() < 1e-9 {
            return;
        }
        self.active_transit = None;
        self.stop_momentum();
        self.idle_in_full_3d_s = 0.0;
        if self.range_m >= FULL_3D_PITCH_CUTOFF_M {
            self.tilt_deg = 0.0;
            self.orbit_vel_deg_s.1 = 0.0;
        }
        self.zoom_cursor_px = None;
        self.target_range_m =
            (self.target_range_m * delta_ln.exp()).clamp(MIN_RANGE_M, MAX_RANGE_M);
    }

    /// Multiplies target camera range by `factor` (`< 1.0` zooms in; `> 1.0` zooms out).
    #[inline]
    pub fn zoom_by_factor(&mut self, factor: f64) {
        if factor.is_finite() && factor > 0.0 {
            self.zoom_by_ln(factor.ln());
        }
    }

    /// Applies an exponential natural-log range step anchored toward viewport pixel `(x, y)`.
    #[inline]
    pub fn zoom_at_screen_px(&mut self, delta_ln: f64, x: f64, y: f64) {
        if !delta_ln.is_finite() || delta_ln.abs() < 1e-9 {
            return;
        }
        self.active_transit = None;
        self.stop_momentum();
        self.idle_in_full_3d_s = 0.0;
        if self.range_m >= FULL_3D_PITCH_CUTOFF_M {
            self.tilt_deg = 0.0;
            self.orbit_vel_deg_s.1 = 0.0;
        }
        self.target_range_m =
            (self.target_range_m * delta_ln.exp()).clamp(MIN_RANGE_M, MAX_RANGE_M);
        self.zoom_cursor_px = Some((x, y));
    }

    /// Shifts camera focus by `(d_lat_deg, d_lon_deg)` degrees.
    pub fn pan_by_deg(&mut self, d_lat_deg: f64, d_lon_deg: f64) {
        self.active_transit = None;
        self.idle_in_full_3d_s = 0.0;
        let lat_lim = if self.is_2d_hint { 85.05112878 } else { 89.95 };
        self.lat_deg = (self.lat_deg + d_lat_deg).clamp(-lat_lim, lat_lim);
        self.lon_deg = ((self.lon_deg + d_lon_deg) + 180.0).rem_euclid(360.0) - 180.0;
        self.sync_dirs_from_geo();
    }

    /// Rotates camera heading and pitch (`tilt_deg`) in degrees around the focus point.
    pub fn orbit_by_deg(&mut self, d_heading_deg: f64, d_tilt_deg: f64) {
        self.active_transit = None;
        self.idle_in_full_3d_s = 0.0;
        if self.is_2d_hint {
            self.heading_deg = 0.0;
            self.tilt_deg = 0.0;
        } else {
            let max_tilt = Self::max_tilt_for_range(self.range_m);
            self.heading_deg = normalize_deg(self.heading_deg + d_heading_deg);
            self.tilt_deg = (self.tilt_deg + d_tilt_deg).clamp(0.0, max_tilt);
        }
        self.sync_dirs_from_geo();
    }

    #[inline]
    pub fn set_viewport_size(&mut self, w: f64, h: f64) {
        if w > 1.0 {
            self.viewport_w = w;
        }
        if h > 1.0 {
            self.viewport_h = h;
        }
    }

    #[inline]
    pub fn set_is_2d_hint(&mut self, is_2d: bool) {
        self.is_2d_hint = is_2d;
        if is_2d {
            self.tilt_deg = 0.0;
            self.spin_vel_rad_s = 0.0;
        }
    }

    /// Immediately jumps camera focus, distance, heading, and tilt, canceling active momentum.
    pub fn jump_to(
        &mut self,
        lat_deg: f64,
        lon_deg: f64,
        range_m: f64,
        heading_deg: f64,
        tilt_deg: f64,
    ) {
        self.lat_deg = lat_deg.clamp(-89.95, 89.95);
        self.lon_deg = (lon_deg + 180.0).rem_euclid(360.0) - 180.0;
        self.range_m = range_m.clamp(MIN_RANGE_M, MAX_RANGE_M);
        self.target_range_m = self.range_m;
        self.heading_deg = normalize_deg(heading_deg);
        self.tilt_deg = tilt_deg.clamp(0.0, Self::max_tilt_for_range(self.range_m));
        self.focus_ground_m = 0.0;
        self.ground_needs_snap = true;
        self.spin_vel_rad_s = 0.0;
        self.pan_vel_gc_deg_s = (0.0, 0.0);
        self.orbit_vel_deg_s = (0.0, 0.0);
        self.drag_samples.clear();
        self.drag_start_instant = None;
        self.carry_pan_vel = (0.0, 0.0);
        self.carry_orbit_vel = (0.0, 0.0);
        self.active_transit = None;
        self.zoom_cursor_px = None;
        self.idle_in_full_3d_s = 0.0;
        self.sync_dirs_from_geo();
    }

    /// Smoothly transits to any `(lat_deg, lon_deg)` point on Earth via a three-stage global
    /// trajectory:
    /// 1. Pulls all the way back to [`GLOBAL_OVERVIEW_RANGE_M`] (`16,500 km`) so the whole world is visible.
    /// 2. Orbits/pans across the globe along the shortest path to `(lat_deg, lon_deg)`.
    /// 3. Zooms smoothly down to `altitude_m` (defaulting to [`DEFAULT_FLY_TO_ALTITUDE_M`] = `75 m`
    ///    when `None`; in 2D map mode, `altitude_m` is converted to the equivalent 2D zoom level
    ///    via [`zoom_2d_for_altitude`]).
    pub fn fly_to(&mut self, lat_deg: f64, lon_deg: f64, altitude_m: Option<f64>) {
        let target_lat = lat_deg.clamp(-89.95, 89.95);
        let target_lon = (lon_deg + 180.0).rem_euclid(360.0) - 180.0;
        let requested_alt = altitude_m.unwrap_or(DEFAULT_FLY_TO_ALTITUDE_M);
        let end_range_3d_m = requested_alt.clamp(MIN_RANGE_M, MAX_RANGE_M);
        let end_zoom_2d = zoom_2d_for_altitude(requested_alt);

        let start_lat = self.lat_deg.clamp(-89.95, 89.95);
        let start_lon = (self.lon_deg + 180.0).rem_euclid(360.0) - 180.0;
        let start_dir = lat_lon_to_unit_dir(start_lat, start_lon);
        let target_dir = lat_lon_to_unit_dir(target_lat, target_lon);

        let u0 = DVec3::new(start_dir[0], start_dir[1], start_dir[2]);
        let u1 = DVec3::new(target_dir[0], target_dir[1], target_dir[2]);
        let dot = u0.dot(u1).clamp(-1.0, 1.0);
        let central_angle_rad = dot.acos();

        let z_axis = DVec3::new(0.0, 0.0, 1.0);
        let mut anti = z_axis.cross(u0);
        if anti.length() < 1e-4 {
            anti = DVec3::new(1.0, 0.0, 0.0).cross(u0);
        }
        let anti = anti.normalize();

        let start_range_m = self.range_m.clamp(MIN_RANGE_M, MAX_RANGE_M);
        let apex_range_m = GLOBAL_OVERVIEW_RANGE_M
            .max(start_range_m)
            .max(end_range_3d_m)
            .min(MAX_RANGE_M);

        let climb_ln = (apex_range_m / start_range_m.max(MIN_RANGE_M))
            .max(1.0)
            .ln();
        let ascent_s = (0.38 + climb_ln * 0.085).clamp(0.40, 1.45);

        let angular_deg = central_angle_rad.to_degrees();
        let slew_s = (0.35 + (angular_deg / 180.0) * 0.95).clamp(0.35, 1.30);

        let drop_ln = (apex_range_m / end_range_3d_m.max(MIN_RANGE_M))
            .max(1.0)
            .ln();
        let descent_s = (0.38 + drop_ln * 0.095).clamp(0.40, 1.55);

        let slew_start_s = ascent_s * 0.85;
        let slew_end_s = slew_start_s + slew_s;
        let descent_start_s = (slew_end_s - slew_s * 0.15).max(ascent_s);
        let total_s = descent_start_s + descent_s;

        self.drag_action = None;
        self.drag_samples.clear();
        self.drag_start_instant = None;
        self.spin_vel_rad_s = 0.0;
        self.pan_vel_gc_deg_s = (0.0, 0.0);
        self.orbit_vel_deg_s = (0.0, 0.0);
        self.carry_pan_vel = (0.0, 0.0);
        self.carry_orbit_vel = (0.0, 0.0);
        self.zoom_cursor_px = None;
        self.ground_needs_snap = true;
        self.idle_in_full_3d_s = 0.0;

        self.active_transit = Some(OrbitalTransit {
            start_lat_deg: start_lat,
            start_lon_deg: start_lon,
            target_lat_deg: target_lat,
            target_lon_deg: target_lon,
            start_dir,
            target_dir,
            central_angle_rad,
            antipodal_axis: [anti.x, anti.y, anti.z],
            start_range_m,
            apex_range_m,
            end_range_3d_m,
            end_zoom_2d,
            start_heading_deg: self.heading_deg,
            start_tilt_deg: self.tilt_deg,
            ascent_s,
            slew_start_s,
            slew_s,
            descent_start_s,
            descent_s,
            total_s,
            elapsed_s: 0.0,
        });
    }

    /// Computes active ground focus weight (`0.0` at globe altitudes / 2D, `1.0` near terrain).
    #[inline]
    pub fn ground_focus_weight(&self, is_2d: bool) -> f64 {
        if is_2d {
            0.0
        } else {
            1.0 - smoothstep(120_000.0, 260_000.0, self.range_m)
        }
    }

    #[inline]
    pub(super) fn effective_heading_deg(&self, is_2d: bool) -> f64 {
        if is_2d {
            0.0
        } else {
            normalize_deg(self.heading_deg)
        }
    }

    #[inline]
    pub(super) fn raw_camera_and_up(
        &self,
        is_2d: bool,
        ground_elev_m: f64,
    ) -> (EarthCamera, Option<[f64; 3]>) {
        let gw = self.ground_focus_weight(is_2d);
        let focus_h = ground_elev_m * gw;
        let lat = if is_2d {
            self.lat_deg.clamp(-85.05112878, 85.05112878)
        } else {
            self.lat_deg.clamp(-89.95, 89.95)
        };
        let eff_tilt = if is_2d {
            0.0
        } else {
            self.tilt_deg.clamp(0.0, Self::max_tilt_for_range(self.range_m))
        };
        let tilt_rad = eff_tilt.to_radians();
        let eff_heading = self.effective_heading_deg(is_2d);
        let h_rad = eff_heading.to_radians();

        let horiz = self.range_m * tilt_rad.sin();
        let up_offset = self.range_m * tilt_rad.cos();
        let eye_offset_m = [-horiz * h_rad.sin(), -horiz * h_rad.cos(), up_offset];

        let near_m =
            (up_offset.min(self.range_m).max(GROUND_CLEARANCE_M) * 0.004).clamp(0.35, 20_000.0);
        let cam = EarthCamera {
            focus: Geodetic::new(lat, self.lon_deg, focus_h),
            aim_offset_m: [0.0, 0.0, 0.0],
            eye_offset_m,
            fov_y_deg: DEFAULT_FOV_Y_DEG,
            near_m,
        };

        let up_opt = if is_2d {
            None
        } else {
            Some(up_dir_from_heading(lat, self.lon_deg, eff_heading))
        };
        (cam, up_opt)
    }

    /// Produces the resolved [`EarthCamera`] and optional ECEF screen-up vector using `ground_elev_m`
    /// as the surface anchor altitude at focus (scaled smoothly to zero at globe altitude / 2D).
    ///
    /// Also enforces `eye_offset_m[2] + focus.height_m >= ground_elev_m + GROUND_CLEARANCE_M`
    /// (unless `is_2d` where camera stays nadir above ellipsoid).
    pub fn to_camera_and_up(
        &self,
        is_2d: bool,
        ground_elev_m: f64,
    ) -> (EarthCamera, Option<[f64; 3]>) {
        let (mut cam, up_opt) = self.raw_camera_and_up(is_2d, ground_elev_m);
        if !is_2d {
            Self::clamp_camera_against_floor(&mut cam, ground_elev_m.max(0.0) + GROUND_CLEARANCE_M);
        }
        (cam, up_opt)
    }

    /// Produces a terrain-clamped [`EarthCamera`] and ECEF screen-up vector, sampling terrain under the
    /// actual resolved eye `(eye_lat, eye_lon)` so oblique angles near ridges never clip underground.
    pub fn to_camera_and_up_clamped(
        &self,
        is_2d: bool,
        ground_sampler: impl Fn(f64, f64) -> f64,
    ) -> (EarthCamera, Option<[f64; 3]>) {
        let focus_ground = if is_2d {
            0.0
        } else {
            ground_sampler(self.lat_deg, self.lon_deg).max(0.0)
        };
        let (mut cam, up_opt) = self.raw_camera_and_up(is_2d, focus_ground);
        if !is_2d {
            let up_vec = up_opt.map(|u| DVec3::new(u[0], u[1], u[2]));
            Self::clamp_camera_with_sampler(&mut cam, up_vec, &ground_sampler);
        }
        (cam, up_opt)
    }

    fn clamp_camera_against_floor(cam: &mut EarthCamera, floor_m: f64) {
        let cur_h = cam.altitude_m();
        if cur_h < floor_m {
            let lift = floor_m - cur_h;
            let dist = cam.eye_distance_m().max(MIN_RANGE_M);
            let new_u = cam.eye_offset_m[2] + lift;
            if new_u < dist {
                let target_horiz = (dist * dist - new_u * new_u).max(0.0).sqrt();
                let cur_horiz = (cam.eye_offset_m[0] * cam.eye_offset_m[0]
                    + cam.eye_offset_m[1] * cam.eye_offset_m[1])
                    .sqrt();
                if cur_horiz > 1e-6 {
                    let s = target_horiz / cur_horiz;
                    cam.eye_offset_m[0] *= s;
                    cam.eye_offset_m[1] *= s;
                }
            }
            cam.eye_offset_m[2] = new_u;
        }
    }

    pub(super) fn clamp_camera_with_sampler<F: Fn(f64, f64) -> f64 + ?Sized>(
        cam: &mut EarthCamera,
        up_vec: Option<DVec3>,
        ground_sampler: &F,
    ) -> bool {
        let mut adjusted = false;
        let eye_dist = cam.eye_distance_m().max(MIN_RANGE_M);
        for _ in 0..2 {
            let placement = cam.placement_with_up(up_vec);
            let eye_geo = ecef_to_geodetic(placement.eye);
            let mut terrain_h = ground_sampler(eye_geo.lat_deg, eye_geo.lon_deg).max(0.0);
            if eye_dist < 5_000.0 {
                let fwd = placement.aim.sub(placement.eye);
                let fwd_len = fwd.length();
                if fwd_len > 1e-3 {
                    let probe_d = (eye_dist * 0.12).clamp(4.0, 28.0);
                    let probe_pt = placement.eye.add(fwd.scale(probe_d / fwd_len));
                    let probe_geo = ecef_to_geodetic(probe_pt);
                    terrain_h = terrain_h
                        .max(ground_sampler(probe_geo.lat_deg, probe_geo.lon_deg).max(0.0));
                }
            }
            let min_eye_h = terrain_h + GROUND_CLEARANCE_M;
            if eye_geo.height_m < min_eye_h {
                let lift = min_eye_h - eye_geo.height_m;
                let dist = cam.eye_distance_m().max(MIN_RANGE_M);
                let new_u = cam.eye_offset_m[2] + lift;
                if new_u < dist {
                    let target_horiz = (dist * dist - new_u * new_u).max(0.0).sqrt();
                    let cur_horiz = (cam.eye_offset_m[0] * cam.eye_offset_m[0]
                        + cam.eye_offset_m[1] * cam.eye_offset_m[1])
                        .sqrt();
                    if cur_horiz > 1e-6 {
                        let s = target_horiz / cur_horiz;
                        cam.eye_offset_m[0] *= s;
                        cam.eye_offset_m[1] *= s;
                    }
                }
                cam.eye_offset_m[2] = new_u;
                adjusted = true;
            } else {
                let actual_clearance = (eye_geo.height_m - terrain_h).max(GROUND_CLEARANCE_M);
                if eye_dist < 25_000.0 {
                    cam.near_m = cam.near_m.min((actual_clearance * 0.12).max(0.35));
                }
                break;
            }
        }
        adjusted
    }

    /// Returns the continuous 2D Web Mercator zoom value (`0.0..=22.0`) corresponding to `self.range_m`.
    #[inline]
    pub fn zoom_2d(&self) -> f64 {
        zoom_2d_for_altitude(self.range_m)
    }

    /// Approximates active Web Mercator / slippy tile zoom level (`0..=19`) in 2D mode.
    pub fn level_for_2d(&self) -> u8 {
        self.zoom_2d().round().clamp(0.0, 19.0) as u8
    }

    /// Resets camera pitch (`tilt_deg`) back to `0.0` (nadir), returning `true` if pitch changed.
    pub fn reset_pitch(&mut self) -> bool {
        let changed = self.tilt_deg.abs() > 1e-6
            || self.orbit_vel_deg_s.1.abs() > 1e-6
            || self.active_transit.is_some();
        self.tilt_deg = 0.0;
        self.orbit_vel_deg_s = (0.0, 0.0);
        self.carry_orbit_vel = (0.0, 0.0);
        self.active_transit = None;
        self.drag_samples.clear();
        self.drag_start_instant = None;
        self.drag_action = None;
        self.last_pointer = None;
        self.middle_press_origin = None;
        self.idle_in_full_3d_s = 0.0;
        self.sync_dirs_from_geo();
        changed
    }
}
