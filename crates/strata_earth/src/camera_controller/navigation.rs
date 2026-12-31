use std::collections::{HashSet, VecDeque};
use std::sync::Arc;

use strata_render::camera64::DVec3;

use crate::controller::{
    DEFAULT_FOV_Y_DEG, FULL_3D_PITCH_CUTOFF_M, GLOBAL_OVERVIEW_RANGE_M, GROUND_CLEARANCE_M,
    MAX_RANGE_M, MIN_RANGE_M,
};
use crate::geodesy::{
    clamp_latitude, geodetic_distance_m, wrap_longitude, EarthCamera, Geodetic,
};
use crate::scene::EarthViewMode;
use crate::scene_graph::EntityId;

use super::math::{lat_lon_to_unit, normalize_deg};
use super::{
    CameraBindings, CameraMode, CameraMouseAction, CameraViewSnapshot, EarthCameraController,
    FlightAnimation, OrbitCenter, DEFAULT_LOCK_25D_MAX_RANGE_M,
};

impl EarthCameraController {
    /// Creates a new retained [`EarthCameraController`] initialized to global hero framing.
    pub fn new() -> Self {
        Self {
            lat_deg: 26.0,
            lon_deg: 16.0,
            focus_ground_m: 0.0,
            range_m: 13_500_000.0,
            target_range_m: 13_500_000.0,
            heading_deg: 0.0,
            tilt_deg: 0.0,
            fov_y_deg: DEFAULT_FOV_Y_DEG,
            viewport_w: 1440.0,
            viewport_h: 900.0,
            min_range_m: MIN_RANGE_M,
            max_range_m: MAX_RANGE_M,
            ground_clearance_m: GROUND_CLEARANCE_M,
            max_25d_range_m: DEFAULT_LOCK_25D_MAX_RANGE_M,
            bindings: CameraBindings::default(),
            view_mode: EarthViewMode::Mode3D,
            lock_25d: false,
            orbit_center: None,
            unlock_orbit_center_on_pan: true,
            saved_3d_snapshot: None,
            moved_in_2d: false,
            anti_clip_lift_m: 0.0,
            active_action: CameraMouseAction::None,
            last_pointer: None,
            pivot_anchor: None,
            zoom_cursor_px: None,
            drag_samples: VecDeque::with_capacity(32),
            pan_vel_enu_m_s: (0.0, 0.0),
            orbit_vel_deg_s: (0.0, 0.0),
            held_keys: HashSet::new(),
            active_flight: None,
            ground_needs_snap: true,
            idle_in_full_3d_s: 0.0,
            last_middle_click: None,
            middle_press_origin: None,
            dirty: false,
            revision: 1,
            on_dirty: None,
        }
    }

    /// Initializes a retained controller matching an existing [`EarthCamera`] and view mode.
    pub fn from_camera(
        camera: &EarthCamera,
        view_mode: EarthViewMode,
        viewport_w: f64,
        viewport_h: f64,
    ) -> Self {
        let mut c = Self::new();
        c.viewport_w = viewport_w.max(1.0);
        c.viewport_h = viewport_h.max(1.0);
        c.fov_y_deg = if camera.fov_y_deg.is_finite() && camera.fov_y_deg > 1.0 {
            camera.fov_y_deg
        } else {
            DEFAULT_FOV_Y_DEG
        };
        c.view_mode = view_mode;
        c.sync_from_earth_camera(camera);
        c.dirty = false;
        c
    }

    /// Synchronizes internal spherical parameters from an externally supplied [`EarthCamera`].
    pub fn sync_from_earth_camera(&mut self, camera: &EarthCamera) {
        self.lat_deg = clamp_latitude(camera.focus.lat_deg).clamp(-89.95, 89.95);
        self.lon_deg = wrap_longitude(camera.focus.lon_deg);
        self.focus_ground_m = camera.focus.height_m;
        let [ex, ey, ez] = camera.eye_offset_m;
        let dist = (ex * ex + ey * ey + ez * ez)
            .sqrt()
            .clamp(self.min_range_m.min(0.05), self.max_range_m);
        self.range_m = dist;
        self.target_range_m = dist;
        let horiz = ex.hypot(ey);
        self.tilt_deg = horiz.atan2(ez.max(1e-6)).to_degrees().clamp(0.0, 84.0);
        if horiz > 1e-4 {
            self.heading_deg = (-ex).atan2(-ey).to_degrees().rem_euclid(360.0);
        }
        if self.view_mode == EarthViewMode::Mode2D {
            self.tilt_deg = 0.0;
            self.heading_deg = 0.0;
        }
        self.anti_clip_lift_m = 0.0;
    }

    // -------------------------------------------------------------------------
    // Dirty / Redraw Signaling & Queries
    // -------------------------------------------------------------------------

    #[inline]
    pub(super) fn mark_dirty(&mut self) {
        self.dirty = true;
        self.revision = self.revision.wrapping_add(1);
        if let Some(ref cb) = self.on_dirty {
            cb();
        }
    }

    /// Attaches an automatic redraw wakeup callback invoked whenever camera state mutates.
    pub fn set_on_dirty(&mut self, cb: Option<Arc<dyn Fn() + Send + Sync>>) {
        self.on_dirty = cb;
    }

    #[inline]
    pub fn is_dirty(&self) -> bool {
        self.dirty
    }

    /// Returns and clears the dirty flag.
    #[inline]
    pub fn take_dirty(&mut self) -> bool {
        std::mem::replace(&mut self.dirty, false)
    }

    #[inline]
    pub fn revision(&self) -> u64 {
        self.revision
    }

    #[inline]
    pub fn view_mode(&self) -> EarthViewMode {
        self.view_mode
    }

    /// Returns the active unified camera regime (`Mode2D`, `Mode25D`, or `Full3D`).
    #[inline]
    pub fn active_mode(&self) -> CameraMode {
        if self.view_mode == EarthViewMode::Mode2D {
            CameraMode::Mode2D
        } else if self.lock_25d || self.range_m < FULL_3D_PITCH_CUTOFF_M {
            CameraMode::Mode25D
        } else {
            CameraMode::Full3D
        }
    }

    #[inline]
    pub fn is_dragging(&self) -> bool {
        self.active_action != CameraMouseAction::None
    }

    #[inline]
    pub fn is_flying(&self) -> bool {
        self.active_flight.is_some()
    }

    #[inline]
    pub fn orbit_center(&self) -> Option<OrbitCenter> {
        self.orbit_center
    }

    #[inline]
    pub fn is_25d_locked(&self) -> bool {
        self.lock_25d
    }

    #[inline]
    pub fn saved_3d_snapshot(&self) -> Option<CameraViewSnapshot> {
        self.saved_3d_snapshot
    }

    #[inline]
    pub fn anti_clip_lift_m(&self) -> f64 {
        self.anti_clip_lift_m
    }

    #[inline]
    pub fn effective_max_range_m(&self) -> f64 {
        if self.lock_25d && self.view_mode != EarthViewMode::Mode2D {
            self.max_25d_range_m.clamp(self.min_range_m, FULL_3D_PITCH_CUTOFF_M - 1_000.0)
        } else {
            self.max_range_m
        }
    }

    #[inline]
    pub fn max_tilt_for_range(&self, range_m: f64) -> f64 {
        if self.view_mode == EarthViewMode::Mode2D {
            return 0.0;
        }
        if self.lock_25d {
            return 84.0;
        }
        crate::controller::EarthOrbitController::max_tilt_for_range(range_m)
    }

    pub fn set_viewport_size(&mut self, w: f64, h: f64) {
        if w > 1.0 {
            self.viewport_w = w;
        }
        if h > 1.0 {
            self.viewport_h = h;
        }
    }

    pub fn set_bindings(&mut self, bindings: CameraBindings) {
        self.bindings = bindings;
    }

    /// Enables or disables 2.5D mode lock (preventing zoom-out from accidentally escaping into orbital 3D).
    pub fn set_lock_25d(&mut self, locked: bool) {
        if self.lock_25d == locked {
            return;
        }
        self.lock_25d = locked;
        if locked && self.view_mode != EarthViewMode::Mode2D {
            let cap = self.effective_max_range_m();
            if self.range_m > cap {
                self.range_m = cap;
            }
            if self.target_range_m > cap {
                self.target_range_m = cap;
            }
        }
        self.mark_dirty();
    }

    /// Stops any active coasting momentum immediately.
    pub fn stop_momentum(&mut self) {
        self.pan_vel_enu_m_s = (0.0, 0.0);
        self.orbit_vel_deg_s = (0.0, 0.0);
        self.drag_samples.clear();
    }

    /// Cancels any active [`Self::fly_to`] flight immediately.
    pub fn cancel_fly_to(&mut self) {
        self.active_flight = None;
    }

    // -------------------------------------------------------------------------
    // Focus, Flight & Revertible 3D <-> 2D View Snapshots
    // -------------------------------------------------------------------------

    /// Smoothly flies to `geodetic` ending at `(range_m, tilt_deg, heading_deg)` with live
    /// terrain elevation awareness.
    pub fn fly_to(
        &mut self,
        geodetic: Geodetic,
        range_m: f64,
        tilt_deg: f64,
        heading_deg: f64,
    ) {
        let target_lat = clamp_latitude(geodetic.lat_deg).clamp(-89.95, 89.95);
        let target_lon = wrap_longitude(geodetic.lon_deg);
        let target_geo = Geodetic::new(target_lat, target_lon, geodetic.height_m);

        let max_r = self.effective_max_range_m();
        let target_range = range_m.clamp(self.min_range_m, max_r);
        let max_t = self.max_tilt_for_range(target_range);
        let target_tilt = if self.view_mode == EarthViewMode::Mode2D {
            0.0
        } else {
            tilt_deg.clamp(0.0, max_t)
        };
        let target_heading = if self.view_mode == EarthViewMode::Mode2D {
            0.0
        } else {
            normalize_deg(heading_deg)
        };

        let start_lat = self.lat_deg.clamp(-89.95, 89.95);
        let start_lon = wrap_longitude(self.lon_deg);
        let start_dir = lat_lon_to_unit(start_lat, start_lon);
        let target_dir = lat_lon_to_unit(target_lat, target_lon);

        let u0 = DVec3::new(start_dir[0], start_dir[1], start_dir[2]);
        let u1 = DVec3::new(target_dir[0], target_dir[1], target_dir[2]);
        let central_angle_rad = u0.dot(u1).clamp(-1.0, 1.0).acos();

        let mut anti = DVec3::new(0.0, 0.0, 1.0).cross(u0);
        if anti.length() < 1e-4 {
            anti = DVec3::new(1.0, 0.0, 0.0).cross(u0);
        }
        let anti = anti.normalize();

        let dist_m = geodetic_distance_m(
            Geodetic::new(start_lat, start_lon, 0.0),
            Geodetic::new(target_lat, target_lon, 0.0),
        );
        let start_range = self.range_m.clamp(self.min_range_m, max_r);
        // Smooth local parabolic hop for nearby sites; high-altitude arc for transcontinental jumps.
        let desired_apex = (start_range.max(target_range) + dist_m * 0.45)
            .min(GLOBAL_OVERVIEW_RANGE_M)
            .min(max_r);
        let apex_range_m = desired_apex.max(start_range).max(target_range);

        let range_log_delta = (target_range / start_range.max(1.0)).ln().abs();
        let angle_factor = (central_angle_rad / std::f64::consts::PI).clamp(0.0, 1.0);
        let duration_s = (0.55 + angle_factor * 1.45 + range_log_delta * 0.09).clamp(0.55, 2.8);

        if self.view_mode == EarthViewMode::Mode2D {
            self.note_2d_movement();
        }
        self.stop_momentum();
        self.active_action = CameraMouseAction::None;
        self.pivot_anchor = None;
        self.zoom_cursor_px = None;
        self.idle_in_full_3d_s = 0.0;

        self.active_flight = Some(FlightAnimation {
            start_lat_deg: start_lat,
            start_lon_deg: start_lon,
            start_alt_m: self.focus_ground_m,
            target_geo,
            start_dir,
            target_dir,
            central_angle_rad,
            antipodal_axis: [anti.x, anti.y, anti.z],
            start_range_m: start_range,
            apex_range_m,
            target_range_m: target_range,
            start_heading_deg: self.heading_deg,
            target_heading_deg: target_heading,
            start_tilt_deg: self.tilt_deg,
            target_tilt_deg: target_tilt,
            duration_s,
            elapsed_s: 0.0,
        });
        self.mark_dirty();
    }

    /// Locks the active orbit center onto a static geodetic coordinate at `range_m`.
    pub fn focus_static(&mut self, geodetic: Geodetic, range_m: f64) {
        let clamped = Geodetic::new(
            clamp_latitude(geodetic.lat_deg).clamp(-89.95, 89.95),
            wrap_longitude(geodetic.lon_deg),
            geodetic.height_m,
        );
        self.active_flight = None;
        self.stop_momentum();
        self.orbit_center = Some(OrbitCenter::Static(clamped));
        self.lat_deg = clamped.lat_deg;
        self.lon_deg = clamped.lon_deg;
        self.focus_ground_m = clamped.height_m;
        let max_r = self.effective_max_range_m();
        let r = range_m.clamp(self.min_range_m, max_r);
        self.range_m = r;
        self.target_range_m = r;
        self.tilt_deg = self.tilt_deg.clamp(0.0, self.max_tilt_for_range(r));
        self.anti_clip_lift_m = 0.0;
        self.ground_needs_snap = false;
        self.idle_in_full_3d_s = 0.0;
        self.mark_dirty();
    }

    /// Locks the active orbit center onto `geodetic` and enables 2.5D lock to prevent escaping to 3D orbit.
    pub fn focus_static_locked_25d(&mut self, geodetic: Geodetic, range_m: f64) {
        self.lock_25d = true;
        self.max_25d_range_m = self.max_25d_range_m.max(range_m.min(FULL_3D_PITCH_CUTOFF_M - 1_000.0));
        self.focus_static(geodetic, range_m);
    }

    /// Locks the active orbit center onto a dynamic scene entity (`EntityId`) at `range_m`.
    ///
    /// During each [`Self::step`] (or [`crate::EarthViewport::step_camera`]), the focus tracks
    /// the entity's live geodetic position while preserving the user's polar orbit angles.
    pub fn focus_target(&mut self, entity_id: EntityId, range_m: f64) {
        self.active_flight = None;
        self.stop_momentum();
        self.orbit_center = Some(OrbitCenter::Entity(entity_id));
        let max_r = self.effective_max_range_m();
        let r = range_m.clamp(self.min_range_m, max_r);
        self.range_m = r;
        self.target_range_m = r;
        self.tilt_deg = self.tilt_deg.clamp(0.0, self.max_tilt_for_range(r));
        self.idle_in_full_3d_s = 0.0;
        self.mark_dirty();
    }

    /// Locks the active orbit center onto `entity_id` and enables 2.5D lock.
    pub fn focus_target_locked_25d(&mut self, entity_id: EntityId, range_m: f64) {
        self.lock_25d = true;
        self.max_25d_range_m = self.max_25d_range_m.max(range_m.min(FULL_3D_PITCH_CUTOFF_M - 1_000.0));
        self.focus_target(entity_id, range_m);
    }

    /// Releases any active static or dynamic entity orbit-center lock.
    pub fn clear_focus_lock(&mut self) {
        if self.orbit_center.take().is_some() {
            self.mark_dirty();
        }
    }

    /// Immediately jumps camera pose without animation.
    pub fn jump_to(
        &mut self,
        geodetic: Geodetic,
        range_m: f64,
        tilt_deg: f64,
        heading_deg: f64,
    ) {
        if self.view_mode == EarthViewMode::Mode2D {
            self.note_2d_movement();
        }
        self.active_flight = None;
        self.stop_momentum();
        self.lat_deg = clamp_latitude(geodetic.lat_deg).clamp(-89.95, 89.95);
        self.lon_deg = wrap_longitude(geodetic.lon_deg);
        self.focus_ground_m = geodetic.height_m;
        let max_r = self.effective_max_range_m();
        self.range_m = range_m.clamp(self.min_range_m, max_r);
        self.target_range_m = self.range_m;
        self.heading_deg = if self.view_mode == EarthViewMode::Mode2D {
            0.0
        } else {
            normalize_deg(heading_deg)
        };
        self.tilt_deg = if self.view_mode == EarthViewMode::Mode2D {
            0.0
        } else {
            tilt_deg.clamp(0.0, self.max_tilt_for_range(self.range_m))
        };
        self.anti_clip_lift_m = 0.0;
        self.ground_needs_snap = geodetic.height_m == 0.0;
        self.zoom_cursor_px = None;
        self.idle_in_full_3d_s = 0.0;
        self.mark_dirty();
    }

    /// Switches between [`EarthViewMode::Mode3D`] and [`EarthViewMode::Mode2D`] using revertible
    /// view snapshots:
    /// - `3D -> 2D`: captures the exact 3D camera pose and active `orbit_center`.
    /// - `2D -> 3D` without moving in 2D: restores the exact saved 3D camera pose and `orbit_center`.
    /// - `2D -> 3D` after moving in 2D: preserves the new 2D location/range with `orbit_center = None`.
    pub fn set_view_mode(&mut self, mode: EarthViewMode) {
        if self.view_mode == mode {
            return;
        }
        self.active_flight = None;
        self.stop_momentum();
        self.active_action = CameraMouseAction::None;
        self.pivot_anchor = None;
        self.zoom_cursor_px = None;

        match (self.view_mode, mode) {
            (EarthViewMode::Mode3D, EarthViewMode::Mode2D) => {
                self.saved_3d_snapshot = Some(CameraViewSnapshot {
                    lat_deg: self.lat_deg,
                    lon_deg: self.lon_deg,
                    focus_ground_m: self.focus_ground_m,
                    range_m: self.range_m,
                    target_range_m: self.target_range_m,
                    heading_deg: self.heading_deg,
                    tilt_deg: self.tilt_deg,
                    orbit_center: self.orbit_center,
                    lock_25d: self.lock_25d,
                });
                self.moved_in_2d = false;
                self.view_mode = EarthViewMode::Mode2D;
                self.lat_deg = self.lat_deg.clamp(-85.05112878, 85.05112878);
                self.tilt_deg = 0.0;
                self.heading_deg = 0.0;
                self.anti_clip_lift_m = 0.0;
            }
            (EarthViewMode::Mode2D, EarthViewMode::Mode3D) => {
                self.view_mode = EarthViewMode::Mode3D;
                if !self.moved_in_2d {
                    if let Some(snap) = self.saved_3d_snapshot.take() {
                        self.lat_deg = snap.lat_deg;
                        self.lon_deg = snap.lon_deg;
                        self.focus_ground_m = snap.focus_ground_m;
                        self.range_m = snap.range_m;
                        self.target_range_m = snap.target_range_m;
                        self.heading_deg = snap.heading_deg;
                        self.tilt_deg = snap.tilt_deg;
                        self.orbit_center = snap.orbit_center;
                        self.lock_25d = snap.lock_25d;
                    }
                } else {
                    self.saved_3d_snapshot = None;
                    self.orbit_center = None;
                    let max_r = self.effective_max_range_m();
                    self.range_m = self.range_m.clamp(self.min_range_m, max_r);
                    self.target_range_m = self.range_m;
                    self.tilt_deg = 0.0;
                    self.heading_deg = 0.0;
                    self.ground_needs_snap = true;
                }
                self.moved_in_2d = false;
                self.anti_clip_lift_m = 0.0;
            }
            _ => {}
        }
        self.mark_dirty();
    }

    /// Toggles between 3D and 2D modes using revertible snapshots and returns the new mode.
    pub fn toggle_view_mode(&mut self) -> EarthViewMode {
        let next = match self.view_mode {
            EarthViewMode::Mode3D => EarthViewMode::Mode2D,
            EarthViewMode::Mode2D => EarthViewMode::Mode3D,
        };
        self.set_view_mode(next);
        next
    }

}
