//! Interactive 3D globe, 2.5D terrain orbit, and 2D flat-map camera controller.
//!
//! Pure mathematical state machine with zero windowing or widget dependencies: feeds cleanly
//! from Strata component pointer/wheel events (or headless/benchmark drivers) and produces
//! [`EarthCamera`] + ECEF screen-up hints guaranteed to remain clear of terrain elevation.

use std::collections::VecDeque;
use std::time::Instant;

mod camera;
mod damping;
mod input;
mod math;
#[cfg(test)]
mod tests;

pub use math::{
    altitude_for_zoom_2d, zoom_2d_for_altitude, DEFAULT_FLY_TO_ALTITUDE_M, DEFAULT_FOV_Y_DEG,
    FULL_25D_PITCH_TAPER_START_M, FULL_3D_PITCH_CUTOFF_M, FULL_3D_ROLL_SETTLE_DELAY_S,
    GLOBAL_OVERVIEW_RANGE_M, GROUND_CLEARANCE_M, LOCAL_TRANSITION_RANGE_M, MAX_RANGE_M,
    MIN_RANGE_M,
};

/// Initiates a smooth three-stage global transit on `controller`: pulls back to a whole-world
/// overview, orbits/pans to `(lat_deg, lon_deg)`, and zooms in to `altitude_m` (defaulting to
/// [`DEFAULT_FLY_TO_ALTITUDE_M`] = `75 m`, converted to 2D zoom in 2D map mode).
pub fn fly_to(
    controller: &mut EarthOrbitController,
    lat_deg: f64,
    lon_deg: f64,
    altitude_m: Option<f64>,
) {
    controller.fly_to(lat_deg, lon_deg, altitude_m);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DragAction {
    PanOrArcball,
    OrbitTilt,
}

#[derive(Debug, Clone, Copy)]
struct DragVelSample {
    t: Instant,
    dx: f64,
    dy: f64,
}

#[derive(Debug, Clone, Copy)]
struct OrbitalTransit {
    start_lat_deg: f64,
    start_lon_deg: f64,
    target_lat_deg: f64,
    target_lon_deg: f64,
    start_dir: [f64; 3],
    target_dir: [f64; 3],
    central_angle_rad: f64,
    antipodal_axis: [f64; 3],
    start_range_m: f64,
    apex_range_m: f64,
    end_range_3d_m: f64,
    end_zoom_2d: f64,
    start_heading_deg: f64,
    start_tilt_deg: f64,
    ascent_s: f64,
    slew_start_s: f64,
    slew_s: f64,
    descent_start_s: f64,
    descent_s: f64,
    total_s: f64,
    elapsed_s: f64,
}

/// Interactive camera controller supporting 3D globe arcball, 2.5D close terrain orbit,
/// and 2D flat-map panning/zooming with smooth momentum damping and strict ground collision clamping.
#[derive(Debug, Clone)]
pub struct EarthOrbitController {
    pub lat_deg: f64,
    pub lon_deg: f64,
    pub focus_ground_m: f64,
    pub eye_dir: [f64; 3],
    pub up_dir: [f64; 3],
    pub range_m: f64,
    pub target_range_m: f64,
    pub heading_deg: f64,
    pub tilt_deg: f64,
    pub viewport_w: f64,
    pub viewport_h: f64,
    drag_action: Option<DragAction>,
    last_pointer: Option<(f64, f64)>,
    zoom_cursor_px: Option<(f64, f64)>,
    spin_axis: [f64; 3],
    spin_vel_rad_s: f64,
    /// Surface pan/orbit angular velocity in `(east_great_circle_deg_s, north_deg_s)`.
    pan_vel_gc_deg_s: (f64, f64),
    orbit_vel_deg_s: (f64, f64),
    drag_samples: VecDeque<DragVelSample>,
    drag_start_instant: Option<Instant>,
    carry_pan_vel: (f64, f64),
    carry_orbit_vel: (f64, f64),
    active_transit: Option<OrbitalTransit>,
    is_2d_hint: bool,
    ground_needs_snap: bool,
    idle_in_full_3d_s: f64,
    last_middle_click: Option<(Instant, f64, f64)>,
    middle_press_origin: Option<(f64, f64)>,
}

impl Default for EarthOrbitController {
    fn default() -> Self {
        let mut ctrl = Self {
            lat_deg: 26.0,
            lon_deg: 16.0,
            focus_ground_m: 0.0,
            eye_dir: [0.0; 3],
            up_dir: [0.0; 3],
            range_m: 13_500_000.0,
            target_range_m: 13_500_000.0,
            heading_deg: 0.0,
            tilt_deg: 0.0,
            viewport_w: 1440.0,
            viewport_h: 900.0,
            drag_action: None,
            last_pointer: None,
            zoom_cursor_px: None,
            spin_axis: [0.0, 0.0, 1.0],
            spin_vel_rad_s: 0.0,
            pan_vel_gc_deg_s: (0.0, 0.0),
            orbit_vel_deg_s: (0.0, 0.0),
            drag_samples: VecDeque::with_capacity(32),
            drag_start_instant: None,
            carry_pan_vel: (0.0, 0.0),
            carry_orbit_vel: (0.0, 0.0),
            active_transit: None,
            is_2d_hint: false,
            ground_needs_snap: true,
            idle_in_full_3d_s: 0.0,
            last_middle_click: None,
            middle_press_origin: None,
        };
        ctrl.sync_dirs_from_geo();
        ctrl
    }
}
