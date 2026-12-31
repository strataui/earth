//! Native retained camera controller (`EarthCameraController`) integrated directly into
//! [`crate::EarthViewport`].
//!
//! Unifies 2D (top-down flat), 2.5D (tilted local tangent plane), and Full 3D (curved globe)
//! navigation with configurable mouse/keyboard bindings, automatic dirty/redraw signaling,
//! polar-coordinate pivot orbiting, exact local tangent-plane panning with grazing fallback,
//! cursor-anchored zoom with strict ground-floor clamping, terrain-aware `fly_to`, static and
//! dynamic-entity focus locking with optional 2.5D lock, revertible 3D <-> 2D view snapshots,
//! and 6-point near-plane footprint terrain anti-clip clearance.

use std::collections::{HashSet, VecDeque};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::geodesy::Geodetic;
use crate::scene::EarthViewMode;

mod bindings;
mod input;
mod math;
mod navigation;
mod step;

pub use bindings::{
    CameraBindings, CameraKey, CameraMode, CameraModifiers, CameraMouseAction, CameraMouseBinding,
    CameraMouseButton, CameraViewSnapshot, OrbitCenter, DEFAULT_LOCK_25D_MAX_RANGE_M,
};

const DRAG_VEL_WINDOW: Duration = Duration::from_millis(90);

#[derive(Debug, Clone, Copy)]
struct PivotOrbitAnchor {
    pivot_geo: Geodetic,
    /// Initial `eye - pivot` expressed in `LocalFrame::at(pivot_geo)`.
    eye_rel_enu_0: [f64; 3],
    start_heading_deg: f64,
    start_tilt_deg: f64,
    accum_dh_deg: f64,
    accum_dt_deg: f64,
    /// `true` when orbiting around the exact center (focus or locked orbit center).
    centered: bool,
}

#[derive(Debug, Clone, Copy)]
struct FlightAnimation {
    start_lat_deg: f64,
    start_lon_deg: f64,
    start_alt_m: f64,
    target_geo: Geodetic,
    start_dir: [f64; 3],
    target_dir: [f64; 3],
    central_angle_rad: f64,
    antipodal_axis: [f64; 3],
    start_range_m: f64,
    apex_range_m: f64,
    target_range_m: f64,
    start_heading_deg: f64,
    target_heading_deg: f64,
    start_tilt_deg: f64,
    target_tilt_deg: f64,
    duration_s: f64,
    elapsed_s: f64,
}

#[derive(Debug, Clone, Copy)]
struct DragSample {
    t: Instant,
    dx: f64,
    dy: f64,
}

/// Retained, mode-unified geospatial camera controller integrated natively with [`crate::EarthViewport`].
#[derive(Clone)]
pub struct EarthCameraController {
    pub lat_deg: f64,
    pub lon_deg: f64,
    pub focus_ground_m: f64,
    pub range_m: f64,
    pub target_range_m: f64,
    pub heading_deg: f64,
    pub tilt_deg: f64,
    pub fov_y_deg: f64,
    pub viewport_w: f64,
    pub viewport_h: f64,
    pub min_range_m: f64,
    pub max_range_m: f64,
    pub ground_clearance_m: f64,
    pub max_25d_range_m: f64,
    pub bindings: CameraBindings,

    view_mode: EarthViewMode,
    lock_25d: bool,
    orbit_center: Option<OrbitCenter>,
    /// True if an active lock should clear when the user left-drags to pan away.
    pub unlock_orbit_center_on_pan: bool,

    // Revertible 3D <-> 2D snapshot
    saved_3d_snapshot: Option<CameraViewSnapshot>,
    moved_in_2d: bool,

    // Terrain anti-clip vertical lift (lifts eye + focus cleanly without fighting tilt/pan!)
    anti_clip_lift_m: f64,

    // Active gesture state (zero lag during active drag)
    active_action: CameraMouseAction,
    last_pointer: Option<(f64, f64)>,
    pivot_anchor: Option<PivotOrbitAnchor>,
    zoom_cursor_px: Option<(f64, f64)>,
    drag_samples: VecDeque<DragSample>,
    pan_vel_enu_m_s: (f64, f64),
    orbit_vel_deg_s: (f64, f64),
    held_keys: HashSet<CameraKey>,
    active_flight: Option<FlightAnimation>,
    ground_needs_snap: bool,
    idle_in_full_3d_s: f64,
    last_middle_click: Option<(Instant, f64, f64)>,
    middle_press_origin: Option<(f64, f64)>,

    // Automatic dirty & redraw signaling
    dirty: bool,
    revision: u64,
    on_dirty: Option<Arc<dyn Fn() + Send + Sync>>,
}

impl std::fmt::Debug for EarthCameraController {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EarthCameraController")
            .field("lat_deg", &self.lat_deg)
            .field("lon_deg", &self.lon_deg)
            .field("range_m", &self.range_m)
            .field("heading_deg", &self.heading_deg)
            .field("tilt_deg", &self.tilt_deg)
            .field("view_mode", &self.view_mode)
            .field("lock_25d", &self.lock_25d)
            .field("orbit_center", &self.orbit_center)
            .field("dirty", &self.dirty)
            .field("revision", &self.revision)
            .finish()
    }
}

impl Default for EarthCameraController {
    fn default() -> Self {
        Self::new()
    }
}
