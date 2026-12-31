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

use strata_render::camera64::DVec3;

use crate::controller::{
    altitude_for_zoom_2d, zoom_2d_for_altitude, DEFAULT_FOV_Y_DEG, FULL_25D_PITCH_TAPER_START_M,
    FULL_3D_PITCH_CUTOFF_M, FULL_3D_ROLL_SETTLE_DELAY_S, GLOBAL_OVERVIEW_RANGE_M,
    GROUND_CLEARANCE_M, LOCAL_TRANSITION_RANGE_M, MAX_RANGE_M, MIN_RANGE_M,
};
use crate::geodesy::{
    clamp_latitude, ecef_to_geodetic, geodetic_delta_enu_m, geodetic_distance_m, geodetic_to_ecef,
    offset_geodetic_enu_m, raycast_ellipsoid, screen_to_ray_for_morph, screen_to_ray_with_up,
    stabilized_surface_morph, wgs84, wrap_longitude, EarthCamera, Geodetic, LocalFrame,
    TileProjection,
};
use crate::scene::EarthViewMode;
use crate::scene_graph::EntityId;

/// Default upper range cap when 2.5D lock is enabled (`40 km`, keeping tilt unrestricted and
/// preventing accidental escape into orbital 3D).
pub const DEFAULT_LOCK_25D_MAX_RANGE_M: f64 = FULL_25D_PITCH_TAPER_START_M;

const DRAG_VEL_WINDOW: Duration = Duration::from_millis(90);

/// High-level active camera regime.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CameraMode {
    /// Top-down canonical flat 2D map.
    Mode2D,
    /// Tilted local tangent-plane 2.5D view.
    Mode25D,
    /// Curved full-globe 3D orbital view.
    Full3D,
}

/// Feature-independent mouse button enum for [`EarthCameraController`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum CameraMouseButton {
    #[default]
    Left,
    Middle,
    Right,
    Other(u16),
}

impl CameraMouseButton {
    #[inline]
    pub const fn from_index(idx: u32) -> Self {
        match idx {
            0 => Self::Left,
            1 => Self::Middle,
            2 => Self::Right,
            other => Self::Other(other as u16),
        }
    }
}

/// Active keyboard modifiers accompanying pointer, wheel, and keyboard actions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct CameraModifiers {
    pub shift: bool,
    pub ctrl: bool,
    pub alt: bool,
    pub meta: bool,
}

/// Feature-independent key identifiers for keyboard camera navigation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CameraKey {
    W,
    A,
    S,
    D,
    Q,
    E,
    R,
    Up,
    Down,
    Left,
    Right,
    Plus,
    Minus,
    Digit2,
    Digit3,
    Escape,
    Home,
    Custom(u32),
}

/// Action triggered by a pointer drag gesture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CameraMouseAction {
    None,
    Pan,
    Orbit,
    ZoomDrag,
}

/// Custom mouse button + modifier binding rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CameraMouseBinding {
    pub button: CameraMouseButton,
    pub modifiers: CameraModifiers,
    pub action: CameraMouseAction,
}

/// Configurable mouse, wheel, and keyboard bindings for [`EarthCameraController`].
#[derive(Debug, Clone, PartialEq)]
pub struct CameraBindings {
    pub pan_enabled: bool,
    pub orbit_enabled: bool,
    pub zoom_enabled: bool,
    pub keyboard_enabled: bool,
    pub primary_pan_button: CameraMouseButton,
    pub orbit_buttons: Vec<CameraMouseButton>,
    /// When `true` (default), Shift + primary pan button also initiates polar pivot orbit.
    pub shift_left_orbits: bool,
    /// Optional high-priority custom button + modifier overrides evaluated before defaults.
    pub mouse_bindings: Vec<CameraMouseBinding>,
    pub pan_forward: CameraKey,
    pub pan_backward: CameraKey,
    pub pan_left: CameraKey,
    pub pan_right: CameraKey,
    pub orbit_left: CameraKey,
    pub orbit_right: CameraKey,
    pub zoom_in: CameraKey,
    pub zoom_out: CameraKey,
    pub reset_pitch_key: CameraKey,
    pub orbit_heading_deg_per_px: f64,
    pub orbit_tilt_deg_per_px: f64,
    pub zoom_sensitivity_3d: f64,
    pub zoom_sensitivity_2d: f64,
    pub invert_zoom: bool,
    pub invert_orbit_y: bool,
    /// Release flick inertia (active drag ALWAYS has zero damping lag).
    pub enable_momentum: bool,
    /// Keyboard pan speed as fraction of current ground span per second.
    pub key_pan_span_per_s: f64,
    pub key_orbit_deg_per_s: f64,
    pub key_zoom_ln_per_s: f64,
}

impl Default for CameraBindings {
    fn default() -> Self {
        Self {
            pan_enabled: true,
            orbit_enabled: true,
            zoom_enabled: true,
            keyboard_enabled: true,
            primary_pan_button: CameraMouseButton::Left,
            orbit_buttons: vec![CameraMouseButton::Right, CameraMouseButton::Middle],
            shift_left_orbits: true,
            mouse_bindings: Vec::new(),
            pan_forward: CameraKey::W,
            pan_backward: CameraKey::S,
            pan_left: CameraKey::A,
            pan_right: CameraKey::D,
            orbit_left: CameraKey::Q,
            orbit_right: CameraKey::E,
            zoom_in: CameraKey::Plus,
            zoom_out: CameraKey::Minus,
            reset_pitch_key: CameraKey::R,
            orbit_heading_deg_per_px: 0.28,
            orbit_tilt_deg_per_px: 0.24,
            zoom_sensitivity_3d: 0.18,
            zoom_sensitivity_2d: 0.36,
            invert_zoom: false,
            invert_orbit_y: false,
            enable_momentum: true,
            key_pan_span_per_s: 0.65,
            key_orbit_deg_per_s: 60.0,
            key_zoom_ln_per_s: 1.8,
        }
    }
}

impl CameraBindings {
    pub fn resolve_mouse_action(
        &self,
        button: CameraMouseButton,
        modifiers: CameraModifiers,
    ) -> CameraMouseAction {
        for rule in &self.mouse_bindings {
            if rule.button == button && rule.modifiers == modifiers {
                return rule.action;
            }
        }
        if self.orbit_enabled {
            if self.orbit_buttons.contains(&button)
                || (self.shift_left_orbits && button == self.primary_pan_button && modifiers.shift)
            {
                return CameraMouseAction::Orbit;
            }
        }
        if self.pan_enabled && button == self.primary_pan_button {
            return CameraMouseAction::Pan;
        }
        CameraMouseAction::None
    }
}

/// Active locked orbit center for [`EarthCameraController::focus_static`] and [`EarthCameraController::focus_target`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum OrbitCenter {
    /// Fixed geodetic point locked as the orbit pivot.
    Static(Geodetic),
    /// Dynamic scene entity whose live world position is tracked every frame.
    Entity(EntityId),
}

/// Revertible camera pose and orbit-center snapshot captured when transitioning `3D -> 2D`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraViewSnapshot {
    pub lat_deg: f64,
    pub lon_deg: f64,
    pub focus_ground_m: f64,
    pub range_m: f64,
    pub target_range_m: f64,
    pub heading_deg: f64,
    pub tilt_deg: f64,
    pub orbit_center: Option<OrbitCenter>,
    pub lock_25d: bool,
}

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
    fn mark_dirty(&mut self) {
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

    fn note_2d_movement(&mut self) {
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
    fn compute_effective_floor_range_m(&self, _ground_sampler: &dyn Fn(f64, f64) -> f64) -> f64 {
        if self.view_mode == EarthViewMode::Mode2D {
            return self.min_range_m;
        }
        let cos_t = self.tilt_deg.to_radians().cos().max(0.10);
        let clearance_range = self.ground_clearance_m / cos_t;
        self.min_range_m.max(clearance_range)
    }

    fn apply_cursor_zoom_anchor(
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

    /// Advances flight animations, dynamic entity target tracking, keyboard navigation,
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
                    changed = true;
                    motion_active = true;
                }
            }
        }

        // 2. Smooth terrain-aware `fly_to` animation
        if let Some(mut fl) = self.active_flight {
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
            changed = true;
            motion_active = true;
        }

        // 3. Held keyboard continuous controls
        if self.bindings.keyboard_enabled && !self.held_keys.is_empty() {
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
                changed = true;
                motion_active = true;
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
                    changed = true;
                    motion_active = true;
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
                    let floor_r = self.compute_effective_floor_range_m(&ground_sampler);
                    let max_r = self.effective_max_range_m();
                    let next_r = (self.target_range_m * d_ln.exp()).clamp(floor_r, max_r);
                    if (next_r - self.target_range_m).abs() > 1e-6 {
                        self.target_range_m = next_r;
                        changed = true;
                        motion_active = true;
                    }
                }
            }
        }

        // 4. Passive focus ground height settling (only when not locked to a static/entity height)
        if self.orbit_center.is_none() && self.active_flight.is_none() {
            let sampled_ground = if is_2d {
                0.0
            } else {
                ground_sampler(self.lat_deg, self.lon_deg).max(0.0)
            };
            if self.ground_needs_snap {
                if (sampled_ground - self.focus_ground_m).abs() > 0.05 {
                    self.focus_ground_m = sampled_ground;
                    changed = true;
                }
                if sampled_ground > 0.0 || is_2d {
                    self.ground_needs_snap = false;
                }
            } else if (sampled_ground - self.focus_ground_m).abs() > 0.05 {
                let alpha = 1.0 - (-12.0 * dt).exp();
                self.focus_ground_m += (sampled_ground - self.focus_ground_m) * alpha;
                changed = true;
            } else {
                self.focus_ground_m = sampled_ground;
            }
        }

        // 5. Release momentum damping (STRICTLY when not dragging — zero active-drag lag)
        if self.active_action == CameraMouseAction::None && self.bindings.enable_momentum {
            let decay = (-3.2 * dt).exp();
            if self.pan_vel_enu_m_s.0.hypot(self.pan_vel_enu_m_s.1) > (self.range_m * 1e-4).max(0.05)
            {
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
                changed = true;
                motion_active = true;
            } else {
                self.pan_vel_enu_m_s = (0.0, 0.0);
            }

            if !is_2d
                && (self.orbit_vel_deg_s.0.abs() > 0.05 || self.orbit_vel_deg_s.1.abs() > 0.05)
            {
                let max_t = self.max_tilt_for_range(self.range_m);
                self.heading_deg = normalize_deg(self.heading_deg + self.orbit_vel_deg_s.0 * dt);
                self.tilt_deg = (self.tilt_deg + self.orbit_vel_deg_s.1 * dt).clamp(0.0, max_t);
                self.orbit_vel_deg_s.0 *= decay;
                self.orbit_vel_deg_s.1 *= decay;
                changed = true;
                motion_active = true;
            } else {
                self.orbit_vel_deg_s = (0.0, 0.0);
            }
        }

        // 6. Smooth log-range zoom easing with strict ground-floor clamp
        let floor_range = self.compute_effective_floor_range_m(&ground_sampler);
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
            changed = true;
            motion_active = true;
        } else {
            if (self.range_m - self.target_range_m).abs() > 1e-6 {
                self.range_m = self.target_range_m;
                changed = true;
                motion_active = true;
            }
            self.zoom_cursor_px = None;
        }

        // 7. Smooth 2.5D -> Full 3D pitch taper & idle roll zeroing
        if !is_2d {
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
            let interacting = self.is_dragging() || motion_active;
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
            let required_lift = self.probe_near_plane_anti_clip_lift_m(&ground_sampler);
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
        } else {
            self.anti_clip_lift_m = 0.0;
        }

        if changed {
            self.mark_dirty();
        }
        changed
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
    fn ground_focus_weight(&self) -> f64 {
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

    fn raw_camera_and_up(&self) -> (EarthCamera, Option<[f64; 3]>) {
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

    fn record_sample(&mut self, now: Instant, dx: f64, dy: f64) {
        self.drag_samples.push_back(DragSample { t: now, dx, dy });
        while self
            .drag_samples
            .front()
            .is_some_and(|s| now.saturating_duration_since(s.t) > DRAG_VEL_WINDOW)
        {
            self.drag_samples.pop_front();
        }
    }

    fn commit_release_momentum(&mut self, action: CameraMouseAction, now: Instant) {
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

#[inline]
fn smoothstep01(u: f64) -> f64 {
    let t = u.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn smootherstep01(u: f64) -> f64 {
    let t = u.clamp(0.0, 1.0);
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline]
fn normalize_deg(deg: f64) -> f64 {
    deg.rem_euclid(360.0)
}

#[inline]
fn shortest_angle_delta_deg(from_deg: f64, to_deg: f64) -> f64 {
    ((to_deg - from_deg) + 180.0).rem_euclid(360.0) - 180.0
}

#[inline]
fn normalize3(v: [f64; 3]) -> [f64; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if l > 1e-12 {
        [v[0] / l, v[1] / l, v[2] / l]
    } else {
        [0.0, 0.0, 1.0]
    }
}

#[inline]
fn lat_lon_to_unit(lat_deg: f64, lon_deg: f64) -> [f64; 3] {
    let (slat, clat) = lat_deg.clamp(-89.95, 89.95).to_radians().sin_cos();
    let (slon, clon) = lon_deg.to_radians().sin_cos();
    [clat * clon, clat * slon, slat]
}

#[inline]
fn unit_to_lat_lon(dir: [f64; 3]) -> (f64, f64) {
    let d = normalize3(dir);
    let lat = d[2].clamp(-1.0, 1.0).asin().to_degrees().clamp(-89.95, 89.95);
    let lon = wrap_longitude(d[1].atan2(d[0]).to_degrees());
    (lat, lon)
}

#[inline]
fn rotate_axis_angle(v: DVec3, axis: DVec3, angle_rad: f64) -> DVec3 {
    let len = axis.length();
    if len < 1e-12 || angle_rad.abs() < 1e-12 {
        return v;
    }
    let k = axis.scale(1.0 / len);
    let (s, c) = angle_rad.sin_cos();
    v.scale(c)
        .add(k.cross(v).scale(s))
        .add(k.scale(k.dot(v) * (1.0 - c)))
}
