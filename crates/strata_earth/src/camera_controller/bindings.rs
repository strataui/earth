use crate::controller::FULL_25D_PITCH_TAPER_START_M;
use crate::geodesy::Geodetic;
use crate::scene_graph::EntityId;

/// Default upper range cap when 2.5D lock is enabled (`40 km`, keeping tilt unrestricted and
/// preventing accidental escape into orbital 3D).
pub const DEFAULT_LOCK_25D_MAX_RANGE_M: f64 = FULL_25D_PITCH_TAPER_START_M;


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
