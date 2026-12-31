//! Embeddable Strata `<EarthView>` UI component built on [`EarthViewport`], [`EarthWorld`],
//! [`EarthOrbitController`], and first-class external interaction events.


use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Instant;

use strata::platform::KeyCode;
use strata::prelude::*;

use crate::controller::EarthOrbitController;
use crate::events::{
    EarthCameraState, EarthControlsConfig, EarthKeyEvent, EarthModifiers, EarthMouseButton,
    EarthPointerEvent, EarthWheelEvent,
};
use crate::labels::{EarthMapLabel, EarthScreenProjector, LiveMapLabelStore, ProjectedEarthLabel};
use crate::scene::EarthInput;
use crate::worker::EarthViewport;

mod api;
mod input;
mod render;
mod state;
#[cfg(test)]
mod tests;

/// Maximum pointer excursion (in logical pixels) between press and release still classified as a click.
pub const CLICK_MAX_TRAVEL_PX: f64 = 5.0;

#[derive(Debug, Clone, Copy)]
struct ActivePressCandidate {
    button: EarthMouseButton,
    start_x: f64,
    start_y: f64,
    max_travel_px: f64,
    camera_active: bool,
}

#[derive(Default)]
struct EarthEventListeners {
    on_click: Option<Rc<dyn Fn(&EarthPointerEvent)>>,
    on_double_click: Option<Rc<dyn Fn(&EarthPointerEvent)>>,
    on_context_menu: Option<Rc<dyn Fn(&EarthPointerEvent)>>,
    on_pointer_down: Option<Rc<dyn Fn(&EarthPointerEvent)>>,
    on_pointer_move: Option<Rc<dyn Fn(&EarthPointerEvent)>>,
    on_pointer_up: Option<Rc<dyn Fn(&EarthPointerEvent)>>,
    on_wheel: Option<Rc<dyn Fn(&EarthWheelEvent)>>,
    on_key_down: Option<Rc<dyn Fn(&EarthKeyEvent)>>,
    on_key_up: Option<Rc<dyn Fn(&EarthKeyEvent)>>,
    on_camera_change: Option<Rc<dyn Fn(&EarthCameraState)>>,
}

/// Context provided to UI [`EarthOverlayPlugin`] components rendered inside [`EarthView`].
pub struct EarthOverlayContext<'a> {
    pub input: &'a EarthInput,
    pub viewport_width: f32,
    pub viewport_height: f32,
    pub altitude_m: f64,
    pub focus_lat_deg: f64,
    pub focus_lon_deg: f64,
    projector: EarthScreenProjector,
}

impl<'a> EarthOverlayContext<'a> {
    /// Projects `(lat_deg, lon_deg, elevation_m)` into viewport pixel coordinates `(x, y)`.
    /// Returns `None` if occluded behind the Earth horizon or outside clip bounds.
    pub fn project_geodetic(
        &self,
        lat_deg: f64,
        lon_deg: f64,
        elevation_m: f64,
    ) -> Option<(f32, f32)> {
        self.projector.project_point(lat_deg, lon_deg, elevation_m)
    }
}

/// Custom UI/2D overlay plugin attached directly to [`EarthView`].
pub trait EarthOverlayPlugin: 'static {
    /// Stable identifier for toggling or replacing this overlay plugin.
    fn id(&self) -> &'static str;

    fn is_enabled(&self) -> bool {
        true
    }

    fn set_enabled(&mut self, _enabled: bool) {}

    /// Builds a declarative Strata [`View`] overlay positioned over the globe viewport.
    fn render(&self, ctx: &EarthOverlayContext<'_>) -> Option<View>;
}

/// Mutable backing state for an embedded [`EarthView`] component.
pub struct EarthViewState {
    pub viewport: EarthViewport,
    pub orbit: EarthOrbitController,
    pub controls: EarthControlsConfig,
    pub builtin_labels: Vec<EarthMapLabel>,
    pub live_labels: LiveMapLabelStore,
    pub is_grabbing: Signal<bool>,
    pub ui_rev: Signal<u64>,
    overlay_plugins: Vec<Box<dyn EarthOverlayPlugin>>,
    overlay_plugin_rev: u64,
    cached_labels: Vec<ProjectedEarthLabel>,
    cached_nearby_sector: Option<((i32, i32), u64, Vec<EarthMapLabel>)>,
    last_label_sig: u64,
    last_label_refresh: Instant,
    last_labels_enabled: bool,
    last_camera_sync: Option<Instant>,
    camera_sync_pending: bool,
    tile_ready: Arc<AtomicBool>,
    label_ready: Arc<AtomicBool>,
    uncapped: bool,
    last_cursor_px: Option<(f64, f64)>,
    press_candidate: Option<ActivePressCandidate>,
    last_left_click: Option<(Instant, f64, f64)>,
    live_modifiers: EarthModifiers,
    held_keys: HashMap<KeyCode, Instant>,
    last_emitted_cam: Option<EarthCameraState>,
    pending_host_location:
        Arc<std::sync::Mutex<Option<(strata_device::GeolocationInfo, Option<f64>, bool)>>>,
    last_host_location: Option<strata_device::GeolocationInfo>,
}

/// Shareable, cloneable handle to an interactive embeddable Strata Earth component.
#[derive(Clone)]
pub struct EarthView {
    state: Rc<RefCell<EarthViewState>>,
    listeners: Rc<RefCell<EarthEventListeners>>,
}
