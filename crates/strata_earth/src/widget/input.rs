use std::rc::Rc;
use std::time::{Duration, Instant};

use strata::platform::{KeyCode, PlatformEvent};

use crate::events::{
    EarthCameraState, EarthKeyEvent, EarthModifiers, EarthMouseButton, EarthPointerEvent,
    EarthWheelEvent,
};

use super::{ActivePressCandidate, EarthView, CLICK_MAX_TRAVEL_PX};

impl EarthView {
    /// Registers a primary-button click listener. Fires strictly on mouse release when
    /// press-to-release pointer travel `<= 5.0 px`, so orbiting or panning never triggers false clicks.
    pub fn on_click(&self, handler: impl Fn(&EarthPointerEvent) + 'static) {
        self.listeners.borrow_mut().on_click = Some(Rc::new(handler));
    }

    pub fn with_on_click(self, handler: impl Fn(&EarthPointerEvent) + 'static) -> Self {
        self.on_click(handler);
        self
    }

    /// Registers a primary-button double-click listener.
    pub fn on_double_click(&self, handler: impl Fn(&EarthPointerEvent) + 'static) {
        self.listeners.borrow_mut().on_double_click = Some(Rc::new(handler));
    }

    pub fn with_on_double_click(self, handler: impl Fn(&EarthPointerEvent) + 'static) -> Self {
        self.on_double_click(handler);
        self
    }

    /// Registers a secondary-button (right-click) listener (`<= 5.0 px` travel).
    pub fn on_context_menu(&self, handler: impl Fn(&EarthPointerEvent) + 'static) {
        self.listeners.borrow_mut().on_context_menu = Some(Rc::new(handler));
    }

    pub fn with_on_context_menu(self, handler: impl Fn(&EarthPointerEvent) + 'static) -> Self {
        self.on_context_menu(handler);
        self
    }

    pub fn on_pointer_down(&self, handler: impl Fn(&EarthPointerEvent) + 'static) {
        self.listeners.borrow_mut().on_pointer_down = Some(Rc::new(handler));
    }

    pub fn with_on_pointer_down(self, handler: impl Fn(&EarthPointerEvent) + 'static) -> Self {
        self.on_pointer_down(handler);
        self
    }

    pub fn on_pointer_move(&self, handler: impl Fn(&EarthPointerEvent) + 'static) {
        self.listeners.borrow_mut().on_pointer_move = Some(Rc::new(handler));
    }

    pub fn with_on_pointer_move(self, handler: impl Fn(&EarthPointerEvent) + 'static) -> Self {
        self.on_pointer_move(handler);
        self
    }

    pub fn on_pointer_up(&self, handler: impl Fn(&EarthPointerEvent) + 'static) {
        self.listeners.borrow_mut().on_pointer_up = Some(Rc::new(handler));
    }

    pub fn with_on_pointer_up(self, handler: impl Fn(&EarthPointerEvent) + 'static) -> Self {
        self.on_pointer_up(handler);
        self
    }

    pub fn on_wheel(&self, handler: impl Fn(&EarthWheelEvent) + 'static) {
        self.listeners.borrow_mut().on_wheel = Some(Rc::new(handler));
    }

    pub fn with_on_wheel(self, handler: impl Fn(&EarthWheelEvent) + 'static) -> Self {
        self.on_wheel(handler);
        self
    }

    pub fn on_key_down(&self, handler: impl Fn(&EarthKeyEvent) + 'static) {
        self.listeners.borrow_mut().on_key_down = Some(Rc::new(handler));
    }

    pub fn with_on_key_down(self, handler: impl Fn(&EarthKeyEvent) + 'static) -> Self {
        self.on_key_down(handler);
        self
    }

    pub fn on_key_up(&self, handler: impl Fn(&EarthKeyEvent) + 'static) {
        self.listeners.borrow_mut().on_key_up = Some(Rc::new(handler));
    }

    pub fn with_on_key_up(self, handler: impl Fn(&EarthKeyEvent) + 'static) -> Self {
        self.on_key_up(handler);
        self
    }

    pub fn on_camera_change(&self, handler: impl Fn(&EarthCameraState) + 'static) {
        self.listeners.borrow_mut().on_camera_change = Some(Rc::new(handler));
    }

    pub fn with_on_camera_change(self, handler: impl Fn(&EarthCameraState) + 'static) -> Self {
        self.on_camera_change(handler);
        self
    }

    /// Forwards a window-level [`PlatformEvent`] (such as `KeyDown`, `KeyUp`, or `WindowFocused(false)`)
    /// into [`EarthView`]'s external key listeners and live modifier tracker when no text input is focused.
    ///
    /// Automatically deduplicates against DOM `onkeydown`/`onkeyup` and synthesizes clean `on_key_up`
    /// releases for any held keys if the window loses focus (`WindowFocused(false)`).
    pub fn dispatch_platform_event(&self, event: &PlatformEvent) {
        match event {
            PlatformEvent::KeyDown { key, modifiers } => {
                let now = Instant::now();
                let mods = EarthModifiers::from_platform(*modifiers);
                let (skip_dup, repeat) = {
                    let mut st = self.state.borrow_mut();
                    st.live_modifiers = mods;
                    if *key == KeyCode::Unknown {
                        (false, false)
                    } else {
                        match st.held_keys.get(key).copied() {
                            Some(prev) if now.duration_since(prev) < Duration::from_millis(8) => {
                                (true, false)
                            }
                            Some(_) => {
                                st.held_keys.insert(*key, now);
                                (false, true)
                            }
                            None => {
                                st.held_keys.insert(*key, now);
                                (false, false)
                            }
                        }
                    }
                };
                if !skip_dup {
                    let cb = self.listeners.borrow().on_key_down.clone();
                    if let Some(cb) = cb {
                        let ev = EarthKeyEvent::new(*key, format!("{key:?}"), mods, repeat);
                        cb(&ev);
                    }
                }
            }
            PlatformEvent::KeyUp { key, modifiers } => {
                let mods = EarthModifiers::from_platform(*modifiers);
                let was_held = {
                    let mut st = self.state.borrow_mut();
                    st.live_modifiers = mods;
                    if *key == KeyCode::Unknown {
                        true
                    } else {
                        st.held_keys.remove(key).is_some()
                    }
                };
                if was_held {
                    let cb = self.listeners.borrow().on_key_up.clone();
                    if let Some(cb) = cb {
                        let ev = EarthKeyEvent::new(*key, format!("{key:?}"), mods, false);
                        cb(&ev);
                    }
                }
            }
            PlatformEvent::WindowFocused(false) => {
                let released: Vec<KeyCode> = {
                    let mut st = self.state.borrow_mut();
                    st.live_modifiers = EarthModifiers::default();
                    st.held_keys.drain().map(|(k, _)| k).collect()
                };
                if !released.is_empty() {
                    let cb = self.listeners.borrow().on_key_up.clone();
                    if let Some(cb) = cb {
                        for key in released {
                            let ev = EarthKeyEvent::new(
                                key,
                                format!("{key:?}"),
                                EarthModifiers::default(),
                                false,
                            );
                            cb(&ev);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    pub(super) fn emit_camera_change_if_needed(&self) {
        let cb = self.listeners.borrow().on_camera_change.clone();
        let Some(cb) = cb else {
            return;
        };
        let state_opt = {
            let mut st = self.state.borrow_mut();
            let cur = st.camera_state();
            if st.last_emitted_cam == Some(cur) {
                None
            } else {
                st.last_emitted_cam = Some(cur);
                Some(cur)
            }
        };
        if let Some(cam) = state_opt {
            cb(&cam);
        }
    }

    /// Dispatches a component-local pointer press (`(x, y)` in logical viewport pixels) through
    /// [`Self::on_pointer_down`], click-travel tracking, and built-in camera pan/orbit controls.
    pub fn dispatch_pointer_down(
        &self,
        button: EarthMouseButton,
        x: f64,
        y: f64,
        dom_mods: EarthModifiers,
    ) {
        let (vw, vh, dx, dy, mods) = {
            let mut st = self.state.borrow_mut();
            let (dx, dy) = st
                .last_cursor_px
                .map(|(lx, ly)| (x - lx, y - ly))
                .unwrap_or((0.0, 0.0));
            st.last_cursor_px = Some((x, y));
            let mods = st.live_modifiers.merge(dom_mods);
            st.press_candidate = Some(ActivePressCandidate {
                button,
                start_x: x,
                start_y: y,
                max_travel_px: 0.0,
                camera_active: false,
            });
            (st.orbit.viewport_w, st.orbit.viewport_h, dx, dy, mods)
        };

        let ptr_ev = EarthPointerEvent::new(x, y, dx, dy, vw, vh, button, mods);
        let cb_down = self.listeners.borrow().on_pointer_down.clone();
        if let Some(cb) = cb_down {
            cb(&ptr_ev);
        }

        if !ptr_ev.is_default_camera_prevented() {
            let cam_changed = {
                let mut st = self.state.borrow_mut();
                let allowed = match button {
                    EarthMouseButton::Left => st.controls.pan_enabled,
                    EarthMouseButton::Middle | EarthMouseButton::Right => st.controls.orbit_enabled,
                    EarthMouseButton::Other(_) => false,
                };
                if allowed {
                    let btn_idx = button.controller_button_index();
                    if st.orbit.handle_mouse_down(btn_idx, x, y) {
                        st.sync_camera();
                        if let Some(ref mut cand) = st.press_candidate {
                            cand.camera_active = true;
                        }
                        if !st.is_grabbing.untracked_get() {
                            st.is_grabbing.set(true);
                        }
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            };
            if cam_changed {
                self.emit_camera_change_if_needed();
            }
        }
    }

    /// Dispatches a component-local pointer move (`(x, y)` in logical viewport pixels) through
    /// [`Self::on_pointer_move`], click-travel tracking, and built-in camera drag controls.
    pub fn dispatch_pointer_move(&self, x: f64, y: f64, dom_mods: EarthModifiers) {
        let (vw, vh, dx, dy, button, mods) = {
            let mut st = self.state.borrow_mut();
            let (dx, dy) = st
                .last_cursor_px
                .map(|(lx, ly)| (x - lx, y - ly))
                .unwrap_or((0.0, 0.0));
            st.last_cursor_px = Some((x, y));
            let mut set_grabbing = false;
            let btn = if let Some(ref mut cand) = st.press_candidate {
                let dist = (x - cand.start_x).hypot(y - cand.start_y);
                cand.max_travel_px = cand.max_travel_px.max(dist);
                if cand.camera_active && cand.max_travel_px > CLICK_MAX_TRAVEL_PX {
                    set_grabbing = true;
                }
                cand.button
            } else {
                EarthMouseButton::Left
            };
            if set_grabbing && !st.is_grabbing.untracked_get() {
                st.is_grabbing.set(true);
            }
            (
                st.orbit.viewport_w,
                st.orbit.viewport_h,
                dx,
                dy,
                btn,
                st.live_modifiers.merge(dom_mods),
            )
        };

        let ptr_ev = EarthPointerEvent::new(x, y, dx, dy, vw, vh, button, mods);
        let cb_move = self.listeners.borrow().on_pointer_move.clone();
        if let Some(cb) = cb_move {
            cb(&ptr_ev);
        }

        if !ptr_ev.is_default_camera_prevented() {
            let cam_changed = {
                let mut st = self.state.borrow_mut();
                if st.orbit.handle_mouse_move(x, y) {
                    st.sync_camera_throttled();
                    true
                } else {
                    false
                }
            };
            if cam_changed {
                self.emit_camera_change_if_needed();
            }
        }
    }

    /// Dispatches a component-local pointer release (`(x, y)` in logical viewport pixels) through
    /// camera release momentum, [`Self::on_pointer_up`], and travel-discriminated [`Self::on_click`],
    /// [`Self::on_double_click`], and [`Self::on_context_menu`].
    pub fn dispatch_pointer_up(
        &self,
        button: EarthMouseButton,
        x: f64,
        y: f64,
        dom_mods: EarthModifiers,
    ) {
        let now = Instant::now();
        let (vw, vh, dx, dy, mods, is_clean_click, is_double_click, dbl_zoom_enabled, cam_changed) = {
            let mut st = self.state.borrow_mut();
            let (dx, dy) = st
                .last_cursor_px
                .map(|(lx, ly)| (x - lx, y - ly))
                .unwrap_or((0.0, 0.0));
            st.last_cursor_px = Some((x, y));
            let mods = st.live_modifiers.merge(dom_mods);

            let btn_idx = button.controller_button_index();
            let cam_changed = if st.orbit.handle_mouse_up(btn_idx) {
                st.sync_camera();
                true
            } else {
                false
            };
            if st.is_grabbing.untracked_get() {
                st.is_grabbing.set(false);
            }

            let mut clean_click = false;
            if let Some(cand) = st.press_candidate.take() {
                let end_dist = (x - cand.start_x).hypot(y - cand.start_y);
                let travel = cand.max_travel_px.max(end_dist);
                if cand.button == button && travel <= CLICK_MAX_TRAVEL_PX {
                    clean_click = true;
                }
            }

            let mut dbl_click = false;
            if clean_click && button == EarthMouseButton::Left {
                if let Some((prev_t, px, py)) = st.last_left_click {
                    if now.duration_since(prev_t) <= Duration::from_millis(350)
                        && (x - px).hypot(y - py) <= 12.0
                    {
                        dbl_click = true;
                        st.last_left_click = None;
                    } else {
                        st.last_left_click = Some((now, x, y));
                    }
                } else {
                    st.last_left_click = Some((now, x, y));
                }
            }

            (
                st.orbit.viewport_w,
                st.orbit.viewport_h,
                dx,
                dy,
                mods,
                clean_click,
                dbl_click,
                st.controls.double_click_zoom_enabled && st.controls.zoom_enabled,
                cam_changed,
            )
        };

        if cam_changed {
            self.emit_camera_change_if_needed();
        }

        let ptr_ev = EarthPointerEvent::new(x, y, dx, dy, vw, vh, button, mods);
        let cb_up = self.listeners.borrow().on_pointer_up.clone();
        if let Some(cb) = cb_up {
            cb(&ptr_ev);
        }

        if is_clean_click {
            match button {
                EarthMouseButton::Left => {
                    let click_ev = EarthPointerEvent::new(x, y, 0.0, 0.0, vw, vh, button, mods);
                    let cb_click = self.listeners.borrow().on_click.clone();
                    if let Some(cb) = cb_click {
                        cb(&click_ev);
                    }
                    if is_double_click {
                        let dbl_ev = EarthPointerEvent::new(x, y, 0.0, 0.0, vw, vh, button, mods);
                        let cb_dbl = self.listeners.borrow().on_double_click.clone();
                        if let Some(cb) = cb_dbl {
                            cb(&dbl_ev);
                        }
                        if dbl_zoom_enabled
                            && !click_ev.is_default_camera_prevented()
                            && !dbl_ev.is_default_camera_prevented()
                        {
                            self.zoom_at_screen_px(-std::f64::consts::LN_2, x, y);
                        }
                    }
                }
                EarthMouseButton::Right => {
                    let cb_ctx = self.listeners.borrow().on_context_menu.clone();
                    if let Some(cb) = cb_ctx {
                        let ctx_ev = EarthPointerEvent::new(x, y, 0.0, 0.0, vw, vh, button, mods);
                        cb(&ctx_ev);
                    }
                }
                _ => {}
            }
        }
    }

    /// Dispatches a component-local scroll-wheel tick through [`Self::on_wheel`] and built-in zoom.
    pub fn dispatch_wheel(
        &self,
        delta_x: f64,
        delta_y: f64,
        x: f64,
        y: f64,
        dom_mods: EarthModifiers,
    ) {
        let (vw, vh, mods, zoom_enabled) = {
            let st = self.state.borrow();
            (
                st.orbit.viewport_w,
                st.orbit.viewport_h,
                st.live_modifiers.merge(dom_mods),
                st.controls.zoom_enabled,
            )
        };

        let wheel_ev = EarthWheelEvent::new(x, y, delta_x, delta_y, vw, vh, mods);
        let cb_wheel = self.listeners.borrow().on_wheel.clone();
        if let Some(cb) = cb_wheel {
            cb(&wheel_ev);
        }

        if zoom_enabled && !wheel_ev.is_default_camera_prevented() {
            {
                let mut st = self.state.borrow_mut();
                st.orbit.handle_scroll(delta_y, x, y);
                st.sync_camera_throttled();
            }
            self.emit_camera_change_if_needed();
        }
    }
}
