use std::time::{Duration, Instant};

use strata::platform::KeyCode;
use strata::prelude::*;
use strata::render::scene3d::Canvas3D;

use crate::events::{parse_dom_key_to_keycode, EarthKeyEvent, EarthModifiers, EarthMouseButton};
use crate::labels::{EarthLabelIcon, EarthLabelKind, ProjectedEarthLabel};

use super::EarthView;

impl EarthView {
    /// Returns a self-contained Strata [`View`] (`w-full h-full overflow-hidden`) binding all
    /// pointer drag, right/middle orbit, scroll wheel, click discrimination, keyboard hooks,
    /// pointer capture, and reactive cursor states directly via Strata's component APIs.
    pub fn view(&self) -> View {
        let (retained, grabbing, labels, plugin_overlays, uncapped) = {
            let st = self.state.borrow();
            let grabbing = st.is_grabbing.get();
            let _ = st.ui_rev.get();
            (
                st.viewport.retained_scene(),
                grabbing,
                st.cached_labels.clone(),
                st.compute_plugin_overlay_nodes(),
                st.uncapped,
            )
        };

        let canvas = self.build_canvas(retained, grabbing, uncapped);
        let label_nodes: Vec<strata_dom::NodeBlueprint> = labels
            .iter()
            .map(|lbl| render_earth_label(lbl).into_node_blueprint())
            .collect();
        let labels_fragment = strata_dom::NodeBlueprint::fragment(label_nodes);
        let plugins_fragment = strata_dom::NodeBlueprint::fragment(plugin_overlays);
        let self_key_down = self.clone();
        let self_key_up = self.clone();

        rsx! {
            <div
                tabindex="0"
                class="relative w-full h-full bg-black overflow-hidden outline-none"
                onkeydown={move |ev: strata_dom::Event| {
                    self_key_down.handle_dom_key_down(&ev);
                }}
                onkeyup={move |ev: strata_dom::Event| {
                    self_key_up.handle_dom_key_up(&ev);
                }}
            >
                {canvas}
                <div class="absolute inset-0 z-10 pointer-events-none overflow-hidden">
                    {labels_fragment}
                    {plugins_fragment}
                </div>
            </div>
        }
    }

    fn build_canvas(
        &self,
        retained: strata_render::scene3d::RetainedScene3D,
        grabbing: bool,
        uncapped: bool,
    ) -> View {
        let cursor_cls = if grabbing {
            "absolute inset-0 w-full h-full z-0 cursor-grabbing"
        } else {
            "absolute inset-0 w-full h-full z-0 cursor-grab"
        };

        let self_down = self.clone();
        let self_move = self.clone();
        let self_up = self.clone();
        let self_wheel = self.clone();
        let self_resize = self.clone();

        Canvas3D::builder()
            .retained(retained)
            .uncapped(uncapped)
            .class(cursor_cls)
            .onresize(move |ev: strata_dom::Event| {
                if ev.width > 0.0 && ev.height > 0.0 {
                    let changed = {
                        let mut st = self_resize.state.borrow_mut();
                        if (st.orbit.viewport_w - ev.width).abs() > 0.25
                            || (st.orbit.viewport_h - ev.height).abs() > 0.25
                        {
                            st.orbit.set_viewport_size(ev.width, ev.height);
                            st.sync_camera();
                            true
                        } else {
                            false
                        }
                    };
                    if changed {
                        self_resize.emit_camera_change_if_needed();
                    }
                }
            })
            .onmousedown(move |ev: strata_dom::Event| {
                ev.stop_propagation();
                ev.prevent_default();
                ev.set_pointer_capture(ev.pointer_id);
                self_down
                    .state
                    .borrow_mut()
                    .orbit
                    .set_viewport_size(ev.width, ev.height);
                self_down.dispatch_pointer_down(
                    EarthMouseButton::from_dom_button(ev.button),
                    ev.offset_x,
                    ev.offset_y,
                    dom_modifiers(&ev),
                );
            })
            .onmousemove(move |ev: strata_dom::Event| {
                ev.stop_propagation();
                self_move
                    .state
                    .borrow_mut()
                    .orbit
                    .set_viewport_size(ev.width, ev.height);
                self_move.dispatch_pointer_move(ev.offset_x, ev.offset_y, dom_modifiers(&ev));
            })
            .onmouseup(move |ev: strata_dom::Event| {
                ev.stop_propagation();
                ev.release_pointer_capture(ev.pointer_id);
                self_up
                    .state
                    .borrow_mut()
                    .orbit
                    .set_viewport_size(ev.width, ev.height);
                self_up.dispatch_pointer_up(
                    EarthMouseButton::from_dom_button(ev.button),
                    ev.offset_x,
                    ev.offset_y,
                    dom_modifiers(&ev),
                );
            })
            .onwheel(move |ev: strata_dom::Event| {
                ev.stop_propagation();
                ev.prevent_default();
                self_wheel
                    .state
                    .borrow_mut()
                    .orbit
                    .set_viewport_size(ev.width, ev.height);
                self_wheel.dispatch_wheel(
                    ev.delta_x,
                    ev.delta_y,
                    ev.offset_x,
                    ev.offset_y,
                    dom_modifiers(&ev),
                );
            })
            .build()
    }

    fn handle_dom_key_down(&self, ev: &strata_dom::Event) {
        let key = parse_dom_key_to_keycode(&ev.key);
        let dom_mods = dom_modifiers(ev);
        let now = Instant::now();
        let (skip_dup, repeat, mods) = {
            let mut st = self.state.borrow_mut();
            st.live_modifiers = st.live_modifiers.merge(dom_mods);
            st.update_modifier_from_dom_key(&ev.key, true);
            let mods = st.live_modifiers;
            if key == KeyCode::Unknown {
                (false, ev.repeat, mods)
            } else {
                match st.held_keys.get(&key).copied() {
                    Some(prev) if now.duration_since(prev) < Duration::from_millis(8) => {
                        (true, false, mods)
                    }
                    Some(_) => {
                        st.held_keys.insert(key, now);
                        (false, true, mods)
                    }
                    None => {
                        st.held_keys.insert(key, now);
                        (false, ev.repeat, mods)
                    }
                }
            }
        };
        if !skip_dup {
            let cb = self.listeners.borrow().on_key_down.clone();
            if let Some(cb) = cb {
                let kev = EarthKeyEvent::new(key, ev.key.clone(), mods, repeat);
                cb(&kev);
                if kev.is_default_prevented() {
                    ev.prevent_default();
                }
            }
        }
    }

    fn handle_dom_key_up(&self, ev: &strata_dom::Event) {
        let key = parse_dom_key_to_keycode(&ev.key);
        let dom_mods = dom_modifiers(ev);
        let (was_held, mods) = {
            let mut st = self.state.borrow_mut();
            st.live_modifiers = dom_mods;
            st.update_modifier_from_dom_key(&ev.key, false);
            let mods = st.live_modifiers;
            let held = if key == KeyCode::Unknown {
                true
            } else {
                st.held_keys.remove(&key).is_some()
            };
            (held, mods)
        };
        if was_held {
            let cb = self.listeners.borrow().on_key_up.clone();
            if let Some(cb) = cb {
                let kev = EarthKeyEvent::new(key, ev.key.clone(), mods, false);
                cb(&kev);
                if kev.is_default_prevented() {
                    ev.prevent_default();
                }
            }
        }
    }
}

#[inline]
fn dom_modifiers(ev: &strata_dom::Event) -> EarthModifiers {
    EarthModifiers {
        shift: ev.shift_key,
        ctrl: ev.ctrl_key,
        alt: ev.alt_key,
        meta: ev.meta_key,
    }
}

fn render_earth_label(lbl: &ProjectedEarthLabel) -> View {
    let x = lbl.screen_x;
    let y = lbl.screen_y;
    let [r, g, b] = lbl.rgb;
    let alpha = lbl.alpha.clamp(0.0, 1.0);
    let op = format!("{:.2}", alpha);
    let bg_op = format!("{:.2}", alpha * 0.35);
    let bg25_op = format!("{:.2}", alpha * 0.25);

    let key_id = lbl.id.to_string();
    match lbl.icon {
        EarthLabelIcon::HighwayShield => {
            let shield_cls = if lbl.text.starts_with('I') {
                "bg-blue-900/90 border-blue-400/80 text-white"
            } else if lbl.text.starts_with("US") || lbl.text.starts_with("SR") {
                "bg-neutral-900/90 border-neutral-300/85 text-white"
            } else {
                "bg-emerald-950/90 border-emerald-400/80 text-emerald-100"
            };
            rsx! {
                <div
                    key={key_id}
                    class={format!("absolute px-1.5 py-0.5 rounded border text-[10px] font-bold tracking-wide select-none shadow-md {}", shield_cls)}
                    style={format!("left: {:.2}px; top: {:.2}px; opacity: {};", x - 18.0, y - 9.0, op)}
                >
                    <span>{lbl.text.clone()}</span>
                </div>
            }
        }
        EarthLabelIcon::MountainRight => {
            rsx! {
                <div
                    key={key_id}
                    class="absolute flex items-center gap-1 px-1.5 py-0.5 rounded select-none whitespace-nowrap"
                    style={format!("left: {:.2}px; top: {:.2}px; background-color: rgba(0,0,0,{}); color: rgba({},{},{},{}); font-size: {:.1}px;", x - 42.0, y - 10.0, bg_op, r, g, b, op, lbl.font_px)}
                >
                    <span class="font-medium">{lbl.text.clone()}</span>
                    <svg class="w-3.5 h-3.5 shrink-0" viewBox="0 0 24 24" fill="currentColor">
                        <path d="M14 6l-3.75 5 2.85 3.8-1.6 1.2C9.81 13.75 7 10 7 10l-6 8h22L14 6z" />
                    </svg>
                </div>
            }
        }
        EarthLabelIcon::ParkLeafRight => {
            rsx! {
                <div
                    key={key_id}
                    class="absolute flex items-center gap-1 px-1.5 py-0.5 rounded select-none whitespace-nowrap"
                    style={format!("left: {:.2}px; top: {:.2}px; background-color: rgba(0,0,0,{}); color: rgba({},{},{},{}); font-size: {:.1}px;", x - 44.0, y - 10.0, bg_op, r, g, b, op, lbl.font_px)}
                >
                    <span class="font-medium">{lbl.text.clone()}</span>
                    <svg class="w-3 h-3 shrink-0" viewBox="0 0 24 24" fill="currentColor">
                        <path d="M17 8C8 10 5.9 16.17 3.82 21.34l1.89.66l.95-2.3c.48.17.98.3 1.34.3C19 20 22 3 22 3c-1 2-8 2.25-13 3.25S2 11.5 2 13.5s1.75 3.75 1.75 3.75C7 8 17 8 17 8z" />
                    </svg>
                </div>
            }
        }
        EarthLabelIcon::CityDot => {
            rsx! {
                <div
                    key={key_id}
                    class="absolute flex items-center gap-1.5 px-1.5 py-0.5 rounded select-none whitespace-nowrap"
                    style={format!("left: {:.2}px; top: {:.2}px; background-color: rgba(0,0,0,{}); color: rgba({},{},{},{}); font-size: {:.1}px;", x - 26.0, y - 9.0, bg_op, r, g, b, op, lbl.font_px)}
                >
                    <div class="w-1.5 h-1.5 rounded-full bg-white/95" />
                    <span class="font-medium">{lbl.text.clone()}</span>
                </div>
            }
        }
        EarthLabelIcon::None => {
            let extra_cls = match lbl.kind {
                EarthLabelKind::Continent => "font-semibold tracking-widest",
                EarthLabelKind::Ocean => "italic tracking-wider",
                EarthLabelKind::Country => "font-medium tracking-wide",
                _ => "font-normal",
            };
            rsx! {
                <div
                    key={key_id}
                    class={format!("absolute px-1 py-0.5 rounded select-none whitespace-nowrap {}", extra_cls)}
                    style={format!("left: {:.2}px; top: {:.2}px; background-color: rgba(0,0,0,{}); color: rgba({},{},{},{}); font-size: {:.1}px;", x - 34.0, y - 9.0, bg25_op, r, g, b, op, lbl.font_px)}
                >
                    <span>{lbl.text.clone()}</span>
                </div>
            }
        }
    }
}
