use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use strata::prelude::*;
use strata::FrameOutcome;

use crate::controller::EarthOrbitController;
use crate::events::{EarthCameraState, EarthControlsConfig, EarthModifiers};
use crate::labels::{
    builtin_world_labels, project_earth_labels, EarthScreenProjector, LiveMapLabelStore,
    ProjectedEarthLabel,
};
use crate::plugins::EarthPluginRegistry;
use crate::scene::{EarthInput, EarthViewMode};
use crate::tiles::TileSource;
use crate::worker::EarthViewport;

use super::{EarthOverlayContext, EarthOverlayPlugin, EarthViewState};

impl EarthViewState {
    pub(super) fn new(
        input: &EarthInput,
        source: Box<dyn TileSource + Send>,
        orbit: EarthOrbitController,
    ) -> Self {
        Self::new_with_plugins(input, source, orbit, EarthPluginRegistry::standard())
    }

    pub(super) fn new_with_plugins(
        input: &EarthInput,
        source: Box<dyn TileSource + Send>,
        mut orbit: EarthOrbitController,
        plugins: EarthPluginRegistry,
    ) -> Self {
        let tile_ready = Arc::new(AtomicBool::new(false));
        let tile_flag = Arc::clone(&tile_ready);
        let tile_wakeup: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
            tile_flag.store(true, Ordering::Release);
        });

        let label_ready = Arc::new(AtomicBool::new(false));
        let label_flag = Arc::clone(&label_ready);
        let label_wakeup: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
            label_flag.store(true, Ordering::Release);
        });

        orbit.set_viewport_size(input.viewport.width as f64, input.viewport.height as f64);
        orbit.set_is_2d_hint(input.view_mode == EarthViewMode::Mode2D);

        let mut effective_input = input.clone();
        if effective_input.low_level_surface_override.is_none()
            && effective_input.surface_mode == crate::scene::SurfaceMode::FlatPatches
        {
            effective_input.surface_mode = crate::scene::SurfaceMode::QuadtreeLod;
        }
        if effective_input.surface_mode == crate::scene::SurfaceMode::QuadtreeLod
            && effective_input.tile_grid <= 5
        {
            effective_input.tile_grid = 17;
        }
        let viewport =
            EarthViewport::with_plugins(&effective_input, source, Some(tile_wakeup), plugins);
        let builtin_labels = builtin_world_labels();
        let live_labels = LiveMapLabelStore::new(Some(label_wakeup));

        let mut st = Self {
            viewport,
            orbit,
            controls: EarthControlsConfig::default(),
            builtin_labels,
            live_labels,
            is_grabbing: Signal::new(false),
            ui_rev: Signal::new(0),
            overlay_plugins: Vec::new(),
            overlay_plugin_rev: 0,
            cached_labels: Vec::new(),
            cached_nearby_sector: None,
            last_label_sig: 0,
            last_label_refresh: Instant::now() - Duration::from_secs(1),
            last_labels_enabled: effective_input.layers.labels,
            last_camera_sync: None,
            camera_sync_pending: false,
            tile_ready,
            label_ready,
            uncapped: false,
            last_cursor_px: None,
            press_candidate: None,
            last_left_click: None,
            live_modifiers: EarthModifiers::default(),
            held_keys: HashMap::new(),
            last_emitted_cam: None,
            pending_host_location: Arc::new(std::sync::Mutex::new(None)),
            last_host_location: None,
        };
        st.sync_camera();
        st.last_camera_sync = None;
        let (labels, sig) = st.project_and_hash_labels();
        st.cached_labels = labels;
        st.last_label_sig = sig;
        st
    }

    #[inline]
    pub fn camera_state(&self) -> EarthCameraState {
        EarthCameraState {
            lat_deg: self.orbit.lat_deg,
            lon_deg: self.orbit.lon_deg,
            range_m: self.orbit.range_m,
            heading_deg: self.orbit.heading_deg,
            tilt_deg: self.orbit.tilt_deg,
            view_mode: self.viewport.view_mode(),
            zoom_2d: self.orbit.zoom_2d(),
        }
    }

    pub(super) fn update_modifier_from_dom_key(&mut self, dom_key: &str, pressed: bool) {
        crate::events::update_modifiers_from_dom_key(&mut self.live_modifiers, dom_key, pressed);
    }

    /// Synchronizes `viewport` camera uniforms and worker LOD target from `orbit` with strict
    /// terrain elevation collision clamping.
    fn sync_camera_input_only(&mut self) {
        let is_2d = self.viewport.view_mode() == EarthViewMode::Mode2D;
        let vw = self.orbit.viewport_w;
        let vh = self.orbit.viewport_h;
        let (cam, up_opt) = self.orbit.to_camera_and_up_clamped(is_2d, |lat, lon| {
            self.viewport.sample_ground_elevation_m(lat, lon)
        });
        self.viewport.set_camera_input_only(&cam, up_opt, vw, vh);
    }

    pub fn sync_camera(&mut self) {
        self.camera_sync_pending = false;
        self.last_camera_sync = Some(Instant::now());
        let is_2d = self.viewport.view_mode() == EarthViewMode::Mode2D;
        let vw = self.orbit.viewport_w;
        let vh = self.orbit.viewport_h;
        let (cam, up_opt) = self.orbit.to_camera_and_up_clamped(is_2d, |lat, lon| {
            self.viewport.sample_ground_elevation_m(lat, lon)
        });
        self.viewport.update_camera_with_up(&cam, up_opt, vw, vh);
    }

    pub(super) fn sync_camera_throttled(&mut self) {
        let now = Instant::now();
        if self
            .last_camera_sync
            .is_some_and(|t| now.duration_since(t) < Duration::from_millis(5))
        {
            self.camera_sync_pending = true;
        } else {
            self.sync_camera();
        }
    }

    /// Bumps the reactive UI revision signal so label/HUD overlays re-render on the next paint.
    pub fn notify_ui_changed(&self) {
        self.ui_rev.update(|v| *v = v.wrapping_add(1));
    }

    /// Switches view mode (`Mode3D` <-> `Mode2D`) with smooth morph transition.
    pub fn set_view_mode(&mut self, mode: EarthViewMode) {
        self.viewport.set_view_mode(mode);
        self.orbit.set_is_2d_hint(mode == EarthViewMode::Mode2D);
        self.sync_camera();
        self.notify_ui_changed();
    }

    /// Switches view mode (`Mode3D` <-> `Mode2D`) immediately without animation.
    pub fn set_view_mode_immediate(&mut self, mode: EarthViewMode) {
        self.viewport.set_view_mode_immediate(mode);
        self.orbit.set_is_2d_hint(mode == EarthViewMode::Mode2D);
        self.sync_camera();
        let (labels, sig) = self.project_and_hash_labels();
        self.cached_labels = labels;
        self.last_label_sig = sig;
        self.notify_ui_changed();
    }

    /// Returns whether seamless 3D -> 2.5D ground flattening is enabled.
    #[inline]
    pub fn seamless_25d(&self) -> bool {
        self.viewport.seamless_25d()
    }

    /// Enables or disables automatic seamless 3D -> 2.5D ground transition at runtime.
    pub fn set_seamless_25d(&mut self, enabled: bool) {
        self.viewport.set_seamless_25d(enabled);
        self.sync_camera();
        self.notify_ui_changed();
    }

    /// Jumps camera target immediately to a geographic location & framing.
    pub fn jump_to(
        &mut self,
        lat_deg: f64,
        lon_deg: f64,
        range_m: f64,
        heading_deg: f64,
        tilt_deg: f64,
    ) {
        self.orbit
            .jump_to(lat_deg, lon_deg, range_m, heading_deg, tilt_deg);
        self.sync_camera();
        let (labels, sig) = self.project_and_hash_labels();
        self.cached_labels = labels;
        self.last_label_sig = sig;
        self.notify_ui_changed();
    }

    /// Initiates a smooth three-stage global transit: pulls all the way back to a whole-world
    /// overview, orbits/pans to `(lat_deg, lon_deg)`, and zooms in to `altitude_m` (defaulting to
    /// [`crate::controller::DEFAULT_FLY_TO_ALTITUDE_M`] = `75 m`, or the equivalent 2D zoom value
    /// in 2D map mode).
    pub fn fly_to(&mut self, lat_deg: f64, lon_deg: f64, altitude_m: Option<f64>) {
        self.orbit
            .set_is_2d_hint(self.viewport.view_mode() == EarthViewMode::Mode2D);
        self.orbit.fly_to(lat_deg, lon_deg, altitude_m);
        self.notify_ui_changed();
    }

    fn has_active_overlay_plugins(&self) -> bool {
        self.overlay_plugins.iter().any(|p| p.is_enabled())
    }

    /// Registers or replaces a custom UI overlay plugin on this Earth view state.
    pub fn register_overlay_plugin<P: EarthOverlayPlugin>(&mut self, plugin: P) {
        let id = plugin.id();
        let boxed: Box<dyn EarthOverlayPlugin> = Box::new(plugin);
        if let Some(pos) = self.overlay_plugins.iter().position(|p| p.id() == id) {
            self.overlay_plugins[pos] = boxed;
        } else {
            self.overlay_plugins.push(boxed);
        }
        self.overlay_plugin_rev = self.overlay_plugin_rev.wrapping_add(1);
        self.notify_ui_changed();
    }

    /// Removes a UI overlay plugin by `id`, returning `true` if removed.
    pub fn remove_overlay_plugin(&mut self, id: &str) -> bool {
        let before = self.overlay_plugins.len();
        self.overlay_plugins.retain(|p| p.id() != id);
        let removed = self.overlay_plugins.len() != before;
        if removed {
            self.overlay_plugin_rev = self.overlay_plugin_rev.wrapping_add(1);
            self.notify_ui_changed();
        }
        removed
    }

    /// Enables or disables a UI overlay plugin by `id`.
    pub fn set_overlay_plugin_enabled(&mut self, id: &str, enabled: bool) -> bool {
        if let Some(p) = self.overlay_plugins.iter_mut().find(|p| p.id() == id) {
            p.set_enabled(enabled);
            self.overlay_plugin_rev = self.overlay_plugin_rev.wrapping_add(1);
            self.notify_ui_changed();
            return true;
        }
        false
    }

    /// Projects visible labels and hashes ONLY their screen-visible half-pixel positions & alpha,
    /// so sub-pixel zoom/momentum tails and zero-label street views trigger zero DOM/Cairo rebuilds.
    pub(super) fn project_and_hash_labels(&mut self) -> (Vec<ProjectedEarthLabel>, u64) {
        let labels_on = self.viewport.input().layers.labels;
        let plugins_on = self.has_active_overlay_plugins();
        let mut projected = if !labels_on {
            Vec::new()
        } else if self.orbit.range_m < 250_000.0 {
            let sector = (
                (self.orbit.lat_deg * 2.0).floor() as i32,
                (self.orbit.lon_deg * 2.0).floor() as i32,
            );
            let store_rev = self.live_labels.revision();
            let need_reload = match &self.cached_nearby_sector {
                Some((s, r, _)) => *s != sector || *r != store_rev,
                None => true,
            };
            if need_reload {
                let nearby = self
                    .live_labels
                    .collect_nearby(self.orbit.lat_deg, self.orbit.lon_deg);
                self.cached_nearby_sector = Some((sector, store_rev, nearby));
            }
            let nearby_slice = self
                .cached_nearby_sector
                .as_ref()
                .map(|(_, _, v)| v.as_slice())
                .unwrap_or(&[]);
            let inp = self.viewport.input();
            if nearby_slice.is_empty() {
                project_earth_labels(inp, &self.builtin_labels, 36)
            } else {
                let mut combined =
                    Vec::with_capacity(self.builtin_labels.len() + nearby_slice.len());
                combined.extend_from_slice(&self.builtin_labels);
                combined.extend_from_slice(nearby_slice);
                project_earth_labels(inp, &combined, 38)
            }
        } else {
            project_earth_labels(self.viewport.input(), &self.builtin_labels, 36)
        };
        let obj_labels = self.viewport.project_object_labels();
        if !obj_labels.is_empty() {
            projected.extend(obj_labels);
        }

        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut mix = |v: u64| {
            h ^= v;
            h = h.wrapping_mul(0x100_0000_01b3);
        };
        mix(labels_on as u64);
        mix(self.overlay_plugin_rev);
        mix(plugins_on as u64);
        mix(projected.len() as u64);
        for lbl in &projected {
            mix(lbl.id);
            for b in lbl.text.as_bytes() {
                mix(*b as u64);
            }
            mix((lbl.screen_x * 2.0).round() as i32 as u64);
            mix((lbl.screen_y * 2.0).round() as i32 as u64);
            mix((lbl.alpha * 40.0).round() as i32 as u64);
        }
        if plugins_on {
            let inp = self.viewport.input();
            mix((self.orbit.lat_deg * 1e5).round() as i64 as u64);
            mix((self.orbit.lon_deg * 1e5).round() as i64 as u64);
            mix((self.orbit.heading_deg * 100.0).round() as i64 as u64);
            mix((self.orbit.tilt_deg * 100.0).round() as i64 as u64);
            mix((self.orbit.range_m.ln() * 2_000.0).round() as u64);
            mix((inp.view_morph * 1_000.0).round() as u64);
        }
        (projected, h)
    }

    #[cfg(test)]
    pub(super) fn compute_projected_labels(&self) -> Vec<ProjectedEarthLabel> {
        let inp = self.viewport.input();
        let mut out = if !inp.layers.labels {
            Vec::new()
        } else {
            let nearby = if self.orbit.range_m < 250_000.0 {
                self.live_labels
                    .collect_nearby(self.orbit.lat_deg, self.orbit.lon_deg)
            } else {
                Vec::new()
            };
            if nearby.is_empty() {
                project_earth_labels(inp, &self.builtin_labels, 36)
            } else {
                let mut combined = Vec::with_capacity(self.builtin_labels.len() + nearby.len());
                combined.extend_from_slice(&self.builtin_labels);
                combined.extend(nearby);
                project_earth_labels(inp, &combined, 38)
            }
        };
        out.extend(self.viewport.project_object_labels());
        out
    }

    pub(super) fn compute_plugin_overlay_nodes(&self) -> Vec<strata_dom::NodeBlueprint> {
        if !self.has_active_overlay_plugins() {
            return Vec::new();
        }
        let inp = self.viewport.input();
        let projector = EarthScreenProjector::from_input(inp);
        let ctx = EarthOverlayContext {
            input: inp,
            viewport_width: inp.viewport.width.max(1.0),
            viewport_height: inp.viewport.height.max(1.0),
            altitude_m: inp.camera.altitude_m(),
            focus_lat_deg: inp.camera.focus.lat_deg,
            focus_lon_deg: inp.camera.focus.lon_deg,
            projector,
        };
        self.overlay_plugins
            .iter()
            .filter(|p| p.is_enabled())
            .filter_map(|p| p.render(&ctx).map(|v| v.into_node_blueprint()))
            .collect()
    }

    /// Advances smooth zoom/inertia damping, transitions, ocean/weather/satellite animations,
    /// async host geolocation centering, and label/plugin overlay projection updates for one frame tick.
    pub fn step_frame(&mut self, dt_s: f64) -> FrameOutcome {
        let mut host_loc_dirty = false;
        let pending_loc = self
            .pending_host_location
            .lock()
            .ok()
            .and_then(|mut slot| slot.take());
        if let Some((fix, default_range_m, smooth_fly)) = pending_loc {
            if fix.is_available && fix.latitude.is_finite() && fix.longitude.is_finite() {
                if smooth_fly {
                    self.fly_to(fix.latitude, fix.longitude, default_range_m);
                } else {
                    let target_range = default_range_m.unwrap_or(self.orbit.range_m);
                    let hdg = self.orbit.heading_deg;
                    let tilt = self.orbit.tilt_deg;
                    self.jump_to(fix.latitude, fix.longitude, target_range, hdg, tilt);
                }
                self.last_host_location = Some(fix);
                host_loc_dirty = true;
            }
        }

        let tile_dirty = self.tile_ready.swap(false, Ordering::AcqRel);
        let label_dirty = self.label_ready.swap(false, Ordering::AcqRel);
        let trans_dirty = self.viewport.step_transition(dt_s);

        let is_2d = self.viewport.view_mode() == EarthViewMode::Mode2D;
        let vp_ref = &self.viewport;
        let (orbit_dirty, orbit_motion_active) =
            self.orbit.step_damping_detailed(dt_s, is_2d, |lat, lon| {
                vp_ref.sample_ground_elevation_m(lat, lon)
            });

        let user_camera_moving =
            host_loc_dirty || self.camera_sync_pending || orbit_motion_active || trans_dirty;
        let camera_moving = user_camera_moving || orbit_dirty;
        // Apply current frame's camera pose BEFORE dynamic plugins (`ShipsPlugin`, `OceanWavesPlugin`,
        // `EarthGpuExtension`) step, eliminating 1-frame camera lag while preserving a single
        // coalesced retained-scene publication inside `sync_camera()`.
        if camera_moving {
            self.sync_camera_input_only();
        }
        let overlay_tick_dirty = self.viewport.step_dynamic_overlays_coalesced(
            dt_s,
            !self.orbit.is_dragging(),
            camera_moving,
        );
        if user_camera_moving {
            self.sync_camera();
        } else if orbit_dirty {
            // Passive focus-ground elevation settling: publish the smoothed GPU camera at 144 Hz
            // without resetting Idle Hi-Res or canceling queued refinement tiles.
            let vw = self.orbit.viewport_w;
            let vh = self.orbit.viewport_h;
            let (cam, up_opt) = self.orbit.to_camera_and_up_clamped(is_2d, |lat, lon| {
                self.viewport.sample_ground_elevation_m(lat, lon)
            });
            self.viewport
                .update_camera_gpu_only_with_up(&cam, up_opt, vw, vh);
        }
        let idle_refined = self.viewport.step_idle_refinement(
            dt_s,
            user_camera_moving || self.orbit.is_dragging() || self.orbit.is_flying(),
        );
        let canvas_dirty = host_loc_dirty
            || tile_dirty
            || trans_dirty
            || overlay_tick_dirty
            || orbit_dirty
            || idle_refined;

        if self.viewport.labels_enabled()
            && self.orbit.range_m < 180_000.0
            && std::env::var_os("STRATA_EARTH_OFFLINE").is_none()
        {
            self.live_labels.ensure_local_sector(
                self.orbit.lat_deg,
                self.orbit.lon_deg,
                self.orbit.range_m,
            );
        }

        let labels_enabled = self.viewport.labels_enabled();
        let toggled_labels = labels_enabled != self.last_labels_enabled;
        self.last_labels_enabled = labels_enabled;
        let overlay_plugins_active = self.has_active_overlay_plugins();
        let obj_labels_active = self.viewport.has_labeled_objects();

        if !host_loc_dirty
            && !toggled_labels
            && !label_dirty
            && !labels_enabled
            && !overlay_plugins_active
            && !obj_labels_active
        {
            return if canvas_dirty {
                FrameOutcome::RepaintCanvas3D
            } else {
                FrameOutcome::Unchanged
            };
        }

        let (projected, new_sig) = self.project_and_hash_labels();
        let sig_changed = new_sig != self.last_label_sig;
        if sig_changed {
            self.cached_labels = projected;
            self.last_label_sig = new_sig;
        }

        if host_loc_dirty || toggled_labels || label_dirty || sig_changed {
            self.last_label_refresh = Instant::now();
            self.notify_ui_changed();
            FrameOutcome::Dirty
        } else if canvas_dirty {
            FrameOutcome::RepaintCanvas3D
        } else {
            FrameOutcome::Unchanged
        }
    }
}
