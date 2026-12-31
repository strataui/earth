use std::cell::RefCell;
use std::rc::Rc;
use std::sync::atomic::Ordering;
use std::sync::Arc;

use strata::FrameOutcome;

use crate::controller::EarthOrbitController;
use crate::events::{EarthCameraState, EarthControlsConfig};
use crate::plugins::{EarthPlugin, EarthPluginRegistry};
use crate::precipitation::{
    AtmosphereSample, PrecipitationConfig, PrecipitationEvaluator, TemperatureProvider,
};
use crate::raycast::EarthRayHit;
use crate::scene::{
    EarthInput, EarthViewMode, IdleHighResConfig, LocalAtmosphereConfig, OceanWavesConfig,
};
use crate::tiles::TileSource;
use crate::weather_api::{BaseWeatherConfig, WeatherProvider, WeatherSnapshot};
use crate::world::{EarthObject, EarthObjectId, EarthWorld, ResolvedObjectTransform};

use super::{EarthEventListeners, EarthOverlayPlugin, EarthView, EarthViewState};

impl EarthView {
    /// Creates a new interactive Earth view component backed by `input` and `source`.
    pub fn new(input: &EarthInput, source: Box<dyn TileSource + Send>) -> Self {
        Self::with_orbit(input, source, EarthOrbitController::new())
    }

    /// Creates a new Earth view initialized to a specific [`EarthOrbitController`] camera pose.
    pub fn with_orbit(
        input: &EarthInput,
        source: Box<dyn TileSource + Send>,
        orbit: EarthOrbitController,
    ) -> Self {
        Self {
            state: Rc::new(RefCell::new(EarthViewState::new(input, source, orbit))),
            listeners: Rc::new(RefCell::new(EarthEventListeners::default())),
        }
    }

    /// Creates a new Earth view initialized with a specific [`EarthPluginRegistry`].
    pub fn with_plugins(
        input: &EarthInput,
        source: Box<dyn TileSource + Send>,
        orbit: EarthOrbitController,
        plugins: EarthPluginRegistry,
    ) -> Self {
        Self {
            state: Rc::new(RefCell::new(EarthViewState::new_with_plugins(
                input, source, orbit, plugins,
            ))),
            listeners: Rc::new(RefCell::new(EarthEventListeners::default())),
        }
    }

    /// Removes default built-in plugins (`Celestial`, `CityLights`, `Weather`, `Satellites`, `OceanWaves`)
    /// so hosts can compose custom plugin stacks from scratch.
    pub fn without_default_plugins(self) -> Self {
        self.state.borrow_mut().viewport.without_default_plugins();
        self
    }

    /// Registers (or replaces) a world-pipeline plugin via builder style.
    pub fn with_plugin<P: EarthPlugin>(self, plugin: P) -> Self {
        self.register_plugin(plugin);
        self
    }

    /// Registers (or replaces) a custom 2D/UI overlay plugin via builder style.
    pub fn with_overlay_plugin<P: EarthOverlayPlugin>(self, plugin: P) -> Self {
        self.register_overlay_plugin(plugin);
        self
    }

    /// Configures optional animated wavy ocean renders on non-land water surfaces via builder style.
    pub fn with_ocean_waves(self, config: OceanWavesConfig) -> Self {
        self.state
            .borrow_mut()
            .viewport
            .set_ocean_waves_config(config);
        self
    }

    /// Configures GPU-instanced 2D camera-local precipitation and atmospheric physics via builder style.
    pub fn with_precipitation(self, config: PrecipitationConfig) -> Self {
        self.state
            .borrow_mut()
            .viewport
            .set_precipitation_config(config);
        self
    }

    /// Configures whether the underlying `<Canvas3D>` runs uncapped animation ticks.
    pub fn with_uncapped(self, uncapped: bool) -> Self {
        self.state.borrow_mut().uncapped = uncapped;
        self
    }

    /// Configures built-in mouse/wheel navigation permissions via builder style.
    pub fn with_controls_config(self, config: EarthControlsConfig) -> Self {
        self.set_controls_config(config);
        self
    }

    pub fn set_controls_config(&self, config: EarthControlsConfig) {
        self.state.borrow_mut().controls = config;
    }

    pub fn controls_config(&self) -> EarthControlsConfig {
        self.state.borrow().controls
    }

    /// Captures a live terrain-resolution and streaming-fetch debug snapshot (active worker slots,
    /// top priority-queued requests, and recent completions) without blocking on HTTP or terrain builds.
    pub fn fetch_debug_snapshot(
        &self,
        max_queued: usize,
        max_recent: usize,
    ) -> crate::worker::EarthFetchDebugSnapshot {
        self.state
            .borrow()
            .viewport
            .fetch_debug_snapshot(max_queued, max_recent)
    }

    // -------------------------------------------------------------------------
    // External Event Listeners (Builder & Runtime)
    // -------------------------------------------------------------------------

    // -------------------------------------------------------------------------
    // Native Geodetic World & Terrain/Object Raycasting APIs
    // -------------------------------------------------------------------------

    /// Raycasts component-local pixel `(x, y)` against pickable [`EarthWorld`] 3D objects and
    /// the planetary surface (terrain heightmap when `elevation_enabled`, sea level when off).
    pub fn raycast(&self, x: f64, y: f64) -> Option<EarthRayHit> {
        self.state.borrow().viewport.raycast(x, y)
    }

    /// Raycasts component-local pixel `(x, y)` strictly against the planetary surface.
    pub fn raycast_terrain(&self, x: f64, y: f64) -> Option<EarthRayHit> {
        self.state.borrow().viewport.raycast_terrain(x, y)
    }

    /// Unprojects component-local pixel `(x, y)` to a world-space [`crate::raycast::Ray3D`].
    pub fn screen_to_ray(&self, x: f64, y: f64) -> Option<crate::raycast::Ray3D> {
        self.state.borrow().viewport.screen_to_ray(x, y)
    }

    /// Projects a geodetic or ECEF world point to component-local screen coordinates.
    pub fn world_to_screen(
        &self,
        point: impl Into<crate::raycast::WorldPoint>,
    ) -> Option<crate::raycast::ProjectedScreenPoint> {
        self.state.borrow().viewport.world_to_screen(point)
    }

    /// Raycasts `(x, y)` against a constant-elevation surface `alt_msl_m` (metres MSL).
    pub fn raycast_elevation_plane(
        &self,
        x: f64,
        y: f64,
        alt_msl_m: f64,
    ) -> Option<EarthRayHit> {
        self.state
            .borrow()
            .viewport
            .raycast_elevation_plane(x, y, alt_msl_m)
    }

    /// Raycasts `(x, y)` against the horizontal local tangent plane passing through `origin_geodetic`.
    pub fn raycast_tangent_plane(
        &self,
        x: f64,
        y: f64,
        origin_geodetic: crate::geodesy::Geodetic,
    ) -> Option<EarthRayHit> {
        self.state
            .borrow()
            .viewport
            .raycast_tangent_plane(x, y, origin_geodetic)
    }

    /// Raycasts `(x, y)` against matching scene objects/assemblies/markers/polylines sorted by distance.
    pub fn raycast_objects(
        &self,
        x: f64,
        y: f64,
        filter: &crate::raycast::RaycastFilter,
    ) -> Vec<crate::raycast::ObjectRayHit> {
        self.state.borrow().viewport.raycast_objects(x, y, filter)
    }

    /// Raycasts `(x, y)` against both matching scene objects and terrain sorted by distance.
    pub fn raycast_all(
        &self,
        x: f64,
        y: f64,
        filter: &crate::raycast::RaycastFilter,
    ) -> Vec<crate::raycast::SceneRayHit> {
        self.state.borrow().viewport.raycast_all(x, y, filter)
    }

    /// Computes signed vertical Z/altitude drag displacement in metres between two pixels.
    pub fn vertical_drag_delta_m(
        &self,
        start_x: f64,
        start_y: f64,
        end_x: f64,
        end_y: f64,
        origin_geodetic: crate::geodesy::Geodetic,
    ) -> Option<f64> {
        self.state.borrow().viewport.vertical_drag_delta_m(
            start_x,
            start_y,
            end_x,
            end_y,
            origin_geodetic,
        )
    }

    /// Computes horizontal tangent-plane drag displacement between two pixels.
    pub fn horizontal_plane_drag_delta(
        &self,
        start_x: f64,
        start_y: f64,
        end_x: f64,
        end_y: f64,
        origin_geodetic: crate::geodesy::Geodetic,
    ) -> Option<crate::raycast::PlaneDragDelta> {
        self.state.borrow().viewport.horizontal_plane_drag_delta(
            start_x,
            start_y,
            end_x,
            end_y,
            origin_geodetic,
        )
    }

    /// Borrows the geodetic [`EarthWorld`] read-only.
    pub fn world<R>(&self, f: impl FnOnce(&EarthWorld) -> R) -> R {
        self.state.borrow().viewport.world(f)
    }

    /// Mutates the geodetic [`EarthWorld`] and immediately publishes updated GPU instances.
    pub fn world_mut<R>(&self, f: impl FnOnce(&mut EarthWorld) -> R) -> R {
        let mut st = self.state.borrow_mut();
        let had_labeled = st.viewport.has_labeled_objects();
        let out = st.viewport.world_mut(f);
        if had_labeled || st.viewport.has_labeled_objects() {
            let (projected, new_sig) = st.project_and_hash_labels();
            if new_sig != st.last_label_sig {
                st.cached_labels = projected;
                st.last_label_sig = new_sig;
                st.notify_ui_changed();
            }
        }
        out
    }

    /// Spawns a geodetic [`EarthObject`] into the world and returns its [`EarthObjectId`].
    pub fn spawn_object(&self, object: EarthObject) -> EarthObjectId {
        self.world_mut(|w| w.spawn(object))
    }

    /// Validated convenience wrapper spawning a glTF 2.0 binary (`.glb`) object and returning a `Result`.
    pub fn spawn_glb(
        &self,
        position: crate::geodesy::GeoPosition,
        bytes: &[u8],
        unit_scale_m: f64,
        anchor: crate::world::ObjectAnchor,
    ) -> Result<EarthObjectId, String> {
        self.world_mut(|w| w.spawn_glb(position, bytes, unit_scale_m, anchor))
    }

    /// Updates a [`crate::world::EarthGeometry::Polyline`] object's vertices in place without leaking CPU or GPU meshes.
    pub fn set_polyline_points(
        &self,
        id: EarthObjectId,
        points: Vec<crate::geodesy::GeoPosition>,
    ) -> bool {
        self.world_mut(|w| w.set_polyline_points(id, points))
    }

    /// Updates a [`crate::world::EarthGeometry::Polyline`] object's tube radius in place without leaking CPU or GPU meshes.
    pub fn set_polyline_radius(&self, id: EarthObjectId, radius_m: f64) -> bool {
        self.world_mut(|w| w.set_polyline_radius(id, radius_m))
    }

    /// Replaces `id`'s [`crate::world::EarthGeometry`] in place and evicts any unreferenced mesh buffers.
    pub fn replace_geometry(
        &self,
        id: EarthObjectId,
        geometry: crate::world::EarthGeometry,
    ) -> bool {
        self.world_mut(|w| w.replace_geometry(id, geometry))
    }

    /// Removes an [`EarthObject`] by ID, returning `true` if it existed.
    pub fn remove_object(&self, id: EarthObjectId) -> bool {
        self.world_mut(|w| w.remove(id))
    }

    /// Removes all [`EarthObject`]s from the world.
    pub fn clear_objects(&self) {
        self.world_mut(|w| w.clear());
    }

    /// Returns the number of [`EarthObject`]s currently in the world.
    pub fn object_count(&self) -> usize {
        self.world(|w| w.len())
    }

    /// Evaluates the live world transform (including resolved `Terrain` vs `SeaLevel` altitude)
    /// for `id` under the current heightmap and view-morph state.
    pub fn resolve_object_transform(&self, id: EarthObjectId) -> Option<ResolvedObjectTransform> {
        self.state.borrow().viewport.resolve_object_transform(id)
    }

    /// Enables or disables heightmap (DEM) relief and immediately updates all
    /// [`crate::geodesy::AltitudeMode::Terrain`] objects (`DEM + alt` when `true`, `0.0 + alt` when `false`).
    pub fn set_elevation_enabled(&self, enabled: bool) {
        let mut st = self.state.borrow_mut();
        st.viewport.set_elevation_enabled(enabled);
        st.sync_camera();
    }

    pub fn elevation_enabled(&self) -> bool {
        self.state.borrow().viewport.elevation_enabled()
    }

    /// Samples terrain elevation in metres above the WGS84 ellipsoid at `(lat_deg, lon_deg)`.
    pub fn sample_ground_elevation_m(&self, lat_deg: f64, lon_deg: f64) -> f64 {
        self.state
            .borrow()
            .viewport
            .sample_ground_elevation_m(lat_deg, lon_deg)
    }

    /// Toggles geographic map labels in O(1) without rebuilding terrain geometry.
    pub fn set_labels_enabled(&self, enabled: bool) {
        let mut st = self.state.borrow_mut();
        st.viewport.set_labels_enabled(enabled);
        let (projected, new_sig) = st.project_and_hash_labels();
        st.cached_labels = projected;
        st.last_label_sig = new_sig;
        st.last_labels_enabled = enabled;
        st.notify_ui_changed();
    }

    pub fn labels_enabled(&self) -> bool {
        self.state.borrow().viewport.labels_enabled()
    }

    /// Toggles extruded 3D building rendering from the configured [`crate::scene::BuildingSource`].
    pub fn set_buildings_enabled(&self, enabled: bool) {
        let mut st = self.state.borrow_mut();
        st.viewport.set_buildings_enabled(enabled);
        st.notify_ui_changed();
    }

    pub fn buildings_enabled(&self) -> bool {
        self.state.borrow().viewport.buildings_enabled()
    }

    /// Installs or clears a [`crate::scene::BuildingSource`] on the background tile worker.
    pub fn set_building_source(
        &self,
        source: Option<Box<dyn crate::scene::BuildingSource + Send>>,
    ) {
        let mut st = self.state.borrow_mut();
        st.viewport.set_building_source(source);
        st.notify_ui_changed();
    }

    /// Toggles the geodetic meridian/parallel graticule overlay in O(1).
    pub fn set_graticule_enabled(&self, enabled: bool) {
        let mut st = self.state.borrow_mut();
        st.viewport.set_graticule_enabled(enabled);
        st.notify_ui_changed();
    }

    pub fn graticule_enabled(&self) -> bool {
        self.state.borrow().viewport.graticule_enabled()
    }

    /// Returns a snapshot of the active [`SpaceEnvironmentConfig`].
    pub fn space_config(&self) -> crate::scene::SpaceEnvironmentConfig {
        self.state.borrow().viewport.space_config().clone()
    }

    /// Updates planetary lighting, starfield, Sun/Moon, satellites, and city-light configuration in O(1).
    pub fn set_space_config(&self, config: crate::scene::SpaceEnvironmentConfig) {
        let mut st = self.state.borrow_mut();
        st.viewport.set_space_config(config);
        st.notify_ui_changed();
    }

    /// Returns a snapshot of the active [`crate::gltf::WeatherConfig`].
    pub fn weather_config(&self) -> crate::gltf::WeatherConfig {
        self.state.borrow().viewport.weather_config().clone()
    }

    /// Updates global & local cloud-shell configuration in O(1) without terrain rebuilds.
    pub fn set_weather_config(&self, config: crate::gltf::WeatherConfig) {
        let mut st = self.state.borrow_mut();
        st.viewport.set_weather_config(config);
        st.notify_ui_changed();
    }

    /// Returns a snapshot of the active [`TileProviderConfig`].
    pub fn tile_provider(&self) -> crate::tiles::TileProviderConfig {
        self.state.borrow().viewport.tile_provider().clone()
    }

    /// Switches the active [`TileProviderConfig`] at runtime.
    pub fn set_tile_provider(&self, config: crate::tiles::TileProviderConfig) {
        let mut st = self.state.borrow_mut();
        st.viewport.set_tile_provider(config);
        st.notify_ui_changed();
    }

    /// Switches the active map/satellite preset cleanly.
    pub fn set_tile_preset(&self, preset: crate::tiles::TileProviderPreset) {
        let mut st = self.state.borrow_mut();
        st.viewport.set_tile_preset(preset);
        st.notify_ui_changed();
    }

    /// Replaces the underlying [`TileSource`] cleanly and rebuilds terrain textures & meshes.
    pub fn set_tile_source(&self, source: Box<dyn crate::tiles::TileSource + Send>) {
        let mut st = self.state.borrow_mut();
        st.viewport.set_tile_source(source);
        st.notify_ui_changed();
    }

    /// Returns the high-level view mode (`Mode3D` or `Mode2D`).
    pub fn view_mode(&self) -> EarthViewMode {
        self.state.borrow().viewport.view_mode()
    }

    /// Programmatically initiates a smooth animated transition between `Mode3D` and `Mode2D`.
    pub fn set_view_mode(&self, mode: EarthViewMode) {
        let mut st = self.state.borrow_mut();
        st.set_view_mode(mode);
        st.notify_ui_changed();
    }

    /// Programmatically switches between `Mode3D` and `Mode2D` immediately without animation.
    pub fn set_view_mode_immediate(&self, mode: EarthViewMode) {
        let mut st = self.state.borrow_mut();
        st.set_view_mode_immediate(mode);
        st.notify_ui_changed();
    }

    /// Returns whether automatic seamless 3D -> 2.5D ground transition is enabled.
    #[inline]
    pub fn seamless_25d(&self) -> bool {
        self.state.borrow().viewport.seamless_25d()
    }

    /// Enables or disables automatic seamless 3D -> 2.5D ground transition at runtime.
    pub fn set_seamless_25d(&self, enabled: bool) {
        let mut st = self.state.borrow_mut();
        st.set_seamless_25d(enabled);
        st.notify_ui_changed();
    }

    /// Returns the simulation UNIX UTC timestamp configured on this view.
    pub fn sim_time_unix_s(&self) -> f64 {
        self.state.borrow().viewport.input().sim_time_unix_s
    }

    /// Updates the simulation UNIX UTC timestamp in O(1) (solar/lunar/sidereal/satellite uniforms).
    pub fn set_sim_time_unix_s(&self, unix_utc_s: f64) {
        let mut st = self.state.borrow_mut();
        st.viewport.set_sim_time_unix_s(unix_utc_s);
        st.notify_ui_changed();
    }

    /// Returns a snapshot of the live camera state.
    pub fn camera_state(&self) -> EarthCameraState {
        self.state.borrow().camera_state()
    }

    // -------------------------------------------------------------------------
    // Plugin & Camera Control APIs
    // -------------------------------------------------------------------------

    /// Returns a cheaply cloneable handle to the live [`EarthPluginRegistry`].
    #[inline]
    pub fn plugins(&self) -> EarthPluginRegistry {
        self.state.borrow().viewport.plugins().clone()
    }

    /// Registers (or replaces) a world-pipeline [`EarthPlugin`] on this component.
    pub fn register_plugin<P: EarthPlugin>(&self, plugin: P) {
        self.state.borrow_mut().viewport.register_plugin(plugin);
    }

    /// Removes a world-pipeline plugin by `id`, returning `true` if removed.
    pub fn remove_plugin(&self, id: &str) -> bool {
        self.state.borrow_mut().viewport.remove_plugin(id)
    }

    /// Enables or disables a world-pipeline plugin by `id`.
    pub fn set_plugin_enabled(&self, id: &str, enabled: bool) -> bool {
        let mut st = self.state.borrow_mut();
        let updated = st.viewport.set_plugin_enabled(id, enabled);
        if updated {
            st.notify_ui_changed();
        }
        updated
    }

    #[inline]
    pub fn is_plugin_enabled(&self, id: &str) -> Option<bool> {
        self.state.borrow().viewport.is_plugin_enabled(id)
    }

    /// Returns a snapshot of the active [`OceanWavesConfig`].
    pub fn ocean_waves_config(&self) -> OceanWavesConfig {
        self.state.borrow().viewport.ocean_waves_config().clone()
    }

    /// Updates GPU-native physical ocean waves and optional coastal surf settings in O(1).
    pub fn set_ocean_waves_config(&self, config: OceanWavesConfig) {
        let mut st = self.state.borrow_mut();
        st.viewport.set_ocean_waves_config(config);
        st.notify_ui_changed();
    }

    /// Enables or disables animated wavy ocean renders on non-land water areas.
    pub fn set_ocean_waves_enabled(&self, enabled: bool) {
        let mut st = self.state.borrow_mut();
        st.viewport.set_ocean_waves_enabled(enabled);
        st.notify_ui_changed();
    }

    /// Returns a snapshot of the active [`LocalAtmosphereConfig`].
    pub fn local_atmosphere_config(&self) -> LocalAtmosphereConfig {
        self.state
            .borrow()
            .viewport
            .local_atmosphere_config()
            .clone()
    }

    /// Updates optional realistic 2.5D sky, visible Sun, horizon-synced night stars, terrain
    /// lighting, and real-time GPU mountain shadows in O(1).
    pub fn set_local_atmosphere_config(&self, config: LocalAtmosphereConfig) {
        let mut st = self.state.borrow_mut();
        st.viewport.set_local_atmosphere_config(config);
        st.notify_ui_changed();
    }

    /// Returns a snapshot of the active unified [`BaseWeatherConfig`].
    pub fn base_weather_config(&self) -> BaseWeatherConfig {
        self.state.borrow().viewport.base_weather_config().clone()
    }

    /// Updates the unified Base Weather API configuration in O(1), driving precipitation,
    /// cloud storm darkening, 2.5D sky/haze, and ocean wave wind transitions coherently.
    pub fn set_base_weather_config(&self, config: BaseWeatherConfig) {
        let mut st = self.state.borrow_mut();
        st.viewport.set_base_weather_config(config);
        st.notify_ui_changed();
    }

    /// Installs or clears a custom unified [`WeatherProvider`] driving all atmospheric & marine plugins.
    pub fn set_weather_provider(&self, provider: Option<Arc<dyn WeatherProvider>>) {
        let mut st = self.state.borrow_mut();
        st.viewport.set_weather_provider(provider);
        st.notify_ui_changed();
    }

    /// Returns the most recently evaluated unified [`WeatherSnapshot`], if `base_weather.enabled` is active.
    pub fn last_weather_snapshot(&self) -> Option<WeatherSnapshot> {
        self.state.borrow().viewport.last_weather_snapshot()
    }

    /// Returns a snapshot of the active [`PrecipitationConfig`].
    pub fn precipitation_config(&self) -> PrecipitationConfig {
        self.state.borrow().viewport.precipitation_config().clone()
    }

    /// Updates GPU-instanced 2D camera-local precipitation and atmospheric settings in O(1).
    pub fn set_precipitation_config(&self, config: PrecipitationConfig) {
        let mut st = self.state.borrow_mut();
        st.viewport.set_precipitation_config(config);
        st.notify_ui_changed();
    }

    /// Convenience toggle enabling or disabling [`crate::precipitation::PrecipitationPlugin`].
    pub fn set_precipitation_enabled(&self, enabled: bool) {
        let mut st = self.state.borrow_mut();
        st.viewport.set_precipitation_enabled(enabled);
        st.notify_ui_changed();
    }

    /// Configures opt-in idle high-resolution view refinement via builder style (`enabled: false` by default).
    pub fn with_idle_high_res(self, config: IdleHighResConfig) -> Self {
        self.set_idle_high_res_config(config);
        self
    }

    /// Returns the active [`IdleHighResConfig`].
    pub fn idle_high_res_config(&self) -> IdleHighResConfig {
        self.state.borrow().viewport.idle_high_res_config()
    }

    /// Updates opt-in idle high-resolution view refinement settings.
    pub fn set_idle_high_res_config(&self, config: IdleHighResConfig) {
        let mut st = self.state.borrow_mut();
        st.viewport.set_idle_high_res_config(config);
        st.notify_ui_changed();
    }

    /// Convenience toggle enabling or disabling optional idle high-resolution refinement.
    pub fn set_idle_high_res_enabled(&self, enabled: bool) {
        let mut st = self.state.borrow_mut();
        st.viewport.set_idle_high_res_enabled(enabled);
        st.notify_ui_changed();
    }

    /// Returns `true` when idle high-res refinement is enabled and currently active on a stationary view.
    pub fn is_idle_high_res_active(&self) -> bool {
        self.state.borrow().viewport.is_idle_high_res_active()
    }

    /// Builder-style toggle enabling or disabling smooth GPU parent-to-child tile imagery crossfade (`true` by default).
    pub fn with_tile_crossfade(self, enabled: bool) -> Self {
        self.set_tile_crossfade_enabled(enabled);
        self
    }

    /// Builder-style duration (milliseconds) for GPU parent-to-child tile imagery crossfade (`280` ms by default).
    pub fn with_tile_crossfade_ms(self, duration_ms: u32) -> Self {
        self.set_tile_crossfade_ms(duration_ms);
        self
    }

    /// Returns whether GPU parent-to-child tile imagery crossfade is enabled (`true` by default).
    pub fn tile_crossfade_enabled(&self) -> bool {
        self.state.borrow().viewport.tile_crossfade_enabled()
    }

    /// Enables or disables smooth GPU parent-to-child tile imagery crossfade at runtime.
    pub fn set_tile_crossfade_enabled(&self, enabled: bool) {
        let mut st = self.state.borrow_mut();
        st.viewport.set_tile_crossfade_enabled(enabled);
        st.notify_ui_changed();
    }

    /// Returns the configured GPU tile imagery crossfade duration in milliseconds (`280` ms by default).
    pub fn tile_crossfade_ms(&self) -> u32 {
        self.state.borrow().viewport.tile_crossfade_ms()
    }

    /// Updates the GPU tile imagery crossfade duration in milliseconds (`30..=2000` ms when active).
    pub fn set_tile_crossfade_ms(&self, duration_ms: u32) {
        let mut st = self.state.borrow_mut();
        st.viewport.set_tile_crossfade_ms(duration_ms);
        st.notify_ui_changed();
    }

    /// Builder-style helper applying a unified [`crate::scene::EarthRenderQuality`] profile.
    pub fn with_render_quality(self, quality: crate::scene::EarthRenderQuality) -> Self {
        self.set_render_quality(quality);
        self
    }

    /// Builder-style helper applying a canonical [`crate::scene::EarthQualityPreset`].
    pub fn with_quality_preset(self, preset: crate::scene::EarthQualityPreset) -> Self {
        self.set_quality_preset(preset);
        self
    }

    /// Returns the active unified [`crate::scene::EarthRenderQuality`] snapshot.
    pub fn render_quality(&self) -> crate::scene::EarthRenderQuality {
        self.state.borrow().viewport.render_quality()
    }

    /// Returns the matching canonical [`crate::scene::EarthQualityPreset`] (or `Custom`).
    pub fn quality_preset(&self) -> crate::scene::EarthQualityPreset {
        self.state.borrow().viewport.quality_preset()
    }

    /// Applies a unified [`crate::scene::EarthRenderQuality`] profile live and notifies UI bindings.
    pub fn set_render_quality(&self, quality: crate::scene::EarthRenderQuality) {
        let mut st = self.state.borrow_mut();
        st.viewport.set_render_quality(quality);
        st.notify_ui_changed();
    }

    /// Applies a canonical [`crate::scene::EarthQualityPreset`] live and notifies UI bindings.
    pub fn set_quality_preset(&self, preset: crate::scene::EarthQualityPreset) {
        let mut st = self.state.borrow_mut();
        st.viewport.set_quality_preset(preset);
        st.notify_ui_changed();
    }

    /// Updates terrain tile subdivision grid density (`5..=65`) live.
    pub fn set_tile_grid(&self, tile_grid: u32) {
        let mut st = self.state.borrow_mut();
        st.viewport.set_tile_grid(tile_grid);
        st.notify_ui_changed();
    }

    /// Updates quadtree SSE threshold (`0.5..=12.0` px) live.
    pub fn set_sse_threshold(&self, sse_threshold: f64) {
        let mut st = self.state.borrow_mut();
        st.viewport.set_sse_threshold(sse_threshold);
        st.notify_ui_changed();
    }

    /// Updates maximum quadtree tile zoom level (`4..=21`) live.
    pub fn set_max_tile_level(&self, max_tile_level: u8) {
        let mut st = self.state.borrow_mut();
        st.viewport.set_max_tile_level(max_tile_level);
        st.notify_ui_changed();
    }

    /// Installs a custom functional [`PrecipitationEvaluator`] controlling which 2D layers render.
    pub fn set_precipitation_evaluator(&self, evaluator: PrecipitationEvaluator) {
        self.state
            .borrow_mut()
            .viewport
            .set_precipitation_evaluator(evaluator);
    }

    /// Installs or clears a custom [`TemperatureProvider`] (e.g., live sounding fetcher or closure).
    pub fn set_temperature_provider(&self, provider: Option<Arc<dyn TemperatureProvider>>) {
        self.state
            .borrow_mut()
            .viewport
            .set_temperature_provider(provider);
    }

    /// Returns the most recently evaluated [`AtmosphereSample`] at the camera's exact altitude.
    pub fn last_atmosphere_sample(&self) -> Option<AtmosphereSample> {
        self.state.borrow().viewport.last_atmosphere_sample()
    }

    /// Registers or replaces a UI overlay plugin on this [`EarthView`] component.
    pub fn register_overlay_plugin<P: EarthOverlayPlugin>(&self, plugin: P) {
        self.state.borrow_mut().register_overlay_plugin(plugin);
    }

    /// Removes a UI overlay plugin by `id`.
    pub fn remove_overlay_plugin(&self, id: &str) -> bool {
        self.state.borrow_mut().remove_overlay_plugin(id)
    }

    /// Enables or disables a UI overlay plugin by `id`.
    pub fn set_overlay_plugin_enabled(&self, id: &str, enabled: bool) -> bool {
        self.state
            .borrow_mut()
            .set_overlay_plugin_enabled(id, enabled)
    }

    /// Borrows inner state read-only.
    pub fn with_state<R>(&self, f: impl FnOnce(&EarthViewState) -> R) -> R {
        f(&self.state.borrow())
    }

    /// Borrows inner state mutably.
    pub fn with_state_mut<R>(&self, f: impl FnOnce(&mut EarthViewState) -> R) -> R {
        f(&mut self.state.borrow_mut())
    }

    /// Smoothly transits to any `(lat_deg, lon_deg)` point on Earth via a three-stage global
    /// pull-back, orbital/2D slew, and descent to `altitude_m` (defaulting to `75 m` when `None`,
    /// or the equivalent 2D zoom value in 2D map mode).
    pub fn fly_to(&self, lat_deg: f64, lon_deg: f64, altitude_m: Option<f64>) {
        self.state.borrow_mut().fly_to(lat_deg, lon_deg, altitude_m);
        self.emit_camera_change_if_needed();
    }

    /// Immediately jumps camera focus, range, heading, and pitch.
    pub fn jump_to(
        &self,
        lat_deg: f64,
        lon_deg: f64,
        range_m: f64,
        heading_deg: f64,
        tilt_deg: f64,
    ) {
        self.state
            .borrow_mut()
            .jump_to(lat_deg, lon_deg, range_m, heading_deg, tilt_deg);
        self.emit_camera_change_if_needed();
    }

    /// Immediately centers the Earth camera over `(lat_deg, lon_deg)` at `range_m`
    /// (preserving current range, heading, and tilt when `range_m` is `None`).
    pub fn center_on_coordinates(&self, lat_deg: f64, lon_deg: f64, range_m: Option<f64>) {
        if !lat_deg.is_finite() || !lon_deg.is_finite() {
            return;
        }
        {
            let mut st = self.state.borrow_mut();
            let target_range = range_m
                .filter(|r| r.is_finite() && *r > 0.0)
                .unwrap_or(st.orbit.range_m);
            let hdg = st.orbit.heading_deg;
            let tilt = st.orbit.tilt_deg;
            st.jump_to(lat_deg, lon_deg, target_range, hdg, tilt);
        }
        self.emit_camera_change_if_needed();
    }

    /// Probes the host computer's OS geolocation/GPS asynchronously on a background worker thread
    /// and immediately centers the Earth camera on the host coordinates once resolved during
    /// [`Self::step_frame`], ensuring frame 0 never stalls.
    pub fn center_on_host_location_async(
        &self,
        default_range_m: Option<f64>,
        allow_ip_fallback: bool,
    ) {
        self.spawn_host_location_probe(default_range_m, allow_ip_fallback, false);
    }

    /// Probes the host computer's OS geolocation/GPS asynchronously and smoothly flies the camera
    /// to the host coordinates once resolved during [`Self::step_frame`].
    pub fn fly_to_host_location_async(
        &self,
        default_range_m: Option<f64>,
        allow_ip_fallback: bool,
    ) {
        self.spawn_host_location_probe(default_range_m, allow_ip_fallback, true);
    }

    fn spawn_host_location_probe(
        &self,
        default_range_m: Option<f64>,
        allow_ip_fallback: bool,
        smooth_fly: bool,
    ) {
        let pending = Arc::clone(&self.state.borrow().pending_host_location);
        let tile_ready = Arc::clone(&self.state.borrow().tile_ready);
        strata_device::probe_os_geolocation_async(allow_ip_fallback, move |maybe_fix| {
            if let Some(fix) = maybe_fix {
                if fix.is_available {
                    if let Ok(mut slot) = pending.lock() {
                        *slot = Some((fix, default_range_m, smooth_fly));
                    }
                    tile_ready.store(true, Ordering::Release);
                }
            }
        });
    }

    /// Returns the most recently resolved host OS geolocation fix applied by
    /// [`Self::center_on_host_location_async`] or [`Self::fly_to_host_location_async`].
    pub fn last_host_location(&self) -> Option<strata_device::GeolocationInfo> {
        self.state.borrow().last_host_location.clone()
    }

    /// Applies a smooth exponential natural-log zoom step (`delta_ln < 0.0` zooms in;
    /// `delta_ln > 0.0` zooms out).
    pub fn zoom_by_ln(&self, delta_ln: f64) {
        self.state.borrow_mut().orbit.zoom_by_ln(delta_ln);
    }

    /// Applies a smooth exponential natural-log zoom step anchored toward component pixel `(x, y)`.
    pub fn zoom_at_screen_px(&self, delta_ln: f64, x: f64, y: f64) {
        self.state
            .borrow_mut()
            .orbit
            .zoom_at_screen_px(delta_ln, x, y);
    }

    pub fn pan_by_deg(&self, d_lat_deg: f64, d_lon_deg: f64) {
        {
            let mut st = self.state.borrow_mut();
            st.orbit.pan_by_deg(d_lat_deg, d_lon_deg);
            st.sync_camera();
        }
        self.emit_camera_change_if_needed();
    }

    pub fn orbit_by_deg(&self, d_heading_deg: f64, d_tilt_deg: f64) {
        {
            let mut st = self.state.borrow_mut();
            st.orbit.orbit_by_deg(d_heading_deg, d_tilt_deg);
            st.sync_camera();
        }
        self.emit_camera_change_if_needed();
    }

    /// Advances smooth damping, transitions, weather, ocean waves, and label updates by `dt_s` seconds.
    pub fn step_frame(&self, dt_s: f64) -> FrameOutcome {
        let outcome = self.state.borrow_mut().step_frame(dt_s);
        self.emit_camera_change_if_needed();
        outcome
    }

}
