use strata_layout::Rect;
use strata_render::camera64::{Camera64, DVec3, RenderFrame64};
use strata_render::compositor::{DisplayList, DrawCommand};
use strata_render::rasterizer::FrameBuffer;
use strata_render::scene3d::{Camera3D, Material3D, Scene3D};
use strata_render::swapchain::{PresentError, SurfacePresenter};
use strata_render::terrain3d::MeshBuilder;

use crate::geodesy::{
    geodetic_to_ecef, stabilized_surface_morph, Geodetic, TileKey, TileTextureResolution,
};
use crate::tiles::{TileRegistry, TileSource};
use crate::world::{EarthObject, EarthObjectId, EarthWorld};

use super::buildings::BuildingSource;
use super::config::{EarthInput, EarthLowLevelState, SurfaceMode};
use super::patch::{horizontal_fov_deg, sky_gradient, PatchFrame};

/// Per-frame statistics, published for the budget report.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FrameStats {
    pub tiles_requested: usize,
    pub tiles_exact: usize,
    pub tiles_from_ancestor: usize,
    pub terrain_triangles: usize,
    pub building_triangles: usize,
    pub overlay_primitives: usize,
    /// Mesh draws submitted to the rasterizer: one per visible patch, plus one
    /// for all buildings.
    pub draw_calls: usize,
}

#[derive(Debug, Clone, PartialEq)]
struct RetainedLeafSig {
    mode: SurfaceMode,
    tile_grid: u32,
    max_tile_level: u8,
    sse_threshold: f64,
    with_skirts: bool,
    tile_projection: crate::geodesy::TileProjection,
    flat_q: u32,
    morph_q: u32,
    focus_lat_q: i64,
    focus_lon_q: i64,
    world_rev: u64,
    elevation_enabled: bool,
    leaves: Vec<TileKey>,
}

/// The planetary engine's reusable frame and geodetic [`EarthWorld`] builder.
#[derive(Debug)]
pub struct EarthScene {
    pub(super) scene: Scene3D,
    pub(super) world: std::sync::Arc<std::sync::RwLock<EarthWorld>>,
    pub(super) terrain: MeshBuilder,
    pub(super) buildings: MeshBuilder,
    pub(super) tiles: TileRegistry,
    pub(super) stats: FrameStats,
    pub(super) patches: Vec<PatchFrame>,
    pub(super) frame_width: f32,
    pub(super) frame_height: f32,
    pub(super) rtc_origin: DVec3,
    pub(super) building_source: Option<Box<dyn BuildingSource>>,
    pub(super) retained_builder: crate::worker::RetainedTerrainBuilder,
    pub(super) retained_handle: strata_render::scene3d::RetainedScene3D,
    pub(super) retained_geom_rev: u64,
    pub(super) last_retained_stats: crate::worker::RetainedBuildStats,
    last_retained_leaves: Option<RetainedLeafSig>,
}

impl Default for EarthScene {
    fn default() -> Self {
        Self::new()
    }
}

impl EarthScene {
    pub fn new() -> Self {
        let world = std::sync::Arc::new(std::sync::RwLock::new(EarthWorld::new()));
        let mut retained_builder = crate::worker::RetainedTerrainBuilder::new();
        retained_builder.set_deterministic_ids_for_cpu_scene();
        retained_builder.set_world(std::sync::Arc::clone(&world));
        Self {
            scene: Scene3D::new(),
            world,
            terrain: MeshBuilder::new(),
            buildings: MeshBuilder::new(),
            tiles: TileRegistry::new(),
            stats: FrameStats::default(),
            patches: Vec::new(),
            frame_width: 1440.0,
            frame_height: 900.0,
            rtc_origin: geodetic_to_ecef(Geodetic::default()),
            building_source: None,
            retained_builder,
            retained_handle: strata_render::scene3d::RetainedScene3D::new(
                strata_render::scene3d::RetainedCameraUniforms::default(),
            ),
            retained_geom_rev: 0,
            last_retained_stats: crate::worker::RetainedBuildStats::default(),
            last_retained_leaves: None,
        }
    }

    /// Number of tile images currently uploaded.
    pub fn uploaded_tiles(&self) -> usize {
        self.tiles.len()
    }

    /// Statistics for the most recent build.
    pub fn stats(&self) -> FrameStats {
        self.stats
    }

    pub(crate) fn internal_scene(&self) -> &Scene3D {
        &self.scene
    }

    /// The texture registry the renderer should sample from.
    pub fn tile_registry(&self) -> &TileRegistry {
        &self.tiles
    }

    /// The exact frame the renderer uses to project this scene's overlay.
    ///
    /// Building the frame from `EarthInput` directly can differ from this when
    /// the renderer re-derives the camera, so anchor maths should use this.
    pub fn renderer_overlay_frame(&self) -> RenderFrame64 {
        strata_render::rasterizer3d::overlay_frame(&self.scene, self.viewport_for_frame())
    }

    fn viewport_for_frame(&self) -> Rect {
        Rect::new(0.0, 0.0, self.frame_width, self.frame_height)
    }

    /// The f64 overlay frame matching the camera, for anchor projection.
    pub fn overlay_frame(&self, input: &EarthInput) -> RenderFrame64 {
        let placement = input.camera.placement();
        // Scene coordinates are relative to the focus point, so the frame's
        // camera must use the same origin.
        let origin = geodetic_to_ecef(input.camera.focus);
        let aspect = (input.viewport.width / input.viewport.height.max(1.0)).max(0.01);
        let camera = Camera64 {
            eye: placement.eye.sub(origin),
            target: placement.aim.sub(origin),
            up: placement.up,
            fov_horizontal_deg: horizontal_fov_deg(placement.fov_y_deg, aspect as f64),
            near: placement.near_m,
            far: placement.far_m,
        };
        RenderFrame64::from_camera(
            &camera,
            input.viewport.width as f64,
            input.viewport.height as f64,
        )
    }

    /// Returns the persistent [`strata_render::scene3d::RetainedScene3D`] handle owned by this scene.
    pub fn retained_scene(&self) -> strata_render::scene3d::RetainedScene3D {
        self.retained_handle.clone()
    }

    /// Returns cache hit/miss statistics from the latest retained terrain frame build.
    pub fn retained_stats(&self) -> crate::worker::RetainedBuildStats {
        self.last_retained_stats
    }

    /// GPU-first retained build that updates camera uniforms in O(1) when visible LOD leaves
    /// and world revision remain identical, and skips CPU [`MeshBuilder`] construction altogether.
    pub fn build_retained(&mut self, input: &EarthInput, source: &mut dyn TileSource) {
        let cam_u = crate::worker::RetainedTerrainBuilder::camera_from_input(input);
        let effective_mode = input.effective_surface_mode();
        let low_state = input.low_level_state();
        let flat_q = (low_state.local_25d_blend * 1024.0).round() as u32;
        let morph_q = (low_state.map_2d_morph * 1024.0).round() as u32;
        let (focus_lat_q, focus_lon_q) =
            if crate::geodesy::is_canonical_2d_morph(low_state.map_2d_morph as f64)
                && (low_state.local_25d_blend.max(low_state.map_2d_morph) as f64)
                    >= crate::geodesy::CANONICAL_2D_MORPH_THRESHOLD
            {
                (0, 0)
            } else if flat_q > 0 {
                (
                    (input.camera.focus.lat_deg * 1e5).round() as i64,
                    (input.camera.focus.lon_deg * 1e5).round() as i64,
                )
            } else {
                (0, 0)
            };
        let world_rev = self.world.read().map(|w| w.revision()).unwrap_or(0);
        let has_world = self.world.read().map(|w| !w.is_empty()).unwrap_or(false);
        if input.layers.terrain && effective_mode == SurfaceMode::QuadtreeLod {
            let is_canon_2d = crate::geodesy::is_canonical_2d_morph(low_state.map_2d_morph as f64)
                && (low_state.local_25d_blend.max(low_state.map_2d_morph) as f64)
                    >= crate::geodesy::CANONICAL_2D_MORPH_THRESHOLD;
            let elev_on =
                input.elevation_enabled && !is_canon_2d && input.camera.altitude_m() <= 350_000.0;
            let focus_elev = if elev_on {
                self.retained_builder.sample_ground_elevation_m(
                    input.camera.focus.lat_deg,
                    input.camera.focus.lon_deg,
                )
            } else {
                0.0
            };
            let src_ro: &dyn TileSource = &*source;
            let leaves = if is_canon_2d {
                crate::geodesy::traverse_quadtree_lod_2d_flat(
                    &input.camera,
                    input.viewport.width.max(1.0) as f64,
                    input.viewport.height.max(1.0) as f64,
                    input.sse_threshold,
                    input.max_tile_level,
                    input.tile_grid.max(2),
                    crate::geodesy::MAX_QUADTREE_LEAVES,
                    input.tile_projection,
                )
                .into_iter()
                .map(|(k, _)| k)
                .collect()
            } else {
                crate::geodesy::traverse_quadtree_lod_frustum6_with_relief(
                    &input.camera,
                    input
                        .camera_up_ecef
                        .map(|u| strata_render::camera64::DVec3::new(u[0], u[1], u[2])),
                    input.viewport.width.max(1.0) as f64,
                    input.viewport.height.max(1.0) as f64,
                    input.sse_threshold,
                    input.max_tile_level,
                    input.tile_grid.max(2),
                    low_state.map_2d_morph <= 1e-4,
                    crate::geodesy::MAX_QUADTREE_LEAVES,
                    input.tile_projection,
                    crate::geodesy::IdleLodParams::inactive(),
                    elev_on,
                    focus_elev,
                    |k| {
                        self.retained_builder
                            .tile_average_altitude_m(k, elev_on, src_ro)
                    },
                )
            };
            let with_skirts = input.terrain_skirts.unwrap_or(true);
            let sig = RetainedLeafSig {
                mode: effective_mode,
                tile_grid: input.tile_grid.max(2),
                max_tile_level: input.max_tile_level,
                sse_threshold: input.sse_threshold,
                with_skirts,
                tile_projection: input.tile_projection,
                flat_q,
                morph_q,
                focus_lat_q,
                focus_lon_q,
                world_rev,
                elevation_enabled: input.elevation_enabled,
                leaves,
            };
            if !has_world
                && self.last_retained_leaves.as_ref() == Some(&sig)
                && self.last_retained_stats.ancestor_fallbacks == 0
                && self.retained_builder.frame_cache_valid_for_fast_path(input)
                && self.retained_handle.snapshot_terrain().is_some()
            {
                self.retained_handle.update_camera(cam_u);
                self.last_retained_stats = crate::worker::RetainedBuildStats {
                    visible_tiles: sig.leaves.len(),
                    mesh_cache_hits: sig.leaves.len(),
                    mesh_cache_misses: 0,
                    texture_cache_hits: sig.leaves.len(),
                    texture_cache_misses: 0,
                    ancestor_fallbacks: 0,
                };
                self.scene
                    .set_retained_handle(Some(self.retained_handle.clone()));
                return;
            }
            self.last_retained_leaves = Some(sig);
        } else {
            self.last_retained_leaves = None;
        }

        self.retained_geom_rev += 1;
        let (frame, r_stats) =
            self.retained_builder
                .build_frame(input, source, self.retained_geom_rev, true);
        self.install_retained_frame(input, low_state, frame, r_stats);
    }

    /// Synchronously builds and installs an immediate Frame-0 root-tile + procedural
    /// skybox frame without spawning tile/environment background workers or waiting
    /// for network imagery. Intended for eliminating first-frame stalls at startup.
    pub fn bootstrap_frame_zero(
        &mut self,
        input: &EarthInput,
        source: Option<&dyn TileSource>,
    ) -> std::sync::Arc<strata_render::scene3d::RetainedTerrainFrame> {
        self.last_retained_leaves = None;
        self.retained_geom_rev += 1;
        let (frame, stats) = crate::worker::RetainedTerrainBuilder::build_frame_zero_bootstrap(
            input,
            source,
            self.retained_builder.plugins(),
        );
        self.install_retained_frame(
            input,
            input.low_level_state(),
            std::sync::Arc::clone(&frame),
            stats,
        );
        frame
    }

    fn install_retained_frame(
        &mut self,
        input: &EarthInput,
        low_state: EarthLowLevelState,
        frame: std::sync::Arc<strata_render::scene3d::RetainedTerrainFrame>,
        stats: crate::worker::RetainedBuildStats,
    ) {
        self.last_retained_stats = stats;
        self.retained_handle
            .update_terrain(std::sync::Arc::clone(&frame));
        let mut scene = Scene3D::new()
            .with_background(sky_gradient(input.daylight))
            .with_retained_terrain(frame)
            .with_retained_handle(self.retained_handle.clone());
        let morph = stabilized_surface_morph(
            input.camera.focus,
            low_state.local_25d_blend.max(low_state.map_2d_morph) as f64,
            low_state.map_2d_morph as f64,
            input.tile_projection,
        );
        let placement = input.camera.placement_for_morph(morph, None);
        let origin = geodetic_to_ecef(input.camera.focus);
        let aspect = (input.viewport.width / input.viewport.height.max(1.0)).max(0.01);
        scene.camera = Camera3D::Perspective {
            fov_horizontal_deg: horizontal_fov_deg(placement.fov_y_deg, aspect as f64) as f32,
            near: placement.near_m as f32,
            far: placement.far_m as f32,
            position: placement.eye.sub(origin).as_f32(),
            target: placement.aim.sub(origin).as_f32(),
        };
        self.frame_width = input.viewport.width;
        self.frame_height = input.viewport.height;
        self.rtc_origin = origin;
        self.scene = scene;
    }

    /// Terrain patches built during the most recent frame, in draw order.
    pub fn patches(&self) -> &[PatchFrame] {
        &self.patches
    }

    /// Tile resolutions computed during the most recent build, one per patch
    /// that had usable imagery.
    pub fn tile_resolutions(&self) -> Vec<(TileKey, TileTextureResolution)> {
        self.patches
            .iter()
            .filter_map(|p| p.resolution.as_ref().map(|r| (p.key, *r)))
            .collect()
    }

    /// Whether any built tile quad is a usable texture target. A tile quad is
    /// only attached when its image is uploaded, so `false` means imagery is
    /// still missing for every visible tile.
    pub fn has_textured_geometry(&self) -> bool {
        let fallback = self.tiles.fallback_texture();
        self.scene.meshes.iter().any(|mesh| match &mesh.material {
            Material3D::Textured(material) => material.texture != fallback,
            Material3D::TexturedBatch(batch) => batch
                .draws
                .iter()
                .any(|draw| draw.material.texture != fallback),
            _ => false,
        })
    }

    /// Registers the building footprint provider. Without one, no buildings are
    /// generated even when `layers.buildings` is on.
    pub fn set_building_source(&mut self, source: Option<Box<dyn BuildingSource>>) {
        self.building_source = source;
    }

    /// Borrows the geodetic [`EarthWorld`] owned by this scene.
    pub fn world<R>(&self, f: impl FnOnce(&EarthWorld) -> R) -> R {
        let guard = self.world.read().expect("EarthWorld lock poisoned");
        f(&guard)
    }

    /// Mutates the geodetic [`EarthWorld`] owned by this scene.
    pub fn world_mut<R>(&mut self, f: impl FnOnce(&mut EarthWorld) -> R) -> R {
        let mut guard = self.world.write().expect("EarthWorld lock poisoned");
        f(&mut guard)
    }

    /// Spawns a geodetic [`EarthObject`] into this scene's [`EarthWorld`].
    pub fn spawn_object(&mut self, object: EarthObject) -> EarthObjectId {
        self.world_mut(|w| w.spawn(object))
    }

    /// Removes a geodetic [`EarthObject`] by ID, returning `true` if it existed.
    pub fn remove_object(&mut self, id: EarthObjectId) -> bool {
        self.world_mut(|w| w.remove(id))
    }

    /// Clears all geodetic [`EarthObject`]s from this scene's [`EarthWorld`].
    pub fn clear_objects(&mut self) {
        self.world_mut(|w| w.clear());
    }

    pub fn register_mesh_handle(
        &mut self,
        geometry: crate::world::EarthGeometry,
    ) -> crate::scene_graph::MeshHandle {
        self.world_mut(|w| w.register_mesh_handle(geometry))
    }

    pub fn register_material(
        &mut self,
        material: crate::scene_graph::PbrMaterial,
    ) -> crate::scene_graph::MaterialHandle {
        self.world_mut(|w| w.register_material(material))
    }

    pub fn spawn_entity(
        &mut self,
        transform: crate::scene_graph::GeoTransform,
        kind: crate::scene_graph::EntityKind,
    ) -> crate::scene_graph::EntityId {
        self.world_mut(|w| w.spawn_entity(transform, kind))
    }

    pub fn spawn_group(
        &mut self,
        transform: crate::scene_graph::GeoTransform,
    ) -> crate::scene_graph::EntityId {
        self.world_mut(|w| w.spawn_group(transform))
    }

    pub fn spawn_mesh(
        &mut self,
        transform: crate::scene_graph::GeoTransform,
        mesh: crate::scene_graph::MeshHandle,
        material: crate::scene_graph::MaterialHandle,
    ) -> crate::scene_graph::EntityId {
        self.world_mut(|w| w.spawn_mesh(transform, mesh, material))
    }

    pub fn spawn_assembly(
        &mut self,
        transform: crate::scene_graph::GeoTransform,
        parts: Vec<crate::scene_graph::EntityPart>,
    ) -> crate::scene_graph::EntityId {
        self.world_mut(|w| w.spawn_assembly(transform, parts))
    }

    pub fn spawn_polyline(
        &mut self,
        polyline: crate::scene_graph::GeoPolyline,
    ) -> crate::scene_graph::EntityId {
        self.world_mut(|w| w.spawn_polyline(polyline))
    }

    pub fn spawn_marker(
        &mut self,
        transform: crate::scene_graph::GeoTransform,
        marker: crate::scene_graph::GeoMarker,
    ) -> crate::scene_graph::EntityId {
        self.world_mut(|w| w.spawn_marker(transform, marker))
    }

    pub fn set_parent(
        &mut self,
        child: crate::scene_graph::EntityId,
        parent: Option<crate::scene_graph::EntityId>,
    ) -> bool {
        self.world_mut(|w| w.set_parent(child, parent))
    }

    pub fn remove_entity(&mut self, id: crate::scene_graph::EntityId) -> bool {
        self.world_mut(|w| w.remove_entity(id))
    }

    /// Converts the current 3D scene into a compositor `DrawViewport3D` command.
    pub fn to_draw_command(&self, bounds: Rect) -> DrawCommand {
        DrawCommand::DrawViewport3D {
            bounds,
            scene: std::sync::Arc::new(self.scene.clone()),
        }
    }

    /// Appends the viewport draw command for the current scene to a display list.
    pub fn append_to_display_list(&self, list: &mut DisplayList, bounds: Rect) {
        list.push(self.to_draw_command(bounds));
    }

    /// Software-rasterizes the current 3D scene into an offscreen RGBA framebuffer.
    pub fn render_to_framebuffer(&self, width: u32, height: u32) -> FrameBuffer {
        let width = width.max(1);
        let height = height.max(1);
        let mut fb = FrameBuffer::new(width as usize, height as usize);
        let mut dl = DisplayList::new();
        self.append_to_display_list(&mut dl, Rect::new(0.0, 0.0, width as f32, height as f32));
        fb.execute_display_list(&dl);
        fb
    }

    /// Presents the rendered scene to an abstract surface presenter.
    pub fn present_to_surface(
        &self,
        presenter: &mut dyn SurfacePresenter,
    ) -> Result<(), PresentError> {
        self.present_to_surface_with_damage(presenter, None)
    }

    /// Presents the rendered scene to an abstract surface presenter with optional damage clipping.
    pub fn present_to_surface_with_damage(
        &self,
        presenter: &mut dyn SurfacePresenter,
        damage: Option<Rect>,
    ) -> Result<(), PresentError> {
        let (width, height) = presenter.surface_size();
        let width = width.max(1);
        let height = height.max(1);
        let fb = self.render_to_framebuffer(width, height);
        presenter.present(&fb, damage)
    }
}
