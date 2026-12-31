use strata_render::camera64::DVec3;
use strata_render::overlay3d::{LabelAnchor, Overlay3D, OverlayPrimitive, OverlayTextStyle};
use strata_render::scene3d::{
    Camera3D, CloudShell3D, Material3D, Mesh3D, Scene3D, TexturedBatchMaterial3D, TexturedDraw3D,
    TexturedMaterial3D, Transform3D, UvTransform,
};
use strata_style::types::Color;

use crate::geodesy::{
    geodetic_to_ecef, resolve_tile_imagery, stabilized_surface_morph, tile_bounds, CameraPlacement,
    PatchBounds, TileKey, TileTextureResolution,
};
use crate::tiles::{TextureSlot, TileSource};

use super::buildings::push_footprints;
use super::config::{EarthInput, SurfaceMode};
use super::earth_scene::{EarthScene, FrameStats};
use super::graticule::push_graticule;
use super::patch::{
    celestial_bodies, horizontal_fov_deg, push_tile_patch, sky_gradient, surrounding_patches,
    tile_patch_span_deg, PatchFrame,
};

impl EarthScene {
    /// Rebuilds the scene for this frame.
    ///
    /// Tile resolution is pure and can be inspected through [`FrameStats`] and
    /// [`EarthScene::tile_resolutions`] without any GPU work.
    pub fn build(&mut self, input: &EarthInput, source: &mut dyn TileSource) {
        // Release the previous scene's shared texture handle so uploads below
        // mutate the registry in place instead of cloning the whole store.
        self.scene.set_textures(None);
        let placement = input.camera.placement();
        let mut stats = FrameStats::default();
        // The whole scene is authored relative to the focus point, so the
        // camera is too. This is the RTC contract: subtract in f64 first, then
        // let the f32 rasterizer work on small coordinates.
        let origin = geodetic_to_ecef(input.camera.focus);

        let mut scene = build_base_scene(input, &placement, origin);

        // 3. Terrain patches around the focus point. Patch size follows the
        // camera's ground coverage, so the frame budget and the rasterizer's
        // per-triangle clipping stay consistent at every zoom level.
        self.terrain.clear();
        self.buildings.clear();
        self.patches.clear();
        self.terrain.set_origin(origin);
        self.buildings.set_origin(origin);

        if input.layers.terrain {
            let effective_mode = input.effective_surface_mode();
            let with_skirts = input
                .terrain_skirts
                .unwrap_or(effective_mode == SurfaceMode::QuadtreeLod);
            match effective_mode {
                SurfaceMode::FlatPatches => {
                    self.build_flat_patches(input, source, origin, with_skirts, &mut stats);
                }
                SurfaceMode::SphericalGlobe => {
                    self.build_spherical_globe_patches(input, source, with_skirts, &mut stats);
                }
                SurfaceMode::QuadtreeLod => {
                    self.build_quadtree_lod_patches(input, source, origin, with_skirts, &mut stats);
                }
            }
        }

        // 4. Attach the whole terrain as one batched textured mesh, and all
        // buildings as one untextured mesh. Both buffers were filled above.
        self.attach_terrain_and_buildings(&mut scene, input, source, &mut stats);

        // 5. Retained GPU frame + geodetic EarthWorld compilation.
        let mut scene = self.attach_world_and_overlay(scene, input, source, &placement, origin, &mut stats);

        self.frame_width = input.viewport.width;
        self.frame_height = input.viewport.height;
        scene.set_textures(Some(self.tiles.store_arc()));
        self.rtc_origin = origin;
        self.scene = scene;
        self.stats = stats;
    }

    fn build_flat_patches(
        &mut self,
        input: &EarthInput,
        source: &mut dyn TileSource,
        origin: DVec3,
        with_skirts: bool,
        stats: &mut FrameStats,
    ) {
        let span_deg = tile_patch_span_deg(&input.camera, input.patch_scale);
        let bounds = surrounding_patches(input.camera.focus, span_deg);
        for mut patch in bounds {
            stats.tiles_requested += 1;
            let requested = patch.requested;
            let resolution = resolve_non_flooding(requested, source);
            record_tile_resolution_stat(resolution, stats);

            let (elevation, elev_tile) = resolve_elevation_non_flooding(requested, source);
            let (index_start, index_count) = push_tile_patch(
                &mut self.terrain,
                patch.bounds,
                input.tile_grid.max(2),
                elevation.as_ref(),
                elev_tile,
                with_skirts,
            );
            patch.resolution = resolution;
            patch.index_start = index_start;
            patch.index_count = index_count;

            if input.layers.buildings {
                push_footprints(
                    &mut self.buildings,
                    self.building_source.as_mut(),
                    origin,
                    patch.bounds,
                    elevation.as_ref(),
                    elev_tile,
                );
            }
            self.patches.push(patch);
        }
    }

    fn build_spherical_globe_patches(
        &mut self,
        input: &EarthInput,
        source: &mut dyn TileSource,
        with_skirts: bool,
        stats: &mut FrameStats,
    ) {
        let level = crate::geodesy::level_for_altitude(input.camera.altitude_m(), 2);
        let per_axis = 1u32 << level;
        let lon_span = 360.0 / per_axis as f64;
        let lat_span = 180.0 / per_axis as f64;
        for y in 0..per_axis {
            let lat1 = 90.0 - y as f64 * lat_span;
            let lat0 = lat1 - lat_span;
            for x in 0..per_axis {
                let lon0 = -180.0 + x as f64 * lon_span;
                let lon1 = lon0 + lon_span;
                let key = TileKey::new(level, x, y);
                let bounds =
                    if input.tile_projection == crate::geodesy::TileProjection::WebMercator {
                        crate::geodesy::tile_bounds_mercator(key)
                    } else {
                        PatchBounds {
                            lon0,
                            lon1,
                            lat0,
                            lat1,
                        }
                    };
                stats.tiles_requested += 1;
                let requested = key;
                let resolution = resolve_non_flooding(requested, source);
                record_tile_resolution_stat(resolution, stats);

                let (elevation, elev_tile) = resolve_elevation_non_flooding(requested, source);
                let (index_start, index_count) = push_tile_patch(
                    &mut self.terrain,
                    bounds,
                    input.tile_grid.max(2),
                    elevation.as_ref(),
                    elev_tile,
                    with_skirts,
                );
                self.patches.push(PatchFrame {
                    key,
                    requested,
                    bounds,
                    resolution,
                    index_start,
                    index_count,
                });
            }
        }
    }

    fn build_quadtree_lod_patches(
        &mut self,
        input: &EarthInput,
        source: &mut dyn TileSource,
        origin: DVec3,
        with_skirts: bool,
        stats: &mut FrameStats,
    ) {
        let mut leaves = Vec::new();
        let horizon_cull = input.low_level_state().map_2d_morph <= 1e-4;
        let elev_on = input.elevation_enabled
            && input.low_level_state().map_2d_morph < 0.99
            && input.camera.altitude_m() <= 350_000.0;
        let src_ro: &dyn TileSource = &*source;
        let raw_leaves = crate::geodesy::traverse_quadtree_lod_frustum6_with_relief(
            &input.camera,
            input
                .camera_up_ecef
                .map(|u| strata_render::camera64::DVec3::new(u[0], u[1], u[2])),
            input.viewport.width.max(1.0) as f64,
            input.viewport.height.max(1.0) as f64,
            input.sse_threshold.max(0.5),
            input.max_tile_level,
            input.tile_grid.max(2),
            horizon_cull,
            crate::geodesy::MAX_QUADTREE_LEAVES,
            input.tile_projection,
            crate::geodesy::IdleLodParams::inactive(),
            elev_on,
            0.0,
            |k| sample_cached_ancestor_relief(k, elev_on, src_ro),
        );
        for key in raw_leaves {
            let bounds = if input.tile_projection == crate::geodesy::TileProjection::WebMercator {
                crate::geodesy::tile_bounds_mercator(key)
            } else {
                tile_bounds(key)
            };
            leaves.push((key, bounds));
        }

        for (key, bounds) in leaves {
            stats.tiles_requested += 1;
            let requested = key;
            let resolution = resolve_non_flooding(requested, source);
            record_tile_resolution_stat(resolution, stats);

            let (elevation, elev_tile) = resolve_elevation_non_flooding(requested, source);
            let (index_start, index_count) = push_tile_patch(
                &mut self.terrain,
                bounds,
                input.tile_grid.max(2),
                elevation.as_ref(),
                elev_tile,
                with_skirts,
            );

            if input.layers.buildings {
                push_footprints(
                    &mut self.buildings,
                    self.building_source.as_mut(),
                    origin,
                    bounds,
                    elevation.as_ref(),
                    requested,
                );
            }

            self.patches.push(PatchFrame {
                key,
                requested,
                bounds,
                resolution,
                index_start,
                index_count,
            });
        }
    }

    fn attach_terrain_and_buildings(
        &mut self,
        scene: &mut Scene3D,
        input: &EarthInput,
        source: &mut dyn TileSource,
        stats: &mut FrameStats,
    ) {
        if let Some(geometry) = self.terrain.finish() {
            let mut batch = TexturedBatchMaterial3D::new();
            let fallback = self.tiles.fallback_texture();
            for patch in &self.patches {
                if let Some(resolution) = &patch.resolution {
                    let slot = TextureSlot {
                        key: resolution.source,
                        revision: 0,
                    };
                    let texture = match self.tiles.get(slot) {
                        Some(id) => Some(id),
                        None => match source.imagery(resolution.source) {
                            Ok(Some(image)) => self.tiles.ensure(slot, &image),
                            _ => None,
                        },
                    };
                    let (texture, tint) = match texture {
                        Some(id) => (id, Color::WHITE),
                        None => (fallback, input.fallback_tint),
                    };
                    let (u0, v0, u1, v1) = resolution.uv_rect;
                    batch.push(TexturedDraw3D::new(
                        TexturedMaterial3D::new(texture)
                            .with_uv_transform(UvTransform::from_sub_rect(
                                u0 as f32, v0 as f32, u1 as f32, v1 as f32,
                            ))
                            .with_tint(tint),
                        patch.index_start,
                        patch.index_count,
                    ));
                } else {
                    batch.push(TexturedDraw3D::new(
                        TexturedMaterial3D::new(fallback).with_tint(input.fallback_tint),
                        patch.index_start,
                        patch.index_count,
                    ));
                }
            }
            if !batch.is_empty() {
                scene.add_mesh(
                    Mesh3D::new(geometry, Material3D::TexturedBatch(batch))
                        .with_transform(Transform3D::default()),
                );
            }
        }
        if let Some(geometry) = self.buildings.finish() {
            scene.add_mesh(
                Mesh3D::new(
                    geometry,
                    Material3D::Standard {
                        color: Color::rgba(178, 184, 196, 255),
                        roughness: 0.8,
                        metalness: 0.0,
                        emissive: None,
                    },
                )
                .with_transform(Transform3D::default()),
            );
        }

        stats.terrain_triangles = self.terrain.triangle_count();
        stats.building_triangles = self.buildings.triangle_count();
        stats.draw_calls = self.patches.len() + usize::from(stats.building_triangles > 0);
    }

    fn attach_world_and_overlay(
        &mut self,
        mut scene: Scene3D,
        input: &EarthInput,
        source: &mut dyn TileSource,
        placement: &CameraPlacement,
        origin: DVec3,
        stats: &mut FrameStats,
    ) -> Scene3D {
        self.retained_geom_rev += 1;
        let (retained_frame, r_stats) =
            self.retained_builder
                .build_frame(input, source, self.retained_geom_rev, false);
        self.last_retained_stats = r_stats;
        self.retained_handle
            .update_terrain(std::sync::Arc::clone(&retained_frame));

        let low_state = input.low_level_state();
        let flat_t = low_state.local_25d_blend.max(low_state.map_2d_morph);
        let morph = stabilized_surface_morph(
            input.camera.focus,
            flat_t as f64,
            low_state.map_2d_morph as f64,
            input.tile_projection,
        );
        let elev_enabled = input.elevation_enabled;
        let rb_ref = &self.retained_builder;
        let dem_sampler = |lat: f64, lon: f64| -> f64 {
            if elev_enabled {
                rb_ref.sample_ground_elevation_m(lat, lon)
            } else {
                0.0
            }
        };

        let mut overlay = Overlay3D::new();
        if input.layers.graticule {
            push_graticule(
                &mut overlay,
                input.graticule_step_deg,
                origin,
                placement.eye.sub(origin),
            );
        }

        if let Ok(mut world_guard) = self.world.write() {
            if !world_guard.is_empty() {
                let cpu_meshes = world_guard.emit_cpu_meshes(
                    origin,
                    placement.eye,
                    input.viewport.height.max(1.0) as f64,
                    input.camera.fov_y_deg,
                    elev_enabled,
                    morph,
                    &dem_sampler,
                );
                for (geom, mat) in cpu_meshes {
                    let m3d = if mat.unlit {
                        Material3D::Basic { color: mat.color }
                    } else {
                        Material3D::Standard {
                            color: mat.color,
                            roughness: mat.roughness,
                            metalness: mat.metalness,
                            emissive: (mat.emissive.a() > 0.001).then_some(mat.emissive),
                        }
                    };
                    scene.meshes.push(Mesh3D::new(geom, m3d));
                    stats.draw_calls += 1;
                }

                if input.layers.labels {
                    for (id, obj) in world_guard.iter() {
                        if !obj.visible {
                            continue;
                        }
                        if let Some(ref text) = obj.label {
                            if !text.is_empty() {
                                if let Some(tf) = world_guard.resolve_object_transform(
                                    id,
                                    placement.eye,
                                    input.viewport.height.max(1.0) as f64,
                                    input.camera.fov_y_deg,
                                    elev_enabled,
                                    morph,
                                    &dem_sampler,
                                ) {
                                    let anchor = DVec3::new(
                                        tf.anchor_ecef[0],
                                        tf.anchor_ecef[1],
                                        tf.anchor_ecef[2],
                                    )
                                    .sub(origin);
                                    overlay.push(OverlayPrimitive::Label {
                                        anchor,
                                        text: text.clone(),
                                        style: OverlayTextStyle {
                                            color: obj.material.color,
                                            scale: 1,
                                        },
                                        placement: LabelAnchor::Above,
                                        leader: true,
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }

        stats.overlay_primitives = overlay.primitives.len();
        if !overlay.is_empty() {
            scene = scene.with_overlay(overlay);
        }

        scene.set_retained_terrain(Some(retained_frame));
        scene.set_retained_handle(Some(self.retained_handle.clone()));
        scene
    }
}

fn build_base_scene(input: &EarthInput, placement: &CameraPlacement, origin: DVec3) -> Scene3D {
    // 1. Camera. The engine camera declares a horizontal field of view, so
    // the plugin's vertical FOV is converted at this boundary.
    let aspect = (input.viewport.width / input.viewport.height.max(1.0)).max(0.01);
    let scene_camera = Camera3D::Perspective {
        fov_horizontal_deg: horizontal_fov_deg(placement.fov_y_deg, aspect as f64) as f32,
        near: placement.near_m as f32,
        far: placement.far_m as f32,
        position: placement.eye.sub(origin).as_f32(),
        target: placement.aim.sub(origin).as_f32(),
    };

    // 2. Background: daylight drives the sky ramp.
    let sky = sky_gradient(input.daylight);
    let mut scene = Scene3D::new();
    scene.camera = scene_camera;
    // Space lighting: a bright ambient fill plus a directional key from the
    // camera's side so terrain and buildings read without a sun shadow pass.
    scene.add_light(strata_render::scene3d::Light3D::Ambient {
        color: Color::rgba(150, 170, 200, 255),
        intensity: 0.25 + 0.2 * input.daylight.clamp(0.0, 1.0),
    });
    let key_dir = placement.eye.sub(placement.aim).normalize();
    scene.add_light(strata_render::scene3d::Light3D::Directional {
        position: [
            key_dir.x as f32 + 0.35,
            key_dir.y as f32 + 0.35,
            key_dir.z as f32 + 0.25,
        ],
        color: Color::rgba(255, 244, 214, 255),
        intensity: 0.15 + 0.2 * input.daylight.clamp(0.0, 1.0),
        cast_shadow: false,
    });
    scene = scene
        .with_background(sky)
        .with_camera_up(placement.up.as_f32().map(|v| v as f64));

    if input.layers.celestial {
        for body in celestial_bodies(input.sim_time_unix_s, input.daylight) {
            scene = scene.with_celestial(body);
        }
    }
    if input.layers.clouds {
        scene = scene.with_cloud_shell(CloudShell3D {
            centre: [0.0; 3],
            radius: 6_378_137.0 + 12_000.0,
            color: Color::rgba(255, 255, 255, 255),
            coverage: input.cloud_cover,
            opacity: 0.85,
        });
    }
    scene
}

fn record_tile_resolution_stat(resolution: Option<TileTextureResolution>, stats: &mut FrameStats) {
    if let Some(res) = resolution {
        if res.exact {
            stats.tiles_exact += 1;
        } else {
            stats.tiles_from_ancestor += 1;
        }
    }
}

fn resolve_non_flooding(
    requested: TileKey,
    src: &mut dyn TileSource,
) -> Option<TileTextureResolution> {
    if matches!(src.imagery(requested), Ok(Some(_))) {
        Some(TileTextureResolution {
            source: requested,
            exact: true,
            uv_rect: (0.0, 0.0, 1.0, 1.0),
        })
    } else {
        resolve_tile_imagery(requested, |candidate| {
            src.peek_cached_imagery(candidate).is_some()
        })
    }
}

fn resolve_elevation_non_flooding(
    requested: TileKey,
    src: &mut dyn TileSource,
) -> (Option<crate::tiles::TileElevation>, TileKey) {
    if let Ok(Some(elev)) = src.elevation(requested) {
        return (Some(elev), requested);
    }
    let mut probe = requested;
    if requested.level > 15 {
        let mut p15 = requested;
        while p15.level > 15 {
            p15 = match p15.parent() {
                Some(p) => p,
                None => break,
            };
        }
        probe = p15;
        if let Ok(Some(elev)) = src.elevation(p15) {
            return (Some(elev), p15);
        }
    }
    let mut anc = probe.parent();
    while let Some(a) = anc {
        if let Some(elev) = src.peek_cached_elevation(a) {
            return (Some(elev), a);
        }
        anc = a.parent();
    }
    (None, requested)
}

fn sample_cached_ancestor_relief(k: TileKey, elev_on: bool, src_ro: &dyn TileSource) -> f64 {
    if !elev_on {
        return 0.0;
    }
    let mut probe = k;
    loop {
        if let Some(e) = src_ro.peek_cached_elevation(probe) {
            if probe == k {
                return e.average_elevation_m();
            }
            let dl = k.level.saturating_sub(probe.level).min(24);
            let scale = (1u64 << dl) as f64;
            let dx = (k.x as u64).saturating_sub((probe.x as u64) << dl) as f64;
            let dy = (k.y as u64).saturating_sub((probe.y as u64) << dl) as f64;
            return e.average_elevation_in_uv_rect_m(
                (dx / scale).clamp(0.0, 1.0) as f32,
                (dy / scale).clamp(0.0, 1.0) as f32,
                ((dx + 1.0) / scale).clamp(0.0, 1.0) as f32,
                ((dy + 1.0) / scale).clamp(0.0, 1.0) as f32,
            );
        }
        let Some(parent) = probe.parent() else {
            break;
        };
        probe = parent;
    }
    0.0
}
