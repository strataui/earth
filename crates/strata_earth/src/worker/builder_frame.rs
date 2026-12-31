use crate::geodesy::{is_canonical_2d_morph, level_for_altitude, tile_bounding_sphere, tile_bounds, tile_bounds_mercator, traverse_quadtree_lod_2d_flat, traverse_quadtree_lod_frustum6_with_relief, wgs84, Frustum6, LocalFrame, PatchBounds, TileKey, TileProjection, CANONICAL_2D_MORPH_THRESHOLD, MAX_QUADTREE_LEAVES};
use crate::plugins::{EarthDynamicOverlayContext, EarthOceanContext, EarthParticleContext, EarthPluginFrameContext, EarthPluginHooks, EarthTextureInjector, EarthTileBuildContext, EarthWorldBuildContext, IndexedTileImagery, OceanWavesPlugin};
use crate::scene::{requested_tile, surrounding_patches, tile_patch_span_deg, EarthInput, EarthLowLevelState, SurfaceMode};
use crate::tiles::{TileElevation, TileSource};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};
use strata_render::camera64::DVec3;
use strata_render::scene3d::{RetainedTerrainFrame, RetainedTileInstance, RetainedTileMesh, RetainedTileTexture, TileKeyId};
use super::types::{evaluate_base_weather_snapshot, hash_elevation_64, flat_patch_key_id, RetainedBuildStats, TerrainBuildDebugSummary, stabilized_morph_params, mesh_morph_signature};
use super::elevation::{GroundElevSnapshot, record_frame_elevation};
use super::builder::RetainedTerrainBuilder;
use super::dynamic_meshes::{has_resident_ancestor, find_resident_ancestor, build_buildings_dynamic_mesh, build_graticule_dynamic_mesh};

impl RetainedTerrainBuilder {
    /// Builds a [`RetainedTerrainFrame`] with an optional progressive idle high-res refinement
    /// factor (`0.0` = normal moving LOD; `0.5..=1.0` = deeper gaze-centered idle refinement
    /// when `input.idle_high_res.enabled` is `true`).
    pub fn build_frame_with_idle(
        &mut self,
        input: &EarthInput,
        source: &mut dyn TileSource,
        geometry_revision: u64,
        allow_ancestor_mesh_fallback: bool,
        idle_factor: f32,
    ) -> (Arc<RetainedTerrainFrame>, RetainedBuildStats) {
        let build_start = Instant::now();
        self.frame_build_instant = build_start;
        self.cur_frame_leaf_imagery.clear();
        self.active_crossfade_duration =
            if input.tile_crossfade_enabled && input.tile_crossfade_ms > 0 {
                Some(Duration::from_millis(
                    input.tile_crossfade_ms.clamp(30, 2_000) as u64,
                ))
            } else {
                self.tile_imagery_crossfade.clear();
                None
            };
        self.frame_counter = self.frame_counter.wrapping_add(1);
        self.last_build_debug = TerrainBuildDebugSummary {
            elevation_enabled: input.elevation_enabled,
            ..Default::default()
        };
        self.last_plugin_rev = self.plugins.revision();
        self.last_ocean_waves = input.ocean_waves.clone();
        source.begin_frame(input.camera.focus, input.camera.altitude_m());
        let ll = input.low_level_state();
        let ground_elev_focus = if input.elevation_enabled {
            self.sample_ground_elevation_m(input.camera.focus.lat_deg, input.camera.focus.lon_deg)
        } else {
            0.0
        };
        let weather_snapshot = evaluate_base_weather_snapshot(
            input,
            ground_elev_focus,
            self.weather_provider.as_ref(),
            Some(&self.live_weather),
        );
        let frame_ctx = EarthPluginFrameContext {
            input,
            low_level: ll,
            altitude_m: input.camera.altitude_m(),
            ground_elevation_m: ground_elev_focus,
            time_s: input.weather.weather_time_s,
            overlay_rev: self.weather_rev.wrapping_add(1),
            is_dragging: false,
            weather_snapshot,
        };
        let camera = Self::camera_from_input_with_plugins_weather_and_ground(
            input,
            &self.plugins,
            input.weather.weather_time_s,
            self.weather_rev.wrapping_add(1),
            false,
            weather_snapshot,
            ground_elev_focus,
        );
        let (environment, sat_elements) = self.resolve_environment_assets(input, &frame_ctx);
        let mut stats = RetainedBuildStats::default();
        let mut meshes_out = Vec::new();
        let mut instances_out = Vec::new();
        let mut textures_out = Vec::new();
        let mut seen_tex_ids = HashSet::new();
        let mut seen_mesh_keys = HashSet::new();
        let mut frame_elevs: HashMap<TileKey, (u64, Arc<TileElevation>)> = HashMap::new();
        let mut loaded_imagery: HashMap<TileKey, Arc<RetainedTileTexture>> = HashMap::new();
        let mut emitted_meta: Vec<(TileKey, TileKeyId, PatchBounds, bool, bool)> = Vec::new();
        let mut visible_leaves: Vec<TileKey> = Vec::new();

        let effective_mode = ll.active_surface_mode;
        let grid = input.tile_grid.max(2);
        let with_skirts = input
            .terrain_skirts
            .unwrap_or(effective_mode == SurfaceMode::QuadtreeLod);
        let fallback_tint = [
            input.fallback_tint.r(),
            input.fallback_tint.g(),
            input.fallback_tint.b(),
            input.fallback_tint.a(),
        ];
        let tile_hooks_active = self.plugins.has_tile_hooks();


        if input.layers.terrain {
            match effective_mode {
                SurfaceMode::QuadtreeLod => {
                    self.build_quadtree_terrain(
                        input,
                        ll,
                        grid,
                        with_skirts,
                        ground_elev_focus,
                        fallback_tint,
                        tile_hooks_active,
                        allow_ancestor_mesh_fallback,
                        idle_factor,
                        source,
                        &mut stats,
                        &mut meshes_out,
                        &mut instances_out,
                        &mut textures_out,
                        &mut seen_tex_ids,
                        &mut seen_mesh_keys,
                        &mut frame_elevs,
                        &mut loaded_imagery,
                        &mut emitted_meta,
                        &mut visible_leaves,
                    );
                }
                SurfaceMode::FlatPatches | SurfaceMode::SphericalGlobe => {
                    self.build_patch_or_globe_terrain(
                        input,
                        ll,
                        effective_mode,
                        grid,
                        with_skirts,
                        ground_elev_focus,
                        fallback_tint,
                        tile_hooks_active,
                        source,
                        &mut stats,
                        &mut meshes_out,
                        &mut instances_out,
                        &mut textures_out,
                        &mut seen_tex_ids,
                        &mut seen_mesh_keys,
                        &mut frame_elevs,
                        &mut loaded_imagery,
                        &mut emitted_meta,
                        &mut visible_leaves,
                    );
                }
            }
        }

        source.end_frame();
        std::mem::swap(
            &mut self.prev_frame_leaf_imagery,
            &mut self.cur_frame_leaf_imagery,
        );
        self.tile_imagery_crossfade
            .retain(|k, _| self.prev_frame_leaf_imagery.contains_key(k));
        self.prune_lru_caches();

        // Mid-work Stage 5: per-tile instance & procedural texture injection.
        if tile_hooks_active && !instances_out.is_empty() {
            let ctxs: Vec<EarthTileBuildContext<'_>> = emitted_meta
                .iter()
                .map(
                    |&(key, key_id, bounds, want_night_tiles, elevation_enabled)| {
                        EarthTileBuildContext {
                            input,
                            key,
                            key_id,
                            bounds,
                            want_night_tiles,
                            elevation_enabled,
                        }
                    },
                )
                .collect();
            let mut injector = EarthTextureInjector {
                textures_out: &mut textures_out,
                seen_tex_ids: &mut seen_tex_ids,
                cache: &mut self.plugin_textures,
                next_tex_id: &mut self.next_tex_id,
                frame_counter: self.frame_counter,
            };
            self.plugins
                .run_tile_instance_batch(&ctxs, &mut instances_out, &mut injector);
        }

        // Publish updated ground elevation snapshot prior to WORLD_BUILD and DYNAMIC_OVERLAYS
        // so both ocean shorelines and custom 3D placement plugins observe exact frame heights.
        let patches: Vec<(TileKey, u64, Arc<TileElevation>)> = frame_elevs
            .into_iter()
            .map(|(k, (h, arc))| (k, h, arc))
            .collect();
        if self.cached_elev_arcs.len() > 512 {
            let keep: HashSet<TileKey> = patches.iter().map(|(k, _, _)| *k).collect();
            self.cached_elev_arcs.retain(|k, _| keep.contains(k));
        }
        let ground_snap_val = Arc::new(GroundElevSnapshot::from_patches(
            input.tile_projection,
            patches,
        ));
        let snap_hash = if input.elevation_enabled {
            ground_snap_val.content_hash()
        } else {
            0
        };
        if snap_hash != self.last_elev_content_hash {
            self.last_elev_content_hash = snap_hash;
            self.elev_rev = self.elev_rev.wrapping_add(1);
        }
        if input.elevation_enabled {
            if let Some(ref snap_lock) = self.ground_snapshot {
                let next_arc = Arc::clone(&ground_snap_val);
                let old = if let Ok(mut guard) = snap_lock.write() {
                    Some(std::mem::replace(&mut *guard, next_arc))
                } else {
                    None
                };
                drop(old);
            }
        }

        let mut dynamic_meshes = Vec::new();
        let hooks = self.plugins.active_hooks();
        let want_surface_field = self.surface_distance_enabled.load(Ordering::Acquire);
        let need_imagery_index = hooks
            .intersects(EarthPluginHooks::WORLD_BUILD | EarthPluginHooks::OCEAN)
            || want_surface_field;
        let indexed_imagery = if need_imagery_index {
            let mut tiles: Vec<(TileKey, Arc<RetainedTileTexture>)> =
                loaded_imagery.into_iter().collect();
            tiles.sort_by_key(|(k, _)| (std::cmp::Reverse(k.level), k.x, k.y));
            let indexed = Arc::new(IndexedTileImagery::from_tiles(input.tile_projection, tiles));
            self.surface_distance_store
                .publish_imagery_if_changed(&indexed);
            Some(indexed)
        } else {
            None
        };

        let sdf_updated = self.update_coastal_sdf_for_frame(
            input,
            ll,
            idle_factor,
            hooks,
            want_surface_field,
            &ground_snap_val,
            indexed_imagery.as_ref(),
        );
        if hooks.intersects(EarthPluginHooks::WORLD_BUILD) {
            let mut world_ctx = EarthWorldBuildContext {
                input,
                camera: &camera,
                low_level: ll,
                visible_leaves: &visible_leaves,
                meshes: &mut meshes_out,
                instances: &mut instances_out,
                textures: &mut textures_out,
                dynamic_meshes: &mut dynamic_meshes,
                ground_snapshot: Some(&ground_snap_val),
                imagery_snapshot: None,
                indexed_imagery: indexed_imagery.as_deref(),
                coastal_sdf_handled_off_thread: true,
                tex_seen_ids: &mut seen_tex_ids,
                plugin_tex_cache: &mut self.plugin_textures,
                next_tex_id: &mut self.next_tex_id,
                frame_counter: self.frame_counter,
            };
            self.plugins.run_world_build(&mut world_ctx);
        }

        let flat_t = ll.local_25d_blend.max(ll.map_2d_morph);
        self.weather_rev = self.weather_rev.wrapping_add(1);
        if hooks.intersects(EarthPluginHooks::DYNAMIC_OVERLAYS) {
            let mut dyn_ctx = EarthDynamicOverlayContext {
                input,
                low_level: ll,
                flat_t,
                time_s: input.weather.weather_time_s,
                overlay_rev: self.weather_rev,
                satellite_elements: &sat_elements,
                weather_ids: &mut self.weather_ids,
                ground_snapshot: self.ground_snapshot.as_deref(),
            };
            self.plugins
                .run_dynamic_overlays(&mut dyn_ctx, &mut dynamic_meshes);
        }

        let mut particle_layers = Vec::new();
        let mut particle_textures = Vec::new();
        if self.include_particles && hooks.intersects(EarthPluginHooks::PARTICLES) {
            let mut p_ctx = EarthParticleContext {
                input,
                low_level: ll,
                time_s: input.weather.weather_time_s,
                weather_snapshot,
                ground_snapshot: self.ground_snapshot.as_deref(),
            };
            self.plugins.run_particle_layers(
                &mut p_ctx,
                &mut particle_layers,
                &mut particle_textures,
            );
        }

        let ocean = if (self.include_ocean || sdf_updated)
            && ll.map_2d_morph <= 0.05
            && hooks.intersects(EarthPluginHooks::OCEAN)
        {
            let mut o_ctx = EarthOceanContext {
                input,
                low_level: ll,
                time_s: input.weather.weather_time_s,
                overlay_rev: self.weather_rev,
                weather_snapshot,
                ground_snapshot: self.ground_snapshot.as_deref(),
            };
            self.plugins.run_ocean_surface(&mut o_ctx).map(Arc::new)
        } else {
            None
        };

        let morph = stabilized_morph_params(
            input.camera.focus,
            flat_t as f64,
            ll.map_2d_morph as f64,
            input.tile_projection,
        );
        let eye_dvec = DVec3::new(camera.eye_ecef[0], camera.eye_ecef[1], camera.eye_ecef[2]);
        if input.layers.buildings {
            let built_buildings = if let Some(ref mut bsrc) = self.building_source {
                build_buildings_dynamic_mesh(
                    self.dynamic_mesh_id_base + 1,
                    self.frame_counter,
                    input,
                    morph,
                    &emitted_meta,
                    &ground_snap_val,
                    bsrc.as_mut(),
                )
            } else {
                None
            };
            if let Some(ref slot) = self.last_buildings_mesh {
                if let Ok(mut guard) = slot.write() {
                    *guard = built_buildings.clone();
                }
            }
            if let Some(m) = built_buildings {
                dynamic_meshes.push(m);
            }
        } else if let Some(ref slot) = self.last_buildings_mesh {
            if let Ok(mut guard) = slot.write() {
                *guard = None;
            }
        }
        if input.layers.graticule && !self.plugins.list_ids().is_empty() {
            if let Some(grat) = build_graticule_dynamic_mesh(
                self.dynamic_mesh_id_base + 2,
                self.frame_counter,
                input,
                morph,
                eye_dvec,
            ) {
                dynamic_meshes.push(grat);
            }
        }
        let (geo_mesh_assets, geo_instances, geo_revision) = if let Ok(mut w) = self.world.write() {
            if w.is_empty() {
                (Arc::default(), Arc::default(), w.revision())
            } else {
                let (assets, insts) = w.compile_retained(
                    eye_dvec,
                    input.viewport.height.max(1.0) as f64,
                    input.camera.fov_y_deg,
                    input.elevation_enabled,
                    morph,
                    &|lat, lon| {
                        if input.elevation_enabled {
                            ground_snap_val.sample_elevation_m(lat, lon)
                        } else {
                            0.0
                        }
                    },
                );
                (assets, insts, w.revision())
            }
        } else {
            (Arc::default(), Arc::default(), 0)
        };

        stats.visible_tiles = instances_out.len();
        self.last_build_debug.visible_tiles = instances_out.len();
        if !visible_leaves.is_empty() {
            let mut min_z = u8::MAX;
            let mut max_z = 0u8;
            for leaf in &visible_leaves {
                min_z = min_z.min(leaf.level);
                max_z = max_z.max(leaf.level);
            }
            self.last_build_debug.visible_min_z = min_z;
            self.last_build_debug.visible_max_z = max_z;
        }
        self.last_build_debug.last_build_ms = build_start.elapsed().as_secs_f32() * 1000.0;
        (
            Arc::new(RetainedTerrainFrame {
                camera,
                geometry_revision,
                geo_revision,
                meshes: meshes_out,
                instances: instances_out,
                textures: textures_out,
                dynamic_meshes,
                geo_mesh_assets,
                geo_instances,
                line_batches: Arc::default(),
                particle_layers: Arc::new(particle_layers),
                particle_textures: Arc::new(particle_textures),
                ocean,
                environment,
            }),
            stats,
        )
    }


    #[allow(clippy::too_many_arguments)]
    fn build_quadtree_terrain(
        &mut self,
        input: &EarthInput,
        ll: EarthLowLevelState,
        grid: u32,
        with_skirts: bool,
        ground_elev_focus: f64,
        fallback_tint: [f32; 4],
        tile_hooks_active: bool,
        allow_ancestor_mesh_fallback: bool,
        idle_factor: f32,
        source: &mut dyn TileSource,
        stats: &mut RetainedBuildStats,
        meshes_out: &mut Vec<Arc<RetainedTileMesh>>,
        instances_out: &mut Vec<RetainedTileInstance>,
        textures_out: &mut Vec<Arc<RetainedTileTexture>>,
        seen_tex_ids: &mut HashSet<u64>,
        seen_mesh_keys: &mut HashSet<TileKeyId>,
        frame_elevs: &mut HashMap<TileKey, (u64, Arc<TileElevation>)>,
        loaded_imagery: &mut HashMap<TileKey, Arc<RetainedTileTexture>>,
        emitted_meta: &mut Vec<(TileKey, TileKeyId, PatchBounds, bool, bool)>,
        visible_leaves: &mut Vec<TileKey>,
    ) {
        let morph = stabilized_morph_params(
            input.camera.focus,
            (ll.local_25d_blend.max(ll.map_2d_morph)) as f64,
            ll.map_2d_morph as f64,
            input.tile_projection,
        );
        let morph_sig = mesh_morph_signature(morph);
        let horizon_cull = ll.map_2d_morph <= 1e-4;
        let up_override = if ll.map_2d_morph > 1e-4 {
            None
        } else {
            input.camera_up_ecef.map(|u| DVec3::new(u[0], u[1], u[2]))
        };
        let is_flat_2d = is_canonical_2d_morph(ll.map_2d_morph as f64)
            && (ll.local_25d_blend.max(ll.map_2d_morph) as f64)
                >= CANONICAL_2D_MORPH_THRESHOLD;
        let eff_elev_enabled = input.elevation_enabled
            && !is_flat_2d
            && input.camera.altitude_m() <= 350_000.0;
        let idle_lod = input.idle_high_res.to_lod_params(idle_factor);
        let leaf_items: Vec<(TileKey, i32)> = if is_flat_2d {
            let eff_sse = if idle_lod.is_active() {
                (input.sse_threshold * idle_lod.sse_scale).max(0.5)
            } else {
                input.sse_threshold
            };
            let leaf_cap = MAX_QUADTREE_LEAVES
                + if idle_lod.is_active() {
                    idle_lod.extra_leaves
                } else {
                    0
                };
            traverse_quadtree_lod_2d_flat(
                &input.camera,
                input.viewport.width.max(1.0) as f64,
                input.viewport.height.max(1.0) as f64,
                eff_sse,
                input.max_tile_level,
                grid,
                leaf_cap,
                input.tile_projection,
            )
        } else {
            let src_ro: &dyn TileSource = &*source;
            traverse_quadtree_lod_frustum6_with_relief(
                &input.camera,
                up_override,
                input.viewport.width.max(1.0) as f64,
                input.viewport.height.max(1.0) as f64,
                input.sse_threshold,
                input.max_tile_level,
                grid,
                horizon_cull,
                MAX_QUADTREE_LEAVES,
                input.tile_projection,
                idle_lod,
                eff_elev_enabled,
                if eff_elev_enabled {
                    ground_elev_focus
                } else {
                    0.0
                },
                |k| self.tile_average_altitude_m(k, eff_elev_enabled, src_ro),
            )
            .into_iter()
            .map(|k| (k, 0))
            .collect()
        };
        let cam_placement = input.camera.placement_with_up(up_override);
        let cam_eye_ecef = cam_placement.eye;
        let cam_forward_ecef = cam_placement.aim.sub(cam_placement.eye).normalize();
        let focus_east = LocalFrame::at(morph.focus.lat_deg, morph.focus.lon_deg).east;
        let world_circ = 2.0 * std::f64::consts::PI * wgs84::A;
        let mut leaf_flags: Vec<(bool, bool)> =
            vec![(false, eff_elev_enabled); leaf_items.len()];
        if tile_hooks_active && !leaf_items.is_empty() {
            let mut ctxs: Vec<EarthTileBuildContext<'_>> = leaf_items
                .iter()
                .map(|&(leaf, _)| {
                    let bounds = match input.tile_projection {
                        TileProjection::WebMercator => tile_bounds_mercator(leaf),
                        TileProjection::Geographic4326 => tile_bounds(leaf),
                    };
                    EarthTileBuildContext {
                        input,
                        key: leaf,
                        key_id: TileKeyId::quadtree(leaf.level, leaf.x, leaf.y),
                        bounds,
                        want_night_tiles: false,
                        elevation_enabled: eff_elev_enabled,
                    }
                })
                .collect();
            self.plugins.run_tile_begin_batch(&mut ctxs);
            for (dst, c) in leaf_flags.iter_mut().zip(ctxs.iter()) {
                *dst = (c.want_night_tiles, c.elevation_enabled);
            }
        }
        let (mut working_elevs, any_missing_elev, any_coarse_elev) = self
            .resolve_quadtree_elevations(
                &leaf_items,
                &leaf_flags,
                grid,
                is_flat_2d,
                source,
                frame_elevs,
            );
        self.fill_missing_and_stitch_elevations(
            grid,
            is_flat_2d,
            any_missing_elev,
            any_coarse_elev,
            ground_elev_focus,
            source,
            &mut working_elevs,
            frame_elevs,
        );
        self.apply_dem_morph_pass(
            grid,
            is_flat_2d,
            input.elevation_enabled,
            &mut working_elevs,
            frame_elevs,
        );
        let mut emitted_ancestors = HashSet::new();
        for ((leaf, wrap_x), (leaf_want_night, leaf_elev_enabled)) in
            leaf_items.into_iter().zip(leaf_flags.into_iter())
        {
            visible_leaves.push(leaf);
            let resolved = working_elevs.get(&leaf);
            let elev_err = resolved.is_some_and(|r| r.elev_err);
            let elev_tile = resolved.map(|r| r.elev_tile).unwrap_or(leaf);
            let elev = resolved.and_then(|r| r.elev.as_deref());
            let elev_hash = resolved.map(|r| r.elev_hash).unwrap_or(0);
            let key_id = TileKeyId::quadtree(leaf.level, leaf.x, leaf.y);

            let use_ancestor_mesh = !is_flat_2d
                && allow_ancestor_mesh_fallback
                && elev_err
                && elev.is_none()
                && !self
                    .meshes
                    .get(&(key_id, grid, with_skirts))
                    .is_some_and(|c| {
                        c.elev_tile == elev_tile
                            && c.elev_hash == elev_hash
                            && c.morph_sig == morph_sig
                    })
                && has_resident_ancestor(
                    &self.meshes,
                    leaf,
                    grid,
                    with_skirts,
                    morph_sig,
                );

            if use_ancestor_mesh {
                if let Some((anc_key, anc_mesh)) = find_resident_ancestor(
                    &self.meshes,
                    leaf,
                    grid,
                    with_skirts,
                    morph_sig,
                ) {
                    stats.ancestor_fallbacks += 1;
                    let anc_id = anc_mesh.key;
                    if emitted_ancestors.insert(anc_id) {
                        if seen_mesh_keys.insert(anc_id) {
                            meshes_out.push(Arc::clone(&anc_mesh));
                        }
                        let anc_bounds = match input.tile_projection {
                            TileProjection::WebMercator => {
                                tile_bounds_mercator(anc_key)
                            }
                            TileProjection::Geographic4326 => tile_bounds(anc_key),
                        };
                        self.emit_tile_instance(
                            anc_key,
                            anc_key,
                            anc_id,
                            anc_mesh.revision,
                            anc_mesh.center_ecef,
                            anc_bounds,
                            leaf_want_night,
                            leaf_elev_enabled,
                            is_flat_2d || ll.map_2d_morph >= 0.99,
                            fallback_tint,
                            source,
                            input.max_tile_level,
                            stats,
                            textures_out,
                            seen_tex_ids,
                            loaded_imagery,
                            instances_out,
                            emitted_meta,
                        );
                    }
                    continue;
                }
            }

            let bounds = match input.tile_projection {
                TileProjection::WebMercator => tile_bounds_mercator(leaf),
                TileProjection::Geographic4326 => tile_bounds(leaf),
            };
            let is_tile_2d_unlit = is_flat_2d || ll.map_2d_morph >= 0.99;
            let eye_alt_m =
                (input.camera.altitude_m() - ground_elev_focus.max(0.0)).max(1.0);
            let leaf_grid = Self::close_ground_leaf_grid(
                grid,
                is_flat_2d,
                eff_elev_enabled,
                eye_alt_m,
                cam_eye_ecef,
                cam_forward_ecef,
                input.camera.focus.lat_deg,
                input.camera.focus.lon_deg,
                bounds,
            );
            let mesh = self.ensure_tile_mesh(
                leaf,
                key_id,
                bounds,
                leaf_grid,
                with_skirts,
                elev,
                elev_tile,
                elev_hash,
                morph,
                morph_sig,
                stats,
            );

            if seen_mesh_keys.insert(mesh.key) {
                meshes_out.push(Arc::clone(&mesh));
            }
            let center_ecef = if wrap_x == 0 {
                mesh.center_ecef
            } else {
                let shift_m = (wrap_x as f64) * world_circ;
                [
                    mesh.center_ecef[0] + focus_east.x * shift_m,
                    mesh.center_ecef[1] + focus_east.y * shift_m,
                    mesh.center_ecef[2] + focus_east.z * shift_m,
                ]
            };
            self.emit_tile_instance(
                leaf,
                leaf,
                mesh.key,
                mesh.revision,
                center_ecef,
                bounds,
                leaf_want_night,
                leaf_elev_enabled,
                is_tile_2d_unlit,
                fallback_tint,
                source,
                input.max_tile_level,
                stats,
                textures_out,
                seen_tex_ids,
                loaded_imagery,
                instances_out,
                emitted_meta,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_patch_or_globe_terrain(
        &mut self,
        input: &EarthInput,
        ll: EarthLowLevelState,
        effective_mode: SurfaceMode,
        grid: u32,
        with_skirts: bool,
        ground_elev_focus: f64,
        fallback_tint: [f32; 4],
        tile_hooks_active: bool,
        source: &mut dyn TileSource,
        stats: &mut RetainedBuildStats,
        meshes_out: &mut Vec<Arc<RetainedTileMesh>>,
        instances_out: &mut Vec<RetainedTileInstance>,
        textures_out: &mut Vec<Arc<RetainedTileTexture>>,
        seen_tex_ids: &mut HashSet<u64>,
        seen_mesh_keys: &mut HashSet<TileKeyId>,
        frame_elevs: &mut HashMap<TileKey, (u64, Arc<TileElevation>)>,
        loaded_imagery: &mut HashMap<TileKey, Arc<RetainedTileTexture>>,
        emitted_meta: &mut Vec<(TileKey, TileKeyId, PatchBounds, bool, bool)>,
        visible_leaves: &mut Vec<TileKey>,
    ) {
        let morph = stabilized_morph_params(
            input.camera.focus,
            ll.map_2d_morph as f64,
            ll.map_2d_morph as f64,
            TileProjection::Geographic4326,
        );
        let morph_sig = mesh_morph_signature(morph);
        let frustum = Frustum6::from_camera(
            &input.camera,
            input.viewport.width.max(1.0) as f64,
            input.viewport.height.max(1.0) as f64,
        );
        let mut patch_specs: Vec<(TileKey, PatchBounds, TileKeyId)> = Vec::new();
        if effective_mode == SurfaceMode::SphericalGlobe {
            let level = level_for_altitude(input.camera.altitude_m(), 2);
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
                    let bounds = PatchBounds {
                        lon0,
                        lon1,
                        lat0,
                        lat1,
                    };
                    patch_specs.push((key, bounds, TileKeyId::new(level, x, y, 2)));
                }
            }
        } else {
            let alt_m = input.camera.altitude_m();
            let span_deg = tile_patch_span_deg(&input.camera, input.patch_scale);
            let patches = surrounding_patches(input.camera.focus, span_deg);
            let level = level_for_altitude(alt_m, input.max_tile_level);
            for patch in patches {
                let tile = requested_tile(&patch);
                patch_specs.push((
                    tile,
                    patch.bounds,
                    flat_patch_key_id(patch.bounds, level),
                ));
            }
        }

        let mut patch_flags: Vec<(bool, bool)> =
            vec![(false, input.elevation_enabled); patch_specs.len()];
        if tile_hooks_active && !patch_specs.is_empty() {
            let mut ctxs: Vec<EarthTileBuildContext<'_>> = patch_specs
                .iter()
                .map(|&(tile, bounds, key_id)| EarthTileBuildContext {
                    input,
                    key: tile,
                    key_id,
                    bounds,
                    want_night_tiles: false,
                    elevation_enabled: input.elevation_enabled,
                })
                .collect();
            self.plugins.run_tile_begin_batch(&mut ctxs);
            for (dst, c) in patch_flags.iter_mut().zip(ctxs.iter()) {
                *dst = (c.want_night_tiles, c.elevation_enabled);
            }
        }

        for ((tile, bounds, key_id), (patch_want_night, patch_elev_enabled)) in
            patch_specs.into_iter().zip(patch_flags.into_iter())
        {
            let (_, radius) = tile_bounding_sphere(tile);
            let mid_lat = (bounds.lat0 + bounds.lat1) * 0.5;
            let mid_lon = (bounds.lon0 + bounds.lon1) * 0.5;
            let patch_center: DVec3 = crate::geodesy::geodetic_to_ecef(
                crate::geodesy::Geodetic::new(mid_lat.clamp(-89.9, 89.9), mid_lon, 0.0),
            );
            if ll.map_2d_morph <= 0.05
                && !frustum.intersects_sphere(patch_center, radius.max(50_000.0) * 1.25)
            {
                continue;
            }
            visible_leaves.push(tile);

            let (elev_opt, elev_tile) = self
                .resolve_elevation_or_ancestor(tile, patch_elev_enabled, source)
                .unwrap_or((None, tile));
            let elev = elev_opt.as_ref();
            let elev_hash = hash_elevation_64(elev);
            record_frame_elevation(
                &mut self.cached_elev_arcs,
                frame_elevs,
                elev_tile,
                elev_hash,
                elev,
            );

            let eye_alt_m =
                (input.camera.altitude_m() - ground_elev_focus.max(0.0)).max(1.0);
            let patch_grid = if effective_mode == SurfaceMode::FlatPatches {
                let up_ov = input.camera_up_ecef.map(|u| DVec3::new(u[0], u[1], u[2]));
                let placement = input.camera.placement_with_up(up_ov);
                let forward = placement.aim.sub(placement.eye).normalize();
                Self::close_ground_leaf_grid(
                    grid,
                    ll.map_2d_morph >= 0.95,
                    patch_elev_enabled,
                    eye_alt_m,
                    placement.eye,
                    forward,
                    input.camera.focus.lat_deg,
                    input.camera.focus.lon_deg,
                    bounds,
                )
            } else {
                grid
            };
            let mesh = self.ensure_tile_mesh(
                tile,
                key_id,
                bounds,
                patch_grid,
                with_skirts,
                elev,
                elev_tile,
                elev_hash,
                morph,
                morph_sig,
                stats,
            );

            if seen_mesh_keys.insert(mesh.key) {
                meshes_out.push(Arc::clone(&mesh));
            }
            self.emit_tile_instance(
                tile,
                tile,
                mesh.key,
                mesh.revision,
                mesh.center_ecef,
                bounds,
                patch_want_night,
                patch_elev_enabled,
                ll.map_2d_morph >= 0.99,
                fallback_tint,
                source,
                input.max_tile_level,
                stats,
                textures_out,
                seen_tex_ids,
                loaded_imagery,
                instances_out,
                emitted_meta,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn update_coastal_sdf_for_frame(
        &mut self,
        input: &EarthInput,
        ll: EarthLowLevelState,
        idle_factor: f32,
        hooks: EarthPluginHooks,
        want_surface_field: bool,
        ground_snap_val: &GroundElevSnapshot,
        indexed_imagery: Option<&Arc<IndexedTileImagery>>,
    ) -> bool {
        let ocean_handle = if hooks.intersects(EarthPluginHooks::OCEAN) {
            self.plugins
                .with_plugin::<OceanWavesPlugin, _>(OceanWavesPlugin::ID, |p| {
                    p.worker_sdf_handle(input)
                })
        } else {
            None
        };
        if let Some(mut handle) = ocean_handle {
            if want_surface_field {
                handle.enabled = true;
                handle.allow_2d = true;
                handle.config.coastal_shoaling = true;
            }
            let updated = crate::ocean::update_coastal_sdf_off_thread(
                &handle,
                &mut self.coastal_sdf_worker_state,
                input,
                ll,
                idle_factor,
                Some(ground_snap_val),
                indexed_imagery,
            );
            // Mirror the Arc<CoastalSdfSnapshot> pointer (~50 ns) into the viewport's shared
            // surface_distance_store so EarthViewport::surface_distance_field() is strictly O(1).
            if let Some(snap) = handle.store.snapshot() {
                let mirror_needed = self
                    .surface_distance_store
                    .snapshot()
                    .is_none_or(|cur| !Arc::ptr_eq(&cur, &snap));
                if mirror_needed {
                    self.surface_distance_store
                        .publish_snapshot(snap, handle.store.refinement_pending());
                } else {
                    self.surface_distance_store
                        .set_refinement_pending(handle.store.refinement_pending());
                }
            }
            updated
        } else if want_surface_field {
            let handle = crate::ocean::CoastalSdfWorkerHandle::standalone_for_surface_field(
                Arc::clone(&self.surface_distance_store),
                input.ocean_waves.clone(),
            );
            crate::ocean::update_coastal_sdf_off_thread(
                &handle,
                &mut self.coastal_sdf_worker_state,
                input,
                ll,
                idle_factor,
                Some(ground_snap_val),
                indexed_imagery,
            )
        } else {
            false
        }
    }
}
