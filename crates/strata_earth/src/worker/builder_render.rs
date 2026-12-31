use crate::astro::build_environment_assets_with_skybox;
use crate::geodesy::{build_tile_local_rtc_mesh_morphed, geodetic_to_ecef, is_canonical_2d_morph, tile_bounds, tile_bounds_mercator, Geodetic, PatchBounds, TileKey, TileProjection};
use crate::plugins::{EarthPluginFrameContext, EarthPluginHooks, EarthPluginRegistry, WeatherPlugin};
use crate::satellites::SatelliteElement;
use crate::scene::{EarthInput, SurfaceMode};
use crate::tiles::TileSource;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use strata_render::camera64::DVec3;
use strata_render::scene3d::{RetainedEnvironmentAssets, RetainedTerrainFrame, RetainedTileInstance, RetainedTileTexture, TileKeyId};
use super::types::{RetainedBuildStats, stabilized_morph_params};
use super::elevation::{LastLeafImagery, TileImageryCrossfade};
use super::builder::RetainedTerrainBuilder;

impl RetainedTerrainBuilder {
    pub(super) fn resolve_environment_assets(
        &mut self,
        input: &EarthInput,
        frame_ctx: &EarthPluginFrameContext<'_>,
    ) -> (
        Option<Arc<RetainedEnvironmentAssets>>,
        Arc<Vec<SatelliteElement>>,
    ) {
        let ll = input.low_level_state();
        let flat_t = ll.local_25d_blend.max(ll.map_2d_morph);
        let weather_active = self.plugins.is_active(WeatherPlugin::ID);
        let sat_active = self.plugins.is_active("satellites");
        let cel_active = self.plugins.is_active(crate::plugins::CelestialPlugin::ID);

        if weather_active
            && ll.map_2d_morph <= 0.05
            && input.weather.global_cloud_map
            && input.layers.clouds
            && std::env::var_os("STRATA_EARTH_OFFLINE").is_none()
        {
            self.cloud_store
                .ensure_fetched(input.weather.resolved_cloud_map_url());
        }
        if sat_active
            && flat_t < 0.85
            && input.space.satellites_visible
            && std::env::var_os("STRATA_EARTH_OFFLINE").is_none()
        {
            self.satellite_store.ensure_fetched();
        }
        if cel_active
            && ll.map_2d_morph <= 0.05
            && (flat_t < 0.85 || input.local_atmosphere.night_stars_sync)
            && input.space.stars_visible
            && std::env::var_os("STRATA_EARTH_OFFLINE").is_none()
        {
            self.skybox_store.ensure_loaded(
                input.space.skybox_survey,
                input.space.skybox_quality,
                &input.space.assets,
            );
        } else if cel_active && input.space.skybox_quality == crate::skybox::SpaceSkyboxQuality::Off
        {
            self.skybox_store.ensure_loaded(
                input.space.skybox_survey,
                crate::skybox::SpaceSkyboxQuality::Off,
                &input.space.assets,
            );
        }
        let (cloud_rev, cloud_tex) = self.cloud_store.snapshot();
        self.last_cloud_rev = cloud_rev;
        let (skybox_rev, skybox_cubemap) = self.skybox_store.snapshot();
        self.last_skybox_rev = skybox_rev;
        let (sat_rev, sat_elements) = self.satellite_store.snapshot();
        self.last_sat_rev = sat_rev;
        let env_rev = (cloud_rev, skybox_rev);
        let mut env = match &self.cached_env {
            Some((r, cached)) if *r == env_rev => Arc::clone(cached),
            _ => {
                let built_rev = cloud_rev.wrapping_mul(100_003).wrapping_add(skybox_rev);
                let built = build_environment_assets_with_skybox(
                    Some(cloud_tex),
                    skybox_cubemap,
                    built_rev.max(1),
                );
                self.cached_env = Some((env_rev, Arc::clone(&built)));
                built
            }
        };
        if self
            .plugins
            .active_hooks()
            .intersects(EarthPluginHooks::ENVIRONMENT)
        {
            let mut env_val = (*env).clone();
            self.plugins
                .run_prepare_environment(frame_ctx, &mut env_val);
            env = Arc::new(env_val);
        }
        (Some(env), sat_elements)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn close_ground_leaf_grid(
        base_grid: u32,
        is_flat_2d: bool,
        elevation_enabled: bool,
        eye_alt_m: f64,
        eye_ecef: DVec3,
        cam_forward: DVec3,
        focus_lat_deg: f64,
        focus_lon_deg: f64,
        bounds: PatchBounds,
    ) -> u32 {
        if is_flat_2d {
            return base_grid;
        }
        let mut target_grid = base_grid;
        if eye_alt_m < 420.0 {
            let clamped_lat = focus_lat_deg.clamp(bounds.lat0, bounds.lat1);
            let clamped_lon = focus_lon_deg.clamp(bounds.lon0, bounds.lon1);
            let dlat_m = (clamped_lat - focus_lat_deg) * 111_320.0;
            let dlon_m = crate::geodesy::wrap_longitude(clamped_lon - focus_lon_deg)
                * 111_320.0
                * focus_lat_deg.to_radians().cos().abs().max(0.15);
            let dist_m = dlat_m.hypot(dlon_m);
            if eye_alt_m < 95.0 && dist_m < 380.0 {
                target_grid = target_grid.max(33);
            } else if dist_m < 780.0 {
                target_grid = target_grid.max(25);
            }
        }
        if elevation_enabled && (eye_alt_m < 420.0 || (base_grid >= 17 && eye_alt_m < 18_000.0)) {
            let mid_lat = 0.5 * (bounds.lat0 + bounds.lat1);
            let mid_lon = 0.5 * (bounds.lon0 + bounds.lon1);
            let tile_center = geodetic_to_ecef(Geodetic::new(mid_lat, mid_lon, 0.0));
            let to_tile = tile_center.sub(eye_ecef);
            let dist = to_tile.length().max(1.0);
            let surf_up = tile_center.scale(1.0 / tile_center.length().max(1.0));
            let cos_inc = (-to_tile.dot(surf_up) / dist).clamp(0.0, 1.0);
            let sin_inc = (1.0 - cos_inc * cos_inc).max(0.0).sqrt();
            let gaze_cos = (to_tile.dot(cam_forward) / dist).clamp(0.0, 1.0);
            // Oblique/grazing terrain silhouettes along the gaze corridor need dense DEM vertex
            // sampling to keep ridges and slopes crisp; steep nadir views stay at `base_grid`.
            let near_horizon_cap = (eye_alt_m * 12.0).clamp(2_400.0, 18_000.0);
            let mid_horizon_cap = (eye_alt_m * 20.0).clamp(3_500.0, 32_000.0);
            if sin_inc > 0.78 && gaze_cos > 0.85 && dist < near_horizon_cap {
                target_grid = target_grid.max(33);
            } else if sin_inc > 0.55 && gaze_cos > 0.72 && dist < mid_horizon_cap {
                target_grid = target_grid.max(25);
            }
        }
        target_grid
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn resolve_tile_imagery_crossfade(
        &mut self,
        imagery_tile: TileKey,
        resolved_key: TileKey,
        tid: u64,
        trev: u64,
        tex: &Arc<RetainedTileTexture>,
        textures_out: &mut Vec<Arc<RetainedTileTexture>>,
        seen_tex_ids: &mut HashSet<u64>,
    ) -> (Option<u64>, u64, [f32; 4], f32) {
        self.cur_frame_leaf_imagery.insert(
            imagery_tile,
            LastLeafImagery {
                resolved_key,
                tex_id: tid,
                tex_rev: trev,
                texture: Arc::clone(tex),
            },
        );
        let Some(fade_dur) = self.active_crossfade_duration else {
            return (None, 0, [0.0, 0.0, 1.0, 1.0], 1.0);
        };
        let now = self.frame_build_instant;
        let dur_s = fade_dur.as_secs_f32().max(1e-3);

        if let Some(existing) = self.tile_imagery_crossfade.get(&imagery_tile).cloned() {
            if existing.target_tex_id != tid || existing.target_tex_rev != trev {
                if resolved_key.level >= existing.target_key.level {
                    let prev_raw_t = (now
                        .saturating_duration_since(existing.started_at)
                        .as_secs_f32()
                        / dur_s)
                        .clamp(0.0, 1.0);
                    let chained = if prev_raw_t >= 0.45 {
                        self.prev_frame_leaf_imagery
                            .get(&imagery_tile)
                            .filter(|p| {
                                p.tex_id != tid && imagery_tile.level >= p.resolved_key.level
                            })
                            .map(|p| TileImageryCrossfade {
                                prev_key: p.resolved_key,
                                prev_tex_id: p.tex_id,
                                prev_tex_rev: p.tex_rev,
                                prev_texture: Arc::clone(&p.texture),
                                target_key: resolved_key,
                                target_tex_id: tid,
                                target_tex_rev: trev,
                                started_at: now,
                            })
                    } else {
                        None
                    };
                    if let Some(next_xf) = chained {
                        self.tile_imagery_crossfade.insert(imagery_tile, next_xf);
                    } else if existing.prev_tex_id != tid
                        && imagery_tile.level >= existing.prev_key.level
                    {
                        self.tile_imagery_crossfade.insert(
                            imagery_tile,
                            TileImageryCrossfade {
                                prev_key: existing.prev_key,
                                prev_tex_id: existing.prev_tex_id,
                                prev_tex_rev: existing.prev_tex_rev,
                                prev_texture: existing.prev_texture,
                                target_key: resolved_key,
                                target_tex_id: tid,
                                target_tex_rev: trev,
                                started_at: now,
                            },
                        );
                    } else {
                        self.tile_imagery_crossfade.remove(&imagery_tile);
                    }
                } else {
                    self.tile_imagery_crossfade.remove(&imagery_tile);
                }
            }
        } else {
            let mut matched: Option<(TileKey, LastLeafImagery)> = self
                .prev_frame_leaf_imagery
                .get(&imagery_tile)
                .cloned()
                .map(|p| (imagery_tile, p));
            if matched.is_none() {
                let mut probe = imagery_tile.parent();
                for _ in 0..3 {
                    let Some(parent_key) = probe else {
                        break;
                    };
                    if let Some(prev) = self.prev_frame_leaf_imagery.get(&parent_key) {
                        matched = Some((parent_key, prev.clone()));
                        break;
                    }
                    probe = parent_key.parent();
                }
            }
            if let Some((matched_key, prev)) = matched {
                // If an ancestor leaf split into children while mid-crossfade toward the same
                // resolved texture, inherit its active crossfade without resetting the timer.
                let inherited = if matched_key != imagery_tile {
                    self.tile_imagery_crossfade
                        .get(&matched_key)
                        .filter(|pxf| {
                            pxf.target_key == resolved_key
                                && pxf.target_tex_id == tid
                                && pxf.target_tex_rev == trev
                                && pxf.prev_tex_id != tid
                                && imagery_tile.level >= pxf.prev_key.level
                        })
                        .cloned()
                } else {
                    None
                };
                if let Some(pxf) = inherited {
                    self.tile_imagery_crossfade.insert(imagery_tile, pxf);
                } else {
                    let is_upgrade = resolved_key.level > prev.resolved_key.level
                        || (resolved_key.level == prev.resolved_key.level
                            && (tid != prev.tex_id || trev != prev.tex_rev));
                    if is_upgrade
                        && prev.tex_id != tid
                        && imagery_tile.level >= prev.resolved_key.level
                    {
                        self.tile_imagery_crossfade.insert(
                            imagery_tile,
                            TileImageryCrossfade {
                                prev_key: prev.resolved_key,
                                prev_tex_id: prev.tex_id,
                                prev_tex_rev: prev.tex_rev,
                                prev_texture: prev.texture,
                                target_key: resolved_key,
                                target_tex_id: tid,
                                target_tex_rev: trev,
                                started_at: now,
                            },
                        );
                    }
                }
            }
        }

        if let Some(xf) = self.tile_imagery_crossfade.get(&imagery_tile) {
            let raw_t = (now.saturating_duration_since(xf.started_at).as_secs_f32() / dur_s)
                .clamp(0.0, 1.0);
            if raw_t >= 1.0 {
                self.tile_imagery_crossfade.remove(&imagery_tile);
                (None, 0, [0.0, 0.0, 1.0, 1.0], 1.0)
            } else {
                let alpha = raw_t * raw_t * (3.0 - 2.0 * raw_t);
                let blend_uv_rect = Self::ancestor_uv_rect(imagery_tile, xf.prev_key);
                let prev_tex_id = xf.prev_tex_id;
                let prev_tex_rev = xf.prev_tex_rev;
                if seen_tex_ids.insert(prev_tex_id) {
                    textures_out.push(Arc::clone(&xf.prev_texture));
                }
                (Some(prev_tex_id), prev_tex_rev, blend_uv_rect, alpha)
            }
        } else {
            (None, 0, [0.0, 0.0, 1.0, 1.0], 1.0)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_tile_instance(
        &mut self,
        imagery_tile: TileKey,
        night_tile: TileKey,
        key_id: TileKeyId,
        mesh_revision: u64,
        center_ecef: [f64; 3],
        bounds: PatchBounds,
        want_night_tiles: bool,
        elev_enabled: bool,
        unlit: bool,
        fallback_tint: [f32; 4],
        source: &mut dyn TileSource,
        max_tile_level: u8,
        stats: &mut RetainedBuildStats,
        textures_out: &mut Vec<Arc<RetainedTileTexture>>,
        seen_tex_ids: &mut HashSet<u64>,
        loaded_imagery: &mut HashMap<TileKey, Arc<RetainedTileTexture>>,
        instances_out: &mut Vec<RetainedTileInstance>,
        emitted_meta: &mut Vec<(TileKey, TileKeyId, PatchBounds, bool, bool)>,
    ) {
        let (
            tex_id,
            tex_rev,
            uv_rect,
            tint,
            blend_texture_id,
            blend_texture_revision,
            blend_uv_rect,
            blend_alpha,
        ) = if let Some((resolved_key, tid, trev, rect, tex)) =
            self.resolve_imagery_or_ancestor(imagery_tile, source, max_tile_level, stats)
        {
            let target_level = imagery_tile.level.min(max_tile_level);
            if resolved_key.level >= target_level {
                self.last_build_debug.exact_imagery_tiles += 1;
            } else {
                self.last_build_debug.fallback_imagery_tiles += 1;
            }
            loaded_imagery
                .entry(resolved_key)
                .or_insert_with(|| Arc::clone(&tex));
            let (btid, btrev, buv, balpha) = self.resolve_tile_imagery_crossfade(
                imagery_tile,
                resolved_key,
                tid,
                trev,
                &tex,
                textures_out,
                seen_tex_ids,
            );
            if seen_tex_ids.insert(tid) {
                textures_out.push(tex);
            }
            (
                Some(tid),
                trev,
                rect,
                [1.0, 1.0, 1.0, 1.0],
                btid,
                btrev,
                buv,
                balpha,
            )
        } else {
            self.tile_imagery_crossfade.remove(&imagery_tile);
            self.last_build_debug.missing_imagery_tiles += 1;
            (
                None,
                0,
                [0.0, 0.0, 1.0, 1.0],
                fallback_tint,
                None,
                0,
                [0.0, 0.0, 1.0, 1.0],
                1.0,
            )
        };
        let (night_texture_id, night_texture_revision, night_uv_rect) = self
            .resolve_night_for_tile(
                night_tile,
                want_night_tiles,
                source,
                stats,
                textures_out,
                seen_tex_ids,
            );
        instances_out.push(RetainedTileInstance {
            key: key_id,
            mesh_revision,
            center_ecef,
            texture_id: tex_id,
            texture_revision: tex_rev,
            uv_rect,
            tint,
            unlit,
            night_texture_id,
            night_texture_revision,
            night_uv_rect,
            blend_texture_id,
            blend_texture_revision,
            blend_uv_rect,
            blend_alpha,
        });
        emitted_meta.push((imagery_tile, key_id, bounds, want_night_tiles, elev_enabled));
    }

    /// Synchronously builds an immediate Frame-0 [`RetainedTerrainFrame`] containing the
    /// procedural skybox + environment assets and the single `z=0` root tile (from non-blocking
    /// `source.peek_cached_imagery` or the compiled-in embedded base map) so first paint never stalls
    /// on background LOD traversal, DEMs, or `.ssky` cubemap disk/network fetches.
    pub fn build_frame_zero_bootstrap(
        input: &EarthInput,
        source: Option<&dyn TileSource>,
        plugins: &EarthPluginRegistry,
    ) -> (Arc<RetainedTerrainFrame>, RetainedBuildStats) {
        let ll = input.low_level_state();
        let flat_t = ll.local_25d_blend.max(ll.map_2d_morph);
        let morph = stabilized_morph_params(
            input.camera.focus,
            flat_t as f64,
            ll.map_2d_morph as f64,
            input.tile_projection,
        );
        let camera = Self::camera_from_input_with_plugins(
            input,
            plugins,
            input.weather.weather_time_s,
            1,
            false,
        );
        let frame_ctx = EarthPluginFrameContext {
            input,
            low_level: ll,
            altitude_m: input.camera.altitude_m(),
            ground_elevation_m: 0.0,
            time_s: input.weather.weather_time_s,
            overlay_rev: 1,
            is_dragging: false,
            weather_snapshot: None,
        };
        let mut env = build_environment_assets_with_skybox(
            Some(crate::astro::embedded_clouds_fallback()),
            None,
            1,
        );
        if plugins
            .active_hooks()
            .intersects(EarthPluginHooks::ENVIRONMENT)
        {
            plugins.run_prepare_environment(&frame_ctx, Arc::make_mut(&mut env));
        }

        let mut meshes = Vec::new();
        let mut instances = Vec::new();
        let mut textures = Vec::new();
        let mut stats = RetainedBuildStats::default();

        if input.layers.terrain {
            let root = TileKey::new(0, 0, 0);
            let key_id = TileKeyId::quadtree(0, 0, 0);
            let bounds = match input.tile_projection {
                TileProjection::WebMercator => tile_bounds_mercator(root),
                TileProjection::Geographic4326 => tile_bounds(root),
            };
            let grid = input.tile_grid.clamp(2, 17);
            let with_skirts = input
                .terrain_skirts
                .unwrap_or(ll.active_surface_mode == SurfaceMode::QuadtreeLod);
            let mut mesh = build_tile_local_rtc_mesh_morphed(
                root,
                bounds,
                grid,
                None,
                root,
                with_skirts,
                0.0,
                1,
                key_id.face,
                morph,
            );
            mesh.key = key_id;
            let center_ecef = mesh.center_ecef;
            meshes.push(Arc::new(mesh));
            stats.mesh_cache_misses = 1;

            let root_img = source
                .and_then(|s| s.peek_cached_imagery(root))
                .or_else(|| crate::basemap::embedded_base_tile(root));
            let (texture_id, texture_revision, tint) = if let Some(img) = root_img {
                let tid = 0xFFFF_E47F_0000_0001u64;
                textures.push(Arc::new(RetainedTileTexture {
                    id: tid,
                    revision: 1,
                    width: img.width,
                    height: img.height,
                    rgba8: Arc::new(img.pixels),
                }));
                stats.texture_cache_misses = 1;
                (Some(tid), 1, [1.0, 1.0, 1.0, 1.0])
            } else {
                (
                    None,
                    0,
                    [
                        input.fallback_tint.r(),
                        input.fallback_tint.g(),
                        input.fallback_tint.b(),
                        input.fallback_tint.a(),
                    ],
                )
            };

            let root_unlit =
                is_canonical_2d_morph(ll.map_2d_morph as f64) || ll.map_2d_morph >= 0.99;
            instances.push(RetainedTileInstance {
                key: key_id,
                mesh_revision: 1,
                center_ecef,
                texture_id,
                texture_revision,
                uv_rect: [0.0, 0.0, 1.0, 1.0],
                tint,
                unlit: root_unlit,
                night_texture_id: None,
                night_texture_revision: 0,
                night_uv_rect: [0.0, 0.0, 1.0, 1.0],
                ..Default::default()
            });
            stats.visible_tiles = 1;
        }

        let frame = Arc::new(RetainedTerrainFrame {
            camera,
            geometry_revision: 1,
            geo_revision: 0,
            meshes,
            instances,
            textures,
            dynamic_meshes: Vec::new(),
            geo_mesh_assets: Arc::default(),
            geo_instances: Arc::default(),
            line_batches: Arc::default(),
            particle_layers: Arc::default(),
            particle_textures: Arc::default(),
            ocean: None,
            environment: Some(env),
        });
        (frame, stats)
    }

    /// Builds a [`RetainedTerrainFrame`] from cached tile-local RTC geometry & textures.
    pub fn build_frame(
        &mut self,
        input: &EarthInput,
        source: &mut dyn TileSource,
        geometry_revision: u64,
        allow_ancestor_mesh_fallback: bool,
    ) -> (Arc<RetainedTerrainFrame>, RetainedBuildStats) {
        self.build_frame_with_idle(
            input,
            source,
            geometry_revision,
            allow_ancestor_mesh_fallback,
            0.0,
        )
    }
}
