use strata_render::camera64::DVec3;

use crate::geodesy::{stabilized_surface_morph, Geodetic};
use crate::raycast::{raycast_surface_ray, raycast_viewport, EarthRayHit};
use crate::world::{EarthObjectId, ResolvedObjectTransform};

use super::config::EarthInput;
use super::earth_scene::EarthScene;

impl EarthScene {
    /// Evaluates the world transform of `id` (including live `Terrain` vs `SeaLevel` altitude)
    /// against `input` and the most recently loaded DEM elevation snapshot.
    pub fn resolve_object_transform(
        &self,
        id: EarthObjectId,
        input: &EarthInput,
    ) -> Option<ResolvedObjectTransform> {
        let low = input.low_level_state();
        let flat_t = low.local_25d_blend.max(low.map_2d_morph);
        let morph = stabilized_surface_morph(
            input.camera.focus,
            flat_t as f64,
            low.map_2d_morph as f64,
            input.tile_projection,
        );
        let up = input.camera_up_ecef.map(|[x, y, z]| DVec3::new(x, y, z));
        let placement = input.camera.placement_for_morph(morph, up);
        let elev_on = input.elevation_enabled;
        let rb = &self.retained_builder;
        let guard = self.world.read().ok()?;
        guard.resolve_object_transform(
            id,
            placement.eye,
            input.viewport.height.max(1.0) as f64,
            input.camera.fov_y_deg,
            elev_on,
            morph,
            &|lat, lon| {
                if elev_on {
                    rb.sample_ground_elevation_m(lat, lon)
                } else {
                    0.0
                }
            },
        )
    }

    /// Raycasts `(screen_x, screen_y)` against both pickable [`EarthWorld`] objects and the
    /// planetary surface using the DEM snapshot from the latest build.
    pub fn raycast(&self, screen_x: f64, screen_y: f64, input: &EarthInput) -> Option<EarthRayHit> {
        let low = input.low_level_state();
        let flat_t = low.local_25d_blend.max(low.map_2d_morph);
        let morph = stabilized_surface_morph(
            input.camera.focus,
            flat_t as f64,
            low.map_2d_morph as f64,
            input.tile_projection,
        );
        let up = input.camera_up_ecef.map(|[x, y, z]| DVec3::new(x, y, z));
        let elev_on = input.elevation_enabled;
        let rb = &self.retained_builder;
        let guard = self.world.read().ok()?;
        raycast_viewport(
            screen_x,
            screen_y,
            input.viewport.width as f64,
            input.viewport.height as f64,
            &input.camera,
            up,
            elev_on,
            morph,
            Some(&guard),
            &|lat, lon| {
                if elev_on {
                    rb.sample_ground_elevation_m(lat, lon)
                } else {
                    0.0
                }
            },
        )
    }

    /// Raycasts `(screen_x, screen_y)` strictly against the planetary surface.
    pub fn raycast_terrain(
        &self,
        screen_x: f64,
        screen_y: f64,
        input: &EarthInput,
    ) -> Option<EarthRayHit> {
        let low = input.low_level_state();
        let flat_t = low.local_25d_blend.max(low.map_2d_morph);
        let morph = stabilized_surface_morph(
            input.camera.focus,
            flat_t as f64,
            low.map_2d_morph as f64,
            input.tile_projection,
        );
        let up = input.camera_up_ecef.map(|[x, y, z]| DVec3::new(x, y, z));
        let (ray_origin, ray_dir) = crate::geodesy::screen_to_ray_for_morph(
            screen_x,
            screen_y,
            input.viewport.width as f64,
            input.viewport.height as f64,
            &input.camera,
            morph,
            up,
        );
        let elev_on = input.elevation_enabled;
        let rb = &self.retained_builder;
        raycast_surface_ray(ray_origin, ray_dir, elev_on, morph, &|lat, lon| {
            if elev_on {
                rb.sample_ground_elevation_m(lat, lon)
            } else {
                0.0
            }
        })
    }

    fn morph_for_input(input: &EarthInput) -> crate::geodesy::SurfaceMorphParams {
        let low = input.low_level_state();
        let flat_t = low.local_25d_blend.max(low.map_2d_morph);
        stabilized_surface_morph(
            input.camera.focus,
            flat_t as f64,
            low.map_2d_morph as f64,
            input.tile_projection,
        )
    }

    /// Unprojects `(screen_x, screen_y)` to a world-space [`crate::raycast::Ray3D`] matching `input`.
    pub fn screen_to_ray(
        &self,
        screen_x: f64,
        screen_y: f64,
        input: &EarthInput,
    ) -> Option<crate::raycast::Ray3D> {
        let vw = input.viewport.width as f64;
        let vh = input.viewport.height as f64;
        if vw <= 0.0 || vh <= 0.0 {
            return None;
        }
        let morph = Self::morph_for_input(input);
        let up = input.camera_up_ecef.map(|[x, y, z]| DVec3::new(x, y, z));
        let (origin, dir) = crate::geodesy::screen_to_ray_for_morph(
            screen_x,
            screen_y,
            vw,
            vh,
            &input.camera,
            morph,
            up,
        );
        Some(crate::raycast::Ray3D::new(origin, dir))
    }

    /// Projects a [`Geodetic`] or ECEF [`DVec3`] point to screen coordinates matching `input`.
    pub fn world_to_screen(
        &self,
        point: impl Into<crate::raycast::WorldPoint>,
        input: &EarthInput,
    ) -> Option<crate::raycast::ProjectedScreenPoint> {
        let morph = Self::morph_for_input(input);
        let up = input.camera_up_ecef.map(|[x, y, z]| DVec3::new(x, y, z));
        crate::raycast::world_to_screen_for_morph(
            point,
            input.viewport.width as f64,
            input.viewport.height as f64,
            &input.camera,
            morph,
            up,
        )
    }

    /// Raycasts `(screen_x, screen_y)` against a constant elevation surface `alt_msl_m` (metres MSL).
    pub fn raycast_elevation_plane(
        &self,
        screen_x: f64,
        screen_y: f64,
        alt_msl_m: f64,
        input: &EarthInput,
    ) -> Option<EarthRayHit> {
        let ray = self.screen_to_ray(screen_x, screen_y, input)?;
        crate::raycast::raycast_elevation_plane_ray(ray, alt_msl_m, Self::morph_for_input(input))
    }

    /// Raycasts `(screen_x, screen_y)` against the local tangent plane at `origin_geodetic`.
    pub fn raycast_tangent_plane(
        &self,
        screen_x: f64,
        screen_y: f64,
        origin_geodetic: Geodetic,
        input: &EarthInput,
    ) -> Option<EarthRayHit> {
        let ray = self.screen_to_ray(screen_x, screen_y, input)?;
        crate::raycast::raycast_tangent_plane_ray(ray, origin_geodetic, Self::morph_for_input(input))
    }

    /// Raycasts `(screen_x, screen_y)` against scene objects/assemblies/markers/polylines matching `filter`.
    pub fn raycast_objects(
        &self,
        screen_x: f64,
        screen_y: f64,
        filter: &crate::raycast::RaycastFilter,
        input: &EarthInput,
    ) -> Vec<crate::raycast::ObjectRayHit> {
        let Some(ray) = self.screen_to_ray(screen_x, screen_y, input) else {
            return Vec::new();
        };
        let morph = Self::morph_for_input(input);
        let elev_on = input.elevation_enabled;
        let rb = &self.retained_builder;
        let Ok(guard) = self.world.read() else {
            return Vec::new();
        };
        crate::raycast::raycast_objects_ray(
            ray,
            input.viewport.height as f64,
            input.camera.fov_y_deg,
            elev_on,
            morph,
            &guard,
            filter,
            &|lat, lon| {
                if elev_on {
                    rb.sample_ground_elevation_m(lat, lon)
                } else {
                    0.0
                }
            },
        )
    }

    /// Returns the nearest matching object hit for `(screen_x, screen_y)`.
    pub fn raycast_object(
        &self,
        screen_x: f64,
        screen_y: f64,
        filter: &crate::raycast::RaycastFilter,
        input: &EarthInput,
    ) -> Option<crate::raycast::ObjectRayHit> {
        self.raycast_objects(screen_x, screen_y, filter, input)
            .into_iter()
            .next()
    }

    /// Raycasts `(screen_x, screen_y)` against both scene objects and terrain sorted by distance.
    pub fn raycast_all(
        &self,
        screen_x: f64,
        screen_y: f64,
        filter: &crate::raycast::RaycastFilter,
        input: &EarthInput,
    ) -> Vec<crate::raycast::SceneRayHit> {
        let Some(ray) = self.screen_to_ray(screen_x, screen_y, input) else {
            return Vec::new();
        };
        let morph = Self::morph_for_input(input);
        let elev_on = input.elevation_enabled;
        let rb = &self.retained_builder;
        let guard = self.world.read().ok();
        crate::raycast::raycast_all_ray(
            ray,
            input.viewport.height as f64,
            input.camera.fov_y_deg,
            elev_on,
            morph,
            guard.as_deref(),
            filter,
            &|lat, lon| {
                if elev_on {
                    rb.sample_ground_elevation_m(lat, lon)
                } else {
                    0.0
                }
            },
        )
    }

    /// Projects `(screen_x, screen_y)` onto the closest point along an arbitrary world axis.
    pub fn project_screen_to_axis(
        &self,
        screen_x: f64,
        screen_y: f64,
        axis_origin_ecef: DVec3,
        axis_dir_ecef: DVec3,
        input: &EarthInput,
    ) -> Option<crate::raycast::AxisProjection> {
        let ray = self.screen_to_ray(screen_x, screen_y, input)?;
        crate::raycast::project_ray_to_axis(ray, axis_origin_ecef, axis_dir_ecef)
    }

    /// Computes signed vertical Z/altitude drag displacement in metres between two screen pixels.
    pub fn vertical_drag_delta_m(
        &self,
        start_x: f64,
        start_y: f64,
        end_x: f64,
        end_y: f64,
        origin_geodetic: Geodetic,
        input: &EarthInput,
    ) -> Option<f64> {
        let r0 = self.screen_to_ray(start_x, start_y, input)?;
        let r1 = self.screen_to_ray(end_x, end_y, input)?;
        crate::raycast::vertical_altitude_drag_delta_m(
            r0,
            r1,
            origin_geodetic,
            Self::morph_for_input(input),
        )
    }

    /// Computes horizontal tangent-plane drag displacement between two screen pixels.
    pub fn horizontal_plane_drag_delta(
        &self,
        start_x: f64,
        start_y: f64,
        end_x: f64,
        end_y: f64,
        origin_geodetic: Geodetic,
        input: &EarthInput,
    ) -> Option<crate::raycast::PlaneDragDelta> {
        let r0 = self.screen_to_ray(start_x, start_y, input)?;
        let r1 = self.screen_to_ray(end_x, end_y, input)?;
        crate::raycast::horizontal_plane_drag_delta(
            r0,
            r1,
            origin_geodetic,
            Self::morph_for_input(input),
        )
    }
}
