//! Geodesy, camera control, and tile quadtree for the Earth scene plugin.
//!
//! Coordinates are WGS84-ish ECEF metres in f64. Nothing here narrows to f32;
//! the render hand-off is [`crate::EarthScene::build`].

mod camera;
mod coords;
mod culling;
mod mesh;
mod morph;
mod quadtree;
mod rte;
#[cfg(test)]
#[path = "tests.rs"]
mod metric_tests;
mod tiles;

pub use camera::{
    depth_range, horizon_distance_m, pick_geodetic, pick_geodetic_with_up, screen_to_ray,
    screen_to_ray_for_morph, screen_to_ray_with_up, CameraPlacement, EarthCamera, GLOBE_ALTITUDE_M,
};
pub use coords::{
    ecef_to_geodetic, geodetic_bearing_deg, geodetic_delta_enu_m, geodetic_distance_m,
    geodetic_to_ecef, heading_deg_from_enu, offset_geodetic_enu_m, raycast_ellipsoid, wgs84,
    Geodetic, LocalFrame,
};
pub use culling::{
    compute_tile_sse, is_tile_horizon_culled, is_tile_in_frustum, tile_bounding_sphere,
    tile_bounding_sphere_projected, tile_bounding_sphere_projected_with_altitude,
    traverse_quadtree_lod,
};
pub use mesh::{
    build_tile_local_rtc_mesh, build_tile_local_rtc_mesh_morphed, clamp_bathymetry_m,
    SEABED_MAX_DEPTH_M,
};
pub(crate) use morph::morphed_east_cos_scale;
pub use morph::{
    is_canonical_2d_morph, project_morphed_point_and_frame, stabilized_surface_morph,
    unproject_morphed_surface_lat_lon, SurfaceMorphParams, CANONICAL_2D_MORPH_THRESHOLD,
};
pub use quadtree::{
    traverse_quadtree_lod_2d_flat, traverse_quadtree_lod_frustum6,
    traverse_quadtree_lod_frustum6_projected, traverse_quadtree_lod_frustum6_projected_with_up,
    traverse_quadtree_lod_frustum6_with_elevation, traverse_quadtree_lod_frustum6_with_options,
    traverse_quadtree_lod_frustum6_with_relief, IdleLodParams, MAX_QUADTREE_LEAVES,
};
pub use rte::{
    retained_camera_uniforms, retained_camera_uniforms_for_morph, retained_camera_uniforms_with_up,
    rte_gpu_relative_position, rte_relative_position_f32, split_dvec3_to_high_low,
    split_f64_to_high_low, Frustum6, RteEyeUniforms,
};
pub use tiles::{
    clamp_latitude, compute_seamless_25d_blend, level_for_altitude, mercator_gy_to_lat_deg,
    resolve_tile_imagery, tile_bounds, tile_bounds_mercator, wrap_longitude, AltitudeMode,
    GeoPosition, PatchBounds, TileKey, TileProjection, TileTextureResolution,
};
