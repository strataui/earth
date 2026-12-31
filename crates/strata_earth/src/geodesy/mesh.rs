use strata_render::camera64::DVec3;

use super::coords::{geodetic_to_ecef, wgs84, Geodetic, LocalFrame};
use super::morph::{morphed_east_cos_scale, SurfaceMorphParams};
use super::tiles::{mercator_gy_to_lat_deg, wrap_longitude, PatchBounds, TileKey, TileProjection};

///
/// Surface terrain meshes clamp ocean bathymetry to `0.0 m` sea level so coastal satellite
/// imagery, ships, and the GPU ocean surface remain strictly aligned with zero underwater
/// stair-step cliffs from coarse merged bathymetry datasets.
pub const SEABED_MAX_DEPTH_M: f64 = 0.0;

/// Clamps raw ocean bathymetry (`< 0.0 m`) cleanly to sea level (`0.0 m`) while preserving
/// all positive land elevations unchanged (non-finite values map to `0.0`).
#[inline]
pub fn clamp_bathymetry_m(height_m: f64) -> f64 {
    if height_m.is_finite() && height_m > 0.0 {
        height_m
    } else {
        0.0
    }
}

/// Builds a tile-local RTC [`strata_render::scene3d::RetainedTileMesh`] relative to the tile's
/// `center_ecef` once per `(TileKey, dem_revision)`.
#[allow(clippy::too_many_arguments)]
pub fn build_tile_local_rtc_mesh(
    key: TileKey,
    bounds: PatchBounds,
    grid: u32,
    elevation: Option<&crate::tiles::TileElevation>,
    elevation_tile: TileKey,
    generate_skirts: bool,
    skirt_depth_m: f64,
    revision: u64,
    face: u8,
) -> strata_render::scene3d::RetainedTileMesh {
    build_tile_local_rtc_mesh_morphed(
        key,
        bounds,
        grid,
        elevation,
        elevation_tile,
        generate_skirts,
        skirt_depth_m,
        revision,
        face,
        SurfaceMorphParams {
            projection: TileProjection::Geographic4326,
            ..SurfaceMorphParams::default()
        },
    )
}

/// Builds a tile-local RTC mesh with configurable tile projection (`WebMercator` or `Geographic4326`)
/// and continuous vertex morphing across 3D globe, local 2.5D ground plane, and flattened 2D map.
#[allow(clippy::too_many_arguments)]
pub fn build_tile_local_rtc_mesh_morphed(
    key: TileKey,
    bounds: PatchBounds,
    grid: u32,
    elevation: Option<&crate::tiles::TileElevation>,
    elevation_tile: TileKey,
    generate_skirts: bool,
    skirt_depth_m: f64,
    revision: u64,
    face: u8,
    morph: SurfaceMorphParams,
) -> strata_render::scene3d::RetainedTileMesh {
    let n = grid.max(2) as usize;
    let flat_t = morph.flat_blend.clamp(0.0, 1.0);
    let map_2d = morph.map_2d_morph.clamp(0.0, 1.0);
    let per_axis = key.tiles_per_axis() as f64;
    let tile_mid_lon = (bounds.lon0 + bounds.lon1) * 0.5;
    let focus_surface = Geodetic::new(morph.focus.lat_deg, morph.focus.lon_deg, 0.0);
    let focus_frame = LocalFrame::at(focus_surface.lat_deg, focus_surface.lon_deg);
    let focus_ecef = geodetic_to_ecef(focus_surface);

    let project_point = |lat: f64, lon: f64, height: f64| -> (DVec3, DVec3) {
        let p_curved = geodetic_to_ecef(Geodetic::new(lat, lon, height));
        let radial_curved = p_curved.normalize();
        if flat_t <= 1e-6 {
            return (p_curved, radial_curved);
        }
        let dlon_deg = wrap_longitude(tile_mid_lon - morph.focus.lon_deg) + (lon - tile_mid_lon);
        let dlat_deg = lat - morph.focus.lat_deg;
        let eff_cos = morphed_east_cos_scale(lat, focus_surface.lat_deg, flat_t, map_2d);
        let east_m = dlon_deg.to_radians() * wgs84::A * eff_cos;
        let north_m = dlat_deg.to_radians() * wgs84::A;
        let up_h = height * (1.0 - map_2d);
        let p_flat = focus_ecef
            .add(focus_frame.east.scale(east_m))
            .add(focus_frame.north.scale(north_m))
            .add(focus_frame.up.scale(up_h));
        let p_morphed = DVec3::new(
            p_curved.x + (p_flat.x - p_curved.x) * flat_t,
            p_curved.y + (p_flat.y - p_curved.y) * flat_t,
            p_curved.z + (p_flat.z - p_curved.z) * flat_t,
        );
        let up_morphed = DVec3::new(
            radial_curved.x + (focus_frame.up.x - radial_curved.x) * flat_t,
            radial_curved.y + (focus_frame.up.y - radial_curved.y) * flat_t,
            radial_curved.z + (focus_frame.up.z - radial_curved.z) * flat_t,
        )
        .normalize();
        (p_morphed, up_morphed)
    };

    let mid_lat = (bounds.lat0 + bounds.lat1) * 0.5;
    let (center_dvec, _) = project_point(mid_lat.clamp(-89.9, 89.9), tile_mid_lon, 0.0);

    let mut positions = Vec::with_capacity(n * n);
    let mut radials = Vec::with_capacity(n * n);
    let mut heights = Vec::with_capacity(n * n);
    let mut lat_rows = Vec::with_capacity(n);
    let mut uvs = Vec::with_capacity(n * n);

    for row in 0..n {
        let v = row as f64 / (n - 1) as f64;
        let v_tex = 1.0 - v;
        let lat_row = match morph.projection {
            TileProjection::WebMercator if face == 0 => {
                let gy_top = (key.y as f64 + v_tex) / per_axis;
                mercator_gy_to_lat_deg(gy_top)
            }
            _ => (bounds.lat0 + (bounds.lat1 - bounds.lat0) * v).clamp(-90.0, 90.0),
        };
        let is_exact_pole = lat_row.abs() >= 89.999;
        lat_rows.push(lat_row);
        for col in 0..n {
            let u = col as f64 / (n - 1) as f64;
            let lon = bounds.lon0 + (bounds.lon1 - bounds.lon0) * u;
            let sample_lon = if is_exact_pole { 0.0 } else { lon };
            let height = elevation
                .map(|elev_grid| {
                    let (tu, tv) = if !is_exact_pole
                        && morph.projection == TileProjection::WebMercator
                        && face == 0
                        && key.level >= elevation_tile.level
                    {
                        let dl = key.level - elevation_tile.level;
                        let scale = (1u32 << dl.min(20)) as f64;
                        let dx = (key.x - (elevation_tile.x << dl)) as f64;
                        let dy = (key.y - (elevation_tile.y << dl)) as f64;
                        (((dx + u) / scale) as f32, ((dy + v_tex) / scale) as f32)
                    } else {
                        crate::scene::uv_in_tile(elevation_tile, lat_row, sample_lon)
                    };
                    clamp_bathymetry_m(elev_grid.sample_surface_bilinear(tu, tv) as f64)
                })
                .unwrap_or(0.0);
            let (p, radial) = project_point(lat_row, lon, height);
            positions.push(p);
            radials.push(radial);
            heights.push(height * (1.0 - map_2d));
            // Texture row 0 is North (lat1 -> v = 1.0 in mesh), row H-1 is South (lat0 -> v = 0.0).
            uvs.push([u as f32, v_tex as f32]);
        }
    }

    let mut normals = Vec::with_capacity(n * n);
    if elevation.is_none() || map_2d >= 0.999 {
        for radial in &radials {
            normals.push(radial.as_f32());
        }
    } else {
        let lon_span_rad = (bounds.lon1 - bounds.lon0).to_radians().abs().max(1e-9);
        for row in 0..n {
            let lat_row = lat_rows[row];
            let is_exact_pole = lat_row.abs() >= 89.999;
            let cos_lat = lat_row.to_radians().cos().abs().max(0.1);
            let r0 = row.saturating_sub(1);
            let r1 = (row + 1).min(n - 1);
            let dn_m = ((lat_rows[r1] - lat_rows[r0]).to_radians().abs() * wgs84::A).max(1.0);
            for col in 0..n {
                let idx = row * n + col;
                let radial = radials[idx];
                if is_exact_pole {
                    normals.push(radial.as_f32());
                    continue;
                }
                let c0 = col.saturating_sub(1);
                let c1 = (col + 1).min(n - 1);
                let de_m =
                    (((c1 - c0) as f64 / (n - 1) as f64) * lon_span_rad * wgs84::A * cos_lat)
                        .max(1.0);
                let dh_e = heights[row * n + c1] - heights[row * n + c0];
                let dh_n = heights[r1 * n + col] - heights[r0 * n + col];
                if dh_e.abs() < 1e-4 && dh_n.abs() < 1e-4 {
                    normals.push(radial.as_f32());
                } else {
                    let u = col as f64 / (n - 1) as f64;
                    let lon = bounds.lon0 + (bounds.lon1 - bounds.lon0) * u;
                    let lf = LocalFrame::at(lat_row, lon);
                    let east_dir = DVec3::new(
                        lf.east.x + (focus_frame.east.x - lf.east.x) * flat_t,
                        lf.east.y + (focus_frame.east.y - lf.east.y) * flat_t,
                        lf.east.z + (focus_frame.east.z - lf.east.z) * flat_t,
                    )
                    .normalize();
                    let north_dir = DVec3::new(
                        lf.north.x + (focus_frame.north.x - lf.north.x) * flat_t,
                        lf.north.y + (focus_frame.north.y - lf.north.y) * flat_t,
                        lf.north.z + (focus_frame.north.z - lf.north.z) * flat_t,
                    )
                    .normalize();
                    let nrm = radial
                        .sub(east_dir.scale(dh_e / de_m))
                        .sub(north_dir.scale(dh_n / dn_m))
                        .normalize();
                    normals.push(nrm.as_f32());
                }
            }
        }
    }

    let skirt_verts = if generate_skirts { 4 * n } else { 0 };
    let mut vertices = Vec::with_capacity(n * n + skirt_verts);
    let mut max_r2 = 0.0f64;

    for i in 0..(n * n) {
        let rel = positions[i].sub(center_dvec);
        max_r2 = max_r2.max(rel.x * rel.x + rel.y * rel.y + rel.z * rel.z);
        vertices.push(strata_render::scene3d::RteTileVertex::new(
            rel.as_f32(),
            normals[i],
            uvs[i],
        ));
    }

    if generate_skirts {
        let push_skirt_pt = |vertices: &mut Vec<strata_render::scene3d::RteTileVertex>,
                             idx: usize| {
            let dropped = positions[idx].sub(radials[idx].scale(skirt_depth_m));
            let rel = dropped.sub(center_dvec);
            vertices.push(strata_render::scene3d::RteTileVertex::new(
                rel.as_f32(),
                normals[idx],
                uvs[idx],
            ));
        };
        // South (row = 0, col = 0..n)
        for col in 0..n {
            push_skirt_pt(&mut vertices, col);
        }
        // East (col = n-1, row = 0..n)
        for row in 0..n {
            push_skirt_pt(&mut vertices, row * n + (n - 1));
        }
        // North (row = n-1, col = 0..n)
        for col in 0..n {
            push_skirt_pt(&mut vertices, (n - 1) * n + col);
        }
        // West (col = 0, row = 0..n)
        for row in 0..n {
            push_skirt_pt(&mut vertices, row * n);
        }
    }

    strata_render::scene3d::RetainedTileMesh {
        key: strata_render::scene3d::TileKeyId::new(key.level, key.x, key.y, face),
        revision,
        center_ecef: [center_dvec.x, center_dvec.y, center_dvec.z],
        grid_res: n as u32,
        has_skirts: generate_skirts,
        vertices: std::sync::Arc::new(vertices),
        bounding_radius: max_r2.sqrt() as f32,
    }
}
