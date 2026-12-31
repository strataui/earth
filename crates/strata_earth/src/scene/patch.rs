use strata_render::camera64::DVec3;
use strata_render::scene3d::{Background3D, CelestialBody3D};
use strata_render::terrain3d::MeshBuilder;
use strata_style::types::Color;

use crate::geodesy::{
    geodetic_to_ecef, tile_bounds, EarthCamera, Geodetic, PatchBounds, TileKey,
    TileTextureResolution,
};

/// Shared terrain triangles: one patch per tile, two triangles per grid cell.
pub fn terrain_triangle_count(tile_count: usize, grid: u32) -> usize {
    let cells = (grid.max(2) as usize - 1).pow(2);
    tile_count * cells * 2
}

/// Number of skirt triangles generated along the perimeter of one tile patch.
pub fn terrain_skirt_triangle_count(grid: u32) -> usize {
    let cells = grid.max(2) as usize - 1;
    // 4 edges * (grid - 1) segments * 2 triangles per quad
    cells * 8
}

/// Shared terrain triangles with skirts enabled: one patch per tile plus 4 boundary skirts.
pub fn terrain_triangle_count_with_skirts(tile_count: usize, grid: u32) -> usize {
    tile_count * (terrain_triangle_count(1, grid) + terrain_skirt_triangle_count(grid))
}

/// Computes the adaptive skirt depth in metres for a terrain tile patch.
///
/// Skirt depth scales with tile ground footprint span and topographic relief variance,
/// guaranteeing that crack seams between adjacent tiles of differing LOD levels are
/// occluded under oblique camera viewing angles without protruding into space.
pub fn compute_adaptive_skirt_depth(bounds: PatchBounds, elevation_relief_range: f64) -> f64 {
    let lat_mid_rad = ((bounds.lat0 + bounds.lat1) * 0.5).to_radians();
    let lon_span_deg = (bounds.lon1 - bounds.lon0).abs();
    let lat_span_deg = (bounds.lat1 - bounds.lat0).abs();
    let span_x_m = lon_span_deg * 111_319.5 * lat_mid_rad.cos().abs();
    let span_y_m = lat_span_deg * 111_132.9;
    let tile_span_m = span_x_m.max(span_y_m);

    (tile_span_m * 0.05)
        .max(elevation_relief_range * 0.5)
        .clamp(20.0, 500_000.0)
}

/// Shared building triangles: four walls plus the roof cap per footprint.
pub fn building_triangle_count(footprints: usize) -> usize {
    footprints * 10
}

/// Daylight sky ramp: deep space to atmospheric zenith.
pub fn sky_gradient(daylight: f32) -> Background3D {
    let t = daylight.clamp(0.0, 1.0);
    let mix = |a: u8, b: u8| -> u8 {
        (a as f32 + (b as f32 - a as f32) * t)
            .round()
            .clamp(0.0, 255.0) as u8
    };
    Background3D::VerticalGradient {
        top: Color::rgba(mix(2, 30), mix(4, 64), mix(14, 140), 255),
        bottom: Color::rgba(mix(6, 120), mix(10, 180), mix(24, 255), 255),
    }
}

/// Sun and moon positions for a simulation time, in ECEF metres.
///
/// This is a deliberately small ephemeris: a solar and a lunar orbit model with
/// the right gross behaviour (matching seasonal latitude drift and monthly moon
/// phase) without a full almanac.
pub fn celestial_bodies(sim_time_unix_s: f64, daylight: f32) -> Vec<CelestialBody3D> {
    let days = sim_time_unix_s / 86_400.0;
    let sun_angle = (days * std::f64::consts::TAU / 365.256_363).rem_euclid(std::f64::consts::TAU);
    let moon_angle = (days * std::f64::consts::TAU / 27.321_661).rem_euclid(std::f64::consts::TAU);
    let tilt = 23.44f64.to_radians();

    let sun_dir = DVec3::new(
        sun_angle.cos(),
        sun_angle.sin() * tilt.sin(),
        sun_angle.sin() * tilt.cos(),
    );
    let moon_dir = DVec3::new(
        moon_angle.cos(),
        moon_angle.sin() * 0.9,
        moon_angle.sin() * 0.436,
    );

    let bright = daylight.clamp(0.0, 1.0);
    vec![
        CelestialBody3D {
            position: [
                sun_dir.normalize().x * 1.496e11,
                sun_dir.normalize().y * 1.496e11,
                sun_dir.normalize().z * 1.496e11,
            ],
            radius: 4.65e9,
            color: Color::rgba(255, 247, 226, 255),
            glow: 2.0 + bright * 2.0,
            depth_test: false,
        },
        CelestialBody3D {
            position: [
                moon_dir.normalize().x * 3.844e8,
                moon_dir.normalize().y * 3.844e8,
                moon_dir.normalize().z * 3.844e8,
            ],
            radius: 3.47e6,
            color: Color::rgba(203, 213, 225, 255),
            glow: 1.0,
            depth_test: false,
        },
    ]
}

/// Converts a vertical field of view to the horizontal field the scene camera
/// declares at `aspect`.
pub fn horizontal_fov_deg(vertical_fov_deg: f64, aspect: f64) -> f64 {
    let half = (vertical_fov_deg.to_radians() * 0.5).tan() * aspect.max(1e-6);
    2.0 * half.atan().to_degrees()
}

/// Converts a horizontal field of view to the vertical field at `aspect`.
pub fn vertical_fov_deg(horizontal_fov_deg: f64, aspect: f64) -> f64 {
    let half = (horizontal_fov_deg.to_radians() * 0.5).tan() / aspect.max(1e-6);
    2.0 * half.atan().to_degrees()
}

/// Width of one terrain patch in degrees of longitude.
///
/// The patch size follows the camera's ground coverage, scaled by
/// `patch_scale`. Nine patches then cover the view without rasterizing several
/// screens' worth of overlapping geometry. The camera's depth range comes from
/// [`crate::geodesy::depth_range`], so patch size no longer has to compensate
/// for a planet-scale far plane.
pub fn tile_patch_span_deg(camera: &EarthCamera, patch_scale: f64) -> f64 {
    let metres = camera.ground_span_m() * patch_scale;
    let degrees = metres / (crate::geodesy::wgs84::A * std::f64::consts::PI / 180.0);
    degrees.clamp(1e-6, 20.0)
}

/// One terrain patch in the frame.
#[derive(Debug, Clone, PartialEq)]
pub struct PatchFrame {
    /// Tile key used for imagery and reporting.
    pub key: TileKey,
    /// Tile whose imagery and elevation the patch addresses.
    pub requested: TileKey,
    pub bounds: PatchBounds,
    pub resolution: Option<TileTextureResolution>,
    /// Index range this patch occupies in the shared terrain mesh.
    pub index_start: u32,
    pub index_count: u32,
}

/// The patch containing `focus` plus its eight neighbours.
///
/// `span_deg` is the patch width, as returned by [`tile_patch_span_deg`]. Keys
/// carry the enclosing tile level and index so texture resolution and reporting
/// stay in tile space.
pub fn surrounding_patches(focus: Geodetic, span_deg: f64) -> Vec<PatchFrame> {
    // Patches are tile-aligned and sized within a factor of two of `span_deg`.
    // That keeps imagery UVs exact and stops nine patches from covering several
    // screens at once, which would rasterize the same pixels repeatedly.
    let level = ((360.0 / span_deg.max(1e-9)).log2().round().max(0.0) as i64).clamp(0, 30) as u8;
    let per_axis = 1u32 << level;
    // A quadtree level has 2^level tiles across 360 degrees of longitude and
    // across 180 degrees of latitude.
    let lon_span = 360.0 / per_axis as f64;
    let lat_span = 180.0 / per_axis as f64;
    let cx = ((focus.lon_deg + 180.0) / lon_span).floor() as i64;
    let cy = ((90.0 - focus.lat_deg) / lat_span).floor() as i64;

    let mut out = Vec::with_capacity(9);
    for dy in -1..=1 {
        let row = cy + dy;
        if row < 0 || row >= per_axis as i64 {
            continue;
        }
        for dx in -1..=1 {
            let column = (cx + dx).rem_euclid(per_axis as i64);
            let lon0 = -180.0 + column as f64 * lon_span;
            let lat1 = 90.0 - row as f64 * lat_span;
            let key = TileKey::new(level, column as u32, row as u32);
            out.push(PatchFrame {
                key,
                requested: key,
                bounds: PatchBounds {
                    lon0,
                    lon1: lon0 + lon_span,
                    lat0: lat1 - lat_span,
                    lat1,
                },
                resolution: None,
                index_start: 0,
                index_count: 0,
            });
        }
    }
    out
}

/// The tile whose imagery and elevation a patch addresses.
///
/// This is the patch's own tile, so its UV mapping and height samples cover the
/// whole patch. Missing imagery resolves through the ancestors of this key.
pub fn requested_tile(patch: &PatchFrame) -> TileKey {
    patch.requested
}

/// Maps a geographic point into a tile's normalized `(u, v)` space.
///
/// `u` runs west to east and `v` north to south, matching imagery and
/// elevation row order.
pub fn uv_in_tile(key: TileKey, lat_deg: f64, lon_deg: f64) -> (f32, f32) {
    let bounds = tile_bounds(key);
    let u = ((lon_deg - bounds.lon0) / (bounds.lon1 - bounds.lon0)).clamp(0.0, 1.0);
    let v = ((bounds.lat1 - lat_deg) / (bounds.lat1 - bounds.lat0)).clamp(0.0, 1.0);
    (u as f32, v as f32)
}

/// The tile at `focus` plus its eight neighbours at `level`.
pub fn surrounding_tiles(focus: Geodetic, level: u8) -> Vec<TileKey> {
    let per_axis = 1u32 << level;
    let lon = focus.lon_deg.rem_euclid(360.0) / 360.0;
    let lat = (90.0 - focus.lat_deg.clamp(-85.0, 85.0)) / 180.0;
    let cx = ((lon * per_axis as f64) as i64).rem_euclid(per_axis as i64);
    let cy = ((lat * per_axis as f64) as i64).clamp(0, per_axis as i64 - 1);

    let mut out = Vec::with_capacity(9);
    for dy in -1i64..=1 {
        for dx in -1i64..=1 {
            let x = (cx + dx).rem_euclid(per_axis as i64) as u32;
            let y = cy + dy;
            if (0..per_axis as i64).contains(&y) {
                out.push(TileKey::new(level, x, y as u32));
            }
        }
    }
    out
}

/// Appends one relief patch and returns its index range in the shared mesh.
pub(super) fn push_tile_patch(
    builder: &mut MeshBuilder,
    bounds: PatchBounds,
    grid: u32,
    elevation: Option<&crate::tiles::TileElevation>,
    elevation_tile: TileKey,
    generate_skirts: bool,
) -> (u32, u32) {
    let index_start = builder.index_count() as u32;
    let cols = grid.max(2) as usize;
    let rows = cols;
    let (positions, geodetics) = sample_patch_grid(bounds, cols, rows, elevation, elevation_tile);
    let normals = compute_patch_normals(&positions, cols, rows);

    builder.push_grid_with_normals(&positions, &normals, cols, rows, (0.0, 0.0, 1.0, 1.0));

    if generate_skirts {
        let elev_range = elevation_relief_range(elevation);
        let skirt_depth = compute_adaptive_skirt_depth(bounds, elev_range);
        push_patch_skirts(builder, &positions, &geodetics, cols, rows, skirt_depth);
    }

    let index_count = builder.index_count() as u32 - index_start;
    (index_start, index_count)
}

fn sample_patch_grid(
    bounds: PatchBounds,
    cols: usize,
    rows: usize,
    elevation: Option<&crate::tiles::TileElevation>,
    elevation_tile: TileKey,
) -> (Vec<DVec3>, Vec<Geodetic>) {
    let mut positions = Vec::with_capacity(cols * rows);
    let mut geodetics = Vec::with_capacity(cols * rows);
    for row in 0..rows {
        let v = row as f64 / (rows - 1) as f64;
        for col in 0..cols {
            let u = col as f64 / (cols - 1) as f64;
            let lon = bounds.lon0 + (bounds.lon1 - bounds.lon0) * u;
            let lat = (bounds.lat0 + (bounds.lat1 - bounds.lat0) * v).clamp(-89.9, 89.9);
            let height = elevation
                .map(|grid| {
                    let (tu, tv) = uv_in_tile(elevation_tile, lat, lon);
                    grid.sample_bilinear(tu, tv) as f64
                })
                .unwrap_or(0.0);
            let geo = Geodetic::new(lat, lon, height);
            positions.push(geodetic_to_ecef(geo));
            geodetics.push(geo);
        }
    }
    (positions, geodetics)
}

fn compute_patch_normals(positions: &[DVec3], cols: usize, rows: usize) -> Vec<[f32; 3]> {
    // Derive normals from the surface itself so relief catches the light.
    let mut normals = Vec::with_capacity(cols * rows);
    for row in 0..rows {
        for col in 0..cols {
            let index = row * cols + col;
            let radial = positions[index].normalize();
            let east = positions[row * cols + (col + 1).min(cols - 1)]
                .sub(positions[row * cols + col.saturating_sub(1)]);
            // Latitude rises with the row index, so row+1 is north of row-1.
            let north = positions[(row + 1).min(rows - 1) * cols + col]
                .sub(positions[row.saturating_sub(1) * cols + col]);
            let cross = east.cross(north);
            let normal = if cross.length() < 1e-9 {
                radial
            } else {
                let normal = cross.normalize();
                if normal.dot(radial) < 0.0 {
                    normal.scale(-1.0)
                } else {
                    normal
                }
            };
            normals.push(normal.as_f32());
        }
    }
    normals
}

fn elevation_relief_range(elevation: Option<&crate::tiles::TileElevation>) -> f64 {
    elevation
        .map(|grid| {
            let mut min_h = f32::MAX;
            let mut max_h = f32::MIN;
            for &h in &grid.heights_m {
                if h < min_h {
                    min_h = h;
                }
                if h > max_h {
                    max_h = h;
                }
            }
            if max_h >= min_h {
                (max_h - min_h) as f64
            } else {
                0.0
            }
        })
        .unwrap_or(0.0)
}

fn push_patch_skirts(
    builder: &mut MeshBuilder,
    positions: &[DVec3],
    geodetics: &[Geodetic],
    cols: usize,
    rows: usize,
    skirt_depth: f64,
) {
    // 1. South edge: row = 0, col from 0 to cols - 1 (West to East)
    let mut south_top = Vec::with_capacity(cols);
    let mut south_bot = Vec::with_capacity(cols);
    let mut south_uvs = Vec::with_capacity(cols);
    for col in 0..cols {
        let idx = col;
        let geo = geodetics[idx];
        let u = col as f32 / (cols - 1) as f32;
        south_top.push(positions[idx]);
        south_bot.push(geodetic_to_ecef(Geodetic::new(
            geo.lat_deg,
            geo.lon_deg,
            geo.height_m - skirt_depth,
        )));
        south_uvs.push((u, 0.0));
    }
    builder.push_skirt(&south_top, &south_bot, &south_uvs);

    // 2. East edge: col = cols - 1, row from 0 to rows - 1 (South to North)
    let mut east_top = Vec::with_capacity(rows);
    let mut east_bot = Vec::with_capacity(rows);
    let mut east_uvs = Vec::with_capacity(rows);
    for row in 0..rows {
        let idx = row * cols + (cols - 1);
        let geo = geodetics[idx];
        let v = row as f32 / (rows - 1) as f32;
        east_top.push(positions[idx]);
        east_bot.push(geodetic_to_ecef(Geodetic::new(
            geo.lat_deg,
            geo.lon_deg,
            geo.height_m - skirt_depth,
        )));
        east_uvs.push((1.0, v));
    }
    builder.push_skirt(&east_top, &east_bot, &east_uvs);

    // 3. North edge: row = rows - 1, col from cols - 1 down to 0 (East to West)
    let mut north_top = Vec::with_capacity(cols);
    let mut north_bot = Vec::with_capacity(cols);
    let mut north_uvs = Vec::with_capacity(cols);
    for col in (0..cols).rev() {
        let idx = (rows - 1) * cols + col;
        let geo = geodetics[idx];
        let u = col as f32 / (cols - 1) as f32;
        north_top.push(positions[idx]);
        north_bot.push(geodetic_to_ecef(Geodetic::new(
            geo.lat_deg,
            geo.lon_deg,
            geo.height_m - skirt_depth,
        )));
        north_uvs.push((u, 1.0));
    }
    builder.push_skirt(&north_top, &north_bot, &north_uvs);

    // 4. West edge: col = 0, row from rows - 1 down to 0 (North to South)
    let mut west_top = Vec::with_capacity(rows);
    let mut west_bot = Vec::with_capacity(rows);
    let mut west_uvs = Vec::with_capacity(rows);
    for row in (0..rows).rev() {
        let idx = row * cols;
        let geo = geodetics[idx];
        let v = row as f32 / (rows - 1) as f32;
        west_top.push(positions[idx]);
        west_bot.push(geodetic_to_ecef(Geodetic::new(
            geo.lat_deg,
            geo.lon_deg,
            geo.height_m - skirt_depth,
        )));
        west_uvs.push((0.0, v));
    }
    builder.push_skirt(&west_top, &west_bot, &west_uvs);
}
