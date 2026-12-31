/// A node in the tile quadtree.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TileKey {
    /// Zoom level, 0 = whole world.
    pub level: u8,
    pub x: u32,
    pub y: u32,
}

impl TileKey {
    pub const fn new(level: u8, x: u32, y: u32) -> Self {
        Self { level, x, y }
    }

    /// Number of tiles per axis at this level.
    pub fn tiles_per_axis(&self) -> u32 {
        1u32 << self.level
    }

    /// The parent tile, or `None` at level 0.
    pub fn parent(&self) -> Option<Self> {
        if self.level == 0 {
            None
        } else {
            Some(Self::new(self.level - 1, self.x / 2, self.y / 2))
        }
    }

    /// The child quadrant containing this tile's `(u, v)` position.
    pub fn child(&self, quadrant: u8) -> Option<Self> {
        if self.level >= 30 {
            return None;
        }
        let (dx, dy) = (
            ((quadrant & 1) != 0) as u32,
            (((quadrant >> 1) & 1) != 0) as u32,
        );
        let base = Self::new(self.level + 1, self.x * 2, self.y * 2);
        let per_axis = base.tiles_per_axis();
        let x = base.x + dx;
        let y = base.y + dy;
        if x < per_axis && y < per_axis {
            Some(Self::new(base.level, x, y))
        } else {
            None
        }
    }

    /// Maps a normalized `(u, v)` inside this tile into the parent's space.
    pub fn uv_in_parent(&self, u: f64, v: f64) -> (f64, f64) {
        let x_parity = self.x & 1;
        let y_parity = self.y & 1;
        ((u + x_parity as f64) * 0.5, (v + y_parity as f64) * 0.5)
    }
}

/// Resolves the sub-rectangle of a loaded ancestor image that a tile shows.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TileTextureResolution {
    /// Tile whose image should be sampled.
    pub source: TileKey,
    /// Sub-rectangle of the source image in `0..1` UV space:
    /// `(u_min, v_min, u_max, v_max)`.
    pub uv_rect: (f64, f64, f64, f64),
    /// True when the requested tile itself was available.
    pub exact: bool,
}

/// Resolves which loaded tile supplies the imagery for `target`.
///
/// Walks ancestors nearest-first and accumulates the UV sub-rectangle in the
/// ancestor's space. `is_loaded` decides availability; the function is pure so
/// it can be tested without a cache or a renderer.
pub fn resolve_tile_imagery(
    target: TileKey,
    mut is_loaded: impl FnMut(TileKey) -> bool,
) -> Option<TileTextureResolution> {
    if is_loaded(target) {
        return Some(TileTextureResolution {
            source: target,
            uv_rect: (0.0, 0.0, 1.0, 1.0),
            exact: true,
        });
    }

    let (mut u_min, mut v_min, mut u_max, mut v_max) = (0.0f64, 0.0f64, 1.0f64, 1.0f64);
    let mut current = target;
    while let Some(parent) = current.parent() {
        let (pu_min, pv_min) = current.uv_in_parent(u_min, v_min);
        let (pu_max, pv_max) = current.uv_in_parent(u_max, v_max);
        u_min = pu_min;
        v_min = pv_min;
        u_max = pu_max;
        v_max = pv_max;
        current = parent;
        if is_loaded(current) {
            return Some(TileTextureResolution {
                source: current,
                uv_rect: (u_min, v_min, u_max, v_max),
                exact: false,
            });
        }
    }
    None
}

/// Picks the tile level for a camera altitude: one level per factor-of-two
/// reduction in eye height above the ground, clamped to `0..=max_level`.
pub fn level_for_altitude(altitude_m: f64, max_level: u8) -> u8 {
    if altitude_m <= 0.0 {
        return max_level;
    }
    // A whole-earth view sits around 20 000 km up; halving from there adds a
    // level each time.
    let reference = 20_000_000.0;
    let ratio = (reference / altitude_m.max(1.0)).log2();
    (ratio.max(0.0).round() as u8).min(max_level)
}

/// Wraps a longitude into `-180..180`.
pub fn wrap_longitude(lon_deg: f64) -> f64 {
    (lon_deg + 180.0).rem_euclid(360.0) - 180.0
}

/// Clamps a latitude to the polar limit.
pub fn clamp_latitude(lat_deg: f64) -> f64 {
    lat_deg.clamp(-90.0, 90.0)
}

/// Geographic bounds of one terrain patch or tile.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PatchBounds {
    /// West edge longitude in degrees.
    pub lon0: f64,
    /// East edge longitude in degrees.
    pub lon1: f64,
    /// South edge latitude in degrees.
    pub lat0: f64,
    /// North edge latitude in degrees.
    pub lat1: f64,
}

/// Geographic bounds of a tile at its own level.
/// Tile latitude projection scheme for quadtree tiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TileProjection {
    /// Standard Slippy/XYZ Web Mercator (`EPSG:3857`) used by OSM, ArcGIS, Mapbox, NASA GIBS 3857, and Terrarium DEM.
    #[default]
    WebMercator,
    /// Equirectangular geographic degrees (`EPSG:4326`).
    Geographic4326,
}

/// Converts normalized global Web Mercator Y (`0.0` north .. `1.0` south) into latitude in degrees.
///
/// Polar world edges (`gy <= 0` or `gy >= 1`) close smoothly to `±90.0°` so the WGS84 globe has
/// no open polar holes or notch craters while interior rows follow exact inverse Web Mercator latitude.
#[inline]
pub fn mercator_gy_to_lat_deg(gy: f64) -> f64 {
    if gy <= 0.0 {
        return 90.0;
    }
    if gy >= 1.0 {
        return -90.0;
    }
    (std::f64::consts::PI * (1.0 - 2.0 * gy))
        .sinh()
        .atan()
        .to_degrees()
        .clamp(-90.0, 90.0)
}

/// Returns the geographic bounds of `key` under Plate Carree (`EPSG:4326`) subdivision.
pub fn tile_bounds(key: TileKey) -> PatchBounds {
    let per_axis = key.tiles_per_axis() as f64;
    let lon_span = 360.0 / per_axis;
    let lat_span = 180.0 / per_axis;
    let lon0 = key.x as f64 * lon_span - 180.0;
    let lat1 = 90.0 - key.y as f64 * lat_span;
    PatchBounds {
        lon0,
        lon1: lon0 + lon_span,
        lat0: lat1 - lat_span,
        lat1,
    }
}

/// Returns the geographic bounds of `key` under standard Web Mercator (`EPSG:3857`) subdivision.
pub fn tile_bounds_mercator(key: TileKey) -> PatchBounds {
    let per_axis = key.tiles_per_axis() as f64;
    let lon_span = 360.0 / per_axis;
    let lon0 = key.x as f64 * lon_span - 180.0;
    let gy0 = (key.y as f64) / per_axis;
    let gy1 = ((key.y + 1) as f64) / per_axis;
    PatchBounds {
        lon0,
        lon1: lon0 + lon_span,
        lat0: mercator_gy_to_lat_deg(gy1),
        lat1: mercator_gy_to_lat_deg(gy0),
    }
}

/// Computes the seamless 3D-globe -> 2.5D-ground-plane blend (`0.0..=1.0`) from camera altitude.
///
/// Above 250 km: pure curved WGS84 globe (`0.0`).
/// Between 250 km and 20 km: smooth C1 Hermite ramp.
/// Below 20 km: local 2.5D tangent plane (`1.0`).
#[inline]
pub fn compute_seamless_25d_blend(altitude_m: f64) -> f32 {
    const START_M: f64 = 250_000.0;
    const END_M: f64 = 20_000.0;
    let u = ((START_M - altitude_m) / (START_M - END_M)).clamp(0.0, 1.0);
    (u * u * (3.0 - 2.0 * u)) as f32
}

/// Altitude reference frame for geodetic objects in [`crate::world::EarthWorld`].
///
/// Stored live on each [`GeoPosition`] (never eagerly baked into absolute altitude) so toggling
/// terrain elevation dynamically transitions [`AltitudeMode::Terrain`] objects between ground-relative
/// and sea-level-relative height without mutating user positions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum AltitudeMode {
    /// Metres relative to the WGS84 sea-level surface (`0.0 m`). Independent of heightmap state.
    SeaLevel,
    /// Metres relative to active ground (`sampled_dem + altitude_m` when heightmap is enabled;
    /// `0.0 + altitude_m` when heightmap is disabled).
    #[default]
    Terrain,
}

/// Native geodetic 3D coordinate in `strata_earth` (`f64` degrees and metres).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GeoPosition {
    pub lat_deg: f64,
    pub lon_deg: f64,
    pub altitude_m: f64,
    pub altitude_mode: AltitudeMode,
}

impl Default for GeoPosition {
    fn default() -> Self {
        Self {
            lat_deg: 0.0,
            lon_deg: 0.0,
            altitude_m: 0.0,
            altitude_mode: AltitudeMode::Terrain,
        }
    }
}

impl GeoPosition {
    /// Creates a geodetic coordinate with an explicit [`AltitudeMode`].
    #[inline]
    pub const fn new(
        lat_deg: f64,
        lon_deg: f64,
        altitude_m: f64,
        altitude_mode: AltitudeMode,
    ) -> Self {
        Self {
            lat_deg,
            lon_deg,
            altitude_m,
            altitude_mode,
        }
    }

    /// Creates a terrain-relative coordinate (`altitude_m` above ground when heightmap is on,
    /// or `altitude_m` above sea level when heightmap is off).
    #[inline]
    pub const fn terrain(lat_deg: f64, lon_deg: f64, altitude_m: f64) -> Self {
        Self::new(lat_deg, lon_deg, altitude_m, AltitudeMode::Terrain)
    }

    /// Creates a sea-level-relative coordinate (`altitude_m` relative to `0.0 m` WGS84 ellipsoid).
    #[inline]
    pub const fn sea_level(lat_deg: f64, lon_deg: f64, altitude_m: f64) -> Self {
        Self::new(lat_deg, lon_deg, altitude_m, AltitudeMode::SeaLevel)
    }

    /// Evaluates the live world height above the WGS84 ellipsoid given heightmap state and DEM sample.
    #[inline]
    pub fn resolve_height_m(&self, elevation_enabled: bool, sampled_terrain_m: f64) -> f64 {
        let base_m = match self.altitude_mode {
            AltitudeMode::SeaLevel => 0.0,
            AltitudeMode::Terrain => {
                if elevation_enabled {
                    sampled_terrain_m
                } else {
                    0.0
                }
            }
        };
        base_m + self.altitude_m
    }
}
