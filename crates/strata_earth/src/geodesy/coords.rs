use strata_render::camera64::DVec3;

use super::tiles::{clamp_latitude, wrap_longitude};

/// WGS84 ellipsoid constants.
pub mod wgs84 {
    pub const A: f64 = 6_378_137.0;
    pub const F: f64 = 1.0 / 298.257_223_563;
    pub const B: f64 = A * (1.0 - F);
    pub const E2: f64 = F * (2.0 - F);
}

/// WGS84 geodetic position.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Geodetic {
    /// Latitude in degrees, positive north.
    pub lat_deg: f64,
    /// Longitude in degrees, positive east.
    pub lon_deg: f64,
    /// Height above the ellipsoid in metres.
    pub height_m: f64,
}

impl Geodetic {
    pub const fn new(lat_deg: f64, lon_deg: f64, height_m: f64) -> Self {
        Self {
            lat_deg,
            lon_deg,
            height_m,
        }
    }
}

/// Converts a geodetic position to ECEF metres.
pub fn geodetic_to_ecef(position: Geodetic) -> DVec3 {
    let lat = position.lat_deg.to_radians();
    let lon = position.lon_deg.to_radians();
    let (sin_lat, cos_lat) = lat.sin_cos();
    let (sin_lon, cos_lon) = lon.sin_cos();

    // Radius of curvature in the prime vertical.
    let n = wgs84::A / (1.0 - wgs84::E2 * sin_lat * sin_lat).sqrt();
    let x = (n + position.height_m) * cos_lat * cos_lon;
    let y = (n + position.height_m) * cos_lat * sin_lon;
    let z = (n * (1.0 - wgs84::E2) + position.height_m) * sin_lat;
    DVec3::new(x, y, z)
}

/// Converts an ECEF Cartesian position in metres to WGS84 geodetic coordinates using
/// Bowring's vector inversion algorithm.
///
/// Accurate to sub-millimetre precision worldwide across all terrestrial and orbital
/// altitudes.
pub fn ecef_to_geodetic(ecef: DVec3) -> Geodetic {
    let p = (ecef.x * ecef.x + ecef.y * ecef.y).sqrt();
    if p < 1e-6 {
        let lat = if ecef.z >= 0.0 { 90.0 } else { -90.0 };
        let height = ecef.z.abs() - wgs84::B;
        return Geodetic::new(lat, 0.0, height);
    }

    let a = wgs84::A;
    let b = wgs84::B;
    let e2 = wgs84::E2;
    let ep2 = (a * a - b * b) / (b * b);

    let theta = (ecef.z * a).atan2(p * b);
    let (sin_theta, cos_theta) = theta.sin_cos();

    let mut lat = (ecef.z + ep2 * b * sin_theta.powi(3)).atan2(p - e2 * a * cos_theta.powi(3));
    for _ in 0..2 {
        let sin_l = lat.sin();
        let n_cur = a / (1.0 - e2 * sin_l * sin_l).sqrt();
        lat = (ecef.z + e2 * n_cur * sin_l).atan2(p);
    }
    let lon = ecef.y.atan2(ecef.x);

    let (sin_lat, cos_lat) = lat.sin_cos();
    let n = a / (1.0 - e2 * sin_lat * sin_lat).sqrt();
    let height = if cos_lat.abs() > 1e-6 {
        p / cos_lat - n
    } else {
        ecef.z.abs() / sin_lat.abs() - n * (1.0 - e2)
    };

    Geodetic::new(lat.to_degrees(), lon.to_degrees(), height)
}

/// Intersects a 3D ray `(ray_origin, ray_dir)` with the WGS84 reference ellipsoid.
///
/// Returns the closest forward intersection point in ECEF coordinates, or `None`
/// if the ray misses the planet.
pub fn raycast_ellipsoid(ray_origin: DVec3, ray_dir: DVec3) -> Option<DVec3> {
    let dir = ray_dir.normalize();
    if dir.length() < 1e-6 {
        return None;
    }

    let inv_a = 1.0 / wgs84::A;
    let inv_b = 1.0 / wgs84::B;

    let p0 = DVec3::new(
        ray_origin.x * inv_a,
        ray_origin.y * inv_a,
        ray_origin.z * inv_b,
    );
    let d = DVec3::new(dir.x * inv_a, dir.y * inv_a, dir.z * inv_b);

    let a_coeff = d.x * d.x + d.y * d.y + d.z * d.z;
    let b_coeff = 2.0 * (p0.x * d.x + p0.y * d.y + p0.z * d.z);
    let c_coeff = p0.x * p0.x + p0.y * p0.y + p0.z * p0.z - 1.0;

    let discriminant = b_coeff * b_coeff - 4.0 * a_coeff * c_coeff;
    if discriminant < 0.0 {
        return None;
    }

    let sqrt_disc = discriminant.sqrt();
    let t1 = (-b_coeff - sqrt_disc) / (2.0 * a_coeff);
    let t2 = (-b_coeff + sqrt_disc) / (2.0 * a_coeff);

    let t = if t1 > 1e-4 {
        t1
    } else if t2 > 1e-4 {
        t2
    } else {
        return None;
    };

    Some(ray_origin.add(dir.scale(t)))
}

/// The local east/north/up basis at a geodetic position, in ECEF.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LocalFrame {
    pub east: DVec3,
    pub north: DVec3,
    pub up: DVec3,
}

impl LocalFrame {
    /// Computes the ENU basis at the given latitude and longitude.
    pub fn at(lat_deg: f64, lon_deg: f64) -> Self {
        let lat = lat_deg.to_radians();
        let lon = lon_deg.to_radians();
        let (sin_lat, cos_lat) = lat.sin_cos();
        let (sin_lon, cos_lon) = lon.sin_cos();
        Self {
            east: DVec3::new(-sin_lon, cos_lon, 0.0),
            north: DVec3::new(-sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat),
            up: DVec3::new(cos_lat * cos_lon, cos_lat * sin_lon, sin_lat),
        }
    }
}

/// Offsets `origin` by `(east_m, north_m, up_m)` in its local East-North-Up tangent frame.
///
/// Uses WGS84 normal-section curvature radii `(M, N)` and exact unit-normal rotation so
/// local offsets stay sub-millimetre accurate while remaining pole- and antimeridian-safe
/// with zero curvature height drift.
pub fn offset_geodetic_enu_m(origin: Geodetic, east_m: f64, north_m: f64, up_m: f64) -> Geodetic {
    let base_lat = clamp_latitude(origin.lat_deg);
    let base_lon = wrap_longitude(origin.lon_deg);
    let target_h = origin.height_m + up_m;
    let horiz_m = east_m.hypot(north_m);
    if !horiz_m.is_finite() || horiz_m < 1e-12 {
        return Geodetic::new(base_lat, base_lon, target_h);
    }

    let sin_lat = base_lat.to_radians().sin();
    let denom = (1.0 - wgs84::E2 * sin_lat * sin_lat).max(1e-12);
    let sqrt_denom = denom.sqrt();
    let n_radius = (wgs84::A / sqrt_denom + origin.height_m).max(1.0);
    let m_radius = (wgs84::A * (1.0 - wgs84::E2) / (denom * sqrt_denom) + origin.height_m).max(1.0);

    let theta_e = east_m / n_radius;
    let theta_n = north_m / m_radius;
    let theta = theta_e.hypot(theta_n);
    if !theta.is_finite() || theta < 1e-15 {
        return Geodetic::new(base_lat, base_lon, target_h);
    }
    let ue = theta_e / theta;
    let un = theta_n / theta;
    let (sin_t, cos_t) = theta.sin_cos();

    let frame = LocalFrame::at(base_lat, base_lon);
    let tangent = frame.east.scale(ue).add(frame.north.scale(un));
    let new_up = frame.up.scale(cos_t).add(tangent.scale(sin_t));
    let len = new_up.length().max(1e-12);
    let nz = (new_up.z / len).clamp(-1.0, 1.0);
    let lat_deg = nz.asin().to_degrees();
    let lon_deg = if (new_up.x * new_up.x + new_up.y * new_up.y) > 1e-24 {
        new_up.y.atan2(new_up.x).to_degrees()
    } else {
        base_lon
    };
    Geodetic::new(clamp_latitude(lat_deg), wrap_longitude(lon_deg), target_h)
}

/// Computes local ENU displacement `[east_m, north_m, up_m]` from `origin` to `target`
/// via exact WGS84 ECEF projection onto `LocalFrame::at(origin)`.
pub fn geodetic_delta_enu_m(origin: Geodetic, target: Geodetic) -> [f64; 3] {
    let o = geodetic_to_ecef(origin);
    let t = geodetic_to_ecef(target);
    let d = t.sub(o);
    let frame = LocalFrame::at(origin.lat_deg, origin.lon_deg);
    [d.dot(frame.east), d.dot(frame.north), d.dot(frame.up)]
}

/// Great-circle surface distance in metres between `a` and `b` using the Haversine formula
/// on the WGS84 mean Earth radius.
pub fn geodetic_distance_m(a: Geodetic, b: Geodetic) -> f64 {
    const MEAN_WGS84_RADIUS_M: f64 = (2.0 * wgs84::A + wgs84::B) / 3.0;
    let lat1 = a.lat_deg.to_radians();
    let lat2 = b.lat_deg.to_radians();
    let dlat = (b.lat_deg - a.lat_deg).to_radians();
    let dlon = wrap_longitude(b.lon_deg - a.lon_deg).to_radians();
    let sin_dlat = (dlat * 0.5).sin();
    let sin_dlon = (dlon * 0.5).sin();
    let h = (sin_dlat * sin_dlat + lat1.cos() * lat2.cos() * sin_dlon * sin_dlon).clamp(0.0, 1.0);
    2.0 * MEAN_WGS84_RADIUS_M * h.sqrt().asin()
}

/// Initial forward compass bearing in degrees `[0.0, 360.0)` clockwise from true North
/// (`0°` = North, `90°` = East, `180°` = South, `270°` = West).
pub fn geodetic_bearing_deg(from: Geodetic, to: Geodetic) -> f64 {
    let lat1 = from.lat_deg.to_radians();
    let lat2 = to.lat_deg.to_radians();
    let dlon = wrap_longitude(to.lon_deg - from.lon_deg).to_radians();
    let y = dlon.sin() * lat2.cos();
    let x = lat1.cos() * lat2.sin() - lat1.sin() * lat2.cos() * dlon.cos();
    if !x.is_finite() || !y.is_finite() || (x.abs() < 1e-15 && y.abs() < 1e-15) {
        return 0.0;
    }
    y.atan2(x).to_degrees().rem_euclid(360.0)
}

/// Converts a local horizontal ENU direction `(east, north)` into a compass heading in
/// degrees `[0.0, 360.0)` clockwise from true North, matching [`crate::world::GeoOrientation`].
#[inline]
pub fn heading_deg_from_enu(east: f64, north: f64) -> f64 {
    if !east.is_finite() || !north.is_finite() || (east.abs() < 1e-15 && north.abs() < 1e-15) {
        return 0.0;
    }
    east.atan2(north).to_degrees().rem_euclid(360.0)
}
