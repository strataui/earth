use strata_render::camera64::DVec3;

use crate::geodesy::wrap_longitude;

#[inline]
pub(super) fn smoothstep01(u: f64) -> f64 {
    let t = u.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
pub(super) fn smootherstep01(u: f64) -> f64 {
    let t = u.clamp(0.0, 1.0);
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline]
pub(super) fn normalize_deg(deg: f64) -> f64 {
    deg.rem_euclid(360.0)
}

#[inline]
pub(super) fn shortest_angle_delta_deg(from_deg: f64, to_deg: f64) -> f64 {
    ((to_deg - from_deg) + 180.0).rem_euclid(360.0) - 180.0
}

#[inline]
pub(super) fn normalize3(v: [f64; 3]) -> [f64; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if l > 1e-12 {
        [v[0] / l, v[1] / l, v[2] / l]
    } else {
        [0.0, 0.0, 1.0]
    }
}

#[inline]
pub(super) fn lat_lon_to_unit(lat_deg: f64, lon_deg: f64) -> [f64; 3] {
    let (slat, clat) = lat_deg.clamp(-89.95, 89.95).to_radians().sin_cos();
    let (slon, clon) = lon_deg.to_radians().sin_cos();
    [clat * clon, clat * slon, slat]
}

#[inline]
pub(super) fn unit_to_lat_lon(dir: [f64; 3]) -> (f64, f64) {
    let d = normalize3(dir);
    let lat = d[2].clamp(-1.0, 1.0).asin().to_degrees().clamp(-89.95, 89.95);
    let lon = wrap_longitude(d[1].atan2(d[0]).to_degrees());
    (lat, lon)
}

#[inline]
pub(super) fn rotate_axis_angle(v: DVec3, axis: DVec3, angle_rad: f64) -> DVec3 {
    let len = axis.length();
    if len < 1e-12 || angle_rad.abs() < 1e-12 {
        return v;
    }
    let k = axis.scale(1.0 / len);
    let (s, c) = angle_rad.sin_cos();
    v.scale(c)
        .add(k.cross(v).scale(s))
        .add(k.scale(k.dot(v) * (1.0 - c)))
}
