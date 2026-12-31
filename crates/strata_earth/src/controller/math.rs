use std::time::Duration;

use strata_render::camera64::DVec3;

use crate::geodesy::{wgs84, LocalFrame};

/// Closest permitted camera range above the surface focus point (metres).
pub const MIN_RANGE_M: f64 = 45.0;
/// Farthest permitted camera range for outer orbital views (metres).
pub const MAX_RANGE_M: f64 = 24_000_000.0;
/// Minimum vertical clearance maintained between camera eye and sampled terrain elevation (metres).
pub const GROUND_CLEARANCE_M: f64 = 25.0;
/// Altitude band below which 3D globe arcball seamlessly transitions into 2.5D tangent-plane orbit.
pub const LOCAL_TRANSITION_RANGE_M: f64 = 180_000.0;
/// Range above which 2.5D pitch smoothly begins tapering back toward initial full-3D nadir pitch (`0°`).
pub const FULL_25D_PITCH_TAPER_START_M: f64 = 40_000.0;
/// Range at and above which the globe is in full 3D orbital mode (`0°` nadir pitch, no pitch dragging).
pub const FULL_3D_PITCH_CUTOFF_M: f64 = 250_000.0;
/// Idle delay (seconds) in full 3D mode after user interaction stops before gently zeroing roll/heading.
pub const FULL_3D_ROLL_SETTLE_DELAY_S: f64 = 0.45;
/// Default vertical field of view in degrees.
pub const DEFAULT_FOV_Y_DEG: f64 = 52.0;

#[inline]
pub(super) fn smoothstep(edge0: f64, edge1: f64, x: f64) -> f64 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
pub(super) fn normalize_deg(deg: f64) -> f64 {
    deg.rem_euclid(360.0)
}

#[inline]
pub(super) fn normalize3(v: [f64; 3]) -> [f64; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len > 1e-12 {
        [v[0] / len, v[1] / len, v[2] / len]
    } else {
        [0.0, 0.0, 1.0]
    }
}

#[inline]
pub(super) fn rotate_vec_axis_angle(v: DVec3, axis: DVec3, angle_rad: f64) -> DVec3 {
    let axis_len = axis.length();
    if axis_len < 1e-12 || angle_rad.abs() < 1e-12 {
        return v;
    }
    let k = axis.scale(1.0 / axis_len);
    let (s, c) = angle_rad.sin_cos();
    let k_dot_v = k.dot(v);
    let k_cross_v = k.cross(v);
    v.scale(c)
        .add(k_cross_v.scale(s))
        .add(k.scale(k_dot_v * (1.0 - c)))
}

#[inline]
pub(super) fn unit_dir_to_lat_lon(dir: [f64; 3]) -> (f64, f64) {
    let d = normalize3(dir);
    let lat = d[2]
        .clamp(-1.0, 1.0)
        .asin()
        .to_degrees()
        .clamp(-89.95, 89.95);
    let lon = d[1].atan2(d[0]).to_degrees();
    (lat, lon)
}

#[inline]
pub(super) fn lat_lon_to_unit_dir(lat_deg: f64, lon_deg: f64) -> [f64; 3] {
    let lat = lat_deg.clamp(-89.95, 89.95).to_radians();
    let lon = lon_deg.to_radians();
    let (slat, clat) = lat.sin_cos();
    let (slon, clon) = lon.sin_cos();
    [clat * clon, clat * slon, slat]
}

#[inline]
pub(super) fn up_dir_from_heading(lat_deg: f64, lon_deg: f64, heading_deg: f64) -> [f64; 3] {
    let frame = LocalFrame::at(lat_deg, lon_deg);
    let h = heading_deg.to_radians();
    let dir = frame
        .north
        .scale(h.cos())
        .add(frame.east.scale(h.sin()))
        .normalize();
    [dir.x, dir.y, dir.z]
}

/// Default destination altitude above surface (`75 m`, within `50..=100 m`) when `altitude_m` is `None`.
pub const DEFAULT_FLY_TO_ALTITUDE_M: f64 = 75.0;
/// Full-world overview range (`18,500 km`) reached during the 3D pull-back phase of [`EarthOrbitController::fly_to`].
pub const GLOBAL_OVERVIEW_RANGE_M: f64 = 18_500_000.0;

pub(super) const DRAG_VELOCITY_WINDOW: Duration = Duration::from_millis(90);

#[inline]
pub(super) fn smootherstep01(u: f64) -> f64 {
    let t = u.clamp(0.0, 1.0);
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline]
pub(super) fn shortest_angle_delta_deg(from_deg: f64, to_deg: f64) -> f64 {
    ((to_deg - from_deg) + 180.0).rem_euclid(360.0) - 180.0
}

/// Converts a camera altitude in metres into a continuous 2D Web Mercator zoom value (`0.0..=22.0`).
#[inline]
pub fn zoom_2d_for_altitude(altitude_m: f64) -> f64 {
    let world_span_m = 2.0 * std::f64::consts::PI * wgs84::A;
    let tan_half_fov = (DEFAULT_FOV_Y_DEG.to_radians() * 0.5).tan();
    let visible_m = 2.0 * altitude_m.max(1.0) * tan_half_fov;
    let ratio = (world_span_m / visible_m.max(1e-6)).max(1e-6);
    (ratio.log2() + 1.0).clamp(0.0, 22.0)
}

/// Converts a continuous 2D Web Mercator zoom value (`0.0..=22.0`) into the corresponding camera altitude in metres.
#[inline]
pub fn altitude_for_zoom_2d(zoom: f64) -> f64 {
    let world_span_m = 2.0 * std::f64::consts::PI * wgs84::A;
    let tan_half_fov = (DEFAULT_FOV_Y_DEG.to_radians() * 0.5).tan();
    let z = zoom.clamp(0.0, 22.0);
    let visible_m = world_span_m / 2.0f64.powf(z - 1.0);
    (visible_m / (2.0 * tan_half_fov)).clamp(MIN_RANGE_M, MAX_RANGE_M)
}
