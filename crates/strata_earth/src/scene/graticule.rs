use strata_render::camera64::DVec3;
use strata_render::overlay3d::{Overlay3D, OverlayPrimitive};
use strata_style::types::Color;

use crate::geodesy::{geodetic_to_ecef, Geodetic};

/// Builds a graticule of meridians and parallels at patch altitude.
///
/// Points are expressed relative to `origin`, the same RTC origin the camera
/// and terrain use. `eye` must be the camera eye in the same relative space.
///
/// Only the hemisphere facing the eye is emitted. A meridian or parallel that
/// crosses the horizon is cut at the crossing and may produce more than one
/// polyline; without this, a far-side line drew straight across the globe.
pub fn push_graticule(overlay: &mut Overlay3D, step_deg: f64, origin: DVec3, eye: DVec3) {
    if step_deg <= 0.0 || step_deg > 90.0 {
        return;
    }
    const MERIDIAN_SAMPLES: usize = 144;
    const PARALLEL_SAMPLES: usize = 180;
    let color = Color::rgba(148, 163, 184, 90);
    let altitude = 2_000.0;

    let mut emit = |points: Vec<DVec3>| {
        for run in clip_to_visible_hemisphere(&points, origin, eye) {
            overlay.push(OverlayPrimitive::Polyline {
                points: run,
                color,
                width: 1.0,
            });
        }
    };

    let mut emit_meridian = |lon_deg: f64| {
        let points = (0..=MERIDIAN_SAMPLES)
            .map(|i| {
                let lat = -85.0 + 170.0 * i as f64 / MERIDIAN_SAMPLES as f64;
                geodetic_to_ecef(Geodetic::new(lat, lon_deg, altitude)).sub(origin)
            })
            .collect();
        emit(points);
    };

    emit_meridian(0.0);
    emit_meridian(180.0);
    let mut meridian = step_deg;
    while meridian < 180.0 - 1e-6 {
        emit_meridian(-meridian);
        emit_meridian(meridian);
        meridian += step_deg;
    }

    let mut emit_parallel = |lat_deg: f64| {
        let points = (0..=PARALLEL_SAMPLES)
            .map(|i| {
                let lon = -180.0 + 360.0 * i as f64 / PARALLEL_SAMPLES as f64;
                geodetic_to_ecef(Geodetic::new(lat_deg, lon, altitude)).sub(origin)
            })
            .collect();
        emit(points);
    };

    emit_parallel(0.0);
    let mut parallel = step_deg;
    while parallel <= 90.0 - step_deg + 1e-6 {
        emit_parallel(-parallel);
        emit_parallel(parallel);
        parallel += step_deg;
    }
}

/// Signed visibility of a surface point from the eye.
///
/// Positive means the point is on the eye-facing hemisphere. `q` is relative
/// to `origin`, and `eye` is the eye in the same relative space.
fn hemisphere_visibility(q: DVec3, origin: DVec3, eye: DVec3) -> f64 {
    let absolute = origin.add(q);
    absolute.dot(eye.sub(q))
}

/// Splits a polyline into the runs that are visible from `eye`.
///
/// Crossings are interpolated, so a cut line reaches the horizon instead of
/// stopping a sample short of it.
fn clip_to_visible_hemisphere(points: &[DVec3], origin: DVec3, eye: DVec3) -> Vec<Vec<DVec3>> {
    let mut runs = Vec::new();
    let mut current: Vec<DVec3> = Vec::new();
    let mut previous = points.first().copied();
    if let Some(point) = previous {
        if hemisphere_visibility(point, origin, eye) >= 0.0 {
            current.push(point);
        }
    }
    for &point in points.iter().skip(1) {
        let Some(previous_point) = previous else {
            previous = Some(point);
            continue;
        };
        let a = hemisphere_visibility(previous_point, origin, eye);
        let b = hemisphere_visibility(point, origin, eye);
        if a >= 0.0 && b >= 0.0 {
            current.push(point);
        } else if a >= 0.0 && b < 0.0 {
            let t = (a / (a - b)).clamp(0.0, 1.0);
            current.push(previous_point.lerp(point, t));
            if current.len() >= 2 {
                runs.push(std::mem::take(&mut current));
            } else {
                current.clear();
            }
        } else if a < 0.0 && b >= 0.0 {
            let t = (a / (a - b)).clamp(0.0, 1.0);
            current.push(previous_point.lerp(point, t));
            current.push(point);
        }
        previous = Some(point);
    }
    if current.len() >= 2 {
        runs.push(current);
    }
    runs
}
