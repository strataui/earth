use std::f64::consts::PI;

use crate::geodesy::{
    geodetic_bearing_deg, geodetic_delta_enu_m, geodetic_distance_m, heading_deg_from_enu,
    offset_geodetic_enu_m, Geodetic,
};

use super::{seed_range_f64, seed_unit_f64, splitmix64};

// ---------------------------------------------------------------------------
// 5. Stateless deterministic time-propagated geodetic motion evaluators
// ---------------------------------------------------------------------------

/// Evaluated instantaneous geodetic position, compass heading, and speed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GeoPose {
    /// Instantaneous geodetic position.
    pub position: Geodetic,
    /// Compass heading in degrees `[0.0, 360.0)` clockwise from true North.
    pub heading_deg: f64,
    /// Instantaneous horizontal ground speed in metres per second.
    pub speed_mps: f64,
}

/// Parameters for [`evaluate_closed_loop_pose`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClosedLoopMotionConfig {
    /// Strict maximum radial excursion in metres from `anchor` (guaranteed for all `sim_time_s`).
    pub max_radius_m: f64,
    /// Minimum ellipse minor/major aspect ratio in `[0.15, 1.0]`.
    pub min_aspect_ratio: f64,
    /// Nominal travel speed along the loop in metres per second.
    pub speed_mps: f64,
    /// Optional 2nd-harmonic shape perturbation in `[0.0, 0.25]` for organic non-circular paths.
    pub harmonic_perturbation: f64,
}

impl Default for ClosedLoopMotionConfig {
    fn default() -> Self {
        Self {
            max_radius_m: 40.0,
            min_aspect_ratio: 0.45,
            speed_mps: 2.5,
            harmonic_perturbation: 0.12,
        }
    }
}

/// Evaluates a smooth, organic closed-loop pose strictly bounded inside `cfg.max_radius_m`
/// of `anchor` as a pure deterministic function of `(seed, anchor, sim_time_s)`.
///
/// Because excursion is mathematically bounded by `cfg.max_radius_m`, placing `anchor` at
/// `distance_to_land_m >= min_clearance_m + cfg.max_radius_m` guarantees the trajectory never
/// enters land for any `sim_time_s`.
pub fn evaluate_closed_loop_pose(
    seed: u64,
    anchor: Geodetic,
    sim_time_s: f64,
    cfg: &ClosedLoopMotionConfig,
) -> GeoPose {
    let max_r = cfg.max_radius_m.max(0.0);
    let orient_rad = seed_range_f64(splitmix64(seed ^ 0x01A2_B3C4), 0.0, 2.0 * PI);
    if max_r < 1e-6 {
        return GeoPose {
            position: anchor,
            heading_deg: orient_rad.to_degrees().rem_euclid(360.0),
            speed_mps: 0.0,
        };
    }

    let min_aspect = cfg.min_aspect_ratio.clamp(0.15, 1.0);
    let aspect = seed_range_f64(splitmix64(seed ^ 0x1234_5678), min_aspect, 1.0);
    let dir = if (splitmix64(seed ^ 0x8765_4321) & 1) == 0 {
        1.0
    } else {
        -1.0
    };
    let phase0 = seed_range_f64(splitmix64(seed ^ 0xCAFE_BABE), 0.0, 2.0 * PI);
    let harm_cap = cfg.harmonic_perturbation.clamp(0.0, 0.25);
    let harm_amp = harm_cap * seed_range_f64(splitmix64(seed ^ 0xDEAD_BEEF), 0.35, 1.0);
    let harm_phase = seed_range_f64(splitmix64(seed ^ 0xFACE_FEED), 0.0, 2.0 * PI);

    // `a * (1 + harm_amp) == max_r` and `b <= a`, so `hypot(u, v) <= max_r` holds strictly.
    let a = max_r / (1.0 + harm_amp);
    let b = a * aspect;
    let mean_r = (0.5 * (a * a + b * b)).sqrt().max(1e-6);
    let omega = dir * cfg.speed_mps.max(0.0) / mean_r;
    let phi = (phase0 + omega * sim_time_s).rem_euclid(2.0 * PI);
    let phi2 = (2.0 * phi + harm_phase).rem_euclid(2.0 * PI);

    let (sin_p, cos_p) = phi.sin_cos();
    let (sin_2, cos_2) = phi2.sin_cos();

    let u = a * (cos_p + harm_amp * cos_2);
    let v = b * (sin_p + harm_amp * sin_2);

    // Analytical tangent derivatives (exact heading even when `speed_mps == 0.0`).
    let du_dphi = a * (-sin_p - 2.0 * harm_amp * sin_2);
    let dv_dphi = b * (cos_p + 2.0 * harm_amp * cos_2);
    let du_dt = du_dphi * omega;
    let dv_dt = dv_dphi * omega;

    let (sin_o, cos_o) = orient_rad.sin_cos();
    let east_m = u * cos_o - v * sin_o;
    let north_m = u * sin_o + v * cos_o;

    let tan_u = du_dphi * dir;
    let tan_v = dv_dphi * dir;
    let te = tan_u * cos_o - tan_v * sin_o;
    let tn = tan_u * sin_o + tan_v * cos_o;

    GeoPose {
        position: offset_geodetic_enu_m(anchor, east_m, north_m, 0.0),
        heading_deg: heading_deg_from_enu(te, tn),
        speed_mps: du_dt.hypot(dv_dt),
    }
}

/// Parameters for [`evaluate_corridor_loop_pose`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CorridorMotionConfig {
    /// Half-length of the rounded corridor along `tangent_en` in metres.
    pub half_length_m: f64,
    /// Half-width of the rounded corridor perpendicular to `tangent_en` in metres.
    pub half_width_m: f64,
    /// Constant travel speed in metres per second along both straightaways and U-turns.
    pub speed_mps: f64,
}

impl Default for CorridorMotionConfig {
    fn default() -> Self {
        Self {
            half_length_m: 120.0,
            half_width_m: 15.0,
            speed_mps: 3.0,
        }
    }
}

/// Evaluates a smooth constant-speed rounded-corridor (stadium) loop aligned with `tangent_en`
/// as a pure deterministic function of `(seed, anchor, tangent_en, sim_time_s)`.
///
/// Maximum excursion along `tangent_en` is strictly `<= cfg.half_length_m`, and perpendicular
/// excursion is strictly `<= cfg.half_width_m`, preserving land clearance when aligned with
/// [`crate::surface_field::SurfaceProximitySample::contour_tangent_en`].
pub fn evaluate_corridor_loop_pose(
    seed: u64,
    anchor: Geodetic,
    tangent_en: [f32; 2],
    sim_time_s: f64,
    cfg: &CorridorMotionConfig,
) -> GeoPose {
    let t_len = (tangent_en[0] as f64).hypot(tangent_en[1] as f64);
    let (te_axis, tn_axis) = if t_len > 1e-4 {
        (tangent_en[0] as f64 / t_len, tangent_en[1] as f64 / t_len)
    } else {
        let ang = seed_range_f64(splitmix64(seed ^ 0x3141_5926), 0.0, 2.0 * PI);
        (ang.sin(), ang.cos())
    };
    let (ne_axis, nn_axis) = (-tn_axis, te_axis);

    let half_len = cfg.half_length_m.max(0.0);
    let r = cfg.half_width_m.max(0.5).min(half_len.max(0.5));
    let straight = 2.0 * (half_len - r).max(0.0);
    let arc_len = PI * r;
    let perimeter = (2.0 * straight + 2.0 * arc_len).max(1e-6);

    let dir = if (splitmix64(seed ^ 0x2718_2818) & 1) == 0 {
        1.0
    } else {
        -1.0
    };
    let phase0 = seed_unit_f64(splitmix64(seed ^ 0x1618_0339));
    let speed = cfg.speed_mps.max(0.0);
    let s = (phase0 * perimeter + dir * speed * sim_time_s).rem_euclid(perimeter);
    let half_s = straight * 0.5;

    let (u, v, mut du, mut dv) = if s < straight {
        (-half_s + s, r, 1.0, 0.0)
    } else if s < straight + arc_len {
        let ds = s - straight;
        let a = PI * 0.5 - ds / r;
        let (sa, ca) = a.sin_cos();
        (half_s + r * ca, r * sa, sa, -ca)
    } else if s < 2.0 * straight + arc_len {
        let ds = s - straight - arc_len;
        (half_s - ds, -r, -1.0, 0.0)
    } else {
        let ds = s - 2.0 * straight - arc_len;
        let a = -PI * 0.5 - ds / r;
        let (sa, ca) = a.sin_cos();
        (-half_s + r * ca, r * sa, sa, -ca)
    };

    if dir < 0.0 {
        du = -du;
        dv = -dv;
    }

    let east_m = u * te_axis + v * ne_axis;
    let north_m = u * tn_axis + v * nn_axis;
    let dir_e = du * te_axis + dv * ne_axis;
    let dir_n = du * tn_axis + dv * nn_axis;

    GeoPose {
        position: offset_geodetic_enu_m(anchor, east_m, north_m, 0.0),
        heading_deg: heading_deg_from_enu(dir_e, dir_n),
        speed_mps: speed,
    }
}

/// Evaluates an arc-length-parameterized pose along `waypoints` at `sim_time_s` with constant
/// `speed_mps` and normalized initial phase `phase_offset` (`0.0..1.0`).
///
/// When `closed` is `true`, wraps continuously from the last waypoint back to the first;
/// when `closed` is `false`, reverses smoothly back and forth (ping-pong) along the polyline.
pub fn evaluate_polyline_motion_pose(
    waypoints: &[Geodetic],
    closed: bool,
    sim_time_s: f64,
    speed_mps: f64,
    phase_offset: f64,
) -> Option<GeoPose> {
    if waypoints.is_empty() {
        return None;
    }
    if waypoints.len() == 1 {
        return Some(GeoPose {
            position: waypoints[0],
            heading_deg: 0.0,
            speed_mps: 0.0,
        });
    }

    let seg_count = if closed {
        waypoints.len()
    } else {
        waypoints.len() - 1
    };
    let mut cum = Vec::with_capacity(seg_count + 1);
    cum.push(0.0f64);
    let mut total_len = 0.0f64;
    for i in 0..seg_count {
        let a = waypoints[i];
        let b = waypoints[(i + 1) % waypoints.len()];
        total_len += geodetic_distance_m(a, b);
        cum.push(total_len);
    }
    if total_len < 1e-6 {
        return Some(GeoPose {
            position: waypoints[0],
            heading_deg: 0.0,
            speed_mps: 0.0,
        });
    }

    let speed = speed_mps.max(0.0);
    let (s, forward) = if closed {
        (
            (phase_offset * total_len + speed * sim_time_s).rem_euclid(total_len),
            true,
        )
    } else {
        let cycle = 2.0 * total_len;
        let u = (phase_offset * cycle + speed * sim_time_s).rem_euclid(cycle);
        if u <= total_len {
            (u, true)
        } else {
            (cycle - u, false)
        }
    };

    // Binary search for segment `idx` such that `cum[idx] <= s <= cum[idx + 1]`.
    let idx = match cum.binary_search_by(|v| v.total_cmp(&s)) {
        Ok(i) => i.min(seg_count - 1),
        Err(i) => i.saturating_sub(1).min(seg_count - 1),
    };
    let seg_start = cum[idx];
    let seg_len = (cum[idx + 1] - seg_start).max(1e-9);
    let t = ((s - seg_start) / seg_len).clamp(0.0, 1.0);

    let p0 = waypoints[idx];
    let p1 = waypoints[(idx + 1) % waypoints.len()];
    let delta = geodetic_delta_enu_m(p0, p1);
    let pos = offset_geodetic_enu_m(p0, delta[0] * t, delta[1] * t, delta[2] * t);
    let raw_bearing = geodetic_bearing_deg(p0, p1);
    let heading_deg = if forward {
        raw_bearing
    } else {
        (raw_bearing + 180.0).rem_euclid(360.0)
    };

    Some(GeoPose {
        position: pos,
        heading_deg,
        speed_mps: speed,
    })
}

/// Evaluates constant-velocity straight-line geodetic drift from `anchor` along initial
/// `heading_deg` at `speed_mps` evaluated at `sim_time_s`.
pub fn evaluate_linear_drift_pose(
    anchor: Geodetic,
    heading_deg: f64,
    speed_mps: f64,
    sim_time_s: f64,
) -> GeoPose {
    let rad = heading_deg.to_radians();
    let (sh, ch) = rad.sin_cos();
    let dist = speed_mps * sim_time_s;
    let position = offset_geodetic_enu_m(anchor, dist * sh, dist * ch, 0.0);
    let resolved_heading = if dist.abs() > 10.0 {
        let ahead = offset_geodetic_enu_m(anchor, (dist + 1.0) * sh, (dist + 1.0) * ch, 0.0);
        geodetic_bearing_deg(position, ahead)
    } else {
        heading_deg.rem_euclid(360.0)
    };
    GeoPose {
        position,
        heading_deg: resolved_heading,
        speed_mps: speed_mps.abs(),
    }
}
