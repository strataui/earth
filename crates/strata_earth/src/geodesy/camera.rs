use strata_render::camera64::{DVec3, EARTH_RADIUS_M};

use super::coords::{
    ecef_to_geodetic, geodetic_to_ecef, raycast_ellipsoid, wgs84, Geodetic, LocalFrame,
};
use super::morph::{
    is_canonical_2d_morph, project_morphed_point_and_frame, SurfaceMorphParams,
    CANONICAL_2D_MORPH_THRESHOLD,
};
use super::tiles::wrap_longitude;

/// Camera control for the globe, expressed as a ground focus point plus a
/// geodesic eye offset in the local frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EarthCamera {
    /// Point on the globe the camera looks at.
    pub focus: Geodetic,
    /// Aim point offset, metres east, north, and up from `focus`.
    pub aim_offset_m: [f64; 3],
    /// Eye offset from `focus`, metres east, north, and up.
    ///
    /// The default points north along the tangent, so the camera hovers
    /// `altitude` above the ground with the local up as its screen up.
    pub eye_offset_m: [f64; 3],
    /// Vertical field of view in degrees.
    pub fov_y_deg: f64,
    /// Near plane in metres.
    pub near_m: f64,
}

impl Default for EarthCamera {
    fn default() -> Self {
        Self {
            focus: Geodetic::new(0.0, 0.0, 0.0),
            aim_offset_m: [0.0, 0.0, 0.0],
            eye_offset_m: [0.0, 0.0, 3.0 * EARTH_RADIUS_M],
            fov_y_deg: 60.0,
            near_m: 1.0,
        }
    }
}

/// Altitude at or above which the camera is treated as a globe view.
pub const GLOBE_ALTITUDE_M: f64 = 2_400_000.0;

/// Distance from the eye to the horizon of a sphere of Earth radius.
///
/// `sqrt(2 R h + h^2)` is exact for an eye `h` above the surface; it is zero at
/// sea level and grows as the eye climbs.
pub fn horizon_distance_m(altitude_m: f64) -> f64 {
    let h = altitude_m.max(0.0);
    (2.0 * EARTH_RADIUS_M * h + h * h).sqrt()
}

/// Picks the near and far planes for an altitude.
///
/// Kept separate from [`EarthCamera::placement`] so the policy can be tested
/// directly. `requested_near` is honoured only when it is larger than the
/// altitude-derived value.
pub fn depth_range(altitude_m: f64, horizon_m: f64, requested_near: f64) -> (f64, f64) {
    let altitude = altitude_m.max(0.0);
    let min_near = if altitude < 5.0 { 1e-4 } else { 0.05 };
    let eff_req = if altitude < 5.0 {
        requested_near.min((altitude * 0.02).max(1e-4))
    } else {
        requested_near
    };
    let near = (altitude / 100.0).max(eff_req).clamp(min_near, 1.0e6);
    let far = if altitude >= GLOBE_ALTITUDE_M {
        horizon_m * 2.0 + 100_000.0
    } else {
        horizon_m * 1.5 + 50_000.0
    };
    (near, far.max(near * 100.0))
}

/// A resolved eye/aim pair in ECEF with a depth range matched to its altitude.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraPlacement {
    pub eye: DVec3,
    pub aim: DVec3,
    pub up: DVec3,
    pub fov_y_deg: f64,
    pub near_m: f64,
    pub far_m: f64,
}

impl EarthCamera {
    /// Distance from the focus point to the eye in metres.
    pub fn eye_distance_m(&self) -> f64 {
        let [e, n, u] = self.eye_offset_m;
        (e * e + n * n + u * u).sqrt()
    }

    /// Altitude of the eye above the ellipsoid in metres.
    ///
    /// The up component is the height over the focus point; a horizontal
    /// offset is a chord along the tangent plane and lifts the eye by
    /// `horizontal^2 / 2R` above that plane.
    pub fn altitude_m(&self) -> f64 {
        let [e, n, u] = self.eye_offset_m;
        let horizontal_sq = e * e + n * n;
        let radius = EARTH_RADIUS_M + self.focus.height_m.max(0.0);
        (self.focus.height_m + u + horizontal_sq / (2.0 * radius)).max(0.0)
    }

    /// Ground width covered by the vertical field of view, in metres.
    ///
    /// The texture rasterizer keeps only the frame around each triangle, so
    /// terrain patches are sized from this so they stay partly on screen. The
    /// eye-to-aim distance is used rather than altitude: an oblique camera sees
    /// a wider footprint at the same altitude, and an altitude-only span leaves
    /// the patch sheet too small to cover the view.
    pub fn ground_span_m(&self) -> f64 {
        let distance = self.eye_distance_m().max(1e-3);
        2.0 * distance * (self.fov_y_deg.to_radians() * 0.5).tan()
    }

    /// Resolves the camera to ECEF positions and a depth range suited to the
    /// altitude.
    ///
    /// Depth precision is governed by the near-to-far ratio, not by the far
    /// plane alone. Two regimes are used:
    ///
    /// - Below [`GLOBE_ALTITUDE_M`] the camera is local, so the far plane only
    ///   has to reach the local horizon (plus the cloud shell and a margin).
    /// - At or above it the camera is a globe view, so the far plane reaches
    ///   the limb twice over.
    ///
    /// In both cases the near plane is `altitude / 100`, so the closest
    /// geometry the camera can see sits at least a hundred near planes away.
    /// That keeps a one-metre offset resolvable at terrain altitudes while
    /// never clipping the surface below the eye.
    pub fn placement(&self) -> CameraPlacement {
        self.placement_with_up(None)
    }

    /// Computes camera eye geodetic coordinates and orthonormal ECEF camera basis
    /// `(eye_geo, eye_ecef, forward_ecef, right_ecef, up_ecef)`.
    pub fn eye_pose_ecef(
        &self,
        up_override: Option<DVec3>,
    ) -> (Geodetic, [f64; 3], [f64; 3], [f64; 3], [f64; 3]) {
        let p = self.placement_with_up(up_override);
        let fwd = p.aim.sub(p.eye).normalize();
        let right = {
            let r = fwd.cross(p.up);
            if r.length() > 1e-9 {
                r.normalize()
            } else {
                LocalFrame::at(self.focus.lat_deg, self.focus.lon_deg).east
            }
        };
        let up = right.cross(fwd).normalize();
        let eye_geo = ecef_to_geodetic(p.eye);
        (
            eye_geo,
            [p.eye.x, p.eye.y, p.eye.z],
            [fwd.x, fwd.y, fwd.z],
            [right.x, right.y, right.z],
            [up.x, up.y, up.z],
        )
    }

    /// Resolves ECEF eye, aim, depth range, and optional custom up vector for arcball orientation.
    pub fn placement_with_up(&self, up_override: Option<DVec3>) -> CameraPlacement {
        let anchor = geodetic_to_ecef(self.focus);
        let frame = LocalFrame::at(self.focus.lat_deg, self.focus.lon_deg);
        let offset = |[e, n, u]: [f64; 3]| {
            frame
                .east
                .scale(e)
                .add(frame.north.scale(n))
                .add(frame.up.scale(u))
        };
        let eye = anchor.add(offset(self.eye_offset_m));
        let aim = anchor.add(offset(self.aim_offset_m));
        let up = match up_override {
            Some(u) if u.length() > 1e-6 => u.normalize(),
            _ => frame.up,
        };
        let altitude = self.altitude_m();
        let horizon = horizon_distance_m(altitude);
        let height_above_focus = (altitude - self.focus.height_m.max(0.0))
            .max(self.eye_offset_m[2])
            .max(2.0);
        let clearance = height_above_focus.min(self.eye_distance_m().max(2.0));
        let (near, _) = depth_range(clearance, horizon, self.near_m);
        let (_, far) = depth_range(altitude, horizon, self.near_m);
        CameraPlacement {
            eye,
            aim,
            up,
            fov_y_deg: self.fov_y_deg,
            near_m: near,
            far_m: far,
        }
    }

    /// Resolves camera placement matching `morph` across 3D curved globe, 2.5D local tangent
    /// plane, and steady-state canonical 2D flat map (`map_2d_morph >= 0.999`).
    ///
    /// In canonical 2D mode, the camera is positioned strictly nadir over the fixed equatorial
    /// plane (`LocalFrame::at(morph.focus.lat_deg, morph.focus.lon_deg)` with `morph.focus = (0, 0)`),
    /// keeping `view_rot` constant across arbitrary fast panning so the flat map never tilts or
    /// rotates from spherical meridian convergence.
    pub fn placement_for_morph(
        &self,
        morph: SurfaceMorphParams,
        up_override: Option<DVec3>,
    ) -> CameraPlacement {
        if is_canonical_2d_morph(morph.map_2d_morph)
            && morph.flat_blend >= CANONICAL_2D_MORPH_THRESHOLD
        {
            let focus_surface = Geodetic::new(morph.focus.lat_deg, morph.focus.lon_deg, 0.0);
            let frame = LocalFrame::at(focus_surface.lat_deg, focus_surface.lon_deg);
            let origin = geodetic_to_ecef(focus_surface);
            let focus_lat = self.focus.lat_deg.clamp(-85.051129, 85.051129);
            let focus_lon = wrap_longitude(self.focus.lon_deg);
            let dlon_deg = wrap_longitude(focus_lon - morph.focus.lon_deg);
            let dlat_deg = focus_lat - morph.focus.lat_deg;
            let east_m = dlon_deg.to_radians() * wgs84::A;
            let north_m = dlat_deg.to_radians() * wgs84::A;
            let dist = self.eye_distance_m().max(self.altitude_m()).max(0.01);
            let aim = origin
                .add(frame.east.scale(east_m))
                .add(frame.north.scale(north_m));
            let eye = aim.add(frame.up.scale(dist));
            let horizon = horizon_distance_m(dist);
            let (near, far) = depth_range(dist, horizon, self.near_m);
            return CameraPlacement {
                eye,
                aim,
                up: frame.north,
                fov_y_deg: self.fov_y_deg,
                near_m: near,
                far_m: far.max(dist * 4.0 + 100_000.0),
            };
        }
        if morph.flat_blend > 1e-6 {
            let (anchor, frame) = project_morphed_point_and_frame(
                self.focus.lat_deg,
                self.focus.lon_deg,
                self.focus.height_m,
                morph,
            );
            let offset = |[e, n, u]: [f64; 3]| {
                frame
                    .east
                    .scale(e)
                    .add(frame.north.scale(n))
                    .add(frame.up.scale(u))
            };
            let eye = anchor.add(offset(self.eye_offset_m));
            let aim = anchor.add(offset(self.aim_offset_m));
            let up = match up_override {
                Some(u) if u.length() > 1e-6 => {
                    // Re-express the ECEF up hint in the morphed tangent frame so the camera
                    // orbit plane and horizon remain strictly co-planar with the 2.5D surface.
                    let curved = LocalFrame::at(self.focus.lat_deg, self.focus.lon_deg);
                    let u_norm = u.normalize();
                    let mapped = frame
                        .east
                        .scale(u_norm.dot(curved.east))
                        .add(frame.north.scale(u_norm.dot(curved.north)))
                        .add(frame.up.scale(u_norm.dot(curved.up)));
                    if mapped.length() > 1e-6 {
                        mapped.normalize()
                    } else {
                        frame.up
                    }
                }
                _ => frame.up,
            };
            let altitude = self.altitude_m();
            let horizon = horizon_distance_m(altitude);
            let height_above_focus = (altitude - self.focus.height_m.max(0.0))
                .max(self.eye_offset_m[2])
                .max(2.0);
            let clearance = height_above_focus.min(self.eye_distance_m().max(2.0));
            let (near, _) = depth_range(clearance, horizon, self.near_m);
            let (_, far) = depth_range(altitude, horizon, self.near_m);
            return CameraPlacement {
                eye,
                aim,
                up,
                fov_y_deg: self.fov_y_deg,
                near_m: near,
                far_m: far,
            };
        }
        self.placement_with_up(up_override)
    }
}

fn screen_to_ray_from_placement(
    screen_x: f64,
    screen_y: f64,
    viewport_width: f64,
    viewport_height: f64,
    placement: CameraPlacement,
    fallback_lat_deg: f64,
    fallback_lon_deg: f64,
) -> (DVec3, DVec3) {
    let eye = placement.eye;
    let aim = placement.aim;

    let forward = aim.sub(eye).normalize();
    let cam_up = if forward.cross(placement.up).length() < 1e-6 {
        let frame = LocalFrame::at(fallback_lat_deg, fallback_lon_deg);
        if forward.cross(frame.north).length() > 1e-6 {
            frame.north
        } else if forward.cross(frame.east).length() > 1e-6 {
            frame.east
        } else if forward.cross(DVec3::new(0.0, 0.0, 1.0)).length() > 1e-6 {
            DVec3::new(0.0, 0.0, 1.0)
        } else {
            DVec3::new(0.0, 1.0, 0.0)
        }
    } else {
        placement.up
    };
    let right = forward.cross(cam_up).normalize();
    let up = right.cross(forward).normalize();

    let aspect = if viewport_height.abs() > 1e-6 {
        viewport_width / viewport_height
    } else {
        1.0
    };

    let fov_y = placement.fov_y_deg.to_radians();
    let tan_half_y = (fov_y * 0.5).tan();
    let tan_half_x = tan_half_y * aspect;

    let ndc_x = (screen_x / viewport_width.max(1.0)) * 2.0 - 1.0;
    let ndc_y = 1.0 - (screen_y / viewport_height.max(1.0)) * 2.0;

    let dir = right
        .scale(ndc_x * tan_half_x)
        .add(up.scale(ndc_y * tan_half_y))
        .add(forward)
        .normalize();

    (eye, dir)
}

/// Unprojects a 2D screen coordinate in the viewport to a 3D ray in ECEF world space.
///
/// Returns `(ray_origin, ray_direction)` in ECEF metres.
pub fn screen_to_ray(
    screen_x: f64,
    screen_y: f64,
    viewport_width: f64,
    viewport_height: f64,
    camera: &EarthCamera,
) -> (DVec3, DVec3) {
    screen_to_ray_with_up(
        screen_x,
        screen_y,
        viewport_width,
        viewport_height,
        camera,
        None,
    )
}

/// Same as [`screen_to_ray`] with an optional explicit ECEF camera-up hint.
pub fn screen_to_ray_with_up(
    screen_x: f64,
    screen_y: f64,
    viewport_width: f64,
    viewport_height: f64,
    camera: &EarthCamera,
    up_override: Option<DVec3>,
) -> (DVec3, DVec3) {
    let placement = camera.placement_with_up(up_override);
    screen_to_ray_from_placement(
        screen_x,
        screen_y,
        viewport_width,
        viewport_height,
        placement,
        camera.focus.lat_deg,
        camera.focus.lon_deg,
    )
}

/// Same as [`screen_to_ray_with_up`], honoring the active [`SurfaceMorphParams`] coordinate frame
/// (including the fixed canonical 2D map plane when `map_2d_morph >= 0.999`).
pub fn screen_to_ray_for_morph(
    screen_x: f64,
    screen_y: f64,
    viewport_width: f64,
    viewport_height: f64,
    camera: &EarthCamera,
    morph: SurfaceMorphParams,
    up_override: Option<DVec3>,
) -> (DVec3, DVec3) {
    let placement = camera.placement_for_morph(morph, up_override);
    screen_to_ray_from_placement(
        screen_x,
        screen_y,
        viewport_width,
        viewport_height,
        placement,
        camera.focus.lat_deg,
        camera.focus.lon_deg,
    )
}

/// Picks a geographic coordinate on the WGS84 ellipsoid under a screen position.
///
/// Returns `Some(Geodetic)` with surface height if the ray intersects the planet,
/// or `None` if the cursor is pointed at space.
pub fn pick_geodetic(
    screen_x: f64,
    screen_y: f64,
    viewport_width: f64,
    viewport_height: f64,
    camera: &EarthCamera,
) -> Option<Geodetic> {
    pick_geodetic_with_up(
        screen_x,
        screen_y,
        viewport_width,
        viewport_height,
        camera,
        None,
    )
}

/// Same as [`pick_geodetic`] with an optional explicit ECEF camera-up hint.
pub fn pick_geodetic_with_up(
    screen_x: f64,
    screen_y: f64,
    viewport_width: f64,
    viewport_height: f64,
    camera: &EarthCamera,
    up_override: Option<DVec3>,
) -> Option<Geodetic> {
    let (ray_origin, ray_dir) = screen_to_ray_with_up(
        screen_x,
        screen_y,
        viewport_width,
        viewport_height,
        camera,
        up_override,
    );
    let hit_ecef = raycast_ellipsoid(ray_origin, ray_dir)?;
    Some(ecef_to_geodetic(hit_ecef))
}
