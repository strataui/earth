use strata_render::camera64::{DMat4, DVec3};

use super::camera::{CameraPlacement, EarthCamera};
use super::morph::SurfaceMorphParams;

// =========================================================================
// Double-Precision (f64) Double-Single / Float-Float RTE GPU Math
// =========================================================================

/// Splits a double-precision (f64) value into high and low single-precision (f32) floats.
///
/// This provides 48 bits of effective significand precision (24 bits high + 24 bits low),
/// preserving sub-millimeter geometric accuracy across the entire planetary scale
/// (~6.378e6 m) on standard GPU hardware without requiring native f64 shaders.
#[inline(always)]
pub fn split_f64_to_high_low(val: f64) -> (f32, f32) {
    let high = val as f32;
    let low = (val - high as f64) as f32;
    (high, low)
}

/// Splits a double-precision 3D vector (ECEF coordinate) into high and low `[f32; 3]` components.
#[inline(always)]
pub fn split_dvec3_to_high_low(val: DVec3) -> ([f32; 3], [f32; 3]) {
    val.split_high_low()
}

/// Computes Relative-To-Eye (RTE) relative position in f32 from f64 inputs directly.
#[inline(always)]
pub fn rte_relative_position_f32(pos: DVec3, eye: DVec3) -> [f32; 3] {
    let rel = pos.sub(eye);
    [rel.x as f32, rel.y as f32, rel.z as f32]
}

/// Evaluates the GPU vertex shader Relative-To-Eye (RTE) formula using split high and low floats:
/// `(pos_high - eye_high) + (pos_low - eye_low)`.
///
/// This yields sub-millimeter precision agreement with true f64 difference at planetary scale.
#[inline(always)]
pub fn rte_gpu_relative_position(
    pos_high: [f32; 3],
    pos_low: [f32; 3],
    eye_high: [f32; 3],
    eye_low: [f32; 3],
) -> [f32; 3] {
    [
        (pos_high[0] - eye_high[0]) + (pos_low[0] - eye_low[0]),
        (pos_high[1] - eye_high[1]) + (pos_low[1] - eye_low[1]),
        (pos_high[2] - eye_high[2]) + (pos_low[2] - eye_low[2]),
    ]
}

/// Uniforms for Relative-To-Eye (RTE) GPU rendering.
///
/// Encapsulates the split camera eye position and the translation-free view-projection matrix.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RteEyeUniforms {
    /// High 32 bits of camera eye in ECEF.
    pub eye_high: [f32; 3],
    pub _pad0: f32,
    /// Low 32 bits of camera eye in ECEF.
    pub eye_low: [f32; 3],
    pub _pad1: f32,
    /// Combined view-projection matrix with camera translation removed (column-major).
    pub view_proj_relative: [[f32; 4]; 4],
}

impl RteEyeUniforms {
    pub fn new(
        eye: DVec3,
        aim: DVec3,
        up: DVec3,
        fov_y_deg: f64,
        aspect: f64,
        near: f64,
        far: f64,
    ) -> Self {
        let (eye_high, eye_low) = eye.split_high_low();
        let view_rel = DMat4::view_rotation_only(eye, aim, up);
        let f = 1.0 / (fov_y_deg.to_radians() * 0.5).tan();
        let range_inv = 1.0 / (near - far);
        let proj = DMat4 {
            m: [
                f / aspect,
                0.0,
                0.0,
                0.0,
                0.0,
                f,
                0.0,
                0.0,
                0.0,
                0.0,
                far * range_inv,
                -1.0,
                0.0,
                0.0,
                near * far * range_inv,
                0.0,
            ],
        };
        let vp = proj.multiply(&view_rel);

        let mut vp_cols = [[0.0f32; 4]; 4];
        for (col, col_slice) in vp_cols.iter_mut().enumerate() {
            for (row, cell) in col_slice.iter_mut().enumerate() {
                *cell = vp.m[col * 4 + row] as f32;
            }
        }

        Self {
            eye_high,
            _pad0: 0.0,
            eye_low,
            _pad1: 0.0,
            view_proj_relative: vp_cols,
        }
    }

    pub fn from_camera(camera: &EarthCamera, viewport_width: f64, viewport_height: f64) -> Self {
        let placement = camera.placement();
        let aspect = (viewport_width / viewport_height.max(1.0)).max(0.01);
        Self::new(
            placement.eye,
            placement.aim,
            placement.up,
            placement.fov_y_deg,
            aspect,
            placement.near_m,
            placement.far_m,
        )
    }

    /// Transforms a split RTE vertex position to clip-space coordinates `[x, y, z, w]`.
    pub fn transform_point_clip(&self, pos_high: [f32; 3], pos_low: [f32; 3]) -> [f32; 4] {
        let rel = rte_gpu_relative_position(pos_high, pos_low, self.eye_high, self.eye_low);
        let m = &self.view_proj_relative;
        [
            m[0][0] * rel[0] + m[1][0] * rel[1] + m[2][0] * rel[2] + m[3][0],
            m[0][1] * rel[0] + m[1][1] * rel[1] + m[2][1] * rel[2] + m[3][1],
            m[0][2] * rel[0] + m[1][2] * rel[1] + m[2][2] * rel[2] + m[3][2],
            m[0][3] * rel[0] + m[1][3] * rel[1] + m[2][3] * rel[2] + m[3][3],
        ]
    }
}

/// Six normalized view-frustum clip planes in RTE `(point - eye)` coordinates (`f64`).
///
/// Each plane satisfies `a * rel.x + b * rel.y + c * rel.z + d >= 0` inside the frustum.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Frustum6 {
    pub planes: [[f64; 4]; 6],
    pub eye: DVec3,
}

impl Frustum6 {
    /// Extracts the 6 exact clip planes from `camera` and viewport size in `f64`.
    pub fn from_camera(camera: &EarthCamera, viewport_w: f64, viewport_h: f64) -> Self {
        Self::from_camera_with_up(camera, None, viewport_w, viewport_h)
    }

    /// Extracts the 6 exact clip planes from `camera` with an optional custom up vector.
    pub fn from_camera_with_up(
        camera: &EarthCamera,
        up_override: Option<DVec3>,
        viewport_w: f64,
        viewport_h: f64,
    ) -> Self {
        let placement = camera.placement_with_up(up_override);
        let aspect = (viewport_w.max(1.0) / viewport_h.max(1.0)).max(0.01);
        Self::new(
            placement.eye,
            placement.aim,
            placement.up,
            placement.fov_y_deg,
            aspect,
            placement.near_m,
            placement.far_m,
        )
    }

    pub fn new(
        eye: DVec3,
        aim: DVec3,
        up: DVec3,
        fov_y_deg: f64,
        aspect: f64,
        near: f64,
        far: f64,
    ) -> Self {
        let view_rel = DMat4::view_rotation_only(eye, aim, up);
        let f = 1.0 / (fov_y_deg.to_radians() * 0.5).tan();
        let range_inv = 1.0 / (near - far);
        let proj = DMat4 {
            m: [
                f / aspect,
                0.0,
                0.0,
                0.0,
                0.0,
                f,
                0.0,
                0.0,
                0.0,
                0.0,
                far * range_inv,
                -1.0,
                0.0,
                0.0,
                near * far * range_inv,
                0.0,
            ],
        };
        let vp = proj.multiply(&view_rel);
        let m = &vp.m;
        let row = |r: usize| [m[r], m[4 + r], m[8 + r], m[12 + r]];
        let r0 = row(0);
        let r1 = row(1);
        let r2 = row(2);
        let r3 = row(3);
        let norm = |p: [f64; 4]| -> [f64; 4] {
            let len = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt().max(1e-12);
            [p[0] / len, p[1] / len, p[2] / len, p[3] / len]
        };
        let add = |a: [f64; 4], b: [f64; 4]| [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]];
        let sub = |a: [f64; 4], b: [f64; 4]| [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]];
        Self {
            planes: [
                norm(add(r3, r0)), // Left
                norm(sub(r3, r0)), // Right
                norm(add(r3, r1)), // Bottom
                norm(sub(r3, r1)), // Top
                norm(r2),          // Near
                norm(sub(r3, r2)), // Far
            ],
            eye,
        }
    }

    #[inline]
    pub fn intersects_sphere(&self, center: DVec3, radius: f64) -> bool {
        let rx = center.x - self.eye.x;
        let ry = center.y - self.eye.y;
        let rz = center.z - self.eye.z;
        for p in &self.planes {
            if p[0] * rx + p[1] * ry + p[2] * rz + p[3] < -radius {
                return false;
            }
        }
        true
    }
}

/// Builds a [`strata_render::scene3d::RetainedCameraUniforms`] packet from an [`EarthCamera`].
pub fn retained_camera_uniforms(
    camera: &EarthCamera,
    viewport_w: f64,
    viewport_h: f64,
    sun_dir: [f32; 3],
    sun_color: [f32; 3],
    ambient_color: [f32; 3],
    background: strata_render::scene3d::Background3D,
) -> strata_render::scene3d::RetainedCameraUniforms {
    retained_camera_uniforms_with_up(
        camera,
        None,
        viewport_w,
        viewport_h,
        sun_dir,
        sun_color,
        ambient_color,
        background,
    )
}

#[allow(clippy::too_many_arguments)]
fn retained_camera_uniforms_from_placement(
    placement: CameraPlacement,
    viewport_w: f64,
    viewport_h: f64,
    sun_dir: [f32; 3],
    sun_color: [f32; 3],
    ambient_color: [f32; 3],
    background: strata_render::scene3d::Background3D,
) -> strata_render::scene3d::RetainedCameraUniforms {
    let aspect = (viewport_w.max(1.0) / viewport_h.max(1.0)).max(0.01);
    let view_rel = DMat4::view_rotation_only(placement.eye, placement.aim, placement.up);
    let f = 1.0 / (placement.fov_y_deg.to_radians() * 0.5).tan();
    let range_inv = 1.0 / (placement.near_m - placement.far_m);
    let proj_d = DMat4 {
        m: [
            f / aspect,
            0.0,
            0.0,
            0.0,
            0.0,
            f,
            0.0,
            0.0,
            0.0,
            0.0,
            placement.far_m * range_inv,
            -1.0,
            0.0,
            0.0,
            placement.near_m * placement.far_m * range_inv,
            0.0,
        ],
    };
    let vp_d = proj_d.multiply(&view_rel);
    let to_cols = |d: &DMat4| -> [[f32; 4]; 4] {
        let mut out = [[0.0f32; 4]; 4];
        for (c, col) in out.iter_mut().enumerate() {
            for (r, cell) in col.iter_mut().enumerate() {
                *cell = d.m[c * 4 + r] as f32;
            }
        }
        out
    };
    strata_render::scene3d::RetainedCameraUniforms {
        proj: to_cols(&proj_d),
        view_rot: to_cols(&view_rel),
        view_proj_rte: to_cols(&vp_d),
        eye_ecef: [placement.eye.x, placement.eye.y, placement.eye.z],
        sun_dir,
        sun_color,
        ambient_color,
        background,
        near: placement.near_m as f32,
        far: placement.far_m as f32,
        ..Default::default()
    }
}

/// Same as [`retained_camera_uniforms`] with an optional explicit ECEF camera up vector.
#[allow(clippy::too_many_arguments)]
pub fn retained_camera_uniforms_with_up(
    camera: &EarthCamera,
    up_override: Option<DVec3>,
    viewport_w: f64,
    viewport_h: f64,
    sun_dir: [f32; 3],
    sun_color: [f32; 3],
    ambient_color: [f32; 3],
    background: strata_render::scene3d::Background3D,
) -> strata_render::scene3d::RetainedCameraUniforms {
    let placement = camera.placement_with_up(up_override);
    retained_camera_uniforms_from_placement(
        placement,
        viewport_w,
        viewport_h,
        sun_dir,
        sun_color,
        ambient_color,
        background,
    )
}

/// Same as [`retained_camera_uniforms_with_up`], honoring the active [`SurfaceMorphParams`] frame
/// (including the fixed canonical 2D map plane when `map_2d_morph >= 0.999`).
#[allow(clippy::too_many_arguments)]
pub fn retained_camera_uniforms_for_morph(
    camera: &EarthCamera,
    morph: SurfaceMorphParams,
    up_override: Option<DVec3>,
    viewport_w: f64,
    viewport_h: f64,
    sun_dir: [f32; 3],
    sun_color: [f32; 3],
    ambient_color: [f32; 3],
    background: strata_render::scene3d::Background3D,
) -> strata_render::scene3d::RetainedCameraUniforms {
    let placement = camera.placement_for_morph(morph, up_override);
    retained_camera_uniforms_from_placement(
        placement,
        viewport_w,
        viewport_h,
        sun_dir,
        sun_color,
        ambient_color,
        background,
    )
}

