use super::*;
use crate::geodesy::{
    project_morphed_point_and_frame, stabilized_surface_morph, Geodetic, TileProjection,
};
use crate::scene::{EarthQualityPreset, OceanWavesConfig};
use std::sync::{Arc, Mutex};
use strata_render::gpu_ext::GpuSceneExtension;
use strata_render::scene3d::{
    RetainedCameraUniforms, RetainedScene3D, RetainedTerrainFrame, Scene3D,
};
use strata_render::Wgpu3DRenderer;

#[test]
fn radial_cdlod_mesh_has_expected_budget_and_coverage() {
    let (verts, idxs) = build_radial_cdlod_ocean_mesh();
    assert_eq!(idxs.len() % 3, 0);
    let tris = idxs.len() / 3;
    assert!(
        tris > 15_000 && tris < 24_000,
        "expected ~17.4K triangles, got {tris}"
    );
    let max_extent = verts
        .iter()
        .fold(0.0f32, |m, v| m.max(v.east_m.abs()).max(v.north_m.abs()));
    assert!(
        (max_extent - 65_536.0).abs() < 1.0,
        "expected ±65,536 m coverage, got {max_extent}"
    );
    // Verify every index is in bounds.
    assert!(idxs.iter().all(|&i| (i as usize) < verts.len()));
}

#[test]
fn fft_tier_matches_quality_presets() {
    assert_eq!(
        OceanFftTier::for_quality(EarthQualityPreset::Low),
        OceanFftTier {
            size: 128,
            cascades: 2
        }
    );
    assert_eq!(
        OceanFftTier::for_quality(EarthQualityPreset::High),
        OceanFftTier {
            size: 128,
            cascades: 3
        }
    );
    assert_eq!(
        OceanFftTier::for_quality(EarthQualityPreset::Ultra),
        OceanFftTier {
            size: 256,
            cascades: 3
        }
    );
}

struct StandaloneOceanExt {
    pass: GpuOceanPass,
    input: OceanGpuFrameInput,
}

impl GpuSceneExtension for StandaloneOceanExt {
    fn label(&self) -> &str {
        "test_gpu_ocean"
    }

    fn encode_compute(
        &mut self,
        ctx: &GpuExtensionFrameCtx<'_>,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        self.pass.encode_compute(ctx, encoder, &self.input);
    }

    fn render_water(
        &mut self,
        ctx: &GpuExtensionFrameCtx<'_>,
        pass: &mut wgpu::RenderPass<'_>,
    ) {
        self.pass.render_water(ctx, pass, &self.input);
    }

    fn is_animating(&self) -> bool {
        self.input.enabled
    }
}

#[test]
fn headless_gpu_ocean_wgsl_compiles_and_renders_valid_frame() {
    let Ok(mut renderer) = Wgpu3DRenderer::new_headless(wgpu::TextureFormat::Bgra8Unorm) else {
        return;
    };
    let focus = Geodetic::new(37.75, -122.65, 0.0);
    let eye = crate::geodesy::geodetic_to_ecef(Geodetic::new(37.75, -122.65, 450.0));
    let mut cam = RetainedCameraUniforms::default();
    cam.eye_ecef = [eye.x, eye.y, eye.z];
    cam.sun_dir = [0.4, 0.5, 0.76];
    cam.sun_color = [1.0, 0.96, 0.90];
    cam.ambient_color = [0.24, 0.30, 0.40];
    cam.view_proj_rte = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0001, 0.0],
        [0.0, 0.0, 0.5, 1.0],
    ];
    let scene = RetainedScene3D::new(cam.clone());
    scene.update_terrain(Arc::new(RetainedTerrainFrame {
        camera: cam,
        geometry_revision: 1,
        ..Default::default()
    }));

    let ext = Arc::new(Mutex::new(StandaloneOceanExt {
        pass: GpuOceanPass::new(),
        input: OceanGpuFrameInput {
            enabled: true,
            quality: EarthQualityPreset::High,
            config: OceanWavesConfig::enabled(),
            wind_speed_mps: 11.0,
            wind_angle_deg: 240.0,
            sim_time_s: 4.25,
            focus,
            ..Default::default()
        },
    }));
    scene.attach_gpu_extension(ext.clone());

    let s3d = Scene3D::new().with_retained_handle(scene);
    let rgba = renderer
        .render_offscreen(&s3d, 64, 64, true, true)
        .expect("ocean compute + render_water pass must execute cleanly");
    assert_eq!(rgba.len(), 64 * 64 * 4);
    assert!(ext.lock().unwrap().pass.has_initialized_spectrum());
}

#[test]
fn ocean_wave_uvs_are_strictly_world_locked_under_pan_orbit_and_zoom() {
    let cascades = OCEAN_CASCADE_LENGTHS_M;
    let eval_uvs =
        |anchor: OceanAnchorFrame, p_world: strata_render::camera64::DVec3| -> [[f32; 2]; 3] {
            let rel = p_world.sub(anchor.origin_ecef);
            let en_x = rel.dot(anchor.frame.east) as f32;
            let en_y = rel.dot(anchor.frame.north) as f32;
            let merc_x = en_x * anchor.inv_east_scale;
            let merc_y = en_y * anchor.inv_north_scale;
            [
                [
                    (anchor.uv0_origin[0] + merc_x / cascades[0]).rem_euclid(1.0),
                    (anchor.uv0_origin[1] + merc_y / cascades[0]).rem_euclid(1.0),
                ],
                [
                    (anchor.uv1_origin[0] + merc_x / cascades[1]).rem_euclid(1.0),
                    (anchor.uv1_origin[1] + merc_y / cascades[1]).rem_euclid(1.0),
                ],
                [
                    (anchor.uv2_origin[0] + merc_x / cascades[2]).rem_euclid(1.0),
                    (anchor.uv2_origin[1] + merc_y / cascades[2]).rem_euclid(1.0),
                ],
            ]
        };
    let wrap_diff = |a: f32, b: f32| -> f32 {
        let d = (a - b).rem_euclid(1.0);
        d.min(1.0 - d)
    };

    for lat in [0.0f64, 45.0, 64.0] {
        for flat_t in [0.0f64, 1.0] {
            let focus = Geodetic::new(lat, -22.5, 0.0);
            let morph =
                stabilized_surface_morph(focus, flat_t, 0.0, TileProjection::WebMercator);
            // Fixed target point on the ocean surface near focus.
            let (p_world, _) =
                project_morphed_point_and_frame(lat + 0.0012, -22.5 + 0.0018, 0.0, morph);

            let (base_ecef, base_frame) =
                project_morphed_point_and_frame(lat, -22.5, 0.0, morph);
            let base_eye = base_ecef.add(base_frame.up.scale(120.0));
            let base_uvs = eval_uvs(
                compute_ocean_anchor_frame(base_eye, morph, cascades),
                p_world,
            );

            // Orbit 360°, pan E/W/N/S, and zoom across mesh_scale boundaries (40 m -> 300 m -> 2400 m).
            let test_eyes = [
                base_ecef
                    .add(base_frame.east.scale(237.0))
                    .add(base_frame.up.scale(120.0)),
                base_ecef
                    .add(base_frame.north.scale(419.0))
                    .add(base_frame.up.scale(120.0)),
                base_ecef.add(base_frame.up.scale(40.0)),
                base_ecef.add(base_frame.up.scale(320.0)),
                base_ecef.add(base_frame.up.scale(2400.0)),
                base_ecef
                    .add(base_frame.east.scale(500.0))
                    .add(base_frame.north.scale(-300.0))
                    .add(base_frame.up.scale(180.0)),
                base_ecef
                    .add(base_frame.east.scale(-420.0))
                    .add(base_frame.north.scale(-350.0))
                    .add(base_frame.up.scale(180.0)),
            ];
            let tol = if flat_t >= 0.99 { 0.01 } else { 0.025 };
            for (i, eye) in test_eyes.into_iter().enumerate() {
                let uvs = eval_uvs(compute_ocean_anchor_frame(eye, morph, cascades), p_world);
                for c in 0..3 {
                    let du = wrap_diff(base_uvs[c][0], uvs[c][0]);
                    let dv = wrap_diff(base_uvs[c][1], uvs[c][1]);
                    assert!(
                        du < tol && dv < tol,
                        "wave UV drifted at lat={lat}, flat_t={flat_t}, case={i}, cascade={c}: du={du}, dv={dv} (tol={tol})"
                    );
                }
            }
        }
    }
}

#[test]
fn wgs84_principal_curvature_matches_ellipsoid_over_50km() {
    for lat in [0.0f64, 45.0, 65.0] {
        let focus = Geodetic::new(lat, 10.0, 0.0);
        let morph = stabilized_surface_morph(focus, 0.0, 0.0, TileProjection::WebMercator);
        let eye = crate::geodesy::geodetic_to_ecef(Geodetic::new(lat, 10.0, 500.0));
        let anchor = compute_ocean_anchor_frame(eye, morph, OCEAN_CASCADE_LENGTHS_M);

        // Sample points 40 km North and 40 km East of origin on the true WGS84 ellipsoid.
        let dlat = (40_000.0 / wgs84::A).to_degrees();
        let dlon = (40_000.0 / (wgs84::A * anchor.snapped_lat.to_radians().cos())).to_degrees();
        for (plat, plon) in [
            (anchor.snapped_lat + dlat, anchor.snapped_lon),
            (anchor.snapped_lat, anchor.snapped_lon + dlon),
        ] {
            let p_true = crate::geodesy::geodetic_to_ecef(Geodetic::new(plat, plon, 0.0));
            let rel = p_true.sub(anchor.origin_ecef);
            let en_x = rel.dot(anchor.frame.east) as f32;
            let en_y = rel.dot(anchor.frame.north) as f32;
            let true_drop = rel.dot(anchor.frame.up) as f32;

            let ex = en_x * anchor.inv_rn;
            let ny = en_y * anchor.inv_rm;
            let u_curv = ex * ex + ny * ny;
            let approx_drop = -0.5 * (en_x * ex + en_y * ny) * (1.0 + 0.25 * u_curv);
            assert!(
                (true_drop - approx_drop).abs() < 0.08,
                "WGS84 curvature error at lat={lat}: true={true_drop}, approx={approx_drop}"
            );
        }
    }
}

#[test]
fn ocean_sss_uses_per_pixel_wave_height_and_nyquist_vertex_attenuation() {
    assert!(
        !OCEAN_SURFACE_WGSL.contains("wave_height_m"),
        "SSS crest height must not rely on vertex-interpolated wave_height_m varying"
    );
    assert!(
        OCEAN_SURFACE_WGSL.contains("var px_wave_h = d0.z;")
            && OCEAN_SURFACE_WGSL.contains("px_wave_h += d1.z * w1;")
            && OCEAN_SURFACE_WGSL.contains("px_wave_h += d2.z * w2;")
            && OCEAN_SURFACE_WGSL.contains("let crest_h = clamp((px_wave_h + 0.2) * 0.45"),
        "fs_main must compute SSS crest_h from world-locked per-pixel d0/d1/d2 displacement"
    );
    assert!(
        OCEAN_SURFACE_WGSL.contains("let vertex_step_m = max(4.0 * scale, cheb_en / 16.0);")
            && OCEAN_SURFACE_WGSL.contains("let nyq1 = 1.0 - smoothstep")
            && OCEAN_SURFACE_WGSL.contains("let nyq2 = 1.0 - smoothstep"),
        "vs_main must Nyquist-attenuate FFT cascades against local clipmap vertex spacing"
    );
}
