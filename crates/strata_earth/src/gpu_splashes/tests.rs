use super::*;
use crate::geodesy::{geodetic_to_ecef, Geodetic};
use crate::ocean::CliffSplashEmitter;
use std::sync::Mutex;
use strata_render::gpu_ext::GpuSceneExtension;
use strata_render::scene3d::{
    RetainedCameraUniforms, RetainedScene3D, RetainedTerrainFrame, Scene3D,
};
use strata_render::Wgpu3DRenderer;

struct StandaloneSplashExt {
    pass: GpuCliffSplashPass,
    input: CliffSplashFrameInput,
}

impl GpuSceneExtension for StandaloneSplashExt {
    fn encode_compute(
        &mut self,
        ctx: &GpuExtensionFrameCtx<'_>,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        self.pass.encode_compute(ctx, encoder, &self.input);
    }

    fn render_transparent(
        &mut self,
        ctx: &GpuExtensionFrameCtx<'_>,
        pass: &mut wgpu::RenderPass<'_>,
    ) {
        self.pass.render_transparent(ctx, pass, &self.input);
    }

    fn is_animating(&self) -> bool {
        true
    }
}

#[test]
fn headless_gpu_cliff_splashes_compile_simulate_and_indirect_draw() {
    let Ok(mut renderer) = Wgpu3DRenderer::new_headless(wgpu::TextureFormat::Bgra8Unorm) else {
        return;
    };
    let lat = 37.826;
    let lon = -122.525;
    let ecef = geodetic_to_ecef(Geodetic::new(lat, lon, 0.0));
    let eye = geodetic_to_ecef(Geodetic::new(lat, lon - 0.002, 120.0));
    let mut cam = RetainedCameraUniforms::default();
    cam.eye_ecef = [eye.x, eye.y, eye.z];
    cam.sun_dir = [0.4, 0.5, 0.76];
    cam.sun_color = [1.0, 0.96, 0.90];
    cam.ambient_color = [0.28, 0.34, 0.42];
    cam.view_proj_rte = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0001, 0.0],
        [0.0, 0.0, 0.5, 1.0],
    ];
    let retained = RetainedScene3D::new(cam.clone());
    retained.update_terrain(Arc::new(RetainedTerrainFrame {
        camera: cam,
        geometry_revision: 1,
        ..Default::default()
    }));

    let relief = Arc::new(CoastalReliefSnapshot {
        revision: 7,
        resolution: 4,
        center_geo: (lat, lon),
        half_span_m: 1024.0,
        relief_rgba8: Arc::new(vec![0u8; 64]),
        cliff_emitters: Arc::new(vec![CliffSplashEmitter {
            lat_deg: lat,
            lon_deg: lon,
            ecef_pos: [ecef.x, ecef.y, ecef.z],
            seaward_en: [-1.0, 0.0],
            steepness: 0.95,
            cliff_height_m: 65.0,
            wave_exposure: 0.92,
            phase_seed: 0.25,
        }]),
    });

    let ext = Arc::new(Mutex::new(StandaloneSplashExt {
        pass: GpuCliffSplashPass::new(),
        input: CliffSplashFrameInput {
            enabled: true,
            elevation_enabled: true,
            quality: EarthQualityPreset::Low,
            wind_speed_mps: 12.0,
            wind_angle_deg: 250.0,
            sim_time_s: 1.5,
            map_2d_morph: 0.0,
            relief: Some(relief),
        },
    }));
    retained.attach_gpu_extension(ext.clone());
    let s3d = Scene3D::new().with_retained_handle(retained);
    let rgba = renderer
        .render_offscreen(&s3d, 32, 32, true, true)
        .expect("cliff splash compute + indirect draw must execute cleanly");
    assert_eq!(rgba.len(), 32 * 32 * 4);
    assert_eq!(ext.lock().unwrap().pass.active_emitter_count(), 1);
}
