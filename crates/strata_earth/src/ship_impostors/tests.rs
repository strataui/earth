use super::*;
use crate::geodesy::{geodetic_to_ecef, Geodetic};
use std::sync::Mutex;
use strata_render::gpu_ext::GpuSceneExtension;
use strata_render::scene3d::{
    RetainedCameraUniforms, RetainedScene3D, RetainedTerrainFrame, Scene3D,
};
use strata_render::Wgpu3DRenderer;

struct StandaloneImpostorExt {
    pass: GpuShipImpostorPass,
    input: ShipImpostorFrameInput,
}

impl GpuSceneExtension for StandaloneImpostorExt {
    fn render_transparent(
        &mut self,
        ctx: &GpuExtensionFrameCtx<'_>,
        pass: &mut wgpu::RenderPass<'_>,
    ) {
        self.pass.render_transparent(ctx, pass, &self.input);
    }
}

#[test]
fn bake_real_ship_glb_into_8_angle_atlas_and_render_in_1_draw_call() {
    // Load real sailboat GLB from repo assets if present, otherwise use an empty placeholder.
    let glb_path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../examples/earth_preview/assets/ships/low/sailboat.glb"
    );
    let bytes: Arc<[u8]> = std::fs::read(glb_path).unwrap_or_default().into();
    let has_asset = !bytes.is_empty();
    let atlas = Arc::new(bake_ship_impostor_atlas(&[ShipImpostorModelSpec {
        glb_bytes: bytes,
        target_length_m: 16.0,
        waterline_y_norm: 0.141,
        bow_heading_offset_deg: 0.0,
    }]));
    assert_eq!(atlas.width, 512);
    assert_eq!(atlas.height, 32);
    assert_eq!(atlas.model_count, 1);
    assert_eq!(atlas.rgba8.len(), 512 * 32 * 4);
    if has_asset {
        let opaque_px = atlas.rgba8.chunks_exact(4).filter(|p| p[3] > 20).count();
        assert!(
            opaque_px > 40,
            "expected 8-angle baked sailboat silhouette pixels, got {opaque_px}"
        );
    }

    let Ok(mut renderer) = Wgpu3DRenderer::new_headless(wgpu::TextureFormat::Bgra8Unorm) else {
        return;
    };
    let pos = geodetic_to_ecef(Geodetic::new(37.75, -122.65, 0.0));
    let eye = geodetic_to_ecef(Geodetic::new(37.75, -122.66, 200.0));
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
    let meta = atlas.models[0];
    let inst = ShipImpostorInstance {
        ecef_pos: [pos.x, pos.y, pos.z],
        heading_deg: 45.0,
        model_row: 0,
        width_m: meta.full_width_m,
        height_m: meta.above_water_height_m,
        length_m: meta.length_m,
        alpha: 1.0,
        speed_mps: 2.2,
    };
    retained.attach_gpu_extension(Arc::new(Mutex::new(StandaloneImpostorExt {
        pass: GpuShipImpostorPass::new(),
        input: ShipImpostorFrameInput {
            atlas: Some(atlas),
            instances: Arc::new(vec![inst]),
            map_2d_morph: 0.0,
        },
    })));
    let s3d = Scene3D::new().with_retained_handle(retained);
    let rgba = renderer
        .render_offscreen(&s3d, 32, 32, true, true)
        .expect("ship impostor 1-draw pass must execute cleanly");
    assert_eq!(rgba.len(), 32 * 32 * 4);
}
