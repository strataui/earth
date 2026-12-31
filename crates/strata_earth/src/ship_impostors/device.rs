use strata_render::gpu_ext::GpuExtensionFrameCtx;
use strata_render::wgpu;

use crate::geodesy::{ecef_to_geodetic, LocalFrame};

use super::{
    ShipImpostorAtlas, ShipImpostorFrameInput, MAX_SHIP_IMPOSTORS, SHIP_IMPOSTOR_WGSL,
};

fn push_f32(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_vec4(out: &mut Vec<u8>, v: [f32; 4]) {
    for x in v {
        push_f32(out, x);
    }
}

fn push_mat4(out: &mut Vec<u8>, m: [[f32; 4]; 4]) {
    for col in m {
        push_vec4(out, col);
    }
}

pub(super) struct ShipImpostorDeviceState {
    bgl: Option<wgpu::BindGroupLayout>,
    pipeline: Option<wgpu::RenderPipeline>,
    color_format: Option<wgpu::TextureFormat>,
    depth_format: Option<wgpu::TextureFormat>,
    sample_count: u32,
    uniform_buf: Option<wgpu::Buffer>,
    instance_buf: Option<wgpu::Buffer>,
    sampler: Option<wgpu::Sampler>,
    atlas_rev: u64,
    atlas_model_count: u32,
    atlas_tex: Option<(wgpu::Texture, wgpu::TextureView)>,
    instance_bytes: Vec<u8>,
    uniform_bytes: Vec<u8>,
}

impl ShipImpostorDeviceState {
    pub(super) fn new() -> Self {
        Self {
            bgl: None,
            pipeline: None,
            color_format: None,
            depth_format: None,
            sample_count: 1,
            uniform_buf: None,
            instance_buf: None,
            sampler: None,
            atlas_rev: 0,
            atlas_model_count: 0,
            atlas_tex: None,
            instance_bytes: Vec::with_capacity(MAX_SHIP_IMPOSTORS * 80),
            uniform_bytes: Vec::with_capacity(144),
        }
    }

    fn ensure_pipeline(
        &mut self,
        device: &wgpu::Device,
        color_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
        sample_count: u32,
    ) {
        if self.uniform_buf.is_none() {
            self.uniform_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("strata_earth_ship_impostor_ub"),
                size: 160,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.instance_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("strata_earth_ship_impostor_sb"),
                size: (MAX_SHIP_IMPOSTORS * 80) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.sampler = Some(device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("strata_earth_ship_impostor_sampler"),
                address_mode_u: wgpu::AddressMode::ClampToEdge,
                address_mode_v: wgpu::AddressMode::ClampToEdge,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::FilterMode::Nearest,
                ..Default::default()
            }));
        }

        let sc = sample_count.max(1);
        if self.pipeline.is_none()
            || self.color_format != Some(color_format)
            || self.depth_format != Some(depth_format)
            || self.sample_count != sc
        {
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("strata_earth_ship_impostor_wgsl"),
                source: wgpu::ShaderSource::Wgsl(SHIP_IMPOSTOR_WGSL.into()),
            });
            let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("strata_earth_ship_impostor_bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            });
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("strata_earth_ship_impostor_pl"),
                bind_group_layouts: &[&bgl],
                push_constant_ranges: &[],
            });
            let rp = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("strata_earth_ship_impostor_pipeline"),
                layout: Some(&pl),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: color_format,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: depth_format,
                    depth_write_enabled: false,
                    depth_compare: wgpu::CompareFunction::LessEqual,
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: sc,
                    ..Default::default()
                },
                multiview: None,
                cache: None,
            });
            self.bgl = Some(bgl);
            self.pipeline = Some(rp);
            self.color_format = Some(color_format);
            self.depth_format = Some(depth_format);
            self.sample_count = sc;
        }
    }

    fn ensure_atlas_uploaded(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        atlas: &ShipImpostorAtlas,
    ) {
        if self.atlas_rev == atlas.revision && self.atlas_tex.is_some() {
            return;
        }
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("strata_earth_ship_impostor_atlas"),
            size: wgpu::Extent3d {
                width: atlas.width.max(1),
                height: atlas.height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &atlas.rgba8,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(atlas.width * 4),
                rows_per_image: Some(atlas.height),
            },
            wgpu::Extent3d {
                width: atlas.width,
                height: atlas.height,
                depth_or_array_layers: 1,
            },
        );
        let view = tex.create_view(&Default::default());
        self.atlas_tex = Some((tex, view));
        self.atlas_rev = atlas.revision;
        self.atlas_model_count = atlas.model_count.max(1);
    }

    /// Renders up to 250 far-tier ship impostors + Kelvin stern wakes in 1 instanced draw call.
    pub(super) fn render_transparent(
        &mut self,
        ctx: &GpuExtensionFrameCtx<'_>,
        pass: &mut wgpu::RenderPass<'_>,
        input: &ShipImpostorFrameInput,
    ) {
        if input.instances.is_empty() || input.map_2d_morph >= 0.85 {
            return;
        }
        let Some(ref atlas) = input.atlas else {
            return;
        };
        if atlas.model_count == 0 {
            return;
        }

        self.ensure_pipeline(
            ctx.device,
            ctx.color_format,
            ctx.depth_format,
            ctx.sample_count,
        );
        self.ensure_atlas_uploaded(ctx.device, ctx.queue, atlas);

        let count = input.instances.len().min(MAX_SHIP_IMPOSTORS);
        let eye = ctx.camera.eye_ecef;
        let ib = &mut self.instance_bytes;
        ib.clear();
        for inst in input.instances.iter().take(count) {
            let p_dvec = strata_render::camera64::DVec3::new(
                inst.ecef_pos[0],
                inst.ecef_pos[1],
                inst.ecef_pos[2],
            );
            let geo = ecef_to_geodetic(p_dvec);
            let lf = LocalFrame::at(geo.lat_deg, geo.lon_deg);
            let (sh, ch) = (inst.heading_deg as f64).to_radians().sin_cos();
            let fwd = lf.east.scale(sh).add(lf.north.scale(ch)).normalize();
            let stbd = lf.east.scale(ch).add(lf.north.scale(-sh)).normalize();

            push_vec4(
                ib,
                [
                    (inst.ecef_pos[0] - eye[0]) as f32,
                    (inst.ecef_pos[1] - eye[1]) as f32,
                    (inst.ecef_pos[2] - eye[2]) as f32,
                    inst.alpha.clamp(0.0, 1.0),
                ],
            );
            push_vec4(ib, [fwd.x as f32, fwd.y as f32, fwd.z as f32, inst.width_m]);
            push_vec4(
                ib,
                [stbd.x as f32, stbd.y as f32, stbd.z as f32, inst.height_m],
            );
            push_vec4(
                ib,
                [
                    lf.up.x as f32,
                    lf.up.y as f32,
                    lf.up.z as f32,
                    inst.length_m,
                ],
            );
            push_vec4(ib, [inst.model_row as f32, inst.speed_mps, 0.0, 0.0]);
        }

        let eye_geo = ecef_to_geodetic(strata_render::camera64::DVec3::new(eye[0], eye[1], eye[2]));
        let eye_lf = LocalFrame::at(eye_geo.lat_deg, eye_geo.lon_deg);
        let sun_elev = (ctx.camera.sun_dir[0] as f64 * eye_lf.up.x
            + ctx.camera.sun_dir[1] as f64 * eye_lf.up.y
            + ctx.camera.sun_dir[2] as f64 * eye_lf.up.z) as f32;
        let sky_horizon = match ctx.camera.background {
            strata_render::scene3d::Background3D::VerticalGradient { bottom, .. } => {
                [bottom.r(), bottom.g(), bottom.b()]
            }
            strata_render::scene3d::Background3D::Solid(c) => [c.r(), c.g(), c.b()],
            strata_render::scene3d::Background3D::Transparent => [0.56, 0.72, 0.86],
        };

        let ub = &mut self.uniform_bytes;
        ub.clear();
        push_mat4(ub, ctx.camera.view_proj_rte);
        push_vec4(
            ub,
            [
                ctx.camera.sun_dir[0],
                ctx.camera.sun_dir[1],
                ctx.camera.sun_dir[2],
                sun_elev,
            ],
        );
        push_vec4(
            ub,
            [
                ctx.camera.sun_color[0],
                ctx.camera.sun_color[1],
                ctx.camera.sun_color[2],
                self.atlas_model_count as f32,
            ],
        );
        push_vec4(
            ub,
            [
                ctx.camera.ambient_color[0],
                ctx.camera.ambient_color[1],
                ctx.camera.ambient_color[2],
                ctx.camera.weather_haze.clamp(0.0, 1.0),
            ],
        );
        push_vec4(
            ub,
            [
                sky_horizon[0],
                sky_horizon[1],
                sky_horizon[2],
                input.map_2d_morph,
            ],
        );

        let ubuf = self.uniform_buf.as_ref().unwrap();
        let ibuf = self.instance_buf.as_ref().unwrap();
        ctx.queue.write_buffer(ubuf, 0, ub);
        ctx.queue.write_buffer(ibuf, 0, ib);

        let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("strata_earth_ship_impostor_bg"),
            layout: self.bgl.as_ref().unwrap(),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ubuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: ibuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(
                        &self.atlas_tex.as_ref().unwrap().1,
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(self.sampler.as_ref().unwrap()),
                },
            ],
        });

        pass.set_pipeline(self.pipeline.as_ref().unwrap());
        pass.set_bind_group(0, &bg, &[]);
        // 12 vertices per instance = 6 (impostor billboard) + 6 (Kelvin stern wake).
        pass.draw(0..12, 0..count as u32);
    }
}
