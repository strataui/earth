use strata_render::gpu_ext::GpuExtensionFrameCtx;
use strata_render::wgpu;

use crate::geodesy::{geodetic_to_ecef, Geodetic, LocalFrame};
use crate::ocean::MAX_CLIFF_SPLASH_EMITTERS;

use super::{
    cliff_splash_particle_budget, CliffSplashFrameInput, CLIFF_SPLASH_COMPUTE_WGSL,
    CLIFF_SPLASH_RENDER_WGSL,
};

fn push_f32(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_u32(out: &mut Vec<u8>, v: u32) {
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

fn invert_mat4_f64(m: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut a = [0.0f64; 16];
    for c in 0..4 {
        for r in 0..4 {
            a[c * 4 + r] = m[c][r] as f64;
        }
    }
    let mut inv = [0.0f64; 16];
    inv[0] = a[5] * a[10] * a[15] - a[5] * a[11] * a[14] - a[9] * a[6] * a[15]
        + a[9] * a[7] * a[14]
        + a[13] * a[6] * a[11]
        - a[13] * a[7] * a[10];
    inv[4] = -a[4] * a[10] * a[15] + a[4] * a[11] * a[14] + a[8] * a[6] * a[15]
        - a[8] * a[7] * a[14]
        - a[12] * a[6] * a[11]
        + a[12] * a[7] * a[10];
    inv[8] = a[4] * a[9] * a[15] - a[4] * a[11] * a[13] - a[8] * a[5] * a[15]
        + a[8] * a[7] * a[13]
        + a[12] * a[5] * a[11]
        - a[12] * a[7] * a[9];
    inv[12] = -a[4] * a[9] * a[14] + a[4] * a[10] * a[13] + a[8] * a[5] * a[14]
        - a[8] * a[6] * a[13]
        - a[12] * a[5] * a[10]
        + a[12] * a[6] * a[9];
    inv[1] = -a[1] * a[10] * a[15] + a[1] * a[11] * a[14] + a[9] * a[2] * a[15]
        - a[9] * a[3] * a[14]
        - a[13] * a[2] * a[11]
        + a[13] * a[3] * a[10];
    inv[5] = a[0] * a[10] * a[15] - a[0] * a[11] * a[14] - a[8] * a[2] * a[15]
        + a[8] * a[3] * a[14]
        + a[12] * a[2] * a[11]
        - a[12] * a[3] * a[10];
    inv[9] = -a[0] * a[9] * a[15] + a[0] * a[11] * a[13] + a[8] * a[1] * a[15]
        - a[8] * a[3] * a[13]
        - a[12] * a[1] * a[11]
        + a[12] * a[3] * a[9];
    inv[13] = a[0] * a[9] * a[14] - a[0] * a[10] * a[13] - a[8] * a[1] * a[14]
        + a[8] * a[2] * a[13]
        + a[12] * a[1] * a[10]
        - a[12] * a[2] * a[9];
    inv[2] = a[1] * a[6] * a[15] - a[1] * a[7] * a[14] - a[5] * a[2] * a[15]
        + a[5] * a[3] * a[14]
        + a[13] * a[2] * a[7]
        - a[13] * a[3] * a[6];
    inv[6] = -a[0] * a[6] * a[15] + a[0] * a[7] * a[14] + a[4] * a[2] * a[15]
        - a[4] * a[3] * a[14]
        - a[12] * a[2] * a[7]
        + a[12] * a[3] * a[6];
    inv[10] = a[0] * a[5] * a[15] - a[0] * a[7] * a[13] - a[4] * a[1] * a[15]
        + a[4] * a[3] * a[13]
        + a[12] * a[1] * a[7]
        - a[12] * a[3] * a[5];
    inv[14] = -a[0] * a[5] * a[14] + a[0] * a[6] * a[13] + a[4] * a[1] * a[14]
        - a[4] * a[2] * a[13]
        - a[12] * a[1] * a[6]
        + a[12] * a[2] * a[5];
    inv[3] = -a[1] * a[6] * a[11] + a[1] * a[7] * a[10] + a[5] * a[2] * a[11]
        - a[5] * a[3] * a[10]
        - a[9] * a[2] * a[7]
        + a[9] * a[3] * a[6];
    inv[7] = a[0] * a[6] * a[11] - a[0] * a[7] * a[10] - a[4] * a[2] * a[11]
        + a[4] * a[3] * a[10]
        + a[8] * a[2] * a[7]
        - a[8] * a[3] * a[6];
    inv[11] = -a[0] * a[5] * a[11] + a[0] * a[7] * a[9] + a[4] * a[1] * a[11]
        - a[4] * a[3] * a[9]
        - a[8] * a[1] * a[7]
        + a[8] * a[3] * a[5];
    inv[15] = a[0] * a[5] * a[10] - a[0] * a[6] * a[9] - a[4] * a[1] * a[10]
        + a[4] * a[2] * a[9]
        + a[8] * a[1] * a[6]
        - a[8] * a[2] * a[5];
    let det = a[0] * inv[0] + a[1] * inv[4] + a[2] * inv[8] + a[3] * inv[12];
    if !det.is_finite() || det.abs() < 1e-24 {
        return [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
    }
    let inv_det = 1.0 / det;
    let mut out = [[0.0f32; 4]; 4];
    for c in 0..4 {
        for r in 0..4 {
            out[c][r] = (inv[c * 4 + r] * inv_det) as f32;
        }
    }
    out
}

struct SplashPoolResources {
    max_particles: u32,
    sim_params_buf: wgpu::Buffer,
    emitters_buf: wgpu::Buffer,
    particles_buf: wgpu::Buffer,
    live_indices_buf: wgpu::Buffer,
    indirect_buf: wgpu::Buffer,
    compute_bg: wgpu::BindGroup,
}

pub(super) struct CliffSplashDeviceState {
    compute_bgl: Option<wgpu::BindGroupLayout>,
    reset_pipeline: Option<wgpu::ComputePipeline>,
    sim_pipeline: Option<wgpu::ComputePipeline>,

    render_bgl: Option<wgpu::BindGroupLayout>,
    render_pipeline: Option<wgpu::RenderPipeline>,
    render_color_format: Option<wgpu::TextureFormat>,
    render_depth_format: Option<wgpu::TextureFormat>,
    render_sample_count: u32,
    render_uniform_buf: Option<wgpu::Buffer>,
    fallback_depth_tex: Option<(wgpu::Texture, wgpu::TextureView)>,

    pool: Option<SplashPoolResources>,
    uploaded_relief_rev: u64,
    pub(super) active_emitter_count: u32,
    anchor_ecef: [f64; 3],
    anchor_up: [f32; 3],
    need_particle_reset: bool,
    render_uniform_bytes: Vec<u8>,
}

impl CliffSplashDeviceState {
    pub(super) fn new() -> Self {
        Self {
            compute_bgl: None,
            reset_pipeline: None,
            sim_pipeline: None,
            render_bgl: None,
            render_pipeline: None,
            render_color_format: None,
            render_depth_format: None,
            render_sample_count: 1,
            render_uniform_buf: None,
            fallback_depth_tex: None,
            pool: None,
            uploaded_relief_rev: 0,
            active_emitter_count: 0,
            anchor_ecef: [0.0; 3],
            anchor_up: [0.0, 0.0, 1.0],
            need_particle_reset: true,
            render_uniform_bytes: Vec::with_capacity(288),
        }
    }

    fn ensure_compute_pipeline(&mut self, device: &wgpu::Device) {
        if self.sim_pipeline.is_some() {
            return;
        }
        let cmod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("strata_earth_cliff_splash_compute_wgsl"),
            source: wgpu::ShaderSource::Wgsl(CLIFF_SPLASH_COMPUTE_WGSL.into()),
        });
        let cbgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("strata_earth_cliff_splash_cbgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let cpl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("strata_earth_cliff_splash_cpl"),
            bind_group_layouts: &[&cbgl],
            push_constant_ranges: &[],
        });
        self.reset_pipeline = Some(device.create_compute_pipeline(
            &wgpu::ComputePipelineDescriptor {
                label: Some("cs_reset_indirect"),
                layout: Some(&cpl),
                module: &cmod,
                entry_point: Some("cs_reset_indirect"),
                compilation_options: Default::default(),
                cache: None,
            },
        ));
        self.sim_pipeline = Some(device.create_compute_pipeline(
            &wgpu::ComputePipelineDescriptor {
                label: Some("cs_simulate_cliff_splashes"),
                layout: Some(&cpl),
                module: &cmod,
                entry_point: Some("cs_simulate_cliff_splashes"),
                compilation_options: Default::default(),
                cache: None,
            },
        ));
        self.compute_bgl = Some(cbgl);

        self.render_uniform_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("strata_earth_cliff_splash_ub"),
            size: 320,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }));
        let fb_depth = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("strata_earth_cliff_splash_fb_depth"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let fb_depth_view = fb_depth.create_view(&Default::default());
        self.fallback_depth_tex = Some((fb_depth, fb_depth_view));
    }

    fn ensure_render_pipeline(
        &mut self,
        device: &wgpu::Device,
        color_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
        sample_count: u32,
    ) {
        let sc = sample_count.max(1);
        if self.render_pipeline.is_some()
            && self.render_color_format == Some(color_format)
            && self.render_depth_format == Some(depth_format)
            && self.render_sample_count == sc
        {
            return;
        }
        let rmod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("strata_earth_cliff_splash_render_wgsl"),
            source: wgpu::ShaderSource::Wgsl(CLIFF_SPLASH_RENDER_WGSL.into()),
        });
        let rbgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("strata_earth_cliff_splash_rbgl"),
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
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let rpl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("strata_earth_cliff_splash_rpl"),
            bind_group_layouts: &[&rbgl],
            push_constant_ranges: &[],
        });
        let rp = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("strata_earth_cliff_splash_pipeline"),
            layout: Some(&rpl),
            vertex: wgpu::VertexState {
                module: &rmod,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &rmod,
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
        self.render_bgl = Some(rbgl);
        self.render_pipeline = Some(rp);
        self.render_color_format = Some(color_format);
        self.render_depth_format = Some(depth_format);
        self.render_sample_count = sc;
    }

    fn ensure_pipelines(
        &mut self,
        device: &wgpu::Device,
        color_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
        sample_count: u32,
    ) {
        self.ensure_compute_pipeline(device);
        self.ensure_render_pipeline(device, color_format, depth_format, sample_count);
    }

    fn ensure_pool(&mut self, device: &wgpu::Device, max_particles: u32) {
        if self
            .pool
            .as_ref()
            .is_some_and(|p| p.max_particles == max_particles)
        {
            return;
        }
        let sim_params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("strata_earth_cliff_splash_sim_params"),
            size: 64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let emitters_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("strata_earth_cliff_splash_emitters"),
            size: (MAX_CLIFF_SPLASH_EMITTERS as u64) * 64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let particles_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("strata_earth_cliff_splash_particles"),
            size: (max_particles as u64) * 48,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let live_indices_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("strata_earth_cliff_splash_live_indices"),
            size: (max_particles as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let indirect_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("strata_earth_cliff_splash_indirect"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let compute_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("strata_earth_cliff_splash_cbg"),
            layout: self.compute_bgl.as_ref().unwrap(),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: sim_params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: emitters_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: particles_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: live_indices_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: indirect_buf.as_entire_binding(),
                },
            ],
        });
        self.pool = Some(SplashPoolResources {
            max_particles,
            sim_params_buf,
            emitters_buf,
            particles_buf,
            live_indices_buf,
            indirect_buf,
            compute_bg,
        });
        self.need_particle_reset = true;
    }

    /// Simulates active cliff splash particles in compute (0.00 ms early-out when 0 emitters).
    pub(super) fn encode_compute(
        &mut self,
        ctx: &GpuExtensionFrameCtx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        input: &CliffSplashFrameInput,
    ) {
        let Some(relief) = input.relief.as_ref().filter(|r| {
            input.enabled
                && input.elevation_enabled
                && input.map_2d_morph < 0.25
                && !r.cliff_emitters.is_empty()
        }) else {
            self.active_emitter_count = 0;
            return;
        };

        self.ensure_pipelines(
            ctx.device,
            ctx.color_format,
            ctx.depth_format,
            ctx.sample_count,
        );
        let budget = cliff_splash_particle_budget(input.quality);
        self.ensure_pool(ctx.device, budget);

        let pool = self.pool.as_ref().unwrap();
        let emitter_count = relief.cliff_emitters.len().min(MAX_CLIFF_SPLASH_EMITTERS);

        if relief.revision != self.uploaded_relief_rev {
            let (c_lat, c_lon) = relief.center_geo;
            let next_anchor = geodetic_to_ecef(Geodetic::new(c_lat, c_lon, 0.0));
            let next_anchor_arr = [next_anchor.x, next_anchor.y, next_anchor.z];
            let anchor_moved = (next_anchor_arr[0] - self.anchor_ecef[0]).abs()
                + (next_anchor_arr[1] - self.anchor_ecef[1]).abs()
                + (next_anchor_arr[2] - self.anchor_ecef[2]).abs()
                > 1.0;
            if anchor_moved {
                self.anchor_ecef = next_anchor_arr;
                self.need_particle_reset = true;
            }
            let c_frame = LocalFrame::at(c_lat, c_lon);
            self.anchor_up = [
                c_frame.up.x as f32,
                c_frame.up.y as f32,
                c_frame.up.z as f32,
            ];

            let mut ebytes = Vec::with_capacity(emitter_count * 64);
            for em in relief.cliff_emitters.iter().take(emitter_count) {
                let lf = LocalFrame::at(em.lat_deg, em.lon_deg);
                let sea_e = em.seaward_en[0] as f64;
                let sea_n = em.seaward_en[1] as f64;
                let sea_ecef = lf.east.scale(sea_e).add(lf.north.scale(sea_n)).normalize();
                let tan_ecef = lf.east.scale(-sea_n).add(lf.north.scale(sea_e)).normalize();
                push_vec4(
                    &mut ebytes,
                    [
                        (em.ecef_pos[0] - self.anchor_ecef[0]) as f32,
                        (em.ecef_pos[1] - self.anchor_ecef[1]) as f32,
                        (em.ecef_pos[2] - self.anchor_ecef[2]) as f32,
                        em.cliff_height_m,
                    ],
                );
                push_vec4(
                    &mut ebytes,
                    [
                        sea_ecef.x as f32,
                        sea_ecef.y as f32,
                        sea_ecef.z as f32,
                        em.steepness,
                    ],
                );
                push_vec4(
                    &mut ebytes,
                    [
                        tan_ecef.x as f32,
                        tan_ecef.y as f32,
                        tan_ecef.z as f32,
                        em.wave_exposure,
                    ],
                );
                push_vec4(&mut ebytes, [em.phase_seed, 0.0, 0.0, 0.0]);
            }
            ctx.queue.write_buffer(&pool.emitters_buf, 0, &ebytes);
            self.uploaded_relief_rev = relief.revision;
        }
        self.active_emitter_count = emitter_count as u32;

        let (c_lat, c_lon) = relief.center_geo;
        let lf = LocalFrame::at(c_lat, c_lon);
        let rad = input.wind_angle_deg.to_radians() as f64;
        let ws = input.wind_speed_mps.clamp(0.5, 42.0) as f64;
        let wind_ecef = lf
            .east
            .scale(rad.sin() * ws)
            .add(lf.north.scale(rad.cos() * ws));

        let mut pbytes = Vec::with_capacity(64);
        push_u32(&mut pbytes, pool.max_particles);
        push_u32(&mut pbytes, self.active_emitter_count);
        push_u32(&mut pbytes, (ctx.frame_index & 0xffff_ffff) as u32);
        push_u32(&mut pbytes, u32::from(self.need_particle_reset));
        let swell_omega = 0.65 + (input.wind_speed_mps.clamp(1.0, 30.0) / 30.0) * 0.65;
        push_vec4(
            &mut pbytes,
            [
                ctx.dt_s.clamp(0.001, 0.1),
                (input.sim_time_s % 86400.0) as f32,
                input.wind_speed_mps.clamp(0.5, 42.0),
                swell_omega,
            ],
        );
        push_vec4(
            &mut pbytes,
            [
                wind_ecef.x as f32,
                wind_ecef.y as f32,
                wind_ecef.z as f32,
                0.0,
            ],
        );
        push_vec4(
            &mut pbytes,
            [self.anchor_up[0], self.anchor_up[1], self.anchor_up[2], 0.0],
        );
        ctx.queue.write_buffer(&pool.sim_params_buf, 0, &pbytes);
        self.need_particle_reset = false;

        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("strata_earth_cliff_splash_sim_pass"),
            timestamp_writes: None,
        });
        cpass.set_bind_group(0, &pool.compute_bg, &[]);
        cpass.set_pipeline(self.reset_pipeline.as_ref().unwrap());
        cpass.dispatch_workgroups(1, 1, 1);
        cpass.set_pipeline(self.sim_pipeline.as_ref().unwrap());
        cpass.dispatch_workgroups(pool.max_particles.div_ceil(128), 1, 1);
    }

    /// Draws all live cliff splash plumes in a single `draw_indirect` call inside `render_transparent`.
    pub(super) fn render_transparent(
        &mut self,
        ctx: &GpuExtensionFrameCtx<'_>,
        pass: &mut wgpu::RenderPass<'_>,
        input: &CliffSplashFrameInput,
    ) {
        if self.active_emitter_count == 0
            || !input.enabled
            || !input.elevation_enabled
            || input.map_2d_morph >= 0.25
        {
            return;
        }
        self.ensure_pipelines(
            ctx.device,
            ctx.color_format,
            ctx.depth_format,
            ctx.sample_count,
        );
        let Some(ref pool) = self.pool else {
            return;
        };

        let anchor_rel = [
            (self.anchor_ecef[0] - ctx.camera.eye_ecef[0]) as f32,
            (self.anchor_ecef[1] - ctx.camera.eye_ecef[1]) as f32,
            (self.anchor_ecef[2] - ctx.camera.eye_ecef[2]) as f32,
        ];
        // Camera right and up in ECEF are rows 0 and 1 of column-major `view_rot`.
        let vr = ctx.camera.view_rot;
        let cam_right = [vr[0][0], vr[1][0], vr[2][0]];
        let cam_up = [vr[0][1], vr[1][1], vr[2][1]];
        let sun_elev = ctx.camera.sun_dir[0] * self.anchor_up[0]
            + ctx.camera.sun_dir[1] * self.anchor_up[1]
            + ctx.camera.sun_dir[2] * self.anchor_up[2];
        let sky_horizon = match ctx.camera.background {
            strata_render::scene3d::Background3D::VerticalGradient { bottom, .. } => {
                [bottom.r(), bottom.g(), bottom.b()]
            }
            strata_render::scene3d::Background3D::Solid(c) => [c.r(), c.g(), c.b()],
            strata_render::scene3d::Background3D::Transparent => [0.56, 0.72, 0.86],
        };

        let inv_vp = invert_mat4_f64(ctx.camera.view_proj_rte);
        let ub = &mut self.render_uniform_bytes;
        ub.clear();
        push_mat4(ub, ctx.camera.view_proj_rte);
        push_mat4(ub, inv_vp);
        push_vec4(
            ub,
            [
                anchor_rel[0],
                anchor_rel[1],
                anchor_rel[2],
                if ctx.scene_depth_view.is_some() {
                    1.0
                } else {
                    0.0
                },
            ],
        );
        push_vec4(
            ub,
            [
                cam_right[0],
                cam_right[1],
                cam_right[2],
                ctx.camera.weather_haze.clamp(0.0, 1.0),
            ],
        );
        push_vec4(
            ub,
            [
                cam_up[0],
                cam_up[1],
                cam_up[2],
                (1.0 - input.map_2d_morph * 4.0).clamp(0.0, 1.0),
            ],
        );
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
                0.0,
            ],
        );
        push_vec4(
            ub,
            [
                ctx.camera.ambient_color[0],
                ctx.camera.ambient_color[1],
                ctx.camera.ambient_color[2],
                0.0,
            ],
        );
        push_vec4(ub, [sky_horizon[0], sky_horizon[1], sky_horizon[2], 0.0]);
        push_vec4(
            ub,
            [
                ctx.viewport_size[0],
                ctx.viewport_size[1],
                ctx.target_size[0] as f32,
                ctx.target_size[1] as f32,
            ],
        );

        let ubuf = self.render_uniform_buf.as_ref().unwrap();
        ctx.queue.write_buffer(ubuf, 0, ub);

        let depth_view = ctx
            .scene_depth_view
            .unwrap_or(&self.fallback_depth_tex.as_ref().unwrap().1);
        let rbg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("strata_earth_cliff_splash_rbg"),
            layout: self.render_bgl.as_ref().unwrap(),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ubuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: pool.particles_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: pool.live_indices_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(depth_view),
                },
            ],
        });

        pass.set_pipeline(self.render_pipeline.as_ref().unwrap());
        pass.set_bind_group(0, &rbg, &[]);
        pass.draw_indirect(&pool.indirect_buf, 0);
    }
}
