use strata_render::wgpu;

use super::anchor::build_radial_cdlod_ocean_mesh;
use super::math::{push_f32, push_u32};
use super::resources::OceanDeviceState;
use super::shaders::{OCEAN_FFT_COMPUTE_WGSL, OCEAN_MIP_COMPUTE_WGSL, OCEAN_SURFACE_WGSL};

impl OceanDeviceState {
    pub(super) fn ensure_pipelines(
        &mut self,
        device: &wgpu::Device,
        color_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
        sample_count: u32,
    ) {
        self.init_compute_pipelines(device);
        self.init_mesh_and_samplers(device);
        self.init_render_pipeline(device, color_format, depth_format, sample_count);
    }

    fn init_compute_pipelines(&mut self, device: &wgpu::Device) {
        if self.init_pipeline.is_none() {
            let compute_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("strata_earth_ocean_fft_compute_wgsl"),
                source: wgpu::ShaderSource::Wgsl(OCEAN_FFT_COMPUTE_WGSL.into()),
            });
            let compute_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("strata_earth_ocean_fft_bgl"),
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
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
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
                    wgpu::BindGroupLayoutEntry {
                        binding: 5,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 6,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::Rgba16Float,
                            view_dimension: wgpu::TextureViewDimension::D2Array,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 7,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::Rgba16Float,
                            view_dimension: wgpu::TextureViewDimension::D2Array,
                        },
                        count: None,
                    },
                ],
            });
            let compute_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("strata_earth_ocean_fft_pl"),
                bind_group_layouts: &[&compute_bgl],
                push_constant_ranges: &[],
            });
            let make_cp = |ep: &str| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(ep),
                    layout: Some(&compute_pl),
                    module: &compute_module,
                    entry_point: Some(ep),
                    compilation_options: Default::default(),
                    cache: None,
                })
            };
            self.init_pipeline = Some(make_cp("cs_init_spectrum"));
            self.evolve_pipeline = Some(make_cp("cs_time_evolve"));
            self.fft128_h_pipeline = Some(make_cp("cs_fft_128_h"));
            self.fft128_v_pipeline = Some(make_cp("cs_fft_128_v"));
            self.fft256_h_pipeline = Some(make_cp("cs_fft_256_h"));
            self.fft256_v_pipeline = Some(make_cp("cs_fft_256_v"));
            self.pack_pipeline = Some(make_cp("cs_pack_and_foam"));
            self.compute_bgl = Some(compute_bgl);

            let mip_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("strata_earth_ocean_mip_wgsl"),
                source: wgpu::ShaderSource::Wgsl(OCEAN_MIP_COMPUTE_WGSL.into()),
            });
            let mip_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("strata_earth_ocean_mip_bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            view_dimension: wgpu::TextureViewDimension::D2Array,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::Rgba16Float,
                            view_dimension: wgpu::TextureViewDimension::D2Array,
                        },
                        count: None,
                    },
                ],
            });
            let mip_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("strata_earth_ocean_mip_pl"),
                bind_group_layouts: &[&mip_bgl],
                push_constant_ranges: &[],
            });
            self.mip_pipeline = Some(device.create_compute_pipeline(
                &wgpu::ComputePipelineDescriptor {
                    label: Some("strata_earth_ocean_cs_build_mip"),
                    layout: Some(&mip_pl),
                    module: &mip_module,
                    entry_point: Some("cs_build_mip"),
                    compilation_options: Default::default(),
                    cache: None,
                },
            ));
            self.mip_bgl = Some(mip_bgl);
        }
    }

    fn init_mesh_and_samplers(&mut self, device: &wgpu::Device) {
        if self.mesh_vb.is_none() {
            let (verts, idxs) = build_radial_cdlod_ocean_mesh();
            let mut vbytes = Vec::with_capacity(verts.len() * 16);
            for v in &verts {
                push_f32(&mut vbytes, v.east_m);
                push_f32(&mut vbytes, v.north_m);
                push_f32(&mut vbytes, v.morph_de);
                push_f32(&mut vbytes, v.morph_dn);
            }
            let mut ibytes = Vec::with_capacity(idxs.len() * 4);
            for &ix in &idxs {
                push_u32(&mut ibytes, ix);
            }
            let vb = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("strata_earth_ocean_clipmap_vb"),
                size: vbytes.len() as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: true,
            });
            vb.slice(..).get_mapped_range_mut().copy_from_slice(&vbytes);
            vb.unmap();
            let ib = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("strata_earth_ocean_clipmap_ib"),
                size: ibytes.len() as u64,
                usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: true,
            });
            ib.slice(..).get_mapped_range_mut().copy_from_slice(&ibytes);
            ib.unmap();
            self.mesh_vb = Some(vb);
            self.mesh_ib = Some(ib);
            self.mesh_index_count = idxs.len() as u32;

            self.render_uniform_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("strata_earth_ocean_render_ub"),
                size: 512,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));

            self.fft_sampler = Some(device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("strata_earth_ocean_fft_sampler"),
                address_mode_u: wgpu::AddressMode::Repeat,
                address_mode_v: wgpu::AddressMode::Repeat,
                address_mode_w: wgpu::AddressMode::ClampToEdge,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }));
            self.clamp_sampler = Some(device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("strata_earth_ocean_clamp_sampler"),
                address_mode_u: wgpu::AddressMode::ClampToEdge,
                address_mode_v: wgpu::AddressMode::ClampToEdge,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::FilterMode::Nearest,
                ..Default::default()
            }));

            let fb_rgba = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("strata_earth_ocean_fallback_rgba"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let fb_rgba_view = fb_rgba.create_view(&Default::default());
            self.fallback_rgba_tex = Some((fb_rgba, fb_rgba_view));

            let fb_depth = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("strata_earth_ocean_fallback_depth"),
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
    }

    fn init_render_pipeline(
        &mut self,
        device: &wgpu::Device,
        color_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
        sample_count: u32,
    ) {
        let sc = sample_count.max(1);
        if self.render_pipeline.is_none()
            || self.render_color_format != Some(color_format)
            || self.render_depth_format != Some(depth_format)
            || self.render_sample_count != sc
        {
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("strata_earth_ocean_surface_wgsl"),
                source: wgpu::ShaderSource::Wgsl(OCEAN_SURFACE_WGSL.into()),
            });
            let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("strata_earth_ocean_render_bgl"),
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
                        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2Array,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2Array,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 5,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 6,
                        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 7,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 8,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Depth,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 9,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                ],
            });
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("strata_earth_ocean_render_pl"),
                bind_group_layouts: &[&bgl],
                push_constant_ranges: &[],
            });
            let rp = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("strata_earth_ocean_surface_pipeline"),
                layout: Some(&pl),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[wgpu::VertexBufferLayout {
                        array_stride: 16,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &[
                            wgpu::VertexAttribute {
                                format: wgpu::VertexFormat::Float32x2,
                                offset: 0,
                                shader_location: 0,
                            },
                            wgpu::VertexAttribute {
                                format: wgpu::VertexFormat::Float32x2,
                                offset: 8,
                                shader_location: 1,
                            },
                        ],
                    }],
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
                    depth_write_enabled: true,
                    depth_compare: wgpu::CompareFunction::LessEqual,
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState {
                        constant: -2,
                        slope_scale: -1.0,
                        clamp: 0.0,
                    },
                }),
                multisample: wgpu::MultisampleState {
                    count: sc,
                    ..Default::default()
                },
                multiview: None,
                cache: None,
            });
            self.render_bgl = Some(bgl);
            self.render_pipeline = Some(rp);
            self.render_color_format = Some(color_format);
            self.render_depth_format = Some(depth_format);
            self.render_sample_count = sc;
        }
    }
}
