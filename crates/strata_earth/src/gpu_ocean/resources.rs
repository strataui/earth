use strata_render::wgpu;

use super::anchor::OceanFftTier;

pub(super) struct OceanFftResources {
    pub(super) tier: OceanFftTier,
    pub(super) params_buf: wgpu::Buffer,
    pub(super) _h0_prev_buf: wgpu::Buffer,
    pub(super) _h0_target_buf: wgpu::Buffer,
    pub(super) _fft_buf_a: wgpu::Buffer,
    pub(super) _fft_buf_b: wgpu::Buffer,
    pub(super) _foam_history_buf: wgpu::Buffer,
    pub(super) _disp_tex: wgpu::Texture,
    pub(super) disp_array_view: wgpu::TextureView,
    pub(super) _slope_tex: wgpu::Texture,
    pub(super) slope_array_view: wgpu::TextureView,
    pub(super) _slope_mip_views: Vec<wgpu::TextureView>,
    pub(super) compute_bg: wgpu::BindGroup,
    pub(super) mip_bgs: Vec<wgpu::BindGroup>,
}

pub(super) struct UploadedAuxTex {
    pub(super) revision: u64,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) _tex: wgpu::Texture,
    pub(super) view: wgpu::TextureView,
}

pub(super) struct OceanDeviceState {
    pub(super) compute_bgl: Option<wgpu::BindGroupLayout>,
    pub(super) init_pipeline: Option<wgpu::ComputePipeline>,
    pub(super) evolve_pipeline: Option<wgpu::ComputePipeline>,
    pub(super) fft128_h_pipeline: Option<wgpu::ComputePipeline>,
    pub(super) fft128_v_pipeline: Option<wgpu::ComputePipeline>,
    pub(super) fft256_h_pipeline: Option<wgpu::ComputePipeline>,
    pub(super) fft256_v_pipeline: Option<wgpu::ComputePipeline>,
    pub(super) pack_pipeline: Option<wgpu::ComputePipeline>,
    pub(super) mip_bgl: Option<wgpu::BindGroupLayout>,
    pub(super) mip_pipeline: Option<wgpu::ComputePipeline>,

    pub(super) render_bgl: Option<wgpu::BindGroupLayout>,
    pub(super) render_pipeline: Option<wgpu::RenderPipeline>,
    pub(super) render_color_format: Option<wgpu::TextureFormat>,
    pub(super) render_depth_format: Option<wgpu::TextureFormat>,
    pub(super) render_sample_count: u32,
    pub(super) render_uniform_buf: Option<wgpu::Buffer>,
    pub(super) mesh_vb: Option<wgpu::Buffer>,
    pub(super) mesh_ib: Option<wgpu::Buffer>,
    pub(super) mesh_index_count: u32,
    pub(super) fft_sampler: Option<wgpu::Sampler>,
    pub(super) clamp_sampler: Option<wgpu::Sampler>,
    pub(super) fallback_rgba_tex: Option<(wgpu::Texture, wgpu::TextureView)>,
    pub(super) fallback_depth_tex: Option<(wgpu::Texture, wgpu::TextureView)>,

    pub(super) fft_res: Option<OceanFftResources>,
    pub(super) sdf_tex: Option<UploadedAuxTex>,
    pub(super) relief_tex: Option<UploadedAuxTex>,

    // Spectrum dirty tracking & smooth in-spectrum wind transition (zero 2x fragment cost!).
    pub(super) spectrum_initialized: bool,
    pub(super) last_wind_speed: f32,
    pub(super) last_wind_angle: f32,
    pub(super) last_wave_strength: f32,
    pub(super) wind_blend: f32,
    pub(super) render_uniform_bytes: Vec<u8>,
}

impl OceanDeviceState {
    pub(super) fn new() -> Self {
        Self {
            compute_bgl: None,
            init_pipeline: None,
            evolve_pipeline: None,
            fft128_h_pipeline: None,
            fft128_v_pipeline: None,
            fft256_h_pipeline: None,
            fft256_v_pipeline: None,
            pack_pipeline: None,
            mip_bgl: None,
            mip_pipeline: None,
            render_bgl: None,
            render_pipeline: None,
            render_color_format: None,
            render_depth_format: None,
            render_sample_count: 1,
            render_uniform_buf: None,
            mesh_vb: None,
            mesh_ib: None,
            mesh_index_count: 0,
            fft_sampler: None,
            clamp_sampler: None,
            fallback_rgba_tex: None,
            fallback_depth_tex: None,
            fft_res: None,
            sdf_tex: None,
            relief_tex: None,
            spectrum_initialized: false,
            last_wind_speed: -1.0,
            last_wind_angle: -999.0,
            last_wave_strength: -1.0,
            wind_blend: 1.0,
            render_uniform_bytes: Vec::with_capacity(512),
        }
    }

    pub(super) fn ensure_fft_resources(&mut self, device: &wgpu::Device, tier: OceanFftTier) {
        if self.fft_res.as_ref().is_some_and(|r| r.tier == tier) {
            return;
        }
        let n = tier.size;
        let c = tier.cascades;
        let texels = (n as u64) * (n as u64) * (c as u64);
        let h0_bytes = texels * 16;
        let fft_bytes = texels * 2 * 16; // 2 vec4 channels per cascade
        let foam_bytes = texels * 4;

        let make_storage = |label: &str, size: u64| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("strata_earth_ocean_fft_params"),
            size: 128,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let h0_prev_buf = make_storage("strata_earth_ocean_h0_prev", h0_bytes);
        let h0_target_buf = make_storage("strata_earth_ocean_h0_target", h0_bytes);
        let fft_buf_a = make_storage("strata_earth_ocean_fft_a", fft_bytes);
        let fft_buf_b = make_storage("strata_earth_ocean_fft_b", fft_bytes);
        let foam_history_buf = make_storage("strata_earth_ocean_foam_hist", foam_bytes);

        let disp_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("strata_earth_ocean_disp_tex"),
            size: wgpu::Extent3d {
                width: n,
                height: n,
                depth_or_array_layers: c,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let disp_array_view = disp_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });

        let mip_count = tier.mip_count();
        let slope_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("strata_earth_ocean_slope_toksvig_tex"),
            size: wgpu::Extent3d {
                width: n,
                height: n,
                depth_or_array_layers: c,
            },
            mip_level_count: mip_count,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let slope_array_view = slope_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            base_mip_level: 0,
            mip_level_count: Some(mip_count),
            ..Default::default()
        });
        let mut slope_mip_views = Vec::with_capacity(mip_count as usize);
        for m in 0..mip_count {
            slope_mip_views.push(slope_tex.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                base_mip_level: m,
                mip_level_count: Some(1),
                ..Default::default()
            }));
        }

        let compute_bgl = self.compute_bgl.as_ref().unwrap();
        let compute_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("strata_earth_ocean_fft_bg"),
            layout: compute_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: h0_prev_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: h0_target_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: fft_buf_a.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: fft_buf_b.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: foam_history_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(&disp_array_view),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(&slope_mip_views[0]),
                },
            ],
        });

        let mip_bgl = self.mip_bgl.as_ref().unwrap();
        let mut mip_bgs = Vec::with_capacity((mip_count - 1) as usize);
        for m in 1..mip_count as usize {
            mip_bgs.push(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("strata_earth_ocean_mip_bg"),
                layout: mip_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&slope_mip_views[m - 1]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&slope_mip_views[m]),
                    },
                ],
            }));
        }

        self.fft_res = Some(OceanFftResources {
            tier,
            params_buf,
            _h0_prev_buf: h0_prev_buf,
            _h0_target_buf: h0_target_buf,
            _fft_buf_a: fft_buf_a,
            _fft_buf_b: fft_buf_b,
            _foam_history_buf: foam_history_buf,
            _disp_tex: disp_tex,
            disp_array_view,
            _slope_tex: slope_tex,
            slope_array_view,
            _slope_mip_views: slope_mip_views,
            compute_bg,
            mip_bgs,
        });
        self.spectrum_initialized = false;
        self.wind_blend = 1.0;
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn upload_rgba8_if_changed(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        slot: &mut Option<UploadedAuxTex>,
        label: &str,
        revision: u64,
        width: u32,
        height: u32,
        rgba8: &[u8],
    ) {
        if width == 0 || height == 0 || rgba8.len() < (width as usize * height as usize * 4) {
            return;
        }
        let unchanged = slot
            .as_ref()
            .is_some_and(|s| s.revision == revision && s.width == width && s.height == height);
        if unchanged {
            return;
        }
        let realloc = slot
            .as_ref()
            .is_none_or(|s| s.width != width || s.height != height);
        if realloc {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let view = tex.create_view(&Default::default());
            *slot = Some(UploadedAuxTex {
                revision,
                width,
                height,
                _tex: tex,
                view,
            });
        }
        if let Some(ref mut up) = *slot {
            up.revision = revision;
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &up._tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &rgba8[..(width as usize * height as usize * 4)],
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(width * 4),
                    rows_per_image: Some(height),
                },
                wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
            );
        }
    }
}
