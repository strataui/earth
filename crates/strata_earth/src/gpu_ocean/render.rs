use strata_render::gpu_ext::GpuExtensionFrameCtx;
use strata_render::wgpu;

use crate::geodesy::{
    project_morphed_point_and_frame, stabilized_surface_morph, wgs84, SurfaceMorphParams,
};

use super::anchor::{
    compute_ocean_anchor_frame, OceanAnchorFrame, OceanFftTier, OceanGpuFrameInput,
    OCEAN_CASCADE_LENGTHS_M,
};
use super::math::{invert_mat4_f64, push_mat4, push_u32, push_vec4};
use super::resources::OceanDeviceState;

impl OceanDeviceState {
    /// Runs the 3-cascade Stockham FFT compute pipeline and updates Toksvig mipmaps.
    pub fn encode_compute(
        &mut self,
        ctx: &GpuExtensionFrameCtx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        input: &OceanGpuFrameInput,
    ) {
        if !input.enabled || input.map_2d_morph >= 0.92 {
            return;
        }
        let eye_r = (ctx.camera.eye_ecef[0].powi(2)
            + ctx.camera.eye_ecef[1].powi(2)
            + ctx.camera.eye_ecef[2].powi(2))
        .sqrt();
        let approx_alt_m = (eye_r - wgs84::A).max(0.0);
        if approx_alt_m > 180_000.0 {
            return;
        }

        self.ensure_pipelines(
            ctx.device,
            ctx.color_format,
            ctx.depth_format,
            ctx.sample_count,
        );
        let tier = OceanFftTier::for_quality(input.quality);
        self.ensure_fft_resources(ctx.device, tier);

        let wind_speed = input.wind_speed_mps.clamp(0.5, 42.0);
        let wind_angle = input.wind_angle_deg.rem_euclid(360.0);
        let wave_strength = input.config.wave_strength.clamp(0.1, 3.0);

        let need_init = !self.spectrum_initialized
            || (wind_speed - self.last_wind_speed).abs() > 0.35
            || (wind_angle - self.last_wind_angle).abs() > 2.0
            || (wave_strength - self.last_wave_strength).abs() > 0.05;

        let first_init = !self.spectrum_initialized;
        if need_init {
            self.last_wind_speed = wind_speed;
            self.last_wind_angle = wind_angle;
            self.last_wave_strength = wave_strength;
            self.spectrum_initialized = true;
            self.wind_blend = if first_init { 1.0 } else { 0.0 };
        } else if self.wind_blend < 1.0 {
            self.wind_blend = (self.wind_blend + ctx.dt_s / 3.0).min(1.0);
        }

        let rad = wind_angle.to_radians();
        let (ws_sin, ws_cos) = rad.sin_cos();
        let scale = input.config.wave_scale.clamp(0.25, 4.0);
        let l0 = OCEAN_CASCADE_LENGTHS_M[0] * scale;
        let l1 = OCEAN_CASCADE_LENGTHS_M[1] * scale;
        let l2 = OCEAN_CASCADE_LENGTHS_M[2] * scale;
        let tau = std::f32::consts::TAU;
        let nyq = (tier.size as f32) * 0.45;
        let k_min0 = tau / l0;
        let k_max0 = (tau / l1) * 1.4;
        let k_min1 = (tau / l1) * 0.85;
        let k_max1 = if tier.cascades >= 3 {
            (tau / l2) * 1.4
        } else {
            (tau / l1) * nyq
        };
        let k_min2 = (tau / l2) * 0.85;
        let k_max2 = (tau / l2) * nyq;

        let mut pbytes = Vec::with_capacity(96);
        push_u32(&mut pbytes, tier.size);
        push_u32(&mut pbytes, tier.log2_size());
        push_u32(&mut pbytes, tier.cascades);
        push_u32(&mut pbytes, 0);
        push_vec4(
            &mut pbytes,
            [
                wind_speed,
                ws_sin,
                ws_cos,
                (input.sim_time_s % 86400.0) as f32,
            ],
        );
        push_vec4(
            &mut pbytes,
            [ctx.dt_s.clamp(0.0, 0.1), 1.15, wave_strength, 0.45],
        );
        push_vec4(&mut pbytes, [l0, l1, l2, 0.0]);
        push_vec4(&mut pbytes, [k_min0, k_max0, k_min1, k_max1]);
        push_vec4(
            &mut pbytes,
            [
                k_min2,
                k_max2,
                if first_init { 1.0 } else { 0.0 },
                self.wind_blend,
            ],
        );

        let res = self.fft_res.as_ref().unwrap();
        ctx.queue.write_buffer(&res.params_buf, 0, &pbytes);

        let wg16 = tier.size / 16;
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("strata_earth_ocean_fft_pass"),
                timestamp_writes: None,
            });
            cpass.set_bind_group(0, &res.compute_bg, &[]);
            if need_init {
                cpass.set_pipeline(self.init_pipeline.as_ref().unwrap());
                cpass.dispatch_workgroups(wg16, wg16, tier.cascades);
            }
            cpass.set_pipeline(self.evolve_pipeline.as_ref().unwrap());
            cpass.dispatch_workgroups(wg16, wg16, tier.cascades);

            let slices = tier.cascades * 2;
            if tier.size == 256 {
                cpass.set_pipeline(self.fft256_h_pipeline.as_ref().unwrap());
                cpass.dispatch_workgroups(256, slices, 1);
                cpass.set_pipeline(self.fft256_v_pipeline.as_ref().unwrap());
                cpass.dispatch_workgroups(256, slices, 1);
            } else {
                cpass.set_pipeline(self.fft128_h_pipeline.as_ref().unwrap());
                cpass.dispatch_workgroups(128, slices, 1);
                cpass.set_pipeline(self.fft128_v_pipeline.as_ref().unwrap());
                cpass.dispatch_workgroups(128, slices, 1);
            }

            cpass.set_pipeline(self.pack_pipeline.as_ref().unwrap());
            cpass.dispatch_workgroups(wg16, wg16, tier.cascades);
        }

        // Generate Toksvig/LEAN slope variance mip chain.
        let mip_pl = self.mip_pipeline.as_ref().unwrap();
        let mut mip_dim = tier.size;
        for mip_bg in &res.mip_bgs {
            mip_dim = (mip_dim / 2).max(1);
            let wg8 = mip_dim.div_ceil(8);
            let mut mpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("strata_earth_ocean_mip_pass"),
                timestamp_writes: None,
            });
            mpass.set_pipeline(mip_pl);
            mpass.set_bind_group(0, mip_bg, &[]);
            mpass.dispatch_workgroups(wg8, wg8, tier.cascades);
        }
    }

    /// Draws the camera-centered radial CDLOD ocean surface inside `render_water`.
    pub fn render_water(
        &mut self,
        ctx: &GpuExtensionFrameCtx<'_>,
        pass: &mut wgpu::RenderPass<'_>,
        input: &OceanGpuFrameInput,
    ) {
        if !input.enabled || input.map_2d_morph >= 0.92 {
            return;
        }
        let eye = strata_render::camera64::DVec3::new(
            ctx.camera.eye_ecef[0],
            ctx.camera.eye_ecef[1],
            ctx.camera.eye_ecef[2],
        );
        let flat_t = input.flat_blend.max(input.map_2d_morph).clamp(0.0, 1.0) as f64;
        let morph = stabilized_surface_morph(
            input.focus,
            flat_t,
            input.map_2d_morph as f64,
            input.projection,
        );
        let wave_scale = input.config.wave_scale.clamp(0.25, 4.0);
        let cascade_lengths = [
            OCEAN_CASCADE_LENGTHS_M[0] * wave_scale,
            OCEAN_CASCADE_LENGTHS_M[1] * wave_scale,
            OCEAN_CASCADE_LENGTHS_M[2] * wave_scale,
        ];
        let anchor = compute_ocean_anchor_frame(eye, morph, cascade_lengths);
        let alt_fade = 1.0 - ((anchor.eye_alt_m - 60_000.0) / 110_000.0).clamp(0.0, 1.0) as f32;
        if alt_fade <= 0.005 {
            return;
        }

        self.ensure_pipelines(
            ctx.device,
            ctx.color_format,
            ctx.depth_format,
            ctx.sample_count,
        );
        let Some(cascades) = self.fft_res.as_ref().map(|r| r.tier.cascades) else {
            return;
        };

        let (has_sdf, has_relief, sdf_center_geo, sdf_half_span_m) =
            self.upload_coastal_aux_textures(ctx, input, &anchor);
        self.pack_render_uniforms(
            ctx,
            input,
            morph,
            &anchor,
            flat_t,
            alt_fade,
            cascade_lengths,
            cascades,
            has_sdf,
            has_relief,
            sdf_center_geo,
            sdf_half_span_m,
        );
        let uniform_buf = self.render_uniform_buf.as_ref().unwrap();
        ctx.queue
            .write_buffer(uniform_buf, 0, &self.render_uniform_bytes);
        self.bind_and_draw_water(ctx, pass, has_sdf, has_relief);
    }

    fn upload_coastal_aux_textures(
        &mut self,
        ctx: &GpuExtensionFrameCtx<'_>,
        input: &OceanGpuFrameInput,
        anchor: &OceanAnchorFrame,
    ) -> (f32, f32, (f64, f64), f32) {
        // Upload live coastal SDF & coastal relief textures only on revision change.
        let mut has_sdf = 0.0f32;
        let mut has_relief = 0.0f32;
        let mut sdf_center_geo = (anchor.snapped_lat, anchor.snapped_lon);
        let mut sdf_half_span_m = 2048.0f32;

        if let Some(ref snap) = input.coastal_sdf {
            if snap.has_water {
                if let Some(ref tex) = snap.tex {
                    Self::upload_rgba8_if_changed(
                        ctx.device,
                        ctx.queue,
                        &mut self.sdf_tex,
                        "strata_earth_ocean_coastal_sdf",
                        tex.revision,
                        tex.width,
                        tex.height,
                        &tex.rgba8,
                    );
                    has_sdf = 1.0;
                    sdf_center_geo = snap.center_geo;
                    sdf_half_span_m = snap.half_span_m;
                }
            }
        }
        if input.elevation_enabled && input.config.coastal_shoaling {
            if let Some(ref rel) = input.coastal_relief {
                if !rel.relief_rgba8.is_empty() {
                    Self::upload_rgba8_if_changed(
                        ctx.device,
                        ctx.queue,
                        &mut self.relief_tex,
                        "strata_earth_ocean_coastal_relief",
                        rel.revision,
                        rel.resolution,
                        rel.resolution,
                        &rel.relief_rgba8,
                    );
                    has_relief = 1.0;
                }
            }
        }
        (has_sdf, has_relief, sdf_center_geo, sdf_half_span_m)
    }

    #[allow(clippy::too_many_arguments)]
    fn pack_render_uniforms(
        &mut self,
        ctx: &GpuExtensionFrameCtx<'_>,
        input: &OceanGpuFrameInput,
        morph: SurfaceMorphParams,
        anchor: &OceanAnchorFrame,
        flat_t: f64,
        alt_fade: f32,
        cascade_lengths: [f32; 3],
        cascades: u32,
        has_sdf: f32,
        has_relief: f32,
        sdf_center_geo: (f64, f64),
        sdf_half_span_m: f32,
    ) {
        let frame = anchor.frame;
        let origin_ecef = anchor.origin_ecef;
        let origin_rel = [
            (origin_ecef.x - ctx.camera.eye_ecef[0]) as f32,
            (origin_ecef.y - ctx.camera.eye_ecef[1]) as f32,
            (origin_ecef.z - ctx.camera.eye_ecef[2]) as f32,
        ];

        // SDF center offset relative to clipmap origin in local EN metres.
        let (sdf_e, sdf_n) = if has_sdf > 0.5 {
            let (c_world, _) =
                project_morphed_point_and_frame(sdf_center_geo.0, sdf_center_geo.1, 0.0, morph);
            let rel_c = c_world.sub(origin_ecef);
            (rel_c.dot(frame.east) as f32, rel_c.dot(frame.north) as f32)
        } else {
            (0.0, 0.0)
        };

        let sun_elev = (ctx.camera.sun_dir[0] as f64 * frame.up.x
            + ctx.camera.sun_dir[1] as f64 * frame.up.y
            + ctx.camera.sun_dir[2] as f64 * frame.up.z) as f32;
        let (sky_top, sky_bot) = match ctx.camera.background {
            strata_render::scene3d::Background3D::VerticalGradient { top, bottom } => (
                [top.r(), top.g(), top.b()],
                [bottom.r(), bottom.g(), bottom.b()],
            ),
            strata_render::scene3d::Background3D::Solid(c) => {
                ([c.r(), c.g(), c.b()], [c.r(), c.g(), c.b()])
            }
            strata_render::scene3d::Background3D::Transparent => {
                ([0.14, 0.34, 0.62], [0.56, 0.72, 0.86])
            }
        };

        let inv_vp = invert_mat4_f64(ctx.camera.view_proj_rte);
        let rad = input.wind_angle_deg.to_radians();
        let has_terrain_mask = if ctx.terrain_water_mask_view.is_some() {
            1.0
        } else {
            0.0
        };
        let coastal_shoaling_on = if input.config.coastal_shoaling {
            1.0
        } else {
            0.0
        };

        let ub = &mut self.render_uniform_bytes;
        ub.clear();
        push_mat4(ub, ctx.camera.view_proj_rte);
        push_mat4(ub, inv_vp);
        push_vec4(
            ub,
            [
                origin_rel[0],
                origin_rel[1],
                origin_rel[2],
                anchor.mesh_scale as f32,
            ],
        );
        push_vec4(
            ub,
            [
                frame.east.x as f32,
                frame.east.y as f32,
                frame.east.z as f32,
                anchor.inv_rn,
            ],
        );
        push_vec4(
            ub,
            [
                frame.north.x as f32,
                frame.north.y as f32,
                frame.north.z as f32,
                flat_t as f32,
            ],
        );
        push_vec4(
            ub,
            [
                frame.up.x as f32,
                frame.up.y as f32,
                frame.up.z as f32,
                input.map_2d_morph,
            ],
        );
        push_vec4(
            ub,
            [
                anchor.uv0_origin[0],
                anchor.uv0_origin[1],
                anchor.uv1_origin[0],
                anchor.uv1_origin[1],
            ],
        );
        push_vec4(
            ub,
            [
                anchor.uv2_origin[0],
                anchor.uv2_origin[1],
                anchor.inv_east_scale,
                anchor.inv_north_scale,
            ],
        );
        push_vec4(
            ub,
            [
                (input.sim_time_s % 86400.0) as f32,
                cascades as f32,
                anchor.inv_rm,
                anchor.eye_alt_m as f32,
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
                input.config.glint_intensity.clamp(0.0, 3.0),
            ],
        );
        push_vec4(
            ub,
            [
                ctx.camera.ambient_color[0],
                ctx.camera.ambient_color[1],
                ctx.camera.ambient_color[2],
                input.config.opacity.clamp(0.05, 1.0),
            ],
        );
        push_vec4(ub, [sky_top[0], sky_top[1], sky_top[2], alt_fade]);
        push_vec4(
            ub,
            [
                sky_bot[0],
                sky_bot[1],
                sky_bot[2],
                input.config.wave_strength.clamp(0.1, 3.0),
            ],
        );
        push_vec4(
            ub,
            [
                ctx.viewport_size[0],
                ctx.viewport_size[1],
                ctx.target_size[0] as f32,
                ctx.target_size[1] as f32,
            ],
        );
        push_vec4(ub, [sdf_e, sdf_n, sdf_half_span_m, has_sdf]);
        push_vec4(
            ub,
            [
                input.config.shoaling_range_m.clamp(40.0, 2000.0),
                anchor.snapped_lat as f32,
                anchor.snapped_lon as f32,
                has_relief,
            ],
        );
        push_vec4(
            ub,
            [
                cascade_lengths[0],
                cascade_lengths[1],
                cascade_lengths[2],
                input.wind_speed_mps.clamp(0.5, 42.0),
            ],
        );
        push_vec4(
            ub,
            [
                rad.sin(),
                rad.cos(),
                if ctx.scene_depth_view.is_some() {
                    1.0
                } else {
                    0.0
                },
                ctx.camera.weather_haze.clamp(0.0, 1.0),
            ],
        );
        push_vec4(
            ub,
            [
                has_terrain_mask,
                coastal_shoaling_on,
                anchor.east_m_per_dlon,
                0.0,
            ],
        );
    }

    fn bind_and_draw_water(
        &self,
        ctx: &GpuExtensionFrameCtx<'_>,
        pass: &mut wgpu::RenderPass<'_>,
        has_sdf: f32,
        has_relief: f32,
    ) {
        let res = self.fft_res.as_ref().unwrap();
        let uniform_buf = self.render_uniform_buf.as_ref().unwrap();
        let fb_rgba_view = &self.fallback_rgba_tex.as_ref().unwrap().1;
        let fb_depth_view = &self.fallback_depth_tex.as_ref().unwrap().1;
        let sdf_view = self
            .sdf_tex
            .as_ref()
            .filter(|_| has_sdf > 0.5)
            .map(|t| &t.view)
            .unwrap_or(fb_rgba_view);
        let relief_view = self
            .relief_tex
            .as_ref()
            .filter(|_| has_relief > 0.5)
            .map(|t| &t.view)
            .unwrap_or(fb_rgba_view);
        let depth_view = ctx.scene_depth_view.unwrap_or(fb_depth_view);
        let terrain_mask_view = ctx.terrain_water_mask_view.unwrap_or(fb_rgba_view);

        let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("strata_earth_ocean_render_bg"),
            layout: self.render_bgl.as_ref().unwrap(),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&res.disp_array_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&res.slope_array_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(self.fft_sampler.as_ref().unwrap()),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(sdf_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(relief_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::Sampler(self.clamp_sampler.as_ref().unwrap()),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(ctx.land_mask_view),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::TextureView(terrain_mask_view),
                },
            ],
        });

        pass.set_pipeline(self.render_pipeline.as_ref().unwrap());
        pass.set_bind_group(0, &bg, &[]);
        pass.set_vertex_buffer(0, self.mesh_vb.as_ref().unwrap().slice(..));
        pass.set_index_buffer(
            self.mesh_ib.as_ref().unwrap().slice(..),
            wgpu::IndexFormat::Uint32,
        );
        pass.draw_indexed(0..self.mesh_index_count, 0, 0..1);
    }
}
