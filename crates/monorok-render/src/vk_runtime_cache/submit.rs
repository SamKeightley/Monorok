use crate::frame_prep::FramePrepConfig;
use crate::gpu_runtime::FrameOutcome;

use super::WindowedPersistentGpuCache;

impl WindowedPersistentGpuCache {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn extract_and_cull_vk_instances(
        &mut self,
        store: &monorok_scene::EngineAssetStore,
        world: &monorok_ecs::World,
        env: &monorok_scene::SceneEnvironment,
        basis: &crate::frame_prep::PreparedCameraBasis,
        want_modern: bool,
        interpolation_alpha: f32,
        time_seconds: f32,
    ) {
        self.prepared_scene.prepare(
            store,
            world,
            &self.mesh_cull_meta,
            env,
            basis,
            FramePrepConfig {
                interpolation_alpha,
                time_seconds,
                max_instances: 8_192,
                reserved_terrain_capacity: 2_048,
                keep_rt_shadow_casters: !want_modern,
                rt_shadow_cull_distance_m: 55.0,
                near_z: 0.04,
                parallel_threshold: crate::frame_prep::DEFAULT_PARALLEL_PREP_THRESHOLD,
                compute_normal_matrices: true,
            },
        );
        self.culled_instances_last_frame = self.prepared_scene.culled_instances;
        self.lod_switches_last_frame = self.prepared_scene.lod_switches;
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_vk_ui_and_vfx_batches(
        &mut self,
        store: &mut monorok_scene::EngineAssetStore,
        ui_tree: Option<&mut monorok_ui::UiTree>,
        sprite_batcher: Option<&mut monorok_2d::SpriteBatcher>,
        canvas_2d: Option<&mut monorok_2d::Canvas2D>,
        want_modern: bool,
        gpu_vfx_ready: bool,
        width: u32,
        height: u32,
    ) -> (u32, u32) {
        let ui_tile_cap = self.active_ui_tile_capacity(want_modern) as u32;
        let tex_map = &self.tex_slot_to_tile;
        let counts = crate::frame_prep::encode_frame_ui_batches(
            width,
            height,
            &self.msdf_atlas,
            canvas_2d,
            sprite_batcher,
            ui_tree,
            |tex_id: u32| -> f32 {
                if tex_id == u32::MAX {
                    monorok_rhi_vk::PbrAtlasPacker::TILE_WHITE_ALBEDO as f32
                } else if (tex_id & monorok_scene::EngineAssetStore::UI_TEXTURE_ID_FLAG) != 0 {
                    let ui_slot = tex_id & !monorok_scene::EngineAssetStore::UI_TEXTURE_ID_FLAG;
                    if ui_slot < ui_tile_cap {
                        (16_384 + ui_slot) as f32
                    } else {
                        monorok_rhi_vk::PbrAtlasPacker::TILE_WHITE_ALBEDO as f32
                    }
                } else {
                    let fallback = if tex_id < 7 {
                        tex_id
                    } else {
                        monorok_rhi_vk::PbrAtlasPacker::TILE_WHITE_ALBEDO
                    };
                    tex_map.get(tex_id as usize).copied().unwrap_or(fallback) as f32
                }
            },
            &mut self.ui_quads_scratch,
            &mut self.ui_glyphs_scratch,
            &mut self.ui_quads_bytes_scratch,
            &mut self.ui_glyphs_bytes_scratch,
        );

        if gpu_vfx_ready {
            let (vfx_dt, vfx_limit, vfx_reset) =
                store.drain_gpu_vfx_emitter_cmds_into(&mut self.gpu_vfx_cmds_scratch);
            if want_modern {
                if let Some(ref mut mpipe) = self.modern_pipeline {
                    mpipe.queue_gpu_vfx_emitters(
                        &self.gpu_vfx_cmds_scratch,
                        vfx_dt,
                        vfx_limit,
                        vfx_reset,
                    );
                }
            } else if let Some(ref mut pipe) = self.pipeline {
                pipe.queue_gpu_vfx_emitters(
                    &self.gpu_vfx_cmds_scratch,
                    vfx_dt,
                    vfx_limit,
                    vfx_reset,
                );
            }
        }
        counts
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn pack_frame_uniforms_and_lights(
        &mut self,
        store: &monorok_scene::EngineAssetStore,
        world: &monorok_ecs::World,
        env: &monorok_scene::SceneEnvironment,
        basis: &crate::frame_prep::PreparedCameraBasis,
        width: u32,
        height: u32,
        time_seconds: f32,
    ) -> monorok_rhi_vk::GpuFrameUniforms {
        crate::frame_prep::extract_world_punctual_lights_into(world, 1.0, &mut self.lights_scratch);

        let curr_vp = crate::build_camera_view_proj_matrix(
            env.camera_eye,
            basis.forward,
            basis.right,
            basis.up,
            basis.fov_y_rad,
            basis.aspect,
            0.05,
        );
        let prev_vp = self.prev_view_proj.unwrap_or(curr_vp);
        let teleport_cut = self
            .prev_camera_eye
            .is_some_and(|pe| (env.camera_eye - pe).length_sq() > 9.0)
            || self
                .prev_camera_fwd
                .is_some_and(|pf| pf.dot(basis.forward) < 0.35);
        let had_prev_vp = self.prev_view_proj.is_some() && !teleport_cut;
        self.prev_view_proj = Some(curr_vp);
        self.prev_camera_eye = Some(env.camera_eye);
        self.prev_camera_fwd = Some(basis.forward);

        let mut flags = 0u32;
        if !had_prev_vp {
            flags |= monorok_rhi_vk::GpuFrameUniforms::FLAG_CAMERA_CUT_RESET;
        }
        if env.enable_rt_reflections {
            flags |= monorok_rhi_vk::GpuFrameUniforms::FLAG_ENABLE_RT_REFLECTIONS;
        }
        if env.enable_volumetric_god_rays {
            flags |= monorok_rhi_vk::GpuFrameUniforms::FLAG_ENABLE_VOLUMETRIC_GOD_RAYS;
        }
        if env.auto_exposure {
            flags |= monorok_rhi_vk::GpuFrameUniforms::FLAG_ENABLE_AUTO_EXPOSURE;
        }
        if env.enable_taa_jitter {
            flags |= monorok_rhi_vk::GpuFrameUniforms::FLAG_ENABLE_TAA_JITTER;
        }
        flags |= env.weather_mode.pack_flags(env.weather_intensity);

        self.stamps_scratch.clear();
        for s in store.surface_stamps() {
            self.stamps_scratch
                .push(monorok_rhi_vk::GpuPhysicsSurfaceStamp {
                    pos_radius: [s.position.x, s.position.y, s.position.z, s.radius_m],
                    age_strength_kind: [
                        s.age_sec,
                        s.strength,
                        if s.is_sonar_wavefront {
                            2.0
                        } else if s.is_snow_track {
                            1.0
                        } else {
                            0.0
                        },
                        0.0,
                    ],
                });
        }

        crate::frame_prep::pack_frame_uniforms(
            env,
            basis,
            &curr_vp,
            &prev_vp,
            time_seconds,
            0.0,
            env.wind_velocity,
            [width, height, 0, flags],
        )
    }

    fn sync_rt_aaa_pass_inputs(
        &mut self,
        store: &monorok_scene::EngineAssetStore,
        env: &monorok_scene::SceneEnvironment,
        time_seconds: f32,
        prev_time_seconds: f32,
    ) {
        let Some(pipeline) = self.pipeline.as_mut() else {
            return;
        };
        pipeline
            .set_rain_wetness_overrides(env.rain_wetness_override, env.puddle_coverage_override);
        pipeline.set_fog_volumes(store.fog_volumes());

        if !pipeline.has_foliage_wind() {
            return;
        }
        self.anomaly_gusts_scratch.clear();
        for gust in store.anomaly_gust_centers() {
            self.anomaly_gusts_scratch.push(gust.to_gpu());
        }
        pipeline.set_anomaly_gusts(&self.anomaly_gusts_scratch);

        let streams = store.foliage_wind_streams();
        if streams.is_empty() {
            return;
        }
        let mesh_count = pipeline.mesh_count();
        if self.active_mesh_slots_scratch.len() < mesh_count {
            self.active_mesh_slots_scratch.resize(mesh_count, false);
        }
        self.active_mesh_slots_scratch[..mesh_count].fill(false);
        for inst in &self.prepared_scene.instances {
            if let Some(flag) = self
                .active_mesh_slots_scratch
                .get_mut(inst.mesh_index as usize)
            {
                *flag = true;
            }
        }
        for (&mesh_id, stream) in streams {
            let Some(slot) = self.mesh_cull_meta.get_slot(mesh_id) else {
                continue;
            };
            let slot_idx = slot as usize;
            if pipeline
                .register_foliage_wind_mesh(slot_idx, &stream.bind_vertices)
                .is_err()
            {
                continue;
            }
            if self
                .active_mesh_slots_scratch
                .get(slot_idx)
                .copied()
                .unwrap_or(false)
            {
                let _ = pipeline.queue_foliage_wind_dispatch(
                    slot_idx,
                    env.wind_velocity,
                    time_seconds,
                    prev_time_seconds,
                    env.wind_gust_strength,
                    stream.stiffness,
                    stream.mesh_phase,
                    stream.bend_scale,
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn submit_vulkan_tier_frame(
        &mut self,
        store: &mut monorok_scene::EngineAssetStore,
        env: &monorok_scene::SceneEnvironment,
        want_modern: bool,
        uniforms: &monorok_rhi_vk::GpuFrameUniforms,
        ui_quad_count: u32,
        ui_glyph_count: u32,
        time_seconds: f32,
        prev_time_seconds: f32,
        present_to_swapchain: bool,
        readback_rgba: bool,
    ) -> FrameOutcome {
        if !want_modern {
            self.sync_rt_aaa_pass_inputs(store, env, time_seconds, prev_time_seconds);
        }
        let overlay_rgba = store
            .overlay_rgba8()
            .map(|ov| monorok_rhi_vk::RendererOverlayDesc {
                width: ov.width,
                height: ov.height,
                dst_rect: ov.dst_rect,
                letterbox_bars: ov.letterbox_bars,
                rgba8: &ov.rgba8,
            });
        let frame_desc = monorok_rhi_vk::RendererFrameDesc {
            uniforms,
            instances: &self.prepared_scene.instances,
            lights: &self.lights_scratch,
            surface_stamps: &self.stamps_scratch,
            ui_quad_count,
            ui_quads_bytes: &self.ui_quads_bytes_scratch,
            ui_glyph_count,
            ui_glyphs_bytes: &self.ui_glyphs_bytes_scratch,
            overlay_rgba,
            present_to_swapchain,
            readback_rgba,
        };

        if want_modern {
            let Some(mpipe) = self.modern_pipeline.as_mut() else {
                return FrameOutcome::Unavailable;
            };
            mpipe.set_render_scale(store.render_scale(), store.fsr_sharpness());
            mpipe.set_projected_decals(store.projected_decals());
            mpipe.set_fog_volumes(store.fog_volumes());
            mpipe.set_vsm_enabled(store.vsm_enabled());
            match mpipe.render_frame(&frame_desc) {
                Ok(Some(rgba)) => {
                    self.modern_frames_rendered += 1;
                    FrameOutcome::ReadbackRgba(rgba)
                }
                Ok(None) => {
                    self.modern_frames_rendered += 1;
                    FrameOutcome::PresentedZeroCopy
                }
                Err(_) => FrameOutcome::Unavailable,
            }
        } else {
            let Some(pipeline) = self.pipeline.as_mut() else {
                return FrameOutcome::Unavailable;
            };
            pipeline.set_render_scale(store.render_scale(), store.fsr_sharpness());
            let res = match pipeline.render_frame(&frame_desc) {
                Ok(Some(rgba)) => FrameOutcome::ReadbackRgba(rgba),
                Ok(None) => FrameOutcome::PresentedZeroCopy,
                Err(_) => FrameOutcome::Unavailable,
            };
            if let Some((ep, st)) = pipeline.latest_xray_particle_status() {
                store.set_xray_particle_status(ep, st);
            }
            res
        }
    }
}
