use monorok_core::FixedClock;
#[cfg(all(
    feature = "shaders",
    any(
        all(
            feature = "backend-vulkan",
            any(target_os = "windows", target_os = "linux")
        ),
        all(feature = "backend-dx12", target_os = "windows")
    )
))]
use monorok_core::GpuFrameTimings;
use monorok_ecs::{HierarchyPropagateSystem, ParallelWaveSchedule, RenderCullAndSortSystem};
use monorok_input::RawInputState;
use monorok_platform::{FileChangeEvent, Win32Window};

#[cfg(feature = "audio")]
use crate::audio_bridge;
use crate::engine_context::EngineContext;
use crate::plugins::AppBuilder;
#[cfg(feature = "physics")]
use crate::runner::step_bound_physics;
use crate::runner::{DynGame, Engine, EngineRunSummary};
#[cfg(feature = "dev-overlay")]
use crate::LiveInspectorOverlay;
use crate::WindowHostControl;

pub(crate) trait WindowedHostSession {
    fn quit_requested(&self) -> bool;
    fn hot_reload_dirs(&self) -> Vec<std::path::PathBuf>;
    fn deliver_hot_reload_events(&mut self, events: &[FileChangeEvent]);
    #[cfg(all(
        feature = "shaders",
        any(
            all(
                feature = "backend-vulkan",
                any(target_os = "windows", target_os = "linux")
            ),
            all(feature = "backend-dx12", target_os = "windows")
        )
    ))]
    fn set_gpu_timings(&mut self, _timings: GpuFrameTimings) {}
    #[allow(clippy::too_many_arguments)]
    fn step_frame(
        &mut self,
        raw_input: &RawInputState,
        window_extent: (u32, u32),
        frames_rendered: u64,
        frame_nanos: u64,
        frame_dt: f32,
        visible: bool,
        fixed_ticks_run: &mut u64,
    );
    fn sync_window(&mut self, window: &mut Win32Window, alt_enter_toggled: bool);
    #[cfg(feature = "audio")]
    fn step_audio(
        &mut self,
        planner: &mut audio_bridge::AudioScenePlanner,
        cmd_ring: &audio_bridge::AudioCmdRing<audio_bridge::AudioMixerCommand>,
        frame_dt: f32,
        headless_bridge: Option<&mut audio_bridge::LiveAudioBridge>,
        audio_ring: &monorok_platform::SpscSampleRing,
    );
    fn take_screenshot_request(&mut self) -> Option<std::path::PathBuf>;
    #[cfg(all(
        feature = "backend-vulkan",
        feature = "shaders",
        any(target_os = "windows", target_os = "linux")
    ))]
    #[allow(clippy::too_many_arguments)]
    fn render_frame(
        &mut self,
        gpu_cache: &mut monorok_render::WindowedPersistentGpuCache,
        vk_gpu: &mut monorok_rhi_vk::Vulkan13Device,
        width: u32,
        height: u32,
        elapsed_sec: f32,
        present_to_swapchain: bool,
        readback_rgba: bool,
    ) -> monorok_render::FrameOutcome;
    #[cfg(all(feature = "backend-dx12", feature = "shaders", target_os = "windows"))]
    #[allow(clippy::too_many_arguments)]
    fn render_dx12(
        &mut self,
        gpu_cache: &mut monorok_render::Dx12PersistentGpuCache,
        dx12_gpu: &mut monorok_rhi_dx12::Dx12Device,
        width: u32,
        height: u32,
        frame_index: u32,
        elapsed_sec: f32,
        present_to_swapchain: bool,
        readback_rgba: bool,
    ) -> monorok_render::FrameOutcome;
    #[cfg(feature = "backend-vulkan")]
    fn render_software_fallback(&self, width: u32, height: u32) -> Vec<u8>;
    fn summary(&self, frames_rendered: u64, fixed_ticks_run: u64) -> EngineRunSummary;
}

pub(crate) struct GameHostSession<'a> {
    pub(crate) ctx: EngineContext,
    pub(crate) game: &'a mut dyn DynGame,
    pub(crate) clock: FixedClock,
    pub(crate) core_schedule: ParallelWaveSchedule,
    pub(crate) hierarchy_system: HierarchyPropagateSystem,
    pub(crate) cull_system: RenderCullAndSortSystem,
    #[cfg(feature = "render")]
    pub(crate) extract_packet: monorok_render::RenderExtractPacket,
}

impl WindowedHostSession for GameHostSession<'_> {
    fn quit_requested(&self) -> bool {
        self.ctx.window_control.quit_requested
    }

    fn hot_reload_dirs(&self) -> Vec<std::path::PathBuf> {
        self.ctx.window_control.hot_reload_dirs.clone()
    }

    fn deliver_hot_reload_events(&mut self, events: &[FileChangeEvent]) {
        self.ctx.hot_reload_events.clear();
        if !events.is_empty() {
            self.ctx.hot_reload_events.extend_from_slice(events);
            #[cfg(feature = "dev-overlay")]
            {
                self.ctx.live_overlay.hot_reloads_applied += events.len() as u64;
            }
        }
    }

    #[cfg(all(
        feature = "shaders",
        any(
            all(
                feature = "backend-vulkan",
                any(target_os = "windows", target_os = "linux")
            ),
            all(feature = "backend-dx12", target_os = "windows")
        )
    ))]
    fn set_gpu_timings(&mut self, timings: GpuFrameTimings) {
        self.ctx.gpu_timings = timings;
        #[cfg(feature = "dev-overlay")]
        self.ctx.live_overlay.set_gpu_timings(timings);
    }

    fn step_frame(
        &mut self,
        raw_input: &RawInputState,
        window_extent: (u32, u32),
        frames_rendered: u64,
        frame_nanos: u64,
        frame_dt: f32,
        visible: bool,
        fixed_ticks_run: &mut u64,
    ) {
        self.ctx.window_extent = window_extent;
        self.ctx.raw_input = raw_input.clone();
        self.ctx.current_input = self
            .ctx
            .actions
            .sample_frame_stateful(raw_input, frames_rendered);

        #[cfg(feature = "dev-overlay")]
        let pie_paused = self.ctx.live_overlay.step_input_and_gizmos(
            raw_input,
            &mut self.ctx.world,
            &self.ctx.environment,
            window_extent,
            frame_dt,
        );
        #[cfg(not(feature = "dev-overlay"))]
        let pie_paused = false;

        if !pie_paused {
            let fixed_dt = self.clock.dt_seconds();
            let accum_nanos = if visible {
                frame_nanos.min(100_000_000)
            } else {
                frame_nanos
            };
            let steps = self.clock.accumulate(accum_nanos, 4);
            for _ in 0..steps {
                self.game.fixed_update(&mut self.ctx, fixed_dt);
                #[cfg(feature = "physics")]
                let full_physics = step_bound_physics(&mut self.ctx, fixed_dt);
                #[cfg(not(feature = "physics"))]
                let full_physics = false;
                Engine::run_fixed_simulation_tick(
                    &mut self.ctx.world,
                    self.ctx.job_pool,
                    &mut self.core_schedule,
                    &mut self.hierarchy_system,
                    &mut self.cull_system,
                    fixed_dt,
                    full_physics,
                );
                *fixed_ticks_run += 1;
            }

            self.game.update(&mut self.ctx, frame_dt);
            self.game.late_update(&mut self.ctx, frame_dt);
            #[cfg(feature = "animation")]
            let _ = self.ctx.assets.step_all_skinned_rigs(frame_dt);
            self.ctx.assets.step_surface_stamps(frame_dt);
            self.ctx.assets.step_vfx_emitters(frame_dt);
        }

        #[cfg(all(feature = "dev-overlay", feature = "ui"))]
        self.ctx.live_overlay.draw_hud_and_gizmos(
            &mut self.ctx.canvas_2d,
            &self.ctx.world,
            &self.ctx.environment,
            window_extent,
        );

        #[cfg(feature = "render")]
        self.extract_packet
            .extract_from_world(&self.ctx.world, self.clock.alpha());
    }

    fn sync_window(&mut self, window: &mut Win32Window, alt_enter_toggled: bool) {
        self.ctx
            .window_control
            .sync_to_window(window, alt_enter_toggled);
    }

    #[cfg(feature = "audio")]
    fn step_audio(
        &mut self,
        planner: &mut audio_bridge::AudioScenePlanner,
        cmd_ring: &audio_bridge::AudioCmdRing<audio_bridge::AudioMixerCommand>,
        frame_dt: f32,
        headless_bridge: Option<&mut audio_bridge::LiveAudioBridge>,
        audio_ring: &monorok_platform::SpscSampleRing,
    ) {
        self.ctx
            .audio
            .flush_into_planner_and_ring(planner, cmd_ring);
        planner.plan_world_frame(
            &mut self.ctx.world,
            self.ctx.environment.camera_eye,
            self.ctx.environment.camera_target,
            frame_dt.min(0.05),
            cmd_ring,
        );
        if let Some(bridge) = headless_bridge {
            let _ = bridge.drain_command_ring(cmd_ring);
            let _ = bridge.mix_frame_to_ring(frame_dt, audio_ring);
        }
    }

    fn take_screenshot_request(&mut self) -> Option<std::path::PathBuf> {
        self.ctx.window_control.pending_screenshot.take()
    }

    #[cfg(all(
        feature = "backend-vulkan",
        feature = "shaders",
        any(target_os = "windows", target_os = "linux")
    ))]
    fn render_frame(
        &mut self,
        gpu_cache: &mut monorok_render::WindowedPersistentGpuCache,
        vk_gpu: &mut monorok_rhi_vk::Vulkan13Device,
        width: u32,
        height: u32,
        elapsed_sec: f32,
        present_to_swapchain: bool,
        readback_rgba: bool,
    ) -> monorok_render::FrameOutcome {
        #[cfg(feature = "ui")]
        let (ui_opt, sb_opt, c2d_opt) = (
            Some(&mut self.ctx.ui_tree),
            Some(&mut self.ctx.sprite_batcher),
            Some(&mut self.ctx.canvas_2d),
        );
        #[cfg(not(feature = "ui"))]
        let (ui_opt, sb_opt, c2d_opt) = (None, None, None);

        let out = gpu_cache.render_frame(
            vk_gpu,
            &mut self.ctx.assets,
            &self.ctx.world,
            &self.ctx.environment,
            ui_opt,
            sb_opt,
            c2d_opt,
            self.clock.alpha(),
            width,
            height,
            elapsed_sec,
            present_to_swapchain,
            readback_rgba,
        );
        #[cfg(feature = "dev-overlay")]
        if self.ctx.live_overlay.visible {
            let cx = self.ctx.raw_input.cursor_position.0.max(0.0) as u32;
            let cy = self.ctx.raw_input.cursor_position.1.max(0.0) as u32;
            self.ctx
                .live_overlay
                .set_gpu_hovered_entity(gpu_cache.pick_entity_at_px(&self.ctx.world, cx, cy));
        }
        out
    }

    #[cfg(all(feature = "backend-dx12", feature = "shaders", target_os = "windows"))]
    fn render_dx12(
        &mut self,
        gpu_cache: &mut monorok_render::Dx12PersistentGpuCache,
        dx12_gpu: &mut monorok_rhi_dx12::Dx12Device,
        width: u32,
        height: u32,
        frame_index: u32,
        elapsed_sec: f32,
        present_to_swapchain: bool,
        readback_rgba: bool,
    ) -> monorok_render::FrameOutcome {
        #[cfg(feature = "ui")]
        let (ui_opt, sb_opt, c2d_opt) = (
            Some(&mut self.ctx.ui_tree),
            Some(&mut self.ctx.sprite_batcher),
            Some(&mut self.ctx.canvas_2d),
        );
        #[cfg(not(feature = "ui"))]
        let (ui_opt, sb_opt, c2d_opt) = (None, None, None);

        gpu_cache.render_windowed_frame(
            dx12_gpu,
            &mut self.ctx.assets,
            &self.ctx.world,
            &self.ctx.environment,
            ui_opt,
            sb_opt,
            c2d_opt,
            self.clock.alpha(),
            width,
            height,
            frame_index,
            elapsed_sec,
            present_to_swapchain,
            readback_rgba,
        )
    }

    #[cfg(feature = "backend-vulkan")]
    fn render_software_fallback(&self, width: u32, height: u32) -> Vec<u8> {
        #[cfg(feature = "render")]
        {
            monorok_render::render_world_rgba8_frame(
                &self.ctx.world,
                &monorok_render::PresenterViewDesc {
                    width,
                    height,
                    camera_eye: self.ctx.environment.camera_eye,
                    camera_target: self.ctx.environment.camera_target,
                    sun_direction: self.ctx.environment.sun_direction,
                    selected_entity: None,
                },
                &[],
            )
        }
        #[cfg(not(feature = "render"))]
        {
            vec![0u8; (width as usize) * (height as usize) * 4]
        }
    }

    fn summary(&self, frames_rendered: u64, fixed_ticks_run: u64) -> EngineRunSummary {
        #[cfg(feature = "render")]
        let extracted_instances = self.extract_packet.instances.len();
        #[cfg(not(feature = "render"))]
        let extracted_instances = self.ctx.world.renderables.len();
        EngineRunSummary {
            frames_rendered,
            fixed_ticks_run,
            extracted_instances,
            world_state_hash: self.ctx.world.state_hash(),
        }
    }
}

pub(crate) struct AppHostSession<'a> {
    pub(crate) app: &'a mut AppBuilder,
    #[cfg(feature = "dev-overlay")]
    pub(crate) overlay: LiveInspectorOverlay,
    pub(crate) clock: FixedClock,
}

impl WindowedHostSession for AppHostSession<'_> {
    fn quit_requested(&self) -> bool {
        self.app
            .world
            .resource::<WindowHostControl>()
            .is_some_and(|c| c.quit_requested)
    }

    fn hot_reload_dirs(&self) -> Vec<std::path::PathBuf> {
        self.app
            .world
            .resource::<WindowHostControl>()
            .map_or_else(Vec::new, |c| c.hot_reload_dirs.clone())
    }

    fn deliver_hot_reload_events(&mut self, events: &[FileChangeEvent]) {
        if !events.is_empty() {
            #[cfg(feature = "dev-overlay")]
            {
                self.overlay.hot_reloads_applied += events.len() as u64;
            }
            for ev in events {
                self.app.world.send_event(ev.clone());
            }
        }
    }

    #[cfg(all(
        feature = "shaders",
        any(
            all(
                feature = "backend-vulkan",
                any(target_os = "windows", target_os = "linux")
            ),
            all(feature = "backend-dx12", target_os = "windows")
        )
    ))]
    fn set_gpu_timings(&mut self, timings: GpuFrameTimings) {
        #[cfg(feature = "dev-overlay")]
        self.overlay.set_gpu_timings(timings);
        #[cfg(not(feature = "dev-overlay"))]
        let _ = timings;
    }

    fn step_frame(
        &mut self,
        raw_input: &RawInputState,
        window_extent: (u32, u32),
        frames_rendered: u64,
        frame_nanos: u64,
        frame_dt: f32,
        visible: bool,
        fixed_ticks_run: &mut u64,
    ) {
        let det_input = self
            .app
            .actions
            .sample_frame_stateful(raw_input, frames_rendered);
        self.app.world.insert_resource(raw_input.clone());
        self.app.world.insert_resource(det_input);
        #[cfg(feature = "dev-overlay")]
        let pie_paused = self.overlay.step_input_and_gizmos(
            raw_input,
            &mut self.app.world,
            &self.app.environment,
            window_extent,
            frame_dt,
        );
        #[cfg(not(feature = "dev-overlay"))]
        let pie_paused = {
            let _ = window_extent;
            false
        };
        if !pie_paused {
            // Same fixed-step accumulator as headless and `Game` hosts. Each tick is `fixed_dt`.
            let accum_nanos = if visible {
                frame_nanos.min(100_000_000)
            } else {
                frame_nanos
            };
            let steps = self.clock.accumulate(accum_nanos, 4);
            let fixed_dt = self.clock.dt_seconds();
            for _ in 0..steps {
                self.app.step_frame(fixed_dt);
                *fixed_ticks_run += 1;
            }
            let _ = (frame_dt, visible);
        }
        #[cfg(all(feature = "dev-overlay", feature = "ui"))]
        self.overlay.draw_hud_and_gizmos(
            &mut self.app.canvas_2d,
            &self.app.world,
            &self.app.environment,
            window_extent,
        );
    }

    fn sync_window(&mut self, window: &mut Win32Window, alt_enter_toggled: bool) {
        if let Some(ctrl) = self.app.world.resource_mut::<WindowHostControl>() {
            ctrl.sync_to_window(window, alt_enter_toggled);
        }
    }

    #[cfg(feature = "audio")]
    fn step_audio(
        &mut self,
        planner: &mut audio_bridge::AudioScenePlanner,
        cmd_ring: &audio_bridge::AudioCmdRing<audio_bridge::AudioMixerCommand>,
        frame_dt: f32,
        headless_bridge: Option<&mut audio_bridge::LiveAudioBridge>,
        audio_ring: &monorok_platform::SpscSampleRing,
    ) {
        if let Some(queue) = self
            .app
            .world
            .resource_mut::<audio_bridge::AudioHostQueue>()
        {
            queue.flush_into_planner_and_ring(planner, cmd_ring);
        }
        planner.plan_world_frame(
            &mut self.app.world,
            self.app.environment.camera_eye,
            self.app.environment.camera_target,
            frame_dt.min(0.05),
            cmd_ring,
        );
        if let Some(bridge) = headless_bridge {
            let _ = bridge.drain_command_ring(cmd_ring);
            let _ = bridge.mix_frame_to_ring(frame_dt, audio_ring);
        }
    }

    fn take_screenshot_request(&mut self) -> Option<std::path::PathBuf> {
        self.app
            .world
            .resource_mut::<WindowHostControl>()
            .and_then(|c| c.pending_screenshot.take())
    }

    #[cfg(all(
        feature = "backend-vulkan",
        feature = "shaders",
        any(target_os = "windows", target_os = "linux")
    ))]
    fn render_frame(
        &mut self,
        gpu_cache: &mut monorok_render::WindowedPersistentGpuCache,
        vk_gpu: &mut monorok_rhi_vk::Vulkan13Device,
        width: u32,
        height: u32,
        elapsed_sec: f32,
        present_to_swapchain: bool,
        readback_rgba: bool,
    ) -> monorok_render::FrameOutcome {
        #[cfg(feature = "ui")]
        let (ui_opt, sb_opt, c2d_opt) = (
            Some(&mut self.app.ui_tree),
            Some(&mut self.app.sprite_batcher),
            Some(&mut self.app.canvas_2d),
        );
        #[cfg(not(feature = "ui"))]
        let (ui_opt, sb_opt, c2d_opt) = (None, None, None);

        let out = gpu_cache.render_frame(
            vk_gpu,
            &mut self.app.assets,
            &self.app.world,
            &self.app.environment,
            ui_opt,
            sb_opt,
            c2d_opt,
            self.clock.alpha(),
            width,
            height,
            elapsed_sec,
            present_to_swapchain,
            readback_rgba,
        );
        #[cfg(feature = "dev-overlay")]
        if self.overlay.visible {
            let (cx, cy) = self
                .app
                .world
                .resource::<RawInputState>()
                .map_or((0, 0), |ri| {
                    (
                        ri.cursor_position.0.max(0.0) as u32,
                        ri.cursor_position.1.max(0.0) as u32,
                    )
                });
            self.overlay
                .set_gpu_hovered_entity(gpu_cache.pick_entity_at_px(&self.app.world, cx, cy));
        }
        out
    }

    #[cfg(all(feature = "backend-dx12", feature = "shaders", target_os = "windows"))]
    fn render_dx12(
        &mut self,
        gpu_cache: &mut monorok_render::Dx12PersistentGpuCache,
        dx12_gpu: &mut monorok_rhi_dx12::Dx12Device,
        width: u32,
        height: u32,
        frame_index: u32,
        elapsed_sec: f32,
        present_to_swapchain: bool,
        readback_rgba: bool,
    ) -> monorok_render::FrameOutcome {
        #[cfg(feature = "ui")]
        let (ui_opt, sb_opt, c2d_opt) = (
            Some(&mut self.app.ui_tree),
            Some(&mut self.app.sprite_batcher),
            Some(&mut self.app.canvas_2d),
        );
        #[cfg(not(feature = "ui"))]
        let (ui_opt, sb_opt, c2d_opt) = (None, None, None);

        gpu_cache.render_windowed_frame(
            dx12_gpu,
            &mut self.app.assets,
            &self.app.world,
            &self.app.environment,
            ui_opt,
            sb_opt,
            c2d_opt,
            self.clock.alpha(),
            width,
            height,
            frame_index,
            elapsed_sec,
            present_to_swapchain,
            readback_rgba,
        )
    }

    #[cfg(feature = "backend-vulkan")]
    fn render_software_fallback(&self, width: u32, height: u32) -> Vec<u8> {
        #[cfg(feature = "render")]
        {
            monorok_render::render_world_rgba8_frame(
                &self.app.world,
                &monorok_render::PresenterViewDesc {
                    width,
                    height,
                    camera_eye: self.app.environment.camera_eye,
                    camera_target: self.app.environment.camera_target,
                    sun_direction: self.app.environment.sun_direction,
                    selected_entity: None,
                },
                &[],
            )
        }
        #[cfg(not(feature = "render"))]
        {
            vec![0u8; (width as usize) * (height as usize) * 4]
        }
    }

    fn summary(&self, frames_rendered: u64, fixed_ticks_run: u64) -> EngineRunSummary {
        EngineRunSummary {
            frames_rendered,
            fixed_ticks_run,
            extracted_instances: self.app.world.renderables.len(),
            world_state_hash: self.app.world.state_hash(),
        }
    }
}
