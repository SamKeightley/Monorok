use monorok_core::FixedClock;
use monorok_ecs::{
    CapturePreviousTransformSystem, DeterministicSystem, HierarchyPropagateSystem,
    ParallelWaveSchedule, PhysicsIntegrationSystem, RenderCullAndSortSystem, World,
};
use monorok_input::{KeyCode, RawInputState};
use monorok_platform::{
    AudioStreamConfig, DesktopPlatform, DirectoryWatcher, FileChangeEvent, HardwareClock,
    WatchedFileKind, Win32Window, WindowBackendPreference, WindowConfig,
};

#[cfg(feature = "audio")]
use crate::audio_bridge;
use crate::engine_context::EngineContext;
use crate::plugins::AppBuilder;
#[cfg(feature = "codecs")]
use crate::save_screenshot_png;
use crate::session::{AppHostSession, GameHostSession, WindowedHostSession};
#[cfg(feature = "dev-overlay")]
use crate::LiveInspectorOverlay;
use crate::WindowHostControl;

/// High-level gameplay trait following the fixed `API-006` frame schedule.
pub trait Game: Sized {
    fn setup(ctx: &mut EngineContext) -> Self;
    fn fixed_update(&mut self, _ctx: &mut EngineContext, _fixed_dt: f32) {}
    fn update(&mut self, _ctx: &mut EngineContext, _frame_dt: f32) {}
    fn late_update(&mut self, _ctx: &mut EngineContext, _frame_dt: f32) {}
}

pub(crate) trait DynGame {
    fn fixed_update(&mut self, ctx: &mut EngineContext, fixed_dt: f32);
    fn update(&mut self, ctx: &mut EngineContext, frame_dt: f32);
    fn late_update(&mut self, ctx: &mut EngineContext, frame_dt: f32);
}

impl<G: Game> DynGame for G {
    fn fixed_update(&mut self, ctx: &mut EngineContext, fixed_dt: f32) {
        Game::fixed_update(self, ctx, fixed_dt);
    }

    fn update(&mut self, ctx: &mut EngineContext, frame_dt: f32) {
        Game::update(self, ctx, frame_dt);
    }

    fn late_update(&mut self, ctx: &mut EngineContext, frame_dt: f32) {
        Game::late_update(self, ctx, frame_dt);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EngineRunSummary {
    pub frames_rendered: u64,
    pub fixed_ticks_run: u64,
    pub extracted_instances: usize,
    pub world_state_hash: u64,
}

/// Top-level Monorok application runner executing the documented `API-006` frame schedule:
/// `Input -> FixedUpdate -> Update -> LateUpdate -> RenderExtract -> Render`.
#[derive(Clone, Debug)]
pub struct Engine {
    pub window: WindowConfig,
    pub fixed_dt_nanos: u64,
}

impl Default for Engine {
    fn default() -> Self {
        Self {
            window: WindowConfig::default(),
            fixed_dt_nanos: FixedClock::HZ_60_NANOS,
        }
    }
}

impl Engine {
    #[must_use]
    pub fn with_title(mut self, title: impl Into<String>) -> Self {
        self.window.title = title.into();
        self
    }

    /// Runs `frames` deterministic frames through the full `API-006` frame schedule.
    #[must_use]
    pub fn run_headless<G: Game>(&self, frames: u64) -> EngineRunSummary {
        let mut ctx = EngineContext::default();
        let mut game = G::setup(&mut ctx);
        self.run_headless_dyn(frames, &mut ctx, &mut game)
    }

    /// One fixed tick. When `full_physics` is set, `PhysicsWorld` was already stepped and the
    /// kinematic integrator is skipped, while persistent hierarchy propagation and render cull
    /// systems run with zero per-tick scratch reallocations.
    pub(crate) fn run_fixed_simulation_tick(
        world: &mut World,
        pool: monorok_core::JobPool,
        schedule: &mut ParallelWaveSchedule,
        hierarchy: &mut HierarchyPropagateSystem,
        cull: &mut RenderCullAndSortSystem,
        dt: f32,
        full_physics: bool,
    ) {
        if full_physics {
            let mut prev = CapturePreviousTransformSystem;
            prev.run(world, dt);
            hierarchy.run(world, dt);
            cull.run(world, dt);
            world.tick += 1;
        } else {
            schedule.step_parallel(world, &pool, dt);
        }
    }

    fn run_headless_dyn(
        &self,
        frames: u64,
        ctx: &mut EngineContext,
        game: &mut dyn DynGame,
    ) -> EngineRunSummary {
        let mut clock = FixedClock::new(self.fixed_dt_nanos);
        let mut platform = DesktopPlatform::new(self.window.clone(), AudioStreamConfig::default());
        let mut raw_input = RawInputState::new();

        let mut core_schedule = ParallelWaveSchedule::new();
        core_schedule
            .add_system(CapturePreviousTransformSystem)
            .add_system(PhysicsIntegrationSystem)
            .add_system(HierarchyPropagateSystem::new())
            .add_system(RenderCullAndSortSystem::default());
        let mut full_physics_hierarchy = HierarchyPropagateSystem::new();
        let mut full_physics_cull = RenderCullAndSortSystem::default();

        #[cfg(feature = "render")]
        let mut extract_packet = monorok_render::RenderExtractPacket::default();

        let fixed_dt = clock.dt_seconds();
        let mut fixed_ticks_run = 0u64;

        for frame_idx in 0..frames {
            platform.poll_os_input(&mut raw_input, frame_idx);
            ctx.current_input = ctx.actions.sample_frame_stateful(&raw_input, frame_idx);

            let steps = clock.accumulate(self.fixed_dt_nanos, 4);
            for _ in 0..steps {
                game.fixed_update(ctx, fixed_dt);
                #[cfg(feature = "physics")]
                let full_physics = step_bound_physics(ctx, fixed_dt);
                #[cfg(not(feature = "physics"))]
                let full_physics = false;
                Self::run_fixed_simulation_tick(
                    &mut ctx.world,
                    ctx.job_pool,
                    &mut core_schedule,
                    &mut full_physics_hierarchy,
                    &mut full_physics_cull,
                    fixed_dt,
                    full_physics,
                );
                fixed_ticks_run += 1;
            }

            game.update(ctx, fixed_dt);
            game.late_update(ctx, fixed_dt);
            #[cfg(feature = "animation")]
            let _ = ctx.assets.step_all_skinned_rigs(fixed_dt);
            ctx.assets.step_surface_stamps(fixed_dt);
            ctx.assets.step_vfx_emitters(fixed_dt);

            #[cfg(feature = "render")]
            extract_packet.extract_from_world(&ctx.world, clock.alpha());
        }

        #[cfg(feature = "render")]
        let extracted_instances = extract_packet.instances.len();
        #[cfg(not(feature = "render"))]
        let extracted_instances = ctx.world.renderables.len();

        EngineRunSummary {
            frames_rendered: frames,
            fixed_ticks_run,
            extracted_instances,
            world_state_hash: ctx.world.state_hash(),
        }
    }

    /// Opens a real OS desktop window (`Win32Window`), attaches a live Vulkan 1.3 swapchain and
    /// WASAPI shared-mode audio stream (`AUD-005`), and drives the zero-copy renderer GPU pipeline
    /// (`VulkanRenderer` + `UiTree` + textured `SpriteBatcher`/`TilemapLayer` + automatic
    /// skeletal `BLAS` refitting) interactively at native resolution up to `4K` (`PLAT-001`, `GPU-001`).
    ///
    /// Pass `visible = false` with `Some(n)` frames for off-screen automated integration tests.
    /// Runs a [`Game`] inside a live OS desktop window (`visible = true`) or off-screen test window
    /// (`visible = false`), delegating to the unified Win32 + WASAPI + Vulkan 1.3 renderer host loop.
    ///
    /// # Errors
    /// Returns an actionable error string if OS window creation fails.
    pub fn run_windowed<G: Game>(
        &self,
        visible: bool,
        max_frames: Option<u64>,
    ) -> Result<EngineRunSummary, String> {
        self.run_windowed_with_backend::<G>(
            visible,
            max_frames,
            WindowBackendPreference::from_env(),
        )
    }

    /// Runs a [`Game`] inside a live OS desktop window using an explicit [`WindowBackendPreference`]
    /// (`Auto`, `Vulkan13`, or `Dx12Ultimate`).
    ///
    /// # Errors
    /// Returns an actionable error string if OS window creation fails.
    pub fn run_windowed_with_backend<G: Game>(
        &self,
        visible: bool,
        max_frames: Option<u64>,
        backend: WindowBackendPreference,
    ) -> Result<EngineRunSummary, String> {
        let (window, mut ctx) = self.prepare_windowed_ctx(visible, backend)?;
        let mut game = G::setup(&mut ctx);
        Ok(self.finish_windowed_game(window, ctx, &mut game, visible, max_frames, backend))
    }

    fn prepare_windowed_ctx(
        &self,
        visible: bool,
        backend: WindowBackendPreference,
    ) -> Result<(Win32Window, EngineContext), String> {
        let mut ctx = EngineContext {
            window_control: WindowHostControl {
                borderless_fullscreen: self.window.borderless_fullscreen,
                render_backend: backend,
                ..WindowHostControl::default()
            },
            window_extent: (self.window.width, self.window.height),
            ..EngineContext::default()
        };
        let window = Win32Window::create(&self.window, visible)?;
        ctx.window_extent = window.client_size();
        Ok((window, ctx))
    }

    fn finish_windowed_game(
        &self,
        window: Win32Window,
        ctx: EngineContext,
        game: &mut dyn DynGame,
        visible: bool,
        max_frames: Option<u64>,
        backend: WindowBackendPreference,
    ) -> EngineRunSummary {
        let mut core_schedule = ParallelWaveSchedule::new();
        core_schedule
            .add_system(CapturePreviousTransformSystem)
            .add_system(PhysicsIntegrationSystem)
            .add_system(HierarchyPropagateSystem::new())
            .add_system(RenderCullAndSortSystem::default());
        let clock = FixedClock::new(self.fixed_dt_nanos);
        let mut session = GameHostSession {
            ctx,
            game,
            clock,
            core_schedule,
            hierarchy_system: HierarchyPropagateSystem::new(),
            cull_system: RenderCullAndSortSystem::default(),
            #[cfg(feature = "render")]
            extract_packet: monorok_render::RenderExtractPacket::default(),
        };
        self.drive_windowed_session(window, visible, max_frames, backend, &mut session)
    }

    /// Runs a plugin-assembled [`AppBuilder`] (`Plugin`s, `State<S>`, `Events<E>`, `Resources`,
    /// `app.assets`, `app.environment`, `app.ui_tree`, `app.sprite_batcher`, `app.canvas_2d`)
    /// on the exact same unified Win32 + Vulkan 1.3 / DX12U + WASAPI host loop as [`Self::run_windowed`] (`ENT-009`, `D-014`).
    ///
    /// # Errors
    /// Returns an actionable error string if OS window creation fails.
    pub fn run_app_windowed(
        &self,
        app: &mut AppBuilder,
        visible: bool,
        max_frames: Option<u64>,
    ) -> Result<EngineRunSummary, String> {
        let pref = app
            .world
            .resource::<WindowHostControl>()
            .map_or_else(WindowBackendPreference::from_env, |c| c.render_backend);
        self.run_app_windowed_with_backend(app, visible, max_frames, pref)
    }

    /// Runs a plugin-assembled [`AppBuilder`] using an explicit [`WindowBackendPreference`]
    /// (`Auto`, `Vulkan13`, or `Dx12Ultimate`).
    ///
    /// # Errors
    /// Returns an actionable error string if OS window creation fails.
    pub fn run_app_windowed_with_backend(
        &self,
        app: &mut AppBuilder,
        visible: bool,
        max_frames: Option<u64>,
        backend: WindowBackendPreference,
    ) -> Result<EngineRunSummary, String> {
        app.world.init_resource::<WindowHostControl>();
        #[cfg(feature = "audio")]
        app.world.init_resource::<audio_bridge::AudioHostQueue>();
        if let Some(ctrl) = app.world.resource_mut::<WindowHostControl>() {
            ctrl.borderless_fullscreen = self.window.borderless_fullscreen;
            ctrl.render_backend = backend;
        }
        let window = Win32Window::create(&self.window, visible)?;
        let mut session = AppHostSession {
            app,
            #[cfg(feature = "dev-overlay")]
            overlay: LiveInspectorOverlay::default(),
            clock: FixedClock::new(self.fixed_dt_nanos),
        };
        Ok(self.drive_windowed_session(window, visible, max_frames, backend, &mut session))
    }

    #[inline(never)]
    #[allow(clippy::too_many_lines)]
    fn drive_windowed_session(
        &self,
        mut window: Win32Window,
        visible: bool,
        max_frames: Option<u64>,
        backend_pref: WindowBackendPreference,
        session: &mut dyn WindowedHostSession,
    ) -> EngineRunSummary {
        #[cfg(feature = "audio")]
        struct AudioFeederGuard {
            stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
            join: Option<std::thread::JoinHandle<()>>,
        }
        #[cfg(feature = "audio")]
        impl Drop for AudioFeederGuard {
            fn drop(&mut self) {
                self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
                if let Some(h) = self.join.take() {
                    let _ = h.join();
                }
            }
        }
        let audio_ring = std::sync::Arc::new(
            monorok_platform::SpscSampleRing::with_power_of_two_capacity(65_536),
        );
        #[cfg(feature = "audio")]
        let audio_cmd_ring = std::sync::Arc::new(audio_bridge::AudioCmdRing::<
            audio_bridge::AudioMixerCommand,
        >::with_power_of_two_capacity(2_048));
        #[cfg(feature = "audio")]
        let mut audio_planner = audio_bridge::AudioScenePlanner::default();
        #[cfg(feature = "audio")]
        let mut headless_audio_bridge = if visible {
            None
        } else {
            let mut bridge = audio_bridge::LiveAudioBridge::default();
            bridge.maintain_ring_cushion = false;
            Some(bridge)
        };
        let mut raw_input = RawInputState::new();

        let mut last_surface_extent = window.client_size();
        #[cfg(feature = "backend-vulkan")]
        let skip_vulkan_init = cfg!(all(feature = "backend-dx12", target_os = "windows"))
            && backend_pref == WindowBackendPreference::Dx12Ultimate;
        #[cfg(feature = "backend-vulkan")]
        let mut vk_gpu = if skip_vulkan_init {
            None
        } else {
            let mut dev = monorok_rhi_vk::Vulkan13Device::new_hardware_or_headless(false);
            let _ = dev.attach_surface(&monorok_rhi::SurfaceDesc {
                hinstance: window.hinstance(),
                hwnd: window.hwnd(),
                width: last_surface_extent.0,
                height: last_surface_extent.1,
                vsync: true,
                hdr_scrgb: self.window.hdr_scrgb,
            });
            Some(dev)
        };
        #[cfg(feature = "backend-dx12")]
        let mut dx12_gpu = if backend_pref == WindowBackendPreference::Dx12Ultimate || {
            #[cfg(feature = "backend-vulkan")]
            {
                backend_pref == WindowBackendPreference::Auto
                    && vk_gpu.as_ref().is_none_or(|vk| {
                        !monorok_rhi::GraphicsDevice::capabilities(vk).hardware_ray_tracing
                    })
            }
            #[cfg(not(feature = "backend-vulkan"))]
            {
                true
            }
        } {
            let mut dev = monorok_rhi_dx12::Dx12Device::new_hardware_or_headless(false);
            let _ = dev.attach_surface(&monorok_rhi::SurfaceDesc {
                hinstance: window.hinstance(),
                hwnd: window.hwnd(),
                width: last_surface_extent.0,
                height: last_surface_extent.1,
                vsync: true,
                hdr_scrgb: self.window.hdr_scrgb,
            });
            Some(dev)
        } else {
            None
        };
        #[cfg(not(any(feature = "backend-vulkan", feature = "backend-dx12")))]
        let _ = (&mut last_surface_extent, backend_pref);

        if visible {
            window.pump_keepalive();
        }
        #[cfg(all(
            feature = "backend-vulkan",
            feature = "shaders",
            any(target_os = "windows", target_os = "linux")
        ))]
        let mut gpu_cache = vk_gpu
            .as_ref()
            .map(monorok_render::WindowedPersistentGpuCache::initialize);
        if visible {
            window.pump_keepalive();
        }
        #[cfg(all(feature = "backend-dx12", feature = "shaders", target_os = "windows"))]
        let mut dx12_cache = dx12_gpu
            .as_ref()
            .map(monorok_render::Dx12PersistentGpuCache::initialize);
        if visible {
            window.pump_keepalive();
        }

        let mut live_watchers: Vec<DirectoryWatcher> = session
            .hot_reload_dirs()
            .into_iter()
            .filter(|p| p.is_dir())
            .map(DirectoryWatcher::watch)
            .collect();
        let mut pending_reload_events: Vec<FileChangeEvent> = Vec::new();

        // Pre-fill a 96 ms (`9,216`-sample stereo) cushion, launch the dedicated 5 ms background
        // audio mixer thread when `visible` so WASAPI never starves across multi-second level loads
        // or GPU pipeline builds, and start WASAPI!
        for _ in 0..9 {
            let _ = audio_ring.push_samples(&[0.0_f32; 1_024]);
        }
        #[cfg(feature = "audio")]
        let _audio_feeder = if visible {
            let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let stop_worker = std::sync::Arc::clone(&stop);
            let cmd_worker = std::sync::Arc::clone(&audio_cmd_ring);
            let ring_worker = std::sync::Arc::clone(&audio_ring);
            let join = std::thread::Builder::new()
                .name("monorok-audio-mixer".to_owned())
                .spawn(move || {
                    const TARGET_CUSHION_FRAMES: usize = 4_800; // 100 ms @ 48 kHz
                    let mut bridge = audio_bridge::LiveAudioBridge::default();
                    bridge.maintain_ring_cushion = true;
                    while !stop_worker.load(std::sync::atomic::Ordering::Relaxed) {
                        let _ = bridge.drain_command_ring(&cmd_worker);
                        if ring_worker.available() / 2 < TARGET_CUSHION_FRAMES {
                            let _ = bridge.mix_cushion_to_ring(&ring_worker, TARGET_CUSHION_FRAMES);
                        }
                        std::thread::sleep(std::time::Duration::from_millis(5));
                    }
                })
                .ok();
            Some(AudioFeederGuard { stop, join })
        } else {
            None
        };
        let _wasapi = monorok_platform::WasapiAudioStream::start(
            AudioStreamConfig::default(),
            std::sync::Arc::clone(&audio_ring),
            !visible,
        );
        let hw_clock = HardwareClock::new();
        let mut last_nanos = hw_clock.elapsed_nanos();
        let mut elapsed_sec = 0.0_f32;
        let mut frames_rendered = 0u64;
        let mut fixed_ticks_run = 0u64;

        while window.pump_messages(&mut raw_input) {
            if max_frames.is_some_and(|limit| frames_rendered >= limit) || session.quit_requested()
            {
                break;
            }
            let (cw, ch) = window.client_size();

            #[cfg(any(feature = "backend-vulkan", feature = "backend-dx12"))]
            if visible && cw > 0 && ch > 0 && last_surface_extent != (cw, ch) {
                let surf = monorok_rhi::SurfaceDesc {
                    hinstance: window.hinstance(),
                    hwnd: window.hwnd(),
                    width: cw,
                    height: ch,
                    vsync: true,
                    hdr_scrgb: self.window.hdr_scrgb,
                };
                #[cfg(feature = "backend-vulkan")]
                if let Some(ref mut vk) = vk_gpu {
                    let _ = vk.attach_surface(&surf);
                }
                #[cfg(feature = "backend-dx12")]
                if let Some(ref mut d12) = dx12_gpu {
                    let _ = d12.attach_surface(&surf);
                }
                last_surface_extent = (cw, ch);
            }
            #[cfg(not(any(feature = "backend-vulkan", feature = "backend-dx12")))]
            let _ = (cw, ch);

            let now_nanos = hw_clock.elapsed_nanos();
            let frame_nanos = if visible {
                now_nanos.saturating_sub(last_nanos).max(10_000)
            } else {
                self.fixed_dt_nanos
            };
            last_nanos = now_nanos;
            let capped_nanos = if visible {
                frame_nanos.min(100_000_000)
            } else {
                frame_nanos
            };
            let frame_dt = (capped_nanos as f32) / 1_000_000_000.0;
            elapsed_sec += frame_dt;

            let alt_held =
                raw_input.is_key_down(KeyCode::AltLeft) || raw_input.is_key_down(KeyCode::AltRight);
            let alt_enter = alt_held && raw_input.key_just_pressed(KeyCode::Enter);

            pending_reload_events.clear();
            for watcher in &mut live_watchers {
                pending_reload_events.extend(watcher.drain_events());
            }
            if !pending_reload_events.is_empty() {
                let slang_modified = pending_reload_events
                    .iter()
                    .any(|e| e.kind == WatchedFileKind::SlangShader);
                #[cfg(all(
                    feature = "backend-vulkan",
                    feature = "shaders",
                    any(target_os = "windows", target_os = "linux")
                ))]
                if slang_modified {
                    if let (Some(ref vk), Some(ref mut vk_c)) = (&vk_gpu, &mut gpu_cache) {
                        let _ = vk_c.reload_shaders(vk);
                    }
                }
                #[cfg(all(feature = "backend-dx12", feature = "shaders", target_os = "windows"))]
                if slang_modified {
                    if let (Some(ref d12), Some(ref mut d12_c)) = (&dx12_gpu, &mut dx12_cache) {
                        let _ = d12_c.reload_shaders(d12);
                    }
                }
                #[cfg(not(all(
                    feature = "shaders",
                    any(
                        all(
                            feature = "backend-vulkan",
                            any(target_os = "windows", target_os = "linux")
                        ),
                        all(feature = "backend-dx12", target_os = "windows")
                    )
                )))]
                let _ = slang_modified;
            }
            session.deliver_hot_reload_events(&pending_reload_events);

            #[cfg(feature = "backend-vulkan")]
            let viewport_size = if visible {
                let (sw, sh) = vk_gpu
                    .as_ref()
                    .and_then(monorok_rhi_vk::Vulkan13Device::swapchain_extent)
                    .unwrap_or((cw, ch));
                clamp_interactive_render_extent(sw, sh)
            } else {
                (cw, ch)
            };
            #[cfg(not(feature = "backend-vulkan"))]
            let viewport_size = (cw, ch);

            let frame_input =
                raw_input.scaled_to_viewport(cw, ch, viewport_size.0, viewport_size.1);
            session.step_frame(
                &frame_input,
                viewport_size,
                frames_rendered,
                frame_nanos,
                frame_dt,
                visible,
                &mut fixed_ticks_run,
            );
            if visible {
                window.pump_keepalive();
            }
            if session.quit_requested() {
                break;
            }
            session.sync_window(&mut window, alt_enter);

            #[cfg(feature = "audio")]
            {
                session.step_audio(
                    &mut audio_planner,
                    &audio_cmd_ring,
                    frame_dt,
                    headless_audio_bridge.as_mut(),
                    &audio_ring,
                );
            }
            #[cfg(not(feature = "audio"))]
            let _ = (&audio_ring, elapsed_sec);

            let pending_shot = session.take_screenshot_request();

            #[cfg(all(feature = "backend-dx12", feature = "shaders", target_os = "windows"))]
            let handled_by_dx12 = if let (Some(ref mut d12), Some(ref mut d12_cache)) =
                (&mut dx12_gpu, &mut dx12_cache)
            {
                let (rw, rh) = if visible || (cw <= 1600 && ch <= 900) {
                    (cw.max(64), ch.max(64))
                } else {
                    (320, 180)
                };
                let want_shot = pending_shot.is_some();
                let dx12_out = session.render_dx12(
                    d12_cache,
                    d12,
                    rw,
                    rh,
                    frames_rendered as u32,
                    elapsed_sec,
                    visible,
                    !visible || want_shot,
                );
                session.set_gpu_timings(d12_cache.last_gpu_timings());
                match dx12_out {
                    monorok_render::FrameOutcome::PresentedZeroCopy => true,
                    monorok_render::FrameOutcome::ReadbackRgba(rgba) => {
                        #[cfg(feature = "codecs")]
                        if let Some(ref shot_path) = pending_shot {
                            let _ = save_screenshot_png(shot_path, rw, rh, &rgba);
                        }
                        if !visible {
                            let _ = d12.present_rgba8_frame(rw, rh, &rgba);
                        }
                        true
                    }
                    monorok_render::FrameOutcome::Unavailable => false,
                }
            } else {
                false
            };
            #[cfg(not(all(feature = "backend-dx12", feature = "shaders", target_os = "windows")))]
            let handled_by_dx12 = {
                #[cfg(feature = "backend-dx12")]
                let _ = &mut dx12_gpu;
                false
            };

            #[cfg(feature = "backend-vulkan")]
            if !handled_by_dx12 {
                if let Some(ref mut vk) = vk_gpu {
                    let (rw, rh) = if visible {
                        let (sw, sh) = vk.swapchain_extent().unwrap_or((cw, ch));
                        clamp_interactive_render_extent(sw, sh)
                    } else if cw <= 1600 && ch <= 900 {
                        (cw.max(64), ch.max(64))
                    } else {
                        (320, 180)
                    };
                    let want_shot = pending_shot.is_some();

                    #[cfg(all(
                        feature = "shaders",
                        any(target_os = "windows", target_os = "linux")
                    ))]
                    let outcome = if let Some(ref mut vk_cache) = gpu_cache {
                        let out = session.render_frame(
                            vk_cache,
                            vk,
                            rw,
                            rh,
                            elapsed_sec,
                            visible,
                            !visible || want_shot,
                        );
                        session.set_gpu_timings(vk_cache.last_gpu_timings());
                        out
                    } else {
                        monorok_render::FrameOutcome::Unavailable
                    };
                    #[cfg(not(all(
                        feature = "shaders",
                        any(target_os = "windows", target_os = "linux")
                    )))]
                    let outcome = false;

                    #[cfg(all(
                        feature = "shaders",
                        any(target_os = "windows", target_os = "linux")
                    ))]
                    match outcome {
                        monorok_render::FrameOutcome::PresentedZeroCopy => {}
                        monorok_render::FrameOutcome::ReadbackRgba(rgba) => {
                            #[cfg(feature = "codecs")]
                            if let Some(shot_path) = pending_shot {
                                let _ = save_screenshot_png(&shot_path, rw, rh, &rgba);
                            }
                            if !visible {
                                let _ = vk.present_rgba8_frame(rw, rh, &rgba);
                            }
                        }
                        monorok_render::FrameOutcome::Unavailable => {
                            let fb = session.render_software_fallback(rw, rh);
                            #[cfg(feature = "codecs")]
                            if let Some(shot_path) = pending_shot {
                                let _ = save_screenshot_png(&shot_path, rw, rh, &fb);
                            }
                            let _ = vk.present_rgba8_frame(rw, rh, &fb);
                        }
                    }
                    #[cfg(not(all(
                        feature = "shaders",
                        any(target_os = "windows", target_os = "linux")
                    )))]
                    {
                        let _ = (outcome, want_shot);
                        let fb = session.render_software_fallback(rw, rh);
                        #[cfg(feature = "codecs")]
                        if let Some(shot_path) = pending_shot {
                            let _ = save_screenshot_png(&shot_path, rw, rh, &fb);
                        }
                        let _ = vk.present_rgba8_frame(rw, rh, &fb);
                    }
                } else {
                    #[cfg(feature = "codecs")]
                    if let Some(shot_path) = pending_shot {
                        let (rw, rh) = (cw.max(64), ch.max(64));
                        let fb = session.render_software_fallback(rw, rh);
                        let _ = save_screenshot_png(&shot_path, rw, rh, &fb);
                    }
                }
            }
            #[cfg(all(feature = "codecs", not(feature = "backend-vulkan")))]
            if !handled_by_dx12 {
                if let Some(shot_path) = pending_shot {
                    let _ = save_screenshot_png(&shot_path, 2, 2, &[0u8; 16]);
                }
            }
            #[cfg(all(not(feature = "codecs"), not(feature = "backend-vulkan")))]
            let _ = (pending_shot, handled_by_dx12);

            if visible && frames_rendered == 0 {
                window.focus_window();
            }
            frames_rendered += 1;
        }

        session.summary(frames_rendered, fixed_ticks_run)
    }
}

#[cfg(feature = "backend-vulkan")]
fn clamp_interactive_render_extent(sw: u32, sh: u32) -> (u32, u32) {
    // Support full native 1:1 swapchain + UI resolution up to 4K UHD (`3840×2160`);
    // 3D ray-tracing resolution scaling is handled cleanly via `set_render_scale` + FSR 1.0 EASU/RCAS
    // before Pass 3 composites native-pixel UI, HUD, and MSDF text.
    const MAX_INTERACTIVE_PIXELS: u64 = 3_840 * 2_160;
    let w = sw.max(64);
    let h = sh.max(64);
    let px = u64::from(w) * u64::from(h);
    if px <= MAX_INTERACTIVE_PIXELS {
        return (w, h);
    }
    let scale = ((MAX_INTERACTIVE_PIXELS as f64) / (px as f64)).sqrt();
    let rw = (((f64::from(w) * scale).round() as u32) & !7).max(64);
    let rh = (((f64::from(h) * scale).round() as u32) & !7).max(64);
    (rw, rh)
}

/// Steps a `World`-hosted [`PhysicsWorld`](monorok_physics::PhysicsWorld) when the game has bound rigid bodies.
///
/// The body is removed for the call because the step also borrows `World`. It is stored again before return.
#[cfg(feature = "physics")]
pub(crate) fn step_bound_physics(ctx: &mut EngineContext, dt: f32) -> bool {
    if !ctx.auto_step_physics {
        return false;
    }
    let Some(mut pw) = ctx.world.remove_resource::<monorok_physics::PhysicsWorld>() else {
        return false;
    };
    monorok_physics::sync_physics_world_step_parallel(&mut pw, &mut ctx.world, &ctx.job_pool, dt);
    ctx.world.insert_resource(pw);
    true
}
