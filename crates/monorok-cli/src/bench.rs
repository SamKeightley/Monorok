//! Hardware microsecond performance budget and GPU benchmark suites (`BUD-005`, `BUD-008`, `SCR-010`).

use monorok::prelude::*;
use monorok_input::{ActionId, ActionKind, ActionMap, InputSource, KeyCode, RawInputState};
use monorok_platform::HardwareClock;
use monorok_render::{FrameGraph, PassResourceAccess, RenderPassNode};
use monorok_rhi::{GraphicsDevice, HardwareQueue, ResourceState, TextureDesc};
use monorok_rhi_vk::Vulkan13Device;
use monorok_script::{LuauValue, LuauVm, SandboxPolicy};
// ============================================================================
// Performance Budget Benchmark Suite (`BUD-005`, `BUD-008`, `SCR-010`)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BudgetBenchmarkReport {
    /// Empty-scene main-thread CPU time per frame in microseconds (`BUD-005` target: `<= 500.0` us).
    pub empty_frame_us: f64,
    /// 100-pass `FrameGraph::compile_with_report` CPU time in microseconds (`BUD-008` target: `<= 100.0` us in release).
    pub frame_graph_100_passes_us: f64,
    /// Single Luau `on_fixed_update` call + ECS translation in microseconds (`SCR-010`).
    pub luau_tick_call_us: f64,
    /// 100-body 6-DOF `PhysicsWorld` step (incremental fat-AABB BVH + flat-slice island solver) in microseconds (`PHY-002`).
    pub physics_100_bodies_step_us: f64,
    /// 1,000 `PhysicsWorld` BVH-accelerated oriented raycasts in microseconds (`PHY-006`).
    pub bvh_1000_raycasts_us: f64,
    /// 64-agent zero-alloc ORCA crowd avoidance step + generation-stamped `NavMesh::find_path_into` query (`AI-001`).
    pub ai_nav_and_orca_64_us: f64,
}

struct EmptyBenchGame;
impl Game for EmptyBenchGame {
    fn setup(_ctx: &mut EngineContext) -> Self {
        Self
    }
}

/// Measures real hardware microsecond baselines for `BUD-005`, `BUD-008`, and `SCR-010`.
///
/// # Panics
/// Panics only if internal mock texture creation or static benchmark Luau source fails.
#[must_use]
pub fn run_budget_benchmarks() -> BudgetBenchmarkReport {
    let clock = HardwareClock::new();

    // 1. BUD-005: Empty scene main-thread frame time (average over 200 frames).
    let engine = Engine::default();
    let t0 = clock.elapsed_nanos();
    let _ = engine.run_headless::<EmptyBenchGame>(200);
    let empty_frame_us = ((clock.elapsed_nanos() - t0) as f64 / 200.0) / 1_000.0;

    // 2. BUD-008: 100-pass FrameGraph build & compile (average over 50 iterations).
    let mut gpu = Vulkan13Device::default();
    let mut fg = FrameGraph::new();
    let swap = gpu
        .create_texture(&TextureDesc {
            label: "Swap",
            width: 1920,
            height: 1080,
            mips: 1,
        })
        .expect("valid texture");
    fg.import_texture(swap, ResourceState::Present, true);

    let mut prev_tex = swap;
    for idx in 0..99 {
        let next_tex = gpu
            .create_texture(&TextureDesc {
                label: "ChainTransient",
                width: 1920,
                height: 1080,
                mips: 1,
            })
            .expect("valid texture");
        fg.register_transient(next_tex, 4 * 1024 * 1024);
        fg.add_pass(RenderPassNode {
            name: "ChainPass",
            queue: if idx % 4 == 0 {
                HardwareQueue::AsyncCompute
            } else {
                HardwareQueue::Graphics
            },
            has_side_effects: false,
            accesses: vec![
                PassResourceAccess::read(prev_tex, ResourceState::ShaderResource),
                PassResourceAccess::write(next_tex, ResourceState::UnorderedAccess),
            ],
            meshlet_groups: 0,
            compute_groups: (16, 16, 1),
            trace_rays: None,
        });
        prev_tex = next_tex;
    }
    fg.add_pass(RenderPassNode {
        name: "FinalPresent",
        queue: HardwareQueue::Graphics,
        has_side_effects: true,
        accesses: vec![
            PassResourceAccess::read(prev_tex, ResourceState::ShaderResource),
            PassResourceAccess::write(swap, ResourceState::Present),
        ],
        meshlet_groups: 0,
        compute_groups: (16, 16, 1),
        trace_rays: None,
    });

    let fg_start = clock.elapsed_nanos();
    for _ in 0..50 {
        let _ = std::hint::black_box(fg.compile_with_report());
    }
    let frame_graph_100_passes_us = ((clock.elapsed_nanos() - fg_start) as f64 / 50.0) / 1_000.0;

    // 3. SCR-010: Luau script boundary + VM dispatch benchmark (average over 500 ticks).
    let mut world = World::new();
    let mut map = ActionMap::new();
    map.register_action(ActionId(1), "MoveX", ActionKind::Axis, 0.1);
    map.bind(ActionId(1), InputSource::Key(KeyCode::KeyD), 1.0);
    let raw = RawInputState::new();
    let input = map.sample_frame(&raw, 0);

    let mut vm = LuauVm::new(SandboxPolicy::default());
    vm.load_or_reload(
        "bench.luau",
        concat!(
            "function on_setup() state.e = world.spawn(vec3(0.0, 0.0, 0.0)) end\n",
            "function on_tick(dt: number) world.translate(state.e, vec3(dt, 0.0, 0.0)) end"
        ),
        &mut world,
        &input,
    )
    .expect("valid bench script");
    vm.call("on_setup", &[], &mut world, &input)
        .expect("setup succeeds");

    let scr_start = clock.elapsed_nanos();
    for _ in 0..500 {
        let _ = vm.call("on_tick", &[LuauValue::Number(0.016)], &mut world, &input);
    }
    let luau_tick_call_us = ((clock.elapsed_nanos() - scr_start) as f64 / 500.0) / 1_000.0;

    let (physics_100_bodies_step_us, bvh_1000_raycasts_us) = bench_physics_and_raycasts(&clock);
    let ai_nav_and_orca_64_us = bench_ai_nav_and_orca(&clock);

    BudgetBenchmarkReport {
        empty_frame_us,
        frame_graph_100_passes_us,
        luau_tick_call_us,
        physics_100_bodies_step_us,
        bvh_1000_raycasts_us,
        ai_nav_and_orca_64_us,
    }
}

/// Hardware GPU benchmark telemetry for `monorok-cli bench --gpu` (`GPU-001`..`GPU-011`, `PROF-002`).
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GpuBenchmarkReport {
    pub adapter_name: String,
    pub hardware_available: bool,
    pub hardware_ray_tracing: bool,
    pub dedicated_async_compute_queue: bool,
    pub dedicated_transfer_queue: bool,
    pub primary_rt_gi_ms: f32,
    pub svgf_post_ms: f32,
    pub ui_composite_ms: f32,
    pub total_gpu_ms: f32,
    pub cpu_submit_us: f64,
    pub modern_raster_gpu_ms: f32,
    pub modern_cpu_submit_us: f64,
}

/// Executes deterministic multi-light (`32` clustered punctual lights + opaque/metallic/glass
/// geometry) hardware GPU benchmarks across both `renderer` (Hardware RT + Clustered Lights + `ReSTIR` GI
/// + SVGF) and `Modern` (`Visibility64` + `Hi-Z` + GGX PBR) tiers (`PROF-002`).
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn run_gpu_benchmarks() -> GpuBenchmarkReport {
    let mut vk_gpu = Vulkan13Device::new_hardware_or_headless(false);
    let adapter_name = vk_gpu.adapter_name().to_string();
    if !vk_gpu.is_hardware_backed() {
        return GpuBenchmarkReport {
            adapter_name,
            ..GpuBenchmarkReport::default()
        };
    }

    let caps = vk_gpu.capabilities();
    let dedicated_async_compute_queue = vk_gpu.has_dedicated_async_compute_queue();
    let dedicated_transfer_queue = vk_gpu.has_dedicated_transfer_queue();

    #[cfg(any(target_os = "windows", target_os = "linux"))]
    {
        let clock = HardwareClock::new();
        let mut store = monorok_scene::EngineAssetStore::default();
        let cube_mesh = store.register_mesh(monorok_scene::RuntimeMeshAsset::unit_cube());
        let matte_mat = store.register_material(monorok_scene::RuntimeMaterialDesc {
            base_color: [0.76, 0.74, 0.70, 1.0],
            roughness: 0.62,
            ..monorok_scene::RuntimeMaterialDesc::default()
        });
        let metal_mat = store.register_material(monorok_scene::RuntimeMaterialDesc {
            base_color: [0.92, 0.78, 0.42, 1.0],
            metallic: 0.94,
            roughness: 0.14,
            ..monorok_scene::RuntimeMaterialDesc::default()
        });
        let glass_mat = store.register_material(monorok_scene::RuntimeMaterialDesc {
            base_color: [0.85, 0.95, 1.0, 0.22],
            roughness: 0.04,
            ior: 1.52,
            spectral_dispersion: 0.35,
            ..monorok_scene::RuntimeMaterialDesc::default()
        });

        let mut world = World::new();

        let floor_ent = world.spawn();
        world.transforms.insert(
            floor_ent,
            Transform {
                position: Vec3::new(0.0, -0.5, -4.0),
                rotation: Quat::IDENTITY,
                scale: Vec3::new(28.0, 1.0, 28.0),
            },
        );
        world.renderables.insert(
            floor_ent,
            Renderable {
                meshlet_asset_id: cube_mesh,
                material_slot: matte_mat,
                cast_shadows: true,
                visible: true,
                culled: false,
            },
        );

        for i in 0..36u32 {
            let e = world.spawn();
            let gx = ((i % 6) as f32 - 2.5) * 2.4;
            let gz = -((i / 6) as f32) * 2.6 - 1.5;
            let mat = match i % 5 {
                0 => glass_mat,
                1 | 2 => metal_mat,
                _ => matte_mat,
            };
            world.transforms.insert(
                e,
                Transform {
                    position: Vec3::new(gx, 0.65, gz),
                    rotation: Quat::IDENTITY,
                    scale: Vec3::splat(0.9),
                },
            );
            world.renderables.insert(
                e,
                Renderable {
                    meshlet_asset_id: cube_mesh,
                    material_slot: mat,
                    cast_shadows: true,
                    visible: true,
                    culled: false,
                },
            );
        }

        for li in 0..32u32 {
            let le = world.spawn();
            let lx = ((li % 8) as f32 - 3.5) * 2.8;
            let lz = -((li / 8) as f32) * 3.8 - 1.0;
            let hue = (li as f32) * 0.19;
            world
                .transforms
                .insert(le, Transform::from_xyz(lx, 2.4, lz));
            world.point_lights.insert(
                le,
                monorok_ecs::PointLight {
                    color: Vec3::new(
                        0.55 + 0.45 * hue.cos().abs(),
                        0.55 + 0.45 * (hue + 1.1).sin().abs(),
                        0.60 + 0.40 * (hue * 0.7).cos().abs(),
                    ),
                    intensity_lumens: 18.0,
                    range_m: 7.5,
                    source_radius_m: 0.08,
                    cast_shadows: true,
                },
            );
        }

        let env = monorok_scene::SceneEnvironment::default();
        let mut cache = monorok_render::WindowedPersistentGpuCache::initialize(&vk_gpu);

        let mut gpu_timings = monorok_core::GpuFrameTimings::default();
        let mut cpu_submit_us = 0.0;
        if caps.hardware_ray_tracing {
            store.set_force_modern_raster_tier(false);
            for f in 0..4u32 {
                let _ = cache.render_frame(
                    &mut vk_gpu,
                    &mut store,
                    &world,
                    &env,
                    None,
                    None,
                    None,
                    1.0,
                    960,
                    540,
                    (f as f32) * (1.0 / 60.0),
                    false,
                    false,
                );
            }
            let submit_started = clock.elapsed_nanos();
            let iters = 8u32;
            for f in 0..iters {
                let _ = cache.render_frame(
                    &mut vk_gpu,
                    &mut store,
                    &world,
                    &env,
                    None,
                    None,
                    None,
                    1.0,
                    960,
                    540,
                    ((4 + f) as f32) * (1.0 / 60.0),
                    false,
                    false,
                );
            }
            cpu_submit_us =
                ((clock.elapsed_nanos() - submit_started) as f64 / f64::from(iters)) / 1_000.0;
            gpu_timings = cache.last_gpu_timings();
        }

        store.set_force_modern_raster_tier(true);
        for f in 0..4u32 {
            let _ = cache.render_frame(
                &mut vk_gpu,
                &mut store,
                &world,
                &env,
                None,
                None,
                None,
                1.0,
                960,
                540,
                (f as f32) * (1.0 / 60.0),
                false,
                false,
            );
        }
        let t_mod = clock.elapsed_nanos();
        let mod_iters = 8u32;
        for f in 0..mod_iters {
            let _ = cache.render_frame(
                &mut vk_gpu,
                &mut store,
                &world,
                &env,
                None,
                None,
                None,
                1.0,
                960,
                540,
                ((4 + f) as f32) * (1.0 / 60.0),
                false,
                false,
            );
        }
        let modern_cpu_submit_us =
            ((clock.elapsed_nanos() - t_mod) as f64 / f64::from(mod_iters)) / 1_000.0;
        let mod_timings = cache.last_gpu_timings();

        GpuBenchmarkReport {
            adapter_name,
            hardware_available: true,
            hardware_ray_tracing: caps.hardware_ray_tracing,
            dedicated_async_compute_queue,
            dedicated_transfer_queue,
            primary_rt_gi_ms: gpu_timings.primary_or_vis_ms,
            svgf_post_ms: gpu_timings.denoise_or_hiz_ms + gpu_timings.post_or_shade_ms,
            ui_composite_ms: gpu_timings.ui_composite_ms,
            total_gpu_ms: gpu_timings.total_gpu_ms,
            cpu_submit_us,
            modern_raster_gpu_ms: mod_timings.total_gpu_ms,
            modern_cpu_submit_us,
        }
    }

    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    {
        GpuBenchmarkReport {
            adapter_name,
            hardware_available: true,
            hardware_ray_tracing: caps.hardware_ray_tracing,
            dedicated_async_compute_queue,
            dedicated_transfer_queue,
            ..GpuBenchmarkReport::default()
        }
    }
}

fn bench_ai_nav_and_orca(clock: &HardwareClock) -> f64 {
    let hf = monorok::physics::HeightFieldCollider::new(12, 12, 2.0, &[0.0; 144]);
    let nav = monorok::ai::NavMesh::build_from_heightfield(
        &hf,
        &monorok::ai::NavMeshBuildConfig::default(),
    );
    let mut scratch = monorok::ai::NavPathScratch::default();
    let mut out_path = monorok::ai::NavPath::default();
    let mut crowd = monorok::ai::CrowdSimulator::new(3.0);
    for k in 0..64u32 {
        let ang = (k as f32) * (std::f32::consts::TAU / 64.0);
        let start = Vec3::new(ang.cos() * 9.0, 0.0, ang.sin() * 9.0);
        crowd.add_agent(None, start, 0.35, 3.5);
        crowd.set_agent_goal(k as usize, -start, 0.2);
    }
    let _ = nav.find_path_into(
        Vec3::new(-9.0, 0.0, -9.0),
        Vec3::new(9.0, 0.0, 9.0),
        &mut scratch,
        &mut out_path,
    );
    crowd.step(1.0 / 60.0);

    let ai_start = clock.elapsed_nanos();
    for _ in 0..50 {
        let _ = std::hint::black_box(nav.find_path_into(
            Vec3::new(-9.0, 0.0, -9.0),
            Vec3::new(9.0, 0.0, 9.0),
            &mut scratch,
            &mut out_path,
        ));
        crowd.step(1.0 / 60.0);
    }
    ((clock.elapsed_nanos() - ai_start) as f64 / 50.0) / 1_000.0
}

fn bench_physics_and_raycasts(clock: &HardwareClock) -> (f64, f64) {
    let mut phys = monorok::physics::PhysicsWorld::new();
    phys.add_body(monorok::physics::RigidBodyDesc {
        position: Vec3::new(0.0, -1.0, 0.0),
        velocity: Vec3::ZERO,
        half_extents: Vec3::new(60.0, 1.0, 60.0),
        inv_mass: 0.0,
        restitution: 0.15,
        friction: 0.7,
    });
    for i in 0..99u32 {
        let gx = ((i % 10) as f32) * 1.4 - 6.3;
        let gz = ((i / 10) as f32) * 1.4 - 6.3;
        let gy = 0.6 + ((i % 3) as f32) * 1.1;
        phys.add_body(monorok::physics::RigidBodyDesc {
            position: Vec3::new(gx, gy, gz),
            velocity: Vec3::new(0.2, -0.5, -0.1),
            half_extents: Vec3::splat(0.45),
            inv_mass: 1.0,
            restitution: 0.2,
            friction: 0.6,
        });
    }
    let _ = phys.step_deterministic(1.0 / 60.0);
    let phy_start = clock.elapsed_nanos();
    for _ in 0..20 {
        let _ = std::hint::black_box(phys.step_deterministic(1.0 / 60.0));
    }
    let physics_100_bodies_step_us = ((clock.elapsed_nanos() - phy_start) as f64 / 20.0) / 1_000.0;

    let ray_start = clock.elapsed_nanos();
    for i in 0..1_000u32 {
        let ox = ((i % 25) as f32) * 0.6 - 7.2;
        let oz = ((i / 25) as f32) * 0.35 - 7.0;
        let _ = std::hint::black_box(phys.cast_ray(Vec3::new(ox, 10.0, oz), Vec3::NEG_Y, 20.0));
    }
    let bvh_1000_raycasts_us = ((clock.elapsed_nanos() - ray_start) as f64) / 1_000.0;
    (physics_100_bodies_step_us, bvh_1000_raycasts_us)
}
