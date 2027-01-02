use crate::frame_prep::{
    resolve_static_3x4_cached, MeshCullMeta, MeshCullMetaTable, Static3x4CacheEntry,
};
use monorok_math::Vec3;

#[test]
fn static_3x4_cache_invalidates_same_tick_transform_mutation() {
    let mut world = monorok_ecs::World::new();
    let tr_a = monorok_ecs::Transform::from_position(Vec3::new(1.0, 2.0, 3.0));
    let e = world.spawn();
    world.transforms.insert_tracked(e, tr_a, world.tick);
    world
        .previous_transforms
        .insert_tracked(e, monorok_ecs::PreviousTransform(tr_a), world.tick);

    let mut cache: Vec<Static3x4CacheEntry> = Vec::new();
    let tick_before = world.transforms.changed_tick(e).unwrap_or(u64::MAX);
    let mat_a = resolve_static_3x4_cached(&mut cache, e, tick_before, tr_a);
    assert!((mat_a[0][3] - 1.0).abs() < 1e-6);
    assert!((mat_a[1][3] - 2.0).abs() < 1e-6);
    assert!((mat_a[2][3] - 3.0).abs() < 1e-6);

    let tr_b = monorok_ecs::Transform::from_position(Vec3::new(4.5, -1.25, 9.75));
    world.transforms.insert_tracked(e, tr_b, world.tick);
    world
        .previous_transforms
        .insert_tracked(e, monorok_ecs::PreviousTransform(tr_b), world.tick);
    let tick_after = world.transforms.changed_tick(e).unwrap_or(u64::MAX);
    assert_eq!(
        tick_before, tick_after,
        "same-tick mutation preserves changed_tick"
    );

    let mat_b = resolve_static_3x4_cached(&mut cache, e, tick_after, tr_b);
    assert!((mat_b[0][3] - 4.5).abs() < 1e-6);
    assert!((mat_b[1][3] - (-1.25)).abs() < 1e-6);
    assert!((mat_b[2][3] - 9.75).abs() < 1e-6);
}

#[test]
fn mesh_slot_table_handles_reserved_high_ids_without_8gib_oom() {
    let mut table = MeshCullMetaTable::default();
    let mk = |gpu_slot| MeshCullMeta {
        gpu_slot,
        ..MeshCullMeta::EMPTY
    };
    table.insert_meta(0, mk(0));
    table.insert_meta(42, mk(1));
    table.insert_meta(0x7FFF_0000, mk(2));
    table.insert_meta(0x7FFF_0001, mk(3));
    table.insert_meta(0x7FFF_0002, mk(4));

    // Dense backing array must remain tiny (bounded by low IDs < 65_536), never ~8 GiB!
    assert_eq!(table.dense_len(), 43);
    assert_eq!(table.sparse_len(), 3);
    assert_eq!(table.get_slot(0), Some(0));
    assert_eq!(table.get_slot(42), Some(1));
    assert_eq!(table.get_slot(41), None);
    assert_eq!(table.get_slot(0x7FFF_0000), Some(2));
    assert_eq!(table.get_slot(0x7FFF_0001), Some(3));
    assert_eq!(table.get_slot(0x7FFF_0002), Some(4));
    assert_eq!(table.get_slot(0x7FFF_0003), None);

    table.clear();
    assert_eq!(table.get_slot(0), None);
    assert_eq!(table.get_slot(0x7FFF_0000), None);
}

#[cfg(all(
    feature = "backend-vulkan",
    feature = "shaders",
    any(target_os = "windows", target_os = "linux")
))]
#[test]
#[allow(clippy::too_many_lines)]
fn windowed_gpu_cache_wires_aaa_passes_and_forwards_scene_inputs() {
    let compiler = monorok_shader::SlangCompiler::discover_fast();
    if !compiler.is_available() {
        return;
    }
    let Some(mut gpu) = monorok_rhi_vk::Vulkan13Device::try_new_hardware(true) else {
        return;
    };
    if !monorok_rhi::GraphicsDevice::capabilities(&gpu).hardware_ray_tracing {
        return;
    }

    let mut cache = super::WindowedPersistentGpuCache::initialize(&gpu);
    let mut store = monorok_scene::EngineAssetStore::default();
    let grass_mesh = monorok_scene::RuntimeMeshAsset {
        positions: vec![[-0.2, 0.0, -2.0], [0.2, 0.0, -2.0], [0.0, 0.9, -2.0]],
        normals: vec![[0.0, 0.2, 0.98]; 3],
        uvs: vec![[0.0, 1.0], [1.0, 1.0], [0.5, 0.0]],
        indices: vec![0, 1, 2],
        deformable: true,
    };
    let grass_id = store.register_mesh(grass_mesh);
    store.register_foliage_wind_stream(monorok_scene::asset_store::FoliageWindMeshStream {
        mesh_id: grass_id,
        bind_vertices: vec![
            monorok_rhi::GpuFoliageBindVertex {
                position: [-0.2, 0.0, -2.0],
                u: 0.0,
                normal: [0.0, 0.2, 0.98],
                v: 1.0,
                bend_weight: 0.0,
                branch_phase: 0.0,
                leaf_flutter: 0.0,
                packed_color: 0xFFFF_FFFF,
            },
            monorok_rhi::GpuFoliageBindVertex {
                position: [0.2, 0.0, -2.0],
                u: 1.0,
                normal: [0.0, 0.2, 0.98],
                v: 1.0,
                bend_weight: 0.0,
                branch_phase: 0.0,
                leaf_flutter: 0.0,
                packed_color: 0xFFFF_FFFF,
            },
            monorok_rhi::GpuFoliageBindVertex {
                position: [0.0, 0.9, -2.0],
                u: 0.5,
                normal: [0.0, 0.2, 0.98],
                v: 0.0,
                bend_weight: 1.0,
                branch_phase: 0.25,
                leaf_flutter: 0.4,
                packed_color: 0xFFFF_FFFF,
            },
        ],
        stiffness: 1.0,
        mesh_phase: 0.1,
        bend_scale: 0.35,
    });
    store.set_fog_volumes(vec![monorok_rhi::GpuFogVolume::sphere(
        monorok_core::Vec3::new(0.0, 1.0, -2.5),
        3.0,
        [0.85, 0.90, 0.95],
        0.05,
        [0.02, 0.04, 0.06],
        0.65,
    )]);
    store.set_anomaly_gust_centers(vec![monorok_scene::asset_store::AnomalyGustCenter {
        position: Vec3::new(0.0, 0.5, -2.0),
        radius_m: 4.0,
        strength: 1.2,
        phase_rad: 0.6,
        swirl_weight: 0.25,
    }]);

    let mut world = monorok_ecs::World::new();
    let e = world.spawn();
    world.transforms.insert(e, monorok_ecs::Transform::IDENTITY);
    world.previous_transforms.insert(
        e,
        monorok_ecs::PreviousTransform(monorok_ecs::Transform::IDENTITY),
    );
    world.renderables.insert(
        e,
        monorok_ecs::Renderable {
            meshlet_asset_id: grass_id,
            material_slot: 0,
            visible: true,
            culled: false,
            cast_shadows: true,
        },
    );

    let env = monorok_scene::SceneEnvironment {
        camera_eye: Vec3::new(0.0, 1.0, 2.0),
        camera_target: Vec3::new(0.0, 0.4, -2.0),
        rain_wetness_override: 0.9,
        puddle_coverage_override: 0.7,
        wind_velocity: [2.5, 1.2],
        wind_gust_strength: 0.8,
        ..monorok_scene::SceneEnvironment::default()
    };

    let out = cache.render_frame(
        &mut gpu, &mut store, &world, &env, None, None, None, 1.0, 64, 64, 1.0, false, true,
    );
    assert!(
        matches!(out, crate::gpu_runtime::FrameOutcome::ReadbackRgba(ref px) if px.len() == 64 * 64 * 4)
    );
    let pipe = cache.pipeline.as_ref().expect("RT pipeline built");
    assert!(pipe.has_sky_lut());
    assert!(pipe.has_temporal_reproject());
    assert!(pipe.has_rt_froxel_fog());
    assert!(pipe.has_dual_kawase_bloom());
    assert!(pipe.has_foliage_wind());
    assert_eq!(pipe.fog_volumes().len(), 1);
}
