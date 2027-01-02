use super::*;
use monorok_ecs::{PreviousTransform, Renderable};
use monorok_math::Quat;
use monorok_scene::RuntimeMeshAsset;

#[test]
fn mesh_cull_meta_table_dense_and_sparse_high_ids_with_inline_lods() {
    let mut store = EngineAssetStore::default();
    let low_id = store.register_mesh(RuntimeMeshAsset::cuboid(2.0, 2.0, 2.0));
    let lod1_id = store.register_mesh(RuntimeMeshAsset::cuboid(2.0, 2.0, 2.0));
    let high_id = 0x7FFF_0007;
    store.insert_mesh(high_id, RuntimeMeshAsset::cuboid(4.0, 4.0, 4.0));

    let mut table = MeshCullMetaTable::default();
    table.insert_from_store(low_id, 0, &store);
    table.insert_from_store(lod1_id, 1, &store);
    table.insert_from_store(high_id, 2, &store);
    table.set_inline_lod_steps(
        low_id,
        &[MeshLodSlotStep {
            min_distance_m: 15.0,
            target_slot: 1,
        }],
    );

    assert!(table.dense_len() <= 16);
    assert_eq!(table.sparse_len(), 1);
    assert_eq!(table.get_slot(low_id), Some(0));
    assert_eq!(table.get_slot(lod1_id), Some(1));
    assert_eq!(table.get_slot(high_id), Some(2));
    assert_eq!(table.get_slot(0x7FFF_9999), None);

    let meta = table.get(low_id).expect("low_id meta");
    assert_eq!(meta.resolve_inline_lod_slot(5.0), (0, false));
    assert_eq!(meta.resolve_inline_lod_slot(15.0), (1, true));
    assert_eq!(meta.resolve_inline_lod_slot(42.0), (1, true));

    table.clear();
    assert_eq!(table.get_slot(low_id), None);
    assert_eq!(table.get_slot(high_id), None);
}

#[test]
fn inverse_transpose_3x3_rows_fast_path_and_non_uniform_scale() {
    let translated = [
        [1.0, 0.0, 0.0, 12.0],
        [0.0, 1.0, 0.0, -4.0],
        [0.0, 0.0, 1.0, 9.5],
    ];
    assert_eq!(inverse_transpose_3x3_rows(translated), IDENTITY_3X4);

    let scaled = [
        [2.0, 0.0, 0.0, 1.0],
        [0.0, 4.0, 0.0, 2.0],
        [0.0, 0.0, 0.5, 3.0],
    ];
    let n = inverse_transpose_3x3_rows(scaled);
    assert!((n[0][0] - 0.5).abs() < 1e-6);
    assert!((n[1][1] - 0.25).abs() < 1e-6);
    assert!((n[2][2] - 2.0).abs() < 1e-6);
}

#[test]
#[allow(clippy::too_many_lines)]
fn parallel_prepared_frame_scene_is_bit_identical_to_sequential() {
    let mut store = EngineAssetStore::default();
    let mesh_a = store.register_mesh(RuntimeMeshAsset::unit_cube());
    let mesh_a_lod = store.register_mesh(RuntimeMeshAsset::unit_cube());
    let mesh_b = store.register_mesh(RuntimeMeshAsset::cuboid(2.0, 2.0, 2.0));
    store.register_mesh_lod_chain(
        mesh_a,
        vec![monorok_scene::MeshLodStep {
            min_distance_m: 18.0,
            mesh_asset_id: mesh_a_lod,
        }],
    );

    let mut meta_table = MeshCullMetaTable::default();
    for (slot, (&mesh_id, _)) in store.meshes().iter().enumerate() {
        meta_table.insert_from_store(mesh_id, slot as u32, &store);
    }

    let mut world = World::new();
    world.tick = 10;

    // Spawn 320 entities spanning in-frustum, behind-camera, far-left/right, shadow-kept,
    // moving, static, rotated/scaled, LOD-switched, and wind-sheared cases.
    for i in 0..320u32 {
        let e = world.spawn();
        let col = (i % 20) as f32 - 10.0;
        let row = (i / 20) as f32;
        let z = if i % 5 == 0 {
            // Behind camera (some within shadow radius, some far behind)
            4.0 + row * 5.0
        } else {
            // In front of camera at various distances & lateral offsets
            -(3.0 + row * 3.5)
        };
        let x = col * 3.2;
        let y = ((i % 7) as f32 - 3.0) * 1.4;
        let scale = Vec3::new(
            1.0 + (i % 3) as f32 * 0.35,
            1.0 + ((i + 1) % 3) as f32 * 0.25,
            1.0,
        );
        let rot = Quat::from_axis_angle(Vec3::Y, (i as f32) * 0.13);
        let curr_tr = Transform {
            position: Vec3::new(x, y, z),
            rotation: rot,
            scale,
        };
        let prev_tr = if i % 3 == 0 {
            Transform {
                position: curr_tr.position + Vec3::new(0.25, -0.1, 0.05),
                rotation: rot,
                scale,
            }
        } else {
            curr_tr
        };
        world.transforms.insert_tracked(e, curr_tr, world.tick);
        world
            .previous_transforms
            .insert_tracked(e, PreviousTransform(prev_tr), world.tick);
        world.renderables.insert_tracked(
            e,
            Renderable {
                meshlet_asset_id: if i % 2 == 0 { mesh_a } else { mesh_b },
                material_slot: 0,
                cast_shadows: i % 4 != 0,
                visible: i % 29 != 0,
                culled: i % 37 == 0,
            },
            world.tick,
        );
        if i % 6 == 0 {
            world.insert_custom(
                e,
                WindShear {
                    shear_xz: [0.12, -0.08],
                    prev_shear_xz: [0.10, -0.06],
                    base_y: y - 0.5,
                },
            );
        }
    }

    let env = SceneEnvironment {
        camera_eye: Vec3::new(0.0, 2.0, 0.0),
        camera_target: Vec3::new(0.0, 1.5, -10.0),
        fov_y_degrees: 60.0,
        ..SceneEnvironment::default()
    };
    let basis = PreparedCameraBasis::from_env(&env, 1280, 720);

    let mut seq_scene = PreparedFrameScene::with_capacity(320);
    let mut par_scene = PreparedFrameScene::with_capacity(320);

    let seq_cfg = FramePrepConfig {
        interpolation_alpha: 0.65,
        time_seconds: 1.5,
        max_instances: 8_192,
        reserved_terrain_capacity: 2_048,
        keep_rt_shadow_casters: true,
        rt_shadow_cull_distance_m: 55.0,
        near_z: 0.04,
        parallel_threshold: usize::MAX,
        compute_normal_matrices: true,
    };
    let par_cfg = FramePrepConfig {
        parallel_threshold: 64,
        ..seq_cfg
    };

    // Run two consecutive frames to test both cold and warm `static_3x4_cache` parity.
    for frame in 0..2 {
        let t = 1.5 + (frame as f32) * 0.016;
        seq_scene.prepare(
            &store,
            &world,
            &meta_table,
            &env,
            &basis,
            FramePrepConfig {
                time_seconds: t,
                ..seq_cfg
            },
        );
        par_scene.prepare(
            &store,
            &world,
            &meta_table,
            &env,
            &basis,
            FramePrepConfig {
                time_seconds: t,
                ..par_cfg
            },
        );

        assert!(!seq_scene.used_parallel);
        assert!(
            !seq_scene.instances.is_empty(),
            "scene should produce visible instances"
        );
        assert!(
            seq_scene.culled_instances > 0,
            "scene should cull out-of-frustum entities"
        );
        assert!(
            seq_scene.lod_switches > 0,
            "scene should exercise LOD switches"
        );
        assert_eq!(seq_scene.culled_instances, par_scene.culled_instances);
        assert_eq!(seq_scene.lod_switches, par_scene.lod_switches);
        assert_eq!(seq_scene.instances.len(), par_scene.instances.len());
        assert_eq!(
            seq_scene.normal_matrices.len(),
            par_scene.normal_matrices.len()
        );

        for (idx, (si, pi)) in seq_scene
            .instances
            .iter()
            .zip(par_scene.instances.iter())
            .enumerate()
        {
            assert_eq!(si.mesh_index, pi.mesh_index, "mesh_index mismatch at {idx}");
            assert_eq!(
                si.material_index, pi.material_index,
                "material_index mismatch at {idx}"
            );
            assert_eq!(si.custom_id, pi.custom_id, "custom_id mismatch at {idx}");
            assert_eq!(
                si.cast_shadows, pi.cast_shadows,
                "cast_shadows mismatch at {idx}"
            );
            assert_eq!(
                si.force_opaque, pi.force_opaque,
                "force_opaque mismatch at {idx}"
            );
            for row in 0..3 {
                for col in 0..4 {
                    assert_eq!(
                        si.transform_3x4[row][col].to_bits(),
                        pi.transform_3x4[row][col].to_bits(),
                        "transform_3x4 bit mismatch at inst {idx} [{row}][{col}]"
                    );
                    assert_eq!(
                        si.prev_transform_3x4[row][col].to_bits(),
                        pi.prev_transform_3x4[row][col].to_bits(),
                        "prev_transform_3x4 bit mismatch at inst {idx} [{row}][{col}]"
                    );
                    assert_eq!(
                        seq_scene.normal_matrices[idx][row][col].to_bits(),
                        par_scene.normal_matrices[idx][row][col].to_bits(),
                        "normal_matrices bit mismatch at inst {idx} [{row}][{col}]"
                    );
                }
            }
        }
    }
}
