use super::*;

#[test]
fn auto_lod_chain_and_live_3d_vfx_emitters_work_deterministically() {
    let mut store = EngineAssetStore::default();
    let hi_sphere = RuntimeMeshAsset::uv_sphere(1.0, 24, 16);
    let hi_tris = hi_sphere.indices.len() / 3;
    let base_id = store.register_mesh(hi_sphere);
    let lod_ids = store.build_auto_lod_chain(base_id, &[(20.0, 0.45), (50.0, 0.18)]);
    assert_eq!(lod_ids.len(), 2);
    let lod1_tris = store.meshes().get(&lod_ids[0]).unwrap().indices.len() / 3;
    let lod2_tris = store.meshes().get(&lod_ids[1]).unwrap().indices.len() / 3;
    assert!(lod1_tris < hi_tris);
    assert!(lod2_tris <= lod1_tris);
    assert_eq!(store.resolve_mesh_lod(base_id, 5.0), base_id);
    assert_eq!(store.resolve_mesh_lod(base_id, 25.0), lod_ids[0]);
    assert_eq!(store.resolve_mesh_lod(base_id, 75.0), lod_ids[1]);

    let em = store.spawn_vfx_emitter(RuntimeVfxEmitterDesc::sparks(Vec3::new(0.0, 1.5, -4.0), 1));
    assert_eq!(store.emit_vfx_burst(em, 24), 24);
    store.step_vfx_emitters(1.0 / 60.0);
    assert!(store.active_vfx_particle_count() >= 24);

    let mut direct = Vec::new();
    store.emit_terrain_and_foliage_instances(
        Vec3::new(0.0, 1.5, 2.0),
        Vec3::NEG_Z,
        0.032,
        0.016,
        512,
        &mut direct,
    );
    assert!(direct
        .iter()
        .any(|d| d.mesh_asset_id == EngineAssetStore::VFX_QUAD_MESH_ID));

    // Verify 65K GPU VFX pool engagement bypasses CPU per-particle loops & CPU instance expansion!
    let mut gpu_store = EngineAssetStore::default();
    gpu_store.set_gpu_vfx_engaged(true);
    let mut big_desc = RuntimeVfxEmitterDesc::sparks(Vec3::new(0.0, 2.0, -3.0), 1);
    big_desc.max_particles = 65_536;
    let big_em = gpu_store.spawn_vfx_emitter(big_desc);
    assert_eq!(gpu_store.emit_vfx_burst(big_em, 50_000), 50_000);
    gpu_store.step_vfx_emitters(1.0 / 60.0);
    direct.clear();
    gpu_store.emit_terrain_and_foliage_instances(
        Vec3::new(0.0, 1.5, 2.0),
        Vec3::NEG_Z,
        0.032,
        0.016,
        512,
        &mut direct,
    );
    assert!(
        direct.is_empty(),
        "expected zero CPU DirectGpuInstanceDesc expansion when GPU VFX pool is engaged"
    );
    let mut cmds = Vec::new();
    let (dt_drained, pool_limit, reset_flag) = gpu_store.drain_gpu_vfx_emitter_cmds_into(&mut cmds);
    assert!(dt_drained > 0.0);
    assert_eq!(pool_limit, 65_536);
    assert!(reset_flag);
    assert_eq!(cmds.len(), 1);
    assert!(cmds[0].pool_range[3] >= 50_000);
}

#[test]
fn deformable_mesh_slice_and_in_place_mutators_zero_alloc_and_swap_prev() {
    let mut store = EngineAssetStore::default();
    let mesh_id = store.register_mesh(RuntimeMeshAsset {
        positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        normals: vec![[0.0, 0.0, 1.0]; 3],
        uvs: vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
        indices: vec![0, 1, 2],
        deformable: true,
    });

    // Owned update rejects mismatched normal lengths cleanly.
    assert!(!store.update_deformable_mesh(
        mesh_id,
        vec![[0.0, 0.0, 0.0]; 3],
        vec![[0.0, 1.0, 0.0]; 2],
    ));
    assert!(!store.update_deformable_mesh_slices(
        mesh_id,
        &[[0.0, 0.0, 0.0]; 3],
        &[[0.0, 1.0, 0.0]; 2],
    ));

    let pos_ptr_0 = store.meshes().get(&mesh_id).unwrap().positions.as_ptr();
    let prev_ptr_0 = store.prev_deformable_positions(mesh_id).unwrap().as_ptr();

    let p1 = [[2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [2.0, 1.0, 0.0]];
    let n1 = [[0.0, 1.0, 0.0]; 3];
    assert!(store.update_deformable_mesh_slices(mesh_id, &p1, &n1));
    assert_eq!(
        store.meshes().get(&mesh_id).unwrap().positions.as_ptr(),
        pos_ptr_0
    );
    assert_eq!(
        store.prev_deformable_positions(mesh_id).unwrap().as_ptr(),
        prev_ptr_0
    );
    assert_eq!(
        store.prev_deformable_positions(mesh_id).unwrap(),
        &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    );
    assert_eq!(store.meshes().get(&mesh_id).unwrap().positions, p1);
    assert!(store.mesh_bounding_sphere(mesh_id).0.x > 1.5);

    // Repeated slice updates deduplicate dirty IDs and never reallocate.
    let p2 = [[4.0, 0.0, 0.0], [5.0, 0.0, 0.0], [4.0, 1.0, 0.0]];
    assert!(store.update_deformable_mesh_slices(mesh_id, &p2, &n1));
    assert_eq!(store.prev_deformable_positions(mesh_id).unwrap(), &p1);
    assert_eq!(store.take_dirty_deformable_meshes(), vec![mesh_id]);
    assert!(!store.take_deformable_full_rebuild(mesh_id));
}

#[test]
fn deformable_mesh_in_place_mutator_uv_colors_and_remove_cleanup() {
    let mut store = EngineAssetStore::default();
    let p2 = [[4.0, 0.0, 0.0], [5.0, 0.0, 0.0], [4.0, 1.0, 0.0]];
    let n1 = [[0.0, 1.0, 0.0]; 3];
    let mesh_id = store.register_mesh(RuntimeMeshAsset {
        positions: p2.to_vec(),
        normals: n1.to_vec(),
        uvs: vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
        indices: vec![0, 1, 2],
        deformable: true,
    });
    let pos_ptr_0 = store.meshes().get(&mesh_id).unwrap().positions.as_ptr();
    let prev_ptr_0 = store.prev_deformable_positions(mesh_id).unwrap().as_ptr();

    // In-place mutator swaps previous positions, updates bounds, packs colors, and stays zero-alloc once warmed up.
    assert!(
        store.mutate_deformable_mesh_in_place(mesh_id, |pos, nrm, uvs, cols| {
            for p in pos.iter_mut() {
                p[0] += 10.0;
            }
            nrm.fill([1.0, 0.0, 0.0]);
            uvs[0] = [0.5, 0.5];
            cols.extend_from_slice(&[[1.0, 0.25, 0.0, 1.0]; 3]);
        })
    );
    assert_eq!(store.prev_deformable_positions(mesh_id).unwrap(), &p2);
    assert!((store.meshes().get(&mesh_id).unwrap().positions[0][0] - 14.0).abs() < 1e-5);
    assert!(store.mesh_bounding_sphere(mesh_id).0.x > 13.0);
    assert!(store.take_deformable_full_rebuild(mesh_id));
    let col_ptr_warm = store.deformable_vertex_colors(mesh_id).unwrap().as_ptr();

    // Second in-place mutation reuses positions, prev, and packed color buffers with zero realloc.
    assert!(
        store.mutate_deformable_mesh_in_place(mesh_id, |pos, _nrm, _uvs, cols| {
            for p in pos.iter_mut() {
                p[1] += 2.0;
            }
            cols.extend_from_slice(&[[0.5, 0.5, 1.0, 1.0]; 3]);
        })
    );
    assert_eq!(
        store.meshes().get(&mesh_id).unwrap().positions.as_ptr(),
        pos_ptr_0
    );
    assert_eq!(
        store.prev_deformable_positions(mesh_id).unwrap().as_ptr(),
        prev_ptr_0
    );
    assert_eq!(
        store.deformable_vertex_colors(mesh_id).unwrap().as_ptr(),
        col_ptr_warm
    );

    // Slice UV + linear RGBA update reuses buffers and sets full rebuild flag.
    let p3 = [[6.0, 0.0, 0.0], [7.0, 0.0, 0.0], [6.0, 1.0, 0.0]];
    let uv3 = [[0.2, 0.3], [0.4, 0.5], [0.6, 0.7]];
    let c3 = [[0.2, 0.4, 0.6, 0.8]; 3];
    assert!(store.update_deformable_mesh_with_uvs_and_colors_slices(mesh_id, &p3, &n1, &uv3, &c3));
    assert_eq!(
        store.deformable_vertex_colors(mesh_id).unwrap().as_ptr(),
        col_ptr_warm
    );
    assert_eq!(
        store.deformable_vertex_colors(mesh_id).unwrap()[0],
        EngineAssetStore::pack_linear_rgba_vertex_color(c3[0])
    );
    assert!(store.take_deformable_full_rebuild(mesh_id));

    // remove_mesh cleans up gpu_skin_streams without leaking.
    assert!(store.register_gpu_skin_stream(
        mesh_id,
        p3.to_vec(),
        n1.to_vec(),
        uv3.to_vec(),
        vec![[0, 0, 0, 0]; 3],
        vec![[1.0, 0.0, 0.0, 0.0]; 3],
    ));
    assert!(store.gpu_skin_stream(mesh_id).is_some());
    assert!(store.remove_mesh(mesh_id));
    assert!(store.gpu_skin_stream(mesh_id).is_none());
    assert_eq!(store.take_dirty_deformable_meshes(), Vec::<u32>::new());
}

#[cfg(feature = "animation")]
#[test]
fn gpu_compute_skinning_skips_cpu_vertex_loop_while_updating_palettes_and_bounds() {
    let mut store = EngineAssetStore::default();
    let bind_pos = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let mesh_id = store.register_mesh(RuntimeMeshAsset {
        positions: bind_pos.clone(),
        normals: vec![[0.0, 0.0, 1.0]; 3],
        uvs: vec![[0.0, 0.0]; 3],
        indices: vec![0, 1, 2],
        deformable: true,
    });

    let mut skel = monorok_anim::Skeleton::new();
    let root = skel
        .add_joint(
            "root",
            None,
            monorok_ecs::Transform::IDENTITY,
            monorok_math::Mat4::IDENTITY,
        )
        .unwrap();
    let mut clip = monorok_anim::AnimationClip::new("slide", 1.0);
    clip.tracks.push(monorok_anim::BoneTrack {
        bone: root,
        translations: vec![
            monorok_anim::Keyframe {
                time_sec: 0.0,
                value: Vec3::ZERO,
            },
            monorok_anim::Keyframe {
                time_sec: 1.0,
                value: Vec3::new(10.0, 0.0, 0.0),
            },
        ],
        rotations: Vec::new(),
    });
    let bind_vertices: Vec<monorok_anim::SkinVertex> = bind_pos
        .iter()
        .map(|&p| monorok_anim::SkinVertex {
            bind_position: Vec3::new(p[0], p[1], p[2]),
            bone_indices: [0, 0, 0, 0],
            bone_weights: [1.0, 0.0, 0.0, 0.0],
        })
        .collect();
    store.register_skinned_rig(RuntimeSkinnedRig {
        mesh_asset_id: mesh_id,
        bind_vertices,
        bind_normals: vec![Vec3::Z; 3],
        skeleton: skel,
        clips: vec![clip],
        active_clip: 0,
        playback_speed: 1.0,
        looping: true,
        playing: true,
        time_sec: 0.0,
        dual_buffer: monorok_anim::DualSkinnedMeshBuffer::with_vertex_count(3),
    });

    // Default `use_gpu_compute_skinning == true` skips CPU vertex mutation while updating palette + bounds.
    assert!(store.gpu_compute_skinning_enabled());
    assert_eq!(store.step_all_skinned_rigs(0.5), 1);
    assert_eq!(store.meshes().get(&mesh_id).unwrap().positions, bind_pos);
    let stream = store.gpu_skin_stream(mesh_id).unwrap();
    assert_eq!(stream.curr_bones.len(), 1);
    assert!((stream.curr_bones[0][3][0] - 5.0).abs() < 1e-4);
    assert!(store.mesh_bounding_sphere(mesh_id).0.x > 4.5);

    // Disabling GPU compute skinning engages CPU vertex skinning.
    store.set_gpu_compute_skinning_enabled(false);
    assert_eq!(store.step_all_skinned_rigs(0.25), 1);
    assert!((store.meshes().get(&mesh_id).unwrap().positions[0][0] - 7.5).abs() < 1e-4);

    // Removing the mesh cleans up both skinned_rigs and gpu_skin_streams.
    assert!(store.remove_mesh(mesh_id));
    assert_eq!(store.skinned_rig_count(), 0);
    assert!(store.gpu_skin_stream(mesh_id).is_none());
}
