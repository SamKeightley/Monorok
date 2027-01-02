use monorok_core::{JobPool, Quat, StableId, Vec3};

use crate::*;

#[derive(Clone, Copy, Debug, PartialEq)]
struct Health {
    hp: i32,
}

fn build_seeded_world() -> (World, DeterministicSchedule) {
    let mut world = World::new();
    let e = world.spawn();
    world
        .transforms
        .insert(e, Transform::from_xyz(2.0, 10.0, -8.0));
    world
        .velocities
        .insert(e, Velocity::from_linear(Vec3::new(0.5, 0.0, 0.0)));
    world.physics_bodies.insert(
        e,
        PhysicsBody {
            mode: RigidBodyMode::Dynamic,
            mass: 10.0,
            restitution: 0.25,
            grounded: false,
            sleeping: false,
        },
    );
    world.renderables.insert(
        e,
        Renderable {
            meshlet_asset_id: 1,
            material_slot: 0,
            cast_shadows: true,
            visible: true,
            culled: false,
        },
    );

    let mut schedule = DeterministicSchedule::new();
    schedule
        .add_system(CapturePreviousTransformSystem)
        .add_system(PhysicsIntegrationSystem)
        .add_system(AcousticOcclusionSystem::default())
        .add_system(RenderCullAndSortSystem::default());
    (world, schedule)
}

#[test]
fn dual_worlds_produce_identical_fnv64_digest() {
    let (mut world_a, mut sched_a) = build_seeded_world();
    let (mut world_b, mut sched_b) = build_seeded_world();

    for _ in 0..180 {
        sched_a.step(&mut world_a, 1.0 / 60.0);
        sched_b.step(&mut world_b, 1.0 / 60.0);
    }

    assert_eq!(world_a.state_hash(), world_b.state_hash());
}

#[test]
fn command_buffer_custom_components_and_change_detection_work_together() {
    let mut world = World::new();
    let mut cmd = CommandBuffer::new();
    cmd.spawn_with(|w, e| {
        w.transforms
            .insert_tracked(e, Transform::from_xyz(1.0, 2.0, 3.0), 1);
        w.insert_custom(e, Health { hp: 100 });
    });
    cmd.apply(&mut world);
    assert_eq!(world.entity_count(), 1);

    let e = world.entities().next().unwrap();
    assert_eq!(
        world.entity(e).unwrap().custom::<Health>(),
        Some(&Health { hp: 100 })
    );
    assert_eq!(world.transforms.iter_changed_since(0).count(), 1);
    assert_eq!(world.transforms.iter_changed_since(1).count(), 0);

    world.tick = 5;
    world.transforms.get_mut_tracked(e, 5).unwrap().position.x = 9.0;
    assert_eq!(world.transforms.iter_changed_since(2).count(), 1);
}

#[test]
fn transform_interpolation_blends_between_fixed_ticks() {
    #[derive(Clone, Debug, PartialEq)]
    struct MatchClock(u32);
    #[derive(Debug, PartialEq)]
    struct DamageDealt {
        amount: i32,
    }

    let (mut world, mut sched) = build_seeded_world();
    let e = world.entities().next().unwrap();
    sched.step(&mut world, 1.0 / 60.0);

    let prev = world.previous_transforms.get(e).unwrap().0.position;
    let curr = world.transforms.get(e).unwrap().position;
    let mid = world.interpolated_transform(e, 0.5).unwrap().position;
    assert!((mid.x - f32::midpoint(prev.x, curr.x)).abs() < 1e-5);

    // Verify typed Resources, double-buffered Events<E>, and ArchetypeFilter (`ENT-008`, `ENT-010`).
    world.insert_resource(MatchClock(90));
    world.resource_mut::<MatchClock>().unwrap().0 -= 1;
    assert_eq!(world.resource::<MatchClock>(), Some(&MatchClock(89)));

    world.send_event(DamageDealt { amount: 25 });
    assert_eq!(world.read_events::<DamageDealt>().len(), 1);
    world.swap_event_buffers();
    assert_eq!(world.read_events::<DamageDealt>().len(), 1);
    world.swap_event_buffers();
    assert_eq!(world.read_events::<DamageDealt>().len(), 0);

    let filter = ArchetypeFilter::new()
        .with(ArchetypeMask::TRANSFORM | ArchetypeMask::RENDERABLE)
        .without(ArchetypeMask::AUDIO);
    assert_eq!(world.query_filtered(filter).count(), 1);

    // Verify zero-alloc `query_join_2` / `query_join_3` & deterministic `JobPool` parallel ECS integration (`ENT-003`, `DET-004`).
    assert_eq!(
        query_join_3(&world.transforms, &world.velocities, &world.renderables).count(),
        1
    );
    let (mut w_single, _) = build_seeded_world();
    let (mut w_multi, _) = build_seeded_world();
    for i in 0..40 {
        let ea = w_single.spawn();
        let eb = w_multi.spawn();
        w_single
            .transforms
            .insert(ea, Transform::from_xyz(i as f32, 1.0, 0.0));
        w_multi
            .transforms
            .insert(eb, Transform::from_xyz(i as f32, 1.0, 0.0));
        w_single
            .velocities
            .insert(ea, Velocity::from_linear(Vec3::new(1.5, 0.25, -0.5)));
        w_multi
            .velocities
            .insert(eb, Velocity::from_linear(Vec3::new(1.5, 0.25, -0.5)));
    }
    assert_eq!(
        w_single.par_integrate_velocities(&JobPool::new(1), 1.0 / 60.0, 8),
        41
    );
    assert_eq!(
        w_multi.par_integrate_velocities(&JobPool::new(4), 1.0 / 60.0, 8),
        41
    );
    assert_eq!(w_single.state_hash(), w_multi.state_hash());
}

#[test]
fn o1_bitset_sparse_set_pie_custom_snapshot_archetypes_and_parallel_waves_work() {
    // 1. Out-of-order O(1) insert + O(1) swap-remove still yields canonical ascending order via 64-bit presence words!
    let mut set = SparseSet::<i32>::new();
    for idx in [130u32, 5, 64, 0, 63, 199, 12] {
        set.insert(
            Entity {
                index: idx,
                generation: 1,
            },
            idx as i32 * 10,
        );
    }
    assert_eq!(
        set.remove(Entity {
            index: 64,
            generation: 1
        }),
        Some(640)
    );
    assert_eq!(
        set.remove(Entity {
            index: 0,
            generation: 1
        }),
        Some(0)
    );
    let ordered_indices: Vec<u32> = set.iter().map(|(e, _)| e.index).collect();
    assert_eq!(ordered_indices, vec![5, 12, 63, 130, 199]);

    // 2. PIE `WorldSnapshot` preserves custom gameplay components (`Health`) across simulation mutations!
    let (mut w_pie, _) = build_seeded_world();
    let hero = w_pie.entities().next().unwrap();
    w_pie.insert_custom(hero, Health { hp: 250 });
    let snap = w_pie.capture_snapshot();
    w_pie.get_custom_mut::<Health>(hero).unwrap().hp = 10;
    w_pie.restore_snapshot(snap);
    assert_eq!(w_pie.get_custom::<Health>(hero), Some(&Health { hp: 250 }));

    // 3. `ParallelWaveSchedule` groups non-conflicting readers (`CapturePrev`, `Audio`, `RenderCull`) into Wave 0
    //    and places `PhysicsIntegration` into Wave 1, matching sequential `DeterministicSchedule` bit-for-bit!
    let (mut w_seq, mut seq_sched) = build_seeded_world();
    let (mut w_par, _) = build_seeded_world();
    let mut par_sched = ParallelWaveSchedule::new();
    par_sched
        .add_system(CapturePreviousTransformSystem)
        .add_system(AcousticOcclusionSystem::default())
        .add_system(RenderCullAndSortSystem::default())
        .add_system(PhysicsIntegrationSystem);
    assert_eq!(par_sched.wave_count(), 2);
    let pool = JobPool::new(4);
    for _ in 0..60 {
        seq_sched.step(&mut w_seq, 1.0 / 60.0);
        par_sched.step_parallel(&mut w_par, &pool, 1.0 / 60.0);
    }
    assert_eq!(w_seq.state_hash(), w_par.state_hash());

    // 4. `ArchetypeStorage` O(1) swap-remove & 4-wide `Vec3x4` SIMD velocity integration!
    let mut arch = ArchetypeStorage::new();
    for i in 0..10u32 {
        arch.upsert_kinematic_renderable(
            Entity {
                index: i,
                generation: 1,
            },
            Transform::from_xyz(i as f32, 0.0, 0.0),
            Some(Velocity::from_linear(Vec3::new(2.0, 1.0, 0.0))),
            None,
        );
    }
    assert!(arch.remove(Entity {
        index: 3,
        generation: 1
    }));
    assert_eq!(arch.step_all_kinematic_simd4(0.5), 9);

    // 5. `HierarchyPropagateSystem` cascades 3-level TRS (`root -> turret -> barrel`) and blocks cycles!
    let mut h_world = World::new();
    let chassis = h_world.spawn();
    let turret = h_world.spawn();
    let barrel = h_world.spawn();
    h_world.transforms.insert(
        chassis,
        Transform::from_xyz(10.0, 2.0, 0.0).with_uniform_scale(2.0),
    );
    h_world.local_transforms.insert(
        turret,
        LocalTransform(
            Transform::from_xyz(0.0, 1.0, 0.0).with_rotation_y(std::f32::consts::FRAC_PI_2),
        ),
    );
    h_world
        .local_transforms
        .insert(barrel, LocalTransform::from_xyz(0.0, 0.0, -3.0));
    assert!(h_world.set_parent(turret, chassis));
    assert!(h_world.set_parent(barrel, turret));
    // Rejects multi-hop cycle `chassis -> barrel` (`chassis -> turret -> barrel -> chassis`)!
    assert!(!h_world.set_parent(chassis, barrel));

    let mut h_sys = HierarchyPropagateSystem::new();
    h_sys.run(&mut h_world, 1.0 / 60.0);
    let barrel_world = h_world.transforms.get(barrel).unwrap();
    // chassis `(10, 2, 0)` scale `2` -> turret at `(10, 4, 0)` rotated `+90° Y` -> barrel `(0, 0, -3)` * scale `2` rotated `+90° Y` = `(-6, 0, 0)` -> `(4, 4, 0)`!
    assert!((barrel_world.position.x - 4.0).abs() < 1e-4);
    assert!((barrel_world.position.y - 4.0).abs() < 1e-4);
    assert!(barrel_world.position.z.abs() < 1e-4);
}

#[test]
fn stale_generation_insert_leaves_live_component() {
    let mut world = World::new();
    let first = world.spawn();
    world
        .transforms
        .insert_tracked(first, Transform::from_xyz(1.0, 0.0, 0.0), 0);
    assert!(world.despawn(first));
    let second = world.spawn();
    assert_eq!(second.index, first.index);
    assert_ne!(second.generation, first.generation);
    world
        .transforms
        .insert_tracked(second, Transform::from_xyz(2.0, 0.0, 0.0), 1);
    world
        .transforms
        .insert_tracked(first, Transform::from_xyz(9.0, 0.0, 0.0), 2);
    assert_eq!(world.transforms.get(second).unwrap().position.x, 2.0);
    assert!(world.transforms.get(first).is_none());
}

#[test]
fn parentless_local_transform_moves_children_on_second_edit() {
    let mut world = World::new();
    let root = world.spawn();
    let child = world.spawn();
    world
        .local_transforms
        .insert(root, LocalTransform::from_xyz(1.0, 0.0, 0.0));
    world
        .local_transforms
        .insert(child, LocalTransform::from_xyz(0.0, 2.0, 0.0));
    assert!(world.set_parent(child, root));
    world.propagate_hierarchy();
    world
        .local_transforms
        .insert(root, LocalTransform::from_xyz(5.0, 0.0, 0.0));
    world.propagate_hierarchy();
    assert!((world.transforms.get(root).unwrap().position.x - 5.0).abs() < 1e-4);
    assert!((world.transforms.get(child).unwrap().position.x - 5.0).abs() < 1e-4);
    assert!((world.transforms.get(child).unwrap().position.y - 2.0).abs() < 1e-4);
}

#[test]
fn snapshot_restores_resources_and_hash_includes_audio() {
    #[derive(Clone, Debug, PartialEq)]
    struct Ammo(u32);
    let mut world = World::new();
    let e = world.spawn();
    world.audio_emitters.insert(
        e,
        AudioEmitter {
            bus_id: 3,
            gain_db: -6.0,
            occluded: false,
            attenuation: 0.5,
        },
    );
    world.insert_resource(Ammo(4));
    let hash_a = world.state_hash();
    let snap = world.capture_snapshot();
    world.resource_mut::<Ammo>().unwrap().0 = 9;
    world.audio_emitters.get_mut(e).unwrap().gain_db = 0.0;
    assert_ne!(world.state_hash(), hash_a);
    world.restore_snapshot(snap);
    assert_eq!(world.resource::<Ammo>(), Some(&Ammo(4)));
    assert_eq!(world.state_hash(), hash_a);
}

#[test]
fn wind_shear_anchors_roots_and_preserves_y_for_all_vertices() {
    let tr = Transform {
        position: Vec3::new(12.0, 4.5, -7.0),
        rotation: Quat::from_rotation_y(0.85),
        scale: Vec3::new(1.2, 1.1, 0.9),
    };
    let m = tr.to_matrix();
    let base_3x4 = [
        [m.cols[0][0], m.cols[1][0], m.cols[2][0], m.cols[3][0]],
        [m.cols[0][1], m.cols[1][1], m.cols[2][1], m.cols[3][1]],
        [m.cols[0][2], m.cols[1][2], m.cols[2][2], m.cols[3][2]],
    ];
    let ws = WindShear {
        shear_xz: [0.14, -0.09],
        prev_shear_xz: [0.0, 0.0],
        base_y: 4.5,
    };
    let sheared = ws.apply_to_3x4(base_3x4, ws.shear_xz);
    let eval = |mat: [[f32; 4]; 3], v: [f32; 3]| -> [f32; 3] {
        [
            mat[0][0] * v[0] + mat[0][1] * v[1] + mat[0][2] * v[2] + mat[0][3],
            mat[1][0] * v[0] + mat[1][1] * v[1] + mat[1][2] * v[2] + mat[1][3],
            mat[2][0] * v[0] + mat[2][1] * v[1] + mat[2][2] * v[2] + mat[2][3],
        ]
    };
    // Wide ground-level bush edge at local (3.0, 0.0, -2.5): stays 100% locked to soil!
    let root_base = eval(base_3x4, [3.0, 0.0, -2.5]);
    let root_sheared = eval(sheared, [3.0, 0.0, -2.5]);
    assert!((root_sheared[0] - root_base[0]).abs() < 1e-5);
    assert!((root_sheared[1] - root_base[1]).abs() < 1e-5);
    assert!((root_sheared[2] - root_base[2]).abs() < 1e-5);

    // Canopy vertex 6.0 m above ground: pure horizontal shift, EXACT zero vertical change!
    let top_base = eval(base_3x4, [-2.5, 6.0, 1.5]);
    let top_sheared = eval(sheared, [-2.5, 6.0, 1.5]);
    let h = top_base[1] - ws.base_y;
    assert!((top_sheared[1] - top_base[1]).abs() < 1e-5);
    assert!((top_sheared[0] - (top_base[0] + ws.shear_xz[0] * h)).abs() < 1e-4);
    assert!((top_sheared[2] - (top_base[2] + ws.shear_xz[1] * h)).abs() < 1e-4);
}

#[test]
fn state_hash_orders_custom_columns_deterministically_by_type_name() {
    #[derive(Clone, Debug)]
    #[allow(dead_code)]
    struct Zeta(u32);
    #[derive(Clone, Debug)]
    #[allow(dead_code)]
    struct Alpha(u32);

    let mut world_a = World::new();
    let ea = world_a.spawn();
    world_a.insert_custom(ea, Zeta(7));
    world_a.insert_custom(ea, Alpha(3));

    let mut world_b = World::new();
    let eb = world_b.spawn();
    world_b.insert_custom(eb, Alpha(3));
    world_b.insert_custom(eb, Zeta(7));

    let hash_a = world_a.state_hash();
    assert_eq!(hash_a, world_b.state_hash());
    world_b.insert_custom(eb, Alpha(4));
    assert_ne!(hash_a, world_b.state_hash());
}

#[test]
fn archetype_remove_stale_handle_preserves_live_entity_location() {
    let mut arch = ArchetypeStorage::new();
    let live = Entity {
        index: 2,
        generation: 2,
    };
    let stale = Entity {
        index: 2,
        generation: 1,
    };
    arch.upsert_kinematic_renderable(
        live,
        Transform::from_xyz(1.0, 2.0, 3.0),
        Some(Velocity::from_linear(Vec3::X)),
        None,
    );
    // Removing a stale handle at the same slot must return false AND keep `live` removable!
    assert!(!arch.remove(stale));
    assert!(arch.remove(live));
    assert!(!arch.remove(live));
}

#[test]
fn sparse_set_ghost_recovery_stable_id_collision_events_iter_and_copy_reconcile() {
    #[derive(Debug, PartialEq)]
    struct Ping(u32);

    // 1. Newer generation evicts a stale ghost instead of bricking the slot permanently.
    let mut set = SparseSet::<u32>::new();
    let stale = Entity {
        index: 4,
        generation: 1,
    };
    let live = Entity {
        index: 4,
        generation: 2,
    };
    set.insert_tracked(stale, 11, 1);
    set.insert_tracked(live, 22, 2);
    assert_eq!(set.get(live), Some(&22));
    assert_eq!(set.get(stale), None);
    // Stale insert after live must still be ignored.
    set.insert_tracked(stale, 99, 3);
    assert_eq!(set.get(live), Some(&22));

    // 2. Duplicate `StableId` collision: despawning older entity never deletes newer entity's id.
    let mut world = World::new();
    let sid = StableId::from_path("hero.spawn");
    let e1 = world.spawn_with_stable_id(sid);
    let e2 = world.spawn_with_stable_id(sid);
    assert_eq!(world.resolve_stable_id(sid), Some(e2));
    assert!(world.despawn(e1));
    assert_eq!(world.resolve_stable_id(sid), Some(e2));

    // 3. Zero-alloc `read_events_iter` yields identical events to `read_events`.
    world.send_event(Ping(7));
    world.send_event(Ping(9));
    let iter_vals: Vec<u32> = world.read_events_iter::<Ping>().map(|p| p.0).collect();
    assert_eq!(iter_vals, vec![7, 9]);

    // 4. `copy_entity_state_from` reconciles `Parent`/`Children` and `StableId` removal.
    let mut src = World::new();
    let p = src.spawn();
    let c = src.spawn();
    assert!(src.set_parent(c, p));

    let mut dst = World::from_snapshot(src.capture_snapshot());
    let extra_sid = StableId::from_path("temp.child");
    dst.stable_ids.insert(extra_sid, c);
    dst.entity_stable_ids.insert_tracked(c, extra_sid, 0);
    // Remove parent in `src` and copy `c` into `dst`: `p`'s `Children` and `c`'s stale `StableId` must be cleared!
    src.parents.remove(c);
    dst.copy_entity_state_from(&src, c);
    assert!(dst.parents.get(c).is_none());
    assert!(!dst.children.get(p).is_some_and(|ch| ch.0.contains(&c)));
    assert_eq!(dst.resolve_stable_id(extra_sid), None);
}

#[test]
fn query_filtered_bitset_matches_mask_across_multiword_sparse_world_and_in_place_systems() {
    #[derive(Clone, Debug, PartialEq)]
    struct Tag(u32);

    let mut world = World::new();
    let mut all_entities = Vec::new();
    for i in 0..160u32 {
        let e = world.spawn();
        all_entities.push(e);
        if i % 2 == 0 {
            world
                .transforms
                .insert(e, Transform::from_xyz(i as f32, 0.0, -20.0));
        }
        if i % 3 == 0 {
            world.renderables.insert(
                e,
                Renderable {
                    meshlet_asset_id: i,
                    material_slot: 0,
                    cast_shadows: true,
                    visible: true,
                    culled: false,
                },
            );
        }
        if i % 5 == 0 {
            world.audio_emitters.insert(
                e,
                AudioEmitter {
                    bus_id: 1,
                    gain_db: 0.0,
                    occluded: false,
                    attenuation: 1.0,
                },
            );
        }
        if i % 7 == 0 {
            world.point_lights.insert(e, PointLight::default());
        }
        if i % 11 == 0 {
            world.insert_custom(e, Tag(i));
        }
    }
    // Despawn every 13th entity to exercise holes across 3 presence_words.
    for (i, &e) in all_entities.iter().enumerate() {
        if i % 13 == 0 {
            world.despawn(e);
        }
    }

    let filters = [
        ArchetypeFilter::new()
            .with(ArchetypeMask::TRANSFORM | ArchetypeMask::RENDERABLE)
            .without(ArchetypeMask::AUDIO),
        ArchetypeFilter::new()
            .with(ArchetypeMask::CUSTOM)
            .without(ArchetypeMask::LIGHT),
        ArchetypeFilter::new()
            .with(ArchetypeMask::LIGHT | ArchetypeMask::TRANSFORM)
            .without(ArchetypeMask::CUSTOM),
        ArchetypeFilter::new().without(ArchetypeMask::AUDIO | ArchetypeMask::RENDERABLE),
        ArchetypeFilter::new()
            .with(ArchetypeMask::TRANSFORM)
            .without(ArchetypeMask::TRANSFORM),
    ];

    for filter in filters {
        let fast: Vec<Entity> = world.query_filtered(filter).collect();
        let expected: Vec<Entity> = world
            .entities()
            .filter(|&e| filter.matches(world.entity_archetype_mask(e)))
            .collect();
        assert_eq!(fast, expected, "mismatch for filter {filter:?}");
    }

    // Verify AcousticOcclusionSystem::execute_in_place & HierarchyPropagateSystem::execute_in_place.
    let ac = AcousticOcclusionSystem::default();
    assert!(ac.execute_in_place(&mut world, 1.0 / 60.0));
    for (e, em) in world.audio_emitters.iter() {
        if world.transforms.contains(e) {
            assert!(em.occluded);
            assert!(em.attenuation < 1.0);
        }
    }
    let hp = HierarchyPropagateSystem::new();
    assert!(hp.execute_in_place(&mut world, 1.0 / 60.0));
}
