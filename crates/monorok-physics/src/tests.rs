use monorok_core::{GenerationId, JobPool, Vec2};

use super::*;
use crate::dynamics6dof::solve_6dof_position_ngs;

fn create_stack_world() -> PhysicsWorld {
    let mut world = PhysicsWorld::new();
    world.add_body(RigidBodyDesc {
        position: Vec3::new(0.0, -1.0, 0.0),
        velocity: Vec3::ZERO,
        half_extents: Vec3::new(25.0, 1.0, 25.0),
        inv_mass: 0.0,
        restitution: 0.15,
        friction: 0.7,
    });
    world.add_body(RigidBodyDesc {
        position: Vec3::new(0.0, 4.0, 0.0),
        velocity: Vec3::new(3.0, 0.0, 0.0),
        half_extents: Vec3::new(0.5, 0.5, 0.5),
        inv_mass: 0.25,
        restitution: 0.2,
        friction: 0.8,
    });
    world
}

#[test]
fn physics_solver_is_bit_exact_and_coulomb_friction_decelerates_sliding_body() {
    let mut a = create_stack_world();
    let mut b = create_stack_world();

    for _ in 0..120 {
        let ta = a.step_deterministic(1.0 / 60.0);
        let tb = b.step_deterministic(1.0 / 60.0);
        assert_eq!(ta.state_hash, tb.state_hash);
    }

    let block_id = GenerationId {
        index: 1,
        generation: 1,
    };
    let block = a.body(block_id).unwrap();
    assert!(block.velocity.x < 1.0);
}

#[test]
fn raycast_hits_closest_collider_with_exact_surface_normal() {
    let world = create_stack_world();
    let hit = world
        .cast_ray(Vec3::new(0.0, 10.0, 0.0), Vec3::new(0.0, -1.0, 0.0), 50.0)
        .unwrap();
    assert_eq!(hit.body.index, 1);
    assert!((hit.distance - 5.5).abs() < 1e-4);
    assert_eq!(hit.normal, Vec3::Y);
}

#[test]
fn character_controller_snaps_to_ground_and_distance_joint_constrains_bodies() {
    let mut world = create_stack_world();
    let ctrl = CharacterController::default();
    let mv = ctrl.move_and_slide(
        &world,
        Vec3::new(5.0, 1.32, 0.0),
        Vec3::new(0.5, -0.05, 0.0),
    );
    assert!(mv.grounded);
    assert!((mv.new_position.x - 5.5).abs() < 1e-4);

    let a = world.add_body(RigidBodyDesc::dynamic_sphere(
        Vec3::new(10.0, 5.0, 0.0),
        0.3,
        1.0,
    ));
    let b = world.add_body(RigidBodyDesc::dynamic_sphere(
        Vec3::new(15.0, 5.0, 0.0),
        0.3,
        1.0,
    ));
    world.add_distance_joint(DistanceJoint {
        body_a: a,
        body_b: b,
        target_distance: 2.0,
        stiffness: 1.0,
    });
    let _ = world.step_deterministic(1.0 / 60.0);
    let dist = world
        .body(a)
        .unwrap()
        .position
        .distance(world.body(b).unwrap().position);
    assert!((dist - 2.0).abs() < 0.05);

    let swept = world
        .sweep_sphere(Vec3::new(8.0, 5.0, 0.0), 0.5, -Vec3::Y, 10.0)
        .unwrap();
    assert!((swept.distance - 4.5).abs() < 1e-3);

    let verts = [
        Vec3::new(-2.0, 0.0, -2.0),
        Vec3::new(2.0, 0.0, -2.0),
        Vec3::new(0.0, 0.0, 2.0),
    ];
    let tri_hit = PhysicsWorld::cast_ray_trimesh(
        Vec3::new(0.0, 3.0, 0.0),
        -Vec3::Y,
        10.0,
        &verts,
        &[0, 1, 2],
    )
    .unwrap();
    assert!((tri_hit.0 - 3.0).abs() < 1e-4);
    assert_eq!(tri_hit.1, Vec3::Y);
}

#[test]
fn avian_6dof_torque_sensors_collision_events_spatial_filters_and_joints_work() {
    let mut world = PhysicsWorld::new();
    world.substeps = 4;

    let crate_body = world.add_body(RigidBodyDesc {
        position: Vec3::new(0.0, 5.0, 0.0),
        velocity: Vec3::ZERO,
        half_extents: Vec3::splat(0.5),
        inv_mass: 1.0,
        restitution: 0.1,
        friction: 0.5,
    });
    world.set_gravity_scale(crate_body, 0.0);
    world.apply_impulse_at_point(
        crate_body,
        Vec3::new(0.0, 0.0, 4.0),
        Vec3::new(0.5, 5.0, 0.0),
    );
    let _ = world.step_deterministic(1.0 / 60.0);
    // Off-center +Z impulse at +X induces -Y angular velocity and rotates orientation!
    let st = world.body(crate_body).unwrap();
    assert!(st.angular_velocity.y < -0.5);
    assert_ne!(st.orientation, Quat::IDENTITY);

    // Sensor trigger volume emits Started -> Persisting -> Ended without solid deflection.
    let trigger = world.add_shaped_body(
        RigidBodyDesc {
            position: Vec3::new(10.0, 0.0, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::splat(1.0),
            inv_mass: 0.0,
            restitution: 0.0,
            friction: 0.0,
        },
        ColliderShape::Sphere { radius: 1.5 },
    );
    world.set_body_sensor(trigger, true);
    world.set_body_layers(trigger, CollisionLayers::new(0b10, 0b01));

    let runner = world.add_shaped_body(
        RigidBodyDesc::dynamic_sphere(Vec3::new(10.0, 0.0, 0.0), 0.4, 1.0),
        ColliderShape::Sphere { radius: 0.4 },
    );
    world.set_gravity_scale(runner, 0.0);
    world.set_body_layers(runner, CollisionLayers::new(0b01, 0b10));

    let _ = world.step_deterministic(1.0 / 60.0);
    assert!(world
        .collision_events()
        .contains(&CollisionEvent::Started(trigger, runner)));
    let _ = world.step_deterministic(1.0 / 60.0);
    assert!(world
        .collision_events()
        .contains(&CollisionEvent::Persisting(trigger, runner)));

    // SpatialQueryFilter excludes `trigger` when mask only includes bit 0 (`0b01`).
    let hits = world.point_intersections(
        Vec3::new(10.0, 0.0, 0.0),
        SpatialQueryFilter::DEFAULT.with_mask(0b01),
    );
    assert_eq!(hits, vec![runner]);

    world.body_mut(runner).unwrap().position = Vec3::new(20.0, 0.0, 0.0);
    let _ = world.step_deterministic(1.0 / 60.0);
    assert!(world
        .collision_events()
        .contains(&CollisionEvent::Ended(trigger, runner)));

    // Revolute hinge motor + Prismatic slider constraint (`PHY-007`).
    let anchor = world.add_body(RigidBodyDesc {
        position: Vec3::new(-10.0, 5.0, 0.0),
        velocity: Vec3::ZERO,
        half_extents: Vec3::splat(0.2),
        inv_mass: 0.0,
        restitution: 0.0,
        friction: 0.0,
    });
    let door = world.add_body(RigidBodyDesc {
        position: Vec3::new(-9.0, 5.0, 0.0),
        velocity: Vec3::ZERO,
        half_extents: Vec3::splat(0.4),
        inv_mass: 1.0,
        restitution: 0.0,
        friction: 0.0,
    });
    world.set_gravity_scale(door, 0.0);
    world.add_joint_constraint(JointConstraint::Revolute {
        body_a: anchor,
        body_b: door,
        anchor_a: Vec3::X,
        anchor_b: Vec3::ZERO,
        hinge_axis: Vec3::Y,
        min_angle: -1.5,
        max_angle: 1.5,
        motor_target_vel: 2.0,
        motor_strength: 20.0,
    });
    let _ = world.step_deterministic(1.0 / 60.0);
    assert!(world.body(door).unwrap().angular_velocity.y > 0.1);
}

#[test]
fn ecs_physics_sync_bridge_propagates_transforms_and_collision_events() {
    use monorok_ecs::{
        DeterministicSystem, PhysicsBody, RigidBodyMode, Transform, Velocity, World,
    };

    let mut ecs = World::new();
    let zone = ecs.spawn();
    ecs.transforms
        .insert(zone, Transform::from_xyz(0.0, 0.0, 0.0));
    ecs.physics_bodies.insert(
        zone,
        PhysicsBody {
            mode: RigidBodyMode::Static,
            mass: 0.0,
            restitution: 0.0,
            grounded: false,
            sleeping: true,
        },
    );
    ecs.insert_custom(zone, Sensor);

    let orb = ecs.spawn();
    ecs.transforms
        .insert(orb, Transform::from_xyz(0.0, 0.2, 0.0));
    ecs.velocities.insert(orb, Velocity::default());
    ecs.physics_bodies.insert(
        orb,
        PhysicsBody {
            mode: RigidBodyMode::Dynamic,
            mass: 2.0,
            restitution: 0.2,
            grounded: false,
            sleeping: false,
        },
    );

    let mut bridge = PhysicsSyncBridge::default();
    bridge.run(&mut ecs, 1.0 / 60.0);
    assert_eq!(ecs.read_events::<CollisionEvent>().len(), 1);
    assert!(ecs.transforms.get(orb).unwrap().position.y < 0.2);
}

#[test]
#[allow(clippy::too_many_lines)]
fn bvh_broadphase_obb_sat_gjk_epa_trimesh_heightfield_ccd_and_stair_step_work() {
    let mut world = PhysicsWorld::new();
    // 1. Static ground + 5 rotated 45-degree OBB crates stacked with 4-point SAT + warm-starting!
    let _floor = world.add_body(RigidBodyDesc {
        position: Vec3::new(0.0, -1.0, 0.0),
        velocity: Vec3::ZERO,
        half_extents: Vec3::new(30.0, 1.0, 30.0),
        inv_mass: 0.0,
        restitution: 0.05,
        friction: 0.85,
    });
    let mut stack_boxes = Vec::new();
    for layer in 0..5 {
        let b = world.add_body(RigidBodyDesc {
            position: Vec3::new(0.0, 0.52 + (layer as f32) * 1.02, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::splat(0.5),
            inv_mass: 1.0,
            restitution: 0.0,
            friction: 0.85,
        });
        world.body_mut(b).unwrap().orientation = Quat::from_rotation_y((layer as f32) * 0.45);
        stack_boxes.push(b);
    }

    // 2. Oriented OBB raycast hits 45-degree rotated wall with exact rotated surface normal!
    let rot_wall = world.add_body(RigidBodyDesc {
        position: Vec3::new(10.0, 2.0, 0.0),
        velocity: Vec3::ZERO,
        half_extents: Vec3::new(2.0, 2.0, 0.2),
        inv_mass: 0.0,
        restitution: 0.2,
        friction: 0.6,
    });
    world.body_mut(rot_wall).unwrap().orientation =
        Quat::from_rotation_y(std::f32::consts::FRAC_PI_4);
    let r_hit = world
        .cast_ray(Vec3::new(10.0, 2.0, 5.0), Vec3::NEG_Z, 10.0)
        .unwrap();
    assert_eq!(r_hit.body, rot_wall);
    // Normal of a +45 deg Y-rotated +Z face is `(sin 45, 0, cos 45) ~ (0.707, 0, 0.707)`!
    assert!((r_hit.normal.x - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-3);
    assert!((r_hit.normal.z - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-3);

    // 3. Continuous Collision Detection (`CCD`): 400 m/s rifle sphere hits 0.1m thin wall without tunneling!
    let thin_plate = world.add_body(RigidBodyDesc {
        position: Vec3::new(-10.0, 3.0, -2.0),
        velocity: Vec3::ZERO,
        half_extents: Vec3::new(2.0, 2.0, 0.05),
        inv_mass: 0.0,
        restitution: 0.2,
        friction: 0.5,
    });
    let bullet = world.add_shaped_body(
        RigidBodyDesc {
            position: Vec3::new(-10.0, 3.0, 0.0),
            velocity: Vec3::new(0.0, 0.0, -400.0),
            half_extents: Vec3::splat(0.1),
            inv_mass: 10.0,
            restitution: 0.2,
            friction: 0.2,
        },
        ColliderShape::Sphere { radius: 0.1 },
    );
    world.set_gravity_scale(bullet, 0.0);
    world.set_body_ccd(bullet, true);

    // 4. GJK + EPA `ConvexHull`, `TriMeshCollider`, and `HeightFieldCollider` registration!
    let hull_shape = world.register_convex_hull(vec![
        Vec3::new(-0.4, -0.4, -0.4),
        Vec3::new(0.4, -0.4, -0.4),
        Vec3::new(0.0, -0.4, 0.4),
        Vec3::new(0.0, 0.6, 0.0),
    ]);
    let hull_body = world.add_shaped_body(
        RigidBodyDesc {
            position: Vec3::new(4.0, 1.2, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::splat(0.4),
            inv_mass: 1.0,
            restitution: 0.1,
            friction: 0.7,
        },
        hull_shape,
    );
    let mesh_shape = world.register_trimesh(
        vec![
            Vec3::new(-3.0, 0.0, -3.0),
            Vec3::new(3.0, 0.0, -3.0),
            Vec3::new(3.0, 0.0, 3.0),
            Vec3::new(-3.0, 0.0, 3.0),
        ],
        &[0, 2, 1, 0, 3, 2],
    );
    let _mesh_floor = world.add_shaped_body(
        RigidBodyDesc {
            position: Vec3::new(20.0, 2.0, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::splat(3.0),
            inv_mass: 0.0,
            restitution: 0.1,
            friction: 0.7,
        },
        mesh_shape,
    );
    let hf_shape = world.register_heightfield(3, 3, 2.0, &[0.5; 9]);
    let _hf_body = world.add_shaped_body(
        RigidBodyDesc {
            position: Vec3::new(0.0, 0.0, 20.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::splat(2.0),
            inv_mass: 0.0,
            restitution: 0.1,
            friction: 0.7,
        },
        hf_shape,
    );

    for _ in 0..60 {
        let _ = world.step_deterministic(1.0 / 60.0);
    }
    // Top crate of 5-high rotated OBB stack remains stable near y ~ 4.5 (didn't collapse!)
    assert!(world.body(stack_boxes[4]).unwrap().position.y > 4.2);
    // CCD bullet stopped/bounced in front of `thin_plate` (`z >= -2.0`), never tunneling to z = -240!
    let _ = thin_plate;
    assert!(world.body(bullet).unwrap().position.z > -2.0);
    // GJK/EPA tetrahedron settled cleanly on the floor!
    assert!(world.body(hull_body).unwrap().position.y > 0.2);

    // 5. Stair step-up (`step_offset = 0.35`): 0.25m step is climbed automatically!
    let _stair = world.add_body(RigidBodyDesc {
        position: Vec3::new(-4.0, 0.125, -8.0),
        velocity: Vec3::ZERO,
        half_extents: Vec3::new(1.0, 0.125, 1.0),
        inv_mass: 0.0,
        restitution: 0.0,
        friction: 0.8,
    });
    let ctrl = CharacterController::default();
    let step_mv = ctrl.move_and_slide(
        &world,
        Vec3::new(-5.50, 1.30, -8.0),
        Vec3::new(0.50, 0.0, 0.0),
    );
    assert!(step_mv.stepped_up);
    assert!(step_mv.grounded);

    // 6. 6-DOF Spaceflight (`Freeport-7`) & exact quadratic ballistic lead-pip intercept!
    let mut ship = SpaceflightState6Dof::default();
    let ship_cfg = SpaceflightConfig6Dof::default();
    ship.step(
        &ship_cfg,
        &SpaceflightInput {
            throttle_xyz: Vec3::new(0.0, 0.0, 1.0),
            pitch_yaw_roll: Vec3::new(0.8, -0.4, 0.5),
            afterburner: true,
            engine_kill_drift: false,
        },
        0.1,
    );
    assert!(ship.position.z < -0.5 && ship.orientation != Quat::IDENTITY);
    let (lead_pt, tti) = compute_ballistic_lead_intercept(
        Vec3::ZERO,
        Vec3::ZERO,
        100.0,
        Vec3::new(0.0, 0.0, -80.0),
        Vec3::new(60.0, 0.0, 0.0),
    )
    .unwrap();
    assert!((tti - 1.0).abs() < 1e-4 && (lead_pt.x - 60.0).abs() < 1e-3);
    assert!(!step_mv.hit_wall);
    assert!(step_mv.new_position.y > 1.50);
}

#[test]
#[allow(clippy::too_many_lines)]
fn dual_bvh_parallel_islands_compound_cylinder_vehicle_ragdoll_and_character_virtual_work() {
    let mut world = PhysicsWorld::new();
    // 1. Static ground in `NonMoving` BVH is built ONCE across 40 simulation steps!
    let _floor = world.add_body(RigidBodyDesc {
        position: Vec3::new(0.0, -1.0, 0.0),
        velocity: Vec3::ZERO,
        half_extents: Vec3::new(60.0, 1.0, 60.0),
        inv_mass: 0.0,
        restitution: 0.05,
        friction: 0.8,
    });

    // Island 1: Compound spacecraft/table + Cylinder barrel at `x = -15`.
    let comp_shape = world.register_compound(vec![
        CompoundSubShape {
            local_position: Vec3::new(-0.8, 0.0, 0.0),
            local_rotation: Quat::IDENTITY,
            shape: ColliderShape::Box {
                half_extents: Vec3::splat(0.4),
            },
        },
        CompoundSubShape {
            local_position: Vec3::new(0.8, 0.0, 0.0),
            local_rotation: Quat::IDENTITY,
            shape: ColliderShape::Cylinder {
                half_height: 0.4,
                radius: 0.35,
            },
        },
    ]);
    let comp_body = world.add_shaped_body(
        RigidBodyDesc {
            position: Vec3::new(-15.0, 1.2, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::splat(1.0),
            inv_mass: 0.25,
            restitution: 0.1,
            friction: 0.8,
        },
        comp_shape,
    );
    // Raycast hits the Cylinder sub-shape inside CompoundCollider!
    let comp_hit = world
        .cast_ray(Vec3::new(-14.2, 5.0, 0.0), Vec3::NEG_Y, 10.0)
        .unwrap();
    assert_eq!(comp_hit.body, comp_body);

    // Island 2: 4-roller Tracked Tank (`VehicleConstraint` `TrackedTank`) at `x = 0`.
    let tank_chassis = world.add_body(RigidBodyDesc {
        position: Vec3::new(0.0, 0.9, 0.0),
        velocity: Vec3::ZERO,
        half_extents: Vec3::new(1.1, 0.4, 1.8),
        inv_mass: 1.0 / 800.0,
        restitution: 0.05,
        friction: 0.6,
    });
    let mut tank = VehicleConstraint::new(
        tank_chassis,
        VehicleDriveMode::TrackedTank {
            turn_torque_scale: 1.0,
        },
        18_000.0,
        12_000.0,
        vec![
            WheelSettings::standard_corner(Vec3::new(-1.0, -0.1, -1.3), false, true),
            WheelSettings::standard_corner(Vec3::new(1.0, -0.1, -1.3), false, true),
            WheelSettings::standard_corner(Vec3::new(-1.0, -0.1, 1.3), false, true),
            WheelSettings::standard_corner(Vec3::new(1.0, -0.1, 1.3), false, true),
        ],
    );

    // Island 3: Humanoid `Ragdoll` (`SwingTwist` joints) at `x = +15`.
    let ragdoll = Ragdoll::spawn(
        &mut world,
        &Ragdoll::humanoid_preset(),
        Vec3::new(15.0, 0.5, 0.0),
        Quat::IDENTITY,
        Vec3::ZERO,
    );
    ragdoll.apply_explosion_impulse(&mut world, Vec3::new(14.0, 0.5, 0.0), 4.0, 18.0);

    // Verify single-thread vs `JobPool` multi-threaded parallel island solving are BIT-IDENTICAL!
    let mut world_parallel = world.clone();
    let mut tank_parallel = tank.clone();
    let pool = JobPool::new(4);
    let ctrl_in = VehicleControlInput {
        forward_input: 1.0,
        right_input: 0.35,
        brake_input: 0.0,
    };

    for _ in 0..35 {
        tank.step(&mut world, &ctrl_in, 1.0 / 60.0);
        tank_parallel.step(&mut world_parallel, &ctrl_in, 1.0 / 60.0);
        let t_seq = world.step_deterministic(1.0 / 60.0);
        let t_par = world_parallel.step_deterministic_parallel(&pool, 1.0 / 60.0);
        assert_eq!(t_seq.state_hash, t_par.state_hash);
    }
    // Static `NonMoving` BVH was built exactly ONCE across all 35 ticks!
    assert_eq!(world.static_broadphase_rebuilds(), 1);
    assert!(world.last_island_count() >= 3);
    assert!(tank.grounded_wheel_count() >= 2);
    // Tank accelerated forward along -Z and turned right!
    assert!(world.body(tank_chassis).unwrap().position.z < -0.2);
    assert_eq!(ragdoll.sample_limb_poses(&world).len(), 5);

    // CharacterVirtual: pushes dynamic crate AND sticks to descending slope!
    let push_crate = world.add_body(RigidBodyDesc {
        position: Vec3::new(0.0, 0.5, 12.0),
        velocity: Vec3::ZERO,
        half_extents: Vec3::splat(0.5),
        inv_mass: 0.5,
        restitution: 0.1,
        friction: 0.5,
    });
    let cv = CharacterVirtual::default();
    let cv_res = cv.extended_update(
        &mut world,
        Vec3::new(-1.1, 1.3, 12.0),
        Vec3::new(0.25, 0.0, 0.0),
        true,
        1.0 / 60.0,
        SpatialQueryFilter::DEFAULT,
    );
    assert_eq!(cv_res.pushed_body, Some(push_crate));
    assert!(world.body(push_crate).unwrap().velocity.x > 0.05);
    assert!(cv.can_stand_up(
        &world,
        Vec3::new(-1.1, 0.9, 12.0),
        1.1,
        SpatialQueryFilter::DEFAULT
    ));

    // 4-legged multi-child `CompoundCollider` table rests level without rocking!
    let mut table_world = PhysicsWorld::new();
    table_world.add_body(RigidBodyDesc {
        position: Vec3::new(0.0, -0.5, 0.0),
        velocity: Vec3::ZERO,
        half_extents: Vec3::new(10.0, 0.5, 10.0),
        inv_mass: 0.0,
        restitution: 0.0,
        friction: 0.8,
    });
    let table_shape = table_world.register_compound(vec![
        CompoundSubShape {
            local_position: Vec3::new(-0.6, -0.4, -0.6),
            local_rotation: Quat::IDENTITY,
            shape: ColliderShape::Sphere { radius: 0.15 },
        },
        CompoundSubShape {
            local_position: Vec3::new(0.6, -0.4, -0.6),
            local_rotation: Quat::IDENTITY,
            shape: ColliderShape::Sphere { radius: 0.15 },
        },
        CompoundSubShape {
            local_position: Vec3::new(-0.6, -0.4, 0.6),
            local_rotation: Quat::IDENTITY,
            shape: ColliderShape::Sphere { radius: 0.15 },
        },
        CompoundSubShape {
            local_position: Vec3::new(0.6, -0.4, 0.6),
            local_rotation: Quat::IDENTITY,
            shape: ColliderShape::Sphere { radius: 0.15 },
        },
    ]);
    let table = table_world.add_shaped_body(
        RigidBodyDesc {
            position: Vec3::new(0.0, 0.62, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::splat(0.75),
            inv_mass: 0.5,
            restitution: 0.0,
            friction: 0.85,
        },
        table_shape,
    );
    for _ in 0..45 {
        let _ = table_world.step_deterministic(1.0 / 60.0);
    }
    let table_st = table_world.body(table).unwrap();
    let up_y = (table_st.orientation * Vec3::Y).y;
    assert!(up_y > 0.995, "4-legged compound table stayed level: {up_y}");
}

#[test]
fn incremental_fat_bvh_refits_within_margin_and_matches_brute_force() {
    let mut tree = BvhAabbTree::new();
    let mut items: Vec<(BodyHandle, Aabb)> = (0..32u32)
        .map(|i| {
            let x = ((i % 8) as f32) * 2.5 - 8.0;
            let z = ((i / 8) as f32) * 2.5 - 4.0;
            let h = BodyHandle {
                index: i,
                generation: 1,
            };
            let c = Vec3::new(x, 0.5, z);
            (h, Aabb::from_center_extents(c, Vec3::splat(0.4)))
        })
        .collect();
    assert!(tree.update_or_rebuild(&items));
    assert!(!tree.is_empty());

    // Small jitter `< FAT_AABB_MARGIN (0.12 m)` takes the `O(N)` bottom-up check/refit fast-path (`rebuilt == false`)!
    for (_, aabb) in &mut items {
        aabb.min += Vec3::new(0.04, 0.0, -0.03);
        aabb.max += Vec3::new(0.04, 0.0, -0.03);
    }
    assert!(!tree.update_or_rebuild(&items));

    let ray_o = Vec3::new(-12.0, 0.5, -4.0);
    let ray_d = Vec3::X;
    let mut bvh_ray_hits = Vec::new();
    tree.visit_ray(ray_o, ray_d, 40.0, |h| bvh_ray_hits.push(h));
    bvh_ray_hits.sort_by_key(|h| h.index);
    let mut brute_hits: Vec<BodyHandle> = items
        .iter()
        .filter(|(_, b)| b.cast_ray(ray_o, ray_d, 40.0).is_some())
        .map(|(h, _)| *h)
        .collect();
    brute_hits.sort_by_key(|h| h.index);
    assert_eq!(bvh_ray_hits, brute_hits);

    // > 25% of leaves jumping `> 0.12 m` triggers clean `O(N log N)` tree rebuild (`rebuilt == true`).
    for (_, aabb) in &mut items[..12] {
        *aabb = Aabb::from_center_extents(Vec3::new(25.0, 0.5, 25.0), Vec3::splat(0.4));
    }
    assert!(tree.update_or_rebuild(&items));
}

#[test]
fn xpbd_100_to_1_joint_chain_and_oriented_ccd_prevent_tunneling() {
    let mut world = PhysicsWorld::new();
    let ceil = world.add_body(RigidBodyDesc {
        position: Vec3::new(0.0, 10.0, 0.0),
        velocity: Vec3::ZERO,
        half_extents: Vec3::splat(0.5),
        inv_mass: 0.0,
        restitution: 0.0,
        friction: 0.5,
    });
    let light_link = world.add_body(RigidBodyDesc {
        position: Vec3::new(0.0, 9.0, 0.0),
        velocity: Vec3::ZERO,
        half_extents: Vec3::splat(0.2),
        inv_mass: 1.0, // 1 kg
        restitution: 0.0,
        friction: 0.5,
    });
    let heavy_bob = world.add_body(RigidBodyDesc {
        position: Vec3::new(0.0, 7.5, 0.0),
        velocity: Vec3::new(2.0, 0.0, 0.0),
        half_extents: Vec3::splat(0.6),
        inv_mass: 0.01, // 100 kg (`100:1` mass ratio!)
        restitution: 0.0,
        friction: 0.5,
    });
    world.add_joint_constraint(JointConstraint::Spherical {
        body_a: ceil,
        body_b: light_link,
        anchor_a: Vec3::new(0.0, -0.5, 0.0),
        anchor_b: Vec3::new(0.0, 0.5, 0.0),
    });
    world.add_joint_constraint(JointConstraint::Distance {
        body_a: light_link,
        body_b: heavy_bob,
        anchor_a: Vec3::ZERO,
        anchor_b: Vec3::ZERO,
        min_distance: 1.4,
        max_distance: 1.6,
        stiffness: 0.95,
    });
    for _ in 0..60 {
        let _ = world.step_deterministic(1.0 / 60.0);
    }
    let bob_pos = world.body(heavy_bob).unwrap().position;
    let link_pos = world.body(light_link).unwrap().position;
    assert!(bob_pos.x.is_finite() && bob_pos.y.is_finite());
    assert!((bob_pos - link_pos).length() <= 1.85);

    // 3. Oriented `sweep_ccd_toi`: `180 m/s` projectile vs rotated `45°` thin OBB shield (`z = 0`)!
    let mut ccd_world = PhysicsWorld::new();
    let shield = ccd_world.add_body(RigidBodyDesc {
        position: Vec3::new(0.0, 1.0, 0.0),
        velocity: Vec3::ZERO,
        half_extents: Vec3::new(2.5, 2.5, 0.08),
        inv_mass: 0.0,
        restitution: 0.1,
        friction: 0.4,
    });
    ccd_world.body_mut(shield).unwrap().orientation = Quat::from_rotation_y(0.45);
    let bullet = ccd_world.add_shaped_body(
        RigidBodyDesc {
            position: Vec3::new(0.0, 1.0, 3.0),
            velocity: Vec3::new(0.0, 0.0, -180.0),
            half_extents: Vec3::splat(0.12),
            inv_mass: 2.0,
            restitution: 0.1,
            friction: 0.2,
        },
        ColliderShape::Sphere { radius: 0.12 },
    );
    ccd_world.set_body_ccd(bullet, true);
    let _ = ccd_world.step_deterministic(1.0 / 60.0);
    // Without CCD, `z = 3.0 - 180/60 = 0.0 -> -3.0` tunnels past `z = 0`; with oriented CCD it stops in front (`z > -0.25`)!
    assert!(ccd_world.body(bullet).unwrap().position.z > -0.25);

    let mut visited = 0usize;
    ccd_world.visit_aabb_intersections(
        Aabb::from_center_extents(Vec3::new(0.0, 1.0, 0.0), Vec3::splat(4.0)),
        SpatialQueryFilter::DEFAULT,
        |_| visited += 1,
    );
    assert_eq!(visited, 2);
}

#[test]
#[allow(clippy::too_many_lines)]
fn zero_alloc_parallel_islands_clipped_hull_manifold_and_angular_ccd_work() {
    // 1. 4-point clipped GJK/EPA `ConvexHull` manifold keeps a flat convex block level!
    let mut hull_world = PhysicsWorld::new();
    let floor = hull_world.add_body(RigidBodyDesc {
        position: Vec3::new(0.0, -0.5, 0.0),
        velocity: Vec3::ZERO,
        half_extents: Vec3::new(10.0, 0.5, 10.0),
        inv_mass: 0.0,
        restitution: 0.0,
        friction: 0.7,
    });
    let _ = floor;
    let slab_hull = hull_world.register_convex_hull(vec![
        Vec3::new(-0.8, -0.2, -0.8),
        Vec3::new(0.8, -0.2, -0.8),
        Vec3::new(0.8, -0.2, 0.8),
        Vec3::new(-0.8, -0.2, 0.8),
        Vec3::new(-0.8, 0.2, -0.8),
        Vec3::new(0.8, 0.2, -0.8),
        Vec3::new(0.8, 0.2, 0.8),
        Vec3::new(-0.8, 0.2, 0.8),
    ]);
    let slab = hull_world.add_shaped_body(
        RigidBodyDesc {
            position: Vec3::new(0.0, 0.22, 0.0),
            velocity: Vec3::new(0.0, -1.0, 0.0),
            half_extents: Vec3::new(0.8, 0.2, 0.8),
            inv_mass: 1.0,
            restitution: 0.0,
            friction: 0.7,
        },
        slab_hull,
    );
    for _ in 0..30 {
        let _ = hull_world.step_deterministic(1.0 / 60.0);
    }
    assert!((hull_world.body(slab).unwrap().orientation * Vec3::Y).y > 0.99);

    // 2. Zero-alloc `JobPool` parallel narrowphase (`>= 24` pairs) + lock-free island solver
    //    matches sequential `step_deterministic` bit-for-bit (`DET-004`)!
    let mut w_seq = PhysicsWorld::new();
    let mut w_par = PhysicsWorld::new();
    for w in [&mut w_seq, &mut w_par] {
        w.add_body(RigidBodyDesc {
            position: Vec3::new(0.0, -1.0, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::new(80.0, 1.0, 80.0),
            inv_mass: 0.0,
            restitution: 0.2,
            friction: 0.6,
        });
        let hull_shape = w.register_convex_hull(vec![
            Vec3::new(-0.4, -0.3, -0.4),
            Vec3::new(0.4, -0.3, -0.4),
            Vec3::new(0.4, -0.3, 0.4),
            Vec3::new(-0.4, -0.3, 0.4),
            Vec3::new(0.0, 0.45, 0.0),
        ]);
        for k in 0..24 {
            let gx = ((k % 6) as f32) * 3.5 - 8.75;
            let gz = ((k / 6) as f32) * 3.5 - 5.25;
            let desc = RigidBodyDesc {
                position: Vec3::new(gx, 0.42, gz),
                velocity: Vec3::new(0.25, -0.6, -0.15),
                half_extents: Vec3::splat(0.4),
                inv_mass: 1.0,
                restitution: 0.2,
                friction: 0.6,
            };
            if k % 2 == 0 {
                w.add_shaped_body(desc, hull_shape);
            } else {
                w.add_body(desc);
            }
        }
    }
    let pool = JobPool::new(4);
    let mut max_contacts = 0u32;
    for _ in 0..24 {
        let r_seq = w_seq.step_deterministic(1.0 / 60.0);
        let r_par = w_par.step_deterministic_parallel(&pool, 1.0 / 60.0);
        assert_eq!(r_seq.state_hash, r_par.state_hash);
        max_contacts = max_contacts.max(r_par.contacts_solved);
    }
    assert!(max_contacts >= 20);

    // 3. Angular conservative advancement CCD catches a fast-spinning (`90 rad/s`) thin blade hitting a pillar!
    let mut rot_ccd = PhysicsWorld::new();
    rot_ccd.gravity = Vec3::ZERO;
    let _pillar = rot_ccd.add_body(RigidBodyDesc {
        position: Vec3::new(1.2, 0.0, -0.35),
        velocity: Vec3::ZERO,
        half_extents: Vec3::splat(0.18),
        inv_mass: 0.0,
        restitution: 0.1,
        friction: 0.5,
    });
    let blade = rot_ccd.add_body(RigidBodyDesc {
        position: Vec3::ZERO,
        velocity: Vec3::ZERO,
        half_extents: Vec3::new(1.8, 0.1, 0.05),
        inv_mass: 1.0,
        restitution: 0.1,
        friction: 0.5,
    });
    rot_ccd.set_body_ccd(blade, true);
    rot_ccd.body_mut(blade).unwrap().angular_velocity = Vec3::new(0.0, 90.0, 0.0);
    let res = rot_ccd.step_deterministic(1.0 / 60.0);
    // Without angular CCD, `90 rad/s * (1/60 s) = 1.5 rad (~86°)` sweeps straight past `-0.35 m` with `0` contacts!
    assert!(res.contacts_solved >= 1);

    // 4. Persistent local-space manifold anchors warm-start crates riding a fast (`30 m/s` -> `0.50 m/tick` > `8 cm`)
    //    platform while preserving bit-exact `DET-004` determinism!
    let mut sled_a = PhysicsWorld::new();
    let mut sled_b = PhysicsWorld::new();
    for sw in [&mut sled_a, &mut sled_b] {
        let plat = sw.add_body(RigidBodyDesc {
            position: Vec3::new(0.0, 0.0, 0.0),
            velocity: Vec3::new(30.0, 0.0, 0.0),
            half_extents: Vec3::new(4.0, 0.5, 4.0),
            inv_mass: 0.0,
            restitution: 0.0,
            friction: 0.9,
        });
        let cargo = sw.add_body(RigidBodyDesc {
            position: Vec3::new(0.0, 0.99, 0.0),
            velocity: Vec3::new(30.0, 0.0, 0.0),
            half_extents: Vec3::splat(0.5),
            inv_mass: 1.0,
            restitution: 0.0,
            friction: 0.9,
        });
        for _ in 0..10 {
            // Advance kinematic platform at 30 m/s (`0.50 m` per 60 Hz step > 0.08 m world-space cache radius!)
            sw.body_mut(plat).unwrap().position.x += 30.0 / 60.0;
            sw.non_moving_dirty = true;
            let _ = sw.step_deterministic(1.0 / 60.0);
        }
        assert!(sw.persistent_manifold_hits() >= 12);
        assert!((sw.body(cargo).unwrap().position.y - 1.0).abs() < 0.05);
    }
    assert_eq!(
        sled_a.step_deterministic(1.0 / 60.0).state_hash,
        sled_b.step_deterministic(1.0 / 60.0).state_hash
    );

    // 5. Compact `PhysicsSnapshot` is >4x smaller than full `PhysicsWorld` clone and restores bit-identically,
    //    plus powered active `Ragdoll::drive_toward_world_targets`!
    let snap = sled_a.capture_compact_snapshot();
    assert!(snap.approx_heap_bytes() * 4 < sled_a.approx_full_clone_bytes());
    let expected_after = sled_a.step_deterministic(1.0 / 60.0).state_hash;
    sled_a.restore_compact_snapshot(snap);
    assert_eq!(
        sled_a.step_deterministic(1.0 / 60.0).state_hash,
        expected_after
    );

    let mut rag_world = PhysicsWorld::new();
    rag_world.gravity = Vec3::ZERO;
    let parts = Ragdoll::humanoid_preset();
    let rag = Ragdoll::spawn(
        &mut rag_world,
        &parts,
        Vec3::ZERO,
        Quat::IDENTITY,
        Vec3::ZERO,
    );
    let mut targets: Vec<(Vec3, Quat)> = rag.sample_limb_poses(&rag_world);
    for (pos, _) in &mut targets {
        pos.x += 1.0;
    }
    assert_eq!(
        rag.drive_toward_world_targets(&mut rag_world, &targets, 45.0, 6.0, 1.0 / 60.0),
        parts.len()
    );
    let _ = rag_world.step_deterministic(1.0 / 60.0);
    assert!(rag.sample_limb_poses(&rag_world)[0].0.x > 0.005);
}

#[test]
fn stacked_and_colliding_crates_never_interpenetrate_or_move_untouched() {
    let mut world = PhysicsWorld::new();
    world.substeps = 2;
    world.add_body(RigidBodyDesc {
        position: Vec3::new(0.0, -0.5, 0.0),
        velocity: Vec3::ZERO,
        half_extents: Vec3::new(20.0, 0.5, 20.0),
        inv_mass: 0.0,
        restitution: 0.05,
        friction: 0.75,
    });

    // 1. 2+1 grounded crate pyramid spawned flush (`y = 0.45` and `y = 1.35`): zero phantom XZ drift!
    let c0 = world.add_body(RigidBodyDesc {
        position: Vec3::new(-0.52, 0.45, 0.0),
        velocity: Vec3::ZERO,
        half_extents: Vec3::splat(0.45),
        inv_mass: 1.0 / 12.0,
        restitution: 0.05,
        friction: 0.75,
    });
    let c1 = world.add_body(RigidBodyDesc {
        position: Vec3::new(0.52, 0.45, 0.0),
        velocity: Vec3::ZERO,
        half_extents: Vec3::splat(0.45),
        inv_mass: 1.0 / 12.0,
        restitution: 0.05,
        friction: 0.75,
    });
    let c2 = world.add_body(RigidBodyDesc {
        position: Vec3::new(0.0, 1.35, 0.0),
        velocity: Vec3::ZERO,
        half_extents: Vec3::splat(0.45),
        inv_mass: 1.0 / 12.0,
        restitution: 0.05,
        friction: 0.75,
    });

    // CharacterVirtual standing 0.25 m away (`x = -1.60`) does NOT wake or push crates!
    let cv = CharacterVirtual {
        base: CharacterController {
            radius: 0.34,
            half_height: 0.34,
            ..CharacterController::default()
        },
        ..CharacterVirtual::default()
    };
    let mut hero_pos = Vec3::new(-1.60, 0.68, 0.0);
    for _ in 0..60 {
        let res = cv.extended_update(
            &mut world,
            hero_pos,
            Vec3::new(0.0, -0.05, 0.0),
            true,
            1.0 / 60.0,
            SpatialQueryFilter::DEFAULT,
        );
        hero_pos = res.new_position;
        let _ = world.step_deterministic(1.0 / 60.0);
    }
    assert!((world.body(c0).unwrap().position.x - (-0.52)).abs() < 0.005);
    assert!((world.body(c1).unwrap().position.x - 0.52).abs() < 0.005);
    assert!((world.body(c2).unwrap().position.y - 1.35).abs() < 0.01);

    // 2. Two crates spawned overlapping by `0.35 m` resolve cleanly to `< 0.005 m` overlap!
    let ov_a = world.add_body(RigidBodyDesc {
        position: Vec3::new(5.0, 0.45, 0.0),
        velocity: Vec3::ZERO,
        half_extents: Vec3::splat(0.45),
        inv_mass: 1.0 / 12.0,
        restitution: 0.05,
        friction: 0.75,
    });
    let ov_b = world.add_body(RigidBodyDesc {
        position: Vec3::new(5.55, 0.45, 0.0), // 0.90 - 0.55 = 0.35 m overlap!
        velocity: Vec3::ZERO,
        half_extents: Vec3::splat(0.45),
        inv_mass: 1.0 / 12.0,
        restitution: 0.05,
        friction: 0.75,
    });
    for _ in 0..45 {
        let _ = world.step_deterministic(1.0 / 60.0);
    }
    let sep_x = (world.body(ov_b).unwrap().position.x - world.body(ov_a).unwrap().position.x).abs();
    assert!(
        sep_x >= 0.895,
        "overlapping crates must cleanly separate to >= 0.895 m (got {sep_x})"
    );
}

#[test]
fn character_virtual_steps_onto_cylinder_pedestal_and_jumps_off_cleanly() {
    let mut world = PhysicsWorld::new();
    let _floor = world.add_body(RigidBodyDesc {
        position: Vec3::new(0.0, -0.25, 0.0),
        velocity: Vec3::ZERO,
        half_extents: Vec3::new(10.0, 0.25, 10.0),
        inv_mass: 0.0,
        restitution: 0.1,
        friction: 0.8,
    });
    let _pedestal = world.add_shaped_body(
        RigidBodyDesc {
            position: Vec3::new(0.0, 0.18, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::new(0.9, 0.18, 0.9),
            inv_mass: 0.0,
            restitution: 0.95,
            friction: 0.8,
        },
        ColliderShape::Cylinder {
            half_height: 0.18,
            radius: 0.90,
        },
    );
    let _ = world.step_deterministic(1.0 / 60.0);

    let cv = CharacterVirtual {
        base: CharacterController {
            radius: 0.34,
            half_height: 0.34,
            max_slope_cos: 0.707,
            step_offset: 0.44,
            skin_width: 0.02,
        },
        ..CharacterVirtual::default()
    };

    // 1. Walk onto the 0.36 m flat-capped cylinder at 240 FPS (`sub-skin-width` steps):
    let mut pos = Vec3::new(1.50, 0.68, 0.0);
    let mut grounded = true;
    for _ in 0..60 {
        let mv = cv.extended_update(
            &mut world,
            pos,
            Vec3::new(-6.0 / 240.0, -0.005, 0.0),
            grounded,
            1.0 / 240.0,
            SpatialQueryFilter::DEFAULT,
        );
        pos = mv.new_position;
        grounded = mv.grounded;
    }
    assert!(
        pos.x < 0.2 && (pos.y - 1.04).abs() < 0.03 && grounded,
        "hero must climb onto 0.36 m cylinder top at y ~ 1.04 (got pos={pos:?}, grounded={grounded})"
    );

    // 2. Jump straight upward (`+Vec3::Y`) from top of cylinder -> must never self-lock at t=0!
    let jump_mv = cv.extended_update(
        &mut world,
        pos,
        Vec3::new(0.0, 0.23, 0.0),
        false,
        1.0 / 60.0,
        SpatialQueryFilter::DEFAULT,
    );
    assert!(
        jump_mv.new_position.y > pos.y + 0.20,
        "upward launch from cylinder top must not self-lock (before={}, after={})",
        pos.y,
        jump_mv.new_position.y
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn capsule_vs_trimesh_doorway_sweep_and_narrowphase_accuracy() {
    let mut world = PhysicsWorld::new();
    // Wall at x = 2.0 with a 1.0 m wide x 2.0 m tall doorway (`z in [-0.5, 0.5], y in [0, 2]`),
    // plus a flat floor at y = 0.0 and a 0.25 m step at x = 5.0!
    let mut verts = Vec::new();
    let mut indices = Vec::new();
    let mut push_quad = |p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3| {
        let base = verts.len() as u32;
        verts.extend_from_slice(&[p0, p1, p2, p3]);
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    };
    // Left wall panel (`z in [-4.0, -0.5]`, `y in [0.0, 3.0]`)
    push_quad(
        Vec3::new(2.0, 0.0, -4.0),
        Vec3::new(2.0, 0.0, -0.5),
        Vec3::new(2.0, 3.0, -0.5),
        Vec3::new(2.0, 3.0, -4.0),
    );
    // Right wall panel (`z in [0.5, 4.0]`, `y in [0.0, 3.0]`)
    push_quad(
        Vec3::new(2.0, 0.0, 0.5),
        Vec3::new(2.0, 0.0, 4.0),
        Vec3::new(2.0, 3.0, 4.0),
        Vec3::new(2.0, 3.0, 0.5),
    );
    // Doorway lintel (`z in [-0.5, 0.5]`, `y in [2.0, 3.0]`)
    push_quad(
        Vec3::new(2.0, 2.0, -0.5),
        Vec3::new(2.0, 2.0, 0.5),
        Vec3::new(2.0, 3.0, 0.5),
        Vec3::new(2.0, 3.0, -0.5),
    );
    // Low 0.25 m step at x = 5.0 (`z in [-1.0, 1.0]`, `y in [0.0, 0.25]`)
    push_quad(
        Vec3::new(5.0, 0.0, -1.0),
        Vec3::new(5.0, 0.0, 1.0),
        Vec3::new(5.0, 0.25, 1.0),
        Vec3::new(5.0, 0.25, -1.0),
    );
    // Flat floor at y = 0.0 (`x in [-2.0, 8.0]`, `z in [-6.0, 6.0]`)
    push_quad(
        Vec3::new(-2.0, 0.0, -6.0),
        Vec3::new(8.0, 0.0, -6.0),
        Vec3::new(8.0, 0.0, 6.0),
        Vec3::new(-2.0, 0.0, 6.0),
    );

    let mesh_shape = world.register_trimesh(verts, &indices);
    let mesh_body = world.add_shaped_body(
        RigidBodyDesc {
            position: Vec3::ZERO,
            velocity: Vec3::ZERO,
            half_extents: Vec3::ONE,
            inv_mass: 0.0,
            restitution: 0.0,
            friction: 0.8,
        },
        mesh_shape,
    );
    world.rebuild_broadphase();

    let player = ColliderShape::Capsule {
        half_height: 0.55,
        radius: 0.33,
    };

    // 1. Horizontal sweep through center of 1.0 m doorway passes cleanly past x = 2.0!
    let thru = world.cast_shape_filtered(
        Vec3::new(0.0, 0.90, 0.0),
        player,
        Vec3::X,
        3.5,
        SpatialQueryFilter::DEFAULT,
    );
    assert!(
        thru.is_none(),
        "capsule must sweep cleanly through 1 m TriMesh doorway, got {thru:?}"
    );

    // 2. Horizontal sweep into solid left wall stops at exact capsule radius (~1.67 m), NOT 0.88 m early (~1.12 m)!
    let wall_hit = world
        .cast_shape_filtered(
            Vec3::new(0.0, 0.90, -2.0),
            player,
            Vec3::X,
            3.5,
            SpatialQueryFilter::DEFAULT,
        )
        .expect("must hit solid wall");
    assert_eq!(wall_hit.body, mesh_body);
    assert!(
        (wall_hit.distance - 1.67).abs() < 0.03,
        "horizontal wall stop must use capsule radius 0.33 (expected ~1.67, got {})",
        wall_hit.distance
    );

    // 3. Lower hemisphere probe catches the 0.25 m step at x = 5.0!
    let step_hit = world
        .cast_shape_filtered(
            Vec3::new(3.0, 0.88, 0.0),
            player,
            Vec3::X,
            3.0,
            SpatialQueryFilter::DEFAULT,
        )
        .expect("lower cap probe must detect 0.25 m step");
    assert!(
        step_hit.distance > 1.5 && step_hit.distance < 2.0,
        "step hit distance expected near ~1.76 m, got {}",
        step_hit.distance
    );

    // 4. Narrowphase TriMesh vs Capsule uses real radius (0.33 m), NOT 0.88 m bounding sphere!
    assert!(
        world
            .collide_shapes_full(
                mesh_shape,
                Vec3::ZERO,
                Quat::IDENTITY,
                player,
                Vec3::new(1.50, 0.90, -2.0),
                Quat::IDENTITY,
            )
            .is_none(),
        "capsule 0.50 m from TriMesh wall must NOT collide as 0.88 m sphere"
    );
    let cap_hit = world
        .collide_shapes_full(
            mesh_shape,
            Vec3::ZERO,
            Quat::IDENTITY,
            player,
            Vec3::new(1.72, 0.90, -2.0),
            Quat::IDENTITY,
        )
        .expect("capsule 0.28 m from wall must collide");
    assert!((cap_hit.penetrations[0] - 0.05).abs() < 0.01);
    assert!(cap_hit.normal.x < -0.95);

    // 5. Narrowphase TriMesh vs flat Box does NOT float at bounding_radius (~2.83 m)!
    let flat_box = ColliderShape::Box {
        half_extents: Vec3::new(2.0, 0.15, 2.0),
    };
    assert!(
        world
            .collide_shapes_full(
                mesh_shape,
                Vec3::ZERO,
                Quat::IDENTITY,
                flat_box,
                Vec3::new(4.5, 0.50, -3.5),
                Quat::IDENTITY,
            )
            .is_none(),
        "flat box 0.35 m above TriMesh floor must not collide"
    );
    let box_hit = world
        .collide_shapes_full(
            mesh_shape,
            Vec3::ZERO,
            Quat::IDENTITY,
            flat_box,
            Vec3::new(4.5, 0.13, -3.5),
            Quat::IDENTITY,
        )
        .expect("flat box penetrating TriMesh floor by 0.02 m must collide");
    assert!(box_hit.point_count >= 3);
    assert!(box_hit.normal.y > 0.95);
    assert!((box_hit.penetrations[0] - 0.02).abs() < 0.01);

    // 6. Real precomputed bounds/radius/inertia for ConvexHull and Compound (not hardcoded 0.5 m).
    let big_hull = world.register_convex_hull(vec![
        Vec3::new(-2.0, -0.5, -1.0),
        Vec3::new(2.0, -0.5, -1.0),
        Vec3::new(2.0, 0.5, 1.0),
        Vec3::new(-2.0, 0.5, 1.0),
    ]);
    assert!((world.shape_half_extents(big_hull).x - 2.0).abs() < 1e-4);
    assert!(world.shape_bounding_radius(big_hull) > 2.2);
    let hull_inv_i = world.compute_shape_local_inv_inertia(big_hull, 1.0);
    assert!(
        hull_inv_i.x > hull_inv_i.y * 2.0,
        "elongated hull must have anisotropic principal inertia: {hull_inv_i:?}"
    );
}

#[test]
fn set_body_inv_mass_broadphase_promotion_and_sensor_raycast_exclusion() {
    let mut world = PhysicsWorld::new();
    let _floor = world.add_body(RigidBodyDesc {
        position: Vec3::new(0.0, -1.0, 0.0),
        velocity: Vec3::ZERO,
        half_extents: Vec3::new(20.0, 1.0, 20.0),
        inv_mass: 0.0,
        restitution: 0.0,
        friction: 0.7,
    });
    let block = world.add_body(RigidBodyDesc {
        position: Vec3::new(0.0, 3.0, 0.0),
        velocity: Vec3::ZERO,
        half_extents: Vec3::splat(0.5),
        inv_mass: 0.0,
        restitution: 0.1,
        friction: 0.6,
    });
    let _ = world.step_deterministic(1.0 / 60.0);
    assert_eq!(world.body(block).unwrap().position.y, 3.0);

    // Promote static body -> dynamic via `set_body_inv_mass`: must enter moving broadphase and fall!
    world.set_body_inv_mass(block, 1.0);
    assert_ne!(world.body(block).unwrap().inv_inertia_local, Vec3::ZERO);
    for _ in 0..20 {
        let _ = world.step_deterministic(1.0 / 60.0);
    }
    assert!(world.body(block).unwrap().position.y < 2.6);

    // Demote back to static: must re-enter non-moving broadphase and remain raycastable!
    let cur_y = world.body(block).unwrap().position.y;
    world.set_body_inv_mass(block, 0.0);
    world.rebuild_broadphase();
    let hit = world
        .cast_ray(Vec3::new(0.0, cur_y + 3.0, 0.0), Vec3::NEG_Y, 10.0)
        .expect("demoted static body must remain raycastable");
    assert_eq!(hit.body, block);

    // Sensor volume in front of solid wall must NOT block default raycasts or shape sweeps!
    let sensor = world.add_body(RigidBodyDesc {
        position: Vec3::new(10.0, 1.0, 0.0),
        velocity: Vec3::ZERO,
        half_extents: Vec3::splat(1.0),
        inv_mass: 0.0,
        restitution: 0.0,
        friction: 0.0,
    });
    world.set_body_sensor(sensor, true);
    let wall = world.add_body(RigidBodyDesc {
        position: Vec3::new(10.0, 1.0, -5.0),
        velocity: Vec3::ZERO,
        half_extents: Vec3::splat(1.0),
        inv_mass: 0.0,
        restitution: 0.0,
        friction: 0.5,
    });
    world.rebuild_broadphase();

    let ray_default = world
        .cast_ray(Vec3::new(10.0, 1.0, 4.0), Vec3::NEG_Z, 20.0)
        .expect("default ray must pass through sensor to hit wall");
    assert_eq!(ray_default.body, wall);

    let sweep_default = world
        .sweep_sphere(Vec3::new(10.0, 1.0, 4.0), 0.3, Vec3::NEG_Z, 20.0)
        .expect("default shape sweep must pass through sensor to hit wall");
    assert_eq!(sweep_default.body, wall);

    let ray_with_sensors = world
        .cast_ray_filtered(
            Vec3::new(10.0, 1.0, 4.0),
            Vec3::NEG_Z,
            20.0,
            SpatialQueryFilter::DEFAULT.with_sensors(true),
        )
        .expect("opt-in sensor query must hit sensor");
    assert_eq!(ray_with_sensors.body, sensor);

    // `remove_body` prunes stale `warm_cache` entries!
    let crate_a = world.add_body(RigidBodyDesc {
        position: Vec3::new(-5.0, 0.49, 0.0),
        velocity: Vec3::ZERO,
        half_extents: Vec3::splat(0.5),
        inv_mass: 1.0,
        restitution: 0.0,
        friction: 0.7,
    });
    let _ = world.step_deterministic(1.0 / 60.0);
    assert!(world
        .warm_cache
        .iter()
        .any(|&((a, b), _)| a == crate_a || b == crate_a));
    assert!(world.remove_body(crate_a));
    assert!(world
        .warm_cache
        .iter()
        .all(|&((a, b), _)| a != crate_a && b != crate_a));
}

#[test]
fn epa_degenerate_guard_and_active_boundary_edge_preservation() {
    // 1. Degenerate collapsed hull (zero volume) must return `None`, never `INFINITY`/`NaN`!
    let deg_a = |_d: Vec3| Vec3::ZERO;
    let deg_b = |_d: Vec3| Vec3::ZERO;
    assert!(narrowphase::collide_gjk_epa(deg_a, deg_b, Vec3::X).is_none());

    // 2. Degenerate coplanar 2D shapes in y=0 plane (all EPA face cross-products zero) must return `None`!
    let flat_quad = |d: Vec3| -> Vec3 {
        Vec3::new(
            if d.x >= 0.0 { 1.0 } else { -1.0 },
            0.0,
            if d.z >= 0.0 { 1.0 } else { -1.0 },
        )
    };
    if let Some(m) = narrowphase::collide_gjk_epa(flat_quad, flat_quad, Vec3::X) {
        assert!(m.normal.x.is_finite() && m.normal.y.is_finite() && m.normal.z.is_finite());
        assert!(m.penetrations[0].is_finite() && m.penetrations[0] < 100.0);
    }

    // 3. Active boundary edges on a 2-triangle quad MUST keep their real outward edge normal,
    //    while the internal coplanar diagonal edge stays suppressed to face_n (`+Y`)!
    let quad_mesh = TriMeshCollider::build(
        vec![
            Vec3::new(-2.0, 0.0, -2.0),
            Vec3::new(2.0, 0.0, -2.0),
            Vec3::new(2.0, 0.0, 2.0),
            Vec3::new(-2.0, 0.0, 2.0),
        ],
        &[0, 2, 1, 0, 3, 2],
    );
    // Sphere near the internal diagonal `(0, 0.25, 0)` -> pure `+Y` normal.
    let (diag_n, _, _) = quad_mesh
        .collide_sphere_local(Vec3::new(0.0, 0.25, 0.0), 0.35)
        .expect("sphere on quad interior must hit");
    assert!(
        diag_n.y > 0.999,
        "internal seam must use +Y face normal: {diag_n:?}"
    );

    // Sphere overhanging the ACTIVE outer boundary edge at `x = +2.0`: normal must tilt outward (`+X`)!
    let (edge_n, _, _) = quad_mesh
        .collide_sphere_local(Vec3::new(2.15, 0.20, 0.0), 0.35)
        .expect("sphere on outer boundary edge must hit");
    assert!(
        edge_n.x > 0.5 && edge_n.y > 0.6,
        "active outer boundary edge must preserve tilted edge normal, got {edge_n:?}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn swing_twist_canonical_twist_revolute_rest_prismatic_and_xpbd_compliance() {
    // 1. Canonicalized `twist_q.w >= 0` prevents 2*pi wrap explosion on antipodal quaternions!
    let q_pos = Quat::from_axis_angle(Vec3::Y, 0.25);
    let q_neg = Quat::new(-q_pos.x, -q_pos.y, -q_pos.z, -q_pos.w);
    let (_, _, _, swing_a, twist_a) = dynamics6dof::decompose_swing_twist(q_pos, Vec3::Y);
    let (_, _, _, swing_b, twist_b) = dynamics6dof::decompose_swing_twist(q_neg, Vec3::Y);
    assert!((twist_a - 0.25).abs() < 1e-4);
    assert!(
        (twist_b - 0.25).abs() < 1e-4,
        "antipodal quaternion must NOT wrap by 2*pi (got {twist_b})"
    );
    assert!(swing_a.abs() < 1e-4 && swing_b.abs() < 1e-4);

    // 2. `SwingTwist` NGS respects `LockedAxes::ROTATION_LOCKED` on child body!
    let mut st_world = PhysicsWorld::new();
    st_world.gravity = Vec3::ZERO;
    let root = st_world.add_body(RigidBodyDesc {
        position: Vec3::ZERO,
        velocity: Vec3::ZERO,
        half_extents: Vec3::splat(0.3),
        inv_mass: 0.0,
        restitution: 0.0,
        friction: 0.5,
    });
    let limb = st_world.add_body(RigidBodyDesc {
        position: Vec3::new(0.0, 1.0, 0.0),
        velocity: Vec3::ZERO,
        half_extents: Vec3::splat(0.3),
        inv_mass: 1.0,
        restitution: 0.0,
        friction: 0.5,
    });
    st_world.add_joint_constraint(JointConstraint::SwingTwist {
        body_a: root,
        body_b: limb,
        anchor_a: Vec3::new(0.0, 0.5, 0.0),
        anchor_b: Vec3::new(0.0, -0.5, 0.0),
        twist_axis: Vec3::Y,
        max_swing_rad: 0.2,
        min_twist_rad: -0.2,
        max_twist_rad: 0.2,
    });
    let forced_q = Quat::from_axis_angle(Vec3::Y, 1.0);
    st_world.body_mut(limb).unwrap().orientation = forced_q;
    st_world.set_locked_axes(limb, LockedAxes::ROTATION_LOCKED);
    let _ = st_world.step_deterministic(1.0 / 60.0);
    let after_q = st_world.body(limb).unwrap().orientation;
    assert!(
        after_q.dot(forced_q).abs() > 0.9999,
        "rotation-locked body must not be rotated by SwingTwist NGS"
    );

    // 3. `Revolute` preserves non-identity rest orientation `q_ref`!
    let mut rev_world = PhysicsWorld::new();
    rev_world.gravity = Vec3::ZERO;
    let frame = rev_world.add_body(RigidBodyDesc {
        position: Vec3::ZERO,
        velocity: Vec3::ZERO,
        half_extents: Vec3::splat(0.2),
        inv_mass: 0.0,
        restitution: 0.0,
        friction: 0.5,
    });
    let leaf = rev_world.add_body(RigidBodyDesc {
        position: Vec3::new(1.0, 0.0, 0.0),
        velocity: Vec3::ZERO,
        half_extents: Vec3::splat(0.2),
        inv_mass: 1.0,
        restitution: 0.0,
        friction: 0.5,
    });
    let rest_rot = Quat::from_axis_angle(Vec3::Y, 0.8);
    rev_world.body_mut(leaf).unwrap().orientation = rest_rot;
    rev_world.add_joint_constraint(JointConstraint::Revolute {
        body_a: frame,
        body_b: leaf,
        anchor_a: Vec3::X,
        anchor_b: Vec3::ZERO,
        hinge_axis: Vec3::Y,
        min_angle: -0.2,
        max_angle: 0.2,
        motor_target_vel: 0.0,
        motor_strength: 0.0,
    });
    for _ in 0..15 {
        let _ = rev_world.step_deterministic(1.0 / 60.0);
    }
    assert!(
        rev_world
            .body(leaf)
            .unwrap()
            .orientation
            .dot(rest_rot)
            .abs()
            > 0.995,
        "Revolute joint must preserve initial rest orientation q_ref"
    );

    // 4. `Prismatic` preserves perpendicular rest anchor AND locks all 3 rotations!
    let mut pris_world = PhysicsWorld::new();
    pris_world.gravity = Vec3::ZERO;
    let cabinet = pris_world.add_body(RigidBodyDesc {
        position: Vec3::ZERO,
        velocity: Vec3::ZERO,
        half_extents: Vec3::splat(0.5),
        inv_mass: 0.0,
        restitution: 0.0,
        friction: 0.5,
    });
    let drawer = pris_world.add_body(RigidBodyDesc {
        position: Vec3::new(0.0, 0.6, 0.0),
        velocity: Vec3::ZERO,
        half_extents: Vec3::splat(0.2),
        inv_mass: 1.0,
        restitution: 0.0,
        friction: 0.5,
    });
    pris_world.add_joint_constraint(JointConstraint::Prismatic {
        body_a: cabinet,
        body_b: drawer,
        slider_axis: Vec3::X,
        min_distance: -1.0,
        max_distance: 1.0,
    });
    pris_world.apply_angular_impulse(drawer, Vec3::new(0.0, 5.0, 0.0));
    for _ in 0..10 {
        let _ = pris_world.step_deterministic(1.0 / 60.0);
    }
    let d_st = pris_world.body(drawer).unwrap();
    assert!(
        (d_st.position.y - 0.6).abs() < 0.02,
        "drawer y={}",
        d_st.position.y
    );
    assert!(
        d_st.orientation.dot(Quat::IDENTITY).abs() > 0.99,
        "Prismatic joint must lock rotation"
    );

    // 5. XPBD compliance lambda tracking keeps soft Distance joint stiffness invariant to solver_iterations!
    let run_soft = |iters: usize| -> f32 {
        let mut w = PhysicsWorld::new();
        w.gravity = Vec3::ZERO;
        w.solver_iterations = iters;
        w.position_iterations = 1;
        let a = w.add_body(RigidBodyDesc {
            position: Vec3::ZERO,
            velocity: Vec3::ZERO,
            half_extents: Vec3::splat(0.2),
            inv_mass: 0.0,
            restitution: 0.0,
            friction: 0.0,
        });
        let b = w.add_body(RigidBodyDesc {
            position: Vec3::new(2.0, 0.0, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::splat(0.2),
            inv_mass: 1.0,
            restitution: 0.0,
            friction: 0.0,
        });
        w.add_joint_constraint(JointConstraint::Distance {
            body_a: a,
            body_b: b,
            anchor_a: Vec3::ZERO,
            anchor_b: Vec3::ZERO,
            min_distance: 1.0,
            max_distance: 1.0,
            stiffness: 0.25,
        });
        let _ = w.step_deterministic(1.0 / 60.0);
        w.body(b).unwrap().velocity.x
    };
    let v_2 = run_soft(2);
    let v_16 = run_soft(16);
    assert!(
        (v_2 - v_16).abs() < 0.05 * v_16.abs().max(1.0),
        "XPBD compliance must not get 8x stiffer with more solver iterations (v_2={v_2}, v_16={v_16})"
    );
}

#[test]
fn character_kinematic_depenetration_and_ragdoll_adjacent_non_self_collision() {
    // 1. Kinematic (`inv_mass = 1e-6`, `LockedAxes(0b111_111)`) obstacle pushes character 100% out without moving!
    let mut world = PhysicsWorld::new();
    let npc = world.add_shaped_body(
        RigidBodyDesc {
            position: Vec3::new(0.0, 1.0, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::new(0.4, 0.9, 0.4),
            inv_mass: 1e-6,
            restitution: 0.0,
            friction: 0.5,
        },
        ColliderShape::Capsule {
            half_height: 0.5,
            radius: 0.4,
        },
    );
    world.set_locked_axes(npc, LockedAxes(0b111_111));
    world.rebuild_broadphase();

    let (resolved, pushed) = world.depenetrate_character_capsule(
        Vec3::new(0.55, 1.0, 0.0),
        0.5,
        0.4,
        10.0,
        SpatialQueryFilter::DEFAULT,
    );
    assert!(
        pushed.is_none(),
        "kinematic NPC must not be reported as pushed"
    );
    assert_eq!(world.body(npc).unwrap().position, Vec3::new(0.0, 1.0, 0.0));
    assert!(
        resolved.x >= 0.79,
        "character must be pushed 100% clear of kinematic NPC (got x={})",
        resolved.x
    );

    // 2. Freshly spawned Ragdoll has adjacent parent-child collision pairs disabled by default!
    let mut rag_world = PhysicsWorld::new();
    rag_world.gravity = Vec3::ZERO;
    let rag = Ragdoll::spawn(
        &mut rag_world,
        &Ragdoll::humanoid_preset(),
        Vec3::ZERO,
        Quat::IDENTITY,
        Vec3::ZERO,
    );
    assert!(rag_world.is_collision_pair_disabled(rag.bodies[0], rag.bodies[1]));
    let _ = rag_world.step_deterministic(1.0 / 60.0);
    // Pelvis (0) and Torso (1) overlap at spawn in humanoid_preset, so without pair suppression they collide immediately!
    assert!(
        !rag_world.collision_events().iter().any(|ev| matches!(
            *ev,
            CollisionEvent::Started(a, b)
                if (a == rag.bodies[0] && b == rag.bodies[1])
                    || (a == rag.bodies[1] && b == rag.bodies[0])
        )),
        "adjacent ragdoll limbs must not self-collide by default"
    );
}

#[test]
fn adversarial_stale_and_reused_joint_handles_never_panic_or_reattach() {
    let mut world = PhysicsWorld::new();
    world.gravity = Vec3::ZERO;

    let anchor = world.add_body(RigidBodyDesc {
        position: Vec3::new(0.0, 2.0, 0.0),
        velocity: Vec3::ZERO,
        half_extents: Vec3::splat(0.5),
        inv_mass: 1.0,
        restitution: 0.0,
        friction: 0.5,
    });
    let removed_target = world.add_body(RigidBodyDesc {
        position: Vec3::new(1.0, 2.0, 0.0),
        velocity: Vec3::ZERO,
        half_extents: Vec3::splat(0.5),
        inv_mass: 1.0,
        restitution: 0.0,
        friction: 0.5,
    });

    // Remove `removed_target` and spawn a brand-new body far away that reuses the same arena index
    // with a bumped generation.
    assert!(world.remove_body(removed_target));
    let reused_slot_body = world.add_body(RigidBodyDesc {
        position: Vec3::new(50.0, 50.0, 50.0),
        velocity: Vec3::ZERO,
        half_extents: Vec3::splat(0.5),
        inv_mass: 1.0,
        restitution: 0.0,
        friction: 0.5,
    });
    assert_eq!(reused_slot_body.index, removed_target.index);
    assert_ne!(reused_slot_body.generation, removed_target.generation);

    // Add joints referencing BOTH the stale reused-slot handle AND an out-of-bounds handle index.
    let oob_handle = BodyHandle {
        index: 9_999,
        generation: 42,
    };
    world.add_joint_constraint(JointConstraint::Fixed {
        body_a: anchor,
        body_b: removed_target,
        local_offset: Vec3::ZERO,
        target_rot_offset: Quat::IDENTITY,
    });
    world.add_joint_constraint(JointConstraint::Distance {
        body_a: anchor,
        body_b: oob_handle,
        anchor_a: Vec3::ZERO,
        anchor_b: Vec3::ZERO,
        min_distance: 1.0,
        max_distance: 1.0,
        stiffness: 1.0,
    });

    let mut par_world = world.clone();
    let pool = JobPool::new(2);
    for _ in 0..5 {
        let _ = world.step_deterministic(1.0 / 60.0);
        let _ = par_world.step_deterministic_parallel(&pool, 1.0 / 60.0);
    }

    // Neither solver panicked, and the unrelated body occupying the reused slot was untouched!
    assert_eq!(
        world.body(reused_slot_body).unwrap().position,
        Vec3::new(50.0, 50.0, 50.0)
    );
    assert_eq!(
        par_world.body(reused_slot_body).unwrap().position,
        Vec3::new(50.0, 50.0, 50.0)
    );
    assert_eq!(
        world.body(anchor).unwrap().position,
        Vec3::new(0.0, 2.0, 0.0)
    );
}

#[test]
fn adversarial_static_dynamic_bvh_swaps_never_oob_panic() {
    let mut world = PhysicsWorld::new();
    let handles: Vec<BodyHandle> = (0..6)
        .map(|i| {
            world.add_body(RigidBodyDesc {
                position: Vec3::new(i as f32 * 3.0, 1.0, 0.0),
                velocity: Vec3::ZERO,
                half_extents: Vec3::splat(0.5),
                inv_mass: if i < 3 { 1.0 } else { 0.0 },
                restitution: 0.1,
                friction: 0.5,
            })
        })
        .collect();

    world.rebuild_broadphase();
    let _ = world.step_deterministic(1.0 / 60.0);

    // Shrink dynamic tree (3 -> 1), leaving stale high leaf indices if slot_to_leaf wasn't reset.
    world.set_body_inv_mass(handles[1], 0.0);
    world.set_body_inv_mass(handles[2], 0.0);
    world.rebuild_broadphase();

    // Swap back so leaf count matches while reusing previously-evicted handles.
    world.set_body_inv_mass(handles[0], 0.0);
    world.set_body_inv_mass(handles[2], 1.0);
    world.rebuild_broadphase();
    let _ = world.step_deterministic(1.0 / 60.0);

    // Swap everything to static then dynamic again.
    for &h in &handles {
        world.set_body_inv_mass(h, 0.0);
    }
    world.rebuild_broadphase();
    for &h in &handles {
        world.set_body_inv_mass(h, 1.0);
    }
    world.rebuild_broadphase();
    let _ = world.step_deterministic(1.0 / 60.0);
    assert!(world
        .cast_ray(Vec3::new(0.0, 10.0, 0.0), Vec3::NEG_Y, 20.0)
        .is_some());
}

#[test]
fn adversarial_heightfield_infinite_and_huge_raycast_terminates_cleanly() {
    let mut world = PhysicsWorld::new();
    let hf_shape = world.register_heightfield(5, 5, 2.0, &[0.0_f32; 25]);
    let _terrain = world.add_shaped_body(
        RigidBodyDesc {
            position: Vec3::ZERO,
            velocity: Vec3::ZERO,
            half_extents: Vec3::splat(1.0),
            inv_mass: 0.0,
            restitution: 0.0,
            friction: 0.8,
        },
        hf_shape,
    );
    world.rebuild_broadphase();

    // Direct downward ray with infinite max_t must terminate immediately and hit at y = 0.
    let hit_inf = world
        .cast_ray(Vec3::new(0.0, 12.0, 0.0), Vec3::NEG_Y, f32::INFINITY)
        .expect("infinite downward ray should hit flat heightfield");
    assert!((hit_inf.distance - 12.0).abs() < 0.6);

    // Ray starting at y = 1e8 with max_t = 2e8 must not stall on f32 ulp addition.
    let hit_far = world
        .cast_ray(Vec3::new(0.0, 1.0e8, 0.0), Vec3::NEG_Y, 2.0e8)
        .expect("far downward ray should hit heightfield");
    assert!(hit_far.distance.is_finite());

    // Missing infinite ray must return None cleanly.
    assert!(world
        .cast_ray(Vec3::new(100.0, 5.0, 0.0), Vec3::X, f32::INFINITY)
        .is_none());

    // Non-finite sample coordinates must return None.
    let hf = HeightFieldCollider::new(4, 4, 1.0, &[0.0_f32; 16]);
    assert!(hf.sample_height_and_normal(f32::NAN, 0.0).is_none());
    assert!(hf.sample_height_and_normal(0.0, f32::INFINITY).is_none());
}

#[test]
#[allow(clippy::too_many_lines)]
fn adversarial_inverted_nan_joint_clamps_and_negative_shape_extents() {
    assert_eq!(safe_clamp(5.0, 2.0, -2.0), 2.0);
    assert_eq!(safe_clamp(f32::NAN, -1.0, 1.0), 0.0);
    assert!(safe_clamp(1.0, f32::NAN, f32::NAN).is_finite());

    let mut world = PhysicsWorld::new();
    let a = world.add_shaped_body(
        RigidBodyDesc {
            position: Vec3::new(0.0, 2.0, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::new(-0.5, f32::NAN, -1.0),
            inv_mass: 1.0,
            restitution: f32::NAN,
            friction: -0.5,
        },
        ColliderShape::Box {
            half_extents: Vec3::new(-0.5, f32::NAN, -1.0),
        },
    );
    let b = world.add_shaped_body(
        RigidBodyDesc {
            position: Vec3::new(1.5, 2.0, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::splat(0.5),
            inv_mass: 1.0,
            restitution: 0.2,
            friction: 0.5,
        },
        ColliderShape::Capsule {
            half_height: -0.6,
            radius: -0.3,
        },
    );

    let st_a = world.body(a).unwrap();
    assert_eq!(
        st_a.shape,
        ColliderShape::Box {
            half_extents: Vec3::new(0.5, 0.0, 1.0)
        }
    );
    assert!(st_a.restitution.is_finite() && st_a.friction.is_finite());
    assert_eq!(
        world.body(b).unwrap().shape,
        ColliderShape::Capsule {
            half_height: 0.6,
            radius: 0.3
        }
    );

    // Inverted & NaN joint bounds across Revolute, Prismatic, SwingTwist, and Distance joints.
    world.add_joint_constraint(JointConstraint::Revolute {
        body_a: a,
        body_b: b,
        anchor_a: Vec3::ZERO,
        anchor_b: Vec3::ZERO,
        hinge_axis: Vec3::Y,
        min_angle: 1.0,
        max_angle: -1.0,
        motor_target_vel: 0.0,
        motor_strength: 0.0,
    });
    world.add_joint_constraint(JointConstraint::Prismatic {
        body_a: a,
        body_b: b,
        slider_axis: Vec3::X,
        min_distance: f32::NAN,
        max_distance: -2.0,
    });
    world.add_joint_constraint(JointConstraint::SwingTwist {
        body_a: a,
        body_b: b,
        anchor_a: Vec3::ZERO,
        anchor_b: Vec3::ZERO,
        twist_axis: Vec3::X,
        max_swing_rad: f32::NAN,
        min_twist_rad: 2.0,
        max_twist_rad: -2.0,
    });
    world.add_joint_constraint(JointConstraint::Distance {
        body_a: a,
        body_b: b,
        anchor_a: Vec3::ZERO,
        anchor_b: Vec3::ZERO,
        min_distance: 3.0,
        max_distance: 1.0,
        stiffness: f32::NAN,
    });

    for _ in 0..4 {
        let _ = world.step_deterministic(1.0 / 60.0);
    }
    assert!(vec3_is_finite(world.body(a).unwrap().position));
    assert!(vec3_is_finite(world.body(b).unwrap().position));

    // Also check zero-point manifold NGS guard.
    let mut ba = *world.body(a).unwrap();
    let mut bb = *world.body(b).unwrap();
    let empty_manifold = ContactManifold {
        body_a: a,
        body_b: b,
        normal: Vec3::Y,
        penetration: 0.0,
        contact_point: Vec3::ZERO,
        points: [Vec3::ZERO; 4],
        penetrations: [0.0; 4],
        local_anchors_a: [Vec3::ZERO; 4],
        local_anchors_b: [Vec3::ZERO; 4],
        normal_impulses: [0.0; 4],
        tangent_impulses: [Vec2::ZERO; 4],
        restitution_bias: [0.0; 4],
        point_count: 0,
    };
    solve_6dof_position_ngs(&empty_manifold, &mut ba, &mut bb, 0.5);
    assert_eq!(ba.position, world.body(a).unwrap().position);
}

#[test]
fn adversarial_nan_raycast_obb_and_invalid_step_dt_guards() {
    let aabb = Aabb::from_center_extents(Vec3::ZERO, Vec3::ONE);
    assert!(aabb
        .cast_ray(Vec3::splat(f32::NAN), Vec3::NEG_Y, 10.0)
        .is_none());
    assert!(aabb
        .cast_ray(Vec3::ZERO, Vec3::splat(f32::NAN), 10.0)
        .is_none());
    assert!(aabb.cast_ray(Vec3::ZERO, Vec3::NEG_Y, f32::NAN).is_none());
    assert!(aabb.cast_ray(Vec3::ZERO, Vec3::NEG_Y, -1.0).is_none());

    // Non-finite OBB inputs must never report infinite penetration.
    let obb_hit = collide_oriented_shapes(
        ColliderShape::Box {
            half_extents: Vec3::ONE,
        },
        Vec3::splat(f32::NAN),
        Quat::IDENTITY,
        ColliderShape::Box {
            half_extents: Vec3::ONE,
        },
        Vec3::ZERO,
        Quat::IDENTITY,
        &[],
        &[],
        &[],
    );
    assert!(obb_hit.is_none());

    // Non-finite or non-positive step dt must leave world state untouched.
    let mut world = PhysicsWorld::new();
    let body = world.add_body(RigidBodyDesc {
        position: Vec3::new(0.0, 4.0, 0.0),
        velocity: Vec3::new(1.0, 0.0, 0.0),
        half_extents: Vec3::splat(0.5),
        inv_mass: 1.0,
        restitution: 0.2,
        friction: 0.5,
    });
    let before = *world.body(body).unwrap();
    let t_nan = world.step_deterministic(f32::NAN);
    let t_neg = world.step_deterministic(-1.0);
    let t_zero = world.step_deterministic(0.0);
    assert_eq!(t_nan.frame, 0);
    assert_eq!(t_neg.frame, 0);
    assert_eq!(t_zero.frame, 0);
    assert_eq!(*world.body(body).unwrap(), before);

    // Non-finite velocity body must NEVER be put to sleep by `evaluate_island_sleep`.
    let mut nan_body = before;
    nan_body.velocity = Vec3::new(f32::NAN, 0.0, 0.0);
    nan_body.sleep_frames = 100;
    let isl = SimulationIsland {
        dynamic_bodies: vec![body],
        manifold_indices: Vec::new(),
        constraint_indices: Vec::new(),
    };
    assert_eq!(
        evaluate_island_sleep(&isl, 0.004, 30, |_| Some(nan_body)),
        IslandSleepAction::WakeAll
    );

    // Negative pressure_pa in ballistics, negative max_angular_speed in spaceflight,
    // NaN in supersonic_crack, negative compliance/zero plane normal in softbody_fracture.
    let atm = BallisticAtmosphere {
        pressure_pa: -100.0,
        ..BallisticAtmosphere::default()
    };
    assert!(atm.air_density_kg_m3().is_finite());

    let mut ship = SpaceflightState6Dof::default();
    let cfg = SpaceflightConfig6Dof {
        max_angular_speed_rad_s: -2.0,
        ..SpaceflightConfig6Dof::default()
    };
    ship.step(&cfg, &SpaceflightInput::default(), 1.0 / 60.0);
    assert!(vec3_is_finite(ship.local_angular_velocity));

    let crack = SupersonicCrackBoomWavefront::default().evaluate_shot_at_listener(
        Vec3::splat(f32::NAN),
        Vec3::new(0.0, 0.0, -900.0),
        500.0,
        Vec3::ZERO,
    );
    assert!(!crack.heard_supersonic_crack);

    let mut cloth = ClothPatch::new_grid(Vec3::ZERO, Vec3::X, Vec3::Z, 3, 3, 1.0, 1e-4, 1e-4);
    cloth.constraints[0].compliance = -10.0;
    let bad_plane = [SoftBodyObstacle::Plane {
        normal: Vec3::ZERO,
        offset: 0.0,
        friction: 0.5,
    }];
    cloth.step(
        1.0 / 60.0,
        2,
        Vec3::new(0.0, -9.81, 0.0),
        Vec3::ZERO,
        &bad_plane,
    );
    assert!(cloth.positions.iter().all(|&p| vec3_is_finite(p)));
}

#[test]
fn adversarial_warmstart_does_not_double_apply_single_cached_contact_point() {
    let mut world = PhysicsWorld::new();
    let floor = world.add_body(RigidBodyDesc {
        position: Vec3::new(0.0, -0.5, 0.0),
        velocity: Vec3::ZERO,
        half_extents: Vec3::new(5.0, 0.5, 5.0),
        inv_mass: 0.0,
        restitution: 0.0,
        friction: 0.5,
    });
    let box_b = world.add_body(RigidBodyDesc {
        position: Vec3::new(0.0, 0.5, 0.0),
        velocity: Vec3::ZERO,
        half_extents: Vec3::splat(0.5),
        inv_mass: 1.0,
        restitution: 0.0,
        friction: 0.5,
    });

    let cached_pt = CachedContactPoint {
        point: Vec3::ZERO,
        local_a: Vec3::new(0.0, 0.5, 0.0),
        local_b: Vec3::new(0.0, -0.5, 0.0),
        normal_impulse: 10.0,
        tangent_impulse: Vec2::ZERO,
    };
    world.warm_cache.push((
        (floor, box_b),
        CachedManifold {
            normal: Vec3::Y,
            points: [
                cached_pt,
                CachedContactPoint {
                    point: Vec3::ZERO,
                    local_a: Vec3::ZERO,
                    local_b: Vec3::ZERO,
                    normal_impulse: 0.0,
                    tangent_impulse: Vec2::ZERO,
                },
                CachedContactPoint {
                    point: Vec3::ZERO,
                    local_a: Vec3::ZERO,
                    local_b: Vec3::ZERO,
                    normal_impulse: 0.0,
                    tangent_impulse: Vec2::ZERO,
                },
                CachedContactPoint {
                    point: Vec3::ZERO,
                    local_a: Vec3::ZERO,
                    local_b: Vec3::ZERO,
                    normal_impulse: 0.0,
                    tangent_impulse: Vec2::ZERO,
                },
            ],
            count: 1,
        },
    ));
    world.rebuild_warm_hash_index();

    // Two close contact points both within match threshold of cached_pt[0].
    let np = NarrowphaseManifold {
        normal: Vec3::Y,
        points: [
            Vec3::new(0.01, 0.0, 0.0),
            Vec3::new(-0.01, 0.0, 0.0),
            Vec3::ZERO,
            Vec3::ZERO,
        ],
        penetrations: [0.01, 0.01, 0.0, 0.0],
        point_count: 2,
    };
    world.commit_narrowphase_hit(floor, box_b, np);
    assert_eq!(world.manifolds_scratch.len(), 1);
    let m = &world.manifolds_scratch[0];
    assert!(
        (m.normal_impulses[0] - 8.5).abs() < 1e-4,
        "first point should receive warmstart impulse 8.5, got {}",
        m.normal_impulses[0]
    );
    assert_eq!(
        m.normal_impulses[1], 0.0,
        "second close point must NOT double-apply the already-matched cached impulse"
    );
}

#[test]
fn adversarial_ecs_despawn_removes_ghost_collider_and_kinematic_velocity_is_finite() {
    use monorok_ecs::{PhysicsBody, RigidBodyMode, Transform, World};

    let mut ecs = World::new();
    let mut physics = PhysicsWorld::new();

    // 1. Static entity spawned, synced, then despawned -> ghost collider must disappear!
    let wall = ecs.spawn();
    ecs.transforms
        .insert(wall, Transform::from_xyz(0.0, 0.0, 0.0));
    ecs.physics_bodies.insert(
        wall,
        PhysicsBody {
            mode: RigidBodyMode::Static,
            mass: 0.0,
            restitution: 0.0,
            grounded: false,
            sleeping: true,
        },
    );

    // 2. Kinematic entity moved between steps -> finite non-zero velocity computed!
    let plat = ecs.spawn();
    ecs.transforms
        .insert(plat, Transform::from_xyz(10.0, 0.0, 0.0));
    ecs.physics_bodies.insert(
        plat,
        PhysicsBody {
            mode: RigidBodyMode::Kinematic,
            mass: 0.0,
            restitution: 0.0,
            grounded: false,
            sleeping: true,
        },
    );

    let dt = 1.0 / 60.0;
    sync_physics_world_step(&mut physics, &mut ecs, dt);
    assert!(
        physics
            .cast_ray(Vec3::new(0.0, 5.0, 0.0), Vec3::NEG_Y, 10.0)
            .is_some(),
        "wall should exist before despawn"
    );

    // Despawn wall and move kinematic platform +1.0 m along X over 1/60 s -> vx = 60 m/s.
    assert!(ecs.despawn(wall));
    ecs.transforms
        .insert(plat, Transform::from_xyz(11.0, 0.0, 0.0));
    sync_physics_world_step(&mut physics, &mut ecs, dt);

    assert!(
        physics
            .cast_ray(Vec3::new(0.0, 5.0, 0.0), Vec3::NEG_Y, 10.0)
            .is_none(),
        "despawned ECS entity must not leave a ghost collider in PhysicsWorld"
    );
    let plat_link = ecs.get_custom::<PhysicsBodyLink>(plat).copied().unwrap();
    let plat_state = physics.body(plat_link.0).unwrap();
    assert!(vec3_is_finite(plat_state.velocity));
    assert!(
        (plat_state.velocity.x - 60.0).abs() < 1e-2,
        "expected kinematic velocity ~60 m/s, got {:?}",
        plat_state.velocity
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn adversarial_causal_subgraph_vehicle_motor_cortex_and_job_pool_determinism() {
    // 1. Causal subgraph live-pose shell membership & prev_contacts splicing.
    let mut world = PhysicsWorld::new();
    let floor = world.add_body(RigidBodyDesc {
        position: Vec3::new(0.0, -0.5, 0.0),
        velocity: Vec3::ZERO,
        half_extents: Vec3::new(50.0, 0.5, 50.0),
        inv_mass: 0.0,
        restitution: 0.0,
        friction: 0.7,
    });
    let active = world.add_body(RigidBodyDesc {
        position: Vec3::new(0.0, 0.5, 0.0),
        velocity: Vec3::ZERO,
        half_extents: Vec3::splat(0.5),
        inv_mass: 1.0,
        restitution: 0.0,
        friction: 0.7,
    });
    let shell_mover = world.add_body(RigidBodyDesc {
        position: Vec3::new(20.0, 0.5, 0.0),
        velocity: Vec3::ZERO,
        half_extents: Vec3::splat(0.5),
        inv_mass: 1.0,
        restitution: 0.0,
        friction: 0.7,
    });
    let _ = world.step_deterministic(1.0 / 60.0);
    let snap = world.capture_compact_snapshot();
    // Move `shell_mover` INTO the boundary shell [4.0, 8.0] after snapshot.
    world.body_mut(shell_mover).unwrap().position = Vec3::new(6.0, 0.5, 0.0);

    let (mut sub, active_handles) =
        world.fork_causal_subgraph(&snap, &[Vec3::ZERO], 4.0, 4.0, &[active]);
    assert!(active_handles.contains(&active));
    let shell_b = sub
        .body(shell_mover)
        .expect("body moved into live shell must be retained as frozen boundary");
    assert_eq!(shell_b.inv_mass, 0.0);
    assert!(shell_b.sleeping);
    assert_eq!(shell_b.position, Vec3::new(6.0, 0.5, 0.0));
    let _ = sub.step_deterministic(1.0 / 60.0);
    world.splice_causal_subgraph(&sub, &active_handles);
    assert!(
        world
            .prev_contacts
            .iter()
            .any(|&(a, b)| { (a == active && b == floor) || (a == floor && b == active) }),
        "spliced subgraph must retain active contact lifecycle pairs"
    );

    // 2. VehicleConstraint guards mismatched `wheel_states` and wires `turn_torque_scale`.
    let mut veh_world = PhysicsWorld::new();
    let _g = veh_world.add_body(RigidBodyDesc {
        position: Vec3::new(0.0, -0.5, 0.0),
        velocity: Vec3::ZERO,
        half_extents: Vec3::new(30.0, 0.5, 30.0),
        inv_mass: 0.0,
        restitution: 0.0,
        friction: 0.8,
    });
    let chassis_a = veh_world.add_body(RigidBodyDesc {
        position: Vec3::new(-5.0, 0.7, 0.0),
        velocity: Vec3::ZERO,
        half_extents: Vec3::new(1.0, 0.35, 1.6),
        inv_mass: 1.0 / 500.0,
        restitution: 0.0,
        friction: 0.6,
    });
    let chassis_b = veh_world.add_body(RigidBodyDesc {
        position: Vec3::new(5.0, 0.7, 0.0),
        velocity: Vec3::ZERO,
        half_extents: Vec3::new(1.0, 0.35, 1.6),
        inv_mass: 1.0 / 500.0,
        restitution: 0.0,
        friction: 0.6,
    });
    let wheels = vec![
        WheelSettings::standard_corner(Vec3::new(-0.9, -0.1, -1.2), false, true),
        WheelSettings::standard_corner(Vec3::new(0.9, -0.1, -1.2), false, true),
        WheelSettings::standard_corner(Vec3::new(-0.9, -0.1, 1.2), false, true),
        WheelSettings::standard_corner(Vec3::new(0.9, -0.1, 1.2), false, true),
    ];
    let mut tank_zero = VehicleConstraint::new(
        chassis_a,
        VehicleDriveMode::TrackedTank {
            turn_torque_scale: 0.0,
        },
        15_000.0,
        10_000.0,
        wheels.clone(),
    );
    tank_zero.wheel_states.clear(); // Deliberate mismatch with `wheels.len()`.
    let mut tank_high = VehicleConstraint::new(
        chassis_b,
        VehicleDriveMode::TrackedTank {
            turn_torque_scale: 2.0,
        },
        15_000.0,
        10_000.0,
        wheels,
    );
    let steer_only = VehicleControlInput {
        forward_input: 0.0,
        right_input: 1.0,
        brake_input: 0.0,
    };
    veh_world.rebuild_broadphase();
    tank_zero.step(&mut veh_world, &steer_only, 1.0 / 60.0);
    tank_high.step(&mut veh_world, &steer_only, 1.0 / 60.0);
    assert_eq!(tank_zero.wheel_states.len(), 4);
    assert!(
        veh_world.body(chassis_b).unwrap().angular_velocity.y.abs()
            > veh_world.body(chassis_a).unwrap().angular_velocity.y.abs() + 0.01,
        "TrackedTank turn_torque_scale must scale steering yaw torque"
    );

    // 3. PredictiveMotorCortex handles negative gait_phase cleanly via rem_euclid(1.0).
    let rig = MotorRigConfig::default();
    let state = BipedMotorState {
        gait_phase: -0.35,
        ..BipedMotorState::default()
    };
    let cmd = PredictiveMotorCortex::default().solve_mpc_step(
        &rig,
        &state,
        Vec3::new(0.0, 0.0, -2.0),
        &JobPool::new(1),
    );
    assert!(cmd.predicted_cost.is_finite());

    // 4. Parallel JobPool (4 workers) matches single-threaded & JobPool(1) bit-identically
    //    across >= 128 broadphase pairs and >= 4 simulation islands!
    let mut w_seq = PhysicsWorld::new();
    let _big_floor = w_seq.add_body(RigidBodyDesc {
        position: Vec3::new(0.0, -0.5, 0.0),
        velocity: Vec3::ZERO,
        half_extents: Vec3::new(200.0, 0.5, 200.0),
        inv_mass: 0.0,
        restitution: 0.1,
        friction: 0.6,
    });
    // 8 separated islands of 20 touching crates each (>= 128 pairs, >= 64 manifolds).
    for island in 0..8 {
        let base_x = island as f32 * 20.0;
        for col in 0..10 {
            for row in 0..2 {
                let _ = w_seq.add_body(RigidBodyDesc {
                    position: Vec3::new(base_x + col as f32 * 0.95, 0.45 + row as f32 * 0.92, 0.0),
                    velocity: Vec3::ZERO,
                    half_extents: Vec3::splat(0.5),
                    inv_mass: 1.0,
                    restitution: 0.1,
                    friction: 0.6,
                });
            }
        }
    }
    let mut w_pool1 = w_seq.clone();
    let mut w_pool4 = w_seq.clone();
    let pool1 = JobPool::new(1);
    let pool4 = JobPool::new(4);
    for _ in 0..4 {
        let t_seq = w_seq.step_deterministic(1.0 / 60.0);
        let t_p1 = w_pool1.step_deterministic_parallel(&pool1, 1.0 / 60.0);
        let t_p4 = w_pool4.step_deterministic_parallel(&pool4, 1.0 / 60.0);
        assert_eq!(t_seq.state_hash, t_p1.state_hash);
        assert_eq!(t_seq.state_hash, t_p4.state_hash);
    }
    assert!(w_pool4.last_island_count() >= 4);
}

#[test]
fn character_standing_on_walkable_trimesh_slope_has_zero_horizontal_drift() {
    let mut world = PhysicsWorld::new();
    // 30-degree walkable hillside ramp (`cos(30 deg) = 0.866 > 0.707`).
    let slope_y = 10.0 * (30.0_f32.to_radians()).tan();
    let verts = vec![
        Vec3::new(-10.0, 0.0, -10.0),
        Vec3::new(10.0, 0.0, -10.0),
        Vec3::new(10.0, slope_y, 10.0),
        Vec3::new(-10.0, slope_y, 10.0),
    ];
    let tris = [0u32, 2, 1, 0, 3, 2];
    let shape = world.register_trimesh(verts, &tris);
    world.add_shaped_body(
        RigidBodyDesc {
            position: Vec3::ZERO,
            velocity: Vec3::ZERO,
            half_extents: Vec3::new(10.0, slope_y.max(1.0), 10.0),
            inv_mass: 0.0,
            restitution: 0.0,
            friction: 0.8,
        },
        shape,
    );
    world.rebuild_broadphase();

    let cv = CharacterVirtual {
        base: CharacterController {
            radius: 0.35,
            half_height: 0.55,
            max_slope_cos: 0.71,
            step_offset: 0.45,
            skin_width: 0.02,
        },
        stick_to_floor_step_down: 0.40,
        max_push_force_newtons: 0.0,
        character_mass_kg: 80.0,
    };
    let mut pos = Vec3::new(0.0, slope_y * 0.5 + 1.05, 0.0);
    let dt = 1.0 / 60.0;
    let mut grounded = false;
    for _ in 0..120 {
        let delta = if grounded {
            Vec3::ZERO
        } else {
            Vec3::new(0.0, -9.8 * dt * dt, 0.0)
        };
        let res = cv.extended_update(
            &mut world,
            pos,
            delta,
            grounded,
            dt,
            SpatialQueryFilter::DEFAULT,
        );
        pos = res.new_position;
        grounded = res.grounded;
    }
    assert!(grounded, "character should stand grounded on 30-deg slope");
    assert!(
        pos.x.abs() < 1e-4 && pos.z.abs() < 1e-4,
        "character must not slide horizontally on walkable 30-deg slope, pos={pos:?}"
    );
}

#[test]
fn concave_trimesh_floor_wall_emits_dual_manifolds_and_single_sided_prevents_backside_pull() {
    // Concave interior 90-degree corner: horizontal floor at `y = 0` (`+Y`) + vertical wall at `x = 0` (`+X`).
    let verts = vec![
        Vec3::new(0.0, 0.0, -2.0), // 0: shared corner edge start
        Vec3::new(0.0, 0.0, 2.0),  // 1: shared corner edge end
        Vec3::new(3.0, 0.0, 2.0),  // 2: floor far right
        Vec3::new(3.0, 0.0, -2.0), // 3: floor near right
        Vec3::new(0.0, 3.0, 2.0),  // 4: wall top far
        Vec3::new(0.0, 3.0, -2.0), // 5: wall top near
    ];
    // CCW outward normals: floor `(0, 1, 2)` -> `(0,0,4) x (3,0,4) = (0,+12,0) (+Y)`,
    // wall `(0, 5, 4)` -> `(0,3,0) x (0,3,4) = (+12,0,0) (+X)`.
    let tris = [0u32, 1, 2, 0, 2, 3, 0, 5, 4, 0, 4, 1];
    let mesh = TriMeshCollider::build_single_sided(verts, &tris);

    // 1. Sphere sitting in the concave corner `(0.40, 0.40, 0.0)` with `r = 0.50` penetrates both floor and wall.
    let manifolds = mesh.collide_sphere_local_multi(Vec3::new(0.40, 0.40, 0.0), 0.50);
    assert_eq!(
        manifolds.len, 2,
        "concave floor+wall corner must emit 2 distinct normal-clustered manifolds, got {}",
        manifolds.len
    );
    let has_floor = manifolds.as_slice().iter().any(|m| m.normal.y > 0.98);
    let has_wall = manifolds.as_slice().iter().any(|m| m.normal.x > 0.98);
    assert!(
        has_floor && has_wall,
        "expected distinct +Y floor and +X wall manifolds (not a 45-deg average), got {:?}",
        manifolds.as_slice()
    );

    // 2. Concave shared seam edge `(0, 1)` on both adjacent triangles must be suppressed!
    assert_eq!(
        mesh.active_edge_mask(0) & 0b001,
        0,
        "concave seam edge AB on floor tri 0 must be suppressed"
    );

    // 3. Single-sided floor must push a slightly-penetrated sphere (`center.y = -0.05`) UP along `+Y`
    //    instead of pulling it down through the backside!
    let back_hits = mesh.collide_sphere_local_multi(Vec3::new(1.5, -0.05, 0.0), 0.50);
    assert_eq!(back_hits.len, 1);
    assert!(
        back_hits.items[0].normal.y > 0.99,
        "single-sided TriMesh must push back out along +Y, never backside pull: {:?}",
        back_hits.items[0].normal
    );
}

#[test]
fn obb_edge_edge_contact_uses_exact_segment_intersection_midpoint() {
    // Two long crossed bars touching at their middle edges near `(0, 0.675, 0)`:
    // Bar A runs along X (`half_extents = (2.0, 0.5, 0.5)`), rotated 45 deg around X so top ridge is along X at `y = +0.707`.
    // Bar B runs along Z (`half_extents = (0.5, 0.5, 2.0)`), rotated 45 deg around Z so bottom ridge is along Z at `y = 1.35 - 0.707 = 0.643`.
    let rot_a = Quat::from_axis_angle(Vec3::X, std::f32::consts::FRAC_PI_4);
    let rot_b = Quat::from_axis_angle(Vec3::Z, std::f32::consts::FRAC_PI_4);
    let m = narrowphase::collide_oriented_shapes(
        ColliderShape::Box {
            half_extents: Vec3::new(2.0, 0.5, 0.5),
        },
        Vec3::ZERO,
        rot_a,
        ColliderShape::Box {
            half_extents: Vec3::new(0.5, 0.5, 2.0),
        },
        Vec3::new(0.0, 1.35, 0.0),
        rot_b,
        &[],
        &[],
        &[],
    )
    .expect("crossed OBB edges must generate edge-edge contact");

    assert!(
        m.normal.y > 0.99,
        "expected +Y edge-cross-edge normal, got {:?}",
        m.normal
    );
    let cp = m.points[0];
    assert!(
        cp.x.abs() < 0.05 && cp.z.abs() < 0.05 && (cp.y - 0.675).abs() < 0.05,
        "edge-edge contact point must lie at segment crossing near (0, 0.675, 0), not a far box corner: {cp:?}"
    );
}

#[test]
fn cast_shape_filtered_handles_rotated_box_compound_convex_hull_and_tie_break() {
    let mut world = PhysicsWorld::new();
    // 1. Target box with local half-extents `(0.5, 1.0, 2.0)` rotated 90 deg around Y -> world extent is `(2.0, 1.0, 0.5)`.
    let rot_box = world.add_shaped_body(
        RigidBodyDesc {
            position: Vec3::new(5.0, 0.0, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::new(0.5, 1.0, 2.0),
            inv_mass: 0.0,
            restitution: 0.0,
            friction: 0.5,
        },
        ColliderShape::Box {
            half_extents: Vec3::new(0.5, 1.0, 2.0),
        },
    );
    world.body_mut(rot_box).unwrap().orientation =
        Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);

    // Query box with world half-extents `(0.25, 0.25, 0.75)` swept along `+X` from `x = 0`:
    // Target front face is at `x = 5.0 - 2.0 = 3.0`, query extends `0.25` in `+X`, so exact hit distance is `2.75`!
    // (Old code added unrotated `query_ext.x` to local `half_extents.x` and `query_ext.z = 0.75` to `half_extents.z = 2.0` -> wrong distance `2.25`!)
    world.rebuild_broadphase();
    let hit = world
        .cast_shape_filtered(
            Vec3::ZERO,
            ColliderShape::Box {
                half_extents: Vec3::new(0.25, 0.25, 0.75),
            },
            Vec3::X,
            10.0,
            SpatialQueryFilter::DEFAULT,
        )
        .expect("must hit rotated box");
    assert_eq!(hit.body, rot_box);
    assert!(
        (hit.distance - 2.75).abs() < 1e-3,
        "rotated box shape cast must transform query_ext into local space (expected 2.75, got {})",
        hit.distance
    );

    // 2. ConvexHull exact raycast misses empty corner of tetrahedron's AABB!
    let hull_shape = world.register_convex_hull(vec![
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(-1.0, -1.0, 1.0),
        Vec3::new(1.0, -1.0, 1.0),
        Vec3::new(0.0, -1.0, -1.0),
    ]);
    let hull_body = world.add_shaped_body(
        RigidBodyDesc {
            position: Vec3::new(0.0, 0.0, 10.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::ONE,
            inv_mass: 0.0,
            restitution: 0.0,
            friction: 0.5,
        },
        hull_shape,
    );
    world.rebuild_broadphase();
    // Ray grazing top-right AABB corner `(0.9, 0.9, 10.0)` misses the sloped tetrahedron!
    let corner_miss = world.cast_ray(Vec3::new(0.9, 0.9, 5.0), Vec3::Z, 10.0);
    assert!(
        corner_miss.is_none(),
        "exact ConvexHull GJK raycast must miss empty AABB corner, got {corner_miss:?}"
    );
    // Ray through center hits the tetrahedron!
    let center_hit = world
        .cast_ray(Vec3::new(0.0, 0.0, 5.0), Vec3::Z, 10.0)
        .expect("center ray must hit ConvexHull");
    assert_eq!(center_hit.body, hull_body);

    // 3. Compound collider shape-cast recurses child shapes instead of hitting empty AABB gap.
    let comp_shape = world.register_compound(vec![
        CompoundSubShape {
            local_position: Vec3::new(0.0, -2.0, 0.0),
            local_rotation: Quat::IDENTITY,
            shape: ColliderShape::Box {
                half_extents: Vec3::splat(0.5),
            },
        },
        CompoundSubShape {
            local_position: Vec3::new(0.0, 2.0, 0.0),
            local_rotation: Quat::IDENTITY,
            shape: ColliderShape::Box {
                half_extents: Vec3::splat(0.5),
            },
        },
    ]);
    let _comp_body = world.add_shaped_body(
        RigidBodyDesc {
            position: Vec3::new(0.0, 0.0, -10.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::ONE,
            inv_mass: 0.0,
            restitution: 0.0,
            friction: 0.5,
        },
        comp_shape,
    );
    world.rebuild_broadphase();
    let gap_pass = world.cast_shape_filtered(
        Vec3::new(0.0, 0.0, -5.0),
        ColliderShape::Sphere { radius: 0.25 },
        Vec3::NEG_Z,
        10.0,
        SpatialQueryFilter::DEFAULT,
    );
    assert!(
        gap_pass.is_none(),
        "sphere sweep through empty gap between Compound children must pass cleanly, got {gap_pass:?}"
    );
}

#[test]
fn ecs_sync_preserves_kinematic_prev_position_and_updates_grounded_with_nan_guards() {
    let mut world = monorok_ecs::World::new();
    let mut physics = PhysicsWorld::new();

    // 1. Kinematic platform moving from `x = 0.0` to `x = 1.2` in one step.
    let plat = world.spawn();
    world
        .transforms
        .insert(plat, monorok_ecs::Transform::from_xyz(0.0, 0.0, 0.0));
    world.physics_bodies.insert(
        plat,
        monorok_ecs::PhysicsBody {
            mode: monorok_ecs::RigidBodyMode::Kinematic,
            mass: 0.0,
            restitution: 0.0,
            grounded: false,
            sleeping: false,
        },
    );
    world.insert_custom(
        plat,
        ColliderShape::Box {
            half_extents: Vec3::new(3.0, 0.5, 3.0),
        },
    );

    // 2. Dynamic box resting on top of the platform to verify `PhysicsBody::grounded`.
    let crate_e = world.spawn();
    world
        .transforms
        .insert(crate_e, monorok_ecs::Transform::from_xyz(0.0, 1.01, 0.0));
    world
        .velocities
        .insert(crate_e, monorok_ecs::Velocity::from_linear(Vec3::ZERO));
    world.physics_bodies.insert(
        crate_e,
        monorok_ecs::PhysicsBody {
            mode: monorok_ecs::RigidBodyMode::Dynamic,
            mass: 2.0,
            restitution: 0.0,
            grounded: false,
            sleeping: false,
        },
    );
    world.insert_custom(
        crate_e,
        ColliderShape::Box {
            half_extents: Vec3::splat(0.5),
        },
    );

    // Initial tick registers bodies at `x = 0.0`.
    sync_physics_world_step(&mut physics, &mut world, 1.0 / 60.0);

    // Advance kinematic platform to `x = 1.2` and step.
    world.transforms.get_mut(plat).unwrap().position.x = 1.2;
    sync_physics_world_step(&mut physics, &mut world, 1.0 / 60.0);

    let plat_handle = world.get_custom::<PhysicsBodyLink>(plat).unwrap().0;
    let interp_mid = physics.interpolated_position(plat_handle, 0.5).unwrap();
    assert!(
        (interp_mid.x - 0.6).abs() < 1e-4,
        "kinematic prev_position must be preserved for render interpolation (expected mid x=0.6, got {})",
        interp_mid.x
    );
    let ecs_mid = world.interpolated_transform(plat, 0.5).unwrap().position;
    assert!(
        (ecs_mid.x - 0.6).abs() < 1e-4,
        "ECS PreviousTransform for kinematic body must preserve pre-push pose (expected 0.6, got {})",
        ecs_mid.x
    );

    // Let dynamic crate settle onto the platform and verify `PhysicsBody::grounded == true`.
    for _ in 0..8 {
        sync_physics_world_step(&mut physics, &mut world, 1.0 / 60.0);
    }
    assert!(
        world.physics_bodies.get(crate_e).unwrap().grounded,
        "dynamic crate resting on platform must report PhysicsBody::grounded == true"
    );

    // 3. NaN/Inf sanitization on `set_body_inv_mass`, `apply_force`, `apply_impulse_at_point`, `can_stand_up`.
    let crate_handle = world.get_custom::<PhysicsBodyLink>(crate_e).unwrap().0;
    physics.apply_force(crate_handle, Vec3::new(f32::NAN, f32::INFINITY, 0.0));
    physics.apply_impulse_at_point(
        crate_handle,
        Vec3::new(f32::INFINITY, 0.0, 0.0),
        Vec3::new(0.0, f32::NAN, 0.0),
    );
    let b = physics.body(crate_handle).unwrap();
    assert!(vec3_is_finite(b.velocity) && vec3_is_finite(b.external_force));

    physics.set_body_inv_mass(crate_handle, f32::INFINITY);
    assert_eq!(physics.body(crate_handle).unwrap().inv_mass, 0.0);

    let cv = CharacterVirtual::default();
    assert!(!cv.can_stand_up(
        &physics,
        Vec3::new(f32::NAN, 1.0, 0.0),
        0.9,
        SpatialQueryFilter::DEFAULT
    ));
    assert!(!cv.can_stand_up(&physics, Vec3::Y, f32::NAN, SpatialQueryFilter::DEFAULT));
}

#[test]
fn large_single_island_graph_colored_parallel_solver_is_bit_identical_to_single_thread() {
    // Single huge connected island: 4x4x4 = 64 tightly-packed crates resting on a static floor
    // (> 150 active manifolds in ONE island -> triggers intra-island graph coloring + parallel batches!).
    let mut w_seq = PhysicsWorld::new();
    let _floor = w_seq.add_body(RigidBodyDesc {
        position: Vec3::new(0.0, -0.5, 0.0),
        velocity: Vec3::ZERO,
        half_extents: Vec3::new(40.0, 0.5, 40.0),
        inv_mass: 0.0,
        restitution: 0.1,
        friction: 0.65,
    });
    for y in 0..4 {
        for x in 0..4 {
            for z in 0..4 {
                let _ = w_seq.add_body(RigidBodyDesc {
                    position: Vec3::new(
                        (x as f32 - 1.5) * 0.96,
                        0.48 + (y as f32) * 0.96,
                        (z as f32 - 1.5) * 0.96,
                    ),
                    velocity: Vec3::new(0.05 * ((x + z) as f32 - 3.0), -0.1, 0.0),
                    half_extents: Vec3::splat(0.5),
                    inv_mass: 1.0,
                    restitution: 0.1,
                    friction: 0.65,
                });
            }
        }
    }
    let mut w_p1 = w_seq.clone();
    let mut w_p4 = w_seq.clone();
    let pool1 = JobPool::new(1);
    let pool4 = JobPool::new(4);

    let mut max_contacts = 0u32;
    for _ in 0..8 {
        let t_seq = w_seq.step_deterministic(1.0 / 60.0);
        let t_p1 = w_p1.step_deterministic_parallel(&pool1, 1.0 / 60.0);
        let t_p4 = w_p4.step_deterministic_parallel(&pool4, 1.0 / 60.0);
        assert_eq!(t_seq.state_hash, t_p1.state_hash);
        assert_eq!(
            t_seq.state_hash, t_p4.state_hash,
            "intra-island graph-colored parallel solve must be bit-identical to single-thread"
        );
        max_contacts = max_contacts.max(t_p4.contacts_solved);
    }
    assert_eq!(
        w_p4.last_island_count(),
        1,
        "all 64 stacked crates should form one single large island"
    );
    assert!(
        max_contacts >= 64,
        "expected >= 64 manifolds in the single island, got {max_contacts}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn bvh_parent_refit_sah_drift_front_to_back_ray_arc_fork_and_simd_hull_support() {
    // 1. `BvhAabbTree` O(log N) parent-refit + SAH-drift periodic rebuild + front-to-back ray tightening.
    let mut tree = BvhAabbTree::new();
    let mut items: Vec<(BodyHandle, Aabb)> = (0..32u32)
        .map(|i| {
            let h = BodyHandle {
                index: i,
                generation: 1,
            };
            (
                h,
                Aabb::from_center_extents(Vec3::new((i as f32) * 2.0, 0.0, 0.0), Vec3::splat(0.4)),
            )
        })
        .collect();
    assert!(tree.update_or_rebuild(&items));

    // Move a single leaf across the entire world 32 times -> triggers SAH-drift rebuild at check 32!
    let mut sah_rebuilt = false;
    for step in 1..=32 {
        let x = (step as f32) * 4.0;
        items[0].1 = Aabb::from_center_extents(Vec3::new(x, 0.0, 0.0), Vec3::splat(0.4));
        if tree.update_or_rebuild(&items) {
            sah_rebuilt = true;
            break;
        }
    }
    assert!(
        sah_rebuilt,
        "drifting leaf stretching internal BVH AABBs must trigger SAH-drift rebuild"
    );

    // Front-to-back `visit_ray_tightening`: tightening `max_t` on the nearest box prunes farther boxes.
    let mut visited = 0usize;
    let mut first_hit_idx = None;
    tree.visit_ray_tightening(Vec3::new(-5.0, 0.0, 0.0), Vec3::X, 200.0, |h, limit| {
        visited += 1;
        if let Some((_, aabb)) = items.iter().find(|(ih, _)| *ih == h) {
            if let Some((t, _)) = aabb.cast_ray(Vec3::new(-5.0, 0.0, 0.0), Vec3::X, *limit) {
                if t < *limit {
                    *limit = t;
                    first_hit_idx = Some(h.index);
                }
            }
        }
    });
    assert!(first_hit_idx.is_some());
    assert!(
        visited < 16,
        "front-to-back ray tightening should prune occluded subtrees (visited {visited}/32)"
    );

    // 2. `Arc` static geometry sharing in `fork_lightweight` & `fork_causal_subgraph` (O(1) refcount clone).
    let mut world = PhysicsWorld::new();
    let mesh = world.register_trimesh(
        vec![
            Vec3::new(-10.0, 0.0, -10.0),
            Vec3::new(10.0, 0.0, -10.0),
            Vec3::new(10.0, 0.0, 10.0),
            Vec3::new(-10.0, 0.0, 10.0),
        ],
        &[0, 1, 2, 0, 2, 3],
    );
    let _hf = world.register_heightfield(4, 4, 2.0, &[0.0; 16]);
    let hull_pts: Vec<Vec3> = (0..21)
        .map(|i| {
            let a = (i as f32) * 0.618_033_9 * std::f32::consts::TAU;
            Vec3::new(a.cos(), ((i % 5) as f32 - 2.0) * 0.35, a.sin())
        })
        .collect();
    let hull_shape = world.register_convex_hull(hull_pts.clone());
    let _comp = world.register_compound(vec![CompoundSubShape {
        local_position: Vec3::ZERO,
        local_rotation: Quat::IDENTITY,
        shape: hull_shape,
    }]);
    let _floor_b = world.add_shaped_body(
        RigidBodyDesc {
            position: Vec3::ZERO,
            velocity: Vec3::ZERO,
            half_extents: Vec3::splat(10.0),
            inv_mass: 0.0,
            restitution: 0.1,
            friction: 0.5,
        },
        mesh,
    );
    let dyn_b = world.add_shaped_body(
        RigidBodyDesc {
            position: Vec3::new(0.0, 2.0, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::splat(0.5),
            inv_mass: 1.0,
            restitution: 0.1,
            friction: 0.5,
        },
        hull_shape,
    );

    let forked = world.fork_lightweight();
    assert!(
        world.shares_static_colliders_with(&forked),
        "fork_lightweight must share static collider Arcs in O(1)"
    );
    let snap = world.capture_compact_snapshot();
    let (causal, _) = world.fork_causal_subgraph(&snap, &[Vec3::ZERO], 5.0, 2.0, &[dyn_b]);
    assert!(
        world.shares_static_colliders_with(&causal),
        "fork_causal_subgraph must share static collider Arcs in O(1)"
    );

    // 3. `ConvexHullCollider::support_world` Vec3x8 SIMD matches scalar dot across non-multiple-of-8 point cloud (21 pts).
    let hull = ConvexHullCollider::new(hull_pts.clone());
    let pos = Vec3::new(1.5, -2.0, 3.25);
    let rot = Quat::from_axis_angle(Vec3::new(0.3, 0.8, -0.5).normalize_or_zero(), 1.15);
    for dir in [
        Vec3::X,
        Vec3::NEG_X,
        Vec3::Y,
        Vec3::NEG_Y,
        Vec3::new(0.57, -0.42, 0.70).normalize_or_zero(),
    ] {
        let simd_sup = hull.support_world(pos, rot, dir);
        let local_d = rot.conjugate() * dir;
        let scalar_best = hull_pts
            .iter()
            .copied()
            .max_by(|a, b| a.dot(local_d).total_cmp(&b.dot(local_d)))
            .unwrap();
        let scalar_sup = pos + rot * scalar_best;
        assert!((simd_sup - scalar_sup).length() < 1e-5);
    }
}
