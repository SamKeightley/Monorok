# Local Agent Guide — Deterministic 6-DOF Physics (`monorok-physics`)

> Covers `crates/monorok-physics/`: clean-room 6-DOF rigid-body solver, BVH broadphase, XPBD constraints, characters, vehicles, and ECS sync.

## Local Commands

- Targeted test: `cargo test -p monorok-physics <test_name> -- --nocapture`
- Crate check & lint: `cargo test -p monorok-physics && cargo clippy -p monorok-physics --all-targets --all-features -- -D warnings`

## Module Map (PR #6 Parnas Split)

- `src/lib.rs`: Public crate facade, re-exports, and `PhysicsWorld` core wiring.
- `src/types.rs`: Body/collider descriptors, handles, contact/manifold types, and `PhysicsWorld` state structs.
- `src/snapshot.rs`: `PhysicsSnapshot` serialization, bit-exact FNV-1a replay digests, and causal subgraph fork/splice.
- `src/queries.rs`: Filtered raycasts, shape casts, point/AABB overlaps, and spatial query helpers.
- `src/solver.rs` & `src/dynamics6dof.rs`: 6-DOF rotational inertia, quaternion integration, XPBD/impulse solver, and joint constraints.
- `src/tests.rs`: Unit and determinism regression test suite.

## Non-Negotiable Invariants & Landmines

- **Strict `#![forbid(unsafe_code)]`:** Zero `unsafe` anywhere in physics; rely on flat index arenas and slice splitting (`split_at_mut`) for parallel solver access.
- **Zero-Alloc Hot Path (`GEN-008`):** Broadphase (`bvh.rs` fat-AABB BVH), narrowphase (`narrowphase.rs`), island coloring (`islands.rs`), and 6-DOF solver (`solver.rs`, `dynamics6dof.rs`) must reuse pre-allocated scratch buffers—never allocate on the heap per simulation step.
- **Bit-Exact Determinism (`DET-001..004`):** Never iterate `HashMap`/`HashSet` in simulation paths. Parallel `JobPool` island solves must reduce in canonical body/island index order. Sanitize external/user floats with `safe_clamp` and `vec3_is_finite`.
- **ECS Sync Contract (`ecs_sync.rs`):** `sync_physics_world_step` / `sync_physics_world_step_parallel` own two-way `World` <-> `PhysicsWorld` sync (`PhysicsBodyLink`, `Sensor`, `CollisionEvent`) inside `FixedUpdate`, reconciling despawns and `PreviousTransform` without cloning `PhysicsWorld`.
- **Rollback & Multiphysics Parity:** `fork_causal_subgraph` / `splice_causal_subgraph` and `monorok-sim` couplings (`EntropySharcGrid`, `StructuralEquilibriumGraph`) must preserve bit-identical `PhysicsSnapshot` rollback state.
