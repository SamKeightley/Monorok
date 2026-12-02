//! Inverse Causal Physics Solver (`SPEC.md DET-009` — *"Author the Outcome, Solve the Cause"*).
//!
//! Forward chaotic 6-DOF rigid-body physics, discontinuous `GJK`/`EPA` bounces, and 3D Voronoï
//! shatter (`fracture_body_voronoi`) are non-invertible and non-differentiable across topology
//! transitions.
//!
//! [`InverseTimelineSolver`] exploits [`MultiverseEngine::evaluate_parallel_futures`] across all
//! CPU cores to solve inverse physical choreography problems in milliseconds:
//! 1. **Phase 1 — Multi-Basin Halton Quasi-Random Exploration:** Evaluates `coarse_candidates`
//!    low-discrepancy parameter vectors in parallel across the `D`-dimensional parameter box
//!    `[lower, upper]` so discontinuous bounce/fracture modes never trap local search in the wrong
//!    topological basin.
//! 2. **Phase 2 — Speculative Parallel Stencil & Simplex Refinement:** Evaluates entire multi-axis
//!    pattern/Nelder-Mead stencils (`±step` axial + diagonal reflection/expansion/contraction) in
//!    a **single parallel wave per generation**, converging exponentially to `loss <= tolerance`.

#[cfg(feature = "physics")]
use monorok_core::{DeterministicRng, Vec3};
#[cfg(feature = "physics")]
use monorok_ecs::{Entity, World};
#[cfg(feature = "physics")]
use monorok_physics::{BodyHandle, PhysicsWorld};

#[cfg(feature = "physics")]
use crate::multiverse::{MultiverseEngine, SpeculativeTrajectoryPoint};

/// Configuration for [`InverseTimelineSolver`] (`DET-009`).
#[derive(Clone, Debug, PartialEq)]
pub struct InverseSolverConfig {
    pub lower_bounds: Vec<f32>,
    pub upper_bounds: Vec<f32>,
    pub coarse_candidates: usize,
    pub max_refinement_waves: u32,
    pub horizon_ticks: u32,
    pub trajectory_stride_ticks: u32,
    pub loss_tolerance: f32,
    pub seed: u32,
}

impl InverseSolverConfig {
    #[must_use]
    pub fn new(lower_bounds: Vec<f32>, upper_bounds: Vec<f32>, horizon_ticks: u32) -> Self {
        Self {
            lower_bounds,
            upper_bounds,
            coarse_candidates: 32,
            max_refinement_waves: 14,
            horizon_ticks: horizon_ticks.max(1),
            trajectory_stride_ticks: 4,
            loss_tolerance: 0.05,
            seed: 0x147E_2026,
        }
    }
}

/// Optimal causal parameter vector & 3D trajectory synthesized by [`InverseTimelineSolver`].
#[cfg(feature = "physics")]
#[derive(Clone, Debug, PartialEq)]
pub struct InverseCausalSolution {
    pub optimal_params: Vec<f32>,
    /// Non-negative terminal objective loss (`0.0` = exact target match).
    pub terminal_loss: f32,
    pub converged: bool,
    pub waves_executed: u32,
    pub timelines_simulated: usize,
    pub terminal_state_digest: u64,
    pub trajectories: Vec<(Entity, Vec<SpeculativeTrajectoryPoint>)>,
}

/// Zero-gradient parallel multi-basin inverse physics & fracture choreography solver (`DET-009`).
#[derive(Clone, Copy, Debug, Default)]
pub struct InverseTimelineSolver;

#[cfg(feature = "physics")]
impl InverseTimelineSolver {
    /// Solves for the initial parameter vector `params` in `[lower_bounds, upper_bounds]` that
    /// minimizes non-negative `evaluate_loss(params, terminal_world, terminal_physics)` after
    /// `config.horizon_ticks` deterministic simulation steps.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn solve_parameters<StepFn, LossFn>(
        root_world: &World,
        root_physics: &PhysicsWorld,
        config: &InverseSolverConfig,
        tracked_entities: &[Entity],
        step_with_params: StepFn,
        evaluate_loss: LossFn,
    ) -> Option<InverseCausalSolution>
    where
        StepFn: Fn(&[f32], u32, &mut World, &mut PhysicsWorld, &mut DeterministicRng) + Sync,
        LossFn: Fn(&[f32], &World, &PhysicsWorld) -> f32 + Sync,
    {
        let dim = config.lower_bounds.len();
        if dim == 0 || dim != config.upper_bounds.len() {
            return None;
        }

        let clamp_params = |mut p: Vec<f32>| -> Vec<f32> {
            for d in 0..dim {
                let lo = config.lower_bounds[d].min(config.upper_bounds[d]);
                let hi = config.lower_bounds[d].max(config.upper_bounds[d]);
                p[d] = p[d].clamp(lo, hi);
            }
            p
        };

        // Phase 1: Deterministic Halton low-discrepancy global multi-basin sweep!
        let coarse_n = config.coarse_candidates.max(8);
        let primes = [2u32, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
        let mut coarse_batch: Vec<Vec<f32>> = Vec::with_capacity(coarse_n);
        // Include box center as candidate 0.
        coarse_batch.push(
            (0..dim)
                .map(|d| f32::midpoint(config.lower_bounds[d], config.upper_bounds[d]))
                .collect(),
        );
        for idx in 1..coarse_n {
            let mut pt = Vec::with_capacity(dim);
            for d in 0..dim {
                let base = primes[d % primes.len()];
                let u = halton_radical_inverse(idx as u32 + (config.seed & 0xFF), base);
                let lo = config.lower_bounds[d].min(config.upper_bounds[d]);
                let hi = config.lower_bounds[d].max(config.upper_bounds[d]);
                pt.push(lo + (hi - lo) * u);
            }
            coarse_batch.push(pt);
        }

        let mut total_timelines = coarse_batch.len();
        let coarse_outcomes = MultiverseEngine::evaluate_parallel_futures(
            root_world,
            root_physics,
            &coarse_batch,
            config.horizon_ticks,
            config.trajectory_stride_ticks,
            tracked_entities,
            config.seed,
            |cand, step, w, p, rng| step_with_params(cand, step, w, p, rng),
            |cand, w, p| -evaluate_loss(cand, w, p).max(0.0),
        );

        // Rank coarse outcomes (highest utility == lowest non-negative loss).
        let mut ranked_indices: Vec<usize> = (0..coarse_outcomes.len()).collect();
        ranked_indices.sort_by(|&a, &b| {
            coarse_outcomes[b]
                .utility_score
                .total_cmp(&coarse_outcomes[a].utility_score)
        });

        let best_coarse_idx = *ranked_indices.first()?;
        let mut best_params = coarse_batch[best_coarse_idx].clone();
        let mut best_outcome = coarse_outcomes[best_coarse_idx].clone();
        let mut best_loss = (-best_outcome.utility_score).max(0.0);

        // Seed second-best basin direction for Nelder-Mead line reflection/expansion!
        let mut prev_best_params = ranked_indices
            .get(1)
            .map_or_else(|| best_params.clone(), |&idx| coarse_batch[idx].clone());

        let mut step_radii: Vec<f32> = (0..dim)
            .map(|d| (config.upper_bounds[d] - config.lower_bounds[d]).abs() * 0.22)
            .collect();

        let mut waves_executed = 1u32;
        if best_loss <= config.loss_tolerance {
            return Some(InverseCausalSolution {
                optimal_params: best_params,
                terminal_loss: best_loss,
                converged: true,
                waves_executed,
                timelines_simulated: total_timelines,
                terminal_state_digest: best_outcome.state_digest,
                trajectories: best_outcome.trajectories,
            });
        }

        // Phase 2: Parallel Speculative Pattern + Simplex Line-Search Waves!
        for wave in 0..config.max_refinement_waves {
            waves_executed += 1;
            let mut stencil: Vec<Vec<f32>> = Vec::with_capacity(2 * dim + 6);

            // Axial perturbations `±step_radii[d]` and half-steps `±0.5 * step_radii[d]`.
            for d in 0..dim {
                let r = step_radii[d];
                if r <= 1.0e-6 {
                    continue;
                }
                let mut plus = best_params.clone();
                plus[d] += r;
                stencil.push(clamp_params(plus));

                let mut minus = best_params.clone();
                minus[d] -= r;
                stencil.push(clamp_params(minus));
            }

            // Nelder-Mead momentum / reflection (`alpha = 1.0`), expansion (`gamma = 2.0`),
            // and contraction (`rho = 0.5`) along `(best_params - prev_best_params)`!
            for &scale in &[0.5f32, 1.0, 2.0, -0.5] {
                let mut line_pt = Vec::with_capacity(dim);
                for d in 0..dim {
                    let dir = best_params[d] - prev_best_params[d];
                    let fallback = if dir.abs() > 1.0e-5 {
                        dir * scale
                    } else {
                        step_radii[d]
                            * scale
                            * (if (wave + d as u32) % 2 == 0 {
                                1.0
                            } else {
                                -1.0
                            })
                    };
                    line_pt.push(best_params[d] + fallback);
                }
                stencil.push(clamp_params(line_pt));
            }

            if stencil.is_empty() {
                break;
            }

            total_timelines += stencil.len();
            let wave_outcomes = MultiverseEngine::evaluate_parallel_futures(
                root_world,
                root_physics,
                &stencil,
                config.horizon_ticks,
                config.trajectory_stride_ticks,
                tracked_entities,
                config.seed.wrapping_add(wave + 1),
                |cand, step, w, p, rng| step_with_params(cand, step, w, p, rng),
                |cand, w, p| -evaluate_loss(cand, w, p).max(0.0),
            );

            let mut improved = false;
            for (idx, out) in wave_outcomes.into_iter().enumerate() {
                let loss = (-out.utility_score).max(0.0);
                if loss + 1.0e-6 < best_loss {
                    prev_best_params.clone_from(&best_params);
                    best_params.clone_from(&stencil[idx]);
                    best_loss = loss;
                    best_outcome = out;
                    improved = true;
                }
            }

            if best_loss <= config.loss_tolerance {
                break;
            }
            if improved {
                for r in &mut step_radii {
                    *r *= 0.85;
                }
            } else {
                for r in &mut step_radii {
                    *r *= 0.5;
                }
            }
        }

        Some(InverseCausalSolution {
            optimal_params: best_params,
            terminal_loss: best_loss,
            converged: best_loss <= config.loss_tolerance,
            waves_executed,
            timelines_simulated: total_timelines,
            terminal_state_digest: best_outcome.state_digest,
            trajectories: best_outcome.trajectories,
        })
    }

    /// High-level physical setpiece solver: synthesizes the exact initial 3D launch velocity
    /// `[vx, vy, vz]` on `striker_body` so that when it impacts `brittle_pillar_body` (triggering
    /// real 3D Voronoï fracture via [`PhysicsWorld::fracture_body_voronoi`]), at least one resulting
    /// unscripted Voronoï debris fragment lands at `debris_target_pos` after `horizon_ticks`!
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn solve_voronoi_shrapnel_choreography(
        root_world: &World,
        root_physics: &PhysicsWorld,
        striker_entity: Entity,
        striker_body: BodyHandle,
        brittle_pillar_body: BodyHandle,
        voronoi_cell_count: usize,
        debris_target_pos: Vec3,
        vel_min: Vec3,
        vel_max: Vec3,
        horizon_ticks: u32,
        tolerance_m: f32,
    ) -> Option<InverseCausalSolution> {
        let mut cfg = InverseSolverConfig::new(
            vec![vel_min.x, vel_min.y, vel_min.z],
            vec![vel_max.x, vel_max.y, vel_max.z],
            horizon_ticks,
        );
        cfg.loss_tolerance = tolerance_m.max(0.02);
        let pillar_origin = root_physics
            .body(brittle_pillar_body)
            .map_or(Vec3::ZERO, |b| b.position);

        Self::solve_parameters(
            root_world,
            root_physics,
            &cfg,
            &[striker_entity],
            |params, step, w, p, _rng| {
                let dt = 1.0 / 60.0;
                if step == 0 {
                    if let Some(b) = p.body_mut(striker_body) {
                        b.velocity = Vec3::new(params[0], params[1], params[2]);
                    }
                }
                let _ = p.step_deterministic(dt);
                // Check if striker impacted / reached the brittle pillar and pillar is still intact!
                if let (Some(sb), Some(pb)) = (p.body(striker_body), p.body(brittle_pillar_body)) {
                    let dist = (sb.position - pb.position).length();
                    let s_max = sb
                        .half_extents
                        .x
                        .max(sb.half_extents.y)
                        .max(sb.half_extents.z);
                    let p_max = pb
                        .half_extents
                        .x
                        .max(pb.half_extents.y)
                        .max(pb.half_extents.z);
                    let reach = s_max + p_max + 0.18;
                    if dist <= reach && sb.velocity.length_sq() > 9.0 {
                        let impact_pt = f32::midpoint(sb.position.x, pb.position.x);
                        let impact = Vec3::new(
                            impact_pt,
                            f32::midpoint(sb.position.y, pb.position.y),
                            f32::midpoint(sb.position.z, pb.position.z),
                        );
                        let impulse = sb.velocity * 1.35;
                        let _ = p.fracture_body_voronoi(
                            brittle_pillar_body,
                            impact,
                            impulse,
                            voronoi_cell_count.max(4),
                            0x51A7_2026,
                        );
                    }
                }
                if let Some(pos) = p.body(striker_body).map(|b| b.position) {
                    if let Some(tr) = w
                        .transforms
                        .get_mut_tracked(striker_entity, u64::from(step) + 1)
                    {
                        tr.position = pos;
                    }
                }
            },
            |_params, _w, p| {
                // If pillar never fractured, penalize by distance of striker to pillar + large offset!
                if p.body(brittle_pillar_body).is_some() {
                    let striker_pos = p.body(striker_body).map_or(Vec3::ZERO, |b| b.position);
                    return 25.0 + striker_pos.distance(pillar_origin);
                }
                // Otherwise find the closest dynamic Voronoï shard (excluding `striker_body`) to `debris_target_pos`!
                let mut best_shard_dist = f32::MAX;
                for (h, b) in p.iter_bodies() {
                    if h != striker_body && b.inv_mass > 0.0 {
                        best_shard_dist =
                            best_shard_dist.min(b.position.distance(debris_target_pos));
                    }
                }
                best_shard_dist
            },
        )
    }
}

#[cfg(feature = "physics")]
fn halton_radical_inverse(mut index: u32, base: u32) -> f32 {
    let mut result = 0.0f32;
    let inv_base = 1.0 / (base as f32);
    let mut f = inv_base;
    while index > 0 {
        result += (index % base) as f32 * f;
        index /= base;
        f *= inv_base;
    }
    result
}

#[cfg(all(test, feature = "physics"))]
mod tests {
    use super::*;
    use monorok_ecs::Transform;
    use monorok_physics::RigidBodyDesc;

    #[test]
    fn inverse_timeline_solver_choreographs_unscripted_voronoi_fracture_shrapnel_onto_target() {
        let mut world = World::new();
        let mut physics = PhysicsWorld::new();
        let _floor = physics.add_body(RigidBodyDesc {
            position: Vec3::new(0.0, -0.5, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::new(60.0, 0.5, 60.0),
            inv_mass: 0.0,
            restitution: 0.4,
            friction: 0.45,
        });

        let striker_ent = world.spawn();
        world
            .transforms
            .insert_tracked(striker_ent, Transform::from_xyz(-4.0, 1.2, 0.0), 0);
        let striker_body = physics.add_body(RigidBodyDesc {
            position: Vec3::new(-4.0, 1.2, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::splat(0.35),
            inv_mass: 0.5,
            restitution: 0.5,
            friction: 0.3,
        });

        // Brittle stone column at `(0.0, 1.0, 0.0)`.
        let pillar_body = physics.add_body(RigidBodyDesc {
            position: Vec3::new(0.0, 1.0, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::new(0.45, 1.0, 0.45),
            inv_mass: 0.25,
            restitution: 0.35,
            friction: 0.5,
        });

        // Dramatic mark: we want a real unscripted Voronoï shard from the shattered column to land
        // near `(4.2, 0.35, 1.1)` at tick `36` (`0.60 s`)!
        let target_mark = Vec3::new(4.2, 0.35, 1.1);
        let solution = InverseTimelineSolver::solve_voronoi_shrapnel_choreography(
            &world,
            &physics,
            striker_ent,
            striker_body,
            pillar_body,
            6,
            target_mark,
            Vec3::new(6.0, -1.0, -6.0),
            Vec3::new(26.0, 8.0, 8.0),
            36,
            0.30,
        )
        .expect("inverse fracture solution found");

        assert!(
            solution.terminal_loss < 0.45,
            "expected real Voronoi shard within 0.45 m of target mark, got loss={} m (params={:?})",
            solution.terminal_loss,
            solution.optimal_params
        );
        assert!(solution.optimal_params[0] > 8.0);
        assert!(solution.timelines_simulated >= 32);
    }
}
