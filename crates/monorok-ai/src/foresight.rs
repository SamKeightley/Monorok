//! Speculative Physics Foresight Tactical AI (`SPEC.md AI-005`, `DET-005`).
//!
//! Exploits [`PhysicsWorld::fork_lightweight`] and [`global_job_pool`] to let AI agents reason
//! by **simulating parallel candidate physics futures** through real 6-DOF collision geometry,
//! angled stone walls, restitution, and friction:
//! - [`ForesightTacticalPlanner::solve_ricochet_bank_shot`]: Discovers multi-bounce grenade /
//!   ricochet bank-shots around solid corners where direct line-of-sight is 100% occluded.
//! - [`ForesightTacticalPlanner::select_evasive_dodge`]: Simulates candidate dodge-impulse
//!   vectors against live incoming dynamic projectiles/hazards in parallel and picks the safest
//!   reachable trajectory.

use monorok_core::{JobPool, Vec3};
use monorok_physics::{ColliderShape, PhysicsWorld, RigidBodyDesc, SpatialQueryFilter};

/// Winning speculative projectile trajectory discovered by [`ForesightTacticalPlanner`].
#[derive(Clone, Debug, PartialEq)]
pub struct BallisticBankShotSolution {
    pub launch_velocity: Vec3,
    pub closest_distance_to_target: f32,
    pub impact_point: Vec3,
    pub bounce_count: u32,
    pub ticks_to_closest: u32,
    pub direct_los_was_blocked: bool,
    pub trajectory_points: Vec<Vec3>,
}

/// Candidate evasive dodge evaluation returned by [`ForesightTacticalPlanner::select_evasive_dodge`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EvasiveDodgeSolution {
    pub dodge_velocity: Vec3,
    pub min_hazard_clearance_m: f32,
    pub final_position: Vec3,
}

/// Parallel speculative physics rollout planner for tactical AI (`AI-005`).
#[derive(Clone, Copy, Debug)]
pub struct ForesightTacticalPlanner {
    pub projectile_radius: f32,
    pub projectile_restitution: f32,
    pub projectile_friction: f32,
    pub step_dt: f32,
}

impl Default for ForesightTacticalPlanner {
    fn default() -> Self {
        Self {
            projectile_radius: 0.12,
            projectile_restitution: 0.78,
            projectile_friction: 0.12,
            step_dt: 1.0 / 60.0,
        }
    }
}

impl ForesightTacticalPlanner {
    /// Generates an azimuthal + elevation fan of candidate launch velocities and simulates every
    /// trajectory in parallel through real 6-DOF `physics` geometry (`OBB`, `ConvexHull`, `TriMesh`,
    /// `HeightField`) over `horizon_ticks`, returning the highest-scoring shot that reaches within
    /// `acceptance_radius_m` of `target_pos` (including multi-wall bank shots!).
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn solve_ricochet_bank_shot(
        &self,
        physics: &PhysicsWorld,
        muzzle_pos: Vec3,
        target_pos: Vec3,
        launch_speed: f32,
        azimuth_samples: usize,
        elevation_angles_rad: &[f32],
        horizon_ticks: u32,
        acceptance_radius_m: f32,
    ) -> Option<BallisticBankShotSolution> {
        let az_n = azimuth_samples.clamp(4, 128);
        let elevs = if elevation_angles_rad.is_empty() {
            &[0.10_f32, 0.30, -0.05][..]
        } else {
            elevation_angles_rad
        };

        let to_target = target_pos - muzzle_pos;
        let dist_to_target = to_target.length();
        let direct_los_was_blocked = if dist_to_target > 1e-3 {
            physics
                .cast_ray_filtered(
                    muzzle_pos,
                    to_target / dist_to_target,
                    dist_to_target - 0.15,
                    SpatialQueryFilter::DEFAULT,
                )
                .is_some()
        } else {
            false
        };

        let mut candidates = Vec::with_capacity(az_n * elevs.len());
        for ai in 0..az_n {
            let yaw = (ai as f32 / az_n as f32) * std::f32::consts::TAU;
            let (sy, cy) = yaw.sin_cos();
            for &pitch in elevs {
                let (sp, cp) = pitch.sin_cos();
                let dir = Vec3::new(cy * cp, sp, sy * cp);
                candidates.push(dir * launch_speed.max(0.5));
            }
        }

        let r = self.projectile_radius.max(0.02);
        let rest = self.projectile_restitution.clamp(0.0, 1.0);
        let fric = self.projectile_friction.clamp(0.0, 1.0);
        let dt = self.step_dt.max(1.0 / 240.0);

        let evaluated =
            JobPool::default().parallel_map_deterministic(&candidates, 2, |_, &init_vel| {
                let mut sim = physics.fork_lightweight();
                sim.compute_state_hash = false;
                let proj = sim.add_shaped_body(
                    RigidBodyDesc {
                        position: muzzle_pos,
                        velocity: init_vel,
                        half_extents: Vec3::splat(r),
                        inv_mass: 1.0,
                        restitution: rest,
                        friction: fric,
                    },
                    ColliderShape::Sphere { radius: r },
                );

                let mut best_dist = muzzle_pos.distance(target_pos);
                let mut best_pt = muzzle_pos;
                let mut best_tick = 0u32;
                let mut bounces = 0u32;
                let mut prev_vel_dir = init_vel.normalize_or_zero();
                let mut ribbon = Vec::with_capacity((horizon_ticks / 3 + 2) as usize);
                ribbon.push(muzzle_pos);

                for t in 1..=horizon_ticks {
                    let _ = sim.step_deterministic(dt);
                    let Some(b) = sim.body(proj) else {
                        break;
                    };
                    let cur_dir = b.velocity.normalize_or_zero();
                    if cur_dir != Vec3::ZERO && prev_vel_dir.dot(cur_dir) < 0.65 {
                        bounces += 1;
                    }
                    if cur_dir != Vec3::ZERO {
                        prev_vel_dir = cur_dir;
                    }
                    let d = b.position.distance(target_pos);
                    if d < best_dist {
                        best_dist = d;
                        best_pt = b.position;
                        best_tick = t;
                    }
                    if t % 3 == 0 || t == horizon_ticks {
                        ribbon.push(b.position);
                    }
                    if d <= acceptance_radius_m * 0.35 {
                        break;
                    }
                }

                BallisticBankShotSolution {
                    launch_velocity: init_vel,
                    closest_distance_to_target: best_dist,
                    impact_point: best_pt,
                    bounce_count: bounces,
                    ticks_to_closest: best_tick,
                    direct_los_was_blocked,
                    trajectory_points: ribbon,
                }
            });

        evaluated
            .into_iter()
            .filter(|s| s.closest_distance_to_target <= acceptance_radius_m)
            .min_by(|a, b| {
                // Prefer closest approach; tie-break by shorter flight time.
                a.closest_distance_to_target
                    .total_cmp(&b.closest_distance_to_target)
                    .then_with(|| a.ticks_to_closest.cmp(&b.ticks_to_closest))
            })
    }

    /// Simulates `candidate_dodge_velocities` in parallel against all live moving bodies in `physics`
    /// (`e.g. incoming rockets, boulders, vehicles`) over `horizon_ticks`, returning the dodge vector
    /// that maximizes minimum clearance distance from all hazards!
    #[must_use]
    pub fn select_evasive_dodge(
        &self,
        physics: &PhysicsWorld,
        agent_body: monorok_physics::BodyHandle,
        hazard_bodies: &[monorok_physics::BodyHandle],
        candidate_dodge_velocities: &[Vec3],
        horizon_ticks: u32,
    ) -> Option<EvasiveDodgeSolution> {
        if candidate_dodge_velocities.is_empty() || physics.body(agent_body).is_none() {
            return None;
        }
        let dt = self.step_dt.max(1.0 / 240.0);

        let outcomes = JobPool::default().parallel_map_deterministic(
            candidate_dodge_velocities,
            1,
            |_, &dodge_vel| {
                let mut sim = physics.fork_lightweight();
                sim.compute_state_hash = false;
                if let Some(agent) = sim.body_mut(agent_body) {
                    agent.velocity = dodge_vel;
                    agent.sleeping = false;
                }
                let mut min_clearance = f32::INFINITY;
                for _ in 0..horizon_ticks {
                    let _ = sim.step_deterministic(dt);
                    let Some(a_pos) = sim.body(agent_body).map(|b| b.position) else {
                        break;
                    };
                    for &hb in hazard_bodies {
                        if let Some(h_pos) = sim.body(hb).map(|b| b.position) {
                            min_clearance = min_clearance.min(a_pos.distance(h_pos));
                        }
                    }
                }
                let final_position = sim.body(agent_body).map_or(Vec3::ZERO, |b| b.position);
                EvasiveDodgeSolution {
                    dodge_velocity: dodge_vel,
                    min_hazard_clearance_m: min_clearance,
                    final_position,
                }
            },
        );

        outcomes.into_iter().max_by(|a, b| {
            a.min_hazard_clearance_m
                .total_cmp(&b.min_hazard_clearance_m)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speculative_foresight_solves_ricochet_bank_shot_around_occluding_blocker_wall() {
        let mut physics = PhysicsWorld::new();
        physics.gravity = Vec3::ZERO; // Horizontal corridor laser/ricochet grenade test

        // Central solid blocker wall directly between `muzzle (0, 1, 0)` and `target (0, 1, -8)`!
        let _blocker = physics.add_body(RigidBodyDesc {
            position: Vec3::new(0.0, 1.0, -4.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::new(1.8, 2.0, 0.4),
            inv_mass: 0.0,
            restitution: 0.9,
            friction: 0.0,
        });
        // Side reflector wall at `x = +4.0` enabling a 1-bounce geometric bank shot around `_blocker`!
        let _side_reflector = physics.add_body(RigidBodyDesc {
            position: Vec3::new(4.2, 1.0, -4.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::new(0.4, 2.0, 6.0),
            inv_mass: 0.0,
            restitution: 0.95,
            friction: 0.0,
        });
        physics.rebuild_broadphase();

        let planner = ForesightTacticalPlanner {
            projectile_radius: 0.15,
            projectile_restitution: 0.95,
            projectile_friction: 0.0,
            step_dt: 1.0 / 60.0,
        };
        let sol = planner
            .solve_ricochet_bank_shot(
                &physics,
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(0.0, 1.0, -8.0),
                14.0,
                72,
                &[0.0],
                90,
                0.75,
            )
            .expect("expected speculative foresight to discover side-wall ricochet bank shot");

        assert!(sol.direct_los_was_blocked);
        assert!(sol.bounce_count >= 1);
        assert!(sol.launch_velocity.x > 2.0); // Aimed toward the `+X` reflector wall!
        assert!(sol.closest_distance_to_target <= 0.75);

        // Also verify parallel evasive dodge selection against an incoming high-speed boulder!
        let agent = physics.add_body(RigidBodyDesc {
            position: Vec3::new(-2.0, 1.0, 4.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::splat(0.35),
            inv_mass: 1.0,
            restitution: 0.1,
            friction: 0.5,
        });
        let boulder = physics.add_body(RigidBodyDesc {
            position: Vec3::new(-2.0, 1.0, 10.0),
            velocity: Vec3::new(0.0, 0.0, -16.0),
            half_extents: Vec3::splat(0.6),
            inv_mass: 0.2,
            restitution: 0.2,
            friction: 0.2,
        });
        let dodge = planner
            .select_evasive_dodge(
                &physics,
                agent,
                &[boulder],
                &[
                    Vec3::ZERO,                // Stand still -> hit!
                    Vec3::new(0.0, 0.0, 4.0),  // Run into boulder -> hit!
                    Vec3::new(-6.0, 0.0, 0.0), // Sidestep laterally `-X` -> safe!
                ],
                30,
            )
            .unwrap();
        assert!((dodge.dodge_velocity.x - (-6.0)).abs() < 1e-4);
        assert!(dodge.min_hazard_clearance_m > 1.2);
    }
}
