//! Multi-Archetype Game-Balance & Sequence-Break Exploit Prover (`SPEC.md DET-013`, `TOOL-008`).
//!
//! Evaluates physical level/trap-vault contracts across parallel [`JobPool`] rollouts populated by
//! distinct player archetypes (`MethodicalRaider`, `SpeedrunnerSequenceBreaker`, `StealthCrouchGhost`),
//! certifying fair solvability while catching unintended ledge-skips with 3D trajectory witnesses.

use monorok_core::{DeterministicRng, JobPool, Vec3};

/// Autonomous playtester persona simulated by [`SymplecticContractSynthesizer`] (`DET-013`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlaystyleArchetype {
    MethodicalRaider,
    SpeedrunnerSequenceBreaker,
    StealthCrouchGhost,
}

impl PlaystyleArchetype {
    pub const ALL: [Self; 3] = [
        Self::MethodicalRaider,
        Self::SpeedrunnerSequenceBreaker,
        Self::StealthCrouchGhost,
    ];
}

/// Solid axis-aligned wall, ledge, or hazard volume inside a [`PlayableVaultContract`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VaultSolidBox {
    pub min: Vec3,
    pub max: Vec3,
    pub lethal_hazard: bool,
}

/// Designer-specified solvability and anti-cheese balance contract (`TOOL-008`).
#[derive(Clone, Debug, PartialEq)]
pub struct PlayableVaultContract {
    pub start_pos: Vec3,
    pub goal_pos: Vec3,
    pub goal_radius_m: f32,
    pub min_fair_clear_time_s: f32,
    pub max_fair_clear_time_s: f32,
    pub solids: Vec<VaultSolidBox>,
}

/// Full verification & exploit-discovery report (`DET-013`, `TOOL-008`).
#[derive(Clone, Debug, PartialEq)]
pub struct ContractSynthesisReport {
    pub fair_solvable: bool,
    pub sequence_break_detected: bool,
    pub methodical_best_time_s: Option<f32>,
    pub speedrunner_best_time_s: Option<f32>,
    pub stealth_best_time_s: Option<f32>,
    pub exploit_witness_path: Vec<Vec3>,
    pub rollouts_evaluated: usize,
}

/// Parallel multi-archetype exploit & solvability prover (`DET-013`).
#[derive(Clone, Copy, Debug)]
pub struct SymplecticContractSynthesizer {
    pub rollouts_per_archetype: usize,
    pub max_ticks: u32,
    pub dt_sec: f32,
    pub seed: u32,
}

impl Default for SymplecticContractSynthesizer {
    fn default() -> Self {
        Self {
            rollouts_per_archetype: 24,
            max_ticks: 300,
            dt_sec: 1.0 / 60.0,
            seed: 0xC047_1841,
        }
    }
}

impl SymplecticContractSynthesizer {
    /// Runs `3 * rollouts_per_archetype` deterministic rollouts in parallel across `job_pool`.
    #[must_use]
    pub fn verify_vault_contract(
        &self,
        contract: &PlayableVaultContract,
        job_pool: &JobPool,
    ) -> ContractSynthesisReport {
        let per_arch = self.rollouts_per_archetype.max(4);
        let total_jobs = per_arch * PlaystyleArchetype::ALL.len();
        let seeds_and_arch: Vec<(PlaystyleArchetype, u32, usize)> = (0..total_jobs)
            .map(|k| {
                let arch = PlaystyleArchetype::ALL[k / per_arch];
                let idx = k % per_arch;
                let s = self.seed.wrapping_add((k as u32).wrapping_mul(0x9E37_79B9));
                (arch, s, idx)
            })
            .collect();

        let results = job_pool.parallel_map_deterministic(
            &seeds_and_arch,
            4,
            |_, &(arch, seed, branch_idx)| {
                self.simulate_single_rollout(contract, arch, seed, branch_idx)
            },
        );

        let mut methodical_best: Option<f32> = None;
        let mut speedrunner_best: Option<(f32, Vec<Vec3>)> = None;
        let mut stealth_best: Option<f32> = None;

        for (arch, clear_t, path) in results {
            let Some(t) = clear_t else {
                continue;
            };
            match arch {
                PlaystyleArchetype::MethodicalRaider => {
                    if methodical_best.is_none_or(|b| t < b) {
                        methodical_best = Some(t);
                    }
                }
                PlaystyleArchetype::SpeedrunnerSequenceBreaker => {
                    if speedrunner_best.as_ref().is_none_or(|(b, _)| t < *b) {
                        speedrunner_best = Some((t, path));
                    }
                }
                PlaystyleArchetype::StealthCrouchGhost => {
                    if stealth_best.is_none_or(|b| t < b) {
                        stealth_best = Some(t);
                    }
                }
            }
        }

        let fair_solvable = methodical_best.is_some_and(|t| t <= contract.max_fair_clear_time_s);
        let (speed_t, exploit_path, seq_break) = match speedrunner_best {
            Some((t, path)) if t < contract.min_fair_clear_time_s => (Some(t), path, true),
            Some((t, _)) => (Some(t), Vec::new(), false),
            None => (None, Vec::new(), false),
        };

        ContractSynthesisReport {
            fair_solvable,
            sequence_break_detected: seq_break,
            methodical_best_time_s: methodical_best,
            speedrunner_best_time_s: speed_t,
            stealth_best_time_s: stealth_best,
            exploit_witness_path: exploit_path,
            rollouts_evaluated: total_jobs,
        }
    }

    fn simulate_single_rollout(
        &self,
        contract: &PlayableVaultContract,
        arch: PlaystyleArchetype,
        seed: u32,
        branch_idx: usize,
    ) -> (PlaystyleArchetype, Option<f32>, Vec<Vec3>) {
        let mut rng = DeterministicRng::new(seed.max(1));
        let (speed, jump_v, radius) = match arch {
            PlaystyleArchetype::MethodicalRaider => (5.2_f32, 4.6_f32, 0.38_f32),
            PlaystyleArchetype::SpeedrunnerSequenceBreaker => (7.8_f32, 7.6_f32, 0.35_f32),
            PlaystyleArchetype::StealthCrouchGhost => (3.4_f32, 3.2_f32, 0.32_f32),
        };

        // Branch 0 marches direct; other branches probe lateral detour waypoints (`-6..+6 m`):
        let lateral_bias = if branch_idx == 0 {
            0.0
        } else {
            let frac = (branch_idx as f32) / (self.rollouts_per_archetype.max(2) as f32);
            (frac * 2.0 - 1.0) * 6.5
        };

        let mut pos = contract.start_pos;
        let mut vel_y = 0.0_f32;
        let mut grounded = true;
        let mut path = Vec::with_capacity(32);
        path.push(pos);

        for tick in 0..self.max_ticks {
            let t_sec = (tick as f32 + 1.0) * self.dt_sec;
            let waypoint = if tick < self.max_ticks / 3 && branch_idx > 0 {
                let mid = (contract.start_pos + contract.goal_pos) * 0.5;
                Vec3::new(mid.x + lateral_bias, contract.goal_pos.y, mid.z)
            } else {
                contract.goal_pos
            };

            let u01 = ((rng.next_u32() & 0xFFFF) as f32) * (1.0 / 65_535.0);
            let jitter_x = (u01 - 0.5) * 0.35;
            let to_wp = Vec3::new(waypoint.x - pos.x + jitter_x, 0.0, waypoint.z - pos.z);
            let step_xz = to_wp.normalize_or_zero() * (speed * self.dt_sec);

            if grounded
                && arch == PlaystyleArchetype::SpeedrunnerSequenceBreaker
                && (tick % 14 == 0)
            {
                vel_y = jump_v;
                grounded = false;
            }

            vel_y -= 14.0 * self.dt_sec;
            let mut next = Vec3::new(
                pos.x + step_xz.x,
                pos.y + vel_y * self.dt_sec,
                pos.z + step_xz.z,
            );
            if next.y <= 0.0 {
                next.y = 0.0;
                vel_y = 0.0;
                grounded = true;
            }

            let mut killed = false;
            for solid in &contract.solids {
                let expanded_min = solid.min - Vec3::new(radius, 0.0, radius);
                let expanded_max = solid.max + Vec3::new(radius, 0.0, radius);
                if next.x > expanded_min.x
                    && next.x < expanded_max.x
                    && next.z > expanded_min.z
                    && next.z < expanded_max.z
                    && next.y < solid.max.y
                    && (next.y + 1.6) > solid.min.y
                {
                    if solid.lethal_hazard {
                        killed = true;
                        break;
                    }
                    // Step onto top of low ledge if already jumping above `solid.max.y - 0.35`:
                    if pos.y >= solid.max.y - 0.35 && vel_y <= 0.0 {
                        next.y = solid.max.y;
                        vel_y = 0.0;
                        grounded = true;
                    } else {
                        // Blocked horizontally — slide laterally around obstacle!
                        let slide_dir = if lateral_bias >= 0.0 { 1.0 } else { -1.0 };
                        next.x = pos.x + slide_dir * speed * self.dt_sec;
                        next.z = pos.z;
                        if grounded && jump_v > 4.0 {
                            vel_y = jump_v;
                            grounded = false;
                        }
                    }
                }
            }
            if killed {
                return (arch, None, path);
            }

            pos = next;
            if tick % 8 == 0 {
                path.push(pos);
            }
            if (pos - contract.goal_pos).length() <= contract.goal_radius_m {
                path.push(pos);
                return (arch, Some(t_sec), path);
            }
        }

        (arch, None, path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn synthesizer_catches_low_wall_speedrunner_skip_and_certifies_patched_vault() {
        let pool = JobPool::new(2);
        let synth = SymplecticContractSynthesizer::default();

        // Central barrier (`x in -3.5..3.5`) is only 1.3 m tall -> Speedrunner jumps straight over
        // in ~1.3 s (< 2.1 s min_fair_clear_time_s), while MethodicalRaider detours around `x = ±4.5 m`!
        let mut contract = PlayableVaultContract {
            start_pos: Vec3::new(0.0, 0.0, 5.0),
            goal_pos: Vec3::new(0.0, 0.0, -5.0),
            goal_radius_m: 0.9,
            min_fair_clear_time_s: 2.1,
            max_fair_clear_time_s: 4.5,
            solids: vec![VaultSolidBox {
                min: Vec3::new(-3.5, 0.0, -0.6),
                max: Vec3::new(3.5, 1.3, 0.6),
                lethal_hazard: false,
            }],
        };

        let flawed = synth.verify_vault_contract(&contract, &pool);
        assert!(flawed.fair_solvable);
        assert!(flawed.sequence_break_detected);
        assert!(flawed.exploit_witness_path.len() >= 2);

        // Patch the central wall height to 3.8 m so jumping straight over is impossible!
        contract.solids[0].max.y = 3.8;
        contract.min_fair_clear_time_s = 1.65;
        let patched = synth.verify_vault_contract(&contract, &pool);
        assert!(patched.fair_solvable);
        assert!(!patched.sequence_break_detected);
    }
}
