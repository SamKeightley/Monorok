//! Adversarial Co-Evolutionary Level & Stealth Architect (`AdversarialSceneCompiler`, `SPEC.md AI-007`, `TOOL-007`).
//!
//! Inverts level design from manual trial-and-error into a parallel evolutionary compiler over
//! `NavMesh` pathfinding, geometric ray-AABB sightline occlusion, and tactical flanking metrics:
//! - Designer specifies an [`EncounterDesignContract`] (*"Guarantee an unspotted shadow route from
//!   Entry to Vault with `< max_stealth_exposure`, while sprinting straight down the center
//!   exposes the player to `>= min_direct_rush_sightlines` sentry cones and zero `NavMesh` softlocks"*).
//! - [`AdversarialSceneCompiler`] evolves cover-block placements and sentry positions/orientations
//!   across [`JobPool`] worker threads, outputting a mathematically verified [`Scene`] and Git-clean
//!   `.mrks` file (`monorok-cli compile-encounter`).

#[cfg(all(feature = "physics", feature = "ai"))]
use monorok_ai::{NavMesh, NavMeshBuildConfig};
use monorok_core::Vec3;
#[cfg(all(feature = "physics", feature = "ai"))]
use monorok_core::{DeterministicRng, JobPool, Quat};
#[cfg(all(feature = "physics", feature = "ai"))]
use monorok_ecs::Transform;
#[cfg(all(feature = "physics", feature = "ai"))]
use monorok_physics::{Aabb, HeightFieldCollider};
#[cfg(all(feature = "physics", feature = "ai"))]
use monorok_scene::{serialize_scene_to_mrks, Scene, SceneId};

/// Declarative gameplay & stealth balance specification fed into [`AdversarialSceneCompiler`].
#[derive(Clone, Debug, PartialEq)]
pub struct EncounterDesignContract {
    pub scene_name: String,
    pub arena_half_size_m: f32,
    pub entry_pos: Vec3,
    pub goal_pos: Vec3,
    pub cover_count: usize,
    pub sentry_count: usize,
    pub sentry_range_m: f32,
    pub sentry_cos_half_fov: f32,
    /// Maximum allowed sentry-cone exposure along the best stealth flanking path (`0.0` = completely unspotted!).
    pub max_stealth_exposure: f32,
    /// Minimum number of sentries that MUST spot a naive straight-line rush from `entry` to `goal`.
    pub min_direct_rush_sightlines: usize,
    /// Minimum ratio `stealth_path_len / straight_line_dist` ensuring genuine cover flanking.
    pub min_flank_detour_ratio: f32,
}

impl Default for EncounterDesignContract {
    fn default() -> Self {
        Self {
            scene_name: "CompiledStealthCourtyard".to_owned(),
            arena_half_size_m: 12.0,
            entry_pos: Vec3::new(0.0, 0.0, 9.5),
            goal_pos: Vec3::new(0.0, 0.0, -9.5),
            cover_count: 5,
            sentry_count: 2,
            sentry_range_m: 16.0,
            sentry_cos_half_fov: 0.76, // ~40.5 deg half-cone
            max_stealth_exposure: 0.0,
            min_direct_rush_sightlines: 2,
            min_flank_detour_ratio: 1.12,
        }
    }
}

/// Verified encounter layout & serialized `.mrks` level returned by [`AdversarialSceneCompiler`].
#[cfg(all(feature = "physics", feature = "ai"))]
#[derive(Clone, Debug)]
pub struct CompiledEncounterResult {
    pub contract_satisfied: bool,
    pub generations_run: u32,
    pub layouts_evaluated: usize,
    pub stealth_route_exposure: f32,
    pub direct_rush_sightlines: usize,
    pub stealth_path_length_m: f32,
    pub scene: Scene,
    pub mrks_source: String,
}

#[cfg(all(feature = "physics", feature = "ai"))]
#[derive(Clone, Debug)]
struct CandidateLayout {
    covers: Vec<(Vec3, Vec3)>,   // `(center, half_extents)`
    sentries: Vec<(Vec3, Vec3)>, // `(eye_pos, forward_dir)`
}

/// Parallel evolutionary stealth & tactical encounter architect (`AI-007`, `TOOL-007`).
#[derive(Clone, Copy, Debug, Default)]
pub struct AdversarialSceneCompiler;

#[cfg(all(feature = "physics", feature = "ai"))]
impl AdversarialSceneCompiler {
    /// Co-evolves cover geometry and sentry sightlines across [`JobPool`] until `contract` is
    /// satisfied, returning [`CompiledEncounterResult`] with a ready-to-load `.mrks` scene!
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn compile_encounter(
        contract: &EncounterDesignContract,
        max_generations: u32,
        candidates_per_generation: usize,
        seed: u32,
    ) -> CompiledEncounterResult {
        let pool = JobPool::default();
        let mut rng = DeterministicRng::new(seed);
        let half = contract.arena_half_size_m.max(6.0);

        // Build base walkable courtyard `NavMesh` (`cell_size = 2.0 m`).
        let grid_n = ((half * 2.0 / 2.0).ceil() as usize + 1).max(6);
        let heights = vec![0.0f32; grid_n * grid_n];
        let hf = HeightFieldCollider::new(grid_n, grid_n, 2.0, &heights);
        let base_nav = NavMesh::build_from_heightfield(&hf, &NavMeshBuildConfig::default());

        let pop_size = candidates_per_generation.max(8);
        let mut best_layout = random_layout(contract, &mut rng);
        let mut best_eval = evaluate_layout(&base_nav, contract, &best_layout);
        let mut layouts_evaluated = 1usize;
        let mut generations_run = 0u32;

        for gen_idx in 0..max_generations.max(1) {
            if best_eval.0 {
                break;
            }
            generations_run = gen_idx + 1;
            let mut batch = Vec::with_capacity(pop_size);
            for c_idx in 0..pop_size {
                if c_idx < pop_size / 2 {
                    batch.push(mutate_layout(&best_layout, contract, &mut rng));
                } else {
                    batch.push(random_layout(contract, &mut rng));
                }
            }
            layouts_evaluated += batch.len();

            let scores = pool.parallel_map_deterministic(&batch, 2, |_i, cand| {
                evaluate_layout(&base_nav, contract, cand)
            });

            for (cand, eval) in batch.into_iter().zip(scores) {
                if eval.1 > best_eval.1 {
                    best_eval = eval;
                    best_layout = cand;
                }
            }
        }

        let scene = build_scene_from_layout(contract, &best_layout);
        let mrks_source = serialize_scene_to_mrks(&scene);

        CompiledEncounterResult {
            contract_satisfied: best_eval.0,
            generations_run,
            layouts_evaluated,
            stealth_route_exposure: best_eval.2,
            direct_rush_sightlines: best_eval.3,
            stealth_path_length_m: best_eval.4,
            scene,
            mrks_source,
        }
    }
}

#[cfg(all(feature = "physics", feature = "ai"))]
fn random_layout(
    contract: &EncounterDesignContract,
    rng: &mut DeterministicRng,
) -> CandidateLayout {
    let span = (contract.arena_half_size_m - 2.5).max(3.0);
    let mid = f32::midpoint(contract.entry_pos.x, contract.goal_pos.x);
    let mut covers = Vec::with_capacity(contract.cover_count);
    for i in 0..contract.cover_count {
        // Place flank cover corridors on left/right lanes while keeping center rush lane exposed!
        let side = if i % 2 == 0 { -1.0 } else { 1.0 };
        let cx = side * (2.6 + rng.next_f32_unit() * (span - 2.2).max(1.0));
        let cz = (rng.next_f32_unit() * 2.0 - 1.0) * (span * 0.72);
        let hx = 0.8 + rng.next_f32_unit() * 1.1;
        let hz = 1.0 + rng.next_f32_unit() * 1.4;
        covers.push((Vec3::new(cx, 1.1, cz), Vec3::new(hx, 1.1, hz)));
    }

    let mut sentries = Vec::with_capacity(contract.sentry_count);
    let to_entry = (contract.entry_pos - contract.goal_pos).normalize_or_zero();
    let base_fwd = if to_entry == Vec3::ZERO {
        Vec3::Z
    } else {
        to_entry
    };
    for s in 0..contract.sentry_count {
        let sx = mid
            + ((s as f32) - (contract.sentry_count.saturating_sub(1) as f32) * 0.5) * 1.6
            + (rng.next_f32_unit() - 0.5) * 1.2;
        let sz = contract.goal_pos.z * 0.65 + (rng.next_f32_unit() - 0.5) * 2.5;
        let yaw_jitter = (rng.next_f32_unit() - 0.5) * 0.35;
        let rot = Quat::from_axis_angle(Vec3::Y, yaw_jitter);
        sentries.push((Vec3::new(sx, 1.6, sz), (rot * base_fwd).normalize_or_zero()));
    }
    CandidateLayout { covers, sentries }
}

#[cfg(all(feature = "physics", feature = "ai"))]
fn mutate_layout(
    base: &CandidateLayout,
    contract: &EncounterDesignContract,
    rng: &mut DeterministicRng,
) -> CandidateLayout {
    let mut next = base.clone();
    let bound = (contract.arena_half_size_m - 2.0).max(3.0);
    for (pos, _ext) in &mut next.covers {
        if rng.next_u32() % 2 == 0 {
            pos.x = (pos.x + (rng.next_f32_unit() - 0.5) * 2.4).clamp(-bound, bound);
            pos.z = (pos.z + (rng.next_f32_unit() - 0.5) * 2.4).clamp(-bound, bound);
        }
    }
    for (spos, sfwd) in &mut next.sentries {
        if rng.next_u32() % 2 == 0 {
            spos.x = (spos.x + (rng.next_f32_unit() - 0.5) * 1.5).clamp(-bound, bound);
            let rot = Quat::from_axis_angle(Vec3::Y, (rng.next_f32_unit() - 0.5) * 0.25);
            *sfwd = (rot * *sfwd).normalize_or_zero();
        }
    }
    next
}

/// Returns `(satisfied, utility_score, best_stealth_exposure, rush_sightlines, stealth_len_m)`.
#[cfg(all(feature = "physics", feature = "ai"))]
fn evaluate_layout(
    base_nav: &NavMesh,
    contract: &EncounterDesignContract,
    layout: &CandidateLayout,
) -> (bool, f32, f32, usize, f32) {
    let mut nav = base_nav.clone();
    for &(c, he) in &layout.covers {
        // Keep cover clear of `entry_pos` and `goal_pos` spawn pads!
        if c.distance(contract.entry_pos) < he.x.max(he.z) + 1.5
            || c.distance(contract.goal_pos) < he.x.max(he.z) + 1.5
        {
            return (false, -1_000.0, 999.0, 0, 0.0);
        }
        let _ = nav.carve_aabb_obstacle(&Aabb {
            min: c - he - Vec3::new(0.25, 2.0, 0.25),
            max: c + he + Vec3::new(0.25, 2.0, 0.25),
        });
    }

    // 1. Evaluate naive straight-line rush exposure (`entry -> goal` sampled across 12 points):
    let mut rush_spotted_by = vec![false; layout.sentries.len()];
    for step in 1..=12 {
        let t = (step as f32) / 13.0;
        let p = contract.entry_pos.lerp(contract.goal_pos, t) + Vec3::new(0.0, 1.2, 0.0);
        for (s_idx, &(s_pos, s_fwd)) in layout.sentries.iter().enumerate() {
            if point_in_sentry_cone(p, s_pos, s_fwd, contract, &layout.covers) {
                rush_spotted_by[s_idx] = true;
            }
        }
    }
    let rush_sightlines = rush_spotted_by.into_iter().filter(|&b| b).count();

    // 2. Search candidate flanking routes (`entry -> via_waypoint -> goal`) on carved `NavMesh`!
    let straight_dist = contract.entry_pos.distance(contract.goal_pos).max(1.0);
    let flank_x = (contract.arena_half_size_m - 1.8).max(3.5);
    let via_candidates = [
        None,
        Some(Vec3::new(-flank_x, 0.0, 0.0)),
        Some(Vec3::new(flank_x, 0.0, 0.0)),
        Some(Vec3::new(-flank_x * 0.75, 0.0, 2.5)),
        Some(Vec3::new(flank_x * 0.75, 0.0, -2.5)),
    ];

    let mut best_exposure = f32::MAX;
    let mut best_len = 0.0f32;
    let mut any_reachable = false;

    for via in via_candidates {
        let maybe_waypoints = if let Some(mid_pt) = via {
            let leg1 = nav.find_path(contract.entry_pos, mid_pt);
            let leg2 = nav.find_path(mid_pt, contract.goal_pos);
            if let (Some(p1), Some(p2)) = (leg1, leg2) {
                let mut pts: Vec<Vec3> = p1.waypoints.iter().map(|w| w.position).collect();
                pts.extend(p2.waypoints.iter().skip(1).map(|w| w.position));
                Some((pts, p1.total_cost + p2.total_cost))
            } else {
                None
            }
        } else {
            nav.find_path(contract.entry_pos, contract.goal_pos)
                .map(|p| {
                    (
                        p.waypoints.iter().map(|w| w.position).collect::<Vec<_>>(),
                        p.total_cost,
                    )
                })
        };

        let Some((pts, path_len)) = maybe_waypoints else {
            continue;
        };
        any_reachable = true;
        let exposure = sample_polyline_exposure(&pts, layout, contract);
        let ratio = path_len / straight_dist;
        // Prefer routes meeting `min_flank_detour_ratio` with minimal exposure!
        let adj_exp = if ratio >= contract.min_flank_detour_ratio {
            exposure
        } else {
            exposure + (contract.min_flank_detour_ratio - ratio) * 10.0
        };
        if adj_exp < best_exposure {
            best_exposure = adj_exp;
            best_len = path_len;
        }
    }

    if !any_reachable {
        return (false, -500.0, 999.0, rush_sightlines, 0.0);
    }

    let ratio = best_len / straight_dist;
    let stealth_ok = best_exposure <= contract.max_stealth_exposure + 1.0e-4;
    let rush_ok = rush_sightlines >= contract.min_direct_rush_sightlines;
    let detour_ok = ratio >= contract.min_flank_detour_ratio;
    let satisfied = stealth_ok && rush_ok && detour_ok;

    let utility = (rush_sightlines.min(contract.min_direct_rush_sightlines + 1) as f32) * 25.0
        - best_exposure * 40.0
        + (ratio - contract.min_flank_detour_ratio).min(0.4) * 15.0;

    (satisfied, utility, best_exposure, rush_sightlines, best_len)
}

#[cfg(all(feature = "physics", feature = "ai"))]
fn sample_polyline_exposure(
    pts: &[Vec3],
    layout: &CandidateLayout,
    contract: &EncounterDesignContract,
) -> f32 {
    let mut exposure = 0.0f32;
    for seg in pts.windows(2) {
        for sub in 0..=4 {
            let p = seg[0].lerp(seg[1], (sub as f32) * 0.25) + Vec3::new(0.0, 0.9, 0.0);
            for &(s_pos, s_fwd) in &layout.sentries {
                if point_in_sentry_cone(p, s_pos, s_fwd, contract, &layout.covers) {
                    exposure += 1.0;
                }
            }
        }
    }
    exposure
}

#[cfg(all(feature = "physics", feature = "ai"))]
fn point_in_sentry_cone(
    target: Vec3,
    sentry_pos: Vec3,
    sentry_fwd: Vec3,
    contract: &EncounterDesignContract,
    covers: &[(Vec3, Vec3)],
) -> bool {
    let d = target - sentry_pos;
    let dist_sq = d.length_sq();
    if dist_sq > contract.sentry_range_m * contract.sentry_range_m || dist_sq < 1.0e-5 {
        return false;
    }
    let dir = d * (1.0 / dist_sq.sqrt());
    if dir.dot(sentry_fwd) < contract.sentry_cos_half_fov {
        return false;
    }
    for &(c, he) in covers {
        if ray_segment_hits_box(sentry_pos, target, c - he, c + he) {
            return false;
        }
    }
    true
}

#[cfg(all(feature = "physics", feature = "ai"))]
fn ray_segment_hits_box(a: Vec3, b: Vec3, min: Vec3, max: Vec3) -> bool {
    let d = b - a;
    let mut tmin = 0.0f32;
    let mut tmax = 1.0f32;
    for ax in 0..3 {
        let (o, v, lo, hi) = match ax {
            0 => (a.x, d.x, min.x, max.x),
            1 => (a.y, d.y, min.y, max.y),
            _ => (a.z, d.z, min.z, max.z),
        };
        if v.abs() < 1.0e-7 {
            if o < lo || o > hi {
                return false;
            }
        } else {
            let inv = 1.0 / v;
            let mut t1 = (lo - o) * inv;
            let mut t2 = (hi - o) * inv;
            if t1 > t2 {
                std::mem::swap(&mut t1, &mut t2);
            }
            tmin = tmin.max(t1);
            tmax = tmax.min(t2);
            if tmin > tmax {
                return false;
            }
        }
    }
    true
}

#[cfg(all(feature = "physics", feature = "ai"))]
fn build_scene_from_layout(contract: &EncounterDesignContract, layout: &CandidateLayout) -> Scene {
    let mut scene = Scene::new(
        SceneId(1),
        contract.scene_name.clone(),
        format!("scenes/{}.mrk", contract.scene_name),
    );
    let _ = scene.add_child_node(
        0,
        "EntrySpawn",
        Transform::from_xyz(
            contract.entry_pos.x,
            contract.entry_pos.y,
            contract.entry_pos.z,
        ),
        None,
    );
    let _ = scene.add_child_node(
        0,
        "ObjectiveVault",
        Transform::from_xyz(
            contract.goal_pos.x,
            contract.goal_pos.y,
            contract.goal_pos.z,
        ),
        None,
    );
    for (idx, &(c, he)) in layout.covers.iter().enumerate() {
        let _ = scene.add_child_node(
            0,
            format!("CoverWall_{idx}"),
            Transform {
                position: c,
                rotation: Quat::IDENTITY,
                scale: he * 2.0,
            },
            None,
        );
    }
    for (idx, &(sp, sf)) in layout.sentries.iter().enumerate() {
        let yaw = sf.x.atan2(sf.z);
        let _ = scene.add_child_node(
            0,
            format!("SentryPost_{idx}"),
            Transform {
                position: sp,
                rotation: Quat::from_axis_angle(Vec3::Y, yaw),
                scale: Vec3::ONE,
            },
            None,
        );
    }
    scene.propagate_transforms(None);
    scene
}

#[cfg(all(test, feature = "physics", feature = "ai"))]
mod tests {
    use super::*;
    use monorok_scene::deserialize_scene_from_mrks;

    #[test]
    fn adversarial_scene_compiler_synthesizes_unspotted_flank_and_punishes_center_rush() {
        let contract = EncounterDesignContract::default();
        let compiled = AdversarialSceneCompiler::compile_encounter(&contract, 18, 24, 0xADC0_2026);

        assert!(
            compiled.contract_satisfied,
            "expected evolutionary architect to satisfy stealth+rush contract! exp={} rush={}",
            compiled.stealth_route_exposure, compiled.direct_rush_sightlines
        );
        assert!(compiled.stealth_route_exposure <= 0.001);
        assert!(compiled.direct_rush_sightlines >= 2);
        assert!(compiled.stealth_path_length_m > 19.0 * 1.12);

        // Verify emitted `.mrks` round-trips cleanly into `Scene`!
        let parsed = deserialize_scene_from_mrks(&compiled.mrks_source).expect("valid .mrks");
        // WorldRoot + Entry + Vault + 5 Covers + 2 Sentries = 10 nodes!
        assert_eq!(parsed.nodes().len(), 10);
    }
}
