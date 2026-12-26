//! Agent-Native & Headless Studio Control (`monorok-cli studio-ctl`, `TOOL-014`).
//!
//! Drives the exact same [`monorok_studio`] command bus, White-Box CSG, PCG scatter,
//! Sequencer, Time-Travel PIE, Multiverse A/B, SI-Matter, and Dual-Peer Netcode Proof
//! engines from CLI scripts, CI pipelines, or coding agents with structured JSON output.

use std::path::Path;

use monorok_core::Vec3;
use monorok_ecs::{Transform, World};
use monorok_scene::{Scene, SceneId};
use monorok_studio::{
    commit_keep_from_play_deltas, compute_keep_from_play_diff, find_si_matter_preset,
    load_scene_ofpe, run_dual_peer_desync_proof, save_scene_ofpe, CraftBudgetSnapshot,
    MultiverseViewportSession, NetImpairmentProfile, PcgScatterVolume, PcgSpline, PrefabAsset,
    PrefabNodeTemplate, PrefabPropValue, PrefabRegistry, RecordedTickInput, StudioAction,
    StudioCommandBus, StudioMode, StudioSequence, TimeTravelPieSession, ViewportLensMode,
    WhiteBoxMesh, SI_MATTER_PRESETS,
};
use std::collections::BTreeMap;

/// Runs a complete headless verification & demonstration of a Studio vNext subsystem via
/// `monorok-cli studio-ctl <subcmd>` and returns a structured JSON report string.
///
/// # Errors
/// Returns an error string when an unknown subcommand or I/O error occurs.
#[allow(clippy::too_many_lines)]
pub fn run_studio_ctl(subcmd: &str, out_dir: Option<&Path>) -> Result<String, String> {
    match subcmd {
        "capabilities" => {
            let lenses: Vec<String> = ViewportLensMode::ALL
                .iter()
                .map(|l| format!("{:?}", l.label()))
                .collect();
            let presets: Vec<String> = SI_MATTER_PRESETS
                .iter()
                .map(|p| format!("{:?}", p.id))
                .collect();
            let budget = CraftBudgetSnapshot::default();
            Ok(format!(
                "{{\n  \"studio_version\": \"0.21.0-vnext\",\n  \"modes\": [\"Select\",\"WhiteBox\",\"Sculpt\",\"PCG\",\"Sequencer\",\"T-PIE\"],\n  \"lenses\": [{}],\n  \"si_matter_presets\": [{}],\n  \"within_all_budgets\": {},\n  \"budget_badge\": {:?}\n}}\n",
                lenses.join(", "),
                presets.join(", "),
                budget.within_all_budgets(),
                budget.status_badge(),
            ))
        }
        "command-bus" => {
            let mut scene = Scene::new(SceneId(1), "studio_ctl_scene", "studio_ctl.mrkpak");
            let mut bus = StudioCommandBus::new();
            bus.macro_recorder.start();
            let r1 = bus
                .dispatch(
                    StudioAction::SpawnNode {
                        name: "MonolithPillar".into(),
                        parent: 0,
                        position: Vec3::new(0.0, 2.0, -6.0),
                    },
                    &mut scene,
                    None,
                )
                .map_err(|e| format!("{e:?}"))?;
            let id = r1.spawned_node.unwrap_or(1);
            bus.dispatch(
                StudioAction::ApplySiMatter {
                    node_id: id,
                    preset_id: "wet_basalt".into(),
                },
                &mut scene,
                None,
            )
            .map_err(|e| format!("{e:?}"))?;
            bus.dispatch(
                StudioAction::SetMode {
                    mode: StudioMode::WhiteBox,
                },
                &mut scene,
                None,
            )
            .map_err(|e| format!("{e:?}"))?;
            bus.macro_recorder.stop();
            let macro_luau = bus.macro_recorder.export_luau("studio_ctl_demo");
            Ok(format!(
                "{{\n  \"executed_actions\": {},\n  \"spawned_node\": {id},\n  \"mode\": {:?},\n  \"macro_lines\": {}\n}}\n",
                bus.executed_count(),
                bus.mode.label(),
                macro_luau.lines().count(),
            ))
        }
        "prefab-ofpe" => {
            let mut reg = PrefabRegistry::new();
            reg.register_prefab(PrefabAsset {
                id: "bastion_tower".into(),
                version: 1,
                nodes: vec![PrefabNodeTemplate {
                    local_id: "tower_root".into(),
                    name: "BastionTower".into(),
                    parent_local_id: None,
                    nested_prefab_id: None,
                    local_transform: Transform::IDENTITY,
                    properties: BTreeMap::from([(
                        "roughness".into(),
                        PrefabPropValue::F32(0.32),
                    )]),
                }],
            });
            let mut scene = Scene::new(SceneId(1), "ofpe_studio_scene", "ofpe_studio.mrkpak");
            let inst = reg
                .instantiate_into_scene("bastion_tower", 0, Vec3::new(4.0, 0.0, -8.0), &mut scene)
                .map_err(|e| format!("{e:?}"))?;
            let _ = reg.set_instance_override(
                inst,
                "tower_root",
                "roughness",
                PrefabPropValue::F32(0.14),
            );
            let overrides = reg.diff_instance_overrides(inst).len();

            let dir = out_dir.map_or_else(
                || std::env::temp_dir().join("monorok_studio_ctl_ofpe"),
                Path::to_path_buf,
            );
            let written = save_scene_ofpe(&scene, &dir).map_err(|e| format!("{e}"))?;
            let reloaded = load_scene_ofpe(&dir).map_err(|e| format!("{e}"))?;
            if out_dir.is_none() {
                let _ = std::fs::remove_dir_all(&dir);
            }
            Ok(format!(
                "{{\n  \"prefab_instance\": {inst},\n  \"sparse_overrides\": {overrides},\n  \"ofpe_files_written\": {},\n  \"reloaded_nodes\": {}\n}}\n",
                written.len(),
                reloaded.nodes().len(),
            ))
        }
        "whitebox-pcg" => {
            let mut wb = WhiteBoxMesh::box_solid(4.0, 3.0, 4.0);
            let _ = wb.extrude_face(4, 1.5);
            let _ = wb.bevel_face(4, 0.2, 0.2);
            let _ = wb.carve_recess(0, 0.3, 0.5);
            let mesh = wb.to_runtime_mesh();
            let vol = wb.signed_volume_m3();
            let steel = find_si_matter_preset("tempered_steel")
                .ok_or_else(|| "missing built-in tempered_steel preset".to_string())?;
            let mass_kg = steel.derived_mass_kg(vol);

            let spline = PcgSpline::new(
                "courtyard_road",
                vec![
                    Vec3::new(-8.0, 0.0, 0.0),
                    Vec3::new(0.0, 0.0, -4.0),
                    Vec3::new(8.0, 0.0, -2.0),
                ],
            );
            let scatter = PcgScatterVolume {
                seed: 0x2026_570D,
                center: Vec3::ZERO,
                half_extents: Vec3::new(16.0, 0.0, 16.0),
                target_count: 32,
                min_spacing_m: 1.8,
                scale_range: (0.85, 1.35),
                random_yaw: true,
                exclusion_spheres: vec![(Vec3::ZERO, 3.0)],
            };
            let pts = scatter.generate(4);
            let digest = PcgScatterVolume::digest_instances(&pts);
            Ok(format!(
                "{{\n  \"whitebox_triangles\": {},\n  \"whitebox_volume_m3\": {:.3},\n  \"derived_steel_mass_kg\": {:.1},\n  \"pcg_spline_samples\": {},\n  \"pcg_scatter_instances\": {},\n  \"pcg_digest_hex\": \"0x{digest:016X}\"\n}}\n",
                mesh.indices.len() / 3,
                vol,
                mass_kg,
                spline.sample_transforms().len(),
                pts.len(),
            ))
        }
        "time-travel-proof" => {
            let mut world = World::new();
            let hero = world.spawn();
            world.transforms.insert(hero, Transform::from_position(Vec3::ZERO));
            let mut tpie = TimeTravelPieSession::start(&world, 10);
            let old_step = |w: &mut World, inp: RecordedTickInput| {
                if let Some(tr) = w.transforms.get_mut_tracked(hero, w.tick) {
                    tr.position.x += inp.move_xz[0] * 0.25;
                }
            };
            let new_step = |w: &mut World, inp: RecordedTickInput| {
                if let Some(tr) = w.transforms.get_mut_tracked(hero, w.tick) {
                    tr.position.x += inp.move_xz[0] * 0.40;
                }
            };
            for t in 0..30 {
                tpie.record_step(
                    &mut world,
                    RecordedTickInput {
                        tick: t,
                        move_xz: [1.0, 0.0],
                        ..RecordedTickInput::default()
                    },
                    old_step,
                );
            }
            let ghost = tpie.compute_retroactive_ghost(hero, 12, old_step, new_step);

            let mut mv = MultiverseViewportSession::fork_from_world(
                &world,
                &[("Earth 1.0g", 1.0), ("LowG 0.4g", 0.4)],
            );
            mv.step_all(RecordedTickInput::default(), |w, g, _| {
                if let Some(tr) = w.transforms.get_mut_tracked(hero, w.tick) {
                    tr.position.y -= 0.2 * g;
                }
            });

            let mut seq = StudioSequence::new("StudioSeq", 120);
            seq.add_position_track(
                "hero_cam",
                1,
                &[(0, Vec3::new(0.0, 2.0, 8.0)), (120, Vec3::new(0.0, 4.0, 2.0))],
            );
            let sample = seq.evaluate_frame(60);

            let mut before_scene = Scene::new(SceneId(1), "kfp", "kfp.mrkpak");
            let nid = before_scene
                .add_child_node(0, "Crate", Transform::IDENTITY, None)
                .map_err(|e| format!("{e:?}"))?;
            let mut after_scene = before_scene.clone();
            after_scene
                .set_local_transform(nid, Transform::from_position(Vec3::new(1.5, 0.0, 0.0)))
                .map_err(|e| format!("{e:?}"))?;
            let deltas = compute_keep_from_play_diff(&before_scene, &after_scene, 0.01);
            let mut hist = monorok_studio::EditorCommandStack::new();
            let kept = commit_keep_from_play_deltas(&deltas, &mut before_scene, None, &mut hist)
                .map_err(|e| format!("{e:?}"))?;

            Ok(format!(
                "{{\n  \"tpie_ghost_points\": {},\n  \"tpie_max_deviation_m\": {:.3},\n  \"multiverse_diverged_tick\": {},\n  \"sequencer_mid_y\": {:.3},\n  \"keep_from_play_committed\": {kept}\n}}\n",
                ghost.after_points.len(),
                ghost.max_deviation_m,
                mv.first_divergence.as_ref().map_or(0, |d| d.tick),
                sample.node_positions.first().map_or(0.0, |p| p.1.y),
            ))
        }
        "net-desync-proof" => {
            let mut world = World::new();
            let hero = world.spawn();
            world.transforms.insert(hero, Transform::from_position(Vec3::ZERO));
            let inputs: Vec<RecordedTickInput> = (0..60)
                .map(|t| RecordedTickInput {
                    tick: t,
                    move_xz: [1.0, -0.5],
                    ..RecordedTickInput::default()
                })
                .collect();
            let step = |w: &mut World, inp: RecordedTickInput| {
                if let Some(tr) = w.transforms.get_mut_tracked(hero, w.tick) {
                    tr.position.x += inp.move_xz[0] * 0.1;
                    tr.position.z += inp.move_xz[1] * 0.1;
                }
            };
            let rep = run_dual_peer_desync_proof(
                &world,
                &inputs,
                NetImpairmentProfile {
                    rtt_ms: 80,
                    jitter_ms: 20,
                    packet_loss_pct: 10.0,
                    seed: 0xBEEF_2026,
                },
                step,
                step,
            );
            Ok(format!(
                "{{\n  \"bit_exact\": {},\n  \"ticks_simulated\": {},\n  \"packets_dropped\": {},\n  \"rollback_resims\": {},\n  \"digest_hex\": \"0x{:016X}\"\n}}\n",
                rep.is_bit_exact(),
                rep.ticks_simulated,
                rep.packets_dropped,
                rep.rollback_resims,
                rep.final_digest_a,
            ))
        }
        other => Err(format!(
            "unknown studio-ctl subcommand '{other}' (expected: capabilities | command-bus | prefab-ofpe | whitebox-pcg | time-travel-proof | net-desync-proof)"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn studio_ctl_all_headless_commands_succeed_with_json() {
        for sub in [
            "capabilities",
            "command-bus",
            "prefab-ofpe",
            "whitebox-pcg",
            "time-travel-proof",
            "net-desync-proof",
        ] {
            let out = run_studio_ctl(sub, None).expect(sub);
            assert!(out.starts_with('{'), "{sub} output must be JSON");
            assert!(
                out.trim_end().ends_with('}'),
                "{sub} output must end with }}"
            );
        }
    }
}
