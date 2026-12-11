#![forbid(unsafe_code)]
//! `monorok-ai`: Navigation meshes, crowd avoidance, behavior trees, and utility AI
//! (`SPEC.md AI-001`..`AI-004`), plus standalone perception and comms models (acoustics,
//! fire control, camouflage, forensics, gossip, and deep-space links).

pub mod acoustic;
pub mod ballistic_fire_control;
pub mod behavior;
pub mod crowd;
pub mod deep_space_comms;
pub mod ergodic_camouflage;
pub mod forensic_graph;
pub mod foresight;
pub mod memetic_gossip;
pub mod navmesh;
pub mod pavlovian_conditioner;
pub mod rts_grid;
pub mod salience_cortex;
pub mod scotopic_retina;
pub mod space_stealth;
pub mod theory_of_mind;

pub use acoustic::{
    AcousticAiSensor, AcousticStimulus, AcousticStimulusKind, AiAlertState, HeardEvent,
    HeardSoundReport,
};
pub use ballistic_fire_control::{
    BallisticInterceptEnvelope, FireControlArc, FireControlSolution, MrsiSalvoEntry,
};
pub use behavior::{
    Blackboard, BlackboardValue, BtNode, BtStatus, ResponseCurve, UtilityAction, UtilityBrain,
    UtilityConsideration,
};
pub use crowd::{CrowdAgent, CrowdSimulator};
pub use deep_space_comms::{
    ContingencyDoctrine, DeepSpaceLinkBudget, InFlightSpaceOrder, RelativisticDeepSpaceComms,
};
pub use ergodic_camouflage::{CamouflageEvaluation, ErgodicInformationCamouflage};
pub use forensic_graph::{
    ForensicCausalGraph, ForensicDeduction, ForensicTraceKind, ForensicTraceNode,
};
pub use foresight::{BallisticBankShotSolution, EvasiveDodgeSolution, ForesightTacticalPlanner};
pub use memetic_gossip::{
    EpistemicRumor, GossipChannelEdge, GossipLinkMedium, MemeticGossipNetwork,
};
pub use navmesh::{
    NavAcousticAperture, NavMesh, NavMeshBuildConfig, NavPath, NavPathScratch, NavPoly,
    NavWaypoint, OffMeshLink, MAX_NAV_ACOUSTIC_APERTURES,
};
pub use pavlovian_conditioner::{
    ConditionedResponse, PavlovianThreatConditioner, StimulusEvaluation,
};
pub use rts_grid::{
    compute_squad_formation_slots, CellVisibility, FlowField2D, FogOfWarGrid, SquadFormation,
    FLOW_COST_IMPASSABLE,
};
pub use salience_cortex::{
    ObserverRetinaState, PerceptualSalienceCortex, SalienceEvaluation, VisualTargetSample,
};
pub use scotopic_retina::{LightSpectrumClass, RetinalAcuityReport, ScotopicPhotopigmentRetina};
pub use space_stealth::{CryoBolometricSpaceStealth, SpaceIrSignatureReport};
pub use theory_of_mind::{TacticalTomManeuver, TheoryOfMindDeceptionPlanner};

#[cfg(test)]
mod tests {
    use super::*;
    use monorok_core::Vec3;
    use monorok_physics::{Aabb, HeightFieldCollider};

    #[test]
    fn navmesh_heightfield_funnel_carving_and_offmesh_links_route_cleanly() {
        // 6x6 heightfield (`5x5` cells of `2.0 m` = `10m x 10m` flat courtyard)
        let hf = HeightFieldCollider::new(6, 6, 2.0, &[0.0; 36]);
        let mut nav = NavMesh::build_from_heightfield(&hf, &NavMeshBuildConfig::default());
        assert_eq!(nav.polys.len(), 50);

        let direct = nav
            .find_path(Vec3::new(-4.0, 0.0, -4.0), Vec3::new(4.0, 0.0, 4.0))
            .unwrap();
        // Open courtyard string-pulls straight from start to goal (`2` waypoints)!
        assert_eq!(direct.waypoints.len(), 2);
        assert!((direct.waypoints[1].position - Vec3::new(4.0, 0.0, 4.0)).length() < 1e-3);

        // Carve a central stone wall obstacle across `x in [-1.5, 1.5], z in [-5.0, 1.5]` forcing a detour!
        let carved = nav.carve_aabb_obstacle(&Aabb {
            min: Vec3::new(-1.5, -1.0, -5.0),
            max: Vec3::new(1.5, 2.0, 1.5),
        });
        assert!(carved >= 8);
        let detour = nav
            .find_path(Vec3::new(-4.0, 0.0, -4.0), Vec3::new(4.0, 0.0, -4.0))
            .unwrap();
        assert!(detour.waypoints.len() >= 3);
        assert!(detour.total_cost > 8.5);

        // Add an off-mesh rooftop jump bridge over the carved wall and verify shortcut usage!
        let link_id = nav
            .add_off_mesh_link(
                Vec3::new(-2.2, 0.0, -3.5),
                Vec3::new(2.2, 0.0, -3.5),
                true,
                0.8,
            )
            .unwrap();
        let jump_path = nav
            .find_path(Vec3::new(-4.0, 0.0, -4.0), Vec3::new(4.0, 0.0, -4.0))
            .unwrap();
        assert!(jump_path
            .waypoints
            .iter()
            .any(|w| w.off_mesh_link_id == Some(link_id)));

        let mut scratch = NavPathScratch::default();
        let mut reused_path = NavPath::default();
        for _ in 0..8 {
            assert!(nav.find_path_into(
                Vec3::new(-4.0, 0.0, -4.0),
                Vec3::new(4.0, 0.0, -4.0),
                &mut scratch,
                &mut reused_path
            ));
            assert_eq!(reused_path, jump_path);
        }
    }

    #[test]
    fn orca_crowd_resolves_antipodal_circle_crossing_without_overlap() {
        let mut crowd = CrowdSimulator::new(3.0);
        let radius = 0.4;
        let ring_r = 5.0;
        let mut goals = Vec::new();
        for k in 0..8 {
            let angle = (k as f32) * std::f32::consts::PI * 0.25;
            let start = Vec3::new(angle.cos() * ring_r, 0.0, angle.sin() * ring_r);
            let goal = -start;
            crowd.add_agent(None, start, radius, 3.0);
            goals.push(goal);
        }

        let mut min_center_dist = f32::INFINITY;
        for _ in 0..450 {
            for (i, &g) in goals.iter().enumerate() {
                crowd.set_agent_goal(i, g, 0.15);
            }
            crowd.step(1.0 / 60.0);
            for i in 0..crowd.agents.len() {
                for j in (i + 1)..crowd.agents.len() {
                    let d = (crowd.agents[i].position - crowd.agents[j].position).length();
                    min_center_dist = min_center_dist.min(d);
                }
            }
        }
        // Agents never collapsed on top of each other at the origin and all reached opposite side!
        assert!(
            min_center_dist > radius * 1.65,
            "min_dist={min_center_dist}"
        );
        for (i, (ag, &goal)) in crowd.agents.iter().zip(&goals).enumerate() {
            assert!(
                (ag.position - goal).length() < 0.45,
                "agent {i}: pos={:?} goal={:?} dist={}",
                ag.position,
                goal,
                (ag.position - goal).length()
            );
        }
    }

    #[test]
    fn behavior_tree_and_utility_brain_evaluate_deterministically() {
        let mut bb = Blackboard::new();
        bb.set("pos", BlackboardValue::Vec3(Vec3::ZERO));
        bb.set("enemy_pos", BlackboardValue::Vec3(Vec3::new(3.0, 0.0, 0.0)));
        bb.set("health", BlackboardValue::Float(22.0));
        bb.set("ammo", BlackboardValue::Float(8.0));

        let mut bt = BtNode::Sequence(vec![
            BtNode::ConditionFloatAtLeast {
                key: "ammo".to_string(),
                threshold: 1.0,
            },
            BtNode::ActionMoveToward {
                pos_key: "pos".to_string(),
                target_key: "enemy_pos".to_string(),
                speed: 4.0,
                arrival_radius: 0.5,
            },
            BtNode::ActionSetKey {
                key: "engaged".to_string(),
                value: BlackboardValue::Bool(true),
            },
        ]);

        assert_eq!(bt.tick(&mut bb, 0.5, 1.0), BtStatus::Running);
        assert_eq!(bt.tick(&mut bb, 0.5, 1.5), BtStatus::Success);
        assert!(bb.get_bool("engaged"));

        let mut brain = UtilityBrain::new();
        brain.add_action(UtilityAction {
            id: 1,
            name: "Heal".to_string(),
            weight: 1.0,
            considerations: vec![UtilityConsideration {
                blackboard_key: "health".to_string(),
                min_val: 0.0,
                max_val: 100.0,
                curve: ResponseCurve::Polynomial {
                    exponent: 2.0,
                    invert: true,
                },
            }],
        });
        brain.add_action(UtilityAction {
            id: 2,
            name: "Charge".to_string(),
            weight: 0.85,
            considerations: vec![UtilityConsideration {
                blackboard_key: "health".to_string(),
                min_val: 0.0,
                max_val: 100.0,
                curve: ResponseCurve::Linear {
                    slope: 1.0,
                    intercept: 0.0,
                },
            }],
        });
        let (best_id, _) = brain.select_best_action(&bb).unwrap();
        assert_eq!(best_id, 1); // Low health (`22/100`) strongly favors `Heal`!
    }

    #[test]
    fn rts_flow_field_and_fog_of_war_los_route_and_occlude_cleanly() {
        let mut ff = FlowField2D::new(8, 8, 2.0, monorok_core::Vec2::ZERO);
        for z in 0..6 {
            ff.set_cost(4, z, FLOW_COST_IMPASSABLE);
        }
        ff.compute_for_goals(&[(7, 2)]);
        // Unit at `(1, 2)` (`world = (2.5, 4.5)`) must flow toward gap at `z >= 6` (`flow.y > 0`)!
        let dir = ff.sample_flow_world(2.5, 4.5);
        assert!(dir.length() > 0.9 && dir.y > 0.0);

        let mut fow = FogOfWarGrid::new(8, 8);
        fow.reveal_sight_radius((2, 2), 5, |x, _z| x == 4);
        assert_eq!(fow.get(3, 2), CellVisibility::Visible);
        assert_eq!(fow.get(6, 2), CellVisibility::Unexplored); // Occluded behind ridge at `x == 4`!
        fow.step_decay_visible_to_explored();
        assert_eq!(fow.get(3, 2), CellVisibility::ShroudExplored);

        let wedge = compute_squad_formation_slots(
            monorok_core::Vec2::new(10.0, 10.0),
            monorok_core::Vec2::new(0.0, 1.0),
            6,
            2.0,
            SquadFormation::Wedge,
        );
        assert_eq!(wedge.len(), 6);
        assert!((wedge[0] - monorok_core::Vec2::new(10.0, 10.0)).length() < 1e-4);
        assert!(wedge[1].y < 10.0 && wedge[2].y < 10.0);
    }

    #[test]
    fn navmesh_auto_portals_and_acoustic_ai_sensor_use_plain_heard_events() {
        let hf = HeightFieldCollider::new(8, 8, 2.0, &[0.0; 64]);
        let mut nav = NavMesh::build_from_heightfield(&hf, &NavMeshBuildConfig::default());
        let _ = nav.carve_aabb_obstacle(&Aabb {
            min: Vec3::new(-4.5, -1.0, -0.8),
            max: Vec3::new(1.5, 3.0, 0.8),
        });
        let auto_portals = nav.extract_acoustic_portals(5.5, 1.8, 1.5);
        assert!(
            !auto_portals.is_empty(),
            "expected NavMesh chokepoint apertures"
        );
        assert!(auto_portals.len() <= MAX_NAV_ACOUSTIC_APERTURES);
        assert!(auto_portals.iter().all(|p| {
            p.id >= 200
                && p.half_width > 0.0
                && p.position.x.is_finite()
                && p.position.y.is_finite()
                && p.position.z.is_finite()
        }));

        let mut sensor = AcousticAiSensor::new(30.0, 56.0);
        let mut bb = Blackboard::new();
        // Caller already solved propagation: the footstep is heard at the east gap, not the emitter.
        let mut east_gap = HeardEvent::new(
            Vec3::new(5.0, 1.5, 0.0),
            AcousticStimulusKind::Footstep,
            40.0,
        );
        east_gap.true_source = Vec3::new(0.0, 1.5, 5.0);
        east_gap.portal_hops = 1;
        east_gap.arrival_delay_ms = 18.0;

        let heard = sensor
            .ingest_stimulus(&east_gap)
            .expect("AI should register a footstep louder than the hearing floor");
        assert_eq!(heard.portal_hops, 1);
        assert_eq!(heard.kind, AcousticStimulusKind::Footstep);
        assert!(heard.investigate_portal_pos.x > 3.5);
        assert_eq!(sensor.alert_state, AiAlertState::Suspicious);
        assert_eq!(sensor.investigate_target, Some(east_gap.position));
        sensor.sync_to_blackboard(&mut bb);
        assert!(bb.get_float("suspicion").unwrap_or(0.0) >= 0.22);
        assert!(!bb.get_bool("is_hunting"));

        // A muffled event below the hearing floor does not clear suspicion.
        let muffled = HeardEvent {
            sealed: true,
            loudness_db: 20.0,
            ..east_gap
        };
        assert!(sensor.ingest_stimulus(&muffled).is_none());
        assert_eq!(sensor.alert_state, AiAlertState::Suspicious);

        // A loud direct percept (no extra attenuation inside the sensor) escalates to hunting.
        let hunt = AcousticStimulus::new(
            Vec3::new(0.0, 1.5, 5.0),
            70.0,
            AcousticStimulusKind::AlertCall,
        )
        .to_heard_event();
        let hunted = sensor
            .ingest_stimulus(&hunt)
            .expect("loud direct call should be audible");
        assert_eq!(hunted.portal_hops, 0);
        assert_eq!(hunted.kind, AcousticStimulusKind::AlertCall);
        assert_eq!(sensor.alert_state, AiAlertState::Hunting);
        assert_eq!(sensor.investigate_target, Some(hunt.true_source));

        sensor.step_decay(10.0);
        assert_eq!(sensor.alert_state, AiAlertState::Patrol);
        assert_eq!(sensor.investigate_target, None);
    }
}
