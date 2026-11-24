#![forbid(unsafe_code)]
//! `monorok-ai`: Deterministic 3D navigation meshes (`TriMesh` + `HeightField` generation, dynamic
//! obstacle carving, off-mesh links, A* + Simple Stupid Funnel string-pulling), ORCA/RVO local
//! crowd avoidance, Behavior Trees, and Infinite-Axis Utility AI (`SPEC.md AI-001`..`AI-004`).

pub mod behavior;
pub mod crowd;
pub mod navmesh;
pub mod rts_grid;

pub use behavior::{
    Blackboard, BlackboardValue, BtNode, BtStatus, ResponseCurve, UtilityAction, UtilityBrain,
    UtilityConsideration,
};
pub use crowd::{CrowdAgent, CrowdSimulator};
pub use navmesh::{NavMesh, NavMeshBuildConfig, NavPath, NavPoly, NavWaypoint, OffMeshLink};
pub use rts_grid::{
    compute_squad_formation_slots, CellVisibility, FlowField2D, FogOfWarGrid, SquadFormation,
    FLOW_COST_IMPASSABLE,
};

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
}
