//! Recursive 2nd-Order Theory-of-Mind (`I-Know-You-Know`) Feint & Bluff Planner (`SPEC.md AI-017`).
//!
//! Extends 1st-order `EpistemicBeliefWorld` ("Where is the player?") with 2nd-order Theory of Mind
//! ("Where does the player believe *I* am?"):
//! - When an NPC's own position has NOT leaked acoustically/visually, it holds a silent ambush;
//! - The instant the NPC realizes it leaked a cue at `compromised_pos` (e.g., stepped on broken
//!   glass at the East door within player earshot), it predicts the player is aiming at `compromised_pos`,
//!   plants an acoustic/light decoy there, and flanks via the maximally orthogonal approach route!

use monorok_core::Vec3;

/// Tactical maneuver selected by [`TheoryOfMindDeceptionPlanner`] (`AI-017`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TacticalTomManeuver {
    /// Player does not know NPC's location -> hold disciplined silent ambush (`0` vocal barks!).
    HoldSilentAmbush { ambush_pos: Vec3 },
    /// Player heard/saw NPC at `decoy_pos` -> plant decoy at `decoy_pos` and flank via `flank_portal`!
    ExecuteDeceptiveFlank {
        decoy_pos: Vec3,
        chosen_flank_portal: Vec3,
        angular_separation_deg: f32,
    },
}

/// Compact `< 1 KiB` 2nd-order Theory-of-Mind state (`AI-017`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TheoryOfMindDeceptionPlanner {
    pub believed_enemy_pos: Vec3,
    pub self_leaked_pos: Option<Vec3>,
    pub leak_confidence_01: f32,
}

impl TheoryOfMindDeceptionPlanner {
    #[must_use]
    pub fn new(believed_enemy_pos: Vec3) -> Self {
        Self {
            believed_enemy_pos,
            self_leaked_pos: None,
            leak_confidence_01: 0.0,
        }
    }

    /// Evaluates whether the NPC's own action (`self_pos`, `emitted_noise_radius_m`) was audible
    /// or visible to the player at `believed_enemy_pos`, updating 2nd-order `self_leaked_pos`.
    pub fn record_self_emission(&mut self, self_pos: Vec3, emitted_noise_radius_m: f32) {
        let dist = (self_pos - self.believed_enemy_pos).length();
        if dist <= emitted_noise_radius_m {
            self.self_leaked_pos = Some(self_pos);
            self.leak_confidence_01 =
                (1.0 - (dist / emitted_noise_radius_m.max(0.1)) * 0.5).clamp(0.5, 1.0);
        }
    }

    /// Synthesizes either a silent ambush or a 2nd-order counter-expectation decoy + flank route
    /// across candidate doorway/skylight `entry_portals`.
    #[must_use]
    pub fn plan_maneuver(&self, current_pos: Vec3, entry_portals: &[Vec3]) -> TacticalTomManeuver {
        let Some(leaked) = self.self_leaked_pos else {
            return TacticalTomManeuver::HoldSilentAmbush {
                ambush_pos: current_pos,
            };
        };
        if self.leak_confidence_01 < 0.45 || entry_portals.is_empty() {
            return TacticalTomManeuver::HoldSilentAmbush {
                ambush_pos: current_pos,
            };
        }

        let expected_dir = (leaked - self.believed_enemy_pos).normalize_or_zero();
        let mut best_portal = entry_portals[0];
        let mut best_cos = 1.0_f32; // Minimize `dot` -> maximize angular separation from expected sightline!

        for &portal in entry_portals {
            let p_dir = (portal - self.believed_enemy_pos).normalize_or_zero();
            let c = expected_dir.dot(p_dir).clamp(-1.0, 1.0);
            if c < best_cos {
                best_cos = c;
                best_portal = portal;
            }
        }

        let sep_deg = best_cos.acos().to_degrees();
        TacticalTomManeuver::ExecuteDeceptiveFlank {
            decoy_pos: leaked,
            chosen_flank_portal: best_portal,
            angular_separation_deg: sep_deg,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uncompromised_stalker_holds_silent_ambush_while_compromised_stalker_feints_east_and_flanks_west(
    ) {
        let player_pos = Vec3::ZERO;
        let east_door = Vec3::new(8.0, 0.0, 0.0);
        let north_arch = Vec3::new(0.0, 0.0, -8.0);
        let west_skylight = Vec3::new(-8.0, 0.0, 0.0);
        let portals = [east_door, north_arch, west_skylight];

        let mut tom = TheoryOfMindDeceptionPlanner::new(player_pos);
        // Quiet step (`2 m` radius at `8 m` distance) -> player didn't hear -> HoldSilentAmbush!
        tom.record_self_emission(east_door, 2.0);
        assert!(matches!(
            tom.plan_maneuver(east_door, &portals),
            TacticalTomManeuver::HoldSilentAmbush { .. }
        ));

        // Stepped on broken glass (`14 m` audible radius at East door) -> knows player aims East ->
        // plants decoy at East door and flanks 180 deg around via West skylight!
        tom.record_self_emission(east_door, 14.0);
        match tom.plan_maneuver(east_door, &portals) {
            TacticalTomManeuver::ExecuteDeceptiveFlank {
                decoy_pos,
                chosen_flank_portal,
                angular_separation_deg,
            } => {
                assert_eq!(decoy_pos, east_door);
                assert_eq!(chosen_flank_portal, west_skylight);
                assert!((angular_separation_deg - 180.0).abs() < 1.0);
            }
            TacticalTomManeuver::HoldSilentAmbush { .. } => panic!("expected deceptive flank"),
        }
    }
}
