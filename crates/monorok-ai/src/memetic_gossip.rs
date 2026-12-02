//! Non-Telepathic Multi-Agent Epistemic Rumor, UHF Radio & Deception Algebra (`SPEC.md AI-012`).
//!
//! Replaces global telepathic `alert = true` flags with physical communication links:
//! - Beliefs propagate only across unoccluded voice earshot (`CausalWaveBus`) or positive-SNR
//!   UHF radio links (`DiegeticSpectrumField` `snr_db >= 3.0`), so Faraday steel bunkers and
//!   sealed blast doors genuinely isolate enemy knowledge;
//! - Every second-hand hop inflates positional uncertainty (`r_next = sqrt(r^2 + sigma_hop^2)`);
//! - Spoofed radio packets inject counterfactual decoy beliefs that lure squads organically.

use std::collections::BTreeMap;

use monorok_core::Vec3;

/// Physical communication link between two agents (`AI-012`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GossipLinkMedium {
    /// Acoustic voice callout gated by distance and blast-door occlusion.
    VoiceEarshot { max_range_m: f32, door_sealed: bool },
    /// `450 MHz` squad radio gated by `DiegeticSpectrumField` signal-to-noise ratio (`dB`).
    UhfSquadRadio { snr_db: f32, jammed: bool },
}

/// Epistemic rumor/report held in an individual agent's memory (`AI-012`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EpistemicRumor {
    pub subject_id: u64,
    pub believed_position: Vec3,
    pub uncertainty_radius_m: f32,
    pub timestamp_s: f32,
    pub hop_count: u8,
    pub spoofed_decoy: bool,
}

/// Directed or bidirectional physical communication edge between two NPCs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GossipChannelEdge {
    pub from_agent: u32,
    pub to_agent: u32,
    pub medium: GossipLinkMedium,
}

/// Multi-agent physical gossip, Faraday isolation, and radio-spoof solver (`AI-012`).
#[derive(Clone, Debug, Default)]
pub struct MemeticGossipNetwork {
    pub hop_uncertainty_inflation_m: f32,
    agent_positions: BTreeMap<u32, Vec3>,
    beliefs: BTreeMap<(u32, u64), EpistemicRumor>,
    edges: Vec<GossipChannelEdge>,
}

impl MemeticGossipNetwork {
    #[must_use]
    pub fn new(hop_uncertainty_inflation_m: f32) -> Self {
        Self {
            hop_uncertainty_inflation_m: hop_uncertainty_inflation_m.max(0.25),
            agent_positions: BTreeMap::new(),
            beliefs: BTreeMap::new(),
            edges: Vec::new(),
        }
    }

    pub fn set_agent_position(&mut self, agent_id: u32, pos: Vec3) {
        self.agent_positions.insert(agent_id, pos);
    }

    pub fn clear_edges(&mut self) {
        self.edges.clear();
    }

    pub fn add_bidirectional_edge(&mut self, agent_a: u32, agent_b: u32, medium: GossipLinkMedium) {
        self.edges.push(GossipChannelEdge {
            from_agent: agent_a,
            to_agent: agent_b,
            medium,
        });
        self.edges.push(GossipChannelEdge {
            from_agent: agent_b,
            to_agent: agent_a,
            medium,
        });
    }

    /// Records a direct first-hand observation (`hop_count = 0`) by `observer_agent`.
    pub fn observe_firsthand(
        &mut self,
        observer_agent: u32,
        subject_id: u64,
        position: Vec3,
        timestamp_s: f32,
    ) {
        self.beliefs.insert(
            (observer_agent, subject_id),
            EpistemicRumor {
                subject_id,
                believed_position: position,
                uncertainty_radius_m: 0.75,
                timestamp_s,
                hop_count: 0,
                spoofed_decoy: false,
            },
        );
    }

    /// Broadcasts a spoofed UHF decoy claim from `transmitter_pos` to all agents whose radio link
    /// exceeds `3.0 dB` SNR (`!jammed`). Returns how many agents accepted the decoy belief.
    pub fn inject_spoofed_radio_decoy(
        &mut self,
        subject_id: u64,
        decoy_position: Vec3,
        timestamp_s: f32,
        reachable_agents_and_snr_db: &[(u32, f32)],
    ) -> usize {
        let mut accepted = 0usize;
        for &(agent_id, snr_db) in reachable_agents_and_snr_db {
            if snr_db >= 3.0 {
                self.beliefs.insert(
                    (agent_id, subject_id),
                    EpistemicRumor {
                        subject_id,
                        believed_position: decoy_position,
                        uncertainty_radius_m: 2.0,
                        timestamp_s,
                        hop_count: 1,
                        spoofed_decoy: true,
                    },
                );
                accepted += 1;
            }
        }
        accepted
    }

    #[must_use]
    pub fn agent_belief(&self, agent_id: u32, subject_id: u64) -> Option<&EpistemicRumor> {
        self.beliefs.get(&(agent_id, subject_id))
    }

    /// Propagates one round of physical gossip across active voice/radio links. Returns the count
    /// of newly updated agent beliefs.
    pub fn step_gossip_round(&mut self) -> usize {
        let mut updates: Vec<((u32, u64), EpistemicRumor)> = Vec::new();
        for edge in &self.edges {
            let link_alive = match edge.medium {
                GossipLinkMedium::VoiceEarshot {
                    max_range_m,
                    door_sealed,
                } => {
                    if door_sealed {
                        false
                    } else if let (Some(&pa), Some(&pb)) = (
                        self.agent_positions.get(&edge.from_agent),
                        self.agent_positions.get(&edge.to_agent),
                    ) {
                        (pa - pb).length() <= max_range_m
                    } else {
                        false
                    }
                }
                GossipLinkMedium::UhfSquadRadio { snr_db, jammed } => !jammed && snr_db >= 3.0,
            };
            if !link_alive {
                continue;
            }

            for (&(holder, subj), rumor) in &self.beliefs {
                if holder != edge.from_agent || rumor.hop_count >= 6 {
                    continue;
                }
                let newer = self
                    .beliefs
                    .get(&(edge.to_agent, subj))
                    .is_none_or(|cur| rumor.timestamp_s > cur.timestamp_s + 0.05);
                if newer {
                    let inflated_r = (rumor.uncertainty_radius_m * rumor.uncertainty_radius_m
                        + self.hop_uncertainty_inflation_m * self.hop_uncertainty_inflation_m)
                        .sqrt();
                    updates.push((
                        (edge.to_agent, subj),
                        EpistemicRumor {
                            subject_id: subj,
                            believed_position: rumor.believed_position,
                            uncertainty_radius_m: inflated_r,
                            timestamp_s: rumor.timestamp_s,
                            hop_count: rumor.hop_count + 1,
                            spoofed_decoy: rumor.spoofed_decoy,
                        },
                    ));
                }
            }
        }

        let count = updates.len();
        for (key, val) in updates {
            self.beliefs.insert(key, val);
        }
        count
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn faraday_isolation_hearsay_uncertainty_inflation_and_radio_spoofing_work() {
        let mut net = MemeticGossipNetwork::new(3.5);
        let player_id = 1u64;
        net.set_agent_position(1, Vec3::new(0.0, 0.0, 0.0)); // Scout
        net.set_agent_position(2, Vec3::new(8.0, 0.0, 0.0)); // Courtyard guard (voice earshot)
        net.set_agent_position(3, Vec3::new(80.0, 0.0, 0.0)); // Helipad captain (UHF radio)
        net.set_agent_position(4, Vec3::new(25.0, 0.0, 0.0)); // Sealed steel-bunker sentry (-8 dB SNR)

        net.add_bidirectional_edge(
            1,
            2,
            GossipLinkMedium::VoiceEarshot {
                max_range_m: 15.0,
                door_sealed: false,
            },
        );
        net.add_bidirectional_edge(
            2,
            3,
            GossipLinkMedium::UhfSquadRadio {
                snr_db: 14.0,
                jammed: false,
            },
        );
        net.add_bidirectional_edge(
            2,
            4,
            GossipLinkMedium::UhfSquadRadio {
                snr_db: -8.0, // Faraday-attenuated steel bunker!
                jammed: false,
            },
        );

        net.observe_firsthand(1, player_id, Vec3::new(-3.0, 0.0, 4.0), 10.0);
        let _ = net.step_gossip_round(); // 1 -> 2
        let _ = net.step_gossip_round(); // 2 -> 3 (4 blocked by Faraday cage!)

        assert!(net.agent_belief(4, player_id).is_none()); // Zero telepathic leak!
        let b2 = net.agent_belief(2, player_id).unwrap();
        let b3 = net.agent_belief(3, player_id).unwrap();
        assert_eq!(b2.hop_count, 1);
        assert_eq!(b3.hop_count, 2);
        assert!(b3.uncertainty_radius_m > b2.uncertainty_radius_m);

        // Spoof captured radio at t = 15.0 s -> redirects guards 2 & 3 to decoy helipad `(50, 0, -40)`!
        let spoofed = net.inject_spoofed_radio_decoy(
            player_id,
            Vec3::new(50.0, 0.0, -40.0),
            15.0,
            &[(2, 18.0), (3, 12.0), (4, -8.0)],
        );
        assert_eq!(spoofed, 2);
        assert!(net.agent_belief(3, player_id).unwrap().spoofed_decoy);
        assert_eq!(
            net.agent_belief(3, player_id).unwrap().believed_position,
            Vec3::new(50.0, 0.0, -40.0)
        );
    }
}
