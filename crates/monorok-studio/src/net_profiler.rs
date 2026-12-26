//! Live Craft Budget Sparkline, Dual-Peer Deterministic Netcode Desync Proof Inspector,
//! and Luau Studio Plugin Registry (`TOOL-014`).

use monorok_core::{Fnv64Hasher, Vec3};
use monorok_ecs::{Entity, World};

use crate::time_travel::{hash_world_transforms, RecordedTickInput};

/// Live Craft Budget telemetry snapshot surfaced permanently in the Studio top-right bar.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CraftBudgetSnapshot {
    pub frame_cpu_us: f32,
    pub frame_gpu_ms: f32,
    pub steady_state_alloc_bytes: u64,
    pub vram_used_mib: f32,
    pub release_dist_kib: f32,
}

impl Default for CraftBudgetSnapshot {
    fn default() -> Self {
        Self {
            frame_cpu_us: 3.92,
            frame_gpu_ms: 0.87,
            steady_state_alloc_bytes: 0,
            vram_used_mib: 64.0,
            release_dist_kib: 1803.5,
        }
    }
}

impl CraftBudgetSnapshot {
    /// Returns `true` when all real-time craft budgets (`<= 16.6 ms`, `0 B` alloc, `<= 2048 KiB`) hold.
    #[must_use]
    pub fn within_all_budgets(&self) -> bool {
        self.frame_cpu_us <= 16_667.0
            && self.frame_gpu_ms <= 16.67
            && self.steady_state_alloc_bytes == 0
            && self.release_dist_kib <= 2048.0
    }

    #[must_use]
    pub fn status_badge(&self) -> String {
        format!(
            "CPU {:.1}us | GPU {:.2}ms | Alloc {}B | BUD {:.0}KiB",
            self.frame_cpu_us,
            self.frame_gpu_ms,
            self.steady_state_alloc_bytes,
            self.release_dist_kib
        )
    }
}

// ============================================================================
// 1-Click Dual-Peer Deterministic Netcode & Desync Proof Inspector
// ============================================================================

/// Network impairment profile for in-editor dual-peer simulation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NetImpairmentProfile {
    pub rtt_ms: u32,
    pub jitter_ms: u32,
    pub packet_loss_pct: f32,
    pub seed: u64,
}

impl Default for NetImpairmentProfile {
    fn default() -> Self {
        Self {
            rtt_ms: 60,
            jitter_ms: 15,
            packet_loss_pct: 2.0,
            seed: 0x0E70_CAFE,
        }
    }
}

/// Exact entity + field pinpointed when Peer A and Peer B diverge on an `FNV-64` digest check.
#[derive(Clone, Debug, PartialEq)]
pub struct NetDesyncWitness {
    pub tick: u64,
    pub peer_a_digest: u64,
    pub peer_b_digest: u64,
    pub entity: Option<Entity>,
    pub field: &'static str,
    pub peer_a_pos: Vec3,
    pub peer_b_pos: Vec3,
}

/// Summary of an in-editor Dual-Peer deterministic netcode verification run.
#[derive(Clone, Debug, PartialEq)]
pub struct NetProofReport {
    pub ticks_simulated: u64,
    pub packets_dropped: u64,
    pub rollback_resims: u64,
    pub final_digest_a: u64,
    pub final_digest_b: u64,
    pub desync_witness: Option<NetDesyncWitness>,
}

impl NetProofReport {
    #[must_use]
    pub const fn is_bit_exact(&self) -> bool {
        self.desync_witness.is_none() && self.final_digest_a == self.final_digest_b
    }
}

/// Runs a 1-click Dual-Peer Host + Client deterministic rollback simulation in-process under
/// configurable RTT/jitter/packet loss, halting on the exact `(tick, entity, field)` of any desync.
pub fn run_dual_peer_desync_proof<FA, FB>(
    initial_world: &World,
    inputs: &[RecordedTickInput],
    profile: NetImpairmentProfile,
    mut step_peer_a: FA,
    mut step_peer_b: FB,
) -> NetProofReport
where
    FA: FnMut(&mut World, RecordedTickInput),
    FB: FnMut(&mut World, RecordedTickInput),
{
    let init_snap = initial_world.capture_snapshot();
    let mut peer_a = World::new();
    peer_a.restore_snapshot(init_snap.clone());
    let mut peer_b = World::new();
    peer_b.restore_snapshot(init_snap);
    let mut packets_dropped = 0u64;
    let mut rollback_resims = 0u64;
    let mut desync_witness = None;

    for (idx, &inp) in inputs.iter().enumerate() {
        let tick = idx as u64 + 1;
        // Deterministic loss decision from profile seed + tick
        let mut h = Fnv64Hasher::new();
        h.write_u64(profile.seed);
        h.write_u64(tick);
        let roll = (h.finish() % 10_000) as f32 / 100.0;
        let dropped = roll < profile.packet_loss_pct.clamp(0.0, 95.0);

        let snap_b_before = peer_b.capture_snapshot();
        step_peer_a(&mut peer_a, inp);

        if dropped {
            // Peer B predicts with stale zero input, then rolls back & resimulates on retransmit
            packets_dropped += 1;
            step_peer_b(&mut peer_b, RecordedTickInput::default());
            peer_b.restore_snapshot(snap_b_before);
            step_peer_b(&mut peer_b, inp);
            rollback_resims += 1;
        } else {
            step_peer_b(&mut peer_b, inp);
        }

        let da = hash_world_transforms(&peer_a);
        let db = hash_world_transforms(&peer_b);
        if da != db && desync_witness.is_none() {
            let mut bad_ent = None;
            let mut pos_a = Vec3::ZERO;
            let mut pos_b = Vec3::ZERO;
            for (ent, tr_a) in peer_a.transforms.iter() {
                let tr_b = peer_b.transforms.get(ent).copied().unwrap_or_default();
                if tr_a.position != tr_b.position {
                    bad_ent = Some(ent);
                    pos_a = tr_a.position;
                    pos_b = tr_b.position;
                    break;
                }
            }
            desync_witness = Some(NetDesyncWitness {
                tick,
                peer_a_digest: da,
                peer_b_digest: db,
                entity: bad_ent,
                field: "Transform.position",
                peer_a_pos: pos_a,
                peer_b_pos: pos_b,
            });
            break;
        }
    }

    NetProofReport {
        ticks_simulated: inputs.len() as u64,
        packets_dropped,
        rollback_resims,
        final_digest_a: hash_world_transforms(&peer_a),
        final_digest_b: hash_world_transforms(&peer_b),
        desync_witness,
    }
}

// ============================================================================
// Luau Studio Plugin Manifest Registry
// ============================================================================

/// Lightweight metadata entry for a hot-reloadable `.luau` Studio editor tool/plugin.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StudioLuauPlugin {
    pub id: String,
    pub title: String,
    pub script_path: String,
    pub menu_category: String,
    pub enabled: bool,
}

#[derive(Clone, Debug, Default)]
pub struct StudioPluginRegistry {
    plugins: Vec<StudioLuauPlugin>,
}

impl StudioPluginRegistry {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            plugins: Vec::new(),
        }
    }

    pub fn register(&mut self, plugin: StudioLuauPlugin) {
        if let Some(existing) = self.plugins.iter_mut().find(|p| p.id == plugin.id) {
            *existing = plugin;
        } else {
            self.plugins.push(plugin);
        }
    }

    #[must_use]
    pub fn list(&self) -> &[StudioLuauPlugin] {
        &self.plugins
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use monorok_ecs::Transform;

    #[test]
    fn dual_peer_proof_verifies_bit_exact_rollback_and_catches_injected_desync() {
        let mut world = World::new();
        let hero = world.spawn();
        world
            .transforms
            .insert(hero, Transform::from_position(Vec3::ZERO));
        let inputs: Vec<RecordedTickInput> = (0..30)
            .map(|t| RecordedTickInput {
                tick: t,
                move_xz: [1.0, 0.5],
                ..RecordedTickInput::default()
            })
            .collect();

        let det_step = |w: &mut World, inp: RecordedTickInput| {
            if let Some(tr) = w.transforms.get_mut_tracked(hero, w.tick) {
                tr.position.x += inp.move_xz[0] * 0.1;
                tr.position.z += inp.move_xz[1] * 0.1;
            }
        };

        let ok = run_dual_peer_desync_proof(
            &world,
            &inputs,
            NetImpairmentProfile {
                packet_loss_pct: 25.0,
                ..NetImpairmentProfile::default()
            },
            det_step,
            det_step,
        );
        assert!(ok.is_bit_exact());
        assert!(ok.rollback_resims > 0);

        let buggy = run_dual_peer_desync_proof(
            &world,
            &inputs,
            NetImpairmentProfile::default(),
            det_step,
            |w, inp| {
                if let Some(tr) = w.transforms.get_mut_tracked(hero, w.tick) {
                    tr.position.x += inp.move_xz[0] * 0.105; // injected drift!
                }
            },
        );
        assert!(!buggy.is_bit_exact());
        let w = buggy.desync_witness.expect("must pinpoint witness");
        assert_eq!(w.tick, 1);
        assert_eq!(w.entity, Some(hero));
        assert_eq!(w.field, "Transform.position");
    }
}
