//! "Butterfly-Clipped" Causal Subgraph Rollback Netcode (`CausalIslandRollbackSession`, `SPEC.md NET-005`).
//!
//! Classic GGPO rollback ([`crate::RollbackSession`]) re-simulates the *entire* `World` and
//! `PhysicsWorld` whenever a remote player's packet arrives late—limiting zero-latency rollback to
//! small arenas (`<= 16` bodies).
//!
//! [`CausalIslandRollbackSession`] computes the exact **Butterfly Influence Cone** around any
//! mispredicted remote player at `T_mis`:
//!   `R_cone(k) = base_interaction_radius_m + (k * dt) * max_signal_speed_mps`
//! and invokes [`PhysicsWorld::fork_causal_subgraph`] + [`PhysicsWorld::splice_causal_subgraph`] to
//! re-simulate **only the causally reachable island subgraph** (`< 5%` of a 200..1,000-body open
//! world!) while untouched distant bodies remain at their already-exact `T_now` state!

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use monorok_core::Vec3;
use monorok_ecs::{Entity, World, WorldSnapshot};
use monorok_input::DeterministicInputFrame;
use monorok_physics::{BodyHandle, PhysicsSnapshot, PhysicsWorld};

use crate::rollback::combined_world_physics_digest;

/// Configuration for [`CausalIslandRollbackSession`] (`NET-005`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CausalRollbackConfig {
    pub player_count: u8,
    pub max_rollback_ticks: usize,
    pub input_delay_ticks: u64,
    pub dt: f32,
    /// Upper bound on physical interaction / projectile speed (`m/s`) expanding the Butterfly Cone.
    pub max_signal_speed_mps: f32,
    /// Immediate player reach / blast radius (`m`) at `k = 0`.
    pub base_interaction_radius_m: f32,
    /// Kinematic obstacle shell thickness (`m`) outside `R_cone`.
    pub boundary_shell_m: f32,
}

impl Default for CausalRollbackConfig {
    fn default() -> Self {
        Self {
            player_count: 2,
            max_rollback_ticks: 16,
            input_delay_ticks: 0,
            dt: 1.0 / 60.0,
            max_signal_speed_mps: 18.0,
            base_interaction_radius_m: 6.0,
            boundary_shell_m: 3.0,
        }
    }
}

/// Telemetry returned by [`CausalIslandRollbackSession::advance_frame`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CausalRollbackOutcome {
    pub simulated_tick: u64,
    pub rolled_back_from: Option<u64>,
    pub resimulated_ticks: u64,
    pub active_subgraph_bodies: usize,
    pub total_dynamic_bodies: usize,
    /// Ratio `active_subgraph_bodies / total_dynamic_bodies` (`0.0` when no rollback occurred).
    pub resimulated_body_fraction: f32,
    pub state_digest: u64,
    /// Set when the earliest mispredicted tick was not in the snapshot ring.
    /// `player_id >= 32` is rejected at bind time; the active-player mask stays a `u32`.
    pub hard_desync_tick: Option<u64>,
}

#[derive(Clone, Debug)]
struct SavedCausalState {
    tick: u64,
    world: WorldSnapshot,
    physics: PhysicsSnapshot,
    player_positions: Vec<Vec3>,
}

/// Butterfly-clipped deterministic subgraph rollback session for large open worlds (`NET-005`).
#[derive(Clone, Debug)]
pub struct CausalIslandRollbackSession {
    pub config: CausalRollbackConfig,
    pub current_tick: u64,
    pub total_rollbacks: u64,
    pub total_resimulated_ticks: u64,
    /// Slot `pid` is `Some` only after a successful [`Self::bind_player_avatar`]. Unbound slots stay `None`
    /// so resizing never copies another player's avatar into the gap. `player_id >= 32` is rejected.
    player_avatars: Vec<Option<(Entity, BodyHandle)>>,
    body_to_entity: BTreeMap<BodyHandle, Entity>,
    snapshots: VecDeque<SavedCausalState>,
    confirmed_inputs: BTreeMap<(u64, u8), DeterministicInputFrame>,
    predicted_inputs: BTreeMap<(u64, u8), DeterministicInputFrame>,
    mispredicted_players_by_tick: BTreeMap<u64, BTreeSet<u8>>,
}

impl CausalIslandRollbackSession {
    #[must_use]
    pub fn new(config: CausalRollbackConfig) -> Self {
        Self {
            config: CausalRollbackConfig {
                player_count: config.player_count.clamp(1, 32),
                max_rollback_ticks: config.max_rollback_ticks.max(2),
                ..config
            },
            current_tick: 0,
            total_rollbacks: 0,
            total_resimulated_ticks: 0,
            player_avatars: Vec::new(),
            body_to_entity: BTreeMap::new(),
            snapshots: VecDeque::new(),
            confirmed_inputs: BTreeMap::new(),
            predicted_inputs: BTreeMap::new(),
            mispredicted_players_by_tick: BTreeMap::new(),
        }
    }

    /// Binds player `player_id`'s avatar `(Entity, BodyHandle)` so Butterfly Cones anchor around it.
    ///
    /// Returns `false` without mutating state when `player_id >= 32` (the active-player mask is a `u32`).
    /// Only slot `player_id` is written; gaps stay unbound.
    pub fn bind_player_avatar(&mut self, player_id: u8, entity: Entity, body: BodyHandle) -> bool {
        if player_id >= 32 || player_id >= self.config.player_count {
            return false;
        }
        let idx = player_id as usize;
        if self.player_avatars.len() <= idx {
            self.player_avatars.resize(idx + 1, None);
        }
        self.player_avatars[idx] = Some((entity, body));
        self.body_to_entity.insert(body, entity);
        true
    }

    /// Registers an additional `(BodyHandle -> Entity)` sync link so subgraph splicing updates ECS
    /// [`Transform`](monorok_ecs::Transform)s for dynamic props inside the Butterfly Cone.
    pub fn register_dynamic_prop(&mut self, entity: Entity, body: BodyHandle) {
        self.body_to_entity.insert(body, entity);
    }

    pub fn submit_local_input(
        &mut self,
        player_id: u8,
        mut frame: DeterministicInputFrame,
        redundant_window: usize,
    ) -> Vec<DeterministicInputFrame> {
        let target_tick = self.current_tick + self.config.input_delay_ticks;
        frame.tick = target_tick;
        self.confirmed_inputs
            .insert((target_tick, player_id), frame);

        let win = redundant_window.clamp(1, 16) as u64;
        let start = target_tick.saturating_sub(win - 1);
        let mut bundle = Vec::new();
        for t in start..=target_tick {
            if let Some(f) = self.confirmed_inputs.get(&(t, player_id)) {
                bundle.push(f.clone());
            }
        }
        bundle
    }

    pub fn receive_remote_inputs(&mut self, player_id: u8, frames: &[DeterministicInputFrame]) {
        if player_id >= self.config.player_count {
            return;
        }
        for frame in frames {
            let key = (frame.tick, player_id);
            if self.confirmed_inputs.contains_key(&key) {
                continue;
            }
            if frame.tick < self.current_tick {
                let mispredicted = self
                    .predicted_inputs
                    .get(&key)
                    .is_none_or(|pred| !inputs_equal(pred, frame));
                if mispredicted {
                    self.mispredicted_players_by_tick
                        .entry(frame.tick)
                        .or_default()
                        .insert(player_id);
                }
            }
            self.confirmed_inputs.insert(key, frame.clone());
        }
    }

    /// Reconciles any mispredicted past inputs by rolling back & re-simulating **only** the
    /// Butterfly-Clipped causal island subgraph (`NET-005`), then advances `current_tick` by 1!
    ///
    /// `apply_player_inputs(tick, inputs, active_players_mask, world, physics)` applies player
    /// controls before each physics step (`active_players_mask` has bit `1 << pid` set for players
    /// inside the active subgraph).
    #[allow(clippy::too_many_lines)]
    pub fn advance_frame<ApplyFn>(
        &mut self,
        world: &mut World,
        physics: &mut PhysicsWorld,
        mut apply_player_inputs: ApplyFn,
    ) -> CausalRollbackOutcome
    where
        ApplyFn: FnMut(u64, &[DeterministicInputFrame], u32, &mut World, &mut PhysicsWorld),
    {
        let total_dyn = physics.dynamic_body_count().max(1);
        let mut rolled_back_from = None;
        let mut resim_ticks = 0u64;
        let mut active_subgraph_bodies = 0usize;
        let mut hard_desync_tick = None;

        let earliest_tick = self.mispredicted_players_by_tick.keys().next().copied();
        if let Some(earliest_tick) = earliest_tick {
            let (snap_pos, inexact) = self.resolve_snapshot_index(earliest_tick);
            if let Some(snap_pos) = snap_pos {
                let restore_tick = self.snapshots[snap_pos].tick;
                if inexact {
                    hard_desync_tick = Some(earliest_tick);
                }
                let pending_mispredictions: BTreeMap<u64, BTreeSet<u8>> = self
                    .mispredicted_players_by_tick
                    .range(restore_tick..self.current_tick)
                    .map(|(k, v)| (*k, v.clone()))
                    .collect();
                for tick_key in pending_mispredictions.keys() {
                    self.mispredicted_players_by_tick.remove(tick_key);
                }
                self.mispredicted_players_by_tick
                    .retain(|&t, _| t >= restore_tick);

                let saved_base = self.snapshots[snap_pos].clone();
                let depth_ticks = self.current_tick.saturating_sub(restore_tick);
                let cone_radius = self.config.base_interaction_radius_m
                    + (depth_ticks as f32 * self.config.dt) * self.config.max_signal_speed_mps;

                // Union all mispredicted player avatar positions & handles across `[restore_tick..current_tick)`.
                let mut mispredicted_pids = BTreeSet::new();
                for pids in pending_mispredictions.values() {
                    mispredicted_pids.extend(pids.iter().copied());
                }
                let mut cone_centers = Vec::new();
                let mut seed_handles = Vec::new();
                for &pid in &mispredicted_pids {
                    if let Some(&pos) = saved_base.player_positions.get(pid as usize) {
                        cone_centers.push(pos);
                    }
                    if let Some(Some((_, bh))) = self.player_avatars.get(pid as usize) {
                        seed_handles.push(*bh);
                        if let Some(cur_b) = physics.body(*bh) {
                            cone_centers.push(cur_b.position);
                        }
                    }
                }

                let (mut sub_phys, active_handles) = physics.fork_causal_subgraph(
                    &saved_base.physics,
                    &cone_centers,
                    cone_radius,
                    self.config.boundary_shell_m,
                    &seed_handles,
                );
                active_subgraph_bodies = active_handles.len();

                // Determine which player avatars sit inside `active_handles`:
                let active_handle_set: BTreeSet<BodyHandle> =
                    active_handles.iter().copied().collect();
                let mut active_player_mask = 0u32;
                for (pid, slot) in self.player_avatars.iter().enumerate() {
                    let Some((_, bh)) = slot else {
                        continue;
                    };
                    if pid < 32 && active_handle_set.contains(bh) {
                        active_player_mask |= 1u32 << pid;
                    }
                }

                let mut sub_world = World::from_snapshot(saved_base.world);
                self.snapshots.truncate(snap_pos);
                rolled_back_from = Some(restore_tick);
                self.total_rollbacks += 1;

                // Re-simulate ONLY `sub_phys` (`active_handles`) from `restore_tick .. current_tick`!
                for t in restore_tick..self.current_tick {
                    let p_positions = self.sample_player_positions(&sub_phys);
                    self.snapshots.push_back(SavedCausalState {
                        tick: t,
                        world: sub_world.capture_snapshot(),
                        physics: sub_phys.capture_compact_snapshot(),
                        player_positions: p_positions,
                    });
                    let inputs = self.gather_tick_inputs(t);
                    sub_world.tick = t;
                    apply_player_inputs(
                        t,
                        &inputs,
                        active_player_mask,
                        &mut sub_world,
                        &mut sub_phys,
                    );
                    let _ = sub_phys.step_deterministic(self.config.dt);
                    self.sync_subgraph_transforms(
                        t + 1,
                        &active_handles,
                        &sub_phys,
                        &mut sub_world,
                    );
                    resim_ticks += 1;
                    self.total_resimulated_ticks += 1;
                }

                // Corrected inputs were applied to `sub_world`. Copy every component of active
                // entities (not just Transform) and resources back before splicing physics.
                for &bh in &active_handles {
                    if let Some(&ent) = self.body_to_entity.get(&bh) {
                        world.copy_entity_state_from(&sub_world, ent);
                    }
                }
                world.copy_resources_from(&sub_world);
                physics.splice_causal_subgraph(&sub_phys, &active_handles);
                for &bh in &active_handles {
                    if let Some(&ent) = self.body_to_entity.get(&bh) {
                        if let Some(sub_tr) = sub_world.transforms.get(ent).copied() {
                            world
                                .transforms
                                .insert_tracked(ent, sub_tr, self.current_tick);
                        }
                    }
                }
            } else {
                hard_desync_tick = Some(earliest_tick);
            }
        }

        // Snapshot `current_tick` and step the full live world forward by 1 tick!
        let tick = self.current_tick;
        let player_positions = self.sample_player_positions(physics);
        self.snapshots.push_back(SavedCausalState {
            tick,
            world: world.capture_snapshot(),
            physics: physics.capture_compact_snapshot(),
            player_positions,
        });
        while self.snapshots.len() > self.config.max_rollback_ticks {
            self.snapshots.pop_front();
        }
        if let Some(oldest) = self.snapshots.front().map(|s| s.tick) {
            self.confirmed_inputs.retain(|&(t, _), _| t >= oldest);
            self.predicted_inputs.retain(|&(t, _), _| t >= oldest);
        }

        let player_bits = u32::from(self.config.player_count.min(32));
        let all_players_mask = if player_bits >= 32 {
            u32::MAX
        } else {
            (1u32 << player_bits) - 1
        };
        let inputs = self.gather_tick_inputs(tick);
        world.tick = tick;
        apply_player_inputs(tick, &inputs, all_players_mask, world, physics);
        let _ = physics.step_deterministic(self.config.dt);
        for (&bh, &ent) in &self.body_to_entity {
            if let Some(b) = physics.body(bh) {
                if let Some(tr) = world.transforms.get_mut_tracked(ent, tick + 1) {
                    tr.position = b.position;
                    tr.rotation = b.orientation;
                }
            }
        }
        self.current_tick += 1;

        let digest = combined_world_physics_digest(world, physics);
        let frac = if rolled_back_from.is_some() {
            (active_subgraph_bodies as f32) / (total_dyn as f32)
        } else {
            0.0
        };

        CausalRollbackOutcome {
            simulated_tick: tick,
            rolled_back_from,
            resimulated_ticks: resim_ticks,
            active_subgraph_bodies,
            total_dynamic_bodies: total_dyn,
            resimulated_body_fraction: frac,
            state_digest: digest,
            hard_desync_tick,
        }
    }

    fn resolve_snapshot_index(&self, tick: u64) -> (Option<usize>, bool) {
        if let Some(i) = self.snapshots.iter().position(|s| s.tick == tick) {
            return (Some(i), false);
        }
        if let Some(i) = self.snapshots.iter().rposition(|s| s.tick <= tick) {
            return (Some(i), true);
        }
        if self.snapshots.front().is_some_and(|s| tick < s.tick) {
            return (Some(0), true);
        }
        (None, true)
    }

    fn gather_tick_inputs(&mut self, tick: u64) -> Vec<DeterministicInputFrame> {
        let mut out = Vec::with_capacity(self.config.player_count as usize);
        for pid in 0..self.config.player_count {
            if let Some(conf) = self.confirmed_inputs.get(&(tick, pid)).cloned() {
                self.predicted_inputs.insert((tick, pid), conf.clone());
                out.push(conf);
            } else {
                let mut predicted = (0..tick)
                    .rev()
                    .find_map(|prev_t| {
                        self.confirmed_inputs
                            .get(&(prev_t, pid))
                            .or_else(|| self.predicted_inputs.get(&(prev_t, pid)))
                            .cloned()
                    })
                    .unwrap_or_else(|| DeterministicInputFrame {
                        tick,
                        values_milli: BTreeMap::new(),
                        just_pressed_actions: BTreeSet::new(),
                        just_released_actions: BTreeSet::new(),
                    });
                predicted.tick = tick;
                predicted.just_pressed_actions.clear();
                predicted.just_released_actions.clear();
                self.predicted_inputs.insert((tick, pid), predicted.clone());
                out.push(predicted);
            }
        }
        out
    }

    fn sample_player_positions(&self, physics: &PhysicsWorld) -> Vec<Vec3> {
        self.player_avatars
            .iter()
            .map(|slot| {
                slot.as_ref()
                    .and_then(|pair| physics.body(pair.1).map(|b| b.position))
                    .unwrap_or(Vec3::ZERO)
            })
            .collect()
    }

    fn sync_subgraph_transforms(
        &self,
        tick: u64,
        active_handles: &[BodyHandle],
        sub_phys: &PhysicsWorld,
        sub_world: &mut World,
    ) {
        for &bh in active_handles {
            if let (Some(&ent), Some(b)) = (self.body_to_entity.get(&bh), sub_phys.body(bh)) {
                if let Some(tr) = sub_world.transforms.get_mut_tracked(ent, tick) {
                    tr.position = b.position;
                    tr.rotation = b.orientation;
                }
            }
        }
    }
}

fn inputs_equal(a: &DeterministicInputFrame, b: &DeterministicInputFrame) -> bool {
    a.values_milli == b.values_milli
        && a.just_pressed_actions == b.just_pressed_actions
        && a.just_released_actions == b.just_released_actions
}

#[cfg(test)]
mod tests {
    use super::*;
    use monorok_ecs::Transform;
    use monorok_input::ActionId;
    use monorok_physics::RigidBodyDesc;

    fn make_move_frame(tick: u64, vx_milli: i16) -> DeterministicInputFrame {
        let mut values_milli = BTreeMap::new();
        if vx_milli != 0 {
            values_milli.insert(ActionId(1), vx_milli);
        }
        DeterministicInputFrame {
            tick,
            values_milli,
            just_pressed_actions: BTreeSet::new(),
            just_released_actions: BTreeSet::new(),
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn butterfly_causal_rollback_converges_identically_on_200_body_open_world_resimulating_under_5_percent(
    ) {
        let build_200_body_world = || {
            let mut w = World::new();
            let mut p = PhysicsWorld::new();
            // Ground plane spanning `1,000 m`.
            p.add_body(RigidBodyDesc {
                position: Vec3::new(0.0, -0.5, 0.0),
                velocity: Vec3::ZERO,
                half_extents: Vec3::new(500.0, 0.5, 500.0),
                inv_mass: 0.0,
                restitution: 0.2,
                friction: 0.5,
            });
            // Player 0 at `(-150, 0.6, 0)` and Player 1 at `(0, 0.6, 0)` + 2 nearby crates near Player 1!
            let e0 = w.spawn();
            w.transforms
                .insert_tracked(e0, Transform::from_xyz(-150.0, 0.6, 0.0), 0);
            let b0 = p.add_body(RigidBodyDesc {
                position: Vec3::new(-150.0, 0.6, 0.0),
                velocity: Vec3::ZERO,
                half_extents: Vec3::splat(0.5),
                inv_mass: 1.0,
                restitution: 0.2,
                friction: 0.4,
            });

            let e1 = w.spawn();
            w.transforms
                .insert_tracked(e1, Transform::from_xyz(0.0, 0.6, 0.0), 0);
            let b1 = p.add_body(RigidBodyDesc {
                position: Vec3::new(0.0, 0.6, 0.0),
                velocity: Vec3::ZERO,
                half_extents: Vec3::splat(0.5),
                inv_mass: 1.0,
                restitution: 0.2,
                friction: 0.4,
            });

            let mut props = Vec::new();
            // 2 crates right next to Player 1 so Player 1 physically collides with & pushes them!
            for k in 0..2 {
                let px = 1.6 + (k as f32) * 1.4;
                let pe = w.spawn();
                w.transforms
                    .insert_tracked(pe, Transform::from_xyz(px, 0.6, 0.0), 0);
                let pb = p.add_body(RigidBodyDesc {
                    position: Vec3::new(px, 0.6, 0.0),
                    velocity: Vec3::ZERO,
                    half_extents: Vec3::splat(0.5),
                    inv_mass: 1.0,
                    restitution: 0.3,
                    friction: 0.4,
                });
                props.push((pe, pb));
            }
            // 196 distant dynamic props scattered across `x in [40 m .. 430 m]` actively moving & bouncing!
            for i in 0..196u32 {
                let px = 40.0 + (i as f32) * 2.0;
                let pe = w.spawn();
                w.transforms
                    .insert_tracked(pe, Transform::from_xyz(px, 1.5, 0.0), 0);
                let pb = p.add_body(RigidBodyDesc {
                    position: Vec3::new(px, 1.5, 0.0),
                    velocity: Vec3::new(0.5, -1.0, 0.0),
                    half_extents: Vec3::splat(0.45),
                    inv_mass: 1.0,
                    restitution: 0.4,
                    friction: 0.4,
                });
                props.push((pe, pb));
            }
            (w, p, [(e0, b0), (e1, b1)], props)
        };

        // `Peer Laggy` receives Player 1's inputs 4 ticks late; `Peer Omniscient` gets all inputs with 0 latency!
        let (mut w_lag, mut p_lag, players_lag, props_lag) = build_200_body_world();
        let (mut w_ref, mut p_ref, players_ref, props_ref) = build_200_body_world();

        let cfg = CausalRollbackConfig {
            player_count: 2,
            max_rollback_ticks: 16,
            input_delay_ticks: 0,
            dt: 1.0 / 60.0,
            max_signal_speed_mps: 15.0,
            base_interaction_radius_m: 5.5,
            boundary_shell_m: 2.5,
        };
        let mut sess_lag = CausalIslandRollbackSession::new(cfg);
        let mut sess_ref = CausalIslandRollbackSession::new(cfg);
        for pid in 0..2 {
            sess_lag.bind_player_avatar(pid as u8, players_lag[pid].0, players_lag[pid].1);
            sess_ref.bind_player_avatar(pid as u8, players_ref[pid].0, players_ref[pid].1);
        }
        for &(pe, pb) in &props_lag {
            sess_lag.register_dynamic_prop(pe, pb);
        }
        for &(pe, pb) in &props_ref {
            sess_ref.register_dynamic_prop(pe, pb);
        }

        let apply_ctrl = |avatars: [(Entity, BodyHandle); 2],
                          _tick: u64,
                          inputs: &[DeterministicInputFrame],
                          active_mask: u32,
                          _w: &mut World,
                          p: &mut PhysicsWorld| {
            for pid in 0..2 {
                if (active_mask & (1u32 << pid)) != 0 {
                    if let Some(b) = p.body_mut(avatars[pid].1) {
                        b.velocity.x = inputs[pid].axis_f32(ActionId(1)) * 6.5;
                    }
                }
            }
        };

        let mut delayed_queue: VecDeque<(u64, DeterministicInputFrame)> = VecDeque::new();
        let mut max_fraction_seen = 0.0f32;
        let mut rollback_triggered = false;

        for t in 0..36u64 {
            let inp0 = make_move_frame(t, if t % 6 < 3 { 800 } else { -400 });
            let inp1 = make_move_frame(
                t,
                match t % 9 {
                    0..=2 => 1000, // Slams right into the 2 nearby crates!
                    3..=5 => -900,
                    _ => 500,
                },
            );

            // Reference peer gets both inputs immediately at `t`.
            let _ = sess_ref.submit_local_input(0, inp0.clone(), 1);
            sess_ref.receive_remote_inputs(1, std::slice::from_ref(&inp1));
            let _ = sess_ref.advance_frame(&mut w_ref, &mut p_ref, |tk, ins, msk, w, p| {
                apply_ctrl(players_ref, tk, ins, msk, w, p);
            });

            // Laggy peer gets Player 0 immediately, but Player 1 arrives 4 ticks late (flushed at `t >= 31`)!
            let _ = sess_lag.submit_local_input(0, inp0, 1);
            let deliver_at = if t >= 31 { t } else { t + 4 };
            delayed_queue.push_back((deliver_at, inp1));
            while delayed_queue
                .front()
                .is_some_and(|&(d_tick, _)| d_tick <= t)
            {
                let (_, f) = delayed_queue.pop_front().unwrap();
                sess_lag.receive_remote_inputs(1, &[f]);
            }
            let out_lag = sess_lag.advance_frame(&mut w_lag, &mut p_lag, |tk, ins, msk, w, p| {
                apply_ctrl(players_lag, tk, ins, msk, w, p);
            });
            if out_lag.rolled_back_from.is_some() {
                rollback_triggered = true;
                max_fraction_seen = max_fraction_seen.max(out_lag.resimulated_body_fraction);
            }
        }

        assert!(
            rollback_triggered,
            "expected late packets to trigger causal subgraph rollbacks!"
        );
        assert!(
            max_fraction_seen < 0.05,
            "Butterfly-clipped rollback must re-simulate < 5% of the 200-body open world, got {max_fraction_seen:.3}!"
        );

        // Verify ALL 200 dynamic bodies (both the collided crates near Player 1 AND all 196 distant
        // bodies!) converged to exact bit-identical positions & velocities!
        assert_eq!(p_lag.dynamic_body_count(), 200);
        for ((_, b_lag), (_, b_ref)) in p_lag.iter_bodies().zip(p_ref.iter_bodies()) {
            assert_eq!(
                b_lag.position, b_ref.position,
                "exact bit-identical convergence required across all 200 bodies!"
            );
            assert_eq!(b_lag.velocity, b_ref.velocity);
        }
    }

    #[test]
    fn bind_player_avatar_rejects_ids_past_the_mask_and_leaves_gaps_empty() {
        use monorok_core::GenerationId;
        let mut cfg = CausalRollbackConfig::default();
        cfg.player_count = 32;
        let mut session = CausalIslandRollbackSession::new(cfg);
        let avatar = GenerationId {
            index: 1,
            generation: 1,
        };
        let body = GenerationId {
            index: 4,
            generation: 1,
        };
        assert!(session.bind_player_avatar(2, avatar, body));
        assert_eq!(session.player_avatars.len(), 3);
        assert!(session.player_avatars[0].is_none());
        assert!(session.player_avatars[1].is_none());
        assert!(session.player_avatars[2].is_some());
        assert!(!session.bind_player_avatar(32, avatar, body));
        assert_eq!(session.player_avatars.len(), 3);
        cfg.player_count = 2;
        let mut small = CausalIslandRollbackSession::new(cfg);
        assert!(!small.bind_player_avatar(2, avatar, body));
    }
}
