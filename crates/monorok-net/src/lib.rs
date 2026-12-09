#![forbid(unsafe_code)]
//! `monorok-net`: Zero-external-crate deterministic GGPO-style rollback netcode, HMAC-SHA256 binary
//! `MRKN` wire protocol, 32-bit sliding sequence/ack reliability, non-blocking `std::net::UdpSocket`
//! transport, impairment conditioning, and spatial-interest state delta replication.

pub mod causal_rollback;
pub mod protocol;
pub mod rollback;
pub mod transport;

pub use causal_rollback::{
    CausalIslandRollbackSession, CausalRollbackConfig, CausalRollbackOutcome,
};
pub use protocol::{
    EntityDeltaOp, NetError, NetPacket, NetPayload, ReliabilityTracker, NET_MAGIC,
    NET_PROTOCOL_VERSION,
};
pub use rollback::{
    combined_world_jolt_digest, combined_world_physics_digest, DesyncReport, RollbackConfig,
    RollbackSession, RollbackStepOutcome,
};
pub use transport::{
    apply_entity_deltas, build_spatial_interest_deltas, NetConditioner, UdpNetEndpoint,
};

#[cfg(test)]
mod tests {
    use super::*;
    use monorok_core::Vec3;
    use monorok_ecs::{Transform, World};
    use monorok_input::{ActionId, DeterministicInputFrame};
    use monorok_physics::{PhysicsWorld, RigidBodyDesc};
    use std::collections::{BTreeMap, BTreeSet};

    fn make_axis_frame(tick: u64, move_milli: i16) -> DeterministicInputFrame {
        let mut values_milli = BTreeMap::new();
        values_milli.insert(ActionId(1), move_milli);
        DeterministicInputFrame {
            tick,
            values_milli,
            just_pressed_actions: BTreeSet::new(),
            just_released_actions: BTreeSet::new(),
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn rollback_session_converges_bit_identically_under_packet_loss_and_late_inputs() {
        let setup_peer = || {
            let mut w = World::new();
            let e0 = w.spawn();
            let e1 = w.spawn();
            w.transforms
                .insert_tracked(e0, Transform::from_xyz(-3.0, 0.0, 0.0), 0);
            w.transforms
                .insert_tracked(e1, Transform::from_xyz(3.0, 0.0, 0.0), 0);
            let mut j = PhysicsWorld::new();
            let b0 = j.add_body(RigidBodyDesc {
                position: Vec3::new(-3.0, 1.0, 0.0),
                velocity: Vec3::ZERO,
                half_extents: Vec3::splat(0.5),
                inv_mass: 1.0,
                restitution: 0.2,
                friction: 0.5,
            });
            let b1 = j.add_body(RigidBodyDesc {
                position: Vec3::new(3.0, 1.0, 0.0),
                velocity: Vec3::ZERO,
                half_extents: Vec3::splat(0.5),
                inv_mass: 1.0,
                restitution: 0.2,
                friction: 0.5,
            });
            (w, j, [e0, e1], [b0, b1])
        };

        let (mut w_a, mut j_a, ents_a, bodies_a) = setup_peer();
        let (mut w_b, mut j_b, ents_b, bodies_b) = setup_peer();

        let cfg = RollbackConfig {
            player_count: 2,
            max_rollback_ticks: 16,
            input_delay_ticks: 0,
        };
        let mut sess_a = RollbackSession::new(cfg);
        let mut sess_b = RollbackSession::new(cfg);
        let mut cond_a_to_b = NetConditioner::new(0x1111, 0.25, 3);
        let mut cond_b_to_a = NetConditioner::new(0x2222, 0.25, 3);
        let dummy_addr: std::net::SocketAddr = "127.0.0.1:9000".parse().unwrap();

        let step_sim = |ents: [monorok_ecs::Entity; 2],
                        bodies: [monorok_physics::BodyHandle; 2],
                        tick: u64,
                        inputs: &[DeterministicInputFrame],
                        w: &mut World,
                        j: &mut PhysicsWorld| {
            w.tick = tick;
            for p in 0..2 {
                let ax = inputs[p].axis_f32(ActionId(1));
                if let Some(tr) = w.transforms.get_mut_tracked(ents[p], tick) {
                    tr.position.x += ax * 0.1;
                }
                if let Some(b) = j.body_mut(bodies[p]) {
                    b.velocity.x = ax * 2.0;
                }
            }
            let _ = j.step_deterministic(1.0 / 60.0);
        };

        for t in 0..40u64 {
            let inp_a = make_axis_frame(t, if t % 7 < 4 { 1000 } else { -500 });
            let inp_b = make_axis_frame(t, if t % 5 < 3 { -1000 } else { 750 });

            let bundle_a = sess_a.submit_local_input(0, inp_a, 8);
            let bundle_b = sess_b.submit_local_input(1, inp_b, 8);

            // Last 6 ticks flush cleanly (`drop_probability = 0.0`, `latency = 0`) so all inputs arrive!
            if t >= 34 {
                cond_a_to_b.drop_probability = 0.0;
                cond_a_to_b.latency_ticks = 0;
                cond_b_to_a.drop_probability = 0.0;
                cond_b_to_a.latency_ticks = 0;
            }
            let pkt_a = NetPacket {
                sequence: t as u32 + 1,
                ack: 0,
                ack_bits: 0,
                payload: NetPayload::InputRedundant {
                    player_id: 0,
                    start_tick: bundle_a[0].tick,
                    frames: bundle_a,
                },
            };
            let pkt_b = NetPacket {
                sequence: t as u32 + 1,
                ack: 0,
                ack_bits: 0,
                payload: NetPayload::InputRedundant {
                    player_id: 1,
                    start_tick: bundle_b[0].tick,
                    frames: bundle_b,
                },
            };
            cond_a_to_b.enqueue(t, dummy_addr, pkt_a.encode(TEST_MAC_KEY));
            cond_b_to_a.enqueue(t, dummy_addr, pkt_b.encode(TEST_MAC_KEY));

            for (_, raw) in cond_a_to_b.drain_ready(t) {
                if let NetPayload::InputRedundant {
                    player_id, frames, ..
                } = NetPacket::decode(&raw, TEST_MAC_KEY).unwrap().payload
                {
                    sess_b.receive_remote_inputs(player_id, &frames);
                }
            }
            for (_, raw) in cond_b_to_a.drain_ready(t) {
                if let NetPayload::InputRedundant {
                    player_id, frames, ..
                } = NetPacket::decode(&raw, TEST_MAC_KEY).unwrap().payload
                {
                    sess_a.receive_remote_inputs(player_id, &frames);
                }
            }

            let _ = sess_a.advance_frame(&mut w_a, &mut j_a, |tk, ins, w, j| {
                step_sim(ents_a, bodies_a, tk, ins, w, j);
            });
            let _ = sess_b.advance_frame(&mut w_b, &mut j_b, |tk, ins, w, j| {
                step_sim(ents_b, bodies_b, tk, ins, w, j);
            });
        }

        assert!(sess_a.total_rollbacks > 0 && sess_b.total_rollbacks > 0);
        assert!(
            sess_a.approx_physics_ring_bytes() > 0
                && sess_a.approx_physics_ring_bytes()
                    < j_a.approx_full_clone_bytes() * (sess_a.config.max_rollback_ticks + 2),
            "compact PhysicsSnapshot ring should be smaller than full PhysicsWorld clones"
        );
        // Both peers MUST converge to the exact same 64-bit FNV-1a World + PhysicsWorld digest!
        let hash_a = combined_world_physics_digest(&w_a, &j_a);
        let hash_b = combined_world_physics_digest(&w_b, &j_b);
        assert_eq!(hash_a, hash_b);
        assert_eq!(sess_a.verify_peer_digest(40, hash_b), Ok(true));
    }

    #[test]
    fn live_udp_endpoints_ping_pong_checksum_and_spatial_interest_deltas_work() {
        let mut server = UdpNetEndpoint::bind("127.0.0.1:0").unwrap();
        let mut client = UdpNetEndpoint::bind("127.0.0.1:0").unwrap();
        let server_addr = server.local_addr().unwrap();
        let client_addr = client.local_addr().unwrap();
        server.bind_session(TEST_MAC_KEY, 2, [(client_addr, 1)]);
        client.bind_session(TEST_MAC_KEY, 2, [(server_addr, 0)]);

        let mut world_srv = World::new();
        let near_ent = world_srv.spawn();
        let far_ent = world_srv.spawn();
        world_srv
            .transforms
            .insert_tracked(near_ent, Transform::from_xyz(4.0, 0.0, 0.0), 1);
        world_srv
            .transforms
            .insert_tracked(far_ent, Transform::from_xyz(500.0, 0.0, 0.0), 1);

        let mut replicated = BTreeSet::new();
        let ops = build_spatial_interest_deltas(&world_srv, Vec3::ZERO, 25.0, &mut replicated);
        assert_eq!(ops.len(), 1); // Only `near_ent` (`4m <= 25m`) replicated; `far_ent` (`500m`) culled!

        client
            .send_payload(
                server_addr,
                NetPayload::Ping {
                    sent_nanos: 1_000_000,
                },
            )
            .unwrap();
        server
            .send_payload(
                client_addr,
                NetPayload::StateDelta {
                    baseline_tick: 0,
                    target_tick: 1,
                    state_digest: world_srv.state_hash(),
                    ops,
                },
            )
            .unwrap();

        let mut world_cli = World::new();
        let mut remote_to_local = BTreeMap::new();
        let mut got_delta = false;
        for _ in 0..25 {
            let _ = server.poll_packets(2_500_000);
            for (_, pkt) in client.poll_packets(3_000_000) {
                if let NetPayload::StateDelta { ops, .. } = pkt.payload {
                    assert_eq!(
                        apply_entity_deltas(&mut world_cli, &mut remote_to_local, &ops, None),
                        1
                    );
                    got_delta = true;
                }
            }
            if got_delta && client.reliability.srtt_ms > 0.0 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert!(got_delta);
        assert!(client.reliability.srtt_ms > 0.0);

        // Tampered datagram fails HMAC-SHA256 cleanly (`NetError::ChecksumMismatch`).
        let mut raw = NetPacket {
            sequence: 1,
            ack: 0,
            ack_bits: 0,
            payload: NetPayload::Ping { sent_nanos: 42 },
        }
        .encode(TEST_MAC_KEY);
        let last = raw.len() - 1;
        raw[last] ^= 0xFF;
        assert!(matches!(
            NetPacket::decode(&raw, TEST_MAC_KEY),
            Err(NetError::ChecksumMismatch { .. })
        ));
        assert!(NetPacket::decode(&raw, b"other-key").is_err());
    }

    const TEST_MAC_KEY: &[u8] = b"monorok-test-session-key";

    #[test]
    fn session_player_id_digest_spawn_cap_and_remote_map() {
        let mut world = World::new();
        let remote = world.spawn();
        world.despawn(remote);
        let remote = monorok_ecs::Entity {
            index: 7,
            generation: 1,
        };
        let op = EntityDeltaOp::UpsertTransformVelocity {
            entity: remote,
            position: Vec3::new(1.0, 2.0, 3.0),
            rotation: monorok_core::Quat::IDENTITY,
            linear_vel: Vec3::ZERO,
        };
        let mut map = BTreeMap::new();
        let mut client = World::new();
        assert_eq!(
            apply_entity_deltas(&mut client, &mut map, &[op, op], None),
            2
        );
        assert_eq!(client.entity_count(), 1);
        assert_eq!(map.len(), 1);

        let digest = client.state_hash();
        assert_eq!(
            apply_entity_deltas(&mut client, &mut map, &[op], Some(digest ^ 1)),
            0
        );
        assert_eq!(
            apply_entity_deltas(&mut client, &mut map, &[op], Some(digest)),
            1
        );
        assert_eq!(client.entity_count(), 1);

        let mut sess = RollbackSession::new(RollbackConfig {
            player_count: 2,
            ..RollbackConfig::default()
        });
        sess.receive_remote_inputs(9, &[make_axis_frame(0, 100)]);
        let mut w = World::new();
        let mut p = PhysicsWorld::new();
        let _ = sess.advance_frame(&mut w, &mut p, |_, _, _, _| {});
        assert_eq!(sess.current_tick, 1);

        let mut tracker = ReliabilityTracker::new();
        let _ = tracker.on_packet_received(10, 0, 0);
        let acked = tracker.on_packet_received(10u32.wrapping_add(1000), 0, 0);
        assert!(acked.is_empty());
        let _ = tracker.on_packet_received(12, 0, 0);
        assert_eq!(tracker.on_packet_received(11, 0, 0).len(), 0);
    }
}
