#![forbid(unsafe_code)]
//! `monorok-net`: Zero-external-crate deterministic GGPO-style rollback netcode, HMAC-SHA256 binary
//! `MRKN` wire protocol, 32-bit sliding sequence/ack reliability, non-blocking `std::net::UdpSocket`
//! transport, impairment conditioning, and spatial-interest state delta replication.

pub mod causal_rollback;
mod input_history;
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

        // Tampered datagram fails HMAC-SHA256 cleanly (`NetError::MacMismatch`).
        let mut raw = NetPacket {
            sequence: 1,
            ack: 0,
            ack_bits: 0,
            payload: NetPayload::Ping { sent_nanos: 42 },
        }
        .encode(TEST_MAC_KEY);
        let last = raw.len() - 1;
        raw[last] ^= 0xFF;
        assert_eq!(
            NetPacket::decode(&raw, TEST_MAC_KEY),
            Err(NetError::MacMismatch)
        );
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
        assert_eq!(acked, Vec::<u32>::new());
        let _ = tracker.on_packet_received(12, 0, 0);
        assert_eq!(tracker.on_packet_received(11, 0, 0), Vec::<u32>::new());
    }

    fn resign_datagram(raw: &mut [u8], key: &[u8]) {
        let mut mac_input = Vec::with_capacity(20 + raw.len().saturating_sub(52));
        mac_input.extend_from_slice(&raw[..20]);
        mac_input.extend_from_slice(&raw[52..]);
        let mac = protocol::hmac_sha256(key, &mac_input);
        raw[20..52].copy_from_slice(&mac);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn net_packet_decode_kills_m06_m07_and_rejects_reserved_trailing_and_non_finite() {
        let base_ping = NetPacket {
            sequence: 1,
            ack: 0,
            ack_bits: 0,
            payload: NetPayload::Ping { sent_nanos: 99 },
        }
        .encode(TEST_MAC_KEY);

        // Kills M06: invalid magic must return `NetError::InvalidMagic`.
        let mut bad_magic = base_ping.clone();
        bad_magic[0] ^= 0xFF;
        assert_eq!(
            NetPacket::decode(&bad_magic, TEST_MAC_KEY),
            Err(NetError::InvalidMagic {
                found: [bad_magic[0], bad_magic[1], bad_magic[2], bad_magic[3]],
            })
        );

        // Kills M07: unsupported protocol version must return `NetError::UnsupportedVersion`.
        let mut bad_ver = base_ping.clone();
        bad_ver[4] = NET_PROTOCOL_VERSION.wrapping_add(1);
        assert_eq!(
            NetPacket::decode(&bad_ver, TEST_MAC_KEY),
            Err(NetError::UnsupportedVersion { found: bad_ver[4] })
        );

        // Non-zero reserved header bytes `[6..8]` must be rejected even with a valid MAC.
        let mut bad_reserved = base_ping;
        bad_reserved[6] = 1;
        resign_datagram(&mut bad_reserved, TEST_MAC_KEY);
        assert_eq!(
            NetPacket::decode(&bad_reserved, TEST_MAC_KEY),
            Err(NetError::MalformedPayload)
        );

        // Trailing bytes must be rejected across all 4 payload kinds.
        let payloads = [
            NetPayload::InputRedundant {
                player_id: 0,
                start_tick: 0,
                frames: vec![make_axis_frame(0, 500)],
            },
            NetPayload::StateDelta {
                baseline_tick: 0,
                target_tick: 1,
                state_digest: 7,
                ops: vec![EntityDeltaOp::Despawn {
                    entity: monorok_ecs::Entity {
                        index: 1,
                        generation: 1,
                    },
                }],
            },
            NetPayload::Ping { sent_nanos: 123 },
            NetPayload::Pong { sent_nanos: 456 },
        ];
        for payload in payloads {
            let mut wire = NetPacket {
                sequence: 2,
                ack: 0,
                ack_bits: 0,
                payload,
            }
            .encode(TEST_MAC_KEY);
            wire.push(0x00);
            resign_datagram(&mut wire, TEST_MAC_KEY);
            assert_eq!(
                NetPacket::decode(&wire, TEST_MAC_KEY),
                Err(NetError::MalformedPayload)
            );
        }

        // Non-finite floats in `StateDelta` transforms/velocities must be rejected.
        for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let wire = NetPacket {
                sequence: 3,
                ack: 0,
                ack_bits: 0,
                payload: NetPayload::StateDelta {
                    baseline_tick: 0,
                    target_tick: 1,
                    state_digest: 0,
                    ops: vec![EntityDeltaOp::UpsertTransformVelocity {
                        entity: monorok_ecs::Entity {
                            index: 0,
                            generation: 1,
                        },
                        position: Vec3::new(bad_val, 0.0, 0.0),
                        rotation: monorok_core::Quat::IDENTITY,
                        linear_vel: Vec3::ZERO,
                    }],
                },
            }
            .encode(TEST_MAC_KEY);
            assert_eq!(
                NetPacket::decode(&wire, TEST_MAC_KEY),
                Err(NetError::MalformedPayload)
            );
        }
    }

    #[test]
    fn rollback_out_of_range_player_id_kills_m09_without_misprediction() {
        let mut sess = RollbackSession::new(RollbackConfig {
            player_count: 2,
            max_rollback_ticks: 8,
            input_delay_ticks: 0,
        });
        let mut w = World::new();
        let mut p = PhysicsWorld::new();
        for t in 0..4u64 {
            let _ = sess.submit_local_input(0, make_axis_frame(t, 100), 1);
            sess.receive_remote_inputs(1, &[make_axis_frame(t, -100)]);
            let _ = sess.advance_frame(&mut w, &mut p, |_, _, _, _| {});
        }
        // Boundary `player_id == player_count` (2) and out-of-range (9) targeting past ticks
        // must be ignored so they neither insert confirmed input nor trigger a rollback.
        sess.receive_remote_inputs(2, &[make_axis_frame(1, 999)]);
        sess.receive_remote_inputs(9, &[make_axis_frame(2, 999)]);
        let _ = sess.submit_local_input(0, make_axis_frame(4, 100), 1);
        sess.receive_remote_inputs(1, &[make_axis_frame(4, -100)]);
        let out = sess.advance_frame(&mut w, &mut p, |_, _, _, _| {});
        assert!(out.rolled_back_from.is_none());
        assert_eq!(out.resimulated_ticks, 0);
        assert!(out.hard_desync_tick.is_none());
        assert_eq!(sess.total_rollbacks, 0);
    }

    #[test]
    fn aged_replayed_input_after_pruning_triggers_zero_rollbacks_and_no_hard_desync() {
        let mut sess = RollbackSession::new(RollbackConfig {
            player_count: 2,
            max_rollback_ticks: 6,
            input_delay_ticks: 0,
        });
        let mut w = World::new();
        let mut p = PhysicsWorld::new();
        for t in 0..20u64 {
            let _ = sess.submit_local_input(0, make_axis_frame(t, 250), 1);
            sess.receive_remote_inputs(1, &[make_axis_frame(t, 250)]);
            let _ = sess.advance_frame(&mut w, &mut p, |_, _, _, _| {});
        }
        assert_eq!(sess.total_rollbacks, 0);

        // Replay an aged input packet (tick 2, already pruned) and a far-future frame (tick 500).
        sess.receive_remote_inputs(1, &[make_axis_frame(2, -1000), make_axis_frame(500, 1000)]);
        let _ = sess.submit_local_input(0, make_axis_frame(20, 250), 1);
        sess.receive_remote_inputs(1, &[make_axis_frame(20, 250)]);
        let out = sess.advance_frame(&mut w, &mut p, |_, _, _, _| {});
        assert!(out.rolled_back_from.is_none());
        assert!(out.hard_desync_tick.is_none());
        assert_eq!(sess.total_rollbacks, 0);

        // Same invariant on `CausalIslandRollbackSession`.
        let mut csess = CausalIslandRollbackSession::new(CausalRollbackConfig {
            player_count: 2,
            max_rollback_ticks: 6,
            ..CausalRollbackConfig::default()
        });
        let mut cw = World::new();
        let mut cp = PhysicsWorld::new();
        for t in 0..20u64 {
            let _ = csess.submit_local_input(0, make_axis_frame(t, 250), 1);
            csess.receive_remote_inputs(1, &[make_axis_frame(t, 250)]);
            let _ = csess.advance_frame(&mut cw, &mut cp, |_, _, _, _, _| {});
        }
        csess.receive_remote_inputs(1, &[make_axis_frame(2, -1000), make_axis_frame(500, 1000)]);
        let _ = csess.submit_local_input(0, make_axis_frame(20, 250), 1);
        csess.receive_remote_inputs(1, &[make_axis_frame(20, 250)]);
        let cout = csess.advance_frame(&mut cw, &mut cp, |_, _, _, _, _| {});
        assert!(cout.rolled_back_from.is_none());
        assert!(cout.hard_desync_tick.is_none());
        assert_eq!(csess.total_rollbacks, 0);
    }

    #[test]
    fn reliability_wraparound_cap_and_udp_replay_rejection_and_debug_redaction() {
        // 32-bit wraparound acks & duplicate rejection.
        let mut tracker = ReliabilityTracker::new();
        let acked = tracker.accept_packet(1, 1, 0b1111).unwrap();
        assert_eq!(acked, vec![1, 0, u32::MAX, u32::MAX - 1]);
        // Duplicate of seq 1 must be rejected.
        assert!(tracker.accept_packet(1, 1, 0b1111).is_none());
        // Out-of-order seq 3 then 2 accepted once, second seq 2 rejected.
        assert!(tracker.accept_packet(3, 0, 0).is_some());
        assert!(tracker.accept_packet(2, 0, 0).is_some());
        assert!(tracker.accept_packet(2, 0, 0).is_none());

        // `acked_local_seqs` remains bounded at `MAX_ACKED_LOCAL_SEQS`.
        for s in 10u32..2_500u32 {
            let _ = tracker.accept_packet(s, s, 1);
        }
        assert!(tracker.acked_local_len() <= protocol::MAX_ACKED_LOCAL_SEQS);

        // `UdpNetEndpoint` redacts `mac_key` in `Debug` and drops replayed UDP datagrams.
        let mut server = UdpNetEndpoint::bind("127.0.0.1:0").unwrap();
        let server_addr = server.local_addr().unwrap();
        let peer_sock = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
        peer_sock.set_nonblocking(true).unwrap();
        let peer_addr = peer_sock.local_addr().unwrap();
        server.bind_session(TEST_MAC_KEY, 2, [(peer_addr, 1)]);

        let debug_str = format!("{server:?}");
        assert!(debug_str.contains("[REDACTED]"));
        assert!(!debug_str.contains("109, 111, 110"));

        let wire = NetPacket {
            sequence: 1,
            ack: 0,
            ack_bits: 0,
            payload: NetPayload::Ping { sent_nanos: 1_234 },
        }
        .encode(TEST_MAC_KEY);
        let _ = peer_sock.send_to(&wire, server_addr).unwrap();
        let _ = peer_sock.send_to(&wire, server_addr).unwrap();

        let mut delivered = 0usize;
        for _ in 0..20 {
            delivered += server.poll_packets(5_000_000).len();
            if delivered >= 1 {
                std::thread::sleep(std::time::Duration::from_millis(2));
                delivered += server.poll_packets(5_000_000).len();
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert_eq!(delivered, 1);

        let mut pongs = 0usize;
        let mut buf = [0u8; 2048];
        for _ in 0..10 {
            while peer_sock.recv_from(&mut buf).is_ok() {
                pongs += 1;
            }
            if pongs >= 1 {
                std::thread::sleep(std::time::Duration::from_millis(2));
                while peer_sock.recv_from(&mut buf).is_ok() {
                    pongs += 1;
                }
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert_eq!(pongs, 1);
    }

    #[test]
    fn reliability_recovers_after_32_packet_burst_loss_without_deadlock() {
        let mut tracker = ReliabilityTracker::new();
        assert!(tracker.accept_packet(1, 0, 0).is_some());
        // Simulate losing 32 consecutive packets (seqs 2..=33 dropped, seq 34 arrives: ahead = 33 >= 32).
        let recovered = tracker.accept_packet(34, 10, 0b11);
        assert_eq!(recovered, Some(vec![10, 9]));
        // Subsequent packets continue advancing cleanly.
        assert!(tracker.accept_packet(35, 11, 0b1).is_some());
        // Duplicate of seq 34 is rejected.
        assert!(tracker.accept_packet(34, 0, 0).is_none());
        // Stale replay from before the burst (seq 1, 34 behind) is rejected.
        assert!(tracker.accept_packet(1, 0, 0).is_none());
        // Wraparound burst across u32::MAX -> 0 also recovers cleanly.
        let mut wrap = ReliabilityTracker::new();
        assert!(wrap.accept_packet(u32::MAX - 5, 0, 0).is_some());
        assert!(wrap.accept_packet(40, 0, 0).is_some());
        assert!(wrap.accept_packet(41, 0, 0).is_some());
    }

    #[test]
    fn apply_entity_deltas_verifies_post_delta_digest_and_rolls_back_on_mismatch() {
        let mut server = World::new();
        let e = server.spawn();
        server
            .transforms
            .insert_tracked(e, Transform::from_xyz(7.0, 2.0, -3.0), 0);
        server
            .velocities
            .insert_tracked(e, monorok_ecs::Velocity::from_linear(Vec3::X), 0);
        let server_post_digest = server.state_hash();

        let op = EntityDeltaOp::UpsertTransformVelocity {
            entity: e,
            position: Vec3::new(7.0, 2.0, -3.0),
            rotation: monorok_core::Quat::IDENTITY,
            linear_vel: Vec3::X,
        };

        let mut client = World::new();
        let mut map = BTreeMap::new();
        let pre_hash = client.state_hash();
        // Wrong post-delta digest rolls back atomically.
        assert_eq!(
            apply_entity_deltas(&mut client, &mut map, &[op], Some(server_post_digest ^ 1)),
            0
        );
        assert_eq!(client.entity_count(), 0);
        assert!(map.is_empty());
        assert_eq!(client.state_hash(), pre_hash);

        // Matching server post-delta digest succeeds even though pre-delta hash differed!
        assert_eq!(
            apply_entity_deltas(&mut client, &mut map, &[op], Some(server_post_digest)),
            1
        );
        assert_eq!(client.entity_count(), 1);
        assert_eq!(client.state_hash(), server_post_digest);
    }
}
