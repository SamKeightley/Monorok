//! Non-blocking `std::net::UdpSocket` endpoint, deterministic packet-loss/jitter conditioner,
//! and spatial interest entity delta replication for massive open worlds.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::net::{SocketAddr, UdpSocket};

use monorok_core::Vec3;
use monorok_ecs::{Entity, Transform, Velocity, World};

use crate::protocol::{EntityDeltaOp, NetPacket, NetPayload, ReliabilityTracker};

/// Hard cap on entities spawned from a single state-delta packet.
pub const MAX_SPAWNS_PER_PACKET: usize = 64;
/// Hard cap on UDP datagrams drained per [`UdpNetEndpoint::poll_packets`] call.
pub const MAX_DATAGRAMS_PER_POLL: usize = 256;

/// Deterministic network link impairment simulator (packet loss + tick delay queue) for CI soak tests.
#[derive(Clone, Debug)]
pub struct NetConditioner {
    pub drop_probability: f32,
    pub latency_ticks: u64,
    rng_state: u64,
    in_flight: Vec<(u64, SocketAddr, Vec<u8>)>,
}

impl NetConditioner {
    #[must_use]
    pub const fn new(seed: u64, drop_probability: f32, latency_ticks: u64) -> Self {
        Self {
            drop_probability,
            latency_ticks,
            rng_state: if seed == 0 {
                0xCAFE_BABE_1234_5678
            } else {
                seed
            },
            in_flight: Vec::new(),
        }
    }

    fn next_unit_f32(&mut self) -> f32 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng_state = x;
        ((x >> 40) as u32 as f32) / ((1u32 << 24) as f32)
    }

    /// Enqueues an outbound datagram at `now_tick` if not dropped by `drop_probability`.
    pub fn enqueue(&mut self, now_tick: u64, dest: SocketAddr, datagram: Vec<u8>) -> bool {
        if self.drop_probability > 0.0 && self.next_unit_f32() < self.drop_probability {
            return false;
        }
        self.in_flight
            .push((now_tick + self.latency_ticks, dest, datagram));
        true
    }

    /// Drains all datagrams whose delivery tick `<= now_tick`.
    pub fn drain_ready(&mut self, now_tick: u64) -> Vec<(SocketAddr, Vec<u8>)> {
        let mut ready = Vec::new();
        let mut remaining = Vec::new();
        for item in self.in_flight.drain(..) {
            if item.0 <= now_tick {
                ready.push((item.1, item.2));
            } else {
                remaining.push(item);
            }
        }
        self.in_flight = remaining;
        ready
    }
}

/// Non-blocking `std::net::UdpSocket` endpoint with per-peer [`ReliabilityTracker`] state.
///
/// After [`Self::bind_session`], datagrams are authenticated with the session HMAC key.
/// Packets from addresses that are not bound peers are ignored, duplicate or out-of-window
/// sequences are dropped per peer before replying or forwarding, and `InputRedundant.player_id`
/// is replaced with the id assigned to that peer (the payload id is not authoritative).
pub struct UdpNetEndpoint {
    socket: UdpSocket,
    pub reliability: ReliabilityTracker,
    peer_reliability: BTreeMap<SocketAddr, ReliabilityTracker>,
    mac_key: Vec<u8>,
    trusted_peers: BTreeMap<SocketAddr, u8>,
    player_count: u8,
    session_bound: bool,
}

impl fmt::Debug for UdpNetEndpoint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("UdpNetEndpoint")
            .field("socket", &self.socket)
            .field("reliability", &self.reliability)
            .field("peer_reliability", &self.peer_reliability)
            .field("mac_key", &"[REDACTED]")
            .field("trusted_peers", &self.trusted_peers)
            .field("player_count", &self.player_count)
            .field("session_bound", &self.session_bound)
            .finish()
    }
}

impl UdpNetEndpoint {
    /// Binds a non-blocking UDP socket (`"127.0.0.1:0"` selects an ephemeral OS port).
    ///
    /// # Errors
    /// Returns [`std::io::Error`] if socket binding fails.
    pub fn bind(addr: &str) -> std::io::Result<Self> {
        let socket = UdpSocket::bind(addr)?;
        socket.set_nonblocking(true)?;
        Ok(Self {
            socket,
            reliability: ReliabilityTracker::new(),
            peer_reliability: BTreeMap::new(),
            mac_key: Vec::new(),
            trusted_peers: BTreeMap::new(),
            player_count: 1,
            session_bound: false,
        })
    }

    /// Installs the shared HMAC key and the peer → `player_id` table.
    ///
    /// `player_id` values outside `0..player_count` are not inserted. Until this is called,
    /// [`Self::poll_packets`] drops every datagram.
    pub fn bind_session(
        &mut self,
        key: &[u8],
        player_count: u8,
        peers: impl IntoIterator<Item = (SocketAddr, u8)>,
    ) {
        self.mac_key = key.to_vec();
        self.player_count = player_count.max(1);
        self.trusted_peers.clear();
        self.peer_reliability.clear();
        self.reliability = ReliabilityTracker::new();
        for (addr, pid) in peers {
            if pid < self.player_count {
                self.trusted_peers.insert(addr, pid);
                self.peer_reliability
                    .insert(addr, ReliabilityTracker::new());
            }
        }
        self.session_bound = true;
    }

    /// Session player id for `peer`, if that address was bound.
    #[must_use]
    pub fn peer_player_id(&self, peer: SocketAddr) -> Option<u8> {
        self.trusted_peers.get(&peer).copied()
    }

    /// Per-peer [`ReliabilityTracker`] state for `peer`, if tracked.
    #[must_use]
    pub fn peer_reliability(&self, peer: SocketAddr) -> Option<&ReliabilityTracker> {
        self.peer_reliability.get(&peer)
    }

    /// Returns the bound local `SocketAddr`.
    ///
    /// # Errors
    /// Returns [`std::io::Error`] if querying the local address fails.
    pub fn local_addr(&self) -> std::io::Result<SocketAddr> {
        self.socket.local_addr()
    }

    /// Encodes and transmits `payload` to `peer`, returning the assigned packet sequence number.
    ///
    /// # Errors
    /// Returns [`std::io::Error`] if UDP transmission fails.
    pub fn send_payload(&mut self, peer: SocketAddr, payload: NetPayload) -> std::io::Result<u32> {
        let (sequence, ack, ack_bits) = if let Some(tracker) = self.peer_reliability.get_mut(&peer)
        {
            tracker.next_outbound_header()
        } else {
            self.peer_reliability
                .entry(peer)
                .or_default()
                .next_outbound_header()
        };
        let pkt = NetPacket {
            sequence,
            ack,
            ack_bits,
            payload,
        };
        let bytes = pkt.encode(&self.mac_key);
        let _ = self.socket.send_to(&bytes, peer)?;
        Ok(sequence)
    }

    /// Polls up to [`MAX_DATAGRAMS_PER_POLL`] pending non-blocking UDP datagrams.
    ///
    /// Corrupted, unauthenticated, non-peer, and duplicate/stale replayed datagrams are discarded
    /// before replying or forwarding. Fresh `Ping` packets draw a `Pong`. `InputRedundant.player_id`
    /// is overwritten with the session id for `sender`.
    pub fn poll_packets(&mut self, now_nanos: u64) -> Vec<(SocketAddr, NetPacket)> {
        let mut received = Vec::new();
        let mut buf = [0u8; 2048];
        for _ in 0..MAX_DATAGRAMS_PER_POLL {
            let Ok((len, sender)) = self.socket.recv_from(&mut buf) else {
                break;
            };
            if !self.session_bound {
                continue;
            }
            let Some(&session_pid) = self.trusted_peers.get(&sender) else {
                continue;
            };
            if session_pid >= self.player_count {
                continue;
            }
            let Ok(mut pkt) = NetPacket::decode(&buf[..len], &self.mac_key) else {
                continue;
            };
            let peer_tracker = self.peer_reliability.entry(sender).or_default();
            if peer_tracker
                .accept_packet(pkt.sequence, pkt.ack, pkt.ack_bits)
                .is_none()
            {
                continue;
            }
            if let NetPayload::InputRedundant { player_id, .. } = &mut pkt.payload {
                *player_id = session_pid;
            }
            let mut reply_pong_nanos = None;
            match &pkt.payload {
                NetPayload::Ping { sent_nanos } => {
                    reply_pong_nanos = Some(*sent_nanos);
                }
                NetPayload::Pong { sent_nanos } if now_nanos >= *sent_nanos => {
                    peer_tracker.record_rtt_sample_nanos(now_nanos - *sent_nanos);
                    self.reliability.srtt_ms = peer_tracker.srtt_ms;
                }
                _ => {}
            }
            if let Some(sent_nanos) = reply_pong_nanos {
                let _ = self.send_payload(sender, NetPayload::Pong { sent_nanos });
            }
            received.push((sender, pkt));
        }
        received
    }
}

/// Computes spatial-interest-filtered [`EntityDeltaOp`]s for entities near `viewer_pos`.
#[must_use]
pub fn build_spatial_interest_deltas(
    world: &World,
    viewer_pos: Vec3,
    interest_radius: f32,
    previously_replicated: &mut BTreeSet<Entity>,
) -> Vec<EntityDeltaOp> {
    let r2 = interest_radius.max(0.0) * interest_radius.max(0.0);
    let mut currently_visible = BTreeSet::new();
    let mut ops = Vec::new();

    for (entity, tr) in world.transforms.iter() {
        if (tr.position - viewer_pos).length_sq() <= r2 {
            currently_visible.insert(entity);
            let lin_vel = world
                .velocities
                .get(entity)
                .map_or(Vec3::ZERO, |v| v.linear);
            ops.push(EntityDeltaOp::UpsertTransformVelocity {
                entity,
                position: tr.position,
                rotation: tr.rotation,
                linear_vel: lin_vel,
            });
        }
    }

    for &old_ent in previously_replicated.iter() {
        if !currently_visible.contains(&old_ent) {
            ops.push(EntityDeltaOp::Despawn { entity: old_ent });
        }
    }
    *previously_replicated = currently_visible;
    ops
}

/// Applies received [`EntityDeltaOp`]s onto a client `World`.
///
/// `remote_to_local` remembers the first spawn for each remote id so later deltas update that
/// entity instead of spawning again. When `state_digest` is `Some`, it is compared to the
/// post-delta [`World::state_hash`] after applying `ops`; on mismatch, the delta is rolled back
/// atomically and `0` is returned.
/// At most [`MAX_SPAWNS_PER_PACKET`] new entities are created.
pub fn apply_entity_deltas(
    world: &mut World,
    remote_to_local: &mut BTreeMap<Entity, Entity>,
    ops: &[EntityDeltaOp],
    state_digest: Option<u64>,
) -> usize {
    let rollback_state = state_digest.map(|_| (world.capture_snapshot(), remote_to_local.clone()));
    let tick = world.tick;
    let mut applied = 0usize;
    let mut spawned = 0usize;
    for op in ops {
        match *op {
            EntityDeltaOp::UpsertTransformVelocity {
                entity,
                position,
                rotation,
                linear_vel,
            } => {
                let Some(target) =
                    resolve_replicated_entity(world, remote_to_local, entity, &mut spawned)
                else {
                    continue;
                };
                let mut tr = world
                    .transforms
                    .get(target)
                    .copied()
                    .unwrap_or(Transform::IDENTITY);
                tr.position = position;
                tr.rotation = rotation;
                world.transforms.insert_tracked(target, tr, tick);
                world
                    .velocities
                    .insert_tracked(target, Velocity::from_linear(linear_vel), tick);
                applied += 1;
            }
            EntityDeltaOp::Despawn { entity } => {
                let local = remote_to_local.remove(&entity).unwrap_or(entity);
                if world.despawn(local) {
                    applied += 1;
                }
            }
        }
    }
    if let (Some(expected), Some((prev_world, prev_map))) = (state_digest, rollback_state) {
        if world.state_hash() != expected {
            world.restore_snapshot(prev_world);
            *remote_to_local = prev_map;
            return 0;
        }
    }
    applied
}

fn resolve_replicated_entity(
    world: &mut World,
    remote_to_local: &mut BTreeMap<Entity, Entity>,
    remote: Entity,
    spawned: &mut usize,
) -> Option<Entity> {
    if let Some(&mapped) = remote_to_local.get(&remote) {
        if world.is_alive(mapped) {
            return Some(mapped);
        }
    }
    if world.is_alive(remote) {
        remote_to_local.insert(remote, remote);
        return Some(remote);
    }
    if *spawned >= MAX_SPAWNS_PER_PACKET {
        return None;
    }
    let local = world.spawn();
    *spawned += 1;
    remote_to_local.insert(remote, local);
    Some(local)
}
