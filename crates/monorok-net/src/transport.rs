//! Non-blocking `std::net::UdpSocket` endpoint, deterministic packet-loss/jitter conditioner,
//! and spatial interest entity delta replication for massive open worlds.

use std::collections::BTreeSet;
use std::net::{SocketAddr, UdpSocket};

use monorok_core::Vec3;
use monorok_ecs::{Entity, Transform, Velocity, World};

use crate::protocol::{EntityDeltaOp, NetPacket, NetPayload, ReliabilityTracker};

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

/// Non-blocking `std::net::UdpSocket` endpoint with integrated [`ReliabilityTracker`].
#[derive(Debug)]
pub struct UdpNetEndpoint {
    socket: UdpSocket,
    pub reliability: ReliabilityTracker,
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
        })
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
        let (sequence, ack, ack_bits) = self.reliability.next_outbound_header();
        let pkt = NetPacket {
            sequence,
            ack,
            ack_bits,
            payload,
        };
        let bytes = pkt.encode();
        let _ = self.socket.send_to(&bytes, peer)?;
        Ok(sequence)
    }

    /// Polls all pending non-blocking UDP datagrams, discarding corrupted packets safely and
    /// auto-responding to `Ping` with `Pong`.
    pub fn poll_packets(&mut self, now_nanos: u64) -> Vec<(SocketAddr, NetPacket)> {
        let mut received = Vec::new();
        let mut buf = [0u8; 2048];
        while let Ok((len, sender)) = self.socket.recv_from(&mut buf) {
            let Ok(pkt) = NetPacket::decode(&buf[..len]) else {
                continue;
            };
            let _ = self
                .reliability
                .on_packet_received(pkt.sequence, pkt.ack, pkt.ack_bits);
            match &pkt.payload {
                NetPayload::Ping { sent_nanos } => {
                    let _ = self.send_payload(
                        sender,
                        NetPayload::Pong {
                            sent_nanos: *sent_nanos,
                        },
                    );
                }
                NetPayload::Pong { sent_nanos } if now_nanos >= *sent_nanos => {
                    self.reliability
                        .record_rtt_sample_nanos(now_nanos - *sent_nanos);
                }
                _ => {}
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
pub fn apply_entity_deltas(world: &mut World, ops: &[EntityDeltaOp]) -> usize {
    let tick = world.tick;
    let mut applied = 0usize;
    for op in ops {
        match *op {
            EntityDeltaOp::UpsertTransformVelocity {
                entity,
                position,
                rotation,
                linear_vel,
            } => {
                let target = if world.is_alive(entity) {
                    entity
                } else {
                    world.spawn()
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
                if world.despawn(entity) {
                    applied += 1;
                }
            }
        }
    }
    applied
}
