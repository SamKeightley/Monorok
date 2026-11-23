//! Binary wire packet codec (`MRKN`), FNV-64 datagram integrity checks, and 32-bit sliding-window
//! sequence/ack reliability tracking.

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fmt;

use monorok_core::{Fnv64Hasher, GenerationId, Quat, Vec3};
use monorok_ecs::Entity;
use monorok_input::{ActionId, DeterministicInputFrame};

pub const NET_MAGIC: [u8; 4] = *b"MRKN";
pub const NET_PROTOCOL_VERSION: u8 = 1;
const HEADER_LEN: usize = 28;

/// Actionable network wire decoding error (`GEN-010`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NetError {
    TruncatedDatagram { actual: usize },
    InvalidMagic { found: [u8; 4] },
    UnsupportedVersion { found: u8 },
    UnknownPayloadKind { raw: u8 },
    ChecksumMismatch { expected: u64, actual: u64 },
    MalformedPayload,
}

impl fmt::Display for NetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TruncatedDatagram { actual } => {
                write!(f, "truncated MRKN datagram ({actual} bytes < {HEADER_LEN})")
            }
            Self::InvalidMagic { found } => write!(f, "invalid MRKN packet magic {found:?}"),
            Self::UnsupportedVersion { found } => {
                write!(f, "unsupported MRKN protocol version {found}")
            }
            Self::UnknownPayloadKind { raw } => write!(f, "unknown MRKN payload tag {raw}"),
            Self::ChecksumMismatch { expected, actual } => write!(
                f,
                "MRKN datagram checksum mismatch: expected 0x{expected:016X}, got 0x{actual:016X}"
            ),
            Self::MalformedPayload => write!(f, "malformed MRKN payload body"),
        }
    }
}

impl Error for NetError {}

/// Replicated entity mutation inside a [`NetPayload::StateDelta`] packet.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum EntityDeltaOp {
    UpsertTransformVelocity {
        entity: Entity,
        position: Vec3,
        rotation: Quat,
        linear_vel: Vec3,
    },
    Despawn {
        entity: Entity,
    },
}

/// Typed UDP datagram payload for rollback inputs, delta state sync, and RTT probing.
#[derive(Clone, Debug, PartialEq)]
pub enum NetPayload {
    InputRedundant {
        player_id: u8,
        start_tick: u64,
        frames: Vec<DeterministicInputFrame>,
    },
    StateDelta {
        baseline_tick: u64,
        target_tick: u64,
        state_digest: u64,
        ops: Vec<EntityDeltaOp>,
    },
    Ping {
        sent_nanos: u64,
    },
    Pong {
        sent_nanos: u64,
    },
}

impl NetPayload {
    const fn kind_tag(&self) -> u8 {
        match self {
            Self::InputRedundant { .. } => 1,
            Self::StateDelta { .. } => 2,
            Self::Ping { .. } => 3,
            Self::Pong { .. } => 4,
        }
    }
}

/// Complete sequenced, ack-bitfield-tagged, FNV-64-authenticated UDP packet.
#[derive(Clone, Debug, PartialEq)]
pub struct NetPacket {
    pub sequence: u32,
    pub ack: u32,
    pub ack_bits: u32,
    pub payload: NetPayload,
}

impl NetPacket {
    /// Serializes this packet into a compact binary UDP datagram with FNV-64 checksum.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let mut body = Vec::with_capacity(64);
        encode_payload(&self.payload, &mut body);

        let mut header_prefix = [0u8; 20];
        header_prefix[0..4].copy_from_slice(&NET_MAGIC);
        header_prefix[4] = NET_PROTOCOL_VERSION;
        header_prefix[5] = self.payload.kind_tag();
        header_prefix[8..12].copy_from_slice(&self.sequence.to_le_bytes());
        header_prefix[12..16].copy_from_slice(&self.ack.to_le_bytes());
        header_prefix[16..20].copy_from_slice(&self.ack_bits.to_le_bytes());

        let mut hasher = Fnv64Hasher::new();
        hasher.write_bytes(&header_prefix);
        hasher.write_bytes(&body);
        let checksum = hasher.finish();

        let mut out = Vec::with_capacity(HEADER_LEN + body.len());
        out.extend_from_slice(&header_prefix);
        out.extend_from_slice(&checksum.to_le_bytes());
        out.extend_from_slice(&body);
        out
    }

    /// Validates magic, version, and FNV-64 integrity checksum before decoding the payload.
    ///
    /// # Errors
    /// Returns [`NetError`] on truncation, corruption, or unknown version/tag.
    pub fn decode(datagram: &[u8]) -> Result<Self, NetError> {
        if datagram.len() < HEADER_LEN {
            return Err(NetError::TruncatedDatagram {
                actual: datagram.len(),
            });
        }
        let magic = [datagram[0], datagram[1], datagram[2], datagram[3]];
        if magic != NET_MAGIC {
            return Err(NetError::InvalidMagic { found: magic });
        }
        let version = datagram[4];
        if version != NET_PROTOCOL_VERSION {
            return Err(NetError::UnsupportedVersion { found: version });
        }
        let kind = datagram[5];
        let sequence = u32::from_le_bytes([datagram[8], datagram[9], datagram[10], datagram[11]]);
        let ack = u32::from_le_bytes([datagram[12], datagram[13], datagram[14], datagram[15]]);
        let ack_bits = u32::from_le_bytes([datagram[16], datagram[17], datagram[18], datagram[19]]);
        let expected_crc = u64::from_le_bytes([
            datagram[20],
            datagram[21],
            datagram[22],
            datagram[23],
            datagram[24],
            datagram[25],
            datagram[26],
            datagram[27],
        ]);
        let body = &datagram[HEADER_LEN..];

        let mut hasher = Fnv64Hasher::new();
        hasher.write_bytes(&datagram[..20]);
        hasher.write_bytes(body);
        let actual_crc = hasher.finish();
        if actual_crc != expected_crc {
            return Err(NetError::ChecksumMismatch {
                expected: expected_crc,
                actual: actual_crc,
            });
        }

        let payload = decode_payload(kind, body)?;
        Ok(Self {
            sequence,
            ack,
            ack_bits,
            payload,
        })
    }
}

/// Glenn-Fiedler-style 32-bit sliding sequence/ack tracker and smoothed RTT estimator.
#[derive(Clone, Debug)]
pub struct ReliabilityTracker {
    next_local_seq: u32,
    latest_remote_seq: Option<u32>,
    remote_recv_mask: u32,
    acked_local_seqs: BTreeSet<u32>,
    pub srtt_ms: f32,
}

impl Default for ReliabilityTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl ReliabilityTracker {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            next_local_seq: 1,
            latest_remote_seq: None,
            remote_recv_mask: 0,
            acked_local_seqs: BTreeSet::new(),
            srtt_ms: 0.0,
        }
    }

    /// Allocates the next outbound packet header `(sequence, ack, ack_bits)`.
    pub fn next_outbound_header(&mut self) -> (u32, u32, u32) {
        let seq = self.next_local_seq;
        self.next_local_seq = self.next_local_seq.wrapping_add(1);
        (
            seq,
            self.latest_remote_seq.unwrap_or(0),
            self.remote_recv_mask,
        )
    }

    /// Records an inbound packet `(remote_seq, ack, ack_bits)` and returns newly confirmed local sequences.
    pub fn on_packet_received(&mut self, remote_seq: u32, ack: u32, ack_bits: u32) -> Vec<u32> {
        match self.latest_remote_seq {
            None => {
                self.latest_remote_seq = Some(remote_seq);
                self.remote_recv_mask = 1;
            }
            Some(prev) if remote_seq > prev => {
                let shift = remote_seq - prev;
                self.remote_recv_mask = if shift >= 32 {
                    1
                } else {
                    (self.remote_recv_mask << shift) | 1
                };
                self.latest_remote_seq = Some(remote_seq);
            }
            Some(prev) => {
                let diff = prev - remote_seq;
                if diff < 32 {
                    self.remote_recv_mask |= 1u32 << diff;
                }
            }
        }

        let mut newly_acked = Vec::new();
        if ack > 0 {
            for bit in 0..32u32 {
                if (ack_bits & (1u32 << bit)) != 0 && ack > bit {
                    let confirmed_seq = ack - bit;
                    if self.acked_local_seqs.insert(confirmed_seq) {
                        newly_acked.push(confirmed_seq);
                    }
                }
            }
        }
        newly_acked
    }

    pub fn record_rtt_sample_nanos(&mut self, rtt_nanos: u64) {
        let sample_ms = (rtt_nanos as f64 / 1_000_000.0) as f32;
        if self.srtt_ms <= 0.0 {
            self.srtt_ms = sample_ms;
        } else {
            self.srtt_ms = self.srtt_ms * 0.875 + sample_ms * 0.125;
        }
    }
}

fn put_f32(buf: &mut Vec<u8>, v: f32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn read_u16(b: &[u8], cursor: &mut usize) -> Result<u16, NetError> {
    if *cursor + 2 > b.len() {
        return Err(NetError::MalformedPayload);
    }
    let v = u16::from_le_bytes([b[*cursor], b[*cursor + 1]]);
    *cursor += 2;
    Ok(v)
}

fn read_u32(b: &[u8], cursor: &mut usize) -> Result<u32, NetError> {
    if *cursor + 4 > b.len() {
        return Err(NetError::MalformedPayload);
    }
    let v = u32::from_le_bytes([b[*cursor], b[*cursor + 1], b[*cursor + 2], b[*cursor + 3]]);
    *cursor += 4;
    Ok(v)
}

fn read_u64(b: &[u8], cursor: &mut usize) -> Result<u64, NetError> {
    if *cursor + 8 > b.len() {
        return Err(NetError::MalformedPayload);
    }
    let mut arr = [0u8; 8];
    arr.copy_from_slice(&b[*cursor..*cursor + 8]);
    *cursor += 8;
    Ok(u64::from_le_bytes(arr))
}

fn read_f32(b: &[u8], cursor: &mut usize) -> Result<f32, NetError> {
    Ok(f32::from_bits(read_u32(b, cursor)?))
}

fn encode_payload(payload: &NetPayload, out: &mut Vec<u8>) {
    match payload {
        NetPayload::InputRedundant {
            player_id,
            start_tick,
            frames,
        } => {
            out.push(*player_id);
            out.extend_from_slice(&start_tick.to_le_bytes());
            out.extend_from_slice(&(frames.len() as u16).to_le_bytes());
            for f in frames {
                out.extend_from_slice(&f.tick.to_le_bytes());
                out.extend_from_slice(&(f.values_milli.len() as u16).to_le_bytes());
                for (&act, &val) in &f.values_milli {
                    out.extend_from_slice(&act.0.to_le_bytes());
                    out.extend_from_slice(&val.to_le_bytes());
                }
                out.extend_from_slice(&(f.just_pressed_actions.len() as u16).to_le_bytes());
                for &act in &f.just_pressed_actions {
                    out.extend_from_slice(&act.0.to_le_bytes());
                }
                out.extend_from_slice(&(f.just_released_actions.len() as u16).to_le_bytes());
                for &act in &f.just_released_actions {
                    out.extend_from_slice(&act.0.to_le_bytes());
                }
            }
        }
        NetPayload::StateDelta {
            baseline_tick,
            target_tick,
            state_digest,
            ops,
        } => {
            out.extend_from_slice(&baseline_tick.to_le_bytes());
            out.extend_from_slice(&target_tick.to_le_bytes());
            out.extend_from_slice(&state_digest.to_le_bytes());
            out.extend_from_slice(&(ops.len() as u32).to_le_bytes());
            for op in ops {
                match *op {
                    EntityDeltaOp::UpsertTransformVelocity {
                        entity,
                        position,
                        rotation,
                        linear_vel,
                    } => {
                        out.push(1);
                        out.extend_from_slice(&entity.to_u64().to_le_bytes());
                        for v in [
                            position.x,
                            position.y,
                            position.z,
                            rotation.x,
                            rotation.y,
                            rotation.z,
                            rotation.w,
                            linear_vel.x,
                            linear_vel.y,
                            linear_vel.z,
                        ] {
                            put_f32(out, v);
                        }
                    }
                    EntityDeltaOp::Despawn { entity } => {
                        out.push(2);
                        out.extend_from_slice(&entity.to_u64().to_le_bytes());
                    }
                }
            }
        }
        NetPayload::Ping { sent_nanos } | NetPayload::Pong { sent_nanos } => {
            out.extend_from_slice(&sent_nanos.to_le_bytes());
        }
    }
}

#[allow(clippy::too_many_lines)]
fn decode_payload(kind: u8, b: &[u8]) -> Result<NetPayload, NetError> {
    let mut c = 0usize;
    match kind {
        1 => {
            if b.is_empty() {
                return Err(NetError::MalformedPayload);
            }
            let player_id = b[0];
            c += 1;
            let start_tick = read_u64(b, &mut c)?;
            let frame_count = read_u16(b, &mut c)? as usize;
            let mut frames = Vec::with_capacity(frame_count.min(64));
            for _ in 0..frame_count {
                let tick = read_u64(b, &mut c)?;
                let val_count = read_u16(b, &mut c)? as usize;
                let mut values_milli = BTreeMap::new();
                for _ in 0..val_count {
                    let act = ActionId(read_u16(b, &mut c)?);
                    let raw_i16 = read_u16(b, &mut c)? as i16;
                    values_milli.insert(act, raw_i16);
                }
                let jp_count = read_u16(b, &mut c)? as usize;
                let mut just_pressed_actions = BTreeSet::new();
                for _ in 0..jp_count {
                    just_pressed_actions.insert(ActionId(read_u16(b, &mut c)?));
                }
                let jr_count = read_u16(b, &mut c)? as usize;
                let mut just_released_actions = BTreeSet::new();
                for _ in 0..jr_count {
                    just_released_actions.insert(ActionId(read_u16(b, &mut c)?));
                }
                frames.push(DeterministicInputFrame {
                    tick,
                    values_milli,
                    just_pressed_actions,
                    just_released_actions,
                });
            }
            Ok(NetPayload::InputRedundant {
                player_id,
                start_tick,
                frames,
            })
        }
        2 => {
            let baseline_tick = read_u64(b, &mut c)?;
            let target_tick = read_u64(b, &mut c)?;
            let state_digest = read_u64(b, &mut c)?;
            let op_count = read_u32(b, &mut c)? as usize;
            let mut ops = Vec::with_capacity(op_count.min(512));
            for _ in 0..op_count {
                if c >= b.len() {
                    return Err(NetError::MalformedPayload);
                }
                let tag = b[c];
                c += 1;
                let packed = read_u64(b, &mut c)?;
                let entity = GenerationId::from_u64(packed).ok_or(NetError::MalformedPayload)?;
                match tag {
                    1 => {
                        let position = Vec3::new(
                            read_f32(b, &mut c)?,
                            read_f32(b, &mut c)?,
                            read_f32(b, &mut c)?,
                        );
                        let rotation = Quat::new(
                            read_f32(b, &mut c)?,
                            read_f32(b, &mut c)?,
                            read_f32(b, &mut c)?,
                            read_f32(b, &mut c)?,
                        );
                        let linear_vel = Vec3::new(
                            read_f32(b, &mut c)?,
                            read_f32(b, &mut c)?,
                            read_f32(b, &mut c)?,
                        );
                        ops.push(EntityDeltaOp::UpsertTransformVelocity {
                            entity,
                            position,
                            rotation,
                            linear_vel,
                        });
                    }
                    2 => ops.push(EntityDeltaOp::Despawn { entity }),
                    _ => return Err(NetError::MalformedPayload),
                }
            }
            Ok(NetPayload::StateDelta {
                baseline_tick,
                target_tick,
                state_digest,
                ops,
            })
        }
        3 => Ok(NetPayload::Ping {
            sent_nanos: read_u64(b, &mut c)?,
        }),
        4 => Ok(NetPayload::Pong {
            sent_nanos: read_u64(b, &mut c)?,
        }),
        other => Err(NetError::UnknownPayloadKind { raw: other }),
    }
}
