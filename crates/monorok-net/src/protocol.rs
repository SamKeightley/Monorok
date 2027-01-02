//! Binary wire packet codec (`MRKN`), HMAC-SHA256 datagram authentication, and 32-bit sliding-window
//! sequence/ack reliability tracking.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::error::Error;
use std::fmt;

use monorok_core::{GenerationId, Quat, Vec3};
use monorok_ecs::Entity;
use monorok_input::{ActionId, DeterministicInputFrame};

pub const NET_MAGIC: [u8; 4] = *b"MRKN";
pub const NET_PROTOCOL_VERSION: u8 = 2;
/// Sliding-window cap on retained local sequence acknowledgements per peer.
pub const MAX_ACKED_LOCAL_SEQS: usize = 1024;
const HEADER_LEN: usize = 52;
const PREFIX_LEN: usize = 20;

/// Actionable network wire decoding error (`GEN-010`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NetError {
    TruncatedDatagram { actual: usize },
    InvalidMagic { found: [u8; 4] },
    UnsupportedVersion { found: u8 },
    UnknownPayloadKind { raw: u8 },
    MacMismatch,
    MalformedPayload,
    UntrustedPeer,
    PlayerIdOutOfRange { player_id: u8 },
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
            Self::MacMismatch => write!(f, "MRKN datagram MAC verification failed"),
            Self::MalformedPayload => write!(f, "malformed MRKN payload body"),
            Self::UntrustedPeer => write!(f, "MRKN datagram from a non-peer was ignored"),
            Self::PlayerIdOutOfRange { player_id } => {
                write!(f, "MRKN player_id {player_id} is outside the session")
            }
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

/// Complete sequenced, ack-bitfield-tagged, HMAC-SHA256-authenticated UDP packet.
#[derive(Clone, Debug, PartialEq)]
pub struct NetPacket {
    pub sequence: u32,
    pub ack: u32,
    pub ack_bits: u32,
    pub payload: NetPayload,
}

impl NetPacket {
    /// Serializes this packet into a compact binary UDP datagram authenticated with HMAC-SHA256.
    ///
    /// `key` is the session MAC key. An empty key is still a key, but peers must share it.
    #[must_use]
    pub fn encode(&self, key: &[u8]) -> Vec<u8> {
        let mut body = Vec::with_capacity(64);
        encode_payload(&self.payload, &mut body);

        let mut header_prefix = [0u8; PREFIX_LEN];
        header_prefix[0..4].copy_from_slice(&NET_MAGIC);
        header_prefix[4] = NET_PROTOCOL_VERSION;
        header_prefix[5] = self.payload.kind_tag();
        header_prefix[8..12].copy_from_slice(&self.sequence.to_le_bytes());
        header_prefix[12..16].copy_from_slice(&self.ack.to_le_bytes());
        header_prefix[16..20].copy_from_slice(&self.ack_bits.to_le_bytes());

        let mut mac_input = Vec::with_capacity(PREFIX_LEN + body.len());
        mac_input.extend_from_slice(&header_prefix);
        mac_input.extend_from_slice(&body);
        let mac = hmac_sha256(key, &mac_input);

        let mut out = Vec::with_capacity(HEADER_LEN + body.len());
        out.extend_from_slice(&header_prefix);
        out.extend_from_slice(&mac);
        out.extend_from_slice(&body);
        out
    }

    /// Validates magic, version, and HMAC-SHA256 before decoding the payload.
    ///
    /// # Errors
    /// Returns [`NetError`] on truncation, a bad MAC, or an unknown version/tag.
    pub fn decode(datagram: &[u8], key: &[u8]) -> Result<Self, NetError> {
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
        let mut expected_mac = [0u8; 32];
        expected_mac.copy_from_slice(&datagram[PREFIX_LEN..HEADER_LEN]);
        let body = &datagram[HEADER_LEN..];

        let mut mac_input = Vec::with_capacity(PREFIX_LEN + body.len());
        mac_input.extend_from_slice(&datagram[..PREFIX_LEN]);
        mac_input.extend_from_slice(body);
        let actual_mac = hmac_sha256(key, &mac_input);
        if !mac_equal(&actual_mac, &expected_mac) {
            return Err(NetError::MacMismatch);
        }
        if datagram[6..8] != [0, 0] {
            return Err(NetError::MalformedPayload);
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
    acked_local_order: VecDeque<u32>,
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
            acked_local_order: VecDeque::new(),
            srtt_ms: 0.0,
        }
    }

    /// Number of retained local sequence acknowledgements (bounded by [`MAX_ACKED_LOCAL_SEQS`]).
    #[must_use]
    pub fn acked_local_len(&self) -> usize {
        self.acked_local_seqs.len()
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

    fn record_acked_local_seq(&mut self, confirmed_seq: u32) -> bool {
        if !self.acked_local_seqs.insert(confirmed_seq) {
            return false;
        }
        self.acked_local_order.push_back(confirmed_seq);
        while self.acked_local_order.len() > MAX_ACKED_LOCAL_SEQS {
            if let Some(evicted) = self.acked_local_order.pop_front() {
                self.acked_local_seqs.remove(&evicted);
            }
        }
        true
    }

    /// Validates an inbound packet `(remote_seq, ack, ack_bits)` against the 32-packet sliding
    /// window. Returns `Some(newly_acked)` if `remote_seq` is fresh (either advancing forward in
    /// wrapping 32-bit sequence space or filling a previously unseen slot within the last 31
    /// packets), or `None` if the packet is a duplicate or an out-of-window stale replay.
    ///
    /// Sequence and acknowledgement comparisons use wrapping 32-bit arithmetic (RFC 1982 half-space)
    /// so burst packet losses of `>= 32` packets and wraparound across `u32::MAX -> 0` recover
    /// cleanly without deadlocking the connection.
    pub fn accept_packet(&mut self, remote_seq: u32, ack: u32, ack_bits: u32) -> Option<Vec<u32>> {
        let is_fresh = match self.latest_remote_seq {
            None => {
                self.latest_remote_seq = Some(remote_seq);
                self.remote_recv_mask = 1;
                true
            }
            Some(prev) => {
                let ahead = remote_seq.wrapping_sub(prev);
                if ahead == 0 {
                    false
                } else if ahead < 32 {
                    self.remote_recv_mask = (self.remote_recv_mask << ahead) | 1;
                    self.latest_remote_seq = Some(remote_seq);
                    true
                } else if ahead < 0x8000_0000 {
                    // Burst loss of >= 32 consecutive packets: all prior window bits shifted out,
                    // advance window cleanly to the new latest sequence.
                    self.remote_recv_mask = 1;
                    self.latest_remote_seq = Some(remote_seq);
                    true
                } else {
                    let behind = prev.wrapping_sub(remote_seq);
                    if behind < 32 {
                        let bit = 1u32 << behind;
                        if (self.remote_recv_mask & bit) == 0 {
                            self.remote_recv_mask |= bit;
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                }
            }
        };
        if !is_fresh {
            return None;
        }

        let mut newly_acked = Vec::new();
        if ack_bits != 0 {
            for bit in 0..32u32 {
                if (ack_bits & (1u32 << bit)) != 0 {
                    let confirmed_seq = ack.wrapping_sub(bit);
                    if self.record_acked_local_seq(confirmed_seq) {
                        newly_acked.push(confirmed_seq);
                    }
                }
            }
        }
        Some(newly_acked)
    }

    /// Records an inbound packet `(remote_seq, ack, ack_bits)` and returns newly confirmed local
    /// sequences (empty for duplicates or out-of-window packets).
    pub fn on_packet_received(&mut self, remote_seq: u32, ack: u32, ack_bits: u32) -> Vec<u32> {
        self.accept_packet(remote_seq, ack, ack_bits)
            .unwrap_or_default()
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

fn mac_equal(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

/// HMAC-SHA256 (`RFC 2104`) over `message` using `key`. Implemented in-tree so `monorok-net` stays std-only.
#[must_use]
pub fn hmac_sha256(key: &[u8], message: &[u8]) -> [u8; 32] {
    const BLOCK: usize = 64;
    let mut kpad = [0u8; BLOCK];
    if key.len() > BLOCK {
        let hashed = sha256(key);
        kpad[..32].copy_from_slice(&hashed);
    } else {
        kpad[..key.len()].copy_from_slice(key);
    }
    let mut ipad = [0u8; BLOCK];
    let mut opad = [0u8; BLOCK];
    for i in 0..BLOCK {
        ipad[i] = kpad[i] ^ 0x36;
        opad[i] = kpad[i] ^ 0x5c;
    }
    let mut inner = Vec::with_capacity(BLOCK + message.len());
    inner.extend_from_slice(&ipad);
    inner.extend_from_slice(message);
    let inner_hash = sha256(&inner);
    let mut outer = [0u8; BLOCK + 32];
    outer[..BLOCK].copy_from_slice(&opad);
    outer[BLOCK..].copy_from_slice(&inner_hash);
    sha256(&outer)
}

const SHA256_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

const SHA256_H0: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

fn sha256(message: &[u8]) -> [u8; 32] {
    let mut h = SHA256_H0;
    let bit_len = (message.len() as u64).saturating_mul(8);
    let mut data = Vec::with_capacity(message.len() + 72);
    data.extend_from_slice(message);
    data.push(0x80);
    while data.len() % 64 != 56 {
        data.push(0);
    }
    data.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in data.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let mut a = h[0];
        let mut b = h[1];
        let mut c = h[2];
        let mut d = h[3];
        let mut e = h[4];
        let mut f = h[5];
        let mut g = h[6];
        let mut hh = h[7];
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    let mut out = [0u8; 32];
    for (i, &word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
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

fn read_finite_f32(b: &[u8], cursor: &mut usize) -> Result<f32, NetError> {
    let v = f32::from_bits(read_u32(b, cursor)?);
    if !v.is_finite() {
        return Err(NetError::MalformedPayload);
    }
    Ok(v)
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
            if c != b.len() {
                return Err(NetError::MalformedPayload);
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
                            read_finite_f32(b, &mut c)?,
                            read_finite_f32(b, &mut c)?,
                            read_finite_f32(b, &mut c)?,
                        );
                        let rotation = Quat::new(
                            read_finite_f32(b, &mut c)?,
                            read_finite_f32(b, &mut c)?,
                            read_finite_f32(b, &mut c)?,
                            read_finite_f32(b, &mut c)?,
                        );
                        let linear_vel = Vec3::new(
                            read_finite_f32(b, &mut c)?,
                            read_finite_f32(b, &mut c)?,
                            read_finite_f32(b, &mut c)?,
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
            if c != b.len() {
                return Err(NetError::MalformedPayload);
            }
            Ok(NetPayload::StateDelta {
                baseline_tick,
                target_tick,
                state_digest,
                ops,
            })
        }
        3 => {
            let sent_nanos = read_u64(b, &mut c)?;
            if c != b.len() {
                return Err(NetError::MalformedPayload);
            }
            Ok(NetPayload::Ping { sent_nanos })
        }
        4 => {
            let sent_nanos = read_u64(b, &mut c)?;
            if c != b.len() {
                return Err(NetError::MalformedPayload);
            }
            Ok(NetPayload::Pong { sent_nanos })
        }
        other => Err(NetError::UnknownPayloadKind { raw: other }),
    }
}
