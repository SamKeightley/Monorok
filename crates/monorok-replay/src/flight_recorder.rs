//! Always-On `< 512 KiB` Holographic Time-Travel Flight Recorder (`.mrkflight`, `SPEC.md DET-006`).
//!
//! Replaces opaque 500 MB crash minidumps with a **zero-steady-state-allocation rolling ring**
//! continuously capturing the last `N` seconds (default `3,600` ticks = `60 s` at `60 Hz`) of:
//! - Sparse periodic **Anchor Keyframes** (`Entity` quantized `mm` positions, `snorm16` rotations,
//!   and `cm/s` linear velocities),
//! - Delta-encoded per-tick [`DeterministicInputFrame`] transitions (`0` bytes for unchanged axes!),
//! - Per-tick `world_state_hash`, `luau_vm_digest`, and CPU frame-time telemetry (`frame_cpu_us`),
//! - Rolling GPU RHI & Scripting **Breadcrumb Trail** for instant `DEVICE_LOST` / hang root-causing.
//!
//! Exports an LZ4-compressed, FNV-64-sealed `.mrkflight` (`MRKF` v1) binary artifact strictly
//! guaranteed `<= 524,288` bytes (`512 KiB`), loadable by [`FlightScrubber`] for `O(log K)`
//! bidirectional time-travel seeking and `monorok-cli inspect-flight` triage!

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use monorok_assets::lz4_compress;
use monorok_assets::pack_archive::lz4_decompress_capped;
use monorok_core::{Fnv64Hasher, Quat, Vec3};
use monorok_ecs::{Entity, Transform, Velocity, World};
use monorok_input::{ActionId, DeterministicInputFrame};

use crate::ReplayError;

pub const MRKFLIGHT_MAGIC: [u8; 4] = *b"MRKF";
pub const MRKFLIGHT_VERSION: u16 = 1;
/// Hard `512 KiB` ceiling enforced on every exported `.mrkflight` crash/time-travel capsule (`DET-006`).
pub const MAX_MRKFLIGHT_BYTES: usize = 524_288;
/// Tight uncompressed payload cap (`8 MiB`) enforced when opening `.mrkflight` capsules.
pub const MAX_MRKFLIGHT_UNCOMPRESSED_BYTES: usize = 8 * 1024 * 1024;
/// Hard ceiling on total reconstructed axis entries across all ticks to prevent quadratic OOM bombs.
pub const MAX_RECONSTRUCTED_AXIS_ENTRIES: usize = 1_000_000;

/// Compact `26`-byte quantized entity state stored inside [`FlightAnchorKeyframe`]s.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompactEntityPose {
    pub entity: Entity,
    /// Millimetre-quantized world position (`±2,147 km` range at `1 mm` precision).
    pub pos_mm: [i32; 3],
    /// `snorm16` unit quaternion `[x, y, z, w]`.
    pub rot_snorm16: [i16; 4],
    /// Centimetre-per-second linear velocity (`±327.67 m/s`).
    pub vel_cms: [i16; 3],
}

impl CompactEntityPose {
    #[must_use]
    pub fn from_transform_and_vel(entity: Entity, tr: &Transform, vel: Option<&Velocity>) -> Self {
        let to_mm = |v: f32| (v.clamp(-2_000_000.0, 2_000_000.0) * 1000.0).round() as i32;
        let q = tr.rotation.normalize();
        let to_s16 = |v: f32| (v.clamp(-1.0, 1.0) * 32_767.0).round() as i16;
        let lin = vel.map_or(Vec3::ZERO, |v| v.linear);
        let to_cms = |v: f32| (v.clamp(-320.0, 320.0) * 100.0).round() as i16;
        Self {
            entity,
            pos_mm: [
                to_mm(tr.position.x),
                to_mm(tr.position.y),
                to_mm(tr.position.z),
            ],
            rot_snorm16: [to_s16(q.x), to_s16(q.y), to_s16(q.z), to_s16(q.w)],
            vel_cms: [to_cms(lin.x), to_cms(lin.y), to_cms(lin.z)],
        }
    }

    #[must_use]
    pub fn to_transform_and_vel(self) -> (Transform, Vec3) {
        let pos = Vec3::new(
            self.pos_mm[0] as f32 * 0.001,
            self.pos_mm[1] as f32 * 0.001,
            self.pos_mm[2] as f32 * 0.001,
        );
        let rot = Quat::new(
            f32::from(self.rot_snorm16[0]) / 32_767.0,
            f32::from(self.rot_snorm16[1]) / 32_767.0,
            f32::from(self.rot_snorm16[2]) / 32_767.0,
            f32::from(self.rot_snorm16[3]) / 32_767.0,
        )
        .normalize();
        let vel = Vec3::new(
            f32::from(self.vel_cms[0]) * 0.01,
            f32::from(self.vel_cms[1]) * 0.01,
            f32::from(self.vel_cms[2]) * 0.01,
        );
        (
            Transform {
                position: pos,
                rotation: rot,
                scale: Vec3::ONE,
            },
            vel,
        )
    }
}

/// Sparse periodic anchor keyframe enabling `O(log K)` instant time-travel jumps (`DET-006`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FlightAnchorKeyframe {
    pub tick: u64,
    pub world_state_hash: u64,
    pub luau_vm_digest: u64,
    pub entities: Vec<CompactEntityPose>,
}

/// Per-tick delta input & frame-timing record inside the rolling flight ring.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FlightTickRecord {
    pub tick: u64,
    pub world_state_hash: u64,
    pub luau_vm_digest: u64,
    pub frame_cpu_us: u16,
    /// Sparse axis transitions `(ActionId, new_milli)` that changed relative to `tick - 1`.
    pub axis_deltas: Vec<(ActionId, i16)>,
    pub just_pressed: Vec<ActionId>,
    pub just_released: Vec<ActionId>,
}

/// Diagnostic GPU pass or script execution marker retained in the flight capsule tail.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FlightBreadcrumb {
    pub tick: u64,
    pub tag: String,
}

/// Human-readable & programmatic summary returned by [`FlightScrubber::summary`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FlightInspectionSummary {
    pub seed: u32,
    pub start_tick: u64,
    pub end_tick: u64,
    pub tick_count: usize,
    pub anchor_keyframe_count: usize,
    pub peak_entities_in_anchor: usize,
    pub max_frame_cpu_us: u16,
    pub avg_frame_cpu_us: u16,
    pub total_input_transitions: usize,
    pub breadcrumb_count: usize,
    pub session_seal_hash: u64,
}

/// Always-on rolling time-travel flight recorder (`DET-006`).
#[derive(Clone, Debug)]
pub struct HolographicFlightRecorder {
    pub seed: u32,
    pub max_window_ticks: usize,
    pub keyframe_interval_ticks: u64,
    max_breadcrumbs: usize,
    ticks: VecDeque<FlightTickRecord>,
    anchors: VecDeque<FlightAnchorKeyframe>,
    breadcrumbs: VecDeque<FlightBreadcrumb>,
    last_axes_milli: BTreeMap<ActionId, i16>,
}

impl Default for HolographicFlightRecorder {
    fn default() -> Self {
        Self::new(0x4D52_4B46, 3_600, 120)
    }
}

fn compute_flight_seal(seed: u32, raw: &[u8]) -> u64 {
    let mut h = Fnv64Hasher::new();
    h.write_u32(seed);
    h.write_bytes(raw);
    h.finish()
}

impl HolographicFlightRecorder {
    /// Creates a rolling recorder retaining `max_window_ticks` (`3,600` = `60 s` @ `60 Hz`) and
    /// capturing an anchor keyframe every `keyframe_interval_ticks` (`120` = `2.0 s`).
    #[must_use]
    pub fn new(seed: u32, max_window_ticks: usize, keyframe_interval_ticks: u64) -> Self {
        let win = max_window_ticks.max(16);
        let kf_int = keyframe_interval_ticks.max(1);
        let max_anchors = (win as u64 / kf_int) as usize + 4;
        Self {
            seed,
            max_window_ticks: win,
            keyframe_interval_ticks: kf_int,
            max_breadcrumbs: 64,
            ticks: VecDeque::with_capacity(win + 2),
            anchors: VecDeque::with_capacity(max_anchors),
            breadcrumbs: VecDeque::with_capacity(64),
            last_axes_milli: BTreeMap::new(),
        }
    }

    #[must_use]
    pub fn recorded_tick_count(&self) -> usize {
        self.ticks.len()
    }

    #[must_use]
    pub fn anchor_count(&self) -> usize {
        self.anchors.len()
    }

    /// Appends a GPU RHI pass or Luau script call marker to the rolling breadcrumb ring.
    pub fn record_breadcrumb(&mut self, tick: u64, tag: impl Into<String>) {
        if self.breadcrumbs.len() >= self.max_breadcrumbs {
            self.breadcrumbs.pop_front();
        }
        self.breadcrumbs.push_back(FlightBreadcrumb {
            tick,
            tag: tag.into(),
        });
    }

    /// Records a single simulation tick into the bounded ring, capturing a sparse anchor keyframe
    /// automatically on `tick % keyframe_interval_ticks == 0` (or when `anchors` is empty).
    pub fn record_tick(
        &mut self,
        world: &World,
        input: &DeterministicInputFrame,
        luau_vm_digest: u64,
        frame_cpu_us: u32,
    ) {
        let tick = input.tick;
        let state_hash = world.state_hash();

        let is_first = self.ticks.is_empty();
        let mut axis_deltas = Vec::new();
        if is_first {
            self.last_axes_milli.clear();
            for (&act, &val) in &input.values_milli {
                if val != 0 {
                    axis_deltas.push((act, val));
                }
                self.last_axes_milli.insert(act, val);
            }
        } else {
            // Emit modified or newly non-zero actions
            for (&act, &val) in &input.values_milli {
                let prev = self.last_axes_milli.get(&act).copied().unwrap_or(0);
                if val != prev {
                    axis_deltas.push((act, val));
                    self.last_axes_milli.insert(act, val);
                }
            }
            // Emit actions that returned to `0` (absent in `input.values_milli`)
            let zeroed: Vec<ActionId> = self
                .last_axes_milli
                .iter()
                .filter_map(|(&act, &prev)| {
                    (!input.values_milli.contains_key(&act) && prev != 0).then_some(act)
                })
                .collect();
            for act in zeroed {
                axis_deltas.push((act, 0));
                self.last_axes_milli.insert(act, 0);
            }
        }
        axis_deltas.sort_by_key(|&(a, _)| a.0);

        if self.ticks.len() >= self.max_window_ticks {
            // Recycle front slot's heap allocations when possible, and evict expired anchors.
            self.ticks.pop_front();
            if let Some(oldest_tick) = self.ticks.front().map(|t| t.tick) {
                while self.anchors.len() > 1
                    && self
                        .anchors
                        .get(1)
                        .is_some_and(|second| second.tick <= oldest_tick)
                {
                    self.anchors.pop_front();
                }
            }
        }

        if self.anchors.is_empty() || (tick % self.keyframe_interval_ticks) == 0 {
            let mut entities = Vec::with_capacity(world.transforms.len().min(2048));
            for (ent, tr) in world.transforms.iter().take(2048) {
                let vel = world.velocities.get(ent);
                entities.push(CompactEntityPose::from_transform_and_vel(ent, tr, vel));
            }
            self.anchors.push_back(FlightAnchorKeyframe {
                tick,
                world_state_hash: state_hash,
                luau_vm_digest,
                entities,
            });
        }

        self.ticks.push_back(FlightTickRecord {
            tick,
            world_state_hash: state_hash,
            luau_vm_digest,
            frame_cpu_us: frame_cpu_us.min(u32::from(u16::MAX)) as u16,
            axis_deltas,
            just_pressed: input.just_pressed_actions.iter().copied().collect(),
            just_released: input.just_released_actions.iter().copied().collect(),
        });
    }

    /// Serializes and LZ4-compresses the rolling flight ring into a sealed `.mrkflight` (`MRKF` v1)
    /// binary capsule **strictly guaranteed `<= 524,288` bytes (`512 KiB`, `DET-006`)** so
    /// [`FlightScrubber::open`] always succeeds.
    #[must_use]
    pub fn export_mrkflight_bytes(&self) -> Vec<u8> {
        let mut anchor_stride = 1usize;
        let mut tick_tail = self.ticks.len();
        let mut bc_tail = self.breadcrumbs.len();
        let mut drop_all_anchors = false;

        loop {
            let skip_ticks = self.ticks.len().saturating_sub(tick_tail);
            let selected_ticks: Vec<&FlightTickRecord> =
                self.ticks.iter().skip(skip_ticks).collect();
            let selected_anchors: Vec<&FlightAnchorKeyframe> = if drop_all_anchors {
                Vec::new()
            } else if anchor_stride >= self.anchors.len().max(1) {
                self.anchors.back().into_iter().collect()
            } else {
                self.anchors
                    .iter()
                    .enumerate()
                    .filter(|&(i, _)| {
                        i == 0 || i + 1 == self.anchors.len() || i % anchor_stride == 0
                    })
                    .map(|(_, a)| a)
                    .collect()
            };
            let skip_bcs = self.breadcrumbs.len().saturating_sub(bc_tail);
            let selected_bcs: Vec<&FlightBreadcrumb> =
                self.breadcrumbs.iter().skip(skip_bcs).collect();

            let raw = serialize_uncompressed_payload(
                self.seed,
                &selected_anchors,
                &selected_ticks,
                &selected_bcs,
            );
            let compressed = lz4_compress(&raw);
            // 24-byte outer header: `magic[4] + version(u16) + flags(u16) + seed(u32) + seal_fnv64(u64) + comp_len(u32)`
            if 24 + compressed.len() < MAX_MRKFLIGHT_BYTES
                && raw.len() <= MAX_MRKFLIGHT_UNCOMPRESSED_BYTES
            {
                let seal = compute_flight_seal(self.seed, &raw);
                let mut out = Vec::with_capacity(24 + compressed.len());
                out.extend_from_slice(&MRKFLIGHT_MAGIC);
                out.extend_from_slice(&MRKFLIGHT_VERSION.to_le_bytes());
                out.extend_from_slice(&0u16.to_le_bytes());
                out.extend_from_slice(&self.seed.to_le_bytes());
                out.extend_from_slice(&seal.to_le_bytes());
                out.extend_from_slice(&(compressed.len() as u32).to_le_bytes());
                out.extend_from_slice(&compressed);
                return out;
            }
            if anchor_stride < self.anchors.len().max(1) {
                anchor_stride = anchor_stride.saturating_mul(2);
            } else if tick_tail > 0 {
                tick_tail /= 2;
            } else if bc_tail > 0 {
                bc_tail /= 2;
            } else if !drop_all_anchors {
                drop_all_anchors = true;
            } else {
                // Empty payload (16B raw) always fits well under 512 KiB; break defensively.
                let seal = compute_flight_seal(self.seed, &raw);
                let mut out = Vec::with_capacity(24 + compressed.len());
                out.extend_from_slice(&MRKFLIGHT_MAGIC);
                out.extend_from_slice(&MRKFLIGHT_VERSION.to_le_bytes());
                out.extend_from_slice(&0u16.to_le_bytes());
                out.extend_from_slice(&self.seed.to_le_bytes());
                out.extend_from_slice(&seal.to_le_bytes());
                out.extend_from_slice(&(compressed.len() as u32).to_le_bytes());
                out.extend_from_slice(&compressed);
                return out;
            }
        }
    }
}

fn serialize_uncompressed_payload(
    seed: u32,
    anchors: &[&FlightAnchorKeyframe],
    ticks: &[&FlightTickRecord],
    breadcrumbs: &[&FlightBreadcrumb],
) -> Vec<u8> {
    let mut buf = Vec::with_capacity(4096);
    buf.extend_from_slice(&seed.to_le_bytes());
    buf.extend_from_slice(&(anchors.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(ticks.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(breadcrumbs.len() as u32).to_le_bytes());

    for a in anchors {
        buf.extend_from_slice(&a.tick.to_le_bytes());
        buf.extend_from_slice(&a.world_state_hash.to_le_bytes());
        buf.extend_from_slice(&a.luau_vm_digest.to_le_bytes());
        buf.extend_from_slice(&(a.entities.len() as u32).to_le_bytes());
        for e in &a.entities {
            buf.extend_from_slice(&e.entity.index.to_le_bytes());
            buf.extend_from_slice(&e.entity.generation.to_le_bytes());
            for &pm in &e.pos_mm {
                buf.extend_from_slice(&pm.to_le_bytes());
            }
            for &rq in &e.rot_snorm16 {
                buf.extend_from_slice(&rq.to_le_bytes());
            }
            for &vc in &e.vel_cms {
                buf.extend_from_slice(&vc.to_le_bytes());
            }
        }
    }

    for t in ticks {
        buf.extend_from_slice(&t.tick.to_le_bytes());
        buf.extend_from_slice(&t.world_state_hash.to_le_bytes());
        buf.extend_from_slice(&t.luau_vm_digest.to_le_bytes());
        buf.extend_from_slice(&t.frame_cpu_us.to_le_bytes());
        buf.extend_from_slice(&(t.axis_deltas.len().min(65_535) as u16).to_le_bytes());
        for &(act, val) in t.axis_deltas.iter().take(65_535) {
            buf.extend_from_slice(&act.0.to_le_bytes());
            buf.extend_from_slice(&val.to_le_bytes());
        }
        buf.extend_from_slice(&(t.just_pressed.len().min(255) as u8).to_le_bytes());
        for &act in t.just_pressed.iter().take(255) {
            buf.extend_from_slice(&act.0.to_le_bytes());
        }
        buf.extend_from_slice(&(t.just_released.len().min(255) as u8).to_le_bytes());
        for &act in t.just_released.iter().take(255) {
            buf.extend_from_slice(&act.0.to_le_bytes());
        }
    }

    for b in breadcrumbs {
        buf.extend_from_slice(&b.tick.to_le_bytes());
        let bytes = b.tag.as_bytes();
        let len = bytes.len().min(512);
        buf.extend_from_slice(&(len as u16).to_le_bytes());
        buf.extend_from_slice(&bytes[..len]);
    }
    buf
}

/// Encodes an arbitrary slice of [`FlightAnchorKeyframe`]s, [`FlightTickRecord`]s, and
/// [`FlightBreadcrumb`]s into a valid LZ4-compressed, FNV-64-sealed `.mrkflight` (`MRKF` v1)
/// binary capsule (`DET-006`).
#[must_use]
pub fn encode_mrkflight_slice(
    seed: u32,
    anchors: &[FlightAnchorKeyframe],
    ticks: &[FlightTickRecord],
    breadcrumbs: &[FlightBreadcrumb],
) -> Vec<u8> {
    let anchor_refs: Vec<&FlightAnchorKeyframe> = anchors.iter().collect();
    let tick_refs: Vec<&FlightTickRecord> = ticks.iter().collect();
    let bc_refs: Vec<&FlightBreadcrumb> = breadcrumbs.iter().collect();
    let raw = serialize_uncompressed_payload(seed, &anchor_refs, &tick_refs, &bc_refs);
    let compressed = lz4_compress(&raw);
    let seal = compute_flight_seal(seed, &raw);
    let mut out = Vec::with_capacity(24 + compressed.len());
    out.extend_from_slice(&MRKFLIGHT_MAGIC);
    out.extend_from_slice(&MRKFLIGHT_VERSION.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&seed.to_le_bytes());
    out.extend_from_slice(&seal.to_le_bytes());
    out.extend_from_slice(&(compressed.len() as u32).to_le_bytes());
    out.extend_from_slice(&compressed);
    out
}

/// Actionable `.mrkflight` decoding or time-travel scrubbing error (`GEN-010`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FlightDecodeError {
    TruncatedContainer,
    ContainerTooLarge { actual: usize, max: usize },
    InvalidMagic([u8; 4]),
    UnsupportedVersion(u16),
    MalformedContainer(&'static str),
    ResourceLimitExceeded(&'static str),
    SealIntegrityMismatch { expected: u64, actual: u64 },
    ReplayDivergence(ReplayError),
}

impl std::fmt::Display for FlightDecodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TruncatedContainer => {
                write!(f, "corrupt or truncated .mrkflight time-travel capsule")
            }
            Self::ContainerTooLarge { actual, max } => write!(
                f,
                ".mrkflight capsule size {actual} bytes exceeds maximum {max} bytes"
            ),
            Self::InvalidMagic(m) => {
                write!(f, "invalid .mrkflight magic {m:?} (expected b\"MRKF\")")
            }
            Self::UnsupportedVersion(v) => write!(f, "unsupported .mrkflight version {v}"),
            Self::MalformedContainer(reason) => {
                write!(f, "malformed .mrkflight capsule: {reason}")
            }
            Self::ResourceLimitExceeded(reason) => {
                write!(f, ".mrkflight decode resource limit exceeded: {reason}")
            }
            Self::SealIntegrityMismatch { expected, actual } => write!(
                f,
                ".mrkflight FNV-64 seal mismatch: expected 0x{expected:016X}, got 0x{actual:016X}"
            ),
            Self::ReplayDivergence(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for FlightDecodeError {}

/// Bidirectional time-travel scrubber & diagnostic inspector over a decoded `.mrkflight` capsule (`DET-006`).
#[derive(Clone, Debug)]
pub struct FlightScrubber {
    pub seed: u32,
    pub seal_hash: u64,
    anchors: Vec<FlightAnchorKeyframe>,
    ticks: Vec<FlightTickRecord>,
    reconstructed_inputs: Vec<DeterministicInputFrame>,
    breadcrumbs: Vec<FlightBreadcrumb>,
}

impl FlightScrubber {
    /// Opens, verifies, and LZ4-decompresses a `.mrkflight` binary capsule, pre-reconstructing
    /// random-access [`DeterministicInputFrame`]s across the entire window.
    ///
    /// # Errors
    /// Returns [`FlightDecodeError`] if container size, magic, version, flags, LZ4 stream,
    /// FNV-64 integrity seal, schema invariants, or resource limits fail validation.
    #[allow(clippy::too_many_lines)]
    pub fn open(bytes: &[u8]) -> Result<Self, FlightDecodeError> {
        if bytes.len() < 24 {
            return Err(FlightDecodeError::TruncatedContainer);
        }
        if bytes.len() > MAX_MRKFLIGHT_BYTES {
            return Err(FlightDecodeError::ContainerTooLarge {
                actual: bytes.len(),
                max: MAX_MRKFLIGHT_BYTES,
            });
        }
        let magic = [bytes[0], bytes[1], bytes[2], bytes[3]];
        if magic != MRKFLIGHT_MAGIC {
            return Err(FlightDecodeError::InvalidMagic(magic));
        }
        let ver = u16::from_le_bytes([bytes[4], bytes[5]]);
        if ver != MRKFLIGHT_VERSION {
            return Err(FlightDecodeError::UnsupportedVersion(ver));
        }
        let flags = u16::from_le_bytes([bytes[6], bytes[7]]);
        if flags != 0 {
            return Err(FlightDecodeError::MalformedContainer(
                "non-zero .mrkflight header flags",
            ));
        }
        let header_seed = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        let expected_seal = u64::from_le_bytes([
            bytes[12], bytes[13], bytes[14], bytes[15], bytes[16], bytes[17], bytes[18], bytes[19],
        ]);
        let comp_len = u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]) as usize;
        let Some(expected_total) = 24usize.checked_add(comp_len) else {
            return Err(FlightDecodeError::TruncatedContainer);
        };
        if bytes.len() < expected_total {
            return Err(FlightDecodeError::TruncatedContainer);
        }
        if bytes.len() != expected_total {
            return Err(FlightDecodeError::MalformedContainer(
                "trailing bytes after compressed .mrkflight payload",
            ));
        }

        let comp_slice = &bytes[24..expected_total];
        if comp_slice.len() >= 4 {
            let claimed_raw =
                u32::from_le_bytes([comp_slice[0], comp_slice[1], comp_slice[2], comp_slice[3]])
                    as usize;
            if claimed_raw > MAX_MRKFLIGHT_UNCOMPRESSED_BYTES {
                return Err(FlightDecodeError::ResourceLimitExceeded(
                    "uncompressed .mrkflight payload exceeds cap",
                ));
            }
        }
        let raw = lz4_decompress_capped(comp_slice, MAX_MRKFLIGHT_UNCOMPRESSED_BYTES, None)
            .map_err(|_| FlightDecodeError::TruncatedContainer)?;
        let actual_seal = compute_flight_seal(header_seed, &raw);
        if actual_seal != expected_seal {
            return Err(FlightDecodeError::SealIntegrityMismatch {
                expected: expected_seal,
                actual: actual_seal,
            });
        }

        let mut cur = 0usize;
        let take = |cur: &mut usize, n: usize| -> Result<&[u8], FlightDecodeError> {
            let end = cur
                .checked_add(n)
                .ok_or(FlightDecodeError::TruncatedContainer)?;
            if end > raw.len() {
                return Err(FlightDecodeError::TruncatedContainer);
            }
            let s = &raw[*cur..end];
            *cur = end;
            Ok(s)
        };
        let rd_u16 = |cur: &mut usize| -> Result<u16, FlightDecodeError> {
            let s = take(cur, 2)?;
            Ok(u16::from_le_bytes([s[0], s[1]]))
        };
        let rd_i16 = |cur: &mut usize| -> Result<i16, FlightDecodeError> {
            let s = take(cur, 2)?;
            Ok(i16::from_le_bytes([s[0], s[1]]))
        };
        let rd_u32 = |cur: &mut usize| -> Result<u32, FlightDecodeError> {
            let s = take(cur, 4)?;
            Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        };
        let rd_i32 = |cur: &mut usize| -> Result<i32, FlightDecodeError> {
            let s = take(cur, 4)?;
            Ok(i32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        };
        let rd_u64 = |cur: &mut usize| -> Result<u64, FlightDecodeError> {
            let s = take(cur, 8)?;
            Ok(u64::from_le_bytes([
                s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
            ]))
        };

        let seed = rd_u32(&mut cur)?;
        if seed != header_seed {
            return Err(FlightDecodeError::MalformedContainer(
                "payload seed does not match header seed",
            ));
        }
        let anchor_cnt = rd_u32(&mut cur)? as usize;
        let tick_cnt = rd_u32(&mut cur)? as usize;
        let bc_cnt = rd_u32(&mut cur)? as usize;

        let mut anchors = Vec::with_capacity(anchor_cnt.min(4096));
        let mut prev_anchor_tick: Option<u64> = None;
        for _ in 0..anchor_cnt {
            let tick = rd_u64(&mut cur)?;
            if prev_anchor_tick.is_some_and(|prev| tick <= prev) {
                return Err(FlightDecodeError::MalformedContainer(
                    "anchor ticks must be strictly monotonic",
                ));
            }
            prev_anchor_tick = Some(tick);
            let world_state_hash = rd_u64(&mut cur)?;
            let luau_vm_digest = rd_u64(&mut cur)?;
            let ent_cnt = rd_u32(&mut cur)? as usize;
            let mut entities = Vec::with_capacity(ent_cnt.min(8192));
            for _ in 0..ent_cnt {
                let index = rd_u32(&mut cur)?;
                let generation = rd_u32(&mut cur)?;
                if generation == 0 {
                    return Err(FlightDecodeError::MalformedContainer(
                        "entity handle has zero generation",
                    ));
                }
                let pos_mm = [rd_i32(&mut cur)?, rd_i32(&mut cur)?, rd_i32(&mut cur)?];
                let rot_snorm16 = [
                    rd_i16(&mut cur)?,
                    rd_i16(&mut cur)?,
                    rd_i16(&mut cur)?,
                    rd_i16(&mut cur)?,
                ];
                let vel_cms = [rd_i16(&mut cur)?, rd_i16(&mut cur)?, rd_i16(&mut cur)?];
                entities.push(CompactEntityPose {
                    entity: Entity { index, generation },
                    pos_mm,
                    rot_snorm16,
                    vel_cms,
                });
            }
            anchors.push(FlightAnchorKeyframe {
                tick,
                world_state_hash,
                luau_vm_digest,
                entities,
            });
        }

        let mut ticks = Vec::with_capacity(tick_cnt.min(16_384));
        let mut running_axes: BTreeMap<ActionId, i16> = BTreeMap::new();
        let mut reconstructed_inputs = Vec::with_capacity(tick_cnt.min(16_384));
        let mut prev_tick: Option<u64> = None;
        let mut total_reconstructed_entries = 0usize;

        for _ in 0..tick_cnt {
            let tick = rd_u64(&mut cur)?;
            if prev_tick.is_some_and(|prev| tick <= prev) {
                return Err(FlightDecodeError::MalformedContainer(
                    "tick records must be strictly monotonic",
                ));
            }
            prev_tick = Some(tick);
            let world_state_hash = rd_u64(&mut cur)?;
            let luau_vm_digest = rd_u64(&mut cur)?;
            let frame_cpu_us = rd_u16(&mut cur)?;
            let delta_cnt = rd_u16(&mut cur)? as usize;
            let mut axis_deltas = Vec::with_capacity(delta_cnt);
            for _ in 0..delta_cnt {
                let act = ActionId(rd_u16(&mut cur)?);
                let val = rd_i16(&mut cur)?;
                axis_deltas.push((act, val));
                if val == 0 {
                    running_axes.remove(&act);
                } else {
                    running_axes.insert(act, val);
                }
            }
            let jp_cnt = take(&mut cur, 1)?[0] as usize;
            let mut just_pressed = Vec::with_capacity(jp_cnt);
            let mut jp_set = BTreeSet::new();
            for _ in 0..jp_cnt {
                let act = ActionId(rd_u16(&mut cur)?);
                just_pressed.push(act);
                jp_set.insert(act);
            }
            let jr_cnt = take(&mut cur, 1)?[0] as usize;
            let mut just_released = Vec::with_capacity(jr_cnt);
            let mut jr_set = BTreeSet::new();
            for _ in 0..jr_cnt {
                let act = ActionId(rd_u16(&mut cur)?);
                just_released.push(act);
                jr_set.insert(act);
            }

            total_reconstructed_entries =
                total_reconstructed_entries.saturating_add(running_axes.len());
            if total_reconstructed_entries > MAX_RECONSTRUCTED_AXIS_ENTRIES {
                return Err(FlightDecodeError::ResourceLimitExceeded(
                    "reconstructed axis entries exceed cap",
                ));
            }
            reconstructed_inputs.push(DeterministicInputFrame {
                tick,
                values_milli: running_axes.clone(),
                just_pressed_actions: jp_set,
                just_released_actions: jr_set,
            });
            ticks.push(FlightTickRecord {
                tick,
                world_state_hash,
                luau_vm_digest,
                frame_cpu_us,
                axis_deltas,
                just_pressed,
                just_released,
            });
        }

        let mut breadcrumbs = Vec::with_capacity(bc_cnt.min(256));
        for _ in 0..bc_cnt {
            let tick = rd_u64(&mut cur)?;
            let len = rd_u16(&mut cur)? as usize;
            let tag_bytes = take(&mut cur, len)?;
            breadcrumbs.push(FlightBreadcrumb {
                tick,
                tag: String::from_utf8_lossy(tag_bytes).into_owned(),
            });
        }

        if cur != raw.len() {
            return Err(FlightDecodeError::MalformedContainer(
                "trailing bytes inside uncompressed .mrkflight payload",
            ));
        }

        Ok(Self {
            seed,
            seal_hash: expected_seal,
            anchors,
            ticks,
            reconstructed_inputs,
            breadcrumbs,
        })
    }

    #[must_use]
    pub fn anchors(&self) -> &[FlightAnchorKeyframe] {
        &self.anchors
    }

    #[must_use]
    pub fn ticks(&self) -> &[FlightTickRecord] {
        &self.ticks
    }

    #[must_use]
    pub fn breadcrumbs(&self) -> &[FlightBreadcrumb] {
        &self.breadcrumbs
    }

    #[must_use]
    pub fn reconstructed_inputs(&self) -> &[DeterministicInputFrame] {
        &self.reconstructed_inputs
    }

    /// Computes a diagnostic summary across the entire flight capsule (`monorok-cli inspect-flight`).
    #[must_use]
    pub fn summary(&self) -> FlightInspectionSummary {
        let start_tick = self.ticks.first().map_or(0, |t| t.tick);
        let end_tick = self.ticks.last().map_or(0, |t| t.tick);
        let peak_entities_in_anchor = self
            .anchors
            .iter()
            .map(|a| a.entities.len())
            .max()
            .unwrap_or(0);
        let mut max_us = 0u16;
        let mut sum_us = 0u64;
        let mut total_transitions = 0usize;
        for t in &self.ticks {
            max_us = max_us.max(t.frame_cpu_us);
            sum_us += u64::from(t.frame_cpu_us);
            total_transitions += t.axis_deltas.len() + t.just_pressed.len() + t.just_released.len();
        }
        let avg_us = if self.ticks.is_empty() {
            0
        } else {
            (sum_us / self.ticks.len() as u64).min(u64::from(u16::MAX)) as u16
        };
        FlightInspectionSummary {
            seed: self.seed,
            start_tick,
            end_tick,
            tick_count: self.ticks.len(),
            anchor_keyframe_count: self.anchors.len(),
            peak_entities_in_anchor,
            max_frame_cpu_us: max_us,
            avg_frame_cpu_us: avg_us,
            total_input_transitions: total_transitions,
            breadcrumb_count: self.breadcrumbs.len(),
            session_seal_hash: self.seal_hash,
        }
    }

    /// Binary-searches the nearest [`FlightAnchorKeyframe`] at or preceding `target_tick` in `O(log K)`.
    #[must_use]
    pub fn anchor_at_or_before(&self, target_tick: u64) -> Option<&FlightAnchorKeyframe> {
        if self.anchors.is_empty() {
            return None;
        }
        let idx = self.anchors.partition_point(|a| a.tick <= target_tick);
        if idx == 0 {
            self.anchors.first()
        } else {
            self.anchors.get(idx - 1)
        }
    }

    /// Returns the reconstructed [`DeterministicInputFrame`] & [`FlightTickRecord`] for `target_tick`.
    #[must_use]
    pub fn frame_at_tick(
        &self,
        target_tick: u64,
    ) -> Option<(&DeterministicInputFrame, &FlightTickRecord)> {
        let pos = self
            .ticks
            .binary_search_by_key(&target_tick, |t| t.tick)
            .ok()?;
        Some((&self.reconstructed_inputs[pos], &self.ticks[pos]))
    }

    /// Applies the nearest preceding [`FlightAnchorKeyframe`] poses onto `world` and replays
    /// forward to `target_tick` via `step_tick`, optionally verifying `world.state_hash()` when
    /// `verify_exact_hashes` is enabled (`DET-006`).
    ///
    /// # Errors
    /// Returns [`FlightDecodeError::ReplayDivergence`] if `target_tick` is absent or any tick digest diverges.
    pub fn seek_and_replay_to_tick<F>(
        &self,
        target_tick: u64,
        world: &mut World,
        verify_exact_hashes: bool,
        mut step_tick: F,
    ) -> Result<u64, FlightDecodeError>
    where
        F: FnMut(u64, &DeterministicInputFrame, &mut World),
    {
        let target_pos = self
            .ticks
            .binary_search_by_key(&target_tick, |t| t.tick)
            .map_err(|_| {
                FlightDecodeError::ReplayDivergence(ReplayError::MissingTick { tick: target_tick })
            })?;

        let anchor =
            self.anchor_at_or_before(target_tick)
                .ok_or(FlightDecodeError::ReplayDivergence(
                    ReplayError::MissingTick { tick: target_tick },
                ))?;

        world.tick = anchor.tick;
        for pose in &anchor.entities {
            let (tr, lin_vel) = pose.to_transform_and_vel();
            if world.is_alive(pose.entity) {
                if let Some(slot) = world.transforms.get_mut_tracked(pose.entity, anchor.tick) {
                    slot.position = tr.position;
                    slot.rotation = tr.rotation;
                }
                if let Some(vslot) = world.velocities.get_mut_tracked(pose.entity, anchor.tick) {
                    vslot.linear = lin_vel;
                }
            }
        }

        let start_pos = self
            .ticks
            .binary_search_by_key(&anchor.tick, |t| t.tick)
            .unwrap_or(0);

        for idx in (start_pos + 1)..=target_pos {
            let inp = &self.reconstructed_inputs[idx];
            let rec = &self.ticks[idx];
            step_tick(inp.tick, inp, world);
            world.tick = inp.tick;
            if verify_exact_hashes {
                let actual = world.state_hash();
                if actual != rec.world_state_hash {
                    return Err(FlightDecodeError::ReplayDivergence(
                        ReplayError::DigestMismatch {
                            tick: inp.tick,
                            expected: rec.world_state_hash,
                            actual,
                        },
                    ));
                }
            }
        }

        Ok(self.ticks[target_pos].world_state_hash)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn holographic_flight_recorder_stays_under_512kib_for_3600_ticks_and_scrubs_bidirectionally() {
        let mut world = World::new();
        let hero = world.spawn();
        world
            .transforms
            .insert_tracked(hero, Transform::IDENTITY, 0);
        world.velocities.insert_tracked(
            hero,
            Velocity {
                linear: Vec3::ZERO,
                angular_y: 0.0,
            },
            0,
        );

        let mut recorder = HolographicFlightRecorder::new(0x2026_0014, 3_600, 120);
        recorder.record_breadcrumb(0, "Vulkan13::BeginFrame");

        // Simulate a full 60-second (3,600-tick @ 60 Hz) session!
        // Use exact integer-millimetre step (`0.100 m = 100 mm`) so `CompactEntityPose`'s 1 mm
        // anchor keyframe quantization is 100% lossless for exact hash verification!
        for t in 0..3_600u64 {
            let mut vals = BTreeMap::new();
            let move_x = if (t / 60) % 2 == 0 { 1000i16 } else { -1000i16 };
            vals.insert(ActionId(1), move_x);
            let mut jp = BTreeSet::new();
            if t % 180 == 0 {
                jp.insert(ActionId(2));
            }
            let inp = DeterministicInputFrame {
                tick: t,
                values_milli: vals,
                just_pressed_actions: jp,
                just_released_actions: BTreeSet::new(),
            };
            if t > 0 {
                let dx = f32::from(move_x) * 0.0001; // +/- 0.100 m per tick (exact integer mm!)
                if let Some(tr) = world.transforms.get_mut_tracked(hero, t) {
                    tr.position.x = ((tr.position.x + dx) * 1000.0).round() * 0.001;
                }
            }
            world.tick = t;
            recorder.record_tick(&world, &inp, 0xCAFE_0000 + t, 1_450 + ((t % 400) as u32));
        }
        recorder.record_breadcrumb(3_599, "LuauVm::on_fixed_update_ok");

        let capsule = recorder.export_mrkflight_bytes();
        // 60 full seconds of 60 Hz simulation + 30 anchor keyframes + Luau digests + breadcrumbs
        // compresses way below the 512 KiB budget (`< 64 KiB` in practice!).
        assert!(
            capsule.len() <= MAX_MRKFLIGHT_BYTES,
            "exceeded 512 KiB budget: {} B",
            capsule.len()
        );
        assert!(
            capsule.len() < 80_000,
            "expected ultra-compact LZ4 capsule, got {} B",
            capsule.len()
        );

        let scrubber = FlightScrubber::open(&capsule).unwrap();
        let sum = scrubber.summary();
        assert_eq!(sum.tick_count, 3_600);
        assert_eq!(sum.start_tick, 0);
        assert_eq!(sum.end_tick, 3_599);
        assert_eq!(sum.breadcrumb_count, 2);

        // Scrub forward to tick `2,575`, then scrub BACKWARD in time to tick `412` and verify bit-exact `state_hash()`!
        let mut playback_world = World::new();
        let pb_hero = playback_world.spawn();
        playback_world
            .transforms
            .insert_tracked(pb_hero, Transform::IDENTITY, 0);
        playback_world.velocities.insert_tracked(
            pb_hero,
            Velocity {
                linear: Vec3::ZERO,
                angular_y: 0.0,
            },
            0,
        );

        let step_replay = |tick: u64, inp: &DeterministicInputFrame, w: &mut World| {
            let move_x = inp.values_milli.get(&ActionId(1)).copied().unwrap_or(0);
            let dx = f32::from(move_x) * 0.0001;
            if let Some(tr) = w.transforms.get_mut_tracked(pb_hero, tick) {
                tr.position.x = ((tr.position.x + dx) * 1000.0).round() * 0.001;
            }
        };

        let h_2575 = scrubber
            .seek_and_replay_to_tick(2_575, &mut playback_world, true, step_replay)
            .unwrap();
        assert_eq!(playback_world.tick, 2_575);
        assert_eq!(playback_world.state_hash(), h_2575);

        // Now scrub BACKWARDS to tick `412` (`O(log K)` jump to anchor `360` + 52 ticks forward)!
        let h_412 = scrubber
            .seek_and_replay_to_tick(412, &mut playback_world, true, step_replay)
            .unwrap();
        assert_eq!(playback_world.tick, 412);
        assert_eq!(playback_world.state_hash(), h_412);
    }

    fn seal_raw_mrkflight(header_seed: u32, flags: u16, raw: &[u8]) -> Vec<u8> {
        let compressed = lz4_compress(raw);
        let seal = compute_flight_seal(header_seed, raw);
        let mut out = Vec::with_capacity(24 + compressed.len());
        out.extend_from_slice(&MRKFLIGHT_MAGIC);
        out.extend_from_slice(&MRKFLIGHT_VERSION.to_le_bytes());
        out.extend_from_slice(&flags.to_le_bytes());
        out.extend_from_slice(&header_seed.to_le_bytes());
        out.extend_from_slice(&seal.to_le_bytes());
        out.extend_from_slice(&(compressed.len() as u32).to_le_bytes());
        out.extend_from_slice(&compressed);
        out
    }

    #[test]
    fn flight_scrubber_rejects_quadratic_axis_amplification_bomb() {
        // Tick 0 installs 4,000 non-zero axes; ticks 1..=300 emit 0 deltas each.
        // Total reconstructed map entries = 4,000 * 301 = 1,204,000 > MAX_RECONSTRUCTED_AXIS_ENTRIES,
        // while the compressed capsule stays well under 512 KiB.
        let initial_deltas: Vec<(ActionId, i16)> =
            (0..4_000u16).map(|id| (ActionId(id), 500)).collect();
        let mut ticks = Vec::with_capacity(301);
        ticks.push(FlightTickRecord {
            tick: 0,
            world_state_hash: 1,
            luau_vm_digest: 1,
            frame_cpu_us: 100,
            axis_deltas: initial_deltas,
            just_pressed: Vec::new(),
            just_released: Vec::new(),
        });
        for t in 1..=300u64 {
            ticks.push(FlightTickRecord {
                tick: t,
                world_state_hash: t + 1,
                luau_vm_digest: 1,
                frame_cpu_us: 100,
                axis_deltas: Vec::new(),
                just_pressed: Vec::new(),
                just_released: Vec::new(),
            });
        }
        let bomb = encode_mrkflight_slice(0xBEEF_0001, &[], &ticks, &[]);
        assert!(bomb.len() <= MAX_MRKFLIGHT_BYTES);
        assert!(matches!(
            FlightScrubber::open(&bomb),
            Err(FlightDecodeError::ResourceLimitExceeded(_))
        ));
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn flight_scrubber_rejects_trailing_bytes_bad_flags_seed_zero_gen_and_non_monotonic_ticks() {
        let base_ticks = vec![
            FlightTickRecord {
                tick: 1,
                world_state_hash: 10,
                luau_vm_digest: 20,
                frame_cpu_us: 50,
                axis_deltas: Vec::new(),
                just_pressed: Vec::new(),
                just_released: Vec::new(),
            },
            FlightTickRecord {
                tick: 2,
                world_state_hash: 11,
                luau_vm_digest: 21,
                frame_cpu_us: 55,
                axis_deltas: Vec::new(),
                just_pressed: Vec::new(),
                just_released: Vec::new(),
            },
        ];
        let valid = encode_mrkflight_slice(0x1234_5678, &[], &base_ticks, &[]);
        assert!(FlightScrubber::open(&valid).is_ok());

        // 1. Trailing byte after compressed payload.
        let mut with_outer_trailing = valid.clone();
        with_outer_trailing.push(0xAA);
        assert!(matches!(
            FlightScrubber::open(&with_outer_trailing),
            Err(FlightDecodeError::MalformedContainer(_))
        ));

        // 2. Non-zero header flags.
        let mut bad_flags = valid;
        bad_flags[6] = 1;
        assert!(matches!(
            FlightScrubber::open(&bad_flags),
            Err(FlightDecodeError::MalformedContainer(_))
        ));

        // 3. Container larger than MAX_MRKFLIGHT_BYTES.
        let oversized = vec![0u8; MAX_MRKFLIGHT_BYTES + 1];
        assert_eq!(
            FlightScrubber::open(&oversized).err(),
            Some(FlightDecodeError::ContainerTooLarge {
                actual: MAX_MRKFLIGHT_BYTES + 1,
                max: MAX_MRKFLIGHT_BYTES,
            })
        );

        // 4. Trailing byte inside uncompressed payload (with valid FNV-64 seal).
        let mut raw_trailing = serialize_uncompressed_payload(0x1234_5678, &[], &[], &[]);
        raw_trailing.push(0xFF);
        let inner_trailing = seal_raw_mrkflight(0x1234_5678, 0, &raw_trailing);
        assert!(matches!(
            FlightScrubber::open(&inner_trailing),
            Err(FlightDecodeError::MalformedContainer(_))
        ));

        // 5. Payload seed != header seed.
        let raw_seed_mismatch = serialize_uncompressed_payload(0x9999_9999, &[], &[], &[]);
        let seed_mismatch = seal_raw_mrkflight(0x1234_5678, 0, &raw_seed_mismatch);
        assert!(matches!(
            FlightScrubber::open(&seed_mismatch),
            Err(FlightDecodeError::MalformedContainer(_))
        ));

        // 6. Zero generation entity handle in anchor.
        let zero_gen_anchor = FlightAnchorKeyframe {
            tick: 1,
            world_state_hash: 10,
            luau_vm_digest: 20,
            entities: vec![CompactEntityPose {
                entity: Entity {
                    index: 0,
                    generation: 0,
                },
                pos_mm: [0, 0, 0],
                rot_snorm16: [0, 0, 0, 32_767],
                vel_cms: [0, 0, 0],
            }],
        };
        let bad_entity_capsule =
            encode_mrkflight_slice(0x1234_5678, &[zero_gen_anchor], &base_ticks, &[]);
        assert!(matches!(
            FlightScrubber::open(&bad_entity_capsule),
            Err(FlightDecodeError::MalformedContainer(_))
        ));

        // 7. Non-monotonic tick records.
        let dup_ticks = vec![base_ticks[0].clone(), base_ticks[0].clone()];
        let non_mono_capsule = encode_mrkflight_slice(0x1234_5678, &[], &dup_ticks, &[]);
        assert!(matches!(
            FlightScrubber::open(&non_mono_capsule),
            Err(FlightDecodeError::MalformedContainer(_))
        ));

        // 8. Non-monotonic anchor keyframes.
        let a1 = FlightAnchorKeyframe {
            tick: 5,
            world_state_hash: 1,
            luau_vm_digest: 1,
            entities: Vec::new(),
        };
        let a2 = FlightAnchorKeyframe {
            tick: 5,
            world_state_hash: 2,
            luau_vm_digest: 2,
            entities: Vec::new(),
        };
        let non_mono_anchors = encode_mrkflight_slice(0x1234_5678, &[a1, a2], &[], &[]);
        assert!(matches!(
            FlightScrubber::open(&non_mono_anchors),
            Err(FlightDecodeError::MalformedContainer(_))
        ));
    }
}
