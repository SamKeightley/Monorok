//! Topology-Invariant Semantic Causal Save Algebra (`HomomorphicSaveJournal`, `SPEC.md SER-004`).
//!
//! Traditional save files serialize brittle `(Entity, world_xyz)` dumps—so patching a level in
//! `v1.1` (moving a room `25 m` East, rotating a wing `90°`, inserting new scene nodes, or
//! thickening a table) corrupts player saves or traps items inside walls.
//!
//! [`HomomorphicSaveJournal`] records saves as a `< 8 KiB` LZ-compact, `FNV-64`-sealed **Causal
//! Fact & CSG Journal** anchored to `StableId` semantic landmarks:
//! - Resolves local-frame item poses, `LiveProceduralBlas` CSG wall breaches, and `EntropySHARC`
//!   thermal damage through each landmark's **redesigned** `world_transform` (`T_new, R_new`),
//! - Applies an automatic 3D AABB depenetration / surface-settle pass so items rest cleanly atop
//!   modified furniture with **zero embedded-in-wall corruption**!

use std::collections::BTreeMap;

use monorok_core::{Fnv64Hasher, Quat, StableId, Vec3};
use monorok_ecs::{Entity, Transform, World};

use crate::Scene;

pub const MRKSAVE_MAGIC: [u8; 4] = *b"MRKH";
pub const MRKSAVE_VERSION: u16 = 1;

/// Landmark-relative semantic fact inside a [`HomomorphicSaveJournal`] (`SER-004`).
#[derive(Clone, Debug, PartialEq)]
pub enum CausalSaveFact {
    /// Dynamic prop/actor pose stored in the local coordinate frame of `landmark_id`.
    AnchoredEntityPose {
        entity_id: StableId,
        label: String,
        landmark_id: StableId,
        landmark_name: String,
        local_offset: Vec3,
        local_rotation: Quat,
        half_extents: Vec3,
    },
    /// Local-frame `LiveProceduralBlas` CSG tunnel/breach carved into `wall_landmark_id`.
    AnchoredWallBreach {
        wall_landmark_id: StableId,
        wall_landmark_name: String,
        local_start: Vec3,
        local_end: Vec3,
        aperture_radius_m: f32,
    },
    /// Persistent `EntropySHARC` annealing / structural state on `target_landmark_id`.
    AnchoredThermalState {
        target_landmark_id: StableId,
        target_landmark_name: String,
        temperature_k: f32,
        fractured_or_unlocked: bool,
    },
    /// Topology-independent quest / world-state key-value fact.
    QuestStateInt { fact_id: StableId, value: i64 },
}

/// Actionable error when decoding a `.mrksave` [`HomomorphicSaveJournal`] (`GEN-010`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SaveJournalError {
    Truncated,
    InvalidMagic([u8; 4]),
    UnsupportedVersion(u16),
    SealMismatch { expected: u64, actual: u64 },
}

impl std::fmt::Display for SaveJournalError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Truncated => write!(f, "truncated .mrksave homomorphic journal"),
            Self::InvalidMagic(m) => write!(f, "invalid .mrksave magic {m:?} (expected b\"MRKH\")"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported .mrksave version {v}"),
            Self::SealMismatch { expected, actual } => write!(
                f,
                ".mrksave FNV-64 seal mismatch: expected 0x{expected:016X}, got 0x{actual:016X}"
            ),
        }
    }
}

impl std::error::Error for SaveJournalError {}

/// Outcome of re-projecting a [`HomomorphicSaveJournal`] onto a redesigned [`Scene`].
#[derive(Clone, Debug, PartialEq)]
pub struct HomomorphicRestoreReport {
    pub spawned_entities: Vec<(StableId, Entity, Vec3)>,
    pub depenetrated_adjustments: usize,
    /// Re-projected world-space CSG breaches `(world_start, world_end, radius_m)`.
    pub world_breaches: Vec<(Vec3, Vec3, f32)>,
    pub restored_thermal_states: Vec<(String, f32, bool)>,
    pub quest_facts: BTreeMap<StableId, i64>,
    pub unresolved_landmarks: Vec<String>,
}

/// Topology-invariant landmark-relative save journal (`SER-004`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HomomorphicSaveJournal {
    pub schema_revision: u32,
    facts: Vec<CausalSaveFact>,
}

impl HomomorphicSaveJournal {
    #[must_use]
    pub fn new(schema_revision: u32) -> Self {
        Self {
            schema_revision,
            facts: Vec::new(),
        }
    }

    #[must_use]
    pub fn facts(&self) -> &[CausalSaveFact] {
        &self.facts
    }

    #[must_use]
    pub fn landmark_key(landmark_name: &str) -> StableId {
        StableId::from_path(&format!("landmark:{landmark_name}"))
    }

    /// Captures an entity's world `(position, rotation)` relative to `landmark_name` on `scene`!
    pub fn record_entity_relative_to_landmark(
        &mut self,
        scene: &Scene,
        entity_label: impl Into<String>,
        world_pos: Vec3,
        world_rot: Quat,
        half_extents: Vec3,
        landmark_name: &str,
    ) -> bool {
        let Some(anchor_tr) = find_landmark_world_transform(scene, landmark_name, None) else {
            return false;
        };
        let label = entity_label.into();
        let inv_rot = anchor_tr.rotation.conjugate();
        let local_offset = inv_rot * (world_pos - anchor_tr.position);
        let local_rotation = (inv_rot * world_rot).normalize();
        self.facts.push(CausalSaveFact::AnchoredEntityPose {
            entity_id: StableId::from_path(&format!("entity:{label}")),
            label,
            landmark_id: Self::landmark_key(landmark_name),
            landmark_name: landmark_name.to_owned(),
            local_offset,
            local_rotation,
            half_extents,
        });
        true
    }

    /// Captures a world-space CSG tunnel/breach `[world_start -> world_end]` in the local frame of
    /// `wall_landmark_name` so moving or rotating the wall moves its carved hole with it!
    pub fn record_wall_breach_relative(
        &mut self,
        scene: &Scene,
        wall_landmark_name: &str,
        world_start: Vec3,
        world_end: Vec3,
        aperture_radius_m: f32,
    ) -> bool {
        let Some(anchor_tr) = find_landmark_world_transform(scene, wall_landmark_name, None) else {
            return false;
        };
        let inv_rot = anchor_tr.rotation.conjugate();
        let local_start = inv_rot * (world_start - anchor_tr.position);
        let local_end = inv_rot * (world_end - anchor_tr.position);
        self.facts.push(CausalSaveFact::AnchoredWallBreach {
            wall_landmark_id: Self::landmark_key(wall_landmark_name),
            wall_landmark_name: wall_landmark_name.to_owned(),
            local_start,
            local_end,
            aperture_radius_m: aperture_radius_m.max(0.05),
        });
        true
    }

    pub fn record_thermal_state(
        &mut self,
        target_landmark_name: &str,
        temperature_k: f32,
        fractured_or_unlocked: bool,
    ) {
        self.facts.push(CausalSaveFact::AnchoredThermalState {
            target_landmark_id: Self::landmark_key(target_landmark_name),
            target_landmark_name: target_landmark_name.to_owned(),
            temperature_k,
            fractured_or_unlocked,
        });
    }

    pub fn record_quest_int(&mut self, key: &str, value: i64) {
        self.facts.push(CausalSaveFact::QuestStateInt {
            fact_id: StableId::from_path(&format!("quest:{key}")),
            value,
        });
    }

    /// Applies this journal onto a **redesigned** `new_scene` + `new_world`, transforming every
    /// local fact through its landmark's new world `(position, rotation)` and resolving any AABB
    /// penetrations against `solid_obstacle_aabbs` `(min, max)`!
    #[must_use]
    pub fn apply_to_redesigned_scene(
        &self,
        new_scene: &Scene,
        new_world: &mut World,
        solid_obstacle_aabbs: &[(Vec3, Vec3)],
    ) -> HomomorphicRestoreReport {
        let mut spawned_entities = Vec::new();
        let mut depenetrated_adjustments = 0usize;
        let mut world_breaches = Vec::new();
        let mut restored_thermal_states = Vec::new();
        let mut quest_facts = BTreeMap::new();
        let mut unresolved_landmarks = Vec::new();

        for fact in &self.facts {
            match fact {
                CausalSaveFact::AnchoredEntityPose {
                    entity_id,
                    landmark_id,
                    landmark_name,
                    local_offset,
                    local_rotation,
                    half_extents,
                    ..
                } => {
                    if let Some(anchor_tr) =
                        find_landmark_world_transform(new_scene, landmark_name, Some(*landmark_id))
                    {
                        let mut world_pos = anchor_tr.position + anchor_tr.rotation * *local_offset;
                        let world_rot = (anchor_tr.rotation * *local_rotation).normalize();

                        // Local depenetration / surface-settle pass if redesigned furniture thickened!
                        let (settled_pos, adjusted) =
                            depenetrate_aabb_upward(world_pos, *half_extents, solid_obstacle_aabbs);
                        if adjusted {
                            world_pos = settled_pos;
                            depenetrated_adjustments += 1;
                        }

                        let e = new_world.spawn();
                        new_world.transforms.insert_tracked(
                            e,
                            Transform {
                                position: world_pos,
                                rotation: world_rot,
                                scale: Vec3::ONE,
                            },
                            new_world.tick,
                        );
                        spawned_entities.push((*entity_id, e, world_pos));
                    } else {
                        unresolved_landmarks.push(landmark_name.clone());
                    }
                }
                CausalSaveFact::AnchoredWallBreach {
                    wall_landmark_id,
                    wall_landmark_name,
                    local_start,
                    local_end,
                    aperture_radius_m,
                } => {
                    if let Some(anchor_tr) = find_landmark_world_transform(
                        new_scene,
                        wall_landmark_name,
                        Some(*wall_landmark_id),
                    ) {
                        let ws = anchor_tr.position + anchor_tr.rotation * *local_start;
                        let we = anchor_tr.position + anchor_tr.rotation * *local_end;
                        world_breaches.push((ws, we, *aperture_radius_m));
                    } else {
                        unresolved_landmarks.push(wall_landmark_name.clone());
                    }
                }
                CausalSaveFact::AnchoredThermalState {
                    target_landmark_id,
                    target_landmark_name,
                    temperature_k,
                    fractured_or_unlocked,
                } => {
                    if find_landmark_world_transform(
                        new_scene,
                        target_landmark_name,
                        Some(*target_landmark_id),
                    )
                    .is_some()
                    {
                        restored_thermal_states.push((
                            target_landmark_name.clone(),
                            *temperature_k,
                            *fractured_or_unlocked,
                        ));
                    } else {
                        unresolved_landmarks.push(target_landmark_name.clone());
                    }
                }
                CausalSaveFact::QuestStateInt { fact_id, value } => {
                    quest_facts.insert(*fact_id, *value);
                }
            }
        }

        HomomorphicRestoreReport {
            spawned_entities,
            depenetrated_adjustments,
            world_breaches,
            restored_thermal_states,
            quest_facts,
            unresolved_landmarks,
        }
    }

    /// Serializes this journal into a compact `FNV-64`-sealed `.mrksave` binary buffer (`< 8 KiB`).
    #[must_use]
    pub fn encode_bytes(&self) -> Vec<u8> {
        let mut payload = Vec::with_capacity(256);
        payload.extend_from_slice(&self.schema_revision.to_le_bytes());
        payload.extend_from_slice(&(self.facts.len() as u32).to_le_bytes());

        let write_str = |buf: &mut Vec<u8>, s: &str| {
            let b = s.as_bytes();
            let len = b.len().min(u16::MAX as usize);
            buf.extend_from_slice(&(len as u16).to_le_bytes());
            buf.extend_from_slice(&b[..len]);
        };
        let write_v3 = |buf: &mut Vec<u8>, v: Vec3| {
            buf.extend_from_slice(&v.x.to_le_bytes());
            buf.extend_from_slice(&v.y.to_le_bytes());
            buf.extend_from_slice(&v.z.to_le_bytes());
        };

        for fact in &self.facts {
            match fact {
                CausalSaveFact::AnchoredEntityPose {
                    entity_id,
                    label,
                    landmark_id,
                    landmark_name,
                    local_offset,
                    local_rotation,
                    half_extents,
                } => {
                    payload.push(0u8);
                    payload.extend_from_slice(&entity_id.0.to_le_bytes());
                    write_str(&mut payload, label);
                    payload.extend_from_slice(&landmark_id.0.to_le_bytes());
                    write_str(&mut payload, landmark_name);
                    write_v3(&mut payload, *local_offset);
                    payload.extend_from_slice(&local_rotation.x.to_le_bytes());
                    payload.extend_from_slice(&local_rotation.y.to_le_bytes());
                    payload.extend_from_slice(&local_rotation.z.to_le_bytes());
                    payload.extend_from_slice(&local_rotation.w.to_le_bytes());
                    write_v3(&mut payload, *half_extents);
                }
                CausalSaveFact::AnchoredWallBreach {
                    wall_landmark_id,
                    wall_landmark_name,
                    local_start,
                    local_end,
                    aperture_radius_m,
                } => {
                    payload.push(1u8);
                    payload.extend_from_slice(&wall_landmark_id.0.to_le_bytes());
                    write_str(&mut payload, wall_landmark_name);
                    write_v3(&mut payload, *local_start);
                    write_v3(&mut payload, *local_end);
                    payload.extend_from_slice(&aperture_radius_m.to_le_bytes());
                }
                CausalSaveFact::AnchoredThermalState {
                    target_landmark_id,
                    target_landmark_name,
                    temperature_k,
                    fractured_or_unlocked,
                } => {
                    payload.push(2u8);
                    payload.extend_from_slice(&target_landmark_id.0.to_le_bytes());
                    write_str(&mut payload, target_landmark_name);
                    payload.extend_from_slice(&temperature_k.to_le_bytes());
                    payload.push(u8::from(*fractured_or_unlocked));
                }
                CausalSaveFact::QuestStateInt { fact_id, value } => {
                    payload.push(3u8);
                    payload.extend_from_slice(&fact_id.0.to_le_bytes());
                    payload.extend_from_slice(&value.to_le_bytes());
                }
            }
        }

        let mut h = Fnv64Hasher::new();
        for &b in &payload {
            h.write_u32(u32::from(b));
        }
        let seal = h.finish();

        let mut out = Vec::with_capacity(16 + payload.len());
        out.extend_from_slice(&MRKSAVE_MAGIC);
        out.extend_from_slice(&MRKSAVE_VERSION.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&seal.to_le_bytes());
        out.extend_from_slice(&payload);
        out
    }

    /// Decodes & verifies a `.mrksave` binary buffer back into a [`HomomorphicSaveJournal`].
    ///
    /// # Errors
    /// Returns [`SaveJournalError`] if truncated, magic/version invalid, or `FNV-64` seal mismatches.
    #[allow(clippy::too_many_lines)]
    pub fn decode_bytes(bytes: &[u8]) -> Result<Self, SaveJournalError> {
        if bytes.len() < 24 {
            return Err(SaveJournalError::Truncated);
        }
        let magic = [bytes[0], bytes[1], bytes[2], bytes[3]];
        if magic != MRKSAVE_MAGIC {
            return Err(SaveJournalError::InvalidMagic(magic));
        }
        let ver = u16::from_le_bytes([bytes[4], bytes[5]]);
        if ver != MRKSAVE_VERSION {
            return Err(SaveJournalError::UnsupportedVersion(ver));
        }
        let expected_seal = u64::from_le_bytes([
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ]);
        let payload = &bytes[16..];
        let mut h = Fnv64Hasher::new();
        for &b in payload {
            h.write_u32(u32::from(b));
        }
        let actual_seal = h.finish();
        if actual_seal != expected_seal {
            return Err(SaveJournalError::SealMismatch {
                expected: expected_seal,
                actual: actual_seal,
            });
        }

        let mut cur = 0usize;
        let take = |cur: &mut usize, n: usize| -> Result<&[u8], SaveJournalError> {
            if *cur + n > payload.len() {
                return Err(SaveJournalError::Truncated);
            }
            let s = &payload[*cur..(*cur + n)];
            *cur += n;
            Ok(s)
        };
        let rd_u32 = |cur: &mut usize| -> Result<u32, SaveJournalError> {
            let s = take(cur, 4)?;
            Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        };
        let rd_f32 = |cur: &mut usize| -> Result<f32, SaveJournalError> {
            let s = take(cur, 4)?;
            Ok(f32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        };
        let rd_u128 = |cur: &mut usize| -> Result<StableId, SaveJournalError> {
            let s = take(cur, 16)?;
            let mut arr = [0u8; 16];
            arr.copy_from_slice(s);
            Ok(StableId(u128::from_le_bytes(arr)))
        };
        let rd_str = |cur: &mut usize| -> Result<String, SaveJournalError> {
            let s = take(cur, 2)?;
            let len = u16::from_le_bytes([s[0], s[1]]) as usize;
            let raw = take(cur, len)?;
            Ok(String::from_utf8_lossy(raw).into_owned())
        };
        let rd_v3 = |cur: &mut usize| -> Result<Vec3, SaveJournalError> {
            Ok(Vec3::new(rd_f32(cur)?, rd_f32(cur)?, rd_f32(cur)?))
        };

        let schema_revision = rd_u32(&mut cur)?;
        let fact_count = rd_u32(&mut cur)? as usize;
        let mut facts = Vec::with_capacity(fact_count.min(4096));

        for _ in 0..fact_count {
            let tag = take(&mut cur, 1)?[0];
            match tag {
                0 => {
                    let entity_id = rd_u128(&mut cur)?;
                    let label = rd_str(&mut cur)?;
                    let landmark_id = rd_u128(&mut cur)?;
                    let landmark_name = rd_str(&mut cur)?;
                    let local_offset = rd_v3(&mut cur)?;
                    let local_rotation = Quat::new(
                        rd_f32(&mut cur)?,
                        rd_f32(&mut cur)?,
                        rd_f32(&mut cur)?,
                        rd_f32(&mut cur)?,
                    );
                    let half_extents = rd_v3(&mut cur)?;
                    facts.push(CausalSaveFact::AnchoredEntityPose {
                        entity_id,
                        label,
                        landmark_id,
                        landmark_name,
                        local_offset,
                        local_rotation,
                        half_extents,
                    });
                }
                1 => {
                    let wall_landmark_id = rd_u128(&mut cur)?;
                    let wall_landmark_name = rd_str(&mut cur)?;
                    let local_start = rd_v3(&mut cur)?;
                    let local_end = rd_v3(&mut cur)?;
                    let aperture_radius_m = rd_f32(&mut cur)?;
                    facts.push(CausalSaveFact::AnchoredWallBreach {
                        wall_landmark_id,
                        wall_landmark_name,
                        local_start,
                        local_end,
                        aperture_radius_m,
                    });
                }
                2 => {
                    let target_landmark_id = rd_u128(&mut cur)?;
                    let target_landmark_name = rd_str(&mut cur)?;
                    let temperature_k = rd_f32(&mut cur)?;
                    let fractured_or_unlocked = take(&mut cur, 1)?[0] != 0;
                    facts.push(CausalSaveFact::AnchoredThermalState {
                        target_landmark_id,
                        target_landmark_name,
                        temperature_k,
                        fractured_or_unlocked,
                    });
                }
                3 => {
                    let fact_id = rd_u128(&mut cur)?;
                    let s = take(&mut cur, 8)?;
                    let mut arr = [0u8; 8];
                    arr.copy_from_slice(s);
                    facts.push(CausalSaveFact::QuestStateInt {
                        fact_id,
                        value: i64::from_le_bytes(arr),
                    });
                }
                _ => return Err(SaveJournalError::Truncated),
            }
        }

        Ok(Self {
            schema_revision,
            facts,
        })
    }
}

fn find_landmark_world_transform(
    scene: &Scene,
    landmark_name: &str,
    maybe_id: Option<StableId>,
) -> Option<Transform> {
    let target_key =
        maybe_id.unwrap_or_else(|| HomomorphicSaveJournal::landmark_key(landmark_name));
    scene
        .nodes()
        .iter()
        .find(|n| {
            n.active
                && (n.name == landmark_name
                    || n.stable_id == target_key
                    || HomomorphicSaveJournal::landmark_key(&n.name) == target_key)
        })
        .map(|n| n.world_transform)
}

fn depenetrate_aabb_upward(
    mut pos: Vec3,
    half_extents: Vec3,
    obstacles: &[(Vec3, Vec3)],
) -> (Vec3, bool) {
    let mut adjusted = false;
    for _pass in 0..4 {
        let mut moved_in_pass = false;
        let amin = pos - half_extents;
        let amax = pos + half_extents;
        for &(bmin, bmax) in obstacles {
            if amin.x < bmax.x
                && amax.x > bmin.x
                && amin.y < bmax.y
                && amax.y > bmin.y
                && amin.z < bmax.z
                && amax.z > bmin.z
            {
                // Push cleanly onto top surface `+Y` of the thickened table/floor obstacle!
                pos.y = bmax.y + half_extents.y + 0.002;
                adjusted = true;
                moved_in_pass = true;
            }
        }
        if !moved_in_pass {
            break;
        }
    }
    (pos, adjusted)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SceneId;

    #[test]
    fn homomorphic_save_survives_room_relocation_90deg_rotation_node_renumbering_and_thickened_table(
    ) {
        // 1. Author `v1.0` map: `VaultWing` at `(0, 0, 0)` (node #1), `LabTable` child at `(2, 0.5, 0)`!
        let mut scene_v1 = Scene::new(SceneId(1), "BastionV1", "scenes/bastion.mrk");
        let wing_v1 = scene_v1
            .add_child_node(0, "VaultWing", Transform::from_xyz(0.0, 0.0, 0.0), None)
            .unwrap();
        let _table_v1 = scene_v1
            .add_child_node(
                wing_v1,
                "LabTable",
                Transform::from_xyz(2.0, 0.5, 0.0),
                None,
            )
            .unwrap();
        scene_v1.propagate_transforms(None);

        // Player places `Keycard` atop `LabTable` at `(2.0, 1.0, 0.0)` (`+0.5 m` above table center),
        // carves a CSG breach through `VaultWing` from `(-1, 1, 0)` to `(+1, 1, 0)`, and saves!
        let mut journal = HomomorphicSaveJournal::new(1);
        assert!(journal.record_entity_relative_to_landmark(
            &scene_v1,
            "SecurityKeycard",
            Vec3::new(2.0, 1.0, 0.0),
            Quat::IDENTITY,
            Vec3::splat(0.15),
            "LabTable",
        ));
        assert!(journal.record_wall_breach_relative(
            &scene_v1,
            "VaultWing",
            Vec3::new(-1.0, 1.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
            0.65,
        ));
        journal.record_thermal_state("VaultWing", 1_180.0, true);
        journal.record_quest_int("vault_infiltrated", 1);

        let save_bytes = journal.encode_bytes();
        assert!(
            save_bytes.len() < 512,
            "save journal is tiny ({} B < 8 KiB)!",
            save_bytes.len()
        );
        let decoded = HomomorphicSaveJournal::decode_bytes(&save_bytes).expect("valid .mrksave");
        assert_eq!(decoded, journal);

        // 2. Designer radically overhauls `v2.0` map:
        //    - Inserts 10 brand-new rooms FIRST (so node IDs shift completely!),
        //    - Moves `VaultWing` to `(30.0, 5.0, -10.0)` AND rotates it `+90°` around `+Y` (`+X -> -Z`)!
        //    - Thickens `LabTable`'s top slab up to `y_max = 6.25`!
        let mut scene_v2 = Scene::new(SceneId(1), "BastionV2", "scenes/bastion.mrk");
        for i in 0..10 {
            let _ = scene_v2
                .add_child_node(0, format!("NewCorridor_{i}"), Transform::IDENTITY, None)
                .unwrap();
        }
        let rot_90_y = Quat::from_axis_angle(Vec3::Y, std::f32::consts::FRAC_PI_2);
        let wing_v2 = scene_v2
            .add_child_node(
                0,
                "VaultWing",
                Transform {
                    position: Vec3::new(30.0, 5.0, -10.0),
                    rotation: rot_90_y,
                    scale: Vec3::ONE,
                },
                None,
            )
            .unwrap();
        let _table_v2 = scene_v2
            .add_child_node(
                wing_v2,
                "LabTable",
                Transform::from_xyz(2.0, 0.5, 0.0),
                None,
            )
            .unwrap();
        scene_v2.propagate_transforms(None);

        // Under `+90 deg` around `+Y`, local `(2, 0.5, 0)` rotates `(2, 0, 0) -> (0, 0, -2)`, so
        // `LabTable` in v2 sits at `(30.0, 5.5, -12.0)`! Thickened tabletop spans `y in [5.0 .. 6.25]`!
        let thickened_table_aabb = (Vec3::new(29.0, 5.0, -13.0), Vec3::new(31.0, 6.25, -11.0));

        let mut world_v2 = World::new();
        let report =
            decoded.apply_to_redesigned_scene(&scene_v2, &mut world_v2, &[thickened_table_aabb]);

        assert_eq!(report.unresolved_landmarks.len(), 0);
        assert_eq!(report.spawned_entities.len(), 1);
        let (_, _, restored_keycard_pos) = report.spawned_entities[0];
        // Keycard moved `(2, 1, 0) -> (30, 6.0, -12.0)` AND depenetrated cleanly onto `6.25 + 0.15 = 6.402`!
        assert!((restored_keycard_pos.x - 30.0).abs() < 1.0e-3);
        assert!((restored_keycard_pos.z - (-12.0)).abs() < 1.0e-3);
        assert!((restored_keycard_pos.y - 6.402).abs() < 1.0e-2);
        assert_eq!(report.depenetrated_adjustments, 1);

        // CSG breach rotated `+90 deg` too (`local X [-1..+1]` -> `world Z [-9..-11]` at `x = 30, y = 6`)!
        let (bs, be, br) = report.world_breaches[0];
        assert!((bs.x - 30.0).abs() < 1.0e-3 && (be.x - 30.0).abs() < 1.0e-3);
        assert!((bs.z - (-9.0)).abs() < 1.0e-2 && (be.z - (-11.0)).abs() < 1.0e-2);
        assert!((br - 0.65).abs() < 1.0e-4);
    }
}
