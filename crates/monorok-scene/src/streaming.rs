//! Seamless `WorldPos64` open-world sector/cell streaming with hysteresis load/unload radii
//! and forward-lookahead priority scheduling (built for massive worlds such as Daggerfall & Noolith).

use std::collections::BTreeMap;

use monorok_core::{Vec3, WorldPos64};

/// 2D exterior world sector grid coordinate (`sx`, `sz`) derived from [`WorldPos64`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SectorCoord {
    pub sx: i32,
    pub sz: i32,
}

impl SectorCoord {
    #[must_use]
    pub fn from_world_pos64(pos: WorldPos64, sector_size_m: f64) -> Self {
        let size = sector_size_m.max(1.0);
        Self {
            sx: (pos.x_f64() / size).floor() as i32,
            sz: (pos.z_f64() / size).floor() as i32,
        }
    }

    #[must_use]
    pub fn center_world_pos64(self, sector_size_m: f64) -> WorldPos64 {
        let size = sector_size_m.max(1.0);
        WorldPos64::from_f64(
            (f64::from(self.sx) + 0.5) * size,
            0.0,
            (f64::from(self.sz) + 0.5) * size,
        )
    }

    #[must_use]
    pub const fn chebyshev_distance(self, other: Self) -> i32 {
        let dx = (self.sx - other.sx).abs();
        let dz = (self.sz - other.sz).abs();
        if dx > dz {
            dx
        } else {
            dz
        }
    }
}

/// Lifecycle state of an exterior streaming sector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SectorResidency {
    Loading,
    Resident,
}

/// Deterministic streaming command emitted by [`WorldSectorStreamer::update_observer`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SectorStreamEvent {
    RequestLoad {
        coord: SectorCoord,
        priority_score: i32,
        pack_key: String,
    },
    Activate {
        coord: SectorCoord,
    },
    Unload {
        coord: SectorCoord,
    },
}

/// Hysteresis-guarded `WorldPos64` open-world cell streamer preventing border thrashing.
#[derive(Clone, Debug)]
pub struct WorldSectorStreamer {
    pub sector_size_m: f64,
    pub load_radius: i32,
    pub unload_radius: i32,
    pub max_concurrent_loads: usize,
    sectors: BTreeMap<SectorCoord, SectorResidency>,
}

impl Default for WorldSectorStreamer {
    fn default() -> Self {
        Self::new(256.0, 2, 3, 4)
    }
}

impl WorldSectorStreamer {
    #[must_use]
    pub fn new(
        sector_size_m: f64,
        load_radius: i32,
        unload_radius: i32,
        max_concurrent_loads: usize,
    ) -> Self {
        let lr = load_radius.clamp(1, 16);
        let ur = unload_radius.max(lr + 1);
        Self {
            sector_size_m: sector_size_m.max(16.0),
            load_radius: lr,
            unload_radius: ur,
            max_concurrent_loads: max_concurrent_loads.max(1),
            sectors: BTreeMap::new(),
        }
    }

    #[must_use]
    pub fn residency(&self, coord: SectorCoord) -> Option<SectorResidency> {
        self.sectors.get(&coord).copied()
    }

    #[must_use]
    pub fn resident_count(&self) -> usize {
        self.sectors
            .values()
            .filter(|&&s| s == SectorResidency::Resident)
            .count()
    }

    #[must_use]
    pub fn loading_count(&self) -> usize {
        self.sectors
            .values()
            .filter(|&&s| s == SectorResidency::Loading)
            .count()
    }

    /// Updates streaming sectors around `observer_pos` (`WorldPos64`), unloading cells outside
    /// `unload_radius` and scheduling highest-priority cells inside `load_radius`.
    pub fn update_observer(
        &mut self,
        observer_pos: WorldPos64,
        observer_forward: Vec3,
    ) -> Vec<SectorStreamEvent> {
        let center = SectorCoord::from_world_pos64(observer_pos, self.sector_size_m);
        let mut events = Vec::new();

        // 1. Unload any sector strictly beyond `unload_radius` (hysteresis band `[load+1 .. unload]`).
        let to_unload: Vec<SectorCoord> = self
            .sectors
            .keys()
            .copied()
            .filter(|&c| c.chebyshev_distance(center) > self.unload_radius)
            .collect();
        for coord in to_unload {
            self.sectors.remove(&coord);
            events.push(SectorStreamEvent::Unload { coord });
        }

        // 2. Gather candidate missing sectors within `load_radius`, scored by proximity + lookahead.
        let fwd_xz = Vec3::new(observer_forward.x, 0.0, observer_forward.z).normalize_or_zero();
        let mut candidates: Vec<(i32, SectorCoord)> = Vec::new();
        for dz in -self.load_radius..=self.load_radius {
            for dx in -self.load_radius..=self.load_radius {
                let coord = SectorCoord {
                    sx: center.sx + dx,
                    sz: center.sz + dz,
                };
                if self.sectors.contains_key(&coord) {
                    continue;
                }
                let dist_sq = dx * dx + dz * dz;
                let dir = Vec3::new(dx as f32, 0.0, dz as f32).normalize_or_zero();
                let lookahead_bonus = (dir.dot(fwd_xz) * 250.0).round() as i32;
                let score = dist_sq * 1000 - lookahead_bonus;
                candidates.push((score, coord));
            }
        }
        candidates.sort_by_key(|&(score, coord)| (score, coord));

        let budget = self
            .max_concurrent_loads
            .saturating_sub(self.loading_count());
        for (score, coord) in candidates.into_iter().take(budget) {
            self.sectors.insert(coord, SectorResidency::Loading);
            events.push(SectorStreamEvent::RequestLoad {
                coord,
                priority_score: score,
                pack_key: format!("sectors/cell_{}_{}.mrk", coord.sx, coord.sz),
            });
        }

        events
    }

    /// Marks a background-loaded sector as resident and returns an `Activate` event if still valid.
    pub fn complete_sector_load(&mut self, coord: SectorCoord) -> Option<SectorStreamEvent> {
        if self.sectors.get(&coord) == Some(&SectorResidency::Loading) {
            self.sectors.insert(coord, SectorResidency::Resident);
            Some(SectorStreamEvent::Activate { coord })
        } else {
            None
        }
    }
}

// ============================================================================
// Hitch-Free Background `.mrkpak` Decompression + Budgeted Upload Ring
// ============================================================================

#[cfg(feature = "streaming-pack")]
const SECTOR_MESH_BLOB_MAGIC: [u8; 8] = *b"MRKSMESH";

/// Serializes a [`crate::RuntimeMeshAsset`] into a compact binary sector payload suitable for
/// LZ4-compressed `.mrkpak` open-world archives (`AST-008`, `AST-009`).
#[cfg(feature = "streaming-pack")]
#[must_use]
pub fn encode_sector_mesh_blob(mesh: &crate::RuntimeMeshAsset) -> Vec<u8> {
    let v_count = mesh
        .positions
        .len()
        .min(mesh.normals.len())
        .min(mesh.uvs.len());
    let i_count = mesh.indices.len();
    let mut out = Vec::with_capacity(16 + v_count * 32 + i_count * 4);
    out.extend_from_slice(&SECTOR_MESH_BLOB_MAGIC);
    out.extend_from_slice(&(v_count as u32).to_le_bytes());
    out.extend_from_slice(&(i_count as u32).to_le_bytes());
    for idx in 0..v_count {
        for c in mesh.positions[idx] {
            out.extend_from_slice(&c.to_le_bytes());
        }
        for c in mesh.normals[idx] {
            out.extend_from_slice(&c.to_le_bytes());
        }
        for c in mesh.uvs[idx] {
            out.extend_from_slice(&c.to_le_bytes());
        }
    }
    for &tri_idx in &mesh.indices {
        out.extend_from_slice(&tri_idx.to_le_bytes());
    }
    out
}

/// Decodes a binary sector mesh payload previously encoded with [`encode_sector_mesh_blob`].
#[cfg(feature = "streaming-pack")]
#[must_use]
pub fn decode_sector_mesh_blob(bytes: &[u8]) -> Option<crate::RuntimeMeshAsset> {
    if bytes.len() < 16 || bytes[0..8] != SECTOR_MESH_BLOB_MAGIC {
        return None;
    }
    let v_count = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    let i_count = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
    let verts_bytes = v_count.checked_mul(32)?;
    let idx_bytes = i_count.checked_mul(4)?;
    let expected = 16usize.checked_add(verts_bytes)?.checked_add(idx_bytes)?;
    if bytes.len() < expected {
        return None;
    }

    let read_f32 = |off: usize| -> f32 {
        f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
    };
    let mut positions = Vec::with_capacity(v_count);
    let mut normals = Vec::with_capacity(v_count);
    let mut uvs = Vec::with_capacity(v_count);
    let mut cur = 16usize;
    for _ in 0..v_count {
        positions.push([read_f32(cur), read_f32(cur + 4), read_f32(cur + 8)]);
        normals.push([read_f32(cur + 12), read_f32(cur + 16), read_f32(cur + 20)]);
        uvs.push([read_f32(cur + 24), read_f32(cur + 28)]);
        cur += 32;
    }
    let mut indices = Vec::with_capacity(i_count);
    for _ in 0..i_count {
        indices.push(u32::from_le_bytes([
            bytes[cur],
            bytes[cur + 1],
            bytes[cur + 2],
            bytes[cur + 3],
        ]));
        cur += 4;
    }
    Some(crate::RuntimeMeshAsset {
        positions,
        normals,
        uvs,
        indices,
        deformable: false,
    })
}

/// Decoded sector mesh staged in the budgeted upload ring before installation into [`crate::EngineAssetStore`].
#[cfg(feature = "streaming-pack")]
#[derive(Clone, Debug)]
pub struct PendingSectorUpload {
    pub coord: SectorCoord,
    pub mesh: crate::RuntimeMeshAsset,
    pub byte_size: usize,
}

/// End-to-end hitch-free open-world streaming coordinator combining [`WorldSectorStreamer`],
/// parallel `JobPool` LZ4 `.mrkpak` decompression, and a per-frame byte-budgeted upload ring (`AST-008`, `AST-009`).
#[cfg(feature = "streaming-pack")]
#[derive(Clone, Debug)]
pub struct AsyncWorldStreamingPipeline {
    pub streamer: WorldSectorStreamer,
    pub max_upload_bytes_per_frame: usize,
    pending_uploads: std::collections::VecDeque<PendingSectorUpload>,
    resident_mesh_ids: BTreeMap<SectorCoord, u32>,
    pub total_bytes_uploaded: u64,
    pub total_sectors_activated: u64,
    pub total_sectors_unloaded: u64,
}

#[cfg(feature = "streaming-pack")]
impl AsyncWorldStreamingPipeline {
    #[must_use]
    pub fn new(streamer: WorldSectorStreamer, max_upload_bytes_per_frame: usize) -> Self {
        Self {
            streamer,
            max_upload_bytes_per_frame: max_upload_bytes_per_frame.max(256),
            pending_uploads: std::collections::VecDeque::new(),
            resident_mesh_ids: BTreeMap::new(),
            total_bytes_uploaded: 0,
            total_sectors_activated: 0,
            total_sectors_unloaded: 0,
        }
    }

    #[must_use]
    pub fn pending_upload_count(&self) -> usize {
        self.pending_uploads.len()
    }

    #[must_use]
    pub fn resident_mesh_id(&self, coord: SectorCoord) -> Option<u32> {
        self.resident_mesh_ids.get(&coord).copied()
    }

    /// Steps open-world sector residency, decompresses newly requested `.mrkpak` sectors in parallel
    /// across `job_pool`, and installs decoded meshes into `store` up to `max_upload_bytes_per_frame`.
    pub fn tick_streaming(
        &mut self,
        observer_pos: WorldPos64,
        observer_forward: Vec3,
        archive: &monorok_assets::MrkPackArchive<'_>,
        job_pool: &monorok_core::JobPool,
        store: &mut crate::EngineAssetStore,
    ) -> Vec<SectorStreamEvent> {
        let mut events = self
            .streamer
            .update_observer(observer_pos, observer_forward);
        let mut load_batch: Vec<(SectorCoord, String)> = Vec::new();

        for ev in &events {
            match ev {
                SectorStreamEvent::Unload { coord } => {
                    self.pending_uploads.retain(|p| p.coord != *coord);
                    if let Some(mesh_id) = self.resident_mesh_ids.remove(coord) {
                        let _ = store.remove_mesh(mesh_id);
                    }
                    self.total_sectors_unloaded += 1;
                }
                SectorStreamEvent::RequestLoad {
                    coord, pack_key, ..
                } => {
                    load_batch.push((*coord, pack_key.clone()));
                }
                SectorStreamEvent::Activate { .. } => {}
            }
        }

        if !load_batch.is_empty() {
            let decoded: Vec<Option<PendingSectorUpload>> =
                job_pool.parallel_map_deterministic(&load_batch, 1, |_idx, (coord, pack_key)| {
                    let asset_id = monorok_core::StableId::from_path(pack_key);
                    let raw = archive.extract(asset_id).ok()?;
                    let byte_size = raw.len();
                    let mesh = decode_sector_mesh_blob(&raw)?;
                    Some(PendingSectorUpload {
                        coord: *coord,
                        mesh,
                        byte_size,
                    })
                });
            for item in decoded.into_iter().flatten() {
                self.pending_uploads.push_back(item);
            }
        }

        // Drain the upload ring up to `max_upload_bytes_per_frame` so GPU/asset commits never spike!
        let mut uploaded_this_frame = 0usize;
        while let Some(front) = self.pending_uploads.front() {
            let fits_budget = uploaded_this_frame == 0
                || uploaded_this_frame + front.byte_size <= self.max_upload_bytes_per_frame;
            if !fits_budget {
                break;
            }
            let Some(upload) = self.pending_uploads.pop_front() else {
                break;
            };
            if let Some(act_ev) = self.streamer.complete_sector_load(upload.coord) {
                let mesh_id = store.register_mesh(upload.mesh);
                self.resident_mesh_ids.insert(upload.coord, mesh_id);
                uploaded_this_frame += upload.byte_size;
                self.total_bytes_uploaded += upload.byte_size as u64;
                self.total_sectors_activated += 1;
                events.push(act_ev);
            }
        }

        events
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn world_sector_streamer_handles_500km_coords_lookahead_and_hysteresis_without_thrashing() {
        let mut streamer = WorldSectorStreamer::new(819.2, 1, 2, 3);
        // Daggerfall-scale `500 km` world offset (`500,000 m`, sub-mm accurate in `WorldPos64`!)
        let start = WorldPos64::from_f64(500_100.0, 12.0, -320_400.0);
        let ev1 = streamer.update_observer(start, Vec3::NEG_Z);
        assert_eq!(ev1.len(), 3); // Capped by `max_concurrent_loads = 3`
        for e in ev1 {
            if let SectorStreamEvent::RequestLoad { coord, .. } = e {
                assert!(streamer.complete_sector_load(coord).is_some());
            }
        }
        assert_eq!(streamer.resident_count(), 3);

        // Drain remaining loads in the `3x3` (`load_radius = 1`) neighborhood.
        for _ in 0..4 {
            let batch = streamer.update_observer(start, Vec3::NEG_Z);
            for e in batch {
                if let SectorStreamEvent::RequestLoad { coord, .. } = e {
                    let _ = streamer.complete_sector_load(coord);
                }
            }
        }
        assert_eq!(streamer.resident_count(), 9);

        // Step 1 sector east (`+819.2 m`): trailing west column is at distance `2 <= unload_radius (2)`,
        // so hysteresis keeps it resident (`0` unloads!) even if the player steps right back!
        let step_east = WorldPos64::from_f64(500_100.0 + 819.2, 12.0, -320_400.0);
        let ev_border = streamer.update_observer(step_east, Vec3::X);
        assert!(!ev_border
            .iter()
            .any(|e| matches!(e, SectorStreamEvent::Unload { .. })));

        // Step another sector east (`+1638.4 m`): distance `3 > unload_radius (2)` cleanly unloads!
        let step_far = WorldPos64::from_f64(500_100.0 + 1638.4, 12.0, -320_400.0);
        let ev_unload = streamer.update_observer(step_far, Vec3::X);
        assert!(ev_unload
            .iter()
            .any(|e| matches!(e, SectorStreamEvent::Unload { .. })));
    }

    #[cfg(feature = "streaming-pack")]
    #[test]
    fn async_world_streaming_pipeline_decompresses_on_job_pool_and_respects_frame_upload_budget() {
        let mut builder = monorok_assets::MrkPackBuilder::new();
        let tile_mesh = crate::RuntimeMeshAsset::plane(64.0, 64.0, 4, 4);
        let tile_blob = encode_sector_mesh_blob(&tile_mesh);
        assert!(tile_blob.len() > 800);

        for sz in -2..=2 {
            for sx in -2..=2 {
                let key = format!("sectors/cell_{sx}_{sz}.mrk");
                builder.add_asset(
                    monorok_core::StableId::from_path(&key),
                    tile_blob.clone(),
                    true,
                );
            }
        }
        let pack_bytes = builder.build();
        let archive = monorok_assets::MrkPackArchive::open(&pack_bytes).unwrap();
        let pool = monorok_core::JobPool::new(2);
        let mut store = crate::EngineAssetStore::default();

        // Budget allows 2 tiles per frame (`tile_blob.len() * 2`), while `max_concurrent_loads = 4`
        // decompresses 4 sectors in parallel on `JobPool` and stages the remaining 2 for frame 2!
        let streamer = WorldSectorStreamer::new(100.0, 1, 2, 4);
        let mut pipeline = AsyncWorldStreamingPipeline::new(streamer, tile_blob.len() * 2 + 32);

        let origin = WorldPos64::from_f64(10.0, 0.0, 10.0);
        let ev_f1 = pipeline.tick_streaming(origin, Vec3::NEG_Z, &archive, &pool, &mut store);
        assert_eq!(pipeline.total_sectors_activated, 2);
        assert_eq!(pipeline.pending_upload_count(), 2);
        assert!(ev_f1
            .iter()
            .any(|e| matches!(e, SectorStreamEvent::Activate { .. })));

        // Frame 2 drains the remaining staged uploads plus newly requested neighbor sectors!
        for _ in 0..5 {
            let _ = pipeline.tick_streaming(origin, Vec3::NEG_Z, &archive, &pool, &mut store);
        }
        assert_eq!(pipeline.total_sectors_activated, 9);
        assert_eq!(pipeline.pending_upload_count(), 0);
        assert!(pipeline
            .resident_mesh_id(SectorCoord { sx: 0, sz: 0 })
            .is_some());

        // Teleport far away (`1,000 m`) so all 9 sectors exceed `unload_radius` and release their meshes!
        let far = WorldPos64::from_f64(1_000.0, 0.0, 1_000.0);
        let _ = pipeline.tick_streaming(far, Vec3::NEG_Z, &archive, &pool, &mut store);
        assert_eq!(pipeline.total_sectors_unloaded, 9);
        assert!(pipeline
            .resident_mesh_id(SectorCoord { sx: 0, sz: 0 })
            .is_none());
    }
}
