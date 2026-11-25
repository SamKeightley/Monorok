#![forbid(unsafe_code)]
//! `monorok-assets`: Zero-parse `.mrk` binary runtime asset format (`AST-002`), persistent
//! [`StableId`] incremental cooker manifest (`AST-004`, `AST-005`), hot-reload generation
//! tracking (`AST-006`), and deterministic GPU meshlet clusterizer (`AST-007`).

pub mod codecs;
pub mod gltf_mesh;
pub mod gltf_scene_anim;
pub mod hdr_bc6h;
pub mod image_gen;
pub mod jpeg_ogg;
pub mod pack_archive;
pub mod png_bc7;

pub use codecs::{
    compress_rgba8_to_bc1, decode_wav_any, decode_wav_pcm16, downmix_and_resample_mono,
    encode_wav_pcm16, parse_glb_chunks, DecodedWav, GlbChunks,
};
pub use gltf_mesh::{
    encode_glb_mesh, extract_glb_mesh, pack_meshlet_set_binary, unpack_meshlet_set_binary,
    ExtractedGlbMesh,
};
pub use gltf_scene_anim::{
    encode_glb_skinned_scene, extract_glb_scene, ExtractedGlbScene, GlbAnimChannel, GlbAnimPath,
    GlbAnimation, GlbNode, GlbPbrMaterial, GlbSkin,
};
pub use hdr_bc6h::{
    compress_hdr_to_bc6h_uf16, decode_radiance_hdr, encode_radiance_hdr, f32_to_uf16_bits,
    uf16_bits_to_f32,
};
pub use image_gen::ProceduralImage;
pub use jpeg_ogg::{
    cook_jpeg_to_mipmapped_bc7_mrk, decode_jpeg_to_rgba8, decode_ogg_audio, encode_ogg_adpcm,
    encode_rgba8_to_jpeg, ogg_crc32,
};
pub use pack_archive::{
    lz4_compress, lz4_decompress, AsyncStreamingQueue, MrkPackArchive, MrkPackBuilder,
    PackTocEntry, StreamRequest, MRKPAK_MAGIC,
};
pub use png_bc7::{
    compress_rgba8_to_bc7_mode6, cook_png_to_mipmapped_bc7_mrk, decode_bc7_mode6_block,
    decode_png_to_rgba8, encode_rgba8_to_png, generate_rgba8_mip_chain, DecodedRgba8Image,
};

use std::collections::BTreeMap;
use std::error::Error;
use std::fmt;

use monorok_core::{Fnv64Hasher, StableId, Vec3};

/// 4-byte file signature (`"MRK1"`) identifying a cooked Monorok binary asset (`AST-002`).
pub const MRK_MAGIC: [u8; 4] = *b"MRK1";
/// Binary container format version.
pub const MRK_FORMAT_VERSION: u32 = 1;
/// Maximum unique vertices per GPU meshlet cluster (`AST-007`).
pub const MAX_MESHLET_VERTICES: usize = 64;
/// Maximum triangles per GPU meshlet cluster (`AST-007`).
pub const MAX_MESHLET_TRIANGLES: usize = 124;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AssetKind {
    MeshletClusterSet = 1,
    CompressedTextureBc = 2,
    CompiledShaderBlob = 3,
    AudioStreamBank = 4,
    SceneBinary = 5,
    SkeletonClip = 6,
}

impl AssetKind {
    #[must_use]
    pub const fn from_u32(raw: u32) -> Option<Self> {
        match raw {
            1 => Some(Self::MeshletClusterSet),
            2 => Some(Self::CompressedTextureBc),
            3 => Some(Self::CompiledShaderBlob),
            4 => Some(Self::AudioStreamBank),
            5 => Some(Self::SceneBinary),
            6 => Some(Self::SkeletonClip),
            _ => None,
        }
    }
}

/// Actionable asset loading or cooking error (`GEN-010`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AssetError {
    TruncatedHeader {
        actual_bytes: usize,
    },
    InvalidMagic {
        found: [u8; 4],
    },
    UnsupportedVersion {
        found: u32,
    },
    UnknownAssetKind {
        raw: u32,
    },
    PayloadOutOfBounds {
        offset: u64,
        len: u64,
        file_len: usize,
    },
    ChecksumMismatch {
        expected: u64,
        actual: u64,
    },
    InvalidTriangleCount {
        index_count: usize,
    },
    VertexIndexOutOfBounds {
        index: u32,
        vertex_count: usize,
    },
}

impl fmt::Display for AssetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TruncatedHeader { actual_bytes } => write!(
                f,
                "corrupt .mrk asset: expected at least 48 header bytes, got {actual_bytes}; re-run cooker"
            ),
            Self::InvalidMagic { found } => write!(
                f,
                "invalid .mrk magic {found:?}: file is not a cooked Monorok runtime asset"
            ),
            Self::UnsupportedVersion { found } => write!(
                f,
                "unsupported .mrk format version {found} (expected {MRK_FORMAT_VERSION}); re-cook assets"
            ),
            Self::UnknownAssetKind { raw } => {
                write!(f, "unrecognized .mrk asset kind tag {raw}")
            }
            Self::PayloadOutOfBounds {
                offset,
                len,
                file_len,
            } => write!(
                f,
                ".mrk payload slice [{offset}..{}) exceeds container size {file_len}",
                offset.saturating_add(*len)
            ),
            Self::ChecksumMismatch { expected, actual } => write!(
                f,
                ".mrk payload FNV-64 checksum mismatch: expected 0x{expected:016X}, got 0x{actual:016X}"
            ),
            Self::InvalidTriangleCount { index_count } => write!(
                f,
                "triangle index buffer length ({index_count}) must be a multiple of 3"
            ),
            Self::VertexIndexOutOfBounds {
                index,
                vertex_count,
            } => write!(
                f,
                "triangle index {index} exceeds vertex count {vertex_count}"
            ),
        }
    }
}

impl Error for AssetError {}

// ============================================================================
// Zero-Parse Memory-Mappable `.mrk` Container (`AST-002`)
// ============================================================================

/// Fixed 48-byte header placed at byte 0 of every `.mrk` runtime file (`AST-002`).
///
/// Payload bytes begin at 16-byte aligned `payload_offset` so memory-mapped buffers can be
/// sliced directly into SIMD/GPU upload views without heap deserialization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MrkHeader {
    pub version: u32,
    pub kind: AssetKind,
    pub stable_id: StableId,
    pub payload_offset: u64,
    pub payload_len: u64,
    pub payload_fnv64: u64,
}

impl MrkHeader {
    pub const HEADER_SIZE: usize = 48;
}

/// Packs a raw binary payload into a 16-byte-aligned `.mrk` container with FNV-64 integrity checksum.
#[must_use]
pub fn pack_mrk_container(kind: AssetKind, stable_id: StableId, payload: &[u8]) -> Vec<u8> {
    let mut hasher = Fnv64Hasher::new();
    hasher.write_bytes(payload);
    let checksum = hasher.finish();

    let payload_offset = MrkHeader::HEADER_SIZE as u64; // 48 is 16-byte aligned!
    let payload_len = payload.len() as u64;

    let mut out = Vec::with_capacity(MrkHeader::HEADER_SIZE + payload.len());
    out.extend_from_slice(&MRK_MAGIC);
    out.extend_from_slice(&MRK_FORMAT_VERSION.to_le_bytes());
    out.extend_from_slice(&(kind as u32).to_le_bytes());
    // 4 bytes reserved alignment padding so `stable_id` starts at byte 16.
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&stable_id.0.to_le_bytes());
    out.extend_from_slice(&payload_offset.to_le_bytes());
    //Wait: 4 + 4 + 4 + 4 + 16 + 8 = 40 -> let's store payload_len as u32 + flags u32 or expand header cleanly to 56/64 bytes!
    // Let's check exact byte layout:
    // [0..4]   magic (4)
    // [4..8]   version (4)
    // [8..12]  kind (4)
    // [12..16] payload_offset_u32 (4) -> 64
    // [16..32] stable_id (16)
    // [32..40] payload_len (8)
    // [40..48] payload_fnv64 (8)
    // [48..64] reserved zero padding (16) -> total 64-byte cache-line aligned header!
    out.clear();
    let cache_aligned_offset: u32 = 64;
    out.extend_from_slice(&MRK_MAGIC);
    out.extend_from_slice(&MRK_FORMAT_VERSION.to_le_bytes());
    out.extend_from_slice(&(kind as u32).to_le_bytes());
    out.extend_from_slice(&cache_aligned_offset.to_le_bytes());
    out.extend_from_slice(&stable_id.0.to_le_bytes());
    out.extend_from_slice(&payload_len.to_le_bytes());
    out.extend_from_slice(&checksum.to_le_bytes());
    out.extend_from_slice(&[0u8; 16]);
    debug_assert_eq!(out.len(), 64);
    out.extend_from_slice(payload);
    out
}

/// Zero-copy view into an in-memory or memory-mapped `.mrk` asset (`AST-002`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MappedMrkView<'a> {
    pub header: MrkHeader,
    pub payload: &'a [u8],
}

/// Validates the 64-byte cache-line `.mrk` header and returns a zero-copy borrow of `payload`.
///
/// # Errors
/// Returns [`AssetError`] if magic, version, bounds, or optional checksum validation fails.
pub fn map_mrk_slice(bytes: &[u8], verify_checksum: bool) -> Result<MappedMrkView<'_>, AssetError> {
    if bytes.len() < 64 {
        return Err(AssetError::TruncatedHeader {
            actual_bytes: bytes.len(),
        });
    }
    let magic: [u8; 4] = [bytes[0], bytes[1], bytes[2], bytes[3]];
    if magic != MRK_MAGIC {
        return Err(AssetError::InvalidMagic { found: magic });
    }
    let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if version != MRK_FORMAT_VERSION {
        return Err(AssetError::UnsupportedVersion { found: version });
    }
    let kind_raw = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    let kind =
        AssetKind::from_u32(kind_raw).ok_or(AssetError::UnknownAssetKind { raw: kind_raw })?;
    let payload_offset = u64::from(u32::from_le_bytes([
        bytes[12], bytes[13], bytes[14], bytes[15],
    ]));

    let mut id_bytes = [0u8; 16];
    id_bytes.copy_from_slice(&bytes[16..32]);
    let stable_id = StableId(u128::from_le_bytes(id_bytes));

    let mut len_bytes = [0u8; 8];
    len_bytes.copy_from_slice(&bytes[32..40]);
    let payload_len = u64::from_le_bytes(len_bytes);

    let mut hash_bytes = [0u8; 8];
    hash_bytes.copy_from_slice(&bytes[40..48]);
    let payload_fnv64 = u64::from_le_bytes(hash_bytes);

    let start = usize::try_from(payload_offset).unwrap_or(usize::MAX);
    let len = usize::try_from(payload_len).unwrap_or(usize::MAX);
    let end = start
        .checked_add(len)
        .ok_or(AssetError::PayloadOutOfBounds {
            offset: payload_offset,
            len: payload_len,
            file_len: bytes.len(),
        })?;
    if end > bytes.len() {
        return Err(AssetError::PayloadOutOfBounds {
            offset: payload_offset,
            len: payload_len,
            file_len: bytes.len(),
        });
    }

    let payload = &bytes[start..end];
    if verify_checksum {
        let mut hasher = Fnv64Hasher::new();
        hasher.write_bytes(payload);
        let actual = hasher.finish();
        if actual != payload_fnv64 {
            return Err(AssetError::ChecksumMismatch {
                expected: payload_fnv64,
                actual,
            });
        }
    }

    Ok(MappedMrkView {
        header: MrkHeader {
            version,
            kind,
            stable_id,
            payload_offset,
            payload_len,
            payload_fnv64,
        },
        payload,
    })
}

// ============================================================================
// Deterministic GPU Meshlet Clusterizer (`AST-007`, `REN-H01`)
// ============================================================================

/// GPU-ready cluster of up to 64 vertices and 124 triangles with bounding sphere & normal cone (`AST-007`).
#[derive(Clone, Debug, PartialEq)]
pub struct MeshletCluster {
    /// Global vertex indices referenced by this meshlet (`len <= 64`).
    pub unique_vertices: Vec<u32>,
    /// Local micro-indices (`0..unique_vertices.len() as u8`) in triples (`len <= 124 * 3`).
    pub local_triangles: Vec<u8>,
    /// World/object-space bounding sphere center for frustum & Hi-Z occlusion culling.
    pub bound_center: Vec3,
    /// Bounding sphere radius.
    pub bound_radius: f32,
    /// Average triangle normal axis for GPU cluster backface cone culling.
    pub cone_axis: Vec3,
    /// Minimum dot product between `cone_axis` and all triangle normals in the cluster.
    pub cone_cutoff_cos: f32,
}

fn finalize_meshlet_cluster(
    positions: &[Vec3],
    verts: &mut Vec<u32>,
    tris: &mut Vec<u8>,
    normals: &mut Vec<Vec3>,
    map: &mut BTreeMap<u32, u8>,
) -> MeshletCluster {
    let mut min_p = positions[verts[0] as usize];
    let mut max_p = min_p;
    for &v_idx in verts.iter() {
        let p = positions[v_idx as usize];
        min_p = min_p.min(p);
        max_p = max_p.max(p);
    }
    let center = (min_p + max_p) * 0.5;
    let mut radius = 0.0_f32;
    for &v_idx in verts.iter() {
        radius = radius.max(positions[v_idx as usize].distance(center));
    }

    let mut avg_n = Vec3::ZERO;
    for &n in normals.iter() {
        avg_n += n;
    }
    let cone_axis = avg_n.normalize_or_zero();
    let cone_cutoff_cos = if cone_axis == Vec3::ZERO {
        -1.0
    } else {
        normals
            .iter()
            .fold(1.0_f32, |acc, &n| acc.min(cone_axis.dot(n)))
    };

    let cluster = MeshletCluster {
        unique_vertices: std::mem::take(verts),
        local_triangles: std::mem::take(tris),
        bound_center: center,
        bound_radius: radius,
        cone_axis,
        cone_cutoff_cos,
    };
    normals.clear();
    map.clear();
    cluster
}

/// Deterministically partitions an indexed triangle mesh into bounded [`MeshletCluster`]s (`AST-007`).
///
/// # Errors
/// Returns [`AssetError`] if `indices.len()` is not a multiple of 3 or any index is out of bounds.
pub fn build_meshlets(
    positions: &[Vec3],
    indices: &[u32],
) -> Result<Vec<MeshletCluster>, AssetError> {
    if indices.len() % 3 != 0 {
        return Err(AssetError::InvalidTriangleCount {
            index_count: indices.len(),
        });
    }
    for &idx in indices {
        if idx as usize >= positions.len() {
            return Err(AssetError::VertexIndexOutOfBounds {
                index: idx,
                vertex_count: positions.len(),
            });
        }
    }
    if indices.is_empty() {
        return Ok(Vec::new());
    }

    let mut clusters = Vec::new();
    let mut current_verts: Vec<u32> = Vec::with_capacity(MAX_MESHLET_VERTICES);
    let mut global_to_local: BTreeMap<u32, u8> = BTreeMap::new();
    let mut current_tris: Vec<u8> = Vec::with_capacity(MAX_MESHLET_TRIANGLES * 3);
    let mut tri_normals: Vec<Vec3> = Vec::with_capacity(MAX_MESHLET_TRIANGLES);

    for tri in indices.chunks_exact(3) {
        let new_verts_needed = tri
            .iter()
            .filter(|&&v| !global_to_local.contains_key(&v))
            .count();

        if !current_tris.is_empty()
            && (current_verts.len() + new_verts_needed > MAX_MESHLET_VERTICES
                || current_tris.len() / 3 >= MAX_MESHLET_TRIANGLES)
        {
            clusters.push(finalize_meshlet_cluster(
                positions,
                &mut current_verts,
                &mut current_tris,
                &mut tri_normals,
                &mut global_to_local,
            ));
        }

        for &global_idx in tri {
            let local_idx = if let Some(&existing) = global_to_local.get(&global_idx) {
                existing
            } else {
                let next_local = current_verts.len() as u8;
                current_verts.push(global_idx);
                global_to_local.insert(global_idx, next_local);
                next_local
            };
            current_tris.push(local_idx);
        }

        let p0 = positions[tri[0] as usize];
        let p1 = positions[tri[1] as usize];
        let p2 = positions[tri[2] as usize];
        tri_normals.push((p1 - p0).cross(p2 - p0).normalize_or_zero());
    }

    if !current_tris.is_empty() {
        clusters.push(finalize_meshlet_cluster(
            positions,
            &mut current_verts,
            &mut current_tris,
            &mut tri_normals,
            &mut global_to_local,
        ));
    }

    Ok(clusters)
}

// ============================================================================
// Incremental Cooker Manifest & Hot-Reload Tracker (`AST-004`..`AST-006`)
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CookedAssetEntry {
    pub stable_id: StableId,
    pub source_path: String,
    pub content_fnv64: u64,
    pub settings_fnv64: u64,
    pub reload_generation: u32,
}

/// Tracks content + settings hashes so the cooker rebuilds only changed assets (`AST-005`, `AST-006`).
#[derive(Clone, Debug, Default)]
pub struct CookManifest {
    entries: BTreeMap<StableId, CookedAssetEntry>,
}

impl CookManifest {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[must_use]
    pub fn needs_recook(
        &self,
        source_path: &str,
        source_bytes: &[u8],
        settings_fnv64: u64,
    ) -> bool {
        let id = StableId::from_path(source_path);
        let Some(existing) = self.entries.get(&id) else {
            return true;
        };
        let mut h = Fnv64Hasher::new();
        h.write_bytes(source_bytes);
        existing.content_fnv64 != h.finish() || existing.settings_fnv64 != settings_fnv64
    }

    /// Records a cooked asset and increments its `reload_generation` for dev hot-reload (`AST-006`).
    pub fn record_cooked(
        &mut self,
        source_path: impl Into<String>,
        source_bytes: &[u8],
        settings_fnv64: u64,
    ) -> CookedAssetEntry {
        let path = source_path.into();
        let stable_id = StableId::from_path(&path);
        let mut h = Fnv64Hasher::new();
        h.write_bytes(source_bytes);
        let content_fnv64 = h.finish();

        let next_gen = self
            .entries
            .get(&stable_id)
            .map_or(1, |prev| prev.reload_generation.saturating_add(1));

        let entry = CookedAssetEntry {
            stable_id,
            source_path: path,
            content_fnv64,
            settings_fnv64,
            reload_generation: next_gen,
        };
        self.entries.insert(stable_id, entry.clone());
        entry
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mrk_container_maps_zero_copy_and_catches_corruption() {
        let id = StableId::from_path("meshes/citadel_arch.gltf");
        let payload = [10u8, 20, 30, 40, 50, 60, 70, 80];
        let mut blob = pack_mrk_container(AssetKind::MeshletClusterSet, id, &payload);

        let view = map_mrk_slice(&blob, true).unwrap();
        assert_eq!(view.header.stable_id, id);
        assert_eq!(view.header.payload_offset, 64);
        assert_eq!(view.payload, &payload);

        // Flip one payload bit -> checksum verification must reject it!
        blob[66] ^= 0xFF;
        assert!(matches!(
            map_mrk_slice(&blob, true),
            Err(AssetError::ChecksumMismatch { .. })
        ));
    }

    #[test]
    fn meshlet_clusterizer_respects_64_vertex_limit_and_computes_bounds() {
        // Generate a 10x10 grid (121 vertices, 200 triangles) -> must split into multiple <=64v clusters!
        let mut positions = Vec::new();
        for z in 0..=10 {
            for x in 0..=10 {
                positions.push(Vec3::new(x as f32, 0.0, z as f32));
            }
        }
        let mut indices = Vec::new();
        for z in 0..10u32 {
            for x in 0..10u32 {
                let i0 = z * 11 + x;
                let i1 = i0 + 1;
                let i2 = i0 + 11;
                let i3 = i2 + 1;
                indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
            }
        }

        let clusters = build_meshlets(&positions, &indices).unwrap();
        assert!(clusters.len() >= 2);
        let total_tris: usize = clusters.iter().map(|c| c.local_triangles.len() / 3).sum();
        assert_eq!(total_tris, 200);
        for c in &clusters {
            assert!(c.unique_vertices.len() <= MAX_MESHLET_VERTICES);
            assert!(c.local_triangles.len() / 3 <= MAX_MESHLET_TRIANGLES);
            assert!(c.bound_radius > 0.0);
            // Coplanar +Y grid triangles have tight normal cone (+Y, cutoff ~1.0).
            assert!((c.cone_axis.y - 1.0).abs() < 1e-4);
            assert!(c.cone_cutoff_cos > 0.99);
        }
    }

    #[test]
    fn incremental_cook_manifest_rebuilds_only_when_source_or_settings_change() {
        let mut manifest = CookManifest::new();
        assert!(manifest.needs_recook("textures/stone.png", b"v1", 100));
        let e1 = manifest.record_cooked("textures/stone.png", b"v1", 100);
        assert_eq!(e1.reload_generation, 1);
        assert!(!manifest.needs_recook("textures/stone.png", b"v1", 100));
        assert!(manifest.needs_recook("textures/stone.png", b"v2", 100));

        let e2 = manifest.record_cooked("textures/stone.png", b"v2", 100);
        assert_eq!(e2.reload_generation, 2);
    }

    #[test]
    fn wav_pcm16_glb_and_bc1_codecs_roundtrip_cleanly() {
        let pcm_in = [0.0f32, 0.5, -0.5, 0.95];
        let wav = encode_wav_pcm16(48_000, 2, &pcm_in);
        let decoded = decode_wav_pcm16(&wav).unwrap();
        assert_eq!(decoded.sample_rate_hz, 48_000);
        assert_eq!(decoded.channels, 2);
        assert!((decoded.samples[1] - 0.5).abs() < 1e-3);

        let rgba = [255u8; 4 * 4 * 4];
        let bc1 = compress_rgba8_to_bc1(4, 4, &rgba).unwrap();
        assert_eq!(bc1.len(), 8);

        let json_bytes = br#"{"asset":{"version":"2.0"}} "#;
        let mut glb = Vec::new();
        glb.extend_from_slice(b"glTF");
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&(20 + json_bytes.len() as u32).to_le_bytes());
        glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
        glb.extend_from_slice(json_bytes);
        let chunks = parse_glb_chunks(&glb).unwrap();
        assert_eq!(chunks.json, json_bytes);
    }

    #[test]
    fn full_glb_mesh_extractor_png_deflate_mipmaps_and_bc7_mode6_roundtrip() {
        use monorok_core::Vec2;

        // 1. Full glTF 2.0 `.glb` encode -> extract -> meshlet binary round-trip (`AST-001`, `AST-007`).
        let src_mesh = ExtractedGlbMesh {
            positions: vec![
                Vec3::new(-1.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(1.0, 2.0, 0.0),
                Vec3::new(-1.0, 2.0, 0.0),
            ],
            normals: vec![Vec3::Z; 4],
            uvs: vec![
                Vec2::new(0.0, 0.0),
                Vec2::new(1.0, 0.0),
                Vec2::new(1.0, 1.0),
                Vec2::new(0.0, 1.0),
            ],
            joint_indices: Vec::new(),
            joint_weights: Vec::new(),
            indices: vec![0, 1, 2, 0, 2, 3],
        };
        let glb_blob = encode_glb_mesh(&src_mesh);
        let decoded_mesh = extract_glb_mesh(&glb_blob).unwrap();
        assert_eq!(decoded_mesh.positions, src_mesh.positions);
        assert_eq!(decoded_mesh.normals, src_mesh.normals);
        assert_eq!(decoded_mesh.uvs, src_mesh.uvs);
        assert_eq!(decoded_mesh.indices, src_mesh.indices);

        let clusters = build_meshlets(&decoded_mesh.positions, &decoded_mesh.indices).unwrap();
        let packed_clusters = pack_meshlet_set_binary(&clusters);
        let unpacked_clusters = unpack_meshlet_set_binary(&packed_clusters).unwrap();
        assert_eq!(clusters, unpacked_clusters);

        // 2. PNG encode -> RFC 1950/1951 inflate + scanline reconstruct -> mipmap chain -> BC7 Mode 6!
        let mut gradient = Vec::with_capacity(8 * 8 * 4);
        for y in 0..8u8 {
            for x in 0..8u8 {
                gradient.extend_from_slice(&[x * 30, y * 30, 180, 255]);
            }
        }
        let png = encode_rgba8_to_png(8, 8, &gradient).unwrap();
        let decoded_png = decode_png_to_rgba8(&png).unwrap();
        assert_eq!(decoded_png.width, 8);
        assert_eq!(decoded_png.height, 8);
        assert_eq!(decoded_png.rgba, gradient);

        let mips = generate_rgba8_mip_chain(8, 8, &decoded_png.rgba).unwrap();
        assert_eq!(mips.len(), 4); // 8x8 -> 4x4 -> 2x2 -> 1x1
        assert_eq!((mips[3].width, mips[3].height), (1, 1));

        // Verify BC7 Mode 6 block accuracy on a solid/gradient 4x4 block.
        let mut block_rgba = [0u8; 4 * 4 * 4];
        for (i, px) in block_rgba.chunks_exact_mut(4).enumerate() {
            let v = (i as u8) * 16;
            px.copy_from_slice(&[v, v, v, 255]);
        }
        let bc7 = compress_rgba8_to_bc7_mode6(4, 4, &block_rgba).unwrap();
        assert_eq!(bc7.len(), 16);
        let mut block16 = [0u8; 16];
        block16.copy_from_slice(&bc7);
        let recon = decode_bc7_mode6_block(&block16);
        for (i, texel) in recon.iter().enumerate() {
            let expected = (i as i32) * 16;
            assert!((i32::from(texel[0]) - expected).abs() <= 4);
            assert!(texel[3] >= 250);
        }

        let (mrk_tex, mip_count) =
            cook_png_to_mipmapped_bc7_mrk(StableId::from_path("tex/stone.png"), &png).unwrap();
        assert_eq!(mip_count, 4);
        let mapped = map_mrk_slice(&mrk_tex, true).unwrap();
        assert_eq!(mapped.header.kind, AssetKind::CompressedTextureBc);

        // 3. LZ4 `.mrkpak` pack archive & priority mip streaming queue (`AST-008`, `AST-009`).
        let mut pack = MrkPackBuilder::new();
        let id_rep = StableId::from_path("meshes/repeated_wall.mrk");
        let repetitive = vec![42u8; 4096];
        pack.add_asset(id_rep, repetitive.clone(), true);
        let pak_bytes = pack.build();
        assert!(pak_bytes.len() < repetitive.len());
        let archive = MrkPackArchive::open(&pak_bytes).unwrap();
        assert_eq!(archive.extract(id_rep).unwrap(), repetitive);

        let mut stream_q = AsyncStreamingQueue::new();
        let id_far = StableId::from_path("tex/far.mrk");
        let id_near = StableId::from_path("tex/near.mrk");
        stream_q.enqueue(id_far, 2, 0.05);
        stream_q.enqueue(id_near, 0, 0.85);
        assert_eq!(stream_q.pop_highest_priority().unwrap().asset_id, id_near);

        // 4. Radiance `.hdr` RGBE roundtrip & `BC6H` UF16 HDR skybox compression (`AST-001`, `AST-003`).
        let hdr_px = vec![Vec3::new(12.5, 4.0, 0.75); 16];
        let rgbe = encode_radiance_hdr(4, 4, &hdr_px);
        let (hw, hh, decoded_hdr) = decode_radiance_hdr(&rgbe).unwrap();
        assert_eq!((hw, hh), (4, 4));
        assert!((decoded_hdr[0].x - 12.5).abs() < 0.25);
        let bc6h = compress_hdr_to_bc6h_uf16(4, 4, &decoded_hdr);
        assert_eq!(bc6h.len(), 16);
        assert!((uf16_bits_to_f32(f32_to_uf16_bits(12.5)) - 12.5).abs() < 0.02);
    }

    #[test]
    fn gltf_scene_skin_anim_jpeg_idct_and_ogg_adpcm_crc32_roundtrip() {
        use monorok_core::{Vec2, Vec4};

        // 1. Multi-node glTF 2.0 scene + PBR material + skin + animation clip (`AST-001`, `ANIM-001`).
        let mesh = ExtractedGlbMesh {
            positions: vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
            ],
            normals: vec![Vec3::Z; 3],
            uvs: vec![Vec2::ZERO; 3],
            joint_indices: Vec::new(),
            joint_weights: Vec::new(),
            indices: vec![0, 1, 2],
        };
        let mat = GlbPbrMaterial {
            name: "ObsidianGold".to_string(),
            base_color_factor: Vec4::new(0.95, 0.78, 0.22, 1.0),
            metallic_factor: 0.9,
            roughness_factor: 0.25,
            emissive_factor: Vec3::ZERO,
        };
        let glb = encode_glb_skinned_scene(&mesh, &mat);
        let scene = extract_glb_scene(&glb).unwrap();
        assert_eq!(scene.nodes.len(), 3);
        assert_eq!(scene.materials[0].name, "ObsidianGold");
        assert!((scene.materials[0].metallic_factor - 0.9).abs() < 1e-4);
        assert_eq!(scene.skins[0].joints, vec![1, 2]);
        assert!((scene.skins[0].inverse_bind_matrices[1].cols[3][1] + 1.0).abs() < 1e-4);
        assert_eq!(scene.animations[0].name, "Walk");
        assert!((scene.animations[0].channels[0].translations[1].x - 1.5).abs() < 1e-4);

        // 2. Baseline JPEG (`SOF0`/`DQT`/`DHT`/`SOS` 8x8 FDCT -> IDCT) + BC7 `.mrk` cook (`AST-001`).
        let mut img = vec![0u8; 8 * 8 * 4];
        for px in img.chunks_exact_mut(4) {
            px.copy_from_slice(&[200, 120, 60, 255]);
        }
        let jpg = encode_rgba8_to_jpeg(8, 8, &img, 92).unwrap();
        let dec_jpg = decode_jpeg_to_rgba8(&jpg).unwrap();
        assert_eq!((dec_jpg.width, dec_jpg.height), (8, 8));
        assert!((i32::from(dec_jpg.rgba[0]) - 200).abs() <= 4);
        assert!((i32::from(dec_jpg.rgba[1]) - 120).abs() <= 4);
        assert!((i32::from(dec_jpg.rgba[2]) - 60).abs() <= 4);
        let (mrk_jpg, mips) =
            cook_jpeg_to_mipmapped_bc7_mrk(StableId::from_path("tex/brick.jpg"), &jpg).unwrap();
        assert_eq!(mips, 4);
        assert_eq!(
            map_mrk_slice(&mrk_jpg, true).unwrap().header.kind,
            AssetKind::CompressedTextureBc
        );

        // 3. `OggS` CRC-32 (`0x04C11DB7`) framing + 4:1 IMA-ADPCM audio stream (`AUD-004`).
        let sine: Vec<f32> = (0..512).map(|i| ((i as f32) * 0.08).sin() * 0.65).collect();
        let mut ogg = encode_ogg_adpcm(48_000, 1, &sine, 0xCAFE_1234);
        assert!(ogg.len() < sine.len() * 2);
        let dec_ogg = decode_ogg_audio(&ogg).unwrap();
        assert_eq!(dec_ogg.sample_rate_hz, 48_000);
        assert_eq!(dec_ogg.samples.len(), sine.len());
        let rmse = (sine
            .iter()
            .zip(&dec_ogg.samples)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            / (sine.len() as f32))
            .sqrt();
        assert!(rmse < 0.05);

        // Flip one payload bit -> `OggS` CRC-32 must reject corruption!
        let last = ogg.len() - 1;
        ogg[last] ^= 0x40;
        assert!(matches!(
            decode_ogg_audio(&ogg),
            Err(AssetError::ChecksumMismatch { .. })
        ));

        // 4. Multi-format WAV (`32-bit IEEE float` stereo `24 kHz` -> `48 kHz` mono Hermite resampler).
        let mut wav_f32 = Vec::new();
        let stereo_samples: [f32; 8] = [0.5, -0.5, 0.8, 0.2, -0.4, -0.4, 0.0, 0.6];
        let data_len = (stereo_samples.len() * 4) as u32;
        wav_f32.extend_from_slice(b"RIFF");
        wav_f32.extend_from_slice(&(36u32 + data_len).to_le_bytes());
        wav_f32.extend_from_slice(b"WAVEfmt ");
        wav_f32.extend_from_slice(&16u32.to_le_bytes());
        wav_f32.extend_from_slice(&3u16.to_le_bytes()); // WAVE_FORMAT_IEEE_FLOAT
        wav_f32.extend_from_slice(&2u16.to_le_bytes()); // Stereo
        wav_f32.extend_from_slice(&24_000u32.to_le_bytes());
        wav_f32.extend_from_slice(&(24_000u32 * 8).to_le_bytes());
        wav_f32.extend_from_slice(&8u16.to_le_bytes());
        wav_f32.extend_from_slice(&32u16.to_le_bytes());
        wav_f32.extend_from_slice(b"data");
        wav_f32.extend_from_slice(&data_len.to_le_bytes());
        for s in stereo_samples {
            wav_f32.extend_from_slice(&s.to_le_bytes());
        }
        let dec_wav = decode_wav_any(&wav_f32).unwrap();
        assert_eq!(dec_wav.channels, 2);
        assert_eq!(dec_wav.sample_rate_hz, 24_000);
        let mono_48k = downmix_and_resample_mono(&dec_wav, 48_000);
        // 4 stereo frames at 24 kHz -> 8 mono frames at 48 kHz; frame 0 `(0.5 + -0.5)/2 = 0.0`!
        assert_eq!(mono_48k.len(), 8);
        assert!(mono_48k[0].abs() < 1e-5);
        assert!((mono_48k[2] - 0.5).abs() < 0.15);
    }
}
