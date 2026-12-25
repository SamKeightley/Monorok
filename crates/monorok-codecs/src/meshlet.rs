//! GPU meshlet clusters and their cooked binary payload (`AST-002`, `AST-007`).
//!
//! glTF parsing does not use this module. The `.mrk` container that wraps the payload lives in
//! `monorok-assets`.

use monorok_core::Vec3;

use crate::AssetError;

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

fn read_f32_le(bytes: &[u8]) -> f32 {
    f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

/// Serializes a slice of [`MeshletCluster`]s into a deterministic binary payload for `.mrk` files.
#[must_use]
pub fn pack_meshlet_set_binary(clusters: &[MeshletCluster]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&(clusters.len() as u32).to_le_bytes());
    for c in clusters {
        for f in [
            c.bound_center.x,
            c.bound_center.y,
            c.bound_center.z,
            c.bound_radius,
            c.cone_axis.x,
            c.cone_axis.y,
            c.cone_axis.z,
            c.cone_cutoff_cos,
        ] {
            out.extend_from_slice(&f.to_le_bytes());
        }
        out.extend_from_slice(&(c.unique_vertices.len() as u32).to_le_bytes());
        out.extend_from_slice(&(c.local_triangles.len() as u32).to_le_bytes());
        for &v in &c.unique_vertices {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&c.local_triangles);
        while out.len() % 4 != 0 {
            out.push(0);
        }
    }
    out
}

const MIN_CLUSTER_BYTES: usize = 40;
const MAX_MESHLET_CLUSTERS: usize = 1_048_576;

/// Unpacks a [`MeshletCluster`] set from a cooked `.mrk` `MeshletClusterSet` payload.
///
/// # Errors
/// Returns [`AssetError::TruncatedHeader`] or [`AssetError::PayloadOutOfBounds`] if the buffer is
/// truncated or declares more clusters/bytes than present.
pub fn unpack_meshlet_set_binary(bytes: &[u8]) -> Result<Vec<MeshletCluster>, AssetError> {
    if bytes.len() < 4 {
        return Err(AssetError::TruncatedHeader {
            actual_bytes: bytes.len(),
        });
    }
    let count = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
    let max_possible = (bytes.len() - 4) / MIN_CLUSTER_BYTES;
    if count > MAX_MESHLET_CLUSTERS || count > max_possible {
        return Err(AssetError::PayloadOutOfBounds {
            offset: 4,
            len: (count as u64).saturating_mul(MIN_CLUSTER_BYTES as u64),
            file_len: bytes.len(),
        });
    }
    let mut cursor = 4usize;
    let mut clusters = Vec::with_capacity(count);

    for _ in 0..count {
        let Some(header_end) = cursor.checked_add(MIN_CLUSTER_BYTES) else {
            return Err(AssetError::PayloadOutOfBounds {
                offset: cursor as u64,
                len: MIN_CLUSTER_BYTES as u64,
                file_len: bytes.len(),
            });
        };
        if header_end > bytes.len() {
            return Err(AssetError::PayloadOutOfBounds {
                offset: cursor as u64,
                len: MIN_CLUSTER_BYTES as u64,
                file_len: bytes.len(),
            });
        }
        let rf = |off: usize| read_f32_le(&bytes[cursor + off..cursor + off + 4]);
        let bound_center = Vec3::new(rf(0), rf(4), rf(8));
        let bound_radius = rf(12);
        let cone_axis = Vec3::new(rf(16), rf(20), rf(24));
        let cone_cutoff_cos = rf(28);
        let v_len = u32::from_le_bytes([
            bytes[cursor + 32],
            bytes[cursor + 33],
            bytes[cursor + 34],
            bytes[cursor + 35],
        ]) as usize;
        let t_len = u32::from_le_bytes([
            bytes[cursor + 36],
            bytes[cursor + 37],
            bytes[cursor + 38],
            bytes[cursor + 39],
        ]) as usize;
        cursor = header_end;

        let err_oob = |len: u64| AssetError::PayloadOutOfBounds {
            offset: cursor as u64,
            len,
            file_len: bytes.len(),
        };
        let v_bytes = v_len
            .checked_mul(4)
            .ok_or_else(|| err_oob((v_len as u64).saturating_mul(4)))?;
        let payload_bytes = v_bytes
            .checked_add(t_len)
            .ok_or_else(|| err_oob((v_bytes as u64).saturating_add(t_len as u64)))?;
        let payload_end = cursor
            .checked_add(payload_bytes)
            .ok_or_else(|| err_oob(payload_bytes as u64))?;
        if payload_end > bytes.len() {
            return Err(err_oob(payload_bytes as u64));
        }
        let unique_vertices: Vec<u32> = bytes[cursor..cursor + v_bytes]
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        cursor += v_bytes;

        let local_triangles = bytes[cursor..cursor + t_len].to_vec();
        cursor += t_len;
        while cursor % 4 != 0 && cursor < bytes.len() {
            cursor += 1;
        }

        clusters.push(MeshletCluster {
            unique_vertices,
            local_triangles,
            bound_center,
            bound_radius,
            cone_axis,
            cone_cutoff_cos,
        });
    }
    Ok(clusters)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unpack_meshlet_set_rejects_huge_count_and_overflowing_vertex_len() {
        assert!(matches!(
            unpack_meshlet_set_binary(&[0xFF, 0xFF, 0xFF, 0xFF]),
            Err(AssetError::PayloadOutOfBounds { .. })
        ));

        let mut crafted = Vec::with_capacity(44);
        crafted.extend_from_slice(&1u32.to_le_bytes());
        crafted.extend_from_slice(&[0u8; 32]);
        crafted.extend_from_slice(&u32::MAX.to_le_bytes()); // v_len
        crafted.extend_from_slice(&0u32.to_le_bytes()); // t_len
        assert!(matches!(
            unpack_meshlet_set_binary(&crafted),
            Err(AssetError::PayloadOutOfBounds { .. })
        ));
    }
}
