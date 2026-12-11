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

/// Unpacks a [`MeshletCluster`] set from a cooked `.mrk` `MeshletClusterSet` payload.
///
/// # Errors
/// Returns [`AssetError::PayloadOutOfBounds`] if the buffer is truncated.
pub fn unpack_meshlet_set_binary(bytes: &[u8]) -> Result<Vec<MeshletCluster>, AssetError> {
    if bytes.len() < 4 {
        return Err(AssetError::TruncatedHeader {
            actual_bytes: bytes.len(),
        });
    }
    let count = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
    let mut cursor = 4usize;
    let mut clusters = Vec::with_capacity(count);

    for _ in 0..count {
        if cursor + 40 > bytes.len() {
            return Err(AssetError::PayloadOutOfBounds {
                offset: cursor as u64,
                len: 40,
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
        cursor += 40;

        let v_bytes = v_len * 4;
        if cursor + v_bytes + t_len > bytes.len() {
            return Err(AssetError::PayloadOutOfBounds {
                offset: cursor as u64,
                len: (v_bytes + t_len) as u64,
                file_len: bytes.len(),
            });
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
