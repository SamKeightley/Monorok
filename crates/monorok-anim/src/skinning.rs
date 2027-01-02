//! Dual-buffer CPU skinning for motion vectors & BLAS refits (ANIM-003, REN-008),
//! and parallel skeletal rig batch evaluation (JOB-001, DET-004).

use monorok_core::{Mat4, Vec3};
use monorok_ecs::Transform;

use crate::blending::AnimationClip;
use crate::skeleton::Skeleton;

// ============================================================================
// Dual-Buffer Skinned Mesh Stream for Motion Vectors & BLAS Refits (`ANIM-003`, `REN-008`)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkinVertex {
    pub bind_position: Vec3,
    pub bone_indices: [u16; 4],
    pub bone_weights: [f32; 4],
}

/// Maintains both `current_positions` and `previous_positions` (plus optional `current_normals`)
/// so TAA/FSR/RTGI shaders compute exact per-vertex motion vectors on deforming characters
/// (`ANIM-003`, `REN-008`).
#[derive(Clone, Debug, Default)]
pub struct DualSkinnedMeshBuffer {
    pub current_positions: Vec<Vec3>,
    pub previous_positions: Vec<Vec3>,
    pub current_normals: Vec<Vec3>,
}

impl DualSkinnedMeshBuffer {
    #[must_use]
    pub fn with_vertex_count(vertex_count: usize) -> Self {
        Self {
            current_positions: vec![Vec3::ZERO; vertex_count],
            previous_positions: vec![Vec3::ZERO; vertex_count],
            current_normals: vec![Vec3::Y; vertex_count],
        }
    }

    /// Rotates `current_positions -> previous_positions` and skins `vertices` using `skin_matrices`.
    ///
    /// Normalizes positive bone weights and preserves `bind_position` on zero-weight vertices
    /// instead of collapsing them to `Vec3::ZERO`.
    pub fn skin_frame(&mut self, vertices: &[SkinVertex], skin_matrices: &[Mat4]) {
        if self.current_positions.len() == vertices.len() {
            self.previous_positions
                .copy_from_slice(&self.current_positions);
        } else {
            self.current_positions.resize(vertices.len(), Vec3::ZERO);
            self.previous_positions.resize(vertices.len(), Vec3::ZERO);
        }

        for (out_pos, vtx) in self.current_positions.iter_mut().zip(vertices.iter()) {
            let mut accum = Vec3::ZERO;
            let mut weight_sum = 0.0_f32;
            for lane in 0..4 {
                let w = vtx.bone_weights[lane];
                if w > 0.0 && w.is_finite() {
                    let mat = skin_matrices
                        .get(vtx.bone_indices[lane] as usize)
                        .copied()
                        .unwrap_or(Mat4::IDENTITY);
                    accum += mat.transform_point3(vtx.bind_position) * w;
                    weight_sum += w;
                }
            }
            *out_pos = if weight_sum > 1.0e-6 {
                accum / weight_sum
            } else {
                vtx.bind_position
            };
        }
    }

    /// Skins both positions (via [`Self::skin_frame`]) and `bind_normals` using the cofactor
    /// (inverse-transpose) of each vertex's blended 3Ã—3 linear skin transform so non-uniform bone
    /// scales and rotations preserve outward unit normals, while zero-weight vertices keep their
    /// normalized bind normal.
    pub fn skin_frame_with_normals(
        &mut self,
        vertices: &[SkinVertex],
        bind_normals: &[Vec3],
        skin_matrices: &[Mat4],
    ) {
        self.skin_frame(vertices, skin_matrices);
        if self.current_normals.len() != vertices.len() {
            self.current_normals.resize(vertices.len(), Vec3::Y);
        }

        for (vi, (out_nrm, vtx)) in self
            .current_normals
            .iter_mut()
            .zip(vertices.iter())
            .enumerate()
        {
            let bind_n = bind_normals.get(vi).copied().unwrap_or(Vec3::Y);
            let mut c0 = Vec3::ZERO;
            let mut c1 = Vec3::ZERO;
            let mut c2 = Vec3::ZERO;
            let mut weight_sum = 0.0_f32;
            for lane in 0..4 {
                let w = vtx.bone_weights[lane];
                if w > 0.0 && w.is_finite() {
                    let mat = skin_matrices
                        .get(vtx.bone_indices[lane] as usize)
                        .copied()
                        .unwrap_or(Mat4::IDENTITY);
                    c0 += Vec3::new(mat.cols[0][0], mat.cols[0][1], mat.cols[0][2]) * w;
                    c1 += Vec3::new(mat.cols[1][0], mat.cols[1][1], mat.cols[1][2]) * w;
                    c2 += Vec3::new(mat.cols[2][0], mat.cols[2][1], mat.cols[2][2]) * w;
                    weight_sum += w;
                }
            }
            if weight_sum <= 1.0e-6 {
                let n = bind_n.normalize_or_zero();
                *out_nrm = if n == Vec3::ZERO { Vec3::Y } else { n };
                continue;
            }
            // Cofactor matrix columns (`det * M^-T`) transform surface normals accurately under non-uniform scale.
            let cof0 = c1.cross(c2);
            let cof1 = c2.cross(c0);
            let cof2 = c0.cross(c1);
            let det = c0.dot(cof0);
            let transformed = if det.abs() > 1.0e-8 {
                let sign = det.signum();
                (cof0 * bind_n.x + cof1 * bind_n.y + cof2 * bind_n.z) * sign
            } else {
                c0 * bind_n.x + c1 * bind_n.y + c2 * bind_n.z
            };
            let n = transformed.normalize_or_zero();
            *out_nrm = if n == Vec3::ZERO {
                let fallback = bind_n.normalize_or_zero();
                if fallback == Vec3::ZERO {
                    Vec3::Y
                } else {
                    fallback
                }
            } else {
                n
            };
        }
    }
}

// ============================================================================
// Parallel Rig Batch Evaluation (`ANIM-002`, `JOB-001`, `DET-004`)
// ============================================================================

/// One skeletal rig evaluation job passed to [`evaluate_rigs_parallel`].
#[derive(Clone, Copy, Debug)]
pub struct RigEvalRequest<'a> {
    pub skeleton: &'a Skeleton,
    pub clip: &'a AnimationClip,
    pub time_sec: f32,
    pub looping: bool,
}

/// Output of [`evaluate_rigs_parallel`] for a single skeletal rig.
#[derive(Clone, Debug, Default)]
pub struct RigEvalOutput {
    pub local_pose: Vec<Transform>,
    pub model_pose: Vec<Transform>,
    pub skin_matrices: Vec<Mat4>,
}

/// Evaluates skeletal pose sampling and forward-kinematics skinning palettes across a batch of
/// rigs in parallel using `pool`, returning outputs in exact canonical input order (`DET-004`).
#[must_use]
pub fn evaluate_rigs_parallel(
    pool: &monorok_core::JobPool,
    requests: &[RigEvalRequest<'_>],
) -> Vec<RigEvalOutput> {
    if requests.is_empty() {
        return Vec::new();
    }
    let chunk_size = (requests.len() / (pool.worker_count() * 2)).clamp(1, 16);
    pool.parallel_map_deterministic(requests, chunk_size, |_idx, req| {
        let mut out = RigEvalOutput {
            local_pose: Vec::with_capacity(req.skeleton.len()),
            model_pose: Vec::with_capacity(req.skeleton.len()),
            skin_matrices: Vec::with_capacity(req.skeleton.len()),
        };
        req.clip
            .sample(req.skeleton, req.time_sec, req.looping, &mut out.local_pose);
        let _ = req.skeleton.evaluate_skinning_palette(
            &out.local_pose,
            &mut out.model_pose,
            &mut out.skin_matrices,
        );
        out
    })
}
