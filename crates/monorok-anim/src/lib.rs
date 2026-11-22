#![forbid(unsafe_code)]
//! `monorok-anim`: Skeletal hierarchies (`ANIM-001`), data-oriented pose sampling and
//! crossfade blending (`ANIM-002`), dual-buffer current/previous-frame vertex skinning for
//! Visibility Buffer & ray-tracing motion vectors (`ANIM-003`, `REN-008`), and analytical
//! Two-Bone Inverse Kinematics (`ANIM-004`).

use std::error::Error;
use std::fmt;

use monorok_core::{Mat4, Quat, Vec3};
use monorok_ecs::Transform;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BoneId(pub u16);

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AnimError {
    ParentMustPrecedeChild {
        bone_index: usize,
        parent_index: usize,
    },
    PoseLengthMismatch {
        expected: usize,
        actual: usize,
    },
}

impl fmt::Display for AnimError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ParentMustPrecedeChild {
                bone_index,
                parent_index,
            } => write!(
                f,
                "invalid skeleton order: bone {bone_index} references parent {parent_index} >= {bone_index}"
            ),
            Self::PoseLengthMismatch { expected, actual } => write!(
                f,
                "pose joint count ({actual}) does not match skeleton bone count ({expected})"
            ),
        }
    }
}

impl Error for AnimError {}

#[derive(Clone, Debug)]
pub struct Joint {
    pub name: String,
    pub parent: Option<BoneId>,
    pub rest_local: Transform,
    pub inverse_bind: Mat4,
}

/// Topologically ordered skeletal hierarchy (`parent < child`) enabling single-pass forward kinematics (`ANIM-001`).
#[derive(Clone, Debug, Default)]
pub struct Skeleton {
    joints: Vec<Joint>,
}

impl Skeleton {
    #[must_use]
    pub const fn new() -> Self {
        Self { joints: Vec::new() }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.joints.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.joints.is_empty()
    }

    #[must_use]
    pub fn joints(&self) -> &[Joint] {
        &self.joints
    }

    /// Appends a joint in topological order (`parent` must already exist in `self`).
    ///
    /// # Errors
    /// Returns [`AnimError::ParentMustPrecedeChild`] if `parent >= self.len()`.
    pub fn add_joint(
        &mut self,
        name: impl Into<String>,
        parent: Option<BoneId>,
        rest_local: Transform,
        inverse_bind: Mat4,
    ) -> Result<BoneId, AnimError> {
        let idx = self.joints.len();
        if let Some(p) = parent {
            if p.0 as usize >= idx {
                return Err(AnimError::ParentMustPrecedeChild {
                    bone_index: idx,
                    parent_index: p.0 as usize,
                });
            }
        }
        self.joints.push(Joint {
            name: name.into(),
            parent,
            rest_local,
            inverse_bind,
        });
        Ok(BoneId(idx as u16))
    }

    #[must_use]
    pub fn rest_pose(&self) -> Vec<Transform> {
        self.joints.iter().map(|j| j.rest_local).collect()
    }

    /// Evaluates model-space transforms and final skinning matrices (`model * inverse_bind`) (`ANIM-002`).
    ///
    /// # Errors
    /// Returns [`AnimError::PoseLengthMismatch`] if `local_pose.len() != self.len()`.
    pub fn evaluate_skinning_palette(
        &self,
        local_pose: &[Transform],
        out_model_pose: &mut Vec<Transform>,
        out_skin_matrices: &mut Vec<Mat4>,
    ) -> Result<(), AnimError> {
        if local_pose.len() != self.joints.len() {
            return Err(AnimError::PoseLengthMismatch {
                expected: self.joints.len(),
                actual: local_pose.len(),
            });
        }
        out_model_pose.clear();
        out_skin_matrices.clear();
        out_model_pose.reserve(self.joints.len());
        out_skin_matrices.reserve(self.joints.len());

        for (idx, joint) in self.joints.iter().enumerate() {
            let local = local_pose[idx];
            let model = match joint.parent {
                Some(pid) => out_model_pose[pid.0 as usize].mul_transform(&local),
                None => local,
            };
            out_model_pose.push(model);
            out_skin_matrices.push(model.to_matrix() * joint.inverse_bind);
        }
        Ok(())
    }
}

// ============================================================================
// Keyframe Clips & Crossfade Pose Blending (`ANIM-001`, `ANIM-002`)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Keyframe<T> {
    pub time_sec: f32,
    pub value: T,
}

#[derive(Clone, Debug, Default)]
pub struct BoneTrack {
    pub bone: BoneId,
    pub translations: Vec<Keyframe<Vec3>>,
    pub rotations: Vec<Keyframe<Quat>>,
}

#[derive(Clone, Debug)]
pub struct AnimationClip {
    pub name: String,
    pub duration_sec: f32,
    pub tracks: Vec<BoneTrack>,
}

impl AnimationClip {
    #[must_use]
    pub fn new(name: impl Into<String>, duration_sec: f32) -> Self {
        Self {
            name: name.into(),
            duration_sec: duration_sec.max(1e-4),
            tracks: Vec::new(),
        }
    }

    fn sample_vec3(keys: &[Keyframe<Vec3>], t: f32, fallback: Vec3) -> Vec3 {
        if keys.is_empty() {
            return fallback;
        }
        if t <= keys[0].time_sec {
            return keys[0].value;
        }
        let last = keys.len() - 1;
        if t >= keys[last].time_sec {
            return keys[last].value;
        }
        for pair in keys.windows(2) {
            if t >= pair[0].time_sec && t <= pair[1].time_sec {
                let span = (pair[1].time_sec - pair[0].time_sec).max(1e-6);
                return pair[0]
                    .value
                    .lerp(pair[1].value, (t - pair[0].time_sec) / span);
            }
        }
        fallback
    }

    fn sample_quat(keys: &[Keyframe<Quat>], t: f32, fallback: Quat) -> Quat {
        if keys.is_empty() {
            return fallback;
        }
        if t <= keys[0].time_sec {
            return keys[0].value;
        }
        let last = keys.len() - 1;
        if t >= keys[last].time_sec {
            return keys[last].value;
        }
        for pair in keys.windows(2) {
            if t >= pair[0].time_sec && t <= pair[1].time_sec {
                let span = (pair[1].time_sec - pair[0].time_sec).max(1e-6);
                return pair[0]
                    .value
                    .slerp(pair[1].value, (t - pair[0].time_sec) / span);
            }
        }
        fallback
    }

    /// Samples the clip at `time_sec` into `out_local_pose` initialized from `skeleton.rest_pose()`.
    pub fn sample(
        &self,
        skeleton: &Skeleton,
        time_sec: f32,
        looping: bool,
        out_local: &mut Vec<Transform>,
    ) {
        out_local.clear();
        out_local.extend(skeleton.joints().iter().map(|j| j.rest_local));
        let t = if looping {
            time_sec.rem_euclid(self.duration_sec)
        } else {
            time_sec.clamp(0.0, self.duration_sec)
        };

        for track in &self.tracks {
            let idx = track.bone.0 as usize;
            if let Some(slot) = out_local.get_mut(idx) {
                slot.position = Self::sample_vec3(&track.translations, t, slot.position);
                slot.rotation = Self::sample_quat(&track.rotations, t, slot.rotation);
            }
        }
    }
}

/// Blends `pose_a` and `pose_b` by `weight` in `[0.0, 1.0]` (`ANIM-002`).
pub fn blend_local_poses(
    pose_a: &[Transform],
    pose_b: &[Transform],
    weight: f32,
    out_blended: &mut Vec<Transform>,
) {
    let count = pose_a.len().min(pose_b.len());
    out_blended.clear();
    out_blended.reserve(count);
    for i in 0..count {
        out_blended.push(pose_a[i].interpolate(&pose_b[i], weight));
    }
}

// ============================================================================
// Analytical Two-Bone Inverse Kinematics (`ANIM-004`)
// ============================================================================

/// Computes exact Two-Bone IK mid-joint (`elbow` / `knee`) and end-effector world positions
/// using the law of cosines and `pole_vector` bend plane (`ANIM-004`).
#[must_use]
pub fn solve_two_bone_ik_positions(
    root_pos: Vec3,
    upper_len: f32,
    lower_len: f32,
    target_pos: Vec3,
    pole_hint: Vec3,
) -> (Vec3, Vec3) {
    let l1 = upper_len.max(1e-4);
    let l2 = lower_len.max(1e-4);
    let to_target = target_pos - root_pos;
    let raw_dist = to_target.length();
    let dir = if raw_dist > 1e-5 {
        to_target / raw_dist
    } else {
        Vec3::NEG_Z
    };

    let min_reach = (l1 - l2).abs() + 1e-4;
    let max_reach = (l1 + l2) - 1e-4;
    let clamped_dist = raw_dist.clamp(min_reach, max_reach.max(min_reach));

    // Law of cosines for angle at `root` between `dir` and upper limb segment `l1`.
    let cos_alpha = ((l1 * l1 + clamped_dist * clamped_dist - l2 * l2) / (2.0 * l1 * clamped_dist))
        .clamp(-1.0, 1.0);
    let sin_alpha = (1.0 - cos_alpha * cos_alpha).max(0.0).sqrt();

    let to_pole = pole_hint - root_pos;
    let bend_dir = (to_pole - dir * to_pole.dot(dir)).normalize_or_zero();
    let effective_bend = if bend_dir == Vec3::ZERO {
        if dir.y.abs() < 0.99 {
            Vec3::Y.cross(dir).normalize_or_zero()
        } else {
            Vec3::X
        }
    } else {
        bend_dir
    };

    let mid_pos = root_pos + dir * (l1 * cos_alpha) + effective_bend * (l1 * sin_alpha);
    let end_pos = root_pos + dir * clamped_dist;
    (mid_pos, end_pos)
}

// ============================================================================
// Dual-Buffer Skinned Mesh Stream for Motion Vectors & BLAS Refits (`ANIM-003`, `REN-008`)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkinVertex {
    pub bind_position: Vec3,
    pub bone_indices: [u16; 4],
    pub bone_weights: [f32; 4],
}

/// Maintains both `current_positions` and `previous_positions` so TAA/FSR/RTGI shaders compute
/// exact per-vertex motion vectors on deforming characters (`ANIM-003`, `REN-008`).
#[derive(Clone, Debug, Default)]
pub struct DualSkinnedMeshBuffer {
    pub current_positions: Vec<Vec3>,
    pub previous_positions: Vec<Vec3>,
}

impl DualSkinnedMeshBuffer {
    #[must_use]
    pub fn with_vertex_count(vertex_count: usize) -> Self {
        Self {
            current_positions: vec![Vec3::ZERO; vertex_count],
            previous_positions: vec![Vec3::ZERO; vertex_count],
        }
    }

    /// Rotates `current_positions -> previous_positions` and skins `vertices` using `skin_matrices`.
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
            for lane in 0..4 {
                let w = vtx.bone_weights[lane];
                if w > 0.0 {
                    let mat = skin_matrices
                        .get(vtx.bone_indices[lane] as usize)
                        .copied()
                        .unwrap_or(Mat4::IDENTITY);
                    accum += mat.transform_point3(vtx.bind_position) * w;
                }
            }
            *out_pos = accum;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skeleton_pose_sampling_ik_and_dual_skinning_produce_valid_motion_deltas() {
        let mut skel = Skeleton::new();
        let root = skel
            .add_joint("Pelvis", None, Transform::IDENTITY, Mat4::IDENTITY)
            .unwrap();
        let knee = skel
            .add_joint(
                "Shin",
                Some(root),
                Transform::from_xyz(0.0, 1.0, 0.0),
                Mat4::from_scale_rotation_translation(
                    Vec3::ONE,
                    Quat::IDENTITY,
                    Vec3::new(0.0, -1.0, 0.0),
                ),
            )
            .unwrap();

        let mut clip = AnimationClip::new("Stride", 1.0);
        clip.tracks.push(BoneTrack {
            bone: knee,
            translations: vec![
                Keyframe {
                    time_sec: 0.0,
                    value: Vec3::new(0.0, 1.0, 0.0),
                },
                Keyframe {
                    time_sec: 1.0,
                    value: Vec3::new(2.0, 1.0, 0.0),
                },
            ],
            rotations: Vec::new(),
        });

        let mut local_pose = Vec::new();
        let mut model_pose = Vec::new();
        let mut palette = Vec::new();
        let mut skinned = DualSkinnedMeshBuffer::with_vertex_count(1);
        let verts = [SkinVertex {
            bind_position: Vec3::new(0.0, 1.0, 0.0),
            bone_indices: [knee.0, 0, 0, 0],
            bone_weights: [1.0, 0.0, 0.0, 0.0],
        }];

        clip.sample(&skel, 0.0, false, &mut local_pose);
        skel.evaluate_skinning_palette(&local_pose, &mut model_pose, &mut palette)
            .unwrap();
        skinned.skin_frame(&verts, &palette);

        clip.sample(&skel, 0.5, false, &mut local_pose);
        skel.evaluate_skinning_palette(&local_pose, &mut model_pose, &mut palette)
            .unwrap();
        skinned.skin_frame(&verts, &palette);

        assert!((skinned.previous_positions[0].x - 0.0).abs() < 1e-4);
        assert!((skinned.current_positions[0].x - 1.0).abs() < 1e-4);

        let (mid, end) = solve_two_bone_ik_positions(
            Vec3::ZERO,
            1.0,
            1.0,
            Vec3::new(0.0, -1.4, 0.0),
            Vec3::new(0.0, -0.7, 1.0),
        );
        assert!((mid.distance(Vec3::ZERO) - 1.0).abs() < 1e-3);
        assert!((end.distance(mid) - 1.0).abs() < 1e-3);
        assert!(mid.z > 0.2);
    }
}
