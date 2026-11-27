#![forbid(unsafe_code)]
//! `monorok-anim`: Skeletal hierarchies (`ANIM-001`), data-oriented pose sampling and
//! crossfade blending (`ANIM-002`), dual-buffer current/previous-frame vertex skinning for
//! Visibility Buffer & ray-tracing motion vectors (`ANIM-003`, `REN-008`), and analytical
//! Two-Bone Inverse Kinematics (`ANIM-004`).

pub mod state_machine;

pub use state_machine::{
    solve_fabrik_chain, AnimNotifyMarker, AnimParamValue, AnimStateMachine, AnimStateMotion,
    AnimStateNode, AnimTransition, GpuSkinDualPalette, GpuSkinVertex, TransitionCondition,
};

use std::error::Error;
use std::fmt;

use monorok_core::{F32x4, Mat4, Quat, Quatx4, Vec3, Vec3x4};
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

/// Blends `pose_a` and `pose_b` by `weight` in `[0.0, 1.0]` (`ANIM-002`), using 4-wide `SoA`
/// `Vec3x4` + `Quatx4` SIMD batches for chunks of 4 joints and exact scalar tail fallback.
pub fn blend_local_poses(
    pose_a: &[Transform],
    pose_b: &[Transform],
    weight: f32,
    out_blended: &mut Vec<Transform>,
) {
    let count = pose_a.len().min(pose_b.len());
    let w_clamped = weight.clamp(0.0, 1.0);
    let w4 = F32x4::splat(w_clamped);
    out_blended.clear();
    out_blended.reserve(count);

    let mut i = 0usize;
    while i + 4 <= count {
        let pa = Vec3x4::from_aos([
            pose_a[i].position,
            pose_a[i + 1].position,
            pose_a[i + 2].position,
            pose_a[i + 3].position,
        ]);
        let pb = Vec3x4::from_aos([
            pose_b[i].position,
            pose_b[i + 1].position,
            pose_b[i + 2].position,
            pose_b[i + 3].position,
        ]);
        let sa = Vec3x4::from_aos([
            pose_a[i].scale,
            pose_a[i + 1].scale,
            pose_a[i + 2].scale,
            pose_a[i + 3].scale,
        ]);
        let sb = Vec3x4::from_aos([
            pose_b[i].scale,
            pose_b[i + 1].scale,
            pose_b[i + 2].scale,
            pose_b[i + 3].scale,
        ]);
        let qa = Quatx4::from_aos([
            pose_a[i].rotation,
            pose_a[i + 1].rotation,
            pose_a[i + 2].rotation,
            pose_a[i + 3].rotation,
        ]);
        let qb = Quatx4::from_aos([
            pose_b[i].rotation,
            pose_b[i + 1].rotation,
            pose_b[i + 2].rotation,
            pose_b[i + 3].rotation,
        ]);

        let pos = pa.lerp(pb, w4).to_aos();
        let scl = sa.lerp(sb, w4).to_aos();
        let rot = qa.nlerp_shortest(qb, w4).to_aos();
        for lane in 0..4 {
            out_blended.push(Transform {
                position: pos[lane],
                rotation: rot[lane],
                scale: scl[lane],
            });
        }
        i += 4;
    }
    while i < count {
        out_blended.push(pose_a[i].interpolate(&pose_b[i], w_clamped));
        i += 1;
    }
}

/// 1D parametric locomotion blend space (`speed` / `strafe` -> weighted [`AnimationClip`] pair, `ANIM-002`).
#[derive(Clone, Debug, Default)]
pub struct BlendSpace1D {
    entries: Vec<(f32, AnimationClip)>,
}

impl BlendSpace1D {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    pub fn add_sample(&mut self, parameter: f32, clip: AnimationClip) {
        self.entries.push((parameter, clip));
        self.entries
            .sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    }

    /// Evaluates the 1D blend space at `parameter` and `time_sec` into `out_pose` (`ANIM-002`).
    pub fn sample(
        &self,
        skeleton: &Skeleton,
        parameter: f32,
        time_sec: f32,
        out_pose: &mut Vec<Transform>,
    ) {
        if self.entries.is_empty() {
            *out_pose = skeleton.rest_pose();
            return;
        }
        if parameter <= self.entries[0].0 || self.entries.len() == 1 {
            self.entries[0].1.sample(skeleton, time_sec, true, out_pose);
            return;
        }
        let last = self.entries.len() - 1;
        if parameter >= self.entries[last].0 {
            self.entries[last]
                .1
                .sample(skeleton, time_sec, true, out_pose);
            return;
        }
        for pair in self.entries.windows(2) {
            if parameter >= pair[0].0 && parameter <= pair[1].0 {
                let span = (pair[1].0 - pair[0].0).max(1e-6);
                let w = ((parameter - pair[0].0) / span).clamp(0.0, 1.0);
                let mut pose_a = Vec::new();
                let mut pose_b = Vec::new();
                pair[0].1.sample(skeleton, time_sec, true, &mut pose_a);
                pair[1].1.sample(skeleton, time_sec, true, &mut pose_b);
                blend_local_poses(&pose_a, &pose_b, w, out_pose);
                return;
            }
        }
    }
}

/// Frame-rate-independent exponential inertialization step smoothing state transitions (`ANIM-002`).
pub fn inertialize_pose_step(
    current: &mut [Transform],
    target: &[Transform],
    half_life_sec: f32,
    dt_sec: f32,
) {
    let hl = half_life_sec.max(1e-4);
    let alpha = 1.0 - (-std::f32::consts::LN_2 * dt_sec.max(0.0) / hl).exp();
    for (cur, tgt) in current.iter_mut().zip(target.iter()) {
        *cur = cur.interpolate(tgt, alpha);
    }
}

/// Per-joint `[0.0, 1.0]` weight mask for layered upper-body / additive blending (`ANIM-002`).
#[derive(Clone, Debug, Default)]
pub struct BoneMask {
    pub weights: Vec<f32>,
}

impl BoneMask {
    #[must_use]
    pub fn uniform(joint_count: usize, weight: f32) -> Self {
        Self {
            weights: vec![weight.clamp(0.0, 1.0); joint_count],
        }
    }

    pub fn set_bone_weight(&mut self, bone: BoneId, weight: f32) {
        if let Some(slot) = self.weights.get_mut(bone.0 as usize) {
            *slot = weight.clamp(0.0, 1.0);
        }
    }
}

/// Layers `overlay_pose` onto `base_pose` modulated per joint by `mask * layer_weight` (`ANIM-002`).
pub fn blend_masked_poses(
    base_pose: &[Transform],
    overlay_pose: &[Transform],
    mask: &BoneMask,
    layer_weight: f32,
    out_pose: &mut Vec<Transform>,
) {
    let count = base_pose.len().min(overlay_pose.len());
    let lw = layer_weight.clamp(0.0, 1.0);
    out_pose.clear();
    out_pose.reserve(count);
    for i in 0..count {
        let w = mask.weights.get(i).copied().unwrap_or(0.0) * lw;
        out_pose.push(base_pose[i].interpolate(&overlay_pose[i], w));
    }
}

/// 2D inverse-distance-weighted directional locomotion blend space (`(strafe, forward)`, `ANIM-002`).
#[derive(Clone, Debug, Default)]
pub struct BlendSpace2D {
    samples: Vec<([f32; 2], AnimationClip)>,
}

impl BlendSpace2D {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            samples: Vec::new(),
        }
    }

    pub fn add_sample(&mut self, x: f32, y: f32, clip: AnimationClip) {
        self.samples.push(([x, y], clip));
    }

    pub fn sample(
        &self,
        skeleton: &Skeleton,
        param_x: f32,
        param_y: f32,
        time_sec: f32,
        out_pose: &mut Vec<Transform>,
    ) {
        if self.samples.is_empty() {
            *out_pose = skeleton.rest_pose();
            return;
        }
        let mut weights = Vec::with_capacity(self.samples.len());
        let mut w_sum = 0.0_f32;
        for (idx, &(pt, _)) in self.samples.iter().enumerate() {
            let dx = param_x - pt[0];
            let dy = param_y - pt[1];
            let d2 = dx * dx + dy * dy;
            if d2 < 1e-6 {
                self.samples[idx]
                    .1
                    .sample(skeleton, time_sec, true, out_pose);
                return;
            }
            let w = 1.0 / d2;
            weights.push(w);
            w_sum += w;
        }

        self.samples[0].1.sample(skeleton, time_sec, true, out_pose);
        let mut accum_w = weights[0];
        let mut scratch = Vec::new();
        for (idx, (_, clip)) in self.samples.iter().enumerate().skip(1) {
            let w = weights[idx];
            if w <= 0.0 {
                continue;
            }
            clip.sample(skeleton, time_sec, true, &mut scratch);
            let t = w / (accum_w + w).max(1e-6);
            for (dst, src) in out_pose.iter_mut().zip(scratch.iter()) {
                *dst = dst.interpolate(src, t);
            }
            accum_w += w;
        }
        let _ = w_sum;
    }
}

/// Extracts root-joint (`BoneId(0)`) translation and rotation delta between `prev_time_sec` and `curr_time_sec` (`ANIM-002`).
#[must_use]
pub fn extract_root_motion_delta(
    clip: &AnimationClip,
    skeleton: &Skeleton,
    prev_time_sec: f32,
    curr_time_sec: f32,
) -> (Vec3, Quat) {
    let mut prev_pose = Vec::new();
    let mut curr_pose = Vec::new();
    clip.sample(skeleton, prev_time_sec, false, &mut prev_pose);
    clip.sample(skeleton, curr_time_sec, false, &mut curr_pose);
    let (Some(p0), Some(p1)) = (prev_pose.first(), curr_pose.first()) else {
        return (Vec3::ZERO, Quat::IDENTITY);
    };
    let delta_pos = p1.position - p0.position;
    let delta_rot = (p1.rotation * p0.rotation.conjugate()).normalize();
    (delta_pos, delta_rot)
}

/// Solves a cone-clamped, exponentially damped right-handed `-Z`-forward Look-At rotation (`ANIM-004`).
#[must_use]
pub fn solve_damped_look_at_quat(
    current_rot: Quat,
    joint_pos: Vec3,
    target_pos: Vec3,
    max_cone_rad: f32,
    damping_lambda: f32,
    dt_sec: f32,
) -> Quat {
    let dir = (target_pos - joint_pos).normalize_or_zero();
    if dir == Vec3::ZERO {
        return current_rot;
    }
    let forward = Vec3::NEG_Z;
    let cos_angle = forward.dot(dir).clamp(-1.0, 1.0);
    let raw_angle = cos_angle.acos();
    let clamped_angle = raw_angle.min(max_cone_rad.max(0.0));
    let axis = forward.cross(dir);
    let desired = if axis.length_sq() < 1e-8 {
        if cos_angle > 0.0 {
            Quat::IDENTITY
        } else {
            Quat::from_rotation_y(clamped_angle)
        }
    } else {
        Quat::from_axis_angle(axis, clamped_angle)
    };
    let alpha = 1.0 - (-damping_lambda.max(0.0) * dt_sec.max(0.0)).exp();
    current_rot.slerp(desired, alpha)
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

        // Verify 1D blend space, inertialization, and damped Look-At (`ANIM-002`, `ANIM-004`).
        let mut idle_clip = AnimationClip::new("Idle", 1.0);
        idle_clip.tracks.push(BoneTrack {
            bone: knee,
            translations: vec![Keyframe {
                time_sec: 0.0,
                value: Vec3::new(0.0, 1.0, 0.0),
            }],
            rotations: Vec::new(),
        });
        let mut bs = BlendSpace1D::new();
        bs.add_sample(0.0, idle_clip);
        bs.add_sample(4.0, clip);

        let mut blended = Vec::new();
        bs.sample(&skel, 2.0, 0.5, &mut blended);
        assert!((blended[knee.0 as usize].position.x - 0.5).abs() < 1e-4);

        let mut cur_pose = skel.rest_pose();
        inertialize_pose_step(&mut cur_pose, &blended, 0.05, 0.05);
        assert!((cur_pose[knee.0 as usize].position.x - 0.25).abs() < 0.02);

        let look_q = solve_damped_look_at_quat(
            Quat::IDENTITY,
            Vec3::ZERO,
            Vec3::new(5.0, 0.0, -5.0),
            1.2,
            20.0,
            0.1,
        );
        let gazed = look_q * Vec3::NEG_Z;
        assert!(gazed.x > 0.3 && gazed.z < -0.3);
    }

    #[test]
    fn bone_masks_2d_blend_spaces_and_root_motion_extract_accurately() {
        let mut skel = Skeleton::new();
        let root = skel
            .add_joint("Pelvis", None, Transform::IDENTITY, Mat4::IDENTITY)
            .unwrap();
        let knee = skel
            .add_joint(
                "Shin",
                Some(root),
                Transform::from_xyz(0.0, 1.0, 0.0),
                Mat4::IDENTITY,
            )
            .unwrap();
        let blended = vec![Transform::IDENTITY, Transform::from_xyz(0.5, 1.0, 0.0)];

        // Verify BoneMask, BlendSpace2D, and root-motion extraction (`ANIM-002`).
        let mut mask = BoneMask::uniform(skel.len(), 0.0);
        mask.set_bone_weight(knee, 1.0);
        let mut masked_out = Vec::new();
        blend_masked_poses(&skel.rest_pose(), &blended, &mask, 1.0, &mut masked_out);
        assert!((masked_out[knee.0 as usize].position.x - 0.5).abs() < 1e-4);

        let mut bs2d = BlendSpace2D::new();
        bs2d.add_sample(0.0, 0.0, AnimationClip::new("Stand", 1.0));
        bs2d.add_sample(1.0, 0.0, AnimationClip::new("StrafeR", 1.0));
        let mut p2d = Vec::new();
        bs2d.sample(&skel, 0.5, 0.0, 0.25, &mut p2d);
        assert_eq!(p2d.len(), 2);

        let mut root_clip = AnimationClip::new("RootAdvance", 1.0);
        root_clip.tracks.push(BoneTrack {
            bone: root,
            translations: vec![
                Keyframe {
                    time_sec: 0.0,
                    value: Vec3::ZERO,
                },
                Keyframe {
                    time_sec: 1.0,
                    value: Vec3::new(0.0, 0.0, -3.0),
                },
            ],
            rotations: Vec::new(),
        });
        let (rm_pos, _rm_rot) = extract_root_motion_delta(&root_clip, &skel, 0.0, 0.5);
        assert!((rm_pos.z + 1.5).abs() < 1e-4);
    }
}
