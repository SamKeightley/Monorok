#![forbid(unsafe_code)]
//! `monorok-anim`: Skeletal hierarchies (`ANIM-001`), data-oriented pose sampling and
//! crossfade blending (`ANIM-002`), dual-buffer current/previous-frame vertex skinning for
//! Visibility Buffer & ray-tracing motion vectors (`ANIM-003`, `REN-008`), and analytical
//! Two-Bone Inverse Kinematics (`ANIM-004`).

pub mod motion_matching;
pub mod state_machine;

pub use motion_matching::{
    ArmIkChain, InertializedMotionMatcher, LedgeGrabTarget, LedgeMantleIkRig, MotionFeature16,
    MotionFrameEntry, MotionMatchingDatabase,
};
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

/// Optional per-bone non-uniform scale keyframe track stored on [`AnimationClip`] (`ANIM-001`).
#[derive(Clone, Debug, Default)]
pub struct BoneScaleTrack {
    pub bone: BoneId,
    pub scales: Vec<Keyframe<Vec3>>,
}

#[derive(Clone, Debug)]
pub struct AnimationClip {
    pub name: String,
    pub duration_sec: f32,
    pub tracks: Vec<BoneTrack>,
    pub scale_tracks: Vec<BoneScaleTrack>,
}

impl AnimationClip {
    #[must_use]
    pub fn new(name: impl Into<String>, duration_sec: f32) -> Self {
        Self {
            name: name.into(),
            duration_sec: duration_sec.max(1e-4),
            tracks: Vec::new(),
            scale_tracks: Vec::new(),
        }
    }

    /// Appends a per-bone scale keyframe track (`GlbAnimPath::Scale`).
    pub fn add_scale_track(&mut self, bone: BoneId, scales: Vec<Keyframe<Vec3>>) {
        if !scales.is_empty() {
            self.scale_tracks.push(BoneScaleTrack { bone, scales });
        }
    }

    fn sample_vec3(keys: &[Keyframe<Vec3>], t: f32, fallback: Vec3) -> Vec3 {
        if keys.is_empty() || !t.is_finite() {
            return fallback;
        }
        if t <= keys[0].time_sec {
            return keys[0].value;
        }
        let last = keys.len() - 1;
        if t >= keys[last].time_sec {
            return keys[last].value;
        }
        let hi = keys.partition_point(|k| k.time_sec <= t);
        if hi == 0 {
            return keys[0].value;
        }
        if hi >= keys.len() {
            return keys[last].value;
        }
        let lo = hi - 1;
        let span = (keys[hi].time_sec - keys[lo].time_sec).max(1e-6);
        keys[lo].value.lerp(
            keys[hi].value,
            ((t - keys[lo].time_sec) / span).clamp(0.0, 1.0),
        )
    }

    fn sample_quat(keys: &[Keyframe<Quat>], t: f32, fallback: Quat) -> Quat {
        if keys.is_empty() || !t.is_finite() {
            return fallback;
        }
        if t <= keys[0].time_sec {
            return keys[0].value;
        }
        let last = keys.len() - 1;
        if t >= keys[last].time_sec {
            return keys[last].value;
        }
        let hi = keys.partition_point(|k| k.time_sec <= t);
        if hi == 0 {
            return keys[0].value;
        }
        if hi >= keys.len() {
            return keys[last].value;
        }
        let lo = hi - 1;
        let span = (keys[hi].time_sec - keys[lo].time_sec).max(1e-6);
        keys[lo].value.slerp(
            keys[hi].value,
            ((t - keys[lo].time_sec) / span).clamp(0.0, 1.0),
        )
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
        for track in &self.scale_tracks {
            let idx = track.bone.0 as usize;
            if let Some(slot) = out_local.get_mut(idx) {
                slot.scale = Self::sample_vec3(&track.scales, t, slot.scale);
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

/// Reusable zero-steady-state-allocation scratch buffers for [`BlendSpace1D`] and [`BlendSpace2D`].
#[derive(Clone, Debug, Default)]
pub struct BlendSpaceScratch {
    pose_a: Vec<Transform>,
    pose_b: Vec<Transform>,
    weights: Vec<f32>,
}

impl BlendSpaceScratch {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            pose_a: Vec::new(),
            pose_b: Vec::new(),
            weights: Vec::new(),
        }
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
        let mut scratch = BlendSpaceScratch::new();
        self.sample_with_scratch(skeleton, parameter, time_sec, &mut scratch, out_pose);
    }

    /// Zero-steady-state-allocation 1D blend space evaluation using caller-owned `scratch` (`ANIM-002`).
    pub fn sample_with_scratch(
        &self,
        skeleton: &Skeleton,
        parameter: f32,
        time_sec: f32,
        scratch: &mut BlendSpaceScratch,
        out_pose: &mut Vec<Transform>,
    ) {
        if self.entries.is_empty() {
            out_pose.clear();
            out_pose.extend(skeleton.joints().iter().map(|j| j.rest_local));
            return;
        }
        if !parameter.is_finite() || parameter <= self.entries[0].0 || self.entries.len() == 1 {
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
        let hi = self.entries.partition_point(|e| e.0 <= parameter);
        if hi == 0 {
            self.entries[0].1.sample(skeleton, time_sec, true, out_pose);
            return;
        }
        if hi >= self.entries.len() {
            self.entries[last]
                .1
                .sample(skeleton, time_sec, true, out_pose);
            return;
        }
        let lo = hi - 1;
        let span = (self.entries[hi].0 - self.entries[lo].0).max(1e-6);
        let w = ((parameter - self.entries[lo].0) / span).clamp(0.0, 1.0);
        self.entries[lo]
            .1
            .sample(skeleton, time_sec, true, &mut scratch.pose_a);
        self.entries[hi]
            .1
            .sample(skeleton, time_sec, true, &mut scratch.pose_b);
        blend_local_poses(&scratch.pose_a, &scratch.pose_b, w, out_pose);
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
        let mut scratch = BlendSpaceScratch::new();
        self.sample_with_scratch(skeleton, param_x, param_y, time_sec, &mut scratch, out_pose);
    }

    /// Zero-steady-state-allocation 2D inverse-distance-weighted blend space evaluation (`ANIM-002`).
    pub fn sample_with_scratch(
        &self,
        skeleton: &Skeleton,
        param_x: f32,
        param_y: f32,
        time_sec: f32,
        scratch: &mut BlendSpaceScratch,
        out_pose: &mut Vec<Transform>,
    ) {
        if self.samples.is_empty() {
            out_pose.clear();
            out_pose.extend(skeleton.joints().iter().map(|j| j.rest_local));
            return;
        }
        scratch.weights.clear();
        scratch.weights.reserve(self.samples.len());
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
            scratch.weights.push(1.0 / d2);
        }

        self.samples[0].1.sample(skeleton, time_sec, true, out_pose);
        let mut accum_w = scratch.weights[0];
        for (idx, (_, clip)) in self.samples.iter().enumerate().skip(1) {
            let w = scratch.weights[idx];
            if w <= 0.0 {
                continue;
            }
            clip.sample(skeleton, time_sec, true, &mut scratch.pose_a);
            let t = w / (accum_w + w).max(1e-6);
            for (dst, src) in out_pose.iter_mut().zip(scratch.pose_a.iter()) {
                *dst = dst.interpolate(src, t);
            }
            accum_w += w;
        }
    }
}

/// Extracts root-joint (`BoneId(0)`) translation and rotation delta between `prev_time_sec` and `curr_time_sec` (`ANIM-002`).
///
/// When `curr_time_sec < prev_time_sec` (looping clip wrap across `[duration_sec -> 0.0]`),
/// computes `(end - prev) + (curr - start)` instead of a negative backward teleport delta.
#[must_use]
pub fn extract_root_motion_delta(
    clip: &AnimationClip,
    skeleton: &Skeleton,
    prev_time_sec: f32,
    curr_time_sec: f32,
) -> (Vec3, Quat) {
    let mut prev_pose = Vec::new();
    let mut curr_pose = Vec::new();
    let dur = clip.duration_sec;

    if curr_time_sec < prev_time_sec {
        let mut end_pose = Vec::new();
        let mut start_pose = Vec::new();
        clip.sample(
            skeleton,
            prev_time_sec.clamp(0.0, dur),
            false,
            &mut prev_pose,
        );
        clip.sample(skeleton, dur, false, &mut end_pose);
        clip.sample(skeleton, 0.0, false, &mut start_pose);
        clip.sample(
            skeleton,
            curr_time_sec.clamp(0.0, dur),
            false,
            &mut curr_pose,
        );
        let (Some(p_prev), Some(p_end), Some(p_start), Some(p_curr)) = (
            prev_pose.first(),
            end_pose.first(),
            start_pose.first(),
            curr_pose.first(),
        ) else {
            return (Vec3::ZERO, Quat::IDENTITY);
        };
        let delta_pos = (p_end.position - p_prev.position) + (p_curr.position - p_start.position);
        let rot_a = (p_end.rotation * p_prev.rotation.conjugate()).normalize();
        let rot_b = (p_curr.rotation * p_start.rotation.conjugate()).normalize();
        let delta_rot = (rot_b * rot_a).normalize();
        return (delta_pos, delta_rot);
    }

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

fn quat_from_arc(from_dir: Vec3, to_dir: Vec3) -> Quat {
    let a = from_dir.normalize_or_zero();
    let b = to_dir.normalize_or_zero();
    if a == Vec3::ZERO || b == Vec3::ZERO {
        return Quat::IDENTITY;
    }
    let dot = a.dot(b).clamp(-1.0, 1.0);
    if dot >= 0.999_95 {
        return Quat::IDENTITY;
    }
    if dot <= -0.999_95 {
        let ortho = if a.y.abs() < 0.9 {
            a.cross(Vec3::Y).normalize_or_zero()
        } else {
            a.cross(Vec3::X).normalize_or_zero()
        };
        return Quat::from_axis_angle(ortho, std::f32::consts::PI);
    }
    let axis = a.cross(b).normalize_or_zero();
    Quat::from_axis_angle(axis, dot.acos())
}

fn inv_transform_point(parent: &Transform, world_pt: Vec3) -> Vec3 {
    let rel = parent.rotation.conjugate() * (world_pt - parent.position);
    Vec3::new(
        if parent.scale.x.abs() > 1e-5 {
            rel.x / parent.scale.x
        } else {
            rel.x
        },
        if parent.scale.y.abs() > 1e-5 {
            rel.y / parent.scale.y
        } else {
            rel.y
        },
        if parent.scale.z.abs() > 1e-5 {
            rel.z / parent.scale.z
        } else {
            rel.z
        },
    )
}

fn local_from_parent_and_model(parent: Option<&Transform>, model: &Transform) -> Transform {
    let Some(p) = parent else {
        return *model;
    };
    let inv_rot = p.rotation.conjugate();
    Transform {
        position: inv_transform_point(p, model.position),
        rotation: (inv_rot * model.rotation).normalize(),
        scale: Vec3::new(
            if p.scale.x.abs() > 1e-5 {
                model.scale.x / p.scale.x
            } else {
                model.scale.x
            },
            if p.scale.y.abs() > 1e-5 {
                model.scale.y / p.scale.y
            } else {
                model.scale.y
            },
            if p.scale.z.abs() > 1e-5 {
                model.scale.z / p.scale.z
            } else {
                model.scale.z
            },
        ),
    }
}

/// Authoring descriptor for a single biped/quadruped leg driven by [`FootIkRig`] (`ANIM-004`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FootIkLeg {
    pub hip_bone: BoneId,
    pub knee_bone: BoneId,
    pub ankle_bone: BoneId,
    pub pole_offset_local: Vec3,
    pub foot_sole_offset_m: f32,
    pub weight: f32,
}

/// Terrain-adaptive Two-Bone Foot IK + damped pelvis height solver (`ANIM-004`).
#[derive(Clone, Debug)]
pub struct FootIkRig {
    pub pelvis_bone: BoneId,
    pub legs: Vec<FootIkLeg>,
    pub ray_up_margin_m: f32,
    pub max_drop_m: f32,
    pub max_ankle_tilt_rad: f32,
    pub damping_lambda: f32,
    current_pelvis_offset_y: f32,
    world_pose_scratch: Vec<Transform>,
    leg_hits_scratch: Vec<Option<(f32, Vec3)>>,
}

impl FootIkRig {
    #[must_use]
    pub fn new(pelvis_bone: BoneId, legs: Vec<FootIkLeg>) -> Self {
        let leg_cap = legs.len();
        Self {
            pelvis_bone,
            legs,
            ray_up_margin_m: 0.55,
            max_drop_m: 0.45,
            max_ankle_tilt_rad: 0.65,
            damping_lambda: 16.0,
            current_pelvis_offset_y: 0.0,
            world_pose_scratch: Vec::new(),
            leg_hits_scratch: Vec::with_capacity(leg_cap),
        }
    }

    #[must_use]
    pub const fn pelvis_offset_y(&self) -> f32 {
        self.current_pelvis_offset_y
    }

    /// Raycasts beneath each foot via `cast_ground_ray(origin, dir, max_dist) -> Option<(dist, normal)>`,
    /// smoothly lowers `pelvis_bone` to reach the lowest stance foot, solves analytical 2-bone knee IK,
    /// and aligns ankles to terrain slope normals (`ANIM-004`) with zero steady-state allocations.
    ///
    /// # Errors
    /// Returns [`AnimError::PoseLengthMismatch`] if `local_pose.len() != skeleton.len()`.
    #[allow(clippy::too_many_lines)]
    pub fn solve_foot_ik_and_pelvis<F>(
        &mut self,
        skeleton: &Skeleton,
        root_world: &Transform,
        local_pose: &mut [Transform],
        dt_sec: f32,
        mut cast_ground_ray: F,
    ) -> Result<usize, AnimError>
    where
        F: FnMut(Vec3, Vec3, f32) -> Option<(f32, Vec3)>,
    {
        let n_joints = skeleton.len();
        if local_pose.len() != n_joints {
            return Err(AnimError::PoseLengthMismatch {
                expected: n_joints,
                actual: local_pose.len(),
            });
        }
        if n_joints == 0 || self.legs.is_empty() {
            return Ok(0);
        }

        let eval_world = |lp: &[Transform], out: &mut Vec<Transform>| {
            out.clear();
            for (idx, joint) in skeleton.joints().iter().enumerate() {
                let model = match joint.parent {
                    Some(pid) => out[pid.0 as usize].mul_transform(&lp[idx]),
                    None => root_world.mul_transform(&lp[idx]),
                };
                out.push(model);
            }
        };

        let mut world_pose = std::mem::take(&mut self.world_pose_scratch);
        let mut leg_hits = std::mem::take(&mut self.leg_hits_scratch);
        world_pose.reserve(n_joints.saturating_sub(world_pose.len()));
        eval_world(local_pose, &mut world_pose);

        leg_hits.clear();
        leg_hits.reserve(self.legs.len().saturating_sub(leg_hits.len()));
        let mut target_pelvis_drop = 0.0_f32;
        let max_ray = self.ray_up_margin_m + self.max_drop_m + 0.5;

        for leg in &self.legs {
            let a_idx = leg.ankle_bone.0 as usize;
            let w = leg.weight.clamp(0.0, 1.0);
            if a_idx >= n_joints || w <= 1e-4 {
                leg_hits.push(None);
                continue;
            }
            let ankle_w = world_pose[a_idx].position;
            let ray_orig = ankle_w + Vec3::Y * self.ray_up_margin_m;
            if let Some((dist, nrm)) = cast_ground_ray(ray_orig, Vec3::NEG_Y, max_ray) {
                let desired_y = (ray_orig.y - dist) + leg.foot_sole_offset_m;
                let delta_y = (desired_y - ankle_w.y) * w;
                target_pelvis_drop = target_pelvis_drop.min(delta_y);
                leg_hits.push(Some((desired_y, nrm.normalize_or_zero())));
            } else {
                leg_hits.push(None);
            }
        }

        let clamped_drop = target_pelvis_drop.clamp(-self.max_drop_m.max(0.0), 0.0);
        let alpha = 1.0 - (-self.damping_lambda.max(0.1) * dt_sec.max(0.0)).exp();
        self.current_pelvis_offset_y += (clamped_drop - self.current_pelvis_offset_y) * alpha;

        let p_idx = self.pelvis_bone.0 as usize;
        if p_idx < n_joints && self.current_pelvis_offset_y.abs() > 1e-5 {
            let mut p_world = world_pose[p_idx];
            p_world.position.y += self.current_pelvis_offset_y;
            let parent_w = skeleton.joints()[p_idx]
                .parent
                .map_or(*root_world, |pid| world_pose[pid.0 as usize]);
            local_pose[p_idx] = local_from_parent_and_model(Some(&parent_w), &p_world);
            eval_world(local_pose, &mut world_pose);
        }

        let mut solved_legs = 0usize;
        for (li, leg) in self.legs.iter().enumerate() {
            let Some((desired_y, ground_n)) = leg_hits[li] else {
                continue;
            };
            let (h_idx, k_idx, a_idx) = (
                leg.hip_bone.0 as usize,
                leg.knee_bone.0 as usize,
                leg.ankle_bone.0 as usize,
            );
            if h_idx >= n_joints || k_idx >= n_joints || a_idx >= n_joints {
                continue;
            }
            let w = leg.weight.clamp(0.0, 1.0);
            let hip_pos = world_pose[h_idx].position;
            let knee_pos = world_pose[k_idx].position;
            let ankle_pos = world_pose[a_idx].position;
            let upper_len = hip_pos.distance(knee_pos).max(1e-3);
            let lower_len = knee_pos.distance(ankle_pos).max(1e-3);

            let target_ankle = Vec3::new(
                ankle_pos.x,
                ankle_pos.y + (desired_y - ankle_pos.y) * w,
                ankle_pos.z,
            );
            let pole_world = hip_pos + (root_world.rotation * leg.pole_offset_local);
            let (ik_knee, ik_ankle) = solve_two_bone_ik_positions(
                hip_pos,
                upper_len,
                lower_len,
                target_ankle,
                pole_world,
            );

            // Rotate hip so `knee_pos -> ik_knee`
            let hip_delta = quat_from_arc(knee_pos - hip_pos, ik_knee - hip_pos);
            let mut new_hip_w = world_pose[h_idx];
            new_hip_w.rotation = (hip_delta * new_hip_w.rotation).normalize();
            let hip_parent_w = skeleton.joints()[h_idx]
                .parent
                .map_or(*root_world, |pid| world_pose[pid.0 as usize]);
            local_pose[h_idx] = local_from_parent_and_model(Some(&hip_parent_w), &new_hip_w);
            eval_world(local_pose, &mut world_pose);

            // Rotate knee so updated `ankle_pos -> ik_ankle`
            let cur_knee_pos = world_pose[k_idx].position;
            let cur_ankle_pos = world_pose[a_idx].position;
            let knee_delta = quat_from_arc(cur_ankle_pos - cur_knee_pos, ik_ankle - cur_knee_pos);
            let mut new_knee_w = world_pose[k_idx];
            new_knee_w.rotation = (knee_delta * new_knee_w.rotation).normalize();
            let knee_parent_w = skeleton.joints()[k_idx]
                .parent
                .map_or(*root_world, |pid| world_pose[pid.0 as usize]);
            local_pose[k_idx] = local_from_parent_and_model(Some(&knee_parent_w), &new_knee_w);
            eval_world(local_pose, &mut world_pose);

            // Align ankle orientation to terrain normal (`cone-clamped`)
            let safe_n = if ground_n == Vec3::ZERO {
                Vec3::Y
            } else {
                ground_n
            };
            let raw_tilt = quat_from_arc(Vec3::Y, safe_n);
            let cos_half = raw_tilt.w.abs().clamp(0.0, 1.0);
            let tilt_angle = 2.0 * cos_half.acos();
            let clamped_tilt = if tilt_angle > self.max_ankle_tilt_rad && tilt_angle > 1e-5 {
                Quat::IDENTITY.slerp(
                    raw_tilt,
                    (self.max_ankle_tilt_rad / tilt_angle).clamp(0.0, 1.0),
                )
            } else {
                raw_tilt
            };
            let mut new_ankle_w = world_pose[a_idx];
            let target_ankle_rot = (clamped_tilt * new_ankle_w.rotation).normalize();
            new_ankle_w.rotation = new_ankle_w.rotation.slerp(target_ankle_rot, w);
            let ankle_parent_w = skeleton.joints()[a_idx]
                .parent
                .map_or(*root_world, |pid| world_pose[pid.0 as usize]);
            local_pose[a_idx] = local_from_parent_and_model(Some(&ankle_parent_w), &new_ankle_w);
            eval_world(local_pose, &mut world_pose);
            solved_legs += 1;
        }
        self.world_pose_scratch = world_pose;
        self.leg_hits_scratch = leg_hits;
        Ok(solved_legs)
    }
}

/// Blends an animated `local_pose` with articulated physics ragdoll world limb poses
/// `(bone_id, world_position, world_rotation, blend_weight_0_to_1)` for powered active ragdolls
/// and partial-body hit reactions (`ANIM-002`, `PHY-007`).
///
/// # Errors
/// Returns [`AnimError::PoseLengthMismatch`] if `local_pose.len() != skeleton.len()`.
pub fn blend_pose_with_ragdoll(
    skeleton: &Skeleton,
    root_world: &Transform,
    local_pose: &mut [Transform],
    ragdoll_limbs: &[(BoneId, Vec3, Quat, f32)],
) -> Result<usize, AnimError> {
    let n = skeleton.len();
    if local_pose.len() != n {
        return Err(AnimError::PoseLengthMismatch {
            expected: n,
            actual: local_pose.len(),
        });
    }
    if n == 0 || ragdoll_limbs.is_empty() {
        return Ok(0);
    }

    let mut overrides: Vec<Option<(Vec3, Quat, f32)>> = vec![None; n];
    for &(bone, w_pos, w_rot, weight) in ragdoll_limbs {
        let idx = bone.0 as usize;
        if idx < n && weight > 1e-4 {
            overrides[idx] = Some((w_pos, w_rot, weight.clamp(0.0, 1.0)));
        }
    }

    let mut world_pose: Vec<Transform> = Vec::with_capacity(n);
    let mut blended_count = 0usize;
    for (idx, joint) in skeleton.joints().iter().enumerate() {
        let parent_w = joint
            .parent
            .map_or(*root_world, |pid| world_pose[pid.0 as usize]);
        let anim_w = parent_w.mul_transform(&local_pose[idx]);
        let final_w = if let Some((rag_pos, rag_rot, w)) = overrides[idx] {
            blended_count += 1;
            Transform {
                position: anim_w.position.lerp(rag_pos, w),
                rotation: anim_w.rotation.slerp(rag_rot.normalize(), w),
                scale: anim_w.scale,
            }
        } else {
            anim_w
        };
        local_pose[idx] = local_from_parent_and_model(Some(&parent_w), &final_w);
        world_pose.push(final_w);
    }
    Ok(blended_count)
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
    /// (inverse-transpose) of each vertex's blended 3×3 linear skin transform so non-uniform bone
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

    #[test]
    #[allow(clippy::too_many_lines)]
    fn foot_ik_pelvis_drop_and_active_ragdoll_pose_blend_work_accurately() {
        let mut skel = Skeleton::new();
        let pelvis = skel
            .add_joint(
                "Pelvis",
                None,
                Transform::from_xyz(0.0, 1.0, 0.0),
                Mat4::IDENTITY,
            )
            .unwrap();
        let hip_l = skel
            .add_joint(
                "HipL",
                Some(pelvis),
                Transform::from_xyz(-0.15, 0.0, 0.0),
                Mat4::IDENTITY,
            )
            .unwrap();
        let knee_l = skel
            .add_joint(
                "KneeL",
                Some(hip_l),
                Transform::from_xyz(0.0, -0.48, 0.0),
                Mat4::IDENTITY,
            )
            .unwrap();
        let ankle_l = skel
            .add_joint(
                "AnkleL",
                Some(knee_l),
                Transform::from_xyz(0.0, -0.44, 0.0),
                Mat4::IDENTITY,
            )
            .unwrap();
        let hip_r = skel
            .add_joint(
                "HipR",
                Some(pelvis),
                Transform::from_xyz(0.15, 0.0, 0.0),
                Mat4::IDENTITY,
            )
            .unwrap();
        let knee_r = skel
            .add_joint(
                "KneeR",
                Some(hip_r),
                Transform::from_xyz(0.0, -0.48, 0.0),
                Mat4::IDENTITY,
            )
            .unwrap();
        let ankle_r = skel
            .add_joint(
                "AnkleR",
                Some(knee_r),
                Transform::from_xyz(0.0, -0.44, 0.0),
                Mat4::IDENTITY,
            )
            .unwrap();

        let mut ik = FootIkRig::new(
            pelvis,
            vec![
                FootIkLeg {
                    hip_bone: hip_l,
                    knee_bone: knee_l,
                    ankle_bone: ankle_l,
                    pole_offset_local: Vec3::new(0.0, -0.2, -0.8),
                    foot_sole_offset_m: 0.08,
                    weight: 1.0,
                },
                FootIkLeg {
                    hip_bone: hip_r,
                    knee_bone: knee_r,
                    ankle_bone: ankle_r,
                    pole_offset_local: Vec3::new(0.0, -0.2, -0.8),
                    foot_sole_offset_m: 0.08,
                    weight: 1.0,
                },
            ],
        );

        // Left foot stands on a raised step (`y = +0.20`), right foot stands on a lower step (`y = -0.18`)!
        let mut pose = skel.rest_pose();
        for _ in 0..8 {
            pose = skel.rest_pose();
            let solved = ik
                .solve_foot_ik_and_pelvis(
                    &skel,
                    &Transform::IDENTITY,
                    &mut pose,
                    0.05,
                    |orig, _dir, _max| {
                        let step_y = if orig.x < 0.0 { 0.20 } else { -0.18 };
                        let slope_n = Vec3::new(0.15, 0.98, 0.0).normalize_or_zero();
                        Some((orig.y - step_y, slope_n))
                    },
                )
                .unwrap();
            assert_eq!(solved, 2);
        }
        assert!(
            ik.pelvis_offset_y() < -0.10,
            "expected pelvis to drop smoothly toward lower stance foot: {}",
            ik.pelvis_offset_y()
        );
        let mut model_pose = Vec::new();
        let mut skin_mats = Vec::new();
        skel.evaluate_skinning_palette(&pose, &mut model_pose, &mut skin_mats)
            .unwrap();
        assert!((model_pose[ankle_l.0 as usize].position.y - 0.28).abs() < 0.03);
        assert!((model_pose[ankle_r.0 as usize].position.y - (-0.10)).abs() < 0.04);

        // Active ragdoll partial-weight hit-reaction blend (`50%` ragdoll on right knee)
        let rag_rot = Quat::from_axis_angle(Vec3::X, 0.8);
        let blended = blend_pose_with_ragdoll(
            &skel,
            &Transform::IDENTITY,
            &mut pose,
            &[(knee_r, Vec3::new(0.35, 0.45, -0.20), rag_rot, 0.5)],
        )
        .unwrap();
        assert_eq!(blended, 1);
        skel.evaluate_skinning_palette(&pose, &mut model_pose, &mut skin_mats)
            .unwrap();
        assert!(model_pose[knee_r.0 as usize].position.x > 0.20);
    }

    #[test]
    fn looping_root_motion_wrap_and_zero_weight_skinning_with_normals_work() {
        let mut skel = Skeleton::new();
        let root = skel
            .add_joint("Root", None, Transform::IDENTITY, Mat4::IDENTITY)
            .unwrap();

        let mut clip = AnimationClip::new("RunLoop", 1.0);
        clip.tracks.push(BoneTrack {
            bone: root,
            translations: vec![
                Keyframe {
                    time_sec: 0.0,
                    value: Vec3::ZERO,
                },
                Keyframe {
                    time_sec: 1.0,
                    value: Vec3::new(0.0, 0.0, -4.0),
                },
            ],
            rotations: vec![
                Keyframe {
                    time_sec: 0.0,
                    value: Quat::IDENTITY,
                },
                Keyframe {
                    time_sec: 1.0,
                    value: Quat::from_rotation_y(1.0),
                },
            ],
        });

        // Wrap from t=0.85s -> t=0.15s (0.30s forward across loop boundary):
        // expected delta_z = -0.30 * 4.0 = -1.2 (NOT +2.8 backward teleport!).
        let (delta_pos, delta_rot) = extract_root_motion_delta(&clip, &skel, 0.85, 0.15);
        assert!(
            (delta_pos.z + 1.2).abs() < 1e-4,
            "expected wrapped root delta_z=-1.2, got {}",
            delta_pos.z
        );
        let rot_angle = 2.0 * delta_rot.w.abs().clamp(0.0, 1.0).acos();
        assert!(
            (rot_angle - 0.30).abs() < 1e-3,
            "expected wrapped yaw delta ~0.30 rad, got {rot_angle}"
        );

        // Zero-weight vertex preserves bind pose instead of collapsing to Vec3::ZERO,
        // and non-uniform scaled/rotated normal is transformed via inverse-transpose cofactor.
        let mut buf = DualSkinnedMeshBuffer::with_vertex_count(2);
        let verts = [
            SkinVertex {
                bind_position: Vec3::new(1.5, 2.5, -3.5),
                bone_indices: [0, 0, 0, 0],
                bone_weights: [0.0, 0.0, 0.0, 0.0],
            },
            SkinVertex {
                bind_position: Vec3::new(1.0, 0.0, 0.0),
                bone_indices: [0, 0, 0, 0],
                bone_weights: [1.0, 0.0, 0.0, 0.0],
            },
        ];
        let bind_normals = [
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(1.0, 1.0, 0.0).normalize_or_zero(),
        ];
        // Scale X by 2.0, Y by 1.0: normal (1, 1, 0)/sqrt(2) -> M^-T * n ~ (0.5, 1.0, 0) normalized!
        let skin_mat = Mat4::from_scale_rotation_translation(
            Vec3::new(2.0, 1.0, 1.0),
            Quat::IDENTITY,
            Vec3::new(5.0, 0.0, 0.0),
        );
        buf.skin_frame_with_normals(&verts, &bind_normals, &[skin_mat]);

        assert!(buf.current_positions[0].distance(Vec3::new(1.5, 2.5, -3.5)) < 1e-5);
        assert!(buf.current_normals[0].distance(Vec3::new(0.0, 0.0, 1.0)) < 1e-5);
        assert!(buf.current_positions[1].distance(Vec3::new(7.0, 0.0, 0.0)) < 1e-5);
        let expected_n = Vec3::new(0.5, 1.0, 0.0).normalize_or_zero();
        assert!(
            buf.current_normals[1].distance(expected_n) < 1e-4,
            "expected cofactor normal {expected_n:?}, got {:?}",
            buf.current_normals[1]
        );
    }

    #[test]
    fn binary_search_keyframes_scale_tracks_and_parallel_rig_eval_match_sequential() {
        let mut skel = Skeleton::new();
        let root = skel
            .add_joint("Root", None, Transform::IDENTITY, Mat4::IDENTITY)
            .unwrap();
        let child = skel
            .add_joint(
                "Child",
                Some(root),
                Transform::from_xyz(0.0, 1.0, 0.0),
                Mat4::IDENTITY,
            )
            .unwrap();

        let mut clip = AnimationClip::new("DenseKeys", 10.0);
        let translations: Vec<Keyframe<Vec3>> = (0..=100)
            .map(|i| Keyframe {
                time_sec: (i as f32) * 0.1,
                value: Vec3::new((i as f32) * 0.25, 1.0, 0.0),
            })
            .collect();
        let scales: Vec<Keyframe<Vec3>> = vec![
            Keyframe {
                time_sec: 0.0,
                value: Vec3::ONE,
            },
            Keyframe {
                time_sec: 10.0,
                value: Vec3::new(3.0, 2.0, 1.0),
            },
        ];
        clip.tracks.push(BoneTrack {
            bone: child,
            translations,
            rotations: Vec::new(),
        });
        clip.add_scale_track(child, scales);

        let mut pose = Vec::new();
        clip.sample(&skel, 5.25, false, &mut pose);
        assert!((pose[child.0 as usize].position.x - 52.5 * 0.25).abs() < 1e-4);
        assert!((pose[child.0 as usize].scale.x - 2.05).abs() < 1e-4);
        assert!((pose[child.0 as usize].scale.y - 1.525).abs() < 1e-4);

        let requests: Vec<RigEvalRequest<'_>> = (0..24)
            .map(|i| RigEvalRequest {
                skeleton: &skel,
                clip: &clip,
                time_sec: (i as f32) * 0.4,
                looping: true,
            })
            .collect();
        let pool = monorok_core::JobPool::new(4);
        let par = evaluate_rigs_parallel(&pool, &requests);
        assert_eq!(par.len(), requests.len());
        for (req, out) in requests.iter().zip(&par) {
            let mut seq_lp = Vec::new();
            let mut seq_mp = Vec::new();
            let mut seq_mats = Vec::new();
            req.clip
                .sample(req.skeleton, req.time_sec, req.looping, &mut seq_lp);
            req.skeleton
                .evaluate_skinning_palette(&seq_lp, &mut seq_mp, &mut seq_mats)
                .unwrap();
            assert_eq!(out.local_pose, seq_lp);
            assert_eq!(out.skin_matrices, seq_mats);
        }
    }
}
