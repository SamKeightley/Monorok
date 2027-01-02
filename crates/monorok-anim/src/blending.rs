//! Keyframe clip sampling, crossfade pose blending, 1D/2D blend spaces, inertialization,
//! root-motion delta extraction, and damped look-at solving (ANIM-001, ANIM-002).

use monorok_core::{F32x4, Quat, Quatx4, Vec3, Vec3x4};
use monorok_ecs::Transform;

use crate::skeleton::{BoneId, Skeleton};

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
