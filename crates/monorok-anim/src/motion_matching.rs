//! Feature-Normalized `F32x8` SIMD Motion Matching, Inertialized Pose Blending (`ANIM-005`),
//! and Analytical Two-Hand Ledge / Mantle / Climb Inverse Kinematics (`ANIM-006`).

use monorok_core::{F32x8, Quat, Vec2, Vec3};
use monorok_ecs::Transform;

use crate::{
    local_from_parent_and_model, quat_from_arc, solve_two_bone_ik_positions, AnimError,
    AnimationClip, BoneId, Skeleton,
};

/// 16-dimensional character-space motion feature vector (`2 × F32x8` 256-bit SIMD lanes):
/// - `[0..6]`: Future root trajectory `(x, z)` offsets at `+0.20s`, `+0.40s`, `+0.60s`
/// - `[6..12]`: Future root facing `(dx, dz)` unit directions at `+0.20s`, `+0.40s`, `+0.60s`
/// - `[12..14]`: Left foot character-local `(z_offset, speed)`
/// - `[14..16]`: Right foot character-local `(z_offset, speed)`
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MotionFeature16 {
    pub lanes: [f32; 16],
}

impl Default for MotionFeature16 {
    fn default() -> Self {
        Self { lanes: [0.0; 16] }
    }
}

impl MotionFeature16 {
    /// Builds a query feature vector from desired character-space future trajectory offsets,
    /// future facing directions, and current left/right foot phase state.
    #[must_use]
    pub fn from_trajectory_and_feet(
        traj_pos_xz: [Vec2; 3],
        traj_dir_xz: [Vec2; 3],
        left_foot_z_speed: Vec2,
        right_foot_z_speed: Vec2,
    ) -> Self {
        Self {
            lanes: [
                traj_pos_xz[0].x,
                traj_pos_xz[0].y,
                traj_pos_xz[1].x,
                traj_pos_xz[1].y,
                traj_pos_xz[2].x,
                traj_pos_xz[2].y,
                traj_dir_xz[0].x,
                traj_dir_xz[0].y,
                traj_dir_xz[1].x,
                traj_dir_xz[1].y,
                traj_dir_xz[2].x,
                traj_dir_xz[2].y,
                left_foot_z_speed.x,
                left_foot_z_speed.y,
                right_foot_z_speed.x,
                right_foot_z_speed.y,
            ],
        }
    }
}

/// Single indexed frame inside a [`MotionMatchingDatabase`].
#[derive(Clone, Copy, Debug)]
pub struct MotionFrameEntry {
    pub clip_index: u32,
    pub sample_time_sec: f32,
    pub raw_feature: MotionFeature16,
}

/// Z-score feature-normalized `F32x8` SIMD Motion Matching database (`ANIM-005`).
#[derive(Clone, Debug)]
pub struct MotionMatchingDatabase {
    clips: Vec<AnimationClip>,
    entries: Vec<MotionFrameEntry>,
    /// Normalized SoA-friendly `2 × [f32; 8]` blocks per entry for 2-instruction `F32x8` search.
    norm_lo: Vec<[f32; 8]>,
    norm_hi: Vec<[f32; 8]>,
    mean: [f32; 16],
    inv_std: [f32; 16],
    weights: [f32; 16],
    dirty: bool,
}

impl Default for MotionMatchingDatabase {
    fn default() -> Self {
        Self::new()
    }
}

impl MotionMatchingDatabase {
    #[must_use]
    pub fn new() -> Self {
        let mut weights = [1.0_f32; 16];
        // Emphasize responsive future trajectory & facing responsiveness while balancing foot phase.
        for w in &mut weights[0..6] {
            *w = 1.35;
        }
        for w in &mut weights[6..12] {
            *w = 1.15;
        }
        Self {
            clips: Vec::new(),
            entries: Vec::new(),
            norm_lo: Vec::new(),
            norm_hi: Vec::new(),
            mean: [0.0; 16],
            inv_std: [1.0; 16],
            weights,
            dirty: false,
        }
    }

    #[must_use]
    pub fn entry_count(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub const fn is_finalized(&self) -> bool {
        !self.dirty
    }

    #[must_use]
    pub fn clips(&self) -> &[AnimationClip] {
        &self.clips
    }

    #[must_use]
    pub fn entry(&self, index: usize) -> Option<&MotionFrameEntry> {
        self.entries.get(index)
    }

    /// Overrides per-dimension feature weights (`16` floats) and re-normalizes if entries exist.
    pub fn set_feature_weights(&mut self, weights: [f32; 16]) {
        self.weights = weights;
        if !self.entries.is_empty() {
            self.finalize();
        }
    }

    /// Samples `clip` at `sample_rate_hz`, automatically extracting root trajectory & foot features
    /// in character-root space, appending frames, and finalizing Z-score normalization.
    ///
    /// When adding multiple clips at once, prefer [`Self::add_clips_auto_extract_batch`] or
    /// [`Self::add_clip_auto_extract_unfinalized`] + a single [`Self::finalize`] to avoid
    /// `O(M^2)` repeated re-normalization.
    #[allow(clippy::too_many_arguments)]
    pub fn add_clip_auto_extract(
        &mut self,
        skeleton: &Skeleton,
        clip: AnimationClip,
        root_bone: BoneId,
        left_foot: BoneId,
        right_foot: BoneId,
        sample_rate_hz: f32,
        looping: bool,
    ) -> u32 {
        let clip_idx = self.add_clip_auto_extract_unfinalized(
            skeleton,
            clip,
            root_bone,
            left_foot,
            right_foot,
            sample_rate_hz,
            looping,
        );
        self.finalize();
        clip_idx
    }

    /// Samples `clip` and appends motion frames without re-normalizing the database; call
    /// [`Self::finalize`] once after all clips have been added.
    #[allow(clippy::too_many_arguments)]
    pub fn add_clip_auto_extract_unfinalized(
        &mut self,
        skeleton: &Skeleton,
        clip: AnimationClip,
        root_bone: BoneId,
        left_foot: BoneId,
        right_foot: BoneId,
        sample_rate_hz: f32,
        looping: bool,
    ) -> u32 {
        let mut lp_cur = Vec::with_capacity(skeleton.len());
        let mut mp_cur = Vec::with_capacity(skeleton.len());
        let mut lp_fut = Vec::with_capacity(skeleton.len());
        let mut mp_fut = Vec::with_capacity(skeleton.len());
        self.extract_clip_with_scratch(
            skeleton,
            clip,
            root_bone,
            left_foot,
            right_foot,
            sample_rate_hz,
            looping,
            &mut lp_cur,
            &mut mp_cur,
            &mut lp_fut,
            &mut mp_fut,
        )
    }

    /// Batch-extracts multiple `(clip, looping)` pairs reusing shared scratch buffers across all
    /// clips and running [`Self::finalize`] exactly once at the end.
    #[allow(clippy::too_many_arguments)]
    pub fn add_clips_auto_extract_batch<I>(
        &mut self,
        skeleton: &Skeleton,
        clips: I,
        root_bone: BoneId,
        left_foot: BoneId,
        right_foot: BoneId,
        sample_rate_hz: f32,
    ) -> Vec<u32>
    where
        I: IntoIterator<Item = (AnimationClip, bool)>,
    {
        let mut lp_cur = Vec::with_capacity(skeleton.len());
        let mut mp_cur = Vec::with_capacity(skeleton.len());
        let mut lp_fut = Vec::with_capacity(skeleton.len());
        let mut mp_fut = Vec::with_capacity(skeleton.len());
        let mut ids = Vec::new();
        for (clip, looping) in clips {
            let id = self.extract_clip_with_scratch(
                skeleton,
                clip,
                root_bone,
                left_foot,
                right_foot,
                sample_rate_hz,
                looping,
                &mut lp_cur,
                &mut mp_cur,
                &mut lp_fut,
                &mut mp_fut,
            );
            ids.push(id);
        }
        if !ids.is_empty() {
            self.finalize();
        }
        ids
    }

    #[allow(clippy::too_many_arguments)]
    fn extract_clip_with_scratch(
        &mut self,
        skeleton: &Skeleton,
        clip: AnimationClip,
        root_bone: BoneId,
        left_foot: BoneId,
        right_foot: BoneId,
        sample_rate_hz: f32,
        looping: bool,
        lp_cur: &mut Vec<Transform>,
        mp_cur: &mut Vec<Transform>,
        lp_fut: &mut Vec<Transform>,
        mp_fut: &mut Vec<Transform>,
    ) -> u32 {
        let clip_idx = self.clips.len() as u32;
        let hz = sample_rate_hz.clamp(10.0, 120.0);
        let dt = 1.0 / hz;
        let dur = clip.duration_sec.max(dt);
        let sample_count = ((dur * hz).round() as usize).max(1);
        self.entries.reserve(sample_count);

        let wrap_t = |t: f32| -> f32 {
            if looping && dur > 1e-4 {
                t.rem_euclid(dur)
            } else {
                t.clamp(0.0, dur)
            }
        };

        let eval_model = |t: f32, lp: &mut Vec<Transform>, mp: &mut Vec<Transform>| {
            clip.sample(skeleton, wrap_t(t), looping, lp);
            mp.clear();
            for (idx, joint) in skeleton.joints().iter().enumerate() {
                let model = match joint.parent {
                    Some(pid) => mp[pid.0 as usize].mul_transform(&lp[idx]),
                    None => lp[idx],
                };
                mp.push(model);
            }
        };

        for step in 0..sample_count {
            let t0 = (step as f32 * dt).min(dur);
            eval_model(t0, lp_cur, mp_cur);
            let r_idx = (root_bone.0 as usize).min(mp_cur.len().saturating_sub(1));
            let root_tr = mp_cur.get(r_idx).copied().unwrap_or(Transform::IDENTITY);
            let inv_root_rot = root_tr.rotation.conjugate();

            let mut traj_pos = [Vec2::ZERO; 3];
            let mut traj_dir = [Vec2::new(0.0, 1.0); 3];
            for (k, horizon) in [0.20_f32, 0.40, 0.60].into_iter().enumerate() {
                eval_model(t0 + horizon, lp_fut, mp_fut);
                let fut_root = mp_fut.get(r_idx).copied().unwrap_or(Transform::IDENTITY);
                let rel_p = inv_root_rot * (fut_root.position - root_tr.position);
                let rel_fwd = inv_root_rot * (fut_root.rotation * Vec3::Z);
                traj_pos[k] = Vec2::new(rel_p.x, rel_p.z);
                let fwd2 = Vec2::new(rel_fwd.x, rel_fwd.z);
                let fl = fwd2.length();
                traj_dir[k] = if fl > 1e-5 {
                    fwd2 / fl
                } else {
                    Vec2::new(0.0, 1.0)
                };
            }

            eval_model(t0 + dt, lp_fut, mp_fut);
            let foot_feat = |foot_bone: BoneId| -> Vec2 {
                let fi = (foot_bone.0 as usize).min(mp_cur.len().saturating_sub(1));
                let p0 = mp_cur.get(fi).map_or(Vec3::ZERO, |t| t.position);
                let p1 = mp_fut.get(fi).map_or(p0, |t| t.position);
                let local_p = inv_root_rot * (p0 - root_tr.position);
                let speed = (p1 - p0).length() * hz;
                Vec2::new(local_p.z, speed)
            };

            let feat = MotionFeature16::from_trajectory_and_feet(
                traj_pos,
                traj_dir,
                foot_feat(left_foot),
                foot_feat(right_foot),
            );
            self.entries.push(MotionFrameEntry {
                clip_index: clip_idx,
                sample_time_sec: t0,
                raw_feature: feat,
            });
        }

        self.clips.push(clip);
        self.dirty = true;
        clip_idx
    }

    /// Appends pre-authored `(sample_time_sec, feature)` entries without re-normalizing; call
    /// [`Self::finalize`] after all batch entries are pushed.
    pub fn push_manual_entry_unfinalized(
        &mut self,
        clip: AnimationClip,
        entries: &[(f32, MotionFeature16)],
    ) -> u32 {
        let clip_idx = self.clips.len() as u32;
        self.entries.reserve(entries.len());
        for &(t, raw_feature) in entries {
            self.entries.push(MotionFrameEntry {
                clip_index: clip_idx,
                sample_time_sec: t,
                raw_feature,
            });
        }
        self.clips.push(clip);
        self.dirty = true;
        clip_idx
    }

    /// Appends pre-authored `(sample_time_sec, feature)` entries and immediately re-normalizes.
    pub fn push_manual_entry(
        &mut self,
        clip: AnimationClip,
        entries: &[(f32, MotionFeature16)],
    ) -> u32 {
        let clip_idx = self.push_manual_entry_unfinalized(clip, entries);
        self.finalize();
        clip_idx
    }

    /// Computes Z-score `(mean, inv_std)` across all entries and packs weighted `2 × F32x8` blocks.
    pub fn finalize(&mut self) {
        let n = self.entries.len();
        if n == 0 {
            return;
        }
        let inv_n = 1.0 / (n as f32);
        let mut mean = [0.0_f32; 16];
        for e in &self.entries {
            for d in 0..16 {
                mean[d] += e.raw_feature.lanes[d];
            }
        }
        for m in &mut mean {
            *m *= inv_n;
        }

        let mut var = [0.0_f32; 16];
        for e in &self.entries {
            for d in 0..16 {
                let diff = e.raw_feature.lanes[d] - mean[d];
                var[d] += diff * diff;
            }
        }
        let mut inv_std = [1.0_f32; 16];
        for d in 0..16 {
            let std_dev = (var[d] * inv_n).sqrt();
            inv_std[d] = if std_dev > 1e-4 {
                self.weights[d].sqrt() / std_dev
            } else {
                self.weights[d].sqrt()
            };
        }

        self.mean = mean;
        self.inv_std = inv_std;
        self.norm_lo.clear();
        self.norm_hi.clear();
        self.norm_lo.reserve(n);
        self.norm_hi.reserve(n);

        for e in &self.entries {
            let mut lo = [0.0_f32; 8];
            let mut hi = [0.0_f32; 8];
            for d in 0..8 {
                lo[d] = (e.raw_feature.lanes[d] - mean[d]) * inv_std[d];
                hi[d] = (e.raw_feature.lanes[d + 8] - mean[d + 8]) * inv_std[d + 8];
            }
            self.norm_lo.push(lo);
            self.norm_hi.push(hi);
        }
        self.dirty = false;
    }

    /// Finds the indexed frame in `clip_index` whose `sample_time_sec` is closest to `playhead_sec`
    /// using cyclic wrap distance across the clip duration.
    #[must_use]
    pub fn find_nearest_entry_in_clip(&self, clip_index: u32, playhead_sec: f32) -> Option<usize> {
        let dur = self
            .clips
            .get(clip_index as usize)
            .map_or(1.0, |c| c.duration_sec.max(1e-4));
        let t = playhead_sec.rem_euclid(dur);
        let mut best: Option<(usize, f32)> = None;
        for (idx, entry) in self.entries.iter().enumerate() {
            if entry.clip_index != clip_index {
                continue;
            }
            let diff = (entry.sample_time_sec.rem_euclid(dur) - t).abs();
            let dist = diff.min(dur - diff);
            if best.is_none_or(|(_, best_d)| dist < best_d) {
                best = Some((idx, dist));
            }
        }
        best.map(|(idx, _)| idx)
    }

    /// Searches all normalized motion frames using `2 × F32x8` 256-bit SIMD squared Euclidean cost,
    /// returning `(best_entry_index, cost)` (`ANIM-005`).
    #[must_use]
    pub fn find_best_frame(
        &self,
        query: &MotionFeature16,
        current_entry: Option<usize>,
        switch_hysteresis_bias: f32,
    ) -> Option<(usize, f32)> {
        if self.entries.is_empty() {
            return None;
        }
        let mut q_lo_arr = [0.0_f32; 8];
        let mut q_hi_arr = [0.0_f32; 8];
        for d in 0..8 {
            q_lo_arr[d] = (query.lanes[d] - self.mean[d]) * self.inv_std[d];
            q_hi_arr[d] = (query.lanes[d + 8] - self.mean[d + 8]) * self.inv_std[d + 8];
        }
        let q_lo = F32x8::from_array(q_lo_arr);
        let q_hi = F32x8::from_array(q_hi_arr);

        let mut best_idx = 0usize;
        let mut best_cost = f32::INFINITY;

        if self.norm_lo.len() == self.entries.len() {
            for idx in 0..self.entries.len() {
                let d_lo = F32x8::from_array(self.norm_lo[idx]) - q_lo;
                let d_hi = F32x8::from_array(self.norm_hi[idx]) - q_hi;
                let mut cost = (d_lo * d_lo + d_hi * d_hi).horizontal_sum();
                if current_entry == Some(idx) {
                    cost -= switch_hysteresis_bias.max(0.0);
                }
                if cost < best_cost {
                    best_cost = cost;
                    best_idx = idx;
                }
            }
        } else {
            for (idx, e) in self.entries.iter().enumerate() {
                let mut cost = 0.0_f32;
                for d in 0..16 {
                    let diff = (e.raw_feature.lanes[d] - query.lanes[d]) * self.weights[d].sqrt();
                    cost += diff * diff;
                }
                if current_entry == Some(idx) {
                    cost -= switch_hysteresis_bias.max(0.0);
                }
                if cost < best_cost {
                    best_cost = cost;
                    best_idx = idx;
                }
            }
        }
        Some((best_idx, best_cost.max(0.0)))
    }
}

/// Stateful Motion Matcher combining `F32x8` database search with zero-allocation **Inertialization**
/// pose offset decay (`ANIM-005`) so switching clips produces seamless `C1`-smooth motion without
/// evaluating two animation clips simultaneously!
#[derive(Clone, Debug)]
pub struct InertializedMotionMatcher {
    pub current_entry: usize,
    pub playhead_sec: f32,
    pub search_interval_sec: f32,
    pub blend_half_life_sec: f32,
    search_timer_sec: f32,
    pos_offsets: Vec<Vec3>,
    rot_offsets_axis_angle: Vec<Vec3>,
    last_pose: Vec<Transform>,
}

impl InertializedMotionMatcher {
    #[must_use]
    pub fn new(blend_half_life_sec: f32, search_interval_sec: f32) -> Self {
        Self {
            current_entry: 0,
            playhead_sec: 0.0,
            search_interval_sec: search_interval_sec.max(0.016),
            blend_half_life_sec: blend_half_life_sec.max(0.02),
            search_timer_sec: f32::INFINITY,
            pos_offsets: Vec::new(),
            rot_offsets_axis_angle: Vec::new(),
            last_pose: Vec::new(),
        }
    }

    /// Updates database selection, advances playhead, applies critically damped inertialization
    /// offsets, and writes the resulting local pose into `out_local_pose` (`0` steady-state allocs).
    pub fn step_pose(
        &mut self,
        db: &MotionMatchingDatabase,
        skeleton: &Skeleton,
        query: &MotionFeature16,
        dt_sec: f32,
        out_local_pose: &mut Vec<Transform>,
    ) {
        let joint_count = skeleton.len();
        if db.entry_count() == 0 || joint_count == 0 {
            *out_local_pose = skeleton.rest_pose();
            return;
        }
        if self.pos_offsets.len() != joint_count {
            self.pos_offsets.resize(joint_count, Vec3::ZERO);
            self.rot_offsets_axis_angle.resize(joint_count, Vec3::ZERO);
        }

        let dt = dt_sec.max(0.0);
        if self.current_entry >= db.entry_count() {
            self.current_entry = 0;
        }

        // Compute the live pose entry corresponding to advancing the current clip by `dt`
        // so `switch_hysteresis_bias` tracks the live pose frame rather than the clip's initial frame.
        let cur_clip_u32 = db.entries[self.current_entry].clip_index;
        let cur_dur = db.clips[cur_clip_u32 as usize].duration_sec.max(1e-4);
        let next_playhead = (self.playhead_sec + dt).rem_euclid(cur_dur);
        let live_entry = if self.last_pose.is_empty() {
            self.current_entry
        } else {
            db.find_nearest_entry_in_clip(cur_clip_u32, next_playhead)
                .unwrap_or(self.current_entry)
        };

        self.search_timer_sec += dt;
        let mut switched_to: Option<usize> = None;
        if self.search_timer_sec >= self.search_interval_sec {
            self.search_timer_sec = 0.0;
            if let Some((best_idx, _)) = db.find_best_frame(query, Some(live_entry), 0.15) {
                if best_idx != live_entry || self.last_pose.is_empty() {
                    switched_to = Some(best_idx);
                }
            }
        }

        if let Some(target_entry) = switched_to {
            let entry = db.entries[target_entry];
            db.clips[entry.clip_index as usize].sample(
                skeleton,
                entry.sample_time_sec,
                true,
                out_local_pose,
            );
            if self.last_pose.len() == joint_count {
                // Capture inertial discontinuity `(prev_visual_pose - new_source_pose)`:
                for i in 0..joint_count {
                    self.pos_offsets[i] = self.last_pose[i].position - out_local_pose[i].position;
                    let mut dq = (self.last_pose[i].rotation
                        * out_local_pose[i].rotation.conjugate())
                    .normalize();
                    if dq.w < 0.0 {
                        dq = Quat::new(-dq.x, -dq.y, -dq.z, -dq.w);
                    }
                    let sin_half = (dq.x * dq.x + dq.y * dq.y + dq.z * dq.z).sqrt();
                    if sin_half > 1e-5 {
                        let angle = 2.0 * sin_half.atan2(dq.w);
                        let axis = Vec3::new(dq.x, dq.y, dq.z) / sin_half;
                        self.rot_offsets_axis_angle[i] = axis * angle;
                    } else {
                        self.rot_offsets_axis_angle[i] = Vec3::ZERO;
                    }
                }
            }
            self.current_entry = target_entry;
            self.playhead_sec = entry.sample_time_sec;
        } else {
            let clip_idx = cur_clip_u32 as usize;
            self.playhead_sec = next_playhead;
            self.current_entry = live_entry;
            db.clips[clip_idx].sample(skeleton, self.playhead_sec, true, out_local_pose);
        }

        // Exponentially decay inertialization offsets (`ln(2)`).
        let decay = (-std::f32::consts::LN_2 * dt_sec.max(0.0) / self.blend_half_life_sec).exp();
        for i in 0..joint_count {
            self.pos_offsets[i] *= decay;
            self.rot_offsets_axis_angle[i] *= decay;
            out_local_pose[i].position += self.pos_offsets[i];

            let ang = self.rot_offsets_axis_angle[i].length();
            if ang > 1e-5 {
                let axis = self.rot_offsets_axis_angle[i] / ang;
                let dq = Quat::from_axis_angle(axis, ang);
                out_local_pose[i].rotation = (dq * out_local_pose[i].rotation).normalize();
            }
        }

        self.last_pose.clear();
        self.last_pose.extend_from_slice(out_local_pose);
    }
}

// ============================================================================
// Analytical Two-Hand Ledge / Mantle / Climb Inverse Kinematics (`ANIM-006`)
// ============================================================================

/// Authoring descriptor for one arm driven by [`LedgeMantleIkRig`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ArmIkChain {
    pub shoulder_bone: BoneId,
    pub elbow_bone: BoneId,
    pub hand_bone: BoneId,
    pub elbow_pole_local: Vec3,
}

/// World-space ledge grab / vault target passed to [`LedgeMantleIkRig::solve_ledge_mantle`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LedgeGrabTarget {
    pub left_hand_world: Vec3,
    pub right_hand_world: Vec3,
    /// Outward wall normal facing toward the climbing character (`horizontal`).
    pub wall_outward_normal: Vec3,
    /// `0.0 = hanging grab`, `1.0 = hoisted atop ledge`, smoothly interpolating pelvis & hand weight.
    pub mantle_phase_01: f32,
    pub blend_weight: f32,
}

/// Solves coordinated pelvis/spine hoist + dual-arm analytical Two-Bone IK for parkour ledge grabs,
/// ladder rungs, and vaulting (`ANIM-006`).
#[derive(Clone, Debug)]
pub struct LedgeMantleIkRig {
    pub pelvis_bone: BoneId,
    pub left_arm: ArmIkChain,
    pub right_arm: ArmIkChain,
    pub hang_pelvis_drop_m: f32,
    pub wall_standoff_m: f32,
}

impl LedgeMantleIkRig {
    /// Adjusts `pelvis_bone` along the climb arc and solves left & right shoulder-elbow-hand IK
    /// against `target`, aligning palms flush to the ledge top & wall normal (`ANIM-006`).
    ///
    /// # Errors
    /// Returns [`AnimError::PoseLengthMismatch`] if `local_pose.len() != skeleton.len()`.
    pub fn solve_ledge_mantle(
        &self,
        skeleton: &Skeleton,
        root_world: &Transform,
        local_pose: &mut [Transform],
        target: &LedgeGrabTarget,
    ) -> Result<usize, AnimError> {
        let mut world_pose_scratch = Vec::with_capacity(skeleton.len());
        self.solve_ledge_mantle_with_scratch(
            skeleton,
            root_world,
            local_pose,
            target,
            &mut world_pose_scratch,
        )
    }

    /// Zero-steady-state-allocation variant of [`Self::solve_ledge_mantle`] reusing
    /// caller-owned `world_pose_scratch` across frames (`ANIM-006`).
    ///
    /// # Errors
    /// Returns [`AnimError::PoseLengthMismatch`] if `local_pose.len() != skeleton.len()`.
    #[allow(clippy::too_many_lines)]
    pub fn solve_ledge_mantle_with_scratch(
        &self,
        skeleton: &Skeleton,
        root_world: &Transform,
        local_pose: &mut [Transform],
        target: &LedgeGrabTarget,
        world_pose: &mut Vec<Transform>,
    ) -> Result<usize, AnimError> {
        let n = skeleton.len();
        if local_pose.len() != n {
            return Err(AnimError::PoseLengthMismatch {
                expected: n,
                actual: local_pose.len(),
            });
        }
        let w = target.blend_weight.clamp(0.0, 1.0);
        if n == 0 || w <= 1e-4 {
            return Ok(0);
        }

        world_pose.reserve(n.saturating_sub(world_pose.len()));
        let eval_world = |lp: &[Transform], out: &mut Vec<Transform>| {
            out.clear();
            for (idx, joint) in skeleton.joints().iter().enumerate() {
                let m = match joint.parent {
                    Some(pid) => out[pid.0 as usize].mul_transform(&lp[idx]),
                    None => root_world.mul_transform(&lp[idx]),
                };
                out.push(m);
            }
        };
        eval_world(local_pose, world_pose);

        let phase = target.mantle_phase_01.clamp(0.0, 1.0);
        let ledge_mid = (target.left_hand_world + target.right_hand_world) * 0.5;
        let wall_n = if target.wall_outward_normal.length_sq() > 1e-6 {
            target.wall_outward_normal.normalize_or_zero()
        } else {
            -Vec3::Z
        };

        // Smoothly arc pelvis from hanging below ledge (`phase = 0`) to standing above ledge (`phase = 1`).
        let p_idx = self.pelvis_bone.0 as usize;
        if p_idx < n {
            let hang_pos =
                ledge_mid + wall_n * self.wall_standoff_m - Vec3::Y * self.hang_pelvis_drop_m;
            let stand_pos = ledge_mid - wall_n * 0.20 + Vec3::Y * 0.90;
            let arc_lift = (phase * std::f32::consts::PI).sin() * 0.18;
            let desired_pelvis = hang_pos.lerp(stand_pos, phase) + Vec3::Y * arc_lift;

            let mut p_world = world_pose[p_idx];
            p_world.position = p_world.position.lerp(desired_pelvis, w);
            let parent_w = skeleton.joints()[p_idx]
                .parent
                .map_or(*root_world, |pid| world_pose[pid.0 as usize]);
            local_pose[p_idx] = local_from_parent_and_model(Some(&parent_w), &p_world);
            eval_world(local_pose, world_pose);
        }

        // Release hands smoothly during final 25% of standing mantle (`phase > 0.75`).
        let hand_w = w * (1.0 - ((phase - 0.75) / 0.25).clamp(0.0, 1.0));
        if hand_w <= 1e-4 {
            return Ok(0);
        }

        let mut solved_arms = 0usize;
        for (arm, hand_goal) in [
            (self.left_arm, target.left_hand_world),
            (self.right_arm, target.right_hand_world),
        ] {
            let (s_idx, e_idx, h_idx) = (
                arm.shoulder_bone.0 as usize,
                arm.elbow_bone.0 as usize,
                arm.hand_bone.0 as usize,
            );
            if s_idx >= n || e_idx >= n || h_idx >= n {
                continue;
            }
            let s_pos = world_pose[s_idx].position;
            let e_pos = world_pose[e_idx].position;
            let h_pos = world_pose[h_idx].position;
            let upper_len = s_pos.distance(e_pos).max(1e-3);
            let lower_len = e_pos.distance(h_pos).max(1e-3);
            let blended_goal = h_pos.lerp(hand_goal, hand_w);
            let pole_world = s_pos + (root_world.rotation * arm.elbow_pole_local);

            let (ik_elbow, ik_hand) =
                solve_two_bone_ik_positions(s_pos, upper_len, lower_len, blended_goal, pole_world);

            let s_delta = quat_from_arc(e_pos - s_pos, ik_elbow - s_pos);
            let mut new_s = world_pose[s_idx];
            new_s.rotation = (s_delta * new_s.rotation).normalize();
            let s_parent = skeleton.joints()[s_idx]
                .parent
                .map_or(*root_world, |pid| world_pose[pid.0 as usize]);
            local_pose[s_idx] = local_from_parent_and_model(Some(&s_parent), &new_s);
            eval_world(local_pose, world_pose);

            let cur_e = world_pose[e_idx].position;
            let cur_h = world_pose[h_idx].position;
            let e_delta = quat_from_arc(cur_h - cur_e, ik_hand - cur_e);
            let mut new_e = world_pose[e_idx];
            new_e.rotation = (e_delta * new_e.rotation).normalize();
            let e_parent = skeleton.joints()[e_idx]
                .parent
                .map_or(*root_world, |pid| world_pose[pid.0 as usize]);
            local_pose[e_idx] = local_from_parent_and_model(Some(&e_parent), &new_e);
            eval_world(local_pose, world_pose);

            // Align hand forward into wall (`-wall_n`) for flush ledge grip.
            let grip_rot = quat_from_arc(Vec3::Z, -wall_n);
            let mut new_h = world_pose[h_idx];
            new_h.rotation = new_h
                .rotation
                .slerp((grip_rot * new_h.rotation).normalize(), hand_w);
            let h_parent = skeleton.joints()[h_idx]
                .parent
                .map_or(*root_world, |pid| world_pose[pid.0 as usize]);
            local_pose[h_idx] = local_from_parent_and_model(Some(&h_parent), &new_h);
            eval_world(local_pose, world_pose);
            solved_arms += 1;
        }

        Ok(solved_arms)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BoneTrack, Keyframe};
    use monorok_core::Mat4;

    fn build_climb_test_skeleton() -> (
        Skeleton,
        BoneId,
        BoneId,
        BoneId,
        BoneId,
        BoneId,
        BoneId,
        BoneId,
    ) {
        let mut skel = Skeleton::new();
        let pelvis = skel
            .add_joint(
                "Pelvis",
                None,
                Transform::from_xyz(0.0, 1.0, 0.0),
                Mat4::IDENTITY,
            )
            .unwrap();
        let l_sh = skel
            .add_joint(
                "L_Shoulder",
                Some(pelvis),
                Transform::from_xyz(-0.25, 0.45, 0.0),
                Mat4::IDENTITY,
            )
            .unwrap();
        let l_el = skel
            .add_joint(
                "L_Elbow",
                Some(l_sh),
                Transform::from_xyz(0.0, 0.30, 0.0),
                Mat4::IDENTITY,
            )
            .unwrap();
        let l_hd = skel
            .add_joint(
                "L_Hand",
                Some(l_el),
                Transform::from_xyz(0.0, 0.28, 0.0),
                Mat4::IDENTITY,
            )
            .unwrap();
        let r_sh = skel
            .add_joint(
                "R_Shoulder",
                Some(pelvis),
                Transform::from_xyz(0.25, 0.45, 0.0),
                Mat4::IDENTITY,
            )
            .unwrap();
        let r_el = skel
            .add_joint(
                "R_Elbow",
                Some(r_sh),
                Transform::from_xyz(0.0, 0.30, 0.0),
                Mat4::IDENTITY,
            )
            .unwrap();
        let r_hd = skel
            .add_joint(
                "R_Hand",
                Some(r_el),
                Transform::from_xyz(0.0, 0.28, 0.0),
                Mat4::IDENTITY,
            )
            .unwrap();
        (skel, pelvis, l_sh, l_el, l_hd, r_sh, r_el, r_hd)
    }

    #[test]
    fn simd8_motion_matching_selects_sprint_vs_idle_and_inertializes_smoothly() {
        let (skel, pelvis, l_sh, _l_el, l_hd, _r_sh, _r_el, r_hd) = build_climb_test_skeleton();
        let _ = l_sh;

        let mut idle_clip = AnimationClip::new("Idle", 1.0);
        idle_clip.tracks.push(BoneTrack {
            bone: pelvis,
            translations: vec![
                Keyframe {
                    time_sec: 0.0,
                    value: Vec3::new(0.0, 1.0, 0.0),
                },
                Keyframe {
                    time_sec: 1.0,
                    value: Vec3::new(0.0, 1.0, 0.0),
                },
            ],
            rotations: Vec::new(),
        });

        let mut sprint_clip = AnimationClip::new("SprintForward", 1.0);
        sprint_clip.tracks.push(BoneTrack {
            bone: pelvis,
            translations: vec![
                Keyframe {
                    time_sec: 0.0,
                    value: Vec3::new(0.0, 1.0, 0.0),
                },
                Keyframe {
                    time_sec: 1.0,
                    value: Vec3::new(0.0, 1.0, 5.0),
                },
            ],
            rotations: Vec::new(),
        });

        let mut db = MotionMatchingDatabase::new();
        let idle_id = db.add_clip_auto_extract(&skel, idle_clip, pelvis, l_hd, r_hd, 30.0, false);
        let sprint_id =
            db.add_clip_auto_extract(&skel, sprint_clip, pelvis, l_hd, r_hd, 30.0, false);
        assert!(db.entry_count() >= 60);

        let sprint_query = MotionFeature16::from_trajectory_and_feet(
            [
                Vec2::new(0.0, 1.0),
                Vec2::new(0.0, 2.0),
                Vec2::new(0.0, 3.0),
            ],
            [Vec2::new(0.0, 1.0); 3],
            Vec2::new(0.0, 5.0),
            Vec2::new(0.0, 5.0),
        );
        let (best_sprint, _) = db.find_best_frame(&sprint_query, None, 0.0).unwrap();
        assert_eq!(db.entry(best_sprint).unwrap().clip_index, sprint_id);

        let idle_query = MotionFeature16::from_trajectory_and_feet(
            [Vec2::ZERO; 3],
            [Vec2::new(0.0, 1.0); 3],
            Vec2::ZERO,
            Vec2::ZERO,
        );
        let (best_idle, _) = db.find_best_frame(&idle_query, None, 0.0).unwrap();
        assert_eq!(db.entry(best_idle).unwrap().clip_index, idle_id);

        let mut matcher = InertializedMotionMatcher::new(0.08, 0.05);
        let mut pose = Vec::new();
        matcher.step_pose(&db, &skel, &idle_query, 1.0 / 60.0, &mut pose);
        matcher.search_timer_sec = 1.0; // Trigger immediate switch to SprintForward
        matcher.step_pose(&db, &skel, &sprint_query, 1.0 / 60.0, &mut pose);
        assert_eq!(
            db.entry(matcher.current_entry).unwrap().clip_index,
            sprint_id
        );
        assert_eq!(pose.len(), skel.len());
    }

    #[test]
    fn ledge_mantle_ik_reaches_both_handholds_within_arm_reach() {
        let (skel, pelvis, l_sh, l_el, l_hd, r_sh, r_el, r_hd) = build_climb_test_skeleton();
        let rig = LedgeMantleIkRig {
            pelvis_bone: pelvis,
            left_arm: ArmIkChain {
                shoulder_bone: l_sh,
                elbow_bone: l_el,
                hand_bone: l_hd,
                elbow_pole_local: Vec3::new(-0.3, -0.2, -0.4),
            },
            right_arm: ArmIkChain {
                shoulder_bone: r_sh,
                elbow_bone: r_el,
                hand_bone: r_hd,
                elbow_pole_local: Vec3::new(0.3, -0.2, -0.4),
            },
            hang_pelvis_drop_m: 0.75,
            wall_standoff_m: 0.30,
        };

        let mut local_pose = skel.rest_pose();
        let target = LedgeGrabTarget {
            left_hand_world: Vec3::new(-0.28, 2.0, 0.0),
            right_hand_world: Vec3::new(0.28, 2.0, 0.0),
            wall_outward_normal: Vec3::new(0.0, 0.0, -1.0),
            mantle_phase_01: 0.0,
            blend_weight: 1.0,
        };
        let solved = rig
            .solve_ledge_mantle(&skel, &Transform::IDENTITY, &mut local_pose, &target)
            .unwrap();
        assert_eq!(solved, 2);

        let mut model_pose = Vec::new();
        let mut skin_mats = Vec::new();
        skel.evaluate_skinning_palette(&local_pose, &mut model_pose, &mut skin_mats)
            .unwrap();
        assert!(
            model_pose[l_hd.0 as usize]
                .position
                .distance(target.left_hand_world)
                < 0.03
        );
        assert!(
            model_pose[r_hd.0 as usize]
                .position
                .distance(target.right_hand_world)
                < 0.03
        );
    }

    #[test]
    fn inertialized_motion_matcher_advances_current_entry_with_playhead() {
        let (skel, pelvis, _l_sh, _l_el, l_hd, _r_sh, _r_el, r_hd) = build_climb_test_skeleton();
        let mut walk_clip = AnimationClip::new("Walk", 1.0);
        walk_clip.tracks.push(BoneTrack {
            bone: pelvis,
            translations: vec![
                Keyframe {
                    time_sec: 0.0,
                    value: Vec3::new(0.0, 1.0, 0.0),
                },
                Keyframe {
                    time_sec: 1.0,
                    value: Vec3::new(0.0, 1.0, 2.0),
                },
            ],
            rotations: Vec::new(),
        });

        let mut db = MotionMatchingDatabase::new();
        db.add_clip_auto_extract(&skel, walk_clip, pelvis, l_hd, r_hd, 30.0, true);
        let start_feat = db.entry(0).unwrap().raw_feature;

        // Large search interval so playhead advances along the clip without switching.
        let mut matcher = InertializedMotionMatcher::new(0.08, 10.0);
        let mut pose = Vec::new();
        matcher.step_pose(&db, &skel, &start_feat, 0.0, &mut pose);
        let initial_entry = matcher.current_entry;
        let initial_time = db.entry(initial_entry).unwrap().sample_time_sec;

        for _ in 0..10 {
            matcher.step_pose(&db, &skel, &start_feat, 1.0 / 30.0, &mut pose);
        }
        let advanced_time = db.entry(matcher.current_entry).unwrap().sample_time_sec;
        assert_ne!(matcher.current_entry, initial_entry);
        assert!(
            (advanced_time - (initial_time + 10.0 / 30.0).rem_euclid(1.0)).abs() < 0.05,
            "current_entry time ({advanced_time}) did not track playhead ({})",
            matcher.playhead_sec
        );
    }

    #[test]
    fn batch_clip_extraction_matches_incremental_and_finalizes_once() {
        let (skel, pelvis, _l_sh, _l_el, l_hd, _r_sh, _r_el, r_hd) = build_climb_test_skeleton();
        let make_clip = |name: &str, dz: f32| {
            let mut c = AnimationClip::new(name, 1.0);
            c.tracks.push(BoneTrack {
                bone: pelvis,
                translations: vec![
                    Keyframe {
                        time_sec: 0.0,
                        value: Vec3::new(0.0, 1.0, 0.0),
                    },
                    Keyframe {
                        time_sec: 1.0,
                        value: Vec3::new(0.0, 1.0, dz),
                    },
                ],
                rotations: Vec::new(),
            });
            c
        };

        let mut db_seq = MotionMatchingDatabase::new();
        db_seq.add_clip_auto_extract(&skel, make_clip("A", 0.0), pelvis, l_hd, r_hd, 20.0, false);
        db_seq.add_clip_auto_extract(&skel, make_clip("B", 3.0), pelvis, l_hd, r_hd, 20.0, false);

        let mut db_batch = MotionMatchingDatabase::new();
        let ids = db_batch.add_clips_auto_extract_batch(
            &skel,
            vec![(make_clip("A", 0.0), false), (make_clip("B", 3.0), false)],
            pelvis,
            l_hd,
            r_hd,
            20.0,
        );
        assert_eq!(ids, vec![0, 1]);
        assert!(db_batch.is_finalized());
        assert_eq!(db_seq.entry_count(), db_batch.entry_count());

        let q = MotionFeature16::from_trajectory_and_feet(
            [
                Vec2::new(0.0, 0.6),
                Vec2::new(0.0, 1.2),
                Vec2::new(0.0, 1.8),
            ],
            [Vec2::new(0.0, 1.0); 3],
            Vec2::new(0.0, 3.0),
            Vec2::new(0.0, 3.0),
        );
        assert_eq!(
            db_seq.find_best_frame(&q, None, 0.0),
            db_batch.find_best_frame(&q, None, 0.0)
        );
    }
}
