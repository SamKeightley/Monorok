//! Analytical two-bone inverse kinematics, grounded foot-IK rig solving, and ragdoll pose blending (ANIM-004).

use monorok_core::{Quat, Vec3};
use monorok_ecs::Transform;

use crate::skeleton::{AnimError, BoneId, Skeleton};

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

pub(crate) fn quat_from_arc(from_dir: Vec3, to_dir: Vec3) -> Quat {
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

pub(crate) fn local_from_parent_and_model(
    parent: Option<&Transform>,
    model: &Transform,
) -> Transform {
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
