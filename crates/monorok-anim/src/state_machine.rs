//! Declarative `AnimStateMachine` (named states, parameter-driven transition predicates,
//! crossfade + exponential inertialization, timeline `AnimNotify` footstep/combat events) and
//! multi-bone `FABRIK` Inverse Kinematics chain solver (`SPEC.md ANIM-002`, `ANIM-004`).

use std::collections::BTreeMap;

use monorok_core::{Mat4, Vec3};
use monorok_ecs::Transform;

use crate::{
    blend_local_poses, inertialize_pose_step, AnimationClip, BlendSpace1D, BlendSpace2D, Skeleton,
};

/// Parameter value driving [`AnimStateMachine`] transitions and blend spaces (`ANIM-002`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AnimParamValue {
    Float(f32),
    Bool(bool),
    Trigger(bool),
}

/// Predicate evaluated on [`AnimStateMachine`] parameters to trigger state transitions (`ANIM-002`).
#[derive(Clone, Debug, PartialEq)]
pub enum TransitionCondition {
    FloatGreater(String, f32),
    FloatLess(String, f32),
    BoolEquals(String, bool),
    TriggerSet(String),
    MinStateTime(f32),
}

/// Timeline event marker (`time_sec`, `event_tag`) emitted when a state's playhead crosses `time_sec`.
#[derive(Clone, Debug, PartialEq)]
pub struct AnimNotifyMarker {
    pub time_sec: f32,
    pub tag: String,
}

/// Motion generator owned by an [`AnimStateNode`] (`ANIM-002`).
#[derive(Clone, Debug)]
pub enum AnimStateMotion {
    Clip {
        clip: AnimationClip,
        looping: bool,
    },
    Blend1D {
        space: BlendSpace1D,
        param_name: String,
        cycle_duration_sec: f32,
    },
    Blend2D {
        space: BlendSpace2D,
        param_x: String,
        param_y: String,
        cycle_duration_sec: f32,
    },
}

impl AnimStateMotion {
    #[must_use]
    pub fn duration_sec(&self) -> f32 {
        match self {
            Self::Clip { clip, .. } => clip.duration_sec.max(1e-4),
            Self::Blend1D {
                cycle_duration_sec, ..
            }
            | Self::Blend2D {
                cycle_duration_sec, ..
            } => cycle_duration_sec.max(1e-4),
        }
    }

    #[must_use]
    pub const fn is_looping(&self) -> bool {
        match self {
            Self::Clip { looping, .. } => *looping,
            Self::Blend1D { .. } | Self::Blend2D { .. } => true,
        }
    }
}

/// Named animation state node with motion generator and timeline `AnimNotify` markers (`ANIM-002`).
#[derive(Clone, Debug)]
pub struct AnimStateNode {
    pub name: String,
    pub motion: AnimStateMotion,
    pub notifies: Vec<AnimNotifyMarker>,
}

/// Directed transition rule between two state indices (`ANIM-002`).
#[derive(Clone, Debug)]
pub struct AnimTransition {
    pub from_state: usize,
    pub to_state: usize,
    pub conditions: Vec<TransitionCondition>,
    pub blend_duration_sec: f32,
    pub inertialize_half_life_sec: f32,
}

#[derive(Clone, Copy, Debug)]
struct ActiveCrossfade {
    from_state: usize,
    from_playhead: f32,
    elapsed: f32,
    duration: f32,
    use_frozen_from: bool,
}

/// Declarative animation state machine supporting clips, 1D/2D blend spaces, parameter predicates,
/// crossfade + inertialized transitions, and deterministic timeline `AnimNotify` events (`ANIM-002`).
#[derive(Clone, Debug, Default)]
pub struct AnimStateMachine {
    states: Vec<AnimStateNode>,
    transitions: Vec<AnimTransition>,
    params: BTreeMap<String, AnimParamValue>,
    current_state: usize,
    playhead_sec: f32,
    state_elapsed_sec: f32,
    crossfade: Option<ActiveCrossfade>,
    frozen_crossfade_from: Vec<Transform>,
    active_half_life_sec: f32,
    inertial_pose: Vec<Transform>,
    scratch_a: Vec<Transform>,
    scratch_b: Vec<Transform>,
    scratch_target: Vec<Transform>,
    fired_notifies: Vec<String>,
}

impl AnimStateMachine {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            states: Vec::new(),
            transitions: Vec::new(),
            params: BTreeMap::new(),
            current_state: 0,
            playhead_sec: 0.0,
            state_elapsed_sec: 0.0,
            crossfade: None,
            frozen_crossfade_from: Vec::new(),
            active_half_life_sec: 0.0,
            inertial_pose: Vec::new(),
            scratch_a: Vec::new(),
            scratch_b: Vec::new(),
            scratch_target: Vec::new(),
            fired_notifies: Vec::new(),
        }
    }

    pub fn add_state(&mut self, node: AnimStateNode) -> usize {
        let id = self.states.len();
        self.states.push(node);
        id
    }

    pub fn add_transition(&mut self, transition: AnimTransition) {
        self.transitions.push(transition);
    }

    pub fn set_float(&mut self, name: impl Into<String>, value: f32) {
        self.params
            .insert(name.into(), AnimParamValue::Float(value));
    }

    pub fn set_bool(&mut self, name: impl Into<String>, value: bool) {
        self.params.insert(name.into(), AnimParamValue::Bool(value));
    }

    pub fn fire_trigger(&mut self, name: impl Into<String>) {
        self.params
            .insert(name.into(), AnimParamValue::Trigger(true));
    }

    #[must_use]
    pub const fn current_state_index(&self) -> usize {
        self.current_state
    }

    #[must_use]
    pub fn current_state_name(&self) -> Option<&str> {
        self.states.get(self.current_state).map(|s| s.name.as_str())
    }

    pub fn drain_notifies(&mut self) -> std::vec::Drain<'_, String> {
        self.fired_notifies.drain(..)
    }

    fn get_float(&self, name: &str) -> f32 {
        match self.params.get(name) {
            Some(&AnimParamValue::Float(v)) => v,
            _ => 0.0,
        }
    }

    fn condition_matches(&self, cond: &TransitionCondition) -> bool {
        match cond {
            TransitionCondition::FloatGreater(k, thresh) => self.get_float(k) > *thresh,
            TransitionCondition::FloatLess(k, thresh) => self.get_float(k) < *thresh,
            TransitionCondition::BoolEquals(k, expected) => {
                matches!(self.params.get(k), Some(&AnimParamValue::Bool(b)) if b == *expected)
            }
            TransitionCondition::TriggerSet(k) => {
                matches!(self.params.get(k), Some(&AnimParamValue::Trigger(true)))
            }
            TransitionCondition::MinStateTime(min_t) => self.state_elapsed_sec >= *min_t,
        }
    }

    fn sample_state_into(
        state: &AnimStateNode,
        params: &BTreeMap<String, AnimParamValue>,
        skeleton: &Skeleton,
        playhead: f32,
        out: &mut Vec<Transform>,
    ) {
        let float_param = |k: &str| -> f32 {
            match params.get(k) {
                Some(&AnimParamValue::Float(v)) => v,
                _ => 0.0,
            }
        };
        match &state.motion {
            AnimStateMotion::Clip { clip, looping } => {
                clip.sample(skeleton, playhead, *looping, out);
            }
            AnimStateMotion::Blend1D {
                space, param_name, ..
            } => {
                space.sample(skeleton, float_param(param_name), playhead, out);
            }
            AnimStateMotion::Blend2D {
                space,
                param_x,
                param_y,
                ..
            } => {
                space.sample(
                    skeleton,
                    float_param(param_x),
                    float_param(param_y),
                    playhead,
                    out,
                );
            }
        }
    }

    /// Steps the state machine by `dt_sec`, evaluates transitions, collects `AnimNotify` markers,
    /// and writes the resulting local pose into `out_pose` (`ANIM-002`).
    #[allow(clippy::too_many_lines)]
    pub fn step(&mut self, skeleton: &Skeleton, dt_sec: f32, out_pose: &mut Vec<Transform>) {
        if self.states.is_empty() {
            *out_pose = skeleton.rest_pose();
            return;
        }
        let dt = dt_sec.max(0.0);

        // 1. Check outgoing transitions from `self.current_state`.
        let matched_idx = self.transitions.iter().position(|tr| {
            tr.from_state == self.current_state
                && tr.to_state < self.states.len()
                && tr.conditions.iter().all(|c| self.condition_matches(c))
        });

        if let Some(t_idx) = matched_idx {
            let tr = self.transitions[t_idx].clone();
            for cond in &tr.conditions {
                if let TransitionCondition::TriggerSet(k) = cond {
                    self.params
                        .insert(k.clone(), AnimParamValue::Trigger(false));
                }
            }
            if tr.blend_duration_sec > 1e-4 {
                // If interrupting an in-flight crossfade, freeze the live blended pose so the new
                // crossfade continues seamlessly instead of snapping to 100% `from_state`.
                let use_frozen_from =
                    if self.crossfade.is_some() && self.scratch_target.len() == skeleton.len() {
                        self.frozen_crossfade_from.clone_from(&self.scratch_target);
                        true
                    } else {
                        false
                    };
                self.crossfade = Some(ActiveCrossfade {
                    from_state: self.current_state,
                    from_playhead: self.playhead_sec,
                    elapsed: 0.0,
                    duration: tr.blend_duration_sec,
                    use_frozen_from,
                });
            } else {
                self.crossfade = None;
            }
            self.active_half_life_sec = tr.inertialize_half_life_sec;
            self.current_state = tr.to_state;
            self.playhead_sec = 0.0;
            self.state_elapsed_sec = 0.0;
        }

        // 2. Advance playhead and collect crossed `AnimNotify` markers.
        let active_node = &self.states[self.current_state];
        let dur = active_node.motion.duration_sec();
        let looping = active_node.motion.is_looping();
        let prev_t = self.playhead_sec;
        let at_state_start = self.state_elapsed_sec == 0.0 && prev_t == 0.0;
        let raw_next = prev_t + dt;
        self.state_elapsed_sec += dt;

        if dt > 0.0 {
            for marker in &active_node.notifies {
                let mt = marker.time_sec.clamp(0.0, dur);
                let crossed = if looping && raw_next >= dur {
                    let wrapped = raw_next.rem_euclid(dur);
                    let before_wrap = if at_state_start {
                        mt >= prev_t && mt <= dur
                    } else {
                        mt > prev_t && mt <= dur
                    };
                    before_wrap || (mt >= 0.0 && mt <= wrapped)
                } else if at_state_start {
                    mt >= prev_t && mt <= raw_next.min(dur)
                } else {
                    mt > prev_t && mt <= raw_next.min(dur)
                };
                if crossed {
                    self.fired_notifies.push(marker.tag.clone());
                }
            }
        }
        self.playhead_sec = if looping {
            raw_next.rem_euclid(dur)
        } else {
            raw_next.min(dur)
        };

        // 3. Evaluate active state + optional crossfade blend.
        Self::sample_state_into(
            &self.states[self.current_state],
            &self.params,
            skeleton,
            self.playhead_sec,
            &mut self.scratch_b,
        );

        if let Some(mut cf) = self.crossfade {
            cf.elapsed += dt;
            cf.from_playhead += dt;
            if cf.elapsed >= cf.duration {
                self.crossfade = None;
                self.scratch_target.clone_from(&self.scratch_b);
            } else {
                let w = (cf.elapsed / cf.duration).clamp(0.0, 1.0);
                if cf.use_frozen_from && self.frozen_crossfade_from.len() == skeleton.len() {
                    blend_local_poses(
                        &self.frozen_crossfade_from,
                        &self.scratch_b,
                        w,
                        &mut self.scratch_target,
                    );
                } else {
                    Self::sample_state_into(
                        &self.states[cf.from_state],
                        &self.params,
                        skeleton,
                        cf.from_playhead,
                        &mut self.scratch_a,
                    );
                    blend_local_poses(
                        &self.scratch_a,
                        &self.scratch_b,
                        w,
                        &mut self.scratch_target,
                    );
                }
                self.crossfade = Some(cf);
            }
        } else {
            self.scratch_target.clone_from(&self.scratch_b);
        }

        // 4. Optional exponential inertialization smoothing.
        if self.inertial_pose.len() != skeleton.len() {
            self.inertial_pose.clone_from(&self.scratch_target);
        } else if self.active_half_life_sec > 1e-4 {
            inertialize_pose_step(
                &mut self.inertial_pose,
                &self.scratch_target,
                self.active_half_life_sec,
                dt,
            );
        } else {
            self.inertial_pose.clone_from(&self.scratch_target);
        }

        out_pose.clone_from(&self.inertial_pose);
    }
}

// ============================================================================
// Multi-Bone `FABRIK` Inverse Kinematics Chain Solver (`ANIM-004`)
// ============================================================================

/// Solves Forward And Backward Reaching Inverse Kinematics (`FABRIK`) in-place over an `N`-joint
/// world-space chain `chain_positions` (`N >= 2`), preserving exact segment lengths and optional
/// maximum joint bend cone `max_cone_angle_rad`, returning final end-effector error (`ANIM-004`).
pub fn solve_fabrik_chain(
    chain_positions: &mut [Vec3],
    target: Vec3,
    max_cone_angle_rad: Option<f32>,
    tolerance: f32,
    max_iterations: usize,
) -> f32 {
    let n = chain_positions.len();
    if n < 2 {
        return 0.0;
    }
    let root_origin = chain_positions[0];
    let mut lengths = Vec::with_capacity(n - 1);
    let mut total_reach = 0.0_f32;
    for i in 0..(n - 1) {
        let len = chain_positions[i]
            .distance(chain_positions[i + 1])
            .max(1e-4);
        lengths.push(len);
        total_reach += len;
    }

    let root_to_target = target - root_origin;
    let dist_to_target = root_to_target.length();
    if dist_to_target >= total_reach {
        // Target unreachable: stretch chain straight toward target.
        let dir = if dist_to_target > 1e-6 {
            root_to_target / dist_to_target
        } else {
            Vec3::NEG_Z
        };
        for i in 0..(n - 1) {
            chain_positions[i + 1] = chain_positions[i] + dir * lengths[i];
        }
        return chain_positions[n - 1].distance(target);
    }

    let tol = tolerance.max(1e-4);
    for _ in 0..max_iterations.max(1) {
        if chain_positions[n - 1].distance(target) <= tol {
            break;
        }
        // Backward pass: pull from end-effector `n - 1` back to root `0`.
        chain_positions[n - 1] = target;
        for i in (0..(n - 1)).rev() {
            let dir = (chain_positions[i] - chain_positions[i + 1]).normalize_or_zero();
            let safe_d = if dir == Vec3::ZERO { Vec3::Y } else { dir };
            chain_positions[i] = chain_positions[i + 1] + safe_d * lengths[i];
        }

        // Forward pass: re-anchor root `0` and propagate outward with optional cone clamping.
        chain_positions[0] = root_origin;
        for i in 0..(n - 1) {
            let mut dir = (chain_positions[i + 1] - chain_positions[i]).normalize_or_zero();
            if dir == Vec3::ZERO {
                dir = Vec3::NEG_Z;
            }
            if let (Some(max_rad), true) = (max_cone_angle_rad, i > 0) {
                let parent_dir = (chain_positions[i] - chain_positions[i - 1]).normalize_or_zero();
                if parent_dir != Vec3::ZERO {
                    let cos_ang = parent_dir.dot(dir).clamp(-1.0, 1.0);
                    let ang = cos_ang.acos();
                    if ang > max_rad {
                        let raw_axis = parent_dir.cross(dir);
                        let axis = if raw_axis.length_sq() > 1e-8 {
                            raw_axis.normalize_or_zero()
                        } else if parent_dir.y.abs() < 0.9 {
                            parent_dir.cross(Vec3::Y).normalize_or_zero()
                        } else {
                            parent_dir.cross(Vec3::X).normalize_or_zero()
                        };
                        if axis != Vec3::ZERO {
                            dir = (monorok_core::Quat::from_axis_angle(axis, max_rad) * parent_dir)
                                .normalize_or_zero();
                        }
                    }
                }
            }
            chain_positions[i + 1] = chain_positions[i] + dir * lengths[i];
        }
    }

    chain_positions[n - 1].distance(target)
}

// ============================================================================
// GPU Compute Dual-Buffer Skinning `#[repr(C)]` Contracts (`shaders/gpu_skinning.slang`)
// ============================================================================

/// 48-byte `#[repr(C, align(16))]` bind-pose vertex matching `struct GpuSkinVertex` in `shaders/gpu_skinning.slang`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuSkinVertex {
    pub bind_position: [f32; 3],
    pub pad0: f32,
    pub bone_indices: [u32; 4],
    pub bone_weights: [f32; 4],
}

/// 2,048-byte `#[repr(C, align(16))]` dual current/previous 16-bone palette uniform matching
/// `struct GpuSkinDualPalette` in `shaders/gpu_skinning.slang` (`ANIM-003`, `SHD-004`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuSkinDualPalette {
    pub curr_bones: [Mat4; 16],
    pub prev_bones: [Mat4; 16],
}

const _: () = {
    assert!(std::mem::size_of::<GpuSkinVertex>() == 48);
    assert!(std::mem::size_of::<GpuSkinDualPalette>() == 2048);
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BoneTrack, Keyframe};
    use monorok_core::Quat;

    #[test]
    fn anim_state_machine_transitions_notifies_and_fabrik_chain_converge() {
        let mut skel = Skeleton::new();
        let root = skel
            .add_joint("Root", None, Transform::IDENTITY, Mat4::IDENTITY)
            .unwrap();
        let hand = skel
            .add_joint(
                "Hand",
                Some(root),
                Transform::from_xyz(0.0, 1.0, 0.0),
                Mat4::IDENTITY,
            )
            .unwrap();

        let idle_clip = AnimationClip::new("Idle", 1.0);
        let mut run_clip = AnimationClip::new("Run", 0.6);
        run_clip.tracks.push(BoneTrack {
            bone: hand,
            translations: vec![
                Keyframe {
                    time_sec: 0.0,
                    value: Vec3::new(0.0, 1.0, 0.0),
                },
                Keyframe {
                    time_sec: 0.6,
                    value: Vec3::new(1.2, 1.0, 0.0),
                },
            ],
            rotations: vec![Keyframe {
                time_sec: 0.0,
                value: Quat::IDENTITY,
            }],
        });

        let mut sm = AnimStateMachine::new();
        let st_idle = sm.add_state(AnimStateNode {
            name: "Idle".to_string(),
            motion: AnimStateMotion::Clip {
                clip: idle_clip,
                looping: true,
            },
            notifies: Vec::new(),
        });
        let st_run = sm.add_state(AnimStateNode {
            name: "Run".to_string(),
            motion: AnimStateMotion::Clip {
                clip: run_clip,
                looping: true,
            },
            notifies: vec![
                AnimNotifyMarker {
                    time_sec: 0.15,
                    tag: "footstep_l".to_string(),
                },
                AnimNotifyMarker {
                    time_sec: 0.45,
                    tag: "footstep_r".to_string(),
                },
            ],
        });
        sm.add_transition(AnimTransition {
            from_state: st_idle,
            to_state: st_run,
            conditions: vec![TransitionCondition::FloatGreater("speed".to_string(), 2.0)],
            blend_duration_sec: 0.15,
            inertialize_half_life_sec: 0.05,
        });

        let mut pose = Vec::new();
        sm.set_float("speed", 0.5);
        sm.step(&skel, 0.1, &mut pose);
        assert_eq!(sm.current_state_name(), Some("Idle"));

        // Exceed speed threshold -> transitions into Run and fires both footstep notifies over 0.7s!
        sm.set_float("speed", 4.5);
        let mut events = Vec::new();
        for _ in 0..7 {
            sm.step(&skel, 0.1, &mut pose);
            events.extend(sm.drain_notifies());
        }
        assert_eq!(sm.current_state_name(), Some("Run"));
        assert!(events.contains(&"footstep_l".to_string()));
        assert!(events.contains(&"footstep_r".to_string()));
        assert!(pose[hand.0 as usize].position.x > 0.1);

        // Multi-bone 4-joint FABRIK chain (`total reach = 3.0m`) converges onto `(1.6, 1.2, -0.5)`!
        let mut chain = [
            Vec3::ZERO,
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 2.0, 0.0),
            Vec3::new(0.0, 3.0, 0.0),
        ];
        let target = Vec3::new(1.6, 1.2, -0.5);
        let err = solve_fabrik_chain(&mut chain, target, Some(1.35), 1e-3, 20);
        assert!(err < 0.02);
        assert!(chain[0].distance(Vec3::ZERO) < 1e-5);
        for seg in chain.windows(2) {
            assert!((seg[0].distance(seg[1]) - 1.0).abs() < 1e-3);
        }
    }

    #[test]
    fn state_machine_fires_zero_time_notify_and_blends_interrupted_crossfade_smoothly() {
        let mut skel = Skeleton::new();
        let root = skel
            .add_joint("Root", None, Transform::IDENTITY, Mat4::IDENTITY)
            .unwrap();

        let make_const_clip = |name: &str, x: f32| {
            let mut c = AnimationClip::new(name, 0.5);
            c.tracks.push(BoneTrack {
                bone: root,
                translations: vec![
                    Keyframe {
                        time_sec: 0.0,
                        value: Vec3::new(x, 0.0, 0.0),
                    },
                    Keyframe {
                        time_sec: 0.5,
                        value: Vec3::new(x, 0.0, 0.0),
                    },
                ],
                rotations: Vec::new(),
            });
            c
        };

        let mut sm = AnimStateMachine::new();
        let st_a = sm.add_state(AnimStateNode {
            name: "A".to_string(),
            motion: AnimStateMotion::Clip {
                clip: make_const_clip("A", 0.0),
                looping: true,
            },
            notifies: vec![AnimNotifyMarker {
                time_sec: 0.0,
                tag: "on_start".to_string(),
            }],
        });
        let st_b = sm.add_state(AnimStateNode {
            name: "B".to_string(),
            motion: AnimStateMotion::Clip {
                clip: make_const_clip("B", 10.0),
                looping: true,
            },
            notifies: Vec::new(),
        });
        let st_c = sm.add_state(AnimStateNode {
            name: "C".to_string(),
            motion: AnimStateMotion::Clip {
                clip: make_const_clip("C", 20.0),
                looping: true,
            },
            notifies: Vec::new(),
        });
        sm.add_transition(AnimTransition {
            from_state: st_a,
            to_state: st_b,
            conditions: vec![TransitionCondition::TriggerSet("go_b".to_string())],
            blend_duration_sec: 0.5,
            inertialize_half_life_sec: 0.0,
        });
        sm.add_transition(AnimTransition {
            from_state: st_b,
            to_state: st_c,
            conditions: vec![TransitionCondition::TriggerSet("go_c".to_string())],
            blend_duration_sec: 0.5,
            inertialize_half_life_sec: 0.0,
        });

        // First step from t=0.0 must emit `time_sec == 0.0` notify once (not miss or double-fire).
        let mut pose = Vec::new();
        sm.step(&skel, 0.1, &mut pose);
        let first_notifies: Vec<_> = sm.drain_notifies().collect();
        assert_eq!(first_notifies, vec!["on_start".to_string()]);
        sm.step(&skel, 0.1, &mut pose);
        assert!(sm.drain_notifies().next().is_none());

        // Start crossfade A(0.0) -> B(10.0) over 0.5s, advance 0.1s (20% -> x = 2.0).
        sm.fire_trigger("go_b");
        sm.step(&skel, 0.1, &mut pose);
        let x_before_interrupt = pose[0].position.x;
        assert!((x_before_interrupt - 2.0).abs() < 1e-3);

        // Interrupt crossfade into C(20.0) over 0.5s and step 0.05s (10%):
        // Smooth blend from frozen 2.0 -> 20.0 gives ~3.8 (whereas snapping to B=10.0 would jump to 11.0!).
        sm.fire_trigger("go_c");
        sm.step(&skel, 0.05, &mut pose);
        let x_after_interrupt = pose[0].position.x;
        assert!(
            (x_after_interrupt - 3.8).abs() < 0.25,
            "interrupted crossfade snapped instead of blending smoothly: x={x_after_interrupt}"
        );
    }
}
