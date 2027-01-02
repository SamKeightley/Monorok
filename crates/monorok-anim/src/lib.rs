#![forbid(unsafe_code)]
//! monorok-anim: Skeletal hierarchy (ANIM-001), keyframe clip sampling & crossfade pose
//! blending (ANIM-002), dual-buffer skinned mesh vertices (ANIM-003), and analytical
//! Two-Bone Inverse Kinematics (ANIM-004).

pub mod blending;
pub mod ik;
pub mod motion_matching;
pub mod skeleton;
pub mod skinning;
pub mod state_machine;

pub use blending::{
    blend_local_poses, blend_masked_poses, extract_root_motion_delta, inertialize_pose_step,
    solve_damped_look_at_quat, AnimationClip, BlendSpace1D, BlendSpace2D, BlendSpaceScratch,
    BoneMask, BoneScaleTrack, BoneTrack, Keyframe,
};
pub use ik::{blend_pose_with_ragdoll, solve_two_bone_ik_positions, FootIkLeg, FootIkRig};
pub(crate) use ik::{local_from_parent_and_model, quat_from_arc};
pub use motion_matching::{
    ArmIkChain, InertializedMotionMatcher, LedgeGrabTarget, LedgeMantleIkRig, MotionFeature16,
    MotionFrameEntry, MotionMatchingDatabase,
};
pub use skeleton::{AnimError, BoneId, Joint, Skeleton};
pub use skinning::{
    evaluate_rigs_parallel, DualSkinnedMeshBuffer, RigEvalOutput, RigEvalRequest, SkinVertex,
};
pub use state_machine::{
    solve_fabrik_chain, AnimNotifyMarker, AnimParamValue, AnimStateMachine, AnimStateMotion,
    AnimStateNode, AnimTransition, GpuSkinDualPalette, GpuSkinVertex, TransitionCondition,
};

#[cfg(test)]
mod tests;
