//! Skeleton hierarchy, joint descriptors, and forward-kinematics skinning palette evaluation.

use std::error::Error;
use std::fmt;

use monorok_core::Mat4;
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
