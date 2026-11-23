//! Reversible Undo/Redo editor command stack (`TOOL-003`).

use monorok_core::Vec3;
use monorok_ecs::{Transform, World};
use monorok_scene::{Scene, SceneError};

/// Reversible scene editing action recorded by [`EditorCommandStack`] (`TOOL-003`).
#[derive(Clone, Debug, PartialEq)]
pub enum EditorCommand {
    SetLocalPosition {
        node_id: u32,
        before: Transform,
        after: Transform,
    },
    SetLocalTransform {
        node_id: u32,
        before: Transform,
        after: Transform,
    },
    SetNodeActive {
        node_id: u32,
        before: bool,
        after: bool,
    },
    ReparentNode {
        node_id: u32,
        old_parent: u32,
        new_parent: u32,
    },
    SetMaterialSlot {
        node_id: u32,
        before: u32,
        after: u32,
    },
    SetLinearVelocity {
        node_id: u32,
        before: Vec3,
        after: Vec3,
    },
}

impl EditorCommand {
    fn apply_state(
        &self,
        scene: &mut Scene,
        world: Option<&mut World>,
        forward: bool,
    ) -> Result<(), SceneError> {
        match *self {
            Self::SetLocalPosition {
                node_id,
                before,
                after,
            }
            | Self::SetLocalTransform {
                node_id,
                before,
                after,
            } => {
                let target = if forward { after } else { before };
                scene.set_local_transform(node_id, target)?;
                scene.propagate_transforms(world);
                Ok(())
            }
            Self::SetNodeActive {
                node_id,
                before,
                after,
            } => {
                scene.set_node_active(node_id, if forward { after } else { before })?;
                scene.propagate_transforms(world);
                Ok(())
            }
            Self::ReparentNode {
                node_id,
                old_parent,
                new_parent,
            } => {
                scene.reparent_node(node_id, if forward { new_parent } else { old_parent })?;
                scene.propagate_transforms(world);
                Ok(())
            }
            Self::SetMaterialSlot {
                node_id,
                before,
                after,
            } => {
                let node = scene
                    .nodes()
                    .get(node_id as usize)
                    .ok_or(SceneError::NodeNotFound(node_id))?;
                if let (Some(ent), Some(w)) = (node.entity, world) {
                    if let Some(r) = w.renderables.get_mut_tracked(ent, w.tick) {
                        r.material_slot = if forward { after } else { before };
                    }
                }
                Ok(())
            }
            Self::SetLinearVelocity {
                node_id,
                before,
                after,
            } => {
                let node = scene
                    .nodes()
                    .get(node_id as usize)
                    .ok_or(SceneError::NodeNotFound(node_id))?;
                if let (Some(ent), Some(w)) = (node.entity, world) {
                    if let Some(v) = w.velocities.get_mut_tracked(ent, w.tick) {
                        v.linear = if forward { after } else { before };
                    }
                }
                Ok(())
            }
        }
    }
}

/// Undo/Redo history stack for `monorok-studio` (`TOOL-003`).
#[derive(Clone, Debug, Default)]
pub struct EditorCommandStack {
    undo_stack: Vec<EditorCommand>,
    redo_stack: Vec<EditorCommand>,
}

impl EditorCommandStack {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
        }
    }

    #[must_use]
    pub fn can_undo(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    #[must_use]
    pub fn can_redo(&self) -> bool {
        !self.redo_stack.is_empty()
    }

    #[must_use]
    pub fn undo_depth(&self) -> usize {
        self.undo_stack.len()
    }

    /// Executes `cmd`, clears the redo branch, and pushes `cmd` onto the undo stack.
    ///
    /// # Errors
    /// Returns [`SceneError`] if applying `cmd` fails on `scene`.
    pub fn execute(
        &mut self,
        cmd: EditorCommand,
        scene: &mut Scene,
        world: Option<&mut World>,
    ) -> Result<(), SceneError> {
        cmd.apply_state(scene, world, true)?;
        self.redo_stack.clear();
        self.undo_stack.push(cmd);
        Ok(())
    }

    /// Reverts the most recent command and pushes it onto the redo stack.
    ///
    /// # Errors
    /// Returns [`SceneError`] if reverting fails on `scene`.
    pub fn undo(
        &mut self,
        scene: &mut Scene,
        world: Option<&mut World>,
    ) -> Result<bool, SceneError> {
        let Some(cmd) = self.undo_stack.pop() else {
            return Ok(false);
        };
        cmd.apply_state(scene, world, false)?;
        self.redo_stack.push(cmd);
        Ok(true)
    }

    /// Re-applies the most recently undone command.
    ///
    /// # Errors
    /// Returns [`SceneError`] if re-applying fails on `scene`.
    pub fn redo(
        &mut self,
        scene: &mut Scene,
        world: Option<&mut World>,
    ) -> Result<bool, SceneError> {
        let Some(cmd) = self.redo_stack.pop() else {
            return Ok(false);
        };
        cmd.apply_state(scene, world, true)?;
        self.undo_stack.push(cmd);
        Ok(true)
    }
}
