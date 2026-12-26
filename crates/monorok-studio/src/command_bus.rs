//! Unified Typed Studio Command Bus & Deterministic Luau Macro Recorder (`TOOL-010`).
//!
//! Enforces Interlinked's `ui-engineering` headless parity invariant: every GUI button,
//! hotkey, radial pie slice, CLI `studio-ctl` command, and automated QA harness dispatches
//! through the exact same serializable [`StudioAction`] enum and deterministic [`StudioCommandBus`].

use std::fmt::Write as _;

use monorok_core::Vec3;
use monorok_ecs::{Transform, World};
use monorok_scene::{Scene, SceneError};

use crate::commands::{EditorCommand, EditorCommandStack};

/// Contextual Studio authoring mode (UE5 Modes + Unity 6 Tool Contexts + Monorok T-PIE).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StudioMode {
    #[default]
    Select = 0,
    WhiteBox = 1,
    SculptTerrain = 2,
    PcgScatter = 3,
    Sequencer = 4,
    TimeTravelPie = 5,
}

impl StudioMode {
    pub const ALL: [Self; 6] = [
        Self::Select,
        Self::WhiteBox,
        Self::SculptTerrain,
        Self::PcgScatter,
        Self::Sequencer,
        Self::TimeTravelPie,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Select => "Select",
            Self::WhiteBox => "WhiteBox",
            Self::SculptTerrain => "Sculpt",
            Self::PcgScatter => "PCG",
            Self::Sequencer => "Sequencer",
            Self::TimeTravelPie => "T-PIE",
        }
    }

    #[must_use]
    pub const fn from_idx(idx: usize) -> Self {
        match idx {
            1 => Self::WhiteBox,
            2 => Self::SculptTerrain,
            3 => Self::PcgScatter,
            4 => Self::Sequencer,
            5 => Self::TimeTravelPie,
            _ => Self::Select,
        }
    }
}

/// Serializable, headless-executable Studio command covering GUI, CLI, macros, and agent control.
#[derive(Clone, Debug, PartialEq)]
pub enum StudioAction {
    SpawnNode {
        name: String,
        parent: u32,
        position: Vec3,
    },
    SetPosition {
        node_id: u32,
        position: Vec3,
    },
    SetTransform {
        node_id: u32,
        transform: Transform,
    },
    SetActive {
        node_id: u32,
        active: bool,
    },
    Reparent {
        node_id: u32,
        new_parent: u32,
    },
    SetMaterialSlot {
        node_id: u32,
        material_slot: u32,
    },
    SetMode {
        mode: StudioMode,
    },
    ApplySiMatter {
        node_id: u32,
        preset_id: String,
    },
    Undo,
    Redo,
}

impl StudioAction {
    /// Emits a clean, deterministic Luau studio macro statement reproducing this action.
    #[must_use]
    pub fn to_luau_statement(&self) -> String {
        match self {
            Self::SpawnNode {
                name,
                parent,
                position,
            } => format!(
                "studio.spawn_node({name:?}, {parent}, vec3({:.3}, {:.3}, {:.3}))",
                position.x, position.y, position.z
            ),
            Self::SetPosition { node_id, position } => format!(
                "studio.set_position({node_id}, vec3({:.3}, {:.3}, {:.3}))",
                position.x, position.y, position.z
            ),
            Self::SetTransform { node_id, transform } => format!(
                "studio.set_transform({node_id}, vec3({:.3}, {:.3}, {:.3}), vec3({:.3}, {:.3}, {:.3}))",
                transform.position.x,
                transform.position.y,
                transform.position.z,
                transform.scale.x,
                transform.scale.y,
                transform.scale.z
            ),
            Self::SetActive { node_id, active } => {
                format!("studio.set_active({node_id}, {active})")
            }
            Self::Reparent {
                node_id,
                new_parent,
            } => format!("studio.reparent({node_id}, {new_parent})"),
            Self::SetMaterialSlot {
                node_id,
                material_slot,
            } => format!("studio.set_material_slot({node_id}, {material_slot})"),
            Self::SetMode { mode } => format!("studio.set_mode({:?})", mode.label()),
            Self::ApplySiMatter { node_id, preset_id } => {
                format!("studio.apply_si_matter({node_id}, {preset_id:?})")
            }
            Self::Undo => "studio.undo()".to_string(),
            Self::Redo => "studio.redo()".to_string(),
        }
    }
}

/// Structured outcome emitted by [`StudioCommandBus::dispatch`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StudioActionOutcome {
    pub spawned_node: Option<u32>,
    pub undo_depth: usize,
    pub mode: StudioMode,
    pub summary: String,
}

/// Records user/agent [`StudioAction`] sequences and compiles them into reusable `.luau` tools.
#[derive(Clone, Debug, Default)]
pub struct MacroRecorder {
    recording: bool,
    steps: Vec<StudioAction>,
}

impl MacroRecorder {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            recording: false,
            steps: Vec::new(),
        }
    }

    pub fn start(&mut self) {
        self.steps.clear();
        self.recording = true;
    }

    pub fn stop(&mut self) {
        self.recording = false;
    }

    #[must_use]
    pub const fn is_recording(&self) -> bool {
        self.recording
    }

    #[must_use]
    pub fn steps(&self) -> &[StudioAction] {
        &self.steps
    }

    pub fn record(&mut self, action: &StudioAction) {
        if self.recording {
            self.steps.push(action.clone());
        }
    }

    /// Exports all recorded actions as a deterministic, self-contained `.luau` studio macro script.
    #[must_use]
    pub fn export_luau(&self, macro_name: &str) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "-- Monorok Studio Recorded Macro: {macro_name}\n-- Deterministic Command-Bus Playback\nfunction run_macro()"
        );
        for step in &self.steps {
            out.push_str("    ");
            out.push_str(&step.to_luau_statement());
            out.push('\n');
        }
        out.push_str("end\n");
        out
    }
}

/// Unified headless-parity command bus driving both interactive UI and CLI/agent automation.
#[derive(Clone, Debug, Default)]
pub struct StudioCommandBus {
    pub mode: StudioMode,
    pub history: EditorCommandStack,
    pub macro_recorder: MacroRecorder,
    pub applied_si_matter: Vec<(u32, String)>,
    executed_count: u64,
}

impl StudioCommandBus {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub const fn executed_count(&self) -> u64 {
        self.executed_count
    }

    /// Executes `action` deterministically against `scene` and optional `world`, recording undo & macro steps.
    ///
    /// # Errors
    /// Returns [`SceneError`] if a referenced node or hierarchy invariant is invalid.
    #[allow(clippy::too_many_lines)]
    pub fn dispatch(
        &mut self,
        action: StudioAction,
        scene: &mut Scene,
        world: Option<&mut World>,
    ) -> Result<StudioActionOutcome, SceneError> {
        self.macro_recorder.record(&action);
        let mut spawned_node = None;
        let summary = match action {
            StudioAction::SpawnNode {
                name,
                parent,
                position,
            } => {
                let id = scene.add_child_node(
                    parent,
                    &name,
                    Transform::from_position(position),
                    None,
                )?;
                scene.propagate_transforms(world);
                spawned_node = Some(id);
                format!("Spawned node '{name}' (#{id})")
            }
            StudioAction::SetPosition { node_id, position } => {
                let before = scene
                    .nodes()
                    .get(node_id as usize)
                    .ok_or(SceneError::NodeNotFound(node_id))?
                    .local_transform;
                let mut after = before;
                after.position = position;
                self.history.execute(
                    EditorCommand::SetLocalPosition {
                        node_id,
                        before,
                        after,
                    },
                    scene,
                    world,
                )?;
                format!("Moved node #{node_id}")
            }
            StudioAction::SetTransform { node_id, transform } => {
                let before = scene
                    .nodes()
                    .get(node_id as usize)
                    .ok_or(SceneError::NodeNotFound(node_id))?
                    .local_transform;
                self.history.execute(
                    EditorCommand::SetLocalTransform {
                        node_id,
                        before,
                        after: transform,
                    },
                    scene,
                    world,
                )?;
                format!("Transformed node #{node_id}")
            }
            StudioAction::SetActive { node_id, active } => {
                let before = scene
                    .nodes()
                    .get(node_id as usize)
                    .ok_or(SceneError::NodeNotFound(node_id))?
                    .active;
                self.history.execute(
                    EditorCommand::SetNodeActive {
                        node_id,
                        before,
                        after: active,
                    },
                    scene,
                    world,
                )?;
                format!("Set node #{node_id} active={active}")
            }
            StudioAction::Reparent {
                node_id,
                new_parent,
            } => {
                let old_parent = scene
                    .nodes()
                    .get(node_id as usize)
                    .ok_or(SceneError::NodeNotFound(node_id))?
                    .parent
                    .unwrap_or(0);
                self.history.execute(
                    EditorCommand::ReparentNode {
                        node_id,
                        old_parent,
                        new_parent,
                    },
                    scene,
                    world,
                )?;
                format!("Reparented #{node_id} -> #{new_parent}")
            }
            StudioAction::SetMaterialSlot {
                node_id,
                material_slot,
            } => {
                let before = scene
                    .nodes()
                    .get(node_id as usize)
                    .ok_or(SceneError::NodeNotFound(node_id))?
                    .entity
                    .and_then(|e| world.as_ref().and_then(|w| w.renderables.get(e)))
                    .map_or(0, |r| r.material_slot);
                self.history.execute(
                    EditorCommand::SetMaterialSlot {
                        node_id,
                        before,
                        after: material_slot,
                    },
                    scene,
                    world,
                )?;
                format!("Assigned material #{material_slot} to node #{node_id}")
            }
            StudioAction::SetMode { mode } => {
                self.mode = mode;
                format!("Switched mode -> {}", mode.label())
            }
            StudioAction::ApplySiMatter { node_id, preset_id } => {
                if scene.nodes().get(node_id as usize).is_none() {
                    return Err(SceneError::NodeNotFound(node_id));
                }
                self.applied_si_matter.push((node_id, preset_id.clone()));
                format!("Applied SI-Matter '{preset_id}' to node #{node_id}")
            }
            StudioAction::Undo => {
                let ok = self.history.undo(scene, world)?;
                if ok {
                    "Undid last action".to_string()
                } else {
                    "Nothing to undo".to_string()
                }
            }
            StudioAction::Redo => {
                let ok = self.history.redo(scene, world)?;
                if ok {
                    "Redid action".to_string()
                } else {
                    "Nothing to redo".to_string()
                }
            }
        };

        self.executed_count += 1;
        Ok(StudioActionOutcome {
            spawned_node,
            undo_depth: self.history.undo_depth(),
            mode: self.mode,
            summary,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use monorok_scene::SceneId;

    #[test]
    fn command_bus_executes_undoes_redoes_and_exports_luau_macro() {
        let mut scene = Scene::new(SceneId(1), "studio_bus_test", "studio_bus_test.mrkpak");
        let mut bus = StudioCommandBus::new();
        bus.macro_recorder.start();

        let spawned = bus
            .dispatch(
                StudioAction::SpawnNode {
                    name: "HeroPillar".into(),
                    parent: 0,
                    position: Vec3::new(2.0, 0.0, -4.0),
                },
                &mut scene,
                None,
            )
            .expect("spawn succeeds");
        let id = spawned.spawned_node.expect("node id");

        bus.dispatch(
            StudioAction::SetPosition {
                node_id: id,
                position: Vec3::new(6.0, 1.5, -4.0),
            },
            &mut scene,
            None,
        )
        .expect("move succeeds");
        assert!((scene.nodes()[id as usize].local_transform.position.x - 6.0).abs() < 1e-4);

        bus.dispatch(StudioAction::Undo, &mut scene, None)
            .expect("undo succeeds");
        assert!((scene.nodes()[id as usize].local_transform.position.x - 2.0).abs() < 1e-4);

        bus.dispatch(StudioAction::Redo, &mut scene, None)
            .expect("redo succeeds");
        assert!((scene.nodes()[id as usize].local_transform.position.x - 6.0).abs() < 1e-4);

        bus.macro_recorder.stop();
        let luau = bus.macro_recorder.export_luau("place_hero_pillar");
        assert!(luau.contains("studio.spawn_node(\"HeroPillar\""));
        assert!(luau.contains("studio.set_position("));
        assert!(luau.contains("studio.undo()"));
    }
}
