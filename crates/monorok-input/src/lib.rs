#![forbid(unsafe_code)]
//! `monorok-input`: Platform-agnostic desktop input abstraction layer.
//! Normalizes keyboard, mouse, and gamepad state into remappable game actions
//! quantized to deterministic `[-1000, 1000]` fixed-point frames for bit-exact replays.

use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum KeyCode {
    KeyW,
    KeyA,
    KeyS,
    KeyD,
    KeyE,
    KeyF,
    KeyQ,
    Space,
    ShiftLeft,
    ControlLeft,
    Escape,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MouseButton {
    Left,
    Right,
    Middle,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MouseAxis {
    DeltaX,
    DeltaY,
    WheelY,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum GamepadButton {
    South,
    East,
    West,
    North,
    LeftShoulder,
    RightShoulder,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum GamepadAxis {
    LeftStickX,
    LeftStickY,
    RightStickX,
    RightStickY,
    LeftTrigger,
    RightTrigger,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum InputSource {
    Key(KeyCode),
    MouseButton(MouseButton),
    MouseAxis(MouseAxis),
    GamepadButton(GamepadButton),
    GamepadAxis(GamepadAxis),
}

/// Hardware-independent snapshot populated each frame by `monorok-platform`.
#[derive(Clone, Debug, Default)]
pub struct RawInputState {
    pub keys_down: BTreeSet<KeyCode>,
    pub mouse_buttons_down: BTreeSet<MouseButton>,
    pub gamepad_buttons_down: BTreeSet<GamepadButton>,
    pub mouse_delta: (f32, f32),
    pub mouse_wheel_y: f32,
    pub gamepad_axes: BTreeMap<GamepadAxis, f32>,
}

impl RawInputState {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn press_key(&mut self, key: KeyCode) {
        self.keys_down.insert(key);
    }

    pub fn release_key(&mut self, key: KeyCode) {
        self.keys_down.remove(&key);
    }

    pub fn set_gamepad_axis(&mut self, axis: GamepadAxis, value: f32) {
        self.gamepad_axes.insert(axis, value.clamp(-1.0, 1.0));
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ActionId(pub u16);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActionKind {
    Digital,
    Axis,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InputBinding {
    pub source: InputSource,
    pub scale: f32,
}

#[derive(Clone, Debug)]
pub struct ActionDescriptor {
    pub id: ActionId,
    pub name: String,
    pub kind: ActionKind,
    pub deadzone: f32,
    pub bindings: Vec<InputBinding>,
}

/// Quantized fixed-point action state (`[-1000, +1000]`) safe for network & replay logs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeterministicInputFrame {
    pub tick: u64,
    pub values_milli: BTreeMap<ActionId, i16>,
}

impl DeterministicInputFrame {
    pub fn axis_f32(&self, id: ActionId) -> f32 {
        self.values_milli.get(&id).copied().unwrap_or(0) as f32 / 1000.0
    }

    pub fn is_pressed(&self, id: ActionId) -> bool {
        self.values_milli.get(&id).copied().unwrap_or(0).abs() >= 500
    }
}

/// Applies radial/axial deadzone rescaling and quantizes to milli-units (`[-1000, 1000]`).
pub fn quantize_with_deadzone(raw: f32, deadzone: f32) -> i16 {
    let clamped = raw.clamp(-1.0, 1.0);
    let abs = clamped.abs();
    if abs < deadzone {
        return 0;
    }
    let norm = (abs - deadzone) / (1.0 - deadzone).max(0.001);
    let signed = if clamped < 0.0 { -norm } else { norm };
    (signed * 1000.0).round() as i16
}

/// Maps abstract game actions to one or more keyboard, mouse, or gamepad inputs.
#[derive(Clone, Debug, Default)]
pub struct ActionMap {
    actions: BTreeMap<ActionId, ActionDescriptor>,
}

impl ActionMap {
    pub const fn new() -> Self {
        Self {
            actions: BTreeMap::new(),
        }
    }

    pub fn register_action(
        &mut self,
        id: ActionId,
        name: impl Into<String>,
        kind: ActionKind,
        deadzone: f32,
    ) {
        self.actions.insert(
            id,
            ActionDescriptor {
                id,
                name: name.into(),
                kind,
                deadzone: deadzone.clamp(0.0, 0.9),
                bindings: Vec::new(),
            },
        );
    }

    pub fn bind(&mut self, id: ActionId, source: InputSource, scale: f32) -> bool {
        let Some(desc) = self.actions.get_mut(&id) else {
            return false;
        };
        if desc.bindings.iter().any(|b| b.source == source) {
            return false;
        }
        desc.bindings.push(InputBinding { source, scale });
        true
    }

    pub fn unbind(&mut self, id: ActionId, source: InputSource) -> bool {
        let Some(desc) = self.actions.get_mut(&id) else {
            return false;
        };
        let before = desc.bindings.len();
        desc.bindings.retain(|b| b.source != source);
        desc.bindings.len() != before
    }

    pub fn sample_frame(&self, raw: &RawInputState, tick: u64) -> DeterministicInputFrame {
        let mut values_milli = BTreeMap::new();

        for (&id, desc) in &self.actions {
            let mut best: i16 = 0;
            for binding in &desc.bindings {
                let sample_q: i16 = match binding.source {
                    InputSource::Key(k) => {
                        if raw.keys_down.contains(&k) {
                            (binding.scale.clamp(-1.0, 1.0) * 1000.0).round() as i16
                        } else {
                            0
                        }
                    }
                    InputSource::MouseButton(mb) => {
                        if raw.mouse_buttons_down.contains(&mb) {
                            (binding.scale.clamp(-1.0, 1.0) * 1000.0).round() as i16
                        } else {
                            0
                        }
                    }
                    InputSource::MouseAxis(ma) => {
                        let v = match ma {
                            MouseAxis::DeltaX => raw.mouse_delta.0 / 24.0,
                            MouseAxis::DeltaY => raw.mouse_delta.1 / 24.0,
                            MouseAxis::WheelY => raw.mouse_wheel_y,
                        };
                        quantize_with_deadzone(v * binding.scale, desc.deadzone)
                    }
                    InputSource::GamepadButton(gb) => {
                        if raw.gamepad_buttons_down.contains(&gb) {
                            (binding.scale.clamp(-1.0, 1.0) * 1000.0).round() as i16
                        } else {
                            0
                        }
                    }
                    InputSource::GamepadAxis(ga) => {
                        let v = raw.gamepad_axes.get(&ga).copied().unwrap_or(0.0);
                        quantize_with_deadzone(v * binding.scale, desc.deadzone)
                    }
                };

                if sample_q.abs() > best.abs() {
                    best = sample_q;
                }
            }
            values_milli.insert(id, best);
        }

        DeterministicInputFrame { tick, values_milli }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unified_action_map_evaluates_keyboard_and_gamepad_axes() {
        let mut map = ActionMap::new();
        let move_fwd = ActionId(1);
        let jump = ActionId(2);

        map.register_action(move_fwd, "MoveForward", ActionKind::Axis, 0.12);
        map.bind(move_fwd, InputSource::Key(KeyCode::KeyW), 1.0);
        map.bind(move_fwd, InputSource::Key(KeyCode::KeyS), -1.0);
        map.bind(move_fwd, InputSource::GamepadAxis(GamepadAxis::LeftStickY), 1.0);

        map.register_action(jump, "Jump", ActionKind::Digital, 0.1);
        map.bind(jump, InputSource::Key(KeyCode::Space), 1.0);
        map.bind(jump, InputSource::GamepadButton(GamepadButton::South), 1.0);

        let mut raw = RawInputState::new();
        raw.set_gamepad_axis(GamepadAxis::LeftStickY, 0.05); // Inside deadzone -> 0
        raw.press_key(KeyCode::Space);

        let frame = map.sample_frame(&raw, 1);
        assert_eq!(frame.axis_f32(move_fwd), 0.0);
        assert!(frame.is_pressed(jump));

        raw.set_gamepad_axis(GamepadAxis::LeftStickY, -1.0);
        let frame2 = map.sample_frame(&raw, 2);
        assert_eq!(frame2.axis_f32(move_fwd), -1.0);
    }
}
