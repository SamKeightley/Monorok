//! Input buffering windows (jump buffer, coyote time), hold/chord recognizers (`INP-003`),
//! and deterministic player keybinding serialization (`INP-002`).

use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::{
    ActionContextId, ActionId, ActionKind, ActionMap, DeterministicInputFrame, GamepadAxis,
    GamepadButton, InputSource, KeyCode, MouseAxis, MouseButton,
};

/// Tracks recent action press timestamps and hold durations for responsive platforming/combat (`INP-003`).
#[derive(Clone, Debug, Default)]
pub struct InputBuffer {
    last_pressed_tick: BTreeMap<ActionId, u64>,
    held_ticks: BTreeMap<ActionId, u32>,
}

impl InputBuffer {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            last_pressed_tick: BTreeMap::new(),
            held_ticks: BTreeMap::new(),
        }
    }

    /// Advances buffer history with `frame`.
    pub fn record_frame(&mut self, frame: &DeterministicInputFrame) {
        for (&id, &val) in &frame.values_milli {
            if frame.just_pressed(id) {
                self.last_pressed_tick.insert(id, frame.tick);
            }
            if val.abs() >= DeterministicInputFrame::DIGITAL_THRESHOLD_MILLI {
                let entry = self.held_ticks.entry(id).or_insert(0);
                *entry = entry.saturating_add(1);
            } else {
                self.held_ticks.insert(id, 0);
            }
        }
    }

    /// Consumes a buffered press if `action` was pressed within `[current_tick - window_ticks, current_tick]`.
    pub fn consume_buffered_press(
        &mut self,
        action: ActionId,
        current_tick: u64,
        window_ticks: u64,
    ) -> bool {
        let Some(&pressed_at) = self.last_pressed_tick.get(&action) else {
            return false;
        };
        if current_tick.saturating_sub(pressed_at) <= window_ticks {
            self.last_pressed_tick.remove(&action);
            true
        } else {
            false
        }
    }

    /// Returns the number of consecutive ticks `action` has been held down (`INP-003`).
    #[must_use]
    pub fn hold_ticks(&self, action: ActionId) -> u32 {
        self.held_ticks.get(&action).copied().unwrap_or(0)
    }

    /// Evaluates whether a multi-button chord is simultaneously active with at least one button
    /// transitioning to `just_pressed` on this tick (`INP-003`).
    #[must_use]
    pub fn is_chord_just_pressed(chord: &[ActionId], frame: &DeterministicInputFrame) -> bool {
        !chord.is_empty()
            && chord.iter().all(|&a| frame.is_pressed(a))
            && chord.iter().any(|&a| frame.just_pressed(a))
    }
}

/// Grace-period ("coyote time") ledge jump timer (`INP-003`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoyoteTimer {
    grace_ticks: u32,
    remaining_ticks: u32,
}

impl CoyoteTimer {
    #[must_use]
    pub const fn new(grace_ticks: u32) -> Self {
        Self {
            grace_ticks,
            remaining_ticks: 0,
        }
    }

    pub fn update(&mut self, grounded: bool) {
        if grounded {
            self.remaining_ticks = self.grace_ticks;
        } else {
            self.remaining_ticks = self.remaining_ticks.saturating_sub(1);
        }
    }

    #[must_use]
    pub const fn can_jump(&self) -> bool {
        self.remaining_ticks > 0
    }

    pub fn consume(&mut self) {
        self.remaining_ticks = 0;
    }
}

// ============================================================================
// Deterministic Keybinding Config Export / Import (`INP-002`)
// ============================================================================

#[allow(clippy::too_many_lines)]
fn encode_source(src: InputSource) -> &'static str {
    match src {
        InputSource::Key(KeyCode::KeyA) => "Key:A",
        InputSource::Key(KeyCode::KeyB) => "Key:B",
        InputSource::Key(KeyCode::KeyC) => "Key:C",
        InputSource::Key(KeyCode::KeyD) => "Key:D",
        InputSource::Key(KeyCode::KeyE) => "Key:E",
        InputSource::Key(KeyCode::KeyF) => "Key:F",
        InputSource::Key(KeyCode::KeyG) => "Key:G",
        InputSource::Key(KeyCode::KeyH) => "Key:H",
        InputSource::Key(KeyCode::KeyI) => "Key:I",
        InputSource::Key(KeyCode::KeyJ) => "Key:J",
        InputSource::Key(KeyCode::KeyK) => "Key:K",
        InputSource::Key(KeyCode::KeyL) => "Key:L",
        InputSource::Key(KeyCode::KeyM) => "Key:M",
        InputSource::Key(KeyCode::KeyN) => "Key:N",
        InputSource::Key(KeyCode::KeyO) => "Key:O",
        InputSource::Key(KeyCode::KeyP) => "Key:P",
        InputSource::Key(KeyCode::KeyQ) => "Key:Q",
        InputSource::Key(KeyCode::KeyR) => "Key:R",
        InputSource::Key(KeyCode::KeyS) => "Key:S",
        InputSource::Key(KeyCode::KeyT) => "Key:T",
        InputSource::Key(KeyCode::KeyU) => "Key:U",
        InputSource::Key(KeyCode::KeyV) => "Key:V",
        InputSource::Key(KeyCode::KeyW) => "Key:W",
        InputSource::Key(KeyCode::KeyX) => "Key:X",
        InputSource::Key(KeyCode::KeyY) => "Key:Y",
        InputSource::Key(KeyCode::KeyZ) => "Key:Z",
        InputSource::Key(KeyCode::Digit0) => "Key:0",
        InputSource::Key(KeyCode::Digit1) => "Key:1",
        InputSource::Key(KeyCode::Digit2) => "Key:2",
        InputSource::Key(KeyCode::Digit3) => "Key:3",
        InputSource::Key(KeyCode::Digit4) => "Key:4",
        InputSource::Key(KeyCode::Digit5) => "Key:5",
        InputSource::Key(KeyCode::Digit6) => "Key:6",
        InputSource::Key(KeyCode::Digit7) => "Key:7",
        InputSource::Key(KeyCode::Digit8) => "Key:8",
        InputSource::Key(KeyCode::Digit9) => "Key:9",
        InputSource::Key(KeyCode::F1) => "Key:F1",
        InputSource::Key(KeyCode::F2) => "Key:F2",
        InputSource::Key(KeyCode::F3) => "Key:F3",
        InputSource::Key(KeyCode::F4) => "Key:F4",
        InputSource::Key(KeyCode::F5) => "Key:F5",
        InputSource::Key(KeyCode::F6) => "Key:F6",
        InputSource::Key(KeyCode::F7) => "Key:F7",
        InputSource::Key(KeyCode::F8) => "Key:F8",
        InputSource::Key(KeyCode::F9) => "Key:F9",
        InputSource::Key(KeyCode::F10) => "Key:F10",
        InputSource::Key(KeyCode::F11) => "Key:F11",
        InputSource::Key(KeyCode::F12) => "Key:F12",
        InputSource::Key(KeyCode::ArrowUp) => "Key:ArrowUp",
        InputSource::Key(KeyCode::ArrowDown) => "Key:ArrowDown",
        InputSource::Key(KeyCode::ArrowLeft) => "Key:ArrowLeft",
        InputSource::Key(KeyCode::ArrowRight) => "Key:ArrowRight",
        InputSource::Key(KeyCode::Home) => "Key:Home",
        InputSource::Key(KeyCode::End) => "Key:End",
        InputSource::Key(KeyCode::PageUp) => "Key:PageUp",
        InputSource::Key(KeyCode::PageDown) => "Key:PageDown",
        InputSource::Key(KeyCode::Insert) => "Key:Insert",
        InputSource::Key(KeyCode::Delete) => "Key:Delete",
        InputSource::Key(KeyCode::Backspace) => "Key:Backspace",
        InputSource::Key(KeyCode::Tab) => "Key:Tab",
        InputSource::Key(KeyCode::Enter) => "Key:Enter",
        InputSource::Key(KeyCode::Space) => "Key:Space",
        InputSource::Key(KeyCode::ShiftLeft) => "Key:ShiftLeft",
        InputSource::Key(KeyCode::ShiftRight) => "Key:ShiftRight",
        InputSource::Key(KeyCode::ControlLeft) => "Key:ControlLeft",
        InputSource::Key(KeyCode::ControlRight) => "Key:ControlRight",
        InputSource::Key(KeyCode::AltLeft) => "Key:AltLeft",
        InputSource::Key(KeyCode::AltRight) => "Key:AltRight",
        InputSource::Key(KeyCode::Minus) => "Key:Minus",
        InputSource::Key(KeyCode::Equal) => "Key:Equal",
        InputSource::Key(KeyCode::BracketLeft) => "Key:BracketLeft",
        InputSource::Key(KeyCode::BracketRight) => "Key:BracketRight",
        InputSource::Key(KeyCode::Backslash) => "Key:Backslash",
        InputSource::Key(KeyCode::Semicolon) => "Key:Semicolon",
        InputSource::Key(KeyCode::Quote) => "Key:Quote",
        InputSource::Key(KeyCode::Comma) => "Key:Comma",
        InputSource::Key(KeyCode::Period) => "Key:Period",
        InputSource::Key(KeyCode::Slash) => "Key:Slash",
        InputSource::Key(KeyCode::Backquote) => "Key:Backquote",
        InputSource::Key(KeyCode::CapsLock) => "Key:CapsLock",
        InputSource::Key(KeyCode::NumLock) => "Key:NumLock",
        InputSource::Key(KeyCode::ScrollLock) => "Key:ScrollLock",
        InputSource::Key(KeyCode::Pause) => "Key:Pause",
        InputSource::Key(KeyCode::Numpad0) => "Key:Numpad0",
        InputSource::Key(KeyCode::Numpad1) => "Key:Numpad1",
        InputSource::Key(KeyCode::Numpad2) => "Key:Numpad2",
        InputSource::Key(KeyCode::Numpad3) => "Key:Numpad3",
        InputSource::Key(KeyCode::Numpad4) => "Key:Numpad4",
        InputSource::Key(KeyCode::Numpad5) => "Key:Numpad5",
        InputSource::Key(KeyCode::Numpad6) => "Key:Numpad6",
        InputSource::Key(KeyCode::Numpad7) => "Key:Numpad7",
        InputSource::Key(KeyCode::Numpad8) => "Key:Numpad8",
        InputSource::Key(KeyCode::Numpad9) => "Key:Numpad9",
        InputSource::Key(KeyCode::NumpadMultiply) => "Key:NumpadMultiply",
        InputSource::Key(KeyCode::NumpadAdd) => "Key:NumpadAdd",
        InputSource::Key(KeyCode::NumpadSubtract) => "Key:NumpadSubtract",
        InputSource::Key(KeyCode::NumpadDecimal) => "Key:NumpadDecimal",
        InputSource::Key(KeyCode::NumpadDivide) => "Key:NumpadDivide",
        InputSource::Key(KeyCode::NumpadEnter) => "Key:NumpadEnter",
        InputSource::Key(KeyCode::Escape) => "Key:Escape",
        InputSource::MouseButton(MouseButton::Left) => "Mouse:Left",
        InputSource::MouseButton(MouseButton::Right) => "Mouse:Right",
        InputSource::MouseButton(MouseButton::Middle) => "Mouse:Middle",
        InputSource::MouseButton(MouseButton::Back) => "Mouse:Back",
        InputSource::MouseButton(MouseButton::Forward) => "Mouse:Forward",
        InputSource::MouseAxis(MouseAxis::DeltaX) => "MouseAxis:DeltaX",
        InputSource::MouseAxis(MouseAxis::DeltaY) => "MouseAxis:DeltaY",
        InputSource::MouseAxis(MouseAxis::WheelY) => "MouseAxis:WheelY",
        InputSource::GamepadButton(GamepadButton::South) => "Pad:South",
        InputSource::GamepadButton(GamepadButton::East) => "Pad:East",
        InputSource::GamepadButton(GamepadButton::West) => "Pad:West",
        InputSource::GamepadButton(GamepadButton::North) => "Pad:North",
        InputSource::GamepadButton(GamepadButton::LeftShoulder) => "Pad:LB",
        InputSource::GamepadButton(GamepadButton::RightShoulder) => "Pad:RB",
        InputSource::GamepadAxis(GamepadAxis::LeftStickX) => "PadAxis:LX",
        InputSource::GamepadAxis(GamepadAxis::LeftStickY) => "PadAxis:LY",
        InputSource::GamepadAxis(GamepadAxis::RightStickX) => "PadAxis:RX",
        InputSource::GamepadAxis(GamepadAxis::RightStickY) => "PadAxis:RY",
        InputSource::GamepadAxis(GamepadAxis::LeftTrigger) => "PadAxis:LT",
        InputSource::GamepadAxis(GamepadAxis::RightTrigger) => "PadAxis:RT",
    }
}

#[allow(clippy::too_many_lines)]
fn decode_source(token: &str) -> Option<InputSource> {
    Some(match token {
        "Key:A" => InputSource::Key(KeyCode::KeyA),
        "Key:B" => InputSource::Key(KeyCode::KeyB),
        "Key:C" => InputSource::Key(KeyCode::KeyC),
        "Key:D" => InputSource::Key(KeyCode::KeyD),
        "Key:E" => InputSource::Key(KeyCode::KeyE),
        "Key:F" => InputSource::Key(KeyCode::KeyF),
        "Key:G" => InputSource::Key(KeyCode::KeyG),
        "Key:H" => InputSource::Key(KeyCode::KeyH),
        "Key:I" => InputSource::Key(KeyCode::KeyI),
        "Key:J" => InputSource::Key(KeyCode::KeyJ),
        "Key:K" => InputSource::Key(KeyCode::KeyK),
        "Key:L" => InputSource::Key(KeyCode::KeyL),
        "Key:M" => InputSource::Key(KeyCode::KeyM),
        "Key:N" => InputSource::Key(KeyCode::KeyN),
        "Key:O" => InputSource::Key(KeyCode::KeyO),
        "Key:P" => InputSource::Key(KeyCode::KeyP),
        "Key:Q" => InputSource::Key(KeyCode::KeyQ),
        "Key:R" => InputSource::Key(KeyCode::KeyR),
        "Key:S" => InputSource::Key(KeyCode::KeyS),
        "Key:T" => InputSource::Key(KeyCode::KeyT),
        "Key:U" => InputSource::Key(KeyCode::KeyU),
        "Key:V" => InputSource::Key(KeyCode::KeyV),
        "Key:W" => InputSource::Key(KeyCode::KeyW),
        "Key:X" => InputSource::Key(KeyCode::KeyX),
        "Key:Y" => InputSource::Key(KeyCode::KeyY),
        "Key:Z" => InputSource::Key(KeyCode::KeyZ),
        "Key:0" => InputSource::Key(KeyCode::Digit0),
        "Key:1" => InputSource::Key(KeyCode::Digit1),
        "Key:2" => InputSource::Key(KeyCode::Digit2),
        "Key:3" => InputSource::Key(KeyCode::Digit3),
        "Key:4" => InputSource::Key(KeyCode::Digit4),
        "Key:5" => InputSource::Key(KeyCode::Digit5),
        "Key:6" => InputSource::Key(KeyCode::Digit6),
        "Key:7" => InputSource::Key(KeyCode::Digit7),
        "Key:8" => InputSource::Key(KeyCode::Digit8),
        "Key:9" => InputSource::Key(KeyCode::Digit9),
        "Key:F1" => InputSource::Key(KeyCode::F1),
        "Key:F2" => InputSource::Key(KeyCode::F2),
        "Key:F3" => InputSource::Key(KeyCode::F3),
        "Key:F4" => InputSource::Key(KeyCode::F4),
        "Key:F5" => InputSource::Key(KeyCode::F5),
        "Key:F6" => InputSource::Key(KeyCode::F6),
        "Key:F7" => InputSource::Key(KeyCode::F7),
        "Key:F8" => InputSource::Key(KeyCode::F8),
        "Key:F9" => InputSource::Key(KeyCode::F9),
        "Key:F10" => InputSource::Key(KeyCode::F10),
        "Key:F11" => InputSource::Key(KeyCode::F11),
        "Key:F12" => InputSource::Key(KeyCode::F12),
        "Key:ArrowUp" => InputSource::Key(KeyCode::ArrowUp),
        "Key:ArrowDown" => InputSource::Key(KeyCode::ArrowDown),
        "Key:ArrowLeft" => InputSource::Key(KeyCode::ArrowLeft),
        "Key:ArrowRight" => InputSource::Key(KeyCode::ArrowRight),
        "Key:Home" => InputSource::Key(KeyCode::Home),
        "Key:End" => InputSource::Key(KeyCode::End),
        "Key:PageUp" => InputSource::Key(KeyCode::PageUp),
        "Key:PageDown" => InputSource::Key(KeyCode::PageDown),
        "Key:Insert" => InputSource::Key(KeyCode::Insert),
        "Key:Delete" => InputSource::Key(KeyCode::Delete),
        "Key:Backspace" => InputSource::Key(KeyCode::Backspace),
        "Key:Tab" => InputSource::Key(KeyCode::Tab),
        "Key:Enter" => InputSource::Key(KeyCode::Enter),
        "Key:Space" => InputSource::Key(KeyCode::Space),
        "Key:ShiftLeft" => InputSource::Key(KeyCode::ShiftLeft),
        "Key:ShiftRight" => InputSource::Key(KeyCode::ShiftRight),
        "Key:ControlLeft" => InputSource::Key(KeyCode::ControlLeft),
        "Key:ControlRight" => InputSource::Key(KeyCode::ControlRight),
        "Key:AltLeft" => InputSource::Key(KeyCode::AltLeft),
        "Key:AltRight" => InputSource::Key(KeyCode::AltRight),
        "Key:Minus" => InputSource::Key(KeyCode::Minus),
        "Key:Equal" => InputSource::Key(KeyCode::Equal),
        "Key:BracketLeft" => InputSource::Key(KeyCode::BracketLeft),
        "Key:BracketRight" => InputSource::Key(KeyCode::BracketRight),
        "Key:Backslash" => InputSource::Key(KeyCode::Backslash),
        "Key:Semicolon" => InputSource::Key(KeyCode::Semicolon),
        "Key:Quote" => InputSource::Key(KeyCode::Quote),
        "Key:Comma" => InputSource::Key(KeyCode::Comma),
        "Key:Period" => InputSource::Key(KeyCode::Period),
        "Key:Slash" => InputSource::Key(KeyCode::Slash),
        "Key:Backquote" => InputSource::Key(KeyCode::Backquote),
        "Key:CapsLock" => InputSource::Key(KeyCode::CapsLock),
        "Key:NumLock" => InputSource::Key(KeyCode::NumLock),
        "Key:ScrollLock" => InputSource::Key(KeyCode::ScrollLock),
        "Key:Pause" => InputSource::Key(KeyCode::Pause),
        "Key:Numpad0" => InputSource::Key(KeyCode::Numpad0),
        "Key:Numpad1" => InputSource::Key(KeyCode::Numpad1),
        "Key:Numpad2" => InputSource::Key(KeyCode::Numpad2),
        "Key:Numpad3" => InputSource::Key(KeyCode::Numpad3),
        "Key:Numpad4" => InputSource::Key(KeyCode::Numpad4),
        "Key:Numpad5" => InputSource::Key(KeyCode::Numpad5),
        "Key:Numpad6" => InputSource::Key(KeyCode::Numpad6),
        "Key:Numpad7" => InputSource::Key(KeyCode::Numpad7),
        "Key:Numpad8" => InputSource::Key(KeyCode::Numpad8),
        "Key:Numpad9" => InputSource::Key(KeyCode::Numpad9),
        "Key:NumpadMultiply" => InputSource::Key(KeyCode::NumpadMultiply),
        "Key:NumpadAdd" => InputSource::Key(KeyCode::NumpadAdd),
        "Key:NumpadSubtract" => InputSource::Key(KeyCode::NumpadSubtract),
        "Key:NumpadDecimal" => InputSource::Key(KeyCode::NumpadDecimal),
        "Key:NumpadDivide" => InputSource::Key(KeyCode::NumpadDivide),
        "Key:NumpadEnter" => InputSource::Key(KeyCode::NumpadEnter),
        "Key:Escape" => InputSource::Key(KeyCode::Escape),
        "Mouse:Left" => InputSource::MouseButton(MouseButton::Left),
        "Mouse:Right" => InputSource::MouseButton(MouseButton::Right),
        "Mouse:Middle" => InputSource::MouseButton(MouseButton::Middle),
        "Mouse:Back" => InputSource::MouseButton(MouseButton::Back),
        "Mouse:Forward" => InputSource::MouseButton(MouseButton::Forward),
        "MouseAxis:DeltaX" => InputSource::MouseAxis(MouseAxis::DeltaX),
        "MouseAxis:DeltaY" => InputSource::MouseAxis(MouseAxis::DeltaY),
        "MouseAxis:WheelY" => InputSource::MouseAxis(MouseAxis::WheelY),
        "Pad:South" => InputSource::GamepadButton(GamepadButton::South),
        "Pad:East" => InputSource::GamepadButton(GamepadButton::East),
        "Pad:West" => InputSource::GamepadButton(GamepadButton::West),
        "Pad:North" => InputSource::GamepadButton(GamepadButton::North),
        "Pad:LB" => InputSource::GamepadButton(GamepadButton::LeftShoulder),
        "Pad:RB" => InputSource::GamepadButton(GamepadButton::RightShoulder),
        "PadAxis:LX" => InputSource::GamepadAxis(GamepadAxis::LeftStickX),
        "PadAxis:LY" => InputSource::GamepadAxis(GamepadAxis::LeftStickY),
        "PadAxis:RX" => InputSource::GamepadAxis(GamepadAxis::RightStickX),
        "PadAxis:RY" => InputSource::GamepadAxis(GamepadAxis::RightStickY),
        "PadAxis:LT" => InputSource::GamepadAxis(GamepadAxis::LeftTrigger),
        "PadAxis:RT" => InputSource::GamepadAxis(GamepadAxis::RightTrigger),
        _ => return None,
    })
}

impl ActionMap {
    /// Serializes all registered actions and user bindings to a sorted text format (`INP-002`).
    #[must_use]
    pub fn export_bindings_text(&self) -> String {
        let mut out = String::from("# Monorok Input Bindings v1\n");
        for desc in self.actions.values() {
            let kind_str = match desc.kind {
                ActionKind::Digital => "Digital",
                ActionKind::Axis => "Axis",
            };
            let _ = writeln!(
                out,
                "action {} {} {} {:.3} {}",
                desc.id.0, desc.context.0, kind_str, desc.deadzone, desc.name
            );
            for b in &desc.bindings {
                let _ = writeln!(
                    out,
                    "bind {} {} {:.3}",
                    desc.id.0,
                    encode_source(b.source),
                    b.scale
                );
            }
        }
        out
    }

    /// Reconstructs an [`ActionMap`] from [`Self::export_bindings_text`] output (`INP-002`).
    #[must_use]
    pub fn import_bindings_text(text: &str) -> Self {
        let mut map = Self::new();
        for raw_line in text.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.first() == Some(&"action") && parts.len() >= 6 {
                let Ok(id) = parts[1].parse::<u16>() else {
                    continue;
                };
                let Ok(ctx) = parts[2].parse::<u16>() else {
                    continue;
                };
                let kind = if parts[3] == "Axis" {
                    ActionKind::Axis
                } else {
                    ActionKind::Digital
                };
                let dz = parts[4].parse::<f32>().unwrap_or(0.1);
                let name = parts[5..].join(" ");
                map.register_action_in_context(ActionId(id), ActionContextId(ctx), name, kind, dz);
            } else if parts.first() == Some(&"bind") && parts.len() == 4 {
                let Ok(id) = parts[1].parse::<u16>() else {
                    continue;
                };
                let Some(src) = decode_source(parts[2]) else {
                    continue;
                };
                let scale = parts[3].parse::<f32>().unwrap_or(1.0);
                let _ = map.bind(ActionId(id), src, scale);
            }
        }
        map
    }
}
