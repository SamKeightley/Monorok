#![forbid(unsafe_code)]
//! `monorok-input`: Platform-agnostic desktop input abstraction layer (`PLAT-002`, `PLAT-004`).
//! Exposes both an ordered [`InputEvent`] stream (including separate `TextInput` events) and
//! polled action state (`is_pressed`, `just_pressed`, `just_released`) quantized to
//! deterministic `[-1000, 1000]` fixed-point frames with context-layer masking and radial
//! stick deadzones.

pub mod buffering;

pub use buffering::{CoyoteTimer, InputBuffer};

use std::collections::{BTreeMap, BTreeSet};

use monorok_core::{Fnv64Hasher, Vec2};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum KeyCode {
    KeyA,
    KeyB,
    KeyC,
    KeyD,
    KeyE,
    KeyF,
    KeyG,
    KeyH,
    KeyI,
    KeyJ,
    KeyK,
    KeyL,
    KeyM,
    KeyN,
    KeyO,
    KeyP,
    KeyQ,
    KeyR,
    KeyS,
    KeyT,
    KeyU,
    KeyV,
    KeyW,
    KeyX,
    KeyY,
    KeyZ,
    Digit0,
    Digit1,
    Digit2,
    Digit3,
    Digit4,
    Digit5,
    Digit6,
    Digit7,
    Digit8,
    Digit9,
    F1,
    F2,
    F3,
    F4,
    F5,
    F6,
    F7,
    F8,
    F9,
    F10,
    F11,
    F12,
    ArrowUp,
    ArrowDown,
    ArrowLeft,
    ArrowRight,
    Home,
    End,
    PageUp,
    PageDown,
    Insert,
    Delete,
    Backspace,
    Tab,
    Enter,
    Space,
    ShiftLeft,
    ShiftRight,
    ControlLeft,
    ControlRight,
    AltLeft,
    AltRight,
    Minus,
    Equal,
    BracketLeft,
    BracketRight,
    Backslash,
    Semicolon,
    Quote,
    Comma,
    Period,
    Slash,
    Backquote,
    CapsLock,
    NumLock,
    ScrollLock,
    Pause,
    Numpad0,
    Numpad1,
    Numpad2,
    Numpad3,
    Numpad4,
    Numpad5,
    Numpad6,
    Numpad7,
    Numpad8,
    Numpad9,
    NumpadMultiply,
    NumpadAdd,
    NumpadSubtract,
    NumpadDecimal,
    NumpadDivide,
    NumpadEnter,
    Escape,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MouseButton {
    Left,
    Right,
    Middle,
    Back,
    Forward,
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

/// Ordered hardware input event (`PLAT-002`, `PLAT-004`).
///
/// Text entry (`TextInput`) is delivered separately from physical key scancodes so UI text
/// fields work across international keyboard layouts and IME composition.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum InputEvent {
    KeyPressed(KeyCode),
    KeyReleased(KeyCode),
    TextInput(char),
    MouseButtonPressed(MouseButton),
    MouseButtonReleased(MouseButton),
    MouseMoved { delta_x: f32, delta_y: f32 },
    CursorMoved { x: f32, y: f32 },
    MouseScrolled { delta_y: f32 },
    GamepadButtonPressed(GamepadButton),
    GamepadButtonReleased(GamepadButton),
}

/// Hardware-independent snapshot and event queue populated each frame by `monorok-platform`.
#[derive(Clone, Debug, Default)]
pub struct RawInputState {
    pub keys_down: BTreeSet<KeyCode>,
    pub mouse_buttons_down: BTreeSet<MouseButton>,
    pub gamepad_buttons_down: BTreeSet<GamepadButton>,
    pub mouse_delta: (f32, f32),
    pub cursor_position: (f32, f32),
    pub cursor_uv: (f32, f32),
    pub cursor_inside: bool,
    pub mouse_wheel_y: f32,
    pub gamepad_axes: BTreeMap<GamepadAxis, f32>,
    keys_just_pressed: BTreeSet<KeyCode>,
    keys_just_released: BTreeSet<KeyCode>,
    mouse_just_pressed: BTreeSet<MouseButton>,
    mouse_just_released: BTreeSet<MouseButton>,
    gamepad_just_pressed: BTreeSet<GamepadButton>,
    gamepad_just_released: BTreeSet<GamepadButton>,
    events: Vec<InputEvent>,
}

impl RawInputState {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Clears transient per-frame deltas, edge-transition sets, and ordered events while preserving held button states.
    pub fn begin_frame(&mut self) {
        self.mouse_delta = (0.0, 0.0);
        self.mouse_wheel_y = 0.0;
        self.keys_just_pressed.clear();
        self.keys_just_released.clear();
        self.mouse_just_pressed.clear();
        self.mouse_just_released.clear();
        self.gamepad_just_pressed.clear();
        self.gamepad_just_released.clear();
        self.events.clear();
    }

    pub fn press_key(&mut self, key: KeyCode) {
        if self.keys_down.insert(key) {
            self.keys_just_pressed.insert(key);
            self.events.push(InputEvent::KeyPressed(key));
        }
    }

    pub fn release_key(&mut self, key: KeyCode) {
        if self.keys_down.remove(&key) {
            self.keys_just_released.insert(key);
            self.events.push(InputEvent::KeyReleased(key));
        }
    }

    pub fn push_text_input(&mut self, ch: char) {
        self.events.push(InputEvent::TextInput(ch));
    }

    pub fn press_mouse_button(&mut self, button: MouseButton) {
        if self.mouse_buttons_down.insert(button) {
            self.mouse_just_pressed.insert(button);
            self.events.push(InputEvent::MouseButtonPressed(button));
        }
    }

    pub fn release_mouse_button(&mut self, button: MouseButton) {
        if self.mouse_buttons_down.remove(&button) {
            self.mouse_just_released.insert(button);
            self.events.push(InputEvent::MouseButtonReleased(button));
        }
    }

    /// Releases all currently held keyboard and mouse buttons (e.g. on OS `WM_KILLFOCUS`) so
    /// Alt-Tabbing never leaves gameplay movement or fire stuck.
    pub fn release_all_held(&mut self) {
        let keys: Vec<KeyCode> = self.keys_down.iter().copied().collect();
        for k in keys {
            self.release_key(k);
        }
        let buttons: Vec<MouseButton> = self.mouse_buttons_down.iter().copied().collect();
        for b in buttons {
            self.release_mouse_button(b);
        }
    }

    pub fn add_mouse_delta(&mut self, dx: f32, dy: f32) {
        if dx.abs() > 0.0 || dy.abs() > 0.0 {
            self.mouse_delta.0 += dx;
            self.mouse_delta.1 += dy;
            self.events.push(InputEvent::MouseMoved {
                delta_x: dx,
                delta_y: dy,
            });
        }
    }

    /// Updates client-space cursor coordinates `(x, y)` and normalized `[0, 1]` `cursor_uv` (`PLAT-002`, `TOOL-003`).
    pub fn set_cursor_position(&mut self, x: f32, y: f32, client_width: u32, client_height: u32) {
        self.cursor_position = (x, y);
        let cw = client_width.max(1) as f32;
        let ch = client_height.max(1) as f32;
        self.cursor_inside = x >= 0.0 && y >= 0.0 && x < cw && y < ch;
        let u = (x / cw).clamp(0.0, 1.0);
        let v = (y / ch).clamp(0.0, 1.0);
        self.cursor_uv = (u, v);
        self.events.push(InputEvent::CursorMoved { x, y });
    }

    /// Marks the OS cursor as having left the client window rect (`WM_MOUSELEAVE`).
    pub fn set_cursor_outside(&mut self) {
        self.cursor_inside = false;
    }

    /// Returns a copy with client-space `cursor_position` and `InputEvent::CursorMoved` coordinates
    /// mapped from `(client_w, client_h)` into internal render viewport `(view_w, view_h)` so UI
    /// hit-testing stays pixel-exact when hardware `vkCmdBlitImage` upscaling is active.
    #[must_use]
    pub fn scaled_to_viewport(
        &self,
        client_w: u32,
        client_h: u32,
        view_w: u32,
        view_h: u32,
    ) -> Self {
        let mut out = self.clone();
        if client_w == 0 || client_h == 0 || (client_w == view_w && client_h == view_h) {
            return out;
        }
        let sx = (view_w.max(1) as f32) / (client_w as f32);
        let sy = (view_h.max(1) as f32) / (client_h as f32);
        out.cursor_position = (out.cursor_position.0 * sx, out.cursor_position.1 * sy);
        for ev in &mut out.events {
            if let InputEvent::CursorMoved { x, y } = ev {
                *x *= sx;
                *y *= sy;
            }
        }
        out
    }

    pub fn add_mouse_wheel(&mut self, wheel_y: f32) {
        if wheel_y.abs() > 0.0 {
            self.mouse_wheel_y += wheel_y;
            self.events
                .push(InputEvent::MouseScrolled { delta_y: wheel_y });
        }
    }

    pub fn press_gamepad_button(&mut self, button: GamepadButton) {
        if self.gamepad_buttons_down.insert(button) {
            self.gamepad_just_pressed.insert(button);
            self.events.push(InputEvent::GamepadButtonPressed(button));
        }
    }

    pub fn release_gamepad_button(&mut self, button: GamepadButton) {
        if self.gamepad_buttons_down.remove(&button) {
            self.gamepad_just_released.insert(button);
            self.events.push(InputEvent::GamepadButtonReleased(button));
        }
    }

    pub fn set_gamepad_axis(&mut self, axis: GamepadAxis, value: f32) {
        self.gamepad_axes.insert(axis, value.clamp(-1.0, 1.0));
    }

    #[must_use]
    pub fn is_key_down(&self, key: KeyCode) -> bool {
        self.keys_down.contains(&key)
    }

    /// Returns `true` only on the frame `key` transitioned from up to down (ignoring OS key-repeat).
    #[must_use]
    pub fn key_just_pressed(&self, key: KeyCode) -> bool {
        self.keys_just_pressed.contains(&key)
    }

    /// Returns `true` only on the frame `key` transitioned from down to up.
    #[must_use]
    pub fn key_just_released(&self, key: KeyCode) -> bool {
        self.keys_just_released.contains(&key)
    }

    #[must_use]
    pub fn is_mouse_down(&self, button: MouseButton) -> bool {
        self.mouse_buttons_down.contains(&button)
    }

    /// Returns `true` only on the frame `button` was initially pressed.
    #[must_use]
    pub fn mouse_just_pressed(&self, button: MouseButton) -> bool {
        self.mouse_just_pressed.contains(&button)
    }

    /// Returns `true` only on the frame `button` was released.
    #[must_use]
    pub fn mouse_just_released(&self, button: MouseButton) -> bool {
        self.mouse_just_released.contains(&button)
    }

    #[must_use]
    pub fn gamepad_just_pressed(&self, button: GamepadButton) -> bool {
        self.gamepad_just_pressed.contains(&button)
    }

    #[must_use]
    pub fn gamepad_just_released(&self, button: GamepadButton) -> bool {
        self.gamepad_just_released.contains(&button)
    }

    /// Evaluates a digital 1D axis in `[-1.0, 1.0]` from opposing `negative` and `positive` keys.
    #[must_use]
    pub fn axis_1d(&self, negative: KeyCode, positive: KeyCode) -> f32 {
        f32::from(u8::from(self.is_key_down(positive)))
            - f32::from(u8::from(self.is_key_down(negative)))
    }

    /// Evaluates a unit-clamped 2D axis vector from four directional keys (`neg_x`, `pos_x`, `neg_y`, `pos_y`).
    #[must_use]
    pub fn axis_2d(&self, neg_x: KeyCode, pos_x: KeyCode, neg_y: KeyCode, pos_y: KeyCode) -> Vec2 {
        let v = Vec2::new(self.axis_1d(neg_x, pos_x), self.axis_1d(neg_y, pos_y));
        if v.length_sq() > 1.0 {
            v.normalize_or_zero()
        } else {
            v
        }
    }

    /// Returns a unit-clamped 2D movement vector combining `WASD` and Arrow keys:
    /// `x` in `[-1, +1]` (`A`/`Left` -> `-1`, `D`/`Right` -> `+1`),
    /// `y` in `[-1, +1]` (`W`/`Up` -> `-1`, `S`/`Down` -> `+1`), matching both 2D screen `(x, y)`
    /// and right-handed 3D ground `(x, z)` (`-Z` forward).
    #[must_use]
    pub fn wasd_or_arrows_2d(&self) -> Vec2 {
        let mut x = 0.0_f32;
        let mut y = 0.0_f32;
        if self.is_key_down(KeyCode::KeyA) || self.is_key_down(KeyCode::ArrowLeft) {
            x -= 1.0;
        }
        if self.is_key_down(KeyCode::KeyD) || self.is_key_down(KeyCode::ArrowRight) {
            x += 1.0;
        }
        if self.is_key_down(KeyCode::KeyW) || self.is_key_down(KeyCode::ArrowUp) {
            y -= 1.0;
        }
        if self.is_key_down(KeyCode::KeyS) || self.is_key_down(KeyCode::ArrowDown) {
            y += 1.0;
        }
        let v = Vec2::new(x, y);
        if v.length_sq() > 1.0 {
            v.normalize_or_zero()
        } else {
            v
        }
    }

    #[must_use]
    pub fn events(&self) -> &[InputEvent] {
        &self.events
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ActionId(pub u16);

/// Logical input layer (for example `Gameplay` vs `UiOverlay`) allowing clean context muting.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct ActionContextId(pub u16);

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
    pub context: ActionContextId,
    pub name: String,
    pub kind: ActionKind,
    pub deadzone: f32,
    pub bindings: Vec<InputBinding>,
}

/// Quantized fixed-point action state (`[-1000, +1000]`) with edge-transition sets (`PLAT-004`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeterministicInputFrame {
    pub tick: u64,
    pub values_milli: BTreeMap<ActionId, i16>,
    pub just_pressed_actions: BTreeSet<ActionId>,
    pub just_released_actions: BTreeSet<ActionId>,
}

impl DeterministicInputFrame {
    pub const DIGITAL_THRESHOLD_MILLI: i16 = 500;

    #[must_use]
    pub fn axis_f32(&self, id: ActionId) -> f32 {
        f32::from(self.values_milli.get(&id).copied().unwrap_or(0)) / 1000.0
    }

    /// Returns `true` whenever the action is currently held above the activation threshold.
    #[must_use]
    pub fn is_pressed(&self, id: ActionId) -> bool {
        self.values_milli.get(&id).copied().unwrap_or(0).abs() >= Self::DIGITAL_THRESHOLD_MILLI
    }

    /// Returns `true` only on the tick the action transitioned from released to pressed (`PLAT-004`).
    #[must_use]
    pub fn just_pressed(&self, id: ActionId) -> bool {
        self.just_pressed_actions.contains(&id)
    }

    /// Returns `true` only on the tick the action transitioned from pressed to released (`PLAT-004`).
    #[must_use]
    pub fn just_released(&self, id: ActionId) -> bool {
        self.just_released_actions.contains(&id)
    }

    /// Computes a deterministic 64-bit FNV-1a digest of this quantized input frame.
    #[must_use]
    pub fn digest(&self) -> u64 {
        let mut hasher = Fnv64Hasher::new();
        hasher.write_u64(self.tick);
        for (&id, &val) in &self.values_milli {
            hasher.write_u32(u32::from(id.0));
            hasher.write_i32(i32::from(val));
        }
        hasher.finish()
    }
}

/// Applies axial deadzone rescaling and quantizes to milli-units (`[-1000, 1000]`).
#[must_use]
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

/// Applies circular radial deadzone rescaling to a 2D analog stick vector, avoiding axial cross snapping.
#[must_use]
pub fn quantize_radial_2d(stick: Vec2, deadzone: f32) -> (i16, i16) {
    let dz = deadzone.clamp(0.0, 0.9);
    let mag = stick.length().min(1.0);
    if mag < dz {
        return (0, 0);
    }
    let rescaled_mag = (mag - dz) / (1.0 - dz).max(0.001);
    let dir = stick.normalize_or_zero() * rescaled_mag;
    (
        (dir.x * 1000.0).round() as i16,
        (dir.y * 1000.0).round() as i16,
    )
}

/// Maps abstract game actions across contexts to keyboard, mouse, or gamepad inputs.
#[derive(Clone, Debug, Default)]
pub struct ActionMap {
    actions: BTreeMap<ActionId, ActionDescriptor>,
    muted_contexts: BTreeSet<ActionContextId>,
    previous_pressed: BTreeSet<ActionId>,
}

impl ActionMap {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            actions: BTreeMap::new(),
            muted_contexts: BTreeSet::new(),
            previous_pressed: BTreeSet::new(),
        }
    }

    pub fn register_action(
        &mut self,
        id: ActionId,
        name: impl Into<String>,
        kind: ActionKind,
        deadzone: f32,
    ) {
        self.register_action_in_context(id, ActionContextId(0), name, kind, deadzone);
    }

    pub fn register_action_in_context(
        &mut self,
        id: ActionId,
        context: ActionContextId,
        name: impl Into<String>,
        kind: ActionKind,
        deadzone: f32,
    ) {
        self.actions.insert(
            id,
            ActionDescriptor {
                id,
                context,
                name: name.into(),
                kind,
                deadzone: deadzone.clamp(0.0, 0.9),
                bindings: Vec::new(),
            },
        );
    }

    pub fn set_context_enabled(&mut self, context: ActionContextId, enabled: bool) {
        if enabled {
            self.muted_contexts.remove(&context);
        } else {
            self.muted_contexts.insert(context);
        }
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

    #[must_use]
    fn evaluate_values(&self, raw: &RawInputState) -> BTreeMap<ActionId, i16> {
        let mut values_milli = BTreeMap::new();
        for (&id, desc) in &self.actions {
            if self.muted_contexts.contains(&desc.context) {
                values_milli.insert(id, 0);
                continue;
            }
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
        values_milli
    }

    /// Stateless snapshot evaluation (treats any active digital action as `just_pressed` relative to empty prior state).
    #[must_use]
    pub fn sample_frame(&self, raw: &RawInputState, tick: u64) -> DeterministicInputFrame {
        let values_milli = self.evaluate_values(raw);
        let mut just_pressed_actions = BTreeSet::new();
        let mut just_released_actions = BTreeSet::new();
        for (&id, &val) in &values_milli {
            let now = val.abs() >= DeterministicInputFrame::DIGITAL_THRESHOLD_MILLI;
            let was = self.previous_pressed.contains(&id);
            if now && !was {
                just_pressed_actions.insert(id);
            } else if !now && was {
                just_released_actions.insert(id);
            }
        }
        DeterministicInputFrame {
            tick,
            values_milli,
            just_pressed_actions,
            just_released_actions,
        }
    }

    /// Samples `raw` while advancing internal edge-detection history (`just_pressed` / `just_released`).
    pub fn sample_frame_stateful(
        &mut self,
        raw: &RawInputState,
        tick: u64,
    ) -> DeterministicInputFrame {
        let frame = self.sample_frame(raw, tick);
        self.previous_pressed.clear();
        for (&id, &val) in &frame.values_milli {
            if val.abs() >= DeterministicInputFrame::DIGITAL_THRESHOLD_MILLI {
                self.previous_pressed.insert(id);
            }
        }
        frame
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unified_action_map_evaluates_axes_edge_transitions_and_events() {
        let mut map = ActionMap::new();
        let move_fwd = ActionId(1);
        let jump = ActionId(2);

        map.register_action(move_fwd, "MoveForward", ActionKind::Axis, 0.12);
        map.bind(move_fwd, InputSource::Key(KeyCode::KeyW), 1.0);
        map.bind(move_fwd, InputSource::Key(KeyCode::KeyS), -1.0);
        map.bind(
            move_fwd,
            InputSource::GamepadAxis(GamepadAxis::LeftStickY),
            1.0,
        );

        map.register_action(jump, "Jump", ActionKind::Digital, 0.1);
        map.bind(jump, InputSource::Key(KeyCode::Space), 1.0);
        map.bind(jump, InputSource::GamepadButton(GamepadButton::South), 1.0);

        let mut raw = RawInputState::new();
        raw.set_gamepad_axis(GamepadAxis::LeftStickY, 0.05); // Inside deadzone -> 0
        raw.press_key(KeyCode::Space);
        raw.push_text_input(' ');
        assert_eq!(raw.events().len(), 2);

        let f1 = map.sample_frame_stateful(&raw, 1);
        assert!(f1.axis_f32(move_fwd).abs() < 1e-6);
        assert!(f1.is_pressed(jump));
        assert!(f1.just_pressed(jump));

        // Holding Space on tick 2 keeps `is_pressed` true, while `just_pressed` becomes false.
        let f2 = map.sample_frame_stateful(&raw, 2);
        assert!(f2.is_pressed(jump));
        assert!(!f2.just_pressed(jump));

        // Releasing Space triggers `just_released`.
        raw.release_key(KeyCode::Space);
        raw.set_gamepad_axis(GamepadAxis::LeftStickY, -1.0);
        let f3 = map.sample_frame_stateful(&raw, 3);
        assert!(!f3.is_pressed(jump));
        assert!(f3.just_released(jump));
        assert!((f3.axis_f32(move_fwd) + 1.0).abs() < 1e-6);
    }

    #[test]
    fn radial_deadzone_preserves_diagonal_direction_and_zeros_center_drift() {
        assert_eq!(quantize_radial_2d(Vec2::new(0.05, -0.05), 0.15), (0, 0));
        let diag = std::f32::consts::FRAC_1_SQRT_2;
        let (qx, qy) = quantize_radial_2d(Vec2::new(diag, diag), 0.10);
        assert!((qx - qy).abs() <= 1 && qx > 650);
    }

    #[test]
    fn jump_buffer_coyote_timer_chords_and_binding_roundtrip_work_cleanly() {
        let mut map = ActionMap::new();
        let jump = ActionId(1);
        let dash = ActionId(2);
        map.register_action(jump, "Jump", ActionKind::Digital, 0.1);
        map.bind(jump, InputSource::Key(KeyCode::Space), 1.0);
        map.register_action(dash, "Dash", ActionKind::Digital, 0.1);
        map.bind(dash, InputSource::Key(KeyCode::ShiftLeft), 1.0);

        let exported = map.export_bindings_text();
        let mut reimported = ActionMap::import_bindings_text(&exported);

        let mut raw = RawInputState::new();
        raw.press_key(KeyCode::Space);
        raw.press_key(KeyCode::ShiftLeft);
        let f10 = reimported.sample_frame_stateful(&raw, 10);

        let mut buf = InputBuffer::new();
        buf.record_frame(&f10);
        assert!(InputBuffer::is_chord_just_pressed(&[jump, dash], &f10));
        assert_eq!(buf.hold_ticks(jump), 1);
        // Player pressed jump 4 ticks before landing (`14 - 10 <= 6` window) -> consumed!
        assert!(buf.consume_buffered_press(jump, 14, 6));
        assert!(!buf.consume_buffered_press(jump, 14, 6));

        let mut coyote = CoyoteTimer::new(5);
        coyote.update(true);
        coyote.update(false);
        assert!(coyote.can_jump());
        coyote.consume();
        assert!(!coyote.can_jump());

        let mut edge_raw = RawInputState::new();
        edge_raw.press_key(KeyCode::KeyY);
        edge_raw.press_key(KeyCode::KeyD);
        edge_raw.press_key(KeyCode::ArrowUp);
        edge_raw.press_mouse_button(MouseButton::Left);
        assert!(edge_raw.key_just_pressed(KeyCode::KeyY));
        assert!(edge_raw.mouse_just_pressed(MouseButton::Left));
        let diag = edge_raw.wasd_or_arrows_2d();
        assert!((diag.length() - 1.0).abs() < 1e-4 && diag.x > 0.7 && diag.y < -0.7);
        edge_raw.begin_frame();
        assert!(edge_raw.is_key_down(KeyCode::KeyY));
        assert!(!edge_raw.key_just_pressed(KeyCode::KeyY));
        assert!(!edge_raw.mouse_just_pressed(MouseButton::Left));
        edge_raw.release_key(KeyCode::KeyY);
        assert!(edge_raw.key_just_released(KeyCode::KeyY));
    }
}
