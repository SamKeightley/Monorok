//! Blender-inspired Immediate-Mode GUI (`ImmediateUi`) built atop [`monorok_2d::Canvas2D`] (`UI-002`, `TOOL-009`).
//!
//! Architectural highlights:
//! - **Borrow-Free 4-Layer Z-Staging (`Underlay` -> `Panel` -> `Overlay` -> `Tooltip`):**
//!   Records analytically scissor-clipped SDF rounded rects, lines, and MSDF vector text during
//!   the frame and flushes in strict painter order on [`ImmediateUi::end_frame`], leaving ECS
//!   `World`, `PhysicsWorld`, `EngineAssetStore`, and `SceneEnvironment` unborrowed inside UI code.
//! - **Deterministic `FNV-64` Hierarchical `UiId` Stack** supporting `"Visible##hidden_salt"` labels.
//! - **Sub-16ms Critically-Damped / Exponential Micro-Animations** for tactile hover & active states.
//! - **Built-in Safe Arithmetic Expression Evaluator ([`eval_math_expr`])** so numeric fields accept
//!   live design expressions such as `360/8`, `1.25*4`, or `90+45`.

pub mod docking;
pub mod layout;
pub mod node_graph;
pub mod widgets;

pub use docking::{
    DragPayload, DragPayloadKind, FlameSegment, TimelineScrubberResponse, ViewportOverlayAnchor,
    WorkspacePreset,
};
pub use layout::{AreaSplitLayout, PanelCursor, WorkspaceRects};
pub use node_graph::{GraphLink, GraphNode, GraphPin, NodeCanvasResponse, NodeCanvasState};
pub use widgets::{CommandPaletteEntry, PieSlice, StatusHint};

use std::collections::{BTreeMap, BTreeSet};

use monorok_2d::Canvas2D;
use monorok_core::{Color, Fnv64Hasher, Rect, Vec2};
use monorok_input::{InputEvent, KeyCode, MouseButton, RawInputState};

/// Stable 64-bit immediate-mode widget identity (`FNV-64` of scope stack + label).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct UiId(pub u64);

impl UiId {
    pub const NONE: Self = Self(0);

    #[must_use]
    pub fn from_label(scope_seed: u64, raw_label: &str) -> Self {
        let mut h = Fnv64Hasher::new();
        h.write_u64(scope_seed);
        h.write_bytes(raw_label.as_bytes());
        let v = h.finish();
        Self(if v == 0 { 1 } else { v })
    }
}

/// Strips optional `"##salt"` suffix from a widget label so `"Reset##pos"` displays `"Reset"`.
#[must_use]
pub fn visible_label(raw: &str) -> &str {
    raw.split("##").next().unwrap_or(raw)
}

/// Painter z-order layer inside [`ImmediateUi`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum UiLayer {
    /// 3D viewport overlays (axis lines, selection brackets, gizmos) drawn behind panels.
    Underlay = 0,
    /// Non-overlapping tiled workspace panels & scrollable regions.
    Panel = 1,
    /// Radial pie menus, dropdowns, and fuzzy command palette.
    Overlay = 2,
    /// Hover tooltips & non-blocking toast notifications (always topmost).
    Tooltip = 3,
}

/// Calibrated Blender-inspired dark obsidian & warm studio color/metric tokens (`UI-002`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UiTheme {
    pub bg_window: Color,
    pub bg_panel: Color,
    pub bg_header: Color,
    pub bg_card: Color,
    pub bg_widget: Color,
    pub bg_widget_hover: Color,
    pub bg_widget_active: Color,
    pub border_subtle: Color,
    pub border_strong: Color,
    pub accent_ember: Color,
    pub accent_blue_deep: Color,
    pub accent_blue_mid: Color,
    pub accent_blue_sky: Color,
    pub accent_gold: Color,
    pub accent_teal: Color,
    pub axis_x: Color,
    pub axis_y: Color,
    pub axis_z: Color,
    pub text_primary: Color,
    pub text_secondary: Color,
    pub text_muted: Color,
    pub corner_radius: f32,
    pub row_height: f32,
    pub font_size: f32,
    pub font_size_small: f32,
    pub item_spacing: f32,
    pub panel_padding: f32,
}

impl Default for UiTheme {
    fn default() -> Self {
        Self::obsidian_studio()
    }
}

impl UiTheme {
    /// Low-halation dark obsidian studio theme with Monorok's corporate blue gradient palette
    /// (`#094D8E` -> `#0B5EAA` -> `#1888B8` / `#4AA8DE`).
    #[must_use]
    pub const fn obsidian_studio() -> Self {
        Self {
            bg_window: Color::rgba8(10, 12, 18, 255),
            bg_panel: Color::rgba8(17, 20, 28, 246),
            bg_header: Color::rgba8(23, 27, 38, 252),
            bg_card: Color::rgba8(21, 26, 36, 242),
            bg_widget: Color::rgba8(32, 38, 52, 255),
            bg_widget_hover: Color::rgba8(44, 53, 72, 255),
            bg_widget_active: Color::rgba8(54, 67, 92, 255),
            border_subtle: Color::rgba8(46, 55, 74, 224),
            border_strong: Color::rgba8(74, 92, 122, 245),
            accent_ember: Color::rgba8(24, 136, 184, 255),
            accent_blue_deep: Color::rgba8(9, 77, 142, 255),
            accent_blue_mid: Color::rgba8(11, 94, 170, 255),
            accent_blue_sky: Color::rgba8(74, 168, 222, 255),
            accent_gold: Color::rgba8(217, 173, 91, 255),
            accent_teal: Color::rgba8(45, 212, 191, 255),
            axis_x: Color::rgba8(224, 84, 84, 255),
            axis_y: Color::rgba8(82, 196, 120, 255),
            axis_z: Color::rgba8(77, 148, 255, 255),
            text_primary: Color::rgba8(245, 246, 248, 255),
            text_secondary: Color::rgba8(196, 202, 215, 255),
            text_muted: Color::rgba8(140, 149, 168, 255),
            corner_radius: 5.0,
            row_height: 24.0,
            font_size: 13.5,
            font_size_small: 11.5,
            item_spacing: 5.0,
            panel_padding: 9.0,
        }
    }

    /// Archival light studio theme matching the Monorok portal Paper mode (`#F7F5F0` + `#0B5EAA`).
    #[must_use]
    pub const fn paper_studio() -> Self {
        Self {
            bg_window: Color::rgba8(247, 245, 240, 255),
            bg_panel: Color::rgba8(255, 255, 255, 248),
            bg_header: Color::rgba8(239, 236, 229, 255),
            bg_card: Color::rgba8(242, 239, 232, 246),
            bg_widget: Color::rgba8(232, 229, 222, 255),
            bg_widget_hover: Color::rgba8(220, 228, 240, 255),
            bg_widget_active: Color::rgba8(204, 220, 238, 255),
            border_subtle: Color::rgba8(204, 209, 219, 240),
            border_strong: Color::rgba8(144, 156, 178, 250),
            accent_ember: Color::rgba8(11, 94, 170, 255),
            accent_blue_deep: Color::rgba8(9, 77, 142, 255),
            accent_blue_mid: Color::rgba8(11, 94, 170, 255),
            accent_blue_sky: Color::rgba8(24, 136, 184, 255),
            accent_gold: Color::rgba8(139, 98, 18, 255),
            accent_teal: Color::rgba8(15, 118, 110, 255),
            axis_x: Color::rgba8(200, 56, 56, 255),
            axis_y: Color::rgba8(32, 148, 82, 255),
            axis_z: Color::rgba8(11, 94, 170, 255),
            text_primary: Color::rgba8(17, 20, 28, 255),
            text_secondary: Color::rgba8(49, 55, 71, 255),
            text_muted: Color::rgba8(92, 100, 120, 255),
            corner_radius: 5.0,
            row_height: 24.0,
            font_size: 13.5,
            font_size_small: 11.5,
            item_spacing: 5.0,
            panel_padding: 9.0,
        }
    }
}

/// Borrow-free per-frame input snapshot consumed by [`ImmediateUi::begin_frame`].
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Debug)]
pub struct UiInputFrame {
    pub screen_size: Vec2,
    pub dt_sec: f32,
    pub cursor_px: Vec2,
    pub mouse_delta: Vec2,
    pub wheel_y: f32,
    pub lmb_down: bool,
    pub lmb_just_pressed: bool,
    pub lmb_just_released: bool,
    pub rmb_down: bool,
    pub rmb_just_pressed: bool,
    pub rmb_just_released: bool,
    pub mmb_down: bool,
    pub shift: bool,
    pub ctrl: bool,
    pub alt: bool,
    pub typed_chars: Vec<char>,
    pub key_backspace: bool,
    pub key_delete: bool,
    pub key_enter: bool,
    pub key_escape: bool,
    pub key_up: bool,
    pub key_down: bool,
    pub key_space_just_pressed: bool,
}

impl Default for UiInputFrame {
    fn default() -> Self {
        Self {
            screen_size: Vec2::new(1600.0, 960.0),
            dt_sec: 1.0 / 60.0,
            cursor_px: Vec2::new(-1000.0, -1000.0),
            mouse_delta: Vec2::ZERO,
            wheel_y: 0.0,
            lmb_down: false,
            lmb_just_pressed: false,
            lmb_just_released: false,
            rmb_down: false,
            rmb_just_pressed: false,
            rmb_just_released: false,
            mmb_down: false,
            shift: false,
            ctrl: false,
            alt: false,
            typed_chars: Vec::new(),
            key_backspace: false,
            key_delete: false,
            key_enter: false,
            key_escape: false,
            key_up: false,
            key_down: false,
            key_space_just_pressed: false,
        }
    }
}

impl UiInputFrame {
    /// Captures a lightweight per-frame UI input state from [`RawInputState`] in `< 100 ns`.
    #[must_use]
    pub fn from_raw_input(raw: &RawInputState, window_size: (u32, u32), dt_sec: f32) -> Self {
        let mut typed = Vec::new();
        for ev in raw.events() {
            if let InputEvent::TextInput(ch) = *ev {
                if !ch.is_control() {
                    typed.push(ch);
                }
            }
        }
        // Fallback printable ASCII from KeyPressed when platform synthetic tests omit WM_CHAR:
        if typed.is_empty() {
            let shift = raw.is_key_down(KeyCode::ShiftLeft) || raw.is_key_down(KeyCode::ShiftRight);
            let ctrl =
                raw.is_key_down(KeyCode::ControlLeft) || raw.is_key_down(KeyCode::ControlRight);
            if !ctrl {
                for ev in raw.events() {
                    if let InputEvent::KeyPressed(k) = *ev {
                        if let Some(ch) = keycode_to_fallback_ascii(k, shift) {
                            typed.push(ch);
                        }
                    }
                }
            }
        }
        Self {
            screen_size: Vec2::new(window_size.0.max(1) as f32, window_size.1.max(1) as f32),
            dt_sec: dt_sec.clamp(0.0005, 0.25),
            cursor_px: Vec2::new(raw.cursor_position.0, raw.cursor_position.1),
            mouse_delta: Vec2::new(raw.mouse_delta.0, raw.mouse_delta.1),
            wheel_y: raw.mouse_wheel_y,
            lmb_down: raw.is_mouse_down(MouseButton::Left),
            lmb_just_pressed: raw.mouse_just_pressed(MouseButton::Left),
            lmb_just_released: raw.mouse_just_released(MouseButton::Left),
            rmb_down: raw.is_mouse_down(MouseButton::Right),
            rmb_just_pressed: raw.mouse_just_pressed(MouseButton::Right),
            rmb_just_released: raw.mouse_just_released(MouseButton::Right),
            mmb_down: raw.is_mouse_down(MouseButton::Middle),
            shift: raw.is_key_down(KeyCode::ShiftLeft) || raw.is_key_down(KeyCode::ShiftRight),
            ctrl: raw.is_key_down(KeyCode::ControlLeft) || raw.is_key_down(KeyCode::ControlRight),
            alt: raw.is_key_down(KeyCode::AltLeft) || raw.is_key_down(KeyCode::AltRight),
            typed_chars: typed,
            key_backspace: raw.key_just_pressed(KeyCode::Backspace),
            key_delete: raw.key_just_pressed(KeyCode::Delete),
            key_enter: raw.key_just_pressed(KeyCode::Enter)
                || raw.key_just_pressed(KeyCode::NumpadEnter),
            key_escape: raw.key_just_pressed(KeyCode::Escape),
            key_up: raw.key_just_pressed(KeyCode::ArrowUp),
            key_down: raw.key_just_pressed(KeyCode::ArrowDown),
            key_space_just_pressed: raw.key_just_pressed(KeyCode::Space),
        }
    }
}

fn keycode_to_fallback_ascii(k: KeyCode, shift: bool) -> Option<char> {
    let ch = match k {
        KeyCode::KeyA => 'a',
        KeyCode::KeyB => 'b',
        KeyCode::KeyC => 'c',
        KeyCode::KeyD => 'd',
        KeyCode::KeyE => 'e',
        KeyCode::KeyF => 'f',
        KeyCode::KeyG => 'g',
        KeyCode::KeyH => 'h',
        KeyCode::KeyI => 'i',
        KeyCode::KeyJ => 'j',
        KeyCode::KeyK => 'k',
        KeyCode::KeyL => 'l',
        KeyCode::KeyM => 'm',
        KeyCode::KeyN => 'n',
        KeyCode::KeyO => 'o',
        KeyCode::KeyP => 'p',
        KeyCode::KeyQ => 'q',
        KeyCode::KeyR => 'r',
        KeyCode::KeyS => 's',
        KeyCode::KeyT => 't',
        KeyCode::KeyU => 'u',
        KeyCode::KeyV => 'v',
        KeyCode::KeyW => 'w',
        KeyCode::KeyX => 'x',
        KeyCode::KeyY => 'y',
        KeyCode::KeyZ => 'z',
        KeyCode::Digit0 | KeyCode::Numpad0 => return Some(if shift { ')' } else { '0' }),
        KeyCode::Digit1 | KeyCode::Numpad1 => return Some('1'),
        KeyCode::Digit2 | KeyCode::Numpad2 => return Some('2'),
        KeyCode::Digit3 | KeyCode::Numpad3 => return Some('3'),
        KeyCode::Digit4 | KeyCode::Numpad4 => return Some('4'),
        KeyCode::Digit5 | KeyCode::Numpad5 => return Some('5'),
        KeyCode::Digit6 | KeyCode::Numpad6 => return Some('6'),
        KeyCode::Digit7 | KeyCode::Numpad7 => return Some('7'),
        KeyCode::Digit8 | KeyCode::Numpad8 => return Some(if shift { '*' } else { '8' }),
        KeyCode::Digit9 | KeyCode::Numpad9 => return Some(if shift { '(' } else { '9' }),
        KeyCode::Minus | KeyCode::NumpadSubtract => return Some(if shift { '_' } else { '-' }),
        KeyCode::Equal | KeyCode::NumpadAdd => return Some(if shift { '+' } else { '=' }),
        KeyCode::Period | KeyCode::NumpadDecimal => return Some('.'),
        KeyCode::Slash | KeyCode::NumpadDivide => return Some('/'),
        KeyCode::NumpadMultiply => return Some('*'),
        KeyCode::Space => return Some(' '),
        _ => return None,
    };
    Some(if shift { ch.to_ascii_uppercase() } else { ch })
}

/// Outcome of a continuous scrubber / slider widget supporting atomic Undo coalescing.
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DragResponse {
    pub changed: bool,
    pub drag_started: bool,
    pub drag_released: bool,
    pub hovered: bool,
    pub right_clicked: bool,
}

#[derive(Clone, Debug)]
struct ToastEntry {
    message: String,
    accent: Color,
    remaining_sec: f32,
}

const MAX_EXPR_DEPTH: usize = 64;
const MAX_WIDGET_STATE_ENTRIES: usize = 1024;

/// Core Blender-style Immediate-Mode GUI context (`UI-002`).
#[derive(Clone, Debug)]
pub struct ImmediateUi {
    pub theme: UiTheme,
    input: UiInputFrame,
    layers: [Canvas2D; 4],
    active_layer: UiLayer,
    clip_stack: Vec<Rect>,
    id_stack: Vec<u64>,
    pub hot_id: UiId,
    pub active_id: UiId,
    pub focused_text_id: UiId,
    text_edit_buf: String,
    drag_accum_dist_px: f32,
    drag_did_scrub: bool,
    frame_index: u64,
    hover_t: BTreeMap<UiId, (f32, u64)>,
    scroll_y: BTreeMap<UiId, f32>,
    collapsed_closed: BTreeSet<UiId>,
    panel_hit_rects: Vec<Rect>,
    overlay_blocking: bool,
    pending_tooltip: Option<(Vec2, String)>,
    toasts: Vec<ToastEntry>,
    drag_payload: Option<DragPayload>,
    pub cursor_stack: Vec<PanelCursor>,
}

impl Default for ImmediateUi {
    fn default() -> Self {
        Self::new()
    }
}

impl ImmediateUi {
    #[must_use]
    pub fn new() -> Self {
        Self {
            theme: UiTheme::obsidian_studio(),
            input: UiInputFrame::default(),
            layers: [
                Canvas2D::new(),
                Canvas2D::new(),
                Canvas2D::new(),
                Canvas2D::new(),
            ],
            active_layer: UiLayer::Panel,
            clip_stack: Vec::new(),
            id_stack: vec![0xCBEF_4D4F_4E4F_2026],
            hot_id: UiId::NONE,
            active_id: UiId::NONE,
            focused_text_id: UiId::NONE,
            text_edit_buf: String::new(),
            drag_accum_dist_px: 0.0,
            drag_did_scrub: false,
            frame_index: 0,
            hover_t: BTreeMap::new(),
            scroll_y: BTreeMap::new(),
            collapsed_closed: BTreeSet::new(),
            panel_hit_rects: Vec::new(),
            overlay_blocking: false,
            pending_tooltip: None,
            toasts: Vec::new(),
            drag_payload: None,
            cursor_stack: Vec::new(),
        }
    }

    /// Starts a new immediate-mode UI frame using `input`.
    pub fn begin_frame(&mut self, input: UiInputFrame) {
        self.frame_index = self.frame_index.wrapping_add(1);
        for layer in &mut self.layers {
            layer.reset_frame();
        }
        self.active_layer = UiLayer::Panel;
        self.clip_stack.clear();
        self.clip_stack.push(Rect::new(
            0.0,
            0.0,
            input.screen_size.x,
            input.screen_size.y,
        ));
        self.id_stack.truncate(1);
        self.hot_id = UiId::NONE;
        self.panel_hit_rects.clear();
        self.overlay_blocking = false;
        self.pending_tooltip = None;
        self.cursor_stack.clear();

        // Advance toast timers:
        let dt = input.dt_sec;
        for t in &mut self.toasts {
            t.remaining_sec -= dt;
        }
        self.toasts.retain(|t| t.remaining_sec > 0.0);
        self.input = input;
    }

    #[must_use]
    pub const fn input(&self) -> &UiInputFrame {
        &self.input
    }

    /// Returns `true` when the pointer is over a UI panel/popup or actively dragging a UI widget,
    /// allowing the 3D viewport camera & ray-picker to ignore UI clicks cleanly!
    #[must_use]
    pub fn wants_pointer(&self) -> bool {
        if self.overlay_blocking || self.active_id != UiId::NONE {
            return true;
        }
        let p = self.input.cursor_px;
        self.panel_hit_rects.iter().any(|r| rect_contains(*r, p))
    }

    /// Returns `true` when an inline text/math field or command palette holds keyboard focus.
    #[must_use]
    pub const fn wants_keyboard(&self) -> bool {
        self.focused_text_id.0 != 0 || self.overlay_blocking
    }

    pub fn register_panel_hit_rect(&mut self, rect: Rect) {
        self.panel_hit_rects.push(rect);
    }

    pub fn set_overlay_blocking(&mut self, blocking: bool) {
        self.overlay_blocking |= blocking;
    }

    pub fn push_id(&mut self, salt: &str) {
        let next = UiId::from_label(self.current_scope_seed(), salt).0;
        self.id_stack.push(next);
    }

    pub fn pop_id(&mut self) {
        if self.id_stack.len() > 1 {
            self.id_stack.pop();
        }
    }

    #[must_use]
    pub fn id(&self, label: &str) -> UiId {
        UiId::from_label(self.current_scope_seed(), label)
    }

    fn current_scope_seed(&self) -> u64 {
        self.id_stack.last().copied().unwrap_or(1)
    }

    pub fn set_layer(&mut self, layer: UiLayer) {
        self.active_layer = layer;
    }

    pub fn push_clip(&mut self, rect: Rect) {
        let clipped = rect_intersect(self.current_clip(), rect);
        self.clip_stack.push(clipped);
    }

    pub fn pop_clip(&mut self) {
        if self.clip_stack.len() > 1 {
            self.clip_stack.pop();
        }
    }

    #[must_use]
    pub fn current_clip(&self) -> Rect {
        self.clip_stack
            .last()
            .copied()
            .unwrap_or(Rect::new(0.0, 0.0, 4096.0, 4096.0))
    }

    /// Frame-rate-independent exponential hover interpolation (`tau ~ 62.5 ms`).
    pub fn smooth_hover(&mut self, id: UiId, is_hot: bool) -> f32 {
        let target = if is_hot { 1.0_f32 } else { 0.0_f32 };
        let dt = self.input.dt_sec.max(0.0);
        let alpha = (1.0 - (-dt * 16.0).exp()).clamp(0.0, 1.0);
        let cur = self.hover_t.get(&id).map_or(0.0, |&(v, _)| v);
        let next = cur + (target - cur) * alpha;
        if next < 0.005 && !is_hot {
            self.hover_t.remove(&id);
            0.0
        } else {
            self.hover_t.insert(id, (next, self.frame_index));
            next
        }
    }

    fn prune_idle_widget_state(&mut self) {
        let cur_frame = self.frame_index;
        self.hover_t
            .retain(|_, &mut (_, last_seen)| cur_frame.wrapping_sub(last_seen) <= 2);
        while self.hover_t.len() > MAX_WIDGET_STATE_ENTRIES {
            let Some(&first_key) = self.hover_t.keys().next() else {
                break;
            };
            self.hover_t.remove(&first_key);
        }
        if self.scroll_y.len() > MAX_WIDGET_STATE_ENTRIES {
            self.scroll_y.retain(|_, v| *v > 0.5);
            while self.scroll_y.len() > MAX_WIDGET_STATE_ENTRIES {
                let Some(&first_key) = self.scroll_y.keys().next() else {
                    break;
                };
                self.scroll_y.remove(&first_key);
            }
        }
        while self.collapsed_closed.len() > MAX_WIDGET_STATE_ENTRIES {
            let Some(&first_key) = self.collapsed_closed.iter().next() else {
                break;
            };
            self.collapsed_closed.remove(&first_key);
        }
    }

    /// Queues a calm, non-blocking notification pill in the top-right viewport corner.
    pub fn push_toast(&mut self, message: impl Into<String>, accent: Color) {
        if self.toasts.len() >= 4 {
            self.toasts.remove(0);
        }
        self.toasts.push(ToastEntry {
            message: message.into(),
            accent,
            remaining_sec: 2.8,
        });
    }

    pub fn set_tooltip(&mut self, text: impl Into<String>) {
        self.pending_tooltip = Some((self.input.cursor_px + Vec2::new(14.0, 18.0), text.into()));
    }

    // -------------------------------------------------------------------------
    // Analytically Scissor-Clipped Layer Draw Primitives
    // -------------------------------------------------------------------------

    pub fn draw_rect(&mut self, layer: UiLayer, rect: Rect, radius: f32, fill: Color) {
        let Some(c) = clip_rect_nonempty(rect, self.current_clip()) else {
            return;
        };
        let eff_r = if c.width < rect.width - 0.5 || c.height < rect.height - 0.5 {
            radius.min(2.0)
        } else {
            radius
        };
        self.layers[layer as usize].rounded_rect(c, eff_r, fill);
    }

    pub fn draw_rect_stroke(
        &mut self,
        layer: UiLayer,
        rect: Rect,
        radius: f32,
        stroke: f32,
        color: Color,
    ) {
        let Some(c) = clip_rect_nonempty(rect, self.current_clip()) else {
            return;
        };
        self.layers[layer as usize].rounded_rect_stroke(c, radius, stroke, color);
    }

    pub fn draw_line(&mut self, layer: UiLayer, a: Vec2, b: Vec2, thickness: f32, color: Color) {
        let clip = self.current_clip();
        if (a.x < clip.x && b.x < clip.x)
            || (a.x > clip.x + clip.width && b.x > clip.x + clip.width)
            || (a.y < clip.y && b.y < clip.y)
            || (a.y > clip.y + clip.height && b.y > clip.y + clip.height)
        {
            return;
        }
        self.layers[layer as usize].line(a, b, thickness, color);
    }

    pub fn draw_circle(&mut self, layer: UiLayer, center: Vec2, radius: f32, color: Color) {
        let clip = self.current_clip();
        if rect_contains(clip, center) {
            self.layers[layer as usize].circle(center, radius, color);
        }
    }

    /// Draws MSDF text vertically culled and horizontally truncated with `"..."` inside `max_width`.
    pub fn draw_text_clipped(
        &mut self,
        layer: UiLayer,
        text: &str,
        pos: Vec2,
        font_size: f32,
        color: Color,
        max_width: f32,
    ) {
        if text.is_empty() || max_width <= 4.0 {
            return;
        }
        let clip = self.current_clip();
        if pos.y + font_size * 0.85 < clip.y || pos.y > clip.y + clip.height - 2.0 {
            return;
        }
        let avail = max_width.min((clip.x + clip.width) - pos.x);
        if avail <= 4.0 || pos.x < clip.x - 4.0 {
            return;
        }
        let full_w = Canvas2D::measure_text_width(text, font_size);
        if full_w <= avail {
            self.layers[layer as usize].text(text, pos, font_size, color);
        } else {
            let char_px = (font_size * 0.56).max(4.0);
            let max_chars = ((avail / char_px) as usize).saturating_sub(2);
            if max_chars == 0 {
                return;
            }
            let mut truncated: String = text.chars().take(max_chars).collect();
            truncated.push_str("..");
            self.layers[layer as usize].text(truncated, pos, font_size, color);
        }
    }

    /// Flushes `Underlay -> Panel -> Overlay -> Toasts & Tooltips` onto `dst_canvas` in painter order.
    pub fn end_frame(&mut self, dst_canvas: &mut Canvas2D) {
        self.clip_stack.truncate(1);
        self.prune_idle_widget_state();
        self.render_toasts_and_tooltip();
        for layer in &mut self.layers {
            dst_canvas.append_from(layer);
        }
    }

    fn render_toasts_and_tooltip(&mut self) {
        let screen_w = self.input.screen_size.x;
        let mut ty = 46.0_f32;
        let snapshot: Vec<(String, Color, f32)> = self
            .toasts
            .iter()
            .map(|t| (t.message.clone(), t.accent, t.remaining_sec))
            .collect();
        for (msg, accent, rem) in snapshot {
            let fade = (rem * 3.0).clamp(0.0, 1.0);
            let w = (Canvas2D::measure_text_width(&msg, 12.5) + 28.0).clamp(160.0, 420.0);
            let r = Rect::new(screen_w - w - 16.0, ty, w, 28.0);
            self.layers[UiLayer::Tooltip as usize].rounded_rect(
                r,
                6.0,
                Color::rgba8(22, 25, 32, (238.0 * fade) as u8),
            );
            self.layers[UiLayer::Tooltip as usize].rounded_rect_stroke(
                r,
                6.0,
                1.2,
                with_alpha(accent, fade),
            );
            self.layers[UiLayer::Tooltip as usize].rounded_rect(
                Rect::new(r.x + 6.0, r.y + 6.0, 3.5, r.height - 12.0),
                1.5,
                with_alpha(accent, fade),
            );
            self.layers[UiLayer::Tooltip as usize].text(
                msg,
                Vec2::new(r.x + 15.0, r.y + 7.0),
                12.5,
                with_alpha(self.theme.text_primary, fade),
            );
            ty += 34.0;
        }

        if let Some((pos, tip)) = self.pending_tooltip.take() {
            let w = (Canvas2D::measure_text_width(&tip, 12.0) + 18.0).clamp(64.0, 420.0);
            let x = pos
                .x
                .clamp(8.0, (self.input.screen_size.x - w - 8.0).max(8.0));
            let y = pos.y.clamp(8.0, (self.input.screen_size.y - 32.0).max(8.0));
            let r = Rect::new(x, y, w, 24.0);
            self.layers[UiLayer::Tooltip as usize].rounded_rect(
                r,
                4.0,
                Color::rgba8(16, 18, 24, 246),
            );
            self.layers[UiLayer::Tooltip as usize].rounded_rect_stroke(
                r,
                4.0,
                1.0,
                self.theme.border_strong,
            );
            self.layers[UiLayer::Tooltip as usize].text(
                tip,
                Vec2::new(r.x + 9.0, r.y + 5.5),
                12.0,
                self.theme.text_primary,
            );
        }

        if let Some(payload) = &self.drag_payload {
            let label = format!("Drop: {}", payload.label);
            let w = (Canvas2D::measure_text_width(&label, 12.0) + 22.0).clamp(96.0, 260.0);
            let p = self.input.cursor_px;
            let r = Rect::new(p.x + 12.0, p.y + 12.0, w, 24.0);
            self.layers[UiLayer::Tooltip as usize].rounded_rect(
                r,
                5.0,
                with_alpha(self.theme.bg_panel, 0.94),
            );
            self.layers[UiLayer::Tooltip as usize].rounded_rect_stroke(r, 5.0, 1.4, payload.accent);
            self.layers[UiLayer::Tooltip as usize].text(
                label,
                Vec2::new(r.x + 10.0, r.y + 5.5),
                12.0,
                self.theme.text_primary,
            );
            if self.input.lmb_just_released || !self.input.lmb_down {
                self.drag_payload = None;
            }
        }
    }
}

#[must_use]
pub(crate) fn rect_contains(r: Rect, p: Vec2) -> bool {
    p.x >= r.x && p.x <= r.x + r.width && p.y >= r.y && p.y <= r.y + r.height
}

#[must_use]
pub(crate) fn rect_intersect(a: Rect, b: Rect) -> Rect {
    let x0 = a.x.max(b.x);
    let y0 = a.y.max(b.y);
    let x1 = (a.x + a.width).min(b.x + b.width);
    let y1 = (a.y + a.height).min(b.y + b.height);
    Rect::new(x0, y0, (x1 - x0).max(0.0), (y1 - y0).max(0.0))
}

#[must_use]
fn clip_rect_nonempty(r: Rect, clip: Rect) -> Option<Rect> {
    let c = rect_intersect(r, clip);
    if c.width > 0.5 && c.height > 0.5 {
        Some(c)
    } else {
        None
    }
}

#[must_use]
pub(crate) fn lerp_color(a: Color, b: Color, t: f32) -> Color {
    let u = t.clamp(0.0, 1.0);
    Color::new(
        a.r + (b.r - a.r) * u,
        a.g + (b.g - a.g) * u,
        a.b + (b.b - a.b) * u,
        a.a + (b.a - a.a) * u,
    )
}

#[must_use]
pub(crate) fn with_alpha(c: Color, alpha_scale: f32) -> Color {
    Color::new(c.r, c.g, c.b, (c.a * alpha_scale).clamp(0.0, 1.0))
}

// ============================================================================
// Safe Recursive-Descent Arithmetic Evaluator (`360/8`, `1.5*4`, `pi/2`)
// ============================================================================

struct MathParser<'a> {
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

impl MathParser<'_> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn parse_expr(&mut self) -> Option<f64> {
        let mut v = self.parse_term()?;
        loop {
            self.skip_ws();
            if self.pos >= self.bytes.len() {
                break;
            }
            let op = self.bytes[self.pos];
            if op == b'+' || op == b'-' {
                self.pos += 1;
                let rhs = self.parse_term()?;
                v = if op == b'+' { v + rhs } else { v - rhs };
            } else {
                break;
            }
        }
        Some(v)
    }

    fn parse_term(&mut self) -> Option<f64> {
        let mut v = self.parse_factor()?;
        loop {
            self.skip_ws();
            if self.pos >= self.bytes.len() {
                break;
            }
            let op = self.bytes[self.pos];
            if op == b'*' || op == b'/' {
                self.pos += 1;
                let rhs = self.parse_factor()?;
                if op == b'/' && rhs.abs() < 1.0e-12 {
                    return None;
                }
                v = if op == b'*' { v * rhs } else { v / rhs };
            } else {
                break;
            }
        }
        Some(v)
    }

    fn parse_factor(&mut self) -> Option<f64> {
        self.skip_ws();
        if self.pos >= self.bytes.len() {
            return None;
        }
        if self.bytes[self.pos] == b'-' {
            if self.depth >= MAX_EXPR_DEPTH {
                return None;
            }
            self.pos += 1;
            self.depth += 1;
            let res = self.parse_factor().map(|v| -v);
            self.depth -= 1;
            return res;
        }
        if self.bytes[self.pos] == b'+' {
            if self.depth >= MAX_EXPR_DEPTH {
                return None;
            }
            self.pos += 1;
            self.depth += 1;
            let res = self.parse_factor();
            self.depth -= 1;
            return res;
        }
        if self.bytes[self.pos] == b'(' {
            if self.depth >= MAX_EXPR_DEPTH {
                return None;
            }
            self.pos += 1;
            self.depth += 1;
            let inner = self.parse_expr();
            self.depth -= 1;
            let inner = inner?;
            self.skip_ws();
            if self.pos >= self.bytes.len() || self.bytes[self.pos] != b')' {
                return None;
            }
            self.pos += 1;
            return Some(inner);
        }
        let start = self.pos;
        if self.bytes[start..].starts_with(b"tau") {
            self.pos += 3;
            return Some(std::f64::consts::TAU);
        }
        if self.bytes[start..].starts_with(b"pi") {
            self.pos += 2;
            return Some(std::f64::consts::PI);
        }
        while self.pos < self.bytes.len()
            && (self.bytes[self.pos].is_ascii_digit() || self.bytes[self.pos] == b'.')
        {
            self.pos += 1;
        }
        if self.pos == start {
            return None;
        }
        let slice = std::str::from_utf8(&self.bytes[start..self.pos]).ok()?;
        slice.parse::<f64>().ok()
    }
}

/// Evaluates safe arithmetic expressions (`+`, `-`, `*`, `/`, `( )`, `pi`, `tau`) inside numeric fields.
#[must_use]
pub fn eval_math_expr(expr: &str) -> Option<f32> {
    let trimmed = expr.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut p = MathParser {
        bytes: trimmed.as_bytes(),
        pos: 0,
        depth: 0,
    };
    let val = p.parse_expr()?;
    p.skip_ws();
    if p.pos == p.bytes.len() && val.is_finite() {
        Some(val as f32)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn math_expr_evaluates_blender_style_numeric_formulas_safely() {
        assert!((eval_math_expr("360 / 8").unwrap() - 45.0).abs() < 1e-4);
        assert!((eval_math_expr("1.5 * (2 + 4) - 0.5").unwrap() - 8.5).abs() < 1e-4);
        assert!((eval_math_expr("-pi / 2").unwrap() + std::f32::consts::FRAC_PI_2).abs() < 1e-4);
        assert!(eval_math_expr("12 / 0").is_none());
        assert!(eval_math_expr("invalid").is_none());
    }

    #[test]
    fn math_expr_rejects_deep_nesting_without_stack_overflow() {
        let deep_parens = format!("{}1{}", "(".repeat(2048), ")".repeat(2048));
        assert!(eval_math_expr(&deep_parens).is_none());

        let deep_unary = format!("{}1", "-".repeat(2048));
        assert!(eval_math_expr(&deep_unary).is_none());

        // Depth at exact limit (64) succeeds cleanly.
        let ok_parens = format!("{}42{}", "(".repeat(64), ")".repeat(64));
        assert!((eval_math_expr(&ok_parens).unwrap() - 42.0).abs() < 1e-4);
        let too_deep_parens = format!("{}42{}", "(".repeat(65), ")".repeat(65));
        assert!(eval_math_expr(&too_deep_parens).is_none());
    }

    #[test]
    fn smooth_hover_is_framerate_independent_and_prunes_idle_entries() {
        let mut ui_60 = ImmediateUi::new();
        let mut ui_120 = ImmediateUi::new();
        let id = UiId(42);

        ui_60.begin_frame(UiInputFrame {
            dt_sec: 1.0 / 60.0,
            ..UiInputFrame::default()
        });
        let h60 = ui_60.smooth_hover(id, true);

        let mut h120 = 0.0;
        for _ in 0..2 {
            ui_120.begin_frame(UiInputFrame {
                dt_sec: 1.0 / 120.0,
                ..UiInputFrame::default()
            });
            h120 = ui_120.smooth_hover(id, true);
        }
        assert!(
            (h60 - h120).abs() < 1e-4,
            "60Hz ({h60}) and 2x120Hz ({h120}) smooth_hover should match"
        );

        // Idle hover entries not touched across >2 frames are pruned on end_frame.
        let mut canvas = Canvas2D::new();
        for _ in 0..4 {
            ui_60.begin_frame(UiInputFrame::default());
            ui_60.end_frame(&mut canvas);
        }
        assert!(ui_60.hover_t.is_empty());
    }

    #[test]
    fn area_split_mosaic_is_non_overlapping_and_supports_ctrl_space_maximize() {
        let mut ui = ImmediateUi::new();
        let mut layout = AreaSplitLayout::default();
        ui.begin_frame(UiInputFrame {
            screen_size: Vec2::new(1600.0, 900.0),
            ..UiInputFrame::default()
        });
        let rects = layout.evaluate_and_interact(&mut ui);
        assert!(rects.left_panel.is_some() && rects.right_panel.is_some());
        let lp = rects.left_panel.unwrap();
        let rp = rects.right_panel.unwrap();
        assert!((lp.x + lp.width - rects.viewport.x).abs() < 1e-3);
        assert!((rects.viewport.x + rects.viewport.width - rp.x).abs() < 1e-3);

        layout.toggle_maximize_viewport();
        let max_rects = layout.evaluate_and_interact(&mut ui);
        assert!(max_rects.left_panel.is_none() && max_rects.right_panel.is_none());
        assert!((max_rects.viewport.width - 1600.0).abs() < 1e-3);
    }

    #[test]
    fn drag_scrubber_coalesces_undo_and_pie_menu_selects_wedge() {
        let mut ui = ImmediateUi::new();
        let mut canvas = Canvas2D::new();
        let mut val = 0.50_f32;
        let pill = Rect::new(40.0, 40.0, 120.0, 24.0);

        // Press & drag +20 px right:
        ui.begin_frame(UiInputFrame {
            cursor_px: Vec2::new(70.0, 50.0),
            mouse_delta: Vec2::new(20.0, 0.0),
            lmb_down: true,
            lmb_just_pressed: true,
            ..UiInputFrame::default()
        });
        let r1 = ui.drag_f32_pill(
            pill,
            "Roughness",
            None,
            &mut val,
            0.01,
            0.0,
            1.0,
            2,
            "",
            0.4,
        );
        assert!(r1.drag_started && r1.changed && !r1.drag_released);
        assert!((val - 0.70).abs() < 1e-4);
        ui.end_frame(&mut canvas);

        // Release mouse -> emits `drag_released = true` for atomic Undo commit:
        ui.begin_frame(UiInputFrame {
            cursor_px: Vec2::new(90.0, 50.0),
            lmb_down: false,
            lmb_just_released: true,
            ..UiInputFrame::default()
        });
        let r2 = ui.drag_f32_pill(
            pill,
            "Roughness",
            None,
            &mut val,
            0.01,
            0.0,
            1.0,
            2,
            "",
            0.4,
        );
        assert!(r2.drag_released);

        // Pie menu wedge #0 (+X direction) selection:
        ui.begin_frame(UiInputFrame {
            cursor_px: Vec2::new(590.0, 400.0),
            lmb_down: true,
            lmb_just_pressed: true,
            ..UiInputFrame::default()
        });
        let slices = [
            PieSlice {
                label: "Cube",
                shortcut: "1",
                accent: Color::ORANGE,
            },
            PieSlice {
                label: "Sphere",
                shortcut: "2",
                accent: Color::SKYBLUE,
            },
            PieSlice {
                label: "Light",
                shortcut: "3",
                accent: Color::GOLD,
            },
            PieSlice {
                label: "Crate",
                shortcut: "4",
                accent: Color::GREEN,
            },
        ];
        let picked = ui.pie_menu(Vec2::new(500.0, 400.0), "Add", &slices);
        assert_eq!(picked, Some(0));
    }

    #[test]
    fn bezier_node_canvas_wires_output_to_input_pins_and_unlinks_on_rmb() {
        let mut ui = ImmediateUi::new();
        let mut canvas = Canvas2D::new();
        let mut state = NodeCanvasState::default();
        let mut nodes = vec![
            GraphNode {
                id: 1,
                title: "Source".into(),
                accent: Color::ORANGE,
                pos: Vec2::new(20.0, 20.0),
                width: 120.0,
                inputs: Vec::new(),
                outputs: vec![GraphPin {
                    label: "Val".into(),
                    color: Color::ORANGE,
                }],
                preview_value: String::new(),
            },
            GraphNode {
                id: 2,
                title: "Sink".into(),
                accent: Color::SKYBLUE,
                pos: Vec2::new(220.0, 20.0),
                width: 120.0,
                inputs: vec![GraphPin {
                    label: "In".into(),
                    color: Color::SKYBLUE,
                }],
                outputs: Vec::new(),
                preview_value: String::new(),
            },
        ];
        let mut links = Vec::new();
        let rect = Rect::new(0.0, 0.0, 500.0, 300.0);
        let out_pos = nodes[0].output_pin_pos(Vec2::ZERO, Vec2::ZERO, 0);
        let in_pos = nodes[1].input_pin_pos(Vec2::ZERO, Vec2::ZERO, 0);

        // Press LMB on output pin:
        ui.begin_frame(UiInputFrame {
            cursor_px: out_pos,
            lmb_down: true,
            lmb_just_pressed: true,
            ..UiInputFrame::default()
        });
        let _ = ui.node_canvas(rect, "##test_ng", &mut nodes, &mut links, &mut state);
        ui.end_frame(&mut canvas);

        // Release LMB on input pin -> creates GraphLink!
        ui.begin_frame(UiInputFrame {
            cursor_px: in_pos,
            lmb_down: false,
            lmb_just_released: true,
            ..UiInputFrame::default()
        });
        let r_link = ui.node_canvas(rect, "##test_ng", &mut nodes, &mut links, &mut state);
        assert!(r_link.links_changed && links.len() == 1);

        // RMB on input pin -> disconnects link!
        ui.begin_frame(UiInputFrame {
            cursor_px: in_pos,
            rmb_down: true,
            rmb_just_pressed: true,
            ..UiInputFrame::default()
        });
        let r_unlink = ui.node_canvas(rect, "##test_ng", &mut nodes, &mut links, &mut state);
        assert!(r_unlink.links_changed && links.is_empty());
    }
}
