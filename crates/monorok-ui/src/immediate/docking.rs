//! Tabbed Dock Headers, Workspace Presets, Unity 6-Style Scene View Overlays,
//! Drag-and-Drop Payloads, Frame-Exact Timeline Scrubber & Craft Budget Flamebar (`UI-002`, `TOOL-010`).

use monorok_core::{Color, Rect, Vec2};

use super::{
    layout::PanelCursor, rect_contains, visible_label, with_alpha, AreaSplitLayout, ImmediateUi,
    UiLayer,
};

/// Built-in Studio workspace layout presets (Blender / Godot / UE5 workflow profiles).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WorkspacePreset {
    #[default]
    Layout = 0,
    LookDev = 1,
    WorldBuild = 2,
    TimeSeq = 3,
    DebugProfile = 4,
}

impl WorkspacePreset {
    pub const ALL: [Self; 5] = [
        Self::Layout,
        Self::LookDev,
        Self::WorldBuild,
        Self::TimeSeq,
        Self::DebugProfile,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Layout => "Layout",
            Self::LookDev => "LookDev",
            Self::WorldBuild => "WorldBuild",
            Self::TimeSeq => "Sequencer",
            Self::DebugProfile => "Profile",
        }
    }

    #[must_use]
    pub const fn from_idx(idx: usize) -> Self {
        match idx {
            1 => Self::LookDev,
            2 => Self::WorldBuild,
            3 => Self::TimeSeq,
            4 => Self::DebugProfile,
            _ => Self::Layout,
        }
    }
}

impl AreaSplitLayout {
    /// Applies a canonical studio workspace preset (`Layout`, `LookDev`, `WorldBuild`, `TimeSeq`, `DebugProfile`).
    pub fn apply_preset(&mut self, preset: WorkspacePreset) {
        self.viewport_maximized = false;
        match preset {
            WorkspacePreset::Layout => {
                self.show_left = true;
                self.show_right = true;
                self.show_bottom = true;
                self.left_width = 248.0;
                self.right_width = 308.0;
                self.bottom_height = 136.0;
            }
            WorkspacePreset::LookDev => {
                self.show_left = false;
                self.show_right = true;
                self.show_bottom = true;
                self.right_width = 324.0;
                self.bottom_height = 108.0;
            }
            WorkspacePreset::WorldBuild => {
                self.show_left = true;
                self.show_right = true;
                self.show_bottom = true;
                self.left_width = 232.0;
                self.right_width = 296.0;
                self.bottom_height = 164.0;
            }
            WorkspacePreset::TimeSeq => {
                self.show_left = true;
                self.show_right = false;
                self.show_bottom = true;
                self.left_width = 224.0;
                self.bottom_height = 230.0;
            }
            WorkspacePreset::DebugProfile => {
                self.show_left = false;
                self.show_right = true;
                self.show_bottom = true;
                self.right_width = 340.0;
                self.bottom_height = 220.0;
            }
        }
    }
}

/// Anchor corner/edge for translucent Unity 6-style Scene View Overlays inside the hero viewport.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViewportOverlayAnchor {
    TopLeft,
    TopCenter,
    TopRight,
    BottomLeft,
    BottomCenter,
    BottomRight,
}

/// Typed drag-and-drop payload carried between Content Drawer, Outliner, Inspector, and Viewport.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DragPayloadKind {
    AssetPath,
    PrefabId,
    SiMatterPreset,
    SceneNode,
    LuauScript,
}

/// Active pointer drag-and-drop transfer state inside [`ImmediateUi`].
#[derive(Clone, Debug, PartialEq)]
pub struct DragPayload {
    pub kind: DragPayloadKind,
    pub id: String,
    pub label: String,
    pub accent: Color,
}

/// Result of interacting with [`ImmediateUi::timeline_scrubber`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TimelineScrubberResponse {
    pub frame_changed: bool,
    pub hovered: bool,
    pub dragging: bool,
}

/// Single colored timing bar rendered inside [`ImmediateUi::flamebar_strip`].
#[derive(Clone, Copy, Debug)]
pub struct FlameSegment<'a> {
    pub label: &'a str,
    pub duration_us: f32,
    pub color: Color,
}

impl ImmediateUi {
    /// Computes an anchored floating rectangle inside `viewport` for a Scene View Overlay.
    #[must_use]
    pub fn viewport_overlay_rect(
        viewport: Rect,
        anchor: ViewportOverlayAnchor,
        width: f32,
        height: f32,
        margin: f32,
    ) -> Rect {
        let w = width.min((viewport.width - margin * 2.0).max(48.0));
        let h = height.min((viewport.height - margin * 2.0).max(28.0));
        let x = match anchor {
            ViewportOverlayAnchor::TopLeft | ViewportOverlayAnchor::BottomLeft => {
                viewport.x + margin
            }
            ViewportOverlayAnchor::TopCenter | ViewportOverlayAnchor::BottomCenter => {
                viewport.x + (viewport.width - w) * 0.5
            }
            ViewportOverlayAnchor::TopRight | ViewportOverlayAnchor::BottomRight => {
                viewport.x + viewport.width - w - margin
            }
        };
        let y = match anchor {
            ViewportOverlayAnchor::TopLeft
            | ViewportOverlayAnchor::TopCenter
            | ViewportOverlayAnchor::TopRight => viewport.y + margin,
            ViewportOverlayAnchor::BottomLeft
            | ViewportOverlayAnchor::BottomCenter
            | ViewportOverlayAnchor::BottomRight => viewport.y + viewport.height - h - margin,
        };
        Rect::new(x, y, w, h)
    }

    /// Opens a translucent Unity 6-style Scene View Overlay pinned inside the 3D viewport.
    pub fn begin_viewport_overlay(&mut self, rect: Rect, title: &str) {
        self.push_id(title);
        self.register_panel_hit_rect(rect);

        self.draw_rect(
            UiLayer::Overlay,
            rect,
            7.0,
            with_alpha(self.theme.bg_panel, 0.88),
        );
        self.draw_rect_stroke(
            UiLayer::Overlay,
            rect,
            7.0,
            1.0,
            with_alpha(self.theme.accent_blue_sky, 0.35),
        );

        let pad = 8.0_f32;
        let inner = Rect::new(
            rect.x + pad,
            rect.y + pad,
            (rect.width - pad * 2.0).max(16.0),
            (rect.height - pad * 2.0).max(16.0),
        );
        self.push_clip(rect);
        self.cursor_stack
            .push(PanelCursor::from_inner_rect(inner, 0.0, None));
    }

    /// Closes an open Scene View Overlay started by [`Self::begin_viewport_overlay`].
    pub fn end_viewport_overlay(&mut self) {
        self.cursor_stack.pop();
        self.pop_clip();
        self.pop_id();
    }

    /// Renders a Godot/Blender-style tabbed dock header strip and returns `true` if `active` changed.
    pub fn dock_tab_bar(&mut self, rect: Rect, labels: &[&str], active: &mut usize) -> bool {
        if labels.is_empty() {
            return false;
        }
        self.register_panel_hit_rect(rect);
        self.draw_rect(UiLayer::Panel, rect, 0.0, self.theme.bg_header);
        self.draw_line(
            UiLayer::Panel,
            Vec2::new(rect.x, rect.y + rect.height),
            Vec2::new(rect.x + rect.width, rect.y + rect.height),
            1.0,
            self.theme.border_subtle,
        );

        let mut changed = false;
        let tab_w = (rect.width / labels.len() as f32).max(52.0);
        for (i, &label) in labels.iter().enumerate() {
            let tab_r = Rect::new(rect.x + i as f32 * tab_w, rect.y, tab_w, rect.height);
            let id = self.id(&format!("##dock_tab_{i}_{label}"));
            let hovered = !self.overlay_blocking && rect_contains(tab_r, self.input.cursor_px);
            if hovered {
                self.hot_id = id;
                if self.input.lmb_just_pressed && *active != i {
                    *active = i;
                    changed = true;
                }
            }
            let is_active = *active == i;
            if is_active {
                self.draw_rect(UiLayer::Panel, tab_r, 0.0, self.theme.bg_panel);
                self.draw_rect(
                    UiLayer::Panel,
                    Rect::new(
                        tab_r.x + 2.0,
                        tab_r.y + tab_r.height - 2.5,
                        tab_r.width - 4.0,
                        2.5,
                    ),
                    1.0,
                    self.theme.accent_blue_sky,
                );
            } else if hovered {
                self.draw_rect(
                    UiLayer::Panel,
                    tab_r,
                    0.0,
                    with_alpha(self.theme.bg_widget_hover, 0.55),
                );
            }
            let txt_col = if is_active {
                self.theme.text_primary
            } else if hovered {
                self.theme.text_secondary
            } else {
                self.theme.text_muted
            };
            self.draw_text_clipped(
                UiLayer::Panel,
                visible_label(label),
                Vec2::new(tab_r.x + 8.0, tab_r.y + 6.5),
                11.5,
                txt_col,
                tab_r.width - 12.0,
            );
        }
        changed
    }

    /// Starts a drag-and-drop transfer with `payload`.
    pub fn begin_drag_payload(&mut self, payload: DragPayload) {
        self.drag_payload = Some(payload);
    }

    /// Returns the currently dragged payload (if any).
    #[must_use]
    pub fn active_drag_payload(&self) -> Option<&DragPayload> {
        self.drag_payload.as_ref()
    }

    /// Accepts and consumes an active drag-and-drop payload matching `kind` when released inside `target`.
    pub fn accept_drag_payload(
        &mut self,
        target: Rect,
        kind: DragPayloadKind,
    ) -> Option<DragPayload> {
        let matches = self.drag_payload.as_ref().is_some_and(|p| p.kind == kind);
        if !matches {
            return None;
        }
        let inside = rect_contains(target, self.input.cursor_px);
        if inside {
            self.draw_rect_stroke(
                UiLayer::Overlay,
                target,
                5.0,
                2.0,
                self.theme.accent_blue_sky,
            );
            if self.input.lmb_just_released {
                return self.drag_payload.take();
            }
        }
        None
    }

    /// Renders a frame-exact deterministic timeline scrubber (for Sequencer & Time-Travel PIE).
    pub fn timeline_scrubber(
        &mut self,
        rect: Rect,
        id_label: &str,
        current_frame: &mut u64,
        max_frame: u64,
        keyframe_markers: &[u64],
    ) -> TimelineScrubberResponse {
        let id = self.id(id_label);
        let max_f = max_frame.max(1);
        let hovered = !self.overlay_blocking && rect_contains(rect, self.input.cursor_px);
        if hovered {
            self.hot_id = id;
            if self.input.lmb_just_pressed {
                self.active_id = id;
            }
        }
        let dragging = self.active_id == id && self.input.lmb_down;
        if self.active_id == id && !self.input.lmb_down {
            self.active_id = super::UiId::NONE;
        }

        let mut frame_changed = false;
        if dragging || (hovered && self.input.lmb_just_pressed) {
            let t = ((self.input.cursor_px.x - rect.x) / rect.width.max(1.0)).clamp(0.0, 1.0);
            let next_f = (t * max_f as f32).round() as u64;
            if next_f != *current_frame {
                *current_frame = next_f;
                frame_changed = true;
            }
        }

        // Background track + filled corporate-blue progress
        self.draw_rect(UiLayer::Panel, rect, 4.0, self.theme.bg_widget);
        self.draw_rect_stroke(UiLayer::Panel, rect, 4.0, 1.0, self.theme.border_subtle);
        let frac = (*current_frame as f32 / max_f as f32).clamp(0.0, 1.0);
        if frac > 0.0 {
            self.draw_rect(
                UiLayer::Panel,
                Rect::new(
                    rect.x + 1.0,
                    rect.y + 1.0,
                    (rect.width - 2.0) * frac,
                    rect.height - 2.0,
                ),
                3.0,
                with_alpha(self.theme.accent_blue_mid, 0.55),
            );
        }

        // Keyframe markers
        for &kf in keyframe_markers {
            let kf_x = rect.x + (kf.min(max_f) as f32 / max_f as f32) * rect.width;
            self.draw_rect(
                UiLayer::Panel,
                Rect::new(kf_x - 2.5, rect.y + rect.height * 0.5 - 2.5, 5.0, 5.0),
                1.0,
                self.theme.accent_gold,
            );
        }

        // Playhead line + badge
        let px = rect.x + frac * rect.width;
        self.draw_line(
            UiLayer::Panel,
            Vec2::new(px, rect.y),
            Vec2::new(px, rect.y + rect.height),
            2.0,
            self.theme.accent_blue_sky,
        );
        self.draw_text_clipped(
            UiLayer::Panel,
            &format!("F{current_frame} / {max_f}"),
            Vec2::new(rect.x + 8.0, rect.y + (rect.height - 12.0) * 0.5),
            11.0,
            self.theme.text_primary,
            rect.width - 16.0,
        );

        TimelineScrubberResponse {
            frame_changed,
            hovered,
            dragging,
        }
    }

    /// Renders a compact horizontal Craft Budget / Profiler flamebar strip.
    pub fn flamebar_strip(&mut self, rect: Rect, budget_us: f32, segments: &[FlameSegment<'_>]) {
        self.draw_rect(UiLayer::Panel, rect, 4.0, self.theme.bg_widget);
        self.draw_rect_stroke(UiLayer::Panel, rect, 4.0, 1.0, self.theme.border_subtle);
        let denom = budget_us.max(1.0);
        let mut cursor_x = rect.x + 1.0;
        let max_x = rect.x + rect.width - 1.0;
        for seg in segments {
            let seg_w = ((seg.duration_us.max(0.0) / denom) * (rect.width - 2.0))
                .min((max_x - cursor_x).max(0.0));
            if seg_w <= 0.5 {
                continue;
            }
            let seg_r = Rect::new(cursor_x, rect.y + 1.0, seg_w, (rect.height - 2.0).max(2.0));
            self.draw_rect(UiLayer::Panel, seg_r, 2.0, seg.color);
            if seg_w > 46.0 {
                self.draw_text_clipped(
                    UiLayer::Panel,
                    seg.label,
                    Vec2::new(seg_r.x + 4.0, seg_r.y + 3.0),
                    10.0,
                    self.theme.text_primary,
                    seg_w - 6.0,
                );
            }
            cursor_x += seg_w + 1.0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::immediate::UiInputFrame;

    #[test]
    fn workspace_presets_and_drag_drop_round_trip_cleanly() {
        let mut layout = AreaSplitLayout::default();
        layout.apply_preset(WorkspacePreset::TimeSeq);
        assert!(layout.show_left && !layout.show_right && layout.show_bottom);
        assert!(layout.bottom_height >= 220.0);

        let mut ui = ImmediateUi::new();
        let target = Rect::new(100.0, 100.0, 200.0, 120.0);
        ui.begin_frame(UiInputFrame {
            cursor_px: Vec2::new(150.0, 140.0),
            lmb_down: true,
            ..UiInputFrame::default()
        });
        ui.begin_drag_payload(DragPayload {
            kind: DragPayloadKind::SiMatterPreset,
            id: "tempered_steel".into(),
            label: "Tempered Steel".into(),
            accent: ui.theme.accent_blue_sky,
        });
        assert!(ui.active_drag_payload().is_some());
        assert!(ui
            .accept_drag_payload(target, DragPayloadKind::SiMatterPreset)
            .is_none());

        ui.begin_frame(UiInputFrame {
            cursor_px: Vec2::new(150.0, 140.0),
            lmb_just_released: true,
            ..UiInputFrame::default()
        });
        let dropped = ui
            .accept_drag_payload(target, DragPayloadKind::SiMatterPreset)
            .expect("drop inside target rect must succeed");
        assert_eq!(dropped.id, "tempered_steel");
        assert!(ui.active_drag_payload().is_none());
    }

    #[test]
    fn timeline_scrubber_maps_pointer_x_to_exact_frame() {
        let mut ui = ImmediateUi::new();
        let bar = Rect::new(100.0, 400.0, 400.0, 24.0);
        ui.begin_frame(UiInputFrame {
            cursor_px: Vec2::new(300.0, 412.0),
            lmb_down: true,
            lmb_just_pressed: true,
            ..UiInputFrame::default()
        });
        let mut frame = 0u64;
        let res = ui.timeline_scrubber(bar, "##scrub", &mut frame, 600, &[60, 300, 540]);
        assert!(res.frame_changed);
        assert_eq!(frame, 300);
    }
}
