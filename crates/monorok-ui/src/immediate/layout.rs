//! Blender `ScrArea`-inspired Non-Overlapping Tiled Workspace Layout & Panel Cursors (`UI-002`).
//!
//! Keeps 100% of editor docks in predictable, non-overlapping spatial anchors with `+4 px`
//! forgiving Fitts's Law splitter hit-targets and 1-keystroke `Ctrl+Space` Viewport Maximize.

use monorok_core::{Rect, Vec2};

use super::{rect_contains, ImmediateUi, UiId, UiLayer};

/// Computed non-overlapping workspace regions for the current frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorkspaceRects {
    pub top_bar: Rect,
    pub status_bar: Rect,
    pub left_panel: Option<Rect>,
    pub right_panel: Option<Rect>,
    pub bottom_shelf: Option<Rect>,
    /// Unoccluded central 3D/2D hero viewport rectangle.
    pub viewport: Rect,
}

/// Stateful Blender-style non-overlapping split workspace manager (`ScrArea` mosaic).
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AreaSplitLayout {
    pub top_bar_height: f32,
    pub status_bar_height: f32,
    pub left_width: f32,
    pub right_width: f32,
    pub bottom_height: f32,
    pub show_left: bool,
    pub show_right: bool,
    pub show_bottom: bool,
    pub viewport_maximized: bool,
}

impl Default for AreaSplitLayout {
    fn default() -> Self {
        Self {
            top_bar_height: 36.0,
            status_bar_height: 25.0,
            left_width: 248.0,
            right_width: 308.0,
            bottom_height: 124.0,
            show_left: true,
            show_right: true,
            show_bottom: true,
            viewport_maximized: false,
        }
    }
}

impl AreaSplitLayout {
    pub fn toggle_maximize_viewport(&mut self) {
        self.viewport_maximized = !self.viewport_maximized;
    }

    /// Evaluates draggable splitters and returns non-overlapping [`WorkspaceRects`] for `screen`.
    pub fn evaluate_and_interact(&mut self, ui: &mut ImmediateUi) -> WorkspaceRects {
        let sw = ui.input.screen_size.x.max(320.0);
        let sh = ui.input.screen_size.y.max(240.0);
        let top_bar = Rect::new(0.0, 0.0, sw, self.top_bar_height);
        let status_bar = Rect::new(0.0, sh - self.status_bar_height, sw, self.status_bar_height);
        ui.register_panel_hit_rect(top_bar);
        ui.register_panel_hit_rect(status_bar);

        let body_y = top_bar.height;
        let body_h = (sh - top_bar.height - status_bar.height).max(80.0);

        if self.viewport_maximized {
            return WorkspaceRects {
                top_bar,
                status_bar,
                left_panel: None,
                right_panel: None,
                bottom_shelf: None,
                viewport: Rect::new(0.0, body_y, sw, body_h),
            };
        }

        let max_side = (sw * 0.36).max(180.0);
        self.left_width = self.left_width.clamp(176.0, max_side);
        self.right_width = self.right_width.clamp(220.0, max_side);
        self.bottom_height = self.bottom_height.clamp(84.0, (body_h * 0.56).max(120.0));

        let lw = if self.show_left { self.left_width } else { 0.0 };
        let rw = if self.show_right {
            self.right_width
        } else {
            0.0
        };
        let center_x = lw;
        let center_w = (sw - lw - rw).max(120.0);
        let bh = if self.show_bottom {
            self.bottom_height
        } else {
            0.0
        };
        let vp_h = (body_h - bh).max(80.0);

        // Interactive draggable splitters (+4 px Fitts hit-slop on each side):
        if self.show_left {
            let split_id = ui.id("##split_left");
            let hit = Rect::new(lw - 4.0, body_y, 8.0, body_h);
            if Self::drag_splitter(ui, split_id, hit, true) {
                self.left_width = (self.left_width + ui.input.mouse_delta.x).clamp(176.0, max_side);
            }
        }
        if self.show_right {
            let split_id = ui.id("##split_right");
            let rx = sw - rw;
            let hit = Rect::new(rx - 4.0, body_y, 8.0, body_h);
            if Self::drag_splitter(ui, split_id, hit, true) {
                self.right_width =
                    (self.right_width - ui.input.mouse_delta.x).clamp(220.0, max_side);
            }
        }
        if self.show_bottom {
            let split_id = ui.id("##split_bottom");
            let by = body_y + vp_h;
            let hit = Rect::new(center_x, by - 4.0, center_w, 8.0);
            if Self::drag_splitter(ui, split_id, hit, false) {
                self.bottom_height = (self.bottom_height - ui.input.mouse_delta.y)
                    .clamp(84.0, (body_h * 0.56).max(120.0));
            }
        }

        let left_panel = self.show_left.then(|| Rect::new(0.0, body_y, lw, body_h));
        let right_panel = self
            .show_right
            .then(|| Rect::new(sw - rw, body_y, rw, body_h));
        let bottom_shelf = self
            .show_bottom
            .then(|| Rect::new(center_x, body_y + vp_h, center_w, bh));

        if let Some(r) = left_panel {
            ui.register_panel_hit_rect(r);
        }
        if let Some(r) = right_panel {
            ui.register_panel_hit_rect(r);
        }
        if let Some(r) = bottom_shelf {
            ui.register_panel_hit_rect(r);
        }

        WorkspaceRects {
            top_bar,
            status_bar,
            left_panel,
            right_panel,
            bottom_shelf,
            viewport: Rect::new(center_x, body_y, center_w, vp_h),
        }
    }

    fn drag_splitter(ui: &mut ImmediateUi, id: UiId, hit: Rect, vertical_line: bool) -> bool {
        let hovered = !ui.overlay_blocking && rect_contains(hit, ui.input.cursor_px);
        if hovered {
            ui.hot_id = id;
            ui.register_panel_hit_rect(hit);
            if ui.input.lmb_just_pressed {
                ui.active_id = id;
            }
        }
        let active = ui.active_id == id;
        if active && !ui.input.lmb_down {
            ui.active_id = UiId::NONE;
        }
        let t = ui.smooth_hover(id, hovered || active);
        if t > 0.02 {
            let col = if active {
                ui.theme.accent_ember
            } else {
                super::with_alpha(ui.theme.accent_gold, t * 0.85)
            };
            if vertical_line {
                let x = hit.x + hit.width * 0.5;
                ui.draw_line(
                    UiLayer::Overlay,
                    Vec2::new(x, hit.y + 4.0),
                    Vec2::new(x, hit.y + hit.height - 4.0),
                    2.0,
                    col,
                );
            } else {
                let y = hit.y + hit.height * 0.5;
                ui.draw_line(
                    UiLayer::Overlay,
                    Vec2::new(hit.x + 4.0, y),
                    Vec2::new(hit.x + hit.width - 4.0, y),
                    2.0,
                    col,
                );
            }
        }
        active && ui.input.lmb_down
    }
}

/// Flowing vertical layout cursor inside a panel or scroll area.
#[derive(Clone, Copy, Debug)]
pub struct PanelCursor {
    pub bounds: Rect,
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub scroll_id: Option<UiId>,
    pub start_y: f32,
}

impl PanelCursor {
    #[must_use]
    pub fn from_inner_rect(inner: Rect, scroll_offset: f32, scroll_id: Option<UiId>) -> Self {
        Self {
            bounds: inner,
            x: inner.x,
            y: inner.y - scroll_offset,
            width: inner.width.max(16.0),
            scroll_id,
            start_y: inner.y - scroll_offset,
        }
    }

    pub fn next_row(&mut self, height: f32, spacing: f32) -> Rect {
        let r = Rect::new(self.x, self.y, self.width, height);
        self.y += height + spacing;
        r
    }

    #[must_use]
    pub fn content_height(&self) -> f32 {
        (self.y - self.start_y).max(0.0)
    }
}
