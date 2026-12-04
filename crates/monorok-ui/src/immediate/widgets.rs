//! Blender-Inspired Tactile Immediate-Mode Widgets, Dual-Mode Arithmetic `DragValue` Scrubbers,
//! Radial Marking Pie Menus, Fuzzy Command Palette & Contextual Status Bar (`UI-002`, `TOOL-009`).

use std::f32::consts::TAU;

use monorok_2d::Canvas2D;
use monorok_core::{Color, Rect, Vec2, Vec3};

use super::{
    eval_math_expr, layout::PanelCursor, lerp_color, rect_contains, visible_label, with_alpha,
    DragResponse, ImmediateUi, UiId, UiLayer,
};

/// Radial slice descriptor for [`ImmediateUi::pie_menu`] (`Shift+A` marking menu).
#[derive(Clone, Copy, Debug)]
pub struct PieSlice<'a> {
    pub label: &'a str,
    pub shortcut: &'a str,
    pub accent: Color,
}

/// Searchable operator row inside [`ImmediateUi::command_palette`] (`F3` / `Ctrl+K`).
#[derive(Clone, Copy, Debug)]
pub struct CommandPaletteEntry<'a> {
    pub id: usize,
    pub category: &'a str,
    pub title: &'a str,
    pub shortcut: &'a str,
}

/// Keycap affordance badge rendered inside [`ImmediateUi::status_bar`].
#[derive(Clone, Copy, Debug)]
pub struct StatusHint<'a> {
    pub key: &'a str,
    pub action: &'a str,
}

impl ImmediateUi {
    // -------------------------------------------------------------------------
    // Panel & Scrollable Area Containers
    // -------------------------------------------------------------------------

    /// Opens a titled, scissor-clipped, mouse-wheel-scrollable workspace panel.
    pub fn begin_panel(&mut self, rect: Rect, title: &str, badge_color: Color) {
        self.push_id(title);
        self.register_panel_hit_rect(rect);

        self.draw_rect(UiLayer::Panel, rect, 0.0, self.theme.bg_panel);
        self.draw_rect_stroke(UiLayer::Panel, rect, 0.0, 1.0, self.theme.border_subtle);

        let header_h = 28.0_f32;
        let header = Rect::new(rect.x, rect.y, rect.width, header_h);
        self.draw_rect(UiLayer::Panel, header, 0.0, self.theme.bg_header);
        self.draw_line(
            UiLayer::Panel,
            Vec2::new(header.x, header.y + header.height),
            Vec2::new(header.x + header.width, header.y + header.height),
            1.0,
            self.theme.border_subtle,
        );
        self.draw_rect(
            UiLayer::Panel,
            Rect::new(header.x + 8.0, header.y + 8.0, 4.0, 12.0),
            2.0,
            badge_color,
        );
        self.draw_text_clipped(
            UiLayer::Panel,
            visible_label(title),
            Vec2::new(header.x + 17.0, header.y + 7.5),
            12.5,
            self.theme.text_primary,
            header.width - 24.0,
        );

        let pad = self.theme.panel_padding;
        let body_clip = Rect::new(
            rect.x + 2.0,
            rect.y + header_h + 1.0,
            (rect.width - 4.0).max(8.0),
            (rect.height - header_h - 2.0).max(8.0),
        );
        let scroll_id = self.id("##panel_scroll");
        if !self.overlay_blocking
            && rect_contains(body_clip, self.input.cursor_px)
            && self.input.wheel_y.abs() > 0.001
        {
            let cur = self.scroll_y.get(&scroll_id).copied().unwrap_or(0.0);
            self.scroll_y
                .insert(scroll_id, (cur - self.input.wheel_y * 34.0).max(0.0));
        }
        let offset = self.scroll_y.get(&scroll_id).copied().unwrap_or(0.0);
        let inner = Rect::new(
            rect.x + pad,
            rect.y + header_h + pad,
            (rect.width - pad * 2.0 - 5.0).max(16.0),
            (rect.height - header_h - pad * 2.0).max(16.0),
        );
        self.push_clip(body_clip);
        self.cursor_stack
            .push(PanelCursor::from_inner_rect(inner, offset, Some(scroll_id)));
    }

    /// Closes the current panel, clamps scroll range, and draws a subtle scrollbar thumb if needed.
    pub fn end_panel(&mut self) {
        if let Some(cur) = self.cursor_stack.pop() {
            if let Some(sid) = cur.scroll_id {
                let content_h = cur.content_height();
                let view_h = cur.bounds.height.max(1.0);
                let max_scroll = (content_h - view_h + 12.0).max(0.0);
                let clamped = self
                    .scroll_y
                    .get(&sid)
                    .copied()
                    .unwrap_or(0.0)
                    .clamp(0.0, max_scroll);
                if clamped > 0.0 {
                    self.scroll_y.insert(sid, clamped);
                } else {
                    self.scroll_y.remove(&sid);
                }
                if max_scroll > 2.0 {
                    let thumb_h = ((view_h / content_h.max(1.0)) * view_h).clamp(18.0, view_h);
                    let thumb_y =
                        cur.bounds.y + (clamped / max_scroll) * (view_h - thumb_h).max(0.0);
                    let track_x = cur.bounds.x + cur.bounds.width + 2.0;
                    self.draw_rect(
                        UiLayer::Panel,
                        Rect::new(track_x, thumb_y, 3.0, thumb_h),
                        1.5,
                        with_alpha(self.theme.border_strong, 0.75),
                    );
                }
            }
        }
        self.pop_clip();
        self.pop_id();
    }

    fn next_row(&mut self, height: f32) -> Rect {
        let spacing = self.theme.item_spacing;
        if let Some(c) = self.cursor_stack.last_mut() {
            c.next_row(height, spacing)
        } else {
            Rect::new(8.0, 8.0, 200.0, height)
        }
    }

    pub fn add_space(&mut self, px: f32) {
        if let Some(c) = self.cursor_stack.last_mut() {
            c.y += px;
        }
    }

    pub fn separator(&mut self) {
        let r = self.next_row(5.0);
        let y = r.y + 2.5;
        self.draw_line(
            UiLayer::Panel,
            Vec2::new(r.x, y),
            Vec2::new(r.x + r.width, y),
            1.0,
            self.theme.border_subtle,
        );
    }

    pub fn label(&mut self, text: &str) {
        let r = self.next_row(18.0);
        self.draw_text_clipped(
            UiLayer::Panel,
            text,
            Vec2::new(r.x, r.y + 2.0),
            self.theme.font_size,
            self.theme.text_primary,
            r.width,
        );
    }

    pub fn muted_label(&mut self, text: &str) {
        let r = self.next_row(16.0);
        self.draw_text_clipped(
            UiLayer::Panel,
            text,
            Vec2::new(r.x, r.y + 1.5),
            self.theme.font_size_small,
            self.theme.text_muted,
            r.width,
        );
    }

    pub fn key_value_row(&mut self, key: &str, value: &str) {
        let r = self.next_row(18.0);
        let split = r.width * 0.46;
        self.draw_text_clipped(
            UiLayer::Panel,
            key,
            Vec2::new(r.x, r.y + 2.0),
            self.theme.font_size_small,
            self.theme.text_muted,
            split - 4.0,
        );
        self.draw_text_clipped(
            UiLayer::Panel,
            value,
            Vec2::new(r.x + split, r.y + 2.0),
            self.theme.font_size_small,
            self.theme.text_secondary,
            r.width - split,
        );
    }

    /// Blender-style collapsible inspector card section (`default_open = true`).
    pub fn collapsing_header(&mut self, label: &str, default_open: bool) -> bool {
        let id = self.id(label);
        let r = self.next_row(23.0);
        let is_open = if default_open {
            !self.collapsed_closed.contains(&id)
        } else {
            self.collapsed_closed.contains(&id)
        };
        let hovered = self.hit_test_clipped(r);
        if hovered {
            self.hot_id = id;
            if self.input.lmb_just_pressed {
                if self.collapsed_closed.contains(&id) {
                    self.collapsed_closed.remove(&id);
                } else {
                    self.collapsed_closed.insert(id);
                }
            }
        }
        let t = self.smooth_hover(id, hovered);
        let bg = lerp_color(self.theme.bg_card, self.theme.bg_widget_hover, t * 0.65);
        self.draw_rect(UiLayer::Panel, r, 4.0, bg);
        let arrow = if is_open { "v " } else { "> " };
        let title = format!("{arrow}{}", visible_label(label));
        self.draw_text_clipped(
            UiLayer::Panel,
            &title,
            Vec2::new(r.x + 7.0, r.y + 4.5),
            12.5,
            self.theme.text_primary,
            r.width - 12.0,
        );
        if default_open {
            !self.collapsed_closed.contains(&id)
        } else {
            self.collapsed_closed.contains(&id)
        }
    }

    // -------------------------------------------------------------------------
    // Buttons, Toggles & Connected Segmented Pill Strips
    // -------------------------------------------------------------------------

    pub fn button(&mut self, label: &str) -> bool {
        let r = self.next_row(self.theme.row_height);
        self.button_in_rect(r, label, None, false)
    }

    pub fn accent_button(&mut self, label: &str, accent: Color) -> bool {
        let r = self.next_row(self.theme.row_height + 2.0);
        self.button_in_rect(r, label, Some(accent), false)
    }

    /// Renders a button at an explicit [`Rect`] (used both in flowing panels and top headers/shelves).
    pub fn button_in_rect(
        &mut self,
        rect: Rect,
        label: &str,
        accent: Option<Color>,
        selected: bool,
    ) -> bool {
        let id = self.id(label);
        let hovered = self.hit_test_clipped(rect);
        if hovered {
            self.hot_id = id;
            if self.input.lmb_just_pressed {
                self.active_id = id;
            }
        }
        let active = self.active_id == id;
        let clicked = active && self.input.lmb_just_released && hovered;
        if active && !self.input.lmb_down {
            self.active_id = UiId::NONE;
        }

        let t = self.smooth_hover(id, hovered || active);
        let base_bg = if let Some(ac) = accent {
            if selected {
                ac
            } else {
                lerp_color(self.theme.bg_widget, ac, 0.78)
            }
        } else if selected {
            lerp_color(self.theme.bg_widget, self.theme.accent_ember, 0.72)
        } else {
            self.theme.bg_widget
        };
        let bg = if active {
            lerp_color(base_bg, Color::WHITE, 0.16)
        } else {
            lerp_color(base_bg, self.theme.bg_widget_hover, t * 0.55)
        };
        let border = if selected || accent.is_some() {
            accent.unwrap_or(self.theme.accent_ember)
        } else {
            lerp_color(self.theme.border_subtle, self.theme.border_strong, t)
        };

        let rad = self.theme.corner_radius;
        self.draw_rect(UiLayer::Panel, rect, rad, bg);
        self.draw_rect_stroke(UiLayer::Panel, rect, rad, 1.0, border);

        let vis = visible_label(label);
        let tw = Canvas2D::measure_text_width(vis, self.theme.font_size_small);
        let tx = rect.x + ((rect.width - tw) * 0.5).max(5.0);
        let ty = rect.y + (rect.height - self.theme.font_size_small) * 0.5;
        self.draw_text_clipped(
            UiLayer::Panel,
            vis,
            Vec2::new(tx, ty),
            self.theme.font_size_small,
            self.theme.text_primary,
            rect.width - 8.0,
        );
        clicked
    }

    /// Blender `uiLayout::row(align = true)` connected capsule strip (`0 px` dead gap!).
    pub fn segmented_pills(
        &mut self,
        id_salt: &str,
        options: &[&str],
        active_idx: &mut usize,
    ) -> bool {
        if options.is_empty() {
            return false;
        }
        let r = self.next_row(self.theme.row_height);
        self.segmented_pills_in_rect(r, id_salt, options, active_idx)
    }

    pub fn segmented_pills_in_rect(
        &mut self,
        rect: Rect,
        id_salt: &str,
        options: &[&str],
        active_idx: &mut usize,
    ) -> bool {
        if options.is_empty() {
            return false;
        }
        self.push_id(id_salt);
        self.draw_rect(
            UiLayer::Panel,
            rect,
            self.theme.corner_radius,
            self.theme.bg_widget,
        );
        let seg_w = rect.width / (options.len() as f32);
        let mut changed = false;

        for (i, &opt) in options.iter().enumerate() {
            let sr = Rect::new(rect.x + (i as f32) * seg_w, rect.y, seg_w, rect.height);
            let id = self.id(opt);
            let hovered = self.hit_test_clipped(sr);
            if hovered {
                self.hot_id = id;
                if self.input.lmb_just_pressed && *active_idx != i {
                    *active_idx = i;
                    changed = true;
                }
            }
            let t = self.smooth_hover(id, hovered);
            let is_sel = *active_idx == i;
            if is_sel || t > 0.02 {
                let fill = if is_sel {
                    self.theme.accent_ember
                } else {
                    with_alpha(self.theme.bg_widget_hover, t * 0.85)
                };
                self.draw_rect(
                    UiLayer::Panel,
                    Rect::new(sr.x + 1.0, sr.y + 1.0, sr.width - 2.0, sr.height - 2.0),
                    (self.theme.corner_radius - 1.0).max(2.0),
                    fill,
                );
            }
            if i > 0 {
                self.draw_line(
                    UiLayer::Panel,
                    Vec2::new(sr.x, sr.y + 4.0),
                    Vec2::new(sr.x, sr.y + sr.height - 4.0),
                    1.0,
                    self.theme.border_subtle,
                );
            }
            let tw = Canvas2D::measure_text_width(opt, 11.5);
            let tx = sr.x + ((sr.width - tw) * 0.5).max(3.0);
            let ty = sr.y + (sr.height - 11.5) * 0.5;
            self.draw_text_clipped(
                UiLayer::Panel,
                opt,
                Vec2::new(tx, ty),
                11.5,
                if is_sel {
                    Color::WHITE
                } else {
                    self.theme.text_secondary
                },
                sr.width - 4.0,
            );
        }
        self.draw_rect_stroke(
            UiLayer::Panel,
            rect,
            self.theme.corner_radius,
            1.0,
            self.theme.border_subtle,
        );
        self.pop_id();
        changed
    }

    pub fn checkbox(&mut self, label: &str, value: &mut bool) -> bool {
        let id = self.id(label);
        let r = self.next_row(22.0);
        let hovered = self.hit_test_clipped(r);
        let mut changed = false;
        if hovered {
            self.hot_id = id;
            if self.input.lmb_just_pressed {
                *value = !*value;
                changed = true;
            }
        }
        let t = self.smooth_hover(id, hovered);
        let box_r = Rect::new(r.x, r.y + 3.0, 16.0, 16.0);
        let fill = if *value {
            self.theme.accent_ember
        } else {
            lerp_color(self.theme.bg_widget, self.theme.bg_widget_hover, t)
        };
        self.draw_rect(UiLayer::Panel, box_r, 3.5, fill);
        self.draw_rect_stroke(UiLayer::Panel, box_r, 3.5, 1.0, self.theme.border_strong);
        if *value {
            self.draw_line(
                UiLayer::Panel,
                Vec2::new(box_r.x + 3.5, box_r.y + 8.5),
                Vec2::new(box_r.x + 7.0, box_r.y + 12.0),
                1.8,
                Color::WHITE,
            );
            self.draw_line(
                UiLayer::Panel,
                Vec2::new(box_r.x + 7.0, box_r.y + 12.0),
                Vec2::new(box_r.x + 12.5, box_r.y + 4.5),
                1.8,
                Color::WHITE,
            );
        }
        self.draw_text_clipped(
            UiLayer::Panel,
            visible_label(label),
            Vec2::new(r.x + 23.0, r.y + 4.0),
            self.theme.font_size_small,
            self.theme.text_primary,
            r.width - 24.0,
        );
        changed
    }

    // -------------------------------------------------------------------------
    // Dual-Mode Blender `DragValue` Scrubber + Inline Math Expression Input
    // -------------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    pub fn drag_f32(
        &mut self,
        label: &str,
        value: &mut f32,
        speed: f32,
        min: f32,
        max: f32,
        decimals: usize,
        unit: &str,
        default_val: f32,
    ) -> DragResponse {
        let row = self.next_row(self.theme.row_height);
        let vis = visible_label(label);
        if vis.is_empty() {
            self.drag_f32_pill(
                row,
                label,
                None,
                value,
                speed,
                min,
                max,
                decimals,
                unit,
                default_val,
            )
        } else {
            let label_w = (row.width * 0.38).clamp(52.0, 118.0);
            self.draw_text_clipped(
                UiLayer::Panel,
                vis,
                Vec2::new(row.x, row.y + 5.5),
                self.theme.font_size_small,
                self.theme.text_secondary,
                label_w - 4.0,
            );
            let pill = Rect::new(
                row.x + label_w,
                row.y,
                (row.width - label_w).max(40.0),
                row.height,
            );
            self.drag_f32_pill(
                pill,
                label,
                None,
                value,
                speed,
                min,
                max,
                decimals,
                unit,
                default_val,
            )
        }
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn drag_f32_pill(
        &mut self,
        pill: Rect,
        id_label: &str,
        axis_color: Option<Color>,
        value: &mut f32,
        speed: f32,
        min: f32,
        max: f32,
        decimals: usize,
        unit: &str,
        default_val: f32,
    ) -> DragResponse {
        let id = self.id(id_label);
        let hovered = self.hit_test_clipped(pill);
        let mut resp = DragResponse {
            hovered,
            ..DragResponse::default()
        };

        // 1. Inline arithmetic text-edit mode when clicked without dragging:
        if self.focused_text_id == id {
            for &ch in &self.input.typed_chars.clone() {
                if ch.is_ascii_digit()
                    || matches!(
                        ch,
                        '.' | '-' | '+' | '*' | '/' | '(' | ')' | ' ' | 'p' | 'i' | 't' | 'a' | 'u'
                    )
                {
                    self.text_edit_buf.push(ch);
                }
            }
            if self.input.key_backspace {
                self.text_edit_buf.pop();
            }
            let commit = self.input.key_enter || (self.input.lmb_just_pressed && !hovered);
            if commit {
                if let Some(parsed) = eval_math_expr(&self.text_edit_buf) {
                    let clamped = parsed.clamp(min, max);
                    if (clamped - *value).abs() > 1.0e-6 {
                        *value = clamped;
                        resp.changed = true;
                        resp.drag_started = true;
                        resp.drag_released = true;
                    }
                }
                self.focused_text_id = UiId::NONE;
            } else if self.input.key_escape {
                self.focused_text_id = UiId::NONE;
            }

            self.draw_rect(UiLayer::Panel, pill, 4.5, self.theme.bg_widget_active);
            self.draw_rect_stroke(UiLayer::Panel, pill, 4.5, 1.4, self.theme.accent_ember);
            let shown = format!("{}|", self.text_edit_buf);
            self.draw_text_clipped(
                UiLayer::Panel,
                &shown,
                Vec2::new(pill.x + 7.0, pill.y + 5.5),
                11.5,
                Color::WHITE,
                pill.width - 10.0,
            );
            return resp;
        }

        // 2. Right-click or Backspace-on-hover resets immediately to physical default:
        if hovered {
            self.hot_id = id;
            if self.input.rmb_just_pressed
                || (self.input.key_backspace && self.focused_text_id.0 == 0)
            {
                resp.right_clicked = true;
                let reset_v = default_val.clamp(min, max);
                if (reset_v - *value).abs() > 1.0e-6 {
                    *value = reset_v;
                    resp.changed = true;
                    resp.drag_started = true;
                    resp.drag_released = true;
                }
            }
            if self.input.lmb_just_pressed {
                self.active_id = id;
                self.drag_accum_dist_px = 0.0;
                self.drag_did_scrub = false;
            }
        }

        if self.active_id == id {
            let dx = self.input.mouse_delta.x;
            self.drag_accum_dist_px += dx.abs();
            if self.drag_accum_dist_px > 2.5 {
                if !self.drag_did_scrub {
                    self.drag_did_scrub = true;
                    resp.drag_started = true;
                }
                let gear = if self.input.shift { 0.1 } else { 1.0 };
                let mut next = *value + dx * speed * gear;
                if self.input.ctrl {
                    let step = (speed * 10.0).max(0.05);
                    next = (next / step).round() * step;
                }
                next = next.clamp(min, max);
                if (next - *value).abs() > 1.0e-6 {
                    *value = next;
                    resp.changed = true;
                }
            }
            if !self.input.lmb_down {
                if self.drag_did_scrub {
                    resp.drag_released = true;
                } else if hovered {
                    // Pure click -> enter inline math/number editing!
                    self.focused_text_id = id;
                    self.text_edit_buf = format!("{value:.decimals$}");
                }
                self.active_id = UiId::NONE;
            }
        }

        // 3. Draw Blender-style scrubber pill + optional bounded [min..max] fill gauge:
        let active = self.active_id == id;
        let t = self.smooth_hover(id, hovered || active);
        let bg = if active {
            self.theme.bg_widget_active
        } else {
            lerp_color(self.theme.bg_widget, self.theme.bg_widget_hover, t)
        };
        self.draw_rect(UiLayer::Panel, pill, 4.5, bg);

        if min.is_finite() && max.is_finite() && (max - min) > 1.0e-5 && (max - min) <= 10_000.0 {
            let frac = ((*value - min) / (max - min)).clamp(0.0, 1.0);
            if frac > 0.005 {
                let fill_col = with_alpha(
                    axis_color.unwrap_or(self.theme.accent_ember),
                    if active { 0.52 } else { 0.34 },
                );
                self.draw_rect(
                    UiLayer::Panel,
                    Rect::new(
                        pill.x + 1.0,
                        pill.y + 1.0,
                        (pill.width - 2.0) * frac,
                        pill.height - 2.0,
                    ),
                    3.5,
                    fill_col,
                );
            }
        }

        if let Some(ax) = axis_color {
            self.draw_rect(
                UiLayer::Panel,
                Rect::new(pill.x + 2.0, pill.y + 3.0, 3.0, pill.height - 6.0),
                1.5,
                ax,
            );
        }
        self.draw_rect_stroke(
            UiLayer::Panel,
            pill,
            4.5,
            1.0,
            if active {
                axis_color.unwrap_or(self.theme.accent_ember)
            } else {
                self.theme.border_subtle
            },
        );

        let val_str = if unit.is_empty() {
            format!("{value:.decimals$}")
        } else {
            format!("{value:.decimals$} {unit}")
        };
        let tw = Canvas2D::measure_text_width(&val_str, 11.5);
        let tx = pill.x + ((pill.width - tw) * 0.5).max(7.0);
        self.draw_text_clipped(
            UiLayer::Panel,
            &val_str,
            Vec2::new(tx, pill.y + 5.5),
            11.5,
            self.theme.text_primary,
            pill.width - 8.0,
        );
        resp
    }

    /// Connected 3-axis (`X` Red, `Y` Green, `Z` Blue) Blender vector scrubber row.
    pub fn drag_vec3_xyz(
        &mut self,
        label: &str,
        vec: &mut Vec3,
        speed: f32,
        default_val: Vec3,
    ) -> DragResponse {
        self.push_id(label);
        let hdr = self.next_row(16.0);
        self.draw_text_clipped(
            UiLayer::Panel,
            visible_label(label),
            Vec2::new(hdr.x, hdr.y + 1.5),
            11.5,
            self.theme.text_muted,
            hdr.width,
        );
        let row = self.next_row(self.theme.row_height);
        let gap = 3.0_f32;
        let col_w = ((row.width - gap * 2.0) / 3.0).max(28.0);

        let rx = self.drag_f32_pill(
            Rect::new(row.x, row.y, col_w, row.height),
            "##x",
            Some(self.theme.axis_x),
            &mut vec.x,
            speed,
            -100_000.0,
            100_000.0,
            2,
            "",
            default_val.x,
        );
        let ry = self.drag_f32_pill(
            Rect::new(row.x + col_w + gap, row.y, col_w, row.height),
            "##y",
            Some(self.theme.axis_y),
            &mut vec.y,
            speed,
            -100_000.0,
            100_000.0,
            2,
            "",
            default_val.y,
        );
        let rz = self.drag_f32_pill(
            Rect::new(row.x + (col_w + gap) * 2.0, row.y, col_w, row.height),
            "##z",
            Some(self.theme.axis_z),
            &mut vec.z,
            speed,
            -100_000.0,
            100_000.0,
            2,
            "",
            default_val.z,
        );
        self.pop_id();

        DragResponse {
            changed: rx.changed || ry.changed || rz.changed,
            drag_started: rx.drag_started || ry.drag_started || rz.drag_started,
            drag_released: rx.drag_released || ry.drag_released || rz.drag_released,
            hovered: rx.hovered || ry.hovered || rz.hovered,
            right_clicked: rx.right_clicked || ry.right_clicked || rz.right_clicked,
        }
    }

    /// Physical studio swatch palette + RGB `[0..1]` scrubbers.
    pub fn color_picker_rgb(&mut self, label: &str, rgb: &mut [f32; 3]) -> DragResponse {
        const SWATCHES: [[f32; 3]; 7] = [
            [0.88, 0.89, 0.92],
            [0.91, 0.36, 0.16],
            [0.88, 0.68, 0.28],
            [0.24, 0.76, 0.62],
            [0.28, 0.58, 0.96],
            [0.86, 0.24, 0.30],
            [0.22, 0.25, 0.32],
        ];
        self.push_id(label);
        let hdr = self.next_row(18.0);
        self.draw_text_clipped(
            UiLayer::Panel,
            visible_label(label),
            Vec2::new(hdr.x, hdr.y + 2.0),
            11.5,
            self.theme.text_muted,
            hdr.width - 36.0,
        );
        let chip = Rect::new(hdr.x + hdr.width - 30.0, hdr.y + 1.0, 30.0, 15.0);
        self.draw_rect(
            UiLayer::Panel,
            chip,
            3.5,
            Color::new(rgb[0], rgb[1], rgb[2], 1.0),
        );
        self.draw_rect_stroke(UiLayer::Panel, chip, 3.5, 1.0, self.theme.border_strong);

        let sw_row = self.next_row(20.0);
        let gap = 4.0_f32;
        let sw_w = ((sw_row.width - gap * (SWATCHES.len() as f32 - 1.0)) / (SWATCHES.len() as f32))
            .max(12.0);
        let mut sw_clicked = false;
        for (i, &sw) in SWATCHES.iter().enumerate() {
            let sr = Rect::new(sw_row.x + (i as f32) * (sw_w + gap), sw_row.y, sw_w, 18.0);
            let sid = self.id(&format!("##sw_{i}"));
            let hov = self.hit_test_clipped(sr);
            if hov && self.input.lmb_just_pressed {
                *rgb = sw;
                sw_clicked = true;
            }
            self.draw_rect(
                UiLayer::Panel,
                sr,
                3.5,
                Color::new(sw[0], sw[1], sw[2], 1.0),
            );
            if hov {
                self.hot_id = sid;
                self.draw_rect_stroke(UiLayer::Panel, sr, 3.5, 1.5, Color::WHITE);
            }
        }

        let mut v = Vec3::new(rgb[0], rgb[1], rgb[2]);
        let mut resp = self.drag_vec3_xyz("##rgb_bars", &mut v, 0.005, Vec3::splat(0.8));
        rgb[0] = v.x.clamp(0.0, 1.0);
        rgb[1] = v.y.clamp(0.0, 1.0);
        rgb[2] = v.z.clamp(0.0, 1.0);
        if sw_clicked {
            resp.changed = true;
            resp.drag_started = true;
            resp.drag_released = true;
        }
        self.pop_id();
        resp
    }

    /// Single-line filter / rename text box.
    pub fn text_input(&mut self, id_salt: &str, placeholder: &str, buf: &mut String) -> bool {
        let id = self.id(id_salt);
        let r = self.next_row(self.theme.row_height);
        let hovered = self.hit_test_clipped(r);
        if hovered {
            self.hot_id = id;
            if self.input.lmb_just_pressed {
                self.focused_text_id = id;
            }
        } else if self.input.lmb_just_pressed && self.focused_text_id == id {
            self.focused_text_id = UiId::NONE;
        }

        let focused = self.focused_text_id == id;
        let mut changed = false;
        if focused {
            for &ch in &self.input.typed_chars.clone() {
                buf.push(ch);
                changed = true;
            }
            if self.input.key_backspace && buf.pop().is_some() {
                changed = true;
            }
            if self.input.key_escape || self.input.key_enter {
                self.focused_text_id = UiId::NONE;
            }
        }

        self.draw_rect(
            UiLayer::Panel,
            r,
            4.5,
            if focused {
                self.theme.bg_widget_active
            } else {
                self.theme.bg_widget
            },
        );
        self.draw_rect_stroke(
            UiLayer::Panel,
            r,
            4.5,
            if focused { 1.3 } else { 1.0 },
            if focused {
                self.theme.accent_ember
            } else {
                self.theme.border_subtle
            },
        );

        let (text, col) = if buf.is_empty() && !focused {
            (placeholder.to_string(), self.theme.text_muted)
        } else if focused {
            (format!("{buf}|"), self.theme.text_primary)
        } else {
            (buf.clone(), self.theme.text_primary)
        };
        self.draw_text_clipped(
            UiLayer::Panel,
            &text,
            Vec2::new(r.x + 8.0, r.y + 5.5),
            11.5,
            col,
            r.width - 14.0,
        );
        changed
    }

    /// Outliner / hierarchy row with color-coded role dot and right-aligned kind badge.
    pub fn selectable_row(
        &mut self,
        id_salt: &str,
        badge_color: Color,
        title: &str,
        right_tag: &str,
        selected: bool,
    ) -> bool {
        let id = self.id(id_salt);
        let r = self.next_row(22.0);
        let hovered = self.hit_test_clipped(r);
        let clicked = hovered && self.input.lmb_just_pressed;
        if hovered {
            self.hot_id = id;
        }
        let t = self.smooth_hover(id, hovered);
        if selected || t > 0.02 {
            let fill = if selected {
                with_alpha(self.theme.accent_ember, 0.30)
            } else {
                with_alpha(self.theme.bg_widget_hover, t * 0.70)
            };
            self.draw_rect(UiLayer::Panel, r, 4.0, fill);
            if selected {
                self.draw_rect_stroke(UiLayer::Panel, r, 4.0, 1.0, self.theme.accent_ember);
            }
        }
        self.draw_circle(
            UiLayer::Panel,
            Vec2::new(r.x + 9.0, r.y + 11.0),
            3.5,
            badge_color,
        );
        let tag_w = Canvas2D::measure_text_width(right_tag, 10.5) + 8.0;
        self.draw_text_clipped(
            UiLayer::Panel,
            title,
            Vec2::new(r.x + 18.0, r.y + 4.5),
            12.0,
            if selected {
                Color::WHITE
            } else {
                self.theme.text_primary
            },
            (r.width - 22.0 - tag_w).max(24.0),
        );
        if !right_tag.is_empty() && r.width > tag_w + 48.0 {
            self.draw_text_clipped(
                UiLayer::Panel,
                right_tag,
                Vec2::new(r.x + r.width - tag_w, r.y + 5.5),
                10.5,
                self.theme.text_muted,
                tag_w,
            );
        }
        clicked
    }

    fn hit_test_clipped(&self, rect: Rect) -> bool {
        if self.overlay_blocking {
            return false;
        }
        let p = self.input.cursor_px;
        rect_contains(rect, p) && rect_contains(self.current_clip(), p)
    }

    // -------------------------------------------------------------------------
    // Fitts's Law Overlays: `Shift+A` Radial Pie Menu, `F3` Palette & Status Bar
    // -------------------------------------------------------------------------

    /// Kurtenbach & Buxton (`1993`) Radial Marking Menu centered at `center` (`usize::MAX` = cancelled).
    #[allow(clippy::too_many_lines)]
    pub fn pie_menu(
        &mut self,
        center: Vec2,
        title: &str,
        slices: &[PieSlice<'_>],
    ) -> Option<usize> {
        if slices.is_empty() {
            return Some(usize::MAX);
        }
        self.set_overlay_blocking(true);
        if self.input.key_escape || self.input.rmb_just_pressed {
            return Some(usize::MAX);
        }

        let delta = self.input.cursor_px - center;
        let dist = delta.length();
        let n = slices.len();
        let hovered_slice = if dist >= 24.0 {
            let ang = delta.y.atan2(delta.x).rem_euclid(TAU);
            let step = TAU / (n as f32);
            Some((((ang + step * 0.5) % TAU) / step) as usize % n)
        } else {
            None
        };

        let ring_r = 108.0_f32;
        self.layers[UiLayer::Overlay as usize].circle(center, 30.0, Color::rgba8(20, 23, 30, 245));
        self.layers[UiLayer::Overlay as usize].circle_stroke(
            center,
            30.0,
            1.5,
            self.theme.accent_ember,
        );
        let tw = Canvas2D::measure_text_width(title, 11.0);
        self.layers[UiLayer::Overlay as usize].text(
            title,
            Vec2::new(center.x - tw * 0.5, center.y - 5.5),
            11.0,
            self.theme.text_secondary,
        );

        for (i, s) in slices.iter().enumerate() {
            let ang = (i as f32 / n as f32) * TAU;
            let (sn, cs) = ang.sin_cos();
            let card_c = center + Vec2::new(cs * ring_r, sn * ring_r);
            let pill = Rect::new(card_c.x - 62.0, card_c.y - 16.0, 124.0, 32.0);
            let is_sel = hovered_slice == Some(i);

            if is_sel {
                self.layers[UiLayer::Overlay as usize].line(
                    center + Vec2::new(cs * 30.0, sn * 30.0),
                    card_c,
                    2.2,
                    s.accent,
                );
            }
            let bg = if is_sel {
                lerp_color(Color::rgba8(32, 36, 46, 252), s.accent, 0.65)
            } else {
                Color::rgba8(26, 30, 38, 244)
            };
            self.layers[UiLayer::Overlay as usize].rounded_rect(pill, 6.0, bg);
            self.layers[UiLayer::Overlay as usize].rounded_rect_stroke(
                pill,
                6.0,
                if is_sel { 1.6 } else { 1.0 },
                if is_sel {
                    s.accent
                } else {
                    self.theme.border_strong
                },
            );
            self.layers[UiLayer::Overlay as usize].text(
                s.label,
                Vec2::new(pill.x + 9.0, pill.y + 9.5),
                12.0,
                Color::WHITE,
            );
            if !s.shortcut.is_empty() {
                let kw = Canvas2D::measure_text_width(s.shortcut, 10.5);
                self.layers[UiLayer::Overlay as usize].text(
                    s.shortcut,
                    Vec2::new(pill.x + pill.width - kw - 8.0, pill.y + 10.5),
                    10.5,
                    self.theme.accent_gold,
                );
            }
        }

        if self.input.lmb_just_pressed {
            return Some(hovered_slice.unwrap_or(usize::MAX));
        }
        None
    }

    /// `F3` / `Ctrl+K` Fuzzy Command Palette with inline shortcut scaffolding (`TOOL-009`).
    #[allow(clippy::too_many_lines)]
    pub fn command_palette(
        &mut self,
        open: &mut bool,
        query: &mut String,
        sel_idx: &mut usize,
        entries: &[CommandPaletteEntry<'_>],
    ) -> Option<usize> {
        if !*open {
            return None;
        }
        self.set_overlay_blocking(true);
        if self.input.key_escape {
            *open = false;
            return None;
        }

        for &ch in &self.input.typed_chars.clone() {
            query.push(ch);
            *sel_idx = 0;
        }
        if self.input.key_backspace && query.pop().is_some() {
            *sel_idx = 0;
        }

        let q_low = query.trim().to_ascii_lowercase();
        let filtered: Vec<&CommandPaletteEntry<'_>> = entries
            .iter()
            .filter(|e| {
                q_low.is_empty()
                    || e.title.to_ascii_lowercase().contains(&q_low)
                    || e.category.to_ascii_lowercase().contains(&q_low)
            })
            .take(9)
            .collect();

        if !filtered.is_empty() {
            if self.input.key_down {
                *sel_idx = (*sel_idx + 1) % filtered.len();
            }
            if self.input.key_up {
                *sel_idx = (*sel_idx + filtered.len() - 1) % filtered.len();
            }
            *sel_idx = (*sel_idx).min(filtered.len() - 1);
            if self.input.key_enter {
                let picked = filtered[*sel_idx].id;
                *open = false;
                return Some(picked);
            }
        }

        let sw = self.input.screen_size.x;
        let box_w = 500.0_f32.min(sw - 32.0);
        let row_h = 28.0_f32;
        let box_h = 52.0 + (filtered.len().max(1) as f32) * row_h;
        let card = Rect::new((sw - box_w) * 0.5, 68.0, box_w, box_h);

        self.layers[UiLayer::Overlay as usize].rounded_rect(
            card,
            8.0,
            Color::rgba8(22, 25, 32, 250),
        );
        self.layers[UiLayer::Overlay as usize].rounded_rect_stroke(
            card,
            8.0,
            1.4,
            self.theme.accent_ember,
        );

        let search_r = Rect::new(card.x + 10.0, card.y + 10.0, card.width - 20.0, 30.0);
        self.layers[UiLayer::Overlay as usize].rounded_rect(
            search_r,
            5.0,
            self.theme.bg_widget_active,
        );
        let prompt = if query.is_empty() {
            "Search commands & operators (type to filter, Enter to run)...".to_string()
        } else {
            format!("> {query}|")
        };
        self.layers[UiLayer::Overlay as usize].text(
            prompt,
            Vec2::new(search_r.x + 10.0, search_r.y + 8.0),
            12.5,
            if query.is_empty() {
                self.theme.text_muted
            } else {
                Color::WHITE
            },
        );

        let mut clicked_cmd = None;
        for (idx, item) in filtered.iter().enumerate() {
            let rr = Rect::new(
                card.x + 10.0,
                card.y + 46.0 + (idx as f32) * row_h,
                card.width - 20.0,
                row_h - 2.0,
            );
            let hov = rect_contains(rr, self.input.cursor_px);
            if hov {
                *sel_idx = idx;
                if self.input.lmb_just_pressed {
                    clicked_cmd = Some(item.id);
                }
            }
            if idx == *sel_idx {
                self.layers[UiLayer::Overlay as usize].rounded_rect(
                    rr,
                    4.5,
                    with_alpha(self.theme.accent_ember, 0.34),
                );
            }
            let full = format!("[{}]  {}", item.category, item.title);
            self.layers[UiLayer::Overlay as usize].text(
                full,
                Vec2::new(rr.x + 10.0, rr.y + 6.5),
                12.0,
                Color::WHITE,
            );
            if !item.shortcut.is_empty() {
                let kw = Canvas2D::measure_text_width(item.shortcut, 11.0);
                self.layers[UiLayer::Overlay as usize].text(
                    item.shortcut,
                    Vec2::new(rr.x + rr.width - kw - 10.0, rr.y + 7.0),
                    11.0,
                    self.theme.accent_gold,
                );
            }
        }

        if self.input.lmb_just_pressed && !rect_contains(card, self.input.cursor_px) {
            *open = false;
        }
        if let Some(id) = clicked_cmd {
            *open = false;
            return Some(id);
        }
        None
    }

    /// Blender-inspired dynamic bottom status bar displaying live mouse/key affordances.
    pub fn status_bar(&mut self, rect: Rect, hints: &[StatusHint<'_>], right_telemetry: &str) {
        self.draw_rect(UiLayer::Panel, rect, 0.0, Color::rgba8(18, 20, 26, 254));
        self.draw_line(
            UiLayer::Panel,
            Vec2::new(rect.x, rect.y),
            Vec2::new(rect.x + rect.width, rect.y),
            1.0,
            self.theme.border_subtle,
        );

        let right_w = Canvas2D::measure_text_width(right_telemetry, 11.0) + 20.0;
        let max_x = (rect.x + rect.width - right_w).max(rect.x + 60.0);
        let mut cx = rect.x + 10.0;

        for h in hints {
            let kw = Canvas2D::measure_text_width(h.key, 10.5) + 10.0;
            let aw = Canvas2D::measure_text_width(h.action, 11.0);
            if cx + kw + aw + 18.0 > max_x {
                break;
            }
            let badge = Rect::new(cx, rect.y + 4.0, kw, rect.height - 8.0);
            self.draw_rect(UiLayer::Panel, badge, 3.5, self.theme.bg_widget);
            self.draw_rect_stroke(UiLayer::Panel, badge, 3.5, 1.0, self.theme.border_strong);
            self.draw_text_clipped(
                UiLayer::Panel,
                h.key,
                Vec2::new(cx + 5.0, rect.y + 6.5),
                10.5,
                self.theme.accent_gold,
                kw,
            );
            cx += kw + 5.0;
            self.draw_text_clipped(
                UiLayer::Panel,
                h.action,
                Vec2::new(cx, rect.y + 6.5),
                11.0,
                self.theme.text_secondary,
                aw + 4.0,
            );
            cx += aw + 14.0;
        }

        if !right_telemetry.is_empty() {
            self.draw_text_clipped(
                UiLayer::Panel,
                right_telemetry,
                Vec2::new(rect.x + rect.width - right_w + 8.0, rect.y + 6.5),
                11.0,
                self.theme.text_muted,
                right_w,
            );
        }
    }
}
