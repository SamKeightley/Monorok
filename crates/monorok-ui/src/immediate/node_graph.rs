//! Visual Bezier Node-Graph Canvas Widget (`ImmediateUi::node_canvas`) for Shader, Weather &
//! Gameplay Logic Authoring (`UI-002`, `TOOL-009`).

use monorok_2d::Canvas2D;
use monorok_core::{Color, Rect, Vec2};

use super::{lerp_color, rect_contains, with_alpha, ImmediateUi, UiId, UiLayer};

/// Single typed input or output socket on a [`GraphNode`].
#[derive(Clone, Debug, PartialEq)]
pub struct GraphPin {
    pub label: String,
    pub color: Color,
}

/// Draggable visual node card inside [`ImmediateUi::node_canvas`].
#[derive(Clone, Debug, PartialEq)]
pub struct GraphNode {
    pub id: u32,
    pub title: String,
    pub accent: Color,
    /// Canvas-space top-left position (before `NodeCanvasState::pan_px`).
    pub pos: Vec2,
    pub width: f32,
    pub inputs: Vec<GraphPin>,
    pub outputs: Vec<GraphPin>,
    pub preview_value: String,
}

/// Directed Bezier wire connecting `(from_node, from_output_pin)` -> `(to_node, to_input_pin)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GraphLink {
    pub from_node: u32,
    pub from_pin: usize,
    pub to_node: u32,
    pub to_pin: usize,
}

/// Persistent pan, node-drag, and live wire-drag state for [`ImmediateUi::node_canvas`].
#[derive(Clone, Debug, Default)]
pub struct NodeCanvasState {
    pub pan_px: Vec2,
    pub selected_node: Option<u32>,
    dragging_node: Option<(u32, Vec2)>,
    dragging_wire_from: Option<(u32, usize, Color)>,
}

/// Frame interaction summary returned by [`ImmediateUi::node_canvas`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NodeCanvasResponse {
    pub links_changed: bool,
    pub node_moved: bool,
    pub selected_node: Option<u32>,
}

impl GraphNode {
    #[must_use]
    pub fn height(&self) -> f32 {
        let rows = self.inputs.len().max(self.outputs.len()).max(1);
        let extra = if self.preview_value.is_empty() {
            0.0
        } else {
            18.0
        };
        30.0 + (rows as f32) * 20.0 + extra + 6.0
    }

    #[must_use]
    pub fn input_pin_pos(&self, pan: Vec2, origin: Vec2, pin_idx: usize) -> Vec2 {
        Vec2::new(
            origin.x + pan.x + self.pos.x,
            origin.y + pan.y + self.pos.y + 38.0 + (pin_idx as f32) * 20.0,
        )
    }

    #[must_use]
    pub fn output_pin_pos(&self, pan: Vec2, origin: Vec2, pin_idx: usize) -> Vec2 {
        Vec2::new(
            origin.x + pan.x + self.pos.x + self.width,
            origin.y + pan.y + self.pos.y + 38.0 + (pin_idx as f32) * 20.0,
        )
    }
}

impl ImmediateUi {
    /// Draws an anti-aliased cubic Bezier curve `B(t)` (`16` adaptive segments) clipped to `current_clip()`.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_cubic_bezier(
        &mut self,
        layer: UiLayer,
        p0: Vec2,
        c0: Vec2,
        c1: Vec2,
        p1: Vec2,
        thickness: f32,
        color: Color,
    ) {
        let steps = 16usize;
        let mut prev = p0;
        for s in 1..=steps {
            let t = (s as f32) / (steps as f32);
            let u = 1.0 - t;
            let pt = p0 * (u * u * u)
                + c0 * (3.0 * u * u * t)
                + c1 * (3.0 * u * t * t)
                + p1 * (t * t * t);
            self.draw_line(layer, prev, pt, thickness, color);
            prev = pt;
        }
    }

    /// Interactive node-graph editor canvas with MMB/RMB panning, draggable node headers,
    /// cubic Bezier noodles, LMB output->input wire linking, and RMB input-pin unlinking.
    #[allow(clippy::too_many_lines)]
    pub fn node_canvas(
        &mut self,
        rect: Rect,
        id_salt: &str,
        nodes: &mut [GraphNode],
        links: &mut Vec<GraphLink>,
        state: &mut NodeCanvasState,
    ) -> NodeCanvasResponse {
        self.push_id(id_salt);
        let canvas_id = self.id("##node_canvas_bg");
        self.register_panel_hit_rect(rect);
        self.push_clip(rect);

        let mut resp = NodeCanvasResponse {
            selected_node: state.selected_node,
            ..NodeCanvasResponse::default()
        };

        // 1. Dark graph backdrop + 24 px Blueprint grid lines:
        self.draw_rect(UiLayer::Panel, rect, 4.0, Color::rgba8(18, 20, 26, 252));
        let step = 24.0_f32;
        let ox = state.pan_px.x.rem_euclid(step);
        let oy = state.pan_px.y.rem_euclid(step);
        let grid_col = Color::rgba8(42, 47, 58, 130);
        let mut gx = rect.x + ox;
        while gx < rect.x + rect.width {
            self.draw_line(
                UiLayer::Panel,
                Vec2::new(gx, rect.y),
                Vec2::new(gx, rect.y + rect.height),
                1.0,
                grid_col,
            );
            gx += step;
        }
        let mut gy = rect.y + oy;
        while gy < rect.y + rect.height {
            self.draw_line(
                UiLayer::Panel,
                Vec2::new(rect.x, gy),
                Vec2::new(rect.x + rect.width, gy),
                1.0,
                grid_col,
            );
            gy += step;
        }

        let origin = Vec2::new(rect.x, rect.y);
        let cursor = self.input.cursor_px;
        let in_canvas = !self.overlay_blocking && rect_contains(rect, cursor);

        // MMB or Alt+LMB pans the node graph smoothly:
        if in_canvas && (self.input.mmb_down || (self.input.alt && self.input.lmb_down)) {
            state.pan_px += self.input.mouse_delta;
            self.active_id = canvas_id;
        } else if self.active_id == canvas_id && !self.input.mmb_down && !self.input.lmb_down {
            self.active_id = UiId::NONE;
        }

        // 2. Pin socket hit-testing before node header drag so socket wiring always wins:
        let mut hovered_in_pin: Option<(u32, usize)> = None;
        let mut hovered_out_pin: Option<(u32, usize, Color)> = None;
        if in_canvas {
            for node in nodes.iter() {
                for (pi, _) in node.inputs.iter().enumerate() {
                    let p = node.input_pin_pos(state.pan_px, origin, pi);
                    if (cursor - p).length() <= 8.5 {
                        hovered_in_pin = Some((node.id, pi));
                    }
                }
                for (pi, pin) in node.outputs.iter().enumerate() {
                    let p = node.output_pin_pos(state.pan_px, origin, pi);
                    if (cursor - p).length() <= 8.5 {
                        hovered_out_pin = Some((node.id, pi, pin.color));
                    }
                }
            }
        }

        if let Some((nid, pid, col)) = hovered_out_pin {
            if self.input.lmb_just_pressed {
                state.dragging_wire_from = Some((nid, pid, col));
                self.active_id = self.id("##wire_drag");
            }
        }
        if let Some((in_nid, in_pid)) = hovered_in_pin {
            if self.input.rmb_just_pressed {
                let before = links.len();
                links.retain(|l| !(l.to_node == in_nid && l.to_pin == in_pid));
                if links.len() != before {
                    resp.links_changed = true;
                }
            }
        }

        // 3. Draw existing cubic Bezier links:
        for link in links.iter() {
            let from_pt = nodes.iter().find(|n| n.id == link.from_node).map(|n| {
                (
                    n.output_pin_pos(state.pan_px, origin, link.from_pin),
                    n.outputs
                        .get(link.from_pin)
                        .map_or(self.theme.accent_ember, |p| p.color),
                )
            });
            let to_pt = nodes
                .iter()
                .find(|n| n.id == link.to_node)
                .map(|n| n.input_pin_pos(state.pan_px, origin, link.to_pin));
            if let (Some((p0, col)), Some(p1)) = (from_pt, to_pt) {
                let tang = ((p1.x - p0.x).abs() * 0.5).clamp(32.0, 140.0);
                self.draw_cubic_bezier(
                    UiLayer::Panel,
                    p0,
                    Vec2::new(p0.x + tang, p0.y),
                    Vec2::new(p1.x - tang, p1.y),
                    p1,
                    2.4,
                    col,
                );
            }
        }

        // 4. Node card rendering + header dragging:
        if state.dragging_wire_from.is_none() && in_canvas && self.input.lmb_just_pressed {
            for node in nodes.iter().rev() {
                let nr = Rect::new(
                    origin.x + state.pan_px.x + node.pos.x,
                    origin.y + state.pan_px.y + node.pos.y,
                    node.width,
                    node.height(),
                );
                if rect_contains(nr, cursor) {
                    state.selected_node = Some(node.id);
                    resp.selected_node = Some(node.id);
                    state.dragging_node = Some((node.id, cursor - node.pos));
                    self.active_id = self.id(&format!("##drag_node_{}", node.id));
                    break;
                }
            }
        }

        if let Some((drag_id, grab_off)) = state.dragging_node {
            if self.input.lmb_down {
                if let Some(n) = nodes.iter_mut().find(|n| n.id == drag_id) {
                    let target = cursor - grab_off;
                    if (target - n.pos).length_sq() > 0.25 {
                        n.pos = target;
                        resp.node_moved = true;
                    }
                }
            } else {
                state.dragging_node = None;
                self.active_id = UiId::NONE;
            }
        }

        for node in nodes.iter() {
            let h = node.height();
            let nr = Rect::new(
                origin.x + state.pan_px.x + node.pos.x,
                origin.y + state.pan_px.y + node.pos.y,
                node.width,
                h,
            );
            let is_sel = state.selected_node == Some(node.id);
            self.draw_rect(UiLayer::Panel, nr, 6.0, Color::rgba8(32, 36, 46, 245));
            let hdr = Rect::new(nr.x, nr.y, nr.width, 24.0);
            self.draw_rect(
                UiLayer::Panel,
                hdr,
                6.0,
                lerp_color(self.theme.bg_header, node.accent, 0.45),
            );
            self.draw_rect_stroke(
                UiLayer::Panel,
                nr,
                6.0,
                if is_sel { 1.8 } else { 1.0 },
                if is_sel {
                    self.theme.accent_gold
                } else {
                    self.theme.border_strong
                },
            );
            self.draw_text_clipped(
                UiLayer::Panel,
                &node.title,
                Vec2::new(nr.x + 8.0, nr.y + 5.5),
                11.5,
                Color::WHITE,
                nr.width - 14.0,
            );

            for (pi, pin) in node.inputs.iter().enumerate() {
                let p = node.input_pin_pos(state.pan_px, origin, pi);
                let hot = hovered_in_pin == Some((node.id, pi));
                self.draw_circle(UiLayer::Panel, p, if hot { 6.2 } else { 4.8 }, pin.color);
                self.draw_text_clipped(
                    UiLayer::Panel,
                    &pin.label,
                    Vec2::new(p.x + 9.0, p.y - 6.0),
                    11.0,
                    self.theme.text_secondary,
                    node.width * 0.52,
                );
            }
            for (pi, pin) in node.outputs.iter().enumerate() {
                let p = node.output_pin_pos(state.pan_px, origin, pi);
                let hot = hovered_out_pin.is_some_and(|(id, idx, _)| id == node.id && idx == pi);
                self.draw_circle(UiLayer::Panel, p, if hot { 6.2 } else { 4.8 }, pin.color);
                let tw = Canvas2D::measure_text_width(&pin.label, 11.0);
                self.draw_text_clipped(
                    UiLayer::Panel,
                    &pin.label,
                    Vec2::new(p.x - tw - 9.0, p.y - 6.0),
                    11.0,
                    self.theme.text_secondary,
                    node.width * 0.52,
                );
            }
            if !node.preview_value.is_empty() {
                self.draw_text_clipped(
                    UiLayer::Panel,
                    &node.preview_value,
                    Vec2::new(nr.x + 8.0, nr.y + h - 18.0),
                    10.5,
                    with_alpha(self.theme.accent_teal, 0.95),
                    nr.width - 14.0,
                );
            }
        }

        // 5. Live in-flight wire drag preview + socket drop connection:
        if let Some((from_nid, from_pid, col)) = state.dragging_wire_from {
            if let Some(src_node) = nodes.iter().find(|n| n.id == from_nid) {
                let p0 = src_node.output_pin_pos(state.pan_px, origin, from_pid);
                let p1 = cursor;
                let tang = ((p1.x - p0.x).abs() * 0.5).clamp(24.0, 120.0);
                self.draw_cubic_bezier(
                    UiLayer::Panel,
                    p0,
                    Vec2::new(p0.x + tang, p0.y),
                    Vec2::new(p1.x - tang, p1.y),
                    p1,
                    2.2,
                    with_alpha(col, 0.9),
                );
            }
            if !self.input.lmb_down {
                if let Some((to_nid, to_pid)) = hovered_in_pin {
                    if to_nid != from_nid {
                        links.retain(|l| !(l.to_node == to_nid && l.to_pin == to_pid));
                        links.push(GraphLink {
                            from_node: from_nid,
                            from_pin: from_pid,
                            to_node: to_nid,
                            to_pin: to_pid,
                        });
                        resp.links_changed = true;
                    }
                }
                state.dragging_wire_from = None;
                self.active_id = UiId::NONE;
            }
        }

        self.draw_rect_stroke(UiLayer::Panel, rect, 4.0, 1.0, self.theme.border_subtle);
        self.pop_clip();
        self.pop_id();
        resp
    }
}
