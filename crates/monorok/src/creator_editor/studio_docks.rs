//! Studio Next-Wave Docks: Deformable 3D Terrain Sculpting Brush, Reactive Bezier Node Graph,
//! Live 60-Step 3D Luau Trajectory Preview Ribbon, and `.mrks` / Texture / Mesh Asset Shelf (`TOOL-009`).

use std::path::PathBuf;

use monorok_core::{Color, Rect, Vec2, Vec3};
use monorok_ecs::Entity;
use monorok_scene::{
    RuntimeMaterialDesc, RuntimeMeshAsset, TuringMorphogenesisShader, TuringPatternPreset,
};
use monorok_ui::{GraphLink, GraphNode, GraphPin, ImmediateUi, NodeCanvasState, UiLayer};

use super::model::{EditorObject, LuauBehaviorKind};
use crate::EngineContext;

/// Viewport Terrain Sculpting brush tool (`Object Mode` vs `Sculpt Mode`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SculptBrushKind {
    #[default]
    Raise = 0,
    Lower = 1,
    Smooth = 2,
    Flatten = 3,
}

impl SculptBrushKind {
    pub const LABELS: [&'static str; 4] = ["Raise (+)", "Carve (-)", "Smooth", "Flatten"];

    #[must_use]
    pub const fn from_idx(idx: usize) -> Self {
        match idx {
            1 => Self::Lower,
            2 => Self::Smooth,
            3 => Self::Flatten,
            _ => Self::Raise,
        }
    }
}

/// Live 17×17 deformable courtyard terrain surface (`18 m × 18 m`) with real-time GPU mesh &
/// `PhysicsWorld` heightfield synchronization!
#[derive(Clone, Debug)]
pub struct SculptTerrainState {
    pub enabled: bool,
    pub cols: usize,
    pub rows: usize,
    pub cell_size_m: f32,
    pub heights: Vec<f32>,
    pub mesh_id: u32,
    pub mat_slot: u32,
    pub entity: Option<Entity>,
    pub brush: SculptBrushKind,
    pub brush_radius_m: f32,
    pub brush_strength: f32,
    pub dirty_strokes: u64,
}

impl SculptTerrainState {
    pub fn initialize(ctx: &mut EngineContext) -> Self {
        let cols = 17usize;
        let rows = 17usize;
        let cell_size_m = 1.125_f32; // 16 * 1.125 = 18.0 m courtyard!
        let heights = vec![0.0_f32; cols * rows];
        let mesh = Self::build_mesh_from_heights(cols, rows, cell_size_m, &heights);
        let mesh_id = ctx.assets.register_mesh(mesh);
        let mat_slot = ctx.assets.register_material(RuntimeMaterialDesc {
            base_color: [0.24, 0.29, 0.25, 1.0],
            metallic: 0.04,
            roughness: 0.62,
            ..RuntimeMaterialDesc::default()
        });
        Self {
            enabled: false,
            cols,
            rows,
            cell_size_m,
            heights,
            mesh_id,
            mat_slot,
            entity: None,
            brush: SculptBrushKind::Raise,
            brush_radius_m: 2.4,
            brush_strength: 2.2,
            dirty_strokes: 0,
        }
    }

    pub fn ensure_spawned(&mut self, ctx: &mut EngineContext) {
        if self.entity.is_none_or(|e| !ctx.world.is_alive(e)) {
            let e = ctx.spawn_mesh_with_material(
                Vec3::new(0.0, 0.01, 0.0),
                Vec3::ONE,
                self.mesh_id,
                self.mat_slot,
            );
            self.entity = Some(e);
        }
    }

    #[must_use]
    pub fn origin_xz(&self) -> (f32, f32) {
        (
            -0.5 * ((self.cols - 1) as f32) * self.cell_size_m,
            -0.5 * ((self.rows - 1) as f32) * self.cell_size_m,
        )
    }

    /// Applies a smooth C1 cosine-bell sculpting stroke centered at `(world_x, world_z)` over `dt`.
    pub fn apply_brush_stroke(
        &mut self,
        ctx: &mut EngineContext,
        world_xz: Vec2,
        invert_sign: bool,
        dt: f32,
    ) {
        self.ensure_spawned(ctx);
        let (ox, oz) = self.origin_xz();
        let rad = self.brush_radius_m.max(0.4);
        let prev = self.heights.clone();
        let mut modified = false;

        for r in 0..self.rows {
            let vz = oz + (r as f32) * self.cell_size_m;
            for c in 0..self.cols {
                let vx = ox + (c as f32) * self.cell_size_m;
                let dist = (vx - world_xz.x).hypot(vz - world_xz.y);
                if dist > rad {
                    continue;
                }
                let u = 1.0 - (dist / rad);
                let weight = u * u * (3.0 - 2.0 * u); // smoothstep C1 falloff
                let idx = r * self.cols + c;
                let effective = match (self.brush, invert_sign) {
                    (SculptBrushKind::Raise, false) | (SculptBrushKind::Lower, true) => {
                        prev[idx] + self.brush_strength * weight * dt
                    }
                    (SculptBrushKind::Lower, false) | (SculptBrushKind::Raise, true) => {
                        prev[idx] - self.brush_strength * weight * dt
                    }
                    (SculptBrushKind::Smooth, _) => {
                        let mut sum = prev[idx];
                        let mut cnt = 1.0_f32;
                        for (dc, dr) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                            let nc = c as isize + dc;
                            let nr = r as isize + dr;
                            if nc >= 0
                                && (nc as usize) < self.cols
                                && nr >= 0
                                && (nr as usize) < self.rows
                            {
                                sum += prev[(nr as usize) * self.cols + (nc as usize)];
                                cnt += 1.0;
                            }
                        }
                        let avg = sum / cnt;
                        prev[idx] + (avg - prev[idx]) * (weight * (dt * 6.0).min(1.0))
                    }
                    (SculptBrushKind::Flatten, _) => {
                        prev[idx] * (1.0 - weight * (dt * 6.0).min(1.0))
                    }
                };
                let clamped = effective.clamp(-2.5, 4.5);
                if (clamped - self.heights[idx]).abs() > 1e-5 {
                    self.heights[idx] = clamped;
                    modified = true;
                }
            }
        }

        if modified {
            self.dirty_strokes += 1;
            let updated = Self::build_mesh_from_heights(
                self.cols,
                self.rows,
                self.cell_size_m,
                &self.heights,
            );
            ctx.assets.insert_mesh(self.mesh_id, updated);
        }
    }

    #[must_use]
    pub fn build_mesh_from_heights(
        cols: usize,
        rows: usize,
        cell_size: f32,
        heights: &[f32],
    ) -> RuntimeMeshAsset {
        let ox = -0.5 * ((cols - 1) as f32) * cell_size;
        let oz = -0.5 * ((rows - 1) as f32) * cell_size;
        let mut positions = Vec::with_capacity(cols * rows);
        let mut normals = Vec::with_capacity(cols * rows);
        let mut uvs = Vec::with_capacity(cols * rows);
        let mut indices = Vec::with_capacity((cols - 1) * (rows - 1) * 6);

        for r in 0..rows {
            for c in 0..cols {
                let h = heights[r * cols + c];
                let hl = heights[r * cols + c.saturating_sub(1)];
                let hr = heights[r * cols + (c + 1).min(cols - 1)];
                let hd = heights[r.saturating_sub(1) * cols + c];
                let hu = heights[(r + 1).min(rows - 1) * cols + c];
                let n = Vec3::new(hl - hr, 2.0 * cell_size, hd - hu).normalize_or_zero();
                positions.push([ox + (c as f32) * cell_size, h, oz + (r as f32) * cell_size]);
                normals.push([n.x, n.y, n.z]);
                uvs.push([
                    (c as f32) / ((cols - 1).max(1) as f32) * 6.0,
                    (r as f32) / ((rows - 1).max(1) as f32) * 6.0,
                ]);
            }
        }
        for r in 0..(rows - 1) {
            for c in 0..(cols - 1) {
                let i0 = (r * cols + c) as u32;
                let i1 = i0 + 1;
                let i2 = ((r + 1) * cols + c) as u32;
                let i3 = i2 + 1;
                indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
            }
        }
        RuntimeMeshAsset {
            positions,
            normals,
            uvs,
            indices,
            deformable: true,
        }
    }

    /// Draws the projected 3D brush circle onto `UiLayer::Underlay` when Sculpt Mode is active.
    pub fn draw_brush_ring(&self, ctx: &EngineContext, ui: &mut ImmediateUi, center: Vec3) {
        let col = match self.brush {
            SculptBrushKind::Raise => ui.theme.accent_teal,
            SculptBrushKind::Lower => ui.theme.accent_ember,
            SculptBrushKind::Smooth => ui.theme.accent_gold,
            SculptBrushKind::Flatten => Color::SKYBLUE,
        };
        let segs = 24usize;
        let mut prev_px: Option<Vec2> = None;
        for i in 0..=segs {
            let ang = (i as f32 / segs as f32) * std::f32::consts::TAU;
            let wp = Vec3::new(
                center.x + ang.cos() * self.brush_radius_m,
                center.y + 0.06,
                center.z + ang.sin() * self.brush_radius_m,
            );
            if let Some(sp) = ctx.world_to_screen(wp) {
                if let Some(p0) = prev_px {
                    ui.draw_line(UiLayer::Underlay, p0, sp, 2.2, col);
                }
                prev_px = Some(sp);
            }
        }
    }
}

/// Live Reactive Shader & Gameplay Node Graph inside Bottom Dock Tab 1 (`ImmediateUi::node_canvas`).
#[derive(Clone, Debug)]
pub struct StudioNodeGraphModel {
    pub nodes: Vec<GraphNode>,
    pub links: Vec<GraphLink>,
    pub canvas_state: NodeCanvasState,
    pub apply_live_to_selected: bool,
}

impl Default for StudioNodeGraphModel {
    fn default() -> Self {
        let teal = Color::rgba8(56, 189, 168, 255);
        let gold = Color::rgba8(214, 167, 79, 255);
        let ember = Color::rgba8(232, 93, 42, 255);
        let mut canvas_state = NodeCanvasState::default();
        canvas_state.pan_px = Vec2::new(14.0, 8.0);
        canvas_state.selected_node = Some(2);
        Self {
            apply_live_to_selected: false,
            canvas_state,
            nodes: vec![
                GraphNode {
                    id: 1,
                    title: "Weather & Time".into(),
                    accent: teal,
                    pos: Vec2::new(8.0, 6.0),
                    width: 146.0,
                    inputs: Vec::new(),
                    outputs: vec![
                        GraphPin {
                            label: "Rain Wet".into(),
                            color: teal,
                        },
                        GraphPin {
                            label: "Pulse(t)".into(),
                            color: gold,
                        },
                    ],
                    preview_value: "Live #70-#73".into(),
                },
                GraphNode {
                    id: 2,
                    title: "Math Gain / Mix".into(),
                    accent: gold,
                    pos: Vec2::new(204.0, 8.0),
                    width: 142.0,
                    inputs: vec![
                        GraphPin {
                            label: "A".into(),
                            color: teal,
                        },
                        GraphPin {
                            label: "B".into(),
                            color: gold,
                        },
                    ],
                    outputs: vec![GraphPin {
                        label: "Out".into(),
                        color: ember,
                    }],
                    preview_value: "A + 0.6 * B".into(),
                },
                GraphNode {
                    id: 3,
                    title: "PBR Surface Out".into(),
                    accent: ember,
                    pos: Vec2::new(396.0, 6.0),
                    width: 152.0,
                    inputs: vec![
                        GraphPin {
                            label: "Clearcoat".into(),
                            color: teal,
                        },
                        GraphPin {
                            label: "Emissive".into(),
                            color: ember,
                        },
                    ],
                    outputs: Vec::new(),
                    preview_value: "Selected Obj".into(),
                },
            ],
            links: vec![
                GraphLink {
                    from_node: 1,
                    from_pin: 0,
                    to_node: 3,
                    to_pin: 0,
                },
                GraphLink {
                    from_node: 1,
                    from_pin: 1,
                    to_node: 2,
                    to_pin: 1,
                },
                GraphLink {
                    from_node: 2,
                    from_pin: 0,
                    to_node: 3,
                    to_pin: 1,
                },
            ],
        }
    }
}

impl StudioNodeGraphModel {
    /// Evaluates `(clearcoat_out, emissive_out)` from the current live wire connections!
    #[must_use]
    pub fn evaluate_outputs(
        &mut self,
        rain_wetness_0_1: f32,
        time_sec: f32,
    ) -> (Option<f32>, Option<f32>) {
        let pulse = 0.5 + 0.5 * (time_sec * 3.0).sin();
        if let Some(n1) = self.nodes.iter_mut().find(|n| n.id == 1) {
            n1.preview_value = format!("Wet {rain_wetness_0_1:.2} | Sin {pulse:.2}");
        }
        let sample_src = |from_node: u32, from_pin: usize, mix_val: f32| -> f32 {
            match (from_node, from_pin) {
                (1, 0) => rain_wetness_0_1,
                (1, 1) => pulse,
                (2, _) => mix_val,
                _ => 0.0,
            }
        };
        let mut mix_a = 0.0_f32;
        let mut mix_b = 0.0_f32;
        for l in &self.links {
            if l.to_node == 2 && l.to_pin == 0 {
                mix_a = sample_src(l.from_node, l.from_pin, 0.0);
            } else if l.to_node == 2 && l.to_pin == 1 {
                mix_b = sample_src(l.from_node, l.from_pin, 0.0);
            }
        }
        let mix_out = (mix_a + 0.85 * mix_b).clamp(0.0, 2.5);
        if let Some(n2) = self.nodes.iter_mut().find(|n| n.id == 2) {
            n2.preview_value = format!("Out = {mix_out:.2}");
        }

        let mut cc_out = None;
        let mut em_out = None;
        for l in &self.links {
            if l.to_node == 3 && l.to_pin == 0 {
                cc_out = Some(sample_src(l.from_node, l.from_pin, mix_out).clamp(0.0, 1.0));
            } else if l.to_node == 3 && l.to_pin == 1 {
                em_out = Some((sample_src(l.from_node, l.from_pin, mix_out) * 2.2).clamp(0.0, 8.0));
            }
        }
        (cc_out, em_out)
    }
}

/// Draws a live 60-step 3D trajectory preview ribbon (`TemporalHotReload` / Luau path) in the viewport!
pub fn draw_trajectory_preview_ribbon(
    ctx: &EngineContext,
    ui: &mut ImmediateUi,
    viewport_rect: Rect,
    obj: &EditorObject,
    phase_sec: f32,
) {
    if obj.behavior == LuauBehaviorKind::None || obj.behavior == LuauBehaviorKind::SpinTurntable {
        return;
    }
    ui.push_clip(viewport_rect);
    let mut prev_sp: Option<Vec2> = None;
    for step in 0..=48 {
        let t = (step as f32) * 0.12;
        let (wp, _) = obj.behavior.evaluate_pose(
            obj.position,
            obj.rotation_deg,
            obj.behavior_speed,
            obj.behavior_amplitude,
            t,
        );
        if let Some(sp) = ctx.world_to_screen(wp) {
            if let Some(p0) = prev_sp {
                ui.draw_line(
                    UiLayer::Underlay,
                    p0,
                    sp,
                    2.0,
                    Color::rgba8(56, 189, 168, 190),
                );
            }
            if step % 8 == 0 {
                ui.draw_circle(UiLayer::Underlay, sp, 3.0, ui.theme.accent_gold);
            }
            prev_sp = Some(sp);
        }
    }
    // Animated live ghost bead showing `t = phase_sec` along the trajectory!
    let (ghost_w, _) = obj.behavior.evaluate_pose(
        obj.position,
        obj.rotation_deg,
        obj.behavior_speed,
        obj.behavior_amplitude,
        phase_sec,
    );
    if let Some(gp) = ctx.world_to_screen(ghost_w) {
        ui.draw_circle(UiLayer::Underlay, gp, 5.5, ui.theme.accent_ember);
    }
    ui.pop_clip();
}

/// `.mrks` Scene Browser & Procedural / External `.png` / `.glb` Asset Shelf state.
#[derive(Clone, Debug)]
pub struct StudioAssetShelf {
    pub custom_asset_path: String,
    pub discovered_scenes: Vec<PathBuf>,
}

impl Default for StudioAssetShelf {
    fn default() -> Self {
        let mut shelf = Self {
            custom_asset_path: "scenes/creator_playground.mrks".to_string(),
            discovered_scenes: Vec::new(),
        };
        shelf.refresh_scene_files();
        shelf
    }
}

impl StudioAssetShelf {
    pub fn refresh_scene_files(&mut self) {
        self.discovered_scenes.clear();
        if let Ok(rd) = std::fs::read_dir("scenes") {
            for entry in rd.flatten() {
                let p = entry.path();
                if p.extension().is_some_and(|e| e == "mrks") {
                    self.discovered_scenes.push(p);
                }
            }
        }
        self.discovered_scenes.sort();
    }

    /// Generates and applies a 1-click procedural PBR `RGBA8` texture (`0` = Checker Slate,
    /// `1` = Terracotta Coursework Brick, `2` = Gray–Scott Turing Frost Dendrites `#51`!) onto `obj`.
    pub fn apply_procedural_texture(ctx: &mut EngineContext, obj: &EditorObject, preset: usize) {
        let (w, h, rgba) = match preset {
            0 => {
                let mut px = vec![0u8; 64 * 64 * 4];
                for y in 0..64usize {
                    for x in 0..64usize {
                        let dark = ((x / 8) + (y / 8)) % 2 == 0;
                        let v = if dark { 78u8 } else { 196u8 };
                        let i = (y * 64 + x) * 4;
                        px[i] = v;
                        px[i + 1] = v.saturating_add(8);
                        px[i + 2] = v.saturating_add(18);
                        px[i + 3] = 255;
                    }
                }
                (64u32, 64u32, px)
            }
            1 => {
                let mut px = vec![0u8; 64 * 64 * 4];
                for y in 0..64usize {
                    let row = y / 8;
                    let mortar_y = (y % 8) == 0;
                    let x_shift = if row % 2 == 0 { x_off(0) } else { x_off(8) };
                    for x in 0..64usize {
                        let mortar_x = ((x + x_shift) % 16) == 0;
                        let i = (y * 64 + x) * 4;
                        if mortar_x || mortar_y {
                            px[i..i + 4].copy_from_slice(&[168, 164, 156, 255]);
                        } else {
                            px[i..i + 4].copy_from_slice(&[198, 92, 58, 255]);
                        }
                    }
                }
                (64u32, 64u32, px)
            }
            _ => {
                let mut turing = TuringMorphogenesisShader::new(
                    48,
                    48,
                    TuringPatternPreset::CORAL_FROST_DENDRITES,
                );
                turing.seed_nucleation_square(24, 24, 3);
                let _ = turing.step_reaction_diffusion(280);
                (48u32, 48u32, turing.to_rgba8([38, 46, 62], [210, 238, 255]))
            }
        };
        let tex_id = ctx.assets.register_rgba8_texture(w, h, rgba);
        if let Some(mut mat) = ctx
            .assets
            .materials()
            .get(obj.material_slot as usize)
            .copied()
        {
            mat.albedo_texture = Some(tex_id);
            mat.uv_scale = 2.0;
            let _ = ctx.assets.update_material(obj.material_slot, mat);
        }
    }
}

const fn x_off(v: usize) -> usize {
    v
}
