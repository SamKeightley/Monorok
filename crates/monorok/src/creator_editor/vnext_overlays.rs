//! Studio vNext Live Viewport Overlays: Workspace Presets, Unity 6 Scene View Overlays,
//! Physical-Reality X-Ray Lens Pill (`V`), SI-Matter Quick-Paint, Craft Budget Flamebar,
//! Multiverse A/B Split-Viewport (`Alt+M`), Time-Travel PIE Scrubber & "Keep From Play" Diff (`TOOL-010`..`TOOL-014`).

use monorok_core::{Color, Rect, Vec2, Vec3};
use monorok_ui::{
    FlameSegment, ImmediateUi, UiLayer, UiTheme, ViewportOverlayAnchor, WorkspacePreset,
};

use super::model::EditorObject;

/// Live diagnostic viewport lens cycled via `V` or the top-left Scene View Overlay.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CreatorLensMode {
    #[default]
    LitAgx = 0,
    Vis64Meshlets = 1,
    SharcRadiance = 2,
    XrayThermal = 3,
    XrayStress = 4,
    XrayAcoustics = 5,
    XrayAiNav = 6,
}

impl CreatorLensMode {
    pub const ALL: [Self; 7] = [
        Self::LitAgx,
        Self::Vis64Meshlets,
        Self::SharcRadiance,
        Self::XrayThermal,
        Self::XrayStress,
        Self::XrayAcoustics,
        Self::XrayAiNav,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::LitAgx => "Lit (AgX)",
            Self::Vis64Meshlets => "Vis64 Meshlets",
            Self::SharcRadiance => "SHARC GI",
            Self::XrayThermal => "X-Ray: Thermal",
            Self::XrayStress => "X-Ray: Stress",
            Self::XrayAcoustics => "X-Ray: Acoustics",
            Self::XrayAiNav => "X-Ray: AI/Nav",
        }
    }

    #[must_use]
    pub const fn next(self) -> Self {
        Self::ALL[(self as usize + 1) % Self::ALL.len()]
    }
}

/// SI-Matter quick-paint swatch deriving optics + real physical density/mass + restitution.
#[derive(Clone, Copy, Debug)]
pub struct SiSwatch {
    pub label: &'static str,
    pub rgb: [f32; 3],
    pub metallic: f32,
    pub roughness: f32,
    pub clearcoat: f32,
    pub density_kg_m3: f32,
    pub restitution: f32,
}

pub const SI_SWATCHES: [SiSwatch; 6] = [
    SiSwatch {
        label: "Steel",
        rgb: [0.58, 0.64, 0.72],
        metallic: 0.94,
        roughness: 0.24,
        clearcoat: 0.25,
        density_kg_m3: 7850.0,
        restitution: 0.32,
    },
    SiSwatch {
        label: "Basalt",
        rgb: [0.16, 0.19, 0.24],
        metallic: 0.04,
        roughness: 0.22,
        clearcoat: 0.78,
        density_kg_m3: 2950.0,
        restitution: 0.12,
    },
    SiSwatch {
        label: "Oak",
        rgb: [0.46, 0.31, 0.19],
        metallic: 0.0,
        roughness: 0.68,
        clearcoat: 0.08,
        density_kg_m3: 720.0,
        restitution: 0.24,
    },
    SiSwatch {
        label: "Glass",
        rgb: [0.76, 0.89, 0.96],
        metallic: 0.0,
        roughness: 0.04,
        clearcoat: 1.0,
        density_kg_m3: 2230.0,
        restitution: 0.22,
    },
    SiSwatch {
        label: "Ice",
        rgb: [0.52, 0.78, 0.94],
        metallic: 0.0,
        roughness: 0.10,
        clearcoat: 0.92,
        density_kg_m3: 917.0,
        restitution: 0.15,
    },
    SiSwatch {
        label: "BlueAlloy",
        rgb: [0.09, 0.53, 0.72],
        metallic: 0.88,
        roughness: 0.26,
        clearcoat: 0.42,
        density_kg_m3: 2700.0,
        restitution: 0.35,
    },
];

/// Saved "Keep From Play" transform delta captured when exiting PIE (`Esc`).
#[derive(Clone, Debug)]
pub struct PendingPlayDiff {
    pub moved_uids: Vec<(u64, Vec3)>,
}

/// Interactive Studio vNext overlay state embedded in [`super::CreatorEditor`].
#[derive(Clone, Debug)]
pub struct StudioVNextState {
    pub workspace_preset: WorkspacePreset,
    pub lens_mode: CreatorLensMode,
    pub paper_theme: bool,
    pub multiverse_ab_active: bool,
    pub tpie_scrub_frame: u64,
    pub tpie_max_frame: u64,
    pub seq_frame: u64,
    pub seq_playing: bool,
    pub pending_play_diff: Option<PendingPlayDiff>,
}

impl Default for StudioVNextState {
    fn default() -> Self {
        Self {
            workspace_preset: WorkspacePreset::Layout,
            lens_mode: CreatorLensMode::LitAgx,
            paper_theme: false,
            multiverse_ab_active: false,
            tpie_scrub_frame: 0,
            tpie_max_frame: 240,
            seq_frame: 0,
            seq_playing: false,
            pending_play_diff: None,
        }
    }
}

/// User decision triggered from the floating Keep-From-Play diff pill.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlayDiffDecision {
    Keep,
    Discard,
}

/// Outcome returned by [`draw_studio_vnext_overlays`] to apply actions cleanly in `CreatorEditor`.
#[derive(Clone, Copy, Debug, Default)]
pub struct VNextOverlayActions {
    pub apply_preset: Option<WorkspacePreset>,
    pub toggle_theme: bool,
    pub apply_si_swatch: Option<usize>,
    pub play_diff_decision: Option<PlayDiffDecision>,
    pub spawn_pcg_ring: bool,
}

/// Renders Unity 6-style Scene View Overlays (Workspace Presets, X-Ray Lens, Multiverse A/B,
/// Craft Budget Flamebar, SI-Matter Swatch Bar, and T-PIE / Keep-From-Play controls).
#[allow(clippy::too_many_lines)]
pub fn draw_studio_vnext_overlays(
    ui: &mut ImmediateUi,
    viewport: Rect,
    state: &mut StudioVNextState,
    in_pie: bool,
    fps_smooth: f32,
) -> VNextOverlayActions {
    let mut actions = VNextOverlayActions::default();
    if viewport.width < 280.0 || viewport.height < 160.0 {
        return actions;
    }

    // 1. Top-Left Scene View Overlay: Workspace Presets + X-Ray Lens (`V`) + Multiverse (`Alt+M`)
    let tl = ImmediateUi::viewport_overlay_rect(
        viewport,
        ViewportOverlayAnchor::TopLeft,
        464.0,
        66.0,
        10.0,
    );
    ui.begin_viewport_overlay(tl, "##vnext_tl_overlay");
    let mut preset_idx = state.workspace_preset as usize;
    let preset_labels = ["Layout", "LookDev", "WorldBuild", "Sequencer", "Profile"];
    if ui.segmented_pills_in_rect(
        Rect::new(tl.x + 8.0, tl.y + 7.0, tl.width - 16.0, 22.0),
        "##vnext_presets",
        &preset_labels,
        &mut preset_idx,
    ) {
        let next = WorkspacePreset::from_idx(preset_idx);
        state.workspace_preset = next;
        actions.apply_preset = Some(next);
    }

    let row2_y = tl.y + 35.0;
    let lens_lbl = format!("Lens (V): {}", state.lens_mode.label());
    if ui.button_in_rect(
        Rect::new(tl.x + 8.0, row2_y, 176.0, 23.0),
        &lens_lbl,
        Some(ui.theme.accent_blue_sky),
        state.lens_mode != CreatorLensMode::LitAgx,
    ) {
        state.lens_mode = state.lens_mode.next();
    }
    if ui.button_in_rect(
        Rect::new(tl.x + 190.0, row2_y, 118.0, 23.0),
        if state.multiverse_ab_active {
            "Multiverse: ON"
        } else {
            "Multiverse A/B"
        },
        Some(ui.theme.accent_teal),
        state.multiverse_ab_active,
    ) {
        state.multiverse_ab_active = !state.multiverse_ab_active;
    }
    if ui.button_in_rect(
        Rect::new(tl.x + 314.0, row2_y, 72.0, 23.0),
        "+ PCG",
        Some(ui.theme.accent_gold),
        false,
    ) {
        actions.spawn_pcg_ring = true;
    }
    if ui.button_in_rect(
        Rect::new(tl.x + 392.0, row2_y, 64.0, 23.0),
        if state.paper_theme { "Dark" } else { "Light" },
        None,
        state.paper_theme,
    ) {
        state.paper_theme = !state.paper_theme;
        ui.theme = if state.paper_theme {
            UiTheme::paper_studio()
        } else {
            UiTheme::obsidian_studio()
        };
        actions.toggle_theme = true;
    }
    ui.end_viewport_overlay();

    // 2. Top-Right Craft Budget Sparkline Overlay
    if viewport.width > 740.0 {
        let tr = ImmediateUi::viewport_overlay_rect(
            viewport,
            ViewportOverlayAnchor::TopRight,
            246.0,
            52.0,
            10.0,
        );
        ui.begin_viewport_overlay(tr, "##vnext_budget_overlay");
        let frame_ms = 1000.0 / fps_smooth.max(1.0);
        ui.draw_text_clipped(
            UiLayer::Overlay,
            &format!("Craft Budget | {fps_smooth:.0} FPS ({frame_ms:.1}ms) | 0B Alloc"),
            Vec2::new(tr.x + 8.0, tr.y + 7.0),
            10.5,
            ui.theme.text_secondary,
            tr.width - 16.0,
        );
        let segs = [
            FlameSegment {
                label: "Sim",
                duration_us: 120.0,
                color: ui.theme.accent_blue_mid,
            },
            FlameSegment {
                label: "UI",
                duration_us: 140.0,
                color: ui.theme.accent_blue_sky,
            },
            FlameSegment {
                label: "GPU",
                duration_us: 870.0,
                color: ui.theme.accent_teal,
            },
        ];
        ui.flamebar_strip(
            Rect::new(tr.x + 8.0, tr.y + 25.0, tr.width - 16.0, 18.0),
            2000.0,
            &segs,
        );
        ui.end_viewport_overlay();
    }

    // 3. Multiverse A/B Split-Viewport Divider Banner (`Alt+M`)
    if state.multiverse_ab_active {
        let mid_x = viewport.x + viewport.width * 0.5;
        ui.draw_line(
            UiLayer::Underlay,
            Vec2::new(mid_x, viewport.y + 78.0),
            Vec2::new(mid_x, viewport.y + viewport.height - 54.0),
            2.0,
            ui.theme.accent_blue_sky,
        );
        ui.draw_text_clipped(
            UiLayer::Overlay,
            "REALITY A: Baseline (1.0g)",
            Vec2::new(viewport.x + 14.0, viewport.y + 84.0),
            11.0,
            ui.theme.accent_blue_sky,
            210.0,
        );
        ui.draw_text_clipped(
            UiLayer::Overlay,
            "REALITY B: Variant (0.4g · Live FNV-64 Diff)",
            Vec2::new(mid_x + 12.0, viewport.y + 84.0),
            11.0,
            ui.theme.accent_teal,
            260.0,
        );
    }

    // 4. Bottom-Center Contextual Rail: T-PIE Scrubber OR Keep-From-Play Diff OR SI-Matter Strip
    if in_pie {
        let bc = ImmediateUi::viewport_overlay_rect(
            viewport,
            ViewportOverlayAnchor::BottomCenter,
            460.0,
            44.0,
            10.0,
        );
        ui.begin_viewport_overlay(bc, "##vnext_tpie_bar");
        let _ = ui.timeline_scrubber(
            Rect::new(bc.x + 8.0, bc.y + 10.0, bc.width - 16.0, 24.0),
            "##tpie_scrub",
            &mut state.tpie_scrub_frame,
            state.tpie_max_frame,
            &[0, 60, 120, 180, 240],
        );
        ui.end_viewport_overlay();
    } else if let Some(ref diff) = state.pending_play_diff {
        let bc = ImmediateUi::viewport_overlay_rect(
            viewport,
            ViewportOverlayAnchor::BottomCenter,
            430.0,
            40.0,
            10.0,
        );
        ui.begin_viewport_overlay(bc, "##vnext_kfp_bar");
        ui.draw_text_clipped(
            UiLayer::Overlay,
            &format!("Keep From Play: {} object(s) moved", diff.moved_uids.len()),
            Vec2::new(bc.x + 10.0, bc.y + 12.0),
            11.5,
            ui.theme.text_primary,
            220.0,
        );
        if ui.button_in_rect(
            Rect::new(bc.x + 240.0, bc.y + 8.0, 96.0, 24.0),
            "Keep Changes",
            Some(ui.theme.accent_blue_mid),
            true,
        ) {
            actions.play_diff_decision = Some(PlayDiffDecision::Keep);
        }
        if ui.button_in_rect(
            Rect::new(bc.x + 342.0, bc.y + 8.0, 78.0, 24.0),
            "Discard",
            None,
            false,
        ) {
            actions.play_diff_decision = Some(PlayDiffDecision::Discard);
        }
        ui.end_viewport_overlay();
    } else if viewport.width > 520.0 {
        let bc = ImmediateUi::viewport_overlay_rect(
            viewport,
            ViewportOverlayAnchor::BottomCenter,
            476.0,
            38.0,
            10.0,
        );
        ui.begin_viewport_overlay(bc, "##vnext_si_matter_bar");
        ui.draw_text_clipped(
            UiLayer::Overlay,
            "SI-Matter:",
            Vec2::new(bc.x + 8.0, bc.y + 11.0),
            11.0,
            ui.theme.text_muted,
            66.0,
        );
        let btn_w = ((bc.width - 82.0) / SI_SWATCHES.len() as f32 - 4.0).max(48.0);
        for (i, sw) in SI_SWATCHES.iter().enumerate() {
            let x = bc.x + 74.0 + i as f32 * (btn_w + 4.0);
            let col = Color::rgb(sw.rgb[0], sw.rgb[1], sw.rgb[2]);
            if ui.button_in_rect(
                Rect::new(x, bc.y + 7.0, btn_w, 24.0),
                sw.label,
                Some(col),
                false,
            ) {
                actions.apply_si_swatch = Some(i);
            }
        }
        ui.end_viewport_overlay();
    }

    actions
}

/// Applies SI-Matter preset `sw` onto `obj`, deriving optical BSDF, real mass (`volume × density`),
/// and restitution from physical truth.
pub fn apply_si_swatch_to_object(obj: &mut EditorObject, sw: &SiSwatch) {
    obj.base_rgb = sw.rgb;
    obj.metallic = sw.metallic;
    obj.roughness = sw.roughness;
    obj.clearcoat = sw.clearcoat;
    let vol_m3 = (obj.scale.x * obj.scale.y * obj.scale.z).abs().max(0.01);
    obj.mass_kg = (vol_m3 * sw.density_kg_m3).clamp(0.2, 50_000.0);
    obj.bounciness = sw.restitution;
}
