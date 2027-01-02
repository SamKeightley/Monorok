//! Interactive Studio Editor window loop and scene bootstrap (`TOOL-001`, `TOOL-004`).

use std::fs;
use std::path::Path;

use monorok::prelude::*;
use monorok_input::{
    ActionId, ActionKind, ActionMap, InputSource, KeyCode, MouseButton, RawInputState,
};
use monorok_platform::{
    AudioStreamConfig, SpscSampleRing, WasapiAudioStream, Win32Window, WindowConfig,
};
use monorok_render::{
    composite_3d_gizmo_axes_rgba8, composite_ui_overlays_rgba8, render_world_rgba8_frame,
    FrameGraph, PresenterViewDesc, RenderTier, UiOverlayQuad,
};
use monorok_rhi::{GraphicsDevice, SurfaceDesc};
use monorok_rhi_vk::{GpuFullscreenRtView, GpuRtInstanceDesc, Vulkan13Device};
use monorok_scene::deserialize_scene_from_mrks;
use monorok_shader::{ShaderStage, ShaderTarget, SlangCompiler};
use monorok_studio::StudioEditor;
use monorok_ui::{
    build_default_msdf_atlas, build_ui_gpu_batches, encode_msdf_glyphs_bytes,
    encode_ui_quads_bytes, AccessRole, GpuUiPassUniforms,
};

use crate::CliError;
pub(crate) fn populate_studio_scene_and_world(
    scene_path: Option<&Path>,
) -> Result<(Scene, World), CliError> {
    let mut world = World::new();
    let mut scene = if let Some(p) = scene_path {
        let raw = fs::read_to_string(p).map_err(|e| CliError::Io {
            path: p.display().to_string(),
            detail: e.to_string(),
        })?;
        deserialize_scene_from_mrks(&raw).map_err(|e| CliError::CookFailed {
            path: p.display().to_string(),
            detail: e.to_string(),
        })?
    } else {
        let mut s = Scene::new(SceneId(1), "StudioShowcase", "scenes/studio.mrk");
        let _ = s.add_child_node(0, "CitadelKeep", Transform::from_xyz(0.0, 1.2, 0.0), None);
        let _ = s.add_child_node(
            0,
            "WestObsidianPillar",
            Transform::from_xyz(-2.8, 1.0, -1.5),
            None,
        );
        let _ = s.add_child_node(
            0,
            "EastSolarBrazier",
            Transform::from_xyz(2.8, 0.9, -1.2),
            None,
        );
        s
    };

    for idx in 1..scene.nodes().len() {
        let tr = scene.nodes()[idx].world_transform;
        let e = world.spawn();
        world.transforms.insert(e, tr);
        world.renderables.insert(
            e,
            Renderable {
                meshlet_asset_id: idx as u32,
                material_slot: idx as u32,
                cast_shadows: true,
                visible: true,
                culled: false,
            },
        );
    }
    scene.propagate_transforms(Some(&mut world));
    Ok((scene, world))
}

/// Launches the interactive Monorok Studio visual scene editor, outliner, reflection inspector,
/// and instant Play-in-Editor (`PIE`) desktop window (`TOOL-003`..`TOOL-005`).
///
/// # Errors
/// Returns [`CliError`] if `scene_path` fails to parse or OS window creation fails.
#[allow(clippy::too_many_lines)]
pub fn run_studio_window(
    scene_path: Option<&Path>,
    visible: bool,
    max_frames: Option<u64>,
) -> Result<u64, CliError> {
    let (mut scene, mut world) = populate_studio_scene_and_world(scene_path)?;
    let mut studio = StudioEditor::new();
    let pivot = Vec3::new(0.0, 1.0, -0.5);
    studio.camera.orbit_around(pivot, 8.5, 0.0, 0.0);
    studio.selected_node = (scene.nodes().len() > 1).then_some(1);

    let win_cfg = WindowConfig {
        title: "Monorok Studio v1.0 — Visual Scene Editor & PIE".to_string(),
        width: 1280,
        height: 720,
        borderless_fullscreen: false,
        dpi_scale_percent: 100,
        hdr_scrgb: false,
    };
    let mut window = Win32Window::create(&win_cfg, visible).map_err(|detail| CliError::Io {
        path: "Win32Window".to_string(),
        detail,
    })?;
    let ring = std::sync::Arc::new(SpscSampleRing::with_power_of_two_capacity(4096));
    let _audio = WasapiAudioStream::start(AudioStreamConfig::default(), ring, !visible);

    let mut gpu = Vulkan13Device::new_hardware_or_headless(false);
    let (cw, ch) = window.client_size();
    let _ = gpu.attach_surface(&SurfaceDesc {
        hinstance: window.hinstance(),
        hwnd: window.hwnd(),
        width: cw,
        height: ch,
        vsync: true,
        hdr_scrgb: false,
    });

    let profiler = monorok_core::Profiler::default();
    let fg_report = FrameGraph::build_tiered_pipeline(&mut gpu, RenderTier::HighEnd, 1280, 720, 64)
        .ok()
        .map(|(fg, _)| fg.compile_with_report().1);
    let shaders_dir = monorok_shader::builtin_shaders_dir();
    let rt_spirv = if gpu.capabilities().hardware_ray_tracing {
        let mut sc = SlangCompiler::discover();
        let sh = shaders_dir.join("solari_fullscreen_rt.slang");
        if sc.is_available() && sh.is_file() {
            sc.compile_file(
                &sh,
                Some(&shaders_dir),
                "csSolariFullscreenRt",
                ShaderStage::Compute,
                ShaderTarget::Spirv1_5,
            )
            .ok()
            .map(|c| c.bytecode)
        } else {
            None
        }
    } else {
        None
    };
    let ui_msdf_spirv = if gpu.is_hardware_backed() {
        let mut sc = SlangCompiler::discover();
        let sh = shaders_dir.join("ui_msdf_composite.slang");
        if sc.is_available() && sh.is_file() {
            sc.compile_file(
                &sh,
                Some(&shaders_dir),
                "csCompositeUiAndMsdf",
                ShaderStage::Compute,
                ShaderTarget::Spirv1_5,
            )
            .ok()
            .map(|c| c.bytecode)
        } else {
            None
        }
    } else {
        None
    };
    let msdf_atlas = build_default_msdf_atlas(24, 4.0);
    let msdf_atlas_rgba = msdf_atlas.to_rgba8_bytes();

    let mut actions = ActionMap::new();
    actions.register_action(ActionId(1), "OrbitYaw", ActionKind::Axis, 0.1);
    actions.bind(ActionId(1), InputSource::Key(KeyCode::KeyD), 1.0);
    actions.bind(ActionId(1), InputSource::Key(KeyCode::KeyA), -1.0);
    actions.register_action(ActionId(2), "TogglePie", ActionKind::Digital, 0.1);
    actions.bind(ActionId(2), InputSource::Key(KeyCode::Space), 1.0);
    actions.register_action(ActionId(3), "CycleGizmo", ActionKind::Digital, 0.1);
    actions.bind(ActionId(3), InputSource::Key(KeyCode::KeyQ), 1.0);
    actions.register_action(ActionId(4), "GizmoNudge", ActionKind::Axis, 0.1);
    actions.bind(ActionId(4), InputSource::Key(KeyCode::KeyE), 1.0);
    actions.bind(ActionId(4), InputSource::Key(KeyCode::KeyF), -1.0);
    let mut raw_input = RawInputState::new();
    let mut was_left_down = false;
    let mut frames = 0u64;

    while window.pump_messages(&mut raw_input) {
        if max_frames.is_some_and(|limit| frames >= limit) {
            break;
        }
        let (cur_cw, cur_ch) = window.client_size();
        let (fb_w, fb_h) = if visible && max_frames.is_none() {
            (cur_cw.clamp(640, 960), cur_ch.clamp(360, 540))
        } else {
            (480, 270)
        };
        let ui_pre = studio.build_dock_ui(
            &scene,
            &profiler,
            fg_report.as_ref(),
            fb_w as f32,
            fb_h as f32,
            1.0,
        );
        let left_now = raw_input.mouse_buttons_down.contains(&MouseButton::Left);
        let left_just = left_now && !was_left_down;
        was_left_down = left_now;
        let _ = studio.handle_pointer_frame(
            &ui_pre,
            &mut scene,
            Some(&mut world),
            raw_input.cursor_uv.0 * (fb_w as f32),
            raw_input.cursor_uv.1 * (fb_h as f32),
            fb_w as f32,
            fb_h as f32,
            left_just,
            left_now,
            raw_input.mouse_delta.0,
        );

        let inp = actions.sample_frame_stateful(&raw_input, frames);
        let yaw_input = inp.axis_f32(ActionId(1));
        if yaw_input.abs() > 0.01 {
            studio
                .camera
                .orbit_around(pivot, 8.5, yaw_input * 0.03, 0.0);
        }
        if inp.just_pressed(ActionId(2)) {
            if studio.is_playing_in_editor() {
                let _ = studio.stop_play_in_editor(&mut scene, &mut world);
            } else {
                let _ = studio.enter_play_in_editor(&scene, &world);
            }
        }
        if inp.just_pressed(ActionId(3)) {
            let _ = studio.cycle_gizmo_mode();
        }
        let gizmo_delta = inp.axis_f32(ActionId(4));
        if gizmo_delta.abs() > 0.01 && !studio.is_playing_in_editor() {
            let _ = studio.apply_gizmo_delta(&mut scene, Some(&mut world), gizmo_delta * 0.05);
        }
        if raw_input.keys_down.contains(&KeyCode::ControlLeft)
            && raw_input.keys_down.contains(&KeyCode::KeyS)
        {
            if let Some(save_p) = scene_path {
                let _ = studio.save_scene_to_mrks_file(&scene, save_p);
            }
        }

        let ui = studio.build_dock_ui(
            &scene,
            &profiler,
            fg_report.as_ref(),
            fb_w as f32,
            fb_h as f32,
            1.0,
        );
        let overlays: Vec<UiOverlayQuad> = ui
            .export_accessibility_tree()
            .into_iter()
            .filter(|n| {
                n.id.0 != 0
                    && !n.label.starts_with("Viewport3D")
                    && !n.label.starts_with("StudioMainWorkspace")
            })
            .map(|n| UiOverlayQuad {
                x: n.bounds.x.max(0.0) as u32,
                y: n.bounds.y.max(0.0) as u32,
                width: n.bounds.width.max(1.0) as u32,
                height: n.bounds.height.max(1.0) as u32,
                fill_rgba: if n.role == AccessRole::Button {
                    [34, 52, 78, 225]
                } else {
                    [16, 20, 28, 205]
                },
                border_rgba: [72, 118, 178, 255],
                label: n.label,
            })
            .collect();

        let selected_ent = studio
            .selected_node
            .and_then(|nid| scene.nodes().get(nid as usize))
            .and_then(|n| n.entity);
        let view = PresenterViewDesc {
            width: fb_w,
            height: fb_h,
            camera_eye: studio.camera.eye,
            camera_target: pivot,
            sun_direction: Vec3::new(-0.45, -0.78, -0.42).normalize_or_zero(),
            selected_entity: selected_ent,
        };
        let mut rgba = None;
        #[cfg(target_os = "windows")]
        if let Some(spv) = rt_spirv.as_deref() {
            let fwd = (view.camera_target - view.camera_eye).normalize_or_zero();
            let right = fwd.cross(Vec3::Y).normalize_or_zero();
            let up = right.cross(fwd).normalize_or_zero();
            let to_sun = (-view.sun_direction).normalize_or_zero();
            let gpu_view = GpuFullscreenRtView {
                width: fb_w,
                height: fb_h,
                selected_custom_index: studio.selected_node.unwrap_or(0),
                fov_tan_half: (60.0_f32.to_radians() * 0.5).tan(),
                camera_eye: [view.camera_eye.x, view.camera_eye.y, view.camera_eye.z],
                aspect: (fb_w as f32) / (fb_h as f32),
                camera_forward: [fwd.x, fwd.y, fwd.z],
                pad0: 0.0,
                camera_right: [right.x, right.y, right.z],
                pad1: 0.0,
                camera_up: [up.x, up.y, up.z],
                pad2: 0.0,
                to_sun: [to_sun.x, to_sun.y, to_sun.z],
                pad3: 0.0,
            };
            let mut insts = Vec::new();
            for (e, r) in world.renderables.iter() {
                if r.visible && !r.culled {
                    if let Some(tr) = world.transforms.get(e) {
                        let m = tr.to_matrix();
                        insts.push(GpuRtInstanceDesc {
                            transform_3x4: [
                                [m.cols[0][0], m.cols[1][0], m.cols[2][0], m.cols[3][0]],
                                [m.cols[0][1], m.cols[1][1], m.cols[2][1], m.cols[3][1]],
                                [m.cols[0][2], m.cols[1][2], m.cols[2][2], m.cols[3][2]],
                            ],
                            custom_index: r.material_slot.max(1),
                        });
                    }
                }
            }
            if let Ok(mut hw_px) =
                gpu.render_hardware_rt_frame(spv, "csSolariFullscreenRt", &gpu_view, &insts)
            {
                if let Some(sel) = selected_ent {
                    if let Some(tr) = world.transforms.get(sel) {
                        composite_3d_gizmo_axes_rgba8(&mut hw_px, &view, tr.position, 1.35);
                    }
                }
                let mut gpu_ui_ok = false;
                if let Some(ui_spv) = ui_msdf_spirv.as_deref() {
                    let (quads, glyphs) = build_ui_gpu_batches(&ui, &msdf_atlas, None);
                    let uni = GpuUiPassUniforms {
                        width: fb_w,
                        height: fb_h,
                        quad_count: quads.len() as u32,
                        glyph_count: glyphs.len() as u32,
                    };
                    gpu_ui_ok = gpu
                        .execute_gpu_ui_msdf_pass(
                            ui_spv,
                            "csCompositeUiAndMsdf",
                            fb_w,
                            fb_h,
                            msdf_atlas.width,
                            msdf_atlas.height,
                            &msdf_atlas_rgba,
                            &uni.to_le_bytes(),
                            &encode_ui_quads_bytes(&quads),
                            &encode_msdf_glyphs_bytes(&glyphs),
                            &mut hw_px,
                        )
                        .is_ok();
                }
                if !gpu_ui_ok {
                    composite_ui_overlays_rgba8(&mut hw_px, fb_w, fb_h, &overlays);
                }
                rgba = Some(hw_px);
            }
        }
        let final_rgba = rgba.unwrap_or_else(|| render_world_rgba8_frame(&world, &view, &overlays));
        let _ = gpu.present_rgba8_frame(fb_w, fb_h, &final_rgba);
        frames += 1;
    }

    if studio.is_playing_in_editor() {
        let _ = studio.stop_play_in_editor(&mut scene, &mut world);
    }
    Ok(frames)
}
