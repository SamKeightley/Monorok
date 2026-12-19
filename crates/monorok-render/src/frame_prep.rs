//! Backend-agnostic CPU frame preparation (`PreparedCameraBasis`, punctual light gather,
//! `Canvas2D` / `SpriteBatcher` / `UiTree` GPU batch encoding, and `GpuFrameUniforms` packing)
//! shared across Vulkan 1.3 (`WindowedPersistentGpuCache`), DirectX 12 Ultimate (`Dx12PersistentGpuCache`),
//! and Apple Metal 3 (`REN-007`, `GEN-008`).

use monorok_2d::{
    encode_msdf_glyphs_bytes_into, encode_ui_quads_bytes_into, Canvas2D, GpuMsdfGlyphCmd,
    GpuUiQuadCmd, MsdfGlyphAtlas, SpriteBatcher,
};
use monorok_ecs::World;
use monorok_math::{Mat4, Vec3};
use monorok_rhi::{GpuFrameUniforms, GpuPunctualLight};
use monorok_scene::SceneEnvironment;
use monorok_ui::{append_ui_gpu_batches_into, UiTree};

/// Orthonormal right-handed camera basis and projection scalars derived from [`SceneEnvironment`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PreparedCameraBasis {
    pub fov_y_rad: f32,
    pub tan_half_fov_y: f32,
    pub aspect: f32,
    pub forward: Vec3,
    pub right: Vec3,
    pub up: Vec3,
}

impl PreparedCameraBasis {
    #[must_use]
    pub fn from_env(env: &SceneEnvironment, width: u32, height: u32) -> Self {
        let fov_y_rad = env.fov_y_degrees.clamp(20.0, 140.0).to_radians();
        let aspect = (width.max(1) as f32) / (height.max(1) as f32);
        let forward = {
            let f = (env.camera_target - env.camera_eye).normalize_or_zero();
            if f == Vec3::ZERO {
                Vec3::NEG_Z
            } else {
                f
            }
        };
        let right = {
            let r = forward.cross(Vec3::Y).normalize_or_zero();
            if r == Vec3::ZERO {
                Vec3::X
            } else {
                r
            }
        };
        let up = right.cross(forward).normalize_or_zero();
        Self {
            fov_y_rad,
            tan_half_fov_y: (fov_y_rad * 0.5).tan(),
            aspect,
            forward,
            right,
            up,
        }
    }
}

/// Extracts all active ECS `PointLight` and `SpotLight` entities into `out_lights` with zero heap allocations.
pub fn extract_world_punctual_lights_into(
    world: &World,
    intensity_divisor: f32,
    out_lights: &mut Vec<GpuPunctualLight>,
) {
    let inv_div = 1.0 / intensity_divisor.max(1e-6);
    out_lights.clear();
    for (e, pl) in world.point_lights.iter() {
        if let Some(tr) = world.transforms.get(e) {
            out_lights.push(GpuPunctualLight::point(
                tr.position,
                pl.color,
                pl.intensity_lumens * inv_div,
                pl.range_m,
                pl.source_radius_m,
                pl.cast_shadows,
            ));
        }
    }
    for (e, sl) in world.spot_lights.iter() {
        if let Some(tr) = world.transforms.get(e) {
            out_lights.push(GpuPunctualLight::spot(
                tr.position,
                tr.forward(),
                sl.color,
                sl.intensity_lumens * inv_div,
                sl.range_m,
                sl.inner_cone_rad,
                sl.outer_cone_rad,
                sl.source_radius_m,
                sl.cast_shadows,
            ));
        }
    }
}

/// Encodes `Canvas2D`, `SpriteBatcher`, and `UiTree` into reusable GPU byte scratch slices (`0` steady-state allocs).
#[allow(clippy::too_many_arguments)]
pub fn encode_frame_ui_batches<F>(
    width: u32,
    height: u32,
    msdf_atlas: &MsdfGlyphAtlas,
    canvas_2d: Option<&mut Canvas2D>,
    sprite_batcher: Option<&mut SpriteBatcher>,
    ui_tree: Option<&mut UiTree>,
    mut resolve_tile: F,
    out_quads: &mut Vec<GpuUiQuadCmd>,
    out_glyphs: &mut Vec<GpuMsdfGlyphCmd>,
    out_quad_bytes: &mut Vec<u8>,
    out_glyph_bytes: &mut Vec<u8>,
) -> (u32, u32)
where
    F: FnMut(u32) -> f32,
{
    out_quads.clear();
    out_glyphs.clear();
    if let Some(c2d) = canvas_2d {
        c2d.drain_into_gpu_batches(
            width,
            height,
            msdf_atlas,
            &mut resolve_tile,
            out_quads,
            out_glyphs,
        );
    }
    if let Some(sb) = sprite_batcher {
        let _ = sb.build_batches();
        for s in sb.sorted_sprites() {
            out_quads.push(GpuUiQuadCmd::textured_sprite_clipped(
                [s.position.x, s.position.y, s.size.x, s.size.y],
                [s.uv_min.x, s.uv_min.y, s.uv_max.x, s.uv_max.y],
                [s.tint.x, s.tint.y, s.tint.z, s.tint.w],
                resolve_tile(s.atlas_texture_id),
                s.rotation_rad,
                s.uv_turn,
                s.additive,
                s.circular_clip,
            ));
        }
        sb.clear();
    }
    if let Some(ui) = ui_tree {
        ui.compute_layout(width as f32, height as f32);
        append_ui_gpu_batches_into(ui, msdf_atlas, ui.focused_node(), out_quads, out_glyphs);
    }
    let qc = out_quads.len() as u32;
    let gc = out_glyphs.len() as u32;
    encode_ui_quads_bytes_into(out_quads, out_quad_bytes);
    encode_msdf_glyphs_bytes_into(out_glyphs, out_glyph_bytes);
    (qc, gc)
}

/// Packs canonical `#[repr(C)]` [`GpuFrameUniforms`] identically across Vulkan 1.3 and DX12 Ultimate.
#[must_use]
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn pack_frame_uniforms(
    env: &SceneEnvironment,
    basis: &PreparedCameraBasis,
    curr_vp: &Mat4,
    prev_vp: &Mat4,
    time_seconds: f32,
    sky_flags_f32: f32,
    clouds_zw: [f32; 2],
    counts_and_flags: [u32; 4],
) -> GpuFrameUniforms {
    let to_sun = (-env.sun_direction).normalize_or_zero();
    let sun_scale = (env.sun_illuminance_lux / 32_000.0).clamp(0.0, 12.0);
    GpuFrameUniforms {
        view_proj: curr_vp.cols,
        prev_view_proj: prev_vp.cols,
        camera_eye_fov: [
            env.camera_eye.x,
            env.camera_eye.y,
            env.camera_eye.z,
            basis.tan_half_fov_y,
        ],
        camera_forward_aspect: [
            basis.forward.x,
            basis.forward.y,
            basis.forward.z,
            basis.aspect,
        ],
        camera_right_exposure: [
            basis.right.x,
            basis.right.y,
            basis.right.z,
            env.exposure_ev100,
        ],
        camera_up_time: [basis.up.x, basis.up.y, basis.up.z, time_seconds],
        sun_dir_lux: [to_sun.x, to_sun.y, to_sun.z, sun_scale],
        sun_color_fog_density: [
            env.sun_color.x,
            env.sun_color.y,
            env.sun_color.z,
            env.volumetric_fog_density,
        ],
        fog_params: [
            env.fog_height_falloff,
            0.62,
            env.god_ray_intensity,
            env.sky_intensity,
        ],
        post_params0: [
            env.bloom_intensity,
            env.chromatic_aberration,
            env.vignette_intensity,
            env.film_grain,
        ],
        post_params1: [
            env.focus_distance_m,
            env.aperture_coc_scale,
            env.motion_blur_strength,
            ((env.tonemap_mode as u32) + (env.art_style as u32) * 4) as f32,
        ],
        fog_color_start: match env.fog_color {
            Some(fc) => [
                fc.x.max(0.0),
                fc.y.max(0.0),
                fc.z.max(0.0),
                env.fog_start_m.max(0.0),
            ],
            None => [-1.0, 0.0, 0.0, env.fog_start_m.max(0.0)],
        },
        color_grade_params: [
            env.fog_end_m.max(0.0),
            env.contrast.clamp(0.25, 3.0),
            env.saturation.clamp(0.0, 3.0),
            env.ambient_gi_boost.clamp(0.0, 4.0),
        ],
        sky_params0: [
            env.sky_blend.clamp(0.0, 1.0),
            env.sky_rotation_rad[0],
            env.sky_rotation_rad[1],
            sky_flags_f32,
        ],
        sky_tint_clouds_rot: [
            env.sky_tint.x.max(0.0),
            env.sky_tint.y.max(0.0),
            env.sky_tint.z.max(0.0),
            env.clouds_rotation_rad,
        ],
        clouds_color_alpha: [
            env.clouds_color.x.max(0.0),
            env.clouds_color.y.max(0.0),
            env.clouds_color.z.max(0.0),
            env.clouds_alpha.clamp(0.0, 1.0),
        ],
        clouds_offset_pad: [
            env.clouds_offset[0],
            env.clouds_offset[1],
            clouds_zw[0],
            clouds_zw[1],
        ],
        ppe_color_base_gray: [
            env.ppe_color_base.x.max(0.0),
            env.ppe_color_base.y.max(0.0),
            env.ppe_color_base.z.max(0.0),
            env.ppe_gray.clamp(0.0, 1.0),
        ],
        ppe_color_gray_duality_h: [
            env.ppe_color_gray.x,
            env.ppe_color_gray.y,
            env.ppe_color_gray.z,
            env.ppe_duality[0].clamp(-0.25, 0.25),
        ],
        ppe_color_add_duality_v: [
            env.ppe_color_add.x,
            env.ppe_color_add.y,
            env.ppe_color_add.z,
            env.ppe_duality[1].clamp(-0.25, 0.25),
        ],
        ppe_noise_blur: [
            env.ppe_noise[0].clamp(0.0, 1.0),
            env.ppe_noise[1].max(1.0),
            env.ppe_noise[2].max(1.0),
            env.ppe_blur.clamp(0.0, 1.0),
        ],
        counts_and_flags,
        weather_sky_params0: [
            env.cloud_coverage.clamp(0.0, 1.0),
            env.cloud_density.clamp(0.0, 1.6),
            env.procedural_sky_blend.clamp(0.0, 1.0),
            env.wind_gust_strength.clamp(0.0, 2.5),
        ],
        lightning_params: [
            env.lightning_bolt_dir.x,
            env.lightning_bolt_dir.y,
            env.lightning_bolt_dir.z,
            env.lightning_flash_intensity.clamp(-1.0, 12.0),
        ],
        emission_params: [
            env.emission_mode as f32,
            env.emission_intensity.clamp(0.0, 1.0),
            env.emission_wave_phase,
            env.lightning_bolt_seed,
        ],
    }
}
