//! `Modern` GPU-driven rendering primitives (`SPEC.md §6 M2`):
//! - Lossless 64-bit Visibility Buffer ID packing (`REN-M02`).
//! - Conservative Reverse-Z Hierarchical Depth (`Hi-Z`) mip pyramid & occlusion culling (`REN-M01`, `MATH-002`).
//! - Sub-pixel Halton `(2, 3)` TAA/FSR camera jitter & per-object/camera motion vectors (`REN-008`, `REN-M05`).
//! - In-window retained Flexbox & sprite-batched `DiagnosticOverlay` (`PROF-004`, `A11Y-002`).

use monorok_core::{Mat4, Vec2, Vec3, Vec4};
use monorok_ui::{AccessRole, FlexDirection, Sprite, SpriteBatcher, UiNodeId, UiStyle, UiTree};

use crate::RenderTier;

// ============================================================================
// 64-Bit Visibility Buffer ID (`REN-M02`)
// ============================================================================

/// Compact 64-bit Visibility Buffer payload (`instance_id: 32b | meshlet_id: 24b | triangle_id: 8b`).
///
/// Raw value `0` represents sky/empty background pixels; valid geometry offsets `instance_id + 1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VisibilityId64(pub u64);

impl VisibilityId64 {
    pub const SKY: Self = Self(0);

    #[must_use]
    pub const fn pack(instance_id: u32, meshlet_id: u32, triangle_id: u8) -> Self {
        let inst_biased = (instance_id as u64) + 1;
        let meshlet_24 = (meshlet_id as u64) & 0x00FF_FFFF;
        let tri_8 = triangle_id as u64;
        Self((inst_biased << 32) | (meshlet_24 << 8) | tri_8)
    }

    #[must_use]
    pub const fn is_sky(self) -> bool {
        self.0 == 0
    }

    /// Unpacks `(instance_id, meshlet_id, triangle_id)` if this pixel hit geometry.
    #[must_use]
    pub const fn unpack(self) -> Option<(u32, u32, u8)> {
        if self.0 == 0 {
            return None;
        }
        let inst_biased = (self.0 >> 32) as u32;
        let meshlet_id = ((self.0 >> 8) & 0x00FF_FFFF) as u32;
        let triangle_id = (self.0 & 0xFF) as u8;
        Some((inst_biased - 1, meshlet_id, triangle_id))
    }
}

// ============================================================================
// Conservative Reverse-Z `Hi-Z` Occlusion Pyramid (`REN-M01`, `MATH-002`)
// ============================================================================

#[derive(Clone, Debug)]
pub struct HiZMipLevel {
    pub width: u32,
    pub height: u32,
    pub depths: Vec<f32>,
}

/// Hierarchical Reverse-Z depth pyramid (`1.0` = near plane, `0.0` = far plane).
///
/// Each coarser mip stores the **minimum** (`farthest`) Reverse-Z depth of its `2x2` children so
/// occlusion tests never false-cull visible geometry (`REN-M01`).
#[derive(Clone, Debug)]
pub struct HiZPyramid {
    mips: Vec<HiZMipLevel>,
}

impl HiZPyramid {
    #[must_use]
    pub fn build_from_reverse_z(width: u32, height: u32, mip0_depths: &[f32]) -> Self {
        let w0 = width.max(1);
        let h0 = height.max(1);
        let len0 = (w0 * h0) as usize;
        let mut base = vec![0.0_f32; len0];
        let copy_len = mip0_depths.len().min(len0);
        base[..copy_len].copy_from_slice(&mip0_depths[..copy_len]);

        let mut mips = vec![HiZMipLevel {
            width: w0,
            height: h0,
            depths: base,
        }];

        while let Some(prev) = mips.last() {
            if prev.width <= 1 && prev.height <= 1 {
                break;
            }
            let nw = (prev.width / 2).max(1);
            let nh = (prev.height / 2).max(1);
            let mut next_depths = vec![1.0_f32; (nw * nh) as usize];

            for y in 0..nh {
                for x in 0..nw {
                    let mut min_d = 1.0_f32;
                    for dy in 0..2u32 {
                        for dx in 0..2u32 {
                            let sx = (x * 2 + dx).min(prev.width - 1);
                            let sy = (y * 2 + dy).min(prev.height - 1);
                            let d = prev.depths[(sy * prev.width + sx) as usize];
                            min_d = min_d.min(d);
                        }
                    }
                    next_depths[(y * nw + x) as usize] = min_d;
                }
            }
            mips.push(HiZMipLevel {
                width: nw,
                height: nh,
                depths: next_depths,
            });
        }

        Self { mips }
    }

    #[must_use]
    pub fn mip_count(&self) -> usize {
        self.mips.len()
    }

    /// Returns `true` if a bounding box in UV `[0, 1]^2` with nearest Reverse-Z depth
    /// `sphere_nearest_reverse_z` is strictly behind the conservative `Hi-Z` occluder pyramid.
    #[must_use]
    pub fn is_occluded_reverse_z(
        &self,
        uv_min: Vec2,
        uv_max: Vec2,
        sphere_nearest_reverse_z: f32,
    ) -> bool {
        let Some(mip0) = self.mips.first() else {
            return false;
        };
        let u0 = uv_min.x.clamp(0.0, 1.0);
        let v0 = uv_min.y.clamp(0.0, 1.0);
        let u1 = uv_max.x.clamp(0.0, 1.0);
        let v1 = uv_max.y.clamp(0.0, 1.0);

        let footprint_px = ((u1 - u0) * (mip0.width as f32))
            .max((v1 - v0) * (mip0.height as f32))
            .max(1.0);
        let mip_idx = (footprint_px.log2().ceil().max(0.0) as usize).min(self.mips.len() - 1);
        let mip = &self.mips[mip_idx];

        let x0 = ((u0 * (mip.width as f32)).floor() as u32).min(mip.width - 1);
        let y0 = ((v0 * (mip.height as f32)).floor() as u32).min(mip.height - 1);
        let x1 = ((u1 * (mip.width as f32)).floor() as u32).min(mip.width - 1);
        let y1 = ((v1 * (mip.height as f32)).floor() as u32).min(mip.height - 1);

        let mut farthest_occluder = 1.0_f32;
        for y in y0..=y1 {
            for x in x0..=x1 {
                farthest_occluder = farthest_occluder.min(mip.depths[(y * mip.width + x) as usize]);
            }
        }
        // In Reverse-Z (`1.0` near, `0.0` far), strictly smaller depth is strictly farther away!
        sphere_nearest_reverse_z < farthest_occluder
    }
}

// ============================================================================
// Halton Sub-Pixel Camera Jitter & Motion Vectors (`REN-008`, `REN-M05`)
// ============================================================================

fn radical_inverse(mut index: u32, base: u32) -> f32 {
    let mut result = 0.0_f32;
    let inv_base = 1.0 / (base as f32);
    let mut f = inv_base;
    while index > 0 {
        result += (index % base) as f32 * f;
        index /= base;
        f *= inv_base;
    }
    result
}

/// Computes 8-phase `Halton(2, 3)` sub-pixel NDC jitter offset for TAA / FSR upscaling (`REN-M05`).
#[must_use]
pub fn halton_taa_jitter_ndc(frame_index: u64, width: u32, height: u32) -> Vec2 {
    let sample_idx = ((frame_index % 8) as u32) + 1;
    let jx = radical_inverse(sample_idx, 2) - 0.5;
    let jy = radical_inverse(sample_idx, 3) - 0.5;
    Vec2::new(
        (2.0 * jx) / (width.max(1) as f32),
        (2.0 * jy) / (height.max(1) as f32),
    )
}

/// Computes UV-space velocity `(curr_uv - prev_uv)` from current and previous clip-from-world
/// matrices and world-space vertex positions (`REN-008`).
#[must_use]
pub fn compute_uv_motion_vector(
    curr_clip_from_world: Mat4,
    prev_clip_from_world: Mat4,
    curr_world_pos: Vec3,
    prev_world_pos: Vec3,
) -> Vec2 {
    let c_clip = curr_clip_from_world.mul_vec4(Vec4::from_vec3(curr_world_pos, 1.0));
    let p_clip = prev_clip_from_world.mul_vec4(Vec4::from_vec3(prev_world_pos, 1.0));
    let cw = if c_clip.w.abs() < 1e-5 { 1.0 } else { c_clip.w };
    let pw = if p_clip.w.abs() < 1e-5 { 1.0 } else { p_clip.w };
    let curr_ndc = Vec2::new(c_clip.x / cw, c_clip.y / cw);
    let prev_ndc = Vec2::new(p_clip.x / pw, p_clip.y / pw);
    (curr_ndc - prev_ndc) * 0.5
}

// ============================================================================
// In-Window Profiler & Render-Graph Diagnostic Overlay (`PROF-004`, `A11Y-002`)
// ============================================================================

/// Live telemetry snapshot displayed by [`DiagnosticOverlay`] (`PROF-004`).
#[derive(Clone, Debug, PartialEq)]
pub struct OverlayTelemetry {
    pub adapter_name: String,
    pub active_tier: RenderTier,
    pub avg_frame_ms: f64,
    pub p95_frame_ms: f64,
    pub visible_meshlets: u32,
    pub culled_meshlets: u32,
    pub aliased_vram_saved_bytes: u64,
    pub active_audio_voices: usize,
    pub hot_reload_count: u32,
}

/// Builds both a retained accessible [`UiTree`] and batched GPU HUD quads (`PROF-004`).
#[derive(Clone, Debug)]
pub struct DiagnosticOverlay {
    pub ui_tree: UiTree,
    pub quad_count: usize,
}

impl DiagnosticOverlay {
    #[must_use]
    pub fn build(
        telemetry: &OverlayTelemetry,
        viewport_width: f32,
        viewport_height: f32,
        ui_scale: f32,
    ) -> Self {
        let mut tree = UiTree::new(ui_scale);
        let panel = tree.add_child(
            UiNodeId(0),
            AccessRole::Panel,
            "Monorok Profiler Overlay",
            UiStyle {
                direction: FlexDirection::Column,
                padding: 8.0,
                gap: 4.0,
                fixed_width: Some(360.0),
                fixed_height: Some(140.0),
                flex_grow: 0.0,
            },
            false,
        );

        let lines = [
            format!(
                "GPU: {} ({:?})",
                telemetry.adapter_name, telemetry.active_tier
            ),
            format!(
                "Frame: {:.2} ms avg | {:.2} ms p95",
                telemetry.avg_frame_ms, telemetry.p95_frame_ms
            ),
            format!(
                "Meshlets: {} vis / {} Hi-Z culled | VRAM aliased: {} MiB",
                telemetry.visible_meshlets,
                telemetry.culled_meshlets,
                telemetry.aliased_vram_saved_bytes / (1024 * 1024)
            ),
            format!(
                "Audio Voices: {} | Hot Reloads: {}",
                telemetry.active_audio_voices, telemetry.hot_reload_count
            ),
        ];

        for line in &lines {
            let _ = tree.add_child(
                panel,
                AccessRole::Label,
                line.clone(),
                UiStyle {
                    fixed_height: Some(22.0),
                    ..UiStyle::default()
                },
                false,
            );
        }
        tree.compute_layout(viewport_width, viewport_height);

        let mut batcher = SpriteBatcher::new();
        // Translucent dark obsidian HUD backdrop (`layer = 10`).
        batcher.push(Sprite {
            position: Vec2::new(16.0, 16.0),
            size: Vec2::new(360.0 * ui_scale, 140.0 * ui_scale),
            uv_min: Vec2::ZERO,
            uv_max: Vec2::ONE,
            tint: Vec4::new(0.04, 0.06, 0.10, 0.88),
            layer: 10,
            z_order: 100,
            atlas_texture_id: 0,
            ..Sprite::default()
        });
        // Frame-budget bar indicator (`16.67 ms` = 60 Hz green/amber bar).
        let ratio = (telemetry.avg_frame_ms as f32 / 16.67).clamp(0.05, 1.0);
        batcher.push(Sprite {
            position: Vec2::new(24.0, 24.0 + 112.0 * ui_scale),
            size: Vec2::new(340.0 * ui_scale * ratio, 8.0 * ui_scale),
            uv_min: Vec2::ZERO,
            uv_max: Vec2::ONE,
            tint: Vec4::new(0.20, 0.85, 0.55, 0.95),
            layer: 10,
            z_order: 101,
            atlas_texture_id: 0,
            ..Sprite::default()
        });
        let _draws = batcher.build_batches();

        Self {
            ui_tree: tree,
            quad_count: batcher.sorted_sprites().len(),
        }
    }
}
