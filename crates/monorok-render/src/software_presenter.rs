//! Safe Rust 3D scene + Solari sky/shadow + Studio UI RGBA8 framebuffer compositor for live
//! Vulkan 1.3 and DirectX 12 swapchain presentation (`PLAT-001`, `GPU-001`, `TOOL-003`).

use std::sync::OnceLock;

use monorok_core::{Vec2, Vec3};
use monorok_ecs::{Entity, World};
use monorok_ui::{build_default_msdf_atlas, MsdfGlyphAtlas};

use crate::lighting::{apply_tonemap, evaluate_sky_and_aerial_fog, TonemapOperator};

fn shared_msdf_atlas() -> &'static MsdfGlyphAtlas {
    static ATLAS: OnceLock<MsdfGlyphAtlas> = OnceLock::new();
    ATLAS.get_or_init(|| build_default_msdf_atlas(20, 3.5))
}

/// Translucent or opaque UI panel rectangle with crisp border and 5×7 ASCII title text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UiOverlayQuad {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    pub fill_rgba: [u8; 4],
    pub border_rgba: [u8; 4],
    pub label: String,
}

/// Camera and lighting parameters for [`render_world_rgba8_frame`].
#[derive(Clone, Copy, Debug)]
pub struct PresenterViewDesc {
    pub width: u32,
    pub height: u32,
    pub camera_eye: Vec3,
    pub camera_target: Vec3,
    pub sun_direction: Vec3,
    pub selected_entity: Option<Entity>,
}

impl Default for PresenterViewDesc {
    fn default() -> Self {
        Self {
            width: 640,
            height: 360,
            camera_eye: Vec3::new(0.0, 2.5, 6.5),
            camera_target: Vec3::new(0.0, 0.8, 0.0),
            sun_direction: Vec3::new(-0.45, -0.78, -0.42).normalize_or_zero(),
            selected_entity: None,
        }
    }
}

#[derive(Clone, Copy)]
struct SceneSphere {
    entity: Entity,
    center: Vec3,
    radius: f32,
    albedo: Vec3,
}

fn collect_scene_spheres(world: &World) -> Vec<SceneSphere> {
    const PALETTE: [Vec3; 4] = [
        Vec3::new(0.85, 0.42, 0.18),
        Vec3::new(0.22, 0.65, 0.88),
        Vec3::new(0.32, 0.82, 0.46),
        Vec3::new(0.82, 0.72, 0.28),
    ];
    let mut out = Vec::new();
    for (entity, rend) in world.renderables.iter() {
        if !rend.visible || rend.culled {
            continue;
        }
        let Some(tr) = world.transforms.get(entity) else {
            continue;
        };
        let radius = (tr.scale.x.max(tr.scale.y).max(tr.scale.z) * 0.55).max(0.25);
        let albedo = PALETTE[(rend.material_slot as usize + entity.index as usize) % PALETTE.len()];
        out.push(SceneSphere {
            entity,
            center: tr.position,
            radius,
            albedo,
        });
    }
    out
}

fn ray_sphere_hit(origin: Vec3, dir: Vec3, center: Vec3, radius: f32) -> Option<f32> {
    let oc = origin - center;
    let b = oc.dot(dir);
    let c = oc.dot(oc) - radius * radius;
    let disc = b * b - c;
    if disc < 0.0 {
        return None;
    }
    let t = -b - disc.sqrt();
    (t > 0.01).then_some(t)
}

fn shade_ray(
    origin: Vec3,
    dir: Vec3,
    to_sun: Vec3,
    spheres: &[SceneSphere],
    selected: Option<Entity>,
) -> Vec3 {
    let mut best_t = f32::MAX;
    let mut hit_sphere: Option<SceneSphere> = None;

    for &sp in spheres {
        if let Some(t) = ray_sphere_hit(origin, dir, sp.center, sp.radius) {
            if t < best_t {
                best_t = t;
                hit_sphere = Some(sp);
            }
        }
    }

    if let Some(sp) = hit_sphere {
        let p = origin + dir * best_t;
        let n = (p - sp.center).normalize_or_zero();
        let ndl = n.dot(to_sun).max(0.0);
        let half_v = (to_sun - dir).normalize_or_zero();
        let spec = n.dot(half_v).max(0.0).powf(32.0) * 0.45;
        let rim = (1.0 - n.dot(-dir).max(0.0)).powf(3.0);
        let mut hdr = sp.albedo * (0.14 + 2.2 * ndl) + Vec3::splat(spec);
        if selected == Some(sp.entity) && rim > 0.35 {
            hdr += Vec3::new(2.4, 1.8, 0.3) * rim;
        }
        let fog_sky = evaluate_sky_and_aerial_fog(dir, -to_sun, best_t, p.y, 0.008);
        return hdr.lerp(fog_sky, (1.0 - (-0.008 * best_t).exp()).clamp(0.0, 0.85));
    }

    if dir.y < -0.005 && origin.y > 0.0 {
        let t_ground = -origin.y / dir.y;
        if t_ground > 0.0 && t_ground < 120.0 {
            let gp = origin + dir * t_ground;
            let checker = ((gp.x.floor() as i32) + (gp.z.floor() as i32)).rem_euclid(2) == 0;
            let base = if checker {
                Vec3::new(0.20, 0.22, 0.26)
            } else {
                Vec3::new(0.11, 0.13, 0.16)
            };
            let in_shadow = spheres.iter().any(|sp| {
                ray_sphere_hit(gp + Vec3::Y * 0.02, to_sun, sp.center, sp.radius).is_some()
            });
            let sun_vis = if in_shadow { 0.18 } else { 1.0 };
            let ground_hdr = base * (0.18 + 1.45 * to_sun.y.max(0.0) * sun_vis);
            let fog_sky = evaluate_sky_and_aerial_fog(dir, -to_sun, t_ground, 0.0, 0.015);
            return ground_hdr.lerp(fog_sky, (1.0 - (-0.015 * t_ground).exp()).clamp(0.0, 0.9));
        }
    }

    evaluate_sky_and_aerial_fog(dir, -to_sun, 1_000.0, origin.y, 0.0)
}

/// Renders `world` + physically based sky + ground shadows + `overlays` into a tightly packed
/// `width * height * 4` sRGB RGBA8 framebuffer ready for GPU swapchain upload.
#[must_use]
pub fn render_world_rgba8_frame(
    world: &World,
    view: &PresenterViewDesc,
    overlays: &[UiOverlayQuad],
) -> Vec<u8> {
    let w = view.width.max(1);
    let h = view.height.max(1);
    let mut rgba = vec![0u8; (w as usize) * (h as usize) * 4];

    let forward = (view.camera_target - view.camera_eye).normalize_or_zero();
    let right = forward.cross(Vec3::Y).normalize_or_zero();
    let up = right.cross(forward).normalize_or_zero();
    let aspect = (w as f32) / (h as f32);
    let fov_scale = (60.0_f32.to_radians() * 0.5).tan();
    let to_sun = (-view.sun_direction).normalize_or_zero();
    let spheres = collect_scene_spheres(world);

    for py in 0..h {
        let ndc_y = 1.0 - 2.0 * ((py as f32 + 0.5) / (h as f32));
        for px in 0..w {
            let ndc_x = (2.0 * ((px as f32 + 0.5) / (w as f32)) - 1.0) * aspect;
            let dir = (forward + right * (ndc_x * fov_scale) + up * (ndc_y * fov_scale))
                .normalize_or_zero();
            let hdr = shade_ray(view.camera_eye, dir, to_sun, &spheres, view.selected_entity);
            let mapped = apply_tonemap(hdr, 0.0, TonemapOperator::AgX);
            let srgb = Vec3::new(
                mapped.x.clamp(0.0, 1.0).powf(1.0 / 2.2),
                mapped.y.clamp(0.0, 1.0).powf(1.0 / 2.2),
                mapped.z.clamp(0.0, 1.0).powf(1.0 / 2.2),
            );
            let dst = ((py * w + px) as usize) * 4;
            rgba[dst] = (srgb.x * 255.0) as u8;
            rgba[dst + 1] = (srgb.y * 255.0) as u8;
            rgba[dst + 2] = (srgb.z * 255.0) as u8;
            rgba[dst + 3] = 255;
        }
    }

    if let Some(sel) = view.selected_entity {
        if let Some(tr) = world.transforms.get(sel) {
            composite_3d_gizmo_axes_rgba8(&mut rgba, view, tr.position, 1.35);
        }
    }
    composite_ui_overlays_rgba8(&mut rgba, w, h, overlays);
    let _ = Vec2::ZERO;
    rgba
}

fn project_world_to_screen(view: &PresenterViewDesc, pt: Vec3) -> Option<(i32, i32)> {
    let w = view.width.max(1) as f32;
    let h = view.height.max(1) as f32;
    let forward = (view.camera_target - view.camera_eye).normalize_or_zero();
    let right = forward.cross(Vec3::Y).normalize_or_zero();
    let up = right.cross(forward).normalize_or_zero();
    let rel = pt - view.camera_eye;
    let cz = rel.dot(forward);
    if cz <= 0.05 {
        return None;
    }
    let aspect = w / h;
    let fov_scale = (60.0_f32.to_radians() * 0.5).tan();
    let ndc_x = rel.dot(right) / (cz * fov_scale * aspect);
    let ndc_y = rel.dot(up) / (cz * fov_scale);
    let sx = ((ndc_x * 0.5 + 0.5) * w).round() as i32;
    let sy = ((1.0 - (ndc_y * 0.5 + 0.5)) * h).round() as i32;
    Some((sx, sy))
}

fn draw_thick_line_rgba8(
    rgba: &mut [u8],
    fb_w: u32,
    fb_h: u32,
    p0: (i32, i32),
    p1: (i32, i32),
    color: [u8; 4],
) {
    let dx = (p1.0 - p0.0).abs();
    let dy = (p1.1 - p0.1).abs();
    let steps = dx.max(dy).clamp(1, 2_048);
    for step in 0..=steps {
        let t = (step as f32) / (steps as f32);
        let cx = (p0.0 as f32 + (p1.0 - p0.0) as f32 * t).round() as i32;
        let cy = (p0.1 as f32 + (p1.1 - p0.1) as f32 * t).round() as i32;
        for oy in 0..=1 {
            for ox in 0..=1 {
                let px = cx + ox;
                let py = cy + oy;
                if px >= 0 && py >= 0 && (px as u32) < fb_w && (py as u32) < fb_h {
                    let idx = ((py as u32 * fb_w + px as u32) as usize) * 4;
                    blend_pixel(rgba, idx, color);
                }
            }
        }
    }
}

/// Projects and composites interactive RGB (`X`/`Y`/`Z`) 3D gizmo axes + tip handles + axis labels
/// onto an `RGBA8` framebuffer (`TOOL-003`).
pub fn composite_3d_gizmo_axes_rgba8(
    rgba: &mut [u8],
    view: &PresenterViewDesc,
    origin_world: Vec3,
    axis_length: f32,
) {
    let w = view.width.max(1);
    let h = view.height.max(1);
    if rgba.len() < (w as usize) * (h as usize) * 4 {
        return;
    }
    let Some(orig_px) = project_world_to_screen(view, origin_world) else {
        return;
    };
    let axes = [
        (Vec3::X, [250, 72, 72, 245], b'X'),
        (Vec3::Y, [72, 236, 108, 245], b'Y'),
        (Vec3::Z, [78, 152, 255, 245], b'Z'),
    ];
    for (dir, color, label_ch) in axes {
        let tip_world = origin_world + dir * axis_length.max(0.25);
        if let Some(tip_px) = project_world_to_screen(view, tip_world) {
            draw_thick_line_rgba8(rgba, w, h, orig_px, tip_px, color);
            for hy in -2..=2 {
                for hx in -2..=2 {
                    let px = tip_px.0 + hx;
                    let py = tip_px.1 + hy;
                    if px >= 0 && py >= 0 && (px as u32) < w && (py as u32) < h {
                        blend_pixel(rgba, ((py as u32 * w + px as u32) as usize) * 4, color);
                    }
                }
            }
            let rows = glyph_5x7_rows(label_ch);
            for (ry, &mask) in rows.iter().enumerate() {
                for rx in 0..5i32 {
                    if (mask & (1 << (4 - rx))) != 0 {
                        let px = tip_px.0 + 4 + rx;
                        let py = tip_px.1 - 3 + ry as i32;
                        if px >= 0 && py >= 0 && (px as u32) < w && (py as u32) < h {
                            blend_pixel(rgba, ((py as u32 * w + px as u32) as usize) * 4, color);
                        }
                    }
                }
            }
        }
    }
}

/// Alpha-blends crisp UI panel rectangles and 5x7 ASCII labels onto an existing `width * height * 4`
/// RGBA8 framebuffer (used by both CPU fallback and live GPU `VK_KHR_ray_query` viewports).
pub fn composite_ui_overlays_rgba8(
    rgba: &mut [u8],
    width: u32,
    height: u32,
    overlays: &[UiOverlayQuad],
) {
    if rgba.len() < (width as usize) * (height as usize) * 4 {
        return;
    }
    for quad in overlays {
        draw_overlay_quad(rgba, width, height, quad);
    }
}

fn glyph_5x7_rows(ch: u8) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        b'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        b'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        b'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        b'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        b'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        b'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        b'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        b'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        b'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        b'J' => [0x07, 0x02, 0x02, 0x02, 0x12, 0x12, 0x0C],
        b'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        b'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        b'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        b'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        b'O' | b'0' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        b'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        b'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        b'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        b'S' | b'5' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        b'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        b'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        b'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        b'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        b'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        b'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        b'Z' | b'2' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        b'1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        b'3' => [0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E],
        b'4' => [0x11, 0x11, 0x11, 0x1F, 0x01, 0x01, 0x01],
        b'6' => [0x0E, 0x10, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        b'7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        b'8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        b'9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x01, 0x0E],
        b':' => [0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x00],
        b'.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x06, 0x06],
        b'-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        b'(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        b')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        b'#' => [0x0A, 0x1F, 0x0A, 0x0A, 0x1F, 0x0A, 0x00],
        _ => [0; 7],
    }
}

fn blend_pixel(rgba: &mut [u8], idx: usize, src: [u8; 4]) {
    let a = u16::from(src[3]);
    let inv = 255 - a;
    rgba[idx] = ((u16::from(src[0]) * a + u16::from(rgba[idx]) * inv) / 255) as u8;
    rgba[idx + 1] = ((u16::from(src[1]) * a + u16::from(rgba[idx + 1]) * inv) / 255) as u8;
    rgba[idx + 2] = ((u16::from(src[2]) * a + u16::from(rgba[idx + 2]) * inv) / 255) as u8;
    rgba[idx + 3] = 255;
}

fn draw_overlay_quad(rgba: &mut [u8], fb_w: u32, fb_h: u32, q: &UiOverlayQuad) {
    let x0 = q.x.min(fb_w);
    let y0 = q.y.min(fb_h);
    let x1 = q.x.saturating_add(q.width).min(fb_w);
    let y1 = q.y.saturating_add(q.height).min(fb_h);
    if x1 <= x0 || y1 <= y0 {
        return;
    }

    for py in y0..y1 {
        let border_y = py == y0 || py + 1 == y1;
        for px in x0..x1 {
            let border = border_y || px == x0 || px + 1 == x1;
            let color = if border { q.border_rgba } else { q.fill_rgba };
            blend_pixel(rgba, ((py * fb_w + px) as usize) * 4, color);
        }
    }

    let msdf = shared_msdf_atlas();
    let text_x = x0.saturating_add(6);
    let text_y = y0.saturating_add(6);
    for (ci, byte) in q.label.bytes().take(48).enumerate() {
        let cx = text_x.saturating_add((ci as u32) * 6);
        if cx + 6 >= x1 {
            break;
        }
        let upper_ch = char::from(byte.to_ascii_uppercase());
        if msdf.metrics.contains_key(&upper_ch) {
            for ry in 0..7u32 {
                let py = text_y.saturating_add(ry);
                if py >= y1 {
                    break;
                }
                let gy = (ry as f32 + 0.5) / 7.0;
                for rx in 0..5u32 {
                    let gx = (rx as f32 + 0.5) / 5.0;
                    let cov = msdf.sample_coverage(upper_ch, Vec2::new(gx, gy), 3.5);
                    if cov > 0.05 {
                        let alpha = (cov * 255.0).round() as u8;
                        let dst = ((py * fb_w + cx + rx) as usize) * 4;
                        blend_pixel(rgba, dst, [235, 242, 250, alpha]);
                    }
                }
            }
            continue;
        }
        let rows = glyph_5x7_rows(byte);
        for (ry, &mask) in rows.iter().enumerate() {
            let py = text_y.saturating_add(ry as u32);
            if py >= y1 {
                break;
            }
            for rx in 0..5u32 {
                if (mask & (1 << (4 - rx))) != 0 {
                    let dst = ((py * fb_w + cx + rx) as usize) * 4;
                    rgba[dst] = 235;
                    rgba[dst + 1] = 242;
                    rgba[dst + 2] = 250;
                    rgba[dst + 3] = 255;
                }
            }
        }
    }
}
