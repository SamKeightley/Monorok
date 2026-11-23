//! 3D camera-facing & cylindrical Y-axis-locked sprite billboards (`Daggerfall` NPCs, monsters,
//! foliage & retro props) with 8-way directional viewing-angle selection and mirroring.

use monorok_core::{Vec2, Vec3};

/// Orientation constraint applied when expanding a 3D world-space billboard quad.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BillboardLockMode {
    /// Rotates freely in 3D to face the camera eye (`sparks`, `coronas`, `magic orbs`).
    SphericalCameraFacing,
    /// Locks vertical axis strictly to `+Y` (`Daggerfall` NPCs, monsters, trees, torches) so
    /// sprites never tilt backward when pitching the camera steep up or down.
    CylindricalYAxis,
}

/// Generated 3D world-space vertex of an oriented billboard quad.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Billboard3dVertex {
    pub position: Vec3,
    pub normal: Vec3,
    pub uv: Vec2,
}

/// Selects the 8-way directional sprite sector (`0..8`, where `0` = front facing viewer,
/// `2` = right profile, `4` = back, `6` = left profile) plus `(mirrored_5way_index, flip_u)`
/// for classic 5-angle mirrored sprite sheets (`Daggerfall` / `Doom` convention).
#[must_use]
pub fn select_8way_sprite_angle(
    entity_forward_xz: Vec3,
    entity_to_camera_xz: Vec3,
) -> (u8, u8, bool) {
    let fwd = Vec2::new(entity_forward_xz.x, entity_forward_xz.z).normalize_or_zero();
    let to_cam = Vec2::new(entity_to_camera_xz.x, entity_to_camera_xz.z).normalize_or_zero();
    if fwd.length_sq() < 1e-6 || to_cam.length_sq() < 1e-6 {
        return (0, 0, false);
    }
    // Signed angle in `[-PI, PI]` from `entity_forward` around `+Y` to `to_camera`.
    let dot = fwd.dot(to_cam).clamp(-1.0, 1.0);
    let det = fwd.x * to_cam.y - fwd.y * to_cam.x;
    let mut angle = det.atan2(dot);
    if angle < 0.0 {
        angle += std::f32::consts::TAU;
    }
    let sector_8 =
        (((angle + std::f32::consts::FRAC_PI_8) / std::f32::consts::FRAC_PI_4).floor() as u8) & 7;
    // Map `0..8` onto 5 unique sheets (`0..=4`) + horizontal UV mirror flag for sectors `5, 6, 7`.
    let (sheet_5, flip_u) = match sector_8 {
        0 => (0, false),
        1 => (1, false),
        2 => (2, false),
        3 => (3, false),
        4 => (4, false),
        5 => (3, true),
        6 => (2, true),
        _ => (1, true),
    };
    (sector_8, sheet_5, flip_u)
}

/// Expands a bottom-anchored or center-anchored 3D billboard quad `[BL, BR, TR, TL]`.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn build_3d_billboard_quad(
    anchor_world_pos: Vec3,
    size: Vec2,
    bottom_anchored: bool,
    lock_mode: BillboardLockMode,
    camera_eye: Vec3,
    camera_up: Vec3,
    uv_min: Vec2,
    uv_max: Vec2,
    flip_horizontal_uv: bool,
) -> [Billboard3dVertex; 4] {
    let to_cam = camera_eye - anchor_world_pos;
    let (right, up, normal) = match lock_mode {
        BillboardLockMode::CylindricalYAxis => {
            let flat_n = Vec3::new(to_cam.x, 0.0, to_cam.z);
            let n = if flat_n.length_sq() > 1e-6 {
                flat_n.normalize_or_zero()
            } else {
                Vec3::Z
            };
            let r = Vec3::Y.cross(n).normalize_or_zero();
            (r, Vec3::Y, n)
        }
        BillboardLockMode::SphericalCameraFacing => {
            let n = if to_cam.length_sq() > 1e-6 {
                to_cam.normalize_or_zero()
            } else {
                Vec3::Z
            };
            let ref_up = if camera_up.length_sq() > 1e-6 {
                camera_up.normalize_or_zero()
            } else {
                Vec3::Y
            };
            let r = ref_up.cross(n).normalize_or_zero();
            let u = n.cross(r).normalize_or_zero();
            (r, u, n)
        }
    };

    let half_w = size.x * 0.5;
    let (y_bot, y_top) = if bottom_anchored {
        (0.0, size.y)
    } else {
        (-size.y * 0.5, size.y * 0.5)
    };
    let (u0, u1) = if flip_horizontal_uv {
        (uv_max.x, uv_min.x)
    } else {
        (uv_min.x, uv_max.x)
    };

    [
        Billboard3dVertex {
            position: anchor_world_pos - right * half_w + up * y_bot,
            normal,
            uv: Vec2::new(u0, uv_max.y),
        },
        Billboard3dVertex {
            position: anchor_world_pos + right * half_w + up * y_bot,
            normal,
            uv: Vec2::new(u1, uv_max.y),
        },
        Billboard3dVertex {
            position: anchor_world_pos + right * half_w + up * y_top,
            normal,
            uv: Vec2::new(u1, uv_min.y),
        },
        Billboard3dVertex {
            position: anchor_world_pos - right * half_w + up * y_top,
            normal,
            uv: Vec2::new(u0, uv_min.y),
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn select_8way_sprite_angle_and_cylindrical_billboard_lock_vertical_axis() {
        // Entity faces +Z (`(0, 0, 1)`).
        let fwd = Vec3::Z;
        assert_eq!(select_8way_sprite_angle(fwd, Vec3::Z), (0, 0, false));
        assert_eq!(select_8way_sprite_angle(fwd, Vec3::NEG_Z), (4, 4, false));
        let (sec_r, sh_r, flip_r) = select_8way_sprite_angle(fwd, Vec3::X);
        let (sec_l, sh_l, flip_l) = select_8way_sprite_angle(fwd, Vec3::NEG_X);
        assert_eq!(sh_r, 2);
        assert_eq!(sh_l, 2);
        assert_ne!(sec_r, sec_l);
        assert_ne!(flip_r, flip_l);

        // Steep overhead camera (`y = 20`) with `CylindricalYAxis` must keep quad upright (`y in [0, 2]`, constant `z`)!
        let quad = build_3d_billboard_quad(
            Vec3::ZERO,
            Vec2::new(1.5, 2.0),
            true,
            BillboardLockMode::CylindricalYAxis,
            Vec3::new(0.0, 20.0, 5.0),
            Vec3::Y,
            Vec2::ZERO,
            Vec2::ONE,
            true,
        );
        assert!((quad[0].position.y - 0.0).abs() < 1e-5);
        assert!((quad[2].position.y - 2.0).abs() < 1e-5);
        assert!((quad[0].position.z - quad[2].position.z).abs() < 1e-5);
        assert!((quad[0].uv.x - 1.0).abs() < 1e-5 && (quad[1].uv.x - 0.0).abs() < 1e-5);
    }
}
