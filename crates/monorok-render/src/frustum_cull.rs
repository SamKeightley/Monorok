//! Backend-agnostic Safe SIMD (`F32x4` / `F32x8`) perspective camera-frustum sphere culling
//! (`REN-005`, `GEN-008`).

/// Transforms a mesh's local bounding sphere `(local_c, local_r)` by `tr` into world space
/// `[wx, wy, wz, world_radius]`.
#[cfg(all(
    feature = "shaders",
    any(
        all(
            feature = "backend-vulkan",
            any(target_os = "windows", target_os = "linux")
        ),
        all(feature = "backend-dx12", target_os = "windows")
    )
))]
pub(crate) fn transform_local_sphere(
    tr: &monorok_ecs::Transform,
    local_c: monorok_math::Vec3,
    local_r: f32,
) -> [f32; 4] {
    let sv = monorok_math::Vec3::new(
        local_c.x * tr.scale.x,
        local_c.y * tr.scale.y,
        local_c.z * tr.scale.z,
    );
    let qv = monorok_math::Vec3::new(tr.rotation.x, tr.rotation.y, tr.rotation.z);
    let t = qv.cross(sv) * 2.0;
    let wc = tr.position + sv + t * tr.rotation.w + qv.cross(t);
    let max_sc = tr
        .scale
        .x
        .abs()
        .max(tr.scale.y.abs())
        .max(tr.scale.z.abs())
        .max(0.01);
    [wc.x, wc.y, wc.z, local_r * max_sc]
}

/// 4-wide Safe SIMD (`F32x4`) perspective camera-frustum sphere culler (`REN-005`, `GEN-008`).
///
/// Tests `centers_and_radii` (`[cx, cy, cz, world_radius]`) against the exact 5-plane infinite
/// Reverse-Z view frustum `(camera_eye, camera_fwd, camera_right, camera_up, tan_half_fov_y, aspect, near_z)`
/// in 4-wide `XMM`/`NEON` batches, writing visibility flags into `out_visible` (`0` steady-state
/// heap allocations) and returning the number of culled spheres.
#[allow(clippy::too_many_arguments)]
pub fn cull_spheres_perspective_simd4(
    centers_and_radii: &[[f32; 4]],
    camera_eye: monorok_math::Vec3,
    camera_fwd: monorok_math::Vec3,
    camera_right: monorok_math::Vec3,
    camera_up: monorok_math::Vec3,
    tan_half_fov_y: f32,
    aspect: f32,
    near_z: f32,
    out_visible: &mut Vec<bool>,
) -> u32 {
    use monorok_math::F32x4;

    out_visible.clear();
    out_visible.reserve(centers_and_radii.len());
    if centers_and_radii.is_empty() {
        return 0;
    }

    let tan_y = tan_half_fov_y.max(1e-3);
    let tan_x = (tan_y * aspect.max(1e-3)).max(1e-3);
    let sec_x = (1.0 + tan_x * tan_x).sqrt();
    let sec_y = (1.0 + tan_y * tan_y).sqrt();

    let eye_x = F32x4::splat(camera_eye.x);
    let eye_y = F32x4::splat(camera_eye.y);
    let eye_z = F32x4::splat(camera_eye.z);
    let rx = F32x4::splat(camera_right.x);
    let ry = F32x4::splat(camera_right.y);
    let rz = F32x4::splat(camera_right.z);
    let ux = F32x4::splat(camera_up.x);
    let uy = F32x4::splat(camera_up.y);
    let uz = F32x4::splat(camera_up.z);
    let fx = F32x4::splat(camera_fwd.x);
    let fy = F32x4::splat(camera_fwd.y);
    let fz = F32x4::splat(camera_fwd.z);
    let v_tan_x = F32x4::splat(tan_x);
    let v_tan_y = F32x4::splat(tan_y);
    let v_sec_x = F32x4::splat(sec_x);
    let v_sec_y = F32x4::splat(sec_y);

    let mut culled = 0u32;
    let chunks = centers_and_radii.chunks_exact(4);
    let rem = chunks.remainder();

    for c in chunks {
        let px = F32x4::new(c[0][0], c[1][0], c[2][0], c[3][0]) - eye_x;
        let py = F32x4::new(c[0][1], c[1][1], c[2][1], c[3][1]) - eye_y;
        let pz = F32x4::new(c[0][2], c[1][2], c[2][2], c[3][2]) - eye_z;
        let rad = F32x4::new(c[0][3], c[1][3], c[2][3], c[3][3]);

        let cam_x = (px * rx + py * ry + pz * rz).abs();
        let cam_y = (px * ux + py * uy + pz * uz).abs();
        let cam_z = px * fx + py * fy + pz * fz;

        let z_plus_r = (cam_z + rad).to_array();
        let x_slack = (cam_z * v_tan_x + rad * v_sec_x - cam_x).to_array();
        let y_slack = (cam_z * v_tan_y + rad * v_sec_y - cam_y).to_array();

        for lane in 0..4 {
            let vis = z_plus_r[lane] >= near_z && x_slack[lane] >= 0.0 && y_slack[lane] >= 0.0;
            out_visible.push(vis);
            if !vis {
                culled += 1;
            }
        }
    }

    for s in rem {
        let rel = monorok_math::Vec3::new(s[0], s[1], s[2]) - camera_eye;
        let r = s[3];
        let cx = rel.dot(camera_right).abs();
        let cy = rel.dot(camera_up).abs();
        let cz = rel.dot(camera_fwd);
        let vis =
            (cz + r) >= near_z && cx <= (cz * tan_x + r * sec_x) && cy <= (cz * tan_y + r * sec_y);
        out_visible.push(vis);
        if !vis {
            culled += 1;
        }
    }
    culled
}

/// 8-wide Safe SIMD (`F32x8` 256-bit `AVX2+FMA`) perspective camera-frustum sphere culler (`REN-005`, `GEN-008`).
#[allow(clippy::too_many_arguments)]
pub fn cull_spheres_perspective_simd8(
    centers_and_radii: &[[f32; 4]],
    camera_eye: monorok_math::Vec3,
    camera_fwd: monorok_math::Vec3,
    camera_right: monorok_math::Vec3,
    camera_up: monorok_math::Vec3,
    tan_half_fov_y: f32,
    aspect: f32,
    near_z: f32,
    out_visible: &mut Vec<bool>,
) -> u32 {
    use monorok_math::F32x8;

    out_visible.clear();
    out_visible.reserve(centers_and_radii.len());
    if centers_and_radii.is_empty() {
        return 0;
    }

    let tan_y = tan_half_fov_y.max(1e-3);
    let tan_x = (tan_y * aspect.max(1e-3)).max(1e-3);
    let sec_x = (1.0 + tan_x * tan_x).sqrt();
    let sec_y = (1.0 + tan_y * tan_y).sqrt();

    let eye_x = F32x8::splat(camera_eye.x);
    let eye_y = F32x8::splat(camera_eye.y);
    let eye_z = F32x8::splat(camera_eye.z);
    let rx = F32x8::splat(camera_right.x);
    let ry = F32x8::splat(camera_right.y);
    let rz = F32x8::splat(camera_right.z);
    let ux = F32x8::splat(camera_up.x);
    let uy = F32x8::splat(camera_up.y);
    let uz = F32x8::splat(camera_up.z);
    let fx = F32x8::splat(camera_fwd.x);
    let fy = F32x8::splat(camera_fwd.y);
    let fz = F32x8::splat(camera_fwd.z);
    let v_tan_x = F32x8::splat(tan_x);
    let v_tan_y = F32x8::splat(tan_y);
    let v_sec_x = F32x8::splat(sec_x);
    let v_sec_y = F32x8::splat(sec_y);
    let v_near = F32x8::splat(near_z);

    let mut culled = 0u32;
    let chunks = centers_and_radii.chunks_exact(8);
    let rem = chunks.remainder();

    for c in chunks {
        let px = F32x8::new(
            c[0][0], c[1][0], c[2][0], c[3][0], c[4][0], c[5][0], c[6][0], c[7][0],
        ) - eye_x;
        let py = F32x8::new(
            c[0][1], c[1][1], c[2][1], c[3][1], c[4][1], c[5][1], c[6][1], c[7][1],
        ) - eye_y;
        let pz = F32x8::new(
            c[0][2], c[1][2], c[2][2], c[3][2], c[4][2], c[5][2], c[6][2], c[7][2],
        ) - eye_z;
        let rad = F32x8::new(
            c[0][3], c[1][3], c[2][3], c[3][3], c[4][3], c[5][3], c[6][3], c[7][3],
        );

        let cam_x = px.mul_add(rx, py.mul_add(ry, pz * rz)).abs();
        let cam_y = px.mul_add(ux, py.mul_add(uy, pz * uz)).abs();
        let cam_z = px.mul_add(fx, py.mul_add(fy, pz * fz));

        let m_z = (cam_z + rad - v_near).non_negative_mask();
        let m_x = (cam_z.mul_add(v_tan_x, rad * v_sec_x) - cam_x).non_negative_mask();
        let m_y = (cam_z.mul_add(v_tan_y, rad * v_sec_y) - cam_y).non_negative_mask();
        let vis_mask = m_z & m_x & m_y;

        for lane in 0..8 {
            let vis = (vis_mask & (1u8 << lane)) != 0;
            out_visible.push(vis);
            if !vis {
                culled += 1;
            }
        }
    }

    for s in rem {
        let rel = monorok_math::Vec3::new(s[0], s[1], s[2]) - camera_eye;
        let r = s[3];
        let cx = rel.dot(camera_right).abs();
        let cy = rel.dot(camera_up).abs();
        let cz = rel.dot(camera_fwd);
        let vis =
            (cz + r) >= near_z && cx <= (cz * tan_x + r * sec_x) && cy <= (cz * tan_y + r * sec_y);
        out_visible.push(vis);
        if !vis {
            culled += 1;
        }
    }
    culled
}

#[cfg(test)]
mod tests {
    use super::*;
    use monorok_math::Vec3;

    #[test]
    fn simd4_perspective_frustum_culler_accepts_in_view_and_rejects_outside() {
        let spheres = [
            [0.0, 0.0, -5.0, 0.5],   // directly in front -> visible
            [0.0, 0.0, 5.0, 0.5],    // behind camera -> culled
            [25.0, 0.0, -5.0, 0.5],  // far right of 60 deg FOV -> culled
            [0.0, 20.0, -5.0, 0.5],  // far above 60 deg FOV -> culled
            [1.2, -0.8, -6.0, 1.0],  // inside frustum -> visible
            [-30.0, 0.0, -4.0, 0.4], // remainder lane outside left -> culled
        ];
        let mut vis = Vec::new();
        let culled = cull_spheres_perspective_simd4(
            &spheres,
            Vec3::ZERO,
            Vec3::NEG_Z,
            Vec3::X,
            Vec3::Y,
            (60.0_f32.to_radians() * 0.5).tan(),
            16.0 / 9.0,
            0.04,
            &mut vis,
        );
        assert_eq!(vis, vec![true, false, false, false, true, false]);
        assert_eq!(culled, 4);

        let spheres10 = [
            [0.0, 0.0, -5.0, 0.5],
            [0.0, 0.0, 5.0, 0.5],
            [25.0, 0.0, -5.0, 0.5],
            [0.0, 20.0, -5.0, 0.5],
            [1.2, -0.8, -6.0, 1.0],
            [-30.0, 0.0, -4.0, 0.4],
            [0.5, 0.5, -10.0, 0.3],
            [-0.5, -0.5, -8.0, 0.3],
            [0.0, 0.0, 2.0, 0.1],
            [0.2, -0.2, -3.0, 0.2],
        ];
        let mut vis4 = Vec::new();
        let mut vis8 = Vec::new();
        let c4 = cull_spheres_perspective_simd4(
            &spheres10,
            Vec3::ZERO,
            Vec3::NEG_Z,
            Vec3::X,
            Vec3::Y,
            (60.0_f32.to_radians() * 0.5).tan(),
            16.0 / 9.0,
            0.04,
            &mut vis4,
        );
        let c8 = cull_spheres_perspective_simd8(
            &spheres10,
            Vec3::ZERO,
            Vec3::NEG_Z,
            Vec3::X,
            Vec3::Y,
            (60.0_f32.to_radians() * 0.5).tan(),
            16.0 / 9.0,
            0.04,
            &mut vis8,
        );
        assert_eq!(c4, c8);
        assert_eq!(vis4, vis8);
    }
}
