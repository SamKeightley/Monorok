//! Eikonal Atmospheric & Dense-Gas Refractive Mirage Ray Tracer (`SPEC.md REN-H21`).
//!
//! Integrates `d/ds(n * r_hat) = grad(n)` across Gladstone–Dale thermal & gas-density refractive
//! index fields (`n = 1 + K_GD * rho(T, P)`), producing inferior hot-ground mirages (concealing
//! prone scouts), cold-inversion `Fata Morgana` horizon looming, and invisible-gas laser deflection.

use monorok_math::Vec3;

/// Curved Eikonal ray integration result (`REN-H21`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RefractedRayResult {
    pub final_position: Vec3,
    pub final_direction: Vec3,
    pub angular_deflection_mrad: f32,
    pub total_optical_path_m: f32,
    pub mirage_concealed_ground: bool,
}

/// Continuous thermal-layer + localized dense-gas plume refractive gradient field (`REN-H21`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MirageRefractiveGradient {
    pub ambient_kelvin: f32,
    /// Ground boundary temperature excess (`+55 K` hot lava/asphalt inferior mirage; `-25 K` arctic inversion).
    pub surface_delta_kelvin: f32,
    pub boundary_scale_height_m: f32,
    pub gas_pocket_center: Option<Vec3>,
    pub gas_pocket_radius_m: f32,
    /// Excess refractive index `(n - 1)` inside dense gas pocket (e.g. `0.00078` for heavy `SF6`).
    pub gas_pocket_dn: f32,
}

impl Default for MirageRefractiveGradient {
    fn default() -> Self {
        Self {
            ambient_kelvin: 295.0,
            surface_delta_kelvin: 55.0,
            boundary_scale_height_m: 0.45,
            gas_pocket_center: None,
            gas_pocket_radius_m: 1.5,
            gas_pocket_dn: 0.0,
        }
    }
}

impl MirageRefractiveGradient {
    /// Evaluates refractive index `n(pos)` via Gladstone–Dale (`n - 1 ~ 0.000293 * (273.15 / T)` + gas plume).
    #[must_use]
    pub fn sample_ior(&self, pos: Vec3) -> f32 {
        let h = pos.y.max(0.0);
        let decay = (-h / self.boundary_scale_height_m.max(0.05)).exp();
        let local_t = (self.ambient_kelvin + self.surface_delta_kelvin * decay).max(50.0);
        let mut dn = 0.000_293 * (273.15 / local_t);
        if let Some(c) = self.gas_pocket_center {
            let r2 = (pos - c).length_sq();
            let sig2 = (self.gas_pocket_radius_m * self.gas_pocket_radius_m).max(0.05);
            dn += self.gas_pocket_dn * (-r2 / sig2).exp();
        }
        1.0 + dn
    }

    /// Central-difference `grad(n)` in `m^-1`.
    #[must_use]
    pub fn sample_grad_ior(&self, pos: Vec3) -> Vec3 {
        let eps = 0.02_f32;
        let inv_2e = 0.5 / eps;
        Vec3::new(
            (self.sample_ior(pos + Vec3::X * eps) - self.sample_ior(pos - Vec3::X * eps)) * inv_2e,
            (self.sample_ior(pos + Vec3::Y * eps) - self.sample_ior(pos - Vec3::Y * eps)) * inv_2e,
            (self.sample_ior(pos + Vec3::Z * eps) - self.sample_ior(pos - Vec3::Z * eps)) * inv_2e,
        )
    }

    /// Traces an Eikonal curved optical/laser ray over `distance_m` in `steps` increments.
    #[must_use]
    pub fn trace_eikonal_ray(
        &self,
        origin: Vec3,
        initial_dir: Vec3,
        distance_m: f32,
        steps: u32,
    ) -> RefractedRayResult {
        let n_steps = steps.max(4);
        let ds = distance_m.max(0.01) / (n_steps as f32);
        let d0 = initial_dir.normalize_or_zero();
        let mut pos = origin;
        let mut dir = d0;
        let mut opt_path = 0.0_f32;
        let mut grazed_mirage = false;

        for _ in 0..n_steps {
            let n = self.sample_ior(pos);
            let grad_n = self.sample_grad_ior(pos);
            // Transverse gradient component `grad_perp = grad(n) - dir * dot(dir, grad(n))` bends ray:
            // Amplified optical visibility scale (`80x` atmospheric compression for playable 50..200m arenas)
            let grad_perp = grad_n - dir * dir.dot(grad_n);
            let prev_y = dir.y;
            dir = (dir + (grad_perp / n.max(1.0)) * (ds * 80.0)).normalize_or_zero();
            if prev_y < 0.0 && dir.y > 0.0 && pos.y < 1.0 {
                grazed_mirage = true;
            }
            pos += dir * ds;
            opt_path += n * ds;
        }

        let cos_ang = d0.dot(dir).clamp(-1.0, 1.0);
        let mrad = cos_ang.acos() * 1_000.0;
        RefractedRayResult {
            final_position: pos,
            final_direction: dir,
            angular_deflection_mrad: mrad,
            total_optical_path_m: opt_path,
            mirage_concealed_ground: grazed_mirage || (dir.y > d0.y + 0.002),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hot_ground_bends_grazing_rays_upward_and_invisible_gas_deflects_laser_beam() {
        // 1. Hot lava/asphalt (+75 K) bends grazing sightlines upward (inferior sky mirage!):
        let hot = MirageRefractiveGradient {
            ambient_kelvin: 295.0,
            surface_delta_kelvin: 75.0,
            boundary_scale_height_m: 0.40,
            ..MirageRefractiveGradient::default()
        };
        let grazing = hot.trace_eikonal_ray(
            Vec3::new(0.0, 0.25, 0.0),
            Vec3::new(0.0, -0.003, -1.0),
            80.0,
            64,
        );
        assert!(grazing.final_direction.y > -0.003);
        assert!(grazing.mirage_concealed_ground);

        // 2. Dense invisible SF6 gas pocket off-axis at (0.6, 1.2, -10.0) deflects security laser!
        let gas = MirageRefractiveGradient {
            surface_delta_kelvin: 0.0,
            gas_pocket_center: Some(Vec3::new(0.6, 1.2, -10.0)),
            gas_pocket_radius_m: 1.2,
            gas_pocket_dn: 0.0012,
            ..MirageRefractiveGradient::default()
        };
        let laser = gas.trace_eikonal_ray(
            Vec3::new(0.0, 1.2, 0.0),
            Vec3::new(0.0, 0.0, -1.0),
            20.0,
            48,
        );
        assert!(laser.angular_deflection_mrad > 0.5);
        assert!(laser.final_position.x > 0.005); // Pulled toward high-index gas core (+X)!
    }
}
