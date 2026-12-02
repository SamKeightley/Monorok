//! Non-Euclidean `SIM(3)` Conformal Portal Manifold (`SPEC.md PHY-020`, `REN-H17`).
//!
//! Represents portal pairs as exact conformal similarity transforms (`x' = s * R_AB * (x - p_A) + p_B`)
//! shared across ray-tracing `TLAS` ray continuation, rigid-body crossings (with `m' = s^3 * m`
//! dimensional scaling), acoustic modal pitch scaling (`f' = f / s`), and AI sightlines.

use monorok_core::{Quat, Vec2, Vec3};

/// Oriented rectangular portal aperture in 3D world space (`PHY-020`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PortalAperture {
    pub center: Vec3,
    pub rotation: Quat,
    pub half_extents: Vec2,
}

impl PortalAperture {
    #[must_use]
    pub fn new(center: Vec3, rotation: Quat, half_extents: Vec2) -> Self {
        Self {
            center,
            rotation: rotation.normalize(),
            half_extents: Vec2::new(half_extents.x.max(0.05), half_extents.y.max(0.05)),
        }
    }

    #[must_use]
    pub fn normal(&self) -> Vec3 {
        (self.rotation * Vec3::Z).normalize_or_zero()
    }

    #[must_use]
    pub fn right(&self) -> Vec3 {
        (self.rotation * Vec3::X).normalize_or_zero()
    }

    #[must_use]
    pub fn up(&self) -> Vec3 {
        (self.rotation * Vec3::Y).normalize_or_zero()
    }
}

/// Bidirectional conformal `SIM(3)` portal link (`scale_a_to_b > 0`, e.g. `2.0` = `2×` enlargement).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConformalPortalLink {
    pub aperture_a: PortalAperture,
    pub aperture_b: PortalAperture,
    pub scale_a_to_b: f32,
}

/// Transformed kinematic, mass, and acoustic properties after traversing a portal (`PHY-020`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PortalTraversalState {
    pub position: Vec3,
    pub rotation: Quat,
    pub linear_velocity: Vec3,
    pub radius_m: f32,
    pub mass_kg: f32,
    pub modal_pitch_scale: f32,
    pub cumulative_scale: f32,
}

/// Result of continuing a ray across one or more portals in [`MetricPortalManifold`] (`REN-H17`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PortalRaySegment {
    pub final_origin: Vec3,
    pub final_dir: Vec3,
    pub portals_traversed: u32,
    pub cumulative_scale: f32,
    pub total_optical_path_m: f32,
}

/// Collection of non-Euclidean `SIM(3)` portal manifolds (`PHY-020`, `REN-H17`).
#[derive(Clone, Debug, Default)]
pub struct MetricPortalManifold {
    links: Vec<ConformalPortalLink>,
}

impl MetricPortalManifold {
    #[must_use]
    pub fn new() -> Self {
        Self { links: Vec::new() }
    }

    pub fn add_portal_link(
        &mut self,
        aperture_a: PortalAperture,
        aperture_b: PortalAperture,
        scale_a_to_b: f32,
    ) -> usize {
        let id = self.links.len();
        self.links.push(ConformalPortalLink {
            aperture_a,
            aperture_b,
            scale_a_to_b: scale_a_to_b.clamp(0.0625, 16.0),
        });
        id
    }

    #[must_use]
    pub fn links(&self) -> &[ConformalPortalLink] {
        &self.links
    }

    /// Maps a local point/body crossing `aperture_a -> aperture_b` (or `b -> a` when `forward == false`),
    /// including `180°` Y turnaround so entering the front of `A` exits out the front of `B`.
    #[must_use]
    pub fn map_traversal(
        &self,
        link_id: usize,
        forward_a_to_b: bool,
        state: PortalTraversalState,
    ) -> Option<PortalTraversalState> {
        let link = self.links.get(link_id)?;
        let (src, dst, s) = if forward_a_to_b {
            (link.aperture_a, link.aperture_b, link.scale_a_to_b)
        } else {
            (link.aperture_b, link.aperture_a, 1.0 / link.scale_a_to_b)
        };

        let flip_y = Quat::from_rotation_y(std::f32::consts::PI);
        let q_rel = dst.rotation * flip_y * src.rotation.conjugate();
        let local_offset = state.position - src.center;
        let new_pos = dst.center + (q_rel * local_offset) * s;
        let new_rot = (q_rel * state.rotation).normalize();
        let new_vel = (q_rel * state.linear_velocity) * s;
        let s3 = s * s * s;

        Some(PortalTraversalState {
            position: new_pos,
            rotation: new_rot,
            linear_velocity: new_vel,
            radius_m: state.radius_m * s,
            mass_kg: state.mass_kg * s3,
            modal_pitch_scale: state.modal_pitch_scale / s,
            cumulative_scale: state.cumulative_scale * s,
        })
    }

    /// Traces a ray (`origin`, `dir`, `max_dist_m`) through up to `max_hops` portal apertures.
    #[must_use]
    pub fn trace_ray_continuation(
        &self,
        mut origin: Vec3,
        dir: Vec3,
        mut remaining_dist_m: f32,
        max_hops: u32,
    ) -> PortalRaySegment {
        let mut cur_dir = dir.normalize_or_zero();
        let mut hops = 0u32;
        let mut cum_scale = 1.0_f32;
        let mut total_path = 0.0_f32;

        while hops < max_hops && remaining_dist_m > 1.0e-4 {
            let mut best_hit: Option<(f32, usize, bool, Vec3)> = None;
            for (idx, link) in self.links.iter().enumerate() {
                for (forward, ap) in [(true, link.aperture_a), (false, link.aperture_b)] {
                    let n = ap.normal();
                    let denom = cur_dir.dot(n);
                    // Enter front face (`denom < -1e-4`):
                    if denom >= -1.0e-4 {
                        continue;
                    }
                    let t = (ap.center - origin).dot(n) / denom;
                    if t <= 1.0e-3 || t > remaining_dist_m {
                        continue;
                    }
                    let hit = origin + cur_dir * t;
                    let rel = hit - ap.center;
                    let u = rel.dot(ap.right()).abs();
                    let v = rel.dot(ap.up()).abs();
                    if u <= ap.half_extents.x
                        && v <= ap.half_extents.y
                        && best_hit.is_none_or(|(bt, _, _, _)| t < bt)
                    {
                        best_hit = Some((t, idx, forward, hit));
                    }
                }
            }

            let Some((t_hit, idx, forward, hit_pos)) = best_hit else {
                total_path += remaining_dist_m;
                break;
            };

            total_path += t_hit;
            remaining_dist_m -= t_hit;
            let Some(mapped) = self.map_traversal(
                idx,
                forward,
                PortalTraversalState {
                    position: hit_pos,
                    rotation: Quat::IDENTITY,
                    linear_velocity: cur_dir,
                    radius_m: 1.0,
                    mass_kg: 1.0,
                    modal_pitch_scale: 1.0,
                    cumulative_scale: cum_scale,
                },
            ) else {
                break;
            };
            cur_dir = mapped.linear_velocity.normalize_or_zero();
            origin = mapped.position + cur_dir * 2.0e-3;
            cum_scale = mapped.cumulative_scale;
            hops += 1;
        }

        PortalRaySegment {
            final_origin: origin,
            final_dir: cur_dir,
            portals_traversed: hops,
            cumulative_scale: cum_scale,
            total_optical_path_m: total_path,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sim3_scale_portal_doubles_size_octuples_mass_and_continues_rays() {
        let mut manifold = MetricPortalManifold::new();
        // Aperture A at z = 0 facing +Z; Aperture B at (10, 0, 0) facing +X, with 2.0x scale:
        let ap_a = PortalAperture::new(Vec3::ZERO, Quat::IDENTITY, Vec2::new(1.5, 2.0));
        let ap_b = PortalAperture::new(
            Vec3::new(10.0, 0.0, 0.0),
            Quat::from_rotation_y(std::f32::consts::FRAC_PI_2),
            Vec2::new(3.0, 4.0),
        );
        let link = manifold.add_portal_link(ap_a, ap_b, 2.0);

        // 2.0 kg sphere entering A at 3 m/s along -Z emerges from B along +X at 6 m/s and 16.0 kg!
        let out = manifold
            .map_traversal(
                link,
                true,
                PortalTraversalState {
                    position: Vec3::ZERO,
                    rotation: Quat::IDENTITY,
                    linear_velocity: Vec3::new(0.0, 0.0, -3.0),
                    radius_m: 0.25,
                    mass_kg: 2.0,
                    modal_pitch_scale: 1.0,
                    cumulative_scale: 1.0,
                },
            )
            .unwrap();
        assert!((out.mass_kg - 16.0).abs() < 1.0e-4);
        assert!((out.radius_m - 0.50).abs() < 1.0e-4);
        assert!((out.modal_pitch_scale - 0.50).abs() < 1.0e-4);
        assert!((out.linear_velocity - Vec3::new(6.0, 0.0, 0.0)).length() < 1.0e-4);

        // Ray fired from (0, 0, 4) along -Z enters A and continues out of B along +X!
        let ray = manifold.trace_ray_continuation(
            Vec3::new(0.0, 0.0, 4.0),
            Vec3::new(0.0, 0.0, -1.0),
            12.0,
            4,
        );
        assert_eq!(ray.portals_traversed, 1);
        assert!((ray.cumulative_scale - 2.0).abs() < 1.0e-4);
        assert!((ray.final_dir - Vec3::X).length() < 1.0e-4);
        assert!((ray.final_origin - Vec3::new(10.0, 0.0, 0.0)).length() < 0.02);
    }
}
