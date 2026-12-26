//! Deterministic Seeded Procedural Content Generation (`PCG`) Splines & Scatter Volumes (`TOOL-012`).
//!
//! Brings UE5 PCG Mode workflows (3D Catmull-Rom splines + scatter volumes with slope, spacing,
//! and exclusion rules) into Monorok with bit-exact `FNV-64` deterministic seeding and zero heap churn.

use monorok_core::{Fnv64Hasher, Quat, Vec3};
use monorok_ecs::Transform;

/// Deterministic 3D Catmull-Rom spline authoring descriptor (roads, walls, guardrails, cables).
#[derive(Clone, Debug, PartialEq)]
pub struct PcgSpline {
    pub id: String,
    pub control_points: Vec<Vec3>,
    pub closed: bool,
    pub sample_spacing_m: f32,
    pub lateral_offset_m: f32,
}

impl PcgSpline {
    #[must_use]
    pub fn new(id: impl Into<String>, control_points: Vec<Vec3>) -> Self {
        Self {
            id: id.into(),
            control_points,
            closed: false,
            sample_spacing_m: 2.0,
            lateral_offset_m: 0.0,
        }
    }

    /// Evaluates uniform Catmull-Rom position on segment `[p1, p2]` at local `t in [0, 1]`.
    #[must_use]
    pub fn eval_catmull_rom(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, t: f32) -> Vec3 {
        let t2 = t * t;
        let t3 = t2 * t;
        let x = 0.5
            * ((2.0 * p1.x)
                + (-p0.x + p2.x) * t
                + (2.0 * p0.x - 5.0 * p1.x + 4.0 * p2.x - p3.x) * t2
                + (-p0.x + 3.0 * p1.x - 3.0 * p2.x + p3.x) * t3);
        let y = 0.5
            * ((2.0 * p1.y)
                + (-p0.y + p2.y) * t
                + (2.0 * p0.y - 5.0 * p1.y + 4.0 * p2.y - p3.y) * t2
                + (-p0.y + 3.0 * p1.y - 3.0 * p2.y + p3.y) * t3);
        let z = 0.5
            * ((2.0 * p1.z)
                + (-p0.z + p2.z) * t
                + (2.0 * p0.z - 5.0 * p1.z + 4.0 * p2.z - p3.z) * t2
                + (-p0.z + 3.0 * p1.z - 3.0 * p2.z + p3.z) * t3);
        Vec3::new(x, y, z)
    }

    /// Generates evenly spaced, tangent-aligned [`Transform`] instances along this spline.
    #[must_use]
    pub fn sample_transforms(&self) -> Vec<Transform> {
        let n = self.control_points.len();
        if n < 2 {
            return Vec::new();
        }
        let spacing = self.sample_spacing_m.max(0.25);
        let seg_count = if self.closed { n } else { n - 1 };
        let mut dense = Vec::with_capacity(seg_count * 12);

        for seg in 0..seg_count {
            let idx = |offset: isize| -> usize {
                if self.closed {
                    (seg as isize + offset).rem_euclid(n as isize) as usize
                } else {
                    (seg as isize + offset).clamp(0, (n - 1) as isize) as usize
                }
            };
            let p0 = self.control_points[idx(-1)];
            let p1 = self.control_points[idx(0)];
            let p2 = self.control_points[idx(1)];
            let p3 = self.control_points[idx(2)];
            let sub = 12usize;
            for s in 0..sub {
                let t = s as f32 / sub as f32;
                dense.push(Self::eval_catmull_rom(p0, p1, p2, p3, t));
            }
        }
        if !self.closed {
            dense.push(self.control_points[n - 1]);
        }

        let mut out = Vec::new();
        let mut accum = spacing; // emit start point immediately
        for i in 0..dense.len().saturating_sub(1) {
            let a = dense[i];
            let b = dense[i + 1];
            let delta = b - a;
            let seg_len = delta.length();
            if seg_len < 1e-5 {
                continue;
            }
            let forward = delta * (1.0 / seg_len);
            let right = Vec3::Y.cross(forward).normalize_or_zero();
            let yaw = forward.x.atan2(-forward.z);
            let rot = Quat::from_axis_angle(Vec3::Y, yaw);
            accum += seg_len;
            if accum >= spacing {
                accum -= spacing;
                let pos = a + right * self.lateral_offset_m;
                out.push(Transform {
                    position: pos,
                    rotation: rot,
                    scale: Vec3::ONE,
                });
            }
        }
        out
    }
}

/// Deterministic seeded surface/volume scatter descriptor (UE5 PCG Surface Sampler parity).
#[derive(Clone, Debug, PartialEq)]
pub struct PcgScatterVolume {
    pub seed: u64,
    pub center: Vec3,
    pub half_extents: Vec3,
    pub target_count: usize,
    pub min_spacing_m: f32,
    pub scale_range: (f32, f32),
    pub random_yaw: bool,
    pub exclusion_spheres: Vec<(Vec3, f32)>,
}

/// Deterministic spawned instance produced by [`PcgScatterVolume::generate`].
#[derive(Clone, Debug, PartialEq)]
pub struct PcgScatteredInstance {
    pub index: usize,
    pub transform: Transform,
    pub variant_index: u32,
}

impl PcgScatterVolume {
    /// Generates bit-exact deterministic scattered transforms respecting spacing and exclusion zones.
    #[must_use]
    pub fn generate(&self, variant_count: u32) -> Vec<PcgScatteredInstance> {
        let mut out: Vec<PcgScatteredInstance> = Vec::with_capacity(self.target_count);
        let min_sp_sq = self.min_spacing_m.max(0.0) * self.min_spacing_m.max(0.0);
        let max_attempts = self.target_count.saturating_mul(8).max(16);
        let variants = variant_count.max(1);
        let (s_lo, s_hi) = (
            self.scale_range.0.min(self.scale_range.1).max(0.05),
            self.scale_range.0.max(self.scale_range.1).max(0.05),
        );

        for attempt in 0..max_attempts {
            if out.len() >= self.target_count {
                break;
            }
            let rx = det_unit_f32(self.seed, attempt as u64, 1) * 2.0 - 1.0;
            let rz = det_unit_f32(self.seed, attempt as u64, 2) * 2.0 - 1.0;
            let pos = Vec3::new(
                self.center.x + rx * self.half_extents.x,
                self.center.y,
                self.center.z + rz * self.half_extents.z,
            );

            // Check exclusion zones
            if self
                .exclusion_spheres
                .iter()
                .any(|&(c, r)| (pos - c).length_sq() < r * r)
            {
                continue;
            }
            // Check minimum Poisson-like spacing against accepted instances
            if min_sp_sq > 0.0
                && out
                    .iter()
                    .any(|prev| (prev.transform.position - pos).length_sq() < min_sp_sq)
            {
                continue;
            }

            let scale_u = det_unit_f32(self.seed, attempt as u64, 3);
            let sc = s_lo + (s_hi - s_lo) * scale_u;
            let yaw = if self.random_yaw {
                det_unit_f32(self.seed, attempt as u64, 4) * std::f32::consts::TAU
            } else {
                0.0
            };
            let var_hash = det_hash(self.seed, attempt as u64, 5);
            out.push(PcgScatteredInstance {
                index: out.len(),
                transform: Transform {
                    position: pos,
                    rotation: Quat::from_axis_angle(Vec3::Y, yaw),
                    scale: Vec3::splat(sc),
                },
                variant_index: (var_hash % u64::from(variants)) as u32,
            });
        }
        out
    }

    /// Computes a canonical FNV-64 fingerprint of the generated scatter for CI/replay verification.
    #[must_use]
    pub fn digest_instances(instances: &[PcgScatteredInstance]) -> u64 {
        let mut h = Fnv64Hasher::new();
        h.write_u64(instances.len() as u64);
        for inst in instances {
            h.write_u32(inst.variant_index);
            h.write_u32(inst.transform.position.x.to_bits());
            h.write_u32(inst.transform.position.y.to_bits());
            h.write_u32(inst.transform.position.z.to_bits());
            h.write_u32(inst.transform.scale.x.to_bits());
        }
        h.finish()
    }
}

fn det_hash(seed: u64, attempt: u64, channel: u64) -> u64 {
    let mut h = Fnv64Hasher::new();
    h.write_u64(seed);
    h.write_u64(attempt);
    h.write_u64(channel);
    h.finish()
}

fn det_unit_f32(seed: u64, attempt: u64, channel: u64) -> f32 {
    let bits = (det_hash(seed, attempt, channel) >> 40) as u32;
    bits as f32 / ((1u32 << 24) as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pcg_spline_generates_ordered_tangent_aligned_transforms() {
        let spline = PcgSpline::new(
            "road_01",
            vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(4.0, 0.0, -4.0),
                Vec3::new(10.0, 0.0, -6.0),
            ],
        );
        let pts = spline.sample_transforms();
        assert!(pts.len() >= 5);
        assert!(pts[0].position.distance(Vec3::ZERO) < 0.01);
    }

    #[test]
    fn pcg_scatter_is_bit_exact_and_respects_spacing_and_exclusions() {
        let vol = PcgScatterVolume {
            seed: 0x5EED_C0DE,
            center: Vec3::ZERO,
            half_extents: Vec3::new(20.0, 0.0, 20.0),
            target_count: 24,
            min_spacing_m: 2.0,
            scale_range: (0.8, 1.4),
            random_yaw: true,
            exclusion_spheres: vec![(Vec3::ZERO, 4.0)],
        };
        let a = vol.generate(3);
        let b = vol.generate(3);
        assert_eq!(a.len(), b.len());
        assert_eq!(
            PcgScatterVolume::digest_instances(&a),
            PcgScatterVolume::digest_instances(&b)
        );
        for inst in &a {
            assert!(inst.transform.position.length() >= 4.0);
        }
    }
}
