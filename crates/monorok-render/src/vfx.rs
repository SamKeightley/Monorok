//! Deterministic CPU & GPU-Compute Particle + Trail Ribbon VFX System (`vfx_particles.slang`).
//!
//! Features:
//! - Divergence-free 3D trigonometric curl-noise turbulence (`eval_curl_noise_3d`).
//! - Pre-allocated zero-steady-state-allocation particle pool with `DeterministicRng` emission.
//! - Gravity, aerodynamic drag, ground/plane bounce collisions, and color/size-over-lifetime curves.
//! - Camera-facing velocity-stretched billboard quads (`build_billboard_quads`) & continuous trail
//!   ribbon strips (`build_ribbon_strip`).
//! - `#[repr(C, align(16))]` `GpuVfxSimUniforms` & `GpuVfxParticle` contracts matching
//!   `shaders/vfx_particles.slang` (`SHD-004`).

use std::mem::size_of;

use monorok_core::{DeterministicRng, Vec2, Vec3};

/// 48-byte `#[repr(C, align(16))]` simulation uniform matching `struct GpuVfxSimUniforms`
/// in `shaders/vfx_particles.slang`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuVfxSimUniforms {
    pub gravity: [f32; 3],
    pub dt_sec: f32,
    pub emitter_origin: [f32; 3],
    pub drag: f32,
    pub curl_strength: f32,
    pub curl_frequency: f32,
    pub floor_y: f32,
    pub restitution: f32,
}

/// 32-byte `#[repr(C, align(16))]` GPU particle record matching `struct GpuVfxParticle`
/// in `shaders/vfx_particles.slang`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuVfxParticle {
    pub position: [f32; 3],
    pub age_sec: f32,
    pub velocity: [f32; 3],
    pub lifetime_sec: f32,
}

const _: () = {
    assert!(size_of::<GpuVfxSimUniforms>() == 48);
    assert!(size_of::<GpuVfxParticle>() == 32);
};

/// Evaluates analytical divergence-free 3D curl noise `∇ × A(p)` (`div == 0`) for smoke/spark turbulence.
#[must_use]
pub fn eval_curl_noise_3d(pos: Vec3, frequency: f32) -> Vec3 {
    let q = pos * frequency.max(0.01);
    Vec3::new(
        q.y.cos() - q.z.cos(),
        q.z.cos() - q.x.cos(),
        q.x.cos() - q.y.cos(),
    )
}

/// Declarative emitter configuration for [`VfxSimulation`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParticleEmitterDesc {
    pub origin: Vec3,
    pub emit_direction: Vec3,
    pub spread_cone_rad: f32,
    pub spawn_rate_hz: f32,
    pub initial_speed_min: f32,
    pub initial_speed_max: f32,
    pub lifetime_sec: f32,
    pub gravity: Vec3,
    pub drag: f32,
    pub curl_strength: f32,
    pub curl_frequency: f32,
    pub collision_floor_y: Option<f32>,
    pub restitution: f32,
    pub start_size: f32,
    pub end_size: f32,
    pub velocity_stretch: f32,
    pub start_color: [f32; 4],
    pub end_color: [f32; 4],
}

impl Default for ParticleEmitterDesc {
    fn default() -> Self {
        Self {
            origin: Vec3::ZERO,
            emit_direction: Vec3::Y,
            spread_cone_rad: 0.35,
            spawn_rate_hz: 120.0,
            initial_speed_min: 3.0,
            initial_speed_max: 6.5,
            lifetime_sec: 1.5,
            gravity: Vec3::new(0.0, -6.5, 0.0),
            drag: 0.45,
            curl_strength: 2.2,
            curl_frequency: 1.4,
            collision_floor_y: Some(0.0),
            restitution: 0.45,
            start_size: 0.12,
            end_size: 0.02,
            velocity_stretch: 0.06,
            start_color: [1.0, 0.72, 0.25, 1.0],
            end_color: [0.85, 0.18, 0.05, 0.0],
        }
    }
}

/// Generated VFX vertex for camera-aligned billboards and trail ribbons.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VfxBillboardVertex {
    pub position: Vec3,
    pub uv: Vec2,
    pub color: [f32; 4],
}

#[derive(Clone, Copy, Debug)]
struct LiveParticle {
    position: Vec3,
    velocity: Vec3,
    age_sec: f32,
    lifetime_sec: f32,
}

/// Deterministic particle & ribbon simulator with GPU compute export (`shaders/vfx_particles.slang`).
#[derive(Clone, Debug)]
pub struct VfxSimulation {
    pub emitter: ParticleEmitterDesc,
    particles: Vec<LiveParticle>,
    max_particles: usize,
    spawn_accum: f32,
    rng: DeterministicRng,
}

impl VfxSimulation {
    #[must_use]
    pub fn with_capacity(max_particles: usize, seed: u32, emitter: ParticleEmitterDesc) -> Self {
        let cap = max_particles.max(1);
        Self {
            emitter,
            particles: Vec::with_capacity(cap),
            max_particles: cap,
            spawn_accum: 0.0,
            rng: DeterministicRng::new(seed),
        }
    }

    #[must_use]
    pub fn active_count(&self) -> usize {
        self.particles.len()
    }

    /// Emits an immediate burst of `count` particles (e.g. impact sparks / explosion).
    pub fn emit_burst(&mut self, count: usize) {
        let base_dir = self.emitter.emit_direction.normalize_or_zero();
        let up_dir = if base_dir == Vec3::ZERO {
            Vec3::Y
        } else {
            base_dir
        };
        let tangent = if up_dir.y.abs() < 0.98 {
            up_dir.cross(Vec3::Y).normalize_or_zero()
        } else {
            up_dir.cross(Vec3::X).normalize_or_zero()
        };
        let bitangent = up_dir.cross(tangent).normalize_or_zero();

        let unit_f32 =
            |rng: &mut DeterministicRng| -> f32 { (rng.next_u32() as f32) / (u32::MAX as f32) };
        for _ in 0..count {
            if self.particles.len() >= self.max_particles {
                break;
            }
            let r1 = unit_f32(&mut self.rng) * 2.0 - 1.0;
            let r2 = unit_f32(&mut self.rng) * 2.0 - 1.0;
            let r_spd = unit_f32(&mut self.rng);
            let spread = self.emitter.spread_cone_rad;
            let dir =
                (up_dir + tangent * (r1 * spread) + bitangent * (r2 * spread)).normalize_or_zero();
            let speed = self.emitter.initial_speed_min
                + (self.emitter.initial_speed_max - self.emitter.initial_speed_min) * r_spd;
            self.particles.push(LiveParticle {
                position: self.emitter.origin,
                velocity: dir * speed,
                age_sec: 0.0,
                lifetime_sec: self.emitter.lifetime_sec.max(0.02),
            });
        }
    }

    /// Advances continuous spawning, curl-noise turbulence, drag, gravity, and floor collisions by `dt_sec`.
    pub fn step(&mut self, dt_sec: f32) {
        let dt = dt_sec.max(0.0);
        if dt == 0.0 {
            return;
        }
        self.spawn_accum += self.emitter.spawn_rate_hz.max(0.0) * dt;
        let to_spawn = self.spawn_accum.floor() as usize;
        self.spawn_accum -= to_spawn as f32;
        if to_spawn > 0 {
            self.emit_burst(to_spawn);
        }

        let grav = self.emitter.gravity;
        let drag_factor = (1.0 - self.emitter.drag.max(0.0) * dt).max(0.0);
        let curl_s = self.emitter.curl_strength;
        let curl_f = self.emitter.curl_frequency;
        let floor_opt = self.emitter.collision_floor_y;
        let rest = self.emitter.restitution.clamp(0.0, 1.0);

        self.particles.retain_mut(|p| {
            p.age_sec += dt;
            if p.age_sec >= p.lifetime_sec {
                return false;
            }
            let curl = eval_curl_noise_3d(p.position, curl_f) * curl_s;
            p.velocity = (p.velocity + (grav + curl) * dt) * drag_factor;
            p.position += p.velocity * dt;
            if let Some(fy) = floor_opt {
                if p.position.y < fy {
                    p.position.y = fy;
                    if p.velocity.y < 0.0 {
                        p.velocity.y = -p.velocity.y * rest;
                    }
                }
            }
            true
        });
    }

    /// Exports `#[repr(C, align(16))]` GPU uniforms + particle slice for `shaders/vfx_particles.slang`.
    #[must_use]
    pub fn to_gpu_buffers(&self, dt_sec: f32) -> (GpuVfxSimUniforms, Vec<GpuVfxParticle>) {
        let uniforms = GpuVfxSimUniforms {
            gravity: [
                self.emitter.gravity.x,
                self.emitter.gravity.y,
                self.emitter.gravity.z,
            ],
            dt_sec,
            emitter_origin: [
                self.emitter.origin.x,
                self.emitter.origin.y,
                self.emitter.origin.z,
            ],
            drag: self.emitter.drag,
            curl_strength: self.emitter.curl_strength,
            curl_frequency: self.emitter.curl_frequency,
            floor_y: self.emitter.collision_floor_y.unwrap_or(-10_000.0),
            restitution: self.emitter.restitution,
        };
        let gpu_particles = self
            .particles
            .iter()
            .map(|p| GpuVfxParticle {
                position: [p.position.x, p.position.y, p.position.z],
                age_sec: p.age_sec,
                velocity: [p.velocity.x, p.velocity.y, p.velocity.z],
                lifetime_sec: p.lifetime_sec,
            })
            .collect();
        (uniforms, gpu_particles)
    }

    /// Generates 4-vertex camera-facing, velocity-stretched billboard quads (2 triangles = 6 indices/particle).
    pub fn build_billboard_quads(
        &self,
        camera_eye: Vec3,
        out_vertices: &mut Vec<VfxBillboardVertex>,
        out_indices: &mut Vec<u32>,
    ) {
        out_vertices.clear();
        out_indices.clear();
        out_vertices.reserve(self.particles.len() * 4);
        out_indices.reserve(self.particles.len() * 6);

        for p in &self.particles {
            let t = (p.age_sec / p.lifetime_sec).clamp(0.0, 1.0);
            let full_size =
                self.emitter.start_size + (self.emitter.end_size - self.emitter.start_size) * t;
            let half_size = full_size * 0.5;
            let color = [
                self.emitter.start_color[0]
                    + (self.emitter.end_color[0] - self.emitter.start_color[0]) * t,
                self.emitter.start_color[1]
                    + (self.emitter.end_color[1] - self.emitter.start_color[1]) * t,
                self.emitter.start_color[2]
                    + (self.emitter.end_color[2] - self.emitter.start_color[2]) * t,
                self.emitter.start_color[3]
                    + (self.emitter.end_color[3] - self.emitter.start_color[3]) * t,
            ];

            let to_cam = (camera_eye - p.position).normalize_or_zero();
            let view_n = if to_cam == Vec3::ZERO {
                Vec3::Z
            } else {
                to_cam
            };
            let speed = p.velocity.length();
            let up_axis = if speed > 1e-3 {
                (p.velocity / speed) * (half_size + speed * self.emitter.velocity_stretch)
            } else {
                Vec3::Y * half_size
            };
            let right_dir = view_n.cross(up_axis).normalize_or_zero();
            let right_axis = if right_dir == Vec3::ZERO {
                Vec3::X * half_size
            } else {
                right_dir * half_size
            };

            let base = out_vertices.len() as u32;
            out_vertices.extend_from_slice(&[
                VfxBillboardVertex {
                    position: p.position - right_axis - up_axis,
                    uv: Vec2::new(0.0, 1.0),
                    color,
                },
                VfxBillboardVertex {
                    position: p.position + right_axis - up_axis,
                    uv: Vec2::new(1.0, 1.0),
                    color,
                },
                VfxBillboardVertex {
                    position: p.position + right_axis + up_axis,
                    uv: Vec2::new(1.0, 0.0),
                    color,
                },
                VfxBillboardVertex {
                    position: p.position - right_axis + up_axis,
                    uv: Vec2::new(0.0, 0.0),
                    color,
                },
            ]);
            out_indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
    }

    /// Generates a continuous camera-facing trail ribbon mesh connecting `control_points` (`width` tapers to tail).
    pub fn build_ribbon_strip(
        control_points: &[Vec3],
        camera_eye: Vec3,
        head_width: f32,
        color_head: [f32; 4],
        color_tail: [f32; 4],
        out_vertices: &mut Vec<VfxBillboardVertex>,
        out_indices: &mut Vec<u32>,
    ) {
        out_vertices.clear();
        out_indices.clear();
        if control_points.len() < 2 {
            return;
        }
        let n = control_points.len();
        for (i, &pt) in control_points.iter().enumerate() {
            let u = (i as f32) / ((n - 1) as f32);
            let tangent = if i + 1 < n {
                (control_points[i + 1] - pt).normalize_or_zero()
            } else {
                (pt - control_points[i - 1]).normalize_or_zero()
            };
            let to_cam = (camera_eye - pt).normalize_or_zero();
            let mut side = tangent.cross(to_cam).normalize_or_zero();
            if side == Vec3::ZERO {
                side = Vec3::X;
            }
            let half_w = head_width * 0.5 * (1.0 - u * 0.85);
            let col = [
                color_head[0] + (color_tail[0] - color_head[0]) * u,
                color_head[1] + (color_tail[1] - color_head[1]) * u,
                color_head[2] + (color_tail[2] - color_head[2]) * u,
                color_head[3] + (color_tail[3] - color_head[3]) * u,
            ];
            out_vertices.push(VfxBillboardVertex {
                position: pt - side * half_w,
                uv: Vec2::new(u, 0.0),
                color: col,
            });
            out_vertices.push(VfxBillboardVertex {
                position: pt + side * half_w,
                uv: Vec2::new(u, 1.0),
                color: col,
            });
            if i + 1 < n {
                let b = (i * 2) as u32;
                out_indices.extend_from_slice(&[b, b + 1, b + 3, b, b + 3, b + 2]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vfx_curl_noise_floor_bounce_billboards_and_ribbon_strips_work_deterministically() {
        let mut sim_a = VfxSimulation::with_capacity(256, 42, ParticleEmitterDesc::default());
        let mut sim_b = VfxSimulation::with_capacity(256, 42, ParticleEmitterDesc::default());
        sim_a.emit_burst(24);
        sim_b.emit_burst(24);
        for _ in 0..30 {
            sim_a.step(1.0 / 60.0);
            sim_b.step(1.0 / 60.0);
        }
        assert!(sim_a.active_count() > 20);
        let (_, gpu_a) = sim_a.to_gpu_buffers(1.0 / 60.0);
        let (_, gpu_b) = sim_b.to_gpu_buffers(1.0 / 60.0);
        // Bit-exact deterministic VFX simulation across runs (`DET-001`) + floor clamp `y >= 0.0`!
        assert_eq!(gpu_a, gpu_b);
        assert!(gpu_a.iter().all(|p| p.position[1] >= 0.0));

        let mut bb_verts = Vec::new();
        let mut bb_idx = Vec::new();
        sim_a.build_billboard_quads(Vec3::new(0.0, 2.0, 6.0), &mut bb_verts, &mut bb_idx);
        assert_eq!(bb_verts.len(), sim_a.active_count() * 4);
        assert_eq!(bb_idx.len(), sim_a.active_count() * 6);

        let mut rib_verts = Vec::new();
        let mut rib_idx = Vec::new();
        VfxSimulation::build_ribbon_strip(
            &[
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(0.5, 1.2, -0.5),
                Vec3::new(1.0, 1.5, -1.0),
            ],
            Vec3::new(0.0, 1.5, 5.0),
            0.25,
            [1.0, 0.9, 0.4, 1.0],
            [1.0, 0.2, 0.0, 0.0],
            &mut rib_verts,
            &mut rib_idx,
        );
        assert_eq!(rib_verts.len(), 6);
        assert_eq!(rib_idx.len(), 12);
    }
}
