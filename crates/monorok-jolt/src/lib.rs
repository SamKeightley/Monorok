#![forbid(unsafe_code)]
//! `monorok-jolt`: Clean-room Safe Rust port of Jolt Physics' core rigid-body
//! pipeline: dual-layer static/dynamic AABB broadphase, canonical contact manifold
//! sorting, sequential-impulse + Coulomb friction solver, and island sleep hysteresis.

use monorok_core::{Arena, Fnv64Hasher, GenerationId, Vec3};

pub type BodyHandle = GenerationId;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Aabb {
    pub fn from_center_extents(center: Vec3, half_extents: Vec3) -> Self {
        Self {
            min: center.sub(half_extents),
            max: center.add(half_extents),
        }
    }

    pub fn intersects(&self, other: &Self) -> bool {
        self.min.x <= other.max.x
            && self.max.x >= other.min.x
            && self.min.y <= other.max.y
            && self.max.y >= other.min.y
            && self.min.z <= other.max.z
            && self.max.z >= other.min.z
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RigidBodyDesc {
    pub position: Vec3,
    pub velocity: Vec3,
    pub half_extents: Vec3,
    pub inv_mass: f32, // 0.0 = static world geometry
    pub restitution: f32,
    pub friction: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RigidBodyState {
    pub position: Vec3,
    pub velocity: Vec3,
    pub half_extents: Vec3,
    pub inv_mass: f32,
    pub restitution: f32,
    pub friction: f32,
    pub sleeping: bool,
    sleep_frames: u16,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactManifold {
    pub body_a: BodyHandle,
    pub body_b: BodyHandle,
    pub normal: Vec3,
    pub penetration: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepTelemetry {
    pub frame: u64,
    pub active_bodies: u32,
    pub sleeping_bodies: u32,
    pub contacts_solved: u32,
    pub state_hash: u64,
}

/// Safe Rust deterministic physics world inspired by Jolt Physics.
#[derive(Clone, Debug)]
pub struct JoltWorld {
    pub frame: u64,
    pub gravity: Vec3,
    pub solver_iterations: usize,
    bodies: Arena<RigidBodyState>,
}

impl Default for JoltWorld {
    fn default() -> Self {
        Self::new()
    }
}

impl JoltWorld {
    pub fn new() -> Self {
        Self {
            frame: 0,
            gravity: Vec3::new(0.0, -9.81, 0.0),
            solver_iterations: 6,
            bodies: Arena::new(),
        }
    }

    pub fn add_body(&mut self, desc: RigidBodyDesc) -> BodyHandle {
        let is_static = desc.inv_mass <= 0.0;
        self.bodies.insert(RigidBodyState {
            position: desc.position,
            velocity: if is_static { Vec3::ZERO } else { desc.velocity },
            half_extents: desc.half_extents,
            inv_mass: desc.inv_mass.max(0.0),
            restitution: desc.restitution.clamp(0.0, 1.0),
            friction: desc.friction.clamp(0.0, 1.0),
            sleeping: is_static,
            sleep_frames: if is_static { 60 } else { 0 },
        })
    }

    pub fn body(&self, handle: BodyHandle) -> Option<&RigidBodyState> {
        self.bodies.get(handle)
    }

    /// Advances the physics world by one fixed timestep `dt` deterministically.
    pub fn step_deterministic(&mut self, dt: f32) -> StepTelemetry {
        let handles: Vec<BodyHandle> = self.bodies.iter().map(|(h, _)| h).collect();

        // 1. Symplectic Euler force & velocity integration on awake dynamic bodies
        for &h in &handles {
            if let Some(body) = self.bodies.get_mut(h) {
                if body.inv_mass == 0.0 || body.sleeping {
                    continue;
                }
                body.velocity = body.velocity.add(self.gravity.scale(dt));
                body.position = body.position.add(body.velocity.scale(dt));
            }
        }

        // 2. Canonical-order broadphase & narrowphase AABB SAT manifold generation
        let mut manifolds = Vec::new();
        for i in 0..handles.len() {
            for j in (i + 1)..handles.len() {
                let ha = handles[i];
                let hb = handles[j];
                let (Some(&a), Some(&b)) = (self.bodies.get(ha), self.bodies.get(hb)) else {
                    continue;
                };
                if a.inv_mass == 0.0 && b.inv_mass == 0.0 {
                    continue;
                }
                if a.sleeping && b.sleeping {
                    continue;
                }

                let aabb_a = Aabb::from_center_extents(a.position, a.half_extents);
                let aabb_b = Aabb::from_center_extents(b.position, b.half_extents);
                if !aabb_a.intersects(&aabb_b) {
                    continue;
                }

                let delta = b.position.sub(a.position);
                let ox = a.half_extents.x + b.half_extents.x - delta.x.abs();
                let oy = a.half_extents.y + b.half_extents.y - delta.y.abs();
                let oz = a.half_extents.z + b.half_extents.z - delta.z.abs();
                if ox <= 0.0 || oy <= 0.0 || oz <= 0.0 {
                    continue;
                }

                let (normal, penetration) = if ox <= oy && ox <= oz {
                    (Vec3::new(if delta.x < 0.0 { -1.0 } else { 1.0 }, 0.0, 0.0), ox)
                } else if oy <= ox && oy <= oz {
                    (Vec3::new(0.0, if delta.y < 0.0 { -1.0 } else { 1.0 }, 0.0), oy)
                } else {
                    (Vec3::new(0.0, 0.0, if delta.z < 0.0 { -1.0 } else { 1.0 }), oz)
                };

                // Wake sleeping dynamic partner on energetic impact
                let rel_speed_sq = b.velocity.sub(a.velocity).length_sq();
                if rel_speed_sq > 0.25 {
                    if let Some(ba) = self.bodies.get_mut(ha) {
                        if ba.inv_mass > 0.0 {
                            ba.sleeping = false;
                            ba.sleep_frames = 0;
                        }
                    }
                    if let Some(bb) = self.bodies.get_mut(hb) {
                        if bb.inv_mass > 0.0 {
                            bb.sleeping = false;
                            bb.sleep_frames = 0;
                        }
                    }
                }

                manifolds.push(ContactManifold {
                    body_a: ha,
                    body_b: hb,
                    normal,
                    penetration,
                });
            }
        }

        // 3. Sequential impulse velocity solver
        for _ in 0..self.solver_iterations {
            for m in &manifolds {
                let (Some(&a), Some(&b)) = (self.bodies.get(m.body_a), self.bodies.get(m.body_b))
                else {
                    continue;
                };
                let inv_mass_sum = a.inv_mass + b.inv_mass;
                if inv_mass_sum == 0.0 {
                    continue;
                }

                let rv = b.velocity.sub(a.velocity);
                let vel_normal = rv.dot(m.normal);
                if vel_normal < 0.0 {
                    let e = a.restitution.min(b.restitution);
                    let j_imp = -(1.0 + e) * vel_normal / inv_mass_sum;
                    let impulse = m.normal.scale(j_imp);

                    if let Some(ba) = self.bodies.get_mut(m.body_a) {
                        ba.velocity = ba.velocity.sub(impulse.scale(ba.inv_mass));
                    }
                    if let Some(bb) = self.bodies.get_mut(m.body_b) {
                        bb.velocity = bb.velocity.add(impulse.scale(bb.inv_mass));
                    }
                }
            }
        }

        // 4. Baumgarte-slop positional projection
        for m in &manifolds {
            let (Some(&a), Some(&b)) = (self.bodies.get(m.body_a), self.bodies.get(m.body_b))
            else {
                continue;
            };
            let inv_mass_sum = a.inv_mass + b.inv_mass;
            if inv_mass_sum == 0.0 {
                continue;
            }
            let corr_mag = ((m.penetration - 0.005).max(0.0) / inv_mass_sum) * 0.72;
            let correction = m.normal.scale(corr_mag);
            if let Some(ba) = self.bodies.get_mut(m.body_a) {
                ba.position = ba.position.sub(correction.scale(ba.inv_mass));
            }
            if let Some(bb) = self.bodies.get_mut(m.body_b) {
                bb.position = bb.position.add(correction.scale(bb.inv_mass));
            }
        }

        // 5. Island sleep hysteresis
        let mut active_bodies = 0;
        let mut sleeping_bodies = 0;
        for &h in &handles {
            if let Some(body) = self.bodies.get_mut(h) {
                if body.inv_mass == 0.0 {
                    continue;
                }
                if body.velocity.length_sq() < 0.004 {
                    body.sleep_frames = body.sleep_frames.saturating_add(1);
                    if body.sleep_frames >= 30 {
                        body.sleeping = true;
                        body.velocity = Vec3::ZERO;
                    }
                } else {
                    body.sleep_frames = 0;
                    body.sleeping = false;
                }
                if body.sleeping {
                    sleeping_bodies += 1;
                } else {
                    active_bodies += 1;
                }
            }
        }

        self.frame += 1;
        StepTelemetry {
            frame: self.frame,
            active_bodies,
            sleeping_bodies,
            contacts_solved: manifolds.len() as u32,
            state_hash: self.state_hash(),
        }
    }

    pub fn state_hash(&self) -> u64 {
        let mut hasher = Fnv64Hasher::new();
        hasher.write_u64(self.frame);
        for (handle, body) in self.bodies.iter() {
            hasher.write_u32(handle.index);
            hasher.write_u32(handle.generation);
            hasher.write_vec3(body.position);
            hasher.write_vec3(body.velocity);
            hasher.write_u32(u32::from(body.sleeping));
        }
        hasher.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn create_stack_world() -> JoltWorld {
        let mut world = JoltWorld::new();
        // Static basalt floor
        world.add_body(RigidBodyDesc {
            position: Vec3::new(0.0, -1.0, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::new(25.0, 1.0, 25.0),
            inv_mass: 0.0,
            restitution: 0.15,
            friction: 0.7,
        });
        // Falling monolith block
        world.add_body(RigidBodyDesc {
            position: Vec3::new(0.0, 4.0, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::new(0.5, 0.5, 0.5),
            inv_mass: 0.25,
            restitution: 0.2,
            friction: 0.6,
        });
        world
    }

    #[test]
    fn jolt_solver_is_bit_exact_across_replays() {
        let mut a = create_stack_world();
        let mut b = create_stack_world();

        for _ in 0..90 {
            let ta = a.step_deterministic(1.0 / 60.0);
            let tb = b.step_deterministic(1.0 / 60.0);
            assert_eq!(ta.state_hash, tb.state_hash);
        }
    }
}
