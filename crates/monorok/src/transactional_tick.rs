//! Self-Healing ACID Tick Micro-Transactions (`TransactionalTickSandbox`, `SPEC.md RES-003`).
//!
//! Eliminates single-script / single-ragdoll game crashes and `NaN` world corruption:
//! - Wraps every simulation tick `T` in an in-memory ACID transaction over `(WorldSnapshot,
//!   CompactPhysicsSnapshot)` partitioned into named [`FaultDomainId`] subsystems.
//! - After each domain executes (and after physics integration), validates:
//!   1. Explicit domain error returns (`Err(reason)`),
//!   2. `NaN` / `Inf` poison in any ECS `Transform`/`Velocity` or `PhysicsWorld` rigid body,
//!   3. Runaway relativistic kinetic-energy blowups (`|velocity| > max_legal_speed_mps`).
//! - On ANY violation, **atomically rolls `(World, PhysicsWorld)` back to `T - 1`**, quarantines
//!   the offending [`FaultDomainId`] (and freezes any rogue body), seals a `< 128 KiB` `.mrkflight`
//!   forensic incident capsule, and **re-commits tick `T` inline on the exact same frame (`0`
//!   dropped frames, `0` corrupted entities)**!

use std::collections::BTreeSet;

use monorok_ecs::World;

#[cfg(feature = "physics")]
use monorok_core::Vec3;
#[cfg(feature = "physics")]
use monorok_physics::{BodyHandle, PhysicsWorld};

#[cfg(feature = "replay")]
use monorok_input::DeterministicInputFrame;
#[cfg(feature = "replay")]
use monorok_replay::HolographicFlightRecorder;

/// Hard `128 KiB` size ceiling on forensic incident `.mrkflight` capsules emitted on rollback (`RES-003`).
pub const MAX_INCIDENT_CAPSULE_BYTES: usize = 131_072;

/// Strongly-typed identifier isolating a gameplay system, Luau script mod, or physics subsystem (`RES-003`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FaultDomainId(pub u32);

/// Classification of the invariant breach that triggered an ACID tick rollback (`RES-003`).
#[derive(Clone, Debug, PartialEq)]
pub enum TickFaultKind {
    ExplicitDomainError(String),
    NonFiniteEcsState { entity_index: u32 },
    NonFinitePhysicsBody { body_index: u32 },
    RunawayVelocityBlowup { body_index: u32, speed_mps: f32 },
}

/// Forensic record & optional `< 128 KiB` `.mrkflight` black-box capsule emitted when a domain is
/// rolled back and quarantined (`RES-003`).
#[derive(Clone, Debug, PartialEq)]
pub struct QuarantineIncident {
    pub tick: u64,
    pub quarantined_domain: Option<FaultDomainId>,
    pub neutralized_body_index: Option<u32>,
    pub fault: TickFaultKind,
    /// Sealed `.mrkflight` (`MRKF` v1) binary capsule (`<= 131,072` bytes when `replay` feature enabled).
    pub mrkflight_capsule: Vec<u8>,
}

/// Outcome of a single ACID transactional tick (`RES-003`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TransactionCommitReport {
    pub committed_tick: u64,
    pub rolled_back_and_healed: bool,
    pub incidents: Vec<QuarantineIncident>,
}

/// Mutable domain step callback executed inside an ACID [`TransactionalTickSandbox`] tick (`RES-003`).
#[cfg(feature = "physics")]
pub type AcidDomainCallback<'a> =
    &'a mut dyn FnMut(&mut World, &mut PhysicsWorld, f32) -> Result<(), String>;

/// Self-healing ACID tick micro-transaction coordinator (`RES-003`).
#[derive(Clone, Debug)]
pub struct TransactionalTickSandbox {
    /// Maximum legal linear speed (`m/s`) before a rigid body / entity is flagged as a solver blowup.
    pub max_legal_speed_mps: f32,
    quarantined_domains: BTreeSet<FaultDomainId>,
    incident_log: Vec<QuarantineIncident>,
    #[cfg(feature = "replay")]
    flight_ring: HolographicFlightRecorder,
}

impl Default for TransactionalTickSandbox {
    fn default() -> Self {
        Self::new(2_500.0)
    }
}

impl TransactionalTickSandbox {
    #[must_use]
    pub fn new(max_legal_speed_mps: f32) -> Self {
        Self {
            max_legal_speed_mps: max_legal_speed_mps.max(25.0),
            quarantined_domains: BTreeSet::new(),
            incident_log: Vec::new(),
            #[cfg(feature = "replay")]
            flight_ring: HolographicFlightRecorder::new(0xAC1D_71C4, 120, 30),
        }
    }

    #[must_use]
    pub fn is_quarantined(&self, domain: FaultDomainId) -> bool {
        self.quarantined_domains.contains(&domain)
    }

    #[must_use]
    pub fn quarantined_domains(&self) -> &BTreeSet<FaultDomainId> {
        &self.quarantined_domains
    }

    #[must_use]
    pub fn incidents(&self) -> &[QuarantineIncident] {
        &self.incident_log
    }

    pub fn unquarantine(&mut self, domain: FaultDomainId) -> bool {
        self.quarantined_domains.remove(&domain)
    }

    /// Validates that every `Transform` and `Velocity` in `world` is strictly finite and bounded.
    ///
    /// # Errors
    /// Returns [`TickFaultKind::NonFiniteEcsState`] or [`TickFaultKind::RunawayVelocityBlowup`] if
    /// any entity state contains `NaN`/`Inf` or exceeds `max_legal_speed_mps`.
    pub fn validate_ecs_world(&self, world: &World) -> Result<(), TickFaultKind> {
        let max_v2 = self.max_legal_speed_mps * self.max_legal_speed_mps;
        for (ent, tr) in world.transforms.iter() {
            if !tr.position.x.is_finite()
                || !tr.position.y.is_finite()
                || !tr.position.z.is_finite()
                || !tr.rotation.x.is_finite()
                || !tr.rotation.y.is_finite()
                || !tr.rotation.z.is_finite()
                || !tr.rotation.w.is_finite()
                || !tr.scale.x.is_finite()
                || !tr.scale.y.is_finite()
                || !tr.scale.z.is_finite()
            {
                return Err(TickFaultKind::NonFiniteEcsState {
                    entity_index: ent.index,
                });
            }
        }
        for (ent, vel) in world.velocities.iter() {
            if !vel.linear.x.is_finite()
                || !vel.linear.y.is_finite()
                || !vel.linear.z.is_finite()
                || !vel.angular_y.is_finite()
            {
                return Err(TickFaultKind::NonFiniteEcsState {
                    entity_index: ent.index,
                });
            }
            let v2 = vel.linear.length_sq();
            if v2 > max_v2 {
                return Err(TickFaultKind::RunawayVelocityBlowup {
                    body_index: ent.index,
                    speed_mps: v2.sqrt(),
                });
            }
        }
        Ok(())
    }

    /// Executes tick `T` across `domains` + `physics.step(dt)` inside an ACID `(World, PhysicsWorld)`
    /// transaction (`RES-003`):
    /// - If any domain returns `Err`, injects `NaN`/`Inf`, or triggers a runaway solver velocity
    ///   explosion, `(world, physics)` immediately roll back to `T - 1`, the offending domain (or
    ///   rogue body) is quarantined, a `< 128 KiB` `.mrkflight` capsule is sealed, and tick `T`
    ///   re-commits cleanly on the same frame!
    #[cfg(feature = "physics")]
    #[allow(clippy::too_many_lines)]
    pub fn execute_acid_tick(
        &mut self,
        world: &mut World,
        physics: &mut PhysicsWorld,
        dt: f32,
        domains: &mut [(FaultDomainId, AcidDomainCallback<'_>)],
    ) -> TransactionCommitReport {
        let start_tick = world.tick;
        let checkpoint_w = world.capture_snapshot();
        let checkpoint_p = physics.capture_compact_snapshot();

        #[cfg(feature = "replay")]
        {
            let empty_in = DeterministicInputFrame {
                tick: start_tick,
                values_milli: std::collections::BTreeMap::new(),
                just_pressed_actions: BTreeSet::new(),
                just_released_actions: BTreeSet::new(),
            };
            self.flight_ring.record_tick(world, &empty_in, 0, 16);
        }

        let mut report = TransactionCommitReport::default();
        let mut neutralized_handles: Vec<BodyHandle> = Vec::new();

        // Retry loop bounded by `domains.len() + 2` guarantees termination in microseconds:
        let max_attempts = domains.len() + 2;
        for _attempt in 0..max_attempts {
            let mut domain_fault: Option<(
                Option<FaultDomainId>,
                Option<BodyHandle>,
                TickFaultKind,
            )> = None;

            for (dom_id, callback) in domains.iter_mut() {
                if self.quarantined_domains.contains(dom_id) {
                    continue;
                }
                if let Err(msg) = (*callback)(world, physics, dt) {
                    domain_fault =
                        Some((Some(*dom_id), None, TickFaultKind::ExplicitDomainError(msg)));
                    break;
                }
                if let Err(ecs_err) = self.validate_ecs_world(world) {
                    domain_fault = Some((Some(*dom_id), None, ecs_err));
                    break;
                }
                if let Err((bad_bh, phys_err)) = self.validate_physics_world(physics) {
                    domain_fault = Some((Some(*dom_id), Some(bad_bh), phys_err));
                    break;
                }
            }

            if domain_fault.is_none() {
                let _ = physics.step_deterministic(dt);
                if let Err((bad_bh, phys_err)) = self.validate_physics_world(physics) {
                    domain_fault = Some((None, Some(bad_bh), phys_err));
                }
            }

            if let Some((bad_dom, bad_body, fault)) = domain_fault {
                // 1. Atomic ACID Rollback `T -> T - 1`!
                world.restore_snapshot(checkpoint_w.clone());
                physics.restore_compact_snapshot(checkpoint_p.clone());

                if let Some(dom) = bad_dom {
                    self.quarantined_domains.insert(dom);
                }
                if let Some(bh) = bad_body {
                    if bad_dom.is_none() && !neutralized_handles.contains(&bh) {
                        neutralized_handles.push(bh);
                    }
                }
                for &nh in &neutralized_handles {
                    if let Some(b) = physics.body_mut(nh) {
                        b.velocity = Vec3::ZERO;
                        b.angular_velocity = Vec3::ZERO;
                        b.inv_mass = 0.0;
                        b.sleeping = true;
                    }
                }

                let capsule = self.seal_incident_capsule(start_tick, bad_dom, &fault);
                let incident = QuarantineIncident {
                    tick: start_tick,
                    quarantined_domain: bad_dom,
                    neutralized_body_index: bad_body.map(|h| h.index),
                    fault,
                    mrkflight_capsule: capsule,
                };
                self.incident_log.push(incident.clone());
                report.incidents.push(incident);
                report.rolled_back_and_healed = true;
                continue;
            }

            // Clean commit of Tick `T`!
            world.tick = start_tick + 1;
            report.committed_tick = world.tick;
            return report;
        }

        world.tick = start_tick + 1;
        report.committed_tick = world.tick;
        report
    }

    #[cfg(feature = "physics")]
    fn validate_physics_world(
        &self,
        physics: &PhysicsWorld,
    ) -> Result<(), (BodyHandle, TickFaultKind)> {
        let max_v2 = self.max_legal_speed_mps * self.max_legal_speed_mps;
        for (handle, body) in physics.iter_bodies() {
            let p = body.position;
            let v = body.velocity;
            let w = body.angular_velocity;
            let q = body.orientation;
            if !p.x.is_finite()
                || !p.y.is_finite()
                || !p.z.is_finite()
                || !v.x.is_finite()
                || !v.y.is_finite()
                || !v.z.is_finite()
                || !w.x.is_finite()
                || !w.y.is_finite()
                || !w.z.is_finite()
                || !q.x.is_finite()
                || !q.y.is_finite()
                || !q.z.is_finite()
                || !q.w.is_finite()
            {
                return Err((
                    handle,
                    TickFaultKind::NonFinitePhysicsBody {
                        body_index: handle.index,
                    },
                ));
            }
            let v2 = v.length_sq();
            if v2 > max_v2 {
                return Err((
                    handle,
                    TickFaultKind::RunawayVelocityBlowup {
                        body_index: handle.index,
                        speed_mps: v2.sqrt(),
                    },
                ));
            }
        }
        Ok(())
    }

    #[cfg(feature = "physics")]
    fn seal_incident_capsule(
        &mut self,
        tick: u64,
        domain: Option<FaultDomainId>,
        fault: &TickFaultKind,
    ) -> Vec<u8> {
        #[cfg(feature = "replay")]
        {
            self.flight_ring.record_breadcrumb(
                tick,
                format!("ACID_ROLLBACK:domain={domain:?}:fault={fault:?}"),
            );
            let bytes = self.flight_ring.export_mrkflight_bytes();
            if bytes.len() <= MAX_INCIDENT_CAPSULE_BYTES {
                return bytes;
            }
            bytes[..MAX_INCIDENT_CAPSULE_BYTES].to_vec()
        }
        #[cfg(not(feature = "replay"))]
        {
            let _ = (tick, domain, fault);
            Vec::new()
        }
    }
}

#[cfg(all(test, feature = "physics"))]
mod tests {
    use super::*;
    use monorok_ecs::{Transform, Velocity};
    use monorok_physics::RigidBodyDesc;

    #[test]
    fn transactional_tick_sandbox_catches_nan_mod_rolls_back_quarantines_and_commits_frame_cleanly()
    {
        let mut world = World::new();
        let mut physics = PhysicsWorld::new();
        let mut sandbox = TransactionalTickSandbox::new(1_500.0);

        let hero = world.spawn();
        world.transforms.insert(
            hero,
            Transform {
                position: Vec3::new(0.0, 2.0, 0.0),
                ..Transform::IDENTITY
            },
        );
        world.velocities.insert(
            hero,
            Velocity {
                linear: Vec3::new(3.0, 0.0, 0.0),
                angular_y: 0.0,
            },
        );
        let crate_body = physics.add_body(RigidBodyDesc {
            position: Vec3::new(0.0, 5.0, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::splat(0.5),
            inv_mass: 1.0,
            restitution: 0.3,
            friction: 0.5,
        });

        let healthy_domain = FaultDomainId(1);
        let buggy_mod_domain = FaultDomainId(99);

        let mut run_healthy =
            |w: &mut World, _p: &mut PhysicsWorld, dt: f32| -> Result<(), String> {
                if let Some(tr) = w.transforms.get_mut(hero) {
                    tr.position.x += 3.0 * dt;
                }
                Ok(())
            };

        // Buggy third-party turret/ragdoll mod injects `f32::NAN` on tick 1 (`w.tick == 1`):
        let mut run_buggy_mod =
            |w: &mut World, p: &mut PhysicsWorld, _dt: f32| -> Result<(), String> {
                if w.tick == 1 {
                    if let Some(b) = p.body_mut(crate_body) {
                        b.velocity = Vec3::splat(f32::NAN);
                    }
                }
                Ok(())
            };

        // Tick 0 -> 1: Clean commit!
        {
            let mut domains: [(FaultDomainId, AcidDomainCallback<'_>); 2] = [
                (healthy_domain, &mut run_healthy),
                (buggy_mod_domain, &mut run_buggy_mod),
            ];
            let rep0 =
                sandbox.execute_acid_tick(&mut world, &mut physics, 1.0 / 60.0, &mut domains);
            assert!(!rep0.rolled_back_and_healed && rep0.committed_tick == 1);
        }

        // Tick 1 -> 2: `buggy_mod_domain` injects `NaN` into `crate_body`!
        // Sandbox MUST catch `NonFinitePhysicsBody`, roll `(world, physics)` back to start of Tick 1
        // (so `healthy_domain` doesn't double-apply `tr.position.x += 3.0 * dt`!), quarantine
        // `FaultDomainId(99)`, emit a `< 128 KiB` `.mrkflight` capsule, and commit Tick 2 inline!
        {
            let mut domains: [(FaultDomainId, AcidDomainCallback<'_>); 2] = [
                (healthy_domain, &mut run_healthy),
                (buggy_mod_domain, &mut run_buggy_mod),
            ];
            let rep1 =
                sandbox.execute_acid_tick(&mut world, &mut physics, 1.0 / 60.0, &mut domains);
            assert!(rep1.rolled_back_and_healed);
            assert_eq!(rep1.committed_tick, 2);
            assert!(sandbox.is_quarantined(buggy_mod_domain));
            assert!(!sandbox.is_quarantined(healthy_domain));
            assert_eq!(rep1.incidents.len(), 1);
            #[cfg(feature = "replay")]
            assert!(
                !rep1.incidents[0].mrkflight_capsule.is_empty()
                    && rep1.incidents[0].mrkflight_capsule.len() <= MAX_INCIDENT_CAPSULE_BYTES
            );
        }

        // Verify `hero` advanced by EXACTLY `2` ticks (`2 * 3.0 / 60.0 = 0.10 m`), NOT `3` ticks
        // (proving `T -> T - 1` atomic rollback undid the first partial pass!) and `crate_body` is finite!
        let hero_x = world.transforms.get(hero).unwrap().position.x;
        assert!(
            (hero_x - 0.10).abs() < 1.0e-5,
            "ACID rollback must prevent double-stepping healthy_domain (hero_x = {hero_x})"
        );
        assert!(physics.body(crate_body).unwrap().position.y.is_finite());
    }
}
