//! Configurable Finite-Speed-of-Light (`c_eff`) Retarded Worldline, Doppler & Aberration (`SPEC.md DET-012`, `REN-H18`).
//!
//! Intersects observer past lightcones against recorded entity worldlines (`||x(t_ret) - x_obs|| = c_eff * (t_obs - t_ret)`),
//! evaluating Lorentz factor `gamma`, proper-time dilation (`dtau = dt / gamma`), relativistic
//! Doppler factor `D = 1 / (gamma * (1 - beta * cos(theta)))`, spectral RGB shift, and aberration.

use monorok_math::Vec3;

/// Single historical spacetime event along an entity's worldline (`DET-012`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorldlineEvent {
    pub coord_time_s: f32,
    pub proper_time_s: f32,
    pub position: Vec3,
    pub velocity: Vec3,
}

/// Retarded optical/causal observation evaluated on an observer's past lightcone (`REN-H18`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RetardedObservation {
    pub retarded_time_s: f32,
    pub emitted_proper_time_s: f32,
    pub retarded_position: Vec3,
    pub aberrated_unit_dir: Vec3,
    pub lorentz_gamma: f32,
    pub doppler_factor: f32,
    pub spectral_rgb_tint: [f32; 3],
}

/// Configurable speed-of-causality (`c_eff`) worldline recorder and lightcone solver (`DET-012`).
#[derive(Clone, Debug)]
pub struct CausalLightconeRelativity {
    pub c_eff_mps: f32,
    pub max_history_samples: usize,
}

impl Default for CausalLightconeRelativity {
    fn default() -> Self {
        Self::new(20.0)
    }
}

impl CausalLightconeRelativity {
    #[must_use]
    pub fn new(c_eff_mps: f32) -> Self {
        Self {
            c_eff_mps: c_eff_mps.max(1.0),
            max_history_samples: 512,
        }
    }

    #[must_use]
    pub fn lorentz_gamma(&self, speed_mps: f32) -> f32 {
        let beta = (speed_mps.abs() / self.c_eff_mps).min(0.995);
        1.0 / (1.0 - beta * beta).sqrt()
    }

    #[must_use]
    pub fn proper_dt(&self, coord_dt_s: f32, speed_mps: f32) -> f32 {
        coord_dt_s.max(0.0) / self.lorentz_gamma(speed_mps)
    }

    pub fn push_worldline_sample(
        &self,
        history: &mut Vec<WorldlineEvent>,
        coord_time_s: f32,
        position: Vec3,
        velocity: Vec3,
    ) {
        let clamped_speed = velocity.length().min(self.c_eff_mps * 0.995);
        let clamped_vel = if velocity.length() > 1.0e-5 {
            velocity.normalize_or_zero() * clamped_speed
        } else {
            Vec3::ZERO
        };
        let proper_time_s = if let Some(last) = history.last() {
            let dt = (coord_time_s - last.coord_time_s).max(0.0);
            last.proper_time_s + self.proper_dt(dt, clamped_speed)
        } else {
            0.0
        };
        if history.len() >= self.max_history_samples {
            history.remove(0);
        }
        history.push(WorldlineEvent {
            coord_time_s,
            proper_time_s,
            position,
            velocity: clamped_vel,
        });
    }

    /// Evaluates the unique intersection of `observer_pos` at `observer_time_s` (moving at `observer_vel`)
    /// with the recorded `history` worldline along the past lightcone `||x(t_ret) - x_obs|| = c_eff * (t_obs - t_ret)`.
    #[must_use]
    pub fn evaluate_past_lightcone(
        &self,
        history: &[WorldlineEvent],
        observer_time_s: f32,
        observer_pos: Vec3,
        observer_vel: Vec3,
    ) -> Option<RetardedObservation> {
        let last = history.last()?;
        let first = history.first()?;

        let eval_at = |t_query: f32| -> WorldlineEvent {
            if t_query <= first.coord_time_s {
                let dt = t_query - first.coord_time_s;
                return WorldlineEvent {
                    coord_time_s: t_query,
                    proper_time_s: first.proper_time_s
                        + dt / self.lorentz_gamma(first.velocity.length()),
                    position: first.position + first.velocity * dt,
                    velocity: first.velocity,
                };
            }
            if t_query >= last.coord_time_s {
                let dt = t_query - last.coord_time_s;
                return WorldlineEvent {
                    coord_time_s: t_query,
                    proper_time_s: last.proper_time_s
                        + dt / self.lorentz_gamma(last.velocity.length()),
                    position: last.position + last.velocity * dt,
                    velocity: last.velocity,
                };
            }
            let idx = history.partition_point(|e| e.coord_time_s < t_query);
            let a = history[idx.saturating_sub(1)];
            let b = history[idx.min(history.len() - 1)];
            let span = (b.coord_time_s - a.coord_time_s).max(1.0e-6);
            let alpha = ((t_query - a.coord_time_s) / span).clamp(0.0, 1.0);
            WorldlineEvent {
                coord_time_s: t_query,
                proper_time_s: a.proper_time_s + (b.proper_time_s - a.proper_time_s) * alpha,
                position: a.position.lerp(b.position, alpha),
                velocity: a.velocity.lerp(b.velocity, alpha),
            }
        };

        // 24-step monotone bisection on `f(t) = ||x(t) - x_obs|| - c_eff * (t_obs - t)`:
        let max_lookback = ((last.position - observer_pos).length() / self.c_eff_mps) * 4.0 + 10.0;
        let mut lo = observer_time_s - max_lookback;
        let mut hi = observer_time_s;
        for _ in 0..24 {
            let mid = f32::midpoint(lo, hi);
            let ev = eval_at(mid);
            let residual =
                (ev.position - observer_pos).length() - self.c_eff_mps * (observer_time_s - mid);
            if residual > 0.0 {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        let ret = eval_at(f32::midpoint(lo, hi));
        let to_source = ret.position - observer_pos;
        let geom_dir = if to_source.length_sq() > 1.0e-8 {
            to_source.normalize_or_zero()
        } else {
            Vec3::NEG_Z
        };

        // Relativistic Doppler factor `D` from relative velocity along line-of-sight (`photon_dir = -geom_dir`):
        let photon_dir = -geom_dir;
        let rel_v = ret.velocity - observer_vel;
        let rel_speed = rel_v.length().min(self.c_eff_mps * 0.995);
        let gamma = self.lorentz_gamma(rel_speed);
        let beta_vec = rel_v / self.c_eff_mps;
        let beta_los = beta_vec.dot(photon_dir).clamp(-0.99, 0.99);
        let doppler = 1.0 / (gamma * (1.0 - beta_los)).max(0.05);

        // Relativistic headlight aberration of apparent incoming direction:
        let raw_obs_beta = observer_vel / self.c_eff_mps;
        let obs_beta = if raw_obs_beta.length() > 0.99 {
            raw_obs_beta.normalize_or_zero() * 0.99
        } else {
            raw_obs_beta
        };
        let aberrated = (geom_dir + obs_beta).normalize_or_zero();

        // Map `doppler` (`< 1` redshift, `> 1` blueshift) onto physical RGB tint:
        let shift = (doppler - 1.0).clamp(-0.75, 1.25);
        let spectral_rgb_tint = if shift >= 0.0 {
            [
                (1.0 - 0.55 * shift).clamp(0.25, 1.0),
                (1.0 - 0.15 * shift).clamp(0.65, 1.15),
                (1.0 + 0.85 * shift).clamp(1.0, 2.2),
            ]
        } else {
            let r = -shift;
            [
                (1.0 + 0.95 * r).clamp(1.0, 2.2),
                (1.0 - 0.35 * r).clamp(0.35, 1.0),
                (1.0 - 0.75 * r).clamp(0.15, 1.0),
            ]
        };

        Some(RetardedObservation {
            retarded_time_s: ret.coord_time_s,
            emitted_proper_time_s: ret.proper_time_s,
            retarded_position: ret.position,
            aberrated_unit_dir: aberrated,
            lorentz_gamma: gamma,
            doppler_factor: doppler,
            spectral_rgb_tint,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retarded_worldline_lag_doppler_shift_and_time_dilation_hold() {
        let rel = CausalLightconeRelativity::new(20.0); // c_eff = 20 m/s
        let mut hist = Vec::new();
        // Shuttle flies from x = -24 m toward observer at origin at v = +12 m/s (beta = 0.6, gamma = 1.25):
        for step in 0..=40 {
            let t = (step as f32) * 0.05; // 0..2.0 s
            rel.push_worldline_sample(
                &mut hist,
                t,
                Vec3::new(-24.0 + 12.0 * t, 0.0, 0.0),
                Vec3::new(12.0, 0.0, 0.0),
            );
        }
        // Proper time dilated by 1 / 1.25 = 0.8 -> 2.0 s coord == 1.60 s proper!
        assert!((hist.last().unwrap().proper_time_s - 1.60).abs() < 0.02);

        // At t_obs = 1.0 s, shuttle's true coord pos is x = -12 m, but light took time to arrive
        // from further back (`x_ret = -18.75 m`, `t_ret = 0.4375 s` because 18.75 / 20 = 0.9375?
        // Check: -24 + 12*t_ret; dist = 24 - 12*t_ret = 20*(1 - t_ret) -> 8*t_ret = -4 -> wait:
        // 24 - 12*t_ret = 20 - 20*t_ret -> 8*t_ret = -4 -> t_ret = -0.5 s, x_ret = -30 m, dist = 30 = 20*1.5!):
        let obs = rel
            .evaluate_past_lightcone(&hist, 1.0, Vec3::ZERO, Vec3::ZERO)
            .unwrap();
        assert!((obs.retarded_time_s - (-0.5)).abs() < 0.02);
        assert!((obs.retarded_position.x - (-30.0)).abs() < 0.25);
        // Approaching at beta = 0.6 -> relativistic blueshift D = sqrt((1+0.6)/(1-0.6)) = 2.0!
        assert!((obs.doppler_factor - 2.0).abs() < 0.04);
        assert!(obs.spectral_rgb_tint[2] > obs.spectral_rgb_tint[0]);
    }
}
