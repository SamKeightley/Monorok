//! Finite-Velocity Metric Spacetime Event Cones (`CausalWaveBus`, `SPEC.md AUD-012`, `PHY-012`).
//!
//! Replaces instantaneous infinite-speed (`c = inf`) global gameplay events with physical
//! expanding 4D spacetime wavefronts:
//! 1. **Spherical Transients (`emit_transient`):** Explosions, gunshots, sonar pings, and radar
//!    pulses propagate at medium velocity `v_m` (`343 m/s` air, `1,482 m/s` seawater, `5,110 m/s`
//!    steel), delivering Friedlander blast impulses and acoustic stimuli **only on the exact tick
//!    the shell crosses each observer's worldline** (or tunnel-diffracted portal path length).
//! 2. **Emergent Supersonic Mach Cones (`emit_supersonic_segment`):** When a projectile or craft
//!    exceeds `v_m` (`Mach M = ||v_src|| / v_m > 1.0`), stationary-phase Huygens interference
//!    analytically resolves the conical N-wave shock (`sin(mu) = 1 / M`) sweeping across off-axis
//!    observers—producing authentic sonic booms and ballistic cracks with zero scripted timers!

use monorok_math::Vec3;

/// Propagation medium constants governing wavefront speed and inverse-distance absorption.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaveMedium {
    pub speed_mps: f32,
    /// Exponential atmospheric / medium absorption coefficient (`Np / m`).
    pub absorption_per_m: f32,
    /// Characteristic Friedlander blast decay scale (`m`).
    pub reference_radius_m: f32,
}

impl WaveMedium {
    /// Dry air at `20 °C` (`343.0 m/s`).
    pub const AIR_20C: Self = Self {
        speed_mps: 343.0,
        absorption_per_m: 0.0014,
        reference_radius_m: 2.5,
    };
    /// Ocean seawater (`1,482.0 m/s`).
    pub const SEAWATER: Self = Self {
        speed_mps: 1_482.0,
        absorption_per_m: 0.0002,
        reference_radius_m: 4.0,
    };
    /// Solid structural steel (`5,110.0 m/s`).
    pub const SOLID_STEEL: Self = Self {
        speed_mps: 5_110.0,
        absorption_per_m: 0.000_08,
        reference_radius_m: 1.5,
    };
}

/// Physical classification of an expanding [`CausalWaveBus`] wavefront (`AUD-012`, `PHY-012`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CausalWaveKind {
    BlastShockwave,
    AcousticTransient,
    SupersonicMachCone,
    ActiveSonarOrRadar,
}

/// Observer / sensor / rigid-body receiver worldline sample over `[prev_time_s, curr_time_s]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaveReceiverSample {
    pub receiver_id: u64,
    pub position: Vec3,
    pub velocity: Vec3,
    /// Optional non-Euclidean path distance (`m`) from an `AcousticPortalGraph` tunnel route;
    /// when `None`, Euclidean `||position - origin||` is used.
    pub portal_override_distance_m: Option<f32>,
}

/// Delivered physical wavefront arrival event when a shell or Mach cone intersects a receiver.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaveArrivalEvent {
    pub wave_id: u64,
    pub receiver_id: u64,
    pub kind: CausalWaveKind,
    pub payload_tag: u64,
    pub exact_arrival_time_s: f32,
    /// Unit propagation normal pointing from retarded emission point toward receiver.
    pub propagation_dir: Vec3,
    /// Delivered Friedlander mechanical shock impulse vector (`N·s`).
    pub impulse_ns: Vec3,
    /// Attenuated sound pressure level (`dB SPL`) or signal return level.
    pub arrived_spl_db: f32,
    /// Observed pitch/frequency (`Hz`) incorporating 3D source & observer Doppler compression.
    pub observed_freq_hz: f32,
    pub doppler_ratio: f32,
    /// Source Mach number (`||v_src|| / v_medium`); `> 1.0` for supersonic Mach-cone shocks.
    pub source_mach: f32,
    /// Half-angle `mu = arcsin(1 / M)` in radians when `source_mach > 1.0`, else `0.0`.
    pub mach_cone_half_angle_rad: f32,
}

#[derive(Clone, Copy, Debug)]
struct SphericalTransient {
    id: u64,
    kind: CausalWaveKind,
    payload_tag: u64,
    origin: Vec3,
    source_vel: Vec3,
    emit_time_s: f32,
    max_range_m: f32,
    medium: WaveMedium,
    peak_impulse_ns: f32,
    peak_spl_db: f32,
    base_freq_hz: f32,
}

#[derive(Clone, Copy, Debug)]
struct SupersonicWakeSegment {
    id: u64,
    payload_tag: u64,
    pos_start: Vec3,
    pos_end: Vec3,
    time_start_s: f32,
    time_end_s: f32,
    medium: WaveMedium,
    shock_impulse_ns: f32,
    shock_spl_db: f32,
    n_wave_freq_hz: f32,
    max_lateral_range_m: f32,
}

/// Metric spacetime wavefront bus managing active finite-velocity transients & supersonic wakes.
#[derive(Clone, Debug, Default)]
pub struct CausalWaveBus {
    current_time_s: f32,
    next_wave_id: u64,
    spherical: Vec<SphericalTransient>,
    supersonic_segments: Vec<SupersonicWakeSegment>,
}

impl CausalWaveBus {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub const fn current_time_s(&self) -> f32 {
        self.current_time_s
    }

    #[must_use]
    pub fn active_wavefront_count(&self) -> usize {
        self.spherical.len() + self.supersonic_segments.len()
    }

    /// Emits a finite-velocity spherical wavefront (`BlastShockwave`, `AcousticTransient`, or
    /// `ActiveSonarOrRadar`) at `self.current_time_s`.
    #[allow(clippy::too_many_arguments)]
    pub fn emit_transient(
        &mut self,
        kind: CausalWaveKind,
        payload_tag: u64,
        origin: Vec3,
        source_vel: Vec3,
        medium: WaveMedium,
        peak_impulse_ns: f32,
        peak_spl_db: f32,
        base_freq_hz: f32,
        max_range_m: f32,
    ) -> u64 {
        let id = self.alloc_id();
        self.spherical.push(SphericalTransient {
            id,
            kind,
            payload_tag,
            origin,
            source_vel,
            emit_time_s: self.current_time_s,
            max_range_m: max_range_m.max(1.0),
            medium,
            peak_impulse_ns: peak_impulse_ns.max(0.0),
            peak_spl_db,
            base_freq_hz: base_freq_hz.max(1.0),
        });
        id
    }

    /// Records a moving emitter trajectory segment `[pos_start -> pos_end]` over
    /// `[time_start_s -> time_end_s]`; if `||v_src|| > medium.speed_mps` (`Mach > 1`), generates a
    /// geometric **Huygens Mach Cone (`sin(mu) = 1 / M`)** shockwave!
    #[allow(clippy::too_many_arguments)]
    pub fn emit_supersonic_segment(
        &mut self,
        payload_tag: u64,
        pos_start: Vec3,
        pos_end: Vec3,
        time_start_s: f32,
        time_end_s: f32,
        medium: WaveMedium,
        shock_impulse_ns: f32,
        shock_spl_db: f32,
        n_wave_freq_hz: f32,
        max_lateral_range_m: f32,
    ) -> Option<u64> {
        let dt = time_end_s - time_start_s;
        if dt <= 1.0e-6 {
            return None;
        }
        let speed = (pos_end - pos_start).length() / dt;
        if speed <= medium.speed_mps * 1.005 {
            return None;
        }
        let id = self.alloc_id();
        self.supersonic_segments.push(SupersonicWakeSegment {
            id,
            payload_tag,
            pos_start,
            pos_end,
            time_start_s,
            time_end_s,
            medium,
            shock_impulse_ns: shock_impulse_ns.max(0.0),
            shock_spl_db,
            n_wave_freq_hz: n_wave_freq_hz.max(1.0),
            max_lateral_range_m: max_lateral_range_m.max(1.0),
        });
        Some(id)
    }

    /// Advances spacetime from `current_time_s` by `dt` seconds, collecting all wavefront & Mach-cone
    /// arrivals intersecting `receivers` during `(t_prev, t_curr]` and retiring expired shells.
    #[allow(clippy::too_many_lines)]
    pub fn step_and_collect_arrivals(
        &mut self,
        dt: f32,
        receivers: &[WaveReceiverSample],
        out_events: &mut Vec<WaveArrivalEvent>,
    ) {
        let dt_pos = dt.max(0.0);
        if dt_pos <= 0.0 {
            return;
        }
        let t_prev = self.current_time_s;
        let t_curr = t_prev + dt_pos;
        self.current_time_s = t_curr;

        // 1. Spherical expanding shells `r(t) = v_m * (t - t_emit)`.
        for w in &self.spherical {
            let v_m = w.medium.speed_mps.max(1.0);
            let r_prev = (t_prev - w.emit_time_s) * v_m;
            let r_curr = (t_curr - w.emit_time_s) * v_m;
            if r_curr < 0.0 || r_prev > w.max_range_m {
                continue;
            }
            let src_mach = w.source_vel.length() / v_m;
            let mach_angle = if src_mach > 1.0 {
                (1.0 / src_mach).asin()
            } else {
                0.0
            };

            for rec in receivers {
                let delta = rec.position - w.origin;
                let euclid_d = delta.length();
                let eff_d = rec.portal_override_distance_m.unwrap_or(euclid_d);
                if eff_d > w.max_range_m {
                    continue;
                }
                let crossed = if r_prev <= 0.0 {
                    eff_d >= 0.0 && eff_d <= r_curr
                } else {
                    eff_d > r_prev && eff_d <= r_curr
                };
                if !crossed {
                    continue;
                }

                let dir = if euclid_d > 1.0e-5 {
                    delta * (1.0 / euclid_d)
                } else {
                    Vec3::Z
                };
                let v_obs_proj = rec.velocity.dot(dir);
                let v_src_proj = w.source_vel.dot(dir);
                let denom = (v_m - v_src_proj).clamp(v_m * 0.12, v_m * 4.0);
                let numer = (v_m - v_obs_proj).clamp(v_m * 0.05, v_m * 4.0);
                let doppler = numer / denom;

                let r_norm = eff_d / w.medium.reference_radius_m.max(0.1);
                let atten_inv_sq = 1.0 / (1.0 + r_norm * r_norm);
                let atten_abs = (-w.medium.absorption_per_m * eff_d).exp();
                let impulse_mag = w.peak_impulse_ns * atten_inv_sq * atten_abs;
                let dist_loss_db =
                    20.0 * (eff_d.max(1.0)).log10() + 8.685_89 * w.medium.absorption_per_m * eff_d;

                out_events.push(WaveArrivalEvent {
                    wave_id: w.id,
                    receiver_id: rec.receiver_id,
                    kind: w.kind,
                    payload_tag: w.payload_tag,
                    exact_arrival_time_s: w.emit_time_s + eff_d / v_m,
                    propagation_dir: dir,
                    impulse_ns: dir * impulse_mag,
                    arrived_spl_db: w.peak_spl_db - dist_loss_db,
                    observed_freq_hz: w.base_freq_hz * doppler,
                    doppler_ratio: doppler,
                    source_mach: src_mach,
                    mach_cone_half_angle_rad: mach_angle,
                });
            }
        }

        // 2. Stationary-phase Huygens Supersonic Mach Cones (`M = v_s / v_m > 1.0`)!
        //    Along trajectory `p(s) = pos_start + u_hat * s` (`s in [0, L]`), stationary phase
        //    `d/ds (s / v_s + sqrt((z_par - s)^2 + r_perp^2) / v_m) = 0` yields retarded emission
        //    coordinate `s* = z_par - r_perp / sqrt(M^2 - 1)` and exact conical boom arrival time:
        //      `t_boom = t_start + z_par / v_s + (r_perp / v_m) * sqrt(1 - 1 / M^2)`!
        for seg in &self.supersonic_segments {
            let seg_vec = seg.pos_end - seg.pos_start;
            let seg_len = seg_vec.length();
            let seg_dt = seg.time_end_s - seg.time_start_s;
            if seg_len <= 1.0e-5 || seg_dt <= 1.0e-6 {
                continue;
            }
            let u_hat = seg_vec * (1.0 / seg_len);
            let v_s = seg_len / seg_dt;
            let v_m = seg.medium.speed_mps.max(1.0);
            let mach = v_s / v_m;
            if mach <= 1.001 {
                continue;
            }
            let beta = (mach * mach - 1.0).sqrt(); // `sqrt(M^2 - 1)`
            let cos_mu = beta / mach; // `sqrt(1 - 1/M^2)`
            let mu_rad = (1.0 / mach).asin();

            for rec in receivers {
                let rel = rec.position - seg.pos_start;
                let z_par = rel.dot(u_hat);
                let radial_vec = rel - u_hat * z_par;
                let r_perp = radial_vec.length();
                if r_perp > seg.max_lateral_range_m {
                    continue;
                }

                // Retarded emission position along `[0, seg_len]`:
                let s_star = z_par - r_perp / beta;
                if s_star < 0.0 || s_star > seg_len {
                    continue;
                }

                let t_boom = seg.time_start_s + (z_par / v_s) + (r_perp / v_m) * cos_mu;
                if t_boom > t_prev && t_boom <= t_curr {
                    let radial_hat = if r_perp > 1.0e-5 {
                        radial_vec * (1.0 / r_perp)
                    } else {
                        Vec3::Y
                    };
                    // Outward normal to the Mach cone points forward by `sin(mu) = 1/M` and radially by `cos(mu)`!
                    let shock_normal =
                        (u_hat * (1.0 / mach) + radial_hat * cos_mu).normalize_or_zero();
                    // Cylindrical `1 / sqrt(r)` Whitham N-wave decay for 3D conical shockwaves!
                    let cyl_atten =
                        1.0 / (1.0 + r_perp / seg.medium.reference_radius_m.max(0.2)).sqrt();
                    let dist_loss_db = 10.0 * (r_perp.max(1.0)).log10();

                    out_events.push(WaveArrivalEvent {
                        wave_id: seg.id,
                        receiver_id: rec.receiver_id,
                        kind: CausalWaveKind::SupersonicMachCone,
                        payload_tag: seg.payload_tag,
                        exact_arrival_time_s: t_boom,
                        propagation_dir: shock_normal,
                        impulse_ns: shock_normal * (seg.shock_impulse_ns * cyl_atten),
                        arrived_spl_db: seg.shock_spl_db - dist_loss_db,
                        observed_freq_hz: seg.n_wave_freq_hz * mach.min(3.5),
                        doppler_ratio: mach.min(3.5),
                        source_mach: mach,
                        mach_cone_half_angle_rad: mu_rad,
                    });
                }
            }
        }

        // Retire shells/wakes whose trailing horizon has passed `max_range_m`.
        self.spherical
            .retain(|w| (t_curr - w.emit_time_s) * w.medium.speed_mps <= w.max_range_m);
        self.supersonic_segments.retain(|s| {
            (t_curr - s.time_end_s) * s.medium.speed_mps <= s.max_lateral_range_m * 1.5
        });
    }

    fn alloc_id(&mut self) -> u64 {
        self.next_wave_id += 1;
        self.next_wave_id
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn causal_wave_bus_delivers_delayed_blast_doppler_and_emergent_mach2_sonic_boom() {
        let mut bus = CausalWaveBus::new();
        let mut arrivals = Vec::new();

        // 1. Ordnance detonation at origin (`t = 0.0 s`) in `343 m/s` air; observer `343 m` away!
        bus.emit_transient(
            CausalWaveKind::BlastShockwave,
            0xB004,
            Vec3::ZERO,
            Vec3::new(68.6, 0.0, 0.0), // Moving `+X` at `0.2 Mach` (`68.6 m/s`) -> `+X` observer hears `1.25x` pitch!
            WaveMedium::AIR_20C,
            1_200.0,
            155.0,
            220.0,
            1_000.0,
        );

        let obs_east = WaveReceiverSample {
            receiver_id: 1,
            position: Vec3::new(343.0, 0.0, 0.0),
            velocity: Vec3::ZERO,
            portal_override_distance_m: None,
        };
        let obs_west = WaveReceiverSample {
            receiver_id: 2,
            position: Vec3::new(-343.0, 0.0, 0.0),
            velocity: Vec3::ZERO,
            portal_override_distance_m: None,
        };

        // Step `0.90 s` (`54` ticks @ `60 Hz`): blast wave is at `308.7 m` -> DEAD SILENCE at `343 m`!
        for _ in 0..54 {
            bus.step_and_collect_arrivals(1.0 / 60.0, &[obs_east, obs_west], &mut arrivals);
        }
        assert!(
            arrivals.is_empty(),
            "wavefront must not arrive before r = c * t!"
        );

        // Step through `t = 1.05 s`: blast wave crosses `343 m` at `exact_arrival_time_s == 1.000 s`!
        for _ in 0..9 {
            bus.step_and_collect_arrivals(1.0 / 60.0, &[obs_east, obs_west], &mut arrivals);
        }
        assert_eq!(arrivals.len(), 2);
        let east_hit = arrivals.iter().find(|e| e.receiver_id == 1).unwrap();
        let west_hit = arrivals.iter().find(|e| e.receiver_id == 2).unwrap();
        assert!((east_hit.exact_arrival_time_s - 1.0).abs() < 1.0e-3);
        // Approaching source (`+X`) compresses wavelength (`doppler = 1 / 0.8 = 1.25`) vs receding (`1 / 1.2 = 0.833`)!
        assert!((east_hit.doppler_ratio - 1.25).abs() < 0.01);
        assert!((west_hit.doppler_ratio - (1.0 / 1.2)).abs() < 0.01);
        assert!(east_hit.impulse_ns.x > 0.0);

        // 2. Supersonic `Mach 2.0` (`686 m/s`) railgun slug flying from `x = 0` to `x = 686 m` over `[2.0 s, 3.0 s]`!
        let mut mach_bus = CausalWaveBus::new();
        let _ = mach_bus
            .emit_supersonic_segment(
                0x5106,
                Vec3::ZERO,
                Vec3::new(686.0, 0.0, 0.0),
                0.0,
                1.0,
                WaveMedium::AIR_20C,
                45.0,
                142.0,
                400.0,
                200.0,
            )
            .expect("Mach 2.0 segment registered");

        // Observer standing `r_perp = 34.3 m` off-axis at `z_par = 200.0 m`:
        // Exact analytical Mach 2.0 (`mu = 30 deg`, `cos(mu) = sqrt(3)/2 = 0.8660254`) boom time:
        //   `t_boom = 200 / 686 + (34.3 / 343) * 0.8660254 = 0.291545 + 0.0866025 = 0.37815 s`!
        // Notice slug passes `x = 200 m` at `t = 0.2915 s`, and the conical boom arrives `86.6 ms` AFTER flyby!
        let bystander = WaveReceiverSample {
            receiver_id: 99,
            position: Vec3::new(200.0, 34.3, 0.0),
            velocity: Vec3::ZERO,
            portal_override_distance_m: None,
        };
        let mut boom_events = Vec::new();
        for _ in 0..18 {
            // `0.30 s`: slug has already flown past `x = 200 m`, but Mach cone hasn't reached `y = 34.3 m` yet!
            mach_bus.step_and_collect_arrivals(1.0 / 60.0, &[bystander], &mut boom_events);
        }
        assert!(
            boom_events.is_empty(),
            "Mach cone has not reached y=34.3m at t=0.30s!"
        );

        for _ in 0..8 {
            mach_bus.step_and_collect_arrivals(1.0 / 60.0, &[bystander], &mut boom_events);
        }
        assert_eq!(boom_events.len(), 1);
        let boom = &boom_events[0];
        assert_eq!(boom.kind, CausalWaveKind::SupersonicMachCone);
        assert!((boom.source_mach - 2.0).abs() < 0.01);
        assert!((boom.mach_cone_half_angle_rad - std::f32::consts::FRAC_PI_6).abs() < 0.005);
        assert!((boom.exact_arrival_time_s - 0.378_15).abs() < 0.002);
    }
}
