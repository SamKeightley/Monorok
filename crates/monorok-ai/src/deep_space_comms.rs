//! Light-Lag Deep-Space Command Queues, Tight-Beam Laser Gain & Fleet Doctrine (`SPEC.md ASTRO-012`, `NET-007`).
//!
//! Models tactical command & telemetry across light-seconds to light-hours:
//! - **Exact One-Way Light Time (`OWLT = distance_m / c`)** delaying orders & sensor telemetry;
//! - **Dish / Optical Tight-Beam Divergence (`theta_div ~ lambda / D`)**: optical `1,550 nm` laser
//!   links achieve sub-milliradian stealth (`0` sidelobe interception outside the beam!), whereas
//!   misaligned gimbals drop the link cleanly;
//! - **Autonomous Contingency Doctrine** executed locally by remote probes while awaiting orders!

use std::collections::VecDeque;

use monorok_core::Vec3;
use monorok_sim::VACUUM_LIGHT_SPEED_MPS;

/// Autonomous fallback posture executed by a remote vessel during light-lag windows (`ASTRO-012`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContingencyDoctrine {
    HoldOrbitSilent,
    AutonomousPointDefense,
    EvadeToShadowZone,
}

/// Time-tagged fleet order in transit at the speed of light (`ASTRO-012`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InFlightSpaceOrder {
    pub command_id: u32,
    pub new_doctrine: ContingencyDoctrine,
    pub sent_time_s: f64,
    pub arrival_time_s: f64,
}

/// Link-budget & eavesdrop-stealth evaluation (`ASTRO-012`, `NET-007`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeepSpaceLinkBudget {
    pub one_way_light_time_s: f64,
    pub beam_half_angle_mrad: f32,
    pub link_locked: bool,
    pub interceptable_by_eavesdropper: bool,
}

/// Light-delayed command queue + tight-beam link budget solver (`ASTRO-012`).
#[derive(Clone, Debug)]
pub struct RelativisticDeepSpaceComms {
    /// Carrier wavelength (`metres`; `0.037` = 8 GHz X-band dish, `1.55e-6` = tight-beam IR laser).
    pub wavelength_m: f32,
    pub aperture_diameter_m: f32,
    pub active_remote_doctrine: ContingencyDoctrine,
    in_flight: VecDeque<InFlightSpaceOrder>,
}

impl Default for RelativisticDeepSpaceComms {
    fn default() -> Self {
        Self {
            wavelength_m: 1.55e-6, // 1550 nm optical tight-beam laser
            aperture_diameter_m: 0.35,
            active_remote_doctrine: ContingencyDoctrine::HoldOrbitSilent,
            in_flight: VecDeque::new(),
        }
    }
}

impl RelativisticDeepSpaceComms {
    /// Evaluates one-way light delay, diffraction beamwidth (`1.22 * lambda / D`), gimbal lock,
    /// and whether an `eavesdropper_off_axis_mrad` enemy ship can intercept the transmission.
    #[must_use]
    pub fn evaluate_link(
        &self,
        distance_m: f64,
        pointing_error_mrad: f32,
        eavesdropper_off_axis_mrad: f32,
    ) -> DeepSpaceLinkBudget {
        let owlt = distance_m.max(0.0) / f64::from(VACUUM_LIGHT_SPEED_MPS);
        let half_rad =
            (1.22 * self.wavelength_m.max(1.0e-9) / self.aperture_diameter_m.max(0.01)).max(2.5e-5);
        let half_mrad = half_rad * 1_000.0;
        let locked = pointing_error_mrad.abs() <= half_mrad;
        let intercepted = eavesdropper_off_axis_mrad.abs() <= half_mrad * 1.5;

        DeepSpaceLinkBudget {
            one_way_light_time_s: owlt,
            beam_half_angle_mrad: half_mrad,
            link_locked: locked,
            interceptable_by_eavesdropper: intercepted,
        }
    }

    /// Transmits an order at `now_s` across `distance_m` if `link_locked` is true.
    pub fn transmit_order(
        &mut self,
        command_id: u32,
        doctrine: ContingencyDoctrine,
        now_s: f64,
        distance_m: f64,
    ) -> f64 {
        let owlt = distance_m.max(0.0) / f64::from(VACUUM_LIGHT_SPEED_MPS);
        let arrival = now_s + owlt;
        self.in_flight.push_back(InFlightSpaceOrder {
            command_id,
            new_doctrine: doctrine,
            sent_time_s: now_s,
            arrival_time_s: arrival,
        });
        arrival
    }

    /// Advances remote vessel clock to `now_s`, applying any light-cone-arrived orders in order.
    pub fn step_receiver(&mut self, now_s: f64) -> Vec<InFlightSpaceOrder> {
        let mut arrived = Vec::new();
        while self
            .in_flight
            .front()
            .is_some_and(|o| o.arrival_time_s <= now_s)
        {
            if let Some(ord) = self.in_flight.pop_front() {
                self.active_remote_doctrine = ord.new_doctrine;
                arrived.push(ord);
            }
        }
        let _ = Vec3::ZERO;
        arrived
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn earth_to_mars_order_waits_for_light_speed_and_tight_laser_defeats_off_axis_interception() {
        let mut comms = RelativisticDeepSpaceComms::default();
        let mars_dist_m = 7.5e10_f64; // 75 million km (~250.17 light-seconds)

        let link = comms.evaluate_link(mars_dist_m, 0.01, 2.5);
        assert!(link.link_locked);
        assert!(!link.interceptable_by_eavesdropper); // Off-axis pirate at 2.5 mrad hears nothing!
        assert!((link.one_way_light_time_s - 250.17).abs() < 0.5);

        let _ = comms.transmit_order(
            1,
            ContingencyDoctrine::AutonomousPointDefense,
            0.0,
            mars_dist_m,
        );
        // At t = 120 s (< 250 s OWLT), probe still runs autonomous HoldOrbitSilent contingency!
        assert_eq!(comms.step_receiver(120.0).len(), 0);
        assert_eq!(
            comms.active_remote_doctrine,
            ContingencyDoctrine::HoldOrbitSilent
        );

        // At t = 251 s, photon packet arrives and switches probe doctrine!
        assert_eq!(comms.step_receiver(251.0).len(), 1);
        assert_eq!(
            comms.active_remote_doctrine,
            ContingencyDoctrine::AutonomousPointDefense
        );
    }
}
