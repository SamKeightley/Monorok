//! Unscripted Physical Trace-Evidence & Crime-Scene Timeline Reconstruction (`SPEC.md AI-011`).
//!
//! Passively distills Newton-cooling thermal residuals (`T(t) = T_env + dT_0 * exp(-k * dt)`),
//! `PhysicalSubstance` boot/tool contact transfers, cryo-brittle fractures, and `ChronoSurfaceHistory`
//! temper-oxide torch cuts into a queryable chronological causal graph for both AI investigators
//! and player detective visors.

use monorok_core::Vec3;

/// Physical evidence modality recorded in a [`ForensicCausalGraph`] (`AI-011`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ForensicTraceKind {
    /// Heated/cooled surface whose elapsed age is inverted via Newton's Law of Cooling.
    ThermalResidual {
        measured_kelvin: f32,
        initial_delta_kelvin: f32,
        cooling_rate_s_inv: f32,
    },
    /// Micro-transfer of foreign `PhysicalSubstance` (`mud`, `ash`, `oil`) with foot/tool impulse.
    SubstanceTransfer {
        substance_tag: &'static str,
        contact_impulse_ns: f32,
        decay_half_life_s: f32,
        remaining_fraction_01: f32,
    },
    /// Metallurgical Airy oxide thin-film cut (`502 K` straw -> `590 K` temper blue).
    MetallurgicalTorchCut {
        thin_film_nm: f32,
        inferred_peak_kelvin: f32,
        recorded_age_s: f32,
    },
    /// Brittle fracture below ductile-to-brittle transition temperature (`CryoShatter`).
    BrittleCryoFracture {
        fracture_kelvin: f32,
        recorded_age_s: f32,
    },
}

/// Raw physical trace sample in world space (`AI-011`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ForensicTraceNode {
    pub id: u32,
    pub position: Vec3,
    pub actor_signature_hash: u64,
    pub kind: ForensicTraceKind,
}

/// Reconstructed chronological event deduced from physical laws (`AI-011`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ForensicDeduction {
    pub trace_id: u32,
    pub position: Vec3,
    pub actor_signature_hash: u64,
    pub estimated_age_s: f32,
    pub estimated_timestamp_s: f32,
    pub confidence_01: f32,
    pub summary_tag: &'static str,
    pub predecessor_trace_id: Option<u32>,
}

/// Compact per-room physical trace graph (`< 16 KiB`, `AI-011`).
#[derive(Clone, Debug, Default)]
pub struct ForensicCausalGraph {
    traces: Vec<ForensicTraceNode>,
}

impl ForensicCausalGraph {
    #[must_use]
    pub fn new() -> Self {
        Self { traces: Vec::new() }
    }

    pub fn record_trace(
        &mut self,
        position: Vec3,
        actor_signature_hash: u64,
        kind: ForensicTraceKind,
    ) -> u32 {
        let id = self.traces.len() as u32;
        self.traces.push(ForensicTraceNode {
            id,
            position,
            actor_signature_hash,
            kind,
        });
        id
    }

    #[must_use]
    pub fn traces(&self) -> &[ForensicTraceNode] {
        &self.traces
    }

    /// Inverts Newton's Law of Cooling (`T - T_env = dT_0 * exp(-k * t)`) and volatile decay curves
    /// to reconstruct the chronological sequence of events (`oldest -> newest`) and causal links.
    #[must_use]
    pub fn reconstruct_timeline(
        &self,
        current_time_s: f32,
        ambient_kelvin: f32,
    ) -> Vec<ForensicDeduction> {
        let mut out: Vec<ForensicDeduction> = self
            .traces
            .iter()
            .map(|tr| {
                let (age_s, conf, tag) = match tr.kind {
                    ForensicTraceKind::ThermalResidual {
                        measured_kelvin,
                        initial_delta_kelvin,
                        cooling_rate_s_inv,
                    } => {
                        let cur_dt = measured_kelvin - ambient_kelvin;
                        let ratio = (cur_dt / initial_delta_kelvin.max(0.1)).clamp(1.0e-4, 1.0);
                        let age = -ratio.ln() / cooling_rate_s_inv.max(1.0e-5);
                        let conf = (ratio * 1.4).clamp(0.25, 0.99);
                        (age, conf, "ThermalResidual")
                    }
                    ForensicTraceKind::SubstanceTransfer {
                        decay_half_life_s,
                        remaining_fraction_01,
                        ..
                    } => {
                        let rem = remaining_fraction_01.clamp(1.0e-4, 1.0);
                        let lambda = std::f32::consts::LN_2 / decay_half_life_s.max(1.0);
                        let age = -rem.ln() / lambda;
                        (age, rem.clamp(0.30, 0.96), "SubstanceTransfer")
                    }
                    ForensicTraceKind::MetallurgicalTorchCut { recorded_age_s, .. } => {
                        (recorded_age_s.max(0.0), 0.95, "PlasmaTorchTemperCut")
                    }
                    ForensicTraceKind::BrittleCryoFracture { recorded_age_s, .. } => {
                        (recorded_age_s.max(0.0), 0.97, "CryoBrittleShatter")
                    }
                };
                ForensicDeduction {
                    trace_id: tr.id,
                    position: tr.position,
                    actor_signature_hash: tr.actor_signature_hash,
                    estimated_age_s: age_s,
                    estimated_timestamp_s: current_time_s - age_s,
                    confidence_01: conf,
                    summary_tag: tag,
                    predecessor_trace_id: None,
                }
            })
            .collect();

        // Sort oldest -> newest (`estimated_timestamp_s` ascending):
        out.sort_by(|a, b| a.estimated_timestamp_s.total_cmp(&b.estimated_timestamp_s));

        // Link causal chain across traces sharing an `actor_signature_hash`:
        for i in 1..out.len() {
            let actor = out[i].actor_signature_hash;
            if let Some(prev) = out[..i]
                .iter()
                .rev()
                .find(|p| p.actor_signature_hash == actor)
            {
                out[i].predecessor_trace_id = Some(prev.trace_id);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn newton_cooling_inversion_and_scuff_decay_reconstruct_exact_crime_chronology() {
        let mut graph = ForensicCausalGraph::new();
        let ambient_k = 293.0;
        let intruder = 0xDEAD_BEEF_u64;

        // Event C (most recent, 30 s ago): Heated gun barrel / chair (`dT_0 = 80 K`, `k = 0.02 s^-1`)
        let t_30s = ambient_k + 80.0 * (-0.02_f32 * 30.0).exp();
        let id_c = graph.record_trace(
            Vec3::new(2.0, 1.0, -1.0),
            intruder,
            ForensicTraceKind::ThermalResidual {
                measured_kelvin: t_30s,
                initial_delta_kelvin: 80.0,
                cooling_rate_s_inv: 0.02,
            },
        );

        // Event A (oldest, 120 s ago): Boot mud transfer at window (`half_life = 120 s` -> 0.50 left!)
        let id_a = graph.record_trace(
            Vec3::new(-4.0, 0.0, 2.0),
            intruder,
            ForensicTraceKind::SubstanceTransfer {
                substance_tag: "CanyonMud",
                contact_impulse_ns: 420.0,
                decay_half_life_s: 120.0,
                remaining_fraction_01: 0.50,
            },
        );

        // Event B (middle, 75 s ago): Cryo-shattered vault lock at 82 K
        let id_b = graph.record_trace(
            Vec3::new(0.0, 1.2, 0.0),
            intruder,
            ForensicTraceKind::BrittleCryoFracture {
                fracture_kelvin: 82.0,
                recorded_age_s: 75.0,
            },
        );

        let chain = graph.reconstruct_timeline(300.0, ambient_k);
        assert_eq!(chain.len(), 3);
        assert_eq!(chain[0].trace_id, id_a);
        assert_eq!(chain[1].trace_id, id_b);
        assert_eq!(chain[2].trace_id, id_c);
        assert!((chain[0].estimated_age_s - 120.0).abs() < 0.2);
        assert!((chain[2].estimated_age_s - 30.0).abs() < 0.2);
        assert_eq!(chain[1].predecessor_trace_id, Some(id_a));
        assert_eq!(chain[2].predecessor_trace_id, Some(id_b));
    }
}
