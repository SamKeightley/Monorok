#![forbid(unsafe_code)]
//! `monorok-sim`: Domain simulators split out of `monorok-core`.
//!
//! Aerocapture, cavitation, orbital propagation, photon sails, radiators, corrosion, tethers,
//! and the other deterministic physical subsystems. Handles, jobs, the profiler, the FNV hasher,
//! [`PhysicalSubstance`](monorok_core::PhysicalSubstance), and `monorok-math` re-exports stay in
//! `monorok-core`.

pub mod aerocapture_sheath;
pub mod bernoulli_cavitation;
pub mod causal_wave;
pub mod chemosensory_plume;
pub mod detonation_blast;
pub mod electrodynamic_tether;
pub mod entropy_continuum;
pub mod feistel_star_field;
pub mod galvanic_corrosion;
pub mod granular_jamming;
pub mod hull_blowdown;
pub mod isomorphic_field;
pub mod kirchhoff_grid;
pub mod lightcone_relativity;
pub mod lorentz_eddy;
pub mod mirage_refraction;
pub mod nested_frames;
pub mod orbital_propagator;
pub mod phase_change;
pub mod photoelastic_optics;
pub mod photon_sail;
pub mod piezo_coupler;
pub mod radiation_belt;
pub mod rain_spectrum;
pub mod rcs_allocator;
pub mod space_radiators;
pub mod spectrum_field;
pub mod substance_sparks;
pub mod surface_history;
pub mod tof_lidar;
pub mod triboelectric_field;
pub mod wave_probes;
pub mod whipple_spall;

pub use aerocapture_sheath::{AerocaptureStepReport, SuttonGravesAerocaptureSheath};
pub use bernoulli_cavitation::{
    BernoulliCavitationWake, CavitationEvaluation, CavitationFluidProps,
};
pub use causal_wave::{
    CausalWaveBus, CausalWaveKind, WaveArrivalEvent, WaveMedium, WaveReceiverSample,
};
pub use chemosensory_plume::{
    ChemosensoryParamsQ16, ChemosensoryPlumeField, GpuChemosensoryCellQ16, RespiratoryExposure,
    LIMITING_OXYGEN_Q16,
};
pub use detonation_blast::{BlastEvaluationReport, DetonationBlastWaveField, FriedlanderSample};
pub use electrodynamic_tether::{ElectrodynamicTetherGravityGrad, TetherTidalReport};
pub use entropy_continuum::{
    CoupledSubstanceState, EntropySharcGrid, GpuEntropySharcCell, QuenchInteractionResult,
    SubstanceEntropyCoupling, SubstanceThermoProfile, AMBIENT_KELVIN, DRAPER_GLOW_KELVIN,
    ENTROPY_SHARC_CELL_COUNT,
};
pub use feistel_star_field::{FeistelStarField, OracleStarSystemState, StellarClass};
pub use galvanic_corrosion::{
    ElectrodeMetal, GalvanicCorrosionCell, GalvanicStepReport, FARADAY_CONSTANT_C_MOL,
    WATER_ELECTROLYSIS_THRESHOLD_V,
};
pub use granular_jamming::{DilatantFootstepState, GranularJammingVault};
pub use hull_blowdown::{ChokedBlowdownHullBreach, HullBlowdownReport};
pub use isomorphic_field::{
    q16_mul_exact32, GpuIsomorphicQ16Cell, IsomorphicComputeField, IsomorphicFieldParamsQ16,
    Q16_ONE,
};
pub use kirchhoff_grid::{
    CapacitorBank, DcSourceBranch, ExposedTerminalPair, KirchhoffGridSolver, KirchhoffStepReport,
    ResistiveBranch, SubstanceElectricalConductivity, ThermalMagneticBreaker,
};
pub use lightcone_relativity::{CausalLightconeRelativity, RetardedObservation, WorldlineEvent};
pub use lorentz_eddy::{LorentzEddyBrakeField, LorentzInteractionReport, MagneticConductorProps};
pub use mirage_refraction::{MirageRefractiveGradient, RefractedRayResult};
pub use nested_frames::{InteriorPseudoforceReport, NestedInertialFrameBridge};
pub use orbital_propagator::{
    HohmannTransferPlan, OrbitalBody64, SymplecticOrbitalPropagator, GRAVITATIONAL_CONSTANT_SI,
};
pub use phase_change::{
    PhaseCell, PhaseChangeContinuum, PhaseSignifiers, PhaseState, SubstancePhaseProfile,
    UNIVERSAL_GAS_CONSTANT_J_MOL_K,
};
pub use photoelastic_optics::{
    PhotoelasticEvaluation, PhotoelasticStressOptics, StressOpticProfile,
};
pub use photon_sail::{PhotonSailEvaluation, PhotonSailRadiationPressure};
pub use piezo_coupler::{
    PiezoCrystalProfile, PiezoHarvestPulse, PiezoMechanoElectricCoupler, UltrasonicResonanceState,
};
pub use radiation_belt::{
    MagnetosphericRadiationBelt, RadiationExposureReport, RadiationShieldLayer, TmrVoteOutcome,
};
pub use rain_spectrum::{
    MarshallPalmerRainSpectrum, RainSpectrumEvaluation, RainSurfaceAcousticProfile,
};
pub use rcs_allocator::{RcsAllocationSolution, RcsControlAllocationMatrix, RcsThrusterNozzle};
pub use space_radiators::{
    RadiatorThermalReport, StefanBoltzmannRadiatorLoop, COSMIC_BACKGROUND_KELVIN,
    SOLAR_CONSTANT_1AU_W_M2, STEFAN_BOLTZMANN_W_M2_K4,
};
pub use spectrum_field::{
    DiegeticSpectrumField, EmLinkEvaluation, EmSpectrumBand, SpectrumPartitionSlab,
};
pub use surface_history::ChronoSurfaceHistory;
pub use tof_lidar::{
    evaluate_tof_gated_radiance, ConfocalNlosScanner, NlosReconstructedPeak, NlosReflectorTarget,
    NlosRelayPatchHistogram, TofPulseGateConfig, VACUUM_LIGHT_SPEED_MPS,
};
pub use triboelectric_field::{
    paschen_breakdown_volts, CoronaSignifier, ElectrostaticNode, PaschenArcEvent, TriboAffinity,
    TriboelectricChargeField,
};
pub use whipple_spall::{HypervelocityImpactOutcome, WhippleHypervelocitySpall};

pub use wave_probes::{
    evaluate_wave_probe_cpu, GpuWaveProbeQuery, GpuWaveProbeResult, WAVE_PROBE_MODE_ACOUSTIC_IR,
    WAVE_PROBE_MODE_ALL, WAVE_PROBE_MODE_PHOTOMETRIC, WAVE_PROBE_MODE_RADAR_CONE,
};

pub use substance_sparks::SubstanceImpactSparks;
