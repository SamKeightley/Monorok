#![forbid(unsafe_code)]
//! `monorok`: Friendly public facade for the Monorok Engine (`SPEC.md API-001`..`API-006`, `GEN-006`).
//!
//! Every subsystem is compile-time feature-gated (`GEN-006`), while every lower layer remains
//! publicly accessible (`DESIGN.md` Principle 1: *Layers with escape hatches*).
//!
//! # 12-Line Minimal Playable Game (`API-001`)
//! ```rust
//! use monorok::prelude::*;
//!
//! struct CubeGame { cube: Entity }
//! impl Game for CubeGame {
//!     fn setup(ctx: &mut EngineContext) -> Self {
//!         Self { cube: ctx.spawn_lit_mesh(Vec3::new(0.0, 1.0, -5.0), 1) }
//!     }
//!     fn fixed_update(&mut self, ctx: &mut EngineContext, dt: f32) {
//!         ctx.translate(self.cube, Vec3::new(ctx.axis(ActionId(1)) * 4.0 * dt, 0.0, 0.0));
//!     }
//! }
//! let summary = Engine::default().run_headless::<CubeGame>(10);
//! assert_eq!(summary.fixed_ticks_run, 10);
//! ```

pub mod adversarial_architect;
#[cfg(feature = "audio")]
pub mod audio_bridge;
pub mod contract_synthesizer;
#[cfg(feature = "editor")]
pub mod creator_editor;
pub mod inverse_solver;
#[cfg(feature = "dev-overlay")]
pub mod live_overlay;
pub mod multiverse;
pub mod plugins;
pub mod scene_prover;
#[cfg(feature = "scripting")]
mod script_host;
pub mod temporal_hot_reload;
pub mod transactional_tick;

/// Unified runtime `.mrk`/`.mrkpak` container and source codec re-exports (`AST-001`..`AST-009`).
#[cfg(feature = "assets")]
pub mod assets {
    pub use monorok_assets::*;
    #[cfg(feature = "codecs")]
    pub use monorok_codecs::*;
}

#[cfg(all(feature = "physics", feature = "ai"))]
pub use adversarial_architect::CompiledEncounterResult;
pub use adversarial_architect::{AdversarialSceneCompiler, EncounterDesignContract};
#[cfg(feature = "audio")]
pub use audio_bridge::{
    AudioClipBinding, AudioClipId, AudioCmdRing, AudioHostQueue, AudioMixerCommand,
    AudioScenePlanner, LiveAudioBridge, LoopStreamCmd, OneShotAudioCmd, BUILTIN_AUDIO_CLIP_COUNT,
};
pub use contract_synthesizer::{
    ContractSynthesisReport, PlayableVaultContract, PlaystyleArchetype,
    SymplecticContractSynthesizer, VaultSolidBox,
};
#[cfg(feature = "editor")]
pub use creator_editor::CreatorEditor;
#[cfg(feature = "physics")]
pub use inverse_solver::InverseCausalSolution;
pub use inverse_solver::{InverseSolverConfig, InverseTimelineSolver};
#[cfg(feature = "dev-overlay")]
pub use live_overlay::{LiveGizmoAxis, LiveGizmoMode, LiveInspectorOverlay};
pub use monorok_2d as gfx2d;
#[cfg(feature = "ai")]
pub use monorok_ai::{
    BallisticInterceptEnvelope, CamouflageEvaluation, ConditionedResponse, ContingencyDoctrine,
    CryoBolometricSpaceStealth, DeepSpaceLinkBudget, EpistemicRumor, ErgodicInformationCamouflage,
    FireControlArc, FireControlSolution, ForensicCausalGraph, ForensicDeduction, ForensicTraceKind,
    ForensicTraceNode, GossipChannelEdge, GossipLinkMedium, InFlightSpaceOrder, LightSpectrumClass,
    MemeticGossipNetwork, MrsiSalvoEntry, PavlovianThreatConditioner, RelativisticDeepSpaceComms,
    RetinalAcuityReport, ScotopicPhotopigmentRetina, SpaceIrSignatureReport, StimulusEvaluation,
    TacticalTomManeuver, TheoryOfMindDeceptionPlanner,
};
#[cfg(feature = "audio")]
pub use monorok_audio::{
    AcousticReflectorSample, BiosonarMaterialClass, ChronoAcousticEchoTomography,
    EchoTomographyReturn, PhononicBandgapMetamaterial, PhononicTransmission,
};
pub use monorok_core as core;
pub use monorok_core::{
    ArtStyleMode, DisplayTonemap, GpuFrameTimings, PhysicalSubstance, WeatherMode,
};
pub use monorok_ecs as ecs;
pub use monorok_ecs::{
    EpistemicBeliefWorld, EpistemicSurpriseEvent, EpistemicSurpriseKind, SubjectiveRenderState,
};
pub use monorok_input as input;
pub use monorok_math as math;
pub use monorok_platform as platform;
pub use monorok_platform::{FileChangeEvent, WindowBackendPreference};
#[cfg(all(feature = "backend-dx12", feature = "shaders", target_os = "windows"))]
pub use monorok_render::Dx12PersistentGpuCache;
#[cfg(all(
    feature = "shaders",
    any(
        all(
            feature = "backend-vulkan",
            any(target_os = "windows", target_os = "linux")
        ),
        all(feature = "backend-dx12", target_os = "windows")
    )
))]
pub use monorok_render::FrameOutcome;
#[cfg(all(
    feature = "backend-vulkan",
    feature = "shaders",
    any(target_os = "windows", target_os = "linux")
))]
pub use monorok_render::WindowedPersistentGpuCache;
pub use monorok_scene as scene;
#[cfg(feature = "animation")]
pub use monorok_scene::RuntimeSkinnedRig;
pub use monorok_scene::{
    particle_burst_to_gpu, BiomePatch, BiomeStepReport, CanopyOccluderAabb, CompressedTextureAsset,
    CompressedTextureFormat, CompressedTextureMip, ConformalPortalLink, CryogenicSurfaceGlazing,
    CryogenicSurfaceState, DirectGpuInstanceDesc, EngineAssetStore, ErosionStepReport,
    GeomorphicErosionField, GpuXrayParticleCollisionTables, GpuXrayParticleDispatch,
    GpuXrayParticlePoolClear, GpuXrayParticleQuadSpan, GpuXrayParticleStaticTables, MeshLodStep,
    MetricPortalManifold, OverlayLayerDesc, PhototropicBiomeField, PlayerIntentBranch,
    PluvialCanopyHydrology, PortalAperture, PortalRaySegment, PortalTraversalState,
    PrecipitationPhase, PredictedSectorPrefetch, PredictedVsmPagePrefetch, RuntimeFoliageLayerDesc,
    RuntimeMaterialDesc, RuntimeMeshAsset, RuntimeTerrainDesc, RuntimeTextureAsset,
    RuntimeVfxEmitterDesc, SceneEnvironment, SpeculativePrefetchPlan, SpeculativeSectorStreamer,
    SubstrateThermalBacking, SurfaceInteractionStamp, SynopticFrontTarget,
    SynopticWeatherFrontContinuum, TuringMorphogenesisShader, TuringPatternPreset,
    WeatherContinuumReport, WetSurfaceAppearance,
};
pub use monorok_sim as sim;
pub use monorok_sim::{
    evaluate_tof_gated_radiance, paschen_breakdown_volts, q16_mul_exact32, AerocaptureStepReport,
    BernoulliCavitationWake, BlastEvaluationReport, CapacitorBank, CausalLightconeRelativity,
    CausalWaveBus, CausalWaveKind, CavitationEvaluation, CavitationFluidProps,
    ChemosensoryParamsQ16, ChemosensoryPlumeField, ChokedBlowdownHullBreach, ChronoSurfaceHistory,
    ConfocalNlosScanner, CoronaSignifier, CoupledSubstanceState, DcSourceBranch,
    DetonationBlastWaveField, DiegeticSpectrumField, DilatantFootstepState, ElectrodeMetal,
    ElectrodynamicTetherGravityGrad, ElectrostaticNode, EmLinkEvaluation, EmSpectrumBand,
    EntropySharcGrid, ExposedTerminalPair, FeistelStarField, FriedlanderSample,
    GalvanicCorrosionCell, GalvanicStepReport, GpuChemosensoryCellQ16, GpuEntropySharcCell,
    GpuIsomorphicQ16Cell, GranularJammingVault, HohmannTransferPlan, HullBlowdownReport,
    HypervelocityImpactOutcome, InteriorPseudoforceReport, IsomorphicComputeField,
    IsomorphicFieldParamsQ16, KirchhoffGridSolver, KirchhoffStepReport, LorentzEddyBrakeField,
    LorentzInteractionReport, MagneticConductorProps, MagnetosphericRadiationBelt,
    MarshallPalmerRainSpectrum, MirageRefractiveGradient, NestedInertialFrameBridge,
    OracleStarSystemState, OrbitalBody64, ParticleBurst, PaschenArcEvent, PhaseCell,
    PhaseChangeContinuum, PhaseSignifiers, PhaseState, PhotoelasticEvaluation,
    PhotoelasticStressOptics, PhotonSailEvaluation, PhotonSailRadiationPressure,
    PiezoCrystalProfile, PiezoHarvestPulse, PiezoMechanoElectricCoupler, QuenchInteractionResult,
    RadiationExposureReport, RadiationShieldLayer, RadiatorThermalReport, RainSpectrumEvaluation,
    RainSurfaceAcousticProfile, RcsAllocationSolution, RcsControlAllocationMatrix,
    RcsThrusterNozzle, RefractedRayResult, ResistiveBranch, RespiratoryExposure,
    RetardedObservation, SpectrumPartitionSlab, StefanBoltzmannRadiatorLoop, StellarClass,
    StressOpticProfile, SubstanceElectricalConductivity, SubstanceEntropyCoupling,
    SubstanceImpactSparks, SubstancePhaseProfile, SuttonGravesAerocaptureSheath,
    SymplecticOrbitalPropagator, TetherTidalReport, ThermalMagneticBreaker, TmrVoteOutcome,
    TofPulseGateConfig, TriboAffinity, TriboelectricChargeField, UltrasonicResonanceState,
    WaveArrivalEvent, WaveMedium, WaveReceiverSample, WhippleHypervelocitySpall, WorldlineEvent,
    GRAVITATIONAL_CONSTANT_SI,
};
#[cfg(feature = "physics")]
pub use multiverse::{
    combined_causal_digest, MultiverseEngine, SpeculativeBranchOutcome, TimelineBranch,
};
pub use multiverse::{SpeculativeTrajectoryPoint, TimelineId};
pub use plugins::{
    AppBuilder, AppState, Plugin, RunIfInState, State, StateMachine, WindowHostControl,
};
pub use scene_prover::{
    InvariantSwarmProver, SceneInvariant, SceneProverConfig, StateCoverageBitmap,
};
#[cfg(feature = "physics")]
pub use scene_prover::{ProverViolationWitness, SceneProofReport};
#[cfg(feature = "physics")]
pub use temporal_hot_reload::TemporalHotReloadSession;
pub use temporal_hot_reload::{
    EntityTrajectoryComparison, TemporalReprojectionReport, TemporalSpliceMode,
};
pub use transactional_tick::{
    FaultDomainId, QuarantineIncident, TickFaultKind, TransactionCommitReport,
    TransactionalTickSandbox, MAX_INCIDENT_CAPSULE_BYTES,
};

#[cfg(feature = "ai")]
pub use monorok_ai as ai;
#[cfg(feature = "ai")]
pub use monorok_ai::{
    ObserverRetinaState, PerceptualSalienceCortex, SalienceEvaluation, VisualTargetSample,
};
#[cfg(feature = "animation")]
pub use monorok_anim as anim;
#[cfg(feature = "audio")]
pub use monorok_audio as audio;
#[cfg(feature = "audio")]
pub use monorok_audio::{LithicWaveNetwork, SeismicArrival, SolidWaveNode};
#[cfg(feature = "codecs")]
pub use monorok_codecs as codecs;
#[cfg(feature = "net")]
pub use monorok_net as net;
#[cfg(feature = "physics")]
pub use monorok_physics as physics;
#[cfg(feature = "physics")]
pub use monorok_physics::{
    AcousticShooterFix, AcousticShotArrival, BallisticAtmosphere, BallisticFlightState,
    BallisticProjectileSpec, CollapseEvaluationReport, DragLawModel, ExternalBallisticsSolver6Dof,
    StructuralCreakEvent, StructuralEquilibriumGraph, StructuralMember,
    SupersonicCrackBoomWavefront, TerminalImpactOutcome,
};
#[cfg(feature = "render")]
pub use monorok_render as render;
#[cfg(feature = "replay")]
pub use monorok_replay as replay;
#[cfg(feature = "render")]
pub use monorok_rhi as rhi;
#[cfg(feature = "backend-dx12")]
pub use monorok_rhi_dx12 as rhi_dx12;
#[cfg(feature = "backend-metal")]
pub use monorok_rhi_metal as rhi_metal;
#[cfg(feature = "backend-vulkan")]
pub use monorok_rhi_vk as rhi_vulkan;
#[cfg(feature = "scripting")]
pub use monorok_script as script;
#[cfg(feature = "shaders")]
pub use monorok_shader as shader;
#[cfg(feature = "studio")]
pub use monorok_studio as studio;
#[cfg(feature = "ui")]
pub use monorok_ui as ui;

/// Resolves the engine's `.slang` shader directory (`./shaders` if present, otherwise Monorok's
/// Cargo Git-checkout `shaders/` folder) so downstream games pulling `monorok` from GitHub find
/// all built-in shaders automatically regardless of working directory.
#[must_use]
pub fn engine_shaders_dir() -> std::path::PathBuf {
    let local = std::path::Path::new("shaders");
    if local.join("common.slang").is_file() {
        return local.to_path_buf();
    }
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(std::path::Path::parent)
        .map_or_else(|| local.to_path_buf(), |root| root.join("shaders"))
}

/// Encodes an `RGBA8` framebuffer and writes it to `path` as a standard PNG screenshot (`AST-001`).
///
/// # Errors
/// Returns an actionable error string if PNG encoding or disk creation fails.
#[cfg(feature = "codecs")]
pub fn save_screenshot_png(
    path: &std::path::Path,
    width: u32,
    height: u32,
    rgba8: &[u8],
) -> Result<(), String> {
    let png = monorok_codecs::encode_rgba8_to_png(width, height, rgba8)
        .map_err(|e| format!("PNG encode failed: {e}"))?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| {
                format!("failed to create screenshot dir {}: {e}", parent.display())
            })?;
        }
    }
    std::fs::write(path, png)
        .map_err(|e| format!("failed to write screenshot {}: {e}", path.display()))
}

mod engine_context;
mod hot_reload;
mod runner;
mod session;
#[cfg(test)]
mod tests;

#[cfg(all(feature = "assets", feature = "animation"))]
pub use engine_context::convert_glb_skin_and_animations;
pub use engine_context::EngineContext;
#[cfg(feature = "assets")]
pub use engine_context::{SpawnedGlbBundle, SpawnedGlbSceneHierarchy};
pub use hot_reload::{HotReloadCoordinator, HotReloadStepReport};
pub use runner::{Engine, EngineRunSummary, Game};

/// Ergonomic single-import prelude without lifetime juggling (`API-003`).
pub mod prelude {
    pub use crate::{
        AppBuilder, AppState, ArtStyleMode, DisplayTonemap, Engine, EngineContext,
        EngineRunSummary, Game, MeshLodStep, Plugin, RunIfInState, RuntimeMaterialDesc,
        RuntimeMeshAsset, RuntimeVfxEmitterDesc, SceneEnvironment, State, StateMachine,
        SurfaceInteractionStamp, TimelineId, WeatherMode, WindowBackendPreference,
        WindowHostControl,
    };
    #[cfg(feature = "audio")]
    pub use crate::{AudioClipBinding, AudioClipId, AudioHostQueue};
    #[cfg(feature = "physics")]
    pub use crate::{MultiverseEngine, SpeculativeBranchOutcome, TimelineBranch};
    pub use monorok_2d::{
        CameraCanvas2D, Canvas2D, DynamicMsdfFontAtlas, Sprite, SpriteBatcher, TileFlipbook,
        TilemapLayer, TilemapProjection,
    };
    #[cfg(feature = "ai")]
    pub use monorok_ai::{
        AcousticAiSensor, AcousticStimulus, AcousticStimulusKind, AiAlertState,
        ForesightTacticalPlanner, NavMesh, NavMeshBuildConfig,
    };
    #[cfg(feature = "audio")]
    pub use monorok_audio::{
        extract_portals_from_wall_aabbs, synthesize_substance_impact_pcm, AcousticMaterial,
        AcousticPortal, AcousticPortalGraph, ReverbZone3D,
    };
    #[cfg(feature = "codecs")]
    pub use monorok_codecs::{encode_mrkvid, MrkVideoHeader, ProceduralImage, VideoStreamDecoder};
    pub use monorok_core::{FixedClock, Handle, PhysicalSubstance, StableId};
    pub use monorok_ecs::{
        ArchetypeFilter, ArchetypeMask, Children, Entity, Event, Events, HierarchyPropagateSystem,
        LocalTransform, Parent, PerceptualAttentionSignal, PerceptualLodConfig,
        PerceptualLodScheduler, PerceptualSimTier, PointLight, Renderable, Resource, RigidBodyMode,
        ScheduleStage, SpotLight, Transform, Velocity, World,
    };
    pub use monorok_input::{ActionId, ActionKind, ActionMap, InputSource, KeyCode, MouseButton};
    pub use monorok_math::{
        point_in_triangle_2d, segment_intersection_2d, world_to_screen_px, Camera2D, CameraRig3D,
        CameraRigMode3D, Circle, Color, Ease, F32x8, Mat4, Quat, Rect, Vec2, Vec3, Vec3x8, Vec4,
        ViewportRay,
    };
    #[cfg(feature = "physics")]
    pub use monorok_physics::{
        fracture_box_voronoi, BodyHandle, ClothPatch, ColliderShape, CollisionEvent,
        CollisionLayers, JointConstraint, LockedAxes, PhysicsBodyLink, PhysicsSurfaceKind,
        PhysicsSyncBridge, PhysicsWorld, RigidBodyDesc, RopeChain, Sensor, SoftBodyObstacle,
        SpatialQueryFilter, VoronoiFractureShard,
    };
    pub use monorok_scene::{
        evaluate_wave_probe_cpu, particle_burst_to_gpu, GpuDecalCmd, GpuFogVolume,
        GpuWaveProbeQuery, GpuWaveProbeResult, Prefab, Scene, SceneId, SceneManager,
    };
    #[cfg(feature = "ui")]
    pub use monorok_ui::{
        eval_math_expr, AreaSplitLayout, CommandPaletteEntry, DragResponse, ImmediateUi, PieSlice,
        StatusHint, UiId, UiInputFrame, UiLayer, UiTheme, WorkspaceRects,
    };
}
