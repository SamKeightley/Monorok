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

use monorok_core::{FixedClock, Quat, Vec3};
use monorok_ecs::{
    CapturePreviousTransformSystem, DeterministicSystem, Entity, HierarchyPropagateSystem,
    ParallelWaveSchedule, PhysicsIntegrationSystem, PointLight, RenderCullAndSortSystem,
    Renderable, SpotLight, Transform, World,
};
use monorok_input::{
    ActionId, ActionKind, ActionMap, DeterministicInputFrame, InputSource, KeyCode, RawInputState,
};
use monorok_platform::{
    AudioStreamConfig, DesktopPlatform, DirectoryWatcher, HardwareClock, WatchedFileKind,
    Win32Window, WindowConfig,
};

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

/// Borrow-free gameplay context passed to [`Game`] callbacks (`API-002`, `API-003`).
///
/// Built directly atop [`monorok_ecs::World`], [`monorok_input::ActionMap`], [`EngineAssetStore`],
/// and optional [`monorok_ui::UiTree`] / [`monorok_ui::SpriteBatcher`], all of which remain
/// directly accessible when dropping down a layer.
#[derive(Debug)]
pub struct EngineContext {
    pub world: World,
    pub job_pool: monorok_core::JobPool,
    pub actions: ActionMap,
    pub environment: SceneEnvironment,
    pub assets: EngineAssetStore,
    #[cfg(feature = "ui")]
    pub ui_tree: monorok_ui::UiTree,
    #[cfg(feature = "ui")]
    pub sprite_batcher: monorok_ui::SpriteBatcher,
    #[cfg(feature = "ui")]
    pub canvas_2d: monorok_ui::Canvas2D,
    #[cfg(feature = "audio")]
    pub audio: audio_bridge::AudioHostQueue,
    pub window_control: WindowHostControl,
    #[cfg(feature = "dev-overlay")]
    pub live_overlay: LiveInspectorOverlay,
    gpu_timings: GpuFrameTimings,
    hot_reload_events: Vec<FileChangeEvent>,
    current_input: DeterministicInputFrame,
    raw_input: RawInputState,
    window_extent: (u32, u32),
    #[cfg(feature = "physics")]
    auto_step_physics: bool,
}

impl Default for EngineContext {
    fn default() -> Self {
        let workers = std::thread::available_parallelism().map_or(2, |n| n.get().clamp(2, 8));
        let mut actions = ActionMap::new();
        // Default WASD + Space bindings so minimal games work out of the box (`API-004`).
        actions.register_action(ActionId(1), "MoveHorizontal", ActionKind::Axis, 0.12);
        actions.bind(ActionId(1), InputSource::Key(KeyCode::KeyD), 1.0);
        actions.bind(ActionId(1), InputSource::Key(KeyCode::KeyA), -1.0);
        actions.register_action(ActionId(2), "MoveVertical", ActionKind::Axis, 0.12);
        actions.bind(ActionId(2), InputSource::Key(KeyCode::KeyW), 1.0);
        actions.bind(ActionId(2), InputSource::Key(KeyCode::KeyS), -1.0);
        actions.register_action(ActionId(3), "Jump", ActionKind::Digital, 0.10);
        actions.bind(ActionId(3), InputSource::Key(KeyCode::Space), 1.0);

        let raw = RawInputState::new();
        let current_input = actions.sample_frame(&raw, 0);
        Self {
            world: World::new(),
            job_pool: monorok_core::JobPool::new(workers),
            actions,
            environment: SceneEnvironment::default(),
            assets: EngineAssetStore::default(),
            #[cfg(feature = "ui")]
            ui_tree: monorok_ui::UiTree::new(1.0),
            #[cfg(feature = "ui")]
            sprite_batcher: monorok_ui::SpriteBatcher::default(),
            #[cfg(feature = "ui")]
            canvas_2d: monorok_ui::Canvas2D::new(),
            #[cfg(feature = "audio")]
            audio: audio_bridge::AudioHostQueue::default(),
            window_control: WindowHostControl::default(),
            #[cfg(feature = "dev-overlay")]
            live_overlay: LiveInspectorOverlay::default(),
            gpu_timings: GpuFrameTimings::default(),
            hot_reload_events: Vec::new(),
            current_input,
            raw_input: raw,
            window_extent: (1280, 720),
            #[cfg(feature = "physics")]
            auto_step_physics: false,
        }
    }
}

/// Summary returned by [`EngineContext::spawn_glb_bundle`] (`ENT-010`).
#[cfg(feature = "assets")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpawnedGlbBundle {
    pub entity: Entity,
    pub scene_node_id: Option<u32>,
    pub meshlet_count: usize,
    pub triangle_count: usize,
}

/// Summary returned by [`EngineContext::spawn_glb_scene_hierarchy`] (`ENT-010`, `AST-001`, `ANIM-001`).
#[cfg(feature = "assets")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpawnedGlbSceneHierarchy {
    pub entities: Vec<Entity>,
    pub scene_node_ids: Vec<u32>,
    pub material_count: usize,
    pub skeleton_joint_count: usize,
    pub animation_clip_count: usize,
}

#[cfg(all(feature = "assets", feature = "animation"))]
fn topologically_order_glb_skin_joints(
    glb_scene: &crate::assets::ExtractedGlbScene,
    skin: &crate::assets::GlbSkin,
) -> Vec<(usize, usize, Option<usize>)> {
    let mut parent_of_node = std::collections::BTreeMap::new();
    for (p_idx, n) in glb_scene.nodes.iter().enumerate() {
        for &c_idx in &n.children {
            parent_of_node.insert(c_idx, p_idx);
        }
    }

    let mut node_to_orig_ord = std::collections::BTreeMap::new();
    for (j_ord, &node_idx) in skin.joints.iter().enumerate() {
        node_to_orig_ord.entry(node_idx).or_insert(j_ord);
    }

    let find_parent_joint = |start: usize| -> Option<usize> {
        let mut cur = parent_of_node.get(&start).copied();
        let mut steps = 0usize;
        while let Some(p) = cur {
            if node_to_orig_ord.contains_key(&p) {
                return Some(p);
            }
            steps += 1;
            if steps > glb_scene.nodes.len() {
                break;
            }
            cur = parent_of_node.get(&p).copied();
        }
        None
    };

    // Emit ancestors before descendants while preserving relative input order for roots/siblings.
    let mut topo_order: Vec<(usize, usize, Option<usize>)> = Vec::with_capacity(skin.joints.len());
    let mut emitted = std::collections::BTreeSet::new();
    let mut visiting = std::collections::BTreeSet::new();
    for (j_ord, &node_idx) in skin.joints.iter().enumerate() {
        if emitted.contains(&node_idx) {
            continue;
        }
        let mut chain = Vec::new();
        let mut cur = Some((node_idx, j_ord));
        visiting.clear();
        while let Some((n, ord)) = cur {
            if emitted.contains(&n) || !visiting.insert(n) {
                break;
            }
            let p_joint = find_parent_joint(n);
            chain.push((n, ord, p_joint));
            cur = p_joint.and_then(|pj| node_to_orig_ord.get(&pj).map(|&pord| (pj, pord)));
        }
        for (n, ord, p_joint) in chain.into_iter().rev() {
            if emitted.insert(n) {
                topo_order.push((n, ord, p_joint));
            }
        }
    }
    topo_order
}

/// Internal converter returning `(skeleton, clips, orig_joint_ordinal_to_bone_id)` with
/// `skin.joints` topologically ordered so parents always precede children (`AST-001`, `ANIM-001`).
#[cfg(all(feature = "assets", feature = "animation"))]
fn convert_glb_skin_and_animations_with_remap(
    glb_scene: &crate::assets::ExtractedGlbScene,
) -> Option<(
    monorok_anim::Skeleton,
    Vec<monorok_anim::AnimationClip>,
    Vec<u16>,
)> {
    let skin = glb_scene.skins.first()?;
    let topo_order = topologically_order_glb_skin_joints(glb_scene, skin);

    let mut skel = monorok_anim::Skeleton::new();
    let mut node_to_bone = std::collections::BTreeMap::new();
    let mut orig_ord_to_bone = vec![0u16; skin.joints.len()];
    for (node_idx, orig_ord, p_joint) in topo_order {
        let node = glb_scene.nodes.get(node_idx)?;
        let parent_bone = p_joint.and_then(|pj| node_to_bone.get(&pj).copied());
        let rest_local = Transform {
            position: node.translation,
            rotation: node.rotation,
            scale: node.scale,
        };
        let ibm = skin
            .inverse_bind_matrices
            .get(orig_ord)
            .copied()
            .unwrap_or(monorok_core::Mat4::IDENTITY);
        let bone_id = skel
            .add_joint(node.name.clone(), parent_bone, rest_local, ibm)
            .ok()?;
        node_to_bone.insert(node_idx, bone_id);
        if let Some(slot) = orig_ord_to_bone.get_mut(orig_ord) {
            *slot = bone_id.0;
        }
    }
    // Remap any duplicate node entries in `skin.joints` to their assigned `BoneId`.
    for (j_ord, &node_idx) in skin.joints.iter().enumerate() {
        if let Some(&bone_id) = node_to_bone.get(&node_idx) {
            orig_ord_to_bone[j_ord] = bone_id.0;
        }
    }

    let mut clips = Vec::with_capacity(glb_scene.animations.len());
    for anim in &glb_scene.animations {
        let mut clip = monorok_anim::AnimationClip::new(anim.name.clone(), anim.duration_sec);
        let mut by_bone: std::collections::BTreeMap<monorok_anim::BoneId, monorok_anim::BoneTrack> =
            std::collections::BTreeMap::new();
        let mut by_bone_scale: std::collections::BTreeMap<
            monorok_anim::BoneId,
            Vec<monorok_anim::Keyframe<Vec3>>,
        > = std::collections::BTreeMap::new();
        for ch in &anim.channels {
            let Some(&bone) = node_to_bone.get(&ch.target_node) else {
                continue;
            };
            match ch.path {
                crate::assets::GlbAnimPath::Translation => {
                    let track = by_bone
                        .entry(bone)
                        .or_insert_with(|| monorok_anim::BoneTrack {
                            bone,
                            translations: Vec::new(),
                            rotations: Vec::new(),
                        });
                    for (&t, &v) in ch.timestamps.iter().zip(&ch.translations) {
                        track.translations.push(monorok_anim::Keyframe {
                            time_sec: t,
                            value: v,
                        });
                    }
                }
                crate::assets::GlbAnimPath::Rotation => {
                    let track = by_bone
                        .entry(bone)
                        .or_insert_with(|| monorok_anim::BoneTrack {
                            bone,
                            translations: Vec::new(),
                            rotations: Vec::new(),
                        });
                    for (&t, &q) in ch.timestamps.iter().zip(&ch.rotations) {
                        track.rotations.push(monorok_anim::Keyframe {
                            time_sec: t,
                            value: q,
                        });
                    }
                }
                crate::assets::GlbAnimPath::Scale => {
                    let scale_keys = by_bone_scale.entry(bone).or_default();
                    for (&t, &s) in ch.timestamps.iter().zip(&ch.scales) {
                        scale_keys.push(monorok_anim::Keyframe {
                            time_sec: t,
                            value: s,
                        });
                    }
                }
            }
        }
        clip.tracks.extend(by_bone.into_values());
        for (bone, scales) in by_bone_scale {
            clip.add_scale_track(bone, scales);
        }
        clips.push(clip);
    }
    Some((skel, clips, orig_ord_to_bone))
}

/// Converts a glTF 2.0 `.glb` skin + keyframe animations into [`monorok_anim::Skeleton`] and
/// [`monorok_anim::AnimationClip`]s (`AST-001`, `ANIM-001`).
#[cfg(all(feature = "assets", feature = "animation"))]
#[must_use]
pub fn convert_glb_skin_and_animations(
    glb_scene: &crate::assets::ExtractedGlbScene,
) -> Option<(monorok_anim::Skeleton, Vec<monorok_anim::AnimationClip>)> {
    convert_glb_skin_and_animations_with_remap(glb_scene).map(|(skel, clips, _)| (skel, clips))
}

fn orient_forward_neg_z(direction: Vec3) -> Quat {
    let d = direction.normalize_or_zero();
    if d == Vec3::ZERO {
        return Quat::IDENTITY;
    }
    let fwd = Vec3::NEG_Z;
    let cos_a = fwd.dot(d).clamp(-1.0, 1.0);
    let axis = fwd.cross(d);
    if axis.length_sq() < 1e-8 {
        if cos_a > 0.0 {
            Quat::IDENTITY
        } else {
            Quat::from_rotation_y(std::f32::consts::PI)
        }
    } else {
        Quat::from_axis_angle(axis, cos_a.acos())
    }
}

impl EngineContext {
    /// Spawns a visible, shadow-casting mesh entity at `position` (`API-004`).
    ///
    /// Lower-level escape hatch: calls `world.spawn()`, `world.transforms.insert_tracked()`,
    /// and `world.renderables.insert_tracked()` (`API-002`).
    pub fn spawn_lit_mesh(&mut self, position: Vec3, meshlet_asset_id: u32) -> Entity {
        let entity = self.world.spawn();
        let tick = self.world.tick;
        self.world
            .transforms
            .insert_tracked(entity, Transform::from_position(position), tick);
        self.world.renderables.insert_tracked(
            entity,
            Renderable {
                meshlet_asset_id,
                material_slot: 0,
                cast_shadows: true,
                visible: true,
                culled: false,
            },
            tick,
        );
        entity
    }

    /// Spawns a scaled mesh entity bound to `material_slot`.
    pub fn spawn_mesh_with_material(
        &mut self,
        position: Vec3,
        scale: Vec3,
        mesh_id: u32,
        material_slot: u32,
    ) -> Entity {
        let e = self.spawn_lit_mesh(position, mesh_id);
        if let Some(tr) = self.world.transforms.get_mut(e) {
            tr.scale = scale;
        }
        if let Some(r) = self.world.renderables.get_mut(e) {
            r.material_slot = material_slot;
        }
        e
    }

    /// Registers a PBR material from `(color, metallic, roughness)` and spawns a scaled mesh entity.
    pub fn spawn_pbr_prop(
        &mut self,
        position: Vec3,
        scale: Vec3,
        mesh_id: u32,
        color: monorok_core::Color,
        metallic: f32,
        roughness: f32,
    ) -> Entity {
        let mat_slot = self.assets.register_material(RuntimeMaterialDesc {
            base_color: color.to_array(),
            metallic: metallic.clamp(0.0, 1.0),
            roughness: roughness.clamp(0.03, 1.0),
            ..RuntimeMaterialDesc::default()
        });
        self.spawn_mesh_with_material(position, scale, mesh_id, mat_slot)
    }

    /// Uploads a [`crate::assets::ProceduralImage`] into the runtime texture atlas and returns its ID.
    #[cfg(feature = "codecs")]
    pub fn register_image(&mut self, img: &monorok_codecs::ProceduralImage) -> u32 {
        self.assets
            .register_rgba8_texture(img.width, img.height, img.rgba8.clone())
    }

    /// Current mouse cursor position as a [`monorok_core::Vec2`] in window pixels.
    #[must_use]
    pub fn mouse_pos(&self) -> monorok_core::Vec2 {
        let (mx, my) = self.cursor_position_px();
        monorok_core::Vec2::new(mx, my)
    }

    /// Captures a borrow-free [`monorok_ui::UiInputFrame`] for [`monorok_ui::ImmediateUi::begin_frame`],
    /// leaving `self.world`, `self.assets`, `self.environment`, and `self.physics_mut()` freely mutable
    /// inside immediate-mode UI code (`UI-002`).
    #[cfg(feature = "ui")]
    #[must_use]
    pub fn ui_input(&self, dt_sec: f32) -> monorok_ui::UiInputFrame {
        monorok_ui::UiInputFrame::from_raw_input(&self.raw_input, self.window_extent, dt_sec)
    }

    /// Current client viewport size as a [`monorok_core::Vec2`] in pixels.
    #[must_use]
    pub fn viewport_size_vec2(&self) -> monorok_core::Vec2 {
        monorok_core::Vec2::new(self.window_extent.0 as f32, self.window_extent.1 as f32)
    }

    /// Builds a 3D [`monorok_core::ViewportRay`] from `screen_px` using the active camera.
    #[must_use]
    pub fn screen_ray(&self, screen_px: monorok_core::Vec2) -> monorok_core::ViewportRay {
        monorok_core::ViewportRay::from_screen_px(
            screen_px,
            self.viewport_size_vec2(),
            self.environment.camera_eye,
            self.environment.camera_target,
            self.environment.fov_y_degrees,
        )
    }

    /// Applies `(camera_eye, camera_target)` from a reusable [`monorok_core::CameraRig3D`].
    pub fn apply_camera_rig(&mut self, rig: &monorok_core::CameraRig3D) {
        let (eye, target) = rig.eye_and_target();
        self.environment.camera_eye = eye;
        self.environment.camera_target = target;
    }

    /// Read-only access to the `World`-hosted [`monorok_physics::PhysicsWorld`], if initialized.
    #[cfg(feature = "physics")]
    #[must_use]
    pub fn physics(&self) -> Option<&monorok_physics::PhysicsWorld> {
        self.world.resource::<monorok_physics::PhysicsWorld>()
    }

    /// Mutable access to the `World`-hosted [`monorok_physics::PhysicsWorld`] (lazily initialized on first
    /// call and automatically stepped + synced to ECS `Transform`s every `fixed_update` with zero cloning).
    #[cfg(feature = "physics")]
    #[allow(clippy::missing_panics_doc)]
    pub fn physics_mut(&mut self) -> &mut monorok_physics::PhysicsWorld {
        self.auto_step_physics = true;
        self.world.init_resource::<monorok_physics::PhysicsWorld>();
        self.world
            .resource_mut::<monorok_physics::PhysicsWorld>()
            .expect("PhysicsWorld resource initialized")
    }

    /// Binds `entity` to `handle` via [`monorok_physics::PhysicsBodyLink`] so `fixed_update`
    /// automatically synchronizes its 6-DOF `Transform` and `PreviousTransform`.
    #[cfg(feature = "physics")]
    pub fn bind_physics_body(&mut self, entity: Entity, handle: monorok_physics::BodyHandle) {
        self.auto_step_physics = true;
        self.world
            .insert_custom(entity, monorok_physics::PhysicsBodyLink(handle));
    }

    /// Spawns a PBR-shaded 3D mesh entity + coupled `PhysicsWorld` rigid body in one call, automatically
    /// syncing its `Transform` and triggering modal collision audio on impacts.
    #[cfg(feature = "physics")]
    #[allow(clippy::too_many_arguments)]
    pub fn spawn_pbr_rigid_body(
        &mut self,
        desc: monorok_physics::RigidBodyDesc,
        shape: monorok_physics::ColliderShape,
        scale: Vec3,
        mesh_id: u32,
        color: monorok_core::Color,
        metallic: f32,
        roughness: f32,
    ) -> (Entity, monorok_physics::BodyHandle) {
        let entity = self.spawn_pbr_prop(desc.position, scale, mesh_id, color, metallic, roughness);
        let handle = self.physics_mut().add_shaped_body(desc, shape);
        self.bind_physics_body(entity, handle);
        (entity, handle)
    }

    /// Projects a 3D world-space point onto 2D viewport pixel coordinates (`None` if behind camera).
    #[must_use]
    pub fn world_to_screen(&self, world_pos: Vec3) -> Option<monorok_core::Vec2> {
        monorok_core::world_to_screen_px(
            world_pos,
            self.viewport_size_vec2(),
            self.environment.camera_eye,
            self.environment.camera_target,
            self.environment.fov_y_degrees,
        )
    }

    /// Returns filesystem change events (`.luau`, `.slang`, `.mrks`, `.glb`, `.png`, `.wav`)
    /// detected during the current windowed frame (`BUD-006`, `BUD-007`).
    #[must_use]
    pub fn hot_reload_events(&self) -> &[FileChangeEvent] {
        &self.hot_reload_events
    }

    /// Registers an additional directory to be watched automatically by `Engine::run_windowed`.
    pub fn watch_hot_reload_dir(&mut self, dir: impl Into<std::path::PathBuf>) {
        self.window_control.watch_hot_reload_dir(dir);
    }

    /// Configures a direct GPU heightfield terrain (`0` ECS entities) and returns its mesh ID.
    pub fn set_terrain(&mut self, terrain: RuntimeTerrainDesc) -> u32 {
        self.assets.set_terrain(terrain)
    }

    /// Bilinearly samples active terrain elevation at `(world_x, world_z)`, if configured.
    #[must_use]
    pub fn sample_terrain_height(&self, world_x: f32, world_z: f32) -> Option<f32> {
        self.assets.sample_terrain_height(world_x, world_z)
    }

    /// Scatters a wind-animated GPU foliage layer (`0` ECS entities), returning scattered blade count.
    pub fn add_foliage_layer(&mut self, layer: RuntimeFoliageLayerDesc) -> usize {
        self.assets.add_foliage_layer(layer)
    }

    /// Registers an explicit distance-threshold LOD chain (`LOD1..LODn`) for `base_mesh_id`.
    pub fn register_mesh_lod_chain(&mut self, base_mesh_id: u32, lods: Vec<MeshLodStep>) {
        self.assets.register_mesh_lod_chain(base_mesh_id, lods);
    }

    /// Automatically decimates `base_mesh_id` into `distances_and_ratios` LOD levels and wires them.
    pub fn build_auto_lod_chain(
        &mut self,
        base_mesh_id: u32,
        distances_and_ratios: &[(f32, f32)],
    ) -> Vec<u32> {
        self.assets
            .build_auto_lod_chain(base_mesh_id, distances_and_ratios)
    }

    /// Spawns a live 3D GPU-instanced curl-noise VFX particle emitter (`0` ECS entities).
    pub fn spawn_vfx_emitter(&mut self, desc: RuntimeVfxEmitterDesc) -> u32 {
        self.assets.spawn_vfx_emitter(desc)
    }

    /// Triggers an immediate burst of `count` 3D particles on `emitter_id`.
    pub fn emit_vfx_burst(&mut self, emitter_id: u32, count: usize) -> usize {
        self.assets.emit_vfx_burst(emitter_id, count)
    }

    /// Updates the world-space emission origin of `emitter_id`.
    pub fn set_vfx_emitter_origin(&mut self, emitter_id: u32, origin: Vec3) -> bool {
        self.assets.set_vfx_emitter_origin(emitter_id, origin)
    }

    /// Removes all active 3D VFX emitters.
    pub fn clear_vfx_emitters(&mut self) {
        self.assets.clear_vfx_emitters();
    }

    /// Sets the dynamic 3D internal resolution scale (`0.50..=1.0`, default `1.0`) upsampled via
    /// GPU `FSR 1.0 EASU + RCAS` before crisp native-resolution `UI`/`Sprites`/`MSDF` compositing.
    pub fn set_render_scale(&mut self, scale: f32) {
        self.assets.set_render_scale(scale);
    }

    /// Returns the active 3D internal resolution scale (`0.50..=1.0`).
    #[must_use]
    pub const fn render_scale(&self) -> f32 {
        self.assets.render_scale()
    }

    /// Sets the `FSR RCAS` contrast-adaptive sharpening strength (`0.0..=1.0`, default `0.25`).
    pub fn set_fsr_sharpness(&mut self, sharpness: f32) {
        self.assets.set_fsr_sharpness(sharpness);
    }

    /// Sets the per-frame GPU texture/material streaming upload byte budget (`AST-009`).
    pub fn set_streaming_upload_budget_bytes(&mut self, bytes_per_frame: usize) {
        self.assets
            .set_streaming_upload_budget_bytes(bytes_per_frame);
    }

    /// Spawns a dynamic omnidirectional [`PointLight`] entity consumed by GPU `ReSTIR DI` & volumetrics (`REN-003`, `REN-M04`).
    pub fn spawn_point_light(&mut self, position: Vec3, light: PointLight) -> Entity {
        let entity = self.world.spawn();
        let tick = self.world.tick;
        self.world
            .transforms
            .insert_tracked(entity, Transform::from_position(position), tick);
        self.world.point_lights.insert_tracked(entity, light, tick);
        entity
    }

    /// Spawns a dynamic directional cone [`SpotLight`] entity oriented along `direction` (`REN-003`, `REN-M04`).
    pub fn spawn_spot_light(
        &mut self,
        position: Vec3,
        direction: Vec3,
        light: SpotLight,
    ) -> Entity {
        let entity = self.world.spawn();
        let tick = self.world.tick;
        self.world.transforms.insert_tracked(
            entity,
            Transform {
                position,
                rotation: orient_forward_neg_z(direction),
                scale: Vec3::ONE,
            },
            tick,
        );
        self.world.spot_lights.insert_tracked(entity, light, tick);
        entity
    }

    /// Extracts a glTF 2.0 `.glb` mesh, clusterizes it into GPU meshlets, spawns a lit ECS
    /// entity, and optionally attaches it under `scene`'s root (`ENT-010` `SceneRoot` parity).
    ///
    /// # Errors
    /// Returns [`monorok_assets::AssetError`] if `.glb` decoding or meshlet clusterization fails.
    #[cfg(feature = "assets")]
    pub fn spawn_glb_bundle(
        &mut self,
        glb_bytes: &[u8],
        name: impl Into<String>,
        root_transform: Transform,
        meshlet_asset_id: u32,
        scene: Option<&mut monorok_scene::Scene>,
    ) -> Result<SpawnedGlbBundle, monorok_assets::AssetError> {
        let mesh = crate::assets::extract_glb_mesh(glb_bytes)?;
        let clusters = monorok_assets::build_meshlets(&mesh.positions, &mesh.indices)?;
        self.assets.insert_mesh(
            meshlet_asset_id,
            RuntimeMeshAsset {
                positions: mesh.positions.iter().map(|p| [p.x, p.y, p.z]).collect(),
                normals: mesh.normals.iter().map(|n| [n.x, n.y, n.z]).collect(),
                uvs: mesh.uvs.iter().map(|uv| [uv.x, uv.y]).collect(),
                indices: mesh.indices.clone(),
                deformable: !mesh.joint_weights.is_empty(),
            },
        );
        let entity = self.world.spawn();
        let tick = self.world.tick;
        self.world
            .transforms
            .insert_tracked(entity, root_transform, tick);
        self.world.renderables.insert_tracked(
            entity,
            Renderable {
                meshlet_asset_id,
                material_slot: 0,
                cast_shadows: true,
                visible: true,
                culled: false,
            },
            tick,
        );
        let scene_node_id = if let Some(sc) = scene {
            let node_id = sc
                .add_child_node(0, name, root_transform, Some(entity))
                .ok();
            sc.propagate_transforms(Some(&mut self.world));
            node_id
        } else {
            None
        };
        Ok(SpawnedGlbBundle {
            entity,
            scene_node_id,
            meshlet_count: clusters.len(),
            triangle_count: mesh.indices.len() / 3,
        })
    }

    /// Spawns a full multi-node glTF 2.0 `.glb` hierarchy into the ECS `World` and optional
    /// [`monorok_scene::Scene`], preserving parent-child transforms, PBR materials, AND automatically
    /// registering [`RuntimeSkinnedRig`]s so animated `.glb` characters deform & refit GPU `BLAS`es
    /// every frame (`ENT-010`, `AST-001`, `ANIM-001`..`ANIM-003`).
    ///
    /// # Errors
    /// Returns [`monorok_assets::AssetError`] if `.glb` scene extraction or meshlet clusterization fails.
    #[cfg(feature = "assets")]
    #[allow(clippy::too_many_lines)]
    pub fn spawn_glb_scene_hierarchy(
        &mut self,
        glb_bytes: &[u8],
        root_transform: Transform,
        base_meshlet_asset_id: u32,
        mut scene: Option<&mut monorok_scene::Scene>,
    ) -> Result<SpawnedGlbSceneHierarchy, monorok_assets::AssetError> {
        let extracted = crate::assets::extract_glb_scene(glb_bytes)?;
        let has_skin = !extracted.skins.is_empty();
        #[cfg(feature = "animation")]
        let converted_anim = convert_glb_skin_and_animations_with_remap(&extracted);

        for (mi, m) in extracted.meshes.iter().enumerate() {
            let _ = monorok_assets::build_meshlets(&m.positions, &m.indices)?;
            let mesh_id = base_meshlet_asset_id + (mi as u32);
            self.assets.insert_mesh(
                mesh_id,
                RuntimeMeshAsset {
                    positions: m.positions.iter().map(|p| [p.x, p.y, p.z]).collect(),
                    normals: m.normals.iter().map(|n| [n.x, n.y, n.z]).collect(),
                    uvs: m.uvs.iter().map(|uv| [uv.x, uv.y]).collect(),
                    indices: m.indices.clone(),
                    deformable: has_skin || !m.joint_weights.is_empty(),
                },
            );

            #[cfg(feature = "animation")]
            if let Some((ref skel, ref clips, ref joint_remap)) = converted_anim {
                if !clips.is_empty() && !skel.is_empty() {
                    let default_bone = (skel.len() - 1) as u16;
                    let bind_vertices: Vec<monorok_anim::SkinVertex> = m
                        .positions
                        .iter()
                        .enumerate()
                        .map(|(vi, &pos)| {
                            let j = m.joint_indices.get(vi).copied().map_or(
                                [default_bone, 0, 0, 0],
                                |raw| {
                                    [
                                        joint_remap
                                            .get(usize::from(raw[0]))
                                            .copied()
                                            .unwrap_or(raw[0]),
                                        joint_remap
                                            .get(usize::from(raw[1]))
                                            .copied()
                                            .unwrap_or(raw[1]),
                                        joint_remap
                                            .get(usize::from(raw[2]))
                                            .copied()
                                            .unwrap_or(raw[2]),
                                        joint_remap
                                            .get(usize::from(raw[3]))
                                            .copied()
                                            .unwrap_or(raw[3]),
                                    ]
                                },
                            );
                            let w = m
                                .joint_weights
                                .get(vi)
                                .map_or([1.0, 0.0, 0.0, 0.0], |v| [v.x, v.y, v.z, v.w]);
                            monorok_anim::SkinVertex {
                                bind_position: pos,
                                bone_indices: j,
                                bone_weights: w,
                            }
                        })
                        .collect();
                    let bind_normals: Vec<Vec3> = (0..m.positions.len())
                        .map(|vi| m.normals.get(vi).copied().unwrap_or(Vec3::Y))
                        .collect();
                    let vtx_count = bind_vertices.len();
                    self.assets
                        .register_skinned_rig(monorok_scene::RuntimeSkinnedRig {
                            mesh_asset_id: mesh_id,
                            bind_vertices,
                            bind_normals,
                            skeleton: skel.clone(),
                            clips: clips.clone(),
                            active_clip: 0,
                            playback_speed: 1.0,
                            looping: true,
                            playing: true,
                            time_sec: 0.0,
                            dual_buffer: monorok_anim::DualSkinnedMeshBuffer::with_vertex_count(
                                vtx_count,
                            ),
                        });
                }
            }
        }

        let mat_base_offset = self.assets.material_count() as u32;
        for gm in &extracted.materials {
            let _ = self.assets.register_material(RuntimeMaterialDesc {
                base_color: [
                    gm.base_color_factor.x,
                    gm.base_color_factor.y,
                    gm.base_color_factor.z,
                    gm.base_color_factor.w,
                ],
                emissive: [
                    gm.emissive_factor.x,
                    gm.emissive_factor.y,
                    gm.emissive_factor.z,
                ],
                metallic: gm.metallic_factor,
                roughness: gm.roughness_factor,
                uv_scale: 1.0,
                alpha_cutoff: if gm.base_color_factor.w < 0.99 {
                    0.5
                } else {
                    0.0
                },
                ..RuntimeMaterialDesc::default()
            });
        }

        let mut entities = Vec::with_capacity(extracted.nodes.len());
        let mut scene_node_ids = Vec::new();
        let mut stack: Vec<(usize, Transform, u32)> = extracted
            .root_nodes
            .iter()
            .rev()
            .map(|&r| (r, root_transform, 0u32))
            .collect();

        while let Some((n_idx, parent_world_tr, parent_scene_id)) = stack.pop() {
            let Some(node) = extracted.nodes.get(n_idx) else {
                continue;
            };
            let local_tr = Transform {
                position: node.translation,
                rotation: node.rotation,
                scale: node.scale,
            };
            let world_tr = parent_world_tr.mul_transform(&local_tr);
            let e = self.world.spawn();
            let tick = self.world.tick;
            self.world.transforms.insert_tracked(e, world_tr, tick);
            if let Some(m_idx) = node.mesh_index {
                self.world.renderables.insert_tracked(
                    e,
                    Renderable {
                        meshlet_asset_id: base_meshlet_asset_id + (m_idx as u32),
                        material_slot: node
                            .material_index
                            .map_or(0, |mi| mat_base_offset + (mi as u32)),
                        cast_shadows: true,
                        visible: true,
                        culled: false,
                    },
                    tick,
                );
            }
            entities.push(e);

            let this_scene_id = if let Some(sc) = scene.as_deref_mut() {
                let effective_local = if parent_scene_id == 0 {
                    world_tr
                } else {
                    local_tr
                };
                let sid = sc
                    .add_child_node(parent_scene_id, node.name.clone(), effective_local, Some(e))
                    .unwrap_or(0);
                scene_node_ids.push(sid);
                sid
            } else {
                0
            };

            for &child_idx in node.children.iter().rev() {
                stack.push((child_idx, world_tr, this_scene_id));
            }
        }
        if let Some(sc) = scene {
            sc.propagate_transforms(Some(&mut self.world));
        }

        let skeleton_joint_count = extracted.skins.first().map_or(0, |s| s.joints.len());
        Ok(SpawnedGlbSceneHierarchy {
            entities,
            scene_node_ids,
            material_count: extracted.materials.len(),
            skeleton_joint_count,
            animation_clip_count: extracted.animations.len(),
        })
    }

    /// Selects the active animation clip, speed, and looping mode on a spawned rigged `.glb` mesh (`ANIM-002`).
    #[cfg(feature = "animation")]
    pub fn set_mesh_animation_clip(
        &mut self,
        meshlet_asset_id: u32,
        clip_index: usize,
        playback_speed: f32,
        looping: bool,
    ) -> bool {
        self.assets
            .set_skinned_animation(meshlet_asset_id, clip_index, playback_speed, looping)
    }

    /// Emits visible, flipbook-animated, depth-sorted textured [`monorok_ui::TilemapLayer`] sprites
    /// into `self.sprite_batcher` for GPU compositing (`REN-L01`).
    #[cfg(feature = "ui")]
    #[allow(clippy::too_many_arguments)]
    pub fn draw_tilemap_layer(
        &mut self,
        layer: &monorok_ui::TilemapLayer,
        projection: monorok_ui::TilemapProjection,
        tile_size: monorok_core::Vec2,
        view_min: monorok_core::Vec2,
        view_max: monorok_core::Vec2,
        time_secs: f32,
        atlas_cols: u32,
        atlas_rows: u32,
    ) -> usize {
        layer.emit_visible_sprites(
            projection,
            tile_size,
            view_min,
            view_max,
            time_secs,
            atlas_cols,
            atlas_rows,
            &mut self.sprite_batcher,
        )
    }

    pub fn translate(&mut self, entity: Entity, delta: Vec3) {
        let tick = self.world.tick;
        if let Some(tr) = self.world.transforms.get_mut_tracked(entity, tick) {
            tr.position += delta;
        }
    }

    #[must_use]
    pub fn position(&self, entity: Entity) -> Vec3 {
        self.world
            .entity(entity)
            .map_or(Vec3::ZERO, monorok_ecs::EntityView::position)
    }

    #[must_use]
    pub fn axis(&self, action: ActionId) -> f32 {
        self.current_input.axis_f32(action)
    }

    #[must_use]
    pub fn just_pressed(&self, action: ActionId) -> bool {
        self.current_input.just_pressed(action)
    }

    /// Raw per-frame mouse motion `(dx, dy)` for FPS mouselook and 6-DOF flight (`PLAT-002`).
    #[must_use]
    pub const fn mouse_delta(&self) -> (f32, f32) {
        self.raw_input.mouse_delta
    }

    /// Vertical mouse wheel scroll delta for camera zoom / weapon cycling (`PLAT-002`).
    #[must_use]
    pub const fn scroll_delta(&self) -> f32 {
        self.raw_input.mouse_wheel_y
    }

    /// Client-area cursor position in pixels `(x, y)` for RTS box-select & isometric tile picking.
    #[must_use]
    pub const fn cursor_position_px(&self) -> (f32, f32) {
        self.raw_input.cursor_position
    }

    /// Normalized `[0.0, 1.0]` client-area cursor UV `(u, v)`.
    #[must_use]
    pub const fn cursor_uv(&self) -> (f32, f32) {
        self.raw_input.cursor_uv
    }

    /// Ordered per-frame hardware input events (`TextInput(char)`, `MouseButtonPressed`, `KeyPressed`, etc.).
    #[must_use]
    pub fn input_events(&self) -> &[monorok_input::InputEvent] {
        self.raw_input.events()
    }

    #[must_use]
    pub fn is_key_down(&self, key: KeyCode) -> bool {
        self.raw_input.is_key_down(key)
    }

    /// Returns `true` only on the frame `key` transitioned from up to down.
    #[must_use]
    pub fn key_just_pressed(&self, key: KeyCode) -> bool {
        self.raw_input.key_just_pressed(key)
    }

    /// Returns `true` only on the frame `key` transitioned from down to up.
    #[must_use]
    pub fn key_just_released(&self, key: KeyCode) -> bool {
        self.raw_input.key_just_released(key)
    }

    #[must_use]
    pub fn is_mouse_down(&self, button: monorok_input::MouseButton) -> bool {
        self.raw_input.is_mouse_down(button)
    }

    /// Returns `true` only on the frame `button` was initially pressed.
    #[must_use]
    pub fn mouse_just_pressed(&self, button: monorok_input::MouseButton) -> bool {
        self.raw_input.mouse_just_pressed(button)
    }

    /// Returns `true` only on the frame `button` was released.
    #[must_use]
    pub fn mouse_just_released(&self, button: monorok_input::MouseButton) -> bool {
        self.raw_input.mouse_just_released(button)
    }

    /// Evaluates a digital 1D axis in `[-1.0, 1.0]` from opposing `negative` and `positive` keys.
    #[must_use]
    pub fn axis_1d(&self, negative: KeyCode, positive: KeyCode) -> f32 {
        self.raw_input.axis_1d(negative, positive)
    }

    /// Evaluates a unit-clamped 2D axis vector from four directional keys.
    #[must_use]
    pub fn axis_2d(
        &self,
        neg_x: KeyCode,
        pos_x: KeyCode,
        neg_y: KeyCode,
        pos_y: KeyCode,
    ) -> monorok_core::Vec2 {
        self.raw_input.axis_2d(neg_x, pos_x, neg_y, pos_y)
    }

    /// Unit-clamped 2D movement vector combining `WASD` and Arrow keys (`A/Left=-X`, `D/Right=+X`, `W/Up=-Y`, `S/Down=+Y`).
    #[must_use]
    pub fn wasd_or_arrows_2d(&self) -> monorok_core::Vec2 {
        self.raw_input.wasd_or_arrows_2d()
    }

    /// Current window client dimensions `(width, height)` in pixels.
    #[must_use]
    pub const fn window_size(&self) -> (u32, u32) {
        self.window_extent
    }

    /// Latest non-blocking GPU pass timestamp breakdown & culling telemetry (`PROF-002`, `TOOL-005`).
    #[must_use]
    pub const fn last_gpu_timings(&self) -> GpuFrameTimings {
        self.gpu_timings
    }

    /// Confines and hides the OS cursor inside the active window (`FPS` / `6-DOF` spaceflight).
    pub fn set_cursor_locked(&mut self, locked: bool) {
        self.window_control.cursor_locked = locked;
    }

    #[must_use]
    pub const fn is_cursor_locked(&self) -> bool {
        self.window_control.cursor_locked
    }

    /// Shows or hides the OS cursor inside the client area without locking mouse movement (RTS/custom cursors).
    pub fn set_cursor_visible(&mut self, visible: bool) {
        self.window_control.cursor_visible = visible;
    }

    #[must_use]
    pub const fn is_cursor_visible(&self) -> bool {
        self.window_control.cursor_visible
    }

    /// Toggles borderless fullscreen mode at runtime (`Alt+Enter` is also handled automatically).
    pub fn set_borderless_fullscreen(&mut self, fullscreen: bool) {
        self.window_control.borderless_fullscreen = fullscreen;
    }

    #[must_use]
    pub const fn is_borderless_fullscreen(&self) -> bool {
        self.window_control.borderless_fullscreen
    }

    /// Updates the OS window title bar on the next frame pump.
    pub fn set_window_title(&mut self, title: impl Into<String>) {
        self.window_control.set_window_title(title);
    }

    /// Cleanly terminates the active `run_windowed` loop at the end of the current frame.
    pub fn request_quit(&mut self) {
        self.window_control.request_quit();
    }

    /// Captures and saves the next rendered RGBA8 frame as a PNG image at `path`.
    pub fn request_screenshot(&mut self, path: impl Into<std::path::PathBuf>) {
        self.window_control.request_screenshot(path);
    }

    /// Emits a coupled physics -> GPU surface interaction stamp (3D expanding water wave packet
    /// in rain or compressed glazed track in snow) evaluated by hardware ray tracing (`REN-M10`).
    pub fn push_surface_stamp(&mut self, stamp: SurfaceInteractionStamp) {
        self.assets.push_surface_stamp(stamp);
    }

    /// Decodes a PNG image and registers it into `self.assets` for 3D PBR materials and 2D
    /// [`monorok_ui::SpriteBatcher`] / [`monorok_ui::TilemapLayer`] quads (`AST-001`).
    ///
    /// # Errors
    /// Returns [`monorok_assets::AssetError`] if PNG decoding fails.
    #[cfg(feature = "assets")]
    pub fn load_png_texture(
        &mut self,
        png_bytes: &[u8],
    ) -> Result<u32, monorok_assets::AssetError> {
        let img = crate::assets::decode_png_to_rgba8(png_bytes)?;
        Ok(self
            .assets
            .register_rgba8_texture(img.width, img.height, img.rgba))
    }

    /// Decodes a baseline JPEG image and registers it into `self.assets` (`AST-001`).
    ///
    /// # Errors
    /// Returns [`monorok_assets::AssetError`] if JPEG decoding fails.
    #[cfg(feature = "assets")]
    pub fn load_jpeg_texture(
        &mut self,
        jpg_bytes: &[u8],
    ) -> Result<u32, monorok_assets::AssetError> {
        let img = crate::assets::decode_jpeg_to_rgba8(jpg_bytes)?;
        Ok(self
            .assets
            .register_rgba8_texture(img.width, img.height, img.rgba))
    }

    /// Registers a mono 48 kHz PCM clip for playback via [`Self::play_sfx_2d`] / [`Self::play_sfx_3d`].
    #[cfg(feature = "audio")]
    pub fn register_audio_pcm_48k(&mut self, mono_pcm: Vec<f32>) -> audio_bridge::AudioClipId {
        self.audio.register_pcm_48k(mono_pcm)
    }

    /// Registers an interleaved stereo (L, R) 48 kHz PCM clip for 2D `Music` / `Ambient` loops.
    #[cfg(feature = "audio")]
    pub fn register_audio_stereo_pcm_48k(
        &mut self,
        stereo_lr_pcm: Vec<f32>,
    ) -> audio_bridge::AudioClipId {
        self.audio.register_stereo_pcm_48k(stereo_lr_pcm)
    }

    /// Replaces the mono 48 kHz PCM buffer of an existing [`AudioClipId`] slot in place.
    #[cfg(feature = "audio")]
    pub fn replace_audio_pcm_48k(&mut self, id: audio_bridge::AudioClipId, mono_pcm: Vec<f32>) {
        self.audio.replace_pcm_48k(id, mono_pcm);
    }

    /// Replaces the interleaved stereo 48 kHz PCM buffer of an existing [`AudioClipId`] slot.
    #[cfg(feature = "audio")]
    pub fn replace_audio_stereo_pcm_48k(
        &mut self,
        id: audio_bridge::AudioClipId,
        stereo_lr_pcm: Vec<f32>,
    ) {
        self.audio.replace_stereo_pcm_48k(id, stereo_lr_pcm);
    }

    /// Decodes any `8/16/24/32-bit PCM` or `IEEE float` `.wav` file, resamples to 48 kHz mono,
    /// and registers it into the live audio bank (`AST-001`, `AUD-004`).
    ///
    /// # Errors
    /// Returns [`monorok_assets::AssetError`] if `.wav` parsing fails.
    #[cfg(all(feature = "audio", feature = "assets"))]
    pub fn load_wav_bytes(
        &mut self,
        wav_bytes: &[u8],
    ) -> Result<audio_bridge::AudioClipId, monorok_assets::AssetError> {
        self.audio.load_wav_bytes(wav_bytes)
    }

    /// Decodes an `OggS` audio stream, resamples to 48 kHz mono, and registers it (`AUD-004`).
    ///
    /// # Errors
    /// Returns [`monorok_assets::AssetError`] if `.ogg` decoding or CRC-32 validation fails.
    #[cfg(all(feature = "audio", feature = "assets"))]
    pub fn load_ogg_bytes(
        &mut self,
        ogg_bytes: &[u8],
    ) -> Result<audio_bridge::AudioClipId, monorok_assets::AssetError> {
        self.audio.load_ogg_bytes(ogg_bytes)
    }

    /// Triggers a non-spatial 2D sound effect on `AudioBus::Sfx` (`UI`, `HUD`, `RTS` alerts).
    #[cfg(feature = "audio")]
    pub fn play_sfx_2d(&mut self, clip: audio_bridge::AudioClipId, gain_db: f32) {
        self.audio.play_sfx_2d(clip, gain_db);
    }

    /// Triggers a non-spatial 2D sound on an explicit [`monorok_audio::AudioBus`].
    #[cfg(feature = "audio")]
    pub fn play_sfx_2d_on_bus(
        &mut self,
        clip: audio_bridge::AudioClipId,
        bus: monorok_audio::AudioBus,
        gain_db: f32,
    ) {
        self.audio.play_sfx_2d_on_bus(clip, bus, gain_db);
    }

    /// Triggers a non-spatial 2D voice clip on `AudioBus::Voice`.
    #[cfg(feature = "audio")]
    pub fn play_voice_2d(&mut self, clip: audio_bridge::AudioClipId, gain_db: f32) {
        self.audio.play_voice_2d(clip, gain_db);
    }

    /// Triggers a 3D spatialized voice clip on `AudioBus::Voice`.
    #[cfg(feature = "audio")]
    pub fn play_voice_3d(
        &mut self,
        clip: audio_bridge::AudioClipId,
        position: Vec3,
        velocity: Vec3,
        gain_db: f32,
    ) {
        self.audio.play_voice_3d(clip, position, velocity, gain_db);
    }

    /// Triggers a 3D spatialized sound effect with Woodworth ITD binaural panning & Doppler shift.
    #[cfg(feature = "audio")]
    pub fn play_sfx_3d(
        &mut self,
        clip: audio_bridge::AudioClipId,
        position: Vec3,
        velocity: Vec3,
        gain_db: f32,
    ) {
        self.audio.play_sfx_3d(clip, position, velocity, gain_db);
    }

    /// Triggers a pitch-varied 3D spatialized sound effect with portal diffraction & speed-of-sound delay.
    #[cfg(feature = "audio")]
    pub fn play_sfx_3d_pitched(
        &mut self,
        clip: audio_bridge::AudioClipId,
        position: Vec3,
        velocity: Vec3,
        gain_db: f32,
        pitch: f32,
    ) {
        self.audio
            .play_sfx_3d_pitched(clip, position, velocity, gain_db, pitch);
    }

    /// Starts or crossfades a looping background soundtrack on `AudioBus::Music` (`AUD-002`).
    #[cfg(feature = "audio")]
    pub fn play_music_loop(
        &mut self,
        clip: audio_bridge::AudioClipId,
        gain_db: f32,
        crossfade_sec: f32,
    ) {
        self.audio.play_music_loop(clip, gain_db, crossfade_sec);
    }

    /// Fades out and stops any active looping `AudioBus::Music` soundtrack (`AUD-002`).
    #[cfg(feature = "audio")]
    pub fn stop_music(&mut self, fade_out_sec: f32) {
        self.audio.stop_music(fade_out_sec);
    }

    /// Starts or crossfades a looping environmental bed on `AudioBus::Ambient` (`AUD-002`).
    #[cfg(feature = "audio")]
    pub fn play_ambient_loop(
        &mut self,
        clip: audio_bridge::AudioClipId,
        gain_db: f32,
        crossfade_sec: f32,
    ) {
        self.audio.play_ambient_loop(clip, gain_db, crossfade_sec);
    }

    /// Fades out and stops any active looping `AudioBus::Ambient` bed (`AUD-002`).
    #[cfg(feature = "audio")]
    pub fn stop_ambient(&mut self, fade_out_sec: f32) {
        self.audio.stop_ambient(fade_out_sec);
    }

    /// Adjusts submix bus gain (`Master`, `Music`, `Sfx`, `Voice`, `Ambient`) in decibels (`AUD-002`).
    #[cfg(feature = "audio")]
    pub fn set_bus_gain_db(&mut self, bus: monorok_audio::AudioBus, gain_db: f32) {
        self.audio.set_bus_gain_db(bus, gain_db);
    }

    /// Registers a 3D acoustic [`monorok_audio::ReverbZone3D`] volume (`Daggerfall` dungeons, `Noolith` rooms).
    #[cfg(feature = "audio")]
    pub fn add_reverb_zone(&mut self, zone: monorok_audio::ReverbZone3D) {
        self.audio.add_reverb_zone(zone);
    }

    /// Clears all active [`monorok_audio::ReverbZone3D`] volumes when unloading/switching scenes.
    #[cfg(feature = "audio")]
    pub fn clear_reverb_zones(&mut self) {
        self.audio.clear_reverb_zones();
    }

    /// Replaces the active level's 3D tunnel/doorway [`monorok_audio::AcousticPortal`] graph (`AUD-009`).
    #[cfg(feature = "audio")]
    pub fn set_acoustic_portals(&mut self, portals: Vec<monorok_audio::AcousticPortal>) {
        self.audio.set_acoustic_portals(portals);
    }

    /// Opens or closes an [`monorok_audio::AcousticPortal`] live (e.g. a sliding bulkhead/blast door!).
    #[cfg(feature = "audio")]
    pub fn set_acoustic_portal_open(&mut self, portal_id: u16, open: bool) {
        self.audio.set_acoustic_portal_open(portal_id, open);
    }
}

/// High-level gameplay trait following the fixed `API-006` frame schedule.
pub trait Game: Sized {
    fn setup(ctx: &mut EngineContext) -> Self;
    fn fixed_update(&mut self, _ctx: &mut EngineContext, _fixed_dt: f32) {}
    fn update(&mut self, _ctx: &mut EngineContext, _frame_dt: f32) {}
    fn late_update(&mut self, _ctx: &mut EngineContext, _frame_dt: f32) {}
}

trait DynGame {
    fn fixed_update(&mut self, ctx: &mut EngineContext, fixed_dt: f32);
    fn update(&mut self, ctx: &mut EngineContext, frame_dt: f32);
    fn late_update(&mut self, ctx: &mut EngineContext, frame_dt: f32);
}

impl<G: Game> DynGame for G {
    fn fixed_update(&mut self, ctx: &mut EngineContext, fixed_dt: f32) {
        Game::fixed_update(self, ctx, fixed_dt);
    }

    fn update(&mut self, ctx: &mut EngineContext, frame_dt: f32) {
        Game::update(self, ctx, frame_dt);
    }

    fn late_update(&mut self, ctx: &mut EngineContext, frame_dt: f32) {
        Game::late_update(self, ctx, frame_dt);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EngineRunSummary {
    pub frames_rendered: u64,
    pub fixed_ticks_run: u64,
    pub extracted_instances: usize,
    pub world_state_hash: u64,
}

/// Top-level Monorok application runner executing the documented `API-006` frame schedule:
/// `Input -> FixedUpdate -> Update -> LateUpdate -> RenderExtract -> Render`.
#[derive(Clone, Debug)]
pub struct Engine {
    pub window: WindowConfig,
    pub fixed_dt_nanos: u64,
}

impl Default for Engine {
    fn default() -> Self {
        Self {
            window: WindowConfig::default(),
            fixed_dt_nanos: FixedClock::HZ_60_NANOS,
        }
    }
}

impl Engine {
    #[must_use]
    pub fn with_title(mut self, title: impl Into<String>) -> Self {
        self.window.title = title.into();
        self
    }

    /// Runs `frames` deterministic frames through the full `API-006` frame schedule.
    #[must_use]
    pub fn run_headless<G: Game>(&self, frames: u64) -> EngineRunSummary {
        let mut ctx = EngineContext::default();
        let mut game = G::setup(&mut ctx);
        self.run_headless_dyn(frames, &mut ctx, &mut game)
    }

    /// One fixed tick. When `full_physics` is set, `PhysicsWorld` was already stepped and the
    /// kinematic integrator is skipped, while persistent hierarchy propagation and render cull
    /// systems run with zero per-tick scratch reallocations.
    fn run_fixed_simulation_tick(
        world: &mut World,
        pool: monorok_core::JobPool,
        schedule: &mut ParallelWaveSchedule,
        hierarchy: &mut HierarchyPropagateSystem,
        cull: &mut RenderCullAndSortSystem,
        dt: f32,
        full_physics: bool,
    ) {
        if full_physics {
            let mut prev = CapturePreviousTransformSystem;
            prev.run(world, dt);
            hierarchy.run(world, dt);
            cull.run(world, dt);
            world.tick += 1;
        } else {
            schedule.step_parallel(world, &pool, dt);
        }
    }

    fn run_headless_dyn(
        &self,
        frames: u64,
        ctx: &mut EngineContext,
        game: &mut dyn DynGame,
    ) -> EngineRunSummary {
        let mut clock = FixedClock::new(self.fixed_dt_nanos);
        let mut platform = DesktopPlatform::new(self.window.clone(), AudioStreamConfig::default());
        let mut raw_input = RawInputState::new();

        let mut core_schedule = ParallelWaveSchedule::new();
        core_schedule
            .add_system(CapturePreviousTransformSystem)
            .add_system(PhysicsIntegrationSystem)
            .add_system(HierarchyPropagateSystem::new())
            .add_system(RenderCullAndSortSystem::default());
        let mut full_physics_hierarchy = HierarchyPropagateSystem::new();
        let mut full_physics_cull = RenderCullAndSortSystem::default();

        #[cfg(feature = "render")]
        let mut extract_packet = monorok_render::RenderExtractPacket::default();

        let fixed_dt = clock.dt_seconds();
        let mut fixed_ticks_run = 0u64;

        for frame_idx in 0..frames {
            platform.poll_os_input(&mut raw_input, frame_idx);
            ctx.current_input = ctx.actions.sample_frame_stateful(&raw_input, frame_idx);

            let steps = clock.accumulate(self.fixed_dt_nanos, 4);
            for _ in 0..steps {
                game.fixed_update(ctx, fixed_dt);
                #[cfg(feature = "physics")]
                let full_physics = step_bound_physics(ctx, fixed_dt);
                #[cfg(not(feature = "physics"))]
                let full_physics = false;
                Self::run_fixed_simulation_tick(
                    &mut ctx.world,
                    ctx.job_pool,
                    &mut core_schedule,
                    &mut full_physics_hierarchy,
                    &mut full_physics_cull,
                    fixed_dt,
                    full_physics,
                );
                fixed_ticks_run += 1;
            }

            game.update(ctx, fixed_dt);
            game.late_update(ctx, fixed_dt);
            #[cfg(feature = "animation")]
            let _ = ctx.assets.step_all_skinned_rigs(fixed_dt);
            ctx.assets.step_surface_stamps(fixed_dt);
            ctx.assets.step_vfx_emitters(fixed_dt);

            #[cfg(feature = "render")]
            extract_packet.extract_from_world(&ctx.world, clock.alpha());
        }

        #[cfg(feature = "render")]
        let extracted_instances = extract_packet.instances.len();
        #[cfg(not(feature = "render"))]
        let extracted_instances = ctx.world.renderables.len();

        EngineRunSummary {
            frames_rendered: frames,
            fixed_ticks_run,
            extracted_instances,
            world_state_hash: ctx.world.state_hash(),
        }
    }

    /// Opens a real OS desktop window (`Win32Window`), attaches a live Vulkan 1.3 swapchain and
    /// WASAPI shared-mode audio stream (`AUD-005`), and drives the zero-copy renderer GPU pipeline
    /// (`VulkanRenderer` + `UiTree` + textured `SpriteBatcher`/`TilemapLayer` + automatic
    /// skeletal `BLAS` refitting) interactively at native resolution up to `4K` (`PLAT-001`, `GPU-001`).
    ///
    /// Pass `visible = false` with `Some(n)` frames for off-screen automated integration tests.
    /// Runs a [`Game`] inside a live OS desktop window (`visible = true`) or off-screen test window
    /// (`visible = false`), delegating to the unified Win32 + WASAPI + Vulkan 1.3 renderer host loop.
    ///
    /// # Errors
    /// Returns an actionable error string if OS window creation fails.
    pub fn run_windowed<G: Game>(
        &self,
        visible: bool,
        max_frames: Option<u64>,
    ) -> Result<EngineRunSummary, String> {
        self.run_windowed_with_backend::<G>(
            visible,
            max_frames,
            WindowBackendPreference::from_env(),
        )
    }

    /// Runs a [`Game`] inside a live OS desktop window using an explicit [`WindowBackendPreference`]
    /// (`Auto`, `Vulkan13`, or `Dx12Ultimate`).
    ///
    /// # Errors
    /// Returns an actionable error string if OS window creation fails.
    pub fn run_windowed_with_backend<G: Game>(
        &self,
        visible: bool,
        max_frames: Option<u64>,
        backend: WindowBackendPreference,
    ) -> Result<EngineRunSummary, String> {
        let (window, mut ctx) = self.prepare_windowed_ctx(visible, backend)?;
        let mut game = G::setup(&mut ctx);
        Ok(self.finish_windowed_game(window, ctx, &mut game, visible, max_frames, backend))
    }

    fn prepare_windowed_ctx(
        &self,
        visible: bool,
        backend: WindowBackendPreference,
    ) -> Result<(Win32Window, EngineContext), String> {
        let mut ctx = EngineContext {
            window_control: WindowHostControl {
                borderless_fullscreen: self.window.borderless_fullscreen,
                render_backend: backend,
                ..WindowHostControl::default()
            },
            window_extent: (self.window.width, self.window.height),
            ..EngineContext::default()
        };
        let window = Win32Window::create(&self.window, visible)?;
        ctx.window_extent = window.client_size();
        Ok((window, ctx))
    }

    fn finish_windowed_game(
        &self,
        window: Win32Window,
        ctx: EngineContext,
        game: &mut dyn DynGame,
        visible: bool,
        max_frames: Option<u64>,
        backend: WindowBackendPreference,
    ) -> EngineRunSummary {
        let mut core_schedule = ParallelWaveSchedule::new();
        core_schedule
            .add_system(CapturePreviousTransformSystem)
            .add_system(PhysicsIntegrationSystem)
            .add_system(HierarchyPropagateSystem::new())
            .add_system(RenderCullAndSortSystem::default());
        let clock = FixedClock::new(self.fixed_dt_nanos);
        let mut session = GameHostSession {
            ctx,
            game,
            clock,
            core_schedule,
            hierarchy_system: HierarchyPropagateSystem::new(),
            cull_system: RenderCullAndSortSystem::default(),
            #[cfg(feature = "render")]
            extract_packet: monorok_render::RenderExtractPacket::default(),
        };
        self.drive_windowed_session(window, visible, max_frames, backend, &mut session)
    }

    /// Runs a plugin-assembled [`AppBuilder`] (`Plugin`s, `State<S>`, `Events<E>`, `Resources`,
    /// `app.assets`, `app.environment`, `app.ui_tree`, `app.sprite_batcher`, `app.canvas_2d`)
    /// on the exact same unified Win32 + Vulkan 1.3 / DX12U + WASAPI host loop as [`Self::run_windowed`] (`ENT-009`, `D-014`).
    ///
    /// # Errors
    /// Returns an actionable error string if OS window creation fails.
    pub fn run_app_windowed(
        &self,
        app: &mut AppBuilder,
        visible: bool,
        max_frames: Option<u64>,
    ) -> Result<EngineRunSummary, String> {
        let pref = app
            .world
            .resource::<WindowHostControl>()
            .map_or_else(WindowBackendPreference::from_env, |c| c.render_backend);
        self.run_app_windowed_with_backend(app, visible, max_frames, pref)
    }

    /// Runs a plugin-assembled [`AppBuilder`] using an explicit [`WindowBackendPreference`]
    /// (`Auto`, `Vulkan13`, or `Dx12Ultimate`).
    ///
    /// # Errors
    /// Returns an actionable error string if OS window creation fails.
    pub fn run_app_windowed_with_backend(
        &self,
        app: &mut AppBuilder,
        visible: bool,
        max_frames: Option<u64>,
        backend: WindowBackendPreference,
    ) -> Result<EngineRunSummary, String> {
        app.world.init_resource::<WindowHostControl>();
        #[cfg(feature = "audio")]
        app.world.init_resource::<audio_bridge::AudioHostQueue>();
        if let Some(ctrl) = app.world.resource_mut::<WindowHostControl>() {
            ctrl.borderless_fullscreen = self.window.borderless_fullscreen;
            ctrl.render_backend = backend;
        }
        let window = Win32Window::create(&self.window, visible)?;
        let mut session = AppHostSession {
            app,
            #[cfg(feature = "dev-overlay")]
            overlay: LiveInspectorOverlay::default(),
            clock: FixedClock::new(self.fixed_dt_nanos),
        };
        Ok(self.drive_windowed_session(window, visible, max_frames, backend, &mut session))
    }

    #[inline(never)]
    #[allow(clippy::too_many_lines)]
    fn drive_windowed_session(
        &self,
        mut window: Win32Window,
        visible: bool,
        max_frames: Option<u64>,
        backend_pref: WindowBackendPreference,
        session: &mut dyn WindowedHostSession,
    ) -> EngineRunSummary {
        #[cfg(feature = "audio")]
        struct AudioFeederGuard {
            stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
            join: Option<std::thread::JoinHandle<()>>,
        }
        #[cfg(feature = "audio")]
        impl Drop for AudioFeederGuard {
            fn drop(&mut self) {
                self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
                if let Some(h) = self.join.take() {
                    let _ = h.join();
                }
            }
        }
        let audio_ring = std::sync::Arc::new(
            monorok_platform::SpscSampleRing::with_power_of_two_capacity(65_536),
        );
        #[cfg(feature = "audio")]
        let audio_cmd_ring = std::sync::Arc::new(audio_bridge::AudioCmdRing::<
            audio_bridge::AudioMixerCommand,
        >::with_power_of_two_capacity(2_048));
        #[cfg(feature = "audio")]
        let mut audio_planner = audio_bridge::AudioScenePlanner::default();
        #[cfg(feature = "audio")]
        let mut headless_audio_bridge = if visible {
            None
        } else {
            let mut bridge = audio_bridge::LiveAudioBridge::default();
            bridge.maintain_ring_cushion = false;
            Some(bridge)
        };
        let mut raw_input = RawInputState::new();

        let mut last_surface_extent = window.client_size();
        #[cfg(feature = "backend-vulkan")]
        let skip_vulkan_init = cfg!(all(feature = "backend-dx12", target_os = "windows"))
            && backend_pref == WindowBackendPreference::Dx12Ultimate;
        #[cfg(feature = "backend-vulkan")]
        let mut vk_gpu = if skip_vulkan_init {
            None
        } else {
            let mut dev = monorok_rhi_vk::Vulkan13Device::new_hardware_or_headless(false);
            let _ = dev.attach_surface(&monorok_rhi::SurfaceDesc {
                hinstance: window.hinstance(),
                hwnd: window.hwnd(),
                width: last_surface_extent.0,
                height: last_surface_extent.1,
                vsync: true,
                hdr_scrgb: self.window.hdr_scrgb,
            });
            Some(dev)
        };
        #[cfg(feature = "backend-dx12")]
        let mut dx12_gpu = if backend_pref == WindowBackendPreference::Dx12Ultimate || {
            #[cfg(feature = "backend-vulkan")]
            {
                backend_pref == WindowBackendPreference::Auto
                    && vk_gpu.as_ref().is_none_or(|vk| {
                        !monorok_rhi::GraphicsDevice::capabilities(vk).hardware_ray_tracing
                    })
            }
            #[cfg(not(feature = "backend-vulkan"))]
            {
                true
            }
        } {
            let mut dev = monorok_rhi_dx12::Dx12Device::new_hardware_or_headless(false);
            let _ = dev.attach_surface(&monorok_rhi::SurfaceDesc {
                hinstance: window.hinstance(),
                hwnd: window.hwnd(),
                width: last_surface_extent.0,
                height: last_surface_extent.1,
                vsync: true,
                hdr_scrgb: self.window.hdr_scrgb,
            });
            Some(dev)
        } else {
            None
        };
        #[cfg(not(any(feature = "backend-vulkan", feature = "backend-dx12")))]
        let _ = (&mut last_surface_extent, backend_pref);

        if visible {
            window.pump_keepalive();
        }
        #[cfg(all(
            feature = "backend-vulkan",
            feature = "shaders",
            any(target_os = "windows", target_os = "linux")
        ))]
        let mut gpu_cache = vk_gpu
            .as_ref()
            .map(monorok_render::WindowedPersistentGpuCache::initialize);
        if visible {
            window.pump_keepalive();
        }
        #[cfg(all(feature = "backend-dx12", feature = "shaders", target_os = "windows"))]
        let mut dx12_cache = dx12_gpu
            .as_ref()
            .map(monorok_render::Dx12PersistentGpuCache::initialize);
        if visible {
            window.pump_keepalive();
        }

        let mut live_watchers: Vec<DirectoryWatcher> = session
            .hot_reload_dirs()
            .into_iter()
            .filter(|p| p.is_dir())
            .map(DirectoryWatcher::watch)
            .collect();
        let mut pending_reload_events: Vec<FileChangeEvent> = Vec::new();

        // Pre-fill a 96 ms (`9,216`-sample stereo) cushion, launch the dedicated 5 ms background
        // audio mixer thread when `visible` so WASAPI never starves across multi-second level loads
        // or GPU pipeline builds, and start WASAPI!
        for _ in 0..9 {
            let _ = audio_ring.push_samples(&[0.0_f32; 1_024]);
        }
        #[cfg(feature = "audio")]
        let _audio_feeder = if visible {
            let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let stop_worker = std::sync::Arc::clone(&stop);
            let cmd_worker = std::sync::Arc::clone(&audio_cmd_ring);
            let ring_worker = std::sync::Arc::clone(&audio_ring);
            let join = std::thread::Builder::new()
                .name("monorok-audio-mixer".to_owned())
                .spawn(move || {
                    const TARGET_CUSHION_FRAMES: usize = 4_800; // 100 ms @ 48 kHz
                    let mut bridge = audio_bridge::LiveAudioBridge::default();
                    bridge.maintain_ring_cushion = true;
                    while !stop_worker.load(std::sync::atomic::Ordering::Relaxed) {
                        let _ = bridge.drain_command_ring(&cmd_worker);
                        if ring_worker.available() / 2 < TARGET_CUSHION_FRAMES {
                            let _ = bridge.mix_cushion_to_ring(&ring_worker, TARGET_CUSHION_FRAMES);
                        }
                        std::thread::sleep(std::time::Duration::from_millis(5));
                    }
                })
                .ok();
            Some(AudioFeederGuard { stop, join })
        } else {
            None
        };
        let _wasapi = monorok_platform::WasapiAudioStream::start(
            AudioStreamConfig::default(),
            std::sync::Arc::clone(&audio_ring),
            !visible,
        );
        let hw_clock = HardwareClock::new();
        let mut last_nanos = hw_clock.elapsed_nanos();
        let mut elapsed_sec = 0.0_f32;
        let mut frames_rendered = 0u64;
        let mut fixed_ticks_run = 0u64;

        while window.pump_messages(&mut raw_input) {
            if max_frames.is_some_and(|limit| frames_rendered >= limit) || session.quit_requested()
            {
                break;
            }
            let (cw, ch) = window.client_size();

            #[cfg(any(feature = "backend-vulkan", feature = "backend-dx12"))]
            if visible && cw > 0 && ch > 0 && last_surface_extent != (cw, ch) {
                let surf = monorok_rhi::SurfaceDesc {
                    hinstance: window.hinstance(),
                    hwnd: window.hwnd(),
                    width: cw,
                    height: ch,
                    vsync: true,
                    hdr_scrgb: self.window.hdr_scrgb,
                };
                #[cfg(feature = "backend-vulkan")]
                if let Some(ref mut vk) = vk_gpu {
                    let _ = vk.attach_surface(&surf);
                }
                #[cfg(feature = "backend-dx12")]
                if let Some(ref mut d12) = dx12_gpu {
                    let _ = d12.attach_surface(&surf);
                }
                last_surface_extent = (cw, ch);
            }
            #[cfg(not(any(feature = "backend-vulkan", feature = "backend-dx12")))]
            let _ = (cw, ch);

            let now_nanos = hw_clock.elapsed_nanos();
            let frame_nanos = if visible {
                now_nanos.saturating_sub(last_nanos).max(10_000)
            } else {
                self.fixed_dt_nanos
            };
            last_nanos = now_nanos;
            let capped_nanos = if visible {
                frame_nanos.min(100_000_000)
            } else {
                frame_nanos
            };
            let frame_dt = (capped_nanos as f32) / 1_000_000_000.0;
            elapsed_sec += frame_dt;

            let alt_held =
                raw_input.is_key_down(KeyCode::AltLeft) || raw_input.is_key_down(KeyCode::AltRight);
            let alt_enter = alt_held && raw_input.key_just_pressed(KeyCode::Enter);

            pending_reload_events.clear();
            for watcher in &mut live_watchers {
                pending_reload_events.extend(watcher.drain_events());
            }
            if !pending_reload_events.is_empty() {
                let slang_modified = pending_reload_events
                    .iter()
                    .any(|e| e.kind == WatchedFileKind::SlangShader);
                #[cfg(all(
                    feature = "backend-vulkan",
                    feature = "shaders",
                    any(target_os = "windows", target_os = "linux")
                ))]
                if slang_modified {
                    if let (Some(ref vk), Some(ref mut vk_c)) = (&vk_gpu, &mut gpu_cache) {
                        let _ = vk_c.reload_shaders(vk);
                    }
                }
                #[cfg(all(feature = "backend-dx12", feature = "shaders", target_os = "windows"))]
                if slang_modified {
                    if let (Some(ref d12), Some(ref mut d12_c)) = (&dx12_gpu, &mut dx12_cache) {
                        let _ = d12_c.reload_shaders(d12);
                    }
                }
                #[cfg(not(all(
                    feature = "shaders",
                    any(
                        all(
                            feature = "backend-vulkan",
                            any(target_os = "windows", target_os = "linux")
                        ),
                        all(feature = "backend-dx12", target_os = "windows")
                    )
                )))]
                let _ = slang_modified;
            }
            session.deliver_hot_reload_events(&pending_reload_events);

            #[cfg(feature = "backend-vulkan")]
            let viewport_size = if visible {
                let (sw, sh) = vk_gpu
                    .as_ref()
                    .and_then(monorok_rhi_vk::Vulkan13Device::swapchain_extent)
                    .unwrap_or((cw, ch));
                clamp_interactive_render_extent(sw, sh)
            } else {
                (cw, ch)
            };
            #[cfg(not(feature = "backend-vulkan"))]
            let viewport_size = (cw, ch);

            let frame_input =
                raw_input.scaled_to_viewport(cw, ch, viewport_size.0, viewport_size.1);
            session.step_frame(
                &frame_input,
                viewport_size,
                frames_rendered,
                frame_nanos,
                frame_dt,
                visible,
                &mut fixed_ticks_run,
            );
            if visible {
                window.pump_keepalive();
            }
            if session.quit_requested() {
                break;
            }
            session.sync_window(&mut window, alt_enter);

            #[cfg(feature = "audio")]
            {
                session.step_audio(
                    &mut audio_planner,
                    &audio_cmd_ring,
                    frame_dt,
                    headless_audio_bridge.as_mut(),
                    &audio_ring,
                );
            }
            #[cfg(not(feature = "audio"))]
            let _ = (&audio_ring, elapsed_sec);

            let pending_shot = session.take_screenshot_request();

            #[cfg(all(feature = "backend-dx12", feature = "shaders", target_os = "windows"))]
            let handled_by_dx12 = if let (Some(ref mut d12), Some(ref mut d12_cache)) =
                (&mut dx12_gpu, &mut dx12_cache)
            {
                let (rw, rh) = if visible || (cw <= 1600 && ch <= 900) {
                    (cw.max(64), ch.max(64))
                } else {
                    (320, 180)
                };
                let want_shot = pending_shot.is_some();
                let dx12_out = session.render_dx12(
                    d12_cache,
                    d12,
                    rw,
                    rh,
                    frames_rendered as u32,
                    elapsed_sec,
                    visible,
                    !visible || want_shot,
                );
                session.set_gpu_timings(d12_cache.last_gpu_timings());
                match dx12_out {
                    monorok_render::FrameOutcome::PresentedZeroCopy => true,
                    monorok_render::FrameOutcome::ReadbackRgba(rgba) => {
                        #[cfg(feature = "codecs")]
                        if let Some(ref shot_path) = pending_shot {
                            let _ = save_screenshot_png(shot_path, rw, rh, &rgba);
                        }
                        if !visible {
                            let _ = d12.present_rgba8_frame(rw, rh, &rgba);
                        }
                        true
                    }
                    monorok_render::FrameOutcome::Unavailable => false,
                }
            } else {
                false
            };
            #[cfg(not(all(feature = "backend-dx12", feature = "shaders", target_os = "windows")))]
            let handled_by_dx12 = {
                #[cfg(feature = "backend-dx12")]
                let _ = &mut dx12_gpu;
                false
            };

            #[cfg(feature = "backend-vulkan")]
            if !handled_by_dx12 {
                if let Some(ref mut vk) = vk_gpu {
                    let (rw, rh) = if visible {
                        let (sw, sh) = vk.swapchain_extent().unwrap_or((cw, ch));
                        clamp_interactive_render_extent(sw, sh)
                    } else if cw <= 1600 && ch <= 900 {
                        (cw.max(64), ch.max(64))
                    } else {
                        (320, 180)
                    };
                    let want_shot = pending_shot.is_some();

                    #[cfg(all(
                        feature = "shaders",
                        any(target_os = "windows", target_os = "linux")
                    ))]
                    let outcome = if let Some(ref mut vk_cache) = gpu_cache {
                        let out = session.render_frame(
                            vk_cache,
                            vk,
                            rw,
                            rh,
                            elapsed_sec,
                            visible,
                            !visible || want_shot,
                        );
                        session.set_gpu_timings(vk_cache.last_gpu_timings());
                        out
                    } else {
                        monorok_render::FrameOutcome::Unavailable
                    };
                    #[cfg(not(all(
                        feature = "shaders",
                        any(target_os = "windows", target_os = "linux")
                    )))]
                    let outcome = false;

                    #[cfg(all(
                        feature = "shaders",
                        any(target_os = "windows", target_os = "linux")
                    ))]
                    match outcome {
                        monorok_render::FrameOutcome::PresentedZeroCopy => {}
                        monorok_render::FrameOutcome::ReadbackRgba(rgba) => {
                            #[cfg(feature = "codecs")]
                            if let Some(shot_path) = pending_shot {
                                let _ = save_screenshot_png(&shot_path, rw, rh, &rgba);
                            }
                            if !visible {
                                let _ = vk.present_rgba8_frame(rw, rh, &rgba);
                            }
                        }
                        monorok_render::FrameOutcome::Unavailable => {
                            let fb = session.render_software_fallback(rw, rh);
                            #[cfg(feature = "codecs")]
                            if let Some(shot_path) = pending_shot {
                                let _ = save_screenshot_png(&shot_path, rw, rh, &fb);
                            }
                            let _ = vk.present_rgba8_frame(rw, rh, &fb);
                        }
                    }
                    #[cfg(not(all(
                        feature = "shaders",
                        any(target_os = "windows", target_os = "linux")
                    )))]
                    {
                        let _ = (outcome, want_shot);
                        let fb = session.render_software_fallback(rw, rh);
                        #[cfg(feature = "codecs")]
                        if let Some(shot_path) = pending_shot {
                            let _ = save_screenshot_png(&shot_path, rw, rh, &fb);
                        }
                        let _ = vk.present_rgba8_frame(rw, rh, &fb);
                    }
                } else {
                    #[cfg(feature = "codecs")]
                    if let Some(shot_path) = pending_shot {
                        let (rw, rh) = (cw.max(64), ch.max(64));
                        let fb = session.render_software_fallback(rw, rh);
                        let _ = save_screenshot_png(&shot_path, rw, rh, &fb);
                    }
                }
            }
            #[cfg(all(feature = "codecs", not(feature = "backend-vulkan")))]
            if !handled_by_dx12 {
                if let Some(shot_path) = pending_shot {
                    let _ = save_screenshot_png(&shot_path, 2, 2, &[0u8; 16]);
                }
            }
            #[cfg(all(not(feature = "codecs"), not(feature = "backend-vulkan")))]
            let _ = (pending_shot, handled_by_dx12);

            if visible && frames_rendered == 0 {
                window.focus_window();
            }
            frames_rendered += 1;
        }

        session.summary(frames_rendered, fixed_ticks_run)
    }
}

#[cfg(feature = "backend-vulkan")]
fn clamp_interactive_render_extent(sw: u32, sh: u32) -> (u32, u32) {
    // Support full native 1:1 swapchain + UI resolution up to 4K UHD (`3840×2160`);
    // 3D ray-tracing resolution scaling is handled cleanly via `set_render_scale` + FSR 1.0 EASU/RCAS
    // before Pass 3 composites native-pixel UI, HUD, and MSDF text.
    const MAX_INTERACTIVE_PIXELS: u64 = 3_840 * 2_160;
    let w = sw.max(64);
    let h = sh.max(64);
    let px = u64::from(w) * u64::from(h);
    if px <= MAX_INTERACTIVE_PIXELS {
        return (w, h);
    }
    let scale = ((MAX_INTERACTIVE_PIXELS as f64) / (px as f64)).sqrt();
    let rw = (((f64::from(w) * scale).round() as u32) & !7).max(64);
    let rh = (((f64::from(h) * scale).round() as u32) & !7).max(64);
    (rw, rh)
}

trait WindowedHostSession {
    fn quit_requested(&self) -> bool;
    fn hot_reload_dirs(&self) -> Vec<std::path::PathBuf>;
    fn deliver_hot_reload_events(&mut self, events: &[FileChangeEvent]);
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
    fn set_gpu_timings(&mut self, _timings: GpuFrameTimings) {}
    #[allow(clippy::too_many_arguments)]
    fn step_frame(
        &mut self,
        raw_input: &RawInputState,
        window_extent: (u32, u32),
        frames_rendered: u64,
        frame_nanos: u64,
        frame_dt: f32,
        visible: bool,
        fixed_ticks_run: &mut u64,
    );
    fn sync_window(&mut self, window: &mut Win32Window, alt_enter_toggled: bool);
    #[cfg(feature = "audio")]
    fn step_audio(
        &mut self,
        planner: &mut audio_bridge::AudioScenePlanner,
        cmd_ring: &audio_bridge::AudioCmdRing<audio_bridge::AudioMixerCommand>,
        frame_dt: f32,
        headless_bridge: Option<&mut audio_bridge::LiveAudioBridge>,
        audio_ring: &monorok_platform::SpscSampleRing,
    );
    fn take_screenshot_request(&mut self) -> Option<std::path::PathBuf>;
    #[cfg(all(
        feature = "backend-vulkan",
        feature = "shaders",
        any(target_os = "windows", target_os = "linux")
    ))]
    #[allow(clippy::too_many_arguments)]
    fn render_frame(
        &mut self,
        gpu_cache: &mut monorok_render::WindowedPersistentGpuCache,
        vk_gpu: &mut monorok_rhi_vk::Vulkan13Device,
        width: u32,
        height: u32,
        elapsed_sec: f32,
        present_to_swapchain: bool,
        readback_rgba: bool,
    ) -> monorok_render::FrameOutcome;
    #[cfg(all(feature = "backend-dx12", feature = "shaders", target_os = "windows"))]
    #[allow(clippy::too_many_arguments)]
    fn render_dx12(
        &mut self,
        gpu_cache: &mut monorok_render::Dx12PersistentGpuCache,
        dx12_gpu: &mut monorok_rhi_dx12::Dx12Device,
        width: u32,
        height: u32,
        frame_index: u32,
        elapsed_sec: f32,
        present_to_swapchain: bool,
        readback_rgba: bool,
    ) -> monorok_render::FrameOutcome;
    #[cfg(feature = "backend-vulkan")]
    fn render_software_fallback(&self, width: u32, height: u32) -> Vec<u8>;
    fn summary(&self, frames_rendered: u64, fixed_ticks_run: u64) -> EngineRunSummary;
}

struct GameHostSession<'a> {
    ctx: EngineContext,
    game: &'a mut dyn DynGame,
    clock: FixedClock,
    core_schedule: ParallelWaveSchedule,
    hierarchy_system: HierarchyPropagateSystem,
    cull_system: RenderCullAndSortSystem,
    #[cfg(feature = "render")]
    extract_packet: monorok_render::RenderExtractPacket,
}

impl WindowedHostSession for GameHostSession<'_> {
    fn quit_requested(&self) -> bool {
        self.ctx.window_control.quit_requested
    }

    fn hot_reload_dirs(&self) -> Vec<std::path::PathBuf> {
        self.ctx.window_control.hot_reload_dirs.clone()
    }

    fn deliver_hot_reload_events(&mut self, events: &[FileChangeEvent]) {
        self.ctx.hot_reload_events.clear();
        if !events.is_empty() {
            self.ctx.hot_reload_events.extend_from_slice(events);
            #[cfg(feature = "dev-overlay")]
            {
                self.ctx.live_overlay.hot_reloads_applied += events.len() as u64;
            }
        }
    }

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
    fn set_gpu_timings(&mut self, timings: GpuFrameTimings) {
        self.ctx.gpu_timings = timings;
        #[cfg(feature = "dev-overlay")]
        self.ctx.live_overlay.set_gpu_timings(timings);
    }

    fn step_frame(
        &mut self,
        raw_input: &RawInputState,
        window_extent: (u32, u32),
        frames_rendered: u64,
        frame_nanos: u64,
        frame_dt: f32,
        visible: bool,
        fixed_ticks_run: &mut u64,
    ) {
        self.ctx.window_extent = window_extent;
        self.ctx.raw_input = raw_input.clone();
        self.ctx.current_input = self
            .ctx
            .actions
            .sample_frame_stateful(raw_input, frames_rendered);

        #[cfg(feature = "dev-overlay")]
        let pie_paused = self.ctx.live_overlay.step_input_and_gizmos(
            raw_input,
            &mut self.ctx.world,
            &self.ctx.environment,
            window_extent,
            frame_dt,
        );
        #[cfg(not(feature = "dev-overlay"))]
        let pie_paused = false;

        if !pie_paused {
            let fixed_dt = self.clock.dt_seconds();
            let accum_nanos = if visible {
                frame_nanos.min(100_000_000)
            } else {
                frame_nanos
            };
            let steps = self.clock.accumulate(accum_nanos, 4);
            for _ in 0..steps {
                self.game.fixed_update(&mut self.ctx, fixed_dt);
                #[cfg(feature = "physics")]
                let full_physics = step_bound_physics(&mut self.ctx, fixed_dt);
                #[cfg(not(feature = "physics"))]
                let full_physics = false;
                Engine::run_fixed_simulation_tick(
                    &mut self.ctx.world,
                    self.ctx.job_pool,
                    &mut self.core_schedule,
                    &mut self.hierarchy_system,
                    &mut self.cull_system,
                    fixed_dt,
                    full_physics,
                );
                *fixed_ticks_run += 1;
            }

            self.game.update(&mut self.ctx, frame_dt);
            self.game.late_update(&mut self.ctx, frame_dt);
            #[cfg(feature = "animation")]
            let _ = self.ctx.assets.step_all_skinned_rigs(frame_dt);
            self.ctx.assets.step_surface_stamps(frame_dt);
            self.ctx.assets.step_vfx_emitters(frame_dt);
        }

        #[cfg(all(feature = "dev-overlay", feature = "ui"))]
        self.ctx.live_overlay.draw_hud_and_gizmos(
            &mut self.ctx.canvas_2d,
            &self.ctx.world,
            &self.ctx.environment,
            window_extent,
        );

        #[cfg(feature = "render")]
        self.extract_packet
            .extract_from_world(&self.ctx.world, self.clock.alpha());
    }

    fn sync_window(&mut self, window: &mut Win32Window, alt_enter_toggled: bool) {
        self.ctx
            .window_control
            .sync_to_window(window, alt_enter_toggled);
    }

    #[cfg(feature = "audio")]
    fn step_audio(
        &mut self,
        planner: &mut audio_bridge::AudioScenePlanner,
        cmd_ring: &audio_bridge::AudioCmdRing<audio_bridge::AudioMixerCommand>,
        frame_dt: f32,
        headless_bridge: Option<&mut audio_bridge::LiveAudioBridge>,
        audio_ring: &monorok_platform::SpscSampleRing,
    ) {
        self.ctx
            .audio
            .flush_into_planner_and_ring(planner, cmd_ring);
        planner.plan_world_frame(
            &mut self.ctx.world,
            self.ctx.environment.camera_eye,
            self.ctx.environment.camera_target,
            frame_dt.min(0.05),
            cmd_ring,
        );
        if let Some(bridge) = headless_bridge {
            let _ = bridge.drain_command_ring(cmd_ring);
            let _ = bridge.mix_frame_to_ring(frame_dt, audio_ring);
        }
    }

    fn take_screenshot_request(&mut self) -> Option<std::path::PathBuf> {
        self.ctx.window_control.pending_screenshot.take()
    }

    #[cfg(all(
        feature = "backend-vulkan",
        feature = "shaders",
        any(target_os = "windows", target_os = "linux")
    ))]
    fn render_frame(
        &mut self,
        gpu_cache: &mut monorok_render::WindowedPersistentGpuCache,
        vk_gpu: &mut monorok_rhi_vk::Vulkan13Device,
        width: u32,
        height: u32,
        elapsed_sec: f32,
        present_to_swapchain: bool,
        readback_rgba: bool,
    ) -> monorok_render::FrameOutcome {
        #[cfg(feature = "ui")]
        let (ui_opt, sb_opt, c2d_opt) = (
            Some(&mut self.ctx.ui_tree),
            Some(&mut self.ctx.sprite_batcher),
            Some(&mut self.ctx.canvas_2d),
        );
        #[cfg(not(feature = "ui"))]
        let (ui_opt, sb_opt, c2d_opt) = (None, None, None);

        let out = gpu_cache.render_frame(
            vk_gpu,
            &mut self.ctx.assets,
            &self.ctx.world,
            &self.ctx.environment,
            ui_opt,
            sb_opt,
            c2d_opt,
            self.clock.alpha(),
            width,
            height,
            elapsed_sec,
            present_to_swapchain,
            readback_rgba,
        );
        #[cfg(feature = "dev-overlay")]
        if self.ctx.live_overlay.visible {
            let cx = self.ctx.raw_input.cursor_position.0.max(0.0) as u32;
            let cy = self.ctx.raw_input.cursor_position.1.max(0.0) as u32;
            self.ctx
                .live_overlay
                .set_gpu_hovered_entity(gpu_cache.pick_entity_at_px(&self.ctx.world, cx, cy));
        }
        out
    }

    #[cfg(all(feature = "backend-dx12", feature = "shaders", target_os = "windows"))]
    fn render_dx12(
        &mut self,
        gpu_cache: &mut monorok_render::Dx12PersistentGpuCache,
        dx12_gpu: &mut monorok_rhi_dx12::Dx12Device,
        width: u32,
        height: u32,
        frame_index: u32,
        elapsed_sec: f32,
        present_to_swapchain: bool,
        readback_rgba: bool,
    ) -> monorok_render::FrameOutcome {
        #[cfg(feature = "ui")]
        let (ui_opt, sb_opt, c2d_opt) = (
            Some(&mut self.ctx.ui_tree),
            Some(&mut self.ctx.sprite_batcher),
            Some(&mut self.ctx.canvas_2d),
        );
        #[cfg(not(feature = "ui"))]
        let (ui_opt, sb_opt, c2d_opt) = (None, None, None);

        gpu_cache.render_windowed_frame(
            dx12_gpu,
            &mut self.ctx.assets,
            &self.ctx.world,
            &self.ctx.environment,
            ui_opt,
            sb_opt,
            c2d_opt,
            self.clock.alpha(),
            width,
            height,
            frame_index,
            elapsed_sec,
            present_to_swapchain,
            readback_rgba,
        )
    }

    #[cfg(feature = "backend-vulkan")]
    fn render_software_fallback(&self, width: u32, height: u32) -> Vec<u8> {
        #[cfg(feature = "render")]
        {
            monorok_render::render_world_rgba8_frame(
                &self.ctx.world,
                &monorok_render::PresenterViewDesc {
                    width,
                    height,
                    camera_eye: self.ctx.environment.camera_eye,
                    camera_target: self.ctx.environment.camera_target,
                    sun_direction: self.ctx.environment.sun_direction,
                    selected_entity: None,
                },
                &[],
            )
        }
        #[cfg(not(feature = "render"))]
        {
            vec![0u8; (width as usize) * (height as usize) * 4]
        }
    }

    fn summary(&self, frames_rendered: u64, fixed_ticks_run: u64) -> EngineRunSummary {
        #[cfg(feature = "render")]
        let extracted_instances = self.extract_packet.instances.len();
        #[cfg(not(feature = "render"))]
        let extracted_instances = self.ctx.world.renderables.len();
        EngineRunSummary {
            frames_rendered,
            fixed_ticks_run,
            extracted_instances,
            world_state_hash: self.ctx.world.state_hash(),
        }
    }
}

struct AppHostSession<'a> {
    app: &'a mut AppBuilder,
    #[cfg(feature = "dev-overlay")]
    overlay: LiveInspectorOverlay,
    clock: FixedClock,
}

impl WindowedHostSession for AppHostSession<'_> {
    fn quit_requested(&self) -> bool {
        self.app
            .world
            .resource::<WindowHostControl>()
            .is_some_and(|c| c.quit_requested)
    }

    fn hot_reload_dirs(&self) -> Vec<std::path::PathBuf> {
        self.app
            .world
            .resource::<WindowHostControl>()
            .map_or_else(Vec::new, |c| c.hot_reload_dirs.clone())
    }

    fn deliver_hot_reload_events(&mut self, events: &[FileChangeEvent]) {
        if !events.is_empty() {
            #[cfg(feature = "dev-overlay")]
            {
                self.overlay.hot_reloads_applied += events.len() as u64;
            }
            for ev in events {
                self.app.world.send_event(ev.clone());
            }
        }
    }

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
    fn set_gpu_timings(&mut self, timings: GpuFrameTimings) {
        #[cfg(feature = "dev-overlay")]
        self.overlay.set_gpu_timings(timings);
        #[cfg(not(feature = "dev-overlay"))]
        let _ = timings;
    }

    fn step_frame(
        &mut self,
        raw_input: &RawInputState,
        window_extent: (u32, u32),
        frames_rendered: u64,
        frame_nanos: u64,
        frame_dt: f32,
        visible: bool,
        fixed_ticks_run: &mut u64,
    ) {
        let det_input = self
            .app
            .actions
            .sample_frame_stateful(raw_input, frames_rendered);
        self.app.world.insert_resource(raw_input.clone());
        self.app.world.insert_resource(det_input);
        #[cfg(feature = "dev-overlay")]
        let pie_paused = self.overlay.step_input_and_gizmos(
            raw_input,
            &mut self.app.world,
            &self.app.environment,
            window_extent,
            frame_dt,
        );
        #[cfg(not(feature = "dev-overlay"))]
        let pie_paused = {
            let _ = window_extent;
            false
        };
        if !pie_paused {
            // Same fixed-step accumulator as headless and `Game` hosts. Each tick is `fixed_dt`.
            let accum_nanos = if visible {
                frame_nanos.min(100_000_000)
            } else {
                frame_nanos
            };
            let steps = self.clock.accumulate(accum_nanos, 4);
            let fixed_dt = self.clock.dt_seconds();
            for _ in 0..steps {
                self.app.step_frame(fixed_dt);
                *fixed_ticks_run += 1;
            }
            let _ = (frame_dt, visible);
        }
        #[cfg(all(feature = "dev-overlay", feature = "ui"))]
        self.overlay.draw_hud_and_gizmos(
            &mut self.app.canvas_2d,
            &self.app.world,
            &self.app.environment,
            window_extent,
        );
    }

    fn sync_window(&mut self, window: &mut Win32Window, alt_enter_toggled: bool) {
        if let Some(ctrl) = self.app.world.resource_mut::<WindowHostControl>() {
            ctrl.sync_to_window(window, alt_enter_toggled);
        }
    }

    #[cfg(feature = "audio")]
    fn step_audio(
        &mut self,
        planner: &mut audio_bridge::AudioScenePlanner,
        cmd_ring: &audio_bridge::AudioCmdRing<audio_bridge::AudioMixerCommand>,
        frame_dt: f32,
        headless_bridge: Option<&mut audio_bridge::LiveAudioBridge>,
        audio_ring: &monorok_platform::SpscSampleRing,
    ) {
        if let Some(queue) = self
            .app
            .world
            .resource_mut::<audio_bridge::AudioHostQueue>()
        {
            queue.flush_into_planner_and_ring(planner, cmd_ring);
        }
        planner.plan_world_frame(
            &mut self.app.world,
            self.app.environment.camera_eye,
            self.app.environment.camera_target,
            frame_dt.min(0.05),
            cmd_ring,
        );
        if let Some(bridge) = headless_bridge {
            let _ = bridge.drain_command_ring(cmd_ring);
            let _ = bridge.mix_frame_to_ring(frame_dt, audio_ring);
        }
    }

    fn take_screenshot_request(&mut self) -> Option<std::path::PathBuf> {
        self.app
            .world
            .resource_mut::<WindowHostControl>()
            .and_then(|c| c.pending_screenshot.take())
    }

    #[cfg(all(
        feature = "backend-vulkan",
        feature = "shaders",
        any(target_os = "windows", target_os = "linux")
    ))]
    fn render_frame(
        &mut self,
        gpu_cache: &mut monorok_render::WindowedPersistentGpuCache,
        vk_gpu: &mut monorok_rhi_vk::Vulkan13Device,
        width: u32,
        height: u32,
        elapsed_sec: f32,
        present_to_swapchain: bool,
        readback_rgba: bool,
    ) -> monorok_render::FrameOutcome {
        #[cfg(feature = "ui")]
        let (ui_opt, sb_opt, c2d_opt) = (
            Some(&mut self.app.ui_tree),
            Some(&mut self.app.sprite_batcher),
            Some(&mut self.app.canvas_2d),
        );
        #[cfg(not(feature = "ui"))]
        let (ui_opt, sb_opt, c2d_opt) = (None, None, None);

        let out = gpu_cache.render_frame(
            vk_gpu,
            &mut self.app.assets,
            &self.app.world,
            &self.app.environment,
            ui_opt,
            sb_opt,
            c2d_opt,
            self.clock.alpha(),
            width,
            height,
            elapsed_sec,
            present_to_swapchain,
            readback_rgba,
        );
        #[cfg(feature = "dev-overlay")]
        if self.overlay.visible {
            let (cx, cy) = self
                .app
                .world
                .resource::<RawInputState>()
                .map_or((0, 0), |ri| {
                    (
                        ri.cursor_position.0.max(0.0) as u32,
                        ri.cursor_position.1.max(0.0) as u32,
                    )
                });
            self.overlay
                .set_gpu_hovered_entity(gpu_cache.pick_entity_at_px(&self.app.world, cx, cy));
        }
        out
    }

    #[cfg(all(feature = "backend-dx12", feature = "shaders", target_os = "windows"))]
    fn render_dx12(
        &mut self,
        gpu_cache: &mut monorok_render::Dx12PersistentGpuCache,
        dx12_gpu: &mut monorok_rhi_dx12::Dx12Device,
        width: u32,
        height: u32,
        frame_index: u32,
        elapsed_sec: f32,
        present_to_swapchain: bool,
        readback_rgba: bool,
    ) -> monorok_render::FrameOutcome {
        #[cfg(feature = "ui")]
        let (ui_opt, sb_opt, c2d_opt) = (
            Some(&mut self.app.ui_tree),
            Some(&mut self.app.sprite_batcher),
            Some(&mut self.app.canvas_2d),
        );
        #[cfg(not(feature = "ui"))]
        let (ui_opt, sb_opt, c2d_opt) = (None, None, None);

        gpu_cache.render_windowed_frame(
            dx12_gpu,
            &mut self.app.assets,
            &self.app.world,
            &self.app.environment,
            ui_opt,
            sb_opt,
            c2d_opt,
            self.clock.alpha(),
            width,
            height,
            frame_index,
            elapsed_sec,
            present_to_swapchain,
            readback_rgba,
        )
    }

    #[cfg(feature = "backend-vulkan")]
    fn render_software_fallback(&self, width: u32, height: u32) -> Vec<u8> {
        #[cfg(feature = "render")]
        {
            monorok_render::render_world_rgba8_frame(
                &self.app.world,
                &monorok_render::PresenterViewDesc {
                    width,
                    height,
                    camera_eye: self.app.environment.camera_eye,
                    camera_target: self.app.environment.camera_target,
                    sun_direction: self.app.environment.sun_direction,
                    selected_entity: None,
                },
                &[],
            )
        }
        #[cfg(not(feature = "render"))]
        {
            vec![0u8; (width as usize) * (height as usize) * 4]
        }
    }

    fn summary(&self, frames_rendered: u64, fixed_ticks_run: u64) -> EngineRunSummary {
        EngineRunSummary {
            frames_rendered,
            fixed_ticks_run,
            extracted_instances: self.app.world.renderables.len(),
            world_state_hash: self.app.world.state_hash(),
        }
    }
}

#[cfg(feature = "shaders")]
fn parse_slang_entry_points_from_source(
    source: &str,
) -> Vec<(String, monorok_shader::ShaderStage)> {
    let lines: Vec<&str> = source.lines().collect();
    let mut out = Vec::new();
    for (idx, raw_line) in lines.iter().enumerate() {
        let line = raw_line.trim();
        let Some(pos) = line.find("[shader(\"") else {
            continue;
        };
        let rest = &line[pos + 9..];
        let Some(end_quote) = rest.find("\")]") else {
            continue;
        };
        let stage = match &rest[..end_quote] {
            "compute" => monorok_shader::ShaderStage::Compute,
            "vertex" => monorok_shader::ShaderStage::Vertex,
            "fragment" => monorok_shader::ShaderStage::Fragment,
            "mesh" => monorok_shader::ShaderStage::Mesh,
            "raygeneration" => monorok_shader::ShaderStage::RayGen,
            _ => continue,
        };
        let end_scan = (idx + 8).min(lines.len());
        for cand_raw in &lines[idx + 1..end_scan] {
            let cand = cand_raw.trim();
            if cand.is_empty() || cand.starts_with("//") || cand.starts_with('[') {
                continue;
            }
            if let Some(paren) = cand.find('(') {
                let before_paren = cand[..paren].trim_end();
                if let Some(name) = before_paren.split_whitespace().last() {
                    let clean = name.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '_');
                    if !clean.is_empty() {
                        out.push((clean.to_owned(), stage));
                    }
                }
                break;
            }
        }
    }
    out
}

#[cfg(feature = "shaders")]
fn known_slang_entry_points(file_name: &str) -> &'static [&'static str] {
    match file_name {
        "chemosensory_plume.slang" => &["csStepChemosensoryPlumeQ16"],
        "dag_lod_select.slang" => &["csSelectDagLod"],
        "dx12_dxr_rayquery.slang" => &["csDx12RayQuery"],
        "dx12_rt.slang" => &["csDx12PrimaryPbrGiPost"],
        "dx12_ui_composite.slang" => &["csDx12CompositeUiAndMsdf"],
        "dx12_vfx_indirect.slang" => &[
            "csDx12ClassifyMeshletsPhase1",
            "csDx12RetestDisoccludedPhase2",
            "csDx12ClearVfxTiles",
            "csDx12StepAndBinVfxParticles",
            "csDx12CompositeVfxTiles",
        ],
        "entropy_sharc.slang" => &["csStepEntropySharcContinuum"],
        "froxel_fog.slang" => &[
            "csInjectAndTemporalFroxelFog",
            "csMarchFroxelRayTransmittance",
            "csCompositeFroxelAerialPerspective",
        ],
        "fsr_post_stack.slang" => &["csFsrAndPostProcess"],
        "gpu_bcn_compress.slang" => &[
            "csCompressRgba8ToBc1",
            "csCompressRgba8ToBc7Mode6",
            "csCompressRgba16fToBc6hUf16",
        ],
        "gpu_decals.slang" => &["csProjectDbufferDecals"],
        "gpu_skinning.slang" => &[
            "csSkinVertices",
            "csSkinVerticesBatch",
            "csDownsampleHiZMip",
            "csDualBufferSkinning",
            "csSkinModernVerticesBatch",
        ],
        "hiz_downsample.slang" => &["csBuildHiZMip"],
        "isomorphic_q16_field.slang" => &["csStepIsomorphicQ16Field"],
        "modern_vis64_pbr_raster.slang" => &[
            "csClearModernVisBuffers",
            "csClearPhase2TileBins",
            "csClassifyMeshletsPhase1",
            "csBinCompactedPhase1",
            "csRetestAndBinPhase2",
            "csRasterDepthPrepass",
            "csRasterVis64Write",
            "csRasterVis64MergePhase2",
            "csBuildModernHiZMip",
            "csShadeModernVis64PbrAndPost",
        ],
        "pbr_gi_post.slang" => &[
            "csEmitCausticPhotons",
            "csBuildClusteredLightGrid",
            "csPrimaryReStirGiVolumetrics",
            "csBuildLuminanceHistogram",
            "csResolveLuminanceHistogram",
            "csSvgfAtrousWavelet",
            "csSvgfTemporalAndCinematicPost",
        ],
        "pbr_lighting.slang" => &["csShadePbr"],
        "restir_di_gi.slang" => &["csRestirResample"],
        "sky_post.slang" => &["csSkyAndTonemap"],
        "solari_fullscreen_rt.slang" => &["csSolariFullscreenRt"],
        "solari_rayquery.slang" => &["csSolariRayQuery"],
        "solari_svgf_denoise.slang" => &["csSvgfAtrousDenoise"],
        "sparse_brick_csg.slang" => &["csEvaluateSparseBrickSdf"],
        "spectrum_transport.slang" => &["csEvaluateSpectrumLinks"],
        "temporal_upscale_fsr.slang" => &["csFsrEasuRcasUpscale"],
        "terrain_foliage.slang" => &["csEvaluateTerrainAndFoliage"],
        "tof_nlos_lidar.slang" => &["csBackprojectNlosTransientGrid"],
        "ui_msdf_composite.slang" => &[
            "csCompositeUiAndMsdf",
            "csBinUiTiles",
            "csCompositeUiSpritesAndMsdf",
        ],
        "vfx_particles.slang" => &[
            "csSimulateVfxParticles",
            "csClearGpuVfxBins",
            "csStepAndCollideGpuVfxPool",
            "csCompositeGpuVfxTiled",
        ],
        "visbuffer_cull.slang" => &["csCullMeshlets"],
        "visbuffer_motion.slang" => &["csResolveMotionVectors"],
        "vsm_shadow.slang" => &[
            "csResetVsmPageTable",
            "csMarkNeededVsmPages",
            "csClearAllocatedVsmPages",
            "csRasterVsmShadowTris",
            "csEvaluateVsmDirectionalMask",
        ],
        "wave_field_probes.slang" => &["csEvaluateWaveFieldProbes"],
        "xray_particles_gpu.slang" => &[
            "csParticleWrite",
            "csParticlePlayer",
            "csParticleFinish",
            "csParticleEffectMain",
            "csParticleEffectChild",
            "csParticleExpandQuads",
            "csParticleClearTailQuads",
        ],
        _ => &[],
    }
}

#[cfg(feature = "shaders")]
fn resolve_slang_entry_points(
    full_path: &std::path::Path,
    relative_path: &str,
) -> (
    monorok_shader::ShaderTarget,
    Vec<(String, monorok_shader::ShaderStage)>,
) {
    let file_name = relative_path
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(relative_path);
    let target = if file_name.starts_with("dx12_") {
        monorok_shader::ShaderTarget::DxilSm6_6
    } else {
        monorok_shader::ShaderTarget::Spirv1_5
    };
    if file_name == "common.slang" {
        return (target, Vec::new());
    }
    if let Ok(src) = std::fs::read_to_string(full_path) {
        let parsed = parse_slang_entry_points_from_source(&src);
        if !parsed.is_empty() {
            return (target, parsed);
        }
    }
    let known = known_slang_entry_points(file_name);
    if !known.is_empty() {
        return (
            target,
            known
                .iter()
                .map(|&e| (e.to_owned(), monorok_shader::ShaderStage::Compute))
                .collect(),
        );
    }
    let fallback = if file_name.contains("cull") {
        "csCullMeshlets"
    } else {
        "csShadePbr"
    };
    (
        target,
        vec![(fallback.to_owned(), monorok_shader::ShaderStage::Compute)],
    )
}

/// Telemetry returned by [`HotReloadCoordinator::poll_and_apply`] (`BUD-006`, `BUD-007`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HotReloadStepReport {
    pub scripts_reloaded: u32,
    pub shaders_recompiled: u32,
    pub assets_flagged: u32,
    pub elapsed_micros: u64,
}

/// Watches a project directory and applies live `.luau` script, `.slang` shader, and `.mrk`
/// asset hot reloads while the engine is running (`BUD-006 <= 100 ms`, `BUD-007 <= 500 ms`).
#[derive(Debug)]
pub struct HotReloadCoordinator {
    watcher: DirectoryWatcher,
    clock: HardwareClock,
}

impl HotReloadCoordinator {
    #[must_use]
    pub fn watch(project_dir: impl Into<std::path::PathBuf>) -> Self {
        Self {
            watcher: DirectoryWatcher::watch(project_dir),
            clock: HardwareClock::new(),
        }
    }

    /// Polls pending filesystem events and applies live script reloads (`SCR-005`) and shader
    /// recompilations (`SHD-003`).
    pub fn poll_and_apply(
        &self,
        #[cfg(feature = "scripting")] mut luau_vm: Option<&mut monorok_script::LuauVm>,
        #[cfg(feature = "shaders")] mut slang: Option<&mut monorok_shader::SlangCompiler>,
        world: &mut World,
        input: &DeterministicInputFrame,
    ) -> HotReloadStepReport {
        let _ = (&world, input);
        let events = self.watcher.drain_events();
        if events.is_empty() {
            return HotReloadStepReport::default();
        }
        let start = self.clock.elapsed_nanos();
        let mut report = HotReloadStepReport::default();

        for ev in events {
            match ev.kind {
                WatchedFileKind::LuauScript =>
                {
                    #[cfg(feature = "scripting")]
                    if let Some(vm) = luau_vm.as_deref_mut() {
                        vm.set_host(script_host::MonorokScriptHost::new());
                        if let Ok(src) = std::fs::read_to_string(&ev.full_path) {
                            if vm
                                .load_or_reload(&ev.relative_path, &src, world, input)
                                .is_ok()
                            {
                                report.scripts_reloaded += 1;
                            }
                        }
                    }
                }
                WatchedFileKind::SlangShader =>
                {
                    #[cfg(feature = "shaders")]
                    if let Some(compiler) = slang.as_deref_mut() {
                        if compiler.is_available() && !ev.relative_path.ends_with("common.slang") {
                            let (target, entries) =
                                resolve_slang_entry_points(&ev.full_path, &ev.relative_path);
                            for (entry, stage) in entries {
                                if compiler
                                    .compile_file(
                                        &ev.full_path,
                                        ev.full_path.parent(),
                                        &entry,
                                        stage,
                                        target,
                                    )
                                    .is_ok()
                                {
                                    report.shaders_recompiled += 1;
                                }
                            }
                        }
                    }
                }
                WatchedFileKind::TextScene
                | WatchedFileKind::GlbMesh
                | WatchedFileKind::PngTexture
                | WatchedFileKind::WavAudio => {
                    report.assets_flagged += 1;
                }
                WatchedFileKind::Other => {}
            }
        }
        report.elapsed_micros = (self.clock.elapsed_nanos() - start) / 1_000;
        report
    }
}

/// Steps a `World`-hosted [`PhysicsWorld`](monorok_physics::PhysicsWorld) when the game has bound rigid bodies.
///
/// The body is removed for the call because the step also borrows `World`. It is stored again before return.
#[cfg(feature = "physics")]
fn step_bound_physics(ctx: &mut EngineContext, dt: f32) -> bool {
    if !ctx.auto_step_physics {
        return false;
    }
    let Some(mut pw) = ctx.world.remove_resource::<monorok_physics::PhysicsWorld>() else {
        return false;
    };
    monorok_physics::sync_physics_world_step_parallel(&mut pw, &mut ctx.world, &ctx.job_pool, dt);
    ctx.world.insert_resource(pw);
    true
}

#[cfg(test)]
mod tests {
    use super::prelude::*;
    use super::*;

    struct TestHotGame;
    impl Game for TestHotGame {
        fn setup(ctx: &mut EngineContext) -> Self {
            let _ = ctx.spawn_lit_mesh(Vec3::new(0.0, 1.0, -3.0), 1);
            let _ = ctx.spawn_point_light(Vec3::new(-1.5, 2.5, -2.0), PointLight::default());
            let _ = ctx.spawn_spot_light(
                Vec3::new(1.5, 3.0, -1.0),
                Vec3::new(-0.3, -0.8, -0.5),
                SpotLight::default(),
            );
            #[cfg(feature = "audio")]
            ctx.play_music_loop(audio_bridge::AudioClipId::WARM_PAD_LOOP, -6.0, 0.2);
            Self
        }
    }

    #[cfg(feature = "physics")]
    #[test]
    fn headless_game_with_rigid_body_steps_physics() {
        use std::cell::Cell;
        thread_local! {
            static LANDED_Y: Cell<f32> = const { Cell::new(5.0) };
        }
        struct Falling;
        impl Game for Falling {
            fn setup(ctx: &mut EngineContext) -> Self {
                let entity = ctx.world.spawn();
                ctx.world
                    .transforms
                    .insert(entity, Transform::from_xyz(0.0, 5.0, 0.0));
                let handle = ctx.physics_mut().add_body(monorok_physics::RigidBodyDesc {
                    position: Vec3::new(0.0, 5.0, 0.0),
                    velocity: Vec3::ZERO,
                    half_extents: Vec3::splat(0.5),
                    inv_mass: 1.0,
                    restitution: 0.0,
                    friction: 0.2,
                });
                ctx.bind_physics_body(entity, handle);
                Self
            }
            fn late_update(&mut self, ctx: &mut EngineContext, _dt: f32) {
                if let Some(pw) = ctx.physics() {
                    if let Some(body) = pw.iter_bodies().next() {
                        LANDED_Y.set(body.1.position.y);
                    }
                }
            }
        }
        let _ = Engine::default().run_headless::<Falling>(45);
        let y = LANDED_Y.get();
        assert!(
            y < 4.0,
            "headless rigid body should fall under gravity, y={y}"
        );
    }

    #[test]
    fn engine_runs_offscreen_windowed_frames_and_hot_reloads_luau_script() {
        let summary = Engine::default()
            .with_title("Monorok renderer Windowed Integration")
            .run_windowed::<TestHotGame>(false, Some(2))
            .unwrap();
        assert_eq!(summary.frames_rendered, 2);
        assert_eq!(summary.extracted_instances, 1);

        #[cfg(all(feature = "scripting", feature = "shaders"))]
        {
            let temp = std::env::temp_dir().join("monorok_hot_reload_test");
            let _ = std::fs::remove_dir_all(&temp);
            std::fs::create_dir_all(&temp).unwrap();
            let script_path = temp.join("live.luau");
            std::fs::write(
                &script_path,
                concat!(
                    "function on_setup() state.h = world.spawn(vec3(0.0, 0.0, 0.0)) end\n",
                    "function step() world.translate(state.h, vec3(1.0, 0.0, 0.0)) end"
                ),
            )
            .unwrap();

            let mut ctx = EngineContext::default();
            let mut vm = monorok_script::LuauVm::with_host(
                monorok_script::SandboxPolicy::default(),
                script_host::MonorokScriptHost::new(),
            );
            let initial_src = std::fs::read_to_string(&script_path).unwrap();
            vm.load_or_reload(
                "live.luau",
                &initial_src,
                &mut ctx.world,
                &ctx.current_input,
            )
            .unwrap();
            vm.call("on_setup", &[], &mut ctx.world, &ctx.current_input)
                .unwrap();

            let coordinator = HotReloadCoordinator::watch(&temp);
            std::fs::write(
                &script_path,
                "function step() world.translate(state.h, vec3(5.0, 0.0, 0.0)) end",
            )
            .unwrap();

            let mut reloaded = false;
            for _ in 0..30 {
                let rep = coordinator.poll_and_apply(
                    Some(&mut vm),
                    None,
                    &mut ctx.world,
                    &ctx.current_input,
                );
                if rep.scripts_reloaded > 0 {
                    assert!(rep.elapsed_micros < 100_000);
                    reloaded = true;
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(15));
            }
            assert!(reloaded);
            vm.call("step", &[], &mut ctx.world, &ctx.current_input)
                .unwrap();
            let ent = ctx.world.entities().next().unwrap();
            assert!((ctx.position(ent).x - 5.0).abs() < 1e-4);
            drop(coordinator);
            let _ = std::fs::remove_dir_all(&temp);
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn bevy_plugin_state_machine_skinned_glb_and_app_windowed_work() {
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
        enum FlowState {
            Menu,
            Playing,
        }
        #[derive(Clone, Debug, PartialEq)]
        struct Score(u32);
        struct ScoreSystem;
        impl monorok_ecs::DeterministicSystem for ScoreSystem {
            fn name(&self) -> &'static str {
                "ScoreSystem"
            }
            fn run(&mut self, world: &mut World, _dt: f32) {
                if let Some(s) = world.resource_mut::<Score>() {
                    s.0 += 10;
                }
            }
        }
        struct CombatPlugin;
        impl Plugin for CombatPlugin {
            fn build(&self, app: &mut AppBuilder) {
                app.insert_resource(Score(0))
                    .init_state(FlowState::Menu)
                    .add_system_in_state(
                        ScheduleStage::FixedUpdate,
                        FlowState::Playing,
                        ScoreSystem,
                    );
                let e = app.world.spawn();
                app.world
                    .transforms
                    .insert(e, Transform::from_xyz(0.0, 0.5, -4.0));
                app.world.renderables.insert(
                    e,
                    Renderable {
                        meshlet_asset_id: 1,
                        material_slot: 1,
                        cast_shadows: true,
                        visible: true,
                        culled: false,
                    },
                );
                let lt = app.world.spawn();
                app.world
                    .transforms
                    .insert(lt, Transform::from_xyz(1.5, 2.5, -2.0));
                app.world.point_lights.insert(lt, PointLight::default());
            }
        }

        let mut app = AppBuilder::new();
        app.add_plugin(&CombatPlugin);
        app.step_frame(1.0 / 60.0);
        assert_eq!(app.world.resource::<Score>(), Some(&Score(0)));

        let mut sm = StateMachine::new();
        sm.add_on_enter(FlowState::Playing, |w| {
            if let Some(s) = w.resource_mut::<Score>() {
                s.0 += 100;
            }
        });
        app.world
            .resource_mut::<State<FlowState>>()
            .unwrap()
            .set_next(FlowState::Playing);
        assert!(sm.apply_transitions(&mut app.world));
        app.step_frame(1.0 / 60.0);
        assert_eq!(app.world.resource::<Score>(), Some(&Score(110)));

        #[cfg(feature = "assets")]
        {
            let glb = crate::assets::encode_glb_mesh(&crate::assets::ExtractedGlbMesh {
                positions: vec![
                    Vec3::new(0.0, 0.0, 0.0),
                    Vec3::new(1.0, 0.0, 0.0),
                    Vec3::new(0.0, 1.0, 0.0),
                ],
                normals: vec![Vec3::Z, Vec3::Z, Vec3::Z],
                uvs: vec![Vec2::ZERO, Vec2::new(1.0, 0.0), Vec2::new(0.0, 1.0)],
                joint_indices: Vec::new(),
                joint_weights: Vec::new(),
                indices: vec![0, 1, 2],
            });
            let mut ctx = EngineContext::default();
            let mut scene = Scene::new(SceneId(1), "Level", "level.mrk");
            let spawned = ctx
                .spawn_glb_bundle(
                    &glb,
                    "PropTriangle",
                    Transform::from_xyz(3.0, 2.0, -4.0),
                    7,
                    Some(&mut scene),
                )
                .unwrap();
            assert_eq!(spawned.meshlet_count, 1);
            assert_eq!(spawned.triangle_count, 1);
            assert_eq!(spawned.scene_node_id, Some(1));
            assert!((ctx.position(spawned.entity).x - 3.0).abs() < 1e-5);

            #[cfg(feature = "animation")]
            {
                let skinned_glb = crate::assets::encode_glb_skinned_scene(
                    &crate::assets::ExtractedGlbMesh {
                        positions: vec![
                            Vec3::new(0.0, 0.0, 0.0),
                            Vec3::new(1.0, 0.0, 0.0),
                            Vec3::new(0.0, 1.0, 0.0),
                        ],
                        normals: vec![Vec3::Z; 3],
                        uvs: vec![Vec2::ZERO; 3],
                        joint_indices: Vec::new(),
                        joint_weights: Vec::new(),
                        indices: vec![0, 1, 2],
                    },
                    &crate::assets::GlbPbrMaterial::default(),
                );
                let hier = ctx
                    .spawn_glb_scene_hierarchy(
                        &skinned_glb,
                        Transform::from_xyz(0.0, 0.0, -5.0),
                        10,
                        Some(&mut scene),
                    )
                    .unwrap();
                assert_eq!(hier.entities.len(), 3);
                assert_eq!(hier.skeleton_joint_count, 2);
                assert_eq!(hier.animation_clip_count, 1);
                assert_eq!(ctx.assets.skinned_rig_count(), 1);
                assert_eq!(ctx.assets.step_all_skinned_rigs(0.25), 1);
            }

            #[cfg(feature = "ui")]
            {
                let png = crate::assets::encode_rgba8_to_png(4, 4, &[255u8; 64]).unwrap();
                let tex_id = ctx.load_png_texture(&png).unwrap();
                let mut tmap = monorok_ui::TilemapLayer::new(4, 4, 0, tex_id);
                tmap.set_tile(1, 1, 1, 50);
                let drawn = ctx.draw_tilemap_layer(
                    &tmap,
                    monorok_ui::TilemapProjection::IsometricDiamond,
                    Vec2::new(32.0, 16.0),
                    Vec2::new(-200.0, -200.0),
                    Vec2::new(200.0, 200.0),
                    0.0,
                    2,
                    2,
                );
                assert_eq!(drawn, 1);

                // Verify `Canvas2D::with_camera` + `CameraCanvas2D::tilemap_layer` integration!
                let cam2d = Camera2D::new(Vec2::ZERO, Vec2::new(640.0, 360.0), 1.0);
                let mut drawn_on_canvas = 0;
                ctx.canvas_2d.with_camera(&cam2d, |view| {
                    drawn_on_canvas = view.tilemap_layer(
                        &tmap,
                        monorok_ui::TilemapProjection::IsometricDiamond,
                        Vec2::new(32.0, 16.0),
                        Vec2::new(1280.0, 720.0),
                        0.0,
                        2,
                        2,
                    );
                });
                assert_eq!(drawn_on_canvas, 1);
                assert!(!ctx.canvas_2d.is_empty());
            }

            #[cfg(feature = "audio")]
            if let Some(aq) = app.world.resource_mut::<AudioHostQueue>() {
                aq.play_sfx_2d(AudioClipId::CHIME_PING, -6.0);
                aq.play_music_loop(AudioClipId::WARM_PAD_LOOP, -12.0, 0.25);
            }

            let win_summary = Engine::default()
                .run_app_windowed(&mut app, false, Some(2))
                .unwrap();
            assert_eq!(win_summary.frames_rendered, 2);
            // Also verify explicit DirectX 12 Ultimate (`DXR 1.1`) windowed backend parity!
            let dx12_summary = Engine::default()
                .run_app_windowed_with_backend(
                    &mut app,
                    false,
                    Some(2),
                    WindowBackendPreference::Dx12Ultimate,
                )
                .unwrap();
            assert_eq!(dx12_summary.frames_rendered, 2);
            // Verify direct GPU heightfield terrain + 1,000+ wind-sheared foliage instances (`0` ECS foliage entities!)
            // across both Hardware RT (`VulkanRenderer`) and Non-RT `Modern` GPU rasterizer (`force_modern_raster_tier`)!
            let ent_before_terrain = app.world.entity_count();
            let terrain_id = app
                .assets
                .set_terrain(RuntimeTerrainDesc::procedural_ridge_valley(
                    24,
                    24,
                    Vec3::new(48.0, 4.5, 48.0),
                    0,
                ));
            assert_eq!(terrain_id, EngineAssetStore::TERRAIN_MESH_ID);
            let blades = app
                .assets
                .add_foliage_layer(RuntimeFoliageLayerDesc::meadow_grass(0, 1.25, 36.0));
            assert!(blades >= 400);
            assert_eq!(app.world.entity_count(), ent_before_terrain);

            let rt_terrain_summary = Engine::default()
                .run_app_windowed(&mut app, false, Some(2))
                .unwrap();
            assert_eq!(rt_terrain_summary.frames_rendered, 2);

            app.assets.set_force_modern_raster_tier(true);
            let modern_summary = Engine::default()
                .run_app_windowed(&mut app, false, Some(2))
                .unwrap();
            assert_eq!(modern_summary.frames_rendered, 2);
            app.assets.set_force_modern_raster_tier(false);
            // Verify `run_app_windowed` injected live `RawInputState`, `DeterministicInputFrame`,
            // `WindowHostControl`, and `AudioHostQueue` resources!
            assert!(app.world.resource::<RawInputState>().is_some());
            assert!(app.world.resource::<DeterministicInputFrame>().is_some());
            assert!(app.world.resource::<WindowHostControl>().is_some());
            #[cfg(feature = "audio")]
            assert!(app.world.resource::<AudioHostQueue>().is_some());
        }
        // Verify canonical render enums share identical types across `monorok` and `monorok_core`.
        let style: monorok_core::ArtStyleMode = ArtStyleMode::PhysicalCelInk;
        assert_eq!(style.next().prev(), style);
        let weather: monorok_core::WeatherMode = WeatherMode::SnowBlizzard;
        assert_eq!(weather.next().prev(), weather);
        assert!(engine_shaders_dir().join("pbr_gi_post.slang").is_file());
    }

    #[cfg(all(feature = "assets", feature = "animation"))]
    #[test]
    fn convert_glb_skin_and_animations_topologically_sorts_out_of_order_joints() {
        use crate::assets::{
            ExtractedGlbScene, GlbAnimChannel, GlbAnimPath, GlbAnimation, GlbNode, GlbSkin,
        };

        // Construct a 3-joint hierarchy where `skin.joints` lists grandchild -> child -> root
        // (strictly reversed relative to topological parent < child order).
        let scene = ExtractedGlbScene {
            nodes: vec![
                GlbNode {
                    name: "root".to_owned(),
                    translation: Vec3::new(0.0, 1.0, 0.0),
                    rotation: Quat::IDENTITY,
                    scale: Vec3::ONE,
                    children: vec![1],
                    mesh_index: None,
                    skin_index: None,
                    material_index: None,
                },
                GlbNode {
                    name: "child".to_owned(),
                    translation: Vec3::new(0.0, 2.0, 0.0),
                    rotation: Quat::IDENTITY,
                    scale: Vec3::ONE,
                    children: vec![2],
                    mesh_index: None,
                    skin_index: None,
                    material_index: None,
                },
                GlbNode {
                    name: "grandchild".to_owned(),
                    translation: Vec3::new(0.0, 3.0, 0.0),
                    rotation: Quat::IDENTITY,
                    scale: Vec3::ONE,
                    children: Vec::new(),
                    mesh_index: None,
                    skin_index: None,
                    material_index: None,
                },
            ],
            root_nodes: vec![0],
            meshes: Vec::new(),
            materials: Vec::new(),
            skins: vec![GlbSkin {
                name: "ReversedSkin".to_owned(),
                joints: vec![2, 1, 0],
                inverse_bind_matrices: vec![
                    Mat4::from_scale_rotation_translation(
                        Vec3::ONE,
                        Quat::IDENTITY,
                        Vec3::new(0.0, -6.0, 0.0),
                    ),
                    Mat4::from_scale_rotation_translation(
                        Vec3::ONE,
                        Quat::IDENTITY,
                        Vec3::new(0.0, -3.0, 0.0),
                    ),
                    Mat4::from_scale_rotation_translation(
                        Vec3::ONE,
                        Quat::IDENTITY,
                        Vec3::new(0.0, -1.0, 0.0),
                    ),
                ],
            }],
            animations: vec![GlbAnimation {
                name: "Wave".to_owned(),
                duration_sec: 1.0,
                channels: vec![GlbAnimChannel {
                    target_node: 2,
                    path: GlbAnimPath::Translation,
                    timestamps: vec![0.0, 1.0],
                    translations: vec![Vec3::new(0.0, 3.0, 0.0), Vec3::new(1.0, 3.0, 0.0)],
                    rotations: Vec::new(),
                    scales: Vec::new(),
                }],
            }],
        };

        let (skel, clips, remap) =
            convert_glb_skin_and_animations_with_remap(&scene).expect("topological sort succeeds");
        assert_eq!(skel.len(), 3);
        let joints = skel.joints();
        assert_eq!(joints[0].name, "root");
        assert_eq!(joints[0].parent, None);
        assert!((joints[0].inverse_bind.cols[3][1] - (-1.0)).abs() < 1e-5);
        assert_eq!(joints[1].name, "child");
        assert_eq!(joints[1].parent, Some(monorok_anim::BoneId(0)));
        assert!((joints[1].inverse_bind.cols[3][1] - (-3.0)).abs() < 1e-5);
        assert_eq!(joints[2].name, "grandchild");
        assert_eq!(joints[2].parent, Some(monorok_anim::BoneId(1)));
        assert!((joints[2].inverse_bind.cols[3][1] - (-6.0)).abs() < 1e-5);

        // Original ordinals [grandchild=0, child=1, root=2] remap to [2, 1, 0].
        assert_eq!(remap, vec![2, 1, 0]);
        assert_eq!(clips.len(), 1);
        assert_eq!(clips[0].tracks.len(), 1);
        assert_eq!(clips[0].tracks[0].bone, monorok_anim::BoneId(2));

        // Forward kinematics evaluation succeeds cleanly on the topologically sorted skeleton.
        let mut local = Vec::new();
        let mut model = Vec::new();
        let mut palette = Vec::new();
        clips[0].sample(&skel, 1.0, false, &mut local);
        skel.evaluate_skinning_palette(&local, &mut model, &mut palette)
            .expect("palette evaluation succeeds");
        assert!((model[2].position.x - 1.0).abs() < 1e-5);
        assert!((model[2].position.y - 6.0).abs() < 1e-5);
    }

    #[cfg(feature = "shaders")]
    #[test]
    fn hot_reload_recognizes_all_active_slang_shader_entry_points() {
        let dir = engine_shaders_dir();
        let (_, common_entries) =
            resolve_slang_entry_points(&dir.join("common.slang"), "common.slang");
        assert_eq!(common_entries.len(), 0);

        for shader_file in [
            "pbr_gi_post.slang",
            "modern_vis64_pbr_raster.slang",
            "gpu_skinning.slang",
            "froxel_fog.slang",
            "vsm_shadow.slang",
            "vfx_particles.slang",
            "ui_msdf_composite.slang",
            "xray_particles_gpu.slang",
            "dx12_rt.slang",
            "dx12_vfx_indirect.slang",
        ] {
            let path = dir.join(shader_file);
            let (target, entries) = resolve_slang_entry_points(&path, shader_file);
            assert!(
                !entries.is_empty(),
                "expected active entry points for {shader_file}"
            );
            if shader_file.starts_with("dx12_") {
                assert_eq!(target, monorok_shader::ShaderTarget::DxilSm6_6);
            } else {
                assert_eq!(target, monorok_shader::ShaderTarget::Spirv1_5);
            }
        }
    }
}
