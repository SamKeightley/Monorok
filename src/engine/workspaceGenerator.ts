export type CrateLayer = 'safe_core' | 'unsafe_hal' | 'tooling';

export interface MonorokCrate {
  name: string;
  layer: CrateLayer;
  safetyPolicy: '#![forbid(unsafe_code)]' | 'Audited Unsafe Boundary';
  estimatedLoc: number;
  unsafeLines: number;
  deps: string[];
  responsibility: string;
  invariantNote: string;
  sampleCode: string;
}

export interface WorkspaceConfig {
  backends: {
    dx12: boolean;
    vulkan: boolean;
    metal: boolean;
  };
  subsystems: {
    joltPhysics: boolean;
    spatialAudio: boolean;
    deterministicReplay: boolean;
    editorTools: boolean;
  };
  gameCrates: string[];
}

export const MONOROK_CRATES: MonorokCrate[] = [
  {
    name: 'monorok-math',
    layer: 'safe_core',
    safetyPolicy: '#![forbid(unsafe_code)]',
    estimatedLoc: 2400,
    unsafeLines: 0,
    deps: [],
    responsibility:
      'Zero-dependency SIMD-aligned linear algebra (Vec2/3/4, Quat, Mat4), Reverse-Z projections, Fix32 Q16.16 fixed-point, WorldPos64, and CameraRig2D/3D.',
    invariantNote: '100% Safe Rust leaf crate with zero external or internal crate dependencies.',
    sampleCode: `#![forbid(unsafe_code)]

pub struct Transform {
    pub translation: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
}`,
  },
  {
    name: 'monorok-core',
    layer: 'safe_core',
    safetyPolicy: '#![forbid(unsafe_code)]',
    estimatedLoc: 6400,
    unsafeLines: 0,
    deps: ['monorok-math'],
    responsibility:
      'Deterministic fixed-step clock, generational arena handles, work-stealing job graph, frame bump arena, and FNV-1a state hashing.',
    invariantNote: '100% Safe Rust. Zero external runtime dependencies.',
    sampleCode: `#![forbid(unsafe_code)]

pub struct GenerationIndex {
    pub slot: u32,
    pub generation: u32,
}

pub struct FixedClock {
    pub tick: u64,
    pub fixed_dt_ns: u64,
}`,
  },
  {
    name: 'monorok-sim',
    layer: 'safe_core',
    safetyPolicy: '#![forbid(unsafe_code)]',
    estimatedLoc: 4200,
    unsafeLines: 0,
    deps: ['monorok-math', 'monorok-core', 'monorok-rhi'],
    responsibility:
      'Domain simulators split out of monorok-core: aerocapture, cavitation, hull blowdown, photon sails, radiators, and the other deterministic physical subsystems.',
    invariantNote: '100% Safe Rust. Handles, jobs, and the profiler stay in monorok-core.',
    sampleCode: `#![forbid(unsafe_code)]

pub struct PhotonSail {
    pub sail_area_m2: f32,
}`,
  },
  {
    name: 'monorok-2d',
    layer: 'safe_core',
    safetyPolicy: '#![forbid(unsafe_code)]',
    estimatedLoc: 2100,
    unsafeLines: 0,
    deps: ['monorok-math', 'monorok-core'],
    responsibility:
      'Pure 2D Canvas2D immediate-mode vector primitives, SDF/MSDF glyph & shape batching, Tilemap2D (orthogonal & isometric), and zero-alloc RGBA8 raster encoding.',
    invariantNote: '100% Safe Rust. Zero-allocation scratch-reused Canvas2D command encoder.',
    sampleCode: `#![forbid(unsafe_code)]

pub struct Canvas2D {
    pub clear_color: Color2D,
    pub camera: Option<CameraRig2D>,
}`,
  },
  {
    name: 'monorok-codecs',
    layer: 'tooling',
    safetyPolicy: '#![forbid(unsafe_code)]',
    estimatedLoc: 4800,
    unsafeLines: 0,
    deps: ['monorok-math', 'monorok-core', 'monorok-assets'],
    responsibility:
      'Clean-room PNG, glTF 2.0 / GLB (meshes, PBR materials, skins, animations), Wavefront OBJ, and RIFF PCM WAV importers & exporters.',
    invariantNote: '100% Safe Rust clean-room parsers rejecting malformed buffers without panics.',
    sampleCode: `#![forbid(unsafe_code)]

pub fn parse_glb(bytes: &[u8]) -> Result<GltfDocument, String> { /* ... */ }`,
  },
  {
    name: 'monorok-ecs',
    layer: 'safe_core',
    safetyPolicy: '#![forbid(unsafe_code)]',
    estimatedLoc: 8900,
    unsafeLines: 0,
    deps: ['monorok-core'],
    responsibility:
      'Archetype-based Entity Component System with deterministic iteration order, Transform/Renderable/PhysicsBody storage, and fixed-step schedules.',
    invariantNote: 'Compile-time borrow checker enforces disjoint system queries without unsafe pointer aliasing.',
    sampleCode: `#![forbid(unsafe_code)]

pub trait System: Send + Sync + 'static {
    fn run(&mut self, world: &mut WorldView<'_>, tick: u64);
}

pub struct DeterministicSchedule {
    stages: Vec<Vec<Box<dyn System>>>,
}`,
  },
  {
    name: 'monorok-scene',
    layer: 'safe_core',
    safetyPolicy: '#![forbid(unsafe_code)]',
    estimatedLoc: 5400,
    unsafeLines: 0,
    deps: ['monorok-core', 'monorok-ecs'],
    responsibility:
      'Scene lifecycle manager (load, unload, switch levels) and deterministic parent-child object hierarchies with local-to-world transform propagation.',
    invariantNote: 'Generational arena hierarchy prevents dangling parent pointers and rejects cyclic reparenting at runtime.',
    sampleCode: `#![forbid(unsafe_code)]

pub struct SceneNode {
    pub entity: Entity,
    pub parent: Option<NodeHandle>,
    pub children: Vec<NodeHandle>,
}`,
  },
  {
    name: 'monorok-input',
    layer: 'safe_core',
    safetyPolicy: '#![forbid(unsafe_code)]',
    estimatedLoc: 3800,
    unsafeLines: 0,
    deps: ['monorok-core'],
    responsibility:
      'Unified input abstraction over keyboard, mouse, and gamepads with remappable action bindings and deterministic fixed-point deadzone quantization.',
    invariantNote: 'Platform HALs feed normalized events; gameplay reads only deterministic ActionState snapshots.',
    sampleCode: `#![forbid(unsafe_code)]

pub struct ActionMap {
    bindings: BTreeMap<ActionId, Vec<InputBinding>>,
    deadzone: f32,
}`,
  },
  {
    name: 'monorok-physics',
    layer: 'safe_core',
    safetyPolicy: '#![forbid(unsafe_code)]',
    estimatedLoc: 24600,
    unsafeLines: 0,
    deps: ['monorok-core'],
    responsibility:
      'Clean-room Safe Rust port of Jolt Physics: dual-tree broadphase, island builder, sequential impulse solver, and bit-exact deterministic replays.',
    invariantNote: 'Replaces C++ raw pointers with typed arena indices and explicit SIMD intrinsics via portable safe wrappers.',
    sampleCode: `#![forbid(unsafe_code)]

pub struct PhysicsStepResult {
    pub active_islands: u32,
    pub contact_manifolds: u32,
    pub state_hash_fnv64: u64,
}

impl PhysicsWorld {
    pub fn step_deterministic(&mut self, dt_sec: f32) -> PhysicsStepResult {
        self.rebuild_broadphase();
        self.solve_islands_deterministic(dt_sec)
    }
}`,
  },
  {
    name: 'monorok-audio',
    layer: 'safe_core',
    safetyPolicy: '#![forbid(unsafe_code)]',
    estimatedLoc: 11200,
    unsafeLines: 0,
    deps: ['monorok-core'],
    responsibility:
      'In-house spatial audio engine replacing FMOD and Wwise: lock-free DSP graph, binaural HRTF, geometry occlusion, and Hadamard FDN reverb.',
    invariantNote: 'Audio render thread performs zero heap allocations; command ring buffer communicates safely via atomics.',
    sampleCode: `#![forbid(unsafe_code)]

pub trait DspNode: Send {
    fn process_block(&mut self, stereo_in: &[f32], stereo_out: &mut [f32]);
}

pub struct OcclusionFilter {
    pub cutoff_hz: f32,
    biquad_state: [f32; 4],
}`,
  },
  {
    name: 'monorok-render',
    layer: 'safe_core',
    safetyPolicy: '#![forbid(unsafe_code)]',
    estimatedLoc: 28400,
    unsafeLines: 0,
    deps: ['monorok-core', 'monorok-ecs', 'monorok-rhi'],
    responsibility:
      'renderer high-level renderer: frame-graph compiler, meshlet visibility buffer, virtual shadow maps, RTGI scheduler, and AgX filmic post stack.',
    invariantNote: 'All resource lifetimes, barrier transitions, and bindless slots are validated in Safe Rust before encoding.',
    sampleCode: `#![forbid(unsafe_code)]

pub struct FrameGraph {
    passes: Vec<RenderPassNode>,
    transient_resources: Vec<ResourceDesc>,
}

impl FrameGraph {
    pub fn compile_barriers(&self) -> Vec<BarrierBatch> {
        // Static hazard analysis across Graphics
        // and Async Compute queues
        analyze_hazards(&self.passes)
    }
}`,
  },
  {
    name: 'monorok-rhi',
    layer: 'safe_core',
    safetyPolicy: '#![forbid(unsafe_code)]',
    estimatedLoc: 5100,
    unsafeLines: 0,
    deps: ['monorok-core'],
    responsibility:
      'Thin, backend-agnostic hardware abstraction traits defining devices, command encoders, bindless descriptor heaps, and swapchains.',
    invariantNote: 'Pure safe trait surface. Backends implement these traits behind feature flags.',
    sampleCode: `#![forbid(unsafe_code)]

pub trait GraphicsDevice: Send + Sync {
    type Encoder: CommandEncoder;
    fn create_buffer(&self, desc: &BufferDesc) -> Result<BufferHandle, RhiError>;
    fn submit_frame(&self, frame: RecordedFrame<Self::Encoder>);
}`,
  },
  {
    name: 'monorok-rhi-dx12',
    layer: 'unsafe_hal',
    safetyPolicy: 'Audited Unsafe Boundary',
    estimatedLoc: 4800,
    unsafeLines: 940,
    deps: ['monorok-rhi'],
    responsibility:
      'DirectX 12 native backend for Windows: Enhanced Barriers, Shader Model 6.8 mesh shaders, DXR 1.1 inline raytracing, and DXGI swapchains.',
    invariantNote: 'Every unsafe block carries a // SAFETY: proof verified against monorok-rhi frame-graph invariants.',
    sampleCode: `// Audited HAL crate: unsafe strictly confined to COM FFI calls
#![deny(unsafe_op_in_unsafe_fn)]

pub(crate) fn submit_dx12_lists(queue: &ID3D12CommandQueue, lists: &[Option<ID3D12CommandList>]) {
    // SAFETY: All command lists were closed by FrameGraph::finish()
    // and descriptor heaps remain alive until fence completion.
    unsafe { queue.ExecuteCommandLists(lists); }
}`,
  },
  {
    name: 'monorok-rhi-vk',
    layer: 'unsafe_hal',
    safetyPolicy: 'Audited Unsafe Boundary',
    estimatedLoc: 5400,
    unsafeLines: 1080,
    deps: ['monorok-rhi'],
    responsibility:
      'Vulkan 1.3 native backend for Windows and Linux via dynamic vulkan-1.dll / libvulkan FFI: synchronization2, Vis64 + Two-Phase Hi-Z, and VK_KHR_ray_query.',
    invariantNote: 'Zero external crates; dynamic function-pointer table with KHRONOS validation support.',
    sampleCode: `// Audited HAL crate: dynamic vulkan-1.dll FFI (zero external crates)
#![deny(unsafe_op_in_unsafe_fn)]

pub(crate) fn wait_timeline(vk: &VkDeviceFns, device: VkDevice, sem: VkSemaphore, val: u64) {
    // SAFETY: Device and timeline semaphore handles are owned by VulkanDevice.
    unsafe { (vk.wait_semaphores)(device, &wait_info, u64::MAX); }
}`,
  },
  {
    name: 'monorok-rhi-metal',
    layer: 'unsafe_hal',
    safetyPolicy: 'Audited Unsafe Boundary',
    estimatedLoc: 4100,
    unsafeLines: 790,
    deps: ['monorok-rhi'],
    responsibility:
      'Apple Metal 3 backend for macOS Apple Silicon via dynamic Metal.framework & libobjc FFI: unified memory heaps, MSL pipelines, and raytracing.',
    invariantNote: 'Zero external crates; Objective-C sel_registerName / objc_msgSend isolated behind safe handles.',
    sampleCode: `// Audited HAL crate: dynamic libobjc + Metal.framework FFI
#![deny(unsafe_op_in_unsafe_fn)]

pub(crate) fn commit_command_buffer(objc: &ObjcRuntime, cmd_buf: Id) {
    // SAFETY: cmd_buf is a valid MTLCommandBuffer with all encoders ended.
    unsafe { objc.msg_send_void(cmd_buf, objc.sel_commit); }
}`,
  },
  {
    name: 'monorok-platform',
    layer: 'unsafe_hal',
    safetyPolicy: 'Audited Unsafe Boundary',
    estimatedLoc: 2900,
    unsafeLines: 620,
    deps: ['monorok-core'],
    responsibility:
      'Minimal OS windowing, raw keyboard/mouse input, and low-latency OS audio output streams (WASAPI, PipeWire/ALSA, CoreAudio).',
    invariantNote: 'Zero SDL/GLFW bloat; thin audited FFI wrappers over Win32, Wayland/X11, and AppKit.',
    sampleCode: `// Audited HAL crate: direct OS audio callback bridge
#![deny(unsafe_op_in_unsafe_fn)]

pub struct AudioStreamConfig {
    pub sample_rate: u32,
    pub buffer_frames: u32,
}`,
  },
  {
    name: 'monorok-assets',
    layer: 'tooling',
    safetyPolicy: '#![forbid(unsafe_code)]',
    estimatedLoc: 5600,
    unsafeLines: 0,
    deps: ['monorok-core'],
    responsibility:
      'Offline meshlet clusterizer, virtual texture baker, shader cross-compiler driver (DXIL/SPIR-V/MSL), and deterministic asset packager.',
    invariantNote: 'Pure Safe Rust build pipeline producing deterministic content-addressed .mrk asset packs.',
    sampleCode: `#![forbid(unsafe_code)]

pub fn build_meshlets(positions: &[[f32; 3]], indices: &[u32]) -> Vec<MeshletCluster> {
    // Greedy spatial partitioning targeting 64 vertices / 124 triangles per meshlet
    clusterize_deterministic(positions, indices)
}`,
  },
  {
    name: 'monorok-replay',
    layer: 'tooling',
    safetyPolicy: '#![forbid(unsafe_code)]',
    estimatedLoc: 3200,
    unsafeLines: 0,
    deps: ['monorok-core', 'monorok-physics'],
    responsibility:
      'Bit-exact input recorder, frame-hash divergence detector, and automated CI regression harness for all games built on Monorok.',
    invariantNote: 'Verifies identical physics & gameplay FNV-1a hashes across Windows, Linux, and macOS.',
    sampleCode: `#![forbid(unsafe_code)]

pub fn assert_replay_parity(log: &InputLog, expected_digest: u64) -> Result<(), Divergence> {
    let actual = run_headless_simulation(log);
    if actual == expected_digest { Ok(()) } else { Err(Divergence { expected_digest, actual }) }
}`,
  },
  {
    name: 'monorok-shader',
    layer: 'safe_core',
    safetyPolicy: '#![forbid(unsafe_code)]',
    estimatedLoc: 3400,
    unsafeLines: 0,
    deps: ['monorok-core'],
    responsibility:
      'Slang SPIR-V/DXIL/MSL compiler driver, PCI-keyed persistent .mrkpso cache, #[repr(C)] layout verification, and PBR MaterialGraph codegen.',
    invariantNote: '100% Safe Rust. Enforces 16-byte CPU/GPU constant-buffer layout parity at compile time.',
    sampleCode: `#![forbid(unsafe_code)]

pub struct MaterialGraph {
    pub name: String,
    nodes: Vec<MaterialNode>,
}`,
  },
  {
    name: 'monorok-anim',
    layer: 'safe_core',
    safetyPolicy: '#![forbid(unsafe_code)]',
    estimatedLoc: 3900,
    unsafeLines: 0,
    deps: ['monorok-core', 'monorok-ecs'],
    responsibility:
      'Topological skeletons, 1D/2D blend spaces, BoneMask layering, inertialization, root-motion extraction, Two-Bone IK, damped Look-At, and dual-buffer skinning.',
    invariantNote: '100% Safe Rust. Outputs current & previous vertex positions for motion vectors and BLAS refits.',
    sampleCode: `#![forbid(unsafe_code)]

pub fn solve_two_bone_ik_positions(
    root: Vec3, upper: f32, lower: f32, target: Vec3, pole: Vec3,
) -> (Vec3, Vec3) { /* analytical law of cosines */ }`,
  },
  {
    name: 'monorok-ui',
    layer: 'safe_core',
    safetyPolicy: '#![forbid(unsafe_code)]',
    estimatedLoc: 4600,
    unsafeLines: 0,
    deps: ['monorok-core'],
    responsibility:
      'Instanced 2D SpriteBatcher, nine-slice panels, UAX #9 BiDi text shaping, pluralized StringTable, Flexbox UiTree, Daltonization LUTs, and closed captions.',
    invariantNote: '100% Safe Rust. Exports AccessKit-compatible semantic widget hierarchies.',
    sampleCode: `#![forbid(unsafe_code)]

pub struct UiTree {
    nodes: Vec<UiNode>,
    pub ui_scale: f32,
}`,
  },
  {
    name: 'monorok-script',
    layer: 'safe_core',
    safetyPolicy: '#![forbid(unsafe_code)]',
    estimatedLoc: 5800,
    unsafeLines: 0,
    deps: ['monorok-core', 'monorok-ecs', 'monorok-input'],
    responsibility:
      'Schema-driven .d.luau generator, embedded sandboxed Luau compiler & VM, state-preserving hot reload, and Debug Adapter Protocol (DAP) debugger.',
    invariantNote: '100% Safe Rust. Scripts hold only type-tagged RawHandles and obey strict instruction budgets.',
    sampleCode: `#![forbid(unsafe_code)]

pub struct LuauVm {
    pub sandbox: SandboxPolicy,
    state_vars: BTreeMap<String, LuauValue>,
}`,
  },
  {
    name: 'monorok',
    layer: 'safe_core',
    safetyPolicy: '#![forbid(unsafe_code)]',
    estimatedLoc: 2600,
    unsafeLines: 0,
    deps: ['monorok-core', 'monorok-ecs', 'monorok-render', 'monorok-platform'],
    responsibility:
      'Lifetime-free public engine facade (Game trait, Engine::run_windowed, HotReloadCoordinator, and monorok::prelude::*).',
    invariantNote: '100% Safe Rust. Every subsystem is feature-gated while lower layers remain accessible.',
    sampleCode: `#![forbid(unsafe_code)]

pub trait Game: Sized {
    fn setup(ctx: &mut EngineContext) -> Self;
    fn fixed_update(&mut self, ctx: &mut EngineContext, dt: f32) {}
}`,
  },
  {
    name: 'monorok-studio',
    layer: 'tooling',
    safetyPolicy: '#![forbid(unsafe_code)]',
    estimatedLoc: 4200,
    unsafeLines: 0,
    deps: ['monorok-core', 'monorok-ecs', 'monorok-scene', 'monorok-render', 'monorok-ui'],
    responsibility:
      'Visual 3D editor with fly/orbit Reverse-Z ray picking, Undo/Redo stack, reflection inspector, asset browser, and instant Play-in-Editor (PIE).',
    invariantNote: '100% Safe Rust built exclusively atop public monorok-* crates (TOOL-003..TOOL-005).',
    sampleCode: `#![forbid(unsafe_code)]

pub struct StudioEditor {
    pub camera: EditorViewportCamera,
    pub commands: EditorCommandStack,
}`,
  },
  {
    name: 'monorok-cli',
    layer: 'tooling',
    safetyPolicy: '#![forbid(unsafe_code)]',
    estimatedLoc: 2400,
    unsafeLines: 0,
    deps: ['monorok', 'monorok-assets', 'monorok-script'],
    responsibility:
      'Unified command-line tool: project scaffolder (new), incremental cooker (cook), LZ4 .mrkpak packager (package), verify-replay, and bench.',
    invariantNote: '100% Safe Rust developer workflow driver.',
    sampleCode: `#![forbid(unsafe_code)]

// monorok-cli new | run | cook | package | verify-replay | verify-schemas | bench`,
  },
  {
    name: 'monorok-city',
    layer: 'safe_core',
    safetyPolicy: '#![forbid(unsafe_code)]',
    estimatedLoc: 1800,
    unsafeLines: 0,
    deps: ['monorok-core', 'monorok-ai', 'monorok-ecs'],
    responsibility:
      'Open-world city: lane graph, ambient/bubble/promoted population, kinematic traffic that becomes dynamic on impact, district heat, and quickhack devices.',
    invariantNote: 'Ambient citizens are lane slots. Only the player bubble runs crowd avoidance.',
    sampleCode: `#![forbid(unsafe_code)]

pub struct OpenCity {
    pub heat: HeatDirector,
}`,
  },
  {
    name: 'monorok-ai',
    layer: 'safe_core',
    safetyPolicy: '#![forbid(unsafe_code)]',
    estimatedLoc: 3600,
    unsafeLines: 0,
    deps: ['monorok-core', 'monorok-ecs'],
    responsibility:
      'NavMesh A* pathfinding + funnel string-pulling, Behavior Trees, Utility AI scorers, GOAP planner, spatial blackboards, and RVO crowd steering.',
    invariantNote: '100% Safe Rust deterministic AI decision & navigation tick.',
    sampleCode: `#![forbid(unsafe_code)]

pub struct GoapPlanner {
    pub actions: Vec<GoapAction>,
}`,
  },
  {
    name: 'monorok-net',
    layer: 'safe_core',
    safetyPolicy: '#![forbid(unsafe_code)]',
    estimatedLoc: 3100,
    unsafeLines: 0,
    deps: ['monorok-core', 'monorok-replay'],
    responsibility:
      'Deterministic GGPO-style rollback netcode, UDP packet framing, state snapshot ring buffers, and quantized delta compression.',
    invariantNote: '100% Safe Rust rollback session verified bit-exact with monorok-replay.',
    sampleCode: `#![forbid(unsafe_code)]

pub struct RollbackSession<S: Clone> {
    pub max_prediction_frames: u32,
    snapshots: Vec<S>,
}`,
  },
  {
    name: 'monorok-examples',
    layer: 'tooling',
    safetyPolicy: '#![forbid(unsafe_code)]',
    estimatedLoc: 4400,
    unsafeLines: 0,
    deps: ['monorok', 'monorok-2d', 'monorok-codecs'],
    responsibility:
      '14 runnable 2D & 3D engine examples covering Canvas2D splines, procedural meshgen, PBR optics, terrain, spatial Doppler audio, and 6-DOF physics.',
    invariantNote: '100% Safe Rust runnable gallery verified in headless and windowed modes.',
    sampleCode: `#![forbid(unsafe_code)]

// cargo run -p monorok-examples --bin 12_collision_physics_3d`,
  },
  {
    name: 'game-bastion',
    layer: 'safe_core',
    safetyPolicy: '#![forbid(unsafe_code)]',
    estimatedLoc: 2200,
    unsafeLines: 0,
    deps: ['monorok', 'monorok-codecs', 'monorok-studio'],
    responsibility:
      'M0–M4 + v7.0 reference vertical slice exercising Studio PIE, Luau director, 6-DOF physics, spatial audio, MeshletLodDag, SVGF GI, and live Vulkan 1.3 + DX12 GPUs.',
    invariantNote: '100% Safe Rust gameplay binary (< 2.0 MiB release budget) verified bit-exact over 60 ticks.',
    sampleCode: `#![forbid(unsafe_code)]

pub fn run_bastion_vertical_slice(ticks: u64) -> BastionRunSummary { /* ... */ }`,
  },
];

export const DEFAULT_WORKSPACE_CONFIG: WorkspaceConfig = {
  backends: {
    dx12: true,
    vulkan: true,
    metal: true,
  },
  subsystems: {
    joltPhysics: true,
    spatialAudio: true,
    deterministicReplay: true,
    editorTools: false,
  },
  gameCrates: ['game-bastion', 'game-ashfall'],
};

export interface SafetyMetrics {
  totalCrates: number;
  safeCrates: number;
  halCrates: number;
  totalLoc: number;
  unsafeLines: number;
  safeCodePct: number;
}

export function computeSafetyMetrics(crates: MonorokCrate[] = MONOROK_CRATES): SafetyMetrics {
  const totalCrates = crates.length;
  const safeCrates = crates.filter((c) => c.safetyPolicy === '#![forbid(unsafe_code)]').length;
  const halCrates = totalCrates - safeCrates;
  const totalLoc = crates.reduce((sum, c) => sum + c.estimatedLoc, 0);
  const unsafeLines = crates.reduce((sum, c) => sum + c.unsafeLines, 0);
  const safeCodePct = totalLoc > 0 ? Number((((totalLoc - unsafeLines) / totalLoc) * 100).toFixed(1)) : 100;

  return {
    totalCrates,
    safeCrates,
    halCrates,
    totalLoc,
    unsafeLines,
    safeCodePct,
  };
}

export function validateCrateName(
  rawName: string,
  existingGames: string[],
): { valid: boolean; normalized: string; error: string | null } {
  const trimmed = rawName.trim();
  if (!trimmed) {
    return { valid: false, normalized: '', error: 'Enter a crate name such as game-solstice.' };
  }
  if (!/^[a-z][a-z0-9_-]{1,31}$/.test(trimmed)) {
    return {
      valid: false,
      normalized: trimmed,
      error: 'Use 2–32 lowercase letters, digits, hyphens, or underscores starting with a letter.',
    };
  }
  if (existingGames.includes(trimmed)) {
    return {
      valid: false,
      normalized: trimmed,
      error: `Crate "${trimmed}" is already in the workspace.`,
    };
  }
  return { valid: true, normalized: trimmed, error: null };
}

export function generateCargoWorkspaceToml(config: WorkspaceConfig): string {
  const engineMembers: string[] = [
    'crates/monorok-math',
    'crates/monorok-core',
    'crates/monorok-2d',
    'crates/monorok-codecs',
    'crates/monorok-ecs',
    'crates/monorok-scene',
    'crates/monorok-input',
    'crates/monorok-rhi',
    'crates/monorok-render',
    'crates/monorok-platform',
    'crates/monorok-assets',
  ];

  if (config.backends.dx12) engineMembers.push('crates/monorok-rhi-dx12');
  if (config.backends.vulkan) engineMembers.push('crates/monorok-rhi-vk');
  if (config.backends.metal) engineMembers.push('crates/monorok-rhi-metal');
  if (config.subsystems.joltPhysics) engineMembers.push('crates/monorok-physics');
  if (config.subsystems.spatialAudio) engineMembers.push('crates/monorok-audio');
  if (config.subsystems.deterministicReplay) engineMembers.push('crates/monorok-replay');
  if (config.subsystems.editorTools) engineMembers.push('crates/monorok-studio');

  const gameMembers = config.gameCrates.map((g) => `games/${g}`);
  const allMembers = [...engineMembers, ...gameMembers];

  const defaultFeatures: string[] = [];
  if (config.backends.dx12) defaultFeatures.push('"backend-dx12"');
  if (config.backends.vulkan) defaultFeatures.push('"backend-vulkan"');
  if (config.backends.metal) defaultFeatures.push('"backend-metal"');
  if (config.subsystems.joltPhysics) defaultFeatures.push('"physics"');
  if (config.subsystems.spatialAudio) defaultFeatures.push('"audio"');

  const membersBlock = allMembers.map((m) => `  "${m}",`).join('\n');

  return `# Monorok Engine Workspace Manifest (v0.20.0)
# Repository: https://github.com/OctoKeights/Monorok

[workspace]
resolver = "2"
members = [
${membersBlock}
]

[workspace.package]
version = "0.20.0"
edition = "2021"
rust-version = "1.85"
license = "MIT OR Apache-2.0"
repository = "https://github.com/OctoKeights/Monorok"

[workspace.lints.rust]
unsafe_code = "forbid"          # Overridden strictly in monorok-rhi-* & monorok-platform
unsafe_op_in_unsafe_fn = "deny"
missing_debug_implementations = "warn"

[workspace.dependencies]
monorok-math = { path = "crates/monorok-math" }
monorok-core = { path = "crates/monorok-core" }
monorok-2d = { path = "crates/monorok-2d" }
monorok-codecs = { path = "crates/monorok-codecs" }
monorok-ecs = { path = "crates/monorok-ecs" }
monorok-scene = { path = "crates/monorok-scene" }
monorok-input = { path = "crates/monorok-input" }
monorok-rhi = { path = "crates/monorok-rhi" }
monorok-render = { path = "crates/monorok-render" }${
    config.subsystems.joltPhysics
      ? '\nmonorok-physics = { path = "crates/monorok-physics" }'
      : ''
  }${
    config.subsystems.spatialAudio
      ? '\nmonorok-audio = { path = "crates/monorok-audio" }'
      : ''
  }${
    config.subsystems.deterministicReplay
      ? '\nmonorok-replay = { path = "crates/monorok-replay" }'
      : ''
  }

[profile.release]
lto = "thin"
codegen-units = 1
panic = "abort"

# Active Feature Set: [${defaultFeatures.join(', ')}]
`;
}
