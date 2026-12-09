export type GraphicsBackendId = 'dx12' | 'vulkan' | 'metal';
export type QualityPresetId = '1440p_ref' | '4k_aaaa' | '120hz_perf';
export type QueueKind = 'graphics' | 'async_compute';

export interface BackendMeta {
  id: GraphicsBackendId;
  label: string;
  platform: string;
  crateName: string;
  shaderTarget: string;
  bindlessModel: string;
  unsafeBlockCount: number;
  timingFactor: number;
  halSummary: string;
  halCode: string;
}

export interface QualityPreset {
  id: QualityPresetId;
  label: string;
  resolution: string;
  targetFps: number;
  frameBudgetMs: number;
  scaleFactor: number;
  rtBounces: string;
}

export interface FrameGraphPass {
  id: string;
  name: string;
  shortLabel: string;
  queue: QueueKind;
  baseMs: number;
  reads: string[];
  writes: string[];
  barrierTransition: string;
  description: string;
  nativeCalls: Record<GraphicsBackendId, string>;
}

export interface ComputedPass extends FrameGraphPass {
  durationMs: number;
  startMs: number;
  endMs: number;
}

export interface FrameGraphSummary {
  backend: BackendMeta;
  preset: QualityPreset;
  passes: ComputedPass[];
  totalGpuMs: number;
  serialSumMs: number;
  asyncOverlapSavedMs: number;
  budgetUtilizationPct: number;
  estimatedFps: number;
  withinBudget: boolean;
}

export const GRAPHICS_BACKENDS: Record<GraphicsBackendId, BackendMeta> = {
  dx12: {
    id: 'dx12',
    label: 'DirectX 12',
    platform: 'Windows 10 / 11 (x64)',
    crateName: 'monorok-rhi-dx12',
    shaderTarget: 'DXIL (SM 6.8)',
    bindlessModel: 'ResourceDescriptorHeap (Tier 3)',
    unsafeBlockCount: 142,
    timingFactor: 1.0,
    halSummary:
      'Direct command list submission with Enhanced Barriers, ExecuteIndirect meshlet dispatch, and zero-overhead descriptor heap indexing.',
    halCode: `// crates/monorok-rhi-dx12/src/encoder.rs
// Isolated unsafe HAL behind Safe RHI trait
impl rhi::MeshDispatchBackend for Dx12Encoder {
    fn dispatch_meshlets(&mut self, args: &MeshArgs) {
        debug_assert!(args.groups_x <= MAX_GROUPS);
        // SAFETY: Pipeline & root signature validated
        // by FrameGraph before pass entry.
        unsafe {
            self.cmd_list.DispatchMesh(
                args.groups_x,
                args.groups_y,
                args.groups_z,
            );
        }
    }
}`,
  },
  vulkan: {
    id: 'vulkan',
    label: 'Vulkan 1.3',
    platform: 'Windows / Linux Desktop',
    crateName: 'monorok-rhi-vk',
    shaderTarget: 'SPIR-V 1.6',
    bindlessModel: 'VK_EXT_descriptor_buffer',
    unsafeBlockCount: 158,
    timingFactor: 0.98,
    halSummary:
      'Dynamic rendering with synchronization2 timeline semaphores, descriptor buffers, and explicit dedicated async-compute queue families.',
    halCode: `// crates/monorok-rhi-vk/src/encoder.rs
// Isolated unsafe HAL behind Safe RHI trait
impl rhi::MeshDispatchBackend for VkEncoder {
    fn dispatch_meshlets(&mut self, args: &MeshArgs) {
        debug_assert!(args.groups_x <= MAX_GROUPS);
        // SAFETY: Command buffer is recording and
        // mesh pipeline is bound by RenderGraph.
        unsafe {
            self.mesh_ext.cmd_draw_mesh_tasks(
                self.cmd_buf,
                args.groups_x,
                args.groups_y,
                args.groups_z,
            );
        }
    }
}`,
  },
  metal: {
    id: 'metal',
    label: 'Apple Metal 3',
    platform: 'macOS (Apple Silicon)',
    crateName: 'monorok-rhi-metal',
    shaderTarget: 'Metal Air / MSL 3.2',
    bindlessModel: 'Tier 2 Argument Buffers + Residency Sets',
    unsafeBlockCount: 118,
    timingFactor: 1.04,
    halSummary:
      'Tile-aware unified memory render passes with MetalFX upscaling hooks, Residency Sets, and native object/mesh shader threadgroups.',
    halCode: `// crates/monorok-rhi-metal/src/encoder.rs
// Isolated unsafe HAL behind Safe RHI trait
impl rhi::MeshDispatchBackend for MetalEncoder {
    fn dispatch_meshlets(&mut self, args: &MeshArgs) {
        let grid = MTLSize::new(args.groups_x, 1, 1);
        // SAFETY: AutoreleasePool owns encoder and
        // ResidencySet keeps bindless heaps resident.
        unsafe {
            self.raw.drawMeshThreadgroups(
                grid,
                MTLSize::new(32, 1, 1),
                MTLSize::new(64, 1, 1),
            );
        }
    }
}`,
  },
};

export const SAFE_RHI_TRAIT_CODE = `// crates/monorok-render/src/passes/visbuffer.rs
#![forbid(unsafe_code)]

use monorok_rhi::{FrameGraph, MeshArgs, Texture};

pub fn register_visibility_pass(
    graph: &mut FrameGraph,
    hi_z: Texture,
    vis_target: Texture,
) {
    graph.add_graphics_pass("VisBuffer", |pass| {
        pass.read_depth(hi_z);
        pass.write_color(vis_target);

        move |ctx| {
            let clusters = ctx.visible_meshlets();
            ctx.bind_pipeline(ctx.vis_mesh_pso());
            ctx.dispatch_meshlets(&MeshArgs::from(clusters));
        }
    });
}`;

export const QUALITY_PRESETS: Record<QualityPresetId, QualityPreset> = {
  '1440p_ref': {
    id: '1440p_ref',
    label: '1440p Reference',
    resolution: '2560 × 1440',
    targetFps: 60,
    frameBudgetMs: 16.67,
    scaleFactor: 1.0,
    rtBounces: '2-Bounce Hardware RTGI',
  },
  '4k_aaaa': {
    id: '4k_aaaa',
    label: '4K AAAA Path',
    resolution: '3840 × 2160',
    targetFps: 60,
    frameBudgetMs: 16.67,
    scaleFactor: 1.48,
    rtBounces: 'Multi-Bounce Path + Specular',
  },
  '120hz_perf': {
    id: '120hz_perf',
    label: '120Hz Competitive',
    resolution: '2560 × 1440 (TSR)',
    targetFps: 120,
    frameBudgetMs: 8.33,
    scaleFactor: 0.72,
    rtBounces: '1-Bounce Half-Res RTGI',
  },
};

export const FRAME_GRAPH_PASSES: FrameGraphPass[] = [
  {
    id: 'hi-z-cull',
    name: 'GPU Meshlet & Hi-Z Culling',
    shortLabel: 'Hi-Z Cull',
    queue: 'async_compute',
    baseMs: 0.68,
    reads: ['PrevFrameHiZ', 'ClusterBoundsBuffer'],
    writes: ['VisibleClusterArgs', 'IndirectDrawBuffer'],
    barrierTransition: 'UAV_COMPUTE -> INDIRECT_ARGUMENT',
    description:
      'Two-phase occlusion culling evaluates frustum, backface cone, and hierarchical depth bounds entirely on GPU compute.',
    nativeCalls: {
      dx12: 'ID3D12GraphicsCommandList7::Dispatch(clusterGroups, 1, 1)',
      vulkan: 'vkCmdDispatch(cmdBuf, clusterGroups, 1, 1)',
      metal: 'MTLComputeCommandEncoder::dispatchThreadgroups(clusterGroups)',
    },
  },
  {
    id: 'vis-buffer',
    name: 'Visibility Buffer Raster',
    shortLabel: 'VisBuffer',
    queue: 'graphics',
    baseMs: 1.84,
    reads: ['VisibleClusterArgs', 'MeshletVertexHeap'],
    writes: ['VisibilityID32', 'PrimaryDepth32F'],
    barrierTransition: 'RENDER_TARGET -> SHADER_RESOURCE',
    description:
      'Software/hardware hybrid meshlet rasterization writes compact 64-bit primitive & instance IDs without G-Buffer bandwidth bloat.',
    nativeCalls: {
      dx12: 'ID3D12GraphicsCommandList7::ExecuteIndirect(meshSig, indirectArgs)',
      vulkan: 'vkCmdDrawMeshTasksIndirectCountEXT(cmdBuf, indirectBuf, countBuf)',
      metal: 'MTLRenderCommandEncoder::drawMeshThreadgroupsIndirect(indirectBuf)',
    },
  },
  {
    id: 'vsm-shadows',
    name: 'Virtual Shadow Maps',
    shortLabel: 'VSM Shadows',
    queue: 'graphics',
    baseMs: 1.42,
    reads: ['PrimaryDepth32F', 'PageTableAtlas'],
    writes: ['VSMPhysicalPages'],
    barrierTransition: 'DEPTH_WRITE -> SHADER_RESOURCE',
    description:
      'Clipmap-backed 16K virtual shadow page pool renders only dirty pages touched by moving Jolt physics bodies or camera motion.',
    nativeCalls: {
      dx12: 'ID3D12GraphicsCommandList7::DispatchMesh(dirtyPageGroups, 1, 1)',
      vulkan: 'vkCmdDrawMeshTasksIndirectEXT(cmdBuf, vsmIndirectBuf)',
      metal: 'MTLRenderCommandEncoder::drawMeshThreadgroups(dirtyPageGrid)',
    },
  },
  {
    id: 'rtgi-reflections',
    name: 'Hardware RTGI & Specular',
    shortLabel: 'RTGI & Reflections',
    queue: 'async_compute',
    baseMs: 2.35,
    reads: ['VisibilityID32', 'TLAS_SceneAccel', 'BindlessTextures'],
    writes: ['DiffuseRadiance16F', 'SpecularRadiance16F'],
    barrierTransition: 'ACCELERATION_READ -> UAV_COMPUTE',
    description:
      'Inline ray queries trace indirect diffuse bounce and glossy wet-surface reflections concurrently with shadow page updates.',
    nativeCalls: {
      dx12: 'ID3D12GraphicsCommandList7::DispatchRays(&rtgiDesc)',
      vulkan: 'vkCmdTraceRaysKHR(cmdBuf, &raygenSbt, &missSbt, &hitSbt)',
      metal: 'MTLComputeCommandEncoder::dispatchThreads(rayGrid, rayThreadgroup)',
    },
  },
  {
    id: 'deferred-shade',
    name: 'Tile-Classified PBR Shade',
    shortLabel: 'PBR Shade',
    queue: 'graphics',
    baseMs: 1.56,
    reads: ['VisibilityID32', 'VSMPhysicalPages', 'DiffuseRadiance16F'],
    writes: ['HdrSceneColor16F'],
    barrierTransition: 'UAV_COMPUTE -> RENDER_TARGET',
    description:
      'Material IDs from the visibility buffer are sorted into coherent 8×8 waves to evaluate multi-lobe GGX and clearcoat BRDFs.',
    nativeCalls: {
      dx12: 'ID3D12GraphicsCommandList7::Dispatch(tileX, tileY, 1)',
      vulkan: 'vkCmdDispatch(cmdBuf, tileX, tileY, 1)',
      metal: 'MTLComputeCommandEncoder::dispatchThreadgroups(tileGrid)',
    },
  },
  {
    id: 'volumetrics-post',
    name: 'Volumetric Fog & Filmic Post',
    shortLabel: 'Post & Fog',
    queue: 'graphics',
    baseMs: 1.18,
    reads: ['HdrSceneColor16F', 'PrimaryDepth32F', 'MotionVectors16F'],
    writes: ['SwapchainBackbuffer'],
    barrierTransition: 'RENDER_TARGET -> PRESENT',
    description:
      'Froxel-integrated atmospheric god-rays, temporal anti-aliasing/upscaling, and AgX filmic tonemapping to swapchain.',
    nativeCalls: {
      dx12: 'IDXGISwapChain4::Present(1, DXGI_PRESENT_ALLOW_TEARING)',
      vulkan: 'vkQueuePresentKHR(presentQueue, &presentInfo)',
      metal: 'MTLCommandBuffer::presentDrawable(currentDrawable)',
    },
  },
];

/** Reported budget ratio. Values above 100 stay above 100; only the bar width is clamped. */
export function uncappedBudgetUtilizationPct(totalGpuMs: number, frameBudgetMs: number): number {
  if (frameBudgetMs <= 0) return 0;
  return Number(((totalGpuMs / frameBudgetMs) * 100).toFixed(1));
}

export function computeFrameGraph(
  backendId: GraphicsBackendId,
  presetId: QualityPresetId,
): FrameGraphSummary {
  const backend = GRAPHICS_BACKENDS[backendId];
  const preset = QUALITY_PRESETS[presetId];
  const multiplier = backend.timingFactor * preset.scaleFactor;

  let graphicsCursor = 0;
  let computeCursor = 0;
  let serialSum = 0;

  const passes: ComputedPass[] = FRAME_GRAPH_PASSES.map((pass) => {
    const durationMs = Number((pass.baseMs * multiplier).toFixed(2));
    serialSum += durationMs;

    let startMs = 0;
    if (pass.queue === 'graphics') {
      // Visibility buffer waits for Hi-Z culling; deferred shade waits for RTGI.
      if (pass.id === 'vis-buffer') {
        startMs = Math.max(graphicsCursor, computeCursor);
      } else if (pass.id === 'deferred-shade') {
        startMs = Math.max(graphicsCursor, computeCursor);
      } else {
        startMs = graphicsCursor;
      }
      graphicsCursor = Number((startMs + durationMs).toFixed(2));
    } else {
      // RTGI overlaps with Virtual Shadow Maps right after visibility buffer finishes.
      if (pass.id === 'rtgi-reflections') {
        const visPassEnd = graphicsCursor - Number((1.42 * multiplier).toFixed(2));
        startMs = Math.max(computeCursor, Math.max(0, Number(visPassEnd.toFixed(2))));
      } else {
        startMs = computeCursor;
      }
      computeCursor = Number((startMs + durationMs).toFixed(2));
    }

    const endMs = Number((startMs + durationMs).toFixed(2));
    return {
      ...pass,
      durationMs,
      startMs,
      endMs,
    };
  });

  const totalGpuMs = Number(Math.max(graphicsCursor, computeCursor).toFixed(2));
  const serialSumMs = Number(serialSum.toFixed(2));
  const asyncOverlapSavedMs = Number(Math.max(0, serialSumMs - totalGpuMs).toFixed(2));
  const budgetUtilizationPct = uncappedBudgetUtilizationPct(totalGpuMs, preset.frameBudgetMs);
  const estimatedFps = Math.round(1000 / Math.max(0.1, totalGpuMs));

  return {
    backend,
    preset,
    passes,
    totalGpuMs,
    serialSumMs,
    asyncOverlapSavedMs,
    budgetUtilizationPct,
    estimatedFps,
    withinBudget: totalGpuMs <= preset.frameBudgetMs,
  };
}
