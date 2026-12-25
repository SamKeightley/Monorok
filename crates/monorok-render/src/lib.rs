#![forbid(unsafe_code)]
//! `monorok-render`: Scalable tiered renderer (`REN-001`..`REN-006`) and declarative
//! GPU `FrameGraph` (`RG-001`..`RG-008`) built in 100% Safe Rust.
//!
//! Features:
//! - Compile-time & capability-aware render tiers (`Lite`, `Modern`, `HighEnd`).
//! - Backward-reachability dead-pass culling (`RG-003`).
//! - Automatic state-transition & `UnorderedAccess` write-hazard barrier synthesis (`RG-002`).
//! - Imported external swapchain & temporal history resources (`RG-004`).
//! - Non-overlapping transient texture VRAM lifetime aliasing (`RG-005`).
//! - Interpolated ECS render extraction (`API-006`, `PHY-003`).
//! - Mermaid graph visualization export (`RG-008`).

pub mod billboards;
pub mod dx12_runtime_cache;
pub mod frame_prep;
pub mod frustum_cull;
pub mod gpu_runtime;
pub mod high_end;
pub mod large_world;
pub mod lighting;
pub mod modern;
pub mod procedural_csg;
pub mod renderer;
pub mod software_presenter;
pub mod svgf;
pub mod terrain;
pub mod upscaler_post;
pub mod vfx;
pub mod vk_runtime_cache;

pub use billboards::{
    build_3d_billboard_quad, select_8way_sprite_angle, Billboard3dVertex, BillboardLockMode,
};
#[cfg(all(feature = "backend-dx12", feature = "shaders", target_os = "windows"))]
pub use gpu_runtime::Dx12PersistentGpuCache;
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
pub use gpu_runtime::FrameOutcome;
#[cfg(all(
    feature = "backend-vulkan",
    feature = "shaders",
    any(target_os = "windows", target_os = "linux")
))]
pub use gpu_runtime::WindowedPersistentGpuCache;
pub use gpu_runtime::{
    cull_spheres_perspective_simd4, cull_spheres_perspective_simd8, engine_shaders_dir,
};
pub use monorok_core::GpuFrameTimings;
pub use monorok_scene::{
    EngineAssetStore, OverlayLayerDesc, RuntimeMaterialDesc, RuntimeMeshAsset, RuntimeTextureAsset,
    SceneEnvironment, SurfaceInteractionStamp,
};
pub use renderer::{
    build_camera_view_proj_matrix, pack_material_optical_flags, ArtStyleMode, GpuFrameUniforms,
    GpuMaterial, GpuPhysicsSurfaceStamp, GpuPunctualLight, PostProcessConfig, TonemapMode,
    VolumetricAtmosphereConfig, WeatherMode,
};
pub use terrain::{
    evaluate_terrain_splat_weights, ClipmapRingVertex, ClipmapTerrain, FoliageScatterField,
    GpuFoliageInstance,
};
pub use vfx::{
    eval_curl_noise_3d, GpuVfxParticle, GpuVfxSimUniforms, ParticleEmitterDesc, VfxBillboardVertex,
    VfxSimulation,
};

pub use high_end::{
    AccelStructureManager, BlasId, BlasRecord, GpuDagNode, GpuLightCandidate, LodCutSelection,
    MeshletDagNode, MeshletLodDag, RestirReservoir, RestirSample, TlasInstance, WorldRadianceCache,
};
pub use lighting::{
    adapt_exposure_ev100_temporal, apply_tonemap, compute_auto_exposure_ev100,
    evaluate_sky_and_aerial_fog, ClusteredLightGrid, PunctualLight, RenderQualitySettings,
    ShProbe9, TonemapOperator, VirtualShadowMapCache, VsmPageEntry,
};
pub use modern::{
    compute_uv_motion_vector, halton_taa_jitter_ndc, DiagnosticOverlay, HiZMipLevel, HiZPyramid,
    OverlayTelemetry, VisibilityId64,
};
pub use procedural_csg::{
    BrickCoord, GpuSdfEditOp, ProceduralBlasUpdateBatch, RemeshedCsgBrick, SdfEditKind,
    SparseBrickCsgVolume, BRICK_VOXEL_DIM,
};
pub use software_presenter::{
    composite_3d_gizmo_axes_rgba8, composite_ui_overlays_rgba8, render_world_rgba8_frame,
    PresenterViewDesc, UiOverlayQuad,
};
pub use svgf::{SvgfDenoiser, SvgfPixelSample};
pub use upscaler_post::{
    compute_coc_radius_px, ColorGradingLut3D, FsrTemporalUpscaler, PostProcessSettings,
    PostProcessStack, TemporalUpscaler, UpscaleInput,
};

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use monorok_core::Mat4;
use monorok_ecs::World;
use monorok_rhi::{
    CommandEncoder, DeviceCapabilities, GraphicsDevice, HardwareQueue, MeshDispatchArgs,
    ResourceBarrier, ResourceState, ResourceUsage, RhiError, TextureDesc, TextureHandle,
};

/// Scalable render tier (`SPEC.md REN-001`, `DESIGN.md D-010`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum RenderTier {
    /// 2D sprites, clustered forward PBR, baked lighting (`M1`).
    Lite,
    /// GPU-driven Hi-Z culling, Visibility Buffer, VSM, TAA/FSR, post stack (`M2`).
    Modern,
    /// Meshlet virtualized geometry, hardware RTGI, `ReSTIR` path tracing (`M4`).
    HighEnd,
}

impl RenderTier {
    /// Selects the highest tier ≤ `requested` supported by both compiled Cargo features and `caps` (`GPU-008`, `Q-03`).
    #[must_use]
    pub const fn resolve(self, caps: DeviceCapabilities) -> Self {
        match self {
            Self::HighEnd => {
                if cfg!(feature = "tier-high-end") && caps.hardware_ray_tracing && caps.mesh_shaders
                {
                    Self::HighEnd
                } else if cfg!(feature = "tier-modern") && caps.bindless_descriptors {
                    Self::Modern
                } else {
                    Self::Lite
                }
            }
            Self::Modern => {
                if cfg!(feature = "tier-modern") && caps.bindless_descriptors {
                    Self::Modern
                } else {
                    Self::Lite
                }
            }
            Self::Lite => Self::Lite,
        }
    }
}

/// Compact GPU instance payload produced during the `RenderExtract` stage (`API-006`, `PHY-003`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExtractedRenderInstance {
    pub world_from_local: Mat4,
    pub prev_world_from_local: Mat4,
    pub meshlet_asset_id: u32,
    pub material_slot: u32,
    pub cast_shadows: u32,
}

/// Snapshot extracted from `monorok-ecs::World` so GPU encoding runs decoupled from simulation.
#[derive(Clone, Debug, Default)]
pub struct RenderExtractPacket {
    pub instances: Vec<ExtractedRenderInstance>,
}

impl RenderExtractPacket {
    /// Extracts visible, non-culled `Renderable` entities using `alpha`-interpolated transforms
    /// alongside previous-tick matrices for accurate TAA/FSR/RTGI motion vectors.
    pub fn extract_from_world(&mut self, world: &World, alpha: f32) {
        self.instances.clear();
        for (entity, rend) in world.renderables.iter() {
            if !rend.visible || rend.culled {
                continue;
            }
            let Some(curr_tr) = world.interpolated_transform(entity, alpha) else {
                continue;
            };
            let prev_tr = world
                .previous_transforms
                .get(entity)
                .map_or(curr_tr, |p| p.0);
            self.instances.push(ExtractedRenderInstance {
                world_from_local: curr_tr.to_matrix(),
                prev_world_from_local: prev_tr.to_matrix(),
                meshlet_asset_id: rend.meshlet_asset_id,
                material_slot: rend.material_slot,
                cast_shadows: u32::from(rend.cast_shadows),
            });
        }
    }
}

#[derive(Clone, Debug)]
pub struct PassResourceAccess {
    pub texture: TextureHandle,
    pub state: ResourceState,
    pub usage: ResourceUsage,
}

impl PassResourceAccess {
    #[must_use]
    pub const fn read(texture: TextureHandle, state: ResourceState) -> Self {
        Self {
            texture,
            state,
            usage: ResourceUsage::Read,
        }
    }

    #[must_use]
    pub const fn write(texture: TextureHandle, state: ResourceState) -> Self {
        Self {
            texture,
            state,
            usage: ResourceUsage::Write,
        }
    }

    #[must_use]
    pub const fn read_write(texture: TextureHandle, state: ResourceState) -> Self {
        Self {
            texture,
            state,
            usage: ResourceUsage::ReadWrite,
        }
    }
}

#[derive(Clone, Debug)]
pub struct RenderPassNode {
    pub name: &'static str,
    pub queue: HardwareQueue,
    pub has_side_effects: bool,
    pub accesses: Vec<PassResourceAccess>,
    pub meshlet_groups: u32,
    pub compute_groups: (u32, u32, u32),
    pub trace_rays: Option<(u32, u32)>,
}

#[derive(Clone, Debug)]
pub struct CompiledPass {
    pub node: RenderPassNode,
    pub barriers: Vec<ResourceBarrier>,
    pub cross_queue_handoff: bool,
}

/// Memory-aliasing report produced by `FrameGraph::compile_report` (`RG-005`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrameGraphReport {
    pub total_declared_passes: usize,
    pub active_passes: usize,
    pub culled_passes: usize,
    pub total_barriers: usize,
    pub unaliased_transient_bytes: u64,
    pub aliased_transient_bytes: u64,
}

#[derive(Clone, Copy, Debug)]
struct ImportedTextureMeta {
    initial_state: ResourceState,
    is_output_sink: bool,
}

/// Declarative GPU `FrameGraph` performing dead-pass culling (`RG-003`), hazard barrier synthesis
/// (`RG-002`), imported resource tracking (`RG-004`), and transient memory aliasing (`RG-005`).
#[derive(Clone, Debug, Default)]
pub struct FrameGraph {
    passes: Vec<RenderPassNode>,
    imported: BTreeMap<TextureHandle, ImportedTextureMeta>,
    transient_sizes: BTreeMap<TextureHandle, u64>,
}

impl FrameGraph {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            passes: Vec::new(),
            imported: BTreeMap::new(),
            transient_sizes: BTreeMap::new(),
        }
    }

    /// Registers an external resource (swapchain, temporal history) with known `initial_state` (`RG-004`).
    pub fn import_texture(
        &mut self,
        handle: TextureHandle,
        initial_state: ResourceState,
        is_output_sink: bool,
    ) {
        self.imported.insert(
            handle,
            ImportedTextureMeta {
                initial_state,
                is_output_sink,
            },
        );
    }

    /// Registers a graph-owned transient texture eligible for non-overlapping VRAM aliasing (`RG-005`).
    pub fn register_transient(&mut self, handle: TextureHandle, estimated_bytes: u64) {
        self.transient_sizes.insert(handle, estimated_bytes);
    }

    pub fn add_pass(&mut self, node: RenderPassNode) {
        self.passes.push(node);
    }

    /// Determines which passes are live via backward reachability from `Present` / imported sinks (`RG-003`).
    #[must_use]
    fn compute_live_passes(&self) -> Vec<bool> {
        let mut live = vec![false; self.passes.len()];
        let mut needed_textures: BTreeSet<TextureHandle> = self
            .imported
            .iter()
            .filter_map(|(&tex, meta)| meta.is_output_sink.then_some(tex))
            .collect();

        for (idx, pass) in self.passes.iter().enumerate().rev() {
            let writes_present = pass
                .accesses
                .iter()
                .any(|a| a.state == ResourceState::Present);
            let writes_needed = pass
                .accesses
                .iter()
                .any(|a| a.usage.writes() && needed_textures.contains(&a.texture));

            if pass.has_side_effects || writes_present || writes_needed {
                live[idx] = true;
                for access in &pass.accesses {
                    if access.usage.reads() {
                        needed_textures.insert(access.texture);
                    }
                }
            }
        }
        live
    }

    fn pack_transient_lifetimes(
        &self,
        lifetimes: BTreeMap<TextureHandle, (usize, usize)>,
    ) -> (u64, u64) {
        let mut unaliased = 0u64;
        let mut heap_blocks: Vec<(usize, u64)> = Vec::new();
        let mut intervals: Vec<(usize, usize, u64)> = lifetimes
            .into_iter()
            .filter_map(|(tex, (first, last))| {
                self.transient_sizes
                    .get(&tex)
                    .copied()
                    .map(|sz| (first, last, sz))
            })
            .collect();
        intervals.sort_by_key(|&(first, _, _)| first);

        for (first_pass, last_pass, size_bytes) in intervals {
            unaliased += size_bytes;
            if let Some(block) = heap_blocks
                .iter_mut()
                .find(|(block_end, _)| *block_end < first_pass)
            {
                block.0 = last_pass;
                block.1 = block.1.max(size_bytes);
            } else {
                heap_blocks.push((last_pass, size_bytes));
            }
        }
        let aliased = heap_blocks.iter().map(|&(_, sz)| sz).sum();
        (unaliased, aliased)
    }

    /// Compiles live passes, minimal transition + UAV barriers, and transient VRAM aliasing metrics.
    #[must_use]
    pub fn compile_with_report(&self) -> (Vec<CompiledPass>, FrameGraphReport) {
        let live_mask = self.compute_live_passes();
        let mut current_states: BTreeMap<TextureHandle, ResourceState> = self
            .imported
            .iter()
            .map(|(&tex, meta)| (tex, meta.initial_state))
            .collect();
        let mut last_was_uav_write: BTreeSet<TextureHandle> = BTreeSet::new();
        let mut compiled = Vec::with_capacity(self.passes.len());
        let mut prev_queue: Option<HardwareQueue> = None;
        let mut lifetimes: BTreeMap<TextureHandle, (usize, usize)> = BTreeMap::new();

        for (pass_idx, node) in self.passes.iter().enumerate() {
            if !live_mask[pass_idx] {
                continue;
            }
            let live_order = compiled.len();
            let mut barriers = Vec::new();
            for access in &node.accesses {
                if self.transient_sizes.contains_key(&access.texture) {
                    lifetimes
                        .entry(access.texture)
                        .and_modify(|(_, last)| *last = live_order)
                        .or_insert((live_order, live_order));
                }
                let prev = current_states
                    .get(&access.texture)
                    .copied()
                    .unwrap_or(ResourceState::Undefined);

                if prev != access.state {
                    barriers.push(ResourceBarrier {
                        texture: access.texture,
                        before: prev,
                        after: access.state,
                        is_uav_hazard: false,
                    });
                    current_states.insert(access.texture, access.state);
                } else if access.state == ResourceState::UnorderedAccess
                    && (last_was_uav_write.contains(&access.texture) || access.usage.writes())
                {
                    barriers.push(ResourceBarrier {
                        texture: access.texture,
                        before: ResourceState::UnorderedAccess,
                        after: ResourceState::UnorderedAccess,
                        is_uav_hazard: true,
                    });
                }

                if access.state == ResourceState::UnorderedAccess && access.usage.writes() {
                    last_was_uav_write.insert(access.texture);
                } else {
                    last_was_uav_write.remove(&access.texture);
                }
            }

            let cross_queue_handoff = prev_queue.is_some_and(|pq| pq != node.queue);
            prev_queue = Some(node.queue);
            compiled.push(CompiledPass {
                node: node.clone(),
                barriers,
                cross_queue_handoff,
            });
        }

        let (unaliased_transient_bytes, aliased_transient_bytes) =
            self.pack_transient_lifetimes(lifetimes);
        let total_barriers = compiled.iter().map(|p| p.barriers.len()).sum();
        let active_passes = compiled.len();

        let report = FrameGraphReport {
            total_declared_passes: self.passes.len(),
            active_passes,
            culled_passes: self.passes.len() - active_passes,
            total_barriers,
            unaliased_transient_bytes,
            aliased_transient_bytes,
        };
        (compiled, report)
    }

    #[must_use]
    pub fn compile(&self) -> Vec<CompiledPass> {
        self.compile_with_report().0
    }

    fn append_high_end_lighting_passes<D: GraphicsDevice>(
        &mut self,
        device: &mut D,
        width: u32,
        height: u32,
        vis_buffer: TextureHandle,
        vsm_pages: TextureHandle,
        swapchain_hdr: TextureHandle,
    ) -> Result<(), RhiError> {
        let rtgi_desc = TextureDesc {
            label: "DiffuseSpecularRadiance16F",
            width,
            height,
            mips: 1,
        };
        let rtgi_radiance = device.create_texture(&rtgi_desc)?;
        self.register_transient(rtgi_radiance, rtgi_desc.estimated_bytes());

        let hdr_scene_desc = TextureDesc {
            label: "SceneLinearHdr16F",
            width,
            height,
            mips: 1,
        };
        let hdr_scene = device.create_texture(&hdr_scene_desc)?;
        self.register_transient(hdr_scene, hdr_scene_desc.estimated_bytes());

        let bloom_desc = TextureDesc {
            label: "PhysicalBloomChain16F",
            width: (width / 2).max(1),
            height: (height / 2).max(1),
            mips: 5,
        };
        let bloom_chain = device.create_texture(&bloom_desc)?;
        self.register_transient(bloom_chain, bloom_desc.estimated_bytes());

        self.add_pass(RenderPassNode {
            name: "HardwareRtgiAndSpecular",
            queue: HardwareQueue::AsyncCompute,
            has_side_effects: false,
            accesses: vec![
                PassResourceAccess::read(vis_buffer, ResourceState::ShaderResource),
                PassResourceAccess::write(rtgi_radiance, ResourceState::UnorderedAccess),
            ],
            meshlet_groups: 0,
            compute_groups: (0, 0, 0),
            trace_rays: Some(((width / 2).max(1), (height / 2).max(1))),
        });

        self.add_pass(RenderPassNode {
            name: "TileClassifiedPbrShade",
            queue: HardwareQueue::Graphics,
            has_side_effects: false,
            accesses: vec![
                PassResourceAccess::read(vis_buffer, ResourceState::ShaderResource),
                PassResourceAccess::read(vsm_pages, ResourceState::ShaderResource),
                PassResourceAccess::read(rtgi_radiance, ResourceState::ShaderResource),
                PassResourceAccess::write(hdr_scene, ResourceState::UnorderedAccess),
            ],
            meshlet_groups: 0,
            compute_groups: (width.div_ceil(8), height.div_ceil(8), 1),
            trace_rays: None,
        });

        self.add_pass(RenderPassNode {
            name: "PhysicalBloomPyramid",
            queue: HardwareQueue::Graphics,
            has_side_effects: false,
            accesses: vec![
                PassResourceAccess::read(hdr_scene, ResourceState::ShaderResource),
                PassResourceAccess::write(bloom_chain, ResourceState::UnorderedAccess),
            ],
            meshlet_groups: 0,
            compute_groups: (width.div_ceil(16), height.div_ceil(16), 1),
            trace_rays: None,
        });

        self.add_pass(RenderPassNode {
            name: "AgxTonemapAndPresent",
            queue: HardwareQueue::Graphics,
            has_side_effects: true,
            accesses: vec![
                PassResourceAccess::read(hdr_scene, ResourceState::ShaderResource),
                PassResourceAccess::read(bloom_chain, ResourceState::ShaderResource),
                PassResourceAccess::write(swapchain_hdr, ResourceState::Present),
            ],
            meshlet_groups: 0,
            compute_groups: (width.div_ceil(8), height.div_ceil(8), 1),
            trace_rays: None,
        });
        Ok(())
    }

    /// Exports a Mermaid flowchart showing active vs culled passes and hardware queues (`RG-008`).
    #[must_use]
    pub fn export_mermaid(&self) -> String {
        let live = self.compute_live_passes();
        let mut out = String::from("flowchart LR\n");
        for (i, pass) in self.passes.iter().enumerate() {
            let status = if live[i] { "LIVE" } else { "CULLED" };
            let _ = writeln!(
                out,
                "  P{i}[\"{} ({:?} · {status})\"]",
                pass.name, pass.queue
            );
            if i > 0 {
                let _ = writeln!(out, "  P{} --> P{i}", i - 1);
            }
        }
        out
    }

    fn append_lite_passes<D: GraphicsDevice>(
        &mut self,
        device: &mut D,
        width: u32,
        height: u32,
        swapchain_hdr: TextureHandle,
    ) -> Result<(), RhiError> {
        let forward_hdr = TextureDesc {
            label: "LiteClusteredForwardHdr",
            width,
            height,
            mips: 1,
        };
        let hdr_tex = device.create_texture(&forward_hdr)?;
        self.register_transient(hdr_tex, forward_hdr.estimated_bytes());

        self.add_pass(RenderPassNode {
            name: "LiteClusteredForwardPbr",
            queue: HardwareQueue::Graphics,
            has_side_effects: false,
            accesses: vec![PassResourceAccess::write(
                hdr_tex,
                ResourceState::RenderTarget,
            )],
            meshlet_groups: 0,
            compute_groups: (width.div_ceil(16), height.div_ceil(16), 1),
            trace_rays: None,
        });
        self.add_pass(RenderPassNode {
            name: "LiteFilmicTonemapPresent",
            queue: HardwareQueue::Graphics,
            has_side_effects: true,
            accesses: vec![
                PassResourceAccess::read(hdr_tex, ResourceState::ShaderResource),
                PassResourceAccess::write(swapchain_hdr, ResourceState::Present),
            ],
            meshlet_groups: 0,
            compute_groups: (width.div_ceil(8), height.div_ceil(8), 1),
            trace_rays: None,
        });
        Ok(())
    }

    fn append_visibility_and_vsm_passes<D: GraphicsDevice>(
        &mut self,
        device: &mut D,
        active_tier: RenderTier,
        width: u32,
        height: u32,
        visible_meshlet_clusters: u32,
    ) -> Result<(TextureHandle, TextureHandle), RhiError> {
        let hi_z_desc = TextureDesc {
            label: "PrevFrameHiZ",
            width: (width / 2).max(1),
            height: (height / 2).max(1),
            mips: 8,
        };
        let hi_z = device.create_texture(&hi_z_desc)?;
        self.import_texture(hi_z, ResourceState::ShaderResource, false);

        let vis_desc = TextureDesc {
            label: "VisibilityID64",
            width,
            height,
            mips: 1,
        };
        let vis_buffer = device.create_texture(&vis_desc)?;
        self.register_transient(vis_buffer, vis_desc.estimated_bytes());

        let vsm_desc = TextureDesc {
            label: "VSMPhysicalPages16K",
            width: 16_384,
            height: 16_384,
            mips: 1,
        };
        let vsm_pages = device.create_texture(&vsm_desc)?;
        self.register_transient(vsm_pages, vsm_desc.estimated_bytes());

        let is_high_end = active_tier == RenderTier::HighEnd;
        self.add_pass(RenderPassNode {
            name: "HiZMeshletCull",
            queue: HardwareQueue::AsyncCompute,
            has_side_effects: false,
            accesses: vec![PassResourceAccess::read(
                hi_z,
                ResourceState::ShaderResource,
            )],
            meshlet_groups: 0,
            compute_groups: (visible_meshlet_clusters.max(1).div_ceil(64), 1, 1),
            trace_rays: None,
        });

        self.add_pass(RenderPassNode {
            name: "VisibilityBufferRaster",
            queue: HardwareQueue::Graphics,
            has_side_effects: false,
            accesses: vec![
                PassResourceAccess::read(hi_z, ResourceState::ShaderResource),
                PassResourceAccess::write(vis_buffer, ResourceState::RenderTarget),
            ],
            meshlet_groups: if is_high_end {
                visible_meshlet_clusters.max(1)
            } else {
                0
            },
            compute_groups: if is_high_end {
                (0, 0, 0)
            } else {
                (visible_meshlet_clusters.max(1), 1, 1)
            },
            trace_rays: None,
        });

        self.add_pass(RenderPassNode {
            name: "VirtualShadowMaps",
            queue: HardwareQueue::Graphics,
            has_side_effects: false,
            accesses: vec![PassResourceAccess::write(
                vsm_pages,
                ResourceState::DepthWrite,
            )],
            meshlet_groups: if is_high_end {
                (visible_meshlet_clusters / 2).max(1)
            } else {
                0
            },
            compute_groups: (0, 0, 0),
            trace_rays: None,
        });

        Ok((vis_buffer, vsm_pages))
    }

    /// Builds a capability-aware tiered pipeline (`Lite`, `Modern`, or `HighEnd`).
    ///
    /// # Errors
    /// Returns [`RhiError`] if any render target allocation fails on `device`.
    pub fn build_tiered_pipeline<D: GraphicsDevice>(
        device: &mut D,
        requested_tier: RenderTier,
        width: u32,
        height: u32,
        visible_meshlet_clusters: u32,
    ) -> Result<(Self, RenderTier), RhiError> {
        let active_tier = requested_tier.resolve(device.capabilities());
        let swapchain_hdr = device.create_texture(&TextureDesc {
            label: "SwapchainAgXBackbuffer",
            width,
            height,
            mips: 1,
        })?;

        let mut graph = Self::new();
        graph.import_texture(swapchain_hdr, ResourceState::Present, true);

        if active_tier == RenderTier::Lite {
            graph.append_lite_passes(device, width, height, swapchain_hdr)?;
            return Ok((graph, active_tier));
        }

        let (vis_buffer, vsm_pages) = graph.append_visibility_and_vsm_passes(
            device,
            active_tier,
            width,
            height,
            visible_meshlet_clusters,
        )?;

        if active_tier == RenderTier::HighEnd {
            graph.append_high_end_lighting_passes(
                device,
                width,
                height,
                vis_buffer,
                vsm_pages,
                swapchain_hdr,
            )?;
        } else {
            let motion_desc = TextureDesc {
                label: "ScreenSpaceMotionVectorsRG16F",
                width,
                height,
                mips: 1,
            };
            let motion_vecs = device.create_texture(&motion_desc)?;
            graph.register_transient(motion_vecs, motion_desc.estimated_bytes());

            graph.add_pass(RenderPassNode {
                name: "ResolveMotionVectors",
                queue: HardwareQueue::AsyncCompute,
                has_side_effects: false,
                accesses: vec![
                    PassResourceAccess::read(vis_buffer, ResourceState::ShaderResource),
                    PassResourceAccess::write(motion_vecs, ResourceState::UnorderedAccess),
                ],
                meshlet_groups: 0,
                compute_groups: (width.div_ceil(8), height.div_ceil(8), 1),
                trace_rays: None,
            });

            graph.add_pass(RenderPassNode {
                name: "ModernClusteredPbrAndFsrPost",
                queue: HardwareQueue::Graphics,
                has_side_effects: true,
                accesses: vec![
                    PassResourceAccess::read(vis_buffer, ResourceState::ShaderResource),
                    PassResourceAccess::read(vsm_pages, ResourceState::ShaderResource),
                    PassResourceAccess::read(motion_vecs, ResourceState::ShaderResource),
                    PassResourceAccess::write(swapchain_hdr, ResourceState::Present),
                ],
                meshlet_groups: 0,
                compute_groups: (width.div_ceil(8), height.div_ceil(8), 1),
                trace_rays: None,
            });
        }

        Ok((graph, active_tier))
    }

    /// Builds Monorok's reference High-End visibility-buffer + VSM + RTGI + PBR frame graph.
    ///
    /// # Errors
    /// Returns [`RhiError`] if device resource allocation fails.
    pub fn build_renderer<D: GraphicsDevice>(
        device: &mut D,
        width: u32,
        height: u32,
        visible_meshlet_clusters: u32,
    ) -> Result<Self, RhiError> {
        Self::build_tiered_pipeline(
            device,
            RenderTier::HighEnd,
            width,
            height,
            visible_meshlet_clusters,
        )
        .map(|(g, _)| g)
    }

    /// Compiles and encodes all live passes onto `device`, returning the signaled GPU timeline fence.
    ///
    /// # Errors
    /// Returns [`RhiError`] if command submission fails.
    pub fn execute<D: GraphicsDevice>(&self, device: &mut D) -> Result<u64, RhiError> {
        let compiled = self.compile();
        let mut encoder = device.begin_frame();
        for pass in &compiled {
            encoder.begin_pass(pass.node.name, pass.node.queue);
            if !pass.barriers.is_empty() {
                encoder.transition_barriers(&pass.barriers);
            }
            if pass.node.meshlet_groups > 0 {
                encoder.dispatch_meshlets(MeshDispatchArgs {
                    group_count_x: pass.node.meshlet_groups,
                    group_count_y: 1,
                    group_count_z: 1,
                });
            }
            if pass.node.compute_groups.0 > 0 {
                let (gx, gy, gz) = pass.node.compute_groups;
                encoder.dispatch_compute(gx, gy, gz);
            }
            if let Some((rw, rh)) = pass.node.trace_rays {
                encoder.dispatch_rays(rw, rh);
            }
            encoder.end_pass();
        }
        device.submit_and_present(encoder)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use monorok_core::GenerationId;
    use monorok_rhi::BufferDesc;

    #[derive(Default)]
    struct MockEncoder {
        barriers: usize,
        passes: usize,
    }

    impl CommandEncoder for MockEncoder {
        fn begin_pass(&mut self, _label: &'static str, _queue: HardwareQueue) {
            self.passes += 1;
        }
        fn transition_barriers(&mut self, barriers: &[ResourceBarrier]) {
            self.barriers += barriers.len();
        }
        fn bind_pipeline(&mut self, _pipeline: monorok_rhi::PipelineHandle) {}
        fn dispatch_meshlets(&mut self, _args: MeshDispatchArgs) {}
        fn dispatch_compute(&mut self, _gx: u32, _gy: u32, _gz: u32) {}
        fn dispatch_rays(&mut self, _w: u32, _h: u32) {}
        fn end_pass(&mut self) {}
    }

    struct MockDevice {
        caps: DeviceCapabilities,
        next_idx: u32,
        fence: u64,
    }

    impl MockDevice {
        fn new(caps: DeviceCapabilities) -> Self {
            Self {
                caps,
                next_idx: 0,
                fence: 0,
            }
        }
    }

    impl GraphicsDevice for MockDevice {
        type Encoder = MockEncoder;
        fn api(&self) -> monorok_rhi::BackendApi {
            monorok_rhi::BackendApi::Vulkan13
        }
        fn adapter_name(&self) -> &'static str {
            "MockAdapter"
        }
        fn capabilities(&self) -> DeviceCapabilities {
            self.caps
        }
        fn create_texture(&mut self, _desc: &TextureDesc) -> Result<TextureHandle, RhiError> {
            let h = TextureHandle::from_raw(GenerationId {
                index: self.next_idx,
                generation: 1,
            });
            self.next_idx += 1;
            Ok(h)
        }
        fn create_buffer(
            &mut self,
            _desc: &BufferDesc,
        ) -> Result<monorok_rhi::BufferHandle, RhiError> {
            let h = monorok_rhi::BufferHandle::from_raw(GenerationId {
                index: self.next_idx,
                generation: 1,
            });
            self.next_idx += 1;
            Ok(h)
        }
        fn begin_frame(&mut self) -> Self::Encoder {
            MockEncoder::default()
        }
        fn submit_and_present(&mut self, _encoder: Self::Encoder) -> Result<u64, RhiError> {
            self.fence += 1;
            Ok(self.fence)
        }
    }

    fn make_1k_tex(dev: &mut MockDevice, label: &'static str) -> TextureHandle {
        dev.create_texture(&TextureDesc {
            label,
            width: 1024,
            height: 1024,
            mips: 1,
        })
        .unwrap()
    }

    #[test]
    fn frame_graph_culls_unused_passes_aliases_transient_vram_and_emits_uav_hazards() {
        let mut dev = MockDevice::new(DeviceCapabilities::ULTIMATE_DESKTOP);
        let t_temp_a = make_1k_tex(&mut dev, "TempA");
        let t_dead = make_1k_tex(&mut dev, "UnusedDebugTex");
        let t_temp_b = make_1k_tex(&mut dev, "TempB");
        let swap = make_1k_tex(&mut dev, "Swap");

        let mut fg = FrameGraph::new();
        fg.import_texture(swap, ResourceState::Present, true);
        fg.register_transient(t_temp_a, 8 * 1024 * 1024);
        fg.register_transient(t_temp_b, 8 * 1024 * 1024);

        // Pass 0: writes TempA UAV
        fg.add_pass(RenderPassNode {
            name: "WriteTempA_1",
            queue: HardwareQueue::AsyncCompute,
            has_side_effects: false,
            accesses: vec![PassResourceAccess::write(
                t_temp_a,
                ResourceState::UnorderedAccess,
            )],
            meshlet_groups: 0,
            compute_groups: (8, 8, 1),
            trace_rays: None,
        });
        // Pass 1: modifies TempA UAV in-place (must synthesize UAV hazard barrier!)
        fg.add_pass(RenderPassNode {
            name: "ModifyTempA_2",
            queue: HardwareQueue::AsyncCompute,
            has_side_effects: false,
            accesses: vec![PassResourceAccess::read_write(
                t_temp_a,
                ResourceState::UnorderedAccess,
            )],
            meshlet_groups: 0,
            compute_groups: (8, 8, 1),
            trace_rays: None,
        });
        // Pass 2: Dead pass whose output `t_dead` is never read -> must be culled (`RG-003`)!
        fg.add_pass(RenderPassNode {
            name: "DeadDebugPass",
            queue: HardwareQueue::Graphics,
            has_side_effects: false,
            accesses: vec![PassResourceAccess::write(
                t_dead,
                ResourceState::RenderTarget,
            )],
            meshlet_groups: 0,
            compute_groups: (1, 1, 1),
            trace_rays: None,
        });
        // Pass 3: Consumes TempA (ending TempA's lifetime) and writes TempB? Wait: separate into 2 passes so TempA & TempB don't overlap!
        fg.add_pass(RenderPassNode {
            name: "ConsumeTempA",
            queue: HardwareQueue::Graphics,
            has_side_effects: true,
            accesses: vec![PassResourceAccess::read(
                t_temp_a,
                ResourceState::ShaderResource,
            )],
            meshlet_groups: 0,
            compute_groups: (1, 1, 1),
            trace_rays: None,
        });
        fg.add_pass(RenderPassNode {
            name: "ProduceTempB",
            queue: HardwareQueue::Graphics,
            has_side_effects: false,
            accesses: vec![PassResourceAccess::write(
                t_temp_b,
                ResourceState::RenderTarget,
            )],
            meshlet_groups: 0,
            compute_groups: (1, 1, 1),
            trace_rays: None,
        });
        fg.add_pass(RenderPassNode {
            name: "PresentFromTempB",
            queue: HardwareQueue::Graphics,
            has_side_effects: true,
            accesses: vec![
                PassResourceAccess::read(t_temp_b, ResourceState::ShaderResource),
                PassResourceAccess::write(swap, ResourceState::Present),
            ],
            meshlet_groups: 0,
            compute_groups: (1, 1, 1),
            trace_rays: None,
        });

        let (compiled, report) = fg.compile_with_report();
        assert_eq!(report.culled_passes, 1);
        assert_eq!(report.active_passes, 5);
        assert!(compiled[1].barriers.iter().any(|b| b.is_uav_hazard));
        // TempA (live in passes 0..=2) and TempB (live in passes 3..=4) do not overlap -> 50% VRAM saved!
        assert_eq!(report.unaliased_transient_bytes, 16 * 1024 * 1024);
        assert_eq!(report.aliased_transient_bytes, 8 * 1024 * 1024);
        assert!(fg.export_mermaid().contains("CULLED"));
    }

    #[test]
    fn high_end_tier_falls_back_cleanly_on_non_rt_hardware() {
        let mut broad_gpu = MockDevice::new(DeviceCapabilities::BROAD_BASELINE);
        let (_, resolved_tier) =
            FrameGraph::build_tiered_pipeline(&mut broad_gpu, RenderTier::HighEnd, 1920, 1080, 256)
                .unwrap();
        assert_eq!(resolved_tier, RenderTier::Modern);
    }

    #[test]
    fn modern_visibility64_reverse_z_hiz_motion_vectors_and_overlay_work_cleanly() {
        use monorok_core::{Vec2, Vec3};

        // 1. Lossless 64-bit Visibility ID (`REN-M02`).
        assert!(VisibilityId64::SKY.is_sky());
        let vis = VisibilityId64::pack(42, 0x00AB_CDEF, 119);
        assert_eq!(vis.unpack(), Some((42, 0x00AB_CDEF, 119)));

        // 2. Conservative Reverse-Z `HiZPyramid` (`REN-M01`, `MATH-002`):
        // Wall occluder covers all of 4x4 mip0 at Reverse-Z depth `0.65` (`1.0` = near, `0.0` = far).
        let mip0 = [0.65_f32; 16];
        let hiz = HiZPyramid::build_from_reverse_z(4, 4, &mip0);
        assert_eq!(hiz.mip_count(), 3); // 4x4 -> 2x2 -> 1x1
                                        // Object behind wall (`nearest_z = 0.30 < 0.65`) MUST be culled!
        assert!(hiz.is_occluded_reverse_z(Vec2::new(0.1, 0.1), Vec2::new(0.9, 0.9), 0.30));
        // Object in front of wall (`nearest_z = 0.85 >= 0.65`) MUST remain visible!
        assert!(!hiz.is_occluded_reverse_z(Vec2::new(0.1, 0.1), Vec2::new(0.9, 0.9), 0.85));

        // 3. Halton `(2, 3)` TAA jitter & screen-space velocity (`REN-008`, `REN-M05`).
        let j0 = halton_taa_jitter_ndc(0, 1920, 1080);
        let j1 = halton_taa_jitter_ndc(1, 1920, 1080);
        assert_ne!(j0, j1);
        assert!(j0.x.abs() <= 1.0 / 1920.0 + 1e-6);

        let mv = compute_uv_motion_vector(
            Mat4::IDENTITY,
            Mat4::IDENTITY,
            Vec3::new(0.4, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 0.0),
        );
        assert!((mv.x - 0.2).abs() < 1e-5);

        // 4. Retained accessible `DiagnosticOverlay` (`PROF-004`).
        let overlay = DiagnosticOverlay::build(
            &OverlayTelemetry {
                adapter_name: "RTX 5070 Ti".to_string(),
                active_tier: RenderTier::HighEnd,
                avg_frame_ms: 4.2,
                p95_frame_ms: 5.1,
                visible_meshlets: 1840,
                culled_meshlets: 612,
                aliased_vram_saved_bytes: 21 * 1024 * 1024,
                active_audio_voices: 6,
                hot_reload_count: 2,
            },
            1920.0,
            1080.0,
            1.0,
        );
        assert_eq!(overlay.quad_count, 2);
        assert!(overlay.ui_tree.export_accessibility_tree().len() >= 5);
    }

    #[test]
    fn high_end_meshlet_dag_blas_compaction_restir_and_radiance_cache_work_cleanly() {
        use monorok_core::{DeterministicRng, Vec3};

        // 1. Crack-free MeshletLodDag monotonic parent/child cut + <2px SW raster split (`REN-H01`).
        let leaves = [
            (Vec3::new(-1.0, 0.0, 0.0), 0.5),
            (Vec3::new(1.0, 0.0, 0.0), 0.5),
            (Vec3::new(-1.0, 2.0, 0.0), 0.5),
            (Vec3::new(1.0, 2.0, 0.0), 0.5),
        ];
        let dag = MeshletLodDag::build_from_leaf_bounds(&leaves);
        assert_eq!(dag.nodes().len(), 7); // 4 leaves + 2 LOD1 + 1 LOD2 root

        let near_cut = dag.select_lod_cut(
            Vec3::new(0.0, 1.0, 4.0),
            0.05,
            1080.0,
            std::f32::consts::FRAC_PI_3,
        );
        assert_ne!(near_cut.hw_mesh_shader_nodes.len(), 0);

        let extreme_far_cut = dag.select_lod_cut(
            Vec3::new(0.0, 1.0, 50_000.0),
            0.05,
            1080.0,
            std::f32::consts::FRAC_PI_3,
        );
        assert_eq!(extreme_far_cut.sw_compute_raster_nodes.len(), 1);

        // 2. Ray-tracing BLAS compaction + skinned refit + TLAS epoch (`REN-H05`).
        let mut accel = AccelStructureManager::new();
        let static_blas = accel.register_static_blas(1_000);
        let skin_blas = accel.register_skinned_blas(500);
        assert!(accel.total_vram_saved_by_compaction() > 30_000);
        assert!(accel.queue_skinned_refit(skin_blas));
        let (epoch, refitted) = accel.build_frame_tlas(&[
            TlasInstance {
                blas: static_blas,
                world_from_local: Mat4::IDENTITY,
                instance_custom_index: 0,
                mask: 0xFF,
            },
            TlasInstance {
                blas: skin_blas,
                world_from_local: Mat4::IDENTITY,
                instance_custom_index: 1,
                mask: 0xFF,
            },
        ]);
        assert_eq!((epoch, refitted), (1, 1));

        // 3. Unbiased Spatiotemporal `RestirReservoir` + `M <= 20` cap + `WorldRadianceCache` (`REN-H02`..`REN-H04`).
        let mut rng = DeterministicRng::new(0x1234_5678);
        let mut res_a = RestirReservoir::new();
        for i in 0..30 {
            let sample = RestirSample {
                emitter_position: Vec3::new(i as f32, 3.0, 0.0),
                radiance: Vec3::new(10.0, 8.0, 6.0),
                target_pdf: 2.5,
            };
            let _ = res_a.update(sample, 2.5 / 0.1, &mut rng);
        }
        res_a.clamp_confidence(20);
        assert_eq!(res_a.confidence_m, 20);
        let lit_a = res_a.finalize_weight();
        assert!(lit_a.x > 1.0);

        let mut res_b = RestirReservoir::new();
        res_b.merge_reservoir(&res_a, 2.5, &mut rng);
        res_b.clamp_confidence(20);
        let lit_b = res_b.finalize_weight();
        assert!(lit_b.x > 1.0);

        let mut gi_cache = WorldRadianceCache::new(2.0);
        gi_cache.inject_radiance(Vec3::new(1.2, 0.5, -3.1), Vec3::new(0.8, 0.6, 0.4));
        assert!((gi_cache.query_irradiance(Vec3::new(1.5, 0.9, -3.5)).x - 0.8).abs() < 1e-4);
    }

    #[test]
    fn sh_probes_clustered_froxels_vsm_dirty_pages_and_quality_scalars_work_cleanly() {
        use monorok_core::Vec3;

        let q = RenderQualitySettings {
            internal_resolution_scale: 0.67,
            tonemap_operator: TonemapOperator::AcesFitted,
            ..RenderQualitySettings::default()
        };
        let (rw, rh) = q.scaled_render_extent(3840, 2160);
        assert_eq!((rw, rh), (2573, 1447));

        let ev = compute_auto_exposure_ev100(&[12.0, 16.0, 18.0, 20.0, 250.0]);
        let ldr = apply_tonemap(Vec3::new(4.0, 2.0, 1.0), ev, q.tonemap_operator);
        assert!(ldr.x > 0.0 && ldr.x <= 1.0);

        let sky = evaluate_sky_and_aerial_fog(
            Vec3::new(0.0, 0.2, -1.0),
            Vec3::new(0.0, -0.4, -0.9),
            120.0,
            5.0,
            0.004,
        );
        assert!(sky.z > 0.2);

        let mut probe = ShProbe9::default();
        probe.accumulate_directional(Vec3::Y, Vec3::new(2.0, 2.0, 2.0));
        assert!(probe.evaluate_irradiance(Vec3::Y).x > probe.evaluate_irradiance(-Vec3::Y).x);

        let mut froxels = ClusteredLightGrid::new(4, 4, 8, 0.1, 100.0);
        let assigned = froxels.assign_lights(&[PunctualLight {
            view_space_pos: Vec3::new(0.0, 0.0, -10.0),
            radius_m: 3.0,
            lumens: 800.0,
        }]);
        assert!(assigned > 0);

        let mut vsm = VirtualShadowMapCache::new(128, 256.0, 512);
        let p = vsm.request_page(64, 64).unwrap();
        assert!(p.dirty);
        vsm.mark_clean(64, 64);
        assert_eq!(vsm.invalidate_world_sphere(Vec3::ZERO, 2.5), 1);
    }

    #[test]
    fn fsr_temporal_upscaler_clips_ghosting_and_post_process_stack_applies_bloom_dof_lut() {
        use monorok_core::{Vec2, Vec3};

        // 1. Upscale 8x8 -> 16x16 with YCoCg ghosting rejection (`REN-M06`).
        let mut fsr = FsrTemporalUpscaler::new(16, 16);
        let bright_frame = vec![Vec3::new(10.0, 8.0, 6.0); 64];
        let dark_frame = vec![Vec3::new(0.2, 0.2, 0.2); 64];
        let zero_mv = vec![Vec2::ZERO; 64];

        let up1 = fsr.upscale_frame(&UpscaleInput {
            render_width: 8,
            render_height: 8,
            linear_hdr: &bright_frame,
            motion_vectors_uv: &zero_mv,
            jitter_offset_px: Vec2::new(0.25, -0.25),
            reset_history: true,
        });
        assert_eq!(up1.len(), 256);
        assert!(up1[120].x > 8.0);

        // Sudden disocclusion to uniform `0.2` must clip stale `10.0` history via 3x3 YCoCg AABB!
        let up2 = fsr.upscale_frame(&UpscaleInput {
            render_width: 8,
            render_height: 8,
            linear_hdr: &dark_frame,
            motion_vectors_uv: &zero_mv,
            jitter_offset_px: Vec2::new(-0.25, 0.25),
            reset_history: false,
        });
        assert!((up2[120].x - 0.2).abs() < 0.05);

        // 2. Full `PostProcessStack`: Bokeh DoF, Motion Blur, Dual-Kawase Bloom, AgX & 3D LUT (`REN-M07`).
        let mut hdr = vec![Vec3::splat(0.1); 64];
        hdr[3 * 8 + 3] = Vec3::new(18.0, 12.0, 4.0); // Emissive HDR sun/brazier pixel
        let mut depths = vec![25.0f32; 64]; // Out-of-focus background (`focus = 5.0`)
        depths[0] = 5.0; // In-focus foreground
        let mvs = vec![Vec2::new(0.03, 0.0); 64];

        let settings = PostProcessSettings {
            bloom_enabled: true,
            bloom_threshold: 1.0,
            bloom_intensity: 0.25,
            bloom_levels: 2,
            dof_enabled: true,
            focus_distance_m: 5.0,
            aperture_f_stops: 1.8,
            focal_length_mm: 50.0,
            max_coc_px: 3.0,
            motion_blur_enabled: true,
            shutter_scale: 0.5,
            motion_blur_taps: 5,
            exposure_ev100: 1.0,
            tonemap: TonemapOperator::AgX,
        };
        assert!(compute_coc_radius_px(5.0, &settings) < 1e-4);
        assert!(compute_coc_radius_px(25.0, &settings) > 1.0);

        let stack = PostProcessStack::new(
            settings,
            ColorGradingLut3D::cinematic_warm_contrast(1.15, 0.5),
        );
        let ldr = stack.evaluate(8, 8, &hdr, &depths, &mvs);
        assert_eq!(ldr.len(), 64);
        // Neighboring pixel `(4, 3)` receives Dual-Kawase bloom + bokeh + motion blur energy!
        assert!(ldr[3 * 8 + 4].x > ldr[0].x);
        assert!(ldr.iter().all(|c| c.x >= 0.0 && c.x <= 1.0));

        // 3. Asymmetric temporal eye-adaptation (`brighten` faster than `darken`).
        let step_bright = adapt_exposure_ev100_temporal(4.0, 14.0, 4.0, 1.0, 0.25);
        let step_dark = adapt_exposure_ev100_temporal(14.0, 4.0, 4.0, 1.0, 0.25);
        assert!((step_bright - 4.0) > (14.0 - step_dark));
    }

    #[test]
    fn render_extract_interpolates_subtick_transforms_and_resolves_shaders_dir() {
        use monorok_ecs::{PreviousTransform, Renderable, Transform};

        let mut world = World::new();
        let e = world.spawn();
        world
            .previous_transforms
            .insert(e, PreviousTransform(Transform::from_xyz(0.0, 2.0, 0.0)));
        world
            .transforms
            .insert(e, Transform::from_xyz(10.0, 4.0, -6.0));
        world.renderables.insert(
            e,
            Renderable {
                meshlet_asset_id: 3,
                material_slot: 1,
                visible: true,
                culled: false,
                cast_shadows: true,
            },
        );

        let mut packet = RenderExtractPacket::default();
        packet.extract_from_world(&world, 0.5);
        assert_eq!(packet.instances.len(), 1);
        let inst = &packet.instances[0];
        assert!((inst.world_from_local.cols[3][0] - 5.0).abs() < 1e-4);
        assert!((inst.world_from_local.cols[3][1] - 3.0).abs() < 1e-4);
        assert!((inst.prev_world_from_local.cols[3][0] - 0.0).abs() < 1e-4);
        assert!(engine_shaders_dir().join("pbr_gi_post.slang").is_file());
    }
}
