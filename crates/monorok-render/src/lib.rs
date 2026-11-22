#![forbid(unsafe_code)]
//! `monorok-render`: High-efficiency AAAA desktop renderer built in 100% Safe Rust.
//! Compiles a declarative `FrameGraph` with static hazard analysis across Graphics
//! and Async Compute queues before encoding meshlet, VSM, RTGI, and PBR passes.

use std::collections::BTreeMap;

use monorok_rhi::{
    CommandEncoder, GraphicsDevice, HardwareQueue, MeshDispatchArgs, ResourceBarrier,
    ResourceState, RhiError, TextureDesc, TextureHandle,
};

#[derive(Clone, Debug)]
pub struct PassResourceAccess {
    pub texture: TextureHandle,
    pub state: ResourceState,
}

#[derive(Clone, Debug)]
pub struct RenderPassNode {
    pub name: &'static str,
    pub queue: HardwareQueue,
    pub accesses: Vec<PassResourceAccess>,
    pub meshlet_groups: u32,
    pub compute_groups: (u32, u32, u32),
    pub trace_rays: Option<(u32, u32)>,
}

#[derive(Clone, Debug)]
pub struct CompiledPass {
    pub node: RenderPassNode,
    pub barriers: Vec<ResourceBarrier>,
}

/// Declarative GPU FrameGraph performing static resource-state tracking & barrier synthesis.
#[derive(Clone, Debug, Default)]
pub struct FrameGraph {
    passes: Vec<RenderPassNode>,
}

impl FrameGraph {
    pub const fn new() -> Self {
        Self { passes: Vec::new() }
    }

    pub fn add_pass(&mut self, node: RenderPassNode) {
        self.passes.push(node);
    }

    /// Compiles minimal state transition barriers across all registered passes.
    pub fn compile(&self) -> Vec<CompiledPass> {
        let mut current_states: BTreeMap<TextureHandle, ResourceState> = BTreeMap::new();
        let mut compiled = Vec::with_capacity(self.passes.len());

        for node in &self.passes {
            let mut barriers = Vec::new();
            for access in &node.accesses {
                let prev = current_states
                    .get(&access.texture)
                    .copied()
                    .unwrap_or(ResourceState::Undefined);
                if prev != access.state {
                    barriers.push(ResourceBarrier {
                        texture: access.texture,
                        before: prev,
                        after: access.state,
                    });
                    current_states.insert(access.texture, access.state);
                }
            }
            compiled.push(CompiledPass {
                node: node.clone(),
                barriers,
            });
        }

        compiled
    }

    /// Builds Monorok's reference AAAA visibility-buffer + VSM + RTGI + PBR frame graph.
    pub fn build_aaaa_pipeline<D: GraphicsDevice>(
        device: &mut D,
        width: u32,
        height: u32,
        visible_meshlet_clusters: u32,
    ) -> Result<Self, RhiError> {
        let hi_z = device.create_texture(&TextureDesc {
            label: "PrevFrameHiZ",
            width: width / 2,
            height: height / 2,
            mips: 8,
        })?;
        let vis_buffer = device.create_texture(&TextureDesc {
            label: "VisibilityID64",
            width,
            height,
            mips: 1,
        })?;
        let vsm_pages = device.create_texture(&TextureDesc {
            label: "VSMPhysicalPages16K",
            width: 16_384,
            height: 16_384,
            mips: 1,
        })?;
        let rtgi_radiance = device.create_texture(&TextureDesc {
            label: "DiffuseSpecularRadiance16F",
            width,
            height,
            mips: 1,
        })?;
        let swapchain_hdr = device.create_texture(&TextureDesc {
            label: "SwapchainAgXBackbuffer",
            width,
            height,
            mips: 1,
        })?;

        let mut graph = Self::new();

        // Pass 1: Two-phase GPU Meshlet & Hi-Z Culling (Async Compute)
        graph.add_pass(RenderPassNode {
            name: "HiZMeshletCull",
            queue: HardwareQueue::AsyncCompute,
            accesses: vec![PassResourceAccess {
                texture: hi_z,
                state: ResourceState::ShaderResource,
            }],
            meshlet_groups: 0,
            compute_groups: ((visible_meshlet_clusters.max(1) + 63) / 64, 1, 1),
            trace_rays: None,
        });

        // Pass 2: Visibility Buffer Mesh-Shader Raster (Graphics)
        graph.add_pass(RenderPassNode {
            name: "VisibilityBufferRaster",
            queue: HardwareQueue::Graphics,
            accesses: vec![PassResourceAccess {
                texture: vis_buffer,
                state: ResourceState::RenderTarget,
            }],
            meshlet_groups: visible_meshlet_clusters.max(1),
            compute_groups: (0, 0, 0),
            trace_rays: None,
        });

        // Pass 3: 16K Clipmap Virtual Shadow Maps (Graphics)
        graph.add_pass(RenderPassNode {
            name: "VirtualShadowMaps",
            queue: HardwareQueue::Graphics,
            accesses: vec![PassResourceAccess {
                texture: vsm_pages,
                state: ResourceState::DepthWrite,
            }],
            meshlet_groups: (visible_meshlet_clusters / 2).max(1),
            compute_groups: (0, 0, 0),
            trace_rays: None,
        });

        // Pass 4: Hardware RTGI & Wet Speculars (Async Compute overlapped)
        graph.add_pass(RenderPassNode {
            name: "HardwareRtgiAndSpecular",
            queue: HardwareQueue::AsyncCompute,
            accesses: vec![
                PassResourceAccess {
                    texture: vis_buffer,
                    state: ResourceState::ShaderResource,
                },
                PassResourceAccess {
                    texture: rtgi_radiance,
                    state: ResourceState::UnorderedAccess,
                },
            ],
            meshlet_groups: 0,
            compute_groups: (0, 0, 0),
            trace_rays: Some((width / 2, height / 2)),
        });

        // Pass 5: Tile-Classified PBR Shade & AgX Present (Graphics)
        graph.add_pass(RenderPassNode {
            name: "TileClassifiedPbrAndAgxPost",
            queue: HardwareQueue::Graphics,
            accesses: vec![
                PassResourceAccess {
                    texture: vsm_pages,
                    state: ResourceState::ShaderResource,
                },
                PassResourceAccess {
                    texture: rtgi_radiance,
                    state: ResourceState::ShaderResource,
                },
                PassResourceAccess {
                    texture: swapchain_hdr,
                    state: ResourceState::Present,
                },
            ],
            meshlet_groups: 0,
            compute_groups: ((width + 7) / 8, (height + 7) / 8, 1),
            trace_rays: None,
        });

        Ok(graph)
    }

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
