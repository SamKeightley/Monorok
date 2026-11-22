//! `HighEnd`-tier (`M4`) virtualized geometry DAG (`REN-H01`), dynamic ray-tracing `BLAS`/`TLAS`
//! lifecycle (`REN-H05`), world-space GI radiance cache (`REN-H02`), and unbiased spatiotemporal
//! `ReSTIR` reservoir resampling (`REN-H03`, `REN-H04`).

use std::collections::BTreeMap;

use monorok_core::{DeterministicRng, Mat4, Vec3};

// ============================================================================
// Virtualized Geometry Meshlet DAG & Continuous Crack-Free LOD (`REN-H01`)
// ============================================================================

/// GPU-uploadable 32-byte DAG node matching `struct GpuDagNode` in `shaders/dag_lod_select.slang`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuDagNode {
    pub center: Vec3,
    pub max_self_error: f32,
    pub parent_center: Vec3,
    pub min_parent_error: f32,
}

/// Hierarchical meshlet cluster node with monotonic parent/child simplification error (`REN-H01`).
#[derive(Clone, Debug, PartialEq)]
pub struct MeshletDagNode {
    pub id: u32,
    pub lod_level: u8,
    pub center: Vec3,
    pub radius: f32,
    pub max_self_error: f32,
    pub parent_center: Vec3,
    pub min_parent_error: f32,
    pub children: Vec<u32>,
}

/// Output of [`MeshletLodDag::select_lod_cut`] partitioning clusters between hardware Mesh Shaders
/// and compute software micro-triangle rasterization (`REN-H01`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LodCutSelection {
    pub hw_mesh_shader_nodes: Vec<u32>,
    pub sw_compute_raster_nodes: Vec<u32>,
}

/// Hierarchical meshlet DAG guaranteeing crack-free LOD transitions via monotonic error bounds (`REN-H01`).
#[derive(Clone, Debug, Default)]
pub struct MeshletLodDag {
    nodes: Vec<MeshletDagNode>,
}

impl MeshletLodDag {
    /// Builds a bottom-up binary/quad LOD hierarchy from base (`LOD 0`) meshlet bounding spheres.
    #[must_use]
    pub fn build_from_leaf_bounds(leaves: &[(Vec3, f32)]) -> Self {
        if leaves.is_empty() {
            return Self { nodes: Vec::new() };
        }
        let mut nodes: Vec<MeshletDagNode> = leaves
            .iter()
            .enumerate()
            .map(|(idx, &(center, radius))| MeshletDagNode {
                id: idx as u32,
                lod_level: 0,
                center,
                radius: radius.max(1e-3),
                max_self_error: 0.0,
                parent_center: center,
                min_parent_error: f32::MAX,
                children: Vec::new(),
            })
            .collect();

        let mut current_layer: Vec<u32> = (0..nodes.len() as u32).collect();
        let mut lod_level = 1u8;

        while current_layer.len() > 1 {
            let mut next_layer = Vec::with_capacity(current_layer.len().div_ceil(2));
            for group in current_layer.chunks(2) {
                let mut avg_center = Vec3::ZERO;
                for &cid in group {
                    avg_center += nodes[cid as usize].center;
                }
                avg_center = avg_center / (group.len() as f32);

                let mut merged_radius = 1e-3_f32;
                let mut max_child_err = 0.0_f32;
                for &cid in group {
                    let c = &nodes[cid as usize];
                    merged_radius = merged_radius.max(c.center.distance(avg_center) + c.radius);
                    max_child_err = max_child_err.max(c.max_self_error);
                }
                // Strictly monotonic simplification error ensures seamless crack-free cuts (`REN-H01`).
                let parent_err =
                    (max_child_err + merged_radius * 0.04 * f32::from(lod_level)).max(1e-4);

                let parent_id = nodes.len() as u32;
                for &cid in group {
                    nodes[cid as usize].parent_center = avg_center;
                    nodes[cid as usize].min_parent_error = parent_err;
                }
                nodes.push(MeshletDagNode {
                    id: parent_id,
                    lod_level,
                    center: avg_center,
                    radius: merged_radius,
                    max_self_error: parent_err,
                    parent_center: avg_center,
                    min_parent_error: f32::MAX,
                    children: group.to_vec(),
                });
                next_layer.push(parent_id);
            }
            current_layer = next_layer;
            lod_level = lod_level.saturating_add(1);
        }

        Self { nodes }
    }

    #[must_use]
    pub fn nodes(&self) -> &[MeshletDagNode] {
        &self.nodes
    }

    /// Exports `#[repr(C)]` [`GpuDagNode`] records for `shaders/dag_lod_select.slang`.
    #[must_use]
    pub fn to_gpu_nodes(&self) -> Vec<GpuDagNode> {
        self.nodes
            .iter()
            .map(|n| GpuDagNode {
                center: n.center,
                max_self_error: n.max_self_error,
                parent_center: n.parent_center,
                min_parent_error: n.min_parent_error,
            })
            .collect()
    }

    /// Evaluates the monotonic DAG cut for `camera_pos` and classifies micro-clusters (`< 2 px`)
    /// into the software compute rasterizer (`REN-H01`).
    #[must_use]
    pub fn select_lod_cut(
        &self,
        camera_pos: Vec3,
        max_error_radians: f32,
        viewport_height_px: f32,
        fov_y_rad: f32,
    ) -> LodCutSelection {
        let mut out = LodCutSelection::default();
        let focal_px = (viewport_height_px * 0.5) / (fov_y_rad * 0.5).tan().max(1e-4);

        for node in &self.nodes {
            let dist_self = node.center.distance(camera_pos).max(1e-3);
            let dist_parent = node.parent_center.distance(camera_pos).max(1e-3);
            let self_err = node.max_self_error / dist_self;
            let parent_err = if node.min_parent_error >= f32::MAX * 0.5 {
                f32::MAX
            } else {
                node.min_parent_error / dist_parent
            };

            if self_err <= max_error_radians && parent_err > max_error_radians {
                let projected_diameter_px = (2.0 * node.radius / dist_self) * focal_px;
                if projected_diameter_px < 2.0 {
                    out.sw_compute_raster_nodes.push(node.id);
                } else {
                    out.hw_mesh_shader_nodes.push(node.id);
                }
            }
        }
        out
    }
}

// ============================================================================
// Ray-Tracing Acceleration Structure (`BLAS` / `TLAS`) Manager (`REN-H05`)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BlasId(pub u32);

#[derive(Clone, Debug, PartialEq)]
pub struct BlasRecord {
    pub id: BlasId,
    pub dynamic_deformable: bool,
    pub uncompacted_bytes: u64,
    pub compacted_bytes: u64,
    pub refit_generation: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TlasInstance {
    pub blas: BlasId,
    pub world_from_local: Mat4,
    pub instance_custom_index: u32,
    pub mask: u8,
}

/// Manages compacted static `BLAS` allocations, fast skinned-mesh `BLAS` refits, and per-frame
/// `TLAS` builds (`REN-H05`).
#[derive(Clone, Debug, Default)]
pub struct AccelStructureManager {
    blas_list: Vec<BlasRecord>,
    pending_refits: Vec<BlasId>,
    active_tlas: Vec<TlasInstance>,
    tlas_build_epoch: u64,
}

impl AccelStructureManager {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            blas_list: Vec::new(),
            pending_refits: Vec::new(),
            active_tlas: Vec::new(),
            tlas_build_epoch: 0,
        }
    }

    /// Registers a static mesh `BLAS` and applies post-build memory compaction (`REN-H05`).
    pub fn register_static_blas(&mut self, triangle_count: u32) -> BlasId {
        let id = BlasId(self.blas_list.len() as u32);
        let raw_bytes = u64::from(triangle_count.max(1)) * 96;
        let compacted = (raw_bytes * 55) / 100;
        self.blas_list.push(BlasRecord {
            id,
            dynamic_deformable: false,
            uncompacted_bytes: raw_bytes,
            compacted_bytes: compacted.max(64),
            refit_generation: 0,
        });
        id
    }

    /// Registers a deformable skinned-mesh `BLAS` supporting fast per-frame refits (`REN-H05`).
    pub fn register_skinned_blas(&mut self, triangle_count: u32) -> BlasId {
        let id = BlasId(self.blas_list.len() as u32);
        let raw_bytes = u64::from(triangle_count.max(1)) * 112;
        self.blas_list.push(BlasRecord {
            id,
            dynamic_deformable: true,
            uncompacted_bytes: raw_bytes,
            compacted_bytes: raw_bytes,
            refit_generation: 1,
        });
        id
    }

    pub fn queue_skinned_refit(&mut self, id: BlasId) -> bool {
        let Some(rec) = self.blas_list.get_mut(id.0 as usize) else {
            return false;
        };
        if !rec.dynamic_deformable {
            return false;
        }
        rec.refit_generation += 1;
        if !self.pending_refits.contains(&id) {
            self.pending_refits.push(id);
        }
        true
    }

    /// Flushes queued `BLAS` refits and rebuilds the active top-level `TLAS` (`REN-H05`).
    pub fn build_frame_tlas(&mut self, instances: &[TlasInstance]) -> (u64, usize) {
        let refitted = self.pending_refits.len();
        self.pending_refits.clear();
        self.active_tlas.clear();
        self.active_tlas.extend_from_slice(instances);
        self.tlas_build_epoch += 1;
        (self.tlas_build_epoch, refitted)
    }

    #[must_use]
    pub fn total_vram_saved_by_compaction(&self) -> u64 {
        self.blas_list
            .iter()
            .map(|b| b.uncompacted_bytes.saturating_sub(b.compacted_bytes))
            .sum()
    }
}

// ============================================================================
// Spatiotemporal `ReSTIR` Reservoir & World-Space GI Cache (`REN-H02`..`REN-H04`)
// ============================================================================

/// GPU-uploadable 32-byte light candidate matching `struct GpuLightCandidate` in `shaders/restir_di_gi.slang`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuLightCandidate {
    pub position: Vec3,
    pub intensity_lumens: f32,
    pub radiance_color: Vec3,
    pub surface_roughness: f32,
}

/// Candidate direct or indirect light path sample stored inside a [`RestirReservoir`] (`REN-H04`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RestirSample {
    pub emitter_position: Vec3,
    pub radiance: Vec3,
    pub target_pdf: f32,
}

/// Streaming Weighted Reservoir Sampler (`WRS`) supporting unbiased spatial & temporal reuse (`REN-H04`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RestirReservoir {
    pub selected: RestirSample,
    pub weight_sum: f32,
    pub confidence_m: u32,
    pub contribution_weight: f32,
}

impl RestirReservoir {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            selected: RestirSample {
                emitter_position: Vec3::ZERO,
                radiance: Vec3::ZERO,
                target_pdf: 0.0,
            },
            weight_sum: 0.0,
            confidence_m: 0,
            contribution_weight: 0.0,
        }
    }

    /// Streams one candidate with RIS weight `ris_weight = target_pdf / source_pdf` (`REN-H04`).
    pub fn update(
        &mut self,
        sample: RestirSample,
        ris_weight: f32,
        rng: &mut DeterministicRng,
    ) -> bool {
        let w = ris_weight.max(0.0);
        self.weight_sum += w;
        self.confidence_m = self.confidence_m.saturating_add(1);
        if self.weight_sum > 0.0 && rng.next_f32_unit() * self.weight_sum <= w {
            self.selected = sample;
            return true;
        }
        false
    }

    /// Caps temporal history length (`M <= max_m`, typically `20`) to prevent fireflies/lag (`REN-H04`).
    pub fn clamp_confidence(&mut self, max_m: u32) {
        let cap = max_m.max(1);
        if self.confidence_m > cap {
            let scale = (cap as f32) / (self.confidence_m as f32);
            self.weight_sum *= scale;
            self.confidence_m = cap;
        }
    }

    /// Finalizes unbiased RIS contribution weight `W = w_sum / (M * p_hat)` (`REN-H04`).
    pub fn finalize_weight(&mut self) -> Vec3 {
        if self.selected.target_pdf > 1e-6 && self.confidence_m > 0 {
            self.contribution_weight =
                self.weight_sum / ((self.confidence_m as f32) * self.selected.target_pdf);
            self.selected.radiance * self.contribution_weight
        } else {
            self.contribution_weight = 0.0;
            Vec3::ZERO
        }
    }

    /// Combines a neighbor/temporal `other` reservoir re-evaluated at `target_pdf_at_self` (`REN-H04`).
    pub fn merge_reservoir(
        &mut self,
        other: &Self,
        target_pdf_at_self: f32,
        rng: &mut DeterministicRng,
    ) {
        if other.confidence_m == 0 || other.contribution_weight <= 0.0 {
            return;
        }
        let prev_m = self.confidence_m;
        let shifted = RestirSample {
            emitter_position: other.selected.emitter_position,
            radiance: other.selected.radiance,
            target_pdf: target_pdf_at_self,
        };
        let merged_w = target_pdf_at_self * other.contribution_weight * (other.confidence_m as f32);
        let _ = self.update(shifted, merged_w, rng);
        self.confidence_m = prev_m.saturating_add(other.confidence_m);
    }
}

/// World-space spatial hash radiance cache storing multi-bounce diffuse GI (`REN-H02`).
#[derive(Clone, Debug)]
pub struct WorldRadianceCache {
    cell_size_m: f32,
    cells: BTreeMap<(i32, i32, i32), (Vec3, u32)>,
}

impl Default for WorldRadianceCache {
    fn default() -> Self {
        Self::new(2.0)
    }
}

impl WorldRadianceCache {
    #[must_use]
    pub fn new(cell_size_m: f32) -> Self {
        Self {
            cell_size_m: cell_size_m.max(0.25),
            cells: BTreeMap::new(),
        }
    }

    fn quantize_cell(&self, world_pos: Vec3) -> (i32, i32, i32) {
        let inv = 1.0 / self.cell_size_m;
        (
            (world_pos.x * inv).floor() as i32,
            (world_pos.y * inv).floor() as i32,
            (world_pos.z * inv).floor() as i32,
        )
    }

    /// Injects diffuse bounce radiance into the quantized world-space cell with temporal EMA (`REN-H02`).
    pub fn inject_radiance(&mut self, world_pos: Vec3, radiance: Vec3) {
        let key = self.quantize_cell(world_pos);
        self.cells
            .entry(key)
            .and_modify(|(accum, count)| {
                let n = (*count + 1).min(32);
                let alpha = 1.0 / (n as f32);
                *accum = accum.lerp(radiance, alpha);
                *count = n;
            })
            .or_insert((radiance, 1));
    }

    #[must_use]
    pub fn query_irradiance(&self, world_pos: Vec3) -> Vec3 {
        self.cells
            .get(&self.quantize_cell(world_pos))
            .map_or(Vec3::ZERO, |&(rad, _)| rad)
    }
}
