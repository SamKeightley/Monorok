//! Backend-agnostic CPU frame preparation (`PreparedCameraBasis`, dense `MeshCullMetaTable`,
//! parallel `PreparedFrameScene` extraction + SIMD8 frustum culling + `inverse_transpose_3x3_rows`,
//! punctual light gather, `Canvas2D` / `SpriteBatcher` / `UiTree` GPU batch encoding, and
//! `GpuFrameUniforms` packing) shared across Vulkan 1.3 (`WindowedPersistentGpuCache`),
//! DirectX 12 Ultimate (`Dx12PersistentGpuCache`), and Apple Metal 3 (`REN-007`, `GEN-008`).

use std::collections::BTreeMap;
use std::sync::{Arc, Condvar, Mutex};

use monorok_2d::{
    encode_msdf_glyphs_bytes_into, encode_ui_quads_bytes_into, Canvas2D, GpuMsdfGlyphCmd,
    GpuUiQuadCmd, MsdfGlyphAtlas, SpriteBatcher,
};
use monorok_ecs::{Entity, Transform, WindShear, World};
use monorok_math::{Mat4, Vec3};
use monorok_rhi::{GpuFrameUniforms, GpuPunctualLight, GpuRtMeshInstance};
use monorok_scene::{DirectGpuInstanceDesc, EngineAssetStore, SceneEnvironment};
use monorok_ui::{append_ui_gpu_batches_into, UiTree};

use crate::frustum_cull::{cull_spheres_perspective_simd8, transform_local_sphere};

/// Maximum low mesh ID stored directly in the dense `O(1)` [`MeshCullMetaTable`] array (`<= 65_536`).
/// Reserved high mesh IDs (`0x7FFF_xxxx` for terrain/foliage/VFX) fall back to a compact `BTreeMap`.
pub const MESH_SLOT_DENSE_LIMIT: usize = 65_536;

/// Maximum inline LOD steps stored directly inside [`MeshCullMeta`].
pub const MAX_INLINE_LOD_STEPS: usize = 4;

/// Default ECS candidate threshold above which [`PreparedFrameScene`] fans out entity extraction,
/// SIMD8 5-plane frustum culling, `3×4` matrix packing, and `inverse_transpose_3x3_rows` across
/// [`monorok_core::global_job_pool`].
pub const DEFAULT_PARALLEL_PREP_THRESHOLD: usize = 128;

const MAX_PREP_WORKER_CHUNKS: usize = 8;

/// Row-major identity `3×4` affine matrix.
pub const IDENTITY_3X4: [[f32; 4]; 3] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
];

/// Cached static entity transform entry: `(entity_generation, changed_tick, transform, world_3x4)`.
pub type Static3x4CacheEntry = (u32, u64, Transform, [[f32; 4]; 3]);

/// Compact inline LOD threshold mapping `camera_distance_m >= min_distance_m` to a GPU mesh slot.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MeshLodSlotStep {
    pub min_distance_m: f32,
    pub target_slot: u32,
}

/// Dense per-mesh culling, GPU-skinning, and LOD metadata stored in [`MeshCullMetaTable`].
///
/// Updated only when meshes are registered, appended, or mutated, eliminating the 3 per-entity
/// `BTreeMap` lookups (`mesh_bounding_sphere`, `gpu_skin_stream`, `resolve_mesh_lod`) on the
/// per-frame extraction hot path.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshCullMeta {
    pub gpu_slot: u32,
    pub local_center: Vec3,
    pub local_radius: f32,
    pub has_gpu_skin_stream: bool,
    pub has_lod_chain: bool,
    pub lod_count: u8,
    pub lod_steps: [MeshLodSlotStep; MAX_INLINE_LOD_STEPS],
}

impl Default for MeshCullMeta {
    fn default() -> Self {
        Self::EMPTY
    }
}

impl MeshCullMeta {
    pub const EMPTY: Self = Self {
        gpu_slot: u32::MAX,
        local_center: Vec3::ZERO,
        local_radius: 1.0,
        has_gpu_skin_stream: false,
        has_lod_chain: false,
        lod_count: 0,
        lod_steps: [MeshLodSlotStep {
            min_distance_m: 0.0,
            target_slot: 0,
        }; MAX_INLINE_LOD_STEPS],
    };

    #[inline]
    #[must_use]
    pub const fn is_registered(&self) -> bool {
        self.gpu_slot != u32::MAX
    }

    #[inline]
    #[must_use]
    pub fn effective_cull_radius(&self) -> f32 {
        if self.has_gpu_skin_stream {
            self.local_radius + 1.75
        } else {
            self.local_radius
        }
    }

    #[inline]
    #[must_use]
    pub fn resolve_inline_lod_slot(&self, camera_distance_m: f32) -> (u32, bool) {
        let mut chosen = self.gpu_slot;
        let count = (self.lod_count as usize).min(MAX_INLINE_LOD_STEPS);
        for step in &self.lod_steps[..count] {
            if camera_distance_m >= step.min_distance_m {
                chosen = step.target_slot;
            }
        }
        (chosen, chosen != self.gpu_slot)
    }
}

/// Hybrid dense/sparse mesh metadata table indexed by low mesh ID (`< 65_536`) in `O(1)` with a
/// compact `BTreeMap` fallback for reserved high IDs (`0x7FFF_xxxx`).
#[derive(Clone, Debug, Default)]
pub struct MeshCullMetaTable {
    dense: Vec<MeshCullMeta>,
    sparse: BTreeMap<u32, MeshCullMeta>,
}

impl MeshCullMetaTable {
    pub fn clear(&mut self) {
        self.dense.fill(MeshCullMeta::EMPTY);
        self.sparse.clear();
    }

    pub fn insert_meta(&mut self, mesh_id: u32, meta: MeshCullMeta) {
        let id_usize = mesh_id as usize;
        if id_usize < MESH_SLOT_DENSE_LIMIT {
            if id_usize >= self.dense.len() {
                self.dense.resize(id_usize + 1, MeshCullMeta::EMPTY);
            }
            self.dense[id_usize] = meta;
        } else {
            self.sparse.insert(mesh_id, meta);
        }
    }

    /// Registers `mesh_id -> gpu_slot` and snapshots its bounding sphere, skinning flag, and
    /// LOD-chain presence directly from `store`.
    pub fn insert_from_store(&mut self, mesh_id: u32, gpu_slot: u32, store: &EngineAssetStore) {
        let (local_center, local_radius) = store.mesh_bounding_sphere(mesh_id);
        let has_gpu_skin_stream = store.gpu_skin_stream(mesh_id).is_some();
        let has_lod_chain = store.resolve_mesh_lod(mesh_id, f32::INFINITY) != mesh_id;
        self.insert_meta(
            mesh_id,
            MeshCullMeta {
                gpu_slot,
                local_center,
                local_radius,
                has_gpu_skin_stream,
                has_lod_chain,
                lod_count: 0,
                lod_steps: [MeshLodSlotStep::default(); MAX_INLINE_LOD_STEPS],
            },
        );
    }

    /// Refreshes bounding sphere, skinning flag, and LOD-chain presence for an already-registered
    /// mesh (e.g. after deformable mesh mutation or skin stream attachment).
    pub fn refresh_from_store(&mut self, mesh_id: u32, store: &EngineAssetStore) {
        let Some(slot) = self.get_slot(mesh_id) else {
            return;
        };
        self.insert_from_store(mesh_id, slot, store);
    }

    /// Attaches sorted inline `(min_distance_m, target_slot)` LOD steps directly to `mesh_id`
    /// so distance LOD resolution runs in `O(1)` inside parallel workers without touching `store`.
    pub fn set_inline_lod_steps(&mut self, mesh_id: u32, steps: &[MeshLodSlotStep]) {
        let id_usize = mesh_id as usize;
        let entry = if id_usize < MESH_SLOT_DENSE_LIMIT {
            self.dense.get_mut(id_usize).filter(|m| m.is_registered())
        } else {
            self.sparse.get_mut(&mesh_id)
        };
        if let Some(meta) = entry {
            let count = steps.len().min(MAX_INLINE_LOD_STEPS);
            meta.lod_count = count as u8;
            meta.has_lod_chain = count > 0;
            for (dst, &src) in meta.lod_steps[..count].iter_mut().zip(&steps[..count]) {
                *dst = src;
            }
        }
    }

    #[inline]
    #[must_use]
    pub fn get(&self, mesh_id: u32) -> Option<&MeshCullMeta> {
        let id_usize = mesh_id as usize;
        if id_usize < MESH_SLOT_DENSE_LIMIT {
            self.dense.get(id_usize).filter(|m| m.is_registered())
        } else {
            self.sparse.get(&mesh_id)
        }
    }

    #[inline]
    #[must_use]
    pub fn get_slot(&self, mesh_id: u32) -> Option<u32> {
        self.get(mesh_id).map(|m| m.gpu_slot)
    }

    #[must_use]
    pub fn dense_len(&self) -> usize {
        self.dense.len()
    }

    #[must_use]
    pub fn sparse_len(&self) -> usize {
        self.sparse.len()
    }
}

/// Computes the 3 rows of the inverse-transpose normal matrix for a row-major `3×4` affine
/// transform (`fast-pathing identity & pure-translation matrices to skip 18 muls + div`).
#[inline]
#[must_use]
#[allow(clippy::float_cmp)]
pub fn inverse_transpose_3x3_rows(tr: [[f32; 4]; 3]) -> [[f32; 4]; 3] {
    let (a, b, c) = (tr[0][0], tr[0][1], tr[0][2]);
    let (d, e, f) = (tr[1][0], tr[1][1], tr[1][2]);
    let (g, h, i) = (tr[2][0], tr[2][1], tr[2][2]);
    if a == 1.0
        && b == 0.0
        && c == 0.0
        && d == 0.0
        && e == 1.0
        && f == 0.0
        && g == 0.0
        && h == 0.0
        && i == 1.0
    {
        return IDENTITY_3X4;
    }
    let c00 = e * i - f * h;
    let c01 = -(d * i - f * g);
    let c02 = d * h - e * g;
    let c10 = -(b * i - c * h);
    let c11 = a * i - c * g;
    let c12 = -(a * h - b * g);
    let c20 = b * f - c * e;
    let c21 = -(a * f - c * d);
    let c22 = a * e - b * d;
    let det = a * c00 + b * c01 + c * c02;
    if det.abs() < 1e-8 {
        return IDENTITY_3X4;
    }
    let inv_det = 1.0 / det;
    [
        [c00 * inv_det, c01 * inv_det, c02 * inv_det, 0.0],
        [c10 * inv_det, c11 * inv_det, c12 * inv_det, 0.0],
        [c20 * inv_det, c21 * inv_det, c22 * inv_det, 0.0],
    ]
}

#[inline]
#[must_use]
fn transform_to_3x4(tr: Transform) -> [[f32; 4]; 3] {
    let m = tr.to_matrix();
    [
        [m.cols[0][0], m.cols[1][0], m.cols[2][0], m.cols[3][0]],
        [m.cols[0][1], m.cols[1][1], m.cols[2][1], m.cols[3][1]],
        [m.cols[0][2], m.cols[1][2], m.cols[2][2], m.cols[3][2]],
    ]
}

/// Resolves a static entity's `3×4` world matrix from `cache`, recomputing and storing it on
/// generation, `changed_tick`, or value mismatch (`0` per-frame `to_matrix()` for static scenes).
#[inline]
pub fn resolve_static_3x4_cached(
    cache: &mut Vec<Static3x4CacheEntry>,
    entity: Entity,
    chg_tick: u64,
    interp_tr: Transform,
) -> [[f32; 4]; 3] {
    let ent_slot = entity.index as usize;
    let cached_hit = cache
        .get(ent_slot)
        .filter(|&&(cached_gen, tk, cached_tr, _)| {
            cached_gen == entity.generation && tk == chg_tick && cached_tr == interp_tr
        })
        .map(|&(_, _, _, mat)| mat);
    if let Some(mat) = cached_hit {
        return mat;
    }
    let mat = transform_to_3x4(interp_tr);
    if ent_slot != usize::MAX {
        if ent_slot >= cache.len() {
            cache.resize(
                ent_slot + 1,
                (u32::MAX, 0, Transform::IDENTITY, IDENTITY_3X4),
            );
        }
        cache[ent_slot] = (entity.generation, chg_tick, interp_tr, mat);
    }
    mat
}

/// Configuration for [`PreparedFrameScene::prepare`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FramePrepConfig {
    pub interpolation_alpha: f32,
    pub time_seconds: f32,
    pub max_instances: usize,
    pub reserved_terrain_capacity: usize,
    pub keep_rt_shadow_casters: bool,
    pub rt_shadow_cull_distance_m: f32,
    pub near_z: f32,
    pub parallel_threshold: usize,
    pub compute_normal_matrices: bool,
}

impl Default for FramePrepConfig {
    fn default() -> Self {
        Self {
            interpolation_alpha: 1.0,
            time_seconds: 0.0,
            max_instances: 8_192,
            reserved_terrain_capacity: 2_048,
            keep_rt_shadow_casters: true,
            rt_shadow_cull_distance_m: 55.0,
            near_z: 0.04,
            parallel_threshold: DEFAULT_PARALLEL_PREP_THRESHOLD,
            compute_normal_matrices: true,
        }
    }
}

const ENT_FLAG_CAST_SHADOWS: u8 = 1 << 0;
const ENT_FLAG_FORCE_OPAQUE: u8 = 1 << 1;
const ENT_FLAG_PARTICLE_POOL: u8 = 1 << 2;
const ENT_FLAG_HAS_LOD_CHAIN: u8 = 1 << 3;

#[derive(Clone, Copy)]
struct EntityPrepInput {
    entity: Entity,
    mesh_asset_id: u32,
    base_gpu_slot: u32,
    material_index: u32,
    flags: u8,
    lod_count: u8,
    lod_steps: [MeshLodSlotStep; MAX_INLINE_LOD_STEPS],
    local_center: Vec3,
    effective_radius: f32,
    curr_tr: Transform,
    prev_tr: Transform,
    chg_tick: u64,
    cached_static_3x4: Option<[[f32; 4]; 3]>,
    wind_shear: Option<WindShear>,
}

impl EntityPrepInput {
    #[inline]
    const fn cast_shadows(&self) -> bool {
        (self.flags & ENT_FLAG_CAST_SHADOWS) != 0
    }

    #[inline]
    const fn force_opaque(&self) -> bool {
        (self.flags & ENT_FLAG_FORCE_OPAQUE) != 0
    }

    #[inline]
    const fn is_particle_pool(&self) -> bool {
        (self.flags & ENT_FLAG_PARTICLE_POOL) != 0
    }

    #[inline]
    const fn has_lod_chain(&self) -> bool {
        (self.flags & ENT_FLAG_HAS_LOD_CHAIN) != 0
    }
}

#[derive(Clone, Copy)]
struct ChunkOutputInstance {
    instance: GpuRtMeshInstance,
    normal_rows: [[f32; 4]; 3],
    mesh_asset_id: u32,
    lod_distance_m: f32,
    needs_store_lod_lookup: bool,
    inline_lod_switched: bool,
}

#[derive(Default)]
struct ChunkWorkerScratch {
    inputs: Vec<EntityPrepInput>,
    spheres: Vec<[f32; 4]>,
    vis_flags: Vec<bool>,
    interp_trs: Vec<Transform>,
    out_instances: Vec<ChunkOutputInstance>,
    out_cache_updates: Vec<(u32, Static3x4CacheEntry)>,
    culled_count: u32,
}

#[derive(Clone, Copy)]
struct ChunkPrepParams {
    camera_eye: Vec3,
    basis: PreparedCameraBasis,
    alpha: f32,
    near_z: f32,
    keep_rt_shadow_casters: bool,
    rt_shadow_cull_distance_m: f32,
    compute_normal_matrices: bool,
}

#[allow(clippy::too_many_lines)]
fn process_chunk_scratch(scratch: &mut ChunkWorkerScratch, params: ChunkPrepParams) {
    let n = scratch.inputs.len();
    scratch.spheres.clear();
    scratch.spheres.reserve(n);
    scratch.interp_trs.clear();
    scratch.interp_trs.reserve(n);
    scratch.out_instances.clear();
    scratch.out_cache_updates.clear();
    scratch.culled_count = 0;

    for inp in &scratch.inputs {
        let interp_tr = if params.alpha >= 0.999_9 || inp.curr_tr == inp.prev_tr {
            inp.curr_tr
        } else {
            inp.prev_tr.interpolate(&inp.curr_tr, params.alpha)
        };
        let sph = if interp_tr == Transform::IDENTITY {
            [
                inp.local_center.x,
                inp.local_center.y,
                inp.local_center.z,
                inp.effective_radius,
            ]
        } else {
            transform_local_sphere(&interp_tr, inp.local_center, inp.effective_radius)
        };
        scratch.spheres.push(sph);
        scratch.interp_trs.push(interp_tr);
    }

    let _ = cull_spheres_perspective_simd8(
        &scratch.spheres,
        params.camera_eye,
        params.basis.forward,
        params.basis.right,
        params.basis.up,
        params.basis.tan_half_fov_y,
        params.basis.aspect,
        params.near_z,
        &mut scratch.vis_flags,
    );

    for idx in 0..n {
        let inp = scratch.inputs[idx];
        let sph = scratch.spheres[idx];
        let interp_tr = scratch.interp_trs[idx];
        let in_frustum =
            inp.is_particle_pool() || scratch.vis_flags.get(idx).copied().unwrap_or(true);
        let cam_dist = (Vec3::new(sph[0], sph[1], sph[2]) - params.camera_eye).length();
        let keep_rt_shadow = params.keep_rt_shadow_casters
            && inp.cast_shadows()
            && cam_dist <= params.rt_shadow_cull_distance_m + sph[3];
        if !in_frustum && !keep_rt_shadow {
            scratch.culled_count += 1;
            continue;
        }

        let (mut transform_3x4, mut prev_transform_3x4) =
            if interp_tr == Transform::IDENTITY && inp.prev_tr == Transform::IDENTITY {
                (IDENTITY_3X4, IDENTITY_3X4)
            } else if inp.prev_tr == interp_tr {
                let cur_3x4 = if let Some(hit) = inp.cached_static_3x4 {
                    hit
                } else {
                    let mat = transform_to_3x4(interp_tr);
                    scratch.out_cache_updates.push((
                        inp.entity.index,
                        (inp.entity.generation, inp.chg_tick, interp_tr, mat),
                    ));
                    mat
                };
                (cur_3x4, cur_3x4)
            } else {
                (transform_to_3x4(interp_tr), transform_to_3x4(inp.prev_tr))
            };

        if let Some(ws) = inp.wind_shear {
            transform_3x4 = ws.apply_to_3x4(transform_3x4, ws.shear_xz);
            prev_transform_3x4 = ws.apply_to_3x4(prev_transform_3x4, ws.prev_shear_xz);
        }

        let normal_rows = if params.compute_normal_matrices {
            inverse_transpose_3x3_rows(transform_3x4)
        } else {
            IDENTITY_3X4
        };

        let lod_distance_m = (cam_dist - sph[3]).max(0.0);
        let (mesh_index, inline_lod_switched, needs_store_lod_lookup) = if inp.lod_count > 0 {
            let mut chosen = inp.base_gpu_slot;
            let count = (inp.lod_count as usize).min(MAX_INLINE_LOD_STEPS);
            for step in &inp.lod_steps[..count] {
                if lod_distance_m >= step.min_distance_m {
                    chosen = step.target_slot;
                }
            }
            (chosen, chosen != inp.base_gpu_slot, false)
        } else {
            (inp.base_gpu_slot, false, inp.has_lod_chain())
        };

        scratch.out_instances.push(ChunkOutputInstance {
            instance: GpuRtMeshInstance {
                mesh_index,
                material_index: inp.material_index,
                custom_id: inp.entity.index.saturating_add(1),
                cast_shadows: inp.cast_shadows(),
                force_opaque: inp.force_opaque(),
                transform_3x4,
                prev_transform_3x4,
            },
            normal_rows,
            mesh_asset_id: inp.mesh_asset_id,
            lod_distance_m,
            needs_store_lod_lookup,
            inline_lod_switched,
        });
    }
}

struct LatchGuard<'a>(&'a (Mutex<usize>, Condvar));

impl Drop for LatchGuard<'_> {
    fn drop(&mut self) {
        let mut rem = match self.0 .0.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        *rem = rem.saturating_sub(1);
        if *rem == 0 {
            self.0 .1.notify_all();
        }
    }
}

/// Shared backend-agnostic CPU frame scene builder used by BOTH Vulkan 1.3
/// (`WindowedPersistentGpuCache`) and DirectX 12 Ultimate (`Dx12PersistentGpuCache`).
///
/// Combines:
/// - `O(1)` dense [`MeshCullMetaTable`] lookups (eliminating per-entity `BTreeMap` probes).
/// - 8-wide Safe SIMD (`F32x8`) 5-plane perspective frustum culling.
/// - Per-entity `static_3x4_cache` transform caching.
/// - Parallel chunk extraction + culling + `3×4` / `inverse_transpose_3x3_rows` matrix packing
///   across [`monorok_core::global_job_pool`] when entity count `>= parallel_threshold` (`128`),
///   merging chunks deterministically in canonical ascending `Entity.index` order with zero
///   per-frame `Vec` allocations once warmed up.
pub struct PreparedFrameScene {
    pub instances: Vec<GpuRtMeshInstance>,
    pub normal_matrices: Vec<[[f32; 4]; 3]>,
    pub direct_instances_scratch: Vec<DirectGpuInstanceDesc>,
    pub static_3x4_cache: Vec<Static3x4CacheEntry>,
    pub prev_time_seconds: Option<f32>,
    pub culled_instances: u32,
    pub lod_switches: u32,
    pub used_parallel: bool,
    raw_inputs_scratch: Vec<EntityPrepInput>,
    chunk_slots: Vec<Arc<Mutex<ChunkWorkerScratch>>>,
    sync_latch: Arc<(Mutex<usize>, Condvar)>,
}

impl Default for PreparedFrameScene {
    fn default() -> Self {
        Self::with_capacity(256)
    }
}

impl std::fmt::Debug for PreparedFrameScene {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PreparedFrameScene")
            .field("instances", &self.instances.len())
            .field("culled_instances", &self.culled_instances)
            .field("lod_switches", &self.lod_switches)
            .field("used_parallel", &self.used_parallel)
            .finish_non_exhaustive()
    }
}

impl PreparedFrameScene {
    #[must_use]
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            instances: Vec::with_capacity(cap),
            normal_matrices: Vec::with_capacity(cap),
            direct_instances_scratch: Vec::with_capacity(cap),
            static_3x4_cache: Vec::new(),
            prev_time_seconds: None,
            culled_instances: 0,
            lod_switches: 0,
            used_parallel: false,
            raw_inputs_scratch: Vec::with_capacity(cap),
            chunk_slots: Vec::with_capacity(MAX_PREP_WORKER_CHUNKS),
            sync_latch: Arc::new((Mutex::new(0), Condvar::new())),
        }
    }

    fn ensure_chunk_slots(&mut self, needed: usize) {
        while self.chunk_slots.len() < needed {
            self.chunk_slots
                .push(Arc::new(Mutex::new(ChunkWorkerScratch::default())));
        }
    }

    /// Extracts, SIMD8-frustum-culls, packs `3×4` + `inverse_transpose_3x3_rows` matrices, and
    /// appends direct terrain/foliage instances in deterministic canonical order.
    #[allow(clippy::too_many_lines)]
    pub fn prepare(
        &mut self,
        store: &EngineAssetStore,
        world: &World,
        mesh_meta: &MeshCullMetaTable,
        env: &SceneEnvironment,
        basis: &PreparedCameraBasis,
        config: FramePrepConfig,
    ) {
        self.instances.clear();
        self.normal_matrices.clear();
        self.raw_inputs_scratch.clear();
        self.culled_instances = 0;
        self.lod_switches = 0;
        self.used_parallel = false;

        let prev_time = self.prev_time_seconds.unwrap_or(config.time_seconds);
        self.prev_time_seconds = Some(config.time_seconds);
        store.emit_terrain_and_foliage_instances(
            env.camera_eye,
            basis.forward,
            config.time_seconds,
            prev_time,
            config.max_instances,
            &mut self.direct_instances_scratch,
        );
        let terrain_reserved = self
            .direct_instances_scratch
            .len()
            .min(config.reserved_terrain_capacity);
        let ecs_instance_cap = config.max_instances.saturating_sub(terrain_reserved);

        let mats_slice = store.materials();
        let max_mat = (mats_slice.len().saturating_sub(1)) as u32;
        let wind_shears = world.custom_column::<WindShear>();

        for (e, r) in world.renderables.iter() {
            if !r.visible || r.culled {
                continue;
            }
            let Some(&curr_tr) = world.transforms.get(e) else {
                continue;
            };
            let prev_tr = world.previous_transforms.get(e).map_or(curr_tr, |pt| pt.0);
            let meta = mesh_meta.get(r.meshlet_asset_id);
            let (
                base_gpu_slot,
                local_center,
                effective_radius,
                has_lod_chain,
                lod_count,
                lod_steps,
            ) = if let Some(m) = meta {
                (
                    m.gpu_slot,
                    m.local_center,
                    m.effective_cull_radius(),
                    m.has_lod_chain,
                    m.lod_count,
                    m.lod_steps,
                )
            } else {
                (
                    0,
                    Vec3::ZERO,
                    1.0,
                    false,
                    0,
                    [MeshLodSlotStep::default(); MAX_INLINE_LOD_STEPS],
                )
            };

            let mat_idx = r.material_slot.min(max_mat);
            let mat_opt = mats_slice.get(mat_idx as usize);
            let is_particle_pool = mat_opt.is_some_and(|mat| mat.particle_blend_mode != 0);
            let force_opaque =
                mat_opt.is_none_or(|mat| mat.alpha_cutoff <= 0.0 && mat.particle_blend_mode == 0);

            let (chg_tick, cached_static_3x4) = if prev_tr == curr_tr
                && curr_tr != Transform::IDENTITY
            {
                let tk = world.transforms.changed_tick(e).unwrap_or(u64::MAX);
                let hit = self
                    .static_3x4_cache
                    .get(e.index as usize)
                    .filter(|&&(cg, ctk, ctr, _)| cg == e.generation && ctk == tk && ctr == curr_tr)
                    .map(|&(_, _, _, mat)| mat);
                (tk, hit)
            } else {
                (u64::MAX, None)
            };

            let mut flags = 0u8;
            if r.cast_shadows {
                flags |= ENT_FLAG_CAST_SHADOWS;
            }
            if force_opaque {
                flags |= ENT_FLAG_FORCE_OPAQUE;
            }
            if is_particle_pool {
                flags |= ENT_FLAG_PARTICLE_POOL;
            }
            if has_lod_chain {
                flags |= ENT_FLAG_HAS_LOD_CHAIN;
            }

            self.raw_inputs_scratch.push(EntityPrepInput {
                entity: e,
                mesh_asset_id: r.meshlet_asset_id,
                base_gpu_slot,
                material_index: mat_idx,
                flags,
                lod_count,
                lod_steps,
                local_center,
                effective_radius,
                curr_tr,
                prev_tr,
                chg_tick,
                cached_static_3x4,
                wind_shear: wind_shears.and_then(|col| col.get(e)).copied(),
            });
        }

        let total_candidates = self.raw_inputs_scratch.len();
        let params = ChunkPrepParams {
            camera_eye: env.camera_eye,
            basis: *basis,
            alpha: config.interpolation_alpha.clamp(0.0, 1.0),
            near_z: config.near_z,
            keep_rt_shadow_casters: config.keep_rt_shadow_casters,
            rt_shadow_cull_distance_m: config.rt_shadow_cull_distance_m,
            compute_normal_matrices: config.compute_normal_matrices,
        };

        let pool = monorok_core::global_job_pool();
        let max_workers = (pool.worker_count() + 1).clamp(1, MAX_PREP_WORKER_CHUNKS);
        let run_parallel = total_candidates >= config.parallel_threshold && max_workers > 1;

        if run_parallel {
            // Round chunk size up to a multiple of 8 so SIMD8 lane grouping matches sequential exactly!
            let chunk_len = ((total_candidates.div_ceil(max_workers) + 7) & !7).max(64);
            let num_chunks = total_candidates.div_ceil(chunk_len);
            if num_chunks > 1 {
                self.used_parallel = true;
                self.ensure_chunk_slots(num_chunks);

                for ci in 0..num_chunks {
                    let start = ci * chunk_len;
                    let end = (start + chunk_len).min(total_candidates);
                    let mut guard = match self.chunk_slots[ci].lock() {
                        Ok(g) => g,
                        Err(poisoned) => poisoned.into_inner(),
                    };
                    guard.inputs.clear();
                    guard
                        .inputs
                        .extend_from_slice(&self.raw_inputs_scratch[start..end]);
                }

                let bg_chunks = num_chunks - 1;
                {
                    let mut rem = match self.sync_latch.0.lock() {
                        Ok(g) => g,
                        Err(poisoned) => poisoned.into_inner(),
                    };
                    *rem = bg_chunks;
                }

                for ci in 1..num_chunks {
                    let slot_arc = Arc::clone(&self.chunk_slots[ci]);
                    let latch_arc = Arc::clone(&self.sync_latch);
                    pool.spawn_background(move || {
                        let _guard = LatchGuard(&latch_arc);
                        let mut scratch = match slot_arc.lock() {
                            Ok(g) => g,
                            Err(poisoned) => poisoned.into_inner(),
                        };
                        process_chunk_scratch(&mut scratch, params);
                    });
                }

                // Main thread processes chunk 0 directly instead of parking idle.
                {
                    let mut scratch0 = match self.chunk_slots[0].lock() {
                        Ok(g) => g,
                        Err(poisoned) => poisoned.into_inner(),
                    };
                    process_chunk_scratch(&mut scratch0, params);
                }

                // Wait for all background chunks to finish.
                let mut rem = match self.sync_latch.0.lock() {
                    Ok(g) => g,
                    Err(poisoned) => poisoned.into_inner(),
                };
                while *rem > 0 {
                    rem = match self.sync_latch.1.wait(rem) {
                        Ok(g) => g,
                        Err(poisoned) => poisoned.into_inner(),
                    };
                }
                drop(rem);

                self.merge_processed_chunks(
                    num_chunks,
                    ecs_instance_cap,
                    config.compute_normal_matrices,
                    store,
                    mesh_meta,
                );
            } else {
                self.run_sequential_single_chunk(
                    params,
                    ecs_instance_cap,
                    config.compute_normal_matrices,
                    store,
                    mesh_meta,
                );
            }
        } else if total_candidates > 0 {
            self.run_sequential_single_chunk(
                params,
                ecs_instance_cap,
                config.compute_normal_matrices,
                store,
                mesh_meta,
            );
        }

        // Append terrain & foliage instances up to `config.max_instances`.
        let remaining = config.max_instances.saturating_sub(self.instances.len());
        for d in self.direct_instances_scratch.iter().take(remaining) {
            if let Some(mesh_slot) = mesh_meta.get_slot(d.mesh_asset_id) {
                let mat_idx = d.material_slot.min(max_mat);
                self.instances.push(GpuRtMeshInstance {
                    mesh_index: mesh_slot,
                    material_index: mat_idx,
                    custom_id: d.custom_id,
                    cast_shadows: d.cast_shadows,
                    force_opaque: true,
                    transform_3x4: d.transform_3x4,
                    prev_transform_3x4: d.prev_transform_3x4,
                });
                if config.compute_normal_matrices {
                    self.normal_matrices
                        .push(inverse_transpose_3x3_rows(d.transform_3x4));
                }
            }
        }
    }

    fn run_sequential_single_chunk(
        &mut self,
        params: ChunkPrepParams,
        ecs_instance_cap: usize,
        compute_normal_matrices: bool,
        store: &EngineAssetStore,
        mesh_meta: &MeshCullMetaTable,
    ) {
        self.ensure_chunk_slots(1);
        {
            let mut scratch0 = match self.chunk_slots[0].lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            std::mem::swap(&mut scratch0.inputs, &mut self.raw_inputs_scratch);
            process_chunk_scratch(&mut scratch0, params);
            std::mem::swap(&mut scratch0.inputs, &mut self.raw_inputs_scratch);
        }
        self.merge_processed_chunks(
            1,
            ecs_instance_cap,
            compute_normal_matrices,
            store,
            mesh_meta,
        );
    }

    fn merge_processed_chunks(
        &mut self,
        num_chunks: usize,
        ecs_instance_cap: usize,
        compute_normal_matrices: bool,
        store: &EngineAssetStore,
        mesh_meta: &MeshCullMetaTable,
    ) {
        for ci in 0..num_chunks {
            let scratch = match self.chunk_slots[ci].lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            self.culled_instances += scratch.culled_count;

            for &(ent_idx, entry) in &scratch.out_cache_updates {
                let slot = ent_idx as usize;
                if slot != usize::MAX {
                    if slot >= self.static_3x4_cache.len() {
                        self.static_3x4_cache
                            .resize(slot + 1, (u32::MAX, 0, Transform::IDENTITY, IDENTITY_3X4));
                    }
                    self.static_3x4_cache[slot] = entry;
                }
            }

            let room = ecs_instance_cap.saturating_sub(self.instances.len());
            let take = scratch.out_instances.len().min(room);
            let dropped = scratch.out_instances.len() - take;
            self.culled_instances += dropped as u32;

            for item in &scratch.out_instances[..take] {
                let mut inst = item.instance;
                if item.needs_store_lod_lookup {
                    let resolved_id =
                        store.resolve_mesh_lod(item.mesh_asset_id, item.lod_distance_m);
                    if resolved_id != item.mesh_asset_id {
                        self.lod_switches += 1;
                        if let Some(lod_slot) = mesh_meta.get_slot(resolved_id) {
                            inst.mesh_index = lod_slot;
                        }
                    }
                } else if item.inline_lod_switched {
                    self.lod_switches += 1;
                }
                self.instances.push(inst);
                if compute_normal_matrices {
                    self.normal_matrices.push(item.normal_rows);
                }
            }
        }
    }
}

/// Orthonormal right-handed camera basis and projection scalars derived from [`SceneEnvironment`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PreparedCameraBasis {
    pub fov_y_rad: f32,
    pub tan_half_fov_y: f32,
    pub aspect: f32,
    pub forward: Vec3,
    pub right: Vec3,
    pub up: Vec3,
}

impl PreparedCameraBasis {
    #[must_use]
    pub fn from_env(env: &SceneEnvironment, width: u32, height: u32) -> Self {
        let fov_y_rad = env.fov_y_degrees.clamp(20.0, 140.0).to_radians();
        let aspect = (width.max(1) as f32) / (height.max(1) as f32);
        let forward = {
            let f = (env.camera_target - env.camera_eye).normalize_or_zero();
            if f == Vec3::ZERO {
                Vec3::NEG_Z
            } else {
                f
            }
        };
        let right = {
            let r = forward.cross(Vec3::Y).normalize_or_zero();
            if r == Vec3::ZERO {
                Vec3::X
            } else {
                r
            }
        };
        let up = right.cross(forward).normalize_or_zero();
        Self {
            fov_y_rad,
            tan_half_fov_y: (fov_y_rad * 0.5).tan(),
            aspect,
            forward,
            right,
            up,
        }
    }
}

/// Extracts all active ECS `PointLight` and `SpotLight` entities into `out_lights` with zero heap allocations.
pub fn extract_world_punctual_lights_into(
    world: &World,
    intensity_divisor: f32,
    out_lights: &mut Vec<GpuPunctualLight>,
) {
    let inv_div = 1.0 / intensity_divisor.max(1e-6);
    out_lights.clear();
    for (e, pl) in world.point_lights.iter() {
        if let Some(tr) = world.transforms.get(e) {
            out_lights.push(GpuPunctualLight::point(
                tr.position,
                pl.color,
                pl.intensity_lumens * inv_div,
                pl.range_m,
                pl.source_radius_m,
                pl.cast_shadows,
            ));
        }
    }
    for (e, sl) in world.spot_lights.iter() {
        if let Some(tr) = world.transforms.get(e) {
            out_lights.push(GpuPunctualLight::spot(
                tr.position,
                tr.forward(),
                sl.color,
                sl.intensity_lumens * inv_div,
                sl.range_m,
                sl.inner_cone_rad,
                sl.outer_cone_rad,
                sl.source_radius_m,
                sl.cast_shadows,
            ));
        }
    }
}

/// Encodes `Canvas2D`, `SpriteBatcher`, and `UiTree` into reusable GPU byte scratch slices (`0` steady-state allocs).
#[allow(clippy::too_many_arguments)]
pub fn encode_frame_ui_batches<F>(
    width: u32,
    height: u32,
    msdf_atlas: &MsdfGlyphAtlas,
    canvas_2d: Option<&mut Canvas2D>,
    sprite_batcher: Option<&mut SpriteBatcher>,
    ui_tree: Option<&mut UiTree>,
    mut resolve_tile: F,
    out_quads: &mut Vec<GpuUiQuadCmd>,
    out_glyphs: &mut Vec<GpuMsdfGlyphCmd>,
    out_quad_bytes: &mut Vec<u8>,
    out_glyph_bytes: &mut Vec<u8>,
) -> (u32, u32)
where
    F: FnMut(u32) -> f32,
{
    out_quads.clear();
    out_glyphs.clear();
    if let Some(c2d) = canvas_2d {
        c2d.drain_into_gpu_batches(
            width,
            height,
            msdf_atlas,
            &mut resolve_tile,
            out_quads,
            out_glyphs,
        );
    }
    if let Some(sb) = sprite_batcher {
        let _ = sb.build_batches();
        for s in sb.sorted_sprites() {
            out_quads.push(GpuUiQuadCmd::textured_sprite_clipped(
                [s.position.x, s.position.y, s.size.x, s.size.y],
                [s.uv_min.x, s.uv_min.y, s.uv_max.x, s.uv_max.y],
                [s.tint.x, s.tint.y, s.tint.z, s.tint.w],
                resolve_tile(s.atlas_texture_id),
                s.rotation_rad,
                s.uv_turn,
                s.additive,
                s.circular_clip,
            ));
        }
        sb.clear();
    }
    if let Some(ui) = ui_tree {
        ui.compute_layout(width as f32, height as f32);
        append_ui_gpu_batches_into(ui, msdf_atlas, ui.focused_node(), out_quads, out_glyphs);
    }
    let qc = out_quads.len() as u32;
    let gc = out_glyphs.len() as u32;
    encode_ui_quads_bytes_into(out_quads, out_quad_bytes);
    encode_msdf_glyphs_bytes_into(out_glyphs, out_glyph_bytes);
    (qc, gc)
}

/// Packs canonical `#[repr(C)]` [`GpuFrameUniforms`] identically across Vulkan 1.3 and DX12 Ultimate.
#[must_use]
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn pack_frame_uniforms(
    env: &SceneEnvironment,
    basis: &PreparedCameraBasis,
    curr_vp: &Mat4,
    prev_vp: &Mat4,
    time_seconds: f32,
    sky_flags_f32: f32,
    clouds_zw: [f32; 2],
    counts_and_flags: [u32; 4],
) -> GpuFrameUniforms {
    let to_sun = (-env.sun_direction).normalize_or_zero();
    let sun_scale = (env.sun_illuminance_lux / 32_000.0).clamp(0.0, 12.0);
    GpuFrameUniforms {
        view_proj: curr_vp.cols,
        prev_view_proj: prev_vp.cols,
        camera_eye_fov: [
            env.camera_eye.x,
            env.camera_eye.y,
            env.camera_eye.z,
            basis.tan_half_fov_y,
        ],
        camera_forward_aspect: [
            basis.forward.x,
            basis.forward.y,
            basis.forward.z,
            basis.aspect,
        ],
        camera_right_exposure: [
            basis.right.x,
            basis.right.y,
            basis.right.z,
            env.exposure_ev100,
        ],
        camera_up_time: [basis.up.x, basis.up.y, basis.up.z, time_seconds],
        sun_dir_lux: [to_sun.x, to_sun.y, to_sun.z, sun_scale],
        sun_color_fog_density: [
            env.sun_color.x,
            env.sun_color.y,
            env.sun_color.z,
            env.volumetric_fog_density,
        ],
        fog_params: [
            env.fog_height_falloff,
            0.62,
            env.god_ray_intensity,
            env.sky_intensity,
        ],
        post_params0: [
            env.bloom_intensity,
            env.chromatic_aberration,
            env.vignette_intensity,
            env.film_grain,
        ],
        post_params1: [
            env.focus_distance_m,
            env.aperture_coc_scale,
            env.motion_blur_strength,
            ((env.tonemap_mode as u32) + (env.art_style as u32) * 4) as f32,
        ],
        fog_color_start: match env.fog_color {
            Some(fc) => [
                fc.x.max(0.0),
                fc.y.max(0.0),
                fc.z.max(0.0),
                env.fog_start_m.max(0.0),
            ],
            None => [-1.0, 0.0, 0.0, env.fog_start_m.max(0.0)],
        },
        color_grade_params: [
            env.fog_end_m.max(0.0),
            env.contrast.clamp(0.25, 3.0),
            env.saturation.clamp(0.0, 3.0),
            env.ambient_gi_boost.clamp(0.0, 4.0),
        ],
        sky_params0: [
            env.sky_blend.clamp(0.0, 1.0),
            env.sky_rotation_rad[0],
            env.sky_rotation_rad[1],
            sky_flags_f32,
        ],
        sky_tint_clouds_rot: [
            env.sky_tint.x.max(0.0),
            env.sky_tint.y.max(0.0),
            env.sky_tint.z.max(0.0),
            env.clouds_rotation_rad,
        ],
        clouds_color_alpha: [
            env.clouds_color.x.max(0.0),
            env.clouds_color.y.max(0.0),
            env.clouds_color.z.max(0.0),
            env.clouds_alpha.clamp(0.0, 1.0),
        ],
        clouds_offset_pad: [
            env.clouds_offset[0],
            env.clouds_offset[1],
            clouds_zw[0],
            clouds_zw[1],
        ],
        ppe_color_base_gray: [
            env.ppe_color_base.x.max(0.0),
            env.ppe_color_base.y.max(0.0),
            env.ppe_color_base.z.max(0.0),
            env.ppe_gray.clamp(0.0, 1.0),
        ],
        ppe_color_gray_duality_h: [
            env.ppe_color_gray.x,
            env.ppe_color_gray.y,
            env.ppe_color_gray.z,
            env.ppe_duality[0].clamp(-0.25, 0.25),
        ],
        ppe_color_add_duality_v: [
            env.ppe_color_add.x,
            env.ppe_color_add.y,
            env.ppe_color_add.z,
            env.ppe_duality[1].clamp(-0.25, 0.25),
        ],
        ppe_noise_blur: [
            env.ppe_noise[0].clamp(0.0, 1.0),
            env.ppe_noise[1].max(1.0),
            env.ppe_noise[2].max(1.0),
            env.ppe_blur.clamp(0.0, 1.0),
        ],
        counts_and_flags,
        weather_sky_params0: [
            env.cloud_coverage.clamp(0.0, 1.0),
            env.cloud_density.clamp(0.0, 1.6),
            env.procedural_sky_blend.clamp(0.0, 1.0),
            env.wind_gust_strength.clamp(0.0, 2.5),
        ],
        lightning_params: [
            env.lightning_bolt_dir.x,
            env.lightning_bolt_dir.y,
            env.lightning_bolt_dir.z,
            env.lightning_flash_intensity.clamp(-1.0, 12.0),
        ],
        emission_params: [
            env.emission_mode as f32,
            env.emission_intensity.clamp(0.0, 1.0),
            env.emission_wave_phase,
            env.lightning_bolt_seed,
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use monorok_ecs::{PreviousTransform, Renderable};
    use monorok_math::Quat;
    use monorok_scene::RuntimeMeshAsset;

    #[test]
    fn mesh_cull_meta_table_dense_and_sparse_high_ids_with_inline_lods() {
        let mut store = EngineAssetStore::default();
        let low_id = store.register_mesh(RuntimeMeshAsset::cuboid(2.0, 2.0, 2.0));
        let lod1_id = store.register_mesh(RuntimeMeshAsset::cuboid(2.0, 2.0, 2.0));
        let high_id = 0x7FFF_0007;
        store.insert_mesh(high_id, RuntimeMeshAsset::cuboid(4.0, 4.0, 4.0));

        let mut table = MeshCullMetaTable::default();
        table.insert_from_store(low_id, 0, &store);
        table.insert_from_store(lod1_id, 1, &store);
        table.insert_from_store(high_id, 2, &store);
        table.set_inline_lod_steps(
            low_id,
            &[MeshLodSlotStep {
                min_distance_m: 15.0,
                target_slot: 1,
            }],
        );

        assert!(table.dense_len() <= 16);
        assert_eq!(table.sparse_len(), 1);
        assert_eq!(table.get_slot(low_id), Some(0));
        assert_eq!(table.get_slot(lod1_id), Some(1));
        assert_eq!(table.get_slot(high_id), Some(2));
        assert_eq!(table.get_slot(0x7FFF_9999), None);

        let meta = table.get(low_id).expect("low_id meta");
        assert_eq!(meta.resolve_inline_lod_slot(5.0), (0, false));
        assert_eq!(meta.resolve_inline_lod_slot(15.0), (1, true));
        assert_eq!(meta.resolve_inline_lod_slot(42.0), (1, true));

        table.clear();
        assert_eq!(table.get_slot(low_id), None);
        assert_eq!(table.get_slot(high_id), None);
    }

    #[test]
    fn inverse_transpose_3x3_rows_fast_path_and_non_uniform_scale() {
        let translated = [
            [1.0, 0.0, 0.0, 12.0],
            [0.0, 1.0, 0.0, -4.0],
            [0.0, 0.0, 1.0, 9.5],
        ];
        assert_eq!(inverse_transpose_3x3_rows(translated), IDENTITY_3X4);

        let scaled = [
            [2.0, 0.0, 0.0, 1.0],
            [0.0, 4.0, 0.0, 2.0],
            [0.0, 0.0, 0.5, 3.0],
        ];
        let n = inverse_transpose_3x3_rows(scaled);
        assert!((n[0][0] - 0.5).abs() < 1e-6);
        assert!((n[1][1] - 0.25).abs() < 1e-6);
        assert!((n[2][2] - 2.0).abs() < 1e-6);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn parallel_prepared_frame_scene_is_bit_identical_to_sequential() {
        let mut store = EngineAssetStore::default();
        let mesh_a = store.register_mesh(RuntimeMeshAsset::unit_cube());
        let mesh_a_lod = store.register_mesh(RuntimeMeshAsset::unit_cube());
        let mesh_b = store.register_mesh(RuntimeMeshAsset::cuboid(2.0, 2.0, 2.0));
        store.register_mesh_lod_chain(
            mesh_a,
            vec![monorok_scene::MeshLodStep {
                min_distance_m: 18.0,
                mesh_asset_id: mesh_a_lod,
            }],
        );

        let mut meta_table = MeshCullMetaTable::default();
        for (slot, (&mesh_id, _)) in store.meshes().iter().enumerate() {
            meta_table.insert_from_store(mesh_id, slot as u32, &store);
        }

        let mut world = World::new();
        world.tick = 10;

        // Spawn 320 entities spanning in-frustum, behind-camera, far-left/right, shadow-kept,
        // moving, static, rotated/scaled, LOD-switched, and wind-sheared cases.
        for i in 0..320u32 {
            let e = world.spawn();
            let col = (i % 20) as f32 - 10.0;
            let row = (i / 20) as f32;
            let z = if i % 5 == 0 {
                // Behind camera (some within shadow radius, some far behind)
                4.0 + row * 5.0
            } else {
                // In front of camera at various distances & lateral offsets
                -(3.0 + row * 3.5)
            };
            let x = col * 3.2;
            let y = ((i % 7) as f32 - 3.0) * 1.4;
            let scale = Vec3::new(
                1.0 + (i % 3) as f32 * 0.35,
                1.0 + ((i + 1) % 3) as f32 * 0.25,
                1.0,
            );
            let rot = Quat::from_axis_angle(Vec3::Y, (i as f32) * 0.13);
            let curr_tr = Transform {
                position: Vec3::new(x, y, z),
                rotation: rot,
                scale,
            };
            let prev_tr = if i % 3 == 0 {
                Transform {
                    position: curr_tr.position + Vec3::new(0.25, -0.1, 0.05),
                    rotation: rot,
                    scale,
                }
            } else {
                curr_tr
            };
            world.transforms.insert_tracked(e, curr_tr, world.tick);
            world
                .previous_transforms
                .insert_tracked(e, PreviousTransform(prev_tr), world.tick);
            world.renderables.insert_tracked(
                e,
                Renderable {
                    meshlet_asset_id: if i % 2 == 0 { mesh_a } else { mesh_b },
                    material_slot: 0,
                    cast_shadows: i % 4 != 0,
                    visible: i % 29 != 0,
                    culled: i % 37 == 0,
                },
                world.tick,
            );
            if i % 6 == 0 {
                world.insert_custom(
                    e,
                    WindShear {
                        shear_xz: [0.12, -0.08],
                        prev_shear_xz: [0.10, -0.06],
                        base_y: y - 0.5,
                    },
                );
            }
        }

        let env = SceneEnvironment {
            camera_eye: Vec3::new(0.0, 2.0, 0.0),
            camera_target: Vec3::new(0.0, 1.5, -10.0),
            fov_y_degrees: 60.0,
            ..SceneEnvironment::default()
        };
        let basis = PreparedCameraBasis::from_env(&env, 1280, 720);

        let mut seq_scene = PreparedFrameScene::with_capacity(320);
        let mut par_scene = PreparedFrameScene::with_capacity(320);

        let seq_cfg = FramePrepConfig {
            interpolation_alpha: 0.65,
            time_seconds: 1.5,
            max_instances: 8_192,
            reserved_terrain_capacity: 2_048,
            keep_rt_shadow_casters: true,
            rt_shadow_cull_distance_m: 55.0,
            near_z: 0.04,
            parallel_threshold: usize::MAX,
            compute_normal_matrices: true,
        };
        let par_cfg = FramePrepConfig {
            parallel_threshold: 64,
            ..seq_cfg
        };

        // Run two consecutive frames to test both cold and warm `static_3x4_cache` parity.
        for frame in 0..2 {
            let t = 1.5 + (frame as f32) * 0.016;
            seq_scene.prepare(
                &store,
                &world,
                &meta_table,
                &env,
                &basis,
                FramePrepConfig {
                    time_seconds: t,
                    ..seq_cfg
                },
            );
            par_scene.prepare(
                &store,
                &world,
                &meta_table,
                &env,
                &basis,
                FramePrepConfig {
                    time_seconds: t,
                    ..par_cfg
                },
            );

            assert!(!seq_scene.used_parallel);
            assert!(
                !seq_scene.instances.is_empty(),
                "scene should produce visible instances"
            );
            assert!(
                seq_scene.culled_instances > 0,
                "scene should cull out-of-frustum entities"
            );
            assert!(
                seq_scene.lod_switches > 0,
                "scene should exercise LOD switches"
            );
            assert_eq!(seq_scene.culled_instances, par_scene.culled_instances);
            assert_eq!(seq_scene.lod_switches, par_scene.lod_switches);
            assert_eq!(seq_scene.instances.len(), par_scene.instances.len());
            assert_eq!(
                seq_scene.normal_matrices.len(),
                par_scene.normal_matrices.len()
            );

            for (idx, (si, pi)) in seq_scene
                .instances
                .iter()
                .zip(par_scene.instances.iter())
                .enumerate()
            {
                assert_eq!(si.mesh_index, pi.mesh_index, "mesh_index mismatch at {idx}");
                assert_eq!(
                    si.material_index, pi.material_index,
                    "material_index mismatch at {idx}"
                );
                assert_eq!(si.custom_id, pi.custom_id, "custom_id mismatch at {idx}");
                assert_eq!(
                    si.cast_shadows, pi.cast_shadows,
                    "cast_shadows mismatch at {idx}"
                );
                assert_eq!(
                    si.force_opaque, pi.force_opaque,
                    "force_opaque mismatch at {idx}"
                );
                for row in 0..3 {
                    for col in 0..4 {
                        assert_eq!(
                            si.transform_3x4[row][col].to_bits(),
                            pi.transform_3x4[row][col].to_bits(),
                            "transform_3x4 bit mismatch at inst {idx} [{row}][{col}]"
                        );
                        assert_eq!(
                            si.prev_transform_3x4[row][col].to_bits(),
                            pi.prev_transform_3x4[row][col].to_bits(),
                            "prev_transform_3x4 bit mismatch at inst {idx} [{row}][{col}]"
                        );
                        assert_eq!(
                            seq_scene.normal_matrices[idx][row][col].to_bits(),
                            par_scene.normal_matrices[idx][row][col].to_bits(),
                            "normal_matrices bit mismatch at inst {idx} [{row}][{col}]"
                        );
                    }
                }
            }
        }
    }
}
