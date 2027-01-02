//! Persistent Vulkan 1.3 ray-traced (`VulkanRenderer`) and Modern `Visibility64` raster
//! (`VulkanModernRasterPipeline`) GPU runtime cache (`WindowedPersistentGpuCache`,
//! `REN-H02`..`REN-H06`).

#[cfg(all(
    feature = "backend-vulkan",
    feature = "shaders",
    any(target_os = "windows", target_os = "linux")
))]
mod helpers;
#[cfg(all(
    feature = "backend-vulkan",
    feature = "shaders",
    any(target_os = "windows", target_os = "linux")
))]
mod pipeline;
#[cfg(all(
    feature = "backend-vulkan",
    feature = "shaders",
    any(target_os = "windows", target_os = "linux")
))]
mod submit;
#[cfg(all(
    feature = "backend-vulkan",
    feature = "shaders",
    any(target_os = "windows", target_os = "linux")
))]
mod sync;
#[cfg(test)]
mod tests;

#[cfg(all(
    feature = "backend-vulkan",
    feature = "shaders",
    any(target_os = "windows", target_os = "linux")
))]
use std::collections::{BTreeMap, BTreeSet};

#[cfg(all(
    feature = "backend-vulkan",
    feature = "shaders",
    any(target_os = "windows", target_os = "linux")
))]
use crate::frame_prep::{MeshCullMetaTable, PreparedFrameScene};
#[cfg(all(
    feature = "backend-vulkan",
    feature = "shaders",
    any(target_os = "windows", target_os = "linux")
))]
use crate::gpu_runtime::{engine_shaders_dir, FrameOutcome};

/// Persistent hardware ray-traced GPU pipeline cache (`VulkanRenderer` + compiled SPIR-V + MSDF atlas).
#[cfg(all(
    feature = "backend-vulkan",
    feature = "shaders",
    any(target_os = "windows", target_os = "linux")
))]
pub struct WindowedPersistentGpuCache {
    photon_spirv: Option<Vec<u8>>,
    cluster_light_spirv: Option<Vec<u8>>,
    sky_lut_spirv: Option<Vec<u8>>,
    rt_spirv: Option<Vec<u8>>,
    hist_build_spirv: Option<Vec<u8>>,
    hist_resolve_spirv: Option<Vec<u8>>,
    temporal_reproject_spirv: Option<Vec<u8>>,
    atrous_spirv: Option<Vec<u8>>,
    bloom_down_spirv: Option<Vec<u8>>,
    bloom_up_spirv: Option<Vec<u8>>,
    post_spirv: Option<Vec<u8>>,
    modern_clear_spirv: Option<Vec<u8>>,
    modern_depth_spirv: Option<Vec<u8>>,
    modern_vis64_spirv: Option<Vec<u8>>,
    modern_hiz_spirv: Option<Vec<u8>>,
    modern_shade_spirv: Option<Vec<u8>>,
    modern_two_phase_spirvs: Option<[Vec<u8>; 5]>,
    ui_bin_spirv: Option<Vec<u8>>,
    ui_spirv: Option<Vec<u8>>,
    skin_batch_spirv: Option<Vec<u8>>,
    modern_skin_batch_spirv: Option<Vec<u8>>,
    foliage_wind_spirv: Option<Vec<u8>>,
    fsr_spirv: Option<Vec<u8>>,
    gpu_vfx_spirvs: Option<[Vec<u8>; 3]>,
    decal_spirv: Option<Vec<u8>>,
    froxel_spirvs: Option<[Vec<u8>; 3]>,
    rt_froxel_inject_spirv: Option<Vec<u8>>,
    vsm_spirvs: Option<[Vec<u8>; 5]>,
    xray_particle_spirvs: Option<[Vec<u8>; 7]>,
    msdf_atlas_w: u32,
    msdf_atlas_h: u32,
    msdf_atlas_rgba: Vec<u8>,
    msdf_atlas: monorok_2d::MsdfGlyphAtlas,
    pipeline: Option<monorok_rhi_vk::VulkanRenderer>,
    modern_pipeline: Option<monorok_rhi_vk::VulkanModernRasterPipeline>,
    mesh_id_to_slot: BTreeMap<u32, u32>,
    mesh_cull_meta: MeshCullMetaTable,
    mesh_id_meta: BTreeMap<u32, (usize, usize, bool)>,
    tex_slot_to_tile: Vec<u32>,
    skin_bind_cache: BTreeMap<u32, Vec<monorok_rhi::GpuBindSkinVertex>>,
    ui_tex_uploaded_count: usize,
    hires_tex_uploaded_count: usize,
    compressed_tex_uploaded_count: usize,
    prepared_scene: PreparedFrameScene,
    materials_scratch: Vec<monorok_rhi_vk::GpuMaterial>,
    gpu_meshes_scratch: Vec<monorok_rhi_vk::GpuRtMeshAsset>,
    deform_flags_scratch: Vec<bool>,
    opaque_flags_scratch: Vec<bool>,
    new_ids_scratch: Vec<(u32, (usize, usize, bool))>,
    cutout_meshes_scratch: BTreeSet<u32>,
    lights_scratch: Vec<monorok_rhi_vk::GpuPunctualLight>,
    stamps_scratch: Vec<monorok_rhi_vk::GpuPhysicsSurfaceStamp>,
    ui_quads_scratch: Vec<monorok_2d::GpuUiQuadCmd>,
    ui_glyphs_scratch: Vec<monorok_2d::GpuMsdfGlyphCmd>,
    ui_quads_bytes_scratch: Vec<u8>,
    ui_glyphs_bytes_scratch: Vec<u8>,
    dirty_ids_scratch: Vec<u32>,
    gpu_vfx_cmds_scratch: Vec<monorok_rhi_vk::GpuVfxEmitterCmd>,
    xray_dispatches_scratch: Vec<monorok_rhi_vk::GpuXrayParticleDispatch>,
    anomaly_gusts_scratch: Vec<monorok_rhi::GpuAnomalyGust>,
    active_mesh_slots_scratch: Vec<bool>,
    prev_view_proj: Option<monorok_math::Mat4>,
    prev_camera_eye: Option<monorok_math::Vec3>,
    prev_camera_fwd: Option<monorok_math::Vec3>,
    built_generation: u64,
    built_extent: (u32, u32),
    built_modern_mode: bool,
    gpu_skin_dispatches: u64,
    modern_frames_rendered: u64,
    culled_instances_last_frame: u32,
    lod_switches_last_frame: u32,
}

#[cfg(all(
    feature = "backend-vulkan",
    feature = "shaders",
    any(target_os = "windows", target_os = "linux")
))]
impl std::fmt::Debug for WindowedPersistentGpuCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WindowedPersistentGpuCache")
            .field("has_pipeline", &self.pipeline.is_some())
            .field("built_generation", &self.built_generation)
            .field("built_extent", &self.built_extent)
            .finish_non_exhaustive()
    }
}

#[cfg(all(
    feature = "backend-vulkan",
    feature = "shaders",
    any(target_os = "windows", target_os = "linux")
))]
impl WindowedPersistentGpuCache {
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn initialize(vk_gpu: &monorok_rhi_vk::Vulkan13Device) -> Self {
        let mut sc = monorok_shader::SlangCompiler::discover_fast();
        let shaders_dir = engine_shaders_dir();
        let has_rt = monorok_rhi::GraphicsDevice::capabilities(vk_gpu).hardware_ray_tracing;
        let (vendor_id, device_id, driver_ver) = vk_gpu.pci_and_driver_ids();
        let disk_cache_dir = monorok_shader::user_private_shader_cache_dir();
        let _ = sc.load_disk_cache(&disk_cache_dir, vendor_id, device_id, driver_ver);
        let hits_before = sc.cache_hits();

        let shader_path = shaders_dir.join("pbr_gi_post.slang");
        let ui_path = shaders_dir.join("ui_msdf_composite.slang");
        let mod_path = shaders_dir.join("modern_vis64_pbr_raster.slang");
        let skin_path = shaders_dir.join("gpu_skinning.slang");
        let fsr_path = shaders_dir.join("temporal_upscale_fsr.slang");
        let vfx_path = shaders_dir.join("vfx_particles.slang");
        let decal_path = shaders_dir.join("gpu_decals.slang");
        let froxel_path = shaders_dir.join("froxel_fog.slang");
        let froxel_rt_path = shaders_dir.join("froxel_fog_rt.slang");
        let vsm_path = shaders_dir.join("vsm_shadow.slang");
        let xray_part_path = shaders_dir.join("xray_particles_gpu.slang");

        let mut reqs: Vec<(&std::path::Path, &'static str)> = Vec::with_capacity(64);
        macro_rules! push_req {
            ($tag:expr, $file:expr, $entry:expr) => {{
                let _ = $tag;
                let idx = reqs.len();
                reqs.push(($file.as_path(), $entry));
                idx
            }};
        }

        let rt_ids = if has_rt && shader_path.is_file() {
            Some([
                push_req!("pbr", &shader_path, "csEmitCausticPhotons"),
                push_req!("pbr", &shader_path, "csBuildClusteredLightGrid"),
                push_req!("pbr", &shader_path, "csGenerateSkyLut"),
                push_req!("pbr", &shader_path, "csPrimaryReStirGiVolumetrics"),
                push_req!("pbr", &shader_path, "csBuildLuminanceHistogram"),
                push_req!("pbr", &shader_path, "csResolveLuminanceHistogram"),
                push_req!("pbr", &shader_path, "csSvgfTemporalReproject"),
                push_req!("pbr", &shader_path, "csSvgfAtrousWavelet"),
                push_req!("pbr", &shader_path, "csBloomDownsampleKaris"),
                push_req!("pbr", &shader_path, "csBloomUpsampleDualKawase"),
                push_req!("pbr", &shader_path, "csSvgfTemporalAndCinematicPost"),
            ])
        } else {
            None
        };
        let ui_ids = if ui_path.is_file() {
            Some([
                push_req!("ui", &ui_path, "csBinUiTiles"),
                push_req!("ui", &ui_path, "csCompositeUiSpritesAndMsdf"),
            ])
        } else {
            None
        };
        let mod_ids = if mod_path.is_file() {
            Some([
                push_req!("mod", &mod_path, "csClassifyMeshletsPhase1"),
                push_req!("mod", &mod_path, "csBinCompactedPhase1"),
                push_req!("mod", &mod_path, "csClearPhase2TileBins"),
                push_req!("mod", &mod_path, "csRetestAndBinPhase2"),
                push_req!("mod", &mod_path, "csRasterVis64MergePhase2"),
                push_req!("mod", &mod_path, "csClearModernVisBuffers"),
                push_req!("mod", &mod_path, "csRasterDepthPrepass"),
                push_req!("mod", &mod_path, "csRasterVis64Write"),
                push_req!("mod", &mod_path, "csBuildModernHiZMip"),
                push_req!("mod", &mod_path, "csShadeModernVis64PbrAndPost"),
            ])
        } else {
            None
        };
        let skin_ids = if skin_path.is_file() {
            Some([
                push_req!("skin", &skin_path, "csSkinVerticesBatch"),
                push_req!("skin", &skin_path, "csSkinModernVerticesBatch"),
            ])
        } else {
            None
        };
        let foliage_wind_id = if has_rt && skin_path.is_file() {
            Some(push_req!("wind", &skin_path, "csDeformFoliageWind"))
        } else {
            None
        };
        let fsr_id = if fsr_path.is_file() {
            Some(push_req!("fsr", &fsr_path, "csFsrEasuRcasUpscale"))
        } else {
            None
        };
        let vfx_ids = if vfx_path.is_file() {
            Some([
                push_req!("vfx", &vfx_path, "csClearGpuVfxBins"),
                push_req!("vfx", &vfx_path, "csStepAndCollideGpuVfxPool"),
                push_req!("vfx", &vfx_path, "csCompositeGpuVfxTiled"),
            ])
        } else {
            None
        };
        let decal_id = if decal_path.is_file() {
            Some(push_req!("decal", &decal_path, "csProjectDbufferDecals"))
        } else {
            None
        };
        let froxel_ids = if froxel_path.is_file() {
            Some([
                push_req!("froxel", &froxel_path, "csInjectAndTemporalFroxelFog"),
                push_req!("froxel", &froxel_path, "csMarchFroxelRayTransmittance"),
                push_req!("froxel", &froxel_path, "csCompositeFroxelAerialPerspective"),
            ])
        } else {
            None
        };
        let rt_froxel_inject_id = if has_rt && froxel_rt_path.is_file() {
            Some(push_req!(
                "froxel_rt",
                &froxel_rt_path,
                "csInjectAndTemporalFroxelFogRt"
            ))
        } else {
            None
        };
        let vsm_ids = if vsm_path.is_file() {
            Some([
                push_req!("vsm", &vsm_path, "csResetVsmPageTable"),
                push_req!("vsm", &vsm_path, "csMarkNeededVsmPages"),
                push_req!("vsm", &vsm_path, "csClearAllocatedVsmPages"),
                push_req!("vsm", &vsm_path, "csRasterVsmShadowTris"),
                push_req!("vsm", &vsm_path, "csEvaluateVsmDirectionalMask"),
            ])
        } else {
            None
        };
        let xray_ids = if has_rt && xray_part_path.is_file() {
            Some([
                push_req!("xray", &xray_part_path, "csParticleWrite"),
                push_req!("xray", &xray_part_path, "csParticlePlayer"),
                push_req!("xray", &xray_part_path, "csParticleEffectMain"),
                push_req!("xray", &xray_part_path, "csParticleEffectChild"),
                push_req!("xray", &xray_part_path, "csParticleFinish"),
                push_req!("xray", &xray_part_path, "csParticleExpandQuads"),
                push_req!("xray", &xray_part_path, "csParticleClearTailQuads"),
            ])
        } else {
            None
        };

        let shader_reqs: Vec<monorok_shader::ShaderCompileRequest<'_>> = reqs
            .iter()
            .map(
                |&(shader_file, entry_point)| monorok_shader::ShaderCompileRequest {
                    shader_file,
                    include_dir: Some(&shaders_dir),
                    entry_point,
                    stage: monorok_shader::ShaderStage::Compute,
                    target: monorok_shader::ShaderTarget::Spirv1_5,
                },
            )
            .collect();
        let expected_hits = shader_reqs.len() as u64;
        let mut compiled: Vec<Option<Vec<u8>>> = sc
            .compile_files_parallel(&shader_reqs)
            .into_iter()
            .map(|r| r.ok().map(|c| c.bytecode))
            .collect();
        let mut take =
            |id: usize| -> Option<Vec<u8>> { compiled.get_mut(id).and_then(Option::take) };

        let (
            photon_spirv,
            cluster_light_spirv,
            sky_lut_spirv,
            rt_spirv,
            hist_build_spirv,
            hist_resolve_spirv,
            temporal_reproject_spirv,
            atrous_spirv,
            bloom_down_spirv,
            bloom_up_spirv,
            post_spirv,
        ) = if let Some(ids) = rt_ids {
            (
                take(ids[0]),
                take(ids[1]),
                take(ids[2]),
                take(ids[3]),
                take(ids[4]),
                take(ids[5]),
                take(ids[6]),
                take(ids[7]),
                take(ids[8]),
                take(ids[9]),
                take(ids[10]),
            )
        } else {
            (
                None, None, None, None, None, None, None, None, None, None, None,
            )
        };
        let (ui_bin_spirv, ui_spirv) = if let Some(ids) = ui_ids {
            (take(ids[0]), take(ids[1]))
        } else {
            (None, None)
        };
        let (
            modern_clear_spirv,
            modern_depth_spirv,
            modern_vis64_spirv,
            modern_hiz_spirv,
            modern_shade_spirv,
            modern_two_phase_spirvs,
        ) = if let Some(ids) = mod_ids {
            let tp = match (
                take(ids[0]),
                take(ids[1]),
                take(ids[2]),
                take(ids[3]),
                take(ids[4]),
            ) {
                (Some(s0), Some(s1), Some(s2), Some(s3), Some(s4)) => Some([s0, s1, s2, s3, s4]),
                _ => None,
            };
            (
                take(ids[5]),
                take(ids[6]),
                take(ids[7]),
                take(ids[8]),
                take(ids[9]),
                tp,
            )
        } else {
            (None, None, None, None, None, None)
        };
        let (skin_batch_spirv, modern_skin_batch_spirv) = if let Some(ids) = skin_ids {
            (take(ids[0]), take(ids[1]))
        } else {
            (None, None)
        };
        let foliage_wind_spirv = foliage_wind_id.and_then(&mut take);
        let fsr_spirv = fsr_id.and_then(&mut take);
        let gpu_vfx_spirvs =
            vfx_ids.and_then(|ids| match (take(ids[0]), take(ids[1]), take(ids[2])) {
                (Some(v0), Some(v1), Some(v2)) => Some([v0, v1, v2]),
                _ => None,
            });
        let decal_spirv = decal_id.and_then(&mut take);
        let froxel_spirvs =
            froxel_ids.and_then(|ids| match (take(ids[0]), take(ids[1]), take(ids[2])) {
                (Some(f0), Some(f1), Some(f2)) => Some([f0, f1, f2]),
                _ => None,
            });
        let rt_froxel_inject_spirv = rt_froxel_inject_id.and_then(&mut take);
        let vsm_spirvs = vsm_ids.and_then(|ids| {
            match (
                take(ids[0]),
                take(ids[1]),
                take(ids[2]),
                take(ids[3]),
                take(ids[4]),
            ) {
                (Some(s0), Some(s1), Some(s2), Some(s3), Some(s4)) => Some([s0, s1, s2, s3, s4]),
                _ => None,
            }
        });
        let xray_particle_spirvs = xray_ids.and_then(|ids| {
            match (
                take(ids[0]),
                take(ids[1]),
                take(ids[2]),
                take(ids[3]),
                take(ids[4]),
                take(ids[5]),
                take(ids[6]),
            ) {
                (Some(s0), Some(s1), Some(s2), Some(s3), Some(s4), Some(s5), Some(s6)) => {
                    Some([s0, s1, s2, s3, s4, s5, s6])
                }
                _ => None,
            }
        });

        if ui_bin_spirv.is_some() && sc.cache_hits().saturating_sub(hits_before) < expected_hits {
            let _ = sc.save_disk_cache(&disk_cache_dir, vendor_id, device_id, driver_ver);
        }

        let msdf_atlas = monorok_2d::build_default_msdf_atlas(48, 6.0);
        let msdf_atlas_rgba = msdf_atlas.to_rgba8_bytes();
        let (msdf_atlas_w, msdf_atlas_h) = (msdf_atlas.width, msdf_atlas.height);

        Self {
            photon_spirv,
            cluster_light_spirv,
            sky_lut_spirv,
            rt_spirv,
            hist_build_spirv,
            hist_resolve_spirv,
            temporal_reproject_spirv,
            atrous_spirv,
            bloom_down_spirv,
            bloom_up_spirv,
            post_spirv,
            modern_clear_spirv,
            modern_depth_spirv,
            modern_vis64_spirv,
            modern_hiz_spirv,
            modern_shade_spirv,
            modern_two_phase_spirvs,
            ui_bin_spirv,
            ui_spirv,
            skin_batch_spirv,
            modern_skin_batch_spirv,
            foliage_wind_spirv,
            fsr_spirv,
            gpu_vfx_spirvs,
            decal_spirv,
            froxel_spirvs,
            rt_froxel_inject_spirv,
            vsm_spirvs,
            xray_particle_spirvs,
            msdf_atlas_w,
            msdf_atlas_h,
            msdf_atlas_rgba,
            msdf_atlas,
            pipeline: None,
            modern_pipeline: None,
            mesh_id_to_slot: BTreeMap::new(),
            mesh_cull_meta: MeshCullMetaTable::default(),
            mesh_id_meta: BTreeMap::new(),
            tex_slot_to_tile: Vec::new(),
            skin_bind_cache: BTreeMap::new(),
            ui_tex_uploaded_count: 0,
            hires_tex_uploaded_count: 0,
            compressed_tex_uploaded_count: 0,
            prepared_scene: PreparedFrameScene::with_capacity(256),
            materials_scratch: Vec::with_capacity(64),
            gpu_meshes_scratch: Vec::new(),
            deform_flags_scratch: Vec::new(),
            opaque_flags_scratch: Vec::new(),
            new_ids_scratch: Vec::new(),
            cutout_meshes_scratch: BTreeSet::new(),
            lights_scratch: Vec::with_capacity(32),
            stamps_scratch: Vec::with_capacity(32),
            ui_quads_scratch: Vec::with_capacity(256),
            ui_glyphs_scratch: Vec::with_capacity(1024),
            ui_quads_bytes_scratch: Vec::with_capacity(256 * 64),
            ui_glyphs_bytes_scratch: Vec::with_capacity(1024 * 48),
            dirty_ids_scratch: Vec::with_capacity(16),
            gpu_vfx_cmds_scratch: Vec::new(),
            xray_dispatches_scratch: Vec::new(),
            anomaly_gusts_scratch: Vec::with_capacity(16),
            active_mesh_slots_scratch: Vec::new(),
            prev_view_proj: None,
            prev_camera_eye: None,
            prev_camera_fwd: None,
            built_generation: 0,
            built_extent: (0, 0),
            built_modern_mode: false,
            gpu_skin_dispatches: 0,
            modern_frames_rendered: 0,
            culled_instances_last_frame: 0,
            lod_switches_last_frame: 0,
        }
    }

    #[must_use]
    pub const fn culled_instances_last_frame(&self) -> u32 {
        self.culled_instances_last_frame
    }

    #[must_use]
    pub const fn lod_switches_last_frame(&self) -> u32 {
        self.lod_switches_last_frame
    }

    #[must_use]
    pub const fn bc7_array_vram_bytes(&self) -> u64 {
        0
    }

    #[must_use]
    pub const fn gpu_skin_dispatches(&self) -> u64 {
        self.gpu_skin_dispatches
    }

    #[must_use]
    pub const fn modern_frames_rendered(&self) -> u64 {
        self.modern_frames_rendered
    }

    /// Returns the most recent non-blocking GPU pass timestamp breakdown + culling/LOD telemetry (`PROF-002`, `TOOL-005`).
    #[must_use]
    pub fn last_gpu_timings(&self) -> monorok_core::GpuFrameTimings {
        let mut t = if self.built_modern_mode {
            self.modern_pipeline.as_ref().map_or_else(
                || monorok_core::GpuFrameTimings {
                    modern_tier_active: true,
                    ..monorok_core::GpuFrameTimings::default()
                },
                monorok_rhi_vk::VulkanModernRasterPipeline::last_gpu_timings,
            )
        } else {
            self.pipeline.as_ref().map_or_else(
                monorok_core::GpuFrameTimings::default,
                monorok_rhi_vk::VulkanRenderer::last_gpu_timings,
            )
        };
        t.culled_primitives = self.culled_instances_last_frame;
        t.lod_switches = self.lod_switches_last_frame;
        t
    }

    /// Resolves the live ECS [`monorok_ecs::Entity`] under pixel `(px_x, px_y)` via 1-pixel GPU
    /// `Visibility64` (`Modern`) or `G-Buffer` (`renderer`) readback (`0` fullscreen copies, `TOOL-003`).
    #[must_use]
    pub fn pick_entity_at_px(
        &self,
        world: &monorok_ecs::World,
        px_x: u32,
        px_y: u32,
    ) -> Option<monorok_ecs::Entity> {
        if self.built_modern_mode {
            let sel_id = self
                .modern_pipeline
                .as_ref()?
                .pick_selection_id_at_px(px_x, px_y)
                .ok()?;
            if sel_id == 0 || sel_id >= 0x00FF_0000 {
                return None;
            }
            let target_idx = sel_id - 1;
            return world.entities().find(|e| e.index == target_idx);
        }

        let [wx, wy, wz, _dist] = self
            .pipeline
            .as_ref()?
            .read_gbuffer_hit_at_px(px_x, px_y)
            .ok()??;
        let hit_pt = monorok_math::Vec3::new(wx, wy, wz);
        let mut best_ent = None;
        let mut best_score = f32::INFINITY;
        for (ent, rend) in world.renderables.iter() {
            if !rend.visible {
                continue;
            }
            if let Some(tr) = world.transforms.get(ent) {
                let rad = tr
                    .scale
                    .x
                    .abs()
                    .max(tr.scale.y.abs())
                    .max(tr.scale.z.abs())
                    .max(0.25)
                    * 1.75;
                let d = (tr.position - hit_pt).length();
                if d <= rad && d < best_score {
                    best_score = d;
                    best_ent = Some(ent);
                }
            }
        }
        best_ent
    }

    /// Recompiles all Vulkan `.slang` compute entry points from [`engine_shaders_dir`] and drops
    /// cached GPU pipelines so modified `.slang` files hot-reload live without restarting (`SHD-003`).
    pub fn reload_shaders(&mut self, vk_gpu: &monorok_rhi_vk::Vulkan13Device) -> bool {
        let fresh = Self::initialize(vk_gpu);
        if fresh.ui_spirv.is_none() {
            return false;
        }
        self.photon_spirv = fresh.photon_spirv;
        self.cluster_light_spirv = fresh.cluster_light_spirv;
        self.sky_lut_spirv = fresh.sky_lut_spirv;
        self.rt_spirv = fresh.rt_spirv;
        self.hist_build_spirv = fresh.hist_build_spirv;
        self.hist_resolve_spirv = fresh.hist_resolve_spirv;
        self.temporal_reproject_spirv = fresh.temporal_reproject_spirv;
        self.atrous_spirv = fresh.atrous_spirv;
        self.bloom_down_spirv = fresh.bloom_down_spirv;
        self.bloom_up_spirv = fresh.bloom_up_spirv;
        self.post_spirv = fresh.post_spirv;
        self.modern_clear_spirv = fresh.modern_clear_spirv;
        self.modern_depth_spirv = fresh.modern_depth_spirv;
        self.modern_vis64_spirv = fresh.modern_vis64_spirv;
        self.modern_hiz_spirv = fresh.modern_hiz_spirv;
        self.modern_shade_spirv = fresh.modern_shade_spirv;
        self.modern_two_phase_spirvs = fresh.modern_two_phase_spirvs;
        self.ui_bin_spirv = fresh.ui_bin_spirv;
        self.ui_spirv = fresh.ui_spirv;
        self.skin_batch_spirv = fresh.skin_batch_spirv;
        self.modern_skin_batch_spirv = fresh.modern_skin_batch_spirv;
        self.foliage_wind_spirv = fresh.foliage_wind_spirv;
        self.fsr_spirv = fresh.fsr_spirv;
        self.gpu_vfx_spirvs = fresh.gpu_vfx_spirvs;
        self.decal_spirv = fresh.decal_spirv;
        self.froxel_spirvs = fresh.froxel_spirvs;
        self.rt_froxel_inject_spirv = fresh.rt_froxel_inject_spirv;
        self.vsm_spirvs = fresh.vsm_spirvs;
        self.xray_particle_spirvs = fresh.xray_particle_spirvs;
        self.pipeline = None;
        self.modern_pipeline = None;
        true
    }

    /// Renders a hardware ray-traced Vulkan 1.3 renderer frame (`GPU-001`, `REN-H06`), or automatically
    /// dispatches the zero-RT-extension GPU `Visibility64` + `Hi-Z` + GGX PBR `Modern` rasterizer
    /// on non-RT GPUs or when [`monorok_scene::EngineAssetStore::force_modern_raster_tier`] is enabled.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn render_frame(
        &mut self,
        vk_gpu: &mut monorok_rhi_vk::Vulkan13Device,
        store: &mut monorok_scene::EngineAssetStore,
        world: &monorok_ecs::World,
        env: &monorok_scene::SceneEnvironment,
        ui_tree: Option<&mut monorok_ui::UiTree>,
        sprite_batcher: Option<&mut monorok_2d::SpriteBatcher>,
        canvas_2d: Option<&mut monorok_2d::Canvas2D>,
        interpolation_alpha: f32,
        width: u32,
        height: u32,
        time_seconds: f32,
        present_to_swapchain: bool,
        readback_rgba: bool,
    ) -> FrameOutcome {
        if self.ui_bin_spirv.is_none() || self.ui_spirv.is_none() {
            return FrameOutcome::Unavailable;
        }
        let want_modern = store.force_modern_raster_tier()
            || !monorok_rhi::GraphicsDevice::capabilities(vk_gpu).hardware_ray_tracing
            || self.rt_spirv.is_none();
        if want_modern
            && (self.modern_clear_spirv.is_none()
                || self.modern_depth_spirv.is_none()
                || self.modern_vis64_spirv.is_none()
                || self.modern_hiz_spirv.is_none()
                || self.modern_shade_spirv.is_none())
        {
            return FrameOutcome::Unavailable;
        }

        let Some(gpu_vfx_ready) = self.ensure_vulkan_renderer_and_resize(
            vk_gpu,
            store,
            world,
            want_modern,
            width,
            height,
            present_to_swapchain,
        ) else {
            return FrameOutcome::Unavailable;
        };

        self.sync_scene_meshes_and_materials(store, want_modern);

        let basis = crate::frame_prep::PreparedCameraBasis::from_env(env, width, height);
        let prev_time_seconds = self
            .prepared_scene
            .prev_time_seconds
            .unwrap_or(time_seconds);
        self.extract_and_cull_vk_instances(
            store,
            world,
            env,
            &basis,
            want_modern,
            interpolation_alpha,
            time_seconds,
        );
        let (ui_quad_count, ui_glyph_count) = self.encode_vk_ui_and_vfx_batches(
            store,
            ui_tree,
            sprite_batcher,
            canvas_2d,
            want_modern,
            gpu_vfx_ready,
            width,
            height,
        );

        if self.prepared_scene.instances.is_empty()
            && ui_quad_count == 0
            && ui_glyph_count == 0
            && store.overlay_rgba8().is_none()
            && !(gpu_vfx_ready && store.vfx_emitter_count() > 0)
        {
            return FrameOutcome::Unavailable;
        }

        let uniforms = self.pack_frame_uniforms_and_lights(
            store,
            world,
            env,
            &basis,
            width,
            height,
            time_seconds,
        );
        self.submit_vulkan_tier_frame(
            store,
            env,
            want_modern,
            &uniforms,
            ui_quad_count,
            ui_glyph_count,
            time_seconds,
            prev_time_seconds,
            present_to_swapchain,
            readback_rgba,
        )
    }

    fn active_ui_tile_capacity(&self, want_modern: bool) -> usize {
        if want_modern {
            self.modern_pipeline
                .as_ref()
                .map_or(0, |p| p.ui_tile_capacity() as usize)
        } else {
            self.pipeline
                .as_ref()
                .map_or(0, |p| p.ui_tile_capacity() as usize)
        }
    }
}
