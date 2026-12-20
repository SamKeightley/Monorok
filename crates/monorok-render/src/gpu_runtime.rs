//! Zero-copy `VulkanRenderer` + textured GPU UI/Sprite/Tilemap/MSDF frame orchestration
//! (`WindowedPersistentGpuCache`) shared by `monorok` and `monorok-studio` (`REN-H02`..`REN-H06`).

#[cfg(all(
    feature = "backend-vulkan",
    feature = "shaders",
    any(target_os = "windows", target_os = "linux")
))]
use std::collections::BTreeMap;

/// Resolves the engine's `.slang` shader directory (`./shaders` if present, otherwise Monorok's
/// Cargo Git-checkout `shaders/` folder) so downstream games find all built-in shaders automatically.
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

#[cfg(any(
    test,
    all(
        feature = "backend-vulkan",
        feature = "shaders",
        any(target_os = "windows", target_os = "linux")
    )
))]
type Static3x4CacheEntry = (u32, u64, monorok_ecs::Transform, [[f32; 4]; 3]);

#[cfg(any(
    test,
    all(
        feature = "backend-vulkan",
        feature = "shaders",
        any(target_os = "windows", target_os = "linux")
    )
))]
const STATIC_IDENTITY_3X4: [[f32; 4]; 3] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
];

#[cfg(any(
    test,
    all(
        feature = "backend-vulkan",
        feature = "shaders",
        any(target_os = "windows", target_os = "linux")
    )
))]
#[inline]
fn resolve_static_3x4_cached(
    cache: &mut Vec<Static3x4CacheEntry>,
    entity: monorok_ecs::Entity,
    chg_tick: u64,
    interp_tr: monorok_ecs::Transform,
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
    let m = interp_tr.to_matrix();
    let mat = [
        [m.cols[0][0], m.cols[1][0], m.cols[2][0], m.cols[3][0]],
        [m.cols[0][1], m.cols[1][1], m.cols[2][1], m.cols[3][1]],
        [m.cols[0][2], m.cols[1][2], m.cols[2][2], m.cols[3][2]],
    ];
    if ent_slot != usize::MAX {
        if ent_slot >= cache.len() {
            cache.resize(
                ent_slot + 1,
                (
                    u32::MAX,
                    0,
                    monorok_ecs::Transform::IDENTITY,
                    STATIC_IDENTITY_3X4,
                ),
            );
        }
        cache[ent_slot] = (entity.generation, chg_tick, interp_tr, mat);
    }
    mat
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
fn transform_local_sphere(
    tr: &monorok_ecs::Transform,
    local_c: monorok_math::Vec3,
    local_r: f32,
) -> [f32; 4] {
    let sv = monorok_math::Vec3::new(
        local_c.x * tr.scale.x,
        local_c.y * tr.scale.y,
        local_c.z * tr.scale.z,
    );
    let qv = monorok_math::Vec3::new(tr.rotation.x, tr.rotation.y, tr.rotation.z);
    let t = qv.cross(sv) * 2.0;
    let wc = tr.position + sv + t * tr.rotation.w + qv.cross(t);
    let max_sc = tr
        .scale
        .x
        .abs()
        .max(tr.scale.y.abs())
        .max(tr.scale.z.abs())
        .max(0.01);
    [wc.x, wc.y, wc.z, local_r * max_sc]
}

/// 4-wide Safe SIMD (`F32x4`) perspective camera-frustum sphere culler (`REN-005`, `GEN-008`).
///
/// Tests `centers_and_radii` (`[cx, cy, cz, world_radius]`) against the exact 5-plane infinite
/// Reverse-Z view frustum `(camera_eye, camera_fwd, camera_right, camera_up, tan_half_fov_y, aspect, near_z)`
/// in 4-wide `XMM`/`NEON` batches, writing visibility flags into `out_visible` (`0` steady-state
/// heap allocations) and returning the number of culled spheres.
#[allow(clippy::too_many_arguments)]
pub fn cull_spheres_perspective_simd4(
    centers_and_radii: &[[f32; 4]],
    camera_eye: monorok_math::Vec3,
    camera_fwd: monorok_math::Vec3,
    camera_right: monorok_math::Vec3,
    camera_up: monorok_math::Vec3,
    tan_half_fov_y: f32,
    aspect: f32,
    near_z: f32,
    out_visible: &mut Vec<bool>,
) -> u32 {
    use monorok_math::F32x4;

    out_visible.clear();
    out_visible.reserve(centers_and_radii.len());
    if centers_and_radii.is_empty() {
        return 0;
    }

    let tan_y = tan_half_fov_y.max(1e-3);
    let tan_x = (tan_y * aspect.max(1e-3)).max(1e-3);
    let sec_x = (1.0 + tan_x * tan_x).sqrt();
    let sec_y = (1.0 + tan_y * tan_y).sqrt();

    let eye_x = F32x4::splat(camera_eye.x);
    let eye_y = F32x4::splat(camera_eye.y);
    let eye_z = F32x4::splat(camera_eye.z);
    let rx = F32x4::splat(camera_right.x);
    let ry = F32x4::splat(camera_right.y);
    let rz = F32x4::splat(camera_right.z);
    let ux = F32x4::splat(camera_up.x);
    let uy = F32x4::splat(camera_up.y);
    let uz = F32x4::splat(camera_up.z);
    let fx = F32x4::splat(camera_fwd.x);
    let fy = F32x4::splat(camera_fwd.y);
    let fz = F32x4::splat(camera_fwd.z);
    let v_tan_x = F32x4::splat(tan_x);
    let v_tan_y = F32x4::splat(tan_y);
    let v_sec_x = F32x4::splat(sec_x);
    let v_sec_y = F32x4::splat(sec_y);

    let mut culled = 0u32;
    let chunks = centers_and_radii.chunks_exact(4);
    let rem = chunks.remainder();

    for c in chunks {
        let px = F32x4::new(c[0][0], c[1][0], c[2][0], c[3][0]) - eye_x;
        let py = F32x4::new(c[0][1], c[1][1], c[2][1], c[3][1]) - eye_y;
        let pz = F32x4::new(c[0][2], c[1][2], c[2][2], c[3][2]) - eye_z;
        let rad = F32x4::new(c[0][3], c[1][3], c[2][3], c[3][3]);

        let cam_x = (px * rx + py * ry + pz * rz).abs();
        let cam_y = (px * ux + py * uy + pz * uz).abs();
        let cam_z = px * fx + py * fy + pz * fz;

        let z_plus_r = (cam_z + rad).to_array();
        let x_slack = (cam_z * v_tan_x + rad * v_sec_x - cam_x).to_array();
        let y_slack = (cam_z * v_tan_y + rad * v_sec_y - cam_y).to_array();

        for lane in 0..4 {
            let vis = z_plus_r[lane] >= near_z && x_slack[lane] >= 0.0 && y_slack[lane] >= 0.0;
            out_visible.push(vis);
            if !vis {
                culled += 1;
            }
        }
    }

    for s in rem {
        let rel = monorok_math::Vec3::new(s[0], s[1], s[2]) - camera_eye;
        let r = s[3];
        let cx = rel.dot(camera_right).abs();
        let cy = rel.dot(camera_up).abs();
        let cz = rel.dot(camera_fwd);
        let vis =
            (cz + r) >= near_z && cx <= (cz * tan_x + r * sec_x) && cy <= (cz * tan_y + r * sec_y);
        out_visible.push(vis);
        if !vis {
            culled += 1;
        }
    }
    culled
}

/// 8-wide Safe SIMD (`F32x8` 256-bit `AVX2+FMA`) perspective camera-frustum sphere culler (`REN-005`, `GEN-008`).
#[allow(clippy::too_many_arguments)]
pub fn cull_spheres_perspective_simd8(
    centers_and_radii: &[[f32; 4]],
    camera_eye: monorok_math::Vec3,
    camera_fwd: monorok_math::Vec3,
    camera_right: monorok_math::Vec3,
    camera_up: monorok_math::Vec3,
    tan_half_fov_y: f32,
    aspect: f32,
    near_z: f32,
    out_visible: &mut Vec<bool>,
) -> u32 {
    use monorok_math::F32x8;

    out_visible.clear();
    out_visible.reserve(centers_and_radii.len());
    if centers_and_radii.is_empty() {
        return 0;
    }

    let tan_y = tan_half_fov_y.max(1e-3);
    let tan_x = (tan_y * aspect.max(1e-3)).max(1e-3);
    let sec_x = (1.0 + tan_x * tan_x).sqrt();
    let sec_y = (1.0 + tan_y * tan_y).sqrt();

    let eye_x = F32x8::splat(camera_eye.x);
    let eye_y = F32x8::splat(camera_eye.y);
    let eye_z = F32x8::splat(camera_eye.z);
    let rx = F32x8::splat(camera_right.x);
    let ry = F32x8::splat(camera_right.y);
    let rz = F32x8::splat(camera_right.z);
    let ux = F32x8::splat(camera_up.x);
    let uy = F32x8::splat(camera_up.y);
    let uz = F32x8::splat(camera_up.z);
    let fx = F32x8::splat(camera_fwd.x);
    let fy = F32x8::splat(camera_fwd.y);
    let fz = F32x8::splat(camera_fwd.z);
    let v_tan_x = F32x8::splat(tan_x);
    let v_tan_y = F32x8::splat(tan_y);
    let v_sec_x = F32x8::splat(sec_x);
    let v_sec_y = F32x8::splat(sec_y);
    let v_near = F32x8::splat(near_z);

    let mut culled = 0u32;
    let chunks = centers_and_radii.chunks_exact(8);
    let rem = chunks.remainder();

    for c in chunks {
        let px = F32x8::new(
            c[0][0], c[1][0], c[2][0], c[3][0], c[4][0], c[5][0], c[6][0], c[7][0],
        ) - eye_x;
        let py = F32x8::new(
            c[0][1], c[1][1], c[2][1], c[3][1], c[4][1], c[5][1], c[6][1], c[7][1],
        ) - eye_y;
        let pz = F32x8::new(
            c[0][2], c[1][2], c[2][2], c[3][2], c[4][2], c[5][2], c[6][2], c[7][2],
        ) - eye_z;
        let rad = F32x8::new(
            c[0][3], c[1][3], c[2][3], c[3][3], c[4][3], c[5][3], c[6][3], c[7][3],
        );

        let cam_x = px.mul_add(rx, py.mul_add(ry, pz * rz)).abs();
        let cam_y = px.mul_add(ux, py.mul_add(uy, pz * uz)).abs();
        let cam_z = px.mul_add(fx, py.mul_add(fy, pz * fz));

        let m_z = (cam_z + rad - v_near).non_negative_mask();
        let m_x = (cam_z.mul_add(v_tan_x, rad * v_sec_x) - cam_x).non_negative_mask();
        let m_y = (cam_z.mul_add(v_tan_y, rad * v_sec_y) - cam_y).non_negative_mask();
        let vis_mask = m_z & m_x & m_y;

        for lane in 0..8 {
            let vis = (vis_mask & (1u8 << lane)) != 0;
            out_visible.push(vis);
            if !vis {
                culled += 1;
            }
        }
    }

    for s in rem {
        let rel = monorok_math::Vec3::new(s[0], s[1], s[2]) - camera_eye;
        let r = s[3];
        let cx = rel.dot(camera_right).abs();
        let cy = rel.dot(camera_up).abs();
        let cz = rel.dot(camera_fwd);
        let vis =
            (cz + r) >= near_z && cx <= (cz * tan_x + r * sec_x) && cy <= (cz * tan_y + r * sec_y);
        out_visible.push(vis);
        if !vis {
            culled += 1;
        }
    }
    culled
}

/// Output of [`WindowedPersistentGpuCache::render_frame`] and [`Dx12PersistentGpuCache::render_frame`].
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
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FrameOutcome {
    /// Frame executed & presented directly on GPU via zero-copy `vkCmdCopyBufferToImage`.
    PresentedZeroCopy,
    /// Frame executed on GPU and read back to CPU (`RGBA8`) for screenshot saving or off-screen testing.
    ReadbackRgba(Vec<u8>),
    /// Hardware ray tracing unavailable; caller should use software fallback presenter.
    Unavailable,
}

#[cfg(all(
    feature = "backend-vulkan",
    feature = "shaders",
    any(target_os = "windows", target_os = "linux")
))]
fn encode_store_gpu_materials(
    store: &monorok_scene::EngineAssetStore,
    tex_slot_to_tile: &[u32],
    hires_cap: u32,
    bindless_cap: u32,
) -> Vec<monorok_rhi_vk::GpuMaterial> {
    let resolve_mat_tex = |ts: u32| -> Option<u32> {
        if (ts & monorok_scene::EngineAssetStore::BINDLESS_TEXTURE_ID_FLAG) != 0 {
            let slot = ts & !monorok_scene::EngineAssetStore::BINDLESS_TEXTURE_ID_FLAG;
            (slot < bindless_cap).then_some(monorok_rhi_vk::BINDLESS_3D_TILE_OFFSET + slot)
        } else if (ts & monorok_scene::EngineAssetStore::HIRES_3D_TEXTURE_ID_FLAG) != 0 {
            let slot = ts & !monorok_scene::EngineAssetStore::HIRES_3D_TEXTURE_ID_FLAG;
            (slot < hires_cap).then_some(monorok_rhi_vk::HIRES_3D_TILE_OFFSET + slot)
        } else {
            tex_slot_to_tile.get(ts as usize).copied()
        }
    };
    store
        .materials()
        .iter()
        .enumerate()
        .map(|(idx, mat)| {
            let albedo_tile = mat
                .albedo_texture
                .and_then(resolve_mat_tex)
                .unwrap_or(if idx == 0 {
                    0
                } else {
                    monorok_rhi_vk::PbrAtlasPacker::TILE_WHITE_ALBEDO
                });
            let normal_tile = mat.normal_texture.and_then(resolve_mat_tex).unwrap_or(
                if mat.albedo_texture.is_none() && idx == 0 {
                    1
                } else {
                    monorok_rhi_vk::PbrAtlasPacker::TILE_FLAT_NORMAL
                },
            );
            let mr_tile = mat
                .metallic_roughness_texture
                .and_then(resolve_mat_tex)
                .unwrap_or(monorok_rhi_vk::PbrAtlasPacker::TILE_NEUTRAL_MR);
            let is_glass = mat.base_color[3] < 0.98 && mat.alpha_cutoff <= 0.0;
            let slot_w = if is_glass {
                mat.ior.clamp(1.01, 2.65)
            } else {
                mat.subsurface
            };
            let resolve_detail = |opt: Option<u32>| -> u32 {
                opt.and_then(resolve_mat_tex)
                    .unwrap_or(monorok_rhi_vk::PbrAtlasPacker::TILE_WHITE_ALBEDO)
            };
            let mask_tile_plus_1 = mat
                .splat_mask_texture
                .and_then(resolve_mat_tex)
                .map_or(0.0, |t| (t + 1) as f32);
            monorok_rhi_vk::GpuMaterial {
                base_color: mat.base_color,
                emissive_metallic: [
                    mat.emissive[0],
                    mat.emissive[1],
                    mat.emissive[2],
                    mat.metallic,
                ],
                rough_uv_cutoff_coat: [
                    mat.roughness,
                    mat.uv_scale,
                    mat.alpha_cutoff,
                    mat.clearcoat,
                ],
                coat_rough_sheen_subsurf: [
                    mat.clearcoat_roughness,
                    mat.sheen_roughness,
                    mat.sheen_intensity,
                    slot_w,
                ],
                tiles: [
                    albedo_tile,
                    normal_tile,
                    mr_tile,
                    monorok_rhi_vk::pack_material_optical_flags(
                        false,
                        mat.thin_film_iridescence,
                        mat.thin_film_thickness_nm,
                        mat.spectral_dispersion,
                    ),
                ],
                splat_detail_tiles: [
                    resolve_detail(mat.splat_detail_textures[0]),
                    resolve_detail(mat.splat_detail_textures[1]),
                    resolve_detail(mat.splat_detail_textures[2]),
                    resolve_detail(mat.splat_detail_textures[3]),
                ],
                splat_params: [
                    mask_tile_plus_1,
                    mat.splat_detail_scale.max(0.05),
                    mat.splat_uv_per_metre.max(0.0),
                    f32::from(mat.particle_blend_mode),
                ],
            }
        })
        .collect()
}

#[cfg(all(
    feature = "backend-vulkan",
    feature = "shaders",
    any(target_os = "windows", target_os = "linux")
))]
const IDENTITY_3X4: [[f32; 4]; 3] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
];

/// Persistent hardware ray-traced GPU pipeline cache (`VulkanRenderer` + compiled SPIR-V + MSDF atlas).
#[cfg(all(
    feature = "backend-vulkan",
    feature = "shaders",
    any(target_os = "windows", target_os = "linux")
))]
type AsyncBc7LayerResult = (u32, Vec<(u32, u32, Vec<u8>)>);

#[cfg(all(
    feature = "backend-vulkan",
    feature = "shaders",
    any(target_os = "windows", target_os = "linux")
))]
pub struct WindowedPersistentGpuCache {
    photon_spirv: Option<Vec<u8>>,
    cluster_light_spirv: Option<Vec<u8>>,
    rt_spirv: Option<Vec<u8>>,
    hist_build_spirv: Option<Vec<u8>>,
    hist_resolve_spirv: Option<Vec<u8>>,
    atrous_spirv: Option<Vec<u8>>,
    post_spirv: Option<Vec<u8>>,
    modern_clear_spirv: Option<Vec<u8>>,
    modern_depth_spirv: Option<Vec<u8>>,
    modern_vis64_spirv: Option<Vec<u8>>,
    modern_hiz_spirv: Option<Vec<u8>>,
    modern_shade_spirv: Option<Vec<u8>>,
    modern_two_phase_spirvs: Option<[Vec<u8>; 5]>,
    ui_bin_spirv: Option<Vec<u8>>,
    ui_spirv: Option<Vec<u8>>,
    skin_spirv: Option<Vec<u8>>,
    skin_batch_spirv: Option<Vec<u8>>,
    modern_skin_batch_spirv: Option<Vec<u8>>,
    hiz_spirv: Option<Vec<u8>>,
    fsr_spirv: Option<Vec<u8>>,
    gpu_vfx_spirvs: Option<[Vec<u8>; 3]>,
    decal_spirv: Option<Vec<u8>>,
    froxel_spirvs: Option<[Vec<u8>; 3]>,
    vsm_spirvs: Option<[Vec<u8>; 5]>,
    xray_particle_spirvs: Option<[Vec<u8>; 7]>,
    msdf_atlas_w: u32,
    msdf_atlas_h: u32,
    msdf_atlas_rgba: Vec<u8>,
    msdf_atlas: monorok_2d::MsdfGlyphAtlas,
    pipeline: Option<monorok_rhi_vk::VulkanRenderer>,
    modern_pipeline: Option<monorok_rhi_vk::VulkanModernRasterPipeline>,
    mesh_id_to_slot: BTreeMap<u32, u32>,
    mesh_slot_vec: Vec<u32>,
    mesh_id_meta: BTreeMap<u32, (usize, usize, bool)>,
    tex_slot_to_tile: Vec<u32>,
    skin_bind_cache: BTreeMap<u32, Vec<monorok_rhi::GpuBindSkinVertex>>,
    ui_tex_uploaded_count: usize,
    hires_tex_uploaded_count: usize,
    compressed_tex_uploaded_count: usize,
    bc7_uploaded_count: usize,
    bc7_array: Option<monorok_rhi_vk::VulkanBc7MaterialArray>,
    instances_scratch: Vec<monorok_rhi_vk::GpuRtMeshInstance>,
    lights_scratch: Vec<monorok_rhi_vk::GpuPunctualLight>,
    stamps_scratch: Vec<monorok_rhi_vk::GpuPhysicsSurfaceStamp>,
    ui_quads_scratch: Vec<monorok_2d::GpuUiQuadCmd>,
    ui_glyphs_scratch: Vec<monorok_2d::GpuMsdfGlyphCmd>,
    ui_quads_bytes_scratch: Vec<u8>,
    ui_glyphs_bytes_scratch: Vec<u8>,
    dirty_ids_scratch: Vec<u32>,
    gpu_vfx_cmds_scratch: Vec<monorok_rhi_vk::GpuVfxEmitterCmd>,
    xray_dispatches_scratch: Vec<monorok_rhi_vk::GpuXrayParticleDispatch>,
    prev_view_proj: Option<monorok_math::Mat4>,
    prev_camera_eye: Option<monorok_math::Vec3>,
    prev_camera_fwd: Option<monorok_math::Vec3>,
    prev_time_seconds: Option<f32>,
    direct_instances_scratch: Vec<monorok_scene::DirectGpuInstanceDesc>,
    cull_spheres_scratch: Vec<[f32; 4]>,
    cull_vis_scratch: Vec<bool>,
    interp_transforms_scratch: Vec<(monorok_ecs::Transform, monorok_ecs::Transform)>,
    cand_renderables_scratch: Vec<(monorok_ecs::Entity, monorok_ecs::Renderable)>,
    static_3x4_cache: Vec<Static3x4CacheEntry>,
    async_bc7_tx: std::sync::mpsc::Sender<AsyncBc7LayerResult>,
    async_bc7_rx: std::sync::mpsc::Receiver<AsyncBc7LayerResult>,
    bc7_queued_count: usize,
    built_generation: u64,
    built_extent: (u32, u32),
    built_modern_mode: bool,
    bc7_array_vram_bytes: u64,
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
        let vsm_path = shaders_dir.join("vsm_shadow.slang");
        let xray_part_path = shaders_dir.join("xray_particles_gpu.slang");

        let mut reqs: Vec<(&std::path::Path, &'static str)> = Vec::with_capacity(48);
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
                push_req!("pbr", &shader_path, "csPrimaryReStirGiVolumetrics"),
                push_req!("pbr", &shader_path, "csBuildLuminanceHistogram"),
                push_req!("pbr", &shader_path, "csResolveLuminanceHistogram"),
                push_req!("pbr", &shader_path, "csSvgfAtrousWavelet"),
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
                push_req!("skin", &skin_path, "csSkinVertices"),
                push_req!("skin", &skin_path, "csSkinVerticesBatch"),
                push_req!("skin", &skin_path, "csSkinModernVerticesBatch"),
                push_req!("skin", &skin_path, "csDownsampleHiZMip"),
            ])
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
            rt_spirv,
            hist_build_spirv,
            hist_resolve_spirv,
            atrous_spirv,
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
            )
        } else {
            (None, None, None, None, None, None, None)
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
        let (skin_spirv, skin_batch_spirv, modern_skin_batch_spirv, hiz_spirv) =
            if let Some(ids) = skin_ids {
                (take(ids[0]), take(ids[1]), take(ids[2]), take(ids[3]))
            } else {
                (None, None, None, None)
            };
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
        let (async_bc7_tx, async_bc7_rx) = std::sync::mpsc::channel();

        Self {
            photon_spirv,
            cluster_light_spirv,
            rt_spirv,
            hist_build_spirv,
            hist_resolve_spirv,
            atrous_spirv,
            post_spirv,
            modern_clear_spirv,
            modern_depth_spirv,
            modern_vis64_spirv,
            modern_hiz_spirv,
            modern_shade_spirv,
            modern_two_phase_spirvs,
            ui_bin_spirv,
            ui_spirv,
            skin_spirv,
            skin_batch_spirv,
            modern_skin_batch_spirv,
            hiz_spirv,
            fsr_spirv,
            gpu_vfx_spirvs,
            decal_spirv,
            froxel_spirvs,
            vsm_spirvs,
            xray_particle_spirvs,
            msdf_atlas_w,
            msdf_atlas_h,
            msdf_atlas_rgba,
            msdf_atlas,
            pipeline: None,
            modern_pipeline: None,
            mesh_id_to_slot: BTreeMap::new(),
            mesh_slot_vec: Vec::new(),
            mesh_id_meta: BTreeMap::new(),
            tex_slot_to_tile: Vec::new(),
            skin_bind_cache: BTreeMap::new(),
            ui_tex_uploaded_count: 0,
            hires_tex_uploaded_count: 0,
            compressed_tex_uploaded_count: 0,
            bc7_uploaded_count: 0,
            bc7_array: None,
            instances_scratch: Vec::with_capacity(256),
            lights_scratch: Vec::with_capacity(32),
            stamps_scratch: Vec::with_capacity(32),
            ui_quads_scratch: Vec::with_capacity(256),
            ui_glyphs_scratch: Vec::with_capacity(1024),
            ui_quads_bytes_scratch: Vec::with_capacity(256 * 64),
            ui_glyphs_bytes_scratch: Vec::with_capacity(1024 * 48),
            dirty_ids_scratch: Vec::with_capacity(16),
            gpu_vfx_cmds_scratch: Vec::new(),
            xray_dispatches_scratch: Vec::new(),
            prev_view_proj: None,
            prev_camera_eye: None,
            prev_camera_fwd: None,
            prev_time_seconds: None,
            direct_instances_scratch: Vec::with_capacity(256),
            cull_spheres_scratch: Vec::with_capacity(256),
            cull_vis_scratch: Vec::with_capacity(256),
            interp_transforms_scratch: Vec::with_capacity(256),
            cand_renderables_scratch: Vec::with_capacity(256),
            static_3x4_cache: Vec::new(),
            async_bc7_tx,
            async_bc7_rx,
            bc7_queued_count: 0,
            built_generation: 0,
            built_extent: (0, 0),
            built_modern_mode: false,
            bc7_array_vram_bytes: 0,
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
        self.bc7_array_vram_bytes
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
        self.rt_spirv = fresh.rt_spirv;
        self.hist_build_spirv = fresh.hist_build_spirv;
        self.hist_resolve_spirv = fresh.hist_resolve_spirv;
        self.atrous_spirv = fresh.atrous_spirv;
        self.post_spirv = fresh.post_spirv;
        self.modern_clear_spirv = fresh.modern_clear_spirv;
        self.modern_depth_spirv = fresh.modern_depth_spirv;
        self.modern_vis64_spirv = fresh.modern_vis64_spirv;
        self.modern_hiz_spirv = fresh.modern_hiz_spirv;
        self.modern_shade_spirv = fresh.modern_shade_spirv;
        self.modern_two_phase_spirvs = fresh.modern_two_phase_spirvs;
        self.ui_bin_spirv = fresh.ui_bin_spirv;
        self.ui_spirv = fresh.ui_spirv;
        self.skin_spirv = fresh.skin_spirv;
        self.skin_batch_spirv = fresh.skin_batch_spirv;
        self.modern_skin_batch_spirv = fresh.modern_skin_batch_spirv;
        self.hiz_spirv = fresh.hiz_spirv;
        self.fsr_spirv = fresh.fsr_spirv;
        self.gpu_vfx_spirvs = fresh.gpu_vfx_spirvs;
        self.decal_spirv = fresh.decal_spirv;
        self.froxel_spirvs = fresh.froxel_spirvs;
        self.vsm_spirvs = fresh.vsm_spirvs;
        self.xray_particle_spirvs = fresh.xray_particle_spirvs;
        self.pipeline = None;
        self.modern_pipeline = None;
        true
    }

    /// Renders a hardware ray-traced Vulkan 1.3 renderer frame (`GPU-001`, `REN-H06`), or automatically
    /// dispatches the zero-RT-extension GPU `Visibility64` + `Hi-Z` + GGX PBR `Modern` rasterizer
    /// on non-RT GPUs or when [`monorok_scene::EngineAssetStore::force_modern_raster_tier`] is enabled.
    ///
    /// # Errors
    /// Returns [`monorok_rhi::RhiError`] if GPU execution fails.
    #[inline(never)]
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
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
        let (Some(ui_bin_spv), Some(ui_spv)) =
            (self.ui_bin_spirv.as_deref(), self.ui_spirv.as_deref())
        else {
            return FrameOutcome::Unavailable;
        };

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

        let extent_changed = self.built_extent != (width, height);
        let topology_changed = self.built_generation != store.topology_generation();
        let mode_changed = self.built_modern_mode != want_modern;

        // Fast resize path: if ONLY the viewport dimensions changed (`!mode_changed`),
        // resize resolution-dependent GPU attachments in place without rebuilding BLASes, textures, or PSOs!
        if !want_modern && self.pipeline.is_some() && extent_changed && !mode_changed {
            if let Some(ref mut pipe) = self.pipeline {
                if pipe.resize_attachments(width, height).is_ok() {
                    self.built_extent = (width, height);
                    self.prev_view_proj = None;
                } else {
                    self.pipeline = None;
                }
            }
        } else if want_modern && self.modern_pipeline.is_some() && extent_changed && !mode_changed {
            if let Some(ref mut mpipe) = self.modern_pipeline {
                if mpipe.resize_attachments(width, height).is_ok() {
                    self.built_extent = (width, height);
                    self.prev_view_proj = None;
                } else {
                    self.modern_pipeline = None;
                }
            }
        }

        // Incremental streaming fast-path: when runtime models, materials, or textures are appended
        // (`topology_changed` while all previously built meshes & 3D textures remain intact), stream
        // ONLY the newly added BLASes/vertices and atlas tiles without tearing down the GPU pipeline!
        let mut need_full_rebuild = if want_modern {
            self.modern_pipeline.is_none() || mode_changed
        } else {
            self.pipeline.is_none() || mode_changed
        };
        if want_modern && !need_full_rebuild && topology_changed {
            let new_mesh_count = store.meshes().len().saturating_sub(self.mesh_id_meta.len());
            let can_append = if let Some(ref mpipe) = self.modern_pipeline {
                new_mesh_count <= 64
                    && store.textures().len() >= self.tex_slot_to_tile.len()
                    && (7 + store.textures().len() as u32) <= mpipe.pbr_tile_capacity()
                    && store.materials().len().max(1) <= mpipe.material_capacity()
                    && self.mesh_id_meta.iter().all(|(&id, &(vc, ic, def))| {
                        store.meshes().get(&id).is_some_and(|m| {
                            m.positions.len() == vc && m.indices.len() == ic && m.deformable == def
                        })
                    })
            } else {
                false
            };

            if can_append {
                let mut stream_ok = true;
                if let Some(ref mut mpipe) = self.modern_pipeline {
                    let old_tex_len = self.tex_slot_to_tile.len();
                    for (tex_idx, tex) in store.textures().iter().enumerate().skip(old_tex_len) {
                        let tile_idx = 7 + (tex_idx as u32);
                        if mpipe
                            .queue_pbr_atlas_tile_update(
                                tile_idx, tex.width, tex.height, &tex.rgba8,
                            )
                            .is_ok()
                        {
                            self.tex_slot_to_tile.push(tile_idx);
                        } else {
                            stream_ok = false;
                            break;
                        }
                    }

                    if stream_ok {
                        let mut new_ids = Vec::new();
                        let mut new_meshes = Vec::new();
                        let mut new_deform = Vec::new();
                        for (&mesh_id, m) in store.meshes() {
                            if !self.mesh_id_to_slot.contains_key(&mesh_id) {
                                new_ids.push((
                                    mesh_id,
                                    (m.positions.len(), m.indices.len(), m.deformable),
                                ));
                                new_meshes.push(monorok_rhi_vk::GpuRtMeshAsset {
                                    positions: m.positions.clone(),
                                    normals: m.normals.clone(),
                                    uvs: m.uvs.clone(),
                                    indices: m.indices.clone(),
                                });
                                new_deform.push(m.deformable);
                            }
                        }
                        if !new_meshes.is_empty() {
                            let base_slot = mpipe.mesh_count() as u32;
                            if mpipe.append_meshes(&new_meshes, &new_deform).is_ok() {
                                for (idx, (mesh_id, meta)) in new_ids.into_iter().enumerate() {
                                    let slot = base_slot + idx as u32;
                                    self.mesh_id_to_slot.insert(mesh_id, slot);
                                    let id_usize = mesh_id as usize;
                                    if id_usize >= self.mesh_slot_vec.len() {
                                        self.mesh_slot_vec.resize(id_usize + 1, u32::MAX);
                                    }
                                    self.mesh_slot_vec[id_usize] = slot;
                                    self.mesh_id_meta.insert(mesh_id, meta);
                                }
                            } else {
                                stream_ok = false;
                            }
                        }
                    }

                    if stream_ok {
                        let gpu_mats =
                            encode_store_gpu_materials(store, &self.tex_slot_to_tile, 0, 0);
                        mpipe.update_materials(&gpu_mats);
                    }
                }
                if stream_ok {
                    self.built_generation = store.topology_generation();
                    let _ = store.take_materials_dirty();
                } else {
                    need_full_rebuild = true;
                }
            } else {
                need_full_rebuild = true;
            }
        } else if !want_modern && !need_full_rebuild && topology_changed {
            let new_mesh_count = store.meshes().len().saturating_sub(self.mesh_id_meta.len());
            let can_append = if let Some(ref pipe) = self.pipeline {
                new_mesh_count <= 64
                    && store.textures().len() >= self.tex_slot_to_tile.len()
                    && (7 + store.textures().len() as u32) <= pipe.pbr_tile_capacity()
                    && self.mesh_id_meta.iter().all(|(&id, &(vc, ic, def))| {
                        store.meshes().get(&id).is_some_and(|m| {
                            m.positions.len() == vc && m.indices.len() == ic && m.deformable == def
                        })
                    })
            } else {
                false
            };

            if can_append {
                let mut stream_ok = true;
                if let Some(ref mut pipe) = self.pipeline {
                    let old_tex_len = self.tex_slot_to_tile.len();
                    for (tex_idx, tex) in store.textures().iter().enumerate().skip(old_tex_len) {
                        let tile_idx = 7 + (tex_idx as u32);
                        if pipe
                            .queue_pbr_atlas_tile_update(
                                tile_idx, tex.width, tex.height, &tex.rgba8,
                            )
                            .is_ok()
                        {
                            self.tex_slot_to_tile.push(tile_idx);
                        } else {
                            stream_ok = false;
                            break;
                        }
                    }

                    if stream_ok {
                        let mats = store.materials();
                        let max_mat_idx = mats.len().saturating_sub(1);
                        let mut cutout_meshes = std::collections::BTreeSet::new();
                        for (_, r) in world.renderables.iter() {
                            let m_idx = (r.material_slot as usize).min(max_mat_idx);
                            if mats
                                .get(m_idx)
                                .is_some_and(|m| m.alpha_cutoff > 0.0 || m.particle_blend_mode != 0)
                            {
                                cutout_meshes.insert(r.meshlet_asset_id);
                            }
                        }
                        let mut new_ids = Vec::new();
                        let mut new_meshes = Vec::new();
                        let mut new_deform = Vec::new();
                        let mut new_opaque = Vec::new();
                        for (&mesh_id, m) in store.meshes() {
                            if !self.mesh_id_to_slot.contains_key(&mesh_id) {
                                new_ids.push((
                                    mesh_id,
                                    (m.positions.len(), m.indices.len(), m.deformable),
                                ));
                                new_meshes.push(monorok_rhi_vk::GpuRtMeshAsset {
                                    positions: m.positions.clone(),
                                    normals: m.normals.clone(),
                                    uvs: m.uvs.clone(),
                                    indices: m.indices.clone(),
                                });
                                new_deform.push(m.deformable);
                                new_opaque.push(!cutout_meshes.contains(&mesh_id));
                            }
                        }
                        if !new_meshes.is_empty() {
                            let base_slot = pipe.mesh_count() as u32;
                            if pipe
                                .append_meshes(&new_meshes, &new_deform, &new_opaque)
                                .is_ok()
                            {
                                for (idx, (mesh_id, meta)) in new_ids.into_iter().enumerate() {
                                    let slot = base_slot + idx as u32;
                                    self.mesh_id_to_slot.insert(mesh_id, slot);
                                    let id_usize = mesh_id as usize;
                                    if id_usize >= self.mesh_slot_vec.len() {
                                        self.mesh_slot_vec.resize(id_usize + 1, u32::MAX);
                                    }
                                    self.mesh_slot_vec[id_usize] = slot;
                                    self.mesh_id_meta.insert(mesh_id, meta);
                                }
                            } else {
                                stream_ok = false;
                            }
                        }
                    }

                    if stream_ok {
                        let hires_cap = pipe.hires_3d_layer_capacity();
                        let bindless_cap = pipe.bindless_3d_texture_capacity();
                        let gpu_mats = encode_store_gpu_materials(
                            store,
                            &self.tex_slot_to_tile,
                            hires_cap,
                            bindless_cap,
                        );
                        if pipe.update_materials(&gpu_mats).is_err() {
                            stream_ok = false;
                        }
                    }
                }
                if stream_ok {
                    self.built_generation = store.topology_generation();
                    let _ = store.take_materials_dirty();
                } else {
                    need_full_rebuild = true;
                }
            } else {
                need_full_rebuild = true;
            }
        }

        if need_full_rebuild {
            self.pipeline = None;
            self.modern_pipeline = None;

            let interactive = present_to_swapchain || width >= 640;
            let (pbr_w, pbr_h, tile_px) = if interactive {
                // Pre-allocate full `32×32 = 1,024`-tile (`256×256` per tile = `8192×8192`) sparse
                // `DEVICE_LOCAL` atlas so streaming hundreds of runtime textures never reallocates!
                (8_192u32, 8_192u32, 256u32)
            } else {
                let total_est = (store.textures().len() as u32).saturating_add(8);
                let mut g = 2u32;
                while g.saturating_mul(g) < total_est {
                    g = g.saturating_mul(2);
                }
                (g * 64, g * 64, 64)
            };
            let mut packer = monorok_rhi_vk::PbrAtlasPacker::with_tile_size(tile_px);
            let mut tex_slot_to_tile = Vec::with_capacity(store.textures().len());
            for tex in store.textures() {
                tex_slot_to_tile.push(packer.add_rgba8_texture(tex.width, tex.height, &tex.rgba8));
            }

            if store.bc7_material_array_enabled() {
                if self.bc7_array.is_none() {
                    self.bc7_array = vk_gpu.create_bc7_material_array(16, 16, 3, 64).ok();
                }
                self.bc7_uploaded_count = 0;
                if let Some(ref arr) = self.bc7_array {
                    self.bc7_array_vram_bytes = arr.vram_bytes();
                }
            } else {
                self.bc7_array = None;
                self.bc7_uploaded_count = 0;
                self.bc7_array_vram_bytes = 0;
            }
            self.skin_bind_cache.clear();

            let mats = store.materials();
            let max_mat_idx = mats.len().saturating_sub(1);
            let mut cutout_meshes = std::collections::BTreeSet::new();
            for (_, r) in world.renderables.iter() {
                let m_idx = (r.material_slot as usize).min(max_mat_idx);
                if mats
                    .get(m_idx)
                    .is_some_and(|m| m.alpha_cutoff > 0.0 || m.particle_blend_mode != 0)
                {
                    cutout_meshes.insert(r.meshlet_asset_id);
                }
            }
            let mut gpu_meshes = Vec::with_capacity(store.meshes().len());
            let mut deform_flags = Vec::with_capacity(store.meshes().len());
            let mut opaque_flags = Vec::with_capacity(store.meshes().len());
            let mut id_map = BTreeMap::new();
            let mut meta_map = BTreeMap::new();
            for (&mesh_id, m) in store.meshes() {
                let slot = gpu_meshes.len() as u32;
                id_map.insert(mesh_id, slot);
                meta_map.insert(mesh_id, (m.positions.len(), m.indices.len(), m.deformable));
                gpu_meshes.push(monorok_rhi_vk::GpuRtMeshAsset {
                    positions: m.positions.clone(),
                    normals: m.normals.clone(),
                    uvs: m.uvs.clone(),
                    indices: m.indices.clone(),
                });
                deform_flags.push(m.deformable);
                opaque_flags.push(!cutout_meshes.contains(&mesh_id));
            }

            let est_hires_cap = if want_modern {
                0
            } else if interactive {
                monorok_rhi_vk::HIRES_3D_INTERACTIVE_LAYERS
            } else {
                2
            };
            let est_bindless_cap = if want_modern {
                0
            } else {
                monorok_rhi_vk::MAX_BINDLESS_3D_TEXTURES
            };
            let gpu_mats = encode_store_gpu_materials(
                store,
                &tex_slot_to_tile,
                est_hires_cap,
                est_bindless_cap,
            );

            if want_modern {
                if let (Some(mc), Some(md), Some(mv), Some(mh), Some(ms)) = (
                    self.modern_clear_spirv.as_deref(),
                    self.modern_depth_spirv.as_deref(),
                    self.modern_vis64_spirv.as_deref(),
                    self.modern_hiz_spirv.as_deref(),
                    self.modern_shade_spirv.as_deref(),
                ) {
                    let (mod_w, mod_h, pbr_rgba8) = if interactive {
                        (pbr_w, pbr_h, Vec::new())
                    } else {
                        packer.build_atlas_rgba8()
                    };
                    let mut created = vk_gpu
                        .create_modern_raster_pipeline(&monorok_rhi_vk::ModernRasterInitDesc {
                            clear_spirv: mc,
                            clear_entry: "csClearModernVisBuffers",
                            depth_spirv: md,
                            depth_entry: "csRasterDepthPrepass",
                            vis64_spirv: mv,
                            vis64_entry: "csRasterVis64Write",
                            hiz_spirv: mh,
                            hiz_entry: "csBuildModernHiZMip",
                            shade_spirv: ms,
                            shade_entry: "csShadeModernVis64PbrAndPost",
                            ui_bin_spirv: ui_bin_spv,
                            ui_bin_entry: "csBinUiTiles",
                            ui_spirv: ui_spv,
                            ui_entry: "csCompositeUiSpritesAndMsdf",
                            width,
                            height,
                            meshes: &gpu_meshes,
                            deformable_flags: &deform_flags,
                            materials: &gpu_mats,
                            pbr_atlas_w: mod_w,
                            pbr_atlas_h: mod_h,
                            pbr_atlas_tile_px: packer.tile_px(),
                            pbr_atlas_rgba8: &pbr_rgba8,
                            msdf_atlas_w: self.msdf_atlas_w,
                            msdf_atlas_h: self.msdf_atlas_h,
                            msdf_atlas_rgba8: &self.msdf_atlas_rgba,
                        })
                        .ok();
                    if let Some(ref mut mpipe) = created {
                        if interactive {
                            let _ = mpipe.upload_pbr_tiles_batch(packer.tiles());
                        }
                        if let Some(ref tp) = self.modern_two_phase_spirvs {
                            let _ = mpipe.enable_two_phase_indirect_culling(
                                &tp[0], &tp[1], &tp[2], &tp[3], &tp[4],
                            );
                        }
                        if let Some(ref msb) = self.modern_skin_batch_spirv {
                            let _ = mpipe.enable_gpu_skinning(msb);
                        }
                        if let Some(ref fsr_spv) = self.fsr_spirv {
                            let _ = mpipe.enable_fsr_upscaler(fsr_spv);
                        }
                        if let Some([ref v0, ref v1, ref v2]) = self.gpu_vfx_spirvs {
                            let _ = mpipe.enable_gpu_vfx_pool(v0, v1, v2);
                        }
                        if self.decal_spirv.is_some()
                            || self.froxel_spirvs.is_some()
                            || self.vsm_spirvs.is_some()
                        {
                            let _ = mpipe.enable_vsm_decal_fog_stack(
                                self.decal_spirv.as_deref(),
                                self.froxel_spirvs.as_ref(),
                                self.vsm_spirvs.as_ref(),
                            );
                        }
                    }
                    self.modern_pipeline = created;
                }
            } else if let (
                Some(photon_spv),
                Some(rt_spv),
                Some(hb_spv),
                Some(hr_spv),
                Some(post_spv),
            ) = (
                self.photon_spirv.as_deref(),
                self.rt_spirv.as_deref(),
                self.hist_build_spirv.as_deref(),
                self.hist_resolve_spirv.as_deref(),
                self.post_spirv.as_deref(),
            ) {
                let mut created = vk_gpu
                    .create_renderer(&monorok_rhi_vk::RendererInitDesc {
                        photon_spirv: photon_spv,
                        photon_entry: "csEmitCausticPhotons",
                        rt_spirv: rt_spv,
                        rt_entry: "csPrimaryReStirGiVolumetrics",
                        hist_build_spirv: hb_spv,
                        hist_build_entry: "csBuildLuminanceHistogram",
                        hist_resolve_spirv: hr_spv,
                        hist_resolve_entry: "csResolveLuminanceHistogram",
                        atrous_spirv: self.atrous_spirv.as_deref(),
                        atrous_entry: "csSvgfAtrousWavelet",
                        post_spirv: post_spv,
                        post_entry: "csSvgfTemporalAndCinematicPost",
                        ui_bin_spirv: ui_bin_spv,
                        ui_bin_entry: "csBinUiTiles",
                        ui_spirv: ui_spv,
                        ui_entry: "csCompositeUiSpritesAndMsdf",
                        width,
                        height,
                        meshes: &gpu_meshes,
                        deformable_flags: &deform_flags,
                        opaque_flags: &opaque_flags,
                        materials: &gpu_mats,
                        pbr_atlas_w: pbr_w,
                        pbr_atlas_h: pbr_h,
                        pbr_atlas_tile_px: packer.tile_px(),
                        pbr_atlas_rgba8: &[],
                        msdf_atlas_w: self.msdf_atlas_w,
                        msdf_atlas_h: self.msdf_atlas_h,
                        msdf_atlas_rgba8: &self.msdf_atlas_rgba,
                    })
                    .ok();
                if let Some(ref mut pipe) = created {
                    let _ = pipe.upload_pbr_tiles_batch(packer.tiles());
                    if let Some(ref cl_spv) = self.cluster_light_spirv {
                        let _ = pipe.enable_clustered_light_grid(cl_spv);
                    }
                    if let Some(ref sb_spv) = self.skin_batch_spirv {
                        let _ = pipe.enable_gpu_skinning(sb_spv);
                    }
                    if let Some(ref fsr_spv) = self.fsr_spirv {
                        let _ = pipe.enable_fsr_upscaler(fsr_spv);
                    }
                    if let Some([ref v0, ref v1, ref v2]) = self.gpu_vfx_spirvs {
                        let _ = pipe.enable_gpu_vfx_pool(v0, v1, v2);
                    }
                    if let Some(ref xspv) = self.xray_particle_spirvs {
                        let refs = [
                            xspv[0].as_slice(),
                            xspv[1].as_slice(),
                            xspv[2].as_slice(),
                            xspv[3].as_slice(),
                            xspv[4].as_slice(),
                            xspv[5].as_slice(),
                            xspv[6].as_slice(),
                        ];
                        let _ = pipe.enable_xray_gpu_particles(&refs);
                    }
                    let mut initial_ui_uploaded = 0usize;
                    let ui_cap = pipe.ui_tile_capacity() as usize;
                    if !store.ui_textures().is_empty() && ui_cap > 0 {
                        let ui_batch: Vec<(u32, u32, &[u8])> = store
                            .ui_textures()
                            .iter()
                            .take(ui_cap)
                            .map(|t| (t.width, t.height, t.rgba8.as_slice()))
                            .collect();
                        if pipe.upload_ui_tiles_batch(&ui_batch).is_ok() {
                            initial_ui_uploaded = ui_batch.len();
                        }
                    }
                    let hr_cap = pipe.hires_3d_layer_capacity() as usize;
                    if !store.hires_3d_textures().is_empty() {
                        let batch: Vec<(u32, u32, &[u8])> = store
                            .hires_3d_textures()
                            .iter()
                            .take(hr_cap)
                            .map(|t| (t.width, t.height, t.rgba8.as_slice()))
                            .collect();
                        let _ = pipe.upload_hires_3d_layers_batch(&batch);
                    }
                    let b_cap = pipe.bindless_3d_texture_capacity() as usize;
                    if !store.compressed_textures().is_empty() {
                        let b_refs: Vec<&monorok_rhi_vk::CompressedTextureAsset> =
                            store.compressed_textures().iter().take(b_cap).collect();
                        let _ = pipe.upload_bindless_textures_batch(0, &b_refs);
                    }
                    for slot_i in 0..2 {
                        if let Some(st) = store.sky_cubemap_strip(slot_i) {
                            let _ = pipe
                                .update_sky_cubemap_strip(slot_i, st.width, st.height, &st.rgba8);
                        }
                    }
                    if let Some(ct) = store.sky_clouds_texture() {
                        let _ = pipe.update_sky_clouds_image(ct.width, ct.height, &ct.rgba8);
                    }
                    self.ui_tex_uploaded_count = initial_ui_uploaded;
                }
                self.pipeline = created;
            }
            self.mesh_slot_vec.fill(u32::MAX);
            for (&mesh_id, &slot) in &id_map {
                let id_usize = mesh_id as usize;
                if id_usize >= self.mesh_slot_vec.len() {
                    self.mesh_slot_vec.resize(id_usize + 1, u32::MAX);
                }
                self.mesh_slot_vec[id_usize] = slot;
            }
            self.mesh_id_to_slot = id_map;
            self.mesh_id_meta = meta_map;
            self.tex_slot_to_tile = tex_slot_to_tile;
            if want_modern || self.pipeline.is_none() {
                self.ui_tex_uploaded_count = 0;
            } else {
                store.drain_dirty_ui_textures_into(&mut self.dirty_ids_scratch);
            }
            self.hires_tex_uploaded_count = store.hires_3d_texture_count();
            self.compressed_tex_uploaded_count = store
                .compressed_texture_count()
                .min(monorok_rhi_vk::MAX_BINDLESS_3D_TEXTURES as usize);
            for s_i in 0..2 {
                let _ = store.take_sky_cubemap_dirty(s_i);
            }
            let _ = store.take_sky_clouds_dirty();
            self.built_generation = store.topology_generation();
            self.built_extent = (width, height);
            self.built_modern_mode = want_modern;
            if extent_changed || mode_changed {
                self.prev_view_proj = None;
            }
            store.drain_dirty_deformable_meshes_into(&mut self.dirty_ids_scratch);
            store.drain_dirty_textures_into(&mut self.dirty_ids_scratch);
            store.drain_dirty_compressed_textures_into(&mut self.dirty_ids_scratch);
            let _ = store.take_materials_dirty();
        }

        store.set_xray_particles_gpu_supported(
            !want_modern
                && self
                    .pipeline
                    .as_ref()
                    .is_some_and(monorok_rhi_vk::VulkanRenderer::has_xray_gpu_particles),
        );
        let gpu_vfx_ready = if want_modern {
            self.modern_pipeline
                .as_ref()
                .is_some_and(monorok_rhi_vk::VulkanModernRasterPipeline::has_gpu_vfx_pool)
        } else {
            self.pipeline
                .as_ref()
                .is_some_and(monorok_rhi_vk::VulkanRenderer::has_gpu_vfx_pool)
        };
        store.set_gpu_vfx_engaged(gpu_vfx_ready);

        if want_modern && self.modern_pipeline.is_none() {
            return FrameOutcome::Unavailable;
        }
        if !want_modern && self.pipeline.is_none() {
            return FrameOutcome::Unavailable;
        }

        // Stream newly registered or updated `1024×1024` UI sprite/font sheets, `512×512` `gHiResPbrArray`
        // layers, and `BC7_UNORM_BLOCK` bindless material layers within `store.streaming_upload_budget_bytes()`!
        let frame_stream_budget = store.streaming_upload_budget_bytes();
        let mut streamed_bytes_this_frame = 0usize;

        if store.bc7_material_array_enabled() {
            if self.bc7_array.is_none() {
                self.bc7_array = vk_gpu.create_bc7_material_array(16, 16, 3, 64).ok();
            }
            if let Some(ref mut bc7_arr) = self.bc7_array {
                self.bc7_array_vram_bytes = bc7_arr.vram_bytes();
                let max_l = bc7_arr.max_layers() as usize;
                if store.textures().len() < self.bc7_queued_count {
                    self.bc7_queued_count = 0;
                    self.bc7_uploaded_count = 0;
                }
                while let Ok((done_slot, done_chain)) = self.async_bc7_rx.try_recv() {
                    if (done_slot as usize) < max_l && done_chain.len() == 3 {
                        let _ = bc7_arr.upload_layer_mips(done_slot, &done_chain);
                        self.bc7_uploaded_count = self.bc7_uploaded_count.saturating_add(1);
                        streamed_bytes_this_frame += 512;
                    }
                }
                let end_bc7 = store.textures().len().min(max_l);
                while self.bc7_queued_count < end_bc7 {
                    if streamed_bytes_this_frame > 0
                        && streamed_bytes_this_frame + 1_024 > frame_stream_budget
                    {
                        break;
                    }
                    let slot = self.bc7_queued_count;
                    self.bc7_queued_count += 1;
                    let tex = &store.textures()[slot];
                    let bc7_dim = 16u32;
                    let mut base_rgba = vec![255u8; (bc7_dim * bc7_dim * 4) as usize];
                    let sw = tex.width.max(1);
                    let sh = tex.height.max(1);
                    for y in 0..bc7_dim {
                        for x in 0..bc7_dim {
                            let sx = (x * sw / bc7_dim).min(sw - 1);
                            let sy = (y * sh / bc7_dim).min(sh - 1);
                            let s_off = ((sy * sw + sx) * 4) as usize;
                            let d_off = ((y * bc7_dim + x) * 4) as usize;
                            if s_off + 4 <= tex.rgba8.len() {
                                base_rgba[d_off..d_off + 4]
                                    .copy_from_slice(&tex.rgba8[s_off..s_off + 4]);
                            }
                        }
                    }
                    // Offload mip generation + BC7 Mode-6 block compression onto `global_job_pool()`
                    // so runtime texture streaming never stalls the main render thread!
                    let tx = self.async_bc7_tx.clone();
                    monorok_core::global_job_pool().spawn_background(move || {
                        let mut bc7_chain = Vec::with_capacity(3);
                        if let Ok(mips_rgba) =
                            monorok_codecs::generate_rgba8_mip_chain(bc7_dim, bc7_dim, &base_rgba)
                        {
                            for mip in mips_rgba {
                                let (mw, mh) = (mip.width, mip.height);
                                if mw >= 4 && mh >= 4 && mw % 4 == 0 && mh % 4 == 0 {
                                    if let Ok(bc7) = monorok_codecs::compress_rgba8_to_bc7_mode6(
                                        mw, mh, &mip.rgba,
                                    ) {
                                        bc7_chain.push((mw, mh, bc7));
                                    }
                                }
                            }
                        }
                        if bc7_chain.len() == 3 {
                            let _ = tx.send((slot as u32, bc7_chain));
                        }
                    });
                    streamed_bytes_this_frame += 512;
                }
            }
        }

        let ui_cap = if want_modern {
            self.modern_pipeline
                .as_ref()
                .map_or(0, |p| p.ui_tile_capacity() as usize)
        } else {
            self.pipeline
                .as_ref()
                .map_or(0, |p| p.ui_tile_capacity() as usize)
        };
        if store.ui_texture_count() < self.ui_tex_uploaded_count {
            self.ui_tex_uploaded_count = 0;
        }
        if store.ui_texture_count() > self.ui_tex_uploaded_count {
            let end = store.ui_texture_count().min(ui_cap);
            while self.ui_tex_uploaded_count < end {
                let slot = self.ui_tex_uploaded_count;
                let tex = &store.ui_textures()[slot];
                let est_bytes = tex.rgba8.len();
                if streamed_bytes_this_frame > 0
                    && streamed_bytes_this_frame + est_bytes > frame_stream_budget
                {
                    break;
                }
                if let Some(ref mut pipe) = self.pipeline {
                    let _ = pipe.queue_ui_atlas_tile_update(
                        slot as u32,
                        tex.width,
                        tex.height,
                        &tex.rgba8,
                    );
                }
                if let Some(ref mut mpipe) = self.modern_pipeline {
                    let _ = mpipe.queue_ui_atlas_tile_update(
                        slot as u32,
                        tex.width,
                        tex.height,
                        &tex.rgba8,
                    );
                }
                streamed_bytes_this_frame += est_bytes;
                self.ui_tex_uploaded_count += 1;
            }
        }
        store.drain_dirty_ui_textures_into(&mut self.dirty_ids_scratch);
        for &dirty_ui_slot in &self.dirty_ids_scratch {
            if (dirty_ui_slot as usize) < ui_cap {
                if let Some(tex) = store.ui_textures().get(dirty_ui_slot as usize) {
                    if let Some(ref mut pipe) = self.pipeline {
                        let _ = pipe.queue_ui_atlas_tile_update(
                            dirty_ui_slot,
                            tex.width,
                            tex.height,
                            &tex.rgba8,
                        );
                    }
                    if let Some(ref mut mpipe) = self.modern_pipeline {
                        let _ = mpipe.queue_ui_atlas_tile_update(
                            dirty_ui_slot,
                            tex.width,
                            tex.height,
                            &tex.rgba8,
                        );
                    }
                }
            }
        }

        // Stream newly registered/updated `512×512` `gHiResPbrArray` layers, `gBindlessTextures`, & weather sky cubemaps/clouds!
        let hires_cap = self
            .pipeline
            .as_ref()
            .map_or(0, monorok_rhi_vk::VulkanRenderer::hires_3d_layer_capacity);
        let bindless_cap = self.pipeline.as_ref().map_or(
            0,
            monorok_rhi_vk::VulkanRenderer::bindless_3d_texture_capacity,
        );
        if let Some(ref mut pipe) = self.pipeline {
            if store.compressed_texture_count() < self.compressed_tex_uploaded_count {
                self.compressed_tex_uploaded_count = 0;
            }
            if store.compressed_texture_count() > self.compressed_tex_uploaded_count {
                let end = store.compressed_texture_count().min(bindless_cap as usize);
                let start_slot = self.compressed_tex_uploaded_count as u32;
                let mut batch: Vec<&monorok_rhi_vk::CompressedTextureAsset> = Vec::new();
                while self.compressed_tex_uploaded_count < end {
                    let tex = &store.compressed_textures()[self.compressed_tex_uploaded_count];
                    let est_bytes = tex.total_bytes().max(64);
                    if !batch.is_empty()
                        && streamed_bytes_this_frame + est_bytes > frame_stream_budget
                    {
                        break;
                    }
                    batch.push(tex);
                    streamed_bytes_this_frame += est_bytes;
                    self.compressed_tex_uploaded_count += 1;
                }
                if !batch.is_empty() {
                    let _ = pipe.upload_bindless_textures_batch(start_slot, &batch);
                }
            }
            if store.hires_3d_texture_count() < self.hires_tex_uploaded_count {
                self.hires_tex_uploaded_count = 0;
            }
            if store.hires_3d_texture_count() > self.hires_tex_uploaded_count {
                let end = store.hires_3d_texture_count().min(hires_cap as usize);
                while self.hires_tex_uploaded_count < end {
                    let slot = self.hires_tex_uploaded_count;
                    let tex = &store.hires_3d_textures()[slot];
                    let est_bytes = tex.rgba8.len();
                    if streamed_bytes_this_frame > 0
                        && streamed_bytes_this_frame + est_bytes > frame_stream_budget
                    {
                        break;
                    }
                    let _ = pipe.queue_hires_3d_layer_update(
                        slot as u32,
                        tex.width,
                        tex.height,
                        &tex.rgba8,
                    );
                    streamed_bytes_this_frame += est_bytes;
                    self.hires_tex_uploaded_count += 1;
                }
            }
            if store.sky_cubemap_strip(0).is_none() || store.sky_cubemap_strip(1).is_none() {
                pipe.clear_sky_cubemaps();
            } else {
                for slot_i in 0..2 {
                    if store.take_sky_cubemap_dirty(slot_i) {
                        if let Some(st) = store.sky_cubemap_strip(slot_i) {
                            let _ = pipe
                                .update_sky_cubemap_strip(slot_i, st.width, st.height, &st.rgba8);
                        }
                    }
                }
            }
            if store.sky_clouds_texture().is_none() {
                pipe.clear_sky_clouds();
            } else if store.take_sky_clouds_dirty() {
                if let Some(ct) = store.sky_clouds_texture() {
                    let _ = pipe.update_sky_clouds_image(ct.width, ct.height, &ct.rgba8);
                }
            }
        }
        store.drain_dirty_hires_3d_textures_into(&mut self.dirty_ids_scratch);
        if let Some(ref mut pipe) = self.pipeline {
            for &dirty_hr_slot in &self.dirty_ids_scratch {
                if dirty_hr_slot < hires_cap {
                    if let Some(tex) = store.hires_3d_textures().get(dirty_hr_slot as usize) {
                        let _ = pipe.queue_hires_3d_layer_update(
                            dirty_hr_slot,
                            tex.width,
                            tex.height,
                            &tex.rgba8,
                        );
                    }
                }
            }
        }

        store.drain_dirty_compressed_textures_into(&mut self.dirty_ids_scratch);
        if let Some(ref mut pipe) = self.pipeline {
            for &dirty_b_slot in &self.dirty_ids_scratch {
                if dirty_b_slot < bindless_cap {
                    if let Some(tex) = store.compressed_textures().get(dirty_b_slot as usize) {
                        let _ = pipe.update_bindless_texture(dirty_b_slot, tex);
                    }
                }
            }
        }

        store.drain_dirty_textures_into(&mut self.dirty_ids_scratch);
        for &dirty_tex in &self.dirty_ids_scratch {
            if let (Some(&tile_idx), Some(tex)) = (
                self.tex_slot_to_tile.get(dirty_tex as usize),
                store.textures().get(dirty_tex as usize),
            ) {
                if let Some(ref mut pipe) = self.pipeline {
                    let _ = pipe
                        .queue_pbr_atlas_tile_update(tile_idx, tex.width, tex.height, &tex.rgba8);
                }
                if let Some(ref mut mpipe) = self.modern_pipeline {
                    let _ = mpipe
                        .queue_pbr_atlas_tile_update(tile_idx, tex.width, tex.height, &tex.rgba8);
                }
            }
        }

        if store.take_materials_dirty() {
            let gpu_mats =
                encode_store_gpu_materials(store, &self.tex_slot_to_tile, hires_cap, bindless_cap);
            if let Some(ref mut pipe) = self.pipeline {
                let _ = pipe.update_materials(&gpu_mats);
            }
            if let Some(ref mut mpipe) = self.modern_pipeline {
                mpipe.update_materials(&gpu_mats);
            }
        }

        store.drain_xray_particle_dispatches_into(&mut self.xray_dispatches_scratch);
        if !self.xray_dispatches_scratch.is_empty() {
            if let Some(ref mut pipe) = self.pipeline {
                let slot_vec = &self.mesh_slot_vec;
                for mut disp in self.xray_dispatches_scratch.drain(..) {
                    disp.quad_spans.retain_mut(|sp| {
                        if let Some(&slot) = slot_vec
                            .get(sp.mesh_id_or_slot as usize)
                            .filter(|&&s| s != u32::MAX)
                        {
                            sp.mesh_id_or_slot = slot;
                            true
                        } else {
                            false
                        }
                    });
                    disp.pool_clears.retain_mut(|clr| {
                        if let Some(&slot) = slot_vec
                            .get(clr.mesh_id_or_slot as usize)
                            .filter(|&&s| s != u32::MAX)
                        {
                            clr.mesh_id_or_slot = slot;
                            true
                        } else {
                            false
                        }
                    });
                    pipe.queue_xray_particle_dispatch(disp);
                }
            } else {
                self.xray_dispatches_scratch.clear();
            }
        }

        store.drain_dirty_deformable_meshes_into(&mut self.dirty_ids_scratch);
        for &dirty_id in &self.dirty_ids_scratch {
            let needs_full_rebuild = store.take_deformable_full_rebuild(dirty_id);
            if let (Some(&slot), Some(m)) = (
                self.mesh_slot_vec
                    .get(dirty_id as usize)
                    .filter(|&&s| s != u32::MAX),
                store.meshes().get(&dirty_id),
            ) {
                let prev_pos = store
                    .prev_deformable_positions(dirty_id)
                    .unwrap_or(&m.positions);
                let mut refitted_on_gpu = false;
                if store.gpu_compute_skinning_enabled() {
                    if let Some(stream) = store.gpu_skin_stream(dirty_id) {
                        if !stream.curr_bones.is_empty()
                            && stream.bind_positions.len() == m.positions.len()
                        {
                            let bind_verts =
                                self.skin_bind_cache.entry(dirty_id).or_insert_with(|| {
                                    (0..stream.bind_positions.len())
                                        .map(|vi| monorok_rhi::GpuBindSkinVertex {
                                            position: stream.bind_positions[vi],
                                            u: stream.bind_uvs[vi][0],
                                            normal: stream.bind_normals[vi],
                                            v: stream.bind_uvs[vi][1],
                                            bone_indices: stream.bone_indices[vi],
                                            bone_weights: stream.bone_weights[vi],
                                        })
                                        .collect()
                                });
                            if let Some(ref mut pipe) = self.pipeline {
                                if pipe.has_gpu_skinning()
                                    && pipe
                                        .register_mesh_skin_bind(slot as usize, bind_verts)
                                        .is_ok()
                                    && pipe
                                        .queue_gpu_skin_dispatch(
                                            slot as usize,
                                            &stream.curr_bones,
                                            &stream.prev_bones,
                                        )
                                        .is_ok()
                                {
                                    self.gpu_skin_dispatches += 1;
                                    refitted_on_gpu = true;
                                }
                            } else if let Some(ref mut mpipe) = self.modern_pipeline {
                                if mpipe.has_gpu_skinning()
                                    && mpipe
                                        .register_mesh_skin_bind(slot as usize, bind_verts)
                                        .is_ok()
                                    && mpipe
                                        .queue_gpu_skin_dispatch(slot as usize, &stream.curr_bones)
                                        .is_ok()
                                {
                                    self.gpu_skin_dispatches += 1;
                                    refitted_on_gpu = true;
                                } else if let (Some(skin_spv), Some(hiz_spv)) =
                                    (self.skin_spirv.as_deref(), self.hiz_spirv.as_deref())
                                {
                                    if let Ok((gpu_pos, _)) = vk_gpu
                                        .execute_gpu_skinning_and_hiz_pass(
                                            skin_spv,
                                            hiz_spv,
                                            bind_verts,
                                            &stream.curr_bones,
                                            &stream.prev_bones,
                                            &[1.0; 4],
                                            2,
                                            2,
                                        )
                                    {
                                        let _ = mpipe.update_deformable_mesh(
                                            slot as usize,
                                            &gpu_pos,
                                            &m.normals,
                                        );
                                        self.gpu_skin_dispatches += 1;
                                        refitted_on_gpu = true;
                                    }
                                }
                            }
                        }
                    }
                }
                if !refitted_on_gpu {
                    if let Some(ref mut pipe) = self.pipeline {
                        let _ = pipe.refit_deformable_blas_with_attributes_ex(
                            slot as usize,
                            &m.positions,
                            prev_pos,
                            &m.normals,
                            Some(&m.uvs),
                            store.deformable_vertex_colors(dirty_id),
                            needs_full_rebuild,
                        );
                    }
                    if let Some(ref mut mpipe) = self.modern_pipeline {
                        let _ =
                            mpipe.update_deformable_mesh(slot as usize, &m.positions, &m.normals);
                    }
                }
            }
        }

        // Sub-tick `alpha` transform interpolation (`PreviousTransform -> Transform`, `PHY-003`),
        // 4-wide SIMD view-frustum culling (`REN-005`), automatic distance Mesh LOD switching
        // (`REN-006`), and `prev_transform_3x4` motion vectors!
        let basis = crate::frame_prep::PreparedCameraBasis::from_env(env, width, height);
        let (fov_y, aspect, fwd, right, up) = (
            basis.fov_y_rad,
            basis.aspect,
            basis.forward,
            basis.right,
            basis.up,
        );

        let alpha = interpolation_alpha.clamp(0.0, 1.0);
        let mats_slice = store.materials();
        let max_mat = (mats_slice.len().saturating_sub(1)) as u32;
        self.instances_scratch.clear();
        self.cull_spheres_scratch.clear();
        self.interp_transforms_scratch.clear();
        self.cand_renderables_scratch.clear();

        for (e, r) in world.renderables.iter() {
            if r.visible && !r.culled {
                if let Some(&curr_tr) = world.transforms.get(e) {
                    let prev_tr = world.previous_transforms.get(e).map_or(curr_tr, |pt| pt.0);
                    let interp_tr = if alpha >= 0.999_9 || curr_tr == prev_tr {
                        curr_tr
                    } else {
                        prev_tr.interpolate(&curr_tr, alpha)
                    };
                    let (local_c, mut local_r) = store.mesh_bounding_sphere(r.meshlet_asset_id);
                    if store.gpu_skin_stream(r.meshlet_asset_id).is_some() {
                        local_r += 1.75;
                    }
                    let sph = if interp_tr == monorok_ecs::Transform::IDENTITY {
                        [local_c.x, local_c.y, local_c.z, local_r]
                    } else {
                        transform_local_sphere(&interp_tr, local_c, local_r)
                    };
                    self.cull_spheres_scratch.push(sph);
                    self.interp_transforms_scratch.push((interp_tr, prev_tr));
                    self.cand_renderables_scratch.push((e, r.clone()));
                }
            }
        }
        let _ = cull_spheres_perspective_simd8(
            &self.cull_spheres_scratch,
            env.camera_eye,
            fwd,
            right,
            up,
            (fov_y * 0.5).tan(),
            aspect,
            0.04,
            &mut self.cull_vis_scratch,
        );

        let mut culled_cnt = 0u32;
        let mut lod_switches = 0u32;
        let slot_vec = &self.mesh_slot_vec;
        let wind_shears = world.custom_column::<monorok_ecs::WindShear>();
        for (cand_idx, &(e, ref r)) in self.cand_renderables_scratch.iter().enumerate() {
            let mat_idx = r.material_slot.min(max_mat);
            let is_particle_pool = mats_slice
                .get(mat_idx as usize)
                .is_some_and(|mat| mat.particle_blend_mode != 0);
            // Never CPU frustum-cull GPU-expanded particle pools (`particle_blend_mode != 0`),
            // whose zero-readback vertices keep a static `(Vec3::ZERO, 0.01)` CPU bounding sphere.
            let in_frustum =
                is_particle_pool || self.cull_vis_scratch.get(cand_idx).copied().unwrap_or(true);
            let sph = self.cull_spheres_scratch[cand_idx];
            let (interp_tr, prev_tr) = self.interp_transforms_scratch[cand_idx];
            let cam_dist =
                (monorok_math::Vec3::new(sph[0], sph[1], sph[2]) - env.camera_eye).length();
            let keep_rt_shadow = !want_modern && r.cast_shadows && cam_dist <= 55.0 + sph[3];
            if !in_frustum && !keep_rt_shadow {
                culled_cnt += 1;
                continue;
            }

            let wind_shear = wind_shears.and_then(|col| col.get(e)).copied();
            let (mut transform_3x4, mut prev_transform_3x4) = if interp_tr
                == monorok_ecs::Transform::IDENTITY
                && prev_tr == monorok_ecs::Transform::IDENTITY
            {
                (IDENTITY_3X4, IDENTITY_3X4)
            } else if prev_tr == interp_tr {
                // Static entity fast-path: cache `3x4` matrix by `(entity.generation, changed_tick, Transform)`
                // so stationary architecture never recomputes `Transform::to_matrix()`, while entities
                // mutated at the same `world.tick` (e.g. `steps == 0` frames) invalidate cleanly!
                let chg_tick = world.transforms.changed_tick(e).unwrap_or(u64::MAX);
                let cur_3x4 =
                    resolve_static_3x4_cached(&mut self.static_3x4_cache, e, chg_tick, interp_tr);
                (cur_3x4, cur_3x4)
            } else {
                let m = interp_tr.to_matrix();
                let cur_3x4 = [
                    [m.cols[0][0], m.cols[1][0], m.cols[2][0], m.cols[3][0]],
                    [m.cols[0][1], m.cols[1][1], m.cols[2][1], m.cols[3][1]],
                    [m.cols[0][2], m.cols[1][2], m.cols[2][2], m.cols[3][2]],
                ];
                let pm = prev_tr.to_matrix();
                let prv_3x4 = [
                    [pm.cols[0][0], pm.cols[1][0], pm.cols[2][0], pm.cols[3][0]],
                    [pm.cols[0][1], pm.cols[1][1], pm.cols[2][1], pm.cols[3][1]],
                    [pm.cols[0][2], pm.cols[1][2], pm.cols[2][2], pm.cols[3][2]],
                ];
                (cur_3x4, prv_3x4)
            };
            if let Some(ws) = wind_shear {
                transform_3x4 = ws.apply_to_3x4(transform_3x4, ws.shear_xz);
                prev_transform_3x4 = ws.apply_to_3x4(prev_transform_3x4, ws.prev_shear_xz);
            }
            let resolved_mesh_id =
                store.resolve_mesh_lod(r.meshlet_asset_id, (cam_dist - sph[3]).max(0.0));
            if resolved_mesh_id != r.meshlet_asset_id {
                lod_switches += 1;
            }
            let mesh_slot = slot_vec
                .get(resolved_mesh_id as usize)
                .copied()
                .filter(|&s| s != u32::MAX)
                .or_else(|| {
                    slot_vec
                        .get(r.meshlet_asset_id as usize)
                        .copied()
                        .filter(|&s| s != u32::MAX)
                })
                .unwrap_or(0);
            let force_opaque = mats_slice
                .get(mat_idx as usize)
                .is_none_or(|mat| mat.alpha_cutoff <= 0.0 && mat.particle_blend_mode == 0);
            self.instances_scratch
                .push(monorok_rhi_vk::GpuRtMeshInstance {
                    mesh_index: mesh_slot,
                    material_index: mat_idx,
                    custom_id: e.index.saturating_add(1),
                    cast_shadows: r.cast_shadows,
                    force_opaque,
                    transform_3x4,
                    prev_transform_3x4,
                });
        }
        self.culled_instances_last_frame = culled_cnt;
        self.lod_switches_last_frame = lod_switches;

        let prev_time = self.prev_time_seconds.unwrap_or(time_seconds);
        self.prev_time_seconds = Some(time_seconds);
        store.emit_terrain_and_foliage_instances(
            env.camera_eye,
            fwd,
            time_seconds,
            prev_time,
            8_192usize.saturating_sub(self.instances_scratch.len()),
            &mut self.direct_instances_scratch,
        );
        for d in &self.direct_instances_scratch {
            if let Some(&mesh_slot) = self
                .mesh_slot_vec
                .get(d.mesh_asset_id as usize)
                .filter(|&&s| s != u32::MAX)
            {
                let mat_idx = d.material_slot.min(max_mat);
                self.instances_scratch.push(monorok_rhi::GpuRtMeshInstance {
                    mesh_index: mesh_slot,
                    material_index: mat_idx,
                    custom_id: d.custom_id,
                    cast_shadows: d.cast_shadows,
                    force_opaque: true,
                    transform_3x4: d.transform_3x4,
                    prev_transform_3x4: d.prev_transform_3x4,
                });
            }
        }

        let ui_tile_cap = ui_cap as u32;
        let tex_map = &self.tex_slot_to_tile;
        let (ui_quad_count, ui_glyph_count) = crate::frame_prep::encode_frame_ui_batches(
            width,
            height,
            &self.msdf_atlas,
            canvas_2d,
            sprite_batcher,
            ui_tree,
            |tex_id: u32| -> f32 {
                if tex_id == u32::MAX {
                    monorok_rhi_vk::PbrAtlasPacker::TILE_WHITE_ALBEDO as f32
                } else if (tex_id & monorok_scene::EngineAssetStore::UI_TEXTURE_ID_FLAG) != 0 {
                    let ui_slot = tex_id & !monorok_scene::EngineAssetStore::UI_TEXTURE_ID_FLAG;
                    if ui_slot < ui_tile_cap {
                        (16_384 + ui_slot) as f32
                    } else {
                        monorok_rhi_vk::PbrAtlasPacker::TILE_WHITE_ALBEDO as f32
                    }
                } else {
                    let fallback = if tex_id < 7 {
                        tex_id
                    } else {
                        monorok_rhi_vk::PbrAtlasPacker::TILE_WHITE_ALBEDO
                    };
                    tex_map.get(tex_id as usize).copied().unwrap_or(fallback) as f32
                }
            },
            &mut self.ui_quads_scratch,
            &mut self.ui_glyphs_scratch,
            &mut self.ui_quads_bytes_scratch,
            &mut self.ui_glyphs_bytes_scratch,
        );

        if gpu_vfx_ready {
            let (vfx_dt, vfx_limit, vfx_reset) =
                store.drain_gpu_vfx_emitter_cmds_into(&mut self.gpu_vfx_cmds_scratch);
            if want_modern {
                if let Some(ref mut mpipe) = self.modern_pipeline {
                    mpipe.queue_gpu_vfx_emitters(
                        &self.gpu_vfx_cmds_scratch,
                        vfx_dt,
                        vfx_limit,
                        vfx_reset,
                    );
                }
            } else if let Some(ref mut pipe) = self.pipeline {
                pipe.queue_gpu_vfx_emitters(
                    &self.gpu_vfx_cmds_scratch,
                    vfx_dt,
                    vfx_limit,
                    vfx_reset,
                );
            }
        }

        if self.instances_scratch.is_empty()
            && ui_quad_count == 0
            && ui_glyph_count == 0
            && store.overlay_rgba8().is_none()
            && !(gpu_vfx_ready && store.vfx_emitter_count() > 0)
        {
            return FrameOutcome::Unavailable;
        }

        crate::frame_prep::extract_world_punctual_lights_into(world, 1.0, &mut self.lights_scratch);

        let curr_vp = crate::build_camera_view_proj_matrix(
            env.camera_eye,
            fwd,
            right,
            up,
            fov_y,
            aspect,
            0.05,
        );

        let prev_vp = self.prev_view_proj.unwrap_or(curr_vp);
        let teleport_cut = self
            .prev_camera_eye
            .is_some_and(|pe| (env.camera_eye - pe).length_sq() > 9.0)
            || self.prev_camera_fwd.is_some_and(|pf| pf.dot(fwd) < 0.35);
        let had_prev_vp = self.prev_view_proj.is_some() && !teleport_cut;
        self.prev_view_proj = Some(curr_vp);
        self.prev_camera_eye = Some(env.camera_eye);
        self.prev_camera_fwd = Some(fwd);

        let mut flags = 0u32;
        if !had_prev_vp {
            flags |= monorok_rhi_vk::GpuFrameUniforms::FLAG_CAMERA_CUT_RESET;
        }
        if env.enable_rt_reflections {
            flags |= monorok_rhi_vk::GpuFrameUniforms::FLAG_ENABLE_RT_REFLECTIONS;
        }
        if env.enable_volumetric_god_rays {
            flags |= monorok_rhi_vk::GpuFrameUniforms::FLAG_ENABLE_VOLUMETRIC_GOD_RAYS;
        }
        if env.auto_exposure {
            flags |= monorok_rhi_vk::GpuFrameUniforms::FLAG_ENABLE_AUTO_EXPOSURE;
        }
        if env.enable_taa_jitter {
            flags |= monorok_rhi_vk::GpuFrameUniforms::FLAG_ENABLE_TAA_JITTER;
        }
        flags |= env.weather_mode.pack_flags(env.weather_intensity);

        let uniforms = crate::frame_prep::pack_frame_uniforms(
            env,
            &basis,
            &curr_vp,
            &prev_vp,
            time_seconds,
            0.0,
            env.wind_velocity,
            [width, height, 0, flags],
        );

        self.stamps_scratch.clear();
        for s in store.surface_stamps() {
            self.stamps_scratch
                .push(monorok_rhi_vk::GpuPhysicsSurfaceStamp {
                    pos_radius: [s.position.x, s.position.y, s.position.z, s.radius_m],
                    age_strength_kind: [
                        s.age_sec,
                        s.strength,
                        if s.is_sonar_wavefront {
                            2.0
                        } else if s.is_snow_track {
                            1.0
                        } else {
                            0.0
                        },
                        0.0,
                    ],
                });
        }

        let overlay_rgba = store
            .overlay_rgba8()
            .map(|ov| monorok_rhi_vk::RendererOverlayDesc {
                width: ov.width,
                height: ov.height,
                dst_rect: ov.dst_rect,
                letterbox_bars: ov.letterbox_bars,
                rgba8: &ov.rgba8,
            });

        let frame_desc = monorok_rhi_vk::RendererFrameDesc {
            uniforms: &uniforms,
            instances: &self.instances_scratch,
            lights: &self.lights_scratch,
            surface_stamps: &self.stamps_scratch,
            ui_quad_count,
            ui_quads_bytes: &self.ui_quads_bytes_scratch,
            ui_glyph_count,
            ui_glyphs_bytes: &self.ui_glyphs_bytes_scratch,
            overlay_rgba,
            present_to_swapchain,
            readback_rgba,
        };

        if want_modern {
            let Some(mpipe) = self.modern_pipeline.as_mut() else {
                return FrameOutcome::Unavailable;
            };
            mpipe.set_render_scale(store.render_scale(), store.fsr_sharpness());
            mpipe.set_projected_decals(store.projected_decals());
            mpipe.set_fog_volumes(store.fog_volumes());
            mpipe.set_vsm_enabled(store.vsm_enabled());
            match mpipe.render_frame(&frame_desc) {
                Ok(Some(rgba)) => {
                    self.modern_frames_rendered += 1;
                    FrameOutcome::ReadbackRgba(rgba)
                }
                Ok(None) => {
                    self.modern_frames_rendered += 1;
                    FrameOutcome::PresentedZeroCopy
                }
                Err(_) => FrameOutcome::Unavailable,
            }
        } else {
            let Some(pipeline) = self.pipeline.as_mut() else {
                return FrameOutcome::Unavailable;
            };
            pipeline.set_render_scale(store.render_scale(), store.fsr_sharpness());
            let res = match pipeline.render_frame(&frame_desc) {
                Ok(Some(rgba)) => FrameOutcome::ReadbackRgba(rgba),
                Ok(None) => FrameOutcome::PresentedZeroCopy,
                Err(_) => FrameOutcome::Unavailable,
            };
            if let Some((ep, st)) = pipeline.latest_xray_particle_status() {
                store.set_xray_particle_status(ep, st);
            }
            res
        }
    }
}

#[cfg(all(feature = "backend-dx12", feature = "shaders", target_os = "windows"))]
enum Dx12StoreRef<'a> {
    Shared(&'a monorok_scene::EngineAssetStore),
    Mut(&'a mut monorok_scene::EngineAssetStore),
}

#[cfg(all(feature = "backend-dx12", feature = "shaders", target_os = "windows"))]
impl Dx12StoreRef<'_> {
    const fn as_ref(&self) -> &monorok_scene::EngineAssetStore {
        match self {
            Self::Shared(s) => s,
            Self::Mut(s) => s,
        }
    }
}

/// Persistent DirectX 12 Ultimate + DXR 1.1 renderer GPU pipeline cache (`Dx12Renderer` + SM 6.6 `DXIL`)
/// providing cross-backend renderer hardware ray-tracing parity with [`WindowedPersistentGpuCache`] (`GPU-002`).
#[cfg(all(feature = "backend-dx12", feature = "shaders", target_os = "windows"))]
pub struct Dx12PersistentGpuCache {
    dxil_bytecode: Option<Vec<u8>>,
    fsr_dxil_bytecode: Option<Vec<u8>>,
    ui_dxil_bytecode: Option<Vec<u8>>,
    vfx_dxil_bytecodes: Option<[Vec<u8>; 3]>,
    msdf_atlas_w: u32,
    msdf_atlas_h: u32,
    msdf_atlas_rgba: Vec<u8>,
    msdf_atlas: monorok_2d::MsdfGlyphAtlas,
    pipeline: Option<monorok_rhi_dx12::Dx12Renderer>,
    mesh_id_to_slot: std::collections::BTreeMap<u32, u32>,
    mesh_id_meta: std::collections::BTreeMap<u32, (usize, usize)>,
    tex_uploaded_count: usize,
    ui_tex_uploaded_count: usize,
    instances_scratch: Vec<monorok_rhi_dx12::GpuRtMeshInstance>,
    lights_scratch: Vec<monorok_rhi_dx12::GpuPunctualLight>,
    materials_scratch: Vec<monorok_rhi_dx12::GpuMaterial>,
    ui_quads_scratch: Vec<monorok_2d::GpuUiQuadCmd>,
    ui_glyphs_scratch: Vec<monorok_2d::GpuMsdfGlyphCmd>,
    ui_quads_bytes_scratch: Vec<u8>,
    ui_glyphs_bytes_scratch: Vec<u8>,
    dirty_ids_scratch: Vec<u32>,
    gpu_vfx_cmds_scratch: Vec<monorok_rhi_dx12::GpuVfxEmitterCmd>,
    prev_view_proj: Option<monorok_math::Mat4>,
    prev_time_seconds: Option<f32>,
    direct_instances_scratch: Vec<monorok_scene::DirectGpuInstanceDesc>,
    built_generation: u64,
    built_extent: (u32, u32),
}

#[cfg(all(feature = "backend-dx12", feature = "shaders", target_os = "windows"))]
impl std::fmt::Debug for Dx12PersistentGpuCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Dx12PersistentGpuCache")
            .field("has_pipeline", &self.pipeline.is_some())
            .field("built_generation", &self.built_generation)
            .field("built_extent", &self.built_extent)
            .finish_non_exhaustive()
    }
}

#[cfg(all(feature = "backend-dx12", feature = "shaders", target_os = "windows"))]
impl Dx12PersistentGpuCache {
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn initialize(dx12_gpu: &monorok_rhi_dx12::Dx12Device) -> Self {
        const DX12_CACHE_DRIVER_TAG: u32 = 0xD3D1_2660;
        let mut sc = monorok_shader::SlangCompiler::discover_fast();
        let shaders_dir = engine_shaders_dir();
        let has_rt = monorok_rhi::GraphicsDevice::capabilities(dx12_gpu).hardware_ray_tracing;
        let (vendor_id, device_id) = dx12_gpu.pci_ids();
        let disk_cache_dir = monorok_shader::user_private_shader_cache_dir();
        let _ = sc.load_disk_cache(&disk_cache_dir, vendor_id, device_id, DX12_CACHE_DRIVER_TAG);
        let hits_before = sc.cache_hits();

        let dxil_bytecode = if has_rt && sc.is_available() {
            let slang_path = shaders_dir.join("dx12_rt.slang");
            slang_path
                .is_file()
                .then(|| {
                    sc.compile_file(
                        &slang_path,
                        Some(&shaders_dir),
                        "csDx12PrimaryPbrGiPost",
                        monorok_shader::ShaderStage::Compute,
                        monorok_shader::ShaderTarget::DxilSm6_6,
                    )
                    .ok()
                    .map(|c| c.bytecode)
                })
                .flatten()
        } else {
            None
        };
        let ui_dxil_bytecode = if has_rt && sc.is_available() {
            let ui_path = shaders_dir.join("dx12_ui_composite.slang");
            ui_path
                .is_file()
                .then(|| {
                    sc.compile_file(
                        &ui_path,
                        Some(&shaders_dir),
                        "csDx12CompositeUiAndMsdf",
                        monorok_shader::ShaderStage::Compute,
                        monorok_shader::ShaderTarget::DxilSm6_6,
                    )
                    .ok()
                    .map(|c| c.bytecode)
                })
                .flatten()
        } else {
            None
        };
        let fsr_dxil_bytecode = if has_rt && sc.is_available() {
            let fsr_path = shaders_dir.join("temporal_upscale_fsr.slang");
            fsr_path
                .is_file()
                .then(|| {
                    sc.compile_file(
                        &fsr_path,
                        Some(&shaders_dir),
                        "csFsrEasuRcasUpscale",
                        monorok_shader::ShaderStage::Compute,
                        monorok_shader::ShaderTarget::DxilSm6_6,
                    )
                    .ok()
                    .map(|c| c.bytecode)
                })
                .flatten()
        } else {
            None
        };
        let vfx_dxil_bytecodes = if has_rt && sc.is_available() {
            let vfx_dx_path = shaders_dir.join("dx12_vfx_indirect.slang");
            if vfx_dx_path.is_file() {
                let mut comp = |e: &str| {
                    sc.compile_file(
                        &vfx_dx_path,
                        Some(&shaders_dir),
                        e,
                        monorok_shader::ShaderStage::Compute,
                        monorok_shader::ShaderTarget::DxilSm6_6,
                    )
                    .ok()
                    .map(|c| c.bytecode)
                };
                match (
                    comp("csDx12ClearVfxTiles"),
                    comp("csDx12StepAndBinVfxParticles"),
                    comp("csDx12CompositeVfxTiles"),
                ) {
                    (Some(a), Some(b), Some(c)) => Some([a, b, c]),
                    _ => None,
                }
            } else {
                None
            }
        } else {
            None
        };
        if dxil_bytecode.is_some() && sc.cache_hits().saturating_sub(hits_before) < 6 {
            let _ =
                sc.save_disk_cache(&disk_cache_dir, vendor_id, device_id, DX12_CACHE_DRIVER_TAG);
        }

        let msdf_atlas = monorok_2d::build_default_msdf_atlas(48, 6.0);
        let msdf_atlas_rgba = msdf_atlas.to_rgba8_bytes();
        let (msdf_atlas_w, msdf_atlas_h) = (msdf_atlas.width, msdf_atlas.height);
        Self {
            dxil_bytecode,
            fsr_dxil_bytecode,
            ui_dxil_bytecode,
            vfx_dxil_bytecodes,
            msdf_atlas_w,
            msdf_atlas_h,
            msdf_atlas_rgba,
            msdf_atlas,
            pipeline: None,
            mesh_id_to_slot: std::collections::BTreeMap::new(),
            mesh_id_meta: std::collections::BTreeMap::new(),
            tex_uploaded_count: 0,
            ui_tex_uploaded_count: 0,
            instances_scratch: Vec::with_capacity(256),
            lights_scratch: Vec::with_capacity(32),
            materials_scratch: Vec::with_capacity(32),
            ui_quads_scratch: Vec::with_capacity(256),
            ui_glyphs_scratch: Vec::with_capacity(1024),
            ui_quads_bytes_scratch: Vec::with_capacity(256 * 64),
            ui_glyphs_bytes_scratch: Vec::with_capacity(1024 * 48),
            dirty_ids_scratch: Vec::with_capacity(16),
            gpu_vfx_cmds_scratch: Vec::new(),
            prev_view_proj: None,
            prev_time_seconds: None,
            direct_instances_scratch: Vec::with_capacity(256),
            built_generation: 0,
            built_extent: (0, 0),
        }
    }

    /// Returns the most recent non-blocking DirectX 12 GPU pass timestamp breakdown (`PROF-002`, `TOOL-005`).
    #[must_use]
    pub fn last_gpu_timings(&self) -> monorok_core::GpuFrameTimings {
        self.pipeline.as_ref().map_or_else(
            monorok_core::GpuFrameTimings::default,
            monorok_rhi_dx12::Dx12Renderer::last_gpu_timings,
        )
    }

    /// Recompiles `shaders/dx12_rt.slang` and `shaders/dx12_ui_composite.slang` to SM 6.6
    /// `DXIL` and resets the cached DXR pipeline for live `.slang` shader hot-reloading (`SHD-003`).
    pub fn reload_shaders(&mut self, dx12_gpu: &monorok_rhi_dx12::Dx12Device) -> bool {
        let fresh = Self::initialize(dx12_gpu);
        if fresh.dxil_bytecode.is_none() {
            return false;
        }
        self.dxil_bytecode = fresh.dxil_bytecode;
        self.fsr_dxil_bytecode = fresh.fsr_dxil_bytecode;
        self.ui_dxil_bytecode = fresh.ui_dxil_bytecode;
        self.vfx_dxil_bytecodes = fresh.vfx_dxil_bytecodes;
        self.pipeline = None;
        true
    }

    /// Renders a hardware ray-traced DirectX 12 Ultimate (`DXR 1.1`) renderer frame (`GPU-002`).
    ///
    /// # Errors
    /// Returns [`monorok_rhi::RhiError`] if `DXR 1.1` / `DXIL` compilation is unavailable or GPU execution fails.
    #[inline(never)]
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn render_frame(
        &mut self,
        dx12_gpu: &mut monorok_rhi_dx12::Dx12Device,
        world: &monorok_ecs::World,
        store: &monorok_scene::EngineAssetStore,
        env: &monorok_scene::SceneEnvironment,
        width: u32,
        height: u32,
        frame_index: u32,
        time_seconds: f32,
        interpolation_alpha: f32,
        present_to_swapchain: bool,
        readback_rgba: bool,
    ) -> Result<Option<Vec<u8>>, monorok_rhi::RhiError> {
        self.render_frame_internal(
            dx12_gpu,
            world,
            Dx12StoreRef::Shared(store),
            env,
            None,
            width,
            height,
            frame_index,
            time_seconds,
            interpolation_alpha,
            present_to_swapchain,
            readback_rgba,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn render_frame_internal(
        &mut self,
        dx12_gpu: &mut monorok_rhi_dx12::Dx12Device,
        world: &monorok_ecs::World,
        mut store_arg: Dx12StoreRef<'_>,
        env: &monorok_scene::SceneEnvironment,
        ui_desc: Option<&monorok_rhi_dx12::Dx12UiCompositeDesc<'_>>,
        width: u32,
        height: u32,
        frame_index: u32,
        time_seconds: f32,
        interpolation_alpha: f32,
        present_to_swapchain: bool,
        readback_rgba: bool,
    ) -> Result<Option<Vec<u8>>, monorok_rhi::RhiError> {
        let Some(dxil) = self.dxil_bytecode.as_deref() else {
            return Err(monorok_rhi::RhiError::BackendInitFailed);
        };

        if self.pipeline.is_some() && self.built_extent != (width, height) {
            if let Some(ref mut pipe) = self.pipeline {
                if pipe.resize_attachments(width, height).is_ok() {
                    self.built_extent = (width, height);
                    self.prev_view_proj = None;
                } else {
                    self.pipeline = None;
                }
            }
        }

        let topology_changed = self.built_generation != store_arg.as_ref().topology_generation();
        let mut need_full_rebuild = self.pipeline.is_none();
        if !need_full_rebuild && topology_changed {
            let store = store_arg.as_ref();
            let can_append = self.mesh_id_meta.iter().all(|(&id, &(vc, ic))| {
                store
                    .meshes()
                    .get(&id)
                    .is_some_and(|m| m.positions.len() == vc && m.indices.len() == ic)
            });
            if can_append {
                if let Some(ref mut pipe) = self.pipeline {
                    let mut new_ids = Vec::new();
                    let mut new_meshes = Vec::new();
                    for (&mesh_id, m) in store.meshes() {
                        if !self.mesh_id_to_slot.contains_key(&mesh_id) {
                            new_ids.push((mesh_id, (m.positions.len(), m.indices.len())));
                            new_meshes.push(monorok_rhi_dx12::GpuRtMeshAsset {
                                positions: m.positions.clone(),
                                normals: m.normals.clone(),
                                uvs: m.uvs.clone(),
                                indices: m.indices.clone(),
                            });
                        }
                    }
                    let base_slot = pipe.mesh_count() as u32;
                    if new_meshes.is_empty() || pipe.append_meshes(&new_meshes).is_ok() {
                        for (idx, (mesh_id, meta)) in new_ids.into_iter().enumerate() {
                            self.mesh_id_to_slot.insert(mesh_id, base_slot + idx as u32);
                            self.mesh_id_meta.insert(mesh_id, meta);
                        }
                        self.built_generation = store.topology_generation();
                    } else {
                        need_full_rebuild = true;
                    }
                }
            } else {
                need_full_rebuild = true;
            }
        }

        if need_full_rebuild {
            let store = store_arg.as_ref();
            let mut gpu_meshes = Vec::with_capacity(store.mesh_count());
            self.mesh_id_to_slot.clear();
            self.mesh_id_meta.clear();
            for (&mesh_id, m) in store.meshes() {
                let slot = gpu_meshes.len() as u32;
                self.mesh_id_to_slot.insert(mesh_id, slot);
                self.mesh_id_meta
                    .insert(mesh_id, (m.positions.len(), m.indices.len()));
                gpu_meshes.push(monorok_rhi_dx12::GpuRtMeshAsset {
                    positions: m.positions.clone(),
                    normals: m.normals.clone(),
                    uvs: m.uvs.clone(),
                    indices: m.indices.clone(),
                });
            }
            let mut new_pipe = dx12_gpu.create_renderer_with_ui(
                dxil,
                self.ui_dxil_bytecode.as_deref(),
                self.msdf_atlas_w,
                self.msdf_atlas_h,
                &self.msdf_atlas_rgba,
                width,
                height,
                &gpu_meshes,
            )?;
            if let Some(ref fsr_dxil) = self.fsr_dxil_bytecode {
                let _ = new_pipe.enable_fsr_upscaler(fsr_dxil);
            }
            if let Some([ref v0, ref v1, ref v2]) = self.vfx_dxil_bytecodes {
                let _ = new_pipe.enable_gpu_vfx_pool(v0, v1, v2);
            }
            self.pipeline = Some(new_pipe);
            self.built_generation = store.topology_generation();
            self.built_extent = (width, height);
            self.tex_uploaded_count = 0;
            self.ui_tex_uploaded_count = 0;
            self.prev_view_proj = None;
        }

        if let Some(ref mut pipe) = self.pipeline {
            {
                let store = store_arg.as_ref();
                pipe.set_render_scale(store.render_scale(), store.fsr_sharpness());
            }
            let pbr_cap = pipe.pbr_tile_capacity() as usize;
            let ui_cap = pipe.ui_tile_capacity() as usize;
            {
                let store = store_arg.as_ref();
                let upload_budget = store.streaming_upload_budget_bytes();
                let mut bytes_streamed = 0usize;
                if store.textures().len() < self.tex_uploaded_count {
                    self.tex_uploaded_count = 0;
                }
                let mut next_tex_count = self.tex_uploaded_count;
                for (tex_idx, tex) in store
                    .textures()
                    .iter()
                    .enumerate()
                    .skip(self.tex_uploaded_count)
                {
                    let tile_idx = 7 + tex_idx;
                    if tile_idx >= pbr_cap {
                        next_tex_count = store.textures().len();
                        break;
                    }
                    if bytes_streamed > 0 && bytes_streamed >= upload_budget {
                        break;
                    }
                    let _ = pipe.upload_pbr_atlas_tile(
                        tile_idx as u32,
                        tex.width,
                        tex.height,
                        &tex.rgba8,
                    );
                    bytes_streamed = bytes_streamed.saturating_add(tex.rgba8.len());
                    next_tex_count = tex_idx + 1;
                }
                self.tex_uploaded_count = next_tex_count;

                if store.ui_texture_count() < self.ui_tex_uploaded_count {
                    self.ui_tex_uploaded_count = 0;
                }
                let mut next_ui_count = self.ui_tex_uploaded_count;
                for (slot, tex) in store
                    .ui_textures()
                    .iter()
                    .enumerate()
                    .take(ui_cap)
                    .skip(self.ui_tex_uploaded_count)
                {
                    if bytes_streamed > 0 && bytes_streamed >= upload_budget {
                        break;
                    }
                    let _ =
                        pipe.upload_ui_atlas_tile(slot as u32, tex.width, tex.height, &tex.rgba8);
                    bytes_streamed = bytes_streamed.saturating_add(tex.rgba8.len());
                    next_ui_count = slot + 1;
                }
                self.ui_tex_uploaded_count = next_ui_count;
            }

            if let Dx12StoreRef::Mut(ref mut store_mut) = store_arg {
                if pipe.has_gpu_vfx_pool() {
                    store_mut.set_gpu_vfx_engaged(true);
                    let (dt_vfx, _, _) =
                        store_mut.drain_gpu_vfx_emitter_cmds_into(&mut self.gpu_vfx_cmds_scratch);
                    if !self.gpu_vfx_cmds_scratch.is_empty() || dt_vfx > 0.0 {
                        pipe.queue_gpu_vfx_emitters(&self.gpu_vfx_cmds_scratch, dt_vfx);
                    }
                }
                store_mut.drain_dirty_textures_into(&mut self.dirty_ids_scratch);
                for &dirty_tex in &self.dirty_ids_scratch {
                    let tile_idx = 7 + (dirty_tex as usize);
                    if tile_idx < pbr_cap {
                        if let Some(tex) = store_mut.textures().get(dirty_tex as usize) {
                            let _ = pipe.upload_pbr_atlas_tile(
                                tile_idx as u32,
                                tex.width,
                                tex.height,
                                &tex.rgba8,
                            );
                        }
                    }
                }

                store_mut.drain_dirty_ui_textures_into(&mut self.dirty_ids_scratch);
                for &dirty_ui in &self.dirty_ids_scratch {
                    if (dirty_ui as usize) < ui_cap {
                        if let Some(tex) = store_mut.ui_textures().get(dirty_ui as usize) {
                            let _ = pipe
                                .upload_ui_atlas_tile(dirty_ui, tex.width, tex.height, &tex.rgba8);
                        }
                    }
                }

                store_mut.drain_dirty_deformable_meshes_into(&mut self.dirty_ids_scratch);
                for &dirty_id in &self.dirty_ids_scratch {
                    if let (Some(&slot), Some(m)) = (
                        self.mesh_id_to_slot.get(&dirty_id),
                        store_mut.meshes().get(&dirty_id),
                    ) {
                        let prev_pos = store_mut
                            .prev_deformable_positions(dirty_id)
                            .unwrap_or(&m.positions);
                        let _ = pipe.update_deformable_mesh(
                            slot as usize,
                            &m.positions,
                            prev_pos,
                            &m.normals,
                        );
                    }
                }
                let _ = store_mut.take_materials_dirty();
            }
        }

        let store = store_arg.as_ref();

        let pbr_tile_cap = self
            .pipeline
            .as_ref()
            .map_or(256, monorok_rhi_dx12::Dx12Renderer::pbr_tile_capacity);
        let resolve_dx12_mat_tex = |id: u32| -> Option<u32> {
            let clean = id
                & !(monorok_scene::EngineAssetStore::UI_TEXTURE_ID_FLAG
                    | monorok_scene::EngineAssetStore::HIRES_3D_TEXTURE_ID_FLAG);
            let tile = 7u32.saturating_add(clean);
            (tile < pbr_tile_cap).then_some(tile)
        };
        self.materials_scratch.clear();
        for mat in store.materials() {
            let albedo_tile = mat
                .albedo_texture
                .and_then(resolve_dx12_mat_tex)
                .unwrap_or(0);
            let normal_tile = mat
                .normal_texture
                .and_then(resolve_dx12_mat_tex)
                .unwrap_or(1);
            let mr_tile = mat
                .metallic_roughness_texture
                .and_then(resolve_dx12_mat_tex)
                .unwrap_or(2);
            let mask_plus_1 = mat
                .splat_mask_texture
                .and_then(resolve_dx12_mat_tex)
                .map_or(0.0, |t| (t + 1) as f32);
            self.materials_scratch.push(monorok_rhi_dx12::GpuMaterial {
                base_color: mat.base_color,
                emissive_metallic: [
                    mat.emissive[0],
                    mat.emissive[1],
                    mat.emissive[2],
                    mat.metallic,
                ],
                rough_uv_cutoff_coat: [
                    mat.roughness,
                    mat.uv_scale,
                    mat.alpha_cutoff,
                    mat.clearcoat,
                ],
                coat_rough_sheen_subsurf: [
                    mat.clearcoat_roughness,
                    mat.sheen_roughness,
                    mat.sheen_intensity,
                    mat.subsurface,
                ],
                tiles: [albedo_tile, normal_tile, mr_tile, 0],
                splat_detail_tiles: [
                    mat.splat_detail_textures[0]
                        .and_then(resolve_dx12_mat_tex)
                        .unwrap_or(0),
                    mat.splat_detail_textures[1]
                        .and_then(resolve_dx12_mat_tex)
                        .unwrap_or(0),
                    mat.splat_detail_textures[2]
                        .and_then(resolve_dx12_mat_tex)
                        .unwrap_or(0),
                    mat.splat_detail_textures[3]
                        .and_then(resolve_dx12_mat_tex)
                        .unwrap_or(0),
                ],
                splat_params: [
                    mask_plus_1,
                    mat.splat_detail_scale.max(0.05),
                    mat.splat_uv_per_metre.max(0.0),
                    0.0,
                ],
            });
        }

        let basis = crate::frame_prep::PreparedCameraBasis::from_env(env, width, height);
        let (fov_y, aspect, safe_fwd) = (
            basis.fov_y_rad.clamp(0.25, 2.2),
            basis.aspect,
            basis.forward,
        );

        let alpha = interpolation_alpha.clamp(0.0, 1.0);
        let max_mat = (self.materials_scratch.len().saturating_sub(1)) as u32;
        self.instances_scratch.clear();
        let wind_shears = world.custom_column::<monorok_ecs::WindShear>();
        for (e, r) in world.renderables.iter() {
            if r.visible && !r.culled {
                if let Some(&curr_tr) = world.transforms.get(e) {
                    let prev_tr = world.previous_transforms.get(e).map_or(curr_tr, |pt| pt.0);
                    let interp = if alpha >= 0.999_9 {
                        curr_tr
                    } else {
                        prev_tr.interpolate(&curr_tr, alpha)
                    };
                    let (local_c, local_r) = store.mesh_bounding_sphere(r.meshlet_asset_id);
                    let sph = transform_local_sphere(&interp, local_c, local_r);
                    let world_r = sph[3];
                    let world_c = monorok_math::Vec3::new(sph[0], sph[1], sph[2]);
                    let rel = world_c - env.camera_eye;
                    let cam_dist = rel.length();
                    if (!r.cast_shadows || cam_dist > 160.0 + world_r)
                        && rel.dot(safe_fwd) + world_r < 0.04
                    {
                        continue;
                    }
                    let resolved_id =
                        store.resolve_mesh_lod(r.meshlet_asset_id, (cam_dist - world_r).max(0.0));
                    let m = interp.to_matrix();
                    let pm = prev_tr.to_matrix();
                    let mut transform_3x4 = [
                        [m.cols[0][0], m.cols[1][0], m.cols[2][0], m.cols[3][0]],
                        [m.cols[0][1], m.cols[1][1], m.cols[2][1], m.cols[3][1]],
                        [m.cols[0][2], m.cols[1][2], m.cols[2][2], m.cols[3][2]],
                    ];
                    let mut prev_transform_3x4 = [
                        [pm.cols[0][0], pm.cols[1][0], pm.cols[2][0], pm.cols[3][0]],
                        [pm.cols[0][1], pm.cols[1][1], pm.cols[2][1], pm.cols[3][1]],
                        [pm.cols[0][2], pm.cols[1][2], pm.cols[2][2], pm.cols[3][2]],
                    ];
                    if let Some(&ws) = wind_shears.and_then(|col| col.get(e)) {
                        transform_3x4 = ws.apply_to_3x4(transform_3x4, ws.shear_xz);
                        prev_transform_3x4 = ws.apply_to_3x4(prev_transform_3x4, ws.prev_shear_xz);
                    }
                    let slot = self
                        .mesh_id_to_slot
                        .get(&resolved_id)
                        .or_else(|| self.mesh_id_to_slot.get(&r.meshlet_asset_id))
                        .copied()
                        .unwrap_or(0);
                    self.instances_scratch
                        .push(monorok_rhi_dx12::GpuRtMeshInstance {
                            mesh_index: slot,
                            material_index: r.material_slot.min(max_mat),
                            custom_id: e.index.saturating_add(1),
                            cast_shadows: r.cast_shadows,
                            force_opaque: true,
                            transform_3x4,
                            prev_transform_3x4,
                        });
                }
            }
        }

        let prev_time = self.prev_time_seconds.unwrap_or(time_seconds);
        self.prev_time_seconds = Some(time_seconds);
        store.emit_terrain_and_foliage_instances(
            env.camera_eye,
            safe_fwd,
            time_seconds,
            prev_time,
            8_192usize.saturating_sub(self.instances_scratch.len()),
            &mut self.direct_instances_scratch,
        );
        for d in &self.direct_instances_scratch {
            if let Some(&mesh_slot) = self.mesh_id_to_slot.get(&d.mesh_asset_id) {
                let mat_idx = d.material_slot.min(max_mat);
                self.instances_scratch.push(monorok_rhi::GpuRtMeshInstance {
                    mesh_index: mesh_slot,
                    material_index: mat_idx,
                    custom_id: d.custom_id,
                    cast_shadows: d.cast_shadows,
                    force_opaque: true,
                    transform_3x4: d.transform_3x4,
                    prev_transform_3x4: d.prev_transform_3x4,
                });
            }
        }

        crate::frame_prep::extract_world_punctual_lights_into(
            world,
            120.0,
            &mut self.lights_scratch,
        );

        let curr_vp = monorok_math::Mat4::perspective_infinite_reverse_z_rh(fov_y, aspect, 0.1)
            * monorok_math::Mat4::look_at_rh(
                env.camera_eye,
                env.camera_eye + safe_fwd,
                monorok_math::Vec3::Y,
            );
        let prev_vp = self.prev_view_proj.unwrap_or(curr_vp);
        self.prev_view_proj = Some(curr_vp);
        let packed_counts =
            (self.lights_scratch.len().min(1023) as u32) | ((frame_index & 0xFFFF) << 16);
        let dx12_basis = crate::frame_prep::PreparedCameraBasis {
            fov_y_rad: fov_y,
            tan_half_fov_y: (fov_y * 0.5).tan(),
            ..basis
        };
        let uni = crate::frame_prep::pack_frame_uniforms(
            env,
            &dx12_basis,
            &curr_vp,
            &prev_vp,
            time_seconds,
            0.0,
            env.wind_velocity,
            [width, height, packed_counts, 0],
        );

        self.pipeline
            .as_mut()
            .ok_or(monorok_rhi::RhiError::BackendInitFailed)?
            .render_frame_with_ui(
                &uni,
                &self.instances_scratch,
                &self.materials_scratch,
                &self.lights_scratch,
                ui_desc,
                present_to_swapchain,
                readback_rgba,
            )
    }

    /// Full windowed DirectX 12 Ultimate renderer frame entry point with GPU `UiTree`, `SpriteBatcher`,
    /// `Canvas2D`, 3-channel MSDF vector text, `OverlayLayerDesc`, and zero-copy swapchain present (`GPU-002`).
    #[inline(never)]
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn render_windowed_frame(
        &mut self,
        dx12_gpu: &mut monorok_rhi_dx12::Dx12Device,
        store: &mut monorok_scene::EngineAssetStore,
        world: &monorok_ecs::World,
        env: &monorok_scene::SceneEnvironment,
        ui_tree: Option<&mut monorok_ui::UiTree>,
        sprite_batcher: Option<&mut monorok_2d::SpriteBatcher>,
        canvas_2d: Option<&mut monorok_2d::Canvas2D>,
        interpolation_alpha: f32,
        width: u32,
        height: u32,
        frame_index: u32,
        time_seconds: f32,
        present_to_swapchain: bool,
        readback_rgba: bool,
    ) -> FrameOutcome {
        let dx12_ui_cap = self
            .pipeline
            .as_ref()
            .map_or(16, monorok_rhi_dx12::Dx12Renderer::ui_tile_capacity);
        let dx12_pbr_cap = self
            .pipeline
            .as_ref()
            .map_or(256, monorok_rhi_dx12::Dx12Renderer::pbr_tile_capacity);
        let (ui_quad_count, ui_glyph_count) = crate::frame_prep::encode_frame_ui_batches(
            width,
            height,
            &self.msdf_atlas,
            canvas_2d,
            sprite_batcher,
            ui_tree,
            |tex_id: u32| -> f32 {
                if tex_id == u32::MAX {
                    0.0
                } else if (tex_id & monorok_scene::EngineAssetStore::UI_TEXTURE_ID_FLAG) != 0 {
                    let ui_slot = tex_id & !monorok_scene::EngineAssetStore::UI_TEXTURE_ID_FLAG;
                    if ui_slot < dx12_ui_cap {
                        (16_384 + ui_slot) as f32
                    } else {
                        0.0
                    }
                } else {
                    let tile = 7u32.saturating_add(tex_id);
                    if tile < dx12_pbr_cap {
                        tile as f32
                    } else {
                        0.0
                    }
                }
            },
            &mut self.ui_quads_scratch,
            &mut self.ui_glyphs_scratch,
            &mut self.ui_quads_bytes_scratch,
            &mut self.ui_glyphs_bytes_scratch,
        );

        let (ov_w, ov_h, ov_dst, ov_lb, ov_bytes): (u32, u32, [u32; 4], bool, Vec<u8>) =
            if let Some(ov) = store.overlay_rgba8() {
                (
                    ov.width,
                    ov.height,
                    ov.dst_rect,
                    ov.letterbox_bars,
                    ov.rgba8.clone(),
                )
            } else {
                (0, 0, [0; 4], false, Vec::new())
            };

        let q_bytes = std::mem::take(&mut self.ui_quads_bytes_scratch);
        let g_bytes = std::mem::take(&mut self.ui_glyphs_bytes_scratch);
        let detached_ui = monorok_rhi_dx12::Dx12UiCompositeDesc {
            ui_quad_count,
            ui_quads_bytes: &q_bytes,
            ui_glyph_count,
            ui_glyphs_bytes: &g_bytes,
            overlay_width: ov_w,
            overlay_height: ov_h,
            overlay_dst_rect: ov_dst,
            overlay_letterbox: ov_lb,
            overlay_rgba8: &ov_bytes,
        };

        let res = self.render_frame_internal(
            dx12_gpu,
            world,
            Dx12StoreRef::Mut(store),
            env,
            Some(&detached_ui),
            width,
            height,
            frame_index,
            time_seconds,
            interpolation_alpha,
            present_to_swapchain,
            readback_rgba,
        );
        self.ui_quads_bytes_scratch = q_bytes;
        self.ui_glyphs_bytes_scratch = g_bytes;

        match res {
            Ok(Some(pixels)) => FrameOutcome::ReadbackRgba(pixels),
            Ok(None) => FrameOutcome::PresentedZeroCopy,
            Err(_) => FrameOutcome::Unavailable,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use monorok_math::Vec3;

    #[test]
    fn simd4_perspective_frustum_culler_accepts_in_view_and_rejects_outside() {
        let spheres = [
            [0.0, 0.0, -5.0, 0.5],   // directly in front -> visible
            [0.0, 0.0, 5.0, 0.5],    // behind camera -> culled
            [25.0, 0.0, -5.0, 0.5],  // far right of 60 deg FOV -> culled
            [0.0, 20.0, -5.0, 0.5],  // far above 60 deg FOV -> culled
            [1.2, -0.8, -6.0, 1.0],  // inside frustum -> visible
            [-30.0, 0.0, -4.0, 0.4], // remainder lane outside left -> culled
        ];
        let mut vis = Vec::new();
        let culled = cull_spheres_perspective_simd4(
            &spheres,
            Vec3::ZERO,
            Vec3::NEG_Z,
            Vec3::X,
            Vec3::Y,
            (60.0_f32.to_radians() * 0.5).tan(),
            16.0 / 9.0,
            0.04,
            &mut vis,
        );
        assert_eq!(vis, vec![true, false, false, false, true, false]);
        assert_eq!(culled, 4);

        let spheres10 = [
            [0.0, 0.0, -5.0, 0.5],
            [0.0, 0.0, 5.0, 0.5],
            [25.0, 0.0, -5.0, 0.5],
            [0.0, 20.0, -5.0, 0.5],
            [1.2, -0.8, -6.0, 1.0],
            [-30.0, 0.0, -4.0, 0.4],
            [0.5, 0.5, -10.0, 0.3],
            [-0.5, -0.5, -8.0, 0.3],
            [0.0, 0.0, 2.0, 0.1],
            [0.2, -0.2, -3.0, 0.2],
        ];
        let mut vis4 = Vec::new();
        let mut vis8 = Vec::new();
        let c4 = cull_spheres_perspective_simd4(
            &spheres10,
            Vec3::ZERO,
            Vec3::NEG_Z,
            Vec3::X,
            Vec3::Y,
            (60.0_f32.to_radians() * 0.5).tan(),
            16.0 / 9.0,
            0.04,
            &mut vis4,
        );
        let c8 = cull_spheres_perspective_simd8(
            &spheres10,
            Vec3::ZERO,
            Vec3::NEG_Z,
            Vec3::X,
            Vec3::Y,
            (60.0_f32.to_radians() * 0.5).tan(),
            16.0 / 9.0,
            0.04,
            &mut vis8,
        );
        assert_eq!(c4, c8);
        assert_eq!(vis4, vis8);
    }

    #[test]
    fn static_3x4_cache_invalidates_same_tick_transform_mutation() {
        let mut world = monorok_ecs::World::new();
        let tr_a = monorok_ecs::Transform::from_position(Vec3::new(1.0, 2.0, 3.0));
        let e = world.spawn();
        // Simulate `prev_tr == curr_tr` on a `steps == 0` frame where `world.tick` did not advance.
        world.transforms.insert_tracked(e, tr_a, world.tick);
        world.previous_transforms.insert_tracked(
            e,
            monorok_ecs::PreviousTransform(tr_a),
            world.tick,
        );

        let mut cache: Vec<Static3x4CacheEntry> = Vec::new();
        let tick_before = world.transforms.changed_tick(e).unwrap_or(u64::MAX);
        let mat_a = resolve_static_3x4_cached(&mut cache, e, tick_before, tr_a);
        assert!((mat_a[0][3] - 1.0).abs() < 1e-6);
        assert!((mat_a[1][3] - 2.0).abs() < 1e-6);
        assert!((mat_a[2][3] - 3.0).abs() < 1e-6);

        // Mutate the entity's transform at the SAME `world.tick` (no `world.advance_tick()`),
        // keeping `prev_tr == curr_tr` (first-person weapon camera-tracking on a `steps == 0` frame).
        let tr_b = monorok_ecs::Transform::from_position(Vec3::new(4.5, -1.25, 9.75));
        world.transforms.insert_tracked(e, tr_b, world.tick);
        world.previous_transforms.insert_tracked(
            e,
            monorok_ecs::PreviousTransform(tr_b),
            world.tick,
        );
        let tick_after = world.transforms.changed_tick(e).unwrap_or(u64::MAX);
        assert_eq!(
            tick_before, tick_after,
            "same-tick mutation preserves changed_tick"
        );

        let mat_b = resolve_static_3x4_cached(&mut cache, e, tick_after, tr_b);
        assert!((mat_b[0][3] - 4.5).abs() < 1e-6);
        assert!((mat_b[1][3] - (-1.25)).abs() < 1e-6);
        assert!((mat_b[2][3] - 9.75).abs() < 1e-6);
    }
}
