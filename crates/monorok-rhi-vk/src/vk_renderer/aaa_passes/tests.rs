use crate::vk_renderer::{RendererFrameDesc, RendererInitDesc};
use crate::{GpuRtMeshAsset, GpuRtMeshInstance, Vulkan13Device};
use monorok_rhi::{
    GpuAnomalyGust, GpuFogVolume, GpuFoliageBindVertex, GpuFrameUniforms, GpuMaterial,
    GpuPunctualLight, GraphicsDevice,
};
use monorok_shader::{ShaderCompileRequest, ShaderStage, ShaderTarget, SlangCompiler};
use std::path::Path;

#[test]
#[allow(clippy::too_many_lines)]
fn live_vulkan_aaa_passes_execute_cleanly_end_to_end() {
    let mut compiler = SlangCompiler::discover();
    if !compiler.is_available() {
        return;
    }
    let Some(mut gpu) = Vulkan13Device::try_new_hardware(true) else {
        return;
    };
    if !gpu.capabilities().hardware_ray_tracing {
        return;
    }
    let shaders = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("shaders");
    let pbr = shaders.join("pbr_gi_post.slang");
    let ui = shaders.join("ui_msdf_composite.slang");
    let froxel_rt = shaders.join("froxel_fog_rt.slang");
    let froxel = shaders.join("froxel_fog.slang");
    let skin = shaders.join("gpu_skinning.slang");

    let reqs = [
        ("csEmitCausticPhotons", pbr.as_path()),
        ("csPrimaryReStirGiVolumetrics", pbr.as_path()),
        ("csBuildLuminanceHistogram", pbr.as_path()),
        ("csResolveLuminanceHistogram", pbr.as_path()),
        ("csSvgfAtrousWavelet", pbr.as_path()),
        ("csSvgfTemporalAndCinematicPost", pbr.as_path()),
        ("csBinUiTiles", ui.as_path()),
        ("csCompositeUiAndMsdf", ui.as_path()),
        ("csGenerateSkyLut", pbr.as_path()),
        ("csSvgfTemporalReproject", pbr.as_path()),
        ("csBloomDownsampleKaris", pbr.as_path()),
        ("csBloomUpsampleDualKawase", pbr.as_path()),
        ("csInjectAndTemporalFroxelFogRt", froxel_rt.as_path()),
        ("csMarchFroxelRayTransmittance", froxel.as_path()),
        ("csDeformFoliageWind", skin.as_path()),
    ];
    let compile_reqs: Vec<ShaderCompileRequest<'_>> = reqs
        .iter()
        .map(|&(entry, file)| ShaderCompileRequest {
            shader_file: file,
            include_dir: Some(&shaders),
            entry_point: entry,
            stage: ShaderStage::Compute,
            target: ShaderTarget::Spirv1_5,
        })
        .collect();
    let blobs: Vec<Vec<u8>> = compiler
        .compile_files_parallel(&compile_reqs)
        .into_iter()
        .map(|r| r.expect("compile shader").bytecode)
        .collect();

    // Mesh 0: static ground quad; Mesh 1: deformable grass blade triangle for csDeformFoliageWind.
    let floor_mesh = GpuRtMeshAsset {
        positions: vec![
            [-6.0, 0.0, -6.0],
            [6.0, 0.0, -6.0],
            [6.0, 0.0, 6.0],
            [-6.0, 0.0, 6.0],
        ],
        normals: vec![[0.0, 1.0, 0.0]; 4],
        uvs: vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        indices: vec![0, 1, 2, 0, 2, 3],
    };
    let grass_mesh = GpuRtMeshAsset {
        positions: vec![[-0.2, 0.0, -2.0], [0.2, 0.0, -2.0], [0.0, 0.9, -2.0]],
        normals: vec![[0.0, 0.2, 0.98]; 3],
        uvs: vec![[0.0, 1.0], [1.0, 1.0], [0.5, 0.0]],
        indices: vec![0, 1, 2],
    };
    let mat_floor = GpuMaterial {
        base_color: [0.65, 0.65, 0.68, 1.0],
        emissive_metallic: [0.0, 0.0, 0.0, 0.05],
        rough_uv_cutoff_coat: [0.45, 2.0, 0.0, 0.15],
        coat_rough_sheen_subsurf: [0.12, 0.0, 0.45, 0.0],
        tiles: [u32::MAX, u32::MAX, u32::MAX, 0],
        splat_detail_tiles: [u32::MAX; 4],
        splat_params: [0.0; 4],
    };
    let mat_foliage = GpuMaterial {
        base_color: [0.18, 0.48, 0.14, 1.0],
        emissive_metallic: [0.0, 0.0, 0.0, 0.0],
        rough_uv_cutoff_coat: [0.55, 1.0, 0.0, 0.0],
        coat_rough_sheen_subsurf: [0.12, 0.0, 0.45, 0.72],
        tiles: [u32::MAX, u32::MAX, u32::MAX, 0],
        splat_detail_tiles: [u32::MAX; 4],
        splat_params: [0.0; 4],
    };
    let atlas_rgba = vec![200u8; 32 * 32 * 4];
    let mut renderer = gpu
        .create_renderer(&RendererInitDesc {
            photon_spirv: &blobs[0],
            photon_entry: "csEmitCausticPhotons",
            rt_spirv: &blobs[1],
            rt_entry: "csPrimaryReStirGiVolumetrics",
            hist_build_spirv: &blobs[2],
            hist_build_entry: "csBuildLuminanceHistogram",
            hist_resolve_spirv: &blobs[3],
            hist_resolve_entry: "csResolveLuminanceHistogram",
            atrous_spirv: Some(&blobs[4]),
            atrous_entry: "csSvgfAtrousWavelet",
            post_spirv: &blobs[5],
            post_entry: "csSvgfTemporalAndCinematicPost",
            ui_bin_spirv: &blobs[6],
            ui_bin_entry: "csBinUiTiles",
            ui_spirv: &blobs[7],
            ui_entry: "csCompositeUiAndMsdf",
            width: 64,
            height: 64,
            meshes: &[floor_mesh, grass_mesh],
            deformable_flags: &[false, true],
            opaque_flags: &[true, true],
            materials: &[mat_floor, mat_foliage],
            pbr_atlas_w: 32,
            pbr_atlas_h: 32,
            pbr_atlas_tile_px: 16,
            pbr_atlas_rgba8: &atlas_rgba,
            msdf_atlas_w: 32,
            msdf_atlas_h: 32,
            msdf_atlas_rgba8: &atlas_rgba,
        })
        .expect("create VulkanRenderer");

    renderer.enable_sky_lut(&blobs[8]).expect("enable_sky_lut");
    renderer
        .enable_temporal_reproject(&blobs[9])
        .expect("enable_temporal_reproject");
    renderer
        .enable_dual_kawase_bloom(&blobs[10], &blobs[11])
        .expect("enable_dual_kawase_bloom");
    renderer
        .enable_rt_froxel_fog(&blobs[12], &blobs[13])
        .expect("enable_rt_froxel_fog");
    renderer
        .enable_foliage_wind(&blobs[14])
        .expect("enable_foliage_wind");
    renderer.set_rain_wetness_overrides(0.92, 0.72);
    renderer.set_fog_volumes(&[GpuFogVolume::sphere(
        monorok_core::Vec3::new(0.0, 1.0, -2.5),
        3.0,
        [0.85, 0.90, 0.95],
        0.05,
        [0.02, 0.04, 0.06],
        0.65,
    )]);
    let bind_grass = [
        GpuFoliageBindVertex {
            position: [-0.2, 0.0, -2.0],
            u: 0.0,
            normal: [0.0, 0.2, 0.98],
            v: 1.0,
            bend_weight: 0.0,
            branch_phase: 0.0,
            leaf_flutter: 0.0,
            packed_color: 0xFFFF_FFFF,
        },
        GpuFoliageBindVertex {
            position: [0.2, 0.0, -2.0],
            u: 1.0,
            normal: [0.0, 0.2, 0.98],
            v: 1.0,
            bend_weight: 0.0,
            branch_phase: 0.0,
            leaf_flutter: 0.0,
            packed_color: 0xFFFF_FFFF,
        },
        GpuFoliageBindVertex {
            position: [0.0, 0.9, -2.0],
            u: 0.5,
            normal: [0.0, 0.2, 0.98],
            v: 0.0,
            bend_weight: 1.0,
            branch_phase: 0.25,
            leaf_flutter: 0.4,
            packed_color: 0xFFFF_FFFF,
        },
    ];
    renderer
        .register_foliage_wind_mesh(1, &bind_grass)
        .expect("register_foliage_wind_mesh");
    renderer.set_anomaly_gusts(&[GpuAnomalyGust {
        pos_radius: [0.0, 0.5, -2.0, 4.0],
        strength_phase_pad: [1.2, 0.6, 0.0, 0.0],
    }]);

    let ident = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ];
    let instances = [
        GpuRtMeshInstance {
            mesh_index: 0,
            material_index: 0,
            custom_id: 1,
            cast_shadows: true,
            force_opaque: true,
            transform_3x4: ident,
            prev_transform_3x4: ident,
        },
        GpuRtMeshInstance {
            mesh_index: 1,
            material_index: 1,
            custom_id: 2,
            cast_shadows: true,
            force_opaque: true,
            transform_3x4: ident,
            prev_transform_3x4: ident,
        },
    ];
    let light = GpuPunctualLight {
        pos_range: [0.0, 2.5, -1.5, 14.0],
        color_intensity: [1.0, 0.85, 0.65, 25.0],
        dir_inner_cos: [0.0, -1.0, 0.0, -2.0],
        outer_radius_shadow_vol: [-2.0, 0.1, 1.0, 1.0],
    };
    let mut uni = GpuFrameUniforms {
        camera_eye_fov: [0.0, 1.4, 2.0, 0.577],
        camera_forward_aspect: [0.0, -0.24, -0.97, 1.0],
        camera_right_exposure: [1.0, 0.0, 0.0, 0.0],
        camera_up_time: [0.0, 0.97, -0.24, 1.0],
        sun_dir_lux: [0.35, 0.82, 0.45, 2.8],
        sun_color_fog_density: [1.0, 0.94, 0.86, 0.015],
        fog_params: [0.08, 0.62, 1.0, 0.85],
        post_params0: [0.30, 0.001, 0.25, 0.01],
        post_params1: [6.0, 0.0, 0.2, 2.0],
        counts_and_flags: [
            64,
            64,
            1,
            GpuFrameUniforms::FLAG_CAMERA_CUT_RESET
                | GpuFrameUniforms::FLAG_ENABLE_RT_REFLECTIONS
                | GpuFrameUniforms::FLAG_ENABLE_VOLUMETRIC_GOD_RAYS,
        ],
        ..GpuFrameUniforms::default()
    };

    for frame_i in 0..2u32 {
        if frame_i > 0 {
            uni.counts_and_flags[3] &= !GpuFrameUniforms::FLAG_CAMERA_CUT_RESET;
            uni.camera_up_time[3] = 1.0 + (frame_i as f32) * 0.016;
        }
        renderer
            .queue_foliage_wind_dispatch(
                1,
                [2.5, 1.2],
                uni.camera_up_time[3],
                uni.camera_up_time[3] - 0.016,
                0.8,
                1.0,
                0.0,
                0.35,
            )
            .expect("queue_foliage_wind_dispatch");
        let rgba = renderer
            .render_frame(&RendererFrameDesc {
                uniforms: &uni,
                instances: &instances,
                lights: &[light],
                surface_stamps: &[],
                ui_quad_count: 0,
                ui_quads_bytes: &[],
                ui_glyph_count: 0,
                ui_glyphs_bytes: &[],
                overlay_rgba: None,
                present_to_swapchain: false,
                readback_rgba: true,
            })
            .expect("render_frame")
            .expect("readback_rgba");
        assert_eq!(rgba.len(), 64 * 64 * 4);
        let nonzero = rgba
            .chunks_exact(4)
            .filter(|p| p[0] > 0 || p[1] > 0 || p[2] > 0)
            .count();
        assert!(
            nonzero > 1000,
            "frame {frame_i}: expected lit rendered pixels, got {nonzero}"
        );
    }
    assert!(renderer.blas_refits_executed() >= 2);
}

#[test]
fn foliage_wind_slot_reuses_in_place_and_grows_on_larger_recycled_chunk() {
    use super::foliage_wind::{plan_foliage_mesh_slot, FoliageMeshRange};
    use monorok_rhi::RhiError;
    use std::collections::BTreeMap;

    let mut ranges: BTreeMap<usize, FoliageMeshRange> = BTreeMap::new();
    let mut cursor = 0u32;
    let cap_verts = 256u32;

    // Initial chunk registration on mesh slot 7 with 64 vertices.
    let first0 = plan_foliage_mesh_slot(&mut ranges, &mut cursor, cap_verts, 7, 64).unwrap();
    assert_eq!(first0, 0);
    assert_eq!(cursor, 64);
    assert_eq!(
        ranges[&7],
        FoliageMeshRange {
            first: 0,
            cap_count: 64,
            active_count: 64,
        }
    );

    // Recycled grass chunk on the same mesh slot with fewer vertices (40 <= 64):
    // must overwrite in-place at offset 0 without growing cursor, while retaining cap_count=64.
    let first1 = plan_foliage_mesh_slot(&mut ranges, &mut cursor, cap_verts, 7, 40).unwrap();
    assert_eq!(first1, 0);
    assert_eq!(cursor, 64);
    assert_eq!(
        ranges[&7],
        FoliageMeshRange {
            first: 0,
            cap_count: 64,
            active_count: 40,
        }
    );

    // Recycled chunk back up to original capacity (64 <= 64): still reuses in-place!
    let first2 = plan_foliage_mesh_slot(&mut ranges, &mut cursor, cap_verts, 7, 64).unwrap();
    assert_eq!(first2, 0);
    assert_eq!(cursor, 64);

    // Recycled chunk exceeding original capacity (96 > 64): allocates a fresh slice at cursor=64.
    let first3 = plan_foliage_mesh_slot(&mut ranges, &mut cursor, cap_verts, 7, 96).unwrap();
    assert_eq!(first3, 64);
    assert_eq!(cursor, 160);
    assert_eq!(
        ranges[&7],
        FoliageMeshRange {
            first: 64,
            cap_count: 96,
            active_count: 96,
        }
    );

    // Exceeding total SSBO vertex capacity returns OutOfDeviceMemory without corrupting range.
    let err = plan_foliage_mesh_slot(&mut ranges, &mut cursor, cap_verts, 7, 128);
    assert_eq!(err, Err(RhiError::OutOfDeviceMemory));
    assert_eq!(cursor, 160);
    assert_eq!(ranges[&7].first, 64);
    assert_eq!(ranges[&7].active_count, 96);
}
