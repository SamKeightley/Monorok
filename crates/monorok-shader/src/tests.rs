use std::path::Path;

use monorok_core::{Fnv64Hasher, Vec3};

use crate::cache::{restrict_cache_permissions, CacheKey};
use crate::*;

#[test]
fn pbr_material_specialization_key_tracks_alpha_and_sidedness() {
    let mut mat = MaterialAsset::standard_opaque("ObsidianBasalt", Vec3::splat(0.1), 0.65);
    assert_eq!(mat.specialization_key(), 0);
    mat.alpha_mode = AlphaMode::Mask { cutoff: 0.5 };
    mat.double_sided = true;
    assert_eq!(mat.specialization_key(), 0b101);
}

#[test]
fn slang_compiler_compiles_engine_slang_modules_to_valid_spirv_and_caches() {
    let mut compiler = SlangCompiler::discover();
    if !compiler.is_available() {
        return;
    }
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let shaders_dir = manifest_dir
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("shaders");

    let cull_spv = compiler
        .compile_file(
            &shaders_dir.join("visbuffer_cull.slang"),
            Some(&shaders_dir),
            "csCullMeshlets",
            ShaderStage::Compute,
            ShaderTarget::Spirv1_5,
        )
        .unwrap();
    assert!(cull_spv.bytecode.len() >= 64);

    let pbr_spv = compiler
        .compile_file(
            &shaders_dir.join("pbr_lighting.slang"),
            Some(&shaders_dir),
            "csShadePbr",
            ShaderStage::Compute,
            ShaderTarget::Spirv1_5,
        )
        .unwrap();
    assert!(pbr_spv.bytecode.len() >= 64);

    // Second compilation of unchanged source hits cache immediately (`GPU-011`).
    let _cached = compiler
        .compile_file(
            &shaders_dir.join("pbr_lighting.slang"),
            Some(&shaders_dir),
            "csShadePbr",
            ShaderStage::Compute,
            ShaderTarget::Spirv1_5,
        )
        .unwrap();
    assert_eq!(compiler.cache_hits(), 1);

    // Compile M2 `Modern`-tier Hi-Z downsample and 64-bit Visibility Buffer motion-vector shaders.
    let hiz_spv = compiler
        .compile_file(
            &shaders_dir.join("hiz_downsample.slang"),
            Some(&shaders_dir),
            "csBuildHiZMip",
            ShaderStage::Compute,
            ShaderTarget::Spirv1_5,
        )
        .unwrap();
    assert!(hiz_spv.bytecode.len() >= 64);

    let motion_spv = compiler
        .compile_file(
            &shaders_dir.join("visbuffer_motion.slang"),
            Some(&shaders_dir),
            "csResolveMotionVectors",
            ShaderStage::Compute,
            ShaderTarget::Spirv1_5,
        )
        .unwrap();
    assert!(motion_spv.bytecode.len() >= 64);

    let sky_spv = compiler
        .compile_file(
            &shaders_dir.join("sky_post.slang"),
            Some(&shaders_dir),
            "csSkyAndTonemap",
            ShaderStage::Compute,
            ShaderTarget::Spirv1_5,
        )
        .unwrap();
    assert!(sky_spv.bytecode.len() >= 64);

    for entry in [
        "csEmitCausticPhotons",
        "csPrimaryReStirGiVolumetrics",
        "csBuildLuminanceHistogram",
        "csResolveLuminanceHistogram",
        "csSvgfAtrousWavelet",
        "csSvgfTemporalAndCinematicPost",
    ] {
        let renderer_spv = compiler
            .compile_file(
                &shaders_dir.join("pbr_gi_post.slang"),
                Some(&shaders_dir),
                entry,
                ShaderStage::Compute,
                ShaderTarget::Spirv1_5,
            )
            .unwrap();
        assert!(renderer_spv.bytecode.len() >= 64);
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn slang_compiler_compiles_material_graph_and_high_end_dag_restir_shaders() {
    let mut compiler = SlangCompiler::discover();
    if !compiler.is_available() {
        return;
    }
    let shaders_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("shaders");

    // Compile M3 node-based PBR MaterialGraph -> Slang -> SPIR-V 1.5 (`SHD-006`).
    let mut graph = MaterialGraph::new("ObsidianGilded");
    let tex = graph.add_node(MaterialNode::TextureSample {
        bindless_slot: 0,
        uv_scale: 2.0,
    });
    let gold = graph.add_node(MaterialNode::ConstantVec3(Vec3::new(1.0, 0.78, 0.34)));
    let fresnel = graph.add_node(MaterialNode::FresnelSchlick {
        f0: gold,
        power: 5.0,
    });
    let metal = graph.add_node(MaterialNode::ConstantFloat(0.85));
    let rough = graph.add_node(MaterialNode::ConstantFloat(0.25));
    let blend = graph.add_node(MaterialNode::Lerp {
        a: tex,
        b: fresnel,
        t: metal,
    });
    let emissive = graph.add_node(MaterialNode::ConstantVec3(Vec3::ZERO));
    let _out = graph.add_node(MaterialNode::PbrOutput {
        base_color: blend,
        metallic: metal,
        roughness: rough,
        emissive,
    });

    let slang_src = graph.emit_slang_shader("csEvalMaterialGraph").unwrap();
    let mat_spv = compiler
        .compile_source(
            "obsidian_gilded.slang",
            &slang_src,
            None,
            "csEvalMaterialGraph",
            ShaderStage::Compute,
            ShaderTarget::Spirv1_5,
        )
        .unwrap();
    assert!(mat_spv.bytecode.len() >= 64);

    // Compile M4 `HighEnd`-tier DAG LOD cut and ReSTIR DI/GI compute shaders (`REN-H01`..`REN-H04`).
    let dag_spv = compiler
        .compile_file(
            &shaders_dir.join("dag_lod_select.slang"),
            Some(&shaders_dir),
            "csSelectDagLod",
            ShaderStage::Compute,
            ShaderTarget::Spirv1_5,
        )
        .unwrap();
    assert!(dag_spv.bytecode.len() >= 64);

    let restir_spv = compiler
        .compile_file(
            &shaders_dir.join("restir_di_gi.slang"),
            Some(&shaders_dir),
            "csRestirResample",
            ShaderStage::Compute,
            ShaderTarget::Spirv1_5,
        )
        .unwrap();
    assert!(restir_spv.bytecode.len() >= 64);

    let entropy_spv = compiler
        .compile_file(
            &shaders_dir.join("entropy_sharc.slang"),
            Some(&shaders_dir),
            "csStepEntropySharcContinuum",
            ShaderStage::Compute,
            ShaderTarget::Spirv1_5,
        )
        .unwrap();
    assert!(entropy_spv.bytecode.len() >= 64);

    let csg_spv = compiler
        .compile_file(
            &shaders_dir.join("sparse_brick_csg.slang"),
            Some(&shaders_dir),
            "csEvaluateSparseBrickSdf",
            ShaderStage::Compute,
            ShaderTarget::Spirv1_5,
        )
        .unwrap();
    assert!(csg_spv.bytecode.len() >= 64);

    let spec_spv = compiler
        .compile_file(
            &shaders_dir.join("spectrum_transport.slang"),
            Some(&shaders_dir),
            "csEvaluateSpectrumLinks",
            ShaderStage::Compute,
            ShaderTarget::Spirv1_5,
        )
        .unwrap();
    assert!(spec_spv.bytecode.len() >= 64);

    let nlos_spv = compiler
        .compile_file(
            &shaders_dir.join("tof_nlos_lidar.slang"),
            Some(&shaders_dir),
            "csBackprojectNlosTransientGrid",
            ShaderStage::Compute,
            ShaderTarget::Spirv1_5,
        )
        .unwrap();
    assert!(nlos_spv.bytecode.len() >= 64);

    let iso_spv = compiler
        .compile_file(
            &shaders_dir.join("isomorphic_q16_field.slang"),
            Some(&shaders_dir),
            "csStepIsomorphicQ16Field",
            ShaderStage::Compute,
            ShaderTarget::Spirv1_5,
        )
        .unwrap();
    assert!(iso_spv.bytecode.len() >= 64);

    let plume_spv = compiler
        .compile_file(
            &shaders_dir.join("chemosensory_plume.slang"),
            Some(&shaders_dir),
            "csStepChemosensoryPlumeQ16",
            ShaderStage::Compute,
            ShaderTarget::Spirv1_5,
        )
        .unwrap();
    assert!(plume_spv.bytecode.len() >= 64);

    // Verify PCI/driver-keyed persistent disk PSO/shader cache (`GPU-011`).
    let temp_cache = std::env::temp_dir().join("monorok_pso_disk_cache_test");
    let _ = std::fs::remove_dir_all(&temp_cache);
    let saved_file = compiler
        .save_disk_cache(&temp_cache, 0x10DE, 0x2C05, 0x0057_4000)
        .unwrap();
    assert!(saved_file.is_file());

    let mut cold_compiler = SlangCompiler::discover();
    let restored = cold_compiler
        .load_disk_cache(&temp_cache, 0x10DE, 0x2C05, 0x0057_4000)
        .unwrap();
    assert_eq!(restored, 9);
    let _ = std::fs::remove_dir_all(&temp_cache);
}

#[test]
fn entry_points_are_sanitized_and_world_readable_caches_are_ignored() {
    assert_eq!(sanitize_shader_entry_point("csShadePbr"), "csShadePbr");
    assert_eq!(sanitize_shader_entry_point("../csShadePbr"), "csShadePbr");
    assert_eq!(sanitize_shader_entry_point(".."), "main");

    let dir = std::env::temp_dir().join("monorok_cache_privacy_test");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut compiler = SlangCompiler::discover();
    compiler.cache.insert(
        CacheKey {
            source_fnv64: 7,
            entry_point: "csShadePbr".to_string(),
            target: ShaderTarget::Spirv1_5,
        },
        CompiledShaderBlob {
            entry_point: "csShadePbr".to_string(),
            target: ShaderTarget::Spirv1_5,
            stage: ShaderStage::Compute,
            source_fnv64: 7,
            reload_generation: 1,
            bytecode: vec![0x03, 0x02, 0x23, 0x07],
        },
    );
    let saved = compiler.save_disk_cache(&dir, 0x1002, 0x0001, 0x1).unwrap();
    assert!(saved.is_file());
    let mut cold = SlangCompiler::discover();
    assert_eq!(cold.load_disk_cache(&dir, 0x1002, 0x0001, 0x1).unwrap(), 1);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&saved, std::fs::Permissions::from_mode(0o644)).unwrap();
        let mut rejected = SlangCompiler::discover();
        assert_eq!(
            rejected.load_disk_cache(&dir, 0x1002, 0x0001, 0x1).unwrap(),
            0
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn load_disk_cache_rejects_mismatched_gpu_corrupt_entries_and_bad_spirv() {
    let dir = std::env::temp_dir().join("monorok_cache_validation_test");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let write_blob =
        |driver: u32, hdr_vendor: u32, count: u32, target_id: u8, stage_id: u8, bytecode: &[u8]| {
            let mut p = Vec::new();
            p.extend_from_slice(b"MPSO");
            p.extend_from_slice(&hdr_vendor.to_le_bytes());
            p.extend_from_slice(&0x2C05u32.to_le_bytes());
            p.extend_from_slice(&driver.to_le_bytes());
            p.extend_from_slice(&count.to_le_bytes());
            p.extend_from_slice(&42u64.to_le_bytes());
            p.push(target_id);
            p.push(stage_id);
            p.extend_from_slice(&4u16.to_le_bytes());
            p.extend_from_slice(b"main");
            p.extend_from_slice(&(bytecode.len() as u32).to_le_bytes());
            p.extend_from_slice(bytecode);
            let mut hasher = Fnv64Hasher::new();
            hasher.write_bytes(&p);
            p.extend_from_slice(&hasher.finish().to_le_bytes());
            let path = dir.join(format!("pso_cache_10de_2c05_{driver:08x}.mrkpso"));
            std::fs::write(&path, &p).unwrap();
            restrict_cache_permissions(&dir, &path);
        };

    let valid_spv = SPIRV_MAGIC.to_le_bytes();
    // Mismatched GPU vendor, unknown target, unknown stage, and truncated entry count.
    let io_cases: [(u32, u32, u32, u8, u8); 4] = [
        (1, 0x1002, 1, 0, 2),
        (2, 0x10DE, 1, 99, 2),
        (3, 0x10DE, 1, 0, 99),
        (4, 0x10DE, 2, 0, 2),
    ];
    let mut c = SlangCompiler::discover();
    for (driver, hdr_vendor, count, target_id, stage_id) in io_cases {
        write_blob(driver, hdr_vendor, count, target_id, stage_id, &valid_spv);
        assert!(matches!(
            c.load_disk_cache(&dir, 0x10DE, 0x2C05, driver),
            Err(ShaderError::IoFailure { .. })
        ));
        assert!(c.cache.is_empty());
    }

    // Non-SPIR-V magic and misaligned 5-byte SPIR-V payload.
    write_blob(5, 0x10DE, 1, 0, 2, b"NOPE");
    assert!(matches!(
        c.load_disk_cache(&dir, 0x10DE, 0x2C05, 5),
        Err(ShaderError::InvalidSpirvHeader { byte_len: 4 })
    ));
    write_blob(6, 0x10DE, 1, 0, 2, &[0x03, 0x02, 0x23, 0x07, 0x00]);
    assert!(matches!(
        c.load_disk_cache(&dir, 0x10DE, 0x2C05, 6),
        Err(ShaderError::InvalidSpirvHeader { byte_len: 5 })
    ));
    assert!(c.cache.is_empty());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn hash_shader_with_includes_tracks_all_module_headers() {
    let dir = std::env::temp_dir().join("monorok_shader_module_hash_test");
    let _ = std::fs::remove_dir_all(&dir);
    let mods = dir.join("modules");
    std::fs::create_dir_all(&mods).unwrap();
    let main_path = dir.join("pbr_gi_post.slang");
    let mod_a = mods.join("bsdf_disney.slang");
    let mod_b = mods.join("svgf_post.slang");
    std::fs::write(&main_path, b"// hub\n").unwrap();
    std::fs::write(&mod_a, b"float f(float x) { return x; }\n").unwrap();
    std::fs::write(&mod_b, b"float g(float x) { return x; }\n").unwrap();

    let src = std::fs::read(&main_path).unwrap();
    let h1 = SlangCompiler::hash_shader_with_includes(&src, &main_path, Some(&dir));
    let h1_implicit = SlangCompiler::hash_shader_with_includes(&src, &main_path, None);
    assert_eq!(h1, h1_implicit);

    std::fs::write(&mod_b, b"float g(float x) { return x * 2.0; }\n").unwrap();
    let h2 = SlangCompiler::hash_shader_with_includes(&src, &main_path, Some(&dir));
    assert_ne!(
        h1, h2,
        "editing any shaders/modules/*.slang must invalidate cache hash"
    );

    let mod_c = mods.join("sky_atmosphere.slang");
    std::fs::write(&mod_c, b"float s() { return 1.0; }\n").unwrap();
    let h3 = SlangCompiler::hash_shader_with_includes(&src, &main_path, Some(&dir));
    assert_ne!(
        h2, h3,
        "adding a new module header must invalidate cache hash"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
#[allow(clippy::too_many_lines)]
fn slang_compiler_compiles_wave3a_modular_aaa_and_dxil_shaders() {
    let mut compiler = SlangCompiler::discover();
    if !compiler.is_available() {
        return;
    }
    let shaders_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("shaders");

    let pbr_gi = shaders_dir.join("pbr_gi_post.slang");
    let froxel = shaders_dir.join("froxel_fog.slang");
    let froxel_rt = shaders_dir.join("froxel_fog_rt.slang");
    let skin = shaders_dir.join("gpu_skinning.slang");
    let vis64 = shaders_dir.join("modern_vis64_pbr_raster.slang");
    let ui = shaders_dir.join("ui_msdf_composite.slang");
    let xray = shaders_dir.join("xray_particles_gpu.slang");
    let dx12_rt = shaders_dir.join("dx12_rt.slang");
    let dx12_ui = shaders_dir.join("dx12_ui_composite.slang");

    let reqs = [
        // Modularized pbr_gi_post.slang + AAA passes (SPIR-V 1.5)
        ShaderCompileRequest {
            shader_file: &pbr_gi,
            include_dir: Some(&shaders_dir),
            entry_point: "csGenerateSkyLut",
            stage: ShaderStage::Compute,
            target: ShaderTarget::Spirv1_5,
        },
        ShaderCompileRequest {
            shader_file: &pbr_gi,
            include_dir: Some(&shaders_dir),
            entry_point: "csBuildClusteredLightGrid",
            stage: ShaderStage::Compute,
            target: ShaderTarget::Spirv1_5,
        },
        ShaderCompileRequest {
            shader_file: &pbr_gi,
            include_dir: Some(&shaders_dir),
            entry_point: "csSvgfTemporalReproject",
            stage: ShaderStage::Compute,
            target: ShaderTarget::Spirv1_5,
        },
        ShaderCompileRequest {
            shader_file: &pbr_gi,
            include_dir: Some(&shaders_dir),
            entry_point: "csBloomDownsampleKaris",
            stage: ShaderStage::Compute,
            target: ShaderTarget::Spirv1_5,
        },
        ShaderCompileRequest {
            shader_file: &pbr_gi,
            include_dir: Some(&shaders_dir),
            entry_point: "csBloomUpsampleDualKawase",
            stage: ShaderStage::Compute,
            target: ShaderTarget::Spirv1_5,
        },
        // Shadowed RT + non-RT Froxel Fog (SPIR-V 1.5)
        ShaderCompileRequest {
            shader_file: &froxel,
            include_dir: Some(&shaders_dir),
            entry_point: "csInjectAndTemporalFroxelFog",
            stage: ShaderStage::Compute,
            target: ShaderTarget::Spirv1_5,
        },
        ShaderCompileRequest {
            shader_file: &froxel_rt,
            include_dir: Some(&shaders_dir),
            entry_point: "csInjectAndTemporalFroxelFogRt",
            stage: ShaderStage::Compute,
            target: ShaderTarget::Spirv1_5,
        },
        ShaderCompileRequest {
            shader_file: &froxel,
            include_dir: Some(&shaders_dir),
            entry_point: "csMarchFroxelRayTransmittance",
            stage: ShaderStage::Compute,
            target: ShaderTarget::Spirv1_5,
        },
        ShaderCompileRequest {
            shader_file: &froxel,
            include_dir: Some(&shaders_dir),
            entry_point: "csCompositeFroxelAerialPerspective",
            stage: ShaderStage::Compute,
            target: ShaderTarget::Spirv1_5,
        },
        // GPU Skinning + Foliage Wind (SPIR-V 1.5)
        ShaderCompileRequest {
            shader_file: &skin,
            include_dir: Some(&shaders_dir),
            entry_point: "csSkinVertices",
            stage: ShaderStage::Compute,
            target: ShaderTarget::Spirv1_5,
        },
        ShaderCompileRequest {
            shader_file: &skin,
            include_dir: Some(&shaders_dir),
            entry_point: "csSkinVerticesBatch",
            stage: ShaderStage::Compute,
            target: ShaderTarget::Spirv1_5,
        },
        ShaderCompileRequest {
            shader_file: &skin,
            include_dir: Some(&shaders_dir),
            entry_point: "csDeformFoliageWind",
            stage: ShaderStage::Compute,
            target: ShaderTarget::Spirv1_5,
        },
        // Modern Vis64 Raster + UI MSDF (SPIR-V 1.5)
        ShaderCompileRequest {
            shader_file: &vis64,
            include_dir: Some(&shaders_dir),
            entry_point: "csClearModernVisBuffers",
            stage: ShaderStage::Compute,
            target: ShaderTarget::Spirv1_5,
        },
        ShaderCompileRequest {
            shader_file: &vis64,
            include_dir: Some(&shaders_dir),
            entry_point: "csRasterVis64Write",
            stage: ShaderStage::Compute,
            target: ShaderTarget::Spirv1_5,
        },
        ShaderCompileRequest {
            shader_file: &vis64,
            include_dir: Some(&shaders_dir),
            entry_point: "csShadeModernVis64PbrAndPost",
            stage: ShaderStage::Compute,
            target: ShaderTarget::Spirv1_5,
        },
        ShaderCompileRequest {
            shader_file: &ui,
            include_dir: Some(&shaders_dir),
            entry_point: "csBinUiTiles",
            stage: ShaderStage::Compute,
            target: ShaderTarget::Spirv1_5,
        },
        ShaderCompileRequest {
            shader_file: &ui,
            include_dir: Some(&shaders_dir),
            entry_point: "csCompositeUiAndMsdf",
            stage: ShaderStage::Compute,
            target: ShaderTarget::Spirv1_5,
        },
        // X-Ray GPU Particles (SPIR-V 1.5)
        ShaderCompileRequest {
            shader_file: &xray,
            include_dir: Some(&shaders_dir),
            entry_point: "csParticleEffectMain",
            stage: ShaderStage::Compute,
            target: ShaderTarget::Spirv1_5,
        },
        ShaderCompileRequest {
            shader_file: &xray,
            include_dir: Some(&shaders_dir),
            entry_point: "csParticleEffectChild",
            stage: ShaderStage::Compute,
            target: ShaderTarget::Spirv1_5,
        },
        ShaderCompileRequest {
            shader_file: &xray,
            include_dir: Some(&shaders_dir),
            entry_point: "csParticleExpandQuads",
            stage: ShaderStage::Compute,
            target: ShaderTarget::Spirv1_5,
        },
        // DXIL SM 6.5/6.6 cross-compilation verification
        ShaderCompileRequest {
            shader_file: &skin,
            include_dir: Some(&shaders_dir),
            entry_point: "csSkinVerticesBatch",
            stage: ShaderStage::Compute,
            target: ShaderTarget::DxilSm6_6,
        },
        ShaderCompileRequest {
            shader_file: &skin,
            include_dir: Some(&shaders_dir),
            entry_point: "csDeformFoliageWind",
            stage: ShaderStage::Compute,
            target: ShaderTarget::DxilSm6_6,
        },
        ShaderCompileRequest {
            shader_file: &dx12_rt,
            include_dir: Some(&shaders_dir),
            entry_point: "csDx12PrimaryPbrGiPost",
            stage: ShaderStage::Compute,
            target: ShaderTarget::DxilSm6_6,
        },
        ShaderCompileRequest {
            shader_file: &dx12_ui,
            include_dir: Some(&shaders_dir),
            entry_point: "csDx12CompositeUiAndMsdf",
            stage: ShaderStage::Compute,
            target: ShaderTarget::DxilSm6_6,
        },
    ];

    let compiled = compiler.compile_files_parallel(&reqs);
    for (req, res) in reqs.iter().zip(compiled) {
        let blob = res.unwrap_or_else(|e| {
            panic!(
                "failed compiling {}::{} ({:?}): {e}",
                req.shader_file.display(),
                req.entry_point,
                req.target
            )
        });
        assert!(
            blob.bytecode.len() >= 64,
            "{}::{} bytecode unexpectedly small",
            req.shader_file.display(),
            req.entry_point
        );
    }
}

#[test]
fn material_graph_rejects_cycles() {
    let mut graph = MaterialGraph::new("CyclicBad");
    let a = graph.add_node(MaterialNode::Multiply {
        lhs: MaterialNodeId(1),
        rhs: MaterialNodeId(1),
    });
    let b = graph.add_node(MaterialNode::FresnelSchlick { f0: a, power: 5.0 });
    let zero = graph.add_node(MaterialNode::ConstantFloat(0.5));
    let _out = graph.add_node(MaterialNode::PbrOutput {
        base_color: b,
        metallic: zero,
        roughness: zero,
        emissive: zero,
    });
    assert_eq!(
        graph.topological_order(),
        Err(MaterialGraphError::CycleDetected(b))
    );
}
