use monorok_ecs::World;
use monorok_input::DeterministicInputFrame;
use monorok_platform::{DirectoryWatcher, HardwareClock, WatchedFileKind};

#[cfg(feature = "scripting")]
use crate::script_host;

#[cfg(feature = "shaders")]
fn parse_slang_entry_points_from_source(
    source: &str,
) -> Vec<(String, monorok_shader::ShaderStage)> {
    let lines: Vec<&str> = source.lines().collect();
    let mut out = Vec::new();
    for (idx, raw_line) in lines.iter().enumerate() {
        let line = raw_line.trim();
        let Some(pos) = line.find("[shader(\"") else {
            continue;
        };
        let rest = &line[pos + 9..];
        let Some(end_quote) = rest.find("\")]") else {
            continue;
        };
        let stage = match &rest[..end_quote] {
            "compute" => monorok_shader::ShaderStage::Compute,
            "vertex" => monorok_shader::ShaderStage::Vertex,
            "fragment" => monorok_shader::ShaderStage::Fragment,
            "mesh" => monorok_shader::ShaderStage::Mesh,
            "raygeneration" => monorok_shader::ShaderStage::RayGen,
            _ => continue,
        };
        let end_scan = (idx + 8).min(lines.len());
        for cand_raw in &lines[idx + 1..end_scan] {
            let cand = cand_raw.trim();
            if cand.is_empty() || cand.starts_with("//") || cand.starts_with('[') {
                continue;
            }
            if let Some(paren) = cand.find('(') {
                let before_paren = cand[..paren].trim_end();
                if let Some(name) = before_paren.split_whitespace().last() {
                    let clean = name.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '_');
                    if !clean.is_empty() {
                        out.push((clean.to_owned(), stage));
                    }
                }
                break;
            }
        }
    }
    out
}

#[cfg(feature = "shaders")]
fn known_slang_entry_points(file_name: &str) -> &'static [&'static str] {
    match file_name {
        "chemosensory_plume.slang" => &["csStepChemosensoryPlumeQ16"],
        "dag_lod_select.slang" => &["csSelectDagLod"],
        "dx12_dxr_rayquery.slang" => &["csDx12RayQuery"],
        "dx12_rt.slang" => &["csDx12PrimaryPbrGiPost"],
        "dx12_ui_composite.slang" => &["csDx12CompositeUiAndMsdf"],
        "dx12_vfx_indirect.slang" => &[
            "csDx12ClassifyMeshletsPhase1",
            "csDx12RetestDisoccludedPhase2",
            "csDx12ClearVfxTiles",
            "csDx12StepAndBinVfxParticles",
            "csDx12CompositeVfxTiles",
        ],
        "entropy_sharc.slang" => &["csStepEntropySharcContinuum"],
        "froxel_fog.slang" => &[
            "csInjectAndTemporalFroxelFog",
            "csMarchFroxelRayTransmittance",
            "csCompositeFroxelAerialPerspective",
        ],
        "fsr_post_stack.slang" => &["csFsrAndPostProcess"],
        "gpu_bcn_compress.slang" => &[
            "csCompressRgba8ToBc1",
            "csCompressRgba8ToBc7Mode6",
            "csCompressRgba16fToBc6hUf16",
        ],
        "gpu_decals.slang" => &["csProjectDbufferDecals"],
        "gpu_skinning.slang" => &[
            "csSkinVertices",
            "csSkinVerticesBatch",
            "csDownsampleHiZMip",
            "csDualBufferSkinning",
            "csSkinModernVerticesBatch",
        ],
        "hiz_downsample.slang" => &["csBuildHiZMip"],
        "isomorphic_q16_field.slang" => &["csStepIsomorphicQ16Field"],
        "modern_vis64_pbr_raster.slang" => &[
            "csClearModernVisBuffers",
            "csClearPhase2TileBins",
            "csClassifyMeshletsPhase1",
            "csBinCompactedPhase1",
            "csRetestAndBinPhase2",
            "csRasterDepthPrepass",
            "csRasterVis64Write",
            "csRasterVis64MergePhase2",
            "csBuildModernHiZMip",
            "csShadeModernVis64PbrAndPost",
        ],
        "pbr_gi_post.slang" => &[
            "csEmitCausticPhotons",
            "csBuildClusteredLightGrid",
            "csPrimaryReStirGiVolumetrics",
            "csBuildLuminanceHistogram",
            "csResolveLuminanceHistogram",
            "csSvgfAtrousWavelet",
            "csSvgfTemporalAndCinematicPost",
        ],
        "pbr_lighting.slang" => &["csShadePbr"],
        "restir_di_gi.slang" => &["csRestirResample"],
        "sky_post.slang" => &["csSkyAndTonemap"],
        "solari_fullscreen_rt.slang" => &["csSolariFullscreenRt"],
        "solari_rayquery.slang" => &["csSolariRayQuery"],
        "solari_svgf_denoise.slang" => &["csSvgfAtrousDenoise"],
        "sparse_brick_csg.slang" => &["csEvaluateSparseBrickSdf"],
        "spectrum_transport.slang" => &["csEvaluateSpectrumLinks"],
        "temporal_upscale_fsr.slang" => &["csFsrEasuRcasUpscale"],
        "terrain_foliage.slang" => &["csEvaluateTerrainAndFoliage"],
        "tof_nlos_lidar.slang" => &["csBackprojectNlosTransientGrid"],
        "ui_msdf_composite.slang" => &[
            "csCompositeUiAndMsdf",
            "csBinUiTiles",
            "csCompositeUiSpritesAndMsdf",
        ],
        "vfx_particles.slang" => &[
            "csSimulateVfxParticles",
            "csClearGpuVfxBins",
            "csStepAndCollideGpuVfxPool",
            "csCompositeGpuVfxTiled",
        ],
        "visbuffer_cull.slang" => &["csCullMeshlets"],
        "visbuffer_motion.slang" => &["csResolveMotionVectors"],
        "vsm_shadow.slang" => &[
            "csResetVsmPageTable",
            "csMarkNeededVsmPages",
            "csClearAllocatedVsmPages",
            "csRasterVsmShadowTris",
            "csEvaluateVsmDirectionalMask",
        ],
        "wave_field_probes.slang" => &["csEvaluateWaveFieldProbes"],
        "xray_particles_gpu.slang" => &[
            "csParticleWrite",
            "csParticlePlayer",
            "csParticleFinish",
            "csParticleEffectMain",
            "csParticleEffectChild",
            "csParticleExpandQuads",
            "csParticleClearTailQuads",
        ],
        _ => &[],
    }
}

#[cfg(feature = "shaders")]
pub(crate) fn resolve_slang_entry_points(
    full_path: &std::path::Path,
    relative_path: &str,
) -> (
    monorok_shader::ShaderTarget,
    Vec<(String, monorok_shader::ShaderStage)>,
) {
    let file_name = relative_path
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(relative_path);
    let target = if file_name.starts_with("dx12_") {
        monorok_shader::ShaderTarget::DxilSm6_6
    } else {
        monorok_shader::ShaderTarget::Spirv1_5
    };
    if file_name == "common.slang" {
        return (target, Vec::new());
    }
    if let Ok(src) = std::fs::read_to_string(full_path) {
        let parsed = parse_slang_entry_points_from_source(&src);
        if !parsed.is_empty() {
            return (target, parsed);
        }
    }
    let known = known_slang_entry_points(file_name);
    if !known.is_empty() {
        return (
            target,
            known
                .iter()
                .map(|&e| (e.to_owned(), monorok_shader::ShaderStage::Compute))
                .collect(),
        );
    }
    let fallback = if file_name.contains("cull") {
        "csCullMeshlets"
    } else {
        "csShadePbr"
    };
    (
        target,
        vec![(fallback.to_owned(), monorok_shader::ShaderStage::Compute)],
    )
}

/// Telemetry returned by [`HotReloadCoordinator::poll_and_apply`] (`BUD-006`, `BUD-007`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HotReloadStepReport {
    pub scripts_reloaded: u32,
    pub shaders_recompiled: u32,
    pub assets_flagged: u32,
    pub elapsed_micros: u64,
}

/// Watches a project directory and applies live `.luau` script, `.slang` shader, and `.mrk`
/// asset hot reloads while the engine is running (`BUD-006 <= 100 ms`, `BUD-007 <= 500 ms`).
#[derive(Debug)]
pub struct HotReloadCoordinator {
    watcher: DirectoryWatcher,
    clock: HardwareClock,
}

impl HotReloadCoordinator {
    #[must_use]
    pub fn watch(project_dir: impl Into<std::path::PathBuf>) -> Self {
        Self {
            watcher: DirectoryWatcher::watch(project_dir),
            clock: HardwareClock::new(),
        }
    }

    /// Polls pending filesystem events and applies live script reloads (`SCR-005`) and shader
    /// recompilations (`SHD-003`).
    pub fn poll_and_apply(
        &self,
        #[cfg(feature = "scripting")] mut luau_vm: Option<&mut monorok_script::LuauVm>,
        #[cfg(feature = "shaders")] mut slang: Option<&mut monorok_shader::SlangCompiler>,
        world: &mut World,
        input: &DeterministicInputFrame,
    ) -> HotReloadStepReport {
        let _ = (&world, input);
        let events = self.watcher.drain_events();
        if events.is_empty() {
            return HotReloadStepReport::default();
        }
        let start = self.clock.elapsed_nanos();
        let mut report = HotReloadStepReport::default();

        for ev in events {
            match ev.kind {
                WatchedFileKind::LuauScript =>
                {
                    #[cfg(feature = "scripting")]
                    if let Some(vm) = luau_vm.as_deref_mut() {
                        vm.set_host(script_host::MonorokScriptHost::new());
                        if let Ok(src) = std::fs::read_to_string(&ev.full_path) {
                            if vm
                                .load_or_reload(&ev.relative_path, &src, world, input)
                                .is_ok()
                            {
                                report.scripts_reloaded += 1;
                            }
                        }
                    }
                }
                WatchedFileKind::SlangShader =>
                {
                    #[cfg(feature = "shaders")]
                    if let Some(compiler) = slang.as_deref_mut() {
                        if compiler.is_available() && !ev.relative_path.ends_with("common.slang") {
                            let (target, entries) =
                                resolve_slang_entry_points(&ev.full_path, &ev.relative_path);
                            for (entry, stage) in entries {
                                if compiler
                                    .compile_file(
                                        &ev.full_path,
                                        ev.full_path.parent(),
                                        &entry,
                                        stage,
                                        target,
                                    )
                                    .is_ok()
                                {
                                    report.shaders_recompiled += 1;
                                }
                            }
                        }
                    }
                }
                WatchedFileKind::TextScene
                | WatchedFileKind::GlbMesh
                | WatchedFileKind::PngTexture
                | WatchedFileKind::WavAudio => {
                    report.assets_flagged += 1;
                }
                WatchedFileKind::Other => {}
            }
        }
        report.elapsed_micros = (self.clock.elapsed_nanos() - start) / 1_000;
        report
    }
}
