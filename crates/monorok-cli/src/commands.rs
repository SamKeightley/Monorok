//! Project scaffolding (`new`), incremental `.mrk` asset & Slang shader cooking (`cook`),
//! and `.mrkpak` packaging (`TOOL-001`, `TOOL-002`, `AST-009`).

use std::fs;
use std::path::{Path, PathBuf};

use monorok::prelude::*;
use monorok_assets::texture_cook::{cook_jpeg_to_mipmapped_bc7_mrk, cook_png_to_mipmapped_bc7_mrk};
use monorok_assets::{build_meshlets, pack_mrk_container, AssetKind, CookManifest, MrkPackBuilder};
use monorok_codecs::{
    decode_ogg_audio, decode_wav_any, extract_glb_mesh, pack_meshlet_set_binary, DecodedWav,
};
use monorok_scene::{deserialize_scene_from_mrks, serialize_scene_to_mrks};
use monorok_shader::{ShaderStage, ShaderTarget, SlangCompiler};

use crate::{write_checked, CliError};
// ============================================================================
// Project Scaffolder (`TOOL-002`: `monorok-cli new`)
// ============================================================================

/// Scaffolds a ready-to-run Monorok game template (`Cargo.toml`, `src/main.rs`, `scripts/main.luau`,
/// and `scenes/main.mrks`) (`TOOL-002`, `API-001`).
///
/// # Errors
/// Returns [`CliError`] if `project_name` is invalid or disk writes fail.
pub fn scaffold_project(root_dir: &Path, project_name: &str) -> Result<PathBuf, CliError> {
    let valid = !project_name.is_empty()
        && project_name
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_lowercase())
        && project_name
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-' || c == '_');
    if !valid {
        return Err(CliError::InvalidProjectName(project_name.to_string()));
    }

    let proj_dir = root_dir.join(project_name);
    let cargo_toml = format!(
        concat!(
            "[package]\nname = \"{}\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n",
            "[dependencies]\nmonorok = {{ path = \"../../crates/monorok\" }}\n"
        ),
        project_name
    );
    let main_rs = concat!(
        "#![forbid(unsafe_code)]\nuse monorok::prelude::*;\n\n",
        "struct StarterGame { hero: Entity }\n",
        "impl Game for StarterGame {\n",
        "    fn setup(ctx: &mut EngineContext) -> Self {\n",
        "        Self { hero: ctx.spawn_lit_mesh(Vec3::new(0.0, 1.0, -5.0), 1) }\n",
        "    }\n",
        "    fn fixed_update(&mut self, ctx: &mut EngineContext, dt: f32) {\n",
        "        ctx.translate(self.hero, Vec3::new(ctx.axis(ActionId(1)) * 5.0 * dt, 0.0, 0.0));\n",
        "    }\n",
        "}\n\n",
        "fn main() {\n",
        "    let summary = Engine::default().with_title(\"Monorok Starter\").run_headless::<StarterGame>(60);\n",
        "    println!(\"Simulated {} deterministic ticks (hash 0x{:016X})\", summary.fixed_ticks_run, summary.world_state_hash);\n",
        "}\n"
    );
    let main_luau = concat!(
        "-- Hot-reloadable Monorok Luau gameplay script\n",
        "function on_setup()\n",
        "    state.hero = world.spawn(vec3(0.0, 1.0, -5.0))\n",
        "end\n\n",
        "function on_fixed_update(dt: number)\n",
        "    local dx: number = input.axis(1) * 5.0 * dt\n",
        "    world.translate(state.hero, vec3(dx, 0.0, 0.0))\n",
        "end\n"
    );

    let mut starter_scene = Scene::new(SceneId(1), "MainLevel", "scenes/main.mrk");
    let _ = starter_scene.add_child_node(0, "HeroSpawn", Transform::from_xyz(0.0, 1.0, -5.0), None);
    let mrks = serialize_scene_to_mrks(&starter_scene);

    write_checked(&proj_dir.join("Cargo.toml"), cargo_toml.as_bytes())?;
    write_checked(&proj_dir.join("src/main.rs"), main_rs.as_bytes())?;
    write_checked(&proj_dir.join("scripts/main.luau"), main_luau.as_bytes())?;
    write_checked(&proj_dir.join("scenes/main.mrks"), mrks.as_bytes())?;
    Ok(proj_dir)
}

// ============================================================================
// Incremental Asset & Shader Cooker (`TOOL-001`, `AST-001`..`AST-006`)
// ============================================================================

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CookSummary {
    pub cooked_files: usize,
    pub skipped_up_to_date: usize,
}

/// Filename used inside `<output-dir>` to persist incremental [`CookManifest`] state (`AST-005`).
pub const COOK_MANIFEST_FILENAME: &str = ".mrk_cook_manifest";

/// Loads a previously persisted [`CookManifest`] from `out_dir`, returning an empty manifest if
/// none exists yet.
#[must_use]
pub fn load_cook_manifest(out_dir: &Path) -> CookManifest {
    let manifest_path = out_dir.join(COOK_MANIFEST_FILENAME);
    fs::read_to_string(manifest_path)
        .map(|text| CookManifest::from_manifest_text(&text))
        .unwrap_or_default()
}

/// Persists `manifest` into `out_dir` for incremental cooking across CLI runs (`AST-005`).
///
/// # Errors
/// Returns [`CliError::Io`] if writing the manifest file fails.
pub fn save_cook_manifest(out_dir: &Path, manifest: &CookManifest) -> Result<(), CliError> {
    let manifest_path = out_dir.join(COOK_MANIFEST_FILENAME);
    write_checked(&manifest_path, manifest.to_manifest_text().as_bytes())
}

fn asset_kind_suffix(ext: &str) -> Option<&'static str> {
    match ext {
        "wav" | "ogg" => Some("audio"),
        "mrks" => Some("scene"),
        "glb" => Some("mesh"),
        "png" | "jpg" | "jpeg" => Some("tex"),
        "slang" => Some("shader"),
        _ => None,
    }
}

/// Packs decoded audio with a 16-byte aligned metadata header (`sample_rate_hz`, `channels`,
/// `sample_count`) followed by interleaved `f32` PCM samples (`AST-002`, `AUD-001`).
#[must_use]
pub fn encode_audio_stream_bank_payload(audio: &DecodedWav) -> Vec<u8> {
    let mut out = Vec::with_capacity(16 + audio.samples.len() * 4);
    out.extend_from_slice(&audio.sample_rate_hz.to_le_bytes());
    out.extend_from_slice(&audio.channels.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(audio.samples.len() as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    for &s in &audio.samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

fn collect_files_recursive(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), CliError> {
    let entries = fs::read_dir(dir).map_err(|e| CliError::Io {
        path: dir.display().to_string(),
        detail: e.to_string(),
    })?;
    let mut children: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    children.sort();
    for path in children {
        if path.is_dir() {
            collect_files_recursive(&path, out)?;
        } else if path.is_file() {
            out.push(path);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn cook_single_asset(
    path: &Path,
    src_dir: &Path,
    ext: &str,
    key_path: &str,
    raw_bytes: &[u8],
    stable_id: StableId,
    compiler: Option<&mut SlangCompiler>,
) -> Result<Option<Vec<u8>>, CliError> {
    let map_err = |detail: String| CliError::CookFailed {
        path: path.display().to_string(),
        detail,
    };
    let file_name = path.file_name().unwrap_or_default().to_string_lossy();
    match ext {
        "wav" => {
            let wav = decode_wav_any(raw_bytes).map_err(|e| map_err(e.to_string()))?;
            let pcm_bytes = encode_audio_stream_bank_payload(&wav);
            Ok(Some(pack_mrk_container(
                AssetKind::AudioStreamBank,
                stable_id,
                &pcm_bytes,
            )))
        }
        "ogg" => {
            let ogg = decode_ogg_audio(raw_bytes).map_err(|e| map_err(e.to_string()))?;
            let pcm_bytes = encode_audio_stream_bank_payload(&ogg);
            Ok(Some(pack_mrk_container(
                AssetKind::AudioStreamBank,
                stable_id,
                &pcm_bytes,
            )))
        }
        "mrks" => {
            let text = String::from_utf8_lossy(raw_bytes);
            let scene = deserialize_scene_from_mrks(&text).map_err(|e| map_err(e.to_string()))?;
            let canonical = serialize_scene_to_mrks(&scene);
            Ok(Some(pack_mrk_container(
                AssetKind::SceneBinary,
                stable_id,
                canonical.as_bytes(),
            )))
        }
        "glb" => {
            let mesh = extract_glb_mesh(raw_bytes).map_err(|e| map_err(e.to_string()))?;
            let clusters = build_meshlets(&mesh.positions, &mesh.indices)
                .map_err(|e| map_err(e.to_string()))?;
            let payload = pack_meshlet_set_binary(&clusters);
            Ok(Some(pack_mrk_container(
                AssetKind::MeshletClusterSet,
                stable_id,
                &payload,
            )))
        }
        "png" => {
            let (mrk_blob, _mips) = cook_png_to_mipmapped_bc7_mrk(stable_id, raw_bytes)
                .map_err(|e| map_err(e.to_string()))?;
            Ok(Some(mrk_blob))
        }
        "jpg" | "jpeg" => {
            let (mrk_blob, _mips) = cook_jpeg_to_mipmapped_bc7_mrk(stable_id, raw_bytes)
                .map_err(|e| map_err(e.to_string()))?;
            Ok(Some(mrk_blob))
        }
        "slang" if file_name != "common.slang" => {
            let Some(compiler) = compiler.filter(|c| c.is_available()) else {
                return Ok(None);
            };
            let entry = if key_path.contains("cull") {
                "csCullMeshlets"
            } else if key_path.contains("hiz") {
                "csBuildHiZMip"
            } else if key_path.contains("motion") {
                "csResolveMotionVectors"
            } else if key_path.contains("dag") {
                "csSelectDagLod"
            } else if key_path.contains("restir") {
                "csRestirResample"
            } else if key_path.contains("svgf") {
                "csSvgfAtrousDenoise"
            } else if key_path.contains("fsr_post") {
                "csFsrAndPostProcess"
            } else if key_path.contains("fullscreen_rt") {
                "csSolariFullscreenRt"
            } else if key_path.contains("pbr_post_chain") {
                "csSolariPersistentPbrRt"
            } else if key_path.contains("gpu_skinning") {
                "csDualBufferSkinning"
            } else if key_path.contains("vfx_particles") {
                "csSimulateVfxParticles"
            } else if key_path.contains("ui_msdf") {
                "csCompositeUiAndMsdf"
            } else if key_path.contains("terrain_foliage") {
                "csEvaluateTerrainAndFoliage"
            } else if key_path.contains("rayquery") {
                "csSolariRayQuery"
            } else if key_path.contains("sky") {
                "csSkyAndTonemap"
            } else {
                "csShadePbr"
            };
            let include_dir = path.parent().unwrap_or(src_dir);
            let spv = compiler
                .compile_file(
                    path,
                    Some(include_dir),
                    entry,
                    ShaderStage::Compute,
                    ShaderTarget::Spirv1_5,
                )
                .map_err(|e| map_err(e.to_string()))?;
            Ok(Some(pack_mrk_container(
                AssetKind::CompiledShaderBlob,
                stable_id,
                &spv.bytecode,
            )))
        }
        _ => Ok(None),
    }
}

struct PendingCookJob {
    path: PathBuf,
    ext: String,
    key_path: String,
    dst: PathBuf,
    raw_bytes: Vec<u8>,
    stable_id: StableId,
}

/// Recursively and incrementally cooks `.wav`, `.ogg`, `.mrks`, `.glb`, `.png`, `.jpg`/`.jpeg`,
/// and `.slang` assets in `src_dir` into disambiguated `{stem}_{kind}.mrk` binary containers
/// inside `out_dir` in parallel across [`monorok_core::JobPool`], preserving deterministic sorted
/// [`CookManifest`] order (`TOOL-001`, `AST-002`, `AST-005`, `DET-004`).
///
/// # Errors
/// Returns [`CliError`] on IO or source-asset format errors.
pub fn cook_directory(
    src_dir: &Path,
    out_dir: &Path,
    manifest: &mut CookManifest,
) -> Result<CookSummary, CliError> {
    let mut files = Vec::new();
    collect_files_recursive(src_dir, &mut files)?;

    let mut summary = CookSummary::default();
    let mut pending: Vec<PendingCookJob> = Vec::new();
    let mut has_slang = false;

    for path in files {
        let Some(ext_raw) = path.extension().and_then(|s| s.to_str()) else {
            continue;
        };
        let ext = ext_raw.to_ascii_lowercase();
        let Some(kind_tag) = asset_kind_suffix(&ext) else {
            continue;
        };
        let rel = path.strip_prefix(src_dir).unwrap_or(&path);
        let key_path = rel.to_string_lossy().replace('\\', "/");
        let stem = path.file_stem().unwrap_or_default().to_string_lossy();
        let dst = match rel.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => {
                out_dir.join(parent).join(format!("{stem}_{kind_tag}.mrk"))
            }
            _ => out_dir.join(format!("{stem}_{kind_tag}.mrk")),
        };

        let raw_bytes = fs::read(&path).map_err(|e| CliError::Io {
            path: path.display().to_string(),
            detail: e.to_string(),
        })?;

        if dst.is_file() && !manifest.needs_recook(&key_path, &raw_bytes, 1) {
            summary.skipped_up_to_date += 1;
            continue;
        }

        if ext == "slang" {
            has_slang = true;
        }
        let stable_id = StableId::from_path(&key_path);
        pending.push(PendingCookJob {
            path,
            ext,
            key_path,
            dst,
            raw_bytes,
            stable_id,
        });
    }

    if pending.is_empty() {
        return Ok(summary);
    }

    let base_compiler = if has_slang {
        Some(SlangCompiler::discover())
    } else {
        None
    };

    let pool = monorok_core::JobPool::default();
    let cooked_results = pool.parallel_map_deterministic(&pending, 1, |_idx, job| {
        let mut local_compiler = if job.ext == "slang" {
            base_compiler.clone()
        } else {
            None
        };
        cook_single_asset(
            &job.path,
            src_dir,
            &job.ext,
            &job.key_path,
            &job.raw_bytes,
            job.stable_id,
            local_compiler.as_mut(),
        )
    });

    for (job, res) in pending.into_iter().zip(cooked_results) {
        if let Some(mrk_blob) = res? {
            write_checked(&job.dst, &mrk_blob)?;
            manifest.record_cooked(job.key_path, &job.raw_bytes, 1);
            summary.cooked_files += 1;
        }
    }
    Ok(summary)
}

/// Bundles all cooked `.mrk` assets in `cooked_dir` (recursively) into an LZ4-compressed
/// `.mrkpak` archive (`TOOL-002`, `AST-009`).
///
/// # Errors
/// Returns [`CliError`] if directory reading or output writing fails.
pub fn package_cooked_directory(
    cooked_dir: &Path,
    out_pack_file: &Path,
) -> Result<usize, CliError> {
    let mut files = Vec::new();
    collect_files_recursive(cooked_dir, &mut files)?;
    let mut builder = MrkPackBuilder::new();
    let mut count = 0usize;
    for p in files {
        if p.extension().and_then(|s| s.to_str()) == Some("mrk") {
            let bytes = fs::read(&p).map_err(|e| CliError::Io {
                path: p.display().to_string(),
                detail: e.to_string(),
            })?;
            let rel = p
                .strip_prefix(cooked_dir)
                .unwrap_or(&p)
                .to_string_lossy()
                .replace('\\', "/");
            builder.add_asset(StableId::from_path(&rel), bytes, true);
            count += 1;
        }
    }
    let archive_bytes = builder.build();
    write_checked(out_pack_file, &archive_bytes)?;
    Ok(count)
}
