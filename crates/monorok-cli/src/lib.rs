#![forbid(unsafe_code)]
//! `monorok-cli`: Command-line project scaffolder (`new`), incremental `.mrk` asset & Slang
//! shader cooker (`cook`), API schema binding generator (`verify-schemas`), and `SPEC.md` §2.2
//! performance budget benchmark suite (`bench`) (`TOOL-001`, `TOOL-002`, `BUD-005`, `BUD-008`, `SCR-010`).

pub mod migrate_bevy;
pub mod studio_ctl;

pub use migrate_bevy::{
    scan_bevy_project_directory, BevyMigrationReport, MappedConstruct, MigrationDomain,
};
pub use studio_ctl::run_studio_ctl;

use std::error::Error;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use monorok::prelude::*;
use monorok_assets::texture_cook::{cook_jpeg_to_mipmapped_bc7_mrk, cook_png_to_mipmapped_bc7_mrk};
use monorok_assets::{build_meshlets, pack_mrk_container, AssetKind, CookManifest, MrkPackBuilder};
use monorok_codecs::{
    decode_ogg_audio, decode_wav_any, extract_glb_mesh, pack_meshlet_set_binary, DecodedWav,
};
use monorok_input::{
    ActionId, ActionKind, ActionMap, InputSource, KeyCode, MouseButton, RawInputState,
};
use monorok_platform::{
    AudioStreamConfig, HardwareClock, SpscSampleRing, WasapiAudioStream, Win32Window, WindowConfig,
};
use monorok_render::{
    composite_3d_gizmo_axes_rgba8, composite_ui_overlays_rgba8, render_world_rgba8_frame,
    FrameGraph, PassResourceAccess, PresenterViewDesc, RenderPassNode, RenderTier, UiOverlayQuad,
};
use monorok_rhi::{GraphicsDevice, HardwareQueue, ResourceState, SurfaceDesc, TextureDesc};
use monorok_rhi_vk::{GpuFullscreenRtView, GpuRtInstanceDesc, Vulkan13Device};
use monorok_scene::{deserialize_scene_from_mrks, serialize_scene_to_mrks};
use monorok_script::{EngineApiSchema, LuauValue, LuauVm, SandboxPolicy};
use monorok_shader::{ShaderStage, ShaderTarget, SlangCompiler};
use monorok_studio::StudioEditor;
use monorok_ui::{
    build_default_msdf_atlas, build_ui_gpu_batches, encode_msdf_glyphs_bytes,
    encode_ui_quads_bytes, AccessRole, GpuUiPassUniforms,
};

/// Actionable CLI error (`GEN-010`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CliError {
    InvalidProjectName(String),
    Io { path: String, detail: String },
    CookFailed { path: String, detail: String },
}

impl fmt::Display for CliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidProjectName(name) => write!(
                f,
                "invalid project name '{name}': use lowercase ASCII letters, digits, hyphens, or underscores starting with a letter"
            ),
            Self::Io { path, detail } => write!(f, "filesystem error at '{path}': {detail}"),
            Self::CookFailed { path, detail } => {
                write!(f, "failed to cook asset '{path}': {detail}")
            }
        }
    }
}

impl Error for CliError {}

fn write_checked(path: &Path, contents: &[u8]) -> Result<(), CliError> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| CliError::Io {
            path: parent.display().to_string(),
            detail: e.to_string(),
        })?;
    }
    fs::write(path, contents).map_err(|e| CliError::Io {
        path: path.display().to_string(),
        detail: e.to_string(),
    })
}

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

// ============================================================================
// Schema Binding & Reference Docs Sync (`SCR-002`, `SCR-009`)
// ============================================================================

fn canonical_schema_outputs(repo_root: &Path) -> [(PathBuf, String); 4] {
    let schema = EngineApiSchema::canonical();
    [
        (
            repo_root.join("api/monorok.d.luau"),
            schema.generate_luau_typedefs(),
        ),
        (
            repo_root.join("api/monorok_bindings.cs"),
            schema.generate_csharp_bindings(),
        ),
        (
            repo_root.join("api/monorok.wit"),
            schema.generate_wit_interface(),
        ),
        (
            repo_root.join("docs/SCRIPT_API.md"),
            schema.generate_markdown_docs(),
        ),
    ]
}

/// Generates `api/monorok.d.luau`, `api/monorok_bindings.cs`, `api/monorok.wit`, and
/// `docs/SCRIPT_API.md` from [`EngineApiSchema::canonical`] (`SCR-002`, `SCR-009`, `SCR-012`, `SCR-013`).
///
/// # Errors
/// Returns [`CliError::Io`] if writing any generated file fails.
pub fn generate_schema_bindings(repo_root: &Path) -> Result<(PathBuf, PathBuf), CliError> {
    let outputs = canonical_schema_outputs(repo_root);
    for (path, content) in &outputs {
        write_checked(path, content.as_bytes())?;
    }
    Ok((outputs[0].0.clone(), outputs[3].0.clone()))
}

/// Checks whether generated schema bindings and reference docs under `repo_root` are byte-identical
/// to [`EngineApiSchema::canonical`], returning any missing or drifted file paths without writing.
///
/// # Errors
/// Returns [`CliError::Io`] only on unexpected filesystem read failures other than `NotFound`.
pub fn check_schema_bindings(repo_root: &Path) -> Result<Vec<PathBuf>, CliError> {
    let outputs = canonical_schema_outputs(repo_root);
    let mut drifted = Vec::new();
    for (path, expected) in outputs {
        match fs::read(&path) {
            Ok(actual) if actual == expected.as_bytes() => {}
            Ok(_) => drifted.push(path),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => drifted.push(path),
            Err(err) => {
                return Err(CliError::Io {
                    path: path.display().to_string(),
                    detail: err.to_string(),
                });
            }
        }
    }
    Ok(drifted)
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

/// Runs two independent deterministic simulation sessions and verifies bit-exact FNV-64 parity (`TOOL-002`, `DET-003`).
#[must_use]
pub fn verify_deterministic_replay(ticks: u64) -> (bool, u64) {
    struct ReplayProbeGame {
        e: Entity,
    }
    impl Game for ReplayProbeGame {
        fn setup(ctx: &mut EngineContext) -> Self {
            Self {
                e: ctx.spawn_lit_mesh(Vec3::new(0.0, 2.0, -4.0), 1),
            }
        }
        fn fixed_update(&mut self, ctx: &mut EngineContext, dt: f32) {
            ctx.translate(self.e, Vec3::new(1.5 * dt, 0.0, -0.5 * dt));
        }
    }
    let a = Engine::default().run_headless::<ReplayProbeGame>(ticks);
    let b = Engine::default().run_headless::<ReplayProbeGame>(ticks);
    (a == b, a.world_state_hash)
}

fn populate_studio_scene_and_world(scene_path: Option<&Path>) -> Result<(Scene, World), CliError> {
    let mut world = World::new();
    let mut scene = if let Some(p) = scene_path {
        let raw = fs::read_to_string(p).map_err(|e| CliError::Io {
            path: p.display().to_string(),
            detail: e.to_string(),
        })?;
        deserialize_scene_from_mrks(&raw).map_err(|e| CliError::CookFailed {
            path: p.display().to_string(),
            detail: e.to_string(),
        })?
    } else {
        let mut s = Scene::new(SceneId(1), "StudioShowcase", "scenes/studio.mrk");
        let _ = s.add_child_node(0, "CitadelKeep", Transform::from_xyz(0.0, 1.2, 0.0), None);
        let _ = s.add_child_node(
            0,
            "WestObsidianPillar",
            Transform::from_xyz(-2.8, 1.0, -1.5),
            None,
        );
        let _ = s.add_child_node(
            0,
            "EastSolarBrazier",
            Transform::from_xyz(2.8, 0.9, -1.2),
            None,
        );
        s
    };

    for idx in 1..scene.nodes().len() {
        let tr = scene.nodes()[idx].world_transform;
        let e = world.spawn();
        world.transforms.insert(e, tr);
        world.renderables.insert(
            e,
            Renderable {
                meshlet_asset_id: idx as u32,
                material_slot: idx as u32,
                cast_shadows: true,
                visible: true,
                culled: false,
            },
        );
    }
    scene.propagate_transforms(Some(&mut world));
    Ok((scene, world))
}

/// Launches the interactive Monorok Studio visual scene editor, outliner, reflection inspector,
/// and instant Play-in-Editor (`PIE`) desktop window (`TOOL-003`..`TOOL-005`).
///
/// # Errors
/// Returns [`CliError`] if `scene_path` fails to parse or OS window creation fails.
#[allow(clippy::too_many_lines)]
pub fn run_studio_window(
    scene_path: Option<&Path>,
    visible: bool,
    max_frames: Option<u64>,
) -> Result<u64, CliError> {
    let (mut scene, mut world) = populate_studio_scene_and_world(scene_path)?;
    let mut studio = StudioEditor::new();
    let pivot = Vec3::new(0.0, 1.0, -0.5);
    studio.camera.orbit_around(pivot, 8.5, 0.0, 0.0);
    studio.selected_node = (scene.nodes().len() > 1).then_some(1);

    let win_cfg = WindowConfig {
        title: "Monorok Studio v1.0 — Visual Scene Editor & PIE".to_string(),
        width: 1280,
        height: 720,
        borderless_fullscreen: false,
        dpi_scale_percent: 100,
        hdr_scrgb: false,
    };
    let mut window = Win32Window::create(&win_cfg, visible).map_err(|detail| CliError::Io {
        path: "Win32Window".to_string(),
        detail,
    })?;
    let ring = std::sync::Arc::new(SpscSampleRing::with_power_of_two_capacity(4096));
    let _audio = WasapiAudioStream::start(AudioStreamConfig::default(), ring, !visible);

    let mut gpu = Vulkan13Device::new_hardware_or_headless(false);
    let (cw, ch) = window.client_size();
    let _ = gpu.attach_surface(&SurfaceDesc {
        hinstance: window.hinstance(),
        hwnd: window.hwnd(),
        width: cw,
        height: ch,
        vsync: true,
        hdr_scrgb: false,
    });

    let profiler = monorok_core::Profiler::default();
    let fg_report = FrameGraph::build_tiered_pipeline(&mut gpu, RenderTier::HighEnd, 1280, 720, 64)
        .ok()
        .map(|(fg, _)| fg.compile_with_report().1);
    let shaders_dir = monorok_shader::builtin_shaders_dir();
    let rt_spirv = if gpu.capabilities().hardware_ray_tracing {
        let mut sc = SlangCompiler::discover();
        let sh = shaders_dir.join("solari_fullscreen_rt.slang");
        if sc.is_available() && sh.is_file() {
            sc.compile_file(
                &sh,
                Some(&shaders_dir),
                "csSolariFullscreenRt",
                ShaderStage::Compute,
                ShaderTarget::Spirv1_5,
            )
            .ok()
            .map(|c| c.bytecode)
        } else {
            None
        }
    } else {
        None
    };
    let ui_msdf_spirv = if gpu.is_hardware_backed() {
        let mut sc = SlangCompiler::discover();
        let sh = shaders_dir.join("ui_msdf_composite.slang");
        if sc.is_available() && sh.is_file() {
            sc.compile_file(
                &sh,
                Some(&shaders_dir),
                "csCompositeUiAndMsdf",
                ShaderStage::Compute,
                ShaderTarget::Spirv1_5,
            )
            .ok()
            .map(|c| c.bytecode)
        } else {
            None
        }
    } else {
        None
    };
    let msdf_atlas = build_default_msdf_atlas(24, 4.0);
    let msdf_atlas_rgba = msdf_atlas.to_rgba8_bytes();

    let mut actions = ActionMap::new();
    actions.register_action(ActionId(1), "OrbitYaw", ActionKind::Axis, 0.1);
    actions.bind(ActionId(1), InputSource::Key(KeyCode::KeyD), 1.0);
    actions.bind(ActionId(1), InputSource::Key(KeyCode::KeyA), -1.0);
    actions.register_action(ActionId(2), "TogglePie", ActionKind::Digital, 0.1);
    actions.bind(ActionId(2), InputSource::Key(KeyCode::Space), 1.0);
    actions.register_action(ActionId(3), "CycleGizmo", ActionKind::Digital, 0.1);
    actions.bind(ActionId(3), InputSource::Key(KeyCode::KeyQ), 1.0);
    actions.register_action(ActionId(4), "GizmoNudge", ActionKind::Axis, 0.1);
    actions.bind(ActionId(4), InputSource::Key(KeyCode::KeyE), 1.0);
    actions.bind(ActionId(4), InputSource::Key(KeyCode::KeyF), -1.0);
    let mut raw_input = RawInputState::new();
    let mut was_left_down = false;
    let mut frames = 0u64;

    while window.pump_messages(&mut raw_input) {
        if max_frames.is_some_and(|limit| frames >= limit) {
            break;
        }
        let (cur_cw, cur_ch) = window.client_size();
        let (fb_w, fb_h) = if visible && max_frames.is_none() {
            (cur_cw.clamp(640, 960), cur_ch.clamp(360, 540))
        } else {
            (480, 270)
        };
        let ui_pre = studio.build_dock_ui(
            &scene,
            &profiler,
            fg_report.as_ref(),
            fb_w as f32,
            fb_h as f32,
            1.0,
        );
        let left_now = raw_input.mouse_buttons_down.contains(&MouseButton::Left);
        let left_just = left_now && !was_left_down;
        was_left_down = left_now;
        let _ = studio.handle_pointer_frame(
            &ui_pre,
            &mut scene,
            Some(&mut world),
            raw_input.cursor_uv.0 * (fb_w as f32),
            raw_input.cursor_uv.1 * (fb_h as f32),
            fb_w as f32,
            fb_h as f32,
            left_just,
            left_now,
            raw_input.mouse_delta.0,
        );

        let inp = actions.sample_frame_stateful(&raw_input, frames);
        let yaw_input = inp.axis_f32(ActionId(1));
        if yaw_input.abs() > 0.01 {
            studio
                .camera
                .orbit_around(pivot, 8.5, yaw_input * 0.03, 0.0);
        }
        if inp.just_pressed(ActionId(2)) {
            if studio.is_playing_in_editor() {
                let _ = studio.stop_play_in_editor(&mut scene, &mut world);
            } else {
                let _ = studio.enter_play_in_editor(&scene, &world);
            }
        }
        if inp.just_pressed(ActionId(3)) {
            let _ = studio.cycle_gizmo_mode();
        }
        let gizmo_delta = inp.axis_f32(ActionId(4));
        if gizmo_delta.abs() > 0.01 && !studio.is_playing_in_editor() {
            let _ = studio.apply_gizmo_delta(&mut scene, Some(&mut world), gizmo_delta * 0.05);
        }
        if raw_input.keys_down.contains(&KeyCode::ControlLeft)
            && raw_input.keys_down.contains(&KeyCode::KeyS)
        {
            if let Some(save_p) = scene_path {
                let _ = studio.save_scene_to_mrks_file(&scene, save_p);
            }
        }

        let ui = studio.build_dock_ui(
            &scene,
            &profiler,
            fg_report.as_ref(),
            fb_w as f32,
            fb_h as f32,
            1.0,
        );
        let overlays: Vec<UiOverlayQuad> = ui
            .export_accessibility_tree()
            .into_iter()
            .filter(|n| {
                n.id.0 != 0
                    && !n.label.starts_with("Viewport3D")
                    && !n.label.starts_with("StudioMainWorkspace")
            })
            .map(|n| UiOverlayQuad {
                x: n.bounds.x.max(0.0) as u32,
                y: n.bounds.y.max(0.0) as u32,
                width: n.bounds.width.max(1.0) as u32,
                height: n.bounds.height.max(1.0) as u32,
                fill_rgba: if n.role == AccessRole::Button {
                    [34, 52, 78, 225]
                } else {
                    [16, 20, 28, 205]
                },
                border_rgba: [72, 118, 178, 255],
                label: n.label,
            })
            .collect();

        let selected_ent = studio
            .selected_node
            .and_then(|nid| scene.nodes().get(nid as usize))
            .and_then(|n| n.entity);
        let view = PresenterViewDesc {
            width: fb_w,
            height: fb_h,
            camera_eye: studio.camera.eye,
            camera_target: pivot,
            sun_direction: Vec3::new(-0.45, -0.78, -0.42).normalize_or_zero(),
            selected_entity: selected_ent,
        };
        let mut rgba = None;
        #[cfg(target_os = "windows")]
        if let Some(spv) = rt_spirv.as_deref() {
            let fwd = (view.camera_target - view.camera_eye).normalize_or_zero();
            let right = fwd.cross(Vec3::Y).normalize_or_zero();
            let up = right.cross(fwd).normalize_or_zero();
            let to_sun = (-view.sun_direction).normalize_or_zero();
            let gpu_view = GpuFullscreenRtView {
                width: fb_w,
                height: fb_h,
                selected_custom_index: studio.selected_node.unwrap_or(0),
                fov_tan_half: (60.0_f32.to_radians() * 0.5).tan(),
                camera_eye: [view.camera_eye.x, view.camera_eye.y, view.camera_eye.z],
                aspect: (fb_w as f32) / (fb_h as f32),
                camera_forward: [fwd.x, fwd.y, fwd.z],
                pad0: 0.0,
                camera_right: [right.x, right.y, right.z],
                pad1: 0.0,
                camera_up: [up.x, up.y, up.z],
                pad2: 0.0,
                to_sun: [to_sun.x, to_sun.y, to_sun.z],
                pad3: 0.0,
            };
            let mut insts = Vec::new();
            for (e, r) in world.renderables.iter() {
                if r.visible && !r.culled {
                    if let Some(tr) = world.transforms.get(e) {
                        let m = tr.to_matrix();
                        insts.push(GpuRtInstanceDesc {
                            transform_3x4: [
                                [m.cols[0][0], m.cols[1][0], m.cols[2][0], m.cols[3][0]],
                                [m.cols[0][1], m.cols[1][1], m.cols[2][1], m.cols[3][1]],
                                [m.cols[0][2], m.cols[1][2], m.cols[2][2], m.cols[3][2]],
                            ],
                            custom_index: r.material_slot.max(1),
                        });
                    }
                }
            }
            if let Ok(mut hw_px) =
                gpu.render_hardware_rt_frame(spv, "csSolariFullscreenRt", &gpu_view, &insts)
            {
                if let Some(sel) = selected_ent {
                    if let Some(tr) = world.transforms.get(sel) {
                        composite_3d_gizmo_axes_rgba8(&mut hw_px, &view, tr.position, 1.35);
                    }
                }
                let mut gpu_ui_ok = false;
                if let Some(ui_spv) = ui_msdf_spirv.as_deref() {
                    let (quads, glyphs) = build_ui_gpu_batches(&ui, &msdf_atlas, None);
                    let uni = GpuUiPassUniforms {
                        width: fb_w,
                        height: fb_h,
                        quad_count: quads.len() as u32,
                        glyph_count: glyphs.len() as u32,
                    };
                    gpu_ui_ok = gpu
                        .execute_gpu_ui_msdf_pass(
                            ui_spv,
                            "csCompositeUiAndMsdf",
                            fb_w,
                            fb_h,
                            msdf_atlas.width,
                            msdf_atlas.height,
                            &msdf_atlas_rgba,
                            &uni.to_le_bytes(),
                            &encode_ui_quads_bytes(&quads),
                            &encode_msdf_glyphs_bytes(&glyphs),
                            &mut hw_px,
                        )
                        .is_ok();
                }
                if !gpu_ui_ok {
                    composite_ui_overlays_rgba8(&mut hw_px, fb_w, fb_h, &overlays);
                }
                rgba = Some(hw_px);
            }
        }
        let final_rgba = rgba.unwrap_or_else(|| render_world_rgba8_frame(&world, &view, &overlays));
        let _ = gpu.present_rgba8_frame(fb_w, fb_h, &final_rgba);
        frames += 1;
    }

    if studio.is_playing_in_editor() {
        let _ = studio.stop_play_in_editor(&mut scene, &mut world);
    }
    Ok(frames)
}

// ============================================================================
// Performance Budget Benchmark Suite (`BUD-005`, `BUD-008`, `SCR-010`)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BudgetBenchmarkReport {
    /// Empty-scene main-thread CPU time per frame in microseconds (`BUD-005` target: `<= 500.0` us).
    pub empty_frame_us: f64,
    /// 100-pass `FrameGraph::compile_with_report` CPU time in microseconds (`BUD-008` target: `<= 100.0` us in release).
    pub frame_graph_100_passes_us: f64,
    /// Single Luau `on_fixed_update` call + ECS translation in microseconds (`SCR-010`).
    pub luau_tick_call_us: f64,
    /// 100-body 6-DOF `PhysicsWorld` step (incremental fat-AABB BVH + flat-slice island solver) in microseconds (`PHY-002`).
    pub physics_100_bodies_step_us: f64,
    /// 1,000 `PhysicsWorld` BVH-accelerated oriented raycasts in microseconds (`PHY-006`).
    pub bvh_1000_raycasts_us: f64,
    /// 64-agent zero-alloc ORCA crowd avoidance step + generation-stamped `NavMesh::find_path_into` query (`AI-001`).
    pub ai_nav_and_orca_64_us: f64,
}

struct EmptyBenchGame;
impl Game for EmptyBenchGame {
    fn setup(_ctx: &mut EngineContext) -> Self {
        Self
    }
}

/// Measures real hardware microsecond baselines for `BUD-005`, `BUD-008`, and `SCR-010`.
///
/// # Panics
/// Panics only if internal mock texture creation or static benchmark Luau source fails.
#[must_use]
pub fn run_budget_benchmarks() -> BudgetBenchmarkReport {
    let clock = HardwareClock::new();

    // 1. BUD-005: Empty scene main-thread frame time (average over 200 frames).
    let engine = Engine::default();
    let t0 = clock.elapsed_nanos();
    let _ = engine.run_headless::<EmptyBenchGame>(200);
    let empty_frame_us = ((clock.elapsed_nanos() - t0) as f64 / 200.0) / 1_000.0;

    // 2. BUD-008: 100-pass FrameGraph build & compile (average over 50 iterations).
    let mut gpu = Vulkan13Device::default();
    let mut fg = FrameGraph::new();
    let swap = gpu
        .create_texture(&TextureDesc {
            label: "Swap",
            width: 1920,
            height: 1080,
            mips: 1,
        })
        .expect("valid texture");
    fg.import_texture(swap, ResourceState::Present, true);

    let mut prev_tex = swap;
    for idx in 0..99 {
        let next_tex = gpu
            .create_texture(&TextureDesc {
                label: "ChainTransient",
                width: 1920,
                height: 1080,
                mips: 1,
            })
            .expect("valid texture");
        fg.register_transient(next_tex, 4 * 1024 * 1024);
        fg.add_pass(RenderPassNode {
            name: "ChainPass",
            queue: if idx % 4 == 0 {
                HardwareQueue::AsyncCompute
            } else {
                HardwareQueue::Graphics
            },
            has_side_effects: false,
            accesses: vec![
                PassResourceAccess::read(prev_tex, ResourceState::ShaderResource),
                PassResourceAccess::write(next_tex, ResourceState::UnorderedAccess),
            ],
            meshlet_groups: 0,
            compute_groups: (16, 16, 1),
            trace_rays: None,
        });
        prev_tex = next_tex;
    }
    fg.add_pass(RenderPassNode {
        name: "FinalPresent",
        queue: HardwareQueue::Graphics,
        has_side_effects: true,
        accesses: vec![
            PassResourceAccess::read(prev_tex, ResourceState::ShaderResource),
            PassResourceAccess::write(swap, ResourceState::Present),
        ],
        meshlet_groups: 0,
        compute_groups: (16, 16, 1),
        trace_rays: None,
    });

    let fg_start = clock.elapsed_nanos();
    for _ in 0..50 {
        let _ = std::hint::black_box(fg.compile_with_report());
    }
    let frame_graph_100_passes_us = ((clock.elapsed_nanos() - fg_start) as f64 / 50.0) / 1_000.0;

    // 3. SCR-010: Luau script boundary + VM dispatch benchmark (average over 500 ticks).
    let mut world = World::new();
    let mut map = ActionMap::new();
    map.register_action(ActionId(1), "MoveX", ActionKind::Axis, 0.1);
    map.bind(ActionId(1), InputSource::Key(KeyCode::KeyD), 1.0);
    let raw = RawInputState::new();
    let input = map.sample_frame(&raw, 0);

    let mut vm = LuauVm::new(SandboxPolicy::default());
    vm.load_or_reload(
        "bench.luau",
        concat!(
            "function on_setup() state.e = world.spawn(vec3(0.0, 0.0, 0.0)) end\n",
            "function on_tick(dt: number) world.translate(state.e, vec3(dt, 0.0, 0.0)) end"
        ),
        &mut world,
        &input,
    )
    .expect("valid bench script");
    vm.call("on_setup", &[], &mut world, &input)
        .expect("setup succeeds");

    let scr_start = clock.elapsed_nanos();
    for _ in 0..500 {
        let _ = vm.call("on_tick", &[LuauValue::Number(0.016)], &mut world, &input);
    }
    let luau_tick_call_us = ((clock.elapsed_nanos() - scr_start) as f64 / 500.0) / 1_000.0;

    let (physics_100_bodies_step_us, bvh_1000_raycasts_us) = bench_physics_and_raycasts(&clock);
    let ai_nav_and_orca_64_us = bench_ai_nav_and_orca(&clock);

    BudgetBenchmarkReport {
        empty_frame_us,
        frame_graph_100_passes_us,
        luau_tick_call_us,
        physics_100_bodies_step_us,
        bvh_1000_raycasts_us,
        ai_nav_and_orca_64_us,
    }
}

/// Hardware GPU benchmark telemetry for `monorok-cli bench --gpu` (`GPU-001`..`GPU-011`, `PROF-002`).
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GpuBenchmarkReport {
    pub adapter_name: String,
    pub hardware_available: bool,
    pub hardware_ray_tracing: bool,
    pub dedicated_async_compute_queue: bool,
    pub dedicated_transfer_queue: bool,
    pub primary_rt_gi_ms: f32,
    pub svgf_post_ms: f32,
    pub ui_composite_ms: f32,
    pub total_gpu_ms: f32,
    pub cpu_submit_us: f64,
    pub modern_raster_gpu_ms: f32,
    pub modern_cpu_submit_us: f64,
}

/// Executes deterministic multi-light (`32` clustered punctual lights + opaque/metallic/glass
/// geometry) hardware GPU benchmarks across both `renderer` (Hardware RT + Clustered Lights + `ReSTIR` GI
/// + SVGF) and `Modern` (`Visibility64` + `Hi-Z` + GGX PBR) tiers (`PROF-002`).
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn run_gpu_benchmarks() -> GpuBenchmarkReport {
    let mut vk_gpu = Vulkan13Device::new_hardware_or_headless(false);
    let adapter_name = vk_gpu.adapter_name().to_string();
    if !vk_gpu.is_hardware_backed() {
        return GpuBenchmarkReport {
            adapter_name,
            ..GpuBenchmarkReport::default()
        };
    }

    let caps = vk_gpu.capabilities();
    let dedicated_async_compute_queue = vk_gpu.has_dedicated_async_compute_queue();
    let dedicated_transfer_queue = vk_gpu.has_dedicated_transfer_queue();

    #[cfg(any(target_os = "windows", target_os = "linux"))]
    {
        let clock = HardwareClock::new();
        let mut store = monorok_scene::EngineAssetStore::default();
        let cube_mesh = store.register_mesh(monorok_scene::RuntimeMeshAsset::unit_cube());
        let matte_mat = store.register_material(monorok_scene::RuntimeMaterialDesc {
            base_color: [0.76, 0.74, 0.70, 1.0],
            roughness: 0.62,
            ..monorok_scene::RuntimeMaterialDesc::default()
        });
        let metal_mat = store.register_material(monorok_scene::RuntimeMaterialDesc {
            base_color: [0.92, 0.78, 0.42, 1.0],
            metallic: 0.94,
            roughness: 0.14,
            ..monorok_scene::RuntimeMaterialDesc::default()
        });
        let glass_mat = store.register_material(monorok_scene::RuntimeMaterialDesc {
            base_color: [0.85, 0.95, 1.0, 0.22],
            roughness: 0.04,
            ior: 1.52,
            spectral_dispersion: 0.35,
            ..monorok_scene::RuntimeMaterialDesc::default()
        });

        let mut world = World::new();

        let floor_ent = world.spawn();
        world.transforms.insert(
            floor_ent,
            Transform {
                position: Vec3::new(0.0, -0.5, -4.0),
                rotation: Quat::IDENTITY,
                scale: Vec3::new(28.0, 1.0, 28.0),
            },
        );
        world.renderables.insert(
            floor_ent,
            Renderable {
                meshlet_asset_id: cube_mesh,
                material_slot: matte_mat,
                cast_shadows: true,
                visible: true,
                culled: false,
            },
        );

        for i in 0..36u32 {
            let e = world.spawn();
            let gx = ((i % 6) as f32 - 2.5) * 2.4;
            let gz = -((i / 6) as f32) * 2.6 - 1.5;
            let mat = match i % 5 {
                0 => glass_mat,
                1 | 2 => metal_mat,
                _ => matte_mat,
            };
            world.transforms.insert(
                e,
                Transform {
                    position: Vec3::new(gx, 0.65, gz),
                    rotation: Quat::IDENTITY,
                    scale: Vec3::splat(0.9),
                },
            );
            world.renderables.insert(
                e,
                Renderable {
                    meshlet_asset_id: cube_mesh,
                    material_slot: mat,
                    cast_shadows: true,
                    visible: true,
                    culled: false,
                },
            );
        }

        for li in 0..32u32 {
            let le = world.spawn();
            let lx = ((li % 8) as f32 - 3.5) * 2.8;
            let lz = -((li / 8) as f32) * 3.8 - 1.0;
            let hue = (li as f32) * 0.19;
            world
                .transforms
                .insert(le, Transform::from_xyz(lx, 2.4, lz));
            world.point_lights.insert(
                le,
                monorok_ecs::PointLight {
                    color: Vec3::new(
                        0.55 + 0.45 * hue.cos().abs(),
                        0.55 + 0.45 * (hue + 1.1).sin().abs(),
                        0.60 + 0.40 * (hue * 0.7).cos().abs(),
                    ),
                    intensity_lumens: 18.0,
                    range_m: 7.5,
                    source_radius_m: 0.08,
                    cast_shadows: true,
                },
            );
        }

        let env = monorok_scene::SceneEnvironment::default();
        let mut cache = monorok_render::WindowedPersistentGpuCache::initialize(&vk_gpu);

        let mut gpu_timings = monorok_core::GpuFrameTimings::default();
        let mut cpu_submit_us = 0.0;
        if caps.hardware_ray_tracing {
            store.set_force_modern_raster_tier(false);
            for f in 0..4u32 {
                let _ = cache.render_frame(
                    &mut vk_gpu,
                    &mut store,
                    &world,
                    &env,
                    None,
                    None,
                    None,
                    1.0,
                    960,
                    540,
                    (f as f32) * (1.0 / 60.0),
                    false,
                    false,
                );
            }
            let submit_started = clock.elapsed_nanos();
            let iters = 8u32;
            for f in 0..iters {
                let _ = cache.render_frame(
                    &mut vk_gpu,
                    &mut store,
                    &world,
                    &env,
                    None,
                    None,
                    None,
                    1.0,
                    960,
                    540,
                    ((4 + f) as f32) * (1.0 / 60.0),
                    false,
                    false,
                );
            }
            cpu_submit_us =
                ((clock.elapsed_nanos() - submit_started) as f64 / f64::from(iters)) / 1_000.0;
            gpu_timings = cache.last_gpu_timings();
        }

        store.set_force_modern_raster_tier(true);
        for f in 0..4u32 {
            let _ = cache.render_frame(
                &mut vk_gpu,
                &mut store,
                &world,
                &env,
                None,
                None,
                None,
                1.0,
                960,
                540,
                (f as f32) * (1.0 / 60.0),
                false,
                false,
            );
        }
        let t_mod = clock.elapsed_nanos();
        let mod_iters = 8u32;
        for f in 0..mod_iters {
            let _ = cache.render_frame(
                &mut vk_gpu,
                &mut store,
                &world,
                &env,
                None,
                None,
                None,
                1.0,
                960,
                540,
                ((4 + f) as f32) * (1.0 / 60.0),
                false,
                false,
            );
        }
        let modern_cpu_submit_us =
            ((clock.elapsed_nanos() - t_mod) as f64 / f64::from(mod_iters)) / 1_000.0;
        let mod_timings = cache.last_gpu_timings();

        GpuBenchmarkReport {
            adapter_name,
            hardware_available: true,
            hardware_ray_tracing: caps.hardware_ray_tracing,
            dedicated_async_compute_queue,
            dedicated_transfer_queue,
            primary_rt_gi_ms: gpu_timings.primary_or_vis_ms,
            svgf_post_ms: gpu_timings.denoise_or_hiz_ms + gpu_timings.post_or_shade_ms,
            ui_composite_ms: gpu_timings.ui_composite_ms,
            total_gpu_ms: gpu_timings.total_gpu_ms,
            cpu_submit_us,
            modern_raster_gpu_ms: mod_timings.total_gpu_ms,
            modern_cpu_submit_us,
        }
    }

    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    {
        GpuBenchmarkReport {
            adapter_name,
            hardware_available: true,
            hardware_ray_tracing: caps.hardware_ray_tracing,
            dedicated_async_compute_queue,
            dedicated_transfer_queue,
            ..GpuBenchmarkReport::default()
        }
    }
}

fn bench_ai_nav_and_orca(clock: &HardwareClock) -> f64 {
    let hf = monorok::physics::HeightFieldCollider::new(12, 12, 2.0, &[0.0; 144]);
    let nav = monorok::ai::NavMesh::build_from_heightfield(
        &hf,
        &monorok::ai::NavMeshBuildConfig::default(),
    );
    let mut scratch = monorok::ai::NavPathScratch::default();
    let mut out_path = monorok::ai::NavPath::default();
    let mut crowd = monorok::ai::CrowdSimulator::new(3.0);
    for k in 0..64u32 {
        let ang = (k as f32) * (std::f32::consts::TAU / 64.0);
        let start = Vec3::new(ang.cos() * 9.0, 0.0, ang.sin() * 9.0);
        crowd.add_agent(None, start, 0.35, 3.5);
        crowd.set_agent_goal(k as usize, -start, 0.2);
    }
    let _ = nav.find_path_into(
        Vec3::new(-9.0, 0.0, -9.0),
        Vec3::new(9.0, 0.0, 9.0),
        &mut scratch,
        &mut out_path,
    );
    crowd.step(1.0 / 60.0);

    let ai_start = clock.elapsed_nanos();
    for _ in 0..50 {
        let _ = std::hint::black_box(nav.find_path_into(
            Vec3::new(-9.0, 0.0, -9.0),
            Vec3::new(9.0, 0.0, 9.0),
            &mut scratch,
            &mut out_path,
        ));
        crowd.step(1.0 / 60.0);
    }
    ((clock.elapsed_nanos() - ai_start) as f64 / 50.0) / 1_000.0
}

fn bench_physics_and_raycasts(clock: &HardwareClock) -> (f64, f64) {
    let mut phys = monorok::physics::PhysicsWorld::new();
    phys.add_body(monorok::physics::RigidBodyDesc {
        position: Vec3::new(0.0, -1.0, 0.0),
        velocity: Vec3::ZERO,
        half_extents: Vec3::new(60.0, 1.0, 60.0),
        inv_mass: 0.0,
        restitution: 0.15,
        friction: 0.7,
    });
    for i in 0..99u32 {
        let gx = ((i % 10) as f32) * 1.4 - 6.3;
        let gz = ((i / 10) as f32) * 1.4 - 6.3;
        let gy = 0.6 + ((i % 3) as f32) * 1.1;
        phys.add_body(monorok::physics::RigidBodyDesc {
            position: Vec3::new(gx, gy, gz),
            velocity: Vec3::new(0.2, -0.5, -0.1),
            half_extents: Vec3::splat(0.45),
            inv_mass: 1.0,
            restitution: 0.2,
            friction: 0.6,
        });
    }
    let _ = phys.step_deterministic(1.0 / 60.0);
    let phy_start = clock.elapsed_nanos();
    for _ in 0..20 {
        let _ = std::hint::black_box(phys.step_deterministic(1.0 / 60.0));
    }
    let physics_100_bodies_step_us = ((clock.elapsed_nanos() - phy_start) as f64 / 20.0) / 1_000.0;

    let ray_start = clock.elapsed_nanos();
    for i in 0..1_000u32 {
        let ox = ((i % 25) as f32) * 0.6 - 7.2;
        let oz = ((i / 25) as f32) * 0.35 - 7.0;
        let _ = std::hint::black_box(phys.cast_ray(Vec3::new(ox, 10.0, oz), Vec3::NEG_Y, 20.0));
    }
    let bvh_1000_raycasts_us = ((clock.elapsed_nanos() - ray_start) as f64) / 1_000.0;
    (physics_100_bodies_step_us, bvh_1000_raycasts_us)
}

/// Opens and validates a `.mrkflight` (`DET-006`) holographic time-travel capsule from disk and
/// formats a comprehensive diagnostic report (`monorok-cli inspect-flight`).
///
/// # Errors
/// Returns [`CliError`] if `path` cannot be read or the `.mrkflight` container is malformed.
pub fn inspect_flight_capsule(path: &Path) -> Result<String, CliError> {
    use std::fmt::Write as _;
    let bytes = fs::read(path).map_err(|e| CliError::Io {
        path: path.display().to_string(),
        detail: e.to_string(),
    })?;
    let scrubber =
        monorok::replay::FlightScrubber::open(&bytes).map_err(|e| CliError::CookFailed {
            path: path.display().to_string(),
            detail: e.to_string(),
        })?;
    let s = scrubber.summary();
    let mut out = String::with_capacity(512);
    let _ = writeln!(out, "Monorok Holographic Flight Capsule (.mrkflight v1)");
    let _ = writeln!(
        out,
        "  File Size         : {} bytes (budget <= {} B)",
        bytes.len(),
        monorok::replay::MAX_MRKFLIGHT_BYTES
    );
    let _ = writeln!(
        out,
        "  FNV-64 Seal       : 0x{:016X} (seed 0x{:08X})",
        s.session_seal_hash, s.seed
    );
    let _ = writeln!(
        out,
        "  Tick Window       : {} ..= {} ({} ticks)",
        s.start_tick, s.end_tick, s.tick_count
    );
    let _ = writeln!(
        out,
        "  Anchor Keyframes  : {} (peak {} entities/anchor)",
        s.anchor_keyframe_count, s.peak_entities_in_anchor
    );
    let _ = writeln!(
        out,
        "  Frame CPU Timing  : avg {} us | max {} us",
        s.avg_frame_cpu_us, s.max_frame_cpu_us
    );
    let _ = writeln!(out, "  Input Transitions : {}", s.total_input_transitions);
    let _ = writeln!(out, "  Breadcrumbs ({})   :", s.breadcrumb_count);
    for bc in scrubber.breadcrumbs() {
        let _ = writeln!(out, "    [tick {:>6}] {}", bc.tick, bc.tag);
    }
    Ok(out)
}

/// Minimizes a `.mrkflight` (`DET-007`) capsule using parallel Zeller `ddmin` over [`JobPool`](monorok::core::JobPool)
/// against a [`KinematicFlightInvariant`](monorok::replay::KinematicFlightInvariant), optionally writing the
/// 1-minimal `.mrkflight` regression witness to `out_path` (`monorok-cli minimize-flight`).
///
/// # Errors
/// Returns [`CliError`] if `path` cannot be read, fails `.mrkflight` verification, does not
/// trigger `invariant`, or `out_path` cannot be written.
pub fn minimize_flight_capsule(
    path: &Path,
    out_path: Option<&Path>,
    invariant: monorok::replay::KinematicFlightInvariant,
) -> Result<String, CliError> {
    use std::fmt::Write as _;
    let bytes = fs::read(path).map_err(|e| CliError::Io {
        path: path.display().to_string(),
        detail: e.to_string(),
    })?;
    let scrubber =
        monorok::replay::FlightScrubber::open(&bytes).map_err(|e| CliError::CookFailed {
            path: path.display().to_string(),
            detail: e.to_string(),
        })?;
    let pool = monorok::core::JobPool::default();
    let report =
        monorok::replay::CounterfactualMinimizer::minimize_flight(&scrubber, &pool, |anc, inps| {
            monorok::replay::CounterfactualMinimizer::evaluate_kinematic_invariant(
                anc,
                inps,
                1.0 / 60.0,
                20.0,
                invariant,
            )
        })
        .ok_or_else(|| CliError::CookFailed {
            path: path.display().to_string(),
            detail: "specified invariant did not trigger on flight capsule".to_owned(),
        })?;

    if let Some(dst) = out_path {
        fs::write(dst, &report.minimized_mrkflight).map_err(|e| CliError::Io {
            path: dst.display().to_string(),
            detail: e.to_string(),
        })?;
    }

    let mut out = String::with_capacity(512);
    let _ = writeln!(out, "Monorok Counterfactual Delta-Debugger (DET-007)");
    let _ = writeln!(out, "  Timelines Tested  : {}", report.timelines_evaluated);
    let _ = writeln!(
        out,
        "  Tick Window       : {} -> {} ticks (anchor {} ..= fail {})",
        report.original_ticks,
        report.minimized_ticks,
        report.root_anchor_tick,
        report.first_failing_tick
    );
    let _ = writeln!(
        out,
        "  Causal Entities   : {} -> {} (1-minimal witness {:?})",
        report.original_entities,
        report.minimal_entities.len(),
        report.minimal_entities
    );
    let _ = writeln!(
        out,
        "  Input Transitions : {} -> {}",
        report.original_input_atoms, report.minimal_input_atoms
    );
    let _ = writeln!(
        out,
        "  Witness Capsule   : {} bytes",
        report.minimized_mrkflight.len()
    );
    Ok(out)
}

/// Runs [`InvariantSwarmProver`](monorok::InvariantSwarmProver) (`DET-010`) across all CPU cores on
/// an optional `.mrks` scene file, returning `(passed, formatted_report)` and optionally writing a
/// `.mrkflight` counterexample witness (`monorok-cli prove-scene`).
///
/// # Errors
/// Returns [`CliError`] if `scene_path` fails to parse or `witness_out` cannot be written.
#[allow(clippy::too_many_lines)]
pub fn prove_scene_file(
    scene_path: Option<&Path>,
    waves: u32,
    half_bounds_m: f32,
    witness_out: Option<&Path>,
) -> Result<(bool, String), CliError> {
    use std::fmt::Write as _;
    let (_scene, mut world) = populate_studio_scene_and_world(scene_path)?;
    let mut physics = monorok::physics::PhysicsWorld::new();
    physics.add_body(monorok::physics::RigidBodyDesc {
        position: Vec3::new(0.0, -0.5, 0.0),
        velocity: Vec3::ZERO,
        half_extents: Vec3::new(half_bounds_m * 2.0, 0.5, half_bounds_m * 2.0),
        inv_mass: 0.0,
        restitution: 0.1,
        friction: 0.6,
    });
    for (_, tr) in world.transforms.iter() {
        physics.add_body(monorok::physics::RigidBodyDesc {
            position: tr.position,
            velocity: Vec3::ZERO,
            half_extents: (tr.scale * 0.5).max(Vec3::splat(0.25)),
            inv_mass: 0.0,
            restitution: 0.2,
            friction: 0.5,
        });
    }
    let probe_ent = world.spawn();
    world.transforms.insert_tracked(
        probe_ent,
        monorok::ecs::Transform::from_xyz(0.0, 1.0, 2.0),
        0,
    );
    let probe_body = physics.add_body(monorok::physics::RigidBodyDesc {
        position: Vec3::new(0.0, 1.0, 2.0),
        velocity: Vec3::ZERO,
        half_extents: Vec3::splat(0.4),
        inv_mass: 1.0,
        restitution: 0.0,
        friction: 0.3,
    });

    let invariants = [
        monorok::SceneInvariant::NoNaNOrInfiniteState,
        monorok::SceneInvariant::KeepWithinBounds {
            min: Vec3::new(-half_bounds_m, -5.0, -half_bounds_m),
            max: Vec3::new(half_bounds_m, half_bounds_m, half_bounds_m),
        },
    ];
    let cfg = monorok::SceneProverConfig {
        waves: waves.max(1),
        branches_per_wave: 32,
        ticks_per_macro: 24,
        max_corpus_snapshots: 64,
        coverage_cell_size_m: 1.5,
        seed: 0x5CE4_2026,
    };

    let rep = monorok::InvariantSwarmProver::prove_scene(
        &world,
        &physics,
        Some(probe_ent),
        Some(probe_body),
        &invariants,
        &cfg,
        |tick, inp, w, p| {
            let ax = inp.axis_f32(ActionId(1));
            let az = inp.axis_f32(ActionId(3));
            if let Some(b) = p.body_mut(probe_body) {
                b.velocity.x = ax * 8.0;
                b.velocity.z = az * 8.0;
                if inp.just_pressed(ActionId(2)) && b.position.y < 1.1 {
                    b.velocity.y = 7.0;
                }
            }
            let _ = p.step_deterministic(1.0 / 60.0);
            if let Some(pos) = p.body(probe_body).map(|b| b.position) {
                if let Some(tr) = w.transforms.get_mut_tracked(probe_ent, tick + 1) {
                    tr.position = pos;
                }
            }
        },
    );

    if let (Some(dst), Some(v)) = (witness_out, &rep.violation) {
        fs::write(dst, &v.witness_mrkflight).map_err(|e| CliError::Io {
            path: dst.display().to_string(),
            detail: e.to_string(),
        })?;
    }

    let mut out = String::with_capacity(512);
    let _ = writeln!(out, "Monorok Symbiotic Scene Prover (DET-010)");
    let _ = writeln!(
        out,
        "  Verdict           : {}",
        if rep.passed_all_invariants {
            "PASSED"
        } else {
            "VIOLATION FOUND"
        }
    );
    let _ = writeln!(
        out,
        "  Ticks Simulated   : {} ({} waves)",
        rep.total_ticks_simulated, rep.waves_completed
    );
    let _ = writeln!(
        out,
        "  Swarm Throughput  : {:.0} ticks/sec ({} us wall)",
        rep.throughput_ticks_per_sec, rep.wall_time_us
    );
    let _ = writeln!(
        out,
        "  State Coverage    : {} unique cells (corpus {})",
        rep.unique_coverage_cells, rep.frontier_corpus_size
    );
    if let Some(v) = &rep.violation {
        let _ = writeln!(
            out,
            "  Violated Rule     : {} at tick {} (pos {:?}, witness {} B)",
            v.invariant_description,
            v.failing_tick,
            v.violating_position,
            v.witness_mrkflight.len()
        );
    }
    Ok((rep.passed_all_invariants, out))
}

/// Synthesizes a mathematically balanced stealth & flanking `.mrks` level via
/// [`AdversarialSceneCompiler`](monorok::AdversarialSceneCompiler) (`AI-007`, `TOOL-007`).
///
/// # Errors
/// Returns [`CliError`] if `out_mrks` cannot be written.
pub fn compile_encounter_to_file(out_mrks: Option<&Path>, seed: u32) -> Result<String, CliError> {
    use std::fmt::Write as _;
    let contract = monorok::EncounterDesignContract::default();
    let res = monorok::AdversarialSceneCompiler::compile_encounter(&contract, 20, 24, seed);
    if let Some(dst) = out_mrks {
        fs::write(dst, &res.mrks_source).map_err(|e| CliError::Io {
            path: dst.display().to_string(),
            detail: e.to_string(),
        })?;
    }
    let mut out = String::with_capacity(384);
    let _ = writeln!(out, "Monorok Adversarial Scene Compiler (AI-007)");
    let _ = writeln!(
        out,
        "  Contract Satisfied: {} ({} layouts across {} gens)",
        res.contract_satisfied, res.layouts_evaluated, res.generations_run
    );
    let _ = writeln!(
        out,
        "  Stealth Exposure  : {:.2} (rush sightlines: {}, flank path: {:.2} m)",
        res.stealth_route_exposure, res.direct_rush_sightlines, res.stealth_path_length_m
    );
    let _ = writeln!(out, "  Emitted Nodes     : {}", res.scene.nodes().len());
    Ok(out)
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet, VecDeque};

    use super::*;

    #[test]
    fn cli_scaffolds_project_cooks_incrementally_and_runs_benchmarks() {
        let temp = std::env::temp_dir().join("monorok_cli_test_sandbox");
        let _ = fs::remove_dir_all(&temp);
        let proj = scaffold_project(&temp, "game-solstice").unwrap();
        assert!(proj.join("Cargo.toml").is_file());
        assert!(proj.join("scripts/main.luau").is_file());

        let mut manifest = CookManifest::new();
        let cooked_out = temp.join("cooked");
        let c1 = cook_directory(&proj.join("scenes"), &cooked_out, &mut manifest).unwrap();
        assert_eq!(c1.cooked_files, 1);
        assert_eq!(c1.skipped_up_to_date, 0);

        // Second cook skips unchanged `.mrks` file (`AST-005`).
        let c2 = cook_directory(&proj.join("scenes"), &cooked_out, &mut manifest).unwrap();
        assert_eq!(c2.cooked_files, 0);
        assert_eq!(c2.skipped_up_to_date, 1);

        // Also verify `.glb` meshlet cooking and `.png` mipmapped BC7 cooking (`AST-001`, `AST-003`).
        let art_src = temp.join("art");
        fs::create_dir_all(&art_src).unwrap();
        let glb_bytes = monorok_codecs::encode_glb_mesh(&monorok_codecs::ExtractedGlbMesh {
            positions: vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
            ],
            normals: vec![Vec3::Z; 3],
            uvs: vec![Vec2::ZERO; 3],
            joint_indices: Vec::new(),
            joint_weights: Vec::new(),
            indices: vec![0, 1, 2],
        });
        fs::write(art_src.join("arch.glb"), &glb_bytes).unwrap();
        let png_bytes = monorok_codecs::encode_rgba8_to_png(8, 8, &[200u8; 8 * 8 * 4]).unwrap();
        fs::write(art_src.join("albedo.png"), &png_bytes).unwrap();

        let c_art = cook_directory(&art_src, &cooked_out, &mut manifest).unwrap();
        assert_eq!(c_art.cooked_files, 2);
        assert!(cooked_out.join("arch_mesh.mrk").is_file());
        assert!(cooked_out.join("albedo_tex.mrk").is_file());
        let _ = fs::remove_dir_all(&temp);

        let bench = run_budget_benchmarks();
        assert!(bench.empty_frame_us >= 0.0);
        assert!(bench.frame_graph_100_passes_us >= 0.0);
        assert!(bench.physics_100_bodies_step_us > 0.0);
        assert!(bench.bvh_1000_raycasts_us > 0.0);
        assert!(bench.ai_nav_and_orca_64_us > 0.0);

        let studio_frames = run_studio_window(None, false, Some(2)).unwrap();
        assert_eq!(studio_frames, 2);

        // Verify `migrate-bevy` scanner across Bevy ECS + Avian + Solari constructs (`D-014`).
        let bevy_tmp = std::env::temp_dir().join("monorok_bevy_migrate_test");
        let _ = fs::remove_dir_all(&bevy_tmp);
        fs::create_dir_all(bevy_tmp.join("src")).unwrap();
        fs::write(
            bevy_tmp.join("src/lib.rs"),
            concat!(
                "fn build_app() { App::new(); }\n",
                "fn spawn_phys(q: SpatialQuery) { let _ = (RigidBody::Dynamic, Collider::cuboid(1.0,1.0,1.0), Sensor, SolariPlugin); }\n"
            ),
        )
        .unwrap();
        let mig_out = bevy_tmp.join("migrated");
        let mig = scan_bevy_project_directory(&bevy_tmp.join("src"), Some(&mig_out)).unwrap();
        assert_eq!(mig.files_scanned, 1);
        assert!(mig.count_by_domain(MigrationDomain::BevyEcs) >= 1);
        assert!(mig.count_by_domain(MigrationDomain::AvianPhysics) >= 4);
        assert!(mig.count_by_domain(MigrationDomain::BevySolariRender) >= 1);
        assert!(mig_out.join("MIGRATION_REPORT.md").is_file());
        assert!(mig_out.join("src/migrated_plugin.rs").is_file());
        let _ = fs::remove_dir_all(&bevy_tmp);
    }

    #[test]
    fn recursive_cook_disambiguates_stems_preserves_audio_header_persists_manifest_and_checks_schemas(
    ) {
        let temp = std::env::temp_dir().join("monorok_cli_recursive_cook_test");
        let _ = fs::remove_dir_all(&temp);
        let nested_src = temp.join("nested_art");
        fs::create_dir_all(nested_src.join("characters")).unwrap();

        let glb_bytes = monorok_codecs::encode_glb_mesh(&monorok_codecs::ExtractedGlbMesh {
            positions: vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
            ],
            normals: vec![Vec3::Z; 3],
            uvs: vec![Vec2::ZERO; 3],
            joint_indices: Vec::new(),
            joint_weights: Vec::new(),
            indices: vec![0, 1, 2],
        });
        let png_bytes = monorok_codecs::encode_rgba8_to_png(8, 8, &[200u8; 8 * 8 * 4]).unwrap();
        let wav_bytes = monorok_codecs::encode_wav_pcm16(44_100, 2, &[0.25, -0.25, 0.5, -0.5]);
        fs::write(nested_src.join("characters/hero.glb"), &glb_bytes).unwrap();
        fs::write(nested_src.join("characters/hero.png"), &png_bytes).unwrap();
        fs::write(nested_src.join("characters/hero.wav"), &wav_bytes).unwrap();

        let nested_out = temp.join("nested_cooked");
        let mut persisted_manifest = load_cook_manifest(&nested_out);
        let cn1 = cook_directory(&nested_src, &nested_out, &mut persisted_manifest).unwrap();
        assert_eq!(cn1.cooked_files, 3);
        assert!(nested_out.join("characters/hero_mesh.mrk").is_file());
        assert!(nested_out.join("characters/hero_tex.mrk").is_file());
        assert!(nested_out.join("characters/hero_audio.mrk").is_file());

        let audio_blob = fs::read(nested_out.join("characters/hero_audio.mrk")).unwrap();
        let audio_view = monorok_assets::map_mrk_slice(&audio_blob, true).unwrap();
        assert_eq!(audio_view.header.kind, AssetKind::AudioStreamBank);
        assert_eq!(
            u32::from_le_bytes(audio_view.payload[0..4].try_into().unwrap()),
            44_100
        );
        assert_eq!(
            u16::from_le_bytes(audio_view.payload[4..6].try_into().unwrap()),
            2
        );
        assert_eq!(
            u32::from_le_bytes(audio_view.payload[8..12].try_into().unwrap()),
            4
        );

        save_cook_manifest(&nested_out, &persisted_manifest).unwrap();
        let mut reloaded_manifest = load_cook_manifest(&nested_out);
        let cn2 = cook_directory(&nested_src, &nested_out, &mut reloaded_manifest).unwrap();
        assert_eq!(cn2.cooked_files, 0);
        assert_eq!(cn2.skipped_up_to_date, 3);

        let schema_tmp = temp.join("schema_check");
        assert_eq!(check_schema_bindings(&schema_tmp).unwrap().len(), 4);
        let _ = generate_schema_bindings(&schema_tmp).unwrap();
        assert_eq!(
            check_schema_bindings(&schema_tmp).unwrap(),
            Vec::<std::path::PathBuf>::new()
        );

        let _ = fs::remove_dir_all(&temp);
    }

    fn collect_quoted_strings(s: &str, out: &mut Vec<String>) {
        let mut rest = s;
        while let Some((_, after_open)) = rest.split_once('"') {
            let Some((quoted, after_close)) = after_open.split_once('"') else {
                break;
            };
            out.push(quoted.to_owned());
            rest = after_close;
        }
    }

    fn parse_workspace_members(root_toml: &str) -> Vec<String> {
        let mut in_workspace = false;
        let mut in_members = false;
        let mut members = Vec::new();
        for raw in root_toml.lines() {
            let line = raw.split('#').next().unwrap_or("").trim();
            if line.starts_with('[') {
                in_workspace = line == "[workspace]";
                in_members = false;
                continue;
            }
            if !in_workspace {
                continue;
            }
            if in_members {
                collect_quoted_strings(line, &mut members);
                if line.contains(']') {
                    in_members = false;
                }
            } else if let Some((lhs, rhs)) = line.split_once('=') {
                if lhs.trim() == "members" && rhs.contains('[') {
                    in_members = true;
                    collect_quoted_strings(rhs, &mut members);
                    if rhs.contains(']') {
                        in_members = false;
                    }
                }
            }
        }
        members
    }

    fn parse_package_name(member: &str, cargo_toml: &str) -> String {
        let mut in_package = false;
        for raw in cargo_toml.lines() {
            let line = raw.split('#').next().unwrap_or("").trim();
            if line.starts_with('[') {
                in_package = line == "[package]";
                continue;
            }
            if !in_package {
                continue;
            }
            if let Some((lhs, rhs)) = line.split_once('=') {
                if lhs.trim() == "name" {
                    let name = rhs.trim().trim_matches('"');
                    if !name.is_empty() {
                        return name.to_owned();
                    }
                }
            }
        }
        panic!("Missing [package] name in {member}/Cargo.toml");
    }

    fn parse_and_check_member_deps(member: &str, cargo_toml: &str) -> Vec<String> {
        let mut section = "";
        let mut runtime_deps = Vec::new();
        for raw in cargo_toml.lines() {
            let line = raw.split('#').next().unwrap_or("").trim();
            if let Some(header) = line.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
                section = header.trim();
                continue;
            }
            let is_dev_dep =
                section == "dev-dependencies" || section.ends_with(".dev-dependencies");
            let is_runtime_dep = section == "dependencies"
                || section.ends_with(".dependencies")
                || section == "build-dependencies"
                || section.ends_with(".build-dependencies");
            if !(is_dev_dep || is_runtime_dep) {
                continue;
            }
            if let Some((lhs, _)) = line.split_once('=') {
                assert!(
                    line.contains("workspace = true") || line.contains("path ="),
                    "External dependency in {member}/Cargo.toml: {line}"
                );
                if is_runtime_dep {
                    let dep_name = lhs.split('.').next().unwrap_or("").trim().trim_matches('"');
                    if !dep_name.is_empty() {
                        runtime_deps.push(dep_name.to_owned());
                    }
                }
            }
        }
        runtime_deps
    }

    fn assert_cargo_lock_workspace_only(cargo_lock: &str, workspace_pkgs: &BTreeSet<String>) {
        let mut in_pkg = false;
        let mut lock_pkgs = BTreeSet::new();
        for raw in cargo_lock.lines() {
            let line = raw.split('#').next().unwrap_or("").trim();
            if line == "[[package]]" {
                in_pkg = true;
                continue;
            }
            if line.starts_with('[') {
                in_pkg = false;
                continue;
            }
            if !in_pkg {
                continue;
            }
            assert!(
                !line.starts_with("source =") && !line.starts_with("source="),
                "External crate source detected in Cargo.lock: {line}"
            );
            if let Some((lhs, rhs)) = line.split_once('=') {
                if lhs.trim() == "name" {
                    let pkg = rhs.trim().trim_matches('"').to_owned();
                    assert!(
                        workspace_pkgs.contains(&pkg),
                        "Non-workspace package '{pkg}' detected in Cargo.lock"
                    );
                    lock_pkgs.insert(pkg);
                }
            }
        }
        assert_eq!(
            lock_pkgs.len(),
            workspace_pkgs.len(),
            "Cargo.lock package set must match the 29 workspace crates"
        );
    }

    fn crate_layer(pkg: &str) -> u8 {
        match pkg {
            // Layer 0: Foundation (math, core, backend-agnostic RHI contracts)
            "monorok-math" | "monorok-core" | "monorok-rhi" => 0,
            // Layer 1: Core Sim, ECS, Input, and 2D primitives
            "monorok-sim" | "monorok-ecs" | "monorok-input" | "monorok-2d" => 1,
            // Layer 2: Audited OS/GPU HAL boundaries
            "monorok-platform" | "monorok-rhi-vk" | "monorok-rhi-dx12" | "monorok-rhi-metal" => 2,
            // Layer 3: IO, Codecs, Assets, Shader compiler, and deterministic Replay
            "monorok-codecs" | "monorok-assets" | "monorok-shader" | "monorok-replay" => 3,
            // Layer 4: Scene & Engine Subsystems
            "monorok-scene" | "monorok-physics" | "monorok-ai" | "monorok-audio"
            | "monorok-anim" | "monorok-ui" | "monorok-net" | "monorok-render" => 4,
            // Layer 5: Studio, Scripting, and Public Facade
            "monorok-studio" | "monorok-script" | "monorok" => 5,
            // Layer 6: CLI, Examples, and Vertical-Slice Games
            "monorok-cli" | "monorok-examples" | "game-bastion" => 6,
            other => panic!("Unclassified workspace crate in Layer-DAG fitness check: {other}"),
        }
    }

    fn assert_layer_dag_and_acyclic(graph: &BTreeMap<String, Vec<String>>) {
        // 1. Enforce strict downward-only layer edges (no lower-layer crate depends on higher).
        for (pkg, deps) in graph {
            let pkg_layer = crate_layer(pkg);
            for dep in deps {
                assert!(
                    graph.contains_key(dep),
                    "Unknown workspace dependency '{dep}' referenced by '{pkg}'"
                );
                let dep_layer = crate_layer(dep);
                assert!(
                    dep_layer <= pkg_layer,
                    "Layer-DAG violation: {pkg} (L{pkg_layer}) depends upward on {dep} (L{dep_layer})"
                );
            }
        }

        // 2. Enforce strict acyclicity across all crates (including intra-layer edges).
        let mut indegree: BTreeMap<&str, usize> =
            graph.keys().map(|k| (k.as_str(), 0usize)).collect();
        let mut dependents: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
        for (pkg, deps) in graph {
            for dep in deps {
                dependents
                    .entry(dep.as_str())
                    .or_default()
                    .push(pkg.as_str());
                if let Some(deg) = indegree.get_mut(pkg.as_str()) {
                    *deg += 1;
                }
            }
        }

        let mut queue: VecDeque<&str> = indegree
            .iter()
            .filter_map(|(&node, &deg)| (deg == 0).then_some(node))
            .collect();
        let mut visited = 0usize;
        while let Some(node) = queue.pop_front() {
            visited += 1;
            if let Some(next_nodes) = dependents.get(node) {
                for &next in next_nodes {
                    if let Some(deg) = indegree.get_mut(next) {
                        *deg -= 1;
                        if *deg == 0 {
                            queue.push_back(next);
                        }
                    }
                }
            }
        }
        let total = graph.len();
        assert_eq!(
            visited, total,
            "Dependency cycle detected in workspace graph (visited {visited} of {total})"
        );
    }

    fn collect_rs_files_sorted(dir: &Path, out: &mut Vec<PathBuf>) {
        let mut entries: Vec<PathBuf> = fs::read_dir(dir)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", dir.display()))
            .flatten()
            .map(|e| e.path())
            .collect();
        entries.sort();
        for path in entries {
            if path.is_dir() {
                collect_rs_files_sorted(&path, out);
            } else if path.extension().and_then(|s| s.to_str()) == Some("rs") {
                out.push(path);
            }
        }
    }

    fn assert_hal_safety_proofs(member: &str, src_dir: &Path) {
        let mut rs_files = Vec::new();
        collect_rs_files_sorted(src_dir, &mut rs_files);
        assert!(
            !rs_files.is_empty(),
            "{member} must contain Rust source files under src/"
        );

        let mut total_safety_comments = 0usize;
        for file in &rs_files {
            let src = fs::read_to_string(file).unwrap();
            let lines: Vec<&str> = src.lines().collect();
            for (idx, line) in lines.iter().enumerate() {
                let trimmed = line.trim();
                if trimmed.contains("// SAFETY:") {
                    total_safety_comments += 1;
                }
                if trimmed.starts_with("//") {
                    continue;
                }
                let has_unsafe_site =
                    trimmed.contains("unsafe {") || trimmed.starts_with("unsafe impl ");
                if has_unsafe_site {
                    let start = idx.saturating_sub(8);
                    let has_proof = lines[start..=idx]
                        .iter()
                        .any(|prev| prev.contains("// SAFETY:"));
                    assert!(
                        has_proof,
                        "Undocumented unsafe in {}:{} — expected // SAFETY: within 8 preceding lines",
                        file.display(),
                        idx + 1
                    );
                }
            }
        }
        assert!(
            total_safety_comments > 0,
            "{member} must document // SAFETY: invariants across its src/ files"
        );
    }

    #[test]
    fn workspace_enforces_29_crates_safety_boundaries_layer_dag_zero_external_deps_and_ts_sync() {
        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .expect("workspace root");
        let root_toml = fs::read_to_string(repo_root.join("Cargo.toml")).unwrap();
        let members = parse_workspace_members(&root_toml);
        assert_eq!(
            members.len(),
            29,
            "Root Cargo.toml must declare exactly 29 workspace members"
        );
        assert!(
            members.iter().any(|m| m == "crates/monorok-sim"),
            "Root Cargo.toml must include crates/monorok-sim"
        );
        let unique_members: BTreeSet<&str> = members.iter().map(String::as_str).collect();
        assert_eq!(
            unique_members.len(),
            members.len(),
            "Duplicate workspace member in root Cargo.toml"
        );

        let hal_set: BTreeSet<&str> = [
            "crates/monorok-rhi-dx12",
            "crates/monorok-rhi-vk",
            "crates/monorok-rhi-metal",
            "crates/monorok-platform",
        ]
        .into_iter()
        .collect();

        let mut safe_count = 0usize;
        let mut hal_count = 0usize;
        let mut dep_graph: BTreeMap<String, Vec<String>> = BTreeMap::new();
        let mut workspace_pkgs: BTreeSet<String> = BTreeSet::new();

        for member in &members {
            let cargo_toml = fs::read_to_string(repo_root.join(member).join("Cargo.toml")).unwrap();
            let pkg_name = parse_package_name(member, &cargo_toml);
            let runtime_deps = parse_and_check_member_deps(member, &cargo_toml);
            workspace_pkgs.insert(pkg_name.clone());
            dep_graph.insert(pkg_name, runtime_deps);

            if hal_set.contains(member.as_str()) {
                hal_count += 1;
                let entry = repo_root.join(member).join("src/lib.rs");
                let src = fs::read_to_string(&entry).unwrap();
                assert_eq!(
                    src.lines().next().map(str::trim),
                    Some("#![deny(unsafe_op_in_unsafe_fn)]"),
                    "{member} must start with #![deny(unsafe_op_in_unsafe_fn)]"
                );
                assert_hal_safety_proofs(member, &repo_root.join(member).join("src"));
            } else {
                safe_count += 1;
                let entry = if member.starts_with("games/") {
                    repo_root.join(member).join("src/main.rs")
                } else {
                    repo_root.join(member).join("src/lib.rs")
                };
                let src = fs::read_to_string(&entry).unwrap();
                assert_eq!(
                    src.lines().next().map(str::trim),
                    Some("#![forbid(unsafe_code)]"),
                    "{member} must start with #![forbid(unsafe_code)]"
                );
            }
        }
        assert_eq!(safe_count, 25, "Expected 25 safe crates");
        assert_eq!(hal_count, 4, "Expected 4 audited HAL crates");

        let cargo_lock = fs::read_to_string(repo_root.join("Cargo.lock")).unwrap();
        assert_cargo_lock_workspace_only(&cargo_lock, &workspace_pkgs);
        assert_layer_dag_and_acyclic(&dep_graph);

        let ts_repo_test =
            fs::read_to_string(repo_root.join("src/engine/rustRepo.test.ts")).unwrap();
        assert!(ts_repo_test.contains("assert.equal(allMembers.length, 29);"));
        for member in &members {
            assert!(
                ts_repo_test.contains(&format!("'{member}'")),
                "Missing '{member}' in src/engine/rustRepo.test.ts"
            );
        }
        let ts_ws_gen =
            fs::read_to_string(repo_root.join("src/engine/workspaceGenerator.ts")).unwrap();
        assert_eq!(
            workspace_pkgs.len(),
            29,
            "Expected 29 unique workspace package names"
        );
        for crate_name in &workspace_pkgs {
            assert!(
                ts_ws_gen.contains(&format!("name: '{crate_name}'")),
                "Missing '{crate_name}' in src/engine/workspaceGenerator.ts"
            );
        }
    }
}
