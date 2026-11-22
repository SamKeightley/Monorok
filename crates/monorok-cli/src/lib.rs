#![forbid(unsafe_code)]
//! `monorok-cli`: Command-line project scaffolder (`new`), incremental `.mrk` asset & Slang
//! shader cooker (`cook`), API schema binding generator (`verify-schemas`), and `SPEC.md` §2.2
//! performance budget benchmark suite (`bench`) (`TOOL-001`, `TOOL-002`, `BUD-005`, `BUD-008`, `SCR-010`).

use std::error::Error;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use monorok::prelude::*;
use monorok_assets::{
    build_meshlets, cook_png_to_mipmapped_bc7_mrk, decode_wav_pcm16, extract_glb_mesh,
    pack_meshlet_set_binary, pack_mrk_container, AssetKind, CookManifest, MrkPackBuilder,
};
use monorok_input::{ActionId, ActionKind, ActionMap, InputSource, KeyCode, RawInputState};
use monorok_platform::HardwareClock;
use monorok_render::{FrameGraph, PassResourceAccess, RenderPassNode};
use monorok_rhi::{GraphicsDevice, HardwareQueue, ResourceState, TextureDesc};
use monorok_rhi_vk::Vulkan13Device;
use monorok_scene::{deserialize_scene_from_mrks, serialize_scene_to_mrks};
use monorok_script::{EngineApiSchema, LuauValue, LuauVm, SandboxPolicy};
use monorok_shader::{ShaderStage, ShaderTarget, SlangCompiler};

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
        "[package]\nname = \"{project_name}\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n\
         [dependencies]\nmonorok = {{ path = \"../../crates/monorok\" }}\n"
    );
    let main_rs = "#![forbid(unsafe_code)]\nuse monorok::prelude::*;\n\n\
        struct StarterGame { hero: Entity }\n\
        impl Game for StarterGame {\n    \
            fn setup(ctx: &mut EngineContext) -> Self {\n        \
                Self { hero: ctx.spawn_lit_mesh(Vec3::new(0.0, 1.0, -5.0), 1) }\n    \
            }\n    \
            fn fixed_update(&mut self, ctx: &mut EngineContext, dt: f32) {\n        \
                ctx.translate(self.hero, Vec3::new(ctx.axis(ActionId(1)) * 5.0 * dt, 0.0, 0.0));\n    \
            }\n\
        }\n\n\
        fn main() {\n    \
            let summary = Engine::default().with_title(\"Monorok Starter\").run_headless::<StarterGame>(60);\n    \
            println!(\"Simulated {} deterministic ticks (hash 0x{:016X})\", summary.fixed_ticks_run, summary.world_state_hash);\n\
        }\n";
    let main_luau = "-- Hot-reloadable Monorok Luau gameplay script\n\
        function on_setup()\n    \
            state.hero = world.spawn(vec3(0.0, 1.0, -5.0))\n\
        end\n\n\
        function on_fixed_update(dt: number)\n    \
            local dx: number = input.axis(1) * 5.0 * dt\n    \
            world.translate(state.hero, vec3(dx, 0.0, 0.0))\n\
        end\n";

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

fn cook_single_asset(
    path: &Path,
    src_dir: &Path,
    ext: &str,
    key_path: &str,
    raw_bytes: &[u8],
    stable_id: StableId,
    compiler: &mut SlangCompiler,
) -> Result<Option<Vec<u8>>, CliError> {
    let map_err = |detail: String| CliError::CookFailed {
        path: path.display().to_string(),
        detail,
    };
    match ext {
        "wav" => {
            let wav = decode_wav_pcm16(raw_bytes).map_err(|e| map_err(e.to_string()))?;
            let mut pcm_bytes = Vec::with_capacity(wav.samples.len() * 4);
            for s in wav.samples {
                pcm_bytes.extend_from_slice(&s.to_le_bytes());
            }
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
        "slang" if key_path != "common.slang" && compiler.is_available() => {
            let entry = if key_path.contains("cull") {
                "csCullMeshlets"
            } else if key_path.contains("hiz") {
                "csBuildHiZMip"
            } else if key_path.contains("motion") {
                "csResolveMotionVectors"
            } else {
                "csShadePbr"
            };
            let spv = compiler
                .compile_file(
                    path,
                    Some(src_dir),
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

/// Incrementally cooks `.wav`, `.mrks`, `.glb`, `.png`, and `.slang` assets in `src_dir` into
/// `.mrk` binary containers inside `out_dir` (`TOOL-001`, `AST-002`, `AST-005`).
///
/// # Errors
/// Returns [`CliError`] on IO or source-asset format errors.
pub fn cook_directory(
    src_dir: &Path,
    out_dir: &Path,
    manifest: &mut CookManifest,
) -> Result<CookSummary, CliError> {
    let entries = fs::read_dir(src_dir).map_err(|e| CliError::Io {
        path: src_dir.display().to_string(),
        detail: e.to_string(),
    })?;

    let mut files: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file())
        .collect();
    files.sort();

    let mut compiler = SlangCompiler::discover();
    let mut summary = CookSummary::default();

    for path in files {
        let Some(ext) = path.extension().and_then(|s| s.to_str()) else {
            continue;
        };
        let key_path = path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        let raw_bytes = fs::read(&path).map_err(|e| CliError::Io {
            path: path.display().to_string(),
            detail: e.to_string(),
        })?;

        if !manifest.needs_recook(&key_path, &raw_bytes, 1) {
            summary.skipped_up_to_date += 1;
            continue;
        }

        let stable_id = StableId::from_path(&key_path);
        let maybe_mrk = cook_single_asset(
            &path,
            src_dir,
            ext,
            &key_path,
            &raw_bytes,
            stable_id,
            &mut compiler,
        )?;

        if let Some(mrk_blob) = maybe_mrk {
            let stem = path.file_stem().unwrap_or_default().to_string_lossy();
            let dst = out_dir.join(format!("{stem}.mrk"));
            write_checked(&dst, &mrk_blob)?;
            manifest.record_cooked(key_path, &raw_bytes, 1);
            summary.cooked_files += 1;
        }
    }
    Ok(summary)
}

// ============================================================================
// Schema Binding & Reference Docs Sync (`SCR-002`, `SCR-009`)
// ============================================================================

/// Generates `api/monorok.d.luau` and `docs/SCRIPT_API.md` from [`EngineApiSchema::canonical`].
///
/// # Errors
/// Returns [`CliError::Io`] if writing either generated file fails.
pub fn generate_schema_bindings(repo_root: &Path) -> Result<(PathBuf, PathBuf), CliError> {
    let schema = EngineApiSchema::canonical();
    let luau_path = repo_root.join("api/monorok.d.luau");
    let docs_path = repo_root.join("docs/SCRIPT_API.md");

    write_checked(&luau_path, schema.generate_luau_typedefs().as_bytes())?;
    write_checked(&docs_path, schema.generate_markdown_docs().as_bytes())?;
    Ok((luau_path, docs_path))
}

/// Bundles all cooked `.mrk` assets in `cooked_dir` into an LZ4-compressed `.mrkpak` archive (`TOOL-002`, `AST-009`).
///
/// # Errors
/// Returns [`CliError`] if directory reading or output writing fails.
pub fn package_cooked_directory(
    cooked_dir: &Path,
    out_pack_file: &Path,
) -> Result<usize, CliError> {
    let entries = fs::read_dir(cooked_dir).map_err(|e| CliError::Io {
        path: cooked_dir.display().to_string(),
        detail: e.to_string(),
    })?;
    let mut builder = MrkPackBuilder::new();
    let mut count = 0usize;
    for entry in entries.flatten() {
        let p = entry.path();
        if p.extension().and_then(|s| s.to_str()) == Some("mrk") {
            let bytes = fs::read(&p).map_err(|e| CliError::Io {
                path: p.display().to_string(),
                detail: e.to_string(),
            })?;
            let rel = p.file_name().unwrap_or_default().to_string_lossy();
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
        "function on_setup() state.e = world.spawn(vec3(0.0, 0.0, 0.0)) end\n\
         function on_tick(dt: number) world.translate(state.e, vec3(dt, 0.0, 0.0)) end",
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

    BudgetBenchmarkReport {
        empty_frame_us,
        frame_graph_100_passes_us,
        luau_tick_call_us,
    }
}

#[cfg(test)]
mod tests {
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
        let glb_bytes = monorok_assets::encode_glb_mesh(&monorok_assets::ExtractedGlbMesh {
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
        let png_bytes = monorok_assets::encode_rgba8_to_png(8, 8, &[200u8; 8 * 8 * 4]).unwrap();
        fs::write(art_src.join("albedo.png"), &png_bytes).unwrap();

        let c_art = cook_directory(&art_src, &cooked_out, &mut manifest).unwrap();
        assert_eq!(c_art.cooked_files, 2);
        assert!(cooked_out.join("arch.mrk").is_file());
        assert!(cooked_out.join("albedo.mrk").is_file());
        let _ = fs::remove_dir_all(&temp);

        let bench = run_budget_benchmarks();
        assert!(bench.empty_frame_us >= 0.0);
        assert!(bench.frame_graph_100_passes_us >= 0.0);
    }
}
