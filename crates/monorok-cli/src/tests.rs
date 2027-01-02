use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};

use monorok::prelude::*;
use monorok_assets::{AssetKind, CookManifest};

use crate::*;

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
fn recursive_cook_disambiguates_stems_preserves_audio_header_persists_manifest_and_checks_schemas()
{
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
        let is_dev_dep = section == "dev-dependencies" || section.ends_with(".dev-dependencies");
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
        "monorok-scene" | "monorok-physics" | "monorok-ai" | "monorok-audio" | "monorok-anim"
        | "monorok-ui" | "monorok-net" | "monorok-render" => 4,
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
    let mut indegree: BTreeMap<&str, usize> = graph.keys().map(|k| (k.as_str(), 0usize)).collect();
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

    let ts_repo_test = fs::read_to_string(repo_root.join("src/engine/rustRepo.test.ts")).unwrap();
    assert!(ts_repo_test.contains("assert.equal(allMembers.length, 29);"));
    for member in &members {
        assert!(
            ts_repo_test.contains(&format!("'{member}'")),
            "Missing '{member}' in src/engine/rustRepo.test.ts"
        );
    }
    let ts_ws_gen = fs::read_to_string(repo_root.join("src/engine/workspaceGenerator.ts")).unwrap();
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
