//! Automated Bevy + Bevy Solari + Avian 3D codebase scanner and Monorok migration scaffolder
//! (`SPEC.md D-014`, `ENT-008`..`ENT-010`, `PHY-004`..`PHY-007`, `REN-H06`, `TOOL-002`).

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use crate::{write_checked, CliError};

/// Source ecosystem domain matched during Bevy project analysis (`D-014`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum MigrationDomain {
    BevyEcs,
    AvianPhysics,
    BevySolariRender,
}

/// Single Bevy / Avian / Solari construct mapped to its idiomatic Monorok replacement.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MappedConstruct {
    pub source_file: String,
    pub line: usize,
    pub domain: MigrationDomain,
    pub legacy_pattern: &'static str,
    pub monorok_equivalent: &'static str,
}

/// Complete static-analysis report produced by [`scan_bevy_project_directory`] (`D-014`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BevyMigrationReport {
    pub files_scanned: usize,
    pub mappings: Vec<MappedConstruct>,
    pub manual_notes: Vec<String>,
}

impl BevyMigrationReport {
    #[must_use]
    pub fn count_by_domain(&self, domain: MigrationDomain) -> usize {
        self.mappings.iter().filter(|m| m.domain == domain).count()
    }

    /// Formats a human-readable Markdown checklist mapping every detected Bevy/Avian/Solari item.
    #[must_use]
    pub fn format_markdown_report(&self) -> String {
        let mut out = String::from("# Monorok Migration Report (Bevy + Solari + Avian)\n\n");
        let _ = writeln!(
            out,
            "- **Rust files scanned**: `{}`\n\
             - **Bevy ECS / States / Plugins**: `{}`\n\
             - **Avian 3D Physics**: `{}`\n\
             - **Bevy Solari / PBR Rendering**: `{}`\n",
            self.files_scanned,
            self.count_by_domain(MigrationDomain::BevyEcs),
            self.count_by_domain(MigrationDomain::AvianPhysics),
            self.count_by_domain(MigrationDomain::BevySolariRender),
        );

        if !self.mappings.is_empty() {
            out.push_str("## Detected Construct Mappings\n\n");
            out.push_str("| File : Line | Domain | Legacy Construct | Monorok Replacement |\n");
            out.push_str("|---|---|---|---|\n");
            for m in &self.mappings {
                let _ = writeln!(
                    out,
                    "| `{}:{}` | `{:?}` | `{}` | `{}` |",
                    m.source_file, m.line, m.domain, m.legacy_pattern, m.monorok_equivalent
                );
            }
            out.push('\n');
        }

        if !self.manual_notes.is_empty() {
            out.push_str("## Manual Review Notes\n\n");
            for note in &self.manual_notes {
                let _ = writeln!(out, "- {note}");
            }
        }
        out
    }

    /// Emits a ready-to-compile Monorok `Plugin` + `StateMachine` + `PhysicsSyncBridge` skeleton.
    #[must_use]
    pub fn emit_monorok_plugin_stub(&self, plugin_name: &str) -> String {
        let has_physics = self.count_by_domain(MigrationDomain::AvianPhysics) > 0;
        let has_solari = self.count_by_domain(MigrationDomain::BevySolariRender) > 0;
        let mut code = format!(
            "#![forbid(unsafe_code)]\n\
             //! Auto-scaffolded by `monorok-cli migrate-bevy` (`D-014`).\n\n\
             use monorok::prelude::*;\n\n\
             #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]\n\
             pub enum MigratedFlowState {{\n    \
                 Loading,\n    \
                 InGame,\n    \
                 Paused,\n\
             }}\n\n\
             pub struct {plugin_name};\n\n\
             impl Plugin for {plugin_name} {{\n    \
                 fn build(&self, app: &mut AppBuilder) {{\n        \
                     app.init_state(MigratedFlowState::Loading);\n"
        );
        if has_physics {
            code.push_str(
                "        app.add_system(ScheduleStage::FixedUpdate, PhysicsSyncBridge::default());\n",
            );
        }
        if has_solari {
            code.push_str(
                "        // Solari RTGI/ReSTIR + SVGF runs automatically on RenderTier::HighEnd (`REN-H06`).\n",
            );
        }
        code.push_str("    }\n}\n");
        code
    }
}

const MIGRATION_RULES: &[(MigrationDomain, &str, &str)] = &[
    (
        MigrationDomain::BevyEcs,
        "App::new()",
        "monorok::AppBuilder::new() / Engine::default()",
    ),
    (
        MigrationDomain::BevyEcs,
        "impl Plugin for",
        "impl monorok::Plugin for (build(&self, app: &mut AppBuilder))",
    ),
    (
        MigrationDomain::BevyEcs,
        "States",
        "AppState + State<S> + StateMachine<S> (ENT-009)",
    ),
    (
        MigrationDomain::BevyEcs,
        "NextState",
        "world.resource_mut::<State<S>>().set_next(...)",
    ),
    (
        MigrationDomain::BevyEcs,
        "OnEnter(",
        "StateMachine::add_on_enter(state, callback)",
    ),
    (
        MigrationDomain::BevyEcs,
        "OnExit(",
        "StateMachine::add_on_exit(state, callback)",
    ),
    (
        MigrationDomain::BevyEcs,
        "in_state(",
        "app.add_system_in_state(stage, state, system)",
    ),
    (
        MigrationDomain::BevyEcs,
        "Res<",
        "world.resource::<R>() (ENT-008)",
    ),
    (
        MigrationDomain::BevyEcs,
        "ResMut<",
        "world.resource_mut::<R>() (ENT-008)",
    ),
    (
        MigrationDomain::BevyEcs,
        "EventWriter<",
        "world.send_event(event) (ENT-008)",
    ),
    (
        MigrationDomain::BevyEcs,
        "EventReader<",
        "world.read_events::<E>() (ENT-008)",
    ),
    (
        MigrationDomain::BevyEcs,
        "Query<",
        "query_join_2 / query_join_3 / world.query_filtered(...) (ENT-003, ENT-010)",
    ),
    (
        MigrationDomain::BevyEcs,
        "SceneRoot(",
        "ctx.spawn_glb_scene_hierarchy(...) / spawn_glb_bundle(...) (ENT-010)",
    ),
    (
        MigrationDomain::AvianPhysics,
        "RigidBody::",
        "RigidBodyMode::{Static, Dynamic, Kinematic} + PhysicsSyncBridge (PHY-007)",
    ),
    (
        MigrationDomain::AvianPhysics,
        "Collider::",
        "ColliderShape::{Box, Sphere, Capsule, TriangleMesh} (PHY-001, PHY-007)",
    ),
    (
        MigrationDomain::AvianPhysics,
        "LinearVelocity",
        "Velocity::from_linear(...) / RigidBody6Dof::linear_vel (PHY-004)",
    ),
    (
        MigrationDomain::AvianPhysics,
        "AngularVelocity",
        "AngularVelocity3D / RigidBody6Dof::angular_vel (PHY-004)",
    ),
    (
        MigrationDomain::AvianPhysics,
        "CollisionLayers",
        "monorok_physics::CollisionLayers { memberships, filters } (PHY-005)",
    ),
    (
        MigrationDomain::AvianPhysics,
        "Sensor",
        "monorok_physics::Sensor + CollisionEvent::{Started, Persisting, Ended} (PHY-005)",
    ),
    (
        MigrationDomain::AvianPhysics,
        "SpatialQuery",
        "physics.cast_ray_filtered / cast_shape_filtered / aabb_intersections (PHY-006)",
    ),
    (
        MigrationDomain::AvianPhysics,
        "RevoluteJoint",
        "JointConstraint::Revolute { axis, min_angle, max_angle, motor_vel } (PHY-006)",
    ),
    (
        MigrationDomain::BevySolariRender,
        "SolariPlugin",
        "RenderTier::HighEnd + Vulkan13Device::render_hardware_rt_scene + SvgfDenoiser (REN-H06)",
    ),
    (
        MigrationDomain::BevySolariRender,
        "RaytracingMesh3d",
        "GpuRtMeshAsset + AccelStructureManager BLAS/TLAS (REN-H05, REN-H06)",
    ),
    (
        MigrationDomain::BevySolariRender,
        "Tonemapping::AgX",
        "TonemapOperator::AgX + PostProcessStack (REN-004, REN-M07)",
    ),
];

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), CliError> {
    let entries = fs::read_dir(dir).map_err(|e| CliError::Io {
        path: dir.display().to_string(),
        detail: e.to_string(),
    })?;
    let mut sorted: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    sorted.sort();
    for p in sorted {
        if p.is_dir() {
            let name = p.file_name().unwrap_or_default().to_string_lossy();
            if name != "target" && name != ".git" && name != "node_modules" {
                collect_rs_files(&p, out)?;
            }
        } else if p.extension().and_then(|s| s.to_str()) == Some("rs") {
            out.push(p);
        }
    }
    Ok(())
}

/// Scans a Bevy + Solari + Avian Rust directory and optionally emits a migration report and
/// Monorok plugin stub into `out_scaffold_dir` (`D-014`, `TOOL-002`).
///
/// # Errors
/// Returns [`CliError`] if reading `src_dir` or writing `out_scaffold_dir` fails.
pub fn scan_bevy_project_directory(
    src_dir: &Path,
    out_scaffold_dir: Option<&Path>,
) -> Result<BevyMigrationReport, CliError> {
    let mut rs_files = Vec::new();
    collect_rs_files(src_dir, &mut rs_files)?;

    let mut report = BevyMigrationReport {
        files_scanned: rs_files.len(),
        mappings: Vec::new(),
        manual_notes: Vec::new(),
    };

    for file_path in &rs_files {
        let content = fs::read_to_string(file_path).map_err(|e| CliError::Io {
            path: file_path.display().to_string(),
            detail: e.to_string(),
        })?;
        let rel = file_path
            .strip_prefix(src_dir)
            .unwrap_or(file_path)
            .to_string_lossy()
            .replace('\\', "/");

        for (line_idx, line) in content.lines().enumerate() {
            for &(domain, pat, replacement) in MIGRATION_RULES {
                if line.contains(pat) {
                    report.mappings.push(MappedConstruct {
                        source_file: rel.clone(),
                        line: line_idx + 1,
                        domain,
                        legacy_pattern: pat,
                        monorok_equivalent: replacement,
                    });
                }
            }
            if line.contains("#[derive(ShaderType)]") || line.contains("AsBindGroup") {
                report.manual_notes.push(format!(
                    "`{rel}:{}` uses custom WGSL `AsBindGroup`/`ShaderType`; port shader module to Slang (`.slang`) or author a `MaterialGraph` (`SHD-001`, `SHD-006`).",
                    line_idx + 1
                ));
            }
        }
    }

    if let Some(out_dir) = out_scaffold_dir {
        let md = report.format_markdown_report();
        let stub = report.emit_monorok_plugin_stub("MigratedGamePlugin");
        write_checked(&out_dir.join("MIGRATION_REPORT.md"), md.as_bytes())?;
        write_checked(&out_dir.join("src/migrated_plugin.rs"), stub.as_bytes())?;
    }

    Ok(report)
}
