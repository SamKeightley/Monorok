#![forbid(unsafe_code)]
//! `monorok-cli`: Command-line project scaffolder (`new`), incremental `.mrk` asset & Slang
//! shader cooker (`cook`), API schema binding generator (`verify-schemas`), and `SPEC.md` §2.2
//! performance budget benchmark suite (`bench`) (`TOOL-001`, `TOOL-002`, `BUD-005`, `BUD-008`, `SCR-010`).

pub mod bench;
pub mod commands;
pub mod flight;
pub mod migrate_bevy;
pub mod schemas;
pub mod studio;
pub mod studio_ctl;

pub use bench::{
    run_budget_benchmarks, run_gpu_benchmarks, BudgetBenchmarkReport, GpuBenchmarkReport,
};
pub use commands::{
    cook_directory, encode_audio_stream_bank_payload, load_cook_manifest, package_cooked_directory,
    save_cook_manifest, scaffold_project, CookSummary, COOK_MANIFEST_FILENAME,
};
pub use flight::{
    compile_encounter_to_file, inspect_flight_capsule, minimize_flight_capsule, prove_scene_file,
    verify_deterministic_replay,
};
pub use migrate_bevy::{
    scan_bevy_project_directory, BevyMigrationReport, MappedConstruct, MigrationDomain,
};
pub use schemas::{check_schema_bindings, generate_schema_bindings};
pub use studio::run_studio_window;
pub use studio_ctl::run_studio_ctl;

use std::error::Error;
use std::fmt;
use std::fs;
use std::path::Path;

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

#[cfg(test)]
mod tests;
