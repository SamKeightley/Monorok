//! Schema binding generation and drift verification (`SCR-002`, `SCR-009`, `SCR-012`, `SCR-013`).

use std::fs;
use std::path::{Path, PathBuf};

use monorok_script::EngineApiSchema;

use crate::{write_checked, CliError};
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
