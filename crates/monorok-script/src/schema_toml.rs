//! Clean-room parser for `api/engine.schema.toml` (`SPEC.md SCR-002`), ensuring `.d.luau`,
//! C# P/Invoke, WebAssembly `WIT`, and Markdown docs are driven from a single TOML source.

use crate::{EngineApiSchema, SchemaFunction};

fn unquote(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.len() >= 2 && trimmed.starts_with('"') && trimmed.ends_with('"') {
        trimmed[1..trimmed.len() - 1].to_string()
    } else {
        trimmed.to_string()
    }
}

fn parse_string_array(raw: &str) -> Vec<(String, String)> {
    let trimmed = raw.trim();
    let Some(inner) = trimmed.strip_prefix('[').and_then(|s| s.strip_suffix(']')) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for item in inner.split(',') {
        let entry = unquote(item);
        if entry.is_empty() {
            continue;
        }
        if let Some((param, ty)) = entry.split_once(':') {
            out.push((param.trim().to_string(), ty.trim().to_string()));
        }
    }
    out
}

/// Parses `api/engine.schema.toml` text into an [`EngineApiSchema`] (`SCR-002`).
#[must_use]
pub fn parse_engine_schema_toml(src: &str) -> EngineApiSchema {
    let mut version = "1.0.0".to_string();
    let mut functions = Vec::new();
    let mut in_func = false;
    let mut cur = SchemaFunction {
        module: String::new(),
        name: String::new(),
        params: Vec::new(),
        return_type: String::new(),
        is_bulk: false,
        doc: String::new(),
    };

    for raw_line in src.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line == "[[functions]]" {
            if in_func && !cur.name.is_empty() {
                functions.push(cur.clone());
            }
            in_func = true;
            cur = SchemaFunction {
                module: String::new(),
                name: String::new(),
                params: Vec::new(),
                return_type: String::new(),
                is_bulk: false,
                doc: String::new(),
            };
            continue;
        }
        if line.starts_with("[[") {
            if in_func && !cur.name.is_empty() {
                functions.push(cur.clone());
            }
            in_func = false;
            continue;
        }
        let Some((key, val)) = line.split_once('=') else {
            continue;
        };
        let k = key.trim();
        let v = val.trim();
        if !in_func {
            if k == "schema_version" {
                version = unquote(v);
            }
            continue;
        }
        match k {
            "module" => cur.module = unquote(v),
            "name" => cur.name = unquote(v),
            "params" => cur.params = parse_string_array(v),
            "returns" => cur.return_type = unquote(v),
            "bulk" => cur.is_bulk = v == "true",
            "doc" => cur.doc = unquote(v),
            _ => {}
        }
    }

    if in_func && !cur.name.is_empty() {
        functions.push(cur);
    }

    EngineApiSchema { version, functions }
}
