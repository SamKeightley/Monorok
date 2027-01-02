//! Per-user private disk cache helpers and MPSO binary cache decoding (GPU-011).

use std::path::Path;

use crate::reflection::{CompiledShaderBlob, ShaderError, ShaderStage, ShaderTarget, SPIRV_MAGIC};

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct CacheKey {
    pub(crate) source_fnv64: u64,
    pub(crate) entry_point: String,
    pub(crate) target: ShaderTarget,
}

#[must_use]
pub fn sanitize_shader_entry_point(entry_point: &str) -> String {
    let mut out = String::with_capacity(entry_point.len());
    for b in entry_point.bytes() {
        if b.is_ascii_alphanumeric() || b == b'_' {
            out.push(b as char);
        }
    }
    if out.is_empty() {
        out.push_str("main");
    }
    out
}

/// Per-user shader cache directory. Avoids the world-readable system temp directory.
#[must_use]
pub fn user_private_shader_cache_dir() -> std::path::PathBuf {
    if let Some(local) = std::env::var_os("LOCALAPPDATA") {
        return std::path::PathBuf::from(local)
            .join("monorok")
            .join("shader-cache");
    }
    if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME") {
        return std::path::PathBuf::from(xdg)
            .join("monorok")
            .join("shader-cache");
    }
    if let Some(home) = std::env::var_os("HOME") {
        return std::path::PathBuf::from(home)
            .join(".cache")
            .join("monorok")
            .join("shader-cache");
    }
    std::env::temp_dir().join("monorok-shader-cache-private")
}

pub(crate) fn restrict_cache_permissions(dir: &std::path::Path, file: &std::path::Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700));
        let _ = std::fs::set_permissions(file, std::fs::Permissions::from_mode(0o600));
    }
    #[cfg(not(unix))]
    {
        let _ = (dir, file);
    }
}

pub(crate) fn cache_file_is_owner_private(file: &std::path::Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        match std::fs::metadata(file) {
            Ok(meta) => meta.permissions().mode() & 0o077 == 0,
            Err(_) => false,
        }
    }
    #[cfg(not(unix))]
    {
        let _ = file;
        true
    }
}

pub(crate) fn decode_disk_cache_entries(
    file_path: &Path,
    body: &[u8],
    count: usize,
) -> Result<Vec<(CacheKey, CompiledShaderBlob)>, ShaderError> {
    let mut pos = 0usize;
    let body_end = body.len();
    let mut decoded = Vec::new();
    let make_io_err = |detail: String| ShaderError::IoFailure {
        path: file_path.display().to_string(),
        detail,
    };

    for _ in 0..count {
        if body_end - pos < 12 {
            return Err(make_io_err("truncated MPSO entry header".to_string()));
        }
        let mut fnv_b = [0u8; 8];
        fnv_b.copy_from_slice(&body[pos..pos + 8]);
        let source_fnv64 = u64::from_le_bytes(fnv_b);
        let target = match body[pos + 8] {
            0 => ShaderTarget::Spirv1_5,
            1 => ShaderTarget::DxilSm6_6,
            2 => ShaderTarget::MetalMsl,
            other => {
                return Err(make_io_err(format!(
                    "corrupt MPSO entry: unknown shader target id {other}"
                )));
            }
        };
        let stage = match body[pos + 9] {
            0 => ShaderStage::Vertex,
            1 => ShaderStage::Fragment,
            2 => ShaderStage::Compute,
            3 => ShaderStage::Mesh,
            4 => ShaderStage::RayGen,
            other => {
                return Err(make_io_err(format!(
                    "corrupt MPSO entry: unknown shader stage id {other}"
                )));
            }
        };
        let ep_len = u16::from_le_bytes([body[pos + 10], body[pos + 11]]) as usize;
        pos += 12;
        if body_end - pos < ep_len.saturating_add(4) {
            return Err(make_io_err("truncated MPSO entry point".to_string()));
        }
        let entry_point = std::str::from_utf8(&body[pos..pos + ep_len])
            .map_err(|_| make_io_err("corrupt MPSO entry: invalid UTF-8 entry point".to_string()))?
            .to_string();
        pos += ep_len;
        let bc_len =
            u32::from_le_bytes([body[pos], body[pos + 1], body[pos + 2], body[pos + 3]]) as usize;
        pos += 4;
        if body_end - pos < bc_len {
            return Err(make_io_err("truncated MPSO bytecode payload".to_string()));
        }
        let bytecode = body[pos..pos + bc_len].to_vec();
        pos += bc_len;

        if target == ShaderTarget::Spirv1_5 {
            if bytecode.len() < 4 || bytecode.len() % 4 != 0 {
                return Err(ShaderError::InvalidSpirvHeader {
                    byte_len: bytecode.len(),
                });
            }
            let magic = u32::from_le_bytes([bytecode[0], bytecode[1], bytecode[2], bytecode[3]]);
            if magic != SPIRV_MAGIC {
                return Err(ShaderError::InvalidSpirvHeader {
                    byte_len: bytecode.len(),
                });
            }
        }

        let key = CacheKey {
            source_fnv64,
            entry_point: entry_point.clone(),
            target,
        };
        decoded.push((
            key,
            CompiledShaderBlob {
                entry_point,
                target,
                stage,
                source_fnv64,
                reload_generation: 1,
                bytecode,
            },
        ));
    }

    if pos != body_end {
        return Err(make_io_err(
            "corrupt MPSO trailing bytes after entry table".to_string(),
        ));
    }
    Ok(decoded)
}
