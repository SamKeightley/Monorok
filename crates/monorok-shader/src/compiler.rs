//! Slang shader compiler discovery, include-aware hashing, parallel compilation, and disk cache I/O.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use monorok_core::Fnv64Hasher;

use crate::cache::{
    cache_file_is_owner_private, decode_disk_cache_entries, restrict_cache_permissions,
    sanitize_shader_entry_point, CacheKey,
};
use crate::reflection::{CompiledShaderBlob, ShaderError, ShaderStage, ShaderTarget, SPIRV_MAGIC};

/// Discovers `slangc`, compiles `.slang` modules into SPIR-V/DXIL/MSL, and caches results (`SHD-001`..`SHD-003`).
#[derive(Clone, Debug)]
pub struct SlangCompiler {
    slangc_path: Option<PathBuf>,
    pub(crate) cache: BTreeMap<CacheKey, CompiledShaderBlob>,
    cache_hits: u64,
}

impl Default for SlangCompiler {
    fn default() -> Self {
        Self::discover()
    }
}

/// Descriptor for one shader entry-point compilation passed to [`SlangCompiler::compile_files_parallel`].
#[derive(Clone, Copy, Debug)]
pub struct ShaderCompileRequest<'a> {
    pub shader_file: &'a Path,
    pub include_dir: Option<&'a Path>,
    pub entry_point: &'a str,
    pub stage: ShaderStage,
    pub target: ShaderTarget,
}

impl SlangCompiler {
    /// Locates `slangc` via `SLANGC`, `VULKAN_SDK/Bin`, common Windows Vulkan SDK roots, or `PATH`.
    #[must_use]
    pub fn discover() -> Self {
        let mut candidates: Vec<PathBuf> = Vec::new();
        if let Ok(explicit) = std::env::var("SLANGC") {
            candidates.push(PathBuf::from(explicit));
        }
        if let Ok(vk_sdk) = std::env::var("VULKAN_SDK") {
            candidates.push(Path::new(&vk_sdk).join("Bin").join("slangc.exe"));
            candidates.push(Path::new(&vk_sdk).join("bin").join("slangc"));
        }
        if let Ok(entries) = std::fs::read_dir("C:\\VulkanSDK") {
            for entry in entries.flatten() {
                let bin = entry.path().join("Bin").join("slangc.exe");
                if bin.is_file() {
                    candidates.push(bin);
                }
            }
        }
        candidates.push(PathBuf::from("slangc"));

        let resolved = candidates.into_iter().find(|candidate| {
            Command::new(candidate).arg("-v").output().is_ok_and(|out| {
                out.status.success() || !out.stderr.is_empty() || !out.stdout.is_empty()
            })
        });

        Self {
            slangc_path: resolved,
            cache: BTreeMap::new(),
            cache_hits: 0,
        }
    }

    /// Fast discovery path that avoids spawning `slangc -v` when an explicit SDK binary file
    /// exists on disk (`GPU-011` instant startup when serving warm disk shader caches).
    #[must_use]
    pub fn discover_fast() -> Self {
        let mut file_candidates: Vec<PathBuf> = Vec::new();
        if let Ok(explicit) = std::env::var("SLANGC") {
            file_candidates.push(PathBuf::from(explicit));
        }
        if let Ok(vk_sdk) = std::env::var("VULKAN_SDK") {
            file_candidates.push(Path::new(&vk_sdk).join("Bin").join("slangc.exe"));
            file_candidates.push(Path::new(&vk_sdk).join("bin").join("slangc"));
        }
        if let Ok(entries) = std::fs::read_dir("C:\\VulkanSDK") {
            for entry in entries.flatten() {
                let bin = entry.path().join("Bin").join("slangc.exe");
                if bin.is_file() {
                    file_candidates.push(bin);
                }
            }
        }
        if let Some(found) = file_candidates.into_iter().find(|p| p.is_file()) {
            return Self {
                slangc_path: Some(found),
                cache: BTreeMap::new(),
                cache_hits: 0,
            };
        }
        Self::discover()
    }

    #[must_use]
    pub const fn is_available(&self) -> bool {
        self.slangc_path.is_some()
    }

    #[must_use]
    pub const fn cache_hits(&self) -> u64 {
        self.cache_hits
    }

    pub(crate) fn hash_shader_with_includes(
        src_bytes: &[u8],
        shader_file: &Path,
        include_dir: Option<&Path>,
    ) -> u64 {
        let mut hasher = Fnv64Hasher::new();
        hasher.write_bytes(src_bytes);
        let search_dir = include_dir.or_else(|| shader_file.parent());
        if let Some(inc) = search_dir {
            let common_path = inc.join("common.slang");
            if shader_file.file_name() != Some(std::ffi::OsStr::new("common.slang")) {
                if let Ok(common_bytes) = std::fs::read(&common_path) {
                    hasher.write_bytes(&common_bytes);
                }
            }
            let modules_dir = inc.join("modules");
            if let Ok(entries) = std::fs::read_dir(&modules_dir) {
                let mut mod_paths: Vec<PathBuf> = entries
                    .filter_map(Result::ok)
                    .map(|e| e.path())
                    .filter(|p| p.extension() == Some(std::ffi::OsStr::new("slang")))
                    .collect();
                mod_paths.sort();
                for mp in mod_paths {
                    if let Ok(mod_bytes) = std::fs::read(&mp) {
                        hasher.write_str(&mp.file_name().unwrap_or_default().to_string_lossy());
                        hasher.write_bytes(&mod_bytes);
                    }
                }
            }
        }
        hasher.finish()
    }

    /// Compiles `shader_file` for `entry_point` and `target`, returning a cached blob if source
    /// bytes have not changed (`GPU-011`, `SHD-002`, `SHD-003`).
    ///
    /// # Errors
    /// Returns [`ShaderError`] if `slangc` is unavailable, IO fails, or shader syntax/types fail check.
    pub fn compile_file(
        &mut self,
        shader_file: &Path,
        include_dir: Option<&Path>,
        entry_point: &str,
        stage: ShaderStage,
        target: ShaderTarget,
    ) -> Result<CompiledShaderBlob, ShaderError> {
        let entry_owned = sanitize_shader_entry_point(entry_point);
        let entry_point = entry_owned.as_str();
        let src_bytes = std::fs::read(shader_file).map_err(|e| ShaderError::IoFailure {
            path: shader_file.display().to_string(),
            detail: e.to_string(),
        })?;

        let source_fnv64 = Self::hash_shader_with_includes(&src_bytes, shader_file, include_dir);

        let key = CacheKey {
            source_fnv64,
            entry_point: entry_point.to_string(),
            target,
        };
        if let Some(cached) = self.cache.get(&key) {
            self.cache_hits += 1;
            return Ok(cached.clone());
        }

        let slangc = self
            .slangc_path
            .as_ref()
            .ok_or(ShaderError::CompilerNotFound)?;

        let temp_out = std::env::temp_dir().join(format!(
            "monorok_shader_{source_fnv64:016x}_{entry_point}.bin"
        ));

        let mut cmd = Command::new(slangc);
        cmd.arg(shader_file)
            .arg("-target")
            .arg(target.slang_target_flag())
            .arg("-entry")
            .arg(entry_point)
            .arg("-stage")
            .arg(stage.slang_stage_flag())
            .arg("-o")
            .arg(&temp_out);
        if target == ShaderTarget::Spirv1_5 {
            cmd.arg("-fvk-use-entrypoint-name");
        } else if target == ShaderTarget::DxilSm6_6 {
            cmd.arg("-profile").arg("sm_6_5");
        }

        if let Some(inc) = include_dir {
            cmd.arg("-I").arg(inc);
        }

        let output = cmd.output().map_err(|e| ShaderError::IoFailure {
            path: slangc.display().to_string(),
            detail: e.to_string(),
        })?;

        if !output.status.success() {
            return Err(ShaderError::CompilationFailed {
                file: shader_file.display().to_string(),
                entry: entry_point.to_string(),
                stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
            });
        }

        let bytecode = std::fs::read(&temp_out).map_err(|e| ShaderError::IoFailure {
            path: temp_out.display().to_string(),
            detail: e.to_string(),
        })?;
        let _ = std::fs::remove_file(&temp_out);

        if target == ShaderTarget::Spirv1_5 {
            if bytecode.len() < 4 {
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

        let blob = CompiledShaderBlob {
            entry_point: entry_point.to_string(),
            target,
            stage,
            source_fnv64,
            reload_generation: 1,
            bytecode,
        };
        self.cache.insert(key, blob.clone());
        Ok(blob)
    }

    /// Compiles a batch of shader entry points, reading and hashing each distinct source file once
    /// and running `slangc` for cache misses concurrently across a bounded worker pool.
    #[allow(clippy::too_many_lines)]
    pub fn compile_files_parallel(
        &mut self,
        requests: &[ShaderCompileRequest<'_>],
    ) -> Vec<Result<CompiledShaderBlob, ShaderError>> {
        struct MissJob<'a> {
            index: usize,
            req: ShaderCompileRequest<'a>,
            key: CacheKey,
            source_fnv64: u64,
        }
        let mut results: Vec<Option<Result<CompiledShaderBlob, ShaderError>>> =
            (0..requests.len()).map(|_| None).collect();
        if requests.is_empty() {
            return Vec::new();
        }

        // Hash each distinct (shader_file, include_dir) once across all entry points.
        let mut file_hashes: BTreeMap<(PathBuf, Option<PathBuf>), Result<u64, String>> =
            BTreeMap::new();
        let mut misses: Vec<MissJob<'_>> = Vec::new();

        for (index, &req) in requests.iter().enumerate() {
            let entry_owned = sanitize_shader_entry_point(req.entry_point);
            let file_key = (
                req.shader_file.to_path_buf(),
                req.include_dir.map(Path::to_path_buf),
            );
            let hash_res = file_hashes.entry(file_key).or_insert_with(|| {
                let src_bytes = std::fs::read(req.shader_file).map_err(|e| e.to_string())?;
                Ok(Self::hash_shader_with_includes(
                    &src_bytes,
                    req.shader_file,
                    req.include_dir,
                ))
            });
            let source_fnv64 = match hash_res {
                Ok(h) => *h,
                Err(detail) => {
                    results[index] = Some(Err(ShaderError::IoFailure {
                        path: req.shader_file.display().to_string(),
                        detail: detail.clone(),
                    }));
                    continue;
                }
            };
            let key = CacheKey {
                source_fnv64,
                entry_point: entry_owned,
                target: req.target,
            };
            if let Some(cached) = self.cache.get(&key) {
                self.cache_hits += 1;
                results[index] = Some(Ok(cached.clone()));
            } else {
                misses.push(MissJob {
                    index,
                    req,
                    key,
                    source_fnv64,
                });
            }
        }

        if !misses.is_empty() {
            let Some(slangc) = self.slangc_path.clone() else {
                for job in misses {
                    results[job.index] = Some(Err(ShaderError::CompilerNotFound));
                }
                return results
                    .into_iter()
                    .map(|r| r.unwrap_or(Err(ShaderError::CompilerNotFound)))
                    .collect();
            };

            let worker_count = std::thread::available_parallelism()
                .map_or(4, std::num::NonZeroUsize::get)
                .clamp(1, 8)
                .min(misses.len());
            let cursor = std::sync::atomic::AtomicUsize::new(0);
            let pid = std::process::id();
            let miss_results: Vec<
                std::sync::Mutex<Option<Result<CompiledShaderBlob, ShaderError>>>,
            > = (0..misses.len())
                .map(|_| std::sync::Mutex::new(None))
                .collect();

            std::thread::scope(|scope| {
                for _ in 0..worker_count {
                    scope.spawn(|| loop {
                        let mi = cursor.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if mi >= misses.len() {
                            break;
                        }
                        let job = &misses[mi];
                        let entry_point = job.key.entry_point.as_str();
                        let temp_out = std::env::temp_dir().join(format!(
                            "monorok_shader_{pid}_{mi}_{:016x}_{entry_point}.bin",
                            job.source_fnv64
                        ));
                        let mut cmd = Command::new(&slangc);
                        cmd.arg(job.req.shader_file)
                            .arg("-target")
                            .arg(job.req.target.slang_target_flag())
                            .arg("-entry")
                            .arg(entry_point)
                            .arg("-stage")
                            .arg(job.req.stage.slang_stage_flag())
                            .arg("-o")
                            .arg(&temp_out);
                        if job.req.target == ShaderTarget::Spirv1_5 {
                            cmd.arg("-fvk-use-entrypoint-name");
                        } else if job.req.target == ShaderTarget::DxilSm6_6 {
                            cmd.arg("-profile").arg("sm_6_5");
                        }
                        if let Some(inc) = job.req.include_dir {
                            cmd.arg("-I").arg(inc);
                        }
                        let outcome = match cmd.output() {
                            Err(e) => Err(ShaderError::IoFailure {
                                path: slangc.display().to_string(),
                                detail: e.to_string(),
                            }),
                            Ok(output) if !output.status.success() => {
                                Err(ShaderError::CompilationFailed {
                                    file: job.req.shader_file.display().to_string(),
                                    entry: entry_point.to_string(),
                                    stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
                                })
                            }
                            Ok(_) => match std::fs::read(&temp_out) {
                                Err(e) => Err(ShaderError::IoFailure {
                                    path: temp_out.display().to_string(),
                                    detail: e.to_string(),
                                }),
                                Ok(bytecode) => {
                                    let _ = std::fs::remove_file(&temp_out);
                                    if job.req.target == ShaderTarget::Spirv1_5 {
                                        if bytecode.len() < 4 {
                                            Err(ShaderError::InvalidSpirvHeader {
                                                byte_len: bytecode.len(),
                                            })
                                        } else {
                                            let magic = u32::from_le_bytes([
                                                bytecode[0],
                                                bytecode[1],
                                                bytecode[2],
                                                bytecode[3],
                                            ]);
                                            if magic == SPIRV_MAGIC {
                                                Ok(CompiledShaderBlob {
                                                    entry_point: entry_point.to_string(),
                                                    target: job.req.target,
                                                    stage: job.req.stage,
                                                    source_fnv64: job.source_fnv64,
                                                    reload_generation: 1,
                                                    bytecode,
                                                })
                                            } else {
                                                Err(ShaderError::InvalidSpirvHeader {
                                                    byte_len: bytecode.len(),
                                                })
                                            }
                                        }
                                    } else {
                                        Ok(CompiledShaderBlob {
                                            entry_point: entry_point.to_string(),
                                            target: job.req.target,
                                            stage: job.req.stage,
                                            source_fnv64: job.source_fnv64,
                                            reload_generation: 1,
                                            bytecode,
                                        })
                                    }
                                }
                            },
                        };
                        if let Ok(mut guard) = miss_results[mi].lock() {
                            *guard = Some(outcome);
                        }
                    });
                }
            });

            for (job, slot) in misses.into_iter().zip(miss_results) {
                let res = slot
                    .into_inner()
                    .ok()
                    .flatten()
                    .unwrap_or(Err(ShaderError::CompilerNotFound));
                if let Ok(ref blob) = res {
                    self.cache.insert(job.key, blob.clone());
                }
                results[job.index] = Some(res);
            }
        }

        results
            .into_iter()
            .map(|r| r.unwrap_or(Err(ShaderError::CompilerNotFound)))
            .collect()
    }

    /// Compiles generated in-memory `.slang` source (e.g. from [`crate::MaterialGraph`]) into target bytecode (`SHD-006`).
    ///
    /// # Errors
    /// Returns [`ShaderError`] if `slangc` is missing, temporary IO fails, or compilation fails.
    pub fn compile_source(
        &mut self,
        virtual_name: &str,
        slang_source: &str,
        include_dir: Option<&Path>,
        entry_point: &str,
        stage: ShaderStage,
        target: ShaderTarget,
    ) -> Result<CompiledShaderBlob, ShaderError> {
        let mut hasher = Fnv64Hasher::new();
        hasher.write_str(virtual_name);
        hasher.write_str(slang_source);
        let digest = hasher.finish();
        let temp_src = std::env::temp_dir().join(format!("monorok_gen_{digest:016x}.slang"));
        std::fs::write(&temp_src, slang_source).map_err(|e| ShaderError::IoFailure {
            path: temp_src.display().to_string(),
            detail: e.to_string(),
        })?;
        let res = self.compile_file(&temp_src, include_dir, entry_point, stage, target);
        let _ = std::fs::remove_file(&temp_src);
        res
    }

    /// Persists all cached shader/PSO blobs to disk keyed by `(vendor_id, device_id, driver_version)`
    /// with FNV-64 integrity verification (`GPU-011`).
    ///
    /// # Errors
    /// Returns [`ShaderError::IoFailure`] if writing the cache file fails.
    pub fn save_disk_cache(
        &self,
        cache_dir: &Path,
        vendor_id: u32,
        device_id: u32,
        driver_version: u32,
    ) -> Result<PathBuf, ShaderError> {
        std::fs::create_dir_all(cache_dir).map_err(|e| ShaderError::IoFailure {
            path: cache_dir.display().to_string(),
            detail: e.to_string(),
        })?;
        let file_path = cache_dir.join(format!(
            "pso_cache_{vendor_id:04x}_{device_id:04x}_{driver_version:08x}.mrkpso"
        ));

        let mut payload = Vec::new();
        payload.extend_from_slice(b"MPSO");
        payload.extend_from_slice(&vendor_id.to_le_bytes());
        payload.extend_from_slice(&device_id.to_le_bytes());
        payload.extend_from_slice(&driver_version.to_le_bytes());
        payload.extend_from_slice(&(self.cache.len() as u32).to_le_bytes());

        for blob in self.cache.values() {
            payload.extend_from_slice(&blob.source_fnv64.to_le_bytes());
            let target_id: u8 = match blob.target {
                ShaderTarget::Spirv1_5 => 0,
                ShaderTarget::DxilSm6_6 => 1,
                ShaderTarget::MetalMsl => 2,
            };
            let stage_id: u8 = match blob.stage {
                ShaderStage::Vertex => 0,
                ShaderStage::Fragment => 1,
                ShaderStage::Compute => 2,
                ShaderStage::Mesh => 3,
                ShaderStage::RayGen => 4,
            };
            payload.push(target_id);
            payload.push(stage_id);
            let ep_bytes = blob.entry_point.as_bytes();
            payload.extend_from_slice(&(ep_bytes.len() as u16).to_le_bytes());
            payload.extend_from_slice(ep_bytes);
            payload.extend_from_slice(&(blob.bytecode.len() as u32).to_le_bytes());
            payload.extend_from_slice(&blob.bytecode);
        }

        let mut hasher = Fnv64Hasher::new();
        hasher.write_bytes(&payload);
        payload.extend_from_slice(&hasher.finish().to_le_bytes());

        std::fs::write(&file_path, &payload).map_err(|e| ShaderError::IoFailure {
            path: file_path.display().to_string(),
            detail: e.to_string(),
        })?;
        restrict_cache_permissions(cache_dir, &file_path);
        Ok(file_path)
    }

    /// Loads a PCI/driver-keyed shader cache from disk (`GPU-011`), returning the number of restored blobs.
    ///
    /// # Errors
    /// Returns [`ShaderError::IoFailure`] or [`ShaderError::InvalidSpirvHeader`] if reading,
    /// GPU/driver header verification, FNV-64 checksum, entry framing, or SPIR-V validation fails.
    pub fn load_disk_cache(
        &mut self,
        cache_dir: &Path,
        vendor_id: u32,
        device_id: u32,
        driver_version: u32,
    ) -> Result<usize, ShaderError> {
        let file_path = cache_dir.join(format!(
            "pso_cache_{vendor_id:04x}_{device_id:04x}_{driver_version:08x}.mrkpso"
        ));
        if !file_path.is_file() {
            return Ok(0);
        }
        if !cache_file_is_owner_private(&file_path) {
            return Ok(0);
        }
        let bytes = std::fs::read(&file_path).map_err(|e| ShaderError::IoFailure {
            path: file_path.display().to_string(),
            detail: e.to_string(),
        })?;
        if bytes.len() < 28 || &bytes[0..4] != b"MPSO" {
            return Err(ShaderError::IoFailure {
                path: file_path.display().to_string(),
                detail: "corrupt MPSO header".to_string(),
            });
        }
        let body_end = bytes.len() - 8;
        let mut expected_bytes = [0u8; 8];
        expected_bytes.copy_from_slice(&bytes[body_end..]);
        let expected_hash = u64::from_le_bytes(expected_bytes);
        let mut hasher = Fnv64Hasher::new();
        hasher.write_bytes(&bytes[..body_end]);
        if hasher.finish() != expected_hash {
            return Err(ShaderError::IoFailure {
                path: file_path.display().to_string(),
                detail: "MPSO FNV-64 checksum mismatch".to_string(),
            });
        }

        let stored_vendor = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        let stored_device = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        let stored_driver = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        if stored_vendor != vendor_id
            || stored_device != device_id
            || stored_driver != driver_version
        {
            return Err(ShaderError::IoFailure {
                path: file_path.display().to_string(),
                detail: format!(
                    "MPSO GPU/driver header mismatch (stored {stored_vendor:04x}:{stored_device:04x}:{stored_driver:08x}, expected {vendor_id:04x}:{device_id:04x}:{driver_version:08x})"
                ),
            });
        }

        let count = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]) as usize;
        let decoded = decode_disk_cache_entries(&file_path, &bytes[20..body_end], count)?;
        let loaded = decoded.len();
        for (key, blob) in decoded {
            self.cache.insert(key, blob);
        }
        Ok(loaded)
    }
}
