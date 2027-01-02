#![forbid(unsafe_code)]
//! `monorok-shader`: Slang shader compilation driver (`SHD-001`..`SHD-003`), persistent
//! bytecode cache (`GPU-011`), shared CPU/GPU `#[repr(C)]` constant-buffer layout contracts
//! (`SHD-004`), specialization flags (`SHD-005`), and data-driven PBR materials (`SHD-006`).

pub mod material_graph;

pub use material_graph::{MaterialGraph, MaterialGraphError, MaterialNode, MaterialNodeId};

use std::collections::BTreeMap;
use std::error::Error;
use std::fmt;
use std::mem::{align_of, size_of};
use std::path::{Path, PathBuf};
use std::process::Command;

use monorok_core::{Fnv64Hasher, Mat4, StableId, Vec3, Vec4};

/// SPIR-V little-endian magic word (`0x0723_0203`).
pub const SPIRV_MAGIC: u32 = 0x0723_0203;

/// Resolves Monorok's built-in `.slang` shader directory: prefers `./shaders` in the current
/// working directory when present, falling back to the engine's Cargo manifest checkout directory
/// so external games pulling `monorok` as a Git dependency locate all built-in shaders automatically.
#[must_use]
pub fn builtin_shaders_dir() -> PathBuf {
    let local = Path::new("shaders");
    if local.join("common.slang").is_file() {
        return local.to_path_buf();
    }
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .map_or_else(|| local.to_path_buf(), |root| root.join("shaders"))
}

// ============================================================================
// Shared CPU/GPU `#[repr(C)]` Constant & Structured Buffer Layouts (`SHD-004`)
// ============================================================================

/// Matches `struct CameraUniforms` in `shaders/common.slang` (`144` bytes, 16-byte aligned).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraUniforms {
    pub clip_from_world: Mat4,
    pub prev_clip_from_world: Mat4,
    pub camera_world_pos: Vec3,
    pub exposure_ev100: f32,
}

/// Matches `struct GpuInstanceData` in `shaders/common.slang` (`144` bytes, 16-byte aligned).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuInstanceData {
    pub world_from_local: Mat4,
    pub prev_world_from_local: Mat4,
    pub meshlet_asset_id: u32,
    pub material_slot: u32,
    pub cast_shadows: u32,
    pub pad0: u32,
}

/// Matches `struct GpuMeshletBound` in `shaders/common.slang` (`32` bytes, 16-byte aligned).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuMeshletBound {
    pub center: Vec3,
    pub radius: f32,
    pub cone_axis: Vec3,
    pub cone_cutoff_cos: f32,
}

// Static compile-time layout assertions preventing CPU/GPU struct drift (`SHD-004`).
const _: () = {
    assert!(size_of::<CameraUniforms>() == 144);
    assert!(align_of::<CameraUniforms>() == 16);
    assert!(size_of::<GpuInstanceData>() == 144);
    assert!(align_of::<GpuInstanceData>() == 16);
    assert!(size_of::<GpuMeshletBound>() == 32);
    assert!(align_of::<GpuMeshletBound>() == 16);
};

// ============================================================================
// Data-Driven PBR Material & Specialization Constants (`SHD-005`, `SHD-006`)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AlphaMode {
    Opaque,
    Mask { cutoff: f32 },
    Blend,
}

/// Bindless metallic-roughness PBR material asset (`SHD-006`, `REN-M03`).
#[derive(Clone, Debug, PartialEq)]
pub struct MaterialAsset {
    pub stable_id: StableId,
    pub name: String,
    pub base_color_factor: Vec4,
    pub metallic_factor: f32,
    pub roughness_factor: f32,
    pub emissive_lumens: Vec3,
    pub albedo_bindless_slot: u32,
    pub normal_bindless_slot: u32,
    pub orm_bindless_slot: u32,
    pub alpha_mode: AlphaMode,
    pub double_sided: bool,
}

impl MaterialAsset {
    #[must_use]
    pub fn standard_opaque(name: impl Into<String>, base_color: Vec3, roughness: f32) -> Self {
        let mat_name = name.into();
        Self {
            stable_id: StableId::from_path(&format!("material:{mat_name}")),
            name: mat_name,
            base_color_factor: Vec4::from_vec3(base_color, 1.0),
            metallic_factor: 0.0,
            roughness_factor: roughness.clamp(0.04, 1.0),
            emissive_lumens: Vec3::ZERO,
            albedo_bindless_slot: 0,
            normal_bindless_slot: 1,
            orm_bindless_slot: 2,
            alpha_mode: AlphaMode::Opaque,
            double_sided: false,
        }
    }

    /// Computes specialization constant bitmask so PSO permutations stay minimal (`SHD-005`).
    #[must_use]
    pub const fn specialization_key(&self) -> u32 {
        let alpha_bits = match self.alpha_mode {
            AlphaMode::Opaque => 0,
            AlphaMode::Mask { .. } => 1,
            AlphaMode::Blend => 2,
        };
        alpha_bits | ((self.double_sided as u32) << 2)
    }
}

// ============================================================================
// Slang Bytecode Compiler & Cache (`SHD-001`..`SHD-003`, `GPU-011`)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ShaderTarget {
    Spirv1_5,
    DxilSm6_6,
    MetalMsl,
}

impl ShaderTarget {
    #[must_use]
    pub const fn slang_target_flag(self) -> &'static str {
        match self {
            Self::Spirv1_5 => "spirv",
            Self::DxilSm6_6 => "dxil",
            Self::MetalMsl => "metal",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ShaderStage {
    Vertex,
    Fragment,
    Compute,
    Mesh,
    RayGen,
}

impl ShaderStage {
    #[must_use]
    pub const fn slang_stage_flag(self) -> &'static str {
        match self {
            Self::Vertex => "vertex",
            Self::Fragment => "fragment",
            Self::Compute => "compute",
            Self::Mesh => "mesh",
            Self::RayGen => "raygeneration",
        }
    }
}

/// Actionable shader compilation error (`GEN-010`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ShaderError {
    CompilerNotFound,
    IoFailure {
        path: String,
        detail: String,
    },
    CompilationFailed {
        file: String,
        entry: String,
        stderr: String,
    },
    InvalidSpirvHeader {
        byte_len: usize,
    },
}

impl fmt::Display for ShaderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CompilerNotFound => write!(
                f,
                "slangc compiler binary not found on PATH or VULKAN_SDK/Bin; install Slang or Vulkan SDK"
            ),
            Self::IoFailure { path, detail } => {
                write!(f, "shader file IO failed at '{path}': {detail}")
            }
            Self::CompilationFailed {
                file,
                entry,
                stderr,
            } => write!(
                f,
                "Slang compilation failed in '{file}' (entry '{entry}'):\n{stderr}"
            ),
            Self::InvalidSpirvHeader { byte_len } => write!(
                f,
                "compiled SPIR-V blob ({byte_len} bytes) lacks magic word 0x{SPIRV_MAGIC:08X}"
            ),
        }
    }
}

impl Error for ShaderError {}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct CacheKey {
    source_fnv64: u64,
    entry_point: String,
    target: ShaderTarget,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledShaderBlob {
    pub entry_point: String,
    pub target: ShaderTarget,
    pub stage: ShaderStage,
    pub source_fnv64: u64,
    pub reload_generation: u32,
    pub bytecode: Vec<u8>,
}

/// Keeps only ASCII identifier characters so an entry point cannot escape a cache path.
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

fn restrict_cache_permissions(dir: &std::path::Path, file: &std::path::Path) {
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

fn cache_file_is_owner_private(file: &std::path::Path) -> bool {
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

/// Discovers `slangc`, compiles `.slang` modules into SPIR-V/DXIL/MSL, and caches results (`SHD-001`..`SHD-003`).
#[derive(Clone, Debug)]
pub struct SlangCompiler {
    slangc_path: Option<PathBuf>,
    cache: BTreeMap<CacheKey, CompiledShaderBlob>,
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

    fn hash_shader_with_includes(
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

    /// Compiles generated in-memory `.slang` source (e.g. from [`MaterialGraph`]) into target bytecode (`SHD-006`).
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

fn decode_disk_cache_entries(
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pbr_material_specialization_key_tracks_alpha_and_sidedness() {
        let mut mat = MaterialAsset::standard_opaque("ObsidianBasalt", Vec3::splat(0.1), 0.65);
        assert_eq!(mat.specialization_key(), 0);
        mat.alpha_mode = AlphaMode::Mask { cutoff: 0.5 };
        mat.double_sided = true;
        assert_eq!(mat.specialization_key(), 0b101);
    }

    #[test]
    fn slang_compiler_compiles_engine_slang_modules_to_valid_spirv_and_caches() {
        let mut compiler = SlangCompiler::discover();
        if !compiler.is_available() {
            return;
        }
        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let shaders_dir = manifest_dir
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("shaders");

        let cull_spv = compiler
            .compile_file(
                &shaders_dir.join("visbuffer_cull.slang"),
                Some(&shaders_dir),
                "csCullMeshlets",
                ShaderStage::Compute,
                ShaderTarget::Spirv1_5,
            )
            .unwrap();
        assert!(cull_spv.bytecode.len() >= 64);

        let pbr_spv = compiler
            .compile_file(
                &shaders_dir.join("pbr_lighting.slang"),
                Some(&shaders_dir),
                "csShadePbr",
                ShaderStage::Compute,
                ShaderTarget::Spirv1_5,
            )
            .unwrap();
        assert!(pbr_spv.bytecode.len() >= 64);

        // Second compilation of unchanged source hits cache immediately (`GPU-011`).
        let _cached = compiler
            .compile_file(
                &shaders_dir.join("pbr_lighting.slang"),
                Some(&shaders_dir),
                "csShadePbr",
                ShaderStage::Compute,
                ShaderTarget::Spirv1_5,
            )
            .unwrap();
        assert_eq!(compiler.cache_hits(), 1);

        // Compile M2 `Modern`-tier Hi-Z downsample and 64-bit Visibility Buffer motion-vector shaders.
        let hiz_spv = compiler
            .compile_file(
                &shaders_dir.join("hiz_downsample.slang"),
                Some(&shaders_dir),
                "csBuildHiZMip",
                ShaderStage::Compute,
                ShaderTarget::Spirv1_5,
            )
            .unwrap();
        assert!(hiz_spv.bytecode.len() >= 64);

        let motion_spv = compiler
            .compile_file(
                &shaders_dir.join("visbuffer_motion.slang"),
                Some(&shaders_dir),
                "csResolveMotionVectors",
                ShaderStage::Compute,
                ShaderTarget::Spirv1_5,
            )
            .unwrap();
        assert!(motion_spv.bytecode.len() >= 64);

        let sky_spv = compiler
            .compile_file(
                &shaders_dir.join("sky_post.slang"),
                Some(&shaders_dir),
                "csSkyAndTonemap",
                ShaderStage::Compute,
                ShaderTarget::Spirv1_5,
            )
            .unwrap();
        assert!(sky_spv.bytecode.len() >= 64);

        for entry in [
            "csEmitCausticPhotons",
            "csPrimaryReStirGiVolumetrics",
            "csBuildLuminanceHistogram",
            "csResolveLuminanceHistogram",
            "csSvgfAtrousWavelet",
            "csSvgfTemporalAndCinematicPost",
        ] {
            let renderer_spv = compiler
                .compile_file(
                    &shaders_dir.join("pbr_gi_post.slang"),
                    Some(&shaders_dir),
                    entry,
                    ShaderStage::Compute,
                    ShaderTarget::Spirv1_5,
                )
                .unwrap();
            assert!(renderer_spv.bytecode.len() >= 64);
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn slang_compiler_compiles_material_graph_and_high_end_dag_restir_shaders() {
        let mut compiler = SlangCompiler::discover();
        if !compiler.is_available() {
            return;
        }
        let shaders_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("shaders");

        // Compile M3 node-based PBR MaterialGraph -> Slang -> SPIR-V 1.5 (`SHD-006`).
        let mut graph = MaterialGraph::new("ObsidianGilded");
        let tex = graph.add_node(MaterialNode::TextureSample {
            bindless_slot: 0,
            uv_scale: 2.0,
        });
        let gold = graph.add_node(MaterialNode::ConstantVec3(Vec3::new(1.0, 0.78, 0.34)));
        let fresnel = graph.add_node(MaterialNode::FresnelSchlick {
            f0: gold,
            power: 5.0,
        });
        let metal = graph.add_node(MaterialNode::ConstantFloat(0.85));
        let rough = graph.add_node(MaterialNode::ConstantFloat(0.25));
        let blend = graph.add_node(MaterialNode::Lerp {
            a: tex,
            b: fresnel,
            t: metal,
        });
        let emissive = graph.add_node(MaterialNode::ConstantVec3(Vec3::ZERO));
        let _out = graph.add_node(MaterialNode::PbrOutput {
            base_color: blend,
            metallic: metal,
            roughness: rough,
            emissive,
        });

        let slang_src = graph.emit_slang_shader("csEvalMaterialGraph").unwrap();
        let mat_spv = compiler
            .compile_source(
                "obsidian_gilded.slang",
                &slang_src,
                None,
                "csEvalMaterialGraph",
                ShaderStage::Compute,
                ShaderTarget::Spirv1_5,
            )
            .unwrap();
        assert!(mat_spv.bytecode.len() >= 64);

        // Compile M4 `HighEnd`-tier DAG LOD cut and ReSTIR DI/GI compute shaders (`REN-H01`..`REN-H04`).
        let dag_spv = compiler
            .compile_file(
                &shaders_dir.join("dag_lod_select.slang"),
                Some(&shaders_dir),
                "csSelectDagLod",
                ShaderStage::Compute,
                ShaderTarget::Spirv1_5,
            )
            .unwrap();
        assert!(dag_spv.bytecode.len() >= 64);

        let restir_spv = compiler
            .compile_file(
                &shaders_dir.join("restir_di_gi.slang"),
                Some(&shaders_dir),
                "csRestirResample",
                ShaderStage::Compute,
                ShaderTarget::Spirv1_5,
            )
            .unwrap();
        assert!(restir_spv.bytecode.len() >= 64);

        let entropy_spv = compiler
            .compile_file(
                &shaders_dir.join("entropy_sharc.slang"),
                Some(&shaders_dir),
                "csStepEntropySharcContinuum",
                ShaderStage::Compute,
                ShaderTarget::Spirv1_5,
            )
            .unwrap();
        assert!(entropy_spv.bytecode.len() >= 64);

        let csg_spv = compiler
            .compile_file(
                &shaders_dir.join("sparse_brick_csg.slang"),
                Some(&shaders_dir),
                "csEvaluateSparseBrickSdf",
                ShaderStage::Compute,
                ShaderTarget::Spirv1_5,
            )
            .unwrap();
        assert!(csg_spv.bytecode.len() >= 64);

        let spec_spv = compiler
            .compile_file(
                &shaders_dir.join("spectrum_transport.slang"),
                Some(&shaders_dir),
                "csEvaluateSpectrumLinks",
                ShaderStage::Compute,
                ShaderTarget::Spirv1_5,
            )
            .unwrap();
        assert!(spec_spv.bytecode.len() >= 64);

        let nlos_spv = compiler
            .compile_file(
                &shaders_dir.join("tof_nlos_lidar.slang"),
                Some(&shaders_dir),
                "csBackprojectNlosTransientGrid",
                ShaderStage::Compute,
                ShaderTarget::Spirv1_5,
            )
            .unwrap();
        assert!(nlos_spv.bytecode.len() >= 64);

        let iso_spv = compiler
            .compile_file(
                &shaders_dir.join("isomorphic_q16_field.slang"),
                Some(&shaders_dir),
                "csStepIsomorphicQ16Field",
                ShaderStage::Compute,
                ShaderTarget::Spirv1_5,
            )
            .unwrap();
        assert!(iso_spv.bytecode.len() >= 64);

        let plume_spv = compiler
            .compile_file(
                &shaders_dir.join("chemosensory_plume.slang"),
                Some(&shaders_dir),
                "csStepChemosensoryPlumeQ16",
                ShaderStage::Compute,
                ShaderTarget::Spirv1_5,
            )
            .unwrap();
        assert!(plume_spv.bytecode.len() >= 64);

        // Verify PCI/driver-keyed persistent disk PSO/shader cache (`GPU-011`).
        let temp_cache = std::env::temp_dir().join("monorok_pso_disk_cache_test");
        let _ = std::fs::remove_dir_all(&temp_cache);
        let saved_file = compiler
            .save_disk_cache(&temp_cache, 0x10DE, 0x2C05, 0x0057_4000)
            .unwrap();
        assert!(saved_file.is_file());

        let mut cold_compiler = SlangCompiler::discover();
        let restored = cold_compiler
            .load_disk_cache(&temp_cache, 0x10DE, 0x2C05, 0x0057_4000)
            .unwrap();
        assert_eq!(restored, 9);
        let _ = std::fs::remove_dir_all(&temp_cache);
    }

    #[test]
    fn entry_points_are_sanitized_and_world_readable_caches_are_ignored() {
        assert_eq!(sanitize_shader_entry_point("csShadePbr"), "csShadePbr");
        assert_eq!(sanitize_shader_entry_point("../csShadePbr"), "csShadePbr");
        assert_eq!(sanitize_shader_entry_point(".."), "main");

        let dir = std::env::temp_dir().join("monorok_cache_privacy_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut compiler = SlangCompiler::discover();
        compiler.cache.insert(
            CacheKey {
                source_fnv64: 7,
                entry_point: "csShadePbr".to_string(),
                target: ShaderTarget::Spirv1_5,
            },
            CompiledShaderBlob {
                entry_point: "csShadePbr".to_string(),
                target: ShaderTarget::Spirv1_5,
                stage: ShaderStage::Compute,
                source_fnv64: 7,
                reload_generation: 1,
                bytecode: vec![0x03, 0x02, 0x23, 0x07],
            },
        );
        let saved = compiler.save_disk_cache(&dir, 0x1002, 0x0001, 0x1).unwrap();
        assert!(saved.is_file());
        let mut cold = SlangCompiler::discover();
        assert_eq!(cold.load_disk_cache(&dir, 0x1002, 0x0001, 0x1).unwrap(), 1);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&saved, std::fs::Permissions::from_mode(0o644)).unwrap();
            let mut rejected = SlangCompiler::discover();
            assert_eq!(
                rejected.load_disk_cache(&dir, 0x1002, 0x0001, 0x1).unwrap(),
                0
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn load_disk_cache_rejects_mismatched_gpu_corrupt_entries_and_bad_spirv() {
        let dir = std::env::temp_dir().join("monorok_cache_validation_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let write_blob = |driver: u32,
                          hdr_vendor: u32,
                          count: u32,
                          target_id: u8,
                          stage_id: u8,
                          bytecode: &[u8]| {
            let mut p = Vec::new();
            p.extend_from_slice(b"MPSO");
            p.extend_from_slice(&hdr_vendor.to_le_bytes());
            p.extend_from_slice(&0x2C05u32.to_le_bytes());
            p.extend_from_slice(&driver.to_le_bytes());
            p.extend_from_slice(&count.to_le_bytes());
            p.extend_from_slice(&42u64.to_le_bytes());
            p.push(target_id);
            p.push(stage_id);
            p.extend_from_slice(&4u16.to_le_bytes());
            p.extend_from_slice(b"main");
            p.extend_from_slice(&(bytecode.len() as u32).to_le_bytes());
            p.extend_from_slice(bytecode);
            let mut hasher = Fnv64Hasher::new();
            hasher.write_bytes(&p);
            p.extend_from_slice(&hasher.finish().to_le_bytes());
            let path = dir.join(format!("pso_cache_10de_2c05_{driver:08x}.mrkpso"));
            std::fs::write(&path, &p).unwrap();
            restrict_cache_permissions(&dir, &path);
        };

        let valid_spv = SPIRV_MAGIC.to_le_bytes();
        // Mismatched GPU vendor, unknown target, unknown stage, and truncated entry count.
        let io_cases: [(u32, u32, u32, u8, u8); 4] = [
            (1, 0x1002, 1, 0, 2),
            (2, 0x10DE, 1, 99, 2),
            (3, 0x10DE, 1, 0, 99),
            (4, 0x10DE, 2, 0, 2),
        ];
        let mut c = SlangCompiler::discover();
        for (driver, hdr_vendor, count, target_id, stage_id) in io_cases {
            write_blob(driver, hdr_vendor, count, target_id, stage_id, &valid_spv);
            assert!(matches!(
                c.load_disk_cache(&dir, 0x10DE, 0x2C05, driver),
                Err(ShaderError::IoFailure { .. })
            ));
            assert!(c.cache.is_empty());
        }

        // Non-SPIR-V magic and misaligned 5-byte SPIR-V payload.
        write_blob(5, 0x10DE, 1, 0, 2, b"NOPE");
        assert!(matches!(
            c.load_disk_cache(&dir, 0x10DE, 0x2C05, 5),
            Err(ShaderError::InvalidSpirvHeader { byte_len: 4 })
        ));
        write_blob(6, 0x10DE, 1, 0, 2, &[0x03, 0x02, 0x23, 0x07, 0x00]);
        assert!(matches!(
            c.load_disk_cache(&dir, 0x10DE, 0x2C05, 6),
            Err(ShaderError::InvalidSpirvHeader { byte_len: 5 })
        ));
        assert!(c.cache.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn hash_shader_with_includes_tracks_all_module_headers() {
        let dir = std::env::temp_dir().join("monorok_shader_module_hash_test");
        let _ = std::fs::remove_dir_all(&dir);
        let mods = dir.join("modules");
        std::fs::create_dir_all(&mods).unwrap();
        let main_path = dir.join("pbr_gi_post.slang");
        let mod_a = mods.join("bsdf_disney.slang");
        let mod_b = mods.join("svgf_post.slang");
        std::fs::write(&main_path, b"// hub\n").unwrap();
        std::fs::write(&mod_a, b"float f(float x) { return x; }\n").unwrap();
        std::fs::write(&mod_b, b"float g(float x) { return x; }\n").unwrap();

        let src = std::fs::read(&main_path).unwrap();
        let h1 = SlangCompiler::hash_shader_with_includes(&src, &main_path, Some(&dir));
        let h1_implicit = SlangCompiler::hash_shader_with_includes(&src, &main_path, None);
        assert_eq!(h1, h1_implicit);

        std::fs::write(&mod_b, b"float g(float x) { return x * 2.0; }\n").unwrap();
        let h2 = SlangCompiler::hash_shader_with_includes(&src, &main_path, Some(&dir));
        assert_ne!(
            h1, h2,
            "editing any shaders/modules/*.slang must invalidate cache hash"
        );

        let mod_c = mods.join("sky_atmosphere.slang");
        std::fs::write(&mod_c, b"float s() { return 1.0; }\n").unwrap();
        let h3 = SlangCompiler::hash_shader_with_includes(&src, &main_path, Some(&dir));
        assert_ne!(
            h2, h3,
            "adding a new module header must invalidate cache hash"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn slang_compiler_compiles_wave3a_modular_aaa_and_dxil_shaders() {
        let mut compiler = SlangCompiler::discover();
        if !compiler.is_available() {
            return;
        }
        let shaders_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("shaders");

        let pbr_gi = shaders_dir.join("pbr_gi_post.slang");
        let froxel = shaders_dir.join("froxel_fog.slang");
        let froxel_rt = shaders_dir.join("froxel_fog_rt.slang");
        let skin = shaders_dir.join("gpu_skinning.slang");
        let vis64 = shaders_dir.join("modern_vis64_pbr_raster.slang");
        let ui = shaders_dir.join("ui_msdf_composite.slang");
        let xray = shaders_dir.join("xray_particles_gpu.slang");
        let dx12_rt = shaders_dir.join("dx12_rt.slang");
        let dx12_ui = shaders_dir.join("dx12_ui_composite.slang");

        let reqs = [
            // Modularized pbr_gi_post.slang + AAA passes (SPIR-V 1.5)
            ShaderCompileRequest {
                shader_file: &pbr_gi,
                include_dir: Some(&shaders_dir),
                entry_point: "csGenerateSkyLut",
                stage: ShaderStage::Compute,
                target: ShaderTarget::Spirv1_5,
            },
            ShaderCompileRequest {
                shader_file: &pbr_gi,
                include_dir: Some(&shaders_dir),
                entry_point: "csBuildClusteredLightGrid",
                stage: ShaderStage::Compute,
                target: ShaderTarget::Spirv1_5,
            },
            ShaderCompileRequest {
                shader_file: &pbr_gi,
                include_dir: Some(&shaders_dir),
                entry_point: "csSvgfTemporalReproject",
                stage: ShaderStage::Compute,
                target: ShaderTarget::Spirv1_5,
            },
            ShaderCompileRequest {
                shader_file: &pbr_gi,
                include_dir: Some(&shaders_dir),
                entry_point: "csBloomDownsampleKaris",
                stage: ShaderStage::Compute,
                target: ShaderTarget::Spirv1_5,
            },
            ShaderCompileRequest {
                shader_file: &pbr_gi,
                include_dir: Some(&shaders_dir),
                entry_point: "csBloomUpsampleDualKawase",
                stage: ShaderStage::Compute,
                target: ShaderTarget::Spirv1_5,
            },
            // Shadowed RT + non-RT Froxel Fog (SPIR-V 1.5)
            ShaderCompileRequest {
                shader_file: &froxel,
                include_dir: Some(&shaders_dir),
                entry_point: "csInjectAndTemporalFroxelFog",
                stage: ShaderStage::Compute,
                target: ShaderTarget::Spirv1_5,
            },
            ShaderCompileRequest {
                shader_file: &froxel_rt,
                include_dir: Some(&shaders_dir),
                entry_point: "csInjectAndTemporalFroxelFogRt",
                stage: ShaderStage::Compute,
                target: ShaderTarget::Spirv1_5,
            },
            ShaderCompileRequest {
                shader_file: &froxel,
                include_dir: Some(&shaders_dir),
                entry_point: "csMarchFroxelRayTransmittance",
                stage: ShaderStage::Compute,
                target: ShaderTarget::Spirv1_5,
            },
            ShaderCompileRequest {
                shader_file: &froxel,
                include_dir: Some(&shaders_dir),
                entry_point: "csCompositeFroxelAerialPerspective",
                stage: ShaderStage::Compute,
                target: ShaderTarget::Spirv1_5,
            },
            // GPU Skinning + Foliage Wind (SPIR-V 1.5)
            ShaderCompileRequest {
                shader_file: &skin,
                include_dir: Some(&shaders_dir),
                entry_point: "csSkinVertices",
                stage: ShaderStage::Compute,
                target: ShaderTarget::Spirv1_5,
            },
            ShaderCompileRequest {
                shader_file: &skin,
                include_dir: Some(&shaders_dir),
                entry_point: "csSkinVerticesBatch",
                stage: ShaderStage::Compute,
                target: ShaderTarget::Spirv1_5,
            },
            ShaderCompileRequest {
                shader_file: &skin,
                include_dir: Some(&shaders_dir),
                entry_point: "csDeformFoliageWind",
                stage: ShaderStage::Compute,
                target: ShaderTarget::Spirv1_5,
            },
            // Modern Vis64 Raster + UI MSDF (SPIR-V 1.5)
            ShaderCompileRequest {
                shader_file: &vis64,
                include_dir: Some(&shaders_dir),
                entry_point: "csClearModernVisBuffers",
                stage: ShaderStage::Compute,
                target: ShaderTarget::Spirv1_5,
            },
            ShaderCompileRequest {
                shader_file: &vis64,
                include_dir: Some(&shaders_dir),
                entry_point: "csRasterVis64Write",
                stage: ShaderStage::Compute,
                target: ShaderTarget::Spirv1_5,
            },
            ShaderCompileRequest {
                shader_file: &vis64,
                include_dir: Some(&shaders_dir),
                entry_point: "csShadeModernVis64PbrAndPost",
                stage: ShaderStage::Compute,
                target: ShaderTarget::Spirv1_5,
            },
            ShaderCompileRequest {
                shader_file: &ui,
                include_dir: Some(&shaders_dir),
                entry_point: "csBinUiTiles",
                stage: ShaderStage::Compute,
                target: ShaderTarget::Spirv1_5,
            },
            ShaderCompileRequest {
                shader_file: &ui,
                include_dir: Some(&shaders_dir),
                entry_point: "csCompositeUiAndMsdf",
                stage: ShaderStage::Compute,
                target: ShaderTarget::Spirv1_5,
            },
            // X-Ray GPU Particles (SPIR-V 1.5)
            ShaderCompileRequest {
                shader_file: &xray,
                include_dir: Some(&shaders_dir),
                entry_point: "csParticleEffectMain",
                stage: ShaderStage::Compute,
                target: ShaderTarget::Spirv1_5,
            },
            ShaderCompileRequest {
                shader_file: &xray,
                include_dir: Some(&shaders_dir),
                entry_point: "csParticleEffectChild",
                stage: ShaderStage::Compute,
                target: ShaderTarget::Spirv1_5,
            },
            ShaderCompileRequest {
                shader_file: &xray,
                include_dir: Some(&shaders_dir),
                entry_point: "csParticleExpandQuads",
                stage: ShaderStage::Compute,
                target: ShaderTarget::Spirv1_5,
            },
            // DXIL SM 6.5/6.6 cross-compilation verification
            ShaderCompileRequest {
                shader_file: &skin,
                include_dir: Some(&shaders_dir),
                entry_point: "csSkinVerticesBatch",
                stage: ShaderStage::Compute,
                target: ShaderTarget::DxilSm6_6,
            },
            ShaderCompileRequest {
                shader_file: &skin,
                include_dir: Some(&shaders_dir),
                entry_point: "csDeformFoliageWind",
                stage: ShaderStage::Compute,
                target: ShaderTarget::DxilSm6_6,
            },
            ShaderCompileRequest {
                shader_file: &dx12_rt,
                include_dir: Some(&shaders_dir),
                entry_point: "csDx12PrimaryPbrGiPost",
                stage: ShaderStage::Compute,
                target: ShaderTarget::DxilSm6_6,
            },
            ShaderCompileRequest {
                shader_file: &dx12_ui,
                include_dir: Some(&shaders_dir),
                entry_point: "csDx12CompositeUiAndMsdf",
                stage: ShaderStage::Compute,
                target: ShaderTarget::DxilSm6_6,
            },
        ];

        let compiled = compiler.compile_files_parallel(&reqs);
        for (req, res) in reqs.iter().zip(compiled) {
            let blob = res.unwrap_or_else(|e| {
                panic!(
                    "failed compiling {}::{} ({:?}): {e}",
                    req.shader_file.display(),
                    req.entry_point,
                    req.target
                )
            });
            assert!(
                blob.bytecode.len() >= 64,
                "{}::{} bytecode unexpectedly small",
                req.shader_file.display(),
                req.entry_point
            );
        }
    }

    #[test]
    fn material_graph_rejects_cycles() {
        let mut graph = MaterialGraph::new("CyclicBad");
        let a = graph.add_node(MaterialNode::Multiply {
            lhs: MaterialNodeId(1),
            rhs: MaterialNodeId(1),
        });
        let b = graph.add_node(MaterialNode::FresnelSchlick { f0: a, power: 5.0 });
        let zero = graph.add_node(MaterialNode::ConstantFloat(0.5));
        let _out = graph.add_node(MaterialNode::PbrOutput {
            base_color: b,
            metallic: zero,
            roughness: zero,
            emissive: zero,
        });
        assert_eq!(
            graph.topological_order(),
            Err(MaterialGraphError::CycleDetected(b))
        );
    }
}
