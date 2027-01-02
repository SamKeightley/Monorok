use monorok_core::{ArtStyleMode, DisplayTonemap, WeatherMode};
use monorok_math::Vec3;

use super::EngineAssetStore;

/// Complete renderer camera, sunlight, physical volumetric atmosphere, live GPU weather, and cinematic
/// post-processing environment (`API-004`, `REN-M07`, `REN-M08`).
#[derive(Clone, Copy, Debug, PartialEq)]
#[allow(clippy::struct_excessive_bools)]
pub struct SceneEnvironment {
    pub sun_direction: Vec3,
    pub sun_color: Vec3,
    pub sun_illuminance_lux: f32,
    pub sky_intensity: f32,
    pub camera_eye: Vec3,
    pub camera_target: Vec3,
    pub fov_y_degrees: f32,
    pub volumetric_fog_density: f32,
    pub fog_height_falloff: f32,
    pub god_ray_intensity: f32,
    pub weather_mode: WeatherMode,
    pub weather_intensity: f32,
    pub exposure_ev100: f32,
    pub auto_exposure: bool,
    pub enable_taa_jitter: bool,
    pub enable_rt_reflections: bool,
    pub enable_volumetric_god_rays: bool,
    pub bloom_intensity: f32,
    pub chromatic_aberration: f32,
    pub vignette_intensity: f32,
    pub film_grain: f32,
    pub focus_distance_m: f32,
    pub aperture_coc_scale: f32,
    pub motion_blur_strength: f32,
    pub fog_color: Option<Vec3>,
    pub fog_start_m: f32,
    pub fog_end_m: f32,
    pub ambient_gi_boost: f32,
    pub contrast: f32,
    pub saturation: f32,
    pub tonemap_mode: DisplayTonemap,
    pub art_style: ArtStyleMode,
    pub sky_blend: f32,
    pub sky_rotation_rad: [f32; 2],
    pub sky_tint: Vec3,
    pub clouds_rotation_rad: f32,
    pub clouds_color: Vec3,
    pub clouds_alpha: f32,
    pub clouds_offset: [f32; 2],
    pub wind_velocity: [f32; 2],
    pub ppe_color_base: Vec3,
    pub ppe_gray: f32,
    pub ppe_color_gray: Vec3,
    pub ppe_color_add: Vec3,
    pub ppe_duality: [f32; 2],
    pub ppe_noise: [f32; 3],
    pub ppe_blur: f32,
    pub cloud_coverage: f32,
    pub cloud_density: f32,
    pub procedural_sky_blend: f32,
    pub wind_gust_strength: f32,
    pub lightning_flash_intensity: f32,
    pub lightning_bolt_dir: Vec3,
    pub lightning_bolt_seed: f32,
    pub emission_mode: u32,
    pub emission_intensity: f32,
    pub emission_wave_phase: f32,
    /// Optional explicit rain surface wetness override (`[0.0, 1.0]`, `-1.0` = automatic from `weather_mode`).
    pub rain_wetness_override: f32,
    /// Optional explicit ground puddle coverage override (`[0.0, 1.0]`, `-1.0` = automatic from `weather_mode`).
    pub puddle_coverage_override: f32,
}

impl Default for SceneEnvironment {
    fn default() -> Self {
        Self {
            sun_direction: Vec3::new(-0.4, -0.8, -0.4).normalize_or_zero(),
            sun_color: Vec3::new(1.0, 0.95, 0.88),
            sun_illuminance_lux: 100_000.0,
            sky_intensity: 1.0,
            camera_eye: Vec3::new(0.0, 2.0, 5.0),
            camera_target: Vec3::ZERO,
            fov_y_degrees: 60.0,
            volumetric_fog_density: 0.0035,
            fog_height_falloff: 0.08,
            god_ray_intensity: 0.80,
            weather_mode: WeatherMode::Clear,
            weather_intensity: 0.0,
            exposure_ev100: 0.35,
            auto_exposure: true,
            enable_taa_jitter: true,
            enable_rt_reflections: true,
            enable_volumetric_god_rays: true,
            bloom_intensity: 0.22,
            chromatic_aberration: 0.0012,
            vignette_intensity: 0.24,
            film_grain: 0.006,
            focus_distance_m: 6.0,
            aperture_coc_scale: 0.0,
            motion_blur_strength: 0.30,
            fog_color: None,
            fog_start_m: 0.0,
            fog_end_m: 0.0,
            ambient_gi_boost: 0.0,
            contrast: 1.0,
            saturation: 1.0,
            tonemap_mode: DisplayTonemap::AgxPunchy,
            art_style: ArtStyleMode::Physical,
            sky_blend: 0.0,
            sky_rotation_rad: [0.0, 0.0],
            sky_tint: Vec3::ONE,
            clouds_rotation_rad: 0.0,
            clouds_color: Vec3::ONE,
            clouds_alpha: 0.0,
            clouds_offset: [0.0, 0.0],
            wind_velocity: [0.0, 0.0],
            ppe_color_base: Vec3::splat(0.5),
            ppe_gray: 0.0,
            ppe_color_gray: Vec3::splat(1.0 / 3.0),
            ppe_color_add: Vec3::ZERO,
            ppe_duality: [0.0, 0.0],
            ppe_noise: [0.0, 1.0, 30.0],
            ppe_blur: 0.0,
            cloud_coverage: 0.25,
            cloud_density: 0.55,
            procedural_sky_blend: 0.0,
            wind_gust_strength: 0.0,
            lightning_flash_intensity: 0.0,
            lightning_bolt_dir: Vec3::ZERO,
            lightning_bolt_seed: 0.0,
            emission_mode: 0,
            emission_intensity: 0.0,
            emission_wave_phase: 0.0,
            rain_wetness_override: -1.0,
            puddle_coverage_override: -1.0,
        }
    }
}

/// GPU compute foliage/grass wind stream metadata registered per deformable foliage mesh.
#[derive(Clone, Debug, PartialEq)]
pub struct FoliageWindMeshStream {
    pub mesh_id: u32,
    pub bind_vertices: Vec<monorok_rhi::GpuFoliageBindVertex>,
    pub stiffness: f32,
    pub mesh_phase: f32,
    pub bend_scale: f32,
}

/// Localized anomaly/vortex wind gust center driving GPU foliage & grass deformation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnomalyGustCenter {
    pub position: Vec3,
    pub radius_m: f32,
    pub strength: f32,
    pub phase_rad: f32,
    pub swirl_weight: f32,
}

impl AnomalyGustCenter {
    #[must_use]
    pub fn to_gpu(self) -> monorok_rhi::GpuAnomalyGust {
        monorok_rhi::GpuAnomalyGust {
            pos_radius: [
                self.position.x,
                self.position.y,
                self.position.z,
                self.radius_m.max(0.1),
            ],
            strength_phase_pad: [
                self.strength,
                self.phase_rad,
                self.swirl_weight.clamp(0.0, 1.0),
                0.0,
            ],
        }
    }
}

/// Decoded `RGBA8` texture retained in [`EngineAssetStore`] for high-res GPU PBR & sprite atlas packing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RuntimeTextureAsset {
    pub width: u32,
    pub height: u32,
    pub rgba8: Vec<u8>,
}

/// Retained `.glb` skeletal animation rig driving automatic per-frame dual-buffer vertex skinning
/// and GPU deformable `BLAS` refitting (`ANIM-001`..`ANIM-003`, `REN-H05`).
#[cfg(feature = "animation")]
#[derive(Clone, Debug)]
pub struct RuntimeSkinnedRig {
    pub mesh_asset_id: u32,
    pub bind_vertices: Vec<monorok_anim::SkinVertex>,
    pub bind_normals: Vec<Vec3>,
    pub skeleton: monorok_anim::Skeleton,
    pub clips: Vec<monorok_anim::AnimationClip>,
    pub active_clip: usize,
    pub playback_speed: f32,
    pub looping: bool,
    pub playing: bool,
    pub time_sec: f32,
    pub dual_buffer: monorok_anim::DualSkinnedMeshBuffer,
}

/// Coupled `monorok-physics` & `monorok-audio` -> GPU surface interaction stamp (`REN-M10`, `AUD-010`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SurfaceInteractionStamp {
    pub position: Vec3,
    pub radius_m: f32,
    pub age_sec: f32,
    pub strength: f32,
    pub is_snow_track: bool,
    pub is_sonar_wavefront: bool,
}

impl SurfaceInteractionStamp {
    #[must_use]
    pub const fn sonar_wavefront(position: Vec3, max_radius_m: f32, strength: f32) -> Self {
        Self {
            position,
            radius_m: max_radius_m,
            age_sec: 0.0,
            strength,
            is_snow_track: false,
            is_sonar_wavefront: true,
        }
    }
}

/// Dynamic `RGBA8` HUD / Split-Screen overlay layer composited on GPU after Pass 2 post-processing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OverlayLayerDesc {
    pub width: u32,
    pub height: u32,
    pub dst_rect: [u32; 4],
    pub letterbox_bars: bool,
    pub rgba8: Vec<u8>,
}

/// Feature-independent GPU skinning bind buffers + dual bone palettes (`curr_bones`, `prev_bones`)
/// consumed by `csSkinVertices` on the GPU (`ANIM-003`, `REN-008`).
#[derive(Clone, Debug, Default)]
pub struct GpuSkinStreamData {
    pub bind_positions: Vec<[f32; 3]>,
    pub bind_normals: Vec<[f32; 3]>,
    pub bind_uvs: Vec<[f32; 2]>,
    pub bone_indices: Vec<[u32; 4]>,
    pub bone_weights: Vec<[f32; 4]>,
    pub curr_bones: Vec<[[f32; 4]; 4]>,
    pub prev_bones: Vec<[[f32; 4]; 4]>,
}

/// Direct heightfield terrain descriptor rendered on GPU without per-chunk ECS entity overhead.
#[derive(Clone, Debug)]
pub struct RuntimeTerrainDesc {
    pub cols: usize,
    pub rows: usize,
    pub world_size: Vec3,
    pub center: Vec3,
    pub material_slot: u32,
    pub snow_line_m: f32,
    /// Normalized `[0.0, 1.0]` height samples (`cols * rows`), scaled vertically by `world_size.y`.
    pub heights: Vec<f32>,
}

impl RuntimeTerrainDesc {
    /// Synthesizes a deterministic multi-octave ridge-and-valley terrain heightfield.
    #[must_use]
    pub fn procedural_ridge_valley(
        cols: usize,
        rows: usize,
        world_size: Vec3,
        material_slot: u32,
    ) -> Self {
        let c = cols.max(4);
        let r = rows.max(4);
        let mut heights = Vec::with_capacity(c * r);
        for iz in 0..r {
            let vz = (iz as f32) / ((r - 1) as f32) - 0.5;
            for ix in 0..c {
                let ux = (ix as f32) / ((c - 1) as f32) - 0.5;
                let x = ux * world_size.x;
                let z = vz * world_size.z;
                let h1 = monorok_core::det_sin(x * 0.06) * monorok_core::det_cos(z * 0.06) * 0.35;
                let h2 = 0.30 * (1.0 - monorok_core::det_sin(x * 0.13 + z * 0.09).abs());
                let h3 = 0.12 * monorok_core::det_cos(x * 0.25 - z * 0.21);
                heights.push((0.35 + h1 + h2 + h3).clamp(0.0, 1.0));
            }
        }
        Self {
            cols: c,
            rows: r,
            world_size,
            center: Vec3::ZERO,
            material_slot,
            snow_line_m: world_size.y * 0.72,
            heights,
        }
    }

    /// Bilinearly samples world-space elevation `y` and surface normal at `(world_x, world_z)`.
    #[must_use]
    pub fn sample_height_and_normal(&self, world_x: f32, world_z: f32) -> (f32, Vec3) {
        let c = self.cols.max(2);
        let r = self.rows.max(2);
        let sx = self.world_size.x.abs().max(0.1);
        let sz = self.world_size.z.abs().max(0.1);
        let u = (((world_x - self.center.x) / sx) + 0.5).clamp(0.0, 1.0);
        let v = (((world_z - self.center.z) / sz) + 0.5).clamp(0.0, 1.0);
        let gx = u * ((c - 1) as f32);
        let gz = v * ((r - 1) as f32);
        let ix = (gx.floor() as usize).min(c - 2);
        let iz = (gz.floor() as usize).min(r - 2);
        let tx = gx - (ix as f32);
        let tz = gz - (iz as f32);
        let at = |x: usize, z: usize| -> f32 {
            self.heights.get(z * c + x).copied().unwrap_or(0.0) * self.world_size.y + self.center.y
        };
        let h00 = at(ix, iz);
        let h10 = at(ix + 1, iz);
        let h01 = at(ix, iz + 1);
        let h11 = at(ix + 1, iz + 1);
        let top = h00 + (h10 - h00) * tx;
        let bot = h01 + (h11 - h01) * tx;
        let h = top + (bot - top) * tz;
        let cell_x = sx / ((c - 1) as f32);
        let cell_z = sz / ((r - 1) as f32);
        let dh_dx = ((h10 - h00) * (1.0 - tz) + (h11 - h01) * tz) / cell_x.max(1e-3);
        let dh_dz = ((h01 - h00) * (1.0 - tx) + (h11 - h10) * tx) / cell_z.max(1e-3);
        (h, Vec3::new(-dh_dx, 1.0, -dh_dz).normalize_or_zero())
    }
}

/// GPU-instanced wind-swaying foliage scatter layer requiring **zero** ECS entities (`SHD-004`).
#[derive(Clone, Debug)]
pub struct RuntimeFoliageLayerDesc {
    pub mesh_asset_id: u32,
    pub material_slot: u32,
    pub area_half_extents_xz: [f32; 2],
    pub spacing_m: f32,
    pub min_scale: f32,
    pub max_scale: f32,
    pub min_slope_ny: f32,
    pub max_altitude_m: f32,
    pub cull_distance_m: f32,
    pub wind_direction_xz: [f32; 2],
    pub wind_speed: f32,
    pub wind_strength: f32,
    pub cast_shadows: bool,
    pub seed: u64,
}

impl RuntimeFoliageLayerDesc {
    /// Creates a ready-to-render wind-animated meadow grass layer using [`EngineAssetStore::FOLIAGE_TUFT_MESH_ID`].
    #[must_use]
    pub const fn meadow_grass(material_slot: u32, spacing_m: f32, cull_distance_m: f32) -> Self {
        Self {
            mesh_asset_id: EngineAssetStore::FOLIAGE_TUFT_MESH_ID,
            material_slot,
            area_half_extents_xz: [32.0, 32.0],
            spacing_m,
            min_scale: 0.75,
            max_scale: 1.35,
            min_slope_ny: 0.78,
            max_altitude_m: 1_000.0,
            cull_distance_m,
            wind_direction_xz: [0.85, 0.52],
            wind_speed: 2.4,
            wind_strength: 0.22,
            cast_shadows: false,
            seed: 0x517C_C1B7_2722_0A95,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct FoliageBladeSeed {
    pub(super) position: Vec3,
    pub(super) yaw_sin: f32,
    pub(super) yaw_cos: f32,
    pub(super) scale: f32,
    pub(super) phase: f32,
}

/// Distance threshold mapping a base mesh to a coarser LOD mesh asset (`REN-006`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshLodStep {
    pub min_distance_m: f32,
    pub mesh_asset_id: u32,
}

/// Live 3D GPU-instanced curl-noise particle emitter descriptor (`SHD-004`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RuntimeVfxEmitterDesc {
    pub origin: Vec3,
    pub emit_direction: Vec3,
    pub spread_cone_rad: f32,
    pub spawn_rate_hz: f32,
    pub initial_speed_min: f32,
    pub initial_speed_max: f32,
    pub lifetime_sec: f32,
    pub gravity: Vec3,
    pub drag: f32,
    pub curl_strength: f32,
    pub curl_frequency: f32,
    pub floor_y: Option<f32>,
    pub restitution: f32,
    pub start_size: f32,
    pub end_size: f32,
    pub velocity_stretch: f32,
    pub material_slot: u32,
    pub max_particles: u32,
    pub seed: u32,
}

impl RuntimeVfxEmitterDesc {
    /// High-velocity floor-bouncing impact/forge sparks preset.
    #[must_use]
    pub const fn sparks(origin: Vec3, material_slot: u32) -> Self {
        Self {
            origin,
            emit_direction: Vec3::Y,
            spread_cone_rad: 0.55,
            spawn_rate_hz: 90.0,
            initial_speed_min: 3.5,
            initial_speed_max: 7.5,
            lifetime_sec: 1.2,
            gravity: Vec3::new(0.0, -7.8, 0.0),
            drag: 0.55,
            curl_strength: 1.8,
            curl_frequency: 1.6,
            floor_y: Some(0.0),
            restitution: 0.48,
            start_size: 0.10,
            end_size: 0.02,
            velocity_stretch: 0.07,
            material_slot,
            max_particles: 256,
            seed: 0xA53C_9E41,
        }
    }

    /// Rising curl-turbulent ember / campfire plume preset.
    #[must_use]
    pub const fn ember_plume(origin: Vec3, material_slot: u32) -> Self {
        Self {
            origin,
            emit_direction: Vec3::Y,
            spread_cone_rad: 0.30,
            spawn_rate_hz: 48.0,
            initial_speed_min: 1.2,
            initial_speed_max: 2.8,
            lifetime_sec: 2.2,
            gravity: Vec3::new(0.0, 0.85, 0.0),
            drag: 0.35,
            curl_strength: 2.4,
            curl_frequency: 1.1,
            floor_y: None,
            restitution: 0.0,
            start_size: 0.14,
            end_size: 0.03,
            velocity_stretch: 0.03,
            material_slot,
            max_particles: 192,
            seed: 0x7F4A_7C15,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct LiveSceneParticle {
    pub(super) position: Vec3,
    pub(super) prev_position: Vec3,
    pub(super) velocity: Vec3,
    pub(super) age_sec: f32,
    pub(super) lifetime_sec: f32,
}

#[derive(Clone, Debug)]
pub(super) struct RuntimeVfxEmitterState {
    pub(super) desc: RuntimeVfxEmitterDesc,
    pub(super) particles: Vec<LiveSceneParticle>,
    pub(super) spawn_accum: f32,
    pub(super) rng_state: u64,
    pub(super) gpu_pool_first: u32,
    pub(super) gpu_pool_cap: u32,
    pub(super) gpu_spawn_cursor: u32,
    pub(super) pending_gpu_spawns: u32,
}

impl RuntimeVfxEmitterState {
    pub(super) fn next_unit(&mut self) -> f32 {
        self.rng_state ^= self.rng_state << 13;
        self.rng_state ^= self.rng_state >> 7;
        self.rng_state ^= self.rng_state << 17;
        ((self.rng_state >> 40) as u32 as f32) / ((1u32 << 24) as f32)
    }

    pub(super) fn emit_burst(&mut self, count: usize) -> usize {
        let cap = self.desc.max_particles.clamp(1, 2_048) as usize;
        let dir0 = self.desc.emit_direction.normalize_or_zero();
        let up_dir = if dir0 == Vec3::ZERO { Vec3::Y } else { dir0 };
        let tangent = if up_dir.y.abs() < 0.98 {
            up_dir.cross(Vec3::Y).normalize_or_zero()
        } else {
            up_dir.cross(Vec3::X).normalize_or_zero()
        };
        let bitangent = up_dir.cross(tangent).normalize_or_zero();
        let mut spawned = 0;
        for _ in 0..count {
            if self.particles.len() >= cap {
                break;
            }
            let r1 = self.next_unit() * 2.0 - 1.0;
            let r2 = self.next_unit() * 2.0 - 1.0;
            let rs = self.next_unit();
            let dir = (up_dir
                + tangent * (r1 * self.desc.spread_cone_rad)
                + bitangent * (r2 * self.desc.spread_cone_rad))
                .normalize_or_zero();
            let speed = self.desc.initial_speed_min
                + (self.desc.initial_speed_max - self.desc.initial_speed_min) * rs;
            self.particles.push(LiveSceneParticle {
                position: self.desc.origin,
                prev_position: self.desc.origin,
                velocity: dir * speed,
                age_sec: 0.0,
                lifetime_sec: self.desc.lifetime_sec.max(0.05),
            });
            spawned += 1;
        }
        spawned
    }
}

/// Backend-agnostic custom GPU compute pass descriptor allowing downstream games (e.g. Noolith)
/// to attach domain-specific compute dispatches without forking core RHI crates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CustomGpuComputePassDesc {
    pub label: String,
    pub spirv_bytecode: Vec<u8>,
    pub entry_point: String,
    pub workgroups: [u32; 3],
    pub push_constants: [u32; 16],
    pub storage_buffers: Vec<Vec<u8>>,
}

/// Backend-agnostic GPU instance transform + motion-vector record emitted for terrain, foliage & VFX.
#[derive(Clone, Copy, Debug)]
pub struct DirectGpuInstanceDesc {
    pub mesh_asset_id: u32,
    pub material_slot: u32,
    pub custom_id: u32,
    pub cast_shadows: bool,
    pub transform_3x4: [[f32; 4]; 3],
    pub prev_transform_3x4: [[f32; 4]; 3],
}
