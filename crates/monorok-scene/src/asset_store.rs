//! Scene environment (`SceneEnvironment`) and runtime mesh, multi-lobe Disney PBR material,
//! texture, surface interaction stamp, and skeletal animation rig store (`EngineAssetStore`)
//! (`API-004`, `REN-H02`..`REN-H06`, `ANIM-003`).

use std::collections::{BTreeMap, BTreeSet};

use monorok_core::{
    ArtStyleMode, CompressedTextureAsset, CompressedTextureFormat, CompressedTextureMip,
    DisplayTonemap, WeatherMode,
};
use monorok_math::Vec3;
use monorok_rhi::{
    GpuVfxEmitterCmd, GpuXrayParticleCollisionTables, GpuXrayParticleDispatch,
    GpuXrayParticlePoolClear, GpuXrayParticleQuadSpan, GpuXrayParticleStaticTables,
    GPU_VFX_POOL_CAPACITY, MAX_GPU_VFX_EMITTERS,
};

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

/// Runtime triangle mesh registered on [`EngineAssetStore`] for hardware ray-traced rendering.
#[derive(Clone, Debug, PartialEq)]
pub struct RuntimeMeshAsset {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
    pub deformable: bool,
}

impl RuntimeMeshAsset {
    /// Unit `1m × 1m × 1m` box (`[-0.5, 0.5]^3`) with outward per-face normals and `[0, 1]` UVs.
    #[must_use]
    pub fn unit_cube() -> Self {
        let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
            (
                [0.0, 0.0, 1.0],
                [
                    [-0.5, -0.5, 0.5],
                    [0.5, -0.5, 0.5],
                    [0.5, 0.5, 0.5],
                    [-0.5, 0.5, 0.5],
                ],
            ),
            (
                [0.0, 0.0, -1.0],
                [
                    [0.5, -0.5, -0.5],
                    [-0.5, -0.5, -0.5],
                    [-0.5, 0.5, -0.5],
                    [0.5, 0.5, -0.5],
                ],
            ),
            (
                [1.0, 0.0, 0.0],
                [
                    [0.5, -0.5, 0.5],
                    [0.5, -0.5, -0.5],
                    [0.5, 0.5, -0.5],
                    [0.5, 0.5, 0.5],
                ],
            ),
            (
                [-1.0, 0.0, 0.0],
                [
                    [-0.5, -0.5, -0.5],
                    [-0.5, -0.5, 0.5],
                    [-0.5, 0.5, 0.5],
                    [-0.5, 0.5, -0.5],
                ],
            ),
            (
                [0.0, 1.0, 0.0],
                [
                    [-0.5, 0.5, 0.5],
                    [0.5, 0.5, 0.5],
                    [0.5, 0.5, -0.5],
                    [-0.5, 0.5, -0.5],
                ],
            ),
            (
                [0.0, -1.0, 0.0],
                [
                    [-0.5, -0.5, -0.5],
                    [0.5, -0.5, -0.5],
                    [0.5, -0.5, 0.5],
                    [-0.5, -0.5, 0.5],
                ],
            ),
        ];
        let mut positions = Vec::with_capacity(24);
        let mut normals = Vec::with_capacity(24);
        let mut uvs = Vec::with_capacity(24);
        let mut indices = Vec::with_capacity(36);
        for (n, quad) in faces {
            let base = positions.len() as u32;
            positions.extend_from_slice(&quad);
            normals.extend_from_slice(&[n; 4]);
            uvs.extend_from_slice(&[[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]]);
            indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
        Self {
            positions,
            normals,
            uvs,
            indices,
            deformable: false,
        }
    }

    /// Generates an axis-aligned `width × height × depth` box centered at the origin.
    #[must_use]
    pub fn cuboid(width: f32, height: f32, depth: f32) -> Self {
        let mut m = Self::unit_cube();
        for p in &mut m.positions {
            p[0] *= width;
            p[1] *= height;
            p[2] *= depth;
        }
        m
    }

    /// Generates a horizontal `+Y`-normal subdivided plane (`width × depth`) at `y = 0`.
    #[must_use]
    pub fn plane(width: f32, depth: f32, subdiv_x: u32, subdiv_z: u32) -> Self {
        let nx = subdiv_x.clamp(1, 256);
        let nz = subdiv_z.clamp(1, 256);
        let mut positions = Vec::with_capacity(((nx + 1) * (nz + 1)) as usize);
        let mut normals = Vec::with_capacity(((nx + 1) * (nz + 1)) as usize);
        let mut uvs = Vec::with_capacity(((nx + 1) * (nz + 1)) as usize);
        let mut indices = Vec::with_capacity((nx * nz * 6) as usize);

        for z in 0..=nz {
            let vz = (z as f32) / (nz as f32);
            let pz = (vz - 0.5) * depth;
            for x in 0..=nx {
                let ux = (x as f32) / (nx as f32);
                let px = (ux - 0.5) * width;
                positions.push([px, 0.0, pz]);
                normals.push([0.0, 1.0, 0.0]);
                uvs.push([ux, vz]);
            }
        }
        let stride = nx + 1;
        for z in 0..nz {
            for x in 0..nx {
                let i0 = z * stride + x;
                let i1 = i0 + 1;
                let i2 = (z + 1) * stride + x;
                let i3 = i2 + 1;
                indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
            }
        }
        Self {
            positions,
            normals,
            uvs,
            indices,
            deformable: false,
        }
    }

    /// Generates a smooth analytical-normal UV sphere of `radius`.
    #[must_use]
    pub fn uv_sphere(radius: f32, rings: u32, slices: u32) -> Self {
        let r_cnt = rings.clamp(4, 128);
        let s_cnt = slices.clamp(6, 128);
        let r = radius.max(0.01);
        let mut positions = Vec::with_capacity(((r_cnt + 1) * (s_cnt + 1)) as usize);
        let mut normals = Vec::with_capacity(((r_cnt + 1) * (s_cnt + 1)) as usize);
        let mut uvs = Vec::with_capacity(((r_cnt + 1) * (s_cnt + 1)) as usize);
        let mut indices = Vec::with_capacity((r_cnt * s_cnt * 6) as usize);

        for ri in 0..=r_cnt {
            let v = (ri as f32) / (r_cnt as f32);
            let (sin_p, cos_p) = (v * std::f32::consts::PI).sin_cos();
            for si in 0..=s_cnt {
                let u = (si as f32) / (s_cnt as f32);
                let (sin_t, cos_t) = (u * std::f32::consts::TAU).sin_cos();
                let nx = sin_p * cos_t;
                let ny = cos_p;
                let nz = sin_p * sin_t;
                positions.push([nx * r, ny * r, nz * r]);
                normals.push([nx, ny, nz]);
                uvs.push([u, v]);
            }
        }
        let stride = s_cnt + 1;
        for ri in 0..r_cnt {
            for si in 0..s_cnt {
                let i0 = ri * stride + si;
                let i1 = i0 + 1;
                let i2 = (ri + 1) * stride + si;
                let i3 = i2 + 1;
                indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
            }
        }
        Self {
            positions,
            normals,
            uvs,
            indices,
            deformable: false,
        }
    }

    /// Generates an upper `+Y` dome hemisphere (`y >= 0`) with a flat bottom cap.
    #[must_use]
    pub fn hemisphere(radius: f32, rings: u32, slices: u32) -> Self {
        let r_cnt = rings.clamp(3, 64);
        let s_cnt = slices.clamp(6, 128);
        let r = radius.max(0.01);
        let mut positions = Vec::new();
        let mut normals = Vec::new();
        let mut uvs = Vec::new();
        let mut indices = Vec::new();

        for ri in 0..=r_cnt {
            let v = (ri as f32) / (r_cnt as f32);
            let (sin_p, cos_p) = (v * std::f32::consts::FRAC_PI_2).sin_cos();
            for si in 0..=s_cnt {
                let u = (si as f32) / (s_cnt as f32);
                let (sin_t, cos_t) = (u * std::f32::consts::TAU).sin_cos();
                let nx = sin_p * cos_t;
                let ny = cos_p;
                let nz = sin_p * sin_t;
                positions.push([nx * r, ny * r, nz * r]);
                normals.push([nx, ny, nz]);
                uvs.push([u, v]);
            }
        }
        let stride = s_cnt + 1;
        for ri in 0..r_cnt {
            for si in 0..s_cnt {
                let i0 = ri * stride + si;
                let i1 = i0 + 1;
                let i2 = (ri + 1) * stride + si;
                let i3 = i2 + 1;
                indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
            }
        }
        let cap_center = positions.len() as u32;
        positions.push([0.0, 0.0, 0.0]);
        normals.push([0.0, -1.0, 0.0]);
        uvs.push([0.5, 0.5]);
        for si in 0..=s_cnt {
            let u = (si as f32) / (s_cnt as f32);
            let (sin_t, cos_t) = (u * std::f32::consts::TAU).sin_cos();
            positions.push([cos_t * r, 0.0, sin_t * r]);
            normals.push([0.0, -1.0, 0.0]);
            uvs.push([0.5 + 0.5 * cos_t, 0.5 + 0.5 * sin_t]);
        }
        for si in 0..s_cnt {
            let a = cap_center + 1 + si;
            indices.extend_from_slice(&[cap_center, a, a + 1]);
        }
        Self {
            positions,
            normals,
            uvs,
            indices,
            deformable: false,
        }
    }

    /// Generates a capped vertical cylinder centered at the origin (`[-height/2, +height/2]`).
    #[must_use]
    pub fn cylinder(radius: f32, height: f32, slices: u32) -> Self {
        Self::frustum_cone(radius, radius, height, slices)
    }

    /// Generates a capped vertical cone tapering from `radius` at `-height/2` to apex at `+height/2`.
    #[must_use]
    pub fn cone(radius: f32, height: f32, slices: u32) -> Self {
        Self::frustum_cone(radius, 0.0, height, slices)
    }

    fn frustum_cone(bottom_r: f32, top_r: f32, height: f32, slices: u32) -> Self {
        let s_cnt = slices.clamp(6, 128);
        let half_h = height.max(0.01) * 0.5;
        let slope_y = (bottom_r - top_r) / height.max(0.01);
        let mut positions = Vec::new();
        let mut normals = Vec::new();
        let mut uvs = Vec::new();
        let mut indices = Vec::new();

        for si in 0..=s_cnt {
            let u = (si as f32) / (s_cnt as f32);
            let (sin_t, cos_t) = (u * std::f32::consts::TAU).sin_cos();
            let n = Vec3::new(cos_t, slope_y, sin_t).normalize_or_zero();
            positions.push([bottom_r * cos_t, -half_h, bottom_r * sin_t]);
            normals.push([n.x, n.y, n.z]);
            uvs.push([u, 1.0]);
            positions.push([top_r * cos_t, half_h, top_r * sin_t]);
            normals.push([n.x, n.y, n.z]);
            uvs.push([u, 0.0]);
        }
        for si in 0..s_cnt {
            let b = si * 2;
            indices.extend_from_slice(&[b, b + 2, b + 1, b + 1, b + 2, b + 3]);
        }
        for (cap_r, cap_y, ny, flip) in [
            (top_r, half_h, 1.0_f32, true),
            (bottom_r, -half_h, -1.0_f32, false),
        ] {
            if cap_r <= 1e-4 {
                continue;
            }
            let c_idx = positions.len() as u32;
            positions.push([0.0, cap_y, 0.0]);
            normals.push([0.0, ny, 0.0]);
            uvs.push([0.5, 0.5]);
            for si in 0..=s_cnt {
                let (sin_t, cos_t) =
                    (((si as f32) / (s_cnt as f32)) * std::f32::consts::TAU).sin_cos();
                positions.push([cap_r * cos_t, cap_y, cap_r * sin_t]);
                normals.push([0.0, ny, 0.0]);
                uvs.push([0.5 + 0.5 * cos_t, 0.5 + 0.5 * sin_t]);
            }
            for si in 0..s_cnt {
                let a = c_idx + 1 + si;
                if flip {
                    indices.extend_from_slice(&[c_idx, a + 1, a]);
                } else {
                    indices.extend_from_slice(&[c_idx, a, a + 1]);
                }
            }
        }
        Self {
            positions,
            normals,
            uvs,
            indices,
            deformable: false,
        }
    }

    /// Generates a smooth parametric torus in the XZ plane (`major_radius` ring, `minor_radius` tube).
    #[must_use]
    pub fn torus(major_radius: f32, minor_radius: f32, rad_segments: u32, tube_sides: u32) -> Self {
        let n_seg = rad_segments.clamp(8, 128);
        let n_side = tube_sides.clamp(6, 64);
        let mut positions = Vec::with_capacity(((n_seg + 1) * (n_side + 1)) as usize);
        let mut normals = Vec::with_capacity(((n_seg + 1) * (n_side + 1)) as usize);
        let mut uvs = Vec::with_capacity(((n_seg + 1) * (n_side + 1)) as usize);
        let mut indices = Vec::with_capacity((n_seg * n_side * 6) as usize);

        for i in 0..=n_seg {
            let u = (i as f32) / (n_seg as f32);
            let (sin_u, cos_u) = (u * std::f32::consts::TAU).sin_cos();
            let center = Vec3::new(major_radius * cos_u, 0.0, major_radius * sin_u);
            for j in 0..=n_side {
                let v = (j as f32) / (n_side as f32);
                let (sin_v, cos_v) = (v * std::f32::consts::TAU).sin_cos();
                let n = Vec3::new(cos_u * cos_v, sin_v, sin_u * cos_v).normalize_or_zero();
                let p = center + n * minor_radius;
                positions.push([p.x, p.y, p.z]);
                normals.push([n.x, n.y, n.z]);
                uvs.push([u, v]);
            }
        }
        let stride = n_side + 1;
        for i in 0..n_seg {
            for j in 0..n_side {
                let i0 = i * stride + j;
                let i1 = i0 + 1;
                let i2 = (i + 1) * stride + j;
                let i3 = i2 + 1;
                indices.extend_from_slice(&[i0, i1, i2, i1, i3, i2]);
            }
        }
        Self {
            positions,
            normals,
            uvs,
            indices,
            deformable: false,
        }
    }

    /// Generates a parametric `(2, 3)` trefoil torus-knot tube mesh.
    #[must_use]
    pub fn trefoil_knot(radius: f32, tube_radius: f32, rad_segments: u32, tube_sides: u32) -> Self {
        let n_seg = rad_segments.clamp(24, 256);
        let n_side = tube_sides.clamp(6, 48);
        let scale = radius.max(0.05) * 0.32;
        let curve_pt = |t: f32| -> Vec3 {
            Vec3::new(
                (t.sin() + 2.0 * (2.0 * t).sin()) * scale,
                (-(3.0 * t).sin()) * scale,
                (t.cos() - 2.0 * (2.0 * t).cos()) * scale,
            )
        };

        let mut positions = Vec::with_capacity(((n_seg + 1) * (n_side + 1)) as usize);
        let mut normals = Vec::with_capacity(((n_seg + 1) * (n_side + 1)) as usize);
        let mut uvs = Vec::with_capacity(((n_seg + 1) * (n_side + 1)) as usize);
        let mut indices = Vec::with_capacity((n_seg * n_side * 6) as usize);

        for i in 0..=n_seg {
            let u = (i as f32) / (n_seg as f32);
            let t = u * std::f32::consts::TAU;
            let p = curve_pt(t);
            let tang = (curve_pt(t + 0.005) - curve_pt(t - 0.005)).normalize_or_zero();
            let up_ref = if tang.y.abs() > 0.92 {
                Vec3::X
            } else {
                Vec3::Y
            };
            let n1 = tang.cross(up_ref).normalize_or_zero();
            let n2 = tang.cross(n1).normalize_or_zero();

            for j in 0..=n_side {
                let v = (j as f32) / (n_side as f32);
                let (sv, cv) = (v * std::f32::consts::TAU).sin_cos();
                let n = (n1 * cv + n2 * sv).normalize_or_zero();
                let vtx = p + n * tube_radius;
                positions.push([vtx.x, vtx.y, vtx.z]);
                normals.push([n.x, n.y, n.z]);
                uvs.push([u * 4.0, v]);
            }
        }
        let stride = n_side + 1;
        for i in 0..n_seg {
            for j in 0..n_side {
                let i0 = i * stride + j;
                let i1 = i0 + 1;
                let i2 = (i + 1) * stride + j;
                let i3 = i2 + 1;
                indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
            }
        }
        Self {
            positions,
            normals,
            uvs,
            indices,
            deformable: false,
        }
    }

    /// Generates a smooth-normal terrain mesh from a `cols × rows` height grid scaled across `size`.
    #[must_use]
    pub fn heightmap(heights: &[f32], cols: usize, rows: usize, size: Vec3) -> Self {
        let c = cols.max(2);
        let r = rows.max(2);
        let sample_h = |ix: usize, iz: usize| -> f32 {
            heights
                .get(iz.min(r - 1) * c + ix.min(c - 1))
                .copied()
                .unwrap_or(0.0)
                * size.y
        };

        let dx = size.x / ((c - 1) as f32).max(1.0);
        let dz = size.z / ((r - 1) as f32).max(1.0);
        let mut positions = Vec::with_capacity(c * r);
        let mut normals = Vec::with_capacity(c * r);
        let mut uvs = Vec::with_capacity(c * r);
        let mut indices = Vec::with_capacity((c - 1) * (r - 1) * 6);

        for iz in 0..r {
            let vz = (iz as f32) / ((r - 1) as f32);
            let pz = (vz - 0.5) * size.z;
            for ix in 0..c {
                let ux = (ix as f32) / ((c - 1) as f32);
                let px = (ux - 0.5) * size.x;
                let py = sample_h(ix, iz);
                let hl = sample_h(ix.saturating_sub(1), iz);
                let hr = sample_h((ix + 1).min(c - 1), iz);
                let hd = sample_h(ix, iz.saturating_sub(1));
                let hu = sample_h(ix, (iz + 1).min(r - 1));
                let n = Vec3::new(
                    (hl - hr) / (2.0 * dx.max(1e-3)),
                    1.0,
                    (hd - hu) / (2.0 * dz.max(1e-3)),
                )
                .normalize_or_zero();
                positions.push([px, py, pz]);
                normals.push([n.x, n.y, n.z]);
                uvs.push([ux, vz]);
            }
        }
        let stride = c as u32;
        for iz in 0..(r as u32 - 1) {
            for ix in 0..(c as u32 - 1) {
                let i0 = iz * stride + ix;
                let i1 = i0 + 1;
                let i2 = (iz + 1) * stride + ix;
                let i3 = i2 + 1;
                indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
            }
        }
        Self {
            positions,
            normals,
            uvs,
            indices,
            deformable: false,
        }
    }

    /// Computes a tight local-space bounding sphere `(center, radius)` enclosing all vertices.
    #[must_use]
    pub fn compute_bounding_sphere(&self) -> (Vec3, f32) {
        if self.positions.is_empty() {
            return (Vec3::ZERO, 0.5);
        }
        let mut min_p = Vec3::splat(f32::INFINITY);
        let mut max_p = Vec3::splat(f32::NEG_INFINITY);
        for &[x, y, z] in &self.positions {
            let v = Vec3::new(x, y, z);
            min_p = min_p.min(v);
            max_p = max_p.max(v);
        }
        let center = (min_p + max_p) * 0.5;
        let mut max_r2 = 0.0_f32;
        for &[x, y, z] in &self.positions {
            let d2 = (Vec3::new(x, y, z) - center).length_sq();
            if d2 > max_r2 {
                max_r2 = d2;
            }
        }
        (center, max_r2.sqrt().max(0.01))
    }

    /// Generates a decimated LOD mesh (`target_ratio` in `0.05..=1.0`) via deterministic 3D
    /// spatial vertex clustering, preserving smooth normals and UVs while dropping collapsed faces.
    #[must_use]
    pub fn generate_lod(&self, target_ratio: f32) -> Self {
        let ratio = target_ratio.clamp(0.05, 1.0);
        if ratio >= 0.98 || self.positions.len() < 12 || self.indices.len() < 12 {
            return self.clone();
        }
        let mut min_p = Vec3::splat(f32::INFINITY);
        let mut max_p = Vec3::splat(f32::NEG_INFINITY);
        for &[x, y, z] in &self.positions {
            let v = Vec3::new(x, y, z);
            min_p = min_p.min(v);
            max_p = max_p.max(v);
        }
        let span = (max_p - min_p).max(Vec3::splat(1e-4));
        let target_verts = ((self.positions.len() as f32) * ratio).max(4.0);
        let grid_dim = (target_verts.cbrt().ceil() as u32).clamp(2, 128);
        let gd_f = grid_dim as f32;

        let mut cell_to_new: BTreeMap<(u32, u32, u32), usize> = BTreeMap::new();
        let mut acc_pos: Vec<Vec3> = Vec::new();
        let mut acc_nrm: Vec<Vec3> = Vec::new();
        let mut acc_uv: Vec<[f32; 2]> = Vec::new();
        let mut acc_cnt: Vec<f32> = Vec::new();
        let mut remap = Vec::with_capacity(self.positions.len());

        for (vi, &[px, py, pz]) in self.positions.iter().enumerate() {
            let gx = (((px - min_p.x) / span.x) * gd_f)
                .floor()
                .clamp(0.0, gd_f - 1.0) as u32;
            let gy = (((py - min_p.y) / span.y) * gd_f)
                .floor()
                .clamp(0.0, gd_f - 1.0) as u32;
            let gz = (((pz - min_p.z) / span.z) * gd_f)
                .floor()
                .clamp(0.0, gd_f - 1.0) as u32;
            let new_idx = *cell_to_new.entry((gx, gy, gz)).or_insert_with(|| {
                let id = acc_pos.len();
                acc_pos.push(Vec3::ZERO);
                acc_nrm.push(Vec3::ZERO);
                acc_uv.push([0.0, 0.0]);
                acc_cnt.push(0.0);
                id
            });
            acc_pos[new_idx] += Vec3::new(px, py, pz);
            let n = self.normals.get(vi).copied().unwrap_or([0.0, 1.0, 0.0]);
            acc_nrm[new_idx] += Vec3::new(n[0], n[1], n[2]);
            let uv = self.uvs.get(vi).copied().unwrap_or([0.0, 0.0]);
            acc_uv[new_idx][0] += uv[0];
            acc_uv[new_idx][1] += uv[1];
            acc_cnt[new_idx] += 1.0;
            remap.push(new_idx as u32);
        }

        let mut new_positions = Vec::with_capacity(acc_pos.len());
        let mut new_normals = Vec::with_capacity(acc_pos.len());
        let mut new_uvs = Vec::with_capacity(acc_pos.len());
        for i in 0..acc_pos.len() {
            let inv = 1.0 / acc_cnt[i].max(1.0);
            let p = acc_pos[i] * inv;
            let n = acc_nrm[i].normalize_or_zero();
            let safe_n = if n == Vec3::ZERO { Vec3::Y } else { n };
            new_positions.push([p.x, p.y, p.z]);
            new_normals.push([safe_n.x, safe_n.y, safe_n.z]);
            new_uvs.push([acc_uv[i][0] * inv, acc_uv[i][1] * inv]);
        }

        let mut new_indices = Vec::new();
        for tri in self.indices.chunks_exact(3) {
            let (Some(&a), Some(&b), Some(&c)) = (
                remap.get(tri[0] as usize),
                remap.get(tri[1] as usize),
                remap.get(tri[2] as usize),
            ) else {
                continue;
            };
            if a != b && b != c && a != c {
                let pa = Vec3::new(
                    new_positions[a as usize][0],
                    new_positions[a as usize][1],
                    new_positions[a as usize][2],
                );
                let pb = Vec3::new(
                    new_positions[b as usize][0],
                    new_positions[b as usize][1],
                    new_positions[b as usize][2],
                );
                let pc = Vec3::new(
                    new_positions[c as usize][0],
                    new_positions[c as usize][1],
                    new_positions[c as usize][2],
                );
                if (pb - pa).cross(pc - pa).length_sq() > 1e-10 {
                    new_indices.extend_from_slice(&[a, b, c]);
                }
            }
        }
        if new_indices.len() < 3 {
            return self.clone();
        }
        Self {
            positions: new_positions,
            normals: new_normals,
            uvs: new_uvs,
            indices: new_indices,
            deformable: false,
        }
    }
}

/// Multi-lobe Disney / glTF 2.0 + Dielectric Glass Refraction runtime PBR material descriptor (`SHD-006`, `REN-M03`, `REN-H06`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RuntimeMaterialDesc {
    pub base_color: [f32; 4],
    pub emissive: [f32; 3],
    pub metallic: f32,
    pub roughness: f32,
    pub uv_scale: f32,
    pub alpha_cutoff: f32,
    pub clearcoat: f32,
    pub clearcoat_roughness: f32,
    pub sheen_intensity: f32,
    pub sheen_roughness: f32,
    pub subsurface: f32,
    pub ior: f32,
    pub thin_film_iridescence: f32,
    pub thin_film_thickness_nm: f32,
    pub spectral_dispersion: f32,
    pub albedo_texture: Option<u32>,
    pub normal_texture: Option<u32>,
    pub metallic_roughness_texture: Option<u32>,
    /// Optional linear `RGBA8` channel-weight mask (`R, G, B, A`) for 4-layer terrain detail splatting.
    pub splat_mask_texture: Option<u32>,
    /// Optional 4 `RGBA8` detail albedo textures (`[R, G, B, A]`) blended across terrain via `splat_mask_texture`.
    pub splat_detail_textures: [Option<u32>; 4],
    /// UV repeat scale applied to terrain detail textures (default `60.0`).
    pub splat_detail_scale: f32,
    /// World-space metres-to-UV scale (`> 0.0` enables triplanar X/Y/Z detail projection on steep cliffs).
    pub splat_uv_per_metre: f32,
    /// Unlit volumetric sprite blend mode (`0` = standard PBR/glass/cutout, `1` = premultiplied
    /// alpha-blended sprite, `2` = pure additive sprite, `3` = alpha-weighted additive sprite).
    pub particle_blend_mode: u8,
}

impl Default for RuntimeMaterialDesc {
    fn default() -> Self {
        Self {
            base_color: [0.88, 0.85, 0.80, 1.0],
            emissive: [0.0, 0.0, 0.0],
            metallic: 0.05,
            roughness: 0.65,
            uv_scale: 1.0,
            alpha_cutoff: 0.0,
            clearcoat: 0.0,
            clearcoat_roughness: 0.12,
            sheen_intensity: 0.0,
            sheen_roughness: 0.45,
            subsurface: 0.0,
            ior: 1.52,
            thin_film_iridescence: 0.0,
            thin_film_thickness_nm: 420.0,
            spectral_dispersion: 0.0,
            albedo_texture: None,
            normal_texture: None,
            metallic_roughness_texture: None,
            splat_mask_texture: None,
            splat_detail_textures: [None; 4],
            splat_detail_scale: 60.0,
            splat_uv_per_metre: 0.0,
            particle_blend_mode: 0,
        }
    }
}

impl RuntimeMaterialDesc {
    /// Derives a physically consistent multi-lobe Disney/Maxwell PBR material directly from a
    /// real-units SI [`monorok_core::PhysicalSubstance`] tensor (`PHY-010`, `REN-H02`).
    #[must_use]
    pub fn from_physical_substance(sub: &monorok_core::PhysicalSubstance) -> Self {
        let opt = sub.derive_optical_props();
        Self {
            base_color: opt.base_color_rgba,
            emissive: opt.emissive_rgb,
            metallic: opt.metallic,
            roughness: opt.roughness,
            clearcoat: opt.clearcoat,
            clearcoat_roughness: opt.clearcoat_roughness,
            subsurface: opt.subsurface,
            ior: sub.complex_ior_n[1].clamp(1.0, 3.2),
            thin_film_iridescence: if sub.thin_film_nm > 1.0 { 0.85 } else { 0.0 },
            thin_film_thickness_nm: if sub.thin_film_nm > 1.0 {
                sub.thin_film_nm
            } else {
                420.0
            },
            spectral_dispersion: (sub.cauchy_dispersion_b * 120.0).clamp(0.0, 1.0),
            ..Self::default()
        }
    }

    /// Derives an aged multi-lobe Disney + Belcour-Barla thin-film iridescent PBR material by
    /// evolving `base` through its persistent [`monorok_sim::ChronoSurfaceHistory`] biography (`REN-H16`).
    #[must_use]
    pub fn from_aged_substance(
        base: &monorok_core::PhysicalSubstance,
        history: &monorok_sim::ChronoSurfaceHistory,
    ) -> Self {
        let aged = history.evolve_substance(base);
        Self::from_physical_substance(&aged)
    }
}

impl RuntimeMaterialDesc {
    #[must_use]
    pub fn dielectric_glass(tint_rgb: [f32; 3], ior: f32, roughness: f32, opacity: f32) -> Self {
        Self {
            base_color: [
                tint_rgb[0],
                tint_rgb[1],
                tint_rgb[2],
                opacity.clamp(0.02, 0.90),
            ],
            metallic: 0.0,
            roughness: roughness.clamp(0.02, 0.65),
            alpha_cutoff: 0.0,
            clearcoat: 1.0,
            clearcoat_roughness: roughness.clamp(0.02, 0.35),
            ior: ior.clamp(1.01, 2.65),
            spectral_dispersion: 0.38,
            ..Self::default()
        }
    }

    #[must_use]
    pub fn iridescent_metal(
        tint_rgb: [f32; 3],
        roughness: f32,
        iridescence: f32,
        thickness_nm: f32,
    ) -> Self {
        Self {
            base_color: [tint_rgb[0], tint_rgb[1], tint_rgb[2], 1.0],
            metallic: 0.92,
            roughness: roughness.clamp(0.03, 0.45),
            clearcoat: 0.85,
            clearcoat_roughness: 0.04,
            thin_film_iridescence: iridescence.clamp(0.0, 1.0),
            thin_film_thickness_nm: thickness_nm.clamp(200.0, 800.0),
            ..Self::default()
        }
    }

    #[must_use]
    pub fn mirror_metal(tint_rgb: [f32; 3], roughness: f32) -> Self {
        Self {
            base_color: [tint_rgb[0], tint_rgb[1], tint_rgb[2], 1.0],
            metallic: 0.98,
            roughness: roughness.clamp(0.03, 0.40),
            clearcoat: 0.35,
            clearcoat_roughness: 0.04,
            ..Self::default()
        }
    }

    #[must_use]
    pub fn subsurface_wax(color_rgb: [f32; 3], emissive_rgb: [f32; 3], subsurface: f32) -> Self {
        Self {
            base_color: [color_rgb[0], color_rgb[1], color_rgb[2], 1.0],
            emissive: emissive_rgb,
            metallic: 0.0,
            roughness: 0.38,
            subsurface: subsurface.clamp(0.0, 1.0),
            sheen_intensity: 0.18,
            sheen_roughness: 0.55,
            ..Self::default()
        }
    }

    /// Creates an unlit premultiplied alpha-blended volumetric particle sprite material
    /// (`particle_blend_mode = 1`, e.g. smoke, dust, steam, blood mist).
    #[must_use]
    pub fn particle_alpha(albedo_texture: Option<u32>, tint: [f32; 4], intensity: f32) -> Self {
        Self {
            base_color: tint,
            emissive: [intensity.max(0.05), 0.0, 0.0],
            metallic: 0.0,
            roughness: 1.0,
            alpha_cutoff: 0.0,
            albedo_texture,
            particle_blend_mode: 1,
            ..Self::default()
        }
    }

    /// Creates an unlit additive volumetric particle sprite material (`particle_blend_mode = 2`
    /// when `!use_alpha`, or `3` when `use_alpha` weights glow by `tex.a * vert.a`).
    #[must_use]
    pub fn particle_additive(
        albedo_texture: Option<u32>,
        tint: [f32; 4],
        intensity: f32,
        use_alpha: bool,
    ) -> Self {
        Self {
            base_color: tint,
            emissive: [intensity.max(0.05), 0.0, 0.0],
            metallic: 0.0,
            roughness: 1.0,
            alpha_cutoff: 0.0,
            albedo_texture,
            particle_blend_mode: if use_alpha { 3 } else { 2 },
            ..Self::default()
        }
    }

    /// Creates a soft multiplicative surface decal material (`particle_blend_mode = 4`, e.g. scorch marks, soot, bullet craters).
    #[must_use]
    pub fn decal_multiply(albedo_texture: Option<u32>, tint: [f32; 4]) -> Self {
        Self {
            base_color: tint,
            emissive: [1.0, 0.0, 0.0],
            metallic: 0.0,
            roughness: 0.95,
            alpha_cutoff: 0.0,
            albedo_texture,
            particle_blend_mode: 4,
            ..Self::default()
        }
    }

    /// Creates a soft alpha-blended surface decal material lit by primary surface irradiance
    /// (`particle_blend_mode = 5`, with wet specular highlights when `roughness < 0.35`, e.g. fresh blood splatters).
    #[must_use]
    pub fn decal_lit_alpha(albedo_texture: Option<u32>, tint: [f32; 4], roughness: f32) -> Self {
        Self {
            base_color: tint,
            emissive: [1.0, 0.0, 0.0],
            metallic: 0.0,
            roughness: roughness.clamp(0.04, 1.0),
            alpha_cutoff: 0.0,
            albedo_texture,
            particle_blend_mode: 5,
            ..Self::default()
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
struct FoliageBladeSeed {
    position: Vec3,
    yaw_sin: f32,
    yaw_cos: f32,
    scale: f32,
    phase: f32,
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
struct LiveSceneParticle {
    position: Vec3,
    prev_position: Vec3,
    velocity: Vec3,
    age_sec: f32,
    lifetime_sec: f32,
}

#[derive(Clone, Debug)]
struct RuntimeVfxEmitterState {
    desc: RuntimeVfxEmitterDesc,
    particles: Vec<LiveSceneParticle>,
    spawn_accum: f32,
    rng_state: u64,
    gpu_pool_first: u32,
    gpu_pool_cap: u32,
    gpu_spawn_cursor: u32,
    pending_gpu_spawns: u32,
}

impl RuntimeVfxEmitterState {
    fn next_unit(&mut self) -> f32 {
        self.rng_state ^= self.rng_state << 13;
        self.rng_state ^= self.rng_state >> 7;
        self.rng_state ^= self.rng_state << 17;
        ((self.rng_state >> 40) as u32 as f32) / ((1u32 << 24) as f32)
    }

    fn emit_burst(&mut self, count: usize) -> usize {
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

/// Retains runtime meshes, Disney PBR materials, decoded `RGBA8` textures, skeletal rigs, and
/// coupled physics surface interaction stamps.
#[derive(Clone, Debug)]
#[allow(clippy::struct_excessive_bools)]
pub struct EngineAssetStore {
    meshes: BTreeMap<u32, RuntimeMeshAsset>,
    mesh_bounding_spheres: BTreeMap<u32, (Vec3, f32)>,
    mesh_bind_bounding_spheres: BTreeMap<u32, (Vec3, f32)>,
    mesh_lod_chains: BTreeMap<u32, Vec<MeshLodStep>>,
    prev_deformable_positions: BTreeMap<u32, Vec<[f32; 3]>>,
    deformable_vertex_colors: BTreeMap<u32, Vec<u32>>,
    deformable_color_scratch: Vec<[f32; 4]>,
    materials: Vec<RuntimeMaterialDesc>,
    textures: Vec<RuntimeTextureAsset>,
    ui_textures: Vec<RuntimeTextureAsset>,
    hires_3d_textures: Vec<RuntimeTextureAsset>,
    compressed_textures: Vec<CompressedTextureAsset>,
    sky_cubemap_strips: [Option<RuntimeTextureAsset>; 2],
    sky_clouds_texture: Option<RuntimeTextureAsset>,
    surface_stamps: Vec<SurfaceInteractionStamp>,
    overlay_layer: Option<OverlayLayerDesc>,
    gpu_skin_streams: BTreeMap<u32, GpuSkinStreamData>,
    foliage_wind_streams: BTreeMap<u32, FoliageWindMeshStream>,
    anomaly_gust_centers: Vec<AnomalyGustCenter>,
    xray_particle_dispatches: Vec<GpuXrayParticleDispatch>,
    xray_particle_status: Vec<u32>,
    xray_particle_status_epoch: u64,
    xray_particles_gpu_supported: bool,
    custom_compute_passes: Vec<CustomGpuComputePassDesc>,
    projected_decals: Vec<monorok_rhi::GpuDecalCmd>,
    decal_ring_cursor: usize,
    fog_volumes: Vec<monorok_rhi::GpuFogVolume>,
    vsm_shadows_enabled: bool,
    active_terrain: Option<RuntimeTerrainDesc>,
    foliage_layers: Vec<(RuntimeFoliageLayerDesc, Vec<FoliageBladeSeed>)>,
    vfx_emitters: Vec<RuntimeVfxEmitterState>,
    gpu_vfx_pool_cursor: u32,
    gpu_vfx_last_dt_sec: f32,
    gpu_vfx_engaged: bool,
    gpu_vfx_pool_reset_pending: bool,
    use_gpu_compute_skinning: bool,
    use_bc7_material_array: bool,
    force_modern_raster_tier: bool,
    render_scale: f32,
    fsr_sharpness: f32,
    streaming_upload_budget_bytes: usize,
    #[cfg(feature = "animation")]
    skinned_rigs: BTreeMap<u32, RuntimeSkinnedRig>,
    #[cfg(feature = "animation")]
    skin_local_pose_scratch: Vec<monorok_ecs::Transform>,
    #[cfg(feature = "animation")]
    skin_model_pose_scratch: Vec<monorok_ecs::Transform>,
    #[cfg(feature = "animation")]
    skin_palette_scratch: Vec<monorok_math::Mat4>,
    dirty_deformable_meshes: BTreeSet<u32>,
    dirty_deformable_full_rebuild: BTreeSet<u32>,
    dirty_textures: Vec<u32>,
    dirty_ui_textures: Vec<u32>,
    dirty_hires_3d_textures: Vec<u32>,
    dirty_compressed_textures: Vec<u32>,
    sky_cubemap_dirty: [bool; 2],
    sky_clouds_dirty: bool,
    materials_dirty: bool,
    topology_generation: u64,
}

impl Default for EngineAssetStore {
    fn default() -> Self {
        let mut meshes = BTreeMap::new();
        let mut mesh_bounding_spheres = BTreeMap::new();
        let cube = RuntimeMeshAsset::unit_cube();
        let cube_bs = cube.compute_bounding_sphere();
        meshes.insert(0, cube.clone());
        meshes.insert(1, cube);
        mesh_bounding_spheres.insert(0, cube_bs);
        mesh_bounding_spheres.insert(1, cube_bs);
        let materials = vec![
            RuntimeMaterialDesc::default(),
            RuntimeMaterialDesc {
                base_color: [0.95, 0.78, 0.35, 1.0],
                emissive: [0.04, 0.02, 0.0],
                metallic: 0.80,
                roughness: 0.28,
                clearcoat: 0.35,
                clearcoat_roughness: 0.10,
                ..RuntimeMaterialDesc::default()
            },
        ];
        Self {
            meshes,
            mesh_bounding_spheres: mesh_bounding_spheres.clone(),
            mesh_bind_bounding_spheres: mesh_bounding_spheres,
            mesh_lod_chains: BTreeMap::new(),
            prev_deformable_positions: BTreeMap::new(),
            deformable_vertex_colors: BTreeMap::new(),
            deformable_color_scratch: Vec::new(),
            materials,
            textures: Vec::new(),
            ui_textures: Vec::new(),
            hires_3d_textures: Vec::new(),
            compressed_textures: Vec::new(),
            sky_cubemap_strips: [None, None],
            sky_clouds_texture: None,
            surface_stamps: Vec::new(),
            overlay_layer: None,
            gpu_skin_streams: BTreeMap::new(),
            foliage_wind_streams: BTreeMap::new(),
            anomaly_gust_centers: Vec::new(),
            xray_particle_dispatches: Vec::new(),
            xray_particle_status: Vec::new(),
            xray_particle_status_epoch: 0,
            xray_particles_gpu_supported: false,
            custom_compute_passes: Vec::new(),
            projected_decals: Vec::new(),
            decal_ring_cursor: 0,
            fog_volumes: Vec::new(),
            vsm_shadows_enabled: true,
            active_terrain: None,
            foliage_layers: Vec::new(),
            vfx_emitters: Vec::new(),
            gpu_vfx_pool_cursor: 0,
            gpu_vfx_last_dt_sec: 0.0,
            gpu_vfx_engaged: false,
            gpu_vfx_pool_reset_pending: true,
            use_gpu_compute_skinning: true,
            use_bc7_material_array: true,
            force_modern_raster_tier: false,
            render_scale: 1.0,
            fsr_sharpness: 0.25,
            streaming_upload_budget_bytes: 8 * 1024 * 1024,
            #[cfg(feature = "animation")]
            skinned_rigs: BTreeMap::new(),
            #[cfg(feature = "animation")]
            skin_local_pose_scratch: Vec::new(),
            #[cfg(feature = "animation")]
            skin_model_pose_scratch: Vec::new(),
            #[cfg(feature = "animation")]
            skin_palette_scratch: Vec::new(),
            dirty_deformable_meshes: BTreeSet::new(),
            dirty_deformable_full_rebuild: BTreeSet::new(),
            dirty_textures: Vec::new(),
            dirty_ui_textures: Vec::new(),
            dirty_hires_3d_textures: Vec::new(),
            dirty_compressed_textures: Vec::new(),
            sky_cubemap_dirty: [false, false],
            sky_clouds_dirty: false,
            materials_dirty: false,
            topology_generation: 1,
        }
    }
}

impl EngineAssetStore {
    /// Spawns a GPU projected `DBuffer` OBB decal (`scorch`, `bullet_hole`, `wet_puddle`, `crack`),
    /// recycling the oldest decal slot once [`monorok_rhi::MAX_GPU_DECALS`] (`512`) is reached.
    pub fn spawn_projected_decal(&mut self, decal: monorok_rhi::GpuDecalCmd) -> usize {
        if self.projected_decals.len() < monorok_rhi::MAX_GPU_DECALS {
            let slot = self.projected_decals.len();
            self.projected_decals.push(decal);
            slot
        } else {
            let slot = self.decal_ring_cursor % monorok_rhi::MAX_GPU_DECALS;
            self.projected_decals[slot] = decal;
            self.decal_ring_cursor = (slot + 1) % monorok_rhi::MAX_GPU_DECALS;
            slot
        }
    }

    /// Clears all active GPU projected `DBuffer` decals.
    pub fn clear_projected_decals(&mut self) {
        self.projected_decals.clear();
        self.decal_ring_cursor = 0;
    }

    /// Returns the active slice of GPU projected `DBuffer` decals (`<= 512`).
    #[must_use]
    pub fn projected_decals(&self) -> &[monorok_rhi::GpuDecalCmd] {
        &self.projected_decals
    }

    /// Replaces the active local 3D froxel volumetric fog / anomaly volumes (`<= 64`).
    pub fn set_fog_volumes(&mut self, mut volumes: Vec<monorok_rhi::GpuFogVolume>) {
        volumes.truncate(monorok_rhi::MAX_GPU_FOG_VOLUMES);
        self.fog_volumes = volumes;
    }

    /// Appends a local 3D froxel volumetric fog / anomaly volume if under [`monorok_rhi::MAX_GPU_FOG_VOLUMES`].
    pub fn push_fog_volume(&mut self, volume: monorok_rhi::GpuFogVolume) {
        if self.fog_volumes.len() < monorok_rhi::MAX_GPU_FOG_VOLUMES {
            self.fog_volumes.push(volume);
        }
    }

    /// Returns the active slice of local 3D froxel volumetric fog / anomaly volumes.
    #[must_use]
    pub fn fog_volumes(&self) -> &[monorok_rhi::GpuFogVolume] {
        &self.fog_volumes
    }

    /// Registers GPU compute foliage/grass wind bind-pose vertex metadata for a deformable foliage mesh.
    pub fn register_foliage_wind_stream(&mut self, stream: FoliageWindMeshStream) {
        self.foliage_wind_streams.insert(stream.mesh_id, stream);
    }

    /// Removes registered GPU foliage wind metadata for `mesh_id`.
    pub fn remove_foliage_wind_stream(&mut self, mesh_id: u32) {
        self.foliage_wind_streams.remove(&mesh_id);
    }

    /// Returns registered GPU foliage wind streams keyed by `mesh_id`.
    #[must_use]
    pub const fn foliage_wind_streams(&self) -> &BTreeMap<u32, FoliageWindMeshStream> {
        &self.foliage_wind_streams
    }

    /// Replaces the active anomaly/vortex wind gust centers (`<= 16`) affecting GPU foliage deformation.
    pub fn set_anomaly_gust_centers(&mut self, mut gusts: Vec<AnomalyGustCenter>) {
        gusts.truncate(16);
        self.anomaly_gust_centers = gusts;
    }

    /// Clears all active anomaly/vortex wind gust centers.
    pub fn clear_anomaly_gust_centers(&mut self) {
        self.anomaly_gust_centers.clear();
    }

    /// Returns the active anomaly/vortex wind gust centers.
    #[must_use]
    pub fn anomaly_gust_centers(&self) -> &[AnomalyGustCenter] {
        &self.anomaly_gust_centers
    }

    /// Enables or disables 4-cascade paged Virtual Shadow Maps (`VSM`) on the `Modern` raster tier.
    pub fn set_vsm_enabled(&mut self, enabled: bool) {
        self.vsm_shadows_enabled = enabled;
    }

    /// Returns whether 4-cascade paged Virtual Shadow Maps (`VSM`) are enabled.
    #[must_use]
    pub const fn vsm_enabled(&self) -> bool {
        self.vsm_shadows_enabled
    }

    /// Queues a domain-specific custom GPU compute pass for execution during the current frame.
    pub fn queue_custom_compute_pass(&mut self, pass: CustomGpuComputePassDesc) {
        self.custom_compute_passes.push(pass);
    }

    #[must_use]
    pub fn custom_compute_pass_count(&self) -> usize {
        self.custom_compute_passes.len()
    }

    pub fn drain_custom_compute_passes_into(&mut self, out: &mut Vec<CustomGpuComputePassDesc>) {
        out.clear();
        out.append(&mut self.custom_compute_passes);
    }
}

impl EngineAssetStore {
    /// Reserved mesh slot ID for [`Self::set_terrain`].
    pub const TERRAIN_MESH_ID: u32 = 0x7FFF_0000;
    /// Reserved mesh slot ID for the built-in crossed-blade grass tuft mesh.
    pub const FOLIAGE_TUFT_MESH_ID: u32 = 0x7FFF_0001;
    /// Reserved mesh slot ID for camera-facing 3D VFX billboard particles.
    pub const VFX_QUAD_MESH_ID: u32 = 0x7FFF_0002;
    /// High bit tagging a 2D UI sprite/font sheet stored in the dedicated high-resolution
    /// `1024×1024`-per-tile `gUiHiResAtlas` rather than the 3D `gPbrAtlas`.
    pub const UI_TEXTURE_ID_FLAG: u32 = 0x4000_0000;
    /// High bit tagging a high-resolution `512×512` mipmapped 3D material texture stored in
    /// `gHiResPbrArray` (`VK_IMAGE_VIEW_TYPE_2D_ARRAY` with hardware `REPEAT` wrapping).
    pub const HIRES_3D_TEXTURE_ID_FLAG: u32 = 0x2000_0000;
    /// High bit tagging a native variable-resolution (`up to 4K`), multi-mip (`BC1`–`BC7`/`RGBA8`)
    /// hardware bindless 2D texture stored in `gBindlessTextures[2048]`.
    pub const BINDLESS_TEXTURE_ID_FLAG: u32 = 0x1000_0000;

    #[must_use]
    pub const fn topology_generation(&self) -> u64 {
        self.topology_generation
    }

    /// Sets the dynamic 3D render resolution scale (`0.50..=1.0`, default `1.0`) for GPU `FSR`
    /// `EASU + RCAS` upsampling prior to native-resolution `UI`/`MSDF` compositing (`REN-H06`, `REN-M05`).
    pub fn set_render_scale(&mut self, scale: f32) {
        self.render_scale = scale.clamp(0.50, 1.0);
    }

    /// Returns the active 3D render resolution scale (`0.50..=1.0`).
    #[must_use]
    pub const fn render_scale(&self) -> f32 {
        self.render_scale
    }

    /// Sets the `FSR RCAS` contrast-adaptive sharpening strength (`0.0..=1.0`, default `0.25`).
    pub fn set_fsr_sharpness(&mut self, sharpness: f32) {
        self.fsr_sharpness = sharpness.clamp(0.0, 1.0);
    }

    /// Returns the active `FSR RCAS` sharpening strength (`0.0..=1.0`).
    #[must_use]
    pub const fn fsr_sharpness(&self) -> f32 {
        self.fsr_sharpness
    }

    /// Sets the per-frame GPU texture/material streaming upload byte budget (default `8 MiB`, min `64 KiB`).
    pub fn set_streaming_upload_budget_bytes(&mut self, bytes_per_frame: usize) {
        self.streaming_upload_budget_bytes = bytes_per_frame.max(64 * 1024);
    }

    /// Returns the active per-frame GPU streaming upload byte budget (`AST-009`).
    #[must_use]
    pub const fn streaming_upload_budget_bytes(&self) -> usize {
        self.streaming_upload_budget_bytes
    }

    #[must_use]
    pub fn mesh_count(&self) -> usize {
        self.meshes.len()
    }

    #[must_use]
    pub fn material_count(&self) -> usize {
        self.materials.len()
    }

    #[must_use]
    pub fn texture_count(&self) -> usize {
        self.textures.len()
    }

    #[must_use]
    pub fn ui_texture_count(&self) -> usize {
        self.ui_textures.len()
    }

    #[must_use]
    pub fn ui_textures(&self) -> &[RuntimeTextureAsset] {
        &self.ui_textures
    }

    #[must_use]
    pub fn meshes(&self) -> &BTreeMap<u32, RuntimeMeshAsset> {
        &self.meshes
    }

    #[must_use]
    pub fn prev_deformable_positions(&self, mesh_id: u32) -> Option<&[[f32; 3]]> {
        self.prev_deformable_positions
            .get(&mesh_id)
            .map(Vec::as_slice)
    }

    #[must_use]
    pub fn materials(&self) -> &[RuntimeMaterialDesc] {
        &self.materials
    }

    #[must_use]
    pub fn textures(&self) -> &[RuntimeTextureAsset] {
        &self.textures
    }

    #[must_use]
    pub fn mesh_bounding_sphere(&self, mesh_asset_id: u32) -> (Vec3, f32) {
        self.mesh_bounding_spheres
            .get(&mesh_asset_id)
            .copied()
            .unwrap_or((Vec3::ZERO, 1.0))
    }

    /// Associates sorted distance LOD steps (`LOD1..LODn`) with `base_mesh_id`.
    pub fn register_mesh_lod_chain(&mut self, base_mesh_id: u32, mut lods: Vec<MeshLodStep>) {
        lods.sort_by(|a, b| a.min_distance_m.total_cmp(&b.min_distance_m));
        if lods.is_empty() {
            self.mesh_lod_chains.remove(&base_mesh_id);
        } else {
            self.mesh_lod_chains.insert(base_mesh_id, lods);
        }
    }

    /// Generates decimated LOD meshes (`(min_distance_m, target_ratio)`) from `base_mesh_id`,
    /// registers them on this store, and wires the automatic LOD chain, returning new mesh IDs.
    pub fn build_auto_lod_chain(
        &mut self,
        base_mesh_id: u32,
        distances_and_ratios: &[(f32, f32)],
    ) -> Vec<u32> {
        let Some(base_mesh) = self.meshes.get(&base_mesh_id).cloned() else {
            return Vec::new();
        };
        let mut created_ids = Vec::with_capacity(distances_and_ratios.len());
        let mut steps = Vec::with_capacity(distances_and_ratios.len());
        for &(dist, ratio) in distances_and_ratios {
            let decimated = base_mesh.generate_lod(ratio);
            let id = self.register_mesh(decimated);
            created_ids.push(id);
            steps.push(MeshLodStep {
                min_distance_m: dist.max(0.0),
                mesh_asset_id: id,
            });
        }
        self.register_mesh_lod_chain(base_mesh_id, steps);
        created_ids
    }

    /// Resolves the active LOD `mesh_asset_id` for `base_mesh_id` at `camera_distance_m`.
    #[must_use]
    pub fn resolve_mesh_lod(&self, base_mesh_id: u32, camera_distance_m: f32) -> u32 {
        let Some(steps) = self.mesh_lod_chains.get(&base_mesh_id) else {
            return base_mesh_id;
        };
        let mut chosen = base_mesh_id;
        for step in steps {
            if camera_distance_m >= step.min_distance_m
                && self.meshes.contains_key(&step.mesh_asset_id)
            {
                chosen = step.mesh_asset_id;
            }
        }
        chosen
    }

    pub fn insert_mesh(&mut self, mesh_asset_id: u32, mesh: RuntimeMeshAsset) {
        let bs = mesh.compute_bounding_sphere();
        if mesh.deformable {
            self.prev_deformable_positions
                .insert(mesh_asset_id, mesh.positions.clone());
        } else {
            self.prev_deformable_positions.remove(&mesh_asset_id);
        }
        self.mesh_bounding_spheres.insert(mesh_asset_id, bs);
        self.mesh_bind_bounding_spheres.insert(mesh_asset_id, bs);
        self.meshes.insert(mesh_asset_id, mesh);
        self.topology_generation = self.topology_generation.wrapping_add(1);
    }

    pub fn register_mesh(&mut self, mesh: RuntimeMeshAsset) -> u32 {
        let next_id = self
            .meshes
            .keys()
            .rev()
            .find(|&&k| k < Self::TERRAIN_MESH_ID)
            .map_or(2, |&k| k + 1);
        self.insert_mesh(next_id, mesh);
        next_id
    }

    /// Unloads a streamed or dynamic mesh from [`EngineAssetStore`] and advances `topology_generation`.
    pub fn remove_mesh(&mut self, mesh_asset_id: u32) -> bool {
        self.prev_deformable_positions.remove(&mesh_asset_id);
        self.deformable_vertex_colors.remove(&mesh_asset_id);
        self.mesh_bounding_spheres.remove(&mesh_asset_id);
        self.mesh_bind_bounding_spheres.remove(&mesh_asset_id);
        self.mesh_lod_chains.remove(&mesh_asset_id);
        self.gpu_skin_streams.remove(&mesh_asset_id);
        #[cfg(feature = "animation")]
        self.skinned_rigs.remove(&mesh_asset_id);
        self.dirty_deformable_meshes.remove(&mesh_asset_id);
        self.dirty_deformable_full_rebuild.remove(&mesh_asset_id);
        let existed = self.meshes.remove(&mesh_asset_id).is_some();
        if existed {
            self.topology_generation = self.topology_generation.wrapping_add(1);
        }
        existed
    }

    pub fn update_deformable_mesh(
        &mut self,
        mesh_asset_id: u32,
        new_positions: Vec<[f32; 3]>,
        new_normals: Vec<[f32; 3]>,
    ) -> bool {
        let Some(entry) = self.meshes.get_mut(&mesh_asset_id) else {
            return false;
        };
        if !entry.deformable
            || entry.positions.len() != new_positions.len()
            || new_normals.len() != new_positions.len()
        {
            return false;
        }
        let prev = std::mem::replace(&mut entry.positions, new_positions);
        self.prev_deformable_positions.insert(mesh_asset_id, prev);
        entry.normals = new_normals;
        let bs = entry.compute_bounding_sphere();
        self.mesh_bounding_spheres.insert(mesh_asset_id, bs);
        self.dirty_deformable_meshes.insert(mesh_asset_id);
        true
    }

    /// Zero-allocation slice update for deformable mesh positions and normals (`AR-001`, `GEN-008`).
    ///
    /// Copies existing positions into `prev_deformable_positions` without reallocating once warmed
    /// up, copies `new_positions` and `new_normals` in place, updates bounding spheres, and marks
    /// the mesh dirty for GPU BLAS refit.
    pub fn update_deformable_mesh_slices(
        &mut self,
        id: u32,
        new_positions: &[[f32; 3]],
        new_normals: &[[f32; 3]],
    ) -> bool {
        let Some(entry) = self.meshes.get_mut(&id) else {
            return false;
        };
        let v_len = new_positions.len();
        if !entry.deformable || entry.positions.len() != v_len || new_normals.len() != v_len {
            return false;
        }
        let prev = self.prev_deformable_positions.entry(id).or_default();
        prev.clear();
        prev.extend_from_slice(&entry.positions);
        entry.positions.copy_from_slice(new_positions);
        if entry.normals.len() == v_len {
            entry.normals.copy_from_slice(new_normals);
        } else {
            entry.normals.clear();
            entry.normals.extend_from_slice(new_normals);
        }
        let bs = entry.compute_bounding_sphere();
        self.mesh_bounding_spheres.insert(id, bs);
        self.dirty_deformable_meshes.insert(id);
        true
    }

    /// Zero-allocation slice update for deformable mesh positions, normals, UVs, and linear RGBA
    /// per-vertex colors (`AR-001`, `GEN-008`).
    pub fn update_deformable_mesh_with_uvs_and_colors_slices(
        &mut self,
        id: u32,
        new_positions: &[[f32; 3]],
        new_normals: &[[f32; 3]],
        new_uvs: &[[f32; 2]],
        new_colors: &[[f32; 4]],
    ) -> bool {
        let Some(entry) = self.meshes.get_mut(&id) else {
            return false;
        };
        let v_len = new_positions.len();
        if !entry.deformable
            || entry.positions.len() != v_len
            || new_normals.len() != v_len
            || new_uvs.len() != v_len
            || (!new_colors.is_empty() && new_colors.len() != v_len)
        {
            return false;
        }
        let prev = self.prev_deformable_positions.entry(id).or_default();
        prev.clear();
        prev.extend_from_slice(new_positions);
        entry.positions.copy_from_slice(new_positions);
        if entry.normals.len() == v_len {
            entry.normals.copy_from_slice(new_normals);
        } else {
            entry.normals.clear();
            entry.normals.extend_from_slice(new_normals);
        }
        if entry.uvs.len() == v_len {
            entry.uvs.copy_from_slice(new_uvs);
        } else {
            entry.uvs.clear();
            entry.uvs.extend_from_slice(new_uvs);
        }
        if new_colors.is_empty() {
            self.deformable_vertex_colors.remove(&id);
        } else {
            let dst = self.deformable_vertex_colors.entry(id).or_default();
            dst.clear();
            dst.extend(
                new_colors
                    .iter()
                    .copied()
                    .map(Self::pack_linear_rgba_vertex_color),
            );
        }
        let bs = entry.compute_bounding_sphere();
        self.mesh_bounding_spheres.insert(id, bs);
        self.dirty_deformable_meshes.insert(id);
        self.dirty_deformable_full_rebuild.insert(id);
        true
    }

    /// Zero-allocation in-place deformable mesh mutator (`AR-001`, `GEN-008`).
    ///
    /// Preserves current positions into `prev_deformable_positions` without allocating once warmed
    /// up, invokes `f(&mut positions, &mut normals, &mut uvs, &mut linear_rgba_colors)`, packs any
    /// written colors, recomputes bounding spheres, and marks the mesh dirty.
    pub fn mutate_deformable_mesh_in_place<F>(&mut self, id: u32, f: F) -> bool
    where
        F: FnOnce(&mut Vec<[f32; 3]>, &mut Vec<[f32; 3]>, &mut Vec<[f32; 2]>, &mut Vec<[f32; 4]>),
    {
        let Some(entry) = self.meshes.get_mut(&id) else {
            return false;
        };
        if !entry.deformable {
            return false;
        }
        let prev = self.prev_deformable_positions.entry(id).or_default();
        prev.clear();
        prev.extend_from_slice(&entry.positions);

        self.deformable_color_scratch.clear();
        f(
            &mut entry.positions,
            &mut entry.normals,
            &mut entry.uvs,
            &mut self.deformable_color_scratch,
        );

        let v_len = entry.positions.len();
        if entry.normals.len() != v_len {
            entry.normals.resize(v_len, [0.0, 1.0, 0.0]);
        }
        if entry.uvs.len() != v_len {
            entry.uvs.resize(v_len, [0.0, 0.0]);
        }
        if prev.len() != v_len {
            prev.clear();
            prev.extend_from_slice(&entry.positions);
        }
        if !self.deformable_color_scratch.is_empty() && self.deformable_color_scratch.len() == v_len
        {
            let dst = self.deformable_vertex_colors.entry(id).or_default();
            dst.clear();
            dst.extend(
                self.deformable_color_scratch
                    .iter()
                    .copied()
                    .map(Self::pack_linear_rgba_vertex_color),
            );
            self.dirty_deformable_full_rebuild.insert(id);
        }
        let bs = entry.compute_bounding_sphere();
        self.mesh_bounding_spheres.insert(id, bs);
        self.dirty_deformable_meshes.insert(id);
        true
    }

    /// Packs a linear-light `[r, g, b, a]` vertex color (`0.0..=1.0`) into a non-zero `u32`
    /// (`sqrt` gamma-2.0 `R8G8B8` + linear `A8`, reserving `0` for default `[1, 1, 1, 1]`).
    #[must_use]
    pub fn pack_linear_rgba_vertex_color(rgba: [f32; 4]) -> u32 {
        let enc_rgb = |v: f32| (v.clamp(0.0, 1.0).sqrt() * 255.0).round() as u32;
        let r8 = enc_rgb(rgba[0]) & 0xFF;
        let g8 = enc_rgb(rgba[1]) & 0xFF;
        let b8 = enc_rgb(rgba[2]) & 0xFF;
        let a8 = ((rgba[3].clamp(0.0, 1.0) * 255.0).round() as u32) & 0xFF;
        let packed = r8 | (g8 << 8) | (b8 << 16) | (a8 << 24);
        if packed == 0 {
            1
        } else {
            packed
        }
    }

    /// Updates positions, normals, dynamic flipbook UVs, and packed per-vertex colors on a
    /// deformable sprite/ribbon pool mesh without bumping `topology_generation`.
    pub fn update_deformable_mesh_with_uvs_and_colors(
        &mut self,
        mesh_asset_id: u32,
        new_positions: Vec<[f32; 3]>,
        new_normals: Vec<[f32; 3]>,
        new_uvs: Vec<[f32; 2]>,
        packed_colors: Vec<u32>,
    ) -> bool {
        let Some(entry) = self.meshes.get_mut(&mesh_asset_id) else {
            return false;
        };
        let v_len = new_positions.len();
        if !entry.deformable
            || entry.positions.len() != v_len
            || new_normals.len() != v_len
            || new_uvs.len() != v_len
            || (!packed_colors.is_empty() && packed_colors.len() != v_len)
        {
            return false;
        }
        // Snap previous positions to current on pooled dynamic sprites so recycled particle quads
        // never synthesize giant cross-map velocity vectors!
        self.prev_deformable_positions
            .insert(mesh_asset_id, new_positions.clone());
        entry.positions = new_positions;
        entry.normals = new_normals;
        entry.uvs = new_uvs;
        if packed_colors.is_empty() {
            self.deformable_vertex_colors.remove(&mesh_asset_id);
        } else {
            self.deformable_vertex_colors
                .insert(mesh_asset_id, packed_colors);
        }
        let bs = entry.compute_bounding_sphere();
        self.mesh_bounding_spheres.insert(mesh_asset_id, bs);
        self.dirty_deformable_meshes.insert(mesh_asset_id);
        self.dirty_deformable_full_rebuild.insert(mesh_asset_id);
        true
    }

    /// Consumes whether `mesh_asset_id` requires a full `BLAS` rebuild (`BUILD`) due to UV/color/cell
    /// repacking, returning `false` when an in-place position/normal refit (`UPDATE`) suffices.
    #[must_use]
    pub fn take_deformable_full_rebuild(&mut self, mesh_asset_id: u32) -> bool {
        self.dirty_deformable_full_rebuild.remove(&mesh_asset_id)
    }

    #[must_use]
    pub fn deformable_vertex_colors(&self, mesh_id: u32) -> Option<&[u32]> {
        self.deformable_vertex_colors
            .get(&mesh_id)
            .map(Vec::as_slice)
    }

    pub fn take_dirty_deformable_meshes(&mut self) -> Vec<u32> {
        let out: Vec<u32> = self.dirty_deformable_meshes.iter().copied().collect();
        self.dirty_deformable_meshes.clear();
        out
    }

    /// Drains dirty deformable mesh IDs into `out` while retaining caller capacity (`GEN-008`).
    pub fn drain_dirty_deformable_meshes_into(&mut self, out: &mut Vec<u32>) {
        out.clear();
        out.extend(self.dirty_deformable_meshes.iter().copied());
        self.dirty_deformable_meshes.clear();
    }

    /// Drains dirty texture IDs into `out` while retaining `self.dirty_textures` capacity (`GEN-008`).
    pub fn drain_dirty_textures_into(&mut self, out: &mut Vec<u32>) {
        out.clear();
        out.append(&mut self.dirty_textures);
    }

    pub fn register_rgba8_texture(&mut self, width: u32, height: u32, rgba8: Vec<u8>) -> u32 {
        let id = self.textures.len() as u32;
        self.textures.push(RuntimeTextureAsset {
            width: width.max(1),
            height: height.max(1),
            rgba8,
        });
        self.topology_generation = self.topology_generation.wrapping_add(1);
        id
    }

    pub fn update_rgba8_texture(
        &mut self,
        texture_id: u32,
        width: u32,
        height: u32,
        rgba8: Vec<u8>,
    ) -> bool {
        let Some(entry) = self.textures.get_mut(texture_id as usize) else {
            return false;
        };
        entry.width = width.max(1);
        entry.height = height.max(1);
        entry.rgba8 = rgba8;
        if !self.dirty_textures.contains(&texture_id) {
            self.dirty_textures.push(texture_id);
        }
        true
    }

    pub fn take_dirty_textures(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.dirty_textures)
    }

    /// Registers a high-resolution (`<= 1024×1024`) 2D UI sprite or bitmap font sheet into the
    /// dedicated `gUiHiResAtlas` without perturbing `topology_generation` or 3D `gPbrAtlas` tiles.
    pub fn register_ui_rgba8_texture(&mut self, width: u32, height: u32, rgba8: Vec<u8>) -> u32 {
        let id = self.ui_textures.len() as u32;
        self.ui_textures.push(RuntimeTextureAsset {
            width: width.max(1),
            height: height.max(1),
            rgba8,
        });
        Self::UI_TEXTURE_ID_FLAG | id
    }

    /// Updates an existing `gUiHiResAtlas` texture (e.g. `.ogm` FMV video playback) in place.
    pub fn update_ui_rgba8_texture(
        &mut self,
        texture_id: u32,
        width: u32,
        height: u32,
        rgba8: Vec<u8>,
    ) -> bool {
        let slot = texture_id & !Self::UI_TEXTURE_ID_FLAG;
        let Some(entry) = self.ui_textures.get_mut(slot as usize) else {
            return false;
        };
        entry.width = width.max(1);
        entry.height = height.max(1);
        entry.rgba8 = rgba8;
        if !self.dirty_ui_textures.contains(&slot) {
            self.dirty_ui_textures.push(slot);
        }
        true
    }

    /// Streams a borrowed `RGBA8` video/procedural frame (`e.g. VideoStreamDecoder::decode_next_frame`)
    /// into either a 3D PBR monitor texture or a `UI_TEXTURE_ID_FLAG` UI texture in-place with
    /// **zero heap allocations** whenever byte capacity matches (`AST-007`, `GEN-008`).
    pub fn stream_rgba8_texture_slice(
        &mut self,
        texture_id: u32,
        width: u32,
        height: u32,
        rgba8: &[u8],
    ) -> bool {
        if (texture_id & Self::UI_TEXTURE_ID_FLAG) != 0 {
            let slot = texture_id & !Self::UI_TEXTURE_ID_FLAG;
            let Some(entry) = self.ui_textures.get_mut(slot as usize) else {
                return false;
            };
            entry.width = width.max(1);
            entry.height = height.max(1);
            entry.rgba8.clear();
            entry.rgba8.extend_from_slice(rgba8);
            if !self.dirty_ui_textures.contains(&slot) {
                self.dirty_ui_textures.push(slot);
            }
            true
        } else {
            let Some(entry) = self.textures.get_mut(texture_id as usize) else {
                return false;
            };
            entry.width = width.max(1);
            entry.height = height.max(1);
            entry.rgba8.clear();
            entry.rgba8.extend_from_slice(rgba8);
            if !self.dirty_textures.contains(&texture_id) {
                self.dirty_textures.push(texture_id);
            }
            true
        }
    }

    /// Drains dirty UI texture slot indices into `out` while retaining capacity.
    pub fn drain_dirty_ui_textures_into(&mut self, out: &mut Vec<u32>) {
        out.clear();
        out.append(&mut self.dirty_ui_textures);
    }

    /// Registers a `512×512` mipmapped high-detail 3D material texture into `gHiResPbrArray`
    /// without consuming `256×256` `gPbrAtlas` tiles or perturbing `topology_generation`.
    pub fn register_hires_3d_rgba8_texture(
        &mut self,
        width: u32,
        height: u32,
        rgba8: Vec<u8>,
    ) -> u32 {
        let id = self.hires_3d_textures.len() as u32;
        self.hires_3d_textures.push(RuntimeTextureAsset {
            width: width.max(1),
            height: height.max(1),
            rgba8,
        });
        Self::HIRES_3D_TEXTURE_ID_FLAG | id
    }

    pub fn update_hires_3d_rgba8_texture(
        &mut self,
        texture_id: u32,
        width: u32,
        height: u32,
        rgba8: Vec<u8>,
    ) -> bool {
        let slot = texture_id & !Self::HIRES_3D_TEXTURE_ID_FLAG;
        let Some(entry) = self.hires_3d_textures.get_mut(slot as usize) else {
            return false;
        };
        entry.width = width.max(1);
        entry.height = height.max(1);
        entry.rgba8 = rgba8;
        if !self.dirty_hires_3d_textures.contains(&slot) {
            self.dirty_hires_3d_textures.push(slot);
        }
        true
    }

    #[must_use]
    pub fn hires_3d_texture_count(&self) -> usize {
        self.hires_3d_textures.len()
    }

    #[must_use]
    pub fn hires_3d_textures(&self) -> &[RuntimeTextureAsset] {
        &self.hires_3d_textures
    }

    pub fn drain_dirty_hires_3d_textures_into(&mut self, out: &mut Vec<u32>) {
        out.clear();
        out.append(&mut self.dirty_hires_3d_textures);
    }

    /// Registers a variable-resolution (`up to 4096×4096`), multi-mip (`1..=13`) hardware
    /// block-compressed (`BC1`–`BC7`) or uncompressed (`RGBA8`/`BGRA8`) 2D texture in `gBindlessTextures`
    /// without perturbing `topology_generation`.
    pub fn register_compressed_texture(&mut self, mut asset: CompressedTextureAsset) -> u32 {
        asset.width = asset.width.max(1);
        asset.height = asset.height.max(1);
        let id = self.compressed_textures.len() as u32;
        self.compressed_textures.push(asset);
        Self::BINDLESS_TEXTURE_ID_FLAG | id
    }

    /// Replaces a resident bindless 2D texture in `gBindlessTextures` at runtime.
    pub fn update_compressed_texture(
        &mut self,
        texture_id: u32,
        mut asset: CompressedTextureAsset,
    ) -> bool {
        let slot = texture_id & !Self::BINDLESS_TEXTURE_ID_FLAG;
        let Some(entry) = self.compressed_textures.get_mut(slot as usize) else {
            return false;
        };
        asset.width = asset.width.max(1);
        asset.height = asset.height.max(1);
        *entry = asset;
        if !self.dirty_compressed_textures.contains(&slot) {
            self.dirty_compressed_textures.push(slot);
        }
        true
    }

    #[must_use]
    pub fn compressed_texture_count(&self) -> usize {
        self.compressed_textures.len()
    }

    #[must_use]
    pub fn compressed_textures(&self) -> &[CompressedTextureAsset] {
        &self.compressed_textures
    }

    pub fn drain_dirty_compressed_textures_into(&mut self, out: &mut Vec<u32>) {
        out.clear();
        out.append(&mut self.dirty_compressed_textures);
    }

    /// Clears all resident bindless 2D textures (e.g. when transitioning between levels).
    pub fn clear_compressed_textures(&mut self) {
        self.compressed_textures.clear();
        self.dirty_compressed_textures.clear();
        self.topology_generation = self.topology_generation.wrapping_add(1);
    }

    /// Enqueues a GPU compute X-Ray particle simulation + deformable `BLAS` quad-expansion packet.
    pub fn queue_xray_particle_dispatch(&mut self, dispatch: GpuXrayParticleDispatch) {
        self.xray_particle_dispatches.push(dispatch);
    }

    /// Drains queued GPU compute X-Ray particle simulation packets into `out`.
    pub fn drain_xray_particle_dispatches_into(&mut self, out: &mut Vec<GpuXrayParticleDispatch>) {
        out.clear();
        out.append(&mut self.xray_particle_dispatches);
    }

    /// Stores the latest readback player status array (`1` = active, `0` = finished) for `epoch`.
    pub fn set_xray_particle_status(&mut self, epoch: u64, status: &[u32]) {
        self.xray_particle_status_epoch = epoch;
        self.xray_particle_status.clear();
        self.xray_particle_status.extend_from_slice(status);
    }

    /// Returns the most recently completed GPU particle player status array if its `epoch` matches.
    #[must_use]
    pub fn latest_xray_particle_status(&self, epoch: u64) -> Option<&[u32]> {
        (self.xray_particle_status_epoch == epoch && !self.xray_particle_status.is_empty())
            .then_some(self.xray_particle_status.as_slice())
    }

    #[must_use]
    pub const fn xray_particles_gpu_supported(&self) -> bool {
        self.xray_particles_gpu_supported
    }

    pub fn set_xray_particles_gpu_supported(&mut self, supported: bool) {
        self.xray_particles_gpu_supported = supported;
    }

    #[allow(dead_code)]
    const fn _reexport_core_types_marker(
        _f: Option<CompressedTextureFormat>,
        _m: Option<&CompressedTextureMip>,
        _s: Option<&GpuXrayParticleStaticTables>,
        _c: Option<&GpuXrayParticleCollisionTables>,
        _q: Option<GpuXrayParticleQuadSpan>,
        _p: Option<GpuXrayParticlePoolClear>,
    ) {
    }

    /// Sets one of the dual weather skybox horizontal `6×1` cubemap strips (`slot = 0` or `1`,
    /// faces ordered `[+X, -X, +Y, -Y, +Z, -Z]` in right-handed world space) without rebuilding BLASes.
    pub fn set_sky_cubemap_strip(
        &mut self,
        slot: usize,
        width: u32,
        height: u32,
        rgba8: Vec<u8>,
    ) -> bool {
        if slot >= 2
            || width < 6
            || height == 0
            || rgba8.len() < (width as usize) * (height as usize) * 4
        {
            return false;
        }
        self.sky_cubemap_strips[slot] = Some(RuntimeTextureAsset {
            width,
            height,
            rgba8,
        });
        self.sky_cubemap_dirty[slot] = true;
        true
    }

    pub fn clear_sky_cubemaps(&mut self) {
        self.sky_cubemap_strips = [None, None];
        self.sky_cubemap_dirty = [false, false];
    }

    #[must_use]
    pub fn sky_cubemap_strip(&self, slot: usize) -> Option<&RuntimeTextureAsset> {
        self.sky_cubemap_strips.get(slot).and_then(Option::as_ref)
    }

    pub fn take_sky_cubemap_dirty(&mut self, slot: usize) -> bool {
        if slot >= 2 {
            return false;
        }
        let d = self.sky_cubemap_dirty[slot];
        self.sky_cubemap_dirty[slot] = false;
        d
    }

    /// Sets the 2D scrolling weather cloud layer texture (`gSkyCloudsTex`).
    pub fn set_sky_clouds_rgba8(&mut self, width: u32, height: u32, rgba8: Vec<u8>) -> bool {
        if width == 0 || height == 0 || rgba8.len() < (width as usize) * (height as usize) * 4 {
            return false;
        }
        self.sky_clouds_texture = Some(RuntimeTextureAsset {
            width,
            height,
            rgba8,
        });
        self.sky_clouds_dirty = true;
        true
    }

    pub fn clear_sky_clouds(&mut self) {
        self.sky_clouds_texture = None;
        self.sky_clouds_dirty = false;
    }

    #[must_use]
    pub fn sky_clouds_texture(&self) -> Option<&RuntimeTextureAsset> {
        self.sky_clouds_texture.as_ref()
    }

    pub fn take_sky_clouds_dirty(&mut self) -> bool {
        let d = self.sky_clouds_dirty;
        self.sky_clouds_dirty = false;
        d
    }

    /// Registers bind-pose vertex attributes and skin weights for inline zero-readback GPU compute
    /// skinning (`csSkinVerticesBatch`) on `mesh_asset_id`.
    pub fn register_gpu_skin_stream(
        &mut self,
        mesh_asset_id: u32,
        bind_positions: Vec<[f32; 3]>,
        bind_normals: Vec<[f32; 3]>,
        bind_uvs: Vec<[f32; 2]>,
        bone_indices: Vec<[u32; 4]>,
        bone_weights: Vec<[f32; 4]>,
    ) -> bool {
        let v_len = bind_positions.len();
        if v_len == 0
            || bind_normals.len() != v_len
            || bind_uvs.len() != v_len
            || bone_indices.len() != v_len
            || bone_weights.len() != v_len
        {
            return false;
        }
        let Some(mesh) = self.meshes.get(&mesh_asset_id) else {
            return false;
        };
        if !mesh.deformable || mesh.positions.len() != v_len {
            return false;
        }
        self.gpu_skin_streams.insert(
            mesh_asset_id,
            GpuSkinStreamData {
                bind_positions,
                bind_normals,
                bind_uvs,
                bone_indices,
                bone_weights,
                curr_bones: Vec::new(),
                prev_bones: Vec::new(),
            },
        );
        true
    }

    /// Streams current and previous-frame column-major `4×4` bone palettes for `mesh_asset_id`
    /// without running CPU vertex loops; `VulkanRenderer` skins `gBatchBindVerts` directly on GPU!
    pub fn update_gpu_skin_bones(
        &mut self,
        mesh_asset_id: u32,
        curr_bones: &[[[f32; 4]; 4]],
        prev_bones: &[[[f32; 4]; 4]],
    ) -> bool {
        if curr_bones.is_empty() || prev_bones.len() != curr_bones.len() {
            return false;
        }
        let Some(stream) = self.gpu_skin_streams.get_mut(&mesh_asset_id) else {
            return false;
        };
        stream.curr_bones.clear();
        stream.curr_bones.extend_from_slice(curr_bones);
        stream.prev_bones.clear();
        stream.prev_bones.extend_from_slice(prev_bones);
        self.dirty_deformable_meshes.insert(mesh_asset_id);
        true
    }

    pub fn set_overlay_rgba8(
        &mut self,
        width: u32,
        height: u32,
        dst_rect: [u32; 4],
        letterbox_bars: bool,
        rgba8: Vec<u8>,
    ) {
        self.overlay_layer = Some(OverlayLayerDesc {
            width,
            height,
            dst_rect,
            letterbox_bars,
            rgba8,
        });
    }

    pub fn clear_overlay_rgba8(&mut self) {
        self.overlay_layer = None;
    }

    #[must_use]
    pub fn overlay_rgba8(&self) -> Option<&OverlayLayerDesc> {
        self.overlay_layer.as_ref()
    }

    pub fn register_material(&mut self, mat: RuntimeMaterialDesc) -> u32 {
        let slot = self.materials.len() as u32;
        self.materials.push(mat);
        self.topology_generation = self.topology_generation.wrapping_add(1);
        slot
    }

    pub fn update_material(&mut self, slot: u32, mat: RuntimeMaterialDesc) -> bool {
        let Some(dst) = self.materials.get_mut(slot as usize) else {
            return false;
        };
        *dst = mat;
        self.materials_dirty = true;
        true
    }

    #[must_use]
    pub fn surface_stamps(&self) -> &[SurfaceInteractionStamp] {
        &self.surface_stamps
    }

    pub fn clear_surface_stamps(&mut self) {
        self.surface_stamps.clear();
    }

    pub fn push_surface_stamp(&mut self, stamp: SurfaceInteractionStamp) {
        if stamp.is_sonar_wavefront {
            if self.surface_stamps.len() >= 32 {
                self.surface_stamps.remove(0);
            }
            self.surface_stamps.push(stamp);
            return;
        }
        if stamp.is_snow_track {
            if let Some(existing) = self.surface_stamps.iter_mut().rev().find(|s| {
                s.is_snow_track
                    && !s.is_sonar_wavefront
                    && (s.position - stamp.position).length_sq() < 0.12
            }) {
                existing.strength = existing.strength.max(stamp.strength);
                existing.radius_m = existing.radius_m.max(stamp.radius_m);
                existing.age_sec = existing.age_sec.min(stamp.age_sec);
                return;
            }
        } else if let Some(existing) = self.surface_stamps.iter_mut().rev().find(|s| {
            !s.is_snow_track
                && !s.is_sonar_wavefront
                && s.age_sec < 0.16
                && (s.position - stamp.position).length_sq() < 0.16
        }) {
            existing.strength = existing.strength.max(stamp.strength);
            return;
        }
        if self.surface_stamps.len() >= 32 {
            self.surface_stamps.remove(0);
        }
        self.surface_stamps.push(stamp);
    }

    pub fn step_surface_stamps(&mut self, dt_sec: f32) {
        if self.surface_stamps.is_empty() || dt_sec <= 0.0 {
            return;
        }
        for s in &mut self.surface_stamps {
            s.age_sec += dt_sec;
        }
        self.surface_stamps.retain(|s| {
            let max_age = if s.is_sonar_wavefront {
                2.6
            } else if s.is_snow_track {
                18.0
            } else {
                4.2
            };
            s.age_sec < max_age
        });
    }

    pub fn take_materials_dirty(&mut self) -> bool {
        let dirty = self.materials_dirty;
        self.materials_dirty = false;
        dirty
    }

    #[must_use]
    pub const fn gpu_compute_skinning_enabled(&self) -> bool {
        self.use_gpu_compute_skinning
    }

    pub fn set_gpu_compute_skinning_enabled(&mut self, enabled: bool) {
        self.use_gpu_compute_skinning = enabled;
    }

    #[must_use]
    pub const fn force_modern_raster_tier(&self) -> bool {
        self.force_modern_raster_tier
    }

    /// Forces `WindowedPersistentGpuCache` onto the non-RT GPU Compute `Visibility64` + `Hi-Z` +
    /// Clustered GGX PBR `Modern` rasterizer tier even on ray-tracing hardware (`REN-M01`..`REN-M05`).
    pub fn set_force_modern_raster_tier(&mut self, enabled: bool) {
        self.force_modern_raster_tier = enabled;
    }

    #[must_use]
    pub const fn bc7_material_array_enabled(&self) -> bool {
        self.use_bc7_material_array
    }

    pub fn set_bc7_material_array_enabled(&mut self, enabled: bool) {
        self.use_bc7_material_array = enabled;
    }

    #[must_use]
    pub fn gpu_skin_stream(&self, mesh_asset_id: u32) -> Option<&GpuSkinStreamData> {
        self.gpu_skin_streams.get(&mesh_asset_id)
    }

    #[must_use]
    pub const fn terrain(&self) -> Option<&RuntimeTerrainDesc> {
        self.active_terrain.as_ref()
    }

    /// Samples world-space terrain elevation at `(world_x, world_z)` if a terrain is active.
    #[must_use]
    pub fn sample_terrain_height(&self, world_x: f32, world_z: f32) -> Option<f32> {
        self.active_terrain
            .as_ref()
            .map(|t| t.sample_height_and_normal(world_x, world_z).0)
    }

    /// Registers a direct GPU heightfield terrain at [`Self::TERRAIN_MESH_ID`] without spawning ECS entities.
    pub fn set_terrain(&mut self, terrain: RuntimeTerrainDesc) -> u32 {
        let mesh = RuntimeMeshAsset::heightmap(
            &terrain.heights,
            terrain.cols,
            terrain.rows,
            terrain.world_size,
        );
        self.insert_mesh(Self::TERRAIN_MESH_ID, mesh);
        self.active_terrain = Some(terrain);
        Self::TERRAIN_MESH_ID
    }

    pub fn clear_terrain(&mut self) {
        self.active_terrain = None;
        let _ = self.remove_mesh(Self::TERRAIN_MESH_ID);
    }

    fn build_foliage_tuft_mesh() -> RuntimeMeshAsset {
        RuntimeMeshAsset {
            positions: vec![
                [-0.18, 0.0, 0.0],
                [0.18, 0.0, 0.0],
                [0.0, 0.85, 0.0],
                [0.0, 0.0, -0.18],
                [0.0, 0.0, 0.18],
                [0.0, 0.85, 0.0],
            ],
            normals: vec![
                [0.0, 0.45, 0.89],
                [0.0, 0.45, 0.89],
                [0.0, 1.0, 0.0],
                [0.89, 0.45, 0.0],
                [0.89, 0.45, 0.0],
                [0.0, 1.0, 0.0],
            ],
            uvs: vec![
                [0.0, 1.0],
                [1.0, 1.0],
                [0.5, 0.0],
                [0.0, 1.0],
                [1.0, 1.0],
                [0.5, 0.0],
            ],
            indices: vec![0, 1, 2, 0, 2, 1, 3, 4, 5, 3, 5, 4],
            deformable: false,
        }
    }

    /// Scatters a wind-animated GPU foliage layer across the active terrain (or flat ground) with
    /// **zero** per-blade ECS entities, returning the number of scattered seed blades (`SHD-004`).
    pub fn add_foliage_layer(&mut self, layer: RuntimeFoliageLayerDesc) -> usize {
        if layer.mesh_asset_id == Self::FOLIAGE_TUFT_MESH_ID
            && !self.meshes.contains_key(&Self::FOLIAGE_TUFT_MESH_ID)
        {
            self.insert_mesh(Self::FOLIAGE_TUFT_MESH_ID, Self::build_foliage_tuft_mesh());
        }
        let sp = layer.spacing_m.max(0.35);
        let (half_x, half_z, cx, cz) = if let Some(ref terr) = self.active_terrain {
            (
                terr.world_size.x.abs() * 0.5,
                terr.world_size.z.abs() * 0.5,
                terr.center.x,
                terr.center.z,
            )
        } else {
            (
                layer.area_half_extents_xz[0].abs().max(1.0),
                layer.area_half_extents_xz[1].abs().max(1.0),
                0.0,
                0.0,
            )
        };
        let steps_x = ((half_x * 2.0) / sp).floor().max(1.0) as usize;
        let steps_z = ((half_z * 2.0) / sp).floor().max(1.0) as usize;
        let mut rng = if layer.seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            layer.seed
        };
        let mut next_u = || -> f32 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            ((rng >> 40) as u32 as f32) / ((1u32 << 24) as f32)
        };

        let mut seeds = Vec::new();
        'outer: for iz in 0..steps_z {
            for ix in 0..steps_x {
                if seeds.len() >= 6_144 {
                    break 'outer;
                }
                let jx = (next_u() - 0.5) * sp * 0.85;
                let jz = (next_u() - 0.5) * sp * 0.85;
                let wx = cx - half_x + ((ix as f32) + 0.5) * sp + jx;
                let wz = cz - half_z + ((iz as f32) + 0.5) * sp + jz;
                let (wy, ny) = if let Some(ref terr) = self.active_terrain {
                    let (h, n) = terr.sample_height_and_normal(wx, wz);
                    (h, n.y)
                } else {
                    (0.0, 1.0)
                };
                if ny < layer.min_slope_ny || wy > layer.max_altitude_m {
                    continue;
                }
                let scale =
                    layer.min_scale + next_u() * (layer.max_scale - layer.min_scale).max(0.0);
                let yaw = next_u() * std::f32::consts::TAU;
                let (yaw_sin, yaw_cos) = yaw.sin_cos();
                let phase = next_u() * std::f32::consts::TAU;
                seeds.push(FoliageBladeSeed {
                    position: Vec3::new(wx, wy, wz),
                    yaw_sin,
                    yaw_cos,
                    scale: scale.max(0.05),
                    phase,
                });
            }
        }
        let count = seeds.len();
        self.foliage_layers.push((layer, seeds));
        count
    }

    pub fn clear_foliage_layers(&mut self) {
        self.foliage_layers.clear();
    }

    #[must_use]
    pub fn foliage_seed_count(&self) -> usize {
        self.foliage_layers.iter().map(|(_, s)| s.len()).sum()
    }

    fn build_vfx_quad_mesh() -> RuntimeMeshAsset {
        RuntimeMeshAsset {
            positions: vec![
                [-0.5, -0.5, 0.0],
                [0.5, -0.5, 0.0],
                [0.5, 0.5, 0.0],
                [-0.5, 0.5, 0.0],
            ],
            normals: vec![[0.0, 0.0, 1.0]; 4],
            uvs: vec![[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
            indices: vec![0, 1, 2, 0, 2, 3, 0, 2, 1, 0, 3, 2],
            deformable: false,
        }
    }

    /// Spawns a live 3D GPU-instanced or `65K`-pool GPU-compute curl-noise VFX emitter (`0` ECS entities)
    /// and returns its `emitter_id`.
    pub fn spawn_vfx_emitter(&mut self, desc: RuntimeVfxEmitterDesc) -> u32 {
        if !self.gpu_vfx_engaged && !self.meshes.contains_key(&Self::VFX_QUAD_MESH_ID) {
            self.insert_mesh(Self::VFX_QUAD_MESH_ID, Self::build_vfx_quad_mesh());
        }
        let id = self.vfx_emitters.len() as u32;
        let gpu_pool_cap = desc.max_particles.clamp(1, GPU_VFX_POOL_CAPACITY);
        let gpu_pool_first =
            if self.gpu_vfx_pool_cursor.saturating_add(gpu_pool_cap) <= GPU_VFX_POOL_CAPACITY {
                let first = self.gpu_vfx_pool_cursor;
                self.gpu_vfx_pool_cursor += gpu_pool_cap;
                first
            } else {
                self.gpu_vfx_pool_cursor = gpu_pool_cap.min(GPU_VFX_POOL_CAPACITY);
                0
            };
        let cpu_cap = if self.gpu_vfx_engaged {
            0
        } else {
            desc.max_particles.clamp(1, 2_048) as usize
        };
        let rng_state = if desc.seed == 0 {
            0x9E37_79B9_7F4A_7C15 ^ u64::from(id + 1)
        } else {
            (u64::from(desc.seed) << 1) | 1
        };
        self.vfx_emitters.push(RuntimeVfxEmitterState {
            desc,
            particles: Vec::with_capacity(cpu_cap),
            spawn_accum: 0.0,
            rng_state,
            gpu_pool_first,
            gpu_pool_cap,
            gpu_spawn_cursor: 0,
            pending_gpu_spawns: 0,
        });
        id
    }

    /// Emits an immediate burst of `count` 3D particles from `emitter_id` (`O(1)` when persistent GPU VFX is active!).
    pub fn emit_vfx_burst(&mut self, emitter_id: u32, count: usize) -> usize {
        let gpu_active = self.gpu_vfx_engaged;
        self.vfx_emitters
            .get_mut(emitter_id as usize)
            .map_or(0, |em| {
                let req = (count as u32).min(em.gpu_pool_cap);
                em.pending_gpu_spawns = em
                    .pending_gpu_spawns
                    .saturating_add(req)
                    .min(em.gpu_pool_cap);
                if gpu_active {
                    req as usize
                } else {
                    em.emit_burst(count)
                }
            })
    }

    /// Updates the world-space emission origin of `emitter_id` (e.g. attached to a moving projectile).
    pub fn set_vfx_emitter_origin(&mut self, emitter_id: u32, origin: Vec3) -> bool {
        if let Some(em) = self.vfx_emitters.get_mut(emitter_id as usize) {
            em.desc.origin = origin;
            true
        } else {
            false
        }
    }

    pub fn clear_vfx_emitters(&mut self) {
        self.vfx_emitters.clear();
        self.gpu_vfx_pool_cursor = 0;
        self.gpu_vfx_pool_reset_pending = true;
    }

    /// Marks whether a hardware `65K`-particle `DEVICE_LOCAL` GPU compute VFX pool is active,
    /// bypassing all per-particle CPU simulation and billboard instance generation (`SHD-004`).
    pub fn set_gpu_vfx_engaged(&mut self, engaged: bool) {
        if self.gpu_vfx_engaged != engaged {
            self.gpu_vfx_engaged = engaged;
            if engaged {
                for em in &mut self.vfx_emitters {
                    if !em.particles.is_empty() {
                        em.pending_gpu_spawns = em
                            .pending_gpu_spawns
                            .saturating_add(em.particles.len() as u32)
                            .min(em.gpu_pool_cap);
                        em.particles.clear();
                    }
                }
            } else if !self.vfx_emitters.is_empty()
                && !self.meshes.contains_key(&Self::VFX_QUAD_MESH_ID)
            {
                self.insert_mesh(Self::VFX_QUAD_MESH_ID, Self::build_vfx_quad_mesh());
            }
        }
    }

    #[must_use]
    pub const fn gpu_vfx_engaged(&self) -> bool {
        self.gpu_vfx_engaged
    }

    #[must_use]
    pub fn vfx_emitter_count(&self) -> usize {
        self.vfx_emitters.len()
    }

    #[must_use]
    pub fn active_vfx_particle_count(&self) -> usize {
        if self.gpu_vfx_engaged {
            self.vfx_emitters
                .iter()
                .map(|e| (e.pending_gpu_spawns.max(e.gpu_spawn_cursor)) as usize)
                .sum()
        } else {
            self.vfx_emitters.iter().map(|e| e.particles.len()).sum()
        }
    }

    /// Drains per-emitter GPU compute commands (`O(emitters)`, `<= 64`) for persistent `65K` VRAM simulation.
    /// Returns `(dt_sec, active_pool_limit, reset_pool)`.
    pub fn drain_gpu_vfx_emitter_cmds_into(
        &mut self,
        out: &mut Vec<GpuVfxEmitterCmd>,
    ) -> (f32, u32, bool) {
        out.clear();
        let dt = self.gpu_vfx_last_dt_sec;
        self.gpu_vfx_last_dt_sec = 0.0;
        let reset = self.gpu_vfx_pool_reset_pending;
        self.gpu_vfx_pool_reset_pending = false;
        let mut active_limit = 0u32;
        let max_mat = self.materials.len().saturating_sub(1);

        for (ei, em) in self
            .vfx_emitters
            .iter_mut()
            .take(MAX_GPU_VFX_EMITTERS)
            .enumerate()
        {
            let cap = em.gpu_pool_cap.max(1);
            let spawn_cnt = em.pending_gpu_spawns.min(cap);
            let cursor = em.gpu_spawn_cursor % cap;
            em.gpu_spawn_cursor = (cursor + spawn_cnt) % cap;
            em.pending_gpu_spawns = 0;
            active_limit = active_limit.max(em.gpu_pool_first.saturating_add(cap));

            let mat = self
                .materials
                .get((em.desc.material_slot as usize).min(max_mat))
                .copied()
                .unwrap_or_default();
            let dir0 = em.desc.emit_direction.normalize_or_zero();
            let dir = if dir0 == Vec3::ZERO { Vec3::Y } else { dir0 };
            let blend_mode = u32::from(
                mat.particle_blend_mode >= 2
                    || (mat.emissive[0] + mat.emissive[1] + mat.emissive[2]) > 0.25,
            );
            let seed = if em.desc.seed == 0 {
                0xA53C_9E41u32.wrapping_add((ei as u32) * 0x9E37_79B9)
            } else {
                em.desc.seed
            };
            out.push(GpuVfxEmitterCmd {
                origin_spread: [
                    em.desc.origin.x,
                    em.desc.origin.y,
                    em.desc.origin.z,
                    em.desc.spread_cone_rad.max(0.0),
                ],
                dir_speed_min: [dir.x, dir.y, dir.z, em.desc.initial_speed_min],
                gravity_speed_max: [
                    em.desc.gravity.x,
                    em.desc.gravity.y,
                    em.desc.gravity.z,
                    em.desc.initial_speed_max,
                ],
                physics_params: [
                    em.desc.drag.max(0.0),
                    em.desc.curl_strength,
                    em.desc.curl_frequency.max(0.01),
                    em.desc.restitution.clamp(0.0, 1.0),
                ],
                life_size_floor: [
                    em.desc.lifetime_sec.max(0.05),
                    em.desc.start_size.max(0.005),
                    em.desc.end_size.max(0.002),
                    em.desc.floor_y.unwrap_or(-1.0e9),
                ],
                tint_rgba: [
                    (mat.base_color[0] + mat.emissive[0]).max(0.02),
                    (mat.base_color[1] + mat.emissive[1]).max(0.02),
                    (mat.base_color[2] + mat.emissive[2]).max(0.02),
                    mat.base_color[3].clamp(0.05, 1.0),
                ],
                pool_range: [em.gpu_pool_first, cap, cursor, spawn_cnt],
                stretch_seed_blend: [
                    em.desc.velocity_stretch.max(0.0).to_bits(),
                    seed,
                    blend_mode,
                    3,
                ],
            });
        }
        (dt, active_limit.min(GPU_VFX_POOL_CAPACITY), reset)
    }

    /// Steps all active 3D VFX emitters (`O(emitters)` with `0` per-particle CPU loops when
    /// [`Self::gpu_vfx_engaged`] is active; deterministic CPU curl-noise fallback when headless, `GEN-008`).
    pub fn step_vfx_emitters(&mut self, dt_sec: f32) {
        let dt = dt_sec.clamp(0.0, 0.1);
        if dt <= 0.0 {
            return;
        }
        self.gpu_vfx_last_dt_sec = (self.gpu_vfx_last_dt_sec + dt).min(0.25);
        for em in &mut self.vfx_emitters {
            em.spawn_accum += em.desc.spawn_rate_hz.max(0.0) * dt;
            let to_spawn = em.spawn_accum.floor() as usize;
            em.spawn_accum -= to_spawn as f32;
            if self.gpu_vfx_engaged {
                if to_spawn > 0 {
                    em.pending_gpu_spawns = em
                        .pending_gpu_spawns
                        .saturating_add(to_spawn as u32)
                        .min(em.gpu_pool_cap);
                }
                em.particles.clear();
                continue;
            }
            if to_spawn > 0 {
                let _ = em.emit_burst(to_spawn);
            }
            let grav = em.desc.gravity;
            let drag = (1.0 - em.desc.drag.max(0.0) * dt).max(0.0);
            let cs = em.desc.curl_strength;
            let cf = em.desc.curl_frequency.max(0.01);
            let floor_y = em.desc.floor_y;
            let rest = em.desc.restitution.clamp(0.0, 1.0);
            em.particles.retain_mut(|p| {
                p.age_sec += dt;
                if p.age_sec >= p.lifetime_sec {
                    return false;
                }
                p.prev_position = p.position;
                let q = p.position * cf;
                let curl = Vec3::new(
                    monorok_core::det_cos(q.y) - monorok_core::det_cos(q.z),
                    monorok_core::det_cos(q.z) - monorok_core::det_cos(q.x),
                    monorok_core::det_cos(q.x) - monorok_core::det_cos(q.y),
                ) * cs;
                p.velocity = (p.velocity + (grav + curl) * dt) * drag;
                p.position += p.velocity * dt;
                if let Some(fy) = floor_y {
                    if p.position.y < fy {
                        p.position.y = fy;
                        if p.velocity.y < 0.0 {
                            p.velocity.y = -p.velocity.y * rest;
                        }
                    }
                }
                true
            });
        }
    }

    /// Appends frustum- and distance-culled direct GPU instances for [`Self::terrain`] and all
    /// wind-sheared [`Self::add_foliage_layer`] layers (with exact `prev_transform_3x4` wind motion vectors!).
    #[allow(clippy::too_many_lines)]
    pub fn emit_terrain_and_foliage_instances(
        &self,
        camera_eye: Vec3,
        camera_forward: Vec3,
        curr_time_sec: f32,
        prev_time_sec: f32,
        max_instances: usize,
        out: &mut Vec<DirectGpuInstanceDesc>,
    ) {
        out.clear();
        if let Some(ref terr) = self.active_terrain {
            let tr = [
                [1.0, 0.0, 0.0, terr.center.x],
                [0.0, 1.0, 0.0, terr.center.y],
                [0.0, 0.0, 1.0, terr.center.z],
            ];
            out.push(DirectGpuInstanceDesc {
                mesh_asset_id: Self::TERRAIN_MESH_ID,
                material_slot: terr.material_slot,
                custom_id: 0x00FF_0000,
                cast_shadows: true,
                transform_3x4: tr,
                prev_transform_3x4: tr,
            });
        }

        let fwd = camera_forward.normalize_or_zero();
        for (layer, seeds) in &self.foliage_layers {
            let max_d = layer.cull_distance_m.max(1.0);
            let max_d2 = max_d * max_d;
            let w_len = (layer.wind_direction_xz[0] * layer.wind_direction_xz[0]
                + layer.wind_direction_xz[1] * layer.wind_direction_xz[1])
                .sqrt();
            let (wdx, wdz) = if w_len > 1e-4 {
                (
                    layer.wind_direction_xz[0] / w_len,
                    layer.wind_direction_xz[1] / w_len,
                )
            } else {
                (1.0, 0.0)
            };

            for (idx, seed) in seeds.iter().enumerate() {
                if out.len() >= max_instances {
                    return;
                }
                let rel = seed.position - camera_eye;
                let d2 = rel.length_sq();
                if d2 > max_d2 {
                    continue;
                }
                let dist = d2.sqrt();
                if dist > 3.5 && fwd != Vec3::ZERO && (rel / dist).dot(fwd) < -0.25 {
                    continue;
                }
                if dist > max_d * 0.65 && (idx & 1) == 1 {
                    continue;
                }

                let spatial_phase = seed.phase + seed.position.x * 0.17 + seed.position.z * 0.13;
                let gust_curr =
                    monorok_core::det_sin(curr_time_sec * layer.wind_speed + spatial_phase);
                let gust_prev =
                    monorok_core::det_sin(prev_time_sec * layer.wind_speed + spatial_phase);
                let bend_curr = (0.45 + 0.55 * gust_curr) * layer.wind_strength * seed.scale;
                let bend_prev = (0.45 + 0.55 * gust_prev) * layer.wind_strength * seed.scale;

                let sc = seed.scale;
                let c = seed.yaw_cos * sc;
                let s = seed.yaw_sin * sc;
                out.push(DirectGpuInstanceDesc {
                    mesh_asset_id: layer.mesh_asset_id,
                    material_slot: layer.material_slot,
                    custom_id: 0x00FF_1000 + (idx as u32),
                    cast_shadows: layer.cast_shadows,
                    transform_3x4: [
                        [c, wdx * bend_curr, s, seed.position.x],
                        [0.0, sc, 0.0, seed.position.y],
                        [-s, wdz * bend_curr, c, seed.position.z],
                    ],
                    prev_transform_3x4: [
                        [c, wdx * bend_prev, s, seed.position.x],
                        [0.0, sc, 0.0, seed.position.y],
                        [-s, wdz * bend_prev, c, seed.position.z],
                    ],
                });
            }
        }

        if !self.gpu_vfx_engaged && !self.vfx_emitters.is_empty() && out.len() < max_instances {
            let view_fwd = if fwd == Vec3::ZERO { Vec3::NEG_Z } else { fwd };
            let cam_right = {
                let r = view_fwd.cross(Vec3::Y).normalize_or_zero();
                if r == Vec3::ZERO {
                    Vec3::X
                } else {
                    r
                }
            };
            let cam_up = cam_right.cross(view_fwd).normalize_or_zero();
            let normal_z = -view_fwd;

            for (ei, em) in self.vfx_emitters.iter().enumerate() {
                for (pi, p) in em.particles.iter().enumerate() {
                    if out.len() >= max_instances {
                        return;
                    }
                    let t = (p.age_sec / p.lifetime_sec.max(1e-3)).clamp(0.0, 1.0);
                    let size = (em.desc.start_size + (em.desc.end_size - em.desc.start_size) * t)
                        .max(0.005);
                    let speed = p.velocity.length();
                    let (rx, uy) = if speed > 1e-3 && em.desc.velocity_stretch > 0.0 {
                        let v_dir = p.velocity / speed;
                        let stretch = size + speed * em.desc.velocity_stretch;
                        let side = v_dir.cross(view_fwd).normalize_or_zero();
                        let safe_side = if side == Vec3::ZERO { cam_right } else { side };
                        (safe_side * size, v_dir * stretch)
                    } else {
                        (cam_right * size, cam_up * size)
                    };
                    let nz = normal_z * size;
                    out.push(DirectGpuInstanceDesc {
                        mesh_asset_id: Self::VFX_QUAD_MESH_ID,
                        material_slot: em.desc.material_slot,
                        custom_id: 0x00FF_8000 + ((ei as u32) << 10) + (pi as u32),
                        cast_shadows: false,
                        transform_3x4: [
                            [rx.x, uy.x, nz.x, p.position.x],
                            [rx.y, uy.y, nz.y, p.position.y],
                            [rx.z, uy.z, nz.z, p.position.z],
                        ],
                        prev_transform_3x4: [
                            [rx.x, uy.x, nz.x, p.prev_position.x],
                            [rx.y, uy.y, nz.y, p.prev_position.y],
                            [rx.z, uy.z, nz.z, p.prev_position.z],
                        ],
                    });
                }
            }
        }
    }

    #[cfg(feature = "animation")]
    pub fn register_skinned_rig(&mut self, rig: RuntimeSkinnedRig) {
        let v_count = rig.bind_vertices.len();
        let uvs = self
            .meshes
            .get(&rig.mesh_asset_id)
            .map(|m| m.uvs.clone())
            .unwrap_or_default();
        let mut bind_positions = Vec::with_capacity(v_count);
        let mut bind_normals = Vec::with_capacity(v_count);
        let mut bind_uvs = Vec::with_capacity(v_count);
        let mut bone_indices = Vec::with_capacity(v_count);
        let mut bone_weights = Vec::with_capacity(v_count);
        for (i, bv) in rig.bind_vertices.iter().enumerate() {
            bind_positions.push([bv.bind_position.x, bv.bind_position.y, bv.bind_position.z]);
            let bn = rig.bind_normals.get(i).copied().unwrap_or(Vec3::Y);
            bind_normals.push([bn.x, bn.y, bn.z]);
            bind_uvs.push(uvs.get(i).copied().unwrap_or([0.0, 0.0]));
            bone_indices.push([
                u32::from(bv.bone_indices[0]),
                u32::from(bv.bone_indices[1]),
                u32::from(bv.bone_indices[2]),
                u32::from(bv.bone_indices[3]),
            ]);
            bone_weights.push(bv.bone_weights);
        }
        self.gpu_skin_streams.insert(
            rig.mesh_asset_id,
            GpuSkinStreamData {
                bind_positions,
                bind_normals,
                bind_uvs,
                bone_indices,
                bone_weights,
                curr_bones: Vec::new(),
                prev_bones: Vec::new(),
            },
        );
        self.skinned_rigs.insert(rig.mesh_asset_id, rig);
    }

    #[cfg(feature = "animation")]
    #[must_use]
    pub fn skinned_rig_count(&self) -> usize {
        self.skinned_rigs.len()
    }

    #[cfg(feature = "animation")]
    pub fn set_skinned_animation(
        &mut self,
        mesh_asset_id: u32,
        clip_index: usize,
        playback_speed: f32,
        looping: bool,
    ) -> bool {
        let Some(rig) = self.skinned_rigs.get_mut(&mesh_asset_id) else {
            return false;
        };
        if clip_index >= rig.clips.len() {
            return false;
        }
        rig.active_clip = clip_index;
        rig.playback_speed = playback_speed;
        rig.looping = looping;
        rig.playing = true;
        true
    }

    #[cfg(feature = "animation")]
    fn compute_skinned_bounds_from_palette(
        bind_sphere: (Vec3, f32),
        palette: &[monorok_math::Mat4],
    ) -> (Vec3, f32) {
        if palette.is_empty() {
            return bind_sphere;
        }
        let (bind_center, bind_radius) = bind_sphere;
        let mut min_c = Vec3::splat(f32::INFINITY);
        let mut max_c = Vec3::splat(f32::NEG_INFINITY);
        for mat in palette {
            let c = mat.transform_point3(bind_center);
            min_c = min_c.min(c);
            max_c = max_c.max(c);
        }
        let center = (min_c + max_c) * 0.5;
        let mut max_r = 0.01_f32;
        for mat in palette {
            let c = mat.transform_point3(bind_center);
            let sx = Vec3::new(mat.cols[0][0], mat.cols[0][1], mat.cols[0][2]).length();
            let sy = Vec3::new(mat.cols[1][0], mat.cols[1][1], mat.cols[1][2]).length();
            let sz = Vec3::new(mat.cols[2][0], mat.cols[2][1], mat.cols[2][2]).length();
            let max_scale = sx.max(sy).max(sz);
            let r_k = (c - center).length() + bind_radius * max_scale;
            if r_k > max_r {
                max_r = r_k;
            }
        }
        (center, max_r)
    }

    #[cfg(feature = "animation")]
    #[allow(clippy::too_many_lines)]
    pub fn step_all_skinned_rigs(&mut self, dt_sec: f32) -> usize {
        if self.skinned_rigs.is_empty() || dt_sec <= 0.0 {
            return 0;
        }
        let Self {
            ref mut meshes,
            ref mut mesh_bounding_spheres,
            ref mesh_bind_bounding_spheres,
            ref mut prev_deformable_positions,
            ref mut gpu_skin_streams,
            use_gpu_compute_skinning,
            ref mut skinned_rigs,
            ref mut skin_local_pose_scratch,
            ref mut skin_model_pose_scratch,
            ref mut skin_palette_scratch,
            ref mut dirty_deformable_meshes,
            ..
        } = *self;

        let mut count = 0usize;
        for (&mesh_id, rig) in skinned_rigs.iter_mut() {
            if !rig.playing || rig.clips.is_empty() || rig.skeleton.is_empty() {
                continue;
            }
            rig.time_sec += dt_sec * rig.playback_speed;
            let clip_idx = rig.active_clip.min(rig.clips.len() - 1);
            rig.clips[clip_idx].sample(
                &rig.skeleton,
                rig.time_sec,
                rig.looping,
                skin_local_pose_scratch,
            );
            if rig
                .skeleton
                .evaluate_skinning_palette(
                    skin_local_pose_scratch,
                    skin_model_pose_scratch,
                    skin_palette_scratch,
                )
                .is_err()
            {
                continue;
            }

            let has_gpu_stream = if let Some(stream) = gpu_skin_streams.get_mut(&mesh_id) {
                if stream.curr_bones.is_empty() {
                    stream
                        .prev_bones
                        .extend(skin_palette_scratch.iter().map(|m| m.cols));
                } else {
                    stream.prev_bones.clear();
                    stream.prev_bones.extend_from_slice(&stream.curr_bones);
                }
                stream.curr_bones.clear();
                stream
                    .curr_bones
                    .extend(skin_palette_scratch.iter().map(|m| m.cols));
                true
            } else {
                false
            };

            let Some(mesh) = meshes.get_mut(&mesh_id) else {
                continue;
            };
            let v_count = rig.bind_vertices.len();
            if !mesh.deformable || mesh.positions.len() != v_count {
                continue;
            }

            if use_gpu_compute_skinning && has_gpu_stream {
                let bind_bs = mesh_bind_bounding_spheres
                    .get(&mesh_id)
                    .copied()
                    .unwrap_or_else(|| mesh.compute_bounding_sphere());
                mesh_bounding_spheres.insert(
                    mesh_id,
                    Self::compute_skinned_bounds_from_palette(bind_bs, skin_palette_scratch),
                );
                dirty_deformable_meshes.insert(mesh_id);
                count += 1;
                continue;
            }

            rig.dual_buffer
                .skin_frame(&rig.bind_vertices, skin_palette_scratch);

            if mesh.normals.len() != v_count {
                mesh.normals.resize(v_count, [0.0, 1.0, 0.0]);
            }
            let prev_slice = prev_deformable_positions
                .entry(mesh_id)
                .or_insert_with(|| vec![[0.0; 3]; v_count]);
            if prev_slice.len() != v_count {
                prev_slice.resize(v_count, [0.0; 3]);
            }

            for vi in 0..v_count {
                let cp = rig.dual_buffer.current_positions[vi];
                let pp = rig.dual_buffer.previous_positions[vi];
                mesh.positions[vi] = [cp.x, cp.y, cp.z];
                prev_slice[vi] = [pp.x, pp.y, pp.z];

                let bind_nrm = rig.bind_normals.get(vi).copied().unwrap_or(Vec3::Y);
                let vtx = &rig.bind_vertices[vi];
                let mut n_acc = Vec3::ZERO;
                for lane in 0..4 {
                    let w = vtx.bone_weights[lane];
                    if w > 0.0 {
                        let mat = skin_palette_scratch
                            .get(vtx.bone_indices[lane] as usize)
                            .copied()
                            .unwrap_or(monorok_math::Mat4::IDENTITY);
                        let c0 = Vec3::new(mat.cols[0][0], mat.cols[0][1], mat.cols[0][2]);
                        let c1 = Vec3::new(mat.cols[1][0], mat.cols[1][1], mat.cols[1][2]);
                        let c2 = Vec3::new(mat.cols[2][0], mat.cols[2][1], mat.cols[2][2]);
                        n_acc += (c0 * bind_nrm.x + c1 * bind_nrm.y + c2 * bind_nrm.z) * w;
                    }
                }
                let n = n_acc.normalize_or_zero();
                mesh.normals[vi] = if n == Vec3::ZERO {
                    [0.0, 1.0, 0.0]
                } else {
                    [n.x, n.y, n.z]
                };
            }

            mesh_bounding_spheres.insert(mesh_id, mesh.compute_bounding_sphere());
            dirty_deformable_meshes.insert(mesh_id);
            count += 1;
        }
        count
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_lod_chain_and_live_3d_vfx_emitters_work_deterministically() {
        let mut store = EngineAssetStore::default();
        let hi_sphere = RuntimeMeshAsset::uv_sphere(1.0, 24, 16);
        let hi_tris = hi_sphere.indices.len() / 3;
        let base_id = store.register_mesh(hi_sphere);
        let lod_ids = store.build_auto_lod_chain(base_id, &[(20.0, 0.45), (50.0, 0.18)]);
        assert_eq!(lod_ids.len(), 2);
        let lod1_tris = store.meshes().get(&lod_ids[0]).unwrap().indices.len() / 3;
        let lod2_tris = store.meshes().get(&lod_ids[1]).unwrap().indices.len() / 3;
        assert!(lod1_tris < hi_tris);
        assert!(lod2_tris <= lod1_tris);
        assert_eq!(store.resolve_mesh_lod(base_id, 5.0), base_id);
        assert_eq!(store.resolve_mesh_lod(base_id, 25.0), lod_ids[0]);
        assert_eq!(store.resolve_mesh_lod(base_id, 75.0), lod_ids[1]);

        let em =
            store.spawn_vfx_emitter(RuntimeVfxEmitterDesc::sparks(Vec3::new(0.0, 1.5, -4.0), 1));
        assert_eq!(store.emit_vfx_burst(em, 24), 24);
        store.step_vfx_emitters(1.0 / 60.0);
        assert!(store.active_vfx_particle_count() >= 24);

        let mut direct = Vec::new();
        store.emit_terrain_and_foliage_instances(
            Vec3::new(0.0, 1.5, 2.0),
            Vec3::NEG_Z,
            0.032,
            0.016,
            512,
            &mut direct,
        );
        assert!(direct
            .iter()
            .any(|d| d.mesh_asset_id == EngineAssetStore::VFX_QUAD_MESH_ID));

        // Verify 65K GPU VFX pool engagement bypasses CPU per-particle loops & CPU instance expansion!
        let mut gpu_store = EngineAssetStore::default();
        gpu_store.set_gpu_vfx_engaged(true);
        let mut big_desc = RuntimeVfxEmitterDesc::sparks(Vec3::new(0.0, 2.0, -3.0), 1);
        big_desc.max_particles = 65_536;
        let big_em = gpu_store.spawn_vfx_emitter(big_desc);
        assert_eq!(gpu_store.emit_vfx_burst(big_em, 50_000), 50_000);
        gpu_store.step_vfx_emitters(1.0 / 60.0);
        direct.clear();
        gpu_store.emit_terrain_and_foliage_instances(
            Vec3::new(0.0, 1.5, 2.0),
            Vec3::NEG_Z,
            0.032,
            0.016,
            512,
            &mut direct,
        );
        assert!(
            direct.is_empty(),
            "expected zero CPU DirectGpuInstanceDesc expansion when GPU VFX pool is engaged"
        );
        let mut cmds = Vec::new();
        let (dt_drained, pool_limit, reset_flag) =
            gpu_store.drain_gpu_vfx_emitter_cmds_into(&mut cmds);
        assert!(dt_drained > 0.0);
        assert_eq!(pool_limit, 65_536);
        assert!(reset_flag);
        assert_eq!(cmds.len(), 1);
        assert!(cmds[0].pool_range[3] >= 50_000);
    }

    #[test]
    fn deformable_mesh_slice_and_in_place_mutators_zero_alloc_and_swap_prev() {
        let mut store = EngineAssetStore::default();
        let mesh_id = store.register_mesh(RuntimeMeshAsset {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            normals: vec![[0.0, 0.0, 1.0]; 3],
            uvs: vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            indices: vec![0, 1, 2],
            deformable: true,
        });

        // Owned update rejects mismatched normal lengths cleanly.
        assert!(!store.update_deformable_mesh(
            mesh_id,
            vec![[0.0, 0.0, 0.0]; 3],
            vec![[0.0, 1.0, 0.0]; 2],
        ));
        assert!(!store.update_deformable_mesh_slices(
            mesh_id,
            &[[0.0, 0.0, 0.0]; 3],
            &[[0.0, 1.0, 0.0]; 2],
        ));

        let pos_ptr_0 = store.meshes().get(&mesh_id).unwrap().positions.as_ptr();
        let prev_ptr_0 = store.prev_deformable_positions(mesh_id).unwrap().as_ptr();

        let p1 = [[2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [2.0, 1.0, 0.0]];
        let n1 = [[0.0, 1.0, 0.0]; 3];
        assert!(store.update_deformable_mesh_slices(mesh_id, &p1, &n1));
        assert_eq!(
            store.meshes().get(&mesh_id).unwrap().positions.as_ptr(),
            pos_ptr_0
        );
        assert_eq!(
            store.prev_deformable_positions(mesh_id).unwrap().as_ptr(),
            prev_ptr_0
        );
        assert_eq!(
            store.prev_deformable_positions(mesh_id).unwrap(),
            &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
        );
        assert_eq!(store.meshes().get(&mesh_id).unwrap().positions, p1);
        assert!(store.mesh_bounding_sphere(mesh_id).0.x > 1.5);

        // Repeated slice updates deduplicate dirty IDs and never reallocate.
        let p2 = [[4.0, 0.0, 0.0], [5.0, 0.0, 0.0], [4.0, 1.0, 0.0]];
        assert!(store.update_deformable_mesh_slices(mesh_id, &p2, &n1));
        assert_eq!(store.prev_deformable_positions(mesh_id).unwrap(), &p1);
        assert_eq!(store.take_dirty_deformable_meshes(), vec![mesh_id]);
        assert!(!store.take_deformable_full_rebuild(mesh_id));
    }

    #[test]
    fn deformable_mesh_in_place_mutator_uv_colors_and_remove_cleanup() {
        let mut store = EngineAssetStore::default();
        let p2 = [[4.0, 0.0, 0.0], [5.0, 0.0, 0.0], [4.0, 1.0, 0.0]];
        let n1 = [[0.0, 1.0, 0.0]; 3];
        let mesh_id = store.register_mesh(RuntimeMeshAsset {
            positions: p2.to_vec(),
            normals: n1.to_vec(),
            uvs: vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            indices: vec![0, 1, 2],
            deformable: true,
        });
        let pos_ptr_0 = store.meshes().get(&mesh_id).unwrap().positions.as_ptr();
        let prev_ptr_0 = store.prev_deformable_positions(mesh_id).unwrap().as_ptr();

        // In-place mutator swaps previous positions, updates bounds, packs colors, and stays zero-alloc once warmed up.
        assert!(
            store.mutate_deformable_mesh_in_place(mesh_id, |pos, nrm, uvs, cols| {
                for p in pos.iter_mut() {
                    p[0] += 10.0;
                }
                nrm.fill([1.0, 0.0, 0.0]);
                uvs[0] = [0.5, 0.5];
                cols.extend_from_slice(&[[1.0, 0.25, 0.0, 1.0]; 3]);
            })
        );
        assert_eq!(store.prev_deformable_positions(mesh_id).unwrap(), &p2);
        assert!((store.meshes().get(&mesh_id).unwrap().positions[0][0] - 14.0).abs() < 1e-5);
        assert!(store.mesh_bounding_sphere(mesh_id).0.x > 13.0);
        assert!(store.take_deformable_full_rebuild(mesh_id));
        let col_ptr_warm = store.deformable_vertex_colors(mesh_id).unwrap().as_ptr();

        // Second in-place mutation reuses positions, prev, and packed color buffers with zero realloc.
        assert!(
            store.mutate_deformable_mesh_in_place(mesh_id, |pos, _nrm, _uvs, cols| {
                for p in pos.iter_mut() {
                    p[1] += 2.0;
                }
                cols.extend_from_slice(&[[0.5, 0.5, 1.0, 1.0]; 3]);
            })
        );
        assert_eq!(
            store.meshes().get(&mesh_id).unwrap().positions.as_ptr(),
            pos_ptr_0
        );
        assert_eq!(
            store.prev_deformable_positions(mesh_id).unwrap().as_ptr(),
            prev_ptr_0
        );
        assert_eq!(
            store.deformable_vertex_colors(mesh_id).unwrap().as_ptr(),
            col_ptr_warm
        );

        // Slice UV + linear RGBA update reuses buffers and sets full rebuild flag.
        let p3 = [[6.0, 0.0, 0.0], [7.0, 0.0, 0.0], [6.0, 1.0, 0.0]];
        let uv3 = [[0.2, 0.3], [0.4, 0.5], [0.6, 0.7]];
        let c3 = [[0.2, 0.4, 0.6, 0.8]; 3];
        assert!(
            store.update_deformable_mesh_with_uvs_and_colors_slices(mesh_id, &p3, &n1, &uv3, &c3)
        );
        assert_eq!(
            store.deformable_vertex_colors(mesh_id).unwrap().as_ptr(),
            col_ptr_warm
        );
        assert_eq!(
            store.deformable_vertex_colors(mesh_id).unwrap()[0],
            EngineAssetStore::pack_linear_rgba_vertex_color(c3[0])
        );
        assert!(store.take_deformable_full_rebuild(mesh_id));

        // remove_mesh cleans up gpu_skin_streams without leaking.
        assert!(store.register_gpu_skin_stream(
            mesh_id,
            p3.to_vec(),
            n1.to_vec(),
            uv3.to_vec(),
            vec![[0, 0, 0, 0]; 3],
            vec![[1.0, 0.0, 0.0, 0.0]; 3],
        ));
        assert!(store.gpu_skin_stream(mesh_id).is_some());
        assert!(store.remove_mesh(mesh_id));
        assert!(store.gpu_skin_stream(mesh_id).is_none());
        assert_eq!(store.take_dirty_deformable_meshes(), Vec::<u32>::new());
    }

    #[cfg(feature = "animation")]
    #[test]
    fn gpu_compute_skinning_skips_cpu_vertex_loop_while_updating_palettes_and_bounds() {
        let mut store = EngineAssetStore::default();
        let bind_pos = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let mesh_id = store.register_mesh(RuntimeMeshAsset {
            positions: bind_pos.clone(),
            normals: vec![[0.0, 0.0, 1.0]; 3],
            uvs: vec![[0.0, 0.0]; 3],
            indices: vec![0, 1, 2],
            deformable: true,
        });

        let mut skel = monorok_anim::Skeleton::new();
        let root = skel
            .add_joint(
                "root",
                None,
                monorok_ecs::Transform::IDENTITY,
                monorok_math::Mat4::IDENTITY,
            )
            .unwrap();
        let mut clip = monorok_anim::AnimationClip::new("slide", 1.0);
        clip.tracks.push(monorok_anim::BoneTrack {
            bone: root,
            translations: vec![
                monorok_anim::Keyframe {
                    time_sec: 0.0,
                    value: Vec3::ZERO,
                },
                monorok_anim::Keyframe {
                    time_sec: 1.0,
                    value: Vec3::new(10.0, 0.0, 0.0),
                },
            ],
            rotations: Vec::new(),
        });
        let bind_vertices: Vec<monorok_anim::SkinVertex> = bind_pos
            .iter()
            .map(|&p| monorok_anim::SkinVertex {
                bind_position: Vec3::new(p[0], p[1], p[2]),
                bone_indices: [0, 0, 0, 0],
                bone_weights: [1.0, 0.0, 0.0, 0.0],
            })
            .collect();
        store.register_skinned_rig(RuntimeSkinnedRig {
            mesh_asset_id: mesh_id,
            bind_vertices,
            bind_normals: vec![Vec3::Z; 3],
            skeleton: skel,
            clips: vec![clip],
            active_clip: 0,
            playback_speed: 1.0,
            looping: true,
            playing: true,
            time_sec: 0.0,
            dual_buffer: monorok_anim::DualSkinnedMeshBuffer::with_vertex_count(3),
        });

        // Default `use_gpu_compute_skinning == true` skips CPU vertex mutation while updating palette + bounds.
        assert!(store.gpu_compute_skinning_enabled());
        assert_eq!(store.step_all_skinned_rigs(0.5), 1);
        assert_eq!(store.meshes().get(&mesh_id).unwrap().positions, bind_pos);
        let stream = store.gpu_skin_stream(mesh_id).unwrap();
        assert_eq!(stream.curr_bones.len(), 1);
        assert!((stream.curr_bones[0][3][0] - 5.0).abs() < 1e-4);
        assert!(store.mesh_bounding_sphere(mesh_id).0.x > 4.5);

        // Disabling GPU compute skinning engages CPU vertex skinning.
        store.set_gpu_compute_skinning_enabled(false);
        assert_eq!(store.step_all_skinned_rigs(0.25), 1);
        assert!((store.meshes().get(&mesh_id).unwrap().positions[0][0] - 7.5).abs() < 1e-4);

        // Removing the mesh cleans up both skinned_rigs and gpu_skin_streams.
        assert!(store.remove_mesh(mesh_id));
        assert_eq!(store.skinned_rig_count(), 0);
        assert!(store.gpu_skin_stream(mesh_id).is_none());
    }
}
