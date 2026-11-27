//! Scene environment (`SceneEnvironment`) and runtime mesh, multi-lobe Disney PBR material,
//! texture, surface interaction stamp, and skeletal animation rig store (`EngineAssetStore`)
//! (`API-004`, `REN-H02`..`REN-H06`, `ANIM-003`).

use std::collections::BTreeMap;

use monorok_core::{ArtStyleMode, DisplayTonemap, WeatherMode};
use monorok_math::Vec3;

/// Complete AAAA camera, sunlight, physical volumetric atmosphere, live GPU weather, and cinematic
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
        }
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

/// Retains runtime meshes, Disney PBR materials, decoded `RGBA8` textures, skeletal rigs, and
/// coupled physics surface interaction stamps.
#[derive(Clone, Debug)]
#[allow(clippy::struct_excessive_bools)]
pub struct EngineAssetStore {
    meshes: BTreeMap<u32, RuntimeMeshAsset>,
    prev_deformable_positions: BTreeMap<u32, Vec<[f32; 3]>>,
    materials: Vec<RuntimeMaterialDesc>,
    textures: Vec<RuntimeTextureAsset>,
    surface_stamps: Vec<SurfaceInteractionStamp>,
    overlay_layer: Option<OverlayLayerDesc>,
    gpu_skin_streams: BTreeMap<u32, GpuSkinStreamData>,
    use_gpu_compute_skinning: bool,
    use_bc7_material_array: bool,
    force_modern_raster_tier: bool,
    #[cfg(feature = "animation")]
    skinned_rigs: BTreeMap<u32, RuntimeSkinnedRig>,
    #[cfg(feature = "animation")]
    skin_local_pose_scratch: Vec<monorok_ecs::Transform>,
    #[cfg(feature = "animation")]
    skin_model_pose_scratch: Vec<monorok_ecs::Transform>,
    #[cfg(feature = "animation")]
    skin_palette_scratch: Vec<monorok_math::Mat4>,
    dirty_deformable_meshes: Vec<u32>,
    dirty_textures: Vec<u32>,
    materials_dirty: bool,
    topology_generation: u64,
}

impl Default for EngineAssetStore {
    fn default() -> Self {
        let mut meshes = BTreeMap::new();
        let cube = RuntimeMeshAsset::unit_cube();
        meshes.insert(0, cube.clone());
        meshes.insert(1, cube);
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
            prev_deformable_positions: BTreeMap::new(),
            materials,
            textures: Vec::new(),
            surface_stamps: Vec::new(),
            overlay_layer: None,
            gpu_skin_streams: BTreeMap::new(),
            use_gpu_compute_skinning: true,
            use_bc7_material_array: true,
            force_modern_raster_tier: false,
            #[cfg(feature = "animation")]
            skinned_rigs: BTreeMap::new(),
            #[cfg(feature = "animation")]
            skin_local_pose_scratch: Vec::new(),
            #[cfg(feature = "animation")]
            skin_model_pose_scratch: Vec::new(),
            #[cfg(feature = "animation")]
            skin_palette_scratch: Vec::new(),
            dirty_deformable_meshes: Vec::new(),
            dirty_textures: Vec::new(),
            materials_dirty: false,
            topology_generation: 1,
        }
    }
}

impl EngineAssetStore {
    #[must_use]
    pub const fn topology_generation(&self) -> u64 {
        self.topology_generation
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

    pub fn insert_mesh(&mut self, mesh_asset_id: u32, mesh: RuntimeMeshAsset) {
        if mesh.deformable {
            self.prev_deformable_positions
                .insert(mesh_asset_id, mesh.positions.clone());
        } else {
            self.prev_deformable_positions.remove(&mesh_asset_id);
        }
        self.meshes.insert(mesh_asset_id, mesh);
        self.topology_generation = self.topology_generation.wrapping_add(1);
    }

    pub fn register_mesh(&mut self, mesh: RuntimeMeshAsset) -> u32 {
        let next_id = self.meshes.keys().next_back().map_or(2, |&k| k + 1);
        self.insert_mesh(next_id, mesh);
        next_id
    }

    /// Unloads a streamed or dynamic mesh from [`EngineAssetStore`] and advances `topology_generation`.
    pub fn remove_mesh(&mut self, mesh_asset_id: u32) -> bool {
        self.prev_deformable_positions.remove(&mesh_asset_id);
        self.dirty_deformable_meshes
            .retain(|&id| id != mesh_asset_id);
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
        if !entry.deformable || entry.positions.len() != new_positions.len() {
            return false;
        }
        let prev = std::mem::replace(&mut entry.positions, new_positions);
        self.prev_deformable_positions.insert(mesh_asset_id, prev);
        entry.normals = new_normals;
        if !self.dirty_deformable_meshes.contains(&mesh_asset_id) {
            self.dirty_deformable_meshes.push(mesh_asset_id);
        }
        true
    }

    pub fn take_dirty_deformable_meshes(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.dirty_deformable_meshes)
    }

    /// Drains dirty deformable mesh IDs into `out` while retaining `self.dirty_deformable_meshes` capacity (`GEN-008`).
    pub fn drain_dirty_deformable_meshes_into(&mut self, out: &mut Vec<u32>) {
        out.clear();
        out.append(&mut self.dirty_deformable_meshes);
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
    #[allow(clippy::too_many_lines)]
    pub fn step_all_skinned_rigs(&mut self, dt_sec: f32) -> usize {
        if self.skinned_rigs.is_empty() || dt_sec <= 0.0 {
            return 0;
        }
        let Self {
            ref mut meshes,
            ref mut prev_deformable_positions,
            ref mut gpu_skin_streams,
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

            rig.dual_buffer
                .skin_frame(&rig.bind_vertices, skin_palette_scratch);

            if let Some(stream) = gpu_skin_streams.get_mut(&mesh_id) {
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
            }

            let Some(mesh) = meshes.get_mut(&mesh_id) else {
                continue;
            };
            let v_count = rig.dual_buffer.current_positions.len();
            if !mesh.deformable || mesh.positions.len() != v_count {
                continue;
            }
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

            if !dirty_deformable_meshes.contains(&mesh_id) {
                dirty_deformable_meshes.push(mesh_id);
            }
            count += 1;
        }
        count
    }
}
