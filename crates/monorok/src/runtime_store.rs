//! Runtime mesh, multi-lobe Disney PBR material, texture, and skeletal animation rig store
//! (`EngineAssetStore`) plus zero-copy `VulkanAaaaPipeline` + textured GPU UI/Sprite/Tilemap/MSDF
//! batch wiring for `Engine::run_windowed` and `Engine::run_app_windowed` (`REN-H02`..`REN-H06`, `ANIM-003`).

use std::collections::BTreeMap;

/// Runtime triangle mesh registered on [`crate::EngineContext`] for hardware ray-traced rendering.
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
            let n = monorok_core::Vec3::new(cos_t, slope_y, sin_t).normalize_or_zero();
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
            let center = monorok_core::Vec3::new(major_radius * cos_u, 0.0, major_radius * sin_u);
            for j in 0..=n_side {
                let v = (j as f32) / (n_side as f32);
                let (sin_v, cos_v) = (v * std::f32::consts::TAU).sin_cos();
                let n = monorok_core::Vec3::new(cos_u * cos_v, sin_v, sin_u * cos_v)
                    .normalize_or_zero();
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
        let curve_pt = |t: f32| -> monorok_core::Vec3 {
            monorok_core::Vec3::new(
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
                monorok_core::Vec3::X
            } else {
                monorok_core::Vec3::Y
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

    /// Generates a smooth-normal terrain mesh from a `cols × rows` height grid (`heights` in `[0, 1]` or world units)
    /// scaled across `size` (`(width_x, height_scale_y, depth_z)`).
    #[must_use]
    pub fn heightmap(heights: &[f32], cols: usize, rows: usize, size: monorok_core::Vec3) -> Self {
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
                let n = monorok_core::Vec3::new(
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
    /// Dielectric clearcoat layer intensity in `[0.0, 1.0]` (wet stone, car paint, lacquered hull).
    pub clearcoat: f32,
    pub clearcoat_roughness: f32,
    /// Charlie microfiber sheen intensity & roughness (cloth, velvet, moss).
    pub sheen_intensity: f32,
    pub sheen_roughness: f32,
    /// Thin-walled subsurface wrap & back-translucency in `[0.0, 1.0]` (foliage, wax candles, skin).
    pub subsurface: f32,
    /// Physical Index of Refraction (`1.01..=2.65`, e.g. `1.33` water, `1.52` crown glass, `2.42` diamond)
    /// active whenever `base_color[3] < 0.98 && alpha_cutoff <= 0.0`.
    pub ior: f32,
    /// Belcour-Barla (SIGGRAPH 2017) Airy thin-film soap-bubble / oil-slick / tempered-metal iridescence (`[0.0, 1.0]`).
    pub thin_film_iridescence: f32,
    /// Thin-film optical layer thickness in nanometers (`200.0..=800.0`).
    pub thin_film_thickness_nm: f32,
    /// Wilkie Hero-Wavelength Cauchy spectral dispersion strength (`[0.0, 1.0]`) splitting glass refraction & caustics into RGB spectra.
    pub spectral_dispersion: f32,
    /// Optional custom `RGBA8` texture slots returned by [`EngineAssetStore::register_rgba8_texture`].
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
    /// Builds a ray-traced dielectric glass / water / crystal material with Beer-Lambert tint,
    /// Snell entry/exit refraction, Cauchy spectral dispersion, and focused photon caustics!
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

    /// Builds a Belcour-Barla Airy thin-film iridescent metal or pearlescent scarab shell (`SIGGRAPH 2017`).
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

    /// Builds a 2-bounce standing-mirror or polished metallic reflector (`metallic = 0.98`).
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

    /// Builds a warm glowing subsurface wax / marble / jade material.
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
    pub bind_normals: Vec<monorok_core::Vec3>,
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
///
/// - Water ripple (`is_snow_track = false`, `is_sonar_wavefront = false`): expanding 3D water wave in rain.
/// - Snow track (`is_snow_track = true`): persistent compressed glazed snow track in blizzards.
/// - Sonar wavefront (`is_sonar_wavefront = true`): expanding 3D spherical echolocation pulse ring sweeping
///   across subterranean tunnel walls, floors, ceilings, and mirror reflections!
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SurfaceInteractionStamp {
    pub position: monorok_core::Vec3,
    pub radius_m: f32,
    pub age_sec: f32,
    pub strength: f32,
    pub is_snow_track: bool,
    pub is_sonar_wavefront: bool,
}

impl SurfaceInteractionStamp {
    /// Creates an expanding 3D GPU acoustic echolocation / sonar wavefront ring (`AUD-010`).
    #[must_use]
    pub const fn sonar_wavefront(
        position: monorok_core::Vec3,
        max_radius_m: f32,
        strength: f32,
    ) -> Self {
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

/// Retains runtime meshes, Disney PBR materials, decoded `RGBA8` textures, skeletal rigs, and
/// coupled physics surface interaction stamps registered via `EngineContext`.
#[derive(Clone, Debug)]
pub struct EngineAssetStore {
    meshes: BTreeMap<u32, RuntimeMeshAsset>,
    materials: Vec<RuntimeMaterialDesc>,
    textures: Vec<RuntimeTextureAsset>,
    surface_stamps: Vec<SurfaceInteractionStamp>,
    overlay_layer: Option<OverlayLayerDesc>,
    #[cfg(feature = "animation")]
    skinned_rigs: BTreeMap<u32, RuntimeSkinnedRig>,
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
            materials,
            textures: Vec::new(),
            surface_stamps: Vec::new(),
            overlay_layer: None,
            #[cfg(feature = "animation")]
            skinned_rigs: BTreeMap::new(),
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
    pub fn materials(&self) -> &[RuntimeMaterialDesc] {
        &self.materials
    }

    #[must_use]
    pub fn textures(&self) -> &[RuntimeTextureAsset] {
        &self.textures
    }

    /// Inserts or replaces a mesh under `mesh_asset_id` (`Renderable::meshlet_asset_id`).
    pub fn insert_mesh(&mut self, mesh_asset_id: u32, mesh: RuntimeMeshAsset) {
        self.meshes.insert(mesh_asset_id, mesh);
        self.topology_generation = self.topology_generation.wrapping_add(1);
    }

    /// Allocates the next unused `mesh_asset_id`, inserts `mesh`, and returns the new ID.
    pub fn register_mesh(&mut self, mesh: RuntimeMeshAsset) -> u32 {
        let next_id = self.meshes.keys().next_back().map_or(2, |&k| k + 1);
        self.insert_mesh(next_id, mesh);
        next_id
    }

    /// Updates vertex positions and normals of a deformable `RuntimeMeshAsset` in place so the GPU
    /// executes a fast `VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR` `BLAS` refit (`REN-H05`).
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
        entry.positions = new_positions;
        entry.normals = new_normals;
        if !self.dirty_deformable_meshes.contains(&mesh_asset_id) {
            self.dirty_deformable_meshes.push(mesh_asset_id);
        }
        true
    }

    #[cfg(all(feature = "backend-vulkan", feature = "shaders", target_os = "windows"))]
    pub(crate) fn take_dirty_deformable_meshes(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.dirty_deformable_meshes)
    }

    /// Registers a decoded `RGBA8` texture and returns its texture handle for both 3D PBR materials
    /// ([`RuntimeMaterialDesc`]) and 2D [`monorok_ui::SpriteBatcher`] / [`monorok_ui::TilemapLayer`].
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

    /// Updates an existing `RGBA8` texture slot in place (e.g. live fog-of-war shroud or procedural
    /// animated textures) without bumping `topology_generation` or rebuilding `BLAS`es.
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

    #[cfg(all(feature = "backend-vulkan", feature = "shaders", target_os = "windows"))]
    pub(crate) fn take_dirty_textures(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.dirty_textures)
    }

    /// Sets or updates the dynamic `RGBA8` HUD / Split-Screen overlay composited on GPU in Pass 3.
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

    /// Clears any active `RGBA8` HUD / Split-Screen overlay layer.
    pub fn clear_overlay_rgba8(&mut self) {
        self.overlay_layer = None;
    }

    #[must_use]
    pub fn overlay_rgba8(&self) -> Option<&OverlayLayerDesc> {
        self.overlay_layer.as_ref()
    }

    /// Registers a multi-lobe Disney PBR material and returns its `material_slot` (`Renderable::material_slot`).
    pub fn register_material(&mut self, mat: RuntimeMaterialDesc) -> u32 {
        let slot = self.materials.len() as u32;
        self.materials.push(mat);
        self.topology_generation = self.topology_generation.wrapping_add(1);
        slot
    }

    /// Updates an existing `material_slot` in place so live shader/material sliders (`Glass IOR`,
    /// `Dispersion`, `Iridescence`, `Roughness`) update via `memcpy` without rebuilding `BLAS`es (`REN-M03`, `REN-H06`).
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

    /// Emits or refreshes a coupled physics/audio -> GPU surface interaction stamp (ring-capped at `32`).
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

    /// Advances active water ripples (`<= 4.2s`), sonar wavefronts (`<= 2.6s`), and snow tracks (`<= 18.0s`).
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

    #[cfg(all(feature = "backend-vulkan", feature = "shaders", target_os = "windows"))]
    pub(crate) fn take_materials_dirty(&mut self) -> bool {
        let dirty = self.materials_dirty;
        self.materials_dirty = false;
        dirty
    }

    /// Registers a skeletal animation rig bound to `mesh_asset_id` so [`Self::step_all_skinned_rigs`]
    /// automatically evaluates bone poses, skins vertices/normals, and flags deformable `BLAS` refits.
    #[cfg(feature = "animation")]
    pub fn register_skinned_rig(&mut self, rig: RuntimeSkinnedRig) {
        self.skinned_rigs.insert(rig.mesh_asset_id, rig);
    }

    #[cfg(feature = "animation")]
    #[must_use]
    pub fn skinned_rig_count(&self) -> usize {
        self.skinned_rigs.len()
    }

    /// Selects the active animation clip, playback speed, and looping mode on a rigged `.glb` mesh.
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

    /// Advances all playing [`RuntimeSkinnedRig`]s by `dt_sec`, evaluates dual-buffer skinning, and
    /// flags modified deformable meshes for GPU `BLAS` `ALLOW_UPDATE` refitting (`ANIM-003`, `REN-H05`).
    #[cfg(feature = "animation")]
    pub fn step_all_skinned_rigs(&mut self, dt_sec: f32) -> usize {
        if self.skinned_rigs.is_empty() || dt_sec <= 0.0 {
            return 0;
        }
        let mut updates = Vec::new();
        let mut local_pose = Vec::new();
        let mut model_pose = Vec::new();
        let mut palette = Vec::new();

        for rig in self.skinned_rigs.values_mut() {
            if !rig.playing || rig.clips.is_empty() || rig.skeleton.is_empty() {
                continue;
            }
            rig.time_sec += dt_sec * rig.playback_speed;
            let clip_idx = rig.active_clip.min(rig.clips.len() - 1);
            rig.clips[clip_idx].sample(&rig.skeleton, rig.time_sec, rig.looping, &mut local_pose);
            if rig
                .skeleton
                .evaluate_skinning_palette(&local_pose, &mut model_pose, &mut palette)
                .is_err()
            {
                continue;
            }

            rig.dual_buffer.skin_frame(&rig.bind_vertices, &palette);
            let positions: Vec<[f32; 3]> = rig
                .dual_buffer
                .current_positions
                .iter()
                .map(|p| [p.x, p.y, p.z])
                .collect();
            let mut normals = Vec::with_capacity(rig.bind_normals.len());
            for (vi, &bind_nrm) in rig.bind_normals.iter().enumerate() {
                let vtx = &rig.bind_vertices[vi];
                let mut n_acc = monorok_core::Vec3::ZERO;
                for lane in 0..4 {
                    let w = vtx.bone_weights[lane];
                    if w > 0.0 {
                        let mat = palette
                            .get(vtx.bone_indices[lane] as usize)
                            .copied()
                            .unwrap_or(monorok_core::Mat4::IDENTITY);
                        let c0 =
                            monorok_core::Vec3::new(mat.cols[0][0], mat.cols[0][1], mat.cols[0][2]);
                        let c1 =
                            monorok_core::Vec3::new(mat.cols[1][0], mat.cols[1][1], mat.cols[1][2]);
                        let c2 =
                            monorok_core::Vec3::new(mat.cols[2][0], mat.cols[2][1], mat.cols[2][2]);
                        n_acc += (c0 * bind_nrm.x + c1 * bind_nrm.y + c2 * bind_nrm.z) * w;
                    }
                }
                let n = n_acc.normalize_or_zero();
                let resolved = if n == monorok_core::Vec3::ZERO {
                    [0.0, 1.0, 0.0]
                } else {
                    [n.x, n.y, n.z]
                };
                normals.push(resolved);
            }
            updates.push((rig.mesh_asset_id, positions, normals));
        }

        let mut count = 0usize;
        for (mesh_id, pos, nrm) in updates {
            if self.update_deformable_mesh(mesh_id, pos, nrm) {
                count += 1;
            }
        }
        count
    }
}

/// Output of [`WindowedPersistentGpuCache::render_aaaa_frame`].
#[cfg(all(feature = "backend-vulkan", feature = "shaders", target_os = "windows"))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AaaaFrameOutcome {
    /// Frame executed & presented directly on GPU via zero-copy `vkCmdCopyBufferToImage`.
    PresentedZeroCopy,
    /// Frame executed on GPU and read back to CPU (`RGBA8`) for screenshot saving or off-screen testing.
    ReadbackRgba(Vec<u8>),
    /// Hardware ray tracing unavailable; caller should use software fallback presenter.
    Unavailable,
}

#[cfg(all(feature = "backend-vulkan", feature = "shaders", target_os = "windows"))]
fn encode_store_gpu_materials(
    store: &EngineAssetStore,
    tex_slot_to_tile: &[u32],
) -> Vec<monorok_rhi_vk::GpuAaaaMaterial> {
    store
        .materials()
        .iter()
        .enumerate()
        .map(|(idx, mat)| {
            let albedo_tile = mat
                .albedo_texture
                .and_then(|ts| tex_slot_to_tile.get(ts as usize).copied())
                .unwrap_or(if idx == 0 {
                    0
                } else {
                    monorok_rhi_vk::PbrAtlasPacker::TILE_WHITE_ALBEDO
                });
            let normal_tile = mat
                .normal_texture
                .and_then(|ts| tex_slot_to_tile.get(ts as usize).copied())
                .unwrap_or(if mat.albedo_texture.is_none() && idx == 0 {
                    1
                } else {
                    monorok_rhi_vk::PbrAtlasPacker::TILE_FLAT_NORMAL
                });
            let mr_tile = mat
                .metallic_roughness_texture
                .and_then(|ts| tex_slot_to_tile.get(ts as usize).copied())
                .unwrap_or(monorok_rhi_vk::PbrAtlasPacker::TILE_NEUTRAL_MR);
            let is_glass = mat.base_color[3] < 0.98 && mat.alpha_cutoff <= 0.0;
            let slot_w = if is_glass {
                mat.ior.clamp(1.01, 2.65)
            } else {
                mat.subsurface
            };
            let resolve_detail = |opt: Option<u32>| -> u32 {
                opt.and_then(|ts| tex_slot_to_tile.get(ts as usize).copied())
                    .unwrap_or(monorok_rhi_vk::PbrAtlasPacker::TILE_WHITE_ALBEDO)
            };
            let mask_tile_plus_1 = mat
                .splat_mask_texture
                .and_then(|ts| tex_slot_to_tile.get(ts as usize).copied())
                .map_or(0.0, |t| (t + 1) as f32);
            monorok_rhi_vk::GpuAaaaMaterial {
                base_color: mat.base_color,
                emissive_metallic: [
                    mat.emissive[0],
                    mat.emissive[1],
                    mat.emissive[2],
                    mat.metallic,
                ],
                rough_uv_cutoff_coat: [
                    mat.roughness,
                    mat.uv_scale,
                    mat.alpha_cutoff,
                    mat.clearcoat,
                ],
                coat_rough_sheen_subsurf: [
                    mat.clearcoat_roughness,
                    mat.sheen_roughness,
                    mat.sheen_intensity,
                    slot_w,
                ],
                tiles: [
                    albedo_tile,
                    normal_tile,
                    mr_tile,
                    monorok_rhi_vk::pack_material_optical_flags(
                        false,
                        mat.thin_film_iridescence,
                        mat.thin_film_thickness_nm,
                        mat.spectral_dispersion,
                    ),
                ],
                splat_detail_tiles: [
                    resolve_detail(mat.splat_detail_textures[0]),
                    resolve_detail(mat.splat_detail_textures[1]),
                    resolve_detail(mat.splat_detail_textures[2]),
                    resolve_detail(mat.splat_detail_textures[3]),
                ],
                splat_params: [
                    mask_tile_plus_1,
                    mat.splat_detail_scale.max(0.05),
                    mat.splat_uv_per_metre.max(0.0),
                    0.0,
                ],
            }
        })
        .collect()
}

/// Persistent hardware ray-traced GPU pipeline cache (`VulkanAaaaPipeline` + compiled SPIR-V + MSDF atlas).
#[cfg(all(feature = "backend-vulkan", feature = "shaders", target_os = "windows"))]
pub struct WindowedPersistentGpuCache {
    photon_spirv: Option<Vec<u8>>,
    rt_spirv: Option<Vec<u8>>,
    hist_build_spirv: Option<Vec<u8>>,
    hist_resolve_spirv: Option<Vec<u8>>,
    post_spirv: Option<Vec<u8>>,
    ui_bin_spirv: Option<Vec<u8>>,
    ui_spirv: Option<Vec<u8>>,
    msdf_atlas_w: u32,
    msdf_atlas_h: u32,
    msdf_atlas_rgba: Vec<u8>,
    #[cfg(feature = "ui")]
    msdf_atlas: monorok_ui::MsdfGlyphAtlas,
    pipeline: Option<monorok_rhi_vk::VulkanAaaaPipeline>,
    mesh_id_to_slot: BTreeMap<u32, u32>,
    tex_slot_to_tile: Vec<u32>,
    instances_scratch: Vec<monorok_rhi_vk::GpuRtMeshInstance>,
    lights_scratch: Vec<monorok_rhi_vk::GpuAaaaPunctualLight>,
    stamps_scratch: Vec<monorok_rhi_vk::GpuPhysicsSurfaceStamp>,
    #[cfg(feature = "ui")]
    ui_quads_scratch: Vec<monorok_ui::GpuUiQuadCmd>,
    #[cfg(feature = "ui")]
    ui_glyphs_scratch: Vec<monorok_ui::GpuMsdfGlyphCmd>,
    ui_quads_bytes_scratch: Vec<u8>,
    ui_glyphs_bytes_scratch: Vec<u8>,
    prev_view_proj: Option<monorok_core::Mat4>,
    built_generation: u64,
    built_extent: (u32, u32),
}

#[cfg(all(feature = "backend-vulkan", feature = "shaders", target_os = "windows"))]
impl std::fmt::Debug for WindowedPersistentGpuCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WindowedPersistentGpuCache")
            .field("has_pipeline", &self.pipeline.is_some())
            .field("built_generation", &self.built_generation)
            .field("built_extent", &self.built_extent)
            .finish_non_exhaustive()
    }
}

#[cfg(all(feature = "backend-vulkan", feature = "shaders", target_os = "windows"))]
impl WindowedPersistentGpuCache {
    #[must_use]
    pub fn initialize(vk_gpu: &monorok_rhi_vk::Vulkan13Device) -> Self {
        let mut sc = monorok_shader::SlangCompiler::discover();
        let shaders_dir = crate::engine_shaders_dir();
        let has_rt = monorok_rhi::GraphicsDevice::capabilities(vk_gpu).hardware_ray_tracing;

        let compile_entry =
            |sc: &mut monorok_shader::SlangCompiler, path: &std::path::Path, entry: &str| {
                sc.compile_file(
                    path,
                    Some(&shaders_dir),
                    entry,
                    monorok_shader::ShaderStage::Compute,
                    monorok_shader::ShaderTarget::Spirv1_5,
                )
                .ok()
                .map(|c| c.bytecode)
            };

        let (
            photon_spirv,
            rt_spirv,
            hist_build_spirv,
            hist_resolve_spirv,
            post_spirv,
            ui_bin_spirv,
            ui_spirv,
        ) = if has_rt && sc.is_available() {
            let aaaa_path = shaders_dir.join("aaaa_pbr_gi_post.slang");
            let ui_path = shaders_dir.join("ui_msdf_composite.slang");
            if aaaa_path.is_file() && ui_path.is_file() {
                (
                    compile_entry(&mut sc, &aaaa_path, "csEmitCausticPhotons"),
                    compile_entry(&mut sc, &aaaa_path, "csAaaaPrimaryReStirGiVolumetrics"),
                    compile_entry(&mut sc, &aaaa_path, "csBuildLuminanceHistogram"),
                    compile_entry(&mut sc, &aaaa_path, "csResolveLuminanceHistogram"),
                    compile_entry(&mut sc, &aaaa_path, "csAaaaSvgfTemporalAndCinematicPost"),
                    compile_entry(&mut sc, &ui_path, "csBinUiTiles"),
                    compile_entry(&mut sc, &ui_path, "csCompositeUiSpritesAndMsdf"),
                )
            } else {
                (None, None, None, None, None, None, None)
            }
        } else {
            (None, None, None, None, None, None, None)
        };

        #[cfg(feature = "ui")]
        let (msdf_atlas, msdf_atlas_w, msdf_atlas_h, msdf_atlas_rgba) = {
            let atlas = monorok_ui::build_default_msdf_atlas(24, 4.0);
            let rgba = atlas.to_rgba8_bytes();
            let (w, h) = (atlas.width, atlas.height);
            (atlas, w, h, rgba)
        };
        #[cfg(not(feature = "ui"))]
        let (msdf_atlas_w, msdf_atlas_h, msdf_atlas_rgba) = (16, 16, vec![255u8; 16 * 16 * 4]);

        Self {
            photon_spirv,
            rt_spirv,
            hist_build_spirv,
            hist_resolve_spirv,
            post_spirv,
            ui_bin_spirv,
            ui_spirv,
            msdf_atlas_w,
            msdf_atlas_h,
            msdf_atlas_rgba,
            #[cfg(feature = "ui")]
            msdf_atlas,
            pipeline: None,
            mesh_id_to_slot: BTreeMap::new(),
            tex_slot_to_tile: Vec::new(),
            instances_scratch: Vec::with_capacity(256),
            lights_scratch: Vec::with_capacity(32),
            stamps_scratch: Vec::with_capacity(32),
            #[cfg(feature = "ui")]
            ui_quads_scratch: Vec::with_capacity(256),
            #[cfg(feature = "ui")]
            ui_glyphs_scratch: Vec::with_capacity(1024),
            ui_quads_bytes_scratch: Vec::with_capacity(256 * 64),
            ui_glyphs_bytes_scratch: Vec::with_capacity(1024 * 48),
            prev_view_proj: None,
            built_generation: 0,
            built_extent: (0, 0),
        }
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn render_aaaa_frame(
        &mut self,
        vk_gpu: &mut monorok_rhi_vk::Vulkan13Device,
        store: &mut EngineAssetStore,
        world: &monorok_ecs::World,
        env: &crate::SceneEnvironment,
        #[cfg(feature = "ui")] ui_tree: Option<&mut monorok_ui::UiTree>,
        #[cfg(feature = "ui")] sprite_batcher: Option<&mut monorok_ui::SpriteBatcher>,
        #[cfg(feature = "ui")] canvas_2d: Option<&mut monorok_ui::Canvas2D>,
        width: u32,
        height: u32,
        time_seconds: f32,
        present_to_swapchain: bool,
        readback_rgba: bool,
    ) -> AaaaFrameOutcome {
        let (
            Some(photon_spv),
            Some(rt_spv),
            Some(hb_spv),
            Some(hr_spv),
            Some(post_spv),
            Some(ui_bin_spv),
            Some(ui_spv),
        ) = (
            self.photon_spirv.as_deref(),
            self.rt_spirv.as_deref(),
            self.hist_build_spirv.as_deref(),
            self.hist_resolve_spirv.as_deref(),
            self.post_spirv.as_deref(),
            self.ui_bin_spirv.as_deref(),
            self.ui_spirv.as_deref(),
        )
        else {
            return AaaaFrameOutcome::Unavailable;
        };

        let camera_cut = self.built_extent != (width, height);
        if self.pipeline.is_none()
            || self.built_generation != store.topology_generation()
            || camera_cut
        {
            // Release previous pipeline VRAM & acceleration structures before allocating replacement.
            self.pipeline = None;

            let max_tex_dim = store
                .textures()
                .iter()
                .map(|t| t.width.max(t.height))
                .max()
                .unwrap_or(256);
            let total_est_tiles = (store.textures().len() as u32).saturating_add(8);
            let mut est_grid = 2u32;
            while est_grid.saturating_mul(est_grid) < total_est_tiles {
                est_grid = est_grid.saturating_mul(2);
            }
            let max_safe_tile_px = (8192 / est_grid).clamp(64, 1024);
            // Auto-scale PBR atlas tiles up to 1024×1024 while keeping `grid_dim * tile_px <= 8192`!
            let tile_px = if present_to_swapchain || width >= 640 {
                max_tex_dim
                    .next_power_of_two()
                    .clamp(256, 1024)
                    .min(max_safe_tile_px)
            } else {
                64
            };
            let mut packer = monorok_rhi_vk::PbrAtlasPacker::with_tile_size(tile_px);
            let mut tex_slot_to_tile = Vec::with_capacity(store.textures().len());
            for tex in store.textures() {
                tex_slot_to_tile.push(packer.add_rgba8_texture(tex.width, tex.height, &tex.rgba8));
            }
            let (pbr_w, pbr_h, pbr_rgba8) = packer.build_atlas_rgba8();

            let mats = store.materials();
            let max_mat_idx = mats.len().saturating_sub(1);
            let mut cutout_meshes = std::collections::BTreeSet::new();
            for (_, r) in world.renderables.iter() {
                let m_idx = (r.material_slot as usize).min(max_mat_idx);
                if mats.get(m_idx).is_some_and(|m| m.alpha_cutoff > 0.0) {
                    cutout_meshes.insert(r.meshlet_asset_id);
                }
            }
            let mut gpu_meshes = Vec::with_capacity(store.meshes().len());
            let mut deform_flags = Vec::with_capacity(store.meshes().len());
            let mut opaque_flags = Vec::with_capacity(store.meshes().len());
            let mut id_map = BTreeMap::new();
            for (&mesh_id, m) in store.meshes() {
                let slot = gpu_meshes.len() as u32;
                id_map.insert(mesh_id, slot);
                gpu_meshes.push(monorok_rhi_vk::GpuRtMeshAsset {
                    positions: m.positions.clone(),
                    normals: m.normals.clone(),
                    uvs: m.uvs.clone(),
                    indices: m.indices.clone(),
                });
                deform_flags.push(m.deformable);
                opaque_flags.push(!cutout_meshes.contains(&mesh_id));
            }

            let gpu_mats = encode_store_gpu_materials(store, &tex_slot_to_tile);

            self.pipeline = vk_gpu
                .create_aaaa_pipeline(&monorok_rhi_vk::AaaaPipelineInitDesc {
                    photon_spirv: photon_spv,
                    photon_entry: "csEmitCausticPhotons",
                    rt_spirv: rt_spv,
                    rt_entry: "csAaaaPrimaryReStirGiVolumetrics",
                    hist_build_spirv: hb_spv,
                    hist_build_entry: "csBuildLuminanceHistogram",
                    hist_resolve_spirv: hr_spv,
                    hist_resolve_entry: "csResolveLuminanceHistogram",
                    post_spirv: post_spv,
                    post_entry: "csAaaaSvgfTemporalAndCinematicPost",
                    ui_bin_spirv: ui_bin_spv,
                    ui_bin_entry: "csBinUiTiles",
                    ui_spirv: ui_spv,
                    ui_entry: "csCompositeUiSpritesAndMsdf",
                    width,
                    height,
                    meshes: &gpu_meshes,
                    deformable_flags: &deform_flags,
                    opaque_flags: &opaque_flags,
                    materials: &gpu_mats,
                    pbr_atlas_w: pbr_w,
                    pbr_atlas_h: pbr_h,
                    pbr_atlas_tile_px: packer.tile_px(),
                    pbr_atlas_rgba8: &pbr_rgba8,
                    msdf_atlas_w: self.msdf_atlas_w,
                    msdf_atlas_h: self.msdf_atlas_h,
                    msdf_atlas_rgba8: &self.msdf_atlas_rgba,
                })
                .ok();
            self.mesh_id_to_slot = id_map;
            self.tex_slot_to_tile = tex_slot_to_tile;
            self.built_generation = store.topology_generation();
            self.built_extent = (width, height);
            if camera_cut {
                self.prev_view_proj = None;
            }
            let _ = store.take_dirty_deformable_meshes();
            let _ = store.take_dirty_textures();
            let _ = store.take_materials_dirty();
        }

        let Some(pipeline) = self.pipeline.as_mut() else {
            return AaaaFrameOutcome::Unavailable;
        };

        for dirty_tex in store.take_dirty_textures() {
            if let (Some(&tile_idx), Some(tex)) = (
                self.tex_slot_to_tile.get(dirty_tex as usize),
                store.textures().get(dirty_tex as usize),
            ) {
                let _ = pipeline
                    .queue_pbr_atlas_tile_update(tile_idx, tex.width, tex.height, &tex.rgba8);
            }
        }

        if store.take_materials_dirty() {
            let gpu_mats = encode_store_gpu_materials(store, &self.tex_slot_to_tile);
            let _ = pipeline.update_materials(&gpu_mats);
        }

        for dirty_id in store.take_dirty_deformable_meshes() {
            if let (Some(&slot), Some(m)) = (
                self.mesh_id_to_slot.get(&dirty_id),
                store.meshes().get(&dirty_id),
            ) {
                let _ =
                    pipeline.queue_deformable_blas_refit(slot as usize, &m.positions, &m.normals);
            }
        }

        let mats_slice = store.materials();
        let max_mat = (mats_slice.len().saturating_sub(1)) as u32;
        self.instances_scratch.clear();
        for (e, r) in world.renderables.iter() {
            if r.visible && !r.culled {
                if let Some(tr) = world.transforms.get(e) {
                    let m = tr.to_matrix();
                    let mesh_slot = self
                        .mesh_id_to_slot
                        .get(&r.meshlet_asset_id)
                        .copied()
                        .unwrap_or(0);
                    let mat_idx = r.material_slot.min(max_mat);
                    let force_opaque = mats_slice
                        .get(mat_idx as usize)
                        .is_none_or(|mat| mat.alpha_cutoff <= 0.0);
                    self.instances_scratch
                        .push(monorok_rhi_vk::GpuRtMeshInstance {
                            mesh_index: mesh_slot,
                            material_index: mat_idx,
                            custom_id: e.index.saturating_add(1),
                            cast_shadows: r.cast_shadows,
                            force_opaque,
                            transform_3x4: [
                                [m.cols[0][0], m.cols[1][0], m.cols[2][0], m.cols[3][0]],
                                [m.cols[0][1], m.cols[1][1], m.cols[2][1], m.cols[3][1]],
                                [m.cols[0][2], m.cols[1][2], m.cols[2][2], m.cols[3][2]],
                            ],
                        });
                }
            }
        }
        #[cfg(feature = "ui")]
        let (ui_quad_count, ui_glyph_count) = {
            self.ui_quads_scratch.clear();
            self.ui_glyphs_scratch.clear();
            let tex_map = &self.tex_slot_to_tile;
            let resolve_tile = |tex_id: u32| -> f32 {
                if tex_id == u32::MAX {
                    monorok_rhi_vk::PbrAtlasPacker::TILE_WHITE_ALBEDO as f32
                } else {
                    let fallback = if tex_id < 7 {
                        tex_id
                    } else {
                        monorok_rhi_vk::PbrAtlasPacker::TILE_WHITE_ALBEDO
                    };
                    tex_map.get(tex_id as usize).copied().unwrap_or(fallback) as f32
                }
            };

            if let Some(c2d) = canvas_2d {
                c2d.drain_into_gpu_batches(
                    width,
                    height,
                    &self.msdf_atlas,
                    resolve_tile,
                    &mut self.ui_quads_scratch,
                    &mut self.ui_glyphs_scratch,
                );
            }
            if let Some(sb) = sprite_batcher {
                let _ = sb.build_batches();
                for s in sb.sorted_sprites() {
                    self.ui_quads_scratch
                        .push(monorok_ui::GpuUiQuadCmd::textured_sprite(
                            [s.position.x, s.position.y, s.size.x, s.size.y],
                            [s.uv_min.x, s.uv_min.y, s.uv_max.x, s.uv_max.y],
                            [s.tint.x, s.tint.y, s.tint.z, s.tint.w],
                            resolve_tile(s.atlas_texture_id),
                        ));
                }
                sb.clear();
            }
            if let Some(ui) = ui_tree {
                ui.compute_layout(width as f32, height as f32);
                monorok_ui::append_ui_gpu_batches_into(
                    ui,
                    &self.msdf_atlas,
                    ui.focused_node(),
                    &mut self.ui_quads_scratch,
                    &mut self.ui_glyphs_scratch,
                );
            }
            let qc = self.ui_quads_scratch.len() as u32;
            let gc = self.ui_glyphs_scratch.len() as u32;
            monorok_ui::encode_ui_quads_bytes_into(
                &self.ui_quads_scratch,
                &mut self.ui_quads_bytes_scratch,
            );
            monorok_ui::encode_msdf_glyphs_bytes_into(
                &self.ui_glyphs_scratch,
                &mut self.ui_glyphs_bytes_scratch,
            );
            (qc, gc)
        };
        #[cfg(not(feature = "ui"))]
        let (ui_quad_count, ui_glyph_count) = {
            self.ui_quads_bytes_scratch.clear();
            self.ui_glyphs_bytes_scratch.clear();
            (0u32, 0u32)
        };

        if self.instances_scratch.is_empty()
            && ui_quad_count == 0
            && ui_glyph_count == 0
            && store.overlay_rgba8().is_none()
        {
            return AaaaFrameOutcome::Unavailable;
        }

        // Gather dynamic ECS `PointLight` and `SpotLight` emitters into reusable scratch for GPU ReSTIR DI & volumetrics!
        self.lights_scratch.clear();
        for (e, pl) in world.point_lights.iter() {
            if let Some(tr) = world.transforms.get(e) {
                self.lights_scratch
                    .push(monorok_rhi_vk::GpuAaaaPunctualLight::point(
                        tr.position,
                        pl.color,
                        pl.intensity_lumens,
                        pl.range_m,
                        pl.source_radius_m,
                        pl.cast_shadows,
                    ));
            }
        }
        for (e, sl) in world.spot_lights.iter() {
            if let Some(tr) = world.transforms.get(e) {
                self.lights_scratch
                    .push(monorok_rhi_vk::GpuAaaaPunctualLight::spot(
                        tr.position,
                        tr.forward(),
                        sl.color,
                        sl.intensity_lumens,
                        sl.range_m,
                        sl.inner_cone_rad,
                        sl.outer_cone_rad,
                        sl.source_radius_m,
                        sl.cast_shadows,
                    ));
            }
        }

        let fov_y = env.fov_y_degrees.clamp(20.0, 140.0).to_radians();
        let aspect = (width as f32) / (height.max(1) as f32);
        let fwd = {
            let f = (env.camera_target - env.camera_eye).normalize_or_zero();
            if f == monorok_core::Vec3::ZERO {
                monorok_core::Vec3::NEG_Z
            } else {
                f
            }
        };
        let right = {
            let r = fwd.cross(monorok_core::Vec3::Y).normalize_or_zero();
            if r == monorok_core::Vec3::ZERO {
                monorok_core::Vec3::X
            } else {
                r
            }
        };
        let up = right.cross(fwd).normalize_or_zero();
        let to_sun = (-env.sun_direction).normalize_or_zero();

        #[cfg(feature = "render")]
        let curr_vp = monorok_render::build_camera_view_proj_matrix(
            env.camera_eye,
            fwd,
            right,
            up,
            fov_y,
            aspect,
            0.05,
        );
        #[cfg(not(feature = "render"))]
        let curr_vp = monorok_core::Mat4::perspective_infinite_reverse_z_rh(fov_y, aspect, 0.05);

        let prev_vp = self.prev_view_proj.unwrap_or(curr_vp);
        let had_prev_vp = self.prev_view_proj.is_some();
        self.prev_view_proj = Some(curr_vp);

        let mut flags = 0u32;
        if !had_prev_vp {
            flags |= monorok_rhi_vk::GpuAaaaFrameUniforms::FLAG_CAMERA_CUT_RESET;
        }
        if env.enable_rt_reflections {
            flags |= monorok_rhi_vk::GpuAaaaFrameUniforms::FLAG_ENABLE_RT_REFLECTIONS;
        }
        if env.enable_volumetric_god_rays {
            flags |= monorok_rhi_vk::GpuAaaaFrameUniforms::FLAG_ENABLE_VOLUMETRIC_GOD_RAYS;
        }
        if env.auto_exposure {
            flags |= monorok_rhi_vk::GpuAaaaFrameUniforms::FLAG_ENABLE_AUTO_EXPOSURE;
        }
        if env.enable_taa_jitter {
            flags |= monorok_rhi_vk::GpuAaaaFrameUniforms::FLAG_ENABLE_TAA_JITTER;
        }
        flags |= env.weather_mode.pack_flags(env.weather_intensity);

        let sun_scale = (env.sun_illuminance_lux / 32_000.0).clamp(0.0, 12.0);
        let uniforms = monorok_rhi_vk::GpuAaaaFrameUniforms {
            view_proj: curr_vp.cols,
            prev_view_proj: prev_vp.cols,
            camera_eye_fov: [
                env.camera_eye.x,
                env.camera_eye.y,
                env.camera_eye.z,
                (fov_y * 0.5).tan(),
            ],
            camera_forward_aspect: [fwd.x, fwd.y, fwd.z, aspect],
            camera_right_exposure: [right.x, right.y, right.z, env.exposure_ev100],
            camera_up_time: [up.x, up.y, up.z, time_seconds],
            sun_dir_lux: [to_sun.x, to_sun.y, to_sun.z, sun_scale],
            sun_color_fog_density: [
                env.sun_color.x,
                env.sun_color.y,
                env.sun_color.z,
                env.volumetric_fog_density,
            ],
            fog_params: [
                env.fog_height_falloff,
                0.62,
                env.god_ray_intensity,
                env.sky_intensity,
            ],
            post_params0: [
                env.bloom_intensity,
                env.chromatic_aberration,
                env.vignette_intensity,
                env.film_grain,
            ],
            post_params1: [
                env.focus_distance_m,
                env.aperture_coc_scale,
                env.motion_blur_strength,
                ((env.tonemap_mode as u32) + (env.art_style as u32) * 4) as f32,
            ],
            fog_color_start: match env.fog_color {
                Some(fc) => [
                    fc.x.max(0.0),
                    fc.y.max(0.0),
                    fc.z.max(0.0),
                    env.fog_start_m.max(0.0),
                ],
                None => [-1.0, 0.0, 0.0, env.fog_start_m.max(0.0)],
            },
            color_grade_params: [
                env.fog_end_m.max(0.0),
                env.contrast.clamp(0.25, 3.0),
                env.saturation.clamp(0.0, 3.0),
                env.ambient_gi_boost.clamp(0.0, 4.0),
            ],
            counts_and_flags: [width, height, 0, flags],
        };

        self.stamps_scratch.clear();
        for s in store.surface_stamps() {
            self.stamps_scratch
                .push(monorok_rhi_vk::GpuPhysicsSurfaceStamp {
                    pos_radius: [s.position.x, s.position.y, s.position.z, s.radius_m],
                    age_strength_kind: [
                        s.age_sec,
                        s.strength,
                        if s.is_sonar_wavefront {
                            2.0
                        } else if s.is_snow_track {
                            1.0
                        } else {
                            0.0
                        },
                        0.0,
                    ],
                });
        }

        let overlay_rgba = store
            .overlay_rgba8()
            .map(|ov| monorok_rhi_vk::AaaaOverlayDesc {
                width: ov.width,
                height: ov.height,
                dst_rect: ov.dst_rect,
                letterbox_bars: ov.letterbox_bars,
                rgba8: &ov.rgba8,
            });

        let Some(pipeline) = self.pipeline.as_mut() else {
            return AaaaFrameOutcome::Unavailable;
        };
        match pipeline.render_frame(&monorok_rhi_vk::AaaaFrameDesc {
            uniforms: &uniforms,
            instances: &self.instances_scratch,
            lights: &self.lights_scratch,
            surface_stamps: &self.stamps_scratch,
            ui_quad_count,
            ui_quads_bytes: &self.ui_quads_bytes_scratch,
            ui_glyph_count,
            ui_glyphs_bytes: &self.ui_glyphs_bytes_scratch,
            overlay_rgba,
            present_to_swapchain,
            readback_rgba,
        }) {
            Ok(Some(rgba)) => AaaaFrameOutcome::ReadbackRgba(rgba),
            Ok(None) => AaaaFrameOutcome::PresentedZeroCopy,
            Err(_) => AaaaFrameOutcome::Unavailable,
        }
    }
}
