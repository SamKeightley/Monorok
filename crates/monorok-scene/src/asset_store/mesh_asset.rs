use std::collections::BTreeMap;

use monorok_math::Vec3;

/// Runtime triangle mesh registered on [`super::EngineAssetStore`] for hardware ray-traced rendering.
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
