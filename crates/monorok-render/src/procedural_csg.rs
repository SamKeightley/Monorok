//! Same-Frame Optical + Acoustic + `NavMesh` Sparse-Brick CSG (`LiveProceduralBlas`, `SPEC.md REN-H12`).
//!
//! Enables real-time physical carving, melting, tunneling, and crystal accretion that updates
//! rendering (`RuntimeMeshAsset` -> zero-stall inline `cmd_build_as` `BLAS`), 6-DOF collision
//! (`TriMesh` triangles), acoustic corridor apertures (`breached_apertures`), and AI navigation
//! on the **exact same frame**:
//! - World space is partitioned into sparse `8×8×8` voxel bricks (`BRICK_VOXEL_DIM = 8`).
//! - Appending a `64`-byte [`GpuSdfEditOp`] (`BoxUnion`, `BoxCarve`, `SphereUnion`, `SphereCarve`,
//!   `CapsuleCarve`, polynomial smooth-min/max) marks **only intersecting bricks** dirty.
//! - [`SparseBrickCsgVolume::rebuild_dirty_bricks`] runs smooth **Dual Surface-Nets** iso-surface
//!   extraction with analytical central-difference SDF normals and triplanar UVs on dirty bricks
//!   only (`0` work on untouched geometry!).

use std::collections::{BTreeMap, BTreeSet};

use monorok_core::Vec3;
use monorok_scene::RuntimeMeshAsset;

pub const BRICK_VOXEL_DIM: usize = 8;
const GRID_N: usize = BRICK_VOXEL_DIM + 1; // 9x9x9 corner samples per brick

/// CSG operation kind encoded in [`GpuSdfEditOp::kind_and_mat`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum SdfEditKind {
    BoxUnion = 0,
    BoxCarve = 1,
    SphereUnion = 2,
    SphereCarve = 3,
    CapsuleCarve = 4,
}

/// `64`-byte GPU/CPU `#[repr(C, align(16))]` Signed-Distance CSG edit operation (`REN-H12`),
/// matching `shaders/sparse_brick_csg.slang`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuSdfEditOp {
    /// `[kind, material_slot, flags, reserved]`.
    pub kind_and_mat: [u32; 4],
    /// `[center_or_start.xyz, radius_m]`.
    pub pos_radius: [f32; 4],
    /// `[half_extents_or_end.xyz, smooth_blend_m]`.
    pub extents_smooth: [f32; 4],
    /// Reserved user / anisotropy parameters (`16 B` padding to `64 B`).
    pub extra_params: [f32; 4],
}

impl GpuSdfEditOp {
    #[must_use]
    pub fn box_union(center: Vec3, half_extents: Vec3, smooth_m: f32, material_slot: u32) -> Self {
        Self {
            kind_and_mat: [SdfEditKind::BoxUnion as u32, material_slot, 0, 0],
            pos_radius: [center.x, center.y, center.z, 0.0],
            extents_smooth: [
                half_extents.x.max(0.01),
                half_extents.y.max(0.01),
                half_extents.z.max(0.01),
                smooth_m.max(0.0),
            ],
            extra_params: [0.0; 4],
        }
    }

    #[must_use]
    pub fn sphere_union(center: Vec3, radius_m: f32, smooth_m: f32, material_slot: u32) -> Self {
        Self {
            kind_and_mat: [SdfEditKind::SphereUnion as u32, material_slot, 0, 0],
            pos_radius: [center.x, center.y, center.z, radius_m.max(0.02)],
            extents_smooth: [0.0, 0.0, 0.0, smooth_m.max(0.0)],
            extra_params: [0.0; 4],
        }
    }

    #[must_use]
    pub fn sphere_carve(center: Vec3, radius_m: f32, smooth_m: f32) -> Self {
        Self {
            kind_and_mat: [SdfEditKind::SphereCarve as u32, 0, 0, 0],
            pos_radius: [center.x, center.y, center.z, radius_m.max(0.02)],
            extents_smooth: [0.0, 0.0, 0.0, smooth_m.max(0.0)],
            extra_params: [0.0; 4],
        }
    }

    #[must_use]
    pub fn capsule_carve(start: Vec3, end: Vec3, radius_m: f32, smooth_m: f32) -> Self {
        Self {
            kind_and_mat: [SdfEditKind::CapsuleCarve as u32, 0, 0, 0],
            pos_radius: [start.x, start.y, start.z, radius_m.max(0.02)],
            extents_smooth: [end.x, end.y, end.z, smooth_m.max(0.0)],
            extra_params: [0.0; 4],
        }
    }

    #[must_use]
    pub fn world_aabb(&self) -> (Vec3, Vec3) {
        let pad = self.extents_smooth[3] + 0.25;
        let p = Vec3::new(self.pos_radius[0], self.pos_radius[1], self.pos_radius[2]);
        let r = self.pos_radius[3];
        let ext = Vec3::new(
            self.extents_smooth[0],
            self.extents_smooth[1],
            self.extents_smooth[2],
        );
        match self.kind_and_mat[0] {
            0 | 1 => (p - ext - Vec3::splat(pad), p + ext + Vec3::splat(pad)),
            4 => {
                let mn = p.min(ext) - Vec3::splat(r + pad);
                let mx = p.max(ext) + Vec3::splat(r + pad);
                (mn, mx)
            }
            _ => (p - Vec3::splat(r + pad), p + Vec3::splat(r + pad)),
        }
    }

    #[must_use]
    pub const fn is_subtractive(&self) -> bool {
        matches!(self.kind_and_mat[0], 1 | 3 | 4)
    }
}

/// Integer brick coordinate in world space (`brick_origin = coord * (voxel_size_m * 8)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BrickCoord(pub [i32; 3]);

/// Newly remeshed brick ready for same-frame inline GPU `BLAS` upload & `TriMesh` collider swap.
#[derive(Clone, Debug)]
pub struct RemeshedCsgBrick {
    pub coord: BrickCoord,
    pub mesh: RuntimeMeshAsset,
    pub collision_triangles: Vec<[Vec3; 3]>,
}

/// Output of [`SparseBrickCsgVolume::rebuild_dirty_bricks`] coupling rendering, physics, audio & AI.
#[derive(Clone, Debug, Default)]
pub struct ProceduralBlasUpdateBatch {
    pub updated_bricks: Vec<RemeshedCsgBrick>,
    pub emptied_bricks: Vec<BrickCoord>,
    /// Newly carved openings `(center_world, aperture_radius_m)` for `AcousticPortalGraph` & `NavMesh`.
    pub breached_apertures: Vec<(Vec3, f32)>,
}

/// Incremental sparse `8³`-brick CSG volume with Dual Surface-Nets iso-meshing (`REN-H12`).
#[derive(Clone, Debug)]
pub struct SparseBrickCsgVolume {
    pub voxel_size_m: f32,
    ops: Vec<GpuSdfEditOp>,
    dirty_bricks: BTreeSet<BrickCoord>,
    active_bricks: BTreeMap<BrickCoord, RuntimeMeshAsset>,
    pending_breaches: Vec<(Vec3, f32)>,
}

impl SparseBrickCsgVolume {
    #[must_use]
    pub fn new(voxel_size_m: f32) -> Self {
        Self {
            voxel_size_m: voxel_size_m.max(0.04),
            ops: Vec::new(),
            dirty_bricks: BTreeSet::new(),
            active_bricks: BTreeMap::new(),
            pending_breaches: Vec::new(),
        }
    }

    #[must_use]
    pub fn edit_ops(&self) -> &[GpuSdfEditOp] {
        &self.ops
    }

    #[must_use]
    pub fn active_brick_count(&self) -> usize {
        self.active_bricks.len()
    }

    #[must_use]
    pub fn dirty_brick_count(&self) -> usize {
        self.dirty_bricks.len()
    }

    #[must_use]
    pub fn brick_world_size(&self) -> f32 {
        self.voxel_size_m * (BRICK_VOXEL_DIM as f32)
    }

    /// Appends a CSG edit operation and marks **only** the overlapping `8³` bricks dirty.
    pub fn push_edit(&mut self, op: GpuSdfEditOp) {
        let (bmin, bmax) = op.world_aabb();
        let bsize = self.brick_world_size();
        let inv = 1.0 / bsize;
        let min_c = [
            (bmin.x * inv).floor() as i32,
            (bmin.y * inv).floor() as i32,
            (bmin.z * inv).floor() as i32,
        ];
        let max_c = [
            (bmax.x * inv).floor() as i32,
            (bmax.y * inv).floor() as i32,
            (bmax.z * inv).floor() as i32,
        ];
        for bz in min_c[2]..=max_c[2] {
            for by in min_c[1]..=max_c[1] {
                for bx in min_c[0]..=max_c[0] {
                    self.dirty_bricks.insert(BrickCoord([bx, by, bz]));
                }
            }
        }
        if op.is_subtractive() {
            let center = Vec3::new(op.pos_radius[0], op.pos_radius[1], op.pos_radius[2]);
            let rad = op.pos_radius[3].max(op.extents_smooth[0]);
            self.pending_breaches.push((center, rad));
        }
        self.ops.push(op);
    }

    /// Evaluates the exact composite signed distance field `phi(p)` (`< 0` solid interior, `> 0` air).
    #[must_use]
    pub fn sample_sdf(&self, p: Vec3) -> f32 {
        let mut d = 1.0e6_f32;
        for op in &self.ops {
            let k = op.extents_smooth[3];
            let prim = eval_primitive_sdf(p, op);
            if op.is_subtractive() {
                d = smooth_max(d, -prim, k);
            } else {
                d = smooth_min(d, prim, k);
            }
        }
        d
    }

    #[must_use]
    pub fn sample_gradient_normal(&self, p: Vec3) -> Vec3 {
        let eps = self.voxel_size_m * 0.5;
        let dx = self.sample_sdf(p + Vec3::new(eps, 0.0, 0.0))
            - self.sample_sdf(p - Vec3::new(eps, 0.0, 0.0));
        let dy = self.sample_sdf(p + Vec3::new(0.0, eps, 0.0))
            - self.sample_sdf(p - Vec3::new(0.0, eps, 0.0));
        let dz = self.sample_sdf(p + Vec3::new(0.0, 0.0, eps))
            - self.sample_sdf(p - Vec3::new(0.0, 0.0, eps));
        let g = Vec3::new(dx, dy, dz).normalize_or_zero();
        if g == Vec3::ZERO {
            Vec3::Y
        } else {
            g
        }
    }

    /// Re-evaluates and extracts Dual Surface-Nets meshes **only** for dirty bricks (`0` work on
    /// clean bricks!), returning [`ProceduralBlasUpdateBatch`] for same-frame GPU `BLAS` + physics
    /// + acoustic/AI updates.
    #[allow(clippy::too_many_lines)]
    pub fn rebuild_dirty_bricks(&mut self) -> ProceduralBlasUpdateBatch {
        let dirty: Vec<BrickCoord> = self.dirty_bricks.iter().copied().collect();
        self.dirty_bricks.clear();
        let breached_apertures = std::mem::take(&mut self.pending_breaches);

        let mut updated_bricks = Vec::new();
        let mut emptied_bricks = Vec::new();

        for coord in dirty {
            if let Some((mesh, tris)) = self.extract_brick_surface_nets(coord) {
                self.active_bricks.insert(coord, mesh.clone());
                updated_bricks.push(RemeshedCsgBrick {
                    coord,
                    mesh,
                    collision_triangles: tris,
                });
            } else if self.active_bricks.remove(&coord).is_some() {
                emptied_bricks.push(coord);
            }
        }

        ProceduralBlasUpdateBatch {
            updated_bricks,
            emptied_bricks,
            breached_apertures,
        }
    }

    #[allow(clippy::too_many_lines)]
    fn extract_brick_surface_nets(
        &self,
        coord: BrickCoord,
    ) -> Option<(RuntimeMeshAsset, Vec<[Vec3; 3]>)> {
        let h = self.voxel_size_m;
        let bsize = self.brick_world_size();
        let origin = Vec3::new(
            coord.0[0] as f32 * bsize,
            coord.0[1] as f32 * bsize,
            coord.0[2] as f32 * bsize,
        );

        let mut grid_sdf = [0.0f32; GRID_N * GRID_N * GRID_N];
        let mut any_neg = false;
        let mut any_pos = false;
        for gz in 0..GRID_N {
            for gy in 0..GRID_N {
                for gx in 0..GRID_N {
                    let p = origin + Vec3::new(gx as f32 * h, gy as f32 * h, gz as f32 * h);
                    let d = self.sample_sdf(p);
                    any_neg |= d <= 0.0;
                    any_pos |= d > 0.0;
                    grid_sdf[grid_idx(gx, gy, gz)] = d;
                }
            }
        }
        if !any_neg || !any_pos {
            return None;
        }

        // 1. Place one smooth dual Surface-Nets vertex inside every `8x8x8` cell with a sign change.
        let mut cell_vert = [u32::MAX; BRICK_VOXEL_DIM * BRICK_VOXEL_DIM * BRICK_VOXEL_DIM];
        let mut positions: Vec<[f32; 3]> = Vec::new();
        let mut normals: Vec<[f32; 3]> = Vec::new();
        let mut uvs: Vec<[f32; 2]> = Vec::new();

        let cube_edges: [([usize; 3], [usize; 3]); 12] = [
            ([0, 0, 0], [1, 0, 0]),
            ([0, 1, 0], [1, 1, 0]),
            ([0, 0, 1], [1, 0, 1]),
            ([0, 1, 1], [1, 1, 1]),
            ([0, 0, 0], [0, 1, 0]),
            ([1, 0, 0], [1, 1, 0]),
            ([0, 0, 1], [0, 1, 1]),
            ([1, 0, 1], [1, 1, 1]),
            ([0, 0, 0], [0, 0, 1]),
            ([1, 0, 0], [1, 0, 1]),
            ([0, 1, 0], [0, 1, 1]),
            ([1, 1, 0], [1, 1, 1]),
        ];

        for cz in 0..BRICK_VOXEL_DIM {
            for cy in 0..BRICK_VOXEL_DIM {
                for cx in 0..BRICK_VOXEL_DIM {
                    let mut sum_pt = Vec3::ZERO;
                    let mut crossings = 0u32;
                    for (a, b) in cube_edges {
                        let da = grid_sdf[grid_idx(cx + a[0], cy + a[1], cz + a[2])];
                        let db = grid_sdf[grid_idx(cx + b[0], cy + b[1], cz + b[2])];
                        if (da <= 0.0) != (db <= 0.0) {
                            let t = (da / (da - db)).clamp(0.0, 1.0);
                            let pa = origin
                                + Vec3::new(
                                    (cx + a[0]) as f32 * h,
                                    (cy + a[1]) as f32 * h,
                                    (cz + a[2]) as f32 * h,
                                );
                            let pb = origin
                                + Vec3::new(
                                    (cx + b[0]) as f32 * h,
                                    (cy + b[1]) as f32 * h,
                                    (cz + b[2]) as f32 * h,
                                );
                            sum_pt += pa.lerp(pb, t);
                            crossings += 1;
                        }
                    }
                    if crossings > 0 {
                        let v_pos = sum_pt * (1.0 / crossings as f32);
                        let n = self.sample_gradient_normal(v_pos);
                        let v_id = positions.len() as u32;
                        cell_vert[cell_idx(cx, cy, cz)] = v_id;
                        positions.push([v_pos.x, v_pos.y, v_pos.z]);
                        normals.push([n.x, n.y, n.z]);
                        // Triplanar dominant-axis UV projection:
                        let an = Vec3::new(n.x.abs(), n.y.abs(), n.z.abs());
                        let uv = if an.y >= an.x && an.y >= an.z {
                            [v_pos.x * 0.5, v_pos.z * 0.5]
                        } else if an.x >= an.z {
                            [v_pos.z * 0.5, v_pos.y * 0.5]
                        } else {
                            [v_pos.x * 0.5, v_pos.y * 0.5]
                        };
                        uvs.push(uv);
                    }
                }
            }
        }

        if positions.len() < 3 {
            return None;
        }

        // 2. Stitch 4-cell dual quads around every interior sign-changing grid edge!
        let mut indices: Vec<u32> = Vec::new();
        let mut tris: Vec<[Vec3; 3]> = Vec::new();
        let mut emit_quad = |v0: u32, v1: u32, v2: u32, v3: u32| {
            if v0 == u32::MAX || v1 == u32::MAX || v2 == u32::MAX || v3 == u32::MAX {
                return;
            }
            let p0 = Vec3::new(
                positions[v0 as usize][0],
                positions[v0 as usize][1],
                positions[v0 as usize][2],
            );
            let p1 = Vec3::new(
                positions[v1 as usize][0],
                positions[v1 as usize][1],
                positions[v1 as usize][2],
            );
            let p2 = Vec3::new(
                positions[v2 as usize][0],
                positions[v2 as usize][1],
                positions[v2 as usize][2],
            );
            let p3 = Vec3::new(
                positions[v3 as usize][0],
                positions[v3 as usize][1],
                positions[v3 as usize][2],
            );
            let avg_n = Vec3::new(
                normals[v0 as usize][0],
                normals[v0 as usize][1],
                normals[v0 as usize][2],
            );
            let face_n = (p1 - p0).cross(p2 - p0);
            if face_n.dot(avg_n) >= 0.0 {
                indices.extend_from_slice(&[v0, v1, v2, v0, v2, v3]);
                tris.push([p0, p1, p2]);
                tris.push([p0, p2, p3]);
            } else {
                indices.extend_from_slice(&[v0, v2, v1, v0, v3, v2]);
                tris.push([p0, p2, p1]);
                tris.push([p0, p3, p2]);
            }
        };

        // X-axis interior edges (`gy in 1..8, gz in 1..8, gx in 0..8`)
        for gz in 1..BRICK_VOXEL_DIM {
            for gy in 1..BRICK_VOXEL_DIM {
                for gx in 0..BRICK_VOXEL_DIM {
                    let d0 = grid_sdf[grid_idx(gx, gy, gz)];
                    let d1 = grid_sdf[grid_idx(gx + 1, gy, gz)];
                    if (d0 <= 0.0) != (d1 <= 0.0) {
                        emit_quad(
                            cell_vert[cell_idx(gx, gy - 1, gz - 1)],
                            cell_vert[cell_idx(gx, gy, gz - 1)],
                            cell_vert[cell_idx(gx, gy, gz)],
                            cell_vert[cell_idx(gx, gy - 1, gz)],
                        );
                    }
                }
            }
        }
        // Y-axis interior edges (`gx in 1..8, gz in 1..8, gy in 0..8`)
        for gz in 1..BRICK_VOXEL_DIM {
            for gy in 0..BRICK_VOXEL_DIM {
                for gx in 1..BRICK_VOXEL_DIM {
                    let d0 = grid_sdf[grid_idx(gx, gy, gz)];
                    let d1 = grid_sdf[grid_idx(gx, gy + 1, gz)];
                    if (d0 <= 0.0) != (d1 <= 0.0) {
                        emit_quad(
                            cell_vert[cell_idx(gx - 1, gy, gz - 1)],
                            cell_vert[cell_idx(gx - 1, gy, gz)],
                            cell_vert[cell_idx(gx, gy, gz)],
                            cell_vert[cell_idx(gx, gy, gz - 1)],
                        );
                    }
                }
            }
        }
        // Z-axis interior edges (`gx in 1..8, gy in 1..8, gz in 0..8`)
        for gz in 0..BRICK_VOXEL_DIM {
            for gy in 1..BRICK_VOXEL_DIM {
                for gx in 1..BRICK_VOXEL_DIM {
                    let d0 = grid_sdf[grid_idx(gx, gy, gz)];
                    let d1 = grid_sdf[grid_idx(gx, gy, gz + 1)];
                    if (d0 <= 0.0) != (d1 <= 0.0) {
                        emit_quad(
                            cell_vert[cell_idx(gx - 1, gy - 1, gz)],
                            cell_vert[cell_idx(gx, gy - 1, gz)],
                            cell_vert[cell_idx(gx, gy, gz)],
                            cell_vert[cell_idx(gx - 1, gy, gz)],
                        );
                    }
                }
            }
        }

        if indices.is_empty() {
            return None;
        }
        Some((
            RuntimeMeshAsset {
                positions,
                normals,
                uvs,
                indices,
                deformable: false,
            },
            tris,
        ))
    }
}

#[inline]
const fn grid_idx(gx: usize, gy: usize, gz: usize) -> usize {
    gz * GRID_N * GRID_N + gy * GRID_N + gx
}

#[inline]
const fn cell_idx(cx: usize, cy: usize, cz: usize) -> usize {
    cz * BRICK_VOXEL_DIM * BRICK_VOXEL_DIM + cy * BRICK_VOXEL_DIM + cx
}

fn eval_primitive_sdf(p: Vec3, op: &GpuSdfEditOp) -> f32 {
    let c = Vec3::new(op.pos_radius[0], op.pos_radius[1], op.pos_radius[2]);
    let r = op.pos_radius[3];
    let ext = Vec3::new(
        op.extents_smooth[0],
        op.extents_smooth[1],
        op.extents_smooth[2],
    );
    match op.kind_and_mat[0] {
        0 | 1 => {
            let q = Vec3::new(
                (p.x - c.x).abs() - ext.x,
                (p.y - c.y).abs() - ext.y,
                (p.z - c.z).abs() - ext.z,
            );
            let outside = Vec3::new(q.x.max(0.0), q.y.max(0.0), q.z.max(0.0)).length();
            let inside = q.x.max(q.y).max(q.z).min(0.0);
            outside + inside
        }
        4 => {
            let pa = p - c;
            let ba = ext - c;
            let denom = ba.length_sq().max(1.0e-6);
            let h = (pa.dot(ba) / denom).clamp(0.0, 1.0);
            (pa - ba * h).length() - r
        }
        _ => (p - c).length() - r,
    }
}

#[inline]
fn smooth_min(a: f32, b: f32, k: f32) -> f32 {
    if k <= 1.0e-5 {
        return a.min(b);
    }
    let h = (0.5 + 0.5 * (b - a) / k).clamp(0.0, 1.0);
    b * (1.0 - h) + a * h - k * h * (1.0 - h)
}

#[inline]
fn smooth_max(a: f32, b: f32, k: f32) -> f32 {
    -smooth_min(-a, -b, k)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_brick_csg_carves_tunnel_through_wall_updating_only_touched_bricks_and_apertures() {
        let mut csg = SparseBrickCsgVolume::new(0.25); // `2.0 m` per `8^3` brick!

        // 1. Author a `6m x 4m x 1.2m` stone vault wall at origin.
        csg.push_edit(GpuSdfEditOp::box_union(
            Vec3::ZERO,
            Vec3::new(3.0, 2.0, 0.6),
            0.05,
            1,
        ));
        let initial_batch = csg.rebuild_dirty_bricks();
        let initial_bricks = csg.active_brick_count();
        assert!(initial_bricks >= 8);
        assert!(!initial_batch.updated_bricks.is_empty());
        assert!(
            csg.sample_sdf(Vec3::ZERO) < -0.4,
            "origin is solid wall interior!"
        );

        // 2. Blast/melt a `1.1 m`-radius capsule breach straight through the center of the wall!
        csg.push_edit(GpuSdfEditOp::capsule_carve(
            Vec3::new(0.0, 0.0, -2.0),
            Vec3::new(0.0, 0.0, 2.0),
            1.1,
            0.12,
        ));
        let dirty_for_breach = csg.dirty_brick_count();
        assert!(
            dirty_for_breach < initial_bricks,
            "sparse dirty tracking must touch ONLY central bricks ({dirty_for_breach} < {initial_bricks})!"
        );

        let breach_batch = csg.rebuild_dirty_bricks();
        assert_eq!(breach_batch.breached_apertures.len(), 1);
        assert!(
            csg.sample_sdf(Vec3::ZERO) > 0.8,
            "origin must now be open carved tunnel air (`phi > 0`)!"
        );
        assert!(
            breach_batch
                .updated_bricks
                .iter()
                .all(|b| b.mesh.indices.len() >= 6 && !b.collision_triangles.is_empty()),
            "every remeshed brick emits valid GPU BLAS triangles & physics TriMesh triangles!"
        );
    }
}
