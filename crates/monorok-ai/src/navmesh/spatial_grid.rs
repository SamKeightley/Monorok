//! Uniform 2D XZ CSR spatial grid accelerating nearest-polygon queries (AI-001).

use monorok_core::Vec3;

use super::types::NavPoly;

pub(super) fn triangle_aabb_min_dist_sq(query: Vec3, a: Vec3, b: Vec3, c: Vec3) -> f32 {
    let min_x = a.x.min(b.x).min(c.x);
    let max_x = a.x.max(b.x).max(c.x);
    let min_y = a.y.min(b.y).min(c.y);
    let max_y = a.y.max(b.y).max(c.y);
    let min_z = a.z.min(b.z).min(c.z);
    let max_z = a.z.max(b.z).max(c.z);
    let dx = if query.x < min_x {
        min_x - query.x
    } else if query.x > max_x {
        query.x - max_x
    } else {
        0.0
    };
    let dy = if query.y < min_y {
        min_y - query.y
    } else if query.y > max_y {
        query.y - max_y
    } else {
        0.0
    };
    let dz = if query.z < min_z {
        min_z - query.z
    } else if query.z > max_z {
        query.z - max_z
    } else {
        0.0
    };
    dx * dx + dy * dy + dz * dz
}

/// Flat CSR uniform 2D XZ spatial grid accelerating [`NavMesh::find_nearest_poly`] to `O(1)`
/// average time with zero per-query allocations and bit-exact tie-breaking parity (`AI-001`).
#[derive(Clone, Debug, Default)]
pub(super) struct NavPolySpatialGrid {
    pub(super) min_x: f32,
    pub(super) min_z: f32,
    pub(super) cell_size: f32,
    pub(super) inv_cell_size: f32,
    pub(super) cols: usize,
    pub(super) rows: usize,
    pub(super) cell_starts: Vec<u32>,
    pub(super) cell_polys: Vec<u32>,
    pub(super) poly_count: usize,
}

impl NavPolySpatialGrid {
    pub(super) fn build(polys: &[NavPoly]) -> Self {
        let count = polys.len();
        if count == 0 {
            return Self::default();
        }
        let mut min_x = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut min_z = f32::INFINITY;
        let mut max_z = f32::NEG_INFINITY;
        for p in polys {
            for v in p.vertices {
                min_x = min_x.min(v.x);
                max_x = max_x.max(v.x);
                min_z = min_z.min(v.z);
                max_z = max_z.max(v.z);
            }
        }
        let span_x = (max_x - min_x).max(0.5);
        let span_z = (max_z - min_z).max(0.5);
        let area = span_x * span_z;
        // Aim for ~2-4 polygons per cell, bounded to <= 128x128 grid.
        let raw_cell = ((area / (count as f32).max(1.0)).sqrt() * 1.5).max(0.5);
        let cell_size = raw_cell.max(span_x / 128.0).max(span_z / 128.0).max(0.25);
        let inv_cell_size = 1.0 / cell_size;
        let cols = (((span_x * inv_cell_size).ceil() as usize).clamp(1, 128)).max(1);
        let rows = (((span_z * inv_cell_size).ceil() as usize).clamp(1, 128)).max(1);
        let num_cells = cols * rows;

        let mut cell_counts = vec![0u32; num_cells];
        let poly_bounds = |p: &NavPoly| -> (usize, usize, usize, usize) {
            let [a, b, c] = p.vertices;
            let pmin_x = a.x.min(b.x).min(c.x);
            let pmax_x = a.x.max(b.x).max(c.x);
            let pmin_z = a.z.min(b.z).min(c.z);
            let pmax_z = a.z.max(b.z).max(c.z);
            let x0 = (((pmin_x - min_x) * inv_cell_size).floor() as isize)
                .clamp(0, cols as isize - 1) as usize;
            let x1 = (((pmax_x - min_x) * inv_cell_size).floor() as isize)
                .clamp(0, cols as isize - 1) as usize;
            let z0 = (((pmin_z - min_z) * inv_cell_size).floor() as isize)
                .clamp(0, rows as isize - 1) as usize;
            let z1 = (((pmax_z - min_z) * inv_cell_size).floor() as isize)
                .clamp(0, rows as isize - 1) as usize;
            (x0, x1, z0, z1)
        };

        for p in polys {
            let (x0, x1, z0, z1) = poly_bounds(p);
            for cz in z0..=z1 {
                let row_off = cz * cols;
                for cx in x0..=x1 {
                    cell_counts[row_off + cx] += 1;
                }
            }
        }

        let mut cell_starts = Vec::with_capacity(num_cells + 1);
        let mut total = 0u32;
        for &c in &cell_counts {
            cell_starts.push(total);
            total += c;
        }
        cell_starts.push(total);

        let mut cursors = cell_starts[..num_cells].to_vec();
        let mut cell_polys = vec![0u32; total as usize];
        for (p_idx, p) in polys.iter().enumerate() {
            let (x0, x1, z0, z1) = poly_bounds(p);
            for cz in z0..=z1 {
                let row_off = cz * cols;
                for cx in x0..=x1 {
                    let cell = row_off + cx;
                    let dst = cursors[cell] as usize;
                    cursors[cell] += 1;
                    cell_polys[dst] = p_idx as u32;
                }
            }
        }

        Self {
            min_x,
            min_z,
            cell_size,
            inv_cell_size,
            cols,
            rows,
            cell_starts,
            cell_polys,
            poly_count: count,
        }
    }

    #[inline]
    pub(super) fn ring_min_xz_dist_sq(
        &self,
        query: Vec3,
        qcx: usize,
        qcz: usize,
        ring: usize,
    ) -> f32 {
        if ring == 0 {
            return 0.0;
        }
        let mut min_d2 = f32::INFINITY;
        if qcx >= ring {
            let x_edge = self.min_x + ((qcx + 1 - ring) as f32) * self.cell_size;
            let dx = (query.x - x_edge).max(0.0);
            min_d2 = min_d2.min(dx * dx);
        }
        if qcx + ring < self.cols {
            let x_edge = self.min_x + ((qcx + ring) as f32) * self.cell_size;
            let dx = (x_edge - query.x).max(0.0);
            min_d2 = min_d2.min(dx * dx);
        }
        if qcz >= ring {
            let z_edge = self.min_z + ((qcz + 1 - ring) as f32) * self.cell_size;
            let dz = (query.z - z_edge).max(0.0);
            min_d2 = min_d2.min(dz * dz);
        }
        if qcz + ring < self.rows {
            let z_edge = self.min_z + ((qcz + ring) as f32) * self.cell_size;
            let dz = (z_edge - query.z).max(0.0);
            min_d2 = min_d2.min(dz * dz);
        }
        min_d2
    }
}
