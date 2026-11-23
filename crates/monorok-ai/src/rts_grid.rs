//! Deterministic 2D RTS Dijkstra Flow Fields (multi-hundred-unit platoon steering) and
//! Bresenham line-of-sight Fog-of-War grids (tailored for RTS & squad tactics games).

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use monorok_core::Vec2;

/// Impassable cell cost sentinel (`255` = cliff, wall, building, deep water).
pub const FLOW_COST_IMPASSABLE: u8 = u8::MAX;

/// Multi-goal 8-connected Dijkstra Flow Field over a uniform 2D XZ world grid.
#[derive(Clone, Debug)]
pub struct FlowField2D {
    pub cols: usize,
    pub rows: usize,
    pub cell_size: f32,
    pub origin_xz: Vec2,
    pub costs: Vec<u8>,
    pub integration: Vec<u32>,
    pub flow_dirs: Vec<Vec2>,
}

impl FlowField2D {
    #[must_use]
    pub fn new(cols: usize, rows: usize, cell_size: f32, origin_xz: Vec2) -> Self {
        let c = cols.max(2);
        let r = rows.max(2);
        let n = c * r;
        Self {
            cols: c,
            rows: r,
            cell_size: cell_size.max(0.1),
            origin_xz,
            costs: vec![1; n],
            integration: vec![u32::MAX; n],
            flow_dirs: vec![Vec2::ZERO; n],
        }
    }

    pub fn set_cost(&mut self, cx: usize, cz: usize, cost: u8) {
        if cx < self.cols && cz < self.rows {
            self.costs[cz * self.cols + cx] = cost.max(1);
        }
    }

    #[must_use]
    pub fn world_to_cell(&self, world_x: f32, world_z: f32) -> Option<(usize, usize)> {
        let lx = (world_x - self.origin_xz.x) / self.cell_size;
        let lz = (world_z - self.origin_xz.y) / self.cell_size;
        if lx < 0.0 || lz < 0.0 {
            return None;
        }
        let cx = lx.floor() as usize;
        let cz = lz.floor() as usize;
        (cx < self.cols && cz < self.rows).then_some((cx, cz))
    }

    /// Computes shortest integration distances and normalized steering directions toward `goals`.
    pub fn compute_for_goals(&mut self, goals: &[(usize, usize)]) {
        self.integration.fill(u32::MAX);
        self.flow_dirs.fill(Vec2::ZERO);
        let mut heap: BinaryHeap<Reverse<(u32, usize)>> = BinaryHeap::new();

        for &(gx, gz) in goals {
            if gx < self.cols && gz < self.rows {
                let idx = gz * self.cols + gx;
                if self.costs[idx] != FLOW_COST_IMPASSABLE {
                    self.integration[idx] = 0;
                    heap.push(Reverse((0, idx)));
                }
            }
        }

        let dirs: [(isize, isize, u32); 8] = [
            (-1, 0, 10),
            (1, 0, 10),
            (0, -1, 10),
            (0, 1, 10),
            (-1, -1, 14),
            (1, -1, 14),
            (-1, 1, 14),
            (1, 1, 14),
        ];

        while let Some(Reverse((curr_dist, idx))) = heap.pop() {
            if curr_dist > self.integration[idx] {
                continue;
            }
            let cx = (idx % self.cols) as isize;
            let cz = (idx / self.cols) as isize;

            for &(dx, dz, base_step) in &dirs {
                let nx = cx + dx;
                let nz = cz + dz;
                if nx < 0 || nz < 0 || nx >= self.cols as isize || nz >= self.rows as isize {
                    continue;
                }
                let n_idx = (nz as usize) * self.cols + (nx as usize);
                let cell_cost = self.costs[n_idx];
                if cell_cost == FLOW_COST_IMPASSABLE {
                    continue;
                }
                // Prevent diagonal corner-clipping through orthogonal wall corners.
                if dx != 0 && dz != 0 {
                    let adj_x = (cz as usize) * self.cols + (nx as usize);
                    let adj_z = (nz as usize) * self.cols + (cx as usize);
                    if self.costs[adj_x] == FLOW_COST_IMPASSABLE
                        || self.costs[adj_z] == FLOW_COST_IMPASSABLE
                    {
                        continue;
                    }
                }
                let next_dist = curr_dist.saturating_add(base_step * u32::from(cell_cost));
                if next_dist < self.integration[n_idx] {
                    self.integration[n_idx] = next_dist;
                    heap.push(Reverse((next_dist, n_idx)));
                }
            }
        }

        for cz in 0..self.rows {
            for cx in 0..self.cols {
                let idx = cz * self.cols + cx;
                let center_d = self.integration[idx];
                if center_d == 0 || center_d == u32::MAX {
                    continue;
                }
                let mut best_d = center_d;
                let mut best_dir = Vec2::ZERO;
                for &(dx, dz, _) in &dirs {
                    let nx = cx as isize + dx;
                    let nz = cz as isize + dz;
                    if nx < 0 || nz < 0 || nx >= self.cols as isize || nz >= self.rows as isize {
                        continue;
                    }
                    let n_idx = (nz as usize) * self.cols + (nx as usize);
                    if dx != 0 && dz != 0 {
                        let adj_x = cz * self.cols + (nx as usize);
                        let adj_z = (nz as usize) * self.cols + cx;
                        if self.costs[adj_x] == FLOW_COST_IMPASSABLE
                            || self.costs[adj_z] == FLOW_COST_IMPASSABLE
                        {
                            continue;
                        }
                    }
                    let nd = self.integration[n_idx];
                    if nd < best_d {
                        best_d = nd;
                        best_dir = Vec2::new(dx as f32, dz as f32).normalize_or_zero();
                    }
                }
                self.flow_dirs[idx] = best_dir;
            }
        }
    }

    /// Samples the normalized XZ steering vector at `(world_x, world_z)`.
    #[must_use]
    pub fn sample_flow_world(&self, world_x: f32, world_z: f32) -> Vec2 {
        let Some((cx, cz)) = self.world_to_cell(world_x, world_z) else {
            return Vec2::ZERO;
        };
        self.flow_dirs[cz * self.cols + cx]
    }
}

/// Fog-of-war shroud state per map tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CellVisibility {
    Unexplored = 0,
    ShroudExplored = 1,
    Visible = 2,
}

/// Deterministic RTS/tactics Fog-of-War grid with Bresenham line-of-sight obstacle blocking.
#[derive(Clone, Debug)]
pub struct FogOfWarGrid {
    pub cols: usize,
    pub rows: usize,
    cells: Vec<CellVisibility>,
}

impl FogOfWarGrid {
    #[must_use]
    pub fn new(cols: usize, rows: usize) -> Self {
        let c = cols.max(1);
        let r = rows.max(1);
        Self {
            cols: c,
            rows: r,
            cells: vec![CellVisibility::Unexplored; c * r],
        }
    }

    #[must_use]
    pub fn get(&self, cx: usize, cz: usize) -> CellVisibility {
        if cx < self.cols && cz < self.rows {
            self.cells[cz * self.cols + cx]
        } else {
            CellVisibility::Unexplored
        }
    }

    /// Demotes all currently `Visible` cells to `ShroudExplored` at the start of a sight tick.
    pub fn step_decay_visible_to_explored(&mut self) {
        for cell in &mut self.cells {
            if *cell == CellVisibility::Visible {
                *cell = CellVisibility::ShroudExplored;
            }
        }
    }

    /// Reveals cells within circular `radius_cells` around `origin` that have unobstructed LOS.
    pub fn reveal_sight_radius<F>(
        &mut self,
        origin: (usize, usize),
        radius_cells: i32,
        blocks_los: F,
    ) where
        F: Fn(usize, usize) -> bool,
    {
        let (ox, oz) = (origin.0 as i32, origin.1 as i32);
        let r = radius_cells.max(0);
        let r2 = r * r;

        for dz in -r..=r {
            for dx in -r..=r {
                if dx * dx + dz * dz > r2 {
                    continue;
                }
                let tx = ox + dx;
                let tz = oz + dz;
                if tx < 0 || tz < 0 || tx >= self.cols as i32 || tz >= self.rows as i32 {
                    continue;
                }
                if has_bresenham_los(ox, oz, tx, tz, &blocks_los) {
                    self.cells[(tz as usize) * self.cols + (tx as usize)] = CellVisibility::Visible;
                }
            }
        }
    }
}

fn has_bresenham_los<F>(mut x0: i32, mut z0: i32, x1: i32, z1: i32, blocks_los: &F) -> bool
where
    F: Fn(usize, usize) -> bool,
{
    let dx = (x1 - x0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let dz = -(z1 - z0).abs();
    let sz = if z0 < z1 { 1 } else { -1 };
    let mut err = dx + dz;

    loop {
        if x0 == x1 && z0 == z1 {
            return true;
        }
        let e2 = 2 * err;
        if e2 >= dz {
            err += dz;
            x0 += sx;
        }
        if e2 <= dx {
            err += dx;
            z0 += sz;
        }
        if (x0 != x1 || z0 != z1) && blocks_los(x0 as usize, z0 as usize) {
            return false;
        }
    }
}

/// Tactical squad formation layout shape for RTS / squad-tactics move orders.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SquadFormation {
    BoxGrid,
    Wedge,
    LineAbreast,
}

/// Computes world-space XZ destination slots oriented along `facing_xz` around `anchor_xz`.
#[must_use]
pub fn compute_squad_formation_slots(
    anchor_xz: Vec2,
    facing_xz: Vec2,
    unit_count: usize,
    spacing: f32,
    formation: SquadFormation,
) -> Vec<Vec2> {
    if unit_count == 0 {
        return Vec::new();
    }
    let sp = spacing.max(0.25);
    let fwd = if facing_xz.length_sq() > 1e-6 {
        facing_xz.normalize_or_zero()
    } else {
        Vec2::new(0.0, -1.0)
    };
    let right = Vec2::new(-fwd.y, fwd.x);
    let mut slots = Vec::with_capacity(unit_count);

    match formation {
        SquadFormation::BoxGrid => {
            let cols = (unit_count as f32).sqrt().ceil().max(1.0) as usize;
            for i in 0..unit_count {
                let col = i % cols;
                let row = i / cols;
                let row_len = if (row + 1) * cols <= unit_count {
                    cols
                } else {
                    unit_count - row * cols
                };
                let lateral = ((col as f32) - ((row_len - 1) as f32) * 0.5) * sp;
                let depth = -(row as f32) * sp;
                slots.push(anchor_xz + right * lateral + fwd * depth);
            }
        }
        SquadFormation::Wedge => {
            slots.push(anchor_xz);
            let mut placed = 1usize;
            let mut rank = 1usize;
            while placed < unit_count {
                for side in [-1.0_f32, 1.0_f32] {
                    if placed >= unit_count {
                        break;
                    }
                    let lateral = side * (rank as f32) * sp;
                    let depth = -(rank as f32) * sp * 0.85;
                    slots.push(anchor_xz + right * lateral + fwd * depth);
                    placed += 1;
                }
                rank += 1;
            }
        }
        SquadFormation::LineAbreast => {
            for i in 0..unit_count {
                let lateral = ((i as f32) - ((unit_count - 1) as f32) * 0.5) * sp;
                slots.push(anchor_xz + right * lateral);
            }
        }
    }
    slots
}
