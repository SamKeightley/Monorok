//! 3D Walkable Navigation Mesh builder (`TriMesh` + `HeightField`), dynamic obstacle carving,
//! off-mesh links, and deterministic A* + Simple Stupid Funnel (`SSFA`) pathfinding.

mod funnel;
mod spatial_grid;
mod types;

pub use types::{
    NavAcousticAperture, NavMeshBuildConfig, NavPath, NavPathScratch, NavPoly, NavWaypoint,
    OffMeshLink, MAX_NAV_ACOUSTIC_APERTURES,
};

use monorok_core::{Vec2, Vec3};
use monorok_physics::{closest_point_on_triangle, Aabb, HeightFieldCollider, TriMeshCollider};

use self::funnel::{link_portal_neighbors, orient_portal_left_right, string_pull_funnel_into};
use self::spatial_grid::{triangle_aabb_min_dist_sq, NavPolySpatialGrid};
use self::types::{AStarNode, StepEdge};

/// Deterministic 3D navigation mesh supporting `TriMesh`/`HeightField` generation, dynamic
/// obstacle carving, pre-indexed off-mesh links, uniform 2D spatial lookup grid, and A* + funnel
/// string-pulling.
#[derive(Clone, Debug)]
pub struct NavMesh {
    pub polys: Vec<NavPoly>,
    pub off_mesh_links: Vec<OffMeshLink>,
    spatial_grid: NavPolySpatialGrid,
    link_heads: Vec<u32>,
    link_ends: Vec<u32>,
    link_ids: Vec<u32>,
    link_forward: Vec<u8>,
    min_link_cost_scale: f32,
    indexed_poly_count: usize,
    indexed_link_count: usize,
}

impl Default for NavMesh {
    fn default() -> Self {
        Self::new()
    }
}

impl NavMesh {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            polys: Vec::new(),
            off_mesh_links: Vec::new(),
            spatial_grid: NavPolySpatialGrid {
                min_x: 0.0,
                min_z: 0.0,
                cell_size: 1.0,
                inv_cell_size: 1.0,
                cols: 0,
                rows: 0,
                cell_starts: Vec::new(),
                cell_polys: Vec::new(),
                poly_count: 0,
            },
            link_heads: Vec::new(),
            link_ends: Vec::new(),
            link_ids: Vec::new(),
            link_forward: Vec::new(),
            min_link_cost_scale: 1.0,
            indexed_poly_count: 0,
            indexed_link_count: 0,
        }
    }

    /// Rebuilds the cached CSR off-mesh link adjacency table once on mutation so pathfinding
    /// queries perform zero link indexing or allocations.
    pub fn rebuild_off_mesh_index(&mut self) {
        let n = self.polys.len();
        self.link_heads.clear();
        self.link_heads.resize(n, 0);
        self.link_ends.clear();
        self.link_ends.resize(n, 0);
        let mut h_scale = 1.0_f32;
        for link in &self.off_mesh_links {
            h_scale = h_scale.min(link.cost_multiplier.clamp(0.1, 1.0));
            if (link.from_poly as usize) < n {
                self.link_ends[link.from_poly as usize] += 1;
            }
            if link.bidirectional && (link.to_poly as usize) < n && link.to_poly != link.from_poly {
                self.link_ends[link.to_poly as usize] += 1;
            }
        }
        let mut sum = 0u32;
        for i in 0..n {
            let count = self.link_ends[i];
            self.link_heads[i] = sum;
            sum += count;
            self.link_ends[i] = sum;
        }
        self.link_ids.clear();
        self.link_ids.resize(sum as usize, 0);
        self.link_forward.clear();
        self.link_forward.resize(sum as usize, 0);
        let mut cursor = self.link_heads.clone();
        for (link_idx, link) in self.off_mesh_links.iter().enumerate() {
            if (link.from_poly as usize) < n {
                let slot = cursor[link.from_poly as usize] as usize;
                cursor[link.from_poly as usize] += 1;
                self.link_ids[slot] = link_idx as u32;
                self.link_forward[slot] = 1;
            }
            if link.bidirectional && (link.to_poly as usize) < n && link.to_poly != link.from_poly {
                let slot = cursor[link.to_poly as usize] as usize;
                cursor[link.to_poly as usize] += 1;
                self.link_ids[slot] = link_idx as u32;
                self.link_forward[slot] = 0;
            }
        }
        self.min_link_cost_scale = h_scale;
        self.indexed_poly_count = n;
        self.indexed_link_count = self.off_mesh_links.len();
    }

    /// Rebuilds the uniform 2D XZ spatial lookup grid after direct mutations to `self.polys`.
    pub fn rebuild_spatial_grid(&mut self) {
        self.spatial_grid = NavPolySpatialGrid::build(&self.polys);
    }

    /// Builds a walkable [`NavMesh`] from raw world-space triangles.
    #[must_use]
    pub fn build_from_triangles(triangles: &[[Vec3; 3]], cfg: &NavMeshBuildConfig) -> Self {
        let min_normal_y = cfg.max_slope_deg.clamp(0.0, 89.0).to_radians().cos();
        let mut polys = Vec::new();
        for &[v0, v1, v2] in triangles {
            let mut n = (v1 - v0).cross(v2 - v0);
            let len = n.length();
            if len < 1e-6 {
                continue;
            }
            n = n / len;
            let verts = if n.y < 0.0 {
                n = -n;
                [v0, v2, v1]
            } else {
                [v0, v1, v2]
            };
            if n.y < min_normal_y {
                continue;
            }
            let id = polys.len() as u32;
            let center = (verts[0] + verts[1] + verts[2]) / 3.0;
            polys.push(NavPoly {
                id,
                vertices: verts,
                neighbors: [None; 3],
                center,
                normal: n,
                area_cost: 1.0,
                carved_disabled: false,
            });
        }
        link_portal_neighbors(&mut polys, cfg.vertex_weld_eps, cfg.max_step_height);
        let spatial_grid = NavPolySpatialGrid::build(&polys);
        let n = polys.len();
        Self {
            polys,
            off_mesh_links: Vec::new(),
            spatial_grid,
            link_heads: vec![0; n],
            link_ends: vec![0; n],
            link_ids: Vec::new(),
            link_forward: Vec::new(),
            min_link_cost_scale: 1.0,
            indexed_poly_count: n,
            indexed_link_count: 0,
        }
    }

    /// Builds a walkable [`NavMesh`] directly from a [`TriMeshCollider`].
    #[must_use]
    pub fn build_from_trimesh(mesh: &TriMeshCollider, cfg: &NavMeshBuildConfig) -> Self {
        let mut tris = Vec::with_capacity(mesh.triangles.len());
        for &[i0, i1, i2] in &mesh.triangles {
            tris.push([
                mesh.vertices[i0 as usize],
                mesh.vertices[i1 as usize],
                mesh.vertices[i2 as usize],
            ]);
        }
        Self::build_from_triangles(&tris, cfg)
    }

    /// Builds a walkable [`NavMesh`] directly from a [`HeightFieldCollider`].
    #[must_use]
    pub fn build_from_heightfield(hf: &HeightFieldCollider, cfg: &NavMeshBuildConfig) -> Self {
        let half_w = ((hf.cols - 1) as f32) * hf.cell_size * 0.5;
        let half_d = ((hf.rows - 1) as f32) * hf.cell_size * 0.5;
        let mut tris = Vec::with_capacity((hf.cols - 1) * (hf.rows - 1) * 2);
        for rz in 0..(hf.rows - 1) {
            for cx in 0..(hf.cols - 1) {
                let x0 = (cx as f32) * hf.cell_size - half_w;
                let x1 = x0 + hf.cell_size;
                let z0 = (rz as f32) * hf.cell_size - half_d;
                let z1 = z0 + hf.cell_size;
                let p00 = Vec3::new(x0, hf.heights[rz * hf.cols + cx], z0);
                let p10 = Vec3::new(x1, hf.heights[rz * hf.cols + cx + 1], z0);
                let p01 = Vec3::new(x0, hf.heights[(rz + 1) * hf.cols + cx], z1);
                let p11 = Vec3::new(x1, hf.heights[(rz + 1) * hf.cols + cx + 1], z1);
                tris.push([p00, p01, p10]);
                tris.push([p10, p01, p11]);
            }
        }
        Self::build_from_triangles(&tris, cfg)
    }

    /// Registers an off-mesh link (jump, drop, ladder, portal) between the nearest walkable
    /// polygons to `start_pos` and `end_pos`.
    pub fn add_off_mesh_link(
        &mut self,
        start_pos: Vec3,
        end_pos: Vec3,
        bidirectional: bool,
        cost_multiplier: f32,
    ) -> Option<u32> {
        let (from_poly, snapped_start) = self.find_nearest_poly(start_pos)?;
        let (to_poly, snapped_end) = self.find_nearest_poly(end_pos)?;
        if from_poly == to_poly {
            return None;
        }
        let id = self.off_mesh_links.len() as u32;
        self.off_mesh_links.push(OffMeshLink {
            id,
            from_poly,
            to_poly,
            start_pos: snapped_start,
            end_pos: snapped_end,
            bidirectional,
            cost_multiplier: cost_multiplier.max(0.1),
        });
        self.rebuild_off_mesh_index();
        Some(id)
    }

    /// Dynamically disables walkable polygons intersecting `obstacle_aabb`, returning the count
    /// of newly carved polygons.
    pub fn carve_aabb_obstacle(&mut self, obstacle_aabb: &Aabb) -> usize {
        let mut count = 0;
        for poly in &mut self.polys {
            if !poly.carved_disabled && poly.aabb().intersects(obstacle_aabb) {
                poly.carved_disabled = true;
                count += 1;
            }
        }
        count
    }

    /// Restores all dynamically carved polygons back to walkable status.
    pub fn clear_carved_obstacles(&mut self) {
        for poly in &mut self.polys {
            poly.carved_disabled = false;
        }
    }

    #[must_use]
    pub fn active_poly_count(&self) -> usize {
        self.polys.iter().filter(|p| !p.carved_disabled).count()
    }

    /// Extracts doorway and corridor-corner apertures from narrow chokepoints and obstacle
    /// boundaries on this [`NavMesh`] (`AI-005`).
    ///
    /// Each aperture is plain geometry ([`NavAcousticAperture`]): id, position, and half-width.
    /// At most [`MAX_NAV_ACOUSTIC_APERTURES`] apertures are returned.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn extract_acoustic_portals(
        &self,
        max_aperture_width_m: f32,
        min_separation_m: f32,
        eye_height_offset_m: f32,
    ) -> Vec<NavAcousticAperture> {
        let mut wall_edges: Vec<(Vec3, Vec3)> = Vec::new();
        for poly in &self.polys {
            if poly.carved_disabled {
                continue;
            }
            for e_idx in 0..3 {
                let is_boundary = match poly.neighbors[e_idx] {
                    None => true,
                    Some(nb) => self
                        .polys
                        .get(nb as usize)
                        .is_none_or(|np| np.carved_disabled),
                };
                if is_boundary {
                    let va = poly.vertices[e_idx];
                    let vb = poly.vertices[(e_idx + 1) % 3];
                    wall_edges.push((va, vb));
                }
            }
        }
        if wall_edges.is_empty() {
            return Vec::new();
        }

        let max_w = max_aperture_width_m.max(1.0);
        let min_sep2 = min_separation_m.max(0.5) * min_separation_m.max(0.5);
        let mut candidates: Vec<(Vec3, f32, f32)> = Vec::new();

        for poly in &self.polys {
            if poly.carved_disabled {
                continue;
            }
            for e_idx in 0..3 {
                let Some(nb_id) = poly.neighbors[e_idx] else {
                    continue;
                };
                if nb_id <= poly.id {
                    continue;
                }
                let Some(nb_poly) = self.polys.get(nb_id as usize) else {
                    continue;
                };
                if nb_poly.carved_disabled {
                    continue;
                }

                let va = poly.vertices[e_idx];
                let vb = poly.vertices[(e_idx + 1) % 3];
                let mid = (va + vb) * 0.5;
                let flow_xz = Vec2::new(
                    nb_poly.center.x - poly.center.x,
                    nb_poly.center.z - poly.center.z,
                )
                .normalize_or_zero();
                let side_xz = Vec2::new(-flow_xz.y, flow_xz.x);

                let mut left_d = f32::INFINITY;
                let mut right_d = f32::INFINITY;
                for &(wa, wb) in &wall_edges {
                    let wmid = (wa + wb) * 0.5;
                    let rel = Vec2::new(wmid.x - mid.x, wmid.z - mid.z);
                    let dist = rel.length();
                    if dist > max_w {
                        continue;
                    }
                    let side_proj = rel.dot(side_xz);
                    if side_proj > 0.15 {
                        left_d = left_d.min(dist);
                    } else if side_proj < -0.15 {
                        right_d = right_d.min(dist);
                    }
                }

                let span = left_d + right_d;
                let min_wall = left_d.min(right_d);
                // Match either a two-sided doorway/corridor chokepoint OR a tight wall-end diffraction corner!
                if span <= max_w || min_wall <= 1.25 {
                    let half_w = if span.is_finite() {
                        (span * 0.5).clamp(0.45, max_w * 0.5)
                    } else {
                        min_wall.clamp(0.55, 1.45)
                    };
                    let score = if span.is_finite() {
                        span
                    } else {
                        min_wall * 2.2
                    };
                    candidates.push((
                        Vec3::new(mid.x, mid.y + eye_height_offset_m, mid.z),
                        half_w,
                        score,
                    ));
                }
            }
        }

        candidates.sort_by(|a, b| a.2.total_cmp(&b.2));
        let mut portals = Vec::new();
        for (pos, hw, _) in candidates {
            if portals
                .iter()
                .any(|p: &NavAcousticAperture| (p.position - pos).length_sq() < min_sep2)
            {
                continue;
            }
            let id = (portals.len() as u16).saturating_add(200);
            portals.push(NavAcousticAperture::new(id, pos, hw));
            if portals.len() >= MAX_NAV_ACOUSTIC_APERTURES {
                break;
            }
        }
        portals
    }

    fn find_nearest_poly_linear(&self, query: Vec3) -> Option<(u32, Vec3)> {
        let mut best: Option<(u32, Vec3, f32)> = None;
        for poly in &self.polys {
            if poly.carved_disabled {
                continue;
            }
            let [a, b, c] = poly.vertices;
            // Index order is preserved. Skip a triangle only when its AABB is strictly farther
            // than the best point so equal distances still pick the earliest polygon.
            if let Some((_, _, best_d2)) = best {
                if triangle_aabb_min_dist_sq(query, a, b, c) > best_d2 {
                    continue;
                }
            }
            let cp = closest_point_on_triangle(query, a, b, c);
            let d2 = (query - cp).length_sq();
            if best.is_none_or(|(_, _, prev_d2)| d2 < prev_d2) {
                best = Some((poly.id, cp, d2));
            }
        }
        best.map(|(id, pt, _)| (id, pt))
    }

    /// Finds the closest non-carved [`NavPoly`] and clamped surface point to `query` using the
    /// uniform 2D XZ spatial grid (`O(1)` average time, zero heap allocations, bit-exact tie-break).
    #[must_use]
    pub fn find_nearest_poly(&self, query: Vec3) -> Option<(u32, Vec3)> {
        if self.polys.is_empty() {
            return None;
        }
        let grid = &self.spatial_grid;
        if self.polys.len() <= 32 || grid.poly_count != self.polys.len() || grid.cols == 0 {
            return self.find_nearest_poly_linear(query);
        }

        let qcx = (((query.x - grid.min_x) * grid.inv_cell_size).floor() as isize)
            .clamp(0, grid.cols as isize - 1) as usize;
        let qcz = (((query.z - grid.min_z) * grid.inv_cell_size).floor() as isize)
            .clamp(0, grid.rows as isize - 1) as usize;
        let max_ring = qcx
            .max(grid.cols - 1 - qcx)
            .max(qcz.max(grid.rows - 1 - qcz));

        let mut best: Option<(u32, Vec3, f32)> = None;

        let inspect_cell = |cx: usize, cz: usize, best: &mut Option<(u32, Vec3, f32)>| {
            let cell = cz * grid.cols + cx;
            let lo = grid.cell_starts[cell] as usize;
            let hi = grid.cell_starts[cell + 1] as usize;
            for &p_idx in &grid.cell_polys[lo..hi] {
                let poly = &self.polys[p_idx as usize];
                if poly.carved_disabled {
                    continue;
                }
                let [a, b, c] = poly.vertices;
                if let Some((_, _, best_d2)) = *best {
                    if triangle_aabb_min_dist_sq(query, a, b, c) > best_d2 {
                        continue;
                    }
                }
                let cp = closest_point_on_triangle(query, a, b, c);
                let d2 = (query - cp).length_sq();
                let is_better = match *best {
                    None => true,
                    Some((prev_id, _, prev_d2)) => {
                        d2 < prev_d2 || (d2.to_bits() == prev_d2.to_bits() && poly.id < prev_id)
                    }
                };
                if is_better {
                    *best = Some((poly.id, cp, d2));
                }
            }
        };

        for ring in 0..=max_ring {
            if let Some((_, _, best_d2)) = best {
                if best_d2 < grid.ring_min_xz_dist_sq(query, qcx, qcz, ring) {
                    break;
                }
            }
            if ring == 0 {
                inspect_cell(qcx, qcz, &mut best);
                continue;
            }
            let x_lo = qcx.saturating_sub(ring);
            let x_hi = (qcx + ring).min(grid.cols - 1);
            let z_lo = qcz.saturating_sub(ring);
            let z_hi = (qcz + ring).min(grid.rows - 1);

            // Top and bottom rows of the ring perimeter.
            if qcz >= ring {
                for cx in x_lo..=x_hi {
                    inspect_cell(cx, qcz - ring, &mut best);
                }
            }
            if qcz + ring < grid.rows {
                for cx in x_lo..=x_hi {
                    inspect_cell(cx, qcz + ring, &mut best);
                }
            }
            // Left and right columns excluding corners already visited above.
            let inner_z_lo = if qcz >= ring { z_lo + 1 } else { z_lo };
            let inner_z_hi = if qcz + ring < grid.rows {
                z_hi.saturating_sub(1)
            } else {
                z_hi
            };
            if inner_z_lo <= inner_z_hi {
                if qcx >= ring {
                    for cz in inner_z_lo..=inner_z_hi {
                        inspect_cell(qcx - ring, cz, &mut best);
                    }
                }
                if qcx + ring < grid.cols {
                    for cz in inner_z_lo..=inner_z_hi {
                        inspect_cell(qcx + ring, cz, &mut best);
                    }
                }
            }
        }

        best.map(|(id, pt, _)| (id, pt))
    }

    /// Fallback off-mesh link indexing into reusable `scratch` (only executed if a caller directly
    /// mutated `pub off_mesh_links` without calling [`Self::rebuild_off_mesh_index`]).
    fn index_off_mesh_links_into_scratch(&self, scratch: &mut NavPathScratch) -> f32 {
        let n = self.polys.len();
        scratch.link_heads.clear();
        scratch.link_heads.resize(n, 0);
        scratch.link_ends.clear();
        scratch.link_ends.resize(n, 0);
        let mut h_scale = 1.0_f32;
        for link in &self.off_mesh_links {
            h_scale = h_scale.min(link.cost_multiplier.clamp(0.1, 1.0));
            if (link.from_poly as usize) < n {
                scratch.link_ends[link.from_poly as usize] += 1;
            }
            if link.bidirectional && (link.to_poly as usize) < n && link.to_poly != link.from_poly {
                scratch.link_ends[link.to_poly as usize] += 1;
            }
        }
        let mut sum = 0u32;
        for i in 0..n {
            let count = scratch.link_ends[i];
            scratch.link_heads[i] = sum;
            sum += count;
            scratch.link_ends[i] = sum;
        }
        scratch.link_ids.clear();
        scratch.link_ids.resize(sum as usize, 0);
        scratch.link_forward.clear();
        scratch.link_forward.resize(sum as usize, 0);
        scratch.link_cursor.clear();
        scratch.link_cursor.extend_from_slice(&scratch.link_heads);
        for (link_idx, link) in self.off_mesh_links.iter().enumerate() {
            if (link.from_poly as usize) < n {
                let slot = scratch.link_cursor[link.from_poly as usize] as usize;
                scratch.link_cursor[link.from_poly as usize] += 1;
                scratch.link_ids[slot] = link_idx as u32;
                scratch.link_forward[slot] = 1;
            }
            if link.bidirectional && (link.to_poly as usize) < n && link.to_poly != link.from_poly {
                let slot = scratch.link_cursor[link.to_poly as usize] as usize;
                scratch.link_cursor[link.to_poly as usize] += 1;
                scratch.link_ids[slot] = link_idx as u32;
                scratch.link_forward[slot] = 0;
            }
        }
        h_scale
    }

    /// Solves a batch of `(start, goal)` pathfinding queries in parallel across `pool`, reusing
    /// one [`NavPathScratch`] per worker chunk and returning paths in canonical input order (`DET-004`).
    #[must_use]
    pub fn find_paths_parallel(
        &self,
        pool: &monorok_core::JobPool,
        queries: &[(Vec3, Vec3)],
    ) -> Vec<Option<NavPath>> {
        if queries.is_empty() {
            return Vec::new();
        }
        let chunk_size = (queries.len() / (pool.worker_count() * 2)).clamp(1, 32);
        let chunks: Vec<&[(Vec3, Vec3)]> = queries.chunks(chunk_size).collect();
        let chunk_results = pool.parallel_map_deterministic(&chunks, 1, |_ci, chunk| {
            let mut scratch = NavPathScratch::default();
            let mut out_chunk = Vec::with_capacity(chunk.len());
            for &(start, goal) in *chunk {
                let mut path = NavPath::default();
                if self.find_path_into(start, goal, &mut scratch, &mut path) {
                    out_chunk.push(Some(path));
                } else {
                    out_chunk.push(None);
                }
            }
            out_chunk
        });
        let mut results = Vec::with_capacity(queries.len());
        for chunk in chunk_results {
            results.extend(chunk);
        }
        results
    }

    /// Computes a deterministic shortest path from `start` to `goal` using A* over polygons/links
    /// followed by Simple Stupid Funnel (`SSFA`) string-pulling.
    #[must_use]
    pub fn find_path(&self, start: Vec3, goal: Vec3) -> Option<NavPath> {
        let mut scratch = NavPathScratch::default();
        let mut out = NavPath::default();
        if self.find_path_into(start, goal, &mut scratch, &mut out) {
            Some(out)
        } else {
            None
        }
    }

    /// Zero-steady-state-allocation pathfinding solver (`GEN-008`, `AI-001`) writing directly into
    /// reusable `scratch` and `out_path` buffers using generation-stamped `O(visited)` A* state.
    #[allow(clippy::too_many_lines)]
    pub fn find_path_into(
        &self,
        start: Vec3,
        goal: Vec3,
        scratch: &mut NavPathScratch,
        out_path: &mut NavPath,
    ) -> bool {
        out_path.poly_corridor.clear();
        out_path.waypoints.clear();
        out_path.total_cost = 0.0;

        let Some((start_poly, start_clamped)) = self.find_nearest_poly(start) else {
            return false;
        };
        let Some((goal_poly, goal_clamped)) = self.find_nearest_poly(goal) else {
            return false;
        };
        if start_poly == goal_poly {
            out_path.poly_corridor.push(start_poly);
            out_path.waypoints.push(NavWaypoint {
                position: start_clamped,
                off_mesh_link_id: None,
            });
            out_path.waypoints.push(NavWaypoint {
                position: goal_clamped,
                off_mesh_link_id: None,
            });
            out_path.total_cost = (goal_clamped - start_clamped).length();
            return true;
        }

        let n = self.polys.len();
        let use_preindexed =
            self.indexed_poly_count == n && self.indexed_link_count == self.off_mesh_links.len();
        let h_scale = if use_preindexed {
            self.min_link_cost_scale
        } else {
            self.index_off_mesh_links_into_scratch(scratch)
        };
        if scratch.g_scores.len() < n {
            scratch.g_scores.resize(n, f32::INFINITY);
            scratch.came_from.resize(n, None);
            scratch.seen_gen.resize(n, 0);
            scratch.closed_gen.resize(n, 0);
        }
        scratch.cur_gen = scratch.cur_gen.wrapping_add(1);
        if scratch.cur_gen == 0 {
            scratch.seen_gen.fill(0);
            scratch.closed_gen.fill(0);
            scratch.cur_gen = 1;
        }
        let qgen = scratch.cur_gen;

        let (link_heads, link_ends, link_ids, link_forward): (&[u32], &[u32], &[u32], &[u8]) =
            if use_preindexed {
                (
                    &self.link_heads,
                    &self.link_ends,
                    &self.link_ids,
                    &self.link_forward,
                )
            } else {
                (
                    &scratch.link_heads,
                    &scratch.link_ends,
                    &scratch.link_ids,
                    &scratch.link_forward,
                )
            };

        scratch.open.clear();
        let s_idx = start_poly as usize;
        scratch.seen_gen[s_idx] = qgen;
        scratch.g_scores[s_idx] = 0.0;
        scratch.came_from[s_idx] = None;
        let h0 = (goal_clamped - self.polys[s_idx].center).length() * h_scale;
        scratch.open.push(AStarNode {
            poly_id: start_poly,
            f_score_bits: h0.to_bits(),
            g_score: 0.0,
        });

        let mut reached = false;
        while let Some(curr) = scratch.open.pop() {
            let u = curr.poly_id as usize;
            if scratch.closed_gen[u] == qgen {
                continue;
            }
            scratch.closed_gen[u] = qgen;
            if curr.poly_id == goal_poly {
                reached = true;
                break;
            }

            let u_poly = &self.polys[u];
            let u_cost = if u_poly.area_cost.is_finite() {
                u_poly.area_cost.max(1.0)
            } else {
                1.0
            };
            for (edge_idx, maybe_nb) in u_poly.neighbors.iter().enumerate() {
                let Some(nb_id) = *maybe_nb else {
                    continue;
                };
                let v = nb_id as usize;
                if scratch.closed_gen[v] == qgen || self.polys[v].carved_disabled {
                    continue;
                }
                let step_dist = (self.polys[v].center - u_poly.center).length();
                let v_cost = if self.polys[v].area_cost.is_finite() {
                    self.polys[v].area_cost.max(1.0)
                } else {
                    1.0
                };
                let cost_scale = f32::midpoint(u_cost, v_cost);
                let tentative_g = curr.g_score + step_dist * cost_scale;
                let prev_g = if scratch.seen_gen[v] == qgen {
                    scratch.g_scores[v]
                } else {
                    f32::INFINITY
                };
                if tentative_g < prev_g {
                    scratch.seen_gen[v] = qgen;
                    scratch.g_scores[v] = tentative_g;
                    scratch.came_from[v] = Some((curr.poly_id, StepEdge::Portal { edge_idx }));
                    let f = tentative_g + (goal_clamped - self.polys[v].center).length() * h_scale;
                    scratch.open.push(AStarNode {
                        poly_id: nb_id,
                        f_score_bits: f.to_bits(),
                        g_score: tentative_g,
                    });
                }
            }

            let link_lo = link_heads[u] as usize;
            let link_hi = link_ends[u] as usize;
            for slot in link_lo..link_hi {
                let link_idx = link_ids[slot] as usize;
                let forward = link_forward[slot] != 0;
                let link = &self.off_mesh_links[link_idx];
                let nb_id = if forward {
                    link.to_poly
                } else {
                    link.from_poly
                };
                let v = nb_id as usize;
                if scratch.closed_gen[v] == qgen || self.polys[v].carved_disabled {
                    continue;
                }
                let link_len = (link.end_pos - link.start_pos).length().max(0.1);
                let tentative_g = curr.g_score + link_len * link.cost_multiplier.max(0.1);
                let prev_g = if scratch.seen_gen[v] == qgen {
                    scratch.g_scores[v]
                } else {
                    f32::INFINITY
                };
                if tentative_g < prev_g {
                    scratch.seen_gen[v] = qgen;
                    scratch.g_scores[v] = tentative_g;
                    scratch.came_from[v] =
                        Some((curr.poly_id, StepEdge::OffMesh { link_idx, forward }));
                    let f = tentative_g + (goal_clamped - self.polys[v].center).length() * h_scale;
                    scratch.open.push(AStarNode {
                        poly_id: nb_id,
                        f_score_bits: f.to_bits(),
                        g_score: tentative_g,
                    });
                }
            }
        }

        if !reached {
            return false;
        }

        out_path.total_cost = scratch.g_scores[goal_poly as usize];
        scratch.rev_steps.clear();
        let mut cursor = goal_poly;
        scratch.rev_steps.push((goal_poly, None));
        while scratch.seen_gen[cursor as usize] == qgen {
            let Some((prev_id, edge)) = scratch.came_from[cursor as usize] else {
                break;
            };
            if let Some(last) = scratch.rev_steps.last_mut() {
                last.1 = Some(edge);
            }
            scratch.rev_steps.push((prev_id, None));
            cursor = prev_id;
        }
        scratch.rev_steps.reverse();

        out_path.poly_corridor.reserve(scratch.rev_steps.len());
        for &(pid, _) in &scratch.rev_steps {
            out_path.poly_corridor.push(pid);
        }
        out_path.waypoints.push(NavWaypoint {
            position: start_clamped,
            off_mesh_link_id: None,
        });

        let mut seg_start_pos = start_clamped;
        scratch.seg_portals.clear();

        for window in scratch.rev_steps.windows(2) {
            let from_id = window[0].0;
            let (_, Some(step_edge)) = window[1] else {
                continue;
            };
            match step_edge {
                StepEdge::Portal { edge_idx } => {
                    let p_from = &self.polys[from_id as usize];
                    let p_to = &self.polys[window[1].0 as usize];
                    let va = p_from.vertices[edge_idx];
                    let vb = p_from.vertices[(edge_idx + 1) % 3];
                    let (left, right) =
                        orient_portal_left_right(p_from.center, p_to.center, va, vb);
                    scratch.seg_portals.push((left, right));
                }
                StepEdge::OffMesh { link_idx, forward } => {
                    let om = &self.off_mesh_links[link_idx];
                    let (enter_pos, exit_pos) = if forward {
                        (om.start_pos, om.end_pos)
                    } else {
                        (om.end_pos, om.start_pos)
                    };
                    string_pull_funnel_into(
                        seg_start_pos,
                        enter_pos,
                        &scratch.seg_portals,
                        &mut scratch.funnel_portals,
                        &mut scratch.funnel_pts,
                    );
                    for &pt in scratch.funnel_pts.iter().skip(1) {
                        out_path.waypoints.push(NavWaypoint {
                            position: pt,
                            off_mesh_link_id: None,
                        });
                    }
                    out_path.waypoints.push(NavWaypoint {
                        position: exit_pos,
                        off_mesh_link_id: Some(om.id),
                    });
                    seg_start_pos = exit_pos;
                    scratch.seg_portals.clear();
                }
            }
        }

        string_pull_funnel_into(
            seg_start_pos,
            goal_clamped,
            &scratch.seg_portals,
            &mut scratch.funnel_portals,
            &mut scratch.funnel_pts,
        );
        for &pt in scratch.funnel_pts.iter().skip(1) {
            out_path.waypoints.push(NavWaypoint {
                position: pt,
                off_mesh_link_id: None,
            });
        }

        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_poly_keeps_the_earliest_polygon_when_distances_tie() {
        let tri = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        ];
        let mesh = NavMesh::build_from_triangles(&[tri, tri], &NavMeshBuildConfig::default());
        let (id, _) = mesh
            .find_nearest_poly(Vec3::new(0.2, 3.0, 0.2))
            .expect("walkable triangle");
        assert_eq!(id, 0);
    }

    #[test]
    fn off_mesh_index_matches_a_direct_link_walk() {
        let tris = [
            [
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(2.0, 0.0, 0.0),
                Vec3::new(0.0, 0.0, 2.0),
            ],
            [
                Vec3::new(6.0, 0.0, 0.0),
                Vec3::new(8.0, 0.0, 0.0),
                Vec3::new(6.0, 0.0, 2.0),
            ],
        ];
        let mut mesh = NavMesh::build_from_triangles(&tris, &NavMeshBuildConfig::default());
        let link = mesh
            .add_off_mesh_link(
                Vec3::new(0.5, 0.0, 0.5),
                Vec3::new(6.5, 0.0, 0.5),
                false,
                1.0,
            )
            .expect("link");
        let path = mesh
            .find_path(Vec3::new(0.4, 0.0, 0.4), Vec3::new(7.0, 0.0, 0.4))
            .expect("path");
        assert!(path
            .waypoints
            .iter()
            .any(|w| w.off_mesh_link_id == Some(link)));
        assert!(path.total_cost > 0.0);
    }

    #[test]
    fn navmesh_guards_sub_unit_area_cost_for_admissible_astar() {
        let hf = HeightFieldCollider::new(5, 5, 2.0, &[0.0; 25]);
        let mut mesh = NavMesh::build_from_heightfield(&hf, &NavMeshBuildConfig::default());
        for poly in &mut mesh.polys {
            poly.area_cost = 0.25; // Would make unweighted Euclidean heuristic inadmissible if unguarded!
        }
        let start = Vec3::new(-3.5, 0.0, -3.5);
        let goal = Vec3::new(3.5, 0.0, 3.5);
        let path = mesh.find_path(start, goal).expect("path");
        let euclid = (goal - start).length();
        // Guarded `area_cost.max(1.0)` guarantees total_cost >= Euclidean distance between polygon centers.
        assert!(
            path.total_cost >= euclid * 0.8,
            "unexpected sub-unit cost {} for dist {euclid}",
            path.total_cost
        );
    }

    #[test]
    fn spatial_grid_nearest_poly_zero_alloc_path_and_parallel_batch_match_reference() {
        // 16x16 heightfield = 450 triangles (> 32 threshold, exercising uniform 2D spatial grid).
        let mut heights = vec![0.0_f32; 16 * 16];
        for rz in 0..16 {
            for cx in 0..16 {
                heights[rz * 16 + cx] = ((cx as f32) * 0.25).sin() * 0.35;
            }
        }
        let hf = HeightFieldCollider::new(16, 16, 1.5, &heights);
        let mut mesh = NavMesh::build_from_heightfield(&hf, &NavMeshBuildConfig::default());
        assert_eq!(mesh.polys.len(), 15 * 15 * 2);

        // Carve a central obstacle and add an off-mesh jump link.
        let carved = mesh.carve_aabb_obstacle(&Aabb {
            min: Vec3::new(-2.0, -2.0, -2.0),
            max: Vec3::new(2.0, 2.0, 2.0),
        });
        assert!(carved > 0);
        let _ = mesh.add_off_mesh_link(
            Vec3::new(-6.0, 0.0, 0.0),
            Vec3::new(6.0, 0.0, 0.0),
            true,
            0.5,
        );

        // Verify bit-exact parity between O(1) spatial grid and linear scan across interior,
        // carved-hole, boundary, and far-outside queries.
        let probe_points = [
            Vec3::new(0.0, 0.5, 0.0),
            Vec3::new(-10.5, 1.0, -10.5),
            Vec3::new(10.5, 1.0, 10.5),
            Vec3::new(-25.0, 3.0, 18.0),
            Vec3::new(4.2, -1.0, -3.7),
            Vec3::new(-1.1, 0.0, 0.8),
            Vec3::new(7.5, 0.2, -8.1),
        ];
        for pt in probe_points {
            assert_eq!(
                mesh.find_nearest_poly(pt),
                mesh.find_nearest_poly_linear(pt),
                "spatial grid disagreed with linear scan at {pt:?}"
            );
        }

        // Verify zero-alloc reuse of `NavPathScratch` + `NavPath` (scratch link vectors remain unused
        // because off-mesh links are pre-indexed on `NavMesh`!) and parallel batch parity.
        let queries: Vec<(Vec3, Vec3)> = (0..16)
            .map(|i| {
                let s = Vec3::new(-9.0 + (i as f32) * 0.4, 0.0, -9.0);
                let g = Vec3::new(9.0 - (i as f32) * 0.3, 0.0, 9.0);
                (s, g)
            })
            .collect();
        let mut scratch = NavPathScratch::default();
        let mut path_out = NavPath::default();
        let mut seq_results = Vec::with_capacity(queries.len());
        for &(s, g) in &queries {
            let ok = mesh.find_path_into(s, g, &mut scratch, &mut path_out);
            assert!(ok, "expected valid path from {s:?} to {g:?}");
            assert!(
                scratch.link_heads.is_empty(),
                "pre-indexed NavMesh should not rebuild off-mesh links in scratch"
            );
            seq_results.push(Some(path_out.clone()));
        }

        let pool = monorok_core::JobPool::new(4);
        let par_results = mesh.find_paths_parallel(&pool, &queries);
        assert_eq!(par_results, seq_results);
    }
}
