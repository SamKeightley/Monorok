//! 3D Walkable Navigation Mesh builder (`TriMesh` + `HeightField`), dynamic obstacle carving,
//! off-mesh links, and deterministic A* + Simple Stupid Funnel (`SSFA`) pathfinding.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use monorok_core::{Vec2, Vec3};
use monorok_physics::{closest_point_on_triangle, Aabb, HeightFieldCollider, TriMeshCollider};

/// Configuration parameters controlling walkable triangle extraction and portal linking.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NavMeshBuildConfig {
    /// Maximum walkable surface slope in degrees from `+Y` (`0..89`).
    pub max_slope_deg: f32,
    /// Maximum vertical step difference allowed across shared XZ portal edges (`metres`).
    pub max_step_height: f32,
    /// Horizontal XZ distance tolerance when welding shared portal endpoints (`metres`).
    pub vertex_weld_eps: f32,
}

impl Default for NavMeshBuildConfig {
    fn default() -> Self {
        Self {
            max_slope_deg: 46.0,
            max_step_height: 0.45,
            vertex_weld_eps: 0.05,
        }
    }
}

/// Walkable convex triangle polygon inside a [`NavMesh`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NavPoly {
    pub id: u32,
    pub vertices: [Vec3; 3],
    pub neighbors: [Option<u32>; 3],
    pub center: Vec3,
    pub normal: Vec3,
    pub area_cost: f32,
    pub carved_disabled: bool,
}

impl NavPoly {
    #[must_use]
    pub fn aabb(&self) -> Aabb {
        let [a, b, c] = self.vertices;
        Aabb {
            min: a.min(b).min(c),
            max: a.max(b).max(c),
        }
    }
}

/// Cap on doorway apertures returned by [`NavMesh::extract_acoustic_portals`].
pub const MAX_NAV_ACOUSTIC_APERTURES: usize = 64;

/// Doorway or corridor-corner aperture extracted from a [`NavMesh`].
///
/// Plain geometry (id, position, half-width) the caller can copy into its own acoustic graph.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NavAcousticAperture {
    pub id: u16,
    pub position: Vec3,
    /// Half-width (`m`) of the opening.
    pub half_width: f32,
}

impl NavAcousticAperture {
    #[must_use]
    pub const fn new(id: u16, position: Vec3, half_width: f32) -> Self {
        Self {
            id,
            position,
            half_width,
        }
    }
}

/// Explicit jump, drop, ladder, or portal traversal link connecting two [`NavPoly`] regions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OffMeshLink {
    pub id: u32,
    pub from_poly: u32,
    pub to_poly: u32,
    pub start_pos: Vec3,
    pub end_pos: Vec3,
    pub bidirectional: bool,
    pub cost_multiplier: f32,
}

/// Single smoothed 3D waypoint along a string-pulled [`NavPath`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NavWaypoint {
    pub position: Vec3,
    /// Populated when reaching this waypoint traverses an [`OffMeshLink`].
    pub off_mesh_link_id: Option<u32>,
}

/// Complete pathfinding result containing visited polygons, smoothed waypoints, and total cost.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct NavPath {
    pub poly_corridor: Vec<u32>,
    pub waypoints: Vec<NavWaypoint>,
    pub total_cost: f32,
}

/// Reusable zero-steady-state-allocation A* + SSFA funnel scratchpad (`GEN-008`, `AI-001`).
#[derive(Clone, Debug, Default)]
pub struct NavPathScratch {
    g_scores: Vec<f32>,
    came_from: Vec<Option<(u32, StepEdge)>>,
    seen_gen: Vec<u32>,
    closed_gen: Vec<u32>,
    cur_gen: u32,
    open: BinaryHeap<AStarNode>,
    rev_steps: Vec<(u32, Option<StepEdge>)>,
    seg_portals: Vec<(Vec3, Vec3)>,
    funnel_portals: Vec<(Vec3, Vec3)>,
    funnel_pts: Vec<Vec3>,
    /// Prefix-sum heads of off-mesh links keyed by source polygon. Rebuilt per query.
    link_heads: Vec<u32>,
    /// Exclusive end offsets paired with [`Self::link_heads`].
    link_ends: Vec<u32>,
    link_ids: Vec<u32>,
    /// `1` when the link is traversed from `from_poly` toward `to_poly`.
    link_forward: Vec<u8>,
}

#[derive(Clone, Copy, Debug)]
struct AStarNode {
    poly_id: u32,
    f_score_bits: u32,
    g_score: f32,
}

impl PartialEq for AStarNode {
    fn eq(&self, other: &Self) -> bool {
        self.poly_id == other.poly_id && self.f_score_bits == other.f_score_bits
    }
}

impl Eq for AStarNode {}

impl Ord for AStarNode {
    fn cmp(&self, other: &Self) -> Ordering {
        let fa = f32::from_bits(self.f_score_bits);
        let fb = f32::from_bits(other.f_score_bits);
        fb.total_cmp(&fa)
            .then_with(|| other.poly_id.cmp(&self.poly_id))
    }
}

impl PartialOrd for AStarNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Clone, Copy, Debug)]
enum StepEdge {
    Portal { edge_idx: usize },
    OffMesh { link_idx: usize, forward: bool },
}

fn triangle_aabb_min_dist_sq(query: Vec3, a: Vec3, b: Vec3, c: Vec3) -> f32 {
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

/// Deterministic 3D navigation mesh supporting `TriMesh`/`HeightField` generation, dynamic
/// obstacle carving, off-mesh links, and A* + funnel string-pulling.
#[derive(Clone, Debug, Default)]
pub struct NavMesh {
    pub polys: Vec<NavPoly>,
    pub off_mesh_links: Vec<OffMeshLink>,
}

impl NavMesh {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            polys: Vec::new(),
            off_mesh_links: Vec::new(),
        }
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
        Self {
            polys,
            off_mesh_links: Vec::new(),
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

    /// Finds the closest non-carved [`NavPoly`] and clamped surface point to `query`.
    #[must_use]
    pub fn find_nearest_poly(&self, query: Vec3) -> Option<(u32, Vec3)> {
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

    /// Groups off-mesh links by source polygon in ascending link index so A* does not scan every link.
    fn index_off_mesh_links(&self, scratch: &mut NavPathScratch) {
        let n = self.polys.len();
        scratch.link_heads.clear();
        scratch.link_heads.resize(n, 0);
        scratch.link_ends.clear();
        scratch.link_ends.resize(n, 0);
        for link in &self.off_mesh_links {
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
        let mut cursor = scratch.link_heads.clone();
        for (link_idx, link) in self.off_mesh_links.iter().enumerate() {
            if (link.from_poly as usize) < n {
                let slot = cursor[link.from_poly as usize] as usize;
                cursor[link.from_poly as usize] += 1;
                scratch.link_ids[slot] = link_idx as u32;
                scratch.link_forward[slot] = 1;
            }
            if link.bidirectional && (link.to_poly as usize) < n && link.to_poly != link.from_poly {
                let slot = cursor[link.to_poly as usize] as usize;
                cursor[link.to_poly as usize] += 1;
                scratch.link_ids[slot] = link_idx as u32;
                scratch.link_forward[slot] = 0;
            }
        }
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
        self.index_off_mesh_links(scratch);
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

        // Scale A* heuristic by minimum off-mesh link cost multiplier (<= 1.0) while guarding
        // polygon `area_cost.max(1.0)` so `h(v)` remains strictly admissible.
        let h_scale = self
            .off_mesh_links
            .iter()
            .fold(1.0_f32, |acc, l| acc.min(l.cost_multiplier.clamp(0.1, 1.0)));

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

            let link_lo = scratch.link_heads[u] as usize;
            let link_hi = scratch.link_ends[u] as usize;
            for slot in link_lo..link_hi {
                let link_idx = scratch.link_ids[slot] as usize;
                let forward = scratch.link_forward[slot] != 0;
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

fn link_portal_neighbors(polys: &mut [NavPoly], weld_eps: f32, max_step_h: f32) {
    let eps2 = weld_eps * weld_eps;
    let count = polys.len();
    for i in 0..count {
        for ei in 0..3 {
            if polys[i].neighbors[ei].is_some() {
                continue;
            }
            let a0 = polys[i].vertices[ei];
            let a1 = polys[i].vertices[(ei + 1) % 3];
            for j in (i + 1)..count {
                for ej in 0..3 {
                    if polys[j].neighbors[ej].is_some() {
                        continue;
                    }
                    let b0 = polys[j].vertices[ej];
                    let b1 = polys[j].vertices[(ej + 1) % 3];
                    if edges_match_with_step(a0, a1, b0, b1, eps2, max_step_h) {
                        polys[i].neighbors[ei] = Some(j as u32);
                        polys[j].neighbors[ej] = Some(i as u32);
                        break;
                    }
                }
                if polys[i].neighbors[ei].is_some() {
                    break;
                }
            }
        }
    }
}

fn edges_match_with_step(
    a0: Vec3,
    a1: Vec3,
    b0: Vec3,
    b1: Vec3,
    eps2: f32,
    max_step_h: f32,
) -> bool {
    let same_dir = xz_dist_sq(a0, b0) <= eps2
        && xz_dist_sq(a1, b1) <= eps2
        && (a0.y - b0.y).abs() <= max_step_h
        && (a1.y - b1.y).abs() <= max_step_h;
    let opp_dir = xz_dist_sq(a0, b1) <= eps2
        && xz_dist_sq(a1, b0) <= eps2
        && (a0.y - b1.y).abs() <= max_step_h
        && (a1.y - b0.y).abs() <= max_step_h;
    same_dir || opp_dir
}

#[inline]
fn xz_dist_sq(a: Vec3, b: Vec3) -> f32 {
    let dx = a.x - b.x;
    let dz = a.z - b.z;
    dx * dx + dz * dz
}

#[inline]
fn tri_area_2d(a: Vec3, b: Vec3, c: Vec3) -> f32 {
    (b.x - a.x) * (c.z - a.z) - (c.x - a.x) * (b.z - a.z)
}

fn orient_portal_left_right(from_c: Vec3, to_c: Vec3, va: Vec3, vb: Vec3) -> (Vec3, Vec3) {
    let dir = Vec2::new(to_c.x - from_c.x, to_c.z - from_c.z);
    let rel_a = Vec2::new(va.x - from_c.x, va.z - from_c.z);
    let rel_b = Vec2::new(vb.x - from_c.x, vb.z - from_c.z);
    // Cross in XZ: `dir.x * rel.y - dir.y * rel.x` is negative on geometric left (`+X` right, `+Z` down)
    // when matching `tri_area_2d(from_c, left, right) >= 0.0`.
    let _ = (dir, rel_a, rel_b);
    if tri_area_2d(from_c, va, vb) >= 0.0 {
        (va, vb)
    } else {
        (vb, va)
    }
}

/// Simple Stupid Funnel Algorithm (`SSFA`, Mikko Mononen) computing the shortest taut 3D polyline
/// into pre-allocated scratch buffers (`0` heap allocations in steady state).
fn string_pull_funnel_into(
    start: Vec3,
    goal: Vec3,
    portals: &[(Vec3, Vec3)],
    all_portals: &mut Vec<(Vec3, Vec3)>,
    pts: &mut Vec<Vec3>,
) {
    all_portals.clear();
    all_portals.reserve(portals.len() + 2);
    all_portals.push((start, start));
    all_portals.extend_from_slice(portals);
    all_portals.push((goal, goal));

    pts.clear();
    pts.push(start);
    let mut portal_apex = start;
    let mut portal_left = start;
    let mut portal_right = start;
    let mut apex_index: usize;
    let mut left_index = 0usize;
    let mut right_index = 0usize;

    let mut i = 1usize;
    while i < all_portals.len() {
        let (left, right) = all_portals[i];

        if tri_area_2d(portal_apex, portal_right, right) <= 0.0 {
            if xz_dist_sq(portal_apex, portal_right) < 1e-10
                || tri_area_2d(portal_apex, portal_left, right) > 0.0
            {
                portal_right = right;
                right_index = i;
            } else {
                if xz_dist_sq(*pts.last().unwrap_or(&start), portal_left) > 1e-8 {
                    pts.push(portal_left);
                }
                portal_apex = portal_left;
                apex_index = left_index;
                portal_left = portal_apex;
                portal_right = portal_apex;
                left_index = apex_index;
                right_index = apex_index;
                i = apex_index + 1;
                continue;
            }
        }

        if tri_area_2d(portal_apex, portal_left, left) >= 0.0 {
            if xz_dist_sq(portal_apex, portal_left) < 1e-10
                || tri_area_2d(portal_apex, portal_right, left) < 0.0
            {
                portal_left = left;
                left_index = i;
            } else {
                if xz_dist_sq(*pts.last().unwrap_or(&start), portal_right) > 1e-8 {
                    pts.push(portal_right);
                }
                portal_apex = portal_right;
                apex_index = right_index;
                portal_left = portal_apex;
                portal_right = portal_apex;
                left_index = apex_index;
                right_index = apex_index;
                i = apex_index + 1;
                continue;
            }
        }

        i += 1;
    }

    if xz_dist_sq(*pts.last().unwrap_or(&start), goal) > 1e-8 {
        pts.push(goal);
    } else if let Some(last) = pts.last_mut() {
        *last = goal;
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
}
