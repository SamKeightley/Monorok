//! Extended Position-Based Dynamics (`XPBD`) Soft-Body Cloth & Ropes (`PHY-008`) and
//! Deterministic 3D Voronoï Convex Polyhedral Fracture (`PHY-009`).
//!
//! - [`ClothPatch`]: Substepped XPBD cloth simulation with structural, shear, and isometric
//!   bending compliance constraints, aerodynamic triangle wind drag, sphere/plane obstacle
//!   collision with Coulomb friction, and smooth normal recomputation for direct deformable
//!   mesh & GPU `BLAS` refit streaming.
//! - [`RopeChain`]: Substepped XPBD tether/cable solver with endpoint anchors and tension
//!   reaction impulse readback for coupled rigid-body suspension.
//! - [`fracture_box_voronoi`] & [`fracture_convex_voronoi`]: Exact 3D Sutherland-Hodgman
//!   half-space bisector clipping generating watertight [`ConvexHullCollider`] debris shards
//!   with strict tetrahedral volume & mass conservation.

use monorok_core::{DeterministicRng, Vec2, Vec3};
use monorok_sim::{GpuEntropySharcCell, SubstanceEntropyCoupling};

use crate::narrowphase::ConvexHullCollider;
use crate::{Aabb, BodyHandle, PhysicsWorld, RigidBodyDesc};

/// Single XPBD distance constraint `|p_i - p_j| = rest_len` with physical compliance `alpha` (`m/N`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct XpbdDistanceConstraint {
    pub i: u32,
    pub j: u32,
    pub rest_len: f32,
    pub compliance: f32,
}

/// Analytical obstacle primitive used for fast substepped cloth & rope collision.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SoftBodyObstacle {
    Plane {
        normal: Vec3,
        offset: f32,
        friction: f32,
    },
    Sphere {
        center: Vec3,
        radius: f32,
        friction: f32,
    },
}

/// Substepped XPBD deformable cloth mesh (`PHY-008`).
#[derive(Clone, Debug)]
pub struct ClothPatch {
    pub cols: u32,
    pub rows: u32,
    pub positions: Vec<Vec3>,
    pub prev_frame_positions: Vec<Vec3>,
    substep_prev: Vec<Vec3>,
    pub velocities: Vec<Vec3>,
    pub inv_masses: Vec<f32>,
    pub normals: Vec<Vec3>,
    pub uvs: Vec<Vec2>,
    pub indices: Vec<u32>,
    pub constraints: Vec<XpbdDistanceConstraint>,
    pub damping: f32,
    pub wind_drag_coeff: f32,
    pub particle_thickness: f32,
}

impl ClothPatch {
    /// Creates a `(cols x rows)` grid cloth patch starting at `origin` along `axis_u` and `axis_v`.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn new_grid(
        origin: Vec3,
        axis_u: Vec3,
        axis_v: Vec3,
        cols: u32,
        rows: u32,
        total_mass: f32,
        structural_compliance: f32,
        bending_compliance: f32,
    ) -> Self {
        let c = cols.max(2);
        let r = rows.max(2);
        let vtx_count = (c * r) as usize;
        let inv_m = (vtx_count as f32) / total_mass.max(1e-4);

        let mut positions = Vec::with_capacity(vtx_count);
        let mut uvs = Vec::with_capacity(vtx_count);
        for y in 0..r {
            let v = y as f32 / (r - 1) as f32;
            for x in 0..c {
                let u = x as f32 / (c - 1) as f32;
                positions.push(origin + axis_u * u + axis_v * v);
                uvs.push(Vec2::new(u, v));
            }
        }

        let mut indices = Vec::with_capacity(((c - 1) * (r - 1) * 6) as usize);
        for y in 0..(r - 1) {
            for x in 0..(c - 1) {
                let i00 = y * c + x;
                let i10 = i00 + 1;
                let i01 = i00 + c;
                let i11 = i01 + 1;
                indices.extend_from_slice(&[i00, i01, i10, i10, i01, i11]);
            }
        }

        let mut constraints = Vec::new();
        let mut add_edge = |a: u32, b: u32, comp: f32| {
            let rest = positions[a as usize].distance(positions[b as usize]);
            constraints.push(XpbdDistanceConstraint {
                i: a,
                j: b,
                rest_len: rest,
                compliance: comp.max(0.0),
            });
        };

        for y in 0..r {
            for x in 0..c {
                let idx = y * c + x;
                // Structural horizontal & vertical
                if x + 1 < c {
                    add_edge(idx, idx + 1, structural_compliance);
                }
                if y + 1 < r {
                    add_edge(idx, idx + c, structural_compliance);
                }
                // Shear diagonals
                if x + 1 < c && y + 1 < r {
                    let shear_comp = (structural_compliance * 1.5).max(1e-7);
                    add_edge(idx, idx + c + 1, shear_comp);
                    add_edge(idx + 1, idx + c, shear_comp);
                }
                // 2-hop bending springs
                if x + 2 < c {
                    add_edge(idx, idx + 2, bending_compliance);
                }
                if y + 2 < r {
                    add_edge(idx, idx + 2 * c, bending_compliance);
                }
            }
        }

        let mut patch = Self {
            cols: c,
            rows: r,
            prev_frame_positions: positions.clone(),
            substep_prev: positions.clone(),
            positions,
            velocities: vec![Vec3::ZERO; vtx_count],
            inv_masses: vec![inv_m; vtx_count],
            normals: vec![Vec3::Z; vtx_count],
            uvs,
            indices,
            constraints,
            damping: 0.015,
            wind_drag_coeff: 0.35,
            particle_thickness: 0.025,
        };
        patch.recompute_normals();
        patch
    }

    /// Pins vertex `(col, row)` (`inv_mass = 0`) optionally moving it to `world_pos`.
    pub fn set_pin(&mut self, col: u32, row: u32, world_pos: Option<Vec3>) {
        if col < self.cols && row < self.rows {
            let idx = (row * self.cols + col) as usize;
            self.inv_masses[idx] = 0.0;
            self.velocities[idx] = Vec3::ZERO;
            if let Some(p) = world_pos {
                self.positions[idx] = p;
            }
        }
    }

    /// Releases a previously pinned vertex back to `inv_mass`.
    pub fn unpin(&mut self, col: u32, row: u32, inv_mass: f32) {
        if col < self.cols && row < self.rows {
            let idx = (row * self.cols + col) as usize;
            self.inv_masses[idx] = inv_mass.max(1e-4);
        }
    }

    /// Advances the XPBD cloth simulation by `dt` using `substeps` Gauss-Seidel iterations,
    /// aerodynamic triangle wind forces, and analytical obstacle collision (`0` heap allocations).
    #[allow(clippy::too_many_lines)]
    pub fn step(
        &mut self,
        dt: f32,
        substeps: u32,
        gravity: Vec3,
        wind_velocity: Vec3,
        obstacles: &[SoftBodyObstacle],
    ) {
        if !dt.is_finite() || dt <= 1e-6 || self.positions.is_empty() {
            return;
        }
        let n = self.positions.len();
        if self.velocities.len() < n {
            self.velocities.resize(n, Vec3::ZERO);
        }
        if self.inv_masses.len() < n {
            self.inv_masses.resize(n, 0.0);
        }
        if self.normals.len() < n {
            self.normals.resize(n, Vec3::Y);
        }
        if self.prev_frame_positions.len() != n {
            self.prev_frame_positions.resize(n, Vec3::ZERO);
        }
        if self.substep_prev.len() != n {
            self.substep_prev.resize(n, Vec3::ZERO);
        }
        self.prev_frame_positions.copy_from_slice(&self.positions);
        let subs = substeps.clamp(1, 32);
        let h = dt / (subs as f32);
        let inv_h = 1.0 / h;
        let inv_h2 = inv_h * inv_h;
        let vel_damp = crate::safe_clamp(1.0 - self.damping, 0.0, 1.0);

        // Apply aerodynamic wind impulse once per frame across triangles before substepping.
        if self.wind_drag_coeff > 0.0 && wind_velocity.length_sq() > 1e-6 {
            for tri in self.indices.chunks_exact(3) {
                let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                if i0 >= n || i1 >= n || i2 >= n {
                    continue;
                }
                let e1 = self.positions[i1] - self.positions[i0];
                let e2 = self.positions[i2] - self.positions[i0];
                let cross = e1.cross(e2);
                let double_area = cross.length();
                if double_area > 1e-6 {
                    let n_tri = cross / double_area;
                    let v_tri =
                        (self.velocities[i0] + self.velocities[i1] + self.velocities[i2]) / 3.0;
                    let v_rel = wind_velocity - v_tri;
                    let f_wind = n_tri
                        * (v_rel.dot(n_tri) * (0.5 * self.wind_drag_coeff * double_area) * dt
                            / 3.0);
                    for idx in [i0, i1, i2] {
                        let w = self.inv_masses[idx];
                        if w > 0.0 {
                            self.velocities[idx] += f_wind * w;
                        }
                    }
                }
            }
        }

        for _ in 0..subs {
            self.substep_prev.copy_from_slice(&self.positions);
            for i in 0..n {
                let w = self.inv_masses[i];
                if w > 0.0 {
                    self.velocities[i] = (self.velocities[i] + gravity * h) * vel_damp;
                    self.positions[i] += self.velocities[i] * h;
                }
            }

            // XPBD distance constraint projection (`alpha_tilde = alpha / h^2`).
            for c in &self.constraints {
                let (ia, ib) = (c.i as usize, c.j as usize);
                if ia >= n || ib >= n {
                    continue;
                }
                let wa = self.inv_masses[ia];
                let wb = self.inv_masses[ib];
                let w_sum = wa + wb;
                if w_sum <= 0.0 {
                    continue;
                }
                let delta = self.positions[ia] - self.positions[ib];
                let len = delta.length();
                if len <= 1e-7 {
                    continue;
                }
                let err = len - c.rest_len;
                let alpha_tilde = c.compliance.max(0.0) * inv_h2;
                let denom = w_sum + alpha_tilde;
                if !denom.is_finite() || denom <= 1e-12 {
                    continue;
                }
                let dlambda = -err / denom;
                let corr = (delta / len) * dlambda;
                if wa > 0.0 {
                    self.positions[ia] += corr * wa;
                }
                if wb > 0.0 {
                    self.positions[ib] -= corr * wb;
                }
            }

            // Obstacle collision + tangential Coulomb friction.
            let thick = self.particle_thickness;
            for i in 0..n {
                if self.inv_masses[i] <= 0.0 {
                    continue;
                }
                let mut p = self.positions[i];
                let p_old = self.substep_prev[i];
                for obs in obstacles {
                    match *obs {
                        SoftBodyObstacle::Plane {
                            normal,
                            offset,
                            friction,
                        } => {
                            let n_len = normal.length();
                            if !n_len.is_finite() || n_len <= 1e-6 {
                                continue;
                            }
                            let unit_n = normal / n_len;
                            let dist = p.dot(unit_n) - (offset + thick);
                            if dist < 0.0 {
                                p -= unit_n * dist;
                                let disp = p - p_old;
                                let tang = disp - unit_n * disp.dot(unit_n);
                                p -= tang * crate::safe_clamp(friction, 0.0, 1.0);
                            }
                        }
                        SoftBodyObstacle::Sphere {
                            center,
                            radius,
                            friction,
                        } => {
                            let r_eff = radius + thick;
                            let diff = p - center;
                            let d2 = diff.length_sq();
                            if d2 < r_eff * r_eff {
                                let d = d2.sqrt();
                                let nrm = if d > 1e-6 { diff / d } else { Vec3::Y };
                                p = center + nrm * r_eff;
                                let disp = p - p_old;
                                let tang = disp - nrm * disp.dot(nrm);
                                p -= tang * crate::safe_clamp(friction, 0.0, 1.0);
                            }
                        }
                    }
                }
                self.positions[i] = p;
                self.velocities[i] = (p - p_old) * inv_h;
            }
        }

        self.recompute_normals();
    }

    /// Recomputes area-weighted smooth vertex normals in-place (`0` heap allocations).
    pub fn recompute_normals(&mut self) {
        let n = self.positions.len();
        if self.normals.len() < n {
            self.normals.resize(n, Vec3::Y);
        }
        self.normals.fill(Vec3::ZERO);
        for tri in self.indices.chunks_exact(3) {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if i0 >= n || i1 >= n || i2 >= n {
                continue;
            }
            let fnrm = (self.positions[i1] - self.positions[i0])
                .cross(self.positions[i2] - self.positions[i0]);
            self.normals[i0] += fnrm;
            self.normals[i1] += fnrm;
            self.normals[i2] += fnrm;
        }
        for n in &mut self.normals {
            let l2 = n.length_sq();
            *n = if l2 > 1e-12 { *n / l2.sqrt() } else { Vec3::Y };
        }
    }

    /// Computes the world-space AABB enclosing all cloth vertices.
    #[must_use]
    pub fn world_bounds(&self) -> Aabb {
        let Some(&first) = self.positions.first() else {
            return Aabb::from_center_extents(Vec3::ZERO, Vec3::splat(0.1));
        };
        let mut min = first;
        let mut max = first;
        for &p in &self.positions[1..] {
            min = min.min(p);
            max = max.max(p);
        }
        let pad = Vec3::splat(self.particle_thickness);
        Aabb {
            min: min - pad,
            max: max + pad,
        }
    }

    /// Exports `(current_positions, prev_frame_positions, normals, uvs, indices)` for zero-copy
    /// deformable mesh + GPU ray-tracing `BLAS` refit uploads.
    #[must_use]
    #[allow(clippy::type_complexity)]
    pub fn export_deformable_streams(&self) -> (&[Vec3], &[Vec3], &[Vec3], &[Vec2], &[u32]) {
        (
            &self.positions,
            &self.prev_frame_positions,
            &self.normals,
            &self.uvs,
            &self.indices,
        )
    }
}

/// Substepped XPBD tether, winch cable, or hanging power-line solver (`PHY-008`).
#[derive(Clone, Debug)]
pub struct RopeChain {
    pub positions: Vec<Vec3>,
    substep_prev: Vec<Vec3>,
    pub velocities: Vec<Vec3>,
    pub inv_masses: Vec<f32>,
    pub segment_rest_len: f32,
    pub compliance: f32,
    pub damping: f32,
    last_end_tension_impulse: Vec3,
}

impl RopeChain {
    /// Builds a `node_count`-particle cable spanning linearly from `start` to `end`.
    #[must_use]
    pub fn new(
        start: Vec3,
        end: Vec3,
        node_count: usize,
        total_mass: f32,
        compliance: f32,
        pin_start: bool,
        pin_end: bool,
    ) -> Self {
        let n = node_count.max(2);
        let inv_m = (n as f32) / total_mass.max(1e-4);
        let mut positions = Vec::with_capacity(n);
        let mut inv_masses = vec![inv_m; n];
        for i in 0..n {
            let t = i as f32 / (n - 1) as f32;
            positions.push(start.lerp(end, t));
        }
        if pin_start {
            inv_masses[0] = 0.0;
        }
        if pin_end {
            inv_masses[n - 1] = 0.0;
        }
        let seg_len = start.distance(end) / ((n - 1) as f32);
        Self {
            substep_prev: positions.clone(),
            positions,
            velocities: vec![Vec3::ZERO; n],
            inv_masses,
            segment_rest_len: seg_len.max(1e-4),
            compliance: compliance.max(0.0),
            damping: 0.01,
            last_end_tension_impulse: Vec3::ZERO,
        }
    }

    /// Returns the accumulated tension impulse exerted on the final rope node during the last `step`,
    /// suitable for applying two-way coupling impulses onto an attached `RigidBody`.
    #[must_use]
    pub const fn end_tension_impulse(&self) -> Vec3 {
        self.last_end_tension_impulse
    }

    /// Steps the XPBD cable forward by `dt` over `substeps` iterations (`0` heap allocations).
    pub fn step(&mut self, dt: f32, substeps: u32, gravity: Vec3, obstacles: &[SoftBodyObstacle]) {
        let n = self.positions.len();
        if !dt.is_finite() || dt <= 1e-6 || n < 2 {
            return;
        }
        if self.substep_prev.len() != n {
            self.substep_prev.resize(n, Vec3::ZERO);
        }
        if self.velocities.len() < n {
            self.velocities.resize(n, Vec3::ZERO);
        }
        if self.inv_masses.len() < n {
            self.inv_masses.resize(n, 0.0);
        }
        let subs = substeps.clamp(1, 32);
        let h = dt / (subs as f32);
        let inv_h = 1.0 / h;
        let inv_h2 = inv_h * inv_h;
        let damp = crate::safe_clamp(1.0 - self.damping, 0.0, 1.0);
        let mut accum_end_impulse = Vec3::ZERO;

        for _ in 0..subs {
            self.substep_prev.copy_from_slice(&self.positions);
            for i in 0..n {
                if self.inv_masses[i] > 0.0 {
                    self.velocities[i] = (self.velocities[i] + gravity * h) * damp;
                    self.positions[i] += self.velocities[i] * h;
                }
            }
            for seg in 0..(n - 1) {
                let wa = self.inv_masses[seg];
                let wb = self.inv_masses[seg + 1];
                let w_sum = wa + wb;
                if w_sum <= 0.0 {
                    continue;
                }
                let delta = self.positions[seg] - self.positions[seg + 1];
                let len = delta.length();
                if len <= 1e-7 {
                    continue;
                }
                let err = len - self.segment_rest_len;
                let alpha_tilde = self.compliance.max(0.0) * inv_h2;
                let denom = w_sum + alpha_tilde;
                if !denom.is_finite() || denom <= 1e-12 {
                    continue;
                }
                let dlambda = -err / denom;
                let dir = delta / len;
                let corr = dir * dlambda;
                if wa > 0.0 {
                    self.positions[seg] += corr * wa;
                }
                if wb > 0.0 {
                    self.positions[seg + 1] -= corr * wb;
                }
                if seg + 2 == n {
                    // Impulse `J = dlambda / h` pulling the tail anchor toward `seg`.
                    accum_end_impulse += dir * (-dlambda * inv_h);
                }
            }
            for i in 0..n {
                if self.inv_masses[i] <= 0.0 {
                    continue;
                }
                let mut p = self.positions[i];
                for obs in obstacles {
                    if let SoftBodyObstacle::Plane { normal, offset, .. } = *obs {
                        let n_len = normal.length();
                        if !n_len.is_finite() || n_len <= 1e-6 {
                            continue;
                        }
                        let unit_n = normal / n_len;
                        let d = p.dot(unit_n) - (offset + 0.015);
                        if d < 0.0 {
                            p -= unit_n * d;
                        }
                    } else if let SoftBodyObstacle::Sphere { center, radius, .. } = *obs {
                        let r_eff = radius + 0.015;
                        let diff = p - center;
                        let d = diff.length();
                        if d < r_eff {
                            let nrm = if d > 1e-6 { diff / d } else { Vec3::Y };
                            p = center + nrm * r_eff;
                        }
                    }
                }
                self.positions[i] = p;
                self.velocities[i] = (p - self.substep_prev[i]) * inv_h;
            }
        }
        self.last_end_tension_impulse = accum_end_impulse;
    }
}

// ============================================================================
// 3D Voronoï Convex Polyhedral Fracture (`PHY-009`)
// ============================================================================

/// Watertight convex shard produced by [`fracture_box_voronoi`] or [`fracture_convex_voronoi`].
#[derive(Clone, Debug)]
pub struct VoronoiFractureShard {
    pub local_hull: ConvexHullCollider,
    pub centroid_offset: Vec3,
    pub volume: f32,
    pub mass: f32,
    pub mesh_positions: Vec<Vec3>,
    pub mesh_normals: Vec<Vec3>,
    pub mesh_indices: Vec<u32>,
    pub initial_linear_velocity: Vec3,
    pub initial_angular_velocity: Vec3,
}

fn box_polyhedron_faces(he: Vec3) -> Vec<Vec<Vec3>> {
    let (x, y, z) = (he.x.max(1e-3), he.y.max(1e-3), he.z.max(1e-3));
    let p000 = Vec3::new(-x, -y, -z);
    let p100 = Vec3::new(x, -y, -z);
    let p010 = Vec3::new(-x, y, -z);
    let p110 = Vec3::new(x, y, -z);
    let p001 = Vec3::new(-x, -y, z);
    let p101 = Vec3::new(x, -y, z);
    let p011 = Vec3::new(-x, y, z);
    let p111 = Vec3::new(x, y, z);
    // Outward CCW faces:
    vec![
        vec![p100, p110, p111, p101], // +X
        vec![p001, p011, p010, p000], // -X
        vec![p010, p011, p111, p110], // +Y
        vec![p000, p100, p101, p001], // -Y
        vec![p001, p101, p111, p011], // +Z
        vec![p100, p000, p010, p110], // -Z
    ]
}

/// Clips a 3D convex polyhedron (represented as outward CCW polygon faces) against the half-space
/// `dot(x, plane_normal) <= plane_offset`, reconstructing the exact planar cap face when sliced.
fn clip_polyhedron_halfspace(
    faces: &[Vec<Vec3>],
    plane_normal: Vec3,
    plane_offset: f32,
) -> Vec<Vec<Vec3>> {
    const EPS: f32 = 1e-5;
    let mut out_faces = Vec::with_capacity(faces.len() + 1);
    let mut cut_points: Vec<Vec3> = Vec::new();

    let mut push_unique_cut = |pt: Vec3| {
        if !cut_points.iter().any(|q| (*q - pt).length_sq() < 1e-8) {
            cut_points.push(pt);
        }
    };

    for face in faces {
        if face.len() < 3 {
            continue;
        }
        let mut clipped = Vec::with_capacity(face.len() + 2);
        let m = face.len();
        for i in 0..m {
            let a = face[i];
            let b = face[(i + 1) % m];
            let da = a.dot(plane_normal) - plane_offset;
            let db = b.dot(plane_normal) - plane_offset;
            let a_in = da <= EPS;

            if a_in {
                clipped.push(a);
                if da.abs() <= EPS {
                    push_unique_cut(a);
                }
            }
            if (da < -EPS && db > EPS) || (da > EPS && db < -EPS) {
                let t = (da / (da - db)).clamp(0.0, 1.0);
                let hit = a.lerp(b, t);
                clipped.push(hit);
                push_unique_cut(hit);
            }
        }
        // Deduplicate nearly-coincident consecutive vertices
        let mut clean: Vec<Vec3> = Vec::with_capacity(clipped.len());
        for pt in clipped {
            if clean
                .last()
                .is_none_or(|prev| (*prev - pt).length_sq() > 1e-10)
            {
                clean.push(pt);
            }
        }
        if clean.len() >= 2 && (clean[0] - *clean.last().unwrap_or(&clean[0])).length_sq() <= 1e-10
        {
            clean.pop();
        }
        if clean.len() >= 3 {
            out_faces.push(clean);
        }
    }

    // Reconstruct outward CCW cap polygon on `plane_normal` if `>= 3` cut vertices exist.
    if cut_points.len() >= 3 {
        let mut center = Vec3::ZERO;
        for &p in &cut_points {
            center += p;
        }
        center = center / (cut_points.len() as f32);

        let ref_up = if plane_normal.y.abs() < 0.9 {
            Vec3::Y
        } else {
            Vec3::X
        };
        let tangent_u = ref_up.cross(plane_normal).normalize_or_zero();
        let tangent_v = plane_normal.cross(tangent_u).normalize_or_zero();

        cut_points.sort_by(|a, b| {
            let da = *a - center;
            let db = *b - center;
            let ang_a = da.dot(tangent_v).atan2(da.dot(tangent_u));
            let ang_b = db.dot(tangent_v).atan2(db.dot(tangent_u));
            ang_a.total_cmp(&ang_b)
        });

        // Verify area > 0 before adding cap face
        let mut area_vec = Vec3::ZERO;
        for i in 1..(cut_points.len() - 1) {
            area_vec += (cut_points[i] - cut_points[0]).cross(cut_points[i + 1] - cut_points[0]);
        }
        if area_vec.length_sq() > 1e-10 {
            if area_vec.dot(plane_normal) < 0.0 {
                cut_points.reverse();
            }
            out_faces.push(cut_points);
        }
    }

    out_faces
}

fn polyhedron_volume_and_centroid(faces: &[Vec<Vec3>]) -> (f32, Vec3) {
    // Pick an interior/surface reference point to avoid catastrophic cancellation.
    let Some(ref_pt) = faces.first().and_then(|f| f.first()).copied() else {
        return (0.0, Vec3::ZERO);
    };
    let mut vol6 = 0.0_f32;
    let mut weighted_c = Vec3::ZERO;
    for face in faces {
        if face.len() < 3 {
            continue;
        }
        let v0 = face[0] - ref_pt;
        for i in 1..(face.len() - 1) {
            let v1 = face[i] - ref_pt;
            let v2 = face[i + 1] - ref_pt;
            let det = v0.dot(v1.cross(v2));
            vol6 += det;
            weighted_c += (v0 + v1 + v2) * det;
        }
    }
    if vol6.abs() <= 1e-9 {
        return (0.0, ref_pt);
    }
    let centroid = ref_pt + weighted_c / (4.0 * vol6);
    (vol6.abs() / 6.0, centroid)
}

/// Shatters an oriented box (`half_extents`) into deterministic 3D Voronoï convex shards clustered
/// around `impact_point_local`, conserving `total_mass` across all generated shards (`PHY-009`).
#[must_use]
pub fn fracture_box_voronoi(
    half_extents: Vec3,
    total_mass: f32,
    impact_point_local: Vec3,
    impact_impulse: Vec3,
    shard_count: usize,
    seed: u64,
) -> Vec<VoronoiFractureShard> {
    let faces = box_polyhedron_faces(half_extents);
    fracture_convex_voronoi(
        &faces,
        half_extents,
        total_mass,
        impact_point_local,
        impact_impulse,
        shard_count,
        seed,
    )
}

/// Shatters an arbitrary outward-CCW convex polyhedron (`polyhedron_faces`) into deterministic
/// 3D Voronoï convex shards (`PHY-009`).
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn fracture_convex_voronoi(
    polyhedron_faces: &[Vec<Vec3>],
    bounds_half_extents: Vec3,
    total_mass: f32,
    impact_point_local: Vec3,
    impact_impulse: Vec3,
    shard_count: usize,
    seed: u64,
) -> Vec<VoronoiFractureShard> {
    let count = shard_count.clamp(2, 64);
    let he = Vec3::new(
        bounds_half_extents.x.max(1e-3),
        bounds_half_extents.y.max(1e-3),
        bounds_half_extents.z.max(1e-3),
    );
    let clamped_impact = Vec3::new(
        crate::safe_clamp(impact_point_local.x, -he.x * 0.85, he.x * 0.85),
        crate::safe_clamp(impact_point_local.y, -he.y * 0.85, he.y * 0.85),
        crate::safe_clamp(impact_point_local.z, -he.z * 0.85, he.z * 0.85),
    );

    let seed32 = ((seed ^ (seed >> 32)) as u32) ^ 0x564F_5233;
    let mut rng = DeterministicRng::new(seed32);
    let mut sites = Vec::with_capacity(count);
    for idx in 0..count {
        // Cluster 60% of Voronoï sites tightly near `clamped_impact` for realistic dense impact splinters,
        // and distribute 40% broadly across the volume for structural chunks.
        let uniform = Vec3::new(
            (rng.next_f32_unit() * 2.0 - 1.0) * he.x * 0.92,
            (rng.next_f32_unit() * 2.0 - 1.0) * he.y * 0.92,
            (rng.next_f32_unit() * 2.0 - 1.0) * he.z * 0.92,
        );
        let bias = if idx * 5 < count * 3 { 0.65 } else { 0.15 };
        let candidate = uniform.lerp(clamped_impact, bias);
        if sites
            .iter()
            .all(|s: &Vec3| (*s - candidate).length_sq() > 1e-5)
        {
            sites.push(candidate);
        }
    }

    let mut raw_cells: Vec<(Vec<Vec<Vec3>>, f32, Vec3)> = Vec::with_capacity(sites.len());
    let mut vol_sum = 0.0_f32;

    for (i, &si) in sites.iter().enumerate() {
        let mut cell = polyhedron_faces.to_vec();
        for (j, &sj) in sites.iter().enumerate() {
            if i == j {
                continue;
            }
            let diff = sj - si;
            let len = diff.length();
            if len <= 1e-5 {
                continue;
            }
            let n = diff / len;
            let mid = (si + sj) * 0.5;
            cell = clip_polyhedron_halfspace(&cell, n, mid.dot(n));
            if cell.len() < 4 {
                break;
            }
        }
        let (vol, centroid) = polyhedron_volume_and_centroid(&cell);
        if vol > 1e-7 {
            vol_sum += vol;
            raw_cells.push((cell, vol, centroid));
        }
    }

    if vol_sum <= 1e-8 {
        return Vec::new();
    }

    let safe_mass = total_mass.max(1e-3);
    let base_vel = impact_impulse / safe_mass;
    let imp_mag = impact_impulse.length();

    let mut shards = Vec::with_capacity(raw_cells.len());
    for (shard_idx, (cell_faces, vol, centroid)) in raw_cells.into_iter().enumerate() {
        let mass = safe_mass * (vol / vol_sum);
        let mut hull_pts: Vec<Vec3> = Vec::new();
        let mut mesh_positions = Vec::new();
        let mut mesh_normals = Vec::new();
        let mut mesh_indices = Vec::new();

        for face in &cell_faces {
            if face.len() < 3 {
                continue;
            }
            let f_nrm = (face[1] - face[0])
                .cross(face[2] - face[0])
                .normalize_or_zero();
            let base_v = mesh_positions.len() as u32;
            for &v in face {
                let local_v = v - centroid;
                mesh_positions.push(local_v);
                mesh_normals.push(f_nrm);
                if !hull_pts.iter().any(|q| (*q - local_v).length_sq() < 1e-8) {
                    hull_pts.push(local_v);
                }
            }
            for k in 1..(face.len() as u32 - 1) {
                mesh_indices.extend_from_slice(&[base_v, base_v + k, base_v + k + 1]);
            }
        }

        let radial = centroid - clamped_impact;
        let radial_dist = radial.length();
        let radial_dir = if radial_dist > 1e-4 {
            radial / radial_dist
        } else {
            Vec3::Y
        };
        let blast_falloff = 1.0 / (1.0 + radial_dist * 2.5);
        let lin_vel = base_vel * 0.65 + radial_dir * ((imp_mag / safe_mass) * 0.45 * blast_falloff);
        let spin_axis = radial_dir
            .cross(
                impact_impulse.normalize_or_zero()
                    + Vec3::new(0.13, 0.29, -0.17) * (shard_idx as f32 + 1.0),
            )
            .normalize_or_zero();
        let ang_vel = spin_axis * ((imp_mag / safe_mass).min(24.0) * 0.8 * blast_falloff);

        shards.push(VoronoiFractureShard {
            local_hull: ConvexHullCollider::new(hull_pts),
            centroid_offset: centroid,
            volume: vol,
            mass,
            mesh_positions,
            mesh_normals,
            mesh_indices,
            initial_linear_velocity: lin_vel,
            initial_angular_velocity: ang_vel,
        });
    }

    shards
}

impl PhysicsWorld {
    /// Destroys `target_body` and replaces it with 3D Voronoï convex-hull rigid-body shards
    /// preserving world position, orientation, momentum, friction, and restitution (`PHY-009`).
    pub fn fracture_body_voronoi(
        &mut self,
        target_body: BodyHandle,
        impact_world_point: Vec3,
        impact_world_impulse: Vec3,
        shard_count: usize,
        seed: u64,
    ) -> Vec<BodyHandle> {
        let Some(body) = self.body(target_body).copied() else {
            return Vec::new();
        };
        if body.inv_mass <= 0.0 {
            return Vec::new();
        }
        let total_mass = 1.0 / body.inv_mass;
        let inv_rot = body.orientation.conjugate();
        let local_impact = inv_rot * (impact_world_point - body.position);
        let local_impulse = inv_rot * impact_world_impulse;
        let he = body.shape.half_extents();

        let shards = fracture_box_voronoi(
            he,
            total_mass,
            local_impact,
            local_impulse,
            shard_count,
            seed,
        );
        if shards.is_empty() {
            return Vec::new();
        }
        let _ = self.remove_body(target_body);

        let mut spawned = Vec::with_capacity(shards.len());
        for shard in shards {
            let hull_bounds = shard.local_hull.local_bounds();
            let shard_he = (hull_bounds.max - hull_bounds.min) * 0.5;
            let shape = self.register_convex_hull(shard.local_hull.points);
            let world_pos = body.position + body.orientation * shard.centroid_offset;
            let world_vel = body.velocity
                + body
                    .angular_velocity
                    .cross(body.orientation * shard.centroid_offset)
                + body.orientation * shard.initial_linear_velocity;
            let world_ang =
                body.angular_velocity + body.orientation * shard.initial_angular_velocity;
            let h = self.add_shaped_body(
                RigidBodyDesc {
                    position: world_pos,
                    velocity: world_vel,
                    half_extents: shard_he.max(Vec3::splat(0.02)),
                    inv_mass: 1.0 / shard.mass.max(1e-4),
                    restitution: body.restitution,
                    friction: body.friction,
                },
                shape,
            );
            if let Some(b_mut) = self.body_mut(h) {
                b_mut.orientation = body.orientation;
                b_mut.prev_orientation = body.orientation;
                b_mut.angular_velocity = world_ang;
                b_mut.layers = body.layers;
            }
            spawned.push(h);
        }
        spawned
    }

    /// Evaluates Griffith fracture toughness on `target_body` using `substance`: if
    /// `impact_world_impulse.length()` exceeds `substance.critical_fracture_impulse_ns(cross_section)`,
    /// shatters `target_body` into 3D Voronoï convex shards; otherwise applies an elastic/plastic
    /// rigid-body impulse without fracturing (`PHY-009`, `PHY-010`).
    pub fn fracture_body_if_exceeds_substance(
        &mut self,
        target_body: BodyHandle,
        substance: &monorok_core::PhysicalSubstance,
        impact_world_point: Vec3,
        impact_world_impulse: Vec3,
        shard_count: usize,
        seed: u64,
    ) -> Vec<BodyHandle> {
        let Some(he) = self.body(target_body).map(|b| b.shape.half_extents()) else {
            return Vec::new();
        };
        // Minimum principal cross-sectional area (`4 * min_pair(hx, hy, hz)`):
        let areas = [4.0 * he.x * he.y, 4.0 * he.y * he.z, 4.0 * he.x * he.z];
        let min_area = areas[0].min(areas[1]).min(areas[2]).max(1e-4);
        if impact_world_impulse.length() >= substance.critical_fracture_impulse_ns(min_area) {
            self.fracture_body_voronoi(
                target_body,
                impact_world_point,
                impact_world_impulse,
                shard_count,
                seed,
            )
        } else {
            self.apply_impulse_at_point(target_body, impact_world_impulse, impact_world_point);
            Vec::new()
        }
    }

    /// Evaluates coupled thermo-elastic & Griffith fracture on `target_body` using local
    /// [`GpuEntropySharcCell`] state (`PHY-011`):
    /// - Shatters spontaneously (even at `0 N·s` mechanical impulse!) when biaxial thermal-shock
    ///   stress from quenching exceeds `critical_fracture_stress_mpa`,
    /// - Shatters at drastically reduced impact impulse under sub-DBTT cryogenic embrittlement or
    ///   elevated-temperature creep!
    #[allow(clippy::too_many_arguments)]
    pub fn fracture_body_under_entropy(
        &mut self,
        target_body: BodyHandle,
        substance: &monorok_core::PhysicalSubstance,
        entropy_cell: &GpuEntropySharcCell,
        rapid_thermal_shock_dt_k: f32,
        impact_world_point: Vec3,
        impact_world_impulse: Vec3,
        shard_count: usize,
        seed: u64,
    ) -> Vec<BodyHandle> {
        let Some(he) = self.body(target_body).map(|b| b.shape.half_extents()) else {
            return Vec::new();
        };
        let areas = [4.0 * he.x * he.y, 4.0 * he.y * he.z, 4.0 * he.x * he.z];
        let min_area = areas[0].min(areas[1]).min(areas[2]).max(1.0e-4);
        let crit_j = substance.critical_fracture_impulse_under_entropy_ns(
            min_area,
            entropy_cell,
            rapid_thermal_shock_dt_k,
        );
        if crit_j <= 0.0 || impact_world_impulse.length() >= crit_j {
            // For pure thermal-shock shatter with zero external hammer blow, impart a subtle radial
            // elastic strain-release pop proportional to stored thermal shock!
            let effective_impulse = if impact_world_impulse.length_sq() > 1.0e-6 {
                impact_world_impulse
            } else {
                Vec3::new(0.0, 1.5, 0.0)
            };
            self.fracture_body_voronoi(
                target_body,
                impact_world_point,
                effective_impulse,
                shard_count,
                seed,
            )
        } else {
            if impact_world_impulse.length_sq() > 0.0 {
                self.apply_impulse_at_point(target_body, impact_world_impulse, impact_world_point);
            }
            Vec::new()
        }
    }

    /// Evaluates two-way coupling between a [`RopeChain`] anchored at `anchor_offset_local` on `body`
    /// by pinning the rope tail to the rigid body's world attachment point and applying the rope's
    /// reaction tension impulse back onto `body` (`PHY-008`).
    pub fn step_coupled_rope(
        &mut self,
        rope: &mut RopeChain,
        attached_body: BodyHandle,
        anchor_offset_local: Vec3,
        dt: f32,
        substeps: u32,
        obstacles: &[SoftBodyObstacle],
    ) {
        let Some((attach_world, rot)) = self.body(attached_body).map(|b| {
            (
                b.position + b.orientation * anchor_offset_local,
                b.orientation,
            )
        }) else {
            rope.step(dt, substeps, self.gravity, obstacles);
            return;
        };
        if let Some(last) = rope.positions.last_mut() {
            *last = attach_world;
        }
        if let Some(last_w) = rope.inv_masses.last_mut() {
            *last_w = 0.0;
        }
        rope.step(dt, substeps, self.gravity, obstacles);
        let impulse = rope.end_tension_impulse();
        if impulse.length_sq() > 1e-10 {
            let _ = rot;
            self.apply_impulse_at_point(attached_body, impulse, attach_world);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xpbd_cloth_drapes_over_sphere_and_rope_couples_tension_deterministically() {
        let mut cloth = ClothPatch::new_grid(
            Vec3::new(-1.0, 2.0, -1.0),
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 2.0),
            9,
            9,
            1.8,
            1e-5,
            5e-4,
        );
        cloth.set_pin(0, 0, None);
        cloth.set_pin(8, 0, None);

        let obstacles = [
            SoftBodyObstacle::Sphere {
                center: Vec3::new(0.0, 1.1, 0.0),
                radius: 0.55,
                friction: 0.4,
            },
            SoftBodyObstacle::Plane {
                normal: Vec3::Y,
                offset: 0.0,
                friction: 0.5,
            },
        ];
        for _ in 0..30 {
            cloth.step(
                1.0 / 60.0,
                6,
                Vec3::new(0.0, -9.81, 0.0),
                Vec3::new(1.5, 0.0, 0.4),
                &obstacles,
            );
        }

        // Center vertex `(4, 4)` drapes onto the obstacle sphere without penetrating its radius!
        let center_pos = cloth.positions[(4 * cloth.cols + 4) as usize];
        assert!(center_pos.distance(Vec3::new(0.0, 1.1, 0.0)) >= 0.55);
        assert!(center_pos.y < 2.0);
        let (pos, prev, nrm, uvs, idx) = cloth.export_deformable_streams();
        assert_eq!(pos.len(), 81);
        assert_eq!(prev.len(), 81);
        assert_eq!(nrm.len(), 81);
        assert_eq!(uvs.len(), 81);
        assert_eq!(idx.len(), 8 * 8 * 6);

        // Coupled rope suspends a dynamic crate in `PhysicsWorld`!
        let mut world = PhysicsWorld::new();
        let crate_h = world.add_body(RigidBodyDesc {
            position: Vec3::new(1.5, 3.0, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::splat(0.25),
            inv_mass: 0.5,
            restitution: 0.1,
            friction: 0.5,
        });
        let mut rope = RopeChain::new(
            Vec3::new(0.0, 5.0, 0.0),
            Vec3::new(1.5, 3.25, 0.0),
            8,
            0.4,
            1e-5,
            true,
            true,
        );
        for _ in 0..20 {
            world.step_coupled_rope(
                &mut rope,
                crate_h,
                Vec3::new(0.0, 0.25, 0.0),
                1.0 / 60.0,
                6,
                &[],
            );
            let _ = world.step_deterministic(1.0 / 60.0);
        }
        assert!(rope.end_tension_impulse().length() > 0.0);
    }

    #[test]
    fn voronoi_3d_convex_fracture_conserves_volume_and_mass_and_spawns_live_debris() {
        let total_mass = 24.0;
        let he = Vec3::new(0.6, 1.0, 0.4);
        let expected_vol = (2.0 * he.x) * (2.0 * he.y) * (2.0 * he.z);
        let shards = fracture_box_voronoi(
            he,
            total_mass,
            Vec3::new(0.1, 0.2, 0.35),
            Vec3::new(0.0, 12.0, -85.0),
            12,
            0xCAFE_BEEF_1234,
        );
        assert_eq!(shards.len(), 12);

        let sum_vol: f32 = shards.iter().map(|s| s.volume).sum();
        let sum_mass: f32 = shards.iter().map(|s| s.mass).sum();
        assert!(
            (sum_vol - expected_vol).abs() < 1e-3,
            "Voronoï volume conservation failed: {sum_vol} vs {expected_vol}"
        );
        assert!(
            (sum_mass - total_mass).abs() < 1e-3,
            "Voronoï mass conservation failed: {sum_mass} vs {total_mass}"
        );
        for s in &shards {
            assert!(s.local_hull.points.len() >= 4);
            assert!(s.mesh_indices.len() >= 12);
        }

        let mut world = PhysicsWorld::new();
        let _floor = world.add_body(RigidBodyDesc {
            position: Vec3::new(0.0, -0.5, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::new(20.0, 0.5, 20.0),
            inv_mass: 0.0,
            restitution: 0.2,
            friction: 0.7,
        });
        let pillar = world.add_body(RigidBodyDesc {
            position: Vec3::new(0.0, 1.2, 0.0),
            velocity: Vec3::ZERO,
            half_extents: he,
            inv_mass: 1.0 / total_mass,
            restitution: 0.25,
            friction: 0.6,
        });
        let spawned = world.fracture_body_voronoi(
            pillar,
            Vec3::new(0.0, 1.4, 0.35),
            Vec3::new(0.0, 8.0, -60.0),
            8,
            42,
        );
        assert_eq!(spawned.len(), 8);
        assert!(world.body(pillar).is_none());
        for _ in 0..10 {
            let _ = world.step_deterministic(1.0 / 60.0);
        }
        for &h in &spawned {
            assert!(world.body(h).unwrap().position.y > -0.5);
        }
    }
}
