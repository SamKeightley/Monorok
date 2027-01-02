//! `O(N log N)` median-split Bounding Volume Hierarchy (`BvhAabbTree`) broadphase, BVH-accelerated
//! [`TriMeshCollider`], and grid [`HeightFieldCollider`] (`SPEC.md PHY-001`, `PHY-006`).

mod trimesh;

pub(crate) use trimesh::closest_point_on_triangle_with_feature;
pub use trimesh::{closest_point_on_triangle, TriMeshCollider};

use monorok_core::Vec3;

use crate::{Aabb, BodyHandle};
impl Aabb {
    #[must_use]
    pub fn union(self, other: Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    #[must_use]
    pub fn center(self) -> Vec3 {
        (self.min + self.max) * 0.5
    }

    #[must_use]
    pub fn expanded(self, margin: f32) -> Self {
        let m = Vec3::splat(margin.max(0.0));
        Self {
            min: self.min - m,
            max: self.max + m,
        }
    }

    #[must_use]
    pub fn contains_aabb(self, inner: &Self) -> bool {
        inner.min.x >= self.min.x
            && inner.max.x <= self.max.x
            && inner.min.y >= self.min.y
            && inner.max.y <= self.max.y
            && inner.min.z >= self.min.z
            && inner.max.z <= self.max.z
    }

    /// Half surface area (`dx*dy + dy*dz + dz*dx`) used for SAH tree quality & drift checks.
    #[inline]
    #[must_use]
    pub fn half_surface_area(self) -> f32 {
        let d = (self.max - self.min).max(Vec3::ZERO);
        d.x * d.y + d.y * d.z + d.z * d.x
    }
}

const INVALID_BVH_NODE: u32 = u32::MAX;

/// Fast slab-test returning the non-negative ray entry parameter `t_enter` in `[0.0, max_t]`
/// (or `Some(0.0)` when `origin` lies inside `aabb`) for front-to-back BVH ordering.
#[inline]
fn ray_aabb_enter_t(
    aabb: &Aabb,
    origin: Vec3,
    dir: Vec3,
    inv_dir: Vec3,
    max_t: f32,
) -> Option<f32> {
    let mut t_min = 0.0_f32;
    let mut t_max = max_t;

    if dir.x.abs() < 1e-12 {
        if origin.x < aabb.min.x || origin.x > aabb.max.x {
            return None;
        }
    } else {
        let tx1 = (aabb.min.x - origin.x) * inv_dir.x;
        let tx2 = (aabb.max.x - origin.x) * inv_dir.x;
        t_min = t_min.max(tx1.min(tx2));
        t_max = t_max.min(tx1.max(tx2));
        if t_min > t_max {
            return None;
        }
    }

    if dir.y.abs() < 1e-12 {
        if origin.y < aabb.min.y || origin.y > aabb.max.y {
            return None;
        }
    } else {
        let ty1 = (aabb.min.y - origin.y) * inv_dir.y;
        let ty2 = (aabb.max.y - origin.y) * inv_dir.y;
        t_min = t_min.max(ty1.min(ty2));
        t_max = t_max.min(ty1.max(ty2));
        if t_min > t_max {
            return None;
        }
    }

    if dir.z.abs() < 1e-12 {
        if origin.z < aabb.min.z || origin.z > aabb.max.z {
            return None;
        }
    } else {
        let tz1 = (aabb.min.z - origin.z) * inv_dir.z;
        let tz2 = (aabb.max.z - origin.z) * inv_dir.z;
        t_min = t_min.max(tz1.min(tz2));
        t_max = t_max.min(tz1.max(tz2));
        if t_min > t_max {
            return None;
        }
    }

    Some(t_min)
}

#[derive(Clone, Copy, Debug)]
struct BvhNode {
    aabb: Aabb,
    parent: u32,
    left: u32,
    right: u32,
    leaf_handle: Option<BodyHandle>,
}

/// Deterministic `O(N log N)` Bounding Volume Hierarchy with `O(log N)` parent-pointer
/// incremental fat-AABB refitting, periodic/SAH-drift rebuild detection, and zero-allocation
/// iterative front-to-back ray traversal (`PHY-001`, `PHY-006`, `DET-001`, `GEN-008`).
#[derive(Clone, Debug, Default)]
pub struct BvhAabbTree {
    nodes: Vec<BvhNode>,
    scratch_items: Vec<(BodyHandle, Aabb)>,
    slot_to_leaf: Vec<u32>,
    slot_gen: Vec<u32>,
    leaf_count: usize,
    root: Option<u32>,
    refit_count: u32,
    baseline_sah_cost: f32,
}

impl BvhAabbTree {
    pub const FAT_AABB_MARGIN: f32 = 0.12;
    const SAH_DRIFT_CHECK_PERIOD: u32 = 32;
    const MAX_CONSECUTIVE_REFITS: u32 = 256;
    const SAH_DRIFT_REBUILD_RATIO: f32 = 1.35;

    #[must_use]
    pub const fn new() -> Self {
        Self {
            nodes: Vec::new(),
            scratch_items: Vec::new(),
            slot_to_leaf: Vec::new(),
            slot_gen: Vec::new(),
            leaf_count: 0,
            root: None,
            refit_count: 0,
            baseline_sah_cost: 0.0,
        }
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.root.is_none()
    }

    #[inline]
    fn compute_internal_sah_cost(&self) -> f32 {
        let mut total = 0.0_f32;
        for n in &self.nodes {
            if n.leaf_handle.is_none() {
                total += n.aabb.half_surface_area();
            }
        }
        total
    }

    /// Walks up `parent` pointers from a modified leaf in `O(log N)` time, stopping as soon as an
    /// ancestor's union AABB is unchanged.
    #[inline]
    fn refit_ancestors_from_leaf(&mut self, leaf_idx: usize) {
        let mut cur = self.nodes[leaf_idx].parent;
        while cur != INVALID_BVH_NODE {
            let n = self.nodes[cur as usize];
            let merged = self.nodes[n.left as usize]
                .aabb
                .union(self.nodes[n.right as usize].aabb);
            if merged == n.aabb {
                break;
            }
            self.nodes[cur as usize].aabb = merged;
            cur = n.parent;
        }
    }

    /// Incrementally checks all dynamic `entries` against cached leaf fat AABBs (`FAT_AABB_MARGIN`):
    /// - `0` breaches -> `O(N)` check only, zero node updates (`returns false`)!
    /// - `<= 25%` breaches with unchanged leaf count and acceptable SAH quality -> `O(k log N)`
    ///   parent-pointer ancestor refit, zero sorting (`returns false`)!
    /// - Otherwise (or when periodic/SAH-drift threshold triggers) -> full `O(N log N)`
    ///   `select_nth_unstable_by` median-split rebuild in place (`returns true`).
    pub fn update_or_rebuild(&mut self, entries: &[(BodyHandle, Aabb)]) -> bool {
        if entries.is_empty() {
            self.nodes.clear();
            self.slot_to_leaf.fill(u32::MAX);
            self.leaf_count = 0;
            self.root = None;
            self.refit_count = 0;
            self.baseline_sah_cost = 0.0;
            return false;
        }

        if self.root.is_some() && entries.len() == self.leaf_count {
            let mut breached = 0usize;
            let mut missing = false;
            for &(h, tight) in entries {
                let slot = h.index as usize;
                if slot >= self.slot_to_leaf.len() || self.slot_gen[slot] != h.generation {
                    missing = true;
                    break;
                }
                let leaf_idx = self.slot_to_leaf[slot];
                if leaf_idx == u32::MAX || (leaf_idx as usize) >= self.nodes.len() {
                    missing = true;
                    break;
                }
                if !self.nodes[leaf_idx as usize].aabb.contains_aabb(&tight) {
                    breached += 1;
                }
            }
            if !missing && breached == 0 {
                return false;
            }
            if !missing && breached * 4 <= entries.len() {
                for &(h, tight) in entries {
                    let leaf_idx = self.slot_to_leaf[h.index as usize] as usize;
                    if !self.nodes[leaf_idx].aabb.contains_aabb(&tight) {
                        self.nodes[leaf_idx].aabb = tight.expanded(Self::FAT_AABB_MARGIN);
                        self.refit_ancestors_from_leaf(leaf_idx);
                    }
                }
                self.refit_count = self.refit_count.saturating_add(1);
                let sah_drifted = self.leaf_count >= 8
                    && self.refit_count % Self::SAH_DRIFT_CHECK_PERIOD == 0
                    && self.baseline_sah_cost > 1e-4
                    && self.compute_internal_sah_cost()
                        > self.baseline_sah_cost * Self::SAH_DRIFT_REBUILD_RATIO;
                if !sah_drifted && self.refit_count < Self::MAX_CONSECUTIVE_REFITS {
                    return false;
                }
            }
        }

        self.nodes.clear();
        self.slot_to_leaf.fill(u32::MAX);
        self.scratch_items.clear();
        self.scratch_items.reserve(entries.len());
        for &(h, tight) in entries {
            self.scratch_items
                .push((h, tight.expanded(Self::FAT_AABB_MARGIN)));
        }
        self.leaf_count = self.scratch_items.len();
        self.nodes.reserve(self.leaf_count * 2);
        let root_idx = self.build_range(0, self.leaf_count, INVALID_BVH_NODE);
        self.root = Some(root_idx);
        self.refit_count = 0;
        self.baseline_sah_cost = self.compute_internal_sah_cost();
        true
    }

    /// Rebuilds the BVH in place over `entries` without reallocating steady-state buffers (`GEN-008`).
    pub fn rebuild(&mut self, entries: impl IntoIterator<Item = (BodyHandle, Aabb)>) {
        self.nodes.clear();
        self.slot_to_leaf.fill(u32::MAX);
        self.scratch_items.clear();
        self.scratch_items.extend(entries);
        self.leaf_count = self.scratch_items.len();
        if self.scratch_items.is_empty() {
            self.root = None;
            self.refit_count = 0;
            self.baseline_sah_cost = 0.0;
            return;
        }
        let len = self.scratch_items.len();
        self.nodes.reserve(len * 2);
        let root_idx = self.build_range(0, len, INVALID_BVH_NODE);
        self.root = Some(root_idx);
        self.refit_count = 0;
        self.baseline_sah_cost = self.compute_internal_sah_cost();
    }

    fn record_leaf(&mut self, handle: BodyHandle, node_id: u32) {
        let slot = handle.index as usize;
        if self.slot_to_leaf.len() <= slot {
            self.slot_to_leaf.resize(slot + 1, u32::MAX);
            self.slot_gen.resize(slot + 1, 0);
        }
        self.slot_to_leaf[slot] = node_id;
        self.slot_gen[slot] = handle.generation;
    }

    fn build_range(&mut self, start: usize, end: usize, parent: u32) -> u32 {
        let count = end - start;
        if count == 1 {
            let (handle, aabb) = self.scratch_items[start];
            let id = self.nodes.len() as u32;
            self.nodes.push(BvhNode {
                aabb,
                parent,
                left: 0,
                right: 0,
                leaf_handle: Some(handle),
            });
            self.record_leaf(handle, id);
            return id;
        }

        let mut bounds = self.scratch_items[start].1;
        let mut c_min = bounds.center();
        let mut c_max = c_min;
        for &(_, b) in &self.scratch_items[start + 1..end] {
            bounds = bounds.union(b);
            let c = b.center();
            c_min = c_min.min(c);
            c_max = c_max.max(c);
        }
        let span = c_max - c_min;
        let axis = if span.x >= span.y && span.x >= span.z {
            0
        } else if span.y >= span.z {
            1
        } else {
            2
        };

        let mid_offset = count / 2;
        self.scratch_items[start..end].select_nth_unstable_by(mid_offset, |(ha, ba), (hb, bb)| {
            let ca = ba.center();
            let cb = bb.center();
            let ka = match axis {
                0 => ca.x,
                1 => ca.y,
                _ => ca.z,
            };
            let kb = match axis {
                0 => cb.x,
                1 => cb.y,
                _ => cb.z,
            };
            ka.total_cmp(&kb)
                .then_with(|| ha.index.cmp(&hb.index))
                .then_with(|| ha.generation.cmp(&hb.generation))
        });

        let mid = start + mid_offset;
        let node_id = self.nodes.len() as u32;
        self.nodes.push(BvhNode {
            aabb: bounds,
            parent,
            left: 0,
            right: 0,
            leaf_handle: None,
        });
        let left_id = self.build_range(start, mid, node_id);
        let right_id = self.build_range(mid, end, node_id);
        self.nodes[node_id as usize].left = left_id;
        self.nodes[node_id as usize].right = right_id;
        node_id
    }

    /// Collects all overlapping `(BodyHandle, BodyHandle)` leaf pairs without sorting (callers
    /// merging multiple broadphase trees sort once at the end to avoid duplicate sorts).
    pub fn query_overlapping_pairs_unsorted(&self, out_pairs: &mut Vec<(BodyHandle, BodyHandle)>) {
        out_pairs.clear();
        let Some(root) = self.root else {
            return;
        };
        self.pair_traverse(root, root, out_pairs);
    }

    /// Collects all overlapping `(BodyHandle, BodyHandle)` leaf pairs sorted canonically (`DET-001`).
    pub fn query_overlapping_pairs(&self, out_pairs: &mut Vec<(BodyHandle, BodyHandle)>) {
        self.query_overlapping_pairs_unsorted(out_pairs);
        out_pairs.sort_unstable_by(|(a0, a1), (b0, b1)| {
            a0.index
                .cmp(&b0.index)
                .then_with(|| a0.generation.cmp(&b0.generation))
                .then_with(|| a1.index.cmp(&b1.index))
                .then_with(|| a1.generation.cmp(&b1.generation))
        });
    }

    /// Appends overlapping `(BodyHandle, BodyHandle)` leaf pairs between `self` (`Moving`) and
    /// `other` (`NonMoving` static BVH) without rebuilding `other` (`PHY-001`, `DET-001`).
    pub fn append_overlapping_pairs_against(
        &self,
        other: &Self,
        out_pairs: &mut Vec<(BodyHandle, BodyHandle)>,
    ) {
        let (Some(ra), Some(rb)) = (self.root, other.root) else {
            return;
        };
        Self::cross_traverse(&self.nodes, ra, &other.nodes, rb, out_pairs);
    }

    fn cross_traverse(
        nodes_a: &[BvhNode],
        a: u32,
        nodes_b: &[BvhNode],
        b: u32,
        out: &mut Vec<(BodyHandle, BodyHandle)>,
    ) {
        let na = &nodes_a[a as usize];
        let nb = &nodes_b[b as usize];
        if !na.aabb.intersects(&nb.aabb) {
            return;
        }
        match (na.leaf_handle, nb.leaf_handle) {
            (Some(ha), Some(hb)) if ha != hb => {
                let ordered = if (ha.index, ha.generation) < (hb.index, hb.generation) {
                    (ha, hb)
                } else {
                    (hb, ha)
                };
                out.push(ordered);
            }
            (Some(_), Some(_)) => {}
            (Some(_), None) => {
                Self::cross_traverse(nodes_a, a, nodes_b, nb.left, out);
                Self::cross_traverse(nodes_a, a, nodes_b, nb.right, out);
            }
            (None, Some(_)) => {
                Self::cross_traverse(nodes_a, na.left, nodes_b, b, out);
                Self::cross_traverse(nodes_a, na.right, nodes_b, b, out);
            }
            (None, None) => {
                Self::cross_traverse(nodes_a, na.left, nodes_b, nb.left, out);
                Self::cross_traverse(nodes_a, na.left, nodes_b, nb.right, out);
                Self::cross_traverse(nodes_a, na.right, nodes_b, nb.left, out);
                Self::cross_traverse(nodes_a, na.right, nodes_b, nb.right, out);
            }
        }
    }

    fn pair_traverse(&self, a: u32, b: u32, out: &mut Vec<(BodyHandle, BodyHandle)>) {
        let na = &self.nodes[a as usize];
        let nb = &self.nodes[b as usize];
        if !na.aabb.intersects(&nb.aabb) {
            return;
        }
        if a == b {
            if na.leaf_handle.is_none() {
                self.pair_traverse(na.left, na.left, out);
                self.pair_traverse(na.left, na.right, out);
                self.pair_traverse(na.right, na.right, out);
            }
            return;
        }
        match (na.leaf_handle, nb.leaf_handle) {
            (Some(ha), Some(hb)) => {
                let ordered = if (ha.index, ha.generation) < (hb.index, hb.generation) {
                    (ha, hb)
                } else {
                    (hb, ha)
                };
                out.push(ordered);
            }
            (Some(_), None) => {
                self.pair_traverse(a, nb.left, out);
                self.pair_traverse(a, nb.right, out);
            }
            (None, Some(_)) => {
                self.pair_traverse(na.left, b, out);
                self.pair_traverse(na.right, b, out);
            }
            (None, None) => {
                self.pair_traverse(na.left, nb.left, out);
                self.pair_traverse(na.left, nb.right, out);
                self.pair_traverse(na.right, nb.left, out);
                self.pair_traverse(na.right, nb.right, out);
            }
        }
    }

    /// Zero-allocation AABB visitor (`PHY-006`, `GEN-008`).
    pub fn visit_aabb<F: FnMut(BodyHandle)>(&self, query: Aabb, mut visitor: F) {
        let Some(root) = self.root else {
            return;
        };
        self.visit_aabb_rec(root, &query, &mut visitor);
    }

    fn visit_aabb_rec<F: FnMut(BodyHandle)>(&self, node_idx: u32, query: &Aabb, visitor: &mut F) {
        let n = &self.nodes[node_idx as usize];
        if !n.aabb.intersects(query) {
            return;
        }
        if let Some(h) = n.leaf_handle {
            visitor(h);
        } else {
            self.visit_aabb_rec(n.left, query, visitor);
            self.visit_aabb_rec(n.right, query, visitor);
        }
    }

    /// Zero-allocation point containment visitor (`PHY-006`).
    pub fn visit_point<F: FnMut(BodyHandle)>(&self, point: Vec3, mut visitor: F) {
        let Some(root) = self.root else {
            return;
        };
        self.visit_point_rec(root, point, &mut visitor);
    }

    fn visit_point_rec<F: FnMut(BodyHandle)>(&self, node_idx: u32, point: Vec3, visitor: &mut F) {
        let n = &self.nodes[node_idx as usize];
        if !n.aabb.contains_point(point) {
            return;
        }
        if let Some(h) = n.leaf_handle {
            visitor(h);
        } else {
            self.visit_point_rec(n.left, point, visitor);
            self.visit_point_rec(n.right, point, visitor);
        }
    }

    /// Zero-allocation iterative front-to-back ray visitor (`PHY-006`).
    pub fn visit_ray<F: FnMut(BodyHandle)>(
        &self,
        origin: Vec3,
        dir: Vec3,
        max_t: f32,
        mut visitor: F,
    ) {
        self.visit_ray_tightening(origin, dir, max_t, |h, _| visitor(h));
    }

    /// Zero-allocation iterative front-to-back child-ordered ray visitor tightening `&mut max_t`
    /// live as closer hits are discovered (`PHY-006`, `GEN-008`).
    pub fn visit_ray_tightening<F: FnMut(BodyHandle, &mut f32)>(
        &self,
        origin: Vec3,
        dir: Vec3,
        max_t: f32,
        mut visitor: F,
    ) {
        let Some(root) = self.root else {
            return;
        };
        if !crate::vec3_is_finite(origin)
            || !crate::vec3_is_finite(dir)
            || max_t.is_nan()
            || max_t < 0.0
        {
            return;
        }
        let inv_dir = Vec3::new(
            if dir.x.abs() < 1e-12 {
                0.0
            } else {
                1.0 / dir.x
            },
            if dir.y.abs() < 1e-12 {
                0.0
            } else {
                1.0 / dir.y
            },
            if dir.z.abs() < 1e-12 {
                0.0
            } else {
                1.0 / dir.z
            },
        );
        let mut limit = max_t;
        let Some(root_t) =
            ray_aabb_enter_t(&self.nodes[root as usize].aabb, origin, dir, inv_dir, limit)
        else {
            return;
        };

        let mut stack = [(0u32, 0.0_f32); 64];
        let mut sp = 0usize;
        stack[sp] = (root, root_t);
        sp += 1;

        while sp > 0 {
            sp -= 1;
            let (node_idx, node_t) = stack[sp];
            if node_t > limit {
                continue;
            }
            let n = &self.nodes[node_idx as usize];
            if let Some(h) = n.leaf_handle {
                visitor(h, &mut limit);
            } else {
                let tl = ray_aabb_enter_t(
                    &self.nodes[n.left as usize].aabb,
                    origin,
                    dir,
                    inv_dir,
                    limit,
                );
                let tr = ray_aabb_enter_t(
                    &self.nodes[n.right as usize].aabb,
                    origin,
                    dir,
                    inv_dir,
                    limit,
                );
                match (tl, tr) {
                    (Some(l_t), Some(r_t)) => {
                        if l_t <= r_t {
                            if sp + 2 <= stack.len() {
                                stack[sp] = (n.right, r_t);
                                stack[sp + 1] = (n.left, l_t);
                                sp += 2;
                            }
                        } else if sp + 2 <= stack.len() {
                            stack[sp] = (n.left, l_t);
                            stack[sp + 1] = (n.right, r_t);
                            sp += 2;
                        }
                    }
                    (Some(l_t), None) => {
                        if sp < stack.len() {
                            stack[sp] = (n.left, l_t);
                            sp += 1;
                        }
                    }
                    (None, Some(r_t)) => {
                        if sp < stack.len() {
                            stack[sp] = (n.right, r_t);
                            sp += 1;
                        }
                    }
                    (None, None) => {}
                }
            }
        }
    }

    /// Zero-allocation Minkowski-expanded swept-AABB visitor for `sweep_sphere`, `cast_shape_filtered`, and CCD (`PHY-006`).
    pub fn visit_swept_aabb<F: FnMut(BodyHandle)>(
        &self,
        origin: Vec3,
        dir: Vec3,
        query_half_extents: Vec3,
        max_t: f32,
        mut visitor: F,
    ) {
        let Some(root) = self.root else {
            return;
        };
        self.visit_swept_rec(root, origin, dir, query_half_extents, max_t, &mut visitor);
    }

    fn visit_swept_rec<F: FnMut(BodyHandle)>(
        &self,
        node_idx: u32,
        origin: Vec3,
        dir: Vec3,
        ext: Vec3,
        max_t: f32,
        visitor: &mut F,
    ) {
        let n = &self.nodes[node_idx as usize];
        let expanded = Aabb {
            min: n.aabb.min - ext,
            max: n.aabb.max + ext,
        };
        if !expanded.contains_point(origin) && expanded.cast_ray(origin, dir, max_t).is_none() {
            return;
        }
        if let Some(h) = n.leaf_handle {
            visitor(h);
        } else {
            self.visit_swept_rec(n.left, origin, dir, ext, max_t, visitor);
            self.visit_swept_rec(n.right, origin, dir, ext, max_t, visitor);
        }
    }

    pub fn query_aabb(&self, query: Aabb, out_handles: &mut Vec<BodyHandle>) {
        out_handles.clear();
        self.visit_aabb(query, |h| out_handles.push(h));
        out_handles.sort_by_key(|h| (h.index, h.generation));
    }

    pub fn query_ray(
        &self,
        origin: Vec3,
        dir: Vec3,
        max_t: f32,
        out_handles: &mut Vec<BodyHandle>,
    ) {
        out_handles.clear();
        self.visit_ray(origin, dir, max_t, |h| out_handles.push(h));
    }
}

#[derive(Clone, Debug)]
pub struct HeightFieldCollider {
    pub cols: usize,
    pub rows: usize,
    pub cell_size: f32,
    pub heights: Vec<f32>,
    bounds: Aabb,
    bounding_radius: f32,
}

impl HeightFieldCollider {
    #[must_use]
    pub fn new(cols: usize, rows: usize, cell_size: f32, heights: &[f32]) -> Self {
        let c = cols.max(2);
        let r = rows.max(2);
        let cs = cell_size.max(0.05);
        let mut h_buf = vec![0.0; c * r];
        let copy_n = heights.len().min(h_buf.len());
        h_buf[..copy_n].copy_from_slice(&heights[..copy_n]);

        let min_y = h_buf.iter().copied().fold(0.0_f32, f32::min) - 1.0;
        let max_y = h_buf.iter().copied().fold(0.0_f32, f32::max) + 0.1;
        let half_w = ((c - 1) as f32) * cs * 0.5;
        let half_d = ((r - 1) as f32) * cs * 0.5;
        let bounds = Aabb {
            min: Vec3::new(-half_w, min_y, -half_d),
            max: Vec3::new(half_w, max_y, half_d),
        };
        let bounding_radius = bounds.min.abs().max(bounds.max.abs()).length().max(0.1);
        Self {
            cols: c,
            rows: r,
            cell_size: cs,
            heights: h_buf,
            bounds,
            bounding_radius,
        }
    }

    #[must_use]
    pub const fn local_bounds(&self) -> Aabb {
        self.bounds
    }

    #[must_use]
    pub const fn bounding_radius(&self) -> f32 {
        self.bounding_radius
    }

    /// Bilinearly samples terrain height and analytical surface normal at local `(x, z)`.
    #[must_use]
    pub fn sample_height_and_normal(&self, x: f32, z: f32) -> Option<(f32, Vec3)> {
        if !x.is_finite()
            || !z.is_finite()
            || self.cols < 2
            || self.rows < 2
            || self.heights.len() < self.cols.saturating_mul(self.rows)
            || !self.cell_size.is_finite()
            || self.cell_size <= 0.0
        {
            return None;
        }
        let half_w = ((self.cols - 1) as f32) * self.cell_size * 0.5;
        let half_d = ((self.rows - 1) as f32) * self.cell_size * 0.5;
        if x < -half_w || x > half_w || z < -half_d || z > half_d {
            return None;
        }
        let gx = crate::safe_clamp((x + half_w) / self.cell_size, 0.0, (self.cols - 1) as f32);
        let gz = crate::safe_clamp((z + half_d) / self.cell_size, 0.0, (self.rows - 1) as f32);
        let ix = (gx.floor() as usize).min(self.cols - 2);
        let iz = (gz.floor() as usize).min(self.rows - 2);
        let tx = gx - (ix as f32);
        let tz = gz - (iz as f32);

        let h00 = self.heights[iz * self.cols + ix];
        let h10 = self.heights[iz * self.cols + ix + 1];
        let h01 = self.heights[(iz + 1) * self.cols + ix];
        let h11 = self.heights[(iz + 1) * self.cols + ix + 1];

        let h0 = h00 + (h10 - h00) * tx;
        let h1 = h01 + (h11 - h01) * tx;
        let height = h0 + (h1 - h0) * tz;

        let dh_dx = ((h10 - h00) * (1.0 - tz) + (h11 - h01) * tz) / self.cell_size;
        let dh_dz = ((h01 - h00) * (1.0 - tx) + (h11 - h10) * tx) / self.cell_size;
        let normal = Vec3::new(-dh_dx, 1.0, -dh_dz).normalize_or_zero();
        if !height.is_finite() || !crate::vec3_is_finite(normal) {
            return None;
        }
        Some((height, normal))
    }
}

#[cfg(test)]
mod tests {
    use monorok_core::Quat;

    use super::*;

    #[test]
    fn box_vs_trimesh_grazing_contact_does_not_panic() {
        // A floor triangle at y = 0 and a box penetrating by 2e-5 (< 1e-4):
        // previously triggered f32::clamp(1e-4, min_pen) panic when min_pen < 1e-4.
        let mesh = TriMeshCollider::build(
            vec![
                Vec3::new(-5.0, 0.0, -5.0),
                Vec3::new(5.0, 0.0, -5.0),
                Vec3::new(0.0, 0.0, 5.0),
            ],
            &[0, 1, 2],
        );
        let half = Vec3::splat(0.5);
        let center = Vec3::new(0.0, 0.5 - 2.0e-5, 0.0);
        let m = mesh
            .collide_box_local(center, Quat::IDENTITY, half)
            .expect("grazing box-triangle overlap should produce a manifold");
        assert!(m.point_count >= 1);
        for i in 0..m.point_count {
            let p = m.points[i];
            assert!(p.x.is_finite() && p.y.is_finite() && p.z.is_finite());
            assert!(m.penetrations[i].is_finite() && m.penetrations[i] > 0.0);
        }
    }
}
