//! `O(N log N)` median-split Bounding Volume Hierarchy (`BvhAabbTree`) broadphase, BVH-accelerated
//! [`TriMeshCollider`], and grid [`HeightFieldCollider`] (`SPEC.md PHY-001`, `PHY-006`).

use monorok_core::{Quat, Vec3};

use crate::narrowphase::{
    closest_points_segment_segment, NarrowphaseManifold, NarrowphaseManifoldList,
    MAX_PAIR_MANIFOLDS,
};
use crate::{ray_intersect_triangle, Aabb, BodyHandle};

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

/// Closest point on 3D triangle `(a, b, c)` to query point `p` (Christer Ericson §5.1.5),
/// also returning the 3-bit Voronoi edge feature mask (`bit 0 = AB`, `bit 1 = BC`, `bit 2 = CA`,
/// `0 = face interior`, two bits set at vertices).
#[must_use]
pub(crate) fn closest_point_on_triangle_with_feature(
    p: Vec3,
    a: Vec3,
    b: Vec3,
    c: Vec3,
) -> (Vec3, u8) {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, 0b101);
    }

    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, 0b011);
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3).max(1e-8);
        return (a + ab * v, 0b001);
    }

    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, 0b110);
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6).max(1e-8);
        return (a + ac * w, 0b100);
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6)).max(1e-8);
        return (b + (c - b) * w, 0b010);
    }

    let denom = 1.0 / (va + vb + vc).max(1e-8);
    let v = vb * denom;
    let w = vc * denom;
    (a + ab * v + ac * w, 0b000)
}

/// Closest point on 3D triangle `(a, b, c)` to query point `p` (Christer Ericson §5.1.5).
#[must_use]
pub fn closest_point_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    closest_point_on_triangle_with_feature(p, a, b, c).0
}

#[derive(Clone, Copy)]
struct TriContactCand {
    normal: Vec3,
    pen: f32,
    point: Vec3,
}

fn push_tri_candidate<const N: usize>(
    cands: &mut [TriContactCand; N],
    len: &mut usize,
    cand: TriContactCand,
) {
    for existing in &mut cands[..*len] {
        if (existing.point - cand.point).length_sq() < 1e-4
            && existing.normal.dot(cand.normal) > 0.9
        {
            if cand.pen > existing.pen {
                *existing = cand;
            }
            return;
        }
    }
    if *len < N {
        cands[*len] = cand;
        *len += 1;
    } else if let Some((min_i, min_c)) = cands
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| a.pen.total_cmp(&b.pen))
    {
        if cand.pen > min_c.pen {
            cands[min_i] = cand;
        }
    }
}

fn finalize_tri_manifolds<const N: usize>(
    cands: &[TriContactCand; N],
    len: usize,
) -> NarrowphaseManifoldList {
    let mut out = NarrowphaseManifoldList::new();
    if len == 0 {
        return out;
    }
    let mut used = [false; N];

    while out.len < MAX_PAIR_MANIFOLDS {
        let mut best_idx = usize::MAX;
        let mut best_pen = -1.0_f32;
        for (i, c) in cands[..len].iter().enumerate() {
            if !used[i] && c.normal != Vec3::ZERO && c.pen > best_pen {
                best_pen = c.pen;
                best_idx = i;
            }
        }
        if best_idx == usize::MAX {
            break;
        }
        let seed_n = cands[best_idx].normal;

        let mut aligned = [cands[best_idx]; N];
        let mut aligned_len = 0usize;
        for (i, &c) in cands[..len].iter().enumerate() {
            if !used[i] && c.normal.dot(seed_n) > 0.90 {
                used[i] = true;
                aligned[aligned_len] = c;
                aligned_len += 1;
            }
        }

        let mut pts = [Vec3::ZERO; 4];
        let mut pens = [0.0_f32; 4];
        let mut count = 0usize;

        if aligned_len <= 4 {
            for c in &aligned[..aligned_len] {
                pts[count] = c.point;
                pens[count] = c.pen;
                count += 1;
            }
        } else {
            let ref_axis = if seed_n.x.abs() < 0.9 {
                Vec3::X
            } else {
                Vec3::Y
            };
            let t1 = seed_n.cross(ref_axis).normalize_or_zero();
            let t2 = seed_n.cross(t1).normalize_or_zero();
            let dirs = [t1 + t2, t1 - t2, -t1 - t2, -t1 + t2];
            let mut chosen = [usize::MAX; 4];
            for dir in dirs {
                if let Some((bi, _)) = aligned[..aligned_len]
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| !chosen[..count].contains(i))
                    .max_by(|(_, a), (_, b)| a.point.dot(dir).total_cmp(&b.point.dot(dir)))
                {
                    chosen[count] = bi;
                    pts[count] = aligned[bi].point;
                    pens[count] = aligned[bi].pen;
                    count += 1;
                }
            }
        }

        if count > 0 {
            out.push_raw(NarrowphaseManifold {
                normal: seed_n,
                points: pts,
                penetrations: pens,
                point_count: count,
            });
        }
    }

    out
}

fn clip_poly_plane_12(
    in_pts: &[Vec3; 12],
    in_len: usize,
    plane_n: Vec3,
    plane_d: f32,
) -> ([Vec3; 12], usize) {
    let mut out = [Vec3::ZERO; 12];
    let mut out_len = 0usize;
    if in_len == 0 {
        return (out, 0);
    }
    let mut prev = in_pts[in_len - 1];
    let mut prev_dist = plane_n.dot(prev) - plane_d;
    for &curr in &in_pts[..in_len] {
        let curr_dist = plane_n.dot(curr) - plane_d;
        if (prev_dist <= 0.0 && curr_dist > 0.0) || (prev_dist > 0.0 && curr_dist <= 0.0) {
            let denom = prev_dist - curr_dist;
            if denom.abs() > 1e-8 && out_len < 12 {
                let t = prev_dist / denom;
                out[out_len] = prev + (curr - prev) * t;
                out_len += 1;
            }
        }
        if curr_dist <= 0.0 && out_len < 12 {
            out[out_len] = curr;
            out_len += 1;
        }
        prev = curr;
        prev_dist = curr_dist;
    }
    (out, out_len)
}

#[derive(Clone, Copy, Debug)]
struct TriBvhNode {
    aabb: Aabb,
    left: u32,
    right: u32,
    tri_index: Option<u32>,
}

/// BVH-accelerated static triangle mesh collider with internal-edge ghost-collision
/// elimination (`active_edge_masks` bitmask per triangle: bit `0 = AB`, bit `1 = BC`, bit `2 = CA`).
#[derive(Clone, Debug)]
pub struct TriMeshCollider {
    pub vertices: Vec<Vec3>,
    pub triangles: Vec<[u32; 3]>,
    pub single_sided: bool,
    active_edge_masks: Vec<u8>,
    nodes: Vec<TriBvhNode>,
    root: Option<u32>,
    bounds: Aabb,
    bounding_radius: f32,
}

impl TriMeshCollider {
    #[must_use]
    pub fn build(vertices: Vec<Vec3>, indices: &[u32]) -> Self {
        Self::build_with_sidedness(vertices, indices, false)
    }

    /// Builds a single-sided [`TriMeshCollider`] whose front face follows right-handed CCW winding
    /// `(v1 - v0) × (v2 - v0)`, preventing backside pull on thin floors/walls.
    #[must_use]
    pub fn build_single_sided(vertices: Vec<Vec3>, indices: &[u32]) -> Self {
        Self::build_with_sidedness(vertices, indices, true)
    }

    #[must_use]
    pub const fn with_single_sided(mut self, single_sided: bool) -> Self {
        self.single_sided = single_sided;
        self
    }

    fn build_with_sidedness(vertices: Vec<Vec3>, indices: &[u32], single_sided: bool) -> Self {
        let mut triangles = Vec::with_capacity(indices.len() / 3);
        for chunk in indices.chunks_exact(3) {
            if (chunk[0] as usize) < vertices.len()
                && (chunk[1] as usize) < vertices.len()
                && (chunk[2] as usize) < vertices.len()
            {
                triangles.push([chunk[0], chunk[1], chunk[2]]);
            }
        }
        if triangles.is_empty() || vertices.is_empty() {
            return Self {
                vertices,
                triangles,
                single_sided,
                active_edge_masks: Vec::new(),
                nodes: Vec::new(),
                root: None,
                bounds: Aabb::from_center_extents(Vec3::ZERO, Vec3::splat(0.1)),
                bounding_radius: 0.1,
            };
        }
        let active_edge_masks = Self::compute_active_edge_masks(&vertices, &triangles);
        let bounding_radius = vertices
            .iter()
            .map(|v| v.length())
            .fold(0.0_f32, f32::max)
            .max(0.1);
        let mut order: Vec<(u32, Aabb)> = triangles
            .iter()
            .enumerate()
            .map(|(ti, &[i0, i1, i2])| {
                let (v0, v1, v2) = (
                    vertices[i0 as usize],
                    vertices[i1 as usize],
                    vertices[i2 as usize],
                );
                let min = v0.min(v1).min(v2) - Vec3::splat(1e-3);
                let max = v0.max(v1).max(v2) + Vec3::splat(1e-3);
                (ti as u32, Aabb { min, max })
            })
            .collect();
        let mut nodes = Vec::with_capacity(order.len() * 2);
        let len = order.len();
        let root = Self::build_tri_nodes(&mut order, 0, len, &mut nodes);
        let bounds = nodes[root as usize].aabb;
        Self {
            vertices,
            triangles,
            single_sided,
            active_edge_masks,
            nodes,
            root: Some(root),
            bounds,
            bounding_radius,
        }
    }

    fn compute_active_edge_masks(vertices: &[Vec3], triangles: &[[u32; 3]]) -> Vec<u8> {
        let mut masks = vec![0b111u8; triangles.len()];
        if triangles.len() < 2 {
            return masks;
        }
        // `(edge_key, tri_idx, edge_bit, face_normal, opposite_vertex, shared_lo_vertex)`
        let mut edges: Vec<(u64, u32, u8, Vec3, Vec3, Vec3)> =
            Vec::with_capacity(triangles.len() * 3);
        for (ti, &[i0, i1, i2]) in triangles.iter().enumerate() {
            let (a, b, c) = (
                vertices[i0 as usize],
                vertices[i1 as usize],
                vertices[i2 as usize],
            );
            let n = (b - a).cross(c - a).normalize_or_zero();
            let ti_u32 = ti as u32;
            for (bit, (u, v, opp)) in [(0u8, (i0, i1, c)), (1u8, (i1, i2, a)), (2u8, (i2, i0, b))] {
                let (lo, hi) = if u < v { (u, v) } else { (v, u) };
                let key = (u64::from(lo) << 32) | u64::from(hi);
                edges.push((key, ti_u32, bit, n, opp, vertices[lo as usize]));
            }
        }
        edges.sort_unstable_by_key(|e| e.0);
        let mut idx = 0usize;
        while idx + 1 < edges.len() {
            let (k0, ti0, bit0, n0, opp0, v_lo) = edges[idx];
            let (k1, ti1, bit1, n1, opp1, _) = edges[idx + 1];
            if k0 == k1 {
                let coplanar = n0.dot(n1) > 0.995;
                // Concave seam (interior floor-wall corner): each triangle's opposite vertex lies
                // strictly in front of the neighbor's face plane, so the recessed edge cannot be
                // struck cleanly from outside and must be suppressed to avoid ghost edge catches.
                let concave = (opp1 - v_lo).dot(n0) > 1e-4 && (opp0 - v_lo).dot(n1) > 1e-4;
                if coplanar || concave {
                    masks[ti0 as usize] &= !(1 << bit0);
                    masks[ti1 as usize] &= !(1 << bit1);
                }
                idx += 2;
                while idx < edges.len() && edges[idx].0 == k0 {
                    idx += 1;
                }
            } else {
                idx += 1;
            }
        }
        masks
    }

    fn build_tri_nodes(
        items: &mut [(u32, Aabb)],
        start: usize,
        end: usize,
        nodes: &mut Vec<TriBvhNode>,
    ) -> u32 {
        if end - start == 1 {
            let (tri_idx, aabb) = items[start];
            let id = nodes.len() as u32;
            nodes.push(TriBvhNode {
                aabb,
                left: 0,
                right: 0,
                tri_index: Some(tri_idx),
            });
            return id;
        }
        let mut bounds = items[start].1;
        for &(_, b) in &items[start + 1..end] {
            bounds = bounds.union(b);
        }
        let span = bounds.max - bounds.min;
        let axis = if span.x >= span.y && span.x >= span.z {
            0
        } else if span.y >= span.z {
            1
        } else {
            2
        };
        let mid_offset = (end - start) / 2;
        items[start..end].select_nth_unstable_by(mid_offset, |(ia, ba), (ib, bb)| {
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
            ka.total_cmp(&kb).then_with(|| ia.cmp(ib))
        });
        let mid = start + mid_offset;
        let id = nodes.len() as u32;
        nodes.push(TriBvhNode {
            aabb: bounds,
            left: 0,
            right: 0,
            tri_index: None,
        });
        let l = Self::build_tri_nodes(items, start, mid, nodes);
        let r = Self::build_tri_nodes(items, mid, end, nodes);
        nodes[id as usize].left = l;
        nodes[id as usize].right = r;
        id
    }

    #[must_use]
    pub const fn local_bounds(&self) -> Aabb {
        self.bounds
    }

    #[must_use]
    pub const fn bounding_radius(&self) -> f32 {
        self.bounding_radius
    }

    #[must_use]
    pub fn active_edge_mask(&self, tri_index: usize) -> u8 {
        self.active_edge_masks
            .get(tri_index)
            .copied()
            .unwrap_or(0b111)
    }

    /// Zero-allocation BVH visitor yielding every triangle index whose AABB overlaps `query`.
    pub fn visit_aabb_triangles(&self, query: Aabb, mut visitor: impl FnMut(u32)) {
        let Some(root) = self.root else {
            return;
        };
        self.visit_tri_aabb_rec(root, &query, &mut visitor);
    }

    fn visit_tri_aabb_rec(&self, node_idx: u32, query: &Aabb, visitor: &mut impl FnMut(u32)) {
        let n = &self.nodes[node_idx as usize];
        if !n.aabb.intersects(query) {
            return;
        }
        if let Some(ti) = n.tri_index {
            visitor(ti);
        } else {
            self.visit_tri_aabb_rec(n.left, query, visitor);
            self.visit_tri_aabb_rec(n.right, query, visitor);
        }
    }

    #[inline]
    fn cast_ray_leaf(
        &self,
        ti: u32,
        origin: Vec3,
        dir: Vec3,
        limit: &mut f32,
        best: &mut Option<(f32, Vec3)>,
    ) {
        let [i0, i1, i2] = self.triangles[ti as usize];
        let (v0, v1, v2) = (
            self.vertices[i0 as usize],
            self.vertices[i1 as usize],
            self.vertices[i2 as usize],
        );
        if self.single_sided && (v1 - v0).cross(v2 - v0).dot(dir) > 0.0 {
            return;
        }
        if let Some((t, normal)) = ray_intersect_triangle(origin, dir, v0, v1, v2, *limit) {
            if t < *limit || best.is_none() {
                *limit = t;
                *best = Some((t, normal));
            }
        }
    }

    #[must_use]
    pub fn cast_ray_local(
        &self,
        origin: Vec3,
        dir: Vec3,
        max_distance: f32,
    ) -> Option<(f32, Vec3)> {
        let root = self.root?;
        if !crate::vec3_is_finite(origin)
            || !crate::vec3_is_finite(dir)
            || max_distance.is_nan()
            || max_distance < 0.0
        {
            return None;
        }
        let safe_inv = |v: f32| if v.abs() < 1e-12 { 0.0 } else { 1.0 / v };
        let inv_dir = Vec3::new(safe_inv(dir.x), safe_inv(dir.y), safe_inv(dir.z));
        let mut limit = max_distance;
        let root_t =
            ray_aabb_enter_t(&self.nodes[root as usize].aabb, origin, dir, inv_dir, limit)?;
        let mut best: Option<(f32, Vec3)> = None;

        // Iterative front-to-back child-ordered BVH traversal tightening `limit` live on every hit.
        let mut stack = [(0u32, 0.0_f32); 64];
        let mut sp = 1usize;
        stack[0] = (root, root_t);

        while sp > 0 {
            sp -= 1;
            let (node_idx, node_t) = stack[sp];
            if node_t > limit {
                continue;
            }
            let n = &self.nodes[node_idx as usize];
            if let Some(ti) = n.tri_index {
                self.cast_ray_leaf(ti, origin, dir, &mut limit, &mut best);
                continue;
            }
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
                (Some(l_t), Some(r_t)) if sp + 2 <= stack.len() => {
                    if l_t <= r_t {
                        stack[sp] = (n.right, r_t);
                        stack[sp + 1] = (n.left, l_t);
                    } else {
                        stack[sp] = (n.left, l_t);
                        stack[sp + 1] = (n.right, r_t);
                    }
                    sp += 2;
                }
                (Some(l_t), None) if sp < stack.len() => {
                    stack[sp] = (n.left, l_t);
                    sp += 1;
                }
                (None, Some(r_t)) if sp < stack.len() => {
                    stack[sp] = (n.right, r_t);
                    sp += 1;
                }
                _ => {}
            }
        }
        best
    }

    /// Collides a sphere `(center_local, radius)` against the BVH triangle mesh, returning
    /// `(outward_normal_toward_sphere, penetration, closest_point_on_mesh)`.
    #[must_use]
    pub fn collide_sphere_local(
        &self,
        center_local: Vec3,
        radius: f32,
    ) -> Option<(Vec3, f32, Vec3)> {
        let manifolds = self.collide_sphere_local_multi(center_local, radius);
        manifolds
            .first()
            .map(|m| (m.normal, m.penetrations[0], m.points[0]))
    }

    /// Collides a sphere `(center_local, radius)` against the BVH triangle mesh, emitting up to
    /// `MAX_PAIR_MANIFOLDS` distinct normal-clustered manifolds (`dot > 0.90`) for concave corners.
    #[must_use]
    pub(crate) fn collide_sphere_local_multi(
        &self,
        center_local: Vec3,
        radius: f32,
    ) -> NarrowphaseManifoldList {
        let Some(root) = self.root else {
            return NarrowphaseManifoldList::new();
        };
        let query = Aabb::from_center_extents(center_local, Vec3::splat(radius));
        let mut cands = [TriContactCand {
            normal: Vec3::Y,
            pen: 0.0,
            point: Vec3::ZERO,
        }; 16];
        let mut cand_len = 0usize;
        self.sphere_rec_multi(
            root,
            center_local,
            radius,
            &query,
            &mut cands,
            &mut cand_len,
        );
        finalize_tri_manifolds(&cands, cand_len)
    }

    fn sphere_rec_multi(
        &self,
        node_idx: u32,
        center: Vec3,
        radius: f32,
        query: &Aabb,
        cands: &mut [TriContactCand; 16],
        cand_len: &mut usize,
    ) {
        let n = &self.nodes[node_idx as usize];
        if !n.aabb.intersects(query) {
            return;
        }
        if let Some(ti) = n.tri_index {
            let [i0, i1, i2] = self.triangles[ti as usize];
            let (a, b, c) = (
                self.vertices[i0 as usize],
                self.vertices[i1 as usize],
                self.vertices[i2 as usize],
            );
            let (cp, feature_bits) = closest_point_on_triangle_with_feature(center, a, b, c);
            let diff = center - cp;
            let d = diff.length();
            if d < radius {
                let raw_face_n = (b - a).cross(c - a).normalize_or_zero();
                if raw_face_n == Vec3::ZERO {
                    return;
                }
                let mask = self.active_edge_mask(ti as usize);
                if self.single_sided {
                    let signed_d = (center - a).dot(raw_face_n);
                    if signed_d < -radius * 0.5 {
                        return;
                    }
                    let (normal, pen) = if signed_d < 0.0 {
                        // Slightly past the front face plane: push back out along `+face_n`
                        // instead of pulling through the backface.
                        (raw_face_n, radius - signed_d)
                    } else {
                        let raw_n = if d > 1e-6 { diff / d } else { raw_face_n };
                        let suppress_edge = feature_bits != 0 && (mask & feature_bits) == 0;
                        let normal = if (suppress_edge && raw_n.dot(raw_face_n) < 0.999)
                            || raw_n.dot(raw_face_n) <= 0.0
                        {
                            raw_face_n
                        } else {
                            raw_n
                        };
                        (normal, radius - d)
                    };
                    push_tri_candidate(
                        cands,
                        cand_len,
                        TriContactCand {
                            normal,
                            pen,
                            point: cp,
                        },
                    );
                } else {
                    let pen = radius - d;
                    let mut face_n = raw_face_n;
                    if face_n.dot(diff) < 0.0 {
                        face_n = -face_n;
                    }
                    let raw_n = if d > 1e-6 { diff / d } else { face_n };
                    let suppress_edge = feature_bits != 0 && (mask & feature_bits) == 0;
                    let normal = if suppress_edge && raw_n.dot(face_n) < 0.999 {
                        face_n
                    } else {
                        raw_n
                    };
                    push_tri_candidate(
                        cands,
                        cand_len,
                        TriContactCand {
                            normal,
                            pen,
                            point: cp,
                        },
                    );
                }
            }
        } else {
            self.sphere_rec_multi(n.left, center, radius, query, cands, cand_len);
            self.sphere_rec_multi(n.right, center, radius, query, cands, cand_len);
        }
    }

    /// Collides a capsule segment `(seg_a, seg_b)` of `radius` in mesh-local space against the BVH
    /// triangle mesh using exact segment-vs-triangle closest points + active-edge filtering,
    /// returning a multi-point [`NarrowphaseManifold`] oriented from mesh toward capsule.
    #[must_use]
    pub fn collide_capsule_local(
        &self,
        seg_a: Vec3,
        seg_b: Vec3,
        radius: f32,
    ) -> Option<NarrowphaseManifold> {
        self.collide_capsule_local_multi(seg_a, seg_b, radius)
            .first()
    }

    /// Multi-manifold variant of [`Self::collide_capsule_local`] emitting distinct normal clusters (`dot > 0.90`).
    #[must_use]
    pub(crate) fn collide_capsule_local_multi(
        &self,
        seg_a: Vec3,
        seg_b: Vec3,
        radius: f32,
    ) -> NarrowphaseManifoldList {
        let Some(root) = self.root else {
            return NarrowphaseManifoldList::new();
        };
        let r = Vec3::splat(radius);
        let query = Aabb {
            min: seg_a.min(seg_b) - r,
            max: seg_a.max(seg_b) + r,
        };
        let mut cands = [TriContactCand {
            normal: Vec3::Y,
            pen: 0.0,
            point: Vec3::ZERO,
        }; 16];
        let mut cand_len = 0usize;
        self.capsule_rec(
            root,
            seg_a,
            seg_b,
            radius,
            &query,
            &mut cands,
            &mut cand_len,
        );
        finalize_tri_manifolds(&cands, cand_len)
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn capsule_rec(
        &self,
        node_idx: u32,
        seg_a: Vec3,
        seg_b: Vec3,
        radius: f32,
        query: &Aabb,
        cands: &mut [TriContactCand; 16],
        cand_len: &mut usize,
    ) {
        let n = &self.nodes[node_idx as usize];
        if !n.aabb.intersects(query) {
            return;
        }
        if let Some(ti) = n.tri_index {
            let [i0, i1, i2] = self.triangles[ti as usize];
            let (a, b, c) = (
                self.vertices[i0 as usize],
                self.vertices[i1 as usize],
                self.vertices[i2 as usize],
            );
            let face_n = (b - a).cross(c - a).normalize_or_zero();
            if face_n == Vec3::ZERO {
                return;
            }
            let mask = self.active_edge_mask(ti as usize);
            let mid = (seg_a + seg_b) * 0.5;

            // 1. Check if capsule spine pierces triangle interior directly.
            let s0 = (seg_a - a).dot(face_n);
            let s1 = (seg_b - a).dot(face_n);
            if self.single_sided && s0 < -radius * 0.5 && s1 < -radius * 0.5 {
                return;
            }
            if ((s0 <= 0.0 && s1 >= 0.0) || (s0 >= 0.0 && s1 <= 0.0)) && (s1 - s0).abs() > 1e-8 {
                let t_plane = (-s0 / (s1 - s0)).clamp(0.0, 1.0);
                let p_plane = seg_a + (seg_b - seg_a) * t_plane;
                let (_, fi) = closest_point_on_triangle_with_feature(p_plane, a, b, c);
                if fi == 0 {
                    let side = if self.single_sided || (mid - a).dot(face_n) >= 0.0 {
                        1.0
                    } else {
                        -1.0
                    };
                    let out_n = face_n * side;
                    let h_back = ((seg_a - a).dot(out_n)).min((seg_b - a).dot(out_n));
                    let pen = (radius - h_back).max(1e-4);
                    push_tri_candidate(
                        cands,
                        cand_len,
                        TriContactCand {
                            normal: out_n,
                            pen,
                            point: p_plane,
                        },
                    );
                    return;
                }
            }

            // 2. Exact closest points between segment `[seg_a, seg_b]` and triangle `(a, b, c)`.
            let (cp0, f0) = closest_point_on_triangle_with_feature(seg_a, a, b, c);
            let mut best_seg = seg_a;
            let mut best_tri = cp0;
            let mut best_feat = f0;
            let mut best_d_sq = (seg_a - cp0).length_sq();

            let (cp1, f1) = closest_point_on_triangle_with_feature(seg_b, a, b, c);
            let d1_sq = (seg_b - cp1).length_sq();
            if d1_sq < best_d_sq {
                best_seg = seg_b;
                best_tri = cp1;
                best_feat = f1;
                best_d_sq = d1_sq;
            }

            for ((e0, e1), edge_bit) in [((a, b), 0b001u8), ((b, c), 0b010u8), ((c, a), 0b100u8)] {
                let (cs, ce) = closest_points_segment_segment(seg_a, seg_b, e0, e1);
                let d_sq = (cs - ce).length_sq();
                if d_sq < best_d_sq {
                    let feat = if (ce - a).length_sq() < 1e-10 {
                        0b101
                    } else if (ce - b).length_sq() < 1e-10 {
                        0b011
                    } else if (ce - c).length_sq() < 1e-10 {
                        0b110
                    } else {
                        edge_bit
                    };
                    best_seg = cs;
                    best_tri = ce;
                    best_feat = feat;
                    best_d_sq = d_sq;
                }
            }

            let mut emit = |c_seg: Vec3, c_tri: Vec3, feat: u8| {
                let diff = c_seg - c_tri;
                let d = diff.length();
                if d < radius {
                    if self.single_sided {
                        let signed_d = (c_seg - a).dot(face_n);
                        if signed_d < -radius * 0.5 {
                            return;
                        }
                        let (normal, pen) = if signed_d < 0.0 {
                            (face_n, radius - signed_d)
                        } else {
                            let raw_n = if d > 1e-6 { diff / d } else { face_n };
                            let suppress_edge = feat != 0 && (mask & feat) == 0;
                            let normal = if (suppress_edge && raw_n.dot(face_n) < 0.999)
                                || raw_n.dot(face_n) <= 0.0
                            {
                                face_n
                            } else {
                                raw_n
                            };
                            (normal, radius - d)
                        };
                        push_tri_candidate(
                            cands,
                            cand_len,
                            TriContactCand {
                                normal,
                                pen,
                                point: c_tri,
                            },
                        );
                        return;
                    }
                    let pen = radius - d;
                    let mut fn_dir = face_n;
                    if d > 1e-6 {
                        if fn_dir.dot(diff) < 0.0 {
                            fn_dir = -fn_dir;
                        }
                    } else if fn_dir.dot(mid - a) < 0.0 {
                        fn_dir = -fn_dir;
                    }
                    let raw_n = if d > 1e-6 { diff / d } else { fn_dir };
                    let suppress_edge = feat != 0 && (mask & feat) == 0;
                    let normal = if suppress_edge && raw_n.dot(fn_dir) < 0.999 {
                        fn_dir
                    } else {
                        raw_n
                    };
                    push_tri_candidate(
                        cands,
                        cand_len,
                        TriContactCand {
                            normal,
                            pen,
                            point: c_tri,
                        },
                    );
                }
            };

            emit(best_seg, best_tri, best_feat);
            // Also emit secondary endpoint contact so capsules resting flat on a floor get 2-point support.
            if (seg_b - seg_a).length_sq() > 1e-4 {
                if (seg_a - cp0).length_sq() < radius * radius {
                    emit(seg_a, cp0, f0);
                }
                if d1_sq < radius * radius {
                    emit(seg_b, cp1, f1);
                }
            }
        } else {
            self.capsule_rec(n.left, seg_a, seg_b, radius, query, cands, cand_len);
            self.capsule_rec(n.right, seg_a, seg_b, radius, query, cands, cand_len);
        }
    }

    /// Collides an oriented box `(box_center, box_rot, half_extents)` in mesh-local space against
    /// the BVH triangle mesh using 13-axis SAT + stack polygon clipping (up to 4 contact points).
    #[must_use]
    pub fn collide_box_local(
        &self,
        box_center: Vec3,
        box_rot: Quat,
        half_extents: Vec3,
    ) -> Option<NarrowphaseManifold> {
        self.collide_box_local_multi(box_center, box_rot, half_extents)
            .first()
    }

    /// Multi-manifold variant of [`Self::collide_box_local`] emitting distinct normal clusters (`dot > 0.90`).
    #[must_use]
    pub(crate) fn collide_box_local_multi(
        &self,
        box_center: Vec3,
        box_rot: Quat,
        half_extents: Vec3,
    ) -> NarrowphaseManifoldList {
        let Some(root) = self.root else {
            return NarrowphaseManifoldList::new();
        };
        let ax = (box_rot * Vec3::X).abs();
        let ay = (box_rot * Vec3::Y).abs();
        let az = (box_rot * Vec3::Z).abs();
        let world_ext = ax * half_extents.x + ay * half_extents.y + az * half_extents.z;
        let query = Aabb::from_center_extents(box_center, world_ext);
        let inv_rot = box_rot.conjugate();
        let mut cands = [TriContactCand {
            normal: Vec3::Y,
            pen: 0.0,
            point: Vec3::ZERO,
        }; 24];
        let mut cand_len = 0usize;
        self.box_rec(
            root,
            box_center,
            box_rot,
            inv_rot,
            half_extents,
            &query,
            &mut cands,
            &mut cand_len,
        );
        finalize_tri_manifolds(&cands, cand_len)
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn box_rec(
        &self,
        node_idx: u32,
        box_center: Vec3,
        box_rot: Quat,
        inv_rot: Quat,
        h: Vec3,
        query: &Aabb,
        cands: &mut [TriContactCand; 24],
        cand_len: &mut usize,
    ) {
        let n = &self.nodes[node_idx as usize];
        if !n.aabb.intersects(query) {
            return;
        }
        if let Some(ti) = n.tri_index {
            let [i0, i1, i2] = self.triangles[ti as usize];
            let v0 = inv_rot * (self.vertices[i0 as usize] - box_center);
            let v1 = inv_rot * (self.vertices[i1 as usize] - box_center);
            let v2 = inv_rot * (self.vertices[i2 as usize] - box_center);

            let e0 = v1 - v0;
            let e1 = v2 - v1;
            let e2 = v0 - v2;
            let tri_n = e0.cross(v2 - v0).normalize_or_zero();
            if tri_n == Vec3::ZERO {
                return;
            }
            let mask = self.active_edge_mask(ti as usize);

            // 1. Triangle face normal axis.
            let r_tri = tri_n.x.abs() * h.x + tri_n.y.abs() * h.y + tri_n.z.abs() * h.z;
            let d_tri = tri_n.dot(v0);
            let (mut min_pen, mut best_n_box) = if self.single_sided {
                // `signed_center_d = -d_tri` is box center height in front of the triangle plane.
                let signed_center_d = -d_tri;
                if signed_center_d < -r_tri * 0.5 {
                    return;
                }
                let pen_front = r_tri - signed_center_d;
                if pen_front <= 0.0 {
                    return;
                }
                (pen_front, tri_n)
            } else {
                let pen_tri = r_tri - d_tri.abs();
                if pen_tri <= 0.0 {
                    return;
                }
                (pen_tri, if d_tri > 0.0 { -tri_n } else { tri_n })
            };

            // 2. Three box face axes (`X`, `Y`, `Z`).
            let box_axes = [
                (v0.x, v1.x, v2.x, h.x, Vec3::X),
                (v0.y, v1.y, v2.y, h.y, Vec3::Y),
                (v0.z, v1.z, v2.z, h.z, Vec3::Z),
            ];
            for (c0, c1, c2, he, ax) in box_axes {
                let t_min = c0.min(c1).min(c2);
                let t_max = c0.max(c1).max(c2);
                if t_min > he || t_max < -he {
                    return;
                }
                let pen_pos = he + t_max;
                let pen_neg = he - t_min;
                let (pen_ax, n_ax) = if pen_pos <= pen_neg {
                    (pen_pos, ax)
                } else {
                    (pen_neg, -ax)
                };
                if (!self.single_sided || n_ax.dot(tri_n) > 0.0) && pen_ax + 0.001 < min_pen {
                    min_pen = pen_ax;
                    best_n_box = n_ax;
                }
            }

            // 3. Nine edge-cross-edge axes (`box_axis_i × tri_edge_j`).
            for (edge_idx, edge) in [e0, e1, e2].into_iter().enumerate() {
                let edge_active = (mask & (1u8 << edge_idx)) != 0;
                let crosses = [
                    Vec3::new(0.0, -edge.z, edge.y),
                    Vec3::new(edge.z, 0.0, -edge.x),
                    Vec3::new(-edge.y, edge.x, 0.0),
                ];
                for raw_axis in crosses {
                    let len = raw_axis.length();
                    if len < 1e-4 {
                        continue;
                    }
                    let axis = raw_axis / len;
                    let r_box = axis.x.abs() * h.x + axis.y.abs() * h.y + axis.z.abs() * h.z;
                    let p0 = axis.dot(v0);
                    let p1 = axis.dot(v1);
                    let p2 = axis.dot(v2);
                    let t_min = p0.min(p1).min(p2);
                    let t_max = p0.max(p1).max(p2);
                    if t_min > r_box || t_max < -r_box {
                        return;
                    }
                    if edge_active {
                        let pen_pos = r_box + t_max;
                        let pen_neg = r_box - t_min;
                        let (pen_ax, n_ax) = if pen_pos <= pen_neg {
                            (pen_pos, axis)
                        } else {
                            (pen_neg, -axis)
                        };
                        if (!self.single_sided || n_ax.dot(tri_n) > 0.0)
                            && pen_ax * 1.02 + 0.002 < min_pen
                        {
                            min_pen = pen_ax;
                            best_n_box = n_ax;
                        }
                    }
                }
            }

            // Clip triangle against the 6 box faces on the stack (`0` heap allocations!).
            let mut poly = [Vec3::ZERO; 12];
            poly[0] = v0;
            poly[1] = v1;
            poly[2] = v2;
            let mut poly_len = 3usize;
            for (pn, pd) in [
                (Vec3::X, h.x + 1e-4),
                (Vec3::NEG_X, h.x + 1e-4),
                (Vec3::Y, h.y + 1e-4),
                (Vec3::NEG_Y, h.y + 1e-4),
                (Vec3::Z, h.z + 1e-4),
                (Vec3::NEG_Z, h.z + 1e-4),
            ] {
                let (next_poly, next_len) = clip_poly_plane_12(&poly, poly_len, pn, pd);
                poly = next_poly;
                poly_len = next_len;
                if poly_len == 0 {
                    break;
                }
            }

            let n_mesh = (box_rot * best_n_box).normalize_or_zero();
            let box_support_d =
                best_n_box.x.abs() * h.x + best_n_box.y.abs() * h.y + best_n_box.z.abs() * h.z;
            if poly_len > 0 {
                let max_pen = min_pen.max(1e-6);
                let min_depth = 1e-4_f32.min(max_pen);
                for &p_box in &poly[..poly_len] {
                    let depth = crate::safe_clamp(
                        box_support_d + best_n_box.dot(p_box),
                        min_depth,
                        max_pen,
                    );
                    let cp_box = p_box - best_n_box * (depth * 0.5);
                    push_tri_candidate(
                        cands,
                        cand_len,
                        TriContactCand {
                            normal: n_mesh,
                            pen: depth,
                            point: box_center + box_rot * cp_box,
                        },
                    );
                }
            } else {
                let sup_box = Vec3::new(
                    if best_n_box.x < 0.0 { h.x } else { -h.x },
                    if best_n_box.y < 0.0 { h.y } else { -h.y },
                    if best_n_box.z < 0.0 { h.z } else { -h.z },
                );
                let cp_box = sup_box + best_n_box * (min_pen * 0.5);
                push_tri_candidate(
                    cands,
                    cand_len,
                    TriContactCand {
                        normal: n_mesh,
                        pen: min_pen,
                        point: box_center + box_rot * cp_box,
                    },
                );
            }
        } else {
            self.box_rec(
                n.left, box_center, box_rot, inv_rot, h, query, cands, cand_len,
            );
            self.box_rec(
                n.right, box_center, box_rot, inv_rot, h, query, cands, cand_len,
            );
        }
    }
}

/// Regular `cols × rows` terrain heightfield collider centered at local `(0, 0, 0)` (`PHY-001`).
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
