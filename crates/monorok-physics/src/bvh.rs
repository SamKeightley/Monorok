//! `O(N log N)` median-split Bounding Volume Hierarchy (`BvhAabbTree`) broadphase, BVH-accelerated
//! [`TriMeshCollider`], and grid [`HeightFieldCollider`] (`SPEC.md PHY-001`, `PHY-006`).

use monorok_core::Vec3;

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
}

#[derive(Clone, Copy, Debug)]
struct BvhNode {
    aabb: Aabb,
    left: u32,
    right: u32,
    leaf_handle: Option<BodyHandle>,
}

/// Deterministic `O(N log N)` Bounding Volume Hierarchy with incremental fat-AABB refitting
/// and zero-allocation visitor traversal (`PHY-001`, `PHY-006`, `DET-001`, `GEN-008`).
#[derive(Clone, Debug, Default)]
pub struct BvhAabbTree {
    nodes: Vec<BvhNode>,
    scratch_items: Vec<(BodyHandle, Aabb)>,
    slot_to_leaf: Vec<u32>,
    slot_gen: Vec<u32>,
    leaf_count: usize,
    root: Option<u32>,
}

impl BvhAabbTree {
    pub const FAT_AABB_MARGIN: f32 = 0.12;

    #[must_use]
    pub const fn new() -> Self {
        Self {
            nodes: Vec::new(),
            scratch_items: Vec::new(),
            slot_to_leaf: Vec::new(),
            slot_gen: Vec::new(),
            leaf_count: 0,
            root: None,
        }
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.root.is_none()
    }

    /// Incrementally checks all dynamic `entries` against cached leaf fat AABBs (`FAT_AABB_MARGIN`):
    /// - `0` breaches -> `O(N)` check only, zero node updates (`returns false`)!
    /// - `<= 25%` breaches with unchanged leaf count -> `O(N)` bottom-up ancestor refit, zero sorting (`returns false`)!
    /// - Otherwise -> full `O(N log N)` `select_nth_unstable_by` median-split rebuild in place (`returns true`).
    pub fn update_or_rebuild(&mut self, entries: &[(BodyHandle, Aabb)]) -> bool {
        if entries.is_empty() {
            self.nodes.clear();
            self.leaf_count = 0;
            self.root = None;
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
                if leaf_idx == u32::MAX {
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
                    }
                }
                if let Some(r) = self.root {
                    let _ = self.refit_subtree(r);
                }
                return false;
            }
        }

        self.nodes.clear();
        self.scratch_items.clear();
        self.scratch_items.reserve(entries.len());
        for &(h, tight) in entries {
            self.scratch_items
                .push((h, tight.expanded(Self::FAT_AABB_MARGIN)));
        }
        self.leaf_count = self.scratch_items.len();
        self.nodes.reserve(self.leaf_count * 2);
        let root_idx = self.build_range(0, self.leaf_count);
        self.root = Some(root_idx);
        true
    }

    fn refit_subtree(&mut self, idx: u32) -> Aabb {
        let node = self.nodes[idx as usize];
        if node.leaf_handle.is_some() {
            return node.aabb;
        }
        let lb = self.refit_subtree(node.left);
        let rb = self.refit_subtree(node.right);
        let merged = lb.union(rb);
        self.nodes[idx as usize].aabb = merged;
        merged
    }

    /// Rebuilds the BVH in place over `entries` without reallocating steady-state buffers (`GEN-008`).
    pub fn rebuild(&mut self, entries: impl IntoIterator<Item = (BodyHandle, Aabb)>) {
        self.nodes.clear();
        self.scratch_items.clear();
        self.scratch_items.extend(entries);
        self.leaf_count = self.scratch_items.len();
        if self.scratch_items.is_empty() {
            self.root = None;
            return;
        }
        let len = self.scratch_items.len();
        self.nodes.reserve(len * 2);
        let root_idx = self.build_range(0, len);
        self.root = Some(root_idx);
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

    fn build_range(&mut self, start: usize, end: usize) -> u32 {
        let count = end - start;
        if count == 1 {
            let (handle, aabb) = self.scratch_items[start];
            let id = self.nodes.len() as u32;
            self.nodes.push(BvhNode {
                aabb,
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
            left: 0,
            right: 0,
            leaf_handle: None,
        });
        let left_id = self.build_range(start, mid);
        let right_id = self.build_range(mid, end);
        self.nodes[node_id as usize].left = left_id;
        self.nodes[node_id as usize].right = right_id;
        node_id
    }

    /// Collects all overlapping `(BodyHandle, BodyHandle)` leaf pairs sorted canonically (`DET-001`).
    pub fn query_overlapping_pairs(&self, out_pairs: &mut Vec<(BodyHandle, BodyHandle)>) {
        out_pairs.clear();
        let Some(root) = self.root else {
            return;
        };
        self.pair_traverse(root, root, out_pairs);
        out_pairs.sort_by(|(a0, a1), (b0, b1)| {
            a0.index
                .cmp(&b0.index)
                .then_with(|| a1.index.cmp(&b1.index))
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

    /// Zero-allocation ray visitor (`PHY-006`).
    pub fn visit_ray<F: FnMut(BodyHandle)>(
        &self,
        origin: Vec3,
        dir: Vec3,
        max_t: f32,
        mut visitor: F,
    ) {
        let Some(root) = self.root else {
            return;
        };
        self.visit_ray_rec(root, origin, dir, max_t, &mut visitor);
    }

    fn visit_ray_rec<F: FnMut(BodyHandle)>(
        &self,
        node_idx: u32,
        origin: Vec3,
        dir: Vec3,
        max_t: f32,
        visitor: &mut F,
    ) {
        let n = &self.nodes[node_idx as usize];
        if !n.aabb.contains_point(origin) && n.aabb.cast_ray(origin, dir, max_t).is_none() {
            return;
        }
        if let Some(h) = n.leaf_handle {
            visitor(h);
        } else {
            self.visit_ray_rec(n.left, origin, dir, max_t, visitor);
            self.visit_ray_rec(n.right, origin, dir, max_t, visitor);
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

/// Closest point on 3D triangle `(a, b, c)` to query point `p` (Christer Ericson §5.1.5).
#[must_use]
pub fn closest_point_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }

    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3).max(1e-8);
        return a + ab * v;
    }

    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6).max(1e-8);
        return a + ac * w;
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6)).max(1e-8);
        return b + (c - b) * w;
    }

    let denom = 1.0 / (va + vb + vc).max(1e-8);
    let v = vb * denom;
    let w = vc * denom;
    a + ab * v + ac * w
}

#[derive(Clone, Copy, Debug)]
struct TriBvhNode {
    aabb: Aabb,
    left: u32,
    right: u32,
    tri_index: Option<u32>,
}

/// BVH-accelerated static triangle mesh collider with Jolt-style internal-edge ghost-collision
/// elimination (`active_edge_masks` bitmask per triangle: bit `0 = AB`, bit `1 = BC`, bit `2 = CA`).
#[derive(Clone, Debug)]
pub struct TriMeshCollider {
    pub vertices: Vec<Vec3>,
    pub triangles: Vec<[u32; 3]>,
    active_edge_masks: Vec<u8>,
    nodes: Vec<TriBvhNode>,
    root: Option<u32>,
    bounds: Aabb,
}

impl TriMeshCollider {
    #[must_use]
    pub fn build(vertices: Vec<Vec3>, indices: &[u32]) -> Self {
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
                active_edge_masks: Vec::new(),
                nodes: Vec::new(),
                root: None,
                bounds: Aabb::from_center_extents(Vec3::ZERO, Vec3::splat(0.1)),
            };
        }
        let active_edge_masks = Self::compute_active_edge_masks(&vertices, &triangles);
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
            active_edge_masks,
            nodes,
            root: Some(root),
            bounds,
        }
    }

    fn compute_active_edge_masks(vertices: &[Vec3], triangles: &[[u32; 3]]) -> Vec<u8> {
        let mut masks = vec![0b111u8; triangles.len()];
        if triangles.len() < 2 {
            return masks;
        }
        let mut edges: Vec<(u64, u32, u8, Vec3)> = Vec::with_capacity(triangles.len() * 3);
        for (ti, &[i0, i1, i2]) in triangles.iter().enumerate() {
            let (a, b, c) = (
                vertices[i0 as usize],
                vertices[i1 as usize],
                vertices[i2 as usize],
            );
            let n = (b - a).cross(c - a).normalize_or_zero();
            let ti_u32 = ti as u32;
            for (bit, (u, v)) in [(0u8, (i0, i1)), (1u8, (i1, i2)), (2u8, (i2, i0))] {
                let (lo, hi) = if u < v { (u, v) } else { (v, u) };
                let key = (u64::from(lo) << 32) | u64::from(hi);
                edges.push((key, ti_u32, bit, n));
            }
        }
        edges.sort_unstable_by_key(|e| e.0);
        let mut idx = 0usize;
        while idx + 1 < edges.len() {
            let (k0, ti0, bit0, n0) = edges[idx];
            let (k1, ti1, bit1, n1) = edges[idx + 1];
            if k0 == k1 {
                if n0.dot(n1) > 0.995 {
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
        items[start..end].sort_by(|(ia, ba), (ib, bb)| {
            let ca = ba.center();
            let cb = bb.center();
            let ka = [ca.x, ca.y, ca.z][axis];
            let kb = [cb.x, cb.y, cb.z][axis];
            ka.total_cmp(&kb).then_with(|| ia.cmp(ib))
        });
        let mid = start + (end - start) / 2;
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
    pub fn cast_ray_local(
        &self,
        origin: Vec3,
        dir: Vec3,
        max_distance: f32,
    ) -> Option<(f32, Vec3)> {
        let root = self.root?;
        let mut best: Option<(f32, Vec3)> = None;
        let mut limit = max_distance;
        self.ray_rec(root, origin, dir, &mut limit, &mut best);
        best
    }

    fn ray_rec(
        &self,
        node_idx: u32,
        origin: Vec3,
        dir: Vec3,
        limit: &mut f32,
        best: &mut Option<(f32, Vec3)>,
    ) {
        let n = &self.nodes[node_idx as usize];
        if !n.aabb.contains_point(origin) && n.aabb.cast_ray(origin, dir, *limit).is_none() {
            return;
        }
        if let Some(ti) = n.tri_index {
            let [i0, i1, i2] = self.triangles[ti as usize];
            if let Some((t, normal)) = ray_intersect_triangle(
                origin,
                dir,
                self.vertices[i0 as usize],
                self.vertices[i1 as usize],
                self.vertices[i2 as usize],
                *limit,
            ) {
                *limit = t;
                *best = Some((t, normal));
            }
        } else {
            self.ray_rec(n.left, origin, dir, limit, best);
            self.ray_rec(n.right, origin, dir, limit, best);
        }
    }

    /// Collides a sphere `(center_local, radius)` against the BVH triangle mesh, returning
    /// `(outward_normal_toward_sphere, penetration, closest_point_on_mesh)`.
    #[must_use]
    pub fn collide_sphere_local(
        &self,
        center_local: Vec3,
        radius: f32,
    ) -> Option<(Vec3, f32, Vec3)> {
        let root = self.root?;
        let query = Aabb::from_center_extents(center_local, Vec3::splat(radius));
        let mut best_pen = 0.0_f32;
        let mut best_hit: Option<(Vec3, f32, Vec3)> = None;
        self.sphere_rec(
            root,
            center_local,
            radius,
            &query,
            &mut best_pen,
            &mut best_hit,
        );
        best_hit
    }

    fn sphere_rec(
        &self,
        node_idx: u32,
        center: Vec3,
        radius: f32,
        query: &Aabb,
        best_pen: &mut f32,
        best_hit: &mut Option<(Vec3, f32, Vec3)>,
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
            let cp = closest_point_on_triangle(center, a, b, c);
            let diff = center - cp;
            let d = diff.length();
            if d < radius {
                let pen = radius - d;
                if pen > *best_pen {
                    let mut face_n = (b - a).cross(c - a).normalize_or_zero();
                    if face_n.dot(diff) < 0.0 {
                        face_n = -face_n;
                    }
                    let mask = self
                        .active_edge_masks
                        .get(ti as usize)
                        .copied()
                        .unwrap_or(0b111);
                    let raw_n = if d > 1e-6 { diff / d } else { face_n };
                    let normal =
                        if mask != 0b111 && face_n != Vec3::ZERO && raw_n.dot(face_n) < 0.999 {
                            face_n
                        } else {
                            raw_n
                        };
                    *best_pen = pen;
                    *best_hit = Some((normal, pen, cp));
                }
            }
        } else {
            self.sphere_rec(n.left, center, radius, query, best_pen, best_hit);
            self.sphere_rec(n.right, center, radius, query, best_pen, best_hit);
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
        Self {
            cols: c,
            rows: r,
            cell_size: cs,
            heights: h_buf,
            bounds: Aabb {
                min: Vec3::new(-half_w, min_y, -half_d),
                max: Vec3::new(half_w, max_y, half_d),
            },
        }
    }

    #[must_use]
    pub const fn local_bounds(&self) -> Aabb {
        self.bounds
    }

    /// Bilinearly samples terrain height and analytical surface normal at local `(x, z)`.
    #[must_use]
    pub fn sample_height_and_normal(&self, x: f32, z: f32) -> Option<(f32, Vec3)> {
        let half_w = ((self.cols - 1) as f32) * self.cell_size * 0.5;
        let half_d = ((self.rows - 1) as f32) * self.cell_size * 0.5;
        if x < -half_w || x > half_w || z < -half_d || z > half_d {
            return None;
        }
        let gx = ((x + half_w) / self.cell_size).clamp(0.0, (self.cols - 1) as f32);
        let gz = ((z + half_d) / self.cell_size).clamp(0.0, (self.rows - 1) as f32);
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
        Some((height, normal))
    }
}
