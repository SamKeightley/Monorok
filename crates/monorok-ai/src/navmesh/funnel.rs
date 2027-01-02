//! Portal neighbor welding and Simple Stupid Funnel Algorithm (`SSFA`) string-pulling.

use monorok_core::{Vec2, Vec3};

use super::types::NavPoly;

#[inline]
const fn hash_edge_cell(gx: i32, gz: i32, mask: usize) -> usize {
    let h = (gx as u32)
        .wrapping_mul(0x8DA6_B343)
        .wrapping_add((gz as u32).wrapping_mul(0xD816_3841));
    (h as usize) & mask
}

/// Deterministic `O(P)` quantized edge-midpoint spatial hash linking shared portal edges
/// while preserving identical earliest-neighbor selection to an `O(P^2)` pairwise scan.
pub(super) fn link_portal_neighbors(polys: &mut [NavPoly], weld_eps: f32, max_step_h: f32) {
    let count = polys.len();
    if count < 2 {
        return;
    }
    let eps2 = weld_eps * weld_eps;
    let cell_size = (weld_eps.max(1e-4) * 2.0).max(1e-3);
    let inv_cell = 1.0 / cell_size;

    let total_edges = count * 3;
    let bucket_count = (total_edges * 2).next_power_of_two().max(64);
    let mask = bucket_count - 1;
    let mut bucket_heads = vec![u32::MAX; bucket_count];
    let mut edge_next = vec![u32::MAX; total_edges];
    let mut edge_cells = Vec::with_capacity(total_edges);

    for poly in polys.iter() {
        for ei in 0..3 {
            let a0 = poly.vertices[ei];
            let a1 = poly.vertices[(ei + 1) % 3];
            let mid_x = f32::midpoint(a0.x, a1.x);
            let mid_z = f32::midpoint(a0.z, a1.z);
            let gx = (mid_x * inv_cell).floor() as i32;
            let gz = (mid_z * inv_cell).floor() as i32;
            edge_cells.push((gx, gz));
        }
    }
    // Insert in reverse order so bucket traversal naturally visits ascending edge indices.
    for edge_idx in (0..total_edges).rev() {
        let (gx, gz) = edge_cells[edge_idx];
        let b = hash_edge_cell(gx, gz, mask);
        edge_next[edge_idx] = bucket_heads[b];
        bucket_heads[b] = edge_idx as u32;
    }

    for i in 0..count {
        for ei in 0..3 {
            if polys[i].neighbors[ei].is_some() {
                continue;
            }
            let a0 = polys[i].vertices[ei];
            let a1 = polys[i].vertices[(ei + 1) % 3];
            let (gx, gz) = edge_cells[i * 3 + ei];

            let mut best_match: Option<(usize, usize)> = None;
            for dz in -1..=1 {
                for dx in -1..=1 {
                    let qx = gx + dx;
                    let qz = gz + dz;
                    let mut cur = bucket_heads[hash_edge_cell(qx, qz, mask)];
                    while cur != u32::MAX {
                        let e_cand = cur as usize;
                        cur = edge_next[e_cand];
                        if edge_cells[e_cand] != (qx, qz) {
                            continue;
                        }
                        let j = e_cand / 3;
                        let ej = e_cand % 3;
                        if j <= i {
                            continue;
                        }
                        if let Some((bj, bej)) = best_match {
                            if (j, ej) >= (bj, bej) {
                                continue;
                            }
                        }
                        if polys[j].neighbors[ej].is_some() {
                            continue;
                        }
                        let b0 = polys[j].vertices[ej];
                        let b1 = polys[j].vertices[(ej + 1) % 3];
                        if edges_match_with_step(a0, a1, b0, b1, eps2, max_step_h) {
                            best_match = Some((j, ej));
                        }
                    }
                }
            }

            if let Some((j, ej)) = best_match {
                polys[i].neighbors[ei] = Some(j as u32);
                polys[j].neighbors[ej] = Some(i as u32);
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

pub(super) fn orient_portal_left_right(
    from_c: Vec3,
    to_c: Vec3,
    va: Vec3,
    vb: Vec3,
) -> (Vec3, Vec3) {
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
pub(super) fn string_pull_funnel_into(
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
