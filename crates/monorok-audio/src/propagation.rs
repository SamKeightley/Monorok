//! 3D Tunnel, Corridor & Doorway Acoustic Portal Graph + Wedge Diffraction Solver (`AUD-009`).
//!
//! Models physical sound propagation around corridor corners, T-junctions, and doorways inspired by
//! Kouyoumjian–Pathak Uniform Theory of Diffraction (UTD) and portal-graph acoustics:
//! - Direct 5-ray line-of-sight probe (`compute_multi_ray_obstruction`).
//! - Multi-hop shortest unblocked tunnel path (`emitter -> portals -> listener`) via Dijkstra over
//!   portal visibility edges, yielding true acoustic path distance, cumulative corner bend angle
//!   (`total_bend_rad`), hop count, and **virtual apparent source position** (panning diffracted sound
//!   out of the open tunnel mouth / doorway corner rather than straight through solid stone walls!).
//! - Frequency-dependent wedge diffraction lowpass rolloff (`18 kHz` clear -> `~2.4 kHz` single `90°`
//!   bend -> `~1.05 kHz` double bend -> `280 Hz` sealed stone wall) and waveguide reverb send boost.

use std::f32::consts::PI;

use monorok_core::Vec3;

use crate::compute_multi_ray_obstruction;

/// Maximum number of portals supported in a single level's [`AcousticPortalGraph`].
pub const MAX_ACOUSTIC_PORTALS: usize = 64;

/// A 3D acoustic doorway, tunnel junction, or corridor corner aperture (`AUD-009`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AcousticPortal {
    pub id: u16,
    pub position: Vec3,
    /// Half-width (`m`) of the corridor/doorway opening; sound hugs the inner corner edge within this radius.
    pub half_width: f32,
    /// When `false` (e.g. a closed bulkhead/blast door!), sound cannot propagate through this portal.
    pub open: bool,
}

impl AcousticPortal {
    #[must_use]
    pub const fn new(id: u16, position: Vec3, half_width: f32) -> Self {
        Self {
            id,
            position,
            half_width,
            open: true,
        }
    }
}

/// Output of [`AcousticPortalGraph::solve_propagation`] for a single 3D emitter -> listener pair.
#[derive(Clone, Debug, PartialEq)]
pub struct AcousticPropagationResult {
    /// Apparent 3D world position from which the sound arrives at the listener (`virtual_pos`),
    /// placed at `path_distance_m` along the final open corridor/portal segment!
    pub apparent_position: Vec3,
    /// True shortest acoustic travel distance (`m`) through open corridors (or Euclidean if sealed).
    pub path_distance_m: f32,
    /// Direct-ray obstruction in `[0.0, 1.0]` (`0.0` = clear line-of-sight, `1.0` = solid wall).
    pub direct_obstruction: f32,
    /// Cumulative corner bend angle (`radians`) summed across all intermediate portals.
    pub total_diffraction_rad: f32,
    /// Resulting 2-pole Butterworth lowpass cutoff frequency (`Hz`).
    pub lowpass_cutoff_hz: f32,
    /// Additional dry-signal transmission/diffraction linear gain (`[0.08, 1.0]`).
    pub dry_transmission_gain: f32,
    /// Recommended tunnel waveguide `reverb_send` (`[0.20, 0.92]`).
    pub reverb_send: f32,
    /// Number of intermediate open portals traversed (`0` = direct LOS or sealed wall).
    pub portal_hops: u8,
    /// True if no direct or portal path exists (completely sealed behind solid walls/closed doors).
    pub sealed: bool,
    /// Ordered 3D polyline `[emitter, ...portals..., listener]` for debug visualization.
    pub waypoints: Vec<Vec3>,
}

/// Portal visibility graph solving real-time corridor diffraction, virtual-source panning, and
/// closed-door rerouting (`AUD-009`).
#[derive(Clone, Debug, Default)]
pub struct AcousticPortalGraph {
    portals: Vec<AcousticPortal>,
    /// Symmetric edge distance matrix (`f32::INFINITY` if blocked by wall).
    adj_dist: Vec<f32>,
    adj_dirty: bool,
}

impl AcousticPortalGraph {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            portals: Vec::new(),
            adj_dist: Vec::new(),
            adj_dirty: false,
        }
    }

    #[must_use]
    pub fn from_portals(mut portals: Vec<AcousticPortal>) -> Self {
        portals.truncate(MAX_ACOUSTIC_PORTALS);
        let n = portals.len();
        Self {
            portals,
            adj_dist: vec![f32::INFINITY; n * n],
            adj_dirty: true,
        }
    }

    pub fn clear(&mut self) {
        self.portals.clear();
        self.adj_dist.clear();
        self.adj_dirty = false;
    }

    #[must_use]
    pub fn portals(&self) -> &[AcousticPortal] {
        &self.portals
    }

    /// Opens or closes a portal by `id` (e.g. when a blast door opens/shuts) without rebuilding wall visibility.
    pub fn set_portal_open(&mut self, portal_id: u16, open: bool) -> bool {
        let mut found = false;
        for p in &mut self.portals {
            if p.id == portal_id {
                p.open = open;
                found = true;
            }
        }
        found
    }

    /// Marks the portal visibility matrix dirty so the next [`Self::solve_propagation`] rebuilds wall LOS.
    pub fn mark_visibility_dirty(&mut self) {
        self.adj_dirty = true;
    }

    /// Recomputes portal-to-portal line-of-sight edges using `ray_blocked(a, b)`.
    pub fn rebuild_visibility<F>(&mut self, ray_blocked: &F)
    where
        F: Fn(Vec3, Vec3) -> bool,
    {
        let n = self.portals.len();
        self.adj_dist.resize(n * n, f32::INFINITY);
        self.adj_dist.fill(f32::INFINITY);
        for i in 0..n {
            self.adj_dist[i * n + i] = 0.0;
            for j in (i + 1)..n {
                let pa = self.portals[i].position;
                let pb = self.portals[j].position;
                if !ray_blocked(pa, pb) {
                    let d = (pb - pa).length().max(0.05);
                    self.adj_dist[i * n + j] = d;
                    self.adj_dist[j * n + i] = d;
                }
            }
        }
        self.adj_dirty = false;
    }

    /// Solves direct + multi-hop portal-diffracted propagation from `emitter_pos` to `listener_pos`.
    #[allow(clippy::too_many_lines)]
    pub fn solve_propagation<F>(
        &mut self,
        listener_pos: Vec3,
        listener_right: Vec3,
        emitter_pos: Vec3,
        ray_blocked: F,
    ) -> AcousticPropagationResult
    where
        F: Fn(Vec3, Vec3) -> bool,
    {
        if self.adj_dirty {
            self.rebuild_visibility(&ray_blocked);
        }

        let direct_vec = emitter_pos - listener_pos;
        let direct_dist = direct_vec.length().max(1e-3);
        let (direct_obs, direct_fc) =
            compute_multi_ray_obstruction(listener_pos, listener_right, emitter_pos, &ray_blocked);

        // Fast path: unobstructed line-of-sight!
        if direct_obs <= 0.15 {
            return AcousticPropagationResult {
                apparent_position: emitter_pos,
                path_distance_m: direct_dist,
                direct_obstruction: direct_obs,
                total_diffraction_rad: 0.0,
                lowpass_cutoff_hz: direct_fc,
                dry_transmission_gain: 1.0 - direct_obs * 0.25,
                reverb_send: 0.30,
                portal_hops: 0,
                sealed: false,
                waypoints: vec![emitter_pos, listener_pos],
            };
        }

        let n = self.portals.len();
        if n > 0 {
            let total_nodes = n + 2;
            let src_node = n;
            let dst_node = n + 1;

            let mut dist = [f32::INFINITY; MAX_ACOUSTIC_PORTALS + 2];
            let mut prev = [usize::MAX; MAX_ACOUSTIC_PORTALS + 2];
            let mut visited = [false; MAX_ACOUSTIC_PORTALS + 2];
            let mut listener_vis = [false; MAX_ACOUSTIC_PORTALS];

            dist[src_node] = 0.0;
            for i in 0..n {
                if !self.portals[i].open {
                    continue;
                }
                let p_pos = self.portals[i].position;
                if !ray_blocked(emitter_pos, p_pos) {
                    dist[i] = (p_pos - emitter_pos).length().max(0.05);
                    prev[i] = src_node;
                }
                listener_vis[i] = !ray_blocked(p_pos, listener_pos);
            }

            for _ in 0..total_nodes {
                let mut best_u = usize::MAX;
                let mut best_d = f32::INFINITY;
                for (u, &du) in dist.iter().enumerate().take(total_nodes) {
                    if !visited[u] && du < best_d {
                        best_d = du;
                        best_u = u;
                    }
                }
                if best_u == usize::MAX || best_u == dst_node {
                    break;
                }
                visited[best_u] = true;

                if best_u < n {
                    for v in 0..n {
                        if !visited[v] && self.portals[v].open {
                            let w = self.adj_dist[best_u * n + v];
                            if w.is_finite() && best_d + w < dist[v] {
                                dist[v] = best_d + w;
                                prev[v] = best_u;
                            }
                        }
                    }
                    if listener_vis[best_u] {
                        let d_to_l = (listener_pos - self.portals[best_u].position)
                            .length()
                            .max(0.05);
                        if best_d + d_to_l < dist[dst_node] {
                            dist[dst_node] = best_d + d_to_l;
                            prev[dst_node] = best_u;
                        }
                    }
                }
            }

            if dist[dst_node].is_finite() && prev[dst_node] < n {
                let mut chain_portals = Vec::with_capacity(8);
                let mut cur = prev[dst_node];
                while cur < n {
                    chain_portals.push(cur);
                    cur = prev[cur];
                }
                chain_portals.reverse();

                let mut pts = Vec::with_capacity(chain_portals.len() + 2);
                pts.push(emitter_pos);
                for &pi in &chain_portals {
                    pts.push(self.portals[pi].position);
                }
                pts.push(listener_pos);

                // Pull intermediate portal points slightly toward their inner corner edge (`half_width * 0.42`).
                for idx in 1..(pts.len() - 1) {
                    let prev_pt = pts[idx - 1];
                    let next_pt = pts[idx + 1];
                    let chord_mid = (prev_pt + next_pt) * 0.5;
                    let pull = chord_mid - pts[idx];
                    let pull_len = pull.length();
                    let max_shift = self.portals[chain_portals[idx - 1]].half_width * 0.42;
                    if pull_len > 1e-3 && max_shift > 0.01 {
                        let candidate = pts[idx] + (pull / pull_len) * pull_len.min(max_shift);
                        if !ray_blocked(prev_pt, candidate) && !ray_blocked(candidate, next_pt) {
                            pts[idx] = candidate;
                        }
                    }
                }

                let mut path_len = 0.0_f32;
                let mut bend_sum = 0.0_f32;
                for seg_i in 0..(pts.len() - 1) {
                    path_len += (pts[seg_i + 1] - pts[seg_i]).length();
                    if seg_i > 0 {
                        let d_in = (pts[seg_i] - pts[seg_i - 1]).normalize_or_zero();
                        let d_out = (pts[seg_i + 1] - pts[seg_i]).normalize_or_zero();
                        let cos_turn = d_in.dot(d_out).clamp(-1.0, 1.0);
                        bend_sum += cos_turn.acos();
                    }
                }
                path_len = path_len.max(direct_dist);

                let last_portal_pt = pts[pts.len() - 2];
                let to_portal = (last_portal_pt - listener_pos).normalize_or_zero();
                let portal_virtual_pos = if to_portal == Vec3::ZERO {
                    emitter_pos
                } else {
                    listener_pos + to_portal * path_len
                };

                let portal_blend = ((direct_obs - 0.15) / 0.75).clamp(0.0, 1.0);
                let apparent_pos = emitter_pos + (portal_virtual_pos - emitter_pos) * portal_blend;
                let eff_dist = direct_dist + (path_len - direct_dist) * portal_blend;

                let norm_bend = (bend_sum / (PI * 0.5)).clamp(0.0, 3.0);
                let diffracted_fc = (18_000.0 / (1.0 + norm_bend * 6.4)).clamp(520.0, 18_000.0);
                let cutoff_hz = direct_fc * (1.0 - portal_blend) + diffracted_fc * portal_blend;

                let diffracted_gain = (1.0 / (1.0 + norm_bend * 0.55)).clamp(0.24, 1.0);
                let dry_gain = (1.0 - direct_obs * 0.35) * (1.0 - portal_blend)
                    + diffracted_gain * portal_blend;
                let reverb_send = (0.32 + 0.18 * (chain_portals.len() as f32) + norm_bend * 0.14)
                    .clamp(0.32, 0.90);

                return AcousticPropagationResult {
                    apparent_position: apparent_pos,
                    path_distance_m: eff_dist,
                    direct_obstruction: direct_obs,
                    total_diffraction_rad: bend_sum * portal_blend,
                    lowpass_cutoff_hz: cutoff_hz,
                    dry_transmission_gain: dry_gain,
                    reverb_send,
                    portal_hops: chain_portals.len().min(15) as u8,
                    sealed: false,
                    waypoints: pts,
                };
            }
        }

        let sealed_fc = 18_000.0 * (280.0_f32 / 18_000.0).powf(direct_obs);
        AcousticPropagationResult {
            apparent_position: emitter_pos,
            path_distance_m: direct_dist * (1.0 + direct_obs * 0.8),
            direct_obstruction: direct_obs,
            total_diffraction_rad: PI,
            lowpass_cutoff_hz: sealed_fc,
            dry_transmission_gain: (1.0 - direct_obs * 0.86).clamp(0.10, 1.0),
            reverb_send: 0.45,
            portal_hops: 0,
            sealed: direct_obs >= 0.85,
            waypoints: vec![emitter_pos, listener_pos],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn portal_graph_diffracts_around_90_degree_tunnel_corner_and_reroutes_on_closed_door() {
        let portals = vec![
            AcousticPortal::new(1, Vec3::new(2.5, 1.5, -1.0), 0.9),
            AcousticPortal::new(2, Vec3::new(-4.0, 1.5, 2.0), 1.2),
            AcousticPortal::new(3, Vec3::new(-4.0, 1.5, -6.0), 1.2),
        ];
        let mut graph = AcousticPortalGraph::from_portals(portals);

        // Solid central stone wall at `z = -1.0` spanning `x in [-2.8, +2.0]`, plus east wall `x > 3.2` at `z = -1.0`,
        // leaving Portal 1 `(2.5, 1.5, -1.0)` and West Tunnel `(-4.0, ...)` as the two corridor openings!
        let blocked = |a: Vec3, b: Vec3| -> bool {
            let dz = b.z - a.z;
            if (a.z - -1.0) * (b.z - -1.0) <= 0.0 && dz.abs() > 1e-5 {
                let t = (-1.0 - a.z) / dz;
                let x_at_wall = a.x + (b.x - a.x) * t;
                return (-2.8..=2.0).contains(&x_at_wall) || x_at_wall >= 3.2;
            }
            false
        };

        let listener = Vec3::new(0.0, 1.5, 4.0);
        let emitter = Vec3::new(0.5, 1.5, -6.0);

        let res_open = graph.solve_propagation(listener, Vec3::X, emitter, blocked);
        assert!(!res_open.sealed);
        assert_eq!(res_open.portal_hops, 1);
        assert!(res_open.apparent_position.x > 0.5);
        assert!(res_open.lowpass_cutoff_hz > 1_800.0 && res_open.lowpass_cutoff_hz < 15_000.0);

        assert!(graph.set_portal_open(1, false));
        let res_detour = graph.solve_propagation(listener, Vec3::X, emitter, blocked);
        assert!(!res_detour.sealed);
        assert_eq!(res_detour.portal_hops, 2);
        assert!(res_detour.apparent_position.x < -1.0);
        assert!(res_detour.path_distance_m > res_open.path_distance_m);
        assert!(res_detour.lowpass_cutoff_hz < res_open.lowpass_cutoff_hz);

        assert!(graph.set_portal_open(2, false));
        let res_sealed = graph.solve_propagation(listener, Vec3::X, emitter, blocked);
        assert!(res_sealed.sealed);
        assert!(res_sealed.lowpass_cutoff_hz < 350.0);
    }
}
