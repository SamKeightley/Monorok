//! 3D Tunnel, Corridor & Doorway Acoustic Portal Graph + Multi-Path Wedge Diffraction (`AUD-009`, `AUD-010`).
//!
//! Models physical sound propagation around corridor corners, T-junctions, and doorways inspired by
//! Kouyoumjian–Pathak Uniform Theory of Diffraction (UTD), Gerzon energy-vector multi-path panning,
//! and frequency-dependent acoustic material transmission:
//! - Direct 5-ray line-of-sight probe (`compute_multi_ray_obstruction`).
//! - Multi-hop Dijkstra over portal visibility edges solving **Top-K (`K = 3`)** distinct open
//!   corridor mouths simultaneously, eliminating centerline left/right panning flips in symmetric
//!   tunnel complexes while producing physical binaural `stereo_spread` wrap!
//! - Automatic zero-authoring `AcousticPortal` extraction from static wall `Aabb` colliders.
//! - Frequency-dependent material transmission (`Stone`, `Metal`, `Glass`, `Wood`, `Velvet`,
//!   `Water`, `Snow`) and speed-of-sound arrival delay (`path_distance_m / 343.0 m/s`).

use std::f32::consts::PI;

use monorok_core::Vec3;

use crate::{compute_multi_ray_obstruction, SPEED_OF_SOUND_MPS};

/// Maximum number of portals supported in a single level's [`AcousticPortalGraph`].
pub const MAX_ACOUSTIC_PORTALS: usize = 64;

/// Physical surface acoustic material governing Sabine reverb absorption, wall occlusion
/// transmission cutoff, and 4-mode resonant modal impact synthesis (`AUD-010`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum AcousticMaterial {
    #[default]
    Stone = 0,
    Metal = 1,
    Glass = 2,
    Wood = 3,
    Velvet = 4,
    Water = 5,
    Snow = 6,
}

impl AcousticMaterial {
    /// Broadband Sabine energy absorption coefficient `alpha` in `[0.02, 0.95]`.
    #[must_use]
    pub const fn absorption_coeff(self) -> f32 {
        match self {
            Self::Metal => 0.04,
            Self::Water => 0.05,
            Self::Stone => 0.07,
            Self::Glass => 0.12,
            Self::Wood => 0.22,
            Self::Velvet => 0.68,
            Self::Snow => 0.84,
        }
    }

    /// Lowpass cutoff frequency (`Hz`) when sound transmits straight through a sealed partition of this material.
    #[must_use]
    pub const fn transmission_cutoff_hz(self) -> f32 {
        match self {
            Self::Metal => 190.0,
            Self::Stone => 280.0,
            Self::Snow => 360.0,
            Self::Water => 480.0,
            Self::Wood => 820.0,
            Self::Velvet => 1_150.0,
            Self::Glass => 1_680.0,
        }
    }

    /// Minimum linear dry transmission gain through a fully sealed barrier of this material.
    #[must_use]
    pub const fn transmission_floor_gain(self) -> f32 {
        match self {
            Self::Metal => 0.06,
            Self::Snow => 0.08,
            Self::Stone => 0.10,
            Self::Water => 0.14,
            Self::Wood => 0.18,
            Self::Velvet => 0.22,
            Self::Glass => 0.28,
        }
    }

    /// Returns 4 physical modal resonators `(freq_hz, decay_per_sec, relative_amp)` for procedural impact synthesis.
    #[must_use]
    pub const fn modal_modes(self) -> [(f32, f32, f32); 4] {
        match self {
            Self::Stone => [
                (112.0, 26.0, 0.58),
                (238.0, 34.0, 0.28),
                (490.0, 48.0, 0.14),
                (1_180.0, 75.0, 0.08),
            ],
            Self::Metal => [
                (310.0, 7.5, 0.44),
                (685.0, 9.5, 0.34),
                (1_490.0, 13.0, 0.26),
                (2_860.0, 18.0, 0.18),
            ],
            Self::Glass => [
                (1_180.0, 10.5, 0.46),
                (2_420.0, 14.0, 0.34),
                (3_960.0, 19.0, 0.22),
                (6_120.0, 26.0, 0.14),
            ],
            Self::Wood => [
                (165.0, 28.0, 0.55),
                (340.0, 38.0, 0.32),
                (710.0, 52.0, 0.16),
                (1_420.0, 80.0, 0.07),
            ],
            Self::Velvet => [
                (82.0, 42.0, 0.65),
                (155.0, 58.0, 0.25),
                (290.0, 85.0, 0.08),
                (520.0, 110.0, 0.03),
            ],
            Self::Water => [
                (260.0, 22.0, 0.42),
                (590.0, 26.0, 0.34),
                (1_080.0, 32.0, 0.24),
                (1_950.0, 40.0, 0.16),
            ],
            Self::Snow => [
                (135.0, 38.0, 0.48),
                (420.0, 55.0, 0.24),
                (1_650.0, 68.0, 0.22),
                (3_400.0, 82.0, 0.18),
            ],
        }
    }
}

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

/// Automatically extracts [`AcousticPortal`] doorway and corridor corner apertures from static
/// wall `Aabb`s `(min, max)` within `[bounds_min, bounds_max]` with zero manual authoring (`AUD-010`).
#[must_use]
pub fn extract_portals_from_wall_aabbs(
    bounds_min: Vec3,
    bounds_max: Vec3,
    wall_aabbs: &[(Vec3, Vec3)],
    eye_height_m: f32,
) -> Vec<AcousticPortal> {
    let point_in_any_wall = |p: Vec3, pad: f32| -> bool {
        wall_aabbs.iter().any(|&(wmin, wmax)| {
            p.x >= wmin.x - pad
                && p.x <= wmax.x + pad
                && p.y >= wmin.y - 0.1
                && p.y <= wmax.y + 0.1
                && p.z >= wmin.z - pad
                && p.z <= wmax.z + pad
        })
    };

    let horiz_clearance = |p: Vec3| -> f32 {
        let mut min_d = 2.4_f32;
        for &(wmin, wmax) in wall_aabbs {
            if eye_height_m < wmin.y - 0.2 || eye_height_m > wmax.y + 0.2 {
                continue;
            }
            let cx = p.x.clamp(wmin.x, wmax.x);
            let cz = p.z.clamp(wmin.z, wmax.z);
            let dx = p.x - cx;
            let dz = p.z - cz;
            min_d = min_d.min((dx * dx + dz * dz).sqrt());
        }
        min_d
    };

    let offset = 0.95_f32;
    let mut raw_candidates: Vec<(Vec3, f32)> = Vec::new();
    for &(wmin, wmax) in wall_aabbs {
        if wmax.y < eye_height_m || (wmax.y - wmin.y) < 1.2 {
            continue;
        }
        // Skip huge perimeter walls whose spans cover almost the whole level bounds.
        let sx = wmax.x - wmin.x;
        let sz = wmax.z - wmin.z;
        if sx > (bounds_max.x - bounds_min.x) * 0.85 || sz > (bounds_max.z - bounds_min.z) * 0.85 {
            continue;
        }

        let corners = [
            Vec3::new(wmin.x - offset, eye_height_m, wmin.z - offset),
            Vec3::new(wmin.x - offset, eye_height_m, wmax.z + offset),
            Vec3::new(wmax.x + offset, eye_height_m, wmin.z - offset),
            Vec3::new(wmax.x + offset, eye_height_m, wmax.z + offset),
        ];
        for c in corners {
            if c.x <= bounds_min.x + 0.5
                || c.x >= bounds_max.x - 0.5
                || c.z <= bounds_min.z + 0.5
                || c.z >= bounds_max.z - 0.5
            {
                continue;
            }
            if point_in_any_wall(c, 0.35) {
                continue;
            }
            let clr = horiz_clearance(c);
            if clr >= 0.42 {
                raw_candidates.push((c, clr.clamp(0.45, 1.75)));
            }
        }
    }

    // Deduplicate nearby corner candidates within `2.1 m`, merging into centered doorway apertures.
    let mut merged: Vec<AcousticPortal> = Vec::new();
    for (pos, hw) in raw_candidates {
        if let Some(existing) = merged
            .iter_mut()
            .find(|p| (p.position - pos).length_sq() < 2.1 * 2.1)
        {
            let mid = (existing.position + pos) * 0.5;
            if !point_in_any_wall(mid, 0.30) {
                existing.position = mid;
                existing.half_width = existing.half_width.max(hw);
            } else if hw > existing.half_width {
                existing.position = pos;
                existing.half_width = hw;
            }
        } else if merged.len() < MAX_ACOUSTIC_PORTALS {
            let next_id = (merged.len() as u16).saturating_add(100);
            merged.push(AcousticPortal::new(next_id, pos, hw));
        }
    }
    merged
}

/// Output of [`AcousticPortalGraph::solve_propagation`] for a single 3D emitter -> listener pair.
#[derive(Clone, Debug, PartialEq)]
pub struct AcousticPropagationResult {
    /// Energy-weighted apparent 3D world position from which the sound arrives at the listener.
    pub apparent_position: Vec3,
    /// Optional 2nd-strongest corridor arrival position when sound wraps around multiple paths (`AUD-010`).
    pub secondary_apparent_position: Option<Vec3>,
    /// True shortest acoustic travel distance (`m`) through open corridors (or Euclidean if sealed).
    pub path_distance_m: f32,
    /// Physical speed-of-sound propagation delay in milliseconds (`path_distance_m / 343.0 * 1000.0`).
    pub arrival_delay_ms: f32,
    /// Gerzon energy-vector binaural stereo spread in `[0.0, 0.88]` (`> 0` when dual corridors wrap both ears!).
    pub stereo_spread: f32,
    /// Direct-ray obstruction in `[0.0, 1.0]` (`0.0` = clear line-of-sight, `1.0` = solid wall).
    pub direct_obstruction: f32,
    /// Cumulative corner bend angle (`radians`) summed across the primary portal chain.
    pub total_diffraction_rad: f32,
    /// Resulting 2-pole Butterworth lowpass cutoff frequency (`Hz`).
    pub lowpass_cutoff_hz: f32,
    /// Additional dry-signal transmission/diffraction linear gain (`[0.06, 1.0]`).
    pub dry_transmission_gain: f32,
    /// Recommended tunnel waveguide `reverb_send` (`[0.20, 0.92]`).
    pub reverb_send: f32,
    /// Number of intermediate open portals traversed along primary path (`0` = direct LOS or sealed wall).
    pub portal_hops: u8,
    /// Count of distinct open portal corridors delivering acoustic energy (`0..=3`).
    pub multi_path_count: u8,
    /// True if no direct or portal path exists (completely sealed behind solid walls/closed doors).
    pub sealed: bool,
    /// Ordered 3D polyline `[emitter, ...portals..., listener]` for debug visualization.
    pub waypoints: Vec<Vec3>,
}

#[derive(Clone, Debug)]
struct CandidatePath {
    arrival_dir: Vec3,
    virtual_pos: Vec3,
    path_len: f32,
    bend_sum: f32,
    diffracted_fc: f32,
    diffracted_gain: f32,
    hops: usize,
    waypoints: Vec<Vec3>,
}

/// Portal visibility graph solving real-time Top-K multi-path corridor diffraction, virtual-source
/// panning, stereo spread, and closed-door rerouting (`AUD-009`, `AUD-010`).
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

    /// Solves direct + Top-K multi-hop portal-diffracted propagation assuming stone walls.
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
        self.solve_propagation_with_material(
            listener_pos,
            listener_right,
            emitter_pos,
            AcousticMaterial::Stone,
            ray_blocked,
        )
    }

    /// Solves direct + Top-K (`K = 3`) multi-path portal-diffracted propagation with material-aware
    /// wall transmission (`AUD-009`, `AUD-010`).
    #[allow(clippy::too_many_lines)]
    pub fn solve_propagation_with_material<F>(
        &mut self,
        listener_pos: Vec3,
        listener_right: Vec3,
        emitter_pos: Vec3,
        barrier_material: AcousticMaterial,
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
                secondary_apparent_position: None,
                path_distance_m: direct_dist,
                arrival_delay_ms: (direct_dist / SPEED_OF_SOUND_MPS) * 1_000.0,
                stereo_spread: 0.0,
                direct_obstruction: direct_obs,
                total_diffraction_rad: 0.0,
                lowpass_cutoff_hz: direct_fc,
                dry_transmission_gain: 1.0 - direct_obs * 0.25,
                reverb_send: 0.30,
                portal_hops: 0,
                multi_path_count: 1,
                sealed: false,
                waypoints: vec![emitter_pos, listener_pos],
            };
        }

        let n = self.portals.len();
        if n > 0 {
            let src_node = n;
            let mut dist = [f32::INFINITY; MAX_ACOUSTIC_PORTALS + 1];
            let mut prev = [usize::MAX; MAX_ACOUSTIC_PORTALS + 1];
            let mut visited = [false; MAX_ACOUSTIC_PORTALS + 1];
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

            // Full Dijkstra over `0..=src_node` so every listener-visible portal mouth knows its shortest upstream route!
            for _ in 0..=n {
                let mut best_u = usize::MAX;
                let mut best_d = f32::INFINITY;
                for (u, &du) in dist.iter().enumerate().take(n + 1) {
                    if !visited[u] && du < best_d {
                        best_d = du;
                        best_u = u;
                    }
                }
                if best_u == usize::MAX {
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
                }
            }

            // Collect all reachable listener-visible mouths `(mouth_idx, raw_total_dist)`.
            let mut mouths: Vec<(usize, f32)> = Vec::new();
            for p_idx in 0..n {
                if listener_vis[p_idx] && dist[p_idx].is_finite() && prev[p_idx] <= src_node {
                    let d_to_l = (listener_pos - self.portals[p_idx].position)
                        .length()
                        .max(0.05);
                    mouths.push((p_idx, dist[p_idx] + d_to_l));
                }
            }
            mouths.sort_by(|a, b| a.1.total_cmp(&b.1));

            // Reconstruct & inner-wedge-pull up to `K = 3` angularly distinct corridor arrival paths!
            let mut top_paths: Vec<CandidatePath> = Vec::with_capacity(3);
            for (mouth_idx, _) in mouths {
                let mut chain_portals = Vec::with_capacity(8);
                let mut cur = mouth_idx;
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

                let last_portal_pt = pts[pts.len() - 2];
                let to_portal = (last_portal_pt - listener_pos).normalize_or_zero();
                let arrival_dir = if to_portal == Vec3::ZERO {
                    direct_vec / direct_dist
                } else {
                    to_portal
                };

                // Skip collinear portals along an already-selected corridor (`< 28 deg` apart).
                if top_paths
                    .iter()
                    .any(|existing| existing.arrival_dir.dot(arrival_dir) > 0.88)
                {
                    continue;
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

                let norm_bend = (bend_sum / (PI * 0.5)).clamp(0.0, 3.0);
                let diffracted_fc = (18_000.0 / (1.0 + norm_bend * 6.4)).clamp(520.0, 18_000.0);
                let diffracted_gain = (1.0 / (1.0 + norm_bend * 0.55)).clamp(0.24, 1.0);
                let virtual_pos = listener_pos + arrival_dir * path_len;

                top_paths.push(CandidatePath {
                    arrival_dir,
                    virtual_pos,
                    path_len,
                    bend_sum,
                    diffracted_fc,
                    diffracted_gain,
                    hops: chain_portals.len(),
                    waypoints: pts,
                });
                if top_paths.len() >= 3 {
                    break;
                }
            }

            if !top_paths.is_empty() {
                top_paths.sort_by(|a, b| a.path_len.total_cmp(&b.path_len));
                let primary_len = top_paths[0].path_len;

                // Gerzon energy-weighted multi-corridor resultant vector: eliminates centerline L/R flips
                // AND derives physical binaural `stereo_spread` when multiple corridors arrive together!
                let mut energy_vec = Vec3::ZERO;
                let mut weight_sum = 0.0_f32;
                let mut weighted_fc = 0.0_f32;
                let mut incoherent_power = 0.0_f32;

                for cp in &top_paths {
                    let delta_d = (cp.path_len - primary_len).max(0.0);
                    // Paths within ~6m (`~17ms` Haas fusion window) fuse into apparent image & spread!
                    let dist_weight = (-delta_d * 0.45).exp();
                    let energy_w = cp.diffracted_gain * cp.diffracted_gain * dist_weight;
                    energy_vec += cp.arrival_dir * energy_w;
                    weighted_fc += cp.diffracted_fc * energy_w;
                    incoherent_power +=
                        cp.diffracted_gain * cp.diffracted_gain * (-delta_d * 0.18).exp();
                    weight_sum += energy_w;
                }

                let portal_blend = ((direct_obs - 0.15) / 0.75).clamp(0.0, 1.0);
                let resultant = if weight_sum > 1e-6 {
                    energy_vec / weight_sum
                } else {
                    top_paths[0].arrival_dir
                };
                let resultant_mag = resultant.length().clamp(0.0, 1.0);
                let fused_dir = if resultant_mag > 1e-3 {
                    resultant / resultant_mag
                } else {
                    (emitter_pos - listener_pos).normalize_or_zero()
                };

                let spread_raw = if top_paths.len() > 1 {
                    ((1.0 - resultant_mag) * 1.35).clamp(0.0, 0.88)
                } else {
                    0.0
                };
                let stereo_spread = spread_raw * portal_blend;

                let portal_virtual_pos = listener_pos + fused_dir * primary_len;
                let apparent_pos = emitter_pos + (portal_virtual_pos - emitter_pos) * portal_blend;
                let secondary_pos = top_paths.get(1).map(|s| s.virtual_pos);
                let eff_dist = direct_dist + (primary_len - direct_dist) * portal_blend;

                let blended_diff_fc = if weight_sum > 1e-6 {
                    weighted_fc / weight_sum
                } else {
                    top_paths[0].diffracted_fc
                };
                let cutoff_hz = direct_fc * (1.0 - portal_blend) + blended_diff_fc * portal_blend;

                let combined_diff_gain = incoherent_power.sqrt().clamp(0.24, 1.12).min(1.0);
                let dry_gain = (1.0 - direct_obs * 0.35) * (1.0 - portal_blend)
                    + combined_diff_gain * portal_blend;

                let norm_bend = (top_paths[0].bend_sum / (PI * 0.5)).clamp(0.0, 3.0);
                let multi_bonus = (top_paths.len().saturating_sub(1) as f32) * 0.08;
                let reverb_send =
                    (0.32 + 0.18 * (top_paths[0].hops as f32) + norm_bend * 0.14 + multi_bonus)
                        .clamp(0.32, 0.92);

                return AcousticPropagationResult {
                    apparent_position: apparent_pos,
                    secondary_apparent_position: secondary_pos,
                    path_distance_m: eff_dist,
                    arrival_delay_ms: (eff_dist / SPEED_OF_SOUND_MPS) * 1_000.0,
                    stereo_spread,
                    direct_obstruction: direct_obs,
                    total_diffraction_rad: top_paths[0].bend_sum * portal_blend,
                    lowpass_cutoff_hz: cutoff_hz,
                    dry_transmission_gain: dry_gain,
                    reverb_send,
                    portal_hops: top_paths[0].hops.min(15) as u8,
                    multi_path_count: top_paths.len() as u8,
                    sealed: false,
                    waypoints: top_paths.swap_remove(0).waypoints,
                };
            }
        }

        let mat_fc = barrier_material.transmission_cutoff_hz();
        let sealed_fc = 18_000.0 * (mat_fc / 18_000.0).powf(direct_obs);
        let floor_g = barrier_material.transmission_floor_gain();
        let eff_dist = direct_dist * (1.0 + direct_obs * 0.8);
        AcousticPropagationResult {
            apparent_position: emitter_pos,
            secondary_apparent_position: None,
            path_distance_m: eff_dist,
            arrival_delay_ms: (eff_dist / SPEED_OF_SOUND_MPS) * 1_000.0,
            stereo_spread: 0.0,
            direct_obstruction: direct_obs,
            total_diffraction_rad: PI,
            lowpass_cutoff_hz: sealed_fc,
            dry_transmission_gain: (1.0 - direct_obs * (1.0 - floor_g)).clamp(floor_g, 1.0),
            reverb_send: 0.45,
            portal_hops: 0,
            multi_path_count: 0,
            sealed: direct_obs >= 0.85,
            waypoints: vec![emitter_pos, listener_pos],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn segment_hits_wall_z0_except_gap(a: Vec3, b: Vec3, gap_min_x: f32, gap_max_x: f32) -> bool {
        if (a.z < 0.0 && b.z > 0.0) || (a.z > 0.0 && b.z < 0.0) {
            let t = (0.0 - a.z) / (b.z - a.z);
            let x_cross = a.x + (b.x - a.x) * t;
            return !(gap_min_x..=gap_max_x).contains(&x_cross);
        }
        false
    }

    #[test]
    fn portal_graph_diffracts_sound_around_corner_and_reroutes_when_door_closes() {
        let mut graph = AcousticPortalGraph::from_portals(vec![
            AcousticPortal::new(1, Vec3::new(0.0, 1.5, 0.0), 1.0), // Center door (`x in [-1, 1]`)
            AcousticPortal::new(2, Vec3::new(-6.0, 1.5, 0.0), 1.2), // West open tunnel (`x in [-7.5, -4.5]`)
        ]);

        let listener = Vec3::new(0.0, 1.5, 5.0);
        let emitter = Vec3::new(0.0, 1.5, -6.0);

        // 1. Center door OPEN: direct sight through `x = 0` gap (`portal_hops == 0`, `cutoff == 18 kHz`).
        let open_res = graph.solve_propagation(listener, Vec3::X, emitter, |a, b| {
            segment_hits_wall_z0_except_gap(a, b, -1.0, 1.0)
                && segment_hits_wall_z0_except_gap(a, b, -7.5, -4.5)
        });
        assert_eq!(open_res.portal_hops, 0);
        assert!(!open_res.sealed);
        assert!(open_res.lowpass_cutoff_hz > 15_000.0);

        // 2. Center door SHUT (`set_portal_open(1, false)` + wall now blocks `[-1, 1]`):
        assert!(graph.set_portal_open(1, false));
        graph.mark_visibility_dirty();
        let rerouted = graph.solve_propagation(listener, Vec3::X, emitter, |a, b| {
            segment_hits_wall_z0_except_gap(a, b, -7.5, -4.5)
        });
        assert_eq!(rerouted.portal_hops, 1);
        assert!(!rerouted.sealed);
        assert!(rerouted.apparent_position.x < -3.0);
        assert!(rerouted.path_distance_m > 14.0);
        assert!(rerouted.arrival_delay_ms > 40.0);
        assert!(
            rerouted.lowpass_cutoff_hz > 1_200.0 && rerouted.lowpass_cutoff_hz < 9_000.0,
            "cutoff={}",
            rerouted.lowpass_cutoff_hz
        );

        // 3. West tunnel ALSO shut -> completely sealed behind solid stone (`sealed == true`, `< 350 Hz`)!
        assert!(graph.set_portal_open(2, false));
        let sealed = graph.solve_propagation(listener, Vec3::X, emitter, |_, _| true);
        assert!(sealed.sealed);
        assert!(sealed.lowpass_cutoff_hz < 350.0);
    }

    #[test]
    fn symmetric_dual_corridors_produce_stereo_spread_without_centerline_pan_flip() {
        let mut graph = AcousticPortalGraph::from_portals(vec![
            AcousticPortal::new(1, Vec3::new(-5.5, 1.5, 0.0), 1.2),
            AcousticPortal::new(2, Vec3::new(5.5, 1.5, 0.0), 1.2),
        ]);
        let emitter = Vec3::new(0.0, 1.5, -6.0);
        let wall_check = |a: Vec3, b: Vec3| {
            segment_hits_wall_z0_except_gap(a, b, -7.0, -4.0)
                && segment_hits_wall_z0_except_gap(a, b, 4.0, 7.0)
        };

        let left_step =
            graph.solve_propagation(Vec3::new(-0.08, 1.5, 5.0), Vec3::X, emitter, wall_check);
        let right_step =
            graph.solve_propagation(Vec3::new(0.08, 1.5, 5.0), Vec3::X, emitter, wall_check);

        assert_eq!(left_step.multi_path_count, 2);
        assert!(left_step.secondary_apparent_position.is_some());
        assert!(
            left_step.stereo_spread > 0.30,
            "spread={}",
            left_step.stereo_spread
        );
        // Stepping 16 cm across centerline moves apparent X smoothly (< 1.2m) instead of snapping 11m (-5.5 -> +5.5)!
        assert!(
            (right_step.apparent_position.x - left_step.apparent_position.x).abs() < 1.5,
            "left_x={} right_x={}",
            left_step.apparent_position.x,
            right_step.apparent_position.x
        );
    }

    #[test]
    fn auto_portal_extraction_and_material_transmission_work() {
        let walls = vec![
            (Vec3::new(-4.5, 0.0, -4.0), Vec3::new(-1.5, 3.6, 4.0)),
            (Vec3::new(1.5, 0.0, -4.0), Vec3::new(4.5, 3.6, 4.0)),
        ];
        let auto_portals = extract_portals_from_wall_aabbs(
            Vec3::new(-9.0, 0.0, -10.0),
            Vec3::new(9.0, 4.0, 10.0),
            &walls,
            1.5,
        );
        assert!(auto_portals.len() >= 4, "portals={}", auto_portals.len());

        let mut g = AcousticPortalGraph::new();
        let stone = g.solve_propagation_with_material(
            Vec3::ZERO,
            Vec3::X,
            Vec3::new(0.0, 0.0, -5.0),
            AcousticMaterial::Stone,
            |_, _| true,
        );
        let glass = g.solve_propagation_with_material(
            Vec3::ZERO,
            Vec3::X,
            Vec3::new(0.0, 0.0, -5.0),
            AcousticMaterial::Glass,
            |_, _| true,
        );
        assert!(glass.lowpass_cutoff_hz > stone.lowpass_cutoff_hz * 3.0);
        assert!(glass.dry_transmission_gain > stone.dry_transmission_gain);
    }
}
