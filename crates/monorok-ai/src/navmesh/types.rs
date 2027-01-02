//! Navigation mesh data types, acoustic portals, off-mesh links, and reusable A* scratchpad.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use monorok_core::Vec3;
use monorok_physics::Aabb;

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

/// Walkable convex triangle polygon inside a [`super::NavMesh`].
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

/// Cap on doorway apertures returned by [`super::NavMesh::extract_acoustic_portals`].
pub const MAX_NAV_ACOUSTIC_APERTURES: usize = 64;

/// Doorway or corridor-corner aperture extracted from a [`super::NavMesh`].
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
    pub(super) g_scores: Vec<f32>,
    pub(super) came_from: Vec<Option<(u32, StepEdge)>>,
    pub(super) seen_gen: Vec<u32>,
    pub(super) closed_gen: Vec<u32>,
    pub(super) cur_gen: u32,
    pub(super) open: BinaryHeap<AStarNode>,
    pub(super) rev_steps: Vec<(u32, Option<StepEdge>)>,
    pub(super) seg_portals: Vec<(Vec3, Vec3)>,
    pub(super) funnel_portals: Vec<(Vec3, Vec3)>,
    pub(super) funnel_pts: Vec<Vec3>,
    /// Prefix-sum heads of off-mesh links keyed by source polygon (fallback when `off_mesh_links`
    /// is mutated directly without calling `rebuild_off_mesh_index`).
    pub(super) link_heads: Vec<u32>,
    /// Exclusive end offsets paired with [`Self::link_heads`].
    pub(super) link_ends: Vec<u32>,
    pub(super) link_cursor: Vec<u32>,
    pub(super) link_ids: Vec<u32>,
    /// `1` when the link is traversed from `from_poly` toward `to_poly`.
    pub(super) link_forward: Vec<u8>,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct AStarNode {
    pub(super) poly_id: u32,
    pub(super) f_score_bits: u32,
    pub(super) g_score: f32,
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
pub(super) enum StepEdge {
    Portal { edge_idx: usize },
    OffMesh { link_idx: usize, forward: bool },
}
