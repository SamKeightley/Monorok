//! Scalable lighting, Spherical Harmonics irradiance probes (`REN-L03`), 3D clustered froxel
//! light grids (`REN-M04`), clipmap Virtual Shadow Map dirty-page caching (`REN-M05`), runtime
//! quality scalars (`REN-006`), histogram auto-exposure (`REN-M07`), AgX/ACES tonemapping
//! (`REN-004`), and Rayleigh/Mie sky + aerial height fog (`REN-M08`).

use std::collections::BTreeMap;

use monorok_core::Vec3;

// ============================================================================
// Runtime Quality Scalars & Display Mapping (`REN-004`, `REN-006`)
// ============================================================================

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TonemapOperator {
    #[default]
    AgX,
    AcesFitted,
}

/// Live-adjustable rendering quality scalars that apply without recreating the window (`REN-006`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RenderQualitySettings {
    pub internal_resolution_scale: f32,
    pub vsm_physical_page_budget: u32,
    pub shadow_cascade_count: u8,
    pub gi_rays_per_pixel: u8,
    pub tonemap_operator: TonemapOperator,
}

impl Default for RenderQualitySettings {
    fn default() -> Self {
        Self {
            internal_resolution_scale: 1.0,
            vsm_physical_page_budget: 2_048,
            shadow_cascade_count: 4,
            gi_rays_per_pixel: 2,
            tonemap_operator: TonemapOperator::AgX,
        }
    }
}

impl RenderQualitySettings {
    /// Computes internal render width and height clamped to `[0.25, 2.0]` scale (`REN-006`).
    #[must_use]
    pub fn scaled_render_extent(&self, display_width: u32, display_height: u32) -> (u32, u32) {
        let s = self.internal_resolution_scale.clamp(0.25, 2.0);
        let w = ((display_width as f32) * s).round().max(1.0) as u32;
        let h = ((display_height as f32) * s).round().max(1.0) as u32;
        (w, h)
    }
}

/// Evaluates neutral filmic `AgX` or Stephen Hill ACES-fitted display mapping (`REN-004`).
#[must_use]
pub fn apply_tonemap(linear_hdr: Vec3, exposure_ev100: f32, op: TonemapOperator) -> Vec3 {
    let scale = (-exposure_ev100).exp2();
    let x = (linear_hdr * scale).max(Vec3::ZERO);
    let map_channel = |c: f32| match op {
        TonemapOperator::AgX => {
            let log_enc = ((c + 1e-5).log2() + 10.0).clamp(0.0, 16.5) / 16.5;
            let x2 = log_enc * log_enc;
            let x4 = x2 * x2;
            (15.5 * x4 * x2 - 40.14 * x4 * log_enc + 31.96 * x4 - 6.868 * x2 * log_enc
                + 0.4298 * x2
                + 0.1191 * log_enc
                - 0.00232)
                .clamp(0.0, 1.0)
        }
        TonemapOperator::AcesFitted => {
            let num = c * (c + 0.024_578_6) - 0.000_090_537;
            let den = c * (0.983_729 * c + 0.432_951) + 0.238_081;
            (num / den.max(1e-6)).clamp(0.0, 1.0)
        }
    };
    Vec3::new(map_channel(x.x), map_channel(x.y), map_channel(x.z))
}

/// Computes physical camera EV100 auto-exposure from scene luminance samples (`REN-M07`).
#[must_use]
pub fn compute_auto_exposure_ev100(luminance_cd_m2: &[f32]) -> f32 {
    if luminance_cd_m2.is_empty() {
        return 10.0;
    }
    let mut sorted: Vec<f32> = luminance_cd_m2
        .iter()
        .copied()
        .map(|l| l.max(1e-4))
        .collect();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let lo = sorted.len() / 10;
    let hi = ((sorted.len() * 9) / 10).max(lo + 1).min(sorted.len());
    let trimmed = &sorted[lo..hi];
    let avg_log2: f32 = trimmed.iter().map(|l| l.log2()).sum::<f32>() / (trimmed.len() as f32);
    // Standard ISO 100 calibration: EV100 = log2(L_avg * 100 / 12.5) = log2(L_avg) + 3.0.
    (avg_log2 + 3.0).clamp(-4.0, 20.0)
}

/// Framerate-independent asymmetric eye-adaptation smoother (`REN-M07`): adapts rapidly when
/// stepping into bright sunlight (`speed_brighten`, cone response) and gradually when entering
/// dark interiors (`speed_darken`, rod response).
#[must_use]
pub fn adapt_exposure_ev100_temporal(
    current_ev100: f32,
    target_ev100: f32,
    speed_brighten: f32,
    speed_darken: f32,
    dt_seconds: f32,
) -> f32 {
    let target = target_ev100.clamp(-4.0, 20.0);
    let current = current_ev100.clamp(-4.0, 20.0);
    let rate = if target >= current {
        speed_brighten.max(0.05)
    } else {
        speed_darken.max(0.05)
    };
    let alpha = 1.0 - (-rate * dt_seconds.max(0.0)).exp();
    (current + (target - current) * alpha).clamp(-4.0, 20.0)
}

/// Evaluates Rayleigh/Mie sky radiance and exponential height fog (`REN-M08`).
#[must_use]
pub fn evaluate_sky_and_aerial_fog(
    view_dir: Vec3,
    sun_dir: Vec3,
    distance_m: f32,
    height_m: f32,
    fog_density: f32,
) -> Vec3 {
    let v = view_dir.normalize_or_zero();
    let s = sun_dir.normalize_or_zero();
    let zenith = Vec3::new(0.08, 0.22, 0.58);
    let horizon = Vec3::new(0.42, 0.56, 0.78);
    let horizon_t = (1.0 - v.y.abs()).clamp(0.0, 1.0);
    let mie = v.dot(-s).max(0.0).powi(16);
    let sky =
        zenith.lerp(horizon, horizon_t * horizon_t) + Vec3::new(1.0, 0.86, 0.65) * (mie * 3.5);

    let height_atten = (-0.05 * height_m.max(0.0)).exp();
    let optical_depth = fog_density.max(0.0) * height_atten * distance_m.max(0.0);
    let fog_inscatter = 1.0 - (-optical_depth).exp();
    sky.lerp(horizon * 0.9, fog_inscatter)
}

// ============================================================================
// Baked 9-Coefficient Spherical Harmonics Irradiance Probes (`REN-L03`)
// ============================================================================

/// L2 (9-band RGB) Ramamoorthi-Hanrahan Spherical Harmonics diffuse irradiance probe (`REN-L03`).
#[derive(Clone, Debug, PartialEq)]
pub struct ShProbe9 {
    pub coeffs: [Vec3; 9],
}

impl Default for ShProbe9 {
    fn default() -> Self {
        Self {
            coeffs: [Vec3::ZERO; 9],
        }
    }
}

impl ShProbe9 {
    /// Projects a directional light `(direction_to_light, illuminance_rgb)` into L2 SH (`REN-L03`).
    pub fn accumulate_directional(&mut self, dir_to_light: Vec3, radiance: Vec3) {
        let d = dir_to_light.normalize_or_zero();
        let basis = Self::sh_cosine_lobe_basis(d);
        for (slot, b) in self.coeffs.iter_mut().zip(basis.iter()) {
            *slot += radiance * *b;
        }
    }

    /// Evaluates diffuse irradiance for surface normal `n` (`REN-L03`).
    #[must_use]
    pub fn evaluate_irradiance(&self, normal: Vec3) -> Vec3 {
        let n = normal.normalize_or_zero();
        let y = Self::sh_basis(n);
        let mut sum = Vec3::ZERO;
        for (c, b) in self.coeffs.iter().zip(y.iter()) {
            sum += *c * *b;
        }
        sum.max(Vec3::ZERO)
    }

    fn sh_basis(d: Vec3) -> [f32; 9] {
        [
            0.282_095,
            0.488_603 * d.y,
            0.488_603 * d.z,
            0.488_603 * d.x,
            1.092_548 * d.x * d.y,
            1.092_548 * d.y * d.z,
            0.315_392 * (3.0 * d.z * d.z - 1.0),
            1.092_548 * d.x * d.z,
            0.546_274 * (d.x * d.x - d.y * d.y),
        ]
    }

    fn sh_cosine_lobe_basis(d: Vec3) -> [f32; 9] {
        let b = Self::sh_basis(d);
        let a0 = std::f32::consts::PI;
        let a1 = 2.0 * std::f32::consts::PI / 3.0;
        let a2 = std::f32::consts::PI / 4.0;
        [
            b[0] * a0,
            b[1] * a1,
            b[2] * a1,
            b[3] * a1,
            b[4] * a2,
            b[5] * a2,
            b[6] * a2,
            b[7] * a2,
            b[8] * a2,
        ]
    }
}

// ============================================================================
// 3D Clustered Froxel Punctual Light Grid (`REN-M04`)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PunctualLight {
    pub view_space_pos: Vec3,
    pub radius_m: f32,
    pub lumens: f32,
}

/// 3D `(tiles_x * tiles_y * depth_slices)` clustered light list for `Modern` & `Lite` PBR (`REN-M04`).
#[derive(Clone, Debug)]
pub struct ClusteredLightGrid {
    pub tiles_x: u32,
    pub tiles_y: u32,
    pub depth_slices: u32,
    pub z_near: f32,
    pub z_far: f32,
    clusters: Vec<Vec<u16>>,
}

impl ClusteredLightGrid {
    #[must_use]
    pub fn new(tiles_x: u32, tiles_y: u32, depth_slices: u32, z_near: f32, z_far: f32) -> Self {
        let total = (tiles_x.max(1) * tiles_y.max(1) * depth_slices.max(1)) as usize;
        Self {
            tiles_x: tiles_x.max(1),
            tiles_y: tiles_y.max(1),
            depth_slices: depth_slices.max(1),
            z_near: z_near.max(0.05),
            z_far: z_far.max(z_near + 1.0),
            clusters: vec![Vec::new(); total],
        }
    }

    fn slice_for_view_depth(&self, positive_depth: f32) -> u32 {
        let d = positive_depth.clamp(self.z_near, self.z_far);
        let log_ratio = (d / self.z_near).ln() / (self.z_far / self.z_near).ln();
        ((log_ratio * (self.depth_slices as f32)).floor() as u32).min(self.depth_slices - 1)
    }

    /// Bins `lights` into logarithmic depth slices (`REN-M04`).
    pub fn assign_lights(&mut self, lights: &[PunctualLight]) -> usize {
        for cell in &mut self.clusters {
            cell.clear();
        }
        let mut total_assignments = 0usize;
        for (idx, light) in lights.iter().enumerate() {
            let center_z = -light.view_space_pos.z;
            if center_z + light.radius_m < self.z_near || center_z - light.radius_m > self.z_far {
                continue;
            }
            let min_s = self.slice_for_view_depth(center_z - light.radius_m);
            let max_s = self.slice_for_view_depth(center_z + light.radius_m);
            for s in min_s..=max_s {
                for ty in 0..self.tiles_y {
                    for tx in 0..self.tiles_x {
                        let flat = ((s * self.tiles_y + ty) * self.tiles_x + tx) as usize;
                        self.clusters[flat].push(idx as u16);
                        total_assignments += 1;
                    }
                }
            }
        }
        total_assignments
    }

    #[must_use]
    pub fn cluster_lights(&self, tx: u32, ty: u32, slice: u32) -> &[u16] {
        let flat = ((slice * self.tiles_y + ty) * self.tiles_x + tx) as usize;
        self.clusters.get(flat).map_or(&[], Vec::as_slice)
    }
}

// ============================================================================
// Clipmap Virtual Shadow Map (`16K x 16K`) Sparse Page Cache (`REN-M05`)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VsmPageEntry {
    pub physical_page_index: u32,
    pub dirty: bool,
}

/// Manages the `128 x 128` virtual page table (`16,384 x 16,384` texels) and dirty-page
/// invalidation when shadow-casting objects move (`REN-M05`).
#[derive(Clone, Debug)]
pub struct VirtualShadowMapCache {
    pub virtual_pages_per_axis: u32,
    pub world_extent_m: f32,
    pub max_physical_pages: u32,
    pages: BTreeMap<(u32, u32), VsmPageEntry>,
    next_physical: u32,
}

impl Default for VirtualShadowMapCache {
    fn default() -> Self {
        Self::new(128, 256.0, 2_048)
    }
}

impl VirtualShadowMapCache {
    #[must_use]
    pub const fn new(
        virtual_pages_per_axis: u32,
        world_extent_m: f32,
        max_physical_pages: u32,
    ) -> Self {
        Self {
            virtual_pages_per_axis,
            world_extent_m,
            max_physical_pages,
            pages: BTreeMap::new(),
            next_physical: 0,
        }
    }

    /// Allocates or fetches a physical shadow tile for virtual page `(px, py)` (`REN-M05`).
    pub fn request_page(&mut self, px: u32, py: u32) -> Option<VsmPageEntry> {
        if px >= self.virtual_pages_per_axis || py >= self.virtual_pages_per_axis {
            return None;
        }
        if let Some(&existing) = self.pages.get(&(px, py)) {
            return Some(existing);
        }
        if self.next_physical >= self.max_physical_pages {
            return None;
        }
        let entry = VsmPageEntry {
            physical_page_index: self.next_physical,
            dirty: true,
        };
        self.next_physical += 1;
        self.pages.insert((px, py), entry);
        Some(entry)
    }

    pub fn mark_clean(&mut self, px: u32, py: u32) {
        if let Some(entry) = self.pages.get_mut(&(px, py)) {
            entry.dirty = false;
        }
    }

    /// Marks resident VSM pages overlapping `(world_pos, radius_m)` dirty so only affected tiles re-render (`REN-M05`).
    pub fn invalidate_world_sphere(&mut self, world_pos: Vec3, radius_m: f32) -> usize {
        let half = (self.world_extent_m * 0.5).max(1.0);
        let to_page = |coord: f32| -> u32 {
            let norm = ((coord + half) / self.world_extent_m).clamp(0.0, 0.999_999);
            (norm * (self.virtual_pages_per_axis as f32)).floor() as u32
        };
        let min_x = to_page(world_pos.x - radius_m);
        let max_x = to_page(world_pos.x + radius_m);
        let min_z = to_page(world_pos.z - radius_m);
        let max_z = to_page(world_pos.z + radius_m);

        let mut invalidated = 0usize;
        for pz in min_z..=max_z {
            for px in min_x..=max_x {
                if let Some(entry) = self.pages.get_mut(&(px, pz)) {
                    if !entry.dirty {
                        entry.dirty = true;
                        invalidated += 1;
                    }
                }
            }
        }
        invalidated
    }
}
