//! GPU-friendly nested clipmap terrain LOD rings, 4-layer elevation/slope PBR splatmap blending,
//! and deterministic wind-animated foliage scattering & frustum/distance culling.

use std::mem::size_of;

use monorok_core::{det_cos, det_sin, Vec2, Vec3};

/// Evaluates normalized `[grass, dirt, rock, snow]` PBR splatmap weights from height and slope.
#[must_use]
pub fn evaluate_terrain_splat_weights(height_m: f32, normal_y: f32, snow_line_m: f32) -> [f32; 4] {
    let rock = ((0.82 - normal_y) * 4.5).clamp(0.0, 1.0);
    let snow = ((height_m - snow_line_m) * 0.15).clamp(0.0, 1.0) * (1.0 - rock * 0.85);
    let dirt = ((0.92 - normal_y) * 3.0).clamp(0.0, 1.0) * (1.0 - rock) * (1.0 - snow);
    let grass = (1.0 - (rock + snow + dirt)).max(0.0);
    let sum = (grass + dirt + rock + snow).max(1e-5);
    [grass / sum, dirt / sum, rock / sum, snow / sum]
}

/// Generated clipmap vertex carrying smooth transition `morph_alpha` and 4-layer splat weights.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClipmapRingVertex {
    pub position: Vec3,
    pub normal: Vec3,
    pub morph_alpha: f32,
    pub splat_weights: [f32; 4],
    pub ring_level: u32,
}

/// Multi-resolution nested clipmap heightfield terrain centered at `(0, 0, 0)`.
#[derive(Clone, Debug)]
pub struct ClipmapTerrain {
    pub cols: usize,
    pub rows: usize,
    pub base_cell_size: f32,
    pub snow_line_m: f32,
    pub heights: Vec<f32>,
}

impl ClipmapTerrain {
    #[must_use]
    pub fn new(
        cols: usize,
        rows: usize,
        base_cell_size: f32,
        snow_line_m: f32,
        heights: &[f32],
    ) -> Self {
        let c = cols.max(2);
        let r = rows.max(2);
        let mut h = vec![0.0; c * r];
        let copy_n = heights.len().min(h.len());
        h[..copy_n].copy_from_slice(&heights[..copy_n]);
        Self {
            cols: c,
            rows: r,
            base_cell_size: base_cell_size.max(0.25),
            snow_line_m,
            heights: h,
        }
    }

    /// Synthesizes a deterministic multi-octave ridge-and-valley open-world terrain heightmap.
    #[must_use]
    pub fn procedural_ridge_valley(
        cols: usize,
        rows: usize,
        base_cell_size: f32,
        amplitude_m: f32,
    ) -> Self {
        let c = cols.max(4);
        let r = rows.max(4);
        let cs = base_cell_size.max(0.25);
        let half_w = ((c - 1) as f32) * cs * 0.5;
        let half_d = ((r - 1) as f32) * cs * 0.5;
        let mut heights = Vec::with_capacity(c * r);

        for rz in 0..r {
            for cx in 0..c {
                let x = (cx as f32) * cs - half_w;
                let z = (rz as f32) * cs - half_d;
                let h1 = det_sin(x * 0.045) * det_cos(z * 0.045);
                let h2 = 0.5 * (1.0 - det_sin(x * 0.11 + z * 0.08).abs());
                let h3 = 0.25 * det_cos(x * 0.23 - z * 0.19);
                heights.push((h1 + h2 + h3) * amplitude_m);
            }
        }
        Self::new(c, r, cs, amplitude_m * 0.85, &heights)
    }

    /// Bilinearly evaluates clamped world-space height and surface normal at `(world_x, world_z)`.
    #[must_use]
    pub fn sample_height_and_normal(&self, world_x: f32, world_z: f32) -> (f32, Vec3) {
        let half_w = ((self.cols - 1) as f32) * self.base_cell_size * 0.5;
        let half_d = ((self.rows - 1) as f32) * self.base_cell_size * 0.5;
        let gx = ((world_x + half_w) / self.base_cell_size).clamp(0.0, (self.cols - 1) as f32);
        let gz = ((world_z + half_d) / self.base_cell_size).clamp(0.0, (self.rows - 1) as f32);
        let ix = (gx.floor() as usize).min(self.cols - 2);
        let iz = (gz.floor() as usize).min(self.rows - 2);
        let tx = gx - (ix as f32);
        let tz = gz - (iz as f32);

        let h00 = self.heights[iz * self.cols + ix];
        let h10 = self.heights[iz * self.cols + ix + 1];
        let h01 = self.heights[(iz + 1) * self.cols + ix];
        let h11 = self.heights[(iz + 1) * self.cols + ix + 1];

        let top = h00 + (h10 - h00) * tx;
        let bot = h01 + (h11 - h01) * tx;
        let height = top + (bot - top) * tz;

        let dh_dx = ((h10 - h00) * (1.0 - tz) + (h11 - h01) * tz) / self.base_cell_size;
        let dh_dz = ((h01 - h00) * (1.0 - tx) + (h11 - h10) * tx) / self.base_cell_size;
        let normal = Vec3::new(-dh_dx, 1.0, -dh_dz).normalize_or_zero();
        (height, normal)
    }

    /// Generates texel-snapped nested clipmap LOD rings (`0..ring_count`) around `camera_pos`
    /// with outer-band morphing to eliminate vertex swimming and LOD popping.
    #[must_use]
    pub fn build_clipmap_rings(
        &self,
        camera_pos: Vec3,
        ring_count: u32,
        half_grid_steps: i32,
    ) -> Vec<ClipmapRingVertex> {
        let rings = ring_count.clamp(1, 8);
        let n_half = half_grid_steps.clamp(4, 64);
        let mut out = Vec::new();

        for level in 0..rings {
            let step = self.base_cell_size * ((1u32 << level) as f32);
            let snap_quantum = step * 2.0;
            let center_x = (camera_pos.x / snap_quantum).floor() * snap_quantum;
            let center_z = (camera_pos.z / snap_quantum).floor() * snap_quantum;
            let outer_extent = (n_half as f32) * step;
            let inner_hole = if level == 0 {
                -1.0
            } else {
                ((n_half / 2 - 1).max(1) as f32) * step
            };

            for gz in -n_half..=n_half {
                for gx in -n_half..=n_half {
                    let rx = (gx as f32) * step;
                    let rz = (gz as f32) * step;
                    if level > 0 && rx.abs() < inner_hole && rz.abs() < inner_hole {
                        continue;
                    }
                    let wx = center_x + rx;
                    let wz = center_z + rz;
                    let max_cheb = (wx - camera_pos.x).abs().max((wz - camera_pos.z).abs());
                    let morph_alpha = ((max_cheb - outer_extent * 0.80)
                        / (outer_extent * 0.20).max(1e-3))
                    .clamp(0.0, 1.0);

                    let (fine_h, normal) = self.sample_height_and_normal(wx, wz);
                    // Morph odd-grid vertices toward coarse parent ring midpoint height near outer edge.
                    let coarse_h = if morph_alpha > 0.0 && ((gx & 1) != 0 || (gz & 1) != 0) {
                        let ox = if (gx & 1) != 0 { step } else { 0.0 };
                        let oz = if (gz & 1) != 0 { step } else { 0.0 };
                        let (ha, _) = self.sample_height_and_normal(wx - ox, wz - oz);
                        let (hb, _) = self.sample_height_and_normal(wx + ox, wz + oz);
                        f32::midpoint(ha, hb)
                    } else {
                        fine_h
                    };
                    let final_h = fine_h + (coarse_h - fine_h) * morph_alpha;
                    let splat_weights =
                        evaluate_terrain_splat_weights(final_h, normal.y, self.snow_line_m);

                    out.push(ClipmapRingVertex {
                        position: Vec3::new(wx, final_h, wz),
                        normal,
                        morph_alpha,
                        splat_weights,
                        ring_level: level,
                    });
                }
            }
        }
        out
    }
}

/// 48-byte `#[repr(C, align(16))]` GPU wind-animated foliage instance (`SHD-004`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuFoliageInstance {
    pub position_scale: [f32; 4],
    pub wind_offset_phase: [f32; 4],
    pub tint_lod: [f32; 4],
}

const _: () = assert!(size_of::<GpuFoliageInstance>() == 48);

#[derive(Clone, Copy, Debug)]
struct FoliageSeedPoint {
    position: Vec3,
    scale: f32,
    phase: f32,
    grass_richness: f32,
}

/// Deterministic open-world grass & foliage scatterer with distance/frustum culling and wind sway.
#[derive(Clone, Debug, Default)]
pub struct FoliageScatterField {
    instances: Vec<FoliageSeedPoint>,
}

impl FoliageScatterField {
    /// Deterministically scatters foliage across walkable grass regions of `terrain`.
    #[must_use]
    pub fn scatter_from_terrain(
        terrain: &ClipmapTerrain,
        spacing_m: f32,
        min_grass_weight: f32,
        seed: u64,
    ) -> Self {
        let sp = spacing_m.max(0.5);
        let half_w = ((terrain.cols - 1) as f32) * terrain.base_cell_size * 0.5;
        let half_d = ((terrain.rows - 1) as f32) * terrain.base_cell_size * 0.5;
        let steps_x = ((half_w * 2.0) / sp).floor() as usize;
        let steps_z = ((half_d * 2.0) / sp).floor() as usize;

        let mut rng = if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed
        };
        let mut next_u = || -> f32 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            ((rng >> 40) as u32 as f32) / ((1u32 << 24) as f32)
        };

        let mut instances = Vec::new();
        for iz in 0..steps_z {
            for ix in 0..steps_x {
                let jx = (next_u() - 0.5) * sp * 0.85;
                let jz = (next_u() - 0.5) * sp * 0.85;
                let wx = -half_w + (ix as f32 + 0.5) * sp + jx;
                let wz = -half_d + (iz as f32 + 0.5) * sp + jz;
                let (h, n) = terrain.sample_height_and_normal(wx, wz);
                let splat = evaluate_terrain_splat_weights(h, n.y, terrain.snow_line_m);
                if splat[0] >= min_grass_weight && n.y >= 0.80 {
                    instances.push(FoliageSeedPoint {
                        position: Vec3::new(wx, h, wz),
                        scale: 0.75 + next_u() * 0.65,
                        phase: next_u() * std::f32::consts::TAU,
                        grass_richness: splat[0],
                    });
                }
            }
        }
        Self { instances }
    }

    #[must_use]
    pub fn total_scattered(&self) -> usize {
        self.instances.len()
    }

    /// Frustum- and distance-culls foliage instances and evaluates harmonic wind bend at `time_secs`.
    #[must_use]
    pub fn cull_and_animate(
        &self,
        camera_pos: Vec3,
        camera_forward: Vec3,
        max_draw_distance: f32,
        wind_velocity_xz: Vec2,
        time_secs: f32,
    ) -> Vec<GpuFoliageInstance> {
        let max_d = max_draw_distance.max(1.0);
        let max_d2 = max_d * max_d;
        let fwd = camera_forward.normalize_or_zero();
        let wind_mag = wind_velocity_xz.length();
        let wind_dir = if wind_mag > 1e-4 {
            wind_velocity_xz / wind_mag
        } else {
            Vec2::new(1.0, 0.0)
        };

        let mut visible = Vec::new();
        for (idx, item) in self.instances.iter().enumerate() {
            let rel = item.position - camera_pos;
            let d2 = rel.length_sq();
            if d2 > max_d2 {
                continue;
            }
            let dist = d2.sqrt();
            // Cull instances behind the camera hemisphere outside close `3.0 m` pad.
            if dist > 3.0 && fwd != Vec3::ZERO && (rel / dist).dot(fwd) < -0.25 {
                continue;
            }
            // Deterministic 50% density LOD thinning in the outer `[0.65 .. 1.0] * max_d` band.
            if dist > max_d * 0.65 && (idx & 1) == 1 {
                continue;
            }
            let gust = det_sin(time_secs * 2.4 + item.phase + item.position.x * 0.15);
            let bend = (0.12 + 0.08 * gust) * wind_mag.min(8.0) * item.scale;
            let lod_fade = (1.0 - (dist / max_d).powi(4)).clamp(0.0, 1.0);
            visible.push(GpuFoliageInstance {
                position_scale: [
                    item.position.x,
                    item.position.y,
                    item.position.z,
                    item.scale,
                ],
                wind_offset_phase: [wind_dir.x * bend, wind_dir.y * bend, item.phase, gust],
                tint_lod: [
                    0.22 * item.grass_richness,
                    0.55 * item.grass_richness,
                    0.16,
                    lod_fade,
                ],
            });
        }
        visible
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clipmap_terrain_splatting_morph_and_foliage_wind_culling_work_deterministically() {
        let terrain = ClipmapTerrain::procedural_ridge_valley(32, 32, 2.0, 12.0);
        let verts_a = terrain.build_clipmap_rings(Vec3::new(3.2, 5.0, -4.7), 3, 8);
        let verts_b = terrain.build_clipmap_rings(Vec3::new(3.8, 5.0, -4.1), 3, 8);
        assert!(verts_a.len() > 64);
        // Snapped ring 0 grid centers remain identical across sub-quantum camera motion!
        assert!((verts_a[0].position.x - verts_b[0].position.x).abs() < 1e-4);

        let cliff_splat = evaluate_terrain_splat_weights(4.0, 0.45, 10.0);
        let snow_splat = evaluate_terrain_splat_weights(18.0, 0.96, 10.0);
        assert!(cliff_splat[2] > 0.85); // Steep slope -> Rock
        assert!(snow_splat[3] > 0.65); // High flat peak -> Snow

        let foliage = FoliageScatterField::scatter_from_terrain(&terrain, 2.5, 0.40, 0x1234_5678);
        assert!(foliage.total_scattered() > 20);
        let vis = foliage.cull_and_animate(
            Vec3::new(0.0, 4.0, 20.0),
            Vec3::NEG_Z,
            35.0,
            Vec2::new(3.0, 1.0),
            1.25,
        );
        assert!(!vis.is_empty() && vis.len() < foliage.total_scattered());
    }
}
