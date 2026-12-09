//! Cross-Vendor Bit-Exact `Q16.16` Dual GPU/CPU Lockstep Simulation (`IsomorphicComputeField`, `SPEC.md DET-011`, `NET-006`).
//!
//! Conventional GPU compute (`f32` smoke, fire spread, gas hazards, fluid waves) cannot drive
//! authoritative multiplayer rollback or `.mrkflight` deterministic replays because NVIDIA, AMD,
//! Intel, and Apple GPUs reorder IEEE-754 FMA/rounding.
//!
//! [`IsomorphicComputeField`] eliminates every `f32` operation on the simulation hot path:
//! - Stores `width * height` (`e.g. 256×256 = 65,536`) [`GpuIsomorphicQ16Cell`]s in signed
//!   two's-complement `Q16.16` fixed-point (`1.0 == 65_536`).
//! - Uses a **pure 32-bit `lo/hi` split `Q16.16` multiplier (`q16_mul_exact32`)** requiring **zero
//!   64-bit GPU shader extensions** while matching `shaders/isomorphic_q16_field.slang` down to the
//!   least-significant bit across every GPU vendor and CPU thread count!

use monorok_core::{Fnv64Hasher, JobPool};

pub const Q16_ONE: i32 = 65_536;

/// `16`-byte `#[repr(C, align(16))]` pure-integer `Q16.16` cellular state (`0` IEEE-754 floats!).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuIsomorphicQ16Cell {
    /// Smoke / gas / fluid scalar concentration in `Q16.16` (`[0 .. 16 * Q16_ONE]`).
    pub density_q16: i32,
    /// Combustible fuel / reactive potential in `Q16.16` (`[0 .. Q16_ONE]`).
    pub fuel_q16: i32,
    /// Horizontal velocity `vx` in `Q16.16` (`cells / step`).
    pub vel_x_q16: i32,
    /// Horizontal velocity `vz` in `Q16.16` (`cells / step`).
    pub vel_z_q16: i32,
}

/// Bit-exact 32-bit-safe `Q16.16` signed multiplication matching `q16MulExact32` in
/// `shaders/isomorphic_q16_field.slang` on every GPU & CPU architecture (`DET-011`).
///
/// Valid without overflow for inputs in `[-16_384.0, +16_384.0]` (`|a_hi|, |b_hi| <= 16_384`).
#[inline]
#[must_use]
pub const fn q16_mul_exact32(a: i32, b: i32) -> i32 {
    let a_clamped = clamp_i32(a, -1_073_741_824, 1_073_741_824);
    let b_clamped = clamp_i32(b, -1_073_741_824, 1_073_741_824);
    let a_hi = a_clamped >> 16;
    let a_lo = a_clamped & 0xFFFF;
    let b_hi = b_clamped >> 16;
    let b_lo = b_clamped & 0xFFFF;

    let hh = (a_hi.wrapping_mul(b_hi)) << 16;
    let hl = a_hi.wrapping_mul(b_lo);
    let lh = b_hi.wrapping_mul(a_lo);
    let ll = ((a_lo as u32).wrapping_mul(b_lo as u32) >> 16) as i32;
    hh.wrapping_add(hl).wrapping_add(lh).wrapping_add(ll)
}

#[inline]
const fn clamp_i32(v: i32, lo: i32, hi: i32) -> i32 {
    if v < lo {
        lo
    } else if v > hi {
        hi
    } else {
        v
    }
}

/// Parameters in `Q16.16` governing lockstep advection, diffusion, decay, and fire-fuel reaction.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IsomorphicFieldParamsQ16 {
    pub width: u32,
    pub height: u32,
    /// `Q16.16` 4-neighbor diffusion weight in `[0, Q16_ONE / 5]` (e.g. `8192 = 0.125`).
    pub diffusion_q16: i32,
    /// `Q16.16` per-step retention `(1.0 - decay)` in `[0, Q16_ONE]` (e.g. `64880 ~ 0.99`).
    pub retention_q16: i32,
    /// `Q16.16` combustion rate converting `fuel * density` into fresh hot smoke (`e.g. 9830 ~ 0.15`).
    pub reaction_rate_q16: i32,
    pub wind_bias_x_q16: i32,
    pub wind_bias_z_q16: i32,
    pub pad0: u32,
}

impl Default for IsomorphicFieldParamsQ16 {
    fn default() -> Self {
        Self {
            width: 128,
            height: 128,
            diffusion_q16: 6_554,      // ~0.10
            retention_q16: 64_881,     // ~0.99
            reaction_rate_q16: 13_107, // ~0.20
            wind_bias_x_q16: 0,
            wind_bias_z_q16: 0,
            pad0: 0,
        }
    }
}

/// Authoritative lockstep `Q16.16` cellular hazard/fluid/fire field (`DET-011`, `NET-006`).
#[derive(Clone, Debug)]
pub struct IsomorphicComputeField {
    pub params: IsomorphicFieldParamsQ16,
    cells: Vec<GpuIsomorphicQ16Cell>,
    scratch: Vec<GpuIsomorphicQ16Cell>,
}

impl IsomorphicComputeField {
    #[must_use]
    pub fn new(params: IsomorphicFieldParamsQ16) -> Self {
        let w = params.width.max(4) as usize;
        let h = params.height.max(4) as usize;
        let n = w * h;
        Self {
            params: IsomorphicFieldParamsQ16 {
                width: w as u32,
                height: h as u32,
                ..params
            },
            cells: vec![GpuIsomorphicQ16Cell::default(); n],
            scratch: vec![GpuIsomorphicQ16Cell::default(); n],
        }
    }

    #[must_use]
    pub fn cells(&self) -> &[GpuIsomorphicQ16Cell] {
        &self.cells
    }

    #[must_use]
    pub fn cell_at(&self, x: u32, z: u32) -> GpuIsomorphicQ16Cell {
        if x >= self.params.width || z >= self.params.height {
            return GpuIsomorphicQ16Cell::default();
        }
        self.cells[(z * self.params.width + x) as usize]
    }

    pub fn inject_cell(&mut self, x: u32, z: u32, cell: GpuIsomorphicQ16Cell) {
        if x < self.params.width && z < self.params.height {
            self.cells[(z * self.params.width + x) as usize] = cell;
        }
    }

    /// Evaluates a single cell `(x, z)` using the exact integer stencil shared 1:1 with
    /// `shaders/isomorphic_q16_field.slang` (`csStepIsomorphicQ16Field`).
    #[must_use]
    pub fn eval_cell_kernel(
        src: &[GpuIsomorphicQ16Cell],
        p: &IsomorphicFieldParamsQ16,
        x: u32,
        z: u32,
    ) -> GpuIsomorphicQ16Cell {
        let w = p.width as i32;
        let h = p.height as i32;
        let sample = |sx: i32, sz: i32| -> GpuIsomorphicQ16Cell {
            let cx = clamp_i32(sx, 0, w - 1) as usize;
            let cz = clamp_i32(sz, 0, h - 1) as usize;
            src[cz * (w as usize) + cx]
        };

        let ix = x as i32;
        let iz = z as i32;
        let cur = sample(ix, iz);

        // 1. Integer bilinear backward semi-Lagrangian trace `(ix, iz) - (vel + wind)`:
        let vx = clamp_i32(
            cur.vel_x_q16.wrapping_add(p.wind_bias_x_q16),
            -4 * Q16_ONE,
            4 * Q16_ONE,
        );
        let vz = clamp_i32(
            cur.vel_z_q16.wrapping_add(p.wind_bias_z_q16),
            -4 * Q16_ONE,
            4 * Q16_ONE,
        );
        let src_x_q16 = (ix << 16).wrapping_sub(vx);
        let src_z_q16 = (iz << 16).wrapping_sub(vz);
        let x0 = src_x_q16 >> 16;
        let z0 = src_z_q16 >> 16;
        let fx = src_x_q16 & 0xFFFF;
        let fz = src_z_q16 & 0xFFFF;
        let inv_fx = Q16_ONE - fx;
        let inv_fz = Q16_ONE - fz;

        let c00 = sample(x0, z0).density_q16;
        let c10 = sample(x0 + 1, z0).density_q16;
        let c01 = sample(x0, z0 + 1).density_q16;
        let c11 = sample(x0 + 1, z0 + 1).density_q16;

        let row0 = q16_mul_exact32(c00, inv_fx).wrapping_add(q16_mul_exact32(c10, fx));
        let row1 = q16_mul_exact32(c01, inv_fx).wrapping_add(q16_mul_exact32(c11, fx));
        let advected = q16_mul_exact32(row0, inv_fz).wrapping_add(q16_mul_exact32(row1, fz));

        // 2. Canonical-order `(Left, Right, Down, Up)` 4-neighbor integer Laplacian diffusion:
        let n_l = sample(ix - 1, iz).density_q16;
        let n_r = sample(ix + 1, iz).density_q16;
        let n_d = sample(ix, iz - 1).density_q16;
        let n_u = sample(ix, iz + 1).density_q16;
        let avg_nb = (n_l.wrapping_add(n_r).wrapping_add(n_d).wrapping_add(n_u)) >> 2;
        let diff_delta = q16_mul_exact32(avg_nb.wrapping_sub(advected), p.diffusion_q16);
        let diffused = advected.wrapping_add(diff_delta);

        // 3. Deterministic fuel combustion reaction `burn = reaction * min(diffused, Q16_ONE) * fuel`:
        let spark_gate = clamp_i32(diffused, 0, Q16_ONE);
        let burn = q16_mul_exact32(
            p.reaction_rate_q16,
            q16_mul_exact32(spark_gate, cur.fuel_q16),
        );
        let next_fuel = clamp_i32(cur.fuel_q16.wrapping_sub(burn), 0, Q16_ONE);
        let reacted = diffused.wrapping_add(burn << 1);
        let next_density = clamp_i32(q16_mul_exact32(reacted, p.retention_q16), 0, 16 * Q16_ONE);

        GpuIsomorphicQ16Cell {
            density_q16: next_density,
            fuel_q16: next_fuel,
            vel_x_q16: q16_mul_exact32(cur.vel_x_q16, p.retention_q16),
            vel_z_q16: q16_mul_exact32(cur.vel_z_q16, p.retention_q16),
        }
    }

    /// Steps the entire `Q16.16` field in parallel across `pool`, producing an `FNV-64` digest
    /// bit-for-bit identical regardless of thread count or GPU backend (`DET-011`).
    pub fn step_lockstep_parallel(&mut self, pool: &JobPool) {
        let p = self.params;
        let rows: Vec<u32> = (0..p.height).collect();
        let src = &self.cells;
        let row_outputs = pool.parallel_map_deterministic(&rows, 4, |_i, &z| {
            let mut row = Vec::with_capacity(p.width as usize);
            for x in 0..p.width {
                row.push(Self::eval_cell_kernel(src, &p, x, z));
            }
            row
        });
        self.scratch.clear();
        for r in row_outputs {
            self.scratch.extend_from_slice(&r);
        }
        std::mem::swap(&mut self.cells, &mut self.scratch);
    }

    /// Computes canonical 64-bit `FNV-1a` state digest across all `Q16.16` integer cells.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut h = Fnv64Hasher::new();
        h.write_u32(self.params.width);
        h.write_u32(self.params.height);
        for c in &self.cells {
            h.write_u32(c.density_q16 as u32);
            h.write_u32(c.fuel_q16 as u32);
            h.write_u32(c.vel_x_q16 as u32);
            h.write_u32(c.vel_z_q16 as u32);
        }
        h.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn isomorphic_q16_field_advects_ignites_fuel_and_matches_bit_identically_across_thread_counts()
    {
        // Verify exact negative & fractional fixed-point product identity:
        assert_eq!(q16_mul_exact32(-98_304, 131_072), -196_608); // `-1.5 * +2.0 == -3.0`
        assert_eq!(q16_mul_exact32(-32_768, -32_768), 16_384); // `-0.5 * -0.5 == +0.25`

        let params = IsomorphicFieldParamsQ16 {
            width: 64,
            height: 64,
            diffusion_q16: 8_192,
            retention_q16: 65_000,
            reaction_rate_q16: 16_384,
            wind_bias_x_q16: 16_384, // `+0.25` cells/step eastward wind!
            wind_bias_z_q16: 0,
            pad0: 0,
        };

        let setup_field = || {
            let mut f = IsomorphicComputeField::new(params);
            // Lay a flammable oil trail from `x = 10..30` at `z = 32` and ignite `(10, 32)`!
            for x in 10..30 {
                f.inject_cell(
                    x,
                    32,
                    GpuIsomorphicQ16Cell {
                        density_q16: if x == 10 { 2 * Q16_ONE } else { 0 },
                        fuel_q16: Q16_ONE,
                        vel_x_q16: 8_192,
                        vel_z_q16: 0,
                    },
                );
            }
            f
        };

        let mut field_1thread = setup_field();
        let mut field_8threads = setup_field();
        let pool_1 = JobPool::new(1);
        let pool_8 = JobPool::new(8);

        for _ in 0..24 {
            field_1thread.step_lockstep_parallel(&pool_1);
            field_8threads.step_lockstep_parallel(&pool_8);
        }

        // 1. Bit-exact `FNV-64` equivalence across 1-worker and 8-worker executions!
        assert_eq!(field_1thread.state_digest(), field_8threads.state_digest());

        // 2. Wind + fuel reaction propagated fire downwind along `+X` (`(16, 32)` ignited & consumed fuel)!
        let downwind = field_8threads.cell_at(16, 32);
        assert!(downwind.density_q16 > Q16_ONE / 4);
        assert!(downwind.fuel_q16 < Q16_ONE);
    }
}
