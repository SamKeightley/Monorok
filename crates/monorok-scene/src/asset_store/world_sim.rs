use monorok_math::Vec3;
use monorok_rhi::{GpuVfxEmitterCmd, GPU_VFX_POOL_CAPACITY, MAX_GPU_VFX_EMITTERS};

use super::types::{FoliageBladeSeed, RuntimeVfxEmitterState};
use super::{
    DirectGpuInstanceDesc, EngineAssetStore, RuntimeFoliageLayerDesc, RuntimeMeshAsset,
    RuntimeTerrainDesc, RuntimeVfxEmitterDesc,
};
#[cfg(feature = "animation")]
use super::{GpuSkinStreamData, RuntimeSkinnedRig};

impl EngineAssetStore {
    /// Samples world-space terrain elevation at `(world_x, world_z)` if a terrain is active.
    #[must_use]
    pub fn sample_terrain_height(&self, world_x: f32, world_z: f32) -> Option<f32> {
        self.active_terrain
            .as_ref()
            .map(|t| t.sample_height_and_normal(world_x, world_z).0)
    }

    /// Registers a direct GPU heightfield terrain at [`Self::TERRAIN_MESH_ID`] without spawning ECS entities.
    pub fn set_terrain(&mut self, terrain: RuntimeTerrainDesc) -> u32 {
        let mesh = RuntimeMeshAsset::heightmap(
            &terrain.heights,
            terrain.cols,
            terrain.rows,
            terrain.world_size,
        );
        self.insert_mesh(Self::TERRAIN_MESH_ID, mesh);
        self.active_terrain = Some(terrain);
        Self::TERRAIN_MESH_ID
    }

    pub fn clear_terrain(&mut self) {
        self.active_terrain = None;
        let _ = self.remove_mesh(Self::TERRAIN_MESH_ID);
    }

    fn build_foliage_tuft_mesh() -> RuntimeMeshAsset {
        RuntimeMeshAsset {
            positions: vec![
                [-0.18, 0.0, 0.0],
                [0.18, 0.0, 0.0],
                [0.0, 0.85, 0.0],
                [0.0, 0.0, -0.18],
                [0.0, 0.0, 0.18],
                [0.0, 0.85, 0.0],
            ],
            normals: vec![
                [0.0, 0.45, 0.89],
                [0.0, 0.45, 0.89],
                [0.0, 1.0, 0.0],
                [0.89, 0.45, 0.0],
                [0.89, 0.45, 0.0],
                [0.0, 1.0, 0.0],
            ],
            uvs: vec![
                [0.0, 1.0],
                [1.0, 1.0],
                [0.5, 0.0],
                [0.0, 1.0],
                [1.0, 1.0],
                [0.5, 0.0],
            ],
            indices: vec![0, 1, 2, 0, 2, 1, 3, 4, 5, 3, 5, 4],
            deformable: false,
        }
    }

    /// Scatters a wind-animated GPU foliage layer across the active terrain (or flat ground) with
    /// **zero** per-blade ECS entities, returning the number of scattered seed blades (`SHD-004`).
    pub fn add_foliage_layer(&mut self, layer: RuntimeFoliageLayerDesc) -> usize {
        if layer.mesh_asset_id == Self::FOLIAGE_TUFT_MESH_ID
            && !self.meshes.contains_key(&Self::FOLIAGE_TUFT_MESH_ID)
        {
            self.insert_mesh(Self::FOLIAGE_TUFT_MESH_ID, Self::build_foliage_tuft_mesh());
        }
        let sp = layer.spacing_m.max(0.35);
        let (half_x, half_z, cx, cz) = if let Some(ref terr) = self.active_terrain {
            (
                terr.world_size.x.abs() * 0.5,
                terr.world_size.z.abs() * 0.5,
                terr.center.x,
                terr.center.z,
            )
        } else {
            (
                layer.area_half_extents_xz[0].abs().max(1.0),
                layer.area_half_extents_xz[1].abs().max(1.0),
                0.0,
                0.0,
            )
        };
        let steps_x = ((half_x * 2.0) / sp).floor().max(1.0) as usize;
        let steps_z = ((half_z * 2.0) / sp).floor().max(1.0) as usize;
        let mut rng = if layer.seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            layer.seed
        };
        let mut next_u = || -> f32 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            ((rng >> 40) as u32 as f32) / ((1u32 << 24) as f32)
        };

        let mut seeds = Vec::new();
        'outer: for iz in 0..steps_z {
            for ix in 0..steps_x {
                if seeds.len() >= 6_144 {
                    break 'outer;
                }
                let jx = (next_u() - 0.5) * sp * 0.85;
                let jz = (next_u() - 0.5) * sp * 0.85;
                let wx = cx - half_x + ((ix as f32) + 0.5) * sp + jx;
                let wz = cz - half_z + ((iz as f32) + 0.5) * sp + jz;
                let (wy, ny) = if let Some(ref terr) = self.active_terrain {
                    let (h, n) = terr.sample_height_and_normal(wx, wz);
                    (h, n.y)
                } else {
                    (0.0, 1.0)
                };
                if ny < layer.min_slope_ny || wy > layer.max_altitude_m {
                    continue;
                }
                let scale =
                    layer.min_scale + next_u() * (layer.max_scale - layer.min_scale).max(0.0);
                let yaw = next_u() * std::f32::consts::TAU;
                let (yaw_sin, yaw_cos) = yaw.sin_cos();
                let phase = next_u() * std::f32::consts::TAU;
                seeds.push(FoliageBladeSeed {
                    position: Vec3::new(wx, wy, wz),
                    yaw_sin,
                    yaw_cos,
                    scale: scale.max(0.05),
                    phase,
                });
            }
        }
        let count = seeds.len();
        self.foliage_layers.push((layer, seeds));
        count
    }

    pub fn clear_foliage_layers(&mut self) {
        self.foliage_layers.clear();
    }

    #[must_use]
    pub fn foliage_seed_count(&self) -> usize {
        self.foliage_layers.iter().map(|(_, s)| s.len()).sum()
    }

    fn build_vfx_quad_mesh() -> RuntimeMeshAsset {
        RuntimeMeshAsset {
            positions: vec![
                [-0.5, -0.5, 0.0],
                [0.5, -0.5, 0.0],
                [0.5, 0.5, 0.0],
                [-0.5, 0.5, 0.0],
            ],
            normals: vec![[0.0, 0.0, 1.0]; 4],
            uvs: vec![[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
            indices: vec![0, 1, 2, 0, 2, 3, 0, 2, 1, 0, 3, 2],
            deformable: false,
        }
    }

    /// Spawns a live 3D GPU-instanced or `65K`-pool GPU-compute curl-noise VFX emitter (`0` ECS entities)
    /// and returns its `emitter_id`.
    pub fn spawn_vfx_emitter(&mut self, desc: RuntimeVfxEmitterDesc) -> u32 {
        if !self.gpu_vfx_engaged && !self.meshes.contains_key(&Self::VFX_QUAD_MESH_ID) {
            self.insert_mesh(Self::VFX_QUAD_MESH_ID, Self::build_vfx_quad_mesh());
        }
        let id = self.vfx_emitters.len() as u32;
        let gpu_pool_cap = desc.max_particles.clamp(1, GPU_VFX_POOL_CAPACITY);
        let gpu_pool_first =
            if self.gpu_vfx_pool_cursor.saturating_add(gpu_pool_cap) <= GPU_VFX_POOL_CAPACITY {
                let first = self.gpu_vfx_pool_cursor;
                self.gpu_vfx_pool_cursor += gpu_pool_cap;
                first
            } else {
                self.gpu_vfx_pool_cursor = gpu_pool_cap.min(GPU_VFX_POOL_CAPACITY);
                0
            };
        let cpu_cap = if self.gpu_vfx_engaged {
            0
        } else {
            desc.max_particles.clamp(1, 2_048) as usize
        };
        let rng_state = if desc.seed == 0 {
            0x9E37_79B9_7F4A_7C15 ^ u64::from(id + 1)
        } else {
            (u64::from(desc.seed) << 1) | 1
        };
        self.vfx_emitters.push(RuntimeVfxEmitterState {
            desc,
            particles: Vec::with_capacity(cpu_cap),
            spawn_accum: 0.0,
            rng_state,
            gpu_pool_first,
            gpu_pool_cap,
            gpu_spawn_cursor: 0,
            pending_gpu_spawns: 0,
        });
        id
    }

    /// Emits an immediate burst of `count` 3D particles from `emitter_id` (`O(1)` when persistent GPU VFX is active!).
    pub fn emit_vfx_burst(&mut self, emitter_id: u32, count: usize) -> usize {
        let gpu_active = self.gpu_vfx_engaged;
        self.vfx_emitters
            .get_mut(emitter_id as usize)
            .map_or(0, |em| {
                let req = (count as u32).min(em.gpu_pool_cap);
                em.pending_gpu_spawns = em
                    .pending_gpu_spawns
                    .saturating_add(req)
                    .min(em.gpu_pool_cap);
                if gpu_active {
                    req as usize
                } else {
                    em.emit_burst(count)
                }
            })
    }

    /// Updates the world-space emission origin of `emitter_id` (e.g. attached to a moving projectile).
    pub fn set_vfx_emitter_origin(&mut self, emitter_id: u32, origin: Vec3) -> bool {
        if let Some(em) = self.vfx_emitters.get_mut(emitter_id as usize) {
            em.desc.origin = origin;
            true
        } else {
            false
        }
    }

    pub fn clear_vfx_emitters(&mut self) {
        self.vfx_emitters.clear();
        self.gpu_vfx_pool_cursor = 0;
        self.gpu_vfx_pool_reset_pending = true;
    }

    /// Marks whether a hardware `65K`-particle `DEVICE_LOCAL` GPU compute VFX pool is active,
    /// bypassing all per-particle CPU simulation and billboard instance generation (`SHD-004`).
    pub fn set_gpu_vfx_engaged(&mut self, engaged: bool) {
        if self.gpu_vfx_engaged != engaged {
            self.gpu_vfx_engaged = engaged;
            if engaged {
                for em in &mut self.vfx_emitters {
                    if !em.particles.is_empty() {
                        em.pending_gpu_spawns = em
                            .pending_gpu_spawns
                            .saturating_add(em.particles.len() as u32)
                            .min(em.gpu_pool_cap);
                        em.particles.clear();
                    }
                }
            } else if !self.vfx_emitters.is_empty()
                && !self.meshes.contains_key(&Self::VFX_QUAD_MESH_ID)
            {
                self.insert_mesh(Self::VFX_QUAD_MESH_ID, Self::build_vfx_quad_mesh());
            }
        }
    }

    #[must_use]
    pub const fn gpu_vfx_engaged(&self) -> bool {
        self.gpu_vfx_engaged
    }

    #[must_use]
    pub fn vfx_emitter_count(&self) -> usize {
        self.vfx_emitters.len()
    }

    #[must_use]
    pub fn active_vfx_particle_count(&self) -> usize {
        if self.gpu_vfx_engaged {
            self.vfx_emitters
                .iter()
                .map(|e| (e.pending_gpu_spawns.max(e.gpu_spawn_cursor)) as usize)
                .sum()
        } else {
            self.vfx_emitters.iter().map(|e| e.particles.len()).sum()
        }
    }

    /// Drains per-emitter GPU compute commands (`O(emitters)`, `<= 64`) for persistent `65K` VRAM simulation.
    /// Returns `(dt_sec, active_pool_limit, reset_pool)`.
    pub fn drain_gpu_vfx_emitter_cmds_into(
        &mut self,
        out: &mut Vec<GpuVfxEmitterCmd>,
    ) -> (f32, u32, bool) {
        out.clear();
        let dt = self.gpu_vfx_last_dt_sec;
        self.gpu_vfx_last_dt_sec = 0.0;
        let reset = self.gpu_vfx_pool_reset_pending;
        self.gpu_vfx_pool_reset_pending = false;
        let mut active_limit = 0u32;
        let max_mat = self.materials.len().saturating_sub(1);

        for (ei, em) in self
            .vfx_emitters
            .iter_mut()
            .take(MAX_GPU_VFX_EMITTERS)
            .enumerate()
        {
            let cap = em.gpu_pool_cap.max(1);
            let spawn_cnt = em.pending_gpu_spawns.min(cap);
            let cursor = em.gpu_spawn_cursor % cap;
            em.gpu_spawn_cursor = (cursor + spawn_cnt) % cap;
            em.pending_gpu_spawns = 0;
            active_limit = active_limit.max(em.gpu_pool_first.saturating_add(cap));

            let mat = self
                .materials
                .get((em.desc.material_slot as usize).min(max_mat))
                .copied()
                .unwrap_or_default();
            let dir0 = em.desc.emit_direction.normalize_or_zero();
            let dir = if dir0 == Vec3::ZERO { Vec3::Y } else { dir0 };
            let blend_mode = u32::from(
                mat.particle_blend_mode >= 2
                    || (mat.emissive[0] + mat.emissive[1] + mat.emissive[2]) > 0.25,
            );
            let seed = if em.desc.seed == 0 {
                0xA53C_9E41u32.wrapping_add((ei as u32) * 0x9E37_79B9)
            } else {
                em.desc.seed
            };
            out.push(GpuVfxEmitterCmd {
                origin_spread: [
                    em.desc.origin.x,
                    em.desc.origin.y,
                    em.desc.origin.z,
                    em.desc.spread_cone_rad.max(0.0),
                ],
                dir_speed_min: [dir.x, dir.y, dir.z, em.desc.initial_speed_min],
                gravity_speed_max: [
                    em.desc.gravity.x,
                    em.desc.gravity.y,
                    em.desc.gravity.z,
                    em.desc.initial_speed_max,
                ],
                physics_params: [
                    em.desc.drag.max(0.0),
                    em.desc.curl_strength,
                    em.desc.curl_frequency.max(0.01),
                    em.desc.restitution.clamp(0.0, 1.0),
                ],
                life_size_floor: [
                    em.desc.lifetime_sec.max(0.05),
                    em.desc.start_size.max(0.005),
                    em.desc.end_size.max(0.002),
                    em.desc.floor_y.unwrap_or(-1.0e9),
                ],
                tint_rgba: [
                    (mat.base_color[0] + mat.emissive[0]).max(0.02),
                    (mat.base_color[1] + mat.emissive[1]).max(0.02),
                    (mat.base_color[2] + mat.emissive[2]).max(0.02),
                    mat.base_color[3].clamp(0.05, 1.0),
                ],
                pool_range: [em.gpu_pool_first, cap, cursor, spawn_cnt],
                stretch_seed_blend: [
                    em.desc.velocity_stretch.max(0.0).to_bits(),
                    seed,
                    blend_mode,
                    3,
                ],
            });
        }
        (dt, active_limit.min(GPU_VFX_POOL_CAPACITY), reset)
    }

    /// Steps all active 3D VFX emitters (`O(emitters)` with `0` per-particle CPU loops when
    /// [`Self::gpu_vfx_engaged`] is active; deterministic CPU curl-noise fallback when headless, `GEN-008`).
    pub fn step_vfx_emitters(&mut self, dt_sec: f32) {
        let dt = dt_sec.clamp(0.0, 0.1);
        if dt <= 0.0 {
            return;
        }
        self.gpu_vfx_last_dt_sec = (self.gpu_vfx_last_dt_sec + dt).min(0.25);
        for em in &mut self.vfx_emitters {
            em.spawn_accum += em.desc.spawn_rate_hz.max(0.0) * dt;
            let to_spawn = em.spawn_accum.floor() as usize;
            em.spawn_accum -= to_spawn as f32;
            if self.gpu_vfx_engaged {
                if to_spawn > 0 {
                    em.pending_gpu_spawns = em
                        .pending_gpu_spawns
                        .saturating_add(to_spawn as u32)
                        .min(em.gpu_pool_cap);
                }
                em.particles.clear();
                continue;
            }
            if to_spawn > 0 {
                let _ = em.emit_burst(to_spawn);
            }
            let grav = em.desc.gravity;
            let drag = (1.0 - em.desc.drag.max(0.0) * dt).max(0.0);
            let cs = em.desc.curl_strength;
            let cf = em.desc.curl_frequency.max(0.01);
            let floor_y = em.desc.floor_y;
            let rest = em.desc.restitution.clamp(0.0, 1.0);
            em.particles.retain_mut(|p| {
                p.age_sec += dt;
                if p.age_sec >= p.lifetime_sec {
                    return false;
                }
                p.prev_position = p.position;
                let q = p.position * cf;
                let curl = Vec3::new(
                    monorok_core::det_cos(q.y) - monorok_core::det_cos(q.z),
                    monorok_core::det_cos(q.z) - monorok_core::det_cos(q.x),
                    monorok_core::det_cos(q.x) - monorok_core::det_cos(q.y),
                ) * cs;
                p.velocity = (p.velocity + (grav + curl) * dt) * drag;
                p.position += p.velocity * dt;
                if let Some(fy) = floor_y {
                    if p.position.y < fy {
                        p.position.y = fy;
                        if p.velocity.y < 0.0 {
                            p.velocity.y = -p.velocity.y * rest;
                        }
                    }
                }
                true
            });
        }
    }

    /// Appends frustum- and distance-culled direct GPU instances for [`Self::terrain`] and all
    /// wind-sheared [`Self::add_foliage_layer`] layers (with exact `prev_transform_3x4` wind motion vectors!).
    #[allow(clippy::too_many_lines)]
    pub fn emit_terrain_and_foliage_instances(
        &self,
        camera_eye: Vec3,
        camera_forward: Vec3,
        curr_time_sec: f32,
        prev_time_sec: f32,
        max_instances: usize,
        out: &mut Vec<DirectGpuInstanceDesc>,
    ) {
        out.clear();
        if let Some(ref terr) = self.active_terrain {
            let tr = [
                [1.0, 0.0, 0.0, terr.center.x],
                [0.0, 1.0, 0.0, terr.center.y],
                [0.0, 0.0, 1.0, terr.center.z],
            ];
            out.push(DirectGpuInstanceDesc {
                mesh_asset_id: Self::TERRAIN_MESH_ID,
                material_slot: terr.material_slot,
                custom_id: 0x00FF_0000,
                cast_shadows: true,
                transform_3x4: tr,
                prev_transform_3x4: tr,
            });
        }

        let fwd = camera_forward.normalize_or_zero();
        for (layer, seeds) in &self.foliage_layers {
            let max_d = layer.cull_distance_m.max(1.0);
            let max_d2 = max_d * max_d;
            let w_len = (layer.wind_direction_xz[0] * layer.wind_direction_xz[0]
                + layer.wind_direction_xz[1] * layer.wind_direction_xz[1])
                .sqrt();
            let (wdx, wdz) = if w_len > 1e-4 {
                (
                    layer.wind_direction_xz[0] / w_len,
                    layer.wind_direction_xz[1] / w_len,
                )
            } else {
                (1.0, 0.0)
            };

            for (idx, seed) in seeds.iter().enumerate() {
                if out.len() >= max_instances {
                    return;
                }
                let rel = seed.position - camera_eye;
                let d2 = rel.length_sq();
                if d2 > max_d2 {
                    continue;
                }
                let dist = d2.sqrt();
                if dist > 3.5 && fwd != Vec3::ZERO && (rel / dist).dot(fwd) < -0.25 {
                    continue;
                }
                if dist > max_d * 0.65 && (idx & 1) == 1 {
                    continue;
                }

                let spatial_phase = seed.phase + seed.position.x * 0.17 + seed.position.z * 0.13;
                let gust_curr =
                    monorok_core::det_sin(curr_time_sec * layer.wind_speed + spatial_phase);
                let gust_prev =
                    monorok_core::det_sin(prev_time_sec * layer.wind_speed + spatial_phase);
                let bend_curr = (0.45 + 0.55 * gust_curr) * layer.wind_strength * seed.scale;
                let bend_prev = (0.45 + 0.55 * gust_prev) * layer.wind_strength * seed.scale;

                let sc = seed.scale;
                let c = seed.yaw_cos * sc;
                let s = seed.yaw_sin * sc;
                out.push(DirectGpuInstanceDesc {
                    mesh_asset_id: layer.mesh_asset_id,
                    material_slot: layer.material_slot,
                    custom_id: 0x00FF_1000 + (idx as u32),
                    cast_shadows: layer.cast_shadows,
                    transform_3x4: [
                        [c, wdx * bend_curr, s, seed.position.x],
                        [0.0, sc, 0.0, seed.position.y],
                        [-s, wdz * bend_curr, c, seed.position.z],
                    ],
                    prev_transform_3x4: [
                        [c, wdx * bend_prev, s, seed.position.x],
                        [0.0, sc, 0.0, seed.position.y],
                        [-s, wdz * bend_prev, c, seed.position.z],
                    ],
                });
            }
        }

        if !self.gpu_vfx_engaged && !self.vfx_emitters.is_empty() && out.len() < max_instances {
            let view_fwd = if fwd == Vec3::ZERO { Vec3::NEG_Z } else { fwd };
            let cam_right = {
                let r = view_fwd.cross(Vec3::Y).normalize_or_zero();
                if r == Vec3::ZERO {
                    Vec3::X
                } else {
                    r
                }
            };
            let cam_up = cam_right.cross(view_fwd).normalize_or_zero();
            let normal_z = -view_fwd;

            for (ei, em) in self.vfx_emitters.iter().enumerate() {
                for (pi, p) in em.particles.iter().enumerate() {
                    if out.len() >= max_instances {
                        return;
                    }
                    let t = (p.age_sec / p.lifetime_sec.max(1e-3)).clamp(0.0, 1.0);
                    let size = (em.desc.start_size + (em.desc.end_size - em.desc.start_size) * t)
                        .max(0.005);
                    let speed = p.velocity.length();
                    let (rx, uy) = if speed > 1e-3 && em.desc.velocity_stretch > 0.0 {
                        let v_dir = p.velocity / speed;
                        let stretch = size + speed * em.desc.velocity_stretch;
                        let side = v_dir.cross(view_fwd).normalize_or_zero();
                        let safe_side = if side == Vec3::ZERO { cam_right } else { side };
                        (safe_side * size, v_dir * stretch)
                    } else {
                        (cam_right * size, cam_up * size)
                    };
                    let nz = normal_z * size;
                    out.push(DirectGpuInstanceDesc {
                        mesh_asset_id: Self::VFX_QUAD_MESH_ID,
                        material_slot: em.desc.material_slot,
                        custom_id: 0x00FF_8000 + ((ei as u32) << 10) + (pi as u32),
                        cast_shadows: false,
                        transform_3x4: [
                            [rx.x, uy.x, nz.x, p.position.x],
                            [rx.y, uy.y, nz.y, p.position.y],
                            [rx.z, uy.z, nz.z, p.position.z],
                        ],
                        prev_transform_3x4: [
                            [rx.x, uy.x, nz.x, p.prev_position.x],
                            [rx.y, uy.y, nz.y, p.prev_position.y],
                            [rx.z, uy.z, nz.z, p.prev_position.z],
                        ],
                    });
                }
            }
        }
    }

    #[cfg(feature = "animation")]
    pub fn register_skinned_rig(&mut self, rig: RuntimeSkinnedRig) {
        let v_count = rig.bind_vertices.len();
        let uvs = self
            .meshes
            .get(&rig.mesh_asset_id)
            .map(|m| m.uvs.clone())
            .unwrap_or_default();
        let mut bind_positions = Vec::with_capacity(v_count);
        let mut bind_normals = Vec::with_capacity(v_count);
        let mut bind_uvs = Vec::with_capacity(v_count);
        let mut bone_indices = Vec::with_capacity(v_count);
        let mut bone_weights = Vec::with_capacity(v_count);
        for (i, bv) in rig.bind_vertices.iter().enumerate() {
            bind_positions.push([bv.bind_position.x, bv.bind_position.y, bv.bind_position.z]);
            let bn = rig.bind_normals.get(i).copied().unwrap_or(Vec3::Y);
            bind_normals.push([bn.x, bn.y, bn.z]);
            bind_uvs.push(uvs.get(i).copied().unwrap_or([0.0, 0.0]));
            bone_indices.push([
                u32::from(bv.bone_indices[0]),
                u32::from(bv.bone_indices[1]),
                u32::from(bv.bone_indices[2]),
                u32::from(bv.bone_indices[3]),
            ]);
            bone_weights.push(bv.bone_weights);
        }
        self.gpu_skin_streams.insert(
            rig.mesh_asset_id,
            GpuSkinStreamData {
                bind_positions,
                bind_normals,
                bind_uvs,
                bone_indices,
                bone_weights,
                curr_bones: Vec::new(),
                prev_bones: Vec::new(),
            },
        );
        self.skinned_rigs.insert(rig.mesh_asset_id, rig);
    }

    #[cfg(feature = "animation")]
    #[must_use]
    pub fn skinned_rig_count(&self) -> usize {
        self.skinned_rigs.len()
    }

    #[cfg(feature = "animation")]
    pub fn set_skinned_animation(
        &mut self,
        mesh_asset_id: u32,
        clip_index: usize,
        playback_speed: f32,
        looping: bool,
    ) -> bool {
        let Some(rig) = self.skinned_rigs.get_mut(&mesh_asset_id) else {
            return false;
        };
        if clip_index >= rig.clips.len() {
            return false;
        }
        rig.active_clip = clip_index;
        rig.playback_speed = playback_speed;
        rig.looping = looping;
        rig.playing = true;
        true
    }

    #[cfg(feature = "animation")]
    fn compute_skinned_bounds_from_palette(
        bind_sphere: (Vec3, f32),
        palette: &[monorok_math::Mat4],
    ) -> (Vec3, f32) {
        if palette.is_empty() {
            return bind_sphere;
        }
        let (bind_center, bind_radius) = bind_sphere;
        let mut min_c = Vec3::splat(f32::INFINITY);
        let mut max_c = Vec3::splat(f32::NEG_INFINITY);
        for mat in palette {
            let c = mat.transform_point3(bind_center);
            min_c = min_c.min(c);
            max_c = max_c.max(c);
        }
        let center = (min_c + max_c) * 0.5;
        let mut max_r = 0.01_f32;
        for mat in palette {
            let c = mat.transform_point3(bind_center);
            let sx = Vec3::new(mat.cols[0][0], mat.cols[0][1], mat.cols[0][2]).length();
            let sy = Vec3::new(mat.cols[1][0], mat.cols[1][1], mat.cols[1][2]).length();
            let sz = Vec3::new(mat.cols[2][0], mat.cols[2][1], mat.cols[2][2]).length();
            let max_scale = sx.max(sy).max(sz);
            let r_k = (c - center).length() + bind_radius * max_scale;
            if r_k > max_r {
                max_r = r_k;
            }
        }
        (center, max_r)
    }

    #[cfg(feature = "animation")]
    #[allow(clippy::too_many_lines)]
    pub fn step_all_skinned_rigs(&mut self, dt_sec: f32) -> usize {
        if self.skinned_rigs.is_empty() || dt_sec <= 0.0 {
            return 0;
        }
        let Self {
            ref mut meshes,
            ref mut mesh_bounding_spheres,
            ref mesh_bind_bounding_spheres,
            ref mut prev_deformable_positions,
            ref mut gpu_skin_streams,
            use_gpu_compute_skinning,
            ref mut skinned_rigs,
            ref mut skin_local_pose_scratch,
            ref mut skin_model_pose_scratch,
            ref mut skin_palette_scratch,
            ref mut dirty_deformable_meshes,
            ..
        } = *self;

        let mut count = 0usize;
        for (&mesh_id, rig) in skinned_rigs.iter_mut() {
            if !rig.playing || rig.clips.is_empty() || rig.skeleton.is_empty() {
                continue;
            }
            rig.time_sec += dt_sec * rig.playback_speed;
            let clip_idx = rig.active_clip.min(rig.clips.len() - 1);
            rig.clips[clip_idx].sample(
                &rig.skeleton,
                rig.time_sec,
                rig.looping,
                skin_local_pose_scratch,
            );
            if rig
                .skeleton
                .evaluate_skinning_palette(
                    skin_local_pose_scratch,
                    skin_model_pose_scratch,
                    skin_palette_scratch,
                )
                .is_err()
            {
                continue;
            }

            let has_gpu_stream = if let Some(stream) = gpu_skin_streams.get_mut(&mesh_id) {
                if stream.curr_bones.is_empty() {
                    stream
                        .prev_bones
                        .extend(skin_palette_scratch.iter().map(|m| m.cols));
                } else {
                    stream.prev_bones.clear();
                    stream.prev_bones.extend_from_slice(&stream.curr_bones);
                }
                stream.curr_bones.clear();
                stream
                    .curr_bones
                    .extend(skin_palette_scratch.iter().map(|m| m.cols));
                true
            } else {
                false
            };

            let Some(mesh) = meshes.get_mut(&mesh_id) else {
                continue;
            };
            let v_count = rig.bind_vertices.len();
            if !mesh.deformable || mesh.positions.len() != v_count {
                continue;
            }

            if use_gpu_compute_skinning && has_gpu_stream {
                let bind_bs = mesh_bind_bounding_spheres
                    .get(&mesh_id)
                    .copied()
                    .unwrap_or_else(|| mesh.compute_bounding_sphere());
                mesh_bounding_spheres.insert(
                    mesh_id,
                    Self::compute_skinned_bounds_from_palette(bind_bs, skin_palette_scratch),
                );
                dirty_deformable_meshes.insert(mesh_id);
                count += 1;
                continue;
            }

            rig.dual_buffer
                .skin_frame(&rig.bind_vertices, skin_palette_scratch);

            if mesh.normals.len() != v_count {
                mesh.normals.resize(v_count, [0.0, 1.0, 0.0]);
            }
            let prev_slice = prev_deformable_positions
                .entry(mesh_id)
                .or_insert_with(|| vec![[0.0; 3]; v_count]);
            if prev_slice.len() != v_count {
                prev_slice.resize(v_count, [0.0; 3]);
            }

            for vi in 0..v_count {
                let cp = rig.dual_buffer.current_positions[vi];
                let pp = rig.dual_buffer.previous_positions[vi];
                mesh.positions[vi] = [cp.x, cp.y, cp.z];
                prev_slice[vi] = [pp.x, pp.y, pp.z];

                let bind_nrm = rig.bind_normals.get(vi).copied().unwrap_or(Vec3::Y);
                let vtx = &rig.bind_vertices[vi];
                let mut n_acc = Vec3::ZERO;
                for lane in 0..4 {
                    let w = vtx.bone_weights[lane];
                    if w > 0.0 {
                        let mat = skin_palette_scratch
                            .get(vtx.bone_indices[lane] as usize)
                            .copied()
                            .unwrap_or(monorok_math::Mat4::IDENTITY);
                        let c0 = Vec3::new(mat.cols[0][0], mat.cols[0][1], mat.cols[0][2]);
                        let c1 = Vec3::new(mat.cols[1][0], mat.cols[1][1], mat.cols[1][2]);
                        let c2 = Vec3::new(mat.cols[2][0], mat.cols[2][1], mat.cols[2][2]);
                        n_acc += (c0 * bind_nrm.x + c1 * bind_nrm.y + c2 * bind_nrm.z) * w;
                    }
                }
                let n = n_acc.normalize_or_zero();
                mesh.normals[vi] = if n == Vec3::ZERO {
                    [0.0, 1.0, 0.0]
                } else {
                    [n.x, n.y, n.z]
                };
            }

            mesh_bounding_spheres.insert(mesh_id, mesh.compute_bounding_sphere());
            dirty_deformable_meshes.insert(mesh_id);
            count += 1;
        }
        count
    }
}
