use monorok_math::Vec3;

use super::{EngineAssetStore, MeshLodStep, RuntimeMeshAsset};

impl EngineAssetStore {
    #[must_use]
    pub fn mesh_bounding_sphere(&self, mesh_asset_id: u32) -> (Vec3, f32) {
        self.mesh_bounding_spheres
            .get(&mesh_asset_id)
            .copied()
            .unwrap_or((Vec3::ZERO, 1.0))
    }

    /// Associates sorted distance LOD steps (`LOD1..LODn`) with `base_mesh_id`.
    pub fn register_mesh_lod_chain(&mut self, base_mesh_id: u32, mut lods: Vec<MeshLodStep>) {
        lods.sort_by(|a, b| a.min_distance_m.total_cmp(&b.min_distance_m));
        if lods.is_empty() {
            self.mesh_lod_chains.remove(&base_mesh_id);
        } else {
            self.mesh_lod_chains.insert(base_mesh_id, lods);
        }
    }

    /// Generates decimated LOD meshes (`(min_distance_m, target_ratio)`) from `base_mesh_id`,
    /// registers them on this store, and wires the automatic LOD chain, returning new mesh IDs.
    pub fn build_auto_lod_chain(
        &mut self,
        base_mesh_id: u32,
        distances_and_ratios: &[(f32, f32)],
    ) -> Vec<u32> {
        let Some(base_mesh) = self.meshes.get(&base_mesh_id).cloned() else {
            return Vec::new();
        };
        let mut created_ids = Vec::with_capacity(distances_and_ratios.len());
        let mut steps = Vec::with_capacity(distances_and_ratios.len());
        for &(dist, ratio) in distances_and_ratios {
            let decimated = base_mesh.generate_lod(ratio);
            let id = self.register_mesh(decimated);
            created_ids.push(id);
            steps.push(MeshLodStep {
                min_distance_m: dist.max(0.0),
                mesh_asset_id: id,
            });
        }
        self.register_mesh_lod_chain(base_mesh_id, steps);
        created_ids
    }

    /// Resolves the active LOD `mesh_asset_id` for `base_mesh_id` at `camera_distance_m`.
    #[must_use]
    pub fn resolve_mesh_lod(&self, base_mesh_id: u32, camera_distance_m: f32) -> u32 {
        let Some(steps) = self.mesh_lod_chains.get(&base_mesh_id) else {
            return base_mesh_id;
        };
        let mut chosen = base_mesh_id;
        for step in steps {
            if camera_distance_m >= step.min_distance_m
                && self.meshes.contains_key(&step.mesh_asset_id)
            {
                chosen = step.mesh_asset_id;
            }
        }
        chosen
    }

    pub fn insert_mesh(&mut self, mesh_asset_id: u32, mesh: RuntimeMeshAsset) {
        let bs = mesh.compute_bounding_sphere();
        if mesh.deformable {
            self.prev_deformable_positions
                .insert(mesh_asset_id, mesh.positions.clone());
        } else {
            self.prev_deformable_positions.remove(&mesh_asset_id);
        }
        self.mesh_bounding_spheres.insert(mesh_asset_id, bs);
        self.mesh_bind_bounding_spheres.insert(mesh_asset_id, bs);
        self.meshes.insert(mesh_asset_id, mesh);
        self.topology_generation = self.topology_generation.wrapping_add(1);
    }

    pub fn register_mesh(&mut self, mesh: RuntimeMeshAsset) -> u32 {
        let next_id = self
            .meshes
            .keys()
            .rev()
            .find(|&&k| k < Self::TERRAIN_MESH_ID)
            .map_or(2, |&k| k + 1);
        self.insert_mesh(next_id, mesh);
        next_id
    }

    /// Unloads a streamed or dynamic mesh from [`EngineAssetStore`] and advances `topology_generation`.
    pub fn remove_mesh(&mut self, mesh_asset_id: u32) -> bool {
        self.prev_deformable_positions.remove(&mesh_asset_id);
        self.deformable_vertex_colors.remove(&mesh_asset_id);
        self.mesh_bounding_spheres.remove(&mesh_asset_id);
        self.mesh_bind_bounding_spheres.remove(&mesh_asset_id);
        self.mesh_lod_chains.remove(&mesh_asset_id);
        self.gpu_skin_streams.remove(&mesh_asset_id);
        #[cfg(feature = "animation")]
        self.skinned_rigs.remove(&mesh_asset_id);
        self.dirty_deformable_meshes.remove(&mesh_asset_id);
        self.dirty_deformable_full_rebuild.remove(&mesh_asset_id);
        let existed = self.meshes.remove(&mesh_asset_id).is_some();
        if existed {
            self.topology_generation = self.topology_generation.wrapping_add(1);
        }
        existed
    }

    pub fn update_deformable_mesh(
        &mut self,
        mesh_asset_id: u32,
        new_positions: Vec<[f32; 3]>,
        new_normals: Vec<[f32; 3]>,
    ) -> bool {
        let Some(entry) = self.meshes.get_mut(&mesh_asset_id) else {
            return false;
        };
        if !entry.deformable
            || entry.positions.len() != new_positions.len()
            || new_normals.len() != new_positions.len()
        {
            return false;
        }
        let prev = std::mem::replace(&mut entry.positions, new_positions);
        self.prev_deformable_positions.insert(mesh_asset_id, prev);
        entry.normals = new_normals;
        let bs = entry.compute_bounding_sphere();
        self.mesh_bounding_spheres.insert(mesh_asset_id, bs);
        self.dirty_deformable_meshes.insert(mesh_asset_id);
        true
    }

    /// Zero-allocation slice update for deformable mesh positions and normals (`AR-001`, `GEN-008`).
    ///
    /// Copies existing positions into `prev_deformable_positions` without reallocating once warmed
    /// up, copies `new_positions` and `new_normals` in place, updates bounding spheres, and marks
    /// the mesh dirty for GPU BLAS refit.
    pub fn update_deformable_mesh_slices(
        &mut self,
        id: u32,
        new_positions: &[[f32; 3]],
        new_normals: &[[f32; 3]],
    ) -> bool {
        let Some(entry) = self.meshes.get_mut(&id) else {
            return false;
        };
        let v_len = new_positions.len();
        if !entry.deformable || entry.positions.len() != v_len || new_normals.len() != v_len {
            return false;
        }
        let prev = self.prev_deformable_positions.entry(id).or_default();
        prev.clear();
        prev.extend_from_slice(&entry.positions);
        entry.positions.copy_from_slice(new_positions);
        if entry.normals.len() == v_len {
            entry.normals.copy_from_slice(new_normals);
        } else {
            entry.normals.clear();
            entry.normals.extend_from_slice(new_normals);
        }
        let bs = entry.compute_bounding_sphere();
        self.mesh_bounding_spheres.insert(id, bs);
        self.dirty_deformable_meshes.insert(id);
        true
    }

    /// Zero-allocation slice update for deformable mesh positions, normals, UVs, and linear RGBA
    /// per-vertex colors (`AR-001`, `GEN-008`).
    pub fn update_deformable_mesh_with_uvs_and_colors_slices(
        &mut self,
        id: u32,
        new_positions: &[[f32; 3]],
        new_normals: &[[f32; 3]],
        new_uvs: &[[f32; 2]],
        new_colors: &[[f32; 4]],
    ) -> bool {
        let Some(entry) = self.meshes.get_mut(&id) else {
            return false;
        };
        let v_len = new_positions.len();
        if !entry.deformable
            || entry.positions.len() != v_len
            || new_normals.len() != v_len
            || new_uvs.len() != v_len
            || (!new_colors.is_empty() && new_colors.len() != v_len)
        {
            return false;
        }
        let prev = self.prev_deformable_positions.entry(id).or_default();
        prev.clear();
        prev.extend_from_slice(new_positions);
        entry.positions.copy_from_slice(new_positions);
        if entry.normals.len() == v_len {
            entry.normals.copy_from_slice(new_normals);
        } else {
            entry.normals.clear();
            entry.normals.extend_from_slice(new_normals);
        }
        if entry.uvs.len() == v_len {
            entry.uvs.copy_from_slice(new_uvs);
        } else {
            entry.uvs.clear();
            entry.uvs.extend_from_slice(new_uvs);
        }
        if new_colors.is_empty() {
            self.deformable_vertex_colors.remove(&id);
        } else {
            let dst = self.deformable_vertex_colors.entry(id).or_default();
            dst.clear();
            dst.extend(
                new_colors
                    .iter()
                    .copied()
                    .map(Self::pack_linear_rgba_vertex_color),
            );
        }
        let bs = entry.compute_bounding_sphere();
        self.mesh_bounding_spheres.insert(id, bs);
        self.dirty_deformable_meshes.insert(id);
        self.dirty_deformable_full_rebuild.insert(id);
        true
    }

    /// Zero-allocation in-place deformable mesh mutator (`AR-001`, `GEN-008`).
    ///
    /// Preserves current positions into `prev_deformable_positions` without allocating once warmed
    /// up, invokes `f(&mut positions, &mut normals, &mut uvs, &mut linear_rgba_colors)`, packs any
    /// written colors, recomputes bounding spheres, and marks the mesh dirty.
    pub fn mutate_deformable_mesh_in_place<F>(&mut self, id: u32, f: F) -> bool
    where
        F: FnOnce(&mut Vec<[f32; 3]>, &mut Vec<[f32; 3]>, &mut Vec<[f32; 2]>, &mut Vec<[f32; 4]>),
    {
        let Some(entry) = self.meshes.get_mut(&id) else {
            return false;
        };
        if !entry.deformable {
            return false;
        }
        let prev = self.prev_deformable_positions.entry(id).or_default();
        prev.clear();
        prev.extend_from_slice(&entry.positions);

        self.deformable_color_scratch.clear();
        f(
            &mut entry.positions,
            &mut entry.normals,
            &mut entry.uvs,
            &mut self.deformable_color_scratch,
        );

        let v_len = entry.positions.len();
        if entry.normals.len() != v_len {
            entry.normals.resize(v_len, [0.0, 1.0, 0.0]);
        }
        if entry.uvs.len() != v_len {
            entry.uvs.resize(v_len, [0.0, 0.0]);
        }
        if prev.len() != v_len {
            prev.clear();
            prev.extend_from_slice(&entry.positions);
        }
        if !self.deformable_color_scratch.is_empty() && self.deformable_color_scratch.len() == v_len
        {
            let dst = self.deformable_vertex_colors.entry(id).or_default();
            dst.clear();
            dst.extend(
                self.deformable_color_scratch
                    .iter()
                    .copied()
                    .map(Self::pack_linear_rgba_vertex_color),
            );
            self.dirty_deformable_full_rebuild.insert(id);
        }
        let bs = entry.compute_bounding_sphere();
        self.mesh_bounding_spheres.insert(id, bs);
        self.dirty_deformable_meshes.insert(id);
        true
    }

    /// Packs a linear-light `[r, g, b, a]` vertex color (`0.0..=1.0`) into a non-zero `u32`
    /// (`sqrt` gamma-2.0 `R8G8B8` + linear `A8`, reserving `0` for default `[1, 1, 1, 1]`).
    #[must_use]
    pub fn pack_linear_rgba_vertex_color(rgba: [f32; 4]) -> u32 {
        let enc_rgb = |v: f32| (v.clamp(0.0, 1.0).sqrt() * 255.0).round() as u32;
        let r8 = enc_rgb(rgba[0]) & 0xFF;
        let g8 = enc_rgb(rgba[1]) & 0xFF;
        let b8 = enc_rgb(rgba[2]) & 0xFF;
        let a8 = ((rgba[3].clamp(0.0, 1.0) * 255.0).round() as u32) & 0xFF;
        let packed = r8 | (g8 << 8) | (b8 << 16) | (a8 << 24);
        if packed == 0 {
            1
        } else {
            packed
        }
    }

    /// Updates positions, normals, dynamic flipbook UVs, and packed per-vertex colors on a
    /// deformable sprite/ribbon pool mesh without bumping `topology_generation`.
    pub fn update_deformable_mesh_with_uvs_and_colors(
        &mut self,
        mesh_asset_id: u32,
        new_positions: Vec<[f32; 3]>,
        new_normals: Vec<[f32; 3]>,
        new_uvs: Vec<[f32; 2]>,
        packed_colors: Vec<u32>,
    ) -> bool {
        let Some(entry) = self.meshes.get_mut(&mesh_asset_id) else {
            return false;
        };
        let v_len = new_positions.len();
        if !entry.deformable
            || entry.positions.len() != v_len
            || new_normals.len() != v_len
            || new_uvs.len() != v_len
            || (!packed_colors.is_empty() && packed_colors.len() != v_len)
        {
            return false;
        }
        // Snap previous positions to current on pooled dynamic sprites so recycled particle quads
        // never synthesize giant cross-map velocity vectors!
        self.prev_deformable_positions
            .insert(mesh_asset_id, new_positions.clone());
        entry.positions = new_positions;
        entry.normals = new_normals;
        entry.uvs = new_uvs;
        if packed_colors.is_empty() {
            self.deformable_vertex_colors.remove(&mesh_asset_id);
        } else {
            self.deformable_vertex_colors
                .insert(mesh_asset_id, packed_colors);
        }
        let bs = entry.compute_bounding_sphere();
        self.mesh_bounding_spheres.insert(mesh_asset_id, bs);
        self.dirty_deformable_meshes.insert(mesh_asset_id);
        self.dirty_deformable_full_rebuild.insert(mesh_asset_id);
        true
    }

    /// Consumes whether `mesh_asset_id` requires a full `BLAS` rebuild (`BUILD`) due to UV/color/cell
    /// repacking, returning `false` when an in-place position/normal refit (`UPDATE`) suffices.
    #[must_use]
    pub fn take_deformable_full_rebuild(&mut self, mesh_asset_id: u32) -> bool {
        self.dirty_deformable_full_rebuild.remove(&mesh_asset_id)
    }

    #[must_use]
    pub fn deformable_vertex_colors(&self, mesh_id: u32) -> Option<&[u32]> {
        self.deformable_vertex_colors
            .get(&mesh_id)
            .map(Vec::as_slice)
    }

    pub fn take_dirty_deformable_meshes(&mut self) -> Vec<u32> {
        let out: Vec<u32> = self.dirty_deformable_meshes.iter().copied().collect();
        self.dirty_deformable_meshes.clear();
        out
    }

    /// Drains dirty deformable mesh IDs into `out` while retaining caller capacity (`GEN-008`).
    pub fn drain_dirty_deformable_meshes_into(&mut self, out: &mut Vec<u32>) {
        out.clear();
        out.extend(self.dirty_deformable_meshes.iter().copied());
        self.dirty_deformable_meshes.clear();
    }
}
