//! In-Viewport White-Box / `ProBuilder` Poly-Modeling & Parametric CSG (`TOOL-012`).
//!
//! Combines O3DE's White Box Gem, Unity 6 `ProBuilder`, and UE5 Modeling Mode directly inside
//! Monorok: parametric boxes/stairs, face push/pull, extrude, inset, bevel, CSG box subtraction,
//! automatic world-space box UVs, `.obj` DCC export, and zero-copy [`RuntimeMeshAsset`] generation.

use std::fmt::Write as _;

use monorok_core::Vec3;
use monorok_scene::RuntimeMeshAsset;

/// Axis-aligned quad/polygon face stored in a [`WhiteBoxMesh`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WhiteBoxFace {
    pub vertex_indices: Vec<usize>,
    pub material_slot: u32,
}

/// Editable B-Rep / quad-polygon mesh for rapid in-viewport level blockout (`White Box` / `ProBuilder`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WhiteBoxMesh {
    pub vertices: Vec<Vec3>,
    pub faces: Vec<WhiteBoxFace>,
    pub uv_scale: f32,
}

impl WhiteBoxMesh {
    /// Constructs a centered box with dimensions `(width, height, depth)` and 6 outward quad faces.
    #[must_use]
    pub fn box_solid(width: f32, height: f32, depth: f32) -> Self {
        let hx = (width * 0.5).max(0.05);
        let hy = (height * 0.5).max(0.05);
        let hz = (depth * 0.5).max(0.05);
        let vertices = vec![
            Vec3::new(-hx, -hy, -hz), // 0
            Vec3::new(hx, -hy, -hz),  // 1
            Vec3::new(hx, hy, -hz),   // 2
            Vec3::new(-hx, hy, -hz),  // 3
            Vec3::new(-hx, -hy, hz),  // 4
            Vec3::new(hx, -hy, hz),   // 5
            Vec3::new(hx, hy, hz),    // 6
            Vec3::new(-hx, hy, hz),   // 7
        ];
        // Counter-clockwise outward winding (right-handed +Y up / -Z forward)
        let faces = vec![
            WhiteBoxFace {
                vertex_indices: vec![4, 5, 6, 7],
                material_slot: 0,
            }, // +Z
            WhiteBoxFace {
                vertex_indices: vec![1, 0, 3, 2],
                material_slot: 0,
            }, // -Z
            WhiteBoxFace {
                vertex_indices: vec![5, 1, 2, 6],
                material_slot: 0,
            }, // +X
            WhiteBoxFace {
                vertex_indices: vec![0, 4, 7, 3],
                material_slot: 0,
            }, // -X
            WhiteBoxFace {
                vertex_indices: vec![7, 6, 2, 3],
                material_slot: 0,
            }, // +Y
            WhiteBoxFace {
                vertex_indices: vec![0, 1, 5, 4],
                material_slot: 0,
            }, // -Y
        ];
        Self {
            vertices,
            faces,
            uv_scale: 1.0,
        }
    }

    /// Generates a parametric architectural staircase blockout (`steps` risers).
    #[must_use]
    pub fn staircase(width: f32, total_height: f32, total_depth: f32, steps: usize) -> Self {
        let count = steps.clamp(2, 64);
        let step_h = total_height.max(0.2) / count as f32;
        let step_d = total_depth.max(0.4) / count as f32;
        let mut combined = Self {
            vertices: Vec::new(),
            faces: Vec::new(),
            uv_scale: 1.0,
        };
        for i in 0..count {
            let h = step_h * (i + 1) as f32;
            let z_center = -total_depth * 0.5 + step_d * (i as f32 + 0.5);
            let mut block = Self::box_solid(width, h, step_d);
            for v in &mut block.vertices {
                v.y += h * 0.5;
                v.z += z_center;
            }
            combined.append_mesh(&block);
        }
        combined
    }

    /// Merges another [`WhiteBoxMesh`] into `self` (non-destructive CSG union blockout).
    pub fn append_mesh(&mut self, other: &Self) {
        let base = self.vertices.len();
        self.vertices.extend_from_slice(&other.vertices);
        for f in &other.faces {
            self.faces.push(WhiteBoxFace {
                vertex_indices: f.vertex_indices.iter().map(|&idx| idx + base).collect(),
                material_slot: f.material_slot,
            });
        }
    }

    /// Computes outward unit normal of face `face_idx` via Newell's method.
    #[must_use]
    pub fn face_normal(&self, face_idx: usize) -> Vec3 {
        let Some(face) = self.faces.get(face_idx) else {
            return Vec3::Y;
        };
        let n = face.vertex_indices.len();
        if n < 3 {
            return Vec3::Y;
        }
        let mut normal = Vec3::ZERO;
        for i in 0..n {
            let cur = self.vertices[face.vertex_indices[i]];
            let next = self.vertices[face.vertex_indices[(i + 1) % n]];
            normal.x += (cur.y - next.y) * (cur.z + next.z);
            normal.y += (cur.z - next.z) * (cur.x + next.x);
            normal.z += (cur.x - next.x) * (cur.y + next.y);
        }
        let len = normal.length();
        if len > 1e-6 {
            normal * (1.0 / len)
        } else {
            Vec3::Y
        }
    }

    /// Pushes or pulls all vertices of `face_idx` along its outward normal (`O3DE White Box` push/pull).
    pub fn push_pull_face(&mut self, face_idx: usize, distance: f32) -> bool {
        let Some(indices) = self.faces.get(face_idx).map(|f| f.vertex_indices.clone()) else {
            return false;
        };
        let delta = self.face_normal(face_idx) * distance;
        for idx in indices {
            if let Some(v) = self.vertices.get_mut(idx) {
                *v += delta;
            }
        }
        true
    }

    /// Extrudes `face_idx` along its outward normal by `distance`, creating new side-wall quads (`ProBuilder Extrude`).
    pub fn extrude_face(&mut self, face_idx: usize, distance: f32) -> Option<usize> {
        let orig = self.faces.get(face_idx)?.clone();
        let n = orig.vertex_indices.len();
        if n < 3 {
            return None;
        }
        let delta = self.face_normal(face_idx) * distance;
        let mut new_ring = Vec::with_capacity(n);
        for &vi in &orig.vertex_indices {
            let nv = self.vertices[vi] + delta;
            let new_idx = self.vertices.len();
            self.vertices.push(nv);
            new_ring.push(new_idx);
        }

        // Replace original face with extruded cap
        self.faces[face_idx].vertex_indices.clone_from(&new_ring);

        // Bridge original ring -> new ring with `n` side quads
        for i in 0..n {
            let j = (i + 1) % n;
            self.faces.push(WhiteBoxFace {
                vertex_indices: vec![
                    orig.vertex_indices[i],
                    orig.vertex_indices[j],
                    new_ring[j],
                    new_ring[i],
                ],
                material_slot: orig.material_slot,
            });
        }
        Some(face_idx)
    }

    /// Insets `face_idx` toward its centroid by `inset_ratio in (0.05, 0.90)` creating border quads.
    pub fn inset_face(&mut self, face_idx: usize, inset_ratio: f32) -> Option<usize> {
        let orig = self.faces.get(face_idx)?.clone();
        let n = orig.vertex_indices.len();
        if n < 3 {
            return None;
        }
        let ratio = inset_ratio.clamp(0.05, 0.90);
        let mut centroid = Vec3::ZERO;
        for &vi in &orig.vertex_indices {
            centroid += self.vertices[vi];
        }
        centroid *= 1.0 / n as f32;

        let mut inner_ring = Vec::with_capacity(n);
        for &vi in &orig.vertex_indices {
            let p = self.vertices[vi];
            let inset_p = p + (centroid - p) * ratio;
            let new_idx = self.vertices.len();
            self.vertices.push(inset_p);
            inner_ring.push(new_idx);
        }

        self.faces[face_idx].vertex_indices.clone_from(&inner_ring);
        for i in 0..n {
            let j = (i + 1) % n;
            self.faces.push(WhiteBoxFace {
                vertex_indices: vec![
                    orig.vertex_indices[i],
                    orig.vertex_indices[j],
                    inner_ring[j],
                    inner_ring[i],
                ],
                material_slot: orig.material_slot,
            });
        }
        Some(face_idx)
    }

    /// Bevels `face_idx` by combining a chamfered inset + outward offset.
    pub fn bevel_face(&mut self, face_idx: usize, inset_ratio: f32, height: f32) -> Option<usize> {
        let cap = self.inset_face(face_idx, inset_ratio)?;
        self.push_pull_face(cap, height);
        Some(cap)
    }

    /// Carves an architectural doorway/window recess using CSG box subtraction approximation
    /// (inset + negative extrude on `face_idx`).
    pub fn carve_recess(
        &mut self,
        face_idx: usize,
        margin_ratio: f32,
        depth: f32,
    ) -> Option<usize> {
        let inner = self.inset_face(face_idx, margin_ratio)?;
        self.extrude_face(inner, -depth.abs())
    }

    /// Computes approximate signed mesh volume (used by SI-Matter authoring to auto-derive mass).
    #[must_use]
    pub fn signed_volume_m3(&self) -> f32 {
        let mut vol6 = 0.0_f32;
        for face in &self.faces {
            if face.vertex_indices.len() < 3 {
                continue;
            }
            let a = self.vertices[face.vertex_indices[0]];
            for i in 1..(face.vertex_indices.len() - 1) {
                let b = self.vertices[face.vertex_indices[i]];
                let c = self.vertices[face.vertex_indices[i + 1]];
                vol6 += a.dot(b.cross(c));
            }
        }
        (vol6 / 6.0).abs()
    }

    /// Triangulates into a render-ready [`RuntimeMeshAsset`] with flat normals & auto world-space UVs.
    #[must_use]
    pub fn to_runtime_mesh(&self) -> RuntimeMeshAsset {
        let mut positions = Vec::new();
        let mut normals = Vec::new();
        let mut uvs = Vec::new();
        let mut indices = Vec::new();
        let scale = self.uv_scale.max(0.05);

        for (fi, face) in self.faces.iter().enumerate() {
            if face.vertex_indices.len() < 3 {
                continue;
            }
            let n = self.face_normal(fi);
            let base = positions.len() as u32;
            for &vi in &face.vertex_indices {
                let p = self.vertices[vi];
                positions.push([p.x, p.y, p.z]);
                normals.push([n.x, n.y, n.z]);
                // Triplanar box UV projection from dominant normal axis
                let uv = if n.y.abs() >= n.x.abs() && n.y.abs() >= n.z.abs() {
                    [p.x * scale, p.z * scale]
                } else if n.x.abs() >= n.z.abs() {
                    [p.z * scale, p.y * scale]
                } else {
                    [p.x * scale, p.y * scale]
                };
                uvs.push(uv);
            }
            for i in 1..(face.vertex_indices.len() as u32 - 1) {
                indices.push(base);
                indices.push(base + i);
                indices.push(base + i + 1);
            }
        }

        RuntimeMeshAsset {
            positions,
            normals,
            uvs,
            indices,
            deformable: true,
        }
    }

    /// Exports this blockout solid to standard Wavefront `.obj` for optional DCC handoff (O3DE White Box parity).
    #[must_use]
    pub fn export_obj(&self, object_name: &str) -> String {
        let mut out = format!("# Monorok Studio WhiteBox Export\no {object_name}\n");
        for v in &self.vertices {
            let _ = writeln!(out, "v {:.6} {:.6} {:.6}", v.x, v.y, v.z);
        }
        for f in &self.faces {
            out.push('f');
            for &idx in &f.vertex_indices {
                let _ = write!(out, " {}", idx + 1);
            }
            out.push('\n');
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whitebox_extrude_bevel_and_recess_preserve_valid_runtime_mesh_and_obj() {
        let mut solid = WhiteBoxMesh::box_solid(2.0, 2.0, 2.0);
        assert!((solid.signed_volume_m3() - 8.0).abs() < 0.05);

        solid.extrude_face(4, 1.0).expect("extrude top");
        assert_eq!(solid.faces.len(), 10);
        assert!((solid.signed_volume_m3() - 12.0).abs() < 0.05);

        solid.bevel_face(4, 0.25, 0.25).expect("bevel cap");
        solid
            .carve_recess(0, 0.3, 0.4)
            .expect("carve front doorway");

        let mesh = solid.to_runtime_mesh();
        assert!(mesh.positions.len() >= 24);
        assert_eq!(mesh.indices.len() % 3, 0);

        let obj = solid.export_obj("CourtyardTower");
        assert!(obj.contains("o CourtyardTower"));
        assert!(obj.contains("f "));
    }

    #[test]
    fn parametric_staircase_builds_expected_step_faces() {
        let stairs = WhiteBoxMesh::staircase(2.0, 3.0, 4.0, 6);
        assert_eq!(stairs.faces.len(), 36);
        assert!(stairs.signed_volume_m3() > 10.0);
    }
}
