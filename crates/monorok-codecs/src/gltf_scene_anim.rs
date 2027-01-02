//! Complete glTF 2.0 `.glb` multi-node scene hierarchy, PBR metallic-roughness material,
//! skeletal `skins` (`inverseBindMatrices`), and keyframe `animations` (`translation`,
//! `rotation`, `scale`) extractor and encoder (`SPEC.md AST-001`, `ANIM-001`, `ENT-010`).

use monorok_core::{Mat4, Quat, Vec2, Vec3, Vec4};

use crate::gltf_mesh::{
    decode_indices_accessor, decode_joints_accessor, decode_vec2_accessor, decode_vec3_accessor,
    decode_weights_accessor, decompose_gltf_node_matrix, read_f32_le, resolve_accessor,
    ExtractedGlbMesh, JsonParser, JsonVal,
};
use crate::{parse_glb_chunks, AssetError};

/// Metallic-roughness PBR material extracted from a glTF 2.0 `.glb` file (`AST-001`, `REN-006`).
#[derive(Clone, Debug, PartialEq)]
pub struct GlbPbrMaterial {
    pub name: String,
    pub base_color_factor: Vec4,
    pub metallic_factor: f32,
    pub roughness_factor: f32,
    pub emissive_factor: Vec3,
}

impl Default for GlbPbrMaterial {
    fn default() -> Self {
        Self {
            name: "DefaultPbr".to_string(),
            base_color_factor: Vec4::new(1.0, 1.0, 1.0, 1.0),
            metallic_factor: 0.0,
            roughness_factor: 0.5,
            emissive_factor: Vec3::ZERO,
        }
    }
}

/// Hierarchical scene node extracted from a glTF 2.0 `.glb` file (`AST-001`, `ENT-010`).
#[derive(Clone, Debug, PartialEq)]
pub struct GlbNode {
    pub name: String,
    pub translation: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
    pub children: Vec<usize>,
    pub mesh_index: Option<usize>,
    pub skin_index: Option<usize>,
    pub material_index: Option<usize>,
}

/// Skeletal joint hierarchy and `inverseBindMatrices` extracted from glTF 2.0 `skins` (`ANIM-001`).
#[derive(Clone, Debug, PartialEq)]
pub struct GlbSkin {
    pub name: String,
    pub joints: Vec<usize>,
    pub inverse_bind_matrices: Vec<Mat4>,
}

/// Target TRS property animated by a [`GlbAnimChannel`] (`ANIM-001`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GlbAnimPath {
    Translation,
    Rotation,
    Scale,
}

/// Keyframed animation channel targeting a [`GlbNode`] (`ANIM-001`).
#[derive(Clone, Debug, PartialEq)]
pub struct GlbAnimChannel {
    pub target_node: usize,
    pub path: GlbAnimPath,
    pub timestamps: Vec<f32>,
    pub translations: Vec<Vec3>,
    pub rotations: Vec<Quat>,
    pub scales: Vec<Vec3>,
}

/// Named animation clip extracted from glTF 2.0 `animations` (`ANIM-001`).
#[derive(Clone, Debug, PartialEq)]
pub struct GlbAnimation {
    pub name: String,
    pub duration_sec: f32,
    pub channels: Vec<GlbAnimChannel>,
}

/// Full multi-node scene, meshes, PBR materials, skins, and animations decoded from `.glb` (`AST-001`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ExtractedGlbScene {
    pub nodes: Vec<GlbNode>,
    pub root_nodes: Vec<usize>,
    pub meshes: Vec<ExtractedGlbMesh>,
    pub materials: Vec<GlbPbrMaterial>,
    pub skins: Vec<GlbSkin>,
    pub animations: Vec<GlbAnimation>,
}

fn decode_scalar_f32_accessor(root: &JsonVal, bin: &[u8], idx: usize) -> Option<Vec<f32>> {
    let av = resolve_accessor(root, bin, idx, 4)?;
    if av.component_type != 5126 {
        return None;
    }
    Some(
        (0..av.count)
            .map(|i| read_f32_le(&av.bytes[i * av.stride..i * av.stride + 4]))
            .collect(),
    )
}

fn decode_quat_accessor(root: &JsonVal, bin: &[u8], idx: usize) -> Option<Vec<Quat>> {
    let av = resolve_accessor(root, bin, idx, 16)?;
    if av.component_type != 5126 {
        return None;
    }
    Some(
        (0..av.count)
            .map(|i| {
                let s = &av.bytes[i * av.stride..];
                Quat::new(
                    read_f32_le(&s[0..4]),
                    read_f32_le(&s[4..8]),
                    read_f32_le(&s[8..12]),
                    read_f32_le(&s[12..16]),
                )
                .normalize()
            })
            .collect(),
    )
}

fn decode_mat4_accessor(root: &JsonVal, bin: &[u8], idx: usize) -> Option<Vec<Mat4>> {
    let av = resolve_accessor(root, bin, idx, 64)?;
    if av.component_type != 5126 {
        return None;
    }
    Some(
        (0..av.count)
            .map(|i| {
                let s = &av.bytes[i * av.stride..];
                let mut cols = [[0.0f32; 4]; 4];
                for (c, col) in cols.iter_mut().enumerate() {
                    for (r, elem) in col.iter_mut().enumerate() {
                        let off = (c * 4 + r) * 4;
                        *elem = read_f32_le(&s[off..off + 4]);
                    }
                }
                Mat4 { cols }
            })
            .collect(),
    )
}

fn parse_vec3_json(val: Option<&JsonVal>, default: Vec3) -> Vec3 {
    let Some(arr) = val.and_then(JsonVal::as_arr) else {
        return default;
    };
    if arr.len() < 3 {
        return default;
    }
    Vec3::new(
        arr[0].as_f32().unwrap_or(default.x),
        arr[1].as_f32().unwrap_or(default.y),
        arr[2].as_f32().unwrap_or(default.z),
    )
}

fn parse_vec4_json(val: Option<&JsonVal>, default: Vec4) -> Vec4 {
    let Some(arr) = val.and_then(JsonVal::as_arr) else {
        return default;
    };
    if arr.len() < 4 {
        return default;
    }
    Vec4::new(
        arr[0].as_f32().unwrap_or(default.x),
        arr[1].as_f32().unwrap_or(default.y),
        arr[2].as_f32().unwrap_or(default.z),
        arr[3].as_f32().unwrap_or(default.w),
    )
}

fn extract_mesh_entry(
    root: &JsonVal,
    bin: &[u8],
    mesh_obj: &JsonVal,
) -> Option<(ExtractedGlbMesh, Option<usize>)> {
    let prim = mesh_obj.get("primitives")?.as_arr()?.first()?;
    let mat_idx = prim.get("material").and_then(JsonVal::as_usize);
    let attrs = prim.get("attributes")?;
    let pos_idx = attrs.get("POSITION")?.as_usize()?;
    let positions = decode_vec3_accessor(root, bin, pos_idx)?;
    let normals = attrs
        .get("NORMAL")
        .and_then(JsonVal::as_usize)
        .and_then(|i| decode_vec3_accessor(root, bin, i))
        .unwrap_or_else(|| vec![Vec3::Y; positions.len()]);
    let uvs = attrs
        .get("TEXCOORD_0")
        .and_then(JsonVal::as_usize)
        .and_then(|i| decode_vec2_accessor(root, bin, i))
        .unwrap_or_else(|| vec![Vec2::ZERO; positions.len()]);
    let joint_indices = attrs
        .get("JOINTS_0")
        .and_then(JsonVal::as_usize)
        .and_then(|i| decode_joints_accessor(root, bin, i))
        .unwrap_or_default();
    let joint_weights = attrs
        .get("WEIGHTS_0")
        .and_then(JsonVal::as_usize)
        .and_then(|i| decode_weights_accessor(root, bin, i))
        .unwrap_or_default();
    let indices = if let Some(idx_acc) = prim.get("indices").and_then(JsonVal::as_usize) {
        decode_indices_accessor(root, bin, idx_acc)?
    } else {
        (0..positions.len() as u32).collect()
    };
    Some((
        ExtractedGlbMesh {
            positions,
            normals,
            uvs,
            joint_indices,
            joint_weights,
            indices,
        },
        mat_idx,
    ))
}

/// Extracts all meshes, PBR materials, multi-node hierarchies, skeletal skins, and keyframe
/// animations from a glTF 2.0 `.glb` container (`AST-001`, `ANIM-001`, `ENT-010`).
///
/// # Errors
/// Returns [`AssetError`] if `.glb` headers or JSON structures are malformed.
#[allow(clippy::too_many_lines)]
pub fn extract_glb_scene(glb: &[u8]) -> Result<ExtractedGlbScene, AssetError> {
    let chunks = parse_glb_chunks(glb)?;
    let bin = chunks.bin.unwrap_or(&[]);
    let root = JsonParser::new(chunks.json)
        .parse_value()
        .ok_or(AssetError::UnknownAssetKind { raw: 0x4A53_4F4E })?;

    let mut materials = Vec::new();
    if let Some(mat_arr) = root.get("materials").and_then(JsonVal::as_arr) {
        for (idx, m) in mat_arr.iter().enumerate() {
            let pbr = m.get("pbrMetallicRoughness");
            materials.push(GlbPbrMaterial {
                name: m
                    .get("name")
                    .and_then(JsonVal::as_str)
                    .map_or_else(|| format!("Material_{idx}"), str::to_string),
                base_color_factor: parse_vec4_json(
                    pbr.and_then(|p| p.get("baseColorFactor")),
                    Vec4::new(1.0, 1.0, 1.0, 1.0),
                ),
                metallic_factor: pbr
                    .and_then(|p| p.get("metallicFactor"))
                    .and_then(JsonVal::as_f32)
                    .unwrap_or(1.0),
                roughness_factor: pbr
                    .and_then(|p| p.get("roughnessFactor"))
                    .and_then(JsonVal::as_f32)
                    .unwrap_or(1.0),
                emissive_factor: parse_vec3_json(m.get("emissiveFactor"), Vec3::ZERO),
            });
        }
    }

    let mut meshes = Vec::new();
    let mut mesh_materials = Vec::new();
    if let Some(mesh_arr) = root.get("meshes").and_then(JsonVal::as_arr) {
        for m_obj in mesh_arr {
            let (m, mat_idx) = extract_mesh_entry(&root, bin, m_obj)
                .ok_or(AssetError::UnknownAssetKind { raw: 0x4D45_5348 })?;
            meshes.push(m);
            mesh_materials.push(mat_idx);
        }
    }

    let mut nodes = Vec::new();
    if let Some(node_arr) = root.get("nodes").and_then(JsonVal::as_arr) {
        for (idx, n) in node_arr.iter().enumerate() {
            let (translation, rotation, scale) =
                if let Some(mat_arr) = n.get("matrix").and_then(JsonVal::as_arr) {
                    if mat_arr.len() == 16 {
                        let mut m = [0.0f32; 16];
                        for (dst, val) in m.iter_mut().zip(mat_arr.iter()) {
                            *dst = val.as_f32().unwrap_or(0.0);
                        }
                        decompose_gltf_node_matrix(&m)
                    } else {
                        (Vec3::ZERO, Quat::IDENTITY, Vec3::ONE)
                    }
                } else {
                    let rot_v4 = parse_vec4_json(n.get("rotation"), Vec4::new(0.0, 0.0, 0.0, 1.0));
                    (
                        parse_vec3_json(n.get("translation"), Vec3::ZERO),
                        Quat::new(rot_v4.x, rot_v4.y, rot_v4.z, rot_v4.w).normalize(),
                        parse_vec3_json(n.get("scale"), Vec3::ONE),
                    )
                };
            let mesh_index = n.get("mesh").and_then(JsonVal::as_usize);
            let material_index = mesh_index
                .and_then(|mi| mesh_materials.get(mi).copied())
                .flatten();
            let children = n
                .get("children")
                .and_then(JsonVal::as_arr)
                .map(|arr| arr.iter().filter_map(JsonVal::as_usize).collect())
                .unwrap_or_default();

            nodes.push(GlbNode {
                name: n
                    .get("name")
                    .and_then(JsonVal::as_str)
                    .map_or_else(|| format!("Node_{idx}"), str::to_string),
                translation,
                rotation,
                scale,
                children,
                mesh_index,
                skin_index: n.get("skin").and_then(JsonVal::as_usize),
                material_index,
            });
        }
    } else if !meshes.is_empty() {
        nodes.push(GlbNode {
            name: "RootMesh".to_string(),
            translation: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
            children: Vec::new(),
            mesh_index: Some(0),
            skin_index: None,
            material_index: mesh_materials.first().copied().flatten(),
        });
    }

    let root_nodes = if let Some(scene_roots) = root
        .get("scenes")
        .and_then(JsonVal::as_arr)
        .and_then(|s| s.first())
        .and_then(|s| s.get("nodes"))
        .and_then(JsonVal::as_arr)
    {
        scene_roots.iter().filter_map(JsonVal::as_usize).collect()
    } else {
        let mut is_child = vec![false; nodes.len()];
        for n in &nodes {
            for &c in &n.children {
                if let Some(slot) = is_child.get_mut(c) {
                    *slot = true;
                }
            }
        }
        (0..nodes.len()).filter(|&i| !is_child[i]).collect()
    };

    let mut skins = Vec::new();
    if let Some(skin_arr) = root.get("skins").and_then(JsonVal::as_arr) {
        for (idx, s) in skin_arr.iter().enumerate() {
            let joints: Vec<usize> = s
                .get("joints")
                .and_then(JsonVal::as_arr)
                .map(|arr| arr.iter().filter_map(JsonVal::as_usize).collect())
                .unwrap_or_default();
            let inverse_bind_matrices = s
                .get("inverseBindMatrices")
                .and_then(JsonVal::as_usize)
                .and_then(|acc| decode_mat4_accessor(&root, bin, acc))
                .unwrap_or_else(|| vec![Mat4::IDENTITY; joints.len()]);
            skins.push(GlbSkin {
                name: s
                    .get("name")
                    .and_then(JsonVal::as_str)
                    .map_or_else(|| format!("Skin_{idx}"), str::to_string),
                joints,
                inverse_bind_matrices,
            });
        }
    }

    let mut animations = Vec::new();
    if let Some(anim_arr) = root.get("animations").and_then(JsonVal::as_arr) {
        for (idx, a) in anim_arr.iter().enumerate() {
            let Some(samplers) = a.get("samplers").and_then(JsonVal::as_arr) else {
                continue;
            };
            let Some(chan_arr) = a.get("channels").and_then(JsonVal::as_arr) else {
                continue;
            };
            let mut channels = Vec::new();
            let mut max_time = 0.0f32;
            for ch in chan_arr {
                let Some(samp_idx) = ch.get("sampler").and_then(JsonVal::as_usize) else {
                    continue;
                };
                let Some(samp) = samplers.get(samp_idx) else {
                    continue;
                };
                let Some(target) = ch.get("target") else {
                    continue;
                };
                let Some(target_node) = target.get("node").and_then(JsonVal::as_usize) else {
                    continue;
                };
                let Some(path_str) = target.get("path").and_then(JsonVal::as_str) else {
                    continue;
                };
                let Some(in_acc) = samp.get("input").and_then(JsonVal::as_usize) else {
                    continue;
                };
                let Some(out_acc) = samp.get("output").and_then(JsonVal::as_usize) else {
                    continue;
                };
                let Some(timestamps) = decode_scalar_f32_accessor(&root, bin, in_acc) else {
                    continue;
                };
                for &t in &timestamps {
                    max_time = max_time.max(t);
                }
                match path_str {
                    "translation" => {
                        if let Some(translations) = decode_vec3_accessor(&root, bin, out_acc) {
                            channels.push(GlbAnimChannel {
                                target_node,
                                path: GlbAnimPath::Translation,
                                timestamps,
                                translations,
                                rotations: Vec::new(),
                                scales: Vec::new(),
                            });
                        }
                    }
                    "rotation" => {
                        if let Some(rotations) = decode_quat_accessor(&root, bin, out_acc) {
                            channels.push(GlbAnimChannel {
                                target_node,
                                path: GlbAnimPath::Rotation,
                                timestamps,
                                translations: Vec::new(),
                                rotations,
                                scales: Vec::new(),
                            });
                        }
                    }
                    "scale" => {
                        if let Some(scales) = decode_vec3_accessor(&root, bin, out_acc) {
                            channels.push(GlbAnimChannel {
                                target_node,
                                path: GlbAnimPath::Scale,
                                timestamps,
                                translations: Vec::new(),
                                rotations: Vec::new(),
                                scales,
                            });
                        }
                    }
                    _ => {}
                }
            }
            animations.push(GlbAnimation {
                name: a
                    .get("name")
                    .and_then(JsonVal::as_str)
                    .map_or_else(|| format!("Clip_{idx}"), str::to_string),
                duration_sec: max_time.max(1e-4),
                channels,
            });
        }
    }

    Ok(ExtractedGlbScene {
        nodes,
        root_nodes,
        meshes,
        materials,
        skins,
        animations,
    })
}

/// Encodes a complete multi-node, PBR-material, 2-bone skinned & keyframe-animated glTF 2.0 `.glb`
/// container for end-to-end cooking and ECS hierarchy spawning tests (`AST-001`, `ANIM-001`).
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn encode_glb_skinned_scene(mesh: &ExtractedGlbMesh, material: &GlbPbrMaterial) -> Vec<u8> {
    let mut bin = Vec::new();
    let push_f32 = |buf: &mut Vec<u8>, v: f32| buf.extend_from_slice(&v.to_le_bytes());

    // 0: POSITION (VEC3)
    let pos_off = bin.len();
    for p in &mesh.positions {
        push_f32(&mut bin, p.x);
        push_f32(&mut bin, p.y);
        push_f32(&mut bin, p.z);
    }
    let pos_len = bin.len() - pos_off;

    // 1: INDICES (SCALAR u32)
    let idx_off = bin.len();
    for &i in &mesh.indices {
        bin.extend_from_slice(&i.to_le_bytes());
    }
    let idx_len = bin.len() - idx_off;

    // 2: INVERSE_BIND_MATRICES (2 MAT4s: Pelvis identity, Knee translated -1Y)
    let ibm_off = bin.len();
    let ibm1 =
        Mat4::from_scale_rotation_translation(Vec3::ONE, Quat::IDENTITY, Vec3::new(0.0, -1.0, 0.0));
    for m in [Mat4::IDENTITY, ibm1] {
        for col in m.cols {
            for elem in col {
                push_f32(&mut bin, elem);
            }
        }
    }
    let ibm_len = bin.len() - ibm_off;

    // 3: ANIM TIMESTAMPS [0.0, 1.0]
    let time_off = bin.len();
    push_f32(&mut bin, 0.0);
    push_f32(&mut bin, 1.0);
    let time_len = bin.len() - time_off;

    // 4: ANIM TRANSLATIONS [(0, 1, 0), (1.5, 1, 0)]
    let tr_off = bin.len();
    for v in [Vec3::new(0.0, 1.0, 0.0), Vec3::new(1.5, 1.0, 0.0)] {
        push_f32(&mut bin, v.x);
        push_f32(&mut bin, v.y);
        push_f32(&mut bin, v.z);
    }
    let tr_len = bin.len() - tr_off;
    while bin.len() % 4 != 0 {
        bin.push(0);
    }

    let v_count = mesh.positions.len();
    let i_count = mesh.indices.len();
    let bc = material.base_color_factor;
    let mut json = format!(
        "{{\"asset\":{{\"version\":\"2.0\"}},\"buffers\":[{{\"byteLength\":{}}}],\
         \"bufferViews\":[\
         {{\"buffer\":0,\"byteOffset\":{pos_off},\"byteLength\":{pos_len}}},\
         {{\"buffer\":0,\"byteOffset\":{idx_off},\"byteLength\":{idx_len}}},\
         {{\"buffer\":0,\"byteOffset\":{ibm_off},\"byteLength\":{ibm_len}}},\
         {{\"buffer\":0,\"byteOffset\":{time_off},\"byteLength\":{time_len}}},\
         {{\"buffer\":0,\"byteOffset\":{tr_off},\"byteLength\":{tr_len}}}\
         ],\"accessors\":[\
         {{\"bufferView\":0,\"componentType\":5126,\"count\":{v_count},\"type\":\"VEC3\"}},\
         {{\"bufferView\":1,\"componentType\":5125,\"count\":{i_count},\"type\":\"SCALAR\"}},\
         {{\"bufferView\":2,\"componentType\":5126,\"count\":2,\"type\":\"MAT4\"}},\
         {{\"bufferView\":3,\"componentType\":5126,\"count\":2,\"type\":\"SCALAR\"}},\
         {{\"bufferView\":4,\"componentType\":5126,\"count\":2,\"type\":\"VEC3\"}}\
         ],\"materials\":[{{\"name\":\"{}\",\"pbrMetallicRoughness\":{{\"baseColorFactor\":[{},{},{},{}],\"metallicFactor\":{},\"roughnessFactor\":{}}}}}],\
         \"meshes\":[{{\"primitives\":[{{\"attributes\":{{\"POSITION\":0}},\"indices\":1,\"material\":0}}]}}],\
         \"nodes\":[\
         {{\"name\":\"ArmatureRoot\",\"mesh\":0,\"skin\":0,\"children\":[1]}},\
         {{\"name\":\"Pelvis\",\"translation\":[0,0,0],\"children\":[2]}},\
         {{\"name\":\"Shin\",\"translation\":[0,1,0]}}\
         ],\"scenes\":[{{\"nodes\":[0]}}],\
         \"skins\":[{{\"name\":\"Rig\",\"joints\":[1,2],\"inverseBindMatrices\":2}}],\
         \"animations\":[{{\"name\":\"Walk\",\"samplers\":[{{\"input\":3,\"output\":4}}],\"channels\":[{{\"sampler\":0,\"target\":{{\"node\":2,\"path\":\"translation\"}}}}]}}]}}",
        bin.len(),
        material.name,
        bc.x,
        bc.y,
        bc.z,
        bc.w,
        material.metallic_factor,
        material.roughness_factor
    )
    .into_bytes();
    while json.len() % 4 != 0 {
        json.push(b' ');
    }

    let total_len = 12 + 8 + json.len() + 8 + bin.len();
    let mut glb = Vec::with_capacity(total_len);
    glb.extend_from_slice(b"glTF");
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&(total_len as u32).to_le_bytes());
    glb.extend_from_slice(&(json.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    glb.extend_from_slice(&json);
    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x004E_4942u32.to_le_bytes());
    glb.extend_from_slice(&bin);
    glb
}
