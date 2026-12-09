//! Clean-room glTF 2.0 binary (`.glb`) geometry, UV, skinning & index extractor/encoder (`AST-001`),
//! plus deterministic binary serialization for cooked [`MeshletCluster`] sets (`AST-002`, `AST-007`).

use std::collections::BTreeMap;

use monorok_core::{Vec2, Vec3, Vec4};

use crate::{parse_glb_chunks, AssetError, MeshletCluster};

/// Full 3D mesh primitive decoded from a glTF 2.0 `.glb` asset (`AST-001`, `ANIM-004`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ExtractedGlbMesh {
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub uvs: Vec<Vec2>,
    pub joint_indices: Vec<[u16; 4]>,
    pub joint_weights: Vec<Vec4>,
    pub indices: Vec<u32>,
}

// ============================================================================
// Minimal Zero-Dependency JSON Parser for glTF 2.0 Descriptors
// ============================================================================

#[derive(Clone, Debug)]
pub(crate) enum JsonVal {
    Null,
    Bool,
    Num(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(BTreeMap<String, JsonVal>),
}

impl JsonVal {
    pub(crate) fn as_f32(&self) -> Option<f32> {
        match self {
            Self::Num(n) => Some(*n as f32),
            _ => None,
        }
    }

    pub(crate) fn as_usize(&self) -> Option<usize> {
        match self {
            Self::Num(n) if *n >= 0.0 => Some(*n as usize),
            _ => None,
        }
    }

    pub(crate) fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub(crate) fn as_arr(&self) -> Option<&[JsonVal]> {
        match self {
            Self::Arr(a) => Some(a.as_slice()),
            _ => None,
        }
    }

    pub(crate) fn get(&self, key: &str) -> Option<&JsonVal> {
        match self {
            Self::Obj(m) => m.get(key),
            _ => None,
        }
    }
}

const JSON_MAX_DEPTH: usize = 64;
const JSON_MAX_VALUES: usize = 1_000_000;

pub(crate) struct JsonParser<'a> {
    src: &'a [u8],
    pos: usize,
    depth: usize,
    values: usize,
}

impl<'a> JsonParser<'a> {
    pub(crate) const fn new(src: &'a [u8]) -> Self {
        Self {
            src,
            pos: 0,
            depth: 0,
            values: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.src.len() && self.src[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.src.get(self.pos).copied()
    }

    fn parse_string(&mut self) -> Option<String> {
        self.skip_ws();
        if self.src.get(self.pos).copied()? != b'"' {
            return None;
        }
        self.pos += 1;
        let mut out = Vec::new();
        while self.pos < self.src.len() {
            let b = self.src[self.pos];
            self.pos += 1;
            if b == b'"' {
                return String::from_utf8(out).ok();
            }
            if b == b'\\' {
                let esc = *self.src.get(self.pos)?;
                self.pos += 1;
                let mapped = match esc {
                    b'n' => b'\n',
                    b'r' => b'\r',
                    b't' => b'\t',
                    _ => esc,
                };
                out.push(mapped);
            } else {
                out.push(b);
            }
        }
        None
    }

    fn parse_number(&mut self) -> Option<f64> {
        self.skip_ws();
        let start = self.pos;
        while self.pos < self.src.len() {
            let b = self.src[self.pos];
            if b.is_ascii_digit() || matches!(b, b'-' | b'+' | b'.' | b'e' | b'E') {
                self.pos += 1;
            } else {
                break;
            }
        }
        std::str::from_utf8(&self.src[start..self.pos])
            .ok()?
            .parse::<f64>()
            .ok()
    }

    pub(crate) fn parse_value(&mut self) -> Option<JsonVal> {
        if self.values >= JSON_MAX_VALUES || self.depth > JSON_MAX_DEPTH {
            return None;
        }
        self.values += 1;
        match self.peek()? {
            b'"' => self.parse_string().map(JsonVal::Str),
            b'{' => {
                self.depth += 1;
                let value = self.parse_object();
                self.depth -= 1;
                value
            }
            b'[' => {
                self.depth += 1;
                let value = self.parse_array();
                self.depth -= 1;
                value
            }
            b't' if self.src[self.pos..].starts_with(b"true") => {
                self.pos += 4;
                Some(JsonVal::Bool)
            }
            b'f' if self.src[self.pos..].starts_with(b"false") => {
                self.pos += 5;
                Some(JsonVal::Bool)
            }
            b'n' if self.src[self.pos..].starts_with(b"null") => {
                self.pos += 4;
                Some(JsonVal::Null)
            }
            _ => self.parse_number().map(JsonVal::Num),
        }
    }

    fn parse_array(&mut self) -> Option<JsonVal> {
        self.pos += 1; // skip '['
        let mut items = Vec::new();
        if self.peek()? == b']' {
            self.pos += 1;
            return Some(JsonVal::Arr(items));
        }
        loop {
            items.push(self.parse_value()?);
            match self.peek()? {
                b',' => self.pos += 1,
                b']' => {
                    self.pos += 1;
                    return Some(JsonVal::Arr(items));
                }
                _ => return None,
            }
        }
    }

    fn parse_object(&mut self) -> Option<JsonVal> {
        self.pos += 1; // skip '{'
        let mut map = BTreeMap::new();
        if self.peek()? == b'}' {
            self.pos += 1;
            return Some(JsonVal::Obj(map));
        }
        loop {
            let key = self.parse_string()?;
            if self.peek()? != b':' {
                return None;
            }
            self.pos += 1;
            let val = self.parse_value()?;
            map.insert(key, val);
            match self.peek()? {
                b',' => self.pos += 1,
                b'}' => {
                    self.pos += 1;
                    return Some(JsonVal::Obj(map));
                }
                _ => return None,
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct AccessorView<'a> {
    pub(crate) bytes: &'a [u8],
    pub(crate) stride: usize,
    pub(crate) component_type: usize,
    pub(crate) count: usize,
}

pub(crate) fn resolve_accessor<'a>(
    root: &JsonVal,
    bin: &'a [u8],
    acc_idx: usize,
    elem_size: usize,
) -> Option<AccessorView<'a>> {
    let acc = root.get("accessors")?.as_arr()?.get(acc_idx)?;
    let bv_idx = acc.get("bufferView")?.as_usize()?;
    let bv = root.get("bufferViews")?.as_arr()?.get(bv_idx)?;

    let bv_offset = bv
        .get("byteOffset")
        .and_then(JsonVal::as_usize)
        .unwrap_or(0);
    let bv_len = bv.get("byteLength")?.as_usize()?;
    let stride = bv
        .get("byteStride")
        .and_then(JsonVal::as_usize)
        .unwrap_or(elem_size)
        .max(elem_size);
    let acc_offset = acc
        .get("byteOffset")
        .and_then(JsonVal::as_usize)
        .unwrap_or(0);
    let component_type = acc.get("componentType")?.as_usize()?;
    let count = acc.get("count")?.as_usize()?;

    let start = bv_offset.checked_add(acc_offset)?;
    let end = bv_offset.checked_add(bv_len)?;
    if end > bin.len() || start > end {
        return None;
    }
    let needed = if count == 0 {
        0
    } else {
        (count - 1).checked_mul(stride)?.checked_add(elem_size)?
    };
    if start.checked_add(needed)? > end {
        return None;
    }
    Some(AccessorView {
        bytes: &bin[start..end],
        stride,
        component_type,
        count,
    })
}

pub(crate) fn read_f32_le(b: &[u8]) -> f32 {
    f32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

pub(crate) fn decode_vec3_accessor(root: &JsonVal, bin: &[u8], idx: usize) -> Option<Vec<Vec3>> {
    let av = resolve_accessor(root, bin, idx, 12)?;
    if av.component_type != 5126 {
        return None;
    }
    Some(
        (0..av.count)
            .map(|i| {
                let s = &av.bytes[i * av.stride..];
                Vec3::new(
                    read_f32_le(&s[0..4]),
                    read_f32_le(&s[4..8]),
                    read_f32_le(&s[8..12]),
                )
            })
            .collect(),
    )
}

pub(crate) fn decode_vec2_accessor(root: &JsonVal, bin: &[u8], idx: usize) -> Option<Vec<Vec2>> {
    let av = resolve_accessor(root, bin, idx, 8)?;
    if av.component_type != 5126 {
        return None;
    }
    Some(
        (0..av.count)
            .map(|i| {
                let s = &av.bytes[i * av.stride..];
                Vec2::new(read_f32_le(&s[0..4]), read_f32_le(&s[4..8]))
            })
            .collect(),
    )
}

pub(crate) fn decode_joints_accessor(
    root: &JsonVal,
    bin: &[u8],
    idx: usize,
) -> Option<Vec<[u16; 4]>> {
    let acc = root.get("accessors")?.as_arr()?.get(idx)?;
    let ct = acc.get("componentType")?.as_usize()?;
    let elem_sz = if ct == 5121 { 4 } else { 8 };
    let av = resolve_accessor(root, bin, idx, elem_sz)?;
    match av.component_type {
        5121 => Some(
            (0..av.count)
                .map(|i| {
                    let s = &av.bytes[i * av.stride..];
                    [
                        u16::from(s[0]),
                        u16::from(s[1]),
                        u16::from(s[2]),
                        u16::from(s[3]),
                    ]
                })
                .collect(),
        ),
        5123 => Some(
            (0..av.count)
                .map(|i| {
                    let s = &av.bytes[i * av.stride..];
                    [
                        u16::from_le_bytes([s[0], s[1]]),
                        u16::from_le_bytes([s[2], s[3]]),
                        u16::from_le_bytes([s[4], s[5]]),
                        u16::from_le_bytes([s[6], s[7]]),
                    ]
                })
                .collect(),
        ),
        _ => None,
    }
}

pub(crate) fn decode_weights_accessor(root: &JsonVal, bin: &[u8], idx: usize) -> Option<Vec<Vec4>> {
    let av = resolve_accessor(root, bin, idx, 16)?;
    if av.component_type != 5126 {
        return None;
    }
    Some(
        (0..av.count)
            .map(|i| {
                let s = &av.bytes[i * av.stride..];
                Vec4::new(
                    read_f32_le(&s[0..4]),
                    read_f32_le(&s[4..8]),
                    read_f32_le(&s[8..12]),
                    read_f32_le(&s[12..16]),
                )
            })
            .collect(),
    )
}

pub(crate) fn decode_indices_accessor(root: &JsonVal, bin: &[u8], idx: usize) -> Option<Vec<u32>> {
    let acc = root.get("accessors")?.as_arr()?.get(idx)?;
    let ct = acc.get("componentType")?.as_usize()?;
    let elem_sz = match ct {
        5121 => 1,
        5123 => 2,
        5125 => 4,
        _ => return None,
    };
    let av = resolve_accessor(root, bin, idx, elem_sz)?;
    let out = match av.component_type {
        5121 => (0..av.count)
            .map(|i| u32::from(av.bytes[i * av.stride]))
            .collect(),
        5123 => (0..av.count)
            .map(|i| {
                let s = &av.bytes[i * av.stride..];
                u32::from(u16::from_le_bytes([s[0], s[1]]))
            })
            .collect(),
        5125 => (0..av.count)
            .map(|i| {
                let s = &av.bytes[i * av.stride..];
                u32::from_le_bytes([s[0], s[1], s[2], s[3]])
            })
            .collect(),
        _ => return None,
    };
    Some(out)
}

/// Extracts vertex attributes (`POSITION`, `NORMAL`, `TEXCOORD_0`, `JOINTS_0`, `WEIGHTS_0`) and
/// triangle `indices` from the first mesh primitive of a glTF 2.0 `.glb` asset (`AST-001`).
///
/// # Errors
/// Returns [`AssetError`] if the `.glb` header, JSON schema, or accessor byte ranges are invalid.
pub fn extract_glb_mesh(glb: &[u8]) -> Result<ExtractedGlbMesh, AssetError> {
    let chunks = parse_glb_chunks(glb)?;
    let bin = chunks.bin.unwrap_or(&[]);
    let root = JsonParser::new(chunks.json)
        .parse_value()
        .ok_or(AssetError::UnknownAssetKind { raw: 0x4A53_4F4E })?;

    let _ = root
        .get("asset")
        .and_then(|a| a.get("version"))
        .and_then(JsonVal::as_str);
    let prim = root
        .get("meshes")
        .and_then(JsonVal::as_arr)
        .and_then(|m| m.first())
        .and_then(|m| m.get("primitives"))
        .and_then(JsonVal::as_arr)
        .and_then(|p| p.first())
        .ok_or(AssetError::UnknownAssetKind { raw: 1 })?;

    let attrs = prim
        .get("attributes")
        .ok_or(AssetError::UnknownAssetKind { raw: 2 })?;
    let pos_idx = attrs
        .get("POSITION")
        .and_then(JsonVal::as_usize)
        .ok_or(AssetError::UnknownAssetKind { raw: 3 })?;
    let positions =
        decode_vec3_accessor(&root, bin, pos_idx).ok_or(AssetError::UnknownAssetKind { raw: 4 })?;

    let normals = attrs
        .get("NORMAL")
        .and_then(JsonVal::as_usize)
        .and_then(|i| decode_vec3_accessor(&root, bin, i))
        .unwrap_or_else(|| vec![Vec3::Y; positions.len()]);

    let uvs = attrs
        .get("TEXCOORD_0")
        .and_then(JsonVal::as_usize)
        .and_then(|i| decode_vec2_accessor(&root, bin, i))
        .unwrap_or_else(|| vec![Vec2::ZERO; positions.len()]);

    let joint_indices = attrs
        .get("JOINTS_0")
        .and_then(JsonVal::as_usize)
        .and_then(|i| decode_joints_accessor(&root, bin, i))
        .unwrap_or_default();

    let joint_weights = attrs
        .get("WEIGHTS_0")
        .and_then(JsonVal::as_usize)
        .and_then(|i| decode_weights_accessor(&root, bin, i))
        .unwrap_or_default();

    let indices = if let Some(idx_acc) = prim.get("indices").and_then(JsonVal::as_usize) {
        decode_indices_accessor(&root, bin, idx_acc)
            .ok_or(AssetError::UnknownAssetKind { raw: 5 })?
    } else {
        (0..positions.len() as u32).collect()
    };

    Ok(ExtractedGlbMesh {
        positions,
        normals,
        uvs,
        joint_indices,
        joint_weights,
        indices,
    })
}

/// Encodes an [`ExtractedGlbMesh`] into a standards-compliant glTF 2.0 `.glb` container.
#[must_use]
pub fn encode_glb_mesh(mesh: &ExtractedGlbMesh) -> Vec<u8> {
    let mut bin = Vec::new();
    let pos_off = 0usize;
    for p in &mesh.positions {
        bin.extend_from_slice(&p.x.to_le_bytes());
        bin.extend_from_slice(&p.y.to_le_bytes());
        bin.extend_from_slice(&p.z.to_le_bytes());
    }
    let pos_len = bin.len() - pos_off;

    let norm_off = bin.len();
    for n in &mesh.normals {
        bin.extend_from_slice(&n.x.to_le_bytes());
        bin.extend_from_slice(&n.y.to_le_bytes());
        bin.extend_from_slice(&n.z.to_le_bytes());
    }
    let norm_len = bin.len() - norm_off;

    let uv_off = bin.len();
    for uv in &mesh.uvs {
        bin.extend_from_slice(&uv.x.to_le_bytes());
        bin.extend_from_slice(&uv.y.to_le_bytes());
    }
    let uv_len = bin.len() - uv_off;

    let idx_off = bin.len();
    for &idx in &mesh.indices {
        bin.extend_from_slice(&idx.to_le_bytes());
    }
    let idx_len = bin.len() - idx_off;
    while bin.len() % 4 != 0 {
        bin.push(0);
    }

    let v_count = mesh.positions.len();
    let n_count = mesh.normals.len();
    let uv_count = mesh.uvs.len();
    let i_count = mesh.indices.len();

    let mut json = format!(
        "{{\"asset\":{{\"version\":\"2.0\"}},\"buffers\":[{{\"byteLength\":{}}}],\
         \"bufferViews\":[\
         {{\"buffer\":0,\"byteOffset\":{pos_off},\"byteLength\":{pos_len}}},\
         {{\"buffer\":0,\"byteOffset\":{norm_off},\"byteLength\":{norm_len}}},\
         {{\"buffer\":0,\"byteOffset\":{uv_off},\"byteLength\":{uv_len}}},\
         {{\"buffer\":0,\"byteOffset\":{idx_off},\"byteLength\":{idx_len}}}\
         ],\"accessors\":[\
         {{\"bufferView\":0,\"componentType\":5126,\"count\":{v_count},\"type\":\"VEC3\"}},\
         {{\"bufferView\":1,\"componentType\":5126,\"count\":{n_count},\"type\":\"VEC3\"}},\
         {{\"bufferView\":2,\"componentType\":5126,\"count\":{uv_count},\"type\":\"VEC2\"}},\
         {{\"bufferView\":3,\"componentType\":5125,\"count\":{i_count},\"type\":\"SCALAR\"}}\
         ],\"meshes\":[{{\"primitives\":[{{\"attributes\":{{\"POSITION\":0,\"NORMAL\":1,\"TEXCOORD_0\":2}},\"indices\":3}}]}}]}}",
        bin.len()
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

// ============================================================================
// Binary `.mrk` Payload Packing for `MeshletClusterSet` (`AST-002`, `AST-007`)
// ============================================================================

/// Serializes a slice of [`MeshletCluster`]s into a deterministic binary payload for `.mrk` files.
#[must_use]
pub fn pack_meshlet_set_binary(clusters: &[MeshletCluster]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&(clusters.len() as u32).to_le_bytes());
    for c in clusters {
        for f in [
            c.bound_center.x,
            c.bound_center.y,
            c.bound_center.z,
            c.bound_radius,
            c.cone_axis.x,
            c.cone_axis.y,
            c.cone_axis.z,
            c.cone_cutoff_cos,
        ] {
            out.extend_from_slice(&f.to_le_bytes());
        }
        out.extend_from_slice(&(c.unique_vertices.len() as u32).to_le_bytes());
        out.extend_from_slice(&(c.local_triangles.len() as u32).to_le_bytes());
        for &v in &c.unique_vertices {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&c.local_triangles);
        while out.len() % 4 != 0 {
            out.push(0);
        }
    }
    out
}

/// Unpacks a [`MeshletCluster`] set from a cooked `.mrk` `MeshletClusterSet` payload.
///
/// # Errors
/// Returns [`AssetError::PayloadOutOfBounds`] if the buffer is truncated.
pub fn unpack_meshlet_set_binary(bytes: &[u8]) -> Result<Vec<MeshletCluster>, AssetError> {
    if bytes.len() < 4 {
        return Err(AssetError::TruncatedHeader {
            actual_bytes: bytes.len(),
        });
    }
    let count = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
    let mut cursor = 4usize;
    let mut clusters = Vec::with_capacity(count);

    for _ in 0..count {
        if cursor + 40 > bytes.len() {
            return Err(AssetError::PayloadOutOfBounds {
                offset: cursor as u64,
                len: 40,
                file_len: bytes.len(),
            });
        }
        let rf = |off: usize| read_f32_le(&bytes[cursor + off..cursor + off + 4]);
        let bound_center = Vec3::new(rf(0), rf(4), rf(8));
        let bound_radius = rf(12);
        let cone_axis = Vec3::new(rf(16), rf(20), rf(24));
        let cone_cutoff_cos = rf(28);
        let v_len = u32::from_le_bytes([
            bytes[cursor + 32],
            bytes[cursor + 33],
            bytes[cursor + 34],
            bytes[cursor + 35],
        ]) as usize;
        let t_len = u32::from_le_bytes([
            bytes[cursor + 36],
            bytes[cursor + 37],
            bytes[cursor + 38],
            bytes[cursor + 39],
        ]) as usize;
        cursor += 40;

        let v_bytes = v_len * 4;
        if cursor + v_bytes + t_len > bytes.len() {
            return Err(AssetError::PayloadOutOfBounds {
                offset: cursor as u64,
                len: (v_bytes + t_len) as u64,
                file_len: bytes.len(),
            });
        }
        let unique_vertices: Vec<u32> = bytes[cursor..cursor + v_bytes]
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        cursor += v_bytes;

        let local_triangles = bytes[cursor..cursor + t_len].to_vec();
        cursor += t_len;
        while cursor % 4 != 0 && cursor < bytes.len() {
            cursor += 1;
        }

        clusters.push(MeshletCluster {
            unique_vertices,
            local_triangles,
            bound_center,
            bound_radius,
            cone_axis,
            cone_cutoff_cos,
        });
    }
    Ok(clusters)
}

#[cfg(test)]
mod json_cap_tests {
    use super::*;

    fn nested_arrays(depth: usize) -> Vec<u8> {
        let mut src = Vec::new();
        for _ in 0..depth {
            src.push(b'[');
        }
        src.push(b'1');
        for _ in 0..depth {
            src.push(b']');
        }
        src
    }

    #[test]
    fn json_parser_rejects_nesting_past_64() {
        let ok_src = nested_arrays(64);
        let mut ok = JsonParser::new(&ok_src);
        assert!(ok.parse_value().is_some());
        let deep_src = nested_arrays(65);
        let mut too_deep = JsonParser::new(&deep_src);
        assert!(too_deep.parse_value().is_none());
    }
}
