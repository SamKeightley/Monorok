//! Clean-room glTF 2.0 binary (`.glb`) geometry, UV, skinning & index extractor/encoder (`AST-001`).

use std::collections::BTreeMap;

use monorok_core::{Quat, Vec2, Vec3, Vec4};

use crate::{parse_glb_chunks, AssetError};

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

    fn parse_hex4(&mut self) -> Option<u16> {
        let mut val = 0u16;
        for _ in 0..4 {
            let b = *self.src.get(self.pos)?;
            self.pos += 1;
            let digit = match b {
                b'0'..=b'9' => u16::from(b - b'0'),
                b'a'..=b'f' => u16::from(b - b'a' + 10),
                b'A'..=b'F' => u16::from(b - b'A' + 10),
                _ => return None,
            };
            val = (val << 4) | digit;
        }
        Some(val)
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
                match esc {
                    b'"' => out.push(b'"'),
                    b'\\' => out.push(b'\\'),
                    b'/' => out.push(b'/'),
                    b'b' => out.push(0x08),
                    b'f' => out.push(0x0C),
                    b'n' => out.push(b'\n'),
                    b'r' => out.push(b'\r'),
                    b't' => out.push(b'\t'),
                    b'u' => {
                        let hi = self.parse_hex4()?;
                        let cp = if (0xD800..=0xDBFF).contains(&hi) {
                            if self.src.get(self.pos) != Some(&b'\\')
                                || self.src.get(self.pos + 1) != Some(&b'u')
                            {
                                return None;
                            }
                            self.pos += 2;
                            let lo = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&lo) {
                                return None;
                            }
                            0x10000 + (((u32::from(hi) - 0xD800) << 10) | (u32::from(lo) - 0xDC00))
                        } else if (0xDC00..=0xDFFF).contains(&hi) {
                            return None;
                        } else {
                            u32::from(hi)
                        };
                        let ch = char::from_u32(cp)?;
                        let mut buf = [0u8; 4];
                        out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                    }
                    _ => return None,
                }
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

/// Decomposes a glTF 2.0 column-major 4x4 TRS `node.matrix` into `(translation, rotation, scale)`.
#[must_use]
pub(crate) fn decompose_gltf_node_matrix(m: &[f32; 16]) -> (Vec3, Quat, Vec3) {
    let translation = Vec3::new(m[12], m[13], m[14]);
    let mut c0 = Vec3::new(m[0], m[1], m[2]);
    let c1 = Vec3::new(m[4], m[5], m[6]);
    let c2 = Vec3::new(m[8], m[9], m[10]);

    let mut sx = c0.length();
    let sy = c1.length();
    let sz = c2.length();
    if c0.dot(c1.cross(c2)) < 0.0 {
        sx = -sx;
        c0 = -c0;
    }

    let r0 = if sx.abs() > 1e-8 { c0 / sx } else { Vec3::X };
    let r1 = if sy.abs() > 1e-8 { c1 / sy } else { Vec3::Y };
    let r2 = if sz.abs() > 1e-8 { c2 / sz } else { Vec3::Z };

    let (m00, m10, m20) = (r0.x, r0.y, r0.z);
    let (m01, m11, m21) = (r1.x, r1.y, r1.z);
    let (m02, m12, m22) = (r2.x, r2.y, r2.z);

    let trace = m00 + m11 + m22;
    let rot = if trace > 0.0 {
        let s = (trace + 1.0).sqrt() * 2.0;
        Quat::new((m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25 * s)
    } else if m00 > m11 && m00 > m22 {
        let s = (1.0 + m00 - m11 - m22).sqrt() * 2.0;
        Quat::new(0.25 * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s)
    } else if m11 > m22 {
        let s = (1.0 + m11 - m00 - m22).sqrt() * 2.0;
        Quat::new((m01 + m10) / s, 0.25 * s, (m12 + m21) / s, (m02 - m20) / s)
    } else {
        let s = (1.0 + m22 - m00 - m11).sqrt() * 2.0;
        Quat::new((m02 + m20) / s, (m12 + m21) / s, 0.25 * s, (m10 - m01) / s)
    }
    .normalize();

    (translation, rot, Vec3::new(sx, sy, sz))
}

#[cfg(test)]
mod json_cap_tests {
    use super::*;

    fn nested_arrays(depth: usize) -> Vec<u8> {
        let mut src = Vec::with_capacity(depth * 2 + 1);
        src.extend(std::iter::repeat_n(b'[', depth));
        src.push(b'1');
        src.extend(std::iter::repeat_n(b']', depth));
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

    #[test]
    fn json_parser_handles_unicode_backspace_and_formfeed_escapes() {
        let src = br#"{"s":"a\bb\fc\u0041\u00E9\uD83D\uDE80"}"#;
        let val = JsonParser::new(src).parse_value().unwrap();
        assert_eq!(
            val.get("s").and_then(JsonVal::as_str),
            Some("a\x08b\x0CcA\u{00E9}\u{1F680}")
        );
    }

    #[test]
    fn gltf_node_matrix_decomposes_trs_accurately() {
        let t_in = Vec3::new(3.0, -2.0, 5.5);
        let r_in = Quat::from_axis_angle(Vec3::Y, 0.75);
        let s_in = Vec3::new(2.0, 3.0, 0.5);
        let mat = monorok_core::Mat4::from_scale_rotation_translation(s_in, r_in, t_in);
        let mut flat = [0.0f32; 16];
        for c in 0..4 {
            for r in 0..4 {
                flat[c * 4 + r] = mat.cols[c][r];
            }
        }
        let (t_out, r_out, s_out) = decompose_gltf_node_matrix(&flat);
        assert!((t_out - t_in).length() < 1e-4);
        assert!((s_out - s_in).length() < 1e-4);
        assert!(
            (r_out.x * r_in.x + r_out.y * r_in.y + r_out.z * r_in.z + r_out.w * r_in.w).abs()
                > 0.9999
        );
    }
}
