//! Node-based PBR material graph authoring and Slang shader code generator (`SHD-006`).

use std::collections::BTreeMap;
use std::error::Error;
use std::fmt::{self, Write as _};

use monorok_core::Vec3;

/// Identifier of a node within a [`MaterialGraph`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MaterialNodeId(pub u32);

/// Node operation inside a data-driven PBR [`MaterialGraph`] (`SHD-006`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MaterialNode {
    ConstantFloat(f32),
    ConstantVec3(Vec3),
    TextureSample {
        bindless_slot: u32,
        uv_scale: f32,
    },
    Multiply {
        lhs: MaterialNodeId,
        rhs: MaterialNodeId,
    },
    Lerp {
        a: MaterialNodeId,
        b: MaterialNodeId,
        t: MaterialNodeId,
    },
    FresnelSchlick {
        f0: MaterialNodeId,
        power: f32,
    },
    PbrOutput {
        base_color: MaterialNodeId,
        metallic: MaterialNodeId,
        roughness: MaterialNodeId,
        emissive: MaterialNodeId,
    },
}

/// Validation or code-generation error on a [`MaterialGraph`] (`GEN-010`, `SHD-006`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaterialGraphError {
    MissingOutputNode,
    InvalidNodeRef(MaterialNodeId),
    CycleDetected(MaterialNodeId),
}

impl fmt::Display for MaterialGraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingOutputNode => write!(
                f,
                "material graph has no PbrOutput sink node; call set_output() before compiling"
            ),
            Self::InvalidNodeRef(id) => {
                write!(f, "material graph references non-existent node {}", id.0)
            }
            Self::CycleDetected(id) => {
                write!(
                    f,
                    "material graph contains a dependency cycle at node {}",
                    id.0
                )
            }
        }
    }
}

impl Error for MaterialGraphError {}

/// Directed acyclic PBR surface shader graph compiling to Slang source (`SHD-006`).
#[derive(Clone, Debug, Default)]
pub struct MaterialGraph {
    pub name: String,
    nodes: Vec<MaterialNode>,
    output_node: Option<MaterialNodeId>,
}

impl MaterialGraph {
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            nodes: Vec::new(),
            output_node: None,
        }
    }

    pub fn add_node(&mut self, node: MaterialNode) -> MaterialNodeId {
        let id = MaterialNodeId(self.nodes.len() as u32);
        self.nodes.push(node);
        if matches!(node, MaterialNode::PbrOutput { .. }) {
            self.output_node = Some(id);
        }
        id
    }

    pub fn set_output(&mut self, output: MaterialNodeId) {
        self.output_node = Some(output);
    }

    #[must_use]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    fn dependencies(node: MaterialNode) -> [Option<MaterialNodeId>; 4] {
        match node {
            MaterialNode::ConstantFloat(_)
            | MaterialNode::ConstantVec3(_)
            | MaterialNode::TextureSample { .. } => [None, None, None, None],
            MaterialNode::Multiply { lhs, rhs } => [Some(lhs), Some(rhs), None, None],
            MaterialNode::Lerp { a, b, t } => [Some(a), Some(b), Some(t), None],
            MaterialNode::FresnelSchlick { f0, .. } => [Some(f0), None, None, None],
            MaterialNode::PbrOutput {
                base_color,
                metallic,
                roughness,
                emissive,
            } => [
                Some(base_color),
                Some(metallic),
                Some(roughness),
                Some(emissive),
            ],
        }
    }

    fn visit_topo(
        &self,
        id: MaterialNodeId,
        states: &mut BTreeMap<MaterialNodeId, u8>,
        order: &mut Vec<MaterialNodeId>,
    ) -> Result<(), MaterialGraphError> {
        let Some(&node) = self.nodes.get(id.0 as usize) else {
            return Err(MaterialGraphError::InvalidNodeRef(id));
        };
        match states.get(&id).copied() {
            Some(2) => return Ok(()),
            Some(1) => return Err(MaterialGraphError::CycleDetected(id)),
            _ => {}
        }
        states.insert(id, 1);
        for dep in Self::dependencies(node).into_iter().flatten() {
            self.visit_topo(dep, states, order)?;
        }
        states.insert(id, 2);
        order.push(id);
        Ok(())
    }

    /// Validates acyclic reachability from `PbrOutput` and returns topological evaluation order.
    ///
    /// # Errors
    /// Returns [`MaterialGraphError`] if output is unset, a reference is invalid, or a cycle exists.
    pub fn topological_order(&self) -> Result<Vec<MaterialNodeId>, MaterialGraphError> {
        let out_id = self
            .output_node
            .ok_or(MaterialGraphError::MissingOutputNode)?;
        let mut states = BTreeMap::new();
        let mut order = Vec::with_capacity(self.nodes.len());
        self.visit_topo(out_id, &mut states, &mut order)?;
        Ok(order)
    }

    /// Generates a deterministic Slang compute surface-evaluation shader from the node graph (`SHD-006`).
    ///
    /// # Errors
    /// Returns [`MaterialGraphError`] if topological validation fails.
    pub fn emit_slang_shader(&self, entry_point: &str) -> Result<String, MaterialGraphError> {
        let order = self.topological_order()?;
        let mut src = String::with_capacity(1024);
        let _ = writeln!(
            src,
            "// Auto-generated Monorok MaterialGraph: {}",
            self.name
        );
        src.push_str("[[vk::binding(0, 0)]] StructuredBuffer<float4> gBindlessPalette;\n");
        src.push_str("[[vk::binding(1, 0)]] RWStructuredBuffer<float4> gMaterialOut;\n\n");
        let _ = writeln!(src, "[shader(\"compute\")]");
        let _ = writeln!(src, "[numthreads(8, 8, 1)]");
        let _ = writeln!(
            src,
            "void {entry_point}(uint3 tid : SV_DispatchThreadID) {{"
        );
        src.push_str("    float2 uv = float2(tid.xy) * (1.0 / 64.0);\n");
        src.push_str("    float ndotv = saturate(1.0 - uv.x * 0.5);\n");

        for id in order {
            let idx = id.0;
            match self.nodes[idx as usize] {
                MaterialNode::ConstantFloat(v) => {
                    let _ = writeln!(src, "    float3 n{idx} = float3({v:.6}, {v:.6}, {v:.6});");
                }
                MaterialNode::ConstantVec3(v) => {
                    let _ = writeln!(
                        src,
                        "    float3 n{idx} = float3({:.6}, {:.6}, {:.6});",
                        v.x, v.y, v.z
                    );
                }
                MaterialNode::TextureSample {
                    bindless_slot,
                    uv_scale,
                } => {
                    let _ = writeln!(
                        src,
                        "    float3 n{idx} = gBindlessPalette[{bindless_slot}u].xyz * saturate(uv.x * {uv_scale:.4} + 0.5);"
                    );
                }
                MaterialNode::Multiply { lhs, rhs } => {
                    let _ = writeln!(src, "    float3 n{idx} = n{} * n{};", lhs.0, rhs.0);
                }
                MaterialNode::Lerp { a, b, t } => {
                    let _ = writeln!(
                        src,
                        "    float3 n{idx} = lerp(n{}, n{}, saturate(n{}.x));",
                        a.0, b.0, t.0
                    );
                }
                MaterialNode::FresnelSchlick { f0, power } => {
                    let _ = writeln!(
                        src,
                        "    float3 n{idx} = n{} + (float3(1.0, 1.0, 1.0) - n{}) * pow(1.0 - ndotv, {power:.4});",
                        f0.0, f0.0
                    );
                }
                MaterialNode::PbrOutput {
                    base_color,
                    metallic,
                    roughness,
                    emissive,
                } => {
                    let _ = writeln!(
                        src,
                        "    float3 shaded = n{} * (1.0 - 0.5 * saturate(n{}.x)) + n{};",
                        base_color.0, metallic.0, emissive.0
                    );
                    let _ = writeln!(
                        src,
                        "    gMaterialOut[tid.y * 64u + tid.x] = float4(shaded, saturate(n{}.x));",
                        roughness.0
                    );
                }
            }
        }
        src.push_str("}\n");
        Ok(src)
    }
}
