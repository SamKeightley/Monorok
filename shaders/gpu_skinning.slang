// Monorok Engine v2.0 — GPU Compute Dual-Buffer 4-Bone Linear Blend Skinning & Motion Vectors (SPEC.md ANIM-003)

struct GpuSkinDualPalette
{
    float4x4 currBones[16];
    float4x4 prevBones[16];
};

struct GpuSkinVertex
{
    float3 bindPosition;
    float pad0;
    uint4 boneIndices;
    float4 boneWeights;
};

[[vk::binding(0, 0)]]
ConstantBuffer<GpuSkinDualPalette> gPalette;

[[vk::binding(1, 0)]]
StructuredBuffer<GpuSkinVertex> gBindVertices;

[[vk::binding(2, 0)]]
RWStructuredBuffer<uint> gMotionMicrometresOut;

float3 skinPoint4(float4x4 palette[16], float3 pos, uint4 indices, float4 weights)
{
    float4 hp = float4(pos, 1.0);
    // `monorok_core::Mat4` is column-major (`cols[0..4]`), matching SPIR-V `ConstantBuffer` column-major `float4x4`,
    // so `mul(m, hp)` computes `M * hp` identically to `Mat4::transform_point3`!
    float3 accum = float3(0.0, 0.0, 0.0);
    if (weights.x > 0.0)
    {
        accum += mul(palette[min(indices.x, 15u)], hp).xyz * weights.x;
    }
    if (weights.y > 0.0)
    {
        accum += mul(palette[min(indices.y, 15u)], hp).xyz * weights.y;
    }
    if (weights.z > 0.0)
    {
        accum += mul(palette[min(indices.z, 15u)], hp).xyz * weights.z;
    }
    if (weights.w > 0.0)
    {
        accum += mul(palette[min(indices.w, 15u)], hp).xyz * weights.w;
    }
    return accum;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csDualBufferSkinning(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    uint vIdx = dispatchThreadId.x;
    uint totalVerts = 0;
    uint stride = 0;
    gBindVertices.GetDimensions(totalVerts, stride);
    if (vIdx >= totalVerts)
    {
        return;
    }

    GpuSkinVertex v = gBindVertices[vIdx];
    float3 currWorld = skinPoint4(gPalette.currBones, v.bindPosition, v.boneIndices, v.boneWeights);
    float3 prevWorld = skinPoint4(gPalette.prevBones, v.bindPosition, v.boneIndices, v.boneWeights);
    float motionLen = length(currWorld - prevWorld);
    gMotionMicrometresOut[vIdx] = uint(round(motionLen * 1000.0));
}
