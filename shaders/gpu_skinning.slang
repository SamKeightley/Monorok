// Monorok Engine v8.0 — GPU Compute Linear-Blend Skinning, Visibility64 + GPU Cursor Picker,
// and Reverse-Z Hierarchical-Z (`Hi-Z`) Mip Pyramid (`SPEC.md ANIM-003, REN-005, REN-008, TOOL-003`)

struct GpuSkinningUniforms
{
    uint vertexCount;
    uint boneCount;
    uint pad0;
    uint pad1;
};

struct GpuBindSkinVertex
{
    float3 position;
    float u;
    float3 normal;
    float v;
    uint4 boneIndices;
    float4 boneWeights;
};

struct GpuSkinnedPackedVertex
{
    float3 position;
    float u;
    float3 normal;
    float v;
    float3 prevPosition;
    float pad0;
};

[[vk::binding(0, 0)]] StructuredBuffer<GpuSkinningUniforms> gSkinUni;
[[vk::binding(1, 0)]] StructuredBuffer<GpuBindSkinVertex> gBindVerts;
[[vk::binding(2, 0)]] StructuredBuffer<column_major float4x4> gCurrBones;
[[vk::binding(3, 0)]] StructuredBuffer<column_major float4x4> gPrevBones;
[[vk::binding(4, 0)]] RWStructuredBuffer<GpuSkinnedPackedVertex> gOutPackedVerts;
[[vk::binding(5, 0)]] RWStructuredBuffer<float> gOutBlasPositionsF32;

[shader("compute")]
[numthreads(64, 1, 1)]
void csSkinVertices(uint3 tid : SV_DispatchThreadID)
{
    uint vi = tid.x;
    GpuSkinningUniforms uni = gSkinUni[0];
    if (vi >= uni.vertexCount)
    {
        return;
    }

    GpuBindSkinVertex bv = gBindVerts[vi];
    float3 currPos = float3(0.0, 0.0, 0.0);
    float3 prevPos = float3(0.0, 0.0, 0.0);
    float3 currNrm = float3(0.0, 0.0, 0.0);

    [unroll]
    for (int lane = 0; lane < 4; ++lane)
    {
        float w = bv.boneWeights[lane];
        if (w > 1e-6)
        {
            uint bi = min(bv.boneIndices[lane], max(1u, uni.boneCount) - 1u);
            float4x4 mCurr = gCurrBones[bi];
            float4x4 mPrev = gPrevBones[bi];
            currPos += mul(mCurr, float4(bv.position, 1.0)).xyz * w;
            prevPos += mul(mPrev, float4(bv.position, 1.0)).xyz * w;
            currNrm += mul((float3x3)mCurr, bv.normal) * w;
        }
    }

    float nLen = length(currNrm);
    float3 safeNrm = (nLen > 1e-6) ? (currNrm / nLen) : float3(0.0, 1.0, 0.0);

    GpuSkinnedPackedVertex outV;
    outV.position = currPos;
    outV.u = bv.u;
    outV.normal = safeNrm;
    outV.v = bv.v;
    outV.prevPosition = prevPos;
    outV.pad0 = 0.0;
    gOutPackedVerts[vi] = outV;

    uint baseF = vi * 3u;
    gOutBlasPositionsF32[baseF + 0u] = currPos.x;
    gOutBlasPositionsF32[baseF + 1u] = currPos.y;
    gOutBlasPositionsF32[baseF + 2u] = currPos.z;
}

// ============================================================================
// Zero-Readback Multi-Mesh Inline GPU Linear-Blend Skinning (`csSkinVerticesBatch`)
// ============================================================================

struct GpuSkinBatchJob
{
    uint firstBindVert;
    uint vertexCount;
    uint firstBone;
    uint boneCount;
    uint firstPackedVert;
    uint firstDeformVert;
    uint jobCount;
    uint pad0;
};

[[vk::binding(0, 0)]] StructuredBuffer<GpuSkinBatchJob> gBatchSkinJobs;
[[vk::binding(1, 0)]] StructuredBuffer<GpuBindSkinVertex> gBatchBindVerts;
[[vk::binding(2, 0)]] StructuredBuffer<column_major float4x4> gBatchCurrBones;
[[vk::binding(3, 0)]] StructuredBuffer<column_major float4x4> gBatchPrevBones;
[[vk::binding(4, 0)]] RWStructuredBuffer<GpuSkinnedPackedVertex> gBatchOutPackedVerts;
[[vk::binding(5, 0)]] RWStructuredBuffer<float> gBatchOutBlasPositionsF32;

[shader("compute")]
[numthreads(64, 1, 1)]
void csSkinVerticesBatch(uint3 tid : SV_DispatchThreadID, uint3 gid : SV_GroupID)
{
    uint jobIdx = gid.y;
    GpuSkinBatchJob job0 = gBatchSkinJobs[0];
    if (jobIdx >= job0.jobCount)
    {
        return;
    }
    GpuSkinBatchJob job = gBatchSkinJobs[jobIdx];
    uint vi = tid.x;
    if (vi >= job.vertexCount)
    {
        return;
    }

    GpuBindSkinVertex bv = gBatchBindVerts[job.firstBindVert + vi];
    float3 currPos = float3(0.0, 0.0, 0.0);
    float3 prevPos = float3(0.0, 0.0, 0.0);
    float3 currNrm = float3(0.0, 0.0, 0.0);
    uint maxBone = max(1u, job.boneCount) - 1u;

    [unroll]
    for (int lane = 0; lane < 4; ++lane)
    {
        float w = bv.boneWeights[lane];
        if (w > 1e-6)
        {
            uint bi = job.firstBone + min(bv.boneIndices[lane], maxBone);
            float4x4 mCurr = gBatchCurrBones[bi];
            float4x4 mPrev = gBatchPrevBones[bi];
            currPos += mul(mCurr, float4(bv.position, 1.0)).xyz * w;
            prevPos += mul(mPrev, float4(bv.position, 1.0)).xyz * w;
            currNrm += mul((float3x3)mCurr, bv.normal) * w;
        }
    }

    float nLen = length(currNrm);
    float3 safeNrm = (nLen > 1e-6) ? (currNrm / nLen) : float3(0.0, 1.0, 0.0);

    GpuSkinnedPackedVertex outV;
    outV.position = currPos;
    outV.u = bv.u;
    outV.normal = safeNrm;
    outV.v = bv.v;
    outV.prevPosition = prevPos;
    outV.pad0 = 0.0;
    gBatchOutPackedVerts[job.firstPackedVert + vi] = outV;

    uint baseF = (job.firstDeformVert + vi) * 3u;
    gBatchOutBlasPositionsF32[baseF + 0u] = currPos.x;
    gBatchOutBlasPositionsF32[baseF + 1u] = currPos.y;
    gBatchOutBlasPositionsF32[baseF + 2u] = currPos.z;
}

// ============================================================================
// Reverse-Z (`1.0` near -> `0.0` far) Conservative `2x2` Hi-Z Mip Downsampler
// ============================================================================

struct GpuHiZUniforms
{
    uint srcWidth;
    uint srcHeight;
    uint dstWidth;
    uint dstHeight;
};

[[vk::binding(0, 0)]] StructuredBuffer<GpuHiZUniforms> gHiZUni;
[[vk::binding(1, 0)]] StructuredBuffer<float> gHiZSrc;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> gHiZDst;

[shader("compute")]
[numthreads(8, 8, 1)]
void csDownsampleHiZMip(uint3 tid : SV_DispatchThreadID)
{
    GpuHiZUniforms u = gHiZUni[0];
    if (tid.x >= u.dstWidth || tid.y >= u.dstHeight)
    {
        return;
    }

    uint sx0 = min(tid.x * 2u, u.srcWidth - 1u);
    uint sy0 = min(tid.y * 2u, u.srcHeight - 1u);
    uint sx1 = min(sx0 + 1u, u.srcWidth - 1u);
    uint sy1 = min(sy0 + 1u, u.srcHeight - 1u);

    // Under Reverse-Z (`1.0` = z_near, `0.0` = infinity), the conservative farthest depth in a `2x2`
    // tile is `min(d00, d10, d01, d11)` so an object is occluded iff `objMaxReverseZ < tileMinReverseZ`!
    float d00 = gHiZSrc[sy0 * u.srcWidth + sx0];
    float d10 = gHiZSrc[sy0 * u.srcWidth + sx1];
    float d01 = gHiZSrc[sy1 * u.srcWidth + sx0];
    float d11 = gHiZSrc[sy1 * u.srcWidth + sx1];
    gHiZDst[tid.y * u.dstWidth + tid.x] = min(min(d00, d10), min(d01, d11));
}

// ============================================================================
// Backwards-Compatible Dual-Buffer Motion-Delta Skinning (`csDualBufferSkinning`)
// ============================================================================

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

[[vk::binding(0, 0)]] ConstantBuffer<GpuSkinDualPalette> gPalette;
[[vk::binding(1, 0)]] StructuredBuffer<GpuSkinVertex> gBindVertices;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> gMotionMicrometresOut;

float3 skinPoint4(float4x4 palette[16], float3 pos, uint4 indices, float4 weights)
{
    float4 hp = float4(pos, 1.0);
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

// ============================================================================
// Zero-Readback Multi-Mesh Inline `Modern`-Tier GPU Skinning (`csSkinModernVerticesBatch`)
// ============================================================================

struct GpuModernSkinnedVertex
{
    float3 position;
    float u;
    float3 normal;
    float v;
};

[[vk::binding(0, 0)]] StructuredBuffer<GpuSkinBatchJob> gModernBatchSkinJobs;
[[vk::binding(1, 0)]] StructuredBuffer<GpuBindSkinVertex> gModernBatchBindVerts;
[[vk::binding(2, 0)]] StructuredBuffer<column_major float4x4> gModernBatchCurrBones;
[[vk::binding(3, 0)]] RWStructuredBuffer<GpuModernSkinnedVertex> gModernBatchOutVerts;

[shader("compute")]
[numthreads(64, 1, 1)]
void csSkinModernVerticesBatch(uint3 tid : SV_DispatchThreadID, uint3 gid : SV_GroupID)
{
    uint jobIdx = gid.y;
    GpuSkinBatchJob job0 = gModernBatchSkinJobs[0];
    if (jobIdx >= job0.jobCount)
    {
        return;
    }
    GpuSkinBatchJob job = gModernBatchSkinJobs[jobIdx];
    uint vi = tid.x;
    if (vi >= job.vertexCount)
    {
        return;
    }

    GpuBindSkinVertex bv = gModernBatchBindVerts[job.firstBindVert + vi];
    float3 currPos = float3(0.0, 0.0, 0.0);
    float3 currNrm = float3(0.0, 0.0, 0.0);
    uint maxBone = max(1u, job.boneCount) - 1u;

    [unroll]
    for (int lane = 0; lane < 4; ++lane)
    {
        float w = bv.boneWeights[lane];
        if (w > 1e-6)
        {
            uint bi = job.firstBone + min(bv.boneIndices[lane], maxBone);
            float4x4 mCurr = gModernBatchCurrBones[bi];
            currPos += mul(mCurr, float4(bv.position, 1.0)).xyz * w;
            currNrm += mul((float3x3)mCurr, bv.normal) * w;
        }
    }

    float nLen = length(currNrm);
    float3 safeNrm = (nLen > 1e-6) ? (currNrm / nLen) : float3(0.0, 1.0, 0.0);

    GpuModernSkinnedVertex outV;
    outV.position = currPos;
    outV.u = bv.u;
    outV.normal = safeNrm;
    outV.v = bv.v;
    gModernBatchOutVerts[job.firstPackedVert + vi] = outV;
}
