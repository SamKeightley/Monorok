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
    uint packedColor;
};

// Exact 3x3 cofactor (adjugate-transpose) matrix for distortion-free normal transformation
// under non-uniform bone scaling or shear (`N' = normalize(cofactor(M) * N)`).
float3x3 cofactor3x3(float3x3 m)
{
    float3 r0 = m[0];
    float3 r1 = m[1];
    float3 r2 = m[2];
    return float3x3(
        cross(r1, r2),
        cross(r2, r0),
        cross(r0, r1)
    );
}

float3 transformNormalSafe(float3x3 m, float3 n)
{
    float3x3 cof = cofactor3x3(m);
    float3 tn = mul(cof, n);
    float len2 = dot(tn, tn);
    if (len2 > 1e-10)
    {
        return tn * rsqrt(len2);
    }
    float3 fallback = mul(m, n);
    float fLen2 = dot(fallback, fallback);
    if (fLen2 > 1e-10)
    {
        return fallback * rsqrt(fLen2);
    }
    float nLen2 = dot(n, n);
    return (nLen2 > 1e-10) ? (n * rsqrt(nLen2)) : float3(0.0, 1.0, 0.0);
}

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
    float3x3 blendM3 = float3x3(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    float weightSum = 0.0;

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
            blendM3 += ((float3x3)mCurr) * w;
            weightSum += w;
        }
    }

    float3 safeNrm;
    if (weightSum <= 1e-6)
    {
        currPos = bv.position;
        prevPos = bv.position;
        float bnLen2 = dot(bv.normal, bv.normal);
        safeNrm = (bnLen2 > 1e-10) ? (bv.normal * rsqrt(bnLen2)) : float3(0.0, 1.0, 0.0);
    }
    else
    {
        float invW = 1.0 / weightSum;
        currPos *= invW;
        prevPos *= invW;
        safeNrm = transformNormalSafe(blendM3 * invW, bv.normal);
    }

    GpuSkinnedPackedVertex outV;
    outV.position = currPos;
    outV.u = bv.u;
    outV.normal = safeNrm;
    outV.v = bv.v;
    outV.prevPosition = prevPos;
    outV.packedColor = gOutPackedVerts[vi].packedColor;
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
    float3x3 blendM3 = float3x3(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    float weightSum = 0.0;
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
            blendM3 += ((float3x3)mCurr) * w;
            weightSum += w;
        }
    }

    float3 safeNrm;
    if (weightSum <= 1e-6)
    {
        currPos = bv.position;
        prevPos = bv.position;
        float bnLen2 = dot(bv.normal, bv.normal);
        safeNrm = (bnLen2 > 1e-10) ? (bv.normal * rsqrt(bnLen2)) : float3(0.0, 1.0, 0.0);
    }
    else
    {
        float invW = 1.0 / weightSum;
        currPos *= invW;
        prevPos *= invW;
        safeNrm = transformNormalSafe(blendM3 * invW, bv.normal);
    }

    uint dstPacked = job.firstPackedVert + vi;
    GpuSkinnedPackedVertex outV;
    outV.position = currPos;
    outV.u = bv.u;
    outV.normal = safeNrm;
    outV.v = bv.v;
    outV.prevPosition = prevPos;
    outV.packedColor = gBatchOutPackedVerts[dstPacked].packedColor;
    gBatchOutPackedVerts[dstPacked] = outV;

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
    column_major float4x4 currBones[16];
    column_major float4x4 prevBones[16];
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

float3 skinPoint4(column_major float4x4 palette[16], float3 pos, uint4 indices, float4 weights)
{
    float4 hp = float4(pos, 1.0);
    float3 accum = float3(0.0, 0.0, 0.0);
    float wSum = 0.0;
    if (weights.x > 1e-6)
    {
        accum += mul(palette[min(indices.x, 15u)], hp).xyz * weights.x;
        wSum += weights.x;
    }
    if (weights.y > 1e-6)
    {
        accum += mul(palette[min(indices.y, 15u)], hp).xyz * weights.y;
        wSum += weights.y;
    }
    if (weights.z > 1e-6)
    {
        accum += mul(palette[min(indices.z, 15u)], hp).xyz * weights.z;
        wSum += weights.z;
    }
    if (weights.w > 1e-6)
    {
        accum += mul(palette[min(indices.w, 15u)], hp).xyz * weights.w;
        wSum += weights.w;
    }
    return (wSum > 1e-6) ? (accum / wSum) : pos;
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
    float3x3 blendM3 = float3x3(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    float weightSum = 0.0;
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
            blendM3 += ((float3x3)mCurr) * w;
            weightSum += w;
        }
    }

    float3 safeNrm;
    if (weightSum <= 1e-6)
    {
        currPos = bv.position;
        float bnLen2 = dot(bv.normal, bv.normal);
        safeNrm = (bnLen2 > 1e-10) ? (bv.normal * rsqrt(bnLen2)) : float3(0.0, 1.0, 0.0);
    }
    else
    {
        float invW = 1.0 / weightSum;
        currPos *= invW;
        safeNrm = transformNormalSafe(blendM3 * invW, bv.normal);
    }

    GpuModernSkinnedVertex outV;
    outV.position = currPos;
    outV.u = bv.u;
    outV.normal = safeNrm;
    outV.v = bv.v;
    gModernBatchOutVerts[job.firstPackedVert + vi] = outV;
}

// ============================================================================
// GPU Compute Foliage & Grass Wind Deformation (`csDeformFoliageWind`)
// Computes exact `currPos` & `prevPos` for SVGF motion vectors + BLAS refit!
// ============================================================================

struct GpuFoliageWindJob
{
    uint firstBindVert;
    uint vertexCount;
    uint firstPackedVert;
    uint firstDeformVert;
    uint jobCount;
    uint gustCount;
    uint pad0;
    uint pad1;
    float4 windDirTime;     // xy = windVelocityXZ, z = currTimeSec, w = prevTimeSec
    float4 gustStiffness;   // x = gustStrength, y = stiffness, z = meshPhase, w = bendScale
};

struct GpuFoliageBindVertex
{
    float3 position;
    float u;
    float3 normal;
    float v;
    float bendWeight;
    float branchPhase;
    float leafFlutter;
    uint packedColor;
};

struct GpuAnomalyGust
{
    float4 posRadius;          // xyz = world/local center, w = radiusM
    float4 strengthPhasePad;   // x = strength, y = phaseRad, z = swirlWeight, w = pad
};

[[vk::binding(0, 0)]] StructuredBuffer<GpuFoliageWindJob> gFoliageWindJobs;
[[vk::binding(1, 0)]] StructuredBuffer<GpuFoliageBindVertex> gFoliageBindVerts;
[[vk::binding(2, 0)]] StructuredBuffer<GpuAnomalyGust> gFoliageAnomalyGusts;
[[vk::binding(3, 0)]] RWStructuredBuffer<GpuSkinnedPackedVertex> gFoliageOutPackedVerts;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> gFoliageOutBlasPosF32;

float3 evalFoliageWindDisp(
    float3 bindPos,
    float bendWeight,
    float branchPhase,
    float leafFlutter,
    float2 windVel,
    float timeSec,
    float gustStrength,
    float stiffness,
    float meshPhase,
    float bendScale,
    uint gustCount
)
{
    float bw = clamp(bendWeight, 0.0, 1.0);
    if (bw <= 1e-4)
    {
        return float3(0.0, 0.0, 0.0);
    }
    float bendQuad = bw * bw;
    float windSpeed = length(windVel);
    float2 windDir = (windSpeed > 1e-3) ? (windVel / windSpeed) : float2(0.82, 0.57);
    float2 windPerp = float2(-windDir.y, windDir.x);

    // 2-octave traveling wind gust field across world/local XZ.
    float travelProj = dot(bindPos.xz, windDir);
    float crossProj = dot(bindPos.xz, windPerp);
    float phase0 = travelProj * 0.24 - timeSec * (1.25 + windSpeed * 0.22) + meshPhase + branchPhase;
    float phase1 = (travelProj * 0.58 + crossProj * 0.41) - timeSec * (2.65 + windSpeed * 0.35) + branchPhase * 1.73;

    float oct1 = sin(phase0) * 0.65 + 0.35;
    float oct2 = sin(phase1) * 0.35 + cos(phase1 * 1.43 + bindPos.y * 1.9) * 0.20;
    float gustEnv = (0.55 + 0.45 * sin(travelProj * 0.08 - timeSec * 0.72 + meshPhase)) * (1.0 + gustStrength * 0.75);

    float invStiff = 1.0 / max(stiffness, 0.25);
    float baseAmp = (0.045 + windSpeed * 0.022 + gustStrength * 0.055) * bendScale * invStiff;
    float mainPush = (oct1 * gustEnv + oct2 * 0.45) * baseAmp * bendQuad;
    float flutter = sin(timeSec * (5.2 + windSpeed * 0.9) + branchPhase * 3.1 + bindPos.x * 2.4 + bindPos.z * 2.1)
        * leafFlutter * (0.015 + windSpeed * 0.004) * bw * invStiff;

    float2 horiz = windDir * mainPush + windPerp * (oct2 * baseAmp * 0.35 * bendQuad + flutter);

    // Optional anomaly / explosion gust vortex centers (e.g. Vortex / Whirligig anomalies).
    uint cappedGusts = min(gustCount, 16u);
    for (uint gi = 0u; gi < cappedGusts; ++gi)
    {
        GpuAnomalyGust ag = gFoliageAnomalyGusts[gi];
        float3 toV = bindPos - ag.posRadius.xyz;
        float r = max(ag.posRadius.w, 0.1);
        float d2 = dot(toV, toV);
        if (d2 < r * r)
        {
            float d = sqrt(max(d2, 1e-4));
            float falloff = (1.0 - d / r);
            falloff *= falloff;
            float2 rad2 = (d > 1e-3) ? (toV.xz / max(length(toV.xz), 1e-3)) : float2(1.0, 0.0);
            float2 tang2 = float2(-rad2.y, rad2.x);
            float pulse = 0.65 + 0.35 * sin(timeSec * 4.2 + ag.strengthPhasePad.y - d * 2.2);
            float force = ag.strengthPhasePad.x * falloff * pulse * bendQuad * invStiff;
            horiz += (rad2 * (1.0 - ag.strengthPhasePad.z) + tang2 * ag.strengthPhasePad.z) * force;
        }
    }

    // Arc-length preservation: horizontal bend dips Y slightly so blades never stretch unnaturally.
    float hLen2 = dot(horiz, horiz);
    float yDrop = -min(0.45 * bw, hLen2 * 0.45);
    return float3(horiz.x, yDrop, horiz.y);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csDeformFoliageWind(uint3 tid : SV_DispatchThreadID, uint3 gid : SV_GroupID)
{
    uint jobIdx = gid.y;
    GpuFoliageWindJob job0 = gFoliageWindJobs[0];
    if (jobIdx >= job0.jobCount)
    {
        return;
    }
    GpuFoliageWindJob job = gFoliageWindJobs[jobIdx];
    uint vi = tid.x;
    if (vi >= job.vertexCount)
    {
        return;
    }

    GpuFoliageBindVertex bv = gFoliageBindVerts[job.firstBindVert + vi];
    float3 currDisp = evalFoliageWindDisp(
        bv.position,
        bv.bendWeight,
        bv.branchPhase,
        bv.leafFlutter,
        job.windDirTime.xy,
        job.windDirTime.z,
        job.gustStiffness.x,
        job.gustStiffness.y,
        job.gustStiffness.z,
        job.gustStiffness.w,
        job.gustCount
    );
    float3 prevDisp = evalFoliageWindDisp(
        bv.position,
        bv.bendWeight,
        bv.branchPhase,
        bv.leafFlutter,
        job.windDirTime.xy,
        job.windDirTime.w,
        job.gustStiffness.x,
        job.gustStiffness.y,
        job.gustStiffness.z,
        job.gustStiffness.w,
        job.gustCount
    );

    float3 currPos = bv.position + currDisp;
    float3 prevPos = bv.position + prevDisp;

    // Tilt vertex normal gently with horizontal bend so sunlit canopy sheen tracks wind gusts!
    float3 tiltedN = bv.normal + float3(currDisp.x * 0.55, 0.0, currDisp.z * 0.55);
    float nLen2 = dot(tiltedN, tiltedN);
    float3 safeN = (nLen2 > 1e-10) ? (tiltedN * rsqrt(nLen2)) : float3(0.0, 1.0, 0.0);

    uint dstPacked = job.firstPackedVert + vi;
    GpuSkinnedPackedVertex outV;
    outV.position = currPos;
    outV.u = bv.u;
    outV.normal = safeN;
    outV.v = bv.v;
    outV.prevPosition = prevPos;
    outV.packedColor = (bv.packedColor != 0u) ? bv.packedColor : gFoliageOutPackedVerts[dstPacked].packedColor;
    gFoliageOutPackedVerts[dstPacked] = outV;

    uint baseF = (job.firstDeformVert + vi) * 3u;
    gFoliageOutBlasPosF32[baseF + 0u] = currPos.x;
    gFoliageOutBlasPosF32[baseF + 1u] = currPos.y;
    gFoliageOutBlasPosF32[baseF + 2u] = currPos.z;
}
