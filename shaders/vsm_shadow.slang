// Monorok Engine v14.0 — 4-Cascade Paged Virtual Shadow Maps (`VSM`) for `Modern` & Distant Terrain
// (`SPEC.md REN-M06, SHD-005`)
//
// Entry points:
//   0. `csResetVsmPageTable`         : Resets `4 x 32 x 32` virtual page table & physical allocator.
//   1. `csMarkNeededVsmPages`        : Reconstructs visible world positions from Reverse-Z depth,
//                                      selects tightest sun clipmap cascade `0..3`, and allocates
//                                      `64x64` physical `R32_UINT` shadow pages on demand.
//   2. `csClearAllocatedVsmPages`    : Clears allocated `64x64` physical pages (`0u` far depth).
//   3. `csRasterVsmShadowTris`       : Orthographic sun-space triangle rasterizer writing `InterlockedMax`
//                                      depth into allocated physical `VSM` pages.
//   4. `csEvaluateVsmDirectionalMask`: 4-tap rotated Poisson PCF soft shadow evaluation (`[0..1]`).

struct GpuVsmCascadeDesc
{
    column_major float4x4 lightViewProj;
    float4 cascadeOriginScale; // xyz = snappedWorldCenter, w = halfExtentM
    uint4 pageOffsetBias;      // x = virtualPageBase, y = cascadeIdx, z = biasBits, w = activeFlag
};

struct GpuVsmUniforms
{
    float4 camEyeFov;          // xyz = eye, w = fovTanHalf
    float4 camForwardAspect;   // xyz = fwd, w = aspect
    float4 camRightPad;        // xyz = right
    float4 camUpPad;           // xyz = up
    float4 sunDirSoftness;     // xyz = toSun, w = pcfRadiusTexels
    uint4 counts;              // x = width, y = height, z = triCount, w = maxPhysicalPages
    GpuVsmCascadeDesc cascades[4];
};

struct GpuVsmTriangle
{
    float4 v0;
    float4 v1;
    float4 v2;
};

static const uint VSM_PAGE_GRID = 32u;
static const uint VSM_PAGE_PX = 64u;
static const uint VSM_UNMAPPED = 0xFFFFFFFFu;

[[vk::binding(0, 0)]]
StructuredBuffer<GpuVsmUniforms> gVsmUni;

[[vk::binding(1, 0)]]
StructuredBuffer<uint> gSceneDepthBits;

[[vk::binding(2, 0)]]
StructuredBuffer<GpuVsmTriangle> gShadowTris;

[[vk::binding(3, 0)]]
RWStructuredBuffer<uint> gVsmPageTable; // [0..4095] = physicalPageIdx or VSM_UNMAPPED; [4096] = allocCounter

[[vk::binding(4, 0)]]
RWStructuredBuffer<uint> gVsmPhysicalPool; // maxPhysicalPages * 64 * 64 u32 depth words

[[vk::binding(5, 0)]]
RWStructuredBuffer<float> gOutShadowMask;

uint selectVsmCascade(GpuVsmUniforms u, float3 worldPos, out float2 outUv, out float outDepth01)
{
    [unroll]
    for (uint ci = 0u; ci < 4u; ++ci)
    {
        if (u.cascades[ci].pageOffsetBias.w != 0u)
        {
            float4 clip = mul(u.cascades[ci].lightViewProj, float4(worldPos, 1.0));
            float3 ndc = clip.xyz / max(clip.w, 1e-5);
            float2 uv = float2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
            if (uv.x >= 0.02 && uv.x <= 0.98 && uv.y >= 0.02 && uv.y <= 0.98 && ndc.z >= 0.0 && ndc.z <= 1.0)
            {
                outUv = uv;
                outDepth01 = ndc.z;
                return ci;
            }
        }
    }
    outUv = float2(0.5, 0.5);
    outDepth01 = 0.0;
    return 4u;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void csResetVsmPageTable(uint3 tid : SV_DispatchThreadID)
{
    uint idx = tid.x;
    if (idx < 4096u)
    {
        gVsmPageTable[idx] = VSM_UNMAPPED;
    }
    else if (idx == 4096u)
    {
        gVsmPageTable[4096u] = 0u;
    }
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csMarkNeededVsmPages(uint3 tid : SV_DispatchThreadID)
{
    GpuVsmUniforms u = gVsmUni[0];
    uint px = tid.x * 2u;
    uint py = tid.y * 2u;
    if (px >= u.counts.x || py >= u.counts.y)
    {
        return;
    }

    uint depthBits = gSceneDepthBits[py * u.counts.x + px];
    if (depthBits == 0u)
    {
        return;
    }
    float invZ = max(asfloat(depthBits), 1e-6);
    float camZ = 1.0 / invZ;
    float sx = ((float(px) + 0.5) / float(u.counts.x)) * 2.0 - 1.0;
    float sy = 1.0 - ((float(py) + 0.5) / float(u.counts.y)) * 2.0;
    float3 worldPos = u.camEyeFov.xyz
        + u.camForwardAspect.xyz * camZ
        + u.camRightPad.xyz * (sx * u.camEyeFov.w * u.camForwardAspect.w * camZ)
        + u.camUpPad.xyz * (sy * u.camEyeFov.w * camZ);

    float2 uv;
    float depth01;
    uint ci = selectVsmCascade(u, worldPos, uv, depth01);
    if (ci >= 4u)
    {
        return;
    }

    uint vx = min(uint(uv.x * float(VSM_PAGE_GRID)), VSM_PAGE_GRID - 1u);
    uint vy = min(uint(uv.y * float(VSM_PAGE_GRID)), VSM_PAGE_GRID - 1u);
    uint vIdx = ci * 1024u + vy * VSM_PAGE_GRID + vx;

    if (gVsmPageTable[vIdx] == VSM_UNMAPPED)
    {
        uint prev = VSM_UNMAPPED;
        InterlockedCompareExchange(gVsmPageTable[vIdx], VSM_UNMAPPED, 0xFFFFFFFEu, prev);
        if (prev == VSM_UNMAPPED)
        {
            uint physPage = 0u;
            InterlockedAdd(gVsmPageTable[4096u], 1u, physPage);
            gVsmPageTable[vIdx] = (physPage < u.counts.w) ? physPage : VSM_UNMAPPED;
        }
    }
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csClearAllocatedVsmPages(uint3 tid : SV_DispatchThreadID)
{
    GpuVsmUniforms u = gVsmUni[0];
    uint pageIdx = tid.z;
    uint allocCount = min(gVsmPageTable[4096u], u.counts.w);
    if (pageIdx >= allocCount || tid.x >= VSM_PAGE_PX || tid.y >= VSM_PAGE_PX)
    {
        return;
    }
    uint offset = (pageIdx * VSM_PAGE_PX * VSM_PAGE_PX) + tid.y * VSM_PAGE_PX + tid.x;
    gVsmPhysicalPool[offset] = 0u;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csRasterVsmShadowTris(uint3 tid : SV_DispatchThreadID)
{
    GpuVsmUniforms u = gVsmUni[0];
    uint triIdx = tid.x;
    uint ci = tid.y;
    if (triIdx >= u.counts.z || ci >= 4u || u.cascades[ci].pageOffsetBias.w == 0u)
    {
        return;
    }

    GpuVsmTriangle tri = gShadowTris[triIdx];
    float4 c0 = mul(u.cascades[ci].lightViewProj, float4(tri.v0.xyz, 1.0));
    float4 c1 = mul(u.cascades[ci].lightViewProj, float4(tri.v1.xyz, 1.0));
    float4 c2 = mul(u.cascades[ci].lightViewProj, float4(tri.v2.xyz, 1.0));

    float2 p0 = float2(c0.x * 0.5 + 0.5, 0.5 - c0.y * 0.5) * float(VSM_PAGE_GRID * VSM_PAGE_PX);
    float2 p1 = float2(c1.x * 0.5 + 0.5, 0.5 - c1.y * 0.5) * float(VSM_PAGE_GRID * VSM_PAGE_PX);
    float2 p2 = float2(c2.x * 0.5 + 0.5, 0.5 - c2.y * 0.5) * float(VSM_PAGE_GRID * VSM_PAGE_PX);

    float area = (p1.x - p0.x) * (p2.y - p0.y) - (p1.y - p0.y) * (p2.x - p0.x);
    if (abs(area) < 1e-4)
    {
        return;
    }
    float invArea = 1.0 / area;
    float virtualRes = float(VSM_PAGE_GRID * VSM_PAGE_PX);
    int minX = max(0, int(floor(min(p0.x, min(p1.x, p2.x)))));
    int maxX = min(int(virtualRes) - 1, int(ceil(max(p0.x, max(p1.x, p2.x)))));
    int minY = max(0, int(floor(min(p0.y, min(p1.y, p2.y)))));
    int maxY = min(int(virtualRes) - 1, int(ceil(max(p0.y, max(p1.y, p2.y)))));
    if (minX > maxX || minY > maxY || (maxX - minX) > 256 || (maxY - minY) > 256)
    {
        return;
    }

    for (int y = minY; y <= maxY; ++y)
    {
        uint vy = uint(y) / VSM_PAGE_PX;
        for (int x = minX; x <= maxX; ++x)
        {
            uint vx = uint(x) / VSM_PAGE_PX;
            uint physPage = gVsmPageTable[ci * 1024u + vy * VSM_PAGE_GRID + vx];
            if (physPage >= u.counts.w)
            {
                x = int((vx + 1u) * VSM_PAGE_PX) - 1;
                continue;
            }
            float2 samplePt = float2(float(x) + 0.5, float(y) + 0.5);
            float w0 = ((p1.x - samplePt.x) * (p2.y - samplePt.y) - (p1.y - samplePt.y) * (p2.x - samplePt.x)) * invArea;
            float w1 = ((p2.x - samplePt.x) * (p0.y - samplePt.y) - (p2.y - samplePt.y) * (p0.x - samplePt.x)) * invArea;
            float w2 = 1.0 - w0 - w1;
            if (w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4)
            {
                float z01 = clamp(c0.z * w0 + c1.z * w1 + c2.z * w2, 0.0, 1.0);
                // Store `1.0 - z01` (`near sun = 1.0`, `far = 0.0`) so `InterlockedMax` retains nearest occluder!
                uint depthQuant = uint(round((1.0 - z01) * 4294967040.0));
                uint lx = uint(x) & (VSM_PAGE_PX - 1u);
                uint ly = uint(y) & (VSM_PAGE_PX - 1u);
                uint prev;
                InterlockedMax(gVsmPhysicalPool[(physPage * VSM_PAGE_PX * VSM_PAGE_PX) + ly * VSM_PAGE_PX + lx], depthQuant, prev);
            }
        }
    }
}

float sampleVsmSingleTap(GpuVsmUniforms u, uint ci, float2 uv, float receiverNearScore, float biasScore)
{
    float virtualRes = float(VSM_PAGE_GRID * VSM_PAGE_PX);
    float2 vPx = clamp(uv * virtualRes, float2(0.0, 0.0), float2(virtualRes - 1.0, virtualRes - 1.0));
    uint ix = uint(vPx.x);
    uint iy = uint(vPx.y);
    uint vx = ix / VSM_PAGE_PX;
    uint vy = iy / VSM_PAGE_PX;
    uint physPage = gVsmPageTable[ci * 1024u + vy * VSM_PAGE_GRID + vx];
    if (physPage >= u.counts.w)
    {
        return 1.0;
    }
    uint lx = ix & (VSM_PAGE_PX - 1u);
    uint ly = iy & (VSM_PAGE_PX - 1u);
    uint occQuant = gVsmPhysicalPool[(physPage * VSM_PAGE_PX * VSM_PAGE_PX) + ly * VSM_PAGE_PX + lx];
    if (occQuant == 0u)
    {
        return 1.0;
    }
    float occNearScore = float(occQuant) / 4294967040.0;
    return (occNearScore > receiverNearScore + biasScore) ? 0.0 : 1.0;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csEvaluateVsmDirectionalMask(uint3 tid : SV_DispatchThreadID)
{
    GpuVsmUniforms u = gVsmUni[0];
    uint px = tid.x;
    uint py = tid.y;
    if (px >= u.counts.x || py >= u.counts.y)
    {
        return;
    }

    uint flatIdx = py * u.counts.x + px;
    uint depthBits = gSceneDepthBits[flatIdx];
    if (depthBits == 0u)
    {
        gOutShadowMask[flatIdx] = 1.0;
        return;
    }

    float camZ = 1.0 / max(asfloat(depthBits), 1e-6);
    float sx = ((float(px) + 0.5) / float(u.counts.x)) * 2.0 - 1.0;
    float sy = 1.0 - ((float(py) + 0.5) / float(u.counts.y)) * 2.0;
    float3 worldPos = u.camEyeFov.xyz
        + u.camForwardAspect.xyz * camZ
        + u.camRightPad.xyz * (sx * u.camEyeFov.w * u.camForwardAspect.w * camZ)
        + u.camUpPad.xyz * (sy * u.camEyeFov.w * camZ);

    float2 uv;
    float depth01;
    uint ci = selectVsmCascade(u, worldPos, uv, depth01);
    if (ci >= 4u)
    {
        gOutShadowMask[flatIdx] = 1.0;
        return;
    }

    float receiverNearScore = clamp(1.0 - depth01, 0.0, 1.0);
    float biasScore = max(asfloat(u.cascades[ci].pageOffsetBias.z), 0.0025);
    float invVirt = max(u.sunDirSoftness.w, 0.75) / float(VSM_PAGE_GRID * VSM_PAGE_PX);
    float ang = float((px * 1973u + py * 9277u) & 255u) * (6.2831853 / 256.0);
    float ca = cos(ang);
    float sa = sin(ang);

    const float2 poisson[4] = {
        float2(-0.94201624, -0.39906216),
        float2(0.94558609, -0.76890725),
        float2(-0.09418410, -0.92938870),
        float2(0.34495938, 0.29387760)
    };

    float visSum = 0.0;
    [unroll]
    for (uint k = 0u; k < 4u; ++k)
    {
        float2 rot = float2(
            poisson[k].x * ca - poisson[k].y * sa,
            poisson[k].x * sa + poisson[k].y * ca
        );
        visSum += sampleVsmSingleTap(u, ci, uv + rot * invVirt, receiverNearScore, biasScore);
    }
    gOutShadowMask[flatIdx] = visSum * 0.25;
}
