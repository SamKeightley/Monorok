// Monorok Engine v14.0 — DirectX 12 Ultimate SM 6.6 `ExecuteIndirect` Two-Phase `Hi-Z` Culling
// & `65,536`-Slot Persistent GPU Compute VFX Particle Pool (`SPEC.md GPU-002, REN-005, SHD-004`)

struct Dx12TwoPhaseCullUniforms
{
    float4 vpCol0;
    float4 vpCol1;
    float4 vpCol2;
    float4 vpCol3;
    float4 camEyeNear;   // xyz = eye, w = zNear
    uint4 counts;        // x = meshletCount, y = hizWidth, z = hizHeight, w = prevHiZValid
};

struct Dx12MeshletBound
{
    float4 worldSphere;  // xyz = center, w = radius
};

cbuffer CbDx12Cull : register(b0)
{
    Dx12TwoPhaseCullUniforms gCullUni;
};

StructuredBuffer<Dx12MeshletBound> gMeshletBounds : register(t0);
StructuredBuffer<float> gPrevHiZ : register(t1);
StructuredBuffer<float> gCurrHiZ : register(t2);

// Layout of `gIndirectAndQueues` (`u0`):
//   [0..2]  = Phase 1 visible `D3D12_DISPATCH_ARGUMENTS` `(groupsX, 1, 1)`
//   [3]     = Phase 1 visible count
//   [4..6]  = Phase 2 occluded `D3D12_DISPATCH_ARGUMENTS` `(groupsX, 1, 1)`
//   [7]     = Phase 2 candidate count
//   [8]     = Final Phase 2 rescued disoccluded count
//   [16 .. 16 + 65536]         = Phase 1 visible meshlet IDs
//   [65552 .. 65552 + 65536]   = Phase 2 occluded candidate meshlet IDs
//   [131088 .. 131088 + 65536] = Phase 2 disoccluded rescued meshlet IDs
RWStructuredBuffer<uint> gIndirectAndQueues : register(u0);

// Returns `-1` when frustum-rejected, `0` when Hi-Z occluded, `1` when visible.
// `hizSource`: `0 = frustum only`, `1 = gPrevHiZ`, `2 = gCurrHiZ`.
int classifySphereAgainstHiZ(float4 sphere, uint hizSource)
{
    float4 clipC = gCullUni.vpCol0 * sphere.x
        + gCullUni.vpCol1 * sphere.y
        + gCullUni.vpCol2 * sphere.z
        + gCullUni.vpCol3;
    float r = max(sphere.w, 0.001);
    if (clipC.w + r <= gCullUni.camEyeNear.w)
    {
        return -1;
    }
    if (abs(clipC.x) > clipC.w + r * 2.2 || abs(clipC.y) > clipC.w + r * 2.2)
    {
        return -1;
    }
    uint hizW = gCullUni.counts.y;
    uint hizH = gCullUni.counts.z;
    if (hizSource == 0u || hizW == 0u || hizH == 0u)
    {
        return 1;
    }
    float nearDepthZ = max(clipC.w - r, gCullUni.camEyeNear.w);
    float sphereReverseZ = clamp(gCullUni.camEyeNear.w / nearDepthZ, 0.0, 1.0);
    float invW = 1.0 / max(clipC.w, 1e-4);
    float2 uv = clamp(
        float2(clipC.x * invW * 0.5 + 0.5, 0.5 - clipC.y * invW * 0.5),
        float2(0.0, 0.0),
        float2(0.999, 0.999)
    );
    uint hx = min(uint(uv.x * float(hizW)), hizW - 1u);
    uint hy = min(uint(uv.y * float(hizH)), hizH - 1u);
    uint idx = hy * hizW + hx;
    float hizMinRevZ = (hizSource == 1u) ? gPrevHiZ[idx] : gCurrHiZ[idx];
    return (sphereReverseZ >= (hizMinRevZ - 1e-4)) ? 1 : 0;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csDx12ClassifyMeshletsPhase1(uint3 tid : SV_DispatchThreadID)
{
    uint mid = tid.x;
    if (mid >= gCullUni.counts.x)
    {
        return;
    }

    uint hizMode = (gCullUni.counts.w != 0u) ? 1u : 0u;
    int cls = classifySphereAgainstHiZ(gMeshletBounds[mid].worldSphere, hizMode);
    if (cls < 0)
    {
        return;
    }

    if (cls > 0)
    {
        uint slot = 0u;
        InterlockedAdd(gIndirectAndQueues[3], 1u, slot);
        if (slot < 65536u)
        {
            gIndirectAndQueues[16u + slot] = mid;
            uint groups = (slot + 64u) / 64u;
            uint prevG;
            InterlockedMax(gIndirectAndQueues[0], groups, prevG);
            gIndirectAndQueues[1] = 1u;
            gIndirectAndQueues[2] = 1u;
        }
    }
    else
    {
        uint p2Slot = 0u;
        InterlockedAdd(gIndirectAndQueues[7], 1u, p2Slot);
        if (p2Slot < 65536u)
        {
            gIndirectAndQueues[65552u + p2Slot] = mid;
            uint p2Groups = (p2Slot + 64u) / 64u;
            uint prevG2;
            InterlockedMax(gIndirectAndQueues[4], p2Groups, prevG2);
            gIndirectAndQueues[5] = 1u;
            gIndirectAndQueues[6] = 1u;
        }
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csDx12RetestDisoccludedPhase2(uint3 tid : SV_DispatchThreadID)
{
    uint p2Count = gIndirectAndQueues[7];
    if (tid.x >= p2Count)
    {
        return;
    }

    uint mid = gIndirectAndQueues[65552u + tid.x];
    int cls = classifySphereAgainstHiZ(gMeshletBounds[mid].worldSphere, 2u);
    if (cls > 0)
    {
        uint rescued = 0u;
        InterlockedAdd(gIndirectAndQueues[8], 1u, rescued);
        if (rescued < 65536u)
        {
            gIndirectAndQueues[131088u + rescued] = mid;
        }
    }
}

// ============================================================================
// DirectX 12 `65,536`-Slot Persistent GPU Compute VFX Particle Pool
// ============================================================================
struct Dx12VfxUniforms
{
    float4 camEyeFov;
    float4 camForwardAspect;
    float4 camRightDt;
    float4 camUpTime;
    uint4 viewportAndCounts; // x = width, y = height, z = emitterCount, w = poolLimit
};

struct GpuVfxEmitterCmd
{
    float4 originSpread;
    float4 dirSpeedMin;
    float4 gravitySpeedMax;
    float4 physicsParams;
    float4 lifeSizeFloor;
    float4 tintRgba;
    uint4 poolRange;
    uint4 stretchSeedBlend;
};

struct Dx12GpuParticle
{
    float4 posAge;     // xyz = worldPos, w = ageSec
    float4 velLife;    // xyz = velocity, w = maxLifetimeSec (<= 0 = dead)
    float4 colorSize;  // xyz = linearRgb, w = currentRadiusPxOrWorld
};

cbuffer CbDx12Vfx : register(b1)
{
    Dx12VfxUniforms gVfxUni;
};

StructuredBuffer<GpuVfxEmitterCmd> gVfxEmitters : register(t3);
RWStructuredBuffer<Dx12GpuParticle> gVfxParticles : register(u1);
RWStructuredBuffer<uint> gVfxTileBins : register(u2);
RWStructuredBuffer<uint> gVfxOutRgba : register(u3);

uint vfxHash(uint x)
{
    uint state = x * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float vfxRand01(inout uint seed)
{
    seed = vfxHash(seed);
    return float(seed & 0x00FFFFFFu) * (1.0 / 16777216.0);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void csDx12ClearVfxTiles(uint3 tid : SV_DispatchThreadID)
{
    uint tilesX = (gVfxUni.viewportAndCounts.x + 15u) / 16u;
    uint tilesY = (gVfxUni.viewportAndCounts.y + 15u) / 16u;
    if (tid.x < tilesX * tilesY)
    {
        gVfxTileBins[tid.x * 65u] = 0u;
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csDx12StepAndBinVfxParticles(uint3 tid : SV_DispatchThreadID)
{
    uint idx = tid.x;
    if (idx >= gVfxUni.viewportAndCounts.w)
    {
        return;
    }

    Dx12GpuParticle p = gVfxParticles[idx];
    uint emCount = min(gVfxUni.viewportAndCounts.z, 64u);
    for (uint ei = 0u; ei < emCount; ++ei)
    {
        GpuVfxEmitterCmd em = gVfxEmitters[ei];
        uint pFirst = em.poolRange.x;
        uint pCap = max(em.poolRange.y, 1u);
        uint sCur = em.poolRange.z;
        uint sCnt = em.poolRange.w;
        if (sCnt > 0u && idx >= pFirst && idx < pFirst + pCap)
        {
            uint localOff = (idx - pFirst + pCap - (sCur % pCap)) % pCap;
            if (localOff < sCnt)
            {
                uint seed = vfxHash(idx ^ em.stretchSeedBlend.y ^ (localOff * 9781u));
                float u1 = vfxRand01(seed) * 2.0 - 1.0;
                float u2 = vfxRand01(seed) * 2.0 - 1.0;
                float u3 = vfxRand01(seed);
                float3 baseDir = normalize(em.dirSpeedMin.xyz + float3(u1, u2, u1 * u2) * em.originSpread.w);
                float spd = lerp(em.dirSpeedMin.w, em.gravitySpeedMax.w, u3);
                p.posAge = float4(em.originSpread.xyz, 0.0);
                p.velLife = float4(baseDir * spd, max(em.lifeSizeFloor.x, 0.05));
                p.colorSize = float4(em.tintRgba.xyz, max(em.lifeSizeFloor.y, 0.02));
            }
        }
    }

    if (p.velLife.w <= 0.0)
    {
        return;
    }

    float dt = clamp(gVfxUni.camRightDt.w, 0.0, 0.1);
    p.posAge.w += dt;
    if (p.posAge.w >= p.velLife.w)
    {
        p.velLife.w = 0.0;
        gVfxParticles[idx] = p;
        return;
    }

    p.velLife.xyz += float3(0.0, -9.81, 0.0) * (dt * 0.35);
    p.posAge.xyz += p.velLife.xyz * dt;
    gVfxParticles[idx] = p;

    float3 rel = p.posAge.xyz - gVfxUni.camEyeFov.xyz;
    float vz = dot(rel, gVfxUni.camForwardAspect.xyz);
    if (vz <= 0.1)
    {
        return;
    }
    float vx = dot(rel, gVfxUni.camRightDt.xyz) / (vz * max(gVfxUni.camEyeFov.w * gVfxUni.camForwardAspect.w, 1e-3));
    float vy = dot(rel, gVfxUni.camUpTime.xyz) / (vz * max(gVfxUni.camEyeFov.w, 1e-3));
    if (abs(vx) > 1.25 || abs(vy) > 1.25)
    {
        return;
    }

    float2 pxCenter = float2(
        (vx * 0.5 + 0.5) * float(gVfxUni.viewportAndCounts.x),
        (0.5 - vy * 0.5) * float(gVfxUni.viewportAndCounts.y)
    );
    float radPx = clamp((p.colorSize.w / vz) * float(gVfxUni.viewportAndCounts.y) * 0.5, 1.5, 24.0);

    uint tilesX = (gVfxUni.viewportAndCounts.x + 15u) / 16u;
    uint tilesY = (gVfxUni.viewportAndCounts.y + 15u) / 16u;
    int tx0 = max(0, int(floor((pxCenter.x - radPx) / 16.0)));
    int tx1 = min(int(tilesX) - 1, int(floor((pxCenter.x + radPx) / 16.0)));
    int ty0 = max(0, int(floor((pxCenter.y - radPx) / 16.0)));
    int ty1 = min(int(tilesY) - 1, int(floor((pxCenter.y + radPx) / 16.0)));

    for (int ty = ty0; ty <= ty1; ++ty)
    {
        for (int tx = tx0; tx <= tx1; ++tx)
        {
            uint base = (uint(ty) * tilesX + uint(tx)) * 65u;
            uint slot = 0u;
            InterlockedAdd(gVfxTileBins[base], 1u, slot);
            if (slot < 64u)
            {
                gVfxTileBins[base + 1u + slot] = idx;
            }
        }
    }
}

[shader("compute")]
[numthreads(16, 16, 1)]
void csDx12CompositeVfxTiles(uint3 tid : SV_DispatchThreadID)
{
    uint px = tid.x;
    uint py = tid.y;
    uint width = gVfxUni.viewportAndCounts.x;
    uint height = gVfxUni.viewportAndCounts.y;
    if (px >= width || py >= height)
    {
        return;
    }

    uint tilesX = (width + 15u) / 16u;
    uint base = ((py / 16u) * tilesX + (px / 16u)) * 65u;
    uint count = min(gVfxTileBins[base], 64u);
    if (count == 0u)
    {
        return;
    }

    float3 addRgb = float3(0.0, 0.0, 0.0);
    float2 pScreen = float2(float(px) + 0.5, float(py) + 0.5);
    for (uint i = 0u; i < count; ++i)
    {
        Dx12GpuParticle p = gVfxParticles[gVfxTileBins[base + 1u + i]];
        float3 rel = p.posAge.xyz - gVfxUni.camEyeFov.xyz;
        float vz = max(dot(rel, gVfxUni.camForwardAspect.xyz), 0.1);
        float vx = dot(rel, gVfxUni.camRightDt.xyz) / (vz * max(gVfxUni.camEyeFov.w * gVfxUni.camForwardAspect.w, 1e-3));
        float vy = dot(rel, gVfxUni.camUpTime.xyz) / (vz * max(gVfxUni.camEyeFov.w, 1e-3));
        float2 center = float2((vx * 0.5 + 0.5) * float(width), (0.5 - vy * 0.5) * float(height));
        float radPx = clamp((p.colorSize.w / vz) * float(height) * 0.5, 1.5, 24.0);
        float2 d = (pScreen - center) / radPx;
        float falloff = exp(-dot(d, d) * 3.2) * (1.0 - clamp(p.posAge.w / max(p.velLife.w, 1e-3), 0.0, 1.0));
        addRgb += p.colorSize.xyz * falloff;
    }

    uint flatIdx = py * width + px;
    uint cur = gVfxOutRgba[flatIdx];
    float3 baseCol = float3(
        float(cur & 0xFFu),
        float((cur >> 8u) & 0xFFu),
        float((cur >> 16u) & 0xFFu)
    ) * (1.0 / 255.0);
    float3 outCol = clamp(baseCol + addRgb, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));
    uint r8 = uint(outCol.x * 255.0 + 0.5);
    uint g8 = uint(outCol.y * 255.0 + 0.5);
    uint b8 = uint(outCol.z * 255.0 + 0.5);
    gVfxOutRgba[flatIdx] = r8 | (g8 << 8u) | (b8 << 16u) | 0xFF000000u;
}
