// Monorok Engine v2.0 — GPU Compute Divergence-Free Curl-Noise Particle & Plane-Bounce VFX Pass

struct GpuVfxSimUniforms
{
    float3 gravity;
    float dtSec;
    float3 emitterOrigin;
    float drag;
    float curlStrength;
    float curlFrequency;
    float floorY;
    float restitution;
};

struct GpuVfxParticle
{
    float3 position;
    float ageSec;
    float3 velocity;
    float lifetimeSec;
};

[[vk::binding(0, 0)]]
ConstantBuffer<GpuVfxSimUniforms> gSim;

[[vk::binding(1, 0)]]
StructuredBuffer<GpuVfxParticle> gParticlesIn;

[[vk::binding(2, 0)]]
RWStructuredBuffer<uint> gParticleSpeedMmOut;

float3 evalCurlNoise(float3 p, float freq)
{
    float3 q = p * max(0.01, freq);
    return float3(
        cos(q.y) - cos(q.z),
        cos(q.z) - cos(q.x),
        cos(q.x) - cos(q.y)
    );
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csSimulateVfxParticles(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    uint idx = dispatchThreadId.x;
    uint count = 0;
    uint stride = 0;
    gParticlesIn.GetDimensions(count, stride);
    if (idx >= count)
    {
        return;
    }

    GpuVfxParticle p = gParticlesIn[idx];
    float newAge = p.ageSec + gSim.dtSec;
    if (newAge >= p.lifetimeSec)
    {
        gParticleSpeedMmOut[idx] = 0u;
        return;
    }

    float3 curl = evalCurlNoise(p.position, gSim.curlFrequency) * gSim.curlStrength;
    float3 vel = (p.velocity + (gSim.gravity + curl) * gSim.dtSec) * max(0.0, 1.0 - gSim.drag * gSim.dtSec);
    float3 pos = p.position + vel * gSim.dtSec;
    if (pos.y < gSim.floorY)
    {
        pos.y = gSim.floorY;
        if (vel.y < 0.0)
        {
            vel.y = -vel.y * gSim.restitution;
        }
    }

    // Encode alive bit in bit 31 + speed in mm/s in low 31 bits!
    uint speedMm = min(uint(round(length(vel) * 1000.0)), 0x7FFFFFFFu);
    gParticleSpeedMmOut[idx] = 0x80000000u | speedMm;
}

// ============================================================================
// Monorok v13.0 — Persistent 65,536-Particle In-VRAM GPU Compute VFX Pool
// with Hi-Z / G-Buffer Scene Depth Collisions, Cascaded SHARC GI Lighting,
// and 16x16 Early-Exit Screen-Tile Soft-Particle Compositor (`SHD-004`, `D-033`)
// ============================================================================

static const uint VFX_POOL_MAX = 65536u;
static const uint VFX_TILE_PX = 16u;
static const uint VFX_MAX_PER_TILE = 64u;
static const uint VFX_SHARC_CACHE_SIZE = 65536u;
static const float VFX_NEAR_Z = 0.04;

struct GpuVfxPoolUniforms
{
    float4 camEyeFov;           // xyz = camEye, w = fovTanHalf
    float4 camForwardAspect;    // xyz = camForward, w = aspect
    float4 camRightDt;          // xyz = camRight, w = dtSec
    float4 camUpTime;           // xyz = camUp, w = timeSec
    float4 sunDirLux;           // xyz = toSun, w = sunScale
    float4 sunColorSkyInt;      // xyz = sunColor, w = skyIntensity
    uint4 viewportAndCounts;    // x = outWidth, y = outHeight, z = depthWidth, w = depthHeight
    uint4 poolConfig;           // x = activePoolLimit, y = emitterCount, z = modeFlags, w = frameIdx
};

struct GpuVfxEmitterCmd
{
    float4 originSpread;        // xyz = origin, w = spreadConeRad
    float4 dirSpeedMin;         // xyz = emitDir, w = initialSpeedMin
    float4 gravitySpeedMax;     // xyz = gravity, w = initialSpeedMax
    float4 physicsParams;       // x = drag, y = curlStrength, z = curlFrequency, w = restitution
    float4 lifeSizeFloor;       // x = lifetimeSec, y = startSize, z = endSize, w = floorY
    float4 tintRgba;            // xyz = linearRgbPlusEmissive, w = opacity
    uint4 poolRange;            // x = poolFirst, y = poolCapacity, z = spawnCursor, w = spawnCount
    uint4 stretchSeedBlend;     // x = stretchBits, y = seed, z = blendMode, w = flags
};

struct GpuPersistentVfxParticle
{
    float3 position;
    float ageSec;
    float3 velocity;
    float lifetimeSec;
    uint emitterIdx;
    uint seedBits;
    float startSize;
    float endSize;
};

struct GpuProjectedVfxSprite
{
    float4 centerAndRadiiPx;    // xy = centerPx, z = majorRadiusPx, w = minorRadiusPx
    float4 axisDepthAlpha;      // xy = axisDir2D, z = linearViewZ, w = opacity
    float4 hdrColorMode;        // xyz = litSrgbReadyLinear, w = blendMode (0=alpha, 1=additive)
};

[[vk::binding(3, 0)]]
StructuredBuffer<GpuVfxPoolUniforms> gVfxPoolUni;

[[vk::binding(4, 0)]]
StructuredBuffer<GpuVfxEmitterCmd> gVfxEmitters;

[[vk::binding(5, 0)]]
RWStructuredBuffer<GpuPersistentVfxParticle> gVfxPool;

[[vk::binding(6, 0)]]
RWStructuredBuffer<GpuProjectedVfxSprite> gVfxSprites;

[[vk::binding(7, 0)]]
RWStructuredBuffer<uint> gVfxTileBins;

[[vk::binding(8, 0)]]
RWStructuredBuffer<uint> gVfxCounters;

[[vk::binding(9, 0)]]
StructuredBuffer<uint> gVfxModernDepthBits;

[[vk::binding(10, 0)]]
StructuredBuffer<float> gVfxModernHiZMip1;

[[vk::binding(11, 0)]]
StructuredBuffer<float4> gVfxPrimaryGbuffer;

[[vk::binding(12, 0)]]
StructuredBuffer<float4> gVfxSharcCache;

[[vk::binding(13, 0)]]
RWStructuredBuffer<uint> gVfxFinalRgba;

uint vfxPcgHash(uint v)
{
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float vfxRand01(inout uint seed)
{
    seed = vfxPcgHash(seed);
    return float(seed & 0x00FFFFFFu) * (1.0 / 16777216.0);
}

uint vfxHashCascadedSharcCell(float3 worldPos, float3 normal, float3 camEye)
{
    float camDist = length(worldPos - camEye);
    uint cascade = uint(clamp(floor(log2(max(1.0, camDist * 0.35))), 0.0, 4.0));
    float cellSize = 0.16 * exp2(float(cascade));
    int3 qPos = int3(floor(worldPos / cellSize));
    uint nOct = (normal.x >= 0.0 ? 1u : 0u) | (normal.y >= 0.0 ? 2u : 0u) | (normal.z >= 0.0 ? 4u : 0u);
    uint h = uint(qPos.x * 73856093) ^ uint(qPos.y * 19349663) ^ uint(qPos.z * 83492791)
        ^ (nOct * 2654435761u) ^ (cascade * 374761393u);
    return vfxPcgHash(h) & (VFX_SHARC_CACHE_SIZE - 1u);
}

float3 sampleSharcBounceForVfx(float3 worldPos, float3 camEye)
{
    uint tagKey = (vfxPcgHash(
        asuint(floor(worldPos.x * 0.5)) * 73856093u
        ^ asuint(floor(worldPos.y * 0.5)) * 19349663u
        ^ asuint(floor(worldPos.z * 0.5)) * 83492791u) & 0x7FFu) + 2u;
    float3 nUp = float3(0.0, 1.0, 0.0);
    float4 c0 = gVfxSharcCache[vfxHashCascadedSharcCell(worldPos, nUp, camEye)];
    if (abs(c0.w - float(tagKey)) < 0.25)
    {
        return min(c0.xyz, float3(2.5, 2.5, 2.5));
    }
    float3 toCam = normalize(camEye - worldPos + float3(0.0, 1e-4, 0.0));
    float4 c1 = gVfxSharcCache[vfxHashCascadedSharcCell(worldPos, toCam, camEye)];
    if (abs(c1.w - float(tagKey)) < 0.25)
    {
        return min(c1.xyz, float3(2.5, 2.5, 2.5));
    }
    return float3(0.0, 0.0, 0.0);
}

bool sampleSceneDepthAndNormal(
    GpuVfxPoolUniforms u,
    uint depthPxX,
    uint depthPxY,
    out float outLinearViewZ,
    out float3 outWorldNormal)
{
    uint dw = max(1u, u.viewportAndCounts.z);
    uint dh = max(1u, u.viewportAndCounts.w);
    uint cx = min(depthPxX, dw - 1u);
    uint cy = min(depthPxY, dh - 1u);
    uint pxIdx = cy * dw + cx;
    bool isPrimaryRenderer = (u.poolConfig.z & 1u) != 0u;

    if (isPrimaryRenderer)
    {
        float4 radDepth = gVfxPrimaryGbuffer[pxIdx * 3u + 0u];
        float4 normRough = gVfxPrimaryGbuffer[pxIdx * 3u + 1u];
        float4 worldHit = gVfxPrimaryGbuffer[pxIdx * 3u + 2u];
        if ((asuint(worldHit.w) >> 28u) < 2u || radDepth.w <= 0.001)
        {
            outLinearViewZ = 1.0e9;
            outWorldNormal = float3(0.0, 1.0, 0.0);
            return false;
        }
        float2 ndc = float2(
            ((float(cx) + 0.5) / float(dw)) * 2.0 - 1.0,
            1.0 - ((float(cy) + 0.5) / float(dh)) * 2.0);
        float fovTan = max(u.camEyeFov.w, 1e-3);
        float aspect = max(u.camForwardAspect.w, 1e-3);
        float3 rayDir = normalize(
            u.camForwardAspect.xyz
            + u.camRightDt.xyz * (ndc.x * fovTan * aspect)
            + u.camUpTime.xyz * (ndc.y * fovTan));
        outLinearViewZ = max(VFX_NEAR_Z, radDepth.w * max(0.05, dot(rayDir, u.camForwardAspect.xyz)));
        float3 n = normRough.xyz;
        outWorldNormal = (dot(n, n) > 1e-4) ? normalize(n) : float3(0.0, 1.0, 0.0);
        return true;
    }
    else
    {
        uint db = gVfxModernDepthBits[pxIdx];
        if (db == 0u)
        {
            // Conservative fallback to half-res `Hi-Z` mip1 if exact pixel missed a thin edge
            uint hx = min(cx >> 1u, max(1u, dw >> 1u) - 1u);
            uint hy = min(cy >> 1u, max(1u, dh >> 1u) - 1u);
            float hizNormInvZ = gVfxModernHiZMip1[hy * max(1u, dw >> 1u) + hx];
            if (hizNormInvZ <= 1e-6)
            {
                outLinearViewZ = 1.0e9;
                outWorldNormal = float3(0.0, 1.0, 0.0);
                return false;
            }
            outLinearViewZ = VFX_NEAR_Z / hizNormInvZ;
            outWorldNormal = float3(0.0, 1.0, 0.0);
            return true;
        }
        outLinearViewZ = 1.0 / max(asfloat(db), 1e-6);
        outWorldNormal = float3(0.0, 1.0, 0.0);
        return true;
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void csClearGpuVfxBins(uint3 dtid : SV_DispatchThreadID)
{
    GpuVfxPoolUniforms u = gVfxPoolUni[0];
    uint tilesX = (u.viewportAndCounts.x + VFX_TILE_PX - 1u) / VFX_TILE_PX;
    uint tilesY = (u.viewportAndCounts.y + VFX_TILE_PX - 1u) / VFX_TILE_PX;
    uint numTiles = tilesX * tilesY;
    uint idx = dtid.x;
    if (idx < 8u)
    {
        gVfxCounters[idx] = 0u;
    }
    if (idx < numTiles)
    {
        gVfxTileBins[idx] = 0u;
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csStepAndCollideGpuVfxPool(uint3 dtid : SV_DispatchThreadID)
{
    GpuVfxPoolUniforms u = gVfxPoolUni[0];
    uint slotIdx = dtid.x;
    uint activeLimit = min(u.poolConfig.x, VFX_POOL_MAX);
    if (slotIdx >= activeLimit)
    {
        return;
    }

    uint emitterCount = min(u.poolConfig.y, 64u);
    bool resetPool = (u.poolConfig.z & 16u) != 0u;
    GpuPersistentVfxParticle p;
    if (resetPool)
    {
        p.position = float3(0.0, 0.0, 0.0);
        p.ageSec = 0.0;
        p.velocity = float3(0.0, 0.0, 0.0);
        p.lifetimeSec = 0.0;
        p.emitterIdx = 0u;
        p.seedBits = 0u;
        p.startSize = 0.05;
        p.endSize = 0.01;
    }
    else
    {
        p = gVfxPool[slotIdx];
    }

    // Check if any emitter's ring slice claims `slotIdx` for a new spawn this frame (`O(emitters)`):
    [loop]
    for (uint ei = 0u; ei < emitterCount; ++ei)
    {
        GpuVfxEmitterCmd em = gVfxEmitters[ei];
        uint first = em.poolRange.x;
        uint cap = max(1u, em.poolRange.y);
        uint spawnCnt = em.poolRange.w;
        if (spawnCnt > 0u && slotIdx >= first && slotIdx < first + cap)
        {
            uint localIdx = slotIdx - first;
            uint cursor = em.poolRange.z % cap;
            uint rel = (localIdx + cap - cursor) % cap;
            if (rel < spawnCnt)
            {
                uint rng = vfxPcgHash(
                    em.stretchSeedBlend.y
                    ^ (slotIdx * 747796405u)
                    ^ (u.poolConfig.w * 2891336453u));
                float3 upDir = em.dirSpeedMin.xyz;
                float dirLenSq = dot(upDir, upDir);
                upDir = (dirLenSq > 1e-6) ? (upDir * rsqrt(dirLenSq)) : float3(0.0, 1.0, 0.0);
                float3 refAxis = (abs(upDir.y) < 0.98) ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
                float3 tang = normalize(cross(upDir, refAxis));
                float3 bitang = cross(upDir, tang);

                float r1 = vfxRand01(rng) * 2.0 - 1.0;
                float r2 = vfxRand01(rng) * 2.0 - 1.0;
                float rs = vfxRand01(rng);
                float jitterAge = vfxRand01(rng) * min(u.camRightDt.w, 0.016);
                float3 launchDir = normalize(
                    upDir
                    + tang * (r1 * em.originSpread.w)
                    + bitang * (r2 * em.originSpread.w));
                float spd = lerp(em.dirSpeedMin.w, em.gravitySpeedMax.w, rs);

                p.position = em.originSpread.xyz + launchDir * (spd * jitterAge * 0.25);
                p.ageSec = 0.0;
                p.velocity = launchDir * spd;
                p.lifetimeSec = max(0.05, em.lifeSizeFloor.x);
                p.emitterIdx = ei;
                p.seedBits = rng;
                p.startSize = max(0.004, em.lifeSizeFloor.y);
                p.endSize = max(0.002, em.lifeSizeFloor.z);

                uint prevSpawned = 0u;
                InterlockedAdd(gVfxCounters[3], 1u, prevSpawned);
                break;
            }
        }
    }

    if (p.lifetimeSec <= 0.0 || p.ageSec >= p.lifetimeSec)
    {
        if (resetPool)
        {
            gVfxPool[slotIdx] = p;
        }
        return;
    }

    uint safeEi = min(p.emitterIdx, max(1u, emitterCount) - 1u);
    GpuVfxEmitterCmd em = (emitterCount > 0u) ? gVfxEmitters[safeEi] : (GpuVfxEmitterCmd)0;
    float dt = clamp(u.camRightDt.w, 0.0, 0.1);
    if (dt > 0.0)
    {
        p.ageSec += dt;
        if (p.ageSec >= p.lifetimeSec)
        {
            p.lifetimeSec = 0.0;
            gVfxPool[slotIdx] = p;
            return;
        }

        float3 curl = evalCurlNoise(p.position, max(0.01, em.physicsParams.z)) * em.physicsParams.y;
        float dragMul = max(0.0, 1.0 - max(0.0, em.physicsParams.x) * dt);
        p.velocity = (p.velocity + (em.gravitySpeedMax.xyz + curl) * dt) * dragMul;
        p.position += p.velocity * dt;

        float rest = clamp(em.physicsParams.w, 0.0, 1.0);
        float floorY = em.lifeSizeFloor.w;
        if (floorY > -1.0e8 && p.position.y < floorY)
        {
            p.position.y = floorY;
            if (p.velocity.y < 0.0)
            {
                p.velocity.y = -p.velocity.y * rest;
                p.velocity.xz *= 0.88;
            }
        }

        // Screen-space `Hi-Z` / `Depth` (`Modern`) & `G-Buffer` (`renderer`) 3D scene depth collision!
        bool hasSceneDepth = (u.poolConfig.z & 2u) != 0u;
        bool wantDepthColl = (em.stretchSeedBlend.w & 1u) != 0u;
        if (hasSceneDepth && wantDepthColl)
        {
            float3 rel = p.position - u.camEyeFov.xyz;
            float cx = dot(rel, u.camRightDt.xyz);
            float cy = dot(rel, u.camUpTime.xyz);
            float cz = dot(rel, u.camForwardAspect.xyz);
            float fovTan = max(u.camEyeFov.w, 1e-3);
            float aspect = max(u.camForwardAspect.w, 1e-3);
            if (cz > VFX_NEAR_Z)
            {
                float ndcX = cx / (cz * fovTan * aspect);
                float ndcY = cy / (cz * fovTan);
                if (abs(ndcX) < 0.995 && abs(ndcY) < 0.995)
                {
                    uint dpx = uint((ndcX * 0.5 + 0.5) * float(u.viewportAndCounts.z));
                    uint dpy = uint((0.5 - ndcY * 0.5) * float(u.viewportAndCounts.w));
                    float sceneZ = 1.0e9;
                    float3 sceneNrm = float3(0.0, 1.0, 0.0);
                    if (sampleSceneDepthAndNormal(u, dpx, dpy, sceneZ, sceneNrm))
                    {
                        float thickness = max(0.35, length(p.velocity) * dt * 2.5 + p.startSize * 2.0);
                        if (cz >= sceneZ - p.startSize * 0.5 && cz <= sceneZ + thickness)
                        {
                            float vn = dot(p.velocity, sceneNrm);
                            if (vn < 0.05)
                            {
                                p.velocity = (p.velocity - (1.0 + rest) * min(0.0, vn) * sceneNrm) * 0.90;
                                float pushZ = (sceneZ - p.startSize * 0.65) - cz;
                                p.position += u.camForwardAspect.xyz * min(0.0, pushZ) + sceneNrm * (p.startSize * 0.35);
                                uint prevColl = 0u;
                                InterlockedAdd(gVfxCounters[1], 1u, prevColl);
                            }
                        }
                    }
                }
            }
        }
    }

    gVfxPool[slotIdx] = p;
    uint prevAlive = 0u;
    InterlockedAdd(gVfxCounters[0], 1u, prevAlive);

    // Camera-space projection, GI + sun/sky lighting, and `16x16` screen-tile binning:
    float3 relCam = p.position - u.camEyeFov.xyz;
    float camZ = dot(relCam, u.camForwardAspect.xyz);
    if (camZ <= VFX_NEAR_Z)
    {
        return;
    }
    float camX = dot(relCam, u.camRightDt.xyz);
    float camY = dot(relCam, u.camUpTime.xyz);
    float fovTan = max(u.camEyeFov.w, 1e-3);
    float aspect = max(u.camForwardAspect.w, 1e-3);
    float outW = float(u.viewportAndCounts.x);
    float outH = float(u.viewportAndCounts.y);

    float invZ = 1.0 / camZ;
    float2 centerPx = float2(
        (camX * invZ / (fovTan * aspect) * 0.5 + 0.5) * outW,
        (0.5 - camY * invZ / fovTan * 0.5) * outH);

    float lifeT = clamp(p.ageSec / max(p.lifetimeSec, 1e-3), 0.0, 1.0);
    float worldRadius = max(0.002, lerp(p.startSize, p.endSize, lifeT) * 0.5);
    float pxPerMetre = (0.5 * outH) / (camZ * fovTan);
    float minorRadPx = clamp(worldRadius * pxPerMetre, 0.85, 96.0);
    float majorRadPx = minorRadPx;
    float2 axisDir2D = float2(1.0, 0.0);

    float stretchScale = asfloat(em.stretchSeedBlend.x);
    float speed = length(p.velocity);
    if (stretchScale > 1e-4 && speed > 0.05)
    {
        float2 velCam2D = float2(
            dot(p.velocity, u.camRightDt.xyz) / max(aspect, 1e-3),
            -dot(p.velocity, u.camUpTime.xyz));
        float v2Len = length(velCam2D);
        if (v2Len > 1e-3)
        {
            axisDir2D = velCam2D / v2Len;
            float worldStretch = worldRadius + speed * stretchScale * 0.5;
            majorRadPx = clamp(worldStretch * pxPerMetre, minorRadPx, 128.0);
        }
    }

    if (centerPx.x + majorRadPx < 0.0 || centerPx.x - majorRadPx >= outW
        || centerPx.y + majorRadPx < 0.0 || centerPx.y - majorRadPx >= outH)
    {
        return;
    }

    // Evaluate scene lighting: Sun + Hemisphere Sky + `65,536`-slot Cascaded `SHARC` GI bounce!
    float3 baseTint = (emitterCount > 0u) ? em.tintRgba.xyz : float3(1.0, 0.75, 0.35);
    float baseOpacity = (emitterCount > 0u) ? em.tintRgba.w : 0.85;
    uint blendMode = (emitterCount > 0u) ? em.stretchSeedBlend.z : 1u;

    float3 skyIrr = float3(0.24, 0.32, 0.48) * max(0.15, u.sunColorSkyInt.w);
    float sunWrap = 0.45 + 0.55 * max(0.0, u.sunDirLux.y);
    float3 directSun = u.sunColorSkyInt.xyz * (u.sunDirLux.w * 0.32 * sunWrap);
    float3 sharcGi = ((u.poolConfig.z & 4u) != 0u)
        ? sampleSharcBounceForVfx(p.position, u.camEyeFov.xyz)
        : float3(0.0, 0.0, 0.0);

    float3 litLinear = (blendMode != 0u)
        ? (baseTint * (0.85 + 0.35 * (1.0 - lifeT)) + baseTint * (sharcGi * 0.5))
        : (baseTint * (skyIrr + directSun + sharcGi));
    // Smooth filmic shoulder into `[0, 1]` linear display range for compositing
    float3 mappedLinear = litLinear / (float3(1.0, 1.0, 1.0) + litLinear * 0.65);
    float fadeEnv = smoothstep(0.0, 0.08, lifeT) * (1.0 - lifeT * lifeT);
    float finalAlpha = clamp(baseOpacity * fadeEnv, 0.0, 1.0);
    if (finalAlpha <= 0.004)
    {
        return;
    }

    uint spriteIdx = 0u;
    InterlockedAdd(gVfxCounters[2], 1u, spriteIdx);
    if (spriteIdx >= VFX_POOL_MAX)
    {
        return;
    }

    GpuProjectedVfxSprite sp;
    sp.centerAndRadiiPx = float4(centerPx, majorRadPx, minorRadPx);
    sp.axisDepthAlpha = float4(axisDir2D, camZ, finalAlpha);
    sp.hdrColorMode = float4(mappedLinear, float(blendMode));
    gVfxSprites[spriteIdx] = sp;

    uint tilesX = (u.viewportAndCounts.x + VFX_TILE_PX - 1u) / VFX_TILE_PX;
    uint tilesY = (u.viewportAndCounts.y + VFX_TILE_PX - 1u) / VFX_TILE_PX;
    uint numTiles = tilesX * tilesY;

    uint tMinX = uint(clamp(floor(centerPx.x - majorRadPx), 0.0, outW - 1.0)) / VFX_TILE_PX;
    uint tMaxX = uint(clamp(ceil(centerPx.x + majorRadPx), 0.0, outW - 1.0)) / VFX_TILE_PX;
    uint tMinY = uint(clamp(floor(centerPx.y - majorRadPx), 0.0, outH - 1.0)) / VFX_TILE_PX;
    uint tMaxY = uint(clamp(ceil(centerPx.y + majorRadPx), 0.0, outH - 1.0)) / VFX_TILE_PX;

    [loop]
    for (uint ty = tMinY; ty <= min(tMaxY, tilesY - 1u); ++ty)
    {
        [loop]
        for (uint tx = tMinX; tx <= min(tMaxX, tilesX - 1u); ++tx)
        {
            uint tileIdx = ty * tilesX + tx;
            uint binSlot = 0u;
            InterlockedAdd(gVfxTileBins[tileIdx], 1u, binSlot);
            if (binSlot < VFX_MAX_PER_TILE)
            {
                gVfxTileBins[numTiles + tileIdx * VFX_MAX_PER_TILE + binSlot] = spriteIdx;
            }
        }
    }
}

groupshared GpuProjectedVfxSprite sTileVfxSprites[VFX_MAX_PER_TILE];

[shader("compute")]
[numthreads(16, 16, 1)]
void csCompositeGpuVfxTiled(
    uint3 dtid : SV_DispatchThreadID,
    uint3 groupId : SV_GroupID,
    uint groupIndex : SV_GroupIndex)
{
    GpuVfxPoolUniforms u = gVfxPoolUni[0];
    uint outW = u.viewportAndCounts.x;
    uint outH = u.viewportAndCounts.y;
    uint tilesX = (outW + VFX_TILE_PX - 1u) / VFX_TILE_PX;
    uint tilesY = (outH + VFX_TILE_PX - 1u) / VFX_TILE_PX;
    uint numTiles = tilesX * tilesY;
    uint tileIdx = groupId.y * tilesX + groupId.x;

    // Early-exit on empty tiles before touching `gVfxFinalRgba` or scene depth!
    uint rawCount = (tileIdx < numTiles) ? gVfxTileBins[tileIdx] : 0u;
    if (rawCount == 0u)
    {
        return;
    }

    uint count = min(rawCount, VFX_MAX_PER_TILE);
    if (groupIndex < count)
    {
        uint spIdx = gVfxTileBins[numTiles + tileIdx * VFX_MAX_PER_TILE + groupIndex];
        sTileVfxSprites[groupIndex] = gVfxSprites[spIdx];
    }
    GroupMemoryBarrierWithGroupSync();

    if (dtid.x >= outW || dtid.y >= outH)
    {
        return;
    }

    uint pxIdx = dtid.y * outW + dtid.x;
    float sceneZ = 1.0e9;
    if ((u.poolConfig.z & 2u) != 0u)
    {
        uint dpx = (dtid.x * max(1u, u.viewportAndCounts.z)) / max(1u, outW);
        uint dpy = (dtid.y * max(1u, u.viewportAndCounts.w)) / max(1u, outH);
        float3 dummyN;
        sampleSceneDepthAndNormal(u, dpx, dpy, sceneZ, dummyN);
    }

    uint packedDst = gVfxFinalRgba[pxIdx];
    bool swapBgra = (u.poolConfig.z & 8u) != 0u;
    float3 dstSrgb = swapBgra
        ? float3(
            float((packedDst >> 16u) & 0xFFu),
            float((packedDst >> 8u) & 0xFFu),
            float(packedDst & 0xFFu)) * (1.0 / 255.0)
        : float3(
            float(packedDst & 0xFFu),
            float((packedDst >> 8u) & 0xFFu),
            float((packedDst >> 16u) & 0xFFu)) * (1.0 / 255.0);
    float3 accumLinear = dstSrgb * dstSrgb;
    float2 pxCenter = float2(float(dtid.x) + 0.5, float(dtid.y) + 0.5);
    bool anyContrib = false;

    [loop]
    for (uint i = 0u; i < count; ++i)
    {
        GpuProjectedVfxSprite sp = sTileVfxSprites[i];
        if (sp.axisDepthAlpha.z >= sceneZ + 0.04)
        {
            continue;
        }
        float2 rel = pxCenter - sp.centerAndRadiiPx.xy;
        float2 ax = sp.axisDepthAlpha.xy;
        float2 perp = float2(-ax.y, ax.x);
        float uMajor = dot(rel, ax) / max(sp.centerAndRadiiPx.z, 0.5);
        float vMinor = dot(rel, perp) / max(sp.centerAndRadiiPx.w, 0.5);
        float r2 = uMajor * uMajor + vMinor * vMinor;
        if (r2 >= 1.0)
        {
            continue;
        }

        float radialFalloff = (1.0 - r2) * (1.0 - r2);
        float softDepthFade = clamp((sceneZ - sp.axisDepthAlpha.z + 0.04) / 0.18, 0.0, 1.0);
        float w = sp.axisDepthAlpha.w * radialFalloff * softDepthFade;
        if (w <= 0.002)
        {
            continue;
        }
        anyContrib = true;
        if (sp.hdrColorMode.w > 0.5)
        {
            accumLinear = min(accumLinear + sp.hdrColorMode.xyz * w, float3(1.0, 1.0, 1.0));
        }
        else
        {
            accumLinear = lerp(accumLinear, sp.hdrColorMode.xyz, w);
        }
    }

    if (anyContrib)
    {
        float3 outSrgb = sqrt(clamp(accumLinear, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0)));
        uint r8 = uint(round(outSrgb.x * 255.0)) & 0xFFu;
        uint g8 = uint(round(outSrgb.y * 255.0)) & 0xFFu;
        uint b8 = uint(round(outSrgb.z * 255.0)) & 0xFFu;
        gVfxFinalRgba[pxIdx] = swapBgra
            ? (b8 | (g8 << 8u) | (r8 << 16u) | 0xFF000000u)
            : (r8 | (g8 << 8u) | (b8 << 16u) | 0xFF000000u);
    }
}
