// Monorok Engine v14.0 — Single-`TLAS` Unified Wave-Physics Field (`SPEC.md REN-H10, AUD-011`)
// Evaluates Photometric Gameplay Luminance (Direct Sun + Sky Hemisphere + 1-Bounce GI Lux),
// Multi-Bounce RT-Core Acoustic Impulse Responses (Eyring `RT60`, Direct LoS, Early Reflection Dir),
// and Active Radar/Lidar Cone Returns against the unified `VK_KHR_acceleration_structure` `gSceneTlas`!

struct GpuWaveProbeQuery
{
    float4 originAndMode;       // xyz = origin, w = asfloat(modeFlags)
    float4 dirAndAperture;      // xyz = forward/toEmitter, w = emitterDist
    float4 sunDirAndLux;        // xyz = toSun, w = sunLux
    float4 skyAndAbsorption;    // x = skyLux, y = wallAbsorption, z = wallAlbedo, w = maxRangeM
};

struct GpuRtPackedVertex
{
    float4 posUvX;
    float4 normUvY;
};

struct GpuRtInstanceMeta
{
    float4 normalRow0;
    float4 normalRow1;
    float4 normalRow2;
    uint firstTriangle;
    uint materialIndex;
    uint selectionId;
    uint pad0;
};

[[vk::binding(0, 0)]] RaytracingAccelerationStructure gSceneTlas;
[[vk::binding(1, 0)]] StructuredBuffer<GpuWaveProbeQuery> gWaveQueries;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> gWaveResultWords;
[[vk::binding(3, 0)]] StructuredBuffer<GpuRtPackedVertex> gVertices;
[[vk::binding(4, 0)]] StructuredBuffer<uint4> gTriangles;
[[vk::binding(5, 0)]] StructuredBuffer<GpuRtInstanceMeta> gInstances;

bool traceClosestWaveHit(
    float3 origin,
    float3 dir,
    float maxDist,
    out float outHitT,
    out float3 outWorldNormal
)
{
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = dir;
    ray.TMin = 0.005;
    ray.TMax = max(maxDist, 0.02);

    RayQuery<RAY_FLAG_FORCE_OPAQUE> rq;
    rq.TraceRayInline(gSceneTlas, RAY_FLAG_FORCE_OPAQUE, 0xFF, ray);
    while (rq.Proceed())
    {
    }

    if (rq.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
    {
        outHitT = rq.CommittedRayT();
        uint instId = rq.CommittedInstanceID();
        uint primIdx = rq.CommittedPrimitiveIndex();
        GpuRtInstanceMeta meta = gInstances[instId];
        uint4 tri = gTriangles[meta.firstTriangle + primIdx];
        float3 p0 = gVertices[tri.x].posUvX.xyz;
        float3 p1 = gVertices[tri.y].posUvX.xyz;
        float3 p2 = gVertices[tri.z].posUvX.xyz;
        float3 localN = cross(p1 - p0, p2 - p0);
        float3 worldN = normalize(float3(
            dot(meta.normalRow0.xyz, localN),
            dot(meta.normalRow1.xyz, localN),
            dot(meta.normalRow2.xyz, localN)
        ));
        if (dot(worldN, dir) > 0.0)
        {
            worldN = -worldN;
        }
        outWorldNormal = worldN;
        return true;
    }
    outHitT = maxDist;
    outWorldNormal = -dir;
    return false;
}

bool traceShadowVisibilityOnly(float3 origin, float3 dir, float maxDist)
{
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = dir;
    ray.TMin = 0.005;
    ray.TMax = max(maxDist, 0.02);

    RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> rq;
    rq.TraceRayInline(
        gSceneTlas,
        RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH,
        0xFF,
        ray
    );
    while (rq.Proceed())
    {
    }
    return rq.CommittedStatus() == COMMITTED_NOTHING;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csEvaluateWaveFieldProbes(uint3 tid : SV_DispatchThreadID)
{
    uint probeCount = 0u;
    uint probeStride = 0u;
    gWaveQueries.GetDimensions(probeCount, probeStride);
    uint pid = tid.x;
    if (pid >= probeCount)
    {
        return;
    }

    GpuWaveProbeQuery q = gWaveQueries[pid];
    float3 origin = q.originAndMode.xyz;
    float3 fwd = normalize(length(q.dirAndAperture.xyz) > 1e-4 ? q.dirAndAperture.xyz : float3(0.0, 0.0, -1.0));
    float emitterDist = max(q.dirAndAperture.w, 0.05);
    float3 toSun = normalize(length(q.sunDirAndLux.xyz) > 1e-4 ? q.sunDirAndLux.xyz : float3(0.0, 1.0, 0.0));
    float sunLux = max(q.sunDirAndLux.w, 0.0);
    float skyLux = max(q.skyAndAbsorption.x, 0.0);
    float wallAbs = clamp(q.skyAndAbsorption.y, 0.02, 0.98);
    float wallRefl = 1.0 - wallAbs;
    float wallAlbedo = clamp(q.skyAndAbsorption.z, 0.02, 0.95);
    float maxRange = max(q.skyAndAbsorption.w, 1.0);

    // 1. Direct sun visibility & illuminance:
    float sunVis = 0.0;
    if (toSun.y > 0.0 && sunLux > 0.0)
    {
        sunVis = traceShadowVisibilityOnly(origin + toSun * 0.03, toSun, maxRange) ? 1.0 : 0.0;
    }
    float directLux = sunLux * sunVis * max(toSun.y, 0.15);

    // 2. Direct acoustic emitter LoS & active radar bore-sight return:
    float directEmitterVis = traceShadowVisibilityOnly(origin + fwd * 0.03, fwd, max(emitterDist - 0.05, 0.05))
        ? 1.0
        : 0.0;
    float radarNearest = maxRange;
    float boreT = maxRange;
    float3 boreN = float3(0.0, 1.0, 0.0);
    if (traceClosestWaveHit(origin + fwd * 0.03, fwd, maxRange, boreT, boreN))
    {
        radarNearest = boreT;
    }

    // 3. 32-ray Fibonacci sphere 3-bounce wave packet integration on hardware RT Cores:
    const uint RAY_COUNT = 32u;
    const float GOLDEN_ANGLE = 2.3999631;
    const float INV_PI = 0.318309886;

    float skyEscapeUpper = 0.0;
    float upperCount = 0.0;
    float indirectLux = 0.0;
    float3 domLight = toSun * directLux;

    float pathLenSum = 0.0;
    uint enclosedHits = 0u;
    uint totalSegments = 0u;
    float earlyReflEnergy = 0.0;
    float3 reflDirAcc = float3(0.0, 0.0, 0.0);

    for (uint i = 0u; i < RAY_COUNT; ++i)
    {
        float z = 1.0 - 2.0 * ((float(i) + 0.5) / float(RAY_COUNT));
        float r = sqrt(max(1.0 - z * z, 0.0));
        float phi = float(i) * GOLDEN_ANGLE;
        float3 dir0 = float3(r * cos(phi), z, r * sin(phi));

        if (dot(dir0, fwd) > 0.86)
        {
            float coneT = maxRange;
            float3 coneN = float3(0.0, 1.0, 0.0);
            if (traceClosestWaveHit(origin + dir0 * 0.03, dir0, maxRange, coneT, coneN))
            {
                radarNearest = min(radarNearest, coneT);
            }
        }

        if (dir0.y > 0.05)
        {
            upperCount += 1.0;
        }

        float3 rayO = origin + dir0 * 0.03;
        float3 rayD = dir0;
        float waveEnergy = 1.0;

        for (uint bounce = 0u; bounce < 3u; ++bounce)
        {
            totalSegments += 1u;
            float hitT = maxRange;
            float3 hitN = float3(0.0, 1.0, 0.0);
            if (traceClosestWaveHit(rayO, rayD, maxRange, hitT, hitN))
            {
                enclosedHits += 1u;
                pathLenSum += hitT;
                waveEnergy *= wallRefl;

                if (bounce == 0u)
                {
                    earlyReflEnergy += waveEnergy / (1.0 + hitT * 0.12);
                    reflDirAcc += dir0 * (waveEnergy / (1.0 + hitT * 0.25));

                    float ndotl = max(dot(hitN, toSun), 0.0);
                    float3 hitPos = rayO + rayD * hitT;
                    if (ndotl > 0.0 && sunLux > 0.0 && traceShadowVisibilityOnly(hitPos + hitN * 0.04, toSun, maxRange))
                    {
                        float bounceContrib = sunLux * ndotl * wallAlbedo * INV_PI / (1.0 + hitT * hitT * 0.08);
                        indirectLux += bounceContrib / (float(RAY_COUNT) * 0.5);
                        domLight += dir0 * bounceContrib;
                    }
                }

                float3 hitPos = rayO + rayD * hitT;
                rayD = normalize(reflect(rayD, hitN));
                rayO = hitPos + hitN * 0.04;
            }
            else
            {
                if (bounce == 0u && dir0.y > 0.05)
                {
                    skyEscapeUpper += 1.0;
                    float skyContrib = skyLux * (0.35 + 0.65 * dir0.y) / max(upperCount, 1.0);
                    domLight += dir0 * skyContrib;
                }
                break;
            }
        }
    }

    float skyOpenness = (upperCount > 0.0) ? clamp(skyEscapeUpper / upperCount, 0.0, 1.0) : 0.0;
    float totalLux = directLux + skyLux * skyOpenness + indirectLux;
    float stealthExposure = clamp(log10(totalLux + 1.0) / 4.0, 0.0, 1.0);
    float3 domDir = (length(domLight) > 1e-5) ? normalize(domLight) : float3(0.0, 1.0, 0.0);

    float enclosure = clamp(float(enclosedHits) / float(max(totalSegments, 1u)), 0.0, 1.0);
    float meanFreePath = (enclosedHits > 0u) ? clamp(pathLenSum / float(enclosedHits), 0.25, maxRange) : maxRange;
    float effRefl = clamp(wallRefl * enclosure, 0.02, 0.96);
    float rt60Sec = (enclosure > 0.08)
        ? clamp((0.161 * meanFreePath) / max(-log(effRefl), 0.04) * enclosure, 0.08, 6.5)
        : 0.08;
    float earlyRatio = clamp(earlyReflEnergy / float(RAY_COUNT), 0.0, 1.0);
    float3 domRefl = (length(reflDirAcc) > 1e-5) ? normalize(reflDirAcc) : float3(0.0, 0.0, 0.0);

    uint baseOut = pid * 16u;
    gWaveResultWords[baseOut + 0u] = asuint(totalLux);
    gWaveResultWords[baseOut + 1u] = asuint(sunVis);
    gWaveResultWords[baseOut + 2u] = asuint(skyOpenness);
    gWaveResultWords[baseOut + 3u] = asuint(stealthExposure);

    gWaveResultWords[baseOut + 4u] = asuint(domDir.x);
    gWaveResultWords[baseOut + 5u] = asuint(domDir.y);
    gWaveResultWords[baseOut + 6u] = asuint(domDir.z);
    gWaveResultWords[baseOut + 7u] = asuint(indirectLux);

    gWaveResultWords[baseOut + 8u] = asuint(directEmitterVis);
    gWaveResultWords[baseOut + 9u] = asuint(rt60Sec);
    gWaveResultWords[baseOut + 10u] = asuint(earlyRatio);
    gWaveResultWords[baseOut + 11u] = asuint(meanFreePath);

    gWaveResultWords[baseOut + 12u] = asuint(domRefl.x);
    gWaveResultWords[baseOut + 13u] = asuint(domRefl.y);
    gWaveResultWords[baseOut + 14u] = asuint(domRefl.z);
    gWaveResultWords[baseOut + 15u] = asuint(radarNearest);
}
