// Monorok Engine — Light-Space Caustic Photons, Contact-Hardening Soft Shadows,
// Deduplicated Punctual Light Evaluation, Secondary/Glass Ray Shading & Clustered Light Grid
// Included via `#include "modules/rt_lighting.slang"`.

#pragma once
#ifndef MONOROK_RT_LIGHTING_SLANG
#define MONOROK_RT_LIGHTING_SLANG

#include "modules/sky_atmosphere.slang"
#include "modules/material_eval.slang"

static const uint CLUSTER_GRID_X = 16u;
static const uint CLUSTER_GRID_Y = 9u;
static const uint CLUSTER_GRID_Z = 24u;
static const uint CLUSTER_STRIDE_UINTS = 32u; // [count_or_32_overflow, idx0..idx30]
static const float CLUSTER_Z_NEAR = 0.20;
static const float CLUSTER_Z_FAR = 250.0;

// Angular half-radius of the solar disk (`0.53°` diameter => `0.265°` = `0.004625 rad`).
static const float SUN_DISK_HALF_ANGLE_RAD = 0.00462512;

// IGN blue-noise uniform disk jitter around `axis` for contact-hardening soft shadows (denoised by SVGF).
float3 jitterConeDirection(float3 axis, float maxHalfAngleRad, float2 u2)
{
    if (maxHalfAngleRad <= 1e-5)
    {
        return axis;
    }
    float3 refUp = (abs(axis.y) < 0.96) ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    float3 t = safeNormalize3(cross(refUp, axis), float3(1.0, 0.0, 0.0));
    float3 b = cross(axis, t);
    float r = sqrt(clamp(u2.x, 0.0, 1.0)) * tan(min(maxHalfAngleRad, 0.35));
    float phi = 2.0 * PI * u2.y;
    return safeNormalize3(axis + (t * cos(phi) + b * sin(phi)) * r, axis);
}

uint lookupClusterLightBase(
    uint px,
    uint py,
    uint width,
    uint height,
    float3 hitPos,
    float3 camEye,
    float3 camFwdUnit
)
{
    uint sx = min(CLUSTER_GRID_X - 1u, (px * CLUSTER_GRID_X) / max(width, 1u));
    uint sy = min(CLUSTER_GRID_Y - 1u, (py * CLUSTER_GRID_Y) / max(height, 1u));
    float vz = dot(hitPos - camEye, camFwdUnit);
    uint sz = (vz <= CLUSTER_Z_NEAR)
        ? 0u
        : min(
            CLUSTER_GRID_Z - 1u,
            uint(floor((log(max(vz, CLUSTER_Z_NEAR) / CLUSTER_Z_NEAR) / log(CLUSTER_Z_FAR / CLUSTER_Z_NEAR)) * float(CLUSTER_GRID_Z)))
        );
    return ((sz * CLUSTER_GRID_Y + sy) * CLUSTER_GRID_X + sx) * CLUSTER_STRIDE_UINTS;
}

// ============================================================================
// Pass 0: Light-Space Snell Refractive & Specular Caustic Photon Splatting
// ============================================================================
[shader("compute")]
[numthreads(64, 1, 1)]
void csEmitCausticPhotons(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    uint photonIdx = dispatchThreadId.x;
    if (photonIdx >= 4096u)
    {
        return;
    }

    GpuFrameUniforms u = gUniforms[0];
    uint frameIdx = (u.countsAndFlags.z >> 16u) & 0xFFFFu;
    uint lightCount = u.countsAndFlags.z & 0x03FFu;
    uint stampCount = min((u.countsAndFlags.z >> 10u) & 0x3Fu, 32u);
    uint weatherMode = (u.countsAndFlags.w >> 6u) & 7u;
    uint seed = pcgHash(photonIdx ^ pcgHash(frameIdx * 1597334677u + 17u));

    int spectralBand = int(photonIdx % 3u);
    float cauchyShift = float(spectralBand - 1) * 0.045;
    float3 spectralTint = wavelengthBandTint(spectralBand);

    float3 rayOrigin;
    float3 rayDir;
    float3 photonPower;

    bool largeWorld = dot(u.cameraEyeFov.xyz, u.cameraEyeFov.xyz) > 144.0;
    float3 camFocus = u.cameraEyeFov.xyz + u.cameraForwardAspect.xyz * clamp(u.postParams1.x, 4.0, 48.0);

    if (lightCount > 0u && (photonIdx & 3u) == 3u)
    {
        GpuPunctualLight lt = gLights[0];
        rayOrigin = lt.posRange.xyz;
        float2 disk = float2(rand01(seed) * 2.0 - 1.0, rand01(seed) * 2.0 - 1.0);
        float3 targetPt = largeWorld
            ? (lt.posRange.xyz + float3(disk.x * 4.5, -1.5 + (rand01(seed) - 0.5) * 1.5, disk.y * 4.5))
            : float3(disk.x * 3.8, 0.9 + (rand01(seed) - 0.5) * 1.2, -2.2 + disk.y * 3.2);
        rayDir = safeNormalize3(targetPt - rayOrigin, float3(0.0, -1.0, 0.0));
        photonPower = lt.colorIntensity.xyz * (lt.colorIntensity.w * 0.018) * spectralTint;
    }
    else
    {
        float3 toSun = safeNormalize3(u.sunDirLux.xyz, float3(0.0, 1.0, 0.0));
        if (u.sunDirLux.w <= 0.01)
        {
            return;
        }
        uint gx = photonIdx & 63u;
        uint gy = (photonIdx >> 6u) & 63u;
        float u0 = (float(gx) + rand01(seed)) / 64.0;
        float v0 = (float(gy) + rand01(seed)) / 64.0;
        float3 targetPt = largeWorld
            ? float3(camFocus.x + (u0 * 2.0 - 1.0) * 14.0, 0.2, camFocus.z + (v0 * 2.0 - 1.0) * 14.0)
            : float3((u0 * 2.0 - 1.0) * 4.8, 0.6, -5.8 + v0 * 7.6);
        rayOrigin = targetPt + toSun * (largeWorld ? 36.0 : 22.0);
        rayDir = -toSun;
        photonPower = u.sunColorFogDensity.xyz * (u.sunDirLux.w * 0.032) * spectralTint;
    }

    RayDesc pRay;
    pRay.Origin = rayOrigin;
    pRay.Direction = rayDir;
    pRay.TMin = 0.05;
    pRay.TMax = largeWorld ? 64.0 : 40.0;
    RayQuery<RAY_FLAG_CULL_NON_OPAQUE> rq0;
    rq0.TraceRayInline(gSceneTlas, RAY_FLAG_CULL_NON_OPAQUE, 0x02u, pRay);
    while (rq0.Proceed()) {}
    if (rq0.CommittedStatus() != COMMITTED_TRIANGLE_HIT)
    {
        return;
    }

    uint inst0 = rq0.CommittedInstanceID();
    uint prim0 = rq0.CommittedPrimitiveIndex();
    float2 bary0 = rq0.CommittedTriangleBarycentrics();
    float3 hit0 = rayOrigin + rayDir * rq0.CommittedRayT();
    GpuMaterial mat0 = gMaterials[gInstances[inst0].materialIndex];
    float3 n0 = interpolateWorldNormal(inst0, prim0, bary0);
    if (dot(n0, -rayDir) < 0.0)
    {
        n0 = -n0;
    }
    float dummySnow = 0.0;
    float3 geomN0 = n0;
    evalPhysicsSurfaceCoupling(hit0, geomN0, weatherMode, stampCount, n0, dummySnow);

    float3 causticDir = float3(0.0, 0.0, 0.0);
    float3 causticOrigin = hit0;

    if (isDielectricGlass(mat0))
    {
        float irid;
        float thick;
        float disp;
        unpackMaterialOptics(mat0, irid, thick, disp);
        float ior = clamp(resolveMaterialIor(mat0) + cauchyShift * (0.25 + disp * 1.5), 1.02, 2.75);
        float3 refr1 = refract(rayDir, n0, 1.0 / ior);
        if (dot(refr1, refr1) < 1e-4)
        {
            return;
        }
        refr1 = normalize(refr1);

        RayDesc inRay;
        inRay.Origin = hit0 - n0 * 0.018;
        inRay.Direction = refr1;
        inRay.TMin = 0.015;
        inRay.TMax = 12.0;
        RayQuery<RAY_FLAG_CULL_NON_OPAQUE> rqIn;
        rqIn.TraceRayInline(gSceneTlas, RAY_FLAG_CULL_NON_OPAQUE, 0x02u, inRay);
        while (rqIn.Proceed()) {}
        if (rqIn.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
        {
            uint exInst = rqIn.CommittedInstanceID();
            GpuMaterial exMat = gMaterials[gInstances[exInst].materialIndex];
            if (!isDielectricGlass(exMat) && ior >= 1.38)
            {
                return;
            }
            float3 exPos = inRay.Origin + refr1 * rqIn.CommittedRayT();
            float3 nEx = interpolateWorldNormal(exInst, rqIn.CommittedPrimitiveIndex(), rqIn.CommittedTriangleBarycentrics());
            if (dot(nEx, refr1) < 0.0)
            {
                nEx = -nEx;
            }
            float3 candEx = refract(refr1, -nEx, ior);
            causticDir = (dot(candEx, candEx) < 1e-4) ? reflect(refr1, -nEx) : normalize(candEx);
            causticOrigin = exPos + causticDir * 0.025;
            photonPower *= lerp(float3(1.0, 1.0, 1.0), mat0.baseColor.xyz, 0.85);
        }
        else if (ior < 1.38)
        {
            causticDir = refr1;
            causticOrigin = hit0 + refr1 * 0.03;
        }
        else
        {
            return;
        }
    }
    else if (mat0.emissiveMetallic.w > 0.78 && mat0.roughUvCutoffCoat.x < 0.22)
    {
        causticDir = reflect(rayDir, n0);
        causticOrigin = hit0 + n0 * 0.025;
        photonPower *= mat0.baseColor.xyz * 0.72;
    }
    else
    {
        return;
    }

    RayDesc recvRay;
    recvRay.Origin = causticOrigin;
    recvRay.Direction = causticDir;
    recvRay.TMin = 0.02;
    recvRay.TMax = 24.0;
    RayQuery<RAY_FLAG_CULL_NON_OPAQUE> rqRecv;
    rqRecv.TraceRayInline(gSceneTlas, RAY_FLAG_CULL_NON_OPAQUE, 0x02u, recvRay);
    while (rqRecv.Proceed()) {}
    if (rqRecv.CommittedStatus() != COMMITTED_TRIANGLE_HIT)
    {
        return;
    }

    uint rInst = rqRecv.CommittedInstanceID();
    GpuMaterial rMat = gMaterials[gInstances[rInst].materialIndex];
    if (isDielectricGlass(rMat))
    {
        return;
    }

    float3 recvPos = causticOrigin + causticDir * rqRecv.CommittedRayT();
    int3 qCell = int3(floor(recvPos / 0.18));
    uint cellIdx = hashCausticCell(qCell) * 4u;

    uint rFix = uint(clamp(photonPower.x * 1024.0, 0.0, 65535.0));
    uint gFix = uint(clamp(photonPower.y * 1024.0, 0.0, 65535.0));
    uint bFix = uint(clamp(photonPower.z * 1024.0, 0.0, 65535.0));
    if ((rFix | gFix | bFix) != 0u)
    {
        InterlockedAdd(gCausticPhotons[cellIdx + 0u], rFix);
        InterlockedAdd(gCausticPhotons[cellIdx + 1u], gFix);
        InterlockedAdd(gCausticPhotons[cellIdx + 2u], bFix);
        InterlockedAdd(gCausticPhotons[cellIdx + 3u], 1u);
    }
}

float3 readSingleCausticCell(int3 qCell)
{
    uint baseIdx = hashCausticCell(qCell) * 4u;
    uint hitCount = gCausticPhotons[baseIdx + 3u];
    if (hitCount == 0u)
    {
        return float3(0.0, 0.0, 0.0);
    }
    float3 rawRgb = float3(
        float(gCausticPhotons[baseIdx + 0u]),
        float(gCausticPhotons[baseIdx + 1u]),
        float(gCausticPhotons[baseIdx + 2u])
    ) / 1024.0;
    float densityGate = (hitCount == 1u) ? 0.35 : 1.0;
    return min(rawRgb * (1.35 * densityGate), float3(12.0, 12.0, 12.0));
}

float3 queryCausticPhotonGrid(float3 worldPos)
{
    float3 scaled = worldPos / 0.18 - float3(0.5, 0.0, 0.5);
    int3 baseQ = int3(int(floor(scaled.x)), int(floor(worldPos.y / 0.18)), int(floor(scaled.z)));
    float fx = scaled.x - floor(scaled.x);
    float fz = scaled.z - floor(scaled.z);
    float3 c00 = readSingleCausticCell(baseQ);
    float3 c10 = readSingleCausticCell(baseQ + int3(1, 0, 0));
    float3 c01 = readSingleCausticCell(baseQ + int3(0, 0, 1));
    float3 c11 = readSingleCausticCell(baseQ + int3(1, 0, 1));
    return lerp(lerp(c00, c10, fx), lerp(c01, c11, fx), fz);
}

float3 traceShadowTransmittanceEx(
    float3 origin,
    float3 dir,
    float tMax,
    uint texW,
    uint tilePx,
    bool receiverIsFoliage
)
{
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = dir;
    ray.TMin = receiverIsFoliage ? 0.015 : 0.008;
    ray.TMax = max(0.02, tMax);
    bool causticsActive = (decodeSkyFlags(gUniforms[0].skyParams0.w) & SKY_FLAG_CAUSTICS) != 0u;
    float3 foliageTrans = float3(1.0, 1.0, 1.0);
    uint foliageHits = 0u;
    uint candChecks = 0u;
    float3 firstLeafTrans = receiverIsFoliage
        ? float3(0.48, 0.56, 0.36)
        : float3(0.10, 0.13, 0.07);
    float3 deeperLeafTrans = receiverIsFoliage
        ? float3(0.26, 0.32, 0.18)
        : float3(0.14, 0.18, 0.09);

    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> rqFast;
    rqFast.TraceRayInline(gSceneTlas, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH, 0x02u, ray);
    while (rqFast.Proceed())
    {
        if (rqFast.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE && candChecks < 12u)
        {
            candChecks += 1u;
            uint candInst = rqFast.CandidateInstanceID();
            if (evalAlphaCutoutPassesEx(
                    candInst,
                    rqFast.CandidatePrimitiveIndex(),
                    rqFast.CandidateTriangleBarycentrics(),
                    rqFast.CandidateObjectToWorld3x4(),
                    texW,
                    tilePx
                ))
            {
                GpuMaterial candMat = gMaterials[gInstances[candInst].materialIndex];
                if (isFoliageMaterial(candMat))
                {
                    foliageTrans *= (foliageHits == 0u) ? firstLeafTrans : deeperLeafTrans;
                    foliageHits += 1u;
                    if (foliageHits >= 3u)
                    {
                        rqFast.CommitNonOpaqueTriangleHit();
                    }
                }
                else
                {
                    rqFast.CommitNonOpaqueTriangleHit();
                }
            }
        }
    }
    if (rqFast.CommittedStatus() != COMMITTED_TRIANGLE_HIT)
    {
        return foliageTrans;
    }
    if (!causticsActive || foliageHits >= 3u)
    {
        return float3(0.0, 0.0, 0.0);
    }

    uint hitInst = rqFast.CommittedInstanceID();
    GpuRtInstanceMeta cMeta = gInstances[hitInst];
    GpuMaterial cMat = gMaterials[cMeta.materialIndex];
    if (!isDielectricGlass(cMat))
    {
        return float3(0.0, 0.0, 0.0);
    }

    float glassT = rqFast.CommittedRayT();
    if (glassT + 0.03 < ray.TMax)
    {
        RayDesc behindRay = ray;
        behindRay.TMin = glassT + 0.025;
        RayQuery<RAY_FLAG_CULL_NON_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> rqBehind;
        rqBehind.TraceRayInline(
            gSceneTlas,
            RAY_FLAG_CULL_NON_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH,
            0x02u,
            behindRay
        );
        while (rqBehind.Proceed()) {}
        if (rqBehind.CommittedStatus() != COMMITTED_NOTHING)
        {
            return float3(0.0, 0.0, 0.0);
        }
    }

    float3 cNorm = interpolateWorldNormal(hitInst, rqFast.CommittedPrimitiveIndex(), rqFast.CommittedTriangleBarycentrics());
    float ndL = abs(dot(cNorm, dir));
    float ior = resolveMaterialIor(cMat);
    float transmission = clamp(1.0 - cMat.baseColor.w, 0.05, 0.98);
    float smoothness = 1.0 - clamp(cMat.roughUvCutoffCoat.x, 0.0, 1.0);
    float focusPower = lerp(2.5, 9.5, clamp((ior - 1.0) * 0.95, 0.0, 1.0));
    float focusPeak = 2.2 + 7.2 * clamp(ior - 1.05, 0.0, 1.35) * smoothness;
    float rimShadow = smoothstep(0.32, 0.72, ndL) * 0.10;
    float causticGain = transmission * (0.015 + rimShadow + safePowPos(ndL, focusPower) * focusPeak);
    float3 glassTint = lerp(float3(1.0, 0.96, 0.88), cMat.baseColor.xyz, 0.90);
    return glassTint * (causticGain * foliageTrans);
}

float3 traceShadowTransmittance(float3 origin, float3 dir, float tMax, uint texW, uint tilePx)
{
    return traceShadowTransmittanceEx(origin, dir, tMax, texW, tilePx, false);
}

float3 evaluateLightAttenuation(GpuPunctualLight light, float3 worldPos, out float3 outLDir, out float outDist)
{
    float3 toLight = light.posRange.xyz - worldPos;
    float distSq = max(1e-4, dot(toLight, toLight));
    outDist = sqrt(distSq);
    outLDir = toLight / outDist;
    float range = max(0.1, light.posRange.w);
    if (outDist >= range)
    {
        return float3(0.0, 0.0, 0.0);
    }
    float ratio2 = (outDist * outDist) / (range * range);
    float window = max(0.0, 1.0 - ratio2 * ratio2);
    float atten = (window * window) / (distSq + 0.25);

    if (light.dirInnerCos.w >= -1.0)
    {
        float3 spotDir = safeNormalize3(light.dirInnerCos.xyz, float3(0.0, -1.0, 0.0));
        float cosAngle = dot(-outLDir, spotDir);
        float outerCos = light.outerRadiusShadowVol.x;
        float innerCos = max(outerCos + 1e-4, light.dirInnerCos.w);
        float cone = clamp((cosAngle - outerCos) / (innerCos - outerCos), 0.0, 1.0);
        atten *= cone * cone;
    }
    return light.colorIntensity.xyz * (light.colorIntensity.w * atten);
}

// Deduplicated punctual/spot light direct shading + IGN blue-noise contact-hardening soft shadow test!
float3 shadeSinglePunctualLight(
    GpuPunctualLight lt,
    float3 hitPos,
    float3 rayOriginBias,
    float3 nWorld,
    float3 viewDir,
    float3 albedo,
    float metallic,
    float roughness,
    float clearcoat,
    float clearcoatRough,
    float sheenInt,
    float sheenRough,
    float subsurf,
    float iridescenceInt,
    float filmThickNm,
    uint texW,
    uint tilePx,
    float2 shadowBlueU
)
{
    float3 toLt = lt.posRange.xyz - hitPos;
    float range = max(0.05, lt.posRange.w);
    if (dot(toLt, toLt) >= range * range)
    {
        return float3(0.0, 0.0, 0.0);
    }
    float3 lDir;
    float lDist;
    float3 liRad = evaluateLightAttenuation(lt, hitPos, lDir, lDist);
    if (dot(liRad, float3(1.0, 1.0, 1.0)) <= 1e-4)
    {
        return float3(0.0, 0.0, 0.0);
    }
    float3 bsdf = evalDisneyMultiLobeBsdf(
        nWorld, viewDir, lDir, albedo, metallic, roughness,
        clearcoat, clearcoatRough, sheenInt, sheenRough, subsurf, iridescenceInt, filmThickNm
    );
    float3 visTr = float3(1.0, 1.0, 1.0);
    float srcRad = max(0.0, lt.outerRadiusShadowVol.y);
    float ltClearance = max(0.03, srcRad);
    if (lt.outerRadiusShadowVol.z > 0.5 && lDist > ltClearance + 0.04)
    {
        float halfCone = (srcRad > 1e-4) ? atan(min(srcRad / max(lDist, 0.1), 0.30)) : 0.0;
        float3 shDir = jitterConeDirection(lDir, halfCone, shadowBlueU);
        if (srcRad >= 0.25)
        {
            RayDesc pShRay;
            pShRay.Origin = rayOriginBias;
            pShRay.Direction = shDir;
            pShRay.TMin = 0.02;
            pShRay.TMax = lDist - ltClearance;
            RayQuery<RAY_FLAG_CULL_NON_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> rqPSh;
            rqPSh.TraceRayInline(
                gSceneTlas,
                RAY_FLAG_CULL_NON_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH,
                0x02u,
                pShRay
            );
            while (rqPSh.Proceed()) {}
            visTr = (rqPSh.CommittedStatus() == COMMITTED_NOTHING)
                ? float3(1.0, 1.0, 1.0)
                : float3(0.0, 0.0, 0.0);
        }
        else
        {
            visTr = traceShadowTransmittance(rayOriginBias, shDir, lDist - ltClearance, texW, tilePx);
        }
    }
    return bsdf * liRad * visTr;
}

float3 shadeSecondaryHit(
    float3 hitPos,
    float3 inRayDir,
    uint instIdx,
    uint primIdx,
    float2 bary,
    float3 camEye,
    float3 toSun,
    float3 sunColor,
    float sunScale,
    uint lightCount,
    uint texW,
    uint tilePx,
    float mipLod,
    bool tracePunctualShadows
)
{
    GpuRtInstanceMeta meta = gInstances[instIdx];
    GpuMaterial mat = gMaterials[meta.materialIndex];
    uint4 tri = gTriangles[meta.firstTriangle + primIdx];
    float b0 = 1.0 - bary.x - bary.y;
    GpuRtPackedVertex v0 = gVertices[tri.x];
    GpuRtPackedVertex v1 = gVertices[tri.y];
    GpuRtPackedVertex v2 = gVertices[tri.z];
    bool secIsFoliage = isFoliageMaterial(mat);
    float2 uv = (float2(v0.u, v0.v) * b0 + float2(v1.u, v1.v) * bary.x + float2(v2.u, v2.v) * bary.y) * max(0.05, mat.roughUvCutoffCoat.y);
    if (secIsFoliage)
    {
        uv += evalFoliageWindUvOffset(mat, hitPos, uv, gUniforms[0].cameraUpTime.w);
    }
    float secAlbedoLod = secIsFoliage ? 0.0 : mipLod;
    float3 rawTexRgb = sampleMaterialTex(mat.tiles.x, uv, texW, tilePx, secAlbedoLod).xyz;
    float3 albedo = mat.baseColor.xyz * decodeAlbedoAtlasSample(rawTexRgb, mat.tiles.x);

    float3 secObjN = cross(v1.position - v0.position, v2.position - v0.position);
    float3 secFaceN = float3(
        dot(meta.normalRow0.xyz, secObjN),
        dot(meta.normalRow1.xyz, secObjN),
        dot(meta.normalRow2.xyz, secObjN)
    );
    float3 nWorld = interpolateWorldNormal(instIdx, primIdx, bary);
    secFaceN = safeNormalize3(secFaceN, nWorld);
    if (dot(secFaceN, -inRayDir) < 0.0)
    {
        secFaceN = -secFaceN;
    }
    if (secIsFoliage)
    {
        if (nWorld.y < -0.15)
        {
            nWorld = -nWorld;
        }
        nWorld = safeNormalize3(lerp(nWorld, float3(0.0, 1.0, 0.0), 0.28), float3(0.0, 1.0, 0.0));
    }
    else
    {
        if (dot(nWorld, secFaceN) < 0.0)
        {
            nWorld = -nWorld;
        }
        float secViewDot = dot(nWorld, -inRayDir);
        if (secViewDot < 0.02)
        {
            nWorld = safeNormalize3(nWorld + (-inRayDir) * (0.02 - secViewDot), secFaceN);
        }
    }
    albedo = evalTerrainSplatAlbedo(mat, albedo, uv, hitPos, nWorld, texW, tilePx, 0.08 * exp2(mipLod));
    float rough = clamp(mat.roughUvCutoffCoat.x, 0.04, 1.0);
    float metal = clamp(mat.emissiveMetallic.w, 0.0, 1.0);
    float secSubsurf = isDielectricGlass(mat) ? 0.0 : clamp(mat.coatRoughSheenSubsurf.w, 0.0, 1.0);
    float irid;
    float filmNm;
    float disp;
    unpackMaterialOptics(mat, irid, filmNm, disp);
    float3 biasPos = hitPos + safeNormalize3(secFaceN * 0.78 + nWorld * 0.22, secFaceN) * 0.028;

    GpuFrameUniforms secU = gUniforms[0];
    uint secFlags = secU.countsAndFlags.w & 0xFFFFu;
    uint secWeatherMode = (secFlags >> 6u) & 7u;
    float secWeatherInt = float((secFlags >> 9u) & 0x7Fu) / 127.0;
    float secSkyInt = max(0.05, secU.fogParams.w);

    float3 secSkyDir = safeNormalize3(float3(nWorld.x * 0.35, max(0.55, nWorld.y * 0.75 + 0.45), nWorld.z * 0.35), float3(0.0, 1.0, 0.0));
    if (dot(secSkyDir, toSun) > 0.94)
    {
        secSkyDir = safeNormalize3(float3(secSkyDir.x - toSun.x * 0.35, max(0.35, secSkyDir.y), secSkyDir.z - toSun.z * 0.35), float3(0.0, 1.0, 0.0));
    }
    RayDesc secSkyRay;
    secSkyRay.Origin = hitPos + secFaceN * 0.05;
    secSkyRay.Direction = secSkyDir;
    secSkyRay.TMin = 0.06;
    secSkyRay.TMax = 28.0;
    RayQuery<RAY_FLAG_NONE> rqSecSky;
    rqSecSky.TraceRayInline(gSceneTlas, RAY_FLAG_NONE, 0x02u, secSkyRay);
    uint candChecksSecSky = 0u;
    while (rqSecSky.Proceed())
    {
        if (rqSecSky.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE && candChecksSecSky < 8u)
        {
            candChecksSecSky += 1u;
            if (evalAlphaCutoutPassesEx(
                    rqSecSky.CandidateInstanceID(),
                    rqSecSky.CandidatePrimitiveIndex(),
                    rqSecSky.CandidateTriangleBarycentrics(),
                    rqSecSky.CandidateObjectToWorld3x4(),
                    texW,
                    tilePx
                ))
            {
                rqSecSky.CommitNonOpaqueTriangleHit();
            }
        }
    }
    bool secOpenSky = (rqSecSky.CommittedStatus() == COMMITTED_NOTHING);

    float secRainOverride;
    float secPuddleOverride;
    unpackSurfaceWetnessOverrides(secU.skyParams0.w, secRainOverride, secPuddleOverride);
    float effSecRain = (secRainOverride >= 0.0)
        ? secRainOverride
        : ((secWeatherMode == 3u || secWeatherMode == 4u) ? secWeatherInt : 0.0);

    if (effSecRain > 0.01 && !isDielectricGlass(mat) && secOpenSky)
    {
        float secWetness = effSecRain * clamp(nWorld.y * 0.8 + 0.35, 0.0, 1.0);
        if (secIsFoliage)
        {
            albedo *= lerp(1.0, 0.56, secWetness * (1.0 - metal));
            rough = lerp(rough, 0.44, secWetness * 0.55);
        }
        else
        {
            albedo *= lerp(1.0, 0.52, secWetness * (1.0 - metal));
            rough = lerp(rough, 0.34, secWetness * 0.72);
        }
    }
    else if (secWeatherMode == 5u && secWeatherInt > 0.01 && !isDielectricGlass(mat))
    {
        float secSnow = smoothstep(0.38, 0.82, nWorld.y) * secWeatherInt;
        albedo = lerp(albedo, float3(0.93, 0.96, 1.0), secSnow);
        metal = lerp(metal, 0.0, secSnow);
        rough = lerp(rough, 0.58, secSnow);
    }

    float3 hdr = mat.emissiveMetallic.xyz;
    if (sunScale > 0.001)
    {
        float secFaceSun = dot(secFaceN, toSun);
        float secTermFade = (secIsFoliage || secSubsurf > 0.05) ? 1.0 : smoothstep(-0.02, 0.06, secFaceSun);
        if (secTermFade > 0.001)
        {
            float3 secSunOrigin = secIsFoliage ? (hitPos + toSun * 0.14) : biasPos;
            float3 sunTr = traceShadowTransmittanceEx(secSunOrigin, toSun, 120.0, texW, tilePx, secIsFoliage);
            float3 bsdf = evalDisneyMultiLobeBsdf(nWorld, -inRayDir, toSun, albedo, metal, rough, 0.0, 0.2, 0.0, 0.5, secSubsurf, irid, filmNm);
            hdr += bsdf * sunColor * sunScale * sunTr * secTermFade;
        }
    }

    uint secLights = min(lightCount, 3u);
    for (uint li = 0u; li < secLights; ++li)
    {
        GpuPunctualLight lt = gLights[li];
        float3 lDir;
        float lDist;
        float3 liRad = evaluateLightAttenuation(lt, hitPos, lDir, lDist);
        if (dot(liRad, float3(1.0, 1.0, 1.0)) > 1e-4)
        {
            float3 lTr = (tracePunctualShadows && lt.outerRadiusShadowVol.z > 0.5 && lDist > 0.05)
                ? traceShadowTransmittance(biasPos, lDir, lDist - 0.03, texW, tilePx)
                : float3(1.0, 1.0, 1.0);
            float3 bsdf = evalDisneyMultiLobeBsdf(nWorld, -inRayDir, lDir, albedo, metal, rough, 0.0, 0.2, 0.0, 0.5, 0.0, irid, filmNm);
            hdr += bsdf * liRad * lTr;
        }
    }

    float secHemiBoost = secU.colorGradeParams.w;
    float secHemiUp = 0.42 + 0.58 * clamp(nWorld.y * 0.5 + 0.5, 0.0, 1.0);
    bool secHasSkyCube = (decodeSkyFlags(secU.skyParams0.w) & SKY_FLAG_CUBEMAPS) != 0u;
    float secProcBlend = clamp(secU.weatherSkyParams0.z, 0.0, 1.0);
    float secCubeWeight = secHasSkyCube ? (1.0 - smoothstep(0.35, 0.65, secProcBlend)) : 0.0;
    float secBaseGiScale = lerp(0.88, clamp(secSkyInt * 0.52, 0.20, 0.52), secCubeWeight);
    float secBoostGiScale = lerp(0.55, 0.28, secCubeWeight);
    float secOpenSkyScale = secBaseGiScale + max(0.0, secHemiBoost) * secBoostGiScale * secHemiUp;

    float3 skyHemi;
    float3 sunBounce = float3(0.0, 0.0, 0.0);
    if (secOpenSky)
    {
        float3 lutSky = evalSkyLutOrAnalytic(secSkyDir, toSun, sunColor, secSkyInt, secWeatherMode, secWeatherInt);
        skyHemi = lutSky * (secOpenSkyScale * 0.56);
        float shLuma = dot(skyHemi, float3(0.2126, 0.7152, 0.0722));
        if (shLuma > 0.85)
        {
            float compLuma = 0.85 + (shLuma - 0.85) / (1.0 + (shLuma - 0.85) * 0.95);
            skyHemi *= compLuma / shLuma;
        }
        skyHemi = min(skyHemi, float3(2.4, 2.4, 2.4));
    }
    else
    {
        float hemiUp01 = clamp(nWorld.y * 0.5 + 0.5, 0.0, 1.0);
        skyHemi = lerp(float3(0.024, 0.022, 0.020), float3(0.068, 0.085, 0.120), hemiUp01) * clamp(secSkyInt, 0.02, 1.35);
        if (secHemiBoost > 0.001)
        {
            float3 weatherSky = max(secU.skyTintCloudsRot.xyz * (clamp(secSkyInt, 0.02, 1.35) * 0.22), float3(0.04, 0.045, 0.055));
            skyHemi = weatherSky * (0.45 + 0.55 * hemiUp01) * (1.0 + min(secHemiBoost, 1.0) * 0.65);
        }
        uint secEmMode = uint(round(max(0.0, secU.emissionParams.x)));
        float secEmInt = clamp(secU.emissionParams.y, 0.0, 1.0);
        if (secEmMode > 0u && secEmInt > 0.002)
        {
            float3 emHemi = (secEmMode == 1u)
                ? float3(0.42, 0.045, 0.020)
                : ((secEmMode == 2u) ? float3(0.06, 0.22, 0.34) : float3(0.32, 0.11, 0.022));
            skyHemi = lerp(skyHemi, emHemi * (0.55 + 0.45 * hemiUp01) * max(secSkyInt, 0.45), secEmInt * 0.72);
        }
        sunBounce = sunColor * (sunScale * 0.06) * max(0.0, dot(nWorld, float3(-toSun.x, abs(toSun.y) * 0.35, -toSun.z)));
    }
    bool secHasCaustics = (decodeSkyFlags(secU.skyParams0.w) & SKY_FLAG_CAUSTICS) != 0u;
    float3 secCaustics = secHasCaustics ? queryCausticPhotonGrid(hitPos) : float3(0.0, 0.0, 0.0);
    hdr += albedo * (1.0 - metal) * (skyHemi + sunBounce + secCaustics / PI);
    hdr += evalAcousticWavefrontGlow(hitPos);
    return hdr;
}

float3 shadeSecondaryOrGlassHit(
    float3 hitPos,
    float3 inRayDir,
    uint instIdx,
    uint primIdx,
    float2 bary,
    float3 camEye,
    float3 toSun,
    float3 sunColor,
    float sunScale,
    float skyIntensity,
    uint weatherMode,
    float weatherInt,
    float timeSec,
    uint lightCount,
    uint texW,
    uint tilePx,
    float mipLod,
    bool tracePunctualShadows
)
{
    GpuRtInstanceMeta meta = gInstances[instIdx];
    GpuMaterial mat = gMaterials[meta.materialIndex];
    if (!isDielectricGlass(mat))
    {
        return shadeSecondaryHit(
            hitPos, inRayDir, instIdx, primIdx, bary,
            camEye, toSun, sunColor, sunScale, lightCount, texW, tilePx, mipLod, tracePunctualShadows
        );
    }

    float ior = resolveMaterialIor(mat);
    float3 nEntry = interpolateWorldNormal(instIdx, primIdx, bary);
    if (dot(nEntry, -inRayDir) < 0.0)
    {
        nEntry = -nEntry;
    }
    if (ior < 1.38 && nEntry.y > 0.65)
    {
        float2 wSlopeSec = evalWaterWaveSlope(hitPos.xz, timeSec, length(hitPos - camEye), gUniforms[0].cloudsOffsetPad.zw);
        nEntry = safeNormalize3(float3(nEntry.x - wSlopeSec.x, nEntry.y, nEntry.z - wSlopeSec.y), nEntry);
    }
    float f0Sqrt = (ior - 1.0) / (ior + 1.0);
    float f0 = f0Sqrt * f0Sqrt;
    float cosI = max(0.0, dot(nEntry, -inRayDir));
    float fresnel = clamp(f0 + (1.0 - f0) * schlickPow5(1.0 - cosI), 0.02, 1.0);

    float3 rDir = reflect(inRayDir, nEntry);
    if (ior < 1.38 && nEntry.y > 0.65 && rDir.y < 0.01)
    {
        rDir = safeNormalize3(float3(rDir.x, 0.01, rDir.z), float3(0.0, 1.0, 0.0));
    }
    RayDesc rRay;
    rRay.Origin = hitPos + nEntry * 0.025;
    rRay.Direction = rDir;
    rRay.TMin = 0.02;
    rRay.TMax = 100.0;
    RayQuery<RAY_FLAG_NONE> rqR;
    rqR.TraceRayInline(gSceneTlas, RAY_FLAG_NONE, 0x03u, rRay);
    uint candChecksR = 0u;
    while (rqR.Proceed())
    {
        if (rqR.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE && candChecksR < 16u)
        {
            candChecksR += 1u;
            if (evalAlphaCutoutPassesEx(
                    rqR.CandidateInstanceID(),
                    rqR.CandidatePrimitiveIndex(),
                    rqR.CandidateTriangleBarycentrics(),
                    rqR.CandidateObjectToWorld3x4(),
                    texW,
                    tilePx
                ))
            {
                rqR.CommitNonOpaqueTriangleHit();
            }
        }
    }
    float3 reflCol = (rqR.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
        ? shadeSecondaryHit(
            rRay.Origin + rDir * rqR.CommittedRayT(), rDir,
            rqR.CommittedInstanceID(), rqR.CommittedPrimitiveIndex(), rqR.CommittedTriangleBarycentrics(),
            camEye, toSun, sunColor, sunScale, lightCount, texW, tilePx, mipLod + 0.5, false
        )
        : evalSkyLutOrAnalytic(rDir, toSun, sunColor, skyIntensity, weatherMode, weatherInt);

    float3 refrIn = refract(inRayDir, nEntry, 1.0 / ior);
    refrIn = (dot(refrIn, refrIn) < 1e-4) ? rDir : normalize(refrIn);

    RayDesc inRay;
    inRay.Origin = hitPos - nEntry * 0.02;
    inRay.Direction = refrIn;
    inRay.TMin = 0.015;
    inRay.TMax = 24.0;
    RayQuery<RAY_FLAG_NONE> rqIn;
    rqIn.TraceRayInline(gSceneTlas, RAY_FLAG_NONE, 0x03u, inRay);
    uint candChecksIn = 0u;
    while (rqIn.Proceed())
    {
        if (rqIn.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE && candChecksIn < 16u)
        {
            candChecksIn += 1u;
            if (evalAlphaCutoutPassesEx(
                    rqIn.CandidateInstanceID(),
                    rqIn.CandidatePrimitiveIndex(),
                    rqIn.CandidateTriangleBarycentrics(),
                    rqIn.CandidateObjectToWorld3x4(),
                    texW,
                    tilePx
                ))
            {
                rqIn.CommitNonOpaqueTriangleHit();
            }
        }
    }

    float3 outOrig = inRay.Origin;
    float3 outDir = refrIn;
    float3 beer = float3(1.0, 1.0, 1.0);
    bool closedGlass = false;
    if (rqIn.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
    {
        float tIn = rqIn.CommittedRayT();
        uint exInst = rqIn.CommittedInstanceID();
        GpuMaterial exMat = gMaterials[gInstances[exInst].materialIndex];
        if (isDielectricGlass(exMat))
        {
            closedGlass = true;
            float3 sigmaA = (float3(1.0, 1.0, 1.0) - clamp(mat.baseColor.xyz, float3(0.02, 0.02, 0.02), float3(1.0, 1.0, 1.0))) * 1.5;
            beer = exp(-sigmaA * min(tIn, 5.0));
            float3 nEx = interpolateWorldNormal(exInst, rqIn.CommittedPrimitiveIndex(), rqIn.CommittedTriangleBarycentrics());
            if (dot(nEx, refrIn) < 0.0)
            {
                nEx = -nEx;
            }
            float3 candEx = refract(refrIn, -nEx, ior);
            outDir = (dot(candEx, candEx) < 1e-4) ? reflect(refrIn, -nEx) : normalize(candEx);
            outOrig = (inRay.Origin + refrIn * tIn) + outDir * 0.025;
        }
    }
    if (!closedGlass && ior >= 1.38)
    {
        outOrig = hitPos + inRayDir * 0.025;
        outDir = inRayDir;
        beer = lerp(float3(1.0, 1.0, 1.0), clamp(mat.baseColor.xyz, float3(0.05, 0.05, 0.05), float3(1.0, 1.0, 1.0)), 0.35);
    }

    float3 curOrig = outOrig;
    float3 curDir = outDir;
    bool tHit = false;
    float3 tHitPos = curOrig;
    uint tHitInst = 0u;
    uint tHitPrim = 0u;
    float2 tHitBary = float2(0.0, 0.0);
    [loop]
    for (int gp = 0; gp < 2; ++gp)
    {
        RayDesc tRay;
        tRay.Origin = curOrig;
        tRay.Direction = curDir;
        tRay.TMin = 0.015;
        tRay.TMax = 140.0;
        RayQuery<RAY_FLAG_NONE> rqT;
        rqT.TraceRayInline(gSceneTlas, RAY_FLAG_NONE, 0x03u, tRay);
        uint candChecksT = 0u;
        while (rqT.Proceed())
        {
            if (rqT.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE && candChecksT < 16u)
            {
                candChecksT += 1u;
                if (evalAlphaCutoutPassesEx(
                        rqT.CandidateInstanceID(),
                        rqT.CandidatePrimitiveIndex(),
                        rqT.CandidateTriangleBarycentrics(),
                        rqT.CandidateObjectToWorld3x4(),
                        texW,
                        tilePx
                    ))
                {
                    rqT.CommitNonOpaqueTriangleHit();
                }
            }
        }
        if (rqT.CommittedStatus() != COMMITTED_TRIANGLE_HIT)
        {
            break;
        }
        uint tInst = rqT.CommittedInstanceID();
        GpuMaterial tMat = gMaterials[gInstances[tInst].materialIndex];
        float3 tPos = curOrig + curDir * rqT.CommittedRayT();
        if (gp == 0 && isDielectricGlass(tMat))
        {
            beer *= lerp(float3(1.0, 1.0, 1.0), tMat.baseColor.xyz, 0.5);
            curOrig = tPos + curDir * 0.04;
        }
        else
        {
            tHit = true;
            tHitPos = tPos;
            tHitInst = tInst;
            tHitPrim = rqT.CommittedPrimitiveIndex();
            tHitBary = rqT.CommittedTriangleBarycentrics();
            break;
        }
    }
    float3 transCol = tHit
        ? shadeSecondaryHit(
            tHitPos, curDir, tHitInst, tHitPrim, tHitBary,
            camEye, toSun, sunColor, sunScale, lightCount, texW, tilePx, mipLod + 0.5, false
        )
        : evalSkyLutOrAnalytic(curDir, toSun, sunColor, skyIntensity, weatherMode, weatherInt);

    float irid;
    float filmNm;
    float disp;
    unpackMaterialOptics(mat, irid, filmNm, disp);
    float3 specSun = evalDisneyMultiLobeBsdf(
        nEntry, -inRayDir, toSun, float3(1.0, 1.0, 1.0), 0.0, 0.04, 1.0, 0.04, 0.0, 0.5, 0.0, irid, filmNm
    ) * sunColor * sunScale;
    float trW = clamp(1.0 - mat.baseColor.w, 0.0, 1.0);
    return reflCol * fresnel + transCol * beer * (1.0 - fresnel) * trW + specSun + mat.emissiveMetallic.xyz;
}

// ============================================================================
// Pass 0B: `[numthreads(8, 9, 1)]` 3D Clustered Light Frustum Grid (`16 × 9 × 24`)
// ============================================================================
[shader("compute")]
[numthreads(8, 9, 1)]
void csBuildClusteredLightGrid(uint3 tid : SV_DispatchThreadID)
{
    uint sx = tid.x;
    uint sy = tid.y;
    uint sz = tid.z;
    if (sx >= CLUSTER_GRID_X || sy >= CLUSTER_GRID_Y || sz >= CLUSTER_GRID_Z)
    {
        return;
    }

    GpuFrameUniforms u = gUniforms[0];
    uint width = max(u.countsAndFlags.x, 1u);
    uint height = max(u.countsAndFlags.y, 1u);
    uint lightCount = u.countsAndFlags.z & 0x03FFu;
    uint base = ((sz * CLUSTER_GRID_Y + sy) * CLUSTER_GRID_X + sx) * CLUSTER_STRIDE_UINTS;
    if (lightCount == 0u)
    {
        gClusteredLightGrid[base] = 0u;
        return;
    }

    float3 camEye = u.cameraEyeFov.xyz;
    float fovTan = max(u.cameraEyeFov.w, 1e-3);
    float aspect = max(u.cameraForwardAspect.w, 1e-3);
    float3 camFwd = safeNormalize3(u.cameraForwardAspect.xyz, float3(0.0, 0.0, -1.0));
    float3 camRight = safeNormalize3(u.cameraRightExposure.xyz, float3(1.0, 0.0, 0.0));
    float3 camUp = safeNormalize3(u.cameraUpTime.xyz, float3(0.0, 1.0, 0.0));

    float logRatio = log(CLUSTER_Z_FAR / CLUSTER_Z_NEAR);
    float z0 = (sz == 0u)
        ? 0.0
        : (CLUSTER_Z_NEAR * exp(logRatio * (float(sz) / float(CLUSTER_GRID_Z))));
    float z1 = (sz == CLUSTER_GRID_Z - 1u)
        ? 460.0
        : (CLUSTER_Z_NEAR * exp(logRatio * (float(sz + 1u) / float(CLUSTER_GRID_Z))));

    float padSlopeX = (2.0 / max(float(width), 64.0)) * 2.0 * aspect * fovTan;
    float padSlopeY = (2.0 / max(float(height), 64.0)) * fovTan;
    float slopeX0 = ((2.0 * (float(sx) / float(CLUSTER_GRID_X))) - 1.0) * aspect * fovTan - padSlopeX;
    float slopeX1 = ((2.0 * (float(sx + 1u) / float(CLUSTER_GRID_X))) - 1.0) * aspect * fovTan + padSlopeX;
    float slopeY0 = (1.0 - 2.0 * (float(sy + 1u) / float(CLUSTER_GRID_Y))) * fovTan - padSlopeY;
    float slopeY1 = (1.0 - 2.0 * (float(sy) / float(CLUSTER_GRID_Y))) * fovTan + padSlopeY;

    float minX = min(slopeX0 * z0, slopeX0 * z1);
    float maxX = max(slopeX1 * z0, slopeX1 * z1);
    float minY = min(slopeY0 * z0, slopeY0 * z1);
    float maxY = max(slopeY1 * z0, slopeY1 * z1);

    uint count = 0u;
    for (uint li = 0u; li < lightCount; ++li)
    {
        GpuPunctualLight lt = gLights[li];
        float3 rel = lt.posRange.xyz - camEye;
        float lvx = dot(rel, camRight);
        float lvy = dot(rel, camUp);
        float lvz = dot(rel, camFwd);
        float r = max(0.05, lt.posRange.w) + 0.08;
        float dx = max(0.0, max(minX - lvx, lvx - maxX));
        float dy = max(0.0, max(minY - lvy, lvy - maxY));
        float dz = max(0.0, max(z0 - lvz, lvz - z1));
        if (dx * dx + dy * dy + dz * dz <= r * r)
        {
            if (count < CLUSTER_STRIDE_UINTS - 1u)
            {
                gClusteredLightGrid[base + 1u + count] = li;
                count += 1u;
            }
            else
            {
                count = CLUSTER_STRIDE_UINTS;
                break;
            }
        }
    }
    gClusteredLightGrid[base] = count;
}

#endif
