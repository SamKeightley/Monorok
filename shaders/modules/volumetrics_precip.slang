// Monorok Engine — 3D World-Space Precipitation (Rain / Snow DDA) & Integrated Froxel Fog Lookup
// Included via `#include "modules/volumetrics_precip.slang"`.

#pragma once
#ifndef MONOROK_VOLUMETRICS_PRECIP_SLANG
#define MONOROK_VOLUMETRICS_PRECIP_SLANG

#include "modules/rt_lighting.slang"

static const uint RT_FROXEL_W = 80u;
static const uint RT_FROXEL_H = 45u;
static const uint RT_FROXEL_D = 48u;

float evalPrecipitationCascade(
    float3 rOrig,
    float3 rDir,
    float maxDist,
    float pxAngularRad,
    float timeSec,
    float weatherInt,
    bool isSnow,
    float cellSize,
    float tStart,
    float tEnd,
    uint maxSteps,
    uint cascadeSeed,
    inout float ioNearestHitT
)
{
    float segMin = max(0.38, tStart);
    float segMax = min(maxDist, tEnd);
    if (segMax <= segMin + 0.02)
    {
        return 0.0;
    }

    float2 startUV = rOrig.xy + rDir.xy * segMin;
    int2 cell = int2(floor(startUV / cellSize));
    int2 stepSign = int2((rDir.x >= 0.0) ? 1 : -1, (rDir.y >= 0.0) ? 1 : -1);
    float2 invDir = float2(
        (abs(rDir.x) > 1e-4) ? (cellSize / abs(rDir.x)) : 1e6,
        (abs(rDir.y) > 1e-4) ? (cellSize / abs(rDir.y)) : 1e6
    );
    float nextBoundX = (float(cell.x) + ((rDir.x >= 0.0) ? 1.0 : 0.0)) * cellSize;
    float nextBoundY = (float(cell.y) + ((rDir.y >= 0.0) ? 1.0 : 0.0)) * cellSize;
    float2 tMax2 = float2(
        (abs(rDir.x) > 1e-4) ? (segMin + (nextBoundX - startUV.x) / rDir.x) : 1e6,
        (abs(rDir.y) > 1e-4) ? (segMin + (nextBoundY - startUV.y) / rDir.y) : 1e6
    );

    float dirXY2 = dot(rDir.xy, rDir.xy);
    float cascadeWeight = 0.0;
    float tCur = segMin;
    uint verticalSlices = (dirXY2 < 0.06) ? 3u : 1u;

    for (uint step = 0u; step < maxSteps; ++step)
    {
        if (tCur >= segMax)
        {
            break;
        }
        float tNext = min(min(tMax2.x, tMax2.y), segMax);
        uint hCell = pcgHash(uint(cell.x) * 73856093u ^ uint(cell.y) * 19349663u ^ cascadeSeed);
        float spawnProb = clamp((isSnow ? 0.68 : 0.60) * (0.45 + 0.62 * weatherInt), 0.18, 0.88);
        float hSpawn = float(hCell & 0xFFFFu) / 65535.0;

        if (hSpawn < spawnProb)
        {
            uint hJit = pcgHash(hCell ^ 0x9E3779B9u);
            float jx = float(hJit & 0xFFFu) / 4095.0;
            float jy = float((hJit >> 12u) & 0xFFFu) / 4095.0;
            float hVar = float((hJit >> 24u) & 0xFFu) / 255.0;

            float2 baseDropUV = (float2(cell) + float2(0.16 + 0.68 * jx, 0.16 + 0.68 * jy)) * cellSize;
            float vPeriod = isSnow ? (1.35 + 0.55 * cellSize) : (1.55 + 0.95 * cellSize);
            float fallSpeed = isSnow ? (0.95 + 0.45 * hVar) : (7.2 + 2.4 * hVar);
            float phaseW = float((hCell >> 16u) & 0xFFFFu) / 65535.0 * vPeriod;

            for (uint vs = 0u; vs < verticalSlices; ++vs)
            {
                float sliceFrac = (float(vs) + 0.5) / float(verticalSlices);
                float2 relBase = baseDropUV - rOrig.xy;
                float tRef = (dirXY2 > 0.06)
                    ? clamp(dot(relBase, rDir.xy) / dirXY2, tCur, tNext)
                    : lerp(tCur, tNext, sliceFrac);

                float wAtRef = rOrig.z + rDir.z * tRef;
                float wCycle = (wAtRef + fallSpeed * timeSec + phaseW) / vPeriod;
                float cycleIdx = floor(wCycle);
                float wDrop = (cycleIdx + 0.5) * vPeriod - fallSpeed * timeSec - phaseW;

                float2 dropUV = baseDropUV;
                if (isSnow)
                {
                    float flutter = timeSec * 1.9 + hVar * 6.28318 + cycleIdx * 1.7;
                    dropUV += float2(sin(flutter), cos(flutter * 0.83)) * (0.09 * cellSize);
                }

                float halfLen = isSnow
                    ? (0.014 + 0.006 * cellSize)
                    : ((0.16 + 0.08 * weatherInt) * (0.80 + 0.40 * hVar));
                float3 dropCenter = float3(dropUV.x, dropUV.y, wDrop);
                float3 d0 = rOrig - dropCenter;
                float b = rDir.z;
                float denom = max(0.0, 1.0 - b * b);
                float sUnclamped = (denom > 1e-4) ? ((d0.z - b * dot(rDir, d0)) / denom) : 0.0;
                float sStar = clamp(sUnclamped, -halfLen, halfLen);
                float3 ptOnDrop = dropCenter + float3(0.0, 0.0, sStar);
                float tStar = dot(ptOnDrop - rOrig, rDir);

                if (tStar > segMin && tStar < segMax)
                {
                    float dist3D = length((rOrig + rDir * tStar) - ptOnDrop);
                    float physRadius = isSnow ? 0.009 : 0.00085;
                    float optRadius = max(physRadius, tStar * pxAngularRad * (isSnow ? 1.15 : 0.65));
                    if (dist3D < optRadius * 2.0)
                    {
                        float rd = dist3D / max(optRadius, 1e-5);
                        float radialProfile = exp(-(rd * rd) * 2.25);
                        float subPxAtten = clamp((physRadius * 2.4) / max(optRadius, 1e-4), 0.28, 0.85);
                        float nearFade = smoothstep(0.65, 2.10, tStar);
                        float farFade = 1.0 - smoothstep(tEnd * 0.55, tEnd, tStar);
                        float longitudinal = 1.0;
                        if (!isSnow)
                        {
                            float sNorm = sStar / max(halfLen, 1e-4);
                            float tailT = clamp(1.0 - (sNorm + 0.74) / 1.74, 0.0, 1.0);
                            longitudinal = smoothstep(-1.0, -0.74, sNorm) * safePowPos(tailT, 0.95);
                        }
                        float wContrib = radialProfile * longitudinal * subPxAtten * nearFade * farFade;
                        if (wContrib > 0.004)
                        {
                            cascadeWeight += wContrib;
                            ioNearestHitT = min(ioNearestHitT, tStar);
                        }
                    }
                }
            }
        }

        if (tMax2.x < tMax2.y)
        {
            tCur = tMax2.x;
            tMax2.x += invDir.x;
            cell.x += stepSign.x;
        }
        else
        {
            tCur = tMax2.y;
            tMax2.y += invDir.y;
            cell.y += stepSign.y;
        }
    }
    return cascadeWeight;
}

float3 evalWeatherParticles(
    float3 camEye,
    float3 rayDir,
    float maxDist,
    float fovTan,
    float screenHeight,
    float timeSec,
    uint weatherMode,
    float weatherInt,
    uint lightCount,
    float3 lightTint
)
{
    if ((weatherMode != 3u && weatherMode != 4u && weatherMode != 5u) || weatherInt <= 0.01 || maxDist <= 0.40)
    {
        return float3(0.0, 0.0, 0.0);
    }

    bool isSnow = (weatherMode == 5u);
    float2 windVel = gUniforms[0].cloudsOffsetPad.zw;
    float windGust = clamp(gUniforms[0].weatherSkyParams0.w, 0.0, 2.5);
    float windTilt = (isSnow ? 0.55 : 0.26) * (1.0 + windGust * 0.45);
    float3 upPrecip = safeNormalize3(float3(-windVel.x * windTilt, 10.5, -windVel.y * windTilt), float3(0.0, 1.0, 0.0));
    float3 axisU = safeNormalize3(cross(upPrecip, float3(0.0, 0.0, 1.0)), float3(1.0, 0.0, 0.0));
    float3 axisV = cross(axisU, upPrecip);

    float3 rOrig = float3(dot(camEye, axisU), dot(camEye, axisV), dot(camEye, upPrecip));
    float3 rDir = float3(dot(rayDir, axisU), dot(rayDir, axisV), dot(rayDir, upPrecip));
    float pxAngularRad = (2.0 * fovTan) / max(screenHeight, 256.0);

    float nearestDropT = 1e6;
    float nearW = evalPrecipitationCascade(
        rOrig, rDir, maxDist, pxAngularRad, timeSec, weatherInt, isSnow,
        0.34, 0.42, 5.6, 13u, 0x27D4EB2Du, nearestDropT
    );
    float midW = evalPrecipitationCascade(
        rOrig, rDir, maxDist, pxAngularRad, timeSec, weatherInt, isSnow,
        isSnow ? 0.68 : 0.66, 3.0, 13.5, 13u, 0x165667B1u, nearestDropT
    );
    float farW = evalPrecipitationCascade(
        rOrig, rDir, maxDist, pxAngularRad, timeSec, weatherInt, isSnow,
        isSnow ? 1.35 : 1.22, 8.0, 25.0, 10u, 0x85EBCA6Bu, nearestDropT
    );

    float totalW = nearW * (isSnow ? 0.72 : 0.34)
        + midW * (isSnow ? 0.52 : 0.28)
        + farW * (isSnow ? 0.36 : 0.20);
    if (totalW <= 0.005 || nearestDropT >= maxDist)
    {
        return float3(0.0, 0.0, 0.0);
    }

    float3 dropWorldPos = camEye + rayDir * nearestDropT;
    RayDesc roofRay;
    roofRay.Origin = dropWorldPos;
    roofRay.Direction = upPrecip;
    roofRay.TMin = 0.08;
    roofRay.TMax = 28.0;
    RayQuery<RAY_FLAG_CULL_NON_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> rqRoof;
    rqRoof.TraceRayInline(
        gSceneTlas,
        RAY_FLAG_CULL_NON_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH,
        0x02u,
        roofRay
    );
    while (rqRoof.Proceed()) {}
    if (rqRoof.CommittedStatus() != COMMITTED_NOTHING)
    {
        return float3(0.0, 0.0, 0.0);
    }

    float3 localLampTint = float3(0.0, 0.0, 0.0);
    uint rainLights = min(lightCount, 4u);
    for (uint li = 0u; li < rainLights; ++li)
    {
        GpuPunctualLight lt = gLights[li];
        float3 toLt = lt.posRange.xyz - dropWorldPos;
        float range = max(0.1, lt.posRange.w);
        if (dot(toLt, toLt) < range * range)
        {
            float3 lDir;
            float lDist;
            localLampTint += min(evaluateLightAttenuation(lt, dropWorldPos, lDir, lDist) * 0.16, float3(1.4, 1.4, 1.4));
        }
    }

    float stormBoost = (weatherMode == 4u) ? 0.95 : 0.72;
    return (lightTint + localLampTint) * (min(totalW, 0.85) * weatherInt * stormBoost);
}

#endif
