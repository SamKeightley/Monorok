// Monorok Engine v14.0 — Shared Temporal 3D Froxel Volumetric Fog Core (`80 x 45 x 48`)
// (`SPEC.md REN-H07`)
//
// Included by:
//   - `shaders/froxel_fog.slang`    (bindings 0..=7, raster/non-RT)
//   - `shaders/froxel_fog_rt.slang` (bindings 0..=8 with `MONOROK_FROXEL_RT` hardware RT sun & punctual shadows)

struct GpuFogVolume
{
    float4 centerRadius;
    float4 halfExtentsShape;
    float4 albedoDensity;
    float4 emissiveAnisotropy;
};

struct GpuPunctualLight
{
    float4 posRange;
    float4 colorIntensity;
    float4 dirInnerCos;
    float4 outerRadiusShadowVol;
};

struct GpuFroxelUniforms
{
    column_major float4x4 prevViewProj;
    float4 camEyeFov;          // xyz = eye, w = fovTanHalf
    float4 camForwardAspect;   // xyz = fwd, w = aspect
    float4 camRightNear;       // xyz = right, w = zNear
    float4 camUpFar;           // xyz = up, w = zFar
    float4 sunDirLux;          // xyz = toSun, w = sunIntensity
    float4 sunColorBaseSigma;  // xyz = sunColor, w = baseFogDensity
    float4 heightAnisoSky;     // x = heightFalloff, y = phaseG, z = skyIntensity, w = temporalBlend
    uint4 counts;              // x = width, y = height, z = volumeCount | (lightCount << 8), w = frameIdx | (bgraSwizzle << 16)
};

static const uint FROXEL_W = 80u;
static const uint FROXEL_H = 45u;
static const uint FROXEL_D = 48u;
static const float PI = 3.14159265359;

[[vk::binding(0, 0)]]
StructuredBuffer<GpuFroxelUniforms> gFroxelUni;

[[vk::binding(1, 0)]]
StructuredBuffer<GpuFogVolume> gFogVolumes;

[[vk::binding(2, 0)]]
StructuredBuffer<GpuPunctualLight> gLights;

[[vk::binding(3, 0)]]
StructuredBuffer<float4> gFroxelHistoryIn;

[[vk::binding(4, 0)]]
RWStructuredBuffer<float4> gFroxelScatterOut;

[[vk::binding(5, 0)]]
RWStructuredBuffer<float4> gFroxelIntegrated;

[[vk::binding(6, 0)]]
StructuredBuffer<uint> gSceneDepthBits;

[[vk::binding(7, 0)]]
RWStructuredBuffer<uint> gFinalRgba;

#ifdef MONOROK_FROXEL_RT
[[vk::binding(8, 0)]]
RaytracingAccelerationStructure gFroxelSceneTlas;
#endif

uint froxelLinearIdx(uint fx, uint fy, uint fz)
{
    return (fz * FROXEL_H + fy) * FROXEL_W + fx;
}

float froxelSliceDepth(uint fz, float jitter01, float zNear, float zFar)
{
    float s = (float(fz) + jitter01) / float(FROXEL_D);
    return zNear * pow(max(zFar / max(zNear, 0.05), 1.01), s);
}

float hgPhase(float cosTheta, float g)
{
    float g2 = g * g;
    float denom = max(1.0 + g2 - 2.0 * g * cosTheta, 1e-3);
    return (1.0 - g2) / (4.0 * PI * denom * sqrt(denom));
}

float evalSpotConeWeight(GpuPunctualLight pl, float3 toLightUnit)
{
    if (pl.dirInnerCos.w >= -1.0)
    {
        float dirLen2 = dot(pl.dirInnerCos.xyz, pl.dirInnerCos.xyz);
        if (dirLen2 > 1e-8)
        {
            float3 spotDir = pl.dirInnerCos.xyz * rsqrt(dirLen2);
            float cosAngle = dot(-toLightUnit, spotDir);
            float outerCos = pl.outerRadiusShadowVol.x;
            float innerCos = max(outerCos + 1e-4, pl.dirInnerCos.w);
            float cone = clamp((cosAngle - outerCos) / (innerCos - outerCos), 0.0, 1.0);
            return cone * cone;
        }
    }
    return 1.0;
}

float4 evaluateFroxelCell(uint3 tid, bool useRtShadows)
{
    GpuFroxelUniforms u = gFroxelUni[0];
    uint frameIdx = u.counts.w & 0xFFFFu;
    float jitter = frac(52.9829189 * frac(0.06711056 * float(tid.x + frameIdx * 7u) + 0.00583715 * float(tid.y + tid.z * 13u)));

    float zNear = max(u.camRightNear.w, 0.15);
    float zFar = max(u.camUpFar.w, zNear + 4.0);
    float camZ = froxelSliceDepth(tid.z, jitter, zNear, zFar);

    float sx = ((float(tid.x) + 0.5) / float(FROXEL_W)) * 2.0 - 1.0;
    float sy = 1.0 - ((float(tid.y) + 0.5) / float(FROXEL_H)) * 2.0;
    float3 worldPos = u.camEyeFov.xyz
        + u.camForwardAspect.xyz * camZ
        + u.camRightNear.xyz * (sx * u.camEyeFov.w * u.camForwardAspect.w * camZ)
        + u.camUpFar.xyz * (sy * u.camEyeFov.w * camZ);
    float3 viewVec = worldPos - u.camEyeFov.xyz;
    float viewLen2 = dot(viewVec, viewVec);
    float3 viewDir = (viewLen2 > 1e-8) ? (viewVec * rsqrt(viewLen2)) : u.camForwardAspect.xyz;

    float sigmaT = max(0.0, u.sunColorBaseSigma.w) * exp(-max(0.0, u.heightAnisoSky.x) * max(0.0, worldPos.y));
    float3 scatterAlbedo = float3(0.82, 0.86, 0.92) * sigmaT;
    float3 emissiveScatter = float3(0.0, 0.0, 0.0);
    float effG = clamp(u.heightAnisoSky.y, -0.85, 0.85);

    uint volCount = min(u.counts.z & 0xFFu, 64u);
    for (uint vi = 0u; vi < volCount; ++vi)
    {
        GpuFogVolume fv = gFogVolumes[vi];
        float3 rel = worldPos - fv.centerRadius.xyz;
        float weight = 0.0;
        if (fv.halfExtentsShape.w < 0.5)
        {
            float r = max(fv.centerRadius.w, 0.05);
            float d = length(rel);
            weight = 1.0 - smoothstep(r * 0.45, r, d);
        }
        else
        {
            float3 q = abs(rel) - max(fv.halfExtentsShape.xyz, float3(0.05, 0.05, 0.05));
            float outDist = length(max(q, float3(0.0, 0.0, 0.0)));
            float soft = max(fv.centerRadius.w, 0.25);
            weight = 1.0 - smoothstep(0.0, soft, outDist);
        }
        if (weight > 1e-4)
        {
            float vSigma = max(0.0, fv.albedoDensity.w) * weight;
            sigmaT += vSigma;
            scatterAlbedo += fv.albedoDensity.xyz * vSigma;
            emissiveScatter += fv.emissiveAnisotropy.xyz * weight;
            effG = lerp(effG, clamp(fv.emissiveAnisotropy.w, -0.85, 0.85), clamp(weight, 0.0, 1.0));
        }
    }

    float3 inScatter = emissiveScatter;
    if (sigmaT > 1e-6)
    {
        float sunLen2 = dot(u.sunDirLux.xyz, u.sunDirLux.xyz);
        float3 toSun = (sunLen2 > 1e-8) ? (u.sunDirLux.xyz * rsqrt(sunLen2)) : float3(0.0, 1.0, 0.0);
        float sunVis = 1.0;
#ifdef MONOROK_FROXEL_RT
        if (useRtShadows && u.sunDirLux.w > 0.005)
        {
            RayDesc sRay;
            sRay.Origin = worldPos;
            sRay.Direction = toSun;
            sRay.TMin = 0.05;
            sRay.TMax = 120.0;
            RayQuery<RAY_FLAG_CULL_NON_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> rqSun;
            rqSun.TraceRayInline(
                gFroxelSceneTlas,
                RAY_FLAG_CULL_NON_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH,
                0x02u,
                sRay
            );
            while (rqSun.Proceed()) {}
            sunVis = (rqSun.CommittedStatus() == COMMITTED_NOTHING) ? 1.0 : 0.0;
        }
#endif
        float sunPhase = hgPhase(dot(viewDir, toSun), effG);
        float3 incident = u.sunColorBaseSigma.xyz * (u.sunDirLux.w * sunPhase * sunVis)
            + float3(0.20, 0.28, 0.42) * (u.heightAnisoSky.z * (0.25 / PI) * (0.35 + 0.65 * sunVis));

        uint lightCount = min((u.counts.z >> 8u) & 0xFFu, 64u);
        for (uint li = 0u; li < lightCount; ++li)
        {
            GpuPunctualLight pl = gLights[li];
            float volWeight = max(0.0, pl.outerRadiusShadowVol.w);
            if (volWeight <= 1e-4)
            {
                continue;
            }
            float3 toL = pl.posRange.xyz - worldPos;
            float d2 = dot(toL, toL);
            float range = max(pl.posRange.w, 0.1);
            if (d2 < range * range)
            {
                float d = sqrt(max(d2, 1e-4));
                float3 L = toL / d;
                float spotMask = evalSpotConeWeight(pl, L);
                if (spotMask <= 1e-4)
                {
                    continue;
                }
                float r2 = (d * d) / (range * range);
                float win = max(0.0, 1.0 - r2 * r2);
                float att = (win * win) / (d2 + 0.35);
                float lVis = 1.0;
#ifdef MONOROK_FROXEL_RT
                if (useRtShadows && pl.outerRadiusShadowVol.z > 0.5 && d > 0.08)
                {
                    RayDesc lRay;
                    lRay.Origin = worldPos;
                    lRay.Direction = L;
                    lRay.TMin = 0.04;
                    lRay.TMax = max(0.05, d - max(0.04, pl.outerRadiusShadowVol.y));
                    RayQuery<RAY_FLAG_CULL_NON_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> rqL;
                    rqL.TraceRayInline(
                        gFroxelSceneTlas,
                        RAY_FLAG_CULL_NON_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH,
                        0x02u,
                        lRay
                    );
                    while (rqL.Proceed()) {}
                    lVis = (rqL.CommittedStatus() == COMMITTED_NOTHING) ? 1.0 : 0.0;
                }
#endif
                float ph = hgPhase(dot(viewDir, L), effG * 0.7);
                incident += pl.colorIntensity.xyz * (pl.colorIntensity.w * att * spotMask * volWeight * ph * lVis);
            }
        }
        inScatter += scatterAlbedo * incident;
    }

    float4 currentSample = float4(inScatter, sigmaT);
    float tempBlend = clamp(u.heightAnisoSky.w, 0.0, 0.92);
    if (tempBlend > 0.01)
    {
        // Use unjittered slice center depth consistently across X, Y, and Z for exact temporal reprojection!
        float unjitterZ = froxelSliceDepth(tid.z, 0.5, zNear, zFar);
        float3 unjitterPos = u.camEyeFov.xyz
            + u.camForwardAspect.xyz * unjitterZ
            + u.camRightNear.xyz * (sx * u.camEyeFov.w * u.camForwardAspect.w * unjitterZ)
            + u.camUpFar.xyz * (sy * u.camEyeFov.w * unjitterZ);
        float4 prevClip = mul(u.prevViewProj, float4(unjitterPos, 1.0));
        if (prevClip.w > zNear)
        {
            float2 prevUv = float2(prevClip.x / prevClip.w * 0.5 + 0.5, 0.5 - prevClip.y / prevClip.w * 0.5);
            float prevS = log(max(prevClip.w, zNear) / zNear) / log(zFar / zNear);
            if (prevUv.x >= 0.0 && prevUv.x < 1.0 && prevUv.y >= 0.0 && prevUv.y < 1.0 && prevS >= 0.0 && prevS < 1.0)
            {
                uint pfx = min(uint(prevUv.x * float(FROXEL_W)), FROXEL_W - 1u);
                uint pfy = min(uint(prevUv.y * float(FROXEL_H)), FROXEL_H - 1u);
                uint pfz = min(uint(prevS * float(FROXEL_D)), FROXEL_D - 1u);
                float4 hist = gFroxelHistoryIn[froxelLinearIdx(pfx, pfy, pfz)];
                currentSample = lerp(currentSample, hist, tempBlend);
            }
        }
    }

    return currentSample;
}

#ifdef MONOROK_FROXEL_RT
[shader("compute")]
[numthreads(8, 8, 1)]
void csInjectAndTemporalFroxelFogRt(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= FROXEL_W || tid.y >= FROXEL_H || tid.z >= FROXEL_D)
    {
        return;
    }
    gFroxelScatterOut[froxelLinearIdx(tid.x, tid.y, tid.z)] = evaluateFroxelCell(tid, true);
}
#else
[shader("compute")]
[numthreads(8, 8, 1)]
void csInjectAndTemporalFroxelFog(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= FROXEL_W || tid.y >= FROXEL_H || tid.z >= FROXEL_D)
    {
        return;
    }
    gFroxelScatterOut[froxelLinearIdx(tid.x, tid.y, tid.z)] = evaluateFroxelCell(tid, false);
}
#endif

[shader("compute")]
[numthreads(8, 8, 1)]
void csMarchFroxelRayTransmittance(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= FROXEL_W || tid.y >= FROXEL_H)
    {
        return;
    }

    GpuFroxelUniforms u = gFroxelUni[0];
    float zNear = max(u.camRightNear.w, 0.15);
    float zFar = max(u.camUpFar.w, zNear + 4.0);

    float3 accumScatter = float3(0.0, 0.0, 0.0);
    float transmittance = 1.0;
    float prevZ = zNear;

    for (uint fz = 0u; fz < FROXEL_D; ++fz)
    {
        float nextZ = froxelSliceDepth(fz + 1u, 0.0, zNear, zFar);
        float ds = max(nextZ - prevZ, 0.01);
        prevZ = nextZ;

        uint idx = froxelLinearIdx(tid.x, tid.y, fz);
        float4 sc = gFroxelScatterOut[idx];
        float sigmaT = max(sc.w, 0.0);
        float stepTrans = exp(-sigmaT * ds);
        float3 sliceInteg = (sigmaT > 1e-5)
            ? (sc.xyz * ((1.0 - stepTrans) / sigmaT))
            : (sc.xyz * ds);
        accumScatter += transmittance * sliceInteg;
        transmittance *= stepTrans;
        gFroxelIntegrated[idx] = float4(accumScatter, transmittance);
    }
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csCompositeFroxelAerialPerspective(uint3 tid : SV_DispatchThreadID)
{
    GpuFroxelUniforms u = gFroxelUni[0];
    uint px = tid.x;
    uint py = tid.y;
    if (px >= u.counts.x || py >= u.counts.y)
    {
        return;
    }

    uint flatIdx = py * u.counts.x + px;
    uint dBits = gSceneDepthBits[flatIdx];
    float zNear = max(u.camRightNear.w, 0.15);
    float zFar = max(u.camUpFar.w, zNear + 4.0);
    float camZ = (dBits > 0u) ? min(1.0 / max(asfloat(dBits), 1e-6), zFar) : zFar;
    if (camZ <= zNear)
    {
        return;
    }

    float2 uv = (float2(float(px), float(py)) + 0.5) / float2(float(u.counts.x), float(u.counts.y));
    float sliceF = clamp((log(camZ / zNear) / log(zFar / zNear)) * float(FROXEL_D) - 0.5, 0.0, float(FROXEL_D - 1u));
    float2 fCoord = clamp(uv * float2(float(FROXEL_W), float(FROXEL_H)) - 0.5, float2(0.0, 0.0), float2(float(FROXEL_W - 1u), float(FROXEL_H - 1u)));

    uint x0 = uint(floor(fCoord.x));
    uint y0 = uint(floor(fCoord.y));
    uint z0 = uint(floor(sliceF));
    uint x1 = min(x0 + 1u, FROXEL_W - 1u);
    uint y1 = min(y0 + 1u, FROXEL_H - 1u);
    uint z1 = min(z0 + 1u, FROXEL_D - 1u);
    float3 f = float3(fCoord.x - float(x0), fCoord.y - float(y0), sliceF - float(z0));

    float4 c000 = gFroxelIntegrated[froxelLinearIdx(x0, y0, z0)];
    float4 c100 = gFroxelIntegrated[froxelLinearIdx(x1, y0, z0)];
    float4 c010 = gFroxelIntegrated[froxelLinearIdx(x0, y1, z0)];
    float4 c110 = gFroxelIntegrated[froxelLinearIdx(x1, y1, z0)];
    float4 c001 = gFroxelIntegrated[froxelLinearIdx(x0, y0, z1)];
    float4 c101 = gFroxelIntegrated[froxelLinearIdx(x1, y0, z1)];
    float4 c011 = gFroxelIntegrated[froxelLinearIdx(x0, y1, z1)];
    float4 c111 = gFroxelIntegrated[froxelLinearIdx(x1, y1, z1)];

    float4 c00 = lerp(c000, c100, f.x);
    float4 c10 = lerp(c010, c110, f.x);
    float4 c01 = lerp(c001, c101, f.x);
    float4 c11 = lerp(c011, c111, f.x);
    float4 fog = lerp(lerp(c00, c10, f.y), lerp(c01, c11, f.y), f.z);

    bool bgra = ((u.counts.w >> 16u) & 1u) != 0u;
    uint packed = gFinalRgba[flatIdx];
    float3 srgb = bgra
        ? float3(float((packed >> 16u) & 0xFFu), float((packed >> 8u) & 0xFFu), float(packed & 0xFFu)) * (1.0 / 255.0)
        : float3(float(packed & 0xFFu), float((packed >> 8u) & 0xFFu), float((packed >> 16u) & 0xFFu)) * (1.0 / 255.0);
    // Avoid double-Reinhard tonemapping on already display-mapped pixels:
    // composite in linear display-referred space and gently roll off only the added fog in-scatter!
    float3 lin = pow(max(clamp(srgb, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0)), float3(1e-6, 1e-6, 1e-6)), float3(2.2, 2.2, 2.2));
    float3 mappedScatter = max(fog.xyz, float3(0.0, 0.0, 0.0));
    mappedScatter = mappedScatter / (float3(1.0, 1.0, 1.0) + mappedScatter);
    float3 outLin = clamp(lin * clamp(fog.w, 0.0, 1.0) + mappedScatter, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));
    float3 outSrgb = pow(max(outLin, float3(1e-6, 1e-6, 1e-6)), float3(1.0 / 2.2, 1.0 / 2.2, 1.0 / 2.2));

    uint r8 = uint(clamp(outSrgb.x * 255.0 + 0.5, 0.0, 255.0));
    uint g8 = uint(clamp(outSrgb.y * 255.0 + 0.5, 0.0, 255.0));
    uint b8 = uint(clamp(outSrgb.z * 255.0 + 0.5, 0.0, 255.0));
    gFinalRgba[flatIdx] = bgra
        ? (b8 | (g8 << 8u) | (r8 << 16u) | 0xFF000000u)
        : (r8 | (g8 << 8u) | (b8 << 16u) | 0xFF000000u);
}
