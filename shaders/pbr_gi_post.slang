// Monorok Engine v8.0 — Modular Hardware Ray-Tracing, Photon Caustics, ReSTIR GI,
// Cascaded SHARC, ReBLUR Specular, Unified 64×32 Sky LUT, Split Temporal/À-Trous SVGF,
// 5-Mip Dual-Kawase HDR Bloom & Pre-Tonemap Froxel Volumetrics Entry-Point Hub
//
// Entry points:
//   0. `csEmitCausticPhotons`               : `4,096`-ray Light-Space Snell Refractive & Specular Caustics (`modules/rt_lighting.slang`).
//   1. `csBuildClusteredLightGrid`          : `16×9×24` 3D Clustered Light Frustum Grid (`modules/rt_lighting.slang`).
//   2. `csGenerateSkyLut`                   : Unified `64×32` Equirectangular Physical Sky LUT (`modules/sky_atmosphere.slang`).
//   3. `csPrimaryReStirGiVolumetrics`       : `[numthreads(8, 8, 1)]` Primary RT + Exact `CommittedObjectToWorld3x4`
//                                             Ray-Differentials + Specular AA + Steep Parallax + Voronoi Rain Puddles +
//                                             Contact-Hardening Soft Shadows + ReSTIR GI + Cascaded SHARC.
//   4. `csBuildLuminanceHistogram`          : `[numthreads(16, 16, 1)]` 256-bin HDR log-luminance histogram (`modules/svgf_post.slang`).
//   5. `csResolveLuminanceHistogram`        : `[numthreads(256, 1, 1)]` outlier-trimmed auto-exposure (`modules/svgf_post.slang`).
//   6. `csSvgfTemporalReproject`            : `[numthreads(8, 8, 1)]` Split 1-sample/thread temporal reprojection (`modules/svgf_post.slang`).
//   7. `csSvgfAtrousWavelet`                : `[numthreads(8, 8, 1)]` `16×16` LDS Stride-2 À-Trous Wavelet (`modules/svgf_post.slang`).
//   8. `csBloomDownsampleKaris`             : `[numthreads(8, 8, 1)]` Karis-averaged 13-tap HDR bloom downsample (`modules/svgf_post.slang`).
//   9. `csBloomUpsampleDualKawase`          : `[numthreads(8, 8, 1)]` 9-tap Dual-Kawase tent HDR bloom upsample (`modules/svgf_post.slang`).
//  10. `csSvgfTemporalAndCinematicPost`     : `[numthreads(8, 8, 1)]` `12×12` LDS Stride-1 À-Trous + Linear HDR Froxel Fog +
//                                             Dual-Kawase Bloom + AgX/ACES Tonemap & Film Post (`modules/svgf_post.slang`).

#include "modules/shared_pod.slang"
#include "modules/tonemap_agx.slang"
#include "modules/gbuffer_packing.slang"
#include "modules/bsdf_disney.slang"

// ============================================================================
// Pass 0 & Pass 1 Shared Descriptor Set (`rt_bindings` 0..=21)
// ============================================================================

[[vk::binding(0, 0)]]
RaytracingAccelerationStructure gSceneTlas;

[[vk::binding(1, 0)]]
StructuredBuffer<GpuFrameUniforms> gUniforms;

[[vk::binding(2, 0)]]
RWStructuredBuffer<GpuGbufferSample> gGbufferOut;

[[vk::binding(3, 0)]]
StructuredBuffer<GpuRtPackedVertex> gVertices;

[[vk::binding(4, 0)]]
StructuredBuffer<uint4> gTriangles;

[[vk::binding(5, 0)]]
StructuredBuffer<GpuRtInstanceMeta> gInstances;

[[vk::binding(6, 0)]]
StructuredBuffer<GpuMaterial> gMaterials;

[[vk::binding(7, 0)]]
StructuredBuffer<GpuPunctualLight> gLights;

[[vk::binding(8, 0)]]
RWStructuredBuffer<float4> gRadianceCache;

[[vk::binding(9, 0)]]
Texture2D<float4> gPbrAtlas;

[[vk::binding(10, 0)]]
SamplerState gLinearSampler;

[[vk::binding(11, 0)]]
RWStructuredBuffer<uint> gCausticPhotons;

[[vk::binding(12, 0)]]
StructuredBuffer<GpuGiReservoir> gReservoirIn;

[[vk::binding(13, 0)]]
RWStructuredBuffer<GpuGiReservoir> gReservoirOut;

[[vk::binding(14, 0)]]
StructuredBuffer<GpuPhysicsSurfaceStamp> gSurfaceStamps;

[[vk::binding(15, 0)]]
Texture2DArray<float4> gHiResPbrArray;

[[vk::binding(16, 0)]]
Texture2D<float4> gSkyCubemapStripA;

[[vk::binding(17, 0)]]
Texture2D<float4> gSkyCubemapStripB;

[[vk::binding(18, 0)]]
Texture2D<float4> gSkyCloudsTex;

[[vk::binding(19, 0)]]
Texture2D<float4> gBindlessTextures[2048];

[[vk::binding(20, 0)]]
RWStructuredBuffer<uint> gClusteredLightGrid;

[[vk::binding(21, 0)]]
RWStructuredBuffer<float4> gSkyLut;

#include "modules/sky_atmosphere.slang"
#include "modules/material_eval.slang"
#include "modules/rt_lighting.slang"
#include "modules/volumetrics_precip.slang"

groupshared uint gsTileBranchFlags;

// ============================================================================
// Pass 1: `[numthreads(8, 8, 1)]` 2D-Tiled Primary RT + Spectral + ReSTIR GI + SHARC
// ============================================================================
[shader("compute")]
[numthreads(8, 8, 1)]
void csPrimaryReStirGiVolumetrics(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint groupIndex : SV_GroupIndex
)
{
    if (groupIndex == 0u)
    {
        gsTileBranchFlags = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    GpuFrameUniforms u = gUniforms[0];
    uint width = u.countsAndFlags.x;
    uint height = u.countsAndFlags.y;
    uint px = dispatchThreadId.x;
    uint py = dispatchThreadId.y;
    bool inBounds = (px < width && py < height);
    uint idx = py * width + px;

    uint lightCount = u.countsAndFlags.z & 0x03FFu;
    uint stampCount = min((u.countsAndFlags.z >> 10u) & 0x3Fu, 32u);
    uint frameIdx = (u.countsAndFlags.z >> 16u) & 0xFFFFu;
    uint flags = u.countsAndFlags.w & 0xFFFFu;
    uint weatherMode = (flags >> 6u) & 7u;
    float weatherInt = float((flags >> 9u) & 0x7Fu) / 127.0;
    uint tilePx = max(32u, (u.countsAndFlags.w >> 16u) & 0x7FFFu);
    float timeSec = u.cameraUpTime.w;
    uint skyFlags = decodeSkyFlags(u.skyParams0.w);
    bool froxelHdrActive = (skyFlags & SKY_FLAG_FROXEL_HDR_ACTIVE) != 0u;

    uint texW = 64u;
    uint texH = 64u;
    gPbrAtlas.GetDimensions(texW, texH);

    uint rngSeed = pcgHash(idx ^ pcgHash(frameIdx * 9781u + 1u));

    float2 jitter = float2(0.0, 0.0);
    if ((flags & 32u) != 0u)
    {
        uint hIdx = (frameIdx % 16u) + 1u;
        jitter = float2(haltonSeq(hIdx, 2u) - 0.5, haltonSeq(hIdx, 3u) - 0.5);
    }

    float3 camEye = u.cameraEyeFov.xyz;
    float fovTan = u.cameraEyeFov.w;
    float aspect = u.cameraForwardAspect.w;
    float3 camFwdUnit = safeNormalize3(u.cameraForwardAspect.xyz, float3(0.0, 0.0, -1.0));
    float ndcX = (2.0 * ((float(min(px, max(width, 1u) - 1u)) + 0.5 + jitter.x) / max(float(width), 1.0)) - 1.0) * aspect;
    float ndcY = 1.0 - 2.0 * ((float(min(py, max(height, 1u) - 1u)) + 0.5 + jitter.y) / max(float(height), 1.0));
    float3 rayDir = safeNormalize3(
        u.cameraForwardAspect.xyz + u.cameraRightExposure.xyz * (ndcX * fovTan) + u.cameraUpTime.xyz * (ndcY * fovTan),
        camFwdUnit
    );

    float3 toSun = safeNormalize3(u.sunDirLux.xyz, float3(0.0, 1.0, 0.0));
    float3 sunSkyColor = u.sunColorFogDensity.xyz;
    float lightningFlash = lightningFlashEnvelope(timeSec, weatherMode, weatherInt);
    float overcastSunDamp = (weatherMode >= 2u) ? (1.0 - weatherInt * 0.72) : 1.0;
    float baseSunScale = max(0.0, u.sunDirLux.w * overcastSunDamp);
    float flashLightRad = lightningFlash * 0.85;
    float sunScale = baseSunScale + flashLightRad;
    float3 toDirLight = toSun;
    if (lightningFlash > 0.01 && dot(u.lightningParams.xyz, u.lightningParams.xyz) > 0.01)
    {
        float3 boltDir = safeNormalize3(u.lightningParams.xyz, toSun);
        float3 boltLightDir = safeNormalize3(float3(boltDir.x, max(boltDir.y, 0.18), boltDir.z), toSun);
        float flashWeight = clamp(flashLightRad / max(baseSunScale + flashLightRad, 0.05), 0.0, 0.96);
        toDirLight = safeNormalize3(lerp(toSun, boltLightDir, flashWeight), toSun);
    }
    float3 sunColor = lerp(
        sunSkyColor,
        float3(0.72, 0.85, 1.0),
        clamp(lightningFlash * 0.38, 0.0, 0.92)
    );
    float skyIntensity = max(0.05, u.fogParams.w);

    RayDesc primaryRay;
    primaryRay.Origin = camEye;
    primaryRay.Direction = rayDir;
    primaryRay.TMin = 0.004;
    primaryRay.TMax = 450.0;

    RayQuery<RAY_FLAG_NONE> rqPrimary;
    bool hitPrimaryTri = false;
    if (inBounds)
    {
        rqPrimary.TraceRayInline(gSceneTlas, RAY_FLAG_NONE, 0x01u, primaryRay);
        uint candChecksPrimary = 0u;
        while (rqPrimary.Proceed())
        {
            if (rqPrimary.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE && candChecksPrimary < 16u)
            {
                candChecksPrimary += 1u;
                if (evalAlphaCutoutPassesEx(
                        rqPrimary.CandidateInstanceID(),
                        rqPrimary.CandidatePrimitiveIndex(),
                        rqPrimary.CandidateTriangleBarycentrics(),
                        rqPrimary.CandidateObjectToWorld3x4(),
                        texW,
                        tilePx
                    ))
                {
                    rqPrimary.CommitNonOpaqueTriangleHit();
                }
            }
        }
        hitPrimaryTri = (rqPrimary.CommittedStatus() == COMMITTED_TRIANGLE_HIT);
        if (hitPrimaryTri)
        {
            uint cInst = rqPrimary.CommittedInstanceID();
            GpuMaterial cMat = gMaterials[gInstances[cInst].materialIndex];
            uint dummyBits = 0u;
            InterlockedOr(gsTileBranchFlags, isDielectricGlass(cMat) ? 3u : 5u, dummyBits);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (!inBounds)
    {
        return;
    }
    uint tileBranchFlags = gsTileBranchFlags;

    float3 finalRadiance = float3(0.0, 0.0, 0.0);
    float hitDist = 450.0;
    float3 outNormal = -rayDir;
    float outRough = 1.0;
    float3 reprojectionWorldPos = camEye + rayDir * 450.0;
    float hitMask = 0.0;
    float3 surfaceAlbedo = float3(1.0, 1.0, 1.0);
    float3 primaryWallIncident = float3(0.0, 0.0, 0.0);
    float3 primaryHitGeomN = float3(0.0, 1.0, 0.0);
    float opaqueRoughMod = 0.0;

    GpuGiReservoir nextReservoir;
    nextReservoir.irrAndM = float4(0.0, 0.0, 0.0, 0.0);
    nextReservoir.depthAndNormal = float4(450.0, 0.0, 1.0, 0.0);

    if ((tileBranchFlags & 1u) != 0u && hitPrimaryTri)
    {
        hitMask = 1.0;
        hitDist = rqPrimary.CommittedRayT();
        float3 hitPos = camEye + rayDir * hitDist;

        uint instIdx = rqPrimary.CommittedInstanceID();
        uint primIdx = rqPrimary.CommittedPrimitiveIndex();
        float2 bary = rqPrimary.CommittedTriangleBarycentrics();
        float b0 = 1.0 - bary.x - bary.y;

        GpuRtInstanceMeta meta = gInstances[instIdx];
        uint4 tri = gTriangles[meta.firstTriangle + primIdx];
        GpuRtPackedVertex v0 = gVertices[tri.x];
        GpuRtPackedVertex v1 = gVertices[tri.y];
        GpuRtPackedVertex v2 = gVertices[tri.z];

        float3 localPrevPos = v0.prevPosition * b0 + v1.prevPosition * bary.x + v2.prevPosition * bary.y;
        float3 prevSurfaceWorldPos = float3(
            dot(meta.prevRow0.xyz, localPrevPos) + meta.prevRow0.w,
            dot(meta.prevRow1.xyz, localPrevPos) + meta.prevRow1.w,
            dot(meta.prevRow2.xyz, localPrevPos) + meta.prevRow2.w
        );
        reprojectionWorldPos = prevSurfaceWorldPos;

        // Hardware `CommittedObjectToWorld3x4()` for exact world-space edges, tangents, and ray differentials!
        float3x4 objToWorld = rqPrimary.CommittedObjectToWorld3x4();
        float3 dp1 = v1.position - v0.position;
        float3 dp2 = v2.position - v0.position;
        float3 e1 = mul(objToWorld, float4(dp1, 0.0));
        float3 e2 = mul(objToWorld, float4(dp2, 0.0));

        float3 e1CrossE2 = cross(e1, e2);
        GpuMaterial mat = gMaterials[meta.materialIndex];
        bool isFoliage = isFoliageMaterial(mat);
        float3 nGeom = interpolateWorldNormal(instIdx, primIdx, bary);
        float3 nFace = safeNormalize3(e1CrossE2, nGeom);
        if (dot(nFace, -rayDir) < 0.0)
        {
            nFace = -nFace;
        }
        if (isFoliage)
        {
            if (nGeom.y < -0.15)
            {
                nGeom = -nGeom;
            }
            nGeom = safeNormalize3(lerp(nGeom, float3(0.0, 1.0, 0.0), 0.28), float3(0.0, 1.0, 0.0));
        }
        else
        {
            if (dot(nGeom, nFace) < 0.0)
            {
                nGeom = -nGeom;
            }
            float geomViewDot = dot(nGeom, -rayDir);
            if (geomViewDot < 0.02)
            {
                nGeom = safeNormalize3(nGeom + (-rayDir) * (0.02 - geomViewDot), nFace);
            }
        }

        float uvScale = max(0.05, mat.roughUvCutoffCoat.y);
        float2 uv = (float2(v0.u, v0.v) * b0 + float2(v1.u, v1.v) * bary.x + float2(v2.u, v2.v) * bary.y) * uvScale;
        float2 foliageWindUv = evalFoliageWindUvOffset(mat, hitPos, uv, timeSec);
        uv += foliageWindUv;
        primaryHitGeomN = nGeom;

        float3 refUp = (abs(nGeom.y) < 0.98) ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
        float3 tangent = safeNormalize3(cross(refUp, nGeom), float3(1.0, 0.0, 0.0));
        float3 bitangent = cross(nGeom, tangent);
        float2 duv1 = float2(v1.u - v0.u, v1.v - v0.v);
        float2 duv2 = float2(v2.u - v0.u, v2.v - v0.v);
        float uvDet = duv1.x * duv2.y - duv1.y * duv2.x;
        if (abs(uvDet) > 1e-8)
        {
            float invSign = (uvDet >= 0.0) ? 1.0 : -1.0;
            float3 tWorld = (e1 * duv2.y - e2 * duv1.y) * invSign;
            float3 bWorld = (e2 * duv1.x - e1 * duv2.x) * invSign;
            float3 tOrtho = tWorld - nGeom * dot(nGeom, tWorld);
            if (dot(tOrtho, tOrtho) > 1e-10)
            {
                tangent = normalize(tOrtho);
                float handedness = (dot(cross(nGeom, tangent), bWorld) < 0.0) ? -1.0 : 1.0;
                bitangent = cross(nGeom, tangent) * handedness;
            }
        }

        float pxStepX = (2.0 * fovTan * aspect) / max(float(width), 64.0);
        float pxStepY = (2.0 * fovTan) / max(float(height), 64.0);
        float3 rxVec = u.cameraRightExposure.xyz * (hitDist * pxStepX);
        float3 ryVec = -u.cameraUpTime.xyz * (hitDist * pxStepY);
        float denomN = dot(rayDir, nFace);
        float safeDenom = (abs(denomN) > 0.08) ? denomN : ((denomN >= 0.0) ? 0.08 : -0.08);
        float3 dPdx = rxVec - rayDir * (dot(rxVec, nFace) / safeDenom);
        float3 dPdy = ryVec - rayDir * (dot(ryVec, nFace) / safeDenom);
        float area2 = dot(e1CrossE2, e1CrossE2);
        float2 ddxBase = float2(0.0, 0.0);
        float2 ddyBase = float2(0.0, 0.0);
        if (area2 > 1e-12)
        {
            float invArea2 = 0.85 / area2;
            float2 dbDx = float2(dot(cross(dPdx, e2), e1CrossE2), dot(cross(e1, dPdx), e1CrossE2)) * invArea2;
            float2 dbDy = float2(dot(cross(dPdy, e2), e1CrossE2), dot(cross(e1, dPdy), e1CrossE2)) * invArea2;
            ddxBase = duv1 * dbDx.x + duv2 * dbDx.y;
            ddyBase = duv1 * dbDy.x + duv2 * dbDy.y;
        }
        float2 ddxUv = clamp(ddxBase * uvScale, float2(-0.25, -0.25), float2(0.25, 0.25));
        float2 ddyUv = clamp(ddyBase * uvScale, float2(-0.25, -0.25), float2(0.25, 0.25));
        float rayMipLod = clamp(0.5 * log2(max(1.0, max(dot(ddxUv, ddxUv), dot(ddyUv, ddyUv)) * 262144.0)), 0.0, 4.0);

        bool isGlassOrWater = isDielectricGlass(mat);
        if (!isGlassOrWater && !isFoliage && hitDist < 18.0 && mat.splatParams.x < 0.5)
        {
            uv += evalSteepParallaxUvOffset(
                mat.tiles.y, uv, ddxUv, ddyUv, -rayDir, tangent, bitangent, nGeom, hitDist, texW, tilePx
            );
        }

        float4 albedoTex = sampleMaterialTexGrad(mat.tiles.x, uv, ddxUv, ddyUv, texW, tilePx);
        float4 normalTex = sampleMaterialTexGrad(mat.tiles.y, uv, ddxUv, ddyUv, texW, tilePx);
        float4 mrTex = sampleMaterialTexGrad(mat.tiles.z, uv, ddxUv, ddyUv, texW, tilePx);

        // Decode `gPbrAtlas` / `gHiResPbrArray` `UNORM` sRGB albedo into linear light (leaving `*SRGB` bindless linear).
        float3 linearTexAlbedo = decodeAlbedoAtlasSample(albedoTex.xyz, mat.tiles.x);
        float3 albedo = evalTerrainSplatAlbedoGrad(
            mat,
            mat.baseColor.xyz * linearTexAlbedo,
            uv,
            ddxUv,
            ddyUv,
            hitPos,
            dPdx,
            dPdy,
            nGeom,
            texW,
            tilePx
        );
        // Standardized MR modulation (`TILE_NEUTRAL_MR = [255, 128, 128, 255]` => exact 1.0x multiplier!).
        float roughness = clamp(mat.roughUvCutoffCoat.x * (0.4980392 + mrTex.y), 0.03, 1.0);
        float metallic = clamp(mat.emissiveMetallic.w * (0.4980392 + mrTex.z), 0.0, 1.0);
        float clearcoat = clamp(mat.roughUvCutoffCoat.w, 0.0, 1.0);
        float clearcoatRough = clamp(mat.coatRoughSheenSubsurf.x, 0.03, 1.0);
        float sheenRough = clamp(mat.coatRoughSheenSubsurf.y, 0.07, 1.0);
        float sheenInt = max(0.0, mat.coatRoughSheenSubsurf.z);
        float subsurf = isGlassOrWater ? 0.0 : clamp(mat.coatRoughSheenSubsurf.w, 0.0, 1.0);

        float iridescenceInt;
        float filmThickNm;
        float dispersionStr;
        unpackMaterialOptics(mat, iridescenceInt, filmThickNm, dispersionStr);

        float3 nWorld = nGeom;
        float rawNormalLen = 1.0;
        float2 normalDelta = normalTex.xy - float2(0.5019608, 0.5019608);
        if (dot(normalDelta, normalDelta) > 0.00015)
        {
            float3 rawTs = float3(normalDelta * 2.0, max(0.28, normalTex.z * 2.0 - 1.0));
            rawNormalLen = length(rawTs);
            float3 tsNormal = rawTs / max(rawNormalLen, 1e-4);
            nWorld = safeNormalize3(tangent * (tsNormal.x * 0.85) + bitangent * (tsNormal.y * 0.85) + nGeom * tsNormal.z, nGeom);
            if (!isFoliage)
            {
                float viewDot = dot(nWorld, -rayDir);
                if (viewDot < 0.02)
                {
                    nWorld = safeNormalize3(nWorld + (-rayDir) * (0.02 - viewDot), nGeom);
                }
            }
            float3 tReortho = tangent - nWorld * dot(nWorld, tangent);
            if (dot(tReortho, tReortho) > 1e-8)
            {
                tangent = normalize(tReortho);
                bitangent = cross(nWorld, tangent);
            }
        }

        float triNormalSpread = length(v1.normal - v0.normal) + length(v2.normal - v0.normal);

        // Kaplanyan/Toksvig Specular AA on opaque/coated surfaces (preserves sharp mirrors on flat planes).
        if (!isGlassOrWater)
        {
            roughness = applySpecularAntiAliasing(roughness, nGeom, nWorld, triNormalSpread, rayMipLod, rawNormalLen);
        }

        float snowDepression = 0.0;
        if (!isGlassOrWater)
        {
            evalPhysicsSurfaceCoupling(hitPos, nGeom, weatherMode, stampCount, nWorld, snowDepression);
        }

        // Live Weather + Rain Wetness/Puddle Overrides + Gated `rqWetRoof` (`nGeom.y > -0.15 && hitDist < 90.0`)!
        float rainWetOverride;
        float puddleCovOverride;
        unpackSurfaceWetnessOverrides(u.skyParams0.w, rainWetOverride, puddleCovOverride);
        float effRainStrength = (rainWetOverride >= 0.0)
            ? rainWetOverride
            : ((weatherMode == 3u || weatherMode == 4u) ? weatherInt : 0.0);

        if (effRainStrength > 0.01 && !isGlassOrWater)
        {
            bool exposedToSky = true;
            if (nGeom.y > -0.15 && hitDist < 90.0)
            {
                RayDesc wetRoofRay;
                wetRoofRay.Origin = hitPos + nGeom * 0.05;
                wetRoofRay.Direction = float3(0.0, 1.0, 0.0);
                wetRoofRay.TMin = 0.06;
                wetRoofRay.TMax = 28.0;
                RayQuery<RAY_FLAG_CULL_NON_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> rqWetRoof;
                rqWetRoof.TraceRayInline(
                    gSceneTlas,
                    RAY_FLAG_CULL_NON_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH,
                    0x02u,
                    wetRoofRay
                );
                while (rqWetRoof.Proceed()) {}
                exposedToSky = (rqWetRoof.CommittedStatus() == COMMITTED_NOTHING);
            }
            else if (nGeom.y <= -0.15)
            {
                exposedToSky = false;
            }

            if (exposedToSky)
            {
                evalRainWetnessAndPuddles(
                    hitPos, nGeom, isFoliage, effRainStrength, puddleCovOverride, timeSec,
                    albedo, roughness, metallic, clearcoat, clearcoatRough, nWorld
                );
            }
        }
        else if (weatherMode == 5u && weatherInt > 0.01 && !isGlassOrWater)
        {
            float baseSnow = smoothstep(0.38, 0.82, nWorld.y) * weatherInt;
            float snowMask = baseSnow * (1.0 - snowDepression * 0.82);
            albedo = lerp(albedo, float3(0.93, 0.96, 1.0), snowMask);
            albedo *= (1.0 - baseSnow * snowDepression * 0.30);
            metallic = lerp(metallic, 0.0, snowMask);
            roughness = lerp(roughness, lerp(0.58, 0.18, snowDepression), baseSnow);
            sheenInt = max(sheenInt, 0.45 * snowMask);
            subsurf = max(subsurf, 0.35 * snowMask);
        }

        if (dot(foliageWindUv, foliageWindUv) > 1e-9)
        {
            nWorld = safeNormalize3(nWorld + tangent * (foliageWindUv.x * 5.5) + bitangent * (foliageWindUv.y * 5.5), nGeom);
        }
        bool isWaterSurface = isGlassOrWater && (resolveMaterialIor(mat) < 1.38) && (nGeom.y > 0.65);
        outNormal = (isGlassOrWater && !isWaterSurface) ? nWorld : nGeom;
        outRough = roughness;
        bool isNearViewmodel = hitDist < 0.40;
        float rayBiasDist = isNearViewmodel
            ? max(0.0012, hitDist * 0.004)
            : max(0.016, hitDist * 0.0016);
        float3 rayOriginBias = hitPos + safeNormalize3(nFace * 0.78 + nGeom * 0.22, nFace) * rayBiasDist;

        // ====================================================================
        // Branch A: Dielectric Glass / Animated Water + Cauchy Dispersion
        // ====================================================================
        if ((tileBranchFlags & 2u) != 0u && isGlassOrWater)
        {
            float ior = resolveMaterialIor(mat);
            uint transMask = isWaterSurface ? 0x02u : 0x03u;
            float backOff = max(0.015, hitDist * 0.0015);
            float shoreFade = 1.0;
            float3 beerAbsorption = float3(1.0, 1.0, 1.0);
            bool waterProbeHit = false;
            float3 waterProbePos = hitPos;
            uint waterProbeInst = 0u;
            uint waterProbePrim = 0u;
            float2 waterProbeBary = float2(0.0, 0.0);

            if (isWaterSurface)
            {
                RayDesc waterDepthRay;
                waterDepthRay.Origin = hitPos - rayDir * backOff;
                waterDepthRay.Direction = rayDir;
                waterDepthRay.TMin = 0.0;
                waterDepthRay.TMax = 30.0 + backOff;
                RayQuery<RAY_FLAG_NONE> rqWaterDepth;
                rqWaterDepth.TraceRayInline(gSceneTlas, RAY_FLAG_NONE, transMask, waterDepthRay);
                uint candChecksDepth = 0u;
                while (rqWaterDepth.Proceed())
                {
                    if (rqWaterDepth.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE && candChecksDepth < 16u)
                    {
                        candChecksDepth += 1u;
                        if (evalAlphaCutoutPassesEx(
                                rqWaterDepth.CandidateInstanceID(),
                                rqWaterDepth.CandidatePrimitiveIndex(),
                                rqWaterDepth.CandidateTriangleBarycentrics(),
                                rqWaterDepth.CandidateObjectToWorld3x4(),
                                texW,
                                tilePx
                            ))
                        {
                            rqWaterDepth.CommitNonOpaqueTriangleHit();
                        }
                    }
                }
                if (rqWaterDepth.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
                {
                    waterProbeHit = true;
                    float tBed = max(0.0, rqWaterDepth.CommittedRayT() - backOff);
                    waterProbePos = hitPos + rayDir * tBed;
                    waterProbeInst = rqWaterDepth.CommittedInstanceID();
                    waterProbePrim = rqWaterDepth.CommittedPrimitiveIndex();
                    waterProbeBary = rqWaterDepth.CommittedTriangleBarycentrics();
                    float waterDepth = max(0.0, hitPos.y - waterProbePos.y);
                    shoreFade = smoothstep(0.0, 0.38, waterDepth);
                    float3 sigmaWater = (float3(1.0, 1.0, 1.0) - clamp(albedo, float3(0.01, 0.01, 0.01), float3(1.0, 1.0, 1.0))) * 0.65;
                    beerAbsorption = lerp(float3(1.0, 1.0, 1.0), exp(-sigmaWater * min(tBed, 8.0)), shoreFade);
                }

                float3 nWater = safeNormalize3(lerp(nGeom, nWorld, shoreFade), nGeom);
                float2 wSlope = evalWaterWaveSlope(hitPos.xz, timeSec, hitDist, u.cloudsOffsetPad.zw) * shoreFade;
                nWorld = safeNormalize3(float3(nWater.x - wSlope.x, nWater.y, nWater.z - wSlope.y), nGeom);
                float waterViewDot = dot(nWorld, -rayDir);
                if (waterViewDot < 0.04)
                {
                    nWorld = safeNormalize3(nWorld + (-rayDir) * (0.04 - waterViewDot), nGeom);
                }
            }

            float f0Sqrt = (ior - 1.0) / (ior + 1.0);
            float f0Scalar = f0Sqrt * f0Sqrt;
            float cosI = max(0.0, dot(nWorld, -rayDir));
            float fresnel = clamp(f0Scalar + (1.0 - f0Scalar) * schlickPow5(1.0 - cosI), 0.02, 1.0);
            float3 thinFilmTint = min(
                float3(fresnel, fresnel, fresnel) * evalThinFilmIridescence(cosI, iridescenceInt, filmThickNm),
                float3(1.0, 1.0, 1.0)
            ) / max(fresnel, 1e-4);

            float3 reflDir = reflect(rayDir, nWorld);
            if (isWaterSurface && reflDir.y < 0.01)
            {
                reflDir = safeNormalize3(float3(reflDir.x, 0.01, reflDir.z), float3(0.0, 1.0, 0.0));
            }
            RayDesc gReflRay;
            gReflRay.Origin = rayOriginBias;
            gReflRay.Direction = reflDir;
            gReflRay.TMin = 0.02;
            gReflRay.TMax = 450.0;
            RayQuery<RAY_FLAG_NONE> rqGRefl;
            rqGRefl.TraceRayInline(gSceneTlas, RAY_FLAG_NONE, 0x03u, gReflRay);
            uint candChecksRefl = 0u;
            while (rqGRefl.Proceed())
            {
                if (rqGRefl.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE && candChecksRefl < 16u)
                {
                    candChecksRefl += 1u;
                    if (evalAlphaCutoutPassesEx(
                            rqGRefl.CandidateInstanceID(),
                            rqGRefl.CandidatePrimitiveIndex(),
                            rqGRefl.CandidateTriangleBarycentrics(),
                            rqGRefl.CandidateObjectToWorld3x4(),
                            texW,
                            tilePx
                        ))
                    {
                        rqGRefl.CommitNonOpaqueTriangleHit();
                    }
                }
            }
            float reflDist = (rqGRefl.CommittedStatus() == COMMITTED_TRIANGLE_HIT) ? rqGRefl.CommittedRayT() : 450.0;
            float3 reflRadiance = (rqGRefl.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
                ? shadeSecondaryOrGlassHit(
                    rayOriginBias + reflDir * reflDist,
                    reflDir,
                    rqGRefl.CommittedInstanceID(),
                    rqGRefl.CommittedPrimitiveIndex(),
                    rqGRefl.CommittedTriangleBarycentrics(),
                    camEye, toSun, sunColor, sunScale, skyIntensity, weatherMode, weatherInt, timeSec, lightCount, texW, tilePx, rayMipLod + 1.0, false
                )
                : evalSkyLutOrAnalytic(reflDir, toSun, sunColor, skyIntensity, weatherMode, weatherInt);
            if (u.colorGradeParams.x > 0.0)
            {
                float rFogStart = max(0.0, u.fogColorStart.w);
                float rFogSpan = max(u.colorGradeParams.x - rFogStart, 1.0);
                float rTFog = clamp(((hitDist + reflDist) - rFogStart) / rFogSpan, 0.0, 1.0);
                float rFogAmt = clamp(1.0 - exp(-2.5 * rTFog * (0.45 + 0.55 * rTFog)), 0.0, 0.97);
                float3 rHoriz = evalSkyLutOrAnalytic(
                    safeNormalize3(float3(reflDir.x, max(0.03, reflDir.y * 0.25 + 0.04), reflDir.z), float3(0.0, 0.05, 1.0)),
                    toSun, sunColor, skyIntensity, weatherMode, weatherInt
                );
                float3 rFogCol = (u.fogColorStart.x >= 0.0) ? lerp(u.fogColorStart.xyz, rHoriz, 0.28) : rHoriz;
                reflRadiance = lerp(reflRadiance, rFogCol, rFogAmt);
            }

            float2 roughJit = (roughness > 0.055 && !isWaterSurface)
                ? float2(rand01(rngSeed) - 0.5, rand01(rngSeed) - 0.5) * (roughness * roughness * 0.35)
                : float2(0.0, 0.0);
            float3 nMicro = safeNormalize3(nWorld + tangent * roughJit.x + bitangent * roughJit.y, nWorld);
            float3 refrDir1 = refract(rayDir, nMicro, 1.0 / ior);
            refrDir1 = (dot(refrDir1, refrDir1) < 1e-4) ? reflDir : normalize(refrDir1);

            float3 exitOrigin = hitPos - nGeom * 0.018;
            float3 exitDirG = refrDir1;
            float3 exitDirR = refrDir1;
            float3 exitDirB = refrDir1;
            bool hitClosedGlassExit = false;

            if (isWaterSurface)
            {
                exitOrigin = (shoreFade < 0.25)
                    ? (hitPos - rayDir * backOff)
                    : lerp(hitPos - rayDir * backOff, hitPos + nGeom * 0.002, shoreFade);
                exitDirG = safeNormalize3(lerp(rayDir, refrDir1, shoreFade), rayDir);
                exitDirR = exitDirG;
                exitDirB = exitDirG;
            }
            else
            {
                RayDesc insideRay;
                insideRay.Origin = hitPos - nGeom * 0.018;
                insideRay.Direction = refrDir1;
                insideRay.TMin = 0.015;
                insideRay.TMax = 30.0;
                RayQuery<RAY_FLAG_NONE> rqInside;
                rqInside.TraceRayInline(gSceneTlas, RAY_FLAG_NONE, transMask, insideRay);
                uint candChecksInside = 0u;
                while (rqInside.Proceed())
                {
                    if (rqInside.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE && candChecksInside < 16u)
                    {
                        candChecksInside += 1u;
                        if (evalAlphaCutoutPassesEx(
                                rqInside.CandidateInstanceID(),
                                rqInside.CandidatePrimitiveIndex(),
                                rqInside.CandidateTriangleBarycentrics(),
                                rqInside.CandidateObjectToWorld3x4(),
                                texW,
                                tilePx
                            ))
                        {
                            rqInside.CommitNonOpaqueTriangleHit();
                        }
                    }
                }

                if (rqInside.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
                {
                    float tInside = rqInside.CommittedRayT();
                    float3 exitPos = insideRay.Origin + refrDir1 * tInside;
                    uint exitInst = rqInside.CommittedInstanceID();
                    GpuMaterial exitMat = gMaterials[gInstances[exitInst].materialIndex];
                    if (isDielectricGlass(exitMat))
                    {
                        hitClosedGlassExit = true;
                        float3 sigmaA = (float3(1.0, 1.0, 1.0) - clamp(albedo, float3(0.02, 0.02, 0.02), float3(1.0, 1.0, 1.0))) * 1.65;
                        beerAbsorption = exp(-sigmaA * min(tInside, 6.0));
                        float3 nExit = interpolateWorldNormal(exitInst, rqInside.CommittedPrimitiveIndex(), rqInside.CommittedTriangleBarycentrics());
                        if (dot(nExit, refrDir1) < 0.0)
                        {
                            nExit = -nExit;
                        }
                        float3 candG = refract(refrDir1, -nExit, ior);
                        exitDirG = (dot(candG, candG) < 1e-4) ? reflect(refrDir1, -nExit) : normalize(candG);
                        float dShift = dispersionStr * 0.065;
                        float3 candR = refract(refrDir1, -nExit, max(1.01, ior - dShift));
                        float3 candB = refract(refrDir1, -nExit, min(2.75, ior + dShift));
                        exitDirR = (dot(candR, candR) < 1e-4) ? exitDirG : normalize(candR);
                        exitDirB = (dot(candB, candB) < 1e-4) ? exitDirG : normalize(candB);
                        exitOrigin = exitPos + exitDirG * 0.025;
                    }
                }

                if (!hitClosedGlassExit && ior >= 1.38)
                {
                    float3 panePerturb = (nMicro - nGeom) * 0.05;
                    exitOrigin = hitPos + rayDir * 0.025;
                    exitDirG = safeNormalize3(rayDir + panePerturb, rayDir);
                    exitDirR = exitDirG;
                    exitDirB = exitDirG;
                    beerAbsorption = lerp(float3(1.0, 1.0, 1.0), clamp(albedo, float3(0.05, 0.05, 0.05), float3(1.0, 1.0, 1.0)), 0.35);
                }
            }

            bool transHit = false;
            float3 transHitPos = hitPos;
            float3 transHitDir = exitDirG;
            uint transHitInst = 0u;
            uint transHitPrim = 0u;
            float2 transHitBary = float2(0.0, 0.0);
            if (isWaterSurface && shoreFade < 0.01 && waterProbeHit)
            {
                transHit = true;
                transHitPos = waterProbePos;
                transHitDir = rayDir;
                transHitInst = waterProbeInst;
                transHitPrim = waterProbePrim;
                transHitBary = waterProbeBary;
            }
            else
            {
                RayDesc transRay;
                transRay.Origin = exitOrigin;
                transRay.Direction = exitDirG;
                transRay.TMin = isWaterSurface ? 0.0 : 0.015;
                transRay.TMax = 450.0;
                RayQuery<RAY_FLAG_NONE> rqTrans;
                rqTrans.TraceRayInline(gSceneTlas, RAY_FLAG_NONE, transMask, transRay);
                uint candChecksTrans = 0u;
                while (rqTrans.Proceed())
                {
                    if (rqTrans.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE && candChecksTrans < 16u)
                    {
                        candChecksTrans += 1u;
                        if (evalAlphaCutoutPassesEx(
                                rqTrans.CandidateInstanceID(),
                                rqTrans.CandidatePrimitiveIndex(),
                                rqTrans.CandidateTriangleBarycentrics(),
                                rqTrans.CandidateObjectToWorld3x4(),
                                texW,
                                tilePx
                            ))
                        {
                            rqTrans.CommitNonOpaqueTriangleHit();
                        }
                    }
                }
                if (rqTrans.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
                {
                    transHit = true;
                    transHitPos = exitOrigin + exitDirG * rqTrans.CommittedRayT();
                    transHitDir = exitDirG;
                    transHitInst = rqTrans.CommittedInstanceID();
                    transHitPrim = rqTrans.CommittedPrimitiveIndex();
                    transHitBary = rqTrans.CommittedTriangleBarycentrics();
                }
                else if (isWaterSurface && waterProbeHit)
                {
                    transHit = true;
                    transHitPos = waterProbePos;
                    transHitDir = rayDir;
                    transHitInst = waterProbeInst;
                    transHitPrim = waterProbePrim;
                    transHitBary = waterProbeBary;
                }
            }
            float3 transRadiance = transHit
                ? shadeSecondaryOrGlassHit(
                    transHitPos,
                    transHitDir,
                    transHitInst,
                    transHitPrim,
                    transHitBary,
                    camEye, toSun, sunColor, sunScale, skyIntensity, weatherMode, weatherInt, timeSec, lightCount, texW, tilePx, rayMipLod + 0.5, true
                )
                : evalSkyLutOrAnalytic(exitDirG, toSun, sunColor, skyIntensity, weatherMode, weatherInt);

            if (dispersionStr > 0.02 && dot(exitDirR, exitDirB) < 0.99995)
            {
                RayDesc rayR;
                rayR.Origin = exitOrigin;
                rayR.Direction = exitDirR;
                rayR.TMin = 0.015;
                rayR.TMax = 220.0;
                RayQuery<RAY_FLAG_NONE> rqR;
                rqR.TraceRayInline(gSceneTlas, RAY_FLAG_NONE, 0x03u, rayR);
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
                float3 radR = (rqR.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
                    ? shadeSecondaryHit(
                        exitOrigin + exitDirR * rqR.CommittedRayT(), exitDirR,
                        rqR.CommittedInstanceID(), rqR.CommittedPrimitiveIndex(), rqR.CommittedTriangleBarycentrics(),
                        camEye, toSun, sunColor, sunScale, lightCount, texW, tilePx, rayMipLod + 0.5, false
                    )
                    : evalSkyLutOrAnalytic(exitDirR, toSun, sunColor, skyIntensity, weatherMode, weatherInt);

                RayDesc rayB;
                rayB.Origin = exitOrigin;
                rayB.Direction = exitDirB;
                rayB.TMin = 0.015;
                rayB.TMax = 220.0;
                RayQuery<RAY_FLAG_NONE> rqB;
                rqB.TraceRayInline(gSceneTlas, RAY_FLAG_NONE, 0x03u, rayB);
                uint candChecksB = 0u;
                while (rqB.Proceed())
                {
                    if (rqB.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE && candChecksB < 16u)
                    {
                        candChecksB += 1u;
                        if (evalAlphaCutoutPassesEx(
                                rqB.CandidateInstanceID(),
                                rqB.CandidatePrimitiveIndex(),
                                rqB.CandidateTriangleBarycentrics(),
                                rqB.CandidateObjectToWorld3x4(),
                                texW,
                                tilePx
                            ))
                        {
                            rqB.CommitNonOpaqueTriangleHit();
                        }
                    }
                }
                float3 radB = (rqB.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
                    ? shadeSecondaryHit(
                        exitOrigin + exitDirB * rqB.CommittedRayT(), exitDirB,
                        rqB.CommittedInstanceID(), rqB.CommittedPrimitiveIndex(), rqB.CommittedTriangleBarycentrics(),
                        camEye, toSun, sunColor, sunScale, lightCount, texW, tilePx, rayMipLod + 0.5, false
                    )
                    : evalSkyLutOrAnalytic(exitDirB, toSun, sunColor, skyIntensity, weatherMode, weatherInt);

                transRadiance = float3(radR.x, transRadiance.y, radB.z);
            }

            float3 glassSpec = evalDisneyMultiLobeBsdf(
                nWorld, -rayDir, toDirLight, float3(1.0, 1.0, 1.0), 0.0, max(0.035, roughness),
                1.0, max(0.035, roughness), 0.0, 0.5, 0.0, iridescenceInt, filmThickNm
            ) * sunColor * sunScale;

            float effFresnel = fresnel * shoreFade;
            float transmissionWeight = lerp(1.0, clamp(1.0 - mat.baseColor.w, 0.0, 1.0), shoreFade);
            float wetBedTint = isWaterSurface ? lerp(0.68, 0.88, shoreFade) : 1.0;
            float3 scatterSky = lerp(float3(0.04, 0.05, 0.07), float3(0.16, 0.20, 0.26), clamp(toSun.y * 2.0 + 0.35, 0.0, 1.0))
                * clamp(u.fogParams.w, 0.02, 1.35)
                * (1.0 + clamp(u.colorGradeParams.w, 0.0, 1.0) * 0.45);
            float3 scatterSun = sunColor * (sunScale * max(0.0, dot(nGeom, toDirLight)) * (1.0 / PI));
            float3 waterScatterLight = scatterSky + scatterSun;
            finalRadiance = reflRadiance * effFresnel * thinFilmTint
                + transRadiance * (beerAbsorption * wetBedTint) * (1.0 - effFresnel) * transmissionWeight
                + albedo * waterScatterLight * (1.0 - transmissionWeight) * (0.25 * shoreFade)
                + glassSpec * shoreFade
                + mat.emissiveMetallic.xyz;
            outRough = max(0.03, roughness * 0.5);
        }
        else if ((tileBranchFlags & 4u) != 0u)
        {
            // ================================================================
            // Branch B: Opaque + Thin-Film + Photon Caustics + ReSTIR GI + ReBLUR
            // ================================================================
            surfaceAlbedo = albedo;
            float effSpecRough = (clearcoat > 0.25) ? min(roughness, clearcoatRough) : roughness;
            if (dot(mat.emissiveMetallic.xyz, float3(1.0, 1.0, 1.0)) < 0.05 && (mat.tiles.w & 1u) == 0u)
            {
                float roughDemod = smoothstep(0.16, 0.34, roughness);
                float nonMirrorMetal = smoothstep(0.24, 0.42, effSpecRough);
                opaqueRoughMod = roughDemod * max(1.0 - smoothstep(0.15, 0.55, metallic), nonMirrorMetal);
            }

            float2 shadowBlueU = ignBlue2d(px + 11u, py + 23u, frameIdx);
            float3 directHdr = float3(0.0, 0.0, 0.0);
            if (sunScale > 0.001)
            {
                float faceSun = dot(nFace, toDirLight);
                float terminatorFade = (isFoliage || subsurf > 0.05) ? 1.0 : smoothstep(-0.02, 0.06, faceSun);
                if (terminatorFade > 0.001)
                {
                    // Contact-hardening soft sun shadow jittered across physical `0.53°` solar disk!
                    float3 sunShadowDir = jitterConeDirection(toDirLight, SUN_DISK_HALF_ANGLE_RAD, shadowBlueU);
                    float3 sunRayOrigin = isFoliage
                        ? (hitPos + toDirLight * max(0.14, hitDist * 0.003))
                        : rayOriginBias;
                    float3 sunTrans = traceShadowTransmittanceEx(sunRayOrigin, sunShadowDir, 220.0, texW, tilePx, isFoliage);
                    float3 sunBsdf = evalDisneyMultiLobeBsdf(
                        nWorld, -rayDir, toDirLight, albedo, metallic, roughness,
                        clearcoat, clearcoatRough, sheenInt, sheenRough, subsurf, iridescenceInt, filmThickNm
                    );
                    directHdr += sunBsdf * sunColor * sunScale * sunTrans * terminatorFade;
                }
            }

            bool hasCaustics = (skyFlags & SKY_FLAG_CAUSTICS) != 0u;
            float3 photonCaustics = hasCaustics ? queryCausticPhotonGrid(hitPos) : float3(0.0, 0.0, 0.0);
            directHdr += (albedo * (1.0 - metallic) / PI) * photonCaustics;

            // Deduplicated punctual light evaluation (clustered grid fast-path, <= 64 direct, > 64 RIS).
            if (lightCount > 0u)
            {
                uint clusterBase = lookupClusterLightBase(px, py, width, height, hitPos, camEye, camFwdUnit);
                uint clusterCount = gClusteredLightGrid[clusterBase];
                if (clusterCount < CLUSTER_STRIDE_UINTS)
                {
                    for (uint ci = 0u; ci < clusterCount; ++ci)
                    {
                        uint li = gClusteredLightGrid[clusterBase + 1u + ci];
                        float2 ltBlue = ignBlue2d(px + li * 7u, py + li * 13u, frameIdx);
                        directHdr += shadeSinglePunctualLight(
                            gLights[li], hitPos, rayOriginBias, nWorld, -rayDir,
                            albedo, metallic, roughness, clearcoat, clearcoatRough,
                            sheenInt, sheenRough, subsurf, iridescenceInt, filmThickNm,
                            texW, tilePx, ltBlue
                        );
                    }
                }
                else if (lightCount <= 64u)
                {
                    for (uint li = 0u; li < lightCount; ++li)
                    {
                        float2 ltBlue = ignBlue2d(px + li * 7u, py + li * 13u, frameIdx);
                        directHdr += shadeSinglePunctualLight(
                            gLights[li], hitPos, rayOriginBias, nWorld, -rayDir,
                            albedo, metallic, roughness, clearcoat, clearcoatRough,
                            sheenInt, sheenRough, subsurf, iridescenceInt, filmThickNm,
                            texW, tilePx, ltBlue
                        );
                    }
                }
                else
                {
                    uint candCount = 16u;
                    float weightSum = 0.0;
                    uint chosenIdx = 0u;
                    float chosenPdf = 0.0;
                    float3 chosenUnshadowed = float3(0.0, 0.0, 0.0);
                    float sourcePdf = 1.0 / float(lightCount);

                    for (uint ci = 0u; ci < candCount; ++ci)
                    {
                        uint li = uint(min(float(lightCount - 1u), floor(rand01(rngSeed) * float(lightCount))));
                        GpuPunctualLight lt = gLights[li];
                        float3 lDir;
                        float lDist;
                        float3 liRad = evaluateLightAttenuation(lt, hitPos, lDir, lDist);
                        float3 contrib = evalDisneyMultiLobeBsdf(
                            nWorld, -rayDir, lDir, albedo, metallic, roughness,
                            clearcoat, clearcoatRough, sheenInt, sheenRough, subsurf, iridescenceInt, filmThickNm
                        ) * liRad;
                        float targetPdf = dot(contrib, float3(0.2126, 0.7152, 0.0722));
                        float risW = targetPdf / max(sourcePdf, 1e-6);
                        weightSum += risW;
                        if (weightSum > 0.0 && rand01(rngSeed) * weightSum <= risW)
                        {
                            chosenIdx = li;
                            chosenPdf = targetPdf;
                            chosenUnshadowed = contrib;
                        }
                    }

                    if (chosenPdf > 1e-5)
                    {
                        GpuPunctualLight winLt = gLights[chosenIdx];
                        float3 toWin = winLt.posRange.xyz - hitPos;
                        float winDist = length(toWin);
                        float3 visTr = float3(1.0, 1.0, 1.0);
                        float srcRad = max(0.0, winLt.outerRadiusShadowVol.y);
                        if (winLt.outerRadiusShadowVol.z > 0.5 && winDist > max(0.04, srcRad + 0.03))
                        {
                            float3 wDir = toWin / max(winDist, 1e-4);
                            float halfCone = (srcRad > 1e-4) ? atan(min(srcRad / max(winDist, 0.1), 0.30)) : 0.0;
                            float3 shDir = jitterConeDirection(wDir, halfCone, shadowBlueU);
                            visTr = traceShadowTransmittance(rayOriginBias, shDir, winDist - max(0.03, srcRad), texW, tilePx);
                        }
                        float restirW = (weightSum / float(candCount)) / max(chosenPdf, 1e-5);
                        directHdr += chosenUnshadowed * visTr * min(restirW, 4.0);
                    }
                }
            }

            // Cosine-Weighted GI Sample + Normal-Octant & Cascade-Matched SHARC + Depth/Normal-Gated Temporal GI!
            float2 blueU = ignBlue2d(px, py, frameIdx);
            float u1 = blueU.x;
            float u2 = blueU.y;
            float rDisk = sqrt(clamp(u1, 0.0, 1.0));
            float phi = 2.0 * PI * u2;
            float3 giLocal = float3(rDisk * cos(phi), rDisk * sin(phi), sqrt(max(0.0, 1.0 - u1)));
            float3 giDir = safeNormalize3(tangent * giLocal.x + bitangent * giLocal.y + nWorld * giLocal.z, nWorld);

            RayDesc giRay;
            giRay.Origin = isFoliage ? (hitPos + giDir * max(0.045, hitDist * 0.0025)) : rayOriginBias;
            giRay.Direction = giDir;
            giRay.TMin = isNearViewmodel ? 0.0015 : 0.02;
            giRay.TMax = 32.0;
            RayQuery<RAY_FLAG_CULL_NON_OPAQUE> rqGi;
            rqGi.TraceRayInline(gSceneTlas, RAY_FLAG_CULL_NON_OPAQUE, 0x02u, giRay);
            while (rqGi.Proceed()) {}

            float3 giSampleIrr = float3(0.0, 0.0, 0.0);
            float giAo = 1.0;
            float hemiBoost = u.colorGradeParams.w;
            if (rqGi.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
            {
                float giHitT = rqGi.CommittedRayT();
                float3 bouncePos = giRay.Origin + giDir * giHitT;
                uint bInst = rqGi.CommittedInstanceID();
                uint bPrim = rqGi.CommittedPrimitiveIndex();
                float2 bBary = rqGi.CommittedTriangleBarycentrics();
                GpuRtInstanceMeta bMeta = gInstances[bInst];
                GpuMaterial bMat = gMaterials[bMeta.materialIndex];
                bool bIsFoliage = isFoliageMaterial(bMat);
                giAo = bIsFoliage
                    ? clamp(0.74 + 0.26 * smoothstep(0.0, 1.8, giHitT), 0.74, 1.0)
                    : (isNearViewmodel
                        ? clamp(0.60 + 0.40 * smoothstep(0.0, 0.55, giHitT), 0.60, 1.0)
                        : clamp(0.32 + 0.68 * smoothstep(0.0, 2.8, giHitT), 0.32, 1.0));
                uint4 bTri = gTriangles[bMeta.firstTriangle + bPrim];
                float bb0 = 1.0 - bBary.x - bBary.y;
                float2 bUv = (float2(gVertices[bTri.x].u, gVertices[bTri.x].v) * bb0
                    + float2(gVertices[bTri.y].u, gVertices[bTri.y].v) * bBary.x
                    + float2(gVertices[bTri.z].u, gVertices[bTri.z].v) * bBary.y) * max(0.05, bMat.roughUvCutoffCoat.y);
                float3 bAlbedo = bMat.baseColor.xyz
                    * decodeAlbedoAtlasSample(sampleMaterialTex(bMat.tiles.x, bUv, texW, tilePx, 2.5).xyz, bMat.tiles.x);
                float3 bnWorld = interpolateWorldNormal(bInst, bPrim, bBary);
                if (dot(bnWorld, -giDir) < 0.0)
                {
                    bnWorld = -bnWorld;
                }
                // Normal-octant + cascade-matched SHARC lookup (eliminates thin-wall light leaks & cascade collisions!)
                uint bTagKey = 0u;
                uint bCell = hashCascadedSharcCellWithTag(bouncePos, bnWorld, camEye, 0.0, bTagKey);
                float4 cachedBounce = gRadianceCache[bCell];
                if ((flags & 1u) == 0u && abs(cachedBounce.w - float(bTagKey)) < 0.25)
                {
                    giSampleIrr = min(cachedBounce.xyz, float3(2.5, 2.5, 2.5)) * giAo;
                }
                else
                {
                    float3 bounceDirect = bMat.emissiveMetallic.xyz;
                    float bnSun = bIsFoliage ? max(abs(dot(bnWorld, toDirLight)) * 0.68, 0.26) : dot(bnWorld, toDirLight);
                    if (sunScale > 0.01 && bnSun > 0.02)
                    {
                        RayDesc bSunRay;
                        bSunRay.Origin = bouncePos + (bIsFoliage ? (toDirLight * 0.055) : (bnWorld * 0.05));
                        bSunRay.Direction = toDirLight;
                        bSunRay.TMin = 0.02;
                        bSunRay.TMax = 80.0;
                        RayQuery<RAY_FLAG_CULL_NON_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> rqBSun;
                        rqBSun.TraceRayInline(
                            gSceneTlas,
                            RAY_FLAG_CULL_NON_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH,
                            0x02u,
                            bSunRay
                        );
                        while (rqBSun.Proceed()) {}
                        if (rqBSun.CommittedStatus() == COMMITTED_NOTHING)
                        {
                            bounceDirect += bAlbedo * bnSun * sunColor * (sunScale * 0.30);
                        }
                    }
                    if (lightCount <= 4u)
                    {
                        for (uint bli = 0u; bli < lightCount; ++bli)
                        {
                            GpuPunctualLight blt = gLights[bli];
                            float3 bToLt = blt.posRange.xyz - bouncePos;
                            float bRange = max(0.05, blt.posRange.w);
                            if (dot(bToLt, bToLt) >= bRange * bRange)
                            {
                                continue;
                            }
                            float3 blDir;
                            float blDist;
                            float3 bliRad = evaluateLightAttenuation(blt, bouncePos, blDir, blDist);
                            float bnDotL = max(0.0, dot(bnWorld, blDir));
                            if (bnDotL > 0.001)
                            {
                                float bVis = 1.0;
                                float bClear = max(0.03, blt.outerRadiusShadowVol.y);
                                if (blt.outerRadiusShadowVol.z > 0.5 && blDist > bClear + 0.06)
                                {
                                    RayDesc bLtRay;
                                    bLtRay.Origin = bouncePos + bnWorld * 0.04;
                                    bLtRay.Direction = blDir;
                                    bLtRay.TMin = 0.02;
                                    bLtRay.TMax = blDist - bClear;
                                    RayQuery<RAY_FLAG_CULL_NON_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> rqBLt;
                                    rqBLt.TraceRayInline(
                                        gSceneTlas,
                                        RAY_FLAG_CULL_NON_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH,
                                        0x02u,
                                        bLtRay
                                    );
                                    while (rqBLt.Proceed()) {}
                                    bVis = (rqBLt.CommittedStatus() == COMMITTED_NOTHING) ? 1.0 : 0.0;
                                }
                                bounceDirect += bAlbedo * (bnDotL * bVis * (1.0 / PI)) * bliRad;
                            }
                        }
                    }
                    else
                    {
                        const uint GI_RIS_CANDIDATES = 4u;
                        float bWeightSum = 0.0;
                        uint bChosenIdx = 0u;
                        float bChosenPdf = 0.0;
                        float3 bChosenUnshadowed = float3(0.0, 0.0, 0.0);
                        float3 bChosenDir = float3(0.0, 1.0, 0.0);
                        float bChosenDist = 0.0;
                        float bSourcePdf = 1.0 / float(lightCount);
                        uint bStride = max(1u, lightCount / GI_RIS_CANDIDATES);
                        uint bOffset = uint(min(float(lightCount - 1u), floor(rand01(rngSeed) * float(lightCount))));

                        [unroll]
                        for (uint bci = 0u; bci < GI_RIS_CANDIDATES; ++bci)
                        {
                            uint bli = (bOffset + bci * bStride) % lightCount;
                            GpuPunctualLight blt = gLights[bli];
                            float3 bToLt = blt.posRange.xyz - bouncePos;
                            float bRange = max(0.05, blt.posRange.w);
                            if (dot(bToLt, bToLt) < bRange * bRange)
                            {
                                float3 blDir;
                                float blDist;
                                float3 bliRad = evaluateLightAttenuation(blt, bouncePos, blDir, blDist);
                                float bnDotL = max(0.0, dot(bnWorld, blDir));
                                float3 candContrib = bAlbedo * (bnDotL * (1.0 / PI)) * bliRad;
                                float tPdf = dot(candContrib, float3(0.2126, 0.7152, 0.0722));
                                float wRis = tPdf / max(bSourcePdf, 1e-6);
                                bWeightSum += wRis;
                                if (bWeightSum > 0.0 && rand01(rngSeed) * bWeightSum <= wRis)
                                {
                                    bChosenIdx = bli;
                                    bChosenPdf = tPdf;
                                    bChosenUnshadowed = candContrib;
                                    bChosenDir = blDir;
                                    bChosenDist = blDist;
                                }
                            }
                        }

                        if (bChosenPdf > 1e-5)
                        {
                            GpuPunctualLight winBlt = gLights[bChosenIdx];
                            float bVis = 1.0;
                            float bClear = max(0.03, winBlt.outerRadiusShadowVol.y);
                            if (winBlt.outerRadiusShadowVol.z > 0.5 && bChosenDist > bClear + 0.06)
                            {
                                RayDesc bLtRay;
                                bLtRay.Origin = bouncePos + bnWorld * 0.04;
                                bLtRay.Direction = bChosenDir;
                                bLtRay.TMin = 0.02;
                                bLtRay.TMax = bChosenDist - bClear;
                                RayQuery<RAY_FLAG_CULL_NON_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> rqBLt;
                                rqBLt.TraceRayInline(
                                    gSceneTlas,
                                    RAY_FLAG_CULL_NON_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH,
                                    0x02u,
                                    bLtRay
                                );
                                while (rqBLt.Proceed()) {}
                                bVis = (rqBLt.CommittedStatus() == COMMITTED_NOTHING) ? 1.0 : 0.0;
                            }
                            float bRisW = (bWeightSum / float(GI_RIS_CANDIDATES)) / max(bChosenPdf, 1e-5);
                            bounceDirect += bChosenUnshadowed * (bVis * min(bRisW, 6.0));
                        }
                    }
                    giSampleIrr = min(bounceDirect, float3(2.5, 2.5, 2.5)) * giAo;
                }
                if (hemiBoost > 0.001)
                {
                    float3 skyBounceTint = lerp(
                        float3(0.26, 0.28, 0.33),
                        evalSkyLutOrAnalytic(
                            safeNormalize3(float3(giDir.x, max(0.25, abs(giDir.y)), giDir.z), float3(0.0, 1.0, 0.0)),
                            toSun, sunColor, skyIntensity, weatherMode, weatherInt
                        ),
                        0.35
                    );
                    float indoorEnclosure = clamp(giHitT / 12.0, 0.22, 1.0);
                    float indoorAmbScale = max(skyIntensity, 0.24) * (0.050 + 0.045 * min(hemiBoost, 1.0)) * giAo * indoorEnclosure;
                    giSampleIrr += skyBounceTint * indoorAmbScale;
                }
            }
            else
            {
                float hemiUp = 0.42 + 0.58 * clamp(nWorld.y * 0.5 + 0.5, 0.0, 1.0);
                bool hasSkyCube = (skyFlags & SKY_FLAG_CUBEMAPS) != 0u;
                float procBlend = clamp(u.weatherSkyParams0.z, 0.0, 1.0);
                float effectiveCubeWeight = hasSkyCube ? (1.0 - smoothstep(0.35, 0.65, procBlend)) : 0.0;
                float baseGiScale = lerp(0.88, clamp(skyIntensity * 0.52, 0.20, 0.52), effectiveCubeWeight);
                float boostGiScale = lerp(0.55, 0.28, effectiveCubeWeight);
                float openSkyScale = baseGiScale + max(0.0, hemiBoost) * boostGiScale * hemiUp;
                giSampleIrr = evalSkyLutOrAnalytic(giDir, toSun, sunSkyColor, skyIntensity, weatherMode, weatherInt) * openSkyScale;
            }
            float giRawLuma = dot(giSampleIrr, float3(0.2126, 0.7152, 0.0722));
            if (giRawLuma > 0.85)
            {
                float compLuma = 0.85 + (giRawLuma - 0.85) / (1.0 + (giRawLuma - 0.85) * 0.95);
                giSampleIrr *= compLuma / giRawLuma;
            }
            giSampleIrr = min(giSampleIrr, float3(2.4, 2.4, 2.4));

            // Depth & Normal-Rejected Temporal GI Reservoir Accumulation!
            float currViewZ = max(0.01, dot(hitPos - camEye, camFwdUnit));
            float3 resolvedGiIrr = giSampleIrr;
            float nextM = 1.0;
            if ((flags & 1u) == 0u)
            {
                float4 prevClip = mul(u.prevViewProj, float4(prevSurfaceWorldPos, 1.0));
                if (prevClip.w > 1e-4)
                {
                    float2 prevNdc = prevClip.xy / prevClip.w;
                    int2 prevCoord = int2(round(float2(prevNdc.x * 0.5 + 0.5, 0.5 - prevNdc.y * 0.5) * float2(float(width), float(height)) - float2(0.5, 0.5)));
                    if (prevCoord.x >= 0 && prevCoord.y >= 0 && prevCoord.x < int(width) && prevCoord.y < int(height))
                    {
                        GpuGiReservoir prevRes = gReservoirIn[uint(prevCoord.y) * width + uint(prevCoord.x)];
                        float prevM = min(prevRes.irrAndM.w, 20.0);
                        float prevDepth = prevRes.depthAndNormal.x;
                        float3 prevNorm = prevRes.depthAndNormal.yzw;
                        float depthTol = max(0.14 * prevClip.w, min(0.35, prevClip.w * 0.24 + 0.02));
                        bool depthOk = abs(prevDepth - prevClip.w) <= depthTol;
                        bool normOk = dot(nGeom, prevNorm) >= 0.78;
                        if (prevM > 0.5 && depthOk && normOk)
                        {
                            float prevLuma = dot(prevRes.irrAndM.xyz, float3(0.2126, 0.7152, 0.0722));
                            float maxSpike = max(prevLuma * 3.5 + 0.18, 0.35);
                            float currLuma = dot(giSampleIrr, float3(0.2126, 0.7152, 0.0722));
                            float3 clampedSample = (currLuma > maxSpike) ? (giSampleIrr * (maxSpike / currLuma)) : giSampleIrr;
                            nextM = min(prevM + 1.0, 20.0);
                            resolvedGiIrr = lerp(prevRes.irrAndM.xyz, clampedSample, 1.0 / nextM);
                        }
                    }
                }
            }
            nextReservoir.irrAndM = float4(resolvedGiIrr, nextM);
            nextReservoir.depthAndNormal = float4(currViewZ, nGeom);
            float3 indirectDiffuse = albedo * (1.0 - metallic) * resolvedGiIrr;

            if (((px + frameIdx) & 3u) == 0u && ((py + (frameIdx >> 2u)) & 3u) == 0u)
            {
                uint pTagKey = 0u;
                uint primaryCell = hashCascadedSharcCellWithTag(hitPos, nGeom, camEye, 0.0, pTagKey);
                float4 prevCache = gRadianceCache[primaryCell];
                float3 surfaceExitant = min(directHdr + mat.emissiveMetallic.xyz + indirectDiffuse * 0.5, float3(4.0, 4.0, 4.0));
                float3 nextCache = ((flags & 1u) == 0u && abs(prevCache.w - float(pTagKey)) < 0.25)
                    ? lerp(prevCache.xyz, surfaceExitant, 0.22)
                    : surfaceExitant;
                gRadianceCache[primaryCell] = float4(nextCache, float(pTagKey));
            }

            // Multi-Bounce Reflections + `ReBLUR` Virtual-Point Specular Reprojection!
            float3 indirectSpec = float3(0.0, 0.0, 0.0);
            if ((flags & 4u) != 0u && effSpecRough < 0.24)
            {
                float2 specBlue = ignBlue2d(px + 37u, py + 53u, frameIdx);
                float2 rJit = (effSpecRough > 0.055)
                    ? (specBlue - float2(0.5, 0.5)) * (effSpecRough * effSpecRough * 0.45)
                    : float2(0.0, 0.0);
                float3 hRefl = safeNormalize3(nWorld + tangent * rJit.x + bitangent * rJit.y, nWorld);
                float3 reflDir = reflect(rayDir, hRefl);
                if (dot(reflDir, nGeom) > 0.01)
                {
                    RayDesc reflRay;
                    reflRay.Origin = rayOriginBias;
                    reflRay.Direction = reflDir;
                    reflRay.TMin = 0.02;
                    reflRay.TMax = lerp(75.0, 24.0, clamp(effSpecRough * 2.5, 0.0, 1.0));
                    RayQuery<RAY_FLAG_CULL_NON_OPAQUE> rqRefl;
                    rqRefl.TraceRayInline(gSceneTlas, RAY_FLAG_CULL_NON_OPAQUE, 0x02u, reflRay);
                    while (rqRefl.Proceed()) {}

                    float3 reflLi = float3(0.0, 0.0, 0.0);
                    float specHitDist = 40.0;
                    if (rqRefl.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
                    {
                        specHitDist = rqRefl.CommittedRayT();
                        uint rInst = rqRefl.CommittedInstanceID();
                        uint rPrim = rqRefl.CommittedPrimitiveIndex();
                        float2 rBary = rqRefl.CommittedTriangleBarycentrics();
                        float3 rPos = rayOriginBias + reflDir * specHitDist;
                        GpuMaterial rMat = gMaterials[gInstances[rInst].materialIndex];

                        if (rMat.emissiveMetallic.w > 0.82 && rMat.roughUvCutoffCoat.x < 0.14)
                        {
                            float3 curPos = rPos;
                            float3 curDir = reflDir;
                            uint curInst = rInst;
                            uint curPrim = rPrim;
                            float2 curBary = rBary;
                            float3 mirrorThroughput = rMat.baseColor.xyz * 0.94;
                            float3 mirrorAccum = rMat.emissiveMetallic.xyz;

                            [loop]
                            for (int mb = 0; mb < 3; ++mb)
                            {
                                float3 rn = interpolateWorldNormal(curInst, curPrim, curBary);
                                if (dot(rn, -curDir) < 0.0)
                                {
                                    rn = -rn;
                                }
                                float3 nextDir = reflect(curDir, rn);
                                RayDesc mRay;
                                mRay.Origin = curPos + rn * 0.025;
                                mRay.Direction = nextDir;
                                mRay.TMin = 0.02;
                                mRay.TMax = 100.0;
                                RayQuery<RAY_FLAG_FORCE_OPAQUE> rqM;
                                rqM.TraceRayInline(gSceneTlas, RAY_FLAG_FORCE_OPAQUE, 0x03u, mRay);
                                while (rqM.Proceed()) {}
                                if (rqM.CommittedStatus() != COMMITTED_TRIANGLE_HIT)
                                {
                                    mirrorAccum += mirrorThroughput * evalSkyLutOrAnalytic(nextDir, toSun, sunColor, skyIntensity, weatherMode, weatherInt);
                                    break;
                                }
                                uint nextInst = rqM.CommittedInstanceID();
                                uint nextPrim = rqM.CommittedPrimitiveIndex();
                                float2 nextBary = rqM.CommittedTriangleBarycentrics();
                                float3 nextPos = mRay.Origin + nextDir * rqM.CommittedRayT();
                                GpuMaterial nextMat = gMaterials[gInstances[nextInst].materialIndex];
                                if (mb < 2 && nextMat.emissiveMetallic.w > 0.82 && nextMat.roughUvCutoffCoat.x < 0.14)
                                {
                                    mirrorAccum += mirrorThroughput * nextMat.emissiveMetallic.xyz;
                                    mirrorThroughput *= nextMat.baseColor.xyz * 0.92;
                                    curPos = nextPos;
                                    curDir = nextDir;
                                    curInst = nextInst;
                                    curPrim = nextPrim;
                                    curBary = nextBary;
                                }
                                else
                                {
                                    mirrorAccum += mirrorThroughput * shadeSecondaryOrGlassHit(
                                        nextPos, nextDir, nextInst, nextPrim, nextBary,
                                        camEye, toSun, sunColor, sunScale, skyIntensity, weatherMode, weatherInt, timeSec, lightCount, texW, tilePx, rayMipLod + 1.0, false
                                    );
                                    break;
                                }
                            }
                            reflLi = mirrorAccum;
                        }
                        else
                        {
                            reflLi = shadeSecondaryOrGlassHit(
                                rPos, reflDir, rInst, rPrim, rBary,
                                camEye, toSun, sunColor, sunScale, skyIntensity, weatherMode, weatherInt, timeSec, lightCount, texW, tilePx, rayMipLod + 1.0, true
                            );
                        }
                    }
                    else
                    {
                        reflLi = evalSkyLutOrAnalytic(reflDir, toSun, sunColor, skyIntensity, weatherMode, weatherInt);
                    }

                    if (metallic > 0.78 && effSpecRough < 0.16 && triNormalSpread < 1e-3)
                    {
                        float virtualFactor = (1.0 - effSpecRough / 0.16) * (metallic - 0.78) / 0.22;
                        float3 virtualPos = camEye + rayDir * (hitDist + min(specHitDist, 32.0));
                        reprojectionWorldPos = lerp(prevSurfaceWorldPos, virtualPos, clamp(virtualFactor, 0.0, 0.92));
                    }

                    float ndv = max(0.0, dot(nWorld, -rayDir));
                    float omNdv5 = schlickPow5(1.0 - ndv);
                    float3 f0 = lerp(float3(0.04, 0.04, 0.04), albedo, metallic);
                    float3 fEnvBase = f0 + (max(float3(1.0 - effSpecRough, 1.0 - effSpecRough, 1.0 - effSpecRough), f0) - f0) * omNdv5;
                    float3 fEnv = min(fEnvBase * evalThinFilmIridescence(ndv, iridescenceInt, filmThickNm), float3(1.0, 1.0, 1.0));
                    float coatBoost = clearcoat * (0.04 + 0.96 * omNdv5);
                    indirectSpec = reflLi * (fEnv * (1.0 - effSpecRough * 0.62) + float3(coatBoost, coatBoost, coatBoost));
                }
            }

            primaryWallIncident = (directHdr + indirectDiffuse) / max(surfaceAlbedo, float3(0.06, 0.06, 0.06));
            finalRadiance = directHdr + indirectDiffuse + indirectSpec + mat.emissiveMetallic.xyz + evalAcousticWavefrontGlow(hitPos);

            if ((mat.tiles.w & 1u) != 0u)
            {
                float rim = safePowPos(1.0 - max(0.0, dot(nWorld, -rayDir)), 2.2);
                finalRadiance += float3(2.1, 1.45, 0.25) * (0.25 + rim);
            }
        }
    }
    else
    {
        finalRadiance = evalPhysicalSky(rayDir, toSun, sunSkyColor, skyIntensity, weatherMode, weatherInt, timeSec);
    }

    // Inline fallback Volumetric Height Fog when 3D Froxel Volumetric Fog is not bound to Pass 2B.
    float fogTransmittance = 1.0;
    float aerialFogAmount = 0.0;
    float fogEndM = u.colorGradeParams.x;
    float fogDensity = u.sunColorFogDensity.w;
    if (weatherMode >= 2u && fogEndM <= 0.0)
    {
        fogDensity = max(fogDensity, 0.012 * weatherInt);
    }
    if (!froxelHdrActive && fogDensity > 1e-5)
    {
        float heightFalloff = max(0.005, u.fogParams.x);
        float phaseG = clamp(u.fogParams.y, -0.9, 0.9);
        float godRayScale = max(0.0, u.fogParams.z);
        float marchMax = min(hitDist, 36.0);
        const uint STEPS = (fogDensity >= 0.012) ? 4u : 3u;
        float dt = marchMax / float(STEPS);
        float jitterT = ignBlue2d(px + 19u, py + 41u, frameIdx).x;

        float transmittance = 1.0;
        float3 fogScatter = float3(0.0, 0.0, 0.0);
        float sunPhase = hgPhaseFunction(dot(rayDir, toDirLight), phaseG);

        for (uint si = 0u; si < STEPS; ++si)
        {
            float tSample = (float(si) + jitterT) * dt;
            float3 samplePos = camEye + rayDir * tSample;
            float localDensity = fogDensity * exp(-heightFalloff * max(0.0, samplePos.y));
            if (localDensity > 1e-5)
            {
                float stepExt = localDensity * dt;
                float stepTrans = exp(-stepExt);

                float sunVis = 1.0;
                if ((flags & 8u) != 0u && godRayScale > 0.01 && sunScale > 0.01)
                {
                    RayDesc fSunRay;
                    fSunRay.Origin = samplePos;
                    fSunRay.Direction = toDirLight;
                    fSunRay.TMin = 0.05;
                    fSunRay.TMax = 90.0;
                    RayQuery<RAY_FLAG_CULL_NON_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> rqFSun;
                    rqFSun.TraceRayInline(
                        gSceneTlas,
                        RAY_FLAG_CULL_NON_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH,
                        0x02u,
                        fSunRay
                    );
                    while (rqFSun.Proceed()) {}
                    sunVis = (rqFSun.CommittedStatus() == COMMITTED_NOTHING) ? 1.0 : 0.0;
                }
                float3 inScatter = sunColor * (sunVis * sunScale * sunPhase * godRayScale)
                    + float3(0.16, 0.22, 0.34) * (skyIntensity * 0.25 * (0.25 + 0.75 * sunVis));

                uint volLights = min(lightCount, 3u);
                for (uint vli = 0u; vli < volLights; ++vli)
                {
                    GpuPunctualLight vlt = gLights[vli];
                    if (vlt.outerRadiusShadowVol.w > 0.01)
                    {
                        float3 vlDir;
                        float vlDist;
                        float3 vlRad = evaluateLightAttenuation(vlt, samplePos, vlDir, vlDist);
                        if (dot(vlRad, float3(1.0, 1.0, 1.0)) > 1e-4)
                        {
                            float3 vlTr = float3(1.0, 1.0, 1.0);
                            if ((flags & 8u) != 0u && vlt.outerRadiusShadowVol.z > 0.5 && vlDist > 0.05)
                            {
                                RayDesc vlRay;
                                vlRay.Origin = samplePos;
                                vlRay.Direction = vlDir;
                                vlRay.TMin = 0.04;
                                vlRay.TMax = vlDist - 0.03;
                                RayQuery<RAY_FLAG_CULL_NON_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> rqVl;
                                rqVl.TraceRayInline(
                                    gSceneTlas,
                                    RAY_FLAG_CULL_NON_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH,
                                    0x02u,
                                    vlRay
                                );
                                while (rqVl.Proceed()) {}
                                if (rqVl.CommittedStatus() != COMMITTED_NOTHING)
                                {
                                    vlTr = float3(0.0, 0.0, 0.0);
                                }
                            }
                            float spotPhase = 0.45 + hgPhaseFunction(dot(rayDir, vlDir), phaseG * 0.65) * 6.0;
                            inScatter += vlRad * vlTr * (spotPhase * vlt.outerRadiusShadowVol.w);
                        }
                    }
                }

                fogScatter += transmittance * (1.0 - stepTrans) * inScatter;
                transmittance *= stepTrans;
            }
        }
        fogTransmittance = transmittance;
        finalRadiance = finalRadiance * transmittance + fogScatter;
    }

    // Distance Aerial Perspective using Unified `64×32` Sky LUT (eliminates horizon silhouette seams!).
    if (fogEndM > 0.0 && hitMask > 0.5)
    {
        float fogStartM = max(0.0, u.fogColorStart.w);
        float span = max(fogEndM - fogStartM, 1.0);
        float tFog = clamp((hitDist - fogStartM) / span, 0.0, 1.0);
        float fogAmount = clamp(1.0 - exp(-2.5 * tFog * (0.45 + 0.55 * tFog)), 0.0, 0.97);
        aerialFogAmount = fogAmount;
        float3 horizonDir = safeNormalize3(float3(rayDir.x, max(0.03, rayDir.y * 0.25 + 0.04), rayDir.z), float3(0.0, 0.05, 1.0));
        float3 skyHorizon = evalSkyLutOrAnalytic(horizonDir, toSun, sunSkyColor, skyIntensity, weatherMode, weatherInt);
        float horizSkyBlend = lerp(0.28, 0.62, max(clamp(u.weatherSkyParams0.z, 0.0, 1.0), clamp(u.emissionParams.y, 0.0, 1.0)));
        float3 baseFogCol = (u.fogColorStart.x >= 0.0)
            ? lerp(u.fogColorStart.xyz, skyHorizon, horizSkyBlend)
            : skyHorizon;
        float rsDot = max(0.0, dot(rayDir, toSun));
        float rs2 = rsDot * rsDot;
        float sunForward = (rs2 * rs2 * rs2) * 0.14 * sunScale * (1.0 - float(weatherMode >= 2u) * 0.75);
        finalRadiance = lerp(finalRadiance, baseFogCol + sunColor * sunForward, fogAmount);
    }

    // Weather precipitation using fast Sky LUT / analytic sky (eliminating full per-pixel `evalPhysicalSky` ALU!).
    float3 weatherVfxRgb = float3(0.0, 0.0, 0.0);
    if ((weatherMode == 3u || weatherMode == 4u || weatherMode == 5u) && weatherInt > 0.01 && hitDist > 0.40)
    {
        float3 overheadDir = safeNormalize3(float3(rayDir.x * 0.25, 0.68, rayDir.z * 0.25), float3(0.0, 1.0, 0.0));
        float3 overheadSky = evalSkyLutOrAnalytic(overheadDir, toSun, sunSkyColor, skyIntensity, weatherMode, weatherInt);
        float rsDot = max(0.0, dot(rayDir, toSun));
        float rs2 = rsDot * rsDot;
        float3 weatherLightTint = max(float3(0.38, 0.44, 0.52) * max(skyIntensity * 1.9, 0.32), overheadSky * 0.90)
            + sunColor * (sunScale * (0.18 + 0.28 * (rs2 * rs2)));
        weatherVfxRgb = evalWeatherParticles(
            camEye, rayDir, hitDist, fovTan, float(height), timeSec, weatherMode, weatherInt, lightCount, weatherLightTint
        );
        finalRadiance += weatherVfxRgb;
    }

    // Multi-Layer Depth-Sorted Volumetric Particle, Tracer & Soft Decal Ray-Through Pass (`vis_mask = 0x04u`).
    float particleTransmittance = 1.0;
    float3 particleAccumRgb = float3(0.0, 0.0, 0.0);
    bool hasForegroundVfx = false;
    bool hasParticleCasters = (skyFlags & SKY_FLAG_PARTICLES) != 0u;
    if (hasParticleCasters && hitDist > 0.005)
    {
        RayDesc pRay;
        pRay.Origin = camEye;
        pRay.Direction = rayDir;
        pRay.TMin = 0.004;
        pRay.TMax = (hitMask > 0.5) ? (hitDist + 0.018) : hitDist;
        RayQuery<RAY_FLAG_NONE> rqParticles;
        rqParticles.TraceRayInline(gSceneTlas, RAY_FLAG_NONE, 0x04u, pRay);

        uint pCount = 0u;
        float pDists[8];
        float3 pAdds[8];
        float3 pTrans[8];

        while (rqParticles.Proceed())
        {
            if (rqParticles.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
            {
                float tCand = rqParticles.CandidateTriangleRayT();
                uint pInst = rqParticles.CandidateInstanceID();
                uint pPrim = rqParticles.CandidatePrimitiveIndex();
                float2 pBary = rqParticles.CandidateTriangleBarycentrics();
                float pb0 = 1.0 - pBary.x - pBary.y;

                GpuRtInstanceMeta pMeta = gInstances[pInst];
                GpuMaterial pMat = gMaterials[pMeta.materialIndex];
                uint pMode = uint(round(max(0.0, pMat.splatParams.w)));
                if (pMode == 0u)
                {
                    continue;
                }

                uint4 pTri = gTriangles[pMeta.firstTriangle + pPrim];
                GpuRtPackedVertex pv0 = gVertices[pTri.x];
                GpuRtPackedVertex pv1 = gVertices[pTri.y];
                GpuRtPackedVertex pv2 = gVertices[pTri.z];

                float2 pUv = (float2(pv0.u, pv0.v) * pb0
                    + float2(pv1.u, pv1.v) * pBary.x
                    + float2(pv2.u, pv2.v) * pBary.y) * max(0.05, pMat.roughUvCutoffCoat.y);
                float4 vc0 = unpackVertexColorLinear(pv0.packedColor);
                float4 vc1 = unpackVertexColorLinear(pv1.packedColor);
                float4 vc2 = unpackVertexColorLinear(pv2.packedColor);
                float4 vertCol = vc0 * pb0 + vc1 * pBary.x + vc2 * pBary.y;

                float conePx = (tCand * fovTan * 2.0 / max(float(height), 64.0)) * float(tilePx) * 0.45;
                float pMip = clamp(log2(max(1.0, conePx)), 0.0, 4.0);
                float4 pTex = sampleMaterialTex(pMat.tiles.x, pUv, texW, tilePx, pMip);
                float3 pTexLin = decodeAlbedoAtlasSample(pTex.xyz, pMat.tiles.x);

                float pScale = max(0.05, pMat.emissiveMetallic.x);
                float3 layerAdd = float3(0.0, 0.0, 0.0);
                float3 layerTrans = float3(1.0, 1.0, 1.0);
                bool hasLayer = false;

                float pfAmt = 0.0;
                if (fogEndM > 0.0)
                {
                    float pfStart = max(0.0, u.fogColorStart.w);
                    float pfSpan = max(fogEndM - pfStart, 1.0);
                    float pfT = clamp((tCand - pfStart) / pfSpan, 0.0, 1.0);
                    pfAmt = clamp(1.0 - exp(-2.5 * pfT * (0.45 + 0.55 * pfT)), 0.0, 0.97);
                }

                if (pMode == 2u)
                {
                    layerAdd = pTexLin * vertCol.xyz * pMat.baseColor.xyz * (pScale * (1.0 - pfAmt));
                    hasLayer = dot(layerAdd, float3(1.0, 1.0, 1.0)) > 5e-4;
                }
                else if (pMode == 3u)
                {
                    float w = clamp(pTex.w * vertCol.w * pMat.baseColor.w, 0.0, 1.0);
                    layerAdd = pTexLin * vertCol.xyz * pMat.baseColor.xyz * (w * pScale * (1.0 - pfAmt));
                    hasLayer = dot(layerAdd, float3(1.0, 1.0, 1.0)) > 5e-4;
                }
                else if (pMode == 4u || pMode == 5u)
                {
                    float3 nLoc = pv0.normal * pb0 + pv1.normal * pBary.x + pv2.normal * pBary.y;
                    float3 decalN = safeNormalize3(float3(
                        dot(pMeta.normalRow0.xyz, nLoc),
                        dot(pMeta.normalRow1.xyz, nLoc),
                        dot(pMeta.normalRow2.xyz, nLoc)
                    ), float3(0.0, 1.0, 0.0));
                    bool nearPrimaryWall = (hitMask > 0.5) && (abs(tCand - hitDist) < 0.06);
                    if (nearPrimaryWall && dot(decalN, primaryHitGeomN) < -0.25 && tCand > hitDist + 0.002)
                    {
                        continue;
                    }
                    if (dot(decalN, -rayDir) < 0.0)
                    {
                        decalN = -decalN;
                    }
                    float grazeFade = smoothstep(0.025, 0.16, abs(dot(decalN, -rayDir)));
                    float coverage = clamp(pTex.w * vertCol.w * pMat.baseColor.w * grazeFade, 0.0, 1.0);
                    if (coverage > 0.004)
                    {
                        if (pMode == 4u)
                        {
                            float effCov = coverage * (1.0 - pfAmt);
                            float3 mulRgb = clamp(pTexLin * vertCol.xyz * pMat.baseColor.xyz, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));
                            layerTrans = lerp(float3(1.0, 1.0, 1.0), mulRgb, effCov);
                            hasLayer = effCov > 0.004;
                        }
                        else
                        {
                            float3 decalBase = pTexLin * vertCol.xyz * pMat.baseColor.xyz;
                            float3 incidentLight;
                            if (nearPrimaryWall)
                            {
                                incidentLight = primaryWallIncident;
                            }
                            else
                            {
                                float3 pWorld = camEye + rayDir * tCand;
                                incidentLight = float3(1.0, 1.0, 1.0) * clamp(skyIntensity * 0.85 + sunScale * 0.24, 0.10, 1.35);
                                uint dLightCap = min(lightCount, 4u);
                                for (uint dli = 0u; dli < dLightCap; ++dli)
                                {
                                    GpuPunctualLight dlt = gLights[dli];
                                    float3 dTo = dlt.posRange.xyz - pWorld;
                                    float dRange = max(0.05, dlt.posRange.w);
                                    if (dot(dTo, dTo) < dRange * dRange)
                                    {
                                        float3 dlDir;
                                        float dlDist;
                                        incidentLight += min(evaluateLightAttenuation(dlt, pWorld, dlDir, dlDist) * (1.0 / PI), float3(2.5, 2.5, 2.5));
                                    }
                                }
                            }
                            float3 decalLit = decalBase * incidentLight;
                            if (pMat.roughUvCutoffCoat.x < 0.42)
                            {
                                float3 hVec = safeNormalize3(toSun - rayDir, decalN);
                                float specGlint = safePowPos(max(0.0, dot(decalN, hVec)), 28.0) * (1.0 - pMat.roughUvCutoffCoat.x * 2.0);
                                decalLit += incidentLight * (0.28 * max(0.0, specGlint));
                            }
                            if (pfAmt > 0.001)
                            {
                                float3 pHoriz = evalSkyLutOrAnalytic(
                                    safeNormalize3(float3(rayDir.x, max(0.03, rayDir.y * 0.25 + 0.04), rayDir.z), float3(0.0, 0.05, 1.0)),
                                    toSun, sunColor, skyIntensity, weatherMode, weatherInt
                                );
                                float3 pFogCol = (u.fogColorStart.x >= 0.0) ? lerp(u.fogColorStart.xyz, pHoriz, 0.28) : pHoriz;
                                decalLit = lerp(decalLit, pFogCol, pfAmt);
                            }
                            layerAdd = decalLit * coverage;
                            layerTrans = float3(1.0 - coverage, 1.0 - coverage, 1.0 - coverage);
                            hasLayer = true;
                        }
                    }
                }
                else
                {
                    float a = clamp(pTex.w * vertCol.w * pMat.baseColor.w, 0.0, 1.0);
                    if (a > 0.004)
                    {
                        float3 pWorld = camEye + rayDir * tCand;
                        float3 smokeLight = float3(1.0, 1.0, 1.0) * clamp(skyIntensity * 0.85 + sunScale * 0.24, 0.14, 1.25);
                        uint smokeLightCap = min(lightCount, 4u);
                        for (uint sli = 0u; sli < smokeLightCap; ++sli)
                        {
                            GpuPunctualLight slt = gLights[sli];
                            float3 sTo = slt.posRange.xyz - pWorld;
                            float sRange = max(0.05, slt.posRange.w);
                            if (dot(sTo, sTo) < sRange * sRange)
                            {
                                float3 slDir;
                                float slDist;
                                smokeLight += min(evaluateLightAttenuation(slt, pWorld, slDir, slDist) * (1.0 / PI), float3(2.2, 2.2, 2.2));
                            }
                        }
                        layerAdd = pTexLin * vertCol.xyz * pMat.baseColor.xyz * smokeLight * (a * pScale);
                        if (pfAmt > 0.001)
                        {
                            float3 pHoriz = evalSkyLutOrAnalytic(
                                safeNormalize3(float3(rayDir.x, max(0.03, rayDir.y * 0.25 + 0.04), rayDir.z), float3(0.0, 0.05, 1.0)),
                                toSun, sunColor, skyIntensity, weatherMode, weatherInt
                            );
                            float3 pFogCol = (u.fogColorStart.x >= 0.0) ? lerp(u.fogColorStart.xyz, pHoriz, 0.28) : pHoriz;
                            layerAdd = lerp(layerAdd, pFogCol * a, pfAmt);
                        }
                        layerTrans = float3(1.0 - a, 1.0 - a, 1.0 - a);
                        hasLayer = true;
                    }
                }

                if (hasLayer)
                {
                    if (pCount < 8u)
                    {
                        uint ins = pCount;
                        while (ins > 0u && tCand < pDists[ins - 1u])
                        {
                            pDists[ins] = pDists[ins - 1u];
                            pAdds[ins] = pAdds[ins - 1u];
                            pTrans[ins] = pTrans[ins - 1u];
                            ins -= 1u;
                        }
                        pDists[ins] = tCand;
                        pAdds[ins] = layerAdd;
                        pTrans[ins] = layerTrans;
                        pCount += 1u;
                    }
                    else if (tCand < pDists[7u])
                    {
                        uint ins = 7u;
                        while (ins > 0u && tCand < pDists[ins - 1u])
                        {
                            pDists[ins] = pDists[ins - 1u];
                            pAdds[ins] = pAdds[ins - 1u];
                            pTrans[ins] = pTrans[ins - 1u];
                            ins -= 1u;
                        }
                        pDists[ins] = tCand;
                        pAdds[ins] = layerAdd;
                        pTrans[ins] = layerTrans;
                    }
                }
            }
        }

        if (pCount > 0u)
        {
            float3 throughputRgb = float3(1.0, 1.0, 1.0);
            for (uint pi = 0u; pi < pCount; ++pi)
            {
                particleAccumRgb += throughputRgb * pAdds[pi];
                throughputRgb *= pTrans[pi];
            }
            finalRadiance = finalRadiance * throughputRgb + particleAccumRgb;
            particleTransmittance = min(throughputRgb.x, min(throughputRgb.y, throughputRgb.z));
            float pLuma = dot(particleAccumRgb, float3(0.2126, 0.7152, 0.0722));
            hasForegroundVfx = ((1.0 - particleTransmittance) > 0.025) || (pLuma > 0.025);
        }
    }

    float weatherVfxLuma = dot(weatherVfxRgb, float3(0.2126, 0.7152, 0.0722));
    if (weatherVfxLuma > 0.012)
    {
        hasForegroundVfx = true;
    }

    float vfxDemodAtten = particleTransmittance
        * (1.0 - clamp((dot(particleAccumRgb, float3(0.2126, 0.7152, 0.0722)) + weatherVfxLuma) * 1.8, 0.0, 1.0));
    float modShare = (hitMask > 0.5)
        ? clamp(opaqueRoughMod * fogTransmittance * (1.0 - aerialFogAmount) * vfxDemodAtten, 0.0, 1.0)
        : 0.0;
    float packedHitDemod;
    float3 storedRadiance = finalRadiance;
    if (modShare > 0.05)
    {
        float3 safeAlb = clamp(surfaceAlbedo, float3(0.04, 0.04, 0.04), float3(1.0, 1.0, 1.0));
        float3 targetDemod = lerp(float3(1.0, 1.0, 1.0), safeAlb, modShare);
        packedHitDemod = packGbufferHitAndDemod(true, true, hasForegroundVfx, targetDemod);
        float3 exactDemod = max(unpackGbufferDemodFactor(packedHitDemod), float3(0.02, 0.02, 0.02));
        storedRadiance = finalRadiance / exactDemod;
    }
    else
    {
        packedHitDemod = packGbufferHitAndDemod(hitMask > 0.5, false, hasForegroundVfx, float3(1.0, 1.0, 1.0));
    }

    gReservoirOut[idx] = nextReservoir;
    GpuGbufferSample outSample;
    outSample.radianceAndDepth = float4(min(storedRadiance, float3(64.0, 64.0, 64.0)), hitDist);
    outSample.normalAndRoughness = float4(outNormal, outRough);
    outSample.worldPosAndHit = float4(reprojectionWorldPos, packedHitDemod);
    gGbufferOut[idx] = outSample;
}

#include "modules/svgf_post.slang"
