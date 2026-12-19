// Monorok Engine v10.0 — Hardware `Modern`-Tier `16x16` Tile-Binned SIMT `Visibility64` +
// Reverse-Z `Hi-Z` + Clustered Cook-Torrance GGX PBR + AgX Tonemapping Rasterizer
// (`SPEC.md REN-001, REN-005, REN-M01..M05`)
//
// Zero ray-tracing extensions required (`VK_KHR_acceleration_structure` / `VK_KHR_ray_query` free):
//   0. `csClearModernVisBuffers`      : Clears per-`16x16`-tile triangle bin counters (`O(tiles)`).
//   1. `csRasterDepthPrepass`         : Camera-space Sutherland-Hodgman near-plane clipping (`z >= 0.04`),
//                                       sub-pixel `pC`-relative edge gradient setup, and exact conservative
//                                       `16x16` tile half-plane binning (`0` global depth atomics!).
//   2. `csRasterVis64Write`           : `[numthreads(16, 16, 1)]` 256-lane SIMT tile rasterizer loading
//                                       `groupshared` LDS batches of `32` projected sub-triangles, resolving
//                                       exact Reverse-Z `1/z` + deterministic `Visibility64` in registers,
//                                       and writing `gBestDepthBits` + `gVis64Buffer` once coalesced!
//   3. `csBuildModernHiZMip`          : `2x2` conservative `min` Reverse-Z `Hi-Z` pyramid builder (`REN-005`).
//   4. `csShadeModernVis64PbrAndPost` : Full `Visibility64` material fetch, trilinear seam-safe PBR & terrain
//                                       splat atlas sampling, Cook-Torrance GGX Sun + Punctual Lights +
//                                       Screen-Space Contact Shadows + Surface Stamps + Fog + Art Styles + AgX.

struct GpuFrameUniforms
{
    column_major float4x4 viewProj;
    column_major float4x4 prevViewProj;
    float4 cameraEyeFov;          // xyz = cameraEye, w = fovTanHalf
    float4 cameraForwardAspect;   // xyz = cameraForward, w = aspect
    float4 cameraRightExposure;   // xyz = cameraRight, w = manualExposureEv100
    float4 cameraUpTime;          // xyz = cameraUp, w = timeSeconds
    float4 sunDirLux;             // xyz = toSun, w = sunIntensityScale
    float4 sunColorFogDensity;    // xyz = sunColor, w = fogDensity
    float4 fogParams;             // x = heightFalloff, y = anisotropyG, z = godRayIntensity, w = skyIntensity
    float4 postParams0;           // x = bloomIntensity, y = chromaticAberration, z = vignetteIntensity, w = filmGrain
    float4 postParams1;           // x = focusDistanceM, y = apertureCocScale, z = motionBlurStrength, w = tonemapMode + artStyle*4
    float4 fogColorStart;         // xyz = linearFogColor (< 0 on x = auto sky horizon), w = fogStartM
    float4 colorGradeParams;      // x = fogEndM (0 = disabled), y = contrast, z = saturation, w = ambientGiBoost
    float4 skyParams0;
    float4 skyTintCloudsRot;
    float4 cloudsColorAlpha;
    float4 cloudsOffsetPad;
    float4 ppeColorBaseGray;
    float4 ppeColorGrayDualityH;
    float4 ppeColorAddDualityV;
    float4 ppeNoiseBlur;
    uint4 countsAndFlags;         // x = width, y = height, z = lightCount10 | (stampCount6 << 10) | (frameIdx << 16), w = flags16 | (atlasTilePx15 << 16)
    float4 weatherSkyParams0;     // x = cloudCoverage, y = cloudDensity, z = proceduralSkyBlend, w = windGustStrength
    float4 lightningParams;       // xyz = lightningBoltDir, w = lightningFlashIntensity
    float4 emissionParams;        // x = emissionMode, y = emissionIntensity, z = emissionWavePhase, w = lightningBoltSeed
};

struct ModernGpuUniforms
{
    GpuFrameUniforms frame;
    float4 prevCamEyeFov;     // xyz = prevCameraEye, w = prevFovTanHalf
    float4 prevCamFwdAspect;  // xyz = prevCameraForward, w = prevAspect
    float4 prevCamRightPad;   // xyz = prevCameraRight, w = 0
    float4 prevCamUpPad;      // xyz = prevCameraUp, w = 0
    uint4 modernCounts;       // x = meshletJobCount, y = instanceCount | (prevHiZValid << 31), z = bgraSwizzle, w = (atlasMipCount & 0xFF) | (maxProjTris << 8)
};

struct GpuModernVertex
{
    float3 position;
    float u;
    float3 normal;
    float v;
};

struct GpuModernMeshlet
{
    float4 boundSphere; // xyz = localCenter, w = localRadius
    uint firstIndex;    // first u32 index in gIndices
    uint triCount;      // 1..=64
    uint isDeformable;  // 1 = skip static local-sphere cull
    uint pad0;
};

struct GpuModernInstance
{
    float4 modelRow0;
    float4 modelRow1;
    float4 modelRow2;
    float4 normalRow0; // xyz = row0, w = float(materialIndex)
    float4 normalRow1; // xyz = row1, w = float(selectionId)
    float4 normalRow2; // xyz = row2, w = alphaCutoutFlag
};

struct GpuModernProjectedTri
{
    float4 pC_invZAB;       // xy = pC, z = invZA, w = invZB
    float4 gradAB;          // xy = gradLA, zw = gradLB (relative to p - pC)
    float4 invZC_baryA_meta;// x = invZC, yz = cA.bary.yz, w = asfloat(packedMeta)
    float4 baryBC;          // xy = cB.bary.yz, zw = cC.bary.yz
    float4 alphaCutParams;  // x = alphaCutoff, y = uvScale, z = baseAlpha, w = asfloat(albedoTileIdx)
};

struct GpuMaterial
{
    float4 baseColor;
    float4 emissiveMetallic;
    float4 roughUvCutoffCoat;
    float4 coatRoughSheenSubsurf;
    uint4 tiles;
    uint4 splatDetailTiles;
    float4 splatParams;
};

struct GpuPunctualLight
{
    float4 posRange;
    float4 colorIntensity;
    float4 dirInnerCos;
    float4 outerRadiusShadowVol;
};

struct GpuPhysicsSurfaceStamp
{
    float4 posRadius;
    float4 ageStrengthKind;
};

static const float PI = 3.14159265359;
static const float NEAR_CLIP_Z = 0.04;
static const uint MODERN_TILE_PX = 16u;
static const uint MODERN_MAX_TILE_TRIS = 512u;
static const uint MODERN_MAX_OVERFLOW_TRIS = 16384u;
static const uint MODERN_LDS_BATCH = 32u;
static const uint MODERN_INDIRECT_QUEUE_CAP = 65535u;
static const uint MODERN_PHASE2_QUEUE_BASE = 16u + 65536u;

[[vk::binding(0, 0)]]
StructuredBuffer<ModernGpuUniforms> gModernUniforms;

[[vk::binding(1, 0)]]
StructuredBuffer<GpuModernVertex> gVertices;

[[vk::binding(2, 0)]]
StructuredBuffer<uint2> gMeshletJobs;

[[vk::binding(3, 0)]]
StructuredBuffer<GpuModernInstance> gInstances;

[[vk::binding(4, 0)]]
StructuredBuffer<GpuMaterial> gMaterials;

[[vk::binding(5, 0)]]
StructuredBuffer<GpuPunctualLight> gLights;

[[vk::binding(6, 0)]]
StructuredBuffer<GpuPhysicsSurfaceStamp> gStamps;

[[vk::binding(7, 0)]]
Texture2D<float4> gPbrAtlas;

[[vk::binding(8, 0)]]
SamplerState gLinearSampler;

[[vk::binding(9, 0)]]
RWStructuredBuffer<uint> gBestDepthBits;

[[vk::binding(10, 0)]]
RWStructuredBuffer<uint2> gVis64Buffer;

[[vk::binding(11, 0)]]
RWStructuredBuffer<float> gHiZMip1;

[[vk::binding(12, 0)]]
RWStructuredBuffer<uint> gFinalRgba;

[[vk::binding(13, 0)]]
RWStructuredBuffer<GpuModernProjectedTri> gProjectedTris;

[[vk::binding(14, 0)]]
RWStructuredBuffer<uint> gModernTileBins;

[[vk::binding(15, 0)]]
StructuredBuffer<uint> gIndices;

[[vk::binding(16, 0)]]
StructuredBuffer<GpuModernMeshlet> gMeshlets;

[[vk::binding(17, 0)]]
RWStructuredBuffer<uint> gIndirectAndQueues;

void fetchModernDrawTriangle(uint drawTriIdx, out uint outInstIdx, out uint outI0, out uint outI1, out uint outI2)
{
    uint jobIdx = drawTriIdx >> 6u;
    uint localTri = drawTriIdx & 63u;
    uint2 job = gMeshletJobs[jobIdx];
    outInstIdx = job.x;
    GpuModernMeshlet ml = gMeshlets[job.y];
    uint idxBase = ml.firstIndex + localTri * 3u;
    outI0 = gIndices[idxBase + 0u];
    outI1 = gIndices[idxBase + 1u];
    outI2 = gIndices[idxBase + 2u];
}

float computeInstanceMaxScale(GpuModernInstance inst)
{
    float3 c0 = float3(inst.modelRow0.x, inst.modelRow1.x, inst.modelRow2.x);
    float3 c1 = float3(inst.modelRow0.y, inst.modelRow1.y, inst.modelRow2.y);
    float3 c2 = float3(inst.modelRow0.z, inst.modelRow1.z, inst.modelRow2.z);
    float c01 = abs(dot(c0, c1));
    float c02 = abs(dot(c0, c2));
    float c12 = abs(dot(c1, c2));
    float r0 = dot(c0, c0) + c01 + c02;
    float r1 = dot(c1, c1) + c01 + c12;
    float r2 = dot(c2, c2) + c02 + c12;
    return sqrt(max(max(r0, max(r1, r2)), 1e-6));
}

struct ClipCamVert
{
    float3 camPos; // (camX, camY, camZ)
    float3 bary;   // original triangle barycentric weights (b0, b1, b2)
};

float3 transformPoint3x4(GpuModernInstance inst, float3 p)
{
    float4 hp = float4(p, 1.0);
    return float3(dot(inst.modelRow0, hp), dot(inst.modelRow1, hp), dot(inst.modelRow2, hp));
}

float3 transformNormal3x3(GpuModernInstance inst, float3 n)
{
    float3 wn = float3(
        dot(inst.normalRow0.xyz, n),
        dot(inst.normalRow1.xyz, n),
        dot(inst.normalRow2.xyz, n));
    float lenSq = dot(wn, wn);
    return (lenSq > 1e-8) ? (wn * rsqrt(lenSq)) : float3(0.0, 1.0, 0.0);
}

float3 worldToCameraBasis(GpuFrameUniforms u, float3 worldPos)
{
    float3 rel = worldPos - u.cameraEyeFov.xyz;
    return float3(
        dot(rel, u.cameraRightExposure.xyz),
        dot(rel, u.cameraUpTime.xyz),
        dot(rel, u.cameraForwardAspect.xyz));
}

float2 projectCamToScreenPx(GpuFrameUniforms u, float3 camPos)
{
    float invZ = 1.0 / max(camPos.z, NEAR_CLIP_Z);
    float fovTan = max(u.cameraEyeFov.w, 1e-3);
    float aspect = max(u.cameraForwardAspect.w, 1e-3);
    float ndcX = camPos.x * invZ / (fovTan * aspect);
    float ndcY = camPos.y * invZ / fovTan;
    return float2(
        (ndcX * 0.5 + 0.5) * float(u.countsAndFlags.x),
        (0.5 - ndcY * 0.5) * float(u.countsAndFlags.y));
}

uint clipTriangleNearPlane(ClipCamVert inV[3], out ClipCamVert outV[4])
{
    uint outCount = 0u;
    [unroll]
    for (uint k = 0u; k < 4u; ++k)
    {
        outV[k].camPos = float3(0.0, 0.0, 1.0);
        outV[k].bary = float3(1.0, 0.0, 0.0);
    }

    ClipCamVert prev = inV[2];
    bool prevInside = prev.camPos.z >= NEAR_CLIP_Z;

    [unroll]
    for (uint i = 0u; i < 3u; ++i)
    {
        ClipCamVert curr = inV[i];
        bool currInside = curr.camPos.z >= NEAR_CLIP_Z;
        if (currInside != prevInside)
        {
            float denom = curr.camPos.z - prev.camPos.z;
            float t = clamp((NEAR_CLIP_Z - prev.camPos.z) / ((abs(denom) > 1e-6) ? denom : 1e-6), 0.0, 1.0);
            if (outCount < 4u)
            {
                outV[outCount].camPos = lerp(prev.camPos, curr.camPos, t);
                outV[outCount].camPos.z = max(outV[outCount].camPos.z, NEAR_CLIP_Z);
                outV[outCount].bary = lerp(prev.bary, curr.bary, t);
                outCount += 1u;
            }
        }
        if (currInside && outCount < 4u)
        {
            outV[outCount] = curr;
            outCount += 1u;
        }
        prev = curr;
        prevInside = currInside;
    }
    return outCount;
}

float4 sampleAtlasTileLod(uint tileIdx, float2 uv, float lod)
{
    ModernGpuUniforms mu = gModernUniforms[0];
    uint texW = 64u;
    uint texH = 64u;
    gPbrAtlas.GetDimensions(texW, texH);
    uint packedTilePx = (mu.frame.countsAndFlags.w >> 16u) & 0x7FFFu;
    uint safeTilePx = max(16u, (packedTilePx > 0u) ? packedTilePx : 32u);
    uint gridDim = max(2u, texW / safeTilePx);
    float invGrid = 1.0 / float(gridDim);
    float clampedLod = clamp(lod, 0.0, float(max(1u, mu.modernCounts.w & 0xFFu) - 1u));
    float mipScale = exp2(clampedLod);
    float halfTexelAtMip = (0.65 * mipScale) / max(float(texW), 64.0);
    float pad = min(0.25 * invGrid, max(0.004 * invGrid, halfTexelAtMip));
    float2 fuv = frac(uv);
    float2 inset = float2(pad, pad) + fuv * max(invGrid - 2.0 * pad, 1e-4);
    uint tx = tileIdx % gridDim;
    uint ty = tileIdx / gridDim;
    float2 atlasUv = float2(float(tx) * invGrid, float(ty) * invGrid) + inset;
    return gPbrAtlas.SampleLevel(gLinearSampler, atlasUv, clampedLod);
}

float2 projectPrevCamToScreenPx(ModernGpuUniforms mu, uint width, uint height, float3 worldPos, out float outCamZ)
{
    float3 rel = worldPos - mu.prevCamEyeFov.xyz;
    float cx = dot(rel, mu.prevCamRightPad.xyz);
    float cy = dot(rel, mu.prevCamUpPad.xyz);
    float cz = dot(rel, mu.prevCamFwdAspect.xyz);
    outCamZ = cz;
    float invZ = 1.0 / max(cz, NEAR_CLIP_Z);
    float fovTan = max(mu.prevCamEyeFov.w, 1e-3);
    float aspect = max(mu.prevCamFwdAspect.w, 1e-3);
    float ndcX = cx * invZ / (fovTan * aspect);
    float ndcY = cy * invZ / fovTan;
    return float2(
        (ndcX * 0.5 + 0.5) * float(width),
        (0.5 - ndcY * 0.5) * float(height));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void csClearModernVisBuffers(uint3 dtid : SV_DispatchThreadID)
{
    GpuFrameUniforms u = gModernUniforms[0].frame;
    uint tilesX = (u.countsAndFlags.x + MODERN_TILE_PX - 1u) / MODERN_TILE_PX;
    uint tilesY = (u.countsAndFlags.y + MODERN_TILE_PX - 1u) / MODERN_TILE_PX;
    uint numTiles = tilesX * tilesY;
    if (dtid.x <= numTiles + 5u)
    {
        gModernTileBins[dtid.x] = 0u;
    }
    if (dtid.x < 12u)
    {
        // [0..2] = VkDispatchIndirectCommand Phase 1 (x=0, y=1, z=1)
        // [4..6] = VkDispatchIndirectCommand Phase 2 (x=0, y=1, z=1)
        uint val = (dtid.x == 1u || dtid.x == 2u || dtid.x == 5u || dtid.x == 6u) ? 1u : 0u;
        gIndirectAndQueues[dtid.x] = val;
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void csClearPhase2TileBins(uint3 dtid : SV_DispatchThreadID)
{
    GpuFrameUniforms u = gModernUniforms[0].frame;
    uint tilesX = (u.countsAndFlags.x + MODERN_TILE_PX - 1u) / MODERN_TILE_PX;
    uint tilesY = (u.countsAndFlags.y + MODERN_TILE_PX - 1u) / MODERN_TILE_PX;
    uint numTiles = tilesX * tilesY;
    // Zero per-tile counts + overflow counter ONLY, preserving `numTiles + 1..5` telemetry & `subTriId` cursor!
    if (dtid.x <= numTiles)
    {
        gModernTileBins[dtid.x] = 0u;
    }
}

bool isSphereOccludedAgainstHiZ(
    float3 camCenter,
    float worldR,
    float fovTan,
    float aspect,
    uint width,
    uint height)
{
    float closestZ = camCenter.z - worldR;
    float farZ = camCenter.z + worldR;
    if (closestZ <= NEAR_CLIP_Z)
    {
        return false;
    }
    float xMinN = ((camCenter.x - worldR) / (((camCenter.x - worldR) >= 0.0) ? farZ : closestZ)) / (fovTan * aspect);
    float xMaxN = ((camCenter.x + worldR) / (((camCenter.x + worldR) >= 0.0) ? closestZ : farZ)) / (fovTan * aspect);
    float yMinN = ((camCenter.y - worldR) / (((camCenter.y - worldR) >= 0.0) ? farZ : closestZ)) / fovTan;
    float yMaxN = ((camCenter.y + worldR) / (((camCenter.y + worldR) >= 0.0) ? closestZ : farZ)) / fovTan;
    float sMinX = floor((xMinN * 0.5 + 0.5) * float(width));
    float sMaxX = ceil((xMaxN * 0.5 + 0.5) * float(width));
    float sMinY = floor((0.5 - yMaxN * 0.5) * float(height));
    float sMaxY = ceil((0.5 - yMinN * 0.5) * float(height));
    if (sMinX < 0.0 || sMinY < 0.0 || sMaxX >= float(width) || sMaxY >= float(height))
    {
        return false;
    }
    uint hizW = max(1u, width >> 1u);
    uint hizH = max(1u, height >> 1u);
    uint hx0 = uint(sMinX) >> 1u;
    uint hx1 = min(uint(sMaxX) >> 1u, hizW - 1u);
    uint hy0 = uint(sMinY) >> 1u;
    uint hy1 = min(uint(sMaxY) >> 1u, hizH - 1u);
    if ((hx1 - hx0 + 1u) * (hy1 - hy0 + 1u) > 64u)
    {
        return false;
    }
    float occMin = 1.0;
    [loop]
    for (uint hy = hy0; hy <= hy1; ++hy)
    {
        [loop]
        for (uint hx = hx0; hx <= hx1; ++hx)
        {
            occMin = min(occMin, gHiZMip1[hy * hizW + hx]);
        }
    }
    float sphereMaxNormInvZ = NEAR_CLIP_Z / closestZ;
    return (occMin > 0.0) && (sphereMaxNormInvZ + 2e-4 < occMin);
}

void clipAndBinMeshletTriangle(
    ModernGpuUniforms mu,
    GpuFrameUniforms u,
    uint width,
    uint height,
    uint tilesX,
    uint numTiles,
    uint listsBase,
    uint overflowBase,
    uint maxProjTris,
    uint jobIdx,
    GpuModernInstance inst,
    GpuModernMeshlet ml,
    uint localTri,
    bool testPrevHiZ)
{
    if (localTri >= ml.triCount)
    {
        return;
    }
    uint drawTriIdx = (jobIdx << 6u) | localTri;
    uint idxBase = ml.firstIndex + localTri * 3u;
    GpuModernVertex v0 = gVertices[gIndices[idxBase + 0u]];
    GpuModernVertex v1 = gVertices[gIndices[idxBase + 1u]];
    GpuModernVertex v2 = gVertices[gIndices[idxBase + 2u]];

    float3 w0 = transformPoint3x4(inst, v0.position);
    float3 w1 = transformPoint3x4(inst, v1.position);
    float3 w2 = transformPoint3x4(inst, v2.position);

    if (testPrevHiZ && (mu.modernCounts.y & 0x80000000u) != 0u)
    {
        float pZ0 = 0.0;
        float pZ1 = 0.0;
        float pZ2 = 0.0;
        float2 pp0 = projectPrevCamToScreenPx(mu, width, height, w0, pZ0);
        float2 pp1 = projectPrevCamToScreenPx(mu, width, height, w1, pZ1);
        float2 pp2 = projectPrevCamToScreenPx(mu, width, height, w2, pZ2);
        if (pZ0 > NEAR_CLIP_Z && pZ1 > NEAR_CLIP_Z && pZ2 > NEAR_CLIP_Z)
        {
            float pMinX = floor(min(pp0.x, min(pp1.x, pp2.x)));
            float pMaxX = ceil(max(pp0.x, max(pp1.x, pp2.x)));
            float pMinY = floor(min(pp0.y, min(pp1.y, pp2.y)));
            float pMaxY = ceil(max(pp0.y, max(pp1.y, pp2.y)));
            if (pMinX >= 0.0 && pMinY >= 0.0 && pMaxX < float(width) && pMaxY < float(height))
            {
                uint hizW = max(1u, width >> 1u);
                uint hizH = max(1u, height >> 1u);
                uint hx0 = uint(pMinX) >> 1u;
                uint hx1 = min(uint(pMaxX) >> 1u, hizW - 1u);
                uint hy0 = uint(pMinY) >> 1u;
                uint hy1 = min(uint(pMaxY) >> 1u, hizH - 1u);
                if ((hx1 - hx0 + 1u) * (hy1 - hy0 + 1u) <= 64u)
                {
                    float occMinNormInvZ = 1.0;
                    [loop]
                    for (uint hy = hy0; hy <= hy1; ++hy)
                    {
                        [loop]
                        for (uint hx = hx0; hx <= hx1; ++hx)
                        {
                            occMinNormInvZ = min(occMinNormInvZ, gHiZMip1[hy * hizW + hx]);
                        }
                    }
                    float triClosestZ = min(pZ0, min(pZ1, pZ2));
                    float triMaxNormInvZ = NEAR_CLIP_Z / max(triClosestZ, NEAR_CLIP_Z);
                    if (occMinNormInvZ > 0.0 && triMaxNormInvZ + 2e-4 < occMinNormInvZ)
                    {
                        uint prevOcc = 0u;
                        InterlockedAdd(gModernTileBins[numTiles + 1u], 1u, prevOcc);
                        return;
                    }
                }
            }
        }
    }

    ClipCamVert rawV[3];
    rawV[0].camPos = worldToCameraBasis(u, w0);
    rawV[0].bary = float3(1.0, 0.0, 0.0);
    rawV[1].camPos = worldToCameraBasis(u, w1);
    rawV[1].bary = float3(0.0, 1.0, 0.0);
    rawV[2].camPos = worldToCameraBasis(u, w2);
    rawV[2].bary = float3(0.0, 0.0, 1.0);

    ClipCamVert clipped[4];
    uint nClip = clipTriangleNearPlane(rawV, clipped);
    if (nClip < 3u)
    {
        return;
    }

    uint matIdx = uint(max(0.0, inst.normalRow0.w));
    GpuMaterial mat = gMaterials[matIdx];
    float alphaCutoff = mat.roughUvCutoffCoat.z;
    float uvScale = max(mat.roughUvCutoffCoat.y, 0.01);
    uint hasAlphaCut = (alphaCutoff > 0.0) ? 0x80000000u : 0u;
    uint packedMeta = (drawTriIdx & 0x3FFFFFFFu) | hasAlphaCut;

    uint subCount = nClip - 2u;
    [loop]
    for (uint s = 0u; s < subCount; ++s)
    {
        ClipCamVert cA = clipped[0];
        ClipCamVert cB = clipped[s + 1u];
        ClipCamVert cC = clipped[s + 2u];

        float2 pA = projectCamToScreenPx(u, cA.camPos);
        float2 pB = projectCamToScreenPx(u, cB.camPos);
        float2 pC = projectCamToScreenPx(u, cC.camPos);

        float area2 = (pB.x - pA.x) * (pC.y - pA.y) - (pB.y - pA.y) * (pC.x - pA.x);
        if (abs(area2) < 1e-4)
        {
            continue;
        }
        float invArea2 = 1.0 / area2;

        float minXf = floor(min(pA.x, min(pB.x, pC.x)));
        float maxXf = ceil(max(pA.x, max(pB.x, pC.x)));
        float minYf = floor(min(pA.y, min(pB.y, pC.y)));
        float maxYf = ceil(max(pA.y, max(pB.y, pC.y)));

        if (maxXf < 0.0 || maxYf < 0.0 || minXf >= float(width) || minYf >= float(height))
        {
            continue;
        }

        uint minX = uint(clamp(minXf, 0.0, float(width - 1u)));
        uint maxX = uint(clamp(maxXf, 0.0, float(width - 1u)));
        uint minY = uint(clamp(minYf, 0.0, float(height - 1u)));
        uint maxY = uint(clamp(maxYf, 0.0, float(height - 1u)));

        float invZA = 1.0 / max(cA.camPos.z, NEAR_CLIP_Z);
        float invZB = 1.0 / max(cB.camPos.z, NEAR_CLIP_Z);
        float invZC = 1.0 / max(cC.camPos.z, NEAR_CLIP_Z);

        float gAx = (pB.y - pC.y) * invArea2;
        float gAy = (pC.x - pB.x) * invArea2;
        float gBx = (pC.y - pA.y) * invArea2;
        float gBy = (pA.x - pC.x) * invArea2;
        float gCx = -(gAx + gBx);
        float gCy = -(gAy + gBy);

        GpuModernProjectedTri proj;
        proj.pC_invZAB = float4(pC.x, pC.y, invZA, invZB);
        proj.gradAB = float4(gAx, gAy, gBx, gBy);
        proj.invZC_baryA_meta = float4(invZC, cA.bary.y, cA.bary.z, asfloat(packedMeta));
        proj.baryBC = float4(cB.bary.y, cB.bary.z, cC.bary.y, cC.bary.z);
        proj.alphaCutParams = float4(alphaCutoff, uvScale, mat.baseColor.a, asfloat(mat.tiles.x));

        uint subTriId = 0u;
        InterlockedAdd(gModernTileBins[numTiles + 3u], 1u, subTriId);
        if (subTriId >= maxProjTris)
        {
            continue;
        }
        gProjectedTris[subTriId] = proj;

        uint tMinX = minX / MODERN_TILE_PX;
        uint tMaxX = maxX / MODERN_TILE_PX;
        uint tMinY = minY / MODERN_TILE_PX;
        uint tMaxY = maxY / MODERN_TILE_PX;
        bool pushedOverflow = false;

        [loop]
        for (uint ty = tMinY; ty <= tMaxY; ++ty)
        {
            float dMinY = (float(ty * MODERN_TILE_PX) + 0.5) - pC.y;
            float dMaxY = (float(ty * MODERN_TILE_PX + 15u) + 0.5) - pC.y;
            float ayMax = ((gAy >= 0.0) ? dMaxY : dMinY) * gAy;
            float byMax = ((gBy >= 0.0) ? dMaxY : dMinY) * gBy;
            float cyMax = ((gCy >= 0.0) ? dMaxY : dMinY) * gCy;

            [loop]
            for (uint tx = tMinX; tx <= tMaxX; ++tx)
            {
                float dMinX = (float(tx * MODERN_TILE_PX) + 0.5) - pC.x;
                float dMaxX = (float(tx * MODERN_TILE_PX + 15u) + 0.5) - pC.x;
                float maxLA = ((gAx >= 0.0) ? dMaxX : dMinX) * gAx + ayMax;
                float maxLB = ((gBx >= 0.0) ? dMaxX : dMinX) * gBx + byMax;
                float maxLC = 1.0 + ((gCx >= 0.0) ? dMaxX : dMinX) * gCx + cyMax;
                if (maxLA < -1e-4 || maxLB < -1e-4 || maxLC < -1e-4)
                {
                    continue;
                }

                uint tileIdx = ty * tilesX + tx;
                uint slot = 0u;
                InterlockedAdd(gModernTileBins[tileIdx], 1u, slot);
                if (slot < MODERN_MAX_TILE_TRIS)
                {
                    gModernTileBins[listsBase + tileIdx * MODERN_MAX_TILE_TRIS + slot] = subTriId;
                }
                else if (!pushedOverflow)
                {
                    pushedOverflow = true;
                    uint ovSlot = 0u;
                    InterlockedAdd(gModernTileBins[numTiles], 1u, ovSlot);
                    if (ovSlot < MODERN_MAX_OVERFLOW_TRIS)
                    {
                        gModernTileBins[overflowBase + ovSlot] = subTriId;
                    }
                }
            }
        }
    }
}

// Stage 1A (1 thread per meshlet job!): Frustum-culls in current camera `u` and partitions in-frustum
// meshlets into Phase 1 visible queue (`VkDispatchIndirectCommand` @ word 0) vs Phase 2 temporal-occluded
// candidate queue (`VkDispatchIndirectCommand` @ word 4).
[shader("compute")]
[numthreads(64, 1, 1)]
void csClassifyMeshletsPhase1(uint3 dtid : SV_DispatchThreadID)
{
    ModernGpuUniforms mu = gModernUniforms[0];
    uint jobIdx = dtid.x;
    if (jobIdx >= mu.modernCounts.x)
    {
        return;
    }
    GpuFrameUniforms u = mu.frame;
    uint width = u.countsAndFlags.x;
    uint height = u.countsAndFlags.y;
    if (width == 0u || height == 0u)
    {
        return;
    }
    uint tilesX = (width + MODERN_TILE_PX - 1u) / MODERN_TILE_PX;
    uint tilesY = (height + MODERN_TILE_PX - 1u) / MODERN_TILE_PX;
    uint numTiles = tilesX * tilesY;

    uint2 job = gMeshletJobs[jobIdx];
    GpuModernInstance inst = gInstances[job.x];
    GpuModernMeshlet ml = gMeshlets[job.y];
    if (ml.triCount == 0u)
    {
        return;
    }

    if (ml.isDeformable == 0u)
    {
        float3 worldCenter = transformPoint3x4(inst, ml.boundSphere.xyz);
        float worldR = ml.boundSphere.w * computeInstanceMaxScale(inst);
        float3 camC = worldToCameraBasis(u, worldCenter);
        float tanY = max(u.cameraEyeFov.w, 1e-3);
        float tanX = max(tanY * max(u.cameraForwardAspect.w, 1e-3), 1e-3);
        float secX = sqrt(1.0 + tanX * tanX);
        float secY = sqrt(1.0 + tanY * tanY);

        bool inFrustum = (camC.z + worldR >= NEAR_CLIP_Z)
            && (camC.z * tanX + worldR * secX >= abs(camC.x))
            && (camC.z * tanY + worldR * secY >= abs(camC.y));
        if (!inFrustum)
        {
            uint prevCulled = 0u;
            InterlockedAdd(gModernTileBins[numTiles + 2u], 1u, prevCulled);
            return;
        }

        if ((mu.modernCounts.y & 0x80000000u) != 0u)
        {
            float3 relP = worldCenter - mu.prevCamEyeFov.xyz;
            float3 prevCamC = float3(
                dot(relP, mu.prevCamRightPad.xyz),
                dot(relP, mu.prevCamUpPad.xyz),
                dot(relP, mu.prevCamFwdAspect.xyz));
            if (isSphereOccludedAgainstHiZ(
                    prevCamC,
                    worldR,
                    max(mu.prevCamEyeFov.w, 1e-3),
                    max(mu.prevCamFwdAspect.w, 1e-3),
                    width,
                    height))
            {
                uint candSlot = 0u;
                InterlockedAdd(gIndirectAndQueues[4], 1u, candSlot);
                if (candSlot < MODERN_INDIRECT_QUEUE_CAP)
                {
                    gIndirectAndQueues[MODERN_PHASE2_QUEUE_BASE + candSlot] = jobIdx;
                }
                return;
            }
        }
    }

    uint visSlot = 0u;
    InterlockedAdd(gIndirectAndQueues[0], 1u, visSlot);
    if (visSlot < MODERN_INDIRECT_QUEUE_CAP)
    {
        gIndirectAndQueues[16u + visSlot] = jobIdx;
    }
}

// Stage 1B (`vkCmdDispatchIndirect` @ offset 0): Clips & bins ONLY Phase 1 surviving meshlets!
[shader("compute")]
[numthreads(64, 1, 1)]
void csBinCompactedPhase1(
    uint3 groupId : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    uint count = min(gIndirectAndQueues[0], MODERN_INDIRECT_QUEUE_CAP);
    if (groupId.x >= count)
    {
        return;
    }
    ModernGpuUniforms mu = gModernUniforms[0];
    GpuFrameUniforms u = mu.frame;
    uint width = u.countsAndFlags.x;
    uint height = u.countsAndFlags.y;
    uint tilesX = (width + MODERN_TILE_PX - 1u) / MODERN_TILE_PX;
    uint tilesY = (height + MODERN_TILE_PX - 1u) / MODERN_TILE_PX;
    uint numTiles = tilesX * tilesY;
    uint listsBase = numTiles + 16u;
    uint overflowBase = listsBase + numTiles * MODERN_MAX_TILE_TRIS;
    uint maxProjTris = max(1024u, mu.modernCounts.w >> 8u);

    uint jobIdx = gIndirectAndQueues[16u + groupId.x];
    uint2 job = gMeshletJobs[jobIdx];
    GpuModernInstance inst = gInstances[job.x];
    GpuModernMeshlet ml = gMeshlets[job.y];
    clipAndBinMeshletTriangle(
        mu, u, width, height, tilesX, numTiles, listsBase, overflowBase, maxProjTris,
        jobIdx, inst, ml, gtid.x, false);
}

// Stage 2B (`vkCmdDispatchIndirect` @ offset 16): Re-tests temporal-occluded candidates against
// CURRENT-FRAME `gHiZMip1` built from Phase 1 occluders, rescuing disoccluded geometry in the SAME frame!
[shader("compute")]
[numthreads(64, 1, 1)]
void csRetestAndBinPhase2(
    uint3 groupId : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    uint count = min(gIndirectAndQueues[4], MODERN_INDIRECT_QUEUE_CAP);
    if (groupId.x >= count)
    {
        return;
    }
    ModernGpuUniforms mu = gModernUniforms[0];
    GpuFrameUniforms u = mu.frame;
    uint width = u.countsAndFlags.x;
    uint height = u.countsAndFlags.y;
    uint tilesX = (width + MODERN_TILE_PX - 1u) / MODERN_TILE_PX;
    uint tilesY = (height + MODERN_TILE_PX - 1u) / MODERN_TILE_PX;
    uint numTiles = tilesX * tilesY;
    uint listsBase = numTiles + 16u;
    uint overflowBase = listsBase + numTiles * MODERN_MAX_TILE_TRIS;
    uint maxProjTris = max(1024u, mu.modernCounts.w >> 8u);

    uint jobIdx = gIndirectAndQueues[MODERN_PHASE2_QUEUE_BASE + groupId.x];
    uint2 job = gMeshletJobs[jobIdx];
    GpuModernInstance inst = gInstances[job.x];
    GpuModernMeshlet ml = gMeshlets[job.y];

    float3 worldCenter = transformPoint3x4(inst, ml.boundSphere.xyz);
    float worldR = ml.boundSphere.w * computeInstanceMaxScale(inst);
    float3 currCamC = worldToCameraBasis(u, worldCenter);
    if (isSphereOccludedAgainstHiZ(
            currCamC,
            worldR,
            max(u.cameraEyeFov.w, 1e-3),
            max(u.cameraForwardAspect.w, 1e-3),
            width,
            height))
    {
        if (gtid.x == 0u)
        {
            uint p0 = 0u;
            uint p1 = 0u;
            InterlockedAdd(gModernTileBins[numTiles + 2u], 1u, p0);
            InterlockedAdd(gModernTileBins[numTiles + 1u], ml.triCount, p1);
        }
        return;
    }

    // Disoccluded in current frame! Rescue immediately with zero 1-frame popping:
    if (gtid.x == 0u)
    {
        uint prevDis = 0u;
        InterlockedAdd(gModernTileBins[numTiles + 4u], 1u, prevDis);
    }
    clipAndBinMeshletTriangle(
        mu, u, width, height, tilesX, numTiles, listsBase, overflowBase, maxProjTris,
        jobIdx, inst, ml, gtid.x, false);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csRasterDepthPrepass(
    uint3 groupId : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    ModernGpuUniforms mu = gModernUniforms[0];
    uint jobIdx = groupId.x;
    if (jobIdx >= mu.modernCounts.x)
    {
        return;
    }
    GpuFrameUniforms u = mu.frame;
    uint width = u.countsAndFlags.x;
    uint height = u.countsAndFlags.y;
    if (width == 0u || height == 0u)
    {
        return;
    }

    uint tilesX = (width + MODERN_TILE_PX - 1u) / MODERN_TILE_PX;
    uint tilesY = (height + MODERN_TILE_PX - 1u) / MODERN_TILE_PX;
    uint numTiles = tilesX * tilesY;
    uint listsBase = numTiles + 16u;
    uint overflowBase = listsBase + numTiles * MODERN_MAX_TILE_TRIS;
    uint maxProjTris = max(1024u, mu.modernCounts.w >> 8u);

    uint2 job = gMeshletJobs[jobIdx];
    GpuModernInstance inst = gInstances[job.x];
    GpuModernMeshlet ml = gMeshlets[job.y];
    if (ml.triCount == 0u)
    {
        return;
    }

    if (ml.isDeformable == 0u)
    {
        float3 worldCenter = transformPoint3x4(inst, ml.boundSphere.xyz);
        float worldR = ml.boundSphere.w * computeInstanceMaxScale(inst);
        float3 camC = worldToCameraBasis(u, worldCenter);
        float tanY = max(u.cameraEyeFov.w, 1e-3);
        float tanX = max(tanY * max(u.cameraForwardAspect.w, 1e-3), 1e-3);
        float secX = sqrt(1.0 + tanX * tanX);
        float secY = sqrt(1.0 + tanY * tanY);

        bool inFrustum = (camC.z + worldR >= NEAR_CLIP_Z)
            && (camC.z * tanX + worldR * secX >= abs(camC.x))
            && (camC.z * tanY + worldR * secY >= abs(camC.y));
        if (!inFrustum)
        {
            if (gtid.x == 0u)
            {
                uint prevCulled = 0u;
                InterlockedAdd(gModernTileBins[numTiles + 2u], 1u, prevCulled);
            }
            return;
        }

        if ((mu.modernCounts.y & 0x80000000u) != 0u)
        {
            float3 relP = worldCenter - mu.prevCamEyeFov.xyz;
            float3 prevCamC = float3(
                dot(relP, mu.prevCamRightPad.xyz),
                dot(relP, mu.prevCamUpPad.xyz),
                dot(relP, mu.prevCamFwdAspect.xyz));
            if (isSphereOccludedAgainstHiZ(
                    prevCamC,
                    worldR,
                    max(mu.prevCamEyeFov.w, 1e-3),
                    max(mu.prevCamFwdAspect.w, 1e-3),
                    width,
                    height))
            {
                if (gtid.x == 0u)
                {
                    uint p0 = 0u;
                    uint p1 = 0u;
                    InterlockedAdd(gModernTileBins[numTiles + 2u], 1u, p0);
                    InterlockedAdd(gModernTileBins[numTiles + 1u], ml.triCount, p1);
                }
                return;
            }
        }
    }

    clipAndBinMeshletTriangle(
        mu, u, width, height, tilesX, numTiles, listsBase, overflowBase, maxProjTris,
        jobIdx, inst, ml, gtid.x, true);
}

groupshared GpuModernProjectedTri sModernTriBatch[MODERN_LDS_BATCH];
groupshared uint sTileMinDepthBits;

void evaluateProjectedSubTri(
    GpuModernProjectedTri proj,
    float2 p,
    uint tileMinDepthBits,
    inout uint bestDepthBits,
    inout uint bestTriPlus1,
    inout uint bestBaryPacked)
{
    uint triMaxBits = asuint(max(proj.pC_invZAB.z, max(proj.pC_invZAB.w, proj.invZC_baryA_meta.x)));
    if (triMaxBits < tileMinDepthBits)
    {
        return;
    }

    float2 d = p - proj.pC_invZAB.xy;
    float lA = d.x * proj.gradAB.x + d.y * proj.gradAB.y;
    float lB = d.x * proj.gradAB.z + d.y * proj.gradAB.w;
    float lC = 1.0 - lA - lB;
    if (lA < -1e-5 || lB < -1e-5 || lC < -1e-5)
    {
        return;
    }

    float invZA = proj.pC_invZAB.z;
    float invZB = proj.pC_invZAB.w;
    float invZC = proj.invZC_baryA_meta.x;
    float invZ = max(lA * invZA + lB * invZB + lC * invZC, 1e-6);
    uint depthKey = asuint(invZ);
    uint packedMeta = asuint(proj.invZC_baryA_meta.w);
    uint drawTriIdx = packedMeta & 0x3FFFFFFFu;
    uint candTriPlus1 = drawTriIdx + 1u;

    if (depthKey < bestDepthBits || (depthKey == bestDepthBits && bestTriPlus1 != 0u && candTriPlus1 >= bestTriPlus1))
    {
        return;
    }

    float zInterp = 1.0 / invZ;
    float wA = (lA * invZA) * zInterp;
    float wB = (lB * invZB) * zInterp;
    float wC = max(0.0, 1.0 - wA - wB);
    float origBaryY = proj.invZC_baryA_meta.y * wA + proj.baryBC.x * wB + proj.baryBC.z * wC;
    float origBaryZ = proj.invZC_baryA_meta.z * wA + proj.baryBC.y * wB + proj.baryBC.w * wC;

    if ((packedMeta & 0x80000000u) != 0u)
    {
        float origBaryX = max(0.0, 1.0 - origBaryY - origBaryZ);
        uint cutInstIdx = 0u;
        uint cutI0 = 0u;
        uint cutI1 = 0u;
        uint cutI2 = 0u;
        fetchModernDrawTriangle(drawTriIdx, cutInstIdx, cutI0, cutI1, cutI2);
        GpuModernVertex v0 = gVertices[cutI0];
        GpuModernVertex v1 = gVertices[cutI1];
        GpuModernVertex v2 = gVertices[cutI2];
        float2 uv = (float2(v0.u, v0.v) * origBaryX
                   + float2(v1.u, v1.v) * origBaryY
                   + float2(v2.u, v2.v) * origBaryZ) * proj.alphaCutParams.y;
        float4 texSample = sampleAtlasTileLod(asuint(proj.alphaCutParams.w), uv, 0.0);
        if (texSample.a * proj.alphaCutParams.z < proj.alphaCutParams.x)
        {
            return;
        }
    }

    bestDepthBits = depthKey;
    bestTriPlus1 = candTriPlus1;
    uint bU = uint(clamp(origBaryY, 0.0, 1.0) * 65535.0 + 0.5) & 0xFFFFu;
    uint bV = uint(clamp(origBaryZ, 0.0, 1.0) * 65535.0 + 0.5) & 0xFFFFu;
    bestBaryPacked = bU | (bV << 16u);
}

void runTileVis64Raster(
    uint3 groupId,
    uint3 dtid,
    uint groupIndex,
    bool mergeExisting)
{
    GpuFrameUniforms u = gModernUniforms[0].frame;
    uint width = u.countsAndFlags.x;
    uint height = u.countsAndFlags.y;
    uint tilesX = (width + MODERN_TILE_PX - 1u) / MODERN_TILE_PX;
    uint tilesY = (height + MODERN_TILE_PX - 1u) / MODERN_TILE_PX;
    uint numTiles = tilesX * tilesY;
    uint tileIdx = groupId.y * tilesX + groupId.x;

    bool activePx = (dtid.x < width) && (dtid.y < height);
    uint rawCount = (tileIdx < numTiles) ? gModernTileBins[tileIdx] : 0u;
    if (rawCount == 0u)
    {
        if (!mergeExisting && activePx)
        {
            uint pxIdx = dtid.y * width + dtid.x;
            gBestDepthBits[pxIdx] = 0u;
            gVis64Buffer[pxIdx] = uint2(0u, 0u);
        }
        return;
    }

    uint listsBase = numTiles + 16u;
    uint tileListOff = listsBase + tileIdx * MODERN_MAX_TILE_TRIS;
    uint binnedCount = min(rawCount, MODERN_MAX_TILE_TRIS);
    float2 p = float2(float(dtid.x) + 0.5, float(dtid.y) + 0.5);

    uint bestDepthBits = 0u;
    uint bestTriPlus1 = 0u;
    uint bestBaryPacked = 0u;
    if (mergeExisting && activePx)
    {
        uint pxIdx = dtid.y * width + dtid.x;
        bestDepthBits = gBestDepthBits[pxIdx];
        uint2 prevVis = gVis64Buffer[pxIdx];
        bestTriPlus1 = prevVis.x;
        bestBaryPacked = prevVis.y;
    }
    uint tileMinDepthBits = 0u;

    [loop]
    for (uint batchBase = 0u; batchBase < binnedCount; batchBase += MODERN_LDS_BATCH)
    {
        uint batchLen = min(MODERN_LDS_BATCH, binnedCount - batchBase);
        if (groupIndex < batchLen)
        {
            uint subTriId = gModernTileBins[tileListOff + batchBase + groupIndex];
            sModernTriBatch[groupIndex] = gProjectedTris[subTriId];
        }
        if (groupIndex == 0u)
        {
            sTileMinDepthBits = 0xFFFFFFFFu;
        }
        GroupMemoryBarrierWithGroupSync();

        if (activePx)
        {
            [loop]
            for (uint bi = 0u; bi < batchLen; ++bi)
            {
                evaluateProjectedSubTri(
                    sModernTriBatch[bi],
                    p,
                    tileMinDepthBits,
                    bestDepthBits,
                    bestTriPlus1,
                    bestBaryPacked);
            }
            uint prevMin = 0u;
            InterlockedMin(sTileMinDepthBits, bestDepthBits, prevMin);
        }
        GroupMemoryBarrierWithGroupSync();
        tileMinDepthBits = sTileMinDepthBits;
    }

    if (rawCount > MODERN_MAX_TILE_TRIS && activePx)
    {
        uint overflowBase = listsBase + numTiles * MODERN_MAX_TILE_TRIS;
        uint ovCount = min(gModernTileBins[numTiles], MODERN_MAX_OVERFLOW_TRIS);
        [loop]
        for (uint oi = 0u; oi < ovCount; ++oi)
        {
            uint subTriId = gModernTileBins[overflowBase + oi];
            evaluateProjectedSubTri(
                gProjectedTris[subTriId],
                p,
                tileMinDepthBits,
                bestDepthBits,
                bestTriPlus1,
                bestBaryPacked);
        }
    }

    if (activePx)
    {
        uint pxIdx = dtid.y * width + dtid.x;
        gBestDepthBits[pxIdx] = bestDepthBits;
        gVis64Buffer[pxIdx] = uint2(bestTriPlus1, bestBaryPacked);
    }
}

[shader("compute")]
[numthreads(16, 16, 1)]
void csRasterVis64Write(
    uint3 groupId : SV_GroupID,
    uint3 dtid : SV_DispatchThreadID,
    uint groupIndex : SV_GroupIndex)
{
    runTileVis64Raster(groupId, dtid, groupIndex, false);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void csRasterVis64MergePhase2(
    uint3 groupId : SV_GroupID,
    uint3 dtid : SV_DispatchThreadID,
    uint groupIndex : SV_GroupIndex)
{
    runTileVis64Raster(groupId, dtid, groupIndex, true);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csBuildModernHiZMip(uint3 dtid : SV_DispatchThreadID)
{
    GpuFrameUniforms u = gModernUniforms[0].frame;
    uint srcW = u.countsAndFlags.x;
    uint srcH = u.countsAndFlags.y;
    uint dstW = max(1u, srcW >> 1u);
    uint dstH = max(1u, srcH >> 1u);
    if (dtid.x >= dstW || dtid.y >= dstH)
    {
        return;
    }

    uint x0 = min(dtid.x * 2u, srcW - 1u);
    uint y0 = min(dtid.y * 2u, srcH - 1u);
    uint x1 = min(x0 + 1u, srcW - 1u);
    uint y1 = min(y0 + 1u, srcH - 1u);

    uint b00 = gBestDepthBits[y0 * srcW + x0];
    uint b10 = gBestDepthBits[y0 * srcW + x1];
    uint b01 = gBestDepthBits[y1 * srcW + x0];
    uint b11 = gBestDepthBits[y1 * srcW + x1];
    uint minBits = min(min(b00, b10), min(b01, b11));
    float minInvZ = (minBits == 0u) ? 0.0 : clamp(asfloat(minBits) * NEAR_CLIP_Z, 0.0, 1.0);
    gHiZMip1[dtid.y * dstW + dtid.x] = minInvZ;
}

uint modernPcgHash(uint v)
{
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float modernValueNoise2D(float2 p)
{
    int2 ip = int2(floor(p));
    float2 f = frac(p);
    f = f * f * (3.0 - 2.0 * f);
    uint hx0 = uint(ip.x);
    uint hx1 = uint(ip.x + 1);
    uint hy0 = uint(ip.y) * 4099u;
    uint hy1 = uint(ip.y + 1) * 4099u;
    float v00 = float(modernPcgHash(hx0 ^ hy0) & 0xFFFFu) / 65535.0;
    float v10 = float(modernPcgHash(hx1 ^ hy0) & 0xFFFFu) / 65535.0;
    float v01 = float(modernPcgHash(hx0 ^ hy1) & 0xFFFFu) / 65535.0;
    float v11 = float(modernPcgHash(hx1 ^ hy1) & 0xFFFFu) / 65535.0;
    return lerp(lerp(v00, v10, f.x), lerp(v01, v11, f.x), f.y);
}

float3 evalProceduralSky(GpuFrameUniforms u, float3 rayDir)
{
    float3 toSun = normalize(u.sunDirLux.xyz);
    float sunAmt = max(dot(rayDir, toSun), 0.0);
    float upAmt = clamp(rayDir.y * 0.5 + 0.5, 0.0, 1.0);
    float3 zenith = float3(0.11, 0.24, 0.55) * u.fogParams.w;
    float3 horizon = lerp(float3(0.42, 0.52, 0.68), u.sunColorFogDensity.xyz * 0.55, pow(max(toSun.y * 0.5 + 0.5, 0.0), 1.5)) * u.fogParams.w;
    float3 sky = lerp(horizon, zenith, pow(upAmt, 0.65));
    sky *= max(u.skyTintCloudsRot.xyz, float3(0.0, 0.0, 0.0));
    if (u.cloudsColorAlpha.w > 1e-3 && rayDir.y > 0.02)
    {
        float ca = cos(u.skyTintCloudsRot.w);
        float sa = sin(u.skyTintCloudsRot.w);
        float2 domeUv = rayDir.xz / max(rayDir.y + 0.22, 0.15);
        float2 rotUv = float2(domeUv.x * ca - domeUv.y * sa, domeUv.x * sa + domeUv.y * ca);
        float2 cUv = rotUv * 1.65 + u.cloudsOffsetPad.xy * 4.0;
        float fbm = 0.62 * modernValueNoise2D(cUv) + 0.38 * modernValueNoise2D(cUv * 2.13 + float2(7.3, 3.1));
        float cloudCov = smoothstep(0.42, 0.82, fbm) * clamp(u.cloudsColorAlpha.w, 0.0, 1.0) * smoothstep(0.02, 0.20, rayDir.y);
        sky = lerp(sky, u.cloudsColorAlpha.xyz * max(u.fogParams.w, 0.25), cloudCov);
    }
    sky += u.sunColorFogDensity.xyz * (pow(sunAmt, 384.0) * 6.5 + pow(sunAmt, 16.0) * 0.25) * u.sunDirLux.w;
    return max(sky, float3(0.0, 0.0, 0.0));
}

float3 agxFilmTonemap(float3 hdr)
{
    float3 x = max(hdr, float3(0.0, 0.0, 0.0));
    float3 num = x * (2.51 * x + 0.03);
    float3 den = x * (2.43 * x + 0.59) + 0.14;
    return clamp(num / max(den, float3(1e-4, 1e-4, 1e-4)), float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));
}

float evalScreenSpaceContactShadow(GpuFrameUniforms u, float3 worldPos, float3 toSun)
{
    uint width = u.countsAndFlags.x;
    uint height = u.countsAndFlags.y;
    float shadow = 1.0;
    [unroll]
    for (uint stepIdx = 1u; stepIdx <= 4u; ++stepIdx)
    {
        float t = float(stepIdx) * 0.18;
        float3 sampleWorld = worldPos + toSun * t;
        float3 camP = worldToCameraBasis(u, sampleWorld);
        if (camP.z <= NEAR_CLIP_Z)
        {
            break;
        }
        float2 spx = projectCamToScreenPx(u, camP);
        if (spx.x < 0.0 || spx.y < 0.0 || spx.x >= float(width) || spx.y >= float(height))
        {
            break;
        }
        uint sx = uint(spx.x);
        uint sy = uint(spx.y);
        uint occBits = gBestDepthBits[sy * width + sx];
        if (occBits > 0u)
        {
            float occZ = 1.0 / max(asfloat(occBits), 1e-6);
            float diff = camP.z - occZ;
            if (diff > 0.045 && diff < 1.35)
            {
                shadow = min(shadow, 0.22);
            }
        }
    }
    return shadow;
}

float3 shadeCookTorranceBrdf(
    float3 N,
    float3 V,
    float3 L,
    float3 albedo,
    float metallic,
    float roughness,
    float3 lightRadiance)
{
    float NdotL = max(dot(N, L), 0.0);
    if (NdotL <= 1e-5)
    {
        return float3(0.0, 0.0, 0.0);
    }
    float NdotV = max(dot(N, V), 1e-4);
    float3 H = normalize(V + L);
    float NdotH = max(dot(N, H), 0.0);
    float VdotH = max(dot(V, H), 0.0);

    float a = max(roughness * roughness, 0.002);
    float a2 = a * a;
    float denom = NdotH * NdotH * (a2 - 1.0) + 1.0;
    float D = a2 / max(PI * denom * denom, 1e-5);

    float k = (roughness + 1.0);
    k = (k * k) * 0.125;
    float Gv = NdotV / (NdotV * (1.0 - k) + k);
    float Gl = NdotL / (NdotL * (1.0 - k) + k);
    float G = Gv * Gl;

    float3 F0 = lerp(float3(0.04, 0.04, 0.04), albedo, metallic);
    float3 F = F0 + (float3(1.0, 1.0, 1.0) - F0) * pow(clamp(1.0 - VdotH, 0.0, 1.0), 5.0);

    float3 spec = (D * G * F) / max(4.0 * NdotV * NdotL, 1e-4);
    float3 kD = (float3(1.0, 1.0, 1.0) - F) * (1.0 - metallic);
    return (kD * albedo * (1.0 / PI) + spec) * lightRadiance * NdotL;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csShadeModernVis64PbrAndPost(uint3 dtid : SV_DispatchThreadID)
{
    ModernGpuUniforms mu = gModernUniforms[0];
    GpuFrameUniforms u = mu.frame;
    uint width = u.countsAndFlags.x;
    uint height = u.countsAndFlags.y;
    if (dtid.x >= width || dtid.y >= height)
    {
        return;
    }

    uint pxIdx = dtid.y * width + dtid.x;
    float sx = ((float(dtid.x) + 0.5) / float(width)) * 2.0 - 1.0;
    float sy = 1.0 - ((float(dtid.y) + 0.5) / float(height)) * 2.0;
    float3 rayDir = normalize(
        u.cameraForwardAspect.xyz
        + u.cameraRightExposure.xyz * (sx * u.cameraEyeFov.w * u.cameraForwardAspect.w)
        + u.cameraUpTime.xyz * (sy * u.cameraEyeFov.w));

    uint2 vis = gVis64Buffer[pxIdx];
    float3 hdrColor = float3(0.0, 0.0, 0.0);

    if (vis.x == 0u)
    {
        hdrColor = evalProceduralSky(u, rayDir);
    }
    else
    {
        uint drawTriIdx = vis.x - 1u;
        float baryU = float(vis.y & 0xFFFFu) / 65535.0;
        float baryV = float((vis.y >> 16u) & 0xFFFFu) / 65535.0;
        float baryW = max(0.0, 1.0 - baryU - baryV);

        uint hitInstIdx = 0u;
        uint hitI0 = 0u;
        uint hitI1 = 0u;
        uint hitI2 = 0u;
        fetchModernDrawTriangle(drawTriIdx, hitInstIdx, hitI0, hitI1, hitI2);
        GpuModernInstance inst = gInstances[hitInstIdx];
        GpuModernVertex v0 = gVertices[hitI0];
        GpuModernVertex v1 = gVertices[hitI1];
        GpuModernVertex v2 = gVertices[hitI2];

        float3 localPos = v0.position * baryW + v1.position * baryU + v2.position * baryV;
        float3 localNrm = v0.normal * baryW + v1.normal * baryU + v2.normal * baryV;
        float2 baseUv = float2(v0.u, v0.v) * baryW + float2(v1.u, v1.v) * baryU + float2(v2.u, v2.v) * baryV;

        float3 worldPos = transformPoint3x4(inst, localPos);
        float3 N = transformNormal3x3(inst, localNrm);
        float3 V = -rayDir;
        if (dot(N, V) < 0.0)
        {
            N = -N;
        }

        uint matIdx = uint(max(0.0, inst.normalRow0.w));
        GpuMaterial mat = gMaterials[matIdx];
        float uvScale = max(mat.roughUvCutoffCoat.y, 0.01);
        float2 uv = baseUv * uvScale;
        float camDist = length(worldPos - u.cameraEyeFov.xyz);
        float mipLod = clamp(log2(max(1.0, camDist * 0.14)), 0.0, 4.0);

        float4 albedoTex = sampleAtlasTileLod(mat.tiles.x, uv, mipLod);
        float3 albedo = pow(max(albedoTex.rgb, float3(0.0, 0.0, 0.0)), float3(2.2, 2.2, 2.2)) * mat.baseColor.rgb;

        if (mat.splatParams.x > 0.5)
        {
            uint maskTile = uint(mat.splatParams.x - 0.5);
            float4 weights = sampleAtlasTileLod(maskTile, baseUv, 0.0);
            float wSum = max(weights.r + weights.g + weights.b + weights.a, 1e-4);
            weights /= wSum;
            float2 detUv = baseUv * max(mat.splatParams.y, 1.0);
            float3 d0 = pow(sampleAtlasTileLod(mat.splatDetailTiles.x, detUv, mipLod).rgb, float3(2.2, 2.2, 2.2));
            float3 d1 = pow(sampleAtlasTileLod(mat.splatDetailTiles.y, detUv, mipLod).rgb, float3(2.2, 2.2, 2.2));
            float3 d2 = pow(sampleAtlasTileLod(mat.splatDetailTiles.z, detUv, mipLod).rgb, float3(2.2, 2.2, 2.2));
            float3 d3 = pow(sampleAtlasTileLod(mat.splatDetailTiles.w, detUv, mipLod).rgb, float3(2.2, 2.2, 2.2));
            albedo = (d0 * weights.r + d1 * weights.g + d2 * weights.b + d3 * weights.a) * mat.baseColor.rgb;
        }

        float4 mrSample = sampleAtlasTileLod(mat.tiles.z, uv, mipLod);
        float roughness = clamp(mat.roughUvCutoffCoat.x * lerp(0.65, 1.35, mrSample.g), 0.045, 1.0);
        float metallic = clamp(mat.emissiveMetallic.w * lerp(0.5, 1.5, mrSample.b), 0.0, 1.0);

        float4 nSample = sampleAtlasTileLod(mat.tiles.y, uv, mipLod);
        float2 nXY = nSample.xy * 2.0 - 1.0;
        float3 upRef = (abs(N.y) < 0.98) ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
        float3 T = normalize(cross(upRef, N));
        float3 B = cross(N, T);
        N = normalize(N + (T * nXY.x + B * nXY.y) * 0.45);

        uint stampCount = (u.countsAndFlags.z >> 10u) & 0x3Fu;
        [loop]
        for (uint si = 0u; si < stampCount; ++si)
        {
            GpuPhysicsSurfaceStamp st = gStamps[si];
            float2 dXz = worldPos.xz - st.posRadius.xz;
            float dist = length(dXz);
            if (dist < st.posRadius.w && st.posRadius.w > 1e-3)
            {
                float wave = sin(dist * 18.0 - st.ageStrengthKind.x * 9.0) * st.ageStrengthKind.y * (1.0 - dist / st.posRadius.w);
                N = normalize(N + float3(dXz.x, 0.0, dXz.y) * (wave * 0.25));
            }
        }

        float3 toSun = normalize(u.sunDirLux.xyz);
        float sunShadow = evalScreenSpaceContactShadow(u, worldPos, toSun);
        float3 sunRad = u.sunColorFogDensity.xyz * (u.sunDirLux.w * 2.65 * sunShadow);
        float3 lit = shadeCookTorranceBrdf(N, V, toSun, albedo, metallic, roughness, sunRad);

        uint lightCount = u.countsAndFlags.z & 0x3FFu;
        [loop]
        for (uint li = 0u; li < lightCount; ++li)
        {
            GpuPunctualLight pl = gLights[li];
            float3 toL = pl.posRange.xyz - worldPos;
            float distSq = dot(toL, toL);
            float range = max(pl.posRange.w, 0.1);
            if (distSq < range * range)
            {
                float dist = sqrt(max(distSq, 1e-4));
                float3 L = toL / dist;
                float atten = pow(clamp(1.0 - pow(dist / range, 4.0), 0.0, 1.0), 2.0) / (distSq + 0.35);
                float spotMask = 1.0;
                if (pl.dirInnerCos.w > -1.5)
                {
                    float cosTheta = dot(-L, normalize(pl.dirInnerCos.xyz));
                    spotMask = smoothstep(pl.outerRadiusShadowVol.x, pl.dirInnerCos.w, cosTheta);
                }
                float3 lRad = pl.colorIntensity.xyz * (pl.colorIntensity.w * 0.025 * atten * spotMask);
                lit += shadeCookTorranceBrdf(N, V, L, albedo, metallic, roughness, lRad);
            }
        }

        float hemiUp = clamp(N.y * 0.5 + 0.5, 0.0, 1.0);
        float3 skyAmb = lerp(float3(0.08, 0.07, 0.06), float3(0.18, 0.28, 0.46) * max(u.fogParams.w, 0.35), hemiUp);
        float giBoost = max(u.colorGradeParams.w, 0.25);
        lit += albedo * (1.0 - metallic * 0.75) * skyAmb * giBoost;
        lit += mat.emissiveMetallic.xyz;

        if ((mat.tiles.w & 1u) != 0u)
        {
            float rim = pow(clamp(1.0 - max(dot(N, V), 0.0), 0.0, 1.0), 3.0);
            lit += float3(1.0, 0.72, 0.18) * (rim * 1.35);
        }

        float fogAmt = 0.0;
        if (u.colorGradeParams.x > u.fogColorStart.w && u.colorGradeParams.x > 0.0)
        {
            fogAmt = clamp((camDist - u.fogColorStart.w) / max(u.colorGradeParams.x - u.fogColorStart.w, 0.1), 0.0, 1.0);
        }
        else if (u.sunColorFogDensity.w > 0.0)
        {
            fogAmt = clamp(1.0 - exp(-u.sunColorFogDensity.w * max(camDist - u.fogColorStart.w, 0.0)), 0.0, 0.92);
        }
        float3 fogCol = (u.fogColorStart.x >= 0.0)
            ? u.fogColorStart.xyz
            : evalProceduralSky(u, float3(rayDir.x, max(rayDir.y, 0.02), rayDir.z));
        hdrColor = lerp(lit, fogCol, fogAmt);
    }

    float exposureScale = exp2(clamp(-u.cameraRightExposure.w + 10.5, -6.0, 6.0));
    float3 ldr = agxFilmTonemap(hdrColor * exposureScale);

    uint styleCombo = uint(max(0.0, u.postParams1.w + 0.5));
    uint artStyle = styleCombo / 4u;
    if (artStyle == 2u)
    {
        ldr = floor(ldr * 5.0 + 0.5) / 5.0;
    }
    else if (artStyle == 3u)
    {
        float bayer = float(((dtid.x & 1u) * 2u + (dtid.y & 1u))) * 0.25 - 0.375;
        ldr = clamp(floor(ldr * 15.0 + bayer + 0.5) / 15.0, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));
    }

    float contrast = clamp(u.colorGradeParams.y, 0.25, 3.0);
    float saturation = clamp(u.colorGradeParams.z, 0.0, 3.0);
    ldr = clamp((ldr - 0.5) * contrast + 0.5, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));
    float luma = dot(ldr, float3(0.2126, 0.7152, 0.0722));
    ldr = clamp(lerp(float3(luma, luma, luma), ldr, saturation), float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));

    float2 uv01 = (float2(dtid.xy) + 0.5) / float2(float(width), float(height));
    float2 vigD = uv01 - float2(0.5, 0.5);
    float vig = clamp(1.0 - dot(vigD, vigD) * u.postParams0.z * 1.4, 0.15, 1.0);
    ldr *= vig;

    float3 srgb = pow(clamp(ldr, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0)), float3(1.0 / 2.2, 1.0 / 2.2, 1.0 / 2.2));
    float ppeGrayAmt = clamp(u.ppeColorBaseGray.w, 0.0, 1.0);
    if (ppeGrayAmt > 1e-4)
    {
        float ppeLuma = dot(srgb, u.ppeColorGrayDualityH.xyz);
        srgb = lerp(srgb, float3(ppeLuma, ppeLuma, ppeLuma), ppeGrayAmt);
    }
    if (u.ppeNoiseBlur.x > 0.001)
    {
        float nFps = max(1.0, u.ppeNoiseBlur.z);
        float nGrain = max(1.0, u.ppeNoiseBlur.y);
        uint nStep = uint(max(0.0, floor(u.cameraUpTime.w * nFps)));
        uint gx = uint(floor(float(dtid.x) / nGrain));
        uint gy = uint(floor(float(dtid.y) / nGrain));
        uint nSeed = modernPcgHash((gy * 4099u + gx) ^ (nStep * 1597334677u));
        float nVal = float(nSeed & 0xFFFFu) / 65535.0;
        srgb = lerp(srgb, float3(nVal, nVal, nVal), clamp(u.ppeNoiseBlur.x * 0.45, 0.0, 0.85));
    }
    float3 ppeMul = (dot(u.ppeColorBaseGray.xyz, u.ppeColorBaseGray.xyz) > 1e-5)
        ? (u.ppeColorBaseGray.xyz * 2.0)
        : float3(1.0, 1.0, 1.0);
    srgb = clamp(srgb * ppeMul + u.ppeColorAddDualityV.xyz, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));

    uint r8 = uint(clamp(srgb.r * 255.0 + 0.5, 0.0, 255.0));
    uint g8 = uint(clamp(srgb.g * 255.0 + 0.5, 0.0, 255.0));
    uint b8 = uint(clamp(srgb.b * 255.0 + 0.5, 0.0, 255.0));

    if (mu.modernCounts.z != 0u)
    {
        gFinalRgba[pxIdx] = b8 | (g8 << 8u) | (r8 << 16u) | 0xFF000000u;
    }
    else
    {
        gFinalRgba[pxIdx] = r8 | (g8 << 8u) | (b8 << 16u) | 0xFF000000u;
    }
}
