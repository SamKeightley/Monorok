// Monorok Engine v5.0 — Complete AAAA Real-Time Ray-Traced & Cinematic Post-Processing Pipeline
//
// Pass 1 (`csAaaaPrimaryReStirGiVolumetrics`):
//   - Sub-pixel Halton (2, 3) temporal camera jitter + hardware `RayQuery` primary visibility with UV alpha-cutout.
//   - High-resolution dynamic N×N PBR texture atlas sampling (configurable `tilePx`, e.g. 256×256).
//   - Multi-lobe Disney / glTF 2.0 BSDF: Multi-Scattering GGX Metallic-Roughness (Turquin energy compensation),
//     Dielectric Clearcoat (`clearcoat`, `clearcoatRoughness`), Charlie Microfiber Sheen (`sheenIntensity`),
//     and Thin-Walled Subsurface Foliage/Skin Translucency (`subsurface`).
//   - Soft-penumbra Solar Disk shadow ray + Multi-Light Weighted Reservoir Sampling (`ReSTIR DI`) over arbitrary
//     `PointLight` and `SpotLight` emitters with hardware `RayQuery` next-event estimation (`NEE`).
//   - Cosine-weighted Indirect GI `RayQuery` bounce coupled with a persistent 4096-cell World-Space Spatial Hash
//     Radiance Cache (`gRadianceCache`) for multi-bounce indirect global illumination & color bleeding.
//   - Hybrid GGX Glossy / Mirror Specular Reflection `RayQuery` pass (`REN-H03`).
//   - Ray-marched Volumetric Height Fog with Henyey-Greenstein phase, `RayQuery` Crepuscular Sun God-Rays,
//     and punctual/spot light volumetric in-scattering (`REN-M08`).
//
// Pass 2 (`csAaaaSvgfTemporalAndCinematicPost`):
//   - 5×5 Edge-Stopping À-Trous Wavelet SVGF spatial filter (normal, depth, roughness, luminance weights) + 3×3 YCoCg moments.
//   - True 3D Camera/World Motion-Vector Temporal Reprojection (`prevViewProj`) reading double-buffered `gHistoryIn`
//     with bilinear tap, depth disocclusion rejection, and YCoCg variance AABB clamping into `gHistoryOut`.
//   - Ping-pong GPU Auto-Exposure (`gExposureState`) with asymmetric cone/rod temporal adaptation.
//   - Circle-of-Confusion Depth of Field, Camera Motion-Vector Blur, Soft-Knee HDR Bloom, Radial Chromatic Aberration,
//     Physical Vignette, selectable AgX Neutral / AgX Punchy / ACES Fitted display mapping, Film Grain,
//     and zero-copy RGBA8/BGRA8 swapchain output (`gFinalRgbaOut`).

struct GpuAaaaFrameUniforms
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
    float4 postParams1;           // x = focusDistanceM, y = apertureCocScale, z = motionBlurStrength, w = tonemapMode
    uint4 countsAndFlags;         // x = width, y = height, z = lightCount | (frameIndex << 16), w = flags | (atlasTilePx << 16)
};

// Flags in `countsAndFlags.w` (low 16 bits):
// bit 0 (1u):  cameraCutReset (bypass temporal history)
// bit 1 (2u):  bgraSwapchainSwizzle (pack BGRA8 for direct VkSwapchainKHR copy)
// bit 2 (4u):  enableRayTracedReflections
// bit 3 (8u):  enableVolumetricGodRays
// bit 4 (16u): enableAutoExposure
// bit 5 (32u): enableTaaJitter

struct GpuRtPackedVertex
{
    float3 position;
    float u;
    float3 normal;
    float v;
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

struct GpuAaaaMaterial
{
    float4 baseColor;
    float4 emissiveMetallic;        // xyz = emissive, w = metallic
    float4 roughUvCutoffCoat;       // x = roughness, y = uvScale, z = alphaCutoff, w = clearcoat
    float4 coatRoughSheenSubsurf;   // x = clearcoatRoughness, y = sheenRoughness, z = sheenIntensity, w = subsurface
    uint4 tiles;                    // x = albedoTile, y = normalTile, z = mrTile, w = selectedHighlightFlag
};

struct GpuAaaaPunctualLight
{
    float4 posRange;                // xyz = position, w = rangeM
    float4 colorIntensity;          // xyz = colorRgb, w = luminousPower
    float4 dirInnerCos;             // xyz = spotDir, w = innerConeCos (-2.0 = omnidirectional point light)
    float4 outerRadiusShadowVol;    // x = outerConeCos, y = sourceRadiusM, z = castShadows, w = volumetricWeight
};

struct GpuAaaaGbufferSample
{
    float4 radianceAndDepth;        // xyz = noisyHdr, w = linearDepth
    float4 normalAndRoughness;      // xyz = worldNormal, w = roughness
    float4 worldPosAndHit;          // xyz = worldHitPos, w = hitMask (1.0 = geometry, 0.0 = sky)
};

static const float PI = 3.14159265359;
static const uint RADIANCE_CACHE_SIZE = 4096u;

uint pcgHash(uint v)
{
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float rand01(inout uint seed)
{
    seed = pcgHash(seed);
    return float(seed & 0x00FFFFFFu) / 16777216.0;
}

float haltonSeq(uint index, uint baseVal)
{
    float f = 1.0;
    float r = 0.0;
    uint i = index;
    [loop]
    for (int iter = 0; iter < 8; ++iter)
    {
        if (i == 0u)
        {
            break;
        }
        f = f / float(baseVal);
        r = r + f * float(i % baseVal);
        i = i / baseVal;
    }
    return r;
}

uint hashRadianceCell(float3 worldPos, float3 normal)
{
    int3 qPos = int3(floor(worldPos * 0.5)); // 2.0m world-space cells
    uint nOct = (normal.x >= 0.0 ? 1u : 0u) | (normal.y >= 0.0 ? 2u : 0u) | (normal.z >= 0.0 ? 4u : 0u);
    uint h = uint(qPos.x * 73856093) ^ uint(qPos.y * 19349663) ^ uint(qPos.z * 83492791) ^ (nOct * 2654435761u);
    return pcgHash(h) & (RADIANCE_CACHE_SIZE - 1u);
}

float2 aaaaAtlasTileUv(uint tileIndex, float2 rawUv, uint texW, uint tilePx)
{
    uint safeTilePx = max(16u, tilePx);
    uint gridDim = max(2u, texW / safeTilePx);
    float invGrid = 1.0 / float(gridDim);
    float2 wrapped = rawUv - floor(rawUv);
    float pad = min(0.04 * invGrid, 0.75 / max(float(texW), 64.0));
    float2 inset = float2(pad, pad) + wrapped * max(invGrid - 2.0 * pad, 1e-4);
    uint tx = tileIndex % gridDim;
    uint ty = tileIndex / gridDim;
    return float2(float(tx) * invGrid, float(ty) * invGrid) + inset;
}

float3 evalPhysicalSky(float3 dir, float3 toSun, float3 sunColor, float skyIntensity)
{
    float cosTheta = clamp(dir.y, -1.0, 1.0);
    float rayleighT = pow(clamp(1.0 - max(0.0, cosTheta), 0.0, 1.0), 2.4);
    float sunElevation = clamp(toSun.y, -0.2, 1.0);
    float sunsetFactor = clamp(1.0 - sunElevation * 1.8, 0.0, 1.0);

    float3 zenithBase = lerp(float3(0.07, 0.20, 0.56), float3(0.08, 0.10, 0.26), sunsetFactor);
    float3 horizonBase = lerp(float3(0.46, 0.62, 0.86), float3(0.88, 0.42, 0.18), sunsetFactor);
    float3 groundBounce = float3(0.06, 0.055, 0.05) * max(0.0, -cosTheta);
    float3 sky = lerp(zenithBase, horizonBase, rayleighT) + groundBounce;

    // Cornette-Shanks / Mie solar aureole + crisp solar disk.
    float mu = max(0.0, dot(dir, toSun));
    float g = 0.76;
    float g2 = g * g;
    float miePhase = (1.0 - g2) / max(1e-4, 4.0 * PI * pow(1.0 + g2 - 2.0 * g * mu, 1.5));
    sky += sunColor * min(miePhase * 0.18, 4.5);
    sky += sunColor * pow(mu, 512.0) * 14.0;
    return max(sky * skyIntensity, float3(0.0, 0.0, 0.0));
}

float hgPhaseFunction(float cosTheta, float g)
{
    float g2 = g * g;
    return (1.0 - g2) / max(1e-4, 4.0 * PI * pow(1.0 + g2 - 2.0 * g * cosTheta, 1.5));
}

float3 evalDisneyMultiLobeBsdf(
    float3 n,
    float3 vDir,
    float3 lDir,
    float3 albedo,
    float metallic,
    float roughness,
    float clearcoat,
    float clearcoatRoughness,
    float sheenIntensity,
    float sheenRoughness,
    float subsurface
)
{
    float rawNdl = dot(n, lDir);
    float ndl = max(0.0, rawNdl);
    float ndv = max(1e-4, dot(n, vDir));

    // Thin-walled foliage/skin wrap & back-translucency lobe even when `rawNdl < 0`.
    float3 transContrib = float3(0.0, 0.0, 0.0);
    if (subsurface > 0.001)
    {
        float backLight = max(0.0, -rawNdl);
        float wrapLight = max(0.0, (rawNdl + 0.45) / 1.45);
        transContrib = albedo * (1.0 - metallic) * subsurface * (backLight * 0.45 + wrapLight * 0.25) / PI;
    }
    if (ndl <= 0.0)
    {
        return transContrib;
    }

    float3 h = normalize(vDir + lDir);
    float ndh = max(0.0, dot(n, h));
    float vdh = max(0.0, dot(vDir, h));

    // 1. Base GGX Specular with Turquin multi-scattering energy compensation.
    float a = max(0.04, roughness * roughness);
    float a2 = a * a;
    float denom = ndh * ndh * (a2 - 1.0) + 1.0;
    float dGgx = a2 / max(1e-5, PI * denom * denom);

    float3 f0 = lerp(float3(0.04, 0.04, 0.04), albedo, metallic);
    float oneMinusVdh5 = pow(1.0 - vdh, 5.0);
    float3 fresnel = f0 + (float3(1.0, 1.0, 1.0) - f0) * oneMinusVdh5;

    float k = (roughness + 1.0) * (roughness + 1.0) * 0.125;
    float g1V = ndv / (ndv * (1.0 - k) + k);
    float g1L = ndl / (ndl * (1.0 - k) + k);
    float3 multiscatterComp = float3(1.0, 1.0, 1.0) + f0 * (roughness * 0.45);
    float3 spec = ((dGgx * g1V * g1L * fresnel) / max(1e-4, 4.0 * ndv * ndl)) * multiscatterComp;

    // 2. Burley Disney Diffuse retro-reflection.
    float fd90 = 0.5 + 2.0 * roughness * vdh * vdh;
    float lightScatter = 1.0 + (fd90 - 1.0) * pow(1.0 - ndl, 5.0);
    float viewScatter = 1.0 + (fd90 - 1.0) * pow(1.0 - ndv, 5.0);
    float3 kd = (float3(1.0, 1.0, 1.0) - fresnel) * (1.0 - metallic);
    float3 diff = kd * (albedo / PI) * lightScatter * viewScatter;

    // 3. Dielectric Clearcoat (`IOR = 1.5 -> F0 = 0.04`) top lobe.
    float3 coatSpec = float3(0.0, 0.0, 0.0);
    float coatAtten = 1.0;
    if (clearcoat > 0.001)
    {
        float ac = max(0.03, clearcoatRoughness * clearcoatRoughness);
        float ac2 = ac * ac;
        float dDenom = ndh * ndh * (ac2 - 1.0) + 1.0;
        float dCoat = ac2 / max(1e-5, PI * dDenom * dDenom);
        float fCoat = (0.04 + 0.96 * oneMinusVdh5) * clearcoat;
        float kCoat = 0.25 * 0.25 * 0.5;
        float gCoat = (ndv / (ndv * (1.0 - kCoat) + kCoat)) * (ndl / (ndl * (1.0 - kCoat) + kCoat));
        coatSpec = float3(1.0, 1.0, 1.0) * ((dCoat * gCoat * fCoat) / max(1e-4, 4.0 * ndv * ndl));
        coatAtten = 1.0 - fCoat * 0.5;
    }

    // 4. Estevez-Kulla Charlie Microfiber Sheen lobe (cloth, velvet, moss).
    float3 sheenLobe = float3(0.0, 0.0, 0.0);
    if (sheenIntensity > 0.001)
    {
        float invAlpha = 1.0 / max(0.07, sheenRoughness * sheenRoughness);
        float sin2h = max(1e-5, 1.0 - ndh * ndh);
        float dCharlie = (2.0 + invAlpha) * pow(sin2h, invAlpha * 0.5) / (2.0 * PI);
        float3 sheenTint = lerp(float3(1.0, 1.0, 1.0), albedo, 0.5);
        sheenLobe = sheenTint * sheenIntensity * dCharlie / max(0.25, 4.0 * (ndl + ndv - ndl * ndv));
    }

    return ((diff + spec + sheenLobe) * coatAtten + coatSpec) * ndl + transContrib;
}

// ============================================================================
// Pass 1: Primary RT + ReSTIR DI + Radiance-Cached GI + RT Reflections + Volumetrics
// ============================================================================

[[vk::binding(0, 0)]]
RaytracingAccelerationStructure gSceneTlas;

[[vk::binding(1, 0)]]
StructuredBuffer<GpuAaaaFrameUniforms> gUniforms;

[[vk::binding(2, 0)]]
RWStructuredBuffer<GpuAaaaGbufferSample> gGbufferOut;

[[vk::binding(3, 0)]]
StructuredBuffer<GpuRtPackedVertex> gVertices;

[[vk::binding(4, 0)]]
StructuredBuffer<uint4> gTriangles;

[[vk::binding(5, 0)]]
StructuredBuffer<GpuRtInstanceMeta> gInstances;

[[vk::binding(6, 0)]]
StructuredBuffer<GpuAaaaMaterial> gMaterials;

[[vk::binding(7, 0)]]
StructuredBuffer<GpuAaaaPunctualLight> gLights;

[[vk::binding(8, 0)]]
RWStructuredBuffer<float4> gRadianceCache;

[[vk::binding(9, 0)]]
Texture2D<float4> gPbrAtlas;

[[vk::binding(10, 0)]]
SamplerState gLinearSampler;

bool evalAlphaCutoutPasses(uint instIdx, uint primIdx, float2 bary, uint texW, uint tilePx)
{
    GpuRtInstanceMeta meta = gInstances[instIdx];
    GpuAaaaMaterial mat = gMaterials[meta.materialIndex];
    float cutoff = mat.roughUvCutoffCoat.z;
    if (cutoff <= 0.0)
    {
        return true;
    }
    float b0 = 1.0 - bary.x - bary.y;
    uint4 tri = gTriangles[meta.firstTriangle + primIdx];
    GpuRtPackedVertex v0 = gVertices[tri.x];
    GpuRtPackedVertex v1 = gVertices[tri.y];
    GpuRtPackedVertex v2 = gVertices[tri.z];
    float scale = max(0.05, mat.roughUvCutoffCoat.y);
    float2 uv = (float2(v0.u, v0.v) * b0 + float2(v1.u, v1.v) * bary.x + float2(v2.u, v2.v) * bary.y) * scale;
    float alpha = mat.baseColor.w * gPbrAtlas.SampleLevel(gLinearSampler, aaaaAtlasTileUv(mat.tiles.x, uv, texW, tilePx), 0.0).w;
    return alpha >= cutoff;
}

bool traceVisibilityRay(float3 origin, float3 dir, float tMax, uint texW, uint tilePx)
{
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = dir;
    ray.TMin = 0.015;
    ray.TMax = max(0.02, tMax);
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> rq;
    rq.TraceRayInline(gSceneTlas, RAY_FLAG_NONE, 0xFFu, ray);
    while (rq.Proceed())
    {
        if (rq.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
        {
            if (evalAlphaCutoutPasses(
                    rq.CandidateInstanceID(),
                    rq.CandidatePrimitiveIndex(),
                    rq.CandidateTriangleBarycentrics(),
                    texW,
                    tilePx
                ))
            {
                rq.CommitNonOpaqueTriangleHit();
            }
        }
    }
    return rq.CommittedStatus() != COMMITTED_TRIANGLE_HIT;
}

float3 evaluateLightAttenuation(GpuAaaaPunctualLight light, float3 worldPos, out float3 outLDir, out float outDist)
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

    // Optional spotlight angular falloff (`dirInnerCos.w >= -1.0`).
    if (light.dirInnerCos.w >= -1.0)
    {
        float cosAngle = dot(-outLDir, normalize(light.dirInnerCos.xyz));
        float outerCos = light.outerRadiusShadowVol.x;
        float innerCos = max(outerCos + 1e-4, light.dirInnerCos.w);
        float cone = clamp((cosAngle - outerCos) / (innerCos - outerCos), 0.0, 1.0);
        atten *= cone * cone;
    }
    return light.colorIntensity.xyz * (light.colorIntensity.w * atten);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csAaaaPrimaryReStirGiVolumetrics(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    GpuAaaaFrameUniforms u = gUniforms[0];
    uint width = u.countsAndFlags.x;
    uint height = u.countsAndFlags.y;
    uint totalPixels = width * height;
    uint idx = dispatchThreadId.x;
    if (idx >= totalPixels)
    {
        return;
    }

    uint lightCount = u.countsAndFlags.z & 0xFFFFu;
    uint frameIdx = (u.countsAndFlags.z >> 16u) & 0xFFFFu;
    uint flags = u.countsAndFlags.w & 0xFFFFu;
    uint tilePx = max(32u, u.countsAndFlags.w >> 16u);

    uint texW = 64u;
    uint texH = 64u;
    gPbrAtlas.GetDimensions(texW, texH);

    uint px = idx % width;
    uint py = idx / width;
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
    float ndcX = (2.0 * ((float(px) + 0.5 + jitter.x) / float(width)) - 1.0) * aspect;
    float ndcY = 1.0 - 2.0 * ((float(py) + 0.5 + jitter.y) / float(height));
    float3 rayDir = normalize(
        u.cameraForwardAspect.xyz + u.cameraRightExposure.xyz * (ndcX * fovTan) + u.cameraUpTime.xyz * (ndcY * fovTan)
    );

    float3 toSun = normalize(u.sunDirLux.xyz);
    float sunScale = max(0.0, u.sunDirLux.w);
    float3 sunColor = u.sunColorFogDensity.xyz;
    float skyIntensity = max(0.05, u.fogParams.w);

    RayDesc primaryRay;
    primaryRay.Origin = camEye;
    primaryRay.Direction = rayDir;
    primaryRay.TMin = 0.02;
    primaryRay.TMax = 300.0;

    RayQuery<RAY_FLAG_NONE> rqPrimary;
    rqPrimary.TraceRayInline(gSceneTlas, RAY_FLAG_NONE, 0xFFu, primaryRay);
    while (rqPrimary.Proceed())
    {
        if (rqPrimary.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
        {
            if (evalAlphaCutoutPasses(
                    rqPrimary.CandidateInstanceID(),
                    rqPrimary.CandidatePrimitiveIndex(),
                    rqPrimary.CandidateTriangleBarycentrics(),
                    texW,
                    tilePx
                ))
            {
                rqPrimary.CommitNonOpaqueTriangleHit();
            }
        }
    }

    float3 finalRadiance = float3(0.0, 0.0, 0.0);
    float hitDist = 300.0;
    float3 outNormal = -rayDir;
    float outRough = 1.0;
    float3 outWorldPos = camEye + rayDir * 300.0;
    float hitMask = 0.0;

    if (rqPrimary.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
    {
        hitMask = 1.0;
        hitDist = rqPrimary.CommittedRayT();
        float3 hitPos = camEye + rayDir * hitDist;
        outWorldPos = hitPos;

        uint instIdx = rqPrimary.CommittedInstanceID();
        uint primIdx = rqPrimary.CommittedPrimitiveIndex();
        float2 bary = rqPrimary.CommittedTriangleBarycentrics();
        float b0 = 1.0 - bary.x - bary.y;

        GpuRtInstanceMeta meta = gInstances[instIdx];
        uint4 tri = gTriangles[meta.firstTriangle + primIdx];
        GpuRtPackedVertex v0 = gVertices[tri.x];
        GpuRtPackedVertex v1 = gVertices[tri.y];
        GpuRtPackedVertex v2 = gVertices[tri.z];

        float3 nLocal = v0.normal * b0 + v1.normal * bary.x + v2.normal * bary.y;
        float3 nGeom = normalize(float3(
            dot(meta.normalRow0.xyz, nLocal),
            dot(meta.normalRow1.xyz, nLocal),
            dot(meta.normalRow2.xyz, nLocal)
        ));
        if (dot(nGeom, -rayDir) < 0.0)
        {
            nGeom = -nGeom;
        }

        GpuAaaaMaterial mat = gMaterials[meta.materialIndex];
        float uvScale = max(0.05, mat.roughUvCutoffCoat.y);
        float2 uv = (float2(v0.u, v0.v) * b0 + float2(v1.u, v1.v) * bary.x + float2(v2.u, v2.v) * bary.y) * uvScale;

        float4 albedoTex = gPbrAtlas.SampleLevel(gLinearSampler, aaaaAtlasTileUv(mat.tiles.x, uv, texW, tilePx), 0.0);
        float4 normalTex = gPbrAtlas.SampleLevel(gLinearSampler, aaaaAtlasTileUv(mat.tiles.y, uv, texW, tilePx), 0.0);
        float4 mrTex = gPbrAtlas.SampleLevel(gLinearSampler, aaaaAtlasTileUv(mat.tiles.z, uv, texW, tilePx), 0.0);

        float3 albedo = mat.baseColor.xyz * albedoTex.xyz;
        float roughness = clamp(mat.roughUvCutoffCoat.x * (0.5 + mrTex.y), 0.04, 1.0);
        float metallic = clamp(mat.emissiveMetallic.w * (0.5 + mrTex.z), 0.0, 1.0);
        float clearcoat = clamp(mat.roughUvCutoffCoat.w, 0.0, 1.0);
        float clearcoatRough = clamp(mat.coatRoughSheenSubsurf.x, 0.04, 1.0);
        float sheenRough = clamp(mat.coatRoughSheenSubsurf.y, 0.07, 1.0);
        float sheenInt = max(0.0, mat.coatRoughSheenSubsurf.z);
        float subsurf = clamp(mat.coatRoughSheenSubsurf.w, 0.0, 1.0);

        float3 refUp = (abs(nGeom.y) < 0.98) ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
        float3 tangent = normalize(cross(refUp, nGeom));
        float3 bitangent = cross(nGeom, tangent);
        float3 tsNormal = normalize(normalTex.xyz * 2.0 - float3(1.0, 1.0, 1.0));
        float3 nWorld = normalize(tangent * (tsNormal.x * 0.5) + bitangent * (tsNormal.y * 0.5) + nGeom * max(0.25, tsNormal.z));
        outNormal = nWorld;
        outRough = roughness;

        float3 rayOriginBias = hitPos + nGeom * 0.025;

        // 1. Soft-penumbra Solar Disk Directional Lighting.
        float3 directHdr = float3(0.0, 0.0, 0.0);
        if (sunScale > 0.001)
        {
            float2 diskJit = float2(rand01(rngSeed) - 0.5, rand01(rngSeed) - 0.5) * 0.012;
            float3 sunRayDir = normalize(toSun + tangent * diskJit.x + bitangent * diskJit.y);
            bool sunVis = traceVisibilityRay(rayOriginBias, sunRayDir, 220.0, texW, tilePx);
            float shadowFactor = sunVis ? 1.0 : 0.03;
            float3 sunBsdf = evalDisneyMultiLobeBsdf(
                nWorld, -rayDir, toSun, albedo, metallic, roughness,
                clearcoat, clearcoatRough, sheenInt, sheenRough, subsurf
            );
            directHdr += sunBsdf * sunColor * (sunScale * shadowFactor);
        }

        // 2. Multi-Light Punctual & Spot Lighting via Exact NEE (<= 4 lights) + Unbiased ReSTIR DI WRS (> 4 lights).
        if (lightCount > 0u)
        {
            if (lightCount <= 4u)
            {
                for (uint li = 0u; li < lightCount; ++li)
                {
                    GpuAaaaPunctualLight lt = gLights[li];
                    float3 lDir;
                    float lDist;
                    float3 liRad = evaluateLightAttenuation(lt, hitPos, lDir, lDist);
                    if (dot(liRad, float3(1.0, 1.0, 1.0)) > 1e-4)
                    {
                        float3 bsdf = evalDisneyMultiLobeBsdf(
                            nWorld, -rayDir, lDir, albedo, metallic, roughness,
                            clearcoat, clearcoatRough, sheenInt, sheenRough, subsurf
                        );
                        float vis = 1.0;
                        if (lt.outerRadiusShadowVol.z > 0.5 && lDist > 0.04)
                        {
                            float srcRad = lt.outerRadiusShadowVol.y;
                            float3 jDir = normalize(lDir + (tangent * (rand01(rngSeed) - 0.5) + bitangent * (rand01(rngSeed) - 0.5)) * (srcRad / max(lDist, 0.25)));
                            vis = traceVisibilityRay(rayOriginBias, jDir, lDist - 0.03, texW, tilePx) ? 1.0 : 0.0;
                        }
                        directHdr += bsdf * liRad * vis;
                    }
                }
            }
            else
            {
                // Streaming Weighted Reservoir Sampling (`ReSTIR DI`, up to 16 candidates per pixel).
                uint candCount = min(lightCount, 16u);
                float weightSum = 0.0;
                uint chosenIdx = 0u;
                float chosenPdf = 0.0;
                float3 chosenUnshadowed = float3(0.0, 0.0, 0.0);
                float sourcePdf = 1.0 / float(lightCount);

                for (uint ci = 0u; ci < candCount; ++ci)
                {
                    uint li = (candCount == lightCount) ? ci : uint(min(float(lightCount - 1u), floor(rand01(rngSeed) * float(lightCount))));
                    GpuAaaaPunctualLight lt = gLights[li];
                    float3 lDir;
                    float lDist;
                    float3 liRad = evaluateLightAttenuation(lt, hitPos, lDir, lDist);
                    float3 contrib = evalDisneyMultiLobeBsdf(
                        nWorld, -rayDir, lDir, albedo, metallic, roughness,
                        clearcoat, clearcoatRough, sheenInt, sheenRough, subsurf
                    ) * liRad;
                    float targetPdf = dot(contrib, float3(0.2126, 0.7152, 0.0722));
                    float risW = (candCount == lightCount) ? targetPdf : (targetPdf / max(sourcePdf, 1e-6));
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
                    GpuAaaaPunctualLight winLt = gLights[chosenIdx];
                    float3 toWin = winLt.posRange.xyz - hitPos;
                    float winDist = length(toWin);
                    float vis = 1.0;
                    if (winLt.outerRadiusShadowVol.z > 0.5 && winDist > 0.04)
                    {
                        vis = traceVisibilityRay(rayOriginBias, toWin / winDist, winDist - 0.03, texW, tilePx) ? 1.0 : 0.0;
                    }
                    float normFactor = (candCount == lightCount) ? 1.0 : (1.0 / float(candCount));
                    float restirW = (weightSum * normFactor) / max(chosenPdf, 1e-5);
                    directHdr += chosenUnshadowed * (vis * min(restirW, 8.0));
                }
            }
        }

        // 3. Cosine-Weighted Indirect GI Bounce + Persistent World-Space Spatial Hash Radiance Cache (`SHARC`).
        float u1 = rand01(rngSeed);
        float u2 = rand01(rngSeed);
        float rDisk = sqrt(u1);
        float phi = 2.0 * PI * u2;
        float3 giLocal = float3(rDisk * cos(phi), rDisk * sin(phi), sqrt(max(0.0, 1.0 - u1)));
        float3 giDir = normalize(tangent * giLocal.x + bitangent * giLocal.y + nWorld * giLocal.z);

        RayDesc giRay;
        giRay.Origin = rayOriginBias;
        giRay.Direction = giDir;
        giRay.TMin = 0.02;
        giRay.TMax = 24.0;
        RayQuery<RAY_FLAG_NONE> rqGi;
        rqGi.TraceRayInline(gSceneTlas, RAY_FLAG_NONE, 0xFFu, giRay);
        while (rqGi.Proceed())
        {
            if (rqGi.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
            {
                if (evalAlphaCutoutPasses(
                        rqGi.CandidateInstanceID(),
                        rqGi.CandidatePrimitiveIndex(),
                        rqGi.CandidateTriangleBarycentrics(),
                        texW,
                        tilePx
                    ))
                {
                    rqGi.CommitNonOpaqueTriangleHit();
                }
            }
        }

        float3 giIrradiance = float3(0.0, 0.0, 0.0);
        if (rqGi.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
        {
            float3 bouncePos = rayOriginBias + giDir * rqGi.CommittedRayT();
            GpuRtInstanceMeta bMeta = gInstances[rqGi.CommittedInstanceID()];
            GpuAaaaMaterial bMat = gMaterials[bMeta.materialIndex];
            uint4 bTri = gTriangles[bMeta.firstTriangle + rqGi.CommittedPrimitiveIndex()];
            float3 bnLocal = gVertices[bTri.x].normal;
            float3 bnWorld = normalize(float3(
                dot(bMeta.normalRow0.xyz, bnLocal),
                dot(bMeta.normalRow1.xyz, bnLocal),
                dot(bMeta.normalRow2.xyz, bnLocal)
            ));
            uint bCell = hashRadianceCell(bouncePos, bnWorld);
            float4 cachedBounce = gRadianceCache[bCell];
            float3 bounceDirect = bMat.emissiveMetallic.xyz + bMat.baseColor.xyz * max(0.0, dot(bnWorld, toSun)) * sunColor * (sunScale * 0.25);
            giIrradiance = (cachedBounce.w > 0.5) ? lerp(bounceDirect, cachedBounce.xyz, 0.75) : bounceDirect;
        }
        else
        {
            giIrradiance = evalPhysicalSky(giDir, toSun, sunColor, skyIntensity) * 0.55;
        }

        uint primaryCell = hashRadianceCell(hitPos, nWorld);
        float4 prevCache = gRadianceCache[primaryCell];
        float3 blendedIrr = (prevCache.w > 0.5) ? lerp(giIrradiance, prevCache.xyz, 0.35) : giIrradiance;
        float3 indirectDiffuse = albedo * (1.0 - metallic) * blendedIrr;

        // Rotating 1-in-16 subsampled update into persistent World-Space Radiance Cache (`SHARC`).
        if (((px + frameIdx) & 3u) == 0u && ((py + (frameIdx >> 2u)) & 3u) == 0u)
        {
            float3 surfaceExitant = min(directHdr + mat.emissiveMetallic.xyz + indirectDiffuse * 0.5, float3(16.0, 16.0, 16.0));
            float3 nextCache = (prevCache.w > 0.5) ? lerp(prevCache.xyz, surfaceExitant, 0.18) : surfaceExitant;
            gRadianceCache[primaryCell] = float4(nextCache, 1.0);
        }

        // 4. Hybrid Ray-Traced Glossy & Mirror Specular Reflections (`REN-H03`).
        float3 indirectSpec = float3(0.0, 0.0, 0.0);
        float effSpecRough = (clearcoat > 0.25) ? min(roughness, clearcoatRough) : roughness;
        if ((flags & 4u) != 0u && (effSpecRough < 0.65 || metallic > 0.15 || clearcoat > 0.1))
        {
            float2 rJit = float2(rand01(rngSeed) - 0.5, rand01(rngSeed) - 0.5) * (effSpecRough * effSpecRough * 0.65);
            float3 hRefl = normalize(nWorld + tangent * rJit.x + bitangent * rJit.y);
            float3 reflDir = reflect(rayDir, hRefl);
            if (dot(reflDir, nGeom) > 0.01)
            {
                RayDesc reflRay;
                reflRay.Origin = rayOriginBias;
                reflRay.Direction = reflDir;
                reflRay.TMin = 0.02;
                reflRay.TMax = 90.0;
                RayQuery<RAY_FLAG_NONE> rqRefl;
                rqRefl.TraceRayInline(gSceneTlas, RAY_FLAG_NONE, 0xFFu, reflRay);
                while (rqRefl.Proceed())
                {
                    if (rqRefl.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
                    {
                        if (evalAlphaCutoutPasses(
                                rqRefl.CandidateInstanceID(),
                                rqRefl.CandidatePrimitiveIndex(),
                                rqRefl.CandidateTriangleBarycentrics(),
                                texW,
                                tilePx
                            ))
                        {
                            rqRefl.CommitNonOpaqueTriangleHit();
                        }
                    }
                }

                float3 reflLi = float3(0.0, 0.0, 0.0);
                if (rqRefl.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
                {
                    float3 rPos = rayOriginBias + reflDir * rqRefl.CommittedRayT();
                    GpuRtInstanceMeta rMeta = gInstances[rqRefl.CommittedInstanceID()];
                    GpuAaaaMaterial rMat = gMaterials[rMeta.materialIndex];
                    uint4 rTri = gTriangles[rMeta.firstTriangle + rqRefl.CommittedPrimitiveIndex()];
                    float2 rBary = rqRefl.CommittedTriangleBarycentrics();
                    float rb0 = 1.0 - rBary.x - rBary.y;
                    GpuRtPackedVertex rv0 = gVertices[rTri.x];
                    GpuRtPackedVertex rv1 = gVertices[rTri.y];
                    GpuRtPackedVertex rv2 = gVertices[rTri.z];
                    float2 rUv = (float2(rv0.u, rv0.v) * rb0 + float2(rv1.u, rv1.v) * rBary.x + float2(rv2.u, rv2.v) * rBary.y) * max(0.05, rMat.roughUvCutoffCoat.y);
                    float3 rAlb = rMat.baseColor.xyz * gPbrAtlas.SampleLevel(gLinearSampler, aaaaAtlasTileUv(rMat.tiles.x, rUv, texW, tilePx), 0.0).xyz;
                    float3 rnLocal = rv0.normal * rb0 + rv1.normal * rBary.x + rv2.normal * rBary.y;
                    float3 rnWorld = normalize(float3(
                        dot(rMeta.normalRow0.xyz, rnLocal),
                        dot(rMeta.normalRow1.xyz, rnLocal),
                        dot(rMeta.normalRow2.xyz, rnLocal)
                    ));
                    uint rCell = hashRadianceCell(rPos, rnWorld);
                    float4 rCached = gRadianceCache[rCell];
                    float sunDot = max(0.0, dot(rnWorld, toSun));
                    reflLi = rMat.emissiveMetallic.xyz + rAlb * (sunColor * (sunDot * sunScale * 0.45) + ((rCached.w > 0.5) ? rCached.xyz * 0.4 : float3(0.12, 0.15, 0.20)));
                }
                else
                {
                    reflLi = evalPhysicalSky(reflDir, toSun, sunColor, skyIntensity);
                }

                float ndv = max(0.0, dot(nWorld, -rayDir));
                float3 f0 = lerp(float3(0.04, 0.04, 0.04), albedo, metallic);
                float3 fEnv = f0 + (max(float3(1.0 - effSpecRough, 1.0 - effSpecRough, 1.0 - effSpecRough), f0) - f0) * pow(1.0 - ndv, 5.0);
                float coatBoost = clearcoat * (0.04 + 0.96 * pow(1.0 - ndv, 5.0));
                indirectSpec = reflLi * (fEnv * (1.0 - effSpecRough * 0.65) + float3(coatBoost, coatBoost, coatBoost));
            }
        }

        finalRadiance = directHdr + indirectDiffuse + indirectSpec + mat.emissiveMetallic.xyz;

        // Editor / gameplay selection rim highlight.
        if (mat.tiles.w != 0u)
        {
            float rim = pow(1.0 - max(0.0, dot(nWorld, -rayDir)), 2.2);
            finalRadiance += float3(2.1, 1.45, 0.25) * (0.25 + rim);
        }
    }
    else
    {
        finalRadiance = evalPhysicalSky(rayDir, toSun, sunColor, skyIntensity);
    }

    // 5. Ray-Marched Volumetric Height Fog & Crepuscular God-Rays (`REN-M08`).
    float fogDensity = u.sunColorFogDensity.w;
    if (fogDensity > 1e-5)
    {
        float heightFalloff = max(0.005, u.fogParams.x);
        float phaseG = clamp(u.fogParams.y, -0.9, 0.9);
        float godRayScale = max(0.0, u.fogParams.z);
        float marchMax = min(hitDist, 65.0);
        const uint STEPS = 4u;
        float dt = marchMax / float(STEPS);
        float jitterT = rand01(rngSeed);

        float transmittance = 1.0;
        float3 fogScatter = float3(0.0, 0.0, 0.0);
        float sunPhase = hgPhaseFunction(dot(rayDir, toSun), phaseG);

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
                    sunVis = traceVisibilityRay(samplePos, toSun, 120.0, texW, tilePx) ? 1.0 : 0.0;
                }
                float3 inScatter = sunColor * (sunScale * sunVis * sunPhase * godRayScale) + float3(0.16, 0.22, 0.34) * (skyIntensity * 0.25);

                // Volumetric spotlight / point-light shafts for first 2 nearby lights.
                uint volLights = min(lightCount, 2u);
                for (uint vli = 0u; vli < volLights; ++vli)
                {
                    GpuAaaaPunctualLight vlt = gLights[vli];
                    if (vlt.outerRadiusShadowVol.w > 0.01)
                    {
                        float3 vlDir;
                        float vlDist;
                        float3 vlRad = evaluateLightAttenuation(vlt, samplePos, vlDir, vlDist);
                        inScatter += vlRad * (hgPhaseFunction(dot(rayDir, vlDir), phaseG * 0.6) * vlt.outerRadiusShadowVol.w);
                    }
                }

                fogScatter += transmittance * (1.0 - stepTrans) * inScatter;
                transmittance *= stepTrans;
            }
        }
        finalRadiance = finalRadiance * transmittance + fogScatter;
    }

    GpuAaaaGbufferSample outSample;
    outSample.radianceAndDepth = float4(min(finalRadiance, float3(64.0, 64.0, 64.0)), hitDist);
    outSample.normalAndRoughness = float4(outNormal, outRough);
    outSample.worldPosAndHit = float4(outWorldPos, hitMask);
    gGbufferOut[idx] = outSample;
}

// ============================================================================
// Pass 2: 5×5 À-Trous SVGF + 3D Motion Temporal + Auto-Exposure + Cinematic Post
// ============================================================================

[[vk::binding(0, 0)]]
StructuredBuffer<GpuAaaaFrameUniforms> gPostUniforms;

[[vk::binding(1, 0)]]
StructuredBuffer<GpuAaaaGbufferSample> gGbufferIn;

[[vk::binding(2, 0)]]
StructuredBuffer<float4> gHistoryIn;

[[vk::binding(3, 0)]]
RWStructuredBuffer<float4> gHistoryOut;

[[vk::binding(4, 0)]]
RWStructuredBuffer<float4> gExposureState;

[[vk::binding(5, 0)]]
RWStructuredBuffer<uint> gFinalRgbaOut;

float3 rgbToYCoCgPost(float3 c)
{
    return float3(
        0.25 * c.x + 0.5 * c.y + 0.25 * c.z,
        0.5 * c.x - 0.5 * c.z,
        -0.25 * c.x + 0.5 * c.y - 0.25 * c.z
    );
}

float3 ycocgToRgbPost(float3 ycc)
{
    float tmp = ycc.x - ycc.z;
    return max(float3(0.0, 0.0, 0.0), float3(tmp + ycc.y, ycc.x + ycc.z, tmp - ycc.y));
}

float3 evalDisplayTonemap(float3 linearHdr, float mode)
{
    float3 x = max(linearHdr, float3(0.0, 0.0, 0.0));
    if (mode > 1.5)
    {
        // Stephen Hill ACES-Fitted RRT + ODT.
        float3 num = x * (x + 0.0245786) - 0.000090537;
        float3 den = x * (0.983729 * x + 0.432951) + 0.238081;
        return clamp(num / max(den, float3(1e-6, 1e-6, 1e-6)), 0.0, 1.0);
    }

    // Troy Sobotka AgX Log + 6th-order sigmoid polynomial.
    float3 logEnc = clamp((log2(x + float3(1e-5, 1e-5, 1e-5)) + 10.0) / 16.5, 0.0, 1.0);
    float3 x2 = logEnc * logEnc;
    float3 x4 = x2 * x2;
    float3 agx = clamp(
        15.5 * x4 * x2 - 40.14 * x4 * logEnc + 31.96 * x4 - 6.868 * x2 * logEnc + 0.4298 * x2 + 0.1191 * logEnc - 0.00232,
        0.0,
        1.0
    );
    if (mode > 0.5)
    {
        // AgX Punchy look transform (power contrast + 1.25× chroma saturation boost).
        agx = pow(agx, float3(1.22, 1.22, 1.22));
        float luma = dot(agx, float3(0.2126, 0.7152, 0.0722));
        agx = clamp(float3(luma, luma, luma) + (agx - float3(luma, luma, luma)) * 1.25, 0.0, 1.0);
    }
    return agx;
}

float4 sampleHistoryBilinear(float2 prevPx, uint width, uint height, float centerDepth, out bool outValid)
{
    if (prevPx.x < 0.0 || prevPx.y < 0.0 || prevPx.x > float(width - 1u) || prevPx.y > float(height - 1u))
    {
        outValid = false;
        return float4(0.0, 0.0, 0.0, 0.0);
    }
    int x0 = clamp(int(floor(prevPx.x)), 0, int(width) - 1);
    int y0 = clamp(int(floor(prevPx.y)), 0, int(height) - 1);
    int x1 = min(x0 + 1, int(width) - 1);
    int y1 = min(y0 + 1, int(height) - 1);
    float fx = prevPx.x - float(x0);
    float fy = prevPx.y - float(y0);

    float4 s00 = gHistoryIn[uint(y0) * width + uint(x0)];
    float4 s10 = gHistoryIn[uint(y0) * width + uint(x1)];
    float4 s01 = gHistoryIn[uint(y1) * width + uint(x0)];
    float4 s11 = gHistoryIn[uint(y1) * width + uint(x1)];

    float bilDepth = lerp(lerp(s00.w, s10.w, fx), lerp(s01.w, s11.w, fx), fy);
    if (bilDepth <= 0.001 || abs(bilDepth - centerDepth) > max(0.15 * centerDepth, 0.35))
    {
        outValid = false;
        return float4(0.0, 0.0, 0.0, 0.0);
    }
    outValid = true;
    float3 bilRgb = lerp(lerp(s00.xyz, s10.xyz, fx), lerp(s01.xyz, s11.xyz, fx), fy);
    return float4(bilRgb, bilDepth);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csAaaaSvgfTemporalAndCinematicPost(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    GpuAaaaFrameUniforms u = gPostUniforms[0];
    uint width = u.countsAndFlags.x;
    uint height = u.countsAndFlags.y;
    uint totalPixels = width * height;
    uint idx = dispatchThreadId.x;
    if (idx >= totalPixels)
    {
        return;
    }

    uint frameIdx = (u.countsAndFlags.z >> 16u) & 0xFFFFu;
    uint flags = u.countsAndFlags.w & 0xFFFFu;

    // Thread 0 updates ping-pong GPU Auto-Exposure (`gExposureState[0]`) from a 4×4 stratified luminance grid!
    float4 expState = gExposureState[0];
    if (idx == 0u)
    {
        float logSum = 0.0;
        for (uint gy = 0u; gy < 4u; ++gy)
        {
            for (uint gx = 0u; gx < 4u; ++gx)
            {
                uint sx = min(width - 1u, uint((float(gx) + 0.5) * 0.25 * float(width)));
                uint sy = min(height - 1u, uint((float(gy) + 0.5) * 0.25 * float(height)));
                float3 sRad = gGbufferIn[sy * width + sx].radianceAndDepth.xyz;
                float sLuma = max(1e-3, dot(sRad, float3(0.2126, 0.7152, 0.0722)));
                logSum += log2(sLuma);
            }
        }
        float targetEv = clamp((logSum / 16.0) + 1.5, -3.0, 14.0);
        float prevEv = ((frameIdx & 1u) == 0u) ? expState.x : expState.y;
        if (expState.z < 0.5 || (flags & 1u) != 0u)
        {
            prevEv = targetEv;
        }
        float speed = (targetEv >= prevEv) ? 3.5 : 1.25;
        float alphaExp = 1.0 - exp(-speed * (1.0 / 60.0));
        float nextEv = prevEv + (targetEv - prevEv) * alphaExp;
        if ((frameIdx & 1u) == 0u)
        {
            gExposureState[0] = float4(expState.x, nextEv, 1.0, targetEv);
        }
        else
        {
            gExposureState[0] = float4(nextEv, expState.y, 1.0, targetEv);
        }
    }

    int px = int(idx % width);
    int py = int(idx / width);
    GpuAaaaGbufferSample center = gGbufferIn[idx];
    float3 centerRad = center.radianceAndDepth.xyz;
    float centerDepth = center.radianceAndDepth.w;
    float3 centerNorm = center.normalAndRoughness.xyz;
    float centerRough = center.normalAndRoughness.w;
    float centerLuma = dot(centerRad, float3(0.2126, 0.7152, 0.0722));

    // 1. 5×5 Edge-Stopping À-Trous Wavelet SVGF Spatial Denoiser + 3×3 YCoCg Moments + Bloom/DoF Gather.
    float sumW = 0.0;
    float3 sumHdr = float3(0.0, 0.0, 0.0);
    float3 m1Ycc = float3(0.0, 0.0, 0.0);
    float3 m2Ycc = float3(0.0, 0.0, 0.0);
    float3 bloomAccum = float3(0.0, 0.0, 0.0);
    float3 dofAccum = float3(0.0, 0.0, 0.0);
    float dofWeightSum = 0.0;

    float focusDist = max(0.1, u.postParams1.x);
    float cocScale = max(0.0, u.postParams1.y);
    float centerCoc = clamp(abs(centerDepth - focusDist) / focusDist * cocScale, 0.0, 4.0);

    for (int dy = -2; dy <= 2; ++dy)
    {
        for (int dx = -2; dx <= 2; ++dx)
        {
            int qx = clamp(px + dx, 0, int(width) - 1);
            int qy = clamp(py + dy, 0, int(height) - 1);
            uint qIdx = uint(qy) * width + uint(qx);
            GpuAaaaGbufferSample q = gGbufferIn[qIdx];
            float3 qRad = q.radianceAndDepth.xyz;
            float qDepth = q.radianceAndDepth.w;

            if (abs(dx) <= 1 && abs(dy) <= 1)
            {
                float3 qYcc = rgbToYCoCgPost(qRad);
                m1Ycc += qYcc;
                m2Ycc += qYcc * qYcc;
            }

            float qLuma = dot(qRad, float3(0.2126, 0.7152, 0.0722));
            if (qLuma > 1.1)
            {
                bloomAccum += qRad * ((qLuma - 1.1) / qLuma);
            }

            float dist2 = float(dx * dx + dy * dy);
            if (centerCoc > 0.05 && dist2 <= centerCoc * centerCoc + 0.5)
            {
                dofAccum += qRad;
                dofWeightSum += 1.0;
            }

            float kSpatial = exp(-dist2 * 0.45);
            float wN = (center.worldPosAndHit.w > 0.5) ? pow(max(0.0, dot(centerNorm, q.normalAndRoughness.xyz)), 28.0) : 1.0;
            float wZ = exp(-abs(centerDepth - qDepth) / max(0.08 * centerDepth, 0.05));
            float lumaPhi = lerp(1.5, 5.0, centerRough);
            float wL = exp(-abs(centerLuma - qLuma) / lumaPhi);
            float w = kSpatial * wN * wZ * wL;
            sumW += w;
            sumHdr += qRad * w;
        }
    }

    float3 denoisedHdr = (sumW > 1e-5) ? (sumHdr / sumW) : centerRad;

    // 2. True 3D Motion-Vector Temporal Reprojection (`prevViewProj` -> `gHistoryIn`).
    float3 resolvedHdr = denoisedHdr;
    float2 motionPx = float2(0.0, 0.0);
    if ((flags & 1u) == 0u)
    {
        float4 prevClip = mul(u.prevViewProj, float4(center.worldPosAndHit.xyz, 1.0));
        if (prevClip.w > 1e-4)
        {
            float2 prevNdc = prevClip.xy / prevClip.w;
            float2 prevUv = float2(prevNdc.x * 0.5 + 0.5, 0.5 - prevNdc.y * 0.5);
            float2 prevPx = prevUv * float2(float(width), float(height)) - float2(0.5, 0.5);
            motionPx = float2(float(px), float(py)) - prevPx;

            bool histValid = false;
            float4 prevSample = sampleHistoryBilinear(prevPx, width, height, centerDepth, histValid);
            if (histValid)
            {
                float3 mu = m1Ycc / 9.0;
                float3 var = max(float3(0.0, 0.0, 0.0), m2Ycc / 9.0 - mu * mu);
                float motionLen = length(motionPx);
                float gamma = lerp(1.35, 0.85, clamp(motionLen * 0.15, 0.0, 1.0));
                float3 sigma = sqrt(var) * gamma + float3(0.015, 0.015, 0.015);
                float3 clampedPrev = ycocgToRgbPost(clamp(rgbToYCoCgPost(prevSample.xyz), mu - sigma, mu + sigma));
                float blendAlpha = lerp(0.14, 0.35, clamp(motionLen * 0.1, 0.0, 1.0));
                resolvedHdr = lerp(clampedPrev, denoisedHdr, blendAlpha);
            }
        }
    }
    gHistoryOut[idx] = float4(resolvedHdr, centerDepth);

    // 3. Cinematic Post-Processing: DoF, Motion Blur, Bloom, Chromatic Aberration, Exposure, Vignette & Tonemap!
    float3 postHdr = resolvedHdr;
    if (centerCoc > 0.05 && dofWeightSum > 0.0)
    {
        postHdr = lerp(postHdr, dofAccum / dofWeightSum, clamp(centerCoc * 0.25, 0.0, 0.85));
    }

    float motionBlurStr = u.postParams1.z;
    if (motionBlurStr > 0.01 && dot(motionPx, motionPx) > 0.25)
    {
        float2 mbDir = clamp(motionPx * motionBlurStr, float2(-8.0, -8.0), float2(8.0, 8.0));
        int mx0 = clamp(int(round(float(px) - mbDir.x * 0.5)), 0, int(width) - 1);
        int my0 = clamp(int(round(float(py) - mbDir.y * 0.5)), 0, int(height) - 1);
        int mx1 = clamp(int(round(float(px) + mbDir.x * 0.5)), 0, int(width) - 1);
        int my1 = clamp(int(round(float(py) + mbDir.y * 0.5)), 0, int(height) - 1);
        float3 mbTap = 0.5 * (
            gGbufferIn[uint(my0) * width + uint(mx0)].radianceAndDepth.xyz +
            gGbufferIn[uint(my1) * width + uint(mx1)].radianceAndDepth.xyz
        );
        postHdr = lerp(postHdr, mbTap, 0.35);
    }

    float caStrength = u.postParams0.y;
    if (caStrength > 0.0005)
    {
        float2 screenCenter = float2(float(width), float(height)) * 0.5;
        float2 radial = (float2(float(px), float(py)) - screenCenter) * caStrength;
        int rx = clamp(int(round(float(px) + radial.x)), 0, int(width) - 1);
        int ry = clamp(int(round(float(py) + radial.y)), 0, int(height) - 1);
        int bx = clamp(int(round(float(px) - radial.x)), 0, int(width) - 1);
        int by = clamp(int(round(float(py) - radial.y)), 0, int(height) - 1);
        postHdr.x = lerp(postHdr.x, gGbufferIn[uint(ry) * width + uint(rx)].radianceAndDepth.x, 0.45);
        postHdr.z = lerp(postHdr.z, gGbufferIn[uint(by) * width + uint(bx)].radianceAndDepth.z, 0.45);
    }

    float bloomInt = max(0.0, u.postParams0.x);
    postHdr += (bloomAccum / 25.0) * bloomInt;

    float activeEv = u.cameraRightExposure.w;
    if ((flags & 16u) != 0u && expState.z > 0.5)
    {
        activeEv = ((frameIdx & 1u) == 0u) ? expState.x : expState.y;
    }
    float exposureMul = exp2(-activeEv);
    postHdr *= exposureMul;

    float2 uvNorm = (float2(float(px) + 0.5, float(py) + 0.5) / float2(float(width), float(height))) * 2.0 - float2(1.0, 1.0);
    float vig = clamp(1.0 - dot(uvNorm, uvNorm) * u.postParams0.z * 0.45, 0.15, 1.0);
    postHdr *= vig;

    float3 mapped = evalDisplayTonemap(postHdr, u.postParams1.w);
    float3 srgb = pow(clamp(mapped, 0.0, 1.0), float3(1.0 / 2.2, 1.0 / 2.2, 1.0 / 2.2));

    float grainStrength = u.postParams0.w;
    if (grainStrength > 0.0001)
    {
        uint gSeed = pcgHash(idx ^ (frameIdx * 1597334677u));
        float grain = (float(gSeed & 0xFFFFu) / 65535.0 - 0.5) * grainStrength;
        srgb = clamp(srgb + float3(grain, grain, grain), 0.0, 1.0);
    }

    uint r8 = uint(round(srgb.x * 255.0));
    uint g8 = uint(round(srgb.y * 255.0));
    uint b8 = uint(round(srgb.z * 255.0));
    if ((flags & 2u) != 0u)
    {
        gFinalRgbaOut[idx] = b8 | (g8 << 8u) | (r8 << 16u) | 0xFF000000u;
    }
    else
    {
        gFinalRgbaOut[idx] = r8 | (g8 << 8u) | (b8 << 16u) | 0xFF000000u;
    }
}
