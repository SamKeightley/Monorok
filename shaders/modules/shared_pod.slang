// Monorok Engine — Shared renderer / DX12U / VFX / Wave-Probe GPU Structs & Deterministic Hashes
// Included via `#include "modules/shared_pod.slang"` across SPIR-V 1.5 and DXIL SM 6.6.

#pragma once
#ifndef MONOROK_RENDERER_SHARED_POD_SLANG
#define MONOROK_RENDERER_SHARED_POD_SLANG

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
    float4 skyParams0;            // x = skyBlend01, y = skyRotARad, z = skyRotBRad, w = skyFlags (bit0 = cubemaps, bit1 = clouds)
    float4 skyTintCloudsRot;      // xyz = linearSkyTint, w = cloudsRotRad
    float4 cloudsColorAlpha;      // xyz = linearCloudsColor, w = cloudsAlpha
    float4 cloudsOffsetPad;       // xy = cloudsScrollOffset, zw = windVelocity
    float4 ppeColorBaseGray;      // xyz = colorBase (0.5 = neutral), w = grayAmount01
    float4 ppeColorGrayDualityH;  // xyz = colorGrayWeights, w = dualityH
    float4 ppeColorAddDualityV;   // xyz = colorAdd, w = dualityV
    float4 ppeNoiseBlur;          // x = noiseIntensity, y = noiseGrainPx, z = noiseFps, w = blur01
    uint4 countsAndFlags;         // x = width, y = height, z = lightCount10 | (stampCount6 << 10) | (frameIdx << 16), w = flags16 | (atlasTilePx15 << 16) | (atrousActive1 << 31)
    float4 weatherSkyParams0;     // x = cloudCoverage, y = cloudDensity, z = proceduralSkyBlend, w = windGustStrength
    float4 lightningParams;       // xyz = lightningBoltDir, w = lightningFlashIntensity
    float4 emissionParams;        // x = emissionMode, y = emissionIntensity, z = emissionWavePhase, w = lightningBoltSeed
};

struct GpuRtPackedVertex
{
    float3 position;
    float u;
    float3 normal;
    float v;
    float3 prevPosition;
    uint packedColor;
};

struct GpuRtInstanceMeta
{
    float4 normalRow0;
    float4 normalRow1;
    float4 normalRow2;
    float4 prevRow0;
    float4 prevRow1;
    float4 prevRow2;
    uint firstTriangle;
    uint materialIndex;
    uint selectionId;
    uint pad0;
};

struct GpuMaterial
{
    float4 baseColor;               // xyz = albedo / glass tint, w = opacity (< 0.98 & cutoff<=0 => Dielectric Glass)
    float4 emissiveMetallic;        // xyz = emissive, w = metallic
    float4 roughUvCutoffCoat;       // x = roughness, y = uvScale, z = alphaCutoff, w = clearcoat
    float4 coatRoughSheenSubsurf;   // x = clearcoatRoughness, y = sheenRoughness, z = sheenIntensity, w = subsurface (or IOR when glass)
    uint4 tiles;                    // x = albedoTile, y = normalTile, z = mrTile, w = highlight0 | (iridescence8 << 8) | (filmThick8 << 16) | (dispersion8 << 24)
    uint4 splatDetailTiles;         // x..w = detail R/G/B/A atlas tiles
    float4 splatParams;             // x = maskTile + 1 (0 = disabled), y = detailScale, z = uvPerMetre (>0 = triplanar cliff), w = pad
};

struct GpuPunctualLight
{
    float4 posRange;                // xyz = position, w = rangeM
    float4 colorIntensity;          // xyz = colorRgb, w = luminousPower
    float4 dirInnerCos;             // xyz = spotDir, w = innerConeCos (-2.0 = omnidirectional point light)
    float4 outerRadiusShadowVol;    // x = outerConeCos, y = sourceRadiusM, z = castShadows, w = volumetricWeight
};

struct GpuPhysicsSurfaceStamp
{
    float4 posRadius;               // xyz = worldPos, w = radiusM
    float4 ageStrengthKind;         // x = ageSec, y = strength01, z = kind (0=Ripple, 1=SnowTrack), w = pad
};

static const float PI = 3.14159265359;
static const uint SHARC_CACHE_SIZE = 65536u;
static const uint CAUSTIC_GRID_CELLS = 16384u;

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

float2 ignBlue2d(uint px, uint py, uint frameIdx)
{
    uint f = frameIdx & 63u;
    float2 p = float2(float(px) + 5.588238 * float(f), float(py) + 5.588238 * float(f));
    float u1 = frac(52.9829189 * frac(0.06711056 * p.x + 0.00583715 * p.y));
    float2 q = float2(float(px) + 3.2471795 * float(f) + 17.0, float(py) + 7.549709 * float(f) + 31.0);
    float u2 = frac(52.9829189 * frac(0.06711056 * q.y + 0.00583715 * q.x));
    return float2(u1, u2);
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

uint hashCascadedSharcCellWithTag(
    float3 worldPos,
    float3 normal,
    float3 camEye,
    float cascadeDither,
    out uint outTagKey
)
{
    float camDist = length(worldPos - camEye);
    uint cascade = uint(clamp(floor(log2(max(1.0, camDist * 0.35)) + cascadeDither * 0.65), 0.0, 4.0));
    float cellSize = 0.16 * exp2(float(cascade));
    int3 qPos = int3(floor(worldPos / cellSize));
    uint nOct = (normal.x >= 0.0 ? 1u : 0u) | (normal.y >= 0.0 ? 2u : 0u) | (normal.z >= 0.0 ? 4u : 0u);
    uint h = uint(qPos.x * 73856093) ^ uint(qPos.y * 19349663) ^ uint(qPos.z * 83492791)
        ^ (nOct * 2654435761u) ^ (cascade * 374761393u);
    // Tag key matches the exact quantized cascade cell + normal octant + cascade index so
    // opposite walls and different cascade levels never collide or bleed radiance!
    uint tagHash = pcgHash(h ^ 0x9E3779B9u ^ (nOct * 0x85EBCA6Bu) ^ (cascade * 0xC2B2AE35u));
    outTagKey = (tagHash & 0x3FFFu) + 2u;
    return pcgHash(h) & (SHARC_CACHE_SIZE - 1u);
}

uint hashCascadedSharcCell(float3 worldPos, float3 normal, float3 camEye, float cascadeDither)
{
    uint unusedTag;
    return hashCascadedSharcCellWithTag(worldPos, normal, camEye, cascadeDither, unusedTag);
}

#endif
