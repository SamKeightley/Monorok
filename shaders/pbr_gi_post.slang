// Monorok Engine v7.0 — Signature Real-Time Path/Hybrid Ray-Tracing, Photon Caustics,
// Spatiotemporal ReSTIR GI, Cascaded Jittered SHARC, ReBLUR Specular, Spectral Dispersion,
// Belcour-Barla Airy Thin-Film Iridescence, Per-Instance & Dual-Skinned Motion Vectors,
// Multi-Pass Temporal-First À-Trous Wavelet SVGF & Signature Art-Direction Pipeline
//
// Entry points:
//   0. `csEmitCausticPhotons`               : `4,096`-ray Light-Space Snell Refractive & Specular
//                                             Caustic Photon Splatting (`InterlockedAdd` hash grid).
//   1. `csPrimaryReStirGiVolumetrics`   : `[numthreads(8, 8, 1)]` 2D-tiled Primary RT + Ray-Cone
//                                             Mip-LOD + Belcour-Barla Airy Thin-Film Iridescence +
//                                             Hero-Wavelength Cauchy Spectral Dispersion + ReSTIR DI +
//                                             Spatiotemporal ReSTIR GI Reservoirs + `65,536`-slot
//                                             Camera-Cascaded Jittered SHARC + Exact Object/Skinned Motion.
//   2. `csBuildLuminanceHistogram`          : `[numthreads(16, 16, 1)]` 256-bin `groupshared` -> atomic
//                                             HDR log-luminance histogram builder.
//   3. `csResolveLuminanceHistogram`        : `[numthreads(256, 1, 1)]` outlier-trimmed (10% shadow /
//                                             4% specular glint rejection) temporal eye-adaptation.
//   4. `csSvgfAtrousWavelet`            : `[numthreads(8, 8, 1)]` `16×16` `groupshared` LDS
//                                             Temporal-First YCoCg accumulation (`gHistoryOut`) +
//                                             Stride-2 (`9×9`) variance-guided B3-spline À-Trous wavelet.
//   5. `csSvgfTemporalAndCinematicPost` : `[numthreads(8, 8, 1)]` `12×12` `groupshared` LDS
//                                             Stride-1 (`5×5`, total `13×13`) À-Trous refinement +
//                                             Multi-Ring Karis Bloom + 5-Tap Velocity Motion Blur +
//                                             Signature Monorok Art Modes (`Physical`, `Painterly`,
//                                             `Physical Cel + Ink`, `16-Bit Retro Dither`).

#include "modules/shared_pod.slang"

struct GpuRtPackedVertex
{
    float3 position;
    float u;
    float3 normal;
    float v;
    float3 prevPosition;
    uint packedColor;
};

struct GpuGbufferSample
{
    float4 radianceAndDepth;        // xyz = demodulatedHdrIrradiance (or fullHdr), w = linearDepth
    float4 normalAndRoughness;      // xyz = worldNormal, w = roughness
    float4 worldPosAndHit;          // xyz = reprojectionWorldPos (`ReBLUR` virtual pos on smooth reflectors!), w = packedHitAndDemod
};

float4 unpackVertexColorLinear(uint packed)
{
    if (packed == 0u)
    {
        return float4(1.0, 1.0, 1.0, 1.0);
    }
    float sr = float(packed & 0xFFu) * (1.0 / 255.0);
    float sg = float((packed >> 8u) & 0xFFu) * (1.0 / 255.0);
    float sb = float((packed >> 16u) & 0xFFu) * (1.0 / 255.0);
    float sa = float((packed >> 24u) & 0xFFu) * (1.0 / 255.0);
    return float4(sr * sr, sg * sg, sb * sb, sa);
}

float packGbufferHitAndDemod(bool hit, bool isDemod, bool hasVfx, float3 demodFactor)
{
    if (!hit)
    {
        return hasVfx ? asfloat(0x10000000u) : 0.0;
    }
    if (!isDemod)
    {
        return asfloat(hasVfx ? 0x50000000u : 0x30000000u);
    }
    float3 enc = sqrt(clamp(demodFactor, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0)));
    uint r9 = uint(round(enc.x * 511.0)) & 511u;
    uint g10 = uint(round(enc.y * 1023.0)) & 1023u;
    uint b9 = uint(round(enc.z * 511.0)) & 511u;
    uint tagBits = hasVfx ? 0x40000000u : 0x20000000u;
    return asfloat(tagBits | r9 | (g10 << 9u) | (b9 << 19u));
}

bool isGbufferHit(float packedW)
{
    return (asuint(packedW) >> 28u) >= 2u;
}

bool hasGbufferVfx(float packedW)
{
    uint tag = asuint(packedW) >> 28u;
    return (tag == 1u) || (tag >= 4u);
}

bool isGbufferDemod(float packedW)
{
    uint tag = asuint(packedW) >> 28u;
    return (tag == 2u) || (tag == 4u);
}

float3 unpackGbufferDemodFactor(float packedW)
{
    uint bits = asuint(packedW);
    uint tag = bits >> 28u;
    if (tag != 2u && tag != 4u)
    {
        return float3(1.0, 1.0, 1.0);
    }
    float rx = float(bits & 511u) * (1.0 / 511.0);
    float gy = float((bits >> 9u) & 1023u) * (1.0 / 1023.0);
    float bz = float((bits >> 19u) & 511u) * (1.0 / 511.0);
    return float3(rx * rx, gy * gy, bz * bz);
}

float hash2d(float2 p)
{
    uint hx = uint(int(floor(p.x)) * 73856093);
    uint hy = uint(int(floor(p.y)) * 19349663);
    return float(pcgHash(hx ^ hy) & 0x00FFFFFFu) / 16777216.0;
}

uint hashCausticCell(int3 qPos)
{
    uint h = uint(qPos.x * 73856093) ^ uint(qPos.y * 19349663) ^ uint(qPos.z * 83492791);
    return pcgHash(h) & (CAUSTIC_GRID_CELLS - 1u);
}

float2 atlasTileUv(uint tileIndex, float2 rawUv, uint texW, uint tilePx, float mipLod)
{
    uint safeTilePx = max(16u, tilePx);
    uint gridDim = max(2u, texW / safeTilePx);
    float invGrid = 1.0 / float(gridDim);
    float2 wrapped = rawUv - floor(rawUv);
    float clampedMip = clamp(mipLod, 0.0, 3.0);
    // Pad past the half-texel center of `ceil(mipLod)` so trilinear filtering never bleeds
    // into adjacent PBR atlas tiles along integer UV repeat seams!
    float ceilScale = exp2(ceil(clampedMip));
    float pad = min(0.12 * invGrid, (0.55 * ceilScale + 0.5) / max(float(texW), 64.0));
    float2 inset = float2(pad, pad) + wrapped * max(invGrid - 2.0 * pad, 1e-4);
    uint tx = tileIndex % gridDim;
    uint ty = tileIndex / gridDim;
    return float2(float(tx) * invGrid, float(ty) * invGrid) + inset;
}

// Belcour & Barla (SIGGRAPH 2017) analytical Airy thin-film interference spectral reflectance!
float3 evalThinFilmIridescence(float cosThetaI, float iridescenceInt, float thicknessNm)
{
    if (iridescenceInt <= 0.004)
    {
        return float3(1.0, 1.0, 1.0);
    }
    const float filmIor = 1.38;
    float sin2T = max(0.0, 1.0 - cosThetaI * cosThetaI) / (filmIor * filmIor);
    float cosT = sqrt(max(0.0, 1.0 - sin2T));
    // Optical path difference `OPD = 2 * n_film * d * cos(theta_t) + half-wave phase shift`.
    float opdNm = 2.0 * filmIor * thicknessNm * cosT;
    float3 lambdasNm = float3(650.0, 550.0, 450.0);
    float3 phase = (2.0 * PI * opdNm) / lambdasNm + float3(PI, PI, PI);
    float3 airyFringes = float3(0.5, 0.5, 0.5) + 0.5 * cos(phase);
    return lerp(float3(1.0, 1.0, 1.0), airyFringes * 1.65, iridescenceInt);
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
    float subsurface,
    float iridescenceInt,
    float iridescenceThickNm
)
{
    float rawNdl = dot(n, lDir);
    float ndl = max(0.0, rawNdl);
    float3 nSpec = (subsurface > 0.05 && dot(n, vDir) < 0.0) ? -n : n;
    float ndv = (subsurface > 0.05) ? max(0.18, abs(dot(n, vDir))) : max(1e-4, dot(n, vDir));

    float3 transContrib = float3(0.0, 0.0, 0.0);
    if (subsurface > 0.001)
    {
        float backLight = max(0.0, -rawNdl);
        float wrapLight = max(0.0, (rawNdl + 0.55) / 1.55);
        float3 sssTint = lerp(albedo, albedo * float3(1.10, 1.20, 0.74), clamp(subsurface, 0.0, 1.0));
        transContrib = sssTint * (1.0 - metallic) * subsurface * (backLight * 0.62 + wrapLight * 0.36) / PI;
    }
    if (ndl <= 0.0)
    {
        return transContrib;
    }

    float3 h = normalize(vDir + lDir);
    float ndh = max(0.0, dot(nSpec, h));
    float vdh = max(0.0, dot(vDir, h));

    float a = max(0.035, roughness * roughness);
    float a2 = a * a;
    float denom = ndh * ndh * (a2 - 1.0) + 1.0;
    float dGgx = a2 / max(1e-5, PI * denom * denom);

    float3 f0 = lerp(float3(0.04, 0.04, 0.04), albedo, metallic);
    float oneMinusVdh5 = pow(1.0 - vdh, 5.0);
    float3 fresnel = (f0 + (float3(1.0, 1.0, 1.0) - f0) * oneMinusVdh5)
        * evalThinFilmIridescence(vdh, iridescenceInt, iridescenceThickNm);

    float k = (roughness + 1.0) * (roughness + 1.0) * 0.125;
    float g1V = ndv / (ndv * (1.0 - k) + k);
    float g1L = ndl / (ndl * (1.0 - k) + k);
    float3 multiscatterComp = float3(1.0, 1.0, 1.0) + f0 * (roughness * 0.45);
    float3 spec = ((dGgx * g1V * g1L * fresnel) / max(1e-4, 4.0 * ndv * ndl)) * multiscatterComp;

    // Energy-conserving Frostbite Disney diffuse (`Lagarde & de Rousiers, SIGGRAPH 2014`):
    // prevents rough flat terrain from chalking out by `2.2x` at grazing view angles!
    float energyBias = lerp(0.0, 0.5, roughness);
    float energyFactor = lerp(1.0, 1.0 / 1.51, roughness);
    float fd90 = energyBias + 2.0 * vdh * vdh * roughness;
    float lightScatter = 1.0 + (fd90 - 1.0) * pow(1.0 - ndl, 5.0);
    float viewScatter = 1.0 + (fd90 - 1.0) * pow(1.0 - ndv, 5.0);
    float3 kd = clamp(float3(1.0, 1.0, 1.0) - fresnel, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0)) * (1.0 - metallic);
    float3 diff = kd * (albedo / PI) * (lightScatter * viewScatter * energyFactor);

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
        coatSpec = evalThinFilmIridescence(vdh, iridescenceInt * 0.65, iridescenceThickNm)
            * ((dCoat * gCoat * fCoat) / max(1e-4, 4.0 * ndv * ndl));
        coatAtten = 1.0 - fCoat * 0.5;
    }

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
// Pass 0 & Pass 1 Shared Descriptor Set (`rt_bindings` 0..=14)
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
StructuredBuffer<float4> gReservoirIn;

[[vk::binding(13, 0)]]
RWStructuredBuffer<float4> gReservoirOut;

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

static const uint HIRES_3D_TILE_OFFSET = 32768u;
static const uint BINDLESS_3D_TILE_OFFSET = 65536u;
static const uint MAX_BINDLESS_3D_TEXTURES = 2048u;

static const uint CLUSTER_GRID_X = 16u;
static const uint CLUSTER_GRID_Y = 9u;
static const uint CLUSTER_GRID_Z = 24u;
static const uint CLUSTER_STRIDE_UINTS = 32u; // [count_or_32_overflow, idx0..idx30]
static const float CLUSTER_Z_NEAR = 0.20;
static const float CLUSTER_Z_FAR = 250.0;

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

float4 sampleMaterialTex(uint tileIndex, float2 rawUv, uint texW, uint tilePx, float mipLod)
{
    if (tileIndex >= BINDLESS_3D_TILE_OFFSET)
    {
        uint bIdx = min(tileIndex - BINDLESS_3D_TILE_OFFSET, MAX_BINDLESS_3D_TEXTURES - 1u);
        return gBindlessTextures[NonUniformResourceIndex(bIdx)].SampleLevel(
            gLinearSampler,
            rawUv,
            clamp(mipLod, 0.0, 13.0)
        );
    }
    if (tileIndex >= HIRES_3D_TILE_OFFSET)
    {
        float layerIdx = float(tileIndex - HIRES_3D_TILE_OFFSET);
        return gHiResPbrArray.SampleLevel(gLinearSampler, float3(rawUv, layerIdx), clamp(mipLod, 0.0, 6.0));
    }
    return gPbrAtlas.SampleLevel(gLinearSampler, atlasTileUv(tileIndex, rawUv, texW, tilePx, mipLod), mipLod);
}

float4 sampleMaterialTexGrad(
    uint tileIndex,
    float2 rawUv,
    float2 ddxUv,
    float2 ddyUv,
    uint texW,
    uint tilePx
)
{
    if (tileIndex >= BINDLESS_3D_TILE_OFFSET)
    {
        uint bIdx = min(tileIndex - BINDLESS_3D_TILE_OFFSET, MAX_BINDLESS_3D_TEXTURES - 1u);
        return gBindlessTextures[NonUniformResourceIndex(bIdx)].SampleGrad(
            gLinearSampler,
            rawUv,
            ddxUv,
            ddyUv
        );
    }
    if (tileIndex >= HIRES_3D_TILE_OFFSET)
    {
        float layerIdx = float(tileIndex - HIRES_3D_TILE_OFFSET);
        return gHiResPbrArray.SampleGrad(gLinearSampler, float3(rawUv, layerIdx), ddxUv, ddyUv);
    }
    float maxFoot2 = max(dot(ddxUv, ddxUv), dot(ddyUv, ddyUv)) * float(tilePx * tilePx);
    float isoMip = clamp(0.5 * log2(max(1.0, maxFoot2)), 0.0, 3.0);
    return gPbrAtlas.SampleLevel(gLinearSampler, atlasTileUv(tileIndex, rawUv, texW, tilePx, isoMip), isoMip);
}

float3 rotateAroundY(float3 v, float angleRad)
{
    float ca = cos(angleRad);
    float sa = sin(angleRad);
    return float3(v.x * ca + v.z * sa, v.y, -v.x * sa + v.z * ca);
}

// Samples a `6 * facePx × facePx` horizontal cubemap strip `[+X, -X, +Y, -Y, +Z, -Z]` in right-handed space.
float3 sampleCubemapStrip(Texture2D<float4> stripTex, float3 d)
{
    float3 ad = abs(d);
    uint faceIdx = 0u;
    float ma = 1e-5;
    float sc = 0.0;
    float tc = 0.0;
    if (ad.x >= ad.y && ad.x >= ad.z)
    {
        ma = ad.x;
        if (d.x >= 0.0)
        {
            faceIdx = 0u;
            sc = -d.z;
            tc = -d.y;
        }
        else
        {
            faceIdx = 1u;
            sc = d.z;
            tc = -d.y;
        }
    }
    else if (ad.y >= ad.x && ad.y >= ad.z)
    {
        ma = ad.y;
        if (d.y >= 0.0)
        {
            faceIdx = 2u;
            sc = d.x;
            tc = d.z;
        }
        else
        {
            faceIdx = 3u;
            sc = d.x;
            tc = -d.z;
        }
    }
    else
    {
        ma = max(ad.z, 1e-5);
        if (d.z >= 0.0)
        {
            faceIdx = 4u;
            sc = d.x;
            tc = -d.y;
        }
        else
        {
            faceIdx = 5u;
            sc = -d.x;
            tc = -d.y;
        }
    }
    uint stripW = 6u;
    uint stripH = 1u;
    stripTex.GetDimensions(stripW, stripH);
    float pad = 0.65 / max(float(stripH), 16.0);
    float fu = clamp(0.5 * (sc / ma + 1.0), pad, 1.0 - pad);
    float fv = clamp(0.5 * (tc / ma + 1.0), pad, 1.0 - pad);
    return stripTex.SampleLevel(gLinearSampler, float2((float(faceIdx) + fu) / 6.0, fv), 0.0).xyz;
}

float skyValueNoise2d(float2 p)
{
    float2 i = floor(p);
    float2 f = frac(p);
    float2 u = f * f * (3.0 - 2.0 * f);
    float a = hash2d(i);
    float b = hash2d(i + float2(1.0, 0.0));
    float c = hash2d(i + float2(0.0, 1.0));
    float d = hash2d(i + float2(1.0, 1.0));
    return lerp(lerp(a, b, u.x), lerp(c, d, u.x), u.y);
}

float skyFbm4(float2 p)
{
    float v = 0.0;
    float a = 0.5;
    float2 q = p;
    [unroll]
    for (int i = 0; i < 4; ++i)
    {
        v += a * skyValueNoise2d(q);
        q = float2(q.x * 1.62 - q.y * 1.24, q.x * 1.24 + q.y * 1.62) + float2(13.7, 27.3);
        a *= 0.5;
    }
    return v;
}

float skyFbm3(float2 p)
{
    float v = 0.0;
    float a = 0.52;
    float2 q = p;
    [unroll]
    for (int i = 0; i < 3; ++i)
    {
        v += a * skyValueNoise2d(q);
        q = float2(q.x * 1.64 - q.y * 1.21, q.x * 1.21 + q.y * 1.64) + float2(7.1, 19.4);
        a *= 0.48;
    }
    return v;
}

float skyHash1d(float x)
{
    uint h = pcgHash(uint(int(floor(x)) * 1664525 + 1013904223));
    return float(h & 0x00FFFFFFu) / 16777216.0;
}

float skyValueNoise1d(float x)
{
    float i = floor(x);
    float f = frac(x);
    float u = f * f * (3.0 - 2.0 * f);
    return lerp(skyHash1d(i), skyHash1d(i + 1.0), u);
}

float3 skyHash3dTo3(int3 p)
{
    uint h1 = pcgHash(uint(p.x * 73856093) ^ uint(p.y * 19349663) ^ uint(p.z * 83492791));
    uint h2 = pcgHash(h1 ^ 0x9E3779B9u);
    uint h3 = pcgHash(h2 ^ 0x85EBCA6Bu);
    return float3(
        float(h1 & 0x00FFFFFFu) / 16777216.0,
        float(h2 & 0x00FFFFFFu) / 16777216.0,
        float(h3 & 0x00FFFFFFu) / 16777216.0
    );
}

float lightningFlashEnvelope(float timeSec, uint weatherMode, float weatherInt)
{
    GpuFrameUniforms u = gUniforms[0];
    float explicitFlash = u.lightningParams.w;
    if (explicitFlash > 0.001)
    {
        return explicitFlash;
    }
    if (explicitFlash >= 0.0 || dot(u.lightningParams.xyz, u.lightningParams.xyz) > 0.01)
    {
        return 0.0;
    }
    if (weatherMode != 4u || weatherInt <= 0.01)
    {
        return 0.0;
    }
    float cycle = timeSec * 0.42 - floor(timeSec * 0.42);
    float da = (cycle - 0.12) * 55.0;
    float db = (cycle - 0.165) * 75.0;
    float strikeA = exp(-da * da);
    float strikeB = exp(-db * db) * 0.75;
    return (strikeA + strikeB) * weatherInt * 5.5;
}

float3 evalLightningBolt(float3 dir, float flashIntensity)
{
    GpuFrameUniforms u = gUniforms[0];
    if (flashIntensity <= 0.02 || dot(u.lightningParams.xyz, u.lightningParams.xyz) <= 0.01)
    {
        return float3(0.0, 0.0, 0.0);
    }

    float3 boltApex = normalize(u.lightningParams.xyz);
    float2 boltXZ = boltApex.xz;
    float boltXZLen = length(boltXZ);
    float3 boltHoriz = (boltXZLen > 1e-4)
        ? float3(boltXZ.x / boltXZLen, 0.0, boltXZ.y / boltXZLen)
        : float3(0.0, 0.0, -1.0);
    float3 boltRight = normalize(cross(float3(0.0, 1.0, 0.0), boltHoriz));

    float apexDot = max(0.0, dot(dir, boltApex));
    float cloudBloom = pow(max(1e-6, apexDot), 10.0) * 1.85 + pow(max(1e-6, apexDot), 48.0) * 4.5;

    float coreTerm = 0.0;
    float forkCoreTerm = 0.0;
    float haloTerm = 0.0;
    float fwdDot = dot(dir, boltHoriz);
    if (fwdDot > 0.15)
    {
        float invFwd = 1.0 / max(fwdDot, 0.15);
        float uAng = dot(dir, boltRight) * invFwd;
        float vAng = dir.y * invFwd;
        float vApex = clamp(boltApex.y / max(boltXZLen, 0.20), 0.18, 1.15);
        float vMask = smoothstep(vApex + 0.035, vApex - 0.02, vAng) * smoothstep(-0.04, 0.015, vAng);

        if (vMask > 1e-4 && abs(uAng) < 0.45)
        {
            float t = clamp((vApex - vAng) / max(vApex + 0.02, 0.15), 0.0, 1.0);
            float seed = u.emissionParams.w;
            float s0 = seed * 37.17;
            float n1 = skyValueNoise1d(t * 9.0 + s0) - 0.5;
            float n2 = skyValueNoise1d(t * 23.0 + s0 * 1.7 + 11.3) - 0.5;
            float n3 = skyValueNoise1d(t * 53.0 + s0 * 2.9 + 29.1) - 0.5;
            float trunkX = (n1 * 0.11 + n2 * 0.042 + n3 * 0.016) * smoothstep(0.0, 0.12, t);
            float dTrunk = abs(uAng - trunkX);

            coreTerm = exp(-dTrunk * 420.0) * 14.0 * vMask;
            haloTerm = (exp(-dTrunk * 55.0) * 2.2 + exp(-dTrunk * 9.5) * 0.35) * vMask;

            float tFork1 = 0.22 + skyHash1d(seed * 13.7 + 3.1) * 0.25;
            float sign1 = (skyHash1d(seed * 19.3 + 5.7) > 0.5) ? 1.0 : -1.0;
            if (t > tFork1)
            {
                float bt1 = (t - tFork1) / max(0.55 - tFork1 * 0.4, 0.2);
                if (bt1 < 1.05)
                {
                    float b1X = trunkX + sign1 * bt1 * 0.095
                        + (skyValueNoise1d(bt1 * 18.0 + s0 + 41.2) - 0.5) * 0.026 * bt1;
                    float bMask1 = smoothstep(0.0, 0.05, bt1) * smoothstep(1.0, 0.15, bt1) * vMask;
                    float dB1 = abs(uAng - b1X);
                    forkCoreTerm += exp(-dB1 * 560.0) * 6.5 * bMask1;
                    haloTerm += exp(-dB1 * 70.0) * 0.90 * bMask1;
                }
            }

            float tFork2 = 0.42 + skyHash1d(seed * 29.1 + 7.9) * 0.25;
            float sign2 = -sign1;
            if (t > tFork2)
            {
                float bt2 = (t - tFork2) / max(0.50 - tFork2 * 0.3, 0.2);
                if (bt2 < 1.05)
                {
                    float b2X = trunkX + sign2 * bt2 * 0.085
                        + (skyValueNoise1d(bt2 * 21.0 + s0 + 73.8) - 0.5) * 0.022 * bt2;
                    float bMask2 = smoothstep(0.0, 0.05, bt2) * smoothstep(1.0, 0.15, bt2) * vMask;
                    float dB2 = abs(uAng - b2X);
                    forkCoreTerm += exp(-dB2 * 600.0) * 5.0 * bMask2;
                    haloTerm += exp(-dB2 * 75.0) * 0.70 * bMask2;
                }
            }
        }
    }

    float flashNorm = clamp(flashIntensity / 2.2, 0.0, 3.5);
    float3 boltCore = float3(0.95, 0.97, 1.0) * (coreTerm + forkCoreTerm * 0.60);
    float3 boltGlow = float3(0.52, 0.72, 1.0) * (haloTerm + cloudBloom);
    return (boltCore + boltGlow) * flashNorm;
}

float3 evalNightStarsAndMoon(
    float3 dir,
    float3 toSun,
    float cloudAlpha,
    float timeSec,
    out float3 outMoonDir
)
{
    outMoonDir = normalize(float3(-toSun.x * 0.85, max(0.28, -toSun.y * 0.9 + 0.18), -toSun.z * 0.85));
    float nightVis = smoothstep(0.08, -0.10, toSun.y);
    if (nightVis <= 0.001 || dir.y <= -0.02)
    {
        return float3(0.0, 0.0, 0.0);
    }

    float3 contrib = float3(0.0, 0.0, 0.0);
    float starElev = smoothstep(0.03, 0.26, dir.y);
    float clearSky = clamp(1.0 - cloudAlpha, 0.0, 1.0);

    // 2-tier 3D spherical cell hash starfield (zero pole pinching/stretching!)
    if (clearSky > 0.02 && starElev > 0.005)
    {
        float3 pFine = dir * 210.0;
        int3 cFine = int3(floor(pFine));
        float3 fFine = frac(pFine);
        float3 rFine = skyHash3dTo3(cFine);
        if (rFine.x > 0.80)
        {
            float3 sPos = float3(0.20, 0.20, 0.20) + rFine * 0.60;
            float d2 = dot(fFine - sPos, fFine - sPos);
            float pt = exp(-d2 * 165.0);
            float mag = smoothstep(0.80, 1.0, rFine.x);
            float tw = 0.72 + 0.28 * sin(timeSec * (1.8 + rFine.y * 4.2) + rFine.z * 62.83);
            float3 tempCol = (rFine.z < 0.33)
                ? lerp(float3(1.0, 0.78, 0.58), float3(0.96, 0.97, 1.0), rFine.z * 3.0)
                : lerp(float3(0.96, 0.97, 1.0), float3(0.68, 0.84, 1.0), (rFine.z - 0.33) * 1.49);
            contrib += tempCol * (pt * (0.28 + 0.95 * mag * mag) * tw);
        }

        float3 pBright = dir * 92.0 + float3(31.7, 17.3, 53.1);
        int3 cBright = int3(floor(pBright));
        float3 fBright = frac(pBright);
        float3 rBright = skyHash3dTo3(cBright);
        if (rBright.x > 0.925)
        {
            float3 sPos2 = float3(0.22, 0.22, 0.22) + rBright * 0.56;
            float d2b = dot(fBright - sPos2, fBright - sPos2);
            float pt2 = exp(-d2b * 150.0);
            float tw2 = 0.78 + 0.22 * sin(timeSec * (1.3 + rBright.y * 3.1) + rBright.z * 51.2);
            float3 tempCol2 = lerp(float3(1.0, 0.86, 0.70), float3(0.74, 0.88, 1.0), rBright.z);
            contrib += tempCol2 * (pt2 * 1.55 * tw2);
        }
        contrib *= clearSky * starElev;
    }

    // Moon disc with subtle lunar mare shading + silver-blue Mie lunar halo + sky lift!
    float moonCos = dot(dir, outMoonDir);
    float moonDisc = smoothstep(0.99945, 0.99968, moonCos);
    if (moonDisc > 1e-4)
    {
        float3 mRefUp = (abs(outMoonDir.y) < 0.96) ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
        float3 mRight = normalize(cross(mRefUp, outMoonDir));
        float3 mUp = cross(outMoonDir, mRight);
        float2 mUv = float2(dot(dir, mRight), dot(dir, mUp)) * 45.0;
        float mare = skyFbm3(mUv * 1.4 + float2(2.3, 5.1));
        float limbDark = smoothstep(0.99945, 0.99982, moonCos);
        float3 moonAlbedo = lerp(float3(0.56, 0.60, 0.68), float3(0.96, 0.97, 1.0), smoothstep(0.32, 0.68, mare));
        contrib += moonAlbedo * (moonDisc * (2.6 * (0.65 + 0.35 * limbDark)) * (1.0 - cloudAlpha * 0.92));
    }

    float moonPosCos = max(0.0, moonCos);
    float moonHalo = pow(max(1e-6, moonPosCos), 28.0) * 0.11 + pow(max(1e-6, moonPosCos), 180.0) * 0.28;
    contrib += float3(0.58, 0.72, 0.95) * (moonHalo * (1.0 - cloudAlpha * 0.55));
    contrib += float3(0.018, 0.028, 0.052) * (0.45 + 0.55 * moonPosCos);
    return contrib * nightVis;
}

float3 applyAtmosphericEmission(
    float3 skyIn,
    float3 dir,
    float3 toSun,
    float cloudAlpha1,
    float timeSec
)
{
    GpuFrameUniforms u = gUniforms[0];
    uint emMode = uint(round(max(0.0, u.emissionParams.x)));
    float emInt = clamp(u.emissionParams.y, 0.0, 1.0);
    if (emMode == 0u || emInt <= 0.002)
    {
        return skyIn;
    }

    float emPhase = u.emissionParams.z;
    float3 sky = skyIn;

    if (emMode == 1u)
    {
        // Mode 1: Classic Crimson Emission — blood-crimson pulsing sky, cloud undersides & advancing shockwave ring!
        float pulse = 0.78 + 0.22 * sin(timeSec * 2.4 + emPhase * 3.0);
        float3 crimsonSky = lerp(
            float3(0.055, 0.008, 0.006),
            float3(0.76, 0.062, 0.024),
            smoothstep(0.0, 0.55, max(dir.y, 0.0))
        ) * pulse;
        float theta = acos(clamp(dir.y, -1.0, 1.0));
        float ringTheta = frac(emPhase * 0.22) * 1.65;
        float ringWarp = (skyValueNoise2d(dir.xz * 3.5 + float2(emPhase * 0.4, -emPhase * 0.3)) - 0.5) * 0.12;
        float dRing = abs(theta - ringTheta + ringWarp);
        float shockRing = exp(-dRing * 22.0) * 2.6 + exp(-dRing * 5.5) * 0.45;

        sky = lerp(sky, sky * float3(1.15, 0.18, 0.10) + crimsonSky, emInt * 0.85);
        sky += float3(2.2, 0.32, 0.06) * (shockRing * emInt * smoothstep(-0.05, 0.08, dir.y));
        sky += float3(1.35, 0.16, 0.03) * (cloudAlpha1 * pulse * emInt * 0.75);
    }
    else if (emMode == 2u)
    {
        // Mode 2: Psi-Storm / Ionized Electric Aurora — shimmering violet-cyan curtains & crackling cloud sheet-lightning!
        float3 psiSky = lerp(float3(0.03, 0.05, 0.14), float3(0.10, 0.04, 0.22), clamp(dir.y, 0.0, 1.0));
        sky = lerp(sky, sky * float3(0.35, 0.72, 1.25) + psiSky, emInt * 0.78);
        if (dir.y > 0.01)
        {
            float2 aurUv = dir.xz / (dir.y + 0.28);
            float warp = skyFbm3(aurUv * 1.4 + float2(timeSec * 0.16, -emPhase * 0.25));
            float ribbonA = sin(aurUv.x * 4.2 + warp * 5.5 + timeSec * 0.9 + emPhase * 1.8);
            float ribbonB = cos(aurUv.y * 3.6 - warp * 4.8 - timeSec * 0.75 + emPhase * 1.3);
            float curtain = pow(max(1e-6, clamp(1.0 - abs(ribbonA * 0.65 + ribbonB * 0.35), 0.0, 1.0)), 4.0);
            float shimmer = 0.65 + 0.35 * sin(aurUv.x * 16.0 + aurUv.y * 12.0 + timeSec * 4.5);
            float domeMask = smoothstep(0.01, 0.22, dir.y) * smoothstep(0.98, 0.35, dir.y);
            float3 auroraCol = lerp(float3(0.08, 0.95, 1.15), float3(0.72, 0.18, 1.35), clamp(warp * 1.25, 0.0, 1.0));
            sky += auroraCol * (curtain * shimmer * domeMask * 2.1 * emInt);

            float arcField = skyValueNoise2d(dir.xz * 9.5 + float2(floor(timeSec * 2.5) * 3.7, emPhase * 5.1));
            float sheetArc = smoothstep(0.78, 0.96, arcField) * (0.35 + 0.65 * cloudAlpha1) * smoothstep(0.0, 0.25, dir.y);
            sky += float3(0.65, 0.92, 1.65) * (sheetArc * 1.85 * emInt);
        }
    }
    else
    {
        // Mode 3: Thermal Ash Eclipse — black eclipsed sun disc, fiery corona ring, smoldering clouds & rising embers!
        float3 ashSky = lerp(
            float3(0.28, 0.085, 0.018),
            float3(0.035, 0.022, 0.016),
            smoothstep(0.0, 0.55, max(dir.y, 0.0))
        );
        sky = lerp(sky, sky * float3(0.85, 0.36, 0.10) + ashSky, emInt * 0.85);
        sky += float3(1.15, 0.34, 0.04) * (cloudAlpha1 * (0.45 + 0.55 * smoothstep(0.45, 0.0, max(dir.y, 0.0))) * emInt * 0.65);

        if (dir.y > 0.01)
        {
            float az = atan2(dir.z, dir.x + 1e-6);
            float2 embUv = float2(az * 16.0, dir.y * 22.0 - timeSec * 1.45 - emPhase * 2.0);
            float2 eCell = floor(embUv);
            float2 eFrac = frac(embUv);
            float eHash = hash2d(eCell);
            if (eHash > 0.84)
            {
                float2 eCenter = float2(0.25 + 0.5 * frac(eHash * 17.3), 0.5);
                float2 eDelta = (eFrac - eCenter) * float2(3.2, 0.65);
                float ember = exp(-dot(eDelta, eDelta) * 28.0)
                    * smoothstep(0.01, 0.12, dir.y)
                    * smoothstep(0.75, 0.18, dir.y);
                sky += float3(2.4, 0.78, 0.12) * (ember * emInt * (0.6 + 0.4 * sin(timeSec * 7.0 + eHash * 40.0)));
            }
        }

        float3 eclipseDir = (toSun.y > 0.12) ? toSun : normalize(float3(toSun.x, 0.28, toSun.z));
        float eCos = dot(dir, eclipseDir);
        if (eCos > 0.90)
        {
            float eRad = sqrt(max(0.0, 1.0 - eCos * eCos));
            float eDiscMask = smoothstep(0.028, 0.023, eRad);
            float eR1 = (eRad - 0.0285) * 140.0;
            float eR2 = (eRad - 0.030) * 28.0;
            float eRing = exp(-eR1 * eR1) * 7.5 + exp(-eR2 * eR2) * 1.45;
            float eFlame = 0.75 + 0.25 * skyValueNoise2d(float2(atan2(dir.y - eclipseDir.y, dir.x - eclipseDir.x + 1e-6) * 4.0, timeSec * 1.6 + emPhase));
            sky = lerp(sky, float3(0.004, 0.002, 0.002), eDiscMask * emInt * 0.96);
            sky += float3(2.6, 0.68, 0.10) * (eRing * eFlame * emInt * smoothstep(-0.02, 0.08, eclipseDir.y));
        }
    }

    return sky;
}

float3 evalAtmosphericSky(
    float3 dir,
    float3 toSun,
    float3 sunColor,
    float skyIntensity,
    uint weatherMode,
    float weatherInt,
    float timeSec
)
{
    GpuFrameUniforms u = gUniforms[0];
    float sunY = clamp(toSun.y, -1.0, 1.0);
    float muView = max(dir.y, 0.0);

    // Smooth elevation envelopes from noon -> golden hour -> fiery sunrise/sunset -> twilight -> deep night
    float dayFactor = smoothstep(-0.04, 0.26, sunY);
    float sunsetBell = smoothstep(-0.14, 0.03, sunY) * smoothstep(0.34, 0.04, sunY);
    if (weatherMode == 1u)
    {
        sunsetBell = max(sunsetBell, 0.78 * weatherInt);
    }
    float twilightBell = smoothstep(-0.22, -0.04, sunY) * smoothstep(0.10, -0.04, sunY);
    float nightFactor = smoothstep(0.06, -0.14, sunY);

    // Smooth bounded optical airmass curve (Rayleigh + Chappuis Ozone scattering)
    float opticalDepth = 1.0 / (muView + 0.085);
    float horizGrad = clamp(1.0 - exp(-0.24 * opticalDepth), 0.0, 1.0);
    float lowHorizBand = pow(max(1e-6, clamp(1.0 - muView, 0.0, 1.0)), 5.5);

    float3 zenithCol = lerp(float3(0.004, 0.008, 0.022), float3(0.042, 0.145, 0.46), dayFactor);
    zenithCol = lerp(zenithCol, float3(0.055, 0.095, 0.28), sunsetBell * 0.78);
    zenithCol = lerp(zenithCol, float3(0.014, 0.026, 0.088), twilightBell * 0.65);

    float3 horizonCol = lerp(float3(0.015, 0.024, 0.048), float3(0.36, 0.56, 0.84), dayFactor);
    horizonCol = lerp(horizonCol, float3(0.74, 0.34, 0.17), sunsetBell * 0.82);
    horizonCol = lerp(horizonCol, float3(0.18, 0.10, 0.18), twilightBell * 0.70);

    // Sun-azimuth horizon warm glow + anti-solar Belt of Venus / alpenglow
    float2 viewXZ = dir.xz;
    float2 sunXZ = toSun.xz;
    float vxzLen = length(viewXZ);
    float sxzLen = length(sunXZ);
    float horizAzimuth = (vxzLen > 1e-4 && sxzLen > 1e-4)
        ? dot(viewXZ / vxzLen, sunXZ / sxzLen)
        : 0.0;
    float towardSunHoriz = pow(max(1e-6, max(0.0, horizAzimuth)), 4.0);
    float antiSunHoriz = pow(max(1e-6, max(0.0, -horizAzimuth)), 2.5);

    float3 sunAzimuthGlow = float3(1.45, 0.48, 0.12) * (towardSunHoriz * lowHorizBand * (sunsetBell * 0.95 + twilightBell * 0.35));
    float venusBand = smoothstep(0.01, 0.12, muView) * smoothstep(0.40, 0.09, muView);
    float3 beltOfVenus = float3(0.52, 0.22, 0.36) * (antiSunHoriz * venusBand * (sunsetBell * 0.65 + twilightBell * 0.45));
    float earthShadow = antiSunHoriz * smoothstep(0.10, 0.0, muView) * (sunsetBell * 0.45 + twilightBell * 0.55);

    float3 sky = lerp(zenithCol, horizonCol, horizGrad);
    sky = lerp(sky, sky * float3(0.32, 0.38, 0.55), earthShadow);
    sky += sunAzimuthGlow + beltOfVenus;

    if (dir.y < 0.0)
    {
        float groundT = clamp(-dir.y * 4.5, 0.0, 1.0);
        float3 groundScatter = horizonCol * 0.26 + float3(0.025, 0.022, 0.018) * dayFactor;
        sky = lerp(sky, groundScatter, groundT);
    }

    // Overcast ambient atmospheric desaturation for heavy storm / snow conditions
    float cloudCoverage = clamp(u.weatherSkyParams0.x, 0.0, 1.0);
    float cloudDensity = clamp(u.weatherSkyParams0.y, 0.0, 1.6);
    float effCoverage = max(cloudCoverage, (weatherMode >= 2u) ? clamp(weatherInt * 0.85, 0.0, 0.96) : 0.0);
    float effDensity = max(cloudDensity, (weatherMode == 4u) ? (0.85 + 0.55 * weatherInt) : 0.0);
    float skyOvercast = smoothstep(0.60, 0.98, effCoverage) * clamp(0.45 + 0.40 * effDensity, 0.0, 0.92);
    float3 overcastBase = (weatherMode == 5u)
        ? lerp(float3(0.04, 0.05, 0.07), float3(0.46, 0.52, 0.60), dayFactor)
        : lerp(float3(0.014, 0.018, 0.028), float3(0.18, 0.22, 0.28), dayFactor);
    sky = lerp(sky, overcastBase * (0.68 + 0.32 * muView), skyOvercast * 0.65);

    // Limb-darkened solar disk + warm Mie circumsolar corona
    float sunAirMass = 1.0 / (max(sunY, 0.0) + 0.065);
    float3 sunAtten = exp(-float3(0.045, 0.115, 0.26) * max(0.0, sunAirMass - 1.0));
    float3 warmSunTint = lerp(sunColor, sunColor * sunAtten * float3(1.25, 0.92, 0.65), clamp(sunsetBell * 1.15, 0.0, 1.0));
    float mu = max(0.0, dot(dir, toSun));
    float sunAboveHoriz = smoothstep(-0.025, 0.035, sunY);
    float diskEdge = smoothstep(0.99968, 0.99990, mu);
    float rNorm = clamp((1.0 - mu) / (1.0 - 0.99968), 0.0, 1.0);
    float limbDark = 0.42 + 0.58 * sqrt(max(0.0, 1.0 - rNorm));
    float3 solarDisk = warmSunTint * (diskEdge * limbDark * 13.5 * sunAboveHoriz);

    float mieTight = hgPhaseFunction(mu, 0.88);
    float mieWide = hgPhaseFunction(mu, 0.58);
    float coronaVis = smoothstep(-0.07, 0.06, sunY);
    float3 solarCorona = warmSunTint * (min(mieTight * 0.085, 2.2) + min(mieWide * 0.14, 0.75)) * coronaVis;

    float flash = lightningFlashEnvelope(timeSec, weatherMode, weatherInt);

    // 2-Layer Curved Earth-Shell Procedural Clouds (lower cumulus/storm deck + high-altitude wispy cirrus)
    float cloudAlpha1 = 0.0;
    float cirrusAlpha = 0.0;
    float3 cloudCol1 = float3(0.0, 0.0, 0.0);
    float3 cirrusCol = float3(0.0, 0.0, 0.0);
    float3 moonDir = normalize(float3(-toSun.x * 0.85, max(0.28, -toSun.y * 0.9 + 0.18), -toSun.z * 0.85));

    if (dir.y > 0.005 && (effCoverage > 0.015 || effDensity > 0.05))
    {
        const float R_EARTH = 24.0;
        float yPos = max(dir.y, 0.004);
        float horizonFade = smoothstep(0.005, 0.14, dir.y);
        float2 windVel = u.cloudsOffsetPad.zw;
        float2 windDrift = windVel * (timeSec * 0.0014) + float2(timeSec * 0.0018, timeSec * 0.0008) + u.cloudsOffsetPad.xy * 0.65;

        // Layer 1: Puffy cumulus / stratocumulus / brooding storm deck
        if (effCoverage > 0.015)
        {
            const float H_CUMULUS = 1.0;
            float tShell = sqrt(R_EARTH * R_EARTH * yPos * yPos + 2.0 * R_EARTH * H_CUMULUS + H_CUMULUS * H_CUMULUS) - R_EARTH * yPos;
            float2 cUv1 = (dir.xz * tShell) * 0.24 + windDrift;
            float baseShape = skyFbm4(cUv1);
            float billow = skyFbm3(cUv1 * 2.65 + float2(4.2, -3.1) + windDrift * 0.18);
            float rawCloud = baseShape * 0.74 + billow * 0.26;
            float covThreshold = lerp(0.84, 0.22, effCoverage);
            float covSoft = lerp(0.14, 0.28, effCoverage);
            float cumulusMask = smoothstep(covThreshold, covThreshold + covSoft, rawCloud);

            if (cumulusMask > 0.002)
            {
                float od = cumulusMask * (0.45 + 1.35 * effDensity) * (0.65 + 0.70 * billow);
                cloudAlpha1 = clamp(1.0 - exp(-od * 1.45), 0.0, 0.98) * horizonFade;

                float sunOccShape = skyFbm3(cUv1 + toSun.xz * 0.14);
                float sunOcc = smoothstep(covThreshold - 0.04, covThreshold + covSoft, sunOccShape) * (0.5 + 0.9 * effDensity);
                float beerShadow = exp(-sunOcc * 1.65);
                float powder = 1.0 - exp(-od * 2.1);

                float cloudPhase = lerp(hgPhaseFunction(mu, 0.72), hgPhaseFunction(mu, -0.25), 0.28);
                float silverLining = clamp(cloudPhase * 1.65, 0.0, 3.2) * exp(-od * 0.65) * smoothstep(-0.04, 0.10, sunY);

                float stormBrood = smoothstep(0.75, 1.45, effDensity);
                float3 ambTop = lerp(horizonCol * 0.75 + zenithCol * 0.45, float3(0.24, 0.27, 0.34) * (0.15 + 0.85 * dayFactor), stormBrood * 0.55);
                float3 ambBot = lerp(horizonCol * 0.28 + float3(0.05, 0.055, 0.07) * dayFactor, float3(0.035, 0.042, 0.056) * (0.25 + 0.75 * dayFactor), stormBrood * 0.78);
                float heightLit = clamp(beerShadow * (0.45 + 0.55 * powder), 0.0, 1.0);
                float3 cloudAmb = lerp(ambBot, ambTop, heightLit);

                float warmUnderWeight = smoothstep(0.32, -0.04, sunY) * smoothstep(-0.14, 0.0, sunY);
                float3 sunsetUnder = float3(1.18, 0.42, 0.16)
                    * (0.35 + 0.65 * pow(max(1e-6, horizAzimuth * 0.5 + 0.5), 2.0))
                    * (warmUnderWeight * (1.0 - stormBrood * 0.55));

                float3 directCloud = warmSunTint * (beerShadow * (0.45 + 0.85 * powder) + silverLining) * (0.95 * smoothstep(-0.06, 0.12, sunY));

                float3 cloudFlashLit = float3(0.0, 0.0, 0.0);
                if (flash > 0.01)
                {
                    float boltProx = (dot(u.lightningParams.xyz, u.lightningParams.xyz) > 0.01)
                        ? pow(max(1e-6, max(0.0, dot(dir, normalize(u.lightningParams.xyz)))), 3.5)
                        : 0.45;
                    cloudFlashLit = float3(0.68, 0.82, 1.0) * (flash * (0.14 + 0.68 * boltProx) * (0.35 + 0.65 * powder));
                }

                float3 moonCloudLit = float3(0.06, 0.09, 0.16) * (0.35 + 0.65 * pow(max(1e-6, max(0.0, dot(dir, moonDir))), 4.0)) * nightFactor;
                cloudCol1 = cloudAmb + directCloud + sunsetUnder + cloudFlashLit + moonCloudLit;
            }
        }

        // Layer 2: Upper high-altitude wispy cirrus catching sunrise/sunset glow even just below horizon
        if (cloudAlpha1 < 0.96)
        {
            const float H_CIRRUS = 2.6;
            float tCirrus = sqrt(R_EARTH * R_EARTH * yPos * yPos + 2.0 * R_EARTH * H_CIRRUS + H_CIRRUS * H_CIRRUS) - R_EARTH * yPos;
            float2 cirrusPos = (dir.xz * tCirrus) * 0.095;
            float2 cUv2 = float2(cirrusPos.x * 1.85, cirrusPos.y * 0.68) + windDrift * 0.55 + float2(17.3, 9.1);
            float cirrusRaw = skyFbm3(cUv2 + float2(skyValueNoise2d(cUv2 * 1.4) * 0.65, 0.0));
            float cirrusCov = clamp(0.18 + effCoverage * 0.55, 0.0, 0.72);
            cirrusAlpha = smoothstep(lerp(0.76, 0.46, cirrusCov), 0.88, cirrusRaw) * 0.42 * (1.0 - cloudAlpha1 * 0.75) * horizonFade;
            if (cirrusAlpha > 0.002)
            {
                float cirrusSunVis = smoothstep(-0.11, 0.04, sunY);
                float3 cirrusDayNight = float3(0.82, 0.88, 0.96) * dayFactor + float3(0.03, 0.045, 0.08) * nightFactor;
                float3 cirrusWarm = lerp(cirrusDayNight, float3(1.45, 0.46, 0.24), smoothstep(0.24, -0.05, sunY) * cirrusSunVis);
                cirrusCol = cirrusWarm * (0.55 + 0.45 * cirrusSunVis) + warmSunTint * (pow(max(1e-6, mu), 16.0) * 0.45 * cirrusSunVis);
            }
        }
    }

    float totalCloudAlpha = clamp(cloudAlpha1 + cirrusAlpha * (1.0 - cloudAlpha1), 0.0, 0.99);

    // Night stars + moon disc + lunar halo
    float3 nightBody = evalNightStarsAndMoon(dir, toSun, totalCloudAlpha, timeSec, moonDir);
    sky += nightBody;

    // Solar disk & Mie corona attenuated smoothly by cloud opacity
    sky += solarDisk * (1.0 - totalCloudAlpha * 0.95);
    sky += solarCorona * (1.0 - totalCloudAlpha * 0.55);

    // Composite upper cirrus then lower cumulus/storm deck
    if (cirrusAlpha > 0.002)
    {
        sky = lerp(sky, cirrusCol, cirrusAlpha);
    }
    if (cloudAlpha1 > 0.002)
    {
        sky = lerp(sky, cloudCol1, cloudAlpha1);
    }

    // Optional experimental atmospheric emission overlay (Modes 1, 2, 3)
    sky = applyAtmosphericEmission(sky, dir, toSun, cloudAlpha1, timeSec);

    // Real branching lightning bolt + sky-wide atmospheric flash scatter
    if (flash > 0.01)
    {
        sky += evalLightningBolt(dir, flash);
        sky += float3(0.55, 0.70, 0.96) * (flash * 0.26 * max(0.15, dir.y * 0.5 + 0.5));
    }

    return max(sky * skyIntensity, float3(0.0, 0.0, 0.0));
}

float3 evalProceduralSkyBase(
    float3 dir,
    float3 toSun,
    float3 sunColor,
    float skyIntensity,
    uint weatherMode,
    float weatherInt,
    float timeSec
)
{
    return evalAtmosphericSky(dir, toSun, sunColor, skyIntensity, weatherMode, weatherInt, timeSec);
}

float3 evalPhysicalSky(
    float3 dir,
    float3 toSun,
    float3 sunColor,
    float skyIntensity,
    uint weatherMode,
    float weatherInt,
    float timeSec
)
{
    GpuFrameUniforms su = gUniforms[0];
    uint skyFlags = uint(round(max(0.0, su.skyParams0.w)));
    bool hasSkyCube = (skyFlags & 1u) != 0u;
    float procBlend = clamp(su.weatherSkyParams0.z, 0.0, 1.0);

    if (!hasSkyCube || procBlend >= 0.999)
    {
        return evalAtmosphericSky(dir, toSun, sunColor, skyIntensity, weatherMode, weatherInt, timeSec);
    }

    // X-Ray `sky2` vertical sky-box flattening (`v.y *= 1.7` dome stretch above horizon) + dual-hour blend!
    float3 skySampleDir = float3(dir.x, max(dir.y, -0.08) * 1.45, dir.z);
    float3 boxDir = normalize(skySampleDir);
    float3 colA = sampleCubemapStrip(gSkyCubemapStripA, rotateAroundY(boxDir, su.skyParams0.y));
    float3 colB = sampleCubemapStrip(gSkyCubemapStripB, rotateAroundY(boxDir, su.skyParams0.z));
    float3 sky = lerp(colA, colB, clamp(su.skyParams0.x, 0.0, 1.0)) * su.skyTintCloudsRot.xyz;
    if (dir.y < -0.02)
    {
        float belowFade = clamp(1.0 + (dir.y + 0.02) * 3.5, 0.14, 1.0);
        sky *= belowFade;
    }

    // Scrolling weather cloud dome (`clouds2`) above the horizon!
    float cAlpha = 0.0;
    if ((skyFlags & 2u) != 0u && dir.y > -0.02 && su.cloudsColorAlpha.w > 0.005)
    {
        float3 cDir = rotateAroundY(dir, su.skyTintCloudsRot.w);
        float domeDenom = max(cDir.y + 0.32, 0.16);
        float2 cloudUv = (cDir.xz / domeDenom) * 0.28 + su.cloudsOffsetPad.xy;
        float4 cloudSample = gSkyCloudsTex.SampleLevel(gLinearSampler, cloudUv, 0.0);
        float horizonFade = smoothstep(-0.02, 0.16, dir.y);
        cAlpha = clamp(cloudSample.w * su.cloudsColorAlpha.w * horizonFade, 0.0, 0.95);
        sky = lerp(sky, cloudSample.xyz * su.cloudsColorAlpha.xyz, cAlpha);
    }

    // Add solar disk & forward Mie corona when sun is above horizon!
    float overcast = (weatherMode >= 2u) ? clamp(weatherInt * 0.85, 0.0, 0.92) : 0.0;
    float sunVis = (1.0 - overcast * 0.88) * smoothstep(-0.03, 0.08, toSun.y);
    float mu = max(0.0, dot(dir, toSun));
    float g = 0.76;
    float g2 = g * g;
    float miePhase = (1.0 - g2) / max(1e-4, 4.0 * PI * pow(1.0 + g2 - 2.0 * g * mu, 1.5));
    sky += sunColor * min(miePhase * 0.10, 2.5) * sunVis;
    sky += sunColor * pow(max(1e-6, mu), 640.0) * 12.0 * sunVis;

    sky = applyAtmosphericEmission(sky, dir, toSun, cAlpha, timeSec);

    float flash = lightningFlashEnvelope(timeSec, weatherMode, weatherInt);
    if (flash > 0.01)
    {
        sky += evalLightningBolt(dir, flash);
        sky += float3(0.70, 0.82, 1.0) * flash * max(0.15, dir.y * 0.5 + 0.5);
    }
    float3 cubeSky = max(sky * skyIntensity, float3(0.0, 0.0, 0.0));
    if (procBlend > 0.01)
    {
        float3 procSky = evalAtmosphericSky(dir, toSun, sunColor, skyIntensity, weatherMode, weatherInt, timeSec);
        return lerp(cubeSky, procSky, procBlend);
    }
    return cubeSky;
}

// Fast zero-FBM analytic zenith/horizon gradient using uniform sky/sun/fog colors
// for GI indoor bounce tint, distance fog horizon, and particle fog (avoids per-pixel cloud FBM!).
float3 evalFastAnalyticSky(
    float3 dir,
    float3 toSun,
    float3 sunColor,
    float skyIntensity,
    uint weatherMode,
    float weatherInt
)
{
    GpuFrameUniforms su = gUniforms[0];
    float sunY = clamp(toSun.y, -1.0, 1.0);
    float muView = max(dir.y, 0.0);
    float dayFactor = smoothstep(-0.04, 0.26, sunY);
    float sunsetBell = smoothstep(-0.14, 0.03, sunY) * smoothstep(0.34, 0.04, sunY);
    if (weatherMode == 1u)
    {
        sunsetBell = max(sunsetBell, 0.78 * weatherInt);
    }
    float twilightBell = smoothstep(-0.22, -0.04, sunY) * smoothstep(0.10, -0.04, sunY);

    float opticalDepth = 1.0 / (muView + 0.085);
    float horizGrad = clamp(1.0 - exp(-0.24 * opticalDepth), 0.0, 1.0);

    float3 zenithCol = lerp(float3(0.004, 0.008, 0.022), float3(0.042, 0.145, 0.46), dayFactor);
    zenithCol = lerp(zenithCol, float3(0.055, 0.095, 0.28), sunsetBell * 0.78);
    zenithCol = lerp(zenithCol, float3(0.014, 0.026, 0.088), twilightBell * 0.65);

    float3 horizonCol = lerp(float3(0.015, 0.024, 0.048), float3(0.36, 0.56, 0.84), dayFactor);
    horizonCol = lerp(horizonCol, float3(0.74, 0.34, 0.17), sunsetBell * 0.82);
    horizonCol = lerp(horizonCol, float3(0.18, 0.10, 0.18), twilightBell * 0.70);

    float3 sky = lerp(zenithCol, horizonCol, horizGrad);

    float cloudCoverage = clamp(su.weatherSkyParams0.x, 0.0, 1.0);
    float cloudDensity = clamp(su.weatherSkyParams0.y, 0.0, 1.6);
    float effCoverage = max(cloudCoverage, (weatherMode >= 2u) ? clamp(weatherInt * 0.85, 0.0, 0.96) : 0.0);
    float effDensity = max(cloudDensity, (weatherMode == 4u) ? (0.85 + 0.55 * weatherInt) : 0.0);
    float skyOvercast = smoothstep(0.60, 0.98, effCoverage) * clamp(0.45 + 0.40 * effDensity, 0.0, 0.92);
    float3 overcastBase = (weatherMode == 5u)
        ? lerp(float3(0.04, 0.05, 0.07), float3(0.46, 0.52, 0.60), dayFactor)
        : lerp(float3(0.014, 0.018, 0.028), float3(0.18, 0.22, 0.28), dayFactor);
    sky = lerp(sky, overcastBase * (0.68 + 0.32 * muView), skyOvercast * 0.65);

    float sunWarm = pow(max(0.0, dot(dir, toSun)), 4.0) * smoothstep(-0.04, 0.12, sunY) * (1.0 - skyOvercast * 0.8);
    sky += sunColor * (sunWarm * 0.10);

    bool hasSkyCube = (uint(round(max(0.0, su.skyParams0.w))) & 1u) != 0u;
    float procBlend = clamp(su.weatherSkyParams0.z, 0.0, 1.0);
    if (hasSkyCube && procBlend < 0.999)
    {
        float3 uniformTint = max(su.skyTintCloudsRot.xyz, float3(0.02, 0.02, 0.02));
        float3 tintedGrad = (su.fogColorStart.x >= 0.0)
            ? lerp(uniformTint * 0.45, su.fogColorStart.xyz / max(skyIntensity, 0.05), horizGrad * 0.65)
            : (sky * uniformTint);
        sky = lerp(tintedGrad, sky, procBlend);
    }

    uint emMode = uint(round(max(0.0, su.emissionParams.x)));
    float emInt = clamp(su.emissionParams.y, 0.0, 1.0);
    if (emMode > 0u && emInt > 0.002)
    {
        float3 emCol = (emMode == 1u)
            ? float3(0.42, 0.045, 0.020)
            : ((emMode == 2u) ? float3(0.06, 0.22, 0.34) : float3(0.32, 0.11, 0.022));
        sky = lerp(sky, emCol, emInt * 0.72);
    }
    return max(sky * skyIntensity, float3(0.0, 0.0, 0.0));
}

bool isDielectricGlass(GpuMaterial mat)
{
    return (mat.baseColor.w < 0.98) && (mat.roughUvCutoffCoat.z <= 0.0);
}

float resolveMaterialIor(GpuMaterial mat)
{
    float raw = mat.coatRoughSheenSubsurf.w;
    return (raw > 1.001) ? clamp(raw, 1.01, 2.65) : (1.0 + max(0.05, raw) * 1.4);
}

void unpackMaterialOptics(
    GpuMaterial mat,
    out float outIridescence,
    out float outFilmThicknessNm,
    out float outDispersion
)
{
    uint packed = mat.tiles.w;
    outIridescence = float((packed >> 8u) & 0xFFu) / 255.0;
    outFilmThicknessNm = 200.0 + (float((packed >> 16u) & 0xFFu) / 255.0) * 600.0;
    outDispersion = float((packed >> 24u) & 0xFFu) / 255.0;
}

float3 wavelengthBandTint(int band)
{
    if (band == 0)
    {
        return float3(2.45, 0.35, 0.05);
    }
    if (band == 1)
    {
        return float3(0.20, 2.25, 0.45);
    }
    return float3(0.10, 0.40, 2.45);
}

bool isFoliageMaterial(GpuMaterial mat)
{
    return !isDielectricGlass(mat) && (mat.roughUvCutoffCoat.z > 0.0) && (mat.coatRoughSheenSubsurf.w > 0.05);
}

// Phase-varied leaf UV wind flutter for `Foliage` (`alphaCutoff > 0 && subsurface > 0.05`)
// driven by `gUniforms[0].cloudsOffsetPad.zw` (`windVelocityXZ`), attenuated smoothly near
// integer UV borders so non-repeating branch cards never wrap across `[0, 1]` tile edges!
float2 evalFoliageWindUvOffset(GpuMaterial mat, float3 worldPos, float2 baseUv, float timeSec)
{
    if (!isFoliageMaterial(mat))
    {
        return float2(0.0, 0.0);
    }
    float2 fUv = frac(baseUv);
    float edgeFade = smoothstep(0.025, 0.18, fUv.x)
        * smoothstep(0.025, 0.18, 1.0 - fUv.x)
        * smoothstep(0.025, 0.18, fUv.y)
        * smoothstep(0.025, 0.18, 1.0 - fUv.y);
    if (edgeFade <= 1e-4)
    {
        return float2(0.0, 0.0);
    }
    float2 windVel = gUniforms[0].cloudsOffsetPad.zw;
    float windGust = clamp(gUniforms[0].weatherSkyParams0.w, 0.0, 2.5);
    float windMag = length(windVel);
    float2 windDir = (windMag > 1e-3) ? (windVel / windMag) : float2(0.82, 0.57);
    float windDrive = saturate((windMag * 0.11 + windGust * 0.30) / 1.15);
    float effWind = pow(windDrive, 1.6) * 1.4;
    if (effWind <= 1e-4)
    {
        return float2(0.0, 0.0);
    }
    float freq = 0.28 + windDrive * 1.35;
    float phase = dot(worldPos.xz, windDir * 0.65) + worldPos.y * 0.45;
    float gustWaveA = 0.5 + 0.5 * sin(dot(worldPos.xz, windDir) * 0.10 - timeSec * (0.65 + windMag * 0.16));
    float gustWaveB = 0.5 + 0.5 * sin(dot(worldPos.xz, float2(-windDir.y, windDir.x)) * 0.08 - timeSec * (0.45 + windMag * 0.11) + 1.7);
    float gust = (0.58 + 0.42 * gustWaveA * (0.70 + 0.30 * gustWaveB)) * (1.0 + windGust * 0.48);
    // Purely horizontal U leaf rustle (`v = 0.0`) so foliage textures never slide vertically!
    float s1 = sin(timeSec * freq + phase) * gust
        + 0.30 * cos(timeSec * (freq * 1.47) + phase * 1.6 + worldPos.x * 0.9) * (0.35 + 0.20 * windGust);
    float maxAmp = clamp(0.0085 * effWind, 0.0, 0.016);
    float uOff = clamp(s1 * (maxAmp * edgeFade), -0.018, 0.018);
    return float2(uOff, 0.0);
}

// 8-wave golden-angle deep-water dispersion slope (`M_NoolithWater` / `water.wesl` parity)
// modulated by live weather wind velocity (`windVel`).
float2 evalWaterWaveSlope(float2 p, float timeSec, float away, float2 windVel)
{
    float windSpeed = length(windVel);
    float waveSpeed = clamp(0.55 + windSpeed * 0.04, 0.50, 1.05);
    float rippleAmp = clamp(0.85 + windSpeed * 0.07, 0.75, 1.65);
    float2 windBias = (windSpeed > 0.05) ? (windVel / windSpeed) : float2(0.9, 0.35);
    float t = timeSec * waveSpeed;
    float calm = 0.6 + 0.4 * sin(dot(p, float2(0.031, 0.017)) * (2.0 * PI) + t * 0.05)
        * sin(dot(p, float2(-0.013, 0.023)) * (2.0 * PI) - t * 0.04);
    float2 slope = float2(0.0, 0.0);
    float wavelength = 12.0;
    [unroll]
    for (int i = 0; i < 8; ++i)
    {
        float wave = float(i);
        float angle = 0.35 + wave * 2.39996;
        float2 dir = normalize(float2(cos(angle), sin(angle)) + windBias);
        float k = (2.0 * PI) / wavelength;
        float speed = sqrt(9.81 * k);
        float height = 0.02 * wavelength;
        slope += dir * (height * k * cos(dot(dir, p) * k - speed * t + wave * 1.618));
        wavelength *= 0.72;
    }
    float fade = lerp(0.35, 1.0, clamp(1.0 - away / 100.0, 0.0, 1.0));
    return slope * (0.35 * rippleAmp * calm * fade);
}

bool evalAlphaCutoutPasses(uint instIdx, uint primIdx, float2 bary, uint texW, uint tilePx)
{
    GpuRtInstanceMeta meta = gInstances[instIdx];
    GpuMaterial mat = gMaterials[meta.materialIndex];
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
    if (mat.coatRoughSheenSubsurf.w > 0.05 && !isDielectricGlass(mat))
    {
        float3 localPos = v0.position * b0 + v1.position * bary.x + v2.position * bary.y;
        float3 approxWorld = float3(
            dot(meta.prevRow0.xyz, localPos) + meta.prevRow0.w,
            dot(meta.prevRow1.xyz, localPos) + meta.prevRow1.w,
            dot(meta.prevRow2.xyz, localPos) + meta.prevRow2.w
        );
        uv += evalFoliageWindUvOffset(mat, approxWorld, uv, gUniforms[0].cameraUpTime.w);
    }
    float alpha = mat.baseColor.w * sampleMaterialTex(mat.tiles.x, uv, texW, tilePx, 0.0).w;
    return alpha >= cutoff;
}

float3 interpolateWorldNormal(uint instIdx, uint primIdx, float2 bary)
{
    GpuRtInstanceMeta meta = gInstances[instIdx];
    uint4 tri = gTriangles[meta.firstTriangle + primIdx];
    float b0 = 1.0 - bary.x - bary.y;
    float3 nLocal = gVertices[tri.x].normal * b0 + gVertices[tri.y].normal * bary.x + gVertices[tri.z].normal * bary.y;
    return normalize(float3(
        dot(meta.normalRow0.xyz, nLocal),
        dot(meta.normalRow1.xyz, nLocal),
        dot(meta.normalRow2.xyz, nLocal)
    ));
}

float3 linearToGammaApprox(float3 c)
{
    return pow(max(c, float3(0.0, 0.0, 0.0)), float3(1.0 / 2.2, 1.0 / 2.2, 1.0 / 2.2));
}

// 4-channel `R/G/B/A`-masked terrain detail splatting with steep-cliff triplanar projection
// and gamma-space `2 * base * detail` modulation (`Blender_BmmD` parity).
float3 evalTerrainSplatAlbedo(
    GpuMaterial mat,
    float3 baseLinearAlbedo,
    float2 uvBase,
    float3 hitPos,
    float3 nGeom,
    uint texW,
    uint tilePx,
    float coneWidth
)
{
    uint maskTilePlus1 = uint(round(max(0.0, mat.splatParams.x)));
    if (maskTilePlus1 == 0u)
    {
        return baseLinearAlbedo;
    }
    uint maskTile = maskTilePlus1 - 1u;
    float4 rawMask = sampleMaterialTex(maskTile, uvBase, texW, tilePx, 0.0);
    float maskSum = rawMask.x + rawMask.y + rawMask.z + rawMask.w;
    float4 mask = (maskSum > 1e-4) ? (rawMask / maskSum) : float4(1.0, 0.0, 0.0, 0.0);

    float detailScale = max(0.5, mat.splatParams.y);
    float uvPerMetre = mat.splatParams.z;
    float effRepeatsPerM = (uvPerMetre > 0.0) ? uvPerMetre : 0.45;
    float detailLod = clamp(log2(max(1.0, coneWidth * effRepeatsPerM * float(tilePx) * 0.35)), 0.0, 3.5);

    float2 uvTop = uvBase * detailScale;
    bool useTriplanar = false;
    float3 triW = float3(0.0, 1.0, 0.0);
    float2 uvSideX = uvTop;
    float2 uvSideZ = uvTop;
    if (uvPerMetre > 0.0)
    {
        float3 p6 = pow(abs(nGeom), float3(6.0, 6.0, 6.0));
        float pSum = max(p6.x + p6.y + p6.z, 1e-4);
        triW = p6 / pSum;
        if ((triW.x + triW.z) > 0.02)
        {
            useTriplanar = true;
            uvSideX = hitPos.zy * uvPerMetre;
            uvSideZ = hitPos.xy * uvPerMetre;
        }
    }

    uint detailTiles[4] = {
        mat.splatDetailTiles.x,
        mat.splatDetailTiles.y,
        mat.splatDetailTiles.z,
        mat.splatDetailTiles.w
    };
    float maskWeights[4] = { mask.x, mask.y, mask.z, mask.w };

    float3 detailGamma = float3(0.0, 0.0, 0.0);
    float activeSum = 0.0;
    [unroll]
    for (int ch = 0; ch < 4; ++ch)
    {
        float w = maskWeights[ch];
        if (w > 0.002)
        {
            uint dt = detailTiles[ch];
            float3 dSample = linearToGammaApprox(
                sampleMaterialTex(dt, uvTop, texW, tilePx, detailLod).xyz
            );
            if (useTriplanar)
            {
                float3 dx = linearToGammaApprox(
                    sampleMaterialTex(dt, uvSideX, texW, tilePx, detailLod).xyz
                );
                float3 dz = linearToGammaApprox(
                    sampleMaterialTex(dt, uvSideZ, texW, tilePx, detailLod).xyz
                );
                dSample = dx * triW.x + dSample * triW.y + dz * triW.z;
            }
            detailGamma += dSample * w;
            activeSum += w;
        }
    }
    if (activeSum > 1e-4)
    {
        detailGamma /= activeSum;
    }
    float3 combinedGamma = clamp(2.0 * linearToGammaApprox(baseLinearAlbedo) * detailGamma, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));
    return pow(combinedGamma, float3(2.2, 2.2, 2.2));
}

float3 evalTerrainSplatAlbedoGrad(
    GpuMaterial mat,
    float3 baseLinearAlbedo,
    float2 uvBase,
    float2 ddxBase,
    float2 ddyBase,
    float3 hitPos,
    float3 dPdx,
    float3 dPdy,
    float3 nGeom,
    uint texW,
    uint tilePx
)
{
    uint maskTilePlus1 = uint(round(max(0.0, mat.splatParams.x)));
    if (maskTilePlus1 == 0u)
    {
        return baseLinearAlbedo;
    }
    uint maskTile = maskTilePlus1 - 1u;
    float4 rawMask = sampleMaterialTexGrad(maskTile, uvBase, ddxBase, ddyBase, texW, tilePx);
    float maskSum = rawMask.x + rawMask.y + rawMask.z + rawMask.w;
    float4 mask = (maskSum > 1e-4) ? (rawMask / maskSum) : float4(1.0, 0.0, 0.0, 0.0);

    float detailScale = max(0.5, mat.splatParams.y);
    float uvPerMetre = mat.splatParams.z;
    float2 uvTop = uvBase * detailScale;
    float2 ddxTop = ddxBase * detailScale;
    float2 ddyTop = ddyBase * detailScale;

    bool useTriplanar = false;
    float3 triW = float3(0.0, 1.0, 0.0);
    float2 uvSideX = uvTop;
    float2 uvSideZ = uvTop;
    float2 ddxSideX = ddxTop;
    float2 ddySideX = ddyTop;
    float2 ddxSideZ = ddxTop;
    float2 ddySideZ = ddyTop;
    if (uvPerMetre > 0.0)
    {
        float3 p6 = pow(abs(nGeom), float3(6.0, 6.0, 6.0));
        float pSum = max(p6.x + p6.y + p6.z, 1e-4);
        triW = p6 / pSum;
        if ((triW.x + triW.z) > 0.02)
        {
            useTriplanar = true;
            uvSideX = hitPos.zy * uvPerMetre;
            uvSideZ = hitPos.xy * uvPerMetre;
            ddxSideX = clamp(dPdx.zy * uvPerMetre, float2(-0.25, -0.25), float2(0.25, 0.25));
            ddySideX = clamp(dPdy.zy * uvPerMetre, float2(-0.25, -0.25), float2(0.25, 0.25));
            ddxSideZ = clamp(dPdx.xy * uvPerMetre, float2(-0.25, -0.25), float2(0.25, 0.25));
            ddySideZ = clamp(dPdy.xy * uvPerMetre, float2(-0.25, -0.25), float2(0.25, 0.25));
        }
    }

    uint detailTiles[4] = {
        mat.splatDetailTiles.x,
        mat.splatDetailTiles.y,
        mat.splatDetailTiles.z,
        mat.splatDetailTiles.w
    };
    float maskWeights[4] = { mask.x, mask.y, mask.z, mask.w };

    float3 detailGamma = float3(0.0, 0.0, 0.0);
    float activeSum = 0.0;
    [unroll]
    for (int ch = 0; ch < 4; ++ch)
    {
        float w = maskWeights[ch];
        if (w > 0.002)
        {
            uint dt = detailTiles[ch];
            float3 dSample = linearToGammaApprox(
                sampleMaterialTexGrad(dt, uvTop, ddxTop, ddyTop, texW, tilePx).xyz
            );
            if (useTriplanar)
            {
                float3 dx = linearToGammaApprox(
                    sampleMaterialTexGrad(dt, uvSideX, ddxSideX, ddySideX, texW, tilePx).xyz
                );
                float3 dz = linearToGammaApprox(
                    sampleMaterialTexGrad(dt, uvSideZ, ddxSideZ, ddySideZ, texW, tilePx).xyz
                );
                dSample = dx * triW.x + dSample * triW.y + dz * triW.z;
            }
            detailGamma += dSample * w;
            activeSum += w;
        }
    }
    if (activeSum > 1e-4)
    {
        detailGamma /= activeSum;
    }
    float3 combinedGamma = clamp(2.0 * linearToGammaApprox(baseLinearAlbedo) * detailGamma, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));
    return pow(combinedGamma, float3(2.2, 2.2, 2.2));
}

// Coupled `monorok-physics` surface evaluation: expanding 3D water ripples (rain only, flat ground only!)
// & snow compression tracks (snow blizzard only, flat ground only!).
void evalPhysicsSurfaceCoupling(
    float3 hitPos,
    float3 geomNormal,
    uint weatherMode,
    uint stampCount,
    inout float3 ioNormal,
    out float outSnowDepression
)
{
    outSnowDepression = 0.0;
    bool allowRainRipples = (weatherMode == 3u || weatherMode == 4u) && (geomNormal.y > 0.96);
    bool allowSnowTracks = (weatherMode == 5u) && (geomNormal.y > 0.85);
    if (!allowRainRipples && !allowSnowTracks)
    {
        return;
    }

    float2 rippleGrad = float2(0.0, 0.0);
    for (uint si = 0u; si < stampCount; ++si)
    {
        GpuPhysicsSurfaceStamp st = gSurfaceStamps[si];
        float2 dXZ = hitPos.xz - st.posRadius.xz;
        float dist = length(dXZ);
        float maxR = max(0.15, st.posRadius.w);
        if (dist < maxR && abs(hitPos.y - st.posRadius.y) < 0.12)
        {
            if (st.ageStrengthKind.z < 0.5 && allowRainRipples)
            {
                float age = st.ageStrengthKind.x;
                float front = age * 2.6;
                float env = exp(-abs(dist - front) * 2.8) * exp(-age * 0.55) * (1.0 - dist / maxR);
                float wave = cos((dist - front) * 22.0) * env * st.ageStrengthKind.y * 0.36;
                if (dist > 1e-3)
                {
                    rippleGrad += (dXZ / dist) * wave;
                }
            }
            else if (st.ageStrengthKind.z >= 0.5 && st.ageStrengthKind.z < 1.5 && allowSnowTracks)
            {
                float track = smoothstep(maxR, maxR * 0.25, dist) * st.ageStrengthKind.y * exp(-st.ageStrengthKind.x * 0.08);
                outSnowDepression = max(outSnowDepression, clamp(track, 0.0, 0.95));
            }
        }
    }
    if (allowRainRipples && dot(rippleGrad, rippleGrad) > 1e-7)
    {
        ioNormal = normalize(float3(ioNormal.x + rippleGrad.x, ioNormal.y, ioNormal.z + rippleGrad.y));
    }
}

// Coupled `monorok-audio` 3D spherical echolocation / sonar wavefront ring (`kind == 2.0`, `AUD-010`)!
float3 evalAcousticWavefrontGlow(float3 hitPos)
{
    uint stampCount = min((gUniforms[0].countsAndFlags.z >> 10u) & 0x3Fu, 32u);
    float3 glow = float3(0.0, 0.0, 0.0);
    for (uint si = 0u; si < stampCount; ++si)
    {
        GpuPhysicsSurfaceStamp st = gSurfaceStamps[si];
        if (st.ageStrengthKind.z >= 1.5)
        {
            float d3 = length(hitPos - st.posRadius.xyz);
            float maxR = max(2.0, st.posRadius.w);
            if (d3 < maxR)
            {
                float age = st.ageStrengthKind.x;
                float front = age * 13.5;
                float distToFront = d3 - front;
                float leadShell = exp(-pow(distToFront * 3.4, 2.0));
                float wakeMask = smoothstep(-3.4, 0.0, distToFront) * smoothstep(0.35, -0.05, distToFront);
                float harmonicRing = max(0.0, cos(distToFront * 12.5)) * wakeMask * 0.55;
                float gx = hitPos.x * 1.5 - floor(hitPos.x * 1.5) - 0.5;
                float gz = hitPos.z * 1.5 - floor(hitPos.z * 1.5) - 0.5;
                float gridLine = max(exp(-gx * gx * 85.0), exp(-gz * gz * 85.0)) * wakeMask * 0.26;
                float atten = (1.0 - d3 / maxR) * exp(-age * 0.58) * st.ageStrengthKind.y;
                float3 crestCol = float3(0.22, 1.85, 2.35) * leadShell
                    + float3(1.45, 0.38, 1.65) * harmonicRing
                    + float3(0.18, 0.95, 1.25) * gridLine;
                glow += crestCol * atten * 2.4;
            }
        }
    }
    return glow;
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

    // Emit stratified photons across the optical scene bounds (`[-5.5, 5.5] x [-7.0, 2.5]`),
    // splitting budget between Sun (70%) and primary Spot/Point emitter (30%).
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
        rayDir = normalize(targetPt - rayOrigin);
        photonPower = lt.colorIntensity.xyz * (lt.colorIntensity.w * 0.018) * spectralTint;
    }
    else
    {
        float3 toSun = normalize(u.sunDirLux.xyz);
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
                // Single-sheet architectural window panes transmit un-focused light without discrete photon dots.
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
        // Reflective ring / gold / copper / rippled water photon caustic bounce!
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

// Smooth 4-tap XZ bilinear World-Space Caustic Photon Grid lookup (zero salt-and-pepper noise, zero voxel seams!).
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
    bool causticsActive = (uint(round(max(0.0, gUniforms[0].skyParams0.w))) & 4u) != 0u;
    float3 foliageTrans = float3(1.0, 1.0, 1.0);
    uint foliageHits = 0u;
    uint candChecks = 0u;
    // Opaque terrain/rock receivers get crisp `88%`-depth grass-blade & leaf shadows on the very
    // first layer, while foliage receivers attenuate gently on layer 1 so intersecting grass X-cards
    // never cast harsh black stripes onto themselves!
    float3 firstLeafTrans = receiverIsFoliage
        ? float3(0.48, 0.56, 0.36)
        : float3(0.10, 0.13, 0.07);
    float3 deeperLeafTrans = receiverIsFoliage
        ? float3(0.26, 0.32, 0.18)
        : float3(0.14, 0.18, 0.09);

    // Always use hardware `RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH`! Any opaque non-glass hit
    // blocks the ray to `0.0` immediately without traversing the rest of the 220 m scene; only
    // in the rare (<0.01%) case where the terminating hit is `isDielectricGlass` do we test behind it.
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> rqFast;
    rqFast.TraceRayInline(gSceneTlas, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH, 0x02u, ray);
    while (rqFast.Proceed())
    {
        if (rqFast.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE && candChecks < 12u)
        {
            candChecks += 1u;
            uint candInst = rqFast.CandidateInstanceID();
            if (evalAlphaCutoutPasses(
                    candInst,
                    rqFast.CandidatePrimitiveIndex(),
                    rqFast.CandidateTriangleBarycentrics(),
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
    float causticGain = transmission * (0.015 + rimShadow + pow(ndL, focusPower) * focusPeak);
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
        float cosAngle = dot(-outLDir, normalize(light.dirInnerCos.xyz));
        float outerCos = light.outerRadiusShadowVol.x;
        float innerCos = max(outerCos + 1e-4, light.dirInnerCos.w);
        float cone = clamp((cosAngle - outerCos) / (innerCos - outerCos), 0.0, 1.0);
        atten *= cone * cone;
    }
    return light.colorIntensity.xyz * (light.colorIntensity.w * atten);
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
    float3 albedo = mat.baseColor.xyz * sampleMaterialTex(mat.tiles.x, uv, texW, tilePx, secAlbedoLod).xyz;

    float3 secObjN = cross(v1.position - v0.position, v2.position - v0.position);
    float3 secFaceN = float3(
        dot(meta.normalRow0.xyz, secObjN),
        dot(meta.normalRow1.xyz, secObjN),
        dot(meta.normalRow2.xyz, secObjN)
    );
    float3 nWorld = interpolateWorldNormal(instIdx, primIdx, bary);
    secFaceN = (dot(secFaceN, secFaceN) > 1e-12) ? normalize(secFaceN) : nWorld;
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
        nWorld = normalize(lerp(nWorld, float3(0.0, 1.0, 0.0), 0.28));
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
            nWorld = normalize(nWorld + (-inRayDir) * (0.02 - secViewDot));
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
    float3 biasPos = hitPos + normalize(secFaceN * 0.78 + nWorld * 0.22) * 0.028;

    GpuFrameUniforms secU = gUniforms[0];
    uint secFlags = secU.countsAndFlags.w & 0xFFFFu;
    uint secWeatherMode = (secFlags >> 6u) & 7u;
    float secWeatherInt = float((secFlags >> 9u) & 0x7Fu) / 127.0;
    float secTimeSec = secU.cameraUpTime.w;
    float secSkyInt = max(0.05, secU.fogParams.w);

    // Single sky/roof/canopy visibility probe (respecting alpha-cutout reeds & foliage!)
    // so submerged shallow mud beneath reeds matches Branch B's sky occlusion seamlessly.
    float3 secSkyDir = normalize(float3(nWorld.x * 0.35, max(0.55, nWorld.y * 0.75 + 0.45), nWorld.z * 0.35));
    if (dot(secSkyDir, toSun) > 0.94)
    {
        secSkyDir = normalize(float3(secSkyDir.x - toSun.x * 0.35, max(0.35, secSkyDir.y), secSkyDir.z - toSun.z * 0.35));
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
            if (evalAlphaCutoutPasses(
                    rqSecSky.CandidateInstanceID(),
                    rqSecSky.CandidatePrimitiveIndex(),
                    rqSecSky.CandidateTriangleBarycentrics(),
                    texW,
                    tilePx
                ))
            {
                rqSecSky.CommitNonOpaqueTriangleHit();
            }
        }
    }
    bool secOpenSky = (rqSecSky.CommittedStatus() == COMMITTED_NOTHING);

    if ((secWeatherMode == 3u || secWeatherMode == 4u) && secWeatherInt > 0.01 && !isDielectricGlass(mat) && secOpenSky)
    {
        float secWetness = secWeatherInt * clamp(nWorld.y * 0.8 + 0.35, 0.0, 1.0);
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

    // Lightweight Branch-B-matched hemisphere sky ambient (zero 400-line cloud/star/lightning inlining!)
    // so shallow water shorelines (`shoreFade -> 0`) blend seamlessly into dry terrain!
    float secHemiBoost = secU.colorGradeParams.w;
    float secHemiUp = 0.42 + 0.58 * clamp(nWorld.y * 0.5 + 0.5, 0.0, 1.0);
    bool secHasSkyCube = (uint(round(max(0.0, secU.skyParams0.w))) & 1u) != 0u;
    float secProcBlend = clamp(secU.weatherSkyParams0.z, 0.0, 1.0);
    float secCubeWeight = secHasSkyCube ? (1.0 - smoothstep(0.35, 0.65, secProcBlend)) : 0.0;
    float secBaseGiScale = lerp(0.88, clamp(secSkyInt * 0.52, 0.20, 0.52), secCubeWeight);
    float secBoostGiScale = lerp(0.55, 0.28, secCubeWeight);
    float secOpenSkyScale = secBaseGiScale + max(0.0, secHemiBoost) * secBoostGiScale * secHemiUp;

    float3 skyHemi;
    float3 sunBounce = float3(0.0, 0.0, 0.0);
    if (secOpenSky)
    {
        // Fast analytical Rayleigh/overcast zenith + optional cubemap top-face hemisphere tint (matches Branch B `giSampleIrr`!).
        float sunY = toSun.y;
        float dayFac = smoothstep(-0.08, 0.28, sunY);
        float nightFac = smoothstep(0.04, -0.14, sunY);
        float sunsetBell = exp(-pow((sunY - 0.05) / 0.14, 2.0));
        float3 zenDay = float3(0.11, 0.28, 0.68);
        float3 zenDusk = float3(0.06, 0.09, 0.22);
        float3 zenNight = float3(0.008, 0.014, 0.032);
        float3 zenCol = lerp(lerp(zenNight, zenDusk, smoothstep(-0.14, 0.04, sunY)), zenDay, dayFac);
        float3 horDay = float3(0.52, 0.68, 0.88);
        float3 horDusk = float3(1.10, 0.42, 0.16);
        float3 horNight = float3(0.018, 0.028, 0.052);
        float3 horCol = lerp(lerp(horNight, horDusk, sunsetBell), horDay, dayFac * (1.0 - 0.45 * sunsetBell));
        float3 procSky = lerp(horCol, zenCol, 0.52);
        float skyOvercast = (secWeatherMode >= 2u) ? clamp(secWeatherInt * 0.85, 0.0, 0.92) : 0.0;
        float3 overcastCol = (secWeatherMode == 5u)
            ? lerp(float3(0.04, 0.05, 0.07), float3(0.46, 0.52, 0.60), dayFac)
            : lerp(float3(0.014, 0.018, 0.028), float3(0.18, 0.22, 0.28), dayFac);
        procSky = lerp(procSky, overcastCol * 0.84, skyOvercast * 0.65) * secSkyInt;
        if (secHasSkyCube && secProcBlend < 0.999)
        {
            float3 boxDir = normalize(float3(secSkyDir.x, max(secSkyDir.y, 0.25) * 1.45, secSkyDir.z));
            float3 colA = sampleCubemapStrip(gSkyCubemapStripA, rotateAroundY(boxDir, secU.skyParams0.y));
            float3 colB = sampleCubemapStrip(gSkyCubemapStripB, rotateAroundY(boxDir, secU.skyParams0.z));
            float3 cubeSky = max(lerp(colA, colB, clamp(secU.skyParams0.x, 0.0, 1.0)) * secU.skyTintCloudsRot.xyz * secSkyInt, float3(0.0, 0.0, 0.0));
            procSky = lerp(cubeSky, procSky, secProcBlend);
        }
        uint secEmMode = uint(round(max(0.0, secU.emissionParams.x)));
        float secEmInt = clamp(secU.emissionParams.y, 0.0, 1.0);
        if (secEmMode > 0u && secEmInt > 0.002)
        {
            float3 emHemi = (secEmMode == 1u)
                ? float3(0.42, 0.045, 0.020)
                : ((secEmMode == 2u) ? float3(0.06, 0.22, 0.34) : float3(0.32, 0.11, 0.022));
            procSky = lerp(procSky, emHemi * max(secSkyInt, 0.45), secEmInt * 0.72);
        }
        skyHemi = procSky * (secOpenSkyScale * 0.56);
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
    bool secHasCaustics = (uint(round(max(0.0, secU.skyParams0.w))) & 4u) != 0u;
    float3 secCaustics = secHasCaustics ? queryCausticPhotonGrid(hitPos) : float3(0.0, 0.0, 0.0);
    hdr += albedo * (1.0 - metal) * (skyHemi + sunBounce + secCaustics / PI);
    hdr += evalAcousticWavefrontGlow(hitPos);
    return hdr;
}

// Refracts a mirror/secondary ray cleanly through dielectric glass spheres, cubes, lenses, goblets, & display boxes!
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
        nEntry = normalize(float3(nEntry.x - wSlopeSec.x, nEntry.y, nEntry.z - wSlopeSec.y));
    }
    float f0 = pow((ior - 1.0) / (ior + 1.0), 2.0);
    float cosI = max(0.0, dot(nEntry, -inRayDir));
    float fresnel = clamp(f0 + (1.0 - f0) * pow(1.0 - cosI, 5.0), 0.02, 1.0);

    float3 rDir = reflect(inRayDir, nEntry);
    if (ior < 1.38 && nEntry.y > 0.65 && rDir.y < 0.01)
    {
        rDir = normalize(float3(rDir.x, 0.01, rDir.z));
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
            if (evalAlphaCutoutPasses(
                    rqR.CandidateInstanceID(),
                    rqR.CandidatePrimitiveIndex(),
                    rqR.CandidateTriangleBarycentrics(),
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
        : evalPhysicalSky(rDir, toSun, sunColor, skyIntensity, weatherMode, weatherInt, timeSec);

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
            if (evalAlphaCutoutPasses(
                    rqIn.CandidateInstanceID(),
                    rqIn.CandidatePrimitiveIndex(),
                    rqIn.CandidateTriangleBarycentrics(),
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

    // Trace transmitted ray (and pass cleanly through a 2nd glass wall if e.g. candle inside hollow glass box!)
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
                if (evalAlphaCutoutPasses(
                        rqT.CandidateInstanceID(),
                        rqT.CandidatePrimitiveIndex(),
                        rqT.CandidateTriangleBarycentrics(),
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
        : evalPhysicalSky(curDir, toSun, sunColor, skyIntensity, weatherMode, weatherInt, timeSec);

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

// True 3D World-Space Precipitation (`RainLight`, `RainThunderstorm`, `SnowBlizzard`):
// Traverses wind-tilted 3D world-space columns via 2-cascade Amanatides-Woo DDA (`0.72 m` near + `1.85 m` mid),
// evaluates exact 3D ray-to-capsule closest approach (foreshortens naturally at zenith/nadir with zero
// camera-locked cylinder artifacts!), and checks hardware `gSceneTlas` overhead occlusion so roofs,
// interiors, bridges, and overhangs stay physically dry!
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

            // Keep drop centers inside `[0.16, 0.84]` of each cell so their capsule radius
            // never crosses cell walls (100% seamless single-cell DDA without neighbor checks!).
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
                        float radialProfile = exp(-pow(dist3D / optRadius, 2.0) * 2.25);
                        float subPxAtten = clamp((physRadius * 2.4) / max(optRadius, 1e-4), 0.28, 0.85);
                        // Out-of-focus camera aperture fade on very close drops (`< 1.8 m`) so foreground
                        // streaks stay fine, translucent water threads instead of thick bright bars!
                        float nearFade = smoothstep(0.65, 2.10, tStar);
                        float farFade = 1.0 - smoothstep(tEnd * 0.55, tEnd, tStar);
                        float longitudinal = 1.0;
                        if (!isSnow)
                        {
                            float sNorm = sStar / max(halfLen, 1e-4);
                            longitudinal = smoothstep(-1.0, -0.74, sNorm)
                                * pow(clamp(1.0 - (sNorm + 0.74) / 1.74, 0.0, 1.0), 0.95);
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
    float3 upPrecip = normalize(float3(-windVel.x * windTilt, 10.5, -windVel.y * windTilt));
    float3 axisU = normalize(cross(upPrecip, float3(0.0, 0.0, 1.0)));
    float3 axisV = cross(axisU, upPrecip);

    float3 rOrig = float3(dot(camEye, axisU), dot(camEye, axisV), dot(camEye, upPrecip));
    float3 rDir = float3(dot(rayDir, axisU), dot(rayDir, axisV), dot(rayDir, upPrecip));
    float pxAngularRad = (2.0 * fovTan) / max(screenHeight, 256.0);

    float nearestDropT = 1e6;
    float nearW = evalPrecipitationCascade(
        rOrig, rDir, maxDist, pxAngularRad, timeSec, weatherInt, isSnow,
        isSnow ? 0.34 : 0.34, 0.42, 5.6, 13u, 0x27D4EB2Du, nearestDropT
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

    // Hardware overhead roof/bridge/interior occlusion (`gSceneTlas`, opaque casters only so alpha-cutout
    // tree AABBs never carve artificial rectangular dry boxes; executes ONLY on `< 3%` drop-hit pixels!).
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

    // Local lamp / campfire illumination on nearby 3D raindrops & snowflakes!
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
    float3 camFwd = normalize(u.cameraForwardAspect.xyz);
    float3 camRight = normalize(u.cameraRightExposure.xyz);
    float3 camUp = normalize(u.cameraUpTime.xyz);

    float logRatio = log(CLUSTER_Z_FAR / CLUSTER_Z_NEAR);
    float z0 = (sz == 0u)
        ? 0.0
        : (CLUSTER_Z_NEAR * exp(logRatio * (float(sz) / float(CLUSTER_GRID_Z))));
    float z1 = (sz == CLUSTER_GRID_Z - 1u)
        ? 460.0
        : (CLUSTER_Z_NEAR * exp(logRatio * (float(sz + 1u) / float(CLUSTER_GRID_Z))));

    float padSlopeX = (2.0 / max(float(width), 64.0)) * 2.0 * aspect * fovTan;
    float padSlopeY = (2.0 / max(float(height), 64.0)) * 2.0 * fovTan;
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
    float3 camFwdUnit = normalize(u.cameraForwardAspect.xyz);
    float ndcX = (2.0 * ((float(min(px, max(width, 1u) - 1u)) + 0.5 + jitter.x) / max(float(width), 1.0)) - 1.0) * aspect;
    float ndcY = 1.0 - 2.0 * ((float(min(py, max(height, 1u) - 1u)) + 0.5 + jitter.y) / max(float(height), 1.0));
    float3 rayDir = normalize(
        u.cameraForwardAspect.xyz + u.cameraRightExposure.xyz * (ndcX * fovTan) + u.cameraUpTime.xyz * (ndcY * fovTan)
    );

    float3 toSun = normalize(u.sunDirLux.xyz);
    float3 sunSkyColor = u.sunColorFogDensity.xyz;
    float lightningFlash = lightningFlashEnvelope(timeSec, weatherMode, weatherInt);
    float overcastSunDamp = (weatherMode >= 2u) ? (1.0 - weatherInt * 0.72) : 1.0;
    float baseSunScale = max(0.0, u.sunDirLux.w * overcastSunDamp);
    float flashLightRad = lightningFlash * 0.85;
    float sunScale = baseSunScale + flashLightRad;
    float3 toDirLight = toSun;
    if (lightningFlash > 0.01 && dot(u.lightningParams.xyz, u.lightningParams.xyz) > 0.01)
    {
        float3 boltDir = normalize(u.lightningParams.xyz);
        float3 boltLightDir = normalize(float3(boltDir.x, max(boltDir.y, 0.18), boltDir.z));
        float flashWeight = clamp(flashLightRad / max(baseSunScale + flashLightRad, 0.05), 0.0, 0.96);
        toDirLight = normalize(lerp(toSun, boltLightDir, flashWeight));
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
    float4 nextReservoir = float4(0.0, 0.0, 0.0, 0.0);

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

        // Exact rigid-body (`meta.prevRow0..2`) + dual-skinned (`v.prevPosition`) previous-frame world position!
        float3 localPrevPos = v0.prevPosition * b0 + v1.prevPosition * bary.x + v2.prevPosition * bary.y;
        float3 prevSurfaceWorldPos = float3(
            dot(meta.prevRow0.xyz, localPrevPos) + meta.prevRow0.w,
            dot(meta.prevRow1.xyz, localPrevPos) + meta.prevRow1.w,
            dot(meta.prevRow2.xyz, localPrevPos) + meta.prevRow2.w
        );
        reprojectionWorldPos = prevSurfaceWorldPos;

        float3 dp1 = v1.position - v0.position;
        float3 dp2 = v2.position - v0.position;
        float3 objFaceN = cross(dp1, dp2);
        float3 nFace = float3(
            dot(meta.normalRow0.xyz, objFaceN),
            dot(meta.normalRow1.xyz, objFaceN),
            dot(meta.normalRow2.xyz, objFaceN)
        );
        GpuMaterial mat = gMaterials[meta.materialIndex];
        bool isFoliage = isFoliageMaterial(mat);
        float3 nGeom = interpolateWorldNormal(instIdx, primIdx, bary);
        nFace = (dot(nFace, nFace) > 1e-12) ? normalize(nFace) : nGeom;
        if (dot(nFace, -rayDir) < 0.0)
        {
            nFace = -nFace;
        }
        if (isFoliage)
        {
            // Preserve outward canopy / upward `[0, 1, 0]` grass normals across intersecting X-cards
            // instead of flipping 180 deg against flat card `nFace`!
            if (nGeom.y < -0.15)
            {
                nGeom = -nGeom;
            }
            nGeom = normalize(lerp(nGeom, float3(0.0, 1.0, 0.0), 0.28));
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
                nGeom = normalize(nGeom + (-rayDir) * (0.02 - geomViewDot));
            }
        }

        float uvScale = max(0.05, mat.roughUvCutoffCoat.y);
        float2 uv = (float2(v0.u, v0.v) * b0 + float2(v1.u, v1.v) * bary.x + float2(v2.u, v2.v) * bary.y) * uvScale;
        float2 foliageWindUv = evalFoliageWindUvOffset(mat, hitPos, uv, timeSec);
        uv += foliageWindUv;
        primaryHitGeomN = nGeom;

        // Exact world-space triangle edges (`M * dp`) reconstructed from inverse-transpose `normalRow`,
        // ensuring both tangent/bitangent normal-mapping and analytical ray-differential UV gradients
        // (`Igehy 1999`) stay 100% distortion-free even under non-uniform `Transform.scale` (e.g. HUD FOV)!
        float nScale0 = max(dot(meta.normalRow0.xyz, meta.normalRow0.xyz), 1e-8);
        float nScale1 = max(dot(meta.normalRow1.xyz, meta.normalRow1.xyz), 1e-8);
        float nScale2 = max(dot(meta.normalRow2.xyz, meta.normalRow2.xyz), 1e-8);
        float3 e1 = float3(
            dot(meta.normalRow0.xyz / nScale0, dp1),
            dot(meta.normalRow1.xyz / nScale1, dp1),
            dot(meta.normalRow2.xyz / nScale2, dp1)
        );
        float3 e2 = float3(
            dot(meta.normalRow0.xyz / nScale0, dp2),
            dot(meta.normalRow1.xyz / nScale1, dp2),
            dot(meta.normalRow2.xyz / nScale2, dp2)
        );

        float3 refUp = (abs(nGeom.y) < 0.98) ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
        float3 tangent = normalize(cross(refUp, nGeom));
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
        float3 e1CrossE2 = cross(e1, e2);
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

        float4 albedoTex = sampleMaterialTexGrad(mat.tiles.x, uv, ddxUv, ddyUv, texW, tilePx);
        float4 normalTex = sampleMaterialTexGrad(mat.tiles.y, uv, ddxUv, ddyUv, texW, tilePx);
        float4 mrTex = sampleMaterialTexGrad(mat.tiles.z, uv, ddxUv, ddyUv, texW, tilePx);

        float3 albedo = evalTerrainSplatAlbedoGrad(
            mat,
            mat.baseColor.xyz * albedoTex.xyz,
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
        float roughness = clamp(mat.roughUvCutoffCoat.x * (0.5 + mrTex.y), 0.03, 1.0);
        float metallic = clamp(mat.emissiveMetallic.w * (0.5 + mrTex.z), 0.0, 1.0);
        float clearcoat = clamp(mat.roughUvCutoffCoat.w, 0.0, 1.0);
        float clearcoatRough = clamp(mat.coatRoughSheenSubsurf.x, 0.03, 1.0);
        float sheenRough = clamp(mat.coatRoughSheenSubsurf.y, 0.07, 1.0);
        float sheenInt = max(0.0, mat.coatRoughSheenSubsurf.z);
        float subsurf = isDielectricGlass(mat) ? 0.0 : clamp(mat.coatRoughSheenSubsurf.w, 0.0, 1.0);

        float iridescenceInt;
        float filmThickNm;
        float dispersionStr;
        unpackMaterialOptics(mat, iridescenceInt, filmThickNm, dispersionStr);

        float3 nWorld = nGeom;
        float2 normalDelta = normalTex.xy - float2(0.5019608, 0.5019608);
        if (dot(normalDelta, normalDelta) > 0.00015)
        {
            float3 tsNormal = normalize(float3(normalDelta * 2.0, max(0.28, normalTex.z * 2.0 - 1.0)));
            nWorld = normalize(tangent * (tsNormal.x * 0.85) + bitangent * (tsNormal.y * 0.85) + nGeom * tsNormal.z);
            if (!isFoliage)
            {
                float viewDot = dot(nWorld, -rayDir);
                if (viewDot < 0.02)
                {
                    nWorld = normalize(nWorld + (-rayDir) * (0.02 - viewDot));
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

        float snowDepression = 0.0;
        if (!isDielectricGlass(mat))
        {
            evalPhysicsSurfaceCoupling(hitPos, nGeom, weatherMode, stampCount, nWorld, snowDepression);
        }

        // Live Weather + Coupled Physics Ripples & Snow Tracks!
        if ((weatherMode == 3u || weatherMode == 4u) && weatherInt > 0.01 && !isDielectricGlass(mat))
        {
            // Overhead opaque roof/bridge occlusion so rain wetness and ripples stay outdoors.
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
            if (rqWetRoof.CommittedStatus() == COMMITTED_NOTHING)
            {
            float wetness = weatherInt * clamp(nGeom.y * 0.8 + 0.35, 0.0, 1.0);
            if (isFoliage)
            {
                // Wet leaves and grass darken with absorbed water and gain a gentle damp wax sheen
                // without turning mirror-silvery against overcast skies.
                albedo *= lerp(1.0, 0.56, wetness * (1.0 - metallic));
                clearcoat = max(clearcoat, wetness * 0.16);
                clearcoatRough = min(clearcoatRough, lerp(0.36, 0.26, wetness));
                roughness = lerp(roughness, 0.44, wetness * 0.55);
            }
            else
            {
                // Smooth world-space puddle mask on flat ground (`nGeom.y > 0.84`) so standing
                // puddles reflect mirror-like with ripples while damp mud/bark stays rich dark earth.
                float2 pUv = hitPos.xz * 0.16;
                float2 pI = floor(pUv);
                float2 pF = frac(pUv);
                pF = pF * pF * (3.0 - 2.0 * pF);
                float pNoise = lerp(
                    lerp(hash2d(pI), hash2d(pI + float2(1.0, 0.0)), pF.x),
                    lerp(hash2d(pI + float2(0.0, 1.0)), hash2d(pI + float2(1.0, 1.0)), pF.x),
                    pF.y
                );
                float puddleMask = smoothstep(0.42, 0.72, pNoise) * smoothstep(0.82, 0.95, nGeom.y) * wetness;
                albedo *= lerp(1.0, 0.52, wetness * (1.0 - metallic));
                clearcoat = max(clearcoat, lerp(wetness * 0.28, 0.92, puddleMask));
                clearcoatRough = min(clearcoatRough, lerp(0.28, 0.035, puddleMask));
                roughness = lerp(roughness, lerp(0.34, 0.06, puddleMask), wetness * 0.72);
                if (puddleMask > 0.15)
                {
                    float2 pCell = floor(hitPos.xz * 2.5);
                    float2 pLocal = hitPos.xz * 2.5 - pCell - float2(0.5, 0.5);
                    float phase = hash2d(pCell) * 6.28318;
                    float rDist = length(pLocal);
                    float wave = sin(rDist * 34.0 - timeSec * 6.5 + phase) * exp(-rDist * 5.0) * puddleMask * 0.15;
                    float2 rGrad = (rDist > 1e-3) ? (pLocal / rDist) * wave : float2(0.0, 0.0);
                    nWorld = normalize(float3(nWorld.x + rGrad.x, nWorld.y, nWorld.z + rGrad.y));
                }
            }
            }
        }
        else if (weatherMode == 5u && weatherInt > 0.01 && !isDielectricGlass(mat))
        {
            float baseSnow = smoothstep(0.38, 0.82, nWorld.y) * weatherInt;
            float snowMask = baseSnow * (1.0 - snowDepression * 0.82);
            albedo = lerp(albedo, float3(0.93, 0.96, 1.0), snowMask);
            // Compressed snow tracks darken & glaze slightly where physics bodies/feet passed!
            albedo *= (1.0 - baseSnow * snowDepression * 0.30);
            metallic = lerp(metallic, 0.0, snowMask);
            roughness = lerp(roughness, lerp(0.58, 0.18, snowDepression), baseSnow);
            sheenInt = max(sheenInt, 0.45 * snowMask);
            subsurf = max(subsurf, 0.35 * snowMask);
        }

        // Keep geometric normal in G-buffer for opaque & water surfaces so SVGF's `pow(dot(n0, n1), 28)`
        // spatial denoiser stays 100% smooth across normal-mapped bricks, terrain, water, and weapons!
        if (dot(foliageWindUv, foliageWindUv) > 1e-9)
        {
            nWorld = normalize(nWorld + tangent * (foliageWindUv.x * 5.5) + bitangent * (foliageWindUv.y * 5.5));
        }
        bool isGlassOrWater = isDielectricGlass(mat);
        bool isWaterSurface = isGlassOrWater && (resolveMaterialIor(mat) < 1.38) && (nGeom.y > 0.65);
        outNormal = (isGlassOrWater && !isWaterSurface) ? nWorld : nGeom;
        outRough = roughness;
        // Offset secondary/shadow/GI rays along the true geometric triangle plane (`nFace`) scaled
        // by hit distance (`Ray Tracing Gems` Ch. 6) so grazing low-poly terrain & curved meshes
        // never self-occlude, while close-up near-scaled first-person viewmodels (`hitDist < 0.40 m`)
        // use millimeter-scale bias so thin fingers and weapon receivers never punch through themselves!
        bool isNearViewmodel = hitDist < 0.40;
        float rayBiasDist = isNearViewmodel
            ? max(0.0012, hitDist * 0.004)
            : max(0.016, hitDist * 0.0016);
        float3 rayOriginBias = hitPos + normalize(nFace * 0.78 + nGeom * 0.22) * rayBiasDist;

        // ====================================================================
        // Branch A: Dielectric Glass / Animated Water + Cauchy Dispersion
        //           + Belcour-Barla Airy Thin-Film + Shoreline Fade & Foam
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
                // Wave-free depth probe stepped backward along `-rayDir` (`transMask = 0x02u` excludes water)
                // so FP32 rounding never starts underneath shallow shoreline terrain!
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
                        if (evalAlphaCutoutPasses(
                                rqWaterDepth.CandidateInstanceID(),
                                rqWaterDepth.CandidatePrimitiveIndex(),
                                rqWaterDepth.CandidateTriangleBarycentrics(),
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

                // Damp static normal map & animated wave slope smoothly to flat right at the shoreline.
                float3 nWater = normalize(lerp(nGeom, nWorld, shoreFade));
                float2 wSlope = evalWaterWaveSlope(hitPos.xz, timeSec, hitDist, u.cloudsOffsetPad.zw) * shoreFade;
                nWorld = normalize(float3(nWater.x - wSlope.x, nWater.y, nWater.z - wSlope.y));
                float waterViewDot = dot(nWorld, -rayDir);
                if (waterViewDot < 0.04)
                {
                    nWorld = normalize(nWorld + (-rayDir) * (0.04 - waterViewDot));
                }
            }

            float f0Scalar = pow((ior - 1.0) / (ior + 1.0), 2.0);
            float cosI = max(0.0, dot(nWorld, -rayDir));
            float fresnel = clamp(f0Scalar + (1.0 - f0Scalar) * pow(1.0 - cosI, 5.0), 0.02, 1.0);
            float3 thinFilmTint = evalThinFilmIridescence(cosI, iridescenceInt, filmThickNm);

            float3 reflDir = reflect(rayDir, nWorld);
            if (isWaterSurface && reflDir.y < 0.01)
            {
                reflDir = normalize(float3(reflDir.x, 0.01, reflDir.z));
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
                    if (evalAlphaCutoutPasses(
                            rqGRefl.CandidateInstanceID(),
                            rqGRefl.CandidatePrimitiveIndex(),
                            rqGRefl.CandidateTriangleBarycentrics(),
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
                : evalPhysicalSky(reflDir, toSun, sunColor, skyIntensity, weatherMode, weatherInt, timeSec);
            if (u.colorGradeParams.x > 0.0)
            {
                float rFogStart = max(0.0, u.fogColorStart.w);
                float rFogSpan = max(u.colorGradeParams.x - rFogStart, 1.0);
                float rTFog = clamp(((hitDist + reflDist) - rFogStart) / rFogSpan, 0.0, 1.0);
                float rFogAmt = clamp(1.0 - exp(-2.5 * rTFog * (0.45 + 0.55 * rTFog)), 0.0, 0.97);
                float3 rHoriz = evalFastAnalyticSky(normalize(float3(reflDir.x, max(0.03, reflDir.y * 0.25 + 0.04), reflDir.z)), toSun, sunColor, skyIntensity, weatherMode, weatherInt);
                float3 rFogCol = (u.fogColorStart.x >= 0.0) ? lerp(u.fogColorStart.xyz, rHoriz, 0.28) : rHoriz;
                reflRadiance = lerp(reflRadiance, rFogCol, rFogAmt);
            }

            float2 roughJit = (roughness > 0.055 && !isWaterSurface)
                ? float2(rand01(rngSeed) - 0.5, rand01(rngSeed) - 0.5) * (roughness * roughness * 0.35)
                : float2(0.0, 0.0);
            float3 nMicro = normalize(nWorld + tangent * roughJit.x + bitangent * roughJit.y);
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
                exitDirG = normalize(lerp(rayDir, refrDir1, shoreFade));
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
                        if (evalAlphaCutoutPasses(
                                rqInside.CandidateInstanceID(),
                                rqInside.CandidatePrimitiveIndex(),
                                rqInside.CandidateTriangleBarycentrics(),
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
                    // Thin single-sheet architectural window pane: parallel front/back Snell faces cancel
                    // angular ray bending (`exitDir == rayDir`), preventing prism distortion through windows!
                    float3 panePerturb = (nMicro - nGeom) * 0.05;
                    exitOrigin = hitPos + rayDir * 0.025;
                    exitDirG = normalize(rayDir + panePerturb);
                    exitDirR = exitDirG;
                    exitDirB = exitDirG;
                    beerAbsorption = lerp(float3(1.0, 1.0, 1.0), clamp(albedo, float3(0.05, 0.05, 0.05), float3(1.0, 1.0, 1.0)), 0.35);
                }
            }

            // Trace central Green channel (with nested 2nd-glass support) + simultaneous Red/Blue Cauchy channels (zero temporal flicker!)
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
                        if (evalAlphaCutoutPasses(
                                rqTrans.CandidateInstanceID(),
                                rqTrans.CandidatePrimitiveIndex(),
                                rqTrans.CandidateTriangleBarycentrics(),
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
                : evalPhysicalSky(exitDirG, toSun, sunColor, skyIntensity, weatherMode, weatherInt, timeSec);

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
                        if (evalAlphaCutoutPasses(
                                rqR.CandidateInstanceID(),
                                rqR.CandidatePrimitiveIndex(),
                                rqR.CandidateTriangleBarycentrics(),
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
                    : evalPhysicalSky(exitDirR, toSun, sunColor, skyIntensity, weatherMode, weatherInt, timeSec);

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
                        if (evalAlphaCutoutPasses(
                                rqB.CandidateInstanceID(),
                                rqB.CandidatePrimitiveIndex(),
                                rqB.CandidateTriangleBarycentrics(),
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
                    : evalPhysicalSky(exitDirB, toSun, sunColor, skyIntensity, weatherMode, weatherInt, timeSec);

                transRadiance = float3(radR.x, transRadiance.y, radB.z);
            }

            float3 glassSpec = evalDisneyMultiLobeBsdf(
                nWorld, -rayDir, toDirLight, float3(1.0, 1.0, 1.0), 0.0, max(0.035, roughness),
                1.0, max(0.035, roughness), 0.0, 0.5, 0.0, iridescenceInt, filmThickNm
            ) * sunColor * sunScale;

            float effFresnel = fresnel * shoreFade;
            float transmissionWeight = lerp(1.0, clamp(1.0 - mat.baseColor.w, 0.0, 1.0), shoreFade);
            // Physically saturated wet-bed darkening under shallow water prevents a bright
            // dry-looking rim right along the water-terrain intersection line.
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
                // Demodulate all rough/satin surfaces (including rough/painted/gunmetal metals above the
                // `0.24` mirror-reflection gate) so SVGF never blurs crisp weapon/prop albedo textures!
                float roughDemod = smoothstep(0.16, 0.34, roughness);
                float nonMirrorMetal = smoothstep(0.24, 0.42, effSpecRough);
                opaqueRoughMod = roughDemod * max(1.0 - smoothstep(0.15, 0.55, metallic), nonMirrorMetal);
            }
            float3 directHdr = float3(0.0, 0.0, 0.0);
            if (sunScale > 0.001)
            {
                float faceSun = dot(nFace, toDirLight);
                float terminatorFade = (isFoliage || subsurf > 0.05) ? 1.0 : smoothstep(-0.02, 0.06, faceSun);
                if (terminatorFade > 0.001)
                {
                    float3 sunRayOrigin = isFoliage
                        ? (hitPos + toDirLight * max(0.14, hitDist * 0.003))
                        : rayOriginBias;
                    float3 sunTrans = traceShadowTransmittanceEx(sunRayOrigin, toDirLight, 220.0, texW, tilePx, isFoliage);
                    float3 sunBsdf = evalDisneyMultiLobeBsdf(
                        nWorld, -rayDir, toDirLight, albedo, metallic, roughness,
                        clearcoat, clearcoatRough, sheenInt, sheenRough, subsurf, iridescenceInt, filmThickNm
                    );
                    directHdr += sunBsdf * sunColor * sunScale * sunTrans * terminatorFade;
                }
            }

            // Add real Snell-refracted & mirror-reflected Light-Space Photon Caustics (`Pass 0`) when active!
            bool hasCaustics = (uint(round(max(0.0, u.skyParams0.w))) & 4u) != 0u;
            float3 photonCaustics = hasCaustics ? queryCausticPhotonGrid(hitPos) : float3(0.0, 0.0, 0.0);
            directHdr += (albedo * (1.0 - metallic) / PI) * photonCaustics;

            if (lightCount > 0u)
            {
                uint clusterBase = lookupClusterLightBase(px, py, width, height, hitPos, camEye, camFwdUnit);
                uint clusterCount = gClusteredLightGrid[clusterBase];
                if (clusterCount < CLUSTER_STRIDE_UINTS)
                {
                    // 3D Clustered Light Grid (`16 × 9 × 24`): evaluate ONLY the lights overlapping this frustum cluster!
                    for (uint ci = 0u; ci < clusterCount; ++ci)
                    {
                        uint li = gClusteredLightGrid[clusterBase + 1u + ci];
                        GpuPunctualLight lt = gLights[li];
                        float3 toLt = lt.posRange.xyz - hitPos;
                        float range = max(0.05, lt.posRange.w);
                        if (dot(toLt, toLt) >= range * range)
                        {
                            continue;
                        }
                        float3 lDir;
                        float lDist;
                        float3 liRad = evaluateLightAttenuation(lt, hitPos, lDir, lDist);
                        if (dot(liRad, float3(1.0, 1.0, 1.0)) > 1e-4)
                        {
                            float3 bsdf = evalDisneyMultiLobeBsdf(
                                nWorld, -rayDir, lDir, albedo, metallic, roughness,
                                clearcoat, clearcoatRough, sheenInt, sheenRough, subsurf, iridescenceInt, filmThickNm
                            );
                            float3 visTr = float3(1.0, 1.0, 1.0);
                            float ltClearance = max(0.03, lt.outerRadiusShadowVol.y);
                            if (lt.outerRadiusShadowVol.z > 0.5 && lDist > ltClearance + 0.04)
                            {
                                if (lt.outerRadiusShadowVol.y >= 0.25)
                                {
                                    RayDesc pShRay;
                                    pShRay.Origin = rayOriginBias;
                                    pShRay.Direction = lDir;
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
                                    visTr = traceShadowTransmittance(rayOriginBias, lDir, lDist - ltClearance, texW, tilePx);
                                }
                            }
                            directHdr += bsdf * liRad * visTr;
                        }
                    }
                }
                else if (lightCount <= 64u)
                {
                    // Deterministic range-culled direct evaluation for up to 64 punctual/spot emitters
                    // (zero stochastic RIS light-selection fireflies or per-pixel shadow speckle!).
                    for (uint li = 0u; li < lightCount; ++li)
                    {
                        GpuPunctualLight lt = gLights[li];
                        float3 toLt = lt.posRange.xyz - hitPos;
                        float range = max(0.05, lt.posRange.w);
                        if (dot(toLt, toLt) >= range * range)
                        {
                            continue;
                        }
                        float3 lDir;
                        float lDist;
                        float3 liRad = evaluateLightAttenuation(lt, hitPos, lDir, lDist);
                        if (dot(liRad, float3(1.0, 1.0, 1.0)) > 1e-4)
                        {
                            float3 bsdf = evalDisneyMultiLobeBsdf(
                                nWorld, -rayDir, lDir, albedo, metallic, roughness,
                                clearcoat, clearcoatRough, sheenInt, sheenRough, subsurf, iridescenceInt, filmThickNm
                            );
                            float3 visTr = float3(1.0, 1.0, 1.0);
                            float ltClearance = max(0.03, lt.outerRadiusShadowVol.y);
                            if (lt.outerRadiusShadowVol.z > 0.5 && lDist > ltClearance + 0.04)
                            {
                                if (lt.outerRadiusShadowVol.y >= 0.25)
                                {
                                    RayDesc pShRay;
                                    pShRay.Origin = rayOriginBias;
                                    pShRay.Direction = lDir;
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
                                    visTr = traceShadowTransmittance(rayOriginBias, lDir, lDist - ltClearance, texW, tilePx);
                                }
                            }
                            directHdr += bsdf * liRad * visTr;
                        }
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
                        if (winLt.outerRadiusShadowVol.z > 0.5 && winDist > 0.04)
                        {
                            visTr = traceShadowTransmittance(rayOriginBias, toWin / winDist, winDist - 0.03, texW, tilePx);
                        }
                        float restirW = (weightSum / float(candCount)) / max(chosenPdf, 1e-5);
                        directHdr += chosenUnshadowed * visTr * min(restirW, 4.0);
                    }
                }
            }

            // Cosine-Weighted GI Sample (spatiotemporal IGN blue-noise stratified) + `65,536`-Slot Cascaded SHARC + ReSTIR GI!
            float2 blueU = ignBlue2d(px, py, frameIdx);
            float u1 = blueU.x;
            float u2 = blueU.y;
            float rDisk = sqrt(u1);
            float phi = 2.0 * PI * u2;
            float3 giLocal = float3(rDisk * cos(phi), rDisk * sin(phi), sqrt(max(0.0, 1.0 - u1)));
            float3 giDir = normalize(tangent * giLocal.x + bitangent * giLocal.y + nWorld * giLocal.z);

            RayDesc giRay;
            giRay.Origin = isFoliage ? (hitPos + giDir * max(0.045, hitDist * 0.0025)) : rayOriginBias;
            giRay.Direction = giDir;
            giRay.TMin = isNearViewmodel ? 0.0015 : 0.02;
            giRay.TMax = 32.0;
            // Hardware `RAY_FLAG_CULL_NON_OPAQUE` lets indirect GI rays pass cleanly through empty
            // bush/tree card borders without black `alpha=0` AO blotches or per-candidate texture stalls!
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
                    * sampleMaterialTex(bMat.tiles.x, bUv, texW, tilePx, 2.5).xyz;
                float3 bnWorld = interpolateWorldNormal(bInst, bPrim, bBary);
                if (dot(bnWorld, -giDir) < 0.0)
                {
                    bnWorld = -bnWorld;
                }
                uint bCell = hashCascadedSharcCell(bouncePos, bnWorld, camEye, 0.0);
                uint bTagKey = (pcgHash(asuint(floor(bouncePos.x * 0.5)) * 73856093u ^ asuint(floor(bouncePos.y * 0.5)) * 19349663u ^ asuint(floor(bouncePos.z * 0.5)) * 83492791u) & 0x7FFu) + 2u;
                float4 cachedBounce = gRadianceCache[bCell];
                if (abs(cachedBounce.w - float(bTagKey)) < 0.25)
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
                        // 4-Candidate Reservoir Importance Sampling (`RIS`) + at most `1` shadow ray at uncached GI bounces!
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
                        evalFastAnalyticSky(
                            normalize(float3(giDir.x, max(0.25, abs(giDir.y)), giDir.z)),
                            toSun,
                            sunColor,
                            skyIntensity,
                            weatherMode,
                            weatherInt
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
                bool hasSkyCube = (uint(round(max(0.0, u.skyParams0.w))) & 1u) != 0u;
                float procBlend = clamp(u.weatherSkyParams0.z, 0.0, 1.0);
                // Smoothly transition from cubemap GI damping to full physical atmospheric GI when procedural sky dominates!
                float effectiveCubeWeight = hasSkyCube ? (1.0 - smoothstep(0.35, 0.65, procBlend)) : 0.0;
                float baseGiScale = lerp(0.88, clamp(skyIntensity * 0.52, 0.20, 0.52), effectiveCubeWeight);
                float boostGiScale = lerp(0.55, 0.28, effectiveCubeWeight);
                float openSkyScale = baseGiScale + max(0.0, hemiBoost) * boostGiScale * hemiUp;
                giSampleIrr = evalPhysicalSky(giDir, toSun, sunSkyColor, skyIntensity, weatherMode, weatherInt, timeSec) * openSkyScale;
            }
            // Soft-shoulder firefly compression on 1-SPP indirect rays (prevents indoor doorway sky rays from injecting 100x speckle spikes!)
            float giRawLuma = dot(giSampleIrr, float3(0.2126, 0.7152, 0.0722));
            if (giRawLuma > 0.85)
            {
                float compLuma = 0.85 + (giRawLuma - 0.85) / (1.0 + (giRawLuma - 0.85) * 0.95);
                giSampleIrr *= compLuma / giRawLuma;
            }
            giSampleIrr = min(giSampleIrr, float3(2.4, 2.4, 2.4));

            // Unbiased equal-weight temporal GI accumulation (zero luma self-weighting lock-in & zero untagged SHARC primary speckle!)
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
                        float4 prevRes = gReservoirIn[uint(prevCoord.y) * width + uint(prevCoord.x)];
                        float prevM = min(prevRes.w, 20.0);
                        if (prevM > 0.5)
                        {
                            float prevLuma = dot(prevRes.xyz, float3(0.2126, 0.7152, 0.0722));
                            float maxSpike = max(prevLuma * 3.5 + 0.18, 0.35);
                            float currLuma = dot(giSampleIrr, float3(0.2126, 0.7152, 0.0722));
                            float3 clampedSample = (currLuma > maxSpike) ? (giSampleIrr * (maxSpike / currLuma)) : giSampleIrr;
                            nextM = min(prevM + 1.0, 20.0);
                            resolvedGiIrr = lerp(prevRes.xyz, clampedSample, 1.0 / nextM);
                        }
                    }
                }
            }
            nextReservoir = float4(resolvedGiIrr, nextM);
            float3 indirectDiffuse = albedo * (1.0 - metallic) * resolvedGiIrr;

            if (((px + frameIdx) & 3u) == 0u && ((py + (frameIdx >> 2u)) & 3u) == 0u)
            {
                uint primaryCell = hashCascadedSharcCell(hitPos, nGeom, camEye, 0.0);
                uint pTagKey = (pcgHash(asuint(floor(hitPos.x * 0.5)) * 73856093u ^ asuint(floor(hitPos.y * 0.5)) * 19349663u ^ asuint(floor(hitPos.z * 0.5)) * 83492791u) & 0x7FFu) + 2u;
                float4 prevCache = gRadianceCache[primaryCell];
                float3 surfaceExitant = min(directHdr + mat.emissiveMetallic.xyz + indirectDiffuse * 0.5, float3(4.0, 4.0, 4.0));
                float3 nextCache = (abs(prevCache.w - float(pTagKey)) < 0.25) ? lerp(prevCache.xyz, surfaceExitant, 0.22) : surfaceExitant;
                gRadianceCache[primaryCell] = float4(nextCache, float(pTagKey));
            }

            // Multi-Bounce Reflections + `ReBLUR` Virtual-Point Specular Reprojection (`Zhdan, RT Gems II Ch. 49`)!
            // Restricted to genuinely glossy/metallic/coated surfaces (`effSpecRough < 0.28 || metallic > 0.28`)
            // so matte concrete/wood/plaster never wastes millions of rays or injects 1-SPP reflection speckle!
            float3 indirectSpec = float3(0.0, 0.0, 0.0);
            if ((flags & 4u) != 0u && effSpecRough < 0.24)
            {
                float2 specBlue = ignBlue2d(px + 37u, py + 53u, frameIdx);
                float2 rJit = (effSpecRough > 0.055)
                    ? (specBlue - float2(0.5, 0.5)) * (effSpecRough * effSpecRough * 0.45)
                    : float2(0.0, 0.0);
                float3 hRefl = normalize(nWorld + tangent * rJit.x + bitangent * rJit.y);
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
                                    mirrorAccum += mirrorThroughput * evalPhysicalSky(nextDir, toSun, sunColor, skyIntensity, weatherMode, weatherInt, timeSec);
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
                        reflLi = evalPhysicalSky(reflDir, toSun, sunColor, skyIntensity, weatherMode, weatherInt, timeSec);
                    }

                    // Curvature-Aware `ReBLUR` Virtual-Point Reprojection (`Zhdan, RT Gems II Ch. 49`):
                    // Planar mirrors (`triNormalSpread < 1e-3`) track `hitDist + specHitDist` for zero-ghosting
                    // mirror motion, while curved spheres clamp virtual depth by spherical-mirror curvature
                    // `1 / (1 / d_s + k)` so reflections NEVER swim or ripple across sphere tops when moving!
                    if (metallic > 0.78 && effSpecRough < 0.16 && triNormalSpread < 1e-3)
                    {
                        float virtualFactor = (1.0 - effSpecRough / 0.16) * (metallic - 0.78) / 0.22;
                        float3 virtualPos = camEye + rayDir * (hitDist + min(specHitDist, 32.0));
                        reprojectionWorldPos = lerp(prevSurfaceWorldPos, virtualPos, clamp(virtualFactor, 0.0, 0.92));
                    }

                    float ndv = max(0.0, dot(nWorld, -rayDir));
                    float3 f0 = lerp(float3(0.04, 0.04, 0.04), albedo, metallic);
                    float3 fEnv = (f0 + (max(float3(1.0 - effSpecRough, 1.0 - effSpecRough, 1.0 - effSpecRough), f0) - f0) * pow(1.0 - ndv, 5.0))
                        * evalThinFilmIridescence(ndv, iridescenceInt, filmThickNm);
                    float coatBoost = clearcoat * (0.04 + 0.96 * pow(1.0 - ndv, 5.0));
                    indirectSpec = reflLi * (fEnv * (1.0 - effSpecRough * 0.62) + float3(coatBoost, coatBoost, coatBoost));
                }
            }

            primaryWallIncident = (directHdr + indirectDiffuse) / max(surfaceAlbedo, float3(0.06, 0.06, 0.06));
            finalRadiance = directHdr + indirectDiffuse + indirectSpec + mat.emissiveMetallic.xyz + evalAcousticWavefrontGlow(hitPos);

            if ((mat.tiles.w & 1u) != 0u)
            {
                float rim = pow(1.0 - max(0.0, dot(nWorld, -rayDir)), 2.2);
                finalRadiance += float3(2.1, 1.45, 0.25) * (0.25 + rim);
            }
        }
    }
    else
    {
        finalRadiance = evalPhysicalSky(rayDir, toSun, sunSkyColor, skyIntensity, weatherMode, weatherInt, timeSec);
    }

    // Ray-Marched Volumetric Height Fog, Spotlight Beams & Crepuscular Caustic God-Rays (`REN-M08`).
    float fogTransmittance = 1.0;
    float aerialFogAmount = 0.0;
    float fogEndM = u.colorGradeParams.x;
    float fogDensity = u.sunColorFogDensity.w;
    if (weatherMode >= 2u && fogEndM <= 0.0)
    {
        fogDensity = max(fogDensity, 0.012 * weatherInt);
    }
    if (fogDensity > 1e-5)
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

    // Full-Range `fogStart .. fogEnd` Atmospheric Distance Aerial Perspective (`0 .. 450 m`):
    // Keeps foreground (`0 .. fogStart`) 100% razor-sharp while progressively separating
    // midground & distant depth planes into weather fog + horizon sky!
    if (fogEndM > 0.0 && hitMask > 0.5)
    {
        float fogStartM = max(0.0, u.fogColorStart.w);
        float span = max(fogEndM - fogStartM, 1.0);
        float tFog = clamp((hitDist - fogStartM) / span, 0.0, 1.0);
        float fogAmount = clamp(1.0 - exp(-2.5 * tFog * (0.45 + 0.55 * tFog)), 0.0, 0.97);
        aerialFogAmount = fogAmount;
        float3 horizonDir = normalize(float3(rayDir.x, max(0.03, rayDir.y * 0.25 + 0.04), rayDir.z));
        float3 skyHorizon = evalFastAnalyticSky(horizonDir, toSun, sunSkyColor, skyIntensity, weatherMode, weatherInt);
        float horizSkyBlend = lerp(0.28, 0.62, max(clamp(u.weatherSkyParams0.z, 0.0, 1.0), clamp(u.emissionParams.y, 0.0, 1.0)));
        float3 baseFogCol = (u.fogColorStart.x >= 0.0)
            ? lerp(u.fogColorStart.xyz, skyHorizon, horizSkyBlend)
            : skyHorizon;
        float sunForward = pow(max(0.0, dot(rayDir, toSun)), 6.0) * 0.14 * sunScale * (1.0 - float(weatherMode >= 2u) * 0.75);
        finalRadiance = lerp(finalRadiance, baseFogCol + sunColor * sunForward, fogAmount);
    }

    float3 weatherVfxRgb = float3(0.0, 0.0, 0.0);
    if ((weatherMode == 3u || weatherMode == 4u || weatherMode == 5u) && weatherInt > 0.01 && hitDist > 0.40)
    {
        float3 overheadSky = evalPhysicalSky(
            normalize(float3(rayDir.x * 0.25, 0.68, rayDir.z * 0.25)),
            toSun, sunSkyColor, skyIntensity, weatherMode, weatherInt, timeSec
        );
        float3 weatherLightTint = max(float3(0.38, 0.44, 0.52) * max(skyIntensity * 1.9, 0.32), overheadSky * 0.90)
            + sunColor * (sunScale * (0.18 + 0.28 * pow(max(0.0, dot(rayDir, toSun)), 4.0)));
        weatherVfxRgb = evalWeatherParticles(
            camEye, rayDir, hitDist, fovTan, float(height), timeSec, weatherMode, weatherInt, lightCount, weatherLightTint
        );
        finalRadiance += weatherVfxRgb;
    }

    // Multi-Layer Depth-Sorted Volumetric Particle, Tracer & Soft Decal Ray-Through Pass (`vis_mask = 0x04u`)!
    // Visits overlapping flame tongues, muzzle flashes, sparks, smoke clouds, anomalies, bullet tracers,
    // and soft Multiply/Alpha surface decals (`pMode == 4` / `5`) along `[0.004 .. hitDist + 0.018]`
    // in a single hardware `RayQuery` traversal without perturbing G-buffer normals or motion vectors!
    float particleTransmittance = 1.0;
    float3 particleAccumRgb = float3(0.0, 0.0, 0.0);
    bool hasForegroundVfx = false;
    bool hasParticleCasters = (uint(round(max(0.0, u.skyParams0.w))) & 8u) != 0u;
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
                    // `particles\add`: pure additive glow (`tex.rgb * vert.rgb`), black corners = 0!
                    layerAdd = pTex.xyz * vertCol.xyz * pMat.baseColor.xyz * (pScale * (1.0 - pfAmt));
                    hasLayer = dot(layerAdd, float3(1.0, 1.0, 1.0)) > 5e-4;
                }
                else if (pMode == 3u)
                {
                    // `particles\alpha_add`: additive glow weighted by `tex.a * vert.a`!
                    float w = clamp(pTex.w * vertCol.w * pMat.baseColor.w, 0.0, 1.0);
                    layerAdd = pTex.xyz * vertCol.xyz * pMat.baseColor.xyz * (w * pScale * (1.0 - pfAmt));
                    hasLayer = dot(layerAdd, float3(1.0, 1.0, 1.0)) > 5e-4;
                }
                else if (pMode == 4u || pMode == 5u)
                {
                    float3 nLoc = pv0.normal * pb0 + pv1.normal * pBary.x + pv2.normal * pBary.y;
                    float3 decalN = normalize(float3(
                        dot(pMeta.normalRow0.xyz, nLoc),
                        dot(pMeta.normalRow1.xyz, nLoc),
                        dot(pMeta.normalRow2.xyz, nLoc)
                    ));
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
                            // Multiply surface decal (`Blend::Multiply` / scorch / grime wallmarks):
                            // modulates the already-lit & fogged wall behind it without double-lighting!
                            float effCov = coverage * (1.0 - pfAmt);
                            float3 mulRgb = clamp(pTex.xyz * vertCol.xyz * pMat.baseColor.xyz, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));
                            layerTrans = lerp(float3(1.0, 1.0, 1.0), mulRgb, effCov);
                            hasLayer = effCov > 0.004;
                        }
                        else
                        {
                            // Lit Alpha surface decal (`Blend::Alpha` bullet holes, wet blood splatters, soft alpha):
                            float3 decalBase = pTex.xyz * vertCol.xyz * pMat.baseColor.xyz;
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
                                // Wet specular glint on glossy decals (fresh blood splatters)!
                                float3 hVec = normalize(toSun - rayDir);
                                float specGlint = pow(max(0.0, dot(decalN, hVec)), 28.0) * (1.0 - pMat.roughUvCutoffCoat.x * 2.0);
                                decalLit += incidentLight * (0.28 * max(0.0, specGlint));
                            }
                            if (pfAmt > 0.001)
                            {
                                float3 pHoriz = evalFastAnalyticSky(normalize(float3(rayDir.x, max(0.03, rayDir.y * 0.25 + 0.04), rayDir.z)), toSun, sunColor, skyIntensity, weatherMode, weatherInt);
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
                    // `particles\blend`: premultiplied alpha smoke/dust/mist lit by local ambient & nearby lamps!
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
                        layerAdd = pTex.xyz * vertCol.xyz * pMat.baseColor.xyz * smokeLight * (a * pScale);
                        if (pfAmt > 0.001)
                        {
                            float3 pHoriz = evalFastAnalyticSky(normalize(float3(rayDir.x, max(0.03, rayDir.y * 0.25 + 0.04), rayDir.z)), toSun, sunColor, skyIntensity, weatherMode, weatherInt);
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

    // SVGF Albedo Demodulation (`Schied et al. HPG 2017`): store demodulated irradiance in `gGbufferOut`
    // and pack `9+10+9` perceptual `sqrt(demodFactor)` in `worldPosAndHit.w` so temporal accumulation
    // and `9×9` + `5×5` À-Trous spatial denoising never blur 1K/2K primary-hit surface textures!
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

// ============================================================================
// Pass 1.5 & Pass 2 Shared Descriptor Set (`post_bindings` 0..=6)
// ============================================================================

[[vk::binding(0, 0)]]
StructuredBuffer<GpuFrameUniforms> gPostUniforms;

[[vk::binding(1, 0)]]
StructuredBuffer<GpuGbufferSample> gGbufferIn;

[[vk::binding(2, 0)]]
StructuredBuffer<float4> gHistoryIn;

[[vk::binding(3, 0)]]
RWStructuredBuffer<float4> gHistoryOut;

[[vk::binding(4, 0)]]
RWStructuredBuffer<float4> gExposureState;

[[vk::binding(5, 0)]]
RWStructuredBuffer<uint> gFinalRgbaOut;

[[vk::binding(6, 0)]]
RWStructuredBuffer<uint> gLumHistogram;

[[vk::binding(7, 0)]]
RWStructuredBuffer<float4> gAtrousBuffer;

static const float HIST_MIN_LOG_LUMA = -10.5;
static const float HIST_RANGE_LOG_LUMA = 22.5;

groupshared uint sLocalHist[256];

[shader("compute")]
[numthreads(16, 16, 1)]
void csBuildLuminanceHistogram(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint groupIndex : SV_GroupIndex
)
{
    sLocalHist[groupIndex] = 0u;
    GroupMemoryBarrierWithGroupSync();

    GpuFrameUniforms u = gPostUniforms[0];
    uint sx = dispatchThreadId.x * 2u;
    uint sy = dispatchThreadId.y * 2u;
    if (sx < u.countsAndFlags.x && sy < u.countsAndFlags.y)
    {
        GpuGbufferSample gs = gGbufferIn[sy * u.countsAndFlags.x + sx];
        float3 rad = gs.radianceAndDepth.xyz * unpackGbufferDemodFactor(gs.worldPosAndHit.w);
        float luma = dot(rad, float3(0.2126, 0.7152, 0.0722));
        uint bin = 0u;
        if (luma > 1e-5)
        {
            float normLog = clamp((log2(luma) - HIST_MIN_LOG_LUMA) / HIST_RANGE_LOG_LUMA, 0.0, 1.0);
            bin = min(255u, uint(round(normLog * 254.0)) + 1u);
        }
        // Center-weighted camera metering (Unreal-style viewport focus weighting):
        float2 uvC = (float2(float(sx), float(sy)) / max(float2(float(u.countsAndFlags.x), float(u.countsAndFlags.y)), float2(1.0, 1.0))) * 2.0 - float2(1.0, 1.0);
        float r2 = dot(uvC, uvC);
        uint meterWeight = (r2 < 0.22) ? 3u : ((r2 < 0.60) ? 2u : 1u);
        InterlockedAdd(sLocalHist[bin], meterWeight);
    }
    GroupMemoryBarrierWithGroupSync();

    uint count = sLocalHist[groupIndex];
    if (count > 0u)
    {
        InterlockedAdd(gLumHistogram[groupIndex], count);
    }
}

groupshared uint sHistCounts[256];

[shader("compute")]
[numthreads(256, 1, 1)]
void csResolveLuminanceHistogram(uint groupIndex : SV_GroupIndex)
{
    uint c = gLumHistogram[groupIndex];
    sHistCounts[groupIndex] = c;
    gLumHistogram[groupIndex] = 0u;
    GroupMemoryBarrierWithGroupSync();

    if (groupIndex == 0u)
    {
        GpuFrameUniforms u = gPostUniforms[0];
        uint frameIdx = (u.countsAndFlags.z >> 16u) & 0xFFFFu;
        uint flags = u.countsAndFlags.w & 0xFFFFu;

        uint totalSamples = 0u;
        for (uint b = 0u; b < 256u; ++b)
        {
            totalSamples += sHistCounts[b];
        }

        // Trim darkest 10% shadow outliers and brightest 4% specular glints for rock-steady camera metering!
        float loCut = float(totalSamples) * 0.10;
        float hiCut = float(totalSamples) * 0.96;
        float running = 0.0;
        float weightedLogSum = 0.0;
        float weightAccum = 0.0;

        for (uint b = 0u; b < 256u; ++b)
        {
            float bc = float(sHistCounts[b]);
            float nextRun = running + bc;
            float validLo = max(running, loCut);
            float validHi = min(nextRun, hiCut);
            if (validHi > validLo)
            {
                float w = validHi - validLo;
                float binLog = (b == 0u)
                    ? HIST_MIN_LOG_LUMA
                    : (HIST_MIN_LOG_LUMA + (float(b - 1u) / 254.0) * HIST_RANGE_LOG_LUMA);
                weightedLogSum += binLog * w;
                weightAccum += w;
            }
            running = nextRun;
        }

        float avgLog = (weightAccum > 0.5) ? (weightedLogSum / weightAccum) : -1.35;
        float baseEv = u.cameraRightExposure.w;
        float deltaLog = avgLog - (-1.35);
        // Progressive Unreal-style partial eye adaptation (`slope = 0.55` in dark rooms):
        // stepping indoors smoothly boosts camera sensitivity up to ~4.5x over ~0.9 s so dim
        // interiors are readable without ever normalizing dark buildings to daylight brightness!
        float adaptSlope = (deltaLog >= 0.0) ? 0.82 : 0.42;
        float rawEv = baseEv + deltaLog * adaptSlope;
        float targetEv = clamp(rawEv, baseEv - 1.55, baseEv + 1.25);
        float4 expState = gExposureState[0];
        float curTime = u.cameraUpTime.w;
        float dt = (expState.z > 0.5 && curTime > expState.y)
            ? clamp(curTime - expState.y, 1.0e-4, 0.10)
            : (1.0 / 60.0);
        float prevEv = (expState.z > 0.5 && (flags & 1u) == 0u) ? expState.x : targetEv;
        float speed = (targetEv >= prevEv) ? 3.5 : 1.65;
        float alphaExp = 1.0 - exp(-speed * dt);
        float nextEv = prevEv + (targetEv - prevEv) * alphaExp;
        gExposureState[0] = float4(nextEv, curTime, 1.0, targetEv);
    }
}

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
        float3 num = x * (x + 0.0245786) - 0.000090537;
        float3 den = x * (0.983729 * x + 0.432951) + 0.238081;
        return clamp(num / max(den, float3(1e-6, 1e-6, 1e-6)), 0.0, 1.0);
    }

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
        agx = pow(agx, float3(1.22, 1.22, 1.22));
        float luma = dot(agx, float3(0.2126, 0.7152, 0.0722));
        agx = clamp(float3(luma, luma, luma) + (agx - float3(luma, luma, luma)) * 1.25, 0.0, 1.0);
    }
    return agx;
}

float4 sampleHistoryBilinear(float2 prevPx, uint width, uint height, float centerDepth, bool centerIsDemod, out bool outValid)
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

    float w00 = (1.0 - fx) * (1.0 - fy);
    float w10 = fx * (1.0 - fy);
    float w01 = (1.0 - fx) * fy;
    float w11 = fx * fy;
    float depthTol = max(0.16 * centerDepth, min(0.40, centerDepth * 0.28 + 0.015));

    float d00 = abs(s00.w);
    float d10 = abs(s10.w);
    float d01 = abs(s01.w);
    float d11 = abs(s11.w);

    if (d00 <= 0.001 || (s00.w > 0.0) != centerIsDemod || abs(d00 - centerDepth) > depthTol) { w00 = 0.0; }
    if (d10 <= 0.001 || (s10.w > 0.0) != centerIsDemod || abs(d10 - centerDepth) > depthTol) { w10 = 0.0; }
    if (d01 <= 0.001 || (s01.w > 0.0) != centerIsDemod || abs(d01 - centerDepth) > depthTol) { w01 = 0.0; }
    if (d11 <= 0.001 || (s11.w > 0.0) != centerIsDemod || abs(d11 - centerDepth) > depthTol) { w11 = 0.0; }

    float wSum = w00 + w10 + w01 + w11;
    if (wSum <= 1e-4)
    {
        outValid = false;
        return float4(0.0, 0.0, 0.0, 0.0);
    }
    float invW = 1.0 / wSum;
    outValid = true;
    float3 bilRgb = (s00.xyz * w00 + s10.xyz * w10 + s01.xyz * w01 + s11.xyz * w11) * invW;
    float bilDepth = (d00 * w00 + d10 * w10 + d01 * w01 + d11 * w11) * invW;
    return float4(bilRgb, bilDepth);
}

float b3SplineWeight(int offset)
{
    int a = abs(offset);
    if (a == 0)
    {
        return 0.375;   // 6 / 16
    }
    if (a == 1)
    {
        return 0.25;    // 4 / 16
    }
    return 0.0625;      // 1 / 16
}

// ============================================================================
// Pass 2A: `[numthreads(8, 8, 1)]` `16×16` LDS Temporal-First Accumulation
//          (`gHistoryOut`) + Stride-2 (`9×9`) Variance-Guided À-Trous Wavelet!
// ============================================================================
groupshared float4 sAtrousRadDepth[256];
groupshared float4 sAtrousNormRough[256];
groupshared float4 sAtrousWorldHit[256];
groupshared float4 sTempRadStd[256];

[shader("compute")]
[numthreads(8, 8, 1)]
void csSvgfAtrousWavelet(
    uint3 groupId : SV_GroupID,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint groupIndex : SV_GroupIndex
)
{
    GpuFrameUniforms u = gPostUniforms[0];
    uint width = u.countsAndFlags.x;
    uint height = u.countsAndFlags.y;
    uint flags = u.countsAndFlags.w & 0xFFFFu;
    int baseX = int(groupId.x * 8u) - 4;
    int baseY = int(groupId.y * 8u) - 4;

    // Step 1: Cooperatively preload `16×16 = 256` raw G-buffer samples (`4` per thread) into LDS!
    for (uint loadIdx = groupIndex; loadIdx < 256u; loadIdx += 64u)
    {
        int lx = int(loadIdx & 15u);
        int ly = int(loadIdx >> 4u);
        int gx = clamp(baseX + lx, 0, int(width) - 1);
        int gy = clamp(baseY + ly, 0, int(height) - 1);
        GpuGbufferSample s = gGbufferIn[uint(gy) * width + uint(gx)];
        sAtrousRadDepth[loadIdx] = s.radianceAndDepth;
        sAtrousNormRough[loadIdx] = s.normalAndRoughness;
        sAtrousWorldHit[loadIdx] = s.worldPosAndHit;
    }
    GroupMemoryBarrierWithGroupSync();

    // Step 2: Temporal-First Reprojection + `3×3` YCoCg Variance Clamping across all `16×16` tile samples!
    // Writes crisp UNBLURRED temporal radiance to `gHistoryOut` (eliminating recursive spatial blur feedback!).
    for (uint loadIdx = groupIndex; loadIdx < 256u; loadIdx += 64u)
    {
        int lx = int(loadIdx & 15u);
        int ly = int(loadIdx >> 4u);
        int gx = baseX + lx;
        int gy = baseY + ly;
        int clampedGx = clamp(gx, 0, int(width) - 1);
        int clampedGy = clamp(gy, 0, int(height) - 1);

        float3 rawRad = sAtrousRadDepth[loadIdx].xyz;
        float4 worldHit = sAtrousWorldHit[loadIdx];
        bool sampleIsDemod = isGbufferDemod(worldHit.w);

        float3 m1Ycc = float3(0.0, 0.0, 0.0);
        float3 m2Ycc = float3(0.0, 0.0, 0.0);
        float mCnt = 0.0;
        [unroll]
        for (int wy = -1; wy <= 1; ++wy)
        {
            int sy = clamp(ly + wy, 0, 15);
            [unroll]
            for (int wx = -1; wx <= 1; ++wx)
            {
                int sx = clamp(lx + wx, 0, 15);
                uint sIdx = uint(sy * 16 + sx);
                if (isGbufferDemod(sAtrousWorldHit[sIdx].w) == sampleIsDemod)
                {
                    float3 nYcc = rgbToYCoCgPost(sAtrousRadDepth[sIdx].xyz);
                    m1Ycc += nYcc;
                    m2Ycc += nYcc * nYcc;
                    mCnt += 1.0;
                }
            }
        }
        float invMCnt = 1.0 / max(mCnt, 1.0);
        float3 mu = m1Ycc * invMCnt;
        float3 var = max(float3(0.0, 0.0, 0.0), m2Ycc * invMCnt - mu * mu);
        float lumaStd = sqrt(max(1e-6, var.x));

        float3 tempHdr = rawRad;
        float reprojDepth = length(worldHit.xyz - u.cameraEyeFov.xyz);
        if ((flags & 1u) == 0u)
        {
            float4 prevClip = mul(u.prevViewProj, float4(worldHit.xyz, 1.0));
            if (prevClip.w > 1e-4)
            {
                float2 prevNdc = prevClip.xy / prevClip.w;
                float2 prevUv = float2(prevNdc.x * 0.5 + 0.5, 0.5 - prevNdc.y * 0.5);
                float2 prevPx = prevUv * float2(float(width), float(height)) - float2(0.5, 0.5);
                float2 motionPx = float2(float(clampedGx), float(clampedGy)) - prevPx;

                bool histValid = false;
                float4 prevSample = sampleHistoryBilinear(prevPx, width, height, reprojDepth, sampleIsDemod, histValid);
                if (histValid)
                {
                    float motionLen = length(motionPx);
                    float gamma = lerp(1.45, 0.85, clamp(motionLen * 0.15, 0.0, 1.0));
                    float3 sigma = sqrt(var) * gamma + float3(0.015, 0.015, 0.015);
                    float3 clampedPrev = ycocgToRgbPost(clamp(rgbToYCoCgPost(prevSample.xyz), mu - sigma, mu + sigma));
                    float blendAlpha = lerp(0.11, 0.34, clamp(motionLen * 0.1, 0.0, 1.0));
                    if (hasGbufferVfx(worldHit.w))
                    {
                        blendAlpha = max(blendAlpha, 0.75);
                    }
                    tempHdr = lerp(clampedPrev, rawRad, blendAlpha);
                    lumaStd *= lerp(0.45, 0.90, blendAlpha);
                }
            }
        }

        sTempRadStd[loadIdx] = float4(tempHdr, lumaStd);
        if (lx >= 4 && lx < 12 && ly >= 4 && ly < 12 && gx >= 0 && gy >= 0 && uint(gx) < width && uint(gy) < height)
        {
            float signedDepth = sampleIsDemod ? reprojDepth : -reprojDepth;
            gHistoryOut[uint(gy) * width + uint(gx)] = float4(tempHdr, signedDepth);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // Step 3: Stride-2 (`step = 2`, `9×9` span) Variance-Guided B3-Spline À-Trous Wavelet!
    uint px = dispatchThreadId.x;
    uint py = dispatchThreadId.y;
    if (px >= width || py >= height)
    {
        return;
    }
    uint idx = py * width + px;
    int cx = int(groupThreadId.x) + 4;
    int cy = int(groupThreadId.y) + 4;
    uint cLds = uint(cy * 16 + cx);

    float4 centerTS = sTempRadStd[cLds];
    float centerDepth = sAtrousRadDepth[cLds].w;
    float4 centerNR = sAtrousNormRough[cLds];
    bool hit = isGbufferHit(sAtrousWorldHit[cLds].w);
    bool centerVfx = hasGbufferVfx(sAtrousWorldHit[cLds].w);
    bool centerIsDemod = isGbufferDemod(sAtrousWorldHit[cLds].w);

    float3 centerRad = centerTS.xyz;
    float centerStd = centerTS.w;
    float3 centerNorm = centerNR.xyz;
    float centerRough = centerNR.w;
    float centerLuma = dot(centerRad, float3(0.2126, 0.7152, 0.0722));
    float sharpMirrorSuppress = smoothstep(0.032, 0.095, centerRough) * (centerVfx ? 0.10 : 1.0);
    // Tighter luminance edge-stopping (`phiL`) preserves crisp ray-traced grass-blade and dappled
    // foliage shadows on rough terrain while still smoothing low-variance indirect GI!
    float phiL = lerp(0.85, 2.25, centerRough) * max(centerStd, 0.025) + lerp(0.015, 0.055, centerRough);

    float sumW = 0.0;
    float sumVar = 0.0;
    float3 sumHdr = float3(0.0, 0.0, 0.0);

    for (int ky = -2; ky <= 2; ++ky)
    {
        float wy = b3SplineWeight(ky);
        int sy = cy + ky * 2;
        for (int kx = -2; kx <= 2; ++kx)
        {
            float wx = b3SplineWeight(kx);
            int sx = cx + kx * 2;
            uint qLds = uint(sy * 16 + sx);
            if (isGbufferDemod(sAtrousWorldHit[qLds].w) != centerIsDemod)
            {
                continue;
            }
            float4 qTS = sTempRadStd[qLds];
            float qDepth = sAtrousRadDepth[qLds].w;
            float3 qNorm = sAtrousNormRough[qLds].xyz;
            float qLuma = dot(qTS.xyz, float3(0.2126, 0.7152, 0.0722));

            float kSpatial = (kx == 0 && ky == 0) ? (wx * wy) : (wx * wy * sharpMirrorSuppress);
            float wN = hit ? pow(max(0.0, dot(centerNorm, qNorm)), 32.0) : 1.0;
            float wZ = exp(-abs(centerDepth - qDepth) / max(0.06 * centerDepth, min(0.04, centerDepth * 0.12 + 0.004)));
            float wL = exp(-abs(centerLuma - qLuma) / phiL);
            float w = kSpatial * wN * wZ * wL;

            sumW += w;
            sumHdr += qTS.xyz * w;
            sumVar += (w * w) * (qTS.w * qTS.w);
        }
    }

    float invW = 1.0 / max(sumW, 1e-5);
    float3 atrousHdr = sumHdr * invW;
    float filteredStd = sqrt(max(0.0, sumVar * invW * invW));
    gAtrousBuffer[idx] = float4(atrousHdr, filteredStd);
}

// `12×12` `groupshared` LDS tile preload (`8×8` threads + `2`-pixel halo on all 4 sides = `144` samples!)
groupshared float4 sTileRadDepth[144];
groupshared float4 sTileNormRough[144];
groupshared float4 sTileDemod[144];

float3 fetchModulatedPostRad(uint pIdx, bool atrousActive)
{
    GpuGbufferSample gs = gGbufferIn[pIdx];
    float3 irr = atrousActive ? gAtrousBuffer[pIdx].xyz : gs.radianceAndDepth.xyz;
    return irr * unpackGbufferDemodFactor(gs.worldPosAndHit.w);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csSvgfTemporalAndCinematicPost(
    uint3 groupId : SV_GroupID,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint groupIndex : SV_GroupIndex
)
{
    GpuFrameUniforms u = gPostUniforms[0];
    uint width = u.countsAndFlags.x;
    uint height = u.countsAndFlags.y;
    bool atrousActive = (u.countsAndFlags.w & 0x80000000u) != 0u;
    int baseX = int(groupId.x * 8u) - 2;
    int baseY = int(groupId.y * 8u) - 2;

    // Cooperatively preload all `12×12 = 144` texels (`gAtrousBuffer` when multi-pass active, else `gGbufferIn`) into LDS!
    for (uint loadIdx = groupIndex; loadIdx < 144u; loadIdx += 64u)
    {
        int lx = int(loadIdx % 12u);
        int ly = int(loadIdx / 12u);
        int gx = clamp(baseX + lx, 0, int(width) - 1);
        int gy = clamp(baseY + ly, 0, int(height) - 1);
        uint gIdx = uint(gy) * width + uint(gx);
        GpuGbufferSample s = gGbufferIn[gIdx];
        float3 srcRad = atrousActive ? gAtrousBuffer[gIdx].xyz : s.radianceAndDepth.xyz;
        sTileRadDepth[loadIdx] = float4(srcRad, s.radianceAndDepth.w);
        sTileNormRough[loadIdx] = s.normalAndRoughness;
        sTileDemod[loadIdx] = float4(
            unpackGbufferDemodFactor(s.worldPosAndHit.w),
            isGbufferDemod(s.worldPosAndHit.w) ? 1.0 : 0.0
        );
    }
    GroupMemoryBarrierWithGroupSync();

    uint px = dispatchThreadId.x;
    uint py = dispatchThreadId.y;
    if (px >= width || py >= height)
    {
        return;
    }
    uint idx = py * width + px;
    uint frameIdx = (u.countsAndFlags.z >> 16u) & 0xFFFFu;
    uint flags = u.countsAndFlags.w & 0xFFFFu;

    int cx = int(groupThreadId.x) + 2;
    int cy = int(groupThreadId.y) + 2;
    uint cLds = uint(cy * 12 + cx);

    float4 centerRD = sTileRadDepth[cLds];
    float4 centerNR = sTileNormRough[cLds];
    float3 centerDemod = sTileDemod[cLds].xyz;
    bool centerIsDemod = (sTileDemod[cLds].w > 0.5);
    GpuGbufferSample centerFull = gGbufferIn[idx];
    bool centerHit = isGbufferHit(centerFull.worldPosAndHit.w);

    float3 centerRad = centerRD.xyz;
    float centerDepth = centerRD.w;
    float3 centerNorm = centerNR.xyz;
    float centerRough = centerNR.w;
    float centerLuma = dot(centerRad, float3(0.2126, 0.7152, 0.0722));
    float centerStd = atrousActive ? gAtrousBuffer[idx].w : 0.25;
    float phiL = atrousActive
        ? (lerp(0.75, 1.75, centerRough) * max(centerStd, 0.018) + 0.015)
        : lerp(1.1, 2.8, centerRough);

    float sumW = 0.0;
    float3 sumHdr = float3(0.0, 0.0, 0.0);
    float3 m1Ycc = float3(0.0, 0.0, 0.0);
    float3 m2Ycc = float3(0.0, 0.0, 0.0);
    float mCnt = 0.0;
    float3 bloomAccum = float3(0.0, 0.0, 0.0);
    float3 dofAccum = float3(0.0, 0.0, 0.0);
    float dofWeightSum = 0.0;

    // 4-Sector Kuwahara Painterly accumulators (evaluated free from `sTileRadDepth * sTileDemod` LDS!)
    float3 kuwMean[4] = { float3(0, 0, 0), float3(0, 0, 0), float3(0, 0, 0), float3(0, 0, 0) };
    float3 kuwSq[4] = { float3(0, 0, 0), float3(0, 0, 0), float3(0, 0, 0), float3(0, 0, 0) };
    float kuwCnt[4] = { 0.0, 0.0, 0.0, 0.0 };

    float focusDist = max(0.1, u.postParams1.x);
    float cocScale = max(0.0, u.postParams1.y);
    float centerCoc = clamp(abs(centerDepth - focusDist) / focusDist * cocScale, 0.0, 4.0);
    bool postVfx = hasGbufferVfx(centerFull.worldPosAndHit.w);
    float sharpMirrorSuppress = smoothstep(0.032, 0.095, centerRough) * (postVfx ? 0.12 : 1.0);

    for (int dy = -2; dy <= 2; ++dy)
    {
        float wy = b3SplineWeight(dy);
        for (int dx = -2; dx <= 2; ++dx)
        {
            float wx = b3SplineWeight(dx);
            uint qLds = uint((cy + dy) * 12 + (cx + dx));
            float4 qRD = sTileRadDepth[qLds];
            float4 qNR = sTileNormRough[qLds];
            float4 qDemodPack = sTileDemod[qLds];
            bool qIsDemod = (qDemodPack.w > 0.5);
            float3 qIrr = qRD.xyz;
            float3 qFullRad = qIrr * qDemodPack.xyz;
            float qDepth = qRD.w;

            if (!atrousActive && qIsDemod == centerIsDemod && abs(dx) <= 1 && abs(dy) <= 1)
            {
                float3 qYcc = rgbToYCoCgPost(qIrr);
                m1Ycc += qYcc;
                m2Ycc += qYcc * qYcc;
                mCnt += 1.0;
            }

            // Accumulate overlapping `3×3` Kuwahara painterly quadrants on modulated HDR!
            if (dx <= 0 && dy <= 0) { kuwMean[0] += qFullRad; kuwSq[0] += qFullRad * qFullRad; kuwCnt[0] += 1.0; }
            if (dx >= 0 && dy <= 0) { kuwMean[1] += qFullRad; kuwSq[1] += qFullRad * qFullRad; kuwCnt[1] += 1.0; }
            if (dx <= 0 && dy >= 0) { kuwMean[2] += qFullRad; kuwSq[2] += qFullRad * qFullRad; kuwCnt[2] += 1.0; }
            if (dx >= 0 && dy >= 0) { kuwMean[3] += qFullRad; kuwSq[3] += qFullRad * qFullRad; kuwCnt[3] += 1.0; }

            // Karis-weighted soft-knee bloom core (prevents single-pixel specular firefly spikes!)
            float qFullLuma = dot(qFullRad, float3(0.2126, 0.7152, 0.0722));
            if (qFullLuma > 1.05)
            {
                float karisW = ((qFullLuma - 1.05) / qFullLuma) / (1.0 + qFullLuma * 0.14);
                bloomAccum += qFullRad * karisW;
            }

            float dist2 = float(dx * dx + dy * dy);
            if (centerCoc > 0.05 && dist2 <= centerCoc * centerCoc + 0.5)
            {
                dofAccum += qFullRad;
                dofWeightSum += 1.0;
            }

            if (qIsDemod == centerIsDemod)
            {
                float qIrrLuma = dot(qIrr, float3(0.2126, 0.7152, 0.0722));
                float kSpatial = (dx == 0 && dy == 0) ? (wx * wy) : (wx * wy * sharpMirrorSuppress);
                float wN = centerHit ? pow(max(0.0, dot(centerNorm, qNR.xyz)), 24.0) : 1.0;
                float wZ = exp(-abs(centerDepth - qDepth) / max(0.07 * centerDepth, min(0.04, centerDepth * 0.12 + 0.004)));
                float lumaPhi = max(0.18, centerLuma * lerp(0.55, 2.4, centerRough) + lerp(0.05, 0.26, centerRough));
                float wL = exp(-abs(centerLuma - qIrrLuma) / lumaPhi);
                float w = kSpatial * wN * wZ * wL;
                sumW += w;
                sumHdr += qIrr * w;
            }
        }
    }

    float3 denoisedIrr = (sumW > 1e-5) ? (sumHdr / sumW) : centerRad;

    // Screen-space object/skeletal/camera motion vector `motionPx` (+ fallback temporal pass if `!atrousActive`)!
    float3 resolvedIrr = denoisedIrr;
    float2 motionPx = float2(0.0, 0.0);
    float reprojectedDepth = length(centerFull.worldPosAndHit.xyz - u.cameraEyeFov.xyz);
    if ((flags & 1u) == 0u)
    {
        float4 prevClip = mul(u.prevViewProj, float4(centerFull.worldPosAndHit.xyz, 1.0));
        if (prevClip.w > 1e-4)
        {
            float2 prevNdc = prevClip.xy / prevClip.w;
            float2 prevUv = float2(prevNdc.x * 0.5 + 0.5, 0.5 - prevNdc.y * 0.5);
            float2 prevPx = prevUv * float2(float(width), float(height)) - float2(0.5, 0.5);
            motionPx = float2(float(px), float(py)) - prevPx;

            if (!atrousActive)
            {
                bool histValid = false;
                float4 prevSample = sampleHistoryBilinear(prevPx, width, height, reprojectedDepth, centerIsDemod, histValid);
                if (histValid)
                {
                    float invMCnt = 1.0 / max(mCnt, 1.0);
                    float3 mu = m1Ycc * invMCnt;
                    float3 var = max(float3(0.0, 0.0, 0.0), m2Ycc * invMCnt - mu * mu);
                    float motionLen = length(motionPx);
                    float gamma = lerp(1.55, 1.00, clamp(motionLen * 0.12, 0.0, 1.0));
                    float3 sigma = sqrt(var) * gamma + float3(0.015, 0.015, 0.015);
                    float3 clampedPrev = ycocgToRgbPost(clamp(rgbToYCoCgPost(prevSample.xyz), mu - sigma, mu + sigma));
                    float blendAlpha = lerp(0.09, 0.24, clamp(motionLen * 0.08, 0.0, 1.0));
                    resolvedIrr = lerp(clampedPrev, denoisedIrr, blendAlpha);
                }
            }
        }
    }
    if (!atrousActive)
    {
        float signedDepth = centerIsDemod ? reprojectedDepth : -reprojectedDepth;
        gHistoryOut[idx] = float4(resolvedIrr, signedDepth);
    }

    // Remodulate denoised lighting/GI irradiance with contrast-adaptive sharpened (CAS) primary-hit
    // surface albedo from LDS (`0` extra barriers, `0` GI/reflection noise amplification)!
    float3 effectiveDemod = centerDemod;
    if (centerHit && centerIsDemod && centerRough > 0.08 && centerCoc < 0.15)
    {
        uint uLds = uint((cy - 1) * 12 + cx);
        uint dLds = uint((cy + 1) * 12 + cx);
        uint lLds = uint(cy * 12 + (cx - 1));
        uint rLds = uint(cy * 12 + (cx + 1));
        bool allNeighborsDemod = (sTileDemod[uLds].w > 0.5)
            && (sTileDemod[dLds].w > 0.5)
            && (sTileDemod[lLds].w > 0.5)
            && (sTileDemod[rLds].w > 0.5);
        float maxRelDz = max(
            max(abs(sTileRadDepth[uLds].w - centerDepth), abs(sTileRadDepth[dLds].w - centerDepth)),
            max(abs(sTileRadDepth[lLds].w - centerDepth), abs(sTileRadDepth[rLds].w - centerDepth))
        ) / max(centerDepth, 0.25);
        float minNormDot = min(
            min(dot(centerNorm, sTileNormRough[uLds].xyz), dot(centerNorm, sTileNormRough[dLds].xyz)),
            min(dot(centerNorm, sTileNormRough[lLds].xyz), dot(centerNorm, sTileNormRough[rLds].xyz))
        );
        float edgeGate = allNeighborsDemod
            ? ((1.0 - smoothstep(0.03, 0.09, maxRelDz)) * smoothstep(0.75, 0.94, minNormDot))
            : 0.0;
        if (edgeGate > 0.01)
        {
            float3 dU = sTileDemod[uLds].xyz;
            float3 dD = sTileDemod[dLds].xyz;
            float3 dL = sTileDemod[lLds].xyz;
            float3 dR = sTileDemod[rLds].xyz;
            float3 mn = min(centerDemod, min(min(dU, dD), min(dL, dR)));
            float3 mx = max(centerDemod, max(max(dU, dD), max(dL, dR)));
            float3 amp = clamp(
                min(mn, max(float3(1.0, 1.0, 1.0) - mx, float3(0.0, 0.0, 0.0)))
                    / max(mx, float3(1e-4, 1e-4, 1e-4)),
                0.0,
                1.0
            );
            float3 w = -sqrt(amp) * (0.145 * edgeGate);
            effectiveDemod = clamp(
                (centerDemod + (dU + dD + dL + dR) * w)
                    / max(float3(1.0, 1.0, 1.0) + 4.0 * w, float3(0.25, 0.25, 0.25)),
                mn,
                mx
            );
        }
    }
    float3 resolvedHdr = resolvedIrr * effectiveDemod;

    int packedMode = int(round(u.postParams1.w));
    float tonemapMode = float(packedMode % 4);
    int artStyleMode = packedMode / 4;

    float3 postHdr = resolvedHdr;

    // Signature Monorok Art-Direction Mode 1: Kuwahara Painterly Oil-on-Canvas Brushstrokes (`Kyprianidis et al.`)
    if (artStyleMode == 1)
    {
        float bestVar = 1e9;
        float3 bestMean = postHdr;
        int bestSector = 0;
        [unroll]
        for (int qi = 0; qi < 4; ++qi)
        {
            float invN = 1.0 / max(kuwCnt[qi], 1.0);
            float3 m = kuwMean[qi] * invN;
            float3 v3 = max(float3(0.0, 0.0, 0.0), kuwSq[qi] * invN - m * m);
            float sVar = v3.x + v3.y + v3.z;
            if (sVar < bestVar)
            {
                bestVar = sVar;
                bestMean = m;
                bestSector = qi;
            }
        }
        float strokeAngle = float(bestSector) * 0.785398 + centerNorm.x * 0.6;
        float2 strokeUv = float2(
            float(px) * cos(strokeAngle) - float(py) * sin(strokeAngle),
            float(px) * sin(strokeAngle) + float(py) * cos(strokeAngle)
        );
        float bristle = sin(strokeUv.y * 0.85) * cos(strokeUv.x * 0.18);
        float pLuma = dot(bestMean, float3(0.2126, 0.7152, 0.0722));
        float gouacheLuma = (floor(pLuma * 10.0 + 0.5) / 10.0);
        float3 saturated = lerp(float3(pLuma, pLuma, pLuma), bestMean, 1.26);
        postHdr = max(float3(0.0, 0.0, 0.0), saturated * (lerp(pLuma, gouacheLuma, 0.42) / max(pLuma, 1e-4)) * (1.0 + bristle * 0.065));
    }

    if (centerCoc > 0.05 && dofWeightSum > 0.0)
    {
        postHdr = lerp(postHdr, dofAccum / dofWeightSum, clamp(centerCoc * 0.25, 0.0, 0.85));
    }

    // 5-Tap Denoised Object/Skeletal/Camera Velocity-Line Motion Blur (skip camera-locked near viewmodels)!
    float motionBlurStr = u.postParams1.z;
    if (motionBlurStr > 0.01 && centerDepth >= 0.40 && dot(motionPx, motionPx) > 0.25)
    {
        float2 mbDir = clamp(motionPx * motionBlurStr, float2(-12.0, -12.0), float2(12.0, 12.0));
        float3 mbSum = postHdr;
        float mbW = 1.0;
        [unroll]
        for (int ms = -2; ms <= 2; ++ms)
        {
            if (ms != 0)
            {
                float fracS = float(ms) * 0.25;
                int mx = clamp(int(round(float(px) + mbDir.x * fracS)), 0, int(width) - 1);
                int my = clamp(int(round(float(py) + mbDir.y * fracS)), 0, int(height) - 1);
                uint mIdx = uint(my) * width + uint(mx);
                float mDepth = gGbufferIn[mIdx].radianceAndDepth.w;
                // Foreground/same-plane depth gate prevents background bleeding onto stationary foreground!
                float depthGate = (mDepth <= centerDepth * 1.15 + 0.25) ? 0.65 : 0.15;
                float3 tapRad = fetchModulatedPostRad(mIdx, atrousActive);
                mbSum += tapRad * depthGate;
                mbW += depthGate;
            }
        }
        postHdr = lerp(postHdr, mbSum / mbW, 0.55);
    }

    // `.ppe` Double-Vision (`duality_h`, `duality_v`) & Spatial Blur (`ppeBlur`)!
    float2 ppeDuality = float2(u.ppeColorGrayDualityH.w, u.ppeColorAddDualityV.w);
    if (abs(ppeDuality.x) > 1e-4 || abs(ppeDuality.y) > 1e-4)
    {
        int2 dPx = int2(round(ppeDuality * float2(float(width), float(height))));
        uint dIdxA = uint(clamp(int(py) + dPx.y, 0, int(height) - 1)) * width + uint(clamp(int(px) + dPx.x, 0, int(width) - 1));
        uint dIdxB = uint(clamp(int(py) - dPx.y, 0, int(height) - 1)) * width + uint(clamp(int(px) - dPx.x, 0, int(width) - 1));
        float3 radA = fetchModulatedPostRad(dIdxA, atrousActive);
        float3 radB = fetchModulatedPostRad(dIdxB, atrousActive);
        postHdr = 0.45 * postHdr + 0.275 * (radA + radB);
    }
    float ppeBlur = clamp(u.ppeNoiseBlur.w, 0.0, 0.92);
    if (ppeBlur > 0.005)
    {
        int blurR = max(1, int(round(ppeBlur * 10.0)));
        uint bL = uint(py) * width + uint(clamp(int(px) - blurR, 0, int(width) - 1));
        uint bR = uint(py) * width + uint(clamp(int(px) + blurR, 0, int(width) - 1));
        uint bU = uint(clamp(int(py) - blurR, 0, int(height) - 1)) * width + uint(px);
        uint bD = uint(clamp(int(py) + blurR, 0, int(height) - 1)) * width + uint(px);
        float3 blurAvg = 0.25 * (
            fetchModulatedPostRad(bL, atrousActive) +
            fetchModulatedPostRad(bR, atrousActive) +
            fetchModulatedPostRad(bU, atrousActive) +
            fetchModulatedPostRad(bD, atrousActive)
        );
        postHdr = lerp(postHdr, blurAvg, ppeBlur * 0.75);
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
        uint rIdx = uint(ry) * width + uint(rx);
        uint bIdx = uint(by) * width + uint(bx);
        float rCh = fetchModulatedPostRad(rIdx, atrousActive).x;
        float bCh = fetchModulatedPostRad(bIdx, atrousActive).z;
        postHdr.x = lerp(postHdr.x, rCh, 0.45);
        postHdr.z = lerp(postHdr.z, bCh, 0.45);
    }

    // Multi-Scale Karis-Weighted Cinematic Bloom (inner `5×5` + wide `6 px` & `14 px` octagonal halo rings!)
    float bloomInt = max(0.0, u.postParams0.x);
    if (bloomInt > 0.0005)
    {
        float3 totalBloom = bloomAccum / 25.0;
        if (atrousActive)
        {
            static const int2 kHaloDirs[8] = {
                int2(1, 0), int2(-1, 0), int2(0, 1), int2(0, -1),
                int2(1, 1), int2(-1, 1), int2(1, -1), int2(-1, -1)
            };
            float3 wideBloom = float3(0.0, 0.0, 0.0);
            [unroll]
            for (int hi = 0; hi < 8; ++hi)
            {
                int2 d1 = kHaloDirs[hi] * ((hi < 4) ? 6 : 4);
                int2 d2 = kHaloDirs[hi] * ((hi < 4) ? 14 : 10);
                uint idx1 = uint(clamp(int(py) + d1.y, 0, int(height) - 1)) * width + uint(clamp(int(px) + d1.x, 0, int(width) - 1));
                uint idx2 = uint(clamp(int(py) + d2.y, 0, int(height) - 1)) * width + uint(clamp(int(px) + d2.x, 0, int(width) - 1));
                float3 b1 = fetchModulatedPostRad(idx1, true);
                float3 b2 = fetchModulatedPostRad(idx2, true);
                float l1 = dot(b1, float3(0.2126, 0.7152, 0.0722));
                float l2 = dot(b2, float3(0.2126, 0.7152, 0.0722));
                if (l1 > 1.05)
                {
                    wideBloom += b1 * (((l1 - 1.05) / l1) / (1.0 + l1 * 0.14)) * 0.70;
                }
                if (l2 > 1.05)
                {
                    wideBloom += b2 * (((l2 - 1.05) / l2) / (1.0 + l2 * 0.14)) * 0.35;
                }
            }
            totalBloom = totalBloom * 0.55 + (wideBloom / 8.0) * 0.45;
        }
        postHdr += totalBloom * bloomInt;
    }

    float4 expState = gExposureState[0];
    float activeEv = ((flags & 16u) != 0u && expState.z > 0.5) ? expState.x : u.cameraRightExposure.w;
    postHdr *= exp2(-activeEv);

    float2 uvNorm = (float2(float(px) + 0.5, float(py) + 0.5) / float2(float(width), float(height))) * 2.0 - float2(1.0, 1.0);
    float vig = clamp(1.0 - dot(uvNorm, uvNorm) * u.postParams0.z * 0.45, 0.15, 1.0);
    postHdr *= vig;

    float3 mapped = evalDisplayTonemap(postHdr, tonemapMode);
    float3 srgb = pow(clamp(mapped, 0.0, 1.0), float3(1.0 / 2.2, 1.0 / 2.2, 1.0 / 2.2));

    float gradeContrast = (u.colorGradeParams.y > 0.01) ? u.colorGradeParams.y : 1.0;
    float gradeSaturation = (u.colorGradeParams.y > 0.01) ? u.colorGradeParams.z : 1.0;
    if (abs(gradeContrast - 1.0) > 1e-3)
    {
        float3 cPow = float3(gradeContrast, gradeContrast, gradeContrast);
        float3 lo = 0.5 * pow(max(srgb * 2.0, float3(1e-5, 1e-5, 1e-5)), cPow);
        float3 hi = float3(1.0, 1.0, 1.0) - 0.5 * pow(max((float3(1.0, 1.0, 1.0) - srgb) * 2.0, float3(1e-5, 1e-5, 1e-5)), cPow);
        srgb = clamp(lerp(lo, hi, step(float3(0.5, 0.5, 0.5), srgb)), 0.0, 1.0);
    }
    if (abs(gradeSaturation - 1.0) > 1e-3)
    {
        float sLuma = dot(srgb, float3(0.2126, 0.7152, 0.0722));
        float maxCh = max(srgb.x, max(srgb.y, srgb.z));
        float minCh = min(srgb.x, min(srgb.y, srgb.z));
        float curSat = maxCh - minCh;
        float vibWeight = (gradeSaturation > 1.0)
            ? (1.0 + (gradeSaturation - 1.0) * (1.15 - 0.55 * curSat))
            : gradeSaturation;
        srgb = clamp(float3(sLuma, sLuma, sLuma) + (srgb - float3(sLuma, sLuma, sLuma)) * vibWeight, 0.0, 1.0);
    }

    // Signature Monorok Art-Direction Mode 2: Physical Cel Banding + LDS Depth/Normal Sobel Ink Outlines!
    if (artStyleMode == 2)
    {
        float dL = sTileRadDepth[uint(cy * 12 + (cx - 1))].w;
        float dR = sTileRadDepth[uint(cy * 12 + (cx + 1))].w;
        float dU = sTileRadDepth[uint((cy - 1) * 12 + cx)].w;
        float dD = sTileRadDepth[uint((cy + 1) * 12 + cx)].w;
        float3 nR = sTileNormRough[uint(cy * 12 + (cx + 1))].xyz;
        float3 nD = sTileNormRough[uint((cy + 1) * 12 + cx)].xyz;
        float depthEdge = (abs(dR - dL) + abs(dD - dU)) / max(centerDepth * 0.18, 0.12);
        float normEdge = (1.0 - dot(centerNorm, nR)) + (1.0 - dot(centerNorm, nD));
        float ink = smoothstep(0.65, 1.35, max(depthEdge, normEdge * 2.2));

        float luma = max(1e-4, dot(srgb, float3(0.2126, 0.7152, 0.0722)));
        float celLuma = (floor(luma * 5.0 + 0.35) / 5.0);
        // Preserve blazing specular & caustic highlights crisp above `0.85`!
        celLuma = (luma > 0.85) ? luma : max(0.05, celLuma);
        srgb = clamp(srgb * (celLuma / luma), 0.0, 1.0);
        srgb = lerp(srgb, float3(0.04, 0.04, 0.06), ink * 0.92);
    }
    // Signature Monorok Art-Direction Mode 3: 16-Bit Blue-Noise / Interleaved-Gradient Retro Dither!
    else if (artStyleMode == 3)
    {
        float igNoise = frac(52.9829189 * frac(0.06711056 * float(px) + 0.00583715 * float(py))) - 0.5;
        float3 dithered = clamp(srgb + float3(igNoise, igNoise, igNoise) * (1.0 / 14.0), 0.0, 1.0);
        srgb = round(dithered * float3(15.0, 15.0, 12.0)) / float3(15.0, 15.0, 12.0);
    }

    // `.ppe` Color Matrix (`color_gray` + `gray`, `noise_intensity/grain/fps`, `color_base * 2 + color_add`)!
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
        uint gx = uint(floor(float(px) / nGrain));
        uint gy = uint(floor(float(py) / nGrain));
        uint nSeed = pcgHash((gy * 4099u + gx) ^ (nStep * 1597334677u));
        float nVal = float(nSeed & 0xFFFFu) / 65535.0;
        srgb = lerp(srgb, float3(nVal, nVal, nVal), clamp(u.ppeNoiseBlur.x * 0.45, 0.0, 0.85));
    }
    float3 ppeMul = (dot(u.ppeColorBaseGray.xyz, u.ppeColorBaseGray.xyz) > 1e-5)
        ? (u.ppeColorBaseGray.xyz * 2.0)
        : float3(1.0, 1.0, 1.0);
    srgb = clamp(srgb * ppeMul + u.ppeColorAddDualityV.xyz, 0.0, 1.0);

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
    gFinalRgbaOut[idx] = ((flags & 2u) != 0u)
        ? (b8 | (g8 << 8u) | (r8 << 16u) | 0xFF000000u)
        : (r8 | (g8 << 8u) | (b8 << 16u) | 0xFF000000u);
}
