// Monorok Engine — G-Buffer, GI Reservoir, SVGF History & Surface Wetness Packing
// Included via `#include "modules/gbuffer_packing.slang"`.

#pragma once
#ifndef MONOROK_GBUFFER_PACKING_SLANG
#define MONOROK_GBUFFER_PACKING_SLANG

#include "modules/shared_pod.slang"

struct GpuGbufferSample
{
    float4 radianceAndDepth;        // xyz = demodulatedHdrIrradiance (or fullHdr), w = linearDepth
    float4 normalAndRoughness;      // xyz = worldNormal, w = roughness
    float4 worldPosAndHit;          // xyz = reprojectionWorldPos (`ReBLUR` virtual pos on smooth reflectors!), w = packedHitAndDemod
};

// 32-byte spatiotemporal GI reservoir storing previous linear view depth & world normal
// for exact disocclusion rejection in `csPrimaryReStirGiVolumetrics`.
struct GpuGiReservoir
{
    float4 irrAndM;                 // xyz = accumulated GI irradiance, w = sample count M
    float4 depthAndNormal;          // x = linearViewDepth, yzw = worldNormal
};

// 32-byte SVGF temporal history sample storing linear view depth, variance, packed octahedral normal,
// and history length for exact disocclusion rejection & split temporal/À-Trous denoising.
struct GpuHistorySample
{
    float4 radAndSignedDepth;       // xyz = temporal HDR radiance, w = signed linear view depth (+demod / -raw)
    float4 varNormLenFlags;         // x = lumaStd, y = asfloat(packOctNormalU32(N)), z = historyLen, w = asfloat(flags)
};

static const uint HIRES_3D_TILE_OFFSET = 32768u;
static const uint BINDLESS_3D_TILE_OFFSET = 65536u;
static const uint MAX_BINDLESS_3D_TEXTURES = 2048u;

static const uint SKY_FLAG_CUBEMAPS = 1u << 0u;
static const uint SKY_FLAG_CLOUDS = 1u << 1u;
static const uint SKY_FLAG_CAUSTICS = 1u << 2u;
static const uint SKY_FLAG_PARTICLES = 1u << 3u;
static const uint SKY_FLAG_HAS_RAIN_OVERRIDE = 1u << 4u;
static const uint SKY_FLAG_HAS_PUDDLE_OVERRIDE = 1u << 12u;
static const uint SKY_FLAG_SKY_LUT_ACTIVE = 1u << 20u;
static const uint SKY_FLAG_FROXEL_HDR_ACTIVE = 1u << 21u;
static const uint SKY_FLAG_BLOOM_PYRAMID_ACTIVE = 1u << 22u;
static const uint SKY_FLAG_TEMPORAL_SPLIT_ACTIVE = 1u << 23u;

uint decodeSkyFlags(float skyFlagsF32)
{
    return uint(round(max(0.0, skyFlagsF32)));
}

void unpackSurfaceWetnessOverrides(
    float skyFlagsF32,
    out float outRainWetnessOverride,
    out float outPuddleCoverageOverride
)
{
    uint bits = decodeSkyFlags(skyFlagsF32);
    if ((bits & SKY_FLAG_HAS_RAIN_OVERRIDE) != 0u)
    {
        outRainWetnessOverride = float((bits >> 5u) & 0x7Fu) / 127.0;
    }
    else
    {
        outRainWetnessOverride = -1.0;
    }
    if ((bits & SKY_FLAG_HAS_PUDDLE_OVERRIDE) != 0u)
    {
        outPuddleCoverageOverride = float((bits >> 13u) & 0x7Fu) / 127.0;
    }
    else
    {
        outPuddleCoverageOverride = -1.0;
    }
}

uint packOctNormalU32(float3 n)
{
    float l1 = abs(n.x) + abs(n.y) + abs(n.z);
    float3 p = (l1 > 1e-6) ? (n / l1) : float3(0.0, 1.0, 0.0);
    float2 oct = p.xy;
    if (p.z < 0.0)
    {
        float2 signs = float2((oct.x >= 0.0) ? 1.0 : -1.0, (oct.y >= 0.0) ? 1.0 : -1.0);
        oct = (float2(1.0, 1.0) - abs(oct.yx)) * signs;
    }
    uint qx = uint(round(clamp(oct.x * 0.5 + 0.5, 0.0, 1.0) * 65535.0)) & 0xFFFFu;
    uint qy = uint(round(clamp(oct.y * 0.5 + 0.5, 0.0, 1.0) * 65535.0)) & 0xFFFFu;
    return qx | (qy << 16u);
}

float3 unpackOctNormalU32(uint packed)
{
    float ox = (float(packed & 0xFFFFu) / 65535.0) * 2.0 - 1.0;
    float oy = (float((packed >> 16u) & 0xFFFFu) / 65535.0) * 2.0 - 1.0;
    float3 v = float3(ox, oy, 1.0 - abs(ox) - abs(oy));
    if (v.z < 0.0)
    {
        float2 signs = float2((v.x >= 0.0) ? 1.0 : -1.0, (v.y >= 0.0) ? 1.0 : -1.0);
        v.xy = (float2(1.0, 1.0) - abs(v.yx)) * signs;
    }
    float len2 = dot(v, v);
    return (len2 > 1e-8) ? (v * rsqrt(len2)) : float3(0.0, 1.0, 0.0);
}

float3 decodeSrgbToLinearSafe(float3 srgb)
{
    float3 c = clamp(srgb, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));
    float3 lo = c * (1.0 / 12.92);
    float3 hi = pow(max((c + 0.055) * (1.0 / 1.055), float3(1e-6, 1e-6, 1e-6)), float3(2.4, 2.4, 2.4));
    return lerp(lo, hi, step(float3(0.04045, 0.04045, 0.04045), c));
}

// `gPbrAtlas` and `gHiResPbrArray` are stored as `VK_FORMAT_R8G8B8A8_UNORM` holding sRGB albedo bytes,
// whereas `gBindlessTextures` (`tileIndex >= BINDLESS_3D_TILE_OFFSET`) use hardware `*SRGB` VkFormats.
float3 decodeAlbedoAtlasSample(float3 rawRgb, uint tileIndex)
{
    if (tileIndex >= BINDLESS_3D_TILE_OFFSET)
    {
        return max(rawRgb, float3(0.0, 0.0, 0.0));
    }
    return decodeSrgbToLinearSafe(rawRgb);
}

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
    float ceilScale = exp2(ceil(clampedMip));
    float pad = min(0.12 * invGrid, (0.55 * ceilScale + 0.5) / max(float(texW), 64.0));
    float2 inset = float2(pad, pad) + wrapped * max(invGrid - 2.0 * pad, 1e-4);
    uint tx = tileIndex % gridDim;
    uint ty = tileIndex / gridDim;
    return float2(float(tx) * invGrid, float(ty) * invGrid) + inset;
}

#endif
