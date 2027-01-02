// Monorok Engine — Material Texture Sampling, Zero-Lag Foliage Alpha-Cutout,
// Terrain Detail Splatting, Specular AA (Kaplanyan/Toksvig), Steep Parallax,
// Seamless Voronoi Rain Ripples & Porosity/Puddle/Drip Wetness
// Included via `#include "modules/material_eval.slang"`.

#pragma once
#ifndef MONOROK_MATERIAL_EVAL_SLANG
#define MONOROK_MATERIAL_EVAL_SLANG

#include "modules/gbuffer_packing.slang"
#include "modules/bsdf_disney.slang"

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
    float effWind = safePowPos(windDrive, 1.6) * 1.4;
    if (effWind <= 1e-4)
    {
        return float2(0.0, 0.0);
    }
    float freq = 0.28 + windDrive * 1.35;
    float phase = dot(worldPos.xz, windDir * 0.65) + worldPos.y * 0.45;
    float gustWaveA = 0.5 + 0.5 * sin(dot(worldPos.xz, windDir) * 0.10 - timeSec * (0.65 + windMag * 0.16));
    float gustWaveB = 0.5 + 0.5 * sin(dot(worldPos.xz, float2(-windDir.y, windDir.x)) * 0.08 - timeSec * (0.45 + windMag * 0.11) + 1.7);
    float gust = (0.58 + 0.42 * gustWaveA * (0.70 + 0.30 * gustWaveB)) * (1.0 + windGust * 0.48);
    float s1 = sin(timeSec * freq + phase) * gust
        + 0.30 * cos(timeSec * (freq * 1.47) + phase * 1.6 + worldPos.x * 0.9) * (0.35 + 0.20 * windGust);
    float maxAmp = clamp(0.0085 * effWind, 0.0, 0.016);
    float uOff = clamp(s1 * (maxAmp * edgeFade), -0.018, 0.018);
    return float2(uOff, 0.0);
}

// 8-wave golden-angle deep-water dispersion slope modulated by live weather wind velocity (`windVel`).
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
        float2 rawDir = float2(cos(angle), sin(angle)) + windBias;
        float dLen = max(length(rawDir), 1e-4);
        float2 dir = rawDir / dLen;
        float k = (2.0 * PI) / wavelength;
        float speed = sqrt(9.81 * k);
        float height = 0.02 * wavelength;
        slope += dir * (height * k * cos(dot(dir, p) * k - speed * t + wave * 1.618));
        wavelength *= 0.72;
    }
    float fade = lerp(0.35, 1.0, clamp(1.0 - away / 100.0, 0.0, 1.0));
    return slope * (0.35 * rippleAmp * calm * fade);
}

// Zero-lag alpha-cutout evaluation using hardware `CandidateObjectToWorld3x4()` (exact current-frame
// world position instead of lagged `meta.prevRow0..2`!).
bool evalAlphaCutoutPassesEx(
    uint instIdx,
    uint primIdx,
    float2 bary,
    float3x4 candObjToWorld,
    uint texW,
    uint tilePx
)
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
        float3 currWorld = mul(candObjToWorld, float4(localPos, 1.0));
        uv += evalFoliageWindUvOffset(mat, currWorld, uv, gUniforms[0].cameraUpTime.w);
    }
    float alpha = mat.baseColor.w * sampleMaterialTex(mat.tiles.x, uv, texW, tilePx, 0.0).w;
    return alpha >= cutoff;
}

bool evalAlphaCutoutPasses(uint instIdx, uint primIdx, float2 bary, uint texW, uint tilePx)
{
    GpuRtInstanceMeta meta = gInstances[instIdx];
    float3x4 fallbackM = float3x4(meta.prevRow0, meta.prevRow1, meta.prevRow2);
    return evalAlphaCutoutPassesEx(instIdx, primIdx, bary, fallbackM, texW, tilePx);
}

float3 interpolateWorldNormal(uint instIdx, uint primIdx, float2 bary)
{
    GpuRtInstanceMeta meta = gInstances[instIdx];
    uint4 tri = gTriangles[meta.firstTriangle + primIdx];
    float b0 = 1.0 - bary.x - bary.y;
    float3 nLocal = gVertices[tri.x].normal * b0 + gVertices[tri.y].normal * bary.x + gVertices[tri.z].normal * bary.y;
    float3 nw = float3(
        dot(meta.normalRow0.xyz, nLocal),
        dot(meta.normalRow1.xyz, nLocal),
        dot(meta.normalRow2.xyz, nLocal)
    );
    return safeNormalize3(nw, float3(0.0, 1.0, 0.0));
}

float3 linearToGammaApprox(float3 c)
{
    return pow(max(c, float3(1e-6, 1e-6, 1e-6)), float3(1.0 / 2.2, 1.0 / 2.2, 1.0 / 2.2));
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
        float3 an = abs(nGeom);
        float3 an2 = an * an;
        float3 p6 = an2 * an2 * an2;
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
                decodeAlbedoAtlasSample(sampleMaterialTex(dt, uvTop, texW, tilePx, detailLod).xyz, dt)
            );
            if (useTriplanar)
            {
                float3 dx = linearToGammaApprox(
                    decodeAlbedoAtlasSample(sampleMaterialTex(dt, uvSideX, texW, tilePx, detailLod).xyz, dt)
                );
                float3 dz = linearToGammaApprox(
                    decodeAlbedoAtlasSample(sampleMaterialTex(dt, uvSideZ, texW, tilePx, detailLod).xyz, dt)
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
    return pow(max(combinedGamma, float3(1e-6, 1e-6, 1e-6)), float3(2.2, 2.2, 2.2));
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
        float3 an = abs(nGeom);
        float3 an2 = an * an;
        float3 p6 = an2 * an2 * an2;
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
                decodeAlbedoAtlasSample(sampleMaterialTexGrad(dt, uvTop, ddxTop, ddyTop, texW, tilePx).xyz, dt)
            );
            if (useTriplanar)
            {
                float3 dx = linearToGammaApprox(
                    decodeAlbedoAtlasSample(sampleMaterialTexGrad(dt, uvSideX, ddxSideX, ddySideX, texW, tilePx).xyz, dt)
                );
                float3 dz = linearToGammaApprox(
                    decodeAlbedoAtlasSample(sampleMaterialTexGrad(dt, uvSideZ, ddxSideZ, ddySideZ, texW, tilePx).xyz, dt)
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
    return pow(max(combinedGamma, float3(1e-6, 1e-6, 1e-6)), float3(2.2, 2.2, 2.2));
}

// Kaplanyan & Hill / Toksvig Specular Anti-Aliasing: widens GGX roughness cleanly based on
// geometric curvature (`triNormalSpread`) and mip-filtered normal-map variance so distant glossy
// bevels and brick grooves stay silky smooth instead of shimmering!
float applySpecularAntiAliasing(
    float baseRoughness,
    float3 nGeom,
    float3 nWorld,
    float triNormalSpread,
    float rayMipLod,
    float rawNormalLen
)
{
    float alpha = baseRoughness * baseRoughness;
    // Geometric curvature variance scaled by mip level (preserves crisp mirrors on planar surfaces).
    float geomVar = clamp(triNormalSpread * triNormalSpread * (0.04 + 0.06 * rayMipLod), 0.0, 0.14);
    // Normal-map Toksvig variance when mip-averaged tangent normals shorten (`rawNormalLen < 1.0`).
    float toksvigVar = clamp((1.0 - clamp(rawNormalLen, 0.25, 1.0)) * 0.45, 0.0, 0.18);
    // Normal perturbation variance at grazing/far distances.
    float bendSin2 = max(0.0, 1.0 - dot(nGeom, nWorld) * dot(nGeom, nWorld));
    float bendVar = clamp(bendSin2 * rayMipLod * 0.04, 0.0, 0.10);
    float filteredAlpha = clamp(alpha + geomVar + toksvigVar + bendVar, 0.0009, 1.0);
    return clamp(sqrt(filteredAlpha), 0.03, 1.0);
}

// Lightweight 4-step steep parallax height offset on close detailed surfaces (`hitDist < 18 m`)
// driven by the normal map's micro-relief alpha/slope without requiring extra textures.
float2 evalSteepParallaxUvOffset(
    uint normalTile,
    float2 baseUv,
    float2 ddxUv,
    float2 ddyUv,
    float3 viewDirWorld,
    float3 tangent,
    float3 bitangent,
    float3 nGeom,
    float hitDist,
    uint texW,
    uint tilePx
)
{
    if (hitDist >= 18.0 || normalTile == 5u)
    {
        return float2(0.0, 0.0);
    }
    float distFade = 1.0 - smoothstep(10.0, 18.0, hitDist);
    float vDotN = max(dot(viewDirWorld, nGeom), 0.22);
    float2 viewTs = float2(dot(viewDirWorld, tangent), dot(viewDirWorld, bitangent)) / vDotN;
    float heightScale = 0.014 * distFade;
    float2 maxOffset = clamp(viewTs * heightScale, float2(-0.025, -0.025), float2(0.025, 0.025));
    if (dot(maxOffset, maxOffset) < 1e-8)
    {
        return float2(0.0, 0.0);
    }

    float2 stepUv = maxOffset * 0.25;
    float2 curUv = baseUv;
    float curLayer = 0.0;
    float prevDelta = 0.0;
    float4 n0 = sampleMaterialTexGrad(normalTile, baseUv, ddxUv, ddyUv, texW, tilePx);
    // Quick early exit if the normal map is flat at this texel.
    float2 nDelta0 = n0.xy - float2(0.5019608, 0.5019608);
    if (dot(nDelta0, nDelta0) < 0.0004 && abs(n0.w - 1.0) < 0.01)
    {
        return float2(0.0, 0.0);
    }
    float h = (n0.w < 0.995) ? n0.w : clamp(n0.z, 0.0, 1.0);
    [unroll]
    for (int step = 0; step < 4; ++step)
    {
        if (curLayer >= 1.0 - h)
        {
            break;
        }
        prevDelta = (1.0 - h) - curLayer;
        curUv -= stepUv;
        curLayer += 0.25;
        float4 ns = sampleMaterialTexGrad(normalTile, curUv, ddxUv, ddyUv, texW, tilePx);
        h = (ns.w < 0.995) ? ns.w : clamp(ns.z, 0.0, 1.0);
    }
    float afterDelta = curLayer - (1.0 - h);
    float weight = clamp(afterDelta / max(afterDelta + prevDelta, 1e-4), 0.0, 1.0);
    return (curUv + stepUv * weight) - baseUv;
}

// Seamless 2×2 Voronoi staggered concentric rain-ripple ring normal gradient (zero `0.4 m` tile seams!).
float2 evalVoronoiRainRipples(float2 worldXZ, float timeSec)
{
    float2 p = worldXZ * 2.15;
    float2 cellBase = floor(p);
    float2 f = frac(p);
    float2 gradAccum = float2(0.0, 0.0);

    [unroll]
    for (int dy = -1; dy <= 1; ++dy)
    {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx)
        {
            float2 c = cellBase + float2(float(dx), float(dy));
            float h0 = hash2d(c);
            float h1 = hash2d(c + float2(37.1, 19.7));
            float h2 = hash2d(c + float2(71.3, 53.9));
            // Two staggered drop lifecycles per Voronoi cell for organic continuous rain impacts.
            float cycle = frac(timeSec * (0.72 + 0.35 * h2) + h0);
            float2 jitter = float2(0.18 + 0.64 * h0, 0.18 + 0.64 * h1);
            float2 rel = (float2(float(dx), float(dy)) + jitter) - f;
            float dist = length(rel);
            float maxR = 0.85;
            if (dist < maxR && dist > 1e-4)
            {
                float front = cycle * maxR;
                float dFront = dist - front;
                float lifeEnv = sin(cycle * PI) * (1.0 - cycle);
                float ringEnv = exp(-dFront * dFront * 42.0) * (1.0 - dist / maxR) * lifeEnv;
                float wave = sin(dFront * 30.0) * ringEnv;
                gradAccum += (rel / dist) * wave;
            }
        }
    }
    return gradAccum * 0.24;
}

// Upgraded Rain Wetness & Seamless Puddle Reflections:
// - Beer-Lambert porosity darkening (porous stone/wood/dirt darkens richly, metals stay bright)
// - Slope-modulated world-space puddles (`roughness = 0.035` triggering crisp RT reflections!)
// - Seamless Voronoi concentric rain ripples on puddles
// - Vertical wall rain-drip streaks on exposed facades (`abs(nGeom.y) < 0.45`)
void evalRainWetnessAndPuddles(
    float3 hitPos,
    float3 nGeom,
    bool isFoliage,
    float rainStrength,
    float puddleCoverageOverride,
    float timeSec,
    inout float3 ioAlbedo,
    inout float ioRoughness,
    float metallic,
    inout float ioClearcoat,
    inout float ioClearcoatRough,
    inout float3 ioNormal
)
{
    float wetness = clamp(rainStrength, 0.0, 1.0);
    if (wetness <= 0.005)
    {
        return;
    }

    // Porosity is high on rough dielectrics (stone, concrete, soil, bark) and near-zero on smooth metals.
    float porosity = clamp((1.0 - metallic) * smoothstep(0.12, 0.78, ioRoughness), 0.0, 1.0);

    if (isFoliage)
    {
        float upWet = wetness * clamp(nGeom.y * 0.65 + 0.45, 0.0, 1.0);
        // Beer-Lambert darkening in foliage cuticle + gentle waxy water sheen.
        ioAlbedo = pow(max(ioAlbedo, float3(1e-5, 1e-5, 1e-5)), float3(1.0 + 0.28 * upWet, 1.0 + 0.28 * upWet, 1.0 + 0.28 * upWet))
            * lerp(1.0, 0.74, upWet * (1.0 - metallic));
        ioClearcoat = max(ioClearcoat, upWet * 0.22);
        ioClearcoatRough = min(ioClearcoatRough, lerp(0.34, 0.20, upWet));
        ioRoughness = lerp(ioRoughness, 0.36, upWet * 0.55);
        return;
    }

    float upExposure = clamp(nGeom.y * 0.75 + 0.35, 0.0, 1.0);
    float surfWet = wetness * upExposure;

    // Multi-scale smooth puddle noise (macro pools + micro depressions) modulated by ground slope.
    float2 pUv0 = hitPos.xz * 0.14;
    float2 pI0 = floor(pUv0);
    float2 pF0 = frac(pUv0);
    pF0 = pF0 * pF0 * (3.0 - 2.0 * pF0);
    float n0 = lerp(
        lerp(hash2d(pI0), hash2d(pI0 + float2(1.0, 0.0)), pF0.x),
        lerp(hash2d(pI0 + float2(0.0, 1.0)), hash2d(pI0 + float2(1.0, 1.0)), pF0.x),
        pF0.y
    );
    float2 pUv1 = hitPos.xz * 0.43 + float2(11.3, 7.7);
    float2 pI1 = floor(pUv1);
    float2 pF1 = frac(pUv1);
    pF1 = pF1 * pF1 * (3.0 - 2.0 * pF1);
    float n1 = lerp(
        lerp(hash2d(pI1), hash2d(pI1 + float2(1.0, 0.0)), pF1.x),
        lerp(hash2d(pI1 + float2(0.0, 1.0)), hash2d(pI1 + float2(1.0, 1.0)), pF1.x),
        pF1.y
    );
    float pNoise = n0 * 0.68 + n1 * 0.32;

    float puddleCov = (puddleCoverageOverride >= 0.0)
        ? clamp(puddleCoverageOverride, 0.0, 1.0)
        : clamp(wetness * 0.78, 0.0, 0.95);
    float slopeMask = smoothstep(0.84, 0.96, nGeom.y);
    float thresh = lerp(0.88, 0.24, puddleCov);
    float puddleMask = smoothstep(thresh, thresh + 0.16, pNoise) * slopeMask * smoothstep(0.01, 0.15, puddleCov);

    // Beer-Lambert porosity darkening: internal scattering in wet pores raises chroma & lowers value!
    float absorbPow = 1.0 + (0.42 * porosity * max(surfWet, puddleMask));
    ioAlbedo = pow(max(ioAlbedo, float3(1e-5, 1e-5, 1e-5)), float3(absorbPow, absorbPow, absorbPow))
        * lerp(1.0, 0.68, porosity * max(surfWet * 0.75, puddleMask));

    // Puddles flatten micro-roughness down to `0.035` so RT mirror reflections kick in cleanly!
    ioClearcoat = max(ioClearcoat, lerp(surfWet * 0.32, 0.96, puddleMask));
    ioClearcoatRough = min(ioClearcoatRough, lerp(0.24, 0.035, puddleMask));
    ioRoughness = lerp(ioRoughness, lerp(0.28, 0.035, puddleMask), max(surfWet * 0.75, puddleMask));

    if (puddleMask > 0.08)
    {
        // Standing water levels out underlying stone/brick normal-map bumps and adds seamless Voronoi rings!
        ioNormal = safeNormalize3(lerp(ioNormal, nGeom, puddleMask * 0.85), nGeom);
        float2 ripGrad = evalVoronoiRainRipples(hitPos.xz, timeSec) * puddleMask;
        if (dot(ripGrad, ripGrad) > 1e-7)
        {
            ioNormal = safeNormalize3(float3(ioNormal.x + ripGrad.x, ioNormal.y, ioNormal.z + ripGrad.y), nGeom);
        }
    }

    // Vertical wall rain-drip streaks (`abs(nGeom.y) < 0.45`): downward animated water rivulets!
    float wallMask = smoothstep(0.55, 0.18, abs(nGeom.y)) * wetness;
    if (wallMask > 0.04)
    {
        float horizCoord = (abs(nGeom.x) > abs(nGeom.z)) ? hitPos.z : hitPos.x;
        float colId = floor(horizCoord * 5.5);
        float colFrac = abs(frac(horizCoord * 5.5) - 0.5);
        float colHash = hash2d(float2(colId, floor(hitPos.y * 0.25)));
        float dripPhase = frac(-hitPos.y * 0.55 - timeSec * (0.45 + 0.35 * colHash) + colHash * 7.0);
        float dripHead = smoothstep(0.18, 0.0, abs(dripPhase - 0.5));
        float streakLine = smoothstep(0.18, 0.02, colFrac) * smoothstep(0.35, 0.82, colHash);
        float dripMask = streakLine * (0.35 + 0.65 * dripHead) * wallMask;
        if (dripMask > 0.01)
        {
            ioRoughness = lerp(ioRoughness, 0.075, dripMask * 0.85);
            ioClearcoat = max(ioClearcoat, dripMask * 0.72);
            ioClearcoatRough = min(ioClearcoatRough, 0.06);
            ioAlbedo *= lerp(1.0, 0.78, dripMask * porosity);
        }
    }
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
        ioNormal = safeNormalize3(float3(ioNormal.x + rippleGrad.x, ioNormal.y, ioNormal.z + rippleGrad.y), geomNormal);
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
                float df34 = distToFront * 3.4;
                float leadShell = exp(-(df34 * df34));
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

#endif
