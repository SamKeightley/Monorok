// Monorok Engine v14.0 — GPU Projected Oriented Bounding-Box (`DBuffer`) Decals (`MAX_GPU_DECALS = 512`)
// (`SPEC.md REN-M09`)
//
// Projects up to `512` OBB decals (`bullet_hole`, `scorch_multiply`, `wet_blood`, `emissive_crack`)
// onto arbitrary scene geometry using Reverse-Z depth reconstruction + screen-space normal rejection,
// with zero decal mesh duplication!

struct GpuDecalCmd
{
    float4 invObbRow0;
    float4 invObbRow1;
    float4 invObbRow2;
    float4 albedoOpacity;     // xyz = linearRGB, w = opacity
    float4 emissiveRoughness; // xyz = hdrEmissive, w = roughnessOverride (< 0 keeps base)
    uint4 atlasAndFade;       // x = albedoTile, y = normalTile, z = blendMode, w = normalFadeCosBits
};

struct GpuDecalPassUniforms
{
    float4 camEyeFov;        // xyz = eye, w = fovTanHalf
    float4 camForwardAspect; // xyz = fwd, w = aspect
    float4 camRightSunInt;   // xyz = right, w = sunIntensity
    float4 camUpSkyInt;      // xyz = up, w = skyIntensity
    float4 sunDirPad;        // xyz = toSun
    uint4 counts;            // x = width, y = height, z = decalCount, w = bgraSwizzle | (atlasTilePx << 8)
};

[[vk::binding(0, 0)]]
StructuredBuffer<GpuDecalPassUniforms> gDecalUni;

[[vk::binding(1, 0)]]
StructuredBuffer<uint> gSceneDepthBits;

[[vk::binding(2, 0)]]
StructuredBuffer<GpuDecalCmd> gDecals;

[[vk::binding(3, 0)]]
Texture2D<float4> gPbrAtlas;

[[vk::binding(4, 0)]]
SamplerState gLinearSampler;

[[vk::binding(5, 0)]]
RWStructuredBuffer<uint> gFinalRgba;

float3 reconstructWorldPos(GpuDecalPassUniforms u, uint px, uint py, float camZ)
{
    float sx = ((float(px) + 0.5) / float(u.counts.x)) * 2.0 - 1.0;
    float sy = 1.0 - ((float(py) + 0.5) / float(u.counts.y)) * 2.0;
    return u.camEyeFov.xyz
        + u.camForwardAspect.xyz * camZ
        + u.camRightSunInt.xyz * (sx * u.camEyeFov.w * u.camForwardAspect.w * camZ)
        + u.camUpSkyInt.xyz * (sy * u.camEyeFov.w * camZ);
}

float4 sampleDecalAtlas(uint tileIdx, float2 uv, uint texW, uint tilePx)
{
    if (tileIdx == 0xFFFFFFFFu)
    {
        float2 d = uv * 2.0 - float2(1.0, 1.0);
        float r2 = dot(d, d);
        float radial = smoothstep(1.0, 0.18, r2);
        return float4(1.0, 1.0, 1.0, radial);
    }
    uint safeTile = max(tilePx, 16u);
    uint gridDim = max(texW / safeTile, 2u);
    float invGrid = 1.0 / float(gridDim);
    float pad = min(0.08 * invGrid, 1.0 / max(float(texW), 64.0));
    float2 inset = float2(pad, pad) + clamp(uv, float2(0.0, 0.0), float2(1.0, 1.0)) * max(invGrid - 2.0 * pad, 1e-4);
    float2 tileOrigin = float2(float(tileIdx % gridDim), float(tileIdx / gridDim)) * invGrid;
    return gPbrAtlas.SampleLevel(gLinearSampler, tileOrigin + inset, 0.0);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csProjectDbufferDecals(uint3 tid : SV_DispatchThreadID)
{
    GpuDecalPassUniforms u = gDecalUni[0];
    uint px = tid.x;
    uint py = tid.y;
    if (px >= u.counts.x || py >= u.counts.y || u.counts.z == 0u)
    {
        return;
    }

    uint flatIdx = py * u.counts.x + px;
    uint dBits = gSceneDepthBits[flatIdx];
    if (dBits == 0u)
    {
        return;
    }

    float camZ = 1.0 / max(asfloat(dBits), 1e-6);
    float3 worldPos = reconstructWorldPos(u, px, py, camZ);

    // Reconstruct geometric normal from neighbor Reverse-Z depth samples for grazing rejection.
    uint pxR = min(px + 1u, u.counts.x - 1u);
    uint pyD = min(py + 1u, u.counts.y - 1u);
    uint dR = gSceneDepthBits[py * u.counts.x + pxR];
    uint dD = gSceneDepthBits[pyD * u.counts.x + px];
    float3 surfN = -u.camForwardAspect.xyz;
    if (dR > 0u && dD > 0u && pxR != px && pyD != py)
    {
        float3 pR = reconstructWorldPos(u, pxR, py, 1.0 / max(asfloat(dR), 1e-6));
        float3 pD = reconstructWorldPos(u, px, pyD, 1.0 / max(asfloat(dD), 1e-6));
        float3 cr = cross(pD - worldPos, pR - worldPos);
        if (dot(cr, cr) > 1e-10)
        {
            surfN = normalize(cr);
            if (dot(surfN, -u.camForwardAspect.xyz) < 0.0)
            {
                surfN = -surfN;
            }
        }
    }

    uint texW = 64u;
    uint texH = 64u;
    gPbrAtlas.GetDimensions(texW, texH);
    uint tilePx = max((u.counts.w >> 8u) & 0xFFFFu, 32u);
    bool bgra = (u.counts.w & 1u) != 0u;

    uint packed = gFinalRgba[flatIdx];
    float3 srgb = bgra
        ? float3(float((packed >> 16u) & 0xFFu), float((packed >> 8u) & 0xFFu), float(packed & 0xFFu)) * (1.0 / 255.0)
        : float3(float(packed & 0xFFu), float((packed >> 8u) & 0xFFu), float((packed >> 16u) & 0xFFu)) * (1.0 / 255.0);
    float3 linearCol = srgb * srgb;

    uint decalCap = min(u.counts.z, 512u);
    for (uint di = 0u; di < decalCap; ++di)
    {
        GpuDecalCmd dc = gDecals[di];
        float3 obbPt = float3(
            dot(dc.invObbRow0.xyz, worldPos) + dc.invObbRow0.w,
            dot(dc.invObbRow1.xyz, worldPos) + dc.invObbRow1.w,
            dot(dc.invObbRow2.xyz, worldPos) + dc.invObbRow2.w
        );
        if (abs(obbPt.x) > 0.5 || abs(obbPt.y) > 0.5 || abs(obbPt.z) > 0.5)
        {
            continue;
        }

        float3 projAxis = normalize(dc.invObbRow2.xyz);
        float fadeCos = asfloat(dc.atlasAndFade.w);
        float angleFade = smoothstep(fadeCos, min(fadeCos + 0.25, 0.95), abs(dot(surfN, projAxis)));
        float boxFadeZ = smoothstep(0.5, 0.32, abs(obbPt.z));
        float2 decalUv = obbPt.xy + float2(0.5, 0.5);

        float4 samp = sampleDecalAtlas(dc.atlasAndFade.x, decalUv, texW, tilePx);
        float cov = clamp(samp.w * dc.albedoOpacity.w * angleFade * boxFadeZ, 0.0, 1.0);
        if (cov <= 0.003)
        {
            continue;
        }

        uint mode = dc.atlasAndFade.z;
        if (mode == 1u)
        {
            // Scorch / grime multiply decal
            float3 mulCol = clamp(samp.xyz * dc.albedoOpacity.xyz, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));
            linearCol = lerp(linearCol, linearCol * mulCol, cov);
        }
        else if (mode == 3u)
        {
            // Emissive plasma / lava crack decal
            linearCol += (samp.xyz * dc.albedoOpacity.xyz + dc.emissiveRoughness.xyz) * cov;
        }
        else
        {
            float sunNdotL = max(0.0, dot(surfN, normalize(u.sunDirPad.xyz)));
            float lightScale = clamp(u.camUpSkyInt.w * 0.35 + sunNdotL * u.camRightSunInt.w * 0.30, 0.12, 2.2);
            float3 litDecal = samp.xyz * dc.albedoOpacity.xyz * lightScale + dc.emissiveRoughness.xyz;
            if (dc.emissiveRoughness.w >= 0.0 && dc.emissiveRoughness.w < 0.25)
            {
                float3 halfV = normalize(normalize(u.sunDirPad.xyz) - u.camForwardAspect.xyz);
                float spec = pow(max(0.0, dot(surfN, halfV)), 48.0) * (1.0 - dc.emissiveRoughness.w * 3.5);
                litDecal += float3(1.0, 0.97, 0.92) * (spec * u.camRightSunInt.w * 0.35);
            }
            linearCol = lerp(linearCol, clamp(litDecal, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0)), cov);
        }
    }

    float3 outSrgb = sqrt(clamp(linearCol, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0)));
    uint r8 = uint(clamp(outSrgb.x * 255.0 + 0.5, 0.0, 255.0));
    uint g8 = uint(clamp(outSrgb.y * 255.0 + 0.5, 0.0, 255.0));
    uint b8 = uint(clamp(outSrgb.z * 255.0 + 0.5, 0.0, 255.0));
    gFinalRgba[flatIdx] = bgra
        ? (b8 | (g8 << 8u) | (r8 << 16u) | 0xFF000000u)
        : (r8 | (g8 << 8u) | (b8 << 16u) | 0xFF000000u);
}
