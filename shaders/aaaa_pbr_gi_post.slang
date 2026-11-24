// Monorok Engine v5.1 — Complete AAAA Real-Time Path/Hybrid Ray-Traced, Refractive Caustics,
// Multi-Bounce Mirror, Weather & Cinematic Post-Processing Pipeline
//
// Pass 1 (`csAaaaPrimaryReStirGiVolumetrics`):
//   - Sub-pixel Halton (2, 3) temporal camera jitter + hardware `RayQuery` primary visibility with UV alpha-cutout.
//   - High-resolution dynamic N×N PBR texture atlas sampling (configurable `tilePx`, e.g. 256×256).
//   - Multi-lobe Disney / glTF 2.0 BSDF: Multi-Scattering GGX Metallic-Roughness (Turquin energy compensation),
//     Dielectric Clearcoat (`clearcoat`, `clearcoatRoughness`), Charlie Microfiber Sheen (`sheenIntensity`),
//     Thin-Walled Subsurface Translucency (`subsurface`), AND True Ray-Traced Dielectric Glass Refraction
//     (entry + interior Beer-Lambert absorption + exit Snell refraction + Total Internal Reflection).
//   - Refractive Caustic Shadow Transmittance (`traceShadowTransmittance`): glass spheres, cubes, lenses, and
//     goblets focus bright tinted caustic hotspots inside their shadows on receivers & volumetric shafts!
//   - Multi-Light Weighted Reservoir Sampling (`ReSTIR DI`) over arbitrary `PointLight` and `SpotLight` emitters.
//   - Cosine-weighted Indirect GI `RayQuery` bounce + persistent 4096-cell World-Space `SHARC` Radiance Cache.
//   - 2-Bounce Hybrid GGX Glossy & Standing-Mirror Specular Reflections (`REN-H03`).
//   - Live Procedural GPU Weather System (`Clear`, `GoldenHour`, `VolumetricFog`, `HeavyRain` with animated
//     rippling puddles & 3D rain streaks, `Thunderstorm` lightning flashes, and `SnowBlizzard` accumulation & flakes).
//   - Ray-marched Volumetric Height Fog with Henyey-Greenstein phase, `RayQuery` Crepuscular Sun God-Rays,
//     and spotlight volumetric shafts (`REN-M08`).
//
// Pass 2 (`csAaaaSvgfTemporalAndCinematicPost`):
//   - 5×5 Edge-Stopping À-Trous Wavelet SVGF spatial filter + 3×3 YCoCg moments.
//   - True 3D Camera/World Motion-Vector Temporal Reprojection (`prevViewProj`) on double-buffered `gHistoryIn`/`Out`.
//   - Ping-pong GPU Auto-Exposure (`gExposureState`) + Circle-of-Confusion DoF + Motion Blur + Chromatic Aberration
//     + Soft-Knee Bloom + Vignette + selectable AgX Neutral / AgX Punchy / ACES Fitted + zero-copy RGBA8/BGRA8 output.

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
    uint4 countsAndFlags;         // x = width, y = height, z = lightCount | (frameIndex << 16), w = flags16 | (atlasTilePx << 16)
};

// Low 16 bits of `countsAndFlags.w`:
// bit 0 (1u):        cameraCutReset
// bit 1 (2u):        bgraSwapchainSwizzle
// bit 2 (4u):        enableRayTracedReflections
// bit 3 (8u):        enableVolumetricGodRays
// bit 4 (16u):       enableAutoExposure
// bit 5 (32u):       enableTaaJitter
// bits 6..8 (0..7):  weatherMode (0=Clear, 1=GoldenHour, 2=OvercastFog, 3=HeavyRain, 4=Thunderstorm, 5=SnowBlizzard)
// bits 9..15 (0..127): weatherIntensity7bit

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
    float4 baseColor;               // xyz = albedo / glass tint, w = opacity (< 0.98 with alphaCutoff==0 => Dielectric Glass!)
    float4 emissiveMetallic;        // xyz = emissive, w = metallic
    float4 roughUvCutoffCoat;       // x = roughness, y = uvScale, z = alphaCutoff, w = clearcoat
    float4 coatRoughSheenSubsurf;   // x = clearcoatRoughness, y = sheenRoughness, z = sheenIntensity, w = subsurface (or IOR when glass!)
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

float hash2d(float2 p)
{
    uint hx = uint(int(floor(p.x)) * 73856093);
    uint hy = uint(int(floor(p.y)) * 19349663);
    return float(pcgHash(hx ^ hy) & 0x00FFFFFFu) / 16777216.0;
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
    int3 qPos = int3(floor(worldPos * 0.5));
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

float lightningFlashEnvelope(float timeSec, uint weatherMode, float weatherInt)
{
    if (weatherMode != 4u || weatherInt <= 0.01)
    {
        return 0.0;
    }
    float cycle = timeSec * 0.42 - floor(timeSec * 0.42);
    float strikeA = exp(-pow((cycle - 0.12) * 55.0, 2.0));
    float strikeB = exp(-pow((cycle - 0.165) * 75.0, 2.0)) * 0.75;
    return (strikeA + strikeB) * weatherInt * 5.5;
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
    float cosTheta = clamp(dir.y, -1.0, 1.0);
    float rayleighT = pow(clamp(1.0 - max(0.0, cosTheta), 0.0, 1.0), 2.4);
    float sunElevation = clamp(toSun.y, -0.2, 1.0);
    float sunsetFactor = clamp(1.0 - sunElevation * 1.8, 0.0, 1.0);
    if (weatherMode == 1u)
    {
        sunsetFactor = max(sunsetFactor, 0.75 * weatherInt);
    }

    float3 zenithBase = lerp(float3(0.07, 0.20, 0.56), float3(0.09, 0.10, 0.26), sunsetFactor);
    float3 horizonBase = lerp(float3(0.46, 0.62, 0.86), float3(0.95, 0.44, 0.16), sunsetFactor);
    float3 groundBounce = float3(0.06, 0.055, 0.05) * max(0.0, -cosTheta);
    float3 sky = lerp(zenithBase, horizonBase, rayleighT) + groundBounce;

    float overcast = (weatherMode >= 2u) ? clamp(weatherInt * 0.85, 0.0, 0.92) : 0.0;
    float3 stormGrey = (weatherMode == 5u) ? float3(0.52, 0.58, 0.66) : float3(0.16, 0.19, 0.24);
    sky = lerp(sky, stormGrey * (0.65 + 0.35 * max(0.0, cosTheta)), overcast);

    float mu = max(0.0, dot(dir, toSun));
    float g = 0.76;
    float g2 = g * g;
    float miePhase = (1.0 - g2) / max(1e-4, 4.0 * PI * pow(1.0 + g2 - 2.0 * g * mu, 1.5));
    float sunVis = 1.0 - overcast * 0.88;
    sky += sunColor * min(miePhase * 0.18, 4.5) * (0.25 + 0.75 * sunVis);
    sky += sunColor * pow(mu, 512.0) * 14.0 * sunVis;

    float flash = lightningFlashEnvelope(timeSec, weatherMode, weatherInt);
    if (flash > 0.01)
    {
        sky += float3(0.70, 0.82, 1.0) * flash * max(0.15, cosTheta * 0.5 + 0.5);
    }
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

    float3 transContrib = float3(0.0, 0.0, 0.0);
    if (subsurface > 0.001)
    {
        float backLight = max(0.0, -rawNdl);
        float wrapLight = max(0.0, (rawNdl + 0.50) / 1.50);
        transContrib = albedo * (1.0 - metallic) * subsurface * (backLight * 0.55 + wrapLight * 0.30) / PI;
    }
    if (ndl <= 0.0)
    {
        return transContrib;
    }

    float3 h = normalize(vDir + lDir);
    float ndh = max(0.0, dot(n, h));
    float vdh = max(0.0, dot(vDir, h));

    float a = max(0.035, roughness * roughness);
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

    float fd90 = 0.5 + 2.0 * roughness * vdh * vdh;
    float lightScatter = 1.0 + (fd90 - 1.0) * pow(1.0 - ndl, 5.0);
    float viewScatter = 1.0 + (fd90 - 1.0) * pow(1.0 - ndv, 5.0);
    float3 kd = (float3(1.0, 1.0, 1.0) - fresnel) * (1.0 - metallic);
    float3 diff = kd * (albedo / PI) * lightScatter * viewScatter;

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
// Pass 1: Primary RT + Dielectric Refraction & Caustics + ReSTIR DI + GI + Weather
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

bool isDielectricGlass(GpuAaaaMaterial mat)
{
    return (mat.baseColor.w < 0.98) && (mat.roughUvCutoffCoat.z <= 0.0);
}

float resolveMaterialIor(GpuAaaaMaterial mat)
{
    float raw = mat.coatRoughSheenSubsurf.w;
    return (raw > 1.001) ? clamp(raw, 1.01, 2.65) : (1.0 + max(0.05, raw) * 1.4);
}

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

// Evaluates shadow visibility AND focused refractive caustics through dielectric glass spheres/cubes/lenses!
float3 traceShadowTransmittance(float3 origin, float3 dir, float tMax, uint texW, uint tilePx)
{
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = dir;
    ray.TMin = 0.015;
    ray.TMax = max(0.02, tMax);
    RayQuery<RAY_FLAG_NONE> rq;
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
    if (rq.CommittedStatus() != COMMITTED_TRIANGLE_HIT)
    {
        return float3(1.0, 1.0, 1.0);
    }

    uint hitInst = rq.CommittedInstanceID();
    GpuRtInstanceMeta cMeta = gInstances[hitInst];
    GpuAaaaMaterial cMat = gMaterials[cMeta.materialIndex];
    if (!isDielectricGlass(cMat))
    {
        return float3(0.0, 0.0, 0.0);
    }

    // Refractive Caustic Focusing: grazing rim rays bend away (dark shadow ring), while axial &
    // fluted rays converge into intense bright caustic hotspots proportional to `(IOR - 1)`!
    float3 cNorm = interpolateWorldNormal(hitInst, rq.CommittedPrimitiveIndex(), rq.CommittedTriangleBarycentrics());
    float ndL = abs(dot(cNorm, dir));
    float ior = resolveMaterialIor(cMat);
    float transmission = clamp(1.0 - cMat.baseColor.w, 0.05, 0.98);
    float smoothness = 1.0 - clamp(cMat.roughUvCutoffCoat.x, 0.0, 1.0);
    float focusPower = lerp(2.5, 9.5, clamp((ior - 1.0) * 0.95, 0.0, 1.0));
    float focusPeak = 2.2 + 7.2 * clamp(ior - 1.05, 0.0, 1.35) * smoothness;
    float rimShadow = smoothstep(0.32, 0.72, ndL) * 0.10;
    float causticGain = transmission * (0.015 + rimShadow + pow(ndL, focusPower) * focusPeak);
    float3 glassTint = lerp(float3(1.0, 0.96, 0.88), cMat.baseColor.xyz, 0.90);
    return glassTint * causticGain;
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

// Shades a reflected or refracted hit surface (supports checkerboard/textured albedo, sun + caustics,
// punctual/spot lights, and World-Space GI Radiance Cache!).
float3 shadeSecondaryHit(
    float3 hitPos,
    float3 inRayDir,
    uint instIdx,
    uint primIdx,
    float2 bary,
    float3 toSun,
    float3 sunColor,
    float sunScale,
    uint lightCount,
    uint texW,
    uint tilePx
)
{
    GpuRtInstanceMeta meta = gInstances[instIdx];
    GpuAaaaMaterial mat = gMaterials[meta.materialIndex];
    uint4 tri = gTriangles[meta.firstTriangle + primIdx];
    float b0 = 1.0 - bary.x - bary.y;
    GpuRtPackedVertex v0 = gVertices[tri.x];
    GpuRtPackedVertex v1 = gVertices[tri.y];
    GpuRtPackedVertex v2 = gVertices[tri.z];
    float2 uv = (float2(v0.u, v0.v) * b0 + float2(v1.u, v1.v) * bary.x + float2(v2.u, v2.v) * bary.y) * max(0.05, mat.roughUvCutoffCoat.y);
    float3 albedo = mat.baseColor.xyz * gPbrAtlas.SampleLevel(gLinearSampler, aaaaAtlasTileUv(mat.tiles.x, uv, texW, tilePx), 0.0).xyz;

    float3 nWorld = interpolateWorldNormal(instIdx, primIdx, bary);
    if (dot(nWorld, -inRayDir) < 0.0)
    {
        nWorld = -nWorld;
    }
    float rough = clamp(mat.roughUvCutoffCoat.x, 0.04, 1.0);
    float metal = clamp(mat.emissiveMetallic.w, 0.0, 1.0);
    float3 biasPos = hitPos + nWorld * 0.025;

    float3 hdr = mat.emissiveMetallic.xyz;
    if (sunScale > 0.001)
    {
        float3 sunTr = traceShadowTransmittance(biasPos, toSun, 180.0, texW, tilePx);
        float3 bsdf = evalDisneyMultiLobeBsdf(nWorld, -inRayDir, toSun, albedo, metal, rough, 0.0, 0.2, 0.0, 0.5, 0.0);
        hdr += bsdf * sunColor * sunScale * sunTr;
    }

    uint secLights = min(lightCount, 3u);
    for (uint li = 0u; li < secLights; ++li)
    {
        GpuAaaaPunctualLight lt = gLights[li];
        float3 lDir;
        float lDist;
        float3 liRad = evaluateLightAttenuation(lt, hitPos, lDir, lDist);
        if (dot(liRad, float3(1.0, 1.0, 1.0)) > 1e-4)
        {
            float3 lTr = (lt.outerRadiusShadowVol.z > 0.5 && lDist > 0.05)
                ? traceShadowTransmittance(biasPos, lDir, lDist - 0.03, texW, tilePx)
                : float3(1.0, 1.0, 1.0);
            float3 bsdf = evalDisneyMultiLobeBsdf(nWorld, -inRayDir, lDir, albedo, metal, rough, 0.0, 0.2, 0.0, 0.5, 0.0);
            hdr += bsdf * liRad * lTr;
        }
    }

    uint rCell = hashRadianceCell(hitPos, nWorld);
    float4 rCached = gRadianceCache[rCell];
    float3 amb = (rCached.w > 0.5) ? rCached.xyz * 0.55 : float3(0.14, 0.17, 0.22);
    hdr += albedo * (1.0 - metal) * amb;
    return hdr;
}

float3 evalWeatherParticles(
    float3 camEye,
    float3 rayDir,
    float maxDist,
    float timeSec,
    uint weatherMode,
    float weatherInt,
    float3 lightTint
)
{
    if ((weatherMode != 3u && weatherMode != 4u && weatherMode != 5u) || weatherInt <= 0.01)
    {
        return float3(0.0, 0.0, 0.0);
    }
    float3 accum = float3(0.0, 0.0, 0.0);
    bool isSnow = (weatherMode == 5u);

    [unroll]
    for (uint layer = 0u; layer < 3u; ++layer)
    {
        float layerDepth = 2.8 + float(layer) * 3.4;
        if (layerDepth < maxDist)
        {
            float3 samplePt = camEye + rayDir * layerDepth;
            if (isSnow)
            {
                float2 snowGrid = float2(
                    samplePt.x * 3.2 + sin(timeSec * 1.4 + float(layer) * 2.1 + samplePt.y * 0.8) * 0.9,
                    samplePt.y * 3.2 + timeSec * (2.2 + float(layer) * 0.4) + samplePt.z * 1.7
                );
                float2 cell = floor(snowGrid);
                float2 local = snowGrid - cell - float2(0.5, 0.5);
                float rnd = hash2d(cell + float2(float(layer) * 19.0, 7.0));
                if (rnd > (1.0 - 0.22 * weatherInt))
                {
                    float flake = exp(-dot(local, local) * 28.0);
                    accum += lightTint * (flake * 0.45 * weatherInt);
                }
            }
            else
            {
                // Streaking wind-slanted 3D rain sheets.
                float2 rainGrid = float2(
                    (samplePt.x + samplePt.z * 0.73 + samplePt.y * 0.12) * 14.0,
                    samplePt.y * 1.6 + timeSec * (16.0 + float(layer) * 3.0)
                );
                float2 cell = floor(rainGrid);
                float2 local = rainGrid - cell;
                float rnd = hash2d(cell + float2(float(layer) * 31.0, 13.0));
                if (rnd > (1.0 - 0.18 * weatherInt))
                {
                    float streakX = exp(-pow((local.x - 0.5) * 11.0, 2.0));
                    float streakY = smoothstep(0.0, 0.25, local.y) * smoothstep(1.0, 0.55, local.y);
                    accum += lightTint * (streakX * streakY * 0.28 * weatherInt);
                }
            }
        }
    }
    return accum;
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
    uint weatherMode = (flags >> 6u) & 7u;
    float weatherInt = float((flags >> 9u) & 0x7Fu) / 127.0;
    uint tilePx = max(32u, u.countsAndFlags.w >> 16u);
    float timeSec = u.cameraUpTime.w;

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
    float lightningFlash = lightningFlashEnvelope(timeSec, weatherMode, weatherInt);
    float overcastSunDamp = (weatherMode >= 2u) ? (1.0 - weatherInt * 0.72) : 1.0;
    float sunScale = max(0.0, u.sunDirLux.w * overcastSunDamp + lightningFlash * 0.8);
    float3 sunColor = lerp(
        u.sunColorFogDensity.xyz,
        float3(0.75, 0.86, 1.0),
        clamp(lightningFlash * 0.3, 0.0, 0.85)
    );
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

        float3 nGeom = interpolateWorldNormal(instIdx, primIdx, bary);
        bool frontFace = dot(nGeom, -rayDir) >= 0.0;
        if (!frontFace)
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
        float roughness = clamp(mat.roughUvCutoffCoat.x * (0.5 + mrTex.y), 0.03, 1.0);
        float metallic = clamp(mat.emissiveMetallic.w * (0.5 + mrTex.z), 0.0, 1.0);
        float clearcoat = clamp(mat.roughUvCutoffCoat.w, 0.0, 1.0);
        float clearcoatRough = clamp(mat.coatRoughSheenSubsurf.x, 0.03, 1.0);
        float sheenRough = clamp(mat.coatRoughSheenSubsurf.y, 0.07, 1.0);
        float sheenInt = max(0.0, mat.coatRoughSheenSubsurf.z);
        float subsurf = isDielectricGlass(mat) ? 0.0 : clamp(mat.coatRoughSheenSubsurf.w, 0.0, 1.0);

        float3 refUp = (abs(nGeom.y) < 0.98) ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
        float3 tangent = normalize(cross(refUp, nGeom));
        float3 bitangent = cross(nGeom, tangent);
        float3 tsNormal = normalize(normalTex.xyz * 2.0 - float3(1.0, 1.0, 1.0));
        float3 nWorld = normalize(tangent * (tsNormal.x * 0.45) + bitangent * (tsNormal.y * 0.45) + nGeom * max(0.25, tsNormal.z));

        // Live Weather Surface Response: Rain Wetness/Rippling Puddles & Snow Accumulation!
        if ((weatherMode == 3u || weatherMode == 4u) && weatherInt > 0.01 && !isDielectricGlass(mat))
        {
            float wetness = weatherInt * clamp(nGeom.y * 0.8 + 0.35, 0.0, 1.0);
            albedo *= lerp(1.0, 0.58, wetness * (1.0 - metallic));
            clearcoat = max(clearcoat, wetness * 0.94);
            clearcoatRough = min(clearcoatRough, lerp(0.18, 0.035, wetness));
            roughness = lerp(roughness, 0.08, wetness * 0.72);
            if (nGeom.y > 0.82)
            {
                // Animated concentric raindrop ripples across wet horizontal puddles!
                float2 pCell = floor(hitPos.xz * 2.5);
                float2 pLocal = hitPos.xz * 2.5 - pCell - float2(0.5, 0.5);
                float phase = hash2d(pCell) * 6.28318;
                float rDist = length(pLocal);
                float wave = sin(rDist * 34.0 - timeSec * 14.0 + phase) * exp(-rDist * 5.0) * weatherInt * 0.14;
                float2 rGrad = (rDist > 1e-3) ? (pLocal / rDist) * wave : float2(0.0, 0.0);
                nWorld = normalize(float3(rGrad.x, 1.0, rGrad.y));
            }
        }
        else if (weatherMode == 5u && weatherInt > 0.01 && !isDielectricGlass(mat))
        {
            float snowMask = smoothstep(0.38, 0.82, nWorld.y) * weatherInt;
            albedo = lerp(albedo, float3(0.93, 0.96, 1.0), snowMask);
            metallic = lerp(metallic, 0.0, snowMask);
            roughness = lerp(roughness, 0.58, snowMask);
            sheenInt = max(sheenInt, 0.45 * snowMask);
            subsurf = max(subsurf, 0.35 * snowMask);
        }

        outNormal = nWorld;
        outRough = roughness;
        float3 rayOriginBias = hitPos + nGeom * 0.025;

        // ====================================================================
        // Branch A: True Ray-Traced Dielectric Glass / Water / Crystal (`IOR`)
        // ====================================================================
        if (isDielectricGlass(mat))
        {
            float ior = resolveMaterialIor(mat);
            float f0Scalar = pow((ior - 1.0) / (ior + 1.0), 2.0);
            float cosI = max(0.0, dot(nWorld, -rayDir));
            float fresnel = clamp(f0Scalar + (1.0 - f0Scalar) * pow(1.0 - cosI, 5.0), 0.02, 1.0);

            // 1. Fresnel Surface Reflection Ray (`RAY_FLAG_FORCE_OPAQUE` commits non-opaque BLAS triangles!).
            float3 reflDir = reflect(rayDir, nWorld);
            RayDesc gReflRay;
            gReflRay.Origin = rayOriginBias;
            gReflRay.Direction = reflDir;
            gReflRay.TMin = 0.02;
            gReflRay.TMax = 140.0;
            RayQuery<RAY_FLAG_FORCE_OPAQUE> rqGRefl;
            rqGRefl.TraceRayInline(gSceneTlas, RAY_FLAG_FORCE_OPAQUE, 0xFFu, gReflRay);
            while (rqGRefl.Proceed()) {}
            float3 reflRadiance = (rqGRefl.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
                ? shadeSecondaryHit(
                    rayOriginBias + reflDir * rqGRefl.CommittedRayT(),
                    reflDir,
                    rqGRefl.CommittedInstanceID(),
                    rqGRefl.CommittedPrimitiveIndex(),
                    rqGRefl.CommittedTriangleBarycentrics(),
                    toSun, sunColor, sunScale, lightCount, texW, tilePx
                )
                : evalPhysicalSky(reflDir, toSun, sunColor, skyIntensity, weatherMode, weatherInt, timeSec);

            // 2. Entry Snell Refraction + Interior Absorption + Exit Snell Refraction!
            float2 roughJit = float2(rand01(rngSeed) - 0.5, rand01(rngSeed) - 0.5) * (roughness * roughness * 0.35);
            float3 nMicro = normalize(nWorld + tangent * roughJit.x + bitangent * roughJit.y);
            float3 refrDir1 = refract(rayDir, nMicro, 1.0 / ior);
            if (dot(refrDir1, refrDir1) < 1e-4)
            {
                refrDir1 = reflDir;
            }
            else
            {
                refrDir1 = normalize(refrDir1);
            }

            RayDesc insideRay;
            insideRay.Origin = hitPos - nGeom * 0.018;
            insideRay.Direction = refrDir1;
            insideRay.TMin = 0.015;
            insideRay.TMax = 30.0;
            RayQuery<RAY_FLAG_FORCE_OPAQUE> rqInside;
            rqInside.TraceRayInline(gSceneTlas, RAY_FLAG_FORCE_OPAQUE, 0xFFu, insideRay);
            while (rqInside.Proceed()) {}

            float3 exitOrigin = insideRay.Origin;
            float3 exitDir = refrDir1;
            float3 beerAbsorption = float3(1.0, 1.0, 1.0);

            if (rqInside.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
            {
                float tInside = rqInside.CommittedRayT();
                float3 exitPos = insideRay.Origin + refrDir1 * tInside;
                uint exitInst = rqInside.CommittedInstanceID();
                GpuAaaaMaterial exitMat = gMaterials[gInstances[exitInst].materialIndex];
                if (isDielectricGlass(exitMat))
                {
                    float3 sigmaA = (float3(1.0, 1.0, 1.0) - clamp(albedo, float3(0.02, 0.02, 0.02), float3(1.0, 1.0, 1.0))) * 1.65;
                    beerAbsorption = exp(-sigmaA * min(tInside, 6.0));
                    float3 nExit = interpolateWorldNormal(exitInst, rqInside.CommittedPrimitiveIndex(), rqInside.CommittedTriangleBarycentrics());
                    if (dot(nExit, refrDir1) < 0.0)
                    {
                        nExit = -nExit; // Outward normal (`dot(nExit, refrDir1) > 0`)
                    }
                    float3 candExit = refract(refrDir1, -nExit, ior);
                    exitDir = (dot(candExit, candExit) < 1e-4) ? reflect(refrDir1, -nExit) : normalize(candExit);
                    exitOrigin = exitPos + exitDir * 0.025;
                }
            }

            RayDesc transRay;
            transRay.Origin = exitOrigin;
            transRay.Direction = exitDir;
            transRay.TMin = 0.015;
            transRay.TMax = 220.0;
            RayQuery<RAY_FLAG_FORCE_OPAQUE> rqTrans;
            rqTrans.TraceRayInline(gSceneTlas, RAY_FLAG_FORCE_OPAQUE, 0xFFu, transRay);
            while (rqTrans.Proceed()) {}

            float3 transRadiance = float3(0.0, 0.0, 0.0);
            if (rqTrans.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
            {
                uint trInst = rqTrans.CommittedInstanceID();
                uint trPrim = rqTrans.CommittedPrimitiveIndex();
                float2 trBary = rqTrans.CommittedTriangleBarycentrics();
                float3 trPos = exitOrigin + exitDir * rqTrans.CommittedRayT();
                GpuAaaaMaterial trMat = gMaterials[gInstances[trInst].materialIndex];
                if (isDielectricGlass(trMat))
                {
                    // Second nested glass object (e.g. twin spheres / candle inside glass box!): refract through cleanly!
                    float3 n2 = interpolateWorldNormal(trInst, trPrim, trBary);
                    float3 passDir = refract(exitDir, (dot(n2, -exitDir) >= 0.0) ? n2 : -n2, 1.0 / resolveMaterialIor(trMat));
                    passDir = (dot(passDir, passDir) < 1e-4) ? exitDir : normalize(passDir);
                    RayDesc passRay;
                    passRay.Origin = trPos + passDir * 0.04;
                    passRay.Direction = passDir;
                    passRay.TMin = 0.02;
                    passRay.TMax = 180.0;
                    RayQuery<RAY_FLAG_FORCE_OPAQUE> rqPass;
                    rqPass.TraceRayInline(gSceneTlas, RAY_FLAG_FORCE_OPAQUE, 0xFFu, passRay);
                    while (rqPass.Proceed()) {}
                    if (rqPass.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
                    {
                        uint pInst = rqPass.CommittedInstanceID();
                        GpuAaaaMaterial pMat = gMaterials[gInstances[pInst].materialIndex];
                        if (isDielectricGlass(pMat))
                        {
                            // Exit back wall of the second glass object (e.g. glass display box!).
                            float3 pExit = passRay.Origin + passDir * rqPass.CommittedRayT();
                            RayDesc passRay2;
                            passRay2.Origin = pExit + passDir * 0.04;
                            passRay2.Direction = passDir;
                            passRay2.TMin = 0.02;
                            passRay2.TMax = 180.0;
                            RayQuery<RAY_FLAG_FORCE_OPAQUE> rqPass2;
                            rqPass2.TraceRayInline(gSceneTlas, RAY_FLAG_FORCE_OPAQUE, 0xFFu, passRay2);
                            while (rqPass2.Proceed()) {}
                            transRadiance = (rqPass2.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
                                ? shadeSecondaryHit(
                                    passRay2.Origin + passDir * rqPass2.CommittedRayT(),
                                    passDir,
                                    rqPass2.CommittedInstanceID(),
                                    rqPass2.CommittedPrimitiveIndex(),
                                    rqPass2.CommittedTriangleBarycentrics(),
                                    toSun, sunColor, sunScale, lightCount, texW, tilePx
                                )
                                : evalPhysicalSky(passDir, toSun, sunColor, skyIntensity, weatherMode, weatherInt, timeSec);
                        }
                        else
                        {
                            transRadiance = shadeSecondaryHit(
                                passRay.Origin + passDir * rqPass.CommittedRayT(),
                                passDir,
                                pInst,
                                rqPass.CommittedPrimitiveIndex(),
                                rqPass.CommittedTriangleBarycentrics(),
                                toSun, sunColor, sunScale, lightCount, texW, tilePx
                            );
                        }
                        transRadiance *= lerp(float3(1.0, 1.0, 1.0), trMat.baseColor.xyz, 0.72);
                    }
                    else
                    {
                        transRadiance = evalPhysicalSky(passDir, toSun, sunColor, skyIntensity, weatherMode, weatherInt, timeSec);
                    }
                }
                else
                {
                    transRadiance = shadeSecondaryHit(
                        trPos, exitDir, trInst, trPrim, trBary,
                        toSun, sunColor, sunScale, lightCount, texW, tilePx
                    );
                }
            }
            else
            {
                transRadiance = evalPhysicalSky(exitDir, toSun, sunColor, skyIntensity, weatherMode, weatherInt, timeSec);
            }

            // Crisp solar & punctual specular glints on glass surface.
            float3 glassSpec = evalDisneyMultiLobeBsdf(
                nWorld, -rayDir, toSun, float3(1.0, 1.0, 1.0), 0.0, max(0.035, roughness),
                1.0, max(0.035, roughness), 0.0, 0.5, 0.0
            ) * sunColor * sunScale;

            float transmissionWeight = clamp(1.0 - mat.baseColor.w, 0.0, 1.0);
            finalRadiance = reflRadiance * fresnel
                + transRadiance * beerAbsorption * (1.0 - fresnel) * transmissionWeight
                + albedo * (1.0 - transmissionWeight) * 0.25
                + glassSpec
                + mat.emissiveMetallic.xyz;
            outRough = max(0.03, roughness * 0.5);
        }
        else
        {
            // ================================================================
            // Branch B: Opaque / Clearcoat / Sheen / Subsurface / Mirror Surface
            // ================================================================
            float3 directHdr = float3(0.0, 0.0, 0.0);
            if (sunScale > 0.001)
            {
                float2 diskJit = float2(rand01(rngSeed) - 0.5, rand01(rngSeed) - 0.5) * 0.010;
                float3 sunRayDir = normalize(toSun + tangent * diskJit.x + bitangent * diskJit.y);
                float3 sunTrans = traceShadowTransmittance(rayOriginBias, sunRayDir, 220.0, texW, tilePx);
                float3 sunBsdf = evalDisneyMultiLobeBsdf(
                    nWorld, -rayDir, toSun, albedo, metallic, roughness,
                    clearcoat, clearcoatRough, sheenInt, sheenRough, subsurf
                );
                directHdr += sunBsdf * sunColor * sunScale * (sunTrans * 0.97 + float3(0.03, 0.03, 0.03));
            }

            if (lightCount > 0u)
            {
                if (lightCount <= 6u)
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
                            float3 visTr = float3(1.0, 1.0, 1.0);
                            if (lt.outerRadiusShadowVol.z > 0.5 && lDist > 0.04)
                            {
                                float srcRad = lt.outerRadiusShadowVol.y;
                                float3 jDir = normalize(lDir + (tangent * (rand01(rngSeed) - 0.5) + bitangent * (rand01(rngSeed) - 0.5)) * (srcRad / max(lDist, 0.25)));
                                visTr = traceShadowTransmittance(rayOriginBias, jDir, lDist - 0.03, texW, tilePx);
                            }
                            directHdr += bsdf * liRad * visTr;
                        }
                    }
                }
                else
                {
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
                        float3 visTr = float3(1.0, 1.0, 1.0);
                        if (winLt.outerRadiusShadowVol.z > 0.5 && winDist > 0.04)
                        {
                            visTr = traceShadowTransmittance(rayOriginBias, toWin / winDist, winDist - 0.03, texW, tilePx);
                        }
                        float normFactor = (candCount == lightCount) ? 1.0 : (1.0 / float(candCount));
                        float restirW = (weightSum * normFactor) / max(chosenPdf, 1e-5);
                        directHdr += chosenUnshadowed * visTr * min(restirW, 8.0);
                    }
                }
            }

            // Cosine-Weighted Indirect GI Bounce + Persistent World-Space `SHARC` Radiance Cache.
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
                uint bInst = rqGi.CommittedInstanceID();
                GpuRtInstanceMeta bMeta = gInstances[bInst];
                GpuAaaaMaterial bMat = gMaterials[bMeta.materialIndex];
                float3 bnWorld = interpolateWorldNormal(bInst, rqGi.CommittedPrimitiveIndex(), rqGi.CommittedTriangleBarycentrics());
                uint bCell = hashRadianceCell(bouncePos, bnWorld);
                float4 cachedBounce = gRadianceCache[bCell];
                float3 bounceDirect = bMat.emissiveMetallic.xyz + bMat.baseColor.xyz * max(0.0, dot(bnWorld, toSun)) * sunColor * (sunScale * 0.25);
                giIrradiance = (cachedBounce.w > 0.5) ? lerp(bounceDirect, cachedBounce.xyz, 0.78) : bounceDirect;
            }
            else
            {
                giIrradiance = evalPhysicalSky(giDir, toSun, sunColor, skyIntensity, weatherMode, weatherInt, timeSec) * 0.55;
            }

            uint primaryCell = hashRadianceCell(hitPos, nWorld);
            float4 prevCache = gRadianceCache[primaryCell];
            float3 blendedIrr = (prevCache.w > 0.5) ? lerp(giIrradiance, prevCache.xyz, 0.35) : giIrradiance;
            float3 indirectDiffuse = albedo * (1.0 - metallic) * blendedIrr;

            if (((px + frameIdx) & 3u) == 0u && ((py + (frameIdx >> 2u)) & 3u) == 0u)
            {
                float3 surfaceExitant = min(directHdr + mat.emissiveMetallic.xyz + indirectDiffuse * 0.5, float3(16.0, 16.0, 16.0));
                float3 nextCache = (prevCache.w > 0.5) ? lerp(prevCache.xyz, surfaceExitant, 0.18) : surfaceExitant;
                gRadianceCache[primaryCell] = float4(nextCache, 1.0);
            }

            // 2-Bounce Hybrid Ray-Traced Glossy & Standing-Mirror Specular Reflections (`REN-H03`).
            float3 indirectSpec = float3(0.0, 0.0, 0.0);
            float effSpecRough = (clearcoat > 0.25) ? min(roughness, clearcoatRough) : roughness;
            if ((flags & 4u) != 0u && (effSpecRough < 0.68 || metallic > 0.15 || clearcoat > 0.1))
            {
                float2 rJit = float2(rand01(rngSeed) - 0.5, rand01(rngSeed) - 0.5) * (effSpecRough * effSpecRough * 0.60);
                float3 hRefl = normalize(nWorld + tangent * rJit.x + bitangent * rJit.y);
                float3 reflDir = reflect(rayDir, hRefl);
                if (dot(reflDir, nGeom) > 0.01)
                {
                    RayDesc reflRay;
                    reflRay.Origin = rayOriginBias;
                    reflRay.Direction = reflDir;
                    reflRay.TMin = 0.02;
                    reflRay.TMax = 120.0;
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
                        uint rInst = rqRefl.CommittedInstanceID();
                        uint rPrim = rqRefl.CommittedPrimitiveIndex();
                        float2 rBary = rqRefl.CommittedTriangleBarycentrics();
                        float3 rPos = rayOriginBias + reflDir * rqRefl.CommittedRayT();
                        GpuAaaaMaterial rMat = gMaterials[gInstances[rInst].materialIndex];

                        // Multi-bounce standing-mirror recursion (up to 4 bounces for Infinite Mirror Corridors!)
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
                                rqM.TraceRayInline(gSceneTlas, RAY_FLAG_FORCE_OPAQUE, 0xFFu, mRay);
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
                                GpuAaaaMaterial nextMat = gMaterials[gInstances[nextInst].materialIndex];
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
                                    mirrorAccum += mirrorThroughput * shadeSecondaryHit(
                                        nextPos, nextDir, nextInst, nextPrim, nextBary,
                                        toSun, sunColor, sunScale, lightCount, texW, tilePx
                                    );
                                    break;
                                }
                            }
                            reflLi = mirrorAccum;
                        }
                        else
                        {
                            reflLi = shadeSecondaryHit(
                                rPos, reflDir, rInst, rPrim, rBary,
                                toSun, sunColor, sunScale, lightCount, texW, tilePx
                            );
                        }
                    }
                    else
                    {
                        reflLi = evalPhysicalSky(reflDir, toSun, sunColor, skyIntensity, weatherMode, weatherInt, timeSec);
                    }

                    float ndv = max(0.0, dot(nWorld, -rayDir));
                    float3 f0 = lerp(float3(0.04, 0.04, 0.04), albedo, metallic);
                    float3 fEnv = f0 + (max(float3(1.0 - effSpecRough, 1.0 - effSpecRough, 1.0 - effSpecRough), f0) - f0) * pow(1.0 - ndv, 5.0);
                    float coatBoost = clearcoat * (0.04 + 0.96 * pow(1.0 - ndv, 5.0));
                    indirectSpec = reflLi * (fEnv * (1.0 - effSpecRough * 0.62) + float3(coatBoost, coatBoost, coatBoost));
                }
            }

            finalRadiance = directHdr + indirectDiffuse + indirectSpec + mat.emissiveMetallic.xyz;

            if (mat.tiles.w != 0u)
            {
                float rim = pow(1.0 - max(0.0, dot(nWorld, -rayDir)), 2.2);
                finalRadiance += float3(2.1, 1.45, 0.25) * (0.25 + rim);
            }
        }
    }
    else
    {
        finalRadiance = evalPhysicalSky(rayDir, toSun, sunColor, skyIntensity, weatherMode, weatherInt, timeSec);
    }

    // Ray-Marched Volumetric Height Fog, Spotlight Beams & Crepuscular Caustic God-Rays (`REN-M08`).
    float fogDensity = u.sunColorFogDensity.w;
    if (weatherMode >= 2u)
    {
        fogDensity = max(fogDensity, 0.012 * weatherInt);
    }
    if (fogDensity > 1e-5)
    {
        float heightFalloff = max(0.005, u.fogParams.x);
        float phaseG = clamp(u.fogParams.y, -0.9, 0.9);
        float godRayScale = max(0.0, u.fogParams.z);
        float marchMax = min(hitDist, 42.0);
        const uint STEPS = (fogDensity >= 0.010) ? 12u : 5u;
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

                float3 sunVisTr = float3(1.0, 1.0, 1.0);
                if ((flags & 8u) != 0u && godRayScale > 0.01 && sunScale > 0.01)
                {
                    sunVisTr = traceShadowTransmittance(samplePos, toSun, 120.0, texW, tilePx);
                }
                float3 inScatter = sunColor * sunVisTr * (sunScale * sunPhase * godRayScale)
                    + float3(0.16, 0.22, 0.34) * (skyIntensity * 0.25);

                uint volLights = min(lightCount, 3u);
                for (uint vli = 0u; vli < volLights; ++vli)
                {
                    GpuAaaaPunctualLight vlt = gLights[vli];
                    if (vlt.outerRadiusShadowVol.w > 0.01)
                    {
                        float3 vlDir;
                        float vlDist;
                        float3 vlRad = evaluateLightAttenuation(vlt, samplePos, vlDir, vlDist);
                        if (dot(vlRad, float3(1.0, 1.0, 1.0)) > 1e-4)
                        {
                            float3 vlTr = ((flags & 8u) != 0u && vlt.outerRadiusShadowVol.z > 0.5 && vlDist > 0.05)
                                ? traceShadowTransmittance(samplePos, vlDir, vlDist - 0.03, texW, tilePx)
                                : float3(1.0, 1.0, 1.0);
                            float spotPhase = 0.45 + hgPhaseFunction(dot(rayDir, vlDir), phaseG * 0.65) * 6.0;
                            inScatter += vlRad * vlTr * (spotPhase * vlt.outerRadiusShadowVol.w);
                        }
                    }
                }

                fogScatter += transmittance * (1.0 - stepTrans) * inScatter;
                transmittance *= stepTrans;
            }
        }
        finalRadiance = finalRadiance * transmittance + fogScatter;
    }

    // Add 3D Camera-Space Rain Streaks or Blizzard Snowflakes!
    float3 weatherLightTint = float3(0.55, 0.64, 0.78) * skyIntensity + sunColor * (sunScale * 0.18);
    finalRadiance += evalWeatherParticles(camEye, rayDir, hitDist, timeSec, weatherMode, weatherInt, weatherLightTint);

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
