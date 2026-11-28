// Monorok Engine v10.0 — DirectX 12 Ultimate SM 6.6 DXIL + DXR 1.1 AAAA Ray-Tracing Pipeline
// (`SPEC.md GPU-002, REN-H02..REN-H06`): Primary Visibility + Cook-Torrance GGX PBR +
// DXR Shadow Rays (Sun & Punctual/Spot Lights) + Cosine-Hemisphere GI Bounce +
// Exponential/Linear Fog + Stylized Art Modes + Color Grading + AgX Tonemap!

struct GpuAaaaFrameUniforms
{
    column_major float4x4 viewProj;
    column_major float4x4 prevViewProj;
    float4 cameraEyeFov;
    float4 cameraForwardAspect;
    float4 cameraRightExposure;
    float4 cameraUpTime;
    float4 sunDirLux;
    float4 sunColorFogDensity;
    float4 fogParams;
    float4 postParams0;
    float4 postParams1;
    float4 fogColorStart;
    float4 colorGradeParams;
    float4 skyParams0;
    float4 skyTintCloudsRot;
    float4 cloudsColorAlpha;
    float4 cloudsOffsetPad;
    float4 ppeColorBaseGray;
    float4 ppeColorGrayDualityH;
    float4 ppeColorAddDualityV;
    float4 ppeNoiseBlur;
    uint4 countsAndFlags;
};

struct GpuRtPackedVertex
{
    float3 position;
    float u;
    float3 normal;
    float v;
    float3 prevPosition;
    float pad0;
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

struct GpuAaaaMaterial
{
    float4 baseColor;
    float4 emissiveMetallic;
    float4 roughUvCutoffCoat;
    float4 coatRoughSheenSubsurf;
    uint4 tiles;
    uint4 splatDetailTiles;
    float4 splatParams;
};

struct GpuAaaaPunctualLight
{
    float4 posRange;
    float4 colorIntensity;
    float4 dirInnerCos;
    float4 outerRadiusShadowVol;
};

ConstantBuffer<GpuAaaaFrameUniforms> gUni : register(b0);
RaytracingAccelerationStructure gDxrTlas : register(t0);
StructuredBuffer<GpuRtPackedVertex> gVertices : register(t1);
StructuredBuffer<uint3> gTriangles : register(t2);
StructuredBuffer<GpuRtInstanceMeta> gInstances : register(t3);
StructuredBuffer<GpuAaaaMaterial> gMaterials : register(t4);
StructuredBuffer<GpuAaaaPunctualLight> gLights : register(t5);
StructuredBuffer<uint> gPbrAtlasTexels : register(t6);
StructuredBuffer<uint> gUiHiResTexels : register(t7);
StructuredBuffer<float4> gHistoryIn : register(t8);
RWStructuredBuffer<uint> gFinalRgba : register(u0);
RWStructuredBuffer<float4> gHistoryOut : register(u1);

groupshared float4 sTileHdrDepth[8][8];

static const float PI = 3.14159265359;
static const uint DX12_PBR_GRID_DIM = 16u;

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

float dx12ValueNoise2D(float2 p)
{
    int2 ip = int2(floor(p));
    float2 f = frac(p);
    f = f * f * (3.0 - 2.0 * f);
    uint hx0 = uint(ip.x);
    uint hx1 = uint(ip.x + 1);
    uint hy0 = uint(ip.y) * 4099u;
    uint hy1 = uint(ip.y + 1) * 4099u;
    float v00 = float(pcgHash(hx0 ^ hy0) & 0xFFFFu) / 65535.0;
    float v10 = float(pcgHash(hx1 ^ hy0) & 0xFFFFu) / 65535.0;
    float v01 = float(pcgHash(hx0 ^ hy1) & 0xFFFFu) / 65535.0;
    float v11 = float(pcgHash(hx1 ^ hy1) & 0xFFFFu) / 65535.0;
    return lerp(lerp(v00, v10, f.x), lerp(v01, v11, f.x), f.y);
}

float4 unpackRgba8Unorm(uint packed)
{
    return float4(
        float(packed & 255u),
        float((packed >> 8u) & 255u),
        float((packed >> 16u) & 255u),
        float((packed >> 24u) & 255u)) * (1.0 / 255.0);
}

float4 sampleDx12PbrTile(uint tileIdx, float2 uv, uint tilePx)
{
    uint safeTilePx = max(16u, tilePx);
    uint atlasW = safeTilePx * DX12_PBR_GRID_DIM;
    uint clampedTile = tileIdx % (DX12_PBR_GRID_DIM * DX12_PBR_GRID_DIM);
    uint tx = clampedTile % DX12_PBR_GRID_DIM;
    uint ty = clampedTile / DX12_PBR_GRID_DIM;
    float2 fuv = frac(uv);
    float pxX = float(tx * safeTilePx) + clamp(fuv.x * float(safeTilePx) - 0.5, 0.0, float(safeTilePx - 1u));
    float pxY = float(ty * safeTilePx) + clamp(fuv.y * float(safeTilePx) - 0.5, 0.0, float(safeTilePx - 1u));
    uint x0 = uint(floor(pxX));
    uint y0 = uint(floor(pxY));
    uint x1 = min(x0 + 1u, (tx + 1u) * safeTilePx - 1u);
    uint y1 = min(y0 + 1u, (ty + 1u) * safeTilePx - 1u);
    float wx = frac(pxX);
    float wy = frac(pxY);
    float4 c00 = unpackRgba8Unorm(gPbrAtlasTexels[y0 * atlasW + x0]);
    float4 c10 = unpackRgba8Unorm(gPbrAtlasTexels[y0 * atlasW + x1]);
    float4 c01 = unpackRgba8Unorm(gPbrAtlasTexels[y1 * atlasW + x0]);
    float4 c11 = unpackRgba8Unorm(gPbrAtlasTexels[y1 * atlasW + x1]);
    return lerp(lerp(c00, c10, wx), lerp(c01, c11, wx), wy);
}

float4 sampleDx12PbrTileAniso(
    uint tileIdx,
    float2 uv,
    float2 majorAxisUv,
    uint tilePx)
{
    float spanLen = length(majorAxisUv);
    if (spanLen < (0.75 / float(max(16u, tilePx))))
    {
        return sampleDx12PbrTile(tileIdx, uv, tilePx);
    }
    float2 stepUv = majorAxisUv * 0.25;
    return 0.25 * (
        sampleDx12PbrTile(tileIdx, uv - stepUv * 1.5, tilePx) +
        sampleDx12PbrTile(tileIdx, uv - stepUv * 0.5, tilePx) +
        sampleDx12PbrTile(tileIdx, uv + stepUv * 0.5, tilePx) +
        sampleDx12PbrTile(tileIdx, uv + stepUv * 1.5, tilePx));
}

float3 evalSky(float3 dir, float3 toSun, float3 sunColor, float skyIntensity)
{
    float cosTheta = clamp(dir.y, -1.0, 1.0);
    float t = pow(clamp(1.0 - max(0.0, cosTheta), 0.0, 1.0), 2.4);
    float3 sky = lerp(float3(0.07, 0.20, 0.56), float3(0.46, 0.62, 0.86), t) * max(skyIntensity, 0.1);
    sky *= max(gUni.skyTintCloudsRot.xyz, float3(0.0, 0.0, 0.0));
    if (gUni.cloudsColorAlpha.w > 1e-3 && dir.y > 0.02)
    {
        float ca = cos(gUni.skyTintCloudsRot.w);
        float sa = sin(gUni.skyTintCloudsRot.w);
        float2 domeUv = dir.xz / max(dir.y + 0.22, 0.15);
        float2 rotUv = float2(domeUv.x * ca - domeUv.y * sa, domeUv.x * sa + domeUv.y * ca);
        float2 cUv = rotUv * 1.65 + gUni.cloudsOffsetPad.xy * 4.0;
        float fbm = 0.62 * dx12ValueNoise2D(cUv) + 0.38 * dx12ValueNoise2D(cUv * 2.13 + float2(7.3, 3.1));
        float cloudCov = smoothstep(0.42, 0.82, fbm) * clamp(gUni.cloudsColorAlpha.w, 0.0, 1.0) * smoothstep(0.02, 0.20, dir.y);
        sky = lerp(sky, gUni.cloudsColorAlpha.xyz * max(skyIntensity, 0.25), cloudCov);
    }
    float mu = max(0.0, dot(dir, toSun));
    sky += sunColor * (pow(mu, 8.0) * 0.22 + pow(mu, 512.0) * 12.0) * max(skyIntensity, 0.1);
    return max(sky, float3(0.0, 0.0, 0.0));
}

float3 agxFilmicLinear(float3 hdr, float ev100)
{
    float exposure = exp2(-ev100) * 1.15;
    float3 x = max(hdr * exposure, float3(1e-6, 1e-6, 1e-6));
    float3 logVal = clamp((log2(x) + 12.47393) / 16.5, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));
    return logVal * logVal * (float3(3.0, 3.0, 3.0) - 2.0 * logVal);
}

bool traceShadowVisibility(float3 origin, float3 dir, float maxDist)
{
    RayDesc sRay;
    sRay.Origin = origin;
    sRay.Direction = dir;
    sRay.TMin = 0.005;
    sRay.TMax = maxDist;
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_CULL_NON_OPAQUE> sq;
    sq.TraceRayInline(gDxrTlas, RAY_FLAG_NONE, 0xFFu, sRay);
    while (sq.Proceed())
    {
    }
    return sq.CommittedStatus() != COMMITTED_TRIANGLE_HIT;
}

float3 evalCookTorrance(float3 N, float3 V, float3 L, float3 albedo, float metallic, float roughness, float3 radiance)
{
    float nDotL = max(0.0, dot(N, L));
    if (nDotL <= 1e-5)
    {
        return float3(0.0, 0.0, 0.0);
    }
    float nDotV = max(1e-4, dot(N, V));
    float3 H = normalize(V + L);
    float nDotH = max(0.0, dot(N, H));
    float vDotH = max(0.0, dot(V, H));
    float a = max(roughness * roughness, 0.002);
    float a2 = a * a;
    float denom = nDotH * nDotH * (a2 - 1.0) + 1.0;
    float D = a2 / max(PI * denom * denom, 1e-5);
    float k = (roughness + 1.0);
    k = (k * k) * 0.125;
    float G = (nDotV / (nDotV * (1.0 - k) + k)) * (nDotL / (nDotL * (1.0 - k) + k));
    float3 f0 = lerp(float3(0.04, 0.04, 0.04), albedo, metallic);
    float3 F = f0 + (float3(1.0, 1.0, 1.0) - f0) * pow(1.0 - vDotH, 5.0);
    float3 spec = (D * G * F) / max(4.0 * nDotV * nDotL, 1e-4);
    float3 diff = (float3(1.0, 1.0, 1.0) - F) * albedo * ((1.0 - metallic) / PI);
    return (diff + spec) * radiance * nDotL;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csDx12AaaaPrimaryPbrGiPost(uint3 px : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID)
{
    uint width = gUni.countsAndFlags.x;
    uint height = gUni.countsAndFlags.y;
    bool inBounds = (px.x < width) && (px.y < height);

    float3 hdr = float3(0.0, 0.0, 0.0);
    float hitDistOut = -1.0;
    float2 uv = float2(0.5, 0.5);

    if (inBounds)
    {
        uint lightCount = gUni.countsAndFlags.z & 0x3FFu;
        uint frameIdx = gUni.countsAndFlags.z >> 16u;
        uint seed = pcgHash(px.x + px.y * width + frameIdx * 1664525u);

        uv = (float2(px.xy) + float2(0.5, 0.5)) / float2(float(width), float(height));
        float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
        float tanHalf = gUni.cameraEyeFov.w;
        float aspect = gUni.cameraForwardAspect.w;

        float3 rayOrigin = gUni.cameraEyeFov.xyz;
        float3 rayDir = normalize(
            gUni.cameraForwardAspect.xyz
            + gUni.cameraRightExposure.xyz * (ndc.x * aspect * tanHalf)
            + gUni.cameraUpTime.xyz * (ndc.y * tanHalf)
        );

        float3 toSun = normalize(gUni.sunDirLux.xyz);
        float sunScale = gUni.sunDirLux.w;
        float3 sunColor = gUni.sunColorFogDensity.xyz;
        float skyIntensity = gUni.fogParams.w;

        RayDesc ray;
        ray.Origin = rayOrigin;
        ray.Direction = rayDir;
        ray.TMin = 0.01;
        ray.TMax = 2000.0;

        RayQuery<RAY_FLAG_CULL_NON_OPAQUE> rq;
        rq.TraceRayInline(gDxrTlas, RAY_FLAG_NONE, 0xFFu, ray);
        while (rq.Proceed())
        {
        }

        if (rq.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
        {
            uint instIdx = rq.CommittedInstanceIndex();
            uint primIdx = rq.CommittedPrimitiveIndex();
            float2 bary = rq.CommittedTriangleBarycentrics();
            float hitT = rq.CommittedRayT();
            hitDistOut = hitT;

            GpuRtInstanceMeta meta = gInstances[instIdx];
            uint3 tri = gTriangles[meta.firstTriangle + primIdx];
            GpuRtPackedVertex v0 = gVertices[tri.x];
            GpuRtPackedVertex v1 = gVertices[tri.y];
            GpuRtPackedVertex v2 = gVertices[tri.z];

            float w0 = 1.0 - bary.x - bary.y;
            float3 localN = normalize(v0.normal * w0 + v1.normal * bary.x + v2.normal * bary.y);
            float3 N = normalize(float3(
                dot(meta.normalRow0.xyz, localN),
                dot(meta.normalRow1.xyz, localN),
                dot(meta.normalRow2.xyz, localN)
            ));
            float3 V = -rayDir;
            if (dot(N, V) < 0.0)
            {
                N = -N;
            }
            float3 hitPos = rayOrigin + rayDir * hitT;
            float2 baseUv = float2(v0.u, v0.v) * w0 + float2(v1.u, v1.v) * bary.x + float2(v2.u, v2.v) * bary.y;
            uint pbrTilePx = max(16u, (gUni.countsAndFlags.w >> 16u) & 0x7FFFu);

            GpuAaaaMaterial mat = gMaterials[meta.materialIndex];
            float uvScale = max(mat.roughUvCutoffCoat.y, 0.01);
            float2 texUv = baseUv * uvScale;
            float nDotVAniso = max(abs(dot(N, V)), 0.08);
            float coneRadius = hitT * (2.0 * tanHalf / float(max(height, 1u)));
            float anisoLen = clamp((coneRadius * uvScale) / nDotVAniso, 0.0, 6.0 / float(pbrTilePx));
            float3 surfTan = rayDir - N * dot(rayDir, N);
            float2 anisoAxis = normalize(surfTan.xz + float2(1e-5, 1e-5)) * anisoLen;
            float4 albedoTex = sampleDx12PbrTileAniso(mat.tiles.x, texUv, anisoAxis, pbrTilePx);
            float3 albedo = pow(max(albedoTex.rgb, float3(0.0, 0.0, 0.0)), float3(2.2, 2.2, 2.2)) * mat.baseColor.xyz;
            if (mat.splatParams.x > 0.5)
            {
                uint maskTile = uint(mat.splatParams.x - 0.5);
                float4 weights = sampleDx12PbrTile(maskTile, baseUv, pbrTilePx);
                float wSum = max(weights.r + weights.g + weights.b + weights.a, 1e-4);
                weights /= wSum;
                float detScale = max(mat.splatParams.y, 1.0);
                float2 detUv = baseUv * detScale;
                float2 detAniso = anisoAxis * (detScale / uvScale);
                float3 d0 = pow(sampleDx12PbrTileAniso(mat.splatDetailTiles.x, detUv, detAniso, pbrTilePx).rgb, float3(2.2, 2.2, 2.2));
                float3 d1 = pow(sampleDx12PbrTileAniso(mat.splatDetailTiles.y, detUv, detAniso, pbrTilePx).rgb, float3(2.2, 2.2, 2.2));
                float3 d2 = pow(sampleDx12PbrTileAniso(mat.splatDetailTiles.z, detUv, detAniso, pbrTilePx).rgb, float3(2.2, 2.2, 2.2));
                float3 d3 = pow(sampleDx12PbrTileAniso(mat.splatDetailTiles.w, detUv, detAniso, pbrTilePx).rgb, float3(2.2, 2.2, 2.2));
                albedo = (d0 * weights.r + d1 * weights.g + d2 * weights.b + d3 * weights.a) * mat.baseColor.xyz;
            }
            float4 mrSample = sampleDx12PbrTileAniso(mat.tiles.z, texUv, anisoAxis, pbrTilePx);
            float metallic = clamp(mat.emissiveMetallic.w * lerp(0.5, 1.5, mrSample.b), 0.0, 1.0);
            float roughness = clamp(mat.roughUvCutoffCoat.x * lerp(0.65, 1.35, mrSample.g), 0.045, 1.0);

            float4 nSample = sampleDx12PbrTileAniso(mat.tiles.y, texUv, anisoAxis, pbrTilePx);
            float2 nXY = nSample.xy - float2(128.0 / 255.0, 128.0 / 255.0);
            if (dot(nXY, nXY) > 1e-4)
            {
                float3 upN = (abs(N.y) < 0.98) ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
                float3 tN = normalize(cross(upN, N));
                float3 bN = cross(N, tN);
                N = normalize(N + (tN * (nXY.x * 2.0) + bN * (nXY.y * 2.0)) * 0.45);
            }

            if (dot(N, toSun) > 0.0 && sunScale > 0.001)
            {
                if (traceShadowVisibility(hitPos + N * 0.01, toSun, 1500.0))
                {
                    hdr += evalCookTorrance(N, V, toSun, albedo, metallic, roughness, sunColor * sunScale);
                }
            }

            [loop]
            for (uint li = 0u; li < min(lightCount, 32u); ++li)
            {
                GpuAaaaPunctualLight pl = gLights[li];
                float3 toL = pl.posRange.xyz - hitPos;
                float dist = length(toL);
                if (dist > 1e-3 && dist < pl.posRange.w)
                {
                    float3 L = toL / dist;
                    float spotMask = 1.0;
                    if (pl.dirInnerCos.w > -1.5)
                    {
                        float cosTheta = dot(-L, normalize(pl.dirInnerCos.xyz));
                        spotMask = smoothstep(pl.outerRadiusShadowVol.x, pl.dirInnerCos.w, cosTheta);
                    }
                    if (spotMask > 1e-3 && dot(N, L) > 0.0 && traceShadowVisibility(hitPos + N * 0.01, L, dist - 0.02))
                    {
                        float atten = pow(clamp(1.0 - dist / pl.posRange.w, 0.0, 1.0), 2.0) / max(dist * dist, 0.25);
                        float3 lRad = pl.colorIntensity.xyz * (pl.colorIntensity.w * atten * spotMask);
                        hdr += evalCookTorrance(N, V, L, albedo, metallic, roughness, lRad);
                    }
                }
            }

            float u1 = rand01(seed);
            float u2 = rand01(seed);
            float phi = 2.0 * PI * u1;
            float cosT = sqrt(1.0 - u2);
            float sinT = sqrt(u2);
            float3 upRef = (abs(N.y) < 0.95) ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
            float3 T = normalize(cross(upRef, N));
            float3 B = cross(N, T);
            float3 giDir = normalize(T * (cos(phi) * sinT) + B * (sin(phi) * sinT) + N * cosT);
            float giBoost = max(gUni.colorGradeParams.w, 1.0);
            if (traceShadowVisibility(hitPos + N * 0.015, giDir, 80.0))
            {
                hdr += albedo * (1.0 - metallic * 0.7) * evalSky(giDir, toSun, sunColor, skyIntensity) * (0.45 * giBoost);
            }
            else
            {
                hdr += albedo * (0.04 * giBoost);
            }
            hdr += mat.emissiveMetallic.xyz;

            float fogAmt = 0.0;
            if (gUni.colorGradeParams.x > gUni.fogColorStart.w && gUni.colorGradeParams.x > 0.0)
            {
                fogAmt = clamp((hitT - gUni.fogColorStart.w) / max(gUni.colorGradeParams.x - gUni.fogColorStart.w, 0.1), 0.0, 1.0);
            }
            else if (gUni.sunColorFogDensity.w > 0.0)
            {
                fogAmt = clamp(1.0 - exp(-gUni.sunColorFogDensity.w * max(hitT - gUni.fogColorStart.w, 0.0)), 0.0, 0.92);
            }
            if (fogAmt > 0.0)
            {
                float3 fogCol = (gUni.fogColorStart.x >= 0.0)
                    ? gUni.fogColorStart.xyz
                    : evalSky(float3(rayDir.x, max(rayDir.y, 0.02), rayDir.z), toSun, sunColor, skyIntensity);
                hdr = lerp(hdr, fogCol, fogAmt);
            }

            // Motion-vector temporal `SVGF` reprojection across `gHistoryIn` (`t8`):
            if (frameIdx > 0u && (gUni.countsAndFlags.w & 8u) == 0u)
            {
                float3 prevLocalPos = v0.prevPosition * w0 + v1.prevPosition * bary.x + v2.prevPosition * bary.y;
                float4 prevLocal4 = float4(prevLocalPos, 1.0);
                float3 prevWorldPos = float3(
                    dot(meta.prevRow0, prevLocal4),
                    dot(meta.prevRow1, prevLocal4),
                    dot(meta.prevRow2, prevLocal4)
                );
                float4 prevClip = mul(gUni.prevViewProj, float4(prevWorldPos, 1.0));
                if (prevClip.w > 0.05)
                {
                    float2 prevNdc = prevClip.xy / prevClip.w;
                    float2 prevUv = float2(prevNdc.x * 0.5 + 0.5, 0.5 - prevNdc.y * 0.5);
                    if (prevUv.x >= 0.0 && prevUv.x < 1.0 && prevUv.y >= 0.0 && prevUv.y < 1.0)
                    {
                        uint prevX = min(uint(prevUv.x * float(width)), width - 1u);
                        uint prevY = min(uint(prevUv.y * float(height)), height - 1u);
                        float4 hist = gHistoryIn[prevY * width + prevX];
                        if (hist.w > 0.0 && abs(hist.w - prevClip.w) <= 0.15 * max(hitT, 0.5))
                        {
                            float curLuma = max(dot(hdr, float3(0.2126, 0.7152, 0.0722)), 1e-4);
                            float histLuma = max(dot(hist.xyz, float3(0.2126, 0.7152, 0.0722)), 1e-4);
                            float maxAllowed = max(curLuma * 3.5 + 0.25, 0.5);
                            float3 clampedHist = hist.xyz * min(1.0, maxAllowed / histLuma);
                            hdr = lerp(hdr, clampedHist, 0.82);
                        }
                    }
                }
            }
            gHistoryOut[px.y * width + px.x] = float4(hdr, hitT);
        }
        else
        {
            hdr = evalSky(rayDir, toSun, sunColor, skyIntensity);
            gHistoryOut[px.y * width + px.x] = float4(hdr, -1.0);
        }
    }

    sTileHdrDepth[gtid.y][gtid.x] = float4(hdr, hitDistOut);
    GroupMemoryBarrierWithGroupSync();
    if (!inBounds)
    {
        return;
    }

    // Shared-memory `3x3` depth-edge-stopping spatial `SVGF` filter (`REN-H06`):
    if (hitDistOut > 0.0)
    {
        float3 accHdr = hdr * 2.0;
        float accW = 2.0;
        [unroll]
        for (int dy = -1; dy <= 1; ++dy)
        {
            [unroll]
            for (int dx = -1; dx <= 1; ++dx)
            {
                if (dx == 0 && dy == 0)
                {
                    continue;
                }
                int sx = clamp(int(gtid.x) + dx, 0, 7);
                int sy = clamp(int(gtid.y) + dy, 0, 7);
                float4 tap = sTileHdrDepth[sy][sx];
                if (tap.w > 0.0)
                {
                    float depthDiff = abs(tap.w - hitDistOut) / max(hitDistOut, 0.25);
                    float w = exp(-depthDiff * 14.0) * ((dx == 0 || dy == 0) ? 1.0 : 0.65);
                    accHdr += tap.xyz * w;
                    accW += w;
                }
            }
        }
        hdr = accHdr / max(accW, 1e-4);
    }

    float3 ldr = agxFilmicLinear(hdr, gUni.cameraRightExposure.w);
    uint styleCombo = uint(max(0.0, gUni.postParams1.w + 0.5));
    uint artStyle = styleCombo / 4u;
    if (artStyle == 2u)
    {
        ldr = floor(ldr * 5.0 + 0.5) / 5.0;
    }
    else if (artStyle == 3u)
    {
        float bayer = float(((px.x & 1u) * 2u + (px.y & 1u))) * 0.25 - 0.375;
        ldr = clamp(floor(ldr * 15.0 + bayer + 0.5) / 15.0, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));
    }
    float contrast = (gUni.colorGradeParams.y > 0.05) ? clamp(gUni.colorGradeParams.y, 0.25, 3.0) : 1.0;
    float saturation = (gUni.colorGradeParams.y > 0.05) ? clamp(gUni.colorGradeParams.z, 0.0, 3.0) : 1.0;
    ldr = clamp((ldr - 0.5) * contrast + 0.5, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));
    float luma = dot(ldr, float3(0.2126, 0.7152, 0.0722));
    ldr = clamp(lerp(float3(luma, luma, luma), ldr, saturation), float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));
    float2 vigD = uv - float2(0.5, 0.5);
    ldr *= clamp(1.0 - dot(vigD, vigD) * gUni.postParams0.z * 1.4, 0.15, 1.0);

    float3 srgb = pow(clamp(ldr, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0)), float3(1.0 / 2.2, 1.0 / 2.2, 1.0 / 2.2));
    float ppeGrayAmt = clamp(gUni.ppeColorBaseGray.w, 0.0, 1.0);
    if (ppeGrayAmt > 1e-4)
    {
        float ppeLuma = dot(srgb, gUni.ppeColorGrayDualityH.xyz);
        srgb = lerp(srgb, float3(ppeLuma, ppeLuma, ppeLuma), ppeGrayAmt);
    }
    if (gUni.ppeNoiseBlur.x > 0.001)
    {
        float nFps = max(1.0, gUni.ppeNoiseBlur.z);
        float nGrain = max(1.0, gUni.ppeNoiseBlur.y);
        uint nStep = uint(max(0.0, floor(gUni.cameraUpTime.w * nFps)));
        uint gx = uint(floor(float(px.x) / nGrain));
        uint gy = uint(floor(float(px.y) / nGrain));
        uint nSeed = pcgHash((gy * 4099u + gx) ^ (nStep * 1597334677u));
        float nVal = float(nSeed & 0xFFFFu) / 65535.0;
        srgb = lerp(srgb, float3(nVal, nVal, nVal), clamp(gUni.ppeNoiseBlur.x * 0.45, 0.0, 0.85));
    }
    float3 ppeMul = (dot(gUni.ppeColorBaseGray.xyz, gUni.ppeColorBaseGray.xyz) > 1e-5)
        ? (gUni.ppeColorBaseGray.xyz * 2.0)
        : float3(1.0, 1.0, 1.0);
    srgb = clamp(srgb * ppeMul + gUni.ppeColorAddDualityV.xyz, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));

    uint r8 = uint(clamp(srgb.x * 255.0 + 0.5, 0.0, 255.0));
    uint g8 = uint(clamp(srgb.y * 255.0 + 0.5, 0.0, 255.0));
    uint b8 = uint(clamp(srgb.z * 255.0 + 0.5, 0.0, 255.0));
    gFinalRgba[px.y * width + px.x] = r8 | (g8 << 8u) | (b8 << 16u) | (255u << 24u);
}
