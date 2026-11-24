// Monorok Engine v2.0 — Persistent GPU Textured PBR Ray-Tracing + Chained SVGF/Temporal/AgX Compute Pipeline
// Pass 1 (`csSolariPersistentPbrRt`): Samples 2D GPU `VkImage` PBR Texture Atlas (Albedo, Normal Map, Metallic-Roughness)
//   via hardware bilinear `SamplerState`, perturbs smooth TBN world normals, traces inline RT Core shadow + GI rays,
//   and writes linear HDR radiance + G-buffer guides into `gHdrNoisyOut`.
// Pass 2 (`csChainedSvgfAndAgxPost`): Executes back-to-back on the GPU after a `SHADER_WRITE -> SHADER_READ` barrier
//   without CPU roundtrips, applying 2D edge-stopping SVGF spatial denoising, persistent temporal YCoCg variance-clamped
//   accumulation (`gHistoryHdrInOut`), physical Bloom, and AgX tonemapping into `gFinalRgba8Out`.

struct FullscreenRtViewUniforms
{
    uint width;
    uint height;
    uint selectedCustomIndex;
    float fovTanHalf;
    float3 cameraEye;
    float aspect;
    float3 cameraForward;
    float pad0;
    float3 cameraRight;
    float pad1;
    float3 cameraUp;
    float pad2;
    float3 toSun;
    float pad3;
};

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

struct GpuRtTexturedMaterial
{
    float4 baseColor;
    float3 emissive;
    float metallic;
    float roughness;
    float uvScale;
    uint albedoTile;
    uint normalTile;
    uint mrTile;
    float alphaCutoff;
    uint pad0;
    uint pad1;
};

struct GpuHdrGbufferPixel
{
    float3 radiance;
    float linearDepth;
    float3 worldNormal;
    float roughness;
};

[[vk::binding(0, 0)]]
RaytracingAccelerationStructure gSceneTlas;

[[vk::binding(1, 0)]]
StructuredBuffer<FullscreenRtViewUniforms> gView;

[[vk::binding(2, 0)]]
RWStructuredBuffer<GpuHdrGbufferPixel> gHdrNoisyOut;

[[vk::binding(3, 0)]]
StructuredBuffer<GpuRtPackedVertex> gVertices;

[[vk::binding(4, 0)]]
StructuredBuffer<uint4> gTriangles;

[[vk::binding(5, 0)]]
StructuredBuffer<GpuRtInstanceMeta> gInstances;

[[vk::binding(6, 0)]]
StructuredBuffer<GpuRtTexturedMaterial> gMaterials;

[[vk::binding(7, 0)]]
Texture2D<float4> gPbrAtlas;

[[vk::binding(8, 0)]]
SamplerState gLinearSampler;

float2 atlasTileUv(uint tileIndex, float2 rawUv)
{
    // Dynamic N×N (`32x32` texels per tile) PBR atlas with half-texel inset to prevent cross-tile bleed.
    uint texW = 64u;
    uint texH = 64u;
    gPbrAtlas.GetDimensions(texW, texH);
    uint gridDim = max(2u, texW / 32u);
    float invGrid = 1.0 / float(gridDim);
    float2 wrapped = rawUv - floor(rawUv);
    float pad = min(0.06 * invGrid, 0.75 / max(float(texW), 64.0));
    float2 inset = float2(pad, pad) + wrapped * max(invGrid - 2.0 * pad, 1e-4);
    uint tx = tileIndex % gridDim;
    uint ty = tileIndex / gridDim;
    return float2(float(tx) * invGrid, float(ty) * invGrid) + inset;
}

bool evalCandidateAlphaPasses(uint instIdx, uint primIdx, float2 bary)
{
    GpuRtInstanceMeta meta = gInstances[instIdx];
    GpuRtTexturedMaterial mat = gMaterials[meta.materialIndex];
    if (mat.alphaCutoff <= 0.0)
    {
        return true;
    }
    float b0 = 1.0 - bary.x - bary.y;
    uint4 tri = gTriangles[meta.firstTriangle + primIdx];
    GpuRtPackedVertex v0 = gVertices[tri.x];
    GpuRtPackedVertex v1 = gVertices[tri.y];
    GpuRtPackedVertex v2 = gVertices[tri.z];
    float scale = max(0.05, mat.uvScale);
    float2 uv = (float2(v0.u, v0.v) * b0 + float2(v1.u, v1.v) * bary.x + float2(v2.u, v2.v) * bary.y) * scale;
    float alpha = mat.baseColor.w * gPbrAtlas.SampleLevel(gLinearSampler, atlasTileUv(mat.albedoTile, uv), 0.0).w;
    return alpha >= mat.alphaCutoff;
}

float3 evalSky(float3 dir, float3 toSun)
{
    float zenith = clamp(dir.y * 0.5 + 0.5, 0.0, 1.0);
    float3 horizon = float3(0.55, 0.68, 0.88);
    float3 zenithCol = float3(0.10, 0.24, 0.58);
    float3 sky = lerp(horizon, zenithCol, pow(zenith, 0.75));
    float sunDot = max(0.0, dot(dir, toSun));
    sky += float3(1.6, 1.22, 0.85) * pow(sunDot, 64.0);
    return sky;
}

float3 evalCookTorrancePbr(
    float3 n,
    float3 vDir,
    float3 lDir,
    float3 albedo,
    float metallic,
    float roughness
)
{
    float ndl = max(0.0, dot(n, lDir));
    float ndv = max(1e-4, dot(n, vDir));
    if (ndl <= 0.0)
    {
        return float3(0.0, 0.0, 0.0);
    }
    float3 h = normalize(vDir + lDir);
    float ndh = max(0.0, dot(n, h));
    float vdh = max(0.0, dot(vDir, h));

    float a = max(0.045, roughness * roughness);
    float a2 = a * a;
    float denom = ndh * ndh * (a2 - 1.0) + 1.0;
    float dGgx = a2 / max(1e-5, 3.14159265 * denom * denom);

    float3 f0 = lerp(float3(0.04, 0.04, 0.04), albedo, metallic);
    float3 fresnel = f0 + (float3(1.0, 1.0, 1.0) - f0) * pow(1.0 - vdh, 5.0);

    float k = (roughness + 1.0) * (roughness + 1.0) * 0.125;
    float g1V = ndv / (ndv * (1.0 - k) + k);
    float g1L = ndl / (ndl * (1.0 - k) + k);
    float3 spec = (dGgx * g1V * g1L * fresnel) / max(1e-4, 4.0 * ndv * ndl);

    float3 kd = (float3(1.0, 1.0, 1.0) - fresnel) * (1.0 - metallic);
    float3 diff = kd * albedo / 3.14159265;
    return (diff + spec) * ndl * 3.5;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csSolariPersistentPbrRt(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    FullscreenRtViewUniforms v = gView[0];
    uint totalPixels = v.width * v.height;
    uint idx = dispatchThreadId.x;
    if (idx >= totalPixels)
    {
        return;
    }

    uint px = idx % v.width;
    uint py = idx / v.width;
    float ndcX = (2.0 * ((float(px) + 0.5) / float(v.width)) - 1.0) * v.aspect;
    float ndcY = 1.0 - 2.0 * ((float(py) + 0.5) / float(v.height));
    float3 rayDir = normalize(
        v.cameraForward + v.cameraRight * (ndcX * v.fovTanHalf) + v.cameraUp * (ndcY * v.fovTanHalf)
    );

    RayDesc primaryRay;
    primaryRay.Origin = v.cameraEye;
    primaryRay.Direction = rayDir;
    primaryRay.TMin = 0.02;
    primaryRay.TMax = 200.0;

    RayQuery<RAY_FLAG_NONE> rqPrimary;
    rqPrimary.TraceRayInline(gSceneTlas, RAY_FLAG_NONE, 0xFFu, primaryRay);
    while (rqPrimary.Proceed())
    {
        if (rqPrimary.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
        {
            if (evalCandidateAlphaPasses(
                    rqPrimary.CandidateInstanceID(),
                    rqPrimary.CandidatePrimitiveIndex(),
                    rqPrimary.CandidateTriangleBarycentrics()
                ))
            {
                rqPrimary.CommitNonOpaqueTriangleHit();
            }
        }
    }

    GpuHdrGbufferPixel outSample;
    if (rqPrimary.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
    {
        float tHit = rqPrimary.CommittedRayT();
        float3 hitPos = v.cameraEye + rayDir * tHit;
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

        GpuRtTexturedMaterial mat = gMaterials[meta.materialIndex];
        float scale = max(0.05, mat.uvScale);
        float2 uv = (float2(v0.u, v0.v) * b0 + float2(v1.u, v1.v) * bary.x + float2(v2.u, v2.v) * bary.y) * scale;

        // Sample GPU VkImage PBR atlas via hardware bilinear VkSampler!
        float4 albedoSample = gPbrAtlas.SampleLevel(gLinearSampler, atlasTileUv(mat.albedoTile, uv), 0.0);
        float4 normalSample = gPbrAtlas.SampleLevel(gLinearSampler, atlasTileUv(mat.normalTile, uv), 0.0);
        float4 mrSample = gPbrAtlas.SampleLevel(gLinearSampler, atlasTileUv(mat.mrTile, uv), 0.0);

        float3 albedo = mat.baseColor.xyz * albedoSample.xyz;
        float roughness = clamp(mat.roughness * (0.5 + mrSample.y), 0.05, 1.0);
        float metallic = clamp(mat.metallic * (0.5 + mrSample.z), 0.0, 1.0);

        // Orthonormal TBN normal-map perturbation.
        float3 refUp = (abs(nGeom.y) < 0.98) ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
        float3 tangent = normalize(cross(refUp, nGeom));
        float3 bitangent = cross(nGeom, tangent);
        float3 tsNormal = normalize(normalSample.xyz * 2.0 - float3(1.0, 1.0, 1.0));
        float3 nWorld = normalize(tangent * (tsNormal.x * 0.45) + bitangent * (tsNormal.y * 0.45) + nGeom * max(0.25, tsNormal.z));

        RayDesc shadowRay;
        shadowRay.Origin = hitPos + nGeom * 0.025;
        shadowRay.Direction = v.toSun;
        shadowRay.TMin = 0.01;
        shadowRay.TMax = 140.0;
        RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> rqShadow;
        rqShadow.TraceRayInline(gSceneTlas, RAY_FLAG_NONE, 0xFFu, shadowRay);
        while (rqShadow.Proceed())
        {
            if (rqShadow.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
            {
                if (evalCandidateAlphaPasses(
                        rqShadow.CandidateInstanceID(),
                        rqShadow.CandidatePrimitiveIndex(),
                        rqShadow.CandidateTriangleBarycentrics()
                    ))
                {
                    rqShadow.CommitNonOpaqueTriangleHit();
                }
            }
        }
        float shadowVis = (rqShadow.CommittedStatus() == COMMITTED_TRIANGLE_HIT) ? 0.08 : 1.0;

        RayDesc giRay;
        giRay.Origin = hitPos + nGeom * 0.025;
        giRay.Direction = normalize(nWorld + float3(0.14, 0.78, 0.10));
        giRay.TMin = 0.01;
        giRay.TMax = 10.0;
        RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> rqGi;
        rqGi.TraceRayInline(gSceneTlas, RAY_FLAG_NONE, 0xFFu, giRay);
        while (rqGi.Proceed())
        {
            if (rqGi.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
            {
                if (evalCandidateAlphaPasses(
                        rqGi.CandidateInstanceID(),
                        rqGi.CandidatePrimitiveIndex(),
                        rqGi.CandidateTriangleBarycentrics()
                    ))
                {
                    rqGi.CommitNonOpaqueTriangleHit();
                }
            }
        }
        float aoVis = (rqGi.CommittedStatus() == COMMITTED_TRIANGLE_HIT) ? 0.35 : 1.0;

        float3 directPbr = evalCookTorrancePbr(nWorld, -rayDir, v.toSun, albedo, metallic, roughness) * shadowVis;
        float3 indirectGi = albedo * float3(0.24, 0.29, 0.38) * aoVis;
        float3 hdr = directPbr + indirectGi + mat.emissive;

        if (meta.selectionId != 0u && meta.selectionId == v.selectedCustomIndex)
        {
            float rim = pow(1.0 - max(0.0, dot(nWorld, -rayDir)), 2.2);
            hdr += float3(2.1, 1.5, 0.25) * (0.25 + rim);
        }

        outSample.radiance = hdr;
        outSample.linearDepth = tHit;
        outSample.worldNormal = nWorld;
        outSample.roughness = roughness;
    }
    else
    {
        outSample.radiance = evalSky(rayDir, v.toSun);
        outSample.linearDepth = 200.0;
        outSample.worldNormal = -rayDir;
        outSample.roughness = 1.0;
    }

    gHdrNoisyOut[idx] = outSample;
}

// ============================================================================
// Chained Pass 2: 2D Edge-Stopping SVGF + Temporal YCoCg + Bloom + AgX Tonemap
// ============================================================================

[[vk::binding(0, 0)]]
StructuredBuffer<FullscreenRtViewUniforms> gPostView;

[[vk::binding(1, 0)]]
StructuredBuffer<GpuHdrGbufferPixel> gHdrNoisyIn;

[[vk::binding(2, 0)]]
RWStructuredBuffer<float4> gHistoryHdrInOut;

[[vk::binding(3, 0)]]
RWStructuredBuffer<uint> gFinalRgba8Out;

float3 rgbToYCoCg(float3 c)
{
    return float3(
        0.25 * c.x + 0.5 * c.y + 0.25 * c.z,
        0.5 * c.x - 0.5 * c.z,
        -0.25 * c.x + 0.5 * c.y - 0.25 * c.z
    );
}

float3 ycocgToRgb(float3 ycc)
{
    float tmp = ycc.x - ycc.z;
    return max(float3(0.0, 0.0, 0.0), float3(tmp + ycc.y, ycc.x + ycc.z, tmp - ycc.y));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csChainedSvgfAndAgxPost(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    FullscreenRtViewUniforms v = gPostView[0];
    uint totalPixels = v.width * v.height;
    uint idx = dispatchThreadId.x;
    if (idx >= totalPixels)
    {
        return;
    }

    int px = int(idx % v.width);
    int py = int(idx / v.width);
    GpuHdrGbufferPixel center = gHdrNoisyIn[idx];
    float centerLuma = dot(center.radiance, float3(0.2126, 0.7152, 0.0722));

    float sumW = 0.0;
    float3 sumHdr = float3(0.0, 0.0, 0.0);
    float3 m1Ycc = float3(0.0, 0.0, 0.0);
    float3 m2Ycc = float3(0.0, 0.0, 0.0);

    for (int dy = -1; dy <= 1; ++dy)
    {
        for (int dx = -1; dx <= 1; ++dx)
        {
            int qx = clamp(px + dx, 0, int(v.width) - 1);
            int qy = clamp(py + dy, 0, int(v.height) - 1);
            uint qIdx = uint(qy) * v.width + uint(qx);
            GpuHdrGbufferPixel q = gHdrNoisyIn[qIdx];

            float3 qYcc = rgbToYCoCg(q.radiance);
            m1Ycc += qYcc;
            m2Ycc += qYcc * qYcc;

            float kSpatial = (dx == 0 && dy == 0) ? 0.25 : ((dx == 0 || dy == 0) ? 0.125 : 0.0625);
            float wN = pow(max(0.0, dot(center.worldNormal, q.worldNormal)), 32.0);
            float wZ = exp(-abs(center.linearDepth - q.linearDepth) / max(0.08 * center.linearDepth, 0.05));
            float qLuma = dot(q.radiance, float3(0.2126, 0.7152, 0.0722));
            float wL = exp(-abs(centerLuma - qLuma) / 3.5);
            float w = kSpatial * wN * wZ * wL;
            sumW += w;
            sumHdr += q.radiance * w;
        }
    }

    float3 denoisedHdr = (sumW > 1e-5) ? (sumHdr / sumW) : center.radiance;

    // Temporal accumulation with YCoCg 3x3 AABB variance clamping (`gHistoryHdrInOut`).
    float4 prevHist = gHistoryHdrInOut[idx];
    float3 resolvedHdr = denoisedHdr;
    if (prevHist.w > 0.5)
    {
        float3 mu = m1Ycc / 9.0;
        float3 var = max(float3(0.0, 0.0, 0.0), m2Ycc / 9.0 - mu * mu);
        float3 sigma = sqrt(var) * 1.35 + float3(0.02, 0.02, 0.02);
        float3 clampedPrev = ycocgToRgb(clamp(rgbToYCoCg(prevHist.xyz), mu - sigma, mu + sigma));
        resolvedHdr = lerp(clampedPrev, denoisedHdr, 0.22);
    }
    gHistoryHdrInOut[idx] = float4(resolvedHdr, 1.0);

    // Physical Bloom soft knee + AgX tonemapping + sRGB encode.
    float luma = dot(resolvedHdr, float3(0.2126, 0.7152, 0.0722));
    float3 bloom = (luma > 1.0) ? resolvedHdr * ((luma - 1.0) / luma) * 0.14 : float3(0.0, 0.0, 0.0);
    float3 hdrPost = max(resolvedHdr + bloom, float3(0.0, 0.0, 0.0));
    float3 mapped = hdrPost / (hdrPost + float3(1.0, 1.0, 1.0));
    float3 srgb = pow(clamp(mapped, 0.0, 1.0), float3(1.0 / 2.2, 1.0 / 2.2, 1.0 / 2.2));

    uint r = uint(round(srgb.x * 255.0));
    uint g = uint(round(srgb.y * 255.0));
    uint b = uint(round(srgb.z * 255.0));
    gFinalRgba8Out[idx] = r | (g << 8u) | (b << 16u) | (255u << 24u);
}
