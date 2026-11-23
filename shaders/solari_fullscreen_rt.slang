// Monorok Engine — Multi-Mesh Hardware VK_KHR_ray_query PBR + Shadow + Ambient GI Renderer (SPEC.md REN-H02..REN-H06)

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

struct GpuRtMaterial
{
    float4 baseColor;
    float3 emissive;
    float metallic;
    float roughness;
    float checkerScale;
    float pad0;
    float pad1;
};

[[vk::binding(0, 0)]]
RaytracingAccelerationStructure gSceneTlas;

[[vk::binding(1, 0)]]
StructuredBuffer<FullscreenRtViewUniforms> gView;

[[vk::binding(2, 0)]]
RWStructuredBuffer<uint> gRgba8PixelsOut;

[[vk::binding(3, 0)]]
StructuredBuffer<GpuRtPackedVertex> gVertices;

[[vk::binding(4, 0)]]
StructuredBuffer<uint4> gTriangles;

[[vk::binding(5, 0)]]
StructuredBuffer<GpuRtInstanceMeta> gInstances;

[[vk::binding(6, 0)]]
StructuredBuffer<GpuRtMaterial> gMaterials;

float3 evalSky(float3 dir, float3 toSun)
{
    float zenith = clamp(dir.y * 0.5 + 0.5, 0.0, 1.0);
    float3 horizon = float3(0.55, 0.68, 0.88);
    float3 zenithCol = float3(0.10, 0.24, 0.58);
    float3 sky = lerp(horizon, zenithCol, pow(zenith, 0.75));
    float sunDot = max(0.0, dot(dir, toSun));
    sky += float3(1.5, 1.15, 0.82) * pow(sunDot, 64.0);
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
    return (diff + spec) * ndl * 3.4;
}

float3 agxTonemapSrgb(float3 hdr)
{
    float3 x = max(hdr, float3(0.0, 0.0, 0.0));
    float3 mapped = x / (x + float3(1.0, 1.0, 1.0));
    return pow(clamp(mapped, 0.0, 1.0), float3(1.0 / 2.2, 1.0 / 2.2, 1.0 / 2.2));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csSolariFullscreenRt(uint3 dispatchThreadId : SV_DispatchThreadID)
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
    primaryRay.TMax = 160.0;

    RayQuery<RAY_FLAG_CULL_NON_OPAQUE> rqPrimary;
    rqPrimary.TraceRayInline(gSceneTlas, RAY_FLAG_NONE, 0xFFu, primaryRay);
    while (rqPrimary.Proceed())
    {
    }

    float3 hdrColor;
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
        float3 nWorld = normalize(float3(
            dot(meta.normalRow0.xyz, nLocal),
            dot(meta.normalRow1.xyz, nLocal),
            dot(meta.normalRow2.xyz, nLocal)
        ));
        if (dot(nWorld, -rayDir) < 0.0)
        {
            nWorld = -nWorld;
        }
        float2 uv = float2(v0.u, v0.v) * b0 + float2(v1.u, v1.v) * bary.x + float2(v2.u, v2.v) * bary.y;

        GpuRtMaterial mat = gMaterials[meta.materialIndex];
        float3 albedo = mat.baseColor.xyz;
        if (mat.checkerScale > 0.01)
        {
            int cx = int(floor(hitPos.x * mat.checkerScale));
            int cz = int(floor(hitPos.z * mat.checkerScale));
            if (((cx + cz) & 1) != 0)
            {
                albedo *= 0.62;
            }
        }
        else if (uv.x > 0.0 || uv.y > 0.0)
        {
            albedo *= (0.92 + 0.08 * sin(uv.x * 12.566) * cos(uv.y * 12.566));
        }

        // 1. Secondary RT Core shadow ray toward directional sun.
        RayDesc shadowRay;
        shadowRay.Origin = hitPos + nWorld * 0.025;
        shadowRay.Direction = v.toSun;
        shadowRay.TMin = 0.01;
        shadowRay.TMax = 120.0;

        RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_CULL_NON_OPAQUE> rqShadow;
        rqShadow.TraceRayInline(gSceneTlas, RAY_FLAG_NONE, 0xFFu, shadowRay);
        while (rqShadow.Proceed())
        {
        }
        float shadowVis = (rqShadow.CommittedStatus() == COMMITTED_TRIANGLE_HIT) ? 0.08 : 1.0;

        // 2. Secondary RT Core ambient GI / sky-occlusion ray (`REN-H02`).
        RayDesc giRay;
        giRay.Origin = hitPos + nWorld * 0.025;
        giRay.Direction = normalize(nWorld + float3(0.12, 0.75, 0.08));
        giRay.TMin = 0.01;
        giRay.TMax = 8.0;

        RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_CULL_NON_OPAQUE> rqGi;
        rqGi.TraceRayInline(gSceneTlas, RAY_FLAG_NONE, 0xFFu, giRay);
        while (rqGi.Proceed())
        {
        }
        float aoVis = (rqGi.CommittedStatus() == COMMITTED_TRIANGLE_HIT) ? 0.35 : 1.0;

        float3 directPbr = evalCookTorrancePbr(
            nWorld,
            -rayDir,
            v.toSun,
            albedo,
            mat.metallic,
            mat.roughness
        ) * shadowVis;
        float3 ambientGi = albedo * float3(0.22, 0.27, 0.36) * aoVis;
        hdrColor = directPbr + ambientGi + mat.emissive;

        if (meta.selectionId != 0u && meta.selectionId == v.selectedCustomIndex)
        {
            float rim = pow(1.0 - max(0.0, dot(nWorld, -rayDir)), 2.2);
            hdrColor += float3(2.2, 1.6, 0.25) * (0.25 + rim);
        }

        float fogFactor = clamp(1.0 - exp(-0.010 * tHit), 0.0, 0.85);
        hdrColor = lerp(hdrColor, evalSky(rayDir, v.toSun), fogFactor);
    }
    else
    {
        hdrColor = evalSky(rayDir, v.toSun);
    }

    float3 srgb = agxTonemapSrgb(hdrColor);
    uint r = uint(round(srgb.x * 255.0));
    uint g = uint(round(srgb.y * 255.0));
    uint b = uint(round(srgb.z * 255.0));
    gRgba8PixelsOut[idx] = r | (g << 8u) | (b << 16u) | (255u << 24u);
}
