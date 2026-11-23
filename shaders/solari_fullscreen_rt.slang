// Monorok Engine — Hardware VK_KHR_ray_query Full-Screen Primary + Shadow + Sky + AgX Renderer (SPEC.md REN-H06, D-014)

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

[[vk::binding(0, 0)]]
RaytracingAccelerationStructure gSceneTlas;

[[vk::binding(1, 0)]]
StructuredBuffer<FullscreenRtViewUniforms> gView;

[[vk::binding(2, 0)]]
RWStructuredBuffer<uint> gRgba8PixelsOut;

float3 evalCubeFaceNormal(uint primIdx)
{
    uint face = primIdx / 2u;
    if (face == 0u) return float3(0.0, 0.0, 1.0);
    if (face == 1u) return float3(0.0, 0.0, -1.0);
    if (face == 2u) return float3(1.0, 0.0, 0.0);
    if (face == 3u) return float3(-1.0, 0.0, 0.0);
    if (face == 4u) return float3(0.0, 1.0, 0.0);
    return float3(0.0, -1.0, 0.0);
}

float3 evalPaletteAlbedo(uint customIdx)
{
    if (customIdx == 0u) return float3(0.18, 0.20, 0.24);
    uint slot = (customIdx - 1u) & 3u;
    if (slot == 0u) return float3(0.85, 0.42, 0.18);
    if (slot == 1u) return float3(0.22, 0.65, 0.88);
    if (slot == 2u) return float3(0.32, 0.82, 0.46);
    return float3(0.82, 0.72, 0.28);
}

float3 evalSky(float3 dir, float3 toSun)
{
    float zenith = clamp(dir.y * 0.5 + 0.5, 0.0, 1.0);
    float3 horizon = float3(0.55, 0.68, 0.88);
    float3 zenithCol = float3(0.10, 0.24, 0.58);
    float3 sky = lerp(horizon, zenithCol, pow(zenith, 0.75));
    float sunDot = max(0.0, dot(dir, toSun));
    sky += float3(1.4, 1.1, 0.8) * pow(sunDot, 64.0);
    return sky;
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
        uint customIdx = rqPrimary.CommittedInstanceID();
        float3 n = evalCubeFaceNormal(rqPrimary.CommittedPrimitiveIndex());
        float3 albedo = evalPaletteAlbedo(customIdx);
        if (customIdx == 0u)
        {
            int cx = int(floor(hitPos.x));
            int cz = int(floor(hitPos.z));
            if (((cx + cz) & 1) != 0)
            {
                albedo *= 0.62;
            }
        }

        // Secondary RT Core shadow ray toward directional sun!
        RayDesc shadowRay;
        shadowRay.Origin = hitPos + n * 0.03;
        shadowRay.Direction = v.toSun;
        shadowRay.TMin = 0.01;
        shadowRay.TMax = 120.0;

        RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_CULL_NON_OPAQUE> rqShadow;
        rqShadow.TraceRayInline(gSceneTlas, RAY_FLAG_NONE, 0xFFu, shadowRay);
        while (rqShadow.Proceed())
        {
        }
        float shadowVis = (rqShadow.CommittedStatus() == COMMITTED_TRIANGLE_HIT) ? 0.18 : 1.0;

        float ndl = max(0.0, dot(n, v.toSun));
        float3 halfV = normalize(v.toSun - rayDir);
        float spec = pow(max(0.0, dot(n, halfV)), 28.0) * 0.35 * shadowVis;
        hdrColor = albedo * (0.16 + 2.1 * ndl * shadowVis) + float3(spec, spec, spec);

        if (customIdx != 0u && customIdx == v.selectedCustomIndex)
        {
            float rim = pow(1.0 - max(0.0, dot(n, -rayDir)), 2.5);
            hdrColor += float3(2.2, 1.6, 0.25) * (0.25 + rim);
        }

        float fogFactor = clamp(1.0 - exp(-0.012 * tHit), 0.0, 0.85);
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
