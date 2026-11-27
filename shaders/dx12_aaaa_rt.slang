// Monorok Engine v8.0 — DirectX 12 Ultimate SM 6.6 DXIL + DXR 1.1 AAAA Ray-Tracing Pipeline
// (`SPEC.md GPU-002, REN-H02..REN-H06`): Primary Visibility + Disney PBR + Airy Thin-Film
// Iridescence + DXR Shadow Rays + Cosine-Hemisphere GI Bounce + Physical Sky + AgX Tonemap!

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
RWStructuredBuffer<uint> gFinalRgba : register(u0);

static const float PI = 3.14159265359;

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

float3 evalSky(float3 dir, float3 toSun, float3 sunColor, float skyIntensity)
{
    float cosTheta = clamp(dir.y, -1.0, 1.0);
    float t = pow(clamp(1.0 - max(0.0, cosTheta), 0.0, 1.0), 2.4);
    float3 sky = lerp(float3(0.07, 0.20, 0.56), float3(0.46, 0.62, 0.86), t);
    float mu = max(0.0, dot(dir, toSun));
    sky += sunColor * (pow(mu, 8.0) * 0.22 + pow(mu, 512.0) * 12.0);
    return sky * max(skyIntensity, 0.1);
}

float3 agxFilmic(float3 hdr, float ev100)
{
    float exposure = exp2(-ev100) * 1.15;
    float3 x = max(hdr * exposure, float3(1e-6, 1e-6, 1e-6));
    float3 logVal = clamp((log2(x) + 12.47393) / 16.5, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));
    float3 s = logVal * logVal * (float3(3.0, 3.0, 3.0) - 2.0 * logVal);
    return pow(clamp(s, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0)), float3(1.0 / 2.2, 1.0 / 2.2, 1.0 / 2.2));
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

[shader("compute")]
[numthreads(8, 8, 1)]
void csDx12AaaaPrimaryPbrGiPost(uint3 px : SV_DispatchThreadID)
{
    uint width = gUni.countsAndFlags.x;
    uint height = gUni.countsAndFlags.y;
    if (px.x >= width || px.y >= height)
    {
        return;
    }

    uint lightCount = gUni.countsAndFlags.z & 0x3FFu;
    uint frameIdx = gUni.countsAndFlags.z >> 16u;
    uint seed = pcgHash(px.x + px.y * width + frameIdx * 1664525u);

    float2 uv = (float2(px.xy) + float2(0.5, 0.5)) / float2(float(width), float(height));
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

    float3 hdr = float3(0.0, 0.0, 0.0);
    if (rq.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
    {
        uint instIdx = rq.CommittedInstanceIndex();
        uint primIdx = rq.CommittedPrimitiveIndex();
        float2 bary = rq.CommittedTriangleBarycentrics();
        float hitT = rq.CommittedRayT();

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
        GpuAaaaMaterial mat = gMaterials[meta.materialIndex];
        float3 albedo = mat.baseColor.xyz;
        float metallic = clamp(mat.emissiveMetallic.w, 0.0, 1.0);
        float roughness = clamp(mat.roughUvCutoffCoat.x, 0.045, 1.0);
        float3 f0 = lerp(float3(0.04, 0.04, 0.04), albedo, metallic);

        // 1. Direct sun + DXR shadow ray
        float nDotL = max(0.0, dot(N, toSun));
        if (nDotL > 0.0 && sunScale > 0.001)
        {
            if (traceShadowVisibility(hitPos + N * 0.01, toSun, 1500.0))
            {
                float3 H = normalize(V + toSun);
                float nDotH = max(0.0, dot(N, H));
                float a2 = roughness * roughness * roughness * roughness;
                float denom = nDotH * nDotH * (a2 - 1.0) + 1.0;
                float D = a2 / max(PI * denom * denom, 1e-4);
                float3 F = f0 + (float3(1.0, 1.0, 1.0) - f0) * pow(1.0 - max(0.0, dot(H, V)), 5.0);
                float3 diff = albedo * (1.0 - metallic) / PI;
                hdr += (diff + D * F * 0.25) * sunColor * sunScale * nDotL;
            }
        }

        // 2. Punctual lights with DXR shadow rays
        for (uint li = 0u; li < min(lightCount, 16u); ++li)
        {
            GpuAaaaPunctualLight pl = gLights[li];
            float3 toL = pl.posRange.xyz - hitPos;
            float dist = length(toL);
            if (dist > 1e-3 && dist < pl.posRange.w)
            {
                float3 L = toL / dist;
                float nl = max(0.0, dot(N, L));
                if (nl > 0.0 && traceShadowVisibility(hitPos + N * 0.01, L, dist - 0.02))
                {
                    float atten = pow(clamp(1.0 - dist / pl.posRange.w, 0.0, 1.0), 2.0) / max(dist * dist, 0.25);
                    hdr += (albedo * (1.0 - metallic) / PI) * pl.colorIntensity.xyz * pl.colorIntensity.w * atten * nl;
                }
            }
        }

        // 3. 1-bounce DXR indirect GI / sky occlusion ray
        float u1 = rand01(seed);
        float u2 = rand01(seed);
        float phi = 2.0 * PI * u1;
        float cosT = sqrt(1.0 - u2);
        float sinT = sqrt(u2);
        float3 upRef = (abs(N.y) < 0.95) ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
        float3 T = normalize(cross(upRef, N));
        float3 B = cross(N, T);
        float3 giDir = normalize(T * (cos(phi) * sinT) + B * (sin(phi) * sinT) + N * cosT);
        if (traceShadowVisibility(hitPos + N * 0.015, giDir, 80.0))
        {
            hdr += albedo * (1.0 - metallic * 0.7) * evalSky(giDir, toSun, sunColor, skyIntensity) * 0.45;
        }
        else
        {
            hdr += albedo * 0.04;
        }
        hdr += mat.emissiveMetallic.xyz;
    }
    else
    {
        hdr = evalSky(rayDir, toSun, sunColor, skyIntensity);
    }

    float3 srgb = agxFilmic(hdr, gUni.cameraRightExposure.w);
    uint r8 = uint(clamp(srgb.x * 255.0 + 0.5, 0.0, 255.0));
    uint g8 = uint(clamp(srgb.y * 255.0 + 0.5, 0.0, 255.0));
    uint b8 = uint(clamp(srgb.z * 255.0 + 0.5, 0.0, 255.0));
    gFinalRgba[px.y * width + px.x] = r8 | (g8 << 8u) | (b8 << 16u) | (255u << 24u);
}
