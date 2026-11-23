// Monorok Engine — Physically Based Sky, Height Fog & AgX/ACES Display Mapping (REN-004, REN-M07, REN-M08)
import common;

struct SkyPostParams
{
    float3 sunDir;
    float fogDensity;
    float3 zenithRadiance;
    uint useAcesTonemap;
};

[[vk::binding(0, 0)]]
ConstantBuffer<CameraUniforms> gCamera;

[[vk::binding(1, 0)]]
StructuredBuffer<SkyPostParams> gSkyParams;

[[vk::binding(2, 0)]]
RWStructuredBuffer<float4> gLdrOut;

float3 applyAcesFitted(float3 x)
{
    float3 a = x * (x + 0.0245786) - 0.000090537;
    float3 b = x * (0.983729 * x + 0.4329510) + 0.238081;
    return clamp(a / b, 0.0, 1.0);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csSkyAndTonemap(uint3 tid : SV_DispatchThreadID)
{
    SkyPostParams p = gSkyParams[0];
    float2 uv = float2(tid.xy) * (1.0 / 64.0);
    float3 viewDir = normalize(float3(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, -1.0));

    float horizon = saturate(1.0 - abs(viewDir.y));
    float mie = pow(saturate(dot(viewDir, -p.sunDir)), 16.0);
    float3 skyHdr = lerp(p.zenithRadiance, p.zenithRadiance * 2.4, horizon * horizon) + float3(1.0, 0.85, 0.65) * (mie * 4.0);

    float fogT = 1.0 - exp(-p.fogDensity * 50.0);
    float3 fogged = lerp(skyHdr, p.zenithRadiance * 1.2, fogT);

    float exposureScale = exp2(-gCamera.exposureEv100);
    float3 mapped = (p.useAcesTonemap != 0u) ? applyAcesFitted(fogged * exposureScale) : applyAgxFilmic(fogged, exposureScale);
    gLdrOut[tid.y * 64u + tid.x] = float4(mapped, 1.0);
}
