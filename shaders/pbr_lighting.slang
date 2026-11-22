// Monorok Engine — Tile-Classified Metallic-Roughness PBR & AgX Post Pass (REN-M03, REN-003, REN-004)
import common;

struct PbrDirectionalSun
{
    float3 directionToLight;
    float illuminanceLux;
    float3 baseColor;
    float roughness;
};

[[vk::binding(0, 0)]]
ConstantBuffer<PbrDirectionalSun> gSun;

[[vk::binding(1, 0)]]
RWTexture2D<float4> gOutBackbuffer;

[shader("compute")]
[numthreads(8, 8, 1)]
void csShadePbr(uint3 pixel : SV_DispatchThreadID)
{
    float3 N = float3(0.0, 1.0, 0.0);
    float3 V = normalize(float3(0.0, 0.6, 0.8));
    float3 L = normalize(gSun.directionToLight);
    float3 H = normalize(V + L);

    float ndotl = max(dot(N, L), 0.0);
    float ndoth = max(dot(N, H), 0.0);
    float alpha = max(gSun.roughness * gSun.roughness, 0.002);
    float a2 = alpha * alpha;
    float denom = (ndoth * ndoth * (a2 - 1.0) + 1.0);
    float ggxD = a2 / max(3.14159265 * denom * denom, 1e-5);

    float3 radiance = (gSun.baseColor * (1.0 / 3.14159265) + float3(ggxD * 0.04)) * ndotl * (gSun.illuminanceLux * 0.00001);
    float3 mapped = applyAgxFilmic(radiance, 1.0);
    gOutBackbuffer[pixel.xy] = float4(mapped, 1.0);
}
