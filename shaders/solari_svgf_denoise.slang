// Monorok Engine — Bevy Solari Replacement: SVGF Edge-Stopping À-Trous Wavelet Denoiser (SPEC.md REN-H06)
import common;

struct GpuSvgfSample
{
    float3 radiance;
    float linearDepth;
    float3 normal;
    float roughness;
};

[[vk::binding(0, 0)]]
ConstantBuffer<CameraUniforms> gCamera;

[[vk::binding(1, 0)]]
StructuredBuffer<GpuSvgfSample> gNoisySamples;

[[vk::binding(2, 0)]]
RWStructuredBuffer<uint> gDenoisedMilliLuxOut;

float evalLuma(float3 c)
{
    return dot(c, float3(0.2126, 0.7152, 0.0722));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csSvgfAtrousDenoise(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    uint idx = dispatchThreadId.x;
    uint count = 0;
    uint stride = 0;
    gNoisySamples.GetDimensions(count, stride);
    if (idx >= count)
    {
        return;
    }

    GpuSvgfSample center = gNoisySamples[idx];
    float centerLuma = evalLuma(center.radiance);

    float sumW = 0.0;
    float3 sumRad = float3(0.0, 0.0, 0.0);
    const float kernel[5] = { 0.0625, 0.25, 0.375, 0.25, 0.0625 };

    for (int tap = -2; tap <= 2; ++tap)
    {
        int qIdx = clamp(int(idx) + tap, 0, int(count) - 1);
        GpuSvgfSample q = gNoisySamples[uint(qIdx)];

        float wN = pow(max(0.0, dot(center.normal, q.normal)), 64.0);
        float wZ = exp(-abs(center.linearDepth - q.linearDepth) / max(0.1 * center.linearDepth, 0.05));
        float wL = exp(-abs(centerLuma - evalLuma(q.radiance)) / 4.0);
        float w = kernel[tap + 2] * wN * wZ * wL;

        sumW += w;
        sumRad += q.radiance * w;
    }

    float3 denoised = (sumW > 1e-6) ? (sumRad / sumW) : center.radiance;
    float outLuma = evalLuma(denoised);
    gDenoisedMilliLuxOut[idx] = uint(clamp(outLuma * 1000.0, 0.0, 4000000000.0));
}
