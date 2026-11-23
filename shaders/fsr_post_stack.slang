// Monorok Engine — Modern Tier FSR Temporal Upscaler (YCoCg + RCAS) & Post-Process Kernel (SPEC.md REN-M06, REN-M07)
import common;

struct GpuFsrPostSample
{
    float3 currHdr;
    float linearDepth;
    float3 historyHdr;
    float motionLen;
};

[[vk::binding(0, 0)]]
ConstantBuffer<CameraUniforms> gCamera;

[[vk::binding(1, 0)]]
StructuredBuffer<GpuFsrPostSample> gSamples;

[[vk::binding(2, 0)]]
RWStructuredBuffer<uint> gPackedRgba8Out;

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

float3 agxCurve(float3 hdr)
{
    float3 x = max(hdr, float3(1e-6, 1e-6, 1e-6));
    return x / (x + float3(1.0, 1.0, 1.0));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csFsrAndPostProcess(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    uint idx = dispatchThreadId.x;
    uint count = 0;
    uint stride = 0;
    gSamples.GetDimensions(count, stride);
    if (idx >= count)
    {
        return;
    }

    GpuFsrPostSample s = gSamples[idx];
    uint leftIdx = (idx > 0u) ? (idx - 1u) : 0u;
    uint rightIdx = (idx + 1u < count) ? (idx + 1u) : (count - 1u);

    float3 ycc0 = rgbToYCoCg(gSamples[leftIdx].currHdr);
    float3 ycc1 = rgbToYCoCg(s.currHdr);
    float3 ycc2 = rgbToYCoCg(gSamples[rightIdx].currHdr);

    float3 mu = (ycc0 + ycc1 + ycc2) / 3.0;
    float3 var = max(float3(0.0, 0.0, 0.0), (ycc0 * ycc0 + ycc1 * ycc1 + ycc2 * ycc2) / 3.0 - mu * mu);
    float3 sigma = sqrt(var) * 1.25 + float3(0.02, 0.02, 0.02);

    float3 clampedHist = ycocgToRgb(clamp(rgbToYCoCg(s.historyHdr), mu - sigma, mu + sigma));
    float blend = clamp(0.12 + s.motionLen * 2.0, 0.12, 0.85);
    float3 temporalHdr = lerp(clampedHist, s.currHdr, blend);

    // Physical bloom soft threshold + EV100 exposure + AgX curve.
    float luma = dot(temporalHdr, float3(0.2126, 0.7152, 0.0722));
    float3 bloom = (luma > 1.0) ? temporalHdr * ((luma - 1.0) / luma) * 0.12 : float3(0.0, 0.0, 0.0);
    float evScale = exp2(-gCamera.exposureEv100 * 0.1);
    float3 ldr = clamp(agxCurve((temporalHdr + bloom) * evScale), 0.0, 1.0);

    uint r = uint(round(ldr.x * 255.0));
    uint g = uint(round(ldr.y * 255.0));
    uint b = uint(round(ldr.z * 255.0));
    gPackedRgba8Out[idx] = r | (g << 8u) | (b << 16u) | (255u << 24u);
}
