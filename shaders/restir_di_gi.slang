// Monorok Engine — Spatiotemporal ReSTIR DI/GI Reservoir Resampling Pass (SPEC.md REN-H02..REN-H04)
import common;

struct GpuLightCandidate
{
    float3 position;
    float intensityLumens;
    float3 radianceColor;
    float surfaceRoughness;
};

[[vk::binding(0, 0)]]
ConstantBuffer<CameraUniforms> gCamera;

[[vk::binding(1, 0)]]
StructuredBuffer<GpuLightCandidate> gCandidates;

[[vk::binding(2, 0)]]
RWStructuredBuffer<uint> gReservoirMilliLuxOut;

uint xorshift32(uint state)
{
    uint x = (state == 0u) ? 0x6D2B79F5u : state;
    x ^= x << 13u;
    x ^= x >> 17u;
    x ^= x << 5u;
    return x;
}

float evalTargetPdf(GpuLightCandidate c, float3 shadingPos)
{
    float3 toLight = c.position - shadingPos;
    float distSq = max(dot(toLight, toLight), 0.25);
    float luma = dot(c.radianceColor, float3(0.2126, 0.7152, 0.0722));
    float roughScale = lerp(2.0, 0.5, clamp(c.surfaceRoughness, 0.04, 1.0));
    return max((c.intensityLumens * luma * roughScale) / distSq, 0.0);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csRestirResample(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    uint idx = dispatchThreadId.x;
    uint count = 0;
    uint stride = 0;
    gCandidates.GetDimensions(count, stride);
    if (idx >= count)
    {
        return;
    }

    // Weighted Reservoir Sampling (WRS) with M <= 20 confidence cap (`REN-H04`).
    float3 shadingPos = gCamera.cameraWorldPos + float3(0.0, 0.0, -4.0);
    uint rng = xorshift32(idx * 9781u + 1u);

    float wSum = 0.0;
    float selectedPdf = 0.0;
    uint mCount = 0u;

    for (uint s = 0u; s < 2u; ++s)
    {
        uint candIdx = (idx + s) % count;
        GpuLightCandidate cand = gCandidates[candIdx];
        float pHat = evalTargetPdf(cand, shadingPos);
        float sourcePdf = 1.0 / float(max(count, 1u));
        float risWeight = pHat / sourcePdf;

        wSum += risWeight;
        mCount = min(mCount + 1u, 20u);
        rng = xorshift32(rng);
        float rand01 = float(rng & 0x00FFFFFFu) / 16777216.0;
        if (wSum > 0.0 && (rand01 * wSum) <= risWeight)
        {
            selectedPdf = pHat;
        }
    }

    float unbiasedW = (selectedPdf > 1e-6 && mCount > 0u) ? (wSum / (float(mCount) * selectedPdf)) : 0.0;
    float resolvedLux = selectedPdf * unbiasedW;
    gReservoirMilliLuxOut[idx] = uint(clamp(resolvedLux * 1000.0, 0.0, 4000000000.0));
}
