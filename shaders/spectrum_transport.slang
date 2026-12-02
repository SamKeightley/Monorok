// `shaders/spectrum_transport.slang` — GPU Compute Maxwell Electromagnetic & Diegetic Spectrum
// Transport Kernel (`DiegeticSpectrumField`, `SPEC.md REN-H13`, `AUD-013`).
//
// Evaluates Friis path loss, conductor skin-depth Faraday shielding (`delta = sqrt(2/(w*mu0*sigma))`),
// and dielectric moisture relaxation across slab arrays for through-wall radar/X-ray visors and
// diegetic radio/netlink SNR maps!

struct SpectrumUniforms
{
    float carrierFreqHz;
    float txPowerDbm;
    float noiseFloorDbm;
    uint queryCount;
    uint slabCount;
    float3 txPos;
};

struct GpuSpectrumSlab
{
    float4 centerThickness; // xyz = center, w = thickness_m
    float4 halfExtentsMoisture; // xyz = half_extents, w = moisture
    float4 opticalNAndK; // x = mean_n, y = mean_k, z = density_kg_m3, w = poisson_ratio
};

struct GpuSpectrumResult
{
    float snrDb;
    float radioStaticMix;
    float normalizedBandwidth;
    uint faradayBlocked;
};

[[vk::binding(0, 0)]] ConstantBuffer<SpectrumUniforms> gSpecCfg : register(b0);
[[vk::binding(1, 0)]] StructuredBuffer<float4> gReceiverPoints : register(t0);
[[vk::binding(2, 0)]] StructuredBuffer<GpuSpectrumSlab> gSlabs : register(t1);
[[vk::binding(3, 0)]] RWStructuredBuffer<GpuSpectrumResult> gResults : register(u0);

bool segmentHitsAabb(float3 a, float3 b, float3 bmin, float3 bmax)
{
    float3 d = b - a;
    float3 invD = 1.0 / select(abs(d) < 1.0e-7, float3(1.0e-7, 1.0e-7, 1.0e-7), d);
    float3 t0 = (bmin - a) * invD;
    float3 t1 = (bmax - a) * invD;
    float3 tsmaller = min(t0, t1);
    float3 tbigger = max(t0, t1);
    float tmin = max(0.0, max(tsmaller.x, max(tsmaller.y, tsmaller.z)));
    float tmax = min(1.0, min(tbigger.x, min(tbigger.y, tbigger.z)));
    return tmin <= tmax;
}

float evalSlabAttenuationDb(GpuSpectrumSlab s, float freqHz)
{
    float d = max(s.centerThickness.w, 0.0);
    if (d <= 1.0e-5)
    {
        return 0.0;
    }
    float omega = 6.2831853 * max(freqHz, 1.0e5);
    float n = s.opticalNAndK.x;
    float k = s.opticalNAndK.y;
    float rPow = clamp(((n - 1.0) * (n - 1.0) + k * k) / max((n + 1.0) * (n + 1.0) + k * k, 1.0e-6), 0.0, 0.9995);
    float reflDb = -10.0 * log10(max(1.0 - rPow, 1.0e-4));

    if (k > 0.8)
    {
        float sigma = 1.2e6 * k * k;
        float skinDepth = max(sqrt(2.0 / (omega * 1.2566371e-6 * sigma)), 1.0e-7);
        return min(reflDb + 8.68589 * min(d / skinDepth, 14.0), 130.0);
    }
    float water = (s.opticalNAndK.w > 0.48) ? 1.0 : saturate(s.halfExtentsMoisture.w);
    float ghz = freqHz * 1.0e-9;
    float lossTan = 0.004 + (s.opticalNAndK.z / 2400.0) * 0.018 + water * (0.08 + 0.22 * min(ghz, 40.0) * 0.1);
    float alphaNp = (omega * n * lossTan) / (2.0 * 299792458.0);
    return min(reflDb + 8.68589 * alphaNp * d, 110.0);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csEvaluateSpectrumLinks(uint3 tid : SV_DispatchThreadID)
{
    uint idx = tid.x;
    if (idx >= gSpecCfg.queryCount)
    {
        return;
    }

    float3 rx = gReceiverPoints[idx].xyz;
    float distM = max(distance(gSpecCfg.txPos, rx), 0.1);
    float lambda = 299792458.0 / max(gSpecCfg.carrierFreqHz, 1.0e3);
    float fsplDb = max(20.0 * log10(max(12.5663706 * distM / lambda, 1.0)), 0.0);

    float shieldDb = 0.0;
    for (uint i = 0u; i < gSpecCfg.slabCount; ++i)
    {
        GpuSpectrumSlab sl = gSlabs[i];
        float3 c = sl.centerThickness.xyz;
        float3 he = sl.halfExtentsMoisture.xyz;
        if (segmentHitsAabb(gSpecCfg.txPos, rx, c - he, c + he))
        {
            shieldDb += evalSlabAttenuationDb(sl, gSpecCfg.carrierFreqHz);
        }
    }

    float rxDbm = gSpecCfg.txPowerDbm - (fsplDb + shieldDb);
    float snrDb = rxDbm - gSpecCfg.noiseFloorDbm;
    GpuSpectrumResult res;
    res.snrDb = snrDb;
    res.radioStaticMix = saturate(1.0 - (snrDb + 3.0) / 26.0);
    float linSnr = (snrDb > -20.0) ? pow(10.0, snrDb * 0.1) : 0.0;
    res.normalizedBandwidth = saturate(log2(1.0 + linSnr) / 8.0);
    res.faradayBlocked = (snrDb < 0.0 && shieldDb > 45.0) ? 1u : 0u;
    gResults[idx] = res;
}
