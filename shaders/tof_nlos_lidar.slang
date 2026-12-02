// `shaders/tof_nlos_lidar.slang` — GPU Compute Confocal Non-Line-of-Sight (`NLOS`) Ellipsoidal
// Transient Backprojector & Femto-Photography Time-Gate Kernel (`SPEC.md REN-H14`).

struct NlosUniforms
{
    float3 sensorPos;
    float opticalBinWidthM;
    float3 volumeMin;
    uint relayCount;
    float3 volumeSpan;
    uint binCount;
    uint3 gridDims;
    uint pad0;
};

struct GpuRelayPatch
{
    float4 posAndPad;
    float4 normalAndPad;
};

[[vk::binding(0, 0)]] ConstantBuffer<NlosUniforms> gNlos : register(b0);
[[vk::binding(1, 0)]] StructuredBuffer<GpuRelayPatch> gRelays : register(t0);
[[vk::binding(2, 0)]] StructuredBuffer<float> gHistogramBins : register(t1);
[[vk::binding(3, 0)]] RWStructuredBuffer<float> gVoxelConfidenceOut : register(u0);

[shader("compute")]
[numthreads(64, 1, 1)]
void csBackprojectNlosTransientGrid(uint3 tid : SV_DispatchThreadID)
{
    uint nx = max(gNlos.gridDims.x, 1u);
    uint ny = max(gNlos.gridDims.y, 1u);
    uint nz = max(gNlos.gridDims.z, 1u);
    uint total = nx * ny * nz;
    uint lin = tid.x;
    if (lin >= total)
    {
        return;
    }

    uint ix = lin % nx;
    uint iy = (lin / nx) % ny;
    uint iz = lin / (nx * ny);
    float3 uvw = (float3(float(ix), float(iy), float(iz)) + 0.5) / float3(float(nx), float(ny), float(nz));
    float3 p = gNlos.volumeMin + uvw * gNlos.volumeSpan;

    float accum = 0.0;
    float invBinW = 1.0 / max(gNlos.opticalBinWidthM, 0.02);
    for (uint r = 0u; r < gNlos.relayCount; ++r)
    {
        float3 wPos = gRelays[r].posAndPad.xyz;
        float3 wNorm = gRelays[r].normalAndPad.xyz;
        float3 toV = p - wPos;
        float dHidden = length(toV);
        if (dHidden <= 0.05 || dot(toV, wNorm) <= 0.0)
        {
            continue;
        }
        float dLeg1 = distance(gNlos.sensorPos, wPos);
        float totalPathM = 2.0 * dLeg1 + 2.0 * dHidden;
        uint bIdx = uint(round(totalPathM * invBinW));
        if (bIdx < gNlos.binCount)
        {
            float val = gHistogramBins[r * gNlos.binCount + bIdx];
            accum += val * (1.0 + dHidden * dHidden);
        }
    }

    gVoxelConfidenceOut[lin] = accum;
}
