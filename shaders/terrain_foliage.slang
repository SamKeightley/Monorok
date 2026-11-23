// Monorok Engine v3.0 — GPU Clipmap Terrain Morphing, 4-Layer PBR Splatting & Wind Foliage Culling

struct GpuTerrainWindUniforms
{
    float3 cameraPos;
    float maxDrawDist;
    float2 windDir;
    float timeSecs;
    float snowLineMeters;
    float outerRingRadius;
    float pad0;
    float pad1;
    float pad2;
};

struct GpuTerrainSampleIn
{
    float3 worldPos;
    float heightMeters;
    float3 surfaceNormal;
    float seedPhase;
};

[[vk::binding(0, 0)]]
ConstantBuffer<GpuTerrainWindUniforms> gTerrainUni;

[[vk::binding(1, 0)]]
StructuredBuffer<GpuTerrainSampleIn> gSamples;

[[vk::binding(2, 0)]]
RWStructuredBuffer<uint> gPackedOut;

float4 evalSplatWeights(float heightM, float normalY, float snowLineM)
{
    float rock = clamp((0.82 - normalY) * 4.5, 0.0, 1.0);
    float snow = clamp((heightM - snowLineM) * 0.15, 0.0, 1.0) * (1.0 - rock * 0.85);
    float dirt = clamp((0.92 - normalY) * 3.0, 0.0, 1.0) * (1.0 - rock) * (1.0 - snow);
    float grass = max(1.0 - (rock + snow + dirt), 0.0);
    float sumW = max(grass + dirt + rock + snow, 1e-5);
    return float4(grass, dirt, rock, snow) / sumW;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csEvaluateTerrainAndFoliage(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    uint idx = dispatchThreadId.x;
    uint count = 0;
    uint stride = 0;
    gSamples.GetDimensions(count, stride);
    if (idx >= count)
    {
        return;
    }

    GpuTerrainSampleIn s = gSamples[idx];
    float dist = length(s.worldPos - gTerrainUni.cameraPos);
    if (dist > gTerrainUni.maxDrawDist)
    {
        gPackedOut[idx] = 0u;
        return;
    }

    float4 splat = evalSplatWeights(s.heightMeters, s.surfaceNormal.y, gTerrainUni.snowLineMeters);
    float morphAlpha = clamp((dist - gTerrainUni.outerRingRadius * 0.8) / max(gTerrainUni.outerRingRadius * 0.2, 1.0), 0.0, 1.0);
    float sway = sin(gTerrainUni.timeSecs * 2.3 + s.seedPhase) * 0.5 + 0.5;
    uint grassByte = uint(round(splat.x * 255.0));
    uint rockByte = uint(round(splat.z * 255.0));
    uint morphByte = uint(round(morphAlpha * 127.0));
    uint swayByte = uint(round(sway * 127.0));
    gPackedOut[idx] = 0x80000000u | (morphByte << 20u) | (swayByte << 12u) | ((rockByte >> 2u) << 6u) | (grassByte >> 2u);
}
