// `shaders/entropy_sharc.slang` — GPU Compute `65,536`-Cell Thermodynamic-Optical `EntropySHARC`
// Continuum Kernel (`SPEC.md PHY-011`, `REN-H11`).
//
// Evaluates 6-neighbor 3D Fourier heat conduction, Stefan-Boltzmann `T^4` radiative cooling,
// latent-heat moisture evaporation, and Draper-point (`798 K`) Planck blackbody photon injection
// directly into the co-addressed `65,536`-cell `SHARC` World-Space GI Radiance Cache!

struct EntropySharcUniforms
{
    float dt;
    float diffusionRate;
    float cellSizeM;
    float ambientKelvin;
    uint cellCount;
    float emissivity;
    float sharcRadianceScale;
    uint injectIntoSharc;
};

struct GpuEntropyCell
{
    float temperatureK;
    float accumulatedStressMpa;
    float moistureFraction;
    float coordTag;
};

[[vk::binding(0, 0)]] ConstantBuffer<EntropySharcUniforms> gEntropyCfg : register(b0);
[[vk::binding(1, 0)]] StructuredBuffer<GpuEntropyCell> gEntropyIn : register(t0);
[[vk::binding(2, 0)]] StructuredBuffer<int4> gCellCoords : register(t1);
[[vk::binding(3, 0)]] RWStructuredBuffer<GpuEntropyCell> gEntropyOut : register(u0);
// Co-addressed `65,536 * 4` quantized `uint` `[R_milli, G_milli, B_milli, sampleCount]` `SHARC` GI buffer.
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> gSharcAccum : register(u1);

uint hashEntropyCoord(int3 c)
{
    uint h = 2166136261u;
    h = (h ^ uint(c.x)) * 16777619u;
    h = (h ^ uint(c.y)) * 16777619u;
    h = (h ^ uint(c.z)) * 16777619u;
    return h & 65535u;
}

float3 blackbodyLinearRgb(float kelvin)
{
    float t = clamp(kelvin, 800.0, 15000.0) * 0.01;
    float r = (t <= 66.0) ? 1.0 : saturate(1.2929362 * pow(max(t - 60.0, 0.01), -0.13320476));
    float g = (t <= 66.0)
        ? saturate(0.39008158 * log(max(t, 1.0)) - 0.6318414)
        : saturate(1.1298909 * pow(max(t - 60.0, 0.01), -0.07551485));
    float b = (t >= 66.0)
        ? 1.0
        : ((t <= 19.0) ? 0.0 : saturate(0.5432068 * log(max(t - 10.0, 1.0)) - 1.1962541));
    return pow(float3(r, g, b), float3(2.2, 2.2, 2.2));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csStepEntropySharcContinuum(uint3 tid : SV_DispatchThreadID)
{
    uint idx = tid.x;
    if (idx >= gEntropyCfg.cellCount)
    {
        return;
    }

    GpuEntropyCell cur = gEntropyIn[idx];
    int4 packedCoord = gCellCoords[idx];
    if (packedCoord.w == 0)
    {
        gEntropyOut[idx] = cur;
        return;
    }

    int3 coord = packedCoord.xyz;
    float tCur = cur.temperatureK;
    float tAmb = gEntropyCfg.ambientKelvin;

    // 6-neighbor 3D discrete Laplacian across spatial-hash neighbors.
    static const int3 kOffsets[6] = {
        int3(1, 0, 0), int3(-1, 0, 0),
        int3(0, 1, 0), int3(0, -1, 0),
        int3(0, 0, 1), int3(0, 0, -1)
    };
    float laplacian = 0.0;
    [unroll]
    for (int k = 0; k < 6; ++k)
    {
        int3 nc = coord + kOffsets[k];
        uint nIdx = hashEntropyCoord(nc);
        int4 nbCoord = gCellCoords[nIdx];
        bool match = (nbCoord.w != 0) && all(nbCoord.xyz == nc);
        float tNb = match ? gEntropyIn[nIdx].temperatureK : tAmb;
        laplacian += (tNb - tCur);
    }

    float dt = clamp(gEntropyCfg.dt, 0.0, 0.1);
    float diff = clamp(gEntropyCfg.diffusionRate * dt, 0.0, 0.14);
    float t2 = tCur * tCur;
    float amb2 = tAmb * tAmb;
    float radLoss = 1.8e-11 * ((t2 * t2) - (amb2 * amb2)) * dt;
    float convLoss = 0.08 * (tCur - tAmb) * dt;

    GpuEntropyCell nextCell = cur;
    nextCell.temperatureK = clamp(tCur + diff * laplacian - radLoss - convLoss, 20.0, 8000.0);
    if (nextCell.temperatureK > 330.0 && nextCell.moistureFraction > 0.0)
    {
        float evap = min((nextCell.temperatureK - 330.0) * 0.008 * dt, nextCell.moistureFraction);
        nextCell.moistureFraction -= evap;
    }
    nextCell.accumulatedStressMpa *= max(1.0 - 0.02 * dt, 0.0);
    gEntropyOut[idx] = nextCell;

    // Draper-point (`798 K`) Planck blackbody emission injected directly into `SHARC` GI!
    if (gEntropyCfg.injectIntoSharc != 0u && nextCell.temperatureK > 798.0)
    {
        float3 bbChroma = blackbodyLinearRgb(nextCell.temperatureK);
        float exitanceKw = gEntropyCfg.emissivity * 5.6703744e-11
            * max((nextCell.temperatureK * nextCell.temperatureK * nextCell.temperatureK * nextCell.temperatureK) - (amb2 * amb2), 0.0);
        float3 hdrRad = bbChroma * clamp(exitanceKw * 0.055 * gEntropyCfg.sharcRadianceScale, 0.0, 64.0);
        uint base = idx * 4u;
        uint rQuant = uint(clamp(hdrRad.r * 1024.0, 0.0, 65535.0));
        uint gQuant = uint(clamp(hdrRad.g * 1024.0, 0.0, 65535.0));
        uint bQuant = uint(clamp(hdrRad.b * 1024.0, 0.0, 65535.0));
        if ((rQuant | gQuant | bQuant) != 0u)
        {
            InterlockedAdd(gSharcAccum[base + 0u], rQuant);
            InterlockedAdd(gSharcAccum[base + 1u], gQuant);
            InterlockedAdd(gSharcAccum[base + 2u], bQuant);
            InterlockedAdd(gSharcAccum[base + 3u], 1u);
        }
    }
}
