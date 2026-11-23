// Monorok Engine v2.0 — GPU Compute Divergence-Free Curl-Noise Particle & Plane-Bounce VFX Pass

struct GpuVfxSimUniforms
{
    float3 gravity;
    float dtSec;
    float3 emitterOrigin;
    float drag;
    float curlStrength;
    float curlFrequency;
    float floorY;
    float restitution;
};

struct GpuVfxParticle
{
    float3 position;
    float ageSec;
    float3 velocity;
    float lifetimeSec;
};

[[vk::binding(0, 0)]]
ConstantBuffer<GpuVfxSimUniforms> gSim;

[[vk::binding(1, 0)]]
StructuredBuffer<GpuVfxParticle> gParticlesIn;

[[vk::binding(2, 0)]]
RWStructuredBuffer<uint> gParticleSpeedMmOut;

float3 evalCurlNoise(float3 p, float freq)
{
    float3 q = p * max(0.01, freq);
    return float3(
        cos(q.y) - cos(q.z),
        cos(q.z) - cos(q.x),
        cos(q.x) - cos(q.y)
    );
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csSimulateVfxParticles(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    uint idx = dispatchThreadId.x;
    uint count = 0;
    uint stride = 0;
    gParticlesIn.GetDimensions(count, stride);
    if (idx >= count)
    {
        return;
    }

    GpuVfxParticle p = gParticlesIn[idx];
    float newAge = p.ageSec + gSim.dtSec;
    if (newAge >= p.lifetimeSec)
    {
        gParticleSpeedMmOut[idx] = 0u;
        return;
    }

    float3 curl = evalCurlNoise(p.position, gSim.curlFrequency) * gSim.curlStrength;
    float3 vel = (p.velocity + (gSim.gravity + curl) * gSim.dtSec) * max(0.0, 1.0 - gSim.drag * gSim.dtSec);
    float3 pos = p.position + vel * gSim.dtSec;
    if (pos.y < gSim.floorY)
    {
        pos.y = gSim.floorY;
        if (vel.y < 0.0)
        {
            vel.y = -vel.y * gSim.restitution;
        }
    }

    // Encode alive bit in bit 31 + speed in mm/s in low 31 bits!
    uint speedMm = min(uint(round(length(vel) * 1000.0)), 0x7FFFFFFFu);
    gParticleSpeedMmOut[idx] = 0x80000000u | speedMm;
}
