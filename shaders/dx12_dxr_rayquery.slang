// Monorok Engine v2.0 — DirectX 12 SM 6.5 DXIL Compute + DXR 1.1 Inline RayQuery Pass (SPEC.md GPU-002, REN-H06)

struct Dx12RayQueryUniforms
{
    uint probeCount;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct Dx12RayProbe
{
    float3 origin;
    float tMin;
    float3 direction;
    float tMax;
};

ConstantBuffer<Dx12RayQueryUniforms> gUniforms : register(b0);
RaytracingAccelerationStructure gDxrTlas : register(t0);
StructuredBuffer<Dx12RayProbe> gDxrProbes : register(t1);
RWStructuredBuffer<uint> gDxrVisOut : register(u0);

[shader("compute")]
[numthreads(64, 1, 1)]
void csDx12RayQuery(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    uint idx = dispatchThreadId.x;
    if (idx >= gUniforms.probeCount)
    {
        return;
    }

    Dx12RayProbe probe = gDxrProbes[idx];
    RayDesc ray;
    ray.Origin = probe.origin;
    ray.Direction = probe.direction;
    ray.TMin = probe.tMin;
    ray.TMax = probe.tMax;

    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_CULL_NON_OPAQUE> rq;
    rq.TraceRayInline(gDxrTlas, RAY_FLAG_NONE, 0xFFu, ray);
    while (rq.Proceed())
    {
    }

    bool hitGeometry = (rq.CommittedStatus() == COMMITTED_TRIANGLE_HIT);
    gDxrVisOut[idx] = hitGeometry ? 0u : 1u;
}
