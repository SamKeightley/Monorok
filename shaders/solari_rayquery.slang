// Monorok Engine — Bevy Solari Replacement: Hardware VK_KHR_ray_query Shadow & GI Probe Pass (SPEC.md REN-H06)

struct RayProbeDesc
{
    float3 origin;
    float tMin;
    float3 direction;
    float tMax;
};

[[vk::binding(0, 0)]]
RaytracingAccelerationStructure gSceneTlas;

[[vk::binding(1, 0)]]
StructuredBuffer<RayProbeDesc> gProbes;

[[vk::binding(2, 0)]]
RWStructuredBuffer<uint> gVisibilityOut;

[shader("compute")]
[numthreads(64, 1, 1)]
void csSolariRayQuery(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    uint idx = dispatchThreadId.x;
    uint count = 0;
    uint stride = 0;
    gProbes.GetDimensions(count, stride);
    if (idx >= count)
    {
        return;
    }

    RayProbeDesc probe = gProbes[idx];
    RayDesc ray;
    ray.Origin = probe.origin;
    ray.Direction = probe.direction;
    ray.TMin = probe.tMin;
    ray.TMax = probe.tMax;

    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_CULL_NON_OPAQUE> rq;
    rq.TraceRayInline(gSceneTlas, RAY_FLAG_NONE, 0xFFu, ray);
    while (rq.Proceed())
    {
    }

    // 0 = occluded by BLAS/TLAS geometry (`COMMITTED_TRIANGLE_HIT`), 1 = unoccluded sky/direct visibility!
    bool hitGeometry = (rq.CommittedStatus() == COMMITTED_TRIANGLE_HIT);
    gVisibilityOut[idx] = hitGeometry ? 0u : 1u;
}
