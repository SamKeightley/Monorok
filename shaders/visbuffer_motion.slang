// Monorok Engine — 64-Bit Visibility Buffer Decode & Screen-Space Motion Vectors (REN-M02, REN-008)
import common;

[[vk::binding(0, 0)]]
ConstantBuffer<CameraUniforms> gCamera;

[[vk::binding(1, 0)]]
StructuredBuffer<GpuInstanceData> gInstances;

[[vk::binding(2, 0)]]
StructuredBuffer<uint2> gVisBuffer64;

[[vk::binding(3, 0)]]
RWTexture2D<float2> gMotionVectors;

[shader("compute")]
[numthreads(8, 8, 1)]
void csResolveMotionVectors(uint3 tid : SV_DispatchThreadID)
{
    uint flatIdx = tid.y * 1920u + tid.x;
    uint2 packedVis = gVisBuffer64[flatIdx];
    uint instanceId = packedVis.y;

    if (packedVis.x == 0u && packedVis.y == 0u)
    {
        gMotionVectors[tid.xy] = float2(0.0, 0.0);
        return;
    }

    GpuInstanceData inst = gInstances[instanceId];
    float4 worldCurr = mul(inst.worldFromLocal, float4(0.0, 0.0, 0.0, 1.0));
    float4 worldPrev = mul(inst.prevWorldFromLocal, float4(0.0, 0.0, 0.0, 1.0));

    float4 clipCurr = mul(gCamera.clipFromWorld, worldCurr);
    float4 clipPrev = mul(gCamera.prevClipFromWorld, worldPrev);

    float2 ndcCurr = clipCurr.xy / max(abs(clipCurr.w), 1e-5);
    float2 ndcPrev = clipPrev.xy / max(abs(clipPrev.w), 1e-5);
    gMotionVectors[tid.xy] = (ndcCurr - ndcPrev) * 0.5;
}

