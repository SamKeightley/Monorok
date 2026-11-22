// Monorok Engine — GPU-Driven Meshlet Frustum & Normal-Cone Culling Pass (REN-M01, REN-H01)
import common;

[[vk::binding(0, 0)]]
ConstantBuffer<CameraUniforms> gCamera;

[[vk::binding(1, 0)]]
StructuredBuffer<GpuMeshletBound> gMeshletBounds;

[[vk::binding(2, 0)]]
RWStructuredBuffer<uint> gVisibleMeshletIndices;

[shader("compute")]
[numthreads(64, 1, 1)]
void csCullMeshlets(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    uint clusterIdx = dispatchThreadId.x;
    uint totalClusters = 0;
    uint stride = 0;
    gMeshletBounds.GetDimensions(totalClusters, stride);
    if (clusterIdx >= totalClusters)
    {
        return;
    }

    GpuMeshletBound bound = gMeshletBounds[clusterIdx];
    float3 toCluster = normalize(bound.center - gCamera.cameraWorldPos);

    // Backface cluster cone culling: discard if entire normal cone faces away from camera.
    bool coneVisible = dot(toCluster, bound.coneAxis) < bound.coneCutoffCos || bound.coneCutoffCos <= -0.99;
    gVisibleMeshletIndices[clusterIdx] = coneVisible ? 1u : 0u;
}
