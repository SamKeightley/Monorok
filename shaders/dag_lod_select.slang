// Monorok Engine — Crack-Free Meshlet DAG Continuous LOD Cut Pass (SPEC.md REN-H01)
import common;

struct GpuDagNode
{
    float3 center;
    float maxSelfError;
    float3 parentCenter;
    float minParentError;
};

[[vk::binding(0, 0)]]
ConstantBuffer<CameraUniforms> gCamera;

[[vk::binding(1, 0)]]
StructuredBuffer<GpuDagNode> gDagNodes;

[[vk::binding(2, 0)]]
RWStructuredBuffer<uint> gSelectedLodMask;

[shader("compute")]
[numthreads(64, 1, 1)]
void csSelectDagLod(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    uint idx = dispatchThreadId.x;
    uint count = 0;
    uint stride = 0;
    gDagNodes.GetDimensions(count, stride);
    if (idx >= count)
    {
        return;
    }

    GpuDagNode node = gDagNodes[idx];
    float distSelf = max(length(node.center - gCamera.cameraWorldPos), 0.001);
    float distParent = max(length(node.parentCenter - gCamera.cameraWorldPos), 0.001);

    float projSelfErr = node.maxSelfError / distSelf;
    float projParentErr = node.minParentError / distParent;

    // Monotonic DAG cut: select cluster iff its own error is acceptable AND its parent is too coarse.
    float threshold = 0.05;
    bool selected = (projSelfErr <= threshold) && (projParentErr > threshold);
    gSelectedLodMask[idx] = selected ? 1u : 0u;
}
