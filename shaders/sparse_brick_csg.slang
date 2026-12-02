// `shaders/sparse_brick_csg.slang` — GPU Compute `8^3` Sparse-Brick Signed-Distance CSG Evaluator
// (`LiveProceduralBlas`, `SPEC.md REN-H12`).
//
// Evaluates the `64`-byte `GpuSdfEditOp` stack (`BoxUnion`, `BoxCarve`, `SphereUnion`,
// `SphereCarve`, `CapsuleCarve` with polynomial smooth-min/max blending) across dirty `9x9x9`
// brick corner lattices in VRAM for zero-stall same-frame meshlet & `BLAS` updates!

struct SparseBrickCsgUniforms
{
    float voxelSizeM;
    uint editOpCount;
    uint dirtyBrickCount;
    uint pad0;
};

struct GpuSdfEditOp
{
    uint4 kindAndMat;
    float4 posRadius;
    float4 extentsSmooth;
    float4 extraParams;
};

[[vk::binding(0, 0)]] ConstantBuffer<SparseBrickCsgUniforms> gCsgCfg : register(b0);
[[vk::binding(1, 0)]] StructuredBuffer<GpuSdfEditOp> gEditOps : register(t0);
[[vk::binding(2, 0)]] StructuredBuffer<int4> gDirtyBrickCoords : register(t1);
// `dirtyBrickCount * 729` (`9 * 9 * 9`) signed distance samples.
[[vk::binding(3, 0)]] RWStructuredBuffer<float> gBrickSdfOut : register(u0);

float smoothMinPoly(float a, float b, float k)
{
    if (k <= 1.0e-5)
    {
        return min(a, b);
    }
    float h = saturate(0.5 + 0.5 * (b - a) / k);
    return lerp(b, a, h) - k * h * (1.0 - h);
}

float smoothMaxPoly(float a, float b, float k)
{
    return -smoothMinPoly(-a, -b, k);
}

float evalEditPrimitive(float3 p, GpuSdfEditOp op)
{
    float3 c = op.posRadius.xyz;
    float r = op.posRadius.w;
    float3 ext = op.extentsSmooth.xyz;
    uint kind = op.kindAndMat.x;
    if (kind == 0u || kind == 1u)
    {
        float3 q = abs(p - c) - ext;
        return length(max(q, float3(0.0, 0.0, 0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
    }
    if (kind == 4u)
    {
        float3 pa = p - c;
        float3 ba = ext - c;
        float h = saturate(dot(pa, ba) / max(dot(ba, ba), 1.0e-6));
        return length(pa - ba * h) - r;
    }
    return length(p - c) - r;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csEvaluateSparseBrickSdf(uint3 tid : SV_DispatchThreadID)
{
    uint totalSamples = gCsgCfg.dirtyBrickCount * 729u;
    uint linearIdx = tid.x;
    if (linearIdx >= totalSamples)
    {
        return;
    }

    uint brickIdx = linearIdx / 729u;
    uint localIdx = linearIdx - brickIdx * 729u;
    uint gx = localIdx % 9u;
    uint gy = (localIdx / 9u) % 9u;
    uint gz = localIdx / 81u;

    int3 bCoord = gDirtyBrickCoords[brickIdx].xyz;
    float h = gCsgCfg.voxelSizeM;
    float bSize = h * 8.0;
    float3 origin = float3(bCoord) * bSize;
    float3 worldPos = origin + float3(float(gx), float(gy), float(gz)) * h;

    float d = 1.0e6;
    uint count = gCsgCfg.editOpCount;
    for (uint i = 0u; i < count; ++i)
    {
        GpuSdfEditOp op = gEditOps[i];
        float prim = evalEditPrimitive(worldPos, op);
        float k = op.extentsSmooth.w;
        uint kind = op.kindAndMat.x;
        bool isCarve = (kind == 1u) || (kind == 3u) || (kind == 4u);
        d = isCarve ? smoothMaxPoly(d, -prim, k) : smoothMinPoly(d, prim, k);
    }

    gBrickSdfOut[linearIdx] = d;
}
