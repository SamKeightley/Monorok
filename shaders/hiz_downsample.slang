// Monorok Engine — Conservative Reverse-Z Hierarchical Depth (Hi-Z) Mip Builder (REN-M01, MATH-002)
// In Reverse-Z (`near = 1.0`, `far = 0.0`), the farthest occluder in a 2x2 footprint is `min(...)`.

[[vk::binding(0, 0)]]
Texture2D<float> gParentDepth;

[[vk::binding(1, 0)]]
RWTexture2D<float> gOutHiZMip;

[shader("compute")]
[numthreads(8, 8, 1)]
void csBuildHiZMip(uint3 tid : SV_DispatchThreadID)
{
    int2 baseCoord = int2(tid.xy) * 2;
    float d00 = gParentDepth.Load(int3(baseCoord + int2(0, 0), 0));
    float d10 = gParentDepth.Load(int3(baseCoord + int2(1, 0), 0));
    float d01 = gParentDepth.Load(int3(baseCoord + int2(0, 1), 0));
    float d11 = gParentDepth.Load(int3(baseCoord + int2(1, 1), 0));

    float conservativeMinReverseZ = min(min(d00, d10), min(d01, d11));
    gOutHiZMip[tid.xy] = conservativeMinReverseZ;
}

