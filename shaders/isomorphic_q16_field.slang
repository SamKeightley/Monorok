// `shaders/isomorphic_q16_field.slang` — Cross-Vendor Bit-Exact `Q16.16` Integer-Only Lockstep
// Cellular Advection-Diffusion-Reaction Kernel (`IsomorphicComputeField`, `SPEC.md DET-011`, `NET-006`).
//
// Contains ZERO `float` instructions: every arithmetic operation uses two's-complement 32-bit `int`
// `Q16.16` fixed-point math (`q16MulExact32`) matching `crates/monorok-core/src/isomorphic_field.rs`
// bit-for-bit across NVIDIA, AMD, Intel, Apple Silicon, and CPU servers!

struct IsomorphicParamsQ16
{
    uint width;
    uint height;
    int diffusionQ16;
    int retentionQ16;
    int reactionRateQ16;
    int windBiasXQ16;
    int windBiasZQ16;
    uint pad0;
};

struct GpuIsomorphicQ16Cell
{
    int densityQ16;
    int fuelQ16;
    int velXQ16;
    int velZQ16;
};

[[vk::binding(0, 0)]] ConstantBuffer<IsomorphicParamsQ16> gIsoCfg : register(b0);
[[vk::binding(1, 0)]] StructuredBuffer<GpuIsomorphicQ16Cell> gCellsIn : register(t0);
[[vk::binding(2, 0)]] RWStructuredBuffer<GpuIsomorphicQ16Cell> gCellsOut : register(u0);

static const int kQ16One = 65536;

int q16MulExact32(int a, int b)
{
    int ac = clamp(a, -1073741824, 1073741824);
    int bc = clamp(b, -1073741824, 1073741824);
    int aHi = ac >> 16;
    int aLo = ac & 65535;
    int bHi = bc >> 16;
    int bLo = bc & 65535;

    int hh = (aHi * bHi) << 16;
    int hl = aHi * bLo;
    int lh = bHi * aLo;
    int ll = int((uint(aLo) * uint(bLo)) >> 16u);
    return hh + hl + lh + ll;
}

GpuIsomorphicQ16Cell sampleClamped(int sx, int sz)
{
    int cx = clamp(sx, 0, int(gIsoCfg.width) - 1);
    int cz = clamp(sz, 0, int(gIsoCfg.height) - 1);
    return gCellsIn[uint(cz) * gIsoCfg.width + uint(cx)];
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csStepIsomorphicQ16Field(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= gIsoCfg.width || tid.y >= gIsoCfg.height)
    {
        return;
    }

    int ix = int(tid.x);
    int iz = int(tid.y);
    GpuIsomorphicQ16Cell cur = sampleClamped(ix, iz);

    int vx = clamp(cur.velXQ16 + gIsoCfg.windBiasXQ16, -4 * kQ16One, 4 * kQ16One);
    int vz = clamp(cur.velZQ16 + gIsoCfg.windBiasZQ16, -4 * kQ16One, 4 * kQ16One);
    int srcXQ16 = (ix << 16) - vx;
    int srcZQ16 = (iz << 16) - vz;
    int x0 = srcXQ16 >> 16;
    int z0 = srcZQ16 >> 16;
    int fx = srcXQ16 & 65535;
    int fz = srcZQ16 & 65535;
    int invFx = kQ16One - fx;
    int invFz = kQ16One - fz;

    int c00 = sampleClamped(x0, z0).densityQ16;
    int c10 = sampleClamped(x0 + 1, z0).densityQ16;
    int c01 = sampleClamped(x0, z0 + 1).densityQ16;
    int c11 = sampleClamped(x0 + 1, z0 + 1).densityQ16;

    int row0 = q16MulExact32(c00, invFx) + q16MulExact32(c10, fx);
    int row1 = q16MulExact32(c01, invFx) + q16MulExact32(c11, fx);
    int advected = q16MulExact32(row0, invFz) + q16MulExact32(row1, fz);

    int nL = sampleClamped(ix - 1, iz).densityQ16;
    int nR = sampleClamped(ix + 1, iz).densityQ16;
    int nD = sampleClamped(ix, iz - 1).densityQ16;
    int nU = sampleClamped(ix, iz + 1).densityQ16;
    int avgNb = ((nL + nR) + (nD + nU)) >> 2;
    int diffused = advected + q16MulExact32(avgNb - advected, gIsoCfg.diffusionQ16);

    int sparkGate = clamp(diffused, 0, kQ16One);
    int burn = q16MulExact32(gIsoCfg.reactionRateQ16, q16MulExact32(sparkGate, cur.fuelQ16));

    GpuIsomorphicQ16Cell outCell;
    outCell.densityQ16 = clamp(q16MulExact32(diffused + (burn << 1), gIsoCfg.retentionQ16), 0, 16 * kQ16One);
    outCell.fuelQ16 = clamp(cur.fuelQ16 - burn, 0, kQ16One);
    outCell.velXQ16 = q16MulExact32(cur.velXQ16, gIsoCfg.retentionQ16);
    outCell.velZQ16 = q16MulExact32(cur.velZQ16, gIsoCfg.retentionQ16);

    gCellsOut[tid.y * gIsoCfg.width + tid.x] = outCell;
}
