// `shaders/chemosensory_plume.slang` — Stratified `Q16.16` Integer-Lockstep Buoyant Gas,
// Olfactory Scent, Hot Ceiling Smoke & `O2` Stoichiometry Kernel (`ChemosensoryPlumeField`,
// `SPEC.md AI-010`, `PHY-016`).
//
// Zero IEEE-754 float instructions: matches `ChemosensoryPlumeField::eval_cell_kernel` in
// `crates/monorok-core/src/chemosensory_plume.rs` bit-for-bit across every GPU vendor & CPU!

struct ChemosensoryParamsQ16
{
    uint width;
    uint height;
    int diffusionQ16;
    int retentionQ16;
    int fireBurnRateQ16;
    int globalWindXQ16;
    int globalWindZQ16;
    uint pad0;
};

struct GpuChemosensoryCellQ16
{
    int floorHeavyGasQ16;
    int midScentPpmQ16;
    int ceilingHotSmokeQ16;
    int oxygenQ16;
    int windXQ16;
    int windZQ16;
    int fireFuelQ16;
    uint wallSolidMask;
};

[[vk::binding(0, 0)]] ConstantBuffer<ChemosensoryParamsQ16> gPlumeCfg : register(b0);
[[vk::binding(1, 0)]] StructuredBuffer<GpuChemosensoryCellQ16> gPlumeIn : register(t0);
[[vk::binding(2, 0)]] RWStructuredBuffer<GpuChemosensoryCellQ16> gPlumeOut : register(u0);

static const int kQ16One = 65536;
static const int kLimitingOxygenQ16 = 9830;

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

GpuChemosensoryCellQ16 sampleOpenNeumann(int sx, int sz, GpuChemosensoryCellQ16 fallback)
{
    int cx = clamp(sx, 0, int(gPlumeCfg.width) - 1);
    int cz = clamp(sz, 0, int(gPlumeCfg.height) - 1);
    GpuChemosensoryCellQ16 c = gPlumeIn[uint(cz) * gPlumeCfg.width + uint(cx)];
    if (c.wallSolidMask != 0u)
    {
        GpuChemosensoryCellQ16 refl = fallback;
        refl.midScentPpmQ16 = 0;
        return refl;
    }
    return c;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csStepChemosensoryPlumeQ16(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= gPlumeCfg.width || tid.y >= gPlumeCfg.height)
    {
        return;
    }

    int ix = int(tid.x);
    int iz = int(tid.y);
    uint centerIdx = tid.y * gPlumeCfg.width + tid.x;
    GpuChemosensoryCellQ16 cur = gPlumeIn[centerIdx];
    if (cur.wallSolidMask != 0u)
    {
        gPlumeOut[centerIdx] = cur;
        return;
    }

    int vx = clamp(cur.windXQ16 + gPlumeCfg.globalWindXQ16, -3 * kQ16One, 3 * kQ16One);
    int vz = clamp(cur.windZQ16 + gPlumeCfg.globalWindZQ16, -3 * kQ16One, 3 * kQ16One);
    int srcX = (ix << 16) - vx;
    int srcZ = (iz << 16) - vz;
    int x0 = srcX >> 16;
    int z0 = srcZ >> 16;
    int fx = srcX & 65535;
    int fz = srcZ & 65535;
    int invFx = kQ16One - fx;
    int invFz = kQ16One - fz;

    GpuChemosensoryCellQ16 c00 = sampleOpenNeumann(x0, z0, cur);
    GpuChemosensoryCellQ16 c10 = sampleOpenNeumann(x0 + 1, z0, cur);
    GpuChemosensoryCellQ16 c01 = sampleOpenNeumann(x0, z0 + 1, cur);
    GpuChemosensoryCellQ16 c11 = sampleOpenNeumann(x0 + 1, z0 + 1, cur);

    int sR0 = q16MulExact32(c00.midScentPpmQ16, invFx) + q16MulExact32(c10.midScentPpmQ16, fx);
    int sR1 = q16MulExact32(c01.midScentPpmQ16, invFx) + q16MulExact32(c11.midScentPpmQ16, fx);
    int advScent = q16MulExact32(sR0, invFz) + q16MulExact32(sR1, fz);

    int smR0 = q16MulExact32(c00.ceilingHotSmokeQ16, invFx) + q16MulExact32(c10.ceilingHotSmokeQ16, fx);
    int smR1 = q16MulExact32(c01.ceilingHotSmokeQ16, invFx) + q16MulExact32(c11.ceilingHotSmokeQ16, fx);
    int advSmoke = q16MulExact32(smR0, invFz) + q16MulExact32(smR1, fz);

    GpuChemosensoryCellQ16 nbL = sampleOpenNeumann(ix - 1, iz, cur);
    GpuChemosensoryCellQ16 nbR = sampleOpenNeumann(ix + 1, iz, cur);
    GpuChemosensoryCellQ16 nbD = sampleOpenNeumann(ix, iz - 1, cur);
    GpuChemosensoryCellQ16 nbU = sampleOpenNeumann(ix, iz + 1, cur);

    int avgFloor = ((nbL.floorHeavyGasQ16 + nbR.floorHeavyGasQ16) + (nbD.floorHeavyGasQ16 + nbU.floorHeavyGasQ16)) >> 2;
    int avgScent = ((nbL.midScentPpmQ16 + nbR.midScentPpmQ16) + (nbD.midScentPpmQ16 + nbU.midScentPpmQ16)) >> 2;
    int avgSmoke = ((nbL.ceilingHotSmokeQ16 + nbR.ceilingHotSmokeQ16) + (nbD.ceilingHotSmokeQ16 + nbU.ceilingHotSmokeQ16)) >> 2;
    int avgO2 = ((nbL.oxygenQ16 + nbR.oxygenQ16) + (nbD.oxygenQ16 + nbU.oxygenQ16)) >> 2;

    int scentDiffRate = gPlumeCfg.diffusionQ16 >> 2;
    int diffFloor = cur.floorHeavyGasQ16 + q16MulExact32(avgFloor - cur.floorHeavyGasQ16, gPlumeCfg.diffusionQ16);
    int diffScent = advScent + q16MulExact32(avgScent - advScent, scentDiffRate);
    int diffSmoke = advSmoke + q16MulExact32(avgSmoke - advSmoke, gPlumeCfg.diffusionQ16);
    int diffO2 = cur.oxygenQ16 + q16MulExact32(avgO2 - cur.oxygenQ16, gPlumeCfg.diffusionQ16);

    int burn = 0;
    if (cur.fireFuelQ16 > 0 && diffO2 > kLimitingOxygenQ16)
    {
        int excessO2 = clamp(diffO2 - kLimitingOxygenQ16, 0, kQ16One);
        burn = q16MulExact32(gPlumeCfg.fireBurnRateQ16, q16MulExact32(cur.fireFuelQ16, excessO2));
    }

    GpuChemosensoryCellQ16 outCell;
    outCell.floorHeavyGasQ16 = clamp(q16MulExact32(diffFloor, gPlumeCfg.retentionQ16), 0, 16 * kQ16One);
    outCell.midScentPpmQ16 = clamp(q16MulExact32(diffScent, gPlumeCfg.retentionQ16), 0, 16 * kQ16One);
    outCell.ceilingHotSmokeQ16 = clamp(q16MulExact32(diffSmoke + (burn << 1), gPlumeCfg.retentionQ16), 0, 16 * kQ16One);
    outCell.oxygenQ16 = clamp(diffO2 - burn - (burn >> 1), 0, kQ16One);
    outCell.windXQ16 = cur.windXQ16;
    outCell.windZQ16 = cur.windZQ16;
    outCell.fireFuelQ16 = clamp(cur.fireFuelQ16 - (burn >> 2), 0, 16 * kQ16One);
    outCell.wallSolidMask = 0u;

    gPlumeOut[centerIdx] = outCell;
}
