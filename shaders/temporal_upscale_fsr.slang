// Monorok Engine v12.0 — Edge-Adaptive Spatial Upsampling + Robust Contrast-Adaptive Sharpening
// (`FSR 1.0 EASU + RCAS`, `SPEC.md REN-H06, REN-M05`):
// Upscales 3D `gScaledRgba` (`render_w x render_h`) to native display `gFinalRgba` (`dst_w x dst_h`)
// via a 12-tap anisotropic Lanczos2 kernel (`EASU`) + anti-ringing clamp + 5-tap `RCAS` sharpener
// BEFORE native-resolution `Pass 3` `UI` / `Sprites` / `MSDF` compositing!

[[vk::binding(0, 0)]] StructuredBuffer<uint4> gFsrUni : register(t1);
[[vk::binding(1, 0)]] StructuredBuffer<uint> gScaledRgba : register(t2);
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> gFinalRgba : register(u0);

float3 unpackRgb8(uint packed)
{
    return float3(
        float(packed & 255u),
        float((packed >> 8u) & 255u),
        float((packed >> 16u) & 255u)) * (1.0 / 255.0);
}

// Symmetric in `.x` and `.z` so `RGBA8` and `BGRA8` swapchain targets yield identical edge weights!
float fsrFastLuma(float3 c)
{
    return 0.5 * c.y + 0.25 * (c.x + c.z);
}

float3 loadClampedSrc(int2 coord, int2 maxCoord, uint srcStride)
{
    int2 c = clamp(coord, int2(0, 0), maxCoord);
    return unpackRgb8(gScaledRgba[uint(c.y) * srcStride + uint(c.x)]);
}

void easuAccumDir(
    inout float2 dir,
    inout float len,
    float w,
    float lA,
    float lB,
    float lC,
    float lD,
    float lE)
{
    float dc = lD - lC;
    float cb = lC - lB;
    float lenX = max(abs(dc), abs(cb));
    float dirX = lD - lB;
    dir.x += dirX * w;
    if (lenX > 1e-5)
    {
        float nx = clamp(abs(dirX) / lenX, 0.0, 1.0);
        len += (nx * nx) * w;
    }

    float ec = lE - lC;
    float ca = lC - lA;
    float lenY = max(abs(ec), abs(ca));
    float dirY = lE - lA;
    dir.y += dirY * w;
    if (lenY > 1e-5)
    {
        float ny = clamp(abs(dirY) / lenY, 0.0, 1.0);
        len += (ny * ny) * w;
    }
}

void easuAccumTap(
    inout float3 aC,
    inout float aW,
    float2 off,
    float2 dir,
    float2 invLen2,
    float lob,
    float clp,
    float3 color)
{
    float2 v;
    v.x = (off.x * dir.x + off.y * dir.y) * invLen2.x;
    v.y = (-off.x * dir.y + off.y * dir.x) * invLen2.y;
    float d2 = min(dot(v, v), clp);
    float wB = 0.4 * d2 - 1.0;
    float wA = lob * d2 - 1.0;
    wB *= wB;
    wA *= wA;
    wB = 1.5625 * wB - 0.5625;
    float w = wB * wA;
    aC += color * w;
    aW += w;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csFsrEasuRcasUpscale(uint3 px : SV_DispatchThreadID)
{
    uint4 dims = gFsrUni[0];
    uint srcW = max(dims.x, 1u);
    uint srcH = max(dims.y, 1u);
    uint dstW = dims.z;
    uint dstH = dims.w;
    if (px.x >= dstW || px.y >= dstH)
    {
        return;
    }

    float sharpness = clamp(asfloat(gFsrUni[1].x), 0.0, 1.0);
    int2 maxSrc = int2(int(srcW) - 1, int(srcH) - 1);

    float2 scale = float2(float(srcW), float(srcH)) / float2(float(dstW), float(dstH));
    float2 srcPos = (float2(px.xy) + float2(0.5, 0.5)) * scale - float2(0.5, 0.5);
    int2 p0 = int2(floor(srcPos));
    float2 fp = srcPos - float2(p0);

    // 12-tap EASU neighborhood:
    //       b c
    //     e f g h
    //     i j k l
    //       n o
    float3 cB = loadClampedSrc(p0 + int2( 0, -1), maxSrc, srcW);
    float3 cC = loadClampedSrc(p0 + int2( 1, -1), maxSrc, srcW);
    float3 cE = loadClampedSrc(p0 + int2(-1,  0), maxSrc, srcW);
    float3 cF = loadClampedSrc(p0 + int2( 0,  0), maxSrc, srcW);
    float3 cG = loadClampedSrc(p0 + int2( 1,  0), maxSrc, srcW);
    float3 cH = loadClampedSrc(p0 + int2( 2,  0), maxSrc, srcW);
    float3 cI = loadClampedSrc(p0 + int2(-1,  1), maxSrc, srcW);
    float3 cJ = loadClampedSrc(p0 + int2( 0,  1), maxSrc, srcW);
    float3 cK = loadClampedSrc(p0 + int2( 1,  1), maxSrc, srcW);
    float3 cL = loadClampedSrc(p0 + int2( 2,  1), maxSrc, srcW);
    float3 cN = loadClampedSrc(p0 + int2( 0,  2), maxSrc, srcW);
    float3 cO = loadClampedSrc(p0 + int2( 1,  2), maxSrc, srcW);

    float lB = fsrFastLuma(cB);
    float lC = fsrFastLuma(cC);
    float lE = fsrFastLuma(cE);
    float lF = fsrFastLuma(cF);
    float lG = fsrFastLuma(cG);
    float lH = fsrFastLuma(cH);
    float lI = fsrFastLuma(cI);
    float lJ = fsrFastLuma(cJ);
    float lK = fsrFastLuma(cK);
    float lL = fsrFastLuma(cL);
    float lN = fsrFastLuma(cN);
    float lO = fsrFastLuma(cO);

    float2 dir = float2(0.0, 0.0);
    float len = 0.0;
    easuAccumDir(dir, len, (1.0 - fp.x) * (1.0 - fp.y), lB, lE, lF, lG, lJ);
    easuAccumDir(dir, len, fp.x * (1.0 - fp.y),         lC, lF, lG, lH, lK);
    easuAccumDir(dir, len, (1.0 - fp.x) * fp.y,         lF, lI, lJ, lK, lN);
    easuAccumDir(dir, len, fp.x * fp.y,                 lG, lJ, lK, lL, lO);

    float dirSq = dot(dir, dir);
    if (dirSq < 1e-5)
    {
        dir = float2(1.0, 0.0);
    }
    else
    {
        dir *= rsqrt(dirSq);
    }
    len = clamp(len * 0.5, 0.0, 1.0);
    len *= len;

    float stretch = (dir.x * dir.x + dir.y * dir.y) / max(max(abs(dir.x), abs(dir.y)), 1e-4);
    float2 len2 = float2(1.0 + (stretch - 1.0) * len, 1.0 - 0.5 * len);
    float2 invLen2 = 1.0 / max(len2, float2(0.25, 0.25));
    float lob = 0.5 - 0.29 * len;
    float clp = 1.0 / max(lob, 0.15);

    float3 min4 = min(min(cF, cG), min(cJ, cK));
    float3 max4 = max(max(cF, cG), max(cJ, cK));

    float3 aC = float3(0.0, 0.0, 0.0);
    float aW = 0.0;
    easuAccumTap(aC, aW, float2( 0.0, -1.0) - fp, dir, invLen2, lob, clp, cB);
    easuAccumTap(aC, aW, float2( 1.0, -1.0) - fp, dir, invLen2, lob, clp, cC);
    easuAccumTap(aC, aW, float2(-1.0,  0.0) - fp, dir, invLen2, lob, clp, cE);
    easuAccumTap(aC, aW, float2( 0.0,  0.0) - fp, dir, invLen2, lob, clp, cF);
    easuAccumTap(aC, aW, float2( 1.0,  0.0) - fp, dir, invLen2, lob, clp, cG);
    easuAccumTap(aC, aW, float2( 2.0,  0.0) - fp, dir, invLen2, lob, clp, cH);
    easuAccumTap(aC, aW, float2(-1.0,  1.0) - fp, dir, invLen2, lob, clp, cI);
    easuAccumTap(aC, aW, float2( 0.0,  1.0) - fp, dir, invLen2, lob, clp, cJ);
    easuAccumTap(aC, aW, float2( 1.0,  1.0) - fp, dir, invLen2, lob, clp, cK);
    easuAccumTap(aC, aW, float2( 2.0,  1.0) - fp, dir, invLen2, lob, clp, cL);
    easuAccumTap(aC, aW, float2( 0.0,  2.0) - fp, dir, invLen2, lob, clp, cN);
    easuAccumTap(aC, aW, float2( 1.0,  2.0) - fp, dir, invLen2, lob, clp, cO);

    float3 easu = clamp(aC / max(aW, 1e-5), min4, max4);

    // Inline 5-tap RCAS contrast-adaptive detail restoration:
    if (sharpness > 1e-3)
    {
        float3 nAvg = 0.25 * (cF + cG + cJ + cK);
        float lMin = min(min(lF, lG), min(lJ, lK));
        float lMax = max(max(lF, lG), max(lJ, lK));
        float contrastGate = clamp(1.0 - (lMax - lMin) * 2.0, 0.0, 1.0);
        float rcasAmt = 0.45 * sharpness * contrastGate;
        easu = clamp(easu + (easu - nAvg) * rcasAmt, min4, max4);
    }

    float3 outRgb = clamp(easu, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));
    uint r8 = uint(clamp(outRgb.x * 255.0 + 0.5, 0.0, 255.0));
    uint g8 = uint(clamp(outRgb.y * 255.0 + 0.5, 0.0, 255.0));
    uint b8 = uint(clamp(outRgb.z * 255.0 + 0.5, 0.0, 255.0));
    gFinalRgba[px.y * dstW + px.x] = r8 | (g8 << 8u) | (b8 << 16u) | (255u << 24u);
}
