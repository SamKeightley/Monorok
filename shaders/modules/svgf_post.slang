// Monorok Engine — 256-Bin Auto-Exposure, Split 1-Sample/Thread Temporal Reprojection
// (with Linear View Depth + Packed Octahedral Normal Disocclusion Rejection),
// Variance-Guided À-Trous Wavelet Denoiser, 5-Mip Karis + Dual-Kawase HDR Bloom Pyramid,
// Pre-Tonemap Linear HDR Froxel Fog Compositing & AgX/ACES Cinematic Post Stack
// Included via `#include "modules/svgf_post.slang"`.

#pragma once
#ifndef MONOROK_SVGF_POST_SLANG
#define MONOROK_SVGF_POST_SLANG

#include "modules/gbuffer_packing.slang"
#include "modules/tonemap_agx.slang"

// ============================================================================
// Pass 1.5 & Pass 2 Shared Descriptor Set (`post_bindings` 0..=9)
// ============================================================================

[[vk::binding(0, 0)]]
StructuredBuffer<GpuFrameUniforms> gPostUniforms;

[[vk::binding(1, 0)]]
StructuredBuffer<GpuGbufferSample> gGbufferIn;

[[vk::binding(2, 0)]]
StructuredBuffer<GpuHistorySample> gHistoryIn;

[[vk::binding(3, 0)]]
RWStructuredBuffer<GpuHistorySample> gHistoryOut;

[[vk::binding(4, 0)]]
RWStructuredBuffer<float4> gExposureState;

[[vk::binding(5, 0)]]
RWStructuredBuffer<uint> gFinalRgbaOut;

[[vk::binding(6, 0)]]
RWStructuredBuffer<uint> gLumHistogram;

[[vk::binding(7, 0)]]
RWStructuredBuffer<float4> gAtrousBuffer;

[[vk::binding(8, 0)]]
StructuredBuffer<float4> gFroxelIntegratedPost;

[[vk::binding(9, 0)]]
StructuredBuffer<float4> gBloomMip0Post;

static const float HIST_MIN_LOG_LUMA = -10.5;
static const float HIST_RANGE_LOG_LUMA = 22.5;
static const uint POST_FROXEL_W = 80u;
static const uint POST_FROXEL_H = 45u;
static const uint POST_FROXEL_D = 48u;

groupshared uint sLocalHist[256];

[shader("compute")]
[numthreads(16, 16, 1)]
void csBuildLuminanceHistogram(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint groupIndex : SV_GroupIndex
)
{
    sLocalHist[groupIndex] = 0u;
    GroupMemoryBarrierWithGroupSync();

    GpuFrameUniforms u = gPostUniforms[0];
    uint sx = dispatchThreadId.x * 2u;
    uint sy = dispatchThreadId.y * 2u;
    if (sx < u.countsAndFlags.x && sy < u.countsAndFlags.y)
    {
        GpuGbufferSample gs = gGbufferIn[sy * u.countsAndFlags.x + sx];
        float3 rad = gs.radianceAndDepth.xyz * unpackGbufferDemodFactor(gs.worldPosAndHit.w);
        float luma = dot(rad, float3(0.2126, 0.7152, 0.0722));
        uint bin = 0u;
        if (luma > 1e-5)
        {
            float normLog = clamp((log2(luma) - HIST_MIN_LOG_LUMA) / HIST_RANGE_LOG_LUMA, 0.0, 1.0);
            bin = min(255u, uint(round(normLog * 254.0)) + 1u);
        }
        float2 uvC = (float2(float(sx), float(sy)) / max(float2(float(u.countsAndFlags.x), float(u.countsAndFlags.y)), float2(1.0, 1.0))) * 2.0 - float2(1.0, 1.0);
        float r2 = dot(uvC, uvC);
        uint meterWeight = (r2 < 0.22) ? 3u : ((r2 < 0.60) ? 2u : 1u);
        InterlockedAdd(sLocalHist[bin], meterWeight);
    }
    GroupMemoryBarrierWithGroupSync();

    uint count = sLocalHist[groupIndex];
    if (count > 0u)
    {
        InterlockedAdd(gLumHistogram[groupIndex], count);
    }
}

groupshared uint sHistCounts[256];

[shader("compute")]
[numthreads(256, 1, 1)]
void csResolveLuminanceHistogram(uint groupIndex : SV_GroupIndex)
{
    uint c = gLumHistogram[groupIndex];
    sHistCounts[groupIndex] = c;
    gLumHistogram[groupIndex] = 0u;
    GroupMemoryBarrierWithGroupSync();

    if (groupIndex == 0u)
    {
        GpuFrameUniforms u = gPostUniforms[0];
        uint flags = u.countsAndFlags.w & 0xFFFFu;

        uint totalSamples = 0u;
        for (uint b = 0u; b < 256u; ++b)
        {
            totalSamples += sHistCounts[b];
        }

        float loCut = float(totalSamples) * 0.10;
        float hiCut = float(totalSamples) * 0.96;
        float running = 0.0;
        float weightedLogSum = 0.0;
        float weightAccum = 0.0;

        for (uint b = 0u; b < 256u; ++b)
        {
            float bc = float(sHistCounts[b]);
            float nextRun = running + bc;
            float validLo = max(running, loCut);
            float validHi = min(nextRun, hiCut);
            if (validHi > validLo)
            {
                float w = validHi - validLo;
                float binLog = (b == 0u)
                    ? HIST_MIN_LOG_LUMA
                    : (HIST_MIN_LOG_LUMA + (float(b - 1u) / 254.0) * HIST_RANGE_LOG_LUMA);
                weightedLogSum += binLog * w;
                weightAccum += w;
            }
            running = nextRun;
        }

        float avgLog = (weightAccum > 0.5) ? (weightedLogSum / weightAccum) : -1.35;
        float baseEv = u.cameraRightExposure.w;
        float deltaLog = avgLog - (-1.35);
        float adaptSlope = (deltaLog >= 0.0) ? 0.82 : 0.42;
        float rawEv = baseEv + deltaLog * adaptSlope;
        float targetEv = clamp(rawEv, baseEv - 1.55, baseEv + 1.25);
        float4 expState = gExposureState[0];
        float curTime = u.cameraUpTime.w;
        float dt = (expState.z > 0.5 && curTime > expState.y)
            ? clamp(curTime - expState.y, 1.0e-4, 0.10)
            : (1.0 / 60.0);
        float prevEv = (expState.z > 0.5 && (flags & 1u) == 0u) ? expState.x : targetEv;
        float speed = (targetEv >= prevEv) ? 3.5 : 1.65;
        float alphaExp = 1.0 - exp(-speed * dt);
        float nextEv = prevEv + (targetEv - prevEv) * alphaExp;
        gExposureState[0] = float4(nextEv, curTime, 1.0, targetEv);
    }
}

float3 rgbToYCoCgPost(float3 c)
{
    return float3(
        0.25 * c.x + 0.5 * c.y + 0.25 * c.z,
        0.5 * c.x - 0.5 * c.z,
        -0.25 * c.x + 0.5 * c.y - 0.25 * c.z
    );
}

float3 ycocgToRgbPost(float3 ycc)
{
    float tmp = ycc.x - ycc.z;
    return max(float3(0.0, 0.0, 0.0), float3(tmp + ycc.y, ycc.x + ycc.z, tmp - ycc.y));
}

float3 evalDisplayTonemap(float3 linearHdr, float mode)
{
    if (mode > 1.5)
    {
        return agxAcesFitted(linearHdr);
    }
    if (mode > 0.5)
    {
        return agxFilmicPunchy(linearHdr);
    }
    return agxFilmicCanonical(linearHdr);
}

// Exact bilinear history lookup with linear view-Z depth AND packed octahedral normal disocclusion rejection!
float4 sampleHistoryBilinearEx(
    float2 prevPx,
    uint width,
    uint height,
    float centerViewZ,
    float3 centerNormal,
    bool centerHit,
    bool centerIsDemod,
    out bool outValid,
    out float outHistLen
)
{
    outHistLen = 0.0;
    if (prevPx.x < 0.0 || prevPx.y < 0.0 || prevPx.x > float(width - 1u) || prevPx.y > float(height - 1u))
    {
        outValid = false;
        return float4(0.0, 0.0, 0.0, 0.0);
    }
    int x0 = clamp(int(floor(prevPx.x)), 0, int(width) - 1);
    int y0 = clamp(int(floor(prevPx.y)), 0, int(height) - 1);
    int x1 = min(x0 + 1, int(width) - 1);
    int y1 = min(y0 + 1, int(height) - 1);
    float fx = prevPx.x - float(x0);
    float fy = prevPx.y - float(y0);

    GpuHistorySample h00 = gHistoryIn[uint(y0) * width + uint(x0)];
    GpuHistorySample h10 = gHistoryIn[uint(y0) * width + uint(x1)];
    GpuHistorySample h01 = gHistoryIn[uint(y1) * width + uint(x0)];
    GpuHistorySample h11 = gHistoryIn[uint(y1) * width + uint(x1)];

    float w00 = (1.0 - fx) * (1.0 - fy);
    float w10 = fx * (1.0 - fy);
    float w01 = (1.0 - fx) * fy;
    float w11 = fx * fy;
    float depthTol = max(0.14 * centerViewZ, min(0.35, centerViewZ * 0.24 + 0.015));

    float d00 = abs(h00.radAndSignedDepth.w);
    float d10 = abs(h10.radAndSignedDepth.w);
    float d01 = abs(h01.radAndSignedDepth.w);
    float d11 = abs(h11.radAndSignedDepth.w);

    float3 n00 = unpackOctNormalU32(asuint(h00.varNormLenFlags.y));
    float3 n10 = unpackOctNormalU32(asuint(h10.varNormLenFlags.y));
    float3 n01 = unpackOctNormalU32(asuint(h01.varNormLenFlags.y));
    float3 n11 = unpackOctNormalU32(asuint(h11.varNormLenFlags.y));

    if (d00 <= 0.001 || (h00.radAndSignedDepth.w > 0.0) != centerIsDemod || abs(d00 - centerViewZ) > depthTol || (centerHit && dot(centerNormal, n00) < 0.80)) { w00 = 0.0; }
    if (d10 <= 0.001 || (h10.radAndSignedDepth.w > 0.0) != centerIsDemod || abs(d10 - centerViewZ) > depthTol || (centerHit && dot(centerNormal, n10) < 0.80)) { w10 = 0.0; }
    if (d01 <= 0.001 || (h01.radAndSignedDepth.w > 0.0) != centerIsDemod || abs(d01 - centerViewZ) > depthTol || (centerHit && dot(centerNormal, n01) < 0.80)) { w01 = 0.0; }
    if (d11 <= 0.001 || (h11.radAndSignedDepth.w > 0.0) != centerIsDemod || abs(d11 - centerViewZ) > depthTol || (centerHit && dot(centerNormal, n11) < 0.80)) { w11 = 0.0; }

    float wSum = w00 + w10 + w01 + w11;
    if (wSum <= 1e-4)
    {
        outValid = false;
        return float4(0.0, 0.0, 0.0, 0.0);
    }
    float invW = 1.0 / wSum;
    outValid = true;
    float3 bilRgb = (h00.radAndSignedDepth.xyz * w00 + h10.radAndSignedDepth.xyz * w10 + h01.radAndSignedDepth.xyz * w01 + h11.radAndSignedDepth.xyz * w11) * invW;
    float bilDepth = (d00 * w00 + d10 * w10 + d01 * w01 + d11 * w11) * invW;
    outHistLen = (h00.varNormLenFlags.z * w00 + h10.varNormLenFlags.z * w10 + h01.varNormLenFlags.z * w01 + h11.varNormLenFlags.z * w11) * invW;
    return float4(bilRgb, bilDepth);
}

float b3SplineWeight(int offset)
{
    int a = abs(offset);
    if (a == 0)
    {
        return 0.375;   // 6 / 16
    }
    if (a == 1)
    {
        return 0.25;    // 4 / 16
    }
    return 0.0625;      // 1 / 16
}

float4 samplePostFroxelFog(float2 uv, float linearViewZ, float zNear, float zFar)
{
    float safeNear = max(zNear, 0.15);
    float safeFar = max(zFar, safeNear + 4.0);
    float zClamped = clamp(linearViewZ, safeNear, safeFar);
    float sliceF = clamp(
        (log(zClamped / safeNear) / log(safeFar / safeNear)) * float(POST_FROXEL_D) - 0.5,
        0.0,
        float(POST_FROXEL_D - 1u)
    );
    float2 fCoord = clamp(
        uv * float2(float(POST_FROXEL_W), float(POST_FROXEL_H)) - float2(0.5, 0.5),
        float2(0.0, 0.0),
        float2(float(POST_FROXEL_W - 1u), float(POST_FROXEL_H - 1u))
    );
    uint x0 = uint(floor(fCoord.x));
    uint y0 = uint(floor(fCoord.y));
    uint z0 = uint(floor(sliceF));
    uint x1 = min(x0 + 1u, POST_FROXEL_W - 1u);
    uint y1 = min(y0 + 1u, POST_FROXEL_H - 1u);
    uint z1 = min(z0 + 1u, POST_FROXEL_D - 1u);
    float3 f = float3(fCoord.x - float(x0), fCoord.y - float(y0), sliceF - float(z0));

    uint s0 = z0 * POST_FROXEL_H;
    uint s1 = z1 * POST_FROXEL_H;
    float4 c000 = gFroxelIntegratedPost[(s0 + y0) * POST_FROXEL_W + x0];
    float4 c100 = gFroxelIntegratedPost[(s0 + y0) * POST_FROXEL_W + x1];
    float4 c010 = gFroxelIntegratedPost[(s0 + y1) * POST_FROXEL_W + x0];
    float4 c110 = gFroxelIntegratedPost[(s0 + y1) * POST_FROXEL_W + x1];
    float4 c001 = gFroxelIntegratedPost[(s1 + y0) * POST_FROXEL_W + x0];
    float4 c101 = gFroxelIntegratedPost[(s1 + y0) * POST_FROXEL_W + x1];
    float4 c011 = gFroxelIntegratedPost[(s1 + y1) * POST_FROXEL_W + x0];
    float4 c111 = gFroxelIntegratedPost[(s1 + y1) * POST_FROXEL_W + x1];

    float4 c00 = lerp(c000, c100, f.x);
    float4 c10 = lerp(c010, c110, f.x);
    float4 c01 = lerp(c001, c101, f.x);
    float4 c11 = lerp(c011, c111, f.x);
    return lerp(lerp(c00, c10, f.y), lerp(c01, c11, f.y), f.z);
}

float3 sampleBloomHalfResBilinear(float2 uv, uint fullW, uint fullH)
{
    uint bw = max(1u, (fullW + 1u) / 2u);
    uint bh = max(1u, (fullH + 1u) / 2u);
    float2 fCoord = clamp(
        uv * float2(float(bw), float(bh)) - float2(0.5, 0.5),
        float2(0.0, 0.0),
        float2(float(bw - 1u), float(bh - 1u))
    );
    uint x0 = uint(floor(fCoord.x));
    uint y0 = uint(floor(fCoord.y));
    uint x1 = min(x0 + 1u, bw - 1u);
    uint y1 = min(y0 + 1u, bh - 1u);
    float2 f = fCoord - float2(float(x0), float(y0));

    float3 b00 = gBloomMip0Post[y0 * bw + x0].xyz;
    float3 b10 = gBloomMip0Post[y0 * bw + x1].xyz;
    float3 b01 = gBloomMip0Post[y1 * bw + x0].xyz;
    float3 b11 = gBloomMip0Post[y1 * bw + x1].xyz;
    return lerp(lerp(b00, b10, f.x), lerp(b01, b11, f.x), f.y);
}

// ============================================================================
// Pass 2A-0: `[numthreads(8, 8, 1)]` Split 1-Sample/Thread Temporal Reprojection!
// Eliminates 4× redundant temporal reprojection inside the `16×16` LDS À-Trous halo loop,
// writing crisp unblurred temporal HDR + linear view depth + packed oct normal + variance to `gHistoryOut`.
// ============================================================================
groupshared float4 sTempInRad[100];      // 10×10 LDS tile (`8×8` + 1-px halo for 3×3 YCoCg moments!)
groupshared float sTempInDemod[100];

[shader("compute")]
[numthreads(8, 8, 1)]
void csSvgfTemporalReproject(
    uint3 groupId : SV_GroupID,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint groupIndex : SV_GroupIndex
)
{
    GpuFrameUniforms u = gPostUniforms[0];
    uint width = u.countsAndFlags.x;
    uint height = u.countsAndFlags.y;
    uint flags = u.countsAndFlags.w & 0xFFFFu;
    int baseX = int(groupId.x * 8u) - 1;
    int baseY = int(groupId.y * 8u) - 1;

    for (uint loadIdx = groupIndex; loadIdx < 100u; loadIdx += 64u)
    {
        int lx = int(loadIdx % 10u);
        int ly = int(loadIdx / 10u);
        int gx = clamp(baseX + lx, 0, int(width) - 1);
        int gy = clamp(baseY + ly, 0, int(height) - 1);
        GpuGbufferSample s = gGbufferIn[uint(gy) * width + uint(gx)];
        sTempInRad[loadIdx] = s.radianceAndDepth;
        sTempInDemod[loadIdx] = isGbufferDemod(s.worldPosAndHit.w) ? 1.0 : 0.0;
    }
    GroupMemoryBarrierWithGroupSync();

    uint px = dispatchThreadId.x;
    uint py = dispatchThreadId.y;
    if (px >= width || py >= height)
    {
        return;
    }
    uint idx = py * width + px;
    GpuGbufferSample centerS = gGbufferIn[idx];
    float3 rawRad = centerS.radianceAndDepth.xyz;
    float3 centerNorm = centerS.normalAndRoughness.xyz;
    float4 worldHit = centerS.worldPosAndHit;
    bool sampleHit = isGbufferHit(worldHit.w);
    bool sampleIsDemod = isGbufferDemod(worldHit.w);

    int cx = int(groupThreadId.x) + 1;
    int cy = int(groupThreadId.y) + 1;
    float3 m1Ycc = float3(0.0, 0.0, 0.0);
    float3 m2Ycc = float3(0.0, 0.0, 0.0);
    float mCnt = 0.0;
    [unroll]
    for (int wy = -1; wy <= 1; ++wy)
    {
        [unroll]
        for (int wx = -1; wx <= 1; ++wx)
        {
            uint sIdx = uint((cy + wy) * 10 + (cx + wx));
            if ((sTempInDemod[sIdx] > 0.5) == sampleIsDemod)
            {
                float3 nYcc = rgbToYCoCgPost(sTempInRad[sIdx].xyz);
                m1Ycc += nYcc;
                m2Ycc += nYcc * nYcc;
                mCnt += 1.0;
            }
        }
    }
    float invMCnt = 1.0 / max(mCnt, 1.0);
    float3 mu = m1Ycc * invMCnt;
    float3 var = max(float3(0.0, 0.0, 0.0), m2Ycc * invMCnt - mu * mu);
    float lumaStd = sqrt(max(1e-6, var.x));

    float3 camFwd = normalize(u.cameraForwardAspect.xyz);
    float linearViewZ = max(0.01, dot(worldHit.xyz - u.cameraEyeFov.xyz, camFwd));
    float3 tempHdr = rawRad;
    float nextHistLen = 1.0;

    if ((flags & 1u) == 0u)
    {
        float4 prevClip = mul(u.prevViewProj, float4(worldHit.xyz, 1.0));
        if (prevClip.w > 1e-4)
        {
            float2 prevNdc = prevClip.xy / prevClip.w;
            float2 prevUv = float2(prevNdc.x * 0.5 + 0.5, 0.5 - prevNdc.y * 0.5);
            float2 prevPx = prevUv * float2(float(width), float(height)) - float2(0.5, 0.5);
            float2 motionPx = float2(float(px), float(py)) - prevPx;

            bool histValid = false;
            float prevHistLen = 0.0;
            float4 prevSample = sampleHistoryBilinearEx(
                prevPx, width, height, prevClip.w, centerNorm, sampleHit, sampleIsDemod, histValid, prevHistLen
            );
            if (histValid)
            {
                float motionLen = length(motionPx);
                float gamma = lerp(1.45, 0.85, clamp(motionLen * 0.15, 0.0, 1.0));
                float3 sigma = sqrt(var) * gamma + float3(0.015, 0.015, 0.015);
                float3 clampedPrev = ycocgToRgbPost(clamp(rgbToYCoCgPost(prevSample.xyz), mu - sigma, mu + sigma));
                nextHistLen = min(prevHistLen + 1.0, 32.0);
                float blendAlpha = max(1.0 / nextHistLen, lerp(0.10, 0.34, clamp(motionLen * 0.1, 0.0, 1.0)));
                if (hasGbufferVfx(worldHit.w))
                {
                    blendAlpha = max(blendAlpha, 0.75);
                }
                tempHdr = lerp(clampedPrev, rawRad, blendAlpha);
                lumaStd *= lerp(0.45, 0.90, blendAlpha);
            }
        }
    }

    GpuHistorySample hOut;
    hOut.radAndSignedDepth = float4(tempHdr, sampleIsDemod ? linearViewZ : -linearViewZ);
    hOut.varNormLenFlags = float4(
        lumaStd,
        asfloat(packOctNormalU32(centerNorm)),
        nextHistLen,
        worldHit.w
    );
    gHistoryOut[idx] = hOut;
}

// ============================================================================
// Pass 2A: `[numthreads(8, 8, 1)]` `16×16` LDS Stride-2 (`9×9`) Variance-Guided À-Trous Wavelet!
// When `SKY_FLAG_TEMPORAL_SPLIT_ACTIVE` is set, reads already-reprojected `gHistoryOut` directly
// (0 redundant temporal reprojections in the halo!). Otherwise falls back cleanly to inline reprojection.
// ============================================================================
groupshared float4 sAtrousRadDepth[256];
groupshared float4 sAtrousNormRough[256];
groupshared float4 sAtrousWorldHit[256];
groupshared float4 sTempRadStd[256];

[shader("compute")]
[numthreads(8, 8, 1)]
void csSvgfAtrousWavelet(
    uint3 groupId : SV_GroupID,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint groupIndex : SV_GroupIndex
)
{
    GpuFrameUniforms u = gPostUniforms[0];
    uint width = u.countsAndFlags.x;
    uint height = u.countsAndFlags.y;
    uint flags = u.countsAndFlags.w & 0xFFFFu;
    bool temporalSplitActive = (decodeSkyFlags(u.skyParams0.w) & SKY_FLAG_TEMPORAL_SPLIT_ACTIVE) != 0u;
    int baseX = int(groupId.x * 8u) - 4;
    int baseY = int(groupId.y * 8u) - 4;

    // Step 1: Cooperatively preload `16×16 = 256` samples (`4` per thread) into LDS!
    for (uint loadIdx = groupIndex; loadIdx < 256u; loadIdx += 64u)
    {
        int lx = int(loadIdx & 15u);
        int ly = int(loadIdx >> 4u);
        int gx = clamp(baseX + lx, 0, int(width) - 1);
        int gy = clamp(baseY + ly, 0, int(height) - 1);
        uint gIdx = uint(gy) * width + uint(gx);
        GpuGbufferSample s = gGbufferIn[gIdx];
        sAtrousRadDepth[loadIdx] = s.radianceAndDepth;
        sAtrousNormRough[loadIdx] = s.normalAndRoughness;
        sAtrousWorldHit[loadIdx] = s.worldPosAndHit;
        if (temporalSplitActive)
        {
            GpuHistorySample hs = gHistoryOut[gIdx];
            sTempRadStd[loadIdx] = float4(hs.radAndSignedDepth.xyz, hs.varNormLenFlags.x);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // Fallback path when caller did not dispatch `csSvgfTemporalReproject` beforehand.
    if (!temporalSplitActive)
    {
        float3 camFwd = normalize(u.cameraForwardAspect.xyz);
        for (uint loadIdx = groupIndex; loadIdx < 256u; loadIdx += 64u)
        {
            int lx = int(loadIdx & 15u);
            int ly = int(loadIdx >> 4u);
            int gx = baseX + lx;
            int gy = baseY + ly;
            int clampedGx = clamp(gx, 0, int(width) - 1);
            int clampedGy = clamp(gy, 0, int(height) - 1);

            float3 rawRad = sAtrousRadDepth[loadIdx].xyz;
            float3 sampleNorm = sAtrousNormRough[loadIdx].xyz;
            float4 worldHit = sAtrousWorldHit[loadIdx];
            bool sampleHit = isGbufferHit(worldHit.w);
            bool sampleIsDemod = isGbufferDemod(worldHit.w);

            float3 m1Ycc = float3(0.0, 0.0, 0.0);
            float3 m2Ycc = float3(0.0, 0.0, 0.0);
            float mCnt = 0.0;
            [unroll]
            for (int wy = -1; wy <= 1; ++wy)
            {
                int sy = clamp(ly + wy, 0, 15);
                [unroll]
                for (int wx = -1; wx <= 1; ++wx)
                {
                    int sx = clamp(lx + wx, 0, 15);
                    uint sIdx = uint(sy * 16 + sx);
                    if (isGbufferDemod(sAtrousWorldHit[sIdx].w) == sampleIsDemod)
                    {
                        float3 nYcc = rgbToYCoCgPost(sAtrousRadDepth[sIdx].xyz);
                        m1Ycc += nYcc;
                        m2Ycc += nYcc * nYcc;
                        mCnt += 1.0;
                    }
                }
            }
            float invMCnt = 1.0 / max(mCnt, 1.0);
            float3 mu = m1Ycc * invMCnt;
            float3 var = max(float3(0.0, 0.0, 0.0), m2Ycc * invMCnt - mu * mu);
            float lumaStd = sqrt(max(1e-6, var.x));

            float3 tempHdr = rawRad;
            float linearViewZ = max(0.01, dot(worldHit.xyz - u.cameraEyeFov.xyz, camFwd));
            float nextHistLen = 1.0;
            if ((flags & 1u) == 0u)
            {
                float4 prevClip = mul(u.prevViewProj, float4(worldHit.xyz, 1.0));
                if (prevClip.w > 1e-4)
                {
                    float2 prevNdc = prevClip.xy / prevClip.w;
                    float2 prevUv = float2(prevNdc.x * 0.5 + 0.5, 0.5 - prevNdc.y * 0.5);
                    float2 prevPx = prevUv * float2(float(width), float(height)) - float2(0.5, 0.5);
                    float2 motionPx = float2(float(clampedGx), float(clampedGy)) - prevPx;

                    bool histValid = false;
                    float prevHistLen = 0.0;
                    float4 prevSample = sampleHistoryBilinearEx(
                        prevPx, width, height, prevClip.w, sampleNorm, sampleHit, sampleIsDemod, histValid, prevHistLen
                    );
                    if (histValid)
                    {
                        float motionLen = length(motionPx);
                        float gamma = lerp(1.45, 0.85, clamp(motionLen * 0.15, 0.0, 1.0));
                        float3 sigma = sqrt(var) * gamma + float3(0.015, 0.015, 0.015);
                        float3 clampedPrev = ycocgToRgbPost(clamp(rgbToYCoCgPost(prevSample.xyz), mu - sigma, mu + sigma));
                        nextHistLen = min(prevHistLen + 1.0, 32.0);
                        float blendAlpha = max(1.0 / nextHistLen, lerp(0.11, 0.34, clamp(motionLen * 0.1, 0.0, 1.0)));
                        if (hasGbufferVfx(worldHit.w))
                        {
                            blendAlpha = max(blendAlpha, 0.75);
                        }
                        tempHdr = lerp(clampedPrev, rawRad, blendAlpha);
                        lumaStd *= lerp(0.45, 0.90, blendAlpha);
                    }
                }
            }

            sTempRadStd[loadIdx] = float4(tempHdr, lumaStd);
            if (lx >= 4 && lx < 12 && ly >= 4 && ly < 12 && gx >= 0 && gy >= 0 && uint(gx) < width && uint(gy) < height)
            {
                GpuHistorySample hOut;
                hOut.radAndSignedDepth = float4(tempHdr, sampleIsDemod ? linearViewZ : -linearViewZ);
                hOut.varNormLenFlags = float4(lumaStd, asfloat(packOctNormalU32(sampleNorm)), nextHistLen, worldHit.w);
                gHistoryOut[uint(gy) * width + uint(gx)] = hOut;
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    // Step 3: Stride-2 (`step = 2`, `9×9` span) Variance-Guided B3-Spline À-Trous Wavelet!
    uint px = dispatchThreadId.x;
    uint py = dispatchThreadId.y;
    if (px >= width || py >= height)
    {
        return;
    }
    uint idx = py * width + px;
    int cx = int(groupThreadId.x) + 4;
    int cy = int(groupThreadId.y) + 4;
    uint cLds = uint(cy * 16 + cx);

    float4 centerTS = sTempRadStd[cLds];
    float centerDepth = sAtrousRadDepth[cLds].w;
    float4 centerNR = sAtrousNormRough[cLds];
    bool hit = isGbufferHit(sAtrousWorldHit[cLds].w);
    bool centerVfx = hasGbufferVfx(sAtrousWorldHit[cLds].w);
    bool centerIsDemod = isGbufferDemod(sAtrousWorldHit[cLds].w);

    float3 centerRad = centerTS.xyz;
    float centerStd = centerTS.w;
    float3 centerNorm = centerNR.xyz;
    float centerRough = centerNR.w;
    float centerLuma = dot(centerRad, float3(0.2126, 0.7152, 0.0722));
    float sharpMirrorSuppress = smoothstep(0.032, 0.095, centerRough) * (centerVfx ? 0.10 : 1.0);
    float phiL = lerp(0.85, 2.25, centerRough) * max(centerStd, 0.025) + lerp(0.015, 0.055, centerRough);

    float sumW = 0.0;
    float sumVar = 0.0;
    float3 sumHdr = float3(0.0, 0.0, 0.0);

    for (int ky = -2; ky <= 2; ++ky)
    {
        float wy = b3SplineWeight(ky);
        int sy = cy + ky * 2;
        for (int kx = -2; kx <= 2; ++kx)
        {
            float wx = b3SplineWeight(kx);
            int sx = cx + kx * 2;
            uint qLds = uint(sy * 16 + sx);
            if (isGbufferDemod(sAtrousWorldHit[qLds].w) != centerIsDemod)
            {
                continue;
            }
            float4 qTS = sTempRadStd[qLds];
            float qDepth = sAtrousRadDepth[qLds].w;
            float3 qNorm = sAtrousNormRough[qLds].xyz;
            float qLuma = dot(qTS.xyz, float3(0.2126, 0.7152, 0.0722));

            float kSpatial = (kx == 0 && ky == 0) ? (wx * wy) : (wx * wy * sharpMirrorSuppress);
            float nDot = max(0.0, dot(centerNorm, qNorm));
            float wN = hit ? ((nDot > 1e-4) ? pow(nDot, 32.0) : 0.0) : 1.0;
            float wZ = exp(-abs(centerDepth - qDepth) / max(0.06 * centerDepth, min(0.04, centerDepth * 0.12 + 0.004)));
            float wL = exp(-abs(centerLuma - qLuma) / max(phiL, 1e-4));
            float w = kSpatial * wN * wZ * wL;

            sumW += w;
            sumHdr += qTS.xyz * w;
            sumVar += (w * w) * (qTS.w * qTS.w);
        }
    }

    float invW = 1.0 / max(sumW, 1e-5);
    float3 atrousHdr = sumHdr * invW;
    float filteredStd = sqrt(max(0.0, sumVar * invW * invW));
    gAtrousBuffer[idx] = float4(atrousHdr, filteredStd);
}

// ============================================================================
// Pass 2B-Bloom: 5-Mip Physically Based Karis-Averaged Downsample + Dual-Kawase
// Tent Upsample HDR Bloom Pyramid (`Jimenez SIGGRAPH 2014`)
// ============================================================================
struct GpuBloomPassUniforms
{
    uint srcW;
    uint srcH;
    uint dstW;
    uint dstH;
    uint mipLevel;       // 0 = extract from G-buffer/À-Trous to half-res, 1..4 = pyramid downsample
    uint atrousActive;
    float threshold;
    float filterRadius;
};

[[vk::binding(0, 0)]] StructuredBuffer<GpuBloomPassUniforms> gBloomUni;
[[vk::binding(1, 0)]] StructuredBuffer<float4> gBloomSrc;
[[vk::binding(2, 0)]] RWStructuredBuffer<float4> gBloomDst;
[[vk::binding(3, 0)]] StructuredBuffer<GpuGbufferSample> gBloomGbuf;
[[vk::binding(4, 0)]] StructuredBuffer<float4> gBloomAtrous;

float3 fetchBloomSourcePx(int x, int y, GpuBloomPassUniforms bu)
{
    uint cx = uint(clamp(x, 0, int(bu.srcW) - 1));
    uint cy = uint(clamp(y, 0, int(bu.srcH) - 1));
    uint idx = cy * bu.srcW + cx;
    if (bu.mipLevel == 0u)
    {
        GpuGbufferSample gs = gBloomGbuf[idx];
        float3 irr = (bu.atrousActive != 0u) ? gBloomAtrous[idx].xyz : gs.radianceAndDepth.xyz;
        float3 hdr = max(irr * unpackGbufferDemodFactor(gs.worldPosAndHit.w), float3(0.0, 0.0, 0.0));
        // Soft-knee threshold extraction preserving saturated HDR color ratios.
        float luma = dot(hdr, float3(0.2126, 0.7152, 0.0722));
        float knee = max(0.25, bu.threshold * 0.5);
        float soft = clamp(luma - bu.threshold + knee, 0.0, 2.0 * knee);
        float contrib = max(luma - bu.threshold, (soft * soft) / max(4.0 * knee, 1e-4));
        return (luma > 1e-5) ? (hdr * (contrib / luma)) : float3(0.0, 0.0, 0.0);
    }
    return max(gBloomSrc[idx].xyz, float3(0.0, 0.0, 0.0));
}

float karisWeight(float3 c)
{
    float l = dot(c, float3(0.2126, 0.7152, 0.0722));
    return 1.0 / (1.0 + max(l, 0.0));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csBloomDownsampleKaris(uint3 tid : SV_DispatchThreadID)
{
    GpuBloomPassUniforms bu = gBloomUni[0];
    if (tid.x >= bu.dstW || tid.y >= bu.dstH)
    {
        return;
    }

    int sx = int(tid.x * 2u);
    int sy = int(tid.y * 2u);

    // 13-tap Jimenez box-tent downsample with Karis firefly suppression on mip 0!
    float3 a = fetchBloomSourcePx(sx - 2, sy - 2, bu);
    float3 b = fetchBloomSourcePx(sx,     sy - 2, bu);
    float3 c = fetchBloomSourcePx(sx + 2, sy - 2, bu);
    float3 d = fetchBloomSourcePx(sx - 1, sy - 1, bu);
    float3 e = fetchBloomSourcePx(sx + 1, sy - 1, bu);
    float3 f = fetchBloomSourcePx(sx - 2, sy,     bu);
    float3 g = fetchBloomSourcePx(sx,     sy,     bu);
    float3 h = fetchBloomSourcePx(sx + 2, sy,     bu);
    float3 i = fetchBloomSourcePx(sx - 1, sy + 1, bu);
    float3 j = fetchBloomSourcePx(sx + 1, sy + 1, bu);
    float3 k = fetchBloomSourcePx(sx - 2, sy + 2, bu);
    float3 l = fetchBloomSourcePx(sx,     sy + 2, bu);
    float3 m = fetchBloomSourcePx(sx + 2, sy + 2, bu);

    float3 g0 = (d + e + i + j) * 0.25;
    float3 g1 = (a + b + f + g) * 0.25;
    float3 g2 = (b + c + g + h) * 0.25;
    float3 g3 = (f + g + k + l) * 0.25;
    float3 g4 = (g + h + l + m) * 0.25;

    float3 outCol;
    if (bu.mipLevel == 0u)
    {
        float w0 = karisWeight(g0) * 0.50;
        float w1 = karisWeight(g1) * 0.125;
        float w2 = karisWeight(g2) * 0.125;
        float w3 = karisWeight(g3) * 0.125;
        float w4 = karisWeight(g4) * 0.125;
        outCol = (g0 * w0 + g1 * w1 + g2 * w2 + g3 * w3 + g4 * w4) / max(w0 + w1 + w2 + w3 + w4, 1e-5);
    }
    else
    {
        outCol = g0 * 0.50 + (g1 + g2 + g3 + g4) * 0.125;
    }

    gBloomDst[tid.y * bu.dstW + tid.x] = float4(min(outCol, float3(32.0, 32.0, 32.0)), 1.0);
}

float3 sampleBloomSrcBilinear(float2 uv, uint sw, uint sh)
{
    float2 fCoord = clamp(
        uv * float2(float(sw), float(sh)) - float2(0.5, 0.5),
        float2(0.0, 0.0),
        float2(float(sw - 1u), float(sh - 1u))
    );
    uint x0 = uint(floor(fCoord.x));
    uint y0 = uint(floor(fCoord.y));
    uint x1 = min(x0 + 1u, sw - 1u);
    uint y1 = min(y0 + 1u, sh - 1u);
    float2 f = fCoord - float2(float(x0), float(y0));
    float3 c00 = gBloomSrc[y0 * sw + x0].xyz;
    float3 c10 = gBloomSrc[y0 * sw + x1].xyz;
    float3 c01 = gBloomSrc[y1 * sw + x0].xyz;
    float3 c11 = gBloomSrc[y1 * sw + x1].xyz;
    return lerp(lerp(c00, c10, f.x), lerp(c01, c11, f.x), f.y);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csBloomUpsampleDualKawase(uint3 tid : SV_DispatchThreadID)
{
    GpuBloomPassUniforms bu = gBloomUni[0];
    if (tid.x >= bu.dstW || tid.y >= bu.dstH)
    {
        return;
    }

    float2 uv = (float2(float(tid.x), float(tid.y)) + float2(0.5, 0.5)) / float2(float(bu.dstW), float(bu.dstH));
    float2 texel = float2(1.0 / max(float(bu.srcW), 1.0), 1.0 / max(float(bu.srcH), 1.0)) * max(0.5, bu.filterRadius);

    // 9-tap Dual-Kawase / 3×3 tent upsample filter (zero starburst aliasing, silky isotropic halo!).
    float3 sum = sampleBloomSrcBilinear(uv + float2(-texel.x, -texel.y), bu.srcW, bu.srcH) * 1.0;
    sum += sampleBloomSrcBilinear(uv + float2(0.0,      -texel.y), bu.srcW, bu.srcH) * 2.0;
    sum += sampleBloomSrcBilinear(uv + float2( texel.x, -texel.y), bu.srcW, bu.srcH) * 1.0;
    sum += sampleBloomSrcBilinear(uv + float2(-texel.x,  0.0),     bu.srcW, bu.srcH) * 2.0;
    sum += sampleBloomSrcBilinear(uv,                               bu.srcW, bu.srcH) * 4.0;
    sum += sampleBloomSrcBilinear(uv + float2( texel.x,  0.0),     bu.srcW, bu.srcH) * 2.0;
    sum += sampleBloomSrcBilinear(uv + float2(-texel.x,  texel.y), bu.srcW, bu.srcH) * 1.0;
    sum += sampleBloomSrcBilinear(uv + float2(0.0,       texel.y), bu.srcW, bu.srcH) * 2.0;
    sum += sampleBloomSrcBilinear(uv + float2( texel.x,  texel.y), bu.srcW, bu.srcH) * 1.0;

    uint dstIdx = tid.y * bu.dstW + tid.x;
    float3 prevDst = gBloomDst[dstIdx].xyz;
    gBloomDst[dstIdx] = float4(prevDst + sum * (1.0 / 16.0), 1.0);
}

// ============================================================================
// Pass 2B: `[numthreads(8, 8, 1)]` `12×12` LDS Stride-1 À-Trous + Linear HDR
//          Froxel Fog + Dual-Kawase Bloom + AgX/ACES Tonemap & Film Post Stack
// ============================================================================
groupshared float4 sTileRadDepth[144];
groupshared float4 sTileNormRough[144];
groupshared float4 sTileDemod[144];

float3 fetchModulatedPostRad(uint pIdx, bool atrousActive)
{
    GpuGbufferSample gs = gGbufferIn[pIdx];
    float3 irr = atrousActive ? gAtrousBuffer[pIdx].xyz : gs.radianceAndDepth.xyz;
    return irr * unpackGbufferDemodFactor(gs.worldPosAndHit.w);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csSvgfTemporalAndCinematicPost(
    uint3 groupId : SV_GroupID,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint groupIndex : SV_GroupIndex
)
{
    GpuFrameUniforms u = gPostUniforms[0];
    uint width = u.countsAndFlags.x;
    uint height = u.countsAndFlags.y;
    bool atrousActive = (u.countsAndFlags.w & 0x80000000u) != 0u;
    uint skyFlags = decodeSkyFlags(u.skyParams0.w);
    bool froxelHdrActive = (skyFlags & SKY_FLAG_FROXEL_HDR_ACTIVE) != 0u;
    bool bloomPyramidActive = (skyFlags & SKY_FLAG_BLOOM_PYRAMID_ACTIVE) != 0u;
    int baseX = int(groupId.x * 8u) - 2;
    int baseY = int(groupId.y * 8u) - 2;

    for (uint loadIdx = groupIndex; loadIdx < 144u; loadIdx += 64u)
    {
        int lx = int(loadIdx % 12u);
        int ly = int(loadIdx / 12u);
        int gx = clamp(baseX + lx, 0, int(width) - 1);
        int gy = clamp(baseY + ly, 0, int(height) - 1);
        uint gIdx = uint(gy) * width + uint(gx);
        GpuGbufferSample s = gGbufferIn[gIdx];
        float3 srcRad = atrousActive ? gAtrousBuffer[gIdx].xyz : s.radianceAndDepth.xyz;
        sTileRadDepth[loadIdx] = float4(srcRad, s.radianceAndDepth.w);
        sTileNormRough[loadIdx] = s.normalAndRoughness;
        sTileDemod[loadIdx] = float4(
            unpackGbufferDemodFactor(s.worldPosAndHit.w),
            isGbufferDemod(s.worldPosAndHit.w) ? 1.0 : 0.0
        );
    }
    GroupMemoryBarrierWithGroupSync();

    uint px = dispatchThreadId.x;
    uint py = dispatchThreadId.y;
    if (px >= width || py >= height)
    {
        return;
    }
    uint idx = py * width + px;
    uint frameIdx = (u.countsAndFlags.z >> 16u) & 0xFFFFu;
    uint flags = u.countsAndFlags.w & 0xFFFFu;

    int cx = int(groupThreadId.x) + 2;
    int cy = int(groupThreadId.y) + 2;
    uint cLds = uint(cy * 12 + cx);

    float4 centerRD = sTileRadDepth[cLds];
    float4 centerNR = sTileNormRough[cLds];
    float3 centerDemod = sTileDemod[cLds].xyz;
    bool centerIsDemod = (sTileDemod[cLds].w > 0.5);
    GpuGbufferSample centerFull = gGbufferIn[idx];
    bool centerHit = isGbufferHit(centerFull.worldPosAndHit.w);

    float3 centerRad = centerRD.xyz;
    float centerDepth = centerRD.w;
    float3 centerNorm = centerNR.xyz;
    float centerRough = centerNR.w;
    float centerLuma = dot(centerRad, float3(0.2126, 0.7152, 0.0722));
    float centerStd = atrousActive ? gAtrousBuffer[idx].w : 0.25;
    // Fixed variance-guided `phiL` (actually used below for `wL` instead of being overwritten by a dead variable!).
    float phiL = atrousActive
        ? max(0.035, lerp(0.75, 1.75, centerRough) * max(centerStd, 0.020) + lerp(0.02, 0.10, centerRough) + centerLuma * 0.12)
        : max(0.18, centerLuma * lerp(0.55, 2.4, centerRough) + lerp(0.05, 0.26, centerRough));

    float sumW = 0.0;
    float3 sumHdr = float3(0.0, 0.0, 0.0);
    float3 m1Ycc = float3(0.0, 0.0, 0.0);
    float3 m2Ycc = float3(0.0, 0.0, 0.0);
    float mCnt = 0.0;
    float3 bloomAccum = float3(0.0, 0.0, 0.0);
    float3 dofAccum = float3(0.0, 0.0, 0.0);
    float dofWeightSum = 0.0;

    float3 kuwMean[4] = { float3(0, 0, 0), float3(0, 0, 0), float3(0, 0, 0), float3(0, 0, 0) };
    float3 kuwSq[4] = { float3(0, 0, 0), float3(0, 0, 0), float3(0, 0, 0), float3(0, 0, 0) };
    float kuwCnt[4] = { 0.0, 0.0, 0.0, 0.0 };

    float focusDist = max(0.1, u.postParams1.x);
    float cocScale = max(0.0, u.postParams1.y);
    float centerCoc = clamp(abs(centerDepth - focusDist) / focusDist * cocScale, 0.0, 4.0);
    bool postVfx = hasGbufferVfx(centerFull.worldPosAndHit.w);
    float sharpMirrorSuppress = smoothstep(0.032, 0.095, centerRough) * (postVfx ? 0.12 : 1.0);

    for (int dy = -2; dy <= 2; ++dy)
    {
        float wy = b3SplineWeight(dy);
        for (int dx = -2; dx <= 2; ++dx)
        {
            float wx = b3SplineWeight(dx);
            uint qLds = uint((cy + dy) * 12 + (cx + dx));
            float4 qRD = sTileRadDepth[qLds];
            float4 qNR = sTileNormRough[qLds];
            float4 qDemodPack = sTileDemod[qLds];
            bool qIsDemod = (qDemodPack.w > 0.5);
            float3 qIrr = qRD.xyz;
            float3 qFullRad = qIrr * qDemodPack.xyz;
            float qDepth = qRD.w;

            if (!atrousActive && qIsDemod == centerIsDemod && abs(dx) <= 1 && abs(dy) <= 1)
            {
                float3 qYcc = rgbToYCoCgPost(qIrr);
                m1Ycc += qYcc;
                m2Ycc += qYcc * qYcc;
                mCnt += 1.0;
            }

            if (dx <= 0 && dy <= 0) { kuwMean[0] += qFullRad; kuwSq[0] += qFullRad * qFullRad; kuwCnt[0] += 1.0; }
            if (dx >= 0 && dy <= 0) { kuwMean[1] += qFullRad; kuwSq[1] += qFullRad * qFullRad; kuwCnt[1] += 1.0; }
            if (dx <= 0 && dy >= 0) { kuwMean[2] += qFullRad; kuwSq[2] += qFullRad * qFullRad; kuwCnt[2] += 1.0; }
            if (dx >= 0 && dy >= 0) { kuwMean[3] += qFullRad; kuwSq[3] += qFullRad * qFullRad; kuwCnt[3] += 1.0; }

            if (!bloomPyramidActive)
            {
                float qFullLuma = dot(qFullRad, float3(0.2126, 0.7152, 0.0722));
                if (qFullLuma > 1.05)
                {
                    float karisW = ((qFullLuma - 1.05) / qFullLuma) / (1.0 + qFullLuma * 0.14);
                    bloomAccum += qFullRad * karisW;
                }
            }

            float dist2 = float(dx * dx + dy * dy);
            if (centerCoc > 0.05 && dist2 <= centerCoc * centerCoc + 0.5)
            {
                dofAccum += qFullRad;
                dofWeightSum += 1.0;
            }

            if (qIsDemod == centerIsDemod)
            {
                float qIrrLuma = dot(qIrr, float3(0.2126, 0.7152, 0.0722));
                float kSpatial = (dx == 0 && dy == 0) ? (wx * wy) : (wx * wy * sharpMirrorSuppress);
                float nDot = max(0.0, dot(centerNorm, qNR.xyz));
                float wN = centerHit ? ((nDot > 1e-4) ? pow(nDot, 24.0) : 0.0) : 1.0;
                float wZ = exp(-abs(centerDepth - qDepth) / max(0.07 * centerDepth, min(0.04, centerDepth * 0.12 + 0.004)));
                float wL = exp(-abs(centerLuma - qIrrLuma) / max(phiL, 1e-4));
                float w = kSpatial * wN * wZ * wL;
                sumW += w;
                sumHdr += qIrr * w;
            }
        }
    }

    float3 denoisedIrr = (sumW > 1e-5) ? (sumHdr / sumW) : centerRad;

    float3 resolvedIrr = denoisedIrr;
    float2 motionPx = float2(0.0, 0.0);
    float3 camFwd = normalize(u.cameraForwardAspect.xyz);
    float linearViewZ = max(0.01, dot(centerFull.worldPosAndHit.xyz - u.cameraEyeFov.xyz, camFwd));
    float nextHistLen = 1.0;
    if ((flags & 1u) == 0u)
    {
        float4 prevClip = mul(u.prevViewProj, float4(centerFull.worldPosAndHit.xyz, 1.0));
        if (prevClip.w > 1e-4)
        {
            float2 prevNdc = prevClip.xy / prevClip.w;
            float2 prevUv = float2(prevNdc.x * 0.5 + 0.5, 0.5 - prevNdc.y * 0.5);
            float2 prevPx = prevUv * float2(float(width), float(height)) - float2(0.5, 0.5);
            motionPx = float2(float(px), float(py)) - prevPx;

            if (!atrousActive)
            {
                bool histValid = false;
                float prevHistLen = 0.0;
                float4 prevSample = sampleHistoryBilinearEx(
                    prevPx, width, height, prevClip.w, centerNorm, centerHit, centerIsDemod, histValid, prevHistLen
                );
                if (histValid)
                {
                    float invMCnt = 1.0 / max(mCnt, 1.0);
                    float3 mu = m1Ycc * invMCnt;
                    float3 var = max(float3(0.0, 0.0, 0.0), m2Ycc * invMCnt - mu * mu);
                    float motionLen = length(motionPx);
                    float gamma = lerp(1.55, 1.00, clamp(motionLen * 0.12, 0.0, 1.0));
                    float3 sigma = sqrt(var) * gamma + float3(0.015, 0.015, 0.015);
                    float3 clampedPrev = ycocgToRgbPost(clamp(rgbToYCoCgPost(prevSample.xyz), mu - sigma, mu + sigma));
                    nextHistLen = min(prevHistLen + 1.0, 32.0);
                    float blendAlpha = max(1.0 / nextHistLen, lerp(0.09, 0.24, clamp(motionLen * 0.08, 0.0, 1.0)));
                    resolvedIrr = lerp(clampedPrev, denoisedIrr, blendAlpha);
                }
            }
        }
    }
    if (!atrousActive)
    {
        GpuHistorySample hOut;
        hOut.radAndSignedDepth = float4(resolvedIrr, centerIsDemod ? linearViewZ : -linearViewZ);
        hOut.varNormLenFlags = float4(0.25, asfloat(packOctNormalU32(centerNorm)), nextHistLen, centerFull.worldPosAndHit.w);
        gHistoryOut[idx] = hOut;
    }

    float3 effectiveDemod = centerDemod;
    if (centerHit && centerIsDemod && centerRough > 0.08 && centerCoc < 0.15)
    {
        uint uLds = uint((cy - 1) * 12 + cx);
        uint dLds = uint((cy + 1) * 12 + cx);
        uint lLds = uint(cy * 12 + (cx - 1));
        uint rLds = uint(cy * 12 + (cx + 1));
        bool allNeighborsDemod = (sTileDemod[uLds].w > 0.5)
            && (sTileDemod[dLds].w > 0.5)
            && (sTileDemod[lLds].w > 0.5)
            && (sTileDemod[rLds].w > 0.5);
        float maxRelDz = max(
            max(abs(sTileRadDepth[uLds].w - centerDepth), abs(sTileRadDepth[dLds].w - centerDepth)),
            max(abs(sTileRadDepth[lLds].w - centerDepth), abs(sTileRadDepth[rLds].w - centerDepth))
        ) / max(centerDepth, 0.25);
        float minNormDot = min(
            min(dot(centerNorm, sTileNormRough[uLds].xyz), dot(centerNorm, sTileNormRough[dLds].xyz)),
            min(dot(centerNorm, sTileNormRough[lLds].xyz), dot(centerNorm, sTileNormRough[rLds].xyz))
        );
        float edgeGate = allNeighborsDemod
            ? ((1.0 - smoothstep(0.03, 0.09, maxRelDz)) * smoothstep(0.75, 0.94, minNormDot))
            : 0.0;
        if (edgeGate > 0.01)
        {
            float3 dU = sTileDemod[uLds].xyz;
            float3 dD = sTileDemod[dLds].xyz;
            float3 dL = sTileDemod[lLds].xyz;
            float3 dR = sTileDemod[rLds].xyz;
            float3 mn = min(centerDemod, min(min(dU, dD), min(dL, dR)));
            float3 mx = max(centerDemod, max(max(dU, dD), max(dL, dR)));
            float3 amp = clamp(
                min(mn, max(float3(1.0, 1.0, 1.0) - mx, float3(0.0, 0.0, 0.0)))
                    / max(mx, float3(1e-4, 1e-4, 1e-4)),
                0.0,
                1.0
            );
            float3 w = -sqrt(amp) * (0.145 * edgeGate);
            effectiveDemod = clamp(
                (centerDemod + (dU + dD + dL + dR) * w)
                    / max(float3(1.0, 1.0, 1.0) + 4.0 * w, float3(0.25, 0.25, 0.25)),
                mn,
                mx
            );
        }
    }
    float3 resolvedHdr = resolvedIrr * effectiveDemod;

    int packedMode = int(round(u.postParams1.w));
    float tonemapMode = float(packedMode % 4);
    int artStyleMode = packedMode / 4;

    float3 postHdr = resolvedHdr;
    float2 screenUv = (float2(float(px), float(py)) + float2(0.5, 0.5)) / float2(float(width), float(height));

    // Pre-Tonemap Linear HDR 3D Froxel Volumetric Fog + Anomaly/Campfire Volumes (`REN-H07`)!
    if (froxelHdrActive)
    {
        float froxelZ = centerHit ? min(centerDepth, 120.0) : 120.0;
        float4 froxelFog = samplePostFroxelFog(screenUv, froxelZ, 0.25, 120.0);
        postHdr = postHdr * clamp(froxelFog.w, 0.0, 1.0) + max(froxelFog.xyz, float3(0.0, 0.0, 0.0));
    }

    if (artStyleMode == 1)
    {
        float bestVar = 1e9;
        float3 bestMean = postHdr;
        int bestSector = 0;
        [unroll]
        for (int qi = 0; qi < 4; ++qi)
        {
            float invN = 1.0 / max(kuwCnt[qi], 1.0);
            float3 m = kuwMean[qi] * invN;
            float3 v3 = max(float3(0.0, 0.0, 0.0), kuwSq[qi] * invN - m * m);
            float sVar = v3.x + v3.y + v3.z;
            if (sVar < bestVar)
            {
                bestVar = sVar;
                bestMean = m;
                bestSector = qi;
            }
        }
        float strokeAngle = float(bestSector) * 0.785398 + centerNorm.x * 0.6;
        float2 strokeUv = float2(
            float(px) * cos(strokeAngle) - float(py) * sin(strokeAngle),
            float(px) * sin(strokeAngle) + float(py) * cos(strokeAngle)
        );
        float bristle = sin(strokeUv.y * 0.85) * cos(strokeUv.x * 0.18);
        float pLuma = dot(bestMean, float3(0.2126, 0.7152, 0.0722));
        float gouacheLuma = (floor(pLuma * 10.0 + 0.5) / 10.0);
        float3 saturated = lerp(float3(pLuma, pLuma, pLuma), bestMean, 1.26);
        postHdr = max(float3(0.0, 0.0, 0.0), saturated * (lerp(pLuma, gouacheLuma, 0.42) / max(pLuma, 1e-4)) * (1.0 + bristle * 0.065));
    }

    if (centerCoc > 0.05 && dofWeightSum > 0.0)
    {
        postHdr = lerp(postHdr, dofAccum / dofWeightSum, clamp(centerCoc * 0.25, 0.0, 0.85));
    }

    float motionBlurStr = u.postParams1.z;
    if (motionBlurStr > 0.01 && centerDepth >= 0.40 && dot(motionPx, motionPx) > 0.25)
    {
        float2 mbDir = clamp(motionPx * motionBlurStr, float2(-12.0, -12.0), float2(12.0, 12.0));
        float3 mbSum = postHdr;
        float mbW = 1.0;
        [unroll]
        for (int ms = -2; ms <= 2; ++ms)
        {
            if (ms != 0)
            {
                float fracS = float(ms) * 0.25;
                int mx = clamp(int(round(float(px) + mbDir.x * fracS)), 0, int(width) - 1);
                int my = clamp(int(round(float(py) + mbDir.y * fracS)), 0, int(height) - 1);
                uint mIdx = uint(my) * width + uint(mx);
                float mDepth = gGbufferIn[mIdx].radianceAndDepth.w;
                float depthGate = (mDepth <= centerDepth * 1.15 + 0.25) ? 0.65 : 0.15;
                float3 tapRad = fetchModulatedPostRad(mIdx, atrousActive);
                mbSum += tapRad * depthGate;
                mbW += depthGate;
            }
        }
        postHdr = lerp(postHdr, mbSum / mbW, 0.55);
    }

    float2 ppeDuality = float2(u.ppeColorGrayDualityH.w, u.ppeColorAddDualityV.w);
    if (abs(ppeDuality.x) > 1e-4 || abs(ppeDuality.y) > 1e-4)
    {
        int2 dPx = int2(round(ppeDuality * float2(float(width), float(height))));
        uint dIdxA = uint(clamp(int(py) + dPx.y, 0, int(height) - 1)) * width + uint(clamp(int(px) + dPx.x, 0, int(width) - 1));
        uint dIdxB = uint(clamp(int(py) - dPx.y, 0, int(height) - 1)) * width + uint(clamp(int(px) - dPx.x, 0, int(width) - 1));
        float3 radA = fetchModulatedPostRad(dIdxA, atrousActive);
        float3 radB = fetchModulatedPostRad(dIdxB, atrousActive);
        postHdr = 0.45 * postHdr + 0.275 * (radA + radB);
    }
    float ppeBlur = clamp(u.ppeNoiseBlur.w, 0.0, 0.92);
    if (ppeBlur > 0.005)
    {
        int blurR = max(1, int(round(ppeBlur * 10.0)));
        uint bL = uint(py) * width + uint(clamp(int(px) - blurR, 0, int(width) - 1));
        uint bR = uint(py) * width + uint(clamp(int(px) + blurR, 0, int(width) - 1));
        uint bU = uint(clamp(int(py) - blurR, 0, int(height) - 1)) * width + uint(px);
        uint bD = uint(clamp(int(py) + blurR, 0, int(height) - 1)) * width + uint(px);
        float3 blurAvg = 0.25 * (
            fetchModulatedPostRad(bL, atrousActive) +
            fetchModulatedPostRad(bR, atrousActive) +
            fetchModulatedPostRad(bU, atrousActive) +
            fetchModulatedPostRad(bD, atrousActive)
        );
        postHdr = lerp(postHdr, blurAvg, ppeBlur * 0.75);
    }

    float caStrength = u.postParams0.y;
    if (caStrength > 0.0005)
    {
        float2 screenCenter = float2(float(width), float(height)) * 0.5;
        float2 radial = (float2(float(px), float(py)) - screenCenter) * caStrength;
        int rx = clamp(int(round(float(px) + radial.x)), 0, int(width) - 1);
        int ry = clamp(int(round(float(py) + radial.y)), 0, int(height) - 1);
        int bx = clamp(int(round(float(px) - radial.x)), 0, int(width) - 1);
        int by = clamp(int(round(float(py) - radial.y)), 0, int(height) - 1);
        uint rIdx = uint(ry) * width + uint(rx);
        uint bIdx = uint(by) * width + uint(bx);
        float rCh = fetchModulatedPostRad(rIdx, atrousActive).x;
        float bCh = fetchModulatedPostRad(bIdx, atrousActive).z;
        postHdr.x = lerp(postHdr.x, rCh, 0.45);
        postHdr.z = lerp(postHdr.z, bCh, 0.45);
    }

    // Physically Based 5-Mip Dual-Kawase HDR Bloom (before AgX tonemap; falls back smoothly to 5×5 Karis core).
    float bloomInt = max(0.0, u.postParams0.x);
    if (bloomInt > 0.0005)
    {
        float3 totalBloom = bloomPyramidActive
            ? sampleBloomHalfResBilinear(screenUv, width, height) * 0.32
            : (bloomAccum / 25.0);
        postHdr += totalBloom * bloomInt;
    }

    float4 expState = gExposureState[0];
    float activeEv = ((flags & 16u) != 0u && expState.z > 0.5) ? expState.x : u.cameraRightExposure.w;
    postHdr *= exp2(-activeEv);

    // Subtle physical cosine-fourth optical lens vignette.
    float2 uvNorm = screenUv * 2.0 - float2(1.0, 1.0);
    float rVig2 = dot(uvNorm, uvNorm);
    float cosV = clamp(1.0 - rVig2 * u.postParams0.z * 0.28, 0.38, 1.0);
    float vig = cosV * cosV;
    postHdr *= vig;

    float3 mapped = evalDisplayTonemap(postHdr, tonemapMode);
    float3 srgb = agxLinearToSrgb(mapped);

    // Fixed `colorGradeParams.z` saturation gate: honor explicit `saturation` whenever either contrast OR saturation is set!
    bool hasGradeContrast = u.colorGradeParams.y > 0.01;
    float gradeContrast = hasGradeContrast ? u.colorGradeParams.y : 1.0;
    float gradeSaturation = (hasGradeContrast || u.colorGradeParams.z > 0.001) ? u.colorGradeParams.z : 1.0;
    if (abs(gradeContrast - 1.0) > 1e-3)
    {
        float3 cPow = float3(gradeContrast, gradeContrast, gradeContrast);
        float3 lo = 0.5 * pow(max(srgb * 2.0, float3(1e-5, 1e-5, 1e-5)), cPow);
        float3 hi = float3(1.0, 1.0, 1.0) - 0.5 * pow(max((float3(1.0, 1.0, 1.0) - srgb) * 2.0, float3(1e-5, 1e-5, 1e-5)), cPow);
        srgb = clamp(lerp(lo, hi, step(float3(0.5, 0.5, 0.5), srgb)), 0.0, 1.0);
    }
    if (abs(gradeSaturation - 1.0) > 1e-3)
    {
        float sLuma = dot(srgb, float3(0.2126, 0.7152, 0.0722));
        float maxCh = max(srgb.x, max(srgb.y, srgb.z));
        float minCh = min(srgb.x, min(srgb.y, srgb.z));
        float curSat = maxCh - minCh;
        float vibWeight = (gradeSaturation > 1.0)
            ? (1.0 + (gradeSaturation - 1.0) * (1.15 - 0.55 * curSat))
            : gradeSaturation;
        srgb = clamp(float3(sLuma, sLuma, sLuma) + (srgb - float3(sLuma, sLuma, sLuma)) * vibWeight, 0.0, 1.0);
    }

    if (artStyleMode == 2)
    {
        float dL = sTileRadDepth[uint(cy * 12 + (cx - 1))].w;
        float dR = sTileRadDepth[uint(cy * 12 + (cx + 1))].w;
        float dU = sTileRadDepth[uint((cy - 1) * 12 + cx)].w;
        float dD = sTileRadDepth[uint((cy + 1) * 12 + cx)].w;
        float3 nR = sTileNormRough[uint(cy * 12 + (cx + 1))].xyz;
        float3 nD = sTileNormRough[uint((cy + 1) * 12 + cx)].xyz;
        float depthEdge = (abs(dR - dL) + abs(dD - dU)) / max(centerDepth * 0.18, 0.12);
        float normEdge = (1.0 - dot(centerNorm, nR)) + (1.0 - dot(centerNorm, nD));
        float ink = smoothstep(0.65, 1.35, max(depthEdge, normEdge * 2.2));

        float luma = max(1e-4, dot(srgb, float3(0.2126, 0.7152, 0.0722)));
        float celLuma = (floor(luma * 5.0 + 0.35) / 5.0);
        celLuma = (luma > 0.85) ? luma : max(0.05, celLuma);
        srgb = clamp(srgb * (celLuma / luma), 0.0, 1.0);
        srgb = lerp(srgb, float3(0.04, 0.04, 0.06), ink * 0.92);
    }
    else if (artStyleMode == 3)
    {
        float igNoise = frac(52.9829189 * frac(0.06711056 * float(px) + 0.00583715 * float(py))) - 0.5;
        float3 dithered = clamp(srgb + float3(igNoise, igNoise, igNoise) * (1.0 / 14.0), 0.0, 1.0);
        srgb = round(dithered * float3(15.0, 15.0, 12.0)) / float3(15.0, 15.0, 12.0);
    }

    float ppeGrayAmt = clamp(u.ppeColorBaseGray.w, 0.0, 1.0);
    if (ppeGrayAmt > 1e-4)
    {
        float ppeLuma = dot(srgb, u.ppeColorGrayDualityH.xyz);
        srgb = lerp(srgb, float3(ppeLuma, ppeLuma, ppeLuma), ppeGrayAmt);
    }
    if (u.ppeNoiseBlur.x > 0.001)
    {
        float nFps = max(1.0, u.ppeNoiseBlur.z);
        float nGrain = max(1.0, u.ppeNoiseBlur.y);
        uint nStep = uint(max(0.0, floor(u.cameraUpTime.w * nFps)));
        uint gx = uint(floor(float(px) / nGrain));
        uint gy = uint(floor(float(py) / nGrain));
        uint nSeed = pcgHash((gy * 4099u + gx) ^ (nStep * 1597334677u));
        float nVal = float(nSeed & 0xFFFFu) / 65535.0;
        srgb = lerp(srgb, float3(nVal, nVal, nVal), clamp(u.ppeNoiseBlur.x * 0.45, 0.0, 0.85));
    }
    float3 ppeMul = (dot(u.ppeColorBaseGray.xyz, u.ppeColorBaseGray.xyz) > 1e-5)
        ? (u.ppeColorBaseGray.xyz * 2.0)
        : float3(1.0, 1.0, 1.0);
    srgb = clamp(srgb * ppeMul + u.ppeColorAddDualityV.xyz, 0.0, 1.0);

    // Luminance-weighted filmic grain (strongest in organic midtones, tapers cleanly in deep blacks & bright sky!).
    float grainStrength = u.postParams0.w;
    if (grainStrength > 0.0001)
    {
        uint gSeed = pcgHash(idx ^ (frameIdx * 1597334677u));
        float g1 = float(gSeed & 0xFFFFu) / 65535.0;
        float g2 = float((gSeed >> 16u) & 0xFFFFu) / 65535.0;
        // Triangular-distribution filmic grain (`g1 - g2` in `[-1, 1]`, smoother than uniform!).
        float triNoise = (g1 - g2);
        float sLuma = dot(srgb, float3(0.2126, 0.7152, 0.0722));
        float midtoneWeight = 0.28 + 0.72 * (4.0 * sLuma * (1.0 - sLuma));
        float grain = triNoise * grainStrength * midtoneWeight;
        srgb = clamp(srgb + float3(grain, grain, grain), 0.0, 1.0);
    }

    uint r8 = uint(round(srgb.x * 255.0));
    uint g8 = uint(round(srgb.y * 255.0));
    uint b8 = uint(round(srgb.z * 255.0));
    gFinalRgbaOut[idx] = ((flags & 2u) != 0u)
        ? (b8 | (g8 << 8u) | (r8 << 16u) | 0xFF000000u)
        : (r8 | (g8 << 8u) | (b8 << 16u) | 0xFF000000u);
}

#endif
