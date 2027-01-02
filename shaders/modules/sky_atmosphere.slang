// Monorok Engine — Physical Atmospheric Sky, Procedural Clouds, Stars/Moon, Lightning,
// Atmospheric Emission Modes & Unified `64×32` Equirectangular Sky LUT
// Included via `#include "modules/sky_atmosphere.slang"`.

#pragma once
#ifndef MONOROK_SKY_ATMOSPHERE_SLANG
#define MONOROK_SKY_ATMOSPHERE_SLANG

#include "modules/gbuffer_packing.slang"
#include "modules/bsdf_disney.slang"

static const uint SKY_LUT_W = 64u;
static const uint SKY_LUT_H = 32u;

float3 rotateAroundY(float3 v, float angleRad)
{
    float ca = cos(angleRad);
    float sa = sin(angleRad);
    return float3(v.x * ca + v.z * sa, v.y, -v.x * sa + v.z * ca);
}

// Samples a `6 * facePx × facePx` horizontal cubemap strip `[+X, -X, +Y, -Y, +Z, -Z]` in right-handed space.
float3 sampleCubemapStrip(Texture2D<float4> stripTex, float3 d)
{
    float3 ad = abs(d);
    uint faceIdx = 0u;
    float ma = 1e-5;
    float sc = 0.0;
    float tc = 0.0;
    if (ad.x >= ad.y && ad.x >= ad.z)
    {
        ma = max(ad.x, 1e-5);
        if (d.x >= 0.0)
        {
            faceIdx = 0u;
            sc = -d.z;
            tc = -d.y;
        }
        else
        {
            faceIdx = 1u;
            sc = d.z;
            tc = -d.y;
        }
    }
    else if (ad.y >= ad.x && ad.y >= ad.z)
    {
        ma = max(ad.y, 1e-5);
        if (d.y >= 0.0)
        {
            faceIdx = 2u;
            sc = d.x;
            tc = d.z;
        }
        else
        {
            faceIdx = 3u;
            sc = d.x;
            tc = -d.z;
        }
    }
    else
    {
        ma = max(ad.z, 1e-5);
        if (d.z >= 0.0)
        {
            faceIdx = 4u;
            sc = d.x;
            tc = -d.y;
        }
        else
        {
            faceIdx = 5u;
            sc = -d.x;
            tc = -d.y;
        }
    }
    uint stripW = 6u;
    uint stripH = 1u;
    stripTex.GetDimensions(stripW, stripH);
    float pad = 0.65 / max(float(stripH), 16.0);
    float fu = clamp(0.5 * (sc / ma + 1.0), pad, 1.0 - pad);
    float fv = clamp(0.5 * (tc / ma + 1.0), pad, 1.0 - pad);
    return stripTex.SampleLevel(gLinearSampler, float2((float(faceIdx) + fu) / 6.0, fv), 0.0).xyz;
}

float skyValueNoise2d(float2 p)
{
    float2 i = floor(p);
    float2 f = frac(p);
    float2 u = f * f * (3.0 - 2.0 * f);
    float a = hash2d(i);
    float b = hash2d(i + float2(1.0, 0.0));
    float c = hash2d(i + float2(0.0, 1.0));
    float d = hash2d(i + float2(1.0, 1.0));
    return lerp(lerp(a, b, u.x), lerp(c, d, u.x), u.y);
}

float skyFbm4(float2 p)
{
    float v = 0.0;
    float a = 0.5;
    float2 q = p;
    [unroll]
    for (int i = 0; i < 4; ++i)
    {
        v += a * skyValueNoise2d(q);
        q = float2(q.x * 1.62 - q.y * 1.24, q.x * 1.24 + q.y * 1.62) + float2(13.7, 27.3);
        a *= 0.5;
    }
    return v;
}

float skyFbm3(float2 p)
{
    float v = 0.0;
    float a = 0.52;
    float2 q = p;
    [unroll]
    for (int i = 0; i < 3; ++i)
    {
        v += a * skyValueNoise2d(q);
        q = float2(q.x * 1.64 - q.y * 1.21, q.x * 1.21 + q.y * 1.64) + float2(7.1, 19.4);
        a *= 0.48;
    }
    return v;
}

float skyHash1d(float x)
{
    uint h = pcgHash(uint(int(floor(x)) * 1664525 + 1013904223));
    return float(h & 0x00FFFFFFu) / 16777216.0;
}

float skyValueNoise1d(float x)
{
    float i = floor(x);
    float f = frac(x);
    float u = f * f * (3.0 - 2.0 * f);
    return lerp(skyHash1d(i), skyHash1d(i + 1.0), u);
}

float3 skyHash3dTo3(int3 p)
{
    uint h1 = pcgHash(uint(p.x * 73856093) ^ uint(p.y * 19349663) ^ uint(p.z * 83492791));
    uint h2 = pcgHash(h1 ^ 0x9E3779B9u);
    uint h3 = pcgHash(h2 ^ 0x85EBCA6Bu);
    return float3(
        float(h1 & 0x00FFFFFFu) / 16777216.0,
        float(h2 & 0x00FFFFFFu) / 16777216.0,
        float(h3 & 0x00FFFFFFu) / 16777216.0
    );
}

float lightningFlashEnvelope(float timeSec, uint weatherMode, float weatherInt)
{
    GpuFrameUniforms u = gUniforms[0];
    float explicitFlash = u.lightningParams.w;
    if (explicitFlash > 0.001)
    {
        return explicitFlash;
    }
    if (explicitFlash >= 0.0 || dot(u.lightningParams.xyz, u.lightningParams.xyz) > 0.01)
    {
        return 0.0;
    }
    if (weatherMode != 4u || weatherInt <= 0.01)
    {
        return 0.0;
    }
    float cycle = timeSec * 0.42 - floor(timeSec * 0.42);
    float da = (cycle - 0.12) * 55.0;
    float db = (cycle - 0.165) * 75.0;
    float strikeA = exp(-da * da);
    float strikeB = exp(-db * db) * 0.75;
    return (strikeA + strikeB) * weatherInt * 5.5;
}

float3 evalLightningBolt(float3 dir, float flashIntensity)
{
    GpuFrameUniforms u = gUniforms[0];
    if (flashIntensity <= 0.02 || dot(u.lightningParams.xyz, u.lightningParams.xyz) <= 0.01)
    {
        return float3(0.0, 0.0, 0.0);
    }

    float3 boltApex = safeNormalize3(u.lightningParams.xyz, float3(0.0, 0.5, -0.866));
    float2 boltXZ = boltApex.xz;
    float boltXZLen = length(boltXZ);
    float3 boltHoriz = (boltXZLen > 1e-4)
        ? float3(boltXZ.x / boltXZLen, 0.0, boltXZ.y / boltXZLen)
        : float3(0.0, 0.0, -1.0);
    float3 boltRight = safeNormalize3(cross(float3(0.0, 1.0, 0.0), boltHoriz), float3(1.0, 0.0, 0.0));

    float apexDot = max(0.0, dot(dir, boltApex));
    float cloudBloom = safePowPos(apexDot, 10.0) * 1.85 + safePowPos(apexDot, 48.0) * 4.5;

    float coreTerm = 0.0;
    float forkCoreTerm = 0.0;
    float haloTerm = 0.0;
    float fwdDot = dot(dir, boltHoriz);
    if (fwdDot > 0.15)
    {
        float invFwd = 1.0 / max(fwdDot, 0.15);
        float uAng = dot(dir, boltRight) * invFwd;
        float vAng = dir.y * invFwd;
        float vApex = clamp(boltApex.y / max(boltXZLen, 0.20), 0.18, 1.15);
        float vMask = smoothstep(vApex + 0.035, vApex - 0.02, vAng) * smoothstep(-0.04, 0.015, vAng);

        if (vMask > 1e-4 && abs(uAng) < 0.45)
        {
            float t = clamp((vApex - vAng) / max(vApex + 0.02, 0.15), 0.0, 1.0);
            float seed = u.emissionParams.w;
            float s0 = seed * 37.17;
            float n1 = skyValueNoise1d(t * 9.0 + s0) - 0.5;
            float n2 = skyValueNoise1d(t * 23.0 + s0 * 1.7 + 11.3) - 0.5;
            float n3 = skyValueNoise1d(t * 53.0 + s0 * 2.9 + 29.1) - 0.5;
            float trunkX = (n1 * 0.11 + n2 * 0.042 + n3 * 0.016) * smoothstep(0.0, 0.12, t);
            float dTrunk = abs(uAng - trunkX);

            coreTerm = exp(-dTrunk * 420.0) * 14.0 * vMask;
            haloTerm = (exp(-dTrunk * 55.0) * 2.2 + exp(-dTrunk * 9.5) * 0.35) * vMask;

            float tFork1 = 0.22 + skyHash1d(seed * 13.7 + 3.1) * 0.25;
            float sign1 = (skyHash1d(seed * 19.3 + 5.7) > 0.5) ? 1.0 : -1.0;
            if (t > tFork1)
            {
                float bt1 = (t - tFork1) / max(0.55 - tFork1 * 0.4, 0.2);
                if (bt1 < 1.05)
                {
                    float b1X = trunkX + sign1 * bt1 * 0.095
                        + (skyValueNoise1d(bt1 * 18.0 + s0 + 41.2) - 0.5) * 0.026 * bt1;
                    float bMask1 = smoothstep(0.0, 0.05, bt1) * smoothstep(1.0, 0.15, bt1) * vMask;
                    float dB1 = abs(uAng - b1X);
                    forkCoreTerm += exp(-dB1 * 560.0) * 6.5 * bMask1;
                    haloTerm += exp(-dB1 * 70.0) * 0.90 * bMask1;
                }
            }

            float tFork2 = 0.42 + skyHash1d(seed * 29.1 + 7.9) * 0.25;
            float sign2 = -sign1;
            if (t > tFork2)
            {
                float bt2 = (t - tFork2) / max(0.50 - tFork2 * 0.3, 0.2);
                if (bt2 < 1.05)
                {
                    float b2X = trunkX + sign2 * bt2 * 0.085
                        + (skyValueNoise1d(bt2 * 21.0 + s0 + 73.8) - 0.5) * 0.022 * bt2;
                    float bMask2 = smoothstep(0.0, 0.05, bt2) * smoothstep(1.0, 0.15, bt2) * vMask;
                    float dB2 = abs(uAng - b2X);
                    forkCoreTerm += exp(-dB2 * 600.0) * 5.0 * bMask2;
                    haloTerm += exp(-dB2 * 75.0) * 0.70 * bMask2;
                }
            }
        }
    }

    float flashNorm = clamp(flashIntensity / 2.2, 0.0, 3.5);
    float3 boltCore = float3(0.95, 0.97, 1.0) * (coreTerm + forkCoreTerm * 0.60);
    float3 boltGlow = float3(0.52, 0.72, 1.0) * (haloTerm + cloudBloom);
    return (boltCore + boltGlow) * flashNorm;
}

float3 evalNightStarsAndMoon(
    float3 dir,
    float3 toSun,
    float cloudAlpha,
    float timeSec,
    out float3 outMoonDir
)
{
    outMoonDir = safeNormalize3(
        float3(-toSun.x * 0.85, max(0.28, -toSun.y * 0.9 + 0.18), -toSun.z * 0.85),
        float3(0.0, 0.5, 0.866)
    );
    float nightVis = smoothstep(0.08, -0.10, toSun.y);
    if (nightVis <= 0.001 || dir.y <= -0.02)
    {
        return float3(0.0, 0.0, 0.0);
    }

    float3 contrib = float3(0.0, 0.0, 0.0);
    float starElev = smoothstep(0.03, 0.26, dir.y);
    float clearSky = clamp(1.0 - cloudAlpha, 0.0, 1.0);

    if (clearSky > 0.02 && starElev > 0.005)
    {
        float3 pFine = dir * 210.0;
        int3 cFine = int3(floor(pFine));
        float3 fFine = frac(pFine);
        float3 rFine = skyHash3dTo3(cFine);
        if (rFine.x > 0.80)
        {
            float3 sPos = float3(0.20, 0.20, 0.20) + rFine * 0.60;
            float d2 = dot(fFine - sPos, fFine - sPos);
            float pt = exp(-d2 * 165.0);
            float mag = smoothstep(0.80, 1.0, rFine.x);
            float tw = 0.72 + 0.28 * sin(timeSec * (1.8 + rFine.y * 4.2) + rFine.z * 62.83);
            float3 tempCol = (rFine.z < 0.33)
                ? lerp(float3(1.0, 0.78, 0.58), float3(0.96, 0.97, 1.0), rFine.z * 3.0)
                : lerp(float3(0.96, 0.97, 1.0), float3(0.68, 0.84, 1.0), (rFine.z - 0.33) * 1.49);
            contrib += tempCol * (pt * (0.28 + 0.95 * mag * mag) * tw);
        }

        float3 pBright = dir * 92.0 + float3(31.7, 17.3, 53.1);
        int3 cBright = int3(floor(pBright));
        float3 fBright = frac(pBright);
        float3 rBright = skyHash3dTo3(cBright);
        if (rBright.x > 0.925)
        {
            float3 sPos2 = float3(0.22, 0.22, 0.22) + rBright * 0.56;
            float d2b = dot(fBright - sPos2, fBright - sPos2);
            float pt2 = exp(-d2b * 150.0);
            float tw2 = 0.78 + 0.22 * sin(timeSec * (1.3 + rBright.y * 3.1) + rBright.z * 51.2);
            float3 tempCol2 = lerp(float3(1.0, 0.86, 0.70), float3(0.74, 0.88, 1.0), rBright.z);
            contrib += tempCol2 * (pt2 * 1.55 * tw2);
        }
        contrib *= clearSky * starElev;
    }

    float moonCos = dot(dir, outMoonDir);
    float moonDisc = smoothstep(0.99945, 0.99968, moonCos);
    if (moonDisc > 1e-4)
    {
        float3 mRefUp = (abs(outMoonDir.y) < 0.96) ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
        float3 mRight = safeNormalize3(cross(mRefUp, outMoonDir), float3(1.0, 0.0, 0.0));
        float3 mUp = cross(outMoonDir, mRight);
        float2 mUv = float2(dot(dir, mRight), dot(dir, mUp)) * 45.0;
        float mare = skyFbm3(mUv * 1.4 + float2(2.3, 5.1));
        float limbDark = smoothstep(0.99945, 0.99982, moonCos);
        float3 moonAlbedo = lerp(float3(0.56, 0.60, 0.68), float3(0.96, 0.97, 1.0), smoothstep(0.32, 0.68, mare));
        contrib += moonAlbedo * (moonDisc * (2.6 * (0.65 + 0.35 * limbDark)) * (1.0 - cloudAlpha * 0.92));
    }

    float moonPosCos = max(0.0, moonCos);
    float moonHalo = safePowPos(moonPosCos, 28.0) * 0.11 + safePowPos(moonPosCos, 180.0) * 0.28;
    contrib += float3(0.58, 0.72, 0.95) * (moonHalo * (1.0 - cloudAlpha * 0.55));
    contrib += float3(0.018, 0.028, 0.052) * (0.45 + 0.55 * moonPosCos);
    return contrib * nightVis;
}

float3 applyAtmosphericEmission(
    float3 skyIn,
    float3 dir,
    float3 toSun,
    float cloudAlpha1,
    float timeSec
)
{
    GpuFrameUniforms u = gUniforms[0];
    uint emMode = uint(round(max(0.0, u.emissionParams.x)));
    float emInt = clamp(u.emissionParams.y, 0.0, 1.0);
    if (emMode == 0u || emInt <= 0.002)
    {
        return skyIn;
    }

    float emPhase = u.emissionParams.z;
    float3 sky = skyIn;

    if (emMode == 1u)
    {
        float pulse = 0.78 + 0.22 * sin(timeSec * 2.4 + emPhase * 3.0);
        float3 crimsonSky = lerp(
            float3(0.055, 0.008, 0.006),
            float3(0.76, 0.062, 0.024),
            smoothstep(0.0, 0.55, max(dir.y, 0.0))
        ) * pulse;
        float theta = acos(clamp(dir.y, -1.0, 1.0));
        float ringTheta = frac(emPhase * 0.22) * 1.65;
        float ringWarp = (skyValueNoise2d(dir.xz * 3.5 + float2(emPhase * 0.4, -emPhase * 0.3)) - 0.5) * 0.12;
        float dRing = abs(theta - ringTheta + ringWarp);
        float shockRing = exp(-dRing * 22.0) * 2.6 + exp(-dRing * 5.5) * 0.45;

        sky = lerp(sky, sky * float3(1.15, 0.18, 0.10) + crimsonSky, emInt * 0.85);
        sky += float3(2.2, 0.32, 0.06) * (shockRing * emInt * smoothstep(-0.05, 0.08, dir.y));
        sky += float3(1.35, 0.16, 0.03) * (cloudAlpha1 * pulse * emInt * 0.75);
    }
    else if (emMode == 2u)
    {
        float3 psiSky = lerp(float3(0.03, 0.05, 0.14), float3(0.10, 0.04, 0.22), clamp(dir.y, 0.0, 1.0));
        sky = lerp(sky, sky * float3(0.35, 0.72, 1.25) + psiSky, emInt * 0.78);
        if (dir.y > 0.01)
        {
            float2 aurUv = dir.xz / (dir.y + 0.28);
            float warp = skyFbm3(aurUv * 1.4 + float2(timeSec * 0.16, -emPhase * 0.25));
            float ribbonA = sin(aurUv.x * 4.2 + warp * 5.5 + timeSec * 0.9 + emPhase * 1.8);
            float ribbonB = cos(aurUv.y * 3.6 - warp * 4.8 - timeSec * 0.75 + emPhase * 1.3);
            float cBase = clamp(1.0 - abs(ribbonA * 0.65 + ribbonB * 0.35), 0.0, 1.0);
            float c2 = cBase * cBase;
            float curtain = c2 * c2;
            float shimmer = 0.65 + 0.35 * sin(aurUv.x * 16.0 + aurUv.y * 12.0 + timeSec * 4.5);
            float domeMask = smoothstep(0.01, 0.22, dir.y) * smoothstep(0.98, 0.35, dir.y);
            float3 auroraCol = lerp(float3(0.08, 0.95, 1.15), float3(0.72, 0.18, 1.35), clamp(warp * 1.25, 0.0, 1.0));
            sky += auroraCol * (curtain * shimmer * domeMask * 2.1 * emInt);

            float arcField = skyValueNoise2d(dir.xz * 9.5 + float2(floor(timeSec * 2.5) * 3.7, emPhase * 5.1));
            float sheetArc = smoothstep(0.78, 0.96, arcField) * (0.35 + 0.65 * cloudAlpha1) * smoothstep(0.0, 0.25, dir.y);
            sky += float3(0.65, 0.92, 1.65) * (sheetArc * 1.85 * emInt);
        }
    }
    else
    {
        float3 ashSky = lerp(
            float3(0.28, 0.085, 0.018),
            float3(0.035, 0.022, 0.016),
            smoothstep(0.0, 0.55, max(dir.y, 0.0))
        );
        sky = lerp(sky, sky * float3(0.85, 0.36, 0.10) + ashSky, emInt * 0.85);
        sky += float3(1.15, 0.34, 0.04) * (cloudAlpha1 * (0.45 + 0.55 * smoothstep(0.45, 0.0, max(dir.y, 0.0))) * emInt * 0.65);

        if (dir.y > 0.01)
        {
            float az = atan2(dir.z, dir.x + 1e-6);
            float2 embUv = float2(az * 16.0, dir.y * 22.0 - timeSec * 1.45 - emPhase * 2.0);
            float2 eCell = floor(embUv);
            float2 eFrac = frac(embUv);
            float eHash = hash2d(eCell);
            if (eHash > 0.84)
            {
                float2 eCenter = float2(0.25 + 0.5 * frac(eHash * 17.3), 0.5);
                float2 eDelta = (eFrac - eCenter) * float2(3.2, 0.65);
                float ember = exp(-dot(eDelta, eDelta) * 28.0)
                    * smoothstep(0.01, 0.12, dir.y)
                    * smoothstep(0.75, 0.18, dir.y);
                sky += float3(2.4, 0.78, 0.12) * (ember * emInt * (0.6 + 0.4 * sin(timeSec * 7.0 + eHash * 40.0)));
            }
        }

        float3 eclipseDir = (toSun.y > 0.12) ? toSun : safeNormalize3(float3(toSun.x, 0.28, toSun.z), float3(0.0, 0.28, 0.96));
        float eCos = dot(dir, eclipseDir);
        if (eCos > 0.90)
        {
            float eRad = sqrt(max(0.0, 1.0 - eCos * eCos));
            float eDiscMask = smoothstep(0.028, 0.023, eRad);
            float eR1 = (eRad - 0.0285) * 140.0;
            float eR2 = (eRad - 0.030) * 28.0;
            float eRing = exp(-eR1 * eR1) * 7.5 + exp(-eR2 * eR2) * 1.45;
            float eFlame = 0.75 + 0.25 * skyValueNoise2d(float2(atan2(dir.y - eclipseDir.y, dir.x - eclipseDir.x + 1e-6) * 4.0, timeSec * 1.6 + emPhase));
            sky = lerp(sky, float3(0.004, 0.002, 0.002), eDiscMask * emInt * 0.96);
            sky += float3(2.6, 0.68, 0.10) * (eRing * eFlame * emInt * smoothstep(-0.02, 0.08, eclipseDir.y));
        }
    }

    return sky;
}

float3 evalAtmosphericSky(
    float3 dir,
    float3 toSun,
    float3 sunColor,
    float skyIntensity,
    uint weatherMode,
    float weatherInt,
    float timeSec
)
{
    GpuFrameUniforms u = gUniforms[0];
    float sunY = clamp(toSun.y, -1.0, 1.0);
    float muView = max(dir.y, 0.0);

    float dayFactor = smoothstep(-0.04, 0.26, sunY);
    float sunsetBell = smoothstep(-0.14, 0.03, sunY) * smoothstep(0.34, 0.04, sunY);
    if (weatherMode == 1u)
    {
        sunsetBell = max(sunsetBell, 0.78 * weatherInt);
    }
    float twilightBell = smoothstep(-0.22, -0.04, sunY) * smoothstep(0.10, -0.04, sunY);
    float nightFactor = smoothstep(0.06, -0.14, sunY);

    float opticalDepth = 1.0 / (muView + 0.085);
    float horizGrad = clamp(1.0 - exp(-0.24 * opticalDepth), 0.0, 1.0);
    float lowHorizBand = safePowPos(clamp(1.0 - muView, 0.0, 1.0), 5.5);

    float3 zenithCol = lerp(float3(0.004, 0.008, 0.022), float3(0.042, 0.145, 0.46), dayFactor);
    zenithCol = lerp(zenithCol, float3(0.055, 0.095, 0.28), sunsetBell * 0.78);
    zenithCol = lerp(zenithCol, float3(0.014, 0.026, 0.088), twilightBell * 0.65);

    float3 horizonCol = lerp(float3(0.015, 0.024, 0.048), float3(0.36, 0.56, 0.84), dayFactor);
    horizonCol = lerp(horizonCol, float3(0.74, 0.34, 0.17), sunsetBell * 0.82);
    horizonCol = lerp(horizonCol, float3(0.18, 0.10, 0.18), twilightBell * 0.70);

    float2 viewXZ = dir.xz;
    float2 sunXZ = toSun.xz;
    float vxzLen = length(viewXZ);
    float sxzLen = length(sunXZ);
    float horizAzimuth = (vxzLen > 1e-4 && sxzLen > 1e-4)
        ? dot(viewXZ / vxzLen, sunXZ / sxzLen)
        : 0.0;
    float tsh = max(0.0, horizAzimuth);
    float towardSunHoriz = (tsh * tsh) * (tsh * tsh);
    float antiSunHoriz = safePowPos(max(0.0, -horizAzimuth), 2.5);

    float3 sunAzimuthGlow = float3(1.45, 0.48, 0.12) * (towardSunHoriz * lowHorizBand * (sunsetBell * 0.95 + twilightBell * 0.35));
    float venusBand = smoothstep(0.01, 0.12, muView) * smoothstep(0.40, 0.09, muView);
    float3 beltOfVenus = float3(0.52, 0.22, 0.36) * (antiSunHoriz * venusBand * (sunsetBell * 0.65 + twilightBell * 0.45));
    float earthShadow = antiSunHoriz * smoothstep(0.10, 0.0, muView) * (sunsetBell * 0.45 + twilightBell * 0.55);

    float3 sky = lerp(zenithCol, horizonCol, horizGrad);
    sky = lerp(sky, sky * float3(0.32, 0.38, 0.55), earthShadow);
    sky += sunAzimuthGlow + beltOfVenus;

    if (dir.y < 0.0)
    {
        float groundT = clamp(-dir.y * 4.5, 0.0, 1.0);
        float3 groundScatter = horizonCol * 0.26 + float3(0.025, 0.022, 0.018) * dayFactor;
        sky = lerp(sky, groundScatter, groundT);
    }

    float cloudCoverage = clamp(u.weatherSkyParams0.x, 0.0, 1.0);
    float cloudDensity = clamp(u.weatherSkyParams0.y, 0.0, 1.6);
    float effCoverage = max(cloudCoverage, (weatherMode >= 2u) ? clamp(weatherInt * 0.85, 0.0, 0.96) : 0.0);
    float effDensity = max(cloudDensity, (weatherMode == 4u) ? (0.85 + 0.55 * weatherInt) : 0.0);
    float skyOvercast = smoothstep(0.60, 0.98, effCoverage) * clamp(0.45 + 0.40 * effDensity, 0.0, 0.92);
    float3 overcastBase = (weatherMode == 5u)
        ? lerp(float3(0.04, 0.05, 0.07), float3(0.46, 0.52, 0.60), dayFactor)
        : lerp(float3(0.014, 0.018, 0.028), float3(0.18, 0.22, 0.28), dayFactor);
    sky = lerp(sky, overcastBase * (0.68 + 0.32 * muView), skyOvercast * 0.65);

    float sunAirMass = 1.0 / (max(sunY, 0.0) + 0.065);
    float3 sunAtten = exp(-float3(0.045, 0.115, 0.26) * max(0.0, sunAirMass - 1.0));
    float3 warmSunTint = lerp(sunColor, sunColor * sunAtten * float3(1.25, 0.92, 0.65), clamp(sunsetBell * 1.15, 0.0, 1.0));
    float mu = max(0.0, dot(dir, toSun));
    float sunAboveHoriz = smoothstep(-0.025, 0.035, sunY);
    float diskEdge = smoothstep(0.99968, 0.99990, mu);
    float rNorm = clamp((1.0 - mu) / (1.0 - 0.99968), 0.0, 1.0);
    float limbDark = 0.42 + 0.58 * sqrt(max(0.0, 1.0 - rNorm));
    float3 solarDisk = warmSunTint * (diskEdge * limbDark * 13.5 * sunAboveHoriz);

    float mieTight = hgPhaseFunction(mu, 0.88);
    float mieWide = hgPhaseFunction(mu, 0.58);
    float coronaVis = smoothstep(-0.07, 0.06, sunY);
    float3 solarCorona = warmSunTint * (min(mieTight * 0.085, 2.2) + min(mieWide * 0.14, 0.75)) * coronaVis;

    float flash = lightningFlashEnvelope(timeSec, weatherMode, weatherInt);

    float cloudAlpha1 = 0.0;
    float cirrusAlpha = 0.0;
    float3 cloudCol1 = float3(0.0, 0.0, 0.0);
    float3 cirrusCol = float3(0.0, 0.0, 0.0);
    float3 moonDir = safeNormalize3(
        float3(-toSun.x * 0.85, max(0.28, -toSun.y * 0.9 + 0.18), -toSun.z * 0.85),
        float3(0.0, 0.5, 0.866)
    );

    if (dir.y > 0.005 && (effCoverage > 0.015 || effDensity > 0.05))
    {
        const float R_EARTH = 24.0;
        float yPos = max(dir.y, 0.004);
        float horizonFade = smoothstep(0.005, 0.14, dir.y);
        float2 windVel = u.cloudsOffsetPad.zw;
        float2 windDrift = windVel * (timeSec * 0.0014) + float2(timeSec * 0.0018, timeSec * 0.0008) + u.cloudsOffsetPad.xy * 0.65;

        if (effCoverage > 0.015)
        {
            const float H_CUMULUS = 1.0;
            float tShell = sqrt(R_EARTH * R_EARTH * yPos * yPos + 2.0 * R_EARTH * H_CUMULUS + H_CUMULUS * H_CUMULUS) - R_EARTH * yPos;
            float2 cUv1 = (dir.xz * tShell) * 0.24 + windDrift;
            float baseShape = skyFbm4(cUv1);
            float billow = skyFbm3(cUv1 * 2.65 + float2(4.2, -3.1) + windDrift * 0.18);
            float rawCloud = baseShape * 0.74 + billow * 0.26;
            float covThreshold = lerp(0.84, 0.22, effCoverage);
            float covSoft = lerp(0.14, 0.28, effCoverage);
            float cumulusMask = smoothstep(covThreshold, covThreshold + covSoft, rawCloud);

            if (cumulusMask > 0.002)
            {
                float od = cumulusMask * (0.45 + 1.35 * effDensity) * (0.65 + 0.70 * billow);
                cloudAlpha1 = clamp(1.0 - exp(-od * 1.45), 0.0, 0.98) * horizonFade;

                float sunOccShape = skyFbm3(cUv1 + toSun.xz * 0.14);
                float sunOcc = smoothstep(covThreshold - 0.04, covThreshold + covSoft, sunOccShape) * (0.5 + 0.9 * effDensity);
                float beerShadow = exp(-sunOcc * 1.65);
                float powder = 1.0 - exp(-od * 2.1);

                float cloudPhase = lerp(hgPhaseFunction(mu, 0.72), hgPhaseFunction(mu, -0.25), 0.28);
                float silverLining = clamp(cloudPhase * 1.65, 0.0, 3.2) * exp(-od * 0.65) * smoothstep(-0.04, 0.10, sunY);

                float stormBrood = smoothstep(0.75, 1.45, effDensity);
                float3 ambTop = lerp(horizonCol * 0.75 + zenithCol * 0.45, float3(0.24, 0.27, 0.34) * (0.15 + 0.85 * dayFactor), stormBrood * 0.55);
                float3 ambBot = lerp(horizonCol * 0.28 + float3(0.05, 0.055, 0.07) * dayFactor, float3(0.035, 0.042, 0.056) * (0.25 + 0.75 * dayFactor), stormBrood * 0.78);
                float heightLit = clamp(beerShadow * (0.45 + 0.55 * powder), 0.0, 1.0);
                float3 cloudAmb = lerp(ambBot, ambTop, heightLit);

                float warmUnderWeight = smoothstep(0.32, -0.04, sunY) * smoothstep(-0.14, 0.0, sunY);
                float haTerm = clamp(horizAzimuth * 0.5 + 0.5, 0.0, 1.0);
                float3 sunsetUnder = float3(1.18, 0.42, 0.16)
                    * (0.35 + 0.65 * (haTerm * haTerm))
                    * (warmUnderWeight * (1.0 - stormBrood * 0.55));

                float3 directCloud = warmSunTint * (beerShadow * (0.45 + 0.85 * powder) + silverLining) * (0.95 * smoothstep(-0.06, 0.12, sunY));

                float3 cloudFlashLit = float3(0.0, 0.0, 0.0);
                if (flash > 0.01)
                {
                    float boltProx = (dot(u.lightningParams.xyz, u.lightningParams.xyz) > 0.01)
                        ? safePowPos(max(0.0, dot(dir, safeNormalize3(u.lightningParams.xyz, float3(0.0, 1.0, 0.0)))), 3.5)
                        : 0.45;
                    cloudFlashLit = float3(0.68, 0.82, 1.0) * (flash * (0.14 + 0.68 * boltProx) * (0.35 + 0.65 * powder));
                }

                float mdDot = max(0.0, dot(dir, moonDir));
                float md2 = mdDot * mdDot;
                float3 moonCloudLit = float3(0.06, 0.09, 0.16) * (0.35 + 0.65 * (md2 * md2)) * nightFactor;
                cloudCol1 = cloudAmb + directCloud + sunsetUnder + cloudFlashLit + moonCloudLit;
            }
        }

        if (cloudAlpha1 < 0.96)
        {
            const float H_CIRRUS = 2.6;
            float tCirrus = sqrt(R_EARTH * R_EARTH * yPos * yPos + 2.0 * R_EARTH * H_CIRRUS + H_CIRRUS * H_CIRRUS) - R_EARTH * yPos;
            float2 cirrusPos = (dir.xz * tCirrus) * 0.095;
            float2 cUv2 = float2(cirrusPos.x * 1.85, cirrusPos.y * 0.68) + windDrift * 0.55 + float2(17.3, 9.1);
            float cirrusRaw = skyFbm3(cUv2 + float2(skyValueNoise2d(cUv2 * 1.4) * 0.65, 0.0));
            float cirrusCov = clamp(0.18 + effCoverage * 0.55, 0.0, 0.72);
            cirrusAlpha = smoothstep(lerp(0.76, 0.46, cirrusCov), 0.88, cirrusRaw) * 0.42 * (1.0 - cloudAlpha1 * 0.75) * horizonFade;
            if (cirrusAlpha > 0.002)
            {
                float cirrusSunVis = smoothstep(-0.11, 0.04, sunY);
                float3 cirrusDayNight = float3(0.82, 0.88, 0.96) * dayFactor + float3(0.03, 0.045, 0.08) * nightFactor;
                float3 cirrusWarm = lerp(cirrusDayNight, float3(1.45, 0.46, 0.24), smoothstep(0.24, -0.05, sunY) * cirrusSunVis);
                cirrusCol = cirrusWarm * (0.55 + 0.45 * cirrusSunVis) + warmSunTint * (safePowPos(mu, 16.0) * 0.45 * cirrusSunVis);
            }
        }
    }

    float totalCloudAlpha = clamp(cloudAlpha1 + cirrusAlpha * (1.0 - cloudAlpha1), 0.0, 0.99);

    float3 nightBody = evalNightStarsAndMoon(dir, toSun, totalCloudAlpha, timeSec, moonDir);
    sky += nightBody;

    sky += solarDisk * (1.0 - totalCloudAlpha * 0.95);
    sky += solarCorona * (1.0 - totalCloudAlpha * 0.55);

    if (cirrusAlpha > 0.002)
    {
        sky = lerp(sky, cirrusCol, cirrusAlpha);
    }
    if (cloudAlpha1 > 0.002)
    {
        sky = lerp(sky, cloudCol1, cloudAlpha1);
    }

    sky = applyAtmosphericEmission(sky, dir, toSun, cloudAlpha1, timeSec);

    if (flash > 0.01)
    {
        sky += evalLightningBolt(dir, flash);
        sky += float3(0.55, 0.70, 0.96) * (flash * 0.26 * max(0.15, dir.y * 0.5 + 0.5));
    }

    return max(sky * skyIntensity, float3(0.0, 0.0, 0.0));
}

float3 evalProceduralSkyBase(
    float3 dir,
    float3 toSun,
    float3 sunColor,
    float skyIntensity,
    uint weatherMode,
    float weatherInt,
    float timeSec
)
{
    return evalAtmosphericSky(dir, toSun, sunColor, skyIntensity, weatherMode, weatherInt, timeSec);
}

float3 evalPhysicalSky(
    float3 dir,
    float3 toSun,
    float3 sunColor,
    float skyIntensity,
    uint weatherMode,
    float weatherInt,
    float timeSec
)
{
    GpuFrameUniforms su = gUniforms[0];
    uint skyFlags = decodeSkyFlags(su.skyParams0.w);
    bool hasSkyCube = (skyFlags & SKY_FLAG_CUBEMAPS) != 0u;
    float procBlend = clamp(su.weatherSkyParams0.z, 0.0, 1.0);

    if (!hasSkyCube || procBlend >= 0.999)
    {
        return evalAtmosphericSky(dir, toSun, sunColor, skyIntensity, weatherMode, weatherInt, timeSec);
    }

    float3 skySampleDir = float3(dir.x, max(dir.y, -0.08) * 1.45, dir.z);
    float3 boxDir = safeNormalize3(skySampleDir, float3(0.0, 1.0, 0.0));
    float3 colA = sampleCubemapStrip(gSkyCubemapStripA, rotateAroundY(boxDir, su.skyParams0.y));
    float3 colB = sampleCubemapStrip(gSkyCubemapStripB, rotateAroundY(boxDir, su.skyParams0.z));
    float3 sky = lerp(colA, colB, clamp(su.skyParams0.x, 0.0, 1.0)) * su.skyTintCloudsRot.xyz;
    if (dir.y < -0.02)
    {
        float belowFade = clamp(1.0 + (dir.y + 0.02) * 3.5, 0.14, 1.0);
        sky *= belowFade;
    }

    float cAlpha = 0.0;
    if ((skyFlags & SKY_FLAG_CLOUDS) != 0u && dir.y > -0.02 && su.cloudsColorAlpha.w > 0.005)
    {
        float3 cDir = rotateAroundY(dir, su.skyTintCloudsRot.w);
        float domeDenom = max(cDir.y + 0.32, 0.16);
        float2 cloudUv = (cDir.xz / domeDenom) * 0.28 + su.cloudsOffsetPad.xy;
        float4 cloudSample = gSkyCloudsTex.SampleLevel(gLinearSampler, cloudUv, 0.0);
        float horizonFade = smoothstep(-0.02, 0.16, dir.y);
        cAlpha = clamp(cloudSample.w * su.cloudsColorAlpha.w * horizonFade, 0.0, 0.95);
        sky = lerp(sky, cloudSample.xyz * su.cloudsColorAlpha.xyz, cAlpha);
    }

    float overcast = (weatherMode >= 2u) ? clamp(weatherInt * 0.85, 0.0, 0.92) : 0.0;
    float sunVis = (1.0 - overcast * 0.88) * smoothstep(-0.03, 0.08, toSun.y);
    float mu = max(0.0, dot(dir, toSun));
    float miePhase = hgPhaseFunction(mu, 0.76);
    sky += sunColor * min(miePhase * 0.10, 2.5) * sunVis;
    sky += sunColor * ((mu > 0.98) ? safePowPos(mu, 640.0) : 0.0) * 12.0 * sunVis;

    sky = applyAtmosphericEmission(sky, dir, toSun, cAlpha, timeSec);

    float flash = lightningFlashEnvelope(timeSec, weatherMode, weatherInt);
    if (flash > 0.01)
    {
        sky += evalLightningBolt(dir, flash);
        sky += float3(0.70, 0.82, 1.0) * flash * max(0.15, dir.y * 0.5 + 0.5);
    }
    float3 cubeSky = max(sky * skyIntensity, float3(0.0, 0.0, 0.0));
    if (procBlend > 0.01)
    {
        float3 procSky = evalAtmosphericSky(dir, toSun, sunColor, skyIntensity, weatherMode, weatherInt, timeSec);
        return lerp(cubeSky, procSky, procBlend);
    }
    return cubeSky;
}

float3 evalFastAnalyticSky(
    float3 dir,
    float3 toSun,
    float3 sunColor,
    float skyIntensity,
    uint weatherMode,
    float weatherInt
)
{
    GpuFrameUniforms su = gUniforms[0];
    float sunY = clamp(toSun.y, -1.0, 1.0);
    float muView = max(dir.y, 0.0);
    float dayFactor = smoothstep(-0.04, 0.26, sunY);
    float sunsetBell = smoothstep(-0.14, 0.03, sunY) * smoothstep(0.34, 0.04, sunY);
    if (weatherMode == 1u)
    {
        sunsetBell = max(sunsetBell, 0.78 * weatherInt);
    }
    float twilightBell = smoothstep(-0.22, -0.04, sunY) * smoothstep(0.10, -0.04, sunY);

    float opticalDepth = 1.0 / (muView + 0.085);
    float horizGrad = clamp(1.0 - exp(-0.24 * opticalDepth), 0.0, 1.0);

    float3 zenithCol = lerp(float3(0.004, 0.008, 0.022), float3(0.042, 0.145, 0.46), dayFactor);
    zenithCol = lerp(zenithCol, float3(0.055, 0.095, 0.28), sunsetBell * 0.78);
    zenithCol = lerp(zenithCol, float3(0.014, 0.026, 0.088), twilightBell * 0.65);

    float3 horizonCol = lerp(float3(0.015, 0.024, 0.048), float3(0.36, 0.56, 0.84), dayFactor);
    horizonCol = lerp(horizonCol, float3(0.74, 0.34, 0.17), sunsetBell * 0.82);
    horizonCol = lerp(horizonCol, float3(0.18, 0.10, 0.18), twilightBell * 0.70);

    float3 sky = lerp(zenithCol, horizonCol, horizGrad);

    float cloudCoverage = clamp(su.weatherSkyParams0.x, 0.0, 1.0);
    float cloudDensity = clamp(su.weatherSkyParams0.y, 0.0, 1.6);
    float effCoverage = max(cloudCoverage, (weatherMode >= 2u) ? clamp(weatherInt * 0.85, 0.0, 0.96) : 0.0);
    float effDensity = max(cloudDensity, (weatherMode == 4u) ? (0.85 + 0.55 * weatherInt) : 0.0);
    float skyOvercast = smoothstep(0.60, 0.98, effCoverage) * clamp(0.45 + 0.40 * effDensity, 0.0, 0.92);
    float3 overcastBase = (weatherMode == 5u)
        ? lerp(float3(0.04, 0.05, 0.07), float3(0.46, 0.52, 0.60), dayFactor)
        : lerp(float3(0.014, 0.018, 0.028), float3(0.18, 0.22, 0.28), dayFactor);
    sky = lerp(sky, overcastBase * (0.68 + 0.32 * muView), skyOvercast * 0.65);

    float sd = max(0.0, dot(dir, toSun));
    float sd2 = sd * sd;
    float sunWarm = (sd2 * sd2) * smoothstep(-0.04, 0.12, sunY) * (1.0 - skyOvercast * 0.8);
    sky += sunColor * (sunWarm * 0.10);

    bool hasSkyCube = (decodeSkyFlags(su.skyParams0.w) & SKY_FLAG_CUBEMAPS) != 0u;
    float procBlend = clamp(su.weatherSkyParams0.z, 0.0, 1.0);
    if (hasSkyCube && procBlend < 0.999)
    {
        float3 uniformTint = max(su.skyTintCloudsRot.xyz, float3(0.02, 0.02, 0.02));
        float3 tintedGrad = (su.fogColorStart.x >= 0.0)
            ? lerp(uniformTint * 0.45, su.fogColorStart.xyz / max(skyIntensity, 0.05), horizGrad * 0.65)
            : (sky * uniformTint);
        sky = lerp(tintedGrad, sky, procBlend);
    }

    uint emMode = uint(round(max(0.0, su.emissionParams.x)));
    float emInt = clamp(su.emissionParams.y, 0.0, 1.0);
    if (emMode > 0u && emInt > 0.002)
    {
        float3 emCol = (emMode == 1u)
            ? float3(0.42, 0.045, 0.020)
            : ((emMode == 2u) ? float3(0.06, 0.22, 0.34) : float3(0.32, 0.11, 0.022));
        sky = lerp(sky, emCol, emInt * 0.72);
    }
    return max(sky * skyIntensity, float3(0.0, 0.0, 0.0));
}

// Non-linear horizon-focused latitude parameterization (`Hillaire EGSR 2020`) for `64×32` Sky LUT:
// concentrates vertical texel density near the horizon to eliminate horizon silhouette seams!
float2 skyDirToLutUv(float3 dir)
{
    float3 d = safeNormalize3(dir, float3(0.0, 1.0, 0.0));
    float az = atan2(d.z, d.x);
    float u = frac(az * (0.5 / PI) + 0.5);
    float lat = asin(clamp(d.y, -1.0, 1.0)); // [-PI/2, +PI/2]
    float s = (lat >= 0.0) ? 1.0 : -1.0;
    float v = 0.5 + 0.5 * s * sqrt(abs(lat) * (2.0 / PI));
    return float2(u, clamp(v, 0.0, 1.0));
}

float3 skyLutUvToDir(float2 uv)
{
    float az = (uv.x - 0.5) * (2.0 * PI);
    float dv = uv.y * 2.0 - 1.0;
    float s = (dv >= 0.0) ? 1.0 : -1.0;
    float lat = s * (dv * dv) * (0.5 * PI);
    float cLat = cos(lat);
    return float3(cLat * cos(az), sin(lat), cLat * sin(az));
}

float3 sampleSkyLutBilinear(float3 dir)
{
    float2 uv = skyDirToLutUv(dir);
    float fx = uv.x * float(SKY_LUT_W) - 0.5;
    float fy = clamp(uv.y * float(SKY_LUT_H) - 0.5, 0.0, float(SKY_LUT_H - 1u));
    int x0 = int(floor(fx));
    int y0 = int(floor(fy));
    float tx = fx - float(x0);
    float ty = fy - float(y0);
    uint ux0 = uint((x0 % int(SKY_LUT_W) + int(SKY_LUT_W)) % int(SKY_LUT_W));
    uint ux1 = (ux0 + 1u) % SKY_LUT_W;
    uint uy0 = uint(clamp(y0, 0, int(SKY_LUT_H) - 1));
    uint uy1 = uint(clamp(y0 + 1, 0, int(SKY_LUT_H) - 1));

    float3 c00 = gSkyLut[uy0 * SKY_LUT_W + ux0].xyz;
    float3 c10 = gSkyLut[uy0 * SKY_LUT_W + ux1].xyz;
    float3 c01 = gSkyLut[uy1 * SKY_LUT_W + ux0].xyz;
    float3 c11 = gSkyLut[uy1 * SKY_LUT_W + ux1].xyz;
    return lerp(lerp(c00, c10, tx), lerp(c01, c11, tx), ty);
}

// Unified Sky LUT sampler used by aerial fog, GI/reflection sky misses, and precipitation.
float3 evalSkyLutOrAnalytic(
    float3 dir,
    float3 toSun,
    float3 sunColor,
    float skyIntensity,
    uint weatherMode,
    float weatherInt
)
{
    uint skyFlags = decodeSkyFlags(gUniforms[0].skyParams0.w);
    if ((skyFlags & SKY_FLAG_SKY_LUT_ACTIVE) != 0u)
    {
        return sampleSkyLutBilinear(dir);
    }
    return evalFastAnalyticSky(dir, toSun, sunColor, skyIntensity, weatherMode, weatherInt);
}

// ============================================================================
// Pass 0C: `[numthreads(8, 8, 1)]` Unified `64×32` Sky LUT Generator
// ============================================================================
[shader("compute")]
[numthreads(8, 8, 1)]
void csGenerateSkyLut(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= SKY_LUT_W || tid.y >= SKY_LUT_H)
    {
        return;
    }

    GpuFrameUniforms u = gUniforms[0];
    uint flags = u.countsAndFlags.w & 0xFFFFu;
    uint weatherMode = (flags >> 6u) & 7u;
    float weatherInt = float((flags >> 9u) & 0x7Fu) / 127.0;
    float timeSec = u.cameraUpTime.w;
    float3 toSun = safeNormalize3(u.sunDirLux.xyz, float3(0.0, 1.0, 0.0));
    float3 sunSkyColor = u.sunColorFogDensity.xyz;
    float skyIntensity = max(0.05, u.fogParams.w);

    float2 uv = (float2(float(tid.x), float(tid.y)) + float2(0.5, 0.5)) / float2(float(SKY_LUT_W), float(SKY_LUT_H));
    float3 dir = skyLutUvToDir(uv);
    float3 sky = evalPhysicalSky(dir, toSun, sunSkyColor, skyIntensity, weatherMode, weatherInt, timeSec);
    // Clamp sun-disc singularity slightly inside the diffuse/fog/GI LUT so GI rays never catch 100x spikes.
    float luma = dot(sky, float3(0.2126, 0.7152, 0.0722));
    if (luma > 6.0)
    {
        sky *= (6.0 + log2(1.0 + luma - 6.0)) / luma;
    }
    gSkyLut[tid.y * SKY_LUT_W + tid.x] = float4(sky, 1.0);
}

#endif
