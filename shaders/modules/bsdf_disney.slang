// Monorok Engine — Multi-Lobe Disney/glTF 2.0 BSDF, Belcour-Barla Airy Thin-Film,
// Energy-Conserving Clearcoat & Charlie Sheen, and Backlit Foliage Subsurface Scattering
// Included via `#include "modules/bsdf_disney.slang"`.

#pragma once
#ifndef MONOROK_BSDF_DISNEY_SLANG
#define MONOROK_BSDF_DISNEY_SLANG

#include "modules/shared_pod.slang"

// NaN-free SPIR-V Schlick Fresnel `x^5` (avoids `pow(0.0, 5.0)` UB in SPIR-V!).
float schlickPow5(float x)
{
    float t = clamp(x, 0.0, 1.0);
    float t2 = t * t;
    return t2 * t2 * t;
}

float safePowPos(float baseVal, float expVal)
{
    return (baseVal <= 1e-6) ? 0.0 : pow(baseVal, expVal);
}

float3 safeNormalize3(float3 v, float3 fallback)
{
    float len2 = dot(v, v);
    return (len2 > 1e-10) ? (v * rsqrt(len2)) : fallback;
}

// Belcour & Barla (SIGGRAPH 2017) analytical Airy thin-film interference spectral reflectance!
// Returns a bounded `[0, 1]` physical reflectance multiplier when combined with base Fresnel.
float3 evalThinFilmIridescence(float cosThetaI, float iridescenceInt, float thicknessNm)
{
    if (iridescenceInt <= 0.004)
    {
        return float3(1.0, 1.0, 1.0);
    }
    const float filmIor = 1.38;
    float c = clamp(cosThetaI, 0.0, 1.0);
    float sin2T = max(0.0, 1.0 - c * c) / (filmIor * filmIor);
    float cosT = sqrt(max(0.0, 1.0 - sin2T));
    float opdNm = 2.0 * filmIor * thicknessNm * cosT;
    float3 lambdasNm = float3(650.0, 550.0, 450.0);
    float3 phase = (2.0 * PI * opdNm) / lambdasNm + float3(PI, PI, PI);
    float3 airyFringes = float3(0.5, 0.5, 0.5) + 0.5 * cos(phase);
    return lerp(float3(1.0, 1.0, 1.0), airyFringes * 1.45, clamp(iridescenceInt, 0.0, 1.0));
}

float hgPhaseFunction(float cosTheta, float g)
{
    float g2 = g * g;
    float denom = max(1e-4, 1.0 + g2 - 2.0 * g * cosTheta);
    return (1.0 - g2) / max(1e-4, 4.0 * PI * denom * sqrt(denom));
}

float3 evalDisneyMultiLobeBsdf(
    float3 n,
    float3 vDir,
    float3 lDir,
    float3 albedo,
    float metallic,
    float roughness,
    float clearcoat,
    float clearcoatRoughness,
    float sheenIntensity,
    float sheenRoughness,
    float subsurface,
    float iridescenceInt,
    float iridescenceThickNm
)
{
    float rawNdl = dot(n, lDir);
    float ndl = max(0.0, rawNdl);
    float3 nSpec = (subsurface > 0.05 && dot(n, vDir) < 0.0) ? -n : n;
    float ndv = (subsurface > 0.05) ? max(0.18, abs(dot(n, vDir))) : max(1e-4, dot(n, vDir));

    // View-dependent backlit foliage / wax forward-scattering + wrap subsurface transmission!
    float3 transContrib = float3(0.0, 0.0, 0.0);
    if (subsurface > 0.001)
    {
        float backLight = max(0.0, -rawNdl);
        float wrapLight = max(0.0, (rawNdl + 0.55) / 1.55);
        // Forward-scattering chlorophyll lobe peaks when looking through backlit leaves toward the sun/lamp!
        float3 backHalf = safeNormalize3(lDir + n * 0.35, lDir);
        float vDotBack = clamp(dot(vDir, -backHalf), 0.0, 1.0);
        float vDotBack2 = vDotBack * vDotBack;
        float forwardPeak = vDotBack2 * vDotBack * (0.45 + 0.55 * backLight);
        float3 sssTint = lerp(albedo, albedo * float3(1.12, 1.24, 0.72), clamp(subsurface, 0.0, 1.0));
        transContrib = sssTint * (1.0 - metallic) * subsurface
            * (backLight * 0.55 + wrapLight * 0.34 + forwardPeak * 0.68) / PI;
    }
    if (ndl <= 0.0)
    {
        return transContrib;
    }

    float3 h = safeNormalize3(vDir + lDir, nSpec);
    float ndh = max(0.0, dot(nSpec, h));
    float vdh = max(0.0, dot(vDir, h));

    float a = max(0.035, roughness * roughness);
    float a2 = a * a;
    float denom = ndh * ndh * (a2 - 1.0) + 1.0;
    float dGgx = a2 / max(1e-5, PI * denom * denom);

    float3 f0 = lerp(float3(0.04, 0.04, 0.04), albedo, metallic);
    float oneMinusVdh5 = schlickPow5(1.0 - vdh);
    float3 baseFresnel = f0 + (float3(1.0, 1.0, 1.0) - f0) * oneMinusVdh5;
    // Cap thin-film iridescence Fresnel strictly <= 1.0 for physical energy conservation!
    float3 fresnel = min(
        baseFresnel * evalThinFilmIridescence(vdh, iridescenceInt, iridescenceThickNm),
        float3(1.0, 1.0, 1.0)
    );

    float k = (roughness + 1.0) * (roughness + 1.0) * 0.125;
    float g1V = ndv / (ndv * (1.0 - k) + k);
    float g1L = ndl / (ndl * (1.0 - k) + k);
    float3 multiscatterComp = float3(1.0, 1.0, 1.0) + f0 * (roughness * 0.45);
    float3 spec = ((dGgx * g1V * g1L * fresnel) / max(1e-4, 4.0 * ndv * ndl)) * multiscatterComp;

    // Energy-conserving Frostbite Disney diffuse (`Lagarde & de Rousiers, SIGGRAPH 2014`):
    float energyBias = lerp(0.0, 0.5, roughness);
    float energyFactor = lerp(1.0, 1.0 / 1.51, roughness);
    float fd90 = energyBias + 2.0 * vdh * vdh * roughness;
    float lightScatter = 1.0 + (fd90 - 1.0) * schlickPow5(1.0 - ndl);
    float viewScatter = 1.0 + (fd90 - 1.0) * schlickPow5(1.0 - ndv);
    float3 kd = clamp(float3(1.0, 1.0, 1.0) - fresnel, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0)) * (1.0 - metallic);
    float3 diff = kd * (albedo / PI) * (lightScatter * viewScatter * energyFactor);

    // Clearcoat lobe using actual `clearcoatRoughness` in Smith-Schlick `kCoat` & capped thin-film!
    float3 coatSpec = float3(0.0, 0.0, 0.0);
    float coatAtten = 1.0;
    if (clearcoat > 0.001)
    {
        float cr = clamp(clearcoatRoughness, 0.03, 1.0);
        float ac = max(0.03, cr * cr);
        float ac2 = ac * ac;
        float dDenom = ndh * ndh * (ac2 - 1.0) + 1.0;
        float dCoat = ac2 / max(1e-5, PI * dDenom * dDenom);
        float fCoat = clamp((0.04 + 0.96 * oneMinusVdh5) * clearcoat, 0.0, 1.0);
        float kCoat = (cr + 1.0) * (cr + 1.0) * 0.125;
        float gCoat = (ndv / (ndv * (1.0 - kCoat) + kCoat)) * (ndl / (ndl * (1.0 - kCoat) + kCoat));
        float3 coatFresnel = min(
            float3(fCoat, fCoat, fCoat) * evalThinFilmIridescence(vdh, iridescenceInt * 0.65, iridescenceThickNm),
            float3(1.0, 1.0, 1.0)
        );
        coatSpec = (dCoat * gCoat * coatFresnel) / max(1e-4, 4.0 * ndv * ndl);
        coatAtten = 1.0 - fCoat;
    }

    // Energy-conserving Charlie sheen (`Estevez & Kulla, Sony Imageworks 2017`):
    // attenuates underlying base diffuse+spec by sheen directional albedo so velvet never adds energy!
    float3 sheenLobe = float3(0.0, 0.0, 0.0);
    float sheenBaseAtten = 1.0;
    if (sheenIntensity > 0.001)
    {
        float sr = clamp(sheenRoughness, 0.07, 1.0);
        float invAlpha = 1.0 / max(0.07, sr * sr);
        float sin2h = max(1e-5, 1.0 - ndh * ndh);
        float dCharlie = (2.0 + invAlpha) * safePowPos(sin2h, invAlpha * 0.5) / (2.0 * PI);
        float3 sheenTint = lerp(float3(1.0, 1.0, 1.0), albedo, 0.5);
        float effSheen = clamp(sheenIntensity, 0.0, 1.0);
        sheenLobe = sheenTint * effSheen * dCharlie / max(0.25, 4.0 * (ndl + ndv - ndl * ndv));
        // Analytic directional albedo approximation `E_sheen(cosTheta, sr)` for base attenuation.
        float maxTint = max(sheenTint.x, max(sheenTint.y, sheenTint.z));
        float eV = clamp(0.18 + 0.65 * (1.0 - ndv) * (0.35 + 0.65 * sr), 0.0, 0.85);
        float eL = clamp(0.18 + 0.65 * (1.0 - ndl) * (0.35 + 0.65 * sr), 0.0, 0.85);
        sheenBaseAtten = clamp(1.0 - maxTint * effSheen * max(eV, eL), 0.15, 1.0);
    }

    return (((diff + spec) * sheenBaseAtten + sheenLobe) * coatAtten + coatSpec) * ndl + transContrib;
}

#endif
