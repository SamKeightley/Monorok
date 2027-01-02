// Monorok Engine — Canonical AgX Filmic & ACES Display Mapping (`SPEC.md REN-004`)
// Included via `#include "modules/tonemap_agx.slang"` across SPIR-V 1.5, DXIL SM 6.6, and `module common`.

#pragma once
#ifndef MONOROK_TONEMAP_AGX_SLANG
#define MONOROK_TONEMAP_AGX_SLANG

// Canonical AgX neutral 6th-order filmic polynomial mapping scene-referred linear HDR to [0, 1] linear SDR.
float3 agxFilmicCanonical(float3 linearHdr)
{
    float3 x = max(linearHdr, float3(0.0, 0.0, 0.0));
    float3 logEnc = clamp((log2(x + float3(1e-5, 1e-5, 1e-5)) + 10.0) / 16.5, 0.0, 1.0);
    float3 x2 = logEnc * logEnc;
    float3 x4 = x2 * x2;
    return clamp(
        15.5 * x4 * x2 - 40.14 * x4 * logEnc + 31.96 * x4 - 6.868 * x2 * logEnc + 0.4298 * x2 + 0.1191 * logEnc - 0.00232,
        0.0,
        1.0
    );
}

// Punchy AgX display look (contrast power + chroma saturation boost, NaN-safe for SPIR-V `pow(0, p)`).
float3 agxFilmicPunchy(float3 linearHdr)
{
    float3 base = agxFilmicCanonical(linearHdr);
    float3 agx = pow(max(base, float3(1e-6, 1e-6, 1e-6)), float3(1.22, 1.22, 1.22));
    float luma = dot(agx, float3(0.2126, 0.7152, 0.0722));
    return clamp(float3(luma, luma, luma) + (agx - float3(luma, luma, luma)) * 1.25, 0.0, 1.0);
}

// Fitted ACES rational filmic curve mapping scene-referred linear HDR to [0, 1] linear SDR.
float3 agxAcesFitted(float3 linearHdr)
{
    float3 x = max(linearHdr, float3(0.0, 0.0, 0.0));
    float3 num = x * (x + 0.0245786) - 0.000090537;
    float3 den = x * (0.983729 * x + 0.432951) + 0.238081;
    return clamp(num / max(den, float3(1e-6, 1e-6, 1e-6)), 0.0, 1.0);
}

// Display gamma 2.2 OETF helper for [0, 1] linear SDR output (SPIR-V `pow(0, p)` safe).
float3 agxLinearToSrgb(float3 linearSdr)
{
    float3 clamped = clamp(linearSdr, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));
    return pow(max(clamped, float3(1e-6, 1e-6, 1e-6)), float3(1.0 / 2.2, 1.0 / 2.2, 1.0 / 2.2));
}

#endif
