// Monorok Engine v6.0 — Tiled GPU UI Quad, Textured 2D Sprite / Tilemap & 3-Channel MSDF Compositor
// (SPEC.md UI-001, REN-L01, TXT-002)
//
// Entry points:
//   1. `csCompositeUiAndMsdf`          : Legacy standalone 1-pass UI + MSDF compositor (`monorok-studio` / tests).
//   2. `csBinUiTiles`                  : `16×16` screen-tile binning pre-pass (`O(tiles × items)`).
//   3. `csCompositeUiSpritesAndMsdf`   : `[numthreads(16, 16, 1)]` tiled compositor with line-1 early exit on
//                                        uncovered screen tiles (~85% of viewport!) + sprite/MSDF blending.

struct GpuUiPassUniforms
{
    uint width;
    uint height;
    uint quadCount;  // bits [0..23] = quadCount, bit 31 (0x80000000u) = bgraSwizzle, bits [24..30] = spriteTilePxDiv16
    uint glyphCount;
};

struct GpuUiQuadCmd
{
    float4 rectPx;          // (x, y, width, height) in pixels
    float4 fillRgba;        // straight RGBA in [0, 1] (or sprite tint when cornerBorderPad.z >= 0.5)
    float4 borderRgba;      // border RGBA in [0, 1] (or sprite uvRect [uMin, vMin, uMax, vMax] when cornerBorderPad.z >= 0.5)
    float4 cornerBorderPad; // x = cornerRadiusPx, y = borderWidthPx, z = mode (0 = UI rect, 1 = textured sprite), w = atlasTileIndex
};

struct GpuMsdfGlyphCmd
{
    float4 rectPx;    // (x, y, width, height) in pixels
    float4 uvRect;    // (uMin, vMin, uMax, vMax) in [0, 1]
    float4 colorRgba; // straight RGBA in [0, 1]
};

static const uint UI_TILE_PX = 16u;
static const uint UI_BIN_STRIDE = 64u;
static const uint UI_MAX_BIN_QUADS = 20u;
static const uint UI_MAX_BIN_GLYPHS = 43u;
static const uint UI_FLAG_QUAD_OVERFLOW = 0x80000000u;
static const uint UI_FLAG_GLYPH_OVERFLOW = 0x40000000u;

[[vk::binding(0, 0)]]
StructuredBuffer<GpuUiPassUniforms> gUniforms;

[[vk::binding(1, 0)]]
StructuredBuffer<GpuUiQuadCmd> gQuads;

[[vk::binding(2, 0)]]
StructuredBuffer<GpuMsdfGlyphCmd> gGlyphs;

[[vk::binding(3, 0)]]
Texture2D<float4> gMsdfAtlas;

[[vk::binding(4, 0)]]
SamplerState gLinearSampler;

[[vk::binding(5, 0)]]
RWStructuredBuffer<uint> gRgba8Target;

[[vk::binding(6, 0)]]
Texture2D<float4> gSpriteAtlas;

[[vk::binding(7, 0)]]
RWStructuredBuffer<uint> gUiTileBins;

// Optional dynamic `RGBA8` HUD / Split-Screen overlay (`[0]=ovW, [1]=ovH, [2]=dstX, [3]=dstY, [4]=dstW, [5]=dstH, [6]=flags, [7]=pad, [8..]=pixels`).
[[vk::binding(8, 0)]]
StructuredBuffer<uint> gOverlayRgba;

// Dedicated high-resolution `1024×1024`-per-tile 2D UI sprite & bitmap font atlas (`tileIdx >= UI_HIRES_TILE_OFFSET`).
[[vk::binding(9, 0)]]
Texture2D<float4> gUiHiResAtlas;

static const uint UI_HIRES_TILE_OFFSET = 16384u;
static const uint UI_HIRES_TILE_PX = 1024u;

float sdRoundedRect(float2 p, float2 rectPos, float2 rectSize, float radius)
{
    float2 halfSize = max(rectSize * 0.5, float2(0.5, 0.5));
    float r = min(radius, min(halfSize.x, halfSize.y));
    float2 center = rectPos + halfSize;
    float2 q = abs(p - center) - (halfSize - float2(r, r));
    return length(max(q, float2(0.0, 0.0))) + min(max(q.x, q.y), 0.0) - r;
}

float sdSegment2D(float2 p, float2 a, float2 b)
{
    float2 pa = p - a;
    float2 ba = b - a;
    float denom = max(dot(ba, ba), 1e-4);
    float h = clamp(dot(pa, ba) / denom, 0.0, 1.0);
    return length(pa - ba * h);
}

float sampleMedian3(float3 m)
{
    return max(min(m.r, m.g), min(max(m.r, m.g), m.b));
}

float3 uiSrgbToLinear(float3 srgb)
{
    float3 c = clamp(srgb, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));
    float3 lo = c * (1.0 / 12.92);
    float3 hi = pow(max((c + 0.055) * (1.0 / 1.055), float3(1e-6, 1e-6, 1e-6)), float3(2.4, 2.4, 2.4));
    return lerp(lo, hi, step(float3(0.04045, 0.04045, 0.04045), c));
}

float3 uiLinearToSrgb(float3 lin)
{
    float3 c = clamp(lin, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));
    float3 lo = c * 12.92;
    float3 hi = 1.055 * pow(max(c, float3(1e-6, 1e-6, 1e-6)), float3(1.0 / 2.4, 1.0 / 2.4, 1.0 / 2.4)) - 0.055;
    return clamp(lerp(lo, hi, step(float3(0.0031308, 0.0031308, 0.0031308), c)), float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));
}

float3 blendOver(float3 dstSrgb, float4 srcRgba)
{
    float a = clamp(srcRgba.a, 0.0, 1.0);
    if (a <= 0.0)
    {
        return dstSrgb;
    }
    if (a >= 1.0)
    {
        return clamp(srcRgba.rgb, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));
    }
    float3 dstLin = uiSrgbToLinear(dstSrgb);
    float3 srcLin = uiSrgbToLinear(srcRgba.rgb);
    return uiLinearToSrgb(dstLin * (1.0 - a) + srcLin * a);
}

float2 resolveSpriteAtlasUv(uint tileIndex, float2 subUv, uint texW, uint tilePx)
{
    uint safeTilePx = max(16u, tilePx);
    uint gridDim = max(2u, texW / safeTilePx);
    float invGrid = 1.0 / float(gridDim);
    float pad = min(0.02 * invGrid, 0.5 / max(float(texW), 64.0));
    float2 clamped = clamp(subUv, float2(0.0, 0.0), float2(1.0, 1.0));
    float2 inset = float2(pad, pad) + clamped * max(invGrid - 2.0 * pad, 1e-4);
    uint tx = tileIndex % gridDim;
    uint ty = tileIndex / gridDim;
    return float2(float(tx) * invGrid, float(ty) * invGrid) + inset;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csCompositeUiAndMsdf(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    GpuUiPassUniforms u = gUniforms[0];
    uint pxIdx = dispatchThreadId.x;
    uint totalPixels = u.width * u.height;
    if (pxIdx >= totalPixels)
    {
        return;
    }

    bool bgraSwizzle = (u.quadCount & 0x80000000u) != 0u;
    uint quadCount = u.quadCount & 0x00FFFFFFu;
    uint px = pxIdx % u.width;
    uint py = pxIdx / u.width;
    float2 p = float2(float(px) + 0.5, float(py) + 0.5);

    uint packedIn = gRgba8Target[pxIdx];
    float c0 = float(packedIn & 0xFFu) / 255.0;
    float c1 = float((packedIn >> 8u) & 0xFFu) / 255.0;
    float c2 = float((packedIn >> 16u) & 0xFFu) / 255.0;
    float3 rgb = bgraSwizzle ? float3(c2, c1, c0) : float3(c0, c1, c2);

    for (uint qi = 0u; qi < quadCount; ++qi)
    {
        GpuUiQuadCmd q = gQuads[qi];
        if (p.x < q.rectPx.x - 1.0 || p.y < q.rectPx.y - 1.0 ||
            p.x > q.rectPx.x + q.rectPx.z + 1.0 || p.y > q.rectPx.y + q.rectPx.w + 1.0)
        {
            continue;
        }
        if (q.cornerBorderPad.z >= 1.5)
        {
            float sdLine = sdSegment2D(p, q.fillRgba.xy, q.fillRgba.zw) - max(q.cornerBorderPad.x, 0.5);
            float covLine = clamp(0.5 - sdLine, 0.0, 1.0);
            if (covLine > 0.0)
            {
                rgb = blendOver(rgb, float4(q.borderRgba.rgb, q.borderRgba.a * covLine));
            }
            continue;
        }
        float sd = sdRoundedRect(p, q.rectPx.xy, q.rectPx.zw, q.cornerBorderPad.x);
        float outerCov = clamp(0.5 - sd, 0.0, 1.0);
        if (outerCov > 0.0)
        {
            float bw = max(q.cornerBorderPad.y, 0.0);
            float innerCov = (bw > 0.0) ? clamp(0.5 - (sd + bw), 0.0, 1.0) : outerCov;
            float borderFactor = clamp(outerCov - innerCov, 0.0, 1.0);
            rgb = blendOver(rgb, float4(q.fillRgba.rgb, q.fillRgba.a * innerCov));
            if (bw > 0.0)
            {
                rgb = blendOver(rgb, float4(q.borderRgba.rgb, q.borderRgba.a * borderFactor));
            }
        }
    }

    for (uint gi = 0u; gi < u.glyphCount; ++gi)
    {
        GpuMsdfGlyphCmd gl = gGlyphs[gi];
        if (p.x < gl.rectPx.x || p.y < gl.rectPx.y ||
            p.x > gl.rectPx.x + gl.rectPx.z || p.y > gl.rectPx.y + gl.rectPx.w)
        {
            continue;
        }
        float2 localUv = (p - gl.rectPx.xy) / max(gl.rectPx.zw, float2(1.0, 1.0));
        float2 atlasUv = lerp(gl.uvRect.xy, gl.uvRect.zw, clamp(localUv, float2(0.0, 0.0), float2(1.0, 1.0)));
        float4 mtsdfSample = gMsdfAtlas.SampleLevel(gLinearSampler, atlasUv, 0.0);
        float msdfSd = sampleMedian3(mtsdfSample.rgb) - 0.5;
        float trueSd = mtsdfSample.a - 0.5;
        float sd = clamp(msdfSd, trueSd - 0.055, trueSd + 0.055);
        float screenPxRange = max(gl.rectPx.w * 0.25, 1.75);
        float cov = clamp(sd * screenPxRange + 0.5, 0.0, 1.0);
        if (cov > 0.01)
        {
            rgb = blendOver(rgb, float4(gl.colorRgba.rgb, gl.colorRgba.a * cov));
        }
    }

    uint r8 = uint(round(clamp(rgb.r, 0.0, 1.0) * 255.0));
    uint g8 = uint(round(clamp(rgb.g, 0.0, 1.0) * 255.0));
    uint b8 = uint(round(clamp(rgb.b, 0.0, 1.0) * 255.0));
    gRgba8Target[pxIdx] = bgraSwizzle
        ? (b8 | (g8 << 8u) | (r8 << 16u) | 0xFF000000u)
        : (r8 | (g8 << 8u) | (b8 << 16u) | 0xFF000000u);
}

// `16×16` screen-tile binning pre-pass: records overlapping quads & glyphs per tile.
[shader("compute")]
[numthreads(64, 1, 1)]
void csBinUiTiles(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    GpuUiPassUniforms u = gUniforms[0];
    uint tilesX = (u.width + UI_TILE_PX - 1u) / UI_TILE_PX;
    uint tilesY = (u.height + UI_TILE_PX - 1u) / UI_TILE_PX;
    uint tileIdx = dispatchThreadId.x;
    if (tileIdx >= tilesX * tilesY)
    {
        return;
    }

    uint tx = tileIdx % tilesX;
    uint ty = tileIdx / tilesX;
    float2 tileMin = float2(float(tx * UI_TILE_PX) - 1.5, float(ty * UI_TILE_PX) - 1.5);
    float2 tileMax = float2(float((tx + 1u) * UI_TILE_PX) + 1.5, float((ty + 1u) * UI_TILE_PX) + 1.5);

    uint quadCount = u.quadCount & 0x00FFFFFFu;
    uint baseOff = tileIdx * UI_BIN_STRIDE;
    uint qFound = 0u;
    uint gFound = 0u;
    uint flags = 0u;

    for (uint qi = 0u; qi < quadCount; ++qi)
    {
        GpuUiQuadCmd q = gQuads[qi];
        float4 r = q.rectPx;
        float2 qMin = r.xy;
        float2 qMax = r.xy + r.zw;
        if (q.cornerBorderPad.z >= 0.5 && q.cornerBorderPad.z < 1.5 && abs(q.cornerBorderPad.x) > 1e-4)
        {
            float ca = cos(q.cornerBorderPad.x);
            float sa = sin(q.cornerBorderPad.x);
            float2 center = r.xy + r.zw * 0.5;
            float2 halfExt = 0.5 * float2(abs(ca) * r.z + abs(sa) * r.w, abs(sa) * r.z + abs(ca) * r.w);
            qMin = center - halfExt;
            qMax = center + halfExt;
        }
        if (qMax.x >= tileMin.x && qMin.x <= tileMax.x && qMax.y >= tileMin.y && qMin.y <= tileMax.y)
        {
            if (qFound < UI_MAX_BIN_QUADS)
            {
                gUiTileBins[baseOff + 1u + qFound] = qi;
                qFound += 1u;
            }
            else
            {
                flags |= UI_FLAG_QUAD_OVERFLOW;
                break;
            }
        }
    }

    for (uint gi = 0u; gi < u.glyphCount; ++gi)
    {
        float4 r = gGlyphs[gi].rectPx;
        if (r.x + r.z >= tileMin.x && r.x <= tileMax.x && r.y + r.w >= tileMin.y && r.y <= tileMax.y)
        {
            if (gFound < UI_MAX_BIN_GLYPHS)
            {
                gUiTileBins[baseOff + 1u + UI_MAX_BIN_QUADS + gFound] = gi;
                gFound += 1u;
            }
            else
            {
                flags |= UI_FLAG_GLYPH_OVERFLOW;
                break;
            }
        }
    }

    gUiTileBins[baseOff] = (qFound & 0x3FFFu) | ((gFound & 0x3FFFu) << 15u) | flags;
}

void shadeOneQuad(
    GpuUiQuadCmd q,
    float2 p,
    uint spriteTexW,
    uint spriteTilePx,
    uint hiResTexW,
    inout float3 rgb
)
{
    if (q.cornerBorderPad.z >= 1.5)
    {
        if (p.x < q.rectPx.x - 1.0 || p.y < q.rectPx.y - 1.0 ||
            p.x > q.rectPx.x + q.rectPx.z + 1.0 || p.y > q.rectPx.y + q.rectPx.w + 1.0)
        {
            return;
        }
        float sdLine = sdSegment2D(p, q.fillRgba.xy, q.fillRgba.zw) - max(q.cornerBorderPad.x, 0.5);
        float covLine = clamp(0.5 - sdLine, 0.0, 1.0);
        if (covLine > 0.0)
        {
            rgb = blendOver(rgb, float4(q.borderRgba.rgb, q.borderRgba.a * covLine));
        }
    }
    else if (q.cornerBorderPad.z >= 0.5)
    {
        float rotRad = q.cornerBorderPad.x;
        float2 size = max(q.rectPx.zw, float2(1.0, 1.0));
        float2 localPt;
        float edgeCov = 1.0;
        if (abs(rotRad) > 1e-4)
        {
            float2 halfSz = size * 0.5;
            float2 dp = p - (q.rectPx.xy + halfSz);
            float ca = cos(rotRad);
            float sa = sin(rotRad);
            float2 rotDp = float2(dp.x * ca + dp.y * sa, -dp.x * sa + dp.y * ca);
            float2 distOut = abs(rotDp) - halfSz;
            float maxDist = max(distOut.x, distOut.y);
            if (maxDist > 0.5)
            {
                return;
            }
            edgeCov = clamp(0.5 - maxDist, 0.0, 1.0);
            localPt = rotDp + halfSz;
        }
        else
        {
            if (p.x < q.rectPx.x || p.y < q.rectPx.y ||
                p.x > q.rectPx.x + q.rectPx.z || p.y > q.rectPx.y + q.rectPx.w)
            {
                return;
            }
            localPt = p - q.rectPx.xy;
        }

        float2 localUv = clamp(localPt / size, float2(0.0, 0.0), float2(1.0, 1.0));
        uint spriteFlags = uint(max(0.0, round(q.cornerBorderPad.y)));
        if ((spriteFlags & 8u) != 0u)
        {
            float2 halfRad = max(size * 0.5, float2(0.5, 0.5));
            float2 normP = (localPt - halfRad) / halfRad;
            float rNorm = length(normP);
            float pxRadius = min(halfRad.x, halfRad.y);
            float sdCircle = (rNorm - 1.0) * pxRadius;
            float circleCov = clamp(0.5 - sdCircle, 0.0, 1.0);
            if (circleCov <= 0.0)
            {
                return;
            }
            edgeCov *= circleCov;
        }
        uint uvTurn = (spriteFlags >> 1u) & 3u;
        if (uvTurn == 1u)
        {
            localUv = float2(localUv.y, 1.0 - localUv.x);
        }
        else if (uvTurn == 2u)
        {
            localUv = float2(1.0 - localUv.x, 1.0 - localUv.y);
        }
        else if (uvTurn == 3u)
        {
            localUv = float2(1.0 - localUv.y, localUv.x);
        }

        float2 subUv = lerp(q.borderRgba.xy, q.borderRgba.zw, localUv);
        uint tileIdx = uint(max(0.0, round(q.cornerBorderPad.w)));
        float4 texel;
        if ((spriteFlags & 8u) != 0u && (subUv.x < 0.0 || subUv.x > 1.0 || subUv.y < 0.0 || subUv.y > 1.0))
        {
            texel = float4(0.035, 0.042, 0.045, 1.0) * q.fillRgba;
        }
        else if (tileIdx >= UI_HIRES_TILE_OFFSET && hiResTexW >= UI_HIRES_TILE_PX * 2u)
        {
            float2 hiUv = resolveSpriteAtlasUv(tileIdx - UI_HIRES_TILE_OFFSET, subUv, hiResTexW, UI_HIRES_TILE_PX);
            texel = gUiHiResAtlas.SampleLevel(gLinearSampler, hiUv, 0.0) * q.fillRgba;
        }
        else
        {
            float2 atlasUv = resolveSpriteAtlasUv(tileIdx, subUv, spriteTexW, spriteTilePx);
            texel = gSpriteAtlas.SampleLevel(gLinearSampler, atlasUv, 0.0) * q.fillRgba;
        }
        texel.a *= edgeCov;
        if (texel.a > 0.005)
        {
            if ((spriteFlags & 1u) != 0u)
            {
                rgb = clamp(rgb + texel.rgb * texel.a, 0.0, 1.0);
            }
            else
            {
                rgb = blendOver(rgb, texel);
            }
        }
    }
    else
    {
        if (p.x < q.rectPx.x - 1.0 || p.y < q.rectPx.y - 1.0 ||
            p.x > q.rectPx.x + q.rectPx.z + 1.0 || p.y > q.rectPx.y + q.rectPx.w + 1.0)
        {
            return;
        }
        float sd = sdRoundedRect(p, q.rectPx.xy, q.rectPx.zw, q.cornerBorderPad.x);
        float outerCov = clamp(0.5 - sd, 0.0, 1.0);
        if (outerCov > 0.0)
        {
            float bw = max(q.cornerBorderPad.y, 0.0);
            float innerCov = (bw > 0.0) ? clamp(0.5 - (sd + bw), 0.0, 1.0) : outerCov;
            float borderFactor = clamp(outerCov - innerCov, 0.0, 1.0);
            rgb = blendOver(rgb, float4(q.fillRgba.rgb, q.fillRgba.a * innerCov));
            if (bw > 0.0)
            {
                rgb = blendOver(rgb, float4(q.borderRgba.rgb, q.borderRgba.a * borderFactor));
            }
        }
    }
}

void shadeOneGlyph(GpuMsdfGlyphCmd gl, float2 p, inout float3 rgb)
{
    if (p.x < gl.rectPx.x || p.y < gl.rectPx.y ||
        p.x > gl.rectPx.x + gl.rectPx.z || p.y > gl.rectPx.y + gl.rectPx.w)
    {
        return;
    }
    float2 localUv = (p - gl.rectPx.xy) / max(gl.rectPx.zw, float2(1.0, 1.0));
    float2 atlasUv = lerp(gl.uvRect.xy, gl.uvRect.zw, clamp(localUv, float2(0.0, 0.0), float2(1.0, 1.0)));
    float4 mtsdfSample = gMsdfAtlas.SampleLevel(gLinearSampler, atlasUv, 0.0);
    float msdfSd = sampleMedian3(mtsdfSample.rgb) - 0.5;
    float trueSd = mtsdfSample.a - 0.5;
    float sd = clamp(msdfSd, trueSd - 0.055, trueSd + 0.055);
    float screenPxRange = max(gl.rectPx.w * 0.25, 1.75);
    float cov = clamp(sd * screenPxRange + 0.5, 0.0, 1.0);
    if (cov > 0.01)
    {
        rgb = blendOver(rgb, float4(gl.colorRgba.rgb, gl.colorRgba.a * cov));
    }
}

[shader("compute")]
[numthreads(16, 16, 1)]
void csCompositeUiSpritesAndMsdf(
    uint3 groupId : SV_GroupID,
    uint3 dispatchThreadId : SV_DispatchThreadID
)
{
    GpuUiPassUniforms u = gUniforms[0];
    uint px = dispatchThreadId.x;
    uint py = dispatchThreadId.y;
    if (px >= u.width || py >= u.height)
    {
        return;
    }

    uint tilesX = (u.width + UI_TILE_PX - 1u) / UI_TILE_PX;
    uint tileIdx = groupId.y * tilesX + groupId.x;
    uint baseOff = tileIdx * UI_BIN_STRIDE;
    uint hdr = gUiTileBins[baseOff];
    uint ovW = gOverlayRgba[0];

    // Fast-path: 0 overlapping UI quads/sprites/glyphs and no active RGBA8 overlay -> zero VRAM read/write!
    if (hdr == 0u && ovW == 0u)
    {
        return;
    }

    bool bgraSwizzle = (u.quadCount & 0x80000000u) != 0u;
    uint pxIdx = py * u.width + px;

    uint ovH = 0u;
    uint dstX = 0u;
    uint dstY = 0u;
    uint dstW = 0u;
    uint dstH = 0u;
    uint ovFlags = 0u;
    bool inOverlayDst = false;
    bool inOverlayLetterbox = false;
    uint ovPacked = 0u;

    if (ovW > 0u)
    {
        ovH = gOverlayRgba[1];
        dstX = gOverlayRgba[2];
        dstY = gOverlayRgba[3];
        dstW = gOverlayRgba[4];
        dstH = gOverlayRgba[5];
        ovFlags = gOverlayRgba[6];
        if (px >= dstX && py >= dstY && px < dstX + dstW && py < dstY + dstH && dstW > 0u && dstH > 0u && ovH > 0u)
        {
            uint ox = min(((px - dstX) * ovW) / dstW, ovW - 1u);
            uint oy = min(((py - dstY) * ovH) / dstH, ovH - 1u);
            ovPacked = gOverlayRgba[8u + oy * ovW + ox];
            inOverlayDst = ((ovPacked >> 24u) & 0xFFu) > 0u;
        }
        else if ((ovFlags & 1u) != 0u)
        {
            inOverlayLetterbox = true;
        }
        if (hdr == 0u && !inOverlayDst && !inOverlayLetterbox)
        {
            return;
        }
    }

    if (hdr == 0u && inOverlayLetterbox)
    {
        gRgba8Target[pxIdx] = 0xFF000000u;
        return;
    }

    uint packedIn = gRgba8Target[pxIdx];
    float c0 = float(packedIn & 0xFFu) / 255.0;
    float c1 = float((packedIn >> 8u) & 0xFFu) / 255.0;
    float c2 = float((packedIn >> 16u) & 0xFFu) / 255.0;
    float3 rgb = bgraSwizzle ? float3(c2, c1, c0) : float3(c0, c1, c2);

    if (hdr != 0u)
    {
        uint tilePxDiv16 = (u.quadCount >> 24u) & 0x7Fu;
        uint spriteTilePx = (tilePxDiv16 > 0u) ? (tilePxDiv16 * 16u) : 256u;
        uint totalQuads = u.quadCount & 0x00FFFFFFu;

        uint spriteTexW = 64u;
        uint spriteTexH = 64u;
        gSpriteAtlas.GetDimensions(spriteTexW, spriteTexH);
        uint hiResTexW = 64u;
        uint hiResTexH = 64u;
        gUiHiResAtlas.GetDimensions(hiResTexW, hiResTexH);
        float2 p = float2(float(px) + 0.5, float(py) + 0.5);

        if ((hdr & UI_FLAG_QUAD_OVERFLOW) != 0u)
        {
            for (uint qi = 0u; qi < totalQuads; ++qi)
            {
                shadeOneQuad(gQuads[qi], p, spriteTexW, spriteTilePx, hiResTexW, rgb);
            }
        }
        else
        {
            uint qCount = hdr & 0x3FFFu;
            for (uint slot = 0u; slot < qCount; ++slot)
            {
                uint qi = gUiTileBins[baseOff + 1u + slot];
                shadeOneQuad(gQuads[qi], p, spriteTexW, spriteTilePx, hiResTexW, rgb);
            }
        }

        if ((hdr & UI_FLAG_GLYPH_OVERFLOW) != 0u)
        {
            for (uint gi = 0u; gi < u.glyphCount; ++gi)
            {
                shadeOneGlyph(gGlyphs[gi], p, rgb);
            }
        }
        else
        {
            uint gCount = (hdr >> 15u) & 0x3FFFu;
            for (uint slot = 0u; slot < gCount; ++slot)
            {
                uint gi = gUiTileBins[baseOff + 1u + UI_MAX_BIN_QUADS + slot];
                shadeOneGlyph(gGlyphs[gi], p, rgb);
            }
        }
    }

    if (inOverlayLetterbox)
    {
        rgb = float3(0.0, 0.0, 0.0);
    }
    else if (inOverlayDst)
    {
        float4 ovCol = float4(
            float(ovPacked & 0xFFu) / 255.0,
            float((ovPacked >> 8u) & 0xFFu) / 255.0,
            float((ovPacked >> 16u) & 0xFFu) / 255.0,
            float((ovPacked >> 24u) & 0xFFu) / 255.0
        );
        rgb = blendOver(rgb, ovCol);
    }

    uint r8 = uint(round(clamp(rgb.r, 0.0, 1.0) * 255.0));
    uint g8 = uint(round(clamp(rgb.g, 0.0, 1.0) * 255.0));
    uint b8 = uint(round(clamp(rgb.b, 0.0, 1.0) * 255.0));
    gRgba8Target[pxIdx] = bgraSwizzle
        ? (b8 | (g8 << 8u) | (r8 << 16u) | 0xFF000000u)
        : (r8 | (g8 << 8u) | (b8 << 16u) | 0xFF000000u);
}
