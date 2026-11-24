// Monorok Engine v5.0 — GPU Compute UI Quad, Textured 2D Sprite / Tilemap & 3-Channel MSDF Compositor
// (SPEC.md UI-001, REN-L01, TXT-002)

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

float sdRoundedRect(float2 p, float2 rectPos, float2 rectSize, float radius)
{
    float2 halfSize = max(rectSize * 0.5, float2(0.5, 0.5));
    float r = min(radius, min(halfSize.x, halfSize.y));
    float2 center = rectPos + halfSize;
    float2 q = abs(p - center) - (halfSize - float2(r, r));
    return length(max(q, float2(0.0, 0.0))) + min(max(q.x, q.y), 0.0) - r;
}

float sampleMedian3(float3 m)
{
    return max(min(m.r, m.g), min(max(m.r, m.g), m.b));
}

float3 blendOver(float3 dstRgb, float4 srcRgba)
{
    float a = clamp(srcRgba.a, 0.0, 1.0);
    return dstRgb * (1.0 - a) + srcRgba.rgb * a;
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

    uint quadCount = u.quadCount & 0x00FFFFFFu;
    uint px = pxIdx % u.width;
    uint py = pxIdx / u.width;
    float2 p = float2(float(px) + 0.5, float(py) + 0.5);

    uint packedIn = gRgba8Target[pxIdx];
    float3 rgb = float3(
        float(packedIn & 0xFFu) / 255.0,
        float((packedIn >> 8u) & 0xFFu) / 255.0,
        float((packedIn >> 16u) & 0xFFu) / 255.0);

    for (uint qi = 0u; qi < quadCount; ++qi)
    {
        GpuUiQuadCmd q = gQuads[qi];
        if (p.x < q.rectPx.x - 1.0 || p.y < q.rectPx.y - 1.0 ||
            p.x > q.rectPx.x + q.rectPx.z + 1.0 || p.y > q.rectPx.y + q.rectPx.w + 1.0)
        {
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
        float3 msdfSample = gMsdfAtlas.SampleLevel(gLinearSampler, atlasUv, 0.0).rgb;
        float sd = sampleMedian3(msdfSample) - 0.5;
        float screenPxRange = max(min(gl.rectPx.z, gl.rectPx.w) * 0.35, 2.0);
        float cov = clamp(sd * screenPxRange + 0.5, 0.0, 1.0);
        if (cov > 0.01)
        {
            rgb = blendOver(rgb, float4(gl.colorRgba.rgb, gl.colorRgba.a * cov));
        }
    }

    uint r8 = uint(round(clamp(rgb.r, 0.0, 1.0) * 255.0));
    uint g8 = uint(round(clamp(rgb.g, 0.0, 1.0) * 255.0));
    uint b8 = uint(round(clamp(rgb.b, 0.0, 1.0) * 255.0));
    gRgba8Target[pxIdx] = r8 | (g8 << 8u) | (b8 << 16u) | 0xFF000000u;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csCompositeUiSpritesAndMsdf(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    GpuUiPassUniforms u = gUniforms[0];
    uint pxIdx = dispatchThreadId.x;
    uint totalPixels = u.width * u.height;
    if (pxIdx >= totalPixels)
    {
        return;
    }

    bool bgraSwizzle = (u.quadCount & 0x80000000u) != 0u;
    uint tilePxDiv16 = (u.quadCount >> 24u) & 0x7Fu;
    uint spriteTilePx = (tilePxDiv16 > 0u) ? (tilePxDiv16 * 16u) : 256u;
    uint quadCount = u.quadCount & 0x00FFFFFFu;

    uint spriteTexW = 64u;
    uint spriteTexH = 64u;
    gSpriteAtlas.GetDimensions(spriteTexW, spriteTexH);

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

        if (q.cornerBorderPad.z >= 0.5)
        {
            // Textured 2D Sprite / Tilemap quad (`SpriteBatcher` & `TilemapLayer`).
            if (p.x >= q.rectPx.x && p.y >= q.rectPx.y &&
                p.x <= q.rectPx.x + q.rectPx.z && p.y <= q.rectPx.y + q.rectPx.w)
            {
                float2 localUv = (p - q.rectPx.xy) / max(q.rectPx.zw, float2(1.0, 1.0));
                float2 subUv = lerp(q.borderRgba.xy, q.borderRgba.zw, clamp(localUv, float2(0.0, 0.0), float2(1.0, 1.0)));
                float2 sampleUv = (q.cornerBorderPad.w >= 0.0)
                    ? resolveSpriteAtlasUv(uint(q.cornerBorderPad.w + 0.5), subUv, spriteTexW, spriteTilePx)
                    : subUv;
                float4 texel = gSpriteAtlas.SampleLevel(gLinearSampler, sampleUv, 0.0) * q.fillRgba;
                if (texel.a > 0.005)
                {
                    rgb = blendOver(rgb, texel);
                }
            }
        }
        else
        {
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
        float3 msdfSample = gMsdfAtlas.SampleLevel(gLinearSampler, atlasUv, 0.0).rgb;
        float sd = sampleMedian3(msdfSample) - 0.5;
        float screenPxRange = max(min(gl.rectPx.z, gl.rectPx.w) * 0.35, 2.0);
        float cov = clamp(sd * screenPxRange + 0.5, 0.0, 1.0);
        if (cov > 0.01)
        {
            rgb = blendOver(rgb, float4(gl.colorRgba.rgb, gl.colorRgba.a * cov));
        }
    }

    uint r8 = uint(round(clamp(rgb.r, 0.0, 1.0) * 255.0));
    uint g8 = uint(round(clamp(rgb.g, 0.0, 1.0) * 255.0));
    uint b8 = uint(round(clamp(rgb.b, 0.0, 1.0) * 255.0));
    if (bgraSwizzle)
    {
        gRgba8Target[pxIdx] = b8 | (g8 << 8u) | (r8 << 16u) | 0xFF000000u;
    }
    else
    {
        gRgba8Target[pxIdx] = r8 | (g8 << 8u) | (b8 << 16u) | 0xFF000000u;
    }
}
