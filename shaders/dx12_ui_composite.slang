// Monorok Engine v10.0 — DirectX 12 Ultimate SM 6.6 DXIL Shared-Memory Tiled UI Quad, Line,
// Overlay & 3-Channel MSDF Vector Text Compositor (`SPEC.md GPU-002, UI-001, TXT-002`).
//
// Shares the exact 8-parameter root-descriptor layout (`b0`, `t0..t5`, `u0`) of `Dx12AaaaPipeline`
// and performs cooperative `16x16` LDS bitmask culling (`sHitMask[8]`) with exact Painter's order
// and zero global tile-binning passes!

struct GpuDx12UiUniforms
{
    uint4 dimsAndCounts; // x = width, y = height, z = quadCount, w = glyphCount
    uint4 atlasAndOvSrc; // x = msdfW, y = msdfH, z = ovW, w = ovH
    uint4 ovDstRect;     // x = dstX, y = dstY, z = dstW, w = dstH
    uint4 ovFlagsPad;    // x = ovFlags (bit 0 = active, bit 1 = letterbox), yzw = 0
};

struct GpuUiQuadCmd
{
    float4 rectPx;
    float4 fillRgba;
    float4 borderRgba;
    float4 cornerBorderPad;
};

struct GpuMsdfGlyphCmd
{
    float4 rectPx;
    float4 uvRect;
    float4 colorRgba;
};

ConstantBuffer<GpuDx12UiUniforms> gUiUni : register(b0);
StructuredBuffer<GpuUiQuadCmd> gQuads : register(t1);
StructuredBuffer<GpuMsdfGlyphCmd> gGlyphs : register(t2);
StructuredBuffer<uint> gMsdfTexels : register(t3);
StructuredBuffer<uint> gOverlayTexels : register(t4);
RWStructuredBuffer<uint> gFinalRgba : register(u0);

groupshared uint sAnyHit;
groupshared uint sHitMask[8];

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
    float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-4), 0.0, 1.0);
    return length(pa - ba * h);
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

float3 sampleMsdfBilinear(float2 uv, uint w, uint h)
{
    if (w == 0u || h == 0u)
    {
        return float3(0.0, 0.0, 0.0);
    }
    float fx = clamp(uv.x, 0.0, 1.0) * float(w) - 0.5;
    float fy = clamp(uv.y, 0.0, 1.0) * float(h) - 0.5;
    uint x0 = uint(clamp(floor(fx), 0.0, float(w - 1u)));
    uint y0 = uint(clamp(floor(fy), 0.0, float(h - 1u)));
    uint x1 = min(x0 + 1u, w - 1u);
    uint y1 = min(y0 + 1u, h - 1u);
    float tx = clamp(fx - floor(fx), 0.0, 1.0);
    float ty = clamp(fy - floor(fy), 0.0, 1.0);

    uint p00 = gMsdfTexels[y0 * w + x0];
    uint p10 = gMsdfTexels[y0 * w + x1];
    uint p01 = gMsdfTexels[y1 * w + x0];
    uint p11 = gMsdfTexels[y1 * w + x1];

    float3 c00 = float3(float(p00 & 255u), float((p00 >> 8u) & 255u), float((p00 >> 16u) & 255u)) * (1.0 / 255.0);
    float3 c10 = float3(float(p10 & 255u), float((p10 >> 8u) & 255u), float((p10 >> 16u) & 255u)) * (1.0 / 255.0);
    float3 c01 = float3(float(p01 & 255u), float((p01 >> 8u) & 255u), float((p01 >> 16u) & 255u)) * (1.0 / 255.0);
    float3 c11 = float3(float(p11 & 255u), float((p11 >> 8u) & 255u), float((p11 >> 16u) & 255u)) * (1.0 / 255.0);
    return lerp(lerp(c00, c10, tx), lerp(c01, c11, tx), ty);
}

bool rectOverlapsTile(float4 r, float2 tileMin, float2 tileMax)
{
    return (r.x + r.z >= tileMin.x) && (r.x <= tileMax.x) && (r.y + r.w >= tileMin.y) && (r.y <= tileMax.y);
}

void shadeDx12Quad(GpuUiQuadCmd q, float2 p, inout float3 rgb)
{
    if (p.x < q.rectPx.x - 1.0 || p.y < q.rectPx.y - 1.0 ||
        p.x > q.rectPx.x + q.rectPx.z + 1.0 || p.y > q.rectPx.y + q.rectPx.w + 1.0)
    {
        return;
    }
    if (q.cornerBorderPad.z >= 1.5)
    {
        float sdLine = sdSegment2D(p, q.fillRgba.xy, q.fillRgba.zw) - max(q.cornerBorderPad.x, 0.5);
        float covLine = clamp(0.5 - sdLine, 0.0, 1.0);
        if (covLine > 0.0)
        {
            rgb = blendOver(rgb, float4(q.borderRgba.rgb, q.borderRgba.a * covLine));
        }
    }
    else
    {
        float sd = sdRoundedRect(p, q.rectPx.xy, q.rectPx.zw, q.cornerBorderPad.x);
        float outerCov = clamp(0.5 - sd, 0.0, 1.0);
        if (outerCov > 0.0)
        {
            float bw = (q.cornerBorderPad.z < 0.5) ? max(q.cornerBorderPad.y, 0.0) : 0.0;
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

void shadeDx12Glyph(GpuMsdfGlyphCmd gl, float2 p, uint msdfW, uint msdfH, inout float3 rgb)
{
    if (p.x < gl.rectPx.x || p.y < gl.rectPx.y ||
        p.x > gl.rectPx.x + gl.rectPx.z || p.y > gl.rectPx.y + gl.rectPx.w)
    {
        return;
    }
    float2 localUv = (p - gl.rectPx.xy) / max(gl.rectPx.zw, float2(1.0, 1.0));
    float2 atlasUv = lerp(gl.uvRect.xy, gl.uvRect.zw, clamp(localUv, float2(0.0, 0.0), float2(1.0, 1.0)));
    float3 msdfSample = sampleMsdfBilinear(atlasUv, msdfW, msdfH);
    float sd = sampleMedian3(msdfSample) - 0.5;
    float screenPxRange = max(min(gl.rectPx.z, gl.rectPx.w) * 0.35, 2.0);
    float cov = clamp(sd * screenPxRange + 0.5, 0.0, 1.0);
    if (cov > 0.01)
    {
        rgb = blendOver(rgb, float4(gl.colorRgba.rgb, gl.colorRgba.a * cov));
    }
}

[shader("compute")]
[numthreads(16, 16, 1)]
void csDx12CompositeUiAndMsdf(
    uint3 groupId : SV_GroupID,
    uint3 dtid : SV_DispatchThreadID,
    uint groupIndex : SV_GroupIndex)
{
    uint width = gUiUni.dimsAndCounts.x;
    uint height = gUiUni.dimsAndCounts.y;
    uint quadCount = gUiUni.dimsAndCounts.z;
    uint glyphCount = gUiUni.dimsAndCounts.w;
    uint msdfW = gUiUni.atlasAndOvSrc.x;
    uint msdfH = gUiUni.atlasAndOvSrc.y;
    uint ovW = gUiUni.atlasAndOvSrc.z;
    uint ovH = gUiUni.atlasAndOvSrc.w;
    uint ovFlags = gUiUni.ovFlagsPad.x;
    bool ovActive = (ovFlags & 1u) != 0u && ovW > 0u && ovH > 0u;

    float2 tileMin = float2(float(groupId.x * 16u) - 1.5, float(groupId.y * 16u) - 1.5);
    float2 tileMax = float2(float(groupId.x * 16u + 16u) + 1.5, float(groupId.y * 16u + 16u) + 1.5);

    if (groupIndex == 0u)
    {
        sAnyHit = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    for (uint qi = groupIndex; qi < quadCount; qi += 256u)
    {
        if (rectOverlapsTile(gQuads[qi].rectPx, tileMin, tileMax))
        {
            InterlockedOr(sAnyHit, 1u);
        }
    }
    for (uint gi = groupIndex; gi < glyphCount; gi += 256u)
    {
        if (rectOverlapsTile(gGlyphs[gi].rectPx, tileMin, tileMax))
        {
            InterlockedOr(sAnyHit, 2u);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    uint hitFlags = sAnyHit;
    if (hitFlags == 0u && !ovActive)
    {
        return;
    }

    bool activePx = (dtid.x < width) && (dtid.y < height);
    uint pxIdx = dtid.y * width + dtid.x;
    float2 p = float2(float(dtid.x) + 0.5, float(dtid.y) + 0.5);
    float3 rgb = float3(0.0, 0.0, 0.0);

    if (activePx)
    {
        uint packedIn = gFinalRgba[pxIdx];
        rgb = float3(
            float(packedIn & 255u) / 255.0,
            float((packedIn >> 8u) & 255u) / 255.0,
            float((packedIn >> 16u) & 255u) / 255.0);

        if (ovActive)
        {
            uint dstX = gUiUni.ovDstRect.x;
            uint dstY = gUiUni.ovDstRect.y;
            uint dstW = gUiUni.ovDstRect.z;
            uint dstH = gUiUni.ovDstRect.w;
            if (dtid.x >= dstX && dtid.y >= dstY && dtid.x < dstX + dstW && dtid.y < dstY + dstH && dstW > 0u && dstH > 0u)
            {
                uint ox = min(((dtid.x - dstX) * ovW) / dstW, ovW - 1u);
                uint oy = min(((dtid.y - dstY) * ovH) / dstH, ovH - 1u);
                uint ovPacked = gOverlayTexels[oy * ovW + ox];
                float ovA = float((ovPacked >> 24u) & 255u) / 255.0;
                if (ovA > 0.0)
                {
                    float3 ovRgb = float3(
                        float(ovPacked & 255u) / 255.0,
                        float((ovPacked >> 8u) & 255u) / 255.0,
                        float((ovPacked >> 16u) & 255u) / 255.0);
                    rgb = blendOver(rgb, float4(ovRgb, ovA));
                }
            }
            else if ((ovFlags & 2u) != 0u)
            {
                rgb = float3(0.0, 0.0, 0.0);
            }
        }
    }

    if ((hitFlags & 1u) != 0u)
    {
        [loop]
        for (uint base = 0u; base < quadCount; base += 256u)
        {
            if (groupIndex < 8u)
            {
                sHitMask[groupIndex] = 0u;
            }
            GroupMemoryBarrierWithGroupSync();
            uint qi = base + groupIndex;
            if (qi < quadCount && rectOverlapsTile(gQuads[qi].rectPx, tileMin, tileMax))
            {
                InterlockedOr(sHitMask[groupIndex >> 5u], 1u << (groupIndex & 31u));
            }
            GroupMemoryBarrierWithGroupSync();
            if (activePx)
            {
                [loop]
                for (uint w = 0u; w < 8u; ++w)
                {
                    uint mask = sHitMask[w];
                    [loop]
                    while (mask != 0u)
                    {
                        uint bit = firstbitlow(mask);
                        mask &= (mask - 1u);
                        shadeDx12Quad(gQuads[base + (w << 5u) + bit], p, rgb);
                    }
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }

    if ((hitFlags & 2u) != 0u)
    {
        [loop]
        for (uint base = 0u; base < glyphCount; base += 256u)
        {
            if (groupIndex < 8u)
            {
                sHitMask[groupIndex] = 0u;
            }
            GroupMemoryBarrierWithGroupSync();
            uint gi = base + groupIndex;
            if (gi < glyphCount && rectOverlapsTile(gGlyphs[gi].rectPx, tileMin, tileMax))
            {
                InterlockedOr(sHitMask[groupIndex >> 5u], 1u << (groupIndex & 31u));
            }
            GroupMemoryBarrierWithGroupSync();
            if (activePx)
            {
                [loop]
                for (uint w = 0u; w < 8u; ++w)
                {
                    uint mask = sHitMask[w];
                    [loop]
                    while (mask != 0u)
                    {
                        uint bit = firstbitlow(mask);
                        mask &= (mask - 1u);
                        shadeDx12Glyph(gGlyphs[base + (w << 5u) + bit], p, msdfW, msdfH, rgb);
                    }
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }

    if (activePx)
    {
        uint r8 = uint(clamp(rgb.r * 255.0 + 0.5, 0.0, 255.0));
        uint g8 = uint(clamp(rgb.g * 255.0 + 0.5, 0.0, 255.0));
        uint b8 = uint(clamp(rgb.b * 255.0 + 0.5, 0.0, 255.0));
        gFinalRgba[pxIdx] = r8 | (g8 << 8u) | (b8 << 16u) | 0xFF000000u;
    }
}
