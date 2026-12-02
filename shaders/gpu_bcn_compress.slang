// Monorok Engine v14.0 — Real-Time GPU Compute Block Texture Compressor (`BC1`, `BC7` Mode 6, `BC6H` UF16)
// (`SPEC.md AST-003, GPU-011`)
//
// Compresses arbitrary `RGBA8` or linear HDR `RGBA32F` 2D surfaces into hardware-decodable `4x4`
// compressed blocks in `< 0.5 ms` at `4096x4096` (`1` thread per `4x4` block = `64` blocks/workgroup):
//   - `csCompressRgba8ToBc1`       : Bounding-box inset `RGB565` endpoints + `16 x 2`-bit indices (`8` B/block).
//   - `csCompressRgba8ToBc7Mode6`  : Exact Khronos/D3D12 `BC7` Mode 6 (`7`-bit `RGBA` + `2` P-bits + `3`-bit
//                                    anchor index 0 + `15 x 4`-bit perceptual indices = `16` B/block).
//   - `csCompressRgba16fToBc6hUf16`: Exact Khronos/D3D12 `BC6H_UF16` Mode `0x03` (`10`-bit unsigned float
//                                    `RGB` endpoints + `3`-bit anchor + `15 x 4`-bit HDR indices = `16` B/block).

struct BcnCompressUniforms
{
    uint4 dimsAndBlocks; // x = width, y = height, z = blocksX, w = blocksY
    float4 params;       // x = hdrExposureScale, yzw = reserved
};

[[vk::binding(0, 0)]]
StructuredBuffer<BcnCompressUniforms> gUniforms;

[[vk::binding(1, 0)]]
StructuredBuffer<uint> gSrcRgba8;

[[vk::binding(2, 0)]]
StructuredBuffer<float4> gSrcHdrRgba;

[[vk::binding(3, 0)]]
RWStructuredBuffer<uint2> gOutBc1;

[[vk::binding(4, 0)]]
RWStructuredBuffer<uint4> gOutBc128;

float4 fetchClampedRgba8(uint px, uint py, uint width, uint height)
{
    uint cx = min(px, max(width, 1u) - 1u);
    uint cy = min(py, max(height, 1u) - 1u);
    uint packed = gSrcRgba8[cy * width + cx];
    return float4(
        float(packed & 0xFFu),
        float((packed >> 8u) & 0xFFu),
        float((packed >> 16u) & 0xFFu),
        float((packed >> 24u) & 0xFFu)
    );
}

float3 fetchClampedHdrRgb(uint px, uint py, uint width, uint height, float scale)
{
    uint cx = min(px, max(width, 1u) - 1u);
    uint cy = min(py, max(height, 1u) - 1u);
    float3 c = gSrcHdrRgba[cy * width + cx].xyz * scale;
    return clamp(c, float3(0.0, 0.0, 0.0), float3(65504.0, 65504.0, 65504.0));
}

uint packRgb565(float3 rgb255)
{
    uint r5 = uint(clamp(round(rgb255.x * (31.0 / 255.0)), 0.0, 31.0));
    uint g6 = uint(clamp(round(rgb255.y * (63.0 / 255.0)), 0.0, 63.0));
    uint b5 = uint(clamp(round(rgb255.z * (31.0 / 255.0)), 0.0, 31.0));
    return (r5 << 11u) | (g6 << 5u) | b5;
}

float3 unpackRgb565To255(uint c565)
{
    uint r5 = (c565 >> 11u) & 31u;
    uint g6 = (c565 >> 5u) & 63u;
    uint b5 = c565 & 31u;
    return float3(
        float((r5 << 3u) | (r5 >> 2u)),
        float((g6 << 2u) | (g6 >> 4u)),
        float((b5 << 3u) | (b5 >> 2u))
    );
}

void writeBits128(inout uint4 words, uint bitPos, uint bitCount, uint val)
{
    uint mask = (bitCount >= 32u) ? 0xFFFFFFFFu : ((1u << bitCount) - 1u);
    uint clean = val & mask;
    uint wordIdx = bitPos >> 5u;
    uint shift = bitPos & 31u;
    if (wordIdx == 0u)
    {
        words.x |= (clean << shift);
        if (shift + bitCount > 32u)
        {
            words.y |= (clean >> (32u - shift));
        }
    }
    else if (wordIdx == 1u)
    {
        words.y |= (clean << shift);
        if (shift + bitCount > 32u)
        {
            words.z |= (clean >> (32u - shift));
        }
    }
    else if (wordIdx == 2u)
    {
        words.z |= (clean << shift);
        if (shift + bitCount > 32u)
        {
            words.w |= (clean >> (32u - shift));
        }
    }
    else if (wordIdx == 3u)
    {
        words.w |= (clean << shift);
    }
}

uint f32ToUf16Bits(float v)
{
    if (v <= 0.0)
    {
        return 0u;
    }
    if (v >= 65504.0)
    {
        return 0x7BFFu;
    }
    uint f = asuint(v);
    int exp32 = int((f >> 23u) & 0xFFu) - 127;
    uint mant32 = f & 0x007FFFFFu;
    int exp16 = exp32 + 15;
    if (exp16 <= 0)
    {
        int shift = 14 - exp16;
        if (shift >= 24)
        {
            return 0u;
        }
        return (0x00800000u | mant32) >> uint(shift);
    }
    if (exp16 >= 31)
    {
        return 0x7BFFu;
    }
    return (uint(exp16) << 10u) | (mant32 >> 13u);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csCompressRgba8ToBc1(uint3 tid : SV_DispatchThreadID)
{
    BcnCompressUniforms u = gUniforms[0];
    uint bx = tid.x;
    uint by = tid.y;
    if (bx >= u.dimsAndBlocks.z || by >= u.dimsAndBlocks.w)
    {
        return;
    }

    float3 texels[16];
    float3 cMin = float3(255.0, 255.0, 255.0);
    float3 cMax = float3(0.0, 0.0, 0.0);
    for (uint ty = 0u; ty < 4u; ++ty)
    {
        for (uint tx = 0u; tx < 4u; ++tx)
        {
            float3 rgb = fetchClampedRgba8(bx * 4u + tx, by * 4u + ty, u.dimsAndBlocks.x, u.dimsAndBlocks.y).xyz;
            texels[ty * 4u + tx] = rgb;
            cMin = min(cMin, rgb);
            cMax = max(cMax, rgb);
        }
    }

    float3 inset = (cMax - cMin) * (1.0 / 16.0);
    cMin = clamp(cMin + inset, float3(0.0, 0.0, 0.0), float3(255.0, 255.0, 255.0));
    cMax = clamp(cMax - inset, float3(0.0, 0.0, 0.0), float3(255.0, 255.0, 255.0));

    uint e0 = packRgb565(cMax);
    uint e1 = packRgb565(cMin);
    if (e0 < e1)
    {
        uint tmp = e0;
        e0 = e1;
        e1 = tmp;
    }

    uint indices = 0u;
    if (e0 == e1)
    {
        gOutBc1[by * u.dimsAndBlocks.z + bx] = uint2(e0 | (e1 << 16u), 0u);
        return;
    }

    float3 p0 = unpackRgb565To255(e0);
    float3 p1 = unpackRgb565To255(e1);
    float3 p2 = (2.0 * p0 + p1) * (1.0 / 3.0);
    float3 p3 = (p0 + 2.0 * p1) * (1.0 / 3.0);

    for (uint i = 0u; i < 16u; ++i)
    {
        float3 c = texels[i];
        float3 d0 = c - p0;
        float3 d1 = c - p1;
        float3 d2 = c - p2;
        float3 d3 = c - p3;
        float eDist0 = dot(d0, d0);
        float eDist1 = dot(d1, d1);
        float eDist2 = dot(d2, d2);
        float eDist3 = dot(d3, d3);
        uint best = 0u;
        float bestErr = eDist0;
        if (eDist1 < bestErr) { bestErr = eDist1; best = 1u; }
        if (eDist2 < bestErr) { bestErr = eDist2; best = 2u; }
        if (eDist3 < bestErr) { best = 3u; }
        indices |= (best << (i * 2u));
    }

    gOutBc1[by * u.dimsAndBlocks.z + bx] = uint2(e0 | (e1 << 16u), indices);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csCompressRgba8ToBc7Mode6(uint3 tid : SV_DispatchThreadID)
{
    BcnCompressUniforms u = gUniforms[0];
    uint bx = tid.x;
    uint by = tid.y;
    if (bx >= u.dimsAndBlocks.z || by >= u.dimsAndBlocks.w)
    {
        return;
    }

    float4 texels[16];
    float4 cMin = float4(255.0, 255.0, 255.0, 255.0);
    float4 cMax = float4(0.0, 0.0, 0.0, 0.0);
    for (uint ty = 0u; ty < 4u; ++ty)
    {
        for (uint tx = 0u; tx < 4u; ++tx)
        {
            float4 rgba = fetchClampedRgba8(bx * 4u + tx, by * 4u + ty, u.dimsAndBlocks.x, u.dimsAndBlocks.y);
            texels[ty * 4u + tx] = rgba;
            cMin = min(cMin, rgba);
            cMax = max(cMax, rgba);
        }
    }

    uint4 q0 = uint4(clamp(round(cMin), float4(0.0, 0.0, 0.0, 0.0), float4(255.0, 255.0, 255.0, 255.0)));
    uint4 q1 = uint4(clamp(round(cMax), float4(0.0, 0.0, 0.0, 0.0), float4(255.0, 255.0, 255.0, 255.0)));
    uint p0 = ((q0.x & 1u) + (q0.y & 1u) + (q0.z & 1u) + (q0.w & 1u)) >= 2u ? 1u : 0u;
    uint p1 = ((q1.x & 1u) + (q1.y & 1u) + (q1.z & 1u) + (q1.w & 1u)) >= 2u ? 1u : 0u;
    uint4 e0_7 = q0 >> 1u;
    uint4 e1_7 = q1 >> 1u;
    float4 ep0 = float4((e0_7 << 1u) | uint4(p0, p0, p0, p0));
    float4 ep1 = float4((e1_7 << 1u) | uint4(p1, p1, p1, p1));

    float4 axis = ep1 - ep0;
    float axisLenSq = dot(axis, axis);
    uint idx[16];
    for (uint i = 0u; i < 16u; ++i)
    {
        float t = (axisLenSq > 1e-4) ? clamp(dot(texels[i] - ep0, axis) / axisLenSq, 0.0, 1.0) : 0.0;
        idx[i] = uint(clamp(round(t * 15.0), 0.0, 15.0));
    }

    // BC7 Mode 6 anchor texel 0 MSB must be 0 (`idx[0] < 8`). Swap endpoints & invert indices if >= 8.
    if (idx[0] >= 8u)
    {
        uint4 tmpE = e0_7;
        e0_7 = e1_7;
        e1_7 = tmpE;
        uint tmpP = p0;
        p0 = p1;
        p1 = tmpP;
        for (uint i = 0u; i < 16u; ++i)
        {
            idx[i] = 15u - idx[i];
        }
    }

    uint4 block = uint4(0u, 0u, 0u, 0u);
    writeBits128(block, 0u, 7u, 0x40u); // Mode 6 (`1 << 6`)
    writeBits128(block, 7u, 7u, e0_7.x);
    writeBits128(block, 14u, 7u, e1_7.x);
    writeBits128(block, 21u, 7u, e0_7.y);
    writeBits128(block, 28u, 7u, e1_7.y);
    writeBits128(block, 35u, 7u, e0_7.z);
    writeBits128(block, 42u, 7u, e1_7.z);
    writeBits128(block, 49u, 7u, e0_7.w);
    writeBits128(block, 56u, 7u, e1_7.w);
    writeBits128(block, 63u, 1u, p0);
    writeBits128(block, 64u, 1u, p1);
    writeBits128(block, 65u, 3u, idx[0] & 7u);
    for (uint k = 1u; k < 16u; ++k)
    {
        writeBits128(block, 68u + (k - 1u) * 4u, 4u, idx[k]);
    }

    gOutBc128[by * u.dimsAndBlocks.z + bx] = block;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csCompressRgba16fToBc6hUf16(uint3 tid : SV_DispatchThreadID)
{
    BcnCompressUniforms u = gUniforms[0];
    uint bx = tid.x;
    uint by = tid.y;
    if (bx >= u.dimsAndBlocks.z || by >= u.dimsAndBlocks.w)
    {
        return;
    }

    float scale = max(u.params.x, 1e-4);
    float3 hMin = float3(65504.0, 65504.0, 65504.0);
    float3 hMax = float3(0.0, 0.0, 0.0);
    uint3 ufTexels[16];

    for (uint ty = 0u; ty < 4u; ++ty)
    {
        for (uint tx = 0u; tx < 4u; ++tx)
        {
            float3 hdr = fetchClampedHdrRgb(bx * 4u + tx, by * 4u + ty, u.dimsAndBlocks.x, u.dimsAndBlocks.y, scale);
            hMin = min(hMin, hdr);
            hMax = max(hMax, hdr);
            ufTexels[ty * 4u + tx] = uint3(
                f32ToUf16Bits(hdr.x),
                f32ToUf16Bits(hdr.y),
                f32ToUf16Bits(hdr.z)
            );
        }
    }

    // BC6H Mode `0x03` (`10`-bit UF16 un-transformed endpoints, `UF16` top 10 bits of `[0..0x7BFF]`).
    uint3 e0_10 = uint3(
        min(f32ToUf16Bits(hMin.x) >> 5u, 1023u),
        min(f32ToUf16Bits(hMin.y) >> 5u, 1023u),
        min(f32ToUf16Bits(hMin.z) >> 5u, 1023u)
    );
    uint3 e1_10 = uint3(
        min((f32ToUf16Bits(hMax.x) + 16u) >> 5u, 1023u),
        min((f32ToUf16Bits(hMax.y) + 16u) >> 5u, 1023u),
        min((f32ToUf16Bits(hMax.z) + 16u) >> 5u, 1023u)
    );

    float3 ep0 = float3(e0_10 << 5u);
    float3 ep1 = float3(e1_10 << 5u);
    float3 axis = ep1 - ep0;
    float axisLenSq = dot(axis, axis);
    uint idx[16];
    for (uint i = 0u; i < 16u; ++i)
    {
        float3 tv = float3(ufTexels[i]);
        float t = (axisLenSq > 1e-3) ? clamp(dot(tv - ep0, axis) / axisLenSq, 0.0, 1.0) : 0.0;
        idx[i] = uint(clamp(round(t * 15.0), 0.0, 15.0));
    }

    if (idx[0] >= 8u)
    {
        uint3 tmp = e0_10;
        e0_10 = e1_10;
        e1_10 = tmp;
        for (uint i = 0u; i < 16u; ++i)
        {
            idx[i] = 15u - idx[i];
        }
    }

    uint4 block = uint4(0u, 0u, 0u, 0u);
    writeBits128(block, 0u, 5u, 0x03u); // BC6H Mode `00011` (`10:10:10` 1-subset)
    writeBits128(block, 5u, 10u, e0_10.x);
    writeBits128(block, 15u, 10u, e0_10.y);
    writeBits128(block, 25u, 10u, e0_10.z);
    writeBits128(block, 35u, 10u, e1_10.x);
    writeBits128(block, 45u, 10u, e1_10.y);
    writeBits128(block, 55u, 10u, e1_10.z);
    writeBits128(block, 65u, 3u, idx[0] & 7u);
    for (uint k = 1u; k < 16u; ++k)
    {
        writeBits128(block, 68u + (k - 1u) * 4u, 4u, idx[k]);
    }

    gOutBc128[by * u.dimsAndBlocks.z + bx] = block;
}
