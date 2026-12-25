// Monorok Engine — Bit-Exact Pure-Integer Q16.16 Fixed-Point Math (`SPEC.md DET-011`, `NET-006`, `AI-010`)
// Included via `#include "modules/q16_math.slang"` by lockstep cellular compute kernels.
// Zero IEEE-754 float instructions: matches CPU `monorok-sim` fixed-point math bit-for-bit.

#pragma once
#ifndef MONOROK_Q16_MATH_SLANG
#define MONOROK_Q16_MATH_SLANG

static const int kQ16One = 65536;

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

#endif
