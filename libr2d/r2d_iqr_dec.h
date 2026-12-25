/* r2d_iqr_dec.h -- reading one weight row out of an IQR trellis unit, one lane at a time.
 *
 * kernelcommon/rad_gpu_iqr.h says where the bytes are; this header is the part of the decode a
 * libr2d lane does, and it compiles as host C++ as well as device code. It uses no AMDGCN builtin
 * that does not have a plain C++ spelling in the same expression: what is left under
 * __HIP_DEVICE_COMPILE__ is the global address-space qualifier, v_alignbit_b32 and the int8 dot
 * product (r2d_codecs.h also spells the latter both ways).
 *
 * ================================================================ what a lane needs
 *
 * The routed-expert GEMM (r2d_moe_iqr.hip) keeps r2d_moe_i8.hip's arm: a lane group of eight lanes
 * owns one output column -- one weight row -- and the eight split the block's 128 codes into 16
 * each, so lane kl of the group needs weight columns 128 kb + 16 kl .. + 15 of its row.
 *
 * In the stored unit those sixteen columns of one row are not contiguous. A unit is 32 lane
 * segments of 64 codes each: segment l holds columns 4l .. 4l + 3 of the tile's sixteen rows,
 * and within a segment column e is a stream of that row tile's sixteen codes bottom-up (row 15
 * first, row 0 last) followed by the first codes of the same column in the unit above (the tile
 * before it in the row dimension, or its run's last tile at a run's first: the trellis is
 * tail-biting). So lane kl's sixteen columns are segments 4kl .. 4kl + 3 of the unit, and inside
 * one of them they are the four columns' streams at one fixed row:

 *     bit offset of row R of column e  =  e * 16B + (15 - R) * B
 *
 * where a state is L bits from there, its own code lowest. For the rows whose state leaves the
 * column's 16B bits, its tail comes from the same column in the continuation unit.
 *
 * ================================================================ the value
 *
 * tcq_code=mad: state st's value is bytesum((st * A + B) & 0x3F3F3F3F) - 126, with the product of
 * the factors' low 24 bits and the byte sum of the masked dword (libquant's tcq_mad, libr4d's
 * rad_iqr_layout.h `mad_value`, r4d_iqr_dec.h's comment on the same multiply). A and B are the
 * weight's own, stored two u32 at aux_off() for this form.
 *
 * The byte sum is one v_dot4_i32_i8 against a dword of ones (r2d_codecs.h's sdot4_i8x4, whose
 * bytes are read signed: every byte of the masked hash is at most 0x3F, so signed and unsigned
 * agree, as r2d_iqr_dev::mad_value's portable branch spells out).
 *
 * ================================================================ the packing
 *
 * Four values of one row, four consecutive columns, in a dword with the lowest column in the lowest
 * byte: the operand of one v_dot4_i32_i8 against the activation's own four bytes (r2d_i8.h's
 * ld16_i8, which packs a row of sixteen codes as four dwords in that order). Four dwords are a
 * lane's sixteen columns, and the group's eight lanes' four dots are the block's 128 exact int8
 * products.
 */
#ifndef R2D_IQR_DEC_H
#define R2D_IQR_DEC_H

#include "r2d_codecs.h"
#include "r2d_iqr.h"

#include <cstddef>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define R2D_IQR_DEC_HD __device__ __host__ __forceinline__
#define R2D_IQR_UNROLL _Pragma("unroll")
#else
/* Host C++ fallback: no unroll pragma needed outside device code. */
#define R2D_IQR_DEC_HD inline
#define R2D_IQR_UNROLL
#endif

namespace r2d_iqr_dev {

using namespace rad_gpu_iqr;

/* ---- the four things a device has and a host does not ------------------------------------- */

/* Global rather than flat loads on the card. The weight plane is 256-byte aligned and
 * the pair is read at an 8-byte boundary. */
R2D_IQR_DEC_HD uint32_t ld32(const uint32_t* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    return *(const __attribute__((address_space(1))) uint32_t*)p;
#else
    return *p;
#endif
}

R2D_IQR_DEC_HD void ld64(const uint32_t* p, uint32_t* lo, uint32_t* hi) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint64_t v = *(const __attribute__((address_space(1))) uint64_t*)p;
#else
    const uint64_t v = *(const uint64_t*)p;
#endif
    *lo = (uint32_t)v;
    *hi = (uint32_t)(v >> 32);
}

/* Match the layout hook's tcq_code=mad hash: only the low 24 bits of the factors
 * participate and unsigned overflow supplies the reduction modulo 2^32. */
R2D_IQR_DEC_HD uint32_t mul24(uint32_t a, uint32_t b) {
    return (a & 0xFFFFFFu) * (b & 0xFFFFFFu);
}

/* bytesum(h) - 126: one v_dot4_i32_i8 against a dword of ones (sdot4_i8x4 is the same instruction,
 * and spells itself out as four signed products in host code). */
R2D_IQR_DEC_HD int mad_value(uint32_t st, uint32_t mul, uint32_t inc) {
    const uint32_t h = (mul24(st, mul) + inc) & 0x3F3F3F3Fu;
    return sdot4_i8x4(h, 0x01010101u, -126);
}

/* ---- bits ---------------------------------------------------------------------------------- */

/* (hi:lo) >> s, s in 0 .. 31: v_alignbit_b32. */
R2D_IQR_DEC_HD uint32_t funnel(uint32_t hi, uint32_t lo, uint32_t s) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_alignbit(hi, lo, s);
#else
    return s ? ((lo >> s) | (hi << (32u - s))) : lo;
#endif
}

/* `n` <= 32 bits of a little-endian dword stream from bit `o`, n and the unrolled index constant. */
template <uint32_t ND>
R2D_IQR_DEC_HD uint32_t bits_at(const uint32_t (&d)[ND], uint32_t o, uint32_t n) {
    const uint32_t q = o >> 5u, s = o & 31u;
    const uint32_t m = n >= 32u ? 0xFFFFFFFFu : ((1u << n) - 1u);
    if (s + n <= 32u) return (d[q] >> s) & m;
    return funnel(q + 1u < ND ? d[q + 1u] : 0u, d[q], s) & m;
}

/* ---- the row a lane group's column needs --------------------------------------------------- */

/* `bw[4]`: the sixteen int8 values of weight row (tile row `row`) at the sixteen columns segment
 * `seg0` .. `seg0 + 3` hold, one dword a segment with the lowest column in the lowest byte.
 * `unit` is the 16-row x 128-K unit of (tile rt, block kb) and `up` the one above it in the row
 * dimension (rt - 1, or the run's last tile at a run's first): its first codes are the continuation
 * a state may reach into. `mul`/`inc` are the form's A and B. */
template <uint32_t B, uint32_t L>
R2D_IQR_DEC_HD void row_dwords(const uint8_t* unit, const uint8_t* up, uint32_t seg0,
                                      uint32_t row, uint32_t mul, uint32_t inc,
                                      uint32_t (&bw)[4]) {
    static_assert(B >= 2 && B <= 7, "code width");
    static_assert(L > B && L <= 16, "a state spans the codes it is read from");
    constexpr uint32_t ND = 64u * B / 32u;    /* dwords a lane segment */
    constexpr uint32_t SB = 8u * B;           /* bytes a lane segment */
    constexpr uint32_t CB = 16u * B;          /* bits a column's sixteen codes */
    constexpr uint32_t EB = 64u * B;          /* bits a segment */
    const uint32_t q = 15u - row;             /* the stream is bottom-up: position q is row 15 - q */
R2D_IQR_UNROLL
    for (uint32_t s = 0; s < 4; ++s) {
        const uint32_t* dp = (const uint32_t*)(unit + (size_t)(seg0 + s) * SB);
        const uint32_t* upp = (const uint32_t*)(up + (size_t)(seg0 + s) * SB);
        uint32_t d[ND];
R2D_IQR_UNROLL
        for (uint32_t i = 0; i < ND; i += 2) ld64(dp + i, &d[i], &d[i + 1]);
        int v[4];
R2D_IQR_UNROLL
        for (uint32_t e = 0; e < 4; ++e) {
            const uint32_t o = e * CB + q * B, end = e * CB + CB;
            uint32_t st;
            if (o + L <= end) {
                st = bits_at<ND>(d, o, L);
            } else {
                /* the window's tail is the next unit's first codes of this column */
                const uint32_t n0 = end - o;
                const uint32_t pv = ld32(upp + (e * CB) / 32u);
                st = bits_at<ND>(d, o, n0) |
                     (((pv >> ((e * CB) % 32u)) & ((1u << (L - n0)) - 1u)) << n0);
            }
            v[e] = mad_value(st, mul, inc);
        }
        bw[s] = ((uint32_t)v[0] & 0xFFu) | (((uint32_t)v[1] & 0xFFu) << 8) |
                (((uint32_t)v[2] & 0xFFu) << 16) | (((uint32_t)v[3] & 0xFFu) << 24);
    }
    static_assert(EB == 32u * ND && SB * 8u == EB, "a segment is its own bit count");
}

/* Four-bit columns are aligned dword pairs. Select the two sources once per row, before
 * issuing any loads, so the compiler needn't serialize the host reads behind per-column
 * branches. At q=8..12 the low dword holds the whole window, so the high one is immaterial. */
R2D_IQR_DEC_HD void row_dwords_u4(const uint8_t* unit, const uint8_t* up, uint32_t seg0,
                                uint32_t row, uint32_t mul, uint32_t inc, uint32_t (&bw)[4]) {
    const uint32_t q = 15u - row;
    const uint32_t shift = (q & 7u) * 4u;
    const auto* cur = (const uint32_t*)unit;
    const auto* hi = (const uint32_t*)(q > 12u ? up : unit + 4u);
R2D_IQR_UNROLL
    for (uint32_t s = 0; s < 4; ++s) {
        const size_t word = (size_t)(seg0 + s) * 8u;
        uint32_t packed = 0;
R2D_IQR_UNROLL
        for (uint32_t e = 0; e < 4; ++e) {
            const size_t i = word + 2u * e;
            uint32_t d0, d1;
            ld64(cur + i, &d0, &d1);
            const uint32_t st = funnel(ld32(hi + i), q >= 8u ? d1 : d0, shift) & 0xFFFFu;
            packed |= ((uint32_t)mad_value(st, mul, inc) & 0xFFu) << (8u * e);
        }
        bw[s] = packed;
    }
}

}  /* namespace r2d_iqr_dev */

#endif /* R2D_IQR_DEC_H */
