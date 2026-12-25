/* r2d_gemm_i8_gated.hip -- gemm_nt_q_gated at i8a8h / group 128 on RDNA2.
 *
 * The MTP draft block's gated shared-expert projection. The weight is a dense IQR trellis decoded
 * at load into the plain int8 grid by r2d_rad_layout_iqr_i8, the same grid the group-128
 * gemm_nt_q row reads. The epilogue is gated_had_quant_i8g at group 128 (silu only here):
 * both halves of the product are rounded to bf16 as the unfused pair would write and read them,
 * then rotated and quantised one 128-column group per block.
 *
 * A block owns one (row, 128-column group). Each thread computes one gate/up pair over the whole
 * K in ascending 128-wide groups, using the same int8 dot and iq8r_fold order as the plain row.
 * The 128 bf16 products are staged in LDS and handed to r2d_q8_group<128>, so the codes and scale
 * are the quantiser's bytes. M is capped at 16: the arch declares the fold for at most 16 rows.
 */
#include "r2d_args.h"
#include "r2d_common.h"
#include "r2d_i8.h"
#include "r2d_plugin.h"
#include "r2d_q8.h"

namespace {

constexpr int kGatedGroup = 128;
constexpr int kGatedThreads = 128;
constexpr int kGatedMaxM = 16;

__device__ __forceinline__ float iq8r_fold_g(float acc, int32_t sub, float sa, float sb) {
    const float t = (float)sub * sa;
    return acc + t * sb;
}

template <bool ALIGN16>
__global__ __launch_bounds__(kGatedThreads) void gemm_i8_gated_g128_kernel(
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    const int8_t* __restrict__ B, const uint16_t* __restrict__ BS,
    int8_t* __restrict__ Q, float* __restrict__ S, uint16_t* __restrict__ OB,
    int M, int n, int K, int N, int a_ld, int b_ld, int q_ld, int s_ld, int ob_ld,
    int as_ld, int bs_ld, int ng) {
    const int g = (int)blockIdx.x;
    const int m = (int)blockIdx.y;
    const int j = g * kGatedGroup + (int)threadIdx.x;
    if (m >= M || j >= n) return;

    float ag = 0.0f, au = 0.0f;
    for (int kg = 0; kg < ng; ++kg) {
        const int k0 = kg * kGatedGroup;
        int32_t subg = 0, subu = 0;
        const int8_t* arow = A + (size_t)m * a_ld + k0;
        const int8_t* bg = B + (size_t)j * b_ld + k0;
        const int8_t* bu = B + (size_t)(n + j) * b_ld + k0;
        for (int k = 0; k < kGatedGroup; k += 16) {
            uint32_t av[4], bgv[4], buv[4];
            r2d_i8::ld16_i8<ALIGN16>(arow + k, av);
            r2d_i8::ld16_i8<ALIGN16>(bg + k, bgv);
            r2d_i8::ld16_i8<ALIGN16>(bu + k, buv);
#pragma unroll
            for (int d = 0; d < 4; ++d) {
                subg = sdot4_i8x4(av[d], bgv[d], subg);
                subu = sdot4_i8x4(av[d], buv[d], subu);
            }
        }
        const float sa = AS[(size_t)m * as_ld + kg];
        const float sbg = bf16_to_f32(BS[(size_t)j * bs_ld + kg]);
        const float sbu = bf16_to_f32(BS[(size_t)(n + j) * bs_ld + kg]);
        ag = iq8r_fold_g(ag, subg, sa, sbg);
        au = iq8r_fold_g(au, subu, sa, sbu);
    }

    const float gv = bf16_to_f32(f32_to_bf16(ag));
    const float uv = bf16_to_f32(f32_to_bf16(au));
    const float sg = 1.0f / (1.0f + expf(-gv));
    const float pv = (gv * sg) * uv;
    __shared__ uint16_t sH[kGatedGroup];
    __shared__ float sSh;
    sH[threadIdx.x] = f32_to_bf16(pv);
    if (OB) OB[(size_t)m * ob_ld + j] = sH[threadIdx.x];
    __syncthreads();
    r2d_q8_group<128>(sH, Q + (size_t)m * q_ld + g * kGatedGroup,
                      S + (size_t)m * s_ld + g, &sSh, (int)threadIdx.x);
}

}  /* namespace */

/* gemm_nt_q_gated schema: [a, a_scale, b, b_scale, q, scale, out_bf16?]. */
extern "C" int r2d_rad_gemm_i8a8h_gated_g128(const RadArgs* a, RadStream stream) {
    if (!a) return R2D_NO(RAD_E_INVAL);
    const char* dt = r2d_gets(a, "dtype");
    if (!dt || std::strcmp(dt, "i8a8h") != 0) return R2D_NO(RAD_E_DTYPE);
    const char* act = r2d_gets(a, "act");
    if (!act || std::strcmp(act, "silu") != 0) return R2D_NO(RAD_E_UNSUPPORTED);
    if (r2d_geti_or(a, "group", 0) != kGatedGroup) return R2D_NO(RAD_E_UNSUPPORTED);

    const RadTensor* A  = r2d_opt(a, 0);
    const RadTensor* As = r2d_opt(a, 1);
    const RadTensor* B  = r2d_opt(a, 2);
    const RadTensor* Bs = r2d_opt(a, 3);
    const RadTensor* Q  = r2d_opt(a, 4);
    const RadTensor* S  = r2d_opt(a, 5);
    const RadTensor* OB = r2d_opt(a, 6);
    if (!A || !As || !B || !Bs || !Q || !S) return R2D_NO(RAD_E_INVAL);
    if (A->dtype != RAD_I8 || B->dtype != RAD_I8 || As->dtype != RAD_F32 ||
        Q->dtype != RAD_I8 || S->dtype != RAD_F32 || (OB && OB->dtype != RAD_BF16))
        return R2D_NO(RAD_E_DTYPE);
    if (!r2d_is_bf16(Bs)) return R2D_NO(RAD_E_DTYPE);

    const long long N = r2d_geti_or(a, "N", 0);
    const long long K = r2d_geti_or(a, "K", 0);
    if (N < 2 || (N % 256) != 0 || K < kGatedGroup || (K % kGatedGroup) != 0)
        return R2D_NO(RAD_E_SHAPE);
    const long long n = N / 2;
    const long long ng = K / kGatedGroup;
    if (n % kGatedGroup) return R2D_NO(RAD_E_SHAPE);

    long long arows = 0, brows = 0, qrows = 0;
    const long long a_ld = r2d_rows_pitch(A, K, &arows);
    const long long b_ld = r2d_rows_pitch(B, K, &brows);
    const long long q_ld = r2d_rows_pitch(Q, n, &qrows);
    if (a_ld < K || b_ld < K || q_ld < n) return R2D_NO(RAD_E_STRIDE);
    const long long M = qrows;
    if (M < 1 || M > kGatedMaxM || arows < M || brows < N) return R2D_NO(RAD_E_SHAPE);

    const long long as_ld = r2d_scale_pitch(As, ng);
    const long long bs_ld = r2d_scale_pitch(Bs, ng);
    const long long s_ld = r2d_scale_pitch(S, n / kGatedGroup);
    if (as_ld < 0 || bs_ld < 0 || s_ld < 0) return R2D_NO(RAD_E_STRIDE);
    if (as_ld < ng || bs_ld < ng || s_ld < n / kGatedGroup) return R2D_NO(RAD_E_STRIDE);
    if (r2d_numel(A) < M * K || r2d_numel(B) < N * K) return R2D_NO(RAD_E_SHAPE);
    if (r2d_numel(Q) < M * n || r2d_numel(S) < M * (n / kGatedGroup)) return R2D_NO(RAD_E_SHAPE);

    long long ob_ld = 0;
    if (OB) {
        long long orows = 0;
        ob_ld = r2d_rows_pitch(OB, n, &orows);
        if (ob_ld < n || orows < M) return R2D_NO(RAD_E_STRIDE);
    }

    const bool aligned16 = r2d_aligned(r2d_p(A), 16) && r2d_aligned(r2d_p(B), 16) &&
                           ((a_ld % 16) == 0) && ((b_ld % 16) == 0);
    const dim3 grid((unsigned)(n / kGatedGroup), (unsigned)M);
    const dim3 block(kGatedThreads);
    const hipStream_t st = (hipStream_t)stream;
#define R2D_GATED_GO(AL)                                                                        \
    gemm_i8_gated_g128_kernel<AL><<<grid, block, 0, st>>>(                                       \
        (const int8_t*)r2d_p(A), (const float*)r2d_p(As), (const int8_t*)r2d_p(B),               \
        (const uint16_t*)r2d_p(Bs), (int8_t*)r2d_wp(Q), (float*)r2d_wp(S),                      \
        OB ? (uint16_t*)r2d_wp(OB) : nullptr, (int)M, (int)n, (int)K, (int)N, (int)a_ld,         \
        (int)b_ld, (int)q_ld, (int)s_ld, (int)ob_ld, (int)as_ld, (int)bs_ld, (int)ng)
    if (aligned16) R2D_GATED_GO(true);
    else           R2D_GATED_GO(false);
#undef R2D_GATED_GO
    return hipGetLastError() == hipSuccess ? RAD_OK : R2D_NO(RAD_E_DEVICE);
}
