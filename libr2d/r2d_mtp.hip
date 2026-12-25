/* r2d_mtp.hip -- mtp_enter for the Qwen4-Exp draft head on RDNA2 (bf16 activations, E4M3 fc
 * rows with f32 scales per 128 columns in each row's tail).
 *
 *     ne[j]     = e[j] * rsqrt(mean(e^2) + eps) * (w_e[j] + wadd)
 *     nh[k][j]  = h[k*n+j] * rs[k] * (w_h[k*n+j] + wadd)
 *     x[k*n+i]  = fc_h[i] . nh[k] + fc_e[i] . ne          for each sub-stream k
 *
 * Two launches: the norm scales (one small block per row/stream, stored in scratch), then a
 * 16-token x 16-column VALU tile. Each block stages one 128-wide K group of the normalized
 * activations and decoded E4M3 weights in LDS; each thread owns one (token, column) and keeps hc
 * separate fc_h accumulators plus the shared fc_e accumulator, so fc_e is read once per token
 * rather than once per sub-stream. RDNA2 has no FP8 conversion instruction, so E4M3FN is decoded
 * arithmetically.
 */
#include "r2d_args.h"
#include "r2d_common.h"
#include "r2d_plugin.h"

namespace {

constexpr int kMtpGroup = 128;
constexpr int kMtpTT = 16;
constexpr int kMtpCT = 16;
constexpr int kMtpThreads = 256;
constexpr int kMtpMaxHc = 4;

__device__ __forceinline__ float e4m3fn_to_f32(uint8_t c) {
    const uint32_t sign = (uint32_t)(c & 0x80u) << 24;
    const uint32_t ex = (c >> 3) & 15u, m = c & 7u;
    if (ex == 0u) {
        if (m == 0u) return __uint_as_float(sign);
        const int msb = (m >= 4u) ? 2 : (m >= 2u ? 1 : 0);
        const uint32_t mn = m << (3 - msb);
        return __uint_as_float(sign | ((uint32_t)(118 + msb) << 23) | ((mn & 7u) << 20));
    }
    if (ex == 15u && m == 7u) return __uint_as_float(sign | 0x7FC00000u);
    return __uint_as_float(sign | ((ex + 120u) << 23) | (m << 20));
}

__global__ __launch_bounds__(128) void mtp_scale_kernel(
    const uint16_t* __restrict__ h, const uint16_t* __restrict__ e,
    float* __restrict__ rs, float* __restrict__ re,
    int64_t rows, int64_t n, int64_t hc, int64_t hrow, int64_t erow,
    int flat, float eps) {
    const int64_t idx = blockIdx.x;
    const int64_t r = idx / (hc + 1);
    const int seg = (int)(idx - r * (hc + 1));
    const uint16_t* p;
    int64_t len;
    if (seg < hc) {
        p = h + r * hrow + (flat ? 0 : (int64_t)seg * n);
        len = flat ? hc * n : n;
    } else {
        p = e + r * erow;
        len = n;
    }
    float acc = 0.0f;
    for (int64_t i = threadIdx.x; i < len; i += 128) {
        const float v = bf16_to_f32(p[i]);
        acc += v * v;
    }
    acc = r2d_wave_sum(acc);
    __shared__ float sh[4];
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) s += sh[w];
        const float inv = 1.0f / sqrtf(s / (float)len + eps);
        if (seg < hc) rs[r * hc + seg] = inv;
        else          re[r] = inv;
    }
}

__global__ __launch_bounds__(kMtpThreads) void mtp_enter_kernel(
    const uint16_t* __restrict__ h, const uint16_t* __restrict__ e,
    const float* __restrict__ wh, const float* __restrict__ we,
    const uint8_t* __restrict__ fch, const uint8_t* __restrict__ fce, int64_t fld,
    const float* __restrict__ rs, const float* __restrict__ re,
    uint16_t* __restrict__ x,
    int64_t rows, int64_t n, int hc, int flat, float wadd,
    int64_t hrow, int64_t erow, int64_t xrow) {
    __shared__ uint16_t sAh[kMtpTT][kMtpMaxHc][kMtpGroup];
    __shared__ uint16_t sAe[kMtpTT][kMtpGroup];
    __shared__ uint16_t sBh[kMtpCT][kMtpGroup];
    __shared__ uint16_t sBe[kMtpCT][kMtpGroup];

    const int tid = (int)threadIdx.x;
    const int t = tid / kMtpCT;
    const int c = tid % kMtpCT;
    const int64_t t0 = (int64_t)blockIdx.y * kMtpTT;
    const int64_t j0 = (int64_t)blockIdx.x * kMtpCT;
    const int64_t j = j0 + c;
    const bool live = (t0 + t < rows) && (j < n);

    float acc[kMtpMaxHc];
#pragma unroll
    for (int s = 0; s < kMtpMaxHc; ++s) acc[s] = 0.0f;
    float acce = 0.0f;

    for (int64_t k0 = 0; k0 < n; k0 += kMtpGroup) {
        /* Normalized hidden streams: one rounded bf16 value as the unfused pair stores it. */
        for (int idx = tid; idx < kMtpTT * hc * kMtpGroup; idx += kMtpThreads) {
            const int tt = idx / (hc * kMtpGroup);
            const int rem = idx - tt * (hc * kMtpGroup);
            const int s = rem / kMtpGroup;
            const int k = rem - s * kMtpGroup;
            const int64_t row = t0 + tt;
            uint16_t hb = 0;
            if (row < rows) {
                const float hv = bf16_to_f32(h[row * hrow + (int64_t)s * n + k0 + k]);
                const float wv = wh[(int64_t)s * n + k0 + k];
                hb = f32_to_bf16((hv * rs[row * hc + s]) * (wv + wadd));
            }
            sAh[tt][s][k] = hb;
        }
        for (int idx = tid; idx < kMtpTT * kMtpGroup; idx += kMtpThreads) {
            const int tt = idx / kMtpGroup;
            const int k = idx - tt * kMtpGroup;
            const int64_t row = t0 + tt;
            uint16_t eb = 0;
            if (row < rows) {
                const float ev = bf16_to_f32(e[row * erow + k0 + k]);
                const float wv = we[k0 + k];
                eb = f32_to_bf16((ev * re[row]) * (wv + wadd));
            }
            sAe[tt][k] = eb;
        }
        /* E4M3 weight rows, scaled per 128-column group and narrowed to bf16. */
        const int64_t g = k0 / kMtpGroup;
        for (int idx = tid; idx < kMtpCT * kMtpGroup; idx += kMtpThreads) {
            const int cc = idx / kMtpGroup;
            const int k = idx - cc * kMtpGroup;
            const int64_t jj = j0 + cc;
            uint16_t hb = 0, eb = 0;
            if (jj < n) {
                const uint8_t* rh = fch + jj * fld;
                const uint8_t* re_ = fce + jj * fld;
                const float sh = ((const float*)(rh + n))[g];
                const float se = ((const float*)(re_ + n))[g];
                hb = f32_to_bf16(e4m3fn_to_f32(rh[k0 + k]) * sh);
                eb = f32_to_bf16(e4m3fn_to_f32(re_[k0 + k]) * se);
            }
            sBh[cc][k] = hb;
            sBe[cc][k] = eb;
        }
        __syncthreads();

        if (live) {
#pragma unroll 4
            for (int k = 0; k < kMtpGroup; ++k) {
                const float av = bf16_to_f32(sAe[t][k]);
                const float bv = bf16_to_f32(sBe[c][k]);
                acce = __builtin_fmaf(av, bv, acce);
                const float bh = bf16_to_f32(sBh[c][k]);
#pragma unroll
                for (int s = 0; s < kMtpMaxHc; ++s) {
                    if (s < hc) {
                        const float ah = bf16_to_f32(sAh[t][s][k]);
                        acc[s] = __builtin_fmaf(ah, bh, acc[s]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (live) {
#pragma unroll
        for (int s = 0; s < kMtpMaxHc; ++s) {
            if (s < hc)
                x[(t0 + t) * xrow + (int64_t)s * n + j] = f32_to_bf16(acc[s] + acce);
        }
    }
    (void)flat;
}

}  /* namespace */

extern "C" int64_t r2d_rad_mtp_enter_scratch(const RadArgs* a) {
    if (!a) return 0;
    const long long M = r2d_geti_or(a, "M", 0);
    const long long hc = r2d_geti_or(a, "hc", 0);
    if (M <= 0 || hc <= 0 || hc > kMtpMaxHc) return 0;
    return ((M * (hc + 1) * 4 + 255) / 256) * 256;
}

extern "C" int r2d_rad_mtp_enter(const RadArgs* a, RadStream stream) {
    if (!a) return R2D_NO(RAD_E_INVAL);
    const RadTensor* H  = r2d_opt(a, 0);
    const RadTensor* E  = r2d_opt(a, 1);
    const RadTensor* WH = r2d_opt(a, 2);
    const RadTensor* WE = r2d_opt(a, 3);
    const RadTensor* FH = r2d_opt(a, 4);
    const RadTensor* FE = r2d_opt(a, 5);
    const RadTensor* X  = r2d_opt(a, 6);
    if (!H || !E || !WH || !WE || !FH || !FE || !X) return R2D_NO(RAD_E_INVAL);
    if (H->dtype != RAD_BF16 || E->dtype != RAD_BF16 || X->dtype != RAD_BF16)
        return R2D_NO(RAD_E_DTYPE);
    if (WH->dtype != RAD_F32 || WE->dtype != RAD_F32) return R2D_NO(RAD_E_DTYPE);
    if (FH->dtype != RAD_F8E4M3 || FE->dtype != RAD_F8E4M3) return R2D_NO(RAD_E_DTYPE);
    const char* dt = r2d_gets(a, "dtype");
    const char* fc = r2d_gets(a, "fc");
    if (dt && std::strcmp(dt, "bf16") != 0) return R2D_NO(RAD_E_DTYPE);
    if (!fc || std::strcmp(fc, "e4m3") != 0) return R2D_NO(RAD_E_DTYPE);

    const long long n = r2d_geti_or(a, "n", 0);
    const long long hc = r2d_geti_or(a, "hc", 0);
    if (n < 128 || n > 5734 || (n % kMtpGroup) != 0 || hc < 2 || hc > kMtpMaxHc)
        return R2D_NO(RAD_E_SHAPE);
    const long long ngroup = r2d_geti_or(a, "ngroup", hc);
    if (ngroup != 1 && ngroup != hc) return R2D_NO(RAD_E_SHAPE);
    const float eps = (float)rad_args_getf_or(a, "eps", 1e-6);
    const float wadd = (float)rad_args_getf_or(a, "wadd", 0.0);

    const long long HN = hc * n;
    long long hrows = 0, erows = 0, xrows = 0;
    const long long hrow = r2d_rows_pitch(H, HN, &hrows);
    const long long erow = r2d_rows_pitch(E, n, &erows);
    const long long xrow = r2d_rows_pitch(X, HN, &xrows);
    if (hrow < HN || erow < n || xrow < HN) return R2D_NO(RAD_E_STRIDE);
    const long long M = xrows;
    if (M < 1 || hrows < M || erows < M) return R2D_NO(RAD_E_SHAPE);
    if (r2d_numel(WH) < HN || r2d_numel(WE) < n) return R2D_NO(RAD_E_SHAPE);
    if (WH->rank < 1 || WH->stride[WH->rank - 1] != 1 ||
        WE->rank < 1 || WE->stride[WE->rank - 1] != 1)
        return R2D_NO(RAD_E_STRIDE);
    if (FH->rank != 2 || FE->rank != 2 || FH->shape[0] != n || FH->shape[1] != n ||
        FE->shape[0] != n || FE->shape[1] != n)
        return R2D_NO(RAD_E_SHAPE);
    const long long fld = (n + 4 * (n / kMtpGroup) + 15) & ~15LL;

    const long long need = r2d_rad_mtp_enter_scratch(a);
    if (!a->scratch || a->scratch_bytes < need) return R2D_NO(RAD_E_SCRATCH);
    float* rs = (float*)a->scratch;
    float* re = rs + M * hc;

    const hipStream_t st = (hipStream_t)stream;
    const int flat = ngroup == 1 ? 1 : 0;
    mtp_scale_kernel<<<(unsigned)(M * (hc + 1)), 128, 0, st>>>(
        (const uint16_t*)r2d_p(H), (const uint16_t*)r2d_p(E), rs, re,
        M, n, hc, hrow, erow, flat, eps);
    const dim3 grid((unsigned)((n + kMtpCT - 1) / kMtpCT),
                    (unsigned)((M + kMtpTT - 1) / kMtpTT));
    mtp_enter_kernel<<<grid, kMtpThreads, 0, st>>>(
        (const uint16_t*)r2d_p(H), (const uint16_t*)r2d_p(E),
        (const float*)r2d_p(WH), (const float*)r2d_p(WE),
        (const uint8_t*)r2d_p(FH), (const uint8_t*)r2d_p(FE), fld, rs, re,
        (uint16_t*)r2d_wp(X), M, n, (int)hc, flat, wadd, hrow, erow, xrow);
    return hipGetLastError() == hipSuccess ? RAD_OK : R2D_NO(RAD_E_DEVICE);
}
