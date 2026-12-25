/* r2d_iqr_layout.cpp -- libr2d's IQR weight layout / relayout / unrelayout hooks (pure host C++).
 *
 * The implementation is kernelcommon/rad_iqr_layout.h, verbatim: the same file libr4d, libhalo and
 * libr3d compile against, so a weight means the same bytes in every library that reads this family.
 * What this unit adds is the prefix, the form this library builds (r2d_iqr::built, so the hook
 * refuses every form no libr2d row computes, at selection), and the tag its layouts carry.
 *
 * The hooks exported here are the routed experts' (`moe_gemm_q`'s weight and scale tables, operands
 * 2/3 and 6/7 of the op's schema) and the dense pair the same header gives every prefix. Only the
 * former is wired to a row today -- r2d_rows.cpp's r2d_moe_gemm_iqr -- and the layout is what tells
 * an IQR trellis expert apart from a plain int8 one: both declare `dtype: i8a8h`, and
 *
 *   - a plain int8 expert is two planes (codes, scale) with a bf16 scale per (row, 128 of K), which
 *     r2d_moe_gemm_q_i8 reads as stored, and
 *   - this one is five (codes, scale, trellis, trellis.mad, scale.col) with a computed trellis and
 *     one f32 scale a row times one f32 a 128-K block,
 *
 * so `classify` in the shared header answers RAD_E_DTYPE for the first and a form for the second,
 * and the engine's selection (core/plugin/select.cpp's weight_refusal) reports the refusal by name.
 * rad_moe_cb_check (abi/rad_planes.h) cannot make that distinction: it demands exactly two planes
 * and its dtype list has no i8a8h, which is why libref refuses this weight instead of checking a
 * layout of it.
 *
 * RAD_IQR_USE_HSIMD_PAR 0: libr2d has no r4d_hsimd.h, and the scalar trellis transpose here is the
 * documented one (`iqr_trellis_tile`, the same bytes as libr4d's vector form) behind the same
 * host-thread split. Load time is not a tail's cost: an expert is transposed once, when it becomes
 * resident.
 *
 * RAD_IQR_WITH_VOCAB 1 is what publishes the routed-expert hooks at all (the shared header keeps the
 * embed/logits/vocab hooks and RAD_IQR_MOE_HOOKS behind one flag). The vocabulary hooks this also
 * exports are unwired: no libr2d row names them, and the loader only registers what a row names.
 */
#include "r2d_plugin.h"
#include "r2d_enc.h"
#include "r2d_iqr.h"

#define RAD_IQR_PFX              r2d
#define RAD_IQR_UPFX             R2D
#define RAD_IQR_TAG_PFX          "r2d"
#define RAD_IQR_USE_HSIMD_PAR    0
#define RAD_IQR_WITH_VOCAB       1
#define RAD_IQR_HALO_EMBED_CHECK 0

#include "../kernelcommon/rad_iqr_layout.h"

/* ============================================================ dense IQR linears -> int8 grid
 *
 * The dense rows (r2d_gemm_i8a8h.hip's group-128 arm) read plain int8 codes with one bf16 scale per
 * (row, 128 of K). A dense weight stored as an IQR computed trellis (codes=uB tcq=16 tcq_code=mad
 * block=1x* scale=f32|bf16 transform=fwht128, the trunk's 5-bit linears and the MTP layer's) is
 * decoded here once at load into exactly that grid: each code's tail-biting state gives its mad
 * value (an int8), and the row's scale times the 128-K block's factor is rounded once to bf16.
 * That is the same int8 grid IQ8R's g128 row reads, so no device kernel is added for the form.
 *
 * Plain int8 weights (affine, codes + bf16 scale) answer RAD_E_UNSUPPORTED, the "as stored" of a
 * hookless row: weight_refusal admits that when one plane is selected, which is the plain form's
 * selection (codes, scale), and refuses the trellis's 3 + 2 planes without this hook.
 */
namespace {

enum { kDenseB = 2, kDenseScale = 3 };

struct DenseIqr {
    Form f;
    Geom g;
    int64_t entries;
    Planes v;
    uint32_t coeff[2];
    long long nkb;
};

int dense_iqr_view(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
                   const RadTensor* pl, int n, DenseIqr* o) {
    if (!o || (operand != kDenseB && operand != kDenseScale)) return RAD_E_UNSUPPORTED;
    if (!enc || !rad_enc_is(enc, "trellis")) return RAD_E_UNSUPPORTED;
    const char* d = r2d_pgets(p, n_p, "dtype");
    if (!d || std::strcmp(d, "i8a8h") != 0) return RAD_E_UNSUPPORTED;
    const int rc = geom(p, n_p, &o->g);
    if (rc != RAD_OK) return rc;
    if (!classify(enc, "fwht128", &o->f, &o->entries)) return RAD_E_DTYPE;
    const Form& f = o->f;
    if (f.kind != kTrellisMad || f.lrb != 0) return RAD_E_DTYPE;
    if (f.scale != kRowF32 && f.scale != kBf16) return RAD_E_DTYPE;
    if (o->g.N % ((long long)1 << f.lrun)) return RAD_E_SHAPE;
    if (!planes_of(enc, sel, pl, n, &o->v)) return RAD_E_SHAPE;
    o->nkb = o->g.K / 128;
    if (operand == kDenseB) {
        /* the weight view's planes: codes, trellis, trellis.mad */
        if (!o->v.codes || !o->v.mad || o->v.scale || o->v.colf) return RAD_E_SHAPE;
        if (!r2d_enc::dims(*o->v.codes, o->g.N, o->g.K)) return RAD_E_SHAPE;
        return RAD_OK;
    }
    /* the scale view's planes: scale (and scale.col for the row-f32 form) */
    if (!o->v.scale || o->v.codes || o->v.mad || o->v.scale2) return RAD_E_SHAPE;
    if ((f.scale == kRowF32) != (o->v.colf != nullptr)) return RAD_E_SHAPE;
    if (f.scale == kRowF32 && !r2d_enc::dims(*o->v.scale, o->g.N, 1)) return RAD_E_SHAPE;
    if (f.scale == kBf16 && !r2d_enc::dims(*o->v.scale, o->g.N, o->nkb)) return RAD_E_SHAPE;
    return RAD_OK;
}

/* One row's K codes decoded: state at (r, c) holds code(r, c) lowest, then code(r-1, c), ...,
 * wrapping within the row's trellis run (tests/r2d_moe_device_test.cpp's scalar reference). */
void dense_decode_row(const DenseIqr& o, long long r, int8_t* out) {
    const Form& f = o.f;
    const int B = (int)f.bits, L = (int)f.L;
    const uint32_t mask = (1u << L) - 1u;
    const long long run = 1ll << f.lrun, r0 = (r / run) * run;
    const int tail = (L - 1) / B + 1;
    const uint8_t* rows[16];
    for (int s = 0; s < tail; ++s) {
        long long rr = r - s;
        if (rr < r0) rr += run;
        rows[s] = r2d_enc::row(*o.v.codes, rr);
    }
    for (long long c = 0; c < o.g.K; ++c) {
        uint32_t st = 0;
        int bit = 0;
        for (int s = 0; s < tail && bit < L; ++s, bit += B)
            st |= rad_load_bits(rows[s], B, c) << bit;
        out[c] = (int8_t)mad_value(st & mask, o.coeff[0], o.coeff[1]);
    }
}

}  /* namespace */

extern "C" int r2d_rad_layout_iqr_i8(const RadParam* p, int n_p, int operand,
                                     const RadEncoding* enc, const int* sel, const RadTensor* pl,
                                     int n, RadLayout* out) {
    if (!out) return RAD_E_INVAL;
    DenseIqr o;
    const int rc = dense_iqr_view(p, n_p, operand, enc, sel, pl, n, &o);
    if (rc != RAD_OK) return rc;
    std::memset(out, 0, sizeof(*out));
    if (operand == kDenseB) {
        out->tag = "r2d.iqr.i8";
        out->dtype = RAD_I8;
        out->rank = 2;
        out->shape[0] = o.g.N;
        out->shape[1] = o.g.K;
        out->align = 16;
        out->bytes = o.g.N * o.g.K;
    } else {
        out->tag = "r2d.iqr.i8s";
        out->dtype = RAD_BF16;
        out->rank = 2;
        out->shape[0] = o.g.N;
        out->shape[1] = o.nkb;
        out->align = 2;
        out->bytes = o.g.N * o.nkb * 2;
    }
    return RAD_OK;
}

extern "C" int r2d_rad_relayout_iqr_i8(const RadParam* p, int n_p, int operand,
                                       const RadEncoding* enc, const int* sel,
                                       const RadTensor* pl, int n, void* dst, int64_t dst_bytes) {
    DenseIqr o;
    const int rc = dense_iqr_view(p, n_p, operand, enc, sel, pl, n, &o);
    if (rc != RAD_OK) return rc;
    if (!dst) return RAD_E_INVAL;
    if (operand == kDenseB) {
        if (dst_bytes != o.g.N * o.g.K) return RAD_E_SHAPE;
        if (!o.v.codes->data || !o.v.mad->data) return RAD_E_INVAL;
        const uint32_t* ab = (const uint32_t*)o.v.mad->data;
        o.coeff[0] = ab[0];
        o.coeff[1] = ab[1];
        int8_t* d = (int8_t*)dst;
        par_for(o.g.N, 64, [&](long long lo, long long hi) {
            for (long long r = lo; r < hi; ++r) dense_decode_row(o, r, d + r * o.g.K);
        });
        return RAD_OK;
    }
    if (dst_bytes != o.g.N * o.nkb * 2) return RAD_E_SHAPE;
    if (!o.v.scale->data || (o.v.colf && !o.v.colf->data)) return RAD_E_INVAL;
    uint16_t* d = (uint16_t*)dst;
    const Form& f = o.f;
    for (long long r = 0; r < o.g.N; ++r) {
        if (f.scale == kBf16) {
            std::memcpy(d + r * o.nkb, r2d_enc::row(*o.v.scale, r), (size_t)(o.nkb * 2));
            continue;
        }
        const float rs = *(const float*)r2d_enc::row(*o.v.scale, r);
        for (long long kb = 0; kb < o.nkb; ++kb) {
            const float cf = o.v.colf ? ((const float*)o.v.colf->data)[kb] : 1.0f;
            rad_store_f32(d, RAD_BF16, r * o.nkb + kb, rs * cf);
        }
    }
    return RAD_OK;
}
