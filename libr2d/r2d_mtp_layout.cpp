/* r2d_mtp_layout.cpp -- mtp_enter's E4M3 fc layout hooks (pure host C++).
 *
 * The stored row is [n E4M3FN codes][n/128 f32 scales][zero pad to 16 bytes], rows back to back.
 * The kernel reads the same layout the libr4d/libhalo hook produces (kernelcommon/rad_gpu_hc_fp8.h
 * and rad_gpu_fp8_layout.h's mtp_e4m3 section), so a container converted for one library is read
 * identically here.
 */
#include "r2d_plugin.h"
#include "r2d_enc.h"
#include "r2d_iqr.h"
#include "../kernelcommon/rad_gpu_hc_fp8.h"

#include <cstring>

namespace {

using rad_gpu_enc::dims;
using rad_gpu_enc::selects;
using rad_gpu_enc::affine;
using rad_gpu_hc8::kDownGroup;

struct MtpGeom { long long rows, K, G; };

int mtp_geom(const RadParam* p, int n_p, int operand, MtpGeom* g) {
    if (operand != 4 && operand != 5) return RAD_E_UNSUPPORTED;  /* fc_h, fc_e */
    const long long n = r2d_pgeti_or(p, n_p, "n", 0);
    if (n <= 0 || n > 5734 || (n % kDownGroup) != 0) return RAD_E_SHAPE;
    g->rows = n;
    g->K = n;
    g->G = kDownGroup;
    return RAD_OK;
}

int mtp_enc_layout(const MtpGeom& g, const RadEncoding* enc, const int* sel,
                   const RadTensor* pl, int n, RadLayout* out) {
    if (!out || !pl) return RAD_E_INVAL;
    const long long stride = rad_gpu_hc8::row_bytes(g.K, g.G);
    if (!affine(enc, RAD_F8E4M3, RAD_F32, 1, g.G)) return RAD_E_DTYPE;
    if (!selects(enc, sel, n, "codes", "scale")) return RAD_E_SHAPE;
    if (!dims(pl[0], g.rows, g.K) || !dims(pl[1], g.rows, g.K / g.G)) return RAD_E_SHAPE;
    std::memset(out, 0, sizeof(*out));
    out->tag = "r2d.mtp.e4m3.g128";
    out->dtype = RAD_F8E4M3;
    out->rank = 2;
    out->shape[0] = g.rows;
    out->shape[1] = stride;
    out->align = 16;
    out->bytes = g.rows * stride;
    return RAD_OK;
}

}  /* namespace */

extern "C" int r2d_rad_layout_mtp_e4m3(const RadParam* p, int n_p, int operand,
                                       const RadEncoding* enc, const int* sel,
                                       const RadTensor* pl, int n, RadLayout* out) {
    MtpGeom g{};
    const int rc = mtp_geom(p, n_p, operand, &g);
    return rc != RAD_OK ? rc : mtp_enc_layout(g, enc, sel, pl, n, out);
}

extern "C" int r2d_rad_relayout_mtp_e4m3(const RadParam* p, int n_p, int operand,
                                         const RadEncoding* enc, const int* sel,
                                         const RadTensor* pl, int n, void* dst, int64_t dst_bytes) {
    MtpGeom g{};
    RadLayout L{};
    int rc = mtp_geom(p, n_p, operand, &g);
    if (rc == RAD_OK) rc = mtp_enc_layout(g, enc, sel, pl, n, &L);
    if (rc != RAD_OK) return rc;
    if (!dst || dst_bytes != L.bytes || !pl[0].data || !pl[1].data) return RAD_E_SHAPE;
    const long long stride = rad_gpu_hc8::row_bytes(g.K, g.G), ng = g.K / g.G;
    const long long used = g.K + 4 * ng;
    const uint8_t* codes = (const uint8_t*)pl[0].data;
    const float* sc = (const float*)pl[1].data;
    uint8_t* d = (uint8_t*)dst;
    for (long long r = 0; r < g.rows; ++r) {
        uint8_t* row = d + r * stride;
        std::memcpy(row, codes + r * g.K, (size_t)g.K);
        std::memcpy(row + g.K, sc + r * ng, (size_t)(4 * ng));
        if (stride > used) std::memset(row + used, 0, (size_t)(stride - used));
    }
    return RAD_OK;
}

extern "C" int r2d_rad_unrelayout_mtp_e4m3(const RadParam* p, int n_p, int operand,
                                           const RadEncoding* enc, const int* sel,
                                           const void* src, int64_t src_bytes,
                                           const RadTensor* pl, int n) {
    MtpGeom g{};
    RadLayout L{};
    int rc = mtp_geom(p, n_p, operand, &g);
    if (rc == RAD_OK) rc = mtp_enc_layout(g, enc, sel, pl, n, &L);
    if (rc != RAD_OK) return rc;
    if (n < 2 || src_bytes != L.bytes || !pl[0].data || !pl[1].data) return RAD_E_SHAPE;
    const long long stride = rad_gpu_hc8::row_bytes(g.K, g.G), ng = g.K / g.G;
    const uint8_t* s = (const uint8_t*)src;
    for (long long r = 0; r < g.rows; ++r) {
        std::memcpy((uint8_t*)pl[0].data + r * g.K, s + r * stride, (size_t)g.K);
        std::memcpy((float*)pl[1].data + r * ng, s + r * stride + g.K, (size_t)(4 * ng));
    }
    return RAD_OK;
}
