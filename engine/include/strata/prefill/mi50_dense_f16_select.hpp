// include/strata/prefill/mi50_dense_f16_select.hpp - pure selection rule for the opt-in MI50/gfx906 dense
// GEMM FP16-in/FP16-out path (STRATA_MI50_DENSE_F16=1, default OFF).
//
// MI50 (gfx906, wave64, no WMMA/MFMA) currently runs its dense FP16 projections through hipBLAS with an
// FP32 output.  This rule selects the narrower FP16-in/FP16-out path only when the caller explicitly asks
// for it, the runtime device is gfx906, and the shape/layout fits the path.  Every other case keeps the
// existing route untouched (default OFF, RX gfx1100 ignored, CUDA ignored, unsupported shapes fall back).
// Pure header: no HIP/CUDA headers and no environment reads (the caller passes the switch text and arch).
#pragma once

#include <climits>
#include <cstdint>

#include "strata/kernels/gfx_arch.hpp"

namespace strata::prefill::mi50_dense_f16 {

inline constexpr int64_t kAlign = 8;

// STRATA_MI50_DENSE_F16: unset/empty/another value = off, "1" (leading '1', repository switch convention) = on.
inline bool flag_on(const char* value) noexcept {
    return value != nullptr && value[0] == '1';
}

// Exclusive gfx906 selector: gfx1100/gfx11xx and every other architecture are refused.
inline bool arch_supported(const char* gcn_arch) noexcept {
    return strata::kernels::gfx_arch_is(gcn_arch, "gfx906");
}

// Alignment/layout contract of the FP16-output path: dimensions and row stride are multiples of 8 elements
// (16 bytes), row stride covers N, and 2*ldy fits hipBLAS int arguments.
inline bool shape_ok(int64_t T, int64_t N, int64_t K, int64_t ldy) noexcept {
    if (T <= 0 || N <= 0 || K <= 0) return false;
    const int64_t stride = ldy > 0 ? ldy : N;
    if (stride < N) return false;
    if ((N & (kAlign - 1)) != 0 || (K & (kAlign - 1)) != 0 || (stride & (kAlign - 1)) != 0) return false;
    if (T > INT_MAX || N > INT_MAX || K > INT_MAX || stride > INT_MAX / 2) return false;
    return true;
}

// Full runtime decision: HIP backend only, flag on, runtime arch gfx906, beta == 0 (the FP16-output path
// writes Y directly and cannot accumulate an existing FP32 Y), and supported aligned shape.
inline bool selected(bool hip, const char* env_value, const char* gcn_arch, int64_t T, int64_t N, int64_t K,
                     int64_t ldy, float beta) noexcept {
    if (!hip) return false;
    if (!flag_on(env_value)) return false;
    if (!arch_supported(gcn_arch)) return false;
    if (beta != 0.0f) return false;
    return shape_ok(T, N, K, ldy);
}

}  // namespace strata::prefill::mi50_dense_f16
