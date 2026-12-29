// include/strata/prefill/mi50_expfused_plan.hpp - pure selection rule for the opt-in MI50/gfx906 fused
// MoE expert prefill path (STRATA_MI50_EXPFUSED=1, default OFF).
//
// The gfx906 (MI50, wave64) build is a build without llama.cpp MMQ prompt kernels: it runs the routed
// experts through the int8 dot-product kernels (native_expert_i8, whose dot product is strata_dp4a ->
// __builtin_amdgcn_sdot4 on gfx906).  This rule selects that path only when the caller explicitly asks
// for it, the runtime device is gfx906, the prefill chunk is large enough, the gate/up and down formats
// are covered and the widths are aligned.  Every other case keeps the existing route untouched
// (default OFF, RX gfx1100 ignored, CUDA ignored, unsupported dtype/shape fall back).
// Pure header: no HIP/CUDA headers and no environment reads (the caller passes the switch text and arch).
#pragma once

#include <cstdint>

#include "strata/kernels/gfx_arch.hpp"

namespace strata::prefill::mi50_expfused {

/// Prefill-only threshold: shorter chunks/decode keep the current path.
inline constexpr int64_t kMinTokens = 64;
/// Width alignment (64 values) of the covered expert blobs.
inline constexpr int64_t kAlign = 64;

/// STRATA_MI50_EXPFUSED: unset/empty/another value = off, "1" (leading '1', repository switch convention) = on.
inline bool flag_on(const char* value) noexcept {
    return value != nullptr && value[0] == '1';
}

/// Exclusive gfx906 selector: gfx1100/gfx11xx, gfx103x and every other architecture are refused.
inline bool arch_supported(const char* gcn_arch) noexcept {
    return strata::kernels::gfx_arch_is(gcn_arch, "gfx906");
}

/// Quantized expert formats covered by the sdot4/dp4a kernels:
///   Q5_1(7), Q8_0(8), Q4_K(12), Q5_K(13), Q6_K(14),
///   IQ2_XXS(16), IQ2_XS(17), IQ3_XXS(18), IQ4_NL(20), IQ3_S(21), IQ2_S(22), IQ4_XS(23), Q2_0(42).
inline bool dtype_supported(int ggml_type) noexcept {
    switch (ggml_type) {
        case 7:
        case 8:
        case 12:
        case 13:
        case 14:
        case 16:
        case 17:
        case 18:
        case 20:
        case 21:
        case 22:
        case 23:
        case 42:
            return true;
        default:
            return false;
    }
}

/// The gate/up and down formats of one layer must both be covered.
inline bool pair_supported(int gu_type, int d_type) noexcept {
    return dtype_supported(gu_type) && dtype_supported(d_type);
}

/// Width alignment of the expert blobs (K of gate/up and K of down).
inline bool k_aligned(int64_t K) noexcept {
    return K > 0 && (K % kAlign) == 0;
}

/// Prefill shape contract: T >= 64 and both widths positive multiples of 64.
inline bool shape_ok(int64_t T, int64_t K, int64_t N) noexcept {
    return T >= kMinTokens && k_aligned(K) && k_aligned(N);
}

/// Full runtime decision: HIP backend only, flag on, runtime arch gfx906, prefill chunk size,
/// supported format pair and aligned widths.
inline bool selected(bool hip, const char* env_value, const char* gcn_arch, int64_t T, int gu_type,
                     int d_type, int64_t K, int64_t N) noexcept {
    if (!hip) return false;
    if (!flag_on(env_value)) return false;
    if (!arch_supported(gcn_arch)) return false;
    if (!pair_supported(gu_type, d_type)) return false;
    return shape_ok(T, K, N);
}

}  // namespace strata::prefill::mi50_expfused
