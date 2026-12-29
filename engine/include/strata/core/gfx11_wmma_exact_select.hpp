// include/strata/core/gfx11_wmma_exact_select.hpp - pure selector for the
// opt-in STRATA_GFX11_WMMA_EXACT switch enabling the 0-ULP INT8 WMMA dense/MoE
// kernels on gfx1100 (RDNA3, RX 7900 XT/XTX/GRE).
//
// Default OFF: STRATA_GFX11_WMMA_EXACT unset or anything other than exactly "1"
// returns false, and the runtime entry points return before any HIP runtime
// query.  When it is "1", the exact WMMA path is allowed only on a HIP build
// whose compiled arch list contains gfx1100 and whose runtime device reports
// gfx1100.  gfx906, CUDA and null/empty strings are refused.
//
// In the gfx906;gfx1100 compatibility fatbin the dispatch and kernels are built
// when STRATA_WMMA_GFX11 is set by the build (arch list carries gfx11), while
// the device kernels are emitted only in the gfx1100 code object (the device
// guard checks __gfx11xx__/__gfx12xx__).  A gfx906-only fatbin and CUDA builds
// keep the dispatch compiled out.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(STRATA_USE_HIP) || defined(__HIPCC__) || defined(STRATA_HIP_GFX906)
#include <cuda_runtime.h>
#endif

// Host-side compiled availability of the exact WMMA dispatch/kernels.  Native
// HIP builds always carry them; the gfx906 compat fatbin only when the build
// enabled its gfx11 arch (STRATA_WMMA_GFX11).  CUDA and gfx906-only fatbins
// omit them (fail-closed: the flag can never select code that was not built).
#if (defined(__HIPCC__) || defined(STRATA_USE_HIP)) && (!defined(STRATA_HIP_GFX906) || defined(STRATA_WMMA_GFX11))
#define STRATA_GFX11_WMMA_EXACT_COMPILED 1
#else
#define STRATA_GFX11_WMMA_EXACT_COMPILED 0
#endif

// Device-pass guard: the WMMA kernels are defined only for the AMD matrix-core
// architectures that implement the intrinsics (gfx11 / gfx12).  The host pass
// always sees them (for kernel registration/launch stubs); a gfx906 device pass
// omits the definitions, so no WMMA kernel enters the gfx906 code object.
#if defined(__HIP_DEVICE_COMPILE__) && !(defined(__gfx1100__) || defined(__gfx1101__) || \
    defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
    defined(__gfx1152__) || defined(__gfx1200__) || defined(__gfx1201__))
#define STRATA_WMMA_KERNELS_ARCH_BUILT 0
#else
#define STRATA_WMMA_KERNELS_ARCH_BUILT 1
#endif

namespace strata::core {

/// STRATA_GFX11_WMMA_EXACT=1 (exact match; unset/empty/"0" is OFF).
inline bool gfx11_wmma_exact_flag_enabled(const char* flag) noexcept {
    return flag != nullptr && std::strcmp(flag, "1") == 0;
}

/// Does `arch` name `want` (allowing a target-feature suffix such as ":xnack-")?
inline bool gfx11_wmma_exact_arch_matches(const char* arch, const char* want) noexcept {
    if (arch == nullptr || want == nullptr || want[0] == '\0') return false;
    const size_t n = std::strlen(want);
    if (std::strncmp(arch, want, n) != 0) return false;
    const char next = arch[n];
    return next == '\0' || next == ':';
}

/// Does the compiled arch list (comma/semicolon/space separated) contain `want` as an exact token?
inline bool gfx11_wmma_exact_has_arch(const char* compiled_archs, const char* want) noexcept {
    if (compiled_archs == nullptr || want == nullptr || want[0] == '\0') return false;
    const size_t wn = std::strlen(want);
    size_t i = 0;
    while (compiled_archs[i] != '\0') {
        while (compiled_archs[i] == ',' || compiled_archs[i] == ';' ||
               compiled_archs[i] == ' ' || compiled_archs[i] == '\t') {
            ++i;
        }
        const size_t start = i;
        while (compiled_archs[i] != '\0' && compiled_archs[i] != ',' && compiled_archs[i] != ';' &&
               compiled_archs[i] != ' ' && compiled_archs[i] != '\t') {
            ++i;
        }
        size_t end = i;
        for (size_t j = start; j < end; ++j) {
            if (compiled_archs[j] == ':') {
                end = j;
                break;
            }
        }
        if (end - start == wn && std::memcmp(compiled_archs + start, want, wn) == 0) return true;
    }
    return false;
}

/// The complete pure rule: flag exactly "1", HIP build (not CUDA), device
/// gfx1100 and gfx1100 compiled into the binary/fatbin.  gfx906 is refused.
inline bool gfx11_wmma_exact_select(const char* flag, bool hip_build,
                                    const char* device_arch,
                                    const char* compiled_archs) noexcept {
    return hip_build && gfx11_wmma_exact_flag_enabled(flag) &&
           gfx11_wmma_exact_arch_matches(device_arch, "gfx1100") &&
           gfx11_wmma_exact_has_arch(compiled_archs, "gfx1100");
}

/// Flag read from the environment (exact "1"; default OFF).
inline bool gfx11_wmma_exact_flag_requested() noexcept {
    return gfx11_wmma_exact_flag_enabled(std::getenv("STRATA_GFX11_WMMA_EXACT"));
}

/// Arch list compiled into this binary: native HIP (STRATA_HIP_ARCHS) or the
/// gfx906;gfx1100 compatibility fatbin (STRATA_HIP_GFX906_ARCHS).
inline const char* gfx11_wmma_exact_compiled_archs() noexcept {
#if defined(STRATA_HIP_ARCHS)
    return STRATA_HIP_ARCHS;
#elif defined(STRATA_HIP_GFX906_ARCHS)
    return STRATA_HIP_GFX906_ARCHS;
#else
    return "";
#endif
}

/// Runtime per-device check.  Flag OFF short-circuits before the device cache
/// and before any HIP runtime call (zero cudaGetDeviceProperties when OFF).
inline bool gfx11_wmma_exact_active_for(int dev) noexcept {
#if STRATA_GFX11_WMMA_EXACT_COMPILED
    if (!gfx11_wmma_exact_flag_requested() || dev < 0 || dev >= 64) return false;
    static std::atomic<int> cached[64] = {};   // 0 unknown, 1 no, 2 yes
    const int st = cached[dev].load(std::memory_order_acquire);
    if (st != 0) return st == 2;
    cudaDeviceProp p{};
    bool ok = false;
    if (cudaGetDeviceProperties(&p, dev) == cudaSuccess) {
        ok = gfx11_wmma_exact_select(std::getenv("STRATA_GFX11_WMMA_EXACT"), true,
                                     p.gcnArchName, gfx11_wmma_exact_compiled_archs());
    } else {
        (void) cudaGetLastError();
    }
    cached[dev].store(ok ? 2 : 1, std::memory_order_release);
    return ok;
#else
    (void) dev;
    return false;
#endif
}

/// Current-device check.  With the flag absent/"0" this returns before
/// cudaGetDevice(), so the default path issues no HIP runtime query at all.
inline bool gfx11_wmma_exact_active() noexcept {
#if STRATA_GFX11_WMMA_EXACT_COMPILED
    if (!gfx11_wmma_exact_flag_requested()) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return gfx11_wmma_exact_active_for(dev);
#else
    return false;
#endif
}

/// True when this translation unit was built with the exact WMMA dense/MoE
/// dispatch and kernels compiled in (see STRATA_GFX11_WMMA_EXACT_COMPILED).
inline constexpr bool gfx11_wmma_exact_compiled() noexcept {
    return STRATA_GFX11_WMMA_EXACT_COMPILED != 0;
}

/// Gate/up MoE branch condition: the legacy KQP branch (kqp_amd_dec()) or the
/// gfx1100 selector.  With the flag absent/"0" gfx11_wmma_exact_active() is
/// false and the previous condition is unchanged (including on R9700/Strix).
inline bool gfx11_wmma_moe_gu_branch(bool kqp_amd_dec_active) noexcept {
    return kqp_amd_dec_active || gfx11_wmma_exact_active();
}

/// Shared MoE kernel-selection rule (gate/up and down after their shape/type
/// preconditions): the selector must be on and the capacity at the minimum.
inline bool gfx11_wmma_moe_kernel_selected(bool kqp_wmma_moe, bool shape_ok, bool type_ok,
                                           int64_t cap_entries, int min_entries) noexcept {
    return kqp_wmma_moe && shape_ok && type_ok && cap_entries >= min_entries;
}

}  // namespace strata::core
