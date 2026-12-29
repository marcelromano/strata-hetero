// include/strata/core/rdna23_fatbin_select.hpp - pure selector for the opt-in
// STRATA_RDNA23_FATBIN switch of a gfx906;gfx1100 HIP fatbin.
//
// Default OFF: STRATA_RDNA23_FATBIN unset or anything other than exactly "1"
// returns false.  When it is "1", the RDNA23/q4_opt preset is allowed only on a
// HIP build whose compiled arch list contains gfx1100 and whose runtime device
// reports gfx1100.  gfx906, CUDA and null/empty strings are refused.
#pragma once

#include <cstddef>
#include <cstring>

namespace strata::core {

/// STRATA_RDNA23_FATBIN=1 (exact match; unset/"0" is OFF).
inline bool rdna23_fatbin_flag_enabled(const char* flag) noexcept {
    return flag != nullptr && std::strcmp(flag, "1") == 0;
}

/// Does `arch` name `want` (allowing a target-feature suffix such as ":xnack-")?
inline bool rdna23_fatbin_arch_matches(const char* arch, const char* want) noexcept {
    if (arch == nullptr || want == nullptr || want[0] == '\0') return false;
    const size_t n = std::strlen(want);
    if (std::strncmp(arch, want, n) != 0) return false;
    const char next = arch[n];
    return next == '\0' || next == ':';
}

/// Does the compiled arch list (comma/semicolon/space separated) contain `want` as an exact token?
inline bool rdna23_fatbin_has_arch(const char* compiled_archs, const char* want) noexcept {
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
/// gfx1100 and gfx1100 compiled into the fatbin.
inline bool rdna23_fatbin_select(const char* flag, bool hip_build,
                                 const char* device_arch,
                                 const char* compiled_archs) noexcept {
    return hip_build && rdna23_fatbin_flag_enabled(flag) &&
           rdna23_fatbin_arch_matches(device_arch, "gfx1100") &&
           rdna23_fatbin_has_arch(compiled_archs, "gfx1100");
}

}  // namespace strata::core
