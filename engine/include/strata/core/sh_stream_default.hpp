// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// include/strata/core/sh_stream_default.hpp - default of the shared-expert stream fork (STRATA_SH_STREAM).
//
// The fork was added on CUDA and starts on there.  On HIP it is off by default (cross-stream event cost exceeds the
// shared expert run time; see the measurements in verify.cpp).  The native wave32 build defines STRATA_USE_HIP, and
// the wave64 gfx906 / fatbin compat build defines STRATA_HIP_GFX906 and STRATA_USE_HIP stays unset, so both have to
// be in the off guard.  An explicit STRATA_SH_STREAM=1 turns the fork on in any build, =0 turns it off.
#pragma once

namespace strata::core {

inline bool sh_stream_default_on() {
#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
    return false;
#else
    return true;
#endif
}

inline bool sh_stream_env_on(const char* v) {
    if (v) return v[0] != '0';
    return sh_stream_default_on();
}

}  // namespace strata::core
