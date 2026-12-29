// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// include/strata/core/gfx11_decode_guards.hpp - independent opt-in for gfx1100-only host paths on the
// gfx906;gfx1100 fatbin (STRATA_HIP_GFX906 + STRATA_WMMA_GFX11).
//
// Scope after review: the only new path enabled here is the verify-window HostGraphLaunch helper thread, whose
// graph kernels are compiled for gfx1100 in the fatbin.  The DFlash WMMA selector is untouched: its gfx1100
// kernel was already compiled and selected by the existing STRATA_DFLASH_WMMA / architecture-default rules, so a
// second guard would either change the default or conflate the user's value with the value injected by
// gfx11_extra.hpp.  SELECT_LONG, ATTN_V3 and ATTN_PRE75 kernels are not compiled under STRATA_HIP_GFX906 and are
// therefore not exposed by this header.
//
// The opt-in is a separate variable (STRATA_GFX11_FATBIN_OPT_IN) that architecture defaults never inject, so an
// explicit user choice is distinguishable from the architecture-injected STRATA_VERIFY_ASYNC_LAUNCH=1 /
// STRATA_DFLASH_WMMA=1 defaults.  Only exact "1" is ON; nullptr, "", "0", "false", "2", ... are OFF.  The flag
// is checked before any runtime HIP query, so the default path never queries the device.  Only gfx1100
// (optionally suffixed, e.g. "gfx1100:sramecc-:xnack-") is accepted; gfx906, other parts and CUDA are refused.
#pragma once

#include <atomic>
#include <cstdlib>

#include "strata/core/env_flag.hpp"
#include "strata/core/per_device_flag.hpp"
#include "strata/kernels/gfx_arch.hpp"

namespace strata::core {

inline constexpr const char* kGfx11FatbinOptInEnv = "STRATA_GFX11_FATBIN_OPT_IN";

/// Explicit user opt-in for the gfx11 fatbin host path: only exact "1" is ON.
inline bool gfx11_fatbin_opt_in(const char* flag_value) noexcept {
    return env_flag_is_exact_1(flag_value);
}

/// Runtime architecture for the gfx11 fatbin path: only gfx1100 (optionally suffixed).  Rejects nullptr, empty,
/// gfx906, other gfx parts and CUDA architecture names ("sm_86", ...).  `hip_runtime` must be false on CUDA.
inline bool gfx11_fatbin_arch_ok(const char* gcn_arch, bool hip_runtime = true) noexcept {
    if (!hip_runtime) return false;
    if (gcn_arch == nullptr || gcn_arch[0] == '\0') return false;
    return strata::kernels::gfx_arch_is(gcn_arch, "gfx1100");
}

/// Verify async launch on the fatbin from an already-known architecture string.
inline bool gfx11_fatbin_verify_async_enabled(const char* flag_value, const char* gcn_arch,
                                              bool hip_runtime = true) noexcept {
    if (!gfx11_fatbin_opt_in(flag_value)) return false;   // short-circuit before any runtime query
    return gfx11_fatbin_arch_ok(gcn_arch, hip_runtime);
}

/// Probe overload: `arch_probe()` is called at most once, and only after the explicit opt-in and the HIP backend
/// check pass, so the default-OFF path never queries the HIP runtime.
template <class ArchProbe>
inline bool gfx11_fatbin_verify_async_enabled(const char* flag_value, ArchProbe&& arch_probe,
                                              bool hip_runtime = true) noexcept {
    if (!gfx11_fatbin_opt_in(flag_value)) return false;
    if (!hip_runtime) return false;
    return gfx11_fatbin_arch_ok(arch_probe(), true);
}

/// Value returned by the device-property probe: the architecture string is copied into the returned object so it
/// outlives the HIP/CUDA property struct that the probe fills locally.
struct Gfx11FatbinDeviceInfo {
    bool ok = false;
    char gcn_arch[256] = {};
};

/// Per-device selector used by verify.cpp: the opt-in is checked first (no HIP query on the default path), then
/// `device_info_probe(device)` returns the device info by value and the arch is compared while that value is alive,
/// cached as a boolean once per device.  No pointer into the probe's storage escapes.
template <class DeviceInfoProbe>
inline bool gfx11_fatbin_verify_async_on_device(const char* flag_value, int device,
                                                DeviceInfoProbe&& device_info_probe) noexcept {
    if (!gfx11_fatbin_opt_in(flag_value)) return false;
    if (device < 0) return false;
    static PerDeviceFlag<> device_flags;
    return device_flags.get(device, [&](int d) {
        const Gfx11FatbinDeviceInfo info = device_info_probe(d);
        return info.ok && gfx11_fatbin_verify_async_enabled(flag_value, info.gcn_arch, true);
    });
}

/// STRATA_LAUNCH_PROBE parsing (same truthiness as verify.cpp's env_on).
inline bool gfx11_launch_probe_env_on(const char* value) noexcept {
    return value != nullptr && value[0] != '\0' && value[0] != '0';
}

/// Base STRATA_LAUNCH_PROBE window selection, independent of the HGL diagnostic guard: with the flag on, every
/// non-pre window takes an index so the first-doorbell log keeps working on the direct-launch path as in .
inline int launch_probe_window_index(bool probe_on, bool pre, std::atomic<int>& probe_count) noexcept {
    return probe_on && !pre ? probe_count.fetch_add(1) : -1;
}

/// Number of STRATA_LAUNCH_PROBE windows that participate in the probe ( cutoff).
inline constexpr int kLaunchProbeWindowLimit = 12;

/// Pure probe-window decision extracted from verify.cpp's graph launch: `index` is the counter value for a probed
/// non-pre window (-1 otherwise) and `probe_this` is true only for the first kLaunchProbeWindowLimit windows.
/// It is independent of the HGL diagnostic guard so the first-doorbell log stays active on direct launch.
struct LaunchProbeWindow {
    int index = -1;
    bool probe_this = false;

    /// The diagnostic (extra HIP query, launch-timing logs and helper thread) needs both the window and the guard.
    constexpr bool diagnostic_allowed(bool probe_allowed) const noexcept {
        return probe_this && probe_allowed;
    }

    /// The first-doorbell log at k == 0 depends only on the window decision, never on `probe_allowed` ().
    constexpr bool first_doorbell_log(int k) const noexcept {
        return probe_this && k == 0;
    }
};

/// Build verify.cpp's probe-window decision, incrementing `probe_count` only for non-pre windows with the flag on.
inline LaunchProbeWindow launch_probe_window(bool probe_on, bool pre, std::atomic<int>& probe_count) noexcept {
    const int index = launch_probe_window_index(probe_on, pre, probe_count);
    return LaunchProbeWindow{index, index >= 0 && index < kLaunchProbeWindowLimit};
}

/// Whether the STRATA_LAUNCH_PROBE diagnostic (extra HIP query, launch-timing logs and helper thread) may run for
/// this window.  On the gfx906;gfx1100 fatbin guard it belongs to the explicit opt-in HGL path, so with the opt-in
/// absent/empty, or on gfx906, direct launch performs no extra query and spawns no diagnostic thread.
inline bool gfx11_fatbin_launch_probe_allowed(bool probe_on, bool pre, bool fatbin_guard, bool use_hgl) noexcept {
    if (!probe_on || pre) return false;
    return !fatbin_guard || use_hgl;
}

/// Convenience used by the host-contract test: evaluate the real selector from the process environment.
inline bool gfx11_fatbin_verify_async_from_env(const char* gcn_arch, bool hip_runtime = true) noexcept {
    return gfx11_fatbin_verify_async_enabled(std::getenv(kGfx11FatbinOptInEnv), gcn_arch, hip_runtime);
}

}  // namespace strata::core
