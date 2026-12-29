// include/strata/core/decode_warmup.hpp - the shapes a decode warm-up runs, decided on the host.
//
// The first run of a decode/verify shape builds its graph or pipeline (CUDA/HIP: a capture and instantiation; Metal:
// the first execution).  Strata's window warm-up (generate.cpp, STRATA_WINDOW_WARM) already runs one dummy window per
// allowed width, but only on the SOLO path (o.batch <= 0): a --batch server pays the first capture of a width inside
// its first request's window.  The fork's common_decode_warmup (t2726) warms verify shapes 2..5 and then N one-token
// steps; this header is that rule, kept backend-free so a CPU test can hold it:
//
//   * the verify shapes are 2..min(5, --spec, widest allowed), capped by the rows one window can hold;
//   * the one-token steps are STRATA_DECODE_WARMUP (default 8, 0 = off) - a kill switch;
//   * STRATA_WINDOW_WARM=0 turns the whole warm-up off, and a width whose graph found no VRAM is skipped by the caller.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace strata::core {

/// The verify shapes a decode warm-up runs, ascending, as a bit set over widths 1..63 (bit t = width t).
/// `spec` is --spec (the widest window), `size_mask` the policy's allowed widths (lookup_size_mask, bit t = width
/// t for t < 64), `max_rows` the rows one window can hold.  Width 1 is always warmed when the warm-up is on (it is
/// the plain decode); widths 2..min(5, spec) only when the policy allows them and they fit.
inline uint64_t decode_warmup_shapes(int spec, uint64_t size_mask, int max_rows) {
    uint64_t out = 1ull << 1;   // width 1: the plain decode
    const int hi = spec < 5 ? spec : 5;
    for (int t = 2; t <= hi; ++t) {
        if (!((size_mask >> t) & 1u)) continue;
        if (max_rows > 0 && t > max_rows) continue;
        out |= 1ull << t;
    }
    return out;
}

/// The shapes above, ascending, for a caller that iterates them.
inline int decode_warmup_next(uint64_t shapes, int after) {
    for (int t = after + 1 > 1 ? after + 1 : 1; t < 64; ++t)
        if ((shapes >> t) & 1u) return t;
    return 0;
}

/// The one-token warm-up steps: STRATA_DECODE_WARMUP (strict decimal; unset = 8; 0 = off; capped at 64).
inline int decode_warmup_steps(const char* steps_env, const char* warm_env) {
    // STRATA_WINDOW_WARM=0 is the master switch (the same variable the solo warm-up reads)
    if (warm_env != nullptr && warm_env[0] == '0' && warm_env[1] == '\0') return 0;
    if (steps_env == nullptr) return 8;
    char* end = nullptr;
    const long v = std::strtol(steps_env, &end, 10);
    if (end == steps_env || *end != '\0' || v < 0) return 8;   // not a whole number: the default
    return (int) (v > 64 ? 64 : v);
}

/// Whether the batch path should warm its decode shapes: on unless the master switch is off.
inline bool decode_warmup_on(const char* warm_env) {
    return !(warm_env != nullptr && warm_env[0] == '0' && warm_env[1] == '\0');
}

/// The session resets a batch decode warm-up owes after running a layout: one (sessions, stream) pair per
/// stage, each stage's own slots on its own device's stream.  The warm-up runs the rows through every stage
/// (run_slot_rows recurses), so every stage's slot session holds the warm-up's state: zeroing only the first
/// stage's would leave it in the others, and the first real request would read it.
struct DecodeWarmReset {
    int stage;        ///< 0 = the main session's device, else stage - 1
    int slot;         ///< the slot session (index into that stage's slot sessions)
    void* stream;     ///< that stage's stream
};

inline std::vector<DecodeWarmReset> decode_warmup_resets(int n_stages, const int* rows, int n) {
    std::vector<DecodeWarmReset> out;
    for (int k = 0; k < n_stages; ++k)
        for (int t = 0; t < n; ++t) out.push_back(DecodeWarmReset{k, rows[t], nullptr});
    return out;
}

}  // namespace strata::core
