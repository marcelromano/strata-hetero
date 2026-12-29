// include/strata/program/solo_noborrow.hpp - STRATA_SOLO_NOBORROW: AUTO NO-BORROW for one user on the native pack ( ).
//
// AUTO NO-BORROW (0.2.10, generate.cpp) gives the prompt path its own buffers instead of a loan of expert-cache slots when the
// card holds every expert of the profile and still has room for the buffers.  It covers --batch >= 2 (Linux), the .strata Q4S solo
// route and GB10.  The single-user --serve on the native pack (--pack + --native, the Qwen4 cell on the RTX 3090) was left with the
// loan: 1,699 slots (1.87 GiB) lent per prompt and copied back from the host arena after it, while ~5.3 GiB of VRAM stayed free.
// The opt-in extends the rule to that case: the same arithmetic (the chunk, the kernels and the cache are unchanged; only where the
// prompt buffers live), so the output is expected bit-identical, and the time of the refill leaves the prompt.
//
// STRATA_SOLO_NOBORROW=1 asks for it; unset, empty or any other value keeps the loan (the default, byte-identical behaviour).
// The fit check, STRATA_AUTO_NOBORROW=0 and STRATA_PREFILL_BORROW=1 stay as they are for the other cases.  Pure: no GPU.
#pragma once

#include <cstdint>

namespace strata::program {

/// Whether the opt-in asks for the solo rule: --serve, one user (no --batch slots), not the Q4S route (its own rule covers it).
inline bool solo_noborrow_wanted(const char* env, bool serve, int batch, bool q4s_solo) {
    if (env == nullptr || env[0] != '1' || env[1] != '\0') return false;
    return serve && batch < 2 && !q4s_solo;
}

/// The free VRAM the solo rule keeps beside the own buffers: STRATA_SOLO_NOBORROW_KEEP_MIB=<MiB> (0..65536), else the rule's
/// own keep (3072 MiB on the stock path).  The Qwen4 cell (RTX 3090, 262144 context) has 4,882 MiB beside the reserve and the
/// buffers take 2,036: the stock 3,072 refuses, while the cell's own VRAM criterion is >= 1,024 MiB free at the peak.
inline int64_t solo_noborrow_keep_mib(const char* env, int64_t stock_keep_mib) {
    if (env == nullptr || env[0] == '\0') return stock_keep_mib;
    int64_t v = 0;
    for (const char* c = env; *c; ++c) {
        if (*c < '0' || *c > '9') return stock_keep_mib;
        v = v * 10 + (*c - '0');
        if (v > 65536) return stock_keep_mib;
    }
    return v;
}

/// The per-request evidence: the slots the prompt path lent (and the refill copied back) since the last request line.
struct LoanCounter {
    int64_t request_slots = 0;
    int64_t session_slots = 0;
    int64_t session_refills = 0;
    void refilled(int64_t slots) {
        if (slots <= 0) return;
        request_slots += slots;
        session_slots += slots;
        ++session_refills;
    }
    int64_t take_request() {
        const int64_t v = request_slots;
        request_slots = 0;
        return v;
    }
};

}  // namespace strata::program
