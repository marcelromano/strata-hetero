// include/strata/core/dflash2_glimmer_plan.hpp - pure policy and telemetry helpers for the
// opt-in DFlash-2 Glimmer integration (, STRATA_DFLASH2_GLIMMER=1, default OFF).
//
// The existing Glimmer engine already loads a DFlash-2 drafter when --draft is passed.  This
// base layer only gates the new  observable surface and control policy:
//   * STRATA_DFLASH2_GLIMMER: unset/empty/another value = off, leading '1' = on (repository
//     switch convention).  OFF leaves every existing default path and output unchanged.
//   * draft_k validation for the four widths the engine supports (4, 7, 8, 15), with the
//     engine's existing fallback to 15 for an invalid value.
//   * suffix draft policy (--suffix-draft 0 turns the suffix lookahead off for a pure
//     DFlash-2 control run; any value > 0 keeps it on).  The option is only recognized
//     with the flag ON; OFF preserves the legacy unknown-argument handling and suffix
//     auto mode.
//   * the Qwen4-parity acceptance summary "drafts accepted X of Y (Z%)" with an integer
//     rounded percentage and 0% when nothing was offered.
//
// Pure header: no GPU headers and no environment reads (callers pass the switch text).
#pragma once

#include <cstdint>
#include <cstdio>
#include <string>

namespace strata::core::dflash2_glimmer {

/// Environment switch that enables the  Glimmer DFlash-2 base telemetry/control layer.
inline constexpr const char* kFlagName = "STRATA_DFLASH2_GLIMMER";
/// Default and fallback number of proposals verified per DFlash-2 round.
inline constexpr int kDefaultDraftK = 15;

/// STRATA_DFLASH2_GLIMMER: default OFF; only a leading '1' turns it on.
inline bool flag_on(const char* value) noexcept {
    return value != nullptr && value[0] == '1';
}

/// The Glimmer engine accepts exactly the four --draft-k widths below (block_size is 16, so
/// K + 1 <= 16 for K in {4, 7, 8, 15}).
inline bool draft_k_valid(int draft_k) noexcept {
    return draft_k == 4 || draft_k == 7 || draft_k == 8 || draft_k == 15;
}

/// Invalid --draft-k values fall back to the engine's existing default of 15.
inline int normalize_draft_k(int draft_k) noexcept {
    return draft_k_valid(draft_k) ? draft_k : kDefaultDraftK;
}

/// --suffix-draft N: 0 disables suffix lookahead (pure DFlash-2 control); > 0 keeps it enabled.
inline bool suffix_draft_enabled(int suffix_draft) noexcept {
    return suffix_draft > 0;
}

/// --suffix-draft is a recognized CLI control only while the  flag is ON.
inline bool suffix_draft_option_enabled(const char* flag_value) noexcept {
    return flag_on(flag_value);
}

/// Apply --suffix-draft N to an engine suffix_mode value.  Returns false when the flag is
/// OFF, leaving suffix_mode untouched so the caller keeps the legacy unknown-argument path.
inline bool apply_suffix_draft_option(const char* flag_value, int suffix_draft,
                                      int& suffix_mode) noexcept {
    if (!suffix_draft_option_enabled(flag_value)) return false;
    suffix_mode = suffix_draft_enabled(suffix_draft) ? 1 : 0;
    return true;
}

/// Integer acceptance percentage, rounded half up; 0 of 0 is 0%.  Uses a wide intermediate
/// so counter pairs near INT_MAX cannot overflow signed int before the division.
inline int acceptance_percent(int accepted, int offered) noexcept {
    if (offered <= 0 || accepted <= 0) return 0;
    if (accepted >= offered) return 100;
    const std::int64_t numerator =
        static_cast<std::int64_t>(accepted) * 100 + static_cast<std::int64_t>(offered) / 2;
    return static_cast<int>(numerator / static_cast<std::int64_t>(offered));
}

/// One-line acceptance summary, matching the Qwen4 MTP log wording:
/// "drafts accepted X of Y (Z%)".
inline std::string format_acceptance(int accepted, int offered) {
    char buf[96];
    std::snprintf(buf, sizeof buf, "drafts accepted %d of %d (%d%%)",
                  accepted, offered, acceptance_percent(accepted, offered));
    return std::string(buf);
}

/// Whether the new telemetry line should be emitted: flag ON, a loaded drafter, and a valid
/// draft_k.  With the flag OFF this is always false, so the default CLI output is unchanged.
inline bool telemetry_enabled(const char* flag_value, bool drafter_loaded, int draft_k) noexcept {
    return flag_on(flag_value) && drafter_loaded && draft_k_valid(draft_k);
}

struct Plan {
    bool enabled = false;          ///<  observable layer enabled
    int draft_k = kDefaultDraftK;  ///< normalized width (fallback 15)
    bool suffix_enabled = true;    ///< false when --suffix-draft 0 / <= 0
};

/// Pure plan builder for a run: flag default OFF, draft_k validated, suffix controlled by
/// --suffix-draft only when the flag is ON (OFF keeps the legacy enabled suffix default).
inline Plan make_plan(const char* flag_value, int draft_k, int suffix_draft) noexcept {
    Plan p;
    const bool flag = flag_on(flag_value);
    p.enabled = flag && draft_k_valid(draft_k);
    p.draft_k = normalize_draft_k(draft_k);
    p.suffix_enabled = flag ? suffix_draft_enabled(suffix_draft) : true;
    return p;
}

}  // namespace strata::core::dflash2_glimmer
