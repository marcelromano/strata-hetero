// include/strata/prefill/stage_window.hpp - the stage's layer window: which layers a prompt path runs, and why a stage
// range is refused.
//
// `Prefill::init` (src/prefill/prefill.cpp) resolves its stage range here instead of with three ad-hoc rules, because
// the same range has four writers - the layer split's `set_stage`, the --layer-range diagnostic window, the
// NativeDense arena's own range, and the defaults - and each pair of them once disagreed:
//
//  * a --layer-range window (a single-GPU DIAGNOSTIC run, program/layer_range.hpp) reaches the prompt path as
//    `set_stage(lb, le, nullptr)`.  It is a window, not a split: there is no next stage, so the split's contract
//    ("a stage that does not end at the last layer hands its rows to `next`") does not apply to it, and it used to be
//    refused by exactly that rule;
//  * a real layer split sets `next` for every stage but the last, and its last stage ends at n_layers;
//  * a caller that set no stage at all is the whole model, so the arena's range (NativeDense::layer_range) is its
//    window - but only when the arena range is a real window (lb > 0), since a range starting at 0 changes nothing.
//
// The flag is not enough on its own: it has to reach the path that runs.  A `--serve` run builds a SECOND prompt path
// (src/program/generate.cpp: the serve block declares its own Prefill, and the generate-path one is never inited while
// serving), and the flag was set only on the generate-path path, so the serve path resolved 8:16 as "a stage that
// starts after layer 0 needs the previous stage's rows" and refused it at init.  The flag now goes to every prompt
// path a run builds (Prefill::set_window is a run-wide signal, set beside the parsed range), and the refusal names the
// window when it is what was missing.
//
// Pure: no GPU, no weights, no environment.  tests/program/stage_window_test.cpp pins the resolution and the rules.
#pragma once

#include <cstdint>
#include <string>

namespace strata::prefill::stage_window {

/// What a prompt path was told, plus the arena's range.
struct Input {
    int64_t lb = 0;            ///< stage_lb_
    int64_t le = -1;           ///< stage_le_ (-1: to the last layer)
    bool has_next = false;     ///< next_ != nullptr (a layer split's hand-off target)
    bool diagnostic = false;   ///< --layer-range is set (Prefill::set_window): the single-GPU window, not a split
    int arena_lb = -1;         ///< NativeDense::layer_range (-1: every layer)
    int arena_le = -1;
};

/// The resolved window and whether it is a diagnostic window (a partial range with no hand-off on either side).
struct Window {
    int64_t lb = 0;
    int64_t le = 0;
    bool diagnostic = false;
};

/// Resolve [lb, le).  `n_layers` is the trunk's layer count.  Never narrows a range a caller set to something other
/// than the whole model, and never invents a hand-off.
inline Window resolve(const Input& in, int64_t n_layers) {
    Window w;
    w.lb = in.lb;
    w.le = in.le < 0 ? n_layers : in.le;
    // a caller that set no stage (the whole model) and a window the arena already holds: the arena's range is the
    // stage's.  lb == 0 keeps its lb (the whole model, or 0:le, which the stage already says) but takes the arena's
    // le: the stage 0:40 with the arena 0:8 used to walk all 40 layers and fail on the first tensor layer 8 does not
    // have.
    if (w.lb == 0 && w.le == n_layers && !in.has_next && in.arena_lb >= 0 && in.arena_le > in.arena_lb &&
        in.arena_le <= n_layers) {
        w.le = in.arena_le;
        if (in.arena_lb > 0) w.lb = in.arena_lb;
    }
    // a stage that runs a part of the model with nothing before or after it is the diagnostic window (a full range is
    // not partial, and a split's first stage has `next`).
    w.diagnostic = in.diagnostic && (w.lb != 0 || w.le != n_layers);
    return w;
}

/// Why the resolved stage range cannot run, or an empty string.  `next` is required exactly when the stage does not
/// end at the last layer AND is not the diagnostic window; the window requires none (nothing consumes its rows) and a
/// stage that starts past 0 requires the rows of the stage before it (`hand_in`, a layer split's hand-off).
inline std::string check(int64_t lb, int64_t le, bool has_next, bool diagnostic, int64_t n_layers, bool has_hand_in) {
    if (lb < 0 || lb >= le || le > n_layers) return "the stage's layer range is wrong";
    if (!diagnostic && (le < n_layers) != has_next)
        return "the stage's layer range is wrong: a stage that ends before layer " + std::to_string(n_layers) +
               " needs a next stage (or is the --layer-range diagnostic window)";
    if (lb > 0 && !has_hand_in && !diagnostic)
        return "the stage's layer range is wrong: a stage that starts after layer 0 needs the previous stage's rows "
               "(or is the --layer-range diagnostic window)";
    return {};
}

} // namespace strata::prefill::stage_window
