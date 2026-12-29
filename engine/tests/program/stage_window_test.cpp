// tests/program/stage_window_test.cpp - the stage's layer window (include/strata/prefill/stage_window.hpp).
//
// What this locks down, from the GPU runs of the --layer-range bisection: a window such as 8:16 or 32:40 is a single
// stage with no hand-off on either side, and the layer split's contract ("ends before the last layer => has a next
// stage") used to refuse it at Prefill::init with `prefill: the stage's layer range is wrong`.  The window is the one
// case that contract must not apply to; every other combination keeps it.  The resolution is pinned too: no stage at
// all takes the arena's window, a window starting at 0 changes nothing, and a range a caller set is never narrowed.
//
// Plain asserts-style checks, no GPU and no model: builds with MSVC and GCC.
#include <cstdint>
#include <cstdio>
#include <string>

#include "strata/prefill/stage_window.hpp"

namespace sw = strata::prefill::stage_window;

static int fails = 0;
#define CHECK(x)                                                                   \
    do {                                                                           \
        if (!(x)) {                                                                \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #x);                \
            ++fails;                                                               \
        }                                                                          \
    } while (0)

static sw::Input in(int64_t lb, int64_t le, bool has_next = false, bool diagnostic = false, int arena_lb = -1,
                    int arena_le = -1) {
    sw::Input i;
    i.lb = lb;
    i.le = le;
    i.has_next = has_next;
    i.diagnostic = diagnostic;
    i.arena_lb = arena_lb;
    i.arena_le = arena_le;
    return i;
}

int main() {
    // ---- the resolution ------------------------------------------------------------------------------------------
    {
        // the CLI's default: no stage, no window -> the whole model
        const sw::Window w = sw::resolve(in(0, -1), 40);
        CHECK(w.lb == 0 && w.le == 40 && !w.diagnostic);
    }
    {
        // --layer-range 0:8: the arena holds 0:8 and the stage says nothing: the stage takes it (as before)
        const sw::Window w = sw::resolve(in(0, -1, false, true, 0, 8), 40);
        CHECK(w.lb == 0 && w.le == 8 && w.diagnostic);
    }
    {
        // --layer-range 8:16: a window that does not start at 0, set on the stage by generate.cpp itself
        const sw::Window w = sw::resolve(in(8, 16, false, true, 8, 16), 40);
        CHECK(w.lb == 8 && w.le == 16 && w.diagnostic);
    }
    {
        // --layer-range 0:8, the range the GPU run refused: the arena is 0-based, so the window starts at layer 0 and
        // the arena's range says nothing about the flag.  The flag is the signal (Prefill::set_window), and the
        // resolution keeps 0:8 as it is (the arena branch only widens, never narrows, a le below n_layers).
        const sw::Window w = sw::resolve(in(0, 8, false, true, 0, 8), 40);
        CHECK(w.lb == 0 && w.le == 8 && w.diagnostic);
    }
    {
        // an intermediate window 16:24: neither the first nor the last layer, and no hand-off on either side
        const sw::Window w = sw::resolve(in(16, 24, false, true, 16, 24), 40);
        CHECK(w.lb == 16 && w.le == 24 && w.diagnostic);
    }
    {
        // an intermediate window 32:40 (the last layer of the engine is -1 in a split; here le is the window's)
        const sw::Window w = sw::resolve(in(32, 40, false, true, 32, 40), 40);
        CHECK(w.lb == 32 && w.le == 40 && w.diagnostic);
    }
    {
        // a range a caller set is never narrowed by the arena's
        const sw::Window w = sw::resolve(in(0, 20, false, false, 8, 16), 40);
        CHECK(w.lb == 0 && w.le == 20 && !w.diagnostic);
    }
    {
        // a layer split: next set, never treated as the diagnostic window even if the range is partial
        const sw::Window w = sw::resolve(in(0, 20, true, false, 0, 20), 40);
        CHECK(w.lb == 0 && w.le == 20 && !w.diagnostic);
    }
    {
        // the whole model with no stage: the arena's 0:40 range is not a window (lb == 0) and changes nothing
        const sw::Window w = sw::resolve(in(0, -1, false, false, 0, 40), 40);
        CHECK(w.lb == 0 && w.le == 40 && !w.diagnostic);
    }

    // ---- the resolution then the check, as Prefill::init runs them (the two calls in that order) -----------------
    // init calls resolve() with {stage_lb_, stage_le_, next_ != nullptr, stage_window_flag_, arena_lb, arena_le} and
    // hands its answer to check(..., next_ != nullptr, win.diagnostic, n_layers, false).  These are generate.cpp's
    // windows - the flag set, no next stage - over the arena range the same run holds.
    for (const int64_t lb : {int64_t{0}, int64_t{8}, int64_t{16}, int64_t{24}, int64_t{32}}) {
        const int64_t le = lb + 8;
        const sw::Window w = sw::resolve(in(lb, le, false, true, (int) lb, (int) le), 40);
        CHECK(w.diagnostic);   // 0:8 included: the arena's lb == 0 is not evidence against the flag
        CHECK(sw::check(w.lb, w.le, false, w.diagnostic, 40, false).empty());
    }
    // the same windows resolved from the arena alone (the expression init used to pass as `diagnostic`): 0:8 is not
    // recognised, which is the refusal the GPU run hit.  Kept as the regression this fix answers.
    {
        const int arena_lb = 0, arena_le = 8;
        const sw::Window w = sw::resolve(in(0, 8, false, arena_lb > 0 && arena_le > arena_lb && arena_le <= 40, arena_lb, arena_le), 40);
        CHECK(!w.diagnostic);
        CHECK(!sw::check(w.lb, w.le, false, w.diagnostic, 40, false).empty());
    }

    // ---- the check -----------------------------------------------------------------------------------------------
    // 0:40, the control: the whole model, no hand-off, not a window -> accepted (and idempotent with the split rules)
    CHECK(sw::check(0, 40, false, false, 40, true).empty());
    // 0:8 / 8:16 / 16:24 / 24:32 / 32:40 as the diagnostic window: no next stage, accepted
    for (int64_t lb = 0; lb < 40; lb += 8) {
        const int64_t le = lb + 8;
        CHECK(sw::check(lb, le, false, true, 40, false).empty());
    }
    // the same ranges without the window flag keep the split's contract: a stage that ends before the last layer
    // needs a next stage (this is the refusal the GPU run hit on 8:16 .. 24:32)
    CHECK(sw::check(8, 16, false, false, 40, false) ==
          "the stage's layer range is wrong: a stage that ends before layer 40 needs a next stage (or is the --layer-range diagnostic window)");
    CHECK(sw::check(8, 16, false, false, 40, true) ==
          "the stage's layer range is wrong: a stage that ends before layer 40 needs a next stage (or is the --layer-range diagnostic window)");
    CHECK(sw::check(0, 8, true, false, 40, true).empty());     // a split's first stage: next set, no hand_in needed
    CHECK(sw::check(8, 16, true, false, 40, true).empty());    // a split's middle stage: next set and hand_in
    CHECK(!sw::check(8, 16, true, false, 40, false).empty());  // next set but no rows before it: a split hands in through hand_in
    CHECK(sw::check(32, 40, false, false, 40, true).empty());  // a split's last stage: no next, hand_in
    CHECK(sw::check(32, 40, false, false, 40, false) ==
          "the stage's layer range is wrong: a stage that starts after layer 0 needs the previous stage's rows "
          "(or is the --layer-range diagnostic window)");
    // a range that cannot be one at all
    CHECK(!sw::check(8, 8, false, true, 40, false).empty());
    CHECK(!sw::check(16, 8, false, true, 40, false).empty());
    CHECK(!sw::check(-1, 8, false, true, 40, false).empty());
    CHECK(!sw::check(0, 41, false, true, 40, false).empty());
    // a full range is the whole model whatever the flag says: it is not partial, so no window exemption is needed
    CHECK(sw::check(0, 40, false, true, 40, true).empty());

    // ---- the flag must reach the path that runs ----------------------------------------------------------------
    // --serve inits the serve block's prompt path, not the generate-path one, so a flag set only beside the
    // generate-path `set_stage` never reached the Prefill whose init refused 8:16 on the GPU.  generate.cpp now sets
    // it on both; these pin what each path's init gets, from the resolution to the check, for the 5 partial ranges and
    // the full one.  `arena` is the window the same run loads (NativeDense::set_layer_range).
    for (const int64_t lb : {int64_t{0}, int64_t{8}, int64_t{16}, int64_t{24}, int64_t{32}}) {
        const int64_t le = lb + 8;
        // the serve path: the flag set where the path is declared (v7), the stage set later in the init lambda
        const sw::Input serve = in(lb, le, false, true, (int) lb, (int) le);
        const sw::Window ws = sw::resolve(serve, 40);
        CHECK(ws.lb == lb && ws.le == le && ws.diagnostic);
        CHECK(sw::check(ws.lb, ws.le, false, ws.diagnostic, 40, false).empty());
        // ... and as it was before the fix: the flag set only on the generate path, so the serve path's init sees
        // false.  The refusal is the split's, and it names the window as the thing that would have made it legal.
        const sw::Window wn = sw::resolve(in(lb, le, false, false, (int) lb, (int) le), 40);
        CHECK(!wn.diagnostic);
        const std::string why = sw::check(wn.lb, wn.le, false, wn.diagnostic, 40, false);
        CHECK(!why.empty());
        CHECK(why.find("--layer-range diagnostic window") != std::string::npos);
        // a layer split with the same range keeps its own contract: the first stage needs only `next`, every later
        // one needs the previous stage's rows too - and the flag is not a split's to set.
        if (lb == 0) {
            CHECK(sw::check(lb, le, true, false, 40, false).empty());
        } else {
            CHECK(!sw::check(lb, le, lb + 8 < 40, false, 40, false).empty());
        }
    }
    // 0:40 with the flag: the whole model, accepted, and the arena's 0:40 changes nothing
    {
        const sw::Window w = sw::resolve(in(0, 40, false, true, 0, 40), 40);
        CHECK(w.lb == 0 && w.le == 40 && !w.diagnostic);
        CHECK(sw::check(w.lb, w.le, false, w.diagnostic, 40, false).empty());
    }

    if (fails != 0) {
        std::printf("stage_window_test: %d failure(s)\n", fails);
        return 1;
    }
    std::puts("stage_window_test: ok");
    return 0;
}
