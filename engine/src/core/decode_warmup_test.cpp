// src/core/decode_warmup_test.cpp - the shapes of the batch decode warm-up (include/strata/core/decode_warmup.hpp),
// header-only, no GPU.
#include "strata/core/decode_warmup.hpp"

#include <cstdio>
#include <initializer_list>

namespace {
int failures = 0;
void check(bool ok, const char* name) {
    std::printf("%-64s %s\n", name, ok ? "ok" : "FAIL");
    if (!ok) ++failures;
}
// exactly the widths `ts`
bool widths(uint64_t shapes, std::initializer_list<int> ts) {
    uint64_t want = 0;
    for (const int t : ts) want |= 1ull << t;
    return shapes == want;
}
}  // namespace

int main() {
    using namespace strata::core;
    const uint64_t all = ~0ull;
    // width 1 always; 2..5 only up to --spec and inside the policy's mask
    check(widths(decode_warmup_shapes(4, all, 0), {1, 2, 3, 4}), "spec 4: widths 1..4");
    check(widths(decode_warmup_shapes(8, all, 0), {1, 2, 3, 4, 5}), "spec 8: capped at 5");
    check(widths(decode_warmup_shapes(1, all, 0), {1}), "spec 1: width 1 only");
    check(widths(decode_warmup_shapes(0, all, 0), {1}), "spec 0: width 1 only");
    check(widths(decode_warmup_shapes(8, (1ull << 1) | (1ull << 4), 0), {1, 4}), "the mask drops 2, 3, 5");
    check(widths(decode_warmup_shapes(8, all, 3), {1, 2, 3}), "the row limit caps the widths");
    check(widths(decode_warmup_shapes(8, all, 1), {1}), "one row: width 1 only");
    // iteration
    check(decode_warmup_next(decode_warmup_shapes(8, all, 0), -1) == 1, "first is 1");
    check(decode_warmup_next(decode_warmup_shapes(8, all, 0), 1) == 2, "then 2");
    check(decode_warmup_next(decode_warmup_shapes(8, all, 0), 5) == 0, "then nothing");
    // the steps: default 8, the kill switch, the master switch, bad values
    check(decode_warmup_steps(nullptr, nullptr) == 8, "steps unset: 8");
    check(decode_warmup_steps("0", nullptr) == 0, "steps 0: off");
    check(decode_warmup_steps("3", nullptr) == 3, "steps 3");
    check(decode_warmup_steps("999", nullptr) == 64, "steps capped at 64");
    check(decode_warmup_steps("-2", nullptr) == 8, "negative: the default");
    check(decode_warmup_steps("x", nullptr) == 8, "not a number: the default");
    check(decode_warmup_steps("8x", nullptr) == 8, "trailing junk: the default");
    check(decode_warmup_steps("8", "0") == 0, "STRATA_WINDOW_WARM=0: no steps");
    check(decode_warmup_steps("8", "1") == 8, "STRATA_WINDOW_WARM=1: the steps");
    check(decode_warmup_on(nullptr) && decode_warmup_on("1") && !decode_warmup_on("0"), "the master switch");
    check(decode_warmup_on("00"), "only exactly \"0\" is off");
    // A2: the warm-up runs every stage, so every stage's slots are reset - not stage 0's alone
    const int rows[3] = {0, 2, 1};
    const auto one = decode_warmup_resets(1, rows, 3);
    check(one.size() == 3 && one[0].stage == 0 && one[1].slot == 2 && one[2].slot == 1,
          "one stage: its slots, in the round's order");
    const auto four = decode_warmup_resets(4, rows, 3);
    check(four.size() == 12, "four stages: every stage's slots");
    bool every = true;
    for (int k = 0; k < 4; ++k)
        for (int t = 0; t < 3; ++t) every = every && four[(size_t) (k * 3 + t)].stage == k && four[(size_t) (k * 3 + t)].slot == rows[t];
    check(every, "each stage resets the same slots it ran");
    check(decode_warmup_resets(0, rows, 0).empty(), "no rows: nothing to reset");
    if (failures) {
        std::printf("decode_warmup_test: %d failed\n", failures);
        return 1;
    }
    std::printf("decode_warmup_test: all checks passed\n");
    return 0;
}
