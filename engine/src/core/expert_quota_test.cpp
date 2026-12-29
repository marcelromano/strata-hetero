// : how the expert cache's slots are split between layers - the pure planner.  CPU only: no device is
// touched (the cache that applies the quota has its own device test, expert_cache_quota_dev_test).
#include "strata/core/expert_quota.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

namespace {
int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++fails;
    }
}
int64_t total(const std::vector<int64_t>& q) {
    int64_t s = 0;
    for (const int64_t v : q) s += v;
    return s;
}
}  // namespace

int main() {
    using strata::core::plan_layer_quotas;

    // Even split when there is nothing to go by: empty weights, all-zero weights, a NaN.
    for (int mode = 0; mode < 3; ++mode) {
        std::vector<double> w((size_t) 4, mode == 1 ? 0.0 : 1.0);
        if (mode == 2) w[1] = std::nan("");
        const auto q = plan_layer_quotas(w, 10);
        check(total(q) == 10, "even split sums to the slots");
        check(q == std::vector<int64_t>({3, 3, 2, 2}), "even split is slots/n, the remainder to the first layers");
    }
    // Proportional: a hot layer gets more, a cold one keeps its minimum.
    {
        const auto q = plan_layer_quotas({90.0, 10.0, 0.0, 0.0}, 100, 1, 0);
        check(total(q) == 100, "quota sums to the slots");
        check(q[0] > q[1] && q[1] >= 1, "the hot layer gets more than the warm one, which keeps one");
        check(q[2] == 0 && q[3] == 0, "a layer that routes nothing gets nothing");
    }
    // The minimum: every routing layer gets one even when tiny, and never more than n_expert.
    {
        const auto q = plan_layer_quotas({1000.0, 1.0, 1.0}, 9, 2, 0);
        check(total(q) == 9 && q[1] >= 2 && q[2] >= 2, "the minimum per routing layer");
        const auto capped = plan_layer_quotas({1.0, 1.0}, 10, 1, 3);
        check(capped[0] <= 3 && capped[1] <= 3, "a layer cannot hold more experts than it has");
    }
    // Deterministic, and the slots are all given out (no silent loss).
    for (int64_t slots = 1; slots <= 64; ++slots) {
        const std::vector<double> w = {3.0, 1.0, 4.0, 1.0, 5.0};
        const auto a = plan_layer_quotas(w, slots, 1, 0);
        const auto b = plan_layer_quotas(w, slots, 1, 0);
        check(a == b, "the same input gives the same quota");
        check(total(a) == slots, "every slot is assigned");
    }
    // Degenerate inputs: no layers or negative slots -> empty; slots < layers*min still sums.
    check(plan_layer_quotas({}, 10).empty(), "no layers, no quota");
    check(plan_layer_quotas({1.0, 1.0}, -1).empty(), "negative slots, no quota");
    {
        const auto q = plan_layer_quotas({1.0, 1.0, 1.0}, 2, 1, 0);
        check(total(q) == 2, "fewer slots than layers still sums");
    }
    // More slots than the layers can hold: the excess is a spare, not handed out.
    {
        const auto q = plan_layer_quotas({1.0, 1.0}, 10, 1, 3);
        check(total(q) == 6, "the spare beyond n_layers*n_expert is not assigned");
    }

    std::printf("expert quota: %d failures\n", fails);
    return fails == 0 ? 0 : 1;
}
