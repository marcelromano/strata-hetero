// include/strata/core/expert_quota.hpp - : how the expert cache's slots are split between layers.
//
// Pure host arithmetic, no device and no CUDA: the cache (expert_cache.hpp) applies the result, and this
// header is what a CPU-only test can check.  Read expert_cache.hpp's `set_layer_quotas` for why a quota
// rather than the even split.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace strata::core {

/// How many of `slots` each layer gets, from measured routing.
///
/// `layer_weight[i]` is how much layer i routes (counts of routed (token, expert) pairs from a
/// `--dump-routing` trace, summed over the layer; a per-layer hit rate is not needed - the weight is
/// what the layer would consume).  The split is proportional to the weights and every layer with any
/// routing gets at least `min_per_layer` (clamped to what is possible, and to `n_expert` when that is
/// given: a layer cannot hold more experts than it has).  Layers with no routing get nothing beyond
/// the minimum.  The sum is exactly `slots`, unless `slots` is more than the layers can hold
/// (`n_layers * n_expert`): then the rest is left over, for the caller to keep as spare.
///
/// Ties and the rounding don't decide anything big (the remainder goes one slot at a time to the
/// largest fractional share, the lower layer first on a tie), and the function is deterministic.
/// Empty weights, a negative or NaN weight, or a zero total: the even split (`slots / n_layers` each,
/// the remainder to the first layers).  `slots < 0` or no layers: an empty result.
inline std::vector<int64_t> plan_layer_quotas(const std::vector<double>& layer_weight, int64_t slots,
                                             int64_t min_per_layer = 1, int64_t n_expert = 0) {
    const int64_t nl = (int64_t) layer_weight.size();
    if (slots < 0 || nl <= 0) return {};
    std::vector<int64_t> quota((size_t) nl, 0);
    // the even split, also the fallback: every layer slots/nl, the remainder one slot at a time from the first layers
    auto even = [&] {
        const int64_t q = slots / nl;
        const int64_t left = slots - q * nl;
        for (int64_t l = 0; l < nl; ++l) quota[(size_t) l] = q + (l < left ? 1 : 0);
    };
    double total = 0;
    bool bad = false;
    for (const double w : layer_weight) {
        if (!(w >= 0) || w == std::numeric_limits<double>::infinity()) bad = true;   // not a measurement
        total += w;
    }
    if (bad || total <= 0) { even(); return quota; }
    // the minimum first: a layer that routes at all still needs somewhere to put its hottest experts; a layer
    // that routes nothing gets none of it
    int64_t min_each = min_per_layer > 0 ? min_per_layer : 0;
    if (n_expert > 0) min_each = std::min<int64_t>(min_each, n_expert);
    min_each = std::min<int64_t>(min_each, slots / nl);
    // A quota above n_expert could never be used (a layer holds at most its own experts), so the split is made
    // inside the room the caps leave: the cap per layer, proportional to the weights, a minimum first.
    int64_t cap_total = 0;
    for (int64_t l = 0; l < nl; ++l) cap_total += layer_weight[(size_t) l] > 0 ? (n_expert > 0 ? n_expert : slots) : 0;
    const int64_t usable = n_expert > 0 ? std::min<int64_t>(slots, cap_total) : slots;
    int64_t floor_sum = 0;
    for (int64_t l = 0; l < nl; ++l) {
        if (layer_weight[(size_t) l] > 0) floor_sum += min_each;
    }
    if (floor_sum > usable) floor_sum = 0;   // the minimum does not fit the capped room: proportional only
    const int64_t rest = usable - floor_sum;
    std::vector<double> share((size_t) nl, 0.0);
    int64_t given = 0;
    for (int64_t l = 0; l < nl; ++l) {
        const double w = layer_weight[(size_t) l];
        const int64_t base = w > 0 ? min_each : 0;
        share[(size_t) l] = (double) base + (w > 0 ? (double) rest * (w / total) : 0.0);
        quota[(size_t) l] = base + (int64_t) (w > 0 ? (double) rest * (w / total) : 0.0);
        given += quota[(size_t) l];
    }
    // the rounding leftovers: the largest fractional part first
    while (given < usable) {
        int64_t best = -1;
        double best_frac = -1.0;
        for (int64_t l = 0; l < nl; ++l) {
            if (n_expert > 0 && quota[(size_t) l] >= n_expert) continue;
            const double frac = share[(size_t) l] - (double) (int64_t) share[(size_t) l];
            if (frac > best_frac) { best_frac = frac; best = l; }
        }
        if (best < 0) break;   // every layer is at n_expert: the caller keeps a spare
        ++quota[(size_t) best];
        share[(size_t) best] = (double) (int64_t) share[(size_t) best];   // no fraction left: the remainder spreads out
        ++given;
    }
    while (given > usable) {
        int64_t best = -1;
        for (int64_t l = 0; l < nl; ++l) {
            const int64_t low = layer_weight[(size_t) l] > 0 ? min_each : 0;
            if (quota[(size_t) l] <= low) continue;
            if (best < 0 || quota[(size_t) l] > quota[(size_t) best]) best = l;
        }
        if (best < 0) break;
        --quota[(size_t) best];
        --given;
    }
    return quota;
}

}  // namespace strata::core
