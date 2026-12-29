// : ExpertCache::set_layer_quotas / layer_slot_range / layer_quota / quota_spare - an uneven quota
// applied to a real cache, each layer confined to its own range.  Needs a CUDA device (the arena is a device
// allocation); without one it skips, like the per-layer admission test does.  The planner itself is CPU
// only and has its own test (src/core/expert_quota_test.cpp).
#include "strata/core/expert_cache.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <string>
#include <vector>

namespace {
int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++fails;
    }
}
}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::puts("no CUDA device: skipped");
        return 77;
    }
    std::string err;
    strata::core::ExpertCache cache;
    if (!cache.open(12, 3, 8, 1024, err)) {
        std::fprintf(stderr, "open: %s\n", err.c_str());
        return 1;
    }
    cache.set_per_layer_admission(true);
    // An uneven quota: layer 0 gets 8 of the 12 slots, layer 1 gets 3, layer 2 gets 1.
    const std::vector<int64_t> quota = {8, 3, 1};
    check(cache.set_layer_quotas(quota, err), "an uneven quota is accepted");
    int64_t lo = 0, hi = 0;
    cache.layer_slot_range(0, lo, hi);
    check(lo == 0 && hi == 8, "layer 0's range follows the quota");
    cache.layer_slot_range(1, lo, hi);
    check(lo == 8 && hi == 11, "layer 1 starts where layer 0 ends");
    cache.layer_slot_range(2, lo, hi);
    check(lo == 11 && hi == 12, "the last layer ends at the arena's end");
    check(cache.layer_quota(0) == 8 && cache.layer_quota(2) == 1, "layer_quota reads the list");
    // Layer 0 fills its 8 slots (of its 8 experts) and the 9th is refused, never another layer's slot.
    for (int64_t e = 0; e < 8; ++e) check(cache.admit(0, e) == (int32_t) e, "layer 0 admits inside its range");
    check(cache.admit(0, 8) == strata::core::kNotResident, "layer 0 stops at its quota");
    check(cache.slot_of(0, 8) == strata::core::kNotResident, "and keeps nothing of the refused expert");
    check(cache.admit(2, 0) == 11, "layer 2's only slot is its own");
    check(cache.admit(2, 1) == strata::core::kNotResident, "layer 2 stops at one slot");
    check(cache.admit(0, 3) == 3, "an admitted expert returns its slot");
    check(cache.quota_spare() == 3, "quota_spare counts layer 1's unused slots");
    check(cache.resident() == 9, "resident counts the admitted slots");
    // Bad lists are refused and leave the current quota in place.
    check(!cache.set_layer_quotas({1, 2}, err), "a list of the wrong length is refused");
    check(!cache.set_layer_quotas({-1, 5, 8}, err), "a negative quota is refused");
    check(!cache.set_layer_quotas({4, 4, 3}, err), "a list that does not cover the arena is refused");
    check(cache.layer_quota(0) == 8, "a refused list changes nothing");
    check(cache.set_layer_quotas({}, err), "an empty list goes back to the even split");
    cache.layer_slot_range(0, lo, hi);
    check(lo == 0 && hi == 4, "the even split again: 4 slots per layer");

    std::printf("expert cache quota: %d failures\n", fails);
    return fails == 0 ? 0 : 1;
}
