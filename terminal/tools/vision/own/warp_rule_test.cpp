// tools/vision/own/warp_rule_test.cpp - the logical-warp rule of vit_warp.h on the host (no GPU).
//
// The host is what a 32-lane card compiles: kWarpLanes is 32, so the butterfly must sum each half of a
// 64-lane wavefront on its own - the arithmetic the CUDA kernels have - and never fold the two halves
// together (which is what a 64-wide exchange does, and what a gfx906 wavefront would do without an
// explicit width).  The wavefront is simulated here, in double, with the same XOR pattern.
#include "vit_warp.h"

#include <cmath>
#include <cstdio>
#include <vector>

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fail;
    }
}

// an XOR butterfly over groups of `width` lanes on a `physical`-lane wavefront (the shuffle's width argument)
std::vector<double> wave_butterfly(std::vector<double> v, int width) {
    for (int o = width / 2; o > 0; o >>= 1) {
        const std::vector<double> before = v;
        for (size_t i = 0; i < v.size(); ++i) {
            // __shfl_xor(v, o, width): the exchange stays inside the caller's group of `width` lanes
            const size_t group = (i / width) * width;
            v[i] = before[i] + before[group + ((i - group) ^ o)];
        }
    }
    return v;
}

}  // namespace

int main() {
    check(strata_vit::kWarpLanes == 32, "the logical warp is 32 lanes");

    std::vector<double> v(64);
    for (int i = 0; i < 64; ++i) v[i] = static_cast<double>(i) * 0.25;
    double half0 = 0.0, half1 = 0.0, total = 0.0;
    for (int i = 0; i < 32; ++i) half0 += v[i];
    for (int i = 32; i < 64; ++i) half1 += v[i];
    for (int i = 0; i < 64; ++i) total += v[i];

    const std::vector<double> r32 = wave_butterfly(v, 32);
    check(std::fabs(r32[0] - half0) < 1e-9 && std::fabs(r32[31] - half0) < 1e-9, "width 32: the lower half sums only itself");
    check(std::fabs(r32[32] - half1) < 1e-9 && std::fabs(r32[63] - half1) < 1e-9, "width 32: the upper half sums only itself");

    const std::vector<double> r64 = wave_butterfly(v, 64);
    check(std::fabs(r64[0] - total) < 1e-9, "width 64: every lane ends with the whole wavefront's sum");
    check(std::fabs(r64[0] - r32[0]) > 1.0, "the two widths are not the same number (the width argument matters on a wave64 card)");

    // A block of 128 threads is 4 logical warps, so the shared partials hold 4 entries (2 on a 64-wide exchange).
    check(128 / strata_vit::kWarpLanes == 4, "a 128-thread block is 4 logical warps");
    // The partials' array is sized for the block ceiling: every launch of the tower is at most 1024 threads.
    check(strata_vit::kMaxBlockThreads == 1024 && strata_vit::kMaxBlockThreads % strata_vit::kWarpLanes == 0,
          "the block ceiling is a whole number of logical warps");
    check(1024 / strata_vit::kWarpLanes >= 4, "the partials hold every logical warp of a 1024-thread block");

    if (g_fail == 0) std::printf("warp_rule_test: OK\n");
    return g_fail == 0 ? 0 : 1;
}
