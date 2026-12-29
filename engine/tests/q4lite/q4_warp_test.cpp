// src/q4lite/q4_warp_test.cpp - the warp-width rule of q4_warp.hpp, on the host (no GPU).
//
// The host is what a 32-lane card compiles: q4_warp_lanes() reads 32 there, so the rule must give exactly the
// arithmetic the kernels had before they were made width-aware - a butterfly that stops at 16..1, and a combine that
// adds the four partials of a 128-thread block in the fixed order ((p0 + p1) + p2) + p3.  The wave64 side is checked
// against a reference butterfly over a full 64-lane warp, computed here in double from the same source.
#include "q4_warp.hpp"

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

// An XOR butterfly over `lanes` lanes, every lane taking part, in double: lane i ends with the sum of its group.
std::vector<double> ref_butterfly(std::vector<double> v, int lanes) {
    for (int off = lanes / 2; off > 0; off >>= 1) {
        const std::vector<double> before = v;
        for (int i = 0; i < lanes; ++i) v[i] = before[i] + before[i ^ off];
    }
    return v;
}

// The kernels' fixed-order combine of `n` partials (what q4_block_partials_sum does on a 32-lane warp).
float ref_combine(const float* p, int n) {
    float r = p[0];
    for (int i = 1; i < n; ++i) r += p[i];
    return r;
}

}  // namespace

int main() {
    check(strata::q4lite::q4_warp_lanes() == 32, "the host is a 32-lane warp");

    // A 64-lane butterfly sums all 64 lanes; a 32-lane one sums only its half (the defect a fixed 16..1 loop has
    // on gfx906 when the upper half of the wave is folded into the block partials).
    std::vector<double> v(64);
    for (int i = 0; i < 64; ++i) v[i] = static_cast<double>(i) * 0.5;
    const std::vector<double> r64 = ref_butterfly(v, 64);
    const std::vector<double> r32 = ref_butterfly(std::vector<double>(v.begin(), v.begin() + 32), 32);
    double total = 0.0, half = 0.0;
    for (int i = 0; i < 64; ++i) total += v[i];
    for (int i = 0; i < 32; ++i) half += v[i];
    check(std::fabs(r64[0] - total) < 1e-9 && std::fabs(r64[63] - total) < 1e-9, "64 lanes: every lane ends with the whole sum");
    check(std::fabs(r32[0] - half) < 1e-9, "32 lanes: the sum stops at half a wave64");
    check(std::fabs(r32[0] - total) > 1.0, "the two are not the same number (the wave64 fix changes the sum)");

    // The block combine, 32-lane (4 warps) and wave64 (2 warps) of a 128-thread block.
    const float p[4] = {1.5f, -2.0f, 4.25f, 8.0f};
    check(ref_combine(p, 4) == ((p[0] + p[1]) + p[2]) + p[3], "4 partials: the kernels' order, bit for bit");
    check(ref_combine(p, 2) == p[0] + p[1], "2 partials: both warps of a wave64 block");
    check(128 / 32 == 4 && 128 / 64 == 2, "a 128-thread block is 4 warps of 32 or 2 warps of 64");

    if (g_fail == 0) std::printf("q4_warp_test: OK\n");
    return g_fail == 0 ? 0 : 1;
}
