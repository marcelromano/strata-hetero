// src/core/vram_release_test.cpp - the release / reacquire contract of VRAM lent to another program
// (strata/core/vram_release.hpp, N4).  CPU only: the policy is arithmetic, no device.
#include "strata/core/vram_release.hpp"

#include <cstdio>

using namespace strata::core;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-76s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
constexpr int64_t MiB = 1 << 20;
constexpr int64_t G = 2 * MiB;   // the allocation granularity both sources use
}  // namespace

int main() {
    std::printf("vram_release_test\n");
    // nothing asked
    {
        const auto p = plan_vram_release(0, G, 100 * MiB, 0, 50 * MiB, 0);
        check(p.want == 0 && p.released() == 0 && p.complete(), "a zero request releases nothing");
        const auto q = plan_vram_release(-5, G, 100 * MiB, 0, 50 * MiB, 0);
        check(q.want == 0 && q.released() == 0, "a negative request releases nothing");
    }
    // the want rounds UP, each take is whole granules
    {
        const auto p = plan_vram_release(G + 1, G, 100 * MiB, 0, 0, 0);
        check(p.want == 2 * G && p.expert_bytes == 2 * G && p.complete(),
              "a want of one granule + 1 byte is two granules, taken whole from the experts");
    }
    // the floor: a source gives only what it has above it
    {
        const auto p = plan_vram_release(100 * MiB, G, 40 * MiB, 32 * MiB, 40 * MiB, 20 * MiB);
        check(p.want == 100 * MiB, "the want is not shrunk by the floors");
        check(p.expert_bytes == 8 * MiB && p.kv_bytes == 20 * MiB, "each source gives what it has above its floor");
        check(p.short_bytes() == 72 * MiB && !p.complete(), "the rest is reported short, not faked");
    }
    // a floor above the mapped bytes gives nothing
    {
        const auto p = plan_vram_release(10 * MiB, G, 4 * MiB, 8 * MiB, 4 * MiB, 4 * MiB);
        check(p.released() == 0 && p.short_bytes() == 10 * MiB, "a source at or under its floor gives nothing");
    }
    // the order: experts first is the default, kv first is the other
    {
        const auto a = plan_vram_release(20 * MiB, G, 64 * MiB, 0, 64 * MiB, 0);
        check(a.expert_bytes == 20 * MiB && a.kv_bytes == 0, "experts first: the K/V is untouched while the cache can give");
        const auto b = plan_vram_release(20 * MiB, G, 64 * MiB, 0, 64 * MiB, 0, VramGive::kv_first);
        check(b.kv_bytes == 20 * MiB && b.expert_bytes == 0, "kv first: the cache is untouched while the K/V can give");
        const auto c = plan_vram_release(80 * MiB, G, 64 * MiB, 0, 64 * MiB, 0);
        check(c.expert_bytes == 64 * MiB && c.kv_bytes == 16 * MiB && c.complete(),
              "experts first: the cache is used up, then the K/V covers the rest");
    }
    // the spare is rounded DOWN: a source with less than one granule above its floor gives nothing
    {
        const auto p = plan_vram_release(G, G, 10 * MiB + 1, 10 * MiB, 0, 0);
        check(p.expert_bytes == 0 && p.short_bytes() == G, "spare under one granule is not taken");
    }
    // a non-positive granularity: every byte counts as one
    {
        const auto p = plan_vram_release(1234, 0, 5000, 0, 5000, 0);
        check(p.want == 1234 && p.expert_bytes == 1234, "no granularity: bytes as they are");
    }
    // the loan: several releases, then the reacquire in the opposite order
    {
        VramLoan loan(G);
        const auto r1 = loan.release(20 * MiB, 64 * MiB, 0, 64 * MiB, 0);
        check(r1.expert_bytes == 20 * MiB && loan.outstanding() == 20 * MiB, "the first release is held");
        const auto r2 = loan.release(60 * MiB, 64 * MiB - 20 * MiB, 0, 64 * MiB, 0);
        check(r2.expert_bytes == 44 * MiB && r2.kv_bytes == 16 * MiB, "the second goes on to the K/V");
        check(loan.released_expert() == 64 * MiB && loan.released_kv() == 16 * MiB,
              "the loan remembers what each source gave");
        const auto b1 = loan.reacquire(10 * MiB);
        check(b1.kv_bytes == 10 * MiB && b1.expert_bytes == 0, "reacquire serves the source that gave last first");
        const auto b2 = loan.reacquire(70 * MiB);
        check(b2.kv_bytes == 6 * MiB && b2.expert_bytes == 64 * MiB,
              "then the rest of the K/V, then the cache, never more than each holds");
        check(loan.outstanding() == 0, "nothing outstanding after the full reacquire");
        const auto b3 = loan.reacquire(10 * MiB);
        check(b3.released() == 0, "no VRAM is given back twice");
    }
    // a loan that released nothing gives nothing back, and the counters say so
    {
        VramLoan loan(G);
        (void) loan.release(10 * MiB, 1 * MiB, 0, 0, 0);
        const auto b = loan.reacquire(10 * MiB);
        check(b.released() == 0 && loan.releases() == 1 && loan.reacquires() == 1,
              "a release that found nothing still counts as a round, and gives nothing back");
    }
    std::printf("vram_release_test: %s\n", g_fail == 0 ? "0 failures" : "FAILURES");
    return g_fail == 0 ? 0 : 1;
}
