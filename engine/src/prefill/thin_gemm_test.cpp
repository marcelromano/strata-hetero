// thin_gemm_test: CPU/host contract test of the opt-in thin GEMM port (include/strata/prefill/thin_gemm.hpp).
// Covers env activation, thin_fits / bf16_multi eligibility, tile ownership, swizzle bijectivity, and parity of the
// host kernel oracle (1..3 segments, BF16 and FP16, beta 0/1, ragged T/N) against an independent double reference.
// It does not require a GPU; sm_86 compile/execution of thin_kernel is a separate gate (PENDENTE_GPU).
#include "strata/prefill/thin_gemm.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace strata::prefill::thin_gemm;

static int g_fail = 0;
static void expect(bool ok, const char* what) {
    if (!ok) { ++g_fail; std::fprintf(stderr, "FAIL: %s\n", what); }
}

struct Buf16 {
    std::vector<uint64_t> s;
    uint16_t* p;
    explicit Buf16(size_t n16) : s((n16 + 15) / 4 + 4, 0), p(reinterpret_cast<uint16_t*>(s.data())) {
        if ((reinterpret_cast<uintptr_t>(p) & 15) != 0) p += 8;
    }
};

static uint16_t rnd16(uint64_t& state, bool f16) {
    state = state * 6364136223846793005ull + 1442695040888963407ull;
    const uint32_t bits = uint32_t(state >> 32);
    if (!f16) {
        // BF16 with exponent around 1.0 and mantissa variation, both signs.
        return uint16_t(((bits >> 16) & 0x8000u) | (0x3f00u | ((bits >> 8) & 0x7fu)));
    }
    // FP16 around 1.0 (0x3c00), both signs.
    return uint16_t(((bits >> 16) & 0x8000u) | (0x3c00u | ((bits >> 6) & 0x3ffu)));
}

static float ref_decode(uint16_t bits, bool f16) {
    if (!f16) {
        uint32_t u = uint32_t(bits) << 16;
        float v; std::memcpy(&v, &u, sizeof v); return v;
    }
    const int s = (bits >> 15) ? -1 : 1;
    const int e = (bits >> 10) & 31, m = bits & 1023;
    if (e == 0) return float(s) * std::ldexp(float(m), -24);
    if (e == 31) return float(s) * (m ? 0.0f / 0.0f : 1.0f / 0.0f);
    return float(s) * std::ldexp(float(1024 + m), e - 25);
}

static void check_segment_parity(bool f16, const uint16_t* X, int64_t T, const Seg& s,
                                 int64_t K, float beta, const float* got, const float* one, const char* label) {
    float max_err = 0.0f, max_sum = 0.0f;
    for (int64_t t = 0; t < T; ++t)
        for (int n = 0; n < s.N; ++n) {
            const size_t i = size_t(t) * s.ldy + n;
            double acc = beta != 0.0f ? double(0.125f * float((t + n) & 7)) : 0.0;
            double sum_abs = 0.0;
            for (int64_t k = 0; k < K; ++k) {
                const double a = double(ref_decode(X[t * K + k], f16));
                const double b = double(ref_decode(s.W[n * K + k], f16));
                acc += a * b;
                sum_abs += std::abs(a * b);
            }
            const float err = std::abs(got[i] - float(acc));
            if (err > max_err) max_err = err;
            if (float(sum_abs) > max_sum) max_sum = float(sum_abs);
            if (got[i] != one[i]) {
                std::fprintf(stderr, "FAIL: %s: multi vs single launch differs at (%lld,%d)\n", label,
                             (long long) t, n);
                ++g_fail;
                return;
            }
        }
    const float tol = 4.0f * float(K) * 1.1920929e-7f * max_sum + 1e-4f;
    expect(max_err <= tol, label);
    if (max_err > tol)
        std::fprintf(stderr, "  %s: max_err=%g tol=%g\n", label, max_err, tol);
}

static void check(bool f16) {
    const char* kind = f16 ? "f16" : "bf16";
    const int64_t T = 71, K = 192;   // ragged T, KT = 3 stages
    const int N[3] = {64, 128, 32};
    const int64_t ldy[3] = {64, 136, 32};
    uint64_t st = f16 ? 0x123456789abcdef0ull : 0xfedcba9876543210ull;
    Buf16 X(size_t(T) * K);
    for (size_t i = 0; i < size_t(T) * K; ++i) X.p[i] = rnd16(st, f16);
    Buf16 W[3] = {Buf16(size_t(N[0]) * K), Buf16(size_t(N[1]) * K), Buf16(size_t(N[2]) * K)};
    for (int s = 0; s < 3; ++s)
        for (size_t i = 0; i < size_t(N[s]) * K; ++i) W[s].p[i] = rnd16(st, f16);

    for (float beta : {0.0f, 1.0f}) {
        std::vector<float> Y[3], single[3];
        Seg segs[3];
        for (int i = 0; i < 3; ++i) {
            Y[i].assign(size_t(T) * ldy[i], 0.0f);
            single[i].assign(size_t(T) * ldy[i], 0.0f);
            for (int64_t t = 0; t < T; ++t)
                for (int n = 0; n < N[i]; ++n) {
                    const float init = beta != 0.0f ? 0.125f * float((t + n) & 7) : 0.0f;
                    Y[i][t * ldy[i] + n] = init;
                    single[i][t * ldy[i] + n] = init;
                }
            segs[i] = {W[i].p, Y[i].data(), N[i], ldy[i]};
        }
        char label[128];
        std::snprintf(label, sizeof label, "%s multi(64,128,32) T=71 K=192 beta=%.0f eligibility", kind, beta);
        expect(multi_fits(X.p, segs, 3, K), label);
        oracle_multi(f16, X.p, segs, 3, T, K, beta);
        for (int i = 0; i < 3; ++i) {
            Seg one = segs[i]; one.Y = single[i].data();
            oracle_single(f16, X.p, one.W, one.Y, T, one.N, K, one.ldy, beta);
            std::snprintf(label, sizeof label, "%s segment %d beta=%.0f oracle parity", kind, i, beta);
            check_segment_parity(f16, X.p, T, segs[i], K, beta, Y[i].data(), single[i].data(), label);
        }
    }
}

int main() {
    expect(!enabled(nullptr), "STRATA_PF_THIN_GEMM unset: off by default");
    expect(!enabled(""), "STRATA_PF_THIN_GEMM empty: off");
    expect(!enabled("0"), "STRATA_PF_THIN_GEMM=0: off");
    expect(!enabled("2"), "STRATA_PF_THIN_GEMM=2: off");
    expect(enabled("1"), "STRATA_PF_THIN_GEMM=1: on");
    expect(swizzle_is_bijection(), "thin_at is a bijection of a 64x64 tile");

    alignas(16) uint16_t xbuf[64 * 64] = {}, wbuf[257 * 64] = {};
    const uint16_t* X = xbuf;
    expect(fits(X, wbuf, 256, 64, 0.0f), "fits: N=256 K=64 beta=0");
    expect(fits(X, wbuf, 1, 128, 1.0f), "fits: N=1 K=128 beta=1");
    expect(!fits(X, wbuf, 0, 64, 0.0f), "fits rejects N=0");
    expect(!fits(X, wbuf, 257, 64, 0.0f), "fits rejects N=257");
    expect(!fits(X, wbuf, 64, 63, 0.0f), "fits rejects K%64 != 0");
    expect(!fits(X, wbuf, 64, 0, 0.0f), "fits rejects K=0");
    expect(!fits(X, wbuf, 64, 64, 0.5f), "fits rejects beta=0.5");
    expect(!fits(X + 1, wbuf, 64, 64, 0.0f), "fits rejects 2-byte aligned X");
    expect(!fits(X, wbuf + 1, 64, 64, 0.0f), "fits rejects 2-byte aligned W");
    expect(!fits(nullptr, wbuf, 64, 64, 0.0f), "fits rejects null X");

    float y0[64], y1[64], y2[64];
    Seg s[3] = {{wbuf, y0, 64, 64}, {wbuf, y1, 128, 136}, {wbuf, y2, 32, 32}};
    expect(multi_fits(X, s, 1, 64), "multi_fits: 1 segment");
    expect(multi_fits(X, s, 3, 128), "multi_fits: 3 segments");
    expect(!multi_fits(X, s, 0, 64), "multi_fits rejects n=0");
    expect(!multi_fits(X, s, 4, 64), "multi_fits rejects n=4");
    expect(!multi_fits(X, s, 3, 63), "multi_fits rejects K%64 != 0");
    Seg bad = s[1]; bad.ldy = 64;   // < N=128
    Seg sb[3] = {s[0], bad, s[2]};
    expect(!multi_fits(X, sb, 3, 64), "multi_fits rejects ldy < N");

    const Plan p = plan(s, 3);
    expect(p.tile0[0] == 0 && p.tile0[1] == 1 && p.tile0[2] == 3 && p.tile0[3] == 4,
           "plan tile0 for N=(64,128,32)");
    expect(seg_for_tile(p, 0) == 0 && seg_for_tile(p, 1) == 1 && seg_for_tile(p, 2) == 1 &&
           seg_for_tile(p, 3) == 2, "seg_for_tile dispatches every tile to its owner");

    //  : proof-of-path marker is emitted once with the opt-in on, silent on later launches.
    FILE* f = std::tmpfile();
    expect(f != nullptr, "tmpfile for marker capture");
    if (f) {
        report_launch_once("bf16_multi", f);
        report_launch_once("thin_kernel", f);
        std::rewind(f);
        char line[512] = {};
        expect(std::fgets(line, sizeof line, f) != nullptr, "thin_gemm marker line written");
        expect(std::strstr(line, "strata pf: thin_gemm=1") != nullptr &&
               std::strstr(line, "bf16_multi") != nullptr, "thin_gemm marker names the opt-in and the path");
        expect(std::fgets(line, sizeof line, f) == nullptr, "thin_gemm marker emitted only once");
        std::fclose(f);
    }

    check(false);
    check(true);

    if (g_fail) { std::fprintf(stderr, "thin_gemm_test: %d failure(s)\n", g_fail); return 1; }
    std::printf("thin_gemm_test: OK\n");
    return 0;
}
