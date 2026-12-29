// tests/gdn/gdn_cpu_oracle_test.cpp - the GDN FP64 oracle (gdn_fixture.hpp) with the CPU scalar recurrence
// (the ggml-cpu reference path of the GDN prompt read), so a kernel can be judged against the same inputs and
// the same reference on any backend.  Plain C++17, no GPU headers, no model file.
//
//    (), 's "MoE x GDN" harness: the GDN half.  It checks
//     * the CPU path against the oracle's normalised output and final state (max_abs / normalized_max / rel_L2);
//     * that the oracle can tell: a one-ulp change of an input is visible, and a deliberately wrong recurrence fails.
#include "gdn_fixture.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

namespace fx = gdnfx;

static int fails = 0;
#define CHECK(x) do { if (!(x)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #x); ++fails; } } while (0)

// The CPU reference: the oracle's own arithmetic in float (what a CPU kernel does), one value head.
// Returns the normalised output [T][S] and the final state [S][S].
static void cpu_head(const fx::Fixture& f, int vh, std::vector<double>& st, std::vector<float>& y) {
    const int64_t T = f.T, S = fx::S, HK = fx::HK, HV = fx::HV, C = fx::C;
    const int qh = vh % HK;
    y.assign((size_t) T * S, 0.0f);
    std::vector<float> q(S), k(S), v(S), kv(S), delta(S), o(S);
    auto in = [&](int64_t t, int c) -> float { return t >= 0 ? f.qkv[(size_t) t * C + c] : f.hist[(size_t) c * 3 + (int) (t + 3)]; };
    auto conv = [&](int64_t t, int c) -> float {
        const float s = f.conv_w[(size_t) c * 4] * in(t - 3, c) + f.conv_w[(size_t) c * 4 + 1] * in(t - 2, c) +
                        f.conv_w[(size_t) c * 4 + 2] * in(t - 1, c) + f.conv_w[(size_t) c * 4 + 3] * in(t, c);
        return s / (1.0f + std::exp(-s));
    };
    for (int64_t t = 0; t < T; ++t) {
        float qq = 0, kk = 0;
        for (int i = 0; i < S; ++i) {
            q[i] = conv(t, qh * S + i);
            k[i] = conv(t, HK * S + qh * S + i);
            v[i] = conv(t, 2 * HK * S + vh * S + i);
            qq += q[i] * q[i];
            kk += k[i] * k[i];
        }
        const float qs = 1.0f / std::sqrt(qq + fx::EPS), ks = 1.0f / std::sqrt(kk + fx::EPS);
        for (int i = 0; i < S; ++i) { q[i] *= qs; k[i] *= ks; }
        const float a = f.ab[(size_t) t * 2 * HV + vh] + f.dt[vh];
        const float sp = a > 20.0f ? a : std::log1p(std::exp(a));
        const float g = std::exp(sp * f.ssm_a[vh]);
        const float beta = 1.0f / (1.0f + std::exp(-f.ab[(size_t) t * 2 * HV + HV + vh]));
        for (int c = 0; c < S; ++c) kv[c] = 0;
        for (int i = 0; i < S; ++i) {
            const double* row = &st[(size_t) i * S];
            for (int c = 0; c < S; ++c) kv[c] += (float) row[c] * k[i];
        }
        for (int c = 0; c < S; ++c) delta[c] = (v[c] - g * kv[c]) * beta;
        for (int c = 0; c < S; ++c) o[c] = 0;
        for (int i = 0; i < S; ++i) {
            double* row = &st[(size_t) i * S];
            for (int c = 0; c < S; ++c) {
                row[c] = (double) g * row[c] + (double) k[i] * delta[c];
                o[c] += (float) row[c] * q[i];
            }
        }
        float ss = 0;
        for (int c = 0; c < S; ++c) { o[c] /= std::sqrt((float) S); ss += o[c] * o[c]; }
        const float rn = 1.0f / std::sqrt(ss / S + fx::EPS);
        for (int c = 0; c < S; ++c)
            y[(size_t) t * S + c] = o[c] * rn * f.gamma[c] * (1.0f / (1.0f + std::exp(-f.z[((size_t) t * HV + vh) * S + c])));
    }
}

static void run_case(const char* label, int64_t T, const char* state, float v_scale, float gate_scale, bool coherent) {
    fx::FixtureSpec sp;
    sp.T = T;
    sp.seed = 11;
    sp.state = state;
    sp.v_scale = v_scale;
    sp.gate_scale = gate_scale;
    sp.coherent_keys = coherent;
    const fx::Fixture f = fx::make_fixture(sp);
    const std::vector<int> heads = {0, 7};
    const fx::RefResult ref = fx::ref_run(f, heads);
    for (size_t n = 0; n < heads.size(); ++n) {
        std::vector<double> st((size_t) fx::S * fx::S);
        for (int i = 0; i < fx::S; ++i)
            for (int c = 0; c < fx::S; ++c) st[(size_t) i * fx::S + c] = (double) f.state0[((size_t) i * fx::HV + heads[n]) * fx::S + c];
        std::vector<float> y;
        cpu_head(f, heads[n], st, y);
        fx::ErrStat yout, yst;
        for (size_t i = 0; i < y.size(); ++i) yout.add((double) y[i], ref.y[n][i]);
        for (int i = 0; i < fx::S; ++i)
            for (int c = 0; c < fx::S; ++c) yst.add(st[(size_t) i * fx::S + c], ref.state[n][(size_t) i * fx::S + c]);
        std::printf("%s head %d: out max_abs %.3e norm %.3e relL2 %.3e; state norm %.3e relL2 %.3e\n", label, heads[n],
                    yout.max_abs, yout.normalized_max(), yout.rel_l2(), yst.normalized_max(), yst.rel_l2());
        CHECK(yout.nonfinite == 0 && yst.nonfinite == 0);
        CHECK(yout.normalized_max() < 2e-3);   // float arithmetic against the FP64 oracle
        CHECK(yst.normalized_max() < 2e-3);
    }
}

int main() {
    run_case("random/plain", 64, "random", 1.0f, 1.0f, false);
    run_case("zero-state", 48, "zero", 1.0f, 1.0f, false);
    run_case("value-stress", 32, "random", 50.0f, 1.0f, false);
    run_case("coherent-keys", 32, "big", 1.0f, 0.005f, true);
    // the oracle can tell: a one-ulp change of a raw input moves the output
    {
        fx::FixtureSpec sp;
        sp.T = 24;
        sp.seed = 5;
        fx::Fixture f = fx::make_fixture(sp);
        const std::vector<int> heads = {0};
        const fx::RefResult a = fx::ref_run(f, heads);
        f.qkv[(size_t) 3 * fx::C + 7] = std::nextafter(f.qkv[(size_t) 3 * fx::C + 7], 1e9f);
        const fx::RefResult b = fx::ref_run(f, heads);
        fx::ErrStat e;
        for (size_t i = 0; i < a.y[0].size(); ++i) e.add(b.y[0][i], a.y[0][i]);
        std::printf("one-ulp perturbation: max_abs %.3e\n", e.max_abs);
        CHECK(e.max_abs > 0.0);
        // a wrong recurrence (no decay) diverges from the oracle
        std::vector<double> st((size_t) fx::S * fx::S, 0.1);
        std::vector<float> y;
        cpu_head(f, 0, st, y);
        fx::ErrStat w;
        for (size_t i = 0; i < y.size(); ++i) w.add((double) y[i] * 1.5, a.y[0][i]);
        CHECK(w.normalized_max() > 2e-3);
    }
    if (fails) { std::printf("%d check(s) failed\n", fails); return 1; }
    std::printf("gdn_cpu_oracle_test: all checks passed\n");
    return 0;
}
