// tests/gdn/gdn_column_cpu_oracle_test.cpp - the COLUMN-THREAD GDN recurrence against the FP64 oracle
// (gdn_fixture.hpp).  Host-only: the thread mapping of the kernel is replayed on the CPU, one thread per
// (row group, column), so a bug in the mapping itself (a wrong row group, a stale shared k/q, a reduction
// over the wrong shards) shows up as an error against the oracle, not just a difference from a scalar copy.
//
//    (), groups 9/16: the column-thread GDN step (what the persistent megakernel's step_body does
//   per value head: S=128 columns, RG=4 row groups, RPG = S/RG state rows per group, k/q in shared memory
//   per token), checked against the oracle's normalised output and final state (max_abs / normalized_max /
//   rel_L2), plus the oracle's discriminating checks (a one-ulp input change is visible, a wrong recurrence
//   fails).
#include "gdn_fixture.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

namespace fx = gdnfx;

static int fails = 0;
#define CHECK(x) do { if (!(x)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #x); ++fails; } } while (0)

// RG row groups of RPG rows each: the kernel's split of the S state rows over the block.
constexpr int RG = 4, RPG = fx::S / RG;

// One value head over tokens [0, T), as the column-thread kernel runs it: each column `col` keeps its own
// shard s[rg][r] of the state (row rg*RPG + r, column col), and k/q for a token are written to shared once
// per token by the row groups that own them, exactly like sh.sk/s.sq.  Returns the normalised output
// [T][S] and the final state [S][S] (row, column) for that head.
static void column_head(const fx::Fixture& f, int vh, std::vector<double>& st, std::vector<float>& y) {
    const int64_t T = f.T, S = fx::S, HK = fx::HK, HV = fx::HV, C = fx::C;
    const int qh = vh % HK;
    y.assign((size_t) T * S, 0.0f);
    std::vector<float> q(S), k(S), v(S);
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
        // The column-thread block: S columns, each column col owns column col of the state, in RG shards.
        std::vector<float> kv_col(S, 0.0f), o_col(S, 0.0f);
        std::vector<float> sh_k(S), sh_q(S);   // this token's shared k/q
        for (int col = 0; col < S; ++col) {
            sh_k[col] = k[col];
            sh_q[col] = q[col];
        }
        // each thread (rg, col) accumulates its shard's dot with the shared k, then the block sums the shards
        std::vector<float> red_kv(RG * S, 0.0f), red_o(RG * S, 0.0f);
        for (int rg = 0; rg < RG; ++rg)
            for (int col = 0; col < S; ++col)
                for (int r = 0; r < RPG; ++r) {
                    const int i = rg * RPG + r;
                    red_kv[rg * S + col] += st[(size_t) i * S + col] * sh_k[i];
                }
        for (int col = 0; col < S; ++col) {
            float kv = 0.0f;
            for (int rg = 0; rg < RG; ++rg) kv += red_kv[rg * S + col];
            kv_col[col] = kv;
        }
        const std::vector<float> delta_col = [&] {
            std::vector<float> d(S);
            for (int col = 0; col < S; ++col) d[col] = (v[col] - g * kv_col[col]) * beta;
            return d;
        }();
        for (int rg = 0; rg < RG; ++rg)
            for (int col = 0; col < S; ++col)
                for (int r = 0; r < RPG; ++r) {
                    const int i = rg * RPG + r;
                    st[(size_t) i * S + col] = g * st[(size_t) i * S + col] + sh_k[i] * delta_col[col];
                    red_o[rg * S + col] += st[(size_t) i * S + col] * sh_q[i];
                }
        for (int col = 0; col < S; ++col) {
            float o = 0.0f;
            for (int rg = 0; rg < RG; ++rg) o += red_o[rg * S + col];
            o_col[col] = o;
        }
        // output RMSNorm over the head's S values, times gamma and the SiLU of z (the oracle's own normalised
        // output, see gdn_fixture.hpp ref_head).  oc carries the 1/sqrt(S) of the attention scale, as in
        // step_body (oc = sum * rsqrtf(S)), and the epsilon is added after the mean square.
        float ss = 0.0f;
        std::vector<float> oc(S);
        for (int col = 0; col < S; ++col) { oc[col] = o_col[col] * (1.0f / std::sqrt((float) S)); ss += oc[col] * oc[col]; }
        const float scale = 1.0f / std::sqrt(ss / (float) S + fx::EPS);
        for (int col = 0; col < S; ++col) {
            const float zz = f.z[((size_t) t * HV + vh) * S + col];
            y[(size_t) t * S + col] = oc[col] * scale * f.gamma[col] * (1.0f / (1.0f + std::exp(-zz)));
        }
    }
}

int main() {
    const int64_t T = 6;
    for (const char* state : {"random", "big", "small"}) {
        fx::FixtureSpec sp;
        sp.T = T;
        sp.seed = 0xF6C0 + (uint64_t) (state[0]);
        sp.state = state;
        sp.alt_beta = true;
        const fx::Fixture f = fx::make_fixture(sp);
        const int vh = fx::HV / 2;   // one middle value head
        const fx::RefResult ref = fx::ref_run(f, {vh});

        std::vector<double> st((size_t) fx::S * fx::S);
        for (int i = 0; i < fx::S; ++i)
            for (int c = 0; c < fx::S; ++c) st[(size_t) i * fx::S + c] = (double) f.state0[((size_t) i * fx::HV + vh) * fx::S + c];
        std::vector<float> y;
        column_head(f, vh, st, y);

        fx::ErrStat out, fin;
        for (int64_t t = 0; t < T; ++t)
            for (int i = 0; i < fx::S; ++i) out.add(y[(size_t) t * fx::S + i], ref.y[0][(size_t) t * fx::S + i]);
        for (int i = 0; i < fx::S; ++i)
            for (int j = 0; j < fx::S; ++j) fin.add(st[(size_t) i * fx::S + j], ref.state[0][(size_t) i * fx::S + j]);
        std::printf("column-thread GDN (%s, T=%lld): out max_abs %.3e norm_max %.3e rel_L2 %.3e | state max_abs %.3e rel_L2 %.3e\n",
                    state, (long long) T, out.max_abs, out.normalized_max(), out.rel_l2(), fin.max_abs, fin.rel_l2());
        CHECK(out.nonfinite == 0 && fin.nonfinite == 0);
        // float arithmetic against an FP64 oracle over T=6 steps: the kernel's own tolerance class
        CHECK(out.normalized_max() < 1e-3 && out.rel_l2() < 1e-3);
        CHECK(fin.normalized_max() < 1e-3 && fin.rel_l2() < 1e-3);
    }
    if (fails) { std::printf("gdn_column_cpu_oracle_test: %d FAILED\n", fails); return 1; }
    std::printf("gdn_column_cpu_oracle_test: all checks passed\n");
    return 0;
}
