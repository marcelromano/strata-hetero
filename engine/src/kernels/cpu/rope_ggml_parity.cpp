// src/kernels/cpu/rope_ggml_parity.cpp - the RoPE CPU oracle: Strata's table against ggml-cpu's RoPE op.
//
// The GPU parity test (src/kernels/rope_parity.cpp) holds the table to a float64 transcription of the spec.
// This one holds it to the CODE the fork actually runs on the CPU: ggml_rope_ext in ggml-cpu.  The two are
// not the same claim - a transcription can be right about the formula and wrong about ggml's rounding order -
// so the CPU oracle compares the numbers ggml produces, element by element, for the modes the engine uses:
//
//   * NEOX (GGML_ROPE_TYPE_NEOX), the artifact's convention, unscaled and under YaRN / linear scaling;
//   * NORMAL (GGML_ROPE_TYPE_NORMAL), the adjacent-pair convention, as the negative control: if the two
//     modes were indistinguishable on this fixture the NEOX comparison would prove nothing.
//
// The table is built by Strata (build_rope_table, float64 host trig) and ggml gets theta/scaling as its
// arguments, so this compares the two implementations of the same configuration, not two copies of one.
//
// CPU only, needs no device: it links the vendored ggml-cpu and runs in the cpu-check-native preset.
#include "strata/kernels/rope.hpp"

#include "ggml-cpu.h"
#include "ggml.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-72s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

// One ggml RoPE over (rows, head_dim) f32 at the given positions, mode and scaling; returns the rows.
std::vector<float> ggml_rope(const std::vector<float>& x, int rows, int head_dim, int n_rot, int mode,
                            const std::vector<int>& pos, float freq_base, float freq_scale, float ext_factor,
                            float attn_factor, float beta_fast, float beta_slow, int n_ctx_orig) {
    struct ggml_init_params p{};
    p.mem_size = 1ull << 26;   // the tensor data is allocated in the context: the caller copies into it
    ggml_context* ctx = ggml_init(p);
    ggml_tensor* a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, head_dim, 1, rows);   // [dim, head, token]
    std::memcpy(a->data, x.data(), x.size() * sizeof(float));
    ggml_tensor* b = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, rows);   // positions
    std::memcpy(b->data, pos.data(), pos.size() * sizeof(int));
    ggml_tensor* c = nullptr;                                        // no per-dim position table
    ggml_tensor* out = ggml_rope_ext(ctx, a, b, c, n_rot, mode, n_ctx_orig, freq_base, freq_scale, ext_factor,
                                    attn_factor, beta_fast, beta_slow);
    ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    const enum ggml_status st = ggml_graph_compute_with_ctx(ctx, gf, 1);
    std::vector<float> r(x.size());
    if (st == GGML_STATUS_SUCCESS) std::memcpy(r.data(), out->data, r.size() * sizeof(float));
    ggml_free(ctx);
    return r;
}

}  // namespace

int main() {
    const int n_rot = 64, head_dim = 256, rows = 24 * 8, max_pos = 32, half = n_rot / 2;
    const float theta = 1.0e7f;
    int bad = 0;

    std::mt19937 rng(7);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    std::vector<float> x((size_t) rows * head_dim);
    for (auto& v : x) v = gauss(rng);
    std::vector<int> pos((size_t) rows);
    for (int r = 0; r < rows; ++r) pos[(size_t) r] = r % max_pos;

    struct Case { const char* name; int mode; bool yarn; };
    for (const Case& cs : {Case{"neox, none", GGML_ROPE_TYPE_NEOX, false},
                          Case{"neox, yarn factor 4", GGML_ROPE_TYPE_NEOX, true},
                          Case{"normal, none (control)", GGML_ROPE_TYPE_NORMAL, false}}) {
        strata::kernels::RopeScaling sc;
        sc.freq_base = theta;
        if (cs.yarn) {
            sc.type = strata::kernels::RopeScalingType::YaRN;
            sc.factor = 4.0;
            sc.ext_factor = 1.0;
        }
        std::vector<float> hc((size_t) max_pos * half), hs((size_t) max_pos * half);
        strata::kernels::build_rope_table(n_rot, sc, max_pos, hc.data(), hs.data());

        // ggml's own arguments for the same config: its scaling knobs are RopeScaling's fields, so the two
        // implementations are given one configuration rather than two copies of it.
        const std::vector<float> got = ggml_rope(x, rows, head_dim, n_rot, cs.mode, pos, (float) sc.freq_base,
                                                (float) sc.freq_scale(), (float) sc.ext_factor, (float) sc.attn_factor,
                                                (float) sc.beta_fast, (float) sc.beta_slow, (int) sc.orig_ctx);

        // the reference the comparison is against: the same rotation, Strata's table, host arithmetic
        std::vector<float> ref(x.size());
        for (int r = 0; r < rows; ++r) {
            const float* xr = &x[(size_t) r * head_dim];
            float* orow = &ref[(size_t) r * head_dim];
            for (int d = 0; d < head_dim; ++d) orow[d] = xr[d];
            for (int i = 0; i < half; ++i) {
                const float c = hc[(size_t) pos[(size_t) r] * half + i], s = hs[(size_t) pos[(size_t) r] * half + i];
                if (cs.mode == GGML_ROPE_TYPE_NEOX) {
                    strata::kernels::rope_neox_pair(xr[i], xr[half + i], c, s, orow[i], orow[half + i]);
                } else {   // NORMAL pairs (2i, 2i+1)
                    strata::kernels::rope_neox_pair(xr[2 * i], xr[2 * i + 1], c, s, orow[2 * i], orow[2 * i + 1]);
                }
            }
        }
        // THE TOLERANCE EXPLAINS ITSELF PER ROW, against the first pair's angle (theta at pair 0 is the
        // position itself): ggml computes the table in float32 (powf, cosf), Strata in float64 then casts.
        // - a row inside the YaRN correction window blends two angles that differ by (1 - freq_scale) * angle,
        //   so its table can differ by ~|1 - fs| * angle * 2^-24 (the ramp's own float arithmetic);
        // - a row outside it keeps one angle, and the difference is the fp32 trig floor: angle * 2^-21.
        // Both are rel to the row's input magnitude and a structural error (a wrong pair, a wrong mode, a
        // wrong window) is O(1e-1 .. 1), orders above them.
        double cd[2];
        sc.corr_dims(n_rot, cd);
        const double fs = sc.freq_scale();
        long long over = 0;
        double worst_ratio = 0.0;
        for (int r = 0; r < rows; ++r) {
            double m = 0.0;
            for (int d = 0; d < head_dim; ++d) m = std::max(m, (double) std::fabs(x[(size_t) r * head_dim + d]));
            const double scale = m > 1e-30 ? m : 1e-30;
            const double angle = (double) pos[(size_t) r];
            const bool in_window = cs.yarn && angle > cd[0] && angle < cd[1];
            const double tol = in_window ? std::fabs(1.0 - fs) * angle * 2e-6 + 1e-6
                                         : std::max(1e-6, angle * 2e-5);
            for (int d = 0; d < head_dim; ++d) {
                const double rel = std::fabs((double) got[(size_t) r * head_dim + d] - (double) ref[(size_t) r * head_dim + d]) / scale;
                worst_ratio = std::max(worst_ratio, rel / tol);
                if (!(rel <= tol)) ++over;
            }
        }
        char buf[128];
        std::snprintf(buf, sizeof buf, "ggml-cpu vs Strata table, %s (worst %.2f of the row's tolerance)", cs.name, worst_ratio);
        check(over == 0, buf);
        bad += (int) (over != 0);
    }

    // observability: NEOX and NORMAL must actually differ on this fixture, or the control is vacuous
    {
        const std::vector<float> neox = ggml_rope(x, rows, head_dim, n_rot, GGML_ROPE_TYPE_NEOX, pos, theta, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f, 4096);
        const std::vector<float> normal = ggml_rope(x, rows, head_dim, n_rot, GGML_ROPE_TYPE_NORMAL, pos, theta, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f, 4096);
        double dist = 0.0;
        for (size_t i = 0; i < neox.size(); ++i) dist = std::max(dist, (double) std::fabs(neox[i] - normal[i]));
        check(dist > 1e-3, "the NEOX and NORMAL conventions are distinguishable on this fixture");
    }

    std::printf(bad ? "rope_ggml_parity: %d FAILED\n" : "rope_ggml_parity: all passed\n", bad);
    return bad ? 1 : 0;
}
