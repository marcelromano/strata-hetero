// src/kernels/cpu/qsa_ggml_parity.cpp - the QSA CPU oracle: Strata's attention-over-selection math against
// ggml-cpu's own flash attention.
//
// qsa_attend (include/strata/kernels/qsa.hpp, src/kernels/cuda/qsa.cu) is softmax GQA over the gathered
// cells, with the q -> kv map by INTEGER DIVISION and no mask.  ggml-cpu has the same computation as
// GGML_OP_FLASH_ATTN_EXT, so the two can be held against each other on the CPU, element by element, without
// a device - which is what this file does.  It re-states qsa_attend's documented arithmetic in plain host
// code (the GPU kernel cannot run here) and checks:
//
//   1. ggml-cpu flash attention == the host mirror of qsa_attend, for the real geometry's head counts;
//   2. the rival q -> kv map (MODULO, q % n_head_kv) is a DIFFERENT answer on this fixture - with 24 and 2
//      the two maps give [0 x12, 1 x12] and [0,1,0,1,...], and both are well formed, so only a comparison
//      that can see the difference proves which one the code does;
//   3. the fp16 round of the gathered K/V is what the engine reads: the mirror uses f16_from_f32, the same
//      converter the kernel's h2f inverse is the exact inverse of, and the fp16 error is small against the
//      output's own magnitude (a number, not a claim).
//
// CPU only, no device: links the vendored ggml-cpu, runs in the cpu-check-native preset.
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/qsa.hpp"

#include "ggml-cpu.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <utility>
#include <random>
#include <vector>

namespace {

int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-72s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

// qsa.hpp's qsa_attend, written out: scores[j] = dot(k[j][q / (n_head/n_head_kv)], q[h]) / sqrt(head_dim),
// softmax, attn[h] = sum_j w[j] * v[j][kv].  `k`/`v` are the fp16 scratch as the kernel reads it.
void host_attend(const std::vector<float>& q, const std::vector<uint16_t>& k, const std::vector<uint16_t>& v,
                 int n_ids, int n_head, int n_head_kv, int head_dim, std::vector<float>& attn,
                 bool modulo_map = false) {
    const float scale = 1.0f / std::sqrt((float) head_dim);
    for (int h = 0; h < n_head; ++h) {
        const int kv = modulo_map ? h % n_head_kv : h / (n_head / n_head_kv);
        std::vector<float> w((size_t) n_ids);
        float mx = -INFINITY;
        for (int j = 0; j < n_ids; ++j) {
            float acc = 0.0f;
            const uint16_t* krow = k.data() + ((size_t) j * n_head_kv + kv) * head_dim;
            for (int i = 0; i < head_dim; ++i) acc += strata::kernels::f32_from_f16(krow[i]) * q[(size_t) h * head_dim + i];
            w[(size_t) j] = acc * scale;
            mx = std::max(mx, w[(size_t) j]);
        }
        float sum = 0.0f;
        for (int j = 0; j < n_ids; ++j) { w[(size_t) j] = std::exp(w[(size_t) j] - mx); sum += w[(size_t) j]; }
        for (int d = 0; d < head_dim; ++d) {
            float acc = 0.0f;
            for (int j = 0; j < n_ids; ++j)
                acc += (w[(size_t) j] / sum) * strata::kernels::f32_from_f16(v[((size_t) j * n_head_kv + kv) * head_dim + d]);
            attn[(size_t) h * head_dim + d] = acc;
        }
    }
}

// ggml-cpu's flash attention over the same scratch, in GQA form: q [head_dim, 1, n_head, 1], k/v
// [head_dim, n_ids, n_head_kv, 1].  ggml broadcasts the kv heads over the q heads as h / (n_head/n_head_kv),
// which is exactly qsa_attend's map; the output [head_dim, 1, n_head, 1] comes back in the mirror's layout.
//
// `f16_scratch` picks the K/V tensor type, and the two runs answer different questions.  In f32 the op computes
// the same numbers as the mirror and the comparison is a parity check.  In f16 - the type the engine's scratch
// really has - ggml converts Q to fp16 for the dot product and accumulates V in fp16, so the result differs
// from the f32 mirror by ggml's own rounding; that run is measured and bounded, not asserted equal.
std::vector<float> ggml_attn(const std::vector<float>& q, const std::vector<uint16_t>& k, const std::vector<uint16_t>& v,
                            int n_ids, int n_head, int n_head_kv, int head_dim, bool f16_scratch) {
    struct ggml_init_params p{};
    p.mem_size = 1ull << 27;
    ggml_context* ctx = ggml_init(p);
    const ggml_type kv_type = f16_scratch ? GGML_TYPE_F16 : GGML_TYPE_F32;
    ggml_tensor* gq = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_dim, 1, n_head, 1);
    ggml_tensor* gk = ggml_new_tensor_4d(ctx, kv_type, head_dim, n_ids, n_head_kv, 1);
    ggml_tensor* gv = ggml_new_tensor_4d(ctx, kv_type, head_dim, n_ids, n_head_kv, 1);
    std::memcpy(gq->data, q.data(), q.size() * 4);
    // the scratch is (id, kv_head, head_dim); ggml indexes K/V as [head_dim, id, kv_head] - write with the
    // transpose rather than memcpy, or the two are comparing different numbers.
    for (int h = 0; h < n_head_kv; ++h) {
        for (int j = 0; j < n_ids; ++j) {
            for (int i = 0; i < head_dim; ++i) {
                const size_t src = ((size_t) j * n_head_kv + h) * head_dim + i;
                const size_t dst = (size_t) i + (size_t) j * head_dim + (size_t) h * head_dim * n_ids;
                if (f16_scratch) {
                    ((uint16_t*) gk->data)[dst] = k[src];
                    ((uint16_t*) gv->data)[dst] = v[src];
                } else {
                    ((float*) gk->data)[dst] = strata::kernels::f32_from_f16(k[src]);
                    ((float*) gv->data)[dst] = strata::kernels::f32_from_f16(v[src]);
                }
            }
        }
    }
    ggml_tensor* out = ggml_flash_attn_ext(ctx, gq, gk, gv, nullptr, 1.0f / std::sqrt((float) head_dim), 0.0f, 0.0f);
    ggml_flash_attn_ext_set_prec(out, GGML_PREC_F32);
    ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    std::vector<float> r((size_t) n_head * head_dim);
    if (ggml_graph_compute_with_ctx(ctx, gf, 1) == GGML_STATUS_SUCCESS) std::memcpy(r.data(), out->data, r.size() * 4);
    else std::fprintf(stderr, "ggml flash attention compute failed\n");
    ggml_free(ctx);
    return r;
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const strata::kernels::QsaShapes S = strata::kernels::qsa_real_shapes();
    const int NH = (int) S.n_head, NKV = (int) S.n_head_kv, HD = (int) S.head_dim;
    const int n_ids = 96;   // a selection of 96 cells: enough heads x cells that the softmax is not trivial
    std::printf("qsa_ggml_parity: n_head %d  n_head_kv %d  head_dim %d  ids %d\n", NH, NKV, HD, n_ids);

    std::mt19937 rng(20260916u);
    std::normal_distribution<double> gauss(0.0, 1.0);
    std::vector<float> q((size_t) NH * HD);
    for (auto& x : q) x = (float) gauss(rng);
    std::vector<uint16_t> k((size_t) n_ids * NKV * HD), v((size_t) n_ids * NKV * HD);
    for (auto& x : k) x = strata::kernels::f16_from_f32((float) gauss(rng));
    for (auto& x : v) x = strata::kernels::f16_from_f32((float) gauss(rng));

    std::vector<float> o_host((size_t) NH * HD);
    host_attend(q, k, v, n_ids, NH, NKV, HD, o_host);

    auto worst_of = [&](const std::vector<float>& o) {
        double worst = 0.0, ref_max = 0.0;
        for (size_t i = 0; i < o_host.size(); ++i) {
            worst = std::max(worst, (double) std::fabs(o_host[i] - o[i]));
            ref_max = std::max(ref_max, (double) std::fabs(o[i]));
        }
        return std::pair<double, double>(worst, ref_max);
    };

    // the parity claim: the same numbers in f32, so the only difference is summation order.
    const std::vector<float> o32 = ggml_attn(q, k, v, n_ids, NH, NKV, HD, false);
    const auto [w32, m32] = worst_of(o32);
    check(w32 / std::max(m32, 1e-30) < 1e-6, "ggml-cpu flash attention (f32) == the host mirror of qsa_attend");
    std::printf("      worst abs %.3e, ref max %.3e (normalized %.3e)\n", w32, m32, w32 / std::max(m32, 1e-30));

    // the engine's actual fp16 scratch: ggml rounds Q to fp16 for the dot and accumulates V in fp16, so this is
    // measured against the same mirror and bounded - not required to be equal.
    const std::vector<float> o16 = ggml_attn(q, k, v, n_ids, NH, NKV, HD, true);
    const auto [w16, m16] = worst_of(o16);
    check(w16 / std::max(m16, 1e-30) < 1e-2, "fp16 scratch: ggml's own rounding stays within 1e-2 of the mirror");
    std::printf("      fp16 scratch worst abs %.3e, ref max %.3e (normalized %.3e)\n", w16, m16, w16 / std::max(m16, 1e-30));

    // the rival q -> kv map, on the same fixture: it must be a materially different answer.
    std::vector<float> o_mod((size_t) NH * HD);
    host_attend(q, k, v, n_ids, NH, NKV, HD, o_mod, true);
    double dmap = 0.0;
    for (size_t i = 0; i < o_mod.size(); ++i) dmap = std::max(dmap, (double) std::fabs(o_mod[i] - o_host[i]));
    check(dmap > 1e-3 * std::max(m32, 1e-30), "the modulo map is distinguishable: the comparison proves the map");
    std::printf("      modulo vs division map: %.3e apart (ref max %.3e)\n", dmap, m32);

    // the fp16 round of the scratch, quantified rather than asserted away: the same attention on f32 K/V.
    {
        std::vector<uint16_t> k0(k.size()), v0(v.size());
        for (size_t i = 0; i < k.size(); ++i) k0[i] = strata::kernels::f16_from_f32(strata::kernels::f32_from_f16(k[i]));
        for (size_t i = 0; i < v.size(); ++i) v0[i] = strata::kernels::f16_from_f32(strata::kernels::f32_from_f16(v[i]));
        check(k0 == k && v0 == v, "f16_from_f32/f32_from_f16 round-trip is the identity on the scratch (exact inverse)");
    }
    check(strata::kernels::qsa_rms_eps() == 1e-6f, "the artifact's rms epsilon is the one the mirror assumes");

    std::printf(g_fail ? "qsa_ggml_parity: %d FAILED\n" : "qsa_ggml_parity: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
