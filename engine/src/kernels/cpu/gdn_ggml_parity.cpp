// src/kernels/cpu/gdn_ggml_parity.cpp - the GDN CPU oracle: Strata's host contract against ggml-cpu's own
// gated delta-net op.
//
// The GPU parity test (gdn_parity.cpp) checks the CUDA kernel against a float64 transcription of ref/gdn.py.
// This one checks the CONTRACT the kernel is written to - include/strata/kernels/gdn.hpp's layout and order -
// against the code the fork runs on CPU, ggml's GGML_OP_GATED_DELTA_NET (ggml-cpu/ops.cpp), which is the
// upstream implementation of the same recurrence.  Three independent statements then line up:
//
//   ggml-cpu (the fork's CPU path)  ==  host mirror of gdn.hpp  ==  the properties the contract pins
//
// The host mirror is a plain transcription of gdn.hpp's documented loop over its documented layout
// state[(i*h_v+h)*S+j] with the MODULO head pairing.  It is not the CUDA kernel, and it cannot be on a build
// without CUDA - but it is exactly the specification the kernel is judged by, so an oracle on it is an oracle
// on the kernel's contract.
//
// ggml's op, from ops.cpp's own comment: state is [S_v, S_v, H_v, n_seqs] with s_out[j*S_v + i] = S[i][j]
// (the transpose of our (i, h, j) read as S[i][j]), q is pre-scaled by nothing and the op applies
// 1/sqrt(S) to the readout, g is the PRE-exp value, beta the sigmoid of the raw input.  Our contract puts
// the same scale in the caller ("q ALREADY SCALED by 1/sqrt(S) - the caller owns it"), so the comparison
// passes q pre-scaled and multiplies ggml's gated output back.
//
// CPU only, no device: links the vendored ggml-cpu, runs in the cpu-check-native preset.
#include "strata/kernels/gdn.hpp"
#include "strata/kernels/gdn_pairing.hpp"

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

// gdn.hpp's contract, written out: state (S, h_v, S), j fastest; q/k already L2-normalised and q already
// scaled; decay before the update; the readout uses the updated state; the head pairing is h % h_k.
void host_step(std::vector<float>& state, const std::vector<float>& q, const std::vector<float>& k,
               const std::vector<float>& v, const std::vector<float>& gate, const std::vector<float>& beta,
               std::vector<float>& o, int S, int h_k, int h_v) {
    for (int h = 0; h < h_v; ++h) {
        const int src = h % h_k;
        const float dec = std::exp(gate[(size_t) h]);
        float* col_base = state.data() + (size_t) h * S;
        const size_t stride = (size_t) h_v * S;
        for (int j = 0; j < S; ++j) {
            float* col = col_base + j;
            float sk = 0.0f;
            for (int i = 0; i < S; ++i) {
                const float s = col[(size_t) i * stride] * dec;
                col[(size_t) i * stride] = s;
                sk += s * k[(size_t) src * S + i];
            }
            const float d = (v[(size_t) h * S + j] - sk) * beta[(size_t) h];
            float dot = 0.0f;
            for (int i = 0; i < S; ++i) {
                const float s = col[(size_t) i * stride] + k[(size_t) src * S + i] * d;
                col[(size_t) i * stride] = s;
                dot += s * q[(size_t) src * S + i];
            }
            o[(size_t) h * S + j] = dot;
        }
    }
}

// ggml's op for one token, one sequence.  Returns the attn scores [S_v, H_v].
std::vector<float> ggml_gdn(const std::vector<float>& st_ihj, const std::vector<float>& q,
                           const std::vector<float>& k, const std::vector<float>& v,
                           const std::vector<float>& gate, const std::vector<float>& beta, int S, int h_k, int h_v) {
    struct ggml_init_params p{};
    p.mem_size = 1ull << 26;
    ggml_context* ctx = ggml_init(p);
    ggml_tensor* gq = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, h_k, 1, 1);
    ggml_tensor* gk = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, h_k, 1, 1);
    ggml_tensor* gv = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, h_v, 1, 1);
    ggml_tensor* gg = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, h_v, 1, 1);
    ggml_tensor* gb = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, h_v, 1, 1);
    ggml_tensor* gs = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, S, h_v, 1);
    std::memcpy(gq->data, q.data(), q.size() * 4);
    std::memcpy(gk->data, k.data(), k.size() * 4);
    std::memcpy(gv->data, v.data(), v.size() * 4);
    std::memcpy(gg->data, gate.data(), gate.size() * 4);
    std::memcpy(gb->data, beta.data(), beta.size() * 4);
    // our (i, h, j) -> ggml's [S_v, S_v, H] where ggml reads M[j*S + i] = S[i][j]
    for (int i = 0; i < S; ++i)
        for (int h = 0; h < h_v; ++h)
            for (int j = 0; j < S; ++j) ((float*) gs->data)[((size_t) h * S + j) * S + i] = st_ihj[((size_t) i * h_v + h) * S + j];
    ggml_tensor* out = ggml_gated_delta_net(ctx, gq, gk, gv, gg, gb, gs, 1);
    ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    // the output packs [attn scores | final state], each S_v*H_v floats (ops.cpp's own comment).
    // result is [S_v*H, n_tokens + K*S_v] with K = 1: the attn scores then one full state snapshot
    std::vector<float> r((size_t) h_v * S + (size_t) h_v * S * S);
    if (ggml_graph_compute_with_ctx(ctx, gf, 1) == GGML_STATUS_SUCCESS) {
        // result is [S_v*H, n_tokens + K*S_v] packed flat: attn scores first, then the snapshot rows
        std::memcpy(r.data(), out->data, r.size() * 4);
    } else {
        std::fprintf(stderr, "ggml GDN compute failed\n");
    }
    ggml_free(ctx);
    return r;
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const int S = 128, h_k = 16, h_v = 48;   // the artifact's geometry
    std::mt19937 rng(2024);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    // The state encodes its coordinates, so a layout mix-up cannot pass: reading (i,h,j) where the buffer holds
    // something else gives a DIFFERENT number, not a wrong-but-plausible one.
    std::vector<float> st((size_t) S * h_v * S);
    for (int i = 0; i < S; ++i)
        for (int h = 0; h < h_v; ++h)
            for (int j = 0; j < S; ++j) st[((size_t) i * h_v + h) * S + j] = 0.02f * (float) (i + 2 * j + 3 * h) - 0.5f;

    std::vector<float> q((size_t) h_k * S), k((size_t) h_k * S), v((size_t) h_v * S), gate((size_t) h_v), beta((size_t) h_v);
    for (auto& x : q) x = gauss(rng) * 0.1f;
    for (auto& x : k) x = gauss(rng) * 0.1f;
    for (auto& x : v) x = gauss(rng);
    for (auto& x : gate) x = -(2.0f + 4.0f * (float) (rng() % 100) / 100.0f);   // dec in (0.0025, 0.135]: deep decay, the real regime
    for (auto& x : beta) x = (float) (rng() % 100) / 100.0f;

    // the contract's q is pre-scaled; ggml scales the readout itself
    std::vector<float> q_scaled(q);
    for (auto& x : q_scaled) x *= 1.0f / std::sqrt((float) S);

    std::vector<float> st_host = st, st_ggml = st;
    std::vector<float> o_host((size_t) h_v * S);
    host_step(st_host, q_scaled, k, v, gate, beta, o_host, S, h_k, h_v);
    const std::vector<float> gdn_out = ggml_gdn(st_ggml, q_scaled, k, v, gate, beta, S, h_k, h_v);
    const size_t nattn = (size_t) h_v * S;
    std::vector<float> o_ggml(gdn_out.begin(), gdn_out.begin() + (long) nattn);
    const float inv_scale = std::sqrt((float) S);   // ggml applied 1/sqrt(S); ours is already in q
    for (auto& x : o_ggml) x *= inv_scale;

    double worst = 0.0, ref_max = 0.0;
    for (size_t i = 0; i < o_host.size(); ++i) {
        worst = std::max(worst, (double) std::fabs(o_host[i] - o_ggml[i]));
        ref_max = std::max(ref_max, (double) std::fabs(o_ggml[i]));
    }
    check(worst / std::max(ref_max, 1e-30) < 1e-5, "ggml-cpu GDN == the host mirror of gdn.hpp (normalized max)");
    std::printf("      worst abs %.3e, ref max %.3e (normalized %.3e)\n", worst, ref_max, worst / std::max(ref_max, 1e-30));

    // the final state: ggml writes snapshot slot 0 as [S_v, S_v, H] with M[j*S + i] = S[i][j]; ours is
    // (i, h, j).  Read it back through the same index map used to hand it over.
    double sworst = 0.0, sref = 0.0;
    for (int i = 0; i < S; ++i)
        for (int h = 0; h < h_v; ++h)
            for (int j = 0; j < S; ++j) {
                const double g = (double) gdn_out[nattn + ((size_t) h * S + j) * S + i];
                const double o = (double) st_host[((size_t) i * h_v + h) * S + j];
                sworst = std::max(sworst, std::fabs(o - g));
                sref = std::max(sref, std::fabs(g));
            }
    check(sworst / std::max(sref, 1e-30) < 1e-5, "and the final state agrees too");
    std::printf("      state worst abs %.3e, ref max %.3e\n", sworst, sref);

    // the control: the fixture must be able to tell a wrong answer from the right one, or the comparison
    // above is vacuous.
    {
        std::vector<float> st_p = st;
        for (size_t i = 0; i < st_p.size(); i += 7) st_p[i] *= 1.05f;
        std::vector<float> o_p((size_t) h_v * S);
        host_step(st_p, q_scaled, k, v, gate, beta, o_p, S, h_k, h_v);
        double rel_p = 0.0;
        for (size_t i = 0; i < o_p.size(); ++i) rel_p = std::max(rel_p, (double) std::fabs(o_p[i] - o_host[i]));
        check(rel_p > 1e-3 * std::max(ref_max, 1e-30), "a 5% state perturbation is visible: the oracle is not saturating");
        std::printf("      perturbation moves the output by %.3e (ref max %.3e)\n", rel_p, ref_max);
    }

    std::printf(g_fail ? "gdn_ggml_parity: %d FAILED\n" : "gdn_ggml_parity: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
