// tests/core/expert_names_test.cpp - the routed-expert names a qwen35moe file may carry: the fused
// ffn_gate_up_exps reads as the separate ffn_gate_exps / ffn_up_exps, byte for byte, on a synthetic GGUF.
//
//   * one file with the separate tensors and one with the fused one, the fused being exactly [gate | up] of
//     each expert (the llama.cpp converter's torch.cat([gate, up], dim=1)): find_gate_up's two views of the
//     fused file hold the same bytes as the separate file's two tensors, expert by expert;
//   * the split is a whole number of IQ3_S blocks per row (a row of 256 values is one 110-byte block), so the
//     up view starts on a block boundary and no block is cut;
//   * check_gguf_layout passes the fused file (the table's two halves are covered by the one tensor) and still
//     refuses a fused tensor of the wrong width;
//   * find_gate_up refuses a file with only one of the separate halves and a fused tensor that is not
//     [n_embd, 2*n_ff, n_expert].
#include "gguf_fixture.hpp"

#include "strata/core/expert_names.hpp"
#include "strata/core/family_layout.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-88s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

struct TempDir {
    fs::path path;
    TempDir() {
        path = fs::temp_directory_path() /
               ("strata-expert-names-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

using fixture::Kv;
using fixture::Tensor;
const uint32_t IQ3_S = 21;
const int64_t N = 256;     // n_embd: one IQ3_S block a row
const int64_t FF = 512;    // n_ff
const int64_t NE = 3;      // experts

const std::vector<Kv>& meta() {
    static const std::vector<Kv> kv = {fixture::str("general.architecture", "qwen35moe")};
    return kv;
}

/// An expert tensor's payload: `n_rows` rows of N values in block size `bb`, every byte a run of the seed's pattern.
std::vector<uint8_t> rows(uint8_t seed, int64_t n_rows, size_t bb = 110) {
    std::vector<uint8_t> p((size_t) n_rows * (N / 256) * bb);
    for (size_t i = 0; i < p.size(); ++i) p[i] = fixture::pattern(seed, i);
    return p;
}

/// The fused tensor of the separate ones: per expert, gate's n_ff rows then up's n_ff rows (the converter's
/// cat on dim 1 of (n_expert, n_ff, n_embd)).
std::vector<uint8_t> fuse(const std::vector<uint8_t>& gate, const std::vector<uint8_t>& up, size_t bb = 110) {
    const size_t row = N / 256 * bb, half = (size_t) FF * row;
    std::vector<uint8_t> f;
    for (int64_t e = 0; e < NE; ++e) {
        f.insert(f.end(), gate.begin() + (size_t) e * half, gate.begin() + (size_t) (e + 1) * half);
        f.insert(f.end(), up.begin() + (size_t) e * half, up.begin() + (size_t) (e + 1) * half);
    }
    return f;
}

/// Reads `n` bytes of a tensor's payload at `off` from the file `p`.
std::vector<uint8_t> payload(const strata::GgufModel& m, const strata::core::ExpertSrc& s, uint64_t off, size_t n) {
    const uint8_t* d = m.shard(s.shard).tensor_data(*s.info) + off;
    return std::vector<uint8_t>(d, d + n);
}
}  // namespace

int main() {
    std::printf("expert_names: fused gate_up vs the separate halves\n");
    TempDir d;
    const std::vector<uint8_t> gate = rows(3, FF * NE), up = rows(5, FF * NE);
    const std::vector<uint8_t> fused = fuse(gate, up);

    const fs::path sep = d.path / "separate.gguf", fus = d.path / "fused.gguf";
    fixture::write(sep, meta(), {{"blk.0.ffn_gate_exps.weight", {(uint64_t) N, (uint64_t) FF, (uint64_t) NE}, IQ3_S, 3},
                                 {"blk.0.ffn_up_exps.weight", {(uint64_t) N, (uint64_t) FF, (uint64_t) NE}, IQ3_S, 5},
                                 {"blk.0.ffn_down_exps.weight", {(uint64_t) FF, (uint64_t) N, (uint64_t) NE}, IQ3_S, 9}});
    fixture::write(fus, meta(), {{"blk.0.ffn_gate_up_exps.weight", {(uint64_t) N, (uint64_t) (2 * FF), (uint64_t) NE}, IQ3_S, 1, 0, fused},
                                 {"blk.0.ffn_down_exps.weight", {(uint64_t) FF, (uint64_t) N, (uint64_t) NE}, IQ3_S, 9}});

    const strata::GgufModel ms = strata::GgufModel::open(sep.string());
    const strata::GgufModel mf = strata::GgufModel::open(fus.string());

    strata::core::ExpertSrc gs, us, gf, uf;
    std::string err;
    check(strata::core::find_gate_up(ms, 0, N, FF, gs, us, err), "separate: find_gate_up resolves the two tensors");
    check(strata::core::find_gate_up(mf, 0, N, FF, gf, uf, err), "fused: find_gate_up resolves the fused tensor");

    // the views, expert by expert: gate is the first half of each expert's block, up the second
    const size_t half = (size_t) FF * (N / 256 * 110);
    bool gate_ok = true, up_ok = true;
    for (int64_t e = 0; e < NE; ++e) {
        const uint64_t block = (uint64_t) e * 2 * half;
        gate_ok = gate_ok && payload(mf, gf, block + gf.offset, half) == payload(ms, gs, (uint64_t) e * half, half);
        up_ok   = up_ok   && payload(mf, uf, block + uf.offset, half) == payload(ms, us, (uint64_t) e * half, half);
    }
    check(gate_ok, "fused gate view == the separate gate tensor, every expert");
    check(up_ok, "fused up view == the separate up tensor, every expert");
    check(uf.offset == (uint64_t) FF * (N / 256 * 110), "the up view is n_ff whole IQ3_S rows into the block");
    check(uf.offset % 110 == 0, "the up view starts on a block boundary (no block cut)");
    check(gf.info == uf.info && gf.shard == uf.shard, "both views share the one tensor (no copy)");

    // the real file's pair: gate/up IQ3_XXS (98-byte blocks), down IQ2_XXS (66-byte): the split is the same
    // whole-row one, and the offset is in gate/up's own block size, never the down's
    {
        const uint32_t IQ3_XXS = 18, IQ2_XXS = 16;
        const std::vector<uint8_t> g2 = rows(7, FF * NE, 98), u2 = rows(11, FF * NE, 98);
        const fs::path p2 = d.path / "iq3xxs.gguf";
        fixture::write(p2, meta(), {{"blk.0.ffn_gate_up_exps.weight", {(uint64_t) N, (uint64_t) (2 * FF), (uint64_t) NE}, IQ3_XXS, 1, 0, fuse(g2, u2, 98)},
                                     {"blk.0.ffn_down_exps.weight", {(uint64_t) FF, (uint64_t) N, (uint64_t) NE}, IQ2_XXS, 9}});
        const strata::GgufModel m2 = strata::GgufModel::open(p2.string());
        strata::core::ExpertSrc g2s, u2s;
        const bool ok = strata::core::find_gate_up(m2, 0, N, FF, g2s, u2s, err);
        const size_t h2 = (size_t) FF * 98;
        bool same2 = ok;
        for (int64_t e = 0; e < NE && same2; ++e) {
            const std::vector<uint8_t> ge(g2.begin() + (size_t) e * h2, g2.begin() + (size_t) (e + 1) * h2);
            const std::vector<uint8_t> ue(u2.begin() + (size_t) e * h2, u2.begin() + (size_t) (e + 1) * h2);
            same2 = payload(m2, g2s, (uint64_t) e * 2 * h2 + g2s.offset, h2) == ge &&
                    payload(m2, u2s, (uint64_t) e * 2 * h2 + u2s.offset, h2) == ue;
        }
        check(same2 && u2s.offset == (uint64_t) FF * 98, "IQ3_XXS gate/up: the same split, offset n_ff * 98");
    }

    // the layout check: the fused file passes, the separate one too
    strata::core::ModelGeometry g;
    g.family = strata::ModelFamily::Qwen35Moe;
    g.n_layers = 1;
    g.n_embd = N;
    g.n_ff = FF;
    g.n_ff_shexp = FF;
    g.n_expert = NE;
    g.n_head = 2;
    g.n_head_kv = 1;
    g.head_dim = 16;
    g.ssm_state_size = 8;
    g.ssm_k_heads = 2;
    g.ssm_v_heads = 4;
    g.ssm_value_dim = 32;
    g.ssm_conv_channels = 2 * 8 * 2 + 32;
    g.ssm_d_conv = 4;
    g.qsa_interval = 4;
    g.n_vocab = 8;
    // a file of the table's tensors, all F32, with the same experts: separate and fused
    std::vector<Tensor> ts;
    uint8_t seed = 1;
    for (const auto& w : strata::core::global_tensors(g)) ts.push_back({w.name, std::vector<uint64_t>(w.shape.begin(), w.shape.end()), 0, seed++});
    for (const auto& w : strata::core::layer_tensors(g, 0)) {
        if (w.name == "ffn_gate_exps.weight" || w.name == "ffn_up_exps.weight") continue;
        ts.push_back({"blk.0." + w.name, std::vector<uint64_t>(w.shape.begin(), w.shape.end()), 0, seed++});
    }
    const fs::path lay_sep = d.path / "lay_sep.gguf", lay_fus = d.path / "lay_fus.gguf";
    {
        std::vector<Tensor> s2 = ts;
        s2.push_back({"blk.0.ffn_gate_exps.weight", {(uint64_t) N, (uint64_t) FF, (uint64_t) NE}, 0, seed++});
        s2.push_back({"blk.0.ffn_up_exps.weight", {(uint64_t) N, (uint64_t) FF, (uint64_t) NE}, 0, seed++});
        fixture::write(lay_sep, meta(), s2);
        std::vector<Tensor> f2 = ts;
        const std::vector<uint64_t> wide = {(uint64_t) N, (uint64_t) (2 * FF), (uint64_t) NE}, narrow = {(uint64_t) N, (uint64_t) FF, (uint64_t) NE};
        f2.push_back({"blk.0.ffn_gate_up_exps.weight", wide, 0, seed++});
        fixture::write(lay_fus, meta(), f2);
        std::vector<Tensor> bad = ts;
        bad.push_back({"blk.0.ffn_gate_up_exps.weight", narrow, 0, seed++});
        fixture::write(d.path / "lay_bad.gguf", meta(), bad);
    }
    size_t n = 0;
    const strata::GgufModel l_sep = strata::GgufModel::open(lay_sep.string());
    const strata::GgufModel l_fus = strata::GgufModel::open(lay_fus.string());
    const strata::GgufModel l_bad = strata::GgufModel::open((d.path / "lay_bad.gguf").string());
    check(strata::core::check_gguf_layout(l_sep, g, err, &n), "layout: the separate gate/up file passes (" + err + ")");
    check(strata::core::check_gguf_layout(l_fus, g, err, &n), "layout: the fused gate_up file passes (" + err + ")");
    check(!strata::core::check_gguf_layout(l_bad, g, err, &n) && err.find("ffn_gate_up_exps.weight is [") != std::string::npos,
          "layout: a fused tensor of width n_ff is refused, naming it (" + err + ")");

    // refusals: one half alone; a fused tensor of the wrong width
    fixture::write(d.path / "half.gguf", meta(), {{"blk.0.ffn_gate_exps.weight", {(uint64_t) N, (uint64_t) FF, (uint64_t) NE}, IQ3_S, 3}});
    fixture::write(d.path / "narrow.gguf", meta(), {{"blk.0.ffn_gate_up_exps.weight", {(uint64_t) N, (uint64_t) FF, (uint64_t) NE}, IQ3_S, 1, 0, {}}});
    const strata::GgufModel m_half = strata::GgufModel::open((d.path / "half.gguf").string());
    const strata::GgufModel m_narrow = strata::GgufModel::open((d.path / "narrow.gguf").string());
    const bool half_refused = !strata::core::find_gate_up(m_half, 0, N, FF, gs, us, err);
    check(half_refused && err.find("ffn_up_exps.weight") != std::string::npos,
          "refuse: gate without up names ffn_up_exps (" + err + ")");
    const bool narrow_refused = !strata::core::find_gate_up(m_narrow, 0, N, FF, gs, us, err);
    check(narrow_refused && err.find("is not [") != std::string::npos,
          "refuse: a fused tensor of width n_ff (" + err + ")");

    std::printf("expert_names: %s\n", g_fail ? "FAIL" : "all ok");
    return g_fail ? 1 : 0;
}
