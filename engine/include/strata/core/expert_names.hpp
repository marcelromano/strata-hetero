// include/strata/core/expert_names.hpp - the routed-expert tensor names a qwen35moe file may carry, and the
// views of a fused `ffn_gate_up_exps` that read as separate `ffn_gate_exps` / `ffn_up_exps`.
//
// llama.cpp's qwen3next / qwen35moe loaders take either `ffn_gate_exps` + `ffn_up_exps` or one
// `ffn_gate_up_exps` (llama-arch.cpp LLM_TENSOR_FFN_GATE_UP_EXPS; create_tensor_gate_up_exps in
// llama-model.cpp), and its converter writes the fused one when gate and up are concatenated on ne1
// (`torch.cat([gate, up], dim=1)` of (n_expert, n_ff, n_embd), conversion/base.py).  So a fused expert
// block is [gate rows | up rows] for every expert: gate is the first n_ff rows of a row block and up the
// next n_ff.
//
// The i-quant formats are blocked along ne0 (256 values per block for IQ3_S/IQ3_XXS/IQ2_XXS/...), so a
// row is a whole number of blocks and the split falls on a block boundary: the views are byte offsets
// into the one tensor, no copy.  `fused_halves` gives those offsets; the loader keeps them in the same
// fields a separate tensor fills, so nothing downstream changes.
#pragma once

#include "strata/artifact/gguf_reader.hpp"

#include <cstdint>
#include <string>

namespace strata::core {

/// A tensor as the loader wants it, with where its rows start inside the shard's payload.
struct ExpertSrc {
    const TensorInfo* info = nullptr;
    uint64_t offset = 0;   // bytes from tensor_data(info)
    size_t shard = 0;
};

/// The bytes of one projection of one expert: `n_ff` rows, a row being t.shape[0] values in t's type.
inline uint64_t expert_role_bytes(const TensorInfo& t, int64_t n_ff) {
    const uint64_t row = tensor_payload_bytes(TensorInfo{"", {t.shape[0]}, t.type, 0});
    return row * (uint64_t) n_ff;
}

/// "blk.N.ffn_gate_exps.weight" / "blk.N.ffn_up_exps.weight" -> "blk.N.ffn_gate_up_exps.weight"; else "".
inline std::string fused_gate_up_of(const std::string& name) {
    for (const char* k : {"ffn_gate_exps.weight", "ffn_up_exps.weight"}) {
        const std::string s = k;
        if (name.size() > s.size() && name.compare(name.size() - s.size(), s.size(), s) == 0)
            return name.substr(0, name.size() - s.size()) + "ffn_gate_up_exps.weight";
    }
    return {};
}

/// Resolves `blk.<l>.ffn_gate_up_exps.weight`, or `ffn_gate_exps.weight` + `ffn_up_exps.weight` (fused first,
/// as llama.cpp's create_tensor_gate_up_exps tries it).  `n_in` is the row length (n_embd) and `n_ff` the
/// expert's intermediate width.
///
/// Fused: the tensor is [n_in, 2*n_ff, n_expert]; gate is rows [0, n_ff) and up rows [n_ff, 2*n_ff) of each
/// expert's block.  Per expert the block is 2*n_ff rows, so expert e starts at e * (2*n_ff*row) and up at
/// n_ff*row into it: the two views share the tensor and differ only by that offset.  The offset is a whole
/// number of quantized rows (n_ff rows of n_in values), so the block layout is untouched.
///
/// Returns false with `err` when neither form is present, or when the fused shape is not [n_in, 2*n_ff, ...].
inline bool find_gate_up(const GgufModel& m, int64_t layer, int64_t n_in, int64_t n_ff, ExpertSrc& gate,
                         ExpertSrc& up, std::string& err) {
    const std::string b = "blk." + std::to_string(layer) + ".";
    size_t sf = 0;
    if (const TensorInfo* tf = m.find(b + "ffn_gate_up_exps.weight", &sf)) {
        if (tf->shape.size() != 3 || tf->shape[0] != (uint64_t) n_in || tf->shape[1] != (uint64_t) (2 * n_ff)) {
            err = b + "ffn_gate_up_exps.weight is not [" + std::to_string(n_in) + ", " + std::to_string(2 * n_ff) +
                  ", n_expert]";
            return false;
        }
        const uint64_t half = expert_role_bytes(*tf, n_ff);
        if (half == 0) {
            err = b + "ffn_gate_up_exps.weight: a row of " + std::to_string(n_in) + " values is not whole blocks";
            return false;
        }
        gate = ExpertSrc{tf, 0, sf};
        up = ExpertSrc{tf, half, sf};
        return true;
    }
    size_t sg = 0, su = 0;
    if (const TensorInfo* tg = m.find(b + "ffn_gate_exps.weight", &sg)) {
        const TensorInfo* tu = m.find(b + "ffn_up_exps.weight", &su);
        if (!tu) {
            err = "missing " + b + "ffn_up_exps.weight";
            return false;
        }
        gate = ExpertSrc{tg, 0, sg};
        up = ExpertSrc{tu, 0, su};
        return true;
    }
    err = "missing " + b + "ffn_gate_exps.weight (no ffn_gate_up_exps.weight either)";
    return false;
}

}  // namespace strata::core
