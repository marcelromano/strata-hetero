// src/program/prefill_yield.hpp - STRATA_PREFILL_YIELD_TOKENS (--prefill-yield-tokens N): a prompt read beside decoding
// writer slots goes in sub-pieces of N tokens, and between two sub-pieces every writer runs exactly ONE decode step
// (token-budgeted, not timed).  Header-only: the rules are arithmetic, the engine wiring is in generate.cpp (the serve
// batch read) and q4lite/q4_serve_batch.hpp.
//
// Off (unset / 0): nothing here is asked and the read runs as before.  With no writer decoding beside the read, the
// read runs as before too (no extra pieces, no extra drains).
//
//   (teto de prompt no lote misto): this switch IS the mixed-batch prompt ceiling: beside decoding writer
// slots a prompt read never holds more than the effective N tokens before the writers get one decode step; with no
// writer decoding it does not limit the read.  The engine reports the effective setting in INFO as
// prefill_yield_tokens=<N> prefill_yield_exact=<0|1> (0 = off).  No second flag is needed.
//
// The grid.  A read runs in chunks: the prefill plan's chunk (--prefill-pipe on a layer split) or the buffers' chunk
// (--prefill), counted from the segment's start.  A sub-piece of a whole number of grid chunks reads exactly the chunks
// one run would, so the reader's bytes do not change.  N below one grid chunk:
//   - STRATA_PREFILL_YIELD_TOKENS_EXACT=1: the sub-piece is one grid chunk (the reader reads the same chunks as off;
//     the writers' rows never depend on the read, so greedy output is identical for both);
//   - otherwise (the fast form): the largest divisor of the grid chunk that is <= N, so every grid boundary is still a
//     sub-piece boundary (a BYIELD give-way and a resume land on the grid), but the reader reads smaller runs than off
//     (its rounding can differ; the writers' cannot).
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace strata::program::prefill_yield {

/// The effective N: `--prefill-yield-tokens` when given (cli >= 0), else STRATA_PREFILL_YIELD_TOKENS when set, else 512
/// when STRATA_Q4_ARCH=1 (arch_env non-zero), else 0 (off).  Anything below 0 (or not a number) is 0.
///
/// Runtime control (GET/POST /pd, server.py): the value is mutable per process.  The engine's prompt chunk `grid`
/// (the buffers' chunk, or the plan's chunk on a planned read) is Strata's equivalent of llama.cpp's n_ubatch
/// here: the floor of a non-zero request is `max(1, grid / 4)` (prefill_yield::floor_tokens), documented in
/// earlier prompt-ceiling result.  A request below the floor is refused by the engine (never applied).
inline int64_t tokens_setting(int64_t cli, const char* env, const char* arch_env = nullptr) {
    if (cli >= 0) return cli;
    if (env != nullptr && env[0] != '\0') {
        const long long v = std::atoll(env);
        return v > 0 ? (int64_t) v : 0;
    }
    if (arch_env != nullptr && arch_env[0] != '\0' && std::atoi(arch_env) != 0) return 512;
    return 0;
}

/// STRATA_PREFILL_YIELD_TOKENS_EXACT=1 (any non-zero number): the exact form.
inline bool exact_setting(const char* env) { return env != nullptr && std::atoi(env) != 0; }

/// The largest divisor of `grid` that is at most `n` (at least 1).
inline int64_t grid_divisor_at_most(int64_t grid, int64_t n) {
    grid = std::max<int64_t>(grid, 1);
    n = std::max<int64_t>(n, 1);
    if (n >= grid) return grid;
    for (int64_t d = n; d > 1; --d)
        if (grid % d == 0) return d;
    return 1;
}

/// What the read looks like when it starts (or after a sub-piece).
struct ReadState {
    int64_t tokens = 0;             ///< N (tokens_setting); <= 0: off
    bool exact = false;             ///< STRATA_PREFILL_YIELD_TOKENS_EXACT
    bool writers = false;           ///< at least one slot is decoding beside this read
    bool text_only = true;          ///< no picture in the request (pictures are read the usual way)
    bool other_concurrent = false;  ///< a concurrent-read mode runs this read instead (STRATA_BATCH_CONCURRENT_READ)
    bool lends_experts = false;     ///< the read borrows expert cache slots (no --no-prefill-borrow): the windows
                                    ///< between sub-pieces compute those experts on the CPU
    int64_t grid = 1;               ///< the read's chunk: the plan's chunk, else the buffers' chunk
};

/// Tokens of each sub-piece, or 0 for "not this read: the usual path".
/// The exact form also stays off where the writers' windows would see lent experts (computed on the CPU instead).
inline int64_t sub_piece(const ReadState& s) {
    if (s.tokens <= 0 || !s.writers || !s.text_only || s.other_concurrent) return 0;
    if (s.exact && s.lends_experts) return 0;
    const int64_t g = std::max<int64_t>(s.grid, 1);
    if (s.tokens >= g) return s.tokens / g * g;   // whole grid chunks (rounded down)
    return s.exact ? g : grid_divisor_at_most(g, s.tokens);
}

/// Strata floor for a non-zero runtime ceiling: a quarter of the prompt chunk grid (min 1), the equivalent of the
/// fork's n_ubatch / 4 where the prompt chunk is Strata's microbatch unit.
inline int64_t floor_tokens(int64_t grid) { return std::max<int64_t>(1, std::max<int64_t>(grid, 1) / 4); }

/// A prompt that fits in one grid chunk is indivisible in the mixed-batch sense (the fork's ubatch unit): it enters
/// whole, even above the requested ceiling, instead of being split at a grid divisor below the chunk.
inline bool prompt_indivisible(int64_t prompt_tokens, int64_t grid) {
    return prompt_tokens > 0 && prompt_tokens <= std::max<int64_t>(grid, 1);
}

/// The effective mixed-batch prompt cap reported by GET /pd: 0 when tokens <= 0 (off) or when the exact form does
/// not limit a lending read; otherwise the sub-piece the mixed read will actually use (rounded to the grid).
inline int64_t effective_cap(int64_t tokens, bool exact, int64_t grid, bool lends_experts = false,
                             bool text_only = true) {
    if (tokens <= 0) return 0;
    ReadState s;
    s.tokens = tokens;
    s.exact = exact;
    s.writers = true;
    s.text_only = text_only;
    s.lends_experts = lends_experts;
    s.grid = grid;
    const int64_t p = sub_piece(s);
    return p > 0 ? p : 0;
}

/// Whether `q` (a sub-piece end) is on the grid of a segment that starts at `a0` (a BYIELD is looked at only there).
inline bool on_grid(int64_t a0, int64_t q, int64_t grid) {
    grid = std::max<int64_t>(grid, 1);
    return q >= a0 && (q - a0) % grid == 0;
}

/// The end of the next sub-piece of [q, b0) (piece > 0).
inline int64_t piece_end(int64_t q, int64_t b0, int64_t piece) { return std::min(b0, q + std::max<int64_t>(piece, 1)); }

/// One decode round on the pipelined slot groups: every group active at the start owes one window; the round is over
/// when each of them was seen in flight (started) or went idle.  The caller pumps (may start) until done(), then
/// drains the pipeline.  A guard ends a round that cannot finish (nothing in flight for kIdleLimit pumps in a row: no
/// owing group can start), so the read never waits forever.
struct PipedRound {
    static constexpr int kIdleLimit = 64;
    std::vector<char> owe;
    int idle = 0;
    bool stuck = false;

    explicit PipedRound(size_t groups) : owe(groups, 0) {}

    /// Mark the groups that owe a window (active: group_active(gi)).
    template <class Active>
    void start(Active active) {
        for (size_t g = 0; g < owe.size(); ++g) owe[g] = active((int) g) ? 1 : 0;
    }

    /// After one pump: settle what it started.  Returns true when the round is over.
    template <class Inflight, class Active>
    bool after_pump(Inflight inflight, Active active, bool any_inflight) {
        bool left = false;
        for (size_t g = 0; g < owe.size(); ++g) {
            if (!owe[g]) continue;
            if (inflight((int) g) || !active((int) g)) owe[g] = 0;
            else left = true;
        }
        if (!left) return true;
        idle = any_inflight ? 0 : idle + 1;
        if (idle >= kIdleLimit) {
            stuck = true;
            return true;
        }
        return false;
    }

    bool owes_any() const {
        for (char c : owe)
            if (c) return true;
        return false;
    }
};

/// strata-q4-lite: the tokens of one prompt pass (its buffers hold cfg.chunk rows) - `chunk` when the switch is off,
/// no slot decodes, or N is not below the chunk; else the sub-piece (the exact form keeps the chunk).
inline int q4_pass_tokens(int chunk, int64_t tokens, bool exact, bool writers) {
    chunk = std::max(chunk, 1);
    ReadState s;
    s.tokens = tokens;
    s.exact = exact;
    s.writers = writers;
    s.grid = chunk;
    const int64_t p = sub_piece(s);
    return p > 0 && p < chunk ? (int) p : chunk;
}

}  // namespace strata::program::prefill_yield
