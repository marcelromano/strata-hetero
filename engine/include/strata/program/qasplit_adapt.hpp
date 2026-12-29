// include/strata/program/qasplit_adapt.hpp - the adaptive QaSplit rule of a --batch prompt read (header-only:
// it is arithmetic).  Ported from the fork's tools/server/qasplit-adapt.h (earlier implementation, /) to
// Strata's own terms: the fork limits the rows of one scheduler iteration (n_batch) when decode rows share it
// with prompt rows; Strata decides the piece of a --batch prompt read (batch_read.hpp: the tokens read before
// the decoding slots run their windows), so the same rule caps that piece.
//
//   * no decode rows in flight, no prompt left, or a prompt that already fits in two chunks -> 0 units, the
//     cap does not bind and the read is exactly the production path;
//   * otherwise the budget is a number of prompt chunks that depends on the context length and on how many
//     decode rows are in flight: smaller chunks where every token costs more time.
//
// Opt-in: STRATA_QASPLIT_ADAPT = 1 (adaptive) | 2 (fixed at STRATA_QASPLIT_UB chunks, the control arm).
// Absent/zero/invalid = production.  Strict decimal, as the fork's decode-prio.h.

#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>

namespace strata::program {

/// Strict decimal: digits only, no sign, no spaces; anything else (or an overflow) is 0.
inline int32_t qasplit_decimal(const char* value) {
    if (!value || !*value) return 0;
    int64_t result = 0;
    for (const char* p = value; *p; ++p) {
        if (*p < '0' || *p > '9') return 0;
        result = result * 10 + (*p - '0');
        if (result > std::numeric_limits<int32_t>::max()) return 0;
    }
    return (int32_t) result;
}

/// 1 or 2: the two arms; 0 (or anything else) is off.
inline int32_t qasplit_adapt_mode(const char* value) {
    const int32_t mode = qasplit_decimal(value);
    return (mode == 1 || mode == 2) ? mode : 0;
}

/// The fixed arm's chunk count, at most 1024.
inline int32_t qasplit_fixed_units(const char* value) {
    const int32_t units = qasplit_decimal(value);
    return units > 0 ? std::min(units, 1024) : 0;
}

/// Prompt tokens still to read for a request: a slot that has just started carries the previous request's
/// length in its counters, so a newly started slot (not `started`) is taken as cold: whole prompt pending,
/// context 0.  From the moment it processes its prompt the counters are live.
inline int64_t qasplit_prompt_left(bool started, int64_t task_tokens, int64_t prompt_tokens) {
    const int64_t have = started ? 0 : std::max<int64_t>(0, prompt_tokens);
    return std::max<int64_t>(0, task_tokens - have);
}

inline int64_t qasplit_ctx(bool started, int64_t prompt_tokens) {
    return started ? 0 : std::max<int64_t>(0, prompt_tokens);
}

/// Chunk-sized prompt pieces a read may take while a decode is in flight; 0 = no limit.
/// At 16K of context or prompt a token of prefill costs more, so take fewer; with 3 or more decode rows in
/// flight every piece matters more, so drop to 2 (the smallest piece that still keeps both stages of a
/// two-stage pipeline busy).
inline int32_t qasplit_units(int64_t chunk, int64_t decode_rows, int64_t prompt_left, int64_t ctx) {
    if (chunk <= 0 || decode_rows <= 0 || prompt_left <= 0) return 0;
    if (prompt_left <= 2 * chunk) return 0;                       // nothing to split: two chunks is the pipeline's depth
    int32_t units = (ctx >= 16384 || prompt_left >= 16384) ? 2 : 4;
    if (decode_rows >= 3) units = std::max(2, units - 2);
    return units;
}

/// The piece of a --batch prompt read after the QaSplit rule: whole chunks, never below one chunk, never more
/// than `piece`.  `piece` is what batch_read_piece() already chose (a multiple of the chunk); a cap that does
/// not bind returns it unchanged, so the production path is byte-identical when the mode is off.
inline int64_t qasplit_piece(int64_t piece, int64_t chunk, int64_t decode_rows, int64_t prompt_left,
                             int64_t ctx, int32_t mode, int32_t fixed_units) {
    if (mode <= 0 || piece <= 0 || chunk <= 0 || decode_rows <= 0 || prompt_left <= 0) return piece;
    int64_t units = 0;
    if (mode == 2) {
        if (fixed_units <= 0) return piece;
        units = fixed_units;
    } else {
        units = qasplit_units(chunk, decode_rows, prompt_left, ctx);
        if (units <= 0) return piece;
    }
    int64_t cap = units * chunk;
    cap = std::max<int64_t>(cap, chunk);                          // a degenerate chunk count still reads one chunk
    if (cap >= piece) return piece;                               // the cap would not bind
    return cap / chunk * chunk;
}

}  // namespace strata::program
