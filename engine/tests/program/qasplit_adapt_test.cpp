// qasplit_adapt.hpp: the adaptive QaSplit rule of a --batch prompt read (synthetic: no model, no GPU).
// Ported from the fork's / rule (tools/server/qasplit-adapt.h, earlier implementation).
#include "strata/program/qasplit_adapt.hpp"

#include <cstdio>

using namespace strata::program;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

int main() {
    // ---- the settings: strict decimal, the two arms only, junk and negatives off
    CHECK(qasplit_decimal(nullptr) == 0);
    CHECK(qasplit_decimal("") == 0);
    CHECK(qasplit_decimal("4") == 4);
    CHECK(qasplit_decimal("-3") == 0);
    CHECK(qasplit_decimal(" 4") == 0);
    CHECK(qasplit_decimal("4x") == 0);
    CHECK(qasplit_decimal("99999999999999999999") == 0);   // overflow
    CHECK(qasplit_adapt_mode(nullptr) == 0);
    CHECK(qasplit_adapt_mode("0") == 0);
    CHECK(qasplit_adapt_mode("3") == 0);
    CHECK(qasplit_adapt_mode("1") == 1);
    CHECK(qasplit_adapt_mode("2") == 2);
    CHECK(qasplit_fixed_units("0") == 0);
    CHECK(qasplit_fixed_units("4") == 4);
    CHECK(qasplit_fixed_units("5000") == 1024);

    // ---- prompt left and context: a newly started slot is cold; from PROCESSING_PROMPT the counters are live
    CHECK(qasplit_prompt_left(false, 1000, 0) == 1000);
    CHECK(qasplit_prompt_left(false, 1000, 400) == 600);
    CHECK(qasplit_prompt_left(true, 1000, 400) == 1000);   // started: prompt.n_tokens() is not the pending prompt
    CHECK(qasplit_prompt_left(true, 1000, 2000) == 1000);
    CHECK(qasplit_prompt_left(false, 100, 400) == 0);      // never negative
    CHECK(qasplit_ctx(false, 400) == 400);
    CHECK(qasplit_ctx(true, 400) == 0);

    // ---- the units: 0 with nothing to split, fewer at long context or many decode rows
    CHECK(qasplit_units(2048, 1, 0, 0) == 0);              // no prompt left
    CHECK(qasplit_units(2048, 0, 8000, 0) == 0);           // no decode rows
    CHECK(qasplit_units(0, 1, 8000, 0) == 0);              // no chunk
    CHECK(qasplit_units(2048, 1, 4096, 0) == 0);           // fits in two chunks: nothing to split
    CHECK(qasplit_units(2048, 1, 8192, 0) == 4);           // short context, one decode row
    CHECK(qasplit_units(2048, 1, 8192, 16384) == 2);       // long context
    CHECK(qasplit_units(2048, 1, 16384, 0) == 2);          // long prompt
    CHECK(qasplit_units(2048, 3, 8192, 0) == 2);           // three decode rows
    CHECK(qasplit_units(2048, 8, 8192, 16384) == 2);

    // ---- the piece: off, unset or non-binding returns the piece unchanged (the production path)
    CHECK(qasplit_piece(2048, 2048, 2, 8192, 0, 0, 0) == 2048);
    CHECK(qasplit_piece(2048, 2048, 0, 8192, 0, 1, 0) == 2048);
    CHECK(qasplit_piece(2048, 2048, 2, 8192, 0, 1, 0) == 2048);   // cap 4 chunks == the piece: not binding
    CHECK(qasplit_piece(8192, 2048, 2, 8192, 0, 1, 0) == 8192);   // 4 chunks, cap 4 chunks
    CHECK(qasplit_piece(16384, 2048, 2, 8192, 16384, 1, 0) == 4096);   // long context: 2 chunks
    CHECK(qasplit_piece(16384, 2048, 3, 8192, 0, 1, 0) == 4096);       // three decode rows: 2 chunks
    CHECK(qasplit_piece(16384, 2048, 1, 8192, 0, 1, 0) == 8192);       // 4 chunks
    // the fixed arm (the control): exactly STRATA_QASPLIT_UB chunks
    CHECK(qasplit_piece(16384, 2048, 1, 8192, 0, 2, 3) == 6144);
    CHECK(qasplit_piece(16384, 2048, 1, 8192, 0, 2, 0) == 16384);       // no fixed count: nothing
    // a cap never goes below one chunk, and a piece is always a multiple of the chunk
    CHECK(qasplit_piece(4096, 2048, 1, 8192, 0, 2, 1) == 2048);
    for (int64_t c : {256, 1024, 2048})
        for (int64_t u : {1, 3, 8})
            CHECK(qasplit_piece(c * 16, c, 2, 1 << 20, 0, 2, (int32_t) u) % c == 0);

    if (fails) { std::printf("%d check(s) failed\n", fails); return 1; }
    std::printf("qasplit_adapt_test: all checks passed\n");
    return 0;
}
