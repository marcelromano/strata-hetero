// Host-only unit test for include/strata/prefill/mi50_dense_f16_select.hpp:
// default OFF, gfx906 ON, RX gfx1100 refused, CUDA refused, and unaligned/unsupported shapes refused.
#include <cstdio>

#include "strata/prefill/mi50_dense_f16_select.hpp"

using strata::prefill::mi50_dense_f16::arch_supported;
using strata::prefill::mi50_dense_f16::flag_on;
using strata::prefill::mi50_dense_f16::selected;
using strata::prefill::mi50_dense_f16::shape_ok;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

int main() {
    // Switch parser: default OFF; =0/empty/other OFF; =1 ON.
    CHECK(!flag_on(nullptr));
    CHECK(!flag_on(""));
    CHECK(!flag_on("0"));
    CHECK(!flag_on("off"));
    CHECK(flag_on("1"));

    // Architecture selector: only gfx906 (with or without feature suffix).
    CHECK(arch_supported("gfx906"));
    CHECK(arch_supported("gfx906:sramecc-:xnack-"));
    CHECK(!arch_supported("gfx1100"));
    CHECK(!arch_supported("gfx1030"));
    CHECK(!arch_supported("gfx9060"));
    CHECK(!arch_supported(nullptr));

    // Default OFF: even on gfx906 with a supported shape.
    CHECK(!selected(true, nullptr, "gfx906", 128, 512, 256, 512, 0.0f));
    CHECK(!selected(true, "", "gfx906", 128, 512, 256, 512, 0.0f));
    CHECK(!selected(true, "0", "gfx906", 128, 512, 256, 512, 0.0f));

    // gfx906 ON with aligned shape (ldy == N and padded ldy).
    CHECK(selected(true, "1", "gfx906", 128, 512, 256, 512, 0.0f));
    CHECK(selected(true, "1", "gfx906:sramecc-:xnack-", 1, 256, 512, 320, 0.0f));

    // RX gfx1100 refused even with the flag ON.
    CHECK(!selected(true, "1", "gfx1100", 128, 512, 256, 512, 0.0f));

    // CUDA refused even with the flag ON and a gfx906-looking string.
    CHECK(!selected(false, "1", "gfx906", 128, 512, 256, 512, 0.0f));

    // Non-zero beta (accumulate into existing FP32 Y) falls back.
    CHECK(!selected(true, "1", "gfx906", 128, 512, 256, 512, 1.0f));

    // Unsupported/unaligned shapes fall back.
    CHECK(!shape_ok(0, 512, 256, 512));
    CHECK(!shape_ok(128, 0, 256, 512));
    CHECK(!shape_ok(128, 512, 0, 512));
    CHECK(!shape_ok(128, 513, 256, 520));   // N not multiple of 8
    CHECK(!shape_ok(128, 512, 250, 512));   // K not multiple of 8
    CHECK(!shape_ok(128, 512, 256, 524));   // ldy not multiple of 8
    CHECK(!shape_ok(128, 512, 256, 504));   // ldy < N
    CHECK(!selected(true, "1", "gfx906", 128, 513, 256, 520, 0.0f));
    CHECK(!selected(true, "1", "gfx906", 128, 512, 250, 512, 0.0f));

    // ldy == 0 means stride N (normalized by Gemm before selection).
    CHECK(shape_ok(128, 512, 256, 0));

    if (failed) {
        std::fprintf(stderr, "mi50_dense_f16_select_test: %d failed\n", failed);
        return 1;
    }
    std::printf("mi50_dense_f16_select_test: ok\n");
    return 0;
}
