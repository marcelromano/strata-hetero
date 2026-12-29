// Host-only unit test for include/strata/prefill/mi50_expfused_plan.hpp:
// default OFF, gfx906 ON, RX gfx1100 refused, CUDA refused, T < 64 refused,
// unsupported dtype pair -> fallback, misaligned K -> fallback.
#include <cstdio>

#include "strata/prefill/mi50_expfused_plan.hpp"

using strata::prefill::mi50_expfused::arch_supported;
using strata::prefill::mi50_expfused::dtype_supported;
using strata::prefill::mi50_expfused::flag_on;
using strata::prefill::mi50_expfused::k_aligned;
using strata::prefill::mi50_expfused::pair_supported;
using strata::prefill::mi50_expfused::selected;
using strata::prefill::mi50_expfused::shape_ok;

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

    // Supported dtype pairs: Q4_K / Q8_0 and the int8-covered IQ formats.
    CHECK(dtype_supported(8));    // Q8_0
    CHECK(dtype_supported(12));   // Q4_K
    CHECK(dtype_supported(13));   // Q5_K
    CHECK(dtype_supported(14));   // Q6_K
    CHECK(dtype_supported(16));   // IQ2_XXS
    CHECK(dtype_supported(17));   // IQ2_XS
    CHECK(dtype_supported(18));   // IQ3_XXS
    CHECK(dtype_supported(20));   // IQ4_NL
    CHECK(dtype_supported(21));   // IQ3_S
    CHECK(dtype_supported(22));   // IQ2_S
    CHECK(dtype_supported(23));   // IQ4_XS
    CHECK(dtype_supported(42));   // Q2_0
    CHECK(!dtype_supported(0));   // F32
    CHECK(!dtype_supported(1));   // F16
    CHECK(!dtype_supported(19));  // IQ1_S (unsupported)
    CHECK(!dtype_supported(29));  // IQ1_M (unsupported)
    CHECK(pair_supported(12, 8));
    CHECK(pair_supported(16, 20));
    CHECK(!pair_supported(12, 1));
    CHECK(!pair_supported(1, 8));

    // Default OFF: even on gfx906 with a supported pair and shape.
    CHECK(!selected(true, nullptr, "gfx906", 128, 12, 8, 2560, 640));
    CHECK(!selected(true, "", "gfx906", 128, 12, 8, 2560, 640));
    CHECK(!selected(true, "0", "gfx906", 128, 12, 8, 2560, 640));

    // gfx906 ON with supported pair and aligned widths (prefix and feature suffix).
    CHECK(selected(true, "1", "gfx906", 128, 12, 8, 2560, 640));
    CHECK(selected(true, "1", "gfx906:sramecc-:xnack-", 64, 12, 8, 2560, 640));
    CHECK(selected(true, "1", "gfx906", 64, 16, 20, 2048, 512));

    // RX gfx1100 refused even with the flag ON.
    CHECK(!selected(true, "1", "gfx1100", 128, 12, 8, 2560, 640));

    // CUDA refused even with the flag ON and a gfx906-looking string.
    CHECK(!selected(false, "1", "gfx906", 128, 12, 8, 2560, 640));

    // T < 64 refused (decode/short chunks keep the current path).
    CHECK(!shape_ok(63, 2560, 640));
    CHECK(!shape_ok(0, 2560, 640));
    CHECK(!selected(true, "1", "gfx906", 63, 12, 8, 2560, 640));
    CHECK(!selected(true, "1", "gfx906", 1, 12, 8, 2560, 640));

    // Unsupported dtype pair falls back.
    CHECK(!selected(true, "1", "gfx906", 128, 1, 8, 2560, 640));
    CHECK(!selected(true, "1", "gfx906", 128, 12, 1, 2560, 640));
    CHECK(!selected(true, "1", "gfx906", 128, 29, 8, 2560, 640));

    // Misaligned K (or N) falls back.
    CHECK(k_aligned(2560));
    CHECK(k_aligned(640));
    CHECK(!k_aligned(250));
    CHECK(!k_aligned(0));
    CHECK(!k_aligned(-64));
    CHECK(!selected(true, "1", "gfx906", 128, 12, 8, 2550, 640));
    CHECK(!selected(true, "1", "gfx906", 128, 12, 8, 2560, 650));

    if (failed) {
        std::fprintf(stderr, "mi50_expfused_plan_test: %d failed\n", failed);
        return 1;
    }
    std::printf("mi50_expfused_plan_test: ok\n");
    return 0;
}
