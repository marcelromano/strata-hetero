// tests/core/gfx11_wmma_exact_select_test.cpp - host-only checks for the opt-in
// STRATA_GFX11_WMMA_EXACT selector: default OFF, gfx1100 ON, gfx906 refused,
// CUDA refused, null/empty refused.  No GPU needed.
#include "strata/core/gfx11_wmma_exact_select.hpp"

#include <cstdio>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

using strata::core::gfx11_wmma_exact_select;

int main() {
    // Default OFF: unset, empty or any value other than exactly "1".
    CHECK(!gfx11_wmma_exact_select(nullptr, true, "gfx1100", "gfx1100"));
    CHECK(!gfx11_wmma_exact_select("", true, "gfx1100", "gfx1100"));
    CHECK(!gfx11_wmma_exact_select("0", true, "gfx1100", "gfx1100"));
    CHECK(!gfx11_wmma_exact_select("true", true, "gfx1100", "gfx1100"));
    CHECK(!gfx11_wmma_exact_select("10", true, "gfx1100", "gfx1100"));
    CHECK(!gfx11_wmma_exact_select(" 1", true, "gfx1100", "gfx1100"));

    // Flag ON, gfx1100 in a native HIP build or gfx906;gfx1100 fatbin.
    CHECK(gfx11_wmma_exact_select("1", true, "gfx1100", "gfx1100"));
    CHECK(gfx11_wmma_exact_select("1", true, "gfx1100", "gfx906,gfx1100"));
    CHECK(gfx11_wmma_exact_select("1", true, "gfx1100", "gfx906;gfx1100"));
    CHECK(gfx11_wmma_exact_select("1", true, "gfx1100:xnack-", "gfx906,gfx1100"));
    CHECK(gfx11_wmma_exact_select("1", true, "gfx1100", "gfx1100,gfx906"));
    CHECK(gfx11_wmma_exact_select("1", true, "gfx1100", "gfx906,gfx1100:xnack-"));

    // gfx906 and devices/arch lists not carrying gfx1100 are refused.
    CHECK(!gfx11_wmma_exact_select("1", true, "gfx906", "gfx906,gfx1100"));
    CHECK(!gfx11_wmma_exact_select("1", true, "gfx906:xnack-", "gfx906,gfx1100"));
    CHECK(!gfx11_wmma_exact_select("1", true, "gfx1100", "gfx906"));
    CHECK(!gfx11_wmma_exact_select("1", true, "gfx1100", "gfx906,gfx11000"));
    CHECK(!gfx11_wmma_exact_select("1", true, "gfx11000", "gfx906,gfx1100"));
    CHECK(!gfx11_wmma_exact_select("1", true, "gfx1101", "gfx1100"));

    // CUDA builds are refused even with matching strings.
    CHECK(!gfx11_wmma_exact_select("1", false, "gfx1100", "gfx1100"));
    CHECK(!gfx11_wmma_exact_select("1", false, "gfx1100", "gfx906,gfx1100"));

    // Null/empty device arch or compiled arch list is refused.
    CHECK(!gfx11_wmma_exact_select("1", true, nullptr, "gfx1100"));
    CHECK(!gfx11_wmma_exact_select("1", true, "", "gfx1100"));
    CHECK(!gfx11_wmma_exact_select("1", true, "gfx1100", nullptr));
    CHECK(!gfx11_wmma_exact_select("1", true, "gfx1100", ""));
    CHECK(!gfx11_wmma_exact_select("1", true, nullptr, nullptr));

    // Host build (no HIP macros) never enables the runtime helper.
    CHECK(!strata::core::gfx11_wmma_exact_active());

    if (fails != 0) {
        std::printf("%d check(s) failed\n", fails);
        return 1;
    }
    std::printf("gfx11_wmma_exact_select_test: ok\n");
    return 0;
}
