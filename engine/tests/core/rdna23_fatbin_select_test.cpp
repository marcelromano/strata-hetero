// tests/core/rdna23_fatbin_select_test.cpp - host-only checks for the opt-in
// STRATA_RDNA23_FATBIN selector: default OFF, gfx1100 ON inside gfx906;gfx1100,
// gfx906 refused, CUDA refused, null/empty refused.  No GPU needed.
#include "strata/core/rdna23_fatbin_select.hpp"

#include <cstdio>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

using strata::core::rdna23_fatbin_select;

int main() {
    // Default OFF: unset, empty or any value other than exactly "1".
    CHECK(!rdna23_fatbin_select(nullptr, true, "gfx1100", "gfx906,gfx1100"));
    CHECK(!rdna23_fatbin_select("", true, "gfx1100", "gfx906,gfx1100"));
    CHECK(!rdna23_fatbin_select("0", true, "gfx1100", "gfx906,gfx1100"));
    CHECK(!rdna23_fatbin_select("true", true, "gfx1100", "gfx906,gfx1100"));
    CHECK(!rdna23_fatbin_select("10", true, "gfx1100", "gfx906,gfx1100"));

    // Flag ON, gfx1100 in a HIP fatbin that carries gfx906;gfx1100.
    CHECK(rdna23_fatbin_select("1", true, "gfx1100", "gfx906,gfx1100"));
    CHECK(rdna23_fatbin_select("1", true, "gfx1100", "gfx906;gfx1100"));
    CHECK(rdna23_fatbin_select("1", true, "gfx1100:xnack-", "gfx906,gfx1100"));
    CHECK(rdna23_fatbin_select("1", true, "gfx1100", "gfx1100,gfx906"));
    CHECK(rdna23_fatbin_select("1", true, "gfx1100", "gfx906,gfx1100:xnack-"));

    // gfx906 and devices/arch lists not carrying gfx1100 are refused.
    CHECK(!rdna23_fatbin_select("1", true, "gfx906", "gfx906,gfx1100"));
    CHECK(!rdna23_fatbin_select("1", true, "gfx906:xnack-", "gfx906,gfx1100"));
    CHECK(!rdna23_fatbin_select("1", true, "gfx1100", "gfx906"));
    CHECK(!rdna23_fatbin_select("1", true, "gfx1100", "gfx906,gfx11000"));
    CHECK(!rdna23_fatbin_select("1", true, "gfx11000", "gfx906,gfx1100"));

    // CUDA builds are refused even with matching strings.
    CHECK(!rdna23_fatbin_select("1", false, "gfx1100", "gfx906,gfx1100"));

    // Null/empty device arch or compiled arch list is refused.
    CHECK(!rdna23_fatbin_select("1", true, nullptr, "gfx906,gfx1100"));
    CHECK(!rdna23_fatbin_select("1", true, "", "gfx906,gfx1100"));
    CHECK(!rdna23_fatbin_select("1", true, "gfx1100", nullptr));
    CHECK(!rdna23_fatbin_select("1", true, "gfx1100", ""));
    CHECK(!rdna23_fatbin_select("1", true, nullptr, nullptr));

    if (fails != 0) {
        std::printf("%d check(s) failed\n", fails);
        return 1;
    }
    std::printf("rdna23_fatbin_select_test: ok\n");
    return 0;
}
