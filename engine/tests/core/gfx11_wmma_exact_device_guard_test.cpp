// tests/core/gfx11_wmma_exact_device_guard_test.cpp - host-compiled check of
// the device-pass guard: the WMMA kernels are built for gfx11/gfx12 device code
// objects (including gfx1100) and omitted for a gfx906 device code object.
#include "strata/core/gfx11_wmma_exact_select.hpp"

#ifndef STRATA_TEST_EXPECT_ARCH_BUILT
#error "define STRATA_TEST_EXPECT_ARCH_BUILT"
#endif
static_assert(STRATA_WMMA_KERNELS_ARCH_BUILT == STRATA_TEST_EXPECT_ARCH_BUILT,
              "unexpected STRATA_WMMA_KERNELS_ARCH_BUILT");

int main() {
    return STRATA_WMMA_KERNELS_ARCH_BUILT == STRATA_TEST_EXPECT_ARCH_BUILT ? 0 : 1;
}
