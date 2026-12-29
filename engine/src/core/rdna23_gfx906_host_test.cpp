// src/core/rdna23_gfx906_host_test.cpp - host compile/link guard for the gfx906
// (and gfx906;gfx1100 fatbin) build: host TUs include strata/core/rdna23_opt.hpp,
// which uses the HIP runtime through the compat cuda_runtime.h.  The target gets
// that configuration from CMake without flags on CMAKE_CXX_FLAGS.
#include "strata/core/rdna23_opt.hpp"

#include <cstdio>

int main() {
    // Default switches off: no device query runs and the helpers answer false.
    if (strata::core::rdna23_cpu_active()) return 1;
    if (strata::core::rdna23_active_for(0)) return 2;
    std::puts("rdna23_gfx906_host_test: ok");
    return 0;
}
