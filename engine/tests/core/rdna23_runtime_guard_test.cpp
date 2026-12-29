// tests/core/rdna23_runtime_guard_test.cpp - host-only guard for the
// STRATA_HIP_GFX906 path of rdna23_opt.hpp: with STRATA_RDNA23_FATBIN absent
// or "0" (and STRATA_RDNA23 off), the integrated entry points must return
// before any HIP runtime query (cudaGetDevice / cudaGetDeviceProperties /
// cudaGetLastError).  Uses the stub runtime in rdna23_runtime_stub/.
#ifndef STRATA_HIP_GFX906
#define STRATA_HIP_GFX906 1
#endif
#ifndef STRATA_USE_HIP
#define STRATA_USE_HIP 1
#endif
#ifndef STRATA_Q4_OPT
#define STRATA_Q4_OPT 1
#endif

#include "strata/core/q4_opt.hpp"

#include <cstdio>
#include <cstdlib>

namespace stub = strata_rdna23_test_stub;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

static void set_env(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value != nullptr ? value : "");
#else
    if (value != nullptr) {
        setenv(name, value, 1);
    } else {
        unsetenv(name);
    }
#endif
}

static void exercise_entry_points() {
    CHECK(strata::core::rdna23_active_card() == strata::core::Rdna23Card::None);
    CHECK(!strata::core::rdna23_active());
    CHECK(!strata::core::rdna23_active_for(0));
    CHECK(!strata::core::rdna23_rx7900xt());
    CHECK(!strata::core::rdna23_rx6700xt());
    CHECK(!strata::core::rdna23_cpu_active());
    CHECK(!strata::core::rdna23_fatbin_active());
    CHECK(!strata::core::rdna23_fatbin_active_for(0));
    CHECK(!strata::core::q4_opt_enabled());
    strata::core::rdna23_warn_non_amd(0);
}

int main() {
    // Default configuration: all switches unset.
    set_env("STRATA_RDNA23", nullptr);
    set_env("STRATA_RDNA23_FATBIN", nullptr);
    set_env("STRATA_Q4_OPT", nullptr);
    set_env("STRATA_R9700_Q4", nullptr);
    set_env("STRATA_XTX_Q4", nullptr);
    set_env("STRATA_Q4_ARCH", nullptr);

    stub::reset_counts();
    exercise_entry_points();
    CHECK(stub::total_runtime_calls() == 0);

    // STRATA_RDNA23_FATBIN explicitly "0": still no runtime query.
    set_env("STRATA_RDNA23_FATBIN", "0");
    stub::reset_counts();
    exercise_entry_points();
    CHECK(stub::total_runtime_calls() == 0);

    // Positive control: STRATA_RDNA23_FATBIN=1 does reach the stub runtime
    // (gfx906 is refused, but the query itself must be observable).
    set_env("STRATA_RDNA23_FATBIN", "1");
    stub::reset_counts();
    CHECK(!strata::core::rdna23_fatbin_active());
    CHECK(stub::get_device_calls == 1);
    CHECK(stub::get_device_properties_calls == 1);

    if (fails != 0) {
        std::printf("%d check(s) failed\n", fails);
        return 1;
    }
    std::printf("rdna23_runtime_guard_test: ok\n");
    return 0;
}
