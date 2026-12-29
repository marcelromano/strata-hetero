// tests/core/gfx11_wmma_exact_runtime_test.cpp - host-only guard for the
// runtime branch of gfx11_wmma_exact_select.hpp: with STRATA_GFX11_WMMA_EXACT
// absent or "0", the entry points must return before any HIP runtime query
// (cudaGetDevice / cudaGetDeviceProperties / cudaGetLastError).  Uses the stub
// runtime in gfx11_wmma_exact_stub/.
#ifndef STRATA_HIP_GFX906
#define STRATA_HIP_GFX906 1
#endif
#ifndef STRATA_USE_HIP
#define STRATA_USE_HIP 1
#endif

#include "strata/core/gfx11_wmma_exact_select.hpp"

#include <cstdio>
#include <cstdlib>

namespace stub = strata_gfx11_test_stub;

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

int main() {
    set_env("STRATA_GFX11_WMMA_EXACT", nullptr);

    // Default OFF: no runtime query at all.
    stub::reset_counts();
    CHECK(!strata::core::gfx11_wmma_exact_active());
    CHECK(!strata::core::gfx11_wmma_exact_active_for(0));
    CHECK(stub::total_runtime_calls() == 0);

    // Explicit "0": still no runtime query.
    set_env("STRATA_GFX11_WMMA_EXACT", "0");
    stub::reset_counts();
    CHECK(!strata::core::gfx11_wmma_exact_active());
    CHECK(!strata::core::gfx11_wmma_exact_active_for(0));
    CHECK(stub::total_runtime_calls() == 0);

    // Flag ON on gfx906: query happens, still refused.
    set_env("STRATA_GFX11_WMMA_EXACT", "1");
    stub::device_arch = "gfx906";
    stub::next_device = 0;
    stub::reset_counts();
    CHECK(!strata::core::gfx11_wmma_exact_active());
    CHECK(stub::get_device_calls == 1);
    CHECK(stub::get_device_properties_calls == 1);

    // Flag ON on gfx1100 (compiled archs gfx906,gfx1100): allowed.
    stub::device_arch = "gfx1100";
    stub::next_device = 1;
    stub::reset_counts();
    CHECK(strata::core::gfx11_wmma_exact_active());
    CHECK(stub::get_device_calls == 1);
    CHECK(stub::get_device_properties_calls == 1);

    // Same device is cached afterwards (no new runtime query).
    stub::reset_counts();
    CHECK(strata::core::gfx11_wmma_exact_active());
    CHECK(stub::get_device_calls == 1);
    CHECK(stub::get_device_properties_calls == 0);

    if (fails != 0) {
        std::printf("%d check(s) failed\n", fails);
        return 1;
    }
    std::printf("gfx11_wmma_exact_runtime_test: ok\n");
    return 0;
}
