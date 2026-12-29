// tests/core/gfx11_wmma_exact_dispatch_test.cpp - host-only dispatch coverage
// for the gfx1100 exact WMMA switch (dense, MoE gate/up, MoE down), compiled in
// three configurations via CMake defines:
//   STRATA_TEST_MODE_FATBIN : gfx906;gfx1100 fatbin (STRATA_HIP_GFX906 + STRATA_WMMA_GFX11)
//   STRATA_TEST_MODE_NATIVE : native HIP gfx1100 (no STRATA_HIP_GFX906)
//   STRATA_TEST_MODE_GFX906 : gfx906-only fatbin (no STRATA_WMMA_GFX11, fail-closed)
// Uses the stub runtime in gfx11_wmma_exact_stub/ (no GPU, no HIP runtime).
// The test defines the exact configuration it exercises, overriding any
// project-wide HIP fatbin definitions from the enclosing build.
#if defined(STRATA_TEST_MODE_FATBIN)
#undef STRATA_HIP_GFX906
#define STRATA_HIP_GFX906 1
#undef STRATA_WMMA_GFX11
#define STRATA_WMMA_GFX11 1
#undef STRATA_HIP_ARCHS
#undef STRATA_HIP_GFX906_ARCHS
#define STRATA_HIP_GFX906_ARCHS "gfx906,gfx1100"
#elif defined(STRATA_TEST_MODE_NATIVE)
#undef STRATA_HIP_GFX906
#undef STRATA_WMMA_GFX11
#undef STRATA_HIP_GFX906_ARCHS
#undef STRATA_HIP_ARCHS
#define STRATA_HIP_ARCHS "gfx1100"
#elif defined(STRATA_TEST_MODE_GFX906)
#undef STRATA_WMMA_GFX11
#undef STRATA_HIP_ARCHS
#undef STRATA_HIP_GFX906
#define STRATA_HIP_GFX906 1
#undef STRATA_HIP_GFX906_ARCHS
#define STRATA_HIP_GFX906_ARCHS "gfx906"
#endif
#ifndef STRATA_USE_HIP
#define STRATA_USE_HIP 1
#endif

#include "strata/core/kqp_amd.hpp"

#include <cstdio>
#include <cstdlib>

namespace stub = strata_gfx11_test_stub;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

static void set_env(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value != nullptr ? value : "");
#else
    if (value != nullptr) setenv(name, value, 1);
    else unsetenv(name);
#endif
}

// The MoE gate/up and down branches both call the shared rule with their own
// shape/type preconditions; this exercises both parameter sets.
static bool moe_gu_selected(bool kqp_wmma_moe, int cap_entries) {
    const bool shape_ok = true;   // L.had_block == 0 && L.tail_off == 0
    const bool type_ok = true;    // kqp_hip_wmma_moe_type_ok(L.gu_type) e.g. 10/11/12/23/42
    return strata::core::gfx11_wmma_moe_kernel_selected(kqp_wmma_moe, shape_ok, type_ok, cap_entries, 4);
}

static bool moe_down_selected(bool kqp_wmma_moe, int cap_entries) {
    const bool shape_ok = true;   // L.n_ff == 512 && L.had_block == 0 && L.tail_off == 0
    const bool type_ok = true;    // kqp_hip_wmma_moe_type_ok(L.d_type) e.g. 10/11/12/23/42
    return strata::core::gfx11_wmma_moe_kernel_selected(kqp_wmma_moe, shape_ok, type_ok, cap_entries, 4);
}

int main() {
    CHECK(!strata::core::gfx11_wmma_exact_flag_enabled(nullptr));
    CHECK(strata::core::gfx11_wmma_exact_flag_enabled("1"));

#if defined(STRATA_TEST_MODE_FATBIN)
    CHECK(strata::core::gfx11_wmma_exact_compiled());
    CHECK(STRATA_GFX11_WMMA_EXACT_COMPILED == 1);
    CHECK(STRATA_WMMA_KERNELS_ARCH_BUILT == 1);   // host pass sees the kernel declarations

    // Flag OFF: no selector runtime query and no WMMA path selected.
    set_env("STRATA_GFX11_WMMA_EXACT", nullptr);
    stub::device_arch = "gfx1100";
    stub::next_device = 0;
    stub::reset_counts();
    CHECK(!strata::core::gfx11_wmma_exact_active());
    CHECK(!strata::core::kqp_amd_wmma_dense());        // dense (single + pair)
    CHECK(!strata::core::kqp_amd_wmma_moe());          // MoE gate/up + down selectors
    CHECK(!strata::core::kqp_amd_dec());               // legacy gate/up precondition stays false
    CHECK(!strata::core::gfx11_wmma_moe_gu_branch(strata::core::kqp_amd_dec()));
    CHECK(!moe_gu_selected(strata::core::kqp_amd_wmma_moe(), 64));
    CHECK(!moe_down_selected(strata::core::kqp_amd_wmma_moe(), 64));
    CHECK(stub::total_runtime_calls() == 0);

    // Flag ON, gfx1100 (gfx906,gfx1100 fatbin): dense and BOTH MoE branches selected,
    // including gate/up even though kqp_amd_dec() is false on gfx1100.
    set_env("STRATA_GFX11_WMMA_EXACT", "1");
    stub::device_arch = "gfx1100";
    stub::next_device = 1;
    stub::reset_counts();
    CHECK(strata::core::gfx11_wmma_exact_active());
    CHECK(strata::core::kqp_amd_wmma_dense());
    CHECK(strata::core::kqp_amd_wmma_moe());
    CHECK(!strata::core::kqp_amd_dec());
    CHECK(strata::core::gfx11_wmma_moe_gu_branch(strata::core::kqp_amd_dec()));
    CHECK(moe_gu_selected(strata::core::kqp_amd_wmma_moe(), 64));
    CHECK(moe_down_selected(strata::core::kqp_amd_wmma_moe(), 64));
    CHECK(!moe_gu_selected(strata::core::kqp_amd_wmma_moe(), 3));
    CHECK(!moe_down_selected(strata::core::kqp_amd_wmma_moe(), 3));

    // Flag ON on gfx906: refused (dense and both MoE branches fail closed).
    stub::device_arch = "gfx906";
    stub::next_device = 2;
    stub::reset_counts();
    CHECK(!strata::core::gfx11_wmma_exact_active());
    CHECK(!strata::core::kqp_amd_wmma_dense());
    CHECK(!strata::core::kqp_amd_wmma_moe());
    CHECK(!strata::core::gfx11_wmma_moe_gu_branch(false));
    CHECK(!moe_gu_selected(strata::core::kqp_amd_wmma_moe(), 64));
    CHECK(!moe_down_selected(strata::core::kqp_amd_wmma_moe(), 64));

#elif defined(STRATA_TEST_MODE_NATIVE)
    CHECK(strata::core::gfx11_wmma_exact_compiled());
    CHECK(STRATA_GFX11_WMMA_EXACT_COMPILED == 1);
    CHECK(STRATA_WMMA_KERNELS_ARCH_BUILT == 1);

    // Flag OFF: selector short-circuits before any runtime query.
    set_env("STRATA_GFX11_WMMA_EXACT", nullptr);
    stub::device_arch = "gfx1100";
    stub::next_device = 0;
    stub::reset_counts();
    CHECK(!strata::core::gfx11_wmma_exact_active());
    CHECK(stub::total_runtime_calls() == 0);
    CHECK(!strata::core::kqp_amd_wmma_dense());
    CHECK(!strata::core::kqp_amd_wmma_moe());

    // Flag ON on native gfx1100: dense + both MoE branches selected without kqp_amd_dec().
    set_env("STRATA_GFX11_WMMA_EXACT", "1");
    stub::device_arch = "gfx1100";
    stub::next_device = 1;
    stub::reset_counts();
    CHECK(strata::core::gfx11_wmma_exact_active());
    CHECK(strata::core::kqp_amd_wmma_dense());
    CHECK(strata::core::kqp_amd_wmma_moe());
    CHECK(!strata::core::kqp_amd_dec());
    CHECK(strata::core::gfx11_wmma_moe_gu_branch(strata::core::kqp_amd_dec()));
    CHECK(moe_gu_selected(strata::core::kqp_amd_wmma_moe(), 64));
    CHECK(moe_down_selected(strata::core::kqp_amd_wmma_moe(), 64));

    // Flag ON on gfx906: refused in native builds too.
    stub::device_arch = "gfx906";
    stub::next_device = 2;
    stub::reset_counts();
    CHECK(!strata::core::gfx11_wmma_exact_active());
    CHECK(!strata::core::kqp_amd_wmma_dense());
    CHECK(!strata::core::kqp_amd_wmma_moe());
    CHECK(!strata::core::gfx11_wmma_moe_gu_branch(false));

#elif defined(STRATA_TEST_MODE_GFX906)
    // gfx906-only fatbin: dispatch is compiled out; the flag never returns true.
    CHECK(!strata::core::gfx11_wmma_exact_compiled());
    CHECK(STRATA_GFX11_WMMA_EXACT_COMPILED == 0);
    set_env("STRATA_GFX11_WMMA_EXACT", "1");
    stub::device_arch = "gfx1100";
    stub::next_device = 0;
    stub::reset_counts();
    CHECK(!strata::core::gfx11_wmma_exact_active());
    CHECK(!strata::core::gfx11_wmma_exact_active_for(0));
    CHECK(stub::total_runtime_calls() == 0);
    CHECK(!strata::core::kqp_amd_wmma_dense());
    CHECK(!strata::core::kqp_amd_wmma_moe());
    CHECK(!strata::core::gfx11_wmma_moe_gu_branch(false));
#else
#error "define one STRATA_TEST_MODE_*"
#endif

    if (fails != 0) {
        std::printf("%d check(s) failed\n", fails);
        return 1;
    }
    std::printf("gfx11_wmma_exact_dispatch_test: ok\n");
    return 0;
}
