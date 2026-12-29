// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// tests/core/gfx11_decode_guards_test.cpp - host-only contract test for
// include/strata/core/gfx11_decode_guards.hpp (no GPU / no HIP runtime).
// Covers absent, empty, explicit and architecture-injected defaults, the
// probe short-circuit and the real verify-selector decision with stub probes.
#include "strata/core/gfx11_decode_guards.hpp"
#include "strata/core/gfx11_extra.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

static int g_fails = 0;
#define CHECK(cond) do { if (!(cond)) { std::printf("FAIL line %d: %s\n", __LINE__, #cond); ++g_fails; } } while (0)

static void unset_var(const char* k) {
#if defined(_WIN32)
    _putenv_s(k, "");
#else
    unsetenv(k);
#endif
}

static void put_var(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}

static bool has_kv(const std::vector<std::pair<std::string, std::string>>& t, const char* k, const char* v) {
    for (const auto& kv : t)
        if (kv.first == k && kv.second == v) return true;
    return false;
}

static std::string verify_cpp_path() {
    std::string p(__FILE__);
    std::replace(p.begin(), p.end(), '\\', '/');
    const std::size_t pos = p.rfind("/engine/tests/core/");
    return pos == std::string::npos ? "engine/src/core/verify.cpp" : p.substr(0, pos) + "/engine/src/core/verify.cpp";
}

int main() {
    using namespace strata::core;

    // 1. Independent opt-in parsing: only exact "1" is ON; nullptr, "", "0", "false", "2", "10" are OFF.
    CHECK(!gfx11_fatbin_opt_in(nullptr));
    CHECK(!gfx11_fatbin_opt_in(""));
    CHECK(!gfx11_fatbin_opt_in("0"));
    CHECK(!gfx11_fatbin_opt_in("false"));
    CHECK(!gfx11_fatbin_opt_in("2"));
    CHECK(!gfx11_fatbin_opt_in("10"));
    CHECK(gfx11_fatbin_opt_in("1"));
    CHECK(std::string(kGfx11FatbinOptInEnv) == "STRATA_GFX11_FATBIN_OPT_IN");

    // 2. Architecture: only gfx1100 (optionally suffixed); gfx906, other parts and CUDA strings are refused.
    CHECK(!gfx11_fatbin_arch_ok(nullptr));
    CHECK(!gfx11_fatbin_arch_ok(""));
    CHECK(gfx11_fatbin_arch_ok("gfx1100"));
    CHECK(gfx11_fatbin_arch_ok("gfx1100:sramecc-:xnack-"));
    CHECK(!gfx11_fatbin_arch_ok("gfx11000"));
    CHECK(!gfx11_fatbin_arch_ok("gfx906"));
    CHECK(!gfx11_fatbin_arch_ok("gfx906:sramecc-:xnack-"));
    CHECK(!gfx11_fatbin_arch_ok("gfx1030"));
    CHECK(!gfx11_fatbin_arch_ok("gfx1101"));
    CHECK(!gfx11_fatbin_arch_ok("gfx1102"));
    CHECK(!gfx11_fatbin_arch_ok("gfx1151"));
    CHECK(!gfx11_fatbin_arch_ok("gfx1201"));
    CHECK(!gfx11_fatbin_arch_ok("sm_86"));
    CHECK(!gfx11_fatbin_arch_ok("sm_90"));
    CHECK(!gfx11_fatbin_arch_ok("sm_120"));
    CHECK(!gfx11_fatbin_arch_ok("gfx1100", /*hip_runtime=*/false));

    // 3. The new opt-in is independent from the defaults injected today by gfx11_extra.hpp:
    //    the architecture-injected STRATA_VERIFY_ASYNC_LAUNCH/STRATA_DFLASH_WMMA stay untouched and never become
    //    this opt-in, while an explicit user value of the new variable is accepted only on gfx1100.
    const auto ex_linux = gfx11_discrete_exact_env("gfx1100", false, false);
    const auto ex_win = gfx11_discrete_exact_env("gfx1100", false, true);
    const auto wm = gfx11_discrete_wmma_env("gfx1100", false);
    CHECK(!has_kv(ex_linux, kGfx11FatbinOptInEnv, "1"));
    CHECK(!has_kv(ex_win, kGfx11FatbinOptInEnv, "1"));
    CHECK(!has_kv(wm, kGfx11FatbinOptInEnv, "1"));
    CHECK(has_kv(ex_win, "STRATA_VERIFY_ASYNC_LAUNCH", "1"));
    CHECK(has_kv(wm, "STRATA_DFLASH_WMMA", "1"));

    unset_var(kGfx11FatbinOptInEnv);
    unset_var("STRATA_VERIFY_ASYNC_LAUNCH");
    unset_var("STRATA_DFLASH_WMMA");

    // absent
    CHECK(!gfx11_fatbin_verify_async_from_env("gfx1100"));
    CHECK(!gfx11_fatbin_verify_async_from_env("gfx906"));
    // empty
    put_var(kGfx11FatbinOptInEnv, "");
    CHECK(!gfx11_fatbin_verify_async_from_env("gfx1100"));
    // explicit "0"/other values
    put_var(kGfx11FatbinOptInEnv, "0");
    CHECK(!gfx11_fatbin_verify_async_from_env("gfx1100"));
    put_var(kGfx11FatbinOptInEnv, "false");
    CHECK(!gfx11_fatbin_verify_async_from_env("gfx1100"));
    // architecture-injected legacy values only (no independent opt-in): path stays OFF
    unset_var(kGfx11FatbinOptInEnv);
    put_var("STRATA_VERIFY_ASYNC_LAUNCH", "1");
    put_var("STRATA_DFLASH_WMMA", "1");
    CHECK(!gfx11_fatbin_verify_async_from_env("gfx1100"));
    CHECK(!gfx11_fatbin_verify_async_from_env("gfx906"));
    // explicit independent opt-in: ON only on gfx1100, even with legacy values present or "0"
    put_var(kGfx11FatbinOptInEnv, "1");
    CHECK(gfx11_fatbin_verify_async_from_env("gfx1100"));
    CHECK(gfx11_fatbin_verify_async_from_env("gfx1100:sramecc-:xnack-"));
    CHECK(!gfx11_fatbin_verify_async_from_env("gfx906"));
    CHECK(!gfx11_fatbin_verify_async_from_env("gfx906:sramecc-:xnack-"));
    CHECK(!gfx11_fatbin_verify_async_from_env("gfx1030"));
    CHECK(!gfx11_fatbin_verify_async_from_env("gfx1101"));
    CHECK(!gfx11_fatbin_verify_async_from_env("gfx1102"));
    CHECK(!gfx11_fatbin_verify_async_from_env("gfx1151"));
    CHECK(!gfx11_fatbin_verify_async_from_env("gfx1201"));
    CHECK(!gfx11_fatbin_verify_async_from_env("sm_86"));
    CHECK(!gfx11_fatbin_verify_async_from_env(nullptr));
    CHECK(!gfx11_fatbin_verify_async_from_env(""));
    CHECK(!gfx11_fatbin_verify_async_from_env("gfx1100", /*hip_runtime=*/false));
    put_var("STRATA_VERIFY_ASYNC_LAUNCH", "0");
    CHECK(gfx11_fatbin_verify_async_from_env("gfx1100"));
    unset_var("STRATA_VERIFY_ASYNC_LAUNCH");
    unset_var("STRATA_DFLASH_WMMA");
    unset_var(kGfx11FatbinOptInEnv);

    // 4. Probe overload (stub HIP architecture query): default OFF short-circuits BEFORE the query.
    int probe_calls = 0;
    auto probe_1100 = [&probe_calls] { ++probe_calls; return "gfx1100"; };
    CHECK(!gfx11_fatbin_verify_async_enabled(nullptr, probe_1100));
    CHECK(!gfx11_fatbin_verify_async_enabled("", probe_1100));
    CHECK(!gfx11_fatbin_verify_async_enabled("0", probe_1100));
    CHECK(probe_calls == 0);
    CHECK(gfx11_fatbin_verify_async_enabled("1", probe_1100));
    CHECK(probe_calls == 1);
    CHECK(!gfx11_fatbin_verify_async_enabled("1", probe_1100, /*hip_runtime=*/false));
    CHECK(probe_calls == 1);   // HIP backend refusal also short-circuits before the probe

    // Stub device responses: gfx906, failed query (empty), and other parts stay OFF with the flag ON.
    const char* const bad_archs[] = {"gfx906", "gfx1030", "gfx1101", "gfx1102", "gfx1151", "gfx1201", "", nullptr};
    for (const char* arch : bad_archs) {
        int calls = 0;
        auto probe_other = [&calls, arch] { ++calls; return arch; };
        CHECK(!gfx11_fatbin_verify_async_enabled("1", probe_other));
        CHECK(calls == 1);
    }

    // 5. Per-device selector used by verify.cpp (real entry, stub device-property probe that returns the struct by
    //    value from a local, like the HIP probe): the default OFF path never calls the query, gfx1100 caches its
    //    answer per device and gfx906/failed queries stay OFF.  The stub forces the arch pointer to outlive the local
    //    property struct only if the selector copies/compares it while the returned value is alive.
    int dev_calls = 0;
    auto stub_arch = [&dev_calls](int d) -> Gfx11FatbinDeviceInfo {
        ++dev_calls;
        Gfx11FatbinDeviceInfo prop{};
        if (d == 2) return prop;          // simulated failed HIP query (ok == false)
        std::snprintf(prop.gcn_arch, sizeof prop.gcn_arch, "%s", d == 0 ? "gfx1100" : "gfx906");
        prop.ok = true;
        return prop;
    };
    CHECK(!gfx11_fatbin_verify_async_on_device(nullptr, 0, stub_arch));
    CHECK(!gfx11_fatbin_verify_async_on_device("", 0, stub_arch));
    CHECK(!gfx11_fatbin_verify_async_on_device("0", 0, stub_arch));
    CHECK(!gfx11_fatbin_verify_async_on_device("1", -1, stub_arch));
    CHECK(dev_calls == 0);
    CHECK(gfx11_fatbin_verify_async_on_device("1", 0, stub_arch));
    CHECK(dev_calls == 1);
    CHECK(gfx11_fatbin_verify_async_on_device("1", 0, stub_arch));   // cached per device
    CHECK(dev_calls == 1);
    CHECK(!gfx11_fatbin_verify_async_on_device("1", 1, stub_arch));  // gfx906 refused
    CHECK(!gfx11_fatbin_verify_async_on_device("1", 2, stub_arch));  // failed query refused
    CHECK(dev_calls == 3);

    // 6. STRATA_LAUNCH_PROBE diagnostics on the fatbin guard: with diagnostics enabled, the probe thread/query is
    //    allowed only on the opt-in HGL path (flag active + gfx1100); absent, empty or gfx906 keep the base direct
    //    launch behavior and do not touch the device query.
    CHECK(!gfx11_launch_probe_env_on(nullptr));
    CHECK(!gfx11_launch_probe_env_on(""));
    CHECK(!gfx11_launch_probe_env_on("0"));
    CHECK(gfx11_launch_probe_env_on("1"));
    put_var("STRATA_LAUNCH_PROBE", "1");
    const bool diag_on = gfx11_launch_probe_env_on(std::getenv("STRATA_LAUNCH_PROBE"));
    CHECK(diag_on);

    int diag_calls = 0;
    auto diag_probe = [&diag_calls](int d) -> Gfx11FatbinDeviceInfo {
        ++diag_calls;
        Gfx11FatbinDeviceInfo prop{};
        const char* arch = (d == 11 || d == 13 || d == 15) ? "gfx906" : "gfx1100";
        std::snprintf(prop.gcn_arch, sizeof prop.gcn_arch, "%s", arch);
        prop.ok = true;
        return prop;
    };
    // absent: gfx1100 and gfx906 stay on direct launch; no probe
    CHECK(!gfx11_fatbin_verify_async_on_device(nullptr, 10, diag_probe));
    CHECK(!gfx11_fatbin_verify_async_on_device(nullptr, 11, diag_probe));
    CHECK(!gfx11_fatbin_launch_probe_allowed(diag_on, false, true, false));
    CHECK(!gfx11_fatbin_launch_probe_allowed(diag_on, false, true, false));
    // empty: gfx1100 and gfx906 stay on direct launch; no probe
    CHECK(!gfx11_fatbin_verify_async_on_device("", 12, diag_probe));
    CHECK(!gfx11_fatbin_verify_async_on_device("", 13, diag_probe));
    CHECK(!gfx11_fatbin_launch_probe_allowed(diag_on, false, true, false));
    // active: only gfx1100 selects HGL and enables the diagnostic; gfx906 refuses and stays without probe
    const bool gfx1100_hgl = gfx11_fatbin_verify_async_on_device("1", 14, diag_probe);
    CHECK(gfx1100_hgl);
    CHECK(gfx11_fatbin_launch_probe_allowed(diag_on, false, true, gfx1100_hgl));
    const bool gfx906_hgl = gfx11_fatbin_verify_async_on_device("1", 15, diag_probe);
    CHECK(!gfx906_hgl);
    CHECK(!gfx11_fatbin_launch_probe_allowed(diag_on, false, true, gfx906_hgl));
    CHECK(diag_calls == 2);   // only the active flag reached the device query
    // pre windows never run the probe; non-fatbin HGL builds keep the base diagnostic with the flag off/on
    CHECK(!gfx11_fatbin_launch_probe_allowed(diag_on, true, true, true));
    CHECK(!gfx11_fatbin_launch_probe_allowed(false, false, true, true));
    CHECK(gfx11_fatbin_launch_probe_allowed(diag_on, false, false, false));
    // 7. First-doorbell log selection stays as in  even when the HGL diagnostic is disallowed (direct launch).
    {
        std::atomic<int> probe_count{0};
        CHECK(launch_probe_window_index(diag_on, true, probe_count) == -1);   // pre window
        for (int i = 0; i < 12; ++i)
            CHECK(launch_probe_window_index(diag_on, false, probe_count) == i);
        CHECK(probe_count.load() == 12);
        CHECK(!gfx11_fatbin_launch_probe_allowed(diag_on, false, true, false));   // gfx906 / fatbin direct launch
        CHECK(launch_probe_window_index(diag_on, false, probe_count) == 12);      // past the 12-window cutoff
        CHECK(launch_probe_window_index(false, false, probe_count) == -1);        // flag absent
        CHECK(probe_count.load() == 13);
    }
    // 8. Pure decision extracted from verify.cpp: window index, 12-window cutoff, and the separation between the
    //    first-doorbell log (never gated by probe_allowed) and the HGL diagnostic (gated by probe_allowed).
    {
        CHECK(kLaunchProbeWindowLimit == 12);
        std::atomic<int> probe_count{0};
        const auto pre_win = launch_probe_window(diag_on, true, probe_count);
        CHECK(pre_win.index == -1);
        CHECK(!pre_win.probe_this);
        CHECK(!pre_win.diagnostic_allowed(true));
        CHECK(!pre_win.first_doorbell_log(0));
        CHECK(probe_count.load() == 0);
        for (int i = 0; i < kLaunchProbeWindowLimit; ++i) {
            const auto w = launch_probe_window(diag_on, false, probe_count);
            CHECK(w.index == i);
            CHECK(w.probe_this);
            CHECK(!w.diagnostic_allowed(false));   // gfx906 / fatbin direct launch: no HIP query or helper thread
            CHECK(w.diagnostic_allowed(true));     // opt-in HGL path: diagnostics allowed
            CHECK(w.first_doorbell_log(0));        // first-doorbell log stays on with probe_allowed == false
            CHECK(!w.first_doorbell_log(1));
        }
        CHECK(probe_count.load() == kLaunchProbeWindowLimit);
        const auto past = launch_probe_window(diag_on, false, probe_count);
        CHECK(past.index == kLaunchProbeWindowLimit);
        CHECK(!past.probe_this);
        CHECK(!past.diagnostic_allowed(true));
        CHECK(!past.first_doorbell_log(0));
        const auto off = launch_probe_window(false, false, probe_count);
        CHECK(off.index == -1);
        CHECK(!off.probe_this);
        CHECK(!off.diagnostic_allowed(true));
        CHECK(!off.first_doorbell_log(0));
        CHECK(probe_count.load() == kLaunchProbeWindowLimit + 1);
    }
    // 9. Source contract on verify.cpp: the first-doorbell log and the cutoff must come from the pure helper, never
    //    from a re-coupling to probe_allowed or a hardcoded local cutoff ( of  / ).
    {
        std::ifstream in(verify_cpp_path());
        CHECK(in.good());
        std::string line, prev;
        int selectors = 0, diags = 0, doorbells = 0, local_cutoffs = 0;
        while (std::getline(in, line)) {
            if (line.find("strata::core::launch_probe_window(probe_on, pre, probe_count)") != std::string::npos) ++selectors;
            if (line.find("probe_win.diagnostic_allowed(probe_allowed)") != std::string::npos) ++diags;
            if (line.find("probe_win.first_doorbell_log(k)") != std::string::npos) ++doorbells;
            if (line.find("probe_idx < 12") != std::string::npos) ++local_cutoffs;
            if (line.find("the first doorbell") != std::string::npos) {
                CHECK(prev.find("probe_win.first_doorbell_log(k)") != std::string::npos);
                CHECK(prev.find("probe_allowed") == std::string::npos);
                CHECK(line.find("probe_allowed") == std::string::npos);
            }
            prev = line;
        }
        CHECK(selectors == 1);
        CHECK(diags == 2);
        CHECK(doorbells == 1);
        CHECK(local_cutoffs == 0);
    }
    put_var("STRATA_LAUNCH_PROBE", "");
    CHECK(!gfx11_launch_probe_env_on(std::getenv("STRATA_LAUNCH_PROBE")));
    unset_var("STRATA_LAUNCH_PROBE");

    if (g_fails == 0) std::printf("gfx11_decode_guards_test: OK\n");
    return g_fails == 0 ? 0 : 1;
}
