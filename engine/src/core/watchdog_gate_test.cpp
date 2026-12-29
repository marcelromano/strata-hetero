// CPU-only unit test for the   opt-in watchdog fixes ().
// No GPU, no CUDA headers: exercises the real progress.hpp helpers used by generate.cpp.
// Build: g++ -std=c++17 -I engine/include engine/src/core/watchdog_gate_test.cpp -o watchdog_gate_test -pthread
#include "strata/core/progress.hpp"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <string>
#include <thread>

static int64_t session_phase_limit_s(uint64_t bytes) {  // same formula as core/conversation_file.cpp
    return std::min<int64_t>(3600, 60 + (int64_t) std::min<uint64_t>(bytes >> 22, 3600));
}

static void reset(strata::core::Progress& p) {
    p.beats.store(0);
    p.busy.store(false);
    p.where.store("idle");
    p.detail.store(-1);
    p.chunk.store(-1);
    p.since_ms.store(0);
    p.ticks.store(0);
    p.allow_until_ms.store(0);
}

// (a) synchronous 617 MiB session write on a contended disk: a single 16 MiB block write has no beat.
static void test_synchronous_write_allowance() {
    using namespace strata::core;
    Progress& p = progress();
    reset(p);
    p.busy.store(true);
    progress_at("writing a session file, MiB", 32);
    const int64_t t0 = progress_now_ms();
    const int64_t allowance = session_phase_limit_s(617ull << 20);
    assert(allowance == 214);

    progress_allow(0);  // : moving() cleared the allowance on every block
    const uint64_t last = p.beats.load();
    auto old = watchdog_check(p, last, 61, t0 + 61000);
    assert(old.abort);  // reproduces the w63-2h abort at 60 s
    assert(std::string(old.where) == "writing a session file, MiB" && old.detail == 32);

    progress_allow(allowance);  // : bounded, size-derived window for one blocking block write
    auto during = watchdog_check(p, p.beats.load(), 120, t0 + 120000);
    assert(!during.abort);
    auto after = watchdog_check(p, p.beats.load(), allowance + 1, t0 + (allowance + 1) * 1000);
    assert(after.abort);
    assert(std::string(after.where) == "writing a session file, MiB" && after.detail == 32);
    std::printf("test_synchronous_write_allowance: PASS (214 s bounded window, abort at 60 s before fix)\n");
}

// (b) BusyScope ending while the watchdog tick is deciding: never report/abort with stage "idle -1".
static void test_busyscope_reset_race() {
    using namespace strata::core;
    Progress& p = progress();
    int aborts_with_idle = 0;
    for (int i = 0; i < 200; ++i) {
        reset(p);
        p.busy.store(true);
        progress_at("decode");
        const uint64_t last = p.beats.load();
        const int64_t t0 = progress_now_ms();
        std::atomic<bool> go{false};
        std::thread scope([&] {
            while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
            p.busy.store(false);
            p.allow_until_ms.store(0);
            progress_at("idle");  // BusyScope destructor
        });
        go.store(true, std::memory_order_release);
        auto d = watchdog_check(p, last, 60, t0 + 60000);
        scope.join();
        if (d.abort && std::string(d.where) == "idle") ++aborts_with_idle;
    }
    assert(aborts_with_idle == 0);
    std::printf("test_busyscope_reset_race: PASS (200 iterations, no idle-stage abort)\n");
}

static void test_beat_and_scope_exit_recover() {
    using namespace strata::core;
    Progress& p = progress();
    reset(p);
    p.busy.store(true);
    progress_at("decode");
    progress_beat();
    const uint64_t last = p.beats.load();
    const int64_t t0 = progress_now_ms();
    assert(watchdog_check(p, last, 60, t0 + 60000).abort);
    progress_beat();  // a finished window / block landed
    assert(!watchdog_check(p, last, 60, t0 + 60000).abort);
    p.busy.store(false);
    progress_at("idle");
    assert(!watchdog_check(p, last, 60, t0 + 60000).abort);
    std::printf("test_beat_and_scope_exit_recover: PASS\n");
}

int main() {
    test_synchronous_write_allowance();
    test_busyscope_reset_race();
    test_beat_and_scope_exit_recover();
    std::printf("session-io watchdog gate CPU tests: PASS\n");
    return 0;
}
