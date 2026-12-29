// ple_warm_plan_test (include/strata/core/ple_warm_plan.hpp): the STRATA_PLE_WARM strict opt-in and the
// single-flight PLE warm-up state machine (idle -> warming -> ready / failed), including deterministic
// concurrency regressions for every interleaving across resets, newer cycles, and throwing callbacks.
// Header-only, no GPU.
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#include "strata/core/ple_warm_plan.hpp"

using strata::core::PleWarmPlan;
using strata::core::PleWarmState;
using strata::core::ple_warm_enabled;
using strata::core::ple_warm_state_name;

namespace strata::core {
struct PleWarmPlanTestAccess {
    static void set_before_wait_hook(PleWarmPlan& plan, PleWarmPlan::TestBeforeWaitFn hook, void* ctx) {
        std::lock_guard<std::mutex> lk(plan.mu_);
        plan.before_wait_hook_ = hook;
        plan.before_wait_ctx_ = ctx;
    }
};
}  // namespace strata::core

static int g_fail = 0;
static constexpr auto kDeadline = std::chrono::seconds(5);

static void check(bool ok, const char* what) {
    std::printf("  %-78s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

static void fail_timeout(const char* what) {
    std::printf("  %-78s TIMEOUT\n", what);
    std::fflush(stdout);
    std::_Exit(2);
}

// Reusable latch that counts arrivals and blocks released waiters until opened.
struct BarrierHook {
    std::mutex mu;
    std::condition_variable cv;
    int target = 1;
    int arrived = 0;
    uint64_t last_gen = 0;
    bool open = false;

    explicit BarrierHook(int count = 1, bool start_open = false) : target(count), open(start_open) {}

    static void on_before_wait(uint64_t gen, void* ctx) {
        auto* self = static_cast<BarrierHook*>(ctx);
        std::unique_lock<std::mutex> lk(self->mu);
        self->last_gen = gen;
        ++self->arrived;
        self->cv.notify_all();
        if (!self->cv.wait_for(lk, kDeadline, [&] { return self->open; })) {
            fail_timeout("BarrierHook release wait");
        }
    }

    void wait_arrived(const char* what) {
        std::unique_lock<std::mutex> lk(mu);
        if (!cv.wait_for(lk, kDeadline, [&] { return arrived >= target; })) {
            fail_timeout(what);
        }
    }

    void release() {
        {
            std::lock_guard<std::mutex> lk(mu);
            open = true;
        }
        cv.notify_all();
    }

    int arrived_count() {
        std::lock_guard<std::mutex> lk(mu);
        return arrived;
    }

    uint64_t observed_gen() {
        std::lock_guard<std::mutex> lk(mu);
        return last_gen;
    }
};

struct Signal {
    std::mutex mu;
    std::condition_variable cv;
    bool set = false;

    void notify() {
        {
            std::lock_guard<std::mutex> lk(mu);
            set = true;
        }
        cv.notify_all();
    }

    void wait(const char* what) {
        std::unique_lock<std::mutex> lk(mu);
        if (!cv.wait_for(lk, kDeadline, [&] { return set; })) {
            fail_timeout(what);
        }
    }

    bool is_set() {
        std::lock_guard<std::mutex> lk(mu);
        return set;
    }
};

// Countdown that lets the test wait (with a deadline) for all worker threads to leave
// their contention body before joining them; a stuck run_once fails instead of hanging join().
struct Countdown {
    std::mutex mu;
    std::condition_variable cv;
    int remaining;

    explicit Countdown(int count) : remaining(count) {}

    void done() {
        {
            std::lock_guard<std::mutex> lk(mu);
            --remaining;
        }
        cv.notify_all();
    }

    void wait(const char* what) {
        std::unique_lock<std::mutex> lk(mu);
        if (!cv.wait_for(lk, kDeadline, [&] { return remaining == 0; })) {
            fail_timeout(what);
        }
    }
};

static void run_cycles_after_reset(PleWarmPlan& plan, const std::vector<bool>& cycles_ready,
                                   bool leave_last_warming, uint64_t& last_gen) {
    last_gen = 0;
    for (std::size_t i = 0; i < cycles_ready.size(); ++i) {
        const uint64_t g = plan.try_begin();
        check(g != 0, "follow-up cycle begins");
        last_gen = g;
        const bool last = (i + 1 == cycles_ready.size());
        if (last && leave_last_warming) break;
        const bool done = cycles_ready[i] ? plan.mark_ready(g) : plan.mark_failed(g);
        check(done, "follow-up cycle completes");
        if (!last) {
            check(plan.reset(), "reset between follow-up cycles");
        }
    }
}

int main() {
    // 1. Flag: strict opt-in, default OFF.
    check(!ple_warm_enabled(nullptr), "STRATA_PLE_WARM unset is off");
    check(!ple_warm_enabled(""), "empty value is off");
    check(!ple_warm_enabled("0"), "\"0\" is off");
    check(!ple_warm_enabled("true"), "\"true\" is off");
    check(!ple_warm_enabled("10"), "\"10\" is off (not exact \"1\")");
    check(!ple_warm_enabled(" 1"), "whitespace-prefixed value is off");
    check(!ple_warm_enabled("1 "), "trailing space is off");
    check(!ple_warm_enabled("2"), "\"2\" is off");
    check(ple_warm_enabled("1"), "\"1\" is on");
    check(ple_warm_state_name(PleWarmState::Idle)[0] == 'i', "state name idle");
    check(ple_warm_state_name(PleWarmState::Warming)[0] == 'w', "state name warming");
    check(ple_warm_state_name(PleWarmState::Ready)[0] == 'r', "state name ready");
    check(ple_warm_state_name(PleWarmState::Failed)[0] == 'f', "state name failed");

    // 2. Happy path: idle -> warming -> ready, single winner.
    {
        PleWarmPlan plan;
        check(plan.state() == PleWarmState::Idle, "initial state is idle");
        check(!plan.mark_ready(1) && plan.state() == PleWarmState::Idle, "mark_ready ignored on idle");
        check(!plan.mark_failed(1) && plan.state() == PleWarmState::Idle, "mark_failed ignored on idle");
        check(!plan.wait_ready() && plan.state() == PleWarmState::Idle,
              "wait_ready on idle returns false, does not block");
        const uint64_t g1 = plan.try_begin();
        check(g1 != 0, "first try_begin wins idle -> warming");
        check(plan.state() == PleWarmState::Warming, "state is warming after try_begin");
        check(plan.try_begin() == 0, "second try_begin refused while warming");
        check(!plan.reset() && plan.state() == PleWarmState::Warming, "reset refused while warming");
        check(plan.mark_ready(g1), "mark_ready wins warming -> ready");
        check(plan.state() == PleWarmState::Ready, "state is ready after mark_ready");
        check(!plan.mark_failed(g1) && plan.state() == PleWarmState::Ready, "mark_failed ignored once ready");
        check(plan.try_begin() == 0, "try_begin refused once ready");
        check(plan.wait_ready(), "wait_ready returns true in ready");
        check(plan.reset() && plan.state() == PleWarmState::Idle, "reset returns ready to idle");
        const uint64_t g2 = plan.try_begin();
        check(g2 != 0 && g2 != g1, "gate can be armed again after reset with a new generation");
        check(plan.mark_ready(g2), "second cycle completes");
    }

    // 3. Failure path: warming -> failed, terminal until reset.
    {
        PleWarmPlan plan;
        const uint64_t g1 = plan.try_begin();
        check(g1 != 0, "begin for failure path");
        check(plan.mark_failed(g1), "mark_failed wins warming -> failed");
        check(plan.state() == PleWarmState::Failed, "state is failed");
        check(plan.try_begin() == 0, "try_begin refused while failed");
        check(!plan.mark_ready(g1) && plan.state() == PleWarmState::Failed, "mark_ready ignored while failed");
        check(!plan.wait_ready(), "wait_ready returns false in failed");
        check(plan.reset() && plan.state() == PleWarmState::Idle, "reset returns failed to idle");
        const uint64_t g2 = plan.try_begin();
        check(g2 != 0 && plan.mark_ready(g2), "retry after failure can complete");
    }

    // 4. Deterministic wait_ready: waiter captures g1 while warming, waits, and wakes on ready.
    {
        PleWarmPlan plan;
        BarrierHook hook(1, false);
        strata::core::PleWarmPlanTestAccess::set_before_wait_hook(plan, &BarrierHook::on_before_wait, &hook);
        const uint64_t g1 = plan.try_begin();
        check(g1 != 0, "begin for waiter test");
        Signal waiter_done;
        std::atomic<bool> result{false};
        std::thread waiter([&] {
            result.store(plan.wait_ready());
            waiter_done.notify();
        });
        hook.wait_arrived("wait_ready waiter captured cycle");
        check(hook.observed_gen() == g1, "wait_ready captured active generation g1");
        check(!waiter_done.is_set(), "wait_ready stays blocked while warming");
        hook.release();
        check(plan.mark_ready(g1), "mark_ready wakes the waiter");
        waiter_done.wait("wait_ready waiter finishes after mark_ready");
        waiter.join();
        check(result.load(), "waiter observes ready and returns true");
    }

    // 5. Deterministic run_once contention: 1 owner, N-1 confirmed joiners, all observe true.
    {
        PleWarmPlan plan;
        constexpr int kThreads = 8;
        BarrierHook hook(kThreads - 1, true);
        strata::core::PleWarmPlanTestAccess::set_before_wait_hook(plan, &BarrierHook::on_before_wait, &hook);
        Signal owner_entered;
        Signal allow_owner_finish;
        std::atomic<int> calls{0};
        std::vector<int> results(kThreads, -1);
        std::vector<std::thread> threads;
        Countdown threads_done(kThreads);
        for (int i = 0; i < kThreads; ++i) {
            threads.emplace_back([&, i] {
                const bool ok = plan.run_once([&] {
                    calls.fetch_add(1);
                    owner_entered.notify();
                    allow_owner_finish.wait("owner finish gate (ready)");
                    return true;
                });
                results[static_cast<std::size_t>(i)] = ok ? 1 : 0;
                threads_done.done();
            });
        }
        owner_entered.wait("run_once owner entered");
        hook.wait_arrived("all run_once joiners captured active cycle");
        allow_owner_finish.notify();
        threads_done.wait("run_once contention threads completed");
        for (auto& t : threads) t.join();
        bool all_ok = true;
        for (int r : results) all_ok = all_ok && r == 1;
        check(calls.load() == 1, "run_once executes the warm-up exactly once under contention");
        check(hook.arrived_count() == kThreads - 1, "all N-1 callers joined the active cycle");
        check(all_ok, "all concurrent run_once callers observe true");
        check(plan.state() == PleWarmState::Ready, "state is ready after concurrent run_once");
    }

    // 6. Deterministic run_once failure: 1 owner, N-1 confirmed joiners, all observe false.
    {
        PleWarmPlan plan;
        constexpr int kThreads = 6;
        BarrierHook hook(kThreads - 1, true);
        strata::core::PleWarmPlanTestAccess::set_before_wait_hook(plan, &BarrierHook::on_before_wait, &hook);
        Signal owner_entered;
        Signal allow_owner_finish;
        std::atomic<int> calls{0};
        std::vector<int> results(kThreads, -1);
        std::vector<std::thread> threads;
        Countdown threads_done(kThreads);
        for (int i = 0; i < kThreads; ++i) {
            threads.emplace_back([&, i] {
                const bool ok = plan.run_once([&] {
                    calls.fetch_add(1);
                    owner_entered.notify();
                    allow_owner_finish.wait("owner finish gate (failed)");
                    return false;
                });
                results[static_cast<std::size_t>(i)] = ok ? 1 : 0;
                threads_done.done();
            });
        }
        owner_entered.wait("failing run_once owner entered");
        hook.wait_arrived("all failing run_once joiners captured active cycle");
        allow_owner_finish.notify();
        threads_done.wait("failing run_once contention threads completed");
        for (auto& t : threads) t.join();
        bool all_false = true;
        for (int r : results) all_false = all_false && r == 0;
        check(calls.load() == 1, "failing run_once executes the warm-up exactly once");
        check(hook.arrived_count() == kThreads - 1, "all N-1 callers joined the failing cycle");
        check(all_false, "all concurrent callers observe the failed verdict");
        check(plan.state() == PleWarmState::Failed, "state is failed after a failing warm-up");
        int extra = 0;
        check(!plan.run_once([&] { ++extra; return true; }), "run_once after failure returns false");
        check(extra == 0, "failed gate never reruns the callback without reset");
    }

    // 7. Deterministic throwing callback: confirmed waiter joins before throw; owner rethrows, waiter gets false.
    {
        PleWarmPlan plan;
        BarrierHook hook(1, true);
        strata::core::PleWarmPlanTestAccess::set_before_wait_hook(plan, &BarrierHook::on_before_wait, &hook);
        Signal owner_entered;
        Signal allow_throw;
        Signal waiter_done;
        std::atomic<bool> waiter_result{true};
        std::atomic<bool> owner_threw{false};
        std::thread owner([&] {
            try {
                plan.run_once([&]() -> bool {
                    owner_entered.notify();
                    allow_throw.wait("owner throw gate");
                    throw std::runtime_error("warm-up failed");
                });
            } catch (const std::runtime_error&) {
                owner_threw.store(true);
            }
        });
        owner_entered.wait("throwing owner entered");
        std::thread waiter([&] {
            waiter_result.store(plan.wait_ready());
            waiter_done.notify();
        });
        hook.wait_arrived("waiter captured throwing cycle before throw");
        allow_throw.notify();
        waiter_done.wait("waiter woke after throwing callback");
        owner.join();
        waiter.join();
        check(owner_threw.load(), "run_once rethrows the callback exception");
        check(plan.state() == PleWarmState::Failed, "throwing callback marks the gate failed");
        check(!waiter_result.load(), "waiter wakes on failure with false");
    }

    // 8. Stale completion from an earlier cycle cannot overwrite a newer warming, ready, or idle cycle ( ).
    {
        PleWarmPlan plan;
        const uint64_t g1 = plan.try_begin();
        check(g1 != 0, "cycle 1 begins with a non-zero generation");
        check(plan.mark_failed(g1) && plan.state() == PleWarmState::Failed, "cycle 1 fails");
        check(plan.reset() && plan.state() == PleWarmState::Idle, "reset clears cycle 1 to idle");
        const uint64_t g2 = plan.try_begin();
        check(g2 != 0 && g2 != g1, "cycle 2 begins with a fresh generation");
        check(!plan.mark_ready(g1) && plan.state() == PleWarmState::Warming,
              "late mark_ready(g1) ignored while cycle 2 warms");
        check(!plan.mark_failed(g1) && plan.state() == PleWarmState::Warming,
              "late mark_failed(g1) ignored while cycle 2 warms");
        check(!plan.mark_ready(0) && plan.state() == PleWarmState::Warming,
              "zero generation token is rejected");
        check(plan.mark_ready(g2) && plan.state() == PleWarmState::Ready,
              "matching mark_ready(g2) completes cycle 2");
        check(!plan.mark_failed(g1) && plan.state() == PleWarmState::Ready,
              "late mark_failed(g1) ignored once cycle 2 is ready");
        check(!plan.mark_ready(g1) && plan.state() == PleWarmState::Ready,
              "late mark_ready(g1) ignored once cycle 2 is ready");
        check(plan.reset() && plan.state() == PleWarmState::Idle, "reset clears cycle 2 to idle");
        check(!plan.mark_ready(g2) && !plan.mark_failed(g2) && plan.state() == PleWarmState::Idle,
              "stale g2 tokens ignored after reset clears active generation");
    }

    // 9. wait_ready preserves cycle outcome across reset and newer cycles ( ).
    {
        PleWarmPlan plan;
        BarrierHook hook(1, false);
        strata::core::PleWarmPlanTestAccess::set_before_wait_hook(plan, &BarrierHook::on_before_wait, &hook);
        const uint64_t g1 = plan.try_begin();
        Signal done;
        std::atomic<int> result{-1};
        std::thread waiter([&] {
            result.store(plan.wait_ready() ? 1 : 0);
            done.notify();
        });
        hook.wait_arrived("wait_ready ready->reset waiter paused");
        check(plan.mark_ready(g1) && plan.reset() && plan.state() == PleWarmState::Idle,
              "g1 ready and reset to idle before waiter enters wait");
        hook.release();
        done.wait("wait_ready ready->reset waiter completed");
        waiter.join();
        check(result.load() == 1, "wait_ready keeps ready verdict across reset to idle");
    }
    {
        PleWarmPlan plan;
        BarrierHook hook(1, false);
        strata::core::PleWarmPlanTestAccess::set_before_wait_hook(plan, &BarrierHook::on_before_wait, &hook);
        const uint64_t g1 = plan.try_begin();
        Signal done;
        std::atomic<int> result{-1};
        std::thread waiter([&] {
            result.store(plan.wait_ready() ? 1 : 0);
            done.notify();
        });
        hook.wait_arrived("wait_ready failed->reset waiter paused");
        check(plan.mark_failed(g1) && plan.reset() && plan.state() == PleWarmState::Idle,
              "g1 failed and reset to idle before waiter enters wait");
        hook.release();
        done.wait("wait_ready failed->reset waiter completed");
        waiter.join();
        check(result.load() == 0, "wait_ready keeps failed verdict across reset to idle");
    }
    {
        PleWarmPlan plan;
        BarrierHook hook(1, false);
        strata::core::PleWarmPlanTestAccess::set_before_wait_hook(plan, &BarrierHook::on_before_wait, &hook);
        const uint64_t g1 = plan.try_begin();
        Signal done;
        std::atomic<int> result{-1};
        std::thread waiter([&] {
            result.store(plan.wait_ready() ? 1 : 0);
            done.notify();
        });
        hook.wait_arrived("wait_ready failed->newer ready waiter paused");
        check(plan.mark_failed(g1) && plan.reset(), "g1 failed and reset");
        uint64_t g2 = 0;
        run_cycles_after_reset(plan, {true}, false, g2);
        hook.release();
        done.wait("wait_ready failed->newer ready waiter completed");
        waiter.join();
        check(g2 != g1 && plan.state() == PleWarmState::Ready, "newer cycle 2 is ready");
        check(result.load() == 0, "wait_ready keeps failed verdict despite newer ready cycle");
    }
    {
        PleWarmPlan plan;
        BarrierHook hook(1, false);
        strata::core::PleWarmPlanTestAccess::set_before_wait_hook(plan, &BarrierHook::on_before_wait, &hook);
        const uint64_t g1 = plan.try_begin();
        Signal done;
        std::atomic<int> result{-1};
        std::thread waiter([&] {
            result.store(plan.wait_ready() ? 1 : 0);
            done.notify();
        });
        hook.wait_arrived("wait_ready multi-cycle waiter paused");
        check(plan.mark_failed(g1) && plan.reset(), "g1 failed and reset");
        uint64_t last_gen = 0;
        run_cycles_after_reset(plan, {true, false, true}, true, last_gen);
        hook.release();
        done.wait("wait_ready multi-cycle waiter completed");
        waiter.join();
        check(last_gen != g1 && plan.state() == PleWarmState::Warming,
              "several complete cycles elapsed and a fourth is warming before resume");
        check(result.load() == 0, "wait_ready keeps its own failed verdict across newer cycles");
    }

    // 10. run_once joiner gap regression ( ): joiner pauses after capturing cycle and before cv.wait;
    //     owner completes/fails/throws, reset() runs and a new cycle starts (warming or opposite verdict).
    //     Joiner must not hang and must return the exact verdict of the cycle it joined.
    {
        PleWarmPlan plan;
        BarrierHook hook(1, false);
        strata::core::PleWarmPlanTestAccess::set_before_wait_hook(plan, &BarrierHook::on_before_wait, &hook);
        Signal owner_entered;
        Signal allow_owner_finish;
        Signal owner_done;
        Signal joiner_done;
        std::atomic<int> owner_res{-1}, joiner_res{-1};
        std::thread owner([&] {
            owner_res.store(plan.run_once([&] {
                owner_entered.notify();
                allow_owner_finish.wait("run_once operation-case-3 ready owner");
                return true;
            }) ? 1 : 0);
            owner_done.notify();
        });
        owner_entered.wait("run_once operation-case-3 ready owner entered");
        std::thread joiner([&] {
            joiner_res.store(plan.run_once([&] { return false; }) ? 1 : 0);
            joiner_done.notify();
        });
        hook.wait_arrived("run_once operation-case-3 joiner paused after capturing ready cycle");
        allow_owner_finish.notify();
        owner_done.wait("run_once operation-case-3 ready owner completed");
        check(plan.reset(), "reset after owner ready while joiner paused");
        uint64_t g2 = 0;
        run_cycles_after_reset(plan, {false}, true, g2);
        hook.release();
        joiner_done.wait("run_once operation-case-3 joiner completed without hanging (ready->warming)");
        owner.join();
        joiner.join();
        check(owner_res.load() == 1 && joiner_res.load() == 1,
              "run_once joiner keeps ready verdict across reset and newer warming cycle");
        check(plan.mark_failed(g2), "cleanup newer warming cycle g2");
    }
    {
        PleWarmPlan plan;
        BarrierHook hook(1, false);
        strata::core::PleWarmPlanTestAccess::set_before_wait_hook(plan, &BarrierHook::on_before_wait, &hook);
        Signal owner_entered;
        Signal allow_owner_finish;
        Signal owner_done;
        Signal joiner_done;
        std::atomic<int> owner_res{-1}, joiner_res{-1};
        std::thread owner([&] {
            owner_res.store(plan.run_once([&] {
                owner_entered.notify();
                allow_owner_finish.wait("run_once operation-case-3 failed owner");
                return false;
            }) ? 1 : 0);
            owner_done.notify();
        });
        owner_entered.wait("run_once operation-case-3 failed owner entered");
        std::thread joiner([&] {
            joiner_res.store(plan.run_once([&] { return true; }) ? 1 : 0);
            joiner_done.notify();
        });
        hook.wait_arrived("run_once operation-case-3 joiner paused after capturing failed cycle");
        allow_owner_finish.notify();
        owner_done.wait("run_once operation-case-3 failed owner completed");
        check(plan.reset(), "reset after owner failed while joiner paused");
        uint64_t g2 = 0;
        run_cycles_after_reset(plan, {true}, false, g2);
        hook.release();
        joiner_done.wait("run_once operation-case-3 joiner completed without hanging (failed->new ready)");
        owner.join();
        joiner.join();
        check(owner_res.load() == 0 && joiner_res.load() == 0,
              "run_once joiner keeps failed verdict across reset and newer ready cycle");
    }
    {
        PleWarmPlan plan;
        BarrierHook hook(1, false);
        strata::core::PleWarmPlanTestAccess::set_before_wait_hook(plan, &BarrierHook::on_before_wait, &hook);
        Signal owner_entered;
        Signal allow_throw;
        Signal owner_done;
        Signal joiner_done;
        std::atomic<bool> owner_threw{false};
        std::atomic<int> joiner_res{-1};
        std::thread owner([&] {
            try {
                plan.run_once([&]() -> bool {
                    owner_entered.notify();
                    allow_throw.wait("run_once operation-case-3 throwing owner");
                    throw std::runtime_error("boom");
                });
            } catch (const std::runtime_error&) {
                owner_threw.store(true);
            }
            owner_done.notify();
        });
        owner_entered.wait("run_once operation-case-3 throwing owner entered");
        std::thread joiner([&] {
            joiner_res.store(plan.run_once([&] { return true; }) ? 1 : 0);
            joiner_done.notify();
        });
        hook.wait_arrived("run_once operation-case-3 joiner paused after capturing throwing cycle");
        allow_throw.notify();
        owner_done.wait("run_once operation-case-3 throwing owner finished");
        check(owner_threw.load() && plan.state() == PleWarmState::Failed,
              "throwing owner marked cycle failed and rethrew");
        check(plan.reset(), "reset after throwing owner while joiner paused");
        uint64_t g2 = 0;
        run_cycles_after_reset(plan, {true}, true, g2);
        hook.release();
        joiner_done.wait("run_once operation-case-3 joiner completed without hanging (throw->warming)");
        owner.join();
        joiner.join();
        check(joiner_res.load() == 0,
              "run_once joiner observes false from throwing cycle across reset and newer warming cycle");
        check(plan.mark_ready(g2), "cleanup newer warming cycle after throw test");
    }

    std::printf("ple_warm_plan_test: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
