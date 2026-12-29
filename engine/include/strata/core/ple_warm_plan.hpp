// include/strata/core/ple_warm_plan.hpp - single-flight PLE warm-up gate for the q4_lite path (host-only, no device).
//
// Item  of  ( ): STRATA_PLE_WARM=1, a strict opt-in (default OFF).  The gate serializes the one-off
// PLE warm-up so that concurrent requests / serve slots cannot run it more than once:
//
//     Idle --try_begin()--> Warming --mark_ready(gen)--> Ready
//                            \--mark_failed(gen)--> Failed
//
// `try_begin()` is the only transition out of Idle and has at most one winner; it returns a monotonic non-zero cycle
// token (0 on refusal).  Each cycle is represented by a shared `Cycle` object holding its own terminal verdict
// (`done` / `ready`).  Callers entering `wait_ready()` or joining `run_once()` capture the active `shared_ptr<Cycle>`
// under `mu_` in the same critical section that decides claim vs. join vs. immediate return, so a subsequent
// `reset()` or newer cycle can neither drop a notification nor change a waiter's verdict.  `Ready` and `Failed` are
// sticky until an explicit `reset()` (refused while Warming), so a failed warm-up never spins or retries on its own.
//
// Lifetime contract:
//   * `~PleWarmPlan()` is defaulted and does NOT cancel, interrupt, or join threads currently using the object.
//     Callers must keep the `PleWarmPlan` alive and ensure every thread calling any method (including `wait_ready()`
//     waiters and `run_once()` owners/joiners) has returned and been joined before destruction; otherwise behavior
//     is undefined.
//   * For the manual API (`try_begin()` / `mark_ready(gen)` / `mark_failed(gen)`), the cycle initiator must ensure
//     every accepted cycle eventually terminates via `mark_ready(gen)` or `mark_failed(gen)` so waiters can unblock.
//     `run_once()` upholds this automatically, including when the callback throws.
//   * There is no built-in timeout; waiters remain blocked until their cycle finishes.
//
// All methods are thread-safe; the header is pure C++17 and carries no GPU / backend dependency so a host test can
// hold the rules.
//
// Hook point (documented here; deliberately not wired in this change, keeping the default-OFF behaviour untouched):
//   * `engine/src/q4lite/q4_main.cpp` (`strata-q4-lite`): after the PLE table is opened and the optional RAM re-open
//     block in `main` settles (`PleTable::open`, the `--ple-io` section) and `Q4Engine::init(..., &ple, ...)` has
//     succeeded, before the `--serve` loop (`q4_serve` / `q4_serve_batch`).  Gate the warm-up call with
//     `ple_warm_enabled(std::getenv("STRATA_PLE_WARM"))`.
//   * `engine/src/program/generate.cpp` (`strata`, q4_lite geometry): in the PLE startup block right after
//     `ple_table.open(...)` and the `ss.ple` wiring succeed, before the first prompt or `--serve` request.
// The warm-up callback itself (cuBLAS workspace/handle and the PLE product shapes) is the caller's; it is
// PENDENTE_GPU.  This header holds only the state machine and the strict flag parser.
#pragma once

#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>

namespace strata::core {

/// Strict opt-in for STRATA_PLE_WARM: only the exact string "1" turns the warm-up on.  Unset, empty, "0", "true",
/// "10" or any other value leave it OFF (the default).
inline bool ple_warm_enabled(const char* env_value) {
    return env_value != nullptr && env_value[0] == '1' && env_value[1] == '\0';
}

enum class PleWarmState { Idle, Warming, Ready, Failed };

inline const char* ple_warm_state_name(PleWarmState state) noexcept {
    switch (state) {
        case PleWarmState::Idle: return "idle";
        case PleWarmState::Warming: return "warming";
        case PleWarmState::Ready: return "ready";
        case PleWarmState::Failed: return "failed";
    }
    return "unknown";
}

struct PleWarmPlanTestAccess;

/// Single-flight state machine for the PLE warm-up (see the file comment for diagram, lifetime contract and hook
/// point).  All threads using this object must finish and be joined before it is destroyed.
class PleWarmPlan {
    friend struct PleWarmPlanTestAccess;

public:
    PleWarmPlan() = default;
    ~PleWarmPlan() = default;
    PleWarmPlan(const PleWarmPlan&) = delete;
    PleWarmPlan& operator=(const PleWarmPlan&) = delete;

    PleWarmState state() const {
        std::lock_guard<std::mutex> lk(mu_);
        return state_;
    }

    /// Idle -> Warming.  Returns the new cycle's non-zero generation token for the single winner, or 0 when
    /// refused (Warming, Ready or Failed).  Tokens are monotonic and never reused, so a late completion from
    /// an earlier cycle cannot affect a newer one.
    uint64_t try_begin() {
        std::lock_guard<std::mutex> lk(mu_);
        const auto cycle = begin_locked();
        return cycle ? cycle->gen : 0;
    }

    /// Warming -> Ready for the matching cycle generation token.  Ignored (returns false) outside Warming or
    /// when `gen` does not match the active cycle, so a late completion cannot resurrect or overwrite a gate.
    bool mark_ready(uint64_t gen) {
        return finish(gen, true);
    }

    /// Warming -> Failed for the matching cycle generation token.  Ignored (returns false) outside Warming or
    /// when `gen` does not match the active cycle.
    bool mark_failed(uint64_t gen) {
        return finish(gen, false);
    }

    /// Wait until the cycle active on entry reaches Ready or Failed; true only for Ready.  The cycle object is
    /// captured under `mu_` before waiting, so a reset or newer cycle cannot lose the notification or change the
    /// verdict.  On Idle (nothing begun) it returns false immediately.
    bool wait_ready() {
        std::shared_ptr<Cycle> cycle;
        TestBeforeWaitFn hook = nullptr;
        void* ctx = nullptr;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (state_ == PleWarmState::Idle) return false;
            if (state_ == PleWarmState::Ready) return true;
            if (state_ == PleWarmState::Failed) return false;
            cycle = active_;
            hook = before_wait_hook_;
            ctx = before_wait_ctx_;
        }
        return wait_cycle(cycle, hook, ctx);
    }

    /// Explicit retry: terminal state -> Idle.  Refused while Warming (returns false); true when reset.
    /// Drops the active cycle pointer (preserving it for any thread that already captured a `shared_ptr<Cycle>`)
    /// and keeps the monotonic generation counter moving forward.
    bool reset() {
        std::lock_guard<std::mutex> lk(mu_);
        if (state_ == PleWarmState::Warming) return false;
        state_ = PleWarmState::Idle;
        active_.reset();
        return true;
    }

    /// Single-flight convenience: `fn` returns bool (true = warm-up ready).  Exactly one caller runs `fn`;
    /// concurrent joiners capture the active cycle under the same lock that observes Warming and share its
    /// verdict even across subsequent resets and newer cycles.  A throwing `fn` marks its cycle Failed, wakes
    /// waiters and rethrows.
    template <class Fn>
    bool run_once(Fn&& fn) {
        std::shared_ptr<Cycle> owner;
        std::shared_ptr<Cycle> joined;
        TestBeforeWaitFn hook = nullptr;
        void* ctx = nullptr;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (state_ == PleWarmState::Idle) {
                owner = begin_locked();
            } else if (state_ == PleWarmState::Ready) {
                return true;
            } else if (state_ == PleWarmState::Failed) {
                return false;
            } else {
                joined = active_;
                hook = before_wait_hook_;
                ctx = before_wait_ctx_;
            }
        }
        if (owner) {
            bool ok = false;
            try {
                ok = static_cast<bool>(fn());
            } catch (...) {
                mark_failed(owner->gen);
                throw;
            }
            if (ok) mark_ready(owner->gen);
            else mark_failed(owner->gen);
            return ok;
        }
        return wait_cycle(joined, hook, ctx);
    }

private:
    using TestBeforeWaitFn = void (*)(uint64_t gen, void* ctx);

    struct Cycle {
        explicit Cycle(uint64_t generation) : gen(generation) {}
        const uint64_t gen;
        bool done = false;   // guarded by PleWarmPlan::mu_
        bool ready = false;  // guarded by PleWarmPlan::mu_
    };

    std::shared_ptr<Cycle> begin_locked() {
        if (state_ != PleWarmState::Idle) return nullptr;
        auto cycle = std::make_shared<Cycle>(next_gen_ + 1);
        ++next_gen_;
        state_ = PleWarmState::Warming;
        active_ = cycle;
        return cycle;
    }

    bool finish(uint64_t gen, bool ready) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (state_ != PleWarmState::Warming || gen == 0 || !active_ || active_->gen != gen) {
                return false;
            }
            state_ = ready ? PleWarmState::Ready : PleWarmState::Failed;
            active_->done = true;
            active_->ready = ready;
        }
        cv_.notify_all();
        return true;
    }

    bool wait_cycle(const std::shared_ptr<Cycle>& cycle, TestBeforeWaitFn hook, void* ctx) {
        if (hook != nullptr) hook(cycle->gen, ctx);
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return cycle->done; });
        return cycle->ready;
    }

    mutable std::mutex mu_;
    std::condition_variable cv_;
    PleWarmState state_ = PleWarmState::Idle;
    uint64_t next_gen_ = 0;               // monotonic across resets; never reused
    std::shared_ptr<Cycle> active_;       // current Warming/Ready/Failed cycle, null when Idle
    TestBeforeWaitFn before_wait_hook_ = nullptr;
    void* before_wait_ctx_ = nullptr;
};

}  // namespace strata::core
