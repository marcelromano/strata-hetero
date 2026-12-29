#pragma once
// include/strata/core/vram_release.hpp - the RELEASE / REACQUIRE contract of VRAM lent to another program
// (N4 of 's : freeing engines for other tasks without stopping production), CUDA-free so the CPU
// gate tests it (src/core/vram_release_test.cpp).
//
// The engine can give VRAM back from two sources without moving any address:
//   - the expert cache's tail segments (a segmented cache, --vram-elastic): the slots past the floor
//     become CPU misses and are refilled from the profile when the VRAM comes back;
//   - the elastic K/V's tail chunks (--kv-grow): the cells past the parked conversations' floor are
//     mapped again on the next request (kvg_ensure).
// A release takes `want` bytes from them, a whole allocation granule at a time, and remembers what each
// source gave.  A reacquire gives it back in the opposite order (the source that gave last is served
// first), so a loan fully released and fully reacquired leaves both sources as they were.
//
// The sources are described by their mapped bytes and their floor - what they must keep (the prompt
// path's buffers for the expert cache, the parked conversations for the K/V).  The policy is pure
// arithmetic: the caller does the unmapping and the remapping.

#include <algorithm>
#include <cstdint>

namespace strata::core {

/// Which source a release takes from first (and a reacquire gives back to last).
enum class VramGive {
    experts_first,   ///< the default: an expert slot is refilled from the profile; a K/V chunk is context
    kv_first,
};

/// What one release took, by source.
struct VramReleasePlan {
    int64_t want = 0;          ///< the request, rounded UP to whole granules
    int64_t expert_bytes = 0;  ///< to unmap from the expert cache
    int64_t kv_bytes = 0;      ///< to unmap from the elastic K/V
    int64_t released() const { return expert_bytes + kv_bytes; }
    /// What neither source could give (the caller decides: hold the rest back or refuse).
    int64_t short_bytes() const { return want - released(); }
    bool complete() const { return released() >= want; }
};

/// The bytes a source can give: its mapped bytes above its floor, never negative.
inline int64_t vram_spare(int64_t mapped, int64_t floor) {
    const int64_t s = mapped - floor;
    return s > 0 ? s : 0;
}

/// Whole granules in `bytes` (0 when gran is not positive: every byte is a granule then).
inline int64_t vram_granules(int64_t bytes, int64_t gran) {
    if (bytes <= 0) return 0;
    if (gran <= 0) return bytes;
    return bytes / gran;
}

/// Splits a release of `want` bytes between the expert cache and the elastic K/V.
///
/// `gran` is the allocation granularity (2 MiB for both sources): every take is a whole number of
/// granules, rounded DOWN, so a take is always something the driver can unmap.  `want` itself is
/// rounded UP, so `short_bytes()` says honestly what the sources could not cover.  Each source gives
/// at most `mapped - floor`.  The first source in `order` is used up to its spare before the second is
/// touched.
inline VramReleasePlan plan_vram_release(int64_t want, int64_t gran, int64_t expert_mapped, int64_t expert_floor,
                                         int64_t kv_mapped, int64_t kv_floor,
                                         VramGive order = VramGive::experts_first) {
    VramReleasePlan p;
    if (want <= 0) return p;
    const int64_t g = gran > 0 ? gran : 0;
    p.want = g > 0 ? (want + g - 1) / g * g : want;
    int64_t expert_spare = vram_granules(vram_spare(expert_mapped, expert_floor), g) * (g > 0 ? g : 1);
    int64_t kv_spare = vram_granules(vram_spare(kv_mapped, kv_floor), g) * (g > 0 ? g : 1);
    int64_t left = p.want;
    auto take_expert = [&] {
        const int64_t t = std::min(expert_spare, left);
        p.expert_bytes += t;
        expert_spare -= t;
        left -= t;
    };
    auto take_kv = [&] {
        const int64_t t = std::min(kv_spare, left);
        p.kv_bytes += t;
        kv_spare -= t;
        left -= t;
    };
    if (order == VramGive::experts_first) { take_expert(); take_kv(); }
    else { take_kv(); take_expert(); }
    return p;
}

/// The "release N / reacquire" contract over several releases: what each source gave and has not
/// been given back yet.
class VramLoan {
public:
    explicit VramLoan(int64_t gran = 0, VramGive order = VramGive::experts_first) : gran_(gran), order_(order) {}

    /// Releases `want` bytes, as `plan_vram_release`, from the sources' current spare.  What was
    /// released is remembered (a source's take is capped by what it still has mapped above its floor,
    /// which the caller's fresh figures already say).
    VramReleasePlan release(int64_t want, int64_t expert_mapped, int64_t expert_floor, int64_t kv_mapped,
                            int64_t kv_floor) {
        VramReleasePlan p = plan_vram_release(want, gran_, expert_mapped, expert_floor, kv_mapped, kv_floor, order_);
        expert_held_ += p.expert_bytes;
        kv_held_ += p.kv_bytes;
        ++releases_;
        return p;
    }

    /// Gives back up to `available` bytes of VRAM that is free again, to the source that was released
    /// from last first, whole granules, never more than each source still holds.  -> the bytes to map
    /// again, by source (want: the available bytes rounded down).
    VramReleasePlan reacquire(int64_t available) {
        VramReleasePlan p;
        if (available <= 0) return p;
        const int64_t g = gran_ > 0 ? gran_ : 0;
        int64_t left = g > 0 ? available / g * g : available;
        p.want = left;
        auto give_expert = [&] {
            const int64_t t = std::min(expert_held_, left);
            p.expert_bytes += t;
            expert_held_ -= t;
            left -= t;
        };
        auto give_kv = [&] {
            const int64_t t = std::min(kv_held_, left);
            p.kv_bytes += t;
            kv_held_ -= t;
            left -= t;
        };
        // the opposite order of the release: what gave last is served first
        if (order_ == VramGive::experts_first) { give_kv(); give_expert(); }
        else { give_expert(); give_kv(); }
        ++reacquires_;
        return p;
    }

    /// VRAM released and not yet given back.
    int64_t outstanding() const { return expert_held_ + kv_held_; }
    int64_t released_expert() const { return expert_held_; }
    int64_t released_kv() const { return kv_held_; }
    int64_t releases() const { return releases_; }
    int64_t reacquires() const { return reacquires_; }
    int64_t gran() const { return gran_; }
    VramGive order() const { return order_; }

private:
    int64_t gran_ = 0;
    VramGive order_ = VramGive::experts_first;
    int64_t expert_held_ = 0;   ///< released, not reacquired
    int64_t kv_held_ = 0;
    int64_t releases_ = 0;
    int64_t reacquires_ = 0;
};

}  // namespace strata::core
