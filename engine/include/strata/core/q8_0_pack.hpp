// include/strata/core/q8_0_pack.hpp - the Q8_0 block packing that NativeDense gives the label `type 8`, and the
// size invariant that label carries.
//
// WHY THIS IS A HEADER AND NOT PART OF native_dense.cpp.  The packing is pure host arithmetic - no CUDA, no
// allocation, no stream - and the property that matters (a payload labeled Q8_0 IS Q8_0, 34 B per block of 32
// values, never a raw BF16 row at 2 B/value) is exactly the kind of invariant that should be checked by a CPU
// test that always runs, not only on a machine with a card.  Buried in a CUDA translation unit it could only
// be tested through a device load.
//
// The rounding is ggml's reference: `amax / 127` as the (fp16) block scale and `lround` per value, which is
// round-half-away-from-zero.  Kept in one place so the f32 and the bf16 sources cannot drift apart.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

namespace strata::core {

/// f32 -> IEEE binary16 bits, round to nearest even.  The block scale of a Q8_0 block is stored as fp16.
inline uint16_t half_bits(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t e = (int32_t) ((x >> 23) & 0xff) - 127 + 15;
    uint32_t m = x & 0x7fffffu;
    if (e <= 0) {                                   // subnormal or zero
        if (e < -10) return (uint16_t) sign;
        m |= 0x800000u;
        const uint32_t shift = (uint32_t) (14 - e);
        uint32_t h = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1u))) ++h;
        return (uint16_t) (sign | h);
    }
    if (e >= 31) return (uint16_t) (sign | 0x7c00u);
    uint32_t h = ((uint32_t) e << 10) | (m >> 13);
    const uint32_t rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return (uint16_t) (sign | h);
}

/// One Q8_0 buffer from f32 values: `n/32` blocks of [fp16 scale | 32 int8 codes].
inline std::vector<uint8_t> q8_0_of(const float* x, uint64_t n) {
    std::vector<uint8_t> out((size_t) (n / 32 * 34));
    for (uint64_t b = 0; b < n / 32; ++b) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = (std::max)(amax, std::fabs(x[b * 32 + j]));
        const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
        uint8_t* o = out.data() + b * 34;
        const uint16_t hb = half_bits(d);
        std::memcpy(o, &hb, 2);
        for (int j = 0; j < 32; ++j) o[2 + j] = (uint8_t) (int8_t) std::lround(x[b * 32 + j] * id);
    }
    return out;
}

/// The same from bf16 values (the pack's Bf16InF32 rows: the high 16 bits of the f32 image).  The blocks are
/// independent, so a few threads share the work.
inline std::vector<uint8_t> q8_0_of_bf16(const uint16_t* x, uint64_t n) {
    std::vector<uint8_t> out((size_t) (n / 32 * 34));
    const uint64_t nb = n / 32;
    auto work = [&](uint64_t b0, uint64_t b1) {
        for (uint64_t b = b0; b < b1; ++b) {
            float v[32], amax = 0.0f;
            for (int j = 0; j < 32; ++j) {
                const uint32_t u = (uint32_t) x[b * 32 + j] << 16;
                std::memcpy(&v[j], &u, 4);
                amax = (std::max)(amax, std::fabs(v[j]));
            }
            const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
            uint8_t* o = out.data() + b * 34;
            const uint16_t hb = half_bits(d);
            std::memcpy(o, &hb, 2);
            for (int j = 0; j < 32; ++j) o[2 + j] = (uint8_t) (int8_t) std::lround(v[j] * id);
        }
    };
    const unsigned nt = (std::min)(8u, (std::max)(1u, std::thread::hardware_concurrency()));
    std::vector<std::thread> pool;
    for (unsigned i = 0; i < nt; ++i) pool.emplace_back(work, nb * i / nt, nb * (i + 1) / nt);
    for (auto& th : pool) th.join();
    return out;
}

/// THE INVARIANT BEHIND THE LABEL: `bytes` is a whole number of Q8_0 blocks for a [ne0, ne1] matrix.
/// 34 B per 32 values is 1.0625 B/value; a BF16 row is 2 B/value, so the two can never be equal and a raw
/// BF16 payload is refused by arithmetic rather than by trust.
inline bool q8_0_payload(int64_t ne0, int64_t ne1, uint64_t bytes) {
    if (ne0 <= 0 || ne1 <= 0 || ne0 % 32 != 0) return false;
    return bytes == (uint64_t) ne0 / 32 * 34 * (uint64_t) ne1;
}

/// The size a [ne0, ne1] Q8_0 matrix must have (the same arithmetic `q8_0_of` produces).
inline uint64_t q8_0_bytes(int64_t ne0, int64_t ne1) {
    return (uint64_t) ne0 / 32 * 34 * (uint64_t) ne1;
}

}  // namespace strata::core
