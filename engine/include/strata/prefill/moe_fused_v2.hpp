// include/strata/prefill/moe_fused_v2.hpp - host contract of the opt-in v2 fused prompt-expert kernels
// (Basalt a9e0d93, src/models/qwen4exp/prefill/moe_fused_iq.cu: v2_kernel / v2_dec / launch_v2 / v2_occ /
// v2_counters) ported to the hybrid Strata engine.
//
// Slice ported here (the production pack's format): IQ3_XXS gate/up (256-value GGUF super-blocks, 98 bytes)
// and IQ4_NL down (32-value GGUF blocks, 18 bytes).  Everything else stays on the existing native_kernel path.
// Activation condition: STRATA_PF_MOE_FUSED_V2=1 (default off; STRATA_PF_FUSED=1 and sm_80+ are still required by
// native_supported).  When off, no hook fires and every launch is byte-for-byte the previous native_kernel sequence.
//
// This header is pure host C++17 (no CUDA): it holds the shared geometry / dispatch predicates and a host oracle
// that reproduces the v2 raw-unit staging, IQ3_XXS / IQ4_NL decode and FP32 accumulation order (the mma32 int32
// dot is exact, with C = 0x4B400000 = 1.5 * 2^23, so as_float(D) - MAGICF is the dot).
#pragma once

#include "strata/quant/types.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::prefill::moe_v2 {

inline constexpr int kTypeIQ3XXS = (int) strata::quant::Type::IQ3_XXS;
inline constexpr int kTypeIQ4NL = (int) strata::quant::Type::IQ4_NL;

inline constexpr int kTileRows = 64;     // strata::prefill::fused::kTileRows
inline constexpr int kAB = 80;           // bytes per 64 activation values: 64 codes, {d0, d1, c0, c1}
inline constexpr int kMagic = 12582912;             // 1.5 * 2^23 (the mma.sync s8 C bias)
inline constexpr float kMagicF = 12582912.0f;

inline constexpr int kThreads = 256;     // V2_THREADS
inline constexpr int kWeightRows = 256;  // V2_WR: weight rows per work item
inline constexpr int kRoutedRows = 128;  // V2_NR: routed rows per work item (two 64-row tiles)
inline constexpr int kChunkCodes = 144;  // V2_CSTR: 128 codes + 16 spare per routed row of a chunk
inline constexpr int kChunkValues = 128;
inline constexpr int kPrefetch = 2;      // V2_PF: raw units into L2 ahead
inline constexpr int kSmemMax = 99 * 1024;  // V2_SMEM_MAX: opt-in dynamic shared memory
inline constexpr int kCountersPerLaunch = 2;  // one atomic item counter for gate/up, one for down

/// STRATA_PF_MOE_FUSED_V2=1 turns the v2 kernels on; anything else (unset, "0", ...) keeps them off.
inline bool enabled_from(const char* v) { return v != nullptr && v[0] == '1'; }
inline bool enabled() { return enabled_from(std::getenv("STRATA_PF_MOE_FUSED_V2")); }

///  : single proof-of-path line on the first v2 fused prompt-expert launch when
/// STRATA_PF_MOE_FUSED_V2=1.  Called only from the kV2 dispatch branch; the relaxed load keeps later
/// launches free of atomic writes, and a disabled run never calls this (zero extra output).
inline void report_launch_once(FILE* out = stderr) noexcept {
    static std::atomic<bool> told{false};
    if (!told.load(std::memory_order_relaxed) && !told.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(out, "strata pf: moe_fused_v2=1 active (moe_fused_v2 IQ3_XXS gate/up + IQ4_NL down)\n");
    }
}

/// The ported slice covers exactly IQ3_XXS gate/up + IQ4_NL down (no mixed up rows).
inline bool gu_covers(int gu_type) { return gu_type == kTypeIQ3XXS; }
inline bool d_covers(int d_type) { return d_type == kTypeIQ4NL; }
inline bool covers(int gu_type, int d_type) { return gu_covers(gu_type) && d_covers(d_type); }

/// Kernel selection of experts_native: v2 only when the opt-in is on, the kernels are set up on the device, and
/// the layer's pair is in the ported slice; otherwise the previous native_kernel path, untouched.
enum class Mode { kV1, kV2 };
inline Mode mode(bool active, int gu_type, int d_type) {
    return active && covers(gu_type, d_type) ? Mode::kV2 : Mode::kV1;
}
/// Persistent grid of a v2 launch: min(tiles * nfb, sms * occ), where tiles = ceil(n / 64) + n_expert.
inline unsigned grid_for(int64_t tiles, int nfb, int sms, int occ) {
    return (unsigned) std::min<int64_t>(tiles * nfb, (int64_t) sms * occ);
}
/// The launch's atomic work counter hands out one item per pair of 64-row tiles of an expert (the first tile).
inline bool item_first_tile(int tile_row, int expert_off) {
    return ((tile_row - expert_off) & (kRoutedRows - 1)) == 0;
}
inline int item_rows(int tile_row, int expert_off, int expert_end) {
    return std::min(kRoutedRows, expert_end - std::max(tile_row, expert_off));
}

/// The raw GGUF bytes of one weight unit (host oracle mirror of V2<WT, GU>::RB / CPR / NP / SLOT / SMEM).
template <int WT, bool GU, int K, int RowsN>
struct Plan {
    static constexpr int type = WT;
    static constexpr bool gu = GU;
    static constexpr int k = K;
    static constexpr int rows_n = RowsN;
    static constexpr int nc = K / kChunkValues;                    // chunks along K
    static constexpr int rb = GU ? (WT == kTypeIQ3XXS ? 98 : 18) : 4 * 18;  // raw bytes per unit per row
    static constexpr int cpr = GU ? 2 : 1;                         // chunks per unit
    static constexpr int nu = nc / cpr;                            // raw units per row
    static constexpr int cg = rb + 14 <= 112 ? 16 : 4;             // cp.async granularity
    static constexpr int slot = rb + cg - 2 <= 80 ? 80 : 112;      // bytes per row of a raw buffer
    static constexpr int np = slot / cg;                           // copy chunks per row
    static constexpr bool p16 = false;                             // no scale-per-16 format in this slice
    static constexpr int nfb = RowsN / kWeightRows;                // work items per routed-row pair of tiles
    static constexpr int act_ld = K / 64 * kAB;                    // bytes per activation row
    static constexpr int act = kRoutedRows * kChunkCodes + 4 * kRoutedRows * 4;
    static constexpr int off_raw = 2 * act;
    static constexpr int rawbuf = kWeightRows * slot;
    static constexpr int off_srow = off_raw + 2 * rawbuf;
    static constexpr int off_grid = off_srow + kRoutedRows * 4;
    static constexpr int grid_bytes = GU && WT == kTypeIQ3XXS ? 256 * 4 : 0;
    static constexpr int gsm = GU && off_grid + grid_bytes + 16 <= kSmemMax ? grid_bytes : 0;
    static constexpr int off_misc = off_grid + gsm;
    static constexpr int smem = off_misc + 16;
    static_assert(slot >= rb + cg - 2 && slot % 16 == 0 && nc % cpr == 0 && smem <= kSmemMax, "v2 layout");
    static_assert(kWeightRows * np % kThreads == 0 && kRoutedRows * 12 % kThreads == 0, "v2 copy loops");
    static_assert(8 * kRoutedRows * 4 <= act, "the H scale exchange fits in a chunk stage");
};

using PlanGU = Plan<kTypeIQ3XXS, true, 2560, 1280>;
using PlanDown = Plan<kTypeIQ4NL, false, 640, 2560>;

/// d_w's factor on the super-block's d: IQ3_XXS d (2s + 1) / 4.
inline constexpr float dsf(int type) { return type == kTypeIQ3XXS ? 0.25f : 0.125f; }

/// fp16 bits -> float (little-endian GGUF d fields are 2-byte aligned).
inline float half_bits_to_float(uint16_t bits) {
    const uint32_t s = (uint32_t)(bits & 0x8000u) << 16;
    const uint32_t e = (bits >> 10) & 0x1Fu;
    const uint32_t m = bits & 0x3FFu;
    uint32_t u = 0;
    if (e == 0) {
        // subnormal / zero: build the exact IEEE-754 float bits
        if (m == 0) u = s;
        else {
            int exp = -14;
            uint32_t mm = m;
            while ((mm & 0x400u) == 0) { mm <<= 1; --exp; }
            u = s | (uint32_t) (exp + 127) << 23 | (mm & 0x3FFu) << 13;
        }
    } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + 112) << 23) | (m << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}

inline uint16_t load_le16(const uint8_t* p) { return (uint16_t) p[0] | ((uint16_t) p[1] << 8); }
inline uint32_t load_le32(const uint8_t* p) {
    return (uint32_t) load_le16(p) | ((uint32_t) load_le16(p + 2) << 16);
}

/// The four sign bits of 4-value entry `hn` of an 8-value group with 7 stored sign bits (the 8th is their parity).
inline uint32_t ksign_nib(uint32_t s7, uint32_t hn) {
    uint32_t v = s7 & 127u;
    uint32_t parity = 0;
    while (v) { parity ^= 1u; v &= v - 1u; }
    // the 8th sign bit of the 8-value group is the parity of the 7 stored bits and belongs to hn = 1
    return ((s7 >> (4 * hn)) & 15u) | ((parity & hn) << 3);
}

/// Four codebook bytes with sign bits `nib` applied (bit k: byte k negative); the codebook bytes are 1..62, so
/// (b ^ 0xFF) + 1 never carries into the next byte.  The result is four signed int8 packed in a little-endian word.
inline uint32_t signed4(uint32_t gw, uint32_t nib) {
    const uint32_t s01 = (nib * 0x00204081u) & 0x01010101u;
    return (gw ^ (s01 * 0xFFu)) + s01;
}

inline int8_t byte_at(uint32_t w, int i) { return (int8_t) ((w >> (8 * i)) & 0xFFu); }

/// table16: the four low nibbles (values 4t..4t+3) and four high nibbles (values 16+4t..16+4t+3) of four
/// GGUF IQ4_NL qs bytes through kvalues_iq4nl[16] - the host mirror of the device's __byte_perm version.
inline void table16(uint32_t q4, const int8_t kv[16], uint32_t& lo, uint32_t& hi) {
    lo = 0;
    hi = 0;
    for (int i = 0; i < 4; ++i) {
        lo |= (uint32_t)(uint8_t) kv[(q4 >> (8 * i)) & 15u] << (8 * i);
        hi |= (uint32_t)(uint8_t) kv[(q4 >> (8 * i + 4)) & 15u] << (8 * i);
    }
}

/// v2_dec<IQ3_XXS> for one 32-value sub-block `ib` of a 256-value super-block at `ro` of the raw slot,
/// lane t in 0..3: q[0..31] are the decoded int8 weights and dw is sub-block's d_w = half(d) * 0.25 * (2s + 1).
/// `grid` is Strata's iq3xxs_grid (256 words of four 1..62 bytes).
inline void decode_iq3xxs(const uint8_t* ro, int ib, const uint32_t* grid, int8_t q[32], float& dw) {
    const uint16_t d = load_le16(ro);
    const uint32_t w2 = load_le32(ro + 66 + 4 * ib);
    dw = half_bits_to_float(d) * dsf(kTypeIQ3XXS) * (float) (2 * (w2 >> 28) + 1);
    for (uint32_t t = 0; t < 4; ++t) {
        const uint32_t l = t >> 1, hn = t & 1;
        const uint32_t qa = ro[2 + 8 * ib + t], qb = ro[6 + 8 * ib + t];
        const uint32_t lo = signed4(grid[qa], ksign_nib((w2 >> (7 * l)) & 127u, hn));
        const uint32_t hi = signed4(grid[qb], ksign_nib((w2 >> (7 * l + 14)) & 127u, hn));
        for (int k = 0; k < 4; ++k) {
            q[4 * t + k] = byte_at(lo, k);
            q[16 + 4 * t + k] = byte_at(hi, k);
        }
    }
}

/// v2_dec<IQ4_NL> for 32-value block `ib` of a 128-value raw unit (four 18-byte blocks).
inline void decode_iq4nl(const uint8_t* ro, int ib, const int8_t kv[16], int8_t q[32], float& dw) {
    const uint8_t* bo = ro + 18 * ib;
    dw = half_bits_to_float(load_le16(bo));
    for (uint32_t t = 0; t < 4; ++t) {
        uint32_t lo = 0, hi = 0;
        table16(load_le32(bo + 2 + 4 * t), kv, lo, hi);
        for (int k = 0; k < 4; ++k) {
            q[4 * t + k] = byte_at(lo, k);
            q[16 + 4 * t + k] = byte_at(hi, k);
        }
    }
}

/// The v2 raw copy (`load_raw`) into one row's slot: the blobs are 2-byte aligned, so the kernel copies the
/// 16-byte (or 4-byte) aligned window around `raw[0..rb)` into slot[0..slot), keeping the unit's offset `mis`.
/// Returns `mis` (the kernel's `lo4[i][hh]`).
inline uint32_t stage_raw_unit(uint8_t* slot, int slot_bytes, const uint8_t* raw, int rb, int cg, uint32_t mis) {
    const int copied = ((int) mis + rb + cg - 1) / cg * cg;
    for (int at = 0; at < copied && at < slot_bytes; ++at)
        slot[at] = (at >= (int) mis && at < (int) mis + rb) ? raw[at - mis] : 0;
    return mis;
}

/// The exact v2 order of scaling one 32-value dot: fma(fma(as_float(D), d_w, -MAGICF * d_w), d_x, acc).
/// `dot` is the int32 mma32 result with C = MAGIC already added.
inline float v2_accumulate(int dot, float dw, float dx, float acc) {
    const float v = std::fma((float) dot, dw, -kMagicF * dw);
    return std::fma(v, dx, acc);
}

/// A minimal, self-contained host oracle for one K chunk (128 values = 4 sub-blocks of 32) of the v2 product:
/// decodes `nrows` activation rows from the AB=80 layout (`act` + srow[r] * act_ld + 2*c*AB: two AB blocks
/// holding 128 codes and 4 scales, one per 32-value sub-block) and `weight_rows` raw weight units (each `rb`
/// bytes, staged into a `slot`-byte row with alignment `mis[r]`).  Returns the FP32 accumulator per (weight row,
/// routed row) using v2's exact per-sub-block fma order.
///
/// For GU (IQ3_XXS, RB=98, CPR=2), `raw[r]` holds the 98-byte super-block of the chunk pair c/2; for down
/// (IQ4_NL, RB=72, CPR=1), `raw[r]` holds four 18-byte blocks.  `grid` is iq3xxs_grid (GU), `kv` is
/// kvalues_iq4nl (down).
template <int WT, bool GU, int K>
void oracle_chunk(const uint8_t* act, const int32_t* srow, int nrows, int chunk,
                  const uint8_t* raw, const uint32_t* mis, int weight_rows, int rb, int slot_bytes, int cg,
                  const uint32_t* grid, const int8_t* kv, float* acc) {
    const int act_ld = K / 64 * kAB;
    for (int w = 0; w < weight_rows; ++w) {
        uint8_t slot[112] = {};
        stage_raw_unit(slot, slot_bytes, raw + (size_t) w * rb, rb, cg, mis[w]);
        int8_t qw[4][32];
        float dw[4];
        for (int j = 0; j < 4; ++j) {
            if constexpr (WT == kTypeIQ3XXS) {
                decode_iq3xxs(slot + mis[w], (GU ? 4 * (chunk & 1) : 0) + j, grid, qw[j], dw[j]);
            } else {
                decode_iq4nl(slot + mis[w], j, kv, qw[j], dw[j]);
            }
        }
        for (int r = 0; r < nrows; ++r) {
            const uint8_t* ar = act + (size_t) srow[r] * act_ld + (size_t) (2 * chunk) * kAB;
            const float dx[4] = {half_bits_to_float(load_le16(ar + 64)), half_bits_to_float(load_le16(ar + 68)),
                                 half_bits_to_float(load_le16(ar + kAB + 64)),
                                 half_bits_to_float(load_le16(ar + kAB + 68))};
            float a = 0.0f;
            for (int j = 0; j < 4; ++j) {
                // the int32 mma32 dot (exact; the mma's C = MAGIC cancels in as_float(D) - MAGICF)
                int32_t dot = 0;
                for (int k = 0; k < 32; ++k) dot += (int32_t) qw[j][k] * (int8_t) ar[32 * j + k];
                // mma.sync folds C = MAGIC into the int32 dot; dotf(d) removes it as (float)d - MAGICF
                a = v2_accumulate(dot + kMagic, dw[j], dx[j], a);
            }
            acc[(size_t) w * nrows + r] = a;
        }
    }
}

}  // namespace strata::prefill::moe_v2
