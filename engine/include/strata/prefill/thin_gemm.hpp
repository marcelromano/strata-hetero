// include/strata/prefill/thin_gemm.hpp - host contract and CPU oracle for the opt-in BF16/FP16 "thin" GEMM
// ported from Basalt a9e0d93 (src/models/qwen4exp/prefill/gemm.cu: thin_kernel / ThinSegs / thin_fits / bf16_multi).
//
// Y[T, N] = X[T, K] . W[N, K]^T for narrow N (<= 256), K a multiple of 64, beta in {0, 1}.  Up to three
// independent weight matrices sharing the same X are dispatched in one launch (bf16_multi).  The device
// implementation lives in src/prefill/thin_gemm.cuh (CUDA sm_80+ only); this header has no CUDA dependency so
// the activation condition, tile plan, swizzle and a faithful FP32 host oracle can be tested on CPU.
#pragma once

#include "strata/core/env_flag.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace strata::prefill::thin_gemm {

constexpr int kBM = 64, kBN = 64, kBK = 64, kST = 3;
constexpr int kThreads = 128;
constexpr int kSmemBytes = kST * (kBM + kBN) * kBK * 2;   // 49152 bytes (3 stages of A and B)
constexpr int kMaxSegs = 3;
constexpr int kMaxN = 256;

/// STRATA_PF_THIN_GEMM=1 (default off): enable the ported thin_kernel / bf16_multi path on CUDA sm_80+.
/// Off => every Gemm call keeps the exact pre-port cuBLAS path, byte for byte.
inline bool enabled(const char* env) noexcept { return strata::core::env_flag_is_1(env); }
inline bool enabled() noexcept { return enabled(std::getenv("STRATA_PF_THIN_GEMM")); }

///  : single proof-of-path line on the first thin_kernel / bf16_multi launch when
/// STRATA_PF_THIN_GEMM=1.  Callers already gate on enabled(); the relaxed load keeps later launches
/// free of atomic writes, and a disabled run never calls this (zero extra output, zero hot-path cost).
inline void report_launch_once(const char* via, FILE* out = stderr) noexcept {
    static std::atomic<bool> told{false};
    if (!told.load(std::memory_order_relaxed) && !told.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(out, "strata pf: thin_gemm=1 path=%s active (thin_kernel / bf16_multi on CUDA sm_80+)\n",
                     via ? via : "thin_kernel");
    }
}

/// Swizzle of 8 x 16-bit values (one cp.async.cg 16-byte transaction) inside a 64-element row.
#if defined(__CUDACC__)
__host__ __device__ __forceinline__ int at(int row, int ch) noexcept { return row * kBK + ((ch ^ (row & 7)) << 3); }
#else
inline int at(int row, int ch) noexcept { return row * kBK + ((ch ^ (row & 7)) << 3); }
#endif

/// One weight/output segment of a multi-launch.  All segments share X, T and K.
struct Seg {
    const uint16_t* W = nullptr;
    float* Y = nullptr;
    int N = 0;
    int64_t ldy = 0;
};

/// Tile ownership of up to three segments, exactly as thin_launch computes it.
struct Plan {
    int n = 0;
    int tile0[kMaxSegs + 1] = {};
};

/// Activation condition of thin_kernel (Basalt thin_fits, plus non-empty / strict row stride checks).
inline bool fits(const uint16_t* X, const uint16_t* W, int64_t N, int64_t K, float beta) noexcept {
    return X != nullptr && W != nullptr && N > 0 && N <= kMaxN && K > 0 && K % kBK == 0 &&
           (reinterpret_cast<uintptr_t>(X) & 15) == 0 && (reinterpret_cast<uintptr_t>(W) & 15) == 0 &&
           (beta == 0.0f || beta == 1.0f);
}

/// Activation condition of bf16_multi's single-launch form (1..3 segments, beta = 0).
inline bool multi_fits(const uint16_t* X, const Seg* segs, int n, int64_t K) noexcept {
    if (X == nullptr || segs == nullptr || n < 1 || n > kMaxSegs || K <= 0 || K % kBK != 0) return false;
    for (int i = 0; i < n; ++i) {
        if (segs[i].Y == nullptr || segs[i].ldy < segs[i].N) return false;
        if (!fits(X, segs[i].W, segs[i].N, K, 0.0f)) return false;
    }
    return true;
}

inline Plan plan(const Seg* segs, int n) noexcept {
    Plan p{};
    p.n = n;
    int tiles = 0;
    for (int i = 0; i < n; ++i) {
        p.tile0[i] = tiles;
        tiles += (segs[i].N + kBN - 1) / kBN;
    }
    p.tile0[n] = tiles;
    return p;
}

inline int seg_for_tile(const Plan& p, int tile_x) noexcept {
    int seg = 0;
    while (seg + 1 < p.n && tile_x >= p.tile0[seg + 1]) ++seg;
    return seg;
}

/// The swizzle must be a bijection of the 64*8 half-word slots of one 64x64 tile.
inline bool swizzle_is_bijection() noexcept {
    uint8_t seen[kBM * kBK] = {};
    for (int row = 0; row < kBM; ++row)
        for (int ch = 0; ch < 8; ++ch) {
            const int base = at(row, ch);
            if (base < 0 || base + 8 > kBM * kBK) return false;
            for (int i = 0; i < 8; ++i)
                if (seen[base + i]++) return false;
        }
    return true;
}

/// CPU decode of a BF16 or FP16 bit pattern (no CUDA headers needed).
inline float decode(uint16_t bits, bool f16) noexcept {
    if (!f16) {
        uint32_t u = uint32_t(bits) << 16;
        float f;
        std::memcpy(&f, &u, sizeof f);
        return f;
    }
    const uint32_t sign = (uint32_t(bits) & 0x8000u) << 16;
    const uint32_t exp = (uint32_t(bits) >> 10) & 0x1fu;
    const uint32_t mant = uint32_t(bits) & 0x3ffu;
    uint32_t u;
    if (exp == 0) {
        if (mant == 0) u = sign;
        else {
            float v = std::ldexp(static_cast<float>(mant), -24);
            if (sign) v = -v;
            return v;
        }
    } else if (exp == 31) {
        u = sign | 0x7f800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}

/// Host model of thin_kernel: same block/segment partition, same staged swizzle, same K order of FP32
/// accumulation (fmaf over each 16-element mma.m16n8k16 step), same beta/predication epilogue.
/// Used to check dispatch/tiling and to check numerical parity against an independent double reference;
/// the device kernel's sm_86 execution is a separate PENDENTE_GPU gate.
inline void oracle_multi(bool f16, const uint16_t* X, const Seg* segs, int n, int64_t T, int64_t K,
                         float beta = 0.0f) {
    if (T <= 0 || K <= 0) return;
    const Plan p = plan(segs, n);
    std::vector<uint16_t> As(size_t(kST) * kBM * kBK, 0), Bs(size_t(kST) * kBN * kBK, 0);
    const int64_t KT = K / kBK;
    for (int by = 0; by < (T + kBM - 1) / kBM; ++by) {
        const int64_t t0 = int64_t(by) * kBM;
        for (int bx = 0; bx < p.tile0[n]; ++bx) {
            const int seg = seg_for_tile(p, bx);
            const Seg& s = segs[seg];
            const int n0 = (bx - p.tile0[seg]) * kBN;
            // Stage A and B exactly as load() does (cp.async.cg with zero-fill on out-of-range rows).
            auto stage = [&](int st, int kt) {
                uint16_t* a = As.data() + size_t(st) * kBM * kBK;
                uint16_t* b = Bs.data() + size_t(st) * kBN * kBK;
                for (int row = 0; row < kBM; ++row)
                    for (int ch = 0; ch < 8; ++ch) {
                        const int dst = at(row, ch);
                        const bool ok = t0 + row < T;
                        const uint16_t* src = ok ? X + (t0 + row) * K + kt * kBK + ch * 8 : nullptr;
                        for (int i = 0; i < 8; ++i)
                            a[dst + i] = ok ? src[i] : uint16_t(0);
                    }
                for (int row = 0; row < kBN; ++row)
                    for (int ch = 0; ch < 8; ++ch) {
                        const int dst = at(row, ch);
                        const bool ok = n0 + row < s.N;
                        const uint16_t* src = ok ? s.W + int64_t(n0 + row) * K + kt * kBK + ch * 8 : nullptr;
                        for (int i = 0; i < 8; ++i)
                            b[dst + i] = ok ? src[i] : uint16_t(0);
                    }
            };
            float acc[kBM][kBN] = {};
            for (int kt = 0; kt < KT; ++kt) {
                stage(kt % kST, kt);
                const uint16_t* a_s = As.data() + size_t(kt % kST) * kBM * kBK;
                const uint16_t* b_s = Bs.data() + size_t(kt % kST) * kBN * kBK;
                for (int kk = 0; kk < kBK / 16; ++kk)
                    for (int r = 0; r < kBM; ++r)
                        for (int c = 0; c < kBN; ++c) {
                            float d = acc[r][c];
                            for (int i = 0; i < 16; ++i) {
                                const int k = kk * 16 + i, ch = k >> 3, sub = k & 7;
                                const float a = decode(a_s[at(r, ch) + sub], f16);
                                const float b = decode(b_s[at(c, ch) + sub], f16);
                                d = std::fma(a, b, d);
                            }
                            acc[r][c] = d;
                        }
            }
            for (int r = 0; r < kBM; ++r) {
                const int64_t t = t0 + r;
                if (t >= T) continue;
                for (int c = 0; c < kBN; ++c) {
                    const int col = n0 + c;
                    if (col >= s.N) continue;
                    float& y = s.Y[t * s.ldy + col];
                    y = beta != 0.0f ? y + acc[r][c] : acc[r][c];
                }
            }
        }
    }
}

inline void oracle_single(bool f16, const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N,
                          int64_t K, int64_t ldy, float beta = 0.0f) {
    Seg s{W, Y, static_cast<int>(N), ldy};
    oracle_multi(f16, X, &s, 1, T, K, beta);
}

}  // namespace strata::prefill::thin_gemm
