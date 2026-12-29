// src/prefill/moe_fused_v2.cuh - opt-in v2 fused prompt-expert kernels (Basalt a9e0d93,
// src/models/qwen4exp/prefill/moe_fused_iq.cu: v2_kernel / v2_dec / V2 / launch_v2), ported to Strata.
//
// Slice: IQ3_XXS gate/up (256-value GGUF super-blocks) + IQ4_NL down (32-value GGUF blocks); sm_80+ only
// (cp.async.cg / cp.async.ca, ldmatrix, mma.sync m16n8k32.s8).  Included by moe_fused_iq.cu under
// !__HIPCC__ && !STRATA_FUSED_DECODE_ONLY, and compiled standalone by the nvcc -arch=sm_86 compile check.
// The kernels are pure device code; host activation is STRATA_PF_MOE_FUSED_V2=1 (moe_fused_v2.hpp).
//
// Differences from the v1 native_kernel (same math, different rounding order): 16-byte cp.async of raw GGUF
// bytes into double-buffered row slots, decoded directly into the mma A fragments (v2_dec), one fma per 32-value
// dot (d_w is half * small integer, so 1.5 * 2^23 * d_w is exact), 256 weight rows x up to 128 routed rows per
// work item, work distributed through an atomic item counter and 2 raw units of L2 prefetch.
#pragma once

#include "strata/prefill/moe_fused_v2.hpp"
#include "strata/prefill/moe_fused_iq.hpp"
// ggml-common.h (Strata's codebook tables: iq3xxs_grid, kvalues_iq4nl) is included by the caller with
// GGML_COMMON_IMPL_CUDA; see the standalone compile check for the minimal wrapper.

#if !defined(__HIPCC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace strata::prefill::fused::v2 {

constexpr int kThreads = moe_v2::kThreads;
constexpr int kWeightRows = moe_v2::kWeightRows;
constexpr int kRoutedRows = moe_v2::kRoutedRows;
constexpr int kCstr = moe_v2::kChunkCodes;
constexpr int kAct = kRoutedRows * kCstr + 4 * kRoutedRows * 4;
constexpr int kPf = moe_v2::kPrefetch;
constexpr int kMagic = moe_v2::kMagic;
constexpr float kMagicF = moe_v2::kMagicF;
constexpr int kAB = moe_v2::kAB;
__device__ __forceinline__ constexpr float dsf_v2(int type) {
    return type == moe_v2::kTypeIQ3XXS ? 0.25f : 0.125f;
}

// moe_fused.cu's grouping tables (the same layout fused::group writes)
struct Tables {
    int32_t *cnt, *off, *fill, *ts;
    int2* tiles;
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void cp16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)),
                 "l"(src));
}
__device__ __forceinline__ void cp4(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)),
                 "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ void pf_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p)); }
__device__ __forceinline__ void mma32(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(kMagic));
}
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned) __cvta_generic_to_shared(p))
                 : "memory");
}
__device__ __forceinline__ float dotf(int d) { return __int_as_float(d) - kMagicF; }
__device__ __forceinline__ float half_at(uint32_t w) { return __half2float(__ushort_as_half((unsigned short) w)); }
__device__ __forceinline__ uint32_t lds16(const uint8_t* sm, uint32_t off) { return *(const uint16_t*) (sm + off); }
// 32 bits at an even offset of shared memory
__device__ __forceinline__ uint32_t lds32_2a(const uint8_t* sm, uint32_t off) {
    const uint32_t* q = (const uint32_t*) (sm + (off & ~3u));
    return __byte_perm(q[0], q[1], (off & 2u) ? 0x5432u : 0x3210u);
}
// four codebook bytes with sign bits `nib` (bit k: byte k negative)
__device__ __forceinline__ uint32_t signed4(uint32_t gw, uint32_t nib) {
    const uint32_t s01 = (nib * 0x00204081u) & 0x01010101u;
    return (gw ^ (s01 * 0xFFu)) + s01;
}
__device__ __forceinline__ uint32_t ksign_nib(uint32_t s7, uint32_t hn) {
    return ((s7 >> (4 * hn)) & 15u) | (((uint32_t) __popc(s7) & hn) << 3);
}
__device__ __forceinline__ void table16(uint32_t q4, const uint32_t (&t)[4], uint32_t& lo, uint32_t& hi) {
    uint32_t tmp[2];
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t sh = 16 * i;
        const uint32_t l = __byte_perm(t[0], t[1], q4 >> sh), h = __byte_perm(t[2], t[3], q4 >> sh);
        tmp[i] = __byte_perm(l, h, sel >> sh);
    }
    lo = __byte_perm(tmp[0], tmp[1], 0x6420);
    hi = __byte_perm(tmp[0], tmp[1], 0x7531);
}

// Lane t's part of an A fragment row for 32-value sub-block `ib` of the raw unit at shared offset `ro`: `lo` the
// values 4t..4t+3, `hi` 16 + 4t..16 + 4t + 3, and the scales of the sub-block's two halves.  Strata's slice:
// IQ3_XXS gate/up (a 256-value super-block, `ds` = half(d) * 0.25) and IQ4_NL down (four 18-byte blocks).
template <int WT>
__device__ __forceinline__ void v2_dec(const uint8_t* sm, uint32_t ro, int ib, uint32_t t, const uint32_t* grid,
                                       const uint32_t (&kv)[4], float ds, uint32_t& lo, uint32_t& hi, float& dw0,
                                       float& dw1) {
    const uint32_t l = t >> 1, hn = t & 1;
    if constexpr (WT == moe_v2::kTypeIQ3XXS) {
        const uint32_t qa = sm[ro + 2 + 8 * ib + t], qb = sm[ro + 6 + 8 * ib + t];
        const uint32_t w2 = lds32_2a(sm, ro + 66 + 4 * ib);
        lo = signed4(grid[qa], ksign_nib((w2 >> (7 * l)) & 127u, hn));
        hi = signed4(grid[qb], ksign_nib((w2 >> (7 * l + 14)) & 127u, hn));
        dw0 = dw1 = ds * (float) (2 * (w2 >> 28) + 1);
    } else {   // IQ4_NL: a 128-value chunk's four 18-byte blocks
        const uint32_t bo = ro + 18 * ib;
        table16(lds32_2a(sm, bo + 2 + 4 * t), kv, lo, hi);
        dw0 = dw1 = half_at(lds16(sm, bo));
    }
}
#endif

// One work item: 256 weight rows x up to 128 routed rows of one expert (two 64-row tiles of group()'s tile list).
// 8 warps, warp w: weight rows 32 w.. (two m16 tiles) x all the item's routed rows (16 n8 tiles).  Along K: chunks
// of 128 values and units of raw weight bytes (IQ3_XXS: a 256-value super-block spans two chunks; IQ4_NL: four
// 18-byte blocks span one chunk), two shared buffers, one barrier per chunk.  `ctr`: launch's item counter, zero at
// the start; GU writes int8 H into `out`, down writes FP32 into `dm`.
template <int WT, bool GU>
__global__ void __launch_bounds__(kThreads, 1)
v2_kernel(const Batch b, const NativeGeom geo, const Tables tb, const uint8_t* __restrict__ act,
          const int32_t* __restrict__ src, uint8_t* __restrict__ out, float* __restrict__ dm, int* __restrict__ ctr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using C = moe_v2::Plan<WT, GU, GU ? kMoeEmbd : kMoeFF, GU ? kMoeGuRows : kMoeEmbd>;
    extern __shared__ __align__(16) uint8_t smem[];
    int* srow = (int*) (smem + C::off_srow);
    int* misc = (int*) (smem + C::off_misc);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2;
    const uint32_t t = lane & 3;
    [[maybe_unused]] const uint32_t* sgrid = nullptr;
    if constexpr (GU) {
        const uint32_t* gs = (const uint32_t*) iq3xxs_grid;
        if constexpr (C::gsm > 0) {
            for (int i = tid; i < C::gsm / 4; i += kThreads) ((uint32_t*) (smem + C::off_grid))[i] = gs[i];
            sgrid = (const uint32_t*) (smem + C::off_grid);
        } else {
            sgrid = gs;
        }
    }
    [[maybe_unused]] uint32_t kv[4] = {0, 0, 0, 0};
    if constexpr (!GU) {
#pragma unroll
        for (int k = 0; k < 16; ++k) kv[k >> 2] |= (uint32_t) (uint8_t) kvalues_iq4nl[k] << (8 * (k & 3));
    }
    const int t0 = tb.ts[b.e0], nwork = (tb.ts[b.e1] - t0) * C::nfb;
    // ldsm4 of a pair of n8 tiles: lanes 0-7 tile 2p bytes 0-15, 8-15 tile 2p bytes 16-31, 16-31 the same of 2p + 1
    const int b_lane = ((lane & 7) + 8 * (lane >> 4)) * kCstr + 16 * ((lane >> 3) & 1);
    auto row_ptr = [&](const uint8_t* bl, int f, int r) -> const uint8_t* {
        if constexpr (GU)
            return bl + ((r & 8) ? geo.up_off : 0) + (size_t) (128 * f + 8 * (r >> 4) + (r & 7)) * geo.gu_row;
        else
            return bl + geo.down_off + (size_t) (kWeightRows * f + r) * geo.d_row;
    };
    auto prefetch_unit = [&](const uint8_t* p, int u) {
        pf_l2(p + u * C::rb);
        pf_l2(p + u * C::rb + C::rb - 1);
    };

    if (tid == 0) misc[0] = atomicAdd(ctr, 1);
    __syncthreads();
    int w = misc[0];
    while (w < nwork) {
        const int2 tl = tb.tiles[t0 + w / C::nfb];
        const int fb = w % C::nfb, e = tl.x, row0 = tl.y;
        if (((row0 - tb.off[e]) & (kRoutedRows - 1)) != 0) {   // second tile of an item: take the next one
            __syncthreads();
            if (tid == 0) misc[0] = atomicAdd(ctr, 1);
            __syncthreads();
            w = misc[0];
            continue;
        }
        const int nrows = min(kRoutedRows, tb.off[e + 1] - row0), npairs = (nrows + 15) >> 4;
        const uint8_t* blob = b.blob[e - b.e0];
        int nxt = 0;
        if (tid == 0) nxt = atomicAdd(ctr, 1);
        if (tid < kRoutedRows) srow[tid] = tid < nrows ? (GU ? src[row0 + tid] : row0 + tid) : 0;
        uint32_t lo4[2][2];
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int hh = 0; hh < 2; ++hh)
                lo4[i][hh] = (uint32_t) (uintptr_t) row_ptr(blob, fb, 32 * warp + 16 * i + 8 * hh + g) & (C::cg - 1u);
        const uint8_t* myrow = row_ptr(blob, fb, tid);
        __syncthreads();

        auto load_raw = [&](int u) {
            const int dst = C::off_raw + (u & 1) * C::rawbuf;
#pragma unroll
            for (int k = 0; k < kWeightRows * C::np / kThreads; ++k) {
                const int idx = tid + k * kThreads, r = idx / C::np, p = idx - r * C::np;
                const uint8_t* a = row_ptr(blob, fb, r) + u * C::rb;
                const uint32_t mis = (uint32_t) (uintptr_t) a & (C::cg - 1u);
                if (p < (int) ((mis + C::rb + C::cg - 1) / C::cg)) {
                    if constexpr (C::cg == 16) cp16(smem + dst + r * C::slot + 16 * p, a - mis + 16 * p);
                    else cp4(smem + dst + r * C::slot + C::cg * p, a - mis + C::cg * p);
                }
            }
        };
        auto load_act = [&](int c) {
            const int so = (c & 1) * kAct;
#pragma unroll
            for (int k = 0; k < kRoutedRows * 12 / kThreads; ++k) {
                const int idx = tid + k * kThreads, r = idx / 12, p = idx - r * 12;
                if (r >= nrows) break;
                const uint8_t* s = act + (size_t) srow[r] * C::act_ld + (size_t) (2 * c) * kAB;
                if (p < 8) cp16(smem + so + r * kCstr + 16 * p, s + (p >> 2) * kAB + 16 * (p & 3));
                else cp4(smem + so + kRoutedRows * kCstr + 4 * ((p - 8) * kRoutedRows + r),
                         s + ((p - 8) >> 1) * kAB + 64 + 4 * (p & 1));
            }
        };
        load_raw(0);
        load_act(0);
        cp_commit();
#pragma unroll
        for (int u = 1; u <= kPf; ++u)
            if (u < C::nu) prefetch_unit(myrow, u);

        float acc[2][16][4];
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int n = 0; n < 16; ++n)
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[i][n][q] = 0.0f;
        uint32_t pr[2][2];
        [[maybe_unused]] float dd[2][2];
#pragma unroll 1
        for (int c = 0; c < C::nc; ++c) {
            cp_wait<0>();
            __syncthreads();
            if (c + 1 < C::nc) {
                load_act(c + 1);
                if ((c + 1) % C::cpr == 0) {
                    const int u = (c + 1) / C::cpr;
                    load_raw(u);
                    if (u + kPf < C::nu) prefetch_unit(myrow, u + kPf);
                }
            }
            cp_commit();
            if (c == 1) {   // the next item's first units into L2
                const int wn = misc[1];
                if (wn < nwork) {
                    const int2 tn = tb.tiles[t0 + wn / C::nfb];
                    if (((tn.y - tb.off[tn.x]) & (kRoutedRows - 1)) == 0) {
                        const uint8_t* nrow = row_ptr(b.blob[tn.x - b.e0], wn % C::nfb, tid);
#pragma unroll
                        for (int u = 0; u < kPf; ++u)
                            if (u < C::nu) prefetch_unit(nrow, u);
                    }
                }
            }
            if (c % C::cpr == 0) {
                const int u = c / C::cpr;
#pragma unroll
                for (int i = 0; i < 2; ++i)
#pragma unroll
                    for (int hh = 0; hh < 2; ++hh) {
                        pr[i][hh] = C::off_raw + (u & 1) * C::rawbuf + (32 * warp + 16 * i + 8 * hh + g) * C::slot +
                                    ((lo4[i][hh] + u * C::rb) & (C::cg - 1u));
                        if constexpr (GU) dd[i][hh] = half_at(lds16(smem, pr[i][hh])) * dsf_v2(WT);
                    }
            }
            const int so = (c & 1) * kAct;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t a[2][4];
                float dw[2][2], nm[2][2];
#pragma unroll
                for (int i = 0; i < 2; ++i)
#pragma unroll
                    for (int hh = 0; hh < 2; ++hh) {
                        uint32_t lo, hi;
                        float d0, d1;
                        v2_dec<WT>(smem, pr[i][hh], GU ? 4 * (c & 1) + j : j, t, sgrid, kv, GU ? dd[i][hh] : 0.0f,
                                   lo, hi, d0, d1);
                        a[i][hh] = lo;
                        a[i][2 + hh] = hi;
                        dw[i][hh] = d0;
                        nm[i][hh] = -kMagicF * d0;
                    }
                const float* sdx = (const float*) (smem + so + kRoutedRows * kCstr) + j * kRoutedRows;
#pragma unroll
                for (int np = 0; np < 8; ++np) {
                    if (np >= npairs) break;
                    uint32_t bq[4];
                    ldsm4(bq, smem + so + b_lane + np * 16 * kCstr + 32 * j);
#pragma unroll
                    for (int nn = 0; nn < 2; ++nn) {
                        const float2 dx = *(const float2*) (sdx + 16 * np + 8 * nn + 2 * t);
#pragma unroll
                        for (int i = 0; i < 2; ++i) {
                            float* ac = acc[i][2 * np + nn];
                            int d[4];
                            mma32(d, a[i], bq[2 * nn], bq[2 * nn + 1]);
                            ac[0] = __fmaf_rn(__fmaf_rn(dotf(d[0]), dw[i][0], nm[i][0]), dx.x, ac[0]);
                            ac[1] = __fmaf_rn(__fmaf_rn(dotf(d[1]), dw[i][0], nm[i][0]), dx.y, ac[1]);
                            ac[2] = __fmaf_rn(__fmaf_rn(dotf(d[2]), dw[i][1], nm[i][1]), dx.x, ac[2]);
                            ac[3] = __fmaf_rn(__fmaf_rn(dotf(d[3]), dw[i][1], nm[i][1]), dx.y, ac[3]);
                        }
                    }
                }
            }
            if (c == 0 && tid == 0) misc[1] = nxt;
        }

        if constexpr (GU) {
            // SwiGLU of feature 128 fb + 16 warp + 8 i + g; H per routed row and 32 features (warps 2k and 2k + 1)
            float* sam = (float*) (smem + (C::nc & 1) * kAct);
#pragma unroll
            for (int n = 0; n < 16; ++n)
#pragma unroll
                for (int cc = 0; cc < 2; ++cc) {
                    float am = 0.0f;
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const float gt = acc[i][n][cc], up = acc[i][n][2 + cc];
                        const float h = gt / (1.0f + __expf(-gt)) * up;
                        acc[i][n][cc] = h;
                        am = fmaxf(am, fabsf(h));
                    }
#pragma unroll
                    for (int o = 4; o < 32; o <<= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                    acc[0][n][2 + cc] = am;
                    if (g == 0) sam[warp * kRoutedRows + 8 * n + 2 * t + cc] = am;
                }
            __syncthreads();
            const int blk = 4 * fb + (warp >> 1), hh = blk & 1;
#pragma unroll
            for (int n = 0; n < 16; ++n)
#pragma unroll
                for (int cc = 0; cc < 2; ++cc) {
                    const int r = 8 * n + 2 * (int) t + cc;
                    const float am = fmaxf(acc[0][n][2 + cc], sam[(warp ^ 1) * kRoutedRows + r]);
                    if (r < nrows) {
                        const float inv = am > 0.0f ? 127.0f / am : 0.0f;
                        uint8_t* o = out + (size_t) (row0 + r) * (10 * kAB) + (blk >> 1) * kAB;
#pragma unroll
                        for (int i = 0; i < 2; ++i)
                            o[32 * hh + 16 * (warp & 1) + 8 * i + g] =
                                (uint8_t) (int8_t) __float2int_rn(acc[i][n][cc] * inv);
                        if ((warp & 1) == 0 && g == 0) *(float*) (o + 64 + 4 * hh) = am / 127.0f;
                    }
                }
        } else {
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int n = 0; n < 16; ++n)
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int r = 8 * n + 2 * (int) t + (q & 1);
                        if (r < nrows)
                            dm[(size_t) (row0 + r) * kMoeEmbd + kWeightRows * fb + 32 * warp + 16 * i + 8 * (q >> 1) + g] =
                                acc[i][n][q];
                    }
        }
        __syncthreads();
        w = misc[1];
    }
#endif
}

template <int WT, bool GU>
void launch(unsigned grid, const Batch& b, const NativeGeom& geo, const Tables& tb, const void* act,
            const int32_t* src, void* out, float* dm, int* ctr, cudaStream_t s) {
    using C = moe_v2::Plan<WT, GU, GU ? kMoeEmbd : kMoeFF, GU ? kMoeGuRows : kMoeEmbd>;
    v2_kernel<WT, GU><<<grid, kThreads, C::smem, s>>>(b, geo, tb, (const uint8_t*) act, src, (uint8_t*) out, dm, ctr);
}

}  // namespace strata::prefill::fused::v2
#endif
