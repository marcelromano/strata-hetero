// src/prefill/thin_gemm.cuh - CUDA sm_80+ implementation of the opt-in thin GEMM ported from Basalt a9e0d93
// (src/models/qwen4exp/prefill/gemm.cu: thin_kernel, ThinSegs, thin_fits, thin_launch, bf16_multi).
// Included by src/prefill/gemm.cu in CUDA builds only.  Nothing below is compiled or called unless
// STRATA_PF_THIN_GEMM=1 (see include/strata/prefill/thin_gemm.hpp: enabled()).
#pragma once
#if !defined(__HIPCC__)

#include "strata/prefill/thin_gemm.hpp"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

namespace strata::prefill::thin_cuda {

using namespace strata::prefill::thin_gemm;

__device__ __forceinline__ void th_cp16(void* smem, const void* gmem, bool valid) {
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(gmem), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void th_ldsm4(uint32_t (&r)[4], const void* smem) {
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(sa));
}
template <bool F16>
__device__ __forceinline__ void th_mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    if constexpr (F16)
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                     "{%0,%1,%2,%3};\n"
                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    else
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                     "{%0,%1,%2,%3};\n"
                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

/// Up to three weight matrices over the same X in one launch: segment s covers x-tiles [tile0[s], tile0[s + 1]).
struct ThinSegs {
    const uint16_t* W[kMaxSegs];
    float* Y[kMaxSegs];
    int N[kMaxSegs], tile0[kMaxSegs + 1];
    int64_t ldy[kMaxSegs];
    int n;
};

template <bool F16>
__global__ void __launch_bounds__(kThreads) thin_kernel(const uint16_t* __restrict__ X,
                                                        const __grid_constant__ ThinSegs sg,
                                                        int T, int K, float beta) {
    int seg = 0;
    while (seg + 1 < sg.n && (int) blockIdx.x >= sg.tile0[seg + 1]) ++seg;
    const uint16_t* __restrict__ W = sg.W[seg];
    float* __restrict__ Y = sg.Y[seg];
    const int N = sg.N[seg];
    const int64_t ldy = sg.ldy[seg];
    extern __shared__ __align__(16) uint16_t th_smem[];
    uint16_t* As = th_smem;
    uint16_t* Bs = th_smem + kST * kBM * kBK;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int64_t t0 = (int64_t) blockIdx.y * kBM;
    const int n0 = ((int) blockIdx.x - sg.tile0[seg]) * kBN, KT = K / kBK;
    auto load = [&](int st, int kt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int id = tid + i * kThreads, row = id >> 3, ch = id & 7;
            const bool ok = t0 + row < T;
            th_cp16(As + st * kBM * kBK + at(row, ch), X + (ok ? (t0 + row) * K : 0) + kt * kBK + ch * 8, ok);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int id = tid + i * kThreads, row = id >> 3, ch = id & 7;
            const bool ok = n0 + row < N;
            th_cp16(Bs + st * kBN * kBK + at(row, ch), W + (ok ? (int64_t) (n0 + row) * K : 0) + kt * kBK + ch * 8, ok);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    const int wm = warp >> 1, wn = warp & 1;   // the warp's 32 tokens and 32 rows of the block
    float acc[2][4][4] = {};
#pragma unroll
    for (int s = 0; s < kST - 1; ++s) {
        if (s < KT) load(s, s);
        else asm volatile("cp.async.commit_group;\n" ::);
    }
#pragma unroll 1
    for (int kt = 0; kt < KT; ++kt) {
        asm volatile("cp.async.wait_group %0;\n" ::"n"(kST - 2));
        __syncthreads();
        if (kt + kST - 1 < KT) load((kt + kST - 1) % kST, kt + kST - 1);
        else asm volatile("cp.async.commit_group;\n" ::);
        const uint16_t* a_s = As + (kt % kST) * kBM * kBK;
        const uint16_t* b_s = Bs + (kt % kST) * kBN * kBK;
#pragma unroll
        for (int kk = 0; kk < kBK / 16; ++kk) {
            uint32_t a[2][4], b[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
                th_ldsm4(a[mt], a_s + at(wm * 32 + mt * 16 + (lane & 15), kk * 2 + (lane >> 4)));
#pragma unroll
            for (int nb = 0; nb < 2; ++nb)
                th_ldsm4(b[nb], b_s + at(wn * 32 + nb * 16 + (lane & 7) + ((lane >> 4) << 3), kk * 2 + ((lane >> 3) & 1)));
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int nt = 0; nt < 4; ++nt)
                    th_mma<F16>(acc[mt][nt], a[mt], b[nt >> 1][(nt & 1) * 2], b[nt >> 1][(nt & 1) * 2 + 1]);
        }
    }
    const int g = lane >> 2, q = lane & 3;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            const int64_t t = t0 + wm * 32 + mt * 16 + rh * 8 + g;
            if (t >= T) continue;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int n = n0 + wn * 32 + nt * 8 + 2 * q + e;
                    if (n >= N) continue;
                    float* y = Y + t * ldy + n;
                    *y = beta != 0.0f ? *y + acc[mt][nt][rh * 2 + e] : acc[mt][nt][rh * 2 + e];
                }
        }
}

inline ThinSegs make_segs(const uint16_t* X, const Seg* src, int n, int64_t K, float beta) {
    ThinSegs sg{};
    sg.n = n;
    const Plan p = plan(src, n);
    for (int i = 0; i < n; ++i) {
        sg.W[i] = src[i].W;
        sg.Y[i] = src[i].Y;
        sg.N[i] = src[i].N;
        sg.ldy[i] = src[i].ldy;
        sg.tile0[i] = p.tile0[i];
    }
    sg.tile0[n] = p.tile0[n];
    (void) X; (void) K; (void) beta;
    return sg;
}

inline void thin_launch(bool f16, const uint16_t* X, const Seg* segs, int n, int64_t T, int64_t K, float beta,
                        cudaStream_t s) {
    const ThinSegs sg = make_segs(X, segs, n, K, beta);
    const dim3 grid((unsigned) sg.tile0[n], (unsigned) ((T + kBM - 1) / kBM));
    if (f16) thin_kernel<true><<<grid, kThreads, kSmemBytes, s>>>(X, sg, (int) T, (int) K, beta);
    else thin_kernel<false><<<grid, kThreads, kSmemBytes, s>>>(X, sg, (int) T, (int) K, beta);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "prefill gemm: thin product: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace strata::prefill::thin_cuda

#endif  // !defined(__HIPCC__)
