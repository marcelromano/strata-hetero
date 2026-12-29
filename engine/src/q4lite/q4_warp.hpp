// src/q4lite/q4_warp.hpp - the warp width the q4-lite reductions run at, read from the card instead of written as 32.
//
// A CUDA warp is 32 lanes; a HIP wave is 32 lanes on RDNA (gfx10xx / gfx11xx / gfx12xx) and 64 on a wave64 card
// (gfx906 and the CDNA-class architectures).  The hip_compat shim maps a CUDA warp onto a LOGICAL HALF of the 64-lane
// wavefront on a wave64 card (docs/AMD_HIP.md "gfx906"; intrinsics.hpp: __shfl with width 32), so there are two kinds
// of reduction and they need opposite answers:
//
//  - DATA SPLIT PER 32 LANES (the batched QSA kernels, DFlash2: `lane = threadIdx.x & 31`, each lane owns 4 or 8 dims
//    of one 32-lane group): the reduction must stay inside the 32-lane group, width 32, on every card.  Half a
//    wavefront is the right unit there, and the shim already gives it; a wave64-wide exchange would mix two groups.
//  - BLOCK-STAGED (the tree indexer score, the batched GDN step, the indexer append: reduce over the block with
//    `off = 16..1`, one partial per warp in shared memory, then combine the partials): the first stage must span the
//    WHOLE warp (64 on gfx906) and the combine must read one partial per warp.  Written for 32, a wave64 card leaves
//    the upper half out of the sum and reads uninitialised partials.
//
// q4_warp_lanes() is the warp width of the card, q4_warp_sum() the full-warp butterfly for it, and
// q4_block_partials_sum<Threads>() the fixed-order combine of a block's per-warp partials.  On a 32-lane warp every
// one of them is the arithmetic the kernels already had, bit for bit; host code reads 32.
#pragma once

// A host compiler (the CPU test, a tool) has no __device__ / __forceinline__: the helpers are plain host functions
// there, and on the host q4_warp_lanes() reads 32, the warp of a CUDA / RDNA card.
#if !defined(__CUDACC__) && !defined(__HIPCC__)
#define Q4W_DEVICE
#define Q4W_INLINE inline
#else
#define Q4W_DEVICE __device__
#define Q4W_INLINE __forceinline__
#endif

namespace strata::q4lite {

// Lanes of one warp / wavefront on the device this code runs on.
Q4W_DEVICE Q4W_INLINE int q4_warp_lanes() {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return warpSize;
#else
    return 32;
#endif
}

// XOR butterfly sum over one warp of `Lanes` lanes; every lane of it takes part.
template <int Lanes>
Q4W_DEVICE Q4W_INLINE float q4_warp_sum_of(float v) {
    static_assert(Lanes == 32 || Lanes == 64, "a warp is 32 or 64 lanes");
#if defined(__CUDACC__) || defined(__HIPCC__)
#pragma unroll
    for (int off = Lanes / 2; off > 0; off >>= 1) {
#if defined(__HIPCC__) && defined(STRATA_HIP_GFX906)
        // The gfx906 compat shim gives __shfl_xor_sync a 32-lane default width (STRATA_SHFL_W_DEFAULT = 32); the HIP
        // builtin's default width is the target's physical wave (64 on gfx906, 32 on gfx1100). q4_warp_sum() takes
        // <64> only where warpSize > 32, and on wave64 the Lanes=32 masks (16..1) also stay inside the 32-lane half.
        v += __shfl_xor(v, off);
#else
        v += __shfl_xor_sync(0xffffffffu, v, off, Lanes);
#endif
    }
#else
    (void) Lanes;   // the host has no shuffles: the CPU test checks the rule against its own reference
#endif
    return v;
}

Q4W_DEVICE Q4W_INLINE float q4_warp_sum(float v) {
    return q4_warp_lanes() > 32 ? q4_warp_sum_of<64>(v) : q4_warp_sum_of<32>(v);
}

// The warp a thread belongs to, and the thread's lane inside it.
#if defined(__CUDACC__) || defined(__HIPCC__)
Q4W_DEVICE Q4W_INLINE int q4_warp_index() { return static_cast<int>(threadIdx.x) / q4_warp_lanes(); }
Q4W_DEVICE Q4W_INLINE int q4_lane_index() { return static_cast<int>(threadIdx.x) % q4_warp_lanes(); }
#endif

// Warps in a block of `threads` threads (Threads is a multiple of the warp width).
Q4W_DEVICE Q4W_INLINE int q4_warps_in_block(int threads) { return threads / q4_warp_lanes(); }

// The block's sum from the per-warp partials part[0..warps): added in warp order, so on a 32-lane warp it is the
// kernels' ((p0 + p1) + p2) + p3 exactly (the loop is unrolled at the compile-time warp count for that reason:
// nothing may reassociate it).
template <int Threads>
Q4W_DEVICE Q4W_INLINE float q4_block_partials_sum(const float* part) {
    constexpr int kWarps32 = Threads / 32;
    constexpr int kWarps64 = Threads / 64;
    if (q4_warp_lanes() == 32) {
        float r = part[0];
#if defined(__CUDACC__) || defined(__HIPCC__)
#pragma unroll
#endif
        for (int i = 1; i < kWarps32; ++i) r += part[i];
        return r;
    }
    float r = part[0];
#if defined(__CUDACC__) || defined(__HIPCC__)
#pragma unroll
#endif
    for (int i = 1; i < kWarps64; ++i) r += part[i];
    return r;
}

}  // namespace strata::q4lite

#undef Q4W_DEVICE
#undef Q4W_INLINE
