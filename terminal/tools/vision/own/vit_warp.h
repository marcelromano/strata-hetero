// tools/vision/own/vit_warp.h - the logical warp of the vision tower's reductions.
//
// A CUDA warp is 32 lanes; a HIP wave is 32 on RDNA and 64 on a wave64 card (gfx906, the CDNA class).
// Every reduction of vit_gpu.cu (block_sum, the softmax rows, the long softmax) is a butterfly over ONE
// logical warp followed by a combine of one partial per logical warp.  On a 64-lane wavefront the
// shuffle must name width 32: without it the two halves exchange lanes, the shared partials mix two
// groups, and the block sum is wrong.  On a 32-lane warp the width is the default and the arithmetic is
// the kernels' old one, bit for bit.
//
// The host has no shuffles: kWarpLanes is the only thing host code reads (32, the warp of a CUDA or
// RDNA card), and tests/core/vit_warp_test.cpp checks the rule against its own reference.
#pragma once

#include <cmath>

#if defined(__CUDACC__) || defined(__HIPCC__)
#include <cuda_runtime.h>   // (HIP maps it to hip_runtime.h): threadIdx, blockDim and the shuffles
#endif

namespace strata_vit {

constexpr int kWarpLanes = 32;
// the block ceiling of the reductions' shared partials (one per logical warp): a kernel launched with more threads
// than this would write past the array.
constexpr int kMaxBlockThreads = 1024;

#if defined(__CUDACC__) || defined(__HIPCC__)

#if defined(__HIPCC__)
#define VITW_SHFL_XOR(v, m) __shfl_xor((v), (m), kWarpLanes)
#else
#define VITW_SHFL_XOR(v, m) __shfl_xor_sync(0xffffffffu, (v), (m), kWarpLanes)
#endif

// the XOR butterfly of one logical warp: every lane ends with the warp's sum / max
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = kWarpLanes / 2; o > 0; o >>= 1) v += VITW_SHFL_XOR(v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    for (int o = kWarpLanes / 2; o > 0; o >>= 1) v = fmaxf(v, VITW_SHFL_XOR(v, o));
    return v;
}

// the logical warp a thread belongs to, its lane in it, and the logical warps of the block
__device__ __forceinline__ int warp_lane() { return (int) threadIdx.x % kWarpLanes; }
__device__ __forceinline__ int warp_index() { return (int) threadIdx.x / kWarpLanes; }
__device__ __forceinline__ int warps_in_block() { return ((int) blockDim.x + kWarpLanes - 1) / kWarpLanes; }

#undef VITW_SHFL_XOR
#endif

}  // namespace strata_vit
