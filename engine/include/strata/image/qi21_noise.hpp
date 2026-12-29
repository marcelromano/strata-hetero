// include/strata/image/qi21_noise.hpp - the initial noise of a Qwen-Image-2.1 picture in Strata's own code (step 5):
// stable-diffusion.cpp 2988060's default noise (--rng cuda: PhiloxRNG, manual_seed(seed), one randn over the latent),
// from Strata's integer-only Philox generator, which reproduces the reference stream on each supported CPU. CPU; no ggml.
// strata_noise=1 patch uses; it reproduces sd.cpp's x86 GCC stream on every OS and CPU).  CPU; no ggml.
//
// Build note: the generated sine table is supplied with the source.
#pragma once

#include <cstdint>
#include <vector>

namespace strata::image {

// n values in the latent tensor's own order ([64][H][W] as sd.cpp's noise tensor holds them)
std::vector<float> qi21_noise(uint64_t seed, uint32_t n);

}  // namespace strata::image
