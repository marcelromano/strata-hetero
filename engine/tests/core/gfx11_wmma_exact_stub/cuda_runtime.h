// tests/core/gfx11_wmma_exact_stub/cuda_runtime.h - minimal host-only stand-in
// for <cuda_runtime.h> so the HIP runtime branch of gfx11_wmma_exact_select.hpp
// can be compiled and exercised without any HIP runtime or GPU.  Counts every
// runtime query made by the header.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata_gfx11_test_stub {

inline int get_device_calls = 0;
inline int get_device_properties_calls = 0;
inline int get_last_error_calls = 0;
inline int next_device = 0;
inline const char* device_arch = "gfx906";

inline void reset_counts() noexcept {
    get_device_calls = 0;
    get_device_properties_calls = 0;
    get_last_error_calls = 0;
}

inline int total_runtime_calls() noexcept {
    return get_device_calls + get_device_properties_calls + get_last_error_calls;
}

}  // namespace strata_gfx11_test_stub

using cudaError_t = int;
constexpr cudaError_t cudaSuccess = 0;

struct cudaDeviceProp {
    const char* gcnArchName = "gfx906";
    const char* name = "AMD Radeon";
    int integrated = 0;
    int warpSize = 64;
    int multiProcessorCount = 0;
    uint64_t totalGlobalMem = 0;
};

inline cudaError_t cudaGetDevice(int* dev) noexcept {
    ++strata_gfx11_test_stub::get_device_calls;
    if (dev != nullptr) *dev = strata_gfx11_test_stub::next_device;
    return cudaSuccess;
}

inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* prop, int dev) noexcept {
    ++strata_gfx11_test_stub::get_device_properties_calls;
    (void) dev;
    if (prop != nullptr) prop->gcnArchName = strata_gfx11_test_stub::device_arch;
    return cudaSuccess;
}

inline cudaError_t cudaGetLastError() noexcept {
    ++strata_gfx11_test_stub::get_last_error_calls;
    return cudaSuccess;
}
