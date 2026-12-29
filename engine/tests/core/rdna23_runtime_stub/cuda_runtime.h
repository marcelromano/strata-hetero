// tests/core/rdna23_runtime_stub/cuda_runtime.h - minimal host-only stand-in
// for <cuda_runtime.h> so the STRATA_HIP_GFX906 branch of rdna23_opt.hpp can
// be compiled and exercised without any HIP runtime or GPU.  Counts every
// runtime query made by the header.
#pragma once

#include <cstddef>

namespace strata_rdna23_test_stub {

inline int get_device_calls = 0;
inline int get_device_properties_calls = 0;
inline int get_last_error_calls = 0;

inline void reset_counts() noexcept {
    get_device_calls = 0;
    get_device_properties_calls = 0;
    get_last_error_calls = 0;
}

inline int total_runtime_calls() noexcept {
    return get_device_calls + get_device_properties_calls + get_last_error_calls;
}

}  // namespace strata_rdna23_test_stub

using cudaError_t = int;
constexpr cudaError_t cudaSuccess = 0;

struct cudaDeviceProp {
    int integrated = 0;
    int warpSize = 32;
    const char* gcnArchName = "gfx906";
    int multiProcessorCount = 60;
    std::size_t totalGlobalMem = 0;
    const char* name = "AMD Radeon";
};

inline cudaError_t cudaGetDevice(int* dev) noexcept {
    ++strata_rdna23_test_stub::get_device_calls;
    if (dev != nullptr) *dev = 0;
    return cudaSuccess;
}

inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* prop, int dev) noexcept {
    ++strata_rdna23_test_stub::get_device_properties_calls;
    (void) dev;
    if (prop != nullptr) *prop = cudaDeviceProp{};
    return cudaSuccess;
}

inline cudaError_t cudaGetLastError() noexcept {
    ++strata_rdna23_test_stub::get_last_error_calls;
    return cudaSuccess;
}
