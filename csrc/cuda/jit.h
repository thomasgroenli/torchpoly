// Run-time compilation of the CUDA kernels (NVRTC), one per specialization.

#pragma once

#include <cuda_runtime.h>

#include <functional>
#include <string>

namespace torchpoly {
namespace cuda {

// The kernel `tp_kernel` of the program `source()` returns (it includes
// "kernels.cuh"), built for `device`: from the in-memory cache, else from
// the disk cache ($XDG_CACHE_HOME/torchpoly, default ~/.cache/torchpoly),
// else compiled by NVRTC (source() is only called then). `key` identifies
// the program; equal keys must mean equal programs. The result is a
// cudaKernel_t, for cudaLaunchKernel.
const void* kernel(const std::string& key, const std::function<std::string()>& source,
                   int device);

}  // namespace cuda
}  // namespace torchpoly
