// Process-wide overrides of the launch defaults, for tests and benchmarks
// (torch.ops.torchpoly._set_option). 0 (or -1 where noted) means the default.

#pragma once

#include <atomic>
#include <cstdint>
#include <string>

namespace torchpoly {

struct Options {
  std::atomic<int64_t> block_forward{0};  // CUDA threads per block, forward
  std::atomic<int64_t> block_adjoint{0};  // CUDA threads per block, adjoint (multiple of 32)
  std::atomic<int64_t> channels{0};       // channels per pass: 4, 8, 16, 32 or 64
  std::atomic<int64_t> tile{0};           // forward samples per thread: 1 or 2
  std::atomic<int64_t> adj_tile{0};       // CUDA adjoint samples per thread: 1 or 2
  std::atomic<int64_t> dim0_cache{-1};    // -1 default, 0 off, 1 on
  std::atomic<int64_t> stage{-1};         // CUDA forward write-back tile: -1 default, 0 off, 1 on
  std::atomic<int64_t> vec{-1};           // CUDA forward 16-byte row loads: -1 default, 0 off
  std::atomic<int64_t> residency{-1};     // CUDA blocks per SM (queue); 0 the natural grid; -1 default
  std::atomic<int64_t> min_blocks{0};     // CUDA launch bounds: blocks per SM (0: none)
  std::atomic<int64_t> scatter{0};        // CUDA adjoint: 0 default, 1 per-lane atomics, 2 grouped
  std::atomic<int64_t> cpu_adjoint{0};    // 0 default, 1 serial, 2 per-thread grids, 3 atomics
};

Options& options();

// Returns the previous value; throws on an unknown name.
int64_t set_option(const std::string& name, int64_t value);

}  // namespace torchpoly
