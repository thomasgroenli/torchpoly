// CUDA implementations: launch configuration, specialization and launch.
//
// Every call runs a kernel specialized to its shape (kernels.cuh, compiled
// by NVRTC on first use; jit.cpp). Launch defaults, overridable with
// torch.ops.torchpoly._set_option:
//   channels per pass   all up to 4 channels; 8 up to 2 dims or 8 channels; else
//                       16 (the last pass takes the rest). The forward on a
//                       primal larger than L2 widens to one pass of the
//                       smallest of 16, 32, 64 that holds every channel
//                       (passes of 64 beyond); in float64 to at most 32, and
//                       only up to 2 dims (the wide pass, below)
//   samples per thread  forward: 2 below 3 dims, else 1, and 1 with the wide
//                       pass; adjoint: 2 (adjacent samples) with the grouped
//                       scatter above 64 samples per primal cell and more than
//                       4 channels or at most 16 dims, else 1
//   register cap        the adjoint with 2 samples per thread and 3+ active
//                       dims: 8 blocks per SM
//   threads per block   forward: 96 in 1D, else 64; adjoint: 96
//   dim-0 cache         2+ active dims, dim 0's order x samples per thread <= 16
//   forward rows        16-byte loads of primal rows when the channels allow;
//                       written back through a shared tile from 16 channels
//   grid                one block per chunk of samples; when that gives
//                       fewer than ~1024 blocks, channel passes spread over
//                       grid y
//
// The adjoint also reads the samples' measured order (order.h):
//   grouped scatter     on while the change rate is at most 0.79 (runs of
//                       equal cells longer than one sample on average), up to
//                       256 channels
//   residency           the natural grid while the primal, or the measured
//                       working set of the samples in flight at full
//                       occupancy, fits L2 x (stencil / 64)^0.25 (stencil:
//                       combinations per sample); otherwise the most of 1, 2,
//                       3, 4, 6, 8, 12, 16 blocks per SM whose working set
//                       fits (at most 3 with per-lane atomics), the blocks
//                       taking chunks from a queue (option residency forces a
//                       number of blocks per SM in either direction)
//
// The wide pass. A block walks its samples once per channel pass, and each
// pass reads a slice of every primal row it touches. While the primal fits
// L2, the next pass finds those rows there. Once it does not, the samples in
// flight touch more rows than L2 holds, the rows are evicted before the
// block's next pass, and every pass fetches them from DRAM again, in pieces
// of 32 bytes. Measured on 10^6 samples (RTX A6000 and 3090), one pass is
// 1.0-4.6x faster than the default passes over 1D-3D problems with 16-128
// channels on primals larger than L2, with one sample per thread. With two,
// the wide pass was up to 1.8x slower than the default on densely sampled
// grids (the accumulators' registers cost occupancy). Not widened: float64 in
// 3+ dims, which was 0.87-0.95x at 32 channels.

// The c10 headers, not ATen/cuda/CUDAContext.h, which includes the cuBLAS,
// cuSPARSE and cuSOLVER headers (torch's Windows wheels ship none).
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <sstream>
#include <string>

#include "../ops_impl.h"
#include "../options.h"
#include "../order.h"
#include "jit.h"

namespace torchpoly {
namespace {

constexpr int64_t kResidentBlocks = 1024;
constexpr int kMaxBlock = 256;
constexpr int kCache0Max = 16;          // most dim-0 factors cached per thread
constexpr size_t kStageMaxBytes = 48 << 10;
constexpr int kWideChannels = 64;       // the wide pass's most channels (float32)

struct Config {
  int ch = 4, tk = 1, block = 64, min_blocks = 0;
  bool cache0 = false, vec = false, stage = false, grouped = true, queue = false;
  size_t smem = 0;
  dim3 grid;
};

// Change rate up to which the grouped scatter pays: sorted uniform input at
// half a sample per cell, (1 - e^-0.5) / 0.5.
constexpr double kGroupedMaxChangeRate = 0.79;
constexpr int64_t kGroupedMaxChannels = 256;

// The forward's wide pass (header comment): the channels of one pass for a
// primal of more than `l2` bytes, or 0 to keep the default passes of `ch`.
template <typename T>
int wide_pass(const Problem<T>& P, int ch, int64_t l2) {
  const int most = sizeof(T) == 4 ? kWideChannels : (P.ndim <= 2 ? kWideChannels / 2 : 0);
  if (P.channels <= ch || ch >= most) return 0;
  double cells = 1;
  for (int d = 0; d < P.ndim; ++d) cells *= P.dim[d].extent;
  if (cells * static_cast<double>(P.channels) * sizeof(T) <= static_cast<double>(l2)) return 0;
  int w = 16;
  while (w < P.channels && w < most) w *= 2;
  return w;
}

template <typename T>
Config configure(const Problem<T>& P, bool adjoint, const Prepared* prep, int64_t l2) {
  const Options& o = options();
  Config c;
  const int64_t ch = o.channels.load();
  bool wide = false;
  if (ch != 0) {
    TORCH_CHECK(ch == 4 || ch == 8 || ch == 16 || ch == 32 || ch == 64, kName,
                ": option channels must be 4, 8, 16, 32 or 64, got ", ch);
    c.ch = static_cast<int>(ch);
  } else {
    if (P.channels <= 4) {
      c.ch = P.channels;
    } else if (P.ndim <= 2 || P.channels <= 8) {
      c.ch = 8;
    } else {
      c.ch = 16;
    }
    const int w = adjoint ? 0 : wide_pass(P, c.ch, l2);
    if (w != 0) {
      c.ch = w;
      wide = true;
    }
  }

  const int64_t tile = o.tile.load();
  TORCH_CHECK(tile >= 0 && tile <= 2, kName, ": option tile must be 1 or 2");
  const int64_t scatter = o.scatter.load();
  TORCH_CHECK(scatter >= 0 && scatter <= 2, kName, ": option scatter must be 0, 1 or 2");
  if (!adjoint || scatter == 2) {
    c.grouped = true;
  } else if (scatter == 1) {
    c.grouped = false;
  } else {
    c.grouped = P.channels <= kGroupedMaxChannels &&
                change_counts(*prep).rate() <= kGroupedMaxChangeRate;
  }
  if (adjoint) {
    const int64_t at = o.adj_tile.load();
    TORCH_CHECK(at >= 0 && at <= 2, kName, ": option adj_tile must be 1 or 2");
    // Two adjacent samples per lane put a warp's 64 samples in at most two
    // cells once a cell holds more than 64 on average.
    double cells = 1;
    for (int d = 0; d < P.ndim; ++d) cells *= P.dim[d].extent;
    const bool dense = static_cast<double>(P.n) / cells > 64;
    const bool wide = P.channels > 4 || P.ndim <= 16;
    c.tk = at != 0 ? static_cast<int>(at) : (c.grouped && dense && wide ? 2 : 1);
  } else {
    c.tk = tile != 0 ? static_cast<int>(tile) : (P.ndim < 3 && !wide ? 2 : 1);
  }

  const int64_t block = adjoint ? o.block_adjoint.load() : o.block_forward.load();
  if (block != 0) {
    TORCH_CHECK(block >= 32 && block <= kMaxBlock && block % 32 == 0, kName,
                ": block size must be a multiple of 32 in [32, ", kMaxBlock, "]");
    c.block = static_cast<int>(block);
  } else {
    c.block = (adjoint || P.ndim == 1) ? 96 : 64;
  }

  const int64_t cache = o.dim0_cache.load();
  const bool possible = P.nact >= 2 && P.dim[0].order * c.tk <= kCache0Max;
  c.cache0 = possible && cache != 0;
  const int64_t mb = o.min_blocks.load();
  c.min_blocks = mb != 0 ? static_cast<int>(mb) : (adjoint && c.tk == 2 && P.nact >= 3 ? 8 : 0);
  if (c.min_blocks < 0) c.min_blocks = 0;

  if (!adjoint) {
    const int64_t lanes = 16 / static_cast<int64_t>(sizeof(T));
    const bool aligned = reinterpret_cast<uintptr_t>(P.src) % 16 == 0;
    c.vec = P.channels % lanes == 0 && aligned && o.vec.load() != 0;
    const int64_t stage = o.stage.load();
    c.stage = stage < 0 ? P.channels >= 16 : stage > 0;
    c.smem = c.stage ? static_cast<size_t>(c.tk) * c.block * (c.ch + 1) * sizeof(T) : 0;
    if (c.smem > kStageMaxBytes) {
      c.stage = false;
      c.smem = 0;
    }
  }

  const int64_t per_block = static_cast<int64_t>(c.block) * c.tk;
  const int64_t blocks = (P.n + per_block - 1) / per_block;
  const int64_t gx = std::min<int64_t>(blocks, std::numeric_limits<int32_t>::max());
  const int64_t chunks = (P.channels + c.ch - 1) / c.ch;
  const int64_t gy =
      std::clamp<int64_t>(kResidentBlocks / gx, 1, std::min<int64_t>(chunks, 65535));
  c.grid = dim3(static_cast<unsigned>(gx), static_cast<unsigned>(gy), 1);
  return c;
}

// The specialization: everything the kernel takes as a compile-time
// constant, packed compactly.
template <typename T>
void specialize(const Problem<T>& P, const Config& c, bool adjoint, std::string& key) {
  key.clear();
  auto put = [&](int64_t v) { key.append(reinterpret_cast<const char*>(&v), sizeof(v)); };
  put(adjoint);
  put(sizeof(T));
  put(P.ndim);
  put(P.nact);
  put(c.block);
  put(c.ch);
  put(P.channels % c.ch);
  put(c.tk);
  put(adjoint ? 0 : P.accumulate);
  put(c.cache0);
  put(c.vec);
  put(c.stage);
  put(c.grouped);
  put(c.min_blocks);
  put(c.queue);
  for (int d = 0; d < P.ndim; ++d) {
    const Dim<T>& D = P.dim[d];
    put(D.order);
    put(D.degp1);
    put(D.col);
    put(D.table == nullptr);
    put(D.table_period);
    put(D.stride);
  }
}

// The program NVRTC builds for a specialization.
template <typename T>
std::string source(const Problem<T>& P, const Config& c, bool adjoint) {
  const char* type = sizeof(T) == 4 ? "float" : "double";
  std::ostringstream s;
  auto list = [&](auto field) {
    s << "{";
    for (int d = 0; d < P.ndim; ++d) s << (d ? ", " : "") << field(P.dim[d]);
    s << "}";
  };
  s << "#include \"kernels.cuh\"\n"
    << "struct Spec {\n"
    << "  using T = " << type << ";\n"
    << "  static constexpr int ndim = " << P.ndim << ", nact = " << P.nact
    << ", outer = " << P.outer << ";\n"
    << "  static constexpr int block = " << c.block << ", ch = " << c.ch
    << ", tail = " << P.channels % c.ch << ", tk = " << c.tk << ";\n"
    << "  static constexpr bool accumulate = " << (adjoint ? 0 : P.accumulate)
    << ", cache0 = " << c.cache0 << ", vec = " << c.vec
    << ", stage = " << c.stage << ", grouped = " << c.grouped << ", queue = " << c.queue
    << ";\n";
  const char* fn = "  __host__ __device__ static constexpr ";
  s << fn << "int order(int d) { constexpr int v[] = ";
  list([](const Dim<T>& D) { return D.order; });
  s << "; return v[d]; }\n" << fn << "int degp1(int d) { constexpr int v[] = ";
  list([](const Dim<T>& D) { return D.degp1; });
  s << "; return v[d]; }\n" << fn << "int col(int d) { constexpr int v[] = ";
  list([](const Dim<T>& D) { return D.col; });
  s << "; return v[d]; }\n" << fn << "bool identity(int d) { constexpr bool v[] = ";
  list([](const Dim<T>& D) { return D.table == nullptr ? "true" : "false"; });
  s << "; return v[d]; }\n" << fn << "int table_period(int d) { constexpr int v[] = ";
  list([](const Dim<T>& D) { return D.table_period; });
  s << "; return v[d]; }\n" << fn << "long long stride(int d) { constexpr long long v[] = ";
  list([](const Dim<T>& D) { return std::to_string(D.stride) + "LL"; });
  s << "; return v[d]; }\n"
    << "};\n"
    << "extern \"C\" __global__ void __launch_bounds__(" << c.block
    << (c.min_blocks ? ", " + std::to_string(c.min_blocks) : std::string()) << ")\n"
    << "tp_kernel(const __grid_constant__ torchpoly::Problem<" << type << "> P) {\n"
    << "  torchpoly::cuda::" << (adjoint ? "adjoint" : "forward") << "_body<Spec>(P);\n"
    << "}\n";
  return s.str();
}

// Candidate blocks per SM for the residency rule.
constexpr int kResidencySteps[] = {1, 2, 3, 4, 6, 8, 12, 16};
// Most blocks per SM with per-lane atomics: they flood the memory system
// whatever the working set.
constexpr int kPerLaneMaxBlocks = 3;

template <typename T>
const void* compiled(const Problem<T>& P, const Config& c, bool adjoint, int device) {
  thread_local std::string key;
  specialize(P, c, adjoint, key);
  return cuda::kernel(key, [&] { return source(P, c, adjoint); }, device);
}

// Cap the grid at `per_sm` blocks per SM, the blocks taking chunks from the
// queue when that leaves fewer blocks than chunks.
template <typename T>
void cap_grid(const Problem<T>& P, Config& c, int64_t per_sm, int64_t sms) {
  const int64_t per_block = static_cast<int64_t>(c.block) * c.tk;
  const int64_t n_chunks = (P.n + per_block - 1) / per_block;
  const int64_t cap = per_sm * sms;
  int64_t gx = std::min<int64_t>(c.grid.x, cap);
  const int64_t chunks = (P.channels + c.ch - 1) / c.ch;
  const int64_t gy =
      std::clamp<int64_t>(kResidentBlocks / gx, 1, std::min<int64_t>(chunks, 65535));
  gx = std::max<int64_t>(1, std::min<int64_t>(gx, cap / gy));
  c.grid = dim3(static_cast<unsigned>(gx), static_cast<unsigned>(gy), 1);
  c.queue = gx < n_chunks;
}

// The adjoint's blocks per SM from the samples' measured working set
// (order.h); 0 for the natural grid.
template <typename T>
int64_t adjoint_residency(const Problem<T>& P, const Prepared& prep, const Config& c,
                          int device, int64_t sms, int64_t l2) {
  if (sms <= 0 || l2 <= 0) return 0;
  const double combos = static_cast<double>(P.outer) * P.dim[0].order;
  const double limit = static_cast<double>(l2) * std::pow(combos / 64.0, 0.25);
  const double cell_bytes = static_cast<double>(sizeof(T)) * P.channels;
  double cells = 1;
  for (int d = 0; d < P.ndim; ++d) cells *= P.dim[d].extent;
  if (cells * cell_bytes <= limit) return 0;  // the whole primal fits
  if (order_keys(prep) > kMaxOrderKeys) return 0;
  // Full occupancy of the queue kernel bounds the candidates.
  Config q = c;
  q.queue = true;
  int full = 0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &full, compiled(P, q, true, device), c.block, c.smem));
  full = std::max(full, 1);
  std::vector<int64_t> steps;
  for (int k : kResidencySteps) {
    const int64_t s = std::min(k, full);
    if (steps.empty() || steps.back() != s) steps.push_back(s);
  }
  const int64_t per_block = static_cast<int64_t>(c.block) * c.tk;
  std::vector<int64_t> windows;
  for (int64_t k : steps) windows.push_back(k * sms * per_block);
  const std::vector<double> ws = working_set(prep, windows);
  if (ws.back() * cell_bytes <= limit) return 0;
  int64_t k = steps.front();
  for (size_t i = 0; i < steps.size(); ++i)
    if (ws[i] * cell_bytes <= limit) k = steps[i];
  return c.grouped ? k : std::min<int64_t>(k, kPerLaneMaxBlocks);
}

template <typename T>
void launch(const Problem<T>& in, bool adjoint, const Prepared* prep) {
  Problem<T> P = in;
  const int device = c10::cuda::current_device();
  int sm_count = 0, l2_bytes = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, device));
  Config c = configure(P, adjoint, prep, l2_bytes);
  const int64_t forced = options().residency.load();
  const int64_t sms = sm_count;
  const int64_t per_sm =
      forced >= 0 ? forced
                  : (adjoint ? adjoint_residency(P, *prep, c, device, sms, l2_bytes) : 0);
  if (per_sm > 0) cap_grid(P, c, per_sm, sms);
  const void* fn = compiled(P, c, adjoint, device);
  at::Tensor queue;
  if (c.queue) {
    queue = at::zeros({static_cast<int64_t>(c.grid.y)},
                      at::TensorOptions().dtype(at::kInt).device(at::kCUDA, device));
    P.queue = reinterpret_cast<uint32_t*>(queue.data_ptr<int32_t>());
  }
  void* args[] = {&P};
  C10_CUDA_CHECK(cudaLaunchKernel(fn, c.grid, dim3(c.block), args, c.smem,
                                  c10::cuda::getCurrentCUDAStream()));
}

struct CudaBackend {
  struct Guard {
    explicit Guard(at::Device device) : guard(device) {}
    c10::cuda::CUDAGuard guard;
  };
  template <typename T>
  static void forward(const Problem<T>& P) {
    launch(P, false, nullptr);
  }
  template <typename T>
  static void adjoint(const Problem<T>& P, const Prepared& prep, int64_t) {
    launch(P, true, &prep);
  }
};

}  // namespace

TORCH_LIBRARY_IMPL(torchpoly, CUDA, m) {
  m.impl("forward", &forward_op<CudaBackend>);
  m.impl("adjoint", &adjoint_op<CudaBackend>);
  m.impl("forward_", &forward_inplace_op<CudaBackend>);
  m.impl("adjoint_", &adjoint_inplace_op<CudaBackend>);
}

}  // namespace torchpoly
