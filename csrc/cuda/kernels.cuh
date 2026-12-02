// CUDA kernels for the forward and the adjoint, compiled at run time by
// NVRTC once per specialization (jit.cpp). A specialization `S` fixes, as
// compile-time constants:
//
//   T                    value type (float or double)
//   ndim, nact           dimensions; the first nact have order > 1
//   outer                prod of order over dims 1 .. nact-1
//   order(d), degp1(d)   per dimension, in kernel order
//   col(d)               column of interval / frac holding dimension d
//   identity(d)          identity table (entry = slot)
//   table_period(d)      table rows
//   stride(d)            cell = ix * stride + entry
//   block, ch, tk        threads per block, channels per pass, samples per thread
//   tail                 channels % ch: the last pass's width (0: none)
//   mode                 forward write mode (Mode)
//   cache0               keep dim 0's factors per sample
//   vec, stage           forward: 16-byte primal row loads; staged dual write-back
//   grouped              adjoint: the grouped warp scatter
//   queue                blocks take every chunk of samples from P.queue
//                        (a capped grid: the chunks in flight stay one
//                        contiguous window), else one chunk per block and
//                        a grid-stride step
//
// Everything else (pointers, periods, extents, strides of the primal, the
// channel count, n) is read from the Problem record, which lives in the
// kernel's constant bank.
//
// Per sample, each active dim's fraction and addressing (coefficient row,
// table row, cell base (ix * stride) mod extent) are computed once, and the
// order-1 dims fold into one weight and offset. Per combination, a slot's
// cell is then (base + entry) mod extent in 32-bit arithmetic. The
// combinations are an odometer over dims 1 .. nact-1 around dim 0; the
// partial products of the outer dims are stacked, so a step re-evaluates
// only the dims whose slot changed. Dim 0's factors are cached per sample.
//
// The adjoint scatters with atomics. A lane holds tk adjacent samples, so a
// warp holds 32 * tk consecutive ones. The warp first classifies them by
// cell key (each active dim's cell base and table row, and the order-1 dims'
// offset: equal keys mean equal addresses for every combination):
//   one cell    four channels at a time in a transposed shuffle tree, one
//               atomic per (combination, channel) for the warp;
//   two cells   the same for both cells in one eight-wide tree;
//   runs        (tk 1) equal cells in consecutive lanes (sorted samples): a
//               segmented scan, one atomic per run;
//   otherwise   one atomic per sample.

#pragma once

#include "torchpoly.h"

namespace torchpoly {
namespace cuda {

constexpr unsigned kFull = 0xffffffffu;
constexpr int kRunsMax = 24;  // most runs per warp for which the runs class pays

// The block's chunks of `per_block` samples: from the queue (S::queue) or
// blockIdx.x, then a grid-stride step. Called by every thread, in uniform
// control flow (it has barriers).
template <class S>
struct Chunks {
  int64_t per_block;
  __device__ __forceinline__ int64_t take(uint32_t* queue) const {
    __shared__ int64_t next;
    __syncthreads();
    if (threadIdx.x == 0) next = static_cast<int64_t>(atomicAdd(queue + blockIdx.y, 1u)) * per_block;
    __syncthreads();
    return next;
  }
  template <typename Problem>
  __device__ __forceinline__ int64_t first(const Problem& P) const {
    return S::queue ? take(P.queue) : static_cast<int64_t>(blockIdx.x) * per_block;
  }
  template <typename Problem>
  __device__ __forceinline__ int64_t next(const Problem& P, int64_t base) const {
    return S::queue ? take(P.queue) : base + static_cast<int64_t>(gridDim.x) * per_block;
  }
};

// (base + e) mod m for base in [0, m) and e >= 0: 32-bit unsigned, exact.
__device__ __forceinline__ int32_t cell_pos(int32_t base, int32_t e, int32_t m) {
  const uint32_t s = static_cast<uint32_t>(base) + static_cast<uint32_t>(e);
  uint32_t w = s >= static_cast<uint32_t>(m) ? s - static_cast<uint32_t>(m) : s;
  if (w >= static_cast<uint32_t>(m)) w = s % static_cast<uint32_t>(m);
  return static_cast<int32_t>(w);
}

// (base + e) mod m for base in [0, m) and any int32 e: 32-bit, exact.
__device__ __forceinline__ int32_t cell_any(int32_t base, int32_t e, int32_t m) {
  if (e >= 0) return cell_pos(base, e, m);
  const int32_t s = base + e;  // in [-2^31, 2^31): no overflow
  int32_t w = s < 0 ? s + m : s;
  if (static_cast<uint32_t>(w) >= static_cast<uint32_t>(m)) w = pmod(s, m);
  return w;
}

// Factor of slot `slot` of dimension d (a constant once the dimension loops
// unroll) for a sample with fraction f and addressing (roff, trow, base)
// (address_s): the weight w and the primal offset p.
template <class S>
__device__ __forceinline__ void factor_s(const Dim<typename S::T>& D, int d, int32_t slot,
                                         typename S::T f, int32_t roff, int32_t trow,
                                         int32_t base, typename S::T& w, int32_t& p) {
  using T = typename S::T;
  const int degp1 = S::degp1(d);
  const T* c = D.coefs + roff + slot * degp1;
  T r = load_ro(c + (degp1 - 1));
#pragma unroll
  for (int k = degp1 - 2; k >= 0; --k) r = r * f + load_ro(c + k);
  w = r;
  const int32_t cell = S::identity(d) ? cell_pos(base, slot, D.extent)
                                      : cell_any(base, load_ro(D.table + trow + slot), D.extent);
  p = cell * D.pstride;
}

// A sample's addressing in dimension d, once per sample: the coefficient
// row offset, the table row offset (trow * order) and the cell base
// (ix * stride) mod extent, exact (the slots' cells are (base + entry) mod
// extent).
template <class S>
__device__ __forceinline__ void address_s(const Dim<typename S::T>& D, int d, int32_t ix,
                                          int32_t& roff, int32_t& trow, int32_t& base) {
  roff = pmod(ix, D.period) * (S::order(d) * S::degp1(d));
  const int tp = S::table_period(d);
  trow = (S::identity(d) || tp == 1) ? 0 : pmod(ix, tp) * S::order(d);
  base = S::stride(d) == 1   ? pmod(ix, D.extent)
         : S::stride(d) == 0 ? 0
                             : wrap(static_cast<int64_t>(ix) * S::stride(d), D.extent);
}

template <class S>
struct Samples {
  using T = typename S::T;
  int64_t sn[S::tk];
  bool valid[S::tk];
  T fr[S::tk][S::nact];
  int32_t roff[S::tk][S::nact];
  int32_t trow[S::tk][S::nact];  // read for dims with a table only
  int32_t base[S::tk][S::nact];
  T wtail[S::tk];
  int32_t ptail[S::tk];
};

// Load the samples sn[k]: validity (in range and no NaN fraction), the
// active dims' fractions and addressing, and the order-1 dims folded into
// wtail / ptail. Every value is defined for every k, valid or not.
template <class S>
__device__ __forceinline__ void load_samples(const Problem<typename S::T>& P, Samples<S>& X) {
  using T = typename S::T;
#pragma unroll
  for (int k = 0; k < S::tk; ++k) {
    bool ok = X.sn[k] < P.n;
    T wt = T(1);
    int32_t pt = 0;
    int32_t ix[S::nact];
#pragma unroll
    for (int d = 0; d < S::nact; ++d) {
      ix[d] = 0;
      X.fr[k][d] = T(0);
    }
    if (ok) {
      const int32_t* iv = P.interval + X.sn[k] * S::ndim;
      const T* fv = P.frac + X.sn[k] * S::ndim;
#pragma unroll
      for (int d = 0; d < S::nact; ++d) {
        const T f = fv[S::col(d)];
        ok = ok && !isnan(f);
        ix[d] = iv[S::col(d)];
        X.fr[k][d] = f;
      }
#pragma unroll
      for (int d = S::ndim - 1; d >= S::nact; --d) {
        const T f = fv[S::col(d)];
        ok = ok && !isnan(f);
        int32_t roff, trow, base;
        address_s<S>(P.dim[d], d, iv[S::col(d)], roff, trow, base);
        T w;
        int32_t pd;
        factor_s<S>(P.dim[d], d, 0, f, roff, trow, base, w, pd);
        wt = w * wt;
        pt += pd;
      }
    }
    X.valid[k] = ok;
    X.wtail[k] = ok ? wt : T(1);
    X.ptail[k] = ok ? pt : 0;
#pragma unroll
    for (int d = 0; d < S::nact; ++d) {
      if (!ok) X.fr[k][d] = T(0);
      X.roff[k][d] = X.trow[k][d] = X.base[k][d] = 0;
      if (ok) address_s<S>(P.dim[d], d, ix[d], X.roff[k][d], X.trow[k][d], X.base[k][d]);
    }
  }
}

template <class S>
__host__ __device__ constexpr int cache0_size() {
  return S::cache0 ? S::order(0) : 1;
}

// Dim 0's factors for every slot, once per sample.
template <class S>
__device__ __forceinline__ void fill_cache0(const Problem<typename S::T>& P, const Samples<S>& X,
                                            typename S::T (&w0c)[S::tk][cache0_size<S>()],
                                            int32_t (&p0c)[S::tk][cache0_size<S>()]) {
  using T = typename S::T;
#pragma unroll
  for (int k = 0; k < S::tk; ++k) {
#pragma unroll
    for (int j = 0; j < cache0_size<S>(); ++j) {
      w0c[k][j] = T(0);
      p0c[k][j] = 0;
      if (S::cache0 && X.valid[k])
        factor_s<S>(P.dim[0], 0, j, X.fr[k][0], X.roff[k][0], X.trow[k][0], X.base[k][0],
                    w0c[k][j], p0c[k][j]);
    }
  }
}

// Call visit(weight[tk], offset[tk]) for every combination of slots, in the
// same order on every lane (the loop control is warp-uniform). Invalid
// samples get weight 0.
template <class S, typename Visit>
__device__ __forceinline__ void walk(const Problem<typename S::T>& P, const Samples<S>& X,
                                     const typename S::T (&w0c)[S::tk][cache0_size<S>()],
                                     const int32_t (&p0c)[S::tk][cache0_size<S>()],
                                     Visit&& visit) {
  using T = typename S::T;
  constexpr int NA = S::nact, TK = S::tk;
  int32_t idx[NA];
  T wpart[NA][TK];
  int32_t ppart[NA][TK];
#pragma unroll
  for (int d = 0; d < NA; ++d) {
    idx[d] = 0;
#pragma unroll
    for (int k = 0; k < TK; ++k) {
      wpart[d][k] = T(0);
      ppart[d][k] = 0;
    }
  }
  int top = NA - 1;  // the first step evaluates dims 1 .. nact-1
#pragma unroll 1
  for (int o = 0; o < S::outer; ++o) {
#pragma unroll
    for (int d = NA - 1; d >= 1; --d) {
      if (d > top) continue;
      const int up = d + 1 < NA ? d + 1 : NA - 1;
#pragma unroll
      for (int k = 0; k < TK; ++k) {
        const T wu = d + 1 < NA ? wpart[up][k] : X.wtail[k];
        const int32_t pu = d + 1 < NA ? ppart[up][k] : X.ptail[k];
        T w = T(0);
        int32_t pd = 0;
        if (X.valid[k])
          factor_s<S>(P.dim[d], d, idx[d], X.fr[k][d], X.roff[k][d], X.trow[k][d], X.base[k][d],
                      w, pd);
        wpart[d][k] = w * wu;
        ppart[d][k] = pd + pu;
      }
    }
    T wrest[TK];
    int32_t prest[TK];
#pragma unroll
    for (int k = 0; k < TK; ++k) {
      wrest[k] = NA > 1 ? wpart[NA > 1 ? 1 : 0][k] : X.wtail[k];
      prest[k] = NA > 1 ? ppart[NA > 1 ? 1 : 0][k] : X.ptail[k];
    }
    if (S::cache0) {
#pragma unroll
      for (int j = 0; j < cache0_size<S>(); ++j) {
        T wt[TK];
        int32_t pr[TK];
#pragma unroll
        for (int k = 0; k < TK; ++k) {
          wt[k] = w0c[k][j] * wrest[k];
          pr[k] = p0c[k][j] + prest[k];
        }
        visit(wt, pr);
      }
    } else {
#pragma unroll 1
      for (int32_t i0 = 0; i0 < S::order(0); ++i0) {
        T wt[TK];
        int32_t pr[TK];
#pragma unroll
        for (int k = 0; k < TK; ++k) {
          T w = T(0);
          int32_t pd = 0;
          if (X.valid[k])
            factor_s<S>(P.dim[0], 0, i0, X.fr[k][0], X.roff[k][0], X.trow[k][0], X.base[k][0], w,
                        pd);
          wt[k] = w * wrest[k];
          pr[k] = pd + prest[k];
        }
        visit(wt, pr);
      }
    }
#pragma unroll
    for (int d = 1; d < NA; ++d) {
      top = d;
      if (++idx[d] < S::order(d)) break;
      idx[d] = 0;
    }
  }
}

// ---------------------------------------------------------------------------
// Forward
// ---------------------------------------------------------------------------

// A row of CH values from 16-byte aligned memory, 16 bytes per load.
template <typename T, int CH>
__device__ __forceinline__ void load_row16(const T* src, T (&out)[CH]) {
  if constexpr (sizeof(T) == 4) {
    static_assert(CH % 4 == 0, "float rows load as float4");
#pragma unroll
    for (int q = 0; q < CH / 4; ++q) {
      const float4 v = __ldg(reinterpret_cast<const float4*>(src) + q);
      out[4 * q] = v.x;
      out[4 * q + 1] = v.y;
      out[4 * q + 2] = v.z;
      out[4 * q + 3] = v.w;
    }
  } else {
    static_assert(CH % 2 == 0, "double rows load as double2");
#pragma unroll
    for (int q = 0; q < CH / 2; ++q) {
      const double2 v = __ldg(reinterpret_cast<const double2*>(src) + q);
      out[2 * q] = v.x;
      out[2 * q + 1] = v.y;
    }
  }
}

// One pass over the combinations for channels ch_base .. ch_base + NCH of
// the samples in X (block chunk starting at sample `base`). NCH is S::ch for
// a full chunk and S::tail for the last, partial one.
template <class S, int NCH>
__device__ __forceinline__ void forward_chunk(const Problem<typename S::T>& P, const Samples<S>& X,
                                              const typename S::T (&w0c)[S::tk][cache0_size<S>()],
                                              const int32_t (&p0c)[S::tk][cache0_size<S>()],
                                              int64_t base, int ch_base, typename S::T* tile) {
  using T = typename S::T;
  constexpr int TK = S::tk;
  constexpr bool VEC = S::vec && NCH % (16 / sizeof(T)) == 0;
  const int64_t C = P.channels;
  T acc[TK][NCH];
#pragma unroll
  for (int k = 0; k < TK; ++k) {
#pragma unroll
    for (int c = 0; c < NCH; ++c) acc[k][c] = T(0);
  }
  if (S::mode == kAccumulate) {
#pragma unroll
    for (int k = 0; k < TK; ++k) {
      if (!X.valid[k]) continue;
      const T* row = P.dst + X.sn[k] * C + ch_base;
#pragma unroll
      for (int c = 0; c < NCH; ++c) acc[k][c] = row[c];
    }
  }
  walk<S>(P, X, w0c, p0c, [&](const T (&wt)[TK], const int32_t (&pr)[TK]) {
#pragma unroll
    for (int k = 0; k < TK; ++k) {
      if (!X.valid[k]) continue;
      const T* src = P.src + pr[k] + ch_base;
      if constexpr (VEC) {
        T row[NCH];
        load_row16<T, NCH>(src, row);
#pragma unroll
        for (int c = 0; c < NCH; ++c) acc[k][c] += row[c] * wt[k];
      } else {
#pragma unroll
        for (int c = 0; c < NCH; ++c) acc[k][c] += load_ro(src + c) * wt[k];
      }
    }
  });
  if (S::stage) {
    // Rows of the block's chunk in a shared tile (S::ch + 1 wide: the odd
    // stride spreads a lane's own-row writes over the banks; the last
    // column flags a row to write), then stored by consecutive threads.
    constexpr int ROW = S::ch + 1;
#pragma unroll
    for (int k = 0; k < TK; ++k) {
      const int r = k * S::block + threadIdx.x;
      const bool write = X.valid[k] || (S::mode == kFill && X.sn[k] < P.n);
#pragma unroll
      for (int c = 0; c < NCH; ++c) tile[r * ROW + c] = acc[k][c];
      tile[r * ROW + S::ch] = write ? T(1) : T(0);
    }
    __syncthreads();
    constexpr int total = TK * S::block * NCH;
    for (int e = threadIdx.x; e < total; e += S::block) {
      const int r = e / NCH, c = e - r * NCH;
      if (tile[r * ROW + S::ch] != T(0)) P.dst[(base + r) * C + ch_base + c] = tile[r * ROW + c];
    }
    __syncthreads();
    return;
  }
#pragma unroll
  for (int k = 0; k < TK; ++k) {
    // Masked samples write nothing, except into a fresh output (kFill).
    if (!(X.valid[k] || (S::mode == kFill && X.sn[k] < P.n))) continue;
    T* row = P.dst + X.sn[k] * C + ch_base;
#pragma unroll
    for (int c = 0; c < NCH; ++c) row[c] = acc[k][c];
  }
}

// Dynamic shared memory: tk * block * (ch + 1) values when S::stage.
template <class S>
__device__ __forceinline__ void forward_body(const Problem<typename S::T>& P) {
  using T = typename S::T;
  constexpr int TK = S::tk, CH = S::ch;
  extern __shared__ __align__(16) unsigned char smem[];
  T* tile = reinterpret_cast<T*>(smem);
  const int full = P.channels / CH;
  const int nchunks = full + (S::tail > 0 ? 1 : 0);
  const Chunks<S> chunks{static_cast<int64_t>(S::block) * TK};
  for (int64_t base = chunks.first(P); base < P.n; base = chunks.next(P, base)) {
    Samples<S> X;
#pragma unroll
    for (int k = 0; k < TK; ++k) X.sn[k] = base + static_cast<int64_t>(k) * S::block + threadIdx.x;
    load_samples<S>(P, X);
    T w0c[TK][cache0_size<S>()];
    int32_t p0c[TK][cache0_size<S>()];
    fill_cache0<S>(P, X, w0c, p0c);
    for (int chunk = blockIdx.y; chunk < nchunks; chunk += gridDim.y) {
      if (chunk < full) {
        forward_chunk<S, CH>(P, X, w0c, p0c, base, chunk * CH, tile);
      } else if constexpr (S::tail > 0) {
        forward_chunk<S, S::tail>(P, X, w0c, p0c, base, chunk * CH, tile);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Adjoint
// ---------------------------------------------------------------------------

enum GroupKind : int { kMixed = 0, kOne = 1, kTwo = 2, kRuns = 3 };

// A lane's tk samples are adjacent (sn = base + tk * lane + k), so a warp
// holds 32 * tk consecutive samples. Membership of the lane's samples in
// cell A / B is a bitmask over k.
struct Group {
  int kind;
  int lead_a, lead_b;  // lowest lane holding a sample of cell A / B
  unsigned in_a, in_b; // bit k: sample k is valid and in cell A / B
  int run_start;       // runs (tk 1): first lane of this lane's run
  bool run_tail;       // runs (tk 1): last lane of this lane's run
};

__device__ __forceinline__ bool bit(unsigned m, int k) { return ((m >> k) & 1u) != 0u; }

// A sample's cell key: per active dimension the cell base and (with a
// table) the table row, then the order-1 dims' offset. Equal keys mean equal
// addresses for every combination. fn(get) is called once per component.
template <class S, typename Fn>
__device__ __forceinline__ void for_key(const Samples<S>& X, Fn&& fn) {
#pragma unroll
  for (int d = 0; d < S::nact; ++d) {
    fn([&](int k) { return X.base[k][d]; });
    if (!S::identity(d)) fn([&](int k) { return X.trow[k][d]; });
  }
  if (S::ndim > S::nact) fn([&](int k) { return X.ptail[k]; });
}

// Every sample k with cell key equal to lane `lead`'s sample `klead`, as a
// bitmask (`cand` restricts the candidates). All lanes call it.
template <class S>
__device__ __forceinline__ unsigned same_cell(const Samples<S>& X, unsigned cand, int lead,
                                              int klead) {
  unsigned in = cand;
  for_key<S>(X, [&](auto get) {
    int32_t mine = 0;
#pragma unroll
    for (int k = 0; k < S::tk; ++k)
      if (k == klead) mine = get(k);
    const int32_t ref = __shfl_sync(kFull, mine, lead);
#pragma unroll
    for (int k = 0; k < S::tk; ++k)
      if (get(k) != ref) in &= ~(1u << k);
  });
  return in;
}

__device__ __forceinline__ int first_bit(unsigned m) { return m ? __ffs(m) - 1 : 0; }

// Classify the warp's samples (warp-uniform result; every shuffle runs on
// all lanes).
template <class S>
__device__ __forceinline__ Group classify(const Samples<S>& X) {
  constexpr int TK = S::tk;
  const int lane = threadIdx.x & 31;
  Group g{kMixed, 0, 0, 0u, 0u, 0, false};
  unsigned valid = 0;
#pragma unroll
  for (int k = 0; k < TK; ++k)
    if (X.valid[k]) valid |= 1u << k;
  const unsigned vmask = __ballot_sync(kFull, valid != 0u);
  if (vmask == 0u) return g;

  // A: the cell of the lowest lane's first valid sample.
  g.lead_a = __ffs(vmask) - 1;
  const int ka = __shfl_sync(kFull, first_bit(valid), g.lead_a);
  g.in_a = same_cell<S>(X, valid, g.lead_a, ka);
  g.in_b = valid & ~g.in_a;
  const unsigned bmask = __ballot_sync(kFull, g.in_b != 0u);
  if (bmask == 0u) {
    g.kind = kOne;
    return g;
  }

  // B: every other valid sample, if they share one cell.
  g.lead_b = __ffs(bmask) - 1;
  const int kb = __shfl_sync(kFull, first_bit(g.in_b), g.lead_b);
  const unsigned b = same_cell<S>(X, g.in_b, g.lead_b, kb);
  if (__all_sync(kFull, b == g.in_b)) {
    g.kind = kTwo;
    return g;
  }
  g.in_a = g.in_b = 0u;
  if (TK != 1) return g;

  // Runs of equal cells in consecutive lanes; an invalid lane is a run of
  // its own that adds nothing.
  const bool v = X.valid[0];
  bool differs = false;
  for_key<S>(X, [&](auto get) {
    const int32_t q = __shfl_up_sync(kFull, get(0), 1);
    differs = differs || q != get(0);
  });
  const int prev_valid = __shfl_up_sync(kFull, v ? 1 : 0, 1);
  const bool head = lane == 0 || !v || prev_valid == 0 || differs;
  const unsigned hb = __ballot_sync(kFull, head);
  if (__popc(hb) <= kRunsMax) {
    g.kind = kRuns;
    const unsigned upto = lane == 31 ? kFull : ((2u << lane) - 1u);
    g.run_start = 31 - __clz(hb & upto);
    g.run_tail = lane == 31 || ((hb >> (lane + 1)) & 1u) != 0u;
  }
  return g;
}

template <typename T>
__device__ __forceinline__ T warp_sum(T v) {
#pragma unroll
  for (int m = 16; m >= 1; m >>= 1) v += __shfl_xor_sync(kFull, v, m);
  return v;
}

// One address, four channels: returns the warp sum of channel `ch`
// (2 * h1 + h2, from lane bits 16 and 8) on every lane.
template <typename T>
__device__ __forceinline__ T tree4(const T (&v)[4], int& ch) {
  const int lane = threadIdx.x & 31;
  const bool h1 = (lane & 16) != 0, h2 = (lane & 8) != 0;
  const T a0 = (h1 ? v[2] : v[0]) + __shfl_xor_sync(kFull, h1 ? v[0] : v[2], 16);
  const T a1 = (h1 ? v[3] : v[1]) + __shfl_xor_sync(kFull, h1 ? v[1] : v[3], 16);
  T b = (h2 ? a1 : a0) + __shfl_xor_sync(kFull, h2 ? a0 : a1, 8);
  ch = (h1 ? 2 : 0) + (h2 ? 1 : 0);
  b += __shfl_xor_sync(kFull, b, 1);
  b += __shfl_xor_sync(kFull, b, 2);
  b += __shfl_xor_sync(kFull, b, 4);
  return b;
}

// Two addresses, four channels each: returns the sum for `slot` =
// 4 * h1 + 2 * h2 + h3 (h1: address B; then the channel), lane bits 16, 8, 4.
template <typename T>
__device__ __forceinline__ T tree8(const T (&a)[4], const T (&b)[4], int& slot) {
  const int lane = threadIdx.x & 31;
  const bool h1 = (lane & 16) != 0, h2 = (lane & 8) != 0, h3 = (lane & 4) != 0;
  T k1[4];
#pragma unroll
  for (int c = 0; c < 4; ++c)
    k1[c] = (h1 ? b[c] : a[c]) + __shfl_xor_sync(kFull, h1 ? a[c] : b[c], 16);
  T k2[2];
#pragma unroll
  for (int j = 0; j < 2; ++j)
    k2[j] = (h2 ? k1[2 + j] : k1[j]) + __shfl_xor_sync(kFull, h2 ? k1[j] : k1[2 + j], 8);
  T k3 = (h3 ? k2[1] : k2[0]) + __shfl_xor_sync(kFull, h3 ? k2[0] : k2[1], 4);
  slot = (h1 ? 4 : 0) + (h2 ? 2 : 0) + (h3 ? 1 : 0);
  k3 += __shfl_xor_sync(kFull, k3, 1);
  k3 += __shfl_xor_sync(kFull, k3, 2);
  return k3;
}

// The lane's samples' contribution to channel c of cell `in` (a bitmask).
template <typename T, int TK, int NCH>
__device__ __forceinline__ T lane_sum(const T (&dv)[TK][NCH], const T (&w)[TK], unsigned in, int c) {
  T s = T(0);
#pragma unroll
  for (int k = 0; k < TK; ++k)
    if (bit(in, k)) s += dv[k][c] * w[k];
  return s;
}

template <typename T, int TK, int NCH>
__device__ __forceinline__ void scatter_group(T* dst, const T (&dv)[TK][NCH], const T (&w)[TK],
                                              const int32_t (&prim)[TK], const Group& g,
                                              int ch_base) {
  const int lane = threadIdx.x & 31;
  const bool two = g.kind == kTwo;
  int32_t mine_a = 0, mine_b = 0;
#pragma unroll
  for (int k = TK - 1; k >= 0; --k) {
    if (bit(g.in_a, k)) mine_a = prim[k];
    if (bit(g.in_b, k)) mine_b = prim[k];
  }
  const int32_t pa = __shfl_sync(kFull, mine_a, g.lead_a) + ch_base;
  int32_t pb = 0;
  if (two) pb = __shfl_sync(kFull, mine_b, g.lead_b) + ch_base;
  // Four channels at a time through the transposed trees, the rest one by one.
  constexpr int NQ = NCH / 4;
#pragma unroll
  for (int q = 0; q < NQ; ++q) {
    T a[4], b[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      a[c] = lane_sum<T, TK, NCH>(dv, w, g.in_a, 4 * q + c);
      b[c] = lane_sum<T, TK, NCH>(dv, w, g.in_b, 4 * q + c);
    }
    int slot;
    if (two) {
      const T t = tree8(a, b, slot);
      if ((lane & 3) == 0) atomicAdd(dst + ((slot & 4) ? pb : pa) + 4 * q + (slot & 3), t);
    } else {
      const T t = tree4(a, slot);
      if ((lane & 7) == 0) atomicAdd(dst + pa + 4 * q + slot, t);
    }
  }
#pragma unroll
  for (int c = 4 * NQ; c < NCH; ++c) {
    const T ta = warp_sum(lane_sum<T, TK, NCH>(dv, w, g.in_a, c));
    if (lane == g.lead_a) atomicAdd(dst + pa + c, ta);
    if (two) {
      const T tb = warp_sum(lane_sum<T, TK, NCH>(dv, w, g.in_b, c));
      if (lane == g.lead_b) atomicAdd(dst + pb + c, tb);
    }
  }
}

template <typename T, int NCH>
__device__ __forceinline__ void scatter_runs(T* dst, const T (&dv)[NCH], T w, int32_t prim,
                                             bool v, const Group& g, int ch_base) {
  const int lane = threadIdx.x & 31;
  const bool issue = g.run_tail && v;
#pragma unroll
  for (int c = 0; c < NCH; ++c) {
    T x = v ? dv[c] * w : T(0);
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const T u = __shfl_up_sync(kFull, x, off);
      if (lane >= g.run_start + off) x += u;
    }
    if (issue) atomicAdd(dst + prim + ch_base + c, x);
  }
}

template <class S, int NCH>
__device__ __forceinline__ void adjoint_chunk(const Problem<typename S::T>& P, const Samples<S>& X,
                                              const typename S::T (&w0c)[S::tk][cache0_size<S>()],
                                              const int32_t (&p0c)[S::tk][cache0_size<S>()],
                                              const Group& g, int ch_base) {
  using T = typename S::T;
  constexpr int TK = S::tk;
  T dv[TK][NCH];
#pragma unroll
  for (int k = 0; k < TK; ++k) {
    const T* row = P.src + X.sn[k] * static_cast<int64_t>(P.channels) + ch_base;
#pragma unroll
    for (int c = 0; c < NCH; ++c) dv[k][c] = X.valid[k] ? row[c] : T(0);
  }
  walk<S>(P, X, w0c, p0c, [&](const T (&wt)[TK], const int32_t (&pr)[TK]) {
    if (S::grouped && (g.kind == kOne || g.kind == kTwo)) {
      scatter_group<T, TK, NCH>(P.dst, dv, wt, pr, g, ch_base);
    } else if (S::grouped && TK == 1 && g.kind == kRuns) {
      scatter_runs<T, NCH>(P.dst, dv[0], wt[0], pr[0], X.valid[0], g, ch_base);
    } else {
#pragma unroll
      for (int k = 0; k < TK; ++k) {
        if (!X.valid[k]) continue;
        T* out = P.dst + pr[k] + ch_base;
#pragma unroll
        for (int c = 0; c < NCH; ++c) atomicAdd(out + c, dv[k][c] * wt[k]);
      }
    }
  });
}

// S::block must be a multiple of 32: whole warps take part in the shuffles.
template <class S>
__device__ __forceinline__ void adjoint_body(const Problem<typename S::T>& P) {
  using T = typename S::T;
  static_assert(S::block % 32 == 0, "the adjoint runs whole warps");
  constexpr int CH = S::ch, TK = S::tk;
  const int full = P.channels / CH;
  const int nchunks = full + (S::tail > 0 ? 1 : 0);
  const Chunks<S> chunks{static_cast<int64_t>(S::block) * TK};
  for (int64_t base = chunks.first(P); base < P.n; base = chunks.next(P, base)) {
    Samples<S> X;
#pragma unroll
    for (int k = 0; k < TK; ++k) X.sn[k] = base + static_cast<int64_t>(threadIdx.x) * TK + k;
    load_samples<S>(P, X);
    T w0c[TK][cache0_size<S>()];
    int32_t p0c[TK][cache0_size<S>()];
    fill_cache0<S>(P, X, w0c, p0c);
    Group g{kMixed, 0, 0, 0u, 0u, 0, false};
    if (S::grouped) g = classify<S>(X);
    for (int chunk = blockIdx.y; chunk < nchunks; chunk += gridDim.y) {
      if (chunk < full) {
        adjoint_chunk<S, CH>(P, X, w0c, p0c, g, chunk * CH);
      } else if constexpr (S::tail > 0) {
        adjoint_chunk<S, S::tail>(P, X, w0c, p0c, g, chunk * CH);
      }
    }
  }
}

}  // namespace cuda
}  // namespace torchpoly
