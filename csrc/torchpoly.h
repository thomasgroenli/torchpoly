// torchpoly: tensor-product piecewise-polynomial operators.
//
// The operator A(x) maps a coefficient grid (the primal, extents x channels)
// to values at samples (the dual, n x channels). Sample s has, per dimension
// d, an interval index ix_d (int32) and a fraction f_d across that interval.
// Dimension d carries a basis of `order` pieces, each a polynomial of degree
// degp1 - 1 in f, and an addressing rule:
//
//   coefficient row   r = ix mod period
//   table row         t = ix mod table_period   (identity table: entry = slot)
//   cell              c = (ix * stride + table[t][slot]) mod extent
//   factor            w = sum_k coefs[r][slot][k] f^k
//
// Row (s, :) of A has, for every combination of slots (one per dimension),
// the product of the factors at the flat cell of the per-dimension cells.
// The forward computes dual = A primal, the adjoint primal = A^T dual.
// A sample with a NaN fraction in any dimension is masked: its row of A is
// zero and nothing is written for it.
//
// This header holds what the CPU and CUDA kernels share: the problem
// record and the per-dimension math. It is also compiled at run time by
// NVRTC (with the CUDA kernels), so it includes no system headers there.

#pragma once

#if defined(__CUDACC_RTC__)
typedef signed char int8_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;
#else
#include <cstdint>
#endif

#if defined(__CUDACC__)
#define TP_HD __host__ __device__ __forceinline__
#else
#define TP_HD inline
#endif

namespace torchpoly {

constexpr int kMaxDims = 32;

// Forward write modes.
enum Mode : int32_t {
  kAccumulate = 0,  // dual += A primal
  kOverwrite = 1,   // dual = A primal on unmasked rows; masked rows keep their values
  kFill = 2,        // dual = A primal, masked rows written as zero (fresh outputs)
};

// One dimension, in kernel order: dimensions run in descending order of
// basis order, so the order-1 dimensions come last and fold into one factor
// as a sample loads.
template <typename T>
struct Dim {
  const T* coefs;         // (period, order, degp1), contiguous
  const int32_t* table;   // (table_period, order), contiguous; nullptr: identity
  int64_t stride;         // |stride| < 2^31
  int32_t period;         // coefficient rows
  int32_t order;          // slots (basis functions per interval)
  int32_t degp1;          // polynomial coefficients per slot
  int32_t table_period;   // table rows (1 for the identity table)
  int32_t extent;         // primal cells along this dimension
  int32_t pstride;        // primal elements between consecutive cells (channels included)
  int32_t col;            // column of interval / frac holding this dimension
  int32_t row;            // order * degp1: elements per coefficient row
};

template <typename T>
struct Problem {
  const int32_t* interval;  // (n, ndim)
  const T* frac;            // (n, ndim)
  const T* src;             // forward: primal; adjoint: dual
  T* dst;                   // forward: dual;   adjoint: primal
  uint32_t* queue;          // CUDA chunk queue: one zeroed counter per grid row (or null)
  int64_t n;                // samples
  int32_t ndim;
  int32_t nact;             // dims 0 .. nact-1 have order > 1 (at least 1)
  int32_t channels;
  int32_t outer;            // prod of order over dims 1 .. nact-1
  int32_t mode;             // forward only (Mode)
  int32_t pad;
  Dim<T> dim[kMaxDims];
};

// a mod m in [0, m), m >= 1.
TP_HD int32_t pmod(int32_t a, int32_t m) {
  if (static_cast<uint32_t>(a) < static_cast<uint32_t>(m)) return a;
  if (m == 1) return 0;
  const int32_t r = a % m;
  return r < 0 ? r + m : r;
}

#if defined(__CUDACC__)
#define TP_COLD static __host__ __device__ __noinline__
#else
#define TP_COLD inline
#endif

// s mod m for s outside int32: kept out of line (it is a 64-bit division).
TP_COLD int32_t wrap64(int64_t s, int32_t m) {
  const int64_t r = s % m;
  return static_cast<int32_t>(r < 0 ? r + m : r);
}

// s mod m in [0, m), m >= 1; one period out of range resolves without a division.
TP_HD int32_t wrap(int64_t s, int32_t m) {
  if (s >= 0) {
    if (s < m) return static_cast<int32_t>(s);
    if (s < 2 * static_cast<int64_t>(m)) return static_cast<int32_t>(s - m);
  } else if (s >= -static_cast<int64_t>(m)) {
    return static_cast<int32_t>(s + m);
  }
  if (s == static_cast<int32_t>(s)) return pmod(static_cast<int32_t>(s), m);
  return wrap64(s, m);
}

template <typename T>
TP_HD T load_ro(const T* p) {
#if defined(__CUDA_ARCH__)
  return __ldg(p);
#else
  return *p;
#endif
}

// Polynomial with coefficients c[0 .. degp1) (low to high) at x, by Horner.
template <typename T>
TP_HD T horner(const T* c, int32_t degp1, T x) {
  T r = load_ro(c + degp1 - 1);
  for (int32_t k = degp1 - 2; k >= 0; --k) r = r * x + load_ro(c + k);
  return r;
}

// Offset of the coefficient row of interval ix.
template <typename T>
TP_HD int32_t row_offset(const Dim<T>& D, int32_t ix) {
  return pmod(ix, D.period) * D.row;
}

// Factor of slot `slot` for a sample at (ix, f), with roff = row_offset(D, ix):
// the weight w and the primal offset p of the cell.
template <typename T>
TP_HD void factor(const Dim<T>& D, int32_t slot, int32_t ix, T f, int32_t roff, T& w, int32_t& p) {
  w = horner(D.coefs + roff + slot * D.degp1, D.degp1, f);
  const int32_t entry =
      D.table ? load_ro(D.table + pmod(ix, D.table_period) * D.order + slot) : slot;
  p = wrap(static_cast<int64_t>(ix) * D.stride + entry, D.extent) * D.pstride;
}

}  // namespace torchpoly
