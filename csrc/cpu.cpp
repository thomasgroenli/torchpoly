// CPU kernels. Samples are split over torch's intra-op threads. Per sample,
// each active dimension's factors are evaluated once for all of its slots;
// the combinations are walked as an odometer over dims 1 .. nact-1 around
// dim 0, keeping the partial products of the outer dims stacked, so a step
// multiplies in only the dims whose slot changed. The channels of a cell are
// contiguous and form the innermost loop.
//
// The adjoint scatters into the primal. With one thread it adds directly;
// with several, each thread accumulates into its own copy of the grid when
// the copies are cheap next to the scatter (deterministic for a given thread
// count), and otherwise adds atomically.

#include <ATen/ATen.h>
#include <ATen/Parallel.h>

#include <atomic>
#include <cmath>
#include <type_traits>
#include <vector>

#include "cpu.h"
#include "options.h"

namespace torchpoly {
namespace {

// Per-sample state: the factors of every slot of the active dims, and the
// order-1 dims folded into one weight and offset.
template <typename T>
struct SampleState {
  int32_t nact = 0;
  std::vector<T> w;         // [d * maxo + slot]
  std::vector<int32_t> p;   // [d * maxo + slot]
  int32_t maxo = 0;
  T wtail = 1;
  int32_t ptail = 0;

  explicit SampleState(const Problem<T>& P) : nact(P.nact) {
    for (int32_t d = 0; d < P.nact; ++d) maxo = std::max(maxo, P.dim[d].order);
    w.resize(static_cast<size_t>(P.nact) * maxo);
    p.resize(static_cast<size_t>(P.nact) * maxo);
  }

  // Evaluate sample s; false if it is masked (a NaN fraction).
  bool load(const Problem<T>& P, int64_t s) {
    const int32_t* iv = P.interval + s * P.ndim;
    const T* fv = P.frac + s * P.ndim;
    for (int32_t d = 0; d < P.ndim; ++d)
      if (std::isnan(fv[P.dim[d].col])) return false;
    for (int32_t d = 0; d < nact; ++d) {
      const Dim<T>& D = P.dim[d];
      const int32_t ix = iv[D.col];
      const T f = fv[D.col];
      const int32_t roff = row_offset(D, ix);
      for (int32_t o = 0; o < D.order; ++o) factor(D, o, ix, f, roff, w[d * maxo + o], p[d * maxo + o]);
    }
    wtail = 1;
    ptail = 0;
    for (int32_t d = P.ndim - 1; d >= nact; --d) {
      const Dim<T>& D = P.dim[d];
      const int32_t ix = iv[D.col];
      T wd;
      int32_t pd;
      factor(D, 0, ix, fv[D.col], row_offset(D, ix), wd, pd);
      wtail = wd * wtail;
      ptail += pd;
    }
    return true;
  }

  // Call visit(weight, offset) for every combination of slots.
  template <typename Visit>
  void walk(const Problem<T>& P, Visit&& visit) const {
    int32_t idx[kMaxDims] = {0};
    T wpart[kMaxDims];
    int32_t ppart[kMaxDims];
    const int32_t order0 = P.dim[0].order;
    int32_t top = nact - 1;
    for (int32_t o = 0; o < P.outer; ++o) {
      for (int32_t d = top; d >= 1; --d) {
        const T wu = d + 1 < nact ? wpart[d + 1] : wtail;
        const int32_t pu = d + 1 < nact ? ppart[d + 1] : ptail;
        wpart[d] = w[d * maxo + idx[d]] * wu;
        ppart[d] = p[d * maxo + idx[d]] + pu;
      }
      const T wrest = nact > 1 ? wpart[1] : wtail;
      const int32_t prest = nact > 1 ? ppart[1] : ptail;
      for (int32_t i0 = 0; i0 < order0; ++i0) visit(w[i0] * wrest, p[i0] + prest);
      for (int32_t d = 1; d < nact; ++d) {
        top = d;
        if (++idx[d] < P.dim[d].order) break;
        idx[d] = 0;
      }
    }
  }
};

template <typename T>
int64_t grain(const Problem<T>& P) {
  // About 4k multiply-adds per task at least.
  const int64_t per_sample =
      std::max<int64_t>(1, static_cast<int64_t>(P.outer) * P.dim[0].order * P.channels);
  return std::max<int64_t>(1, 4096 / per_sample);
}

// Call f with the channel count as a compile-time constant where it is a
// common one (the channel loops then unroll), else 0 (read it at run time).
template <typename F>
void with_channels(int32_t C, F&& f) {
  switch (C) {
    case 1: return f(std::integral_constant<int, 1>{});
    case 2: return f(std::integral_constant<int, 2>{});
    case 3: return f(std::integral_constant<int, 3>{});
    case 4: return f(std::integral_constant<int, 4>{});
    case 8: return f(std::integral_constant<int, 8>{});
    case 16: return f(std::integral_constant<int, 16>{});
    default: return f(std::integral_constant<int, 0>{});
  }
}

}  // namespace

template <typename T>
void cpu_forward(const Problem<T>& P) {
  with_channels(P.channels, [&](auto fixed) {
    constexpr int CF = decltype(fixed)::value;
    const int32_t C = CF ? CF : P.channels;
    at::parallel_for(0, P.n, grain(P), [&](int64_t begin, int64_t end) {
      SampleState<T> S(P);
      std::vector<T> acc(C);
      for (int64_t s = begin; s < end; ++s) {
        // The row is this sample's alone: start from it to accumulate, else
        // from zero, which clears it. A masked sample adds nothing.
        T* out = P.dst + s * C;
        if (P.accumulate) std::copy(out, out + C, acc.begin());
        else std::fill(acc.begin(), acc.end(), T(0));
        T* a = acc.data();
        if (S.load(P, s)) {
          S.walk(P, [&](T w, int32_t off) {
            const T* src = P.src + off;
            for (int32_t c = 0; c < C; ++c) a[c] += w * src[c];
          });
        }
        std::copy(acc.begin(), acc.end(), out);
      }
    });
  });
}

namespace {

// Scatter samples [begin, end) into dst. The channel loop is a run-time one:
// unrolled for a fixed count it scattered slower (16 channels, 4D: 1.8x) than
// the compiler's vectorized loop with its run-time alias check.
template <typename T>
void adjoint_range(const Problem<T>& P, int64_t begin, int64_t end, T* dst, bool atomic) {
  const int32_t C = P.channels;
  SampleState<T> S(P);
  for (int64_t s = begin; s < end; ++s) {
    if (!S.load(P, s)) continue;
    const T* dv = P.src + s * C;
    if (atomic) {
      S.walk(P, [&](T w, int32_t off) {
        T* out = dst + off;
        for (int32_t c = 0; c < C; ++c)
          std::atomic_ref<T>(out[c]).fetch_add(w * dv[c], std::memory_order_relaxed);
      });
    } else {
      S.walk(P, [&](T w, int32_t off) {
        T* out = dst + off;
        for (int32_t c = 0; c < C; ++c) out[c] += w * dv[c];
      });
    }
  }
}

}  // namespace

template <typename T>
void cpu_adjoint(const Problem<T>& P, int64_t primal_numel) {
  const int64_t threads = std::max<int64_t>(1, at::get_num_threads());
  const double work = static_cast<double>(P.n) * P.outer * P.dim[0].order * P.channels;
  int64_t how = options().cpu_adjoint.load();
  if (how == 0) {
    if (threads == 1 || work < (1 << 16) || at::in_parallel_region()) {
      how = 1;
    } else {
      const double copies = static_cast<double>(primal_numel) * threads;
      const bool fits = copies * sizeof(T) <= static_cast<double>(int64_t(1) << 29);
      how = fits && copies <= work ? 2 : 3;
    }
  }
  if (how == 1) {
    adjoint_range(P, 0, P.n, P.dst, false);
  } else if (how == 2) {
    // One grid per task, summed afterwards. Tasks are fixed ranges of
    // samples, so the result does not depend on scheduling.
    const int64_t tasks = std::min<int64_t>(threads, P.n);
    at::Tensor grids = at::zeros({tasks, primal_numel},
                                 at::TensorOptions().dtype(c10::CppTypeToScalarType<T>::value));
    T* base = grids.data_ptr<T>();
    at::parallel_for(0, tasks, 1, [&](int64_t tb, int64_t te) {
      for (int64_t t = tb; t < te; ++t) {
        const int64_t b = P.n * t / tasks, e = P.n * (t + 1) / tasks;
        adjoint_range(P, b, e, base + t * primal_numel, false);
      }
    });
    at::Tensor out = at::from_blob(P.dst, {primal_numel}, grids.options());
    out.add_(grids.sum(0));
  } else {
    at::parallel_for(0, P.n, grain(P), [&](int64_t b, int64_t e) {
      adjoint_range(P, b, e, P.dst, true);
    });
  }
}

template void cpu_forward<float>(const Problem<float>&);
template void cpu_forward<double>(const Problem<double>&);
template void cpu_adjoint<float>(const Problem<float>&, int64_t);
template void cpu_adjoint<double>(const Problem<double>&, int64_t);

}  // namespace torchpoly
