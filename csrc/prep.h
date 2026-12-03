// Host-side preparation shared by the CPU and CUDA implementations:
// argument validation and the Problem record.

#pragma once

#include <ATen/ATen.h>
#include <ATen/MemoryOverlap.h>
#include <c10/util/Optional.h>

#include <algorithm>
#include <limits>
#include <numeric>
#include <vector>

#include "torchpoly.h"

namespace torchpoly {

using TensorList = at::TensorList;
using OptTensorList = c10::List<std::optional<at::Tensor>>;

// The inputs of one call, validated, contiguous and in kernel order. The
// tensors are held here so the pointers in the Problem stay valid.
struct Prepared {
  int64_t ndim = 0;
  int64_t n = 0;
  int64_t channels = 0;
  int64_t combos = 1;
  int64_t nact = 1;
  int64_t outer = 1;
  std::vector<int64_t> perm;         // kernel dim k is the caller's dim perm[k]
  std::vector<int64_t> extents;      // caller order
  std::vector<at::Tensor> coefs;     // caller order, contiguous
  std::vector<at::Tensor> tables;    // caller order, contiguous or undefined
  std::vector<int64_t> strides;      // caller order
  at::Tensor interval, frac;         // contiguous
};

inline const char* kName = "torchpoly";

// Validate the basis and the sample positions against `dtype` / `device`.
inline Prepared prepare(TensorList coefficients, const OptTensorList& tables,
                        at::IntArrayRef strides, const at::Tensor& interval,
                        const at::Tensor& frac, at::ScalarType dtype, at::Device device) {
  Prepared P;
  const int64_t ndim = static_cast<int64_t>(coefficients.size());
  TORCH_CHECK(ndim >= 1 && ndim <= kMaxDims, kName, ": ", ndim,
              " dimensions; expected 1 to ", kMaxDims);
  TORCH_CHECK(static_cast<int64_t>(tables.size()) == ndim, kName, ": ", tables.size(),
              " tables for ", ndim, " dimensions");
  TORCH_CHECK(static_cast<int64_t>(strides.size()) == ndim, kName, ": ", strides.size(),
              " strides for ", ndim, " dimensions");
  TORCH_CHECK(dtype == at::kFloat || dtype == at::kDouble, kName,
              ": values must be float32 or float64, got ", dtype);
  P.ndim = ndim;

  std::vector<int64_t> order(ndim);
  for (int64_t d = 0; d < ndim; ++d) {
    const at::Tensor& c = coefficients[d];
    TORCH_CHECK(c.dim() == 3, kName, ": coefficients[", d, "] has ", c.dim(),
                " dimensions; expected (period, order, degp1)");
    TORCH_CHECK(c.size(0) >= 1 && c.size(1) >= 1 && c.size(2) >= 1, kName,
                ": coefficients[", d, "] has shape ", c.sizes(), "; every size must be >= 1");
    TORCH_CHECK(c.scalar_type() == dtype, kName, ": coefficients[", d, "] is ",
                c.scalar_type(), "; expected ", dtype, " like the values");
    TORCH_CHECK(c.device() == device, kName, ": coefficients[", d, "] is on ", c.device(),
                "; expected ", device);
    TORCH_CHECK(c.numel() <= std::numeric_limits<int32_t>::max(), kName,
                ": coefficients[", d, "] has more than 2^31 - 1 elements");
    order[d] = c.size(1);
    P.coefs.push_back(c.contiguous());

    const std::optional<at::Tensor> t = tables[d];
    if (t.has_value() && t->defined()) {
      TORCH_CHECK(t->dim() == 2, kName, ": tables[", d, "] has ", t->dim(),
                  " dimensions; expected (table_period, order)");
      TORCH_CHECK(t->size(0) >= 1, kName, ": tables[", d, "] has no rows");
      TORCH_CHECK(t->size(1) == c.size(1), kName, ": tables[", d, "] has width ",
                  t->size(1), "; expected the order ", c.size(1));
      TORCH_CHECK(t->scalar_type() == at::kInt, kName, ": tables[", d, "] is ",
                  t->scalar_type(), "; expected int32");
      TORCH_CHECK(t->device() == device, kName, ": tables[", d, "] is on ", t->device(),
                  "; expected ", device);
      TORCH_CHECK(t->numel() <= std::numeric_limits<int32_t>::max(), kName,
                  ": tables[", d, "] has more than 2^31 - 1 elements");
      P.tables.push_back(t->contiguous());
    } else {
      P.tables.emplace_back();
    }

    TORCH_CHECK(strides[d] >= std::numeric_limits<int32_t>::min() &&
                    strides[d] <= std::numeric_limits<int32_t>::max(),
                kName, ": strides[", d, "] = ", strides[d], " is outside int32");
    P.strides.push_back(strides[d]);

    P.combos *= order[d];
    TORCH_CHECK(P.combos <= std::numeric_limits<int32_t>::max(), kName,
                ": the product of the orders exceeds 2^31 - 1 combinations per sample");
  }

  TORCH_CHECK(interval.dim() == 2 && interval.size(1) == ndim, kName, ": interval has shape ",
              interval.sizes(), "; expected (n, ", ndim, ")");
  TORCH_CHECK(frac.sizes() == interval.sizes(), kName, ": frac has shape ", frac.sizes(),
              "; expected ", interval.sizes(), " like interval");
  TORCH_CHECK(interval.scalar_type() == at::kInt, kName, ": interval is ",
              interval.scalar_type(), "; expected int32");
  TORCH_CHECK(frac.scalar_type() == dtype, kName, ": frac is ", frac.scalar_type(),
              "; expected ", dtype, " like the values");
  TORCH_CHECK(interval.device() == device && frac.device() == device, kName,
              ": interval and frac must be on ", device);
  P.n = interval.size(0);
  P.interval = interval.contiguous();
  P.frac = frac.contiguous();

  // Kernel order: descending basis order, stable.
  P.perm.resize(ndim);
  std::iota(P.perm.begin(), P.perm.end(), 0);
  std::stable_sort(P.perm.begin(), P.perm.end(),
                   [&](int64_t a, int64_t b) { return order[a] > order[b]; });
  int64_t nact = 0;
  for (int64_t d = 0; d < ndim; ++d) nact += order[d] > 1;
  P.nact = std::max<int64_t>(nact, 1);
  for (int64_t k = 1; k < P.nact; ++k) P.outer *= order[P.perm[k]];
  return P;
}

// The bases' extents: one per dimension, each >= 1.
inline void set_extents(Prepared& P, at::IntArrayRef extents) {
  TORCH_CHECK(static_cast<int64_t>(extents.size()) == P.ndim, kName, ": ", extents.size(),
              " extents for ", P.ndim, " dimensions");
  for (int64_t d = 0; d < P.ndim; ++d)
    TORCH_CHECK(extents[d] >= 1, kName, ": extent ", d, " is ", extents[d],
                "; every extent must be >= 1");
  P.extents.assign(extents.begin(), extents.end());
}

// The primal grid's shape: the extents, then the channels; at most 2^31 - 1
// elements.
inline std::vector<int64_t> primal_shape(const Prepared& P, int64_t channels) {
  std::vector<int64_t> shape(P.extents);
  shape.push_back(channels);
  int64_t numel = 1;
  for (int64_t s : shape) numel *= s;
  TORCH_CHECK(numel <= std::numeric_limits<int32_t>::max(), kName, ": the primal has ", numel,
              " elements; at most 2^31 - 1 are supported");
  return shape;
}

// Check a primal against the extents and `channels`.
inline void check_primal_shape(const Prepared& P, at::IntArrayRef shape, int64_t channels,
                               const char* what) {
  const std::vector<int64_t> want = primal_shape(P, channels);
  TORCH_CHECK(shape.equals(want), kName, ": ", what, " has shape ", shape, "; expected ",
              at::IntArrayRef(want), " (the bases' extents, then ", channels, " channels)");
}

inline void check_values(const at::Tensor& t, at::ScalarType dtype, at::Device device,
                         const char* what) {
  TORCH_CHECK(t.scalar_type() == dtype, kName, ": ", what, " is ", t.scalar_type(),
              "; expected ", dtype);
  TORCH_CHECK(t.device() == device, kName, ": ", what, " is on ", t.device(), "; expected ",
              device);
}

inline void check_dual_shape(const Prepared& P, const at::Tensor& dual, const char* what) {
  TORCH_CHECK(dual.dim() == 2 && dual.size(0) == P.n, kName, ": ", what, " has shape ",
              dual.sizes(), "; expected (", P.n, ", channels)");
}

// The Problem record for contiguous src / dst; extents in caller order.
template <typename T>
Problem<T> make_problem(const Prepared& P, const at::Tensor& src, const at::Tensor& dst,
                        int32_t mode) {
  Problem<T> R{};
  R.interval = P.interval.data_ptr<int32_t>();
  R.frac = P.frac.data_ptr<T>();
  R.src = src.data_ptr<T>();
  R.dst = dst.data_ptr<T>();
  R.n = P.n;
  R.ndim = static_cast<int32_t>(P.ndim);
  R.nact = static_cast<int32_t>(P.nact);
  R.channels = static_cast<int32_t>(P.channels);
  R.outer = static_cast<int32_t>(P.outer);
  R.mode = mode;
  // Primal strides in caller order: dim 0 slowest, channels fastest.
  std::vector<int64_t> pstride(P.ndim);
  int64_t s = P.channels;
  for (int64_t d = P.ndim - 1; d >= 0; --d) {
    pstride[d] = s;
    s *= P.extents[d];
  }
  for (int64_t k = 0; k < P.ndim; ++k) {
    const int64_t d = P.perm[k];
    const at::Tensor& c = P.coefs[d];
    Dim<T>& D = R.dim[k];
    D.coefs = c.data_ptr<T>();
    D.table = P.tables[d].defined() ? P.tables[d].data_ptr<int32_t>() : nullptr;
    D.stride = P.strides[d];
    D.period = static_cast<int32_t>(c.size(0));
    D.order = static_cast<int32_t>(c.size(1));
    D.degp1 = static_cast<int32_t>(c.size(2));
    D.table_period = P.tables[d].defined() ? static_cast<int32_t>(P.tables[d].size(0)) : 1;
    D.extent = static_cast<int32_t>(P.extents[d]);
    D.pstride = static_cast<int32_t>(pstride[d]);
    D.col = static_cast<int32_t>(d);
    D.row = D.order * D.degp1;
  }
  return R;
}

}  // namespace torchpoly
