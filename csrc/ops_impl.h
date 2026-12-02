// The four operators, written once over a backend (CPU or CUDA).
//
//   forward(...,  primal)            -> dual    = A primal (masked rows zero)
//   adjoint(...,  dual, extents)     -> primal  = A^T dual
//   forward_(..., primal, dual, acc)    dual   (+)= A primal (masked rows untouched)
//   adjoint_(..., dual, primal, acc)    primal (+)= A^T dual
//
// A Backend provides
//   template <typename T> static void forward(const Problem<T>&);
//   template <typename T> static void adjoint(const Problem<T>&, const Prepared&,
//                                             int64_t primal_numel);
//   struct Guard { explicit Guard(at::Device); };

#pragma once

#include <ATen/ATen.h>
#include <ATen/MemoryOverlap.h>

#include "options.h"
#include "prep.h"

namespace torchpoly {

template <class Backend>
void run_forward(const Prepared& P, const at::Tensor& src, const at::Tensor& dst, int32_t mode) {
  if (P.n == 0 || P.channels == 0) return;
  AT_DISPATCH_FLOATING_TYPES(src.scalar_type(), "torchpoly.forward", [&] {
    Backend::template forward<scalar_t>(make_problem<scalar_t>(P, src, dst, mode));
  });
}

template <class Backend>
void run_adjoint(const Prepared& P, const at::Tensor& src, const at::Tensor& dst) {
  if (P.n == 0 || P.channels == 0) return;
  AT_DISPATCH_FLOATING_TYPES(src.scalar_type(), "torchpoly.adjoint", [&] {
    Backend::template adjoint<scalar_t>(make_problem<scalar_t>(P, src, dst, kAccumulate), P,
                                        dst.numel());
  });
}

inline void set_extents(Prepared& P, at::IntArrayRef shape) {
  P.extents.assign(shape.begin(), shape.begin() + P.ndim);
}

inline void check_no_overlap(const at::Tensor& out, const Prepared& P, const at::Tensor& other,
                             const char* what) {
  TORCH_CHECK(at::has_internal_overlap(out) != at::MemOverlap::Yes, kName, ": ", what,
              " has internal overlap (expanded or self-overlapping strides)");
  at::assert_no_overlap(out, other);
  at::assert_no_overlap(out, P.interval);
  at::assert_no_overlap(out, P.frac);
  for (const at::Tensor& c : P.coefs) at::assert_no_overlap(out, c);
  for (const at::Tensor& t : P.tables)
    if (t.defined()) at::assert_no_overlap(out, t);
}

template <class Backend>
at::Tensor forward_op(at::TensorList coefficients, const OptTensorList& tables,
                      at::IntArrayRef strides, const at::Tensor& interval, const at::Tensor& frac,
                      const at::Tensor& primal) {
  typename Backend::Guard guard(primal.device());
  Prepared P = prepare(coefficients, tables, strides, interval, frac, primal.scalar_type(),
                       primal.device());
  TORCH_CHECK(primal.dim() == P.ndim + 1, kName, ": primal has shape ", primal.sizes(),
              "; expected ", P.ndim, " extents and the channels");
  P.channels = primal.size(-1);
  check_primal_shape(P, primal.sizes(), P.channels, "primal");
  set_extents(P, primal.sizes());
  const at::Tensor src = primal.contiguous();
  at::Tensor dual = at::empty({P.n, P.channels}, primal.options());
  run_forward<Backend>(P, src, dual, kFill);
  return dual;
}

template <class Backend>
at::Tensor adjoint_op(at::TensorList coefficients, const OptTensorList& tables,
                      at::IntArrayRef strides, const at::Tensor& interval, const at::Tensor& frac,
                      const at::Tensor& dual, at::IntArrayRef extents) {
  typename Backend::Guard guard(dual.device());
  Prepared P = prepare(coefficients, tables, strides, interval, frac, dual.scalar_type(),
                       dual.device());
  check_dual_shape(P, dual, "dual");
  P.channels = dual.size(1);
  TORCH_CHECK(static_cast<int64_t>(extents.size()) == P.ndim, kName, ": ", extents.size(),
              " extents for ", P.ndim, " dimensions");
  std::vector<int64_t> shape(extents.begin(), extents.end());
  shape.push_back(P.channels);
  check_primal_shape(P, shape, P.channels, "primal");
  set_extents(P, shape);
  const at::Tensor src = dual.contiguous();
  at::Tensor primal = at::zeros(shape, dual.options());
  run_adjoint<Backend>(P, src, primal);
  return primal;
}

template <class Backend>
void forward_inplace_op(at::TensorList coefficients, const OptTensorList& tables,
                        at::IntArrayRef strides, const at::Tensor& interval,
                        const at::Tensor& frac, const at::Tensor& primal, const at::Tensor& dual,
                        bool accumulate) {
  typename Backend::Guard guard(primal.device());
  Prepared P = prepare(coefficients, tables, strides, interval, frac, primal.scalar_type(),
                       primal.device());
  TORCH_CHECK(primal.dim() == P.ndim + 1, kName, ": primal has shape ", primal.sizes(),
              "; expected ", P.ndim, " extents and the channels");
  P.channels = primal.size(-1);
  check_primal_shape(P, primal.sizes(), P.channels, "primal");
  set_extents(P, primal.sizes());
  check_values(dual, primal.scalar_type(), primal.device(), "dual");
  check_dual_shape(P, dual, "dual");
  TORCH_CHECK(dual.size(1) == P.channels, kName, ": dual has ", dual.size(1),
              " channels; primal has ", P.channels);
  check_no_overlap(dual, P, primal, "dual");
  const at::Tensor src = primal.contiguous();
  at::Tensor out = dual.is_contiguous() ? dual : dual.contiguous();
  run_forward<Backend>(P, src, out, accumulate ? kAccumulate : kOverwrite);
  if (!out.is_same(dual)) dual.copy_(out);
}

template <class Backend>
void adjoint_inplace_op(at::TensorList coefficients, const OptTensorList& tables,
                        at::IntArrayRef strides, const at::Tensor& interval,
                        const at::Tensor& frac, const at::Tensor& dual, const at::Tensor& primal,
                        bool accumulate) {
  typename Backend::Guard guard(dual.device());
  Prepared P = prepare(coefficients, tables, strides, interval, frac, dual.scalar_type(),
                       dual.device());
  check_dual_shape(P, dual, "dual");
  P.channels = dual.size(1);
  check_values(primal, dual.scalar_type(), dual.device(), "primal");
  check_primal_shape(P, primal.sizes(), P.channels, "primal");
  set_extents(P, primal.sizes());
  check_no_overlap(primal, P, dual, "primal");
  const at::Tensor src = dual.contiguous();
  at::Tensor out = primal.is_contiguous() ? primal : primal.contiguous();
  if (!accumulate) out.zero_();
  run_adjoint<Backend>(P, src, out);
  if (!out.is_same(primal)) primal.copy_(out);
}

}  // namespace torchpoly
