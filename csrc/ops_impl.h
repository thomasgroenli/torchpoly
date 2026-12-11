// The four operators, written once over a backend (CPU or CUDA).
//
//   forward(...,  primal)            -> dual    = A primal
//   adjoint(...,  dual)              -> primal  = A^T dual
//   forward_(..., primal, dual, acc)    dual   += A primal
//   adjoint_(..., dual, primal, acc)    primal += A^T dual
//
// Without acc the in-place ops clear their output first. The forward, a
// gather, clears each row as it computes it (a row is one sample's) and
// reads the dual only to accumulate; the adjoint, a scatter, clears the grid
// beforehand (samples share cells). A masked sample's row of A is zero.
//
// Shapes: interval and frac (*samples, ndim), primal (*extents, *channels),
// dual (*samples, *channels), the samples' and the channels' shapes each any
// number of dims (prep.h). The operand sets the channels' shape; the written
// tensor must have the shape it implies. Each takes the bases' extents: a
// primal it is given must start with them, and adjoint allocates one of them.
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
void run_forward(const Prepared& P, const at::Tensor& src, const at::Tensor& dst,
                 bool accumulate) {
  if (P.n == 0 || P.channels == 0) return;
  AT_DISPATCH_FLOATING_TYPES(src.scalar_type(), "torchpoly.forward", [&] {
    Backend::template forward<scalar_t>(make_problem<scalar_t>(P, src, dst, accumulate));
  });
}

template <class Backend>
void run_adjoint(const Prepared& P, const at::Tensor& src, const at::Tensor& dst) {
  if (P.n == 0 || P.channels == 0) return;
  AT_DISPATCH_FLOATING_TYPES(src.scalar_type(), "torchpoly.adjoint", [&] {
    Backend::template adjoint<scalar_t>(make_problem<scalar_t>(P, src, dst, true), P,
                                        dst.numel());
  });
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
                      at::IntArrayRef strides, at::IntArrayRef extents, const at::Tensor& interval,
                      const at::Tensor& frac, const at::Tensor& primal) {
  typename Backend::Guard guard(primal.device());
  Prepared P = prepare(coefficients, tables, strides, interval, frac, primal.scalar_type(),
                       primal.device());
  set_extents(P, extents);
  channels_from_primal(P, primal, "primal");
  const at::Tensor src = primal.contiguous();
  at::Tensor dual = at::empty(dual_shape(P), primal.options());
  run_forward<Backend>(P, src, dual, false);
  return dual;
}

template <class Backend>
at::Tensor adjoint_op(at::TensorList coefficients, const OptTensorList& tables,
                      at::IntArrayRef strides, at::IntArrayRef extents, const at::Tensor& interval,
                      const at::Tensor& frac, const at::Tensor& dual) {
  typename Backend::Guard guard(dual.device());
  Prepared P = prepare(coefficients, tables, strides, interval, frac, dual.scalar_type(),
                       dual.device());
  set_extents(P, extents);
  channels_from_dual(P, dual, "dual");
  const at::Tensor src = dual.contiguous();
  at::Tensor primal = at::zeros(primal_shape(P), dual.options());
  run_adjoint<Backend>(P, src, primal);
  return primal;
}

template <class Backend>
void forward_inplace_op(at::TensorList coefficients, const OptTensorList& tables,
                        at::IntArrayRef strides, at::IntArrayRef extents,
                        const at::Tensor& interval, const at::Tensor& frac,
                        const at::Tensor& primal, const at::Tensor& dual, bool accumulate) {
  typename Backend::Guard guard(primal.device());
  Prepared P = prepare(coefficients, tables, strides, interval, frac, primal.scalar_type(),
                       primal.device());
  set_extents(P, extents);
  channels_from_primal(P, primal, "primal");
  check_values(dual, primal.scalar_type(), primal.device(), "dual");
  check_out_shape(P, dual, dual_shape(P), "dual", "the samples' shape");
  check_no_overlap(dual, P, primal, "dual");
  const at::Tensor src = primal.contiguous();
  // A non-contiguous dual is written through a contiguous copy, which needs
  // its values only to accumulate.
  at::Tensor out = dual.is_contiguous() ? dual
                   : accumulate         ? dual.contiguous()
                                        : at::empty(dual.sizes(), dual.options());
  run_forward<Backend>(P, src, out, accumulate);
  if (!out.is_same(dual)) dual.copy_(out);
}

template <class Backend>
void adjoint_inplace_op(at::TensorList coefficients, const OptTensorList& tables,
                        at::IntArrayRef strides, at::IntArrayRef extents,
                        const at::Tensor& interval, const at::Tensor& frac,
                        const at::Tensor& dual, const at::Tensor& primal, bool accumulate) {
  typename Backend::Guard guard(dual.device());
  Prepared P = prepare(coefficients, tables, strides, interval, frac, dual.scalar_type(),
                       dual.device());
  set_extents(P, extents);
  channels_from_dual(P, dual, "dual");
  check_values(primal, dual.scalar_type(), dual.device(), "primal");
  check_out_shape(P, primal, primal_shape(P), "primal", "the bases' extents");
  check_no_overlap(primal, P, dual, "primal");
  const at::Tensor src = dual.contiguous();
  at::Tensor out = primal.is_contiguous() ? primal
                   : accumulate           ? primal.contiguous()
                                          : at::empty(primal.sizes(), primal.options());
  if (!accumulate) out.zero_();
  run_adjoint<Backend>(P, src, out);
  if (!out.is_same(primal)) primal.copy_(out);
}

}  // namespace torchpoly
