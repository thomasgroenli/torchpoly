// Autograd kernels.
//
// forward and adjoint are linear in primal and dual, and each is the other's
// transpose: <A p, d> = <p, A^T d>. In reverse mode each one's derivative is
// the other (forward's vector-Jacobian product is the adjoint of the
// cotangent, and vice versa); in forward mode each is its own (forward's
// Jacobian-vector product is forward of the tangent).
//
// The kernels are written the way torch's generated ones are: a backward
// Node attached to the output, and the output's tangent set from the
// input's. So reverse mode, forward mode and the torch.func transforms all
// see them as they see a built-in operator. (A Python autograd.Function, as
// torch.library.register_autograd builds, misses forward-mode tangents and
// is rejected by the torch.func transforms; a C++ torch::autograd::Function
// has no forward mode and is rejected by them too.) The derivatives call the
// operators through the dispatcher, so they are differentiable in turn.
//
// Derivatives in the coefficients or the positions are not implemented: a
// call that would need one raises rather than returning a zero derivative.
// The in-place operators have no derivative: a call that would need one (an
// input or the written tensor that requires grad, under grad mode, or that
// carries a forward-mode tangent) raises. They bump the written tensor's
// version counter, so autograd notices when they overwrite a tensor it saved.

#include <ATen/core/dispatch/Dispatcher.h>
#include <torch/csrc/autograd/function.h>
#include <torch/csrc/autograd/functions/utils.h>
#include <torch/library.h>

#include <string>
#include <utility>
#include <vector>

#include "prep.h"

namespace torchpoly {
namespace {

using torch::autograd::variable_list;

// The arguments that stay fixed under differentiation.
struct Fixed {
  std::vector<at::Tensor> coefficients;
  OptTensorList tables;
  std::vector<int64_t> strides;
  std::vector<int64_t> extents;  // of the primal grid
  at::Tensor interval, frac;
};

at::Tensor call_forward(const Fixed& f, const at::Tensor& primal) {
  static const auto op =
      c10::Dispatcher::singleton()
          .findSchemaOrThrow("torchpoly::forward", "")
          .typed<at::Tensor(at::TensorList, const OptTensorList&, at::IntArrayRef,
                            at::IntArrayRef, const at::Tensor&, const at::Tensor&,
                            const at::Tensor&)>();
  return op.call(f.coefficients, f.tables, f.strides, f.extents, f.interval, f.frac, primal);
}

at::Tensor call_adjoint(const Fixed& f, const at::Tensor& dual) {
  static const auto op =
      c10::Dispatcher::singleton()
          .findSchemaOrThrow("torchpoly::adjoint", "")
          .typed<at::Tensor(at::TensorList, const OptTensorList&, at::IntArrayRef,
                            at::IntArrayRef, const at::Tensor&, const at::Tensor&,
                            const at::Tensor&)>();
  return op.call(f.coefficients, f.tables, f.strides, f.extents, f.interval, f.frac, dual);
}

// The backward of forward (kForward) or of adjoint: the other operator.
template <bool kForward>
struct Transpose : public torch::autograd::Node {
  Fixed fixed;

  std::string name() const override {
    return kForward ? "TorchpolyForwardBackward" : "TorchpolyAdjointBackward";
  }

  variable_list apply(variable_list&& grads) override {
    const at::Tensor& grad = grads[0];
    if (!grad.defined() || !should_compute_output(0)) return {at::Tensor()};
    return {kForward ? call_adjoint(fixed, grad) : call_forward(fixed, grad)};
  }
};

void check_fixed(at::TensorList coefficients, const at::Tensor& frac) {
  const bool grad_mode = at::GradMode::is_enabled();
  bool grad = grad_mode && frac.requires_grad();
  bool tangent = torch::autograd::isFwGradDefined(frac);
  for (const at::Tensor& c : coefficients) {
    grad = grad || (grad_mode && c.requires_grad());
    tangent = tangent || torch::autograd::isFwGradDefined(c);
  }
  TORCH_CHECK(!grad, kName,
              ": gradients with respect to the coefficients or frac are not implemented; "
              "detach them if they are constants");
  TORCH_CHECK(!tangent, kName,
              ": forward-mode derivatives with respect to the coefficients or frac are not "
              "implemented; pass them without a tangent if they are constants");
}

// out = op(operand) has been computed below autograd: attach the backward
// node and the tangent, if the operand needs them.
template <bool kForward>
void differentiate(const at::Tensor& out, const at::Tensor& operand, Fixed&& fixed) {
  at::Tensor out_tangent;
  const at::Tensor& tangent = operand._fw_grad(/*level=*/0);
  if (tangent.defined()) {
    out_tangent = kForward ? call_forward(fixed, tangent) : call_adjoint(fixed, tangent);
  }
  if (torch::autograd::compute_requires_grad(operand)) {
    auto node = c10::make_intrusive<Transpose<kForward>>();
    node->set_next_edges(torch::autograd::collect_next_edges(operand));
    node->fixed = std::move(fixed);
    torch::autograd::set_history(out, node);
  }
  if (out_tangent.defined()) out._set_fw_grad(out_tangent, /*level=*/0, /*is_inplace_op=*/false);
}

bool needs_derivative(const at::Tensor& operand) {
  return torch::autograd::compute_requires_grad(operand) ||
         torch::autograd::isFwGradDefined(operand);
}

at::Tensor forward_autograd(at::TensorList coefficients, const OptTensorList& tables,
                            at::IntArrayRef strides, at::IntArrayRef extents,
                            const at::Tensor& interval, const at::Tensor& frac,
                            const at::Tensor& primal) {
  check_fixed(coefficients, frac);
  Fixed fixed{coefficients.vec(), tables, strides.vec(), extents.vec(), interval, frac};
  at::Tensor out;
  {
    at::AutoDispatchBelowADInplaceOrView guard;
    out = call_forward(fixed, primal);
  }
  if (needs_derivative(primal)) differentiate<true>(out, primal, std::move(fixed));
  return out;
}

at::Tensor adjoint_autograd(at::TensorList coefficients, const OptTensorList& tables,
                            at::IntArrayRef strides, at::IntArrayRef extents,
                            const at::Tensor& interval, const at::Tensor& frac,
                            const at::Tensor& dual) {
  check_fixed(coefficients, frac);
  Fixed fixed{coefficients.vec(), tables, strides.vec(), extents.vec(), interval, frac};
  at::Tensor out;
  {
    at::AutoDispatchBelowADInplaceOrView guard;
    out = call_adjoint(fixed, dual);
  }
  if (needs_derivative(dual)) differentiate<false>(out, dual, std::move(fixed));
  return out;
}

using InplaceSig = void(at::TensorList, const OptTensorList&, at::IntArrayRef, at::IntArrayRef,
                        const at::Tensor&, const at::Tensor&, const at::Tensor&,
                        const at::Tensor&, bool);

// forward_ (kForward) or adjoint_: (..., operand, out, accumulate) writes out.
template <bool kForward>
const c10::TypedOperatorHandle<InplaceSig>& inplace_op() {
  static const auto op =
      c10::Dispatcher::singleton()
          .findSchemaOrThrow(kForward ? "torchpoly::forward_" : "torchpoly::adjoint_", "")
          .typed<InplaceSig>();
  return op;
}

template <bool kForward>
void inplace_autograd(c10::DispatchKeySet ks, at::TensorList coefficients,
                      const OptTensorList& tables, at::IntArrayRef strides,
                      at::IntArrayRef extents, const at::Tensor& interval, const at::Tensor& frac,
                      const at::Tensor& operand, const at::Tensor& out, bool accumulate) {
  const char* name = kForward ? "forward_" : "adjoint_";
  const bool grad_mode = at::GradMode::is_enabled();
  bool grad = false, tangent = false;
  auto visit = [&](const at::Tensor& t) {
    grad = grad || (grad_mode && t.requires_grad());
    tangent = tangent || torch::autograd::isFwGradDefined(t);
  };
  for (const at::Tensor& c : coefficients) visit(c);
  visit(frac);
  visit(operand);
  visit(out);
  TORCH_CHECK(!grad, kName, ": ", name,
              " is not differentiable, and an input or the tensor it writes requires grad; "
              "use forward / adjoint for derivatives, or call it under torch.no_grad() or on "
              "detached tensors");
  TORCH_CHECK(!tangent, kName, ": ", name,
              " is not differentiable, and an input or the tensor it writes carries a "
              "forward-mode tangent; use forward / adjoint for derivatives");
  at::AutoDispatchBelowAutograd guard;
  inplace_op<kForward>().redispatch(ks & c10::after_autograd_keyset, coefficients, tables,
                                    strides, extents, interval, frac, operand, out, accumulate);
}

template <bool kForward>
void inplace_view(c10::DispatchKeySet ks, at::TensorList coefficients,
                  const OptTensorList& tables, at::IntArrayRef strides, at::IntArrayRef extents,
                  const at::Tensor& interval, const at::Tensor& frac, const at::Tensor& operand,
                  const at::Tensor& out, bool accumulate) {
  {
    at::AutoDispatchBelowADInplaceOrView guard;
    inplace_op<kForward>().redispatch(ks & c10::after_ADInplaceOrView_keyset, coefficients,
                                      tables, strides, extents, interval, frac, operand, out,
                                      accumulate);
  }
  torch::autograd::impl::bump_version(out);
}

}  // namespace

TORCH_LIBRARY_IMPL(torchpoly, Autograd, m) {
  m.impl("forward", &forward_autograd);
  m.impl("adjoint", &adjoint_autograd);
  m.impl("forward_", &inplace_autograd<true>);
  m.impl("adjoint_", &inplace_autograd<false>);
}

TORCH_LIBRARY_IMPL(torchpoly, ADInplaceOrView, m) {
  m.impl("forward_", &inplace_view<true>);
  m.impl("adjoint_", &inplace_view<false>);
}

}  // namespace torchpoly
