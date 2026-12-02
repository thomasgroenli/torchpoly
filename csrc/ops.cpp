// Operator schemas and the CPU implementations.

#include <Python.h>
#include <torch/library.h>

#include <stdexcept>

#include "cpu.h"
#include "ops_impl.h"
#include "options.h"
#include "order.h"

namespace torchpoly {

Options& options() {
  static Options o;
  return o;
}

int64_t set_option(const std::string& name, int64_t value) {
  Options& o = options();
  std::atomic<int64_t>* slot = nullptr;
  if (name == "block_forward") slot = &o.block_forward;
  else if (name == "block_adjoint") slot = &o.block_adjoint;
  else if (name == "channels") slot = &o.channels;
  else if (name == "tile") slot = &o.tile;
  else if (name == "adj_tile") slot = &o.adj_tile;
  else if (name == "dim0_cache") slot = &o.dim0_cache;
  else if (name == "stage") slot = &o.stage;
  else if (name == "vec") slot = &o.vec;
  else if (name == "min_blocks") slot = &o.min_blocks;
  else if (name == "residency") slot = &o.residency;
  else if (name == "scatter") slot = &o.scatter;
  else if (name == "cpu_adjoint") slot = &o.cpu_adjoint;
  TORCH_CHECK(slot != nullptr, kName, ": unknown option '", name, "'");
  return slot->exchange(value);
}

namespace {

struct CpuBackend {
  struct Guard {
    explicit Guard(at::Device) {}
  };
  template <typename T>
  static void forward(const Problem<T>& P) {
    cpu_forward<T>(P);
  }
  template <typename T>
  static void adjoint(const Problem<T>& P, const Prepared&, int64_t primal_numel) {
    cpu_adjoint<T>(P, primal_numel);
  }
};

}  // namespace

TORCH_LIBRARY(torchpoly, m) {
  m.def(
      "forward(Tensor[] coefficients, Tensor?[] tables, int[] strides, Tensor interval, "
      "Tensor frac, Tensor primal) -> Tensor");
  m.def(
      "adjoint(Tensor[] coefficients, Tensor?[] tables, int[] strides, Tensor interval, "
      "Tensor frac, Tensor dual, int[] extents) -> Tensor");
  m.def(
      "forward_(Tensor[] coefficients, Tensor?[] tables, int[] strides, Tensor interval, "
      "Tensor frac, Tensor primal, Tensor(a!) dual, bool accumulate=True) -> ()");
  m.def(
      "adjoint_(Tensor[] coefficients, Tensor?[] tables, int[] strides, Tensor interval, "
      "Tensor frac, Tensor dual, Tensor(a!) primal, bool accumulate=True) -> ()");
  m.def("_set_option(str name, int value) -> int", [](std::string name, int64_t value) {
    return set_option(name, value);
  });
  // The adjoint's order statistics (order.h), for tests: [pairs, changes,
  // WS(windows[0]), ...], the working sets averaged over `starts` windows.
  m.def(
      "_order_stats(Tensor[] coefficients, Tensor?[] tables, int[] strides, Tensor interval, "
      "Tensor frac, int[] extents, int[] windows, int starts) -> float[]",
      [](at::TensorList coefficients, const OptTensorList& tables, at::IntArrayRef strides,
         const at::Tensor& interval, const at::Tensor& frac, at::IntArrayRef extents,
         at::IntArrayRef windows, int64_t starts) {
        Prepared P = prepare(coefficients, tables, strides, interval, frac, frac.scalar_type(),
                             frac.device());
        P.extents.assign(extents.begin(), extents.end());
        TORCH_CHECK(static_cast<int64_t>(P.extents.size()) == P.ndim, kName, ": extents");
        TORCH_CHECK(order_keys(P) <= kMaxOrderKeys, kName, ": too many cell keys");
        const ChangeCounts ch = change_counts(P);
        std::vector<double> out = {static_cast<double>(ch.pairs), static_cast<double>(ch.changes)};
        if (!windows.empty()) {
          const std::vector<double> ws = working_set(
              P, std::vector<int64_t>(windows.begin(), windows.end()), static_cast<int>(starts));
          out.insert(out.end(), ws.begin(), ws.end());
        }
        return out;
      });
}

TORCH_LIBRARY_IMPL(torchpoly, CPU, m) {
  m.impl("forward", &forward_op<CpuBackend>);
  m.impl("adjoint", &adjoint_op<CpuBackend>);
  m.impl("forward_", &forward_inplace_op<CpuBackend>);
  m.impl("adjoint_", &adjoint_inplace_op<CpuBackend>);
}

}  // namespace torchpoly

// An importable module (torchpoly._C); the operators register on load.
extern "C" PyObject* PyInit__C(void) {
  static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_C", nullptr, -1, nullptr};
  return PyModule_Create(&module);
}
