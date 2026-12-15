# CLAUDE.md

torchpoly: tensor-product piecewise-polynomial operators for PyTorch. It provides
the forward `dual = A(x) primal` and the adjoint `primal = A(x)ᵀ dual` as
custom ops (`torch.ops.torchpoly.*`), with CPU kernels and CUDA kernels that
NVRTC compiles at run time. [README.md](README.md) is the user-facing spec. It
covers the operator's definition, shapes, masking, accumulation, bases and
knot vectors, autograd coverage, limits, the launch heuristics and the
examples. Read it before changing behaviour, and keep it in step with the
code.

## Build and test

```sh
pip install --no-build-isolation -e .     # torch >= 2.13, C++20 compiler; no nvcc needed
python setup.py build_ext --inplace       # rebuild the extension only
TORCHPOLY_CPU_ONLY=1 pip install --no-build-isolation -e .   # skip CUDA

python -m unittest discover tests                              # all tests
python -m unittest tests.test_ops.Autograd.test_vmap           # one test
TORCHPOLY_TEST_DEVICE=cuda:1 python -m unittest discover tests # pick the GPU
python bench/bench.py --device cuda:0 --ndim 1 2 3 4 --channels 1 4 16
```

- Run the tests from the repo root, because they import `tests.common`.
- **The build supports Linux (GCC or Clang) and Windows (MSVC).**
  [setup.py](setup.py) has a branch for each. Keep both working:
  - Export the module init with `PyMODINIT_FUNC`.
  - Don't include `ATen/cuda/CUDAContext.h`. It pulls in cuBLAS and
    cuSPARSE headers that torch's Windows wheels don't ship; use the
    `c10/cuda/*` headers instead.
  - MSVC caps a string literal at about 16 KB, and adjacent literals at
    64 KB in total. `embed_sources` splits the kernel sources into chunks,
    and fails the build if a file reaches 64 KB.
- **CUDA headers must have torch's CUDA major version.** `cuda_root()` skips
  toolkits of another version. On Windows the DLLs come from `torch/lib`,
  so there is no rpath, but the headers and import libraries don't. Take
  them from a matching toolkit or from conda-forge's `cuda-cudart-dev`,
  `cuda-nvrtc-dev` and `cuda-crt-dev_win-64`, which `setup.py` finds in
  `sys.prefix/Library`.
- On Windows, `CUDA_VISIBLE_DEVICES=` (empty) is dropped; use `-1` to test
  the CPU alone. The `torch.compile` tests need `cl` on PATH (run
  `vcvars64.bat` first) and, on CUDA, `triton-windows`.
- The first test run compiles a few hundred CUDA specializations, which
  takes minutes. Later runs read the disk cache: `$XDG_CACHE_HOME/torchpoly`,
  or `~/.cache/torchpoly`, or `%LOCALAPPDATA%\torchpoly\cache` on Windows
  without `HOME`.
- Why torch >= 2.13: [csrc/autograd.cpp](csrc/autograd.cpp) holds nodes by
  `c10::intrusive_ptr`, and [csrc/cpu.cpp](csrc/cpu.cpp) uses
  `std::atomic_ref` (C++20).

## Architecture

How a call flows, from the top down:

1. **Python API.** [torchpoly/_ops.py](torchpoly/_ops.py) defines `Basis`, a
   frozen dataclass that validates periods, extent and stride against the knot
   vector. `_unpack` turns a list of bases into the schema's
   `(coefficients, tables, strides, extents)` lists. This file also holds the
   **fake kernels** (for `torch.compile` and meta tensors) and the **vmap
   rules**. A batched primal or dual becomes a trailing channel dimension;
   anything else batched loops over the batch.
2. **Schemas and CPU registration** are in [csrc/ops.cpp](csrc/ops.cpp). Its
   `TORCH_LIBRARY` block also defines the private ops `_set_option` and
   `_order_stats`, which the tests use.
3. **Validation** is in [csrc/prep.h](csrc/prep.h). `prepare()` checks every
   argument and makes it contiguous, then builds `Prepared`. It sorts the
   dimensions into **kernel order**: descending basis order, stable, so the
   order-1 dimensions come last and fold into one factor. Kernel dimension
   `k` is the caller's dimension `perm[k]`, and `Dim::col` maps back to the
   column of `interval`/`frac`. Shapes are `covariant` (the samples) and
   `contravariant` (the channels). The kernels see them flattened to
   `(n, channels)`.
4. **Operator bodies** are in [csrc/ops_impl.h](csrc/ops_impl.h). The four ops
   are written once, as templates over a `Backend` (CPU or CUDA). The
   in-place ops write a non-contiguous output through a contiguous copy.
5. **Shared math** is in [csrc/torchpoly.h](csrc/torchpoly.h): the `Problem<T>`
   and `Dim<T>` records, `pmod`/`wrap`, `horner` and `factor`. It is compiled
   twice: by the host compiler and by **NVRTC (C++17, no system headers)**.
   Keep it free of std includes and of host-only code outside the
   `__CUDACC_RTC__`/`__CUDACC__` guards.
6. **CPU kernels** are in [csrc/cpu.cpp](csrc/cpu.cpp) and run under
   `at::parallel_for`. The adjoint has three modes: serial, per-thread grids,
   and `atomic_ref` adds.
7. **CUDA** lives in [csrc/cuda/](csrc/cuda/):
   - [ops_cuda.cpp](csrc/cuda/ops_cuda.cpp) picks the launch `Config`. Its
     header comment documents every default. It generates a small source
     that instantiates the kernel for one specialization.
   - [jit.cpp](csrc/cuda/jit.cpp) compiles that source with NVRTC and caches
     the image in memory and on disk. The cache key includes the
     architecture, the NVRTC version and hashes of the embedded sources, so
     a stale disk cache is never an issue.
   - [kernels.cuh](csrc/cuda/kernels.cuh) holds the kernels: an odometer over
     slot combinations, and the adjoint's grouped warp scatter.
   - `setup.py` embeds `torchpoly.h` and `kernels.cuh` as raw strings in
     `build/generated/torchpoly_jit_sources.h`, split into chunks for MSVC.
     **Rebuild the extension after editing either file.** Neither may
     contain `)TPSRC"`.
8. **Sample-order measurement** is in [csrc/order.h](csrc/order.h) and
   [order.cpp](csrc/order.cpp). It measures the change rate and working set
   that steer the CUDA adjoint's launch. Results are cached per tensor
   identity, data pointer and version. The measurement only affects speed,
   never correctness.
9. **Autograd** is in [csrc/autograd.cpp](csrc/autograd.cpp), registered for
   the `Autograd` and `ADInplaceOrView` keys. Each op's derivative is the
   other op, called through the dispatcher so it can be differentiated again.
   It is written in C++ **on purpose**, as a hand-written `Node` plus tangent
   propagation. A Python `register_autograd` or a C++
   `torch::autograd::Function` would lose forward mode or the `torch.func`
   transforms; the header comment explains why.
10. **Knots** are in [torchpoly/knots.py](torchpoly/knots.py). `KnotVector`
    is always periodic and uses padding and ±∞ ghost knots for boundaries
    (gsvk's convention). The scalar `encode` is the float64 oracle for the
    tensor `encode_tensor`.
11. **Reference** is [torchpoly/reference.py](torchpoly/reference.py), a
    float64 NumPy oracle written straight from the definition. Tests compare
    every kernel against it.

## Invariants to keep

- **A derivative that isn't implemented raises; it never returns zero.** This
  covers gradients and tangents in coefficients or `frac`, and any derivative
  through the in-place ops. Keep it that way.
- **The backward node keeps the fixed tensors (coefficients, tables,
  `interval`, `frac`) as `SavedVariable`s**, so an in-place write before
  `backward()` raises instead of giving a silently wrong gradient.
- **A NaN fraction in any dimension masks the sample.** Its row of `A` is
  zero, and the adjoint must never read its dual row. A fraction of ±inf is
  not a mask.
- **All index arithmetic is exact.** Any int32 interval index must wrap
  correctly (`wrap`/`wrap64`). The limits are int32: the primal has fewer
  than 2³¹ elements, the slot combinations number fewer than 2³¹,
  `|stride|` is below 2³¹, and there are at most 32 dims (`kMaxDims`, which
  matches `torchpoly.MAX_DIMS`).
- **Every floating tensor in a call shares one dtype**, float32 or float64.
  `interval` and tables are int32.

## Checklist for common changes

- **A new launch option:** add a field to `Options` in
  [csrc/options.h](csrc/options.h), a name in `set_option` in
  [csrc/ops.cpp](csrc/ops.cpp), and an entry in the `set_option` docstring in
  [torchpoly/_ops.py](torchpoly/_ops.py) and in the README's option list. (The
  docstring currently leaves out `residency`.)
- **A new op or a schema change:** touch the `TORCH_LIBRARY` def, the CPU impl
  (ops.cpp), the CUDA impl (ops_cuda.cpp), the autograd and ADInplaceOrView
  impls, the fake kernel and vmap rule in `_ops.py`, the public wrapper,
  `__all__`, `reference.py`, and the README tables.
- **Tests:** [tests/test_ops.py](tests/test_ops.py) checks every op against
  the oracle on every device in `devices()`. The tolerance is relative to the
  sum of the terms' magnitudes (`err`/`tol`). Random problems come from
  `tests/common.random_problem`. Use the `options(...)` context manager to
  force kernel variants. Autograd is covered by `gradcheck`, forward AD,
  `torch.func`, `opcheck`, `torch.compile` and CUDA graphs. New code paths
  need oracle comparisons in both dtypes.

## Examples

[examples/](examples/) holds standalone research scripts: physics-constrained
fits by Gauss–Newton and CG, whose matrix products are torchpoly calls. Each
takes `--device`, `--dtype` and `--out`.
[examples/spacetime.py](examples/spacetime.py) holds space-time B-spline row
helpers shared by the 1D examples. `doppler_invivo.py` imports `doppler2d` as
`d2` and needs external HDF5 data (`--h5`, `--scene`). The examples are not
covered by tests.

## Style

- Terms: *primal* is the coefficient grid `(*extents, *channels)`. *Dual*
  is the values at the samples `(*samples, *channels)`. The samples' shape is
  *covariant* and the channels' shape is *contravariant*. A *slot* is one
  basis function on an interval. *period*, *table_period*, *stride* and
  *extent* are as in the README.
- Comments and docstrings are precise prose: they state what is computed, the
  shapes, and why. Header comments document heuristics and their thresholds.
  Update them when behaviour changes.
- Error messages start with `torchpoly: ` (the `kName` constant in C++) or
  with the Python class or function name (`Basis: `, `encode: `). They state
  the shape or value received and the one expected.
- Python 3.10+, `from __future__ import annotations`, lines around 100
  columns. C++20 on the host, two-space indent, and `TORCH_CHECK` for
  validation.
- Commits: a short summary as the subject line. The body is prose that
  explains why and what changed in behaviour, wrapped near 72 columns.
