# torchpoly

Tensor-product piecewise-polynomial operators for PyTorch: the forward
`dual = A(x) primal` and the adjoint `primal = A(x)ᵀ dual`, registered as
custom operators (`torch.ops.torchpoly.*`) with CPU and CUDA kernels. They
are differentiable in reverse and forward mode (in reverse mode each is the
other's derivative, in forward mode each is its own), traceable by
`torch.compile`, and capturable in CUDA graphs.

```sh
pip install --no-build-isolation -e .     # needs torch >= 2.13 and a C++20 compiler
```

The CUDA kernels are compiled at run time with NVRTC, which ships with
torch's CUDA wheels; the build needs no CUDA compiler, only the CUDA
runtime and NVRTC headers of torch's CUDA major version: a CUDA toolkit
(`$CUDA_HOME`), or torch's NVIDIA pip wheels plus `nvidia-cuda-crt` (the
runtime headers' `crt/` part), e.g. `pip install "nvidia-cuda-crt==13.2.*"`
for torch built with CUDA 13.2. A toolkit of another major version is
skipped.

**Windows.** The build uses MSVC (Visual Studio 2022 Build Tools). torch's
Windows wheels carry the CUDA runtime and NVRTC DLLs but not their headers
or import libraries: take them from a matching CUDA toolkit
(`$CUDA_HOME` or `$CUDA_PATH`), or in a conda environment from
conda-forge, which the build finds in the environment's `Library/`:

```sh
micromamba install -c conda-forge cuda-cudart-dev=13.2 cuda-nvrtc-dev=13.2 cuda-crt-dev_win-64=13.2
```

## Usage

```python
import torch, torchpoly

# One basis per dimension: a knot vector and (period, order, degp1)
# polynomial coefficients; here periodic, n = 64 intervals and coefficients.
kv = torchpoly.KnotVector(torch.linspace(0, 1, 65))
cubic = torchpoly.Basis(coefficients, kv)             # stride 1, identity table
interval, frac = torchpoly.encode([cubic] * 3, x.double())   # x: (*samples, 3) positions
frac = frac.float()

dual = torchpoly.forward([cubic] * 3, interval, frac, primal)        # (*samples, *channels)
grid = torchpoly.adjoint([cubic] * 3, interval, frac, dual)          # (64, 64, 64, *channels)

# In place, adding into the output (accumulate=False clears it first):
torchpoly.forward_([cubic] * 3, interval, frac, primal, dual)        # dual   += A primal
torchpoly.adjoint_([cubic] * 3, interval, frac, dual, grid)          # primal += Aᵀ dual
```

Shapes, the samples' (covariant) and the channels' (contravariant) each
any number of dimensions, none included:

| | |
|---|---|
| `interval`, `frac` | `(*samples, ndim)` |
| `primal` | `(*extents, *channels)`: the bases' extents, dimension 0 slowest |
| `dual` | `(*samples, *channels)` |

Every channel is transformed alike, so fields and scenarios, say `(F, S)`,
go in as they are, without folding them into one dimension. The in-place
operators write the tensor they are given, contiguous or not (a
non-contiguous one through a copy), so pass the tensor itself: a `reshape`
of it may be a copy, and what is written to it is then lost. Every floating
tensor of a call (coefficients, `frac`, primal, dual) shares one dtype,
float32 or float64; `interval` is int32.

## The operator

Sample `s` has, per dimension `d`, an interval index `ix` and a fraction `f`
across it. Dimension `d` has a basis of `order` slots, each a polynomial of
degree `degp1 - 1` in `f`, and an addressing rule:

| | |
|---|---|
| coefficient row | `r = ix mod period` |
| factor of slot `j` | `w_j = Σ_k coefficients[r, j, k] · f^k` |
| table row | `t = ix mod table_period` (no table: the identity, `table[t, j] = j`) |
| cell of slot `j` | `(ix · stride + table[t, j]) mod extent` |

Row `s` of `A` has, for every combination of slots (one per dimension), the
product of the slots' factors at the combination's cell. All index
arithmetic is exact (no int32 overflow), and `mod` is non-negative, so any
int32 interval index works and wraps periodically into each period. A
cubic B-spline on uniform knots, for example, is one coefficient row
(`period 1`) of four cubic pieces with the identity table: slot `j` of
interval `ix` weights cell `ix + j`.

`period` and `stride` are independent: `period` (the coefficients' first
dimension) is how often the polynomials repeat along the intervals, and
`stride` is how many cells each interval moves forward. A quadratic Lagrange
element (shared vertices plus a midpoint) has period 1, order 3 and stride
2: interval `ix` weights cells `2ix`, `2ix + 1` and `2ix + 2`, and its
extent is `2n`.

**Masking.** A sample with a NaN fraction in any dimension is masked: its row
of `A` is zero. The forward gives it zeros (adds zero to its row), and the
adjoint never reads its row of the dual, so a NaN there does not spread. A
fraction of ±inf is not a mask (the polynomials are evaluated there).

**Accumulation.** `forward_` and `adjoint_` add into their output:
`dual += A primal` and `primal += Aᵀ dual`. With `accumulate=False` the
output is cleared first, so it ends as `forward` and `adjoint` give it. The
forward clears each row as it computes it, at no cost (a row is one
sample's); the adjoint clears the grid before scattering (samples share
cells).

## Bases and knot vectors

`torchpoly.Basis(coefficients, knots, stride=1, table=None, extent=None)`
is one dimension: a knot vector, the pieces and their addressing. The
convention is gsvk's (`Space1D`, `KnotVector`).

- **`knots`** is a `torchpoly.KnotVector` (or its positions), with `n`
  intervals. `torchpoly.encode(bases, x)` locates world positions `x`,
  `(samples, ndim)`, in each dimension's knot vector and gives `(interval,
  frac)`, the intervals in `[0, n)`. Its oracle is `KnotVector.encode`.
- **`extent`** is the number of coefficients along the dimension, the
  primal's extent. The default is `n · |stride|` (`n` at stride 1); a stride
  of 0 needs it given.
- **Checked:** `period` and `table_period` divide `n`, and `extent`
  divides `n · stride`. The pieces and the table then tile the knot vector,
  and an address past `extent` at the seam continues the pattern from the
  start: intervals `I` and `I + n` are the same interval, so the operators
  take any interval index.

A knot vector is always periodic, with period `knots[-1] − knots[0]`.
Positions outside it wrap, and its last knot is its first. Boundaries are
knots, never a mode of `encode`:

- **Padding** (`left_pad(k)`, `right_pad(k)`) repeats an end knot: zero-width
  intervals that shape clamped B-splines and that no position lands in.
- **Ghost knots** (`left_pad_inf(k)`, `right_pad_inf(k)`) add ±∞ knots, and
  the seam lies inside the unbounded interval. Positions past the finite
  knots land there at fraction 0 (±∞ at the asymptotic end), so it holds a
  saturation coefficient: one shared with a ghost on one side, one per side
  with ghosts on both. Its pieces must be constant (not checked).
- **An open domain** is knots continued past it. A cubic on `nt` cells of
  `[0, T]` with `nt + 3` coefficients has the knots continued 3 cells past
  `T`: `nt + 3` intervals, and slot `j` of interval `i` is coefficient `i +
  j`. Positions in `[0, T)` never reach the seam. `T` itself is the start
  of cell `nt`, where the B-splines and their first two derivatives equal
  their limits from below, because slot 3 is 0 there.

NaN positions, and ±∞ on a periodic knot vector, give a NaN fraction: the
mask.

## Operators

| Python | `torch.ops.torchpoly` | |
|---|---|---|
| `forward(bases, interval, frac, primal)` | `forward` | new dual; autograd in `primal` |
| `adjoint(bases, interval, frac, dual)` | `adjoint` | new primal; autograd in `dual` |
| `forward_(..., primal, dual, accumulate=True)` | `forward_` | in place, not differentiable |
| `adjoint_(..., dual, primal, accumulate=True)` | `adjoint_` | in place, not differentiable |
| `encode(bases, x)` | | world positions to `(interval, frac)` |
| `reference.forward / adjoint` | | float64 NumPy oracle, from the definition |

`bases` is a list with one `torchpoly.Basis` per dimension; each operator
takes the primal's extents from it. The schema-level ops take
`(coefficients, tables, strides, extents)` lists.

Autograd covers `primal` and `dual` in both modes: `backward` and
`torch.autograd.grad` (also double backward), `torch.autograd.forward_ad`,
and the `torch.func` transforms `grad`, `vjp`, `jvp`, `vmap`, `jacrev`,
`jacfwd` and `hessian`, nested. Under `vmap` a batched `primal` or `dual`
becomes a last channel dimension, one call for the whole batch; a batched
`interval`, `frac` or coefficient runs one call per batch element.
Derivatives in the coefficients or in `frac` are not implemented: a call
that would need one (a gradient, or a forward-mode tangent on them) raises
rather than returning a zero derivative. Detach them when they are
constants.

The in-place operators are not differentiable: under grad mode, an input or
the tensor they write that requires grad raises, and so does a forward-mode
tangent (run them under `torch.no_grad()` or on detached tensors). They bump
the written tensor's version counter, so autograd raises in backward when
one overwrites a tensor it saved.

## Limits

- 1 to 32 dimensions; at most 2³¹ − 1 combinations of slots per sample
  (the product of the orders) and 2³¹ − 1 primal elements.
- `|stride| < 2³¹` and `extent < 2³¹`; table entries are int32.

## CUDA kernels

Each call runs a kernel specialized to its shape: the dimension count, each
dimension's order, degree, table and stride, the columns of `interval`, the
channels per pass and the launch configuration are compile-time constants,
so the loops over dimensions, slots and channels unroll and the addressing
folds. A specialization compiles once (about 0.3 to 1 s) and is kept in
memory and on disk (`$XDG_CACHE_HOME/torchpoly`, default
`~/.cache/torchpoly`, on Windows without `HOME`
`%LOCALAPPDATA%\torchpoly\cache`; safe to delete).

Per sample, the active dimensions' addressing is computed once; dimensions
of order 1 fold into one factor; the combinations are an odometer whose outer
dimensions keep stacked partial products, so a step re-evaluates only the
dimensions whose slot changed, and dimension 0's factors are cached per
sample. Channels are processed in passes of up to 16 held in registers. The
forward writes back through a shared-memory tile from 16 channels.

**Wide pass.** Each pass reads a slice of every primal row its samples
touch. Once the primal is larger than the L2 cache, the rows no longer stay
there between passes, so every pass fetches them from memory again. The
forward on such a primal therefore takes its channels in one pass, the
smallest of 16, 32 or 64 that holds them (passes of 64 beyond), with one
sample per thread. In float64 it widens to at most 32, and only up to 2
dimensions. On 10⁶ samples with 16 to 128 channels this was 1.0 to 4.6×
faster than the default passes (RTX A6000 and 3090).

The adjoint scatters with atomics. Each warp first classifies its samples by
cell: all in one cell or in two (one atomic per cell and channel, four
channels per shuffle tree), runs of equal cells in consecutive lanes (one
atomic per run, a segmented scan), or mixed (one atomic per sample). Two
adjacent samples per thread pair up in the trees when cells hold more than
64 samples on average.

**Launch from the samples' order.** The adjoint measures, on the device, how
the samples are ordered:

- the change rate, the share of consecutive samples in different cells:
  the grouped scatter is used while it is at most 0.79;
- the working set, the primal cells that the samples in flight touch:
  when it exceeds about the L2 cache, the grid is capped at the most blocks
  per SM whose working set fits, and blocks take chunks of samples from a
  queue so the samples in flight stay one contiguous window.

The measurement synchronizes once per new set of samples (tensor and
version) and is cached. Sorting the samples into cell order (for example by
`interval` in row-major order) speeds the adjoint up by large factors; the
forward gains on large grids.

**CUDA graphs.** Run each call once before capturing it: the first call of a
specialization compiles it, and the adjoint's first call on new samples
measures them.

`torchpoly.set_option(name, value)` overrides the launch defaults for
experiments and tests: `channels`, `tile`, `adj_tile`, `block_forward`,
`block_adjoint`, `dim0_cache`, `stage`, `vec`, `min_blocks`, `scatter`,
`residency`, `cpu_adjoint` (see `csrc/options.h`).

## CPU kernels

Samples are split over torch's intra-op threads. The adjoint adds directly
with one thread; with several, each thread accumulates into its own copy of
the grid when that is cheap next to the scatter (the result is then
deterministic for a given thread count), and otherwise adds atomically.

## Numerics

Values are accumulated in the input dtype. The CUDA adjoint's atomic
additions, and the CPU adjoint's atomic path, add in a nondeterministic
order: results differ between runs by rounding.

## Example: physics-constrained data assimilation

[examples/advection_diffusion.py](examples/advection_diffusion.py) reconstructs
a 1D advection–diffusion field `u(x, t)` (periodic in `x`) from six noisy
point sensors, one with an outage (NaN positions), as cubic B-splines in
space and time. Data rows and PDE-residual rows (`u_t + a u_x − ν u_xx` at
4 × 4 Gauss points per cell; the derivatives are the B-spline pieces
differentiated) are solved by Jacobi-preconditioned CG whose products are
`forward` / `adjoint` calls; the Jacobi diagonal comes from adjoints of the
pieces multiplied pairwise. Four scenarios run as the channels of one
solve. It compares against a data + smoothness fit, sweeps the prior
weights, and estimates the advection speed from the data misfit.

```sh
python examples/advection_diffusion.py --device cuda:0 --out assimilation
```

[examples/burgers.py](examples/burgers.py) is the nonlinear version: viscous
Burgers `u_t + u u_x = ν u_xx` with an exact (Cole–Hopf) truth whose fronts
steepen, fitted by Gauss–Newton. The linearized residual
`d_t − ν d_xx + u_x d + u d_x` is four operators scaled per row and channel
by the current state, so the scenarios still run as channels; steps come
from Jacobi-preconditioned CG and a per-scenario Armijo line search, with
continuation in the physics weight. It compares against smoothness and
against the linear model, and diagnoses the discretization's limit on the
physics weight with the truth's own best fit.

```sh
python examples/burgers.py --device cuda:0 --out burgers
```

[examples/navier_stokes.py](examples/navier_stokes.py) is the 3D + time
version: a decaying turbulent flow in a periodic box (a pseudo-spectral
truth), observed only through the noisy velocities of 250 to 2000 drifting
particles. Velocity, vorticity and Bernoulli pressure are cubic B-splines in
`(x, y, z, t)`, fitted by Gauss–Newton to the data and the first-order
Navier–Stokes rows (momentum in rotational form, vorticity, mass). Every row
is a pointwise function of five spline operators (value, `∂x`, `∂y`, `∂z`,
`∂t`), so torchpoly applies them and their adjoints over all 7 fields × 4
scenarios per call. `torch.func` differentiates the pointwise part, and the
Jacobi diagonal comes out exact. The solve runs coarse to fine, with the
splines refined exactly between grids. With 2000 particles the velocity
error is 8.7 %, against 20 % for a velocity-only fit with smoothness and
continuity. The pressure, never observed, comes out at 20 %. It also
compares against the truth's own best spline fit and checks `Jᵀr` against
autograd in reverse and forward mode.

`--basis compatible` gives the fields the mixed degrees of a discrete de
Rham complex. The velocity is in the edge space (`u_x` quadratic along `x`,
cubic along `y` and `z`) and the vorticity in the face space, so
`ω − curl u` can vanish exactly. Each field is then its own group of
torchpoly calls, at 5 % less per CG iteration. It cuts the residual of the
vorticity and divergence rows at the solution threefold, but the errors
move by only a few percent. The momentum residual of the unresolved scales
is what limits them. A finer grid with fewer time cells does more:
32³ × 6 instead of 24³ × 12 costs 1.2 times as much per CG iteration and
brings the velocity error at 2000 particles to 6.9 % and the pressure error
to 10 %, with either basis.

```sh
python examples/navier_stokes.py --device cuda:0 --out navier_stokes
python examples/navier_stokes.py --basis compatible --n 32 --nt 6
```

## Example: lid-driven cavity

[examples/cavity.py](examples/cavity.py) is the lid-driven cavity at Re =
100, 400 and 1000 against Ghia, Ghia & Shin (1982): steady Navier–Stokes in
velocity–vorticity–pressure form (first order), each field cubic B-splines
on a grid graded towards the walls (a knot vector continued 3 cells past
the wall at 1, and a basis of period `n + 3`: one coefficient row per
interval), fitted by Gauss–Newton least squares with continuation
in Re. The state is `(n + 3, n + 3, 4 fields × 3 Reynolds numbers)`, so each
derivative at each set of points is one `forward` or `adjoint` call over all
twelve channels. It compares the centreline velocities and the primary
vortex with Ghia's tables, checks the linearization against autograd, and
repeats the solve on coarser graded and uniform grids.

```sh
python examples/cavity.py --device cuda:0 --out cavity
```

## Development

```sh
python setup.py build_ext --inplace       # or the editable install above
python -m unittest discover tests         # CPU, plus $TORCHPOLY_TEST_DEVICE (default cuda:0)
python bench/bench.py --device cuda:0 --ndim 1 2 3 4 --channels 1 4 16
python bench/bench.py --device cuda:0 --spc 1 16 --samples random
```

The first test run compiles a few hundred kernel specializations (a few
minutes); later runs take seconds. `CUDA_VISIBLE_DEVICES=-1` runs the CPU
alone. On Windows, the `torch.compile` tests need `cl` on `PATH` (a shell
set up by `vcvars64.bat`) and, on CUDA, Triton (`triton-windows`).

```
csrc/torchpoly.h       the problem record and per-dimension math (CPU and CUDA)
csrc/prep.h            validation, dimension order, the problem record
csrc/ops_impl.h        the four operators over a backend
csrc/ops.cpp           schemas, CPU registration, options
csrc/autograd.cpp      autograd kernels (reverse and forward mode)
csrc/cpu.cpp           CPU kernels
csrc/order.{h,cpp}     the adjoint's sample-order measurement
csrc/cuda/kernels.cuh  CUDA kernels (compiled at run time)
csrc/cuda/jit.{h,cpp}  NVRTC compilation and the kernel caches
csrc/cuda/ops_cuda.cpp launch configuration, CUDA registration
torchpoly/             Python API (Basis, encode), KnotVector, fake kernels, reference oracle
tests/  bench/
```
