"""Shared test helpers: random problems and devices."""

from __future__ import annotations

import contextlib
import math
import os

import numpy as np
import torch

import torchpoly


def devices():
    """CPU, plus the CUDA device in $TORCHPOLY_TEST_DEVICE (default cuda:0)
    when CUDA is available."""
    out = ['cpu']
    if torch.cuda.is_available():
        out.append(os.environ.get('TORCHPOLY_TEST_DEVICE', 'cuda:0'))
    return out


@contextlib.contextmanager
def options(**kw):
    """Force launch options for the duration of a block."""
    old = {k: torchpoly.set_option(k, v) for k, v in kw.items()}
    try:
        yield
    finally:
        for k, v in old.items():
            torchpoly.set_option(k, v)


def rel_err(got, want) -> float:
    got = got.detach().double().cpu().numpy() if isinstance(got, torch.Tensor) else got
    scale = max(float(np.abs(want).max()) if np.size(want) else 0.0, 1e-30)
    return float(np.abs(got - want).max()) / scale if np.size(want) else 0.0


def floor_split(x):
    """Positions in interval units to (int32 interval, frac): the floor,
    unbounded, and the fraction; NaN stays NaN (interval 0). The operators
    take any interval index (I and I + n are the same interval), so this
    exercises their wrapping where torchpoly.encode would wrap first."""
    nan = torch.isnan(x)
    i = torch.floor(torch.where(nan, torch.zeros_like(x), x))
    return i.to(torch.int32), x - i


def random_basis(rng, order, *, dtype=torch.float32, device='cpu', tables=True, strides=True,
                 extent=None):
    """A random basis that meets Basis's checks: unit knots, their interval
    count n a multiple of both periods, and the extent (random 1-8 unless
    given) dividing n * stride."""
    period = int(rng.integers(1, 6))
    degp1 = int(rng.integers(1, 5))
    c = torch.tensor(rng.standard_normal((period, order, degp1)), dtype=dtype, device=device)
    table, table_period = None, 1
    if tables and rng.random() < 0.5:
        table_period = int(rng.integers(1, 4))
        table = torch.tensor(rng.integers(-5, 6, (table_period, order)), dtype=torch.int32,
                             device=device)
    stride = int(rng.integers(-3, 4)) if strides else 1
    ext = int(extent) if extent is not None else int(rng.integers(1, 9))
    step = ext // math.gcd(ext, abs(stride)) if stride else 1
    n = math.lcm(period, table_period, step)
    return torchpoly.Basis(c, np.arange(n + 1.0), stride, table, ext)


def random_problem(rng, ndim, n, channels, *, orders=None, dtype=torch.float32, device='cpu',
                   tables=True, strides=True, mask=0.05, span=20.0, sort=False, extents=None):
    """A random basis, samples, primal and dual, and the extents. orders:
    per-dim orders or None (random 1-4)."""
    bases = []
    for d in range(ndim):
        order = int(orders[d]) if orders is not None else int(rng.integers(1, 5))
        bases.append(random_basis(rng, order, dtype=dtype, device=device, tables=tables,
                                  strides=strides,
                                  extent=None if extents is None else extents[d]))
    ext = [b.extent for b in bases]
    x = rng.uniform(-span, span, (n, ndim))
    if sort and n:
        x = x[np.lexsort(np.floor(x).T[::-1])]
    if mask and n:
        rows = rng.random(n) < mask
        x[rows, rng.integers(0, ndim, rows.sum())] = np.nan
    interval, frac = floor_split(torch.tensor(x, device=device))
    frac = frac.to(dtype)
    primal = torch.tensor(rng.standard_normal((*ext, channels)), dtype=dtype, device=device)
    dual = torch.tensor(rng.standard_normal((n, channels)), dtype=dtype, device=device)
    return bases, interval, frac, primal, dual, ext


def err(got, want, scale) -> float:
    """Largest error relative to the sum of the terms' magnitudes (the
    scale of float rounding in a sum)."""
    got = got.detach().double().cpu().numpy()
    if not np.size(want):
        return 0.0
    return float((np.abs(got - want) / (scale + 1e-30)).max())


def tol(dtype):
    return 1e-5 if dtype == torch.float32 else 1e-13
