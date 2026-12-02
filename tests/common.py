"""Shared test helpers: random problems and devices."""

from __future__ import annotations

import contextlib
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


def random_problem(rng, ndim, n, channels, *, orders=None, dtype=torch.float32, device='cpu',
                   tables=True, strides=True, mask=0.05, span=20.0, sort=False, extents=None):
    """A random basis, samples, primal and dual. orders: per-dim orders or
    None (random 1-4)."""
    bases, ext = [], []
    for d in range(ndim):
        order = int(orders[d]) if orders is not None else int(rng.integers(1, 5))
        period = int(rng.integers(1, 6))
        degp1 = int(rng.integers(1, 5))
        c = torch.tensor(rng.standard_normal((period, order, degp1)), dtype=dtype, device=device)
        table = None
        if tables and rng.random() < 0.5:
            rows = int(rng.integers(1, 4))
            table = torch.tensor(rng.integers(-5, 6, (rows, order)), dtype=torch.int32,
                                 device=device)
        stride = int(rng.integers(-3, 4)) if strides else 1
        bases.append(torchpoly.Basis(c, stride, table))
        ext.append(int(extents[d]) if extents is not None else int(rng.integers(1, 9)))
    x = rng.uniform(-span, span, (n, ndim))
    if sort and n:
        x = x[np.lexsort(np.floor(x).T[::-1])]
    if mask and n:
        rows = rng.random(n) < mask
        x[rows, rng.integers(0, ndim, rows.sum())] = np.nan
    interval, frac = torchpoly.split(torch.tensor(x, device=device))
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
