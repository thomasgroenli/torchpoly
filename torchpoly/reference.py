"""Float64 NumPy oracle for the operators, written from their definition.

For sample s and a combination of slots j = (j_0, ..., j_{ndim-1}), with
ix_d and f_d the sample's interval and fraction in dimension d:

    weight = prod_d  sum_k coefficients_d[ix_d mod period_d, j_d, k] * f_d**k
    cell_d = (ix_d * stride_d + table_d[ix_d mod table_period_d, j_d]) mod extent_d

and dual[s] = sum_j weight * primal[cell_0, ..., cell_{ndim-1}]. The adjoint
is the transpose. A sample with a NaN fraction has a zero row.

All arithmetic is exact integer or float64; use it for small problems.
"""

from __future__ import annotations

import itertools

import numpy as np


def _numpy(t, dtype=None):
    if hasattr(t, 'detach'):
        t = t.detach().cpu().numpy()
    return np.asarray(t, dtype=dtype)


def _bases(bases):
    out = []
    for b in bases:
        if hasattr(b, 'coefficients'):
            c, s, t = b.coefficients, b.stride, b.table
        elif isinstance(b, (tuple, list)):
            c, s, t = (tuple(b) + (1, None))[:3]
        else:
            c, s, t = b, 1, None
        c = _numpy(c, np.float64)
        t = np.arange(c.shape[1], dtype=np.int64)[None, :] if t is None else _numpy(t, np.int64)
        out.append((c, int(s), t))
    return out


def _terms(bases, interval, frac, extents, absolute=False):
    """Yield (rows, flat cells, weights) per combination of slots, over the
    unmasked samples. absolute: |coefficients| and |frac| (a bound on the
    magnitude of every rounded intermediate)."""
    bases = _bases(bases)
    if absolute:
        bases = [(np.abs(c), s, t) for c, s, t in bases]
    ix = _numpy(interval, np.int64)
    f = _numpy(frac, np.float64)
    if absolute:
        f = np.abs(f)
    keep = ~np.isnan(f).any(axis=1)
    rows = np.nonzero(keep)[0]
    ix, f = ix[keep], f[keep]
    extents = [int(e) for e in extents]
    flat_stride = [int(np.prod(extents[d + 1:], dtype=np.int64)) for d in range(len(extents))]
    for combo in itertools.product(*[range(c.shape[1]) for c, _, _ in bases]):
        weight = np.ones(len(rows))
        cell = np.zeros(len(rows), np.int64)
        for d, ((c, stride, table), j) in enumerate(zip(bases, combo)):
            poly = c[np.mod(ix[:, d], c.shape[0]), j]            # (n, degp1)
            powers = f[:, d, None] ** np.arange(c.shape[2])
            weight = weight * (poly * powers).sum(axis=1)
            entry = table[np.mod(ix[:, d], table.shape[0]), j]
            cell += np.mod(ix[:, d] * stride + entry, extents[d]) * flat_stride[d]
        yield rows, cell, weight


def forward(bases, interval, frac, primal, absolute=False):
    """dual = A(x) primal, float64, masked rows zero. absolute: the same sum
    over absolute values (the scale of its rounding error)."""
    p = _numpy(primal, np.float64)
    if absolute:
        p = np.abs(p)
    extents, channels = p.shape[:-1], p.shape[-1]
    flat = p.reshape(-1, channels)
    out = np.zeros((len(_numpy(interval)), channels))
    for rows, cell, weight in _terms(bases, interval, frac, extents, absolute):
        out[rows] += weight[:, None] * flat[cell]
    return out


def adjoint(bases, interval, frac, dual, extents, absolute=False):
    """primal = A(x)^T dual, float64. absolute: the same sum over absolute
    values (the scale of its rounding error)."""
    d = _numpy(dual, np.float64)
    if absolute:
        d = np.abs(d)
    extents = tuple(int(e) for e in extents)
    flat = np.zeros((int(np.prod(extents, dtype=np.int64)), d.shape[1]))
    for rows, cell, weight in _terms(bases, interval, frac, extents, absolute):
        np.add.at(flat, cell, weight[:, None] * d[rows])
    return flat.reshape(*extents, d.shape[1])
