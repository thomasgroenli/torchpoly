"""Float64 NumPy oracle for the operators, written from their definition.

For sample s and a combination of slots j = (j_0, ..., j_{ndim-1}), with
ix_d and f_d the sample's interval and fraction in dimension d:

    weight = prod_d  sum_k coefficients_d[ix_d mod period_d, j_d, k] * f_d**k
    cell_d = (ix_d * stride_d + table_d[ix_d mod table_period_d, j_d]) mod extent_d

and dual[s] = sum_j weight * primal[cell_0, ..., cell_{ndim-1}], the primal
of shape (*extents, *channels) with the bases' extents, interval and frac
(*samples, ndim) and the dual (*samples, *channels). The adjoint is the
transpose. A sample with a NaN fraction gets zeros. The oracle of
torchpoly.encode is torchpoly.KnotVector.encode.

All arithmetic is exact integer or float64; use it for small problems.
"""

from __future__ import annotations

import itertools

import numpy as np


def _numpy(t, dtype=None):
    if hasattr(t, 'detach'):
        t = t.detach().cpu().numpy()
    return np.asarray(t, dtype=dtype)


def _prod(shape) -> int:
    return int(np.prod(shape, dtype=np.int64))


def _bases(bases):
    """Per torchpoly.Basis: float64 coefficients, the stride, the table
    (the identity made explicit) and the extent."""
    if hasattr(bases, 'coefficients'):
        bases = [bases]
    out = []
    for b in bases:
        c = _numpy(b.coefficients, np.float64)
        t = (np.arange(c.shape[1], dtype=np.int64)[None, :] if b.table is None
             else _numpy(b.table, np.int64))
        out.append((c, int(b.stride), t, int(b.extent)))
    return out


def _terms(bases, interval, frac, absolute=False):
    """Yield (rows, flat cells, weights) per combination of slots, over the
    unmasked samples. absolute: |coefficients| and |frac| (a bound on the
    magnitude of every rounded intermediate)."""
    bases = [(np.abs(c) if absolute else c, s, t, e) for c, s, t, e in _bases(bases)]
    ix = _numpy(interval, np.int64)
    ix = ix.reshape(-1, ix.shape[-1])
    f = _numpy(frac, np.float64).reshape(ix.shape)
    if absolute:
        f = np.abs(f)
    keep = ~np.isnan(f).any(axis=1)
    rows = np.nonzero(keep)[0]
    ix, f = ix[keep], f[keep]
    extents = [e for _, _, _, e in bases]
    flat_stride = [int(np.prod(extents[d + 1:], dtype=np.int64)) for d in range(len(extents))]
    for combo in itertools.product(*[range(c.shape[1]) for c, _, _, _ in bases]):
        weight = np.ones(len(rows))
        cell = np.zeros(len(rows), np.int64)
        for d, ((c, stride, table, extent), j) in enumerate(zip(bases, combo)):
            poly = c[np.mod(ix[:, d], c.shape[0]), j]            # (n, degp1)
            powers = f[:, d, None] ** np.arange(c.shape[2])
            weight = weight * (poly * powers).sum(axis=1)
            entry = table[np.mod(ix[:, d], table.shape[0]), j]
            cell += np.mod(ix[:, d] * stride + entry, extent) * flat_stride[d]
        yield rows, cell, weight


def forward(bases, interval, frac, primal, absolute=False):
    """dual = A(x) primal, float64, masked samples zero. absolute: the same
    sum over absolute values (the scale of its rounding error)."""
    p = _numpy(primal, np.float64)
    if absolute:
        p = np.abs(p)
    extents = tuple(e for _, _, _, e in _bases(bases))
    if p.shape[:len(extents)] != extents:
        raise ValueError(f'primal has shape {p.shape}; the bases\' extents are {extents}')
    channels = p.shape[len(extents):]
    flat = p.reshape(_prod(extents), _prod(channels))
    samples = _numpy(interval).shape[:-1]
    out = np.zeros((_prod(samples), flat.shape[1]))
    for rows, cell, weight in _terms(bases, interval, frac, absolute):
        out[rows] += weight[:, None] * flat[cell]
    return out.reshape(*samples, *channels)


def adjoint(bases, interval, frac, dual, absolute=False):
    """primal = A(x)^T dual, float64, of shape (*extents, *channels).
    absolute: the same sum over absolute values (the scale of its rounding
    error)."""
    d = _numpy(dual, np.float64)
    if absolute:
        d = np.abs(d)
    extents = tuple(e for _, _, _, e in _bases(bases))
    samples = _numpy(interval).shape[:-1]
    if d.shape[:len(samples)] != samples:
        raise ValueError(f'dual has shape {d.shape}; the samples\' shape is {samples}')
    channels = d.shape[len(samples):]
    d = d.reshape(_prod(samples), _prod(channels))
    flat = np.zeros((_prod(extents), d.shape[1]))
    for rows, cell, weight in _terms(bases, interval, frac, absolute):
        np.add.at(flat, cell, weight[:, None] * d[rows])
    return flat.reshape(*extents, *channels)
