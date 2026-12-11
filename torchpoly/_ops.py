"""Python registrations for the torchpoly operators (fake kernels for
torch.compile / meta tensors) and the public functions; autograd is in
csrc/autograd.cpp."""

from __future__ import annotations

import dataclasses
import operator
from typing import Sequence

import torch

from . import _C  # noqa: F401  (registers torch.ops.torchpoly.*)
from .knots import KnotVector

_ops = torch.ops.torchpoly

_I32_MIN, _I32_MAX = -2 ** 31, 2 ** 31 - 1


def _int32(v, what: str) -> int:
    if isinstance(v, bool):
        raise TypeError(f'Basis: {what} must be an integer, got {v!r}')
    v = operator.index(v)
    if not _I32_MIN <= v <= _I32_MAX:
        raise ValueError(f'Basis: {what} {v} does not fit int32')
    return v


@dataclasses.dataclass(frozen=True, eq=False)
class Basis:
    """One dimension of a tensor-product basis: a knot vector, polynomial
    pieces and their addressing (gsvk's ``Space1D``).

    coefficients : ``(period, order, degp1)`` float tensor. ``[r, j, k]`` is
                   the k-th coefficient (low to high) of slot j's polynomial
                   on intervals ``I`` with ``I mod period == r``, in the
                   fraction ``f`` across the interval.
    knots        : the :class:`~torchpoly.KnotVector` (or its knots) that
                   :func:`encode` locates positions in; ``n =
                   knots.n_intervals``. Always periodic: boundaries are
                   padding and ±∞ ghost knots (torchpoly/knots.py).
    stride       : the cell of slot j on interval ``I`` is ``(I * stride +
                   table[I mod table_period, j]) mod extent``.
    table        : ``(table_period, order)`` int32 tensor, or None for the
                   identity ``[[0, 1, ..., order - 1]]``.
    extent       : the number of coefficients along this dimension (the
                   primal's extent). The default is ``n * |stride|``: ``n``
                   for stride 1, ``n * order`` for a discontinuous basis with
                   stride ``order``. A stride of 0 needs it given.

    Checked here (ValueError): every size at least 1, the table ``order``
    wide, the stride and extent within int32, ``period`` and
    ``table_period`` dividing ``n``, and ``extent`` dividing ``n * stride``. The pieces and
    the table then tile the knot vector, and an address past ``extent`` at
    the seam continues the pattern from the start: intervals ``I`` and ``I +
    n`` are the same interval.

    Not checked (the values are not read): finite coefficients, and only
    constant terms on an interval of infinite width, where :func:`encode`
    puts finite positions at fraction 0 and ±∞ at 1.
    """

    coefficients: torch.Tensor
    knots: KnotVector
    stride: int = 1
    table: torch.Tensor | None = None
    extent: int | None = None

    def __post_init__(self):
        put = lambda k, v: object.__setattr__(self, k, v)  # noqa: E731
        c = self.coefficients
        if not isinstance(c, torch.Tensor):
            raise TypeError(f'Basis: coefficients must be a tensor, got {type(c).__name__}')
        if c.dim() != 3 or min(c.shape) < 1:
            raise ValueError('Basis: coefficients must be (period, order, degp1) with every '
                             f'size at least 1, got shape {tuple(c.shape)}')
        knots = self.knots if isinstance(self.knots, KnotVector) else KnotVector(self.knots)
        n, order = knots.n_intervals, c.shape[1]
        t = self.table
        if t is not None:
            if not isinstance(t, torch.Tensor):
                raise TypeError(f'Basis: table must be a tensor or None, got {type(t).__name__}')
            if t.dim() != 2 or t.shape[0] < 1 or t.shape[1] != order:
                raise ValueError(f'Basis: table must be (table_period, order={order}), got '
                                 f'shape {tuple(t.shape)}')
        stride = _int32(self.stride, 'stride')
        if self.extent is None:
            if stride == 0:
                raise ValueError('Basis: a stride of 0 needs an explicit extent')
            extent = _int32(n * abs(stride), 'extent n * |stride| =')
        else:
            extent = _int32(self.extent, 'extent')
        if extent < 1:
            raise ValueError(f'Basis: extent must be at least 1, got {extent}')
        period, table_period = c.shape[0], 1 if t is None else t.shape[0]
        if n % period:
            raise ValueError(f'Basis: period {period} does not divide the knot '
                             f"vector's {n} intervals")
        if n % table_period:
            raise ValueError(f'Basis: table_period {table_period} does not divide the knot '
                             f"vector's {n} intervals")
        if (n * stride) % extent:
            raise ValueError(f'Basis: extent {extent} does not divide n * stride = {n} * '
                             f'{stride}: addresses past the seam would alias coefficients '
                             'instead of repeating')
        put('knots', knots)
        put('stride', stride)
        put('extent', extent)

    @property
    def n(self) -> int:
        """The knot vector's interval count."""
        return self.knots.n_intervals

    @property
    def period(self) -> int:
        """The coefficients' period: how often the polynomials repeat."""
        return self.coefficients.shape[0]

    @property
    def order(self) -> int:
        return self.coefficients.shape[1]

    @property
    def degp1(self) -> int:
        return self.coefficients.shape[2]

    @property
    def table_period(self) -> int:
        """The table's period (1 for the identity table)."""
        return 1 if self.table is None else self.table.shape[0]

    def __repr__(self):
        return (f'Basis(n={self.n}, period={self.period}, order={self.order}, '
                f'degp1={self.degp1}, table_period={self.table_period}, stride={self.stride}, '
                f'extent={self.extent})')


def _unpack(bases) -> tuple[list[torch.Tensor], list[torch.Tensor | None], list[int], list[int]]:
    if isinstance(bases, Basis):
        bases = [bases]
    coefficients, tables, strides, extents = [], [], [], []
    for b in bases:
        if not isinstance(b, Basis):
            raise TypeError(f'expected a torchpoly.Basis per dimension, got {type(b).__name__}')
        coefficients.append(b.coefficients)
        tables.append(b.table)
        strides.append(b.stride)
        extents.append(b.extent)
    return coefficients, tables, strides, extents


def encode(bases: Sequence[Basis | KnotVector],
           x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """World positions to ``(interval, frac)``: per dimension, the position
    located in that basis's knot vector (:meth:`KnotVector.encode`, on
    tensors). ``x`` is ``(*samples, ndim)``, the samples' shape any number of
    dims (none for one sample); ``bases`` has a :class:`Basis` or a
    :class:`KnotVector` per dimension.

    Returns the int32 intervals, in ``[0, n_intervals)``, and the fractions,
    in ``[0, 1]``, both ``(*samples, ndim)``; the fractions in ``x``'s dtype
    (the knots are rounded to it): encode in float64 and cast ``frac`` for
    float32 operators to keep the fraction exact far from the origin. A NaN position, or ±∞ on a periodic knot
    vector, gives interval 0 and a NaN fraction, which masks the sample."""
    if isinstance(bases, (Basis, KnotVector)):
        bases = [bases]
    if not isinstance(x, torch.Tensor) or not x.is_floating_point():
        raise TypeError(f'encode: x must be a floating tensor, got '
                        f'{getattr(x, "dtype", type(x).__name__)}')
    if x.dim() < 1 or x.shape[-1] != len(bases):
        raise ValueError(f'encode: x has shape {tuple(x.shape)}; expected (*samples, '
                         f'{len(bases)})')
    intervals, fracs = [], []
    for d, b in enumerate(bases):
        kv = b.knots if isinstance(b, Basis) else b
        if not isinstance(kv, KnotVector):
            raise TypeError(f'encode: expected a Basis or KnotVector per dimension, got '
                            f'{type(b).__name__}')
        i, f = kv.encode_tensor(x[..., d])
        intervals.append(i)
        fracs.append(f)
    return torch.stack(intervals, -1).to(torch.int32), torch.stack(fracs, -1)


def forward(bases: Sequence[Basis], interval: torch.Tensor, frac: torch.Tensor,
            primal: torch.Tensor) -> torch.Tensor:
    """``dual = A(x) primal``: the values at the samples, ``(*samples,
    *channels)``.

    ``bases`` has one :class:`Basis` per dimension; ``interval`` (int32) and
    ``frac`` are ``(*samples, ndim)``, as :func:`encode` gives them (any
    interval index works: ``I`` and ``I + n`` are the same interval);
    ``primal`` is ``(*extents, *channels)`` with the bases' extents. The
    samples' shape (covariant) and the channels' shape (contravariant) are
    each any number of dims, none included; every channel is transformed
    alike. A masked sample (a NaN fraction in any dimension) gets zeros.
    Differentiable with respect to ``primal``."""
    c, t, s, e = _unpack(bases)
    return _ops.forward(c, t, s, e, interval, frac, primal)


def adjoint(bases: Sequence[Basis], interval: torch.Tensor, frac: torch.Tensor,
            dual: torch.Tensor) -> torch.Tensor:
    """``primal = A(x)^T dual``: a new ``(*extents, *channels)`` grid, with
    the bases' extents, from ``dual`` of shape ``(*samples, *channels)``
    (``interval`` and ``frac`` are ``(*samples, ndim)``; see :func:`forward`).
    Masked samples contribute nothing. Differentiable with respect to
    ``dual``."""
    c, t, s, e = _unpack(bases)
    return _ops.adjoint(c, t, s, e, interval, frac, dual)


def forward_(bases: Sequence[Basis], interval: torch.Tensor, frac: torch.Tensor,
             primal: torch.Tensor, dual: torch.Tensor, *, accumulate: bool = True) -> None:
    """In place: ``dual += A(x) primal``; with ``accumulate=False`` ``dual``
    is cleared first, so it ends as :func:`forward` gives it. ``dual`` is
    ``(*samples, *channels)``, the channels' shape the primal's (see
    :func:`forward`). It may be any strided tensor without internal overlap
    (a non-contiguous one is written through a contiguous copy); pass the
    tensor to write itself, not a ``reshape`` of it, which may be a copy.
    Not differentiable."""
    c, t, s, e = _unpack(bases)
    _ops.forward_(c, t, s, e, interval, frac, primal, dual, accumulate)


def adjoint_(bases: Sequence[Basis], interval: torch.Tensor, frac: torch.Tensor,
             dual: torch.Tensor, primal: torch.Tensor, *, accumulate: bool = True) -> None:
    """In place: ``primal += A(x)^T dual``; with ``accumulate=False``
    ``primal`` is cleared first, so it ends as :func:`adjoint` gives it.
    Masked samples contribute nothing (their rows of ``dual`` are not read).
    ``primal`` is
    ``(*extents, *channels)`` with the bases' extents and the channels' shape
    of ``dual`` (see :func:`adjoint`). As for :func:`forward_`, it may be
    non-contiguous, and should be the tensor itself, not a ``reshape`` of
    it. Not differentiable."""
    c, t, s, e = _unpack(bases)
    _ops.adjoint_(c, t, s, e, interval, frac, dual, primal, accumulate)


def set_option(name: str, value: int) -> int:
    """Override a launch default (tests and benchmarks); returns the previous
    value. Names (csrc/options.h): block_forward, block_adjoint, channels,
    tile, adj_tile, dim0_cache, stage, vec, min_blocks, scatter, cpu_adjoint;
    0 (dim0_cache, stage, vec: -1) restores the default."""
    return int(_ops._set_option(name, int(value)))


# ---------------------------------------------------------------------------
# Fake kernels
# ---------------------------------------------------------------------------

@torch.library.register_fake('torchpoly::forward')
def _forward_fake(coefficients, tables, strides, extents, interval, frac, primal):
    return primal.new_empty((*interval.shape[:-1], *primal.shape[len(extents):]))


@torch.library.register_fake('torchpoly::adjoint')
def _adjoint_fake(coefficients, tables, strides, extents, interval, frac, dual):
    return dual.new_empty((*extents, *dual.shape[interval.dim() - 1:]))


@torch.library.register_fake('torchpoly::forward_')
def _forward_inplace_fake(coefficients, tables, strides, extents, interval, frac, primal, dual,
                          accumulate=True):
    return None


@torch.library.register_fake('torchpoly::adjoint_')
def _adjoint_inplace_fake(coefficients, tables, strides, extents, interval, frac, dual, primal,
                          accumulate=True):
    return None


# Autograd is registered in C++ (csrc/autograd.cpp): reverse and forward mode
# in primal and dual, the torch.func transforms included.


# ---------------------------------------------------------------------------
# vmap (and so jacrev, jacfwd, hessian). The channels are independent, so a
# batched primal or dual's batch dim becomes its last channel dim: one call
# for the whole batch. A batched interval, frac or coefficient runs one call
# per batch element.
# ---------------------------------------------------------------------------

def _any_batched(dims) -> bool:
    if isinstance(dims, (list, tuple)):
        return any(_any_batched(d) for d in dims)
    return dims is not None


def _select(arg, dim, i):
    if dim is None:
        return arg
    if isinstance(arg, (list, tuple)):
        return [_select(a, d, i) for a, d in zip(arg, dim)]
    return arg.select(dim, i)


def _vmap_rule(op):
    # args: coefficients, tables, strides, extents, interval, frac, operand
    def rule(info, in_dims, *args):
        operand_dim = in_dims[6]
        if not _any_batched(in_dims[:6]) and operand_dim is not None:
            y = op(*args[:6], args[6].movedim(operand_dim, -1))  # (..., channels, batch)
            return y, y.dim() - 1
        ys = [op(*(_select(a, d, i) for a, d in zip(args, in_dims)))
              for i in range(info.batch_size)]
        return torch.stack(ys), 0
    return rule


torch.library.register_vmap('torchpoly::forward', _vmap_rule(_ops.forward.default))
torch.library.register_vmap('torchpoly::adjoint', _vmap_rule(_ops.adjoint.default))
