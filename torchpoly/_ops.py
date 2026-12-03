"""Python registrations for the torchpoly operators (fake kernels for
torch.compile / meta tensors) and the public functions; autograd is in
csrc/autograd.cpp."""

from __future__ import annotations

from typing import NamedTuple, Sequence

import torch

from . import _C  # noqa: F401  (registers torch.ops.torchpoly.*)

_ops = torch.ops.torchpoly


class Basis(NamedTuple):
    """One dimension of a tensor-product basis.

    coefficients : ``(period, order, degp1)`` float tensor. ``[r, j, k]`` is
                   the k-th coefficient (low to high) of slot j's polynomial
                   on intervals ``ix`` with ``ix mod period == r``, in the
                   fraction ``f`` across the interval.
    stride       : the cell of slot j is ``(ix * stride + table[t, j]) mod
                   extent`` with ``t = ix mod table_period``.
    table        : ``(table_period, order)`` int32 tensor, or None for the
                   identity table ``[[0, 1, ..., order - 1]]``.
    """

    coefficients: torch.Tensor
    stride: int = 1
    table: torch.Tensor | None = None


def _unpack(bases) -> tuple[list[torch.Tensor], list[torch.Tensor | None], list[int]]:
    if isinstance(bases, (torch.Tensor, Basis)):
        bases = [bases]
    coefficients, tables, strides = [], [], []
    for b in bases:
        if isinstance(b, torch.Tensor):
            b = Basis(b)
        elif not isinstance(b, Basis):
            b = Basis(*b)
        coefficients.append(b.coefficients)
        tables.append(b.table)
        strides.append(int(b.stride))
    return coefficients, tables, strides


def forward(bases: Sequence[Basis | torch.Tensor], interval: torch.Tensor, frac: torch.Tensor,
            primal: torch.Tensor) -> torch.Tensor:
    """``dual = A(x) primal``: the values at the samples, ``(n, channels)``.

    ``bases`` has one :class:`Basis` (or bare coefficient tensor) per
    dimension; ``interval`` (int32) and ``frac`` are ``(n, ndim)``; ``primal``
    is ``(*extents, channels)``. A masked sample (a NaN fraction in any
    dimension) gets a zero row. Differentiable with respect to ``primal``."""
    c, t, s = _unpack(bases)
    return _ops.forward(c, t, s, interval, frac, primal)


def adjoint(bases: Sequence[Basis | torch.Tensor], interval: torch.Tensor, frac: torch.Tensor,
            dual: torch.Tensor, extents: Sequence[int]) -> torch.Tensor:
    """``primal = A(x)^T dual``: a new ``(*extents, channels)`` grid.
    Masked samples contribute nothing. Differentiable with respect to
    ``dual``."""
    c, t, s = _unpack(bases)
    return _ops.adjoint(c, t, s, interval, frac, dual, [int(e) for e in extents])


def forward_(bases: Sequence[Basis | torch.Tensor], interval: torch.Tensor, frac: torch.Tensor,
             primal: torch.Tensor, dual: torch.Tensor, *, accumulate: bool = True) -> None:
    """In place: ``dual += A(x) primal``, or with ``accumulate=False``
    ``dual = A(x) primal``. Nothing is written for a masked sample, so its
    row keeps what it held in either mode. Not differentiable."""
    c, t, s = _unpack(bases)
    _ops.forward_(c, t, s, interval, frac, primal, dual, accumulate)


def adjoint_(bases: Sequence[Basis | torch.Tensor], interval: torch.Tensor, frac: torch.Tensor,
             dual: torch.Tensor, primal: torch.Tensor, *, accumulate: bool = True) -> None:
    """In place: ``primal += A(x)^T dual``, or with ``accumulate=False``
    ``primal = A(x)^T dual`` (the grid is cleared first). Not
    differentiable."""
    c, t, s = _unpack(bases)
    _ops.adjoint_(c, t, s, interval, frac, dual, primal, accumulate)


def split(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Coordinates in interval units (``interval + frac``) to ``(interval,
    frac)``: the int32 floor and the fraction in [0, 1), computed in the
    input's precision and returned in it. Pass float64 to keep the fraction
    exact at large intervals and cast ``frac`` afterwards. NaN stays NaN
    (interval 0), the mask. Raises if a floor is outside int32."""
    if not x.is_floating_point():
        raise TypeError(f'split: expected a floating tensor, got {x.dtype}')
    nan = torch.isnan(x)
    i = torch.floor(torch.where(nan, torch.zeros_like(x), x))
    lo, hi = -2.0 ** 31, 2.0 ** 31 - 1
    if i.numel() and bool(((i < lo) | (i > hi)).any()):
        raise ValueError('split: an interval index is outside int32')
    return i.to(torch.int32), x - i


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
def _forward_fake(coefficients, tables, strides, interval, frac, primal):
    return primal.new_empty((interval.shape[0], primal.shape[-1]))


@torch.library.register_fake('torchpoly::adjoint')
def _adjoint_fake(coefficients, tables, strides, interval, frac, dual, extents):
    return dual.new_empty((*extents, dual.shape[-1]))


@torch.library.register_fake('torchpoly::forward_')
def _forward_inplace_fake(coefficients, tables, strides, interval, frac, primal, dual,
                          accumulate=True):
    return None


@torch.library.register_fake('torchpoly::adjoint_')
def _adjoint_inplace_fake(coefficients, tables, strides, interval, frac, dual, primal,
                          accumulate=True):
    return None


# Autograd is registered in C++ (csrc/autograd.cpp): reverse and forward mode
# in primal and dual, the torch.func transforms included.


# ---------------------------------------------------------------------------
# vmap (and so jacrev, jacfwd, hessian). The channels are independent, so a
# batched primal or dual folds into them: one call for the whole batch. A
# batched interval, frac or coefficient runs one call per batch element.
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
    # args: coefficients, tables, strides, interval, frac, operand[, extents]
    def rule(info, in_dims, *args):
        operand_dim = in_dims[5]
        if not _any_batched(in_dims[:5]) and operand_dim is not None:
            x = args[5].movedim(operand_dim, -2)               # (..., batch, channels)
            y = op(*args[:5], x.flatten(-2), *args[6:])
            return y.unflatten(-1, (info.batch_size, x.shape[-1])), y.dim() - 1
        ys = [op(*(_select(a, d, i) for a, d in zip(args, in_dims)))
              for i in range(info.batch_size)]
        return torch.stack(ys), 0
    return rule


torch.library.register_vmap('torchpoly::forward', _vmap_rule(_ops.forward.default))
torch.library.register_vmap('torchpoly::adjoint', _vmap_rule(_ops.adjoint.default))
