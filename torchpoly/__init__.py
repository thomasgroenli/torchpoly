"""torchpoly: tensor-product piecewise-polynomial operators for PyTorch.

    import torch, torchpoly

    kv = torchpoly.KnotVector(knots)                       # positions, periodic
    basis = torchpoly.Basis(coefficients, kv)              # (period, order, degp1)
    interval, frac = torchpoly.encode([basis] * ndim, x)   # x: (*samples, ndim) positions
    dual = torchpoly.forward([basis] * ndim, interval, frac, primal)      # A(x) primal
    grid = torchpoly.adjoint([basis] * ndim, interval, frac, dual)        # A(x)^T dual

primal is (*extents, *channels) and dual (*samples, *channels): the samples'
(covariant) and the channels' (contravariant) shapes are any number of dims.

The operators are registered as ``torch.ops.torchpoly.{forward, adjoint,
forward_, adjoint_}`` with CPU and CUDA kernels; the functional pair is
differentiable (each is the other's derivative) and traceable by
torch.compile.
"""

from . import reference
from ._ops import Basis, adjoint, adjoint_, encode, forward, forward_, set_option
from .knots import KnotVector

MAX_DIMS = 32

__version__ = '0.1.0'

__all__ = ['Basis', 'KnotVector', 'MAX_DIMS', 'adjoint', 'adjoint_', 'encode', 'forward',
           'forward_', 'reference', 'set_option']
