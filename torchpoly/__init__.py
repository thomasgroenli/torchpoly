"""torchpoly: tensor-product piecewise-polynomial operators for PyTorch.

    import torch, torchpoly

    basis = torchpoly.Basis(coefficients)                  # (period, order, degp1)
    interval, frac = torchpoly.split(x)                    # x in interval units, (n, ndim)
    dual = torchpoly.forward([basis] * ndim, interval, frac, primal)      # A(x) primal
    grid = torchpoly.adjoint([basis] * ndim, interval, frac, dual, primal.shape[:-1])

The operators are registered as ``torch.ops.torchpoly.{forward, adjoint,
forward_, adjoint_}`` with CPU and CUDA kernels; the functional pair is
differentiable (each is the other's derivative) and traceable by
torch.compile.
"""

from . import reference
from ._ops import Basis, adjoint, adjoint_, forward, forward_, set_option, split

MAX_DIMS = 32

__version__ = '0.1.0'

__all__ = ['Basis', 'MAX_DIMS', 'adjoint', 'adjoint_', 'forward', 'forward_', 'reference',
           'set_option', 'split']
