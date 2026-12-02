"""Space-time cubic B-spline rows over torchpoly, shared by the examples.

A field u(x, t) is cubic B-splines in x (periodic, nx cells) and t (open
uniform, nt cells, nt + 3 coefficients): coefficients of shape
(nx, nt + 3, channels), the channels being independent problems.

A *term* is one tensor-product operator: per dimension, the polynomial
pieces of the four slots on an interval (a derivative is the pieces
differentiated). A set of *rows* is a weighted sum of terms at encoded
points, each term optionally scaled per row and channel:

    rows(c)[i] = w_i * sum_t k_t[i] * (term_t c)(point_i)

which covers data rows, linear PDE rows and the linearization of a
nonlinear PDE (k_t the current state or its derivatives). Every product is
torchpoly forward / adjoint calls; diag(R^T R) is exact, from adjoints of
the weights squared with each pair of terms' pieces multiplied slot by slot.
"""

from __future__ import annotations

import numpy as np
import torch

import torchpoly

# Uniform cubic B-spline on interval i in the local coordinate f: slot j is the
# basis function of coefficient i + j, as polynomial coefficients low to high.
CUBIC = np.array([[1, -3, 3, -1],
                  [4, 0, -6, 3],
                  [1, 3, 3, -3],
                  [0, 0, 0, 1]], dtype=np.float64) / 6


def derivative(pieces: np.ndarray, order: int, h: float) -> np.ndarray:
    """The pieces' `order`-th derivative in physical units (cell width h)."""
    p = pieces
    for _ in range(order):
        p = p[:, 1:] * np.arange(1, p.shape[1])[None, :] / h
    return p


def product(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Slot-wise product of two sets of pieces (polynomial multiplication)."""
    return np.stack([np.convolve(a[j], b[j]) for j in range(a.shape[0])])


class Term:
    """One tensor-product operator: per-dimension pieces (slots x powers)."""

    def __init__(self, px: np.ndarray, pt: np.ndarray, dev, dtype):
        self.px, self.pt, self.dev, self.dtype = px, pt, dev, dtype
        self.bases = [torch.tensor(px[None], dtype=dtype, device=dev),
                      torch.tensor(pt[None], dtype=dtype, device=dev)]

    def times(self, other: 'Term') -> 'Term':
        return Term(product(self.px, other.px), product(self.pt, other.pt), self.dev, self.dtype)


class Rows:
    """Rows w_i sum_t k_t[i] (term_t c)(point_i); k_t a number or an (n, C)
    tensor (per row and channel)."""

    def __init__(self, interval, frac, weight, terms, coefs=None):
        self.iv, self.fr, self.w, self.terms = interval, frac, weight, terms
        self.coefs = list(coefs) if coefs is not None else [1.0] * len(terms)
        self._products = {}

    def apply(self, c):
        out = None
        for t, k in zip(self.terms, self.coefs):
            v = k * torchpoly.forward(t.bases, self.iv, self.fr, c)
            out = v if out is None else out + v
        return out * self.w[:, None]

    def apply_t(self, r, out):
        """out += R^T r."""
        rw = r * self.w[:, None]
        for t, k in zip(self.terms, self.coefs):
            torchpoly.adjoint_(t.bases, self.iv, self.fr, (k * rw).contiguous(), out)

    def diag(self, out):
        """out += diag(R^T R) (one channel, or one per channel when a
        coefficient varies by channel)."""
        n, ch = self.w.shape[0], out.shape[-1]
        w2 = (self.w ** 2)[:, None]
        for i in range(len(self.terms)):
            for j in range(i, len(self.terms)):
                key = (i, j)
                if key not in self._products:
                    self._products[key] = self.terms[i].times(self.terms[j])
                dual = (2.0 if i != j else 1.0) * self.coefs[i] * self.coefs[j] * w2
                dual = torch.as_tensor(dual).expand(n, ch).contiguous()
                torchpoly.adjoint_(self._products[key].bases, self.iv, self.fr, dual, out)


def encode(x, t, nx, nt, hx, ht, dtype):
    """(interval, frac) for points (x, t): x periodic, t open (t = T is the
    end of the last interval). NaN coordinates give a NaN fraction: the
    point is masked."""
    sx, st = x / hx, t / ht
    ix = torch.floor(torch.nan_to_num(sx)).clamp(0, nx - 1)
    it = torch.floor(torch.nan_to_num(st)).clamp(0, nt - 1)
    interval = torch.stack([ix, it], 1).to(torch.int32)
    frac = torch.stack([sx - ix, st - it], 1).to(dtype)
    return interval, frac


def gauss_points(nx, nt, hx, ht, dev, dtype):
    """4 x 4 Gauss-Legendre points per cell: (interval, frac, quadrature
    weight); exact for polynomials of degree 7 per dimension."""
    s, ws = np.polynomial.legendre.leggauss(4)
    s, ws = (s + 1) / 2, ws / 2
    i, j, a, b = np.meshgrid(np.arange(nx), np.arange(nt), np.arange(4), np.arange(4),
                             indexing='ij')
    interval = torch.tensor(np.stack([i.ravel(), j.ravel()], 1), dtype=torch.int32, device=dev)
    frac = torch.tensor(np.stack([s[a.ravel()], s[b.ravel()]], 1), dtype=dtype, device=dev)
    w = torch.tensor(hx * ht * ws[a.ravel()] * ws[b.ravel()], dtype=dtype, device=dev)
    return interval, frac, w


def pcg(normal, b, minv, tol, maxit):
    """Jacobi-preconditioned CG, one independent solve per channel; stops
    when every channel's residual is below tol * |b|. A channel with b = 0
    gets x = 0."""
    dims = tuple(range(b.dim() - 1))
    dot = lambda u, v: (u * v).sum(dims)  # noqa: E731
    ratio = lambda a, b: torch.where(b != 0, a / torch.where(b != 0, b, 1), 0)  # noqa: E731
    x = torch.zeros_like(b)
    r = b.clone()
    z = minv * r
    p = z.clone()
    rz = dot(r, z)
    bnorm = dot(b, b).sqrt()
    for it in range(1, maxit + 1):
        ap = normal(p)
        alpha = ratio(rz, dot(p, ap))
        x += alpha * p
        r -= alpha * ap
        if bool((dot(r, r).sqrt() <= tol * bnorm).all()):
            return x, it
        z = minv * r
        rz_new = dot(r, z)
        p = z + ratio(rz_new, rz) * p
        rz = rz_new
    return x, maxit


def normal_operator(rows, eps):
    """c -> sum_r R_r^T R_r c + eps c."""
    def normal(c):
        out = eps * c
        for r in rows:
            r.apply_t(r.apply(c), out)
        return out
    return normal
