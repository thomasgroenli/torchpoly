"""Space-time cubic B-spline rows over torchpoly, shared by the examples.

A field u(x, t) is cubic B-splines in x (periodic, nx cells) and t (open
uniform, nt cells, nt + 3 coefficients): coefficients of shape
(nx, nt + 3, channels), the channels being independent problems. The knot
vectors (knot_vectors) give both: torchpoly.encode locates points in them.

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


def knot_vectors(nx: int, nt: int, L: float, T: float):
    """The knot vectors of x and t.

    x: nx cells on [0, L), periodic: nx coefficients.
    t: nt cells on [0, T] and 3 more past T: nt + 3 cells and coefficients,
    the open uniform cubic's. Slot j of cell i is coefficient i + j, so t in
    [0, T) reaches coefficients 0 .. nt + 2 and never the knot vector's seam.
    t = T is the start of cell nt, where the B-splines and their first two
    derivatives equal their limits from below (slot 3, whose coefficient
    wraps to 0, is 0 there)."""
    ht = T / nt
    kx = torchpoly.KnotVector(np.linspace(0, L, nx + 1))
    kt = torchpoly.KnotVector(np.r_[np.linspace(0, T, nt + 1), T + ht * np.arange(1, 4)])
    return kx, kt


class Term:
    """One tensor-product operator: per-dimension pieces (slots x powers) on
    the knot vectors (kx, kt)."""

    def __init__(self, px: np.ndarray, pt: np.ndarray, knots, dev, dtype):
        self.px, self.pt, self.knots, self.dev, self.dtype = px, pt, knots, dev, dtype
        self.bases = [torchpoly.Basis(torch.tensor(px[None], dtype=dtype, device=dev), knots[0]),
                      torchpoly.Basis(torch.tensor(pt[None], dtype=dtype, device=dev), knots[1])]

    def times(self, other: 'Term') -> 'Term':
        return Term(product(self.px, other.px), product(self.pt, other.pt), self.knots,
                    self.dev, self.dtype)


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
    """Preconditioned CG, one independent solve per channel; stops when every
    channel's residual is below tol * |b|. A channel with b = 0 gets x = 0.
    minv: the Jacobi preconditioner's inverse diagonal, or a function r -> M^-1 r."""
    precond = minv if callable(minv) else (lambda r: minv * r)
    dims = tuple(range(b.dim() - 1))
    dot = lambda u, v: (u * v).sum(dims)  # noqa: E731
    ratio = lambda a, b: torch.where(b != 0, a / torch.where(b != 0, b, 1), 0)  # noqa: E731
    x = torch.zeros_like(b)
    r = b.clone()
    z = precond(r)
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
        z = precond(r)
        rz_new = dot(r, z)
        p = z + ratio(rz_new, rz) * p
        rz = rz_new
    return x, maxit


def pcg_graph(normal, b, minv, tol, maxit, every=10):
    """pcg with its iteration captured once as a CUDA graph and replayed, so
    an iteration makes one launch and no host sync. The stopping test runs on
    the host every `every` iterations; in between, a channel whose residual is
    below tol * |b| stops changing (inside the graph), so x is pcg's for one
    channel, and for several each channel stops at its own convergence (pcg
    runs all until the last). The iteration count is the largest channel's.
    normal must not sync with the host, and must read only tensors that stay
    put while the graph is replayed (a linearization's); so must a callable minv."""
    precond = minv if callable(minv) else (lambda r: minv * r)
    dims = tuple(range(b.dim() - 1))
    dot = lambda u, v: (u * v).sum(dims)  # noqa: E731
    ratio = lambda a, b: torch.where(b != 0, a / torch.where(b != 0, b, 1), 0)  # noqa: E731
    x = torch.zeros_like(b)
    r = b.clone()
    z = precond(r)
    p = z.clone()
    rz = dot(r, z)
    thresh = tol * dot(b, b).sqrt()
    active = dot(r, r).sqrt() > thresh
    its = torch.zeros_like(rz, dtype=torch.int32)

    def step():
        ap = normal(p)
        alpha = torch.where(active, ratio(rz, dot(p, ap)), 0)
        x.add_(alpha * p)
        r.sub_(alpha * ap)
        its.add_(active.to(torch.int32))
        z.copy_(precond(r))
        rz_new = dot(r, z)
        p.copy_(torch.where(active, z + ratio(rz_new, rz) * p, p))
        rz.copy_(torch.where(active, rz_new, rz))
        active.logical_and_(dot(r, r).sqrt() > thresh)

    # Warm up on a side stream (real iterations), then capture one; all on
    # b's device as the current one (capture and launches follow it).
    with torch.cuda.device(b.device):
        return _replay(step, active, its, x, b, maxit, every)


def _replay(step, active, its, x, b, maxit, every):
    side = torch.cuda.Stream(b.device)
    side.wait_stream(torch.cuda.current_stream(b.device))
    done = 0
    with torch.cuda.stream(side):
        for _ in range(min(2, maxit)):
            step()
            done += 1
    torch.cuda.current_stream(b.device).wait_stream(side)
    if done < maxit:
        graph = torch.cuda.CUDAGraph()
        # normal may run autograd graphs built on another stream (torch.func.vjp
        # at the linearization): let their nodes run on the capturing stream.
        torch.autograd.graph.set_override_stale_capture_stream(True)
        try:
            with torch.cuda.graph(graph):
                step()
        finally:
            torch.autograd.graph.set_override_stale_capture_stream(False)
        while done < maxit:
            if done % every == 0 and not bool(active.any()):
                break
            graph.replay()
            done += 1
        del graph
    return x, int(its.max())


def normal_operator(rows, eps):
    """c -> sum_r R_r^T R_r c + eps c."""
    def normal(c):
        out = eps * c
        for r in rows:
            r.apply_t(r.apply(c), out)
        return out
    return normal
