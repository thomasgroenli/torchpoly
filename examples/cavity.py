"""Lid-driven cavity: steady Navier-Stokes by least squares on B-splines.

The classic benchmark: the unit square's lid (y = 1) slides at u = 1, the
other walls are at rest, and the steady flow at Reynolds number Re is
compared with Ghia, Ghia & Shin (1982). In velocity-vorticity-pressure form
(first order; P = Re p, the pressure scaled),

    momentum   omega_y + P_x + Re (u u_x + v u_y) = 0
               P_y - omega_x + Re (u v_x + v v_y) = 0
    vorticity  omega - v_x + u_y = 0
    mass       u_x + v_y = 0,

with u = 1 on the lid and u = v = 0 on the other walls. u, v, omega and P
are cubic B-splines on n x n cells graded towards the walls, where the
boundary layers and the lid's corners are: every interval has its own
polynomial pieces, one coefficient row per interval (a torchpoly basis of
period n). They are fitted by least squares over rows at 4 x 4 Gauss points
per cell, weighted by the quadrature, the momentum rows by Re^-1/2 and the
mass rows by 10; plus wall rows at 4 Gauss points per wall cell, weighted
by sqrt(10 / cell width), and one row pinning P at the centre. (Unit
momentum weights need about four times the CG iterations; a unit mass
weight loses mass and weakens the vortex.)

The momentum rows are nonlinear. Gauss-Newton linearizes them at the
current state, solves each step by Jacobi-preconditioned CG to 1e-6 and
backtracks per scenario (Armijo). Re = 100, 400 and 1000 are the channels of
one solve, continued from zero at Re = 100 through 200, 400 and 700 to each
target. The state is (n + 3, n + 3, 4 fields x 3 scenarios), so one
torchpoly call per derivative (value, d/dx, d/dy) and set of points
evaluates or scatters every field of every scenario; the Jacobi diagonal
comes from adjoints of the pieces multiplied pairwise.

Compared with Ghia's tables: u on the vertical centreline, v on the
horizontal one, and the primary vortex, from the stream function (fitted by
least squares to psi_y = u, psi_x = -v, psi = 0 on the walls). A grid study
repeats the solve on coarser graded grids and on uniform ones. The whole run
takes about 9 minutes on an RTX 3090, under 3 of them for the n = 96 solve.

    python examples/cavity.py --device cuda:0 --out cavity
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch

import torchpoly
from spacetime import normal_operator, pcg

U, V, W, P = range(4)
RE = (100.0, 400.0, 1000.0)
STAGES = (100.0, 200.0, 400.0, 700.0, 1000.0)       # continuation: min(target, stage)

# Ghia, Ghia & Shin, J. Comput. Phys. 48 (1982) 387-411. Table I: u on the
# vertical line through the centre; Table II: v on the horizontal line.
GHIA_Y = [1.0000, 0.9766, 0.9688, 0.9609, 0.9531, 0.8516, 0.7344, 0.6172, 0.5000, 0.4531,
          0.2813, 0.1719, 0.1016, 0.0703, 0.0625, 0.0547, 0.0000]
GHIA_U = {
    100: [1.00000, 0.84123, 0.78871, 0.73722, 0.68717, 0.23151, 0.00332, -0.13641, -0.20581,
          -0.21090, -0.15662, -0.10150, -0.06434, -0.04775, -0.04192, -0.03717, 0.00000],
    400: [1.00000, 0.75837, 0.68439, 0.61756, 0.55892, 0.29093, 0.16256, 0.02135, -0.11477,
          -0.17119, -0.32726, -0.24299, -0.14612, -0.10338, -0.09266, -0.08186, 0.00000],
    1000: [1.00000, 0.65928, 0.57492, 0.51117, 0.46604, 0.33304, 0.18719, 0.05702, -0.06080,
           -0.10648, -0.27805, -0.38289, -0.29730, -0.22220, -0.20196, -0.18109, 0.00000],
}
GHIA_X = [1.0000, 0.9688, 0.9609, 0.9531, 0.9453, 0.9063, 0.8594, 0.8047, 0.5000, 0.2344,
          0.2266, 0.1563, 0.0938, 0.0781, 0.0703, 0.0625, 0.0000]
GHIA_V = {
    100: [0.00000, -0.05906, -0.07391, -0.08864, -0.10313, -0.16914, -0.22445, -0.24533, 0.05454,
          0.17527, 0.17507, 0.16077, 0.12317, 0.10890, 0.10091, 0.09233, 0.00000],
    400: [0.00000, -0.12146, -0.15663, -0.19254, -0.22847, -0.23827, -0.44993, -0.38598, 0.05186,
          0.30174, 0.30203, 0.28124, 0.22965, 0.20920, 0.19713, 0.18360, 0.00000],
    1000: [0.00000, -0.21388, -0.27669, -0.33714, -0.39188, -0.51550, -0.42665, -0.31966, 0.02526,
           0.32235, 0.33075, 0.37095, 0.32627, 0.30353, 0.29012, 0.27485, 0.00000],
}
# Table II at Re = 400, x = 0.9063 (-0.23827) breaks the profile between
# -0.22847 and -0.44993, a known misprint: left out of the error statistics.
GHIA_MISPRINT = (400, GHIA_X.index(0.9063))
# The primary vortex: stream function minimum and its position.
GHIA_VORTEX = {100: (-0.103423, 0.6172, 0.7344), 400: (-0.113909, 0.5547, 0.6055),
               1000: (-0.117929, 0.5313, 0.5625)}


class Grid:
    """Cubic B-splines on [0, 1] over n cells with edges graded towards the
    ends, x = xi - (a / 2 pi) sin(2 pi xi) for uniform xi (a = 0: uniform;
    the end cells are (1 - a) / (1 + a) as wide as the middle ones). Knots
    continue past the ends mirrored; n + 3 coefficients. Each interval has
    its own pieces: slot j of interval i is the B-spline of coefficient
    i + j, a cubic in the fraction across the interval.

    The knot vector (kv) is the edges and 3 mirrored cells past x = 1: n + 3
    intervals and coefficients. x in [0, 1) never reaches its seam; x = 1 is
    the start of cell n, where the B-splines and their first derivatives
    equal their limits from below (slot 3, whose coefficient wraps to 0, is
    0 there)."""

    def __init__(self, n, a, dev, dtype):
        xi = np.linspace(0, 1, n + 1)
        x = xi - a / (2 * math.pi) * np.sin(2 * math.pi * xi)
        x[0], x[-1] = 0.0, 1.0
        self.n, self.edges, self.widths = n, x, np.diff(x)
        # Mirrored past the ends: 3 knots before 0, 6 past 1 (the pieces of
        # the 3 cells past 1 need 3 more).
        knots = np.concatenate([-x[3:0:-1], x, 2 - x[-2:-8:-1]])
        self.kv = torchpoly.KnotVector(knots[3:n + 7])
        cells = np.diff(knots[3:n + 7])                         # the n + 3 intervals
        # The four B-splines nonzero on each interval at four fractions (de
        # Boor's recursion), then interpolated as cubics in the fraction.
        f = np.array([0.0, 1 / 3, 2 / 3, 1.0])
        span = np.arange(n + 3)[:, None] + 3
        xs = knots[3:n + 6, None] + f[None, :] * cells[:, None]
        self.cells = cells
        N = [np.ones_like(xs)] + [np.zeros_like(xs)] * 3
        left, right = [None] * 4, [None] * 4
        for j in range(1, 4):
            left[j], right[j] = xs - knots[span + 1 - j], knots[span + j] - xs
            saved = np.zeros_like(xs)
            for r in range(j):
                temp = N[r] / (right[r + 1] + left[j - r])
                N[r] = saved + right[r + 1] * temp
                saved = left[j - r] * temp
            N[j] = saved
        values = np.stack(N, 1)                                   # (interval, slot, fraction)
        vander = np.vander(f, 4, increasing=True)
        self.pieces = np.linalg.solve(vander[None, None], values[..., None])[..., 0]

    def derivative(self):
        """The pieces' derivative in x: per interval, d/df over its width."""
        return self.pieces[..., 1:] * np.arange(1, 4) / self.cells[:, None, None]


def multiply(a, b):
    """Per row and slot, the product of two sets of pieces (polynomials)."""
    out = np.zeros(a.shape[:-1] + (a.shape[-1] + b.shape[-1] - 1,))
    for k in range(a.shape[-1]):
        out[..., k:k + b.shape[-1]] += a[..., k:k + 1] * b
    return out


class Term:
    """One tensor-product operator: pieces (rows, slots, powers) in x and y,
    on the knot vector kv in both."""

    def __init__(self, px, py, kv, dev, dtype):
        self.px, self.py, self.kv, self.dev, self.dtype = px, py, kv, dev, dtype
        self.bases = [torchpoly.Basis(torch.tensor(px, dtype=dtype, device=dev), kv),
                      torchpoly.Basis(torch.tensor(py, dtype=dtype, device=dev), kv)]

    def times(self, other):
        return Term(multiply(self.px, other.px), multiply(self.py, other.py), self.kv,
                    self.dev, self.dtype)


class System:
    """Rows at one set of points over a stacked state c (nx + 3, ny + 3, F, C):

        R(c)[i, e] = sum_t sum_f K_t[i, e, f] (term_t c[..., f, :])(point_i) - target[i, e]

    for equations e, K_t of shape (n, E, F, C) with the row weights folded in
    (per row and scenario, so a linearization's state goes in K). Each term
    is one torchpoly call over all F x C channels."""

    def __init__(self, interval, frac, terms: dict[str, Term], K, target=None):
        self.iv, self.fr, self.terms, self.K, self.target = interval, frac, terms, K, target

    def values(self, c, names=None):
        """{term: (n, F, C)}: every field's term at the points."""
        flat = c.flatten(-2)
        return {t: torchpoly.forward(self.terms[t].bases, self.iv, self.fr, flat)
                .view(-1, *c.shape[-2:]) for t in (names or self.K)}

    def apply(self, c):
        vals = self.values(c)
        return sum((K * vals[t][:, None]).sum(2) for t, K in self.K.items())

    def residuals(self, c):
        r = self.apply(c)
        return r if self.target is None else r - self.target

    def apply_t(self, r, out):
        """out += R^T r, r of shape (n, E, C)."""
        flat = out.flatten(-2)
        for t, K in self.K.items():
            dual = (K * r[:, :, None]).sum(1)
            torchpoly.adjoint_(self.terms[t].bases, self.iv, self.fr, dual.flatten(1), flat)

    def diag(self, out):
        """out += diag(R^T R), per field and scenario: the coefficients of each
        pair of terms on a field, with the terms' pieces multiplied slot by slot."""
        flat = out.flatten(-2)
        names = list(self.K)
        for i, t in enumerate(names):
            for t2 in names[i:]:
                dual = (self.K[t] * self.K[t2]).sum(1) * (1.0 if t2 == t else 2.0)
                prod = self.terms[t].times(self.terms[t2])
                torchpoly.adjoint_(prod.bases, self.iv, self.fr, dual.flatten(1), flat)


def coefficients(n, E, F, C, equations, like):
    """{term: K (n, E, F, C)} from equations [(weight (n,), [(field, term, coef)])],
    coef a number, a (C,) or an (n, C) tensor."""
    K = {}
    for e, (w, entries) in enumerate(equations):
        for f, t, k in entries:
            if t not in K:
                K[t] = torch.zeros(n, E, F, C, dtype=like.dtype, device=like.device)
            K[t][:, e, f] += w[:, None] * k
    return K


class Cavity:
    """The cavity's spline model, rows, Gauss-Newton and diagnostics; one
    scenario per Reynolds number."""

    def __init__(self, dev, dtype, re, n=96, grading=0.7, wall=10.0, momentum=0.5, mass=10.0):
        self.dev, self.dtype, self.n, self.C = dev, dtype, n, len(re)
        self.momentum, self.mass = momentum, mass
        g = self.grid = Grid(n, grading, dev, dtype)
        B, B1 = g.pieces, g.derivative()
        self.terms = dict(val=Term(B, B, g.kv, dev, dtype), dx=Term(B1, B, g.kv, dev, dtype),
                          dy=Term(B, B1, g.kv, dev, dtype))
        self.shape = (n + 3, n + 3, 4, self.C)
        tt = lambda v: torch.tensor(v, dtype=dtype, device=dev)  # noqa: E731

        # 4 x 4 Gauss points per cell.
        s, ws = np.polynomial.legendre.leggauss(4)
        s, ws = (s + 1) / 2, ws / 2
        i, j, a, b = (m.ravel() for m in np.meshgrid(np.arange(n), np.arange(n), np.arange(4),
                                                     np.arange(4), indexing='ij'))
        self.q_iv = torch.tensor(np.stack([i, j], 1), dtype=torch.int32, device=dev)
        self.q_fr = tt(np.stack([s[a], s[b]], 1))
        self.q_sw = tt(np.sqrt(g.widths[i] * g.widths[j] * ws[a] * ws[b]))

        # Walls: 4 Gauss points per wall cell, weighted by wall / (cell width).
        along = (g.edges[:-1, None] + s[None, :] * g.widths[:, None]).ravel()
        zero, one = np.zeros_like(along), np.ones_like(along)
        bx = np.concatenate([along, along, zero, one])          # bottom, lid, left, right
        by = np.concatenate([zero, one, along, along])
        self.w_iv, self.w_fr = self.encode(tt(bx), tt(by))
        self.w_sw = tt(np.tile(np.sqrt(wall * np.tile(ws, n)), 4))
        lid = tt(np.concatenate([zero, one, zero, zero]))
        # Wall rows, then the pressure pin at the centre.
        p_iv, p_fr = self.encode(tt([0.5]), tt([0.5]))
        iv, fr = torch.cat([self.w_iv, p_iv]), torch.cat([self.w_fr, p_fr])
        nb = len(iv)
        bw = torch.cat([self.w_sw, tt([0.0])])
        pin = torch.cat([torch.zeros_like(self.w_sw), tt([1.0])])
        K = coefficients(nb, 3, 4, self.C, [(bw, [(U, 'val', 1.0)]), (bw, [(V, 'val', 1.0)]),
                                            (pin, [(P, 'val', 1.0)])], bw)
        target = torch.zeros(nb, 3, self.C, dtype=dtype, device=dev)
        target[:-1, 0] = (self.w_sw * lid)[:, None]
        self.boundary = System(iv, fr, self.terms, K, target)
        self.sizes = dict(cells=n, grading=grading, unknowns_per_scenario=4 * (n + 3) ** 2,
                          scenarios=self.C, interior_rows=4 * len(self.q_sw),
                          wall_rows=2 * (nb - 1), smallest_cell=float(g.widths.min()),
                          largest_cell=float(g.widths.max()))

    def encode(self, x, y):
        return torchpoly.encode([self.grid.kv] * 2, torch.stack([x, y], 1))

    def zeros(self, fields=4):
        return torch.zeros(*self.shape[:2], fields, self.C, dtype=self.dtype, device=self.dev)

    def interior(self, c, re):
        """At the Gauss points: the residuals (n, 4, C) of the momentum
        (nonlinear), vorticity and mass equations, and their linearization."""
        vals = System(self.q_iv, self.q_fr, self.terms, {}).values(c, ('val', 'dx', 'dy'))
        (u, v, w, _), (ux, vx, wx, px), (uy, vy, wy, py) = (
            vals[t].unbind(1) for t in ('val', 'dx', 'dy'))
        a = re ** -self.momentum
        ar, sw, m = a * re, self.q_sw, self.mass
        r = torch.stack([a * (wy + px + re * (u * ux + v * uy)),
                         a * (py - wx + re * (u * vx + v * vy)),
                         w - vx + uy,
                         m * (ux + vy)], 1) * sw[:, None, None]
        K = coefficients(len(sw), 4, 4, self.C, [
            (sw, [(U, 'val', ar * ux), (U, 'dx', ar * u), (U, 'dy', ar * v), (V, 'val', ar * uy),
                  (W, 'dy', a), (P, 'dx', a)]),
            (sw, [(U, 'val', ar * vx), (V, 'val', ar * vy), (V, 'dx', ar * u), (V, 'dy', ar * v),
                  (W, 'dx', -a), (P, 'dy', a)]),
            (sw, [(W, 'val', 1.0), (V, 'dx', -1.0), (U, 'dy', 1.0)]),
            (sw, [(U, 'dx', m), (V, 'dy', m)])], sw)
        return r, System(self.q_iv, self.q_fr, self.terms, K)

    def evaluate(self, c, re):
        """Residuals (interior, boundary), the linearization at c, and the
        objective per scenario."""
        ri, jac = self.interior(c, re)
        rb = self.boundary.residuals(c)
        return ri, rb, jac, 0.5 * (ri.square().sum((0, 1)) + rb.square().sum((0, 1)))

    def gradient(self, ri, rb, jac):
        g = self.zeros()
        jac.apply_t(ri, g)
        self.boundary.apply_t(rb, g)
        return g

    def gauss_newton(self, c, re, max_steps=30, rtol=1e-5, cg_tol=1e-6):
        """Gauss-Newton with an Armijo line search per scenario; a scenario
        stops (and is frozen) once a step decreases its objective by less than
        rtol relative, or the line search finds no decrease."""
        ri, rb, jac, obj = self.evaluate(c, re)
        active = torch.ones(self.C, dtype=torch.bool, device=self.dev)
        history = []
        for _ in range(max_steps):
            g = torch.where(active, self.gradient(ri, rb, jac), 0.0)
            diag = self.zeros()
            jac.diag(diag)
            self.boundary.diag(diag)
            eps = 1e-12 * float(diag.max())
            d, its = pcg(normal_operator([jac, self.boundary], eps), -g, 1 / (diag + eps), cg_tol,
                         50000)
            slope = (g * d).sum(dim=(0, 1, 2))
            alpha = torch.ones(self.C, dtype=self.dtype, device=self.dev)
            done = ~active
            c_next = c.clone()
            for _ in range(30):
                cand = c + alpha * d
                ok = (self.evaluate(cand, re)[3] <= obj + 1e-4 * alpha * slope) & ~done
                c_next[..., ok] = cand[..., ok]
                done |= ok
                if bool(done.all()):
                    break
                alpha = torch.where(done, alpha, alpha / 2)
            stalled = active & ~done
            c = c_next
            ri, rb, jac, obj_new = self.evaluate(c, re)
            active &= ~stalled & ((obj - obj_new) > rtol * obj)
            obj = obj_new
            history.append(dict(objective=obj.tolist(), cg=its, alpha=alpha.tolist()))
            if not bool(active.any()):
                break
        return c, history

    def at(self, state, x, y, field=0):
        """A field at points (x, y): (points, C)."""
        x, y = torch.broadcast_tensors(torch.as_tensor(x, dtype=self.dtype, device=self.dev),
                                       torch.as_tensor(y, dtype=self.dtype, device=self.dev))
        iv, fr = self.encode(x.ravel(), y.ravel())
        out = torchpoly.forward(self.terms['val'].bases, iv, fr, state.flatten(-2))
        return out.view(-1, *state.shape[-2:])[:, field]

    def streamfunction(self, c):
        """psi (n + 3, n + 3, 1, C) by least squares: psi_y = u, psi_x = -v at
        the Gauss points, psi = 0 on the walls."""
        vals = System(self.q_iv, self.q_fr, self.terms, {}).values(c, ('val',))['val']
        sw, C = self.q_sw, self.C
        rows = System(self.q_iv, self.q_fr, self.terms,
                      coefficients(len(sw), 2, 1, C, [(sw, [(0, 'dy', 1.0)]),
                                                      (sw, [(0, 'dx', 1.0)])], sw),
                      torch.stack([vals[:, U], -vals[:, V]], 1) * sw[:, None, None])
        walls = System(self.w_iv, self.w_fr, self.terms,
                       coefficients(len(self.w_sw), 1, 1, C, [(self.w_sw, [(0, 'val', 1.0)])],
                                    sw))
        b = self.zeros(1)
        rows.apply_t(rows.target, b)
        diag = self.zeros(1)
        rows.diag(diag)
        walls.diag(diag)
        eps = 1e-12 * float(diag.max())
        return pcg(normal_operator([rows, walls], eps), b, 1 / (diag + eps), 1e-10, 50000)[0]


def sync(dev):
    if dev.type == 'cuda':
        torch.cuda.synchronize(dev)


def solve(dev, dtype, n, grading, log=False):
    """Every scenario from zero, by continuation in Re."""
    cav = Cavity(dev, dtype, RE, n, grading)
    c, history = cav.zeros(), []
    sync(dev)
    t0 = time.perf_counter()
    for stage in STAGES:
        re = torch.tensor([min(r, stage) for r in RE], dtype=dtype, device=dev)
        c, hist = cav.gauss_newton(c, re)
        history += [dict(h, stage=stage) for h in hist]
        if log:
            print(f'   Re <= {stage:4g}: {len(hist):2d} Gauss-Newton steps, '
                  f'{sum(h["cg"] for h in hist):6d} CG iterations, objective '
                  f'{np.round(hist[-1]["objective"], 4).tolist()}', flush=True)
    sync(dev)
    return cav, c, history, time.perf_counter() - t0


def centrelines(cav, c):
    """u(0.5, y) at Ghia's y and v(x, 0.5) at Ghia's x: (17, C) each."""
    return (cav.at(c, 0.5, GHIA_Y, U).cpu().numpy(), cav.at(c, GHIA_X, 0.5, V).cpu().numpy())


def compare(u, v):
    """Per Re: differences from Ghia's tables (the misprint left out)."""
    out = {}
    for j, re in enumerate(RE):
        du = u[:, j] - np.array(GHIA_U[int(re)])
        dv = v[:, j] - np.array(GHIA_V[int(re)])
        if int(re) == GHIA_MISPRINT[0]:
            dv = np.delete(dv, GHIA_MISPRINT[1])
        d = np.concatenate([du, dv])
        out[int(re)] = dict(u_max=float(np.abs(du).max()), v_max=float(np.abs(dv).max()),
                            max=float(np.abs(d).max()), rms=float(np.sqrt((d ** 2).mean())))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--dtype', choices=('float32', 'float64'), default='float64')
    ap.add_argument('--out', default='cavity')
    ap.add_argument('--n', type=int, default=96, help='cells per side')
    ap.add_argument('--grading', type=float, default=0.7,
                    help='0 uniform; the end cells (1 - a) / (1 + a) as wide as the middle ones')
    ap.add_argument('--study', type=int, nargs='*', default=[32, 48, 64],
                    help='coarser grids for the grid study, graded and uniform')
    args = ap.parse_args()
    dev, dtype = torch.device(args.device), getattr(torch, args.dtype)
    os.makedirs(args.out, exist_ok=True)

    # --- The solve ---------------------------------------------------------
    print(f'Re = {RE} as the channels of one solve, {args.dtype} on {dev}')
    cav, c, history, seconds = solve(dev, dtype, args.n, args.grading, log=True)
    print(f'{cav.sizes}\n{seconds:.1f} s, {len(history)} Gauss-Newton steps, '
          f'{sum(h["cg"] for h in history)} CG iterations')
    u, v = centrelines(cav, c)
    errors = compare(u, v)
    report = dict(sizes=cav.sizes, seconds=seconds, history=history, errors=errors,
                  centrelines=dict(y=GHIA_Y, u=u.T.tolist(), x=GHIA_X, v=v.T.tolist()))
    for re, e in errors.items():
        print(f'Re {re:4d}: max |computed - Ghia| u {e["u_max"]:.4f}, v {e["v_max"]:.4f}; '
              f'rms {e["rms"]:.4f}')
    re, k = GHIA_MISPRINT
    print(f'Ghia v at Re {re}, x = {GHIA_X[k]}: {GHIA_V[re][k]:.5f} (misprint); computed '
          f'{v[k, RE.index(re)]:.5f}, between the neighbours {GHIA_V[re][k - 1]:.5f} and '
          f'{GHIA_V[re][k + 1]:.5f}')

    # --- The primary vortex, from the stream function -----------------------
    psi = cav.streamfunction(c)
    g = torch.linspace(0, 1, 1001, dtype=dtype, device=dev)
    GX, GY = torch.meshgrid(g, g, indexing='ij')
    ps = cav.at(psi, GX, GY).view(len(g), len(g), -1)
    report['vortex'] = {}
    for j, re in enumerate(RE):
        k = int(ps[..., j].argmin())
        val, x, y = float(ps[..., j].min()), float(g[k // len(g)]), float(g[k % len(g)])
        gv = GHIA_VORTEX[int(re)]
        report['vortex'][int(re)] = dict(psi=val, x=x, y=y, ghia=gv)
        print(f'Re {re:4g}: primary vortex psi {val:.5f} at ({x:.4f}, {y:.4f}); '
              f'Ghia {gv[0]:.5f} at ({gv[1]:.4f}, {gv[2]:.4f})')

    # --- Autograd's gradient of the objective (forward's backward is the
    # adjoint) against the Gauss-Newton gradient J^T r, away from the optimum.
    re = torch.tensor(RE, dtype=dtype, device=dev)
    c_check = c + 0.01 * torch.randn(c.shape, dtype=dtype, device=dev,
                                     generator=torch.Generator(dev).manual_seed(0))
    cg_ = c_check.clone().requires_grad_(True)
    ri, _ = cav.interior(cg_, re)
    rb = cav.boundary.residuals(cg_)
    (0.5 * (ri.square().sum() + rb.square().sum())).backward()
    with torch.no_grad():
        gn = cav.gradient(*cav.evaluate(c_check, re)[:3])
        report['autograd_check'] = float((cg_.grad - gn).norm() / gn.norm())
    print('autograd gradient vs J^T r (relative):', report['autograd_check'])

    # --- Grid study: coarser graded grids, and uniform ones -----------------
    report['grid_study'] = []
    for grading in (args.grading, 0.0):
        for n in sorted(set(args.study + ([args.n] if grading == 0 else []))):
            sub, cs, hist, secs = solve(dev, dtype, n, grading)
            su, sv = centrelines(sub, cs)
            row = dict(n=n, grading=grading, seconds=secs, gauss_newton=len(hist),
                       cg=sum(h['cg'] for h in hist), errors=compare(su, sv),
                       change_to_finest=float(max(np.abs(su - u).max(), np.abs(sv - v).max())))
            report['grid_study'].append(row)
            print(f'n = {n:3d}, grading {grading:g}: {secs:6.1f} s; max |computed - Ghia| '
                  + ', '.join(f'Re {r} {e["max"]:.4f}' for r, e in row['errors'].items())
                  + f'; max change to n = {args.n} graded {row["change_to_finest"]:.4f}',
                  flush=True)
    report['grid_study'].append(dict(n=args.n, grading=args.grading, seconds=seconds,
                                     gauss_newton=len(history),
                                     cg=sum(h['cg'] for h in history), errors=errors,
                                     change_to_finest=0.0))

    with open(os.path.join(args.out, 'report.json'), 'w') as fh:
        json.dump(report, fh, indent=1)
    plot(cav, c, psi, report, args.out)


def plot(cav, c, psi, report, out):
    """Stream lines over vorticity per Re, the Gauss-Newton history, the
    centrelines against Ghia, the differences and the grid study."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    from matplotlib.lines import Line2D

    ink, ink2, rule = '#191919', '#666666', '#d9d9d9'
    color = {100: '#257de0', 400: '#f47230', 1000: '#00b894'}
    plt.rcParams.update({'text.color': ink, 'axes.labelcolor': ink, 'axes.edgecolor': '#b3b3b3',
                         'xtick.color': ink2, 'ytick.color': ink2, 'axes.titlesize': 11,
                         'axes.titlecolor': ink, 'axes.grid': True, 'grid.color': rule,
                         'grid.linewidth': 0.6, 'legend.frameon': False, 'font.size': 9.5,
                         'contour.negative_linestyle': 'solid'})
    g = torch.linspace(0, 1, 257, dtype=cav.dtype, device=cav.dev)
    GX, GY = torch.meshgrid(g, g, indexing='ij')
    ps = cav.at(psi, GX, GY).view(len(g), len(g), -1).cpu().numpy()
    om = cav.at(c, GX, GY, W).view(len(g), len(g), -1).cpu().numpy()
    gn = g.cpu().numpy()
    fig, axs = plt.subplots(2, 4, figsize=(21, 10), constrained_layout=True)

    # Stream function levels as in Ghia et al.: the primary vortex (solid) and
    # the counter-rotating corner eddies (dashed).
    neg = [-0.1175, -0.115, -0.11, -0.1, -0.09, -0.07, -0.05, -0.03, -0.01, -1e-4, -1e-5]
    pos = [1e-8, 1e-7, 1e-6, 1e-5, 5e-5, 1e-4, 2.5e-4, 5e-4, 1e-3, 1.5e-3, 3e-3]
    for j, re in enumerate(RE):
        ax = axs[0, j]
        im = ax.imshow(om[..., j].T, origin='lower', extent=[0, 1, 0, 1], cmap='RdBu_r',
                       vmin=-5, vmax=5, interpolation='bilinear')
        ax.contour(gn, gn, ps[..., j].T, levels=neg, colors=ink, linewidths=0.7)
        ax.contour(gn, gn, ps[..., j].T, levels=pos, colors=ink, linewidths=0.7,
                   linestyles='--')
        vx = report['vortex'][int(re)]
        ax.plot(vx['x'], vx['y'], 'o', ms=5, color=ink)
        ax.set(title=f'Re = {re:g}: stream lines over vorticity\nprimary vortex psi '
                     f'{vx["psi"]:.4f} at ({vx["x"]:.3f}, {vx["y"]:.3f}); Ghia {vx["ghia"][0]:.4f}',
               xlabel='x', ylabel='y', aspect='equal')
        ax.grid(False)
    fig.colorbar(im, ax=axs[0, :3], shrink=0.75, label='vorticity v_x - u_y (clipped at 5)')

    ax = axs[0, 3]
    obj = np.array([h['objective'] for h in report['history']])
    stage = np.array([h['stage'] for h in report['history']])
    steps = np.arange(1, len(obj) + 1)
    for j, re in enumerate(RE):
        ax.semilogy(steps, obj[:, j], 'o-', ms=4, lw=2, color=color[int(re)], label=f'Re {re:g}')
    for s in STAGES[1:]:
        k = int(np.argmax(stage == s))
        ax.axvline(steps[k] - 0.5, color=ink2, lw=0.6)
        ax.text(steps[k] - 0.3, obj.max(), f'Re <= {s:g}', fontsize=8, color=ink2, va='top')
    ax.set(title='Gauss-Newton objective per step (continuation in Re)', xlabel='step',
           ylabel='objective')
    ax.legend(loc='center right')

    cl = report['centrelines']
    yy = torch.linspace(0, 1, 401, dtype=cav.dtype, device=cav.dev)
    uu = cav.at(c, 0.5, yy, U).cpu().numpy()
    vv = cav.at(c, yy, 0.5, V).cpu().numpy()
    yy = yy.cpu().numpy()
    ghia = Line2D([], [], ls='none', marker='o', mfc='none', mec=ink2, ms=6,
                  label='Ghia et al. (1982)')
    ax = axs[1, 0]
    for j, re in enumerate(RE):
        ax.plot(uu[:, j], yy, lw=2, color=color[int(re)], label=f'Re {re:g}')
        ax.plot(GHIA_U[int(re)], GHIA_Y, 'o', mfc='none', mec=color[int(re)], mew=1.4, ms=6)
    ax.set(title='u on the vertical centreline x = 0.5', xlabel='u', ylabel='y')
    ax.legend(handles=ax.get_legend_handles_labels()[0] + [ghia], loc='lower right')

    ax = axs[1, 1]
    re_m, k_m = GHIA_MISPRINT
    for j, re in enumerate(RE):
        gv, gx = np.array(GHIA_V[int(re)]), np.array(GHIA_X)
        if int(re) == re_m:
            gv, gx = np.delete(gv, k_m), np.delete(gx, k_m)
        ax.plot(yy, vv[:, j], lw=2, color=color[int(re)], label=f'Re {re:g}')
        ax.plot(gx, gv, 'o', mfc='none', mec=color[int(re)], mew=1.4, ms=6)
    ax.plot(GHIA_X[k_m], GHIA_V[re_m][k_m], 'x', color=ink, ms=8, mew=1.5)
    ax.annotate(f'Ghia, Re {re_m}: {GHIA_V[re_m][k_m]} at x = {GHIA_X[k_m]}\n'
                '(misprint; left out of the differences)',
                (GHIA_X[k_m], GHIA_V[re_m][k_m]), xytext=(0.3, -0.53), fontsize=8, color=ink,
                arrowprops=dict(arrowstyle='-', color=ink2, lw=0.8))
    ax.set(title='v on the horizontal centreline y = 0.5', xlabel='x', ylabel='v',
           ylim=(-0.6, 0.45))
    ax.legend(handles=ax.get_legend_handles_labels()[0] + [ghia], loc='lower left')

    ax = axs[1, 2]
    big = 0.0
    for j, re in enumerate(RE):
        du = np.array(cl['u'][j]) - np.array(GHIA_U[int(re)])
        dv, xs = np.array(cl['v'][j]) - np.array(GHIA_V[int(re)]), np.array(GHIA_X)
        if int(re) == re_m:
            dv, xs = np.delete(dv, k_m), np.delete(xs, k_m)
        big = max(big, np.abs(du).max(), np.abs(dv).max())
        ax.plot(GHIA_Y, du, 'o', ms=6, color=color[int(re)], label=f'Re {re:g}')
        ax.plot(xs, dv, 's', ms=6, mfc='none', mec=color[int(re)], mew=1.4)
    ax.axhline(0, color=ink2, lw=0.8)
    ax.set(title='computed - Ghia at the tabulated points', xlabel='position on the centreline',
           ylabel='difference', ylim=(-1.15 * big, 1.6 * big))
    ax.legend(handles=ax.get_legend_handles_labels()[0] + [
        Line2D([], [], ls='none', marker='o', color=ink2, label='u(0.5, y), at y'),
        Line2D([], [], ls='none', marker='s', mfc='none', mec=ink2, label='v(x, 0.5), at x')],
        loc='upper left', ncol=3, fontsize=8)

    ax = axs[1, 3]
    grading = cav.sizes['grading']
    for a, ls, mk in ((grading, '-', 'o'), (0.0, '--', 's')):
        sel = sorted((r for r in report['grid_study'] if r['grading'] == a), key=lambda r: r['n'])
        for re in RE:
            ax.loglog([r['n'] for r in sel], [r['errors'][int(re)]['max'] for r in sel], ls,
                      marker=mk, ms=6, lw=2, color=color[int(re)],
                      mfc='none' if a == 0 else color[int(re)])
    ns = sorted({r['n'] for r in report['grid_study']})
    ax.set(title='grid study: max |computed - Ghia|', xlabel='cells per side',
           ylabel='max difference over the tabulated points')
    ax.set_xticks(ns, [str(n) for n in ns])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.legend(handles=[Line2D([], [], color=color[int(re)], lw=2, label=f'Re {re:g}') for re in RE]
              + [Line2D([], [], color=ink2, ls='-', marker='o', label=f'graded (a = {grading:g})'),
                 Line2D([], [], color=ink2, ls='--', marker='s', mfc='none', label='uniform')],
              loc='upper right', fontsize=8)
    fig.savefig(os.path.join(out, 'cavity.png'), dpi=100)
    print('wrote', os.path.join(out, 'cavity.png'))


if __name__ == '__main__':
    main()
