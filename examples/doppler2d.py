"""2D + time Doppler reconstruction in a cavity, at the scale of an apical
echocardiogram: the image plane (x lateral, z depth), units cm and 10 ms, so
velocities are in m/s and the pressure in rho (1 m/s)^2 = 1.06 kPa = 7.95 mmHg
(rho = 1060 kg/m^3). The machinery for in vivo recordings, and a synthetic
check of it.

The fit (as doppler_cavity.py, in two dimensions): u = (u_x, u_z) and the
static pressure p, cubic B-splines in (x, z, t) on the cavity's bounding box
(Box), with rows

    data     a reading y of the velocity towards the probe, u . n, aliased
             into (-V, V] (V the Nyquist velocity). The rows compare phases,
             phi = pi u . n / V against pi y / V, on the unit circle:
                 (cos phi - cos phi_y, sin phi - sin phi_y) V / (pi sigma),
             which is (u . n - y) / sigma near a match and blind to the wrap
             (doppler_rows). V = inf gives the plain rows (u . n - y) / sigma
    physics  u_t + (u . grad) u + grad p - nu lap u = 0, div u = 0 at the
             Gauss points of the cells that meet the cavity, or only of those
             at most --physics-reach h outside it, at their own time (the
             cavity may move)
    wall     sqrt(mu dl dt) (u - u_wall) . n on the wall (no penetration: the
             wall's normal velocity, slip allowed), or (u - u_wall) (no slip)
    gauge    the diagonal-weighted mean of p's coefficients held at zero at
             each time (Gauged): the rows see p only through grad p

solved by Gauss-Newton, coarse to fine (navier_stokes.py's Problem).

The synthetic check. The truth is a decaying 2D flow in a static ellipse the
size of a left ventricle (semi-axes 2.25 and 3 cm, centred 4.2 cm deep, as
the in vivo LV's bounding box), by a Brinkman-penalized pseudo-spectral solver
(Penalized2D; the solid ramps up over one grid cell outside the wall), spun
up and then followed over one heartbeat. It is scanned as the in vivo
recording is: a sector from an apex 5.25 mm above the skin, beams from -32.4
to 40.9 degrees, gates every 0.231 mm to 9 cm, frames every 36.1 ms, each
read at once; the readings are thinned (every 4th beam and gate by default),
get noise sigma, are lost below the clutter cutoff, and are aliased into
(-V, V], V = 0.585 m/s. --data chooses what the fit is given, as channels of
one solve:

    wrapped   the aliased readings, phase rows (the method)
    naive     the aliased readings taken at face value, plain rows
    oracle    the readings before aliasing, plain rows (the reference)

Errors are relative L2 at the truth's grid points inside the ellipse (about
1 mm apart), every half frame: u, its radial and transverse parts, the
vorticity and the pressure (the cavity's mean removed at each time); over the
window and over its interior (10 to 90 %). Alongside: the share of readings
the fit puts on the wrong wrap.

    python examples/doppler2d.py --device cuda:0 --out doppler2d
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time

import numpy as np
import torch

import navier_stokes as ns
import torchpoly
from spacetime import CUBIC, derivative, knot_vectors

MMHG = 1060.0 / 133.322            # one pressure unit, rho (1 m/s)^2, in mmHg
NU_BLOOD = 3.5e-4                  # cm^2 per 10 ms (3.5 mm^2/s)
OPS = ('v', 'x', 'z', 't', 'xx', 'zz')
D = 2                              # spatial dimensions: fields u_x, u_z, then p


# ---------------------------------------------------------------------------
# Splines on a box, any number of spatial dimensions.
# ---------------------------------------------------------------------------

class Box(ns.Splines):
    """Cubic B-splines on the box lo + [0, cells_d h] per spatial axis (uniform
    knots continuing 3 cells past the box: cells_d + 3 coefficients) and on
    [0, T] (nt cells, nt + 3 coefficients), as navier_stokes.Splines. axes
    names the spatial derivatives ('xz': operators 'x', 'z', 'xx', ...)."""

    def __init__(self, lo, cells, h, nt, T, dev, dtype, axes='xz'):
        self.axes, self.D = axes, len(axes)
        self.n, self.nt, self.T, self.dev, self.dtype = None, nt, T, dev, dtype
        self.basis, self.lo, self.h, self.ht = 'cubic', tuple(lo), h, T / nt
        kt = knot_vectors(1, nt, 1.0, T)[1]
        self.knots = tuple(torchpoly.KnotVector(lo_ + h * np.arange(k + 4))
                           for lo_, k in zip(lo, cells)) + (kt,)
        self.shape = tuple(cells) + (nt,)
        self.extents = tuple(k + 3 for k in cells) + (nt + 3,)
        self.deg = (3,) * self.D
        self._ops = {}
        self.ops = {o: self.op(o, self.deg) for o in 'v' + axes + 't'}

    def op(self, o, deg):
        if (o, deg) not in self._ops:
            if isinstance(o, tuple):
                op = self.op(o[0], deg).times(self.op(o[1], deg))
            else:
                pieces = [CUBIC] * (self.D + 1)
                for v in o:
                    if v != 'v':
                        d = (self.axes + 't').index(v)
                        pieces[d] = derivative(pieces[d], 1, self.h if d < self.D else self.ht)
                op = ns.Op(pieces, self.knots, self.dev, self.dtype)
                assert tuple(b.extent for b in op.bases) == self.extents
            self._ops[o, deg] = op
        return self._ops[o, deg]

    def groups(self, F):
        return [(slice(0, F), self.deg)]

    def encode(self, x, t):
        iv, fr = torchpoly.encode(self.knots, torch.cat([x, t[:, None]], 1).double())
        return iv, fr.to(self.dtype)

    def span(self, d):
        return ((self.lo[d], self.lo[d] + self.shape[d] * self.h) if d < self.D
                else (0.0, self.T))

    def gauss(self, g=2, cells=None):
        """g^(D + 1) Gauss-Legendre points per cell (all cells, or cells (m, D + 1)):
        interval, frac and the square root of the quadrature weight."""
        nd = self.D + 1
        s, w = np.polynomial.legendre.leggauss(g)
        s, w = (s + 1) / 2, w / 2
        if cells is None:
            cells = np.stack(np.meshgrid(*[np.arange(k) for k in self.shape], indexing='ij'),
                             -1).reshape(-1, nd)
        sub = np.stack(np.meshgrid(*[np.arange(g)] * nd, indexing='ij'), -1).reshape(-1, nd)
        iv = torch.tensor(cells, dtype=torch.int32, device=self.dev).repeat_interleave(len(sub), 0)
        fr = torch.tensor(s[sub], dtype=self.dtype, device=self.dev).repeat(len(cells), 1)
        sw = np.sqrt(np.prod(w[sub], 1) * self.h ** self.D * self.ht)
        return iv, fr, torch.tensor(sw, dtype=self.dtype, device=self.dev).repeat(len(cells))

    def position(self, iv, fr):
        """Points x (m, D) and times t (m,) of (interval, frac)."""
        lo = torch.tensor(self.lo, dtype=torch.float64, device=self.dev)
        y = iv.double() + fr.double()
        return lo + y[:, :self.D] * self.h, y[:, self.D] * self.ht

    def prolong(self, c, coarse):
        """Coarse coefficients -> these splines, exactly when the knots nest."""
        rng = np.random.default_rng(0)
        g = c
        for d in range(self.D + 1):
            xs = torch.tensor(rng.uniform(*self.span(d), 8 * self.extents[d]))
            fine, crs = self.collocation(d, xs), coarse.collocation(d, xs)
            R = torch.linalg.lstsq(fine, crs).solution
            assert float((fine @ R - crs).abs().max()) < 1e-10, 'the knots do not nest'
            g = torch.tensordot(R.to(self.dev, self.dtype), g, dims=([1], [d])).movedim(0, d)
        return g


def levels(domain, h, ht, T, dev, dtype, ladder=((2, 2),), multiple=None):
    """Splines coarse to fine on the domain's bounding box: the finest with
    cells of about h and ht, then one coarser level per (space factor, time
    factor) of ladder, coarsest first, with that many times larger cells (the
    knots nest). The finest counts are rounded up to multiples of multiple
    (space, time; default the ladder's largest factors)."""
    lo, hi = domain.bounds()
    qs, qt = multiple or (max([1] + [s for s, _ in ladder]), max([1] + [t for _, t in ladder]))
    for s, t in ladder:
        assert qs % s == 0 and qt % t == 0, f'factor {(s, t)} does not divide {(qs, qt)}'
    cells = [qs * math.ceil((b - a) / (qs * h)) for a, b in zip(lo, hi)]
    nt = qt * math.ceil(T / (qt * ht))
    h = max((b - a) / k for a, b, k in zip(lo, hi, cells))
    return [Box(lo, [k // s for k in cells], h * s, nt // t, T, dev, dtype)
            for s, t in list(ladder) + [(1, 1)]]


def ladder_arg(text):
    """'S:T' -> (S, T): a coarse level's space and time factors."""
    s, t = text.split(':')
    return int(s), int(t)


class Gauged(ns.Problem):
    """navier_stokes.Problem plus (1 / 2) sum_l (d_l . c_l)^2 / sum(d_l), c_l the
    pressure's coefficients at time coefficient l and d_l their diagonal of the
    normal operator at the first linearization (doppler_cavity.Gauged, in any
    number of spatial dimensions: p is the field after the D velocity
    components)."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.field = len(self.sp.shape) - 1
        self.dims = tuple(range(self.field))
        self.d = None

    def mean(self, c):
        return (self.d * c[..., self.field, :]).sum(self.dims) / self.dsum

    def objective(self, c):
        return super().objective(c) + 0.5 * (self.dsum * self.mean(c).square()).sum(0)

    def linearize(self, c):
        obj, g = super().linearize(c)
        if self.d is None:
            self.d = super().diag()[..., self.field, :]
            self.dsum = self.d.sum(self.dims)
        m = self.mean(c)
        g[..., self.field, :] += self.d * m
        return obj + 0.5 * (self.dsum * m.square()).sum(0), g

    def normal(self, v):
        out = super().normal(v)
        out[..., self.field, :] += self.d * self.mean(v)
        return out

    def diag(self):
        out = super().diag()
        out[..., self.field, :] += self.d.square() / self.dsum
        return out


# ---------------------------------------------------------------------------
# Rows.
# ---------------------------------------------------------------------------

def second_order(nu, lam, axes='xz'):
    """Momentum (convective form) and mass rows on (u, p), (m, D + 1, S), times
    sqrt(lam) and the square root of the quadrature weight. Operators OPS."""
    nd = len(axes)

    def fn(F, aux):
        u = F['v'][:, :nd]
        advection = sum(u[:, i:i + 1] * F[a][:, :nd] for i, a in enumerate(axes))
        grad_p = torch.stack([F[a][:, nd] for a in axes], 1)
        laplacian = sum(F[a + a][:, :nd] for a in axes)
        momentum = F['t'][:, :nd] + advection + grad_p - nu * laplacian
        mass = sum(F[a][:, i] for i, a in enumerate(axes))
        r = torch.cat([momentum, mass[:, None]], 1)
        return r * (math.sqrt(lam) * aux['sw'])[:, None, None]
    return fn


def doppler_rows(K, loss='chord'):
    """Rows for readings y of u . n aliased into (-V, V], per channel K = pi / V
    (S,), K = 0 for none. With aux n (m, D), y, w (m, S) (w = 1 / sigma, 0 for
    a lost reading), c = cos(K y), s = sin(K y):
    'chord' (m, 2, S):
        K > 0   ((cos K u.n - c), (sin K u.n - s)) w / K
        K = 0   (0, (u.n - y) w)
      the chord between the phases on the unit circle; a Gauss-Newton step
      moves a reading by sin(dphi), not dphi;
    'wrap' (m, 1, S): wrap(u.n - y) w, the difference wrapped into (-V, V]
      (period 2V; K = 0: none), loss (1/2) wrap(r)^2; its Gauss-Newton step
      moves a reading by the whole wrapped difference."""
    lin = K == 0
    Ks = torch.where(lin, 1.0, K)
    if loss == 'wrap':
        period = 2 * math.pi / Ks

        def wrapped(F, aux):
            nd = aux['n'].shape[1]
            r = (F['v'][:, :nd] * aux['n'][:, :, None]).sum(1) - aux['y']
            r = torch.where(lin, r, r - period * torch.round(r / period))
            return (r * aux['w'])[:, None]
        return wrapped

    def fn(F, aux):
        nd = aux['n'].shape[1]
        ur = (F['v'][:, :nd] * aux['n'][:, :, None]).sum(1)
        ph = ur * Ks
        w = aux['w'] / Ks
        a = torch.where(lin, 0.0, (ph.cos() - aux['c']) * w)
        b = torch.where(lin, (ur - aux['y']) * aux['w'], (ph.sin() - aux['s']) * w)
        return torch.stack([a, b], 1)
    return fn


def wall_rows(kind):
    """sqrt(mu dl dt) (u - u_wall) . n at wall points (m, 1, S), or (u - u_wall)
    (m, D, S) for 'no-slip'."""
    def fn(F, aux):
        nd = aux['n'].shape[1]
        du = F['v'][:, :nd] - aux['uw'][:, :, None]
        if kind != 'no-slip':
            du = (du * aux['n'][:, :, None]).sum(1, keepdim=True)
        return du * aux['sw'][:, None, None]
    return fn


# ---------------------------------------------------------------------------
# Domains: where the blood is, and its wall.
# ---------------------------------------------------------------------------

class Ellipse:
    """A static cavity |(x - centre) / axes| < 1 in the (x, z) plane."""

    def __init__(self, centre, axes, dev):
        f64 = dict(dtype=torch.float64, device=dev)
        self.c, self.a, self.dev = torch.tensor(centre, **f64), torch.tensor(axes, **f64), dev

    def inside(self, x, t=None):
        return ((x - self.c) / self.a).norm(dim=-1) < 1

    def level(self, x, t=None):
        """The signed distance (negative inside), to first order at the wall."""
        q = (x - self.c) / self.a
        r = q.norm(dim=-1)
        return (r - 1) * r / (q / self.a).norm(dim=-1)

    def bounds(self):
        return (self.c - self.a).tolist(), (self.c + self.a).tolist()

    def wall(self, spacing, t=None):
        """Points about `spacing` apart along the wall, equal in arc length:
        x (m, 2), outward normals (m, 2), lengths dl (m,), wall velocity (m, 2)."""
        a, c = self.a.cpu().numpy(), self.c.cpu().numpy()
        th = np.linspace(0, 2 * math.pi, 8193)
        p = np.stack([a[0] * np.cos(th), a[1] * np.sin(th)], 1)
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        m = math.ceil(s[-1] / spacing)
        th = np.interp((np.arange(m) + 0.5) * s[-1] / m, s, th)
        x = np.stack([a[0] * np.cos(th), a[1] * np.sin(th)], 1) + c
        n = np.stack([np.cos(th) / a[0], np.sin(th) / a[1]], 1)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        f64 = dict(dtype=torch.float64, device=self.dev)
        return (torch.tensor(x, **f64), torch.tensor(n, **f64),
                torch.full((m,), s[-1] / m, **f64), torch.zeros(m, 2, **f64))


def cells(sp, domain, sub=5):
    """The space-time cells (m, D + 1), time fastest, whose spatial cell meets
    the domain at some time in the time cell (sub^D points per cell, at the
    time cell's ends and middle)."""
    nd = sp.D
    f = torch.linspace(0, 1, sub, dtype=torch.float64, device=sp.dev)
    pts = torch.stack(torch.meshgrid(*[f] * nd, indexing='ij'), -1).reshape(-1, nd)
    idx = torch.stack(torch.meshgrid(*[torch.arange(k, device=sp.dev) for k in sp.shape[:nd]],
                                     indexing='ij'), -1).reshape(-1, nd)
    lo = torch.tensor(sp.lo, dtype=torch.float64, device=sp.dev)
    x = (lo + (idx[:, None].double() + pts) * sp.h).reshape(-1, nd)
    out = []
    static = getattr(domain, 'static', True)
    meet_static = domain.inside(x).view(len(idx), -1).any(1) if static else None
    for j in range(sp.nt):
        if static:
            meet = meet_static
        else:
            meet = torch.zeros(len(idx), dtype=torch.bool, device=sp.dev)
            for a in (0.0, 0.5, 1.0):
                t = torch.full((x.shape[0],), (j + a) * sp.ht, dtype=torch.float64, device=sp.dev)
                meet |= domain.inside(x, t).view(len(idx), -1).any(1)
        sel = idx[meet]
        out.append(torch.cat([sel, torch.full((len(sel), 1), j, device=sp.dev)], 1))
    out = torch.cat(out)
    order = torch.argsort(out[:, nd] + sp.nt * (out[:, :nd] * torch.tensor(
        [math.prod(sp.shape[d + 1:nd]) for d in range(nd)], device=sp.dev)).sum(1))
    return out[order].cpu().numpy()


def physics(sp, domain, fn, reach=math.inf):
    """Rows fn at the Gauss points of the cells meeting the domain; with reach
    finite, only those at most reach * h outside it at their own time."""
    iv, fr, sw = sp.gauss(2, cells(sp, domain))
    if reach < math.inf:
        x, t = sp.position(iv, fr)
        keep = domain.level(x, t) <= reach * sp.h
        iv, fr, sw = iv[keep], fr[keep], sw[keep]
    return ns.Block(sp, iv, fr, OPS, fn, dict(sw=sw))


def wall(sp, domain, mu, kind='no-penetration'):
    """Wall rows at points about h / 2 apart, 2 Gauss points per time cell."""
    s, w = np.polynomial.legendre.leggauss(2)
    ts = ((np.arange(sp.nt)[:, None] + (s + 1) / 2) * sp.ht).ravel()
    wt = np.tile(w / 2 * sp.ht, sp.nt)
    xs, ns_, sws, uws, tt = [], [], [], [], []
    for t, wq in zip(ts, wt):
        x, n, dl, uw = domain.wall(sp.h / 2, t)
        xs.append(x), ns_.append(n), uws.append(uw)
        sws.append((mu * dl * wq).sqrt())
        tt.append(torch.full((x.shape[0],), t, dtype=torch.float64, device=sp.dev))
    iv, fr = sp.encode(torch.cat(xs), torch.cat(tt))
    aux = dict(sw=torch.cat(sws).to(sp.dtype), n=torch.cat(ns_).to(sp.dtype),
               uw=torch.cat(uws).to(sp.dtype))
    return ns.Block(sp, iv, fr, 'v', wall_rows(kind), aux)


# ---------------------------------------------------------------------------
# Readings.
# ---------------------------------------------------------------------------

class Readings:
    """Doppler readings: positions x (m, D), times t (m,), unit vectors n (m, D)
    towards the probe, and per channel the reading y (m, S), weight w (m, S)
    (1 / sigma, 0 if lost) and Nyquist velocity V (S,) (inf: not aliased).
    fine: the finest level's cell count, for the coarse levels' thinning.
    held (m,): readings withheld from the fit, to judge it by."""

    def __init__(self, x, t, n, y, w, V, dtype, loss='chord'):
        self.loss = loss
        self.x, self.t, self.n = x, t, n.to(dtype)
        self.y, self.w = y.to(dtype), w.to(dtype)
        self.V = torch.as_tensor(V, dtype=torch.float64, device=x.device)
        self.K = torch.where(torch.isinf(self.V), 0.0, math.pi / self.V).to(dtype)
        self.fine = None
        self.held = torch.zeros(x.shape[0], dtype=torch.bool, device=x.device)

    def block(self, sp, held=False):
        """The rows on a level: of the readings fitted, or (held) of those
        withheld. With fine set, a coarser level sees a random 1 / k of the
        readings fitted (k its cell ratio to the finest), weights times
        sqrt(k)."""
        sel = self.held if held else ~self.held
        x, t, n, y, w = (a[sel] for a in (self.x, self.t, self.n, self.y, self.w))
        k = max(1, round(self.fine / math.prod(sp.shape))) if self.fine and not held else 1
        if k > 1:
            gen = torch.Generator('cpu').manual_seed(k)
            keep = torch.randperm(x.shape[0], generator=gen)[:x.shape[0] // k]
            keep = keep.sort().values.to(x.device)
            x, t, n, y, w = (a[keep] for a in (x, t, n, y, w))
            w = w * math.sqrt(k)
        iv, fr = sp.encode(x, t)
        Ky = self.K * y
        return ns.Block(sp, iv, fr, 'v', doppler_rows(self.K, self.loss),
                        dict(n=n, y=y, w=w, c=Ky.cos(), s=Ky.sin()))

    def chi2(self, block, c):
        r = block.rows(c)
        return (r.square().sum((0, 1)) / (block.aux['w'] > 0).sum(0)).tolist()

    def held_chi2(self, sp, c):
        """chi^2 / n of the withheld readings, per channel (None if none)."""
        return self.chi2(self.block(sp, held=True), c) if bool(self.held.any()) else None

    def radial(self, sp, c):
        """The fit's u . n at the readings, (m, S)."""
        v = sp.at('v', self.x, self.t, c)
        return (v[:, :self.n.shape[1]] * self.n[:, :, None]).sum(1)


# ---------------------------------------------------------------------------
# The solve.
# ---------------------------------------------------------------------------

def solve(spaces, blocks, F, S, log, problem=Gauged, **gn):
    """Coarse to fine: Gauss-Newton (navier_stokes.Problem.gauss_newton, gn its
    options) on each level's splines from the previous level's solution,
    refined. blocks(sp) gives a level's rows."""
    return solve_stages([(sp, blocks) for sp in spaces], F, S, log, problem, **gn)


def solve_stages(stages, F, S, log, problem=Gauged, **gn):
    """Gauss-Newton stage by stage, each (sp, blocks) from the previous stage's
    solution (refined when the splines change); blocks(sp) gives the rows."""
    c, prev, out = None, None, []
    for sp, blocks in stages:
        prob = problem(sp, blocks(sp), F, S)
        c = sp.zeros(F, S) if prev is None else c if sp is prev else sp.prolong(c, prev)
        ns.sync(sp.dev)
        tic = time.perf_counter()
        c, hist = prob.gauss_newton(c, log=log, **gn)
        ns.sync(sp.dev)
        seconds = time.perf_counter() - tic
        log(f'   {" x ".join(map(str, sp.shape))} cells (h {sp.h:.3g}, ht {sp.ht:.3g}): '
            f'{len(hist) - 1} Gauss-Newton steps, {sum(h["cg"] for h in hist[1:])} CG '
            f'iterations, {seconds:.1f} s')
        out.append(dict(sp=sp, prob=prob, c=c, history=hist, seconds=seconds))
        prev = sp
    return out


# ---------------------------------------------------------------------------
# The synthetic truth: penalized pseudo-spectral Navier-Stokes in 2D.
# ---------------------------------------------------------------------------

class Penalized2D:
    """u_t = P[-(u . grad) u - chi u / eta] - nu k^2 u on the periodic square
    lo + [0, L)^2 (N^2 points, 2/3 dealiasing), chi the solid's indicator:
    0 in the cavity, smoothstep(d / dx) over one grid cell outside the wall (d
    the distance past it), 1 beyond. The fluid is exactly Navier-Stokes.
    Fourier coefficients normalized so that f(x) = sum_k f_k exp(i k.(x - lo)),
    the last dimension halved (rfft)."""

    def __init__(self, N, L, lo, nu, eta, domain, dev):
        self.N, self.L, self.nu, self.eta, self.dev = N, L, nu, eta, dev
        self.lo = torch.tensor(lo, dtype=torch.float64, device=dev)
        k = 2 * math.pi / L * torch.fft.fftfreq(N, 1.0 / N).to(dev, torch.float64)
        kz = 2 * math.pi / L * torch.fft.rfftfreq(N, 1.0 / N).to(dev, torch.float64)
        self.kx, self.kz = k, kz
        self.k = torch.stack(torch.meshgrid(k, kz, indexing='ij'))          # (2, N, N/2+1)
        self.k2 = (self.k ** 2).sum(0)
        self.k2_safe = torch.where(self.k2 > 0, self.k2, 1.0)
        kmax = 2 * math.pi / L * (N // 3)
        self.dealias = (self.k.abs() <= kmax + 1e-9).all(0).to(torch.float64)
        self.herm = torch.where(kz > 0, 2.0, 1.0)
        g = torch.arange(N, dtype=torch.float64, device=dev) * (L / N)
        self.x = torch.stack(torch.meshgrid(g + lo[0], g + lo[1], indexing='ij'), -1)
        s = (domain.level(self.x) / (L / N)).clamp(0, 1)
        self.chi = s * s * (3 - 2 * s)

    def to_physical(self, fh):
        return torch.fft.irfftn(fh, s=(self.N, self.N), dim=(-2, -1), norm='forward')

    def to_spectral(self, f):
        return torch.fft.rfftn(f, dim=(-2, -1), norm='forward')

    def project(self, nh):
        return nh - self.k * ((self.k * nh).sum(0) / self.k2_safe)

    def initial(self, k0, urms, seed):
        """A random solenoidal field with energy near wavenumber k0 (rad/cm),
        masked to the cavity and projected, rms urms in the cavity."""
        g = torch.Generator(device='cpu').manual_seed(seed)
        u = torch.randn(2, self.N, self.N, generator=g, dtype=torch.float64).to(self.dev)
        kk = self.k2.sqrt()
        uh = self.project(self.to_spectral(u) * kk * torch.exp(-(kk / k0) ** 2)) * self.dealias
        fluid = 1 - self.chi
        uh = self.project(self.to_spectral(self.to_physical(uh) * fluid)) * self.dealias
        uh[:, 0, 0] = 0
        rms = ((self.to_physical(uh).square().sum(0) * fluid).sum() / fluid.sum()).sqrt()
        return uh * (urms / rms)

    def nonlinear(self, uh):
        """The dealiased transform of -(u . grad) u - chi u / eta."""
        u = self.to_physical(uh)
        du = self.to_physical(1j * self.k[:, None] * uh[None])            # du[j, i] = d_j u_i
        adv = (u[:, None] * du).sum(0)
        return self.to_spectral(-adv - self.chi / self.eta * u) * self.dealias

    def rhs(self, uh):
        return self.project(self.nonlinear(uh)) - self.nu * self.k2 * uh

    def rk4(self, uh, dt):
        k1 = self.rhs(uh)
        k2 = self.rhs(uh + 0.5 * dt * k1)
        k3 = self.rhs(uh + 0.5 * dt * k2)
        k4 = self.rhs(uh + dt * k3)
        return uh + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

    def fields(self, uh):
        """u (2, N, N), omega = d_x u_z - d_z u_x and the static pressure p (N, N)
        (p_hat = -i k . N_hat / k^2, N the nonlinear term)."""
        u = self.to_physical(uh)
        w = self.to_physical(1j * (self.k[0] * uh[1] - self.k[1] * uh[0]))
        ph = -1j * (self.k * self.nonlinear(uh)).sum(0) / self.k2_safe
        ph[0, 0] = 0
        return u, w, self.to_physical(ph)

    def at_points(self, fh, x, chunk=1 << 14):
        """Spectral fields (q, N, N/2+1) at points x (m, 2), exactly: (m, q)."""
        out = []
        for s in range(0, x.shape[0], chunk):
            rel = x[s:s + chunk] - self.lo
            ex = torch.exp(1j * rel[:, :1] * self.kx)                       # (m, N)
            ez = torch.exp(1j * rel[:, 1:] * self.kz) * self.herm           # (m, N/2+1)
            a = torch.einsum('mi,qij->mqj', ex, fh.to(ex.dtype))
            out.append((a * ez[:, None]).sum(-1).real)
        return torch.cat(out)


class Sector:
    """The scanned sector: an apex, beams by angle from the depth axis (+ to +x),
    gates by distance."""

    def __init__(self, apex, angles, ranges, dev):
        f64 = dict(dtype=torch.float64, device=dev)
        self.apex = torch.tensor(apex, **f64)
        self.angles = torch.as_tensor(angles, **f64)
        self.ranges = torch.as_tensor(ranges, **f64)

    def points(self):
        """Every gate (beams, gates, 2) and its unit vector towards the probe."""
        a, r = self.angles[:, None], self.ranges[None, :]
        d = torch.stack([a.sin().expand(-1, r.shape[1]), a.cos().expand(-1, r.shape[1])], -1)
        return self.apex + r[..., None] * d, -d

    def contains(self, x):
        rel = x - self.apex
        r = rel.norm(dim=-1)
        a = torch.atan2(rel[..., 0], rel[..., 1])
        return ((r >= self.ranges[0]) & (r <= self.ranges[-1]) & (a >= self.angles[0])
                & (a <= self.angles[-1]))


def invivo_sector(dev, beam_stride=1, gate_stride=1):
    """The J9HE9L9S colour-flow geometry: apex 5.25 mm above the skin, 288 beams
    from -32.4 to 40.9 degrees, 391 gates every 0.231 mm from 0."""
    ang = torch.linspace(math.radians(-32.4), math.radians(40.9), 288)[::beam_stride]
    rng = (torch.arange(391) * 0.0231)[::gate_stride]
    return Sector((0.0, -0.525), ang, rng, dev)


class Synthetic:
    """The truth, the readings and the errors for the synthetic check."""

    def __init__(self, dev, dtype, centre=(0.45, 4.2), axes=(2.25, 3.0), N=512, L=8.0,
                 nu=NU_BLOOD, k0=2.0, urms=0.55, t0=20.0, dt=0.005, frames=21, frame_dt=3.61,
                 sigma=0.04, clutter=0.04, vnyq=0.585, beam_stride=4, gate_stride=4,
                 data=('wrapped',), holdout=None, seed=0, cache=None, loss='chord', log=print):
        self.dev, self.dtype, self.log = dev, dtype, log
        self.domain = Ellipse(centre, axes, dev)
        self.T = (frames - 1) * frame_dt
        self.params = dict(centre=list(centre), axes=list(axes), N=N, L=L, nu=nu, k0=k0,
                           urms=urms, t0=t0, dt=dt, frames=frames, frame_dt=frame_dt, seed=seed)
        self.nu = nu
        lo = (centre[0] - L / 2, centre[1] - L / 2)
        self.solver = Penalized2D(N, L, lo, nu, dt, self.domain, dev)
        stride = max(1, round(0.1 / (L / N)))                       # evaluation points ~1 mm apart
        g = torch.arange(N, device=dev)
        I = torch.stack(torch.meshgrid(g, g, indexing='ij'), -1).reshape(-1, 2)
        x = self.solver.x.reshape(-1, 2)
        keep = self.domain.inside(x) & (I % stride == 0).all(1)
        self.eval_index, self.eval_x = keep.nonzero()[:, 0], x[keep]
        self.truth = self.simulate(cache)

        # The readings: every frame, the thinned gates inside the cavity.
        self.sector = invivo_sector(dev, beam_stride, gate_stride)
        gx, gn = self.sector.points()
        gx, gn = gx.reshape(-1, 2), gn.reshape(-1, 2)
        ins = self.domain.inside(gx)
        gx, gn = gx[ins], gn[ins]
        xs, ts, vs = [], [], []
        for k, (t, uh) in enumerate(sorted(self.truth['frames'].items())):
            u = self.solver.at_points(uh.to(dev), gx)
            xs.append(gx), vs.append((u * gn).sum(1))
            ts.append(torch.full((gx.shape[0],), t, dtype=torch.float64, device=dev))
        m = gx.shape[0]
        x, t, v = torch.cat(xs), torch.cat(ts), torch.cat(vs)
        n = gn.repeat(len(xs), 1)
        gen = torch.Generator('cpu').manual_seed(seed + 3)
        yn = v + sigma * torch.randn(v.shape, generator=gen, dtype=torch.float64).to(dev)
        wrapped = torch.remainder(yn + vnyq, 2 * vnyq) - vnyq
        lost = v.abs() < clutter
        self.wraps = torch.round((yn - wrapped) / (2 * vnyq))               # the true wrap
        ys, Vs = [], []
        for name in data:
            ys.append(yn if name == 'oracle' else wrapped)
            Vs.append(vnyq if name == 'wrapped' else math.inf)
        w = torch.where(lost, 0.0, 1 / sigma)[:, None].repeat(1, len(data))
        self.data = tuple(data)
        self.readings = Readings(x, t, n, torch.stack(ys, 1), w, Vs, dtype, loss)
        if holdout:                             # frames k with k % K == j withheld
            K_, j = holdout
            frame = torch.arange(len(xs), device=dev).repeat_interleave(m)
            self.readings.held = frame % K_ == j
        self.v_true = v
        rms = float(v.square().mean().sqrt())
        u0 = self.truth['eval'][0.0][0]
        self.sizes = dict(readings=int(x.shape[0]), per_frame=m, radial_rms=rms,
                          lost=float(lost.double().mean()),
                          aliased=float((self.wraps != 0).double().mean()),
                          cavity_rms=float(u0.square().sum(0).mean().sqrt()),
                          cavity_max=float(u0.norm(dim=0).max()),
                          seen=float(self.sector.contains(self.eval_x).double().mean()),
                          eval_points=int(self.eval_x.shape[0]), eval_stride=stride,
                          truth_seconds=self.truth['seconds'], wall_slip=self.truth['slip'],
                          resolved=self.truth['resolved'])

    def simulate(self, cache):
        """Spin up for t0, then over [0, T]: the spectral field at the frame times,
        and u, omega, p at the evaluation points every half frame. With a cache
        directory, kept there."""
        path = None
        if cache:
            key = repr(sorted(self.params.items()))
            path = os.path.join(cache, f'truth2d_{hashlib.sha1(key.encode()).hexdigest()[:12]}.pt')
            if os.path.exists(path):
                tr = torch.load(path)
                tr['eval'] = {t: tuple(f.to(self.dev) for f in e) for t, e in tr['eval'].items()}
                return tr
        P, S = self.params, self.solver
        tic = time.perf_counter()
        uh = S.initial(P['k0'], P['urms'], P['seed'])
        dt = P['dt']
        for _ in range(int(round(P['t0'] / dt))):
            uh = S.rk4(uh, dt)
        per_frame = round(P['frame_dt'] / dt)
        assert abs(per_frame * dt - P['frame_dt']) < 1e-9, 'dt must divide the frame interval'
        assert per_frame % 2 == 0, 'dt must divide half the frame interval'
        steps = per_frame * (P['frames'] - 1)
        frames, ev, idx = {}, {}, self.eval_index
        wx = self.domain.wall(0.05)[0]
        slip = []
        for i in range(steps + 1):
            t = round(i * dt, 9)
            if i % per_frame == 0:
                frames[t] = uh.to(torch.complex64).cpu()
                uw = S.at_points(uh, wx).norm(dim=1)
                slip.append(float(uw.square().mean().sqrt()))
            if i % (per_frame // 2) == 0:
                u, w, p = S.fields(uh)
                ev[t] = (u.reshape(2, -1)[:, idx].float(), w.reshape(-1)[idx].float(),
                         p.reshape(-1)[idx].float())
            if i < steps:
                uh = S.rk4(uh, dt)
        ns.sync(self.dev)
        # Resolution: the energy in the outer half of the dealiased band, relative.
        E = (uh.abs().square().sum(0) * S.herm).real
        kk = S.k2.sqrt() / (2 * math.pi / P['L'])
        outer = float(E[(kk > P['N'] // 6) & (S.dealias > 0)].sum() / E.sum())
        rms = [float(e[0].square().sum(0).mean().sqrt()) for _, e in sorted(ev.items())]
        tr = dict(frames=frames, eval={t: tuple(f.to(self.dev) for f in e) for t, e in ev.items()},
                  seconds=time.perf_counter() - tic,
                  slip=[s / r for s, r in zip(slip, rms[::2])], resolved=outer, rms=rms)
        if path:
            os.makedirs(cache, exist_ok=True)
            torch.save(dict(tr, eval={t: tuple(f.cpu() for f in e) for t, e in ev.items()}),
                       path + '.part')
            os.replace(path + '.part', path)
        return tr

    def wrong_wraps(self, sp, c):
        """Per channel, the share of the readings the fit puts on another wrap than
        the truth: round((u.n - y) / 2V) against the true wrap. Channels without
        aliasing (V = inf) are judged as if aliased at the wrapped channels' V."""
        ur = self.readings.radial(sp, c).double()
        V = self.readings.V
        Vw = float(V[~torch.isinf(V)][0]) if bool((~torch.isinf(V)).any()) else 0.585
        y = torch.remainder(self.readings.y.double() + Vw, 2 * Vw) - Vw
        k = torch.round((ur - y) / (2 * Vw))
        bad = k != self.wraps[:, None]
        alias = self.wraps != 0
        return dict(wrong=bad.double().mean(0).tolist(),
                    wrong_aliased=bad[alias].double().mean(0).tolist() if bool(alias.any())
                    else [0.0] * ur.shape[1])

    def errors(self, sp, c, interior=(0.1, 0.9)):
        """Relative L2 errors per channel at the evaluation points: over the
        window ('all'), over its interior, and per time."""
        x, sec = self.eval_x, self.sector
        rel = x - sec.apex
        n = (-rel / rel.norm(dim=1, keepdim=True)).to(c.dtype)[..., None]
        seen = sec.contains(x)
        acc, per_time = {}, []
        times = sorted(self.truth['eval'])
        for te in times:
            ur, wr, pr = self.truth['eval'][te]
            t = torch.full((x.shape[0],), te, dtype=torch.float64, device=self.dev)
            v = sp.at('v', x, t, c)
            gx, gz = sp.at('x', x, t, c), sp.at('z', x, t, c)
            ue, pe, we = v[:, :2], v[:, 2:3], (gx[:, 1] - gz[:, 0])[:, None]
            ur, wr, pr = ur.T[..., None], wr[:, None, None], pr[:, None, None]
            du = ue - ur
            terms = dict(u=(du, ur))
            rad, rref = (du * n).sum(1, keepdim=True), (ur * n).sum(1, keepdim=True)
            terms['radial'] = (rad[seen], rref[seen])
            terms['transverse'] = ((du - rad * n)[seen], (ur - rref * n)[seen])
            terms['omega'] = (we - wr, wr)
            terms['p'] = ((pe - pe.mean(0)) - (pr - pr.mean()), pr - pr.mean())
            row = {}
            for k, (e, r) in terms.items():
                ee, rr = e.double().square().sum((0, 1)), float(r.double().square().sum())
                row[k] = (ee, rr)
                for span in ('all', 'interior'):
                    if span == 'interior' and not interior[0] * self.T <= te <= interior[1] * self.T:
                        continue
                    a = acc.setdefault((span, k), [0.0, 0.0])
                    a[0], a[1] = a[0] + ee, a[1] + rr
            per_time.append(row)
        out = {span: {k: (a[0] / a[1]).sqrt().tolist() for (s, k), a in acc.items() if s == span}
               for span in ('all', 'interior')}
        out['per_time'] = {k: [(r[k][0] / r[k][1]).sqrt().tolist() for r in per_time]
                           for k in per_time[0]}
        out['times'] = times
        return out

    def best_fit(self, sp, cg_max=3000):
        """The truth's least-squares fit in the splines (u and p at the evaluation
        points every half frame, p's cavity mean removed), by CG: (extents, 3, 1)."""
        xs, ts, ys = [], [], []
        for t, (u, w, p) in sorted(self.truth['eval'].items()):
            xs.append(self.eval_x)
            ts.append(torch.full((self.eval_x.shape[0],), t, dtype=torch.float64, device=self.dev))
            ys.append(torch.cat([u, (p - p.mean())[None]]).T)
        iv, fr = sp.encode(torch.cat(xs), torch.cat(ts))
        y = torch.cat(ys).to(self.dtype)

        def fn(F, aux):
            return F['v'] - aux['y'][..., None]
        prob = ns.Problem(sp, [ns.Block(sp, iv, fr, 'v', fn, dict(y=y))], 3, 1)
        c, _ = prob.gauss_newton(sp.zeros(3, 1), steps=2, forcing=1e-6, cg_tol=1e-6,
                                 cg_max=cg_max)
        return c


def show(log, res, wraps, chi2, channels):
    for j, ch in enumerate(channels):
        e, i = res['all'], res['interior']
        log(f'   {ch:8s} ' + ', '.join(f'{k} {e[k][j]:.3f}' for k in e)
            + f'; interior ' + ', '.join(f'{k} {i[k][j]:.3f}' for k in i)
            + f'; chi2/n {chi2[j]:.2f}; wrong wraps {wraps["wrong"][j]:.2%} (of the aliased '
              f'{wraps["wrong_aliased"][j]:.1%})')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--dtype', choices=('float32', 'float64'), default='float32')
    ap.add_argument('--out', default='doppler2d')
    ap.add_argument('--h', type=float, default=0.2, help='cell size (cm), the fine level')
    ap.add_argument('--ht', type=float, default=0.6, help='time cell (10 ms), the fine level')
    ap.add_argument('--ladder', type=ladder_arg, nargs='+', default=[(2, 2)], metavar='S:T',
                    help="the coarse levels, coarsest first: each's space and time factors "
                         'over the fine level')
    ap.add_argument('--multiple', type=ladder_arg, default=None, metavar='S:T',
                    help="round the fine level's space and time counts up to multiples of "
                         "these (default: the ladder's largest factors)")
    ap.add_argument('--lam', type=float, nargs='+', default=[1e5], help='physics weights')
    ap.add_argument('--lam-start', type=float, default=None,
                    help='continuation: the coarse level is solved at this physics weight '
                         'first, then at it divided by --lam-factor until lam')
    ap.add_argument('--lam-factor', type=float, default=10.0)
    ap.add_argument('--mu', type=float, nargs='+', default=[1e6], help='wall weights')
    ap.add_argument('--wall', choices=('no-penetration', 'no-slip'), default='no-penetration')
    ap.add_argument('--physics-reach', type=float, default=0.0,
                    help='physics rows at most this many h outside the wall (inf: the whole '
                         'cells meeting the cavity)')
    ap.add_argument('--nu', type=float, default=None,
                    help="the fit's viscosity, cm^2 per 10 ms (default: the truth's)")
    ap.add_argument('--data', nargs='+', choices=('wrapped', 'naive', 'oracle'),
                    default=['wrapped'], help='what the fit is given, as channels of one solve')
    ap.add_argument('--loss', choices=('chord', 'wrap'), default='chord',
                    help="the aliased readings' rows (doppler_rows)")
    ap.add_argument('--sigma', type=float, default=0.04, help='velocity noise (m/s)')
    ap.add_argument('--clutter', type=float, default=0.04,
                    help='readings with |u . n| below this (m/s) are lost')
    ap.add_argument('--vnyq', type=float, default=0.585, help='Nyquist velocity (m/s)')
    ap.add_argument('--beam-stride', type=int, default=4)
    ap.add_argument('--gate-stride', type=int, default=4)
    ap.add_argument('--frames', type=int, default=21)
    ap.add_argument('--frame-dt', type=float, default=3.61, help='10 ms')
    ap.add_argument('--truth-nu', type=float, default=NU_BLOOD, help='cm^2 per 10 ms')
    ap.add_argument('--truth-N', type=int, default=512)
    ap.add_argument('--truth-dt', type=float, default=0.005,
                    help="the truth's time step and penalization eta (10 ms)")
    ap.add_argument('--truth-urms', type=float, default=0.55, help='initial rms (m/s)')
    ap.add_argument('--truth-k0', type=float, default=2.0, help='initial wavenumber (rad/cm)')
    ap.add_argument('--truth-cache', default=None)
    ap.add_argument('--holdout', type=int, nargs=2, default=None, metavar=('K', 'J'),
                    help='withhold the frames k with k %% K == J from the fit, and report '
                         'their chi^2 / n')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--thin', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--cg-max', type=int, default=100)
    ap.add_argument('--forcing', type=float, default=0.1)
    ap.add_argument('--rtol', type=float, default=3e-3)
    ap.add_argument('--steps', type=int, default=12)
    args = ap.parse_args()
    dev, dtype = torch.device(args.device), getattr(torch, args.dtype)
    os.makedirs(args.out, exist_ok=True)
    log = lambda m: print(m, flush=True)  # noqa: E731
    gn = dict(cg_max=args.cg_max, forcing=args.forcing, rtol=args.rtol, steps=args.steps)

    case = Synthetic(dev, dtype, N=args.truth_N, nu=args.truth_nu, k0=args.truth_k0,
                     urms=args.truth_urms, dt=args.truth_dt, frames=args.frames,
                     frame_dt=args.frame_dt, sigma=args.sigma, clutter=args.clutter,
                     vnyq=args.vnyq, beam_stride=args.beam_stride, gate_stride=args.gate_stride,
                     data=args.data, holdout=args.holdout, seed=args.seed, loss=args.loss,
                     cache=args.truth_cache, log=log)
    sz = case.sizes
    log(f'truth: {sz["truth_seconds"]:.0f} s; cavity rms {sz["cavity_rms"]:.3f} m/s, max '
        f'{sz["cavity_max"]:.3f}; wall slip {min(sz["wall_slip"]):.1%}..{max(sz["wall_slip"]):.1%}'
        f' of the rms; outer-band energy {sz["resolved"]:.1e}; {sz["seen"]:.1%} of the cavity in '
        f'the sector')
    log(f'readings: {sz["readings"]} ({sz["per_frame"]} per frame), radial rms '
        f'{sz["radial_rms"]:.3f} m/s, lost {sz["lost"]:.1%}, aliased {sz["aliased"]:.1%}')
    nu = case.nu if args.nu is None else args.nu
    spaces = levels(case.domain, args.h, args.ht, case.T, dev, dtype, args.ladder,
                    args.multiple)
    if args.thin:
        case.readings.fine = math.prod(spaces[-1].shape)
    log('levels: ' + '; '.join(f'{sp.shape} cells, h {sp.h:.3g} cm, ht {10 * sp.ht:.3g} ms'
                               for sp in spaces))
    report = dict(args=vars(args), sizes=sz, channels=list(args.data), runs={})
    floor = case.errors(spaces[-1], case.best_fit(spaces[-1]))
    report['best_fit'] = floor
    log('best fit: ' + ', '.join(f'{k} {v[0]:.4f}' for k, v in floor['all'].items()))

    S = len(args.data)
    for lam in args.lam:
        for mu in args.mu:
            name = f'lam {lam:g}, mu {mu:g}'
            log(name)

            def blocks(sp, lam=lam):
                return [case.readings.block(sp),
                        physics(sp, case.domain, second_order(nu, lam), args.physics_reach),
                        wall(sp, case.domain, mu, args.wall)]
            stages = [(sp, blocks) for sp in spaces]
            if args.lam_start and args.lam_start > lam:
                n = round(math.log(args.lam_start / lam) / math.log(args.lam_factor))
                schedule = [lam * args.lam_factor ** j for j in range(n, 0, -1)]
                log('   continuation on the coarse level: lam ' + ', '.join(f'{v:g}' for v in schedule)
                    + f', then {lam:g}')
                stages = [(spaces[0], lambda sp, v=v: blocks(sp, v)) for v in schedule] + stages
            tic = time.perf_counter()
            lv = solve_stages(stages, 3, S, log, **gn)
            seconds = time.perf_counter() - tic
            sp, c = lv[-1]['sp'], lv[-1]['c']
            res = case.errors(sp, c)
            wraps = case.wrong_wraps(sp, c)
            for L in lv[:-1]:
                w = case.wrong_wraps(L['sp'], L['c'])
                log(f'   after {L["sp"].shape}: wrong wrap at '
                    + ', '.join(f'{a:.1%} of the aliased' for a in w['wrong_aliased']))
            blk = lv[-1]['prob'].blocks
            parts = [(0.5 * b.sqnorm(c)).tolist() for b in blk]
            objective = ns.Problem.objective(lv[-1]['prob'], c).tolist()
            log('   objective ' + ', '.join(f'{o:.1f}' for o in objective) + ' = data, physics, '
                'wall ' + '; '.join(', '.join(f'{v:.1f}' for v in q) for q in parts))
            chi2 = case.readings.chi2(lv[-1]['prob'].blocks[0], c)
            held = case.readings.held_chi2(sp, c)
            if held:
                log('   held-out frames: chi2/n ' + ', '.join(f'{v:.3f}' for v in held))
            report['runs'][name] = dict(res, wraps=wraps, chi2=chi2, held=held, lam=lam, mu=mu,
                                        objective=objective, parts=parts,
                                        seconds=seconds,
                                        cg=[sum(h['cg'] for h in L['history'][1:]) for L in lv])
            show(log, res, wraps, chi2, args.data)
            torch.save(c.cpu(), os.path.join(args.out, name.replace(', ', '_').replace(' ', '-')
                                              + '.pt'))
            if 'derivative_check' not in report:
                report['derivative_check'] = chk = ns.derivative_check(lv[0])
                log('J^T r against autograd: reverse mode {reverse:.1e}, forward mode '
                    '{forward:.1e} (relative)'.format(**chk))
            with open(os.path.join(args.out, 'report.json'), 'w') as fh:
                json.dump(report, fh, indent=1)


if __name__ == '__main__':
    main()
