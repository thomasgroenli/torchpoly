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
D = 2                              # spatial dimensions: fields u_x, u_z, then p


# ---------------------------------------------------------------------------
# Splines on a box, any number of spatial dimensions.
# ---------------------------------------------------------------------------

class Box(ns.Splines):
    """Cubic B-splines on the box lo + [0, cells_d h_d] per spatial axis (uniform
    knots continuing 3 cells past the box: cells_d + 3 coefficients) and on
    [0, T] (nt cells, nt + 3 coefficients), as navier_stokes.Splines. axes
    names the spatial derivatives ('xz': operators 'x', 'z', 'xx', ...). h:
    the cell size, one for all axes or one per axis (hs); h itself is then the
    first axis's (the in-plane size of a slab, Slab). periodic: time is
    periodic with period T (nt cells, nt coefficients; torchpoly's knot
    vectors wrap at their seam), as for one cardiac cycle."""

    def __init__(self, lo, cells, h, nt, T, dev, dtype, axes='xz', periodic=False):
        self.axes, self.D, self.periodic = axes, len(axes), periodic
        self.n, self.nt, self.T, self.dev, self.dtype = None, nt, T, dev, dtype
        hs = tuple(float(v) for v in h) if np.ndim(h) else (float(h),) * self.D
        self.basis, self.lo, self.hs, self.h, self.ht = 'cubic', tuple(lo), hs, hs[0], T / nt
        kt = (torchpoly.KnotVector(np.linspace(0, T, nt + 1)) if periodic
              else knot_vectors(1, nt, 1.0, T)[1])
        self.knots = tuple(torchpoly.KnotVector(lo_ + h_ * np.arange(k + 4))
                           for lo_, h_, k in zip(lo, hs, cells)) + (kt,)
        self.shape = tuple(cells) + (nt,)
        self.extents = tuple(k + 3 for k in cells) + (nt if periodic else nt + 3,)
        self.deg = (3,) * self.D
        self._ops = {}
        self.ops = {o: self.op(o, self.deg) for o in 'v' + axes + 't'}

    def op(self, o, deg, dtype=None):
        dtype = dtype or self.dtype
        if (o, deg, dtype) not in self._ops:
            if isinstance(o, tuple):
                op = self.op(o[0], deg, dtype).times(self.op(o[1], deg, dtype))
            else:
                pieces = [CUBIC] * (self.D + 1)
                for v in o:
                    if v != 'v':
                        d = (self.axes + 't').index(v)
                        pieces[d] = derivative(pieces[d], 1, self.hs[d] if d < self.D else self.ht)
                op = ns.Op(pieces, self.knots, self.dev, dtype)
                assert tuple(b.extent for b in op.bases) == self.extents
            self._ops[o, deg, dtype] = op
        return self._ops[o, deg, dtype]

    def groups(self, F):
        return [(slice(0, F), self.deg)]

    def encode(self, x, t):
        iv, fr = torchpoly.encode(self.knots, torch.cat([x, t[:, None]], 1).double())
        return iv, fr.to(self.dtype)

    def span(self, d):
        return ((self.lo[d], self.lo[d] + self.shape[d] * self.hs[d]) if d < self.D
                else (0.0, self.T))

    def gauss(self, g=2, cells=None):
        """prod(g) Gauss-Legendre points per cell (all cells, or cells (m, D + 1)),
        g the count per dimension (one for all, or D + 1): interval, frac and the
        square root of the quadrature weight."""
        nd = self.D + 1
        gs = tuple(g) if np.ndim(g) else (g,) * nd
        rules = [np.polynomial.legendre.leggauss(k) for k in gs]
        rules = [((s + 1) / 2, w / 2) for s, w in rules]
        if cells is None:
            cells = np.stack(np.meshgrid(*[np.arange(k) for k in self.shape], indexing='ij'),
                             -1).reshape(-1, nd)
        sub = np.stack(np.meshgrid(*[np.arange(k) for k in gs], indexing='ij'), -1).reshape(-1, nd)
        iv = torch.tensor(cells, dtype=torch.int32, device=self.dev).repeat_interleave(len(sub), 0)
        frac = np.stack([rules[d][0][sub[:, d]] for d in range(nd)], 1)
        wq = np.prod(np.stack([rules[d][1][sub[:, d]] for d in range(nd)], 1), 1)
        fr = torch.tensor(frac, dtype=self.dtype, device=self.dev).repeat(len(cells), 1)
        sw = np.sqrt(wq * np.prod(self.hs) * self.ht)
        return iv, fr, torch.tensor(sw, dtype=self.dtype, device=self.dev).repeat(len(cells))

    def position(self, iv, fr):
        """Points x (m, D) and times t (m,) of (interval, frac)."""
        lo = torch.tensor(self.lo, dtype=torch.float64, device=self.dev)
        y = iv.double() + fr.double()
        hs = torch.tensor(self.hs, dtype=torch.float64, device=self.dev)
        return lo + y[:, :self.D] * hs, y[:, self.D] * self.ht

    def plane(self, o, x, t, c):
        """Operator o of the splines c at points x (m, 2) of the imaging plane
        (x, z) at times t, in the 2D layout (u_x, u_z, p): (m, 3, S). A slab
        (axes 'xyz', Slab) is read at y = 0."""
        if self.axes == 'xyz':
            x = torch.stack([x[:, 0], torch.zeros_like(x[:, 0]), x[:, 1]], 1)
            return self.at(o, x, t, c)[:, [0, 2, 3]]
        return self.at(o, x, t, c)[:, :3]

    def prolongation(self, coarse):
        """Per dimension, the matrix (extent, coarse extent), float64 on the CPU,
        taking the coarse splines' coefficients to these splines' (exactly when
        the knots nest): least squares at sample points."""
        rng = np.random.default_rng(0)
        out = []
        for d in range(self.D + 1):
            xs = torch.tensor(rng.uniform(*self.span(d), 8 * self.extents[d]))
            fine, crs = self.collocation(d, xs), coarse.collocation(d, xs)
            R = torch.linalg.lstsq(fine, crs).solution
            assert float((fine @ R - crs).abs().max()) < 1e-10, 'the knots do not nest'
            out.append(R)
        return out

    def prolong(self, c, coarse):
        """Coarse coefficients -> these splines, exactly when the knots nest."""
        g = c
        for d, R in enumerate(self.prolongation(coarse)):
            g = torch.tensordot(R.to(self.dev, self.dtype), g, dims=([1], [d])).movedim(0, d)
        return g


def levels(domain, h, ht, T, dev, dtype, ladder=((2, 2),), multiple=None, periodic=False):
    """Splines coarse to fine on the domain's bounding box: the finest with
    cells of about h and ht, then one coarser level per (space factor, time
    factor) of ladder, coarsest first, with that many times larger cells (the
    knots nest). The finest counts are rounded up to multiples of multiple
    (space, time; default the ladder's largest factors). periodic: in time
    (Box)."""
    slab = isinstance(domain, Slab)
    lo, hi = (domain.plane if slab else domain).bounds()
    qs, qt = multiple or (max([1] + [s for s, _ in ladder]), max([1] + [t for _, t in ladder]))
    for s, t in ladder:
        assert qs % s == 0 and qt % t == 0, f'factor {(s, t)} does not divide {(qs, qt)}'
    cells = [qs * math.ceil((b - a) / (qs * h)) for a, b in zip(lo, hi)]
    nt = qt * math.ceil(T / (qt * ht))
    assert not periodic or nt // max([1] + [t for _, t in ladder]) >= 4, \
        'a periodic level needs 4 time cells at least (the cubic support)'
    h = max((b - a) / k for a, b, k in zip(lo, hi, cells))
    if slab:        # the slab's thickness and cells stay; only (x, z) coarsen
        H, ny = domain.thickness, domain.ny
        return [Box((lo[0], -H / 2, lo[1]), (cells[0] // s, ny, cells[1] // s),
                    (h * s, H / ny, h * s), nt // t, T, dev, dtype, axes='xyz',
                    periodic=periodic)
                for s, t in list(ladder) + [(1, 1)]]
    return [Box(lo, [k // s for k in cells], h * s, nt // t, T, dev, dtype, periodic=periodic)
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
    components).

    A slab (axes 'xyz', Slab) gets the same gauge on u_y (dy, dysum): a uniform
    flow through the open faces, u_y = f(t), with p = -y f'(t), meets every row
    (momentum, mass, wall and readings: their directions have no y part), so
    like p's level it is set by a gauge, its weighted mean zero."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.field = len(self.sp.shape) - 1
        self.dims = tuple(range(self.field))
        self.through = 1 if getattr(self.sp, 'axes', None) == 'xyz' else None
        self.d = None

    def gauges(self):
        """(field, d, dsum) per gauge: p's, then a slab's u_y."""
        out = [(self.field, self.d, self.dsum)]
        if self.through is not None:
            out.append((self.through, self.dy, self.dysum))
        return out

    def _means(self, c):
        return [(f, d, (d * c[..., f, :]).sum(self.dims) / s, s) for f, d, s in self.gauges()]

    def mean(self, c):
        return (self.d * c[..., self.field, :]).sum(self.dims) / self.dsum

    def objective(self, c):
        out = super().objective(c)
        for _, _, m, s in self._means(c):
            out = out + 0.5 * (s * m.square()).sum(0)
        return out

    def linearize(self, c):
        obj, g = super().linearize(c)
        if self.d is None:
            diag = super().diag()
            self.d = diag[..., self.field, :]
            self.dsum = self.d.sum(self.dims)
            if self.through is not None:
                self.dy = diag[..., self.through, :]
                self.dysum = self.dy.sum(self.dims)
        for f, d, m, s in self._means(c):
            g[..., f, :] += d * m
            obj = obj + 0.5 * (s * m.square()).sum(0)
        return obj, g

    def normal(self, v):
        out = super().normal(v)
        for f, d, m, _ in self._means(v):
            out[..., f, :] += d * m
        return out

    def diag(self):
        out = super().diag()
        for f, d, s in self.gauges():
            out[..., f, :] += d.square() / s
        return out


# ---------------------------------------------------------------------------
# Rows.
# ---------------------------------------------------------------------------

def second_order(nu, lam, axes='xz', source=False, lam_mass=None):
    """Momentum (convective form) and mass rows on (u, p), (m, D + 1, S), times
    sqrt(lam) and the square root of the quadrature weight. Operators v, the
    axes, t and the axes' second derivatives (physics).
    source: the mass rows are div u - s, s the field after p (the in-plane
    divergence that out-of-plane flow makes: s = -dv/dy for v the velocity
    across the plane; see source_rows). lam_mass: the mass rows' own weight
    (default lam)."""
    lm = lam if lam_mass is None else lam_mass
    nd = len(axes)

    def fn(F, aux):
        u = F['v'][:, :nd]
        advection = sum(u[:, i:i + 1] * F[a][:, :nd] for i, a in enumerate(axes))
        grad_p = torch.stack([F[a][:, nd] for a in axes], 1)
        laplacian = sum(F[a + a][:, :nd] for a in axes)
        momentum = F['t'][:, :nd] + advection + grad_p - nu * laplacian
        mass = sum(F[a][:, i] for i, a in enumerate(axes))
        if source:
            mass = mass - F['v'][:, nd + 1]
        r = torch.cat([momentum, math.sqrt(lm / lam) * mass[:, None]], 1)
        return r * (math.sqrt(lam) * aux['sw'])[:, None, None]
    fn.nu, fn.lam, fn.axes = nu, lam, axes
    return fn


def oseen(nu, lam, rho, axes='xz'):
    """second_order's rows with the convecting velocity given, aux 'w' (m, D,
    S), so linear in (u, p), followed by the coupling rows sqrt(rho) (u - w +
    s), aux 's' (m, D, S) the scaled multiplier; all times the square root of
    the quadrature weight (split_convection)."""
    nd = len(axes)

    def fn(F, aux):
        u, w = F['v'][:, :nd], aux['w']
        advection = sum(w[:, i:i + 1] * F[a][:, :nd] for i, a in enumerate(axes))
        grad_p = torch.stack([F[a][:, nd] for a in axes], 1)
        laplacian = sum(F[a + a][:, :nd] for a in axes)
        momentum = F['t'][:, :nd] + advection + grad_p - nu * laplacian
        mass = sum(F[a][:, i] for i, a in enumerate(axes))
        r = torch.cat([math.sqrt(lam) * momentum, math.sqrt(lam) * mass[:, None],
                       math.sqrt(rho) * (u - w + aux['s'])], 1)
        return r * aux['sw'][:, None, None]
    return fn


def source_rows(lam, a, L, T, axes='xz'):
    """The penalty on the source s (second_order's source=True; the field
    after p), (m, D + 2, S): sqrt(lam) sw (a s, L ds/dx_i, T ds/dt). Divergence
    smoother than about L in space and T in time costs less as s than in the
    mass rows; rougher divergence costs more. a: s's own size, relative to the
    mass rows."""
    nd = len(axes)

    def fn(F, aux):
        r = torch.stack([a * F['v'][:, nd + 1]] + [L * F[x][:, nd + 1] for x in axes]
                        + [T * F['t'][:, nd + 1]], 1)
        return r * (math.sqrt(lam) * aux['sw'])[:, None, None]
    return fn


def shear_rows(lam, k):
    """A slab's penalty on its in-plane velocity's variation across the
    thickness (Slab; fields u_x, u_y, u_z, p), (m, 2, S): sqrt(lam) sw k
    du_i/dy for i = x, z. k is a velocity: the rows weigh as the force u_y
    du/dy that flow through the plane makes where u_y = k, the freedom that
    lets a slab's in-plane flow escape the plane's momentum."""
    def fn(F, aux):
        g = F['y']
        r = k * torch.stack([g[:, 0], g[:, 2]], 1)
        return r * (math.sqrt(lam) * aux['sw'])[:, None, None]
    return fn


def through_rows(W):
    """A slab's penalty on flow through the imaging plane (Slab; fields u_x,
    u_y, u_z, p), (m, 1, S): sqrt(W) sw u_y. W weighs u_y (cm per 10 ms = m/s)
    as lam weighs a momentum residual (cm per (10 ms)^2): with W = lam, u_y of
    0.1 m/s costs as much as a typical momentum term in the in vivo clip, about
    0.1 cm per (10 ms)^2. 0: no penalty; larger: flow held to the plane."""
    def fn(F, aux):
        return F['v'][:, 1:2] * (math.sqrt(W) * aux['sw'])[:, None, None]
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


class Slab:
    """A thick slice: the in-plane domain (points (x, z)) extruded across the
    elevation y in [-H/2, H/2], ny cells; points are (x, y, z). The faces y =
    +-H/2 are open: no rows there, flow crosses them freely. The physics and
    wall rows are averaged across the thickness (weights divided by H), so lam
    and mu keep their 2D meaning; the readings lie on the plane y = 0
    (Readings.lift). The wall is the in-plane wall extruded (normals in-plane).
    gauss: Gauss points per cell and dimension (x, y, z, t): across the slab
    more points than the ny + 3 coefficients (ny gy >= ny + 4), else a profile
    in y vanishing at all of them is free of the physics rows and still seen by
    the readings at y = 0."""

    def __init__(self, plane, H, ny):
        self.plane, self.thickness, self.ny = plane, float(H), int(ny)
        self.static = getattr(plane, 'static', True)
        self.gy = max(2, math.ceil((self.ny + 4) / self.ny))
        self.gauss = (2, self.gy, 2, 2)

    def inside(self, x, t=None):
        return self.plane.inside(x[:, [0, 2]], t)

    def level(self, x, t=None):
        return self.plane.level(x[:, [0, 2]], t)

    def wall(self, spacing, t=None):
        """plane.wall's points at the slab's Gauss points across y, weights dl dy / H."""
        x, n, dl, uw = self.plane.wall(spacing, t)
        s, w = np.polynomial.legendre.leggauss(self.gy)
        hy = self.thickness / self.ny
        ys = (-self.thickness / 2 + (np.arange(self.ny)[:, None] + (s + 1) / 2) * hy).ravel()
        wy = np.tile(w / 2 * hy, self.ny) / self.thickness
        f64 = dict(dtype=torch.float64, device=x.device)
        ys, wy = torch.tensor(ys, **f64), torch.tensor(wy, **f64)
        m, k = x.shape[0], ys.shape[0]
        lift = lambda a, y: torch.stack([a[:, 0], y, a[:, 1]], 1)  # noqa: E731
        x3 = lift(x.repeat(k, 1), ys.repeat_interleave(m))
        zero = torch.zeros(m * k, **f64)
        return (x3, lift(n.repeat(k, 1), zero.to(n.dtype)), dl.repeat(k) * wy.repeat_interleave(m),
                lift(uw.repeat(k, 1), zero.to(uw.dtype)))


def out_of_plane(sp, x, t, c):
    """A slab's flow across the imaging plane at plane points x (m, 2), times
    t, per channel: the rms of u_y at y = 0 and at the faces, of the in-plane u
    at y = 0, of s = -du_y/dy at y = 0 (the in-plane divergence out-of-plane
    flow allows; in 1 / (10 ms)) and of the in-plane velocity gradient (its
    Frobenius norm / sqrt 2, the same units)."""
    def at(o, y):
        x3 = torch.stack([x[:, 0], torch.full_like(x[:, 0], y), x[:, 1]], 1)
        return sp.at(o, x3, t, c).double()
    H = sp.span(1)[1] - sp.span(1)[0]
    rms = lambda a: a.square().mean(0).sqrt().tolist()                  # noqa: E731
    v0, gx, gz = at('v', 0.0), at('x', 0.0), at('z', 0.0)
    grad = torch.stack([gx[:, 0], gx[:, 2], gz[:, 0], gz[:, 2]], 1).square().sum(1) / 2
    return dict(uy=rms(v0[:, 1]), uy_faces=rms(torch.cat([at('v', -H / 2)[:, 1],
                                                          at('v', H / 2)[:, 1]])),
                u=rms(v0[:, [0, 2]].square().sum(1).sqrt()), s=rms(at('y', 0.0)[:, 1]),
                grad=grad.mean(0).sqrt().tolist())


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
    hs = torch.tensor(sp.hs, dtype=torch.float64, device=sp.dev)
    x = (lo + (idx[:, None].double() + pts) * hs).reshape(-1, nd)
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


def physics(sp, domain, fn, reach=math.inf, fine=None):
    """Rows fn at the Gauss points of the cells meeting the domain; with reach
    finite, only those at most reach * h outside it at their own time.
    fine: the finest splines. A coarser level then takes as many points per
    cm as fine (per ms too if the domain moves), at most 8 per cell and
    axis: with 2 per axis a coarse cell the wall cuts may have one point or
    none inside, which leaves its cubic free there, unseen by the coarse rows
    and not by the finer levels'."""
    g = [int(v) for v in np.broadcast_to(getattr(domain, 'gauss', 2), (sp.D + 1,))]
    if fine is not None:
        moving = not getattr(domain, 'static', True)
        ratio = [sp.hs[d] / fine.hs[d] for d in range(sp.D)] + [sp.ht / fine.ht if moving else 1]
        g = [min(8, max(k, round(k * r))) for k, r in zip(g, ratio)]
    iv, fr, sw = sp.gauss(tuple(g), cells(sp, domain))
    sw = sw / math.sqrt(getattr(domain, 'thickness', 1.0))
    if reach < math.inf:
        x, t = sp.position(iv, fr)
        keep = domain.level(x, t) <= reach * sp.h
        iv, fr, sw = iv[keep], fr[keep], sw[keep]
    ops = ('v',) + tuple(sp.axes) + ('t',) + tuple(a + a for a in sp.axes)
    return ns.Block(sp, iv, fr, ops, fn, dict(sw=sw))


def source(sp, domain, lam, a, L, T, reach=math.inf, fine=None):
    """source_rows at the physics rows' points (physics)."""
    blk = physics(sp, domain, source_rows(lam, a, L, T, sp.axes), reach, fine)
    return ns.Block(sp, blk.iv, blk.fr, ('v',) + tuple(sp.axes) + ('t',), blk.fn, blk.aux)


def shear(sp, domain, lam, k, reach=math.inf, fine=None):
    """shear_rows at the physics rows' points (physics)."""
    blk = physics(sp, domain, shear_rows(lam, k), reach, fine)
    return ns.Block(sp, blk.iv, blk.fr, ('y',), blk.fn, blk.aux)


def through(sp, domain, W, reach=math.inf, fine=None):
    """through_rows at the physics rows' points (physics)."""
    blk = physics(sp, domain, through_rows(W), reach, fine)
    return ns.Block(sp, blk.iv, blk.fr, ('v',), blk.fn, blk.aux)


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

    def lift(self):
        """Onto a slab's plane y = 0 (Slab): positions and directions (x, 0, z)."""
        z = lambda a: torch.stack([a[:, 0], torch.zeros_like(a[:, 0]), a[:, 1]], 1)  # noqa: E731
        self.x, self.n = z(self.x), z(self.n)
        return self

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
# The normal matrix, assembled: a direct preconditioner for the small levels.
# ---------------------------------------------------------------------------

class Assembly:
    """A problem's Gauss-Newton matrix J^T J + eps (+ the gauge), dense, per
    channel. A point's rows touch the order^(D+1) coefficients of its cell
    (each of the F fields), so per block the points are grouped by cell and
    each cell's sum of J_loc^T J_loc is one batched product, added into the
    matrix at the cell's coefficients. J_loc is sum_o (d rows / d F_o) phi_o:
    the rows' Jacobian in the features at the problem's linearization (one
    jvp per operator and field) times the operators' local basis values,
    which are the points' own and fixed (from torchpoly, axis by axis).

    sp: other splines whose functions lie in the problem's (nested knots), for
    the Galerkin matrix P^T J^T J P of the rows on them: the same rows at the
    same points, with sp's local basis values. matrix() then holds the rows'
    part only (the caller adds P^T (eps + gauge) P)."""

    def __init__(self, prob, batch_bytes=1 << 29, sp=None):
        sp = sp or prob.sp
        self.prob, self.sp, self.F, self.batch_bytes = prob, sp, prob.F, batch_bytes
        self.own = sp is prob.sp
        self.ext = sp.extents
        self.N = math.prod(self.ext) * prob.F
        self.blocks = [self._static(b) for b in prob.blocks]

    def _static(self, b):
        """Per chunk: the local values phi_o (m, L) per operator, the points
        sorted by cell (order, cell slot, slot within the cell, cell count, the
        largest), and each cell's coefficients (cells, L) flat over the extents."""
        sp, out = self.sp, []
        for s, _ in b.chunks():
            iv, fr = b.part(b.iv, s), b.part(b.fr, s)
            if not self.own:                    # the points' intervals on sp
                iv, fr = sp.encode(*self.prob.sp.position(iv, fr))
            m, nd = iv.shape
            phi, local = {}, None
            for o in b.ops:
                vals, ks = [], []
                for d, basis in enumerate(sp.op(o, sp.deg).bases):
                    eye = torch.eye(basis.extent, dtype=fr.dtype, device=fr.device)
                    dense = torchpoly.forward([basis], iv[:, d:d + 1], fr[:, d:d + 1], eye)
                    k = (iv[:, d:d + 1].long() + torch.arange(basis.order, device=iv.device)) \
                        % basis.extent
                    v = dense.gather(1, k)
                    assert float((dense.abs().sum(1) - v.abs().sum(1)).abs().max()) \
                        <= 1e-5 * float(dense.abs().max()) + 1e-30, 'support is not iv .. iv + order'
                    vals.append(v), ks.append(k)
                p, idx = vals[0], ks[0]
                for v, k, e in zip(vals[1:], ks[1:], self.ext[1:]):
                    p = (p[:, :, None] * v[:, None, :]).reshape(m, -1)
                    idx = (idx[:, :, None] * e + k[:, None, :]).reshape(m, -1)
                assert local is None or bool((local == idx).all()), 'operators differ in support'
                phi[o], local = p, idx
            # The cell key over the extents, not the cell counts: a point at the end
            # of an axis (t = T) has interval index = cell count, one past the last cell.
            key = iv[:, 0].long()
            for d in range(1, nd):
                key = key * self.ext[d] + iv[:, d].long()
            order = torch.argsort(key)
            ks = key[order]
            first = torch.ones_like(ks, dtype=torch.bool)
            first[1:] = ks[1:] != ks[:-1]
            slot = torch.cumsum(first.long(), 0) - 1
            starts = first.nonzero()[:, 0]
            within = torch.arange(m, device=ks.device) - starts[slot]
            counts = torch.diff(torch.cat([starts, starts.new_tensor([m])]))
            out.append(dict(s=s, phi=phi, order=order, slot=slot, within=within,
                            cells=int(starts.shape[0]), largest=int(counts.max()),
                            coef=local[order[starts]]))
        return out

    def matrix(self, ch):
        """Channel ch's matrix (N, N), in the splines' dtype."""
        prob, F, dev, dt = self.prob, self.F, self.sp.dev, self.sp.dtype
        H = torch.zeros(self.N, self.N, dtype=dt, device=dev)
        fields = torch.arange(F, device=dev)
        for Hc, coef in self.cells(ch):
            g = (coef[:, :, None] * F + fields).reshape(coef.shape[0], -1)
            H.index_put_((g[:, :, None], g[:, None, :]), Hc, accumulate=True)
        if not self.own:
            return H
        H.diagonal().add_(prob.eps)
        if getattr(prob, 'd', None) is not None:    # Gauged: per time coefficient, d d^T / sum(d)
            ext = self.ext
            space = math.prod(ext[:-1])
            for field, d, dsum in prob.gauges():
                idx = (torch.arange(space, device=dev)[:, None] * ext[-1]
                       + torch.arange(ext[-1], device=dev)) * F + field            # (space, Et)
                dl = d[..., ch].reshape(space, ext[-1])
                G = dl.T[:, :, None] * dl.T[:, None, :] / dsum[:, ch, None, None]  # (Et, sp, sp)
                g = idx.T
                H.index_put_((g[:, :, None], g[:, None, :]), G, accumulate=True)
        return H

    def cells(self, ch):
        """Channel ch's rows, cell by cell: each cell's sum of J_loc^T J_loc
        (cells, L F, L F), local coefficient-major and field fastest, with the
        cells' coefficients (cells, L) flat over the extents; in batches of
        about batch_bytes."""
        prob, F, dev, dt = self.prob, self.F, self.sp.dev, self.sp.dtype
        for b, parts in zip(prob.blocks, self.blocks):
            for P, (_, fn), Fc in zip(parts, b.chunks(), b.F):
                m = P['order'].shape[0]
                J = None
                for o in b.ops:
                    for f in range(F):
                        t = {k: torch.zeros_like(v) for k, v in Fc.items()}
                        t[o][:, f] = 1
                        col = torch.func.jvp(fn, (Fc,), (t,))[1][..., ch]       # (m, R)
                        if J is None:
                            J = torch.zeros(m, col.shape[1], P['phi'][o].shape[1], F,
                                            dtype=dt, device=dev)
                        J[..., f] += col[:, :, None] * P['phi'][o][:, None, :]
                R, LF = J.shape[1], J.shape[2] * F
                J = J[P['order']].reshape(m, R, LF)
                per = max(1, self.batch_bytes // (P['largest'] * R * LF * J.element_size()))
                for c0 in range(0, P['cells'], per):
                    c1 = min(P['cells'], c0 + per)
                    sel = (P['slot'] >= c0) & (P['slot'] < c1)
                    pad = torch.zeros(c1 - c0, P['largest'], R, LF, dtype=dt, device=dev)
                    pad[P['slot'][sel] - c0, P['within'][sel]] = J[sel]
                    pad = pad.reshape(c1 - c0, -1, LF)
                    yield torch.bmm(pad.transpose(1, 2), pad), P['coef'][c0:c1]


class Direct:
    """The direct preconditioner of one level: the assembled matrix's Cholesky
    factor per channel (float64 up to n64 unknowns, else float32 with a
    relative diagonal shift if needed), refactored at the first step and
    whenever the previous CG took more than `refresh` iterations; applied by
    two triangular solves. Pass as gauss_newton's precond."""

    def __init__(self, refresh=5, n64=8192):
        self.refresh, self.n64 = refresh, n64
        self.asm, self.L, self.log = None, None, []

    def __call__(self, prob, step, last_its, shift=0.0):
        # shift (Levenberg-Marquardt's mu) is ignored: solve_stages damps no direct level.
        if self.asm is None:
            self.asm = Assembly(prob)
        if self.L is None or last_its > self.refresh:
            self.L = [self._factor(self.asm.matrix(s)) for s in range(prob.S)]
            self.log.append(step)
        return self.apply

    def _factor(self, H):
        dt = torch.float64 if self.asm.N <= self.n64 else torch.float32
        H = H.to(dt)
        diag = H.diagonal().clone()
        for shift in (0.0, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3):
            A = H if shift == 0 else H + torch.diag(shift * diag)
            L, info = torch.linalg.cholesky_ex(A)
            if int(info) == 0:
                return L
        raise RuntimeError('Direct: no Cholesky factor')

    def apply(self, r):
        out = torch.empty_like(r)
        for s, L in enumerate(self.L):
            v = r[..., s].reshape(-1, 1).to(L.dtype)
            v = torch.linalg.solve_triangular(L, v, upper=False)
            v = torch.linalg.solve_triangular(L.mT, v, upper=True)
            out[..., s] = v.reshape(r.shape[:-1]).to(r.dtype)
        return out


def _cholesky(A, what, shifts=(0.0, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3)):
    """Cholesky factors of a batch of SPD matrices (..., n, n); a matrix whose
    factorization fails gets the smallest relative diagonal shift that works."""
    diag = A.diagonal(dim1=-2, dim2=-1)
    L, info = torch.linalg.cholesky_ex(A)
    for shift in shifts[1:]:
        bad = info != 0
        if not bool(bad.any()):
            return L
        Ls, info_s = torch.linalg.cholesky_ex(A[bad] + torch.diag_embed(shift * diag[bad]))
        L[bad], info[bad] = Ls, info_s
    if bool((info != 0).any()):
        raise RuntimeError(f'{what}: no Cholesky factor')
    return L


class Schwarz:
    """Two-level additive Schwarz preconditioner of one level, per time
    coefficient: the slow modes of Jacobi there are local in time and couple
    the fields (in vivo, 2026-12-15).

    Local: overlapping patches of patch^D spatial coefficients at one time
    index, all F fields, each block of J^T J + eps (+ the gauge) inverted
    exactly. The blocks come from the cells' J_loc^T J_loc (Assembly.cells):
    their same-time entries go into a per-coefficient neighbour table (offsets
    up to 3 per spatial axis, so patch <= 4), from which the patches gather.

    Coarse: the splines `coarse` times coarser in space with the same time
    cells, Galerkin: P^T (J^T J + eps + gauge) P, from the rows at their
    points on the coarse basis (Assembly(sp=...)), dense, inverted in float32
    (in 3D+t it would be block-banded in time).

    M^-1 r = sum_patches R_k^T A_k^-1 R_k r + P A_c^-1 P^T r. Assembled at
    the first step and again whenever the previous CG took more than refresh
    iterations. With Levenberg-Marquardt's shift mu (the system J^T J + mu D,
    D its diagonal) the blocks get mu times their diagonal and the coarse
    matrix mu P^T D P; refactored, not reassembled, when mu moves out of a
    factor 10 of the factored one. Pass as gauss_newton's precond; reads only
    its own tensors when applied, so CG may run as a CUDA graph."""

    def __init__(self, coarse, patch=4, stride=3, refresh=60, batch_bytes=1 << 27):
        assert patch <= 4, 'the neighbour table holds offsets up to 3'
        self.coarse, self.patch, self.stride, self.refresh = coarse, patch, stride, refresh
        self.batch_bytes = batch_bytes
        self.ready, self.A, self.shift = False, None, None
        self.log, self.factors, self.seconds = [], 0, 0.0

    @staticmethod
    def _near(a, b):
        tiny = 1e-8
        return (a <= tiny and b <= tiny) or (a > tiny and b > tiny and 0.1 <= a / b <= 10)

    def __call__(self, prob, step, last_its, shift=0.0):
        if not self.ready:
            self._static(prob)
        build = self.A is None or last_its > self.refresh
        if build or not self._near(shift, self.shift):
            ns.sync(prob.sp.dev)
            tic = time.perf_counter()
            if build:
                self._assemble(prob)
                self.log.append(step)
            self._factor(shift, prob.sp.dtype)
            ns.sync(prob.sp.dev)
            self.seconds += time.perf_counter() - tic
        return self.apply

    def _static(self, prob):
        sp, F, dev = prob.sp, prob.F, prob.sp.dev
        D, ext = sp.D, sp.extents
        self.F, self.D, self.ext, self.S = F, D, ext, prob.S
        Et, sx = ext[-1], ext[:D]
        self.Ssp = math.prod(sx)
        W = 7 ** D                                          # neighbour offsets per site
        self.W = W
        # A cell's local unknowns: 4^(D+1) coefficients (time fastest), F fields fastest.
        loc = torch.stack(torch.meshgrid(*[torch.arange(4, device=dev)] * (D + 1),
                                         indexing='ij'), -1).reshape(-1, D + 1)
        LF = loc.shape[0] * F
        lo, fo = torch.arange(LF, device=dev) // F, torch.arange(LF, device=dev) % F
        a, b = (loc[lo][:, None, D] == loc[lo][None, :, D]).nonzero(as_tuple=True)
        off = torch.zeros_like(a)
        for d in range(D):
            off = off * 7 + (loc[lo[b], d] - loc[lo[a], d] + 3)
        self.pa, self.pb, self.la = a, b, lo[a]
        self.pkey = (off * F + fo[a]) * F + fo[b]
        self.asm = Assembly(prob, self.batch_bytes)
        # Patches: spatial coefficient sets (np, P), flat over the spatial extents.
        p, s = self.patch, self.stride
        starts = [sorted(set(range(0, e - p + 1, s)) | {e - p}) for e in sx]
        grids = torch.stack(torch.meshgrid(*[torch.tensor(st, device=dev) for st in starts],
                                           indexing='ij'), -1).reshape(-1, D)
        cell = torch.stack(torch.meshgrid(*[torch.arange(p, device=dev)] * D,
                                          indexing='ij'), -1).reshape(-1, D)
        coord = grids[:, None, :] + cell[None, :, :]                        # (np, P, D)
        flat = torch.zeros(coord.shape[:2], dtype=torch.long, device=dev)
        for d in range(D):
            flat = flat * sx[d] + coord[..., d]
        self.np_, self.P = coord.shape[0], coord.shape[1]
        self.m = self.P * F
        doff = torch.zeros(self.np_, self.P, self.P, dtype=torch.long, device=dev)
        for d in range(D):
            doff = doff * 7 + (coord[:, None, :, d] - coord[:, :, None, d] + 3)
        f = torch.arange(F, device=dev)
        site = flat * Et                                                    # slice 0
        g = (((site[:, :, None, None, None] * W + doff[:, :, None, :, None]) * F
              + f[None, None, :, None, None]) * F + f[None, None, None, None, :])
        self.gidx = g.expand(self.np_, self.P, F, self.P, F).reshape(self.np_, self.m, self.m)
        self.pidx = (flat[:, :, None] * F + f).reshape(self.np_, self.m)    # into a slice (Ssp F)
        self.pflat = flat
        # The coarse splines and the prolongation on the spatial axes.
        assert all(k % self.coarse == 0 for k in sp.shape[:D]), (sp.shape, self.coarse)
        crs = Box(sp.lo, [k // self.coarse for k in sp.shape[:D]], sp.h * self.coarse, sp.nt,
                  sp.T, dev, sp.dtype, sp.axes, periodic=getattr(sp, 'periodic', False))
        R = [Rd.to(dev) for Rd in sp.prolongation(crs)[:D]]
        for Rd in R:
            Rd[Rd.abs() < 1e-12] = 0
        self.R64, self.R = R, [Rd.to(sp.dtype) for Rd in R]
        self.cext = crs.extents
        self.casm = Assembly(prob, self.batch_bytes, crs)
        self.ready = True

    def _assemble(self, prob):
        """Per channel (the pressure's gauge only; a slab's u_y gauge is left to CG):
        the patch blocks of J^T J + eps (+ gauge), float64 (Et np, m, m);
        the coarse matrix P^T (J^T J + eps + gauge) P, float64; and P^T D P on
        the coarse unknowns (Sc, Sc, Et, F) for the shift."""
        F, D, Et, W, dev = self.F, self.D, self.ext[-1], self.W, prob.sp.dev
        d = getattr(prob, 'd', None)
        Sc = math.prod(self.cext[:D])
        idx = ((torch.arange(Sc, device=dev)[:, None, None] * Et
                + torch.arange(Et, device=dev)[None, :, None]) * F
               + torch.arange(F, device=dev)[None, None, :])                   # (Sc, Et, F)
        self.cidx = idx
        G = self.R64[0].T @ self.R64[0]
        for Rd in self.R64[1:]:
            G = torch.kron(G, Rd.T @ Rd)                                        # (Sc, Sc)
        diag = prob.diag()
        self.A, self.M, self.PDP = [], [], []
        for ch in range(self.S):
            # Local blocks.
            nb = torch.zeros(math.prod(self.ext) * W * F * F, dtype=torch.float64, device=dev)
            for Hc, coef in self.asm.cells(ch):
                key = coef[:, self.la] * (W * F * F) + self.pkey
                nb.index_add_(0, key.reshape(-1), Hc[:, self.pa, self.pb].reshape(-1).double())
            lstep = torch.arange(Et, device=dev) * (W * F * F)
            A = nb[self.gidx[None] + lstep[:, None, None, None]]               # (Et, np, m, m)
            del nb
            A.diagonal(dim1=-2, dim2=-1).add_(prob.eps)
            if d is not None:
                dl = d[..., ch].reshape(self.Ssp, Et).double()[self.pflat]     # (np, P, Et)
                Gd = (dl.permute(2, 0, 1)[..., :, None] * dl.permute(2, 0, 1)[..., None, :]
                      / prob.dsum[:, ch, None, None, None].double())           # (Et, np, P, P)
                q = torch.arange(self.P, device=dev) * F + prob.field
                A[:, :, q[:, None], q[None, :]] += Gd
            self.A.append(A.reshape(-1, self.m, self.m))
            # The coarse matrix, Galerkin.
            M = self.casm.matrix(ch).double()
            M[idx[:, None], idx[None, :]] += prob.eps * G[:, :, None, None]
            if d is not None:
                dc = d[..., ch].double()
                for k, Rd in enumerate(self.R64):
                    dc = torch.tensordot(Rd.T, dc, dims=([1], [k])).movedim(0, k)
                dc = dc.reshape(Sc, Et)
                ip = idx[..., prob.field]                                       # (Sc, Et)
                M[ip[:, None, :], ip[None, :, :]] += (dc[:, None, :] * dc[None, :, :]
                                                       / prob.dsum[None, None, :, ch].double())
            self.M.append(M)
            self.PDP.append(self._pdp(diag[..., ch].double()))

    def _pdp(self, Dg):
        """P^T diag(Dg) P on the coarse unknowns, as (Sc, Sc, Et, F): per time index
        and field, sum over the fine spatial coefficients of D times the
        prolongations' products (D spatial axes)."""
        T = Dg                                                                  # (e_0, .., e_D-1, Et, F)
        for k, Rd in enumerate(self.R64):
            # fine axis k (now at position 2k) -> coarse pair (a_k, b_k)
            T = torch.tensordot(T, Rd[:, :, None] * Rd[:, None, :], dims=([2 * k], [0]))
            T = T.movedim((-2, -1), (2 * k, 2 * k + 1))
        # T: (a_0, b_0, a_1, b_1, .., Et, F) -> (Sc, Sc, Et, F)
        D = self.D
        T = T.permute(*[2 * k for k in range(D)], *[2 * k + 1 for k in range(D)], 2 * D, 2 * D + 1)
        Sc = math.prod(self.cext[:D])
        return T.reshape(Sc, Sc, *T.shape[2 * D:])

    def _factor(self, shift, dt):
        """Invert the patch blocks and the coarse matrix with the shift."""
        self.inv, self.cinv = [], []
        idx = self.cidx
        for ch in range(self.S):
            A = self.A[ch].clone()
            A.diagonal(dim1=-2, dim2=-1).mul_(1 + shift)
            inv = torch.cholesky_inverse(_cholesky(A, 'Schwarz patches')).to(dt)
            self.inv.append(0.5 * (inv + inv.mT))
            del A
            M = self.M[ch].clone()
            if shift:
                M[idx[:, None], idx[None, :]] += shift * self.PDP[ch]
            Lc = _cholesky(M.float(), 'Schwarz coarse')
            del M
            cinv = torch.cholesky_inverse(Lc)
            self.cinv.append(0.5 * (cinv + cinv.mT))
        self.shift = shift
        self.factors += 1

    def apply(self, r):
        F, D, Et = self.F, self.D, self.ext[-1]
        out = torch.empty_like(r)
        for ch in range(self.S):
            rc = r[..., ch]                                                    # (ext, F)
            rs = rc.reshape(self.Ssp, Et, F).transpose(0, 1).reshape(Et, self.Ssp * F)
            loc = rs[:, self.pidx].reshape(-1, self.m, 1)
            z = torch.bmm(self.inv[ch], loc).reshape(Et, -1)
            zs = torch.zeros_like(rs).index_add_(1, self.pidx.reshape(-1), z)
            out[..., ch] = zs.reshape(Et, self.Ssp, F).transpose(0, 1).reshape(rc.shape)
            q = rc
            for k, Rd in enumerate(self.R):
                q = torch.tensordot(Rd.T, q, dims=([1], [k])).movedim(0, k)
            v = (self.cinv[ch] @ q.reshape(-1, 1)).reshape(q.shape)
            for k, Rd in enumerate(self.R):
                v = torch.tensordot(Rd, v, dims=([1], [k])).movedim(0, k)
            out[..., ch] += v
        return out


# ---------------------------------------------------------------------------
# The solve.
# ---------------------------------------------------------------------------

def split_convection(prob, c, rho, outer=60, inner=1, rtol=0.0, log=None, **gn):
    """The problem by ADMM on its convection: the physics rows' convecting
    velocity becomes a variable w at their points, held to u there by an
    augmented Lagrangian,

        L(c, w, s) = objective with (w . grad) u + (rho lam / 2) sum sw^2 |u - w + s|^2,

    rho relative to the physics weight lam, s the scaled multiplier. Each
    outer iteration: the u-step, `inner` Gauss-Newton steps on L over c (its
    physics rows are linear in u and p: only the data rows are not); the
    w-step, exact per point, (lam G^T G + rho lam I) w = rho lam (u + s) -
    lam G^T a with G = grad u and a = u_t + grad p - nu lap u; then s += u -
    w. At a fixed point u = w and the multiplier rho lam s carries the
    convection's derivative in w, so c is a stationary point of the problem
    itself (freezing w without s would not be). gn: gauss_newton's options
    for the u-steps. Stops after `outer` iterations, or once an iteration
    changes the problem's objective by less than rtol relative (rtol > 0).
    Returns c and per iteration the problem's objective, CG iterations, |u -
    w| / |u| (weighted by sw^2) and the seconds so far (without these checks)."""
    k = next(i for i, b in enumerate(prob.blocks) if hasattr(b.fn, 'lam'))
    pb = prob.blocks[k]
    nu, lam, axes = pb.fn.nu, pb.fn.lam, pb.fn.axes
    nd, R = len(axes), rho * pb.fn.lam
    obj, _ = prob.linearize(c)             # also fixes the gauge's weights
    F = {o: torch.cat([Fc[o] for Fc in pb.F]) for o in pb.ops}
    w = F['v'][:, :nd].contiguous()
    blk = ns.Block(pb.sp, pb.iv, pb.fr, pb.ops, oseen(nu, lam, R, axes),
                   dict(sw=pb.aux['sw'], w=w, s=torch.zeros_like(w)), pb.chunk)
    split = type(prob)(prob.sp, prob.blocks[:k] + [blk] + prob.blocks[k + 1:], prob.F, prob.S,
                       prob.eps)
    for k in ('d', 'dsum', 'dy', 'dysum'):
        if hasattr(prob, k):
            setattr(split, k, getattr(prob, k))
    sw2 = pb.aux['sw'].square()[:, None, None]
    eye = torch.eye(nd, dtype=c.dtype, device=c.device)
    history = [dict(objective=obj.tolist())]
    seconds = 0.0
    for it in range(outer):
        ns.sync(c.device)
        tic = time.perf_counter()
        c, h = split.gauss_newton(c, steps=inner, rtol=0.0, **gn)
        F = {o: torch.cat([Fc[o] for Fc in blk.F]) for o in blk.ops}   # at the new c
        u, s = F['v'][:, :nd], blk.aux['s']
        G = torch.stack([F[a][:, :nd] for a in axes], 2)               # G[:, k, i] = d_i u_k
        a = (F['t'][:, :nd] + torch.stack([F[x][:, nd] for x in axes], 1)
             - nu * sum(F[x + x][:, :nd] for x in axes))
        A = lam * torch.einsum('mkis,mkjs->msij', G, G) + R * eye
        rhs = R * (u + s).permute(0, 2, 1) - lam * torch.einsum('mkis,mks->msi', G, a)
        w = torch.linalg.solve(A, rhs[..., None])[..., 0].permute(0, 2, 1).contiguous()
        blk.aux['w'], blk.aux['s'] = w, (s + u - w).contiguous()
        ns.sync(c.device)
        seconds += time.perf_counter() - tic
        obj_new = prob.objective(c)
        dims = tuple(range(u.dim() - 1))
        gap = ((sw2 * (u - w).square()).sum(dims) / (sw2 * u.square()).sum(dims)).sqrt()
        cg = sum(x['cg'] for x in h[1:])
        history.append(dict(objective=obj_new.tolist(), cg=cg, gap=gap.tolist(),
                            split=h[-1]['objective'], seconds=seconds))
        if log:
            log(f'    outer {it}: {cg:3d} CG, objective '
                + ' '.join(f'{v:.6g}' for v in obj_new.tolist()) + ', |u - w| / |u| '
                + ' '.join(f'{v:.1e}' for v in gap.tolist()) + f', {seconds:.2f} s')
        done = rtol > 0 and bool(((obj - obj_new).abs() <= rtol * obj_new).all())
        obj = obj_new
        if done:
            break
    return c, history


def solve(spaces, blocks, F, S, log, problem=Gauged, **gn):
    """Coarse to fine: Gauss-Newton (navier_stokes.Problem.gauss_newton, gn its
    options) on each level's splines from the previous level's solution,
    refined. blocks(sp) gives a level's rows."""
    return solve_stages([(sp, blocks) for sp in spaces], F, S, log, problem, **gn)


def solve_stages(stages, F, S, log, problem=Gauged, direct_max=0, direct_refresh=5,
                 schwarz=None, damping=None, split=None, **gn):
    """Gauss-Newton stage by stage, each (sp, blocks) from the previous stage's
    solution (refined when the splines change); blocks(sp) gives the rows. A
    stage with at most direct_max unknowns per channel is preconditioned by
    its assembled matrix (Direct, refactored when CG took more than
    direct_refresh iterations). With schwarz (Schwarz's options: patch,
    stride, refresh), the others by Schwarz with the first stage's spatial
    cells as the coarse space; else by Jacobi. damping: the stages not
    solved by Direct take Levenberg-Marquardt steps from this mu instead of
    the line search (navier_stokes.Problem.levenberg_marquardt). split
    (split_convection's options: rho, outer, inner, rtol): the last stage by
    ADMM on its convection instead."""
    c, prev, out = None, None, []
    first = stages[0][0].shape[:-1]
    for i, (sp, blocks) in enumerate(stages):
        prob = problem(sp, blocks(sp), F, S)
        c = sp.zeros(F, S) if prev is None else c if sp is prev else sp.prolong(c, prev)
        pre, what = None, ''
        if math.prod(sp.extents) * F <= direct_max:
            pre = Direct(direct_refresh)
        elif schwarz is not None and sp.shape[:-1] != first:
            k = sp.shape[0] // first[0]
            assert all(n == k * f for n, f in zip(sp.shape[:-1], first)), (sp.shape, first)
            pre = Schwarz(k, **schwarz)
        ns.sync(sp.dev)
        tic = time.perf_counter()
        admm = split is not None and i == len(stages) - 1 and not isinstance(pre, Direct)
        lm = None if isinstance(pre, Direct) or admm else damping
        if admm:
            inner = {k: v for k, v in gn.items() if k not in ('steps', 'rtol')}
            c, hist = split_convection(prob, c, log=log, precond=pre, **split, **inner)
        else:
            c, hist = prob.gauss_newton(c, log=log, precond=pre, damping=lm, **gn)
        ns.sync(sp.dev)
        seconds = time.perf_counter() - tic
        if isinstance(pre, Direct):
            what = f'; direct, {len(pre.log)} factorizations'
        elif isinstance(pre, Schwarz):
            what = (f'; Schwarz (patches {pre.patch}^{sp.D}, stride {pre.stride}, coarse '
                    f'{pre.coarse}x in space), {len(pre.log)} builds, {pre.factors} '
                    f'factorizations, {pre.seconds:.1f} s')
        if lm:
            refused = sum(1 for h in hist[1:] if not all(h['taken']))
            what += f'; Levenberg-Marquardt, {refused} steps refused, last mu {hist[-1]["mu"][0]:.2g}'
        steps = (f'{len(hist) - 1} ADMM iterations on the convection (rho {split["rho"]:g} '
                 f'lam, {split.get("inner", 1)} Gauss-Newton steps each)' if admm
                 else f'{len(hist) - 1} Gauss-Newton steps')
        log(f'   {" x ".join(map(str, sp.shape))} cells (h {sp.h:.3g}, ht {sp.ht:.3g}): '
            f'{steps}, {sum(h["cg"] for h in hist[1:])} CG '
            f'iterations, {seconds:.1f} s' + what)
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
            v = sp.plane('v', x, t, c)
            gx, gz = sp.plane('x', x, t, c), sp.plane('z', x, t, c)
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
    ap.add_argument('--matched-quadrature', action='store_true',
                    help='coarser levels: as many physics points per cm (per ms if the domain '
                    'moves) as the finest (physics)')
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
    ap.add_argument('--direct-max', type=int, default=0,
                    help='levels with at most this many unknowns per channel: the assembled '
                         'matrix as preconditioner (Direct); 0: none')
    ap.add_argument('--direct-refresh', type=int, default=5,
                    help='refactor when the last CG took more than this many iterations')
    ap.add_argument('--jacobi-floor', type=float, default=0.0,
                    help="Jacobi's diagonal floored at this times the field's median")
    ap.add_argument('--graph', action=argparse.BooleanOptionalAction, default=True,
                    help='CG iterations as CUDA graphs (spacetime.pcg_graph)')
    ap.add_argument('--schwarz', action=argparse.BooleanOptionalAction, default=False,
                    help='levels above the coarsest that are not direct: the two-level '
                         'Schwarz preconditioner (doppler2d.Schwarz) instead of Jacobi')
    ap.add_argument('--schwarz-patch', type=int, default=4, help='patch size (coefficients)')
    ap.add_argument('--schwarz-stride', type=int, default=3, help='patch stride (coefficients)')
    ap.add_argument('--schwarz-refresh', type=int, default=60,
                    help='rebuild when the last CG took more than this many iterations')
    ap.add_argument('--damping', type=float, default=0.0,
                    help='levels not solved directly: Levenberg-Marquardt steps from this mu '
                         '(relative to diag(J^T J)) instead of the line search; 0: off')
    ap.add_argument('--slab-thickness', type=float, default=0.0,
                    help='a thick slice (Slab): this thickness across the plane (cm), open faces, '
                         'fields u_x, u_y, u_z, p; 0: 2D')
    ap.add_argument('--slab-cells', type=int, default=2, help="the slab's cells across")
    ap.add_argument('--split-rho', type=float, default=0.0,
                    help='the fine level by ADMM on the convection (doppler2d.split_convection) '
                         'with this rho, relative to lam; 0: off')
    ap.add_argument('--split-outer', type=int, default=60, help='ADMM iterations at most')
    ap.add_argument('--split-inner', type=int, default=1,
                    help='Gauss-Newton steps per ADMM u-step')
    ap.add_argument('--split-rtol', type=float, default=0.0,
                    help="stop once an ADMM iteration changes the objective by less than this "
                         "(relative); 0: run --split-outer")
    args = ap.parse_args()
    dev, dtype = torch.device(args.device), getattr(torch, args.dtype)
    os.makedirs(args.out, exist_ok=True)
    log = lambda m: print(m, flush=True)  # noqa: E731
    gn = dict(cg_max=args.cg_max, forcing=args.forcing, rtol=args.rtol, steps=args.steps,
              graph=args.graph and dev.type == 'cuda', direct_max=args.direct_max,
              direct_refresh=args.direct_refresh, jacobi_floor=args.jacobi_floor,
              schwarz=dict(patch=args.schwarz_patch, stride=args.schwarz_stride,
                           refresh=args.schwarz_refresh) if args.schwarz else None,
              damping=args.damping or None,
              split=dict(rho=args.split_rho, outer=args.split_outer, inner=args.split_inner,
                         rtol=args.split_rtol) if args.split_rho else None)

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
    dom = Slab(case.domain, args.slab_thickness, args.slab_cells) if args.slab_thickness \
        else case.domain
    flat = levels(case.domain, args.h, args.ht, case.T, dev, dtype, args.ladder, args.multiple)
    spaces = levels(dom, args.h, args.ht, case.T, dev, dtype, args.ladder, args.multiple)
    if args.slab_thickness:
        case.readings.lift()
    if args.thin:
        case.readings.fine = math.prod(spaces[-1].shape)
    log('levels: ' + '; '.join(f'{sp.shape} cells, h {sp.h:.3g} cm, ht {10 * sp.ht:.3g} ms'
                               for sp in spaces))
    report = dict(args=vars(args), sizes=sz, channels=list(args.data), runs={})
    floor = case.errors(flat[-1], case.best_fit(flat[-1]))
    report['best_fit'] = floor
    log('best fit: ' + ', '.join(f'{k} {v[0]:.4f}' for k, v in floor['all'].items()))

    S = len(args.data)
    for lam in args.lam:
        for mu in args.mu:
            name = f'lam {lam:g}, mu {mu:g}'
            log(name)

            def blocks(sp, lam=lam):
                return [case.readings.block(sp),
                        physics(sp, dom, second_order(nu, lam, sp.axes), args.physics_reach,
                                spaces[-1] if args.matched_quadrature else None),
                        wall(sp, dom, mu, args.wall)]
            stages = [(sp, blocks) for sp in spaces]
            if args.lam_start and args.lam_start > lam:
                n = round(math.log(args.lam_start / lam) / math.log(args.lam_factor))
                schedule = [lam * args.lam_factor ** j for j in range(n, 0, -1)]
                log('   continuation on the coarse level: lam ' + ', '.join(f'{v:g}' for v in schedule)
                    + f', then {lam:g}')
                stages = [(spaces[0], lambda sp, v=v: blocks(sp, v)) for v in schedule] + stages
            tic = time.perf_counter()
            lv = solve_stages(stages, spaces[-1].D + 1, S, log, **gn)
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
            if args.slab_thickness:
                x = case.eval_x
                oop = [out_of_plane(sp, x, torch.full((x.shape[0],), te, dtype=torch.float64,
                                                      device=dev), c)
                       for te in sorted(case.truth['eval'])]
                oop = {k: [float(np.sqrt(np.mean([o[k][s] ** 2 for o in oop]))) for s in range(S)]
                       for k in oop[0]}
                report['runs'][name]['out_of_plane'] = oop
                log('   out of plane (rms, m/s; gradients per 10 ms): u_y '
                    + ', '.join(f'{v:.4f}' for v in oop['uy']) + ' at the plane, '
                    + ', '.join(f'{v:.4f}' for v in oop['uy_faces']) + ' at the faces; in-plane u '
                    + ', '.join(f'{v:.4f}' for v in oop['u']) + '; -du_y/dy '
                    + ', '.join(f'{v:.4f}' for v in oop['s']) + ' against the in-plane gradient '
                    + ', '.join(f'{v:.4f}' for v in oop['grad']))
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
