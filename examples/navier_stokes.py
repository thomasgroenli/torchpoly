"""3D + time data assimilation: Navier-Stokes from sparse particle tracks.

The truth is a decaying turbulent flow in the periodic box [0, 2 pi)^3:
incompressible Navier-Stokes, nu = 0.035, by a pseudo-spectral solver (64^3
modes, 2/3 dealiasing, RK4) from a random solenoidal field (energy spectrum
k^4 exp(-2 (k / k0)^2), k0 = 2), spun up to t = 1 and then followed over a
window of T = 2 in which its energy falls to a third. Particles drift with
the flow (RK4 at the exact velocity); every 0.05 their velocity is read with
noise sigma = 0.02 (2 to 4 % of the rms velocity). That is all that is
observed: no field, no vorticity, no pressure.

The estimate is the velocity u, the vorticity omega and the Bernoulli
pressure P = p + |u|^2 / 2, each cubic B-splines in (x, y, z, t), periodic
in space and open uniform in time (spacetime.knot_vectors): one state
(n, n, n, nt + 3, 7 fields, S scenarios). The physics is first order
(velocity-vorticity-pressure, as in cavity.py), at 2^4 Gauss points per
cell, weighted by the quadrature:

    momentum    u_t + omega x u + grad P + nu curl omega = 0   (rotational form)
    vorticity   omega - curl u = 0
    mass        div u = 0
    div omega   div omega = 0                                 (weight 0.3)

all times sqrt(lam), plus the data rows (u - y) / sigma at the particles.
First order keeps the normal equations' condition number at O(h^-2): the
first (Stokes-like) step took 416, 263, 167 and 145 CG iterations on 8, 12,
16 and 24 cells per side.

Every row is a pointwise function of the splines' values and first
derivatives at its point, R = f(Phi c), where Phi stacks five torchpoly
operators (value, d/dx, d/dy, d/dz, d/dt) over all 7 x S channels. Gauss-
Newton needs J v = f'(F)[Phi v] and J^T w = Phi^T f'(F)^T w: torchpoly
calls for Phi and Phi^T (forward and adjoint), torch.func.jvp / vjp for f
point by point. Nothing is differentiated by hand, and the Jacobi diagonal
is exact: f's Jacobian columns at each point, scattered by adjoints of the
operators' pieces multiplied pairwise. Steps come from Jacobi-preconditioned
CG to an inexact tolerance (|g| / |g_0|, at most 0.1) or 300 iterations,
with an Armijo line search per scenario. Once the advection term is
linearized at a nonzero flow the system is anisotropic along the flow and
Jacobi-PCG slows down (3000 iterations no longer reach 1e-4), but the
capped steps lose nothing: solving to 3000 iterations per step changed the
errors by under 1 % of their values, at 6 times the cost. The solve starts
on a grid with half the cells per dimension and refines the splines exactly
(knot insertion) to the full grid.

Scenarios (the channels of one solve): the first 250, 500, 1000 and 2000
particles of the same set. Compared, on the same grid and data, with fits
of the velocity alone: data + smoothness (|grad u|^2 + |u_t|^2) and data +
smoothness + continuity (div u = 0), each at the best smoothing weight of a
sweep as judged against the truth (an advantage the Navier-Stokes fit does
not get); and with the floor, the truth's own best fit in the spline space.
Errors are relative L2 over the window on the 64^3 grid; the pressure is
the static p = P - |u|^2 / 2 (mean removed).

Results on the default 24^3 x 12 cells (relative L2 error over the window):

                               particles:  250    500   1000   2000
    u      smoothness                      69 %   57 %   42 %   30 %
           smoothness + continuity         62 %   48 %   33 %   20 %
           Navier-Stokes                   28 %   20 %   13 %   8.7 %
    omega  smoothness                      88 %   80 %   70 %   59 %
           smoothness + continuity         84 %   75 %   63 %   49 %
           Navier-Stokes                   52 %   41 %   32 %   24 %
    p      Navier-Stokes                   37 %   30 %   23 %   20 %

and the floor, the truth's best fit: u 1.3 %, omega 6.4 %, p 4.7 %. With
Navier-Stokes, 500 particles give the velocity that smoothness + continuity
needs 2000 for, and the pressure comes out without ever being observed. The
velocity-only errors change by under 1.5 points across the smoothing sweep
(alpha^2 = 10, 100, 1000), and solving them to 1e-6 instead of stopping at
a 1 % gain per step moved them by under 0.5 points (at 13 times the cost).

Over the window (2000 particles) the velocity error falls from 16 % at
t = 0 to 4 % at t = T and the vorticity error from 43 % to 10 %: the flow
loses its small scales as it decays. The pressure, set by u_t through the
momentum rows, is best inside the window (6 % at t = 1.5) and worst at its
ends, where the data constrain u_t from one side only: 37 % at t = 0, and
lost at t = T (97 %), where it is also smallest.

The physics weight: from lam = 1e3 to 3e4 (2000 particles), the velocity and
vorticity errors moved by under a point and the pressure error fell by over
a third, while chi^2 / n rose 0.50, 0.57, 0.73, 1.13. The discrepancy
principle (chi^2 / n = 1) would pick lam of about 2e4 from the data alone;
the default is 1e4 (chi^2 / n = 0.7). The objective at the solution is far
below the truth fit's (2.2e5 against 8.9e5 at 2000 particles): on this grid
the truth's own splines carry a physics residual that lam = 1e4 weighs
heavily, so the fit follows the discretized equations rather than the
floor. Finer grids lower both: 32^3 x 16 (--n 32 --nt 16, 2.4 times the
points) cut the velocity error by about a quarter at lam = 1e3.

The basis. With --basis compatible the fields take the spatial degrees of
a discrete de Rham complex: u in the edge space (u_x quadratic along x and
cubic along y and z, and so on), omega in the face space (omega_x cubic
along x and quadratic along y and z), P cubic; all are cubic in time. The
quadratic spans the cubic's derivatives on the same knots, so curl maps u's
splines into omega's, and omega - curl u and div omega can vanish exactly,
which no all-cubic state achieves. The state keeps its shape (periodic
splines of either degree have n coefficients per side). Each field becomes
its own group of torchpoly calls (7 per operator instead of 1), and a CG
iteration still costs 5 % less. At 2000 particles the truth fit's objective
halves (4.6e5 against 8.9e5), and at the solution the omega - curl u, div u
and div omega rows fall from 5.6e4 to 1.8e4 of the objective. The momentum
rows stay at 7.1e4, and the errors hardly move. The grid matters more. Time
is over-resolved at 12 cells, and 32^3 x 6 cells cost 1.2 times as much per
CG iteration as 24^3 x 12. They lower the momentum rows to about 2.4e4, the
velocity error by 12 to 21 % and the pressure error by 20 to 50 %:

    relative L2 error, %             particles:  250    500   1000   2000
    u   24^3 x 12   cubic                        28.4   19.8   13.2    8.7
                    compatible                   27.7   19.0   12.8    8.5
        32^3 x 6    cubic                        24.9   16.7   11.0    6.9
                    compatible                   23.9   15.9   10.7    6.9
    p   24^3 x 12   cubic                        36.8   30.2   23.4   20.4
                    compatible                   34.7   27.2   22.1   20.4
        32^3 x 6    cubic                        29.6   19.7   13.4   10.3
                    compatible                   28.7   19.1   13.7   10.1

The vorticity moves by about a point at most between the bases. On the
fine level the compatible basis takes more CG iterations at 24^3 x 12 (1234
against 916) and about as many at 32^3 x 6 (1115 against 1099). The
velocity-only fits lose on 32^3 x 6 (smoothness + continuity 25 % against
20 % at 2000 particles): without the dynamics they need the time
resolution.

Gauss-Newton's gradient J^T r agrees with autograd through torchpoly to
float32 rounding, in reverse mode (backward of forward is adjoint) and in
forward mode (forward is its own tangent). The run takes 18 minutes on an
RTX A6000 shared with another job: 2 for the truth, 6 and 5 for the
velocity-only fits, 5 for Navier-Stokes. torchpoly's calls take about 8
times as long in float64 there.

    python examples/navier_stokes.py --device cuda:0 --out navier_stokes
    python examples/navier_stokes.py --basis compatible --n 32 --nt 6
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
from spacetime import CUBIC, derivative, knot_vectors, pcg, pcg_graph

# Block runs its points in chunks, so it calls the adjoint many times. By
# default the CUDA adjoint measures the samples' working set on every call to
# choose its blocks per SM: about 10 ms each (read back to the host), and for
# quadrature points ordered by cell it chooses a slower launch than the
# natural grid (63 M points: 215 ms against 119 ms). Use the natural grid.
torchpoly.set_option('residency', 0)

U, W, PB = slice(0, 3), slice(3, 6), 6            # fields: u, omega, Bernoulli P


def sync(dev):
    if dev.type == 'cuda':
        torch.cuda.synchronize(dev)


# ---------------------------------------------------------------------------
# The truth: pseudo-spectral Navier-Stokes in the periodic box.
# ---------------------------------------------------------------------------

class Spectral:
    """u_t = P[u x omega] - nu k^2 u (P the projection onto divergence-free
    fields), 2/3 dealiasing, RK4. Fourier coefficients are normalized so
    that u(x) = sum_k u_k exp(i k.x), the last dimension halved (rfft)."""

    def __init__(self, N, nu, dev):
        self.N, self.nu, self.dev = N, nu, dev
        k = torch.fft.fftfreq(N, 1.0 / N).to(dev, torch.float64)
        kz = torch.fft.rfftfreq(N, 1.0 / N).to(dev, torch.float64)
        self.k = torch.stack(torch.meshgrid(k, k, kz, indexing='ij'))      # (3, N, N, N/2+1)
        self.k2 = (self.k ** 2).sum(0)
        self.k2_safe = torch.where(self.k2 > 0, self.k2, 1.0)
        self.dealias = (self.k.abs() <= N // 3).all(0).to(torch.float64)
        self.herm = torch.where(kz > 0, 2.0, 1.0)          # kz > 0 stands for +-kz

    def to_physical(self, fh):
        return torch.fft.irfftn(fh, s=(self.N,) * 3, dim=(-3, -2, -1), norm='forward')

    def to_spectral(self, f):
        return torch.fft.rfftn(f, dim=(-3, -2, -1), norm='forward')

    def project(self, nh):
        return nh - self.k * ((self.k * nh).sum(0) / self.k2_safe)

    def curl(self, uh):
        k = self.k
        return 1j * torch.stack([k[1] * uh[2] - k[2] * uh[1], k[2] * uh[0] - k[0] * uh[2],
                                 k[0] * uh[1] - k[1] * uh[0]])

    def initial(self, k0, urms, seed):
        """A random solenoidal field, E(k) ~ k^4 exp(-2 (k / k0)^2)."""
        g = torch.Generator(device='cpu').manual_seed(seed)
        u = torch.randn((3,) + (self.N,) * 3, generator=g, dtype=torch.float64).to(self.dev)
        kk = self.k2.sqrt()
        uh = self.project(self.to_spectral(u) * kk * torch.exp(-(kk / k0) ** 2)) * self.dealias
        uh[:, 0, 0, 0] = 0
        return uh * (urms / self.to_physical(uh).square().mean().sqrt())

    def nonlinear(self, uh):
        """The dealiased transform of u x omega."""
        u, w = self.to_physical(uh), self.to_physical(self.curl(uh))
        return self.to_spectral(torch.cross(u, w, dim=0)) * self.dealias

    def rhs(self, uh):
        return self.project(self.nonlinear(uh)) - self.nu * self.k2 * uh

    def fields(self, uh):
        """u (3), omega (3), static p and Bernoulli P (div(u x omega) = lap P)
        on the grid, the pressures' means removed."""
        u, w = self.to_physical(uh), self.to_physical(self.curl(uh))
        Ph = -1j * (self.k * self.nonlinear(uh)).sum(0) / self.k2_safe
        Ph[0, 0, 0] = 0
        P = self.to_physical(Ph)
        p = P - 0.5 * u.square().sum(0)
        return u, w, p - p.mean(), P

    def at_points(self, fh, x, chunk=4096):
        """Spectral fields (q, N, N, N/2+1) at points x (m, 3): (m, q), exact."""
        k = torch.fft.fftfreq(self.N, 1.0 / self.N).to(self.dev, torch.float64)
        kz = torch.fft.rfftfreq(self.N, 1.0 / self.N).to(self.dev, torch.float64)
        q, out = fh.shape[0], []
        flat = fh.permute(1, 2, 0, 3).reshape(-1, fh.shape[-1])
        for s in range(0, x.shape[0], chunk):
            xs = x[s:s + chunk]
            a = (flat @ (torch.exp(1j * xs[:, 2:3] * kz) * self.herm).T)
            a = a.reshape(self.N, self.N, q, -1)                            # (kx, ky, q, m)
            a = (a * torch.exp(1j * xs[:, 1:2] * k).T[None, :, None]).sum(1)
            a = (a * torch.exp(1j * xs[:, 0:1] * k).T[:, None]).sum(0)      # (q, m)
            out.append(a.real.T)
        return torch.cat(out)


def simulate(dev, particles, seed, N=64, nu=0.035, k0=2.0, urms=1.0, t0=1.0, T=2.0,
             dt=0.005, obs_every=10, eval_every=25, spectral=Spectral):
    """Spin up to t0, then over [t0, t0 + T] (times counted from t0): the
    particles' positions and velocities every obs_every steps, and u, omega,
    p, P on the grid every eval_every steps and at the observation times.
    spectral(N, nu, dev) makes the solver (a Spectral)."""
    tic = time.perf_counter()
    S = spectral(N, nu, dev)
    uh = S.initial(k0, urms, seed)
    for _ in range(int(round(t0 / dt))):
        uh = rk4(S, uh, None, dt)[0]
    g = torch.Generator(device='cpu').manual_seed(seed + 1)
    x = (torch.rand(particles, 3, generator=g, dtype=torch.float64) * 2 * math.pi).to(dev)
    obs, ev, snaps = [], {}, {}
    steps = int(round(T / dt))
    for i in range(steps + 1):
        t = round(i * dt, 9)
        if i % obs_every == 0:
            obs.append((t, x.clone(), S.at_points(uh, x)))
            u, w, p, P = S.fields(uh)
            snaps[t] = torch.cat([u, w, P[None]]).float()
        if i % eval_every == 0:
            ev[t] = [f.float() for f in S.fields(uh)]
        if i < steps:
            uh, x = rk4(S, uh, x, dt)
    sync(dev)
    return dict(N=N, nu=nu, T=T, k0=k0, urms=urms, t0=t0, dt=dt,
                obs_t=torch.tensor([o[0] for o in obs]), obs_x=torch.stack([o[1] for o in obs]),
                obs_u=torch.stack([o[2] for o in obs]),
                eval=ev, snapshots=snaps, seconds=time.perf_counter() - tic)


def rk4(S, uh, x, dt):
    """One RK4 step of the flow, and of particles x (or None) in it."""
    ks, stage, xs = [], uh, x
    for a in (0.0, 0.5, 0.5, 1.0):
        if a:
            stage = uh + a * dt * ks[-1][0]
            xs = None if x is None else x + a * dt * ks[-1][1]
        ks.append((S.rhs(stage), None if x is None else S.at_points(stage, xs)))
    uh = uh + dt / 6 * (ks[0][0] + 2 * ks[1][0] + 2 * ks[2][0] + ks[3][0])
    if x is not None:
        x = x + dt / 6 * (ks[0][1] + 2 * ks[1][1] + 2 * ks[2][1] + ks[3][1])
    return uh, x


# ---------------------------------------------------------------------------
# The model: B-splines in (x, y, z, t), rows, Gauss-Newton.
# ---------------------------------------------------------------------------

# The uniform quadratic on interval i in the local coordinate f, slot j the
# basis function of coefficient i + j (as CUBIC): the cubic's derivatives span
# it, d/dx S3 = S2 on the same knots.
QUADRATIC = np.array([[1, -2, 1],
                      [1, 2, -2],
                      [0, 0, 1]], dtype=np.float64) / 2
PIECES = {2: QUADRATIC, 3: CUBIC}


def spatial_degrees(basis, F):
    """Per field, the B-spline degrees along x, y and z. 'cubic': 3 throughout.
    'compatible': u in the edge space (u_x quadratic along x and cubic along y
    and z, ...), omega in the face space (omega_x cubic along x and quadratic
    along y and z, ...), P cubic: curl maps u's splines into omega's, so
    omega - curl u and div omega can vanish exactly."""
    if basis == 'cubic':
        return [(3, 3, 3)] * F
    if F not in (3, 7):
        raise ValueError(f"basis 'compatible' needs the fields u (F = 3) or u, omega, P "
                         f'(F = 7), got F = {F}')
    edge = [tuple(2 if d == i else 3 for d in range(3)) for i in range(3)]
    face = [tuple(3 if d == i else 2 for d in range(3)) for i in range(3)]
    return (edge + face + [(3, 3, 3)])[:F]


class Op:
    """A tensor-product operator: per dimension, pieces (slots, powers) on a
    knot vector."""

    def __init__(self, pieces, knots, dev, dtype):
        self.pieces, self.knots, self.dev, self.dtype = pieces, knots, dev, dtype
        self.bases = [torchpoly.Basis(torch.tensor(p[None], dtype=dtype, device=dev), k)
                      for p, k in zip(pieces, knots)]

    def times(self, other):
        """The pointwise product's pieces, slot by slot."""
        return Op([np.stack([np.convolve(a[j], b[j]) for j in range(a.shape[0])])
                   for a, b in zip(self.pieces, other.pieces)], self.knots, self.dev, self.dtype)


class Splines:
    """B-splines: periodic on [0, 2 pi)^3 (n cells and n coefficients per
    dimension, whatever the degree) and open uniform cubic on [0, T] (nt cells,
    the knots continuing 3 cells past T: nt + 3 coefficients), on
    spacetime.knot_vectors. basis sets each field's spatial degrees
    (spatial_degrees); a run of fields with the same degrees is a group, and
    each group is one torchpoly call per operator (all fields at once for
    'cubic')."""

    def __init__(self, n, nt, T, dev, dtype, basis='cubic'):
        self.n, self.nt, self.T, self.dev, self.dtype = n, nt, T, dev, dtype
        self.basis = basis
        self.h, self.ht = 2 * math.pi / n, T / nt
        kx, kt = knot_vectors(n, nt, 2 * math.pi, T)
        self.knots = (kx, kx, kx, kt)
        self.shape = (n, n, n, nt)              # cells per dimension
        self.extents = (n, n, n, nt + 3)
        self._ops = {}
        if basis == 'cubic':                    # one set of operators for every field
            self.ops = {o: self.op(o, (3, 3, 3)) for o in 'vxyzt'}

    def op(self, o, deg, dtype=None):
        """Operator o on fields of spatial degrees deg: 'v' (the value), a
        derivative named by its variables ('x', 't', 'xx', 'xy', ...), or a
        pair of operators (their product's pieces); its bases in dtype
        (default the splines')."""
        dtype = dtype or self.dtype
        if (o, deg, dtype) not in self._ops:
            if isinstance(o, tuple):
                op = self.op(o[0], deg, dtype).times(self.op(o[1], deg, dtype))
            else:
                pieces = [PIECES[p] for p in deg] + [CUBIC]
                for d in ('xyzt'.index(v) for v in o if v != 'v'):
                    pieces[d] = derivative(pieces[d], 1, self.h if d < 3 else self.ht)
                op = Op(pieces, self.knots, self.dev, dtype)
                assert tuple(b.extent for b in op.bases) == self.extents
            self._ops[o, deg, dtype] = op
        return self._ops[o, deg, dtype]

    def groups(self, F):
        """The fields 0 .. F - 1 in runs of equal spatial degrees: (slice, deg)."""
        out = []
        for f, deg in enumerate(spatial_degrees(self.basis, F)):
            if out and out[-1][1] == deg:
                out[-1] = (slice(out[-1][0].start, f + 1), deg)
            else:
                out.append((slice(f, f + 1), deg))
        return out

    def apply(self, o, iv, fr, c):
        """Operator o of the splines c (extents, F, S) at encoded points: (m, F, S).
        torchpoly takes the (F, S) channels as they are."""
        out = [torchpoly.forward(self.op(o, deg).bases, iv, fr, c[..., f, :])
               for f, deg in self.groups(c.shape[-2])]
        return out[0] if len(out) == 1 else torch.cat(out, -2)

    def adjoint_(self, o, iv, fr, dual, out):
        """out += operator o's adjoint of dual (m, F, S); out (extents, F, S),
        written in place group by group. A group of some of the fields is a
        non-contiguous slice of out, which torchpoly writes through a copy;
        keep out itself contiguous so a whole group is written directly."""
        for f, deg in self.groups(out.shape[-2]):
            torchpoly.adjoint_(self.op(o, deg, out.dtype).bases, iv, fr, dual[:, f],
                               out[..., f, :])

    def encode(self, x, t):
        """(interval, frac) of points x (m, 3) at times t (m,) in [0, T]; x
        wraps (the spatial knot vectors are periodic)."""
        iv, fr = torchpoly.encode(self.knots, torch.cat([x, t[:, None]], 1).double())
        return iv, fr.to(self.dtype)

    def span(self, d):
        """The interval dimension d covers."""
        return (0.0, 2 * math.pi) if d < 3 else (0.0, self.T)

    def gauss(self, g=2, cells=None):
        """g^4 Gauss-Legendre points per cell, cell by cell: interval, frac and
        the square root of the quadrature weight. cells (m, 4): the cells
        (default all)."""
        s, w = np.polynomial.legendre.leggauss(g)
        s, w = (s + 1) / 2, w / 2
        if cells is None:
            cells = np.stack(np.meshgrid(*[np.arange(k) for k in self.shape], indexing='ij'),
                             -1).reshape(-1, 4)
        sub = np.stack(np.meshgrid(*[np.arange(g)] * 4, indexing='ij'), -1).reshape(-1, 4)
        iv = torch.tensor(cells, dtype=torch.int32, device=self.dev).repeat_interleave(len(sub), 0)
        fr = torch.tensor(s[sub], dtype=self.dtype, device=self.dev).repeat(len(cells), 1)
        sw = np.sqrt(np.prod(w[sub], 1) * self.h ** 3 * self.ht)
        return iv, fr, torch.tensor(sw, dtype=self.dtype, device=self.dev).repeat(len(cells))

    def zeros(self, F, S):
        return torch.zeros(*self.extents, F, S, dtype=self.dtype, device=self.dev)

    def at(self, op, x, t, c):
        """Operator op of the splines c (extents, F, S) at points: (m, F, S)."""
        iv, fr = self.encode(x, t)
        return self.apply(op, iv, fr, c)

    def collocation(self, d, x, p=3):
        """The 1D basis of degree p along dimension d at positions x: (m,
        extent), float64."""
        basis = torchpoly.Basis(torch.tensor(PIECES[p][None]), self.knots[d])
        iv, fr = torchpoly.encode([basis], x.double().cpu()[:, None])
        return torchpoly.forward([basis], iv, fr, torch.eye(basis.extent, dtype=torch.float64))

    def prolong(self, c, coarse):
        """Coefficients on the coarse splines -> these splines (the same
        function when the knots nest): per dimension and degree, a matrix found
        by least squares at sample points, applied by tensordot."""
        rng = np.random.default_rng(0)
        xs = [torch.tensor(rng.uniform(*self.span(d), 8 * self.extents[d])) for d in range(4)]
        R, out = {}, []
        for f, deg in self.groups(c.shape[-2]):
            g = c[..., f, :]
            for d, p in enumerate(deg + (3,)):
                if (d, p) not in R:
                    fine, crs = self.collocation(d, xs[d], p), coarse.collocation(d, xs[d], p)
                    R[d, p] = torch.linalg.lstsq(fine, crs).solution
                    assert float((fine @ R[d, p] - crs).abs().max()) < 1e-10, \
                        'the knots do not nest'
                g = torch.tensordot(R[d, p].to(self.dev, self.dtype), g,
                                    dims=([1], [d])).movedim(0, d)
            out.append(g)
        return torch.cat(out, -2)


class Block:
    """Rows fn(features, aux) at points (interval, frac), features[o] = the
    operator o of the splines at the points (m, F, S); aux holds per-point
    tensors (first dimension the points). fn is pointwise, so everything runs
    over chunks of `chunk` points: the temporaries are one chunk's, and only
    the features at the linearization point (and fn's vjp) are kept."""

    def __init__(self, sp, iv, fr, ops, fn, aux, chunk=1 << 20):
        self.sp, self.iv, self.fr, self.ops, self.fn, self.aux = sp, iv, fr, ops, fn, aux
        self.chunk = chunk

    def chunks(self):
        """(slice, fn on the slice's aux) per chunk; one chunk is slice None,
        the whole tensors (see part)."""
        m = self.iv.shape[0]
        if m <= self.chunk:
            yield None, lambda F: self.fn(F, self.aux)
            return
        for s0 in range(0, m, self.chunk):
            s = slice(s0, min(m, s0 + self.chunk))
            aux = {k: v[s] for k, v in self.aux.items()}
            yield s, lambda F, aux=aux: self.fn(F, aux)

    def part(self, t, s):
        """t's chunk s; None: t itself. torchpoly caches the adjoint's launch
        statistics per sample tensor (its identity, data pointer and version),
        so a fresh view per call misses, and a miss syncs with the host: fatal
        during CUDA graph capture. The block's own sample tensors (iv, fr,
        _fr64) therefore give the same view of a chunk on every call."""
        if s is None:
            return t
        if not any(t is getattr(self, k, None) for k in ('iv', 'fr', '_fr64')):
            return t[s]
        views = self.__dict__.setdefault('_views', {})
        key = (id(t), s.start, s.stop)
        if key not in views or views[key][0] is not t:
            views[key] = (t, t[s])          # t kept alive: its id is not reused
        return views[key][1]

    def features(self, c, s=None):
        return {o: self.sp.apply(o, self.part(self.iv, s), self.part(self.fr, s), c)
                for o in self.ops}

    def rows(self, c):
        return torch.cat([fn(self.features(c, s)) for s, fn in self.chunks()])

    def sqnorm(self, c):
        """sum r^2 per scenario, (S,)."""
        out = 0.0
        for s, fn in self.chunks():
            r = fn(self.features(c, s))
            out = out + r.square().sum(tuple(range(r.dim() - 1)))
        return out

    def linearize(self, c):
        """The rows at c; keeps the features and fn's vjp per chunk for jvp /
        vjp_ / normal_ / diag_."""
        self.F, self._vjp, r = [], [], []
        for s, fn in self.chunks():
            F = self.features(c, s)
            rc, vjp = torch.func.vjp(fn, F)
            self.F.append(F), self._vjp.append(vjp), r.append(rc)
        return torch.cat(r)

    def jvp(self, v):
        """J v = fn'(F)[Phi v]."""
        return torch.cat([torch.func.jvp(fn, (F,), (self.features(v, s),))[1]
                          for (s, fn), F in zip(self.chunks(), self.F)])

    def vjp_(self, w, out):
        """out += J^T w = sum_o Phi_o^T (fn'(F)^T w)_o, in place."""
        for (s, _), vjp in zip(self.chunks(), self._vjp):
            self._scatter(s, vjp(self.part(w, s))[0], out)

    def normal_(self, v, out):
        """out += J^T J v, chunk by chunk."""
        for (s, fn), F, vjp in zip(self.chunks(), self.F, self._vjp):
            self._scatter(s, vjp(torch.func.jvp(fn, (F,), (self.features(v, s),))[1])[0], out)

    def _scatter(self, s, g, out):
        for o, d in g.items():
            self.sp.adjoint_(o, self.part(self.iv, s), self.part(self.fr, s), d, out)

    def diag_(self, out):
        """out += diag(J^T J), exact: per point, fn's Jacobian columns k_o for
        each operator on a field give K[a, b] = k_a . k_b, scattered by the
        adjoint of the product of a's and b's pieces (the field's own). In
        float64, then added to out: the cross terms (a != b) have either sign
        and cancel where a coefficient is barely seen, which float32 loses
        (down to zero or below)."""
        F_, S = out.shape[-2:]
        f64 = torch.float64
        acc = torch.zeros(out.shape, dtype=f64, device=out.device)
        if getattr(self, '_fr64', None) is None:
            self._fr64 = self.fr.to(f64)        # kept: torchpoly caches per sample tensor
        ops = list(self.ops)
        pairs = [(a, b) for i, a in enumerate(ops) for b in ops[i:]]
        for (s, fn), Fc in zip(self.chunks(), self.F):
            m = self.part(self.iv, s).shape[0]
            K = {pq: torch.zeros(m, F_, S, dtype=f64, device=out.device) for pq in pairs}
            for f in range(F_):
                cols = {}
                for o in ops:
                    t = {k: torch.zeros_like(v) for k, v in Fc.items()}
                    t[o][:, f] = 1
                    cols[o] = torch.func.jvp(fn, (Fc,), (t,))[1]
                for a, b in pairs:
                    k = (cols[a].to(f64) * cols[b].to(f64)).sum(1)
                    K[(a, b)][:, f] = k if a == b else 2 * k
            for pq, k in K.items():
                if bool(k.any()):
                    self.sp.adjoint_(pq, self.part(self.iv, s), self.part(self._fr64, s), k, acc)
        out += acc.to(out.dtype)


class Problem:
    """Blocks of rows over a state (extents, F, S), plus eps |c|^2; the
    objective and everything else per scenario (the last dimension)."""

    def __init__(self, sp, blocks, F, S, eps=1e-6):
        self.sp, self.blocks, self.F, self.S, self.eps = sp, blocks, F, S, eps

    def objective(self, c):
        dims = tuple(range(c.dim() - 1))
        obj = 0.5 * self.eps * c.square().sum(dims)
        for b in self.blocks:
            obj = obj + 0.5 * b.sqnorm(c)
        return obj

    def linearize(self, c):
        """The objective, its gradient, and the blocks linearized at c. The
        accumulators (here and in normal) are made contiguous: torchpoly writes
        a non-contiguous one correctly, but through a copy per call."""
        dims = tuple(range(c.dim() - 1))
        obj, g = 0.5 * self.eps * c.square().sum(dims), self.eps * c.contiguous()
        for b in self.blocks:
            r = b.linearize(c)
            obj = obj + 0.5 * r.square().sum(tuple(range(r.dim() - 1)))
            b.vjp_(r, g)
        return obj, g

    def normal(self, v):
        out = self.eps * v.contiguous()
        for b in self.blocks:
            b.normal_(v, out)
        return out

    def diag(self):
        d = torch.full((*self.sp.extents, self.F, self.S), self.eps, dtype=self.sp.dtype,
                       device=self.sp.dev)
        for b in self.blocks:
            b.diag_(d)
        return d

    def jacobi(self, floor=0.0):
        """1 / diag, the diagonal floored at floor times its median per field
        and channel (floor 0: as it is)."""
        d = self.diag()
        if floor:
            d = torch.maximum(d, floor * d.flatten(0, -3).median(0).values)
        return 1 / d

    def gauss_newton(self, c, steps=12, rtol=3e-3, forcing=0.1, cg_tol=1e-4, cg_max=300,
                     log=None, graph=False, precond=None, jacobi_floor=0.0, damping=None):
        """Gauss-Newton: each step by Jacobi-PCG to |g| / |g_0| (clamped to
        [cg_tol, forcing]) or cg_max iterations, then Armijo backtracking per
        scenario. A scenario stops once a step lowers its objective by less
        than rtol relative, or the line search finds no decrease. graph: the
        CG iterations as a CUDA graph (spacetime.pcg_graph). precond: a
        function (problem, step, the previous CG's iterations) -> the
        preconditioner (a function r -> M^-1 r); None: Jacobi, its diagonal
        floored at jacobi_floor times the field's median (per channel): diag()
        sums products of operators, which cancel in float32 where a
        coefficient is barely seen, down to zero or below. damping: the first
        mu of Levenberg-Marquardt steps instead of the line search
        (levenberg_marquardt; precond then also gets shift=mu)."""
        if damping:
            return self.levenberg_marquardt(c, damping, steps, rtol, forcing, cg_tol, cg_max,
                                            log, graph, precond, jacobi_floor)
        dims = tuple(range(c.dim() - 1))
        active = torch.ones(self.S, dtype=torch.bool, device=c.device)
        obj, g = self.linearize(c)
        g0 = g.square().sum(dims).sqrt()
        history = [dict(objective=obj.tolist())]
        its_last = 0
        for step in range(steps):
            g = torch.where(active, g, 0.0)
            tol = (g.square().sum(dims).sqrt() / g0).clamp(cg_tol, forcing)
            solver = pcg_graph if graph else pcg
            minv = (self.jacobi(jacobi_floor) if precond is None
                    else precond(self, step, its_last))
            d, its = solver(self.normal, -g, minv, tol, cg_max)
            its_last = its
            slope = (g * d).sum(dims)
            alpha = torch.ones(self.S, dtype=c.dtype, device=c.device)
            done, c_next = ~active, c.clone()
            for _ in range(20):
                cand = c + alpha * d
                ok = (self.objective(cand) <= obj + 1e-4 * alpha * slope) & ~done
                c_next[..., ok] = cand[..., ok]
                done |= ok
                if bool(done.all()):
                    break
                alpha = torch.where(done, alpha, alpha / 2)
            stalled = active & ~done
            c = c_next
            obj_new, g = self.linearize(c)
            active &= ~stalled & ((obj - obj_new) > rtol * obj)
            obj = obj_new
            history.append(dict(objective=obj.tolist(), cg=its, alpha=alpha.tolist()))
            if log:
                log(f'    step {step}: {its:3d} CG, objective '
                    + ' '.join(f'{v:.4g}' for v in obj.tolist()))
            if not bool(active.any()):
                break
        return c, history

    def levenberg_marquardt(self, c, mu0, steps=12, rtol=3e-3, forcing=0.1, cg_tol=1e-4,
                            cg_max=300, log=None, graph=False, precond=None, jacobi_floor=0.0):
        """gauss_newton with Levenberg-Marquardt damping instead of the line
        search: each step solves (J^T J + mu D) d = -g, D = diag(J^T J)
        (Marquardt's scaling, which damps the poorly determined coefficients
        most), by PCG as gauss_newton's. rho = the objective's decrease over
        the Gauss-Newton model's (undamped); the step is taken when the
        objective falls, and mu adapts per scenario (Nielsen): taken, mu *=
        max(1/3, 1 - (2 rho - 1)^3) and nu = 2; refused, mu *= nu and nu *= 2.
        A scenario stops once a taken step lowers its objective by less than
        rtol relative, or mu passes 1e8. Every solve counts as a step."""
        dims = tuple(range(c.dim() - 1))
        S, dev, dt = self.S, c.device, c.dtype
        active = torch.ones(S, dtype=torch.bool, device=dev)
        mu = torch.full((S,), float(mu0), dtype=dt, device=dev)
        nu = torch.full_like(mu, 2.0)
        obj, g = self.linearize(c)
        D = self.diag()
        g0 = g.square().sum(dims).sqrt()
        history = [dict(objective=obj.tolist())]
        its_last = 0
        solver = pcg_graph if graph else pcg
        for step in range(steps):
            g = torch.where(active, g, 0.0)
            tol = (g.square().sum(dims).sqrt() / g0).clamp(cg_tol, forcing)
            muD = mu * D
            normal = lambda v: self.normal(v) + muD * v  # noqa: E731
            if precond is None:
                Dj = D
                if jacobi_floor:
                    Dj = torch.maximum(D, jacobi_floor * D.flatten(0, -3).median(0).values)
                minv = 1 / (Dj + muD)
            else:
                minv = precond(self, step, its_last, shift=float(mu.max()))
            d, its = solver(normal, -g, minv, tol, cg_max)
            its_last = its
            pred = -(g * d).sum(dims) - 0.5 * (d * self.normal(d)).sum(dims)
            obj_c = self.objective(c + d)
            rho = (obj - obj_c) / torch.where(pred > 0, pred, 1.0)
            ok = active & (pred > 0) & (obj_c < obj)
            c = torch.where(ok, c + d, c)
            used = mu.clone()
            mu = torch.where(ok, mu * torch.clamp(1 - (2 * rho - 1) ** 3, min=1 / 3),
                             torch.where(active, mu * nu, mu))
            nu = torch.where(ok, torch.full_like(nu, 2.0), torch.where(active, nu * 2, nu))
            if bool(ok.any()):
                obj_new, g = self.linearize(c)
                D = self.diag()
            else:
                obj_new = obj
            active &= ~(ok & ((obj - obj_new) <= rtol * obj)) & (mu < 1e8)
            obj = obj_new
            history.append(dict(objective=obj.tolist(), cg=its, mu=used.tolist(),
                                rho=rho.tolist(), taken=ok.tolist()))
            if log:
                log(f'    step {step}: {its:3d} CG, mu ' + ' '.join(f'{v:.2g}' for v in used.tolist())
                    + ', rho ' + ' '.join(f'{v:.2f}' for v in rho.tolist())
                    + ('' if bool(ok.all()) else ', refused') + ', objective '
                    + ' '.join(f'{v:.4g}' for v in obj.tolist()))
            if not bool(active.any()):
                break
        return c, history


# --- Rows -------------------------------------------------------------------

def curl(F, first):
    gx, gy, gz = F['x'], F['y'], F['z']
    a, b, c = first, first + 1, first + 2
    return torch.stack([gy[:, c] - gz[:, b], gz[:, a] - gx[:, c], gx[:, b] - gy[:, a]], 1)


def div(F, first):
    return F['x'][:, first] + F['y'][:, first + 1] + F['z'][:, first + 2]


def navier_stokes(nu, lam, div_omega=0.3, vorticity=1.0):
    """Momentum, vorticity, mass and div omega rows (m, 8, S) at quadrature
    points, times sqrt(lam) and the square root of the quadrature weight; the
    vorticity rows omega - curl u also times vorticity (beta: the larger, the
    closer omega is held to curl u)."""
    def fn(F, aux):
        u, w = F['v'][:, U], F['v'][:, W]
        grad_P = torch.stack([F['x'][:, PB], F['y'][:, PB], F['z'][:, PB]], 1)
        momentum = F['t'][:, U] + torch.cross(w, u, dim=1) + grad_P + nu * curl(F, 3)
        r = torch.cat([momentum, vorticity * (w - curl(F, 0)), div(F, 0)[:, None],
                       div_omega * div(F, 3)[:, None]], 1)
        return r * (math.sqrt(lam) * aux['sw'])[:, None, None]
    return fn


def smoothness(alpha, gamma):
    """Velocity-only fits: alpha (grad u and u_t) and gamma (div u) rows at
    quadrature points; alpha and gamma (S,)."""
    def fn(F, aux):
        u = U
        r = torch.cat([alpha * F['x'][:, u], alpha * F['y'][:, u], alpha * F['z'][:, u],
                       alpha * F['t'][:, u], gamma * div(F, 0)[:, None]], 1)
        return r * aux['sw'][:, None, None]
    return fn


def velocity_data(F, aux):
    """(u - y) / sigma at the particles, times a weight per scenario (0 for a
    particle the scenario does not have): (m, 3, S)."""
    return (F['v'][:, U] - aux['y'][..., None]) * aux['w'][:, None, :]




# ---------------------------------------------------------------------------
# The experiment.
# ---------------------------------------------------------------------------

class Case:
    """The truth, the particle data (all particles; the scenarios weight
    their first M), and errors against the truth on its grid."""

    def __init__(self, dev, dtype, particles, sigma, seed):
        self.dev, self.dtype, self.particles, self.sigma = dev, dtype, particles, sigma
        self.truth = tr = simulate(dev, max(particles), seed)
        self.T, self.nu = tr['T'], tr['nu']
        K, M = tr['obs_x'].shape[:2]
        self.x = tr['obs_x'].reshape(-1, 3)
        self.t = tr['obs_t'].to(dev).repeat_interleave(M)
        noise = torch.randn(K * M, 3, dtype=torch.float64,
                            generator=torch.Generator('cpu').manual_seed(seed + 2)).to(dev)
        self.y = (tr['obs_u'].reshape(-1, 3) + sigma * noise).to(dtype)
        pid = torch.arange(K * M, device=dev) % M
        self.w = (pid[:, None] < torch.tensor(particles, device=dev)).to(dtype) / sigma
        N = tr['N']
        g = torch.arange(N, device=dev, dtype=torch.float64) * (2 * math.pi / N)
        self.grid = torch.stack(torch.meshgrid(g, g, g, indexing='ij'), -1).reshape(-1, 3)
        self.sizes = dict(particles=particles, readings_per_particle=K,
                          grid=N, eval_times=len(tr['eval']))

    def data_block(self, sp, S):
        """Data rows for S scenarios: the particle-count scenarios repeated."""
        iv, fr = sp.encode(self.x, self.t)
        w = self.w.repeat(1, S // len(self.particles))
        return Block(sp, iv, fr, 'v', velocity_data, dict(y=self.y, w=w))

    def chi2(self, block, c):
        """The data misfit per scenario, sum r^2 / readings."""
        r = block.rows(c)
        return (r.square().sum((0, 1)) / (3 * (block.aux['w'] > 0).sum(0))).tolist()

    def errors(self, sp, c):
        """Relative L2 errors of u, omega and p over the window (and per
        evaluation time), per scenario. A velocity-only state (F = 3) gives
        omega as curl u and no p."""
        F = c.shape[-2]
        acc = {}
        for te, (u, w, p, _) in sorted(self.truth['eval'].items()):
            t = torch.full((self.grid.shape[0],), te, dtype=torch.float64, device=self.dev)
            v = sp.at('v', self.grid, t, c)
            est = dict(u=v[:, U])
            if F == 7:
                est['omega'] = v[:, W]
                ps = v[:, PB] - 0.5 * v[:, U].square().sum(1)
                est['p'] = (ps - ps.mean(0))[:, None]
            else:
                est['omega'] = curl({o: sp.at(o, self.grid, t, c) for o in 'xyz'}, 0)
            ref = dict(u=u.reshape(3, -1).T, omega=w.reshape(3, -1).T, p=p.reshape(-1, 1))
            for k, e in est.items():
                err = (e - ref[k][..., None]).square().sum((0, 1))
                acc.setdefault(k, []).append((err, ref[k].square().sum()))
        out = {}
        for k, v in acc.items():
            err = torch.stack([a for a, _ in v])
            nrm = torch.stack([b for _, b in v])
            out[k] = (err.sum(0) / nrm.sum()).sqrt().tolist()
            out[k + '_per_time'] = (err / nrm[:, None]).sqrt().T.tolist()
        out['times'] = sorted(self.truth['eval'])
        return out


def quadrature(sp, ops, fn):
    """Rows fn at the Gauss points."""
    iv, fr, sw = sp.gauss()
    return Block(sp, iv, fr, ops, fn, dict(sw=sw))


def solve(case, levels, F, S, rows, log, basis='cubic', space=None, problem=Problem, **gn):
    """Coarse to fine: Gauss-Newton on each level from the previous level's
    solution, refined. rows(sp) gives the non-data block on a level (or a
    list of blocks); space(n, nt) makes a level's splines (default Splines on
    the periodic box) and problem its Problem; gn goes to
    Problem.gauss_newton."""
    c, prev, out = None, None, []
    for n, nt in levels:
        sp = space(n, nt) if space else Splines(n, nt, case.T, case.dev, case.dtype, basis)
        extra = rows(sp)
        prob = problem(sp, [case.data_block(sp, S)] + (extra if isinstance(extra, list)
                                                       else [extra]), F, S)
        c = sp.zeros(F, S) if prev is None else sp.prolong(c, prev)
        sync(case.dev)
        tic = time.perf_counter()
        c, hist = prob.gauss_newton(c, log=log, **gn)
        sync(case.dev)
        seconds = time.perf_counter() - tic
        log(f'   {n}^3 x {nt} cells: {len(hist) - 1} Gauss-Newton steps, '
            f'{sum(h["cg"] for h in hist[1:])} CG iterations, {seconds:.0f} s')
        out.append(dict(sp=sp, prob=prob, c=c, history=hist, seconds=seconds))
        prev = sp
    return out


def best_fit(case, sp):
    """The truth's best fit in the spline space: u, omega and P by least
    squares at the grid points at every observation time. The points are a
    tensor-product grid, so the least-squares solution is too: the 1D
    pseudo-inverses applied along each dimension, at each field's degrees."""
    snaps = case.truth['snapshots']
    times = sorted(snaps)
    N = case.truth['N']
    c = torch.stack([snaps[t] for t in times], -1).permute(1, 2, 3, 4, 0).double()
    pinv, out = {}, []
    for f, deg in sp.groups(c.shape[-1]):
        g = c[..., f]
        for d, p in enumerate(deg + (3,)):
            if (d, p) not in pinv:
                x = (torch.arange(N) * (2 * math.pi / N) if d < 3 else torch.tensor(times)).double()
                pinv[d, p] = torch.linalg.pinv(sp.collocation(d, x, p)).to(case.dev)
            g = torch.tensordot(pinv[d, p], g, dims=([1], [d])).movedim(0, d)
        out.append(g)
    return torch.cat(out, -1).to(case.dtype)[..., None]


def derivative_check(level, seed=0):
    """On a level's problem, away from its solution: the Gauss-Newton
    gradient J^T r (torch.func.vjp per point, adjoint_ calls) against
    autograd's gradient of the objective (reverse mode through forward, whose
    derivative is adjoint), and its directional derivative along a random v
    against forward mode through forward (its own derivative), per scenario."""
    prob, c = level['prob'], level['c']
    gen = torch.Generator(c.device).manual_seed(seed)
    c = c + 0.01 * c.abs().max() * torch.randn(c.shape, dtype=c.dtype, device=c.device,
                                                generator=gen)
    v = torch.randn(c.shape, dtype=c.dtype, device=c.device, generator=gen)
    leaf = c.clone().requires_grad_(True)
    prob.objective(leaf).sum().backward()
    with torch.no_grad():
        _, g = prob.linearize(c)
        slope = torch.func.jvp(prob.objective, (c,), (v,))[1]
        gv = (g * v).sum(tuple(range(c.dim() - 1)))
    return dict(reverse=float((leaf.grad - g).norm() / g.norm()),
                forward=float(((slope - gv).abs() / gv.abs()).max()))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--dtype', choices=('float32', 'float64'), default='float32')
    ap.add_argument('--out', default='navier_stokes')
    ap.add_argument('--n', type=int, default=24, help='cells per side (even; the first '
                    'level has half)')
    ap.add_argument('--nt', type=int, default=12, help='cells in time (even)')
    ap.add_argument('--basis', choices=('cubic', 'compatible'), default='cubic',
                    help="the fields' spatial B-spline degrees (spatial_degrees)")
    ap.add_argument('--particles', type=int, nargs='+', default=[250, 500, 1000, 2000],
                    help='scenarios: the first M particles of one set')
    ap.add_argument('--lam', type=float, default=1e4, help='physics weight')
    ap.add_argument('--alpha2', type=float, nargs='+', default=[10.0, 100.0, 1000.0],
                    help='smoothing weights swept by the velocity-only fits')
    ap.add_argument('--sigma', type=float, default=0.02, help='velocity noise')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    dev, dtype = torch.device(args.device), getattr(torch, args.dtype)
    os.makedirs(args.out, exist_ok=True)
    log = lambda m: print(m, flush=True)  # noqa: E731
    levels = [(args.n // 2, args.nt // 2), (args.n, args.nt)]
    Mn = args.particles

    case = Case(dev, dtype, Mn, args.sigma, args.seed)
    tr = case.truth
    e0, e1 = (float(tr['eval'][t][0].square().sum(0).mean() / 2) for t in (0.0, tr['T']))
    log(f'truth: {tr["N"]}^3 modes, nu {tr["nu"]}, kinetic energy {e0:.3f} -> {e1:.3f} over '
        f'the window, {len(tr["obs_t"])} readings of {max(Mn)} particles, '
        f'{tr["seconds"]:.0f} s')
    report = dict(args=vars(args), sizes=dict(case.sizes, cells=list(levels[-1]),
                  unknowns_per_scenario=7 * args.n ** 3 * (args.nt + 3),
                  physics_points=16 * args.n ** 3 * args.nt),
                  truth=dict(energy=[e0, e1], seconds=tr['seconds']))

    # --- The floor: the truth's best fit -----------------------------------
    sp = Splines(*levels[-1], case.T, dev, dtype, args.basis)
    sync(dev)
    tic = time.perf_counter()
    c_best = best_fit(case, sp)
    sync(dev)
    floor = case.errors(sp, c_best)
    report['best_fit'] = dict(floor, seconds=time.perf_counter() - tic)
    log(f'best fit: u {floor["u"][0]:.4f}, omega {floor["omega"][0]:.4f}, p {floor["p"][0]:.4f} '
        f'({report["best_fit"]["seconds"]:.0f} s)')

    # --- Velocity-only fits: smoothness, and smoothness + continuity --------
    A = len(args.alpha2)
    S = A * len(Mn)
    alpha = torch.tensor(args.alpha2, dtype=dtype, device=dev).sqrt().repeat_interleave(len(Mn))
    report['velocity_only'], fields = {}, {}
    for name, gamma in (('smoothness', 0.0), ('continuity', 10.0)):
        log(f'data + {name}' + ('' if name == 'smoothness' else ' + smoothness'))
        sync(dev)
        tic = time.perf_counter()
        lv = solve(case, levels, 3, S,           # linear: stop at a 1 % gain per step
                   lambda sp: quadrature(sp, 'xyzt', smoothness(alpha, gamma * alpha)), log,
                   basis=args.basis, rtol=1e-2)
        seconds = time.perf_counter() - tic
        err = case.errors(lv[-1]['sp'], lv[-1]['c'])
        chi2 = case.chi2(lv[-1]['prob'].blocks[0], lv[-1]['c'])
        best = []
        for j, M in enumerate(Mn):                      # the best weight per particle count
            k = min(range(A), key=lambda a: err['u'][a * len(Mn) + j]) * len(Mn) + j
            best.append(dict(particles=M, alpha2=args.alpha2[k // len(Mn)], chi2=chi2[k],
                             **{key: (v[k] if isinstance(v, list) and key != 'times' else v)
                                for key, v in err.items()}))
        k = Mn.index(best[-1]['particles']) + len(Mn) * args.alpha2.index(best[-1]['alpha2'])
        fields[name] = (lv[-1]['sp'], lv[-1]['c'][..., k:k + 1].clone())   # for the figure
        report['velocity_only'][name] = dict(
            seconds=seconds, cg=[sum(h['cg'] for h in L['history'][1:]) for L in lv],
            sweep=dict(alpha2=np.repeat(args.alpha2, len(Mn)).tolist(),
                       particles=Mn * A, u=err['u'], omega=err['omega'], chi2=chi2),
            best=best)
        for b in best:
            log(f'   {b["particles"]:5d} particles: u {b["u"]:.4f}, omega {b["omega"]:.4f} '
                f'(alpha^2 {b["alpha2"]:g}, chi2/n {b["chi2"]:.2f})')
        log(f'   {seconds:.0f} s')

    # --- Navier-Stokes -------------------------------------------------------
    log(f'data + Navier-Stokes, lam {args.lam:g}')
    S = len(Mn)
    sync(dev)
    tic = time.perf_counter()
    lv = solve(case, levels, 7, S,
               lambda sp: quadrature(sp, 'vxyzt', navier_stokes(case.nu, args.lam)), log,
               basis=args.basis)
    seconds = time.perf_counter() - tic
    sp, prob, c = lv[-1]['sp'], lv[-1]['prob'], lv[-1]['c']
    err = case.errors(sp, c)
    chi2 = case.chi2(prob.blocks[0], c)
    # The truth's best fit under the same objective: Gauss-Newton should go below it.
    truth_obj = prob.objective(c_best.expand(*c_best.shape[:-1], S).contiguous()).tolist()
    ns = report['navier_stokes'] = dict(
        lam=args.lam, seconds=seconds, levels=[dict(cells=list(L), steps=len(x['history']) - 1,
                                                     cg=sum(h['cg'] for h in x['history'][1:]),
                                                     seconds=x['seconds'], history=x['history'])
                                                for L, x in zip(levels, lv)],
        objective=prob.objective(c).tolist(), truth_fit_objective=truth_obj, chi2=chi2,
        particles=Mn, **err)
    for j, M in enumerate(Mn):
        log(f'   {M:5d} particles: u {err["u"][j]:.4f}, omega {err["omega"][j]:.4f}, '
            f'p {err["p"][j]:.4f} (chi2/n {chi2[j]:.2f}; objective {ns["objective"][j]:.4g}, '
            f'truth fit {truth_obj[j]:.4g})')
    log(f'   {seconds:.0f} s')

    report['derivative_check'] = derivative_check(lv[0])
    log('J^T r against autograd: reverse mode {reverse:.1e}, forward mode {forward:.1e} '
        '(relative)'.format(**report['derivative_check']))

    with open(os.path.join(args.out, 'report.json'), 'w') as fh:
        json.dump(report, fh, indent=1)
    fields['navier_stokes'] = (sp, c[..., -1:])
    torch.save(dict(best_fit=c_best.cpu(), navier_stokes=c.cpu(),
                    **{k: f[1].cpu() for k, f in fields.items() if k != 'navier_stokes'}),
               os.path.join(args.out, 'coefficients.pt'))
    plot(case, fields, report, args.out)


# ---------------------------------------------------------------------------
# The figure.
# ---------------------------------------------------------------------------

INK, INK2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
METHODS = dict(smoothness=('smoothness', '#257de0'),
               continuity=('smoothness + continuity', '#f47230'),
               navier_stokes=('Navier-Stokes', '#00b894'))
COUNTS = ('#84b9f3', '#519ced', '#2370cd', '#0f4a96')          # ordinal: particle counts


def diverging():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list('blue_red', [
        '#0f4a96', '#257de0', '#9dc8f7', '#efefef', '#f6b0b0', '#ec4647', '#a51f20'])


def plane(case, fields, te):
    """omega_z and p on the plane z = pi at time te: the truth's and each
    fit's (64 x 64 arrays; p only from the Navier-Stokes state)."""
    tr = case.truth
    N = tr['N']
    u, w, p, _ = tr['eval'][te]
    out = dict(truth=(w[2, :, :, N // 2].cpu().numpy(), p[:, :, N // 2].cpu().numpy()))
    t = torch.full((case.grid.shape[0],), te, dtype=torch.float64, device=case.dev)
    for name, (sp, c) in fields.items():
        v = sp.at('v', case.grid, t, c)[..., 0]
        if c.shape[-2] == 7:
            wz = v[:, 5]
            ps = v[:, PB] - 0.5 * v[:, U].square().sum(1)
            pz = (ps - ps.mean()).view(N, N, N)[:, :, N // 2].cpu().numpy()
        else:
            wz = curl({o: sp.at(o, case.grid, t, c) for o in 'xyz'}, 0)[:, 2, 0]
            pz = None
        out[name] = (wz.view(N, N, N)[:, :, N // 2].cpu().numpy(), pz)
    return out


def plot(case, fields, report, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update({'font.family': 'sans-serif', 'text.color': INK, 'axes.labelcolor': INK2,
                         'axes.edgecolor': AXIS, 'xtick.color': INK2, 'ytick.color': INK2,
                         'axes.titlesize': 11, 'axes.titlecolor': INK, 'font.size': 9})
    tr = case.truth
    te = round(tr['T'] / 2, 9)
    sl = plane(case, fields, te)
    ns = report['navier_stokes']
    Mn, M = ns['particles'], ns['particles'][-1]
    fig, axs = plt.subplots(2, 5, figsize=(24, 9.5), constrained_layout=True)
    ext = [0, 2 * math.pi, 0, 2 * math.pi]
    cmap = diverging()

    # Row 1: omega_z and p on the plane z = pi, mid-window.
    k = int(round(te / (tr['obs_t'][1] - tr['obs_t'][0]).item()))
    xp = torch.remainder(tr['obs_x'][k], 2 * math.pi)[:M].cpu().numpy()
    near = np.abs(xp[:, 2] - math.pi) < math.pi / 8

    def field(ax, v, title, vmax, dots=False):
        im = ax.imshow(v.T, origin='lower', extent=ext, cmap=cmap, vmin=-vmax, vmax=vmax)
        if dots:
            ax.plot(xp[near, 0], xp[near, 1], 'o', ms=3, mfc=INK, mec='white', mew=0.6)
        ax.set(title=title, xlabel='x', ylabel='y', xticks=[], yticks=[])
        return im

    wmax = float(np.abs(sl['truth'][0]).max())
    vo = report['velocity_only']
    field(axs[0, 0], sl['truth'][0], rf'truth: vorticity $\omega_z$ at $z = \pi$, t = {te:g}',
          wmax, dots=True)
    field(axs[0, 1], sl['continuity'][0], r'smoothness + continuity: $\nabla \times u$ '
          f'({vo["continuity"]["best"][-1]["omega"]:.0%} error)', wmax)
    im = field(axs[0, 2], sl['navier_stokes'][0],
               rf'Navier-Stokes: $\omega$ ({ns["omega"][-1]:.0%} error)', wmax)
    fig.colorbar(im, ax=axs[0, :3], shrink=0.85, label=r'$\omega_z$')
    pmax = float(np.abs(sl['truth'][1]).max())
    field(axs[0, 3], sl['truth'][1], 'truth: pressure p (never observed)', pmax)
    im = field(axs[0, 4], sl['navier_stokes'][1],
               f'Navier-Stokes: p ({ns["p"][-1]:.0%} error)', pmax)
    fig.colorbar(im, ax=axs[0, 3:], shrink=0.85, label='p')
    axs[0, 0].text(0.02, 0.02, rf'dots: particles within $\pi/8$ of the plane ({M} in all)',
                   transform=axs[0, 0].transAxes, fontsize=8, color=INK,
                   bbox=dict(fc='white', ec='none', alpha=0.8))

    def chart(ax, title, xlabel, log=True):
        ax.set_title(title, loc='left')
        ax.set_xlabel(xlabel)
        if log:
            ax.set_xscale('log')
            ax.set_yscale('log')
        ax.grid(True, color=GRID, lw=0.8, which='major')
        ax.set_axisbelow(True)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)

    def percent(ax):
        lo, hi = ax.get_ylim()
        ticks = [v for v in (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1) if lo <= v <= hi]
        ax.set_yticks(ticks, [f'{v:.1%}' if v < 0.01 else f'{v:.0%}' for v in ticks])
        ax.minorticks_off()

    def end_labels(ax, items, gap=11):
        """Direct labels (x, y, text) right of line ends, pushed apart to at
        least gap points vertically (after the layout has settled)."""
        to_pt = 72 / fig.dpi
        ys = [ax.transData.transform((x, y))[1] * to_pt for x, y, _ in items]
        order = sorted(range(len(items)), key=lambda i: ys[i])
        placed = {}
        for i in order:
            lo = max([placed[j] + gap for j in placed] + [ys[i]])
            placed[i] = lo
        for i, (x, y, text) in enumerate(items):
            ax.annotate(text, (x, y), xytext=(6, placed[i] - ys[i]), textcoords='offset points',
                        va='center', fontsize=8.5, color=INK)

    def headroom(ax, factor=2.5):
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi * factor)

    # Row 2, left: error against the number of particles, per field.
    floor, pending = report['best_fit'], []
    for j, key in enumerate(('u', 'omega', 'p')):
        ax, ends = axs[1, j], []
        for name, (label, color) in METHODS.items():
            if name == 'navier_stokes':
                y = ns[key]
            elif key == 'p':
                continue
            else:
                y = [b[key] for b in vo[name]['best']]
            ax.plot(Mn, y, '-o', color=color, lw=2, ms=6, mec='white', mew=1, label=label)
            ends.append((Mn[-1], y[-1], label))
        ax.axhline(floor[key][0], color=INK2, lw=1.2)
        ax.annotate('best fit of the truth (floor)', (1, floor[key][0]),
                    xycoords=('axes fraction', 'data'), xytext=(0, 4),
                    textcoords='offset points', ha='right', va='bottom', fontsize=8.5,
                    color=INK2)
        ax.set_xlim(Mn[0] / 1.3, Mn[-1] * 3.2)
        chart(ax, {'u': 'velocity', 'omega': 'vorticity', 'p': 'pressure (never observed)'}[key]
              + ': relative L2 error', 'particles')
        ax.set_xticks(Mn, [str(m) for m in Mn])
        headroom(ax)
        percent(ax)
        pending.append((ax, ends))
        ax.legend(loc='upper left', fontsize=8, frameon=False)

    # Row 2, right: error over the window (Navier-Stokes), per particle count.
    times = ns['times']
    for j, key in enumerate(('u', 'p')):
        ax = axs[1, 3 + j]
        for i, m in enumerate(Mn):
            col = COUNTS[i - len(Mn) + len(COUNTS)] if len(Mn) <= len(COUNTS) else COUNTS[-1]
            ax.plot(times, ns[key + '_per_time'][i], '-o', color=col, lw=2, ms=5, mec='white',
                    mew=1, label=f'{m} particles')
        chart(ax, f'Navier-Stokes, {"velocity" if key == "u" else "pressure"} error over '
              'the window', 't', log=False)
        ax.set_yscale('log')
        ax.set_xlim(times[0] - 0.05, times[-1] + 0.05)
        headroom(ax, 2.0)
        percent(ax)
        ax.legend(loc='upper center', fontsize=8, frameon=False, ncol=2)
    fig.canvas.draw()                                   # settle the layout, then label
    for ax, ends in pending:
        end_labels(ax, ends)
    fig.savefig(os.path.join(out, 'navier_stokes.png'), dpi=100)
    print('wrote', os.path.join(out, 'navier_stokes.png'))


if __name__ == '__main__':
    main()
