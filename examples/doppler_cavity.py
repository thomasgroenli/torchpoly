"""Doppler reconstruction in a closed cavity: doppler.py's acquisition and
second-order fit, with walls.

The cavity is an ellipsoid on the transducer's axis: semi-axes (1.8, 1.8,
2.5), centred at depth 2.9, so it spans depths 0.4 to 5.4. The sector covers
91 % of it; the rest lies near the apex (5 %), past the last gate (2 %) and
past the sides.

The truth is navier_stokes.py's decaying flow, but inside the cavity with
no-slip walls, by volume penalization (Brinkman). In the periodic box the
solid outside the cavity is a porous medium of vanishing permeability eta:

    u_t = P[u x omega - chi u / eta] - nu k^2 u,

where chi is the solid's indicator, ramped up over one grid cell outside the
wall (Penalized), so the cavity's flow is exactly Navier-Stokes. It runs at
N = 128 with dt = eta (--truth-dt). u dies out within two grid cells past the
wall and slips on it, by 12 % of the cavity's rms at eta = 0.0025, 7 % at
eta / 4 and 4 % at eta / 16; the slip shows in the fit's errors throughout the
cavity. The initial field is navier_stokes's random one, masked to the cavity
and projected (k0 = 2.5, rms 2), and is spun up for 0.5.

The readings are doppler.py's, at the gates inside the cavity (the blood):
one recording, 'clutter 20 %', unless --scenarios names others.

The fit uses cubic B-splines on the cavity's bounding box, not periodic. A
level has h = 2 pi / n and an even number of cells per side, and the knots
continue past the box. It has these rows:

    data     the radial velocities (doppler.py)
    physics  doppler.second_order at the Gauss points of every cell that
             meets the cavity (the flow continues smoothly past the wall
             there), or only those up to --physics-reach h past it
    wall     sqrt(mu) u = 0 on the wall (no slip; or u . n only, no
             penetration), at surface quadrature points times the time Gauss
             points
    gauge    the rows see p only through grad p, so p + f(t) fits as well as
             p. The diagonal-weighted mean of its coefficients is held at zero
             at each time (Gauged)

Errors are measured at the 64^3 grid points inside the cavity, at the truth's
evaluation times:
- u over the whole cavity;
- u_seen (inside the sector) and u_unseen;
- radial and transverse, inside the sector;
- omega;
- p, with the cavity's mean removed at each time.

    python examples/doppler_cavity.py --device cuda:0 --out cavity
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os

import numpy as np
import torch

import doppler as dp
import navier_stokes as ns
import torchpoly
from navier_stokes import U
from spacetime import knot_vectors


class Ellipsoid:
    """The cavity: |(x - centre) / axes| < 1."""

    def __init__(self, centre, axes, dev):
        f64 = dict(dtype=torch.float64, device=dev)
        self.c, self.a = torch.tensor(centre, **f64), torch.tensor(axes, **f64)

    def inside(self, x):
        return ((x - self.c) / self.a).norm(dim=-1) < 1

    def level(self, x):
        """The signed distance (negative inside), to first order at the wall."""
        q = (x - self.c) / self.a
        r = q.norm(dim=-1)
        return (r - 1) * r / (q / self.a).norm(dim=-1)

    def bounds(self):
        return (self.c - self.a).tolist(), (self.c + self.a).tolist()

    def surface(self, spacing):
        """Quadrature on the wall: points (m, 3), outward normals (m, 3), area
        weights (m,). Gauss-Legendre in cos(theta) and uniform in phi, about
        `spacing` apart."""
        a, dev = self.a.cpu().numpy(), self.c.device
        nu_, nphi = math.ceil(math.pi * a.max() / spacing), math.ceil(2 * math.pi * a[:2].max()
                                                                     / spacing)
        u, wu = np.polynomial.legendre.leggauss(nu_)
        phi = 2 * math.pi * (np.arange(nphi) + 0.5) / nphi
        u, phi = np.meshgrid(u, phi, indexing='ij')
        st, ct, sp, cp = np.sqrt(1 - u ** 2), u, np.sin(phi), np.cos(phi)
        x = np.stack([a[0] * st * cp, a[1] * st * sp, a[2] * ct], -1)
        xth = np.stack([a[0] * ct * cp, a[1] * ct * sp, -a[2] * st], -1)
        xph = np.stack([-a[0] * st * sp, a[1] * st * cp, 0 * st], -1)
        dA = np.linalg.norm(np.cross(xth, xph), axis=-1) / st * wu[:, None] * (2 * math.pi / nphi)
        nrm = x / a ** 2
        nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
        f64 = dict(dtype=torch.float64, device=dev)
        return (torch.tensor(x.reshape(-1, 3), **f64) + self.c,
                torch.tensor(nrm.reshape(-1, 3), **f64), torch.tensor(dA.reshape(-1), **f64))


class Penalized(ns.Spectral):
    """navier_stokes.Spectral with the solid outside the cavity penalized:
    chi u / eta in the nonlinear term, chi a function of the signed distance d
    to the wall (negative in the fluid) and w one grid cell:
    - 'outside': 0 for d <= 0, smoothstep(d / w) up to 1 at d = w. The fluid
      is exactly Navier-Stokes; u decays to ~0 within 2 cells outside, and
      slips on the nominal wall by about 10 % of the cavity's rms (N = 128);
    - 'tanh': (1 + tanh(d / w)) / 2. The force dominates u_t up to 3 cells
      inside the wall, so the flow there is a porous layer, not
      Navier-Stokes.
    fields() gives the pressure that includes the penalty's gradient part;
    where chi = 0 it is the flow's own."""

    def __init__(self, N, nu, dev, cavity, eta, mask='outside'):
        super().__init__(N, nu, dev)
        g = torch.arange(N, dtype=torch.float64, device=dev) * (2 * math.pi / N)
        x = torch.stack(torch.meshgrid(g, g, g, indexing='ij'), -1)
        d = cavity.level(x) / (2 * math.pi / N)
        if mask == 'tanh':
            self.chi = 0.5 * (1 + torch.tanh(d))
        else:
            s = d.clamp(0, 1)
            self.chi = s * s * (3 - 2 * s)
        self.eta = eta

    def initial(self, k0, urms, seed):
        """Spectral's random field, masked to the cavity and projected, with
        rms urms inside."""
        u = self.to_physical(super().initial(k0, 1.0, seed)) * (1 - self.chi)
        uh = self.project(self.to_spectral(u)) * self.dealias
        uh[:, 0, 0, 0] = 0
        fluid = 1 - self.chi
        rms = ((self.to_physical(uh).square().sum(0) * fluid).sum() / fluid.sum()).sqrt()
        return uh * (urms / rms)

    def nonlinear(self, uh):
        u, w = self.to_physical(uh), self.to_physical(self.curl(uh))
        return self.to_spectral(torch.cross(u, w, dim=0) - self.chi / self.eta * u) * self.dealias


class BoxSplines(ns.Splines):
    """Cubic B-splines on the box lo + [0, cells_d h] per dimension (uniform
    knots that continue 3 cells past the box: cells_d + 3 coefficients, slot j
    of cell i coefficient i + j, the first and last three reaching outside),
    and on [0, T] as navier_stokes.Splines."""

    def __init__(self, lo, cells, h, nt, T, dev, dtype):
        self.n, self.nt, self.T, self.dev, self.dtype = None, nt, T, dev, dtype
        self.basis, self.lo, self.h, self.ht = 'cubic', tuple(lo), h, T / nt
        kt = knot_vectors(1, nt, 1.0, T)[1]
        self.knots = tuple(torchpoly.KnotVector(l + h * np.arange(k + 4))
                           for l, k in zip(lo, cells)) + (kt,)
        self.shape = tuple(cells) + (nt,)
        self.extents = tuple(k + 3 for k in cells) + (nt + 3,)
        self._ops = {}
        self.ops = {o: self.op(o, (3, 3, 3)) for o in 'vxyzt'}

    def span(self, d):
        return ((self.lo[d], self.lo[d] + self.shape[d] * self.h) if d < 3 else (0.0, self.T))


class Gauged(ns.Problem):
    """navier_stokes.Problem plus (1 / 2) sum_l (d_l . c_l)^2 / sum(d_l):
    - c_l is the pressure's (field 3) coefficients at time coefficient l,
      per channel;
    - d_l is their diagonal of the normal operator at the first
      linearization.
    The rows see p only through its gradient, and the B-splines sum to one,
    so a constant in space is invisible to them: without this term only eps
    holds the pressure's level. The term holds the diagonal-weighted mean of
    the coefficients at zero. In Jacobi-scaled coordinates it adds the
    scaled constant, normalized, times itself: the null mode gets eigenvalue
    1. The coefficients outside the rows' reach (diagonal eps) barely count."""

    field = 3

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.d = None

    def mean(self, c):
        """The diagonal-weighted mean per time coefficient and channel, (nt + 3, S)."""
        return (self.d * c[..., self.field, :]).sum((0, 1, 2)) / self.dsum

    def objective(self, c):
        return super().objective(c) + 0.5 * (self.dsum * self.mean(c).square()).sum(0)

    def linearize(self, c):
        obj, g = super().linearize(c)
        if self.d is None:
            self.d = super().diag()[..., self.field, :]
            self.dsum = self.d.sum((0, 1, 2))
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


def moved(obj, dev):
    """obj with every tensor in it (through dicts and lists) on dev."""
    if torch.is_tensor(obj):
        return obj.to(dev)
    if isinstance(obj, dict):
        return {k: moved(v, dev) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(moved(v, dev) for v in obj)
    return obj


def no_slip(F, aux):
    """sqrt(mu dA dt) u at wall points: (m, 3, S)."""
    return F['v'][:, U] * aux['sw'][:, None, None]


def no_penetration(F, aux):
    """sqrt(mu dA dt) u . n at wall points: (m, 1, S)."""
    return (F['v'][:, U] * aux['n'][:, :, None]).sum(1, keepdim=True) * aux['sw'][:, None, None]


class Cavity(dp.Doppler):
    """doppler.Doppler in an ellipsoidal cavity: the truth with walls, the
    readings in the blood, the fit's space on the cavity's bounding box and
    errors inside the cavity."""

    def __init__(self, dev, dtype, centre=(math.pi, math.pi, 2.9), axes=(1.8, 1.8, 2.5),
                 N=128, k0=2.5, urms=2.0, t0=0.5, dt=0.0025, mask='outside', cache=None, **kw):
        self.cavity = Ellipsoid(centre, axes, dev)
        self.N, self.k0, self.urms, self.t0, self.dt = N, k0, urms, t0, dt
        self.mask, self.cache = mask, cache
        super().__init__(dev, dtype, **kw)

        # The evaluation grid: the 64^3 grid points inside the cavity.
        s = N // 64
        g = torch.arange(N, device=dev)
        I = torch.stack(torch.meshgrid(g, g, g, indexing='ij'), -1).reshape(-1, 3)
        x = I.double() * (2 * math.pi / N)
        keep = self.cavity.inside(x) & (I % s == 0).all(1)
        self.grid_index, self.grid = keep.nonzero()[:, 0], x[keep]
        self.inside = self.in_sector(self.grid)
        rel = self.grid[self.inside] - self.apex
        self.n_grid = -rel / rel.norm(dim=1, keepdim=True)
        u0 = self.truth['snapshots'][0.0][:3].double()           # |u| on the wall at t = 0
        S = ns.Spectral(N, self.nu, dev)
        uw = S.at_points(S.to_spectral(u0), self.cavity.surface(0.1)[0], 1024).norm(dim=1)
        u0 = u0.reshape(3, -1)[:, self.grid_index]
        rms = float(u0.square().sum(0).mean().sqrt())
        self.sizes.pop('sector_fraction')
        self.sizes.update(cavity_points=int(keep.sum()),
                          cavity_seen=float(self.inside.double().mean()),
                          cavity_rms=rms, cavity_max=float(u0.norm(dim=0).max()),
                          wall_rms=float(uw.square().mean().sqrt()) / rms)

    def simulate(self, seed):
        """The truth; with a cache directory, saved there and loaded again
        when the parameters match."""
        path = None
        if self.cache:
            key = repr((seed, self.N, self.k0, self.urms, self.t0, self.dt, self.mask,
                        self.cavity.c.tolist(), self.cavity.a.tolist()))
            digest = hashlib.sha1(key.encode()).hexdigest()[:12]
            path = os.path.join(self.cache, f'truth_{digest}.pt')
            if os.path.exists(path):
                return moved(torch.load(path), self.dev)
        tr = ns.simulate(self.dev, 1, seed, N=self.N, k0=self.k0, urms=self.urms, t0=self.t0,
                         dt=self.dt, obs_every=round(0.05 / self.dt),
                         eval_every=round(0.125 / self.dt), spectral=self.spectral)
        if path:
            os.makedirs(self.cache, exist_ok=True)
            torch.save(moved(tr, 'cpu'), path + '.part')
            os.replace(path + '.part', path)
        return tr

    def spectral(self, N, nu, dev):
        return Penalized(N, nu, dev, self.cavity, self.dt, self.mask)

    def kept(self, x):
        return self.cavity.inside(x)

    def compare(self, add, ue, ur, we, wr, pe, pr):
        seen, n = self.inside, self.n_grid.to(ue.dtype)[..., None]
        ur, wr = ur[..., None], wr[..., None]
        du = ue - ur
        add('u', du, ur)
        add('u_seen', du[seen], ur[seen])
        add('u_unseen', du[~seen], ur[~seen])
        rad, rref = (du[seen] * n).sum(1, keepdim=True), (ur[seen] * n).sum(1, keepdim=True)
        add('radial', rad, rref)
        add('transverse', du[seen] - rad * n, ur[seen] - rref * n)
        add('omega', we - wr, wr)
        if pe is not None:
            pe, pr = pe[:, None], pr[:, None]
            add('p', (pe - pe.mean(0)) - (pr - pr.mean())[..., None], pr - pr.mean())

    # --- The fit ------------------------------------------------------------

    def space(self, n, nt):
        """The splines of a level: h = 2 pi / n on the cavity's bounding box,
        an even number of cells per side (so the next level's nest)."""
        h = 2 * math.pi / n
        lo, hi = self.cavity.bounds()
        cells = [2 * math.ceil((b - a) / (2 * h)) for a, b in zip(lo, hi)]
        return BoxSplines(lo, cells, h, nt, self.T, self.dev, self.dtype)

    def cells(self, sp):
        """The space-time cells (m, 4) whose spatial cell meets the cavity
        (5^3 sample points per cell), time fastest."""
        f = torch.linspace(0, 1, 5, dtype=torch.float64, device=self.dev)
        sub = torch.stack(torch.meshgrid(f, f, f, indexing='ij'), -1).reshape(-1, 3)
        idx = torch.stack(torch.meshgrid(*[torch.arange(k, device=self.dev)
                                           for k in sp.shape[:3]], indexing='ij'),
                          -1).reshape(-1, 3)
        lo = torch.tensor(sp.lo, dtype=torch.float64, device=self.dev)
        x = lo + (idx[:, None].double() + sub) * sp.h
        meet = idx[self.cavity.inside(x).any(1)].cpu().numpy()
        t = np.arange(sp.nt)
        return np.concatenate([np.repeat(meet, len(t), 0), np.tile(t, len(meet))[:, None]], 1)

    def physics(self, sp, ops, fn, reach=math.inf):
        """Rows fn at the Gauss points of the cells meeting the cavity, those
        at most reach * h past the wall."""
        iv, fr, sw = sp.gauss(2, self.cells(sp))
        if reach < math.inf:
            lo = torch.tensor(sp.lo, dtype=torch.float64, device=self.dev)
            x = lo + (iv[:, :3].double() + fr[:, :3].double()) * sp.h
            keep = self.cavity.level(x) <= reach * sp.h
            iv, fr, sw = iv[keep], fr[keep], sw[keep]
        return ns.Block(sp, iv, fr, ops, fn, dict(sw=sw))

    def wall(self, sp, mu, kind='no-slip'):
        """The wall rows: points about h / 2 apart, 2 Gauss points per time cell."""
        x, nrm, dA = self.cavity.surface(sp.h / 2)
        s, w = np.polynomial.legendre.leggauss(2)
        t = torch.tensor(((np.arange(sp.nt)[:, None] + (s + 1) / 2) * sp.ht).ravel(),
                         dtype=torch.float64, device=self.dev)
        wt = torch.tensor(np.tile(w / 2 * sp.ht, sp.nt), dtype=torch.float64, device=self.dev)
        m = x.shape[0]
        iv, fr = sp.encode(x.repeat(len(t), 1), t.repeat_interleave(m))
        sw = (mu * dA[None] * wt[:, None]).sqrt().reshape(-1).to(self.dtype)
        fn = no_slip if kind == 'no-slip' else no_penetration
        return ns.Block(sp, iv, fr, 'v', fn, dict(sw=sw, n=nrm.repeat(len(t), 1).to(self.dtype)))

    def best_fit(self, sp, cg_max=3000):
        """The truth's least-squares fit in the splines: u and p at the
        evaluation grid at every snapshot time (p's cavity mean removed), by
        CG. Returns coefficients (extents, 4, 1)."""
        idx, x = self.grid_index, self.grid
        xs, ts, ys = [], [], []
        for t, f in sorted(self.truth['snapshots'].items()):
            f = f.reshape(7, -1)[:, idx].double()
            u, P = f[:3], f[6]
            p = P - 0.5 * u.square().sum(0)
            xs.append(x)
            ts.append(torch.full((x.shape[0],), t, dtype=torch.float64, device=self.dev))
            ys.append(torch.cat([u, (p - p.mean())[None]]).T)
        iv, fr = sp.encode(torch.cat(xs), torch.cat(ts))
        y = torch.cat(ys).to(self.dtype)

        def fn(F, aux):
            return F['v'] - aux['y'][..., None]
        prob = ns.Problem(sp, [ns.Block(sp, iv, fr, 'v', fn, dict(y=y))], 4, 1)
        c, _ = prob.gauss_newton(sp.zeros(4, 1), steps=2, forcing=1e-6, cg_tol=1e-6,
                                 cg_max=cg_max)
        return c


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--dtype', choices=('float32', 'float64'), default='float32')
    ap.add_argument('--out', default='cavity')
    ap.add_argument('--n', type=int, default=32, help='cells per 2 pi (h = 2 pi / n)')
    ap.add_argument('--nt', type=int, default=12, help='cells in time (even)')
    ap.add_argument('--lam', type=float, nargs='+', default=[1e4], help='physics weights')
    ap.add_argument('--mu', type=float, nargs='+', default=[1e6], help='wall weights')
    ap.add_argument('--wall', choices=('no-slip', 'no-penetration'), default='no-slip')
    ap.add_argument('--physics-reach', type=float, default=math.inf,
                    help='physics rows at most this many h past the wall (default: the '
                         'whole cells that meet the cavity)')
    ap.add_argument('--truth-wall', choices=('outside', 'tanh'), default='outside',
                    help="the truth's penalization mask (Penalized)")
    ap.add_argument('--truth-dt', type=float, default=0.0025,
                    help="the truth's time step, and its penalization's eta")
    ap.add_argument('--truth-cache', default=None,
                    help='a directory to keep truths in (about 3.5 GB each)')
    ap.add_argument('--gauge', action=argparse.BooleanOptionalAction, default=True,
                    help="fix the pressure's level (else only eps holds it)")
    ap.add_argument('--sigma', type=float, default=0.02, help='velocity noise')
    dp.add_scenarios(ap)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--frame-dt', type=float, default=0.4, help='time between volumes')
    ap.add_argument('--beams', type=int, default=48, help='beams per steering angle')
    ap.add_argument('--gates', type=int, default=64, help='range gates per beam')
    ap.add_argument('--thin', action=argparse.BooleanOptionalAction, default=True,
                    help='the coarse level sees the readings per cell of the fine level')
    ap.add_argument('--cg-max', type=int, default=300, help='CG iterations per step, at most')
    ap.add_argument('--forcing', type=float, default=0.1,
                    help='CG tolerance |g| / |g_0|, at most')
    ap.add_argument('--rtol', type=float, default=3e-3,
                    help='a scenario stops once a step gains less than this, relative')
    ap.add_argument('--steps', type=int, default=12, help='Gauss-Newton steps per level, at most')
    args = ap.parse_args()
    dev, dtype = torch.device(args.device), getattr(torch, args.dtype)
    torchpoly.set_option('residency', 0)
    os.makedirs(args.out, exist_ok=True)
    log = lambda m: print(m, flush=True)  # noqa: E731
    levels = [(args.n // 2, args.nt // 2), (args.n, args.nt)]
    gn = dict(cg_max=args.cg_max, forcing=args.forcing, rtol=args.rtol, steps=args.steps)

    case = Cavity(dev, dtype, sigma=args.sigma, seed=args.seed, beams=args.beams,
                  gates=args.gates, frame_dt=args.frame_dt, scan='instant', mask=args.truth_wall,
                  dt=args.truth_dt, cache=args.truth_cache, scenarios=args.scenarios, log=log)
    sp = case.space(args.n, args.nt)
    if args.thin:
        case.fine = math.prod(sp.shape)
    sz = case.sizes
    log(f'truth: {case.truth["seconds"]:.0f} s; cavity rms {sz["cavity_rms"]:.2f}, max '
        f'{sz["cavity_max"]:.2f}, wall rms {sz["wall_rms"]:.1%} of it; {sz["cavity_seen"]:.1%} of '
        f'the cavity in the sector; {sz["readings"]} readings, radial rms {sz["radial_rms"]:.3f}, '
        'lost ' + ', '.join(f'{v:.1%}' for v in sz['lost']))
    log(f'splines: {sp.shape[:3]} cells of h = {sp.h:.3f} x {args.nt} in time, '
        f'{len(case.cells(sp)) // args.nt} meeting the cavity')
    report = dict(args=vars(args), sizes=sz, scenarios=list(case.scenarios), runs={})

    floor = case.errors(sp, case.best_fit(sp))
    report['best_fit'] = floor
    log('best fit: ' + ', '.join(f'{k} {floor[k][0]:.4f}' for k in dp.ERROR_KEYS if k in floor))

    S = len(case.scenarios)
    problem = Gauged if args.gauge else ns.Problem
    for lam in args.lam:
        for mu in args.mu:
            name = f'lam {lam:g}, mu {mu:g}'
            rows = lambda sp: [case.physics(sp, dp.SECOND_ORDER_OPS,  # noqa: E731
                                            dp.second_order(case.nu, lam), args.physics_reach),
                               case.wall(sp, mu, args.wall)]
            res, lv = dp.run(case, levels, 4, S, rows, log, name, space=case.space,
                             problem=problem, **gn)
            report['runs'][name] = dict(res, lam=lam, mu=mu)
            torch.save(lv[-1]['c'].cpu(), os.path.join(
                args.out, name.replace(', ', '_').replace(' ', '-') + '.pt'))
            dp.show(log, res, case.scenarios)
            if 'derivative_check' not in report:
                report['derivative_check'] = chk = ns.derivative_check(lv[0])
                log('J^T r against autograd: reverse mode {reverse:.1e}, '
                    'forward mode {forward:.1e} (relative)'.format(**chk))
            with open(os.path.join(args.out, 'report.json'), 'w') as fh:
                json.dump(report, fh, indent=1)


if __name__ == '__main__':
    main()
