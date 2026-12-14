"""3D + time data assimilation from ultrasound Doppler: Navier-Stokes from
radial velocities in a pyramidal sector.

The truth is navier_stokes.py's: decaying turbulence in the periodic box
[0, 2 pi)^3 (nu = 0.035) over a window of T = 2. A transducer at the apex
a = (pi, pi, 0), the centre of the box's bottom face, scans a pyramidal
sector: beams uniform in two steering angles (direction (tan th1, tan th2, 1)
normalized, th1 and th2 within +-37.5 degrees) and range gates uniform in
depth from 0.25 to 5. Every 0.05 a frame reads, at every gate, the velocity
along the beam towards the apex,

    y = u(x) . n + noise,    n = (a - x) / |a - x|,

and nothing else: the two transverse components are never observed. The
truth at the gates comes from a cubic B-spline interpolant of the spectral
field on 128^3 cells (exact at its grid points, built by FFT), evaluated by
torchpoly. The scenarios (--scenarios; one recording, 'clutter 20 %', by
default) are the channels of one solve, and share the frames and one noise
draw:

    clean         sigma = 0.02 everywhere
    degraded      sigma growing with depth, 0.02 (1 + 2 (r / 5)^2), and five
                  times that in patches (the top 8 % of a smooth random field
                  over beams, gates and frames)
    clutter q %   degraded, and every reading whose radial velocity is below
                  q % of its rms lost (the clutter filter is a high-pass on
                  the radial velocity)

The dropouts follow the flow: they fall where it is slow or crosses the beam,
where the transverse component dominates. The fit knows each reading's noise
level (its weight is 1 / sigma); a lost reading has weight 0.

Fits, all cubic B-splines on 32^3 x 6 cells, coarse to fine from 16^3 x 3
(navier_stokes.py's machinery):

    first order   velocity-vorticity-pressure (navier_stokes.py), the rows
                  omega - curl u weighted by beta
    second order  the classical rows on u and the static pressure p:
                  u_t + (u . grad) u + grad p - nu lap u = 0, div u = 0
    continuity    the velocity alone: data, smoothness and div u = 0 (as in
                  vector flow mapping), at the best smoothing weight of a
                  sweep as judged against the truth

each physics fit at every lam given. Errors are relative L2 over the window
on the 64^3 grid points inside the sector: of u, of its radial and
transverse parts (each against the truth's own), of omega and of the static
pressure (sector means removed); and of u over the whole box. Alongside, from
the same samples (every point, evaluation time and component): Pearson's
correlation and the nRMSE, the RMSE over the reference's range (max - min).
Every fit's coefficients are saved next to the report.

RESULTS_PLACEHOLDER

    python examples/doppler.py --device cuda:0 --out doppler
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import time

import numpy as np
import torch

import navier_stokes as ns
import torchpoly
from navier_stokes import PB, U, W
from spacetime import CUBIC

SECOND_ORDER_OPS = ('v', 'x', 'y', 'z', 't', 'xx', 'yy', 'zz')
SCENARIOS = ('clutter 20 %',)                  # the default: one realistic recording


def scenario(name):
    """A scenario's name: 'clean', 'degraded' or 'clutter <q> %' (also
    'clutter<q>')."""
    m = re.fullmatch(r'clutter\s*(\d+(?:\.\d+)?)\s*%?', name.strip())
    if m:
        return f'clutter {m.group(1)} %'
    if name.strip() in ('clean', 'degraded'):
        return name.strip()
    raise ValueError(f"a scenario is 'clean', 'degraded' or 'clutter <q> %', not {name!r}")


def add_scenarios(ap):
    """The --scenarios option."""
    ap.add_argument('--scenarios', type=scenario, nargs='+', default=list(SCENARIOS),
                    metavar='NAME', help="the recordings fitted, as channels of one solve: "
                    "clean, degraded or clutter<q> (q %% of the radial rms lost); default "
                    "clutter20")


# ---------------------------------------------------------------------------
# The data: radial velocities in a pyramidal sector.
# ---------------------------------------------------------------------------

def interpolant(u, M=128):
    """Cubic B-spline coefficients (M, M, M, 3) on M periodic cells per side
    that interpolate the band-limited field u (3, N, N, N) at the M^3 grid
    points: its spectrum, zero-padded, divided by the cubic's symbol per
    dimension (slot j of interval i is coefficient i + j, so the values at
    the grid points are (c_i + 4 c_{i+1} + c_{i+2}) / 6)."""
    N = u.shape[-1]
    uh = torch.fft.rfftn(u.double(), dim=(-3, -2, -1), norm='forward')
    ch = torch.zeros(3, M, M, M // 2 + 1, dtype=uh.dtype, device=u.device)
    src = (slice(0, N // 2), slice(N // 2 + 1, N))              # k >= 0, k < 0 (no Nyquist)
    dst = (slice(0, N // 2), slice(M - N // 2 + 1, M))
    for si, di in zip(src, dst):
        for sj, dj in zip(src, dst):
            ch[:, di, dj, :N // 2] = uh[:, si, sj, :N // 2]
    th = 2 * math.pi * torch.fft.fftfreq(M, 1 / M).to(u.device, torch.float64) / M
    thz = 2 * math.pi * torch.fft.rfftfreq(M, 1 / M).to(u.device, torch.float64) / M
    g = lambda t: 6 * torch.exp(-1j * t) / (4 + 2 * torch.cos(t))  # noqa: E731
    ch *= g(th)[:, None, None] * g(th)[None, :, None] * g(thz)[None, None, :]
    c = torch.fft.irfftn(ch, s=(M, M, M), dim=(-3, -2, -1), norm='forward')
    return c.permute(1, 2, 3, 0).contiguous()


def cubic_bases(M, dev):
    kv = torchpoly.KnotVector(torch.linspace(0, 2 * math.pi, M + 1, dtype=torch.float64))
    return [torchpoly.Basis(torch.tensor(CUBIC[None], device=dev), kv)] * 3


class Doppler:
    """The truth, the sector's readings for each scenario, and errors
    against the truth inside the sector. Duck-types navier_stokes.Case for
    navier_stokes.solve and best_fit (T, dev, dtype, truth, data_block)."""

    def __init__(self, dev, dtype, sigma=0.02, seed=0, opening=75.0, depth=(0.25, 5.0),
                 beams=48, gates=64, patch=5.0, patch_fraction=0.08, scenarios=SCENARIOS,
                 frame_dt=0.05, scan='instant', mla=(1, 1), timing='true', log=print):
        self.dev, self.dtype = dev, dtype
        self.scenarios = tuple(scenario(s) for s in scenarios)
        self.fine = None                        # the finest grid's cells, for data_block
        self.truth = tr = self.simulate(seed)
        self.T, self.nu, N = tr['T'], tr['nu'], tr['N']
        self.apex = torch.tensor([math.pi, math.pi, 0.0], dtype=torch.float64, device=dev)
        self.half, self.depth = math.radians(opening) / 2, depth
        f64 = dict(dtype=torch.float64, device=dev)

        # Gates: (beams, beams, gates), the frames on top.
        th = torch.linspace(-self.half, self.half, beams, **f64)
        t1, t2 = torch.meshgrid(th, th, indexing='ij')
        d = torch.stack([t1.tan(), t2.tan(), torch.ones_like(t1)], -1)
        d = d / d.norm(dim=-1, keepdim=True)
        r = torch.linspace(*depth, gates, **f64)
        x = self.apex + r[None, None, :, None] * d[:, :, None, :]
        n = (-d[:, :, None, :]).expand_as(x)
        # Acquisition times per beam, (K, B, B): frames every frame_dt, all
        # beams at once ('instant'), or a rolling shutter ('rolling') filling
        # the frame: azimuth (th2) swept fast, elevation (th1) slow, mla =
        # (elevation, azimuth) beams per transmit read together. The fit is
        # told the true times, the nominal ones (the rolling shutter without
        # MLA), or the frame's mid-time.
        K = int(math.floor(self.T / frame_dt + 1e-9)) + (scan == 'instant')
        t_k = (torch.arange(K, **f64) * frame_dt)[:, None, None]

        def sweep(ge, ga):
            e = torch.div(torch.arange(beams, **f64), ge, rounding_mode='floor')
            a = torch.div(torch.arange(beams, **f64), ga, rounding_mode='floor')
            ne, na = math.ceil(beams / ge), math.ceil(beams / ga)
            return (e[:, None] + (a[None, :] + 0.5) / na) / ne                 # in [0, 1)

        if scan == 'instant':
            true = told = t_k.expand(K, beams, beams)
        else:
            true = t_k + frame_dt * sweep(*mla)
            told = dict(true=true, nominal=t_k + frame_dt * sweep(1, 1),
                        frame=(t_k + frame_dt / 2).expand(K, beams, beams))[timing]

        # The truth along the acquisition, each beam read at the step nearest
        # its time: from the snapshots when every such step has one
        # (instantaneous volumes), else the simulation's window run again
        # (ns.simulate's spin-up, then its RK4 steps).
        dt = tr['dt']
        S_ = self.spectral(N, self.nu, dev)
        step = torch.round(true / dt).long().flatten()
        order = torch.argsort(step)
        counts = torch.bincount(step, minlength=int(round(self.T / dt)) + 1).tolist()
        rerun = any(cnt and round(i * dt, 9) not in tr['snapshots'] for i, cnt in enumerate(counts))
        if rerun:
            uh = S_.initial(tr['k0'], tr['urms'], seed)
            for _ in range(int(round(tr['t0'] / dt))):
                uh = ns.rk4(S_, uh, None, dt)[0]
        bases = cubic_bases(2 * N, dev)                # the interpolant's grid
        iv, fr = torchpoly.encode(bases, x.reshape(-1, 3))
        nflat, gate = n.reshape(-1, 3), torch.arange(gates, device=dev)
        vr = torch.empty(K * beams * beams, gates, **f64)
        check, drift, s0 = None, 0.0, 0
        for i, cnt in enumerate(counts):
            t = round(i * dt, 9)
            if not rerun:
                if not cnt:
                    continue
                u = tr['snapshots'][t][:3].double()
                uh = S_.to_spectral(u)
            elif cnt or t in tr['snapshots']:
                u = S_.to_physical(uh)
            if rerun and t in tr['snapshots']:                               # the re-run, checked
                drift = max(drift, float((u - tr['snapshots'][t][:3]).abs().max()))
            if cnt:
                beam = order[s0:s0 + cnt]
                s0 += cnt
                g = ((beam % (beams * beams))[:, None] * gates + gate).flatten()
                vel = torchpoly.forward(bases, iv[g], fr[g], interpolant(u, 2 * N))
                vr[beam] = (vel * nflat[g]).sum(1).view(cnt, gates)
                if check is None and 2 * i >= len(counts):                   # against the series
                    idx = g[::max(1, g.numel() // 1000)]
                    exact = S_.at_points(uh, x.reshape(-1, 3)[idx])
                    check = float((vel[::max(1, g.numel() // 1000)] - exact).abs().max()
                                  / exact.square().mean().sqrt())
            if rerun and i + 1 < len(counts):
                uh = ns.rk4(S_, uh, None, dt)[0]
        vr = vr.view(K, *x.shape[:3])                                        # (K, B, B, G)
        timing_error = float((told - true).abs().max())
        log(f'Doppler: {K} frames of {beams}^2 beams x {gates} gates every {frame_dt:g} ('
            + ('instant' if scan == 'instant' else f'rolling shutter, MLA {mla[0]} x {mla[1]}, '
               f'the fit told the {timing} times: off by {timing_error:.3g} at most')
            + ('); the re-run simulation against its snapshots ' + f'{drift:.1e}' if rerun
               else '), read from the snapshots')
            + f'; the interpolated truth against the Fourier series {check:.1e} of the rms')

        # Noise, degradation, clutter.
        gen = torch.Generator('cpu').manual_seed(seed + 3)
        xi = torch.randn(vr.shape, generator=gen, dtype=torch.float64).to(dev)
        field = torch.randn(vr.shape, generator=gen, dtype=torch.float64).to(dev)
        for dim, ell in zip(range(4), (1.5, 3.0, 3.0, 4.0)):                 # frames, beams, gates
            k = torch.fft.fftfreq(vr.shape[dim], device=dev).view(
                [-1 if i == dim else 1 for i in range(4)])
            field = torch.fft.ifft(torch.fft.fft(field, dim=dim)
                                   * torch.exp(-0.5 * (2 * math.pi * k * ell) ** 2), dim=dim).real
        patches = field > torch.quantile(field.flatten().float().cpu(), 1 - patch_fraction).item()
        deep = sigma * (1 + 2 * (r / depth[1]) ** 2)[None, None, None, :]
        degraded = deep * torch.where(patches, patch, 1.0)
        keep = self.kept(x).expand_as(vr)                 # the gates read (all, or the blood's)
        rms = float(vr[keep].square().mean().sqrt())
        sig, lost = [], []
        for name in self.scenarios:
            sig.append(torch.full_like(vr, sigma) if name == 'clean' else degraded)
            lost.append(vr.abs() < float(name.split()[1]) / 100 * rms if name.startswith('clutter')
                        else torch.zeros_like(vr, dtype=torch.bool))
        self.y = torch.stack([vr + s * xi for s in sig], -1)[keep].to(dtype)
        self.w = torch.stack([torch.where(lo, 0.0, 1 / s) for s, lo in zip(sig, lost)],
                             -1)[keep].to(dtype)
        self.x = x.expand(K, *x.shape)[keep]
        self.t = told[..., None].expand(*vr.shape)[keep].contiguous()
        self.n = n.expand(K, *n.shape)[keep].to(dtype)
        self.sizes = dict(frames=K, frame_dt=frame_dt, scan=scan, mla=list(mla), timing=timing,
                          timing_error=timing_error, rerun_drift=drift,
                          beams=beams, gates=gates, readings=int(keep.sum()),
                          radial_rms=rms, patches=float(patches[keep].double().mean()),
                          lost=[float(lo[keep].double().mean()) for lo in lost],
                          interpolation_check=check)

        # The evaluation grid, and the sector in it.
        g = torch.arange(N, **f64) * (2 * math.pi / N)
        self.grid = torch.stack(torch.meshgrid(g, g, g, indexing='ij'), -1).reshape(-1, 3)
        self.grid_index = None                  # the grid is the truth's whole grid
        self.inside = self.in_sector(self.grid)
        rel = self.grid[self.inside] - self.apex
        self.n_grid = -rel / rel.norm(dim=1, keepdim=True)
        self.sizes['sector_fraction'] = float(self.inside.double().mean())

    def simulate(self, seed):
        """The truth (navier_stokes.simulate's dict)."""
        return ns.simulate(self.dev, 1, seed)       # the flow does not depend on particles

    def spectral(self, N, nu, dev):
        """The truth's solver, for the re-run along the acquisition."""
        return ns.Spectral(N, nu, dev)

    def kept(self, x):
        """The gates x (..., 3) read: all of them."""
        return torch.ones(x.shape[:-1], dtype=torch.bool, device=x.device)

    def in_sector(self, x):
        """Points x (..., 3) inside the scanned sector."""
        rel = x - self.apex
        dist = rel.norm(dim=-1)
        ang = lambda c: torch.atan2(rel[..., c], rel[..., 2]).abs() <= self.half  # noqa: E731
        return ((rel[..., 2] > 0) & (dist >= self.depth[0]) & (dist <= self.depth[1])
                & ang(0) & ang(1))

    def data_block(self, sp, S):
        """Radial-velocity rows for S channels: the scenarios repeated. With
        self.fine set (the finest grid's cells), a coarser grid sees a random
        1 / k of the readings, k the ratio of its cells to the finest, with
        weights times sqrt(k): the same readings per cell and the same balance
        against the physics rows, at 1 / k of the cost."""
        x, t, n, y, w = self.x, self.t, self.n, self.y, self.w
        k = max(1, round(self.fine / math.prod(sp.shape))) if self.fine else 1
        if k > 1:
            gen = torch.Generator('cpu').manual_seed(k)
            keep = torch.randperm(x.shape[0], generator=gen)[:x.shape[0] // k]
            keep = keep.sort().values.to(self.dev)
            x, t, n, y, w = (a[keep] for a in (x, t, n, y, w))
            w = w * math.sqrt(k)
        iv, fr = sp.encode(x, t)
        rep = S // y.shape[1]
        return ns.Block(sp, iv, fr, 'v', radial_data,
                        dict(n=n, y=y.repeat(1, rep), w=w.repeat(1, rep)))

    def chi2(self, block, c):
        """The data misfit per channel, sum r^2 / readings kept."""
        r = block.rows(c)
        return (r.square().sum((0, 1)) / (block.aux['w'] > 0).sum(0)).tolist()

    def errors(self, sp, c):
        """Errors per channel against the truth at the 64^3 grid points inside
        the sector and the truth's evaluation times: of u, its radial and
        transverse parts, omega and the static pressure (its sector mean
        removed at each time); and of u over the whole box. Every point, time
        and component is one sample: the relative L2 error |est - ref| / |ref|
        (under the quantity's own key), the RMSE over the reference's range
        max - min ('nrmse') and Pearson's correlation ('corr'). The state is u
        (F = 3), u and p (F = 4) or u, omega and P (F = 7)."""
        F, acc = c.shape[-2], {}

        def add(k, e, ref):
            """e = est - ref (m, c, S), ref (m, c) or (m, c, 1)."""
            e, ref = e.double(), ref.double().reshape(e.shape[0], e.shape[1], 1)
            est = e + ref
            a = acc.setdefault(k, dict(n=0, ee=0.0, rr=0.0, r=0.0, s=0.0, ss=0.0, sr=0.0,
                                       lo=math.inf, hi=-math.inf))
            a['n'] += ref.numel()
            a['ee'] = a['ee'] + e.square().sum((0, 1))
            a['rr'] += float(ref.square().sum())
            a['r'] += float(ref.sum())
            a['s'] = a['s'] + est.sum((0, 1))
            a['ss'] = a['ss'] + est.square().sum((0, 1))
            a['sr'] = a['sr'] + (est * ref).sum((0, 1))
            a['lo'], a['hi'] = min(a['lo'], float(ref.min())), max(a['hi'], float(ref.max()))

        idx = self.grid_index

        def sample(f):
            """A truth field (..., N, N, N) at the evaluation grid: (m, ...)."""
            f = f.reshape(*f.shape[:-3], -1)
            return (f if idx is None else f[..., idx]).movedim(-1, 0)

        for te, (u, w, p, _) in sorted(self.truth['eval'].items()):
            t = torch.full((self.grid.shape[0],), te, dtype=torch.float64, device=self.dev)
            v = sp.at('v', self.grid, t, c)
            ue = v[:, U]
            if F == 7:
                we = v[:, W]
                pe = v[:, PB] - 0.5 * ue.square().sum(1)
            else:
                we = ns.curl({o: sp.at(o, self.grid, t, c) for o in 'xyz'}, 0)
                pe = v[:, 3] if F == 4 else None
            self.compare(add, ue, sample(u), we, sample(w), pe, sample(p))
        out, nrmse, corr = {}, {}, {}
        for k, a in acc.items():
            if a['rr'] == 0.0:
                continue
            m = a['n']
            out[k] = (a['ee'] / a['rr']).sqrt().tolist()
            nrmse[k] = ((a['ee'] / m).sqrt() / (a['hi'] - a['lo'])).tolist()
            cov = a['sr'] / m - (a['s'] / m) * (a['r'] / m)
            var = (a['ss'] / m - (a['s'] / m) ** 2) * (a['rr'] / m - (a['r'] / m) ** 2)
            corr[k] = (cov / var.sqrt()).tolist()
        return dict(out, nrmse=nrmse, corr=corr)

    def compare(self, add, ue, ur, we, wr, pe, pr):
        """One evaluation time's terms of errors(): the estimates ue, we (m, 3, S)
        and pe (m, S) or None against the truth ur, wr (m, 3) and pr (m,) at
        the evaluation grid; add(key, est - ref, ref)."""
        ins, n = self.inside, self.n_grid.to(ue.dtype)[..., None]
        ur, wr = ur[..., None], wr[..., None]
        du, ri = (ue - ur)[ins], ur[ins]
        rad, rref = (du * n).sum(1, keepdim=True), (ri * n).sum(1, keepdim=True)
        add('u', du, ri)
        add('radial', rad, rref)
        add('transverse', du - rad * n, ri - rref * n)
        add('omega', (we - wr)[ins], wr[ins])
        add('u_box', ue - ur, ur)
        if pe is not None:
            pe, pr = pe[ins][:, None], pr[ins][:, None]                     # (m, 1, S), (m, 1)
            add('p', (pe - pe.mean(0)) - (pr - pr.mean())[..., None], pr - pr.mean())


# ---------------------------------------------------------------------------
# Rows.
# ---------------------------------------------------------------------------

def radial_data(F, aux):
    """(u . n - y) / sigma at the readings, per channel (weight 0 for a lost
    reading): (m, 1, S)."""
    ur = (F['v'][:, U] * aux['n'][:, :, None]).sum(1, keepdim=True)
    return (ur - aux['y'][:, None]) * aux['w'][:, None]


def second_order(nu, lam):
    """The classical rows on (u, p): momentum in convective form with the
    viscous Laplacian, and mass, (m, 4, S) at quadrature points, times
    sqrt(lam) and the square root of the quadrature weight. Operators:
    SECOND_ORDER_OPS."""
    def fn(F, aux):
        u = F['v'][:, U]
        advection = sum(u[:, i:i + 1] * F[o][:, U] for i, o in enumerate('xyz'))
        grad_p = torch.stack([F['x'][:, 3], F['y'][:, 3], F['z'][:, 3]], 1)
        laplacian = F['xx'][:, U] + F['yy'][:, U] + F['zz'][:, U]
        momentum = F['t'][:, U] + advection + grad_p - nu * laplacian
        r = torch.cat([momentum, ns.div(F, 0)[:, None]], 1)
        return r * (math.sqrt(lam) * aux['sw'])[:, None, None]
    return fn


# ---------------------------------------------------------------------------
# The experiment.
# ---------------------------------------------------------------------------

def run(case, levels, F, S, rows, log, name, **gn):
    """One coarse-to-fine solve (navier_stokes.solve, gn its options): its
    errors, data misfit and cost."""
    log(name)
    ns.sync(case.dev)
    tic = time.perf_counter()
    lv = ns.solve(case, levels, F, S, rows, log, **gn)
    seconds = time.perf_counter() - tic
    sp, prob, c = lv[-1]['sp'], lv[-1]['prob'], lv[-1]['c']
    out = dict(case.errors(sp, c), chi2=case.chi2(prob.blocks[0], c), seconds=seconds,
               cg=[sum(h['cg'] for h in L['history'][1:]) for L in lv],
               steps=[len(L['history']) - 1 for L in lv])
    return out, lv


ERROR_KEYS = ('u', 'radial', 'transverse', 'omega', 'p', 'u_box', 'u_seen', 'u_unseen')


def show(log, res, channels):
    for j, ch in enumerate(channels):
        log(f'   {ch:22s} ' + ', '.join(f'{k} {res[k][j]:.3f}' for k in ERROR_KEYS if k in res)
            + f'; chi2/n {res["chi2"][j]:.2f}')
        if 'corr' in res:
            keys = [k for k in ('u', 'radial', 'transverse', 'omega', 'p') if k in res['corr']]
            log(f'   {"":22s} r ' + ', '.join(f'{k} {res["corr"][k][j]:.4f}' for k in keys)
                + '; nRMSE ' + ', '.join(f'{k} {100 * res["nrmse"][k][j]:.2f} %' for k in keys))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--dtype', choices=('float32', 'float64'), default='float32')
    ap.add_argument('--out', default='doppler')
    ap.add_argument('--n', type=int, default=32, help='cells per side (even)')
    ap.add_argument('--nt', type=int, default=6, help='cells in time (even)')
    ap.add_argument('--beams', type=int, default=48, help='beams per steering angle')
    ap.add_argument('--gates', type=int, default=64, help='range gates per beam')
    ap.add_argument('--lam', type=float, nargs='*', default=[1e4, 1e5, 1e6],
                    help='physics weights')
    ap.add_argument('--beta', type=float, nargs='*', default=[1.0, 3.0, 10.0],
                    help='first order: weights of the omega - curl u rows (none: skip)')
    ap.add_argument('--second-order', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--continuity', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--alpha2', type=float, nargs='+', default=[10.0, 100.0, 1000.0],
                    help='smoothing weights swept by the continuity fit')
    ap.add_argument('--sigma', type=float, default=0.02, help='velocity noise')
    add_scenarios(ap)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--frame-dt', type=float, default=0.05, help='time between frames')
    ap.add_argument('--scan', choices=('instant', 'rolling'), default='instant',
                    help='a frame read at once, or by a rolling shutter (azimuth fast, '
                         'elevation slow) filling the frame interval')
    ap.add_argument('--mla', type=int, nargs=2, default=[1, 1], metavar=('ELEV', 'AZIM'),
                    help='rolling: beams read together per transmit')
    ap.add_argument('--timing', choices=('true', 'nominal', 'frame'), default='true',
                    help='rolling: the times the fit is told (nominal: no MLA; frame: '
                         "the frame's mid-time)")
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
    os.makedirs(args.out, exist_ok=True)
    log = lambda m: print(m, flush=True)  # noqa: E731
    levels = [(args.n // 2, args.nt // 2), (args.n, args.nt)]
    gn = dict(cg_max=args.cg_max, forcing=args.forcing, rtol=args.rtol, steps=args.steps)

    case = Doppler(dev, dtype, args.sigma, args.seed, beams=args.beams, gates=args.gates,
                   frame_dt=args.frame_dt, scan=args.scan, mla=tuple(args.mla),
                   timing=args.timing, scenarios=args.scenarios, log=log)
    if args.thin:
        case.fine = args.n ** 3 * args.nt
    sz = case.sizes
    log(f'truth: {case.truth["seconds"]:.0f} s; sector {sz["sector_fraction"]:.0%} of the box, '
        f'radial rms {sz["radial_rms"]:.3f}, patches {sz["patches"]:.1%}, lost '
        + ', '.join(f'{v:.1%}' for v in sz['lost']))
    report = dict(args=vars(args), sizes=sz, scenarios=list(case.scenarios), runs={})

    def save(name, lv):
        """The fit's coefficients on the finest level, next to the report."""
        torch.save(lv[-1]['c'].cpu(), os.path.join(
            args.out, name.replace(', ', '_').replace(' ', '-') + '.pt'))
    S = len(case.scenarios)

    sp = ns.Splines(*levels[-1], case.T, dev, dtype)
    floor = case.errors(sp, ns.best_fit(case, sp))
    report['best_fit'] = floor
    log(f'best fit (sector): u {floor["u"][0]:.4f} (radial {floor["radial"][0]:.4f}, '
        f'transverse {floor["transverse"][0]:.4f}), omega {floor["omega"][0]:.4f}, '
        f'p {floor["p"][0]:.4f}')

    for lam in args.lam:
        for beta in args.beta:
            name = f'first order, beta {beta:g}, lam {lam:g}'
            res, lv = run(case, levels, 7, S, lambda sp: ns.quadrature(
                sp, 'vxyzt', ns.navier_stokes(case.nu, lam, vorticity=beta)), log, name, **gn)
            report['runs'][name] = dict(res, formulation='first order', beta=beta, lam=lam)
            save(name, lv)
            show(log, res, case.scenarios)
        if args.second_order:
            name = f'second order, lam {lam:g}'
            res, lv = run(case, levels, 4, S, lambda sp: ns.quadrature(
                sp, SECOND_ORDER_OPS, second_order(case.nu, lam)), log, name, **gn)
            report['runs'][name] = dict(res, formulation='second order', lam=lam)
            save(name, lv)
            show(log, res, case.scenarios)
            if 'derivative_check' not in report:
                report['derivative_check'] = chk = ns.derivative_check(lv[0])
                log('second order, J^T r against autograd: reverse mode {reverse:.1e}, '
                    'forward mode {forward:.1e} (relative)'.format(**chk))
        with open(os.path.join(args.out, 'report.json'), 'w') as fh:
            json.dump(report, fh, indent=1)

    if args.continuity:
        A = len(args.alpha2)
        alpha = torch.tensor(args.alpha2, dtype=dtype, device=dev).sqrt().repeat_interleave(S)
        res, lv = run(case, levels, 3, A * S, lambda sp: ns.quadrature(
            sp, 'xyzt', ns.smoothness(alpha, 10.0 * alpha)), log,
            'continuity (velocity only)', **dict(gn, rtol=max(gn['rtol'], 1e-2)))
        best = {}
        for j in range(S):                      # the best smoothing weight per scenario
            k = min(range(A), key=lambda a: res['transverse'][a * S + j]) * S + j
            for key, v in res.items():
                if isinstance(v, list) and len(v) == A * S:
                    best.setdefault(key, []).append(v[k])
                elif isinstance(v, dict):                                    # nrmse, corr
                    for q, vq in v.items():
                        best.setdefault(key, {}).setdefault(q, []).append(vq[k])
            best.setdefault('alpha2', []).append(args.alpha2[k // S])
        report['runs']['continuity'] = dict(best, formulation='continuity', sweep=res)
        save('continuity', lv)
        show(log, best, case.scenarios)

    with open(os.path.join(args.out, 'report.json'), 'w') as fh:
        json.dump(report, fh, indent=1)


if __name__ == '__main__':
    main()
