"""Mock data assimilation, nonlinear: viscous Burgers by Gauss-Newton.

The state u(x, t) obeys

    u_t + u u_x = nu u_xx,    x in [0, 2 pi) periodic,  t in [0, T].

The truth is exact (Hopf, Cole-Hopf): from a smooth initial state
u_0 = c + v_0, v_0 = sum_k A_k sin(k x + theta_k), u = c - 2 nu phi_xi / phi
at xi = x - c t, where phi solves the heat equation from
phi_0 = exp(-(1/2nu) int v_0) (its Fourier series, evolved exactly). The
initial state steepens into fronts within the window while it travels at
speeds from below 0 to above 1. As in advection_diffusion.py, six sensors
read it every dt_obs with noise sigma, one of them drops out for a while
(masked readings), and the field is cubic B-splines in x (periodic) and t
(open uniform).

The physics rows lam sqrt(w_q) R(u)(q), R(u) = u_t + u u_x - nu u_xx at 4 x 4
Gauss points per cell, are nonlinear in the coefficients. Gauss-Newton
linearizes them at the current u,

    J d = d_t - nu d_xx + u_x d + u d_x,

four torchpoly operators scaled per row and channel by the current state,
solves (D^T W^2 D + J^T J) d = -g by Jacobi-preconditioned CG to an inexact
(Eisenstat-Walker) tolerance, and backtracks along d per scenario until the
objective decreases enough (Armijo). It starts from zero coefficients at
lam = 100 and continues to larger weights, each from the previous solution.

Compared: data + smoothness; data + the linear advection-diffusion model
at the mean flow c and the true nu (the nonlinearity dropped); data +
Burgers. Then the physics weight and the viscosity from the data misfit.

How hard the physics can be enforced is limited by the discretization:
the truth's own best spline fit (field error < 1e-5) still has a PDE
residual, and weighted by lam it grows past the data term (about half the
number of readings) for the steepest scenario once lam reaches 1e3 on
96 x 64 cells or 1e4 on 128 x 96; beyond that the fit is pulled towards the
discretized PDE instead of the truth. Gauss-Newton itself finds objectives
below the truth fit's at every lam. The default 128 x 96 cells take about
8 minutes on an RTX 3090 for the whole run.

    python examples/burgers.py --device cuda:0 --out burgers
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
from spacetime import (CUBIC, Rows, Term, derivative, gauss_points, knot_vectors,
                       normal_operator, pcg)


class Hopf:
    """Exact viscous Burgers solutions, one per channel, from initial states
    u_0 = c + sum_k A_k sin(k x + theta_k) (A, theta: (K, C)), by the
    Cole-Hopf transform: phi_0 = exp(-(1/2nu) int_0^xi v_0) on N points, its
    Fourier coefficients evolved by the heat equation, u = c - 2 nu phi_xi /
    phi at xi = x - c t."""

    def __init__(self, A, theta, nu, c, dev, N=2048):
        L = 2 * math.pi
        xi = np.arange(N) * L / N
        k = np.arange(1, A.shape[0] + 1)[:, None, None]
        expo = (A[:, None, :] * (np.cos(k * xi[None, :, None] + theta[:, None, :])
                                 - np.cos(theta[:, None, :])) / k).sum(0) / (2 * nu)
        phat = np.fft.fft(np.exp(expo - expo.max(0)), axis=0) / N       # phi_0 <= 1
        keep = np.abs(phat).max(1) > 1e-15 * np.abs(phat).max()       # above round-off
        self.wav = torch.tensor(np.fft.fftfreq(N, 1 / N)[keep], dtype=torch.float64, device=dev)
        self.phat = torch.tensor(phat[keep], dtype=torch.complex128, device=dev)
        self.nu, self.c = nu, c

    def __call__(self, x, t, chunk=4096):
        out = []
        for s in range(0, len(x), chunk):
            xs, ts = x[s:s + chunk].double(), t[s:s + chunk].double()
            e = torch.exp(1j * self.wav[None, :] * (xs - self.c * ts)[:, None]
                          - self.nu * self.wav[None, :] ** 2 * ts[:, None])
            phi = (e @ self.phat).real
            phi_xi = ((e * (1j * self.wav[None, :])) @ self.phat).real
            out.append(self.c - 2 * self.nu * phi_xi / phi)
        return torch.cat(out).to(x.dtype)


class Assimilation:
    """The mock problem (truth, sensors, data) and its spline model: rows,
    Gauss-Newton, baselines and diagnostics."""

    def __init__(self, dev, dtype, scenarios=4, seed=0, nx=128, nt=96):
        rng = np.random.default_rng(seed)
        self.dev, self.dtype = dev, dtype
        tt = lambda v: torch.tensor(v, dtype=dtype, device=dev)  # noqa: E731

        # The problem.
        self.L, self.T, self.c_mean, self.nu = 2 * math.pi, 3.0, 0.5, 0.05
        C = self.C = scenarios
        self.A = (np.abs(rng.normal(0, 1, (3, C))) * np.array([0.6, 0.35, 0.2])[:, None]
                  + np.array([0.3, 0.1, 0.0])[:, None])
        self.truth = Hopf(self.A, rng.uniform(0, 2 * math.pi, (3, C)), self.nu, self.c_mean, dev)
        S, dt_obs, self.sigma = 6, 0.05, 0.05
        self.sensors = np.sort((np.arange(S) + rng.uniform(-0.3, 0.3, S)) * self.L / S) % self.L
        t_obs = np.arange(0, self.T + 1e-9, dt_obs)
        xs, ts = np.meshgrid(self.sensors, t_obs, indexing='ij')
        xs, ts = xs.ravel().copy(), ts.ravel().copy()
        outage = (np.repeat(np.arange(S), len(t_obs)) == 2) & (ts >= 1.5) & (ts <= 2.5)
        y = self.truth(tt(xs), tt(ts))
        y = y + self.sigma * torch.randn(y.shape, dtype=dtype, device=dev,
                                         generator=torch.Generator(dev).manual_seed(seed))
        xs[outage] = np.nan                                     # missing: masked rows
        y[torch.from_numpy(outage).to(dev)] = float('nan')
        self.y, self.valid = y, ~torch.from_numpy(outage).to(dev)

        # The model: cubic B-splines, periodic in x, open uniform in t.
        self.nx, self.nt = nx, nt
        hx, ht = self.L / nx, self.T / nt
        self.ext = [nx, nt + 3]
        kv = self.kv = knot_vectors(nx, nt, self.L, self.T)
        B = CUBIC
        self.value = Term(B, B, kv, dev, dtype)
        self.d_x = Term(derivative(B, 1, hx), B, kv, dev, dtype)
        self.d_xx = Term(derivative(B, 2, hx), B, kv, dev, dtype)
        self.d_t = Term(B, derivative(B, 1, ht), kv, dev, dtype)
        self.d_tt = Term(B, derivative(B, 2, ht), kv, dev, dtype)
        self.d_iv, self.d_fr = torchpoly.encode(kv, torch.stack([tt(xs), tt(ts)], 1))
        self.q_iv, self.q_fr, q_w = gauss_points(nx, nt, hx, ht, dev, dtype)
        self.q_sw = q_w.sqrt()
        self.data = Rows(self.d_iv, self.d_fr,
                         torch.full((len(xs),), 1 / self.sigma, dtype=dtype, device=dev),
                         [self.value])

        # A dense grid for errors against the truth.
        self.gx = torch.linspace(0, self.L, 385, dtype=dtype, device=dev)[:-1]
        self.gt = torch.linspace(0, self.T, 121, dtype=dtype, device=dev)
        GX, GT = torch.meshgrid(self.gx, self.gt, indexing='ij')
        self.g_iv, self.g_fr = torchpoly.encode(kv, torch.stack([GX.ravel(), GT.ravel()], 1))
        self.u_true = self.truth(GX.ravel(), GT.ravel()).reshape(len(self.gx), len(self.gt), C)
        mean = self.u_true.mean(dim=(0, 1))
        self.fluct = (self.u_true - mean).square().mean(dim=(0, 1)).sqrt()
        self.sizes = dict(unknowns_per_scenario=nx * (nt + 3), scenarios=C,
                          readings=int(self.valid.sum()), masked_readings=int((~self.valid).sum()),
                          physics_rows=int(q_w.numel()))

    def sync(self):
        if self.dev.type == 'cuda':
            torch.cuda.synchronize(self.dev)

    def zeros(self):
        return torch.zeros(*self.ext, self.C, dtype=self.dtype, device=self.dev)

    def f(self, term, iv, fr, c):
        return torchpoly.forward(term.bases, iv, fr, c)

    def stats(self, c):
        """Errors against the truth (rms over the field and at t = 0, relative
        to the truth's fluctuation) and the data misfit chi2 / n."""
        u = self.f(self.value, self.g_iv, self.g_fr, c).reshape(len(self.gx), len(self.gt), self.C)
        e = u - self.u_true
        fit = (self.f(self.value, self.d_iv, self.d_fr, c) - self.y) / self.sigma
        return u, dict(field=float((e.square().mean(dim=(0, 1)).sqrt() / self.fluct).mean()),
                       initial=float((e[:, 0].square().mean(dim=0).sqrt() / self.fluct).mean()),
                       chi2=float((fit[self.valid] ** 2).mean()))

    def solve_linear(self, rows, b, tol=1e-10):
        diag = torch.zeros(*self.ext, 1, dtype=self.dtype, device=self.dev)
        for r in rows:
            r.diag(diag)
        eps = 1e-12 * float(diag.max())
        return pcg(normal_operator(rows, eps), b, 1 / (diag + eps), tol, 20000)

    def linear_fit(self, prior):
        """Data rows plus linear prior rows."""
        b = self.zeros()
        self.data.apply_t(self.y / self.sigma, b)
        return self.solve_linear([self.data] + prior, b)

    def project_truth(self):
        """The spline space's best fit to the truth (least squares over the
        Gauss points): the discretization's own error."""
        x = (self.q_iv[:, 0] + self.q_fr[:, 0]) * self.L / self.nx
        t = (self.q_iv[:, 1] + self.q_fr[:, 1]) * self.T / self.nt
        rows = Rows(self.q_iv, self.q_fr, self.q_sw, [self.value])
        b = self.zeros()
        rows.apply_t(self.truth(x, t) * self.q_sw[:, None], b)
        return self.solve_linear([rows], b, tol=1e-12)[0]

    # --- Burgers -----------------------------------------------------------
    def residuals(self, c, lam, nu):
        """Data residuals (NaN on masked rows), physics residuals, and the
        state at the Gauss points (u, u_x) for the Jacobian."""
        q = (self.q_iv, self.q_fr)
        rd = (self.f(self.value, self.d_iv, self.d_fr, c) - self.y) / self.sigma
        u, ux = self.f(self.value, *q, c), self.f(self.d_x, *q, c)
        rp = lam * self.q_sw[:, None] * (self.f(self.d_t, *q, c) + u * ux
                                         - nu * self.f(self.d_xx, *q, c))
        return rd, rp, u, ux

    def parts(self, rd, rp):
        """Per scenario: the data term sum r_d^2 and the physics term sum r_p^2."""
        zero = torch.zeros((), dtype=self.dtype, device=self.dev)
        rd = torch.where(self.valid[:, None], rd, zero)
        return rd.square().sum(0), rp.square().sum(0)

    def objective(self, rd, rp):
        d, p = self.parts(rd, rp)
        return 0.5 * (d + p)

    def jacobian(self, lam, nu, u, ux):
        """J d = lam sqrt(w_q) (d_t - nu d_xx + u_x d + u d_x)."""
        return Rows(self.q_iv, self.q_fr, lam * self.q_sw,
                    [self.d_t, self.d_xx, self.value, self.d_x], coefs=[1.0, -nu, ux, u])

    def gradient(self, c, lam, nu):
        rd, rp, u, ux = self.residuals(c, lam, nu)
        g = self.zeros()
        self.data.apply_t(rd, g)                                  # D^T W r_d (masked rows skipped)
        self.jacobian(lam, nu, u, ux).apply_t(rp, g)              # J^T r_p
        return g

    def gauss_newton(self, lam, nu, c0=None, max_steps=25, rtol=1e-9, cg_floor=1e-4):
        """Gauss-Newton with an Armijo line search, per scenario; a scenario
        stops (and is frozen) once a step decreases its objective by less
        than rtol relative, or the line search finds no decrease."""
        c = self.zeros() if c0 is None else c0.clone()
        rd, rp, u, ux = self.residuals(c, lam, nu)
        obj = self.objective(rd, rp)
        active = torch.ones(self.C, dtype=torch.bool, device=self.dev)
        history, g0 = [dict(step=0, objective=obj.tolist())], None
        self.sync()
        t0 = time.perf_counter()
        for step in range(1, max_steps + 1):
            jac = self.jacobian(lam, nu, u, ux)
            g = self.zeros()
            self.data.apply_t(rd, g)
            jac.apply_t(rp, g)
            g = torch.where(active, g, torch.zeros((), dtype=self.dtype, device=self.dev))
            gnorm = g.norm(dim=(0, 1))
            g0 = gnorm if g0 is None else g0
            diag = self.zeros()
            self.data.diag(diag)
            jac.diag(diag)
            eps = 1e-12 * float(diag.max())
            # Inexact Newton: a looser solve far from the solution.
            tol = float((gnorm / g0)[active].max().clamp(cg_floor, 1e-1))
            d, its = pcg(normal_operator([self.data, jac], eps), -g, 1 / (diag + eps), tol, 20000)
            slope = (g * d).sum(dim=(0, 1))
            alpha = torch.ones(self.C, dtype=self.dtype, device=self.dev)
            done = ~active
            c_next = c.clone()
            for _ in range(30):                                   # Armijo, per scenario
                cand = c + alpha * d
                obj_c = self.objective(*self.residuals(cand, lam, nu)[:2])
                ok = (obj_c <= obj + 1e-4 * alpha * slope) & ~done
                c_next[..., ok] = cand[..., ok]
                done |= ok
                if bool(done.all()):
                    break
                alpha = torch.where(done, alpha, alpha / 2)
            stalled = active & ~done                              # no decrease found
            c = c_next
            rd, rp, u, ux = self.residuals(c, lam, nu)
            obj_new = self.objective(rd, rp)
            active &= ~stalled & ((obj - obj_new) > rtol * obj)
            obj = obj_new
            history.append(dict(step=step, objective=obj.tolist(), gradient=gnorm.tolist(),
                                cg=its, alpha=alpha.tolist(), active=active.tolist()))
            if not bool(active.any()):
                break
        self.sync()
        return c, history, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--dtype', choices=('float32', 'float64'), default='float64')
    ap.add_argument('--out', default='burgers')
    ap.add_argument('--scenarios', type=int, default=4)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--nx', type=int, default=128)
    ap.add_argument('--nt', type=int, default=96)
    args = ap.parse_args()
    dev, dtype = torch.device(args.device), getattr(torch, args.dtype)
    os.makedirs(args.out, exist_ok=True)
    P = Assimilation(dev, dtype, args.scenarios, args.seed, args.nx, args.nt)
    print(f'{P.sizes}, {args.dtype} on {dev}')
    report = dict(sizes=P.sizes, nu=P.nu, mean_flow=P.c_mean, sigma=P.sigma,
                  amplitudes=P.A.tolist())
    q = (P.q_iv, P.q_fr)

    # Baselines: smoothness, and the linear model at the mean flow.
    best = {}
    for mu in (0.1, 1.0, 10.0):
        c, its = P.linear_fit([Rows(*q, mu * P.q_sw, [P.d_xx]), Rows(*q, mu * P.q_sw, [P.d_tt])])
        u, st = P.stats(c)
        st.update(mu=mu, cg=its)
        report.setdefault('smoothness', []).append(st)
        print('smoothness', st)
        if 'smooth' not in best or st['field'] < best['smooth'][1]['field']:
            best['smooth'] = (u, st)
    for lam in (1.0, 10.0, 100.0, 1000.0):
        lin = Rows(*q, lam * P.q_sw, [P.d_t, P.d_x, P.d_xx], coefs=[1.0, P.c_mean, -P.nu])
        c, its = P.linear_fit([lin])
        u, st = P.stats(c)
        st.update(lam=lam, cg=its)
        report.setdefault('linear_physics', []).append(st)
        print('linear physics', st)
        if 'linear' not in best or st['field'] < best['linear'][1]['field']:
            best['linear'] = (u, st)

    # The discretization's floor: the truth's own best spline fit, its field
    # error and its objective terms.
    c_truth = P.project_truth()
    _, st = P.stats(c_truth)
    report['truth_fit'] = st
    print('truth fit', st)

    # Burgers by continuation in the physics weight: from zero coefficients
    # at the smallest, each larger weight from the previous solution.
    fits, c = {}, None
    for lam in (100.0, 1000.0, 10000.0):
        c, history, seconds = P.gauss_newton(lam, P.nu, c0=c)
        u, st = P.stats(c)
        dterm, pterm = P.parts(*P.residuals(c, lam, P.nu)[:2])
        tdterm, tpterm = P.parts(*P.residuals(c_truth, lam, P.nu)[:2])
        st.update(lam=lam, gn_steps=len(history) - 1, cg=sum(h['cg'] for h in history[1:]),
                  seconds=seconds, objective=(0.5 * (dterm + pterm)).tolist(),
                  physics_term=pterm.tolist(),
                  truth_fit_objective=(0.5 * (tdterm + tpterm)).tolist(),
                  truth_fit_physics_term=tpterm.tolist())
        report.setdefault('burgers', []).append(dict(st, history=history))
        fits[lam] = (c, u, st, history)
        print('burgers', {k: v for k, v in st.items() if not isinstance(v, list)})
        print('   objective', np.round(st['objective'], 1), 'truth fit',
              np.round(st['truth_fit_objective'], 1), 'truth fit physics term',
              np.round(st['truth_fit_physics_term'], 1))
    # The weight from the data alone: the misfit closest to the noise level.
    lam = min(fits, key=lambda k: abs(fits[k][2]['chi2'] - 1))
    report['lam_by_discrepancy'] = lam
    c_star, u_star, st_star, hist_star = fits[lam]
    print(f'lam by chi2/n ~ 1: {lam:g}')

    # Autograd's gradient of the nonlinear objective (forward's backward is the
    # adjoint) against the Gauss-Newton gradient J^T r, away from the optimum.
    c_check = c_star + 0.05 * torch.randn(c_star.shape, dtype=dtype, device=dev,
                                          generator=torch.Generator(dev).manual_seed(1))
    cg_ = c_check.clone().requires_grad_(True)
    P.objective(*P.residuals(cg_, lam, P.nu)[:2]).sum().backward()
    with torch.no_grad():
        g = P.gradient(c_check, lam, P.nu)
        report['autograd_check'] = float((cg_.grad - g).norm() / g.norm())
    print('autograd gradient vs J^T r (relative):', report['autograd_check'])

    # The viscosity from the data: refit for each nu (warm start), compare misfits.
    for nu in (0.035, 0.045, 0.05, 0.055, 0.065):
        c, history, seconds = P.gauss_newton(lam, nu, c0=c_star)
        _, st = P.stats(c)
        st.update(nu=nu, gn_steps=len(history) - 1)
        report.setdefault('viscosity_scan', []).append(st)
        print(f'nu = {nu:.3f}: chi2/n {st["chi2"]:.3f}, field error {st["field"]:.4f}, '
              f'{st["gn_steps"]} steps')

    with open(os.path.join(args.out, 'report.json'), 'w') as fh:
        json.dump(report, fh, indent=1)
    plot(args.out, P.gx, P.gt, P.u_true, best, (u_star, st_star, hist_star, lam), P.sensors,
         report, P.L, P.T)


def plot(out, gx, gt, u_true, best, burgers, sensors, report, L, T):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    gx, gt = gx.cpu().numpy(), gt.cpu().numpy()
    u_star, st_star, history, lam = burgers
    ut = u_true[..., 0].cpu().numpy()
    us, ul, ub = (v[..., 0].cpu().numpy() for v in (best['smooth'][0], best['linear'][0], u_star))
    lo, hi = ut.min(), ut.max()
    fig, axs = plt.subplots(2, 5, figsize=(24, 9), constrained_layout=True)
    ext = [0, L, 0, T]

    def field(ax, v, title, cmap='viridis', vmin=lo, vmax=hi):
        im = ax.imshow(v.T, origin='lower', extent=ext, aspect='auto', cmap=cmap, vmin=vmin,
                       vmax=vmax)
        for s in sensors:
            ax.axvline(s, color='w', lw=0.8, ls='--', alpha=0.7)
        ax.plot([sensors[2]] * 2, [1.5, 2.5], color='orange', lw=4)
        ax.set(title=title, xlabel='x', ylabel='t')
        return im

    field(axs[0, 0], ut, 'truth: Burgers (sensors dashed, outage orange)')
    field(axs[0, 1], us, f'data + smoothness: {best["smooth"][1]["field"]:.1%}')
    field(axs[0, 2], ul, f'data + linear advection-diffusion: {best["linear"][1]["field"]:.1%}')
    im = field(axs[0, 3], ub, f'data + Burgers (Gauss-Newton): {st_star["field"]:.1%}')
    fig.colorbar(im, ax=axs[0, :4], shrink=0.8, label='u')

    for ax, v, name in ((axs[1, 1], ul, 'linear advection-diffusion'),
                        (axs[1, 2], ub, 'Burgers')):
        e = np.abs(v - ut)
        im = field(ax, e, f'|error| {name} (own scale)', cmap='magma', vmin=0, vmax=e.max())
        fig.colorbar(im, ax=ax, shrink=0.8)

    ax = axs[1, 0]
    for j, (t0, style) in enumerate(((0.0, '-'), (1.5, '--'))):
        k = int(round(t0 / (gt[1] - gt[0])))
        ax.plot(gx, ut[:, k], 'k' + style, lw=2, label=f'truth t={t0:g}')
        ax.plot(gx, ul[:, k], 'C1' + style, label=f'linear t={t0:g}')
        ax.plot(gx, ub[:, k], 'C2' + style, label=f'Burgers t={t0:g}')
    for s in sensors:
        ax.axvline(s, color='k', lw=0.8, ls=':', alpha=0.4)
    ax.set(title='slices u(x, 0) and u(x, 1.5)', xlabel='x')
    ax.legend(fontsize=8)

    ax = axs[0, 4]
    start = 0
    for run in report['burgers']:
        obj = np.array([h['objective'] for h in run['history']])
        steps = start + np.arange(len(obj))
        for c in range(obj.shape[1]):
            ax.semilogy(steps, obj[:, c], 'o-', ms=3, color=f'C{c}',
                        label=f'scenario {c}' if start == 0 else None)
        ax.axvline(start, color='gray', lw=0.6)
        ax.text(start + 0.3, ax.get_ylim()[1] if start else obj.max(), f"lam {run['lam']:g}",
                fontsize=8, va='top')
        start = steps[-1]
    ax.set(title='Gauss-Newton objective (continuation in lam)', xlabel='step (cumulative)')
    ax.legend(fontsize=8)

    ax = axs[1, 3]
    rows = report['burgers']
    ax.loglog([r['lam'] for r in rows], [r['field'] for r in rows], 'o-', label='field error')
    ax.loglog([r['lam'] for r in rows], [r['chi2'] for r in rows], 's--', label='chi2 / n')
    ax.axhline(1, color='gray', lw=0.8)
    ax.set(title='Burgers: physics weight', xlabel='lam')
    ax.legend()

    ax = axs[1, 4]
    scan = report['viscosity_scan']
    ax.plot([r['nu'] for r in scan], [r['chi2'] for r in scan], 'o-')
    ax.axvline(report['nu'], color='k', ls=':', label='true nu')
    ax.axhline(1.0, color='gray', ls='--', lw=0.8, label='chi2/n = 1')
    ax.set(title='data misfit vs assumed viscosity', xlabel='nu', ylabel='chi2 / n')
    ax.legend()
    fig.savefig(os.path.join(out, 'burgers.png'), dpi=100)
    print('wrote', os.path.join(out, 'burgers.png'))


if __name__ == '__main__':
    main()
