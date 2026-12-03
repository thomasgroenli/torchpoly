"""Mock data assimilation: an advection-diffusion field from a few sensors.

The state u(x, t) obeys

    u_t + a u_x = nu u_xx,    x in [0, 2 pi) periodic,  t in [0, T],

and is observed only by S fixed sensors, every dt_obs, with noise sigma.
One sensor drops out for a while: its readings are missing, and their
positions are NaN, which masks them in every operator call. The whole
space-time field is reconstructed as cubic B-splines, periodic in x and open
uniform in t, by least squares over explicit rows:

    data      (u(x_i, t_i) - y_i) / sigma                       one per reading
    physics   lam sqrt(w_q) (u_t + a u_x - nu u_xx)(q)          4 x 4 Gauss points per cell

The baseline replaces the physics rows by generic smoothness rows,
mu sqrt(w_q) u_xx(q) and mu sqrt(w_q) u_tt(q). Both problems are linear in
the coefficients and solved by Jacobi-preconditioned CG on the normal
equations. Every product is torchpoly forward / adjoint calls; derivatives
are the B-spline pieces differentiated, and the Jacobi diagonal is exact
(spacetime.py).

Several scenarios (different truths, the same sensors) are solved at once,
as the channels of one solve.

    python examples/advection_diffusion.py --device cuda:0 --out assimilation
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


def truth(x, t, amp, phase, a, nu):
    """u(x, t) for every scenario: (n, C). amp, phase: (K, C)."""
    k = torch.arange(1, amp.shape[0] + 1, dtype=x.dtype, device=x.device)[:, None, None]
    arg = k * (x[None, :, None] - a * t[None, :, None]) + phase[:, None, :]
    return (amp[:, None, :] * torch.exp(-nu * k ** 2 * t[None, :, None]) * torch.sin(arg)).sum(0)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--dtype', choices=('float32', 'float64'), default='float64')
    ap.add_argument('--out', default='assimilation')
    ap.add_argument('--scenarios', type=int, default=4)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    dev, dtype = torch.device(args.device), getattr(torch, args.dtype)
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)
    tt = lambda v: torch.tensor(v, dtype=dtype, device=dev)  # noqa: E731

    # --- The problem -------------------------------------------------------
    L, T, a_true, nu = 2 * math.pi, 4.0, 1.0, 0.02
    K, C = 6, args.scenarios
    amp = tt(rng.standard_normal((K, C)) / np.arange(1, K + 1)[:, None])
    phase = tt(rng.uniform(0, 2 * math.pi, (K, C)))
    S, dt_obs, sigma = 6, 0.05, 0.05
    sensors = np.sort((np.arange(S) + rng.uniform(-0.3, 0.3, S)) * L / S) % L
    t_obs = np.arange(0, T + 1e-9, dt_obs)
    xs, ts = np.meshgrid(sensors, t_obs, indexing='ij')
    xs, ts = xs.ravel().copy(), ts.ravel().copy()
    outage = (np.repeat(np.arange(S), len(t_obs)) == 2) & (ts >= 1.5) & (ts <= 2.5)
    y = truth(tt(xs), tt(ts), amp, phase, a_true, nu)
    y = y + sigma * torch.randn(y.shape, generator=torch.Generator(dev).manual_seed(args.seed),
                                dtype=dtype, device=dev)
    xs[outage] = np.nan                                        # missing: masked rows
    y[torch.from_numpy(outage).to(dev)] = float('nan')
    valid = ~torch.from_numpy(outage).to(dev)

    # --- The model ---------------------------------------------------------
    nx, nt = 64, 64
    hx, ht = L / nx, T / nt
    ext = [nx, nt + 3]                     # periodic x; open uniform cubic in t
    kv = knot_vectors(nx, nt, L, T)
    B = CUBIC
    Bx1, Bx2, Bt1, Bt2 = (derivative(B, 1, hx), derivative(B, 2, hx),
                          derivative(B, 1, ht), derivative(B, 2, ht))
    value = Term(B, B, kv, dev, dtype)
    d_iv, d_fr = torchpoly.encode(kv, torch.stack([tt(xs), tt(ts)], 1))
    q_iv, q_fr, q_w = gauss_points(nx, nt, hx, ht, dev, dtype)
    data = Rows(d_iv, d_fr, torch.full((len(xs),), 1 / sigma, dtype=dtype, device=dev),
                [value])

    def physics_rows(lam, a):
        # u_t + a u_x - nu u_xx = (B x B_t') + ((a B_x' - nu B_x'') x B): two terms.
        g = np.zeros_like(B)
        g[:, :3] += a * Bx1
        g[:, :2] -= nu * Bx2
        return Rows(q_iv, q_fr, lam * q_w.sqrt(),
                    [Term(B, Bt1, kv, dev, dtype), Term(g, B, kv, dev, dtype)])

    def smooth_rows(mu):
        return [Rows(q_iv, q_fr, mu * q_w.sqrt(), [Term(Bx2, B, kv, dev, dtype)]),
                Rows(q_iv, q_fr, mu * q_w.sqrt(), [Term(B, Bt2, kv, dev, dtype)])]

    # Dense grid for the error against the truth.
    gx = torch.linspace(0, L, 257, dtype=dtype, device=dev)[:-1]
    gt = torch.linspace(0, T, 101, dtype=dtype, device=dev)
    GX, GT = torch.meshgrid(gx, gt, indexing='ij')
    g_iv, g_fr = torchpoly.encode(kv, torch.stack([GX.ravel(), GT.ravel()], 1))
    u_true = truth(GX.ravel(), GT.ravel(), amp, phase, a_true, nu)

    def solve(prior: list[Rows], tol=1e-9, maxit=20000):
        rows = [data] + prior
        diag = torch.zeros(*ext, 1, dtype=dtype, device=dev)
        for r in rows:
            r.diag(diag)
        eps = 1e-12 * float(diag.max())    # keeps the normal matrix definite
        diag += eps
        normal = normal_operator(rows, eps)

        b = torch.zeros(*ext, C, dtype=dtype, device=dev)
        data.apply_t(y / sigma, b)            # D^T W (W y); NaN rows are masked
        normal(b)                             # first calls compile; not timed
        if dev.type == 'cuda':
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        c, its = pcg(normal, b, 1 / diag, tol, maxit)
        if dev.type == 'cuda':
            torch.cuda.synchronize(dev)
        seconds = time.perf_counter() - t0
        u = torchpoly.forward(value.bases, g_iv, g_fr, c)
        err = (u - u_true).reshape(len(gx), len(gt), C)
        ref = u_true.reshape(len(gx), len(gt), C)
        fit = (torchpoly.forward(value.bases, d_iv, d_fr, c) - y) / sigma
        return dict(
            c=c, u=u.reshape(len(gx), len(gt), C), its=its, seconds=seconds,
            field=float((err.norm(dim=(0, 1)) / ref.norm(dim=(0, 1))).mean()),
            initial=float((err[:, 0].norm(dim=0) / ref[:, 0].norm(dim=0)).mean()),
            chi2=float((fit[valid] ** 2).mean()), normal=normal, b=b, eps=eps)

    sizes = dict(unknowns_per_scenario=nx * (nt + 3), scenarios=C,
                 readings=int(valid.sum()), masked_readings=int((~valid).sum()),
                 physics_rows=int(q_w.numel()))
    print(f'{sizes}, {args.dtype} on {dev}')

    # --- Baseline: data + smoothness; physics: data + PDE --------------------
    report = dict(sizes=sizes, baseline=[], physics=[])
    best_base = None
    for mu in (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0):
        r = solve(smooth_rows(mu))
        row = dict(mu=mu, iterations=r['its'], ms_per_iteration=1e3 * r['seconds'] / r['its'],
                   field=r['field'], initial=r['initial'], chi2=r['chi2'])
        report['baseline'].append(row)
        print('baseline', row)
        if best_base is None or r['field'] < best_base[1]['field']:
            best_base = (mu, r)
    best_phys = None
    for lam in (1.0, 10.0, 100.0, 1e3, 1e4):
        r = solve([physics_rows(lam, a_true)])
        row = dict(lam=lam, iterations=r['its'], ms_per_iteration=1e3 * r['seconds'] / r['its'],
                   field=r['field'], initial=r['initial'], chi2=r['chi2'])
        report['physics'].append(row)
        print('physics ', row)
        if best_phys is None or r['field'] < best_phys[1]['field']:
            best_phys = (lam, r)
    lam = best_phys[0]

    # The gradient by autograd (forward's backward is the adjoint) against the
    # normal equations' residual at the solution.
    phys = physics_rows(lam, a_true)
    c = best_phys[1]['c'].clone().requires_grad_(True)
    r_d = (torchpoly.forward(value.bases, d_iv, d_fr, c) - y) / sigma
    r_d = torch.where(valid[:, None], r_d, torch.zeros((), dtype=dtype, device=dev))
    r_p = sum(torchpoly.forward(t.bases, q_iv, q_fr, c) for t in phys.terms) * phys.w[:, None]
    loss = 0.5 * (r_d.square().sum() + r_p.square().sum()
                  + best_phys[1]['eps'] * c.square().sum())
    loss.backward()
    with torch.no_grad():
        want = best_phys[1]['normal'](best_phys[1]['c']) - best_phys[1]['b']
        report['autograd_check'] = float((c.grad - want).norm() / best_phys[1]['b'].norm())
    print('autograd gradient vs normal-equation residual (relative):', report['autograd_check'])

    # The advection speed from the data: refit for each a, compare the misfit.
    report['speed_scan'] = []
    for a in (0.7, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.3):
        r = solve([physics_rows(lam, a)])
        report['speed_scan'].append(dict(a=a, chi2=r['chi2'], field=r['field']))
        print(f'a = {a:.2f}: chi2/n {r["chi2"]:.3f}, field error {r["field"]:.4f}')

    with open(os.path.join(args.out, 'report.json'), 'w') as f:
        json.dump(report, f, indent=1)
    plot(args.out, gx, gt, u_true.reshape(len(gx), len(gt), C), best_base, best_phys,
         sensors, t_obs, report, L, T)


def plot(out, gx, gt, u_true, base, phys, sensors, t_obs, report, L, T):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    gx, gt = gx.cpu().numpy(), gt.cpu().numpy()
    ut, ub, up = (v[..., 0].cpu().numpy() for v in (u_true, base[1]['u'], phys[1]['u']))
    vmax = np.abs(ut).max()
    fig, axs = plt.subplots(2, 4, figsize=(18, 8.5), constrained_layout=True)
    ext = [0, L, 0, T]

    def field(ax, v, title, cmap='RdBu_r', lim=vmax, lo=None):
        im = ax.imshow(v.T, origin='lower', extent=ext, aspect='auto', cmap=cmap,
                       vmin=-lim if lo is None else lo, vmax=lim)
        for s in sensors:
            ax.axvline(s, color='k', lw=0.8, ls='--', alpha=0.6)
        ax.plot([sensors[2]] * 2, [1.5, 2.5], color='orange', lw=4, alpha=0.9)
        ax.set(title=title, xlabel='x', ylabel='t')
        return im

    field(axs[0, 0], ut, 'truth u(x, t) (sensors dashed, outage orange)')
    field(axs[0, 1], ub, f'data + smoothness (mu = {base[0]:g})')
    im = field(axs[0, 2], up, f'data + physics (lam = {phys[0]:g})')
    fig.colorbar(im, ax=axs[0, :3], shrink=0.8)
    for ax, v, (name, r) in ((axs[1, 1], ub, ('smoothness', base[1])),
                             (axs[1, 2], up, ('physics', phys[1]))):
        e = np.abs(v - ut)
        im = field(ax, e, f'|error| {name}: {r["field"]:.1%} rms (own scale)', cmap='magma',
                   lim=e.max(), lo=0)
        fig.colorbar(im, ax=ax, shrink=0.8)

    ax = axs[1, 0]
    ax.plot(gx, ut[:, 0], 'k', lw=2, label='truth')
    ax.plot(gx, ub[:, 0], label='smoothness')
    ax.plot(gx, up[:, 0], '--', label='physics')
    for s in sensors:
        ax.axvline(s, color='k', lw=0.8, ls=':', alpha=0.5)
    ax.set(title='initial state u(x, 0)', xlabel='x')
    ax.legend()

    ax = axs[0, 3]
    for key, name, weight in (('baseline', 'smoothness (mu)', 'mu'),
                              ('physics', 'physics (lam)', 'lam')):
        rows = report[key]
        ax.loglog([r[weight] for r in rows], [r['field'] for r in rows], 'o-', label=name)
    ax.set(title='field error vs prior weight (all scenarios)', xlabel='weight',
           ylabel='relative rms error')
    ax.legend()

    ax = axs[1, 3]
    scan = report['speed_scan']
    ax.plot([r['a'] for r in scan], [r['chi2'] for r in scan], 'o-')
    ax.axvline(1.0, color='k', ls=':', label='true a')
    ax.axhline(1.0, color='gray', ls='--', lw=0.8, label='chi2/n = 1 (noise level)')
    ax.set(title='data misfit vs assumed advection speed', xlabel='a', ylabel='chi2 / n')
    ax.legend()
    fig.savefig(os.path.join(out, 'assimilation.png'), dpi=110)
    print('wrote', os.path.join(out, 'assimilation.png'))


if __name__ == '__main__':
    main()
