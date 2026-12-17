"""Steady-state frame rate of ultrasound scan conversion with bilinear
interpolation: a sector beamspace image (beams x range samples) resampled
onto a Cartesian pixel grid.

Geometry: `--beams` beams uniform in angle over a `--sector` degree sector
centred on the depth axis, `--samples` range samples uniform in [r0, R]
(R = 1, r0 = --r0 * R; the apex at the origin by default). The image is
`--pixels` pixel centres spanning the sector's bounding box edge to edge.
Pixels outside the sector are masked (a NaN position), and torchpoly writes
zero there. The beamspace image is the primal: `(beams, samples, frames)`, one
tent (linear B-spline) basis per dimension, knots at the beams and at the
range samples. The scan-converted images are the dual: `(pixels_z, pixels_x,
frames)`.

Steady state: the geometry is fixed, so the pixels are encoded once. Each frame
is then one torchpoly.forward call (several frames per call with --frames,
as channels). Data stay on the device. Times use CUDA events around a loop of
calls after a warm-up, as in bench/bench.py. On CUDA each method is also timed
as a CUDA graph replay of one call ("graph"): the same kernel with a cheaper
launch. F.grid_sample (bilinear,
align_corners=True, the same precomputed geometry) is the reference: it is the
usual way to do this in PyTorch. Both are first checked against a float64
bilinear formula.

    python bench/scan_convert.py --device cuda:0
    python bench/scan_convert.py --device cuda:0 --frames 1 8 32
    python bench/scan_convert.py --device cpu
"""

from __future__ import annotations

import argparse
import math
import statistics

import numpy as np
import torch
import torch.nn.functional as F

import torchpoly
from bench import timed, warm

TENT = [[1.0, -1.0], [0.0, 1.0]]    # slot 0: 1 - f at cell I, slot 1: f at cell I + 1


def geometry(beams, samples, pixels, sector_deg, r0):
    """Beam angles, range samples and the pixels' (theta, r), float64. Pixels
    outside the sector are NaN."""
    half = math.radians(sector_deg) / 2
    theta = np.linspace(-half, half, beams)
    r = np.linspace(r0, 1.0, samples)
    nz, nx = pixels
    xmax = math.sin(half)
    zmin = r0 * math.cos(half) if half < math.pi / 2 else -1.0
    x = np.linspace(-xmax, xmax, nx)
    z = np.linspace(zmin, 1.0, nz)
    zz, xx = np.meshgrid(z, x, indexing='ij')
    pt, pr = np.arctan2(xx, zz), np.hypot(xx, zz)
    out = (pt < theta[0]) | (pt > theta[-1]) | (pr < r[0]) | (pr > r[-1])
    pt[out], pr[out] = np.nan, np.nan
    return theta, r, pt, pr


def oracle(beam_img, theta, r, pt, pr):
    """Bilinear interpolation in float64: (nz, nx, frames), zero outside."""
    u = (pt - theta[0]) / (theta[1] - theta[0])
    v = (pr - r[0]) / (r[1] - r[0])
    inside = ~np.isnan(u)
    u, v = np.where(inside, u, 0), np.where(inside, v, 0)
    i = np.clip(np.floor(u).astype(int), 0, len(theta) - 2)
    j = np.clip(np.floor(v).astype(int), 0, len(r) - 2)
    fu, fv = (u - i)[..., None], (v - j)[..., None]
    p = beam_img
    out = ((1 - fu) * (1 - fv) * p[i, j] + fu * (1 - fv) * p[i + 1, j]
           + (1 - fu) * fv * p[i, j + 1] + fu * fv * p[i + 1, j + 1])
    return np.where(inside[..., None], out, 0.0)


def setup(args, frames, device):
    theta, r, pt, pr = geometry(args.beams, args.samples, args.pixels, args.sector, args.r0)
    # Knots at the samples, plus a +inf ghost knot: n intervals for n
    # coefficients (the ghost interval is past the last sample; in-sector
    # pixels reach it only at the last sample, at fraction 0).
    tent = torch.tensor([TENT], dtype=torch.float32, device=device)
    bases = [torchpoly.Basis(tent, torchpoly.KnotVector(theta).right_pad_inf(1)),
             torchpoly.Basis(tent, torchpoly.KnotVector(r).right_pad_inf(1))]
    x = torch.tensor(np.stack([pt, pr], -1), dtype=torch.float64, device=device)
    interval, frac = torchpoly.encode(bases, x)
    frac = frac.float()
    # grid_sample: input (1, frames, beams, samples); grid x indexes the
    # range samples (W), y the beams (H); outside the sector a point far out
    # samples only the zero padding.
    gx = (pr - r[0]) / (r[-1] - r[0]) * 2 - 1
    gy = (pt - theta[0]) / (theta[-1] - theta[0]) * 2 - 1
    grid = np.nan_to_num(np.stack([gx, gy], -1), nan=-4.0)
    grid = torch.tensor(grid[None], dtype=torch.float32, device=device)
    rng = np.random.default_rng(0)
    img = rng.uniform(0, 1, (args.beams, args.samples, frames))       # envelope-like values
    primal = torch.tensor(img, dtype=torch.float32, device=device)
    gs_in = primal.permute(2, 0, 1)[None].contiguous()                 # (1, frames, beams, samples)
    return dict(bases=bases, interval=interval, frac=frac, grid=grid, primal=primal,
                gs_in=gs_in, img=img, theta=theta, r=r, pt=pt, pr=pr)


def check(s):
    want = oracle(s['img'], s['theta'], s['r'], s['pt'], s['pr'])
    got = torchpoly.forward(s['bases'], s['interval'], s['frac'], s['primal'])
    gs = F.grid_sample(s['gs_in'], s['grid'], mode='bilinear', padding_mode='zeros',
                       align_corners=True)[0].permute(1, 2, 0)
    e_tp = float(np.abs(got.double().cpu().numpy() - want).max())
    e_gs = float(np.abs(gs.double().cpu().numpy() - want).max())
    if e_tp > 1e-5 or e_gs > 1e-4:
        raise AssertionError(f'max abs error vs float64 bilinear: torchpoly {e_tp:.2e}, '
                             f'grid_sample {e_gs:.2e}')
    return e_tp, e_gs


def graphed(fn):
    """A CUDA graph of one fn() call; returns its replay."""
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(side)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    return g.replay


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--beams', type=int, default=512)
    ap.add_argument('--samples', type=int, default=512, help='range samples per beam')
    ap.add_argument('--pixels', type=int, nargs=2, default=[512, 512], metavar=('NZ', 'NX'))
    ap.add_argument('--sector', type=float, default=90.0, help='sector angle, degrees')
    ap.add_argument('--r0', type=float, default=0.0, help='first range sample / last')
    ap.add_argument('--frames', type=int, nargs='+', default=[1], help='frames per call')
    ap.add_argument('--calls', type=int, default=50)
    ap.add_argument('--repeat', type=int, default=7)
    ap.add_argument('--warm', type=float, default=5.0, help='seconds of GPU warm-up')
    args = ap.parse_args()
    device = torch.device(args.device)
    if device.type == 'cuda':
        torch.cuda.set_device(device)
        name = torch.cuda.get_device_name(device)
    else:
        name = f'CPU, {torch.get_num_threads()} threads'
    _, _, pt, _ = geometry(args.beams, args.samples, args.pixels, args.sector, args.r0)
    inside = float((~np.isnan(pt)).mean())
    print(f'# {name}; {args.beams} beams x {args.samples} samples over {args.sector:g} deg, '
          f'r0 = {args.r0:g} R -> {args.pixels[0]} x {args.pixels[1]} pixels '
          f'({inside:.1%} in the sector), float32, bilinear')
    warm(device, args.warm)
    print(f'{"frames":>6}  {"method":<25} {"ms/call min":>11} {"med":>8}  {"fps (min)":>10} '
          f'{"fps (med)":>10}  {"max err":>8}')
    for frames in args.frames:
        s = setup(args, frames, device)
        e_tp, e_gs = check(s)
        out = torch.empty(*args.pixels, frames, device=device)
        b, iv, fr, p, g, gin = (s['bases'], s['interval'], s['frac'], s['primal'], s['grid'],
                                s['gs_in'])
        runs = [
            ('torchpoly.forward', lambda: torchpoly.forward(b, iv, fr, p), e_tp),
            ('torchpoly.forward_', lambda: torchpoly.forward_(b, iv, fr, p, out,
                                                               accumulate=False), e_tp),
            ('F.grid_sample', lambda: F.grid_sample(gin, g, mode='bilinear',
                                                    padding_mode='zeros', align_corners=True),
             e_gs),
        ]
        if device.type == 'cuda':
            runs.insert(2, ('torchpoly.forward_ graph', graphed(runs[1][1]), e_tp))
            runs.append(('F.grid_sample graph', graphed(runs[-1][1]), e_gs))
        for label, fn, err in runs:
            fn()
            t = timed(fn, device, args.calls, args.repeat)
            lo, med = min(t), statistics.median(t)
            print(f'{frames:>6}  {label:<25} {lo:>11.4f} {med:>8.4f}  {frames * 1e3 / lo:>10.0f} '
                  f'{frames * 1e3 / med:>10.0f}  {err:>8.1e}', flush=True)


if __name__ == '__main__':
    main()
