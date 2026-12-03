"""Steady-state cost of the forward and the adjoint.

Per configuration: n samples uniform over a grid of `extent` cells per dim
(EXTENT, or --spc samples per cell), a random basis of the given order with
degree order - 1 on every interval, samples in cell order (--order random
for unsorted). Times are per call: on CUDA from events around a loop of
calls (min / median over repeats, after a warm-up that ramps the clocks),
on the CPU from the wall clock. Each configuration is first checked on 256
rows against torchpoly.reference.

    python bench/bench.py --device cuda:0 --ndim 1 2 3 4 --channels 1 4 16
    python bench/bench.py --device cuda:0 --spc 1 16 --samples random
    python bench/bench.py --device cpu --n 200000
"""

from __future__ import annotations

import argparse
import statistics
import time

import numpy as np
import torch

import torchpoly
from torchpoly import reference as ref

EXTENT = {1: 1000, 2: 64, 3: 16, 4: 8, 5: 6, 6: 4}


def problem(ndim, n, channels, order, extent, samples, device, dtype, seed=0):
    rng = np.random.default_rng(seed)
    knots = torchpoly.KnotVector(np.arange(extent + 1.0))       # unit cells, periodic
    coefs = [torchpoly.Basis(torch.tensor(rng.standard_normal((extent, order, order)),
                                          dtype=dtype, device=device), knots)
             for _ in range(ndim)]
    x = rng.uniform(0, extent, (n, ndim))
    if samples == 'sorted':
        x = x[np.lexsort(np.floor(x).T[::-1])]
    interval, frac = torchpoly.encode(coefs, torch.tensor(x, device=device))
    frac = frac.to(dtype)
    primal = torch.tensor(rng.standard_normal((extent,) * ndim + (channels,)), dtype=dtype,
                          device=device)
    dual = torch.tensor(rng.standard_normal((n, channels)), dtype=dtype, device=device)
    return coefs, interval, frac, primal, dual


def gate(coefs, interval, frac, primal):
    rows = torch.arange(0, interval.shape[0], max(1, interval.shape[0] // 256))
    got = torchpoly.forward(coefs, interval[rows], frac[rows], primal)
    want = ref.forward(coefs, interval[rows], frac[rows], primal)
    scale = ref.forward(coefs, interval[rows], frac[rows], primal, absolute=True)
    e = float((np.abs(got.double().cpu().numpy() - want) / (scale + 1e-30)).max())
    if e > 1e-5:
        raise AssertionError(f'forward differs from the oracle: {e:.2e}')


def timed(fn, device, calls, repeat, window=0.1, warm_s=0.3):
    """Per-call times in ms, one per repeat. Each repeat runs at least
    `calls` calls and at least `window` seconds; `warm_s` seconds of calls
    first bring the clocks up after the setup's idle time."""
    sync = torch.cuda.synchronize if device.type == 'cuda' else (lambda: None)
    t = time.perf_counter()
    while time.perf_counter() - t < warm_s:
        fn()
        sync()
    # Calls per repeat to fill the window, from one timed batch.
    t = time.perf_counter()
    for _ in range(calls):
        fn()
    sync()
    per = (time.perf_counter() - t) / calls
    calls = max(calls, int(window / max(per, 1e-9)))
    out = []
    for _ in range(repeat):
        if device.type == 'cuda':
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(calls):
                fn()
            b.record()
            b.synchronize()
            out.append(a.elapsed_time(b) / calls)
        else:
            t = time.perf_counter()
            for _ in range(calls):
                fn()
            out.append((time.perf_counter() - t) * 1e3 / calls)
    return out


def warm(device, seconds):
    if device.type != 'cuda' or seconds <= 0:
        return
    a = torch.randn(4096, 4096, device=device)
    t = time.perf_counter()
    while time.perf_counter() - t < seconds:
        a @ a
    torch.cuda.synchronize(device)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--ndim', type=int, nargs='+', default=[1, 2, 3, 4])
    ap.add_argument('--channels', type=int, nargs='+', default=[4])
    ap.add_argument('--order', type=int, default=4)
    ap.add_argument('--n', type=int, default=1_000_000)
    ap.add_argument('--spc', type=float, nargs='+', default=[0],
                    help='samples per cell (0: the EXTENT grids, 244+ per cell at 1e6)')
    ap.add_argument('--samples', choices=('sorted', 'random'), default='sorted')
    ap.add_argument('--dtype', choices=('float32', 'float64'), default='float32')
    ap.add_argument('--calls', type=int, default=20)
    ap.add_argument('--repeat', type=int, default=7)
    ap.add_argument('--warm', type=float, default=5.0, help='seconds of GPU warm-up')
    ap.add_argument('--option', nargs=2, action='append', default=[], metavar=('NAME', 'VALUE'),
                    help='torchpoly.set_option for the run')
    args = ap.parse_args()
    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    for name, value in args.option:
        torchpoly.set_option(name, int(value))
    if device.type == 'cuda':
        torch.cuda.set_device(device)
        print(f'# {torch.cuda.get_device_name(device)}', end='')
    else:
        print(f'# CPU, {torch.get_num_threads()} threads', end='')
    print(f', n={args.n}, order {args.order}, {args.samples}, {args.dtype}'
          + (f', options {args.option}' if args.option else ''))
    warm(device, args.warm)
    print(f'{"ndim":>4} {"ch":>4} {"extent":>6} {"spc":>7}  {"fwd min":>9} {"fwd med":>9}'
          f'  {"adj min":>9} {"adj med":>9}   (ms per call)')
    for spc in args.spc:
        for ndim in args.ndim:
            extent = EXTENT[ndim] if spc == 0 else max(2, round((args.n / spc) ** (1 / ndim)))
            for ch in args.channels:
                coefs, iv, fr, p, d = problem(ndim, args.n, ch, args.order, extent, args.samples,
                                              device, dtype)
                gate(coefs, iv, fr, p)
                out_d = torch.zeros_like(d)
                out_p = torch.zeros_like(p)
                # Accumulating calls: no clearing pass in the timed loop.
                fwd = lambda: torchpoly.forward_(coefs, iv, fr, p, out_d)  # noqa: E731
                adj = lambda: torchpoly.adjoint_(coefs, iv, fr, d, out_p)  # noqa: E731
                fwd(), adj()
                tf = timed(fwd, device, args.calls, args.repeat)
                ta = timed(adj, device, args.calls, args.repeat)
                print(f'{ndim:>4} {ch:>4} {extent:>6} {args.n / extent ** ndim:>7.1f}  '
                      f'{min(tf):>9.4f} {statistics.median(tf):>9.4f}  '
                      f'{min(ta):>9.4f} {statistics.median(ta):>9.4f}', flush=True)


if __name__ == '__main__':
    main()
