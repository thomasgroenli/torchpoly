"""Operator tests against the float64 oracle (torchpoly.reference), on the
CPU and, when available, one CUDA device ($TORCHPOLY_TEST_DEVICE)."""

from __future__ import annotations

import dataclasses
import itertools
import math
import unittest

import numpy as np
import torch
import torch.autograd.forward_ad as fwAD

import torchpoly
from torchpoly import reference as ref
from tests.common import devices, err, options, random_problem, rel_err, tol

DTYPES = (torch.float32, torch.float64)


class Oracle:
    """The oracle's forward and adjoint of one problem, with the magnitude
    scales, computed once."""

    def __init__(self, bases, interval, frac, primal, dual, ext):
        self.args = (bases, interval, frac, primal, dual, ext)
        self.fwd = ref.forward(bases, interval, frac, primal)
        self.fwd_abs = ref.forward(bases, interval, frac, primal, absolute=True)
        self.adj = ref.adjoint(bases, interval, frac, dual)
        self.adj_abs = ref.adjoint(bases, interval, frac, dual, absolute=True)

    def check(self, tc, msg=''):
        """Forward and adjoint, functional and in place (adding onto the
        problem's other operand, and cleared first), each element within tol
        of the sum of its terms' magnitudes."""
        bases, interval, frac, primal, dual, ext = self.args
        t = tol(primal.dtype)
        for name, op, op_, src, onto, want, scale in (
                ('forward', torchpoly.forward, torchpoly.forward_, primal, dual,
                 self.fwd, self.fwd_abs),
                ('adjoint', torchpoly.adjoint, torchpoly.adjoint_, dual, primal,
                 self.adj, self.adj_abs)):
            got = op(bases, interval, frac, src)
            tc.assertEqual(tuple(got.shape), want.shape)
            tc.assertLess(err(got, want, scale), t, f'{name} {msg}')
            before = onto.double().cpu().numpy()
            for accumulate in (True, False):
                out = onto.clone()
                op_(bases, interval, frac, src, out, accumulate=accumulate)
                w, s = (before + want, np.abs(before) + scale) if accumulate else (want, scale)
                tc.assertLess(err(out, w, s), t, f'{name}_ accumulate={accumulate} {msg}')


def check(tc, bases, interval, frac, primal, dual, ext, msg=''):
    Oracle(bases, interval, frac, primal, dual, ext).check(tc, msg)


def tent(device, dtype=torch.float32):
    """Linear B-spline pieces on the periodic knots 0 .. 4: slot 0 is 1 - f
    on cell ix, slot 1 is f on ix + 1 (mod 4)."""
    c = torch.tensor([[[1.0, -1.0], [0.0, 1.0]]], dtype=dtype, device=device)
    return torchpoly.Basis(c, np.arange(5.0))


class Golden(unittest.TestCase):

    def test_tent(self):
        for dev in devices():
            b = tent(dev)
            x = torch.tensor([[0.5], [np.nan], [2.5], [3.5]], dtype=torch.float64, device=dev)
            iv, fr = torchpoly.encode([b], x)
            fr = fr.float()
            p = torch.tensor([[10.0], [20.0], [30.0], [40.0]], device=dev)
            # Functional: the masked row is zero.
            d = torchpoly.forward([b], iv, fr, p)
            self.assertEqual(d[:, 0].tolist(), [15.0, 0.0, 35.0, 25.0])
            # In place, += A p: the masked row adds zero, or is cleared first.
            for accumulate, want in ((True, [115.0, 100.0, 135.0, 125.0]),
                                     (False, [15.0, 0.0, 35.0, 25.0])):
                d = torch.full((4, 1), 100.0, device=dev)
                torchpoly.forward_([b], iv, fr, p, d, accumulate=accumulate)
                self.assertEqual(d[:, 0].tolist(), want, dev)
            # Adjoint of ones: each sample spreads 1 - f and f.
            g = torchpoly.adjoint([b], iv, fr, torch.ones(4, 1, device=dev))
            self.assertEqual(g[:, 0].tolist(), [1.0, 0.5, 0.5, 1.0])

    def test_stride_and_table(self):
        """A stride-2 basis with a textbook table [-1, 0]: slot j of interval
        ix sits on cell (2 ix + table[j]) mod extent."""
        for dev in devices():
            c = torch.tensor([[[1.0], [10.0]]], device=dev)        # constant pieces 1 and 10
            table = torch.tensor([[-1, 0]], dtype=torch.int32, device=dev)
            b = torchpoly.Basis(c, np.arange(6.0), 2, table, extent=5)
            iv = torch.tensor([[0], [1], [3]], dtype=torch.int32, device=dev)
            fr = torch.zeros(3, 1, device=dev)
            p = torch.arange(1.0, 6.0, device=dev)[:, None]          # extent 5: 1 2 3 4 5
            d = torchpoly.forward([b], iv, fr, p)
            # ix 0: cells 4, 0 -> 5 + 10*1; ix 1: cells 1, 2 -> 2 + 30; ix 3: 5, 6 -> 0, 1
            self.assertEqual(d[:, 0].tolist(), [15.0, 32.0, 21.0])


class Randomized(unittest.TestCase):

    def setUp(self):
        self.rng = np.random.default_rng(1234)

    def test_against_reference(self):
        for dev, dtype in itertools.product(devices(), DTYPES):
            for ndim in (1, 2, 3, 4):
                n = 600 if ndim < 4 else 300
                for channels in (1, 3, 4, 5, 8, 13, 16, 17, 33):
                    args = random_problem(self.rng, ndim, n, channels, dtype=dtype, device=dev)
                    check(self, *args, msg=f'{dev} {dtype} ndim {ndim} ch {channels}')

    def test_order_one_dims(self):
        """Order-1 dims anywhere among the dims (they fold at load), and
        all-order-1 bases."""
        for dev, dtype in itertools.product(devices(), DTYPES):
            for orders in ((1, 3), (1, 4, 1, 2), (2, 1, 1, 1, 3, 1), (1, 1, 1), (1,)):
                args = random_problem(self.rng, len(orders), 400, 5, orders=orders, dtype=dtype,
                                      device=dev)
                check(self, *args, msg=f'{dev} {dtype} orders {orders}')

    def test_many_dims(self):
        """Many active dims, and up to 32 dims."""
        for dev in devices():
            for dtype, orders in ((torch.float32, (2,) * 9), (torch.float64, (2,) * 5 + (3,)),
                                  (torch.float32, (2, 2, 2) + (1,) * 29)):
                ext = [3 if o > 1 else 2 for o in orders][:12] + [1] * max(0, len(orders) - 12)
                args = random_problem(self.rng, len(orders), 150, 3, orders=orders,
                                      dtype=dtype, device=dev, span=4.0, mask=0.02, extents=ext)
                check(self, *args, msg=f'{dev} {dtype} {len(orders)} dims')

    def test_forced_variants(self):
        """Every kernel variant the launch rules can pick, forced, against
        the oracle: each option at each of its values with the others at
        their defaults, then a few combinations."""
        cuda = [d for d in devices() if d != 'cpu']
        if not cuda:
            self.skipTest('no CUDA device')
        dev = cuda[0]
        values = dict(channels=(4, 8, 16, 32, 64), tile=(1, 2), adj_tile=(1, 2), dim0_cache=(0, 1),
                      stage=(0, 1), vec=(0,), scatter=(1, 2), min_blocks=(4, 8),
                      residency=(0, 1, 3),
                      block_forward=(32, 128, 256), block_adjoint=(32, 128, 256))
        settings = [{}] + [{k: v} for k, vs in values.items() for v in vs] + [
            dict(channels=16, tile=2, dim0_cache=1, stage=1, adj_tile=2, min_blocks=8),
            dict(channels=4, tile=1, dim0_cache=0, stage=0, vec=0, adj_tile=1, scatter=1),
            dict(channels=8, adj_tile=2, scatter=1, block_adjoint=64),
            dict(residency=1, adj_tile=2, channels=4, block_forward=32, block_adjoint=32),
            dict(residency=2, scatter=1, tile=2, channels=16)]
        for dtype in DTYPES:
            for ndim, channels, span in ((1, 3, 2.0), (2, 8, 6.0), (3, 17, 3.0), (4, 6, 6.0),
                                         (2, 32, 1.5)):
                oracle = Oracle(*random_problem(self.rng, ndim, 500, channels, dtype=dtype,
                                                device=dev, sort=True, span=span))
                for kw in settings:
                    with options(**kw):
                        oracle.check(self, f'{dtype} ndim {ndim} ch {channels} {kw}')

    def test_wide_pass(self):
        """The forward's wide pass: passes of 32 and 64 channels, forced
        with one and two samples per thread, forward and adjoint against the
        oracle (more than 64 channels: a full pass and a partial one); then
        the forward by default on primals larger than the device's L2 cache,
        which triggers it (float64 in 3 dims keeps the default passes)."""
        cuda = [d for d in devices() if d != 'cpu']
        if not cuda:
            self.skipTest('no CUDA device')
        dev = cuda[0]
        for dtype in DTYPES:
            for ndim, channels, span in ((1, 70, 3.0), (2, 40, 6.0), (3, 64, 3.0)):
                oracle = Oracle(*random_problem(self.rng, ndim, 500, channels, dtype=dtype,
                                                device=dev, span=span))
                for ch, tile in itertools.product((32, 64), (1, 2)):
                    with options(channels=ch, tile=tile):
                        oracle.check(self, f'{dtype} ndim {ndim} ch {channels} channels {ch} '
                                           f'tile {tile}')
        l2 = torch.cuda.get_device_properties(dev).L2_cache_size
        for dtype, ndim, channels in ((torch.float32, 1, 70), (torch.float32, 2, 24),
                                      (torch.float32, 3, 20), (torch.float64, 2, 12),
                                      (torch.float64, 3, 24)):
            size = torch.empty((), dtype=dtype).element_size()
            extent = math.ceil((2 * l2 / (channels * size)) ** (1 / ndim))
            bases, iv, fr, p, d, _ = random_problem(
                self.rng, ndim, 2000, channels, dtype=dtype, device=dev, tables=False,
                strides=False, span=float(extent), extents=[extent] * ndim)
            msg = f'{dtype} ndim {ndim} ch {channels} extent {extent}'
            self.assertGreater(p.numel() * size, l2, msg)
            want = ref.forward(bases, iv, fr, p)
            scale = ref.forward(bases, iv, fr, p, absolute=True)
            self.assertLess(err(torchpoly.forward(bases, iv, fr, p), want, scale), tol(dtype),
                            msg)
            out = torch.full_like(d, float('nan'))
            torchpoly.forward_(bases, iv, fr, p, out, accumulate=False)
            self.assertLess(err(out, want, scale), tol(dtype), f'forward_ {msg}')
            out = d.clone()
            torchpoly.forward_(bases, iv, fr, p, out)
            before = d.double().cpu().numpy()
            self.assertLess(err(out, before + want, np.abs(before) + scale), tol(dtype),
                            f'forward_ accumulate {msg}')

    def test_grouped_scatter_classes(self):
        """Sorted samples at densities that give warps of one cell, two
        cells, runs of cells, and mixed cells; the adjoint against the oracle
        with the grouped scatter and with per-lane atomics."""
        cuda = [d for d in devices() if d != 'cpu']
        if not cuda:
            self.skipTest('no CUDA device')
        dev = cuda[0]
        for dtype in DTYPES:
            for ndim, span, n in ((1, 2.0, 4000), (1, 60.0, 3000), (2, 3.0, 3000),
                                  (2, 12.0, 3000), (3, 3.0, 2000), (3, 40.0, 2000)):
                for channels in (1, 4, 6, 8, 16, 21):
                    args = random_problem(self.rng, ndim, n, channels, dtype=dtype, device=dev,
                                          sort=True, span=span, tables=False, strides=False,
                                          extents=[7] * ndim, mask=0.02)
                    want = ref.adjoint(*args[:3], args[4])
                    scale = ref.adjoint(*args[:3], args[4], absolute=True)
                    for scatter, adj_tile in ((0, 1), (0, 2), (1, 1), (1, 2)):
                        with options(scatter=scatter, adj_tile=adj_tile):
                            got = torchpoly.adjoint(*args[:3], args[4])
                            self.assertLess(err(got, want, scale), tol(dtype),
                                            f'{dtype} ndim {ndim} span {span} ch {channels} '
                                            f'scatter {scatter} adj_tile {adj_tile}')

    def test_inplace(self):
        """Both in-place ops add into their output, cleared first with
        accumulate=False (the oracle's check). A masked sample's row of A is
        zero: its row of the dual is kept when the forward accumulates and
        zero when it does not, exactly as the functional forward gives it;
        the adjoint never reads it, so a NaN there does not spread."""
        for dev, dtype in itertools.product(devices(), DTYPES):
            bases, iv, fr, p, d, ext = random_problem(self.rng, 2, 500, 6, dtype=dtype,
                                                      device=dev, mask=0.2)
            masked = torch.isnan(fr).any(1)
            oracle = Oracle(bases, iv, fr, p, d, ext)
            oracle.check(self, f'{dev} {dtype}')
            out = d.clone()
            torchpoly.forward_(bases, iv, fr, p, out)
            self.assertTrue(torch.equal(out[masked], d[masked]))
            torchpoly.forward_(bases, iv, fr, p, out, accumulate=False)
            self.assertFalse(out[masked].any())
            self.assertTrue(torch.equal(out, torchpoly.forward(bases, iv, fr, p)))
            nan_rows = torch.where(masked[:, None], float('nan'), d)
            for accumulate in (True, False):
                out = torch.zeros_like(p)
                torchpoly.adjoint_(bases, iv, fr, nan_rows, out, accumulate=accumulate)
                self.assertLess(err(out, oracle.adj, oracle.adj_abs), tol(dtype))
            self.assertLess(err(torchpoly.adjoint(bases, iv, fr, nan_rows), oracle.adj,
                                oracle.adj_abs), tol(dtype))

    def test_noncontiguous(self):
        for dev in devices():
            bases, iv, fr, p, d, ext = random_problem(self.rng, 2, 300, 4, device=dev,
                                                      extents=[4, 5])
            pt = p.permute(1, 0, 2).contiguous().permute(1, 0, 2)    # same values, other strides
            frt = fr.t().contiguous().t()
            self.assertFalse(pt.is_contiguous())
            want = ref.forward(bases, iv, fr, p)
            self.assertLess(rel_err(torchpoly.forward(bases, iv, frt, pt), want), 2e-5)
            # Non-contiguous outputs: onto zeros, and over 7s cleared first.
            for accumulate, fill in ((True, 0.0), (False, 7.0)):
                out = torch.full((4, 300), fill, device=dev).t()
                torchpoly.forward_(bases, iv, fr, p, out, accumulate=accumulate)
                self.assertLess(rel_err(out, want), 2e-5)
            want_a = ref.adjoint(bases, iv, fr, d)
            for accumulate, fill in ((True, 0.0), (False, 7.0)):
                out = torch.full((4, ext[1], ext[0]), fill, device=dev).permute(2, 1, 0)
                torchpoly.adjoint_(bases, iv, fr, d[:, :4], out, accumulate=accumulate)
                self.assertLess(rel_err(out, want_a[..., :4]), 2e-5)

    def test_exact_wrap(self):
        """Intervals near the int32 limits with strides and tables: cells are
        computed exactly (no int32 overflow of interval * stride)."""
        for dev in devices():
            rng = self.rng
            c = torch.tensor(rng.standard_normal((3, 3, 2)), device=dev, dtype=torch.float64)
            table = torch.tensor([[0, 1, -7], [2, -3, 5]], dtype=torch.int32, device=dev)
            # n: a multiple of the periods 3 and 2 with the extent dividing n * stride.
            bases = [torchpoly.Basis(c, np.arange(67.0), 3, table, extent=11),
                     torchpoly.Basis(c, np.arange(40.0), -2147483647, extent=13)]
            ix = rng.integers(-2 ** 31, 2 ** 31, (400, 2)).astype(np.int32)
            iv = torch.tensor(ix, device=dev)
            fr = torch.tensor(rng.random((400, 2)), device=dev)
            p = torch.tensor(rng.standard_normal((11, 13, 2)), device=dev)
            d = torch.tensor(rng.standard_normal((400, 2)), device=dev)
            check(self, bases, iv, fr, p, d, None, msg=dev)

    def test_empty(self):
        for dev in devices():
            bases, iv, fr, p, d, ext = random_problem(self.rng, 2, 0, 3, device=dev)
            self.assertEqual(tuple(torchpoly.forward(bases, iv, fr, p).shape), (0, 3))
            self.assertTrue(torch.equal(torchpoly.adjoint(bases, iv, fr, d),
                                        torch.zeros(*ext, 3, device=dev)))
            bases, iv, fr, p, d, ext = random_problem(self.rng, 2, 10, 0, device=dev)
            self.assertEqual(tuple(torchpoly.forward(bases, iv, fr, p).shape), (10, 0))
            self.assertEqual(tuple(torchpoly.adjoint(bases, iv, fr, d).shape), (*ext, 0))

    def test_cpu_adjoint_modes(self):
        """The CPU adjoint's three ways (one thread, per-thread grids,
        atomics) against the oracle, with several threads."""
        threads = torch.get_num_threads()
        torch.set_num_threads(4)
        try:
            for dtype in DTYPES:
                args = random_problem(self.rng, 3, 3000, 5, dtype=dtype, sort=True, span=5.0)
                want = ref.adjoint(*args[:3], args[4])
                scale = ref.adjoint(*args[:3], args[4], absolute=True)
                for mode in (1, 2, 3):
                    with options(cpu_adjoint=mode):
                        got = torchpoly.adjoint(*args[:3], args[4])
                        self.assertLess(err(got, want, scale), tol(dtype), f'{dtype} mode {mode}')
        finally:
            torch.set_num_threads(threads)


class Shapes(unittest.TestCase):
    """Any number of sample (covariant) dims, interval and frac (*samples,
    ndim) and the dual (*samples, *channels), and of channel (contravariant)
    dims, the primal (*extents, *channels): the same as the flattened call."""

    SAMPLES, CHANNELS = (3, 4, 5), (2, 3)

    def setUp(self):
        self.rng = np.random.default_rng(21)

    def problem(self, dev, dtype=torch.float64, ndim=2, mask=0.1):
        """A flat problem, (60, ndim) samples and 6 channels, and the same
        one with the samples (3, 4, 5) and the channels (2, 3)."""
        bases, iv, fr, p, d, ext = random_problem(self.rng, ndim, 60, 6, dtype=dtype,
                                                  device=dev, mask=mask)
        S, C = self.SAMPLES, self.CHANNELS
        shaped = (iv.view(*S, ndim), fr.view(*S, ndim), p.view(*ext, *C), d.view(*S, *C))
        return (bases, iv, fr, p, d, ext), shaped

    def test_against_flat(self):
        """The flattened call (the same kernel on the same memory): bitwise
        for the forward, to rounding for the adjoint (on CUDA its atomic
        additions may land in another order); and the oracle on the shaped
        arguments."""
        for dev, dtype in itertools.product(devices(), DTYPES):
            (bases, iv, fr, p, d, ext), (ivs, frs, ps, ds) = self.problem(dev, dtype)
            S, C = self.SAMPLES, self.CHANNELS
            got = torchpoly.forward(bases, ivs, frs, ps)
            self.assertEqual(tuple(got.shape), (*S, *C))
            self.assertTrue(torch.equal(got.reshape(60, 6), torchpoly.forward(bases, iv, fr, p)))
            got = torchpoly.adjoint(bases, ivs, frs, ds)
            self.assertEqual(tuple(got.shape), (*ext, *C))
            self.assertLess(rel_err(got.reshape(*ext, 6),
                                    torchpoly.adjoint(bases, iv, fr, d).cpu().numpy()), tol(dtype))
            for accumulate in (True, False):
                out, flat = ds.clone(), d.clone()
                torchpoly.forward_(bases, ivs, frs, ps, out, accumulate=accumulate)
                torchpoly.forward_(bases, iv, fr, p, flat, accumulate=accumulate)
                self.assertTrue(torch.equal(out.reshape(60, 6), flat))
                out, flat = ps.clone(), p.clone()
                torchpoly.adjoint_(bases, ivs, frs, ds, out, accumulate=accumulate)
                torchpoly.adjoint_(bases, iv, fr, d, flat, accumulate=accumulate)
                self.assertLess(rel_err(out.reshape(*ext, 6), flat.cpu().numpy()), tol(dtype))
            check(self, bases, ivs, frs, ps, ds, ext, msg=f'{dev} {dtype} shaped')

    def test_no_dims(self):
        """No channel dims (a scalar field), one sample (no sample dims), and
        both: a 0-dim value."""
        for dev in devices():
            (bases, iv, fr, p, d, ext), _ = self.problem(dev, mask=0)
            want = torchpoly.forward(bases, iv, fr, p)
            got = torchpoly.forward(bases, iv, fr, p[..., 0])
            self.assertEqual(tuple(got.shape), (60,))
            self.assertTrue(torch.equal(got, want[:, 0]))
            got = torchpoly.forward(bases, iv[7], fr[7], p)
            self.assertEqual(tuple(got.shape), (6,))
            self.assertTrue(torch.equal(got, want[7]))
            got = torchpoly.forward(bases, iv[7], fr[7], p[..., 0])
            self.assertEqual(got.shape, ())
            self.assertTrue(torch.equal(got, want[7, 0]))
            want = torchpoly.adjoint(bases, iv[7:8], fr[7:8], d[7:8])
            got = torchpoly.adjoint(bases, iv[7], fr[7], d[7])
            self.assertLess(rel_err(got, want.cpu().numpy()), 1e-14)
            got = torchpoly.adjoint(bases, iv, fr, d[:, 0])
            self.assertEqual(tuple(got.shape), tuple(ext))
            self.assertLess(rel_err(got, torchpoly.adjoint(bases, iv, fr, d)[..., 0]
                                    .cpu().numpy()), 1e-14)
            out = torch.zeros(ext, dtype=d.dtype, device=dev)
            torchpoly.adjoint_(bases, iv, fr, d[:, 0], out)
            self.assertLess(rel_err(out, got.cpu().numpy()), 1e-14)

    def test_noncontiguous_outputs(self):
        """In-place writes into non-contiguous multi-dim outputs: permuted
        channels, and a slice of the channels, accumulating onto what they
        hold, against the functional operators."""
        for dev in devices():
            (bases, iv, fr, p, d, ext), (ivs, frs, ps, ds) = self.problem(dev)
            S, C = self.SAMPLES, self.CHANNELS
            fwd, adj = torchpoly.forward(bases, ivs, frs, ps), torchpoly.adjoint(bases, ivs, frs, ds)
            out = torch.randn(*S, *C[::-1], dtype=d.dtype, device=dev).transpose(-1, -2)
            self.assertFalse(out.is_contiguous())
            before = out.clone()
            torchpoly.forward_(bases, ivs, frs, ps, out)
            self.assertLess(rel_err(out, (before + fwd).cpu().numpy()), 1e-14)
            out = torch.randn(*ext, *C[::-1], dtype=d.dtype, device=dev).transpose(-1, -2)
            before = out.clone()
            torchpoly.adjoint_(bases, ivs, frs, ds, out)
            self.assertLess(rel_err(out, (before + adj).cpu().numpy()), 1e-14)
            out = torch.zeros(*ext, *C, dtype=d.dtype, device=dev)
            torchpoly.adjoint_(bases, ivs, frs, ds[..., 1, :], out[..., 1, :])
            self.assertTrue(torch.equal(out[..., 0, :], torch.zeros_like(out[..., 0, :])))
            self.assertLess(rel_err(out[..., 1, :], adj[..., 1, :].cpu().numpy()), 1e-14)

    def test_normal_noncontiguous(self):
        """The normal operator as the examples write it, out = eps v, then
        out += A^T A v in place: a v with permuted channels makes out
        non-contiguous, and the result must not depend on it."""
        for dev in devices():
            (bases, iv, fr, p, d, ext), (ivs, frs, ps, ds) = self.problem(dev)
            S, C = self.SAMPLES, self.CHANNELS

            def normal(v):
                out = 1e-6 * v
                torchpoly.adjoint_(bases, ivs, frs, torchpoly.forward(bases, ivs, frs, v), out)
                return out

            v = torch.randn(*ext, *C[::-1], dtype=p.dtype, device=dev).transpose(-1, -2)
            self.assertFalse((1e-6 * v).is_contiguous())
            want = normal(v.contiguous())
            self.assertLess(rel_err(normal(v), want.cpu().numpy()), 1e-14)
            self.assertGreater(float(want.norm()), 1e3 * 1e-6 * float(v.norm()))

    def test_errors(self):
        for dev in devices():
            (bases, iv, fr, p, d, ext), (ivs, frs, ps, ds) = self.problem(dev)
            S, C = self.SAMPLES, self.CHANNELS
            F, A = torchpoly.forward, torchpoly.adjoint
            for call, msg in (
                    (lambda: A(bases, ivs, frs, d), 'samples'),            # flat dual
                    (lambda: A(bases, ivs, frs, ds[1:]), 'samples'),
                    (lambda: F(bases, ivs, fr, ps), 'frac'),               # frac's shape
                    (lambda: F(bases, ivs[..., :1], frs[..., :1], ps), 'interval'),
                    (lambda: torchpoly.forward_(bases, ivs, frs, ps, ds.transpose(-1, -2)
                                                .contiguous()), 'dual'),
                    (lambda: torchpoly.forward_(bases, ivs, frs, ps, d), 'dual'),
                    (lambda: torchpoly.adjoint_(bases, ivs, frs, ds, p), 'primal'),
                    (lambda: torchpoly.adjoint_(bases, ivs, frs, ds[..., :1, :],
                                                ps.clone()), 'primal')):
                with self.assertRaisesRegex(RuntimeError, msg):
                    call()

    def test_encode(self):
        kv = torchpoly.KnotVector(np.arange(9.0))
        x = torch.tensor(self.rng.uniform(-20, 20, (3, 4, 2)))
        iv, fr = torchpoly.encode([kv, kv], x)
        self.assertEqual((tuple(iv.shape), tuple(fr.shape)), ((3, 4, 2), (3, 4, 2)))
        ivf, frf = torchpoly.encode([kv, kv], x.reshape(-1, 2))
        self.assertTrue(torch.equal(iv.reshape(-1, 2), ivf) and torch.equal(fr.reshape(-1, 2), frf))
        iv1, fr1 = torchpoly.encode([kv, kv], x[1, 2])
        self.assertTrue(torch.equal(iv1, iv[1, 2]) and torch.equal(fr1, fr[1, 2]))
        with self.assertRaises(ValueError):
            torchpoly.encode([kv, kv], x[..., :1])

    def test_autograd_and_vmap(self):
        """gradcheck, vmap over the operand and jacrev on the shaped
        operators, against the flattened ones."""
        for dev in devices():
            (bases, iv, fr, p, d, ext), (ivs, frs, ps, ds) = self.problem(dev)
            f = lambda x: torchpoly.forward(bases, ivs, frs, x)       # noqa: E731
            a = lambda x: torchpoly.adjoint(bases, ivs, frs, x)       # noqa: E731
            for fn, x in ((f, ps), (a, ds)):
                x = x.clone().requires_grad_(True)
                self.assertTrue(torch.autograd.gradcheck(fn, (x,), check_forward_ad=True))
                xs = torch.randn(4, *x.shape, dtype=x.dtype, device=dev)
                loop = torch.stack([fn(v) for v in xs])
                self.assertLess(rel_err(torch.vmap(fn)(xs), loop.cpu().numpy()), 1e-14)
                self.assertLess(rel_err(torch.vmap(fn, in_dims=2, out_dims=1)(xs.movedim(0, 2)),
                                        loop.movedim(0, 1).cpu().numpy()), 1e-14)
            J = torch.func.jacrev(f)(ps)                     # (*S, *C, *ext, *C)
            Jflat = torch.func.jacrev(lambda x: torchpoly.forward(bases, iv, fr, x))(p)
            self.assertLess(rel_err(J.reshape(Jflat.shape), Jflat.cpu().numpy()), 1e-14)

    def test_opcheck_and_compile(self):
        for dev in devices():
            (bases, iv, fr, p, d, ext), (ivs, frs, ps, ds) = self.problem(dev)
            fixed = ([b.coefficients for b in bases], [b.table for b in bases],
                     [b.stride for b in bases], ext, ivs, frs)
            ops = torch.ops.torchpoly
            torch.library.opcheck(ops.forward.default, (*fixed, ps.clone().requires_grad_(True)))
            torch.library.opcheck(ops.adjoint.default, (*fixed, ds.clone().requires_grad_(True)))
            torch.library.opcheck(ops.forward_.default, (*fixed, ps, ds.clone(), True))
            torch.library.opcheck(ops.adjoint_.default, (*fixed, ds, ps.clone(), False))

            def normal(x):
                return torchpoly.adjoint(bases, ivs, frs, torchpoly.forward(bases, ivs, frs, x) - ds)

            torch._dynamo.reset()
            got = torch.compile(normal, fullgraph=True)(ps)
            self.assertLess(rel_err(got, normal(ps).cpu().numpy()), 1e-12)

    def test_cuda_graph(self):
        """Shaped samples capture into a CUDA graph after a warm-up call: the
        sample-order cache keys on the caller's tensors, not on the
        per-call flattened views (a miss would measure, and copy to the host,
        inside the capture)."""
        cuda = [d for d in devices() if d != 'cpu']
        if not cuda:
            self.skipTest('no CUDA device')
        dev = torch.device(cuda[0])
        with torch.cuda.device(dev):
            bases, iv, fr, p, d, ext = random_problem(self.rng, 3, 3000, 6, device=dev,
                                                      sort=True, span=4.0, mask=0)
            ivs, frs = iv.view(30, 100, 3), fr.view(30, 100, 3)
            ps, ds = p.view(*ext, 2, 3), d.view(30, 100, 2, 3)
            want = torchpoly.adjoint(bases, ivs, frs, ds)       # warm-up: order measured
            out = torch.zeros_like(want)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                torchpoly.adjoint_(bases, ivs, frs, ds, out, accumulate=False)
            out.fill_(7)
            graph.replay()
            torch.cuda.synchronize(dev)
            self.assertTrue(bool((out - want).abs().max() <= 1e-5 * want.abs().max()))


class OrderStats(unittest.TestCase):
    """The adjoint's order statistics against a host count."""

    def setUp(self):
        self.rng = np.random.default_rng(11)

    @staticmethod
    def host(bases, interval, frac, extents, windows, starts):
        ix = interval.cpu().numpy().astype(np.int64)
        valid = ~np.isnan(frac.cpu().numpy()).any(axis=1)
        both = valid[1:] & valid[:-1]
        pairs = int(both.sum())
        changes = int((both & (ix[1:] != ix[:-1]).any(axis=1)).sum())
        n, ndim = ix.shape
        longest = windows[-1]
        if n <= longest:
            st = [0]
        else:
            span = n - longest
            st = ([int((k + 0.5) * span / starts) for k in range(starts)] if starts > 1
                  else [span // 2])
        # Each sample's cells per dim, then the product: the stencil.
        cells = []
        for d, b in enumerate(bases):
            order = b.coefficients.shape[1]
            table = (np.arange(order)[None] if b.table is None
                     else b.table.cpu().numpy().astype(np.int64))
            entry = table[np.mod(ix[:, d], table.shape[0])]
            cells.append(np.mod(ix[:, d, None] * b.stride + entry, extents[d]))
        ws = np.zeros(len(windows))
        for s in st:
            for j, length in enumerate(windows):
                rows = [r for r in range(s, min(s + length, n)) if valid[r]]
                touched = {cell for r in rows
                           for cell in itertools.product(*[c[r] for c in cells])}
                ws[j] += len(touched)
        return pairs, changes, ws / len(st)

    def test_against_host(self):
        for dev in devices():
            for ndim, span, sort in ((1, 30.0, True), (2, 6.0, True), (3, 4.0, False),
                                     (2, 9.0, False), (4, 3.0, True)):
                bases, iv, fr, p, d, ext = random_problem(self.rng, ndim, 700, 1, device=dev,
                                                          sort=sort, span=span, mask=0.05)
                windows, starts = [5, 40, 200, 650], 3
                coefs = [b.coefficients for b in bases]
                got = torch.ops.torchpoly._order_stats(
                    coefs, [b.table for b in bases], [b.stride for b in bases], ext, iv, fr,
                    windows, starts)
                pairs, changes, ws = self.host(bases, iv, fr, ext, windows, starts)
                self.assertEqual(got[:2], [pairs, changes], f'{dev} ndim {ndim}')
                np.testing.assert_allclose(got[2:], ws, err_msg=f'{dev} ndim {ndim}')


class Validation(unittest.TestCase):

    def setUp(self):
        self.args = random_problem(np.random.default_rng(5), 2, 10, 3, extents=[4, 5])

    def expect(self, fn, *a, **kw):
        with self.assertRaises((RuntimeError, ValueError, TypeError)):
            fn(*a, **kw)

    def test_errors(self):
        bases, iv, fr, p, d, ext = self.args
        F, A = torchpoly.forward, torchpoly.adjoint
        self.expect(F, bases, iv.long(), fr, p)                        # interval not int32
        self.expect(F, bases, iv, fr.double(), p)                      # frac dtype
        self.expect(F, bases, iv, fr, p.double())                      # coefficients dtype
        self.expect(F, bases, iv[:, :1], fr[:, :1], p)                 # width
        self.expect(F, bases, iv, fr[:5], p)                           # frac rows
        self.expect(F, bases, iv, fr, p[0])                            # primal ndim
        self.expect(F, bases, iv, fr, p.half())                        # half
        self.expect(A, bases, iv, fr, d[:4])                           # dual rows
        self.expect(F, [b.coefficients for b in bases], iv, fr, p)     # bare tensors
        # The raw operators check the extents they are given.
        raw = torch.ops.torchpoly.adjoint
        c, t = [b.coefficients for b in bases], [b.table for b in bases]
        st = [b.stride for b in bases]
        self.expect(raw, c, t, st, [ext[0]], iv, fr, d)                # count
        self.expect(raw, c, t, st, [ext[0], 0], iv, fr, d)             # zero
        # More than 2^31 - 1 combinations per sample, and more than 32 dims.
        unit = [0.0, 1.0]
        many = [torchpoly.Basis(torch.ones(1, 2, 1), unit)] * 31 + [
            torchpoly.Basis(torch.ones(1, 3, 1), unit)]
        self.expect(F, many, torch.zeros(1, 32, dtype=torch.int32), torch.zeros(1, 32),
                    torch.zeros(*([1] * 32), 1))
        self.expect(F, [torchpoly.Basis(torch.ones(1, 1, 1), unit)] * 33,
                    torch.zeros(1, 33, dtype=torch.int32), torch.zeros(1, 33),
                    torch.zeros(*([1] * 33), 1))
        # In place: overlapping output, wrong shapes.
        self.expect(torchpoly.forward_, bases, iv, fr, p, d[:, :2])
        self.expect(torchpoly.adjoint_, bases, iv, fr, d, torch.zeros(*ext, 1).expand(*ext, 3))
        pv = p.reshape(-1)
        self.expect(torchpoly.forward_, bases, iv, fr, p, pv[:30].view(10, 3))  # overlaps primal
        self.expect(torchpoly.forward_, bases, iv, fr, p, torch.zeros(1, 3).expand(10, 3))

    def test_primal_against_extents(self):
        """A primal that does not start with the bases' extents is refused by
        the forward and both in-place operators; the adjoint's has them."""
        bases, iv, fr, p, d, ext = self.args
        self.assertEqual(tuple(torchpoly.adjoint(bases, iv, fr, d).shape), (*ext, 3))
        for shape in ((ext[1], ext[0], 3), (ext[0] + 1, ext[1], 3), (ext[0],)):
            q = torch.zeros(shape)
            with self.assertRaisesRegex(RuntimeError, 'extents', msg=shape):
                torchpoly.forward(bases, iv, fr, q)
            with self.assertRaisesRegex(RuntimeError, 'extents', msg=shape):
                torchpoly.forward_(bases, iv, fr, q, torch.zeros(10, 3))
            with self.assertRaisesRegex(RuntimeError, 'extents', msg=shape):
                torchpoly.adjoint_(bases, iv, fr, d, q)

    def test_basis(self):
        """Basis's checks (gsvk's Space1D invariants), and the default extent."""
        c = torch.ones(2, 3, 2)                                        # period 2, order 3
        kv = torchpoly.KnotVector(np.arange(7.0))                      # n = 6
        B = torchpoly.Basis
        self.assertEqual(B(c, kv).extent, 6)
        self.assertEqual(B(c, kv, stride=3).extent, 18)                # n * |stride|
        self.assertEqual(B(c, kv, stride=-2).extent, 12)
        self.assertEqual(B(c, kv, extent=3).extent, 3)                 # 6 * 1 % 3 == 0
        self.assertEqual(B(c, kv, stride=0, extent=5).extent, 5)
        self.assertEqual(B(c, list(range(7))).knots, kv)               # knots as a sequence
        b = B(c, kv, table=torch.zeros(3, 3, dtype=torch.int32))
        self.assertEqual((b.n, b.period, b.order, b.degp1, b.table_period), (6, 2, 3, 2, 3))
        for kw, msg in ((dict(extent=4), 'alias'),                     # 6 % 4
                        (dict(extent=0), 'at least 1'),
                        (dict(stride=0), 'explicit extent'),
                        (dict(stride=2 ** 31), 'int32'),
                        (dict(stride=2 ** 30), 'int32'),               # n * |stride|
                        (dict(table=torch.zeros(4, 3, dtype=torch.int32)), 'table_period 4'),
                        (dict(table=torch.zeros(1, 2, dtype=torch.int32)), 'order=3')):
            with self.subTest(**{k: str(v) for k, v in kw.items()}):
                with self.assertRaisesRegex(ValueError, msg):
                    B(c, kv, **kw)
        with self.assertRaisesRegex(ValueError, '^Basis: period 4'):
            B(torch.ones(4, 3, 2), kv)
        with self.assertRaisesRegex(ValueError, 'every size'):
            B(torch.zeros(1, 0, 2), kv)
        with self.assertRaisesRegex(ValueError, 'ordered'):
            B(c, [0.0, 2.0, 1.0])
        with self.assertRaises(TypeError):
            B(c, kv, stride=True)

    def test_devices(self):
        cuda = [d for d in devices() if d != 'cpu']
        if not cuda:
            self.skipTest('no CUDA device')
        bases, iv, fr, p, d, ext = self.args
        self.expect(torchpoly.forward, bases, iv.to(cuda[0]), fr.to(cuda[0]), p.to(cuda[0]))
        self.expect(torchpoly.forward, bases, iv, fr, p.to(cuda[0]))


class Autograd(unittest.TestCase):

    def setUp(self):
        self.rng = np.random.default_rng(7)

    def test_gradcheck(self):
        for dev in devices():
            bases, iv, fr, p, d, ext = random_problem(self.rng, 2, 40, 2, dtype=torch.float64,
                                                      device=dev)
            p.requires_grad_(True)
            d.requires_grad_(True)
            f = lambda p: torchpoly.forward(bases, iv, fr, p)       # noqa: E731
            a = lambda d: torchpoly.adjoint(bases, iv, fr, d)       # noqa: E731
            for fn, x in ((f, p), (a, d)):
                self.assertTrue(torch.autograd.gradcheck(fn, (x,), check_forward_ad=True))
                self.assertTrue(torch.autograd.gradgradcheck(fn, (x,), check_fwd_over_rev=True))

    def pair(self, bases, iv, fr, p, d, ext):
        """The two operators, each with its operand, an output-shaped tensor
        and the other operator (its transpose)."""
        f = lambda x: torchpoly.forward(bases, iv, fr, x)       # noqa: E731
        a = lambda x: torchpoly.adjoint(bases, iv, fr, x)       # noqa: E731
        return (('forward', f, p, d, a), ('adjoint', a, d, p, f))

    def test_modes(self):
        """The same checks on both operators: forward mode applies the
        operator itself (torch.autograd.forward_ad, also under no_grad, and
        torch.func.jvp), reverse mode the other one (torch.autograd.grad,
        torch.func.vjp and grad), and forward over reverse both."""
        for dev in devices():
            problem = random_problem(self.rng, 2, 60, 3, dtype=torch.float64, device=dev)
            for name, op, x, y, transpose in self.pair(*problem):
                t, w = torch.randn_like(x), torch.randn_like(y)

                def check(got, want):
                    self.assertIsNotNone(got, name)
                    self.assertLess(rel_err(got, want.double().cpu().numpy()), 1e-12, name)

                for grad_mode in (True, False):
                    with torch.set_grad_enabled(grad_mode), fwAD.dual_level():
                        check(fwAD.unpack_dual(op(fwAD.make_dual(x, t))).tangent, op(t))
                check(torch.func.jvp(op, (x,), (t,))[1], op(t))
                q = x.clone().requires_grad_()
                check(torch.autograd.grad(op(q), q, w)[0], transpose(w))
                check(torch.func.vjp(op, x)[1](w)[0], transpose(w))
                check(torch.func.grad(lambda q: (op(q) * w).sum())(x), transpose(w))
                gauss = lambda q: torch.func.grad(lambda q: 0.5 * (op(q) ** 2).sum())(q)  # noqa
                check(torch.func.jvp(gauss, (x,), (t,))[1], transpose(op(t)))

    def test_dot_product(self):
        """<A p, d> = <p, A^T d> in float64."""
        for dev in devices():
            bases, iv, fr, p, d, ext = random_problem(self.rng, 3, 2000, 4, dtype=torch.float64,
                                                      device=dev)
            lhs = (torchpoly.forward(bases, iv, fr, p) * d).sum()
            rhs = (p * torchpoly.adjoint(bases, iv, fr, d)).sum()
            self.assertLess(abs(float(lhs - rhs)), 1e-10 * abs(float(lhs)) + 1e-12)

    def test_unsupported_derivatives_raise(self):
        """On both operators, a gradient or a tangent with respect to frac
        or the coefficients raises instead of being dropped."""
        problem = random_problem(self.rng, 2, 20, 2, dtype=torch.float64)
        bases, iv, fr, p, d, ext = problem
        c = bases[0].coefficients

        def with_coefficients(c):
            return [dataclasses.replace(bases[0], coefficients=c), bases[1]]

        calls = {'forward': lambda b, f, x: torchpoly.forward(b, iv, f, x),
                 'adjoint': lambda b, f, x: torchpoly.adjoint(b, iv, f, x)}
        for name, _, x, _, _ in self.pair(*problem):
            call = calls[name]
            q = x.clone().requires_grad_()
            with self.assertRaises(RuntimeError, msg=name):
                call(bases, fr.clone().requires_grad_(), q)
            with self.assertRaises(RuntimeError, msg=name):
                call(with_coefficients(c.clone().requires_grad_()), fr, q)
            with fwAD.dual_level():
                with self.assertRaises(RuntimeError, msg=name):
                    call(bases, fwAD.make_dual(fr, torch.ones_like(fr)), x)
                with self.assertRaises(RuntimeError, msg=name):
                    call(with_coefficients(fwAD.make_dual(c, torch.ones_like(c))), fr, x)

    def test_saved_tensors(self):
        """On both operators the backward keeps the tensors it reads as a
        built-in's does: writing frac, interval, a coefficient or a table in
        place before a backward (first order, or the backward of a backward)
        raises instead of differentiating with the new values; saved-tensor
        hooks apply; and a second backward through a graph that was not
        retained raises. (Under torch.func.vjp a captured tensor is saved as
        a fresh wrapper with its own version counter, so there, as for a
        built-in, a write to it is not seen.)"""
        writes = {'frac': lambda b, i, f: f.mul_(0.5),
                  'interval': lambda b, i, f: i.add_(1),
                  'coefficients': lambda b, i, f: b[1].coefficients.mul_(2),
                  'table': lambda b, i, f: b[0].table.add_(1)}
        calls = {'forward': (torchpoly.forward, torchpoly.adjoint),
                 'adjoint': (torchpoly.adjoint, torchpoly.forward)}
        stale = 'modified by an inplace operation'
        for dev in devices():
            bases, iv, fr, p, d, ext = random_problem(self.rng, 2, 30, 2, dtype=torch.float64,
                                                      device=dev)
            table = torch.arange(bases[0].order, dtype=torch.int32, device=dev)[None]
            bases = [dataclasses.replace(bases[0], table=table), bases[1]]

            def fresh():
                return ([dataclasses.replace(
                    b, coefficients=b.coefficients.clone(),
                    table=None if b.table is None else b.table.clone()) for b in bases],
                    iv.clone(), fr.clone())

            for name, x, y in (('forward', p, d), ('adjoint', d, p)):
                op, transpose = calls[name]
                w = torch.randn_like(y)
                for what, write in writes.items():
                    msg = f'{name}, {what} on {dev}'
                    b, i, f = fresh()
                    q = x.clone().requires_grad_()
                    out = op(b, i, f, q)
                    write(b, i, f)
                    with self.assertRaisesRegex(RuntimeError, stale, msg=msg):
                        torch.autograd.grad(out, q, w)

                    b, i, f = fresh()
                    q, v = x.clone().requires_grad_(), w.clone().requires_grad_()
                    g, = torch.autograd.grad(op(b, i, f, q), q, v, create_graph=True)
                    write(b, i, f)
                    with self.assertRaisesRegex(RuntimeError, stale, msg=msg):
                        torch.autograd.grad(g, v, torch.randn_like(g))

                want = transpose(bases, iv, fr, w).double().cpu().numpy()
                packed = []

                def pack(t):
                    packed.append(t)
                    return t.clone()

                q = x.clone().requires_grad_()
                with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
                    out = op(bases, iv, fr, q)
                self.assertEqual(len(packed), 2 + len(bases) + 1 + (bases[1].table is not None),
                                 name)
                self.assertLess(rel_err(torch.autograd.grad(out, q, w)[0], want), 1e-12, name)

                q = x.clone().requires_grad_()
                out = op(bases, iv, fr, q)
                out.backward(w, retain_graph=True)
                out.backward(w)
                self.assertLess(rel_err(q.grad, 2 * want), 1e-12, name)
                with self.assertRaisesRegex(RuntimeError, 'second time', msg=name):
                    out.backward(w)

    def test_inplace_not_differentiable(self):
        """On both in-place operators: an input or the written tensor that
        requires grad (under grad mode) or carries a tangent raises; under
        no_grad they run; they bump the written tensor's version, so
        overwriting a tensor autograd saved fails in backward."""
        bases, iv, fr, p, d, ext = random_problem(self.rng, 2, 30, 2, dtype=torch.float64)
        pairs = (('forward_', torchpoly.forward_, p, d, torchpoly.forward(bases, iv, fr, p)),
                 ('adjoint_', torchpoly.adjoint_, d, p, torchpoly.adjoint(bases, iv, fr, d)))
        for name, op, x, y, want in pairs:
            needs_grad = torch.ones((), dtype=y.dtype, requires_grad=True)
            for operand, out in ((x.clone().requires_grad_(), torch.zeros_like(y)),
                                 (x, torch.zeros_like(y) * needs_grad)):
                with self.assertRaises(RuntimeError, msg=name):
                    op(bases, iv, fr, operand, out)
            with fwAD.dual_level():
                with self.assertRaises(RuntimeError, msg=name):
                    op(bases, iv, fr, fwAD.make_dual(x, x), torch.zeros_like(y))
            out = torch.zeros_like(y)
            with torch.no_grad():
                op(bases, iv, fr, x.clone().requires_grad_(), out)
            self.assertLess(rel_err(out, want.numpy()), 1e-12, name)
            version = out._version
            op(bases, iv, fr, x, out)
            self.assertEqual(out._version, version + 1, name)
            q = torch.randn_like(y).requires_grad_()
            saved = torch.zeros_like(y)
            loss = (q * saved).sum()            # saves `saved` for q's gradient
            op(bases, iv, fr, x, saved)
            with self.assertRaises(RuntimeError, msg=name):
                loss.backward()

    def test_vmap(self):
        """On both operators: vmap over the operand (folded into the
        channels), over frac or the coefficients (one call per element), and
        jacrev, jacfwd and hessian against the explicit matrix."""
        for dev in devices():
            problem = random_problem(self.rng, 2, 40, 2, dtype=torch.float64, device=dev)
            bases, iv, fr, p, d, ext = problem
            eye = torch.eye(int(np.prod(ext)), dtype=torch.float64, device=dev)
            A = torchpoly.forward(bases, iv, fr, eye.reshape(*ext, -1))
            c = bases[0].coefficients
            calls = {'forward': lambda b, f, x: torchpoly.forward(b, iv, f, x),
                     'adjoint': lambda b, f, x: torchpoly.adjoint(b, iv, f, x)}
            for name, op, x, _, _ in self.pair(*problem):
                M, call = (A if name == 'forward' else A.T), calls[name]

                def check(got, want):
                    self.assertLess(rel_err(got, want.double().cpu().numpy()), 1e-12, name)

                xs = torch.randn(4, *x.shape, dtype=x.dtype, device=dev)
                loop = torch.stack([op(v) for v in xs])
                check(torch.vmap(op)(xs), loop)
                check(torch.vmap(op, in_dims=-2, out_dims=1)(xs.movedim(0, -2)),
                      loop.movedim(0, 1))
                frs = torch.stack([fr, fr.flip(0)])
                check(torch.vmap(lambda f: call(bases, f, x))(frs),
                      torch.stack([call(bases, f, x) for f in frs]))
                cs = torch.stack([c, 2 * c])

                def with_c(ci):
                    return [dataclasses.replace(bases[0], coefficients=ci), bases[1]]

                check(torch.vmap(lambda ci, v: call(with_c(ci), fr, v))(cs, xs[:2]),
                      torch.stack([call(with_c(ci), fr, v) for ci, v in zip(cs, xs[:2])]))
                C = x.shape[-1]                  # channel 0's block of each Jacobian
                rows, cols = M.shape[0] * C, x.numel()
                check(torch.func.jacrev(op)(x).reshape(rows, cols)[::C, ::C], M)
                check(torch.func.jacfwd(op)(x).reshape(rows, cols)[::C, ::C], M)
                H = torch.func.hessian(lambda q: 0.5 * (op(q) ** 2).sum())(x)
                check(H.reshape(cols, cols)[::C, ::C], M.T @ M)

    def test_opcheck(self):
        for dev in devices():
            bases, iv, fr, p, d, ext = random_problem(self.rng, 2, 50, 3, dtype=torch.float64,
                                                      device=dev)
            coefs = [b.coefficients for b in bases]
            tables = [b.table for b in bases]
            strides = [b.stride for b in bases]
            fixed = (coefs, tables, strides, ext, iv, fr)
            ops = torch.ops.torchpoly
            torch.library.opcheck(ops.forward.default, (*fixed, p.requires_grad_(True)))
            torch.library.opcheck(ops.adjoint.default, (*fixed, d.requires_grad_(True)))
            torch.library.opcheck(ops.forward_.default,
                                  (*fixed, p.detach(), d.detach().clone(), True))
            torch.library.opcheck(ops.adjoint_.default,
                                  (*fixed, d.detach(), p.detach().clone(), False))

    def test_cuda_graph_and_streams(self):
        """After a warm-up call (kernels compiled, sample order measured),
        both directions capture into a CUDA graph and replay; and they run on
        a side stream."""
        cuda = [d for d in devices() if d != 'cpu']
        if not cuda:
            self.skipTest('no CUDA device')
        dev = torch.device(cuda[0])
        with torch.cuda.device(dev):
            for residency in (-1, 2):    # default, and the chunk queue
                with options(residency=residency):
                    # Masked samples included: replays over 7s must clear their rows.
                    bases, iv, fr, p, d, ext = random_problem(self.rng, 3, 3000, 5, device=dev,
                                                              sort=True, span=4.0, mask=0.05)
                    want_f = torchpoly.forward(bases, iv, fr, p)
                    want_a = torchpoly.adjoint(bases, iv, fr, d)
                    out_f, out_a = torch.empty_like(want_f), torch.empty_like(want_a)
                    side = torch.cuda.Stream()
                    side.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(side):
                        torchpoly.forward_(bases, iv, fr, p, out_f, accumulate=False)
                        torchpoly.adjoint_(bases, iv, fr, d, out_a, accumulate=False)
                    torch.cuda.current_stream().wait_stream(side)
                    # Atomic additions in another order: float32 rounding.
                    def close(a, b):
                        return bool((a - b).abs().max() <= 1e-5 * b.abs().max())

                    self.assertTrue(close(out_f, want_f) and close(out_a, want_a))
                    graph = torch.cuda.CUDAGraph()
                    out_f.zero_(), out_a.zero_()
                    with torch.cuda.graph(graph):
                        torchpoly.forward_(bases, iv, fr, p, out_f, accumulate=False)
                        torchpoly.adjoint_(bases, iv, fr, d, out_a, accumulate=False)
                    for _ in range(2):
                        out_f.fill_(7), out_a.fill_(7)
                        graph.replay()
                        torch.cuda.synchronize(dev)
                        self.assertTrue(close(out_f, want_f) and close(out_a, want_a))

    def test_compile(self):
        for dev in devices():
            bases, iv, fr, p, d, ext = random_problem(self.rng, 2, 100, 3, device=dev)

            def normal(p):
                r = torchpoly.forward(bases, iv, fr, p) - d
                return torchpoly.adjoint(bases, iv, fr, r)

            torch._dynamo.reset()
            got = torch.compile(normal, fullgraph=True)(p)
            self.assertLess(rel_err(got, normal(p).double().cpu().numpy()), 1e-6)


if __name__ == '__main__':
    unittest.main()
