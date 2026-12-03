"""torchpoly.KnotVector, the encode oracle (ported from gsvk with its tests),
and torchpoly.encode, the same mapping on tensors, against it."""

from __future__ import annotations

import math
import unittest

import numpy as np
import torch

import torchpoly
from torchpoly import KnotVector
from tests.common import devices

INF = math.inf
BASE = [0.0, 0.5, 0.6, 0.7]


class Construction(unittest.TestCase):
    def test_rejected(self):
        for base, msg in (([0.0], 'at least 2'), ([0.0, 0.5, 0.4], 'ordered'),
                          ([1.0, 1.0], 'positive'), ([INF, INF], 'positive'),
                          ([0.0, math.nan, 1.0], 'NaN')):
            with self.assertRaisesRegex(ValueError, msg):
                KnotVector(base)

    def test_properties(self):
        kv = KnotVector(BASE)
        self.assertEqual((kv.n_knots, kv.n_intervals, kv.interval), (4, 3, (0.0, 0.7)))
        self.assertAlmostEqual(kv.extent, 0.7)
        self.assertTrue(kv.periodic)
        self.assertFalse(kv.right_pad_inf(1).periodic)
        self.assertEqual(kv.right_pad_inf(1).extent, INF)

    def test_immutable_and_equal(self):
        kv = KnotVector(BASE)
        kv.base.append(5.0)                                # a copy
        self.assertEqual(kv.base, BASE)
        self.assertEqual(KnotVector(kv), kv)
        self.assertEqual(KnotVector(torch.tensor(BASE, dtype=torch.float64)), kv)
        self.assertNotEqual(kv.right_pad(1), kv)
        self.assertEqual(hash(KnotVector(BASE)), hash(kv))


class Locate(unittest.TestCase):
    def setUp(self):
        self.kv = KnotVector(BASE)

    def test_knots_and_ends(self):
        """A knot starts its interval; the last knot ends the last interval."""
        for i, v in enumerate(BASE[:-1]):
            self.assertEqual(self.kv.locate(v), (i, 0.0))
        self.assertEqual(self.kv.locate(BASE[-1]), (2, 1.0))

    def test_midpoint(self):
        i, f = self.kv.locate(0.55)
        self.assertEqual(i, 1)
        self.assertAlmostEqual(f, 0.5)

    def test_repeated_knots(self):
        """A zero-width interval gives fraction 0, bisect_right past it."""
        kv = KnotVector([0.0, 1.0, 1.0, 1.0, 2.0])
        self.assertEqual(kv.locate(1.0), (3, 0.0))

    def test_ghost_intervals(self):
        kv = KnotVector([0.0, 1.0, 2.0, INF])
        for x in (2.0, 5.0, 1e10):
            self.assertEqual(kv.locate(x), (2, 0.0))
        kv = KnotVector([-INF, 0.0, 1.0])
        self.assertEqual(kv.locate(-5.0), (0, 0.0))

    def test_end_differs_from_ghost_start(self):
        """At the last finite knot a plain knot vector is at the end of its
        last interval, one with a +∞ ghost at the start of the ghost
        interval: one point, different coefficients."""
        self.assertEqual(KnotVector([0.0, 1.0, 2.0, 3.0]).locate(3.0), (2, 1.0))
        self.assertEqual(KnotVector([0.0, 1.0, 2.0, 3.0, INF]).locate(3.0), (3, 0.0))


class EncodePeriodic(unittest.TestCase):
    def setUp(self):
        self.kv = KnotVector(BASE)

    def test_in_range(self):
        for x in (0.0, 0.25, 0.5, 0.6):
            i, f = self.kv.encode(x)
            self.assertAlmostEqual(self.kv[(i, f)], x)

    def test_wrap(self):
        """Interval in [0, n_intervals), fraction in [0, 1], the position x
        modulo the period."""
        for x in (-100.0, -10.0, -1.0, -0.05, 0.7, 0.75, 1.4, 10.0, 100.0):
            i, f = self.kv.encode(x)
            self.assertTrue(0 <= i < self.kv.n_intervals and 0.0 <= f <= 1.0, (x, i, f))
            want = (x - BASE[0]) % self.kv.extent + BASE[0]
            got = self.kv[(i, f)]
            self.assertAlmostEqual(min(abs(got - want), self.kv.extent - abs(got - want)), 0.0,
                                   places=9)

    def test_ends_are_one_point(self):
        self.assertEqual(self.kv.encode(BASE[0]), self.kv.encode(BASE[-1]))
        self.assertEqual(self.kv.encode(BASE[-1]), (0, 0.0))

    def test_padded(self):
        """right_pad(p): the repeated end knots are zero-width intervals; the
        knot vector stays periodic."""
        kv = KnotVector([0.0, 1.0, 2.0]).right_pad(3)
        self.assertTrue(kv.periodic)
        self.assertEqual(kv.encode(2.0), (0, 0.0))
        self.assertEqual(kv.encode(1.999)[0], 1)


class EncodeGhosts(unittest.TestCase):
    """genspline's seam-in-the-unbounded-interval semantics, finite x."""

    def test_right_ghost(self):
        """x past either end lands in the one unbounded interval: one shared
        saturation coefficient."""
        kv = KnotVector([0.0, 1.0, 2.0, 3.0]).right_pad_inf(1)
        for x in (3.0, 5.0, 100.0, -1.0, -100.0):
            self.assertEqual(kv.encode(x), (3, 0.0))
        self.assertEqual(kv.encode(1.5)[0], 1)

    def test_right_ghost_left_multiplicity(self):
        kv = KnotVector([0.0, 1.0, 2.0]).left_pad(3).right_pad_inf(1)
        for x in (-1.0, -100.0):
            self.assertEqual(kv.encode(x), (kv.n_intervals - 1, 0.0))

    def test_left_ghost(self):
        kv = KnotVector([0.0, 1.0, 2.0, 3.0]).right_pad(3).left_pad_inf(1)
        for x in (3.0, 5.0, 1e10, -1.0, -100.0):
            self.assertEqual(kv.encode(x), (0, 0.0))

    def test_bilateral(self):
        kv = KnotVector([0.0, 1.0, 2.0, 3.0]).left_pad_inf(1).right_pad_inf(1)
        for x in (-1.0, -100.0, -1e10):
            self.assertEqual(kv.encode(x), (0, 0.0))
        for x in (3.0, 100.0, 1e10):
            self.assertEqual(kv.encode(x), (kv.n_intervals - 1, 0.0))

    def test_several_right_ghosts(self):
        """Right ghosts only: x below the first knot goes to the last
        interval, a zero-width [+∞, +∞) one."""
        kv = KnotVector([0.0, 1.0, 2.0]).right_pad_inf(3)
        self.assertEqual(kv.encode(-1.0), (kv.n_intervals - 1, 0.0))
        self.assertEqual(kv.encode(5.0), (2, 0.0))


class EncodeMasked(unittest.TestCase):
    """NaN masks a sample, and so does ±∞ on a periodic knot vector."""

    def test_nan(self):
        for base in (BASE, [0.0, 1.0, INF], [-INF, 0.0, 1.0], [-INF, 0.0, 1.0, INF]):
            i, f = KnotVector(base).encode(math.nan)
            self.assertEqual(i, 0)
            self.assertTrue(math.isnan(f), base)

    def test_inf_on_periodic(self):
        kv = KnotVector(BASE)
        for x in (INF, -INF):
            i, f = kv.encode(x)
            self.assertEqual(i, 0)
            self.assertTrue(math.isnan(f), x)


class EncodeAsymptotic(unittest.TestCase):
    """±∞ with ghosts addresses what x approaching it addresses: the interval
    next to the finite knots on its side, +∞ at fraction 1."""

    def same_interval(self, kv, x, like):
        self.assertEqual(kv.encode(x)[0], kv.encode(like)[0], (kv.base, x, like))

    def test_right_ghost(self):
        kv = KnotVector([0.0, 1.0, 2.0, 3.0]).right_pad_inf(1)
        self.assertEqual(kv.encode(INF), (3, 1.0))
        self.same_interval(kv, -INF, -1e30)

    def test_several_right_ghosts(self):
        kv = KnotVector([0.0, 1.0, 2.0]).right_pad_inf(3)
        self.assertEqual(kv.encode(INF), (2, 1.0))           # [2, +∞), not [+∞, +∞)
        self.same_interval(kv, INF, 1e30)
        self.same_interval(kv, -INF, -1e30)

    def test_left_ghosts(self):
        for n in (1, 2):
            kv = KnotVector([0.0, 1.0, 2.0]).left_pad_inf(n)
            self.assertEqual(kv.encode(-INF), (n - 1, 0.0))   # [-∞, 0), not [-∞, -∞)
            self.same_interval(kv, -INF, -1e30)
            self.same_interval(kv, INF, 1e30)

    def test_bilateral(self):
        for n in (1, 2):
            kv = KnotVector([0.0, 1.0, 2.0]).left_pad_inf(n).right_pad_inf(n)
            self.assertEqual(kv.encode(-INF), (n - 1, 0.0))
            self.assertEqual(kv.encode(INF), (n + 2, 1.0))
            self.same_interval(kv, -INF, -1e30)
            self.same_interval(kv, INF, 1e30)


class Index(unittest.TestCase):
    def setUp(self):
        self.kv = KnotVector(BASE)

    def test_get_periods(self):
        n = self.kv.n_intervals
        for i in range(-5, 6):
            self.assertAlmostEqual(self.kv.get(i + n), self.kv.get(i) + self.kv.extent)
        kv = KnotVector([0.0, 1.0, 2.0, INF])
        self.assertEqual(kv.get(5), INF)
        self.assertEqual(kv.get(-1), -INF)

    def test_getitem(self):
        self.assertAlmostEqual(self.kv[2.5], 0.5 * self.kv[2] + 0.5 * self.kv[3])
        self.assertAlmostEqual(self.kv[(1, 0.5)], self.kv[1.5])
        self.assertEqual(self.kv[(1, 1.0)], self.kv.get(2))
        self.assertTrue(math.isnan(self.kv[(0, math.nan)]))
        with self.assertRaises(TypeError):
            self.kv[(1, 2, 3)]
        with self.assertRaises(ValueError):
            self.kv[(1, 2.0)]
        with self.assertRaises(TypeError):
            self.kv['x']

    def test_refine(self):
        kv = KnotVector([0.0, 1.0, 3.0])
        self.assertEqual(kv.refine().base, [0.0, 0.5, 1.0, 2.0, 3.0])
        self.assertEqual(kv.refine(2).n_intervals, 8)
        self.assertEqual(kv.refine(0).base, kv.base)
        self.assertEqual(kv.refine().extent, kv.extent)          # the period
        ghosts = kv.left_pad(2).right_pad(1).left_pad_inf(1).right_pad_inf(2)
        self.assertEqual(ghosts.refine().base,
                         [-INF, 0.0, 0.0, 0.0, 0.5, 1.0, 2.0, 3.0, 3.0, INF, INF])
        for bad in (-1, 1.5, True):
            with self.subTest(times=bad), self.assertRaises(ValueError):
                kv.refine(bad)

    def test_pads(self):
        self.assertEqual(self.kv.left_pad(2).base[:3], [0.0, 0.0, 0.0])
        self.assertEqual(self.kv.right_pad(2).base[-3:], [0.7, 0.7, 0.7])
        self.assertEqual(self.kv.left_pad_inf(2).base[:2], [-INF, -INF])
        self.assertEqual(self.kv.right_pad_inf(2).base[-2:], [INF, INF])


# Knot vectors of every boundary kind, for the tensor encode.
_FINITE = [0.0, 0.5, 1.25, 1.5, 3.0, 3.0, 4.0, 6.5]          # a repeated interior knot
KNOT_VECTORS = {
    'periodic': KnotVector(_FINITE),
    'uniform': KnotVector(np.arange(9.0)),
    'padded': KnotVector(_FINITE).left_pad(3).right_pad(3),
    'right ghost': KnotVector(_FINITE).right_pad_inf(1),
    'right ghosts': KnotVector(_FINITE).right_pad_inf(3),
    'left ghost': KnotVector(_FINITE).right_pad(3).left_pad_inf(1),
    'left ghosts': KnotVector(_FINITE).left_pad_inf(2),
    'bilateral': KnotVector(_FINITE).left_pad(3).right_pad(3).left_pad_inf(1).right_pad_inf(1),
    'bilateral 2': KnotVector(_FINITE).left_pad_inf(2).right_pad_inf(2),
}


def positions(rng, kv):
    """The knots, midpoints, points across a few periods on either side,
    far points, ±∞ and NaN."""
    finite = [v for v in kv.base if math.isfinite(v)]
    lo, hi = finite[0], finite[-1]
    w = hi - lo
    mids = [(a + b) / 2 for a, b in zip(finite[:-1], finite[1:])]
    spread = rng.uniform(lo - 3 * w, hi + 3 * w, 400)
    far = [-1e10, -123.25, 1e10, 77.5, lo - w, hi + w, lo - 2 * w, hi + 2 * w]
    return np.array(finite + mids + far + spread.tolist() + [INF, -INF, math.nan])


class TensorEncode(unittest.TestCase):
    """KnotVector.encode_tensor and torchpoly.encode against the scalar
    oracle, on every boundary kind."""

    def setUp(self):
        self.rng = np.random.default_rng(3)

    def test_float64_matches_oracle(self):
        """The same float64 operations: the same intervals and fractions,
        bit for bit."""
        for dev in devices():
            for name, kv in KNOT_VECTORS.items():
                x = positions(self.rng, kv)
                i, f = kv.encode_tensor(torch.tensor(x, dtype=torch.float64, device=dev))
                i, f = i.cpu().numpy(), f.cpu().numpy()
                for s, xv in enumerate(x):
                    wi, wf = kv.encode(xv)
                    where = f'{dev} {name} x={xv!r}: oracle ({wi}, {wf!r}), got ({i[s]}, {f[s]!r})'
                    self.assertEqual(i[s], wi, where)
                    if math.isnan(wf):
                        self.assertTrue(math.isnan(f[s]), where)
                    else:
                        self.assertEqual(f[s], wf, where)

    def test_float32(self):
        """In float32, positions inside the finite knots (no wrap) on
        knots exact in float32: the oracle's interval, its fraction to
        float32 rounding; the mask everywhere."""
        for dev in devices():
            for name, kv in KNOT_VECTORS.items():
                x = positions(self.rng, kv).astype(np.float32).astype(np.float64)
                i, f = kv.encode_tensor(torch.tensor(x, dtype=torch.float32, device=dev))
                i, f = i.cpu().numpy(), f.cpu().numpy()
                finite = [v for v in kv.base if math.isfinite(v)]
                for s, xv in enumerate(x):
                    wi, wf = kv.encode(xv)
                    where = f'{dev} {name} x={xv!r}: oracle ({wi}, {wf!r}), got ({i[s]}, {f[s]!r})'
                    if math.isnan(wf):
                        self.assertTrue(math.isnan(f[s]), where)
                        continue
                    self.assertFalse(math.isnan(f[s]), where)
                    if finite[0] <= xv < finite[-1] or not kv.periodic:
                        self.assertEqual(i[s], wi, where)
                        self.assertLess(abs(f[s] - wf), 1e-6, where)

    def test_encode(self):
        """torchpoly.encode: one knot vector per dimension (a Basis's or a
        KnotVector), int32 intervals, fractions in x's dtype."""
        kvs = [KNOT_VECTORS['periodic'], KNOT_VECTORS['bilateral']]
        basis = torchpoly.Basis(torch.ones(1, 1, 1), kvs[0])
        x = torch.tensor([[0.3, -5.0], [7.0, 2.0], [math.nan, 1.0]], dtype=torch.float64)
        for bases in ([basis, kvs[1]], kvs):
            iv, fr = torchpoly.encode(bases, x)
            self.assertEqual((iv.dtype, fr.dtype, tuple(iv.shape)), (torch.int32, x.dtype, (3, 2)))
            for s in range(3):
                for d in range(2):
                    wi, wf = kvs[d].encode(float(x[s, d]))
                    self.assertEqual(int(iv[s, d]), wi)
                    self.assertTrue(float(fr[s, d]) == wf or math.isnan(wf))
        self.assertEqual(tuple(torchpoly.encode(basis, x[:, :1])[0].shape), (3, 1))
        with self.assertRaises(ValueError):
            torchpoly.encode(kvs, x[:, :1])                              # width
        with self.assertRaises(TypeError):
            torchpoly.encode(kvs, x.long())
        with self.assertRaises(TypeError):
            torchpoly.encode([_FINITE, _FINITE], x)                      # knots, not a KnotVector

    def test_spline_at_positions(self):
        """End to end on a nonuniform periodic knot vector: linear B-splines
        (the tent pieces on every interval) at encoded positions are the
        periodic linear interpolation of the coefficients at the knots."""
        kv = KnotVector(_FINITE[:5] + _FINITE[6:])                    # no repeated knot
        n = kv.n_intervals
        for dev in devices():
            c = torch.tensor([[[1.0, -1.0], [0.0, 1.0]]], dtype=torch.float64, device=dev)
            basis = torchpoly.Basis(c, kv)
            coef = torch.tensor(self.rng.standard_normal((n, 2)), device=dev)
            x = torch.tensor(self.rng.uniform(-20, 20, (300, 1)), device=dev)
            got = torchpoly.forward([basis], *torchpoly.encode([basis], x), coef)
            lo, period = kv.base[0], kv.extent
            xs = (x[:, 0].cpu().numpy() - lo) % period + lo
            knots = np.array(kv.base)
            ext = np.r_[coef.cpu().numpy(), coef[:1].cpu().numpy()]   # the wrap: c[n] = c[0]
            want = np.stack([np.interp(xs, knots, ext[:, k]) for k in range(2)], 1)
            np.testing.assert_allclose(got.cpu().numpy(), want, atol=1e-12)


if __name__ == '__main__':
    unittest.main()
