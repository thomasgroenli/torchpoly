"""The first in vivo fit: doppler2d.py's method on a 2D colour-flow recording
with an annotated left-ventricular contour (echolab's "ECHO Scientific
Dataset" HDF5 and its scene).

The readings. The colour flow's lag-one autocorrelation r1 and power r0 (the
'cfi' source: clutter-filtered IQ, 7 pairs per packet) are averaged in
blocks of --gates x --beams samples (complex averaging, so aliasing does not
bias it), and each block gives one reading at its centre:

    y = V arg(r1) / pi        towards the probe, aliased into (-V, V]
    rho = |r1| / r0           the coherence
    sigma = V / pi * sqrt((1 - rho^2) / (2 N rho^2)), at least --sigma-min

(Kasai's phase variance for N = --pairs independent pairs; the blocks'
samples are correlated, so N stays the packet's). Blocks with rho below
--rho-min are lost. Only blocks inside the contour at their frame's time are
read. Each frame is taken as read at once, at its time stamp.

The cavity (Contour): the annotated nodes, linear in time between keyframes,
joined by a closed uniform Catmull-Rom curve; the open segments (the mitral
orifice) are straight chords with no wall rows. The wall rows hold the
blood's normal velocity to the wall's (no penetration); the physics rows sit
at the Gauss points inside the cavity at their own time.

Validation without a truth: --holdout K J withholds the frames k with
k % K == J and reports their chi^2 / n (the wrapped misfit) for each lam.

Units: cm and 10 ms (velocity m/s, pressure rho (1 m/s)^2 = 7.95 mmHg);
time 0 is the window's first frame.

The recipe (one beat of a 2D apical four-chamber clip, about a minute on one
GPU): a thick slab (doppler2d.Slab), 6 mm across in 2 cells with open faces
and the readings on its mid-plane, flow through the plane penalized with
weight 1e7 (doppler2d.through_rows: larger keeps the flow more in the
plane). The data can't tell flow through the plane from lateral flow in it;
the fit prefers the former, and the weight is the prior that decides.

    python examples/doppler_invivo.py --h5 REC.echo.h5 --scene REC.echolab \\
        --device cuda:0 --beat 0 --h 0.2 --ht 4.29 --ladder 8:4 2:1 \\
        --multiple 8:4 --lam 1e5 --mu 1e5 --weights background --no-thin \\
        --steps 100 --rtol 1e-3 --direct-max 6000 --direct-refresh 30 \\
        --matched-quadrature --slab-thickness 0.6 --slab-cells 2 \\
        --slab-through-weight 1e7 --out invivo
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import h5py
import numpy as np
import torch

import doppler2d as d2
import navier_stokes as ns


def load(h5_path, scene_path, domain=None):
    """The colour flow (r0, r1 (frames, gates, beams), times (s), ranges and
    angles, apex (x, z), all in metres and seconds), the ECG and the contour
    (keyframe times, nodes (keyframes, nodes, 2) in probe x-z metres, open
    segments, apex node or None, valves). The contour is the domain named
    domain; None: 'LV cavity', or the scene's only domain. Valves: the
    domain's sections, each a dict of name, segments and schedule, a list of
    (time (s), open) from which the state holds (the first state before)."""
    out = {}
    with h5py.File(h5_path, 'r') as S:
        g = S['sources/cfi']
        geo = g['geometry']
        assert geo.attrs['type'] == 'polar' and geo.attrs['unit'] == 'm'
        assert np.allclose(geo['pose/direction'][()], np.eye(3)), 'a rotated pose'
        origin = geo['pose/origin'][()]
        out.update(r0=g['r0'][()], r1=g['r1'][()], t=g['time'][()],
                   ranges=geo['coordinates/radial'][()], angles=geo['coordinates/azimuth'][()],
                   apex=np.array([origin[0], origin[2]]),
                   vnyq=float(g['calibration'].attrs['v_nyquist']),
                   pairs=len(g['parameters/processing/pairs']))
        out['ecg_t'], out['ecg'] = S['sources/ge_ecg_2/time'][()], S['sources/ge_ecg_2/data'][()]
    with open(scene_path) as fh:
        scene = json.load(fh)
    ann = scene['datasets'][0]['domains']['annotations']
    assert ann['coordinates'] == 'probe-xz-m' and ann['timeUnit'] == 's'
    doms = ann['domains']
    dom = next((d for d in doms if d['name'] == (domain or 'LV cavity')), None)
    if dom is None:
        assert domain is None and len(doms) == 1, \
            f"no domain {domain or 'LV cavity'!r} among {[d['name'] for d in doms]}"
        dom = doms[0]
    kf = sorted(dom['keyframes'], key=lambda k: k['time'])
    opens = {tuple(k.get('openSegments', [])) for k in kf}
    assert len(opens) == 1, 'open segments that change between keyframes'
    out.update(kf_t=np.array([k['time'] for k in kf]), kf_nodes=np.array([k['nodes'] for k in kf]),
               open_segments=list(opens.pop()), apex_node=dom.get('cardiac', {}).get('apex'),
               valves=[dict(name=v['name'], segments=[int(i) for i in v['segments']],
                            schedule=[(float(e['time']), bool(e['open']))
                                      for e in sorted(v['schedule'], key=lambda e: e['time'])])
                       for v in dom.get('sections', [])])
    return out


def r_peaks(t, ecg, gap=0.3):
    """R peaks: local maxima above 60 % of the ECG's range, at least gap s apart."""
    e = (ecg - np.median(ecg)) / (np.max(ecg) - np.median(ecg))
    idx = [i for i in range(1, len(e) - 1) if e[i] > 0.6 and e[i] >= e[i - 1] and e[i] >= e[i + 1]]
    out = []
    for i in idx:
        if out and t[i] - t[out[-1]] < gap:
            if e[i] > e[out[-1]]:
                out[-1] = i
        else:
            out.append(i)
    return t[out]


# ---------------------------------------------------------------------------
# The supercycle: every beat folded into one periodic cycle.
# ---------------------------------------------------------------------------

EVENTS = ('MV closes', 'AV opens', 'AV closes', 'MV opens')


def phase_anchors(data, peaks):
    """The recording's time -> one reference cycle's: anchors (times (s),
    unwrapped phases (s)), the period Tc (s) and the events' phases in the
    cycle (s, from the mitral closure; None without valves).

    With the valves' schedules (load's 'MV' and 'AV'), the anchors are their
    events (mitral closure, aortic opening, aortic closure, mitral opening),
    each segment between two events stretched to the reference's: the mean
    of the recording's complete segments. A mitral closure after the last
    mitral opening is estimated from the next R peak, by the mean delay from
    an R peak to the mitral closure after it. Without them, the anchors are
    the R peaks, Tc the mean R-R. Outside the anchors the phase runs at the
    recording's pace."""
    ev = []
    for v in data.get('valves', []):
        sched = v['schedule']
        for (t, o), (_, o_prev) in zip(sched[1:], sched[:-1]):
            if o != o_prev and v['name'] in ('MV', 'AV'):
                ev.append((t, EVENTS.index(f"{v['name']} {'opens' if o else 'closes'}")))
    ev.sort()
    if len(ev) >= 4 and all((b[1] - a[1]) % 4 == 1 for a, b in zip(ev, ev[1:])):
        mvc = [t for t, k in ev if k == 0]
        delays = [t - peaks[peaks <= t].max() for t in mvc
                  if (peaks <= t).any() and t - peaks[peaks <= t].max() < 0.15]
        if ev[-1][1] == 3 and delays and (peaks > ev[-1][0]).any():
            ev.append((float(peaks[peaks > ev[-1][0]][0] + np.mean(delays)), 0))
        times = np.array([t for t, _ in ev])
        kinds = np.array([k for _, k in ev])
        dur = np.diff(times)
        d = np.array([dur[kinds[:-1] == k].mean() for k in range(4)])
        assert np.isfinite(d).all(), 'a segment of the cycle never completes'
        start = np.r_[0, np.cumsum(d)[:-1]]
        Tc = float(d.sum())
        cyc = np.cumsum(kinds == 0) - 1
        return (times, cyc * Tc + start[kinds]), Tc, dict(zip(EVENTS, start.tolist()))
    assert len(peaks) >= 2, 'no valve events and fewer than two R peaks'
    Tc = float(np.diff(peaks).mean())
    return (np.asarray(peaks, dtype=float), Tc * np.arange(len(peaks))), Tc, None


def unwrapped_phase(anchors, t):
    """The unwrapped phase (s) at times t (s): linear between the anchors,
    the recording's pace outside."""
    at, ap = anchors
    t = np.asarray(t, dtype=float)
    return np.where(t < at[0], ap[0] - (at[0] - t),
                    np.where(t > at[-1], ap[-1] + (t - at[-1]), np.interp(t, at, ap)))


def supercycle(data, peaks, step=0.015):
    """The recording folded into one cycle (phase_anchors): anchors, Tc (s),
    the events' phases, and the cycle's contour, periodic: keyframes about
    step s apart, each the mean of the beats' contours at that phase (the
    annotated keyframes interpolated linearly in time), with the beats that
    cover it counted; the valves open and close at the reference events."""
    anchors, Tc, events = phase_anchors(data, peaks)
    kt, P = data['kf_t'], np.asarray(data['kf_nodes'])
    tg = np.linspace(kt[0], kt[-1], 20001)
    pg = unwrapped_phase(anchors, tg)
    M = max(8, round(Tc / step))
    ph = np.arange(M) * Tc / M
    flat = P.reshape(len(kt), -1)
    nodes, cover = [], []
    for f in ph:
        ts = [np.interp(f + j * Tc, pg, tg)
              for j in range(math.floor((pg[0] - f) / Tc), math.ceil((pg[-1] - f) / Tc) + 1)
              if pg[0] <= f + j * Tc <= pg[-1]]
        nodes.append(np.mean([[np.interp(t, kt, col) for col in flat.T] for t in ts], 0))
        cover.append(len(ts))
    valves = []
    if events is not None:
        valves = [dict(name='MV', segments=next(v['segments'] for v in data['valves']
                                                 if v['name'] == 'MV'),
                       schedule=[(0.0, False), (events['MV opens'], True)]),
                  dict(name='AV', segments=next(v['segments'] for v in data['valves']
                                                 if v['name'] == 'AV'),
                       schedule=[(0.0, False), (events['AV opens'], True),
                                 (events['AV closes'], False)])]
    return dict(anchors=anchors, Tc=Tc, events=events, kf_t=ph,
                kf_nodes=np.array(nodes).reshape(M, *P.shape[1:]), cover=np.array(cover),
                valves=valves)


# ---------------------------------------------------------------------------
# The cavity.
# ---------------------------------------------------------------------------

def catmull_rom(u):
    """Uniform Catmull-Rom weights of the four control points at u (m,): (m, 4)."""
    u2, u3 = u * u, u * u * u
    return 0.5 * torch.stack([-u3 + 2 * u2 - u, 3 * u3 - 5 * u2 + 2, -3 * u3 + 4 * u2 + u,
                              u3 - u2], -1)


def catmull_rom_d(u):
    """Their derivatives in u."""
    u2 = u * u
    return 0.5 * torch.stack([-3 * u2 + 4 * u - 1, 9 * u2 - 10 * u, -9 * u2 + 8 * u + 1,
                              3 * u2 - 2 * u], -1)


class Contour:
    """A moving cavity: nodes (keyframes, n, 2) at keyframe times, linear in time
    between them (held outside), joined by a closed uniform Catmull-Rom curve,
    segment i from node i to node i + 1; the open segments are straight chords
    and carry no wall. Valves (load's) are straight chords too, and carry a wall
    only while their schedule has them closed. Lengths in cm, times in 10 ms
    from t0 (both given in metres and seconds). period (10 ms): the contour and
    the valves repeat with it (a supercycle's); the keyframes then lie in one
    period from t0, and the last joins the first."""

    static = False

    def __init__(self, kf_t, kf_nodes, open_segments, t0, window, dev, per_segment=16,
                 valves=(), period=None):
        f64 = dict(dtype=torch.float64, device=dev)
        self.kt_np = (np.asarray(kf_t, dtype=np.float64) - t0) * 100
        self.P = torch.tensor(np.asarray(kf_nodes) * 100, **f64)
        self.period = period
        if period:
            self.kt_np = np.r_[self.kt_np, self.kt_np[0] + period]
            self.P = torch.cat([self.P, self.P[:1]])
        self.n = self.P.shape[1]
        self.open = set(int(s) for s in open_segments)
        self.valves = [(set(v['segments']), (np.array([e[0] for e in v['schedule']]) - t0) * 100,
                        np.array([e[1] for e in v['schedule']])) for v in valves]
        self.chords = self.open.union(*(segs for segs, _, _ in self.valves))
        self._chord = torch.tensor([i in self.chords for i in range(self.n)], device=dev)
        self.window, self.dev, self.per = window, dev, per_segment
        u = torch.arange(per_segment, **f64) / per_segment
        self.Wp, self.Wd = catmull_rom(u), catmull_rom_d(u)
        i = torch.arange(self.n, device=dev)
        self.ctrl = torch.stack([(i - 1) % self.n, i, (i + 1) % self.n, (i + 2) % self.n], 1)
        self.lin = torch.stack([1 - u, u], 1)

    def nodes(self, t):
        """Node positions and velocities (n, 2) at time t (a number)."""
        kt = self.kt_np
        if self.period:
            t = kt[0] + (t - kt[0]) % self.period
        j = int(np.clip(np.searchsorted(kt, t) - 1, 0, len(kt) - 2))
        a = (t - kt[j]) / (kt[j + 1] - kt[j])
        v = (self.P[j + 1] - self.P[j]) / (kt[j + 1] - kt[j])
        if a < 0 or a > 1:
            return self.P[0 if a < 0 else -1], torch.zeros_like(v)
        return self.P[j] + (t - kt[j]) * v, v

    def open_at(self, t):
        """The segments open at time t: the open segments and the valves open then."""
        out = set(self.open)
        if self.period:
            t = t % self.period
        for segs, times, state in self.valves:
            if state[max(0, int(np.searchsorted(times, t, side='right')) - 1)]:
                out |= segs
        return out

    def _points(self, P, u_w, u_l):
        """Points per segment (n, k, 2) from nodes P with weights u_w (curve) and u_l
        (chord), the chords (open segments and valves) straight."""
        curve = torch.einsum('kc,ncd->nkd', u_w, P[self.ctrl])
        chord = torch.einsum('kc,ncd->nkd', u_l, P[self.ctrl[:, 1:3]])
        return torch.where(self._chord[:, None, None], chord, curve)

    def _weights(self, u, seg):
        """Each point's weights on its segment's four control points and their
        u-derivatives, (m, 4) each: Catmull-Rom, or linear on a chord."""
        z, o = torch.zeros_like(u), torch.ones_like(u)
        c = self._chord[seg][:, None]
        return (torch.where(c, torch.stack([z, 1 - u, u, z], -1), catmull_rom(u)),
                torch.where(c, torch.stack([z, -o, o, z], -1), catmull_rom_d(u)))

    def polygon(self, t):
        """The closed curve at time t, as a polygon (n * per_segment, 2)."""
        P, _ = self.nodes(t)
        return self._points(P, self.Wp, self.lin).reshape(-1, 2)

    def _by_time(self, x, t, fn):
        if t is None or not torch.is_tensor(t):
            return fn(x, self.polygon(0.0 if t is None else float(t)))
        out = torch.empty(x.shape[0], dtype=torch.float64, device=x.device)
        ts, inv = torch.unique(t, return_inverse=True)
        for k, tk in enumerate(ts.tolist()):
            sel = inv == k
            out[sel] = fn(x[sel], self.polygon(tk)).double()
        return out

    @staticmethod
    def _inside(x, poly):
        a, b = poly, torch.roll(poly, -1, 0)
        px, pz = x[:, :1], x[:, 1:]
        cross = (a[:, 1] > pz) != (b[:, 1] > pz)
        xc = a[:, 0] + (b[:, 0] - a[:, 0]) * (pz - a[:, 1]) / torch.where(
            b[:, 1] != a[:, 1], b[:, 1] - a[:, 1], 1.0)
        return ((cross & (px < xc)).sum(1) % 2 == 1)

    @staticmethod
    def _distance(x, poly):
        a, b = poly, torch.roll(poly, -1, 0)
        ab = b - a
        s = (((x[:, None] - a) * ab).sum(-1) / (ab * ab).sum(-1)).clamp(0, 1)
        return (x[:, None] - (a + s[..., None] * ab)).norm(dim=-1).min(1).values

    def inside(self, x, t=None):
        return self._by_time(x, t, self._inside).bool()

    def level(self, x, t=None):
        def fn(x, poly):
            d = self._distance(x, poly)
            return torch.where(self._inside(x, poly), -d, d)
        return self._by_time(x, t, fn)

    def bounds(self):
        ts = np.linspace(0, self.window, 101)
        P = torch.cat([self.polygon(float(t)) for t in ts])
        return P.min(0).values.tolist(), P.max(0).values.tolist()

    def area(self, t):
        p = self.polygon(t)
        q = torch.roll(p, -1, 0)
        return float(0.5 * (p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]).sum())

    def wall(self, spacing, t):
        """Points about `spacing` apart, equal in arc length along the wall (the
        segments not open at t), at time t: x (m, 2), outward normals, lengths
        dl (m,), the wall's velocity (m, 2)."""
        P, V = self.nodes(t)
        k = 64
        u = torch.arange(k + 1, dtype=torch.float64, device=self.dev) / k
        is_open = self.open_at(t)
        segs = [i for i in range(self.n) if i not in is_open]
        # Walk the wall from the segment after an open one (one wall run when one
        # segment is open).
        start = (max(is_open) + 1) % self.n if is_open else 0
        segs = sorted(segs, key=lambda i: (i - start) % self.n)
        st = torch.tensor(segs, device=self.dev)
        W = self._weights(u.repeat(len(segs)), st.repeat_interleave(k + 1))[0]
        pts = torch.einsum('skc,scd->skd', W.reshape(len(segs), k + 1, 4),
                           P[self.ctrl[st]])                                    # (s, k + 1, 2)
        seg_len = (pts[:, 1:] - pts[:, :-1]).norm(dim=-1)                    # (s, k)
        cum = torch.cat([torch.zeros(1, dtype=torch.float64, device=self.dev),
                         seg_len.reshape(-1).cumsum(0)])
        L = float(cum[-1])
        m = max(1, math.ceil(L / spacing))
        s = (torch.arange(m, dtype=torch.float64, device=self.dev) + 0.5) * (L / m)
        j = torch.clamp(torch.searchsorted(cum, s) - 1, 0, seg_len.numel() - 1)
        frac = (s - cum[j]) / seg_len.reshape(-1)[j]
        si, ui = j // k, (j % k + frac) / k
        ctrl = self.ctrl[st[si]]                                            # (m, 4)
        w, wd = self._weights(ui, st[si])
        x = (w[..., None] * P[ctrl]).sum(1)
        tan = (wd[..., None] * P[ctrl]).sum(1)
        vel = (w[..., None] * V[ctrl]).sum(1)
        tan = tan / tan.norm(dim=1, keepdim=True)
        sign = 1.0 if self.area(t) > 0 else -1.0                             # counter-clockwise: right
        nrm = sign * torch.stack([tan[:, 1], -tan[:, 0]], 1)
        return x, nrm, torch.full((m,), L / m, dtype=torch.float64, device=self.dev), vel


# ---------------------------------------------------------------------------
# Readings.
# ---------------------------------------------------------------------------

def background(data, gates=4, beams=4, smooth=8):
    """The colour flow's background (noise and clutter residue) per gate: its
    power N (gates,) and lag-one correlation c (gates,), complex, and the
    effective number of independent pairs M of a gates x beams block.

    The clutter filter shapes the noise, so the background is correlated: c is
    about -0.19 (phase pi, read as +-V) below 4 cm and up to +0.3 (phase 0)
    near the probe, where clutter residue dominates. Per gate, over all frames
    and beams: N is the mean power of the samples below 3 N (iterated from the
    20th percentile; the background's power is its lowest peak), c = sum r1 /
    sum r0 over the samples below N, both smoothed over +-smooth gates. M:
    E R0^2 / E |R1 - c N|^2 over the background-dominated blocks (block power
    R0 below 1.25 N, below 4 cm, where the background is noise), the spread of
    a block's R1 about its expectation."""
    r0, r1 = data['r0'], data['r1']
    G = r0.shape[1]
    N, c = np.zeros(G), np.zeros(G, complex)
    for g in range(G):
        p = r0[:, g].ravel()
        n = np.percentile(p, 20)
        for _ in range(20):
            n_new = p[p < 3 * n].mean()
            if abs(n_new - n) < 1e-4 * n:
                break
            n = n_new
        N[g] = n
        low = p < n
        c[g] = r1[:, g].ravel()[low].sum() / p[low].sum()
    k = np.ones(2 * smooth + 1) / (2 * smooth + 1)
    pad = lambda v: np.pad(v, smooth, mode='edge')  # noqa: E731
    N = np.convolve(pad(N), k, 'valid')
    c = np.convolve(pad(c.real), k, 'valid') + 1j * np.convolve(pad(c.imag), k, 'valid')
    R, A = G // gates * gates, r0.shape[2] // beams * beams
    blk = lambda a: a[:, :R, :A].reshape(-1, R // gates, gates, A // beams, beams).mean((2, 4))  # noqa: E731
    R0, R1 = blk(r0), blk(r1)
    Nb, cb = N[:R].reshape(-1, gates).mean(1), c[:R].reshape(-1, gates).mean(1)
    deep = data['ranges'][:R].reshape(-1, gates).mean(1) > 0.04
    sel = (R0 < 1.25 * Nb[:, None]) & deep[:, None]
    M = float((R0[sel] ** 2).mean() / (np.abs(R1 - cb[:, None] * Nb[:, None]) ** 2)[sel].mean())
    return N, c, M


def readings(data, contour, frames, t0, dev, dtype, gates=4, beams=4, rho_min=0.3,
             sigma_min=0.02, pairs=None, window=None, loss='chord', weights='kasai', times=None):
    """Block-averaged readings inside the contour in the given frames: a
    doppler2d.Readings (one channel, aliased at V) and per reading its frame,
    coherence and power. A frame's time (10 ms) is (its time - t0) * 100, or
    times[frame] (a supercycle's phases).

    weights 'kasai': blocks of coherence rho = |R1| / R0 below rho_min are
    lost; the reading is V arg(R1) / pi with Kasai's sigma for N pairs.
    'background': no cut. The background's expected correlation (background())
    is removed first, R1s = R1 - c N, and the coherence is that of what is left,
    with the bias of R1's spread removed: rho_s^2 = (|R1s|^2 - R0^2 / M) /
    R0^2, at least 0. The reading is V arg(R1s) / pi, sigma Kasai's with rho_s
    (the same scale as 'kasai' where the background is negligible); a block
    with rho_s = 0 carries no information and is left out."""
    V = data['vnyq']
    N = pairs or data['pairs']
    R, A = data['r0'].shape[1:]
    R, A = R // gates * gates, A // beams * beams
    if weights == 'background':
        Ng, cg, M = background(data, gates, beams)
        Nb, cb = Ng[:R].reshape(-1, gates).mean(1)[:, None], cg[:R].reshape(-1, gates).mean(1)[:, None]
    rr = data['ranges'][:R].reshape(-1, gates).mean(1)
    aa = data['angles'][:A].reshape(-1, beams).mean(1)
    rg, ag = np.meshgrid(rr, aa, indexing='ij')
    x = np.stack([data['apex'][0] + rg * np.sin(ag), data['apex'][1] + rg * np.cos(ag)], -1) * 100
    n = -np.stack([np.sin(ag), np.cos(ag)], -1)
    f64 = dict(dtype=torch.float64, device=dev)
    xs = torch.tensor(x.reshape(-1, 2), **f64)
    nn = torch.tensor(n.reshape(-1, 2), **f64)
    out = dict(x=[], t=[], n=[], y=[], w=[], frame=[], rho=[], power=[])
    for k in frames:
        t = (data['t'][k] - t0) * 100 if times is None else times[k]
        r1 = data['r1'][k, :R, :A].reshape(R // gates, gates, A // beams, beams).mean((1, 3))
        r0 = data['r0'][k, :R, :A].reshape(R // gates, gates, A // beams, beams).mean((1, 3))
        if weights == 'background':
            r1 = r1 - cb * Nb
            rho = np.sqrt(np.maximum(np.abs(r1) ** 2 - r0 ** 2 / M, 0.0)) / np.maximum(r0, 1e-30)
            informative = (rho > 0).reshape(-1)
        else:
            rho = np.abs(r1) / np.maximum(r0, 1e-30)
            informative = (rho >= rho_min).reshape(-1)
        y = V * np.angle(r1) / np.pi
        sig = V / np.pi * np.sqrt((1 - np.minimum(rho, 0.999) ** 2) / (2 * N * np.maximum(rho, 1e-6) ** 2))
        sig = np.maximum(sig, sigma_min)
        ins = contour.inside(xs, torch.full((xs.shape[0],), t, **f64)).cpu().numpy()
        keep = ins & informative
        m = int(keep.sum())
        out['x'].append(xs[torch.tensor(keep, device=dev)])
        out['n'].append(nn[torch.tensor(keep, device=dev)])
        out['t'].append(torch.full((m,), t, **f64))
        out['y'].append(y.reshape(-1)[keep])
        out['w'].append(1 / sig.reshape(-1)[keep])
        out['frame'].append(np.full(m, k))
        out['rho'].append(rho.reshape(-1)[keep])
        out['power'].append(r0.reshape(-1)[keep])
        out.setdefault('inside', []).append(int(ins.sum()))
    cat = lambda v: torch.cat(v) if torch.is_tensor(v[0]) else torch.tensor(np.concatenate(v), **f64)  # noqa: E731,E501
    rd = d2.Readings(cat(out['x']), cat(out['t']), cat(out['n']), cat(out['y'])[:, None],
                     cat(out['w'])[:, None], [V], dtype, loss)
    info = dict(frame=np.concatenate(out['frame']), rho=np.concatenate(out['rho']),
                power=np.concatenate(out['power']), inside=out['inside'])
    return rd, info


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--h5', required=True)
    ap.add_argument('--scene', required=True)
    ap.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--dtype', choices=('float32', 'float64'), default='float32')
    ap.add_argument('--out', default='invivo')
    ap.add_argument('--beat', type=int, default=0,
                    help='fit the frames between R peaks beat and beat + 1 (-1: all frames)')
    ap.add_argument('--supercycle', action='store_true',
                    help='fold every frame into one periodic cycle (phase_anchors, supercycle): '
                         'periodic time, the beats\' contours averaged; --beat is ignored')
    ap.add_argument('--h', type=float, default=0.2, help='cell size (cm), the fine level')
    ap.add_argument('--ht', type=float, default=0.6, help='time cell (10 ms), the fine level')
    ap.add_argument('--ladder', type=d2.ladder_arg, nargs='+', default=[(2, 2)], metavar='S:T',
                    help="the coarse levels, coarsest first: each's space and time factors "
                         'over the fine level')
    ap.add_argument('--multiple', type=d2.ladder_arg, default=None, metavar='S:T',
                    help="round the fine level's counts up to multiples of these")
    ap.add_argument('--e-frames', type=int, nargs='+', default=[15, 16, 17, 34, 35, 36],
                    help='the E-wave frames, where the readings alias')
    ap.add_argument('--lam', type=float, nargs='+', default=[1e5])
    ap.add_argument('--mu', type=float, nargs='+', default=[1e5])
    ap.add_argument('--wall', choices=('no-penetration', 'no-slip'), default='no-penetration')
    ap.add_argument('--physics-reach', type=float, default=0.0)
    ap.add_argument('--matched-quadrature', action='store_true',
                    help='coarser levels: as many physics points per cm and ms as the '
                    'finest (doppler2d.physics)')
    ap.add_argument('--slab-thickness', type=float, default=0.0,
                    help='a thick slice (doppler2d.Slab): this thickness across the plane (cm), '
                         'open faces, fields u_x, u_y, u_z, p; 0: 2D')
    ap.add_argument('--slab-cells', type=int, default=2, help="the slab's cells across")
    ap.add_argument('--lam-mass', type=float, default=None,
                    help="the mass rows' weight (default: lam, the momentum rows')")
    ap.add_argument('--slab-through-weight', type=float, default=0.0,
                    help="a slab's penalty weight on flow through the plane, u_y, on the scale "
                         "of --lam (doppler2d.through_rows); 0: none, larger: more in-plane")
    ap.add_argument('--slab-shear', type=float, default=0.0,
                    help="a slab's penalty on the in-plane velocity's variation across the "
                         'thickness, as a velocity scale k in m/s (doppler2d.shear_rows); 0: none')
    ap.add_argument('--source', action='store_true',
                    help='the source s (below) even at --source-weight 0: only its smoothness '
                         'penalized')
    ap.add_argument('--source-weight', type=float, default=0.0,
                    help='a source s in the mass rows (div u = s, out-of-plane flow), its size '
                         'penalized at this weight relative to the mass rows (doppler2d.source_rows); '
                         '0: none, unless --source')
    ap.add_argument('--source-length', type=float, default=1.0,
                    help="the source's smoothness length (cm)")
    ap.add_argument('--source-time', type=float, default=4.29,
                    help="the source's smoothness time (10 ms)")
    ap.add_argument('--nu', type=float, default=d2.NU_BLOOD, help='cm^2 per 10 ms')
    ap.add_argument('--gates', type=int, default=4, help='gates per block')
    ap.add_argument('--beams', type=int, default=4, help='beams per block')
    ap.add_argument('--rho-min', type=float, default=0.3, help="--weights kasai's coherence cut")
    ap.add_argument('--weights', choices=('kasai', 'background'), default='kasai',
                    help="the readings' weights (readings): kasai, with the coherence cut; "
                         'background, with the background correlation removed and no cut')
    ap.add_argument('--sigma-min', type=float, default=0.02, help='m/s')
    ap.add_argument('--loss', choices=('chord', 'wrap'), default='chord',
                    help="the readings' rows (doppler2d.doppler_rows)")
    ap.add_argument('--holdout', type=int, nargs=2, default=None, metavar=('K', 'J'))
    ap.add_argument('--thin', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--cg-max', type=int, default=100)
    ap.add_argument('--forcing', type=float, default=0.1)
    ap.add_argument('--rtol', type=float, default=3e-3)
    ap.add_argument('--steps', type=int, default=12)
    ap.add_argument('--direct-max', type=int, default=0,
                    help='levels with at most this many unknowns: the assembled matrix as '
                         'preconditioner (doppler2d.Direct); 0: none')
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

    data = load(args.h5, args.scene)
    peaks = r_peaks(data['ecg_t'], data['ecg'])
    ft = data['t']
    times, sc = None, None
    if args.supercycle:
        sc = supercycle(data, peaks)
        frames, t0, T = list(range(len(ft))), 0.0, sc['Tc'] * 100
        times = {k: float(unwrapped_phase(sc['anchors'], ft[k]) % sc['Tc']) * 100 for k in frames}
        contour = Contour(sc['kf_t'], sc['kf_nodes'], data['open_segments'], 0.0, T, dev,
                          valves=sc['valves'], period=T)
        ev = sc['events'] or {}
        log(f'supercycle: Tc {1000 * sc["Tc"]:.0f} ms, anchored at '
            + ('the valve events, in the cycle ' + ', '.join(f'{k} {1000 * v:.0f} ms'
                                                             for k, v in ev.items())
               if ev else 'the R peaks')
            + f'; anchors {np.round(sc["anchors"][0], 3).tolist()} s; contour from '
            f'{len(sc["kf_t"])} keyframes, beats per keyframe {sc["cover"].min()}..'
            f'{sc["cover"].max()}; frame phases (ms) '
            + ' '.join(f'{10 * times[k]:.0f}' for k in frames))
    else:
        if args.beat < 0:
            frames = list(range(len(ft)))
        else:
            a, b = peaks[args.beat], peaks[args.beat + 1]
            frames = [k for k in range(len(ft)) if a <= ft[k] <= b]
        t0 = ft[frames[0]]
        T = (ft[frames[-1]] - t0) * 100
        contour = Contour(data['kf_t'], data['kf_nodes'], data['open_segments'], t0, T, dev,
                          valves=data['valves'])
    rd, info = readings(data, contour, frames, t0, dev, dtype, args.gates, args.beams,
                        args.rho_min, args.sigma_min, loss=args.loss, weights=args.weights,
                        times=times)
    if args.weights == 'background':
        Ng, cg, M = background(data, args.gates, args.beams)
        g = np.searchsorted(data['ranges'], [d for d in (0.01, 0.02, 0.04, 0.06, 0.08)
                                             if d <= data['ranges'][-1]])
        log(f'background (noise and clutter residue): M {M:.1f} independent pairs per block; at '
            + ', '.join(f'{100 * data["ranges"][i]:.0f} cm power {10 * np.log10(Ng[i]):.1f} dB, '
                        f'correlation {cg[i].real:+.2f}{cg[i].imag:+.2f}i' for i in g))
    if args.holdout:
        K, J = args.holdout
        rd.held = torch.tensor(np.isin(info['frame'], [f for i, f in enumerate(frames)
                                                         if i % K == J]), device=dev)
    sig = 1 / rd.w[:, 0].double()
    log(f'R peaks {np.round(peaks, 3).tolist()} s; frames {frames[0]}..{frames[-1]} '
        f'({len(frames)}, {ft[frames[0]]:.3f}..{ft[frames[-1]]:.3f} s, T = {10 * T:.0f} ms)')
    log(f'readings: {rd.x.shape[0]} ({rd.x.shape[0] / len(frames):.0f} per frame; of the blocks '
        f'inside the contour {rd.x.shape[0] / sum(info["inside"]):.1%} kept), sigma percentiles '
        f'10/50/90 {np.percentile(sig.cpu().numpy(), [10, 50, 90]).round(3).tolist()} m/s, '
        f'|y| > 0.9 V {(rd.y.abs() > 0.9 * data["vnyq"]).double().mean():.1%}'
        + (f'; {int(rd.held.sum())} held out' if args.holdout else ''))
    lo, hi = contour.bounds()
    log(f'cavity: box x {lo[0]:.2f}..{hi[0]:.2f}, z {lo[1]:.2f}..{hi[1]:.2f} cm; area '
        f'{min(contour.area(t) for t in np.linspace(0, T, 50)):.1f}..'
        f'{max(contour.area(t) for t in np.linspace(0, T, 50)):.1f} cm^2 (signed)')

    dom = d2.Slab(contour, args.slab_thickness, args.slab_cells) if args.slab_thickness \
        else contour
    args.source = args.source or args.source_weight > 0
    assert not (args.slab_thickness and args.source), 'a slab or a source, not both'
    if args.slab_thickness:
        rd.lift()
    spaces = d2.levels(dom, args.h, args.ht, T, dev, dtype, args.ladder, args.multiple,
                       periodic=args.supercycle)
    e_wave = torch.tensor(np.isin(info['frame'], args.e_frames), device=dev)[~rd.held]

    def wraps(sp, c):
        """The fit's wrap per fitted reading, round((u . n - y) / 2V): the shares
        of -1 and +1, in the E-wave frames and in all."""
        k = torch.round((rd.radial(sp, c) - rd.y).double() / (2 * rd.V))[~rd.held, 0]
        return {where: {str(j): float((k[sel] == j).double().mean()) for j in (-1, 1)}
                for where, sel in (('E', e_wave), ('all', torch.ones_like(e_wave)))}
    if args.thin:
        rd.fine = math.prod(spaces[-1].shape)
    log('levels: ' + '; '.join(f'{sp.shape} cells, h {sp.h:.3g} cm, ht {10 * sp.ht:.3g} ms'
                               for sp in spaces))
    report = dict(args=vars(args), frames=frames, t0=float(t0), T=T, peaks=peaks.tolist(),
                  readings=int(rd.x.shape[0]), runs={})
    if sc is not None:
        report['supercycle'] = dict(Tc=sc['Tc'], anchors=[a.tolist() for a in sc['anchors']],
                                    events=sc['events'], kf_t=sc['kf_t'].tolist(),
                                    kf_nodes=sc['kf_nodes'].tolist(), cover=sc['cover'].tolist(),
                                    valves=sc['valves'], phase=[times[k] for k in frames])
    for lam in args.lam:
        for mu in args.mu:
            name = f'lam {lam:g}, mu {mu:g}'
            log(name)

            src = args.source
            fine = spaces[-1] if args.matched_quadrature else None

            def blocks(sp):
                out = [rd.block(sp),
                       d2.physics(sp, dom, d2.second_order(args.nu, lam, sp.axes, source=src,
                                                           lam_mass=args.lam_mass),
                                  args.physics_reach, fine),
                       d2.wall(sp, dom, mu, args.wall)]
                if src:
                    out.append(d2.source(sp, contour, lam, args.source_weight, args.source_length,
                                         args.source_time, args.physics_reach, fine))
                if args.slab_thickness and args.slab_shear:
                    out.append(d2.shear(sp, dom, lam, args.slab_shear, args.physics_reach, fine))
                if args.slab_thickness and args.slab_through_weight:
                    out.append(d2.through(sp, dom, args.slab_through_weight, args.physics_reach,
                                          fine))
                return out
            tic = time.perf_counter()
            lv = d2.solve(spaces, blocks, spaces[-1].D + 1 + src, 1, log, **gn)
            seconds = time.perf_counter() - tic
            sp, c = lv[-1]['sp'], lv[-1]['c']
            chi2 = rd.chi2(lv[-1]['prob'].blocks[0], c)
            per_level = [wraps(L['sp'], L['c']) for L in lv]
            for L, w in zip(lv, per_level):
                log(f'   after {L["sp"].shape}: wrap -1/+1 in the E-wave frames '
                    f'{w["E"]["-1"]:.2%}/{w["E"]["1"]:.2%}, in all {w["all"]["-1"]:.2%}/'
                    f'{w["all"]["1"]:.2%}')
            parts = [float(0.5 * b.sqnorm(c)[0]) for b in lv[-1]['prob'].blocks]
            objective = float(ns.Problem.objective(lv[-1]['prob'], c)[0])
            extra = (['source'] if src else []) + (['shear'] if args.slab_thickness and args.slab_shear
                                                     else []) \
                + (['through'] if args.slab_thickness and args.slab_through_weight else [])
            log(f'   objective {objective:.1f} = data {parts[0]:.1f} + physics {parts[1]:.1f} + '
                f'wall {parts[2]:.1f}' + ''.join(f' + {n} {v:.1f}' for n, v in zip(extra, parts[3:])))
            held = rd.held_chi2(sp, c)
            sizes = [dict(rows=[b.iv.shape[0] for b in L['prob'].blocks]) for L in lv]
            log(f'   chi2/n {chi2[0]:.3f}' + (f', held-out frames {held[0]:.3f}' if held else '')
                + f'; {seconds:.0f} s; rows per level (data, physics, wall) '
                + '; '.join(str(s['rows']) for s in sizes))
            if args.slab_thickness:     # at the readings' points
                oop = d2.out_of_plane(sp, rd.x[:, [0, 2]], rd.t, c)
                log('   out of plane at the readings (rms, m/s; gradients per 10 ms): u_y '
                    f'{oop["uy"][0]:.4f} at the plane, {oop["uy_faces"][0]:.4f} at the faces; '
                    f'in-plane u {oop["u"][0]:.4f}; -du_y/dy {oop["s"][0]:.4f} against the '
                    f'in-plane gradient {oop["grad"][0]:.4f}')
            report['runs'][name] = dict(chi2=chi2, held=held, lam=lam, mu=mu, seconds=seconds,
                                        objective=objective, parts=parts, wraps=per_level,
                                        levels=sizes,
                                        out_of_plane=oop if args.slab_thickness else None,
                                        cg=[sum(h['cg'] for h in L['history'][1:]) for L in lv])
            torch.save(dict(c=c.cpu(), lo=[float(v) for v in sp.lo], cells=list(sp.shape[:-1]),
                            h=list(sp.hs), nt=int(sp.nt), T=float(sp.T), axes=sp.axes,
                            periodic=sp.periodic),
                       os.path.join(args.out, name.replace(', ', '_').replace(' ', '-') + '.pt'))
            with open(os.path.join(args.out, 'report.json'), 'w') as fh:
                json.dump(report, fh, indent=1)


if __name__ == '__main__':
    main()
