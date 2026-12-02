"""Pilot-3 state evidence for whole episodes, extracted once on the native state clock.

On top of the base track (track.py) this adds sustained micro-oscillation below the base deadband,
oscillation riding on travel, speed troughs for stop-go density and state-clock fault statistics.
All evidence is kept as [start_s, end_s) intervals per arm so any episode or subtask window can be
scored later from the same extraction (window.py). Thresholds are tuned on 0.015 rad arm joints
and scale with each part's noise floor.
"""

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks

from .track import _cycle_evidence, _supported_reversals, _uncertain_samples, state_track

# Arm-joint thresholds (rad, rad/s) at the 0.015 rad noise floor; other floors scale them.
FLOOR = 0.015  # base resolvable reversal amplitude
MICRO_FLOOR = 0.006  # sustained small oscillation, below the base deadband
QUASI_STATIC = 0.25  # micro oscillation counts only while the <2 Hz joint speed is below this
TRAVEL_FLOOR = 0.030  # leg amplitude of oscillation riding on travel (high-passed joint signal)
TRAVEL_LEGS = 6  # consecutive equal-amplitude half cycles (three full cycles)
SUPPORT_S = 0.5  # minimum continuous run of oscillation evidence for a grade cap
STOPGO_K = 4  # qualifying speed troughs within STOPGO_SPAN_S
STOPGO_SPAN_S = 6.0
CAP_SHARE = 0.08  # cap the grade at 3 when evidence covers this share of observed time
TROUGH_S = 0.5  # evidence time credited to each speed trough inside a frequent stop-go cluster
TROUGH_PEAK = (
    0.15  # both speed peaks around a trough must reach this; slower creeping is not stop-go
)
DISC_GUARD_S = 0.3  # speed troughs this close to an isolated state jump are not counted
FAST_GATE = 1.5  # oscillation during faster <2 Hz arm travel stays diagnostic only
SPEED_HZ = 10  # rate of the stored <2 Hz arm speed track used for gating
# State-clock faults. Share of travelling frames stepping against the local direction above which
# the clock is unreliable (samples out of order or mistimed): bad data, no grade.
TIMING_JITTER = 0.10
BACKSTEP_TRAVEL = 0.2  # travelling = 7-frame mean speed above this
MIN_TRAVEL_FRAMES = 40
JITTER_CONTEXT_S = 3.0  # the clock check pools frames this far around the window
SAWTOOTH_AC = -0.25  # frame-to-frame sawtooth: lag-1 detrended step autocorrelation at most this
# Detrended step energy / step energy at which (with the sawtooth sign) the clock is irregular:
# still graded and flagged, but all evidence of the episode comes from positions low-passed at
# IRREG_LOWPASS_HZ. Hold-then-catch-up updates are irregular at IRREG_HIGH with any non-positive
# autocorrelation (physical motion gives a positive one).
IRREG_MODERATE = 0.08
IRREG_HIGH = 0.25
IRREG_LOWPASS_HZ = 5.0
# LingYu records ~30 Hz joint updates on a 45 Hz clock: rows repeat inside motion.
DESTAGGER = True

MIN_HZ, MAX_HZ = 2.5, 8.0  # band of oscillation riding on travel


def destagger(q, max_hold=2):
    """Replace short exact repeats of a moving joint (stale bus rows) by linear interpolation.

    A run of 1-2 identical rows counts as stale only when the joint changes immediately before and
    after it; longer constant stretches are genuine holds and stay untouched. Assumes uniform row
    spacing.
    """
    q = np.array(q, dtype=float, copy=True)
    n = len(q)
    if n < 5:
        return q
    d = np.diff(q, axis=0)
    z = d == 0
    # one stale row i (q[i]==q[i-1]) between changes d[i-2] and d[i]
    one = np.zeros_like(z)
    one[1:-1] = z[1:-1] & ~z[:-2] & ~z[2:]
    i, j = np.nonzero(one)
    rows = i + 1
    q[rows, j] = 0.5 * (q[rows - 1, j] + q[rows + 1, j])
    if max_hold >= 2:
        two = np.zeros_like(z)
        two[1:-2] = z[1:-2] & z[2:-1] & ~z[:-3] & ~z[3:]
        i, j = np.nonzero(two)
        r0 = i + 1
        a, b = q[r0 - 1, j], q[r0 + 2, j]
        q[r0, j] = a + (b - a) / 3
        q[r0 + 1, j] = a + 2 * (b - a) / 3
    return q


def _runs(t, ok, fps):
    idx = np.flatnonzero(ok)
    if not len(idx):
        return []
    cut = (np.diff(idx) != 1) | (np.diff(t[idx]) > 1.6 / fps)
    return [r for r in np.split(idx, np.flatnonzero(cut) + 1) if len(r)]


def _intervals(t, flags, fps, joint=None):
    """Contiguous True samples -> [start, end) with end extended by one sample period."""
    out = []
    hit = np.flatnonzero(flags)
    if not len(hit):
        return out
    for seq in np.split(hit, np.flatnonzero(np.diff(hit) > 1) + 1):
        item = [float(t[seq[0]]), float(t[seq[-1]] + 1 / fps)]
        if joint is not None:
            vals, counts = np.unique(joint[seq], return_counts=True)
            item.append(int(vals[counts.argmax()]))
        out.append(item)
    return out


def _lowpass_speed(tt, q, fps, hz=2.0):
    if len(tt) < 16:
        return np.full(len(tt), np.inf)
    b, a = butter(2, hz / (fps / 2))
    ql = filtfilt(b, a, q, axis=0, padlen=min(len(q) - 1, 12))
    return np.linalg.norm(np.gradient(ql, 1 / fps, axis=0), axis=1)


def micro_oscillation(t, q, ok, fps, floor=MICRO_FLOOR, quasi_static=QUASI_STATIC):
    """Supported >=3-leg in-band reversals above a reduced floor while the arm is near still."""
    out = []
    for r in _runs(t, ok, fps):
        if len(r) < 8:
            continue
        x = q[r] / floor
        good = np.flatnonzero(~_uncertain_samples(x))
        for part in np.split(good, np.flatnonzero(np.diff(good) != 1) + 1):
            if len(part) < 8:
                continue
            tt, xx = t[r][part], x[part]
            _, ch, amp, hz = _cycle_evidence(tt, xx, fps)
            sup = _supported_reversals(tt, xx, ch, hz)
            slow = _lowpass_speed(tt, q[r][part], fps)
            for a, b, j in _intervals(tt, sup, fps, ch):
                m = (tt >= a) & (tt < b) & sup
                travel = float(np.median(slow[m]))
                if quasi_static is not None and travel >= quasi_static:
                    continue
                out.append(
                    dict(
                        start_s=a,
                        end_s=b,
                        joint=j,
                        amplitude=float(np.max(amp[m]) * floor),
                        frequency_hz=float(np.median(hz[m])),
                        travel_speed=travel,
                    )
                )
    return out


def speed_troughs(t, q, ok, fps, floor=FLOOR):
    """Times of deep speed dips while the arm keeps travelling in one direction (base criteria)."""
    times = []
    for r in _runs(t, ok, fps):
        x = q[r] / floor
        tt = t[r]
        width = max(2, round(0.1 * fps))
        reach = max(2, round(0.25 * fps))
        if len(tt) < 2 * reach + width:
            continue
        velocity = (x[width:] - x[:-width]) / (tt[width:] - tt[:-width])[:, None]
        speed = np.linalg.norm(velocity, axis=1)
        valleys = find_peaks(-speed, distance=max(1, round(0.16 * fps)))[0]
        valleys = valleys[(valleys >= reach) & (valleys + reach < len(speed))]
        if not len(valleys):
            continue
        nb = np.lib.stride_tricks.sliding_window_view(speed, 2 * reach + 1)[valleys - reach]
        before = valleys - reach + nb[:, :reach].argmax(axis=1)
        after = valleys + 1 + nb[:, reach + 1 :].argmax(axis=1)
        weaker = np.minimum(speed[before], speed[after])
        depth = 1 - speed[valleys] / np.maximum(weaker, 1e-9)
        aligned = (
            np.sum(velocity[before] * velocity[after], axis=1) >= 0.8 * speed[before] * speed[after]
        )
        center = valleys + width // 2
        travelled = np.minimum(
            np.linalg.norm(x[center] - x[center - reach], axis=1),
            np.linalg.norm(x[center + reach] - x[center], axis=1),
        )
        keep = (weaker >= TROUGH_PEAK / FLOOR) & (depth >= 0.65) & aligned & (travelled >= 0.65)
        times += [float(tt[c]) for c in center[keep]]
    return sorted(times)


def backsteps(t, q, ok, fps, travel=BACKSTEP_TRAVEL, half=3):
    """Per-frame clock-fault evidence while travelling.

    Returns flags (travelling; single-frame step opposing the local direction) and, per travelling
    frame, the lag-1 product and energy of the detrended step and the energy of the step itself.
    Independent sample-time errors give a lag-1 step autocorrelation near -0.5; a physical
    oscillation below fps/4
    gives a positive one.
    """
    n = len(t)
    moving, back = np.zeros(n, bool), np.zeros(n, bool)
    lag1, energy, power = np.zeros(n), np.zeros(n), np.zeros(n)
    for r in _runs(t, ok, fps):
        d = np.diff(q[r], axis=0)
        if len(d) < 2 * half + 1:
            continue
        cs = np.vstack([np.zeros((1, d.shape[1])), np.cumsum(d, axis=0)])
        local = cs[2 * half + 1 :] - cs[: -2 * half - 1]
        step = d[half : len(d) - half]
        mv_ = np.linalg.norm(local, axis=1) / (2 * half + 1) * fps > travel
        idx = r[half + 1 : len(d) - half + 1]
        moving[idx] = mv_
        back[idx] = mv_ & (np.sum(step * local, axis=1) < 0)
        resid = step - local / (2 * half + 1)
        pair = mv_[1:] & mv_[:-1]
        lag1[idx[1:]] = np.where(pair, np.sum(resid[1:] * resid[:-1], axis=1), 0.0)
        energy[idx[1:]] = np.where(pair, np.sum(resid[1:] ** 2, axis=1), 0.0)
        power[idx[1:]] = np.where(pair, np.sum(step[1:] ** 2, axis=1), 0.0)
    return moving, back, lag1, energy, power


def _bin_counts(t, flags, t0, n, weights=None):
    i = np.floor((t[flags] - t0) * SPEED_HZ).astype(int)
    keep = (i >= 0) & (i < n)
    if weights is None:
        return np.bincount(i[keep], minlength=n).tolist()
    return [
        round(float(x), 9) for x in np.bincount(i[keep], weights=weights[flags][keep], minlength=n)
    ]


def detrended(q, fps, hz=MIN_HZ):
    """Zero-phase 2nd-order high-pass on joint positions (removes the travel trend)."""
    b, a = butter(2, hz / (fps / 2), btype="high")
    return filtfilt(b, a, q, axis=0, padlen=min(len(q) - 1, 3 * int(fps)))


def runs_of_cycles(t, y, fps, floor, min_legs=6, consistency=0.5, period_ratio=2.0):
    """Runs of alternating extrema of one joint passing the band, amplitude and stability tests."""
    max_hz = min(MAX_HZ, fps / 4)
    pk = find_peaks(y, prominence=floor)[0]
    tr = find_peaks(-y, prominence=floor)[0]
    ext = np.sort(np.r_[pk, tr])
    if len(ext) < min_legs + 1:
        return []
    kind = np.isin(ext, pk)
    out = []
    start = 0

    def flush(a, b):
        # ext[a..b] inclusive extrema; legs between consecutive extrema
        if b - a < min_legs:
            return
        e = ext[a : b + 1]
        legs = np.abs(np.diff(y[e]))
        half = np.diff(t[e])
        ok_band = (half >= 0.5 / max_hz - 0.5 / fps) & (half <= 0.5 / MIN_HZ + 0.5 / fps)
        good = ok_band & (legs >= floor)
        # take the longest stretch of good legs that is also amplitude and period consistent
        idx = np.flatnonzero(good)
        if not len(idx):
            return
        for seg in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
            if len(seg) < min_legs:
                continue
            L, H = legs[seg], half[seg]
            # slide to find maximal consistent sub-runs
            i = 0
            while i <= len(seg) - min_legs:
                j = i + min_legs
                while (
                    j <= len(seg)
                    and L[i:j].min() >= consistency * L[i:j].max()
                    and H[i:j].max() <= period_ratio * H[i:j].min()
                ):
                    j += 1
                j -= 1
                if j - i >= min_legs:
                    s0, s1 = seg[i], seg[j - 1]
                    out.append(
                        dict(
                            start_s=float(t[e[s0]]),
                            end_s=float(t[e[s1 + 1]]),
                            amplitude=float(np.median(L[i:j])),
                            frequency_hz=float(0.5 / np.median(H[i:j])),
                            legs=int(j - i),
                        )
                    )
                    i = j
                else:
                    i += 1

    for k in range(1, len(ext)):
        if kind[k] == kind[k - 1]:
            flush(start, k - 1)
            start = k
    flush(start, len(ext) - 1)
    return out


def travel_oscillation(t, q, ok, fps, floor=0.010, min_legs=6):
    """Per arm: list of oscillation runs (any joint) on valid contiguous data."""
    events = []
    for r in _runs(t, ok, fps):
        if len(r) < 2 * fps:
            continue
        y = detrended(q[r], fps)
        edge = int(round(0.25 * fps))  # filter edge effects
        for j in range(q.shape[1]):
            for ev in runs_of_cycles(t[r], y[:, j], fps, floor, min_legs=min_legs):
                if ev["start_s"] < t[r][edge] or ev["end_s"] > t[r][-edge]:
                    continue
                ev["joint"] = j
                events.append(ev)
    return events


def episode_evidence(t, arms, valid, fps, floors=None, unit="rad"):
    """Extract all per-arm evidence once for a whole episode.

    floors: per-part pilot-2 noise floor (same unit as positions). Pilot-3 thresholds keep the
    ratios tuned on 0.015 rad arm joints (micro 0.4x, travel 2x, quasi-static 16.7x per second).
    """
    ev, prep = {}, {}
    for side, q in arms.items():
        floor = (floors or {}).get(side, FLOOR)
        k = floor / FLOOR
        mask = valid[side] if isinstance(valid, dict) else valid
        good = np.flatnonzero(mask & np.isfinite(q).all(axis=1))
        cuts = (np.diff(good) != 1) | (np.diff(t[good]) > 1.6 / fps)
        blocks = np.split(good, np.flatnonzero(cuts) + 1)
        if DESTAGGER:
            q = q.copy()
            for block in blocks:
                if len(block) >= 5:
                    q[block] = destagger(q[block])
        clock = backsteps(t, q, mask & np.isfinite(q).all(axis=1), fps, travel=BACKSTEP_TRAVEL * k)
        prep[side] = (q, floor, k, mask, blocks, clock)
    # An irregular state clock makes frame-level evidence meaningless: extract everything from
    # low-passed positions.
    moving_n = sum(int(c[0].sum()) for *_, c in prep.values())
    energy_sum = sum(float(c[3].sum()) for *_, c in prep.values())
    irr = energy_sum / max(sum(float(c[4].sum()) for *_, c in prep.values()), 1e-12)
    ac = sum(float(c[2].sum()) for *_, c in prep.values()) / energy_sum if energy_sum > 0 else 0.0
    smoothed = moving_n >= MIN_TRAVEL_FRAMES and (
        (irr >= IRREG_MODERATE and ac <= SAWTOOTH_AC) or (irr >= IRREG_HIGH and ac <= 0)
    )
    for side, (q, floor, k, mask, blocks, (moving, back, lag1, energy, power)) in prep.items():
        if smoothed:
            q = q.copy()
            b, a = butter(2, min(IRREG_LOWPASS_HZ / (fps / 2), 0.99))
            for block in blocks:
                if len(block) >= 16:
                    q[block] = filtfilt(b, a, q[block], axis=0, padlen=min(len(block) - 1, 12))
        track = state_track(t, q, fps=fps, unit=unit, noise_floor=floor, valid=mask)
        speed = np.full(len(t), np.nan)
        good = np.flatnonzero(mask & np.isfinite(q).all(axis=1))
        cuts = (np.diff(good) != 1) | (np.diff(t[good]) > 1.6 / fps)
        for block in np.split(good, np.flatnonzero(cuts) + 1):
            if len(block) >= 16:
                speed[block] = _lowpass_speed(t[block], q[block], fps) / k
        grid = np.arange(t[0], t[-1], 1 / SPEED_HZ) if len(t) else np.array([])
        sp = np.interp(grid, t, np.nan_to_num(speed, nan=-1.0)) if len(grid) else grid
        nb = len(grid) + 1
        t0 = float(t[0]) if len(t) else 0.0
        ev[side] = dict(
            track=track,
            smoothed=bool(smoothed),
            travel_frames=_bin_counts(t, moving, t0, nb),
            back_frames=_bin_counts(t, back, t0, nb),
            step_lag1=_bin_counts(t, moving, t0, nb, lag1),
            step_energy=_bin_counts(t, moving, t0, nb, energy),
            step_power=_bin_counts(t, moving, t0, nb, power),
            micro=micro_oscillation(
                t, q, mask, fps, floor=MICRO_FLOOR * k, quasi_static=QUASI_STATIC * k
            ),
            troughs=speed_troughs(t, q, mask, fps, floor=floor),
            travel=travel_oscillation(
                t, q, mask, fps, floor=TRAVEL_FLOOR * k, min_legs=TRAVEL_LEGS
            ),
            speed_t0=float(t[0]) if len(t) else 0.0,
            speed=[round(float(x), 4) for x in sp],
        )
    return ev
