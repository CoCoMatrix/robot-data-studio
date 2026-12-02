"""Base state track of one physical part: fast reversals, repeated stop-go and isolated jumps.

Positions are divided by the per-channel noise floor (resolvable peak-to-trough amplitude), so every
threshold below is in noise-floor units. Rows are emitted on 0.5 s source-clock bins.
"""

import numpy as np
from scipy import ndimage
from scipy.signal import find_peaks

MIN_HZ = 2.5
MAX_HZ = 8.0
GRID_S = 0.5


def _uncertain_samples(x):
    """Mark isolated jumps across quiet neighbours and single-tick jump-and-return."""
    bad = np.zeros(len(x), dtype=bool)
    if len(x) < 4:
        return bad
    delta = np.diff(x, axis=0)
    size = np.abs(delta)
    # Requiring two quiet sides avoids turning a continuously moving arm into missing data.
    middle = size[1:-1]
    step = (middle > 5) & (size[:-2] < 0.12 * middle) & (size[2:] < 0.12 * middle)
    bad[2:-1] |= step.any(axis=1)
    impulse = (size[:-1] > 5) & (size[1:] > 5) & (np.abs(delta[:-1] + delta[1:]) < 1)
    bad[1:-1] |= impulse.any(axis=1)
    return bad


def _cycle_evidence(t, x, fs):
    """Assign severity only where at least 3 consecutive rapid alternating legs exist."""
    n = len(t)
    severity = np.zeros(n)
    channel = np.full(n, -1, dtype=int)
    ratio = np.zeros(n)
    frequency = np.zeros(n)
    max_hz = min(MAX_HZ, fs / 4)
    for j, y in enumerate(x.T):
        peaks = find_peaks(y, prominence=1)[0]
        troughs = find_peaks(-y, prominence=1)[0]
        turns = np.sort(np.r_[peaks, troughs])
        if len(turns) < 4:
            continue
        windows = np.lib.stride_tricks.sliding_window_view(turns, 4)
        values = y[windows]
        legs = np.diff(values, axis=1)
        alternating = ((legs[:, :-1] * legs[:, 1:]) < 0).all(axis=1)
        dt = np.diff(t[windows], axis=1)
        # Use two full-cycle tests plus a bound on each half cycle to reject widely
        # separated turns and short spikes. Half a timestamp of tolerance is for sampling.
        periods = dt[:, :-1] + dt[:, 1:]
        in_band = ((periods >= 1 / max_hz - 1e-8) & (periods <= 1 / MIN_HZ + 1e-8)).all(axis=1)
        plausible_legs = (
            (dt >= 0.5 / max_hz - 0.5 / fs - 1e-8) & (dt <= 0.5 / MIN_HZ + 0.5 / fs + 1e-8)
        ).all(axis=1)
        amplitudes = np.abs(legs).min(axis=1)
        eligible = np.flatnonzero(alternating & in_band & plausible_legs & (amplitudes > 1))
        for i in eligible:
            a, b = int(windows[i, 0]), int(windows[i, -1])
            region = slice(a, b)  # support ends at the final extremum
            amp = float(amplitudes[i])
            take = amp > ratio[region]
            if not take.any():
                continue
            ratio[region][take] = amp
            severity[region][take] = min(1.0, (amp - 1.0) / 5.0)
            channel[region][take] = j
            frequency[region][take] = 1 / periods[i].mean()
    return severity, channel, ratio, frequency


def _supported_reversals(t, x, channel, hz):
    """Separate local joint wiggles during directed travel from sustained or recurring ones."""
    hit = np.flatnonzero(channel >= 0)
    keep = np.zeros(len(t), dtype=bool)
    if not len(hit):
        return keep
    runs = np.split(hit, np.flatnonzero(np.diff(hit) > 1) + 1)
    for k, run in enumerate(runs):
        a, b = run[0], run[-1] + 1
        path = np.linalg.norm(np.diff(x[a : b + 1], axis=0), axis=1).sum()
        net = np.linalg.norm(x[b] - x[a])
        cycles = np.dot(np.diff(t[a : b + 1]), hz[run])
        # Successive runs must have a resolved gap; one missing extremum is not a separate burst.
        gaps = []
        if k:
            gaps.append(t[a] - t[runs[k - 1][-1] + 1])
        if k + 1 < len(runs):
            gaps.append(t[runs[k + 1][0]] - t[b])
        repeated = any(0.15 <= gap <= 2.0 for gap in gaps)
        if cycles >= 3 or net <= 0.35 * path or repeated:
            keep[run] = True
    return keep


def _interrupted_travel(t, x, fs):
    """Find repeated speed troughs while the same part continues travelling in one direction."""
    burden = np.zeros(len(t))
    width = max(2, round(0.1 * fs))
    reach = max(2, round(0.25 * fs))
    if len(t) < 2 * reach + width:
        return burden
    velocity = (x[width:] - x[:-width]) / (t[width:] - t[:-width])[:, None]
    speed = np.linalg.norm(velocity, axis=1)
    # Require both material travel and strong deceleration, and exclude intentional reversals.
    valleys = find_peaks(-speed, distance=max(1, round(0.16 * fs)))[0]
    valleys = valleys[(valleys >= reach) & (valleys + reach < len(speed))]
    if not len(valleys):
        return burden
    neighborhoods = np.lib.stride_tricks.sliding_window_view(speed, 2 * reach + 1)[valleys - reach]
    before = valleys - reach + neighborhoods[:, :reach].argmax(axis=1)
    after = valleys + 1 + neighborhoods[:, reach + 1 :].argmax(axis=1)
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
    keep = (weaker >= 5) & (depth >= 0.65) & aligned & (travelled >= 0.65)
    center = center[keep]
    if len(center) < 3:
        return burden
    direction = velocity[before[keep]] + velocity[after[keep]]
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    depth = depth[keep]
    for j in range(2, len(center)):
        a, b, c = center[j - 2 : j + 1]
        if max(t[b] - t[a], t[c] - t[b]) > 1.5:
            continue
        dirs = direction[j - 2 : j + 1]
        if np.min(dirs @ dirs.T) < 0.8:
            continue
        # Attribute the roughness only to the measured run, keeping the score queryable at any cut.
        level = float(np.min(depth[j - 2 : j + 1]))
        burden[a : c + 1] = np.maximum(burden[a : c + 1], level)
    return burden


def _block(t, x, fps, floor):
    fs = 1 / np.median(np.diff(t)) if len(t) > 1 else fps
    max_hz = min(MAX_HZ, fs / 4)
    if len(t) < 4 or t[-1] - t[0] < 0.3 or max_hz <= MIN_HZ:
        for _ in t:
            yield ("insufficient", None, None, None, None, False, False)
        return
    # A part can move slowly, stop or maintain a grasp. Below the local movement
    # floor there is insufficient evidence for smoothness, not a perfect performance.
    width = max(3, 2 * int(round(0.15 * fs)) + 1)
    span = ndimage.maximum_filter1d(
        x, size=width, axis=0, mode="nearest"
    ) - ndimage.minimum_filter1d(x, size=width, axis=0, mode="nearest")
    active = (span >= 1).any(axis=1)
    severity, ch, amp, hz = _cycle_evidence(t, x, fs)
    supported = _supported_reversals(t, x, ch, hz)
    interruptions = _interrupted_travel(t, x, fs)
    for i in range(len(t)):
        stutter = bool(interruptions[i] > 0)
        weak = bool(ch[i] >= 0 and not supported[i])
        if supported[i]:
            j = int(ch[i])
            yield (
                "active",
                max(float(severity[i]), float(interruptions[i])),
                j,
                float(amp[i] * floor[j]),
                float(hz[i]),
                stutter,
                False,
            )
        elif active[i] or stutter:
            yield ("active", float(interruptions[i]), None, None, None, stutter, weak)
        else:
            yield ("hold", None, None, None, None, False, weak)


def state_track(pts, positions, *, fps, unit, noise_floor, valid=None):
    """Return timed state-only records, within 0.5 s episode-clock bins.

    positions: [T,D] positions in the same physical unit; angular series should be
    correctly unwrapped if periodic. noise_floor is the per-channel resolvable
    peak-to-trough amplitude (scalar or [D]), not a single-sample standard deviation.
    The caller supplies reliable sensor/unit calibration; no episode or subtask
    percentiles are used. valid is the frame-level upstream state mask for this part.
    """
    t = np.asarray(pts, dtype=float)
    x = np.asarray(positions, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    if t.ndim != 1 or x.ndim != 2 or x.shape[0] != len(t) or x.shape[1] == 0:
        raise ValueError("Expected pts[T] and positions[T,D]")
    if not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("State timestamps must be finite and strictly increasing")
    if not isinstance(unit, str) or not unit.strip() or not np.isfinite(fps) or fps <= 0:
        raise ValueError("Expected a physical unit and positive sampling rate")
    floor = np.broadcast_to(np.asarray(noise_floor, float), (x.shape[1],))
    if np.any(floor <= 0) or not np.isfinite(floor).all():
        raise ValueError("noise_floor must be positive and finite")
    ok = np.isfinite(x).all(axis=1)
    if valid is not None:
        mask = np.asarray(valid)
        if mask.shape != t.shape or mask.dtype != bool:
            raise ValueError("valid must be a per-frame boolean mask")
        ok &= mask
    if not len(t):
        return []
    dt = 1 / fps
    gaps = np.diff(t) > 1.6 * dt
    ends = np.r_[np.where(gaps, t[:-1] + dt, t[1:]), t[-1] + dt]
    x = x / floor
    records = [("invalid", None, None, None, None, False, False)] * len(t)
    good = np.flatnonzero(ok)
    # Consecutive observations only; never differentiate across a gap or invalid sample.
    cuts = (np.diff(good) != 1) | (np.diff(t[good]) > 1.6 * dt)
    for segment in np.split(good, np.flatnonzero(cuts) + 1):
        if not len(segment):
            continue
        bad = _uncertain_samples(x[segment])
        for i in segment[bad]:
            records[i] = ("suspect_feedback", None, None, None, None, False, False)
        good_section = segment[~bad]
        for part in np.split(good_section, np.flatnonzero(np.diff(good_section) != 1) + 1):
            if len(part):
                for i, item in zip(part, _block(t[part], x[part], fps, floor)):
                    records[i] = item
    result = []
    previous_key = None

    def add(start, end, datum):
        nonlocal previous_key
        status, burden, joint, amplitude, frequency, stutter, weak = datum
        while start < end:
            grid = int(np.floor(start / GRID_S))
            finish = min(float(end), (grid + 1) * GRID_S)
            key = (grid, datum)
            if previous_key == key and result[-1]["end_s"] == start:
                result[-1]["end_s"] = finish
            else:
                event = (
                    "repeated_fast_reversal"
                    if joint is not None
                    else "isolated_state_discontinuity"
                    if status == "suspect_feedback"
                    else None
                )
                row = dict(
                    start_s=float(start),
                    end_s=finish,
                    status=status,
                    severity=burden,
                    defects=[event] if event else [],
                )
                if stutter:
                    row["defects"].append("repeated_stop_go")
                if weak:
                    row["diagnostics"] = ["short_joint_reversal_during_travel"]
                if joint is not None:
                    row.update(
                        channel_index=joint,
                        min_reversal_amplitude=amplitude,
                        frequency_hz=frequency,
                        unit=unit,
                    )
                result.append(row)
                previous_key = key
            start = finish

    for i, record in enumerate(records):
        add(t[i], ends[i], record)
        if i < len(t) - 1 and gaps[i]:
            add(ends[i], t[i + 1], ("gap", None, None, None, None, False, False))
    return result
