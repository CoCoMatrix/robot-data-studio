"""Arm state of a cache segment item (.pt zip) on its native clock, and whole-subtask scoring.

A cache item stores 30 Hz label rows that hold the latest source sample (read without torch by
cache_item.load_state). The capture time of each row is the grid time minus its hold age (or the
stored source timestamp), and zero-order-hold repeats are removed.
"""

import numpy as np
from scipy.signal import butter, filtfilt

from ..cache_item import load_state
from .evidence import episode_evidence
from .rules import UNSCORED, removal_reasons, subtask_grade
from .window import _median_speed, evidence_breakdown, score_window

ARM_SLOTS = {"left": range(0, 7), "right": range(7, 14)}


def native_state(S):
    """Arm joint samples at their capture times, zero-order-hold repeats removed, uniform clock.

    S: dict of numpy arrays from load_state. Rows of the cache sit on a 30 Hz grid that holds the
    latest source sample; the capture time is the grid time minus the hold age (or the source
    timestamp).
    """
    vals = S["values"].astype(float)
    mask = S["mask"]
    sec = S["seconds"].astype(float)
    ok = S["row_valid"].astype(bool) if "row_valid" in S else np.ones(len(sec), bool)
    arm_cols = [s for slots in ARM_SLOTS.values() for s in slots if mask[:, s].any()]
    age = S.get("hold_age_s")
    if age is None and "hold_age_ns" in S:
        age = S["hold_age_ns"] * 1e-9
    if age is not None and age.ndim == 2:
        age = np.median(age[:, arm_cols], axis=1) if arm_cols else age[:, 0]
    if age is not None:
        src = sec - age
    elif "source_seconds" in S:
        src = S["source_seconds"].astype(float)
    else:
        src = sec
    rows = np.flatnonzero(ok)
    if len(rows) < 16:
        return None
    keep = rows[np.r_[True, np.diff(np.round(src[rows], 5)) > 0]]
    t = src[keep]
    if len(t) < 16:
        return None
    dt = float(np.median(np.diff(t)))
    if not dt > 0:
        return None
    grid = t[0] + np.arange(int(np.floor((t[-1] - t[0]) / dt + 1e-6)) + 1) * dt
    arms = {}
    for side, slots in ARM_SLOTS.items():
        cols = [s for s in slots if mask[keep, s].mean() > 0.99]
        if len(cols) < 5:
            continue
        q = vals[keep][:, cols]
        arms[side] = np.stack([np.interp(grid, t, q[:, j]) for j in range(len(cols))], axis=1)
    # A 45 Hz source held on the 30 Hz grid alternates one- and two-period gaps; interpolate across
    # those, not across dropouts.
    pos = np.clip(np.searchsorted(t, grid)[:, None] + np.array([-1, 0]), 0, len(t) - 1)
    valid = np.abs(grid[:, None] - t[pos]).min(axis=1) <= 1.25 * dt
    return dict(t=grid, arms=arms, valid=valid, fps=1 / dt, jitter=float(np.std(np.diff(t)) / dt))


def hold_noise(q, fps, still=0.02):
    """Largest per-joint p99 deviation (mrad) from a 4 Hz low-pass while holding; seconds held."""
    if len(q) < 32:
        return np.nan, 0.0
    b, a = butter(2, min(4.0 / (fps / 2), 0.99))
    lp = filtfilt(b, a, q, axis=0, padlen=min(len(q) - 1, 12))
    speed = np.linalg.norm(np.gradient(lp, 1 / fps, axis=0), axis=1)
    static = speed < still
    held = static.sum() / fps
    if held < 1.0:
        return np.nan, held
    resid = np.abs(q[static] - lp[static])
    return float(np.percentile(resid, 99, axis=0).max() * 1000), float(held)


def load(path):
    return native_state(load_state(path))


def _relative(items, t0):
    out = []
    for it in items:
        it = dict(it)
        for k in ("start_s", "end_s"):
            if k in it:
                it[k] = round(it[k] - t0, 3)
        if "times_s" in it:
            it["times_s"] = [round(v - t0, 3) for v in it["times_s"]]
        it.pop("dense_spans", None)
        out.append(it)
    return out


def score_item(path):
    """Whole-subtask state quality of one cache item; evidence times are relative to its start."""
    try:
        st = load(path)
    except Exception as e:  # an unreadable item must surface, not count as smooth
        return dict(
            status="error", grade=None, label=UNSCORED["error"], remove=False, error=repr(e)[:200]
        )
    if st is None or not st["arms"]:
        return dict(status="no_arm_state", grade=None, label=UNSCORED["no_arm_state"], remove=False)
    t, fps = st["t"], st["fps"]
    t0, t1 = float(t[0]), float(t[-1] + 1 / fps)
    noise = [hold_noise(q, fps) for q in st["arms"].values()]
    finite = [n for n, _ in noise if np.isfinite(n)]
    out = dict(
        status="ok",
        duration_s=round(t1 - t0, 3),
        fps=round(fps, 2),
        clock_jitter=round(st["jitter"], 3),
        sides=list(st["arms"]),
        hold_noise_mrad=round(max(finite), 4) if finite else None,
    )
    if t1 - t0 < 1.0:
        return dict(out, status="too_short", grade=None, label=UNSCORED["too_short"], remove=False)
    ev = episode_evidence(t, st["arms"], st["valid"], fps)
    w = score_window(ev, t0, t1)
    shares = evidence_breakdown(w, t0, t1)
    reasons = removal_reasons(w)
    grade, label = subtask_grade(w)
    out.update(
        grade=grade,
        label=label,
        remove=bool(reasons),
        reasons=reasons,
        score=w["score"],
        pilot3_grade=w["grade"],
        pilot2_grade=w["pilot2_grade"],
        defect_share=w["defect_share"],
        share_oscillation=shares["share_osc"],
        share_stop_go=shares["share_stopgo"],
        defect_s=w["defect_s"],
        observed_s=w["observed_s"],
        caps=sorted({c[0] for c in w["caps"]}),
        state_discontinuity=w["state_discontinuity"],
        bad_data=w["bad_data"],
        state_timing_jitter=w["state_timing_jitter"],
        state_step_autocorr=w["state_step_autocorr"],
        state_clock_irregularity=w["state_clock_irregularity"],
        state_clock_irregular=w["state_clock_irregular"],
        state_smoothed=w["state_smoothed"],
        arm_speed=round(max(_median_speed(e, t0, t1) for e in ev.values()), 3),
        evidence=_relative(w["evidence"], t0),
    )
    return out
