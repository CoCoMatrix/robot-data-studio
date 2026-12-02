"""Score any half-open source-time interval from timed evidence streams.

Shared by the state-quality and visual-quality operators. Each stream is a list of non-overlapping
rows ``{start_s, end_s, status, severity, defects[, diagnostics]}`` with severity in [0, 1] or None
(not evaluable). Scores depend only on time overlap, never on segment names, so re-cut subtasks are
scored without re-extraction. The 1-5 mapping and its weights are experimental, not fitted.
"""

import math
from collections import defaultdict

import numpy as np

# Experimental, shared mapping. These constants are not fitted against task success.
MEAN_WEIGHT = 0.7
TAIL_PERIOD_S = 0.5
MIN_SIGNAL_COVERAGE = 0.80


def _stream_arrays(rows):
    start = np.asarray([r["start_s"] for r in rows], dtype=float)
    end = np.asarray([r["end_s"] for r in rows], dtype=float)
    value = np.asarray([r["severity"] for r in rows], dtype=float)
    if not (np.isfinite(start).all() and np.isfinite(end).all() and np.all(end > start)):
        raise ValueError("Invalid evidence interval")
    if np.any(start[1:] < end[:-1] - 1e-8):
        raise ValueError("Overlapping stream evidence")
    if np.isinf(value).any() or np.any((value < 0) | (value > 1)):
        raise ValueError("Severity must be null or between zero and one")
    for row in rows:
        if row["severity"] is not None and not math.isfinite(row["severity"]):
            raise ValueError("Invalid severity")
    return start, end, value


class Stream:
    def __init__(self, rows):
        self.rows = sorted(rows, key=lambda r: r["start_s"])
        self.start, self.end, self.severity = _stream_arrays(self.rows)

    def excerpt(self, lo, hi):
        left = np.searchsorted(self.end, lo, side="right")
        right = np.searchsorted(self.start, hi, side="left")
        return self.rows[left:right]


def _score(edges, severity, observed):
    width = np.diff(edges)
    duration = edges[-1] - edges[0]
    usable = np.isfinite(severity)
    scored_s = float(width @ usable)
    coverage = float(width @ observed / duration)
    # Missing or held portions never enter the mean denominator.
    magnitude = np.where(usable, severity, 0.0)
    mass = np.r_[0.0, np.cumsum(width * magnitude)]
    mean = float(mass[-1] / scored_s) if scored_s > 1e-9 else None
    w = min(duration, TAIL_PERIOD_S)
    starts = np.clip(np.r_[edges, edges - w], edges[0], edges[-1] - w)
    # Exact maximum of a fixed-duration moving integral of a piecewise-constant trace.
    loads = (np.interp(starts + w, edges, mass) - np.interp(starts, edges, mass)) / w
    worst_idx = int(np.argmax(loads))
    peak = float(np.clip(loads[worst_idx], 0, 1)) if mean is not None else None
    reason = None
    if coverage < MIN_SIGNAL_COVERAGE - 1e-8:
        reason = "insufficient_signal_coverage"
    elif scored_s < min(0.25, duration) - 1e-8 or mean is None:
        reason = "insufficient_evaluable_time"
    score = None if reason else round(5 - 4 * (MEAN_WEIGHT * mean + (1 - MEAN_WEIGHT) * peak), 4)
    return dict(
        score=score,
        grade=None if score is None else int(math.floor(score + 0.5)),
        score_status=reason or "experimental",
        usable_signal_fraction=round(coverage, 7),
        evaluated_s=round(scored_s, 7),
        severity_seconds=float(mass[-1]),
        affected_s=round(float(width @ (magnitude > 0)), 7),
        mean_severity=mean,
        worst_severity=peak,
        worst_interval_s=(
            [float(starts[worst_idx]), float(starts[worst_idx] + w)]
            if peak and peak > 1e-10
            else None
        ),
    )


def summarize(streams, selected, lo, hi, *, axis):
    """Score each stream, then fuse over aligned time at the requested scope."""
    if not streams:
        return dict(score=None, grade=None, score_status="no_streams_configured", streams={})
    if axis not in ("motion", "video") or not math.isfinite(lo + hi) or hi <= lo:
        raise ValueError("Invalid aggregation request")
    clipped = {}
    for name, stream in streams.items():
        clipped[name] = stream.excerpt(lo, hi)
    edges = np.unique(
        [
            lo,
            hi,
            *[
                max(lo, min(hi, r[k]))
                for data in clipped.values()
                for r in data
                for k in ("start_s", "end_s")
            ],
        ]
    )
    mids = edges[:-1] + np.diff(edges) * 0.5
    vals = []
    weights = []
    details = {}
    for name, rows in clipped.items():
        v = np.full(len(mids), np.nan)
        obs = np.zeros(len(mids))
        statuses = defaultdict(float)
        defects = defaultdict(float)
        diagnostics = defaultdict(float)
        for r in rows:
            left = np.searchsorted(mids, r["start_s"])
            right = np.searchsorted(mids, r["end_s"])
            v[left:right] = r["severity"]
            # A hold is observable but cannot demonstrate smoothness of motion.
            obs[left:right] = float(
                r["severity"] is not None or (axis == "motion" and r["status"] == "hold")
            )
            secs = max(0.0, min(hi, r["end_s"]) - max(lo, r["start_s"]))
            statuses[r["status"]] += secs
            for k in r["defects"]:
                defects[k] += secs
            for k in r.get("diagnostics", []):
                diagnostics[k] += secs
        missing = max(0.0, hi - lo - sum(statuses.values()))
        if missing > 1e-7:
            statuses["no_support"] = missing
        details[name] = dict(
            _score(edges, v, obs),
            status_seconds=dict(statuses),
            defect_seconds=dict(defects),
            diagnostic_seconds=dict(diagnostics),
        )
        if name in selected:
            vals.append(v)
            weights.append(obs)
    if not selected:
        return dict(
            score=None, grade=None, score_status="no_scoring_stream_selected", streams=details
        )
    if len(vals) != len(selected) or len(set(selected)) != len(selected):
        raise ValueError("Unknown or duplicate selected stream")
    values = np.stack(vals)
    valid = np.isfinite(values)
    n = valid.sum(axis=0)
    if axis == "motion":
        combined = np.max(np.where(valid, values, -np.inf), axis=0)
    else:
        combined = np.nansum(values, axis=0) / np.maximum(n, 1)
    combined[n == 0] = np.nan
    return dict(
        _score(edges, combined, np.mean(weights, axis=0)),
        selected_streams=selected,
        streams=details,
    )
