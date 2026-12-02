"""Score any [lo, hi) window of an episode from its pilot-3 evidence.

score_window keeps the base continuous score (interval_score, motion axis) and adds the pilot-3
grade caps, the evidence share and the state-clock checks.
"""

import numpy as np

from ..interval_score import Stream, summarize
from .evidence import (
    CAP_SHARE,
    DISC_GUARD_S,
    FAST_GATE,
    IRREG_HIGH,
    IRREG_MODERATE,
    JITTER_CONTEXT_S,
    MIN_TRAVEL_FRAMES,
    SAWTOOTH_AC,
    SPEED_HZ,
    STOPGO_K,
    STOPGO_SPAN_S,
    SUPPORT_S,
    TIMING_JITTER,
    TROUGH_S,
)


def _median_speed(e, a, b):
    """Median <2 Hz arm speed over [a, b) from the stored track (rad/s on a 0.015 rad floor)."""
    sp = np.asarray(e.get("speed", []), float)
    if not len(sp):
        return 0.0
    i0 = int(max(0, np.floor((a - e["speed_t0"]) * SPEED_HZ)))
    i1 = int(min(len(sp), np.ceil((b - e["speed_t0"]) * SPEED_HZ) + 1))
    seg = sp[i0:i1]
    seg = seg[seg >= 0]
    return float(np.median(seg)) if len(seg) else 0.0


def _clip_runs(rows, kind, lo, hi):
    runs = []
    for r in rows:
        a, b = max(lo, r["start_s"]), min(hi, r["end_s"])
        if b - a < 1e-6 or kind not in r["defects"]:
            continue
        if runs and abs(runs[-1][1] - a) < 1e-6:
            runs[-1][1] = b
        else:
            runs.append([a, b])
    return runs


def clock_quality(ev, lo, hi):
    """State-clock checks pooled over [lo - JITTER_CONTEXT_S, hi + JITTER_CONTEXT_S).

    Backstep share, irregularity (detrended step energy / step energy) and lag-1 autocorrelation
    of the detrended step.
    """
    travel_n = back_n = 0
    lag1 = energy = power = 0.0
    for e in ev.values():
        if "travel_frames" in e:
            i0 = int(max(0, np.floor((lo - JITTER_CONTEXT_S - e["speed_t0"]) * SPEED_HZ)))
            i1 = int(
                min(
                    len(e["travel_frames"]),
                    np.ceil((hi + JITTER_CONTEXT_S - e["speed_t0"]) * SPEED_HZ),
                )
            )
            travel_n += sum(e["travel_frames"][i0:i1])
            back_n += sum(e["back_frames"][i0:i1])
            lag1 += sum(e["step_lag1"][i0:i1])
            energy += sum(e["step_energy"][i0:i1])
            power += sum(e.get("step_power", [])[i0:i1])
    enough = travel_n >= MIN_TRAVEL_FRAMES
    jitter = back_n / travel_n if enough else 0.0
    irregularity = energy / power if enough and power > 0 else 0.0
    step_ac = lag1 / energy if energy > 0 else 0.0
    sawtooth = step_ac <= SAWTOOTH_AC
    irregular = (irregularity >= IRREG_MODERATE and sawtooth) or (
        irregularity >= IRREG_HIGH and step_ac <= 0
    )
    return dict(
        jitter=jitter,
        irregularity=irregularity,
        step_ac=step_ac,
        bad=bool(jitter > TIMING_JITTER and sawtooth),
        irregular=bool(irregular),
    )


def score_window(ev, lo, hi):
    """Pilot-2 continuous score plus pilot-3 grade caps and itemized evidence for [lo, hi)."""
    streams = {s: Stream(e["track"]) for s, e in ev.items()}
    base = summarize(streams, list(streams), lo, hi, axis="motion")
    clock = clock_quality(ev, lo, hi)
    items = []
    for side, e in ev.items():
        rows = streams[side].excerpt(lo, hi)
        for kind in ("repeated_fast_reversal", "repeated_stop_go", "isolated_state_discontinuity"):
            for a, b in _clip_runs(rows, kind, lo, hi):
                it = dict(side=side, kind=kind, start_s=a, end_s=b)
                if kind == "repeated_fast_reversal":
                    it["arm_speed"] = round(_median_speed(e, a, b), 3)
                items.append(it)
        for m in e["micro"]:
            a, b = max(lo, m["start_s"]), min(hi, m["end_s"])
            if b - a > 1e-6:
                items.append(
                    dict(
                        side=side,
                        kind="sustained_micro_oscillation",
                        start_s=a,
                        end_s=b,
                        joint=m["joint"],
                        amplitude_rad=round(m["amplitude"], 4),
                        frequency_hz=round(m["frequency_hz"], 2),
                    )
                )
        for m in e.get("travel", []):
            a, b = max(lo, m["start_s"]), min(hi, m["end_s"])
            if b - a > 1e-6:
                items.append(
                    dict(
                        side=side,
                        kind="travel_oscillation",
                        start_s=a,
                        end_s=b,
                        joint=m["joint"],
                        amplitude_rad=round(m["amplitude"], 4),
                        frequency_hz=round(m["frequency_hz"], 2),
                        legs=m["legs"],
                        full_run=bool(a <= m["start_s"] + 1e-6 and b >= m["end_s"] - 1e-6),
                        arm_speed=round(_median_speed(e, a, b), 3),
                    )
                )
        # a state jump makes a speed spike whose flanks look like dips; those are not stop-go
        jumps = [
            (it["start_s"] - DISC_GUARD_S, it["end_s"] + DISC_GUARD_S)
            for it in items
            if it["side"] == side and it["kind"] == "isolated_state_discontinuity"
        ]
        tr = np.asarray(
            [x for x in e["troughs"] if lo <= x < hi and not any(a <= x < b for a, b in jumps)]
        )
        if len(tr):
            span = min(STOPGO_SPAN_S, hi - lo)
            best = max(int(((tr >= a) & (tr < a + span)).sum()) for a in tr)
            # troughs inside any span holding >= STOPGO_K of them; each counts TROUGH_S of
            # defect time
            member = np.zeros(len(tr), bool)
            for a in tr:
                inside = (tr >= a) & (tr < a + span)
                if inside.sum() >= STOPGO_K:
                    member |= inside
            dense = [(float(x) - TROUGH_S / 2, float(x) + TROUGH_S / 2) for x in tr[member]]
            items.append(
                dict(
                    side=side,
                    kind="speed_troughs",
                    count=int(len(tr)),
                    max_in_span=best,
                    times_s=[round(float(x), 3) for x in tr],
                    dense_spans=dense,
                )
            )
    for it in items:
        if (
            it["kind"] in ("repeated_fast_reversal", "travel_oscillation")
            and it.get("arm_speed", 0.0) >= FAST_GATE
        ):
            it["diagnostic_only"] = "fast_arm_travel"
    caps = []
    for it in items:
        dur = it.get("end_s", 0) - it.get("start_s", 0)
        if it.get("diagnostic_only"):
            continue
        if it["kind"] == "repeated_fast_reversal" and dur >= SUPPORT_S - 1e-5:
            caps.append(("fast_reversal", it["side"]))
        elif it["kind"] == "sustained_micro_oscillation" and dur >= SUPPORT_S - 1e-5:
            caps.append(("micro_oscillation", it["side"]))
        elif it["kind"] == "travel_oscillation" and dur >= SUPPORT_S - 1e-5:
            caps.append(("travel_oscillation", it["side"]))
        elif it["kind"] == "speed_troughs" and it["max_in_span"] >= STOPGO_K:
            caps.append(("frequent_stop_go", it["side"]))
        elif it["kind"] == "isolated_state_discontinuity":
            caps.append(("state_discontinuity", it["side"]))
    spans = []
    for it in items:
        if it.get("diagnostic_only"):
            continue
        if it["kind"] in (
            "repeated_fast_reversal",
            "sustained_micro_oscillation",
            "travel_oscillation",
        ):
            spans.append((it["start_s"], it["end_s"]))
        elif it["kind"] == "speed_troughs":
            spans += [(max(lo, a), min(hi, b)) for a, b in it["dense_spans"]]
    spans.sort()
    covered, end = 0.0, -np.inf
    for a, b in spans:
        a = max(a, end)
        if b > a:
            covered += b - a
            end = b
    # holds are observable time for oscillation evidence, so the share uses observed (not only
    # active) seconds
    observed = (base.get("usable_signal_fraction") or 0.0) * (hi - lo)
    share = covered / max(observed, 1e-9) if observed > 0 else 0.0
    disc = any(c[0] == "state_discontinuity" for c in caps)
    bad_clock = clock["bad"]
    if clock["irregular"] and not bad_clock:
        caps.append(("state_clock_irregular", "any"))
    grade_anycap = base["grade"]
    if grade_anycap is not None and caps:
        grade_anycap = min(grade_anycap, 3)
    grade = base["grade"]
    if grade is not None and (
        clock["irregular"] or any(e.get("smoothed", False) for e in ev.values())
    ):
        # the base frame-level grade is not trusted on an irregular clock; share caps decide
        grade = 5

    flagged = share >= CAP_SHARE - 1e-9
    if grade is not None and flagged:
        grade = min(grade, 3)
    if grade is None and flagged and observed >= 0.8 * (hi - lo):
        grade = 3
    if bad_clock:
        grade = grade_anycap = None
        caps.append(("state_timing_jitter", "any"))
    return dict(
        score=base["score"],
        pilot2_grade=base["grade"],
        grade=grade,
        grade_anycap=grade_anycap,
        caps=sorted(set(caps)),
        defect_s=round(covered, 4),
        defect_share=round(share, 4),
        evaluated_s=base["evaluated_s"],
        observed_s=round(observed, 4),
        state_discontinuity=disc,
        state_timing_jitter=round(clock["jitter"], 4),
        state_step_autocorr=round(clock["step_ac"], 3),
        state_clock_irregularity=round(clock["irregularity"], 4),
        state_clock_irregular=clock["irregular"],
        state_smoothed=any(e.get("smoothed", False) for e in ev.values()),
        bad_data=bool(bad_clock),
        evidence=items,
    )


def _union(spans):
    total, end = 0.0, -np.inf
    for a, b in sorted(spans):
        a = max(a, end)
        if b > a:
            total += b - a
            end = b
    return total


def evidence_breakdown(w, lo, hi):
    """Shares of observed time covered by oscillation evidence and by frequent stop-go."""
    osc, stopgo = [], []
    for e in w["evidence"]:
        if e.get("diagnostic_only"):
            continue
        if e["kind"] in (
            "repeated_fast_reversal",
            "sustained_micro_oscillation",
            "travel_oscillation",
        ):
            osc.append((e["start_s"], e["end_s"]))
        elif e["kind"] == "speed_troughs":
            stopgo += [(max(lo, a), min(hi, b)) for a, b in e.get("dense_spans", [])]
    obs = max(w["observed_s"], 1e-9)
    return dict(share_osc=round(_union(osc) / obs, 4), share_stopgo=round(_union(stopgo) / obs, 4))
