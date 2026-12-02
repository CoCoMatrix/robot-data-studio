"""Recommended screening rule and grade bands for whole subtasks.

A subtask is removed when any of these holds:

- bad data: the state clock is broken (frames step against the motion with a sawtooth);
- evidence covers >= 4% of the observed time (oscillation and frequent stop-go);
- the base (pilot-2) grade is <= 3, used only on a regular state clock;
- an isolated state discontinuity.

An irregular state clock alone is flagged, never removed. Grade bands: 5 no evidence; 4 evidence
share in (0, 4%) or base grade 4; 3 share >= 4%, base grade 3 or a discontinuity; 2 / 1 base grade.
Bad data and unscored subtasks have no grade, so ``grade <= 3 or bad data`` <=> removed.
"""

SHARE_THRESHOLD = 0.04
UNSCORED = {
    "too_short": "unscored_too_short",
    "no_arm_state": "unscored_no_arm_state",
    "error": "unscored_error",
}


def removal_reasons(w, threshold=SHARE_THRESHOLD):
    """Why a score_window result is removed (empty list: kept)."""
    out = []
    if w["bad_data"]:
        out.append("bad_data")
    if w["defect_share"] >= threshold - 1e-9:
        out.append("evidence_share")
    trusted = not w["state_clock_irregular"] and not w.get("state_smoothed", False)
    if trusted and w["pilot2_grade"] is not None and w["pilot2_grade"] <= 3:
        out.append("pilot2_low")
    if w["state_discontinuity"]:
        out.append("state_discontinuity")
    return out


def subtask_grade(w, threshold=SHARE_THRESHOLD):
    """Grade band (int or None) and label of a whole subtask from its score_window result."""
    trusted = not w["state_clock_irregular"] and not w.get("state_smoothed", False)
    base = w["pilot2_grade"] if trusted else None
    share = w["defect_share"] or 0.0
    problem = share >= threshold - 1e-9 or w["state_discontinuity"]
    grade = 5 if share == 0 else None
    if share > 0 or base == 4:
        grade = 4
    if problem or base == 3:
        grade = 3
    if base is not None and base <= 2:
        grade = base
    if w["bad_data"]:
        return None, "bad_data"
    # Arms that barely move get no pilot-3 grade; a state jump is still a data problem.
    if w["grade"] is None and not problem:
        return None, "unscored_idle"
    return grade, str(grade)
