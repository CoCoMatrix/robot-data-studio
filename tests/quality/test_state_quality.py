"""State-quality operator checks on synthetic arm state only."""

import collections
import io
import itertools
import json
import pickle
import sys
import tempfile
import types
import unittest
import zipfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

pytest.importorskip("scipy")

from robot_data_studio.quality.cache_item import load_state  # noqa: E402
from robot_data_studio.quality.state_quality import (  # noqa: E402
    episode_evidence,
    removal_reasons,
    score_window,
    subtask_grade,
)
from robot_data_studio.quality.state_quality.cache import load, native_state  # noqa: E402
from robot_data_studio.quality.state_quality.evidence import destagger  # noqa: E402
from robot_data_studio.quality.state_quality.run_operator import build, score  # noqa: E402

FPS = 30.0


def reach(n, amplitude=0.6, period_s=4.0):
    """Smooth back-and-forth joint motion (minimum-jerk like), one row per frame."""
    t = np.arange(n) / FPS
    phase = (t % period_s) / period_s
    s = np.where(phase < 0.5, phase * 2, 2 - phase * 2)
    return amplitude * (10 * s**3 - 15 * s**4 + 6 * s**5)


def arms(n, seed=0):
    rng = np.random.default_rng(seed)
    base = np.stack([reach(n, 0.3 + 0.1 * j, 4.0 + j) for j in range(7)], axis=1)
    noise = 2e-4 * rng.standard_normal((n, 7))
    return {"left": base + noise, "right": base[:, ::-1] + noise[:, ::-1]}


def run(arm_state, lo=None, hi=None):
    n = len(next(iter(arm_state.values())))
    t = np.arange(n) / FPS
    valid = np.ones(n, bool)
    ev = episode_evidence(t, arm_state, valid, FPS)
    lo = 0.0 if lo is None else lo
    hi = n / FPS if hi is None else hi
    return ev, score_window(ev, lo, hi)


class EvidenceTests(unittest.TestCase):
    def test_smooth_motion_is_clean_regardless_of_duration(self):
        for seconds in (20, 60):
            _, w = run(arms(int(seconds * FPS)))
            grade, label = subtask_grade(w)
            self.assertEqual((w["grade"], w["defect_share"], grade), (5, 0.0, 5))
            self.assertEqual(w["score"], 5.0)
            self.assertEqual(removal_reasons(w), [])

    def test_quasi_static_tremor_is_removed(self):
        q = arms(int(12 * FPS))
        t = np.arange(len(q["left"])) / FPS
        hold = t >= 6  # the left arm stops and holds; no position jump
        q["left"][hold] = q["left"][np.flatnonzero(hold)[0]]
        burst = (t >= 7) & (t < 8.5)
        q["left"][burst, 3] += 0.0075 * np.sin(2 * np.pi * 6 * t[burst])
        ev, w = run(q, 4, 12)
        kinds = {e["kind"] for e in w["evidence"]}
        self.assertTrue(kinds & {"sustained_micro_oscillation", "repeated_fast_reversal"})
        self.assertLessEqual(subtask_grade(w)[0], 3)
        self.assertIn("evidence_share", removal_reasons(w))
        # Evidence outside a window never leaks into it.
        self.assertEqual(score_window(ev, 0, 6)["defect_share"], 0.0)

    def test_oscillation_riding_on_travel(self):
        n = int(10 * FPS)
        t = np.arange(n) / FPS
        q = arms(n)
        move = (t >= 3) & (t < 6)
        q["right"][move, 2] += 0.03 * np.sin(2 * np.pi * 4.5 * t[move])
        _, w = run(q)
        travel = [e for e in w["evidence"] if e["kind"] == "travel_oscillation"]
        self.assertTrue(travel)
        self.assertEqual(travel[0]["side"], "right")

    def test_frequent_stop_go_on_a_straight_move(self):
        n = int(8 * FPS)
        t = np.arange(n) / FPS
        # Constant direction with five near-stops (speed down to ~5%) within six seconds.
        speed = 0.5 * (
            1 - 0.95 * np.exp(-(((t[:, None] - np.arange(1, 6.5, 1.2)) / 0.08) ** 2)).max(1)
        )
        q = arms(n)
        q["left"][:, 0] = np.cumsum(speed) / FPS
        q["left"][:, 1:] = q["left"][0, 1:]
        _, w = run(q)
        troughs = [e for e in w["evidence"] if e["kind"] == "speed_troughs" and e["side"] == "left"]
        self.assertTrue(troughs and troughs[0]["max_in_span"] >= 4)
        self.assertIn(("frequent_stop_go", "left"), w["caps"])

    def test_sawtooth_sample_times_are_bad_data(self):
        n = int(10 * FPS)
        t = np.arange(n) / FPS
        # Sample times alternately early and late: per-frame steps flip sign while the arm travels.
        rng = np.random.default_rng(3)
        jitter = (-1.0) ** np.arange(n) * 0.6 * (1 + 0.2 * rng.random(n)) / FPS
        q = {"left": np.stack([0.4 * (t + jitter) + 0.05 * j for j in range(7)], 1)}
        _, w = run(q)
        self.assertTrue(w["bad_data"])
        self.assertIsNone(w["grade"])
        self.assertEqual(subtask_grade(w), (None, "bad_data"))
        self.assertEqual(removal_reasons(w)[0], "bad_data")

    def test_hold_then_catch_up_clock_is_flagged_not_removed(self):
        n = int(10 * FPS)
        # Updates arrive every fourth row: three held rows, then a catch-up step. (Runs of one or
        # two stale rows are LingYu bus staggering and are interpolated instead.)
        held = np.floor(np.arange(n) / 4) * 4 / FPS
        q = {"left": np.stack([0.4 * held + 0.05 * j for j in range(7)], 1)}
        _, w = run(q)
        self.assertTrue(w["state_clock_irregular"] and w["state_smoothed"])
        self.assertFalse(w["bad_data"])
        self.assertNotIn("pilot2_low", removal_reasons(w))

    def test_destagger_interpolates_stale_rows_only(self):
        q = np.arange(10, dtype=float)[:, None]
        q[4] = q[3]
        q[7:] = 7.0
        out = destagger(q)
        self.assertAlmostEqual(out[4, 0], 4.0)
        self.assertTrue(np.all(out[7:, 0] == 7.0))


class RuleTests(unittest.TestCase):
    def test_grade_le3_or_bad_data_iff_removed(self):
        fields = itertools.product(
            (True, False),
            (True, False),
            (True, False),
            (True, False),
            (None, 1, 2, 3, 4, 5),
            (0.0, 0.01, 0.04, 0.2),
            (None, 3, 5),
        )
        for bad, irregular, smoothed, disc, base, share, grade in fields:
            if (base is None) != (grade is None):
                continue  # the pilot-3 grade exists exactly when the base grade does
            w = dict(
                bad_data=bad,
                state_clock_irregular=irregular,
                state_smoothed=smoothed,
                state_discontinuity=disc,
                pilot2_grade=base,
                defect_share=share,
                grade=grade,
            )
            g, label = subtask_grade(w)
            removed = bool(removal_reasons(w))
            self.assertEqual(removed, bad or (g is not None and g <= 3), w)


def _fake_torch_zip(path, tensors, meta):
    """Write a .pt-style zip (pickle + raw storages) without torch, for the reader."""
    torch = types.ModuleType("torch")
    utils = types.ModuleType("torch._utils")

    def _rebuild_tensor_v2(*args):
        raise AssertionError("never called when writing")

    _rebuild_tensor_v2.__module__ = "torch._utils"
    _rebuild_tensor_v2.__qualname__ = "_rebuild_tensor_v2"
    utils._rebuild_tensor_v2 = _rebuild_tensor_v2
    storages = {}
    for name in ("FloatStorage", "DoubleStorage", "BoolStorage"):
        cls = type(name, (), {"__module__": "torch"})
        setattr(torch, name, cls)
        storages[name] = cls
    kinds = {np.float32: "FloatStorage", np.float64: "DoubleStorage", np.bool_: "BoolStorage"}

    class Tensor:
        def __init__(self, key, array):
            self.key, self.array = key, np.ascontiguousarray(array)

        def __reduce__(self):
            stride = tuple(s // self.array.itemsize for s in self.array.strides)
            marker = ("storage", self.key, self.array.dtype.type, self.array.size)
            return (
                _rebuild_tensor_v2,
                (marker, 0, self.array.shape, stride, False, collections.OrderedDict()),
            )

    class Writer(pickle.Pickler):
        def persistent_id(self, obj):
            if isinstance(obj, tuple) and len(obj) == 4 and obj[0] == "storage":
                _, key, dtype, numel = obj
                return ("storage", storages[kinds[dtype]], key, "cpu", numel)
            return None

    saved = {k: sys.modules.get(k) for k in ("torch", "torch._utils")}
    sys.modules["torch"], sys.modules["torch._utils"] = torch, utils
    try:
        state = {k: Tensor(str(i), v) for i, (k, v) in enumerate(tensors.items())}
        buf = io.BytesIO()
        Writer(buf, protocol=2).dump(dict(labels=dict(state=state), **meta))
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("archive/data.pkl", buf.getvalue())
        for i, v in enumerate(tensors.values()):
            z.writestr(f"archive/data/{i}", np.ascontiguousarray(v).tobytes())


class CacheReaderTests(unittest.TestCase):
    def test_hold_age_restores_the_native_clock(self):
        rows = 90
        seconds = np.arange(rows) / 30.0
        source = np.floor(seconds * 15 + 1e-9) / 15  # a 15 Hz source held on the 30 Hz grid
        values = np.zeros((rows, 14), np.float32)
        values[:, :14] = (0.2 * np.sin(source))[:, None]
        tensors = {
            "values": values,
            "mask": np.ones((rows, 14), np.bool_),
            "seconds": seconds.astype(np.float64),
            "row_valid": np.ones(rows, np.bool_),
            "hold_age_s": (seconds - source).astype(np.float32),
        }
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "item.pt"
            _fake_torch_zip(path, tensors, {"provenance": {}, "segment_id": "s"})
            raw = load_state(path)
            self.assertEqual(raw["values"].shape, (rows, 14))
            st = load(path)
        self.assertAlmostEqual(st["fps"], 15.0, places=3)
        self.assertEqual(sorted(st["arms"]), ["left", "right"])
        self.assertEqual(native_state(raw)["t"].shape, st["t"].shape)


class CommandLineTests(unittest.TestCase):
    def test_build_and_score_round_trip(self):
        n = int(12 * FPS)
        q = arms(n)
        t = np.arange(n) / FPS
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            names = [f"l{j}" for j in range(7)] + [f"r{j}" for j in range(7)]
            state = np.concatenate([q["left"], q["right"]], axis=1)
            table = pa.table({"timestamp": t, "observation.state": list(state)})
            pq.write_table(table, d / "episode.parquet")
            (d / "info.json").write_text(
                json.dumps({"features": {"observation.state": {"names": names}}})
            )

            def part(side):
                return dict(
                    unit="rad",
                    noise_floor=0.015,
                    state=dict(column="observation.state", names=names[side]),
                )

            manifest = dict(
                episode_id="ep",
                interval=[0, n / FPS],
                info=str(d / "info.json"),
                data=str(d / "episode.parquet"),
                timestamp="timestamp",
                fps=FPS,
                parts={"left_arm": part(slice(0, 7)), "right_arm": part(slice(7, 14))},
            )
            (d / "m.json").write_text(json.dumps(manifest))
            build(d / "m.json", d / "sidecar.json")
            whole = score(d / "sidecar.json")
            part_ = score(d / "sidecar.json", 2.0, 8.0)
        self.assertEqual((whole["grade"], whole["remove"]), (5, False))
        self.assertEqual(part_["interval"], [2.0, 8.0])
        self.assertEqual(part_["state_quality"], 5.0)


if __name__ == "__main__":
    unittest.main()
