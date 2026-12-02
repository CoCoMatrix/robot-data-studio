"""State-quality v1.0 command line.

  build MANIFEST SIDECAR      extract evidence once from the measured arm state of one episode
  score SIDECAR [--window START END | --windows JSON]
                              grade, removal decision and evidence for any [start, end) window
  cache ITEM.pt [ITEM.pt ...] whole-subtask grade and removal decision of cache segment items

The manifest is the technical-quality manifest: episode_id, interval, info (LeRobot meta/info.json),
data (parquet), timestamp, fps and parts with state column / names / unit / noise_floor and optional
masked_intervals, period, scale, bias, clip. Only arm parts are scored unless motion_parts is given.
"""

import argparse
import hashlib
import json
import math
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from . import VERSION
from . import evidence as mv
from .cache import score_item
from .evidence import episode_evidence
from .rules import removal_reasons, subtask_grade
from .window import score_window


def _code_hash():
    here = Path(__file__).resolve().parent
    files = sorted(here.glob("*.py")) + [here.parent / "interval_score.py"]
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def extract_channels(spec, names, arrays):
    col = spec["column"]
    indices = [names[col]["names"].index(name) for name in spec["names"]]
    x = arrays[col][:, indices]
    if "transform" in spec:
        raise ValueError(f"Unsupported channel transform {spec['transform']} for arm state")
    x = x * spec.get("scale", 1.0) + spec.get("bias", 0.0)
    return np.clip(x, *spec["clip"]) if "clip" in spec else x


def load_state(m):
    default = [k for k in m["parts"] if k.endswith("arm")]
    parts = {k: m["parts"][k] for k in m.get("motion_parts", default)}
    names = json.loads(Path(m["info"]).read_text())["features"]
    cols = sorted({p["state"]["column"] for p in parts.values()})
    if any(c == "action" or c.startswith("action.") for c in cols):
        raise ValueError("Motion needs a measured state source")
    table = pq.read_table(m["data"], columns=[m["timestamp"], *cols], filters=m.get("filters"))
    t = table[m["timestamp"]].to_numpy().astype(float)
    native = {c: np.asarray(table[c].to_pylist(), float).reshape(len(t), -1) for c in cols}
    arms, valid, floors, units = {}, {}, {}, set()
    for name, p in parts.items():
        spec = p["state"]
        x = extract_channels(spec, names, native)
        idx = [names[spec["column"]]["names"].index(k) for k in spec["names"]]
        ok = np.isfinite(native[spec["column"]][:, idx]).all(axis=1) & np.isfinite(x).all(axis=1)
        for a, b in p.get("masked_intervals", []):
            ok &= ~((t >= a) & (t < b))
        if "period" in p:
            good = np.flatnonzero(ok)
            split = (np.diff(good) != 1) | (np.diff(t[good]) > 1.6 / m["fps"])
            for block in np.split(good, np.flatnonzero(split) + 1):
                if len(block):
                    x[block] = np.unwrap(x[block], axis=0, period=float(p["period"]))
        if "noise_floor" not in p:
            raise ValueError(f"Missing calibrated noise_floor for {name}")
        arms[name], valid[name], floors[name] = x, ok, float(p["noise_floor"])
        units.add(p["unit"])
    if len(units) != 1:
        raise ValueError("Motion parts must share one physical unit")
    lo, hi = m["interval"]
    keep = (t >= lo - 1e-9) & (t < hi + 1e-9)
    return (
        t[keep],
        {k: v[keep] for k, v in arms.items()},
        {k: v[keep] for k, v in valid.items()},
        floors,
        units.pop(),
    )


def build(manifest, dest):
    m = json.loads(Path(manifest).read_text())
    lo, hi = m["interval"]
    if not (math.isfinite(lo + hi) and 0 <= lo < hi):
        raise ValueError("Invalid declared coverage")
    t, arms, valid, floors, unit = load_state(m)
    ev = episode_evidence(t, arms, valid, m["fps"], floors=floors, unit=unit)
    out = dict(
        version=VERSION,
        episode_id=m["episode_id"],
        interval=[lo, hi],
        fps=m["fps"],
        unit=unit,
        noise_floors=floors,
        input_manifest=str(Path(manifest).resolve()),
        input_sha256=hashlib.sha256(Path(manifest).read_bytes()).hexdigest(),
        code_sha256=_code_hash(),
        thresholds=dict(
            micro_floor_x=mv.MICRO_FLOOR / mv.FLOOR,
            travel_floor_x=mv.TRAVEL_FLOOR / mv.FLOOR,
            travel_legs=mv.TRAVEL_LEGS,
            quasi_static_x_per_s=mv.QUASI_STATIC / mv.FLOOR,
            stopgo_k=mv.STOPGO_K,
            stopgo_span_s=mv.STOPGO_SPAN_S,
            cap_share=mv.CAP_SHARE,
        ),
        evidence=ev,
    )
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=dest.parent, delete=False, suffix=".tmp") as f:
        json.dump(out, f, ensure_ascii=False, allow_nan=False)
        tmp = Path(f.name)
    tmp.chmod(0o644)
    os.replace(tmp, dest)


def score(sidecar, lo=None, hi=None):
    d = json.loads(Path(sidecar).read_text())
    if d["version"] != VERSION:
        raise ValueError("Incompatible sidecar version")
    a, b = d["interval"]
    lo = a if lo is None else lo
    hi = b if hi is None else hi
    if not (a <= lo < hi <= b):
        raise ValueError("Window outside declared interval")
    r = score_window(d["evidence"], lo, hi)
    grade, label = subtask_grade(r)
    reasons = removal_reasons(r)
    return dict(
        episode_id=d["episode_id"],
        interval=[lo, hi],
        version=VERSION,
        grade=grade,
        label=label,
        remove=bool(reasons),
        reasons=reasons,
        state_quality=r["score"],
        window_grade=r["grade"],
        pilot2_grade=r["pilot2_grade"],
        defect_seconds=r["defect_s"],
        defect_share=r["defect_share"],
        observed_seconds=r["observed_s"],
        review_required=r["state_discontinuity"],
        bad_data=r["bad_data"],
        state_timing_jitter=r["state_timing_jitter"],
        state_clock_irregular=r["state_clock_irregular"],
        caps=[list(c) for c in r["caps"]],
        evidence=r["evidence"],
    )


def _item(path):
    return dict(item=str(path), version=VERSION, **score_item(path))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    cmd = p.add_subparsers(dest="command", required=True)
    b = cmd.add_parser("build", help="extract episode evidence from a manifest")
    b.add_argument("manifest", type=Path)
    b.add_argument("sidecar", type=Path)
    q = cmd.add_parser("score", help="score windows of a built sidecar")
    q.add_argument("sidecar", type=Path)
    g = q.add_mutually_exclusive_group()
    g.add_argument("--window", nargs=2, type=float, metavar=("START", "END"))
    g.add_argument("--windows", type=Path, help="JSON list of {id,start_s,end_s}")
    c = cmd.add_parser("cache", help="score cache segment items (.pt) as whole subtasks")
    c.add_argument("items", nargs="+", type=Path)
    c.add_argument("--workers", type=int, default=1)
    c.add_argument("--out", type=Path, help="JSONL output (default: stdout)")
    args = p.parse_args(argv)
    if args.command == "build":
        build(args.manifest, args.sidecar)
        return
    if args.command == "cache":
        if args.workers < 1:
            raise SystemExit("--workers must be positive")
        with ProcessPoolExecutor(args.workers) as ex:
            rows = ex.map(_item, args.items, chunksize=4)
            lines = (json.dumps(r, ensure_ascii=False, allow_nan=False) for r in rows)
            if args.out:
                with args.out.open("w") as fh:
                    fh.writelines(line + "\n" for line in lines)
            else:
                for line in lines:
                    print(line)
        return
    if args.windows:
        res = [
            dict(id=w["id"], **score(args.sidecar, w["start_s"], w["end_s"]))
            for w in json.loads(args.windows.read_text())
        ]
    else:
        res = score(args.sidecar, *(args.window or []))
    print(json.dumps(res, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
