"""Visual-quality v1.0 command line.

  build MANIFEST SIDECAR [--workers N]   camera evidence tracks of one episode's views
  score SIDECAR [--window START END | --windows JSON]
  cache ITEMS.jsonl [--workers N] [--out FILE]
      one JSON object per line: {"item": path, "t0": s, "t1": s, "videos": {...}}; t0 / t1 are
      the segment bounds on the episode clock, videos is optional (raw episode videos per view)

The manifest is the technical-quality manifest: episode_id, interval and views
{name: {path, fps, eye, offset_s, visual_stride, fixed_cadence}}; video_views selects scored views.
"""

import argparse
import hashlib
import json
import math
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

from ..interval_score import Stream, summarize
from . import VERSION
from .cache import score_item
from .video import camera_track


def _code_hash():
    here = Path(__file__).resolve().parent
    files = sorted(here.glob("*.py")) + [here.parent / "interval_score.py"]
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def build(manifest, dest, *, workers=1):
    if workers < 1:
        raise ValueError("workers must be positive")
    m = json.loads(Path(manifest).read_text())
    lo, hi = m["interval"]
    if not math.isfinite(lo + hi) or not 0 <= lo < hi:
        raise ValueError("Invalid declared coverage")
    views = m.get("views", {})
    video_views = m.get("video_views", list(views))
    if len(set(video_views)) != len(video_views) or not set(video_views) <= set(views):
        raise ValueError("Invalid scoring streams")

    def measure(item):
        name, source = item
        return name, camera_track(source, lo, hi)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        measured = dict(pool.map(measure, views.items()))
    tracks = {}
    for name, rows in measured.items():
        tracks[name] = []
        for r in rows:
            a, b = max(lo, r["start_s"]), min(hi, r["end_s"])
            if a < b:
                tracks[name].append(dict(r, start_s=a, end_s=b))
    out = dict(
        version=VERSION,
        episode_id=m["episode_id"],
        interval=[lo, hi],
        video_views=video_views,
        input_manifest=str(Path(manifest).resolve()),
        input_sha256=hashlib.sha256(Path(manifest).read_bytes()).hexdigest(),
        code_sha256=_code_hash(),
        tracks=tracks,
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
    streams = {name: Stream(rows) for name, rows in d["tracks"].items()}
    s = summarize(streams, d["video_views"], lo, hi, axis="video")
    defects = {}
    for name in d["video_views"]:
        for k, v in s["streams"][name]["defect_seconds"].items():
            defects[k] = defects.get(k, 0.0) + v
    return dict(
        episode_id=d["episode_id"],
        interval=[lo, hi],
        version=VERSION,
        visual_quality=s["score"],
        grade=s["grade"],
        status=s["score_status"],
        usable_signal_fraction=s.get("usable_signal_fraction"),
        worst_interval_s=s.get("worst_interval_s"),
        view_scores={v: s["streams"][v]["score"] for v in d["video_views"]},
        defect_seconds={k: round(v, 3) for k, v in sorted(defects.items(), key=lambda kv: -kv[1])},
    )


def _item(spec):
    head = dict(item=spec["item"], version=VERSION)
    try:
        return dict(head, **score_item(spec["item"], spec["t0"], spec["t1"], spec.get("videos")))
    except Exception as e:  # an unreadable item must surface, not count as clean
        return dict(head, score=None, grade=None, status="error", error=repr(e)[:200])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    cmd = p.add_subparsers(dest="command", required=True)
    b = cmd.add_parser("build", help="camera evidence tracks of one episode")
    b.add_argument("manifest", type=Path)
    b.add_argument("sidecar", type=Path)
    b.add_argument("--workers", type=int, default=1)
    q = cmd.add_parser("score", help="score windows of a built sidecar")
    q.add_argument("sidecar", type=Path)
    g = q.add_mutually_exclusive_group()
    g.add_argument("--window", nargs=2, type=float, metavar=("START", "END"))
    g.add_argument("--windows", type=Path, help="JSON list of {id,start_s,end_s}")
    c = cmd.add_parser("cache", help="score cache segment items listed in a JSONL file")
    c.add_argument("items", type=Path)
    c.add_argument("--workers", type=int, default=1)
    c.add_argument("--out", type=Path, help="JSONL output (default: stdout)")
    args = p.parse_args(argv)
    if args.command == "build":
        build(args.manifest, args.sidecar, workers=args.workers)
        return
    if args.command == "cache":
        if args.workers < 1:
            raise SystemExit("--workers must be positive")
        specs = [json.loads(line) for line in args.items.read_text().splitlines() if line.strip()]
        with ProcessPoolExecutor(args.workers) as ex:
            rows = ex.map(_item, specs, chunksize=2)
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
