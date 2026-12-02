"""Visual quality of a cache segment item from its source camera videos.

Reads the frames each source type stores: mp4 files (LeRobot / per-episode), JPEG frames inside hdf5
(RDT), mp4 members inside tar shards (AgiBot World, ``#agmember=offset,size``) and raw episode
videos supplied by the caller (Astribot S1, LingYu: their items carry no video provenance). Frames
are scaled in libswscale and luma is read from the decoded plane; scoring is
video.video_track_arrays per view and interval_score.summarize on the video axis.
"""

import io
import os

import av
import h5py
import numpy as np
from PIL import Image

from ..cache_item import load_meta
from ..interval_score import Stream, summarize
from .video import codec_grid, video_track_arrays

VIEWS = ("primary", "left_wrist", "right_wrist")
# Cluster mount aliases that appear in recorded provenance paths.
PATH_MAPS = (
    ("/mnt/ccmraw/", "/mnt/ccm-raw/"),
    ("/mnt/ccmteleop/", "/mnt/ccm-teleop/"),
    ("/mnt/cocomatrix-robot/", "/mnt/cc-robot/"),
)


def remap(path, path_maps=PATH_MAPS):
    for old, new in path_maps:
        if path.startswith(old):
            return new + path[len(old) :]
    return path


def item_sources(item, t0, videos=None, path_maps=PATH_MAPS):
    """Camera sources of a cache item: view -> dict(kind, path, fps, ...).

    t0 is the segment start on the episode clock (cache index ``segment_time_s[0]``). videos gives
    raw episode videos {view: {path, eye, offset_s}} for items whose provenance has none.
    """
    out = {}
    if videos is not None:
        for view in VIEWS:
            v = videos.get(view)
            if v and os.path.exists(v["path"]):
                out[view] = dict(
                    kind="mp4",
                    path=v["path"],
                    fps=None,
                    eye=v.get("eye") or "full",
                    t0=t0 - v.get("offset_s", 0.0),
                )
        return out
    meta = load_meta(item)
    for view in VIEWS:
        pv = (meta.get("provenance") or {}).get(view) or {}
        path, _, member = (pv.get("video") or "").partition("#")
        path = remap(path, path_maps)
        if not path or path.startswith("mcap://") or not os.path.exists(path):
            continue
        fps = float(pv.get("fps") or 0) or None
        start = int(pv.get("start_frame") or 0)
        if path.endswith((".hdf5", ".h5")):
            out[view] = dict(kind="h5", path=path, member=member, fps=fps or 25.0, start=start)
        elif path.endswith(".tar") and member.startswith("agmember="):
            out[view] = dict(kind="tar", path=path, member=member, fps=fps, start=start)
        else:
            out[view] = dict(kind="mp4", path=path, fps=fps, eye="full", start=start)
    return out


def _frames_mp4(container_src, a, b, eye):
    """Decoded frames with video-time stamps in [a, b): (t, VideoFrame)."""
    c = av.open(container_src)
    s = c.streams.video[0]
    s.thread_type = "AUTO"
    fps = float(s.average_rate)
    start = s.start_time or 0
    c.seek(int(start + max(0.0, a - 1.0) / s.time_base), stream=s, backward=True)
    for f in c.decode(s):
        t = float((f.pts - start) * s.time_base)
        if t < a - 1e-8:
            continue
        if t >= b - 1e-8:
            break
        yield t, f, fps
    c.close()


def _arrays(frames, fps, stride, eye):
    ts, small, sp, sampled, codec, corrupt = [], [], [], [], [], []
    stereo = eye in ("left", "right")
    slot = None
    for t, item in frames:
        ts.append(t)
        current = int(np.floor((t + 1e-7) * fps / stride))
        keep = slot != current
        if isinstance(item, np.ndarray):  # decoded JPEG (hdf5 sources)
            rgb = item
            small.append(np.asarray(Image.fromarray(rgb).resize((48, 32))))
            if keep:
                w = min(384, rgb.shape[1])
                sampled.append(
                    np.asarray(
                        Image.fromarray(rgb).resize(
                            (w, max(2, round(w * rgb.shape[0] / rgb.shape[1])))
                        )
                    )
                )
                gray = np.asarray(Image.fromarray(rgb).convert("L"))
                codec.append(codec_grid(gray, gray.shape[1], gray.shape[0]))
        else:  # av.VideoFrame: scale in libswscale, read luma directly (as video_technical._decode)
            f = item
            if f.is_corrupt:
                corrupt.append(t)

            def crop(w, h):
                img = f.reformat(
                    width=w * (2 if stereo else 1), height=h, format="rgb24"
                ).to_ndarray()
                return img if not stereo else (img[:, :w] if eye == "left" else img[:, w:])

            small.append(crop(48, 32))
            if keep:
                fw = f.width // (2 if stereo else 1)
                w = min(384, fw)
                sampled.append(crop(w, max(2, round(w * f.height / fw))))
                if f.format.name in ("yuv420p", "yuvj420p", "yuv422p", "yuv444p", "nv12", "gray"):
                    plane = f.planes[0]
                    gray = np.frombuffer(plane, dtype=np.uint8).reshape(-1, plane.line_size)[
                        : f.height, : f.width
                    ]
                else:
                    gray = f.to_ndarray(format="gray")
                codec.append(codec_grid(gray, f.width, f.height, eye if stereo else None))
        if keep:
            slot = current
            sp.append(t)
    return ts, small, sp, sampled, codec, corrupt


def view_track(src, a, b):
    """Pilot-2 video track rows over segment seconds [a, b) for one camera."""
    rows = []
    for lo in np.arange(a, b, 8.0):
        hi = min(lo + 8.0, b)
        qa, qb = max(0.0, lo - 1.5), hi + 1.5
        if src["kind"] == "h5":
            fps, eye = src["fps"], "full"
            with h5py.File(src["path"], "r") as f:
                ds = f[f"observations/images/{src['member']}"]
                i0, i1 = (
                    src["start"] + int(np.floor(qa * fps)),
                    min(len(ds), src["start"] + int(np.ceil(qb * fps))),
                )
                frames = (
                    (
                        (i - src["start"]) / fps,
                        np.asarray(Image.open(io.BytesIO(bytes(ds[i]))).convert("RGB")),
                    )
                    for i in range(max(0, i0), i1)
                )
                ts, small, sp, sampled, codec, corrupt = _arrays(
                    frames, fps, max(1, round(fps / 8)), eye
                )
        else:
            if src["kind"] == "tar":
                off, size = [int(x) for x in src["member"].split("=", 1)[1].split(",")[:2]]
                with open(src["path"], "rb") as fh:
                    fh.seek(off)
                    container = io.BytesIO(fh.read(size))
            else:
                container = src["path"]
            probe = av.open(container)
            fps = src.get("fps") or float(probe.streams.video[0].average_rate)
            probe.close()
            if isinstance(container, io.BytesIO):
                container.seek(0)
            base = src["t0"] if "t0" in src else src["start"] / fps
            eye = src.get("eye", "full")
            frames = (
                (t - base, f) for t, f, _ in _frames_mp4(container, base + qa, base + qb, eye)
            )
            ts, small, sp, sampled, codec, corrupt = _arrays(
                frames, fps, max(1, round(fps / 8)), eye
            )
        stride = max(1, round(fps / 8))
        if len(ts) < 3:
            rows.append(
                dict(
                    start_s=float(lo),
                    end_s=float(hi),
                    severity=None,
                    status="missing",
                    defects=[],
                    diagnostics=["no_frames"],
                )
            )
            continue
        rows.extend(
            video_track_arrays(
                np.asarray(ts),
                np.asarray(small, np.uint8),
                np.asarray(sp),
                sampled,
                fps=fps,
                lo=float(lo),
                hi=float(hi),
                sample_fps=fps / stride,
                codec_scores=codec,
                corrupt_pts=corrupt,
            )
        )
    return rows


def score_item(item, t0, t1, videos=None, a=None, b=None, path_maps=PATH_MAPS):
    """Visual quality of segment seconds [a, b) of a cache item (default: the whole segment).

    Returns the continuous score and grade (None when no camera is readable or coverage is too
    low), the views used, per-view scores and the seconds each defect covered (summed over views).
    """
    srcs = item_sources(item, t0, videos, path_maps)
    dur = float(t1 - t0)
    a = 0.0 if a is None else a
    b = dur if b is None else b
    if not srcs:
        return dict(score=None, grade=None, status="no_video", views=[], view_scores={}, defects={})
    streams, defects = {}, {}
    for view, src in srcs.items():
        rows = view_track(src, a, b)
        streams[view] = Stream(rows)
        for r in rows:
            for d in r.get("defects", []):
                defects[d] = defects.get(d, 0.0) + (r["end_s"] - r["start_s"])
    s = summarize(streams, list(streams), a, b, axis="video")
    return dict(
        score=s["score"],
        grade=s["grade"],
        status=s.get("score_status", "ok"),
        views=list(srcs),
        view_scores={v: s["streams"][v]["score"] for v in streams},
        defects={k: round(v, 2) for k, v in sorted(defects.items(), key=lambda kv: -kv[1])},
    )
