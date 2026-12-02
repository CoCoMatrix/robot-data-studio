"""Camera-only technical defects of one view on its source clock.

Independent of action, state and task text. Scored evidence: decoder-reported corruption, saturated
green frames, coarse noise bursts, codec-grid blocking measured at native resolution, and local
exposure / blur / pixelation candidates from spatial.py. Each time slice gets a damage density in
[0, 1]: defect strength x affected image area, overlapping boxes taking the maximum.
"""

from collections import defaultdict
from pathlib import Path

import av
import numpy as np

from .spatial import visual_tracks

# Pilot damage densities. All patches use normalized area; overlapping detectors take max.
STRENGTH = {"underexposure": 0.8, "overexposure": 0.8, "blur": 0.65, "pixelation": 0.8}
FULL = (0.0, 0.0, 1.0, 1.0)


def codec_grid(gray, width, height, eye=None):
    """Native-resolution luma gradient excess on codec-aligned 8/16px boundaries."""
    if eye in ("left", "right"):
        width //= 2
    xoff = width if eye == "right" else 0
    # Sample up to 9 disjoint cells. Means are in original 8-bit luma levels.
    side = min(128, (min(width, height) // 3 // 16) * 16)
    if side < 32:
        return 0.0
    scores = []
    for fy in (0.17, 0.50, 0.83):
        for fx in (0.17, 0.50, 0.83):
            x = xoff + int((width - side) * fx) // 16 * 16
            y = int((height - side) * fy) // 16 * 16
            patch = gray[y : y + side, x : x + side].astype(np.float32)
            axes = [np.abs(np.diff(patch, axis=i)).mean(axis=1 - i) for i in (0, 1)]
            strengths = []
            for k in (8, 16):
                evidence = []
                for axis in axes:
                    i = np.arange(len(axis))
                    border = (i + 1) % k == 0
                    edge = axis[border].mean()
                    inner = axis[~border].mean()
                    evidence.append(max(0.0, float(edge - inner)) / (float(inner) + 2.0))
                strengths.append(min(evidence))
            scores.append(max(strengths))
    return float(np.mean(np.clip((np.asarray(scores) - 0.32) / 1.8, 0, 1)))


def _severity(patches):
    """Integral of maximum severity over a unit-area image (exact rectangle union)."""
    if not patches:
        return 0.0
    if len(patches) == 1:
        score, (x0, y0, x1, y1) = patches[0]
        return float(score * (x1 - x0) * (y1 - y0))
    xs = sorted({x for _, q in patches for x in (q[0], q[2])})
    total = 0.0
    for a, b in zip(xs, xs[1:]):
        subset = [(score, q) for score, q in patches if q[0] < b and q[2] > a]
        ys = sorted({y for _, q in subset for y in (q[1], q[3])})
        for c, d in zip(ys, ys[1:]):
            highest = max((s for s, q in subset if q[1] < d and q[3] > c), default=0.0)
            total += (b - a) * (d - c) * highest
    return min(1.0, float(total))


def _corruption_evidence(t, rgb, fps):
    if not len(t):
        return []
    if not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Expected finite, strictly increasing native PTS")
    events = []
    rgb = rgb.astype(np.float32)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    green = ((g > 70) & (g - r > 60) & (g - b > 60)).mean(axis=(1, 2))
    ends = np.minimum(t + 1 / fps, np.r_[t[1:], np.inf])
    for i in np.flatnonzero(green >= 0.98):
        events.append((t[i], ends[i], "green_corruption_candidate", 0.95, FULL))
    if len(t) < 3:
        return events
    dt = np.diff(t)
    dif = np.abs(np.diff(rgb, axis=0)).mean(axis=(1, 2, 3))
    # Chroma/luma salt-and-pepper bursts. Only score strong, transient texture with similar flanks.
    # Persistent corruption, ordinary coloured fabrics and scene cuts need other evidence.
    texture = np.mean(np.abs(np.diff(rgb, axis=1)), axis=(1, 2, 3))
    texture += np.mean(np.abs(np.diff(rgb, axis=2)), axis=(1, 2, 3))
    jump = (
        np.flatnonzero(
            (texture[1:-1] > 100)
            & (texture[1:-1] > 2 * np.maximum(texture[:-2], texture[2:]) + 10)
            & (dif[:-1] > 30)
            & (dif[1:] > 30)
            & (dt[:-1] < 1.5 / fps)
            & (dt[1:] < 1.5 / fps)
        )
        + 1
    )
    for i in jump:
        if np.abs(rgb[i - 1] - rgb[i + 1]).mean() < 15:
            events.append((t[i], ends[i], "noisy_corruption_candidate", 0.95, FULL))
    return events


def _rows(lo, hi, segments, native_bounds):
    """Sweep channel evidence, preserve true sub-frame boundary and source gaps."""
    changes = defaultdict(lambda: [[], []])
    changes[lo]
    changes[hi]
    lookup = {}

    def add(a, b, kind, density, box):
        a, b = max(lo, a), min(hi, b)
        if b - a < 1e-8:
            return
        # Coalesce arithmetic round-off at aligned PTS boundaries.
        a, b = max(lo, round(a, 8)), min(hi, round(b, 8))
        if b <= a:
            return
        idx = len(lookup)
        lookup[idx] = (kind, density, box)
        changes[a][1].append(idx)
        changes[b][0].append(idx)

    for a, b in native_bounds:
        add(a, b, "__observed", None, FULL)
    for seg in segments:
        add(*seg)
    active = {}
    tails = []
    pts = sorted(changes)
    for a, b in zip(pts, pts[1:]):
        for idx in changes[a][0]:
            active.pop(idx, None)
        for idx in changes[a][1]:
            active[idx] = lookup[idx]
        if b - a < 1e-8:
            continue
        covered = any(row[0] == "__observed" for row in active.values())
        scored = [(k, s, box) for k, s, box in active.values() if s is not None] if covered else []
        diagnostic = (
            sorted({k for k, s, _ in active.values() if s is None and not k.startswith("__")})
            if covered
            else ["unobserved_source_time"]
        )
        sev = _severity([(s, box) for _, s, box in scored]) if covered else None
        fields = dict(
            severity=round(sev, 6) if sev is not None else None,
            status="observed" if covered else "missing",
            defects=sorted({k for k, _, _ in scored}),
            diagnostics=diagnostic,
        )
        if (
            tails
            and all(tails[-1][k] == v for k, v in fields.items())
            and abs(tails[-1]["end_s"] - a) < 1e-7
        ):
            tails[-1]["end_s"] = float(b)
        else:
            tails.append(dict(start_s=float(a), end_s=float(b), **fields))
    return tails


def video_track_arrays(
    native_pts,
    rgb_thumbnails,
    sampled_pts,
    sampled_frames,
    *,
    fps,
    lo,
    hi,
    sample_fps=None,
    fixed_cadence=True,
    codec_scores=None,
    corrupt_pts=(),
):
    """Source seconds, uint8 RGB clock thumbnails; spatial samples are uint8 RGB/grayscale."""
    if not np.isfinite([fps, lo, hi]).all() or fps <= 0 or hi <= lo:
        raise ValueError("invalid source clock or query bounds")
    rate = fps if sample_fps is None else sample_fps
    if not np.isfinite(rate) or rate <= 0:
        raise ValueError("invalid spatial sample rate")
    t = np.asarray(native_pts, dtype=float)
    x = np.asarray(rgb_thumbnails)
    s = np.asarray(sampled_pts, dtype=float)
    if (
        t.ndim != 1
        or len(x) != len(t)
        or (len(t) and (x.dtype != np.uint8 or x.ndim != 4 or x.shape[-1] != 3))
    ):
        raise ValueError("native_rgb must be a uint8 RGB frame per timestamp")
    events = _corruption_evidence(t, x, fps)
    # A declared fixed-cadence gap supplies no image. For VFR, a presented frame is held to the
    # next PTS.
    native_ends = np.r_[t[1:], t[-1] + 1 / fps] if len(t) else np.array([])
    if fixed_cadence:
        native_ends = np.minimum(native_ends, t + 1 / fps)
    for ts in corrupt_pts:
        events.append((ts, ts + 1 / fps, "decoder_reported_corrupt", 1.0, FULL))
    spatial = visual_tracks(sampled_frames, s, view="camera", expected_fps=rate)
    for row in spatial:
        for field in ("candidates", "unresolved"):
            for c in row[field]:
                k = c["defect"]
                box = c["bbox_xyxy_norm"]
                if field == "unresolved":
                    name = "unresolved_" + k
                    density = None
                else:
                    name = k
                    density = (
                        0.98
                        if c["reference"] == "full_frame_clipping"
                        else STRENGTH[k] * min(1.0, c["severity"])
                    )
                for a, b in zip(c["evidence_pts_s"], c["support_end_pts_s"]):
                    events.append((a, b, name, density, box))
    sample_ends = np.minimum(np.r_[s[1:], s[-1] + 1 / rate], s + 1 / rate) if len(s) else []
    if codec_scores is not None:
        if len(codec_scores) != len(s):
            raise ValueError("native codec scores and spatial times differ")
        v = np.asarray(codec_scores, float)
        if not np.isfinite(v).all() or ((v < 0) | (v > 1)).any():
            raise ValueError("Invalid codec-grid evidence")
        for i, (a, b, value) in enumerate(zip(s, sample_ends, v)):
            # Grid evidence must recur across several samples; a single aligned edge is ambiguous.
            neighbors = np.abs(s - a) <= 0.26
            if neighbors.sum() >= 3:
                level = min(value, float(np.median(v[neighbors])))
                if level > 0.006:
                    density = min(0.75, (level - 0.006) * 10.0)
                    events.append((a, b, "codec_grid_candidate", float(density), FULL))
    if len(t):
        # Flag incomplete spatial observation separately from native frame availability.
        last = lo
        for a, b in zip(s, sample_ends):
            if b <= lo or a >= hi:
                continue
            if a > last + 1e-7:
                events.append((last, a, "spatial_sampling_gap", None, FULL))
            last = max(last, b)
        if last < hi - 1e-7:
            events.append((last, hi, "spatial_sampling_gap", None, FULL))
    return _rows(lo, hi, events, zip(t, native_ends))


def _decode(source, lo, hi):
    fps = source["fps"]
    stride = source.get("visual_stride", max(1, round(fps / 8)))
    if not isinstance(stride, int) or stride < 1:
        raise ValueError("visual_stride must be a positive integer")
    ts = []
    small = []
    sampled = []
    sp = []
    codec = []
    corrupt = []
    stereo = source.get("eye") in ("left", "right")
    with av.open(str(Path(source["path"]))) as con:
        stream = con.streams.video[0]
        stream.codec_context.thread_count = 2
        shift = source.get("offset_s", 0.0)
        con.seek(max(0, int((lo - shift) / stream.time_base)), stream=stream, backward=True)
        slot = None
        for f in con.decode(stream):
            if f.pts is None:
                raise ValueError("missing source PTS")
            t = float(f.pts * f.time_base) + shift
            if t < lo - 1e-8:
                continue
            if t >= hi - 1e-8:
                break
            ts.append(t)
            if f.is_corrupt:
                corrupt.append(t)

            def crop(w, h):
                img = f.reformat(
                    width=w * (2 if stereo else 1), height=h, format="rgb24"
                ).to_ndarray()
                if not stereo:
                    return img
                return img[:, :w] if source["eye"] == "left" else img[:, w:]

            small.append(crop(48, 32))
            current = int(np.floor((t + 1e-7) * fps / stride))
            if slot == current:
                continue
            slot = current
            sp.append(t)
            w = min(384, f.width // (2 if stereo else 1))
            sampled.append(crop(w, max(2, round(w * f.height / (f.width / (2 if stereo else 1))))))
            # Inspect true codec-grid alignment before any thumbnail resampling.
            if f.format.name in ("yuv420p", "yuvj420p", "yuv422p", "yuv444p", "nv12", "gray"):
                plane = f.planes[0]
                gray = np.frombuffer(plane, dtype=np.uint8).reshape(-1, plane.line_size)[
                    : f.height, : f.width
                ]
            else:
                gray = f.to_ndarray(format="gray")
            codec.append(codec_grid(gray, f.width, f.height, source.get("eye")))
    return ts, small, sp, sampled, codec, corrupt, fps / stride


def build_video_track(source, lo, hi):
    """Read a camera over an episode or excerpt once, in bounded-memory chunks with halos."""
    if not np.isfinite([lo, hi, source["fps"]]).all() or not 0 <= lo < hi or source["fps"] <= 0:
        raise ValueError("invalid source clock or query bounds")
    result = []
    for a in np.arange(lo, hi, 8.0):
        b = min(a + 8.0, hi)
        t, x, s, frames, codec, corrupt, rate = _decode(source, max(0.0, float(a) - 1.5), b + 1.5)
        result.extend(
            video_track_arrays(
                t,
                x,
                s,
                frames,
                fps=source["fps"],
                lo=a,
                hi=b,
                sample_fps=rate,
                fixed_cadence=source.get("fixed_cadence", True),
                codec_scores=codec,
                corrupt_pts=corrupt,
            )
        )
    return result


def unobserved(a, b, why):
    return dict(start_s=a, end_s=b, severity=None, status="missing", defects=[], diagnostics=[why])


def camera_track(source, lo, hi):
    """Track rows of one camera file; unreadable files or blocks are unobserved, never perfect."""
    if not Path(source["path"]).is_file():
        return [unobserved(lo, hi, "camera_file_unavailable")]
    try:
        return build_video_track(source, lo, hi)
    except (av.error.FFmpegError, OSError):
        # Recover independent decodable blocks. An affected block's coverage is conservative.
        recovered = []
        for a in np.arange(lo, hi, 8.0):
            b = min(a + 8.0, hi)
            try:
                recovered.extend(build_video_track(source, float(a), b))
            except (av.error.FFmpegError, OSError):
                recovered.append(unobserved(float(a), b, "unreadable_video_block"))
        return recovered
