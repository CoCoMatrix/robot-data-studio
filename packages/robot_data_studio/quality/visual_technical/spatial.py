"""Local exposure, blur and pixelation candidates of one camera on its source PTS.

A 5 x 5 grid of overlapping tiles (30% of the frame each) on <=256 px luma. A tile counts only when
it is clearly worse than the same tile 0.24-1.26 s before and after (temporal support); stable dark
or flat regions stay ``unresolved`` diagnostics. Full-frame clipping is detected separately.
Offline, CPU only.
"""

from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy import ndimage

DEFECTS = ("underexposure", "overexposure", "blur", "pixelation")


@dataclass
class Features:
    pts: np.ndarray
    boxes: np.ndarray
    mean: np.ndarray
    contrast: np.ndarray
    dark: np.ndarray
    bright: np.ndarray
    edge: np.ndarray
    blur: np.ndarray
    grid: np.ndarray
    global_dark: np.ndarray
    global_bright: np.ndarray


def _gray(frame):
    f = np.asarray(frame)
    if f.dtype != np.uint8 or not (f.ndim == 2 or f.ndim == 3 and f.shape[2] == 3):
        raise ValueError("Each frame must be uint8 grayscale or RGB.")
    if min(f.shape[:2]) < 32:
        raise ValueError("Minimum frame height and width are 32 pixels.")
    im = Image.fromarray(f).convert("L")
    w, h = im.size
    factor = min(1.0, 256 / max(w, h))
    if factor < 1.0:
        im = im.resize((max(1, round(w * factor)), max(1, round(h * factor))), Image.Resampling.BOX)
    if min(im.size) < 24:
        raise ValueError("Very elongated input: split packed camera images first.")
    return np.asarray(im, dtype=np.float32)


def _geometry(shape):
    h, w = shape
    th, tw = round(h * 0.30), round(w * 0.30)
    xs, ys = np.meshgrid(
        np.linspace(0, w - tw, 5).round().astype(int), np.linspace(0, h - th, 5).round().astype(int)
    )
    rectangles = np.stack(
        (xs.ravel() / w, ys.ravel() / h, (xs.ravel() + tw) / w, (ys.ravel() + th) / h), axis=1
    )
    # The inner tile avoids counting a transition just outside the inspected region.
    ix = xs.ravel()[:, None, None] + np.arange(1, tw - 1)[None, None, :]
    iy = ys.ravel()[:, None, None] + np.arange(1, th - 1)[None, :, None]
    return rectangles, iy, ix


def _periodic(lines, period):
    n = lines.shape[1] // period
    if n < 3:
        return np.zeros(len(lines))
    phases = lines[:, : n * period].reshape(len(lines), n, period).mean(axis=1)
    maximum = phases.max(axis=1)
    return (maximum - np.median(phases, axis=1)) / (maximum + 5.0)


def _features(v, iy, ix):
    tiles = v[iy, ix]
    dx = np.abs(np.diff(tiles, axis=2)).mean(axis=1)
    dy = np.abs(np.diff(tiles, axis=1)).mean(axis=2)
    grid = np.maximum.reduce([np.minimum(_periodic(dx, k), _periodic(dy, k)) for k in range(3, 14)])

    def gradient(img):
        return (np.abs(ndimage.sobel(img, axis=0)) + np.abs(ndimage.sobel(img, axis=1))) * 0.125

    grad = gradient(v)[iy, ix]
    smooth_grad = gradient(ndimage.gaussian_filter(v, 1.1))[iy, ix]
    axes = (1, 2)
    contrast = tiles.std(axis=axes)
    edge = grad.mean(axis=axes)
    blur = np.minimum(grad, smooth_grad).mean(axis=axes) / (edge + 0.001)
    blur *= np.minimum(1.0, contrast / 12.0) * np.minimum(1.0, edge / 0.8)
    return (
        tiles.mean(axis=axes),
        contrast,
        (tiles <= 15).mean(axis=axes),
        (tiles >= 240).mean(axis=axes),
        edge,
        blur,
        grid,
        (v <= 15).mean(),
        (v >= 240).mean(),
    )


def extract_features(frames, pts_s):
    """Shared feature extraction for the public interface and paired ablation."""
    pts = np.asarray(pts_s, dtype=float)
    if pts.ndim != 1 or not np.isfinite(pts).all() or (np.diff(pts) <= 0).any():
        raise ValueError(
            "PTS must be finite, one per frame, strictly increasing in source seconds."
        )
    rows = []
    shape = None
    for frame in frames:
        v = _gray(frame)
        if shape is None:
            shape = v.shape
            boxes, iy, ix = _geometry(shape)
        if v.shape != shape:
            raise ValueError(
                "All frames in a camera series must have matching processed dimensions."
            )
        rows.append(_features(v, iy, ix))
    if len(rows) != len(pts):
        raise ValueError("PTS/frame length mismatch.")
    if not rows:
        return None
    return Features(pts, boxes, *(np.asarray(col) for col in zip(*rows)))


def _evidence(f, use_context):
    n, nt = f.mean.shape
    base = {
        "underexposure": f.dark >= 0.38,
        "overexposure": f.bright >= 0.22,
        "blur": f.blur >= 0.79,
        "pixelation": f.grid >= 0.45,
    }
    scored = {
        "underexposure": f.dark,
        "overexposure": f.bright,
        "blur": f.blur,
        "pixelation": f.grid,
    }
    eligible = np.zeros(n, dtype=bool)
    if not use_context:
        return base, base, scored, eligible
    accepted = {k: np.zeros((n, nt), dtype=bool) for k in DEFECTS}
    for i, t in enumerate(f.pts):
        delta = np.abs(f.pts - t)
        refs = (delta >= 0.24) & (delta <= 1.26)
        if refs.sum() < 3:
            continue
        eligible[i] = True
        # The frame under inspection is excluded. Each statistic is computed in the same image tile.
        light_ref = np.percentile(f.mean[refs], 75, axis=0)
        dark_ref = np.percentile(f.mean[refs], 25, axis=0)
        edge_ref = np.percentile(f.edge[refs], 75, axis=0)
        before_blur = np.percentile(f.blur[refs], 25, axis=0)
        before_grid = np.percentile(f.grid[refs], 25, axis=0)
        dark_gain = f.dark[i] - np.percentile(f.dark[refs], 25, axis=0)
        bright_gain = f.bright[i] - np.percentile(f.bright[refs], 25, axis=0)
        accepted["underexposure"][i] = (
            base["underexposure"][i] & (dark_gain >= 0.17) & (light_ref - f.mean[i] >= 16)
        )
        accepted["overexposure"][i] = (
            base["overexposure"][i] & (bright_gain >= 0.12) & (f.mean[i] - dark_ref >= 16)
        )
        accepted["blur"][i] = (
            base["blur"][i]
            & (f.blur[i] - before_blur >= 0.055)
            & (edge_ref >= 2.0)
            & (f.edge[i] < edge_ref * 0.83)
        )
        accepted["pixelation"][i] = base["pixelation"][i] & (f.grid[i] - before_grid >= 0.12)
    return accepted, base, scored, eligible


def _iou(a, b):
    w, h = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))
    intersection = w * h
    return intersection / (np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - intersection)


def _supported_duration(t, hits, lo, hi, step):
    # Timestamp support never bridges an observed missing interval.
    end = np.minimum(t + step, np.r_[t[1:], np.inf])
    return float(np.maximum(0, np.minimum(end[hits], hi) - np.maximum(t[hits], lo)).sum())


def _candidate(kind, box, positions, weights, pts, lo, hi, step, reference):
    a, b, c, d = map(float, box)
    ends = np.minimum(pts + step, np.r_[pts[1:], np.inf])
    return {
        "defect": kind,
        "bbox_xyxy_norm": [a, b, c, d],
        "area_fraction": (c - a) * (d - b),
        "severity": float(np.median(weights[positions])),
        "confidence": {
            "local_temporal_change": "temporal_support",
            "full_frame_clipping": "global_clipping",
            "spatial_only": "spatial_only",
            "ambiguous_texture_or_context": "unknown",
        }[reference],
        "first_pts_s": float(pts[positions[0]]),
        "last_pts_s": float(pts[positions[-1]]),
        "evidence_pts_s": pts[positions].tolist(),
        "support_end_pts_s": np.minimum(ends[positions], hi).tolist(),
        "n_evidence_frames": len(positions),
        "covered_s": _supported_duration(pts, positions, lo, hi, step),
        "reference": reference,
    }


def summarize_features(features, *, view, expected_fps=None, bin_s=0.5, use_context=True):
    """Aggregate on a source-time grid aligned to zero.

    use_context=False is the identical spatial-only ablation.
    """
    if not isinstance(view, str) or not view:
        raise ValueError("A camera view name is required.")
    if (
        not np.isfinite(bin_s)
        or bin_s <= 0
        or expected_fps is not None
        and (not np.isfinite(expected_fps) or expected_fps <= 0)
    ):
        raise ValueError("Bin size and supplied sampling rate must be positive.")
    if features is None:
        return []
    f = features
    t = f.pts
    dt = np.diff(t)
    step = (
        1 / expected_fps if expected_fps is not None else (float(np.median(dt)) if len(dt) else 0.0)
    )
    accepted, base, scored, eligible = _evidence(f, use_context)
    grouped = np.floor(t / bin_s + 1e-9).astype(int)
    rows = []
    for k in range(grouped[0], grouped[-1] + 1):
        lo, hi = float(k * bin_s), float((k + 1) * bin_s)
        at = np.flatnonzero(grouped == k)
        cover = _supported_duration(t, np.arange(len(t)), lo, hi, step)
        row = {
            "view": view,
            "start_s": lo,
            "end_s": hi,
            "n_frames": int(len(at)),
            "sampled_pts_s": t[at].tolist(),
            "coverage_fraction": min(1.0, cover / bin_s),
            "reference_frames_available_n": int(eligible[at].sum()),
            "candidates": [],
            "unresolved": [],
            "status": "observed",
        }
        enough = len(at) >= 2 and cover >= 0.45 * bin_s
        if not enough:
            row["status"] = "insufficient_sampling"
        for kind, full in (("underexposure", f.global_dark), ("overexposure", f.global_bright)):
            hit = at[full[at] >= 0.96]
            if enough and len(hit) >= 2:
                row["candidates"].append(
                    _candidate(
                        kind, (0, 0, 1, 1), hit, full, t, lo, hi, step, "full_frame_clipping"
                    )
                )
        for kind in DEFECTS:
            raw = base[kind][at]
            if not raw.any():
                continue
            confirmed = accepted[kind][at]
            n_hits = confirmed.sum(axis=0)
            rank = np.where(confirmed, scored[kind][at], 0).sum(axis=0)
            kept = []
            if enough and not any(c["defect"] == kind for c in row["candidates"]):
                for idx in np.argsort(-rank):
                    if n_hits[idx] < 2 or any(_iou(f.boxes[idx], f.boxes[b]) > 0.25 for b in kept):
                        continue
                    hit = at[confirmed[:, idx]]
                    reference = "local_temporal_change" if use_context else "spatial_only"
                    row["candidates"].append(
                        _candidate(
                            kind,
                            f.boxes[idx],
                            hit,
                            scored[kind][:, idx],
                            t,
                            lo,
                            hi,
                            step,
                            reference,
                        )
                    )
                    kept.append(idx)
                    if len(kept) == 2:
                        break
            if use_context and not any(c["defect"] == kind for c in row["candidates"]):
                top = int(np.argmax(np.where(raw, scored[kind][at], 0).sum(axis=0)))
                hit = at[raw[:, top]]
                if len(hit) >= 2:
                    row["unresolved"].append(
                        _candidate(
                            kind,
                            f.boxes[top],
                            hit,
                            scored[kind][:, top],
                            t,
                            lo,
                            hi,
                            step,
                            "ambiguous_texture_or_context",
                        )
                    )
        if enough:
            if row["candidates"]:
                row["status"] = "candidate"
            elif row["unresolved"] or eligible[at].sum() < 2 and use_context:
                row["status"] = "unknown"
        rows.append(row)
    return rows


def visual_tracks(frames, pts_s, *, view, expected_fps=None, bin_s=0.5):
    """Per-camera [start_s,end_s) records.

    expected_fps describes the supplied samples, not the source stream nominal FPS. Input is a
    grayscale or RGB uint8 series with original PTS in seconds. Include nearby context in each call
    (at least 1.26 s on both sides for chunks) and keep only the chunk's central bins. No state is
    shared across calls. For an empty series there is no time interval to describe, so the result
    is [].
    """
    return summarize_features(
        extract_features(frames, pts_s), view=view, expected_fps=expected_fps, bin_s=bin_s
    )
