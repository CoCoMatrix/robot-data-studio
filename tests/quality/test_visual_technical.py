"""Visual-quality operator checks on synthetic frames and synthetic videos only."""

import json
import pickle
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")
av = pytest.importorskip("av")
pytest.importorskip("PIL")

from robot_data_studio.quality.interval_score import Stream, summarize  # noqa: E402
from robot_data_studio.quality.visual_technical import (  # noqa: E402
    build_video_track,
    camera_track,
    codec_grid,
    item_sources,
    score_item,
    video_track_arrays,
    visual_tracks,
)
from robot_data_studio.quality.visual_technical.cache import remap  # noqa: E402
from robot_data_studio.quality.visual_technical.run_operator import build, score  # noqa: E402

H, W = 144, 192
CENTER = (1 / 3, 1 / 3, 2 / 3, 2 / 3)


def texture(i, fps):
    """Moving texture with coarse structure (keeps contrast when blurred) and fine edges."""
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    ph = 0.35 * i * 8 / fps
    coarse = 50 * np.sin(xx / 7 + ph) * np.sin(yy / 9)
    fine = 35 * np.sin(xx / 1.7 + 2 * ph) * np.sin(yy / 2.1 + ph)
    return np.clip(128 + coarse + fine, 0, 255)


def inject(img, defect):
    ys, xs = slice(H // 3, 2 * H // 3), slice(W // 3, 2 * W // 3)
    r = img[ys, xs]
    if defect == "underexposure":
        img[ys, xs] = 5
    elif defect == "overexposure":
        img[ys, xs] = 250
    elif defect == "blur":
        k = 9
        c = np.cumsum(np.cumsum(np.pad(r, k // 2 + 1, mode="edge"), 0), 1)
        img[ys, xs] = ((c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / k**2)[
            : r.shape[0], : r.shape[1]
        ]
    elif defect == "pixelation":
        h, w = r.shape[0] // 8 * 8, r.shape[1] // 8 * 8
        means = r[:h, :w].reshape(h // 8, 8, w // 8, 8).mean((1, 3))
        r[:h, :w] = np.kron(means, np.ones((8, 8)))
    elif defect == "black":
        img[:] = 0
    return img


def clip(n, fps, defect=None, span=(1.5, 2.5)):
    """RGB frames and PTS; the defect covers [span) seconds."""
    frames = []
    for i in range(n):
        img = texture(i, fps)
        rgb = np.repeat(img[:, :, None], 3, 2).astype(np.uint8)
        if defect and span[0] <= i / fps < span[1]:
            if defect == "green":
                rgb[:] = (0, 230, 0)
            else:
                rgb = np.repeat(inject(img, defect)[:, :, None], 3, 2).astype(np.uint8)
        frames.append(rgb)
    return frames, np.arange(n) / fps


def iou(a, b):
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def track(frames, pts, fps):
    """Run the per-view track on in-memory frames (native thumbnails + spatial samples)."""
    small = np.stack([f[::4, ::4][:32, :48] for f in frames])
    gray = [f[:, :, 1] for f in frames]
    codec = [codec_grid(g, W, H) for g in gray]
    return video_track_arrays(
        pts,
        small,
        pts,
        frames,
        fps=fps,
        lo=0.0,
        hi=len(pts) / fps,
        sample_fps=fps,
        codec_scores=codec,
    )


def write_mp4(path, frames, fps):
    with av.open(str(path), "w") as c:
        s = c.add_stream("mpeg4", rate=int(fps))
        s.width, s.height, s.pix_fmt, s.bit_rate = W, H, "yuv420p", 4_000_000
        for f in frames:
            for p in s.encode(av.VideoFrame.from_ndarray(f, format="rgb24")):
                c.mux(p)
        for p in s.encode():
            c.mux(p)


class DetectorTests(unittest.TestCase):
    def test_clean_moving_texture_has_no_candidates(self):
        frames, pts = clip(32, 8.0)
        rows = visual_tracks(frames, pts, view="cam", expected_fps=8.0)
        self.assertFalse([c for r in rows for c in r["candidates"]])

    def test_local_defects_are_localized_in_time_and_space(self):
        for defect in ("underexposure", "overexposure", "blur", "pixelation"):
            frames, pts = clip(32, 8.0, defect)
            rows = visual_tracks(frames, pts, view="cam", expected_fps=8.0)
            hits = [
                (r["start_s"], c) for r in rows for c in r["candidates"] if c["defect"] == defect
            ]
            self.assertTrue(hits, defect)
            self.assertTrue(all(1.5 <= t < 2.5 for t, _ in hits), defect)
            self.assertTrue(any(iou(c["bbox_xyxy_norm"], CENTER) >= 0.25 for _, c in hits), defect)

    def test_codec_grid_separates_blocking_from_smooth_content(self):
        rng = np.random.default_rng(1)
        blocks = np.kron(rng.integers(40, 220, (16, 16)), np.ones((8, 8))).astype(np.uint8)
        smooth = (np.add.outer(np.arange(128), np.arange(128)) % 256).astype(np.uint8)
        self.assertGreater(codec_grid(blocks, 128, 128), 0.5)
        self.assertEqual(codec_grid(smooth, 128, 128), 0.0)

    def test_black_second_is_full_frame_and_low_grade(self):
        fps = 8.0
        rows = track(*clip(32, fps, "black"), fps)
        black = [r for r in rows if "underexposure" in r["defects"]]
        self.assertTrue(black and all(1.5 <= r["start_s"] < 2.5 for r in black))
        s = summarize({"cam": Stream(rows)}, ["cam"], 1.5, 2.5, axis="video")
        self.assertLessEqual(s["grade"], 3)
        clean = summarize({"cam": Stream(rows)}, ["cam"], 0.0, 1.0, axis="video")
        self.assertEqual(clean["score"], 5.0)

    def test_green_frames_are_corruption(self):
        fps = 8.0
        rows = track(*clip(32, fps, "green", span=(2.0, 2.25)), fps)
        self.assertTrue(any("green_corruption_candidate" in r["defects"] for r in rows))

    def test_views_are_averaged(self):
        fps = 8.0
        bad = track(*clip(32, fps, "black"), fps)
        good = track(*clip(32, fps), fps)
        one = summarize({"a": Stream(bad)}, ["a"], 1.5, 2.5, axis="video")["score"]
        two = summarize({"a": Stream(bad), "b": Stream(good)}, ["a", "b"], 1.5, 2.5, axis="video")
        self.assertGreater(two["score"], one)
        self.assertLess(two["score"], 5.0)


class VideoFileTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.fps = 15.0
        self.path = Path(self.dir.name) / "cam.mp4"
        write_mp4(self.path, clip(60, self.fps, "black")[0], self.fps)

    def tearDown(self):
        self.dir.cleanup()

    def test_mp4_end_to_end(self):
        rows = build_video_track(dict(path=str(self.path), fps=self.fps), 0.0, 4.0)
        streams = {"cam": Stream(rows)}
        self.assertLessEqual(summarize(streams, ["cam"], 1.5, 2.5, axis="video")["grade"], 3)
        self.assertGreaterEqual(summarize(streams, ["cam"], 0.0, 1.0, axis="video")["score"], 4.5)

    def test_missing_file_is_unobserved_not_clean(self):
        rows = camera_track(dict(path=str(self.path) + ".missing", fps=self.fps), 0.0, 4.0)
        self.assertEqual(rows[0]["diagnostics"], ["camera_file_unavailable"])
        s = summarize({"cam": Stream(rows)}, ["cam"], 0.0, 4.0, axis="video")
        self.assertIsNone(s["score"])

    def test_build_and_score_round_trip(self):
        d = Path(self.dir.name)
        view = dict(path=str(self.path), fps=self.fps, eye=None, offset_s=0.0)
        manifest = dict(episode_id="ep", interval=[0.0, 4.0], views={"head": view})
        (d / "m.json").write_text(json.dumps(manifest))
        build(d / "m.json", d / "sidecar.json")
        whole = score(d / "sidecar.json")
        black = score(d / "sidecar.json", 1.5, 2.5)
        self.assertLess(whole["visual_quality"], 5.0)
        self.assertLessEqual(black["grade"], 3)
        self.assertGreater(black["defect_seconds"]["underexposure"], 0.5)

    def test_cache_item_provenance(self):
        item = Path(self.dir.name) / "item.pt"
        provenance = {"primary": {"video": str(self.path), "start_frame": 15, "fps": self.fps}}
        with zipfile.ZipFile(item, "w") as z:
            z.writestr("archive/data.pkl", pickle.dumps({"provenance": provenance, "labels": {}}))
        src = item_sources(item, t0=0.0)
        self.assertEqual(src["primary"]["kind"], "mp4")
        self.assertEqual(src["primary"]["start"], 15)
        # Segment [1, 3.5) s of the video: the black second sits at 0.5-1.5 s of the segment.
        r = score_item(item, 1.0, 3.5)
        self.assertEqual(r["views"], ["primary"])
        self.assertGreater(r["defects"]["underexposure"], 0.5)
        self.assertLessEqual(score_item(item, 1.0, 3.5, a=0.5, b=1.5)["grade"], 3)
        # Raw episode videos replace provenance entirely; an empty mapping means no camera.
        self.assertEqual(item_sources(item, 0.0, videos={}), {})
        self.assertEqual(remap("/mnt/ccmraw/a/b.mp4"), "/mnt/ccm-raw/a/b.mp4")


if __name__ == "__main__":
    unittest.main()
