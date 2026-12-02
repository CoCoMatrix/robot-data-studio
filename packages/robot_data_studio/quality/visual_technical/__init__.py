"""Visual-quality operator v1.0: camera technical quality as an absolute defect score.

Scores corruption, codec blocking, full-frame and local exposure, blur and pixelation per camera on
the source clock, with no per-dataset quota, so scores are comparable across datasets. Independent
of quality/visual_quality.py (frame metrics of the Web filter pipeline). CPU only and read-only on
source data. See README.md in this directory. The CLI module (run_operator) is run with
``python -m`` and is not imported here.
"""

from .cache import item_sources, score_item
from .spatial import visual_tracks
from .video import build_video_track, camera_track, codec_grid, video_track_arrays

VERSION = "visual-quality-v1.0"

__all__ = [
    "VERSION",
    "build_video_track",
    "camera_track",
    "codec_grid",
    "item_sources",
    "score_item",
    "video_track_arrays",
    "visual_tracks",
]
