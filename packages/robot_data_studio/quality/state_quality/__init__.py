"""State-quality operator v1.0: arm motion quality from measured joint state.

CPU only and read-only on source data. See README.md in this directory. The CLI module
(run_operator) is run with ``python -m`` and is not imported here.
"""

from .cache import load as load_cache_state
from .cache import score_item
from .evidence import episode_evidence
from .rules import removal_reasons, subtask_grade
from .window import score_window

VERSION = "state-quality-v1.0"

__all__ = [
    "VERSION",
    "episode_evidence",
    "load_cache_state",
    "removal_reasons",
    "score_item",
    "score_window",
    "subtask_grade",
]
