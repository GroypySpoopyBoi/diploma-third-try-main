"""Baseline loading (optional, TUM-dataset-specific).

Provides stub methods that return None when baselines are not available.
This module is kept for API compatibility with the evaluation pipeline.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray


class BaselineLoader:
    """Loads ORB-SLAM / DSO baseline trajectories (TUM dataset only).

    Returns None for all methods when baselines are not found — the evaluation
    pipeline gracefully skips comparison in that case.
    """

    def __init__(self, baseline_dir: str | Path | None = None) -> None:
        self.baseline_dir = Path(baseline_dir) if baseline_dir else None

    def load_orb_slam_result(
        self, sequence_name: str, option: int = 0, direction: str = "forward",
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]] | None:
        return None  # Baselines not available

    def load_dso_result(
        self, sequence_name: str, option: int = 0, direction: str = "forward",
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]] | None:
        return None  # Baselines not available

    def list_available_baselines(self, sequence_name: str) -> dict[str, list[int]]:
        return {"orb_slam": [], "dso": []}
