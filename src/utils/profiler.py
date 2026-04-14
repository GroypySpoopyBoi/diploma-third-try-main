"""Performance profiling utilities."""

from __future__ import annotations

import time
from collections import defaultdict
from contextlib import contextmanager
from typing import Any


class Profiler:
    """Performance profiler for timing code sections."""

    def __init__(self) -> None:
        self._timings: dict[str, list[float]] = defaultdict(list)
        self._active: dict[str, float] = {}

    @contextmanager
    def measure(self, name: str) -> Any:
        """Context manager to measure execution time of a code block.

        Usage:
            with profiler.measure("feature_extraction"):
                extract_features(image)
        """
        start = time.perf_counter()
        self._active[name] = start
        try:
            yield
        finally:
            elapsed = time.perf_counter() - start
            self._timings[name].append(elapsed)
            if name in self._active:
                del self._active[name]

    def get_stats(self, name: str) -> dict[str, float]:
        """Get timing statistics for a named section.

        Returns:
            Dict with mean, std, min, max, count
        """
        if name not in self._timings:
            return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0, "count": 0}

        import numpy as np
        times = np.array(self._timings[name])
        return {
            "mean": float(np.mean(times)),
            "std": float(np.std(times)),
            "min": float(np.min(times)),
            "max": float(np.max(times)),
            "count": len(times),
            "total": float(np.sum(times)),
        }

    def get_all_stats(self) -> dict[str, dict[str, float]]:
        """Get timing statistics for all measured sections."""
        return {name: self.get_stats(name) for name in self._timings}

    def reset(self) -> None:
        """Clear all timing data."""
        self._timings.clear()
        self._active.clear()

    def get_current_fps(self) -> float:
        """Estimate current FPS based on recent timing of 'frame' section."""
        if "frame" not in self._timings or not self._timings["frame"]:
            return 0.0
        import numpy as np
        recent = self._timings["frame"][-30:]  # Last 30 frames
        mean_time = float(np.mean(recent))
        if mean_time < 1e-10:
            return float("inf")
        return 1.0 / mean_time
