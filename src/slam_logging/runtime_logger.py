"""Runtime performance logger — ultra-lightweight, zero dependencies."""

from __future__ import annotations

import os
import time
from threading import Lock
from typing import Any


class RuntimeLogger:
    """Tracks FPS, frame times, and counters.

    No file I/O — all data kept in memory.  Use ``get_summary()`` to
    retrieve metrics at the end of the run.
    """

    def __init__(
        self,
        log_dir: str = "logs",
        level: str = "INFO",
        log_format: str = "[{time}] [{level}] {message}",
    ) -> None:
        self._lock = Lock()
        self._frame_times: list[float] = []
        self._stage_times: dict[str, list[float]] = {}
        self._counters: dict[str, int] = {}
        self._start_time = time.perf_counter()
        self._total_frames = 0
        self._fps_history: list[float] = []
        self._log_dir = log_dir
        self._level = level

    # ------------------------------------------------------------------ #
    #  Log methods (no-op — data kept in memory)
    # ------------------------------------------------------------------ #

    def info(self, message: str, **kwargs: Any) -> None:
        pass  # No-op for performance

    def warning(self, message: str, **kwargs: Any) -> None:
        pass

    def error(self, message: str, **kwargs: Any) -> None:
        pass

    def debug(self, message: str, **kwargs: Any) -> None:
        pass

    # ------------------------------------------------------------------ #
    #  Performance tracking
    # ------------------------------------------------------------------ #

    def record_frame_time(self, processing_time: float) -> None:
        with self._lock:
            self._frame_times.append(processing_time)
            self._total_frames += 1
            if len(self._frame_times) > 300:
                self._frame_times = self._frame_times[-300:]
            fps = 1.0 / processing_time if processing_time > 0 else 0
            self._fps_history.append(fps)
            if len(self._fps_history) > 30:
                self._fps_history = self._fps_history[-30:]

    def record_stage_time(self, stage: str, duration: float) -> None:
        with self._lock:
            self._stage_times.setdefault(stage, []).append(duration)
            if len(self._stage_times[stage]) > 100:
                self._stage_times[stage] = self._stage_times[stage][-100:]

    def increment_counter(self, name: str, value: int = 1) -> None:
        with self._lock:
            self._counters[name] = self._counters.get(name, 0) + value

    def get_fps(self) -> float:
        with self._lock:
            if not self._fps_history:
                return 0.0
            return float(sum(self._fps_history[-10:]) / min(10, len(self._fps_history)))

    def get_average_frame_time(self) -> float:
        with self._lock:
            if not self._frame_times:
                return 0.0
            return float(sum(self._frame_times[-100:]) / min(100, len(self._frame_times)))

    def get_summary(self) -> dict[str, Any]:
        with self._lock:
            elapsed = time.perf_counter() - self._start_time
            return {
                "total_frames": self._total_frames,
                "elapsed_seconds": elapsed,
                "current_fps": self.get_fps(),
                "avg_frame_time_ms": self.get_average_frame_time() * 1000,
            }

    def log_periodic_summary(self) -> None:
        pass  # No-op

    def shutdown(self) -> None:
        pass  # Nothing to clean up
