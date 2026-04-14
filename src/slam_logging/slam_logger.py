"""SLAM-specific logger — ultra-lightweight, zero dependencies."""

from __future__ import annotations

import os
from threading import Lock
from typing import Any

import numpy as np


class SLAMLogger:
    """Tracks SLAM events in memory only.  No file I/O."""

    def __init__(
        self,
        log_dir: str = "logs",
        level: str = "INFO",
        log_format: str = "[{time}] [{level}] {message}",
        save_trajectory: bool = True,
    ) -> None:
        self._lock = Lock()
        self._save_trajectory = save_trajectory
        self._level = level

        self._keyframes: list[dict[str, Any]] = []
        self._map_points_count: list[int] = []
        self._loop_closures: list[dict[str, Any]] = []
        self._ba_results: list[dict[str, Any]] = []

        self._current_frame_id = 0
        self._tracking_status = "UNKNOWN"
        self._poses: list[tuple[float, float, float, float]] = []

    # ------------------------------------------------------------------ #
    #  No-op logging (data kept in memory for get_summary / trajectory)
    # ------------------------------------------------------------------ #

    def info(self, message: str, **kwargs: Any) -> None:
        pass

    def warning(self, message: str, **kwargs: Any) -> None:
        pass

    def error(self, message: str, **kwargs: Any) -> None:
        pass

    def debug(self, message: str, **kwargs: Any) -> None:
        pass

    # ------------------------------------------------------------------ #
    #  SLAM event logging
    # ------------------------------------------------------------------ #

    def log_pose(self, frame_id: int, pose: np.ndarray, inliers: int, quality: str) -> None:
        x, y, z = float(pose[0, 3]), float(pose[1, 3]), float(pose[2, 3])
        with self._lock:
            self._current_frame_id = frame_id
            self._tracking_status = quality
        if self._save_trajectory:
            import time
            self._poses.append((time.time(), x, y, z))

    def log_keyframe(self, frame_id: int, n_points: int, n_matches: int, is_selected: bool) -> None:
        with self._lock:
            self._keyframes.append({
                "frame_id": frame_id, "n_points": n_points,
                "n_matches": n_matches, "is_keyframe": is_selected,
            })

    def log_map_update(self, n_added: int, n_removed: int, total: int) -> None:
        with self._lock:
            self._map_points_count.append(total)

    def log_loop_closure(
        self, current: int, matched: int, confidence: float, correction: np.ndarray
    ) -> None:
        with self._lock:
            self._loop_closures.append({
                "current": current, "matched": matched,
                "confidence": float(confidence),
            })

    def log_bundle_adjustment(
        self, n_frames: int, n_points: int, n_iter: int,
        init_err: float, final_err: float,
    ) -> None:
        with self._lock:
            self._ba_results.append({
                "frames": n_frames, "points": n_points, "iterations": n_iter,
                "init_err": init_err, "final_err": final_err,
            })

    def log_relocalization(self, frame_id: int, matched_frame: int, inliers: int) -> None:
        with self._lock:
            self._tracking_status = "TRACKING"

    def log_tracking_lost(self, frame_id: int, reason: str = "") -> None:
        with self._lock:
            self._tracking_status = "LOST"

    # ------------------------------------------------------------------ #
    #  Stats
    # ------------------------------------------------------------------ #

    def get_map_stats(self) -> dict[str, Any]:
        with self._lock:
            if not self._map_points_count:
                return {"current": 0, "avg": 0.0, "max": 0, "min": 0}
            c = self._map_points_count
            return {"current": c[-1], "avg": float(sum(c)/len(c)), "max": max(c), "min": min(c)}

    def get_keyframe_count(self) -> int:
        with self._lock:
            return sum(1 for k in self._keyframes if k.get("is_keyframe"))

    def get_loop_closure_count(self) -> int:
        with self._lock:
            return len(self._loop_closures)

    def get_tracking_status(self) -> str:
        with self._lock:
            return self._tracking_status

    def get_summary(self) -> dict[str, Any]:
        return {
            "current_frame": self._current_frame_id,
            "tracking_status": self._tracking_status,
            "map_stats": self.get_map_stats(),
            "keyframe_count": self.get_keyframe_count(),
            "loop_closure_count": self.get_loop_closure_count(),
            "ba_count": len(self._ba_results),
        }

    def save_trajectory(self) -> None:
        """Write trajectory to TUM-format file if log_dir was provided."""
        if not self._save_trajectory or not self._poses:
            return
        try:
            path = os.path.join(self._log_dir, "trajectory.txt")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                for ts, x, y, z in self._poses:
                    f.write(f"{ts:.6f} {x:.6f} {y:.6f} {z:.6f} 0 0 0 1\n")
        except Exception:
            pass

    def shutdown(self) -> None:
        self.save_trajectory()
