"""Mapping module.

Manages:
- Sliding window of recent keyframes (with full keypoint + descriptor data)
- Bounded map point storage (3D points with observations)
- Efficient 3D-2D correspondence lookup for PnP
- Voxel occupancy grid for density-based visualization

Design:
  Map points are stored individually (limited by max_points) so that PnP
  can find 3D-2D correspondences.  An occupancy grid is maintained in
  parallel for visualization / density analysis.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray


# ---------------------------------------------------------------------------
#  Data classes
# ---------------------------------------------------------------------------

@dataclass
class MapPoint:
    """A single 3D map point."""
    position: NDArray[np.float64]   # (3,) world coordinates
    n_observations: int = 0
    is_outlier: bool = False


@dataclass
class Keyframe:
    """A keyframe — stores pose, keypoints, and optionally descriptors."""
    frame_id: int
    pose: NDArray[np.float64]           # 4×4 world-to-camera
    keypoints: NDArray[np.float32]      # (N, 2) pixel coords
    descriptors: NDArray[np.float32] | None = None
    timestamp: float = 0.0


class OccupancyGrid:
    """3D voxel grid for density-based visualization.

    Points are absorbed into cells.  Each cell accumulates a point count.
    The grid is bounded by max_cells — lowest-density cells are pruned.
    """

    def __init__(
        self,
        cell_size: float = 0.5,
        max_cells: int = 50000,
    ) -> None:
        self.cell_size = cell_size
        self.max_cells = max_cells
        # (ix, iy, iz) → count
        self._cells: dict[tuple[int, int, int], int] = {}
        self._total_points = 0

    def add_points(self, positions: NDArray[np.float64]) -> None:
        if len(positions) == 0:
            return
        indices = np.floor(positions / self.cell_size).astype(np.int64)
        for ix, iy, iz in indices:
            key = (int(ix), int(iy), int(iz))
            self._cells[key] = self._cells.get(key, 0) + 1
            self._total_points += 1
        if len(self._cells) > self.max_cells:
            self._prune()

    def _prune(self) -> None:
        target = self.max_cells // 2
        sorted_cells = sorted(self._cells.items(), key=lambda x: x[1])
        n_remove = len(self._cells) - target
        for key, count in sorted_cells[:n_remove]:
            self._total_points -= count
            del self._cells[key]

    def get_dense_cells(
        self, min_density: int = 3,
    ) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
        if not self._cells:
            return np.empty((0, 3), dtype=np.float64), np.empty(0, dtype=np.int64)
        keys, densities = [], []
        for (ix, iy, iz), count in self._cells.items():
            if count >= min_density:
                keys.append((ix, iy, iz))
                densities.append(count)
        if not keys:
            return np.empty((0, 3), dtype=np.float64), np.empty(0, dtype=np.int64)
        centers = np.array(keys, dtype=np.float64) * self.cell_size + self.cell_size / 2
        return centers, np.array(densities, dtype=np.int64)

    def get_all_cells(
        self,
    ) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
        if not self._cells:
            return np.empty((0, 3), dtype=np.float64), np.empty(0, dtype=np.int64)
        keys = list(self._cells.keys())
        densities = list(self._cells.values())
        centers = np.array(keys, dtype=np.float64) * self.cell_size + self.cell_size / 2
        return centers, np.array(densities, dtype=np.int64)

    def clear(self) -> None:
        self._cells.clear()
        self._total_points = 0

    @property
    def n_cells(self) -> int:
        return len(self._cells)

    @property
    def n_points(self) -> int:
        return self._total_points


# ---------------------------------------------------------------------------
#  MapManager
# ---------------------------------------------------------------------------

class MapManager:
    """Manages keyframes and 3D map points with bounded memory.

    Architecture:
    - Sliding window of recent keyframes keeps full keypoint + descriptor data
    - Older keyframes retain only pose (for trajectory display)
    - Map points are kept in a bounded list for PnP matching
    - An occupancy grid runs in parallel for density visualization
    """

    def __init__(
        self,
        max_points: int = 5000,
        max_reprojection_error: float = 3.0,
        sliding_window_size: int = 15,
        grid_cell_size: float = 0.5,
        grid_max_cells: int = 50000,
    ) -> None:
        self.max_points = max_points
        self.max_reprojection_error = max_reprojection_error
        self.sliding_window_size = sliding_window_size

        # Map points list
        self._points: list[MapPoint] = []
        self._next_point_id = 0

        # Keyframes (sliding window)
        self._keyframes: list[Keyframe] = []
        self._frames_since_last_keyframe = 0

        # Occupancy grid
        self.grid = OccupancyGrid(cell_size=grid_cell_size, max_cells=grid_max_cells)

        # Spatial index:  point_id → list of (kf_frame_id, kp_index)
        self._point_observations: dict[int, list[tuple[int, int]]] = {}

        # Reverse index: (kf_frame_id, kp_index) → point_id
        self._kf_kp_to_point: dict[tuple[int, int], int] = {}

        # Cache for keyframe selection
        self._last_keyframe_pose: NDArray[np.float64] | None = None
        self._last_keyframe_kp_count: int = 0

        # Cached ORB extractor for correspondence matching (avoid repeated creation)
        self._matcher: Any = None

        # Statistics
        self.n_points_added = 0
        self.n_points_removed = 0
        self.n_keyframes_evicted = 0

    # -- Properties -------------------------------------------------------

    @property
    def n_points(self) -> int:
        return sum(1 for p in self._points if not p.is_outlier)

    @property
    def n_keyframes(self) -> int:
        return len(self._keyframes)

    @property
    def points_array(self) -> NDArray[np.float64]:
        if not self._points:
            return np.empty((0, 3), dtype=np.float64)
        return np.array(
            [p.position for p in self._points if not p.is_outlier],
            dtype=np.float64,
        )

    @property
    def keyframes(self) -> list[Keyframe]:
        return list(self._keyframes)

    @property
    def frames_since_last_keyframe(self) -> int:
        return self._frames_since_last_keyframe

    def increment_frame_counter(self) -> None:
        """Call once per processed frame to track time since last keyframe."""
        self._frames_since_last_keyframe += 1

    # -- Keyframe management -----------------------------------------------

    def add_keyframe(
        self,
        frame_id: int,
        pose: NDArray[np.float64],
        keypoints: NDArray[np.float32],
        descriptors: NDArray[np.float32] | None = None,
        timestamp: float = 0.0,
    ) -> None:
        kf = Keyframe(
            frame_id=frame_id,
            pose=pose.copy(),
            keypoints=keypoints.copy(),
            descriptors=descriptors.copy() if descriptors is not None else None,
            timestamp=timestamp,
        )
        self._keyframes.append(kf)
        self._last_keyframe_pose = pose.copy()
        self._last_keyframe_kp_count = len(keypoints)
        self._frames_since_last_keyframe = 0
        self._enforce_sliding_window()

    def _enforce_sliding_window(self) -> None:
        """Evict oldest keyframes beyond the sliding window, clearing their
        keypoint data but retaining pose for trajectory display."""
        if self.n_keyframes <= self.sliding_window_size:
            return

        while self.n_keyframes > self.sliding_window_size:
            old_kf = self._keyframes.pop(0)
            # Remove spatial index entries for this keyframe
            keys_to_remove = [
                k for k in self._kf_kp_to_point if k[0] == old_kf.frame_id
            ]
            for k in keys_to_remove:
                del self._kf_kp_to_point[k]
            # Clear keypoint data (pose stays for trajectory)
            old_kf.keypoints = np.empty((0, 2), dtype=np.float32)
            old_kf.descriptors = None
            self.n_keyframes_evicted += 1

    # -- Map point management ----------------------------------------------

    def add_map_points(
        self,
        positions: NDArray[np.float64],
        keyframe_ids: list[int],
        keypoint_indices: list[int],
    ) -> list[int]:
        """Add 3D points to the map.

        Args:
            positions: (N, 3) world coordinates
            keyframe_ids: which keyframe each point was observed from
            keypoint_indices: keypoint index within that keyframe

        Returns:
            List of assigned point IDs.
        """
        if len(positions) == 0:
            return []

        # Absorb into occupancy grid
        self.grid.add_points(positions)

        # Evict old points if at capacity
        n_new = len(positions)
        if self.n_points + n_new > self.max_points:
            self._remove_oldest_points(self.n_points + n_new - self.max_points)

        point_ids = []
        for i in range(n_new):
            pt = MapPoint(position=positions[i].copy(), n_observations=1)
            self._points.append(pt)
            pid = self._next_point_id
            self._next_point_id += 1
            self.n_points_added += 1
            point_ids.append(pid)

            kf_id = keyframe_ids[i] if i < len(keyframe_ids) else -1
            kp_idx = keypoint_indices[i] if i < len(keypoint_indices) else -1
            if kf_id >= 0 and kp_idx >= 0:
                obs_key = (kf_id, kp_idx)
                self._point_observations.setdefault(pid, []).append(obs_key)
                self._kf_kp_to_point[obs_key] = pid

        return point_ids

    # -- 3D-2D correspondences for PnP ------------------------------------

    def _get_matcher(self):
        """Lazily create and cache an ORB matcher."""
        if self._matcher is None:
            from src.core.features import ORBExtractor
            self._matcher = ORBExtractor(max_keypoints=2048)
        return self._matcher

    def find_correspondences_for_pnp(
        self,
        curr_keypoints: NDArray[np.float32],
        curr_descriptors: NDArray[np.float32] | None,
        max_keyframes: int = 10,
    ) -> tuple[NDArray[np.float64], NDArray[np.float32]]:
        """Find 3D-2D correspondences by matching current frame against
        recent keyframes that have associated 3D points.

        Returns (points_3d Nx3, points_2d Nx2).
        """
        if self.n_points == 0 or not self._keyframes:
            return np.empty((0, 3), dtype=np.float64), np.empty((0, 2), dtype=np.float32)

        if curr_descriptors is None:
            return np.empty((0, 3), dtype=np.float64), np.empty((0, 2), dtype=np.float32)

        matcher = self._get_matcher()

        points_3d_list: list[NDArray[np.float64]] = []
        points_2d_list: list[NDArray[np.float32]] = []
        used_points: set[int] = set()

        # Iterate over recent keyframes (most recent first)
        recent_kfs = self._keyframes[-max_keyframes:]
        for kf in reversed(recent_kfs):
            if kf.keypoints is None or len(kf.keypoints) < 8:
                continue
            if kf.descriptors is None:
                continue

            try:
                idx1, idx2, _ = matcher.match(
                    kf.keypoints, kf.descriptors,
                    curr_keypoints, curr_descriptors,
                    threshold=0.1,
                )
            except Exception:
                continue

            if len(idx1) < 6:
                continue

            for i_ref, i_curr in zip(idx1, idx2):
                pid = self._kf_kp_to_point.get((kf.frame_id, int(i_ref)))
                if pid is None or pid in used_points:
                    continue
                pt = self._points[pid]
                if pt.is_outlier:
                    continue
                points_3d_list.append(pt.position)
                points_2d_list.append(curr_keypoints[i_curr])
                used_points.add(pid)

            if len(points_3d_list) >= 50:
                break

        if not points_3d_list:
            return np.empty((0, 3), dtype=np.float64), np.empty((0, 2), dtype=np.float32)

        return (
            np.array(points_3d_list, dtype=np.float64),
            np.array(points_2d_list, dtype=np.float32),
        )

    def find_correspondences_for_pnp_from_kf(
        self,
        curr_keypoints: NDArray[np.float32],
        curr_descriptors: NDArray[np.float32] | None,
        kf: Keyframe,
    ) -> tuple[NDArray[np.float64], NDArray[np.float32]]:
        """Find 3D-2D correspondences by matching against a *specific* keyframe."""
        if self.n_points == 0 or kf.keypoints is None or len(kf.keypoints) < 8:
            return np.empty((0, 3), dtype=np.float64), np.empty((0, 2), dtype=np.float32)

        if kf.descriptors is None or curr_descriptors is None:
            return np.empty((0, 3), dtype=np.float64), np.empty((0, 2), dtype=np.float32)

        matcher = self._get_matcher()
        try:
            idx1, idx2, _ = matcher.match(
                kf.keypoints, kf.descriptors,
                curr_keypoints, curr_descriptors,
                threshold=0.1,
            )
        except Exception:
            return np.empty((0, 3), dtype=np.float64), np.empty((0, 2), dtype=np.float32)

        points_3d_list: list[NDArray[np.float64]] = []
        points_2d_list: list[NDArray[np.float32]] = []

        for i_ref, i_curr in zip(idx1, idx2):
            pid = self._kf_kp_to_point.get((kf.frame_id, int(i_ref)))
            if pid is None:
                continue
            pt = self._points[pid]
            if pt.is_outlier:
                continue
            points_3d_list.append(pt.position)
            points_2d_list.append(curr_keypoints[i_curr])

        if not points_3d_list:
            return np.empty((0, 3), dtype=np.float64), np.empty((0, 2), dtype=np.float32)

        return (
            np.array(points_3d_list, dtype=np.float64),
            np.array(points_2d_list, dtype=np.float32),
        )

    # -- Keyframe selection ------------------------------------------------

    def should_select_keyframe(
        self,
        current_pose: NDArray[np.float64],
        current_keypoints: NDArray[np.float32],
        min_distance: float = 0.1,
        max_frames_gap: int = 30,
        frames_since_last: int = 0,
    ) -> bool:
        """Decide whether the current frame should become a keyframe."""
        # No previous keyframe — always select
        if not self._keyframes:
            return True

        # Time gap — forced selection
        if frames_since_last >= max_frames_gap:
            return True

        # Hard minimum gap
        if frames_since_last < 5:
            return False

        # Translation threshold
        if self._last_keyframe_pose is not None:
            dist = float(np.linalg.norm(
                current_pose[:3, 3] - self._last_keyframe_pose[:3, 3]
            ))
            if dist >= min_distance:
                return True

        # Scene change (keypoint count change)
        kp_change = abs(
            1.0 - len(current_keypoints) / max(self._last_keyframe_kp_count, 1)
        )
        if kp_change > 0.4:
            return True

        return False

    # -- Point filtering ---------------------------------------------------

    def filter_points(self, max_points: int | None = None) -> int:
        limit = max_points if max_points is not None else self.max_points
        if self.n_points <= limit:
            return 0
        return self._remove_oldest_points(self.n_points - limit)

    def _remove_oldest_points(self, n: int) -> int:
        removed = 0
        for pt in self._points:
            if removed >= n:
                break
            if not pt.is_outlier:
                pt.is_outlier = True
                self.n_points_removed += 1
                removed += 1
        return removed

    def clear(self) -> None:
        self._points.clear()
        self._keyframes.clear()
        self._next_point_id = 0
        self._point_observations.clear()
        self._kf_kp_to_point.clear()
        self._last_keyframe_pose = None
        self._last_keyframe_kp_count = 0
        self._frames_since_last_keyframe = 0
        self._matcher = None
        self.grid.clear()
