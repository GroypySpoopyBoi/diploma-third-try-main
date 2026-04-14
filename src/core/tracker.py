"""Main SLAM tracker.

Coordinates all components with bounded memory:
- Feature extraction & matching
- Pose estimation (hybrid PnP / essential matrix)
- 3D map with keyframe management
- Relocalization when tracking is lost
"""

from __future__ import annotations

import gc
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.config import SLAMConfig
from src.core.camera import CameraModel
from src.core.features import create_feature_extractor
from src.core.vo import VisualOdometry
from src.core.mapping import MapManager
from src.slam_logging.runtime_logger import RuntimeLogger
from src.slam_logging.slam_logger import SLAMLogger


class SLAMTracker:
    """Main SLAM tracker — coordinates feature extraction, pose estimation,
    map management, and relocalization.

    State machine:
        IDLE → INITIALIZING (first two frames, essential matrix)
        INITIALIZING → TRACKING (pose estimated, map built)
        TRACKING → LOST (insufficient inliers)
        LOST → TRACKING (relocalization succeeded)
    """

    def __init__(
        self,
        config: SLAMConfig,
        runtime_logger: RuntimeLogger,
        slam_logger: SLAMLogger,
    ) -> None:
        self.config = config
        self.runtime_logger = runtime_logger
        self.slam_logger = slam_logger

        self.camera: CameraModel | None = None

        # --- Core components ---
        self.feature_extractor = create_feature_extractor(
            method=config.features.method,
            device=config.features.device,
            max_keypoints=config.features.max_keypoints,
        )

        self.vo = VisualOdometry(
            fx=config.camera.fx,
            fy=config.camera.fy,
            cx=config.camera.cx,
            cy=config.camera.cy,
            min_inliers=config.vo.min_inliers,
            ransac_iterations=config.vo.ransac_iterations,
            ransac_threshold=config.vo.ransac_threshold,
            min_baseline=config.vo.min_baseline,
            mode=config.vo.mode,
        )

        self.map_manager = MapManager(
            max_points=config.mapping.max_points,
            max_reprojection_error=config.mapping.max_reprojection_error,
            sliding_window_size=15,
        )

        # --- Tracker state ---
        self._initialized = False          # True after first two-frame init
        self._tracking_status = "IDLE"

        self._frame_count = 0              # total frames processed
        self._trajectory: list[NDArray[np.float64]] = []

        # Previous frame data (carried between calls to process_frame)
        self._prev_keypoints: NDArray[np.float32] | None = None
        self._prev_descriptors: NDArray[np.float32] | None = None
        self._prev_pose: NDArray[np.float64] = np.eye(4, dtype=np.float64)

        # Statistics
        self.total_frames = 0
        self.successful_tracks = 0
        self.failed_tracks = 0

    def set_camera(self, camera: CameraModel) -> None:
        """Set the camera model (intrinsics, distortion)."""
        self.camera = camera

    # ------------------------------------------------------------------ #
    #  Main entry point
    # ------------------------------------------------------------------ #

    def process_frame(
        self,
        image: NDArray[np.uint8],
        timestamp: float | None = None,
    ) -> dict[str, Any]:
        """Process a single grayscale frame and estimate camera pose.

        Returns a dict with keys: frame_id, status, tracking, pose, inliers,
        is_keyframe.
        """
        self.total_frames = self._frame_count + 1

        # 1. Feature extraction
        keypoints, descriptors = self.feature_extractor.detect_and_describe(
            image, self.config.features.max_keypoints,
        )

        if len(keypoints) < 8:
            return self._result("too_few_keypoints", False, 0)

        # 2. First frame — set reference pose
        if not self._initialized and self._frame_count == 0:
            return self._handle_first_frame(keypoints, descriptors, timestamp)

        # 3. Second frame — initialize via essential matrix
        if not self._initialized and self._frame_count == 1:
            return self._handle_second_frame(
                keypoints, descriptors, timestamp,
            )

        # 4. Normal tracking (TRACKING or LOST)
        result = self._track_normal(
            keypoints, descriptors, image, timestamp,
        )

        # --- Update carried-over state (ONLY on non-early-return paths) ---
        self._prev_keypoints = keypoints.copy()
        self._prev_descriptors = descriptors.copy() if descriptors is not None else None
        return result

    # ------------------------------------------------------------------ #
    #  First / second frame handling
    # ------------------------------------------------------------------ #

    def _handle_first_frame(
        self,
        keypoints: NDArray[np.float32],
        descriptors: NDArray[np.float32] | None,
        timestamp: float | None,
    ) -> dict[str, Any]:
        T_init = np.eye(4, dtype=np.float64)
        self._prev_pose = T_init.copy()
        self._trajectory.append(T_init.copy())

        self._prev_keypoints = keypoints.copy()
        self._prev_descriptors = descriptors.copy() if descriptors is not None else None

        self.map_manager.add_keyframe(0, T_init, keypoints, descriptors, timestamp or 0.0)
        self._tracking_status = "INITIALIZING"
        self._frame_count += 1

        return self._result("first_frame", True, 0, is_keyframe=True)

    def _handle_second_frame(
        self,
        keypoints: NDArray[np.float32],
        descriptors: NDArray[np.float32] | None,
        timestamp: float | None,
    ) -> dict[str, Any]:
        # Match with first frame
        matches = self.feature_extractor.match(
            self._prev_keypoints, self._prev_descriptors,
            keypoints, descriptors,
            self.config.features.match_threshold,
        )
        idx1, idx2, _ = matches
        if len(idx1) < 8:
            # Not enough matches — keep identity pose
            self._initialized = True
            self._tracking_status = "TRACKING"
            self._trajectory.append(self._prev_pose.copy())
            self._frame_count += 1
            return self._result("init_few_matches", True, 0)

        # Initialize VO with essential matrix
        success, info = self.vo.initialize(
            self._prev_keypoints[idx1], keypoints[idx2],
        )

        if success:
            pose = self.vo.last_pose.copy()
            self._prev_pose = pose.copy()
            self._trajectory.append(pose.copy())
            self._tracking_status = "TRACKING"
            self._initialized = True
            self.successful_tracks += 1

            # Add keyframe
            self.map_manager.add_keyframe(
                1, pose, keypoints, descriptors, timestamp or 0.0,
            )
        else:
            pose = self._prev_pose.copy()
            self._trajectory.append(pose.copy())
            self._tracking_status = "TRACKING"
            self._initialized = True

        inliers = info.get("inliers", 0)
        self._frame_count += 1

        # Update carried-over state for next frame
        self._prev_keypoints = keypoints.copy()
        self._prev_descriptors = descriptors.copy() if descriptors is not None else None

        return self._result(
            info.get("status", "initialized"), success, inliers,
            is_keyframe=success,
        )

    # ------------------------------------------------------------------ #
    #  Normal tracking
    # ------------------------------------------------------------------ #

    def _track_normal(
        self,
        keypoints: NDArray[np.float32],
        descriptors: NDArray[np.float32] | None,
        image: NDArray[np.uint8],
        timestamp: float | None,
    ) -> dict[str, Any]:
        """Track current frame against previous frame and the map."""

        # --- Match with previous frame ---
        if self._prev_keypoints is None or len(self._prev_keypoints) < 8:
            return self._lost("no_previous_frame")

        matches = self.feature_extractor.match(
            self._prev_keypoints, self._prev_descriptors,
            keypoints, descriptors,
            self.config.features.match_threshold,
        )
        idx1, idx2, scores = matches

        if len(idx1) < 8:
            return self._try_relocalize_or_lost(keypoints, descriptors, timestamp)

        pose = None
        success = False
        inliers = 0

        # --- For CPU operation, essential matrix tracking is the primary
        #     method — it only matches current vs. previous frame (fast).
        #     PnP is tried only when there are enough inliers, as a refinement.
        if self.config.vo.mode in ("hybrid", "essential"):
            pose, success, info = self._try_essential_tracking(
                keypoints, descriptors, idx1, idx2,
            )
            if success:
                pose = info.get("pose") if isinstance(info, dict) else pose
                inliers = info.get("inliers", 0) if isinstance(info, dict) else 0
                success = True

        # --- Try PnP as a refinement (only when essential tracking is weak) ---
        if self.config.vo.mode == "hybrid" and self.map_manager.n_points >= 20:
            # Only try expensive PnP when essential tracking produced few inliers
            if inliers < self.config.vo.min_inliers * 2:
                pnp_pose, pnp_ok, pnp_inl = self._try_pnp_tracking(keypoints, descriptors)
                if pnp_ok and pnp_inl >= max(inliers, self.config.vo.min_inliers):
                    pose, success, inliers = pnp_pose, True, pnp_inl

        if success and pose is not None:
            return self._tracking_success(
                pose, inliers, keypoints, descriptors, timestamp,
                idx1, idx2,
            )

        # --- All methods failed ---
        return self._try_relocalize_or_lost(keypoints, descriptors, timestamp)

    def _try_pnp_tracking(
        self,
        keypoints: NDArray[np.float32],
        descriptors: NDArray[np.float32] | None,
    ) -> tuple[NDArray[np.float64], bool, int]:
        """Attempt PnP tracking using 3D points observed from recent keyframes."""
        if self.map_manager.n_points == 0:
            return self._prev_pose.copy(), False, 0

        map_3d, map_2d = self.map_manager.find_correspondences_for_pnp(
            keypoints, descriptors,
            max_keyframes=10,
        )

        if len(map_3d) < 6:
            return self._prev_pose.copy(), False, 0

        success, pose, info = self.vo.estimate_pose_pnp(map_3d, map_2d)

        if success:
            return pose, True, info.get("inliers", 0)

        return self._prev_pose.copy(), False, 0

    def _try_essential_tracking(
        self,
        keypoints: NDArray[np.float32],
        descriptors: NDArray[np.float32] | None,
        idx1: NDArray[np.int64],
        idx2: NDArray[np.int64],
    ) -> tuple[NDArray[np.float64], bool, dict]:
        """Estimate relative pose via essential matrix and compose with last pose."""
        pts1 = self._prev_keypoints[idx1]
        pts2 = keypoints[idx2]

        success, info = self.vo.estimate_pose_essential(pts1, pts2)

        if success and "pose" in info:
            return info["pose"], True, info

        return self._prev_pose.copy(), False, {}

    # ------------------------------------------------------------------ #
    #  Tracking success / lost helpers
    # ------------------------------------------------------------------ #

    def _tracking_success(
        self,
        pose: NDArray[np.float64],
        inliers: int,
        keypoints: NDArray[np.float32],
        descriptors: NDArray[np.float32] | None,
        timestamp: float | None,
        match_idx1: NDArray[np.int64],
        match_idx2: NDArray[np.int64],
    ) -> dict[str, Any]:
        self._tracking_status = "TRACKING"
        self.successful_tracks += 1
        self._prev_pose = pose.copy()
        self._trajectory.append(pose.copy())
        self.vo.last_pose = pose.copy()

        # Triangulate new points using already-computed matches
        self._triangulate_and_add_to_map(keypoints, match_idx1, match_idx2)

        # Track frames since last keyframe
        self.map_manager.increment_frame_counter()

        # Keyframe selection
        is_kf = self.map_manager.should_select_keyframe(
            pose, keypoints,
            min_distance=0.08,
            max_frames_gap=25,
            frames_since_last=self.map_manager.frames_since_last_keyframe,
        )
        if is_kf:
            self.map_manager.add_keyframe(
                self._frame_count, pose, keypoints, descriptors, timestamp or 0.0,
            )

        self._frame_count += 1
        return self._result("TRACKING", True, inliers, is_keyframe=is_kf)

    def _triangulate_and_add_to_map(
        self,
        curr_keypoints: NDArray[np.float32],
        match_idx1: NDArray[np.int64],
        match_idx2: NDArray[np.int64],
    ) -> int:
        """Triangulate points between previous and current frame using
        pre-computed match indices.  No additional matching needed."""
        if self.camera is None or self.map_manager.n_keyframes < 1:
            return 0
        if self._prev_keypoints is None:
            return 0
        if len(match_idx1) < 4:
            return 0

        pts1 = self._prev_keypoints[match_idx1]
        pts2 = curr_keypoints[match_idx2]

        pts3d, valid = self.vo.triangulate_points(
            pts1, pts2, self._prev_pose, self._trajectory[-1],
        )

        if not np.any(valid):
            return 0

        valid_pts = pts3d[valid]
        # Limit points per frame for performance
        max_pts = 20
        if len(valid_pts) > max_pts:
            # Keep points with largest parallax
            disp = np.linalg.norm(pts2[valid] - pts1[valid], axis=1)
            top = np.argsort(-disp)[:max_pts]
            valid_pts = valid_pts[top]

        n_kf = max(0, self.map_manager.n_keyframes - 1)
        kf_ids = [n_kf] * len(valid_pts)
        kp_indices = list(range(len(valid_pts)))

        point_ids = self.map_manager.add_map_points(valid_pts, kf_ids, kp_indices)
        return len(point_ids)

    def _lost(self, reason: str) -> dict[str, Any]:
        self._tracking_status = "LOST"
        self.failed_tracks += 1
        self.map_manager.increment_frame_counter()
        self._frame_count += 1
        return self._result(reason, False, 0)

    def _try_relocalize_or_lost(
        self,
        keypoints: NDArray[np.float32],
        descriptors: NDArray[np.float32] | None,
        timestamp: float | None,
    ) -> dict[str, Any]:
        """Attempt relocalization against recent keyframes; if that fails, return lost."""
        if self.map_manager.n_keyframes < 2:
            return self._lost("no_keyframes_for_reloc")

        for kf in reversed(self.map_manager.keyframes[-15:]):
            if kf.keypoints is None or len(kf.keypoints) < 8:
                continue
            matches = self.feature_extractor.match(
                kf.keypoints,
                kf.descriptors if kf.descriptors is not None else None,
                keypoints, descriptors,
                self.config.features.match_threshold,
            )
            idx1, idx2, _ = matches
            if len(idx1) < 8:
                continue

            # PnP against this keyframe's pose
            if self.map_manager.n_points > 0:
                map_3d, map_2d = self.map_manager.find_correspondences_for_pnp_from_kf(
                    keypoints, descriptors, kf,
                )
                if len(map_3d) >= 6:
                    success, pose, info = self.vo.estimate_pose_pnp(map_3d, map_2d)
                    if success and info.get("inliers", 0) >= self.config.vo.min_inliers:
                        return self._reloc_success(pose, info, keypoints, descriptors, timestamp)

            # Essential matrix fallback
            if len(idx1) >= 8:
                success_e, info_e = self.vo.estimate_pose_essential_with_ref(
                    kf.keypoints[idx1], keypoints[idx2], kf.pose,
                )
                if success_e and "pose" in info_e:
                    pose = info_e["pose"]
                    if np.all(np.isfinite(pose)):
                        return self._reloc_success(pose, info_e, keypoints, descriptors, timestamp)

        return self._lost("relocalization_failed")

    def _reloc_success(
        self,
        pose: NDArray[np.float64],
        info: dict,
        keypoints: NDArray[np.float32],
        descriptors: NDArray[np.float32] | None,
        timestamp: float | None,
    ) -> dict[str, Any]:
        self._tracking_status = "RELOCALIZED"
        self.successful_tracks += 1
        self._prev_pose = pose.copy()
        self._trajectory.append(pose.copy())
        self.vo.last_pose = pose.copy()
        self.map_manager.increment_frame_counter()
        self._frame_count += 1
        self._prev_keypoints = keypoints.copy()
        self._prev_descriptors = descriptors.copy() if descriptors is not None else None

        return self._result(
            "relocalized", True, info.get("inliers", 0),
        )

    # ------------------------------------------------------------------ #
    #  Result builder
    # ------------------------------------------------------------------ #

    def _result(
        self,
        status: str,
        tracking: bool,
        inliers: int,
        is_keyframe: bool = False,
    ) -> dict[str, Any]:
        return {
            "frame_id": self._frame_count,
            "status": status,
            "tracking": tracking,
            "pose": self._prev_pose.copy(),
            "inliers": inliers,
            "is_keyframe": is_keyframe,
        }

    # ------------------------------------------------------------------ #
    #  Properties & summary
    # ------------------------------------------------------------------ #

    @property
    def trajectory(self) -> list[NDArray[np.float64]]:
        return list(self._trajectory)

    @property
    def map_points(self) -> NDArray[np.float64]:
        return self.map_manager.points_array

    @property
    def tracking_status(self) -> str:
        return self._tracking_status

    @property
    def last_image(self) -> NDArray[np.uint8] | None:
        return None  # stored by caller (main / GUI)

    @property
    def last_keypoints(self) -> NDArray[np.float32] | None:
        return self._prev_keypoints

    def get_summary(self) -> dict[str, Any]:
        total = max(self.total_frames, 1)
        return {
            "total_frames": self.total_frames,
            "successful_tracks": self.successful_tracks,
            "failed_tracks": self.failed_tracks,
            "success_rate": self.successful_tracks / total,
            "n_keyframes": self.map_manager.n_keyframes,
            "n_map_points": self.map_manager.n_points,
            "n_grid_cells": self.map_manager.grid.n_cells,
            "current_fps": self.runtime_logger.get_fps(),
        }

    def shutdown(self) -> None:
        try:
            self.runtime_logger.shutdown()
        except Exception:
            pass
        try:
            self.slam_logger.shutdown()
        except Exception:
            pass
        gc.collect()
