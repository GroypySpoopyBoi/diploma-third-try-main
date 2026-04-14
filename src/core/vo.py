"""Visual Odometry module.

Estimates camera motion between frames using:
1. Essential matrix (for initialization and relative tracking)
2. PnP with RANSAC (when 3D map points are available)
3. Triangulation for creating new 3D points

Pose convention: all poses are world-to-camera 4×4 SE(3) matrices.
  X_camera = T_world_cam @ X_world  (homogeneous)
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

import cv2


class VisualOdometry:
    """Monocular visual odometry estimator."""

    def __init__(
        self,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        min_inliers: int = 20,
        ransac_iterations: int = 200,
        ransac_threshold: float = 1.5,
        min_baseline: float = 5.0,
        mode: str = "hybrid",
    ) -> None:
        self.K = np.array([
            [fx, 0, cx],
            [0, fy, cy],
            [0, 0, 1],
        ], dtype=np.float64)

        self.min_inliers = min_inliers
        self.ransac_iterations = ransac_iterations
        self.ransac_threshold = ransac_threshold
        self.min_baseline = min_baseline
        self.mode = mode

        # State
        self.last_pose: NDArray[np.float64] = np.eye(4, dtype=np.float64)

    # ------------------------------------------------------------------ #
    #  Initialization (essential matrix from first two frames)
    # ------------------------------------------------------------------ #

    def initialize(
        self,
        pts1: NDArray[np.float32],
        pts2: NDArray[np.float32],
    ) -> tuple[bool, dict]:
        """Initialize pose from the first two frames using the essential matrix.

        The resulting pose (stored in ``self.last_pose``) is the world-to-camera
        transform for frame 2, with frame 1 at the identity origin.
        """
        E, mask = self._find_essential(pts1, pts2)
        if E is None:
            return False, {"status": "essential_matrix_failed", "inliers": 0}

        n_inliers = int(np.sum(mask))
        if n_inliers < self.min_inliers:
            return False, {"status": "not_enough_inliers", "inliers": n_inliers}

        _, R, t, mask_ch = cv2.recoverPose(
            E, pts1, pts2,
            focal=self.K[0, 0],
            pp=(self.K[0, 2], self.K[1, 2]),
        )

        n_ch = int(np.sum(mask_ch))

        # T_rel: transform from previous camera coords to current camera coords
        #   X_curr = R @ X_prev + t
        T_rel = np.eye(4, dtype=np.float64)
        T_rel[:3, :3] = R
        T_rel[:3, 3] = t.flatten()

        # Compose: world→curr = (world→prev) then (prev→curr)
        #   T_world_curr = T_rel @ T_world_prev
        # Because: X_curr = T_rel @ (T_world_prev @ X_world)
        self.last_pose = T_rel @ self.last_pose

        return True, {
            "status": "initialized",
            "inliers": n_inliers,
            "cheirality_inliers": n_ch,
        }

    # ------------------------------------------------------------------ #
    #  PnP pose estimation (when 3D map points are available)
    # ------------------------------------------------------------------ #

    def estimate_pose_pnp(
        self,
        points_3d: NDArray[np.float64],
        points_2d: NDArray[np.float32],
    ) -> tuple[bool, NDArray[np.float64], dict]:
        """Estimate world-to-camera pose using PnP with RANSAC.

        Args:
            points_3d: 3D world-frame points (M×3)
            points_2d: corresponding 2D image points (M×2)

        Returns:
            (success, 4×4 world-to-camera pose, info)
        """
        if len(points_3d) < 6:
            return False, self.last_pose.copy(), {"status": "not_enough_3d_points", "inliers": 0}

        n = min(len(points_3d), len(points_2d))
        pts_3d = points_3d[:n].astype(np.float64)
        pts_2d = points_2d[:n].astype(np.float64)

        success, rvec, tvec, inliers = cv2.solvePnPRansac(
            pts_3d.reshape(-1, 1, 3),
            pts_2d.reshape(-1, 1, 2),
            self.K,
            distCoeffs=None,
            iterationsCount=self.ransac_iterations,
            reprojectionError=self.ransac_threshold,
            flags=cv2.SOLVEPNP_EPNP,
        )

        if not success or rvec is None or tvec is None:
            return False, self.last_pose.copy(), {"status": "pnp_failed", "inliers": 0}

        n_inliers = len(inliers) if inliers is not None else 0
        if n_inliers < self.min_inliers:
            return False, self.last_pose.copy(), {
                "status": "not_enough_pnp_inliers", "inliers": n_inliers,
            }

        R, _ = cv2.Rodrigues(rvec)

        # solvePnPRansac returns R, t such that:
        #   X_camera = R @ X_world + t
        # This IS the world-to-camera transform.
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = R
        T[:3, 3] = tvec.flatten()

        return True, T, {"status": "pnp_success", "inliers": n_inliers}

    # ------------------------------------------------------------------ #
    #  Essential matrix pose (relative, composed with last_pose)
    # ------------------------------------------------------------------ #

    def estimate_pose_essential(
        self,
        pts1: NDArray[np.float32],
        pts2: NDArray[np.float32],
    ) -> tuple[bool, dict]:
        """Estimate pose using essential matrix.

        pts1 are keypoints from the *reference* frame (previous frame or
        keyframe).  pts2 are from the *current* frame.

        The resulting pose is:  T_world_curr = T_world_prev @ T_prev_curr

        Returns (success, info dict with 'pose' key).
        """
        E, mask = self._find_essential(pts1, pts2)
        if E is None:
            return False, {"status": "essential_matrix_failed", "inliers": 0}

        n_inliers = int(np.sum(mask))
        if n_inliers < self.min_inliers:
            return False, {"status": "not_enough_inliers", "inliers": n_inliers}

        _, R, t, _ = cv2.recoverPose(
            E, pts1, pts2,
            focal=self.K[0, 0],
            pp=(self.K[0, 2], self.K[1, 2]),
        )

        # T_rel: transform from previous camera coords to current camera coords
        T_rel = np.eye(4, dtype=np.float64)
        T_rel[:3, :3] = R
        T_rel[:3, 3] = t.flatten()

        # Compose: world→curr = T_rel @ world→prev
        T_world_curr = T_rel @ self.last_pose

        return True, {
            "status": "essential_success",
            "inliers": n_inliers,
            "pose": T_world_curr,
        }

    def estimate_pose_essential_with_ref(
        self,
        pts1: NDArray[np.float32],
        pts2: NDArray[np.float32],
        ref_pose: NDArray[np.float64],
    ) -> tuple[bool, dict]:
        """Same as estimate_pose_essential but composes with a given ref_pose
        instead of self.last_pose.  Useful for relocalization."""
        E, mask = self._find_essential(pts1, pts2)
        if E is None:
            return False, {"status": "essential_matrix_failed", "inliers": 0}

        n_inliers = int(np.sum(mask))
        if n_inliers < self.min_inliers:
            return False, {"status": "not_enough_inliers", "inliers": n_inliers}

        _, R, t, _ = cv2.recoverPose(
            E, pts1, pts2,
            focal=self.K[0, 0],
            pp=(self.K[0, 2], self.K[1, 2]),
        )

        T_rel = np.eye(4, dtype=np.float64)
        T_rel[:3, :3] = R
        T_rel[:3, 3] = t.flatten()

        T_world_curr = T_rel @ ref_pose

        return True, {
            "status": "essential_success",
            "inliers": n_inliers,
            "pose": T_world_curr,
        }

    # ------------------------------------------------------------------ #
    #  Triangulation
    # ------------------------------------------------------------------ #

    def triangulate_points(
        self,
        pts1: NDArray[np.float32],
        pts2: NDArray[np.float32],
        T1: NDArray[np.float64],
        T2: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
        """Triangulate 3D points from two views.

        Args:
            pts1: pixel coords in frame 1 (N×2)
            pts2: pixel coords in frame 2 (N×2)
            T1: world-to-camera pose of frame 1 (4×4)
            T2: world-to-camera pose of frame 2 (4×4)

        Returns:
            (3D points N×3, valid boolean mask)
        """
        n = min(len(pts1), len(pts2))
        P1 = self.K @ T1[:3, :]
        P2 = self.K @ T2[:3, :]

        pts4d = cv2.triangulatePoints(P1, P2, pts1[:n].T, pts2[:n].T)

        # Convert homogeneous to 3D
        depths = pts4d[3]
        valid_depth = np.abs(depths) > 1e-10
        pts3d = pts4d[:3] / np.where(valid_depth, depths, 1e-10)  # (3, N)
        pts3d = pts3d.T  # (N, 3)

        # Finite check
        valid_finite = np.all(np.isfinite(pts3d), axis=1)

        # Cheirality: points must be in front of BOTH cameras
        # For a world-to-camera pose T = [R|t], a world point X is in front
        # of the camera when (R @ X + t)[2] > 0, i.e. (T @ X_homog)[2] > 0.
        pts3d_h = np.hstack([pts3d, np.ones((n, 1), dtype=np.float64)])  # (N, 4)
        cam1_z = (T1 @ pts3d_h.T)[2]  # (N,)
        cam2_z = (T2 @ pts3d_h.T)[2]

        valid_cheirality = (cam1_z > 0) & (cam2_z > 0)

        valid = valid_finite & valid_cheirality & valid_depth
        return pts3d, valid

    # ------------------------------------------------------------------ #
    #  Internal helpers
    # ------------------------------------------------------------------ #

    def _find_essential(
        self,
        pts1: NDArray[np.float32],
        pts2: NDArray[np.float32],
    ) -> tuple[NDArray[np.float64] | None, NDArray[np.uint8] | None]:
        """Find essential matrix with USAC_FAST (optimized for CPU)."""
        try:
            return cv2.findEssentialMat(
                pts1, pts2,
                focal=self.K[0, 0],
                pp=(self.K[0, 2], self.K[1, 2]),
                method=cv2.USAC_FAST,
                prob=0.999,
                threshold=self.ransac_threshold,
                maxIters=self.ransac_iterations,
            )
        except Exception:
            return cv2.findEssentialMat(
                pts1, pts2,
                focal=self.K[0, 0],
                pp=(self.K[0, 2], self.K[1, 2]),
                method=cv2.RANSAC,
                prob=0.999,
                threshold=self.ransac_threshold,
                maxIters=self.ransac_iterations,
            )

    @staticmethod
    def compute_relative_pose(
        T1: NDArray[np.float64],
        T2: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Compute relative pose between two world-to-camera transforms.

        T_rel = T2 @ inv(T1) gives transform from camera 1 to camera 2.
        """
        T1_inv = np.eye(4, dtype=np.float64)
        T1_inv[:3, :3] = T1[:3, :3].T
        T1_inv[:3, 3] = -T1[:3, :3].T @ T1[:3, 3]
        return T2 @ T1_inv

    def reset(self) -> None:
        """Reset VO state."""
        self.last_pose = np.eye(4, dtype=np.float64)
