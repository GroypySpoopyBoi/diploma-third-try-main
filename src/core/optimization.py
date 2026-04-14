"""Backend optimization module.

Implements:
- Local bundle adjustment (BA)
- Pose graph optimization (PGO) after loop closure
- Outlier rejection
"""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray


class BundleAdjustment:
    """Sparse bundle adjustment using Levenberg-Marquardt.

    Optimizes camera poses and 3D point positions to minimize reprojection error.

    Observations are passed as (pose_idx, pt_idx, u, v) tuples where (u, v) are
    the observed 2D pixel coordinates. This avoids the need for separate keypoint
    storage and indexing.
    """

    def __init__(
        self,
        max_iterations: int = 50,
        lambda_init: float = 1e-3,
        lambda_factor: float = 10.0,
        epsilon: float = 1e-6,
    ) -> None:
        self.max_iterations = max_iterations
        self.lambda_init = lambda_init
        self.lambda_factor = lambda_factor
        self.epsilon = epsilon

    def optimize(
        self,
        poses: list[NDArray[np.float64]],
        points: NDArray[np.float64],
        observations: list[tuple[int, int, float, float]],  # (pose_idx, pt_idx, u, v)
        K: NDArray[np.float64],
        fixed_poses: set[int] | None = None,
        fixed_points: set[int] | None = None,
    ) -> tuple[list[NDArray[np.float64]], NDArray[np.float64], dict]:
        """Run bundle adjustment.

        Args:
            poses: List of 4x4 pose matrices (world-to-camera)
            points: Nx3 3D point positions
            observations: List of (pose_idx, pt_idx, u, v) pixel observations
            K: 3x3 camera matrix
            fixed_poses: Pose indices to keep fixed
            fixed_points: Point indices to keep fixed

        Returns:
            Tuple of (optimized poses, optimized points, info dict)
        """
        if len(observations) < 6:
            return poses, points, {"status": "not_enough_observations"}

        fixed_poses = fixed_poses or set()
        fixed_points = fixed_points or set()

        n_poses = len(poses)
        n_points = len(points)

        # State vector: [pose_0(6), ..., pose_n(6), point_0(3), ..., point_m(3)]
        state = np.zeros(n_poses * 6 + n_points * 3, dtype=np.float64)
        for i, pose in enumerate(poses):
            state[i * 6:(i + 1) * 6] = self._pose_to_vector(pose)
        for j, pt in enumerate(points):
            state[n_poses * 6 + j * 3:n_poses * 6 + (j + 1) * 3] = pt

        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]

        best_cost = self._compute_cost(state, observations, n_poses, fx, fy, cx, cy)
        lam = self.lambda_init
        iteration = 0

        for iteration in range(self.max_iterations):
            J, r = self._build_system(
                state, observations, n_poses, n_points, fx, fy, cx, cy,
                fixed_poses, fixed_points,
            )

            if J is None or len(r) == 0:
                break

            JtJ = J.T @ J
            Jtr = J.T @ r
            damping = lam * np.diag(np.diag(JtJ))

            try:
                dx = np.linalg.solve(JtJ + damping, -Jtr)
            except np.linalg.LinAlgError:
                lam *= self.lambda_factor
                continue

            new_state = state + dx
            new_cost = self._compute_cost(new_state, observations, n_poses, fx, fy, cx, cy)

            if new_cost < best_cost:
                state = new_state
                improvement = best_cost - new_cost
                best_cost = new_cost
                lam /= self.lambda_factor
                if improvement / max(best_cost, 1e-10) < self.epsilon:
                    break
            else:
                lam *= self.lambda_factor

        opt_poses = [self._vector_to_pose(state[i * 6:(i + 1) * 6]) for i in range(n_poses)]
        opt_points = np.array([state[n_poses * 6 + j * 3:n_poses * 6 + (j + 1) * 3] for j in range(n_points)])

        return opt_poses, opt_points, {
            "status": "converged",
            "iterations": iteration + 1,
            "final_cost": best_cost,
        }

    def _compute_cost(
        self,
        state: NDArray[np.float64],
        observations: list[tuple[int, int, float, float]],
        n_poses: int,
        fx: float, fy: float, cx: float, cy: float,
    ) -> float:
        """Compute total reprojection error (sum of squared residuals)."""
        total_error = 0.0
        for pose_idx, pt_idx, obs_u, obs_v in observations:
            pose = self._vector_to_pose(state[pose_idx * 6:(pose_idx + 1) * 6])
            pt = state[n_poses * 6 + pt_idx * 3:n_poses * 6 + (pt_idx + 1) * 3]

            pt_cam = pose[:3, :3] @ pt + pose[:3, 3]
            if pt_cam[2] <= 0:
                total_error += 1e6  # Penalty for points behind camera
                continue

            u = fx * pt_cam[0] / pt_cam[2] + cx
            v = fy * pt_cam[1] / pt_cam[2] + cy
            total_error += (u - obs_u) ** 2 + (v - obs_v) ** 2

        return total_error

    def _build_system(
        self,
        state: NDArray[np.float64],
        observations: list[tuple[int, int, float, float]],
        n_poses: int,
        n_points: int,
        fx: float, fy: float, cx: float, cy: float,
        fixed_poses: set[int],
        fixed_points: set[int],
    ) -> tuple[NDArray[np.float64] | None, NDArray[np.float64]]:
        """Build Jacobian matrix and residual vector using numerical differentiation."""
        n_obs = len(observations)
        n_params = n_poses * 6 + n_points * 3

        J = np.zeros((n_obs * 2, n_params), dtype=np.float64)
        r = np.zeros(n_obs * 2, dtype=np.float64)
        eps = 1e-7

        for i, (pose_idx, pt_idx, obs_u, obs_v) in enumerate(observations):
            pose = self._vector_to_pose(state[pose_idx * 6:(pose_idx + 1) * 6])
            pt = state[n_poses * 6 + pt_idx * 3:n_poses * 6 + (pt_idx + 1) * 3]

            pt_cam = pose[:3, :3] @ pt + pose[:3, 3]
            if pt_cam[2] <= 0:
                r[i * 2] = 1000
                r[i * 2 + 1] = 1000
                continue

            u = fx * pt_cam[0] / pt_cam[2] + cx
            v = fy * pt_cam[1] / pt_cam[2] + cy
            r[i * 2] = u - obs_u
            r[i * 2 + 1] = v - obs_v

            # Numerical Jacobian w.r.t. pose parameters (6 DOF)
            for p in range(6):
                if pose_idx in fixed_poses:
                    continue
                state_plus = state.copy()
                state_plus[pose_idx * 6 + p] += eps
                pose_plus = self._vector_to_pose(state_plus[pose_idx * 6:(pose_idx + 1) * 6])
                pt_cam_plus = pose_plus[:3, :3] @ pt + pose_plus[:3, 3]
                if pt_cam_plus[2] > 0:
                    u_plus = fx * pt_cam_plus[0] / pt_cam_plus[2] + cx
                    v_plus = fy * pt_cam_plus[1] / pt_cam_plus[2] + cy
                    J[i * 2, pose_idx * 6 + p] = (u_plus - u) / eps
                    J[i * 2 + 1, pose_idx * 6 + p] = (v_plus - v) / eps

            # Numerical Jacobian w.r.t. point parameters (3 DOF)
            for p in range(3):
                if pt_idx in fixed_points:
                    continue
                state_plus = state.copy()
                state_plus[n_poses * 6 + pt_idx * 3 + p] += eps
                pt_plus = state_plus[n_poses * 6 + pt_idx * 3:n_poses * 6 + (pt_idx + 1) * 3]
                pt_cam_plus = pose[:3, :3] @ pt_plus + pose[:3, 3]
                if pt_cam_plus[2] > 0:
                    u_plus = fx * pt_cam_plus[0] / pt_cam_plus[2] + cx
                    v_plus = fy * pt_cam_plus[1] / pt_cam_plus[2] + cy
                    col = n_poses * 6 + pt_idx * 3 + p
                    J[i * 2, col] = (u_plus - u) / eps
                    J[i * 2 + 1, col] = (v_plus - v) / eps

        return J, r

    def _pose_to_vector(self, pose: NDArray[np.float64]) -> NDArray[np.float64]:
        """Convert 4x4 pose to 6-vector (so(3) + t)."""
        R = pose[:3, :3]
        rvec, _ = cv2.Rodrigues(R)
        t = pose[:3, 3]
        return np.concatenate([rvec.flatten(), t])

    def _vector_to_pose(self, vec: NDArray[np.float64]) -> NDArray[np.float64]:
        """Convert 6-vector to 4x4 pose."""
        rvec = vec[:3]
        t = vec[3:6]
        R, _ = cv2.Rodrigues(rvec)
        pose = np.eye(4, dtype=np.float64)
        pose[:3, :3] = R
        pose[:3, 3] = t
        return pose


class PoseGraphOptimizer:
    """Pose graph optimization for loop closure correction.

    Optimizes all camera poses to minimize:
    1. Odometry edge errors
    2. Loop closure edge errors (weighted higher)
    """

    def __init__(self, max_iterations: int = 100) -> None:
        self.max_iterations = max_iterations

    def optimize(
        self,
        poses: list[NDArray[np.float64]],
        odometry_edges: list[tuple[int, int, NDArray[np.float64]]],  # (i, j, T_ij)
        loop_closure_edges: list[tuple[int, int, NDArray[np.float64]]],  # (i, j, T_ij)
        fixed_pose: int = 0,
    ) -> list[NDArray[np.float64]]:
        """Optimize pose graph.

        Args:
            poses: Initial pose estimates
            odometry_edges: Relative poses from odometry
            loop_closure_edges: Relative poses from loop closures
            fixed_pose: Index of pose to fix (usually 0)

        Returns:
            Optimized poses
        """
        n = len(poses)
        if n < 2:
            return poses

        state = np.zeros(n * 6, dtype=np.float64)
        for i, pose in enumerate(poses):
            state[i * 6:(i + 1) * 6] = self._pose_to_vector(pose)

        for _ in range(self.max_iterations):
            H = np.zeros((n * 6, n * 6), dtype=np.float64)
            b = np.zeros(n * 6, dtype=np.float64)

            for i, j, T_ij in odometry_edges:
                self._add_edge(H, b, state, i, j, T_ij, weight=1.0)

            for i, j, T_ij in loop_closure_edges:
                self._add_edge(H, b, state, i, j, T_ij, weight=10.0)

            try:
                free_mask = np.ones(n * 6, dtype=bool)
                for k in range(6):
                    free_mask[fixed_pose * 6 + k] = False

                H_free = H[np.ix_(free_mask, free_mask)]
                b_free = b[free_mask]
                dx_free = np.linalg.solve(H_free, -b_free)

                dx = np.zeros(n * 6, dtype=np.float64)
                dx[free_mask] = dx_free
                state = state + dx
            except np.linalg.LinAlgError:
                break

        return [self._vector_to_pose(state[i * 6:(i + 1) * 6]) for i in range(n)]

    def _add_edge(
        self,
        H: NDArray[np.float64],
        b: NDArray[np.float64],
        state: NDArray[np.float64],
        i: int,
        j: int,
        T_meas: NDArray[np.float64],
        weight: float = 1.0,
    ) -> None:
        """Add an edge constraint to the Hessian system."""
        # Compute error between current relative pose and measured relative pose
        T_i = self._vector_to_pose(state[i * 6:(i + 1) * 6])
        T_j = self._vector_to_pose(state[j * 6:(j + 1) * 6])
        T_ij_current = np.linalg.inv(T_i) @ T_j

        # Error in SE(3) — simplified as 6-vector error
        T_err = np.linalg.inv(T_meas) @ T_ij_current
        err_rvec, _ = cv2.Rodrigues(T_err[:3, :3])
        error = np.concatenate([err_rvec.flatten(), T_err[:3, 3]])

        # Information matrix (simplified as identity * weight)
        info = np.eye(6, dtype=np.float64) * weight

        # Jacobian of error w.r.t. poses (simplified as identity)
        idx_i = slice(i * 6, (i + 1) * 6)
        idx_j = slice(j * 6, (j + 1) * 6)

        H[idx_i, idx_i] += info
        H[idx_j, idx_j] += info
        H[idx_i, idx_j] -= info
        H[idx_j, idx_i] -= info

        b[idx_i] -= info @ error
        b[idx_j] += info @ error

    def _pose_to_vector(self, pose: NDArray[np.float64]) -> NDArray[np.float64]:
        R = pose[:3, :3]
        rvec, _ = cv2.Rodrigues(R)
        t = pose[:3, 3]
        return np.concatenate([rvec.flatten(), t])

    def _vector_to_pose(self, vec: NDArray[np.float64]) -> NDArray[np.float64]:
        rvec = vec[:3]
        t = vec[3:6]
        R, _ = cv2.Rodrigues(rvec)
        pose = np.eye(4, dtype=np.float64)
        pose[:3, :3] = R
        pose[:3, 3] = t
        return pose
