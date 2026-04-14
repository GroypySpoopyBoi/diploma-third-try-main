"""Mathematical utility functions."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def normalize(v: NDArray[np.float64]) -> NDArray[np.float64]:
    """Normalize a vector.

    Args:
        v: Input vector (any shape)

    Returns:
        Normalized vector with unit norm
    """
    norm = np.linalg.norm(v)
    if norm < 1e-10:
        return v
    return v / norm


def angle_between_rotations(R1: NDArray[np.float64], R2: NDArray[np.float64]) -> float:
    """Compute the angle between two rotation matrices in degrees.

    The angle is computed from the relative rotation: R_rel = R1^T @ R2

    Args:
        R1: First 3x3 rotation matrix
        R2: Second 3x3 rotation matrix

    Returns:
        Angle in degrees [0, 180]
    """
    R_rel = R1.T @ R2
    # cos(theta) = (trace(R_rel) - 1) / 2
    cos_theta = (np.trace(R_rel) - 1.0) / 2.0
    # Clamp to valid range to handle numerical errors
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_theta)))


def translation_distance(t1: NDArray[np.float64], t2: NDArray[np.float64]) -> float:
    """Compute Euclidean distance between two translation vectors.

    Args:
        t1: First 3D position
        t2: Second 3D position

    Returns:
        Distance in same units as input
    """
    return float(np.linalg.norm(t1 - t2))


def similarity_transform(
    src: NDArray[np.float64],
    dst: NDArray[np.float64]
) -> tuple[NDArray[np.float64], float, NDArray[np.float64]]:
    """Compute 7-DoF similarity transform (rotation, translation, scale)
    using Umeyama's method (least-squares estimation).

    Finds R, t, s that minimize: sum(||dst - (s*R@src + t)||^2)

    Args:
        src: Nx3 source points
        dst: Nx3 destination points

    Returns:
        Tuple of (3x3 rotation matrix, scale, 3x1 translation vector)
    """
    assert src.shape == dst.shape
    n, m = src.shape

    # Compute means
    mu_src = np.mean(src, axis=0)
    mu_dst = np.mean(dst, axis=0)

    # Centered coordinates
    src_centered = src - mu_src
    dst_centered = dst - mu_dst

    # Covariance matrix
    cov = (src_centered.T @ dst_centered) / n

    # SVD
    U, _, Vt = np.linalg.svd(cov)

    # Rotation matrix
    R = Vt.T @ U.T

    # Handle reflection (ensure det(R) = +1)
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T

    # Scale
    var_src = np.sum(src_centered ** 2) / n
    s = np.trace(np.diag([1, 1, 1]) @ Vt @ U.T) / var_src if var_src > 1e-10 else 1.0

    # More numerically stable scale computation
    s = float(np.sum(dst_centered * (R @ src_centered.T).T) / np.sum(src_centered ** 2))

    # Translation
    t = mu_dst - s * (R @ mu_src)

    return R, s, t


def compute_ate(
    est_positions: NDArray[np.float64],
    gt_positions: NDArray[np.float64]
) -> float:
    """Compute Absolute Trajectory Error (ATE) RMSE.

    First aligns the estimated trajectory to ground truth using
    similarity transform, then computes RMSE.

    Args:
        est_positions: Nx3 estimated positions
        gt_positions: Nx3 ground truth positions

    Returns:
        ATE RMSE in meters
    """
    assert est_positions.shape == gt_positions.shape

    # Compute similarity transform
    R, s, t = similarity_transform(est_positions, gt_positions)

    # Apply transform
    est_aligned = (s * (R @ est_positions.T)).T + t

    # Compute RMSE
    errors = np.linalg.norm(gt_positions - est_aligned, axis=1)
    return float(np.sqrt(np.mean(errors ** 2)))


def compute_rpe(
    est_poses: list[NDArray[np.float64]],
    gt_poses: list[NDArray[np.float64]],
    delta: int = 1
) -> tuple[float, float]:
    """Compute Relative Pose Error (RPE).

    Compares relative motion between estimated and ground truth poses
    over a fixed interval (delta frames).

    Args:
        est_poses: List of 4x4 estimated pose matrices
        gt_poses: List of 4x4 ground truth pose matrices
        delta: Frame interval for relative pose comparison

    Returns:
        Tuple of (translational RPE, rotational RPE in degrees)
    """
    from src.utils.geometry import relative_pose

    trans_errors = []
    rot_errors = []

    for i in range(len(est_poses) - delta):
        # Relative poses
        rel_est = relative_pose(est_poses[i], est_poses[i + delta])
        rel_gt = relative_pose(gt_poses[i], gt_poses[i + delta])

        # Translational error
        t_err = translation_distance(rel_est[:3, 3], rel_gt[:3, 3])
        trans_errors.append(t_err)

        # Rotational error
        r_err = angle_between_rotations(rel_est[:3, :3], rel_gt[:3, :3])
        rot_errors.append(r_err)

    if not trans_errors:
        return 0.0, 0.0

    return float(np.mean(trans_errors)), float(np.mean(rot_errors))
