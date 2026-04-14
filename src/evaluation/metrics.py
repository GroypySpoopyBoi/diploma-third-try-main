"""Evaluation metrics module.

Computes:
- ATE (Absolute Trajectory Error)
- RPE (Relative Pose Error)
- Drift per 100m
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


class EvaluationMetrics:
    """Computes SLAM evaluation metrics."""

    @staticmethod
    def compute_ate(
        est_timestamps: NDArray[np.float64],
        est_positions: NDArray[np.float64],
        gt_timestamps: NDArray[np.float64],
        gt_positions: NDArray[np.float64],
        timestamp_tolerance: float = 0.01,
    ) -> dict[str, float]:
        """Compute Absolute Trajectory Error.

        Aligns estimated trajectory to ground truth using
        7-DoF similarity transform, then computes RMSE.

        Args:
            est_timestamps: Estimated trajectory timestamps
            est_positions: Nx3 estimated positions
            gt_timestamps: Ground truth timestamps
            gt_positions: Nx3 ground truth positions
            timestamp_tolerance: Max time diff for matching

        Returns:
            Dict with ATE statistics
        """
        # Match timestamps
        est_idx, gt_idx = _align_timestamps(
            est_timestamps, gt_timestamps, timestamp_tolerance,
        )

        if len(est_idx) < 3:
            return {"ate_rmse": float("inf"), "ate_mean": float("inf"), "n_matches": 0}

        est_matched = est_positions[est_idx]
        gt_matched = gt_positions[gt_idx]

        # Compute similarity transform (Umeyama)
        R, s, t = _similarity_transform(est_matched, gt_matched)

        # Apply transform
        est_aligned = (s * (R @ est_matched.T)).T + t

        # Compute errors
        errors = np.linalg.norm(gt_matched - est_aligned, axis=1)

        return {
            "ate_rmse": float(np.sqrt(np.mean(errors ** 2))),
            "ate_mean": float(np.mean(errors)),
            "ate_median": float(np.median(errors)),
            "ate_std": float(np.std(errors)),
            "ate_min": float(np.min(errors)),
            "ate_max": float(np.max(errors)),
            "n_matches": len(est_idx),
        }

    @staticmethod
    def compute_rpe(
        est_poses: list[NDArray[np.float64]],
        gt_poses: list[NDArray[np.float64]],
        delta: int = 1,
    ) -> dict[str, float]:
        """Compute Relative Pose Error.

        Args:
            est_poses: Estimated 4x4 pose matrices
            gt_poses: Ground truth 4x4 pose matrices
            delta: Frame interval

        Returns:
            Dict with RPE statistics
        """
        n_pairs = len(est_poses) - delta
        if n_pairs < 1:
            return {"rpe_trans": float("inf"), "rpe_rotation": float("inf")}

        trans_errors = []
        rot_errors = []

        for i in range(n_pairs):
            # Relative poses
            T_rel_est = np.linalg.inv(est_poses[i]) @ est_poses[i + delta]
            T_rel_gt = np.linalg.inv(gt_poses[i]) @ gt_poses[i + delta]

            # Translational error
            t_err = np.linalg.norm(T_rel_est[:3, 3] - T_rel_gt[:3, 3])
            trans_errors.append(t_err)

            # Rotational error
            R_rel = T_rel_est[:3, :3].T @ T_rel_gt[:3, :3]
            cos_theta = (np.trace(R_rel) - 1) / 2
            cos_theta = np.clip(cos_theta, -1, 1)
            r_err = float(np.degrees(np.arccos(cos_theta)))
            rot_errors.append(r_err)

        return {
            "rpe_trans_mean": float(np.mean(trans_errors)),
            "rpe_trans_std": float(np.std(trans_errors)),
            "rpe_trans_median": float(np.median(trans_errors)),
            "rpe_rotation_mean": float(np.mean(rot_errors)),
            "rpe_rotation_std": float(np.std(rot_errors)),
            "rpe_rotation_median": float(np.median(rot_errors)),
        }

    @staticmethod
    def compute_drift(
        est_positions: NDArray[np.float64],
        gt_positions: NDArray[np.float64],
        segment_length: float = 100.0,
    ) -> float:
        """Compute drift per specified distance (meters).

        Args:
            est_positions: Estimated positions
            gt_positions: Ground truth positions
            segment_length: Segment length for drift calculation (meters)

        Returns:
            Drift as percentage of distance traveled
        """
        n = min(len(est_positions), len(gt_positions))
        if n < 2:
            return float("inf")

        # Align trajectories first
        R, s, t = _similarity_transform(est_positions, gt_positions)
        est_aligned = (s * (R @ est_positions.T)).T + t

        # Compute cumulative distance
        gt_distances = np.linalg.norm(
            gt_positions[1:] - gt_positions[:-1], axis=1,
        )
        cumulative_gt = np.concatenate([[0], np.cumsum(gt_distances)])

        # Find segments
        drifts = []
        segment_start = 0.0
        segment_idx = 0

        for i in range(1, n):
            if cumulative_gt[i] - segment_start >= segment_length:
                # Compute drift for this segment
                est_segment = est_aligned[segment_idx:i + 1]
                gt_segment = gt_positions[segment_idx:i + 1]

                # End-to-end distance
                est_end_to_start = np.linalg.norm(est_segment[-1] - est_segment[0])
                gt_end_to_start = np.linalg.norm(gt_segment[-1] - gt_segment[0])

                if gt_end_to_start > 0.01:
                    drift = abs(est_end_to_start - gt_end_to_start) / gt_end_to_start * 100
                    drifts.append(drift)

                segment_start = cumulative_gt[i]
                segment_idx = i

        return float(np.mean(drifts)) if drifts else float("inf")


def _align_timestamps(
    est_ts: NDArray[np.float64],
    gt_ts: NDArray[np.float64],
    tolerance: float = 0.01,
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Match timestamps between estimated and ground truth."""
    est_idx = []
    gt_idx = []

    for i, est_t in enumerate(est_ts):
        diffs = np.abs(gt_ts - est_t)
        min_idx = int(np.argmin(diffs))
        if diffs[min_idx] < tolerance:
            est_idx.append(i)
            gt_idx.append(min_idx)

    return np.array(est_idx, dtype=np.int64), np.array(gt_idx, dtype=np.int64)


def _similarity_transform(
    src: NDArray[np.float64],
    dst: NDArray[np.float64],
) -> tuple[NDArray[np.float64], float, NDArray[np.float64]]:
    """7-DoF similarity transform (Umeyama)."""
    n, m = src.shape
    mu_src = np.mean(src, axis=0)
    mu_dst = np.mean(dst, axis=0)

    src_c = src - mu_src
    dst_c = dst - mu_dst

    cov = (src_c.T @ dst_c) / n
    U, _, Vt = np.linalg.svd(cov)

    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T

    var_src = np.sum(src_c ** 2) / n
    s = float(np.sum(dst_c * (R @ src_c.T).T) / np.sum(src_c ** 2)) if var_src > 1e-10 else 1.0

    t = mu_dst - s * (R @ mu_src)

    return R, s, t
