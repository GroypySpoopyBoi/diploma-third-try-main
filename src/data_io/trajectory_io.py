"""Trajectory I/O utilities.

Read and write trajectory files in TUM RGB-D format:
[timestamp] [x] [y] [z] [qx] [qy] [qz] [qw]
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray


def write_tum_trajectory(
    path: str | Path,
    timestamps: NDArray[np.float64],
    positions: NDArray[np.float64],
    orientations: NDArray[np.float64] | None = None,
) -> None:
    """Write trajectory in TUM RGB-D format.

    Args:
        path: Output file path
        timestamps: N timestamps
        positions: Nx3 positions [x, y, z]
        orientations: Nx4 quaternions [qx, qy, qz, qw] (optional, defaults to identity)
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    n = len(timestamps)
    if orientations is None:
        orientations = np.tile([0.0, 0.0, 0.0, 1.0], (n, 1))

    with open(path, "w", encoding="utf-8") as f:
        for i in range(n):
            f.write(
                f"{timestamps[i]:.6f} "
                f"{positions[i, 0]:.6f} {positions[i, 1]:.6f} {positions[i, 2]:.6f} "
                f"{orientations[i, 0]:.6f} {orientations[i, 1]:.6f} "
                f"{orientations[i, 2]:.6f} {orientations[i, 3]:.6f}\n"
            )


def read_tum_trajectory(
    path: str | Path,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Read trajectory in TUM RGB-D format.

    Args:
        path: Input file path

    Returns:
        Tuple of (timestamps, positions Nx3, orientations Nx4)
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Trajectory file not found: {path}")

    timestamps = []
    positions = []
    orientations = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue

            parts = line.split()
            if len(parts) < 8:
                continue

            timestamps.append(float(parts[0]))
            positions.append([float(parts[1]), float(parts[2]), float(parts[3])])
            orientations.append([float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])])

    return (
        np.array(timestamps, dtype=np.float64),
        np.array(positions, dtype=np.float64),
        np.array(orientations, dtype=np.float64),
    )


def write_poses_matrix(
    path: str | Path,
    timestamps: NDArray[np.float64],
    poses: list[NDArray[np.float64]],
) -> None:
    """Write trajectory from 4x4 pose matrices.

    Args:
        path: Output file path
        timestamps: N timestamps
        poses: N 4x4 SE(3) pose matrices
    """
    from src.utils.geometry import matrix_to_quaternion

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    n = len(timestamps)
    with open(path, "w", encoding="utf-8") as f:
        for i in range(n):
            t = poses[i][:3, 3]
            q = matrix_to_quaternion(poses[i][:3, :3])
            f.write(
                f"{timestamps[i]:.6f} "
                f"{t[0]:.6f} {t[1]:.6f} {t[2]:.6f} "
                f"{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}\n"
            )


def read_groundtruth(
    path: str | Path,
) -> dict[float, tuple[NDArray[np.float64], NDArray[np.float64]]]:
    """Read ground truth trajectory file.

    Args:
        path: Path to ground truth file

    Returns:
        Dict mapping timestamp -> (position, quaternion)
    """
    path = Path(path)
    if not path.exists():
        return {}

    gt = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 8:
                continue

            timestamp = float(parts[0])

            # Skip NaN entries
            if "nan" in line.lower():
                continue

            position = np.array([float(parts[1]), float(parts[2]), float(parts[3])], dtype=np.float64)
            quaternion = np.array([float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])], dtype=np.float64)

            gt[timestamp] = (position, quaternion)

    return gt


def align_timestamps(
    est_timestamps: NDArray[np.float64],
    gt_timestamps: NDArray[np.float64],
    tolerance: float = 0.01,
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Find matching timestamps between estimated and ground truth trajectories.

    Args:
        est_timestamps: Estimated trajectory timestamps
        gt_timestamps: Ground truth timestamps
        tolerance: Maximum time difference for matching (seconds)

    Returns:
        Tuple of (est_indices, gt_indices) of matching pairs
    """
    est_indices = []
    gt_indices = []

    for i, est_ts in enumerate(est_timestamps):
        # Find closest ground truth timestamp
        diffs = np.abs(gt_timestamps - est_ts)
        min_idx = int(np.argmin(diffs))
        if diffs[min_idx] < tolerance:
            est_indices.append(i)
            gt_indices.append(min_idx)

    return np.array(est_indices, dtype=np.int64), np.array(gt_indices, dtype=np.int64)
