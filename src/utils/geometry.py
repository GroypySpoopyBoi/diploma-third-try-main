"""Geometry utilities for SLAM: SO(3), SE(3), quaternions."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def quaternion_to_matrix(q: NDArray[np.float64]) -> NDArray[np.float64]:
    """Convert quaternion (qx, qy, qz, qw) to 3x3 rotation matrix.

    Args:
        q: Quaternion as [qx, qy, qz, qw]

    Returns:
        3x3 rotation matrix
    """
    qx, qy, qz, qw = q
    norm_sq = qx**2 + qy**2 + qz**2 + qw**2
    if norm_sq < 1e-10:
        return np.eye(3, dtype=np.float64)

    s = 2.0 / norm_sq
    x2, y2, z2 = qx*qx, qy*qy, qz*qz
    xy, xz, yz = qx*qy, qx*qz, qy*qz
    xw, yw, zw = qx*qw, qy*qw, qz*qw

    return np.array([
        [1 - s*(y2 + z2), s*(xy - zw),     s*(xz + yw)],
        [s*(xy + zw),     1 - s*(x2 + z2), s*(yz - xw)],
        [s*(xz - yw),     s*(yz + xw),     1 - s*(x2 + y2)]
    ], dtype=np.float64)


def matrix_to_quaternion(R: NDArray[np.float64]) -> NDArray[np.float64]:
    """Convert 3x3 rotation matrix to quaternion (qx, qy, qz, qw).

    Uses the robust method from "Quaternion Calculus and Parameter Animation"
    by Ken Shoemake.

    Args:
        R: 3x3 rotation matrix

    Returns:
        Quaternion as [qx, qy, qz, qw]
    """
    tr = np.trace(R)

    if tr > 0:
        S = np.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * S
        qx = (R[2, 1] - R[1, 2]) / S
        qy = (R[0, 2] - R[2, 0]) / S
        qz = (R[1, 0] - R[0, 1]) / S
    elif (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
        S = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        qw = (R[2, 1] - R[1, 2]) / S
        qx = 0.25 * S
        qy = (R[0, 1] + R[1, 0]) / S
        qz = (R[0, 2] + R[2, 0]) / S
    elif R[1, 1] > R[2, 2]:
        S = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        qw = (R[0, 2] - R[2, 0]) / S
        qx = (R[0, 1] + R[1, 0]) / S
        qy = 0.25 * S
        qz = (R[1, 2] + R[2, 1]) / S
    else:
        S = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        qw = (R[1, 0] - R[0, 1]) / S
        qx = (R[0, 2] + R[2, 0]) / S
        qy = (R[1, 2] + R[2, 1]) / S
        qz = 0.25 * S

    return np.array([qx, qy, qz, qw], dtype=np.float64)


def pose_to_matrix(t: NDArray[np.float64], q: NDArray[np.float64]) -> NDArray[np.float64]:
    """Convert translation and quaternion to 4x4 SE(3) matrix.

    Args:
        t: Translation vector [x, y, z]
        q: Quaternion [qx, qy, qz, qw]

    Returns:
        4x4 SE(3) transformation matrix
    """
    R = quaternion_to_matrix(q)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def matrix_to_pose(T: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Extract translation and quaternion from 4x4 SE(3) matrix.

    Args:
        T: 4x4 SE(3) transformation matrix

    Returns:
        Tuple of (translation [x,y,z], quaternion [qx,qy,qz,qw])
    """
    t = T[:3, 3].copy()
    q = matrix_to_quaternion(T[:3, :3])
    return t, q


def inverse_pose(T: NDArray[np.float64]) -> NDArray[np.float64]:
    """Compute inverse of SE(3) transformation efficiently.

    For T = [R | t; 0 | 1], inverse is [R^T | -R^T*t; 0 | 1]

    Args:
        T: 4x4 SE(3) transformation matrix

    Returns:
        Inverse 4x4 SE(3) matrix
    """
    T_inv = np.eye(4, dtype=np.float64)
    R_T = T[:3, :3].T
    T_inv[:3, :3] = R_T
    T_inv[:3, 3] = -R_T @ T[:3, 3]
    return T_inv


def relative_pose(T1: NDArray[np.float64], T2: NDArray[np.float64]) -> NDArray[np.float64]:
    """Compute relative pose from T1 to T2: T_12 = T1^{-1} @ T2.

    Args:
        T1: Source pose
        T2: Target pose

    Returns:
        Relative transformation from T1 to T2
    """
    return inverse_pose(T1) @ T2


def skew_symmetric(v: NDArray[np.float64]) -> NDArray[np.float64]:
    """Create 3x3 skew-symmetric matrix from 3D vector.

    Args:
        v: 3D vector

    Returns:
        3x3 skew-symmetric matrix
    """
    return np.array([
        [0, -v[2], v[1]],
        [v[2], 0, -v[0]],
        [-v[1], v[0], 0]
    ], dtype=np.float64)


def rotation_vector_to_matrix(rvec: NDArray[np.float64]) -> NDArray[np.float64]:
    """Convert rotation vector (axis-angle) to rotation matrix using Rodrigues formula.

    Args:
        rvec: Rotation vector [rx, ry, rz], magnitude = angle, direction = axis

    Returns:
        3x3 rotation matrix
    """
    import cv2
    R, _ = cv2.Rodrigues(rvec)
    return R


def project_points(
    points_3d: NDArray[np.float64],
    K: NDArray[np.float64],
    dist_coeffs: NDArray[np.float64] | None = None
) -> NDArray[np.float64]:
    """Project 3D points to image plane.

    Args:
        points_3d: Nx3 array of 3D points
        K: 3x3 camera intrinsic matrix
        dist_coeffs: Distortion coefficients (optional)

    Returns:
        Nx2 array of projected pixel coordinates
    """
    import cv2
    points_2d, _ = cv2.projectPoints(
        points_3d.reshape(-1, 1, 3),
        np.zeros(3, dtype=np.float64),
        np.zeros(3, dtype=np.float64),
        K,
        dist_coeffs if dist_coeffs is not None else np.zeros(5, dtype=np.float64)
    )
    return points_2d.reshape(-1, 2)


def triangulate_points(
    pts1: NDArray[np.float64],
    pts2: NDArray[np.float64],
    P1: NDArray[np.float64],
    P2: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Triangulate 3D points from two views using DLT (Direct Linear Transform).

    Args:
        pts1: Nx2 points in first image
        pts2: Nx2 points in second image
        P1: 3x4 projection matrix of first camera
        P2: 3x4 projection matrix of second camera

    Returns:
        Nx3 triangulated 3D points
    """
    import cv2
    points_4d = cv2.triangulatePoints(P1, P2, pts1.T, pts2.T)
    # Convert from homogeneous coordinates
    points_3d = points_4d[:3] / points_4d[3]
    return points_3d.T


def quaternion_to_pose_matrix(q: NDArray[np.float64], t: NDArray[np.float64]) -> NDArray[np.float64]:
    """Convert quaternion and translation to 4x4 SE(3) matrix.
    
    Args:
        q: Quaternion [qx, qy, qz, qw]
        t: Translation vector [x, y, z]
        
    Returns:
        4x4 SE(3) transformation matrix
    """
    R = quaternion_to_matrix(q)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def build_pose_from_tum(
    timestamp: float,
    x: float, y: float, z: float,
    qx: float, qy: float, qz: float, qw: float,
) -> tuple[float, NDArray[np.float64]]:
    """Build 4x4 pose matrix from TUM trajectory format entry.
    
    Args:
        timestamp: Frame timestamp
        x, y, z: Position coordinates
        qx, qy, qz, qw: Quaternion components
        
    Returns:
        Tuple of (timestamp, 4x4 pose matrix)
    """
    t = np.array([x, y, z], dtype=np.float64)
    q = np.array([qx, qy, qz, qw], dtype=np.float64)
    return timestamp, quaternion_to_pose_matrix(q, t)


def check_cheirality(
    points_3d: NDArray[np.float64],
    T: NDArray[np.float64]
) -> NDArray[np.bool_]:
    """Check cheirality constraint: points must be in front of camera.

    Args:
        points_3d: Nx3 points in world coordinates
        T: 4x4 camera pose matrix

    Returns:
        Boolean mask of points in front of camera (positive Z in camera frame)
    """
    # Transform points to camera coordinates
    T_inv = inverse_pose(T)
    points_cam = (T_inv[:3, :3] @ points_3d.T + T_inv[:3, 3:4]).T
    return points_cam[:, 2] > 0
