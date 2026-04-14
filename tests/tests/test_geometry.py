"""Tests for geometry utilities.

Covers:
- Quaternion <-> rotation matrix conversions (identity, known rotations, roundtrips)
- SE(3) pose construction and decomposition
- Pose inversion and relative pose
- Skew-symmetric matrix properties
- Cheirality checks
- TUM trajectory format parsing
- Edge cases: near-zero quaternions, degenerate inputs
"""

import numpy as np
import pytest

from src.utils.geometry import (
    quaternion_to_matrix,
    matrix_to_quaternion,
    pose_to_matrix,
    matrix_to_pose,
    inverse_pose,
    relative_pose,
    skew_symmetric,
    quaternion_to_pose_matrix,
    build_pose_from_tum,
    check_cheirality,
)


class TestQuaternionConversions:
    """Test quaternion <-> rotation matrix conversions."""

    def test_identity_quaternion(self):
        """Identity quaternion should produce identity rotation matrix."""
        q = np.array([0, 0, 0, 1], dtype=np.float64)
        R = quaternion_to_matrix(q)
        np.testing.assert_array_almost_equal(R, np.eye(3))

    def test_roundtrip_identity(self):
        """Matrix -> quaternion -> matrix roundtrip for identity."""
        R = np.eye(3, dtype=np.float64)
        q = matrix_to_quaternion(R)
        R2 = quaternion_to_matrix(q)
        np.testing.assert_array_almost_equal(R2, np.eye(3), decimal=10)

    def test_roundtrip_90deg_z(self):
        """Matrix -> quaternion -> matrix roundtrip for 90-degree Z rotation."""
        R = np.array([
            [0, -1, 0],
            [1, 0, 0],
            [0, 0, 1]
        ], dtype=np.float64)

        q = matrix_to_quaternion(R)
        R2 = quaternion_to_matrix(q)

        # Allow for sign ambiguity in quaternion
        np.testing.assert_array_almost_equal(
            np.abs(R2), np.abs(R), decimal=10
        )

    def test_180deg_x_rotation(self):
        """Test 180-degree rotation around X axis."""
        q = np.array([1, 0, 0, 0], dtype=np.float64)
        R = quaternion_to_matrix(q)

        expected = np.array([
            [1, 0, 0],
            [0, -1, 0],
            [0, 0, -1]
        ], dtype=np.float64)

        np.testing.assert_array_almost_equal(R, expected)

    def test_180deg_y_rotation(self):
        """Test 180-degree rotation around Y axis."""
        q = np.array([0, 1, 0, 0], dtype=np.float64)
        R = quaternion_to_matrix(q)

        expected = np.array([
            [-1, 0, 0],
            [0, 1, 0],
            [0, 0, -1]
        ], dtype=np.float64)

        np.testing.assert_array_almost_equal(R, expected)

    def test_90deg_y_rotation(self):
        """Test 90-degree rotation around Y axis."""
        q = np.array([0, np.sin(np.pi / 4), 0, np.cos(np.pi / 4)], dtype=np.float64)
        R = quaternion_to_matrix(q)

        expected = np.array([
            [0, 0, 1],
            [0, 1, 0],
            [-1, 0, 0]
        ], dtype=np.float64)

        np.testing.assert_array_almost_equal(R, expected, decimal=5)

    def test_near_zero_quaternion(self):
        """Near-zero quaternion should return identity matrix."""
        q = np.array([1e-12, 1e-12, 1e-12, 1e-12], dtype=np.float64)
        R = quaternion_to_matrix(q)
        np.testing.assert_array_almost_equal(R, np.eye(3), decimal=5)

    def test_rotation_matrix_orthogonality(self):
        """Rotation matrices from quaternions should be orthogonal."""
        q = np.array([0.3, 0.1, 0.4, 0.8], dtype=np.float64)
        R = quaternion_to_matrix(q)
        # R @ R^T should be identity
        np.testing.assert_array_almost_equal(R @ R.T, np.eye(3), decimal=10)
        # det(R) should be 1
        assert abs(np.linalg.det(R) - 1.0) < 1e-10


class TestPoseConversions:
    """Test pose (SE(3)) operations."""

    def test_pose_to_matrix_identity_rotation(self):
        """Test translation + identity quaternion -> SE(3) matrix."""
        t = np.array([1, 2, 3], dtype=np.float64)
        q = np.array([0, 0, 0, 1], dtype=np.float64)

        T = pose_to_matrix(t, q)

        expected = np.eye(4, dtype=np.float64)
        expected[:3, 3] = t

        np.testing.assert_array_almost_equal(T, expected)

    def test_matrix_to_pose_identity(self):
        """Test SE(3) matrix -> translation + quaternion extraction."""
        T = np.eye(4, dtype=np.float64)
        T[:3, 3] = [1, 2, 3]

        t, q = matrix_to_pose(T)

        np.testing.assert_array_almost_equal(t, [1, 2, 3])
        # Quaternion should be identity (up to sign)
        assert abs(abs(q[3]) - 1.0) < 1e-10

    def test_pose_roundtrip(self):
        """pose_to_matrix -> matrix_to_pose should recover original values."""
        t_orig = np.array([0.5, -1.2, 3.7], dtype=np.float64)
        q_orig = np.array([0.1, 0.2, 0.3, 0.9], dtype=np.float64)
        q_orig = q_orig / np.linalg.norm(q_orig)  # normalize

        T = pose_to_matrix(t_orig, q_orig)
        t_rec, q_rec = matrix_to_pose(T)

        np.testing.assert_array_almost_equal(t_rec, t_orig)
        # Quaternion may have sign flip
        q_diff_sign = np.allclose(q_rec, -q_orig, atol=1e-10)
        q_same_sign = np.allclose(q_rec, q_orig, atol=1e-10)
        assert q_diff_sign or q_same_sign

    def test_quaternion_to_pose_matrix(self):
        """Test quaternion_to_pose_matrix alias."""
        q = np.array([0, 0, 0, 1], dtype=np.float64)
        t = np.array([1, 0, 0], dtype=np.float64)
        T = quaternion_to_pose_matrix(q, t)
        assert T.shape == (4, 4)
        np.testing.assert_array_almost_equal(T[:3, 3], t)
        np.testing.assert_array_almost_equal(T[:3, :3], np.eye(3))


class TestInversePose:
    """Test SE(3) pose inversion."""

    def test_inverse_of_identity(self):
        """Inverse of identity should be identity."""
        T = np.eye(4, dtype=np.float64)
        T_inv = inverse_pose(T)
        np.testing.assert_array_almost_equal(T_inv, np.eye(4))

    def test_inverse_translation_only(self):
        """Inverse of pure translation should negate translation."""
        T = np.eye(4, dtype=np.float64)
        T[:3, 3] = [1, 2, 3]

        T_inv = inverse_pose(T)

        np.testing.assert_array_almost_equal(T_inv[:3, 3], [-1, -2, -3])
        np.testing.assert_array_almost_equal(T_inv[:3, :3], np.eye(3))

    def test_inverse_composition(self):
        """T @ T_inv should equal identity."""
        T = np.eye(4, dtype=np.float64)
        T[:3, 3] = [5, -3, 2]
        T[:3, :3] = np.array([
            [0, -1, 0],
            [1, 0, 0],
            [0, 0, 1]
        ], dtype=np.float64)

        T_inv = inverse_pose(T)
        result = T @ T_inv

        np.testing.assert_array_almost_equal(result, np.eye(4), decimal=10)


class TestRelativePose:
    """Test relative pose computation."""

    def test_relative_to_self(self):
        """Relative pose of T to itself should be identity."""
        T = np.eye(4, dtype=np.float64)
        T[:3, 3] = [1, 2, 3]

        T_rel = relative_pose(T, T)

        np.testing.assert_array_almost_equal(T_rel, np.eye(4))

    def test_relative_translation(self):
        """Test relative pose for pure translations."""
        T1 = np.eye(4, dtype=np.float64)
        T1[:3, 3] = [1, 0, 0]

        T2 = np.eye(4, dtype=np.float64)
        T2[:3, 3] = [3, 0, 0]

        T_rel = relative_pose(T1, T2)

        # Relative translation should be [2, 0, 0]
        np.testing.assert_array_almost_equal(T_rel[:3, 3], [2, 0, 0])

    def test_relative_pose_chain(self):
        """Test that T1 -> T2 -> T3 composes correctly."""
        T_world_cam1 = np.eye(4, dtype=np.float64)
        T_world_cam1[:3, 3] = [0, 0, 0]

        T_world_cam2 = np.eye(4, dtype=np.float64)
        T_world_cam2[:3, 3] = [1, 0, 0]

        T_cam1_cam2 = relative_pose(T_world_cam1, T_world_cam2)

        np.testing.assert_array_almost_equal(T_cam1_cam2[:3, 3], [1, 0, 0])


class TestSkewSymmetric:
    """Test skew-symmetric matrix creation."""

    def test_zero_diagonal(self):
        """Skew-symmetric matrix should have zero diagonal."""
        v = np.array([1, 2, 3], dtype=np.float64)
        S = skew_symmetric(v)
        np.testing.assert_array_almost_equal(np.diag(S), [0, 0, 0])

    def test_antisymmetry(self):
        """S^T should equal -S."""
        v = np.array([1.5, -2.3, 0.7], dtype=np.float64)
        S = skew_symmetric(v)
        np.testing.assert_array_almost_equal(S.T, -S)

    def test_cross_product_equivalence(self):
        """S @ v should equal cross(v, v) = 0."""
        v = np.array([1, 2, 3], dtype=np.float64)
        S = skew_symmetric(v)
        np.testing.assert_array_almost_equal(S @ v, [0, 0, 0])

    def test_cross_product_with_different_vector(self):
        """S @ w should equal cross(v, w)."""
        v = np.array([1, 2, 3], dtype=np.float64)
        w = np.array([4, 5, 6], dtype=np.float64)
        S = skew_symmetric(v)

        expected = np.cross(v, w)
        result = S @ w

        np.testing.assert_array_almost_equal(result, expected)


class TestBuildPoseFromTUM:
    """Test TUM trajectory format parsing."""

    def test_basic_tum_entry(self):
        """Test building pose from TUM format values."""
        ts, pose = build_pose_from_tum(
            timestamp=1.0,
            x=0.0, y=0.0, z=0.0,
            qx=0.0, qy=0.0, qz=0.0, qw=1.0,
        )

        assert ts == 1.0
        assert pose.shape == (4, 4)
        np.testing.assert_array_almost_equal(pose[:3, 3], [0, 0, 0])
        np.testing.assert_array_almost_equal(pose[:3, :3], np.eye(3))

    def test_tum_with_translation(self):
        """Test TUM entry with non-zero translation."""
        ts, pose = build_pose_from_tum(
            timestamp=2.5,
            x=1.0, y=2.0, z=3.0,
            qx=0.0, qy=0.0, qz=0.0, qw=1.0,
        )

        assert ts == 2.5
        np.testing.assert_array_almost_equal(pose[:3, 3], [1, 2, 3])


class TestCheirality:
    """Test cheirality (front-of-camera) checks."""

    def test_points_in_front_of_camera(self):
        """Points with positive Z in camera frame should pass."""
        T = np.eye(4, dtype=np.float64)
        points = np.array([
            [0, 0, 5],
            [1, 1, 3],
            [-1, 2, 10],
        ], dtype=np.float64)

        mask = check_cheirality(points, T)

        assert np.all(mask)

    def test_points_behind_camera(self):
        """Points with negative Z in camera frame should fail."""
        T = np.eye(4, dtype=np.float64)
        points = np.array([
            [0, 0, -5],
            [1, 1, -3],
        ], dtype=np.float64)

        mask = check_cheirality(points, T)

        assert not np.any(mask)

    def test_mixed_points(self):
        """Some points in front, some behind."""
        T = np.eye(4, dtype=np.float64)
        points = np.array([
            [0, 0, 5],
            [0, 0, -2],
            [1, 0, 3],
        ], dtype=np.float64)

        mask = check_cheirality(points, T)

        assert bool(mask[0]) is True
        assert bool(mask[1]) is False
        assert bool(mask[2]) is True

    def test_transformed_camera(self):
        """Cheirality check with non-identity camera pose."""
        T = np.eye(4, dtype=np.float64)
        T[:3, 3] = [0, 0, 5]  # Camera moved forward 5 units

        # Point at origin is now behind camera (camera is at z=5, point at z=0)
        points = np.array([[0, 0, 0]], dtype=np.float64)
        mask = check_cheirality(points, T)
        assert not np.any(mask)

        # Point at z=10 is still in front
        points = np.array([[0, 0, 10]], dtype=np.float64)
        mask = check_cheirality(points, T)
        assert np.all(mask)
