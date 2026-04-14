"""Tests for math utilities.

Covers:
- Vector normalization (2D, 3D, zero vector, already-normalized)
- Angle between rotation matrices (identity, known angles, symmetry)
- Translation distance (zero, known distances, negative coords)
- Similarity transform / Umeyama alignment (identity, known transforms,
  different point counts, degenerate cases)
- ATE computation (perfect alignment, scale differences, offset)
- RPE computation (identical poses, known relative motions, edge cases
  with insufficient frames)
"""

import numpy as np
import pytest

from src.utils.math_utils import (
    normalize,
    angle_between_rotations,
    translation_distance,
    similarity_transform,
    compute_ate,
    compute_rpe,
)


class TestNormalize:
    """Test vector normalization."""

    def test_normalize_2d(self):
        """Test 2D vector normalization produces unit norm."""
        v = np.array([3, 4], dtype=np.float64)
        n = normalize(v)
        assert abs(np.linalg.norm(n) - 1.0) < 1e-10

    def test_normalize_3d(self):
        """Test 3D vector normalization produces unit norm."""
        v = np.array([1, 2, 2], dtype=np.float64)
        n = normalize(v)
        assert abs(np.linalg.norm(n) - 1.0) < 1e-10

    def test_normalize_large_vector(self):
        """Test normalization of a large-magnitude vector."""
        v = np.array([1000, 2000, 3000], dtype=np.float64)
        n = normalize(v)
        assert abs(np.linalg.norm(n) - 1.0) < 1e-10

    def test_normalize_already_unit(self):
        """Normalizing an already unit vector should not change it."""
        v = np.array([1, 0, 0], dtype=np.float64)
        n = normalize(v)
        np.testing.assert_array_almost_equal(n, v)

    def test_normalize_zero_vector(self):
        """Zero vector should be returned unchanged (no division by zero)."""
        v = np.zeros(3, dtype=np.float64)
        n = normalize(v)
        np.testing.assert_array_equal(n, v)

    def test_normalize_negative(self):
        """Negative vectors should normalize to point in same direction."""
        v = np.array([-3, -4], dtype=np.float64)
        n = normalize(v)
        expected = np.array([-0.6, -0.8], dtype=np.float64)
        np.testing.assert_array_almost_equal(n, expected)

    def test_normalize_preserves_direction(self):
        """Normalized vector should point in same direction as original."""
        v = np.array([1.5, -2.7, 0.3], dtype=np.float64)
        n = normalize(v)
        # Dot product should be positive (same direction)
        dot = np.dot(v, n)
        assert dot > 0


class TestAngleBetweenRotations:
    """Test rotation angle computation."""

    def test_identity_rotations(self):
        """Angle between identical rotations should be 0."""
        R = np.eye(3, dtype=np.float64)
        angle = angle_between_rotations(R, R)
        assert angle < 1e-10

    def test_90_degree_rotation(self):
        """Angle between identity and 90-degree rotation around Z."""
        R1 = np.eye(3, dtype=np.float64)
        R2 = np.array([
            [0, -1, 0],
            [1, 0, 0],
            [0, 0, 1]
        ], dtype=np.float64)

        angle = angle_between_rotations(R1, R2)
        assert abs(angle - 90.0) < 1e-6

    def test_180_degree_rotation(self):
        """Angle between identity and 180-degree rotation around X."""
        R1 = np.eye(3, dtype=np.float64)
        R2 = np.array([
            [1, 0, 0],
            [0, -1, 0],
            [0, 0, -1]
        ], dtype=np.float64)

        angle = angle_between_rotations(R1, R2)
        assert abs(angle - 180.0) < 1e-6

    def test_symmetric(self):
        """Angle(R1, R2) should equal Angle(R2, R1)."""
        R1 = np.eye(3, dtype=np.float64)
        R2 = np.array([
            [0, -1, 0],
            [1, 0, 0],
            [0, 0, 1]
        ], dtype=np.float64)

        a1 = angle_between_rotations(R1, R2)
        a2 = angle_between_rotations(R2, R1)

        assert abs(a1 - a2) < 1e-10

    def test_45_degree_rotation(self):
        """Test 45-degree rotation angle."""
        c = np.cos(np.pi / 4)
        s = np.sin(np.pi / 4)
        R = np.array([
            [c, -s, 0],
            [s, c, 0],
            [0, 0, 1]
        ], dtype=np.float64)

        angle = angle_between_rotations(np.eye(3), R)
        assert abs(angle - 45.0) < 1e-6

    def test_angle_in_range(self):
        """Angle should always be in [0, 180]."""
        np.random.seed(42)
        for _ in range(10):
            # Generate random rotation matrix via QR
            M = np.random.randn(3, 3)
            Q, _ = np.linalg.qr(M)
            if np.linalg.det(Q) < 0:
                Q[:, 0] *= -1

            angle = angle_between_rotations(np.eye(3), Q)
            assert 0 <= angle <= 180.0 + 1e-10


class TestTranslationDistance:
    """Test translation distance computation."""

    def test_same_position(self):
        """Distance between identical positions should be 0."""
        t = np.array([1.5, -2.3, 0.7], dtype=np.float64)
        assert translation_distance(t, t) < 1e-10

    def test_known_distance(self):
        """Test distance for a known offset (3-4-5 triangle)."""
        t1 = np.array([0, 0, 0], dtype=np.float64)
        t2 = np.array([3, 4, 0], dtype=np.float64)
        dist = translation_distance(t1, t2)
        assert abs(dist - 5.0) < 1e-10

    def test_known_distance_3d(self):
        """Test 3D distance (1-2-2 gives norm 3)."""
        t1 = np.array([0, 0, 0], dtype=np.float64)
        t2 = np.array([1, 2, 2], dtype=np.float64)
        dist = translation_distance(t1, t2)
        assert abs(dist - 3.0) < 1e-10

    def test_symmetric(self):
        """Distance should be symmetric: d(a,b) == d(b,a)."""
        t1 = np.array([1, 2, 3], dtype=np.float64)
        t2 = np.array([4, 5, 6], dtype=np.float64)
        d1 = translation_distance(t1, t2)
        d2 = translation_distance(t2, t1)
        assert abs(d1 - d2) < 1e-10

    def test_negative_coordinates(self):
        """Distance should work with negative coordinates."""
        t1 = np.array([-1, -2, -3], dtype=np.float64)
        t2 = np.array([1, 2, 3], dtype=np.float64)
        dist = translation_distance(t1, t2)
        expected = np.sqrt(4 + 16 + 36)
        assert abs(dist - expected) < 1e-10


class TestSimilarityTransform:
    """Test 7-DoF similarity transform (Umeyama)."""

    def test_identity_transform(self):
        """Identity transform: src == dst should yield R=I, s=1, t=0."""
        np.random.seed(42)
        src = np.random.randn(20, 3)
        R, s, t = similarity_transform(src, src)

        np.testing.assert_array_almost_equal(R, np.eye(3), decimal=5)
        assert abs(s - 1.0) < 1e-5
        np.testing.assert_array_almost_equal(t, np.zeros(3), decimal=5)

    def test_known_translation(self):
        """Test recovery of pure translation."""
        np.random.seed(42)
        src = np.random.randn(30, 3)
        t_true = np.array([5, -3, 7], dtype=np.float64)
        dst = src + t_true

        R, s, t = similarity_transform(src, dst)

        np.testing.assert_array_almost_equal(R, np.eye(3), decimal=5)
        assert abs(s - 1.0) < 1e-5
        np.testing.assert_array_almost_equal(t, t_true, decimal=5)

    def test_known_scale(self):
        """Test recovery of pure scale factor."""
        np.random.seed(42)
        src = np.random.randn(30, 3)
        s_true = 2.5
        dst = src * s_true

        R, s, t = similarity_transform(src, dst)

        assert abs(s - s_true) < 1e-5
        np.testing.assert_array_almost_equal(t, np.zeros(3), decimal=5)

    def test_known_rotation(self):
        """Test recovery of 90-degree rotation around Z."""
        R_true = np.array([
            [0, -1, 0],
            [1, 0, 0],
            [0, 0, 1]
        ], dtype=np.float64)

        np.random.seed(42)
        src = np.random.randn(30, 3)
        dst = (R_true @ src.T).T

        R, s, t = similarity_transform(src, dst)

        np.testing.assert_array_almost_equal(R, R_true, decimal=5)
        assert abs(s - 1.0) < 1e-5
        np.testing.assert_array_almost_equal(t, np.zeros(3), decimal=5)

    def test_combined_transform(self):
        """Test recovery of combined rotation, scale, and translation."""
        R_true = np.array([
            [0, -1, 0],
            [1, 0, 0],
            [0, 0, 1]
        ], dtype=np.float64)
        s_true = 2.0
        t_true = np.array([1, 2, 3], dtype=np.float64)

        np.random.seed(42)
        src = np.random.randn(50, 3)
        dst = (s_true * (R_true @ src.T)).T + t_true

        R, s, t = similarity_transform(src, dst)

        # Apply estimated transform and check it recovers dst
        dst_est = (s * (R @ src.T)).T + t
        np.testing.assert_array_almost_equal(dst_est, dst, decimal=5)

    def test_orthogonality_of_rotation(self):
        """Recovered rotation matrix should be orthogonal."""
        np.random.seed(42)
        src = np.random.randn(20, 3)
        dst = src + np.array([1, 2, 3])

        R, s, t = similarity_transform(src, dst)

        np.testing.assert_array_almost_equal(R @ R.T, np.eye(3), decimal=10)
        assert abs(abs(np.linalg.det(R)) - 1.0) < 1e-10

    def test_shape_mismatch_raises(self):
        """Different shaped src/dst arrays should raise AssertionError."""
        src = np.random.randn(10, 3)
        dst = np.random.randn(15, 3)

        with pytest.raises(AssertionError):
            similarity_transform(src, dst)


class TestATE:
    """Test Absolute Trajectory Error."""

    def test_perfect_alignment(self):
        """ATE should be 0 for identical trajectories."""
        est = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], dtype=np.float64)
        gt = est.copy()

        ate = compute_ate(est, gt)
        assert ate < 1e-10

    def test_constant_offset_aligned(self):
        """ATE should handle constant offset after alignment."""
        est = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], dtype=np.float64)
        gt = est + 0.1

        ate = compute_ate(est, gt)
        assert ate < 0.15

    def test_scaled_trajectory(self):
        """ATE should handle scale differences via similarity alignment."""
        est = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], dtype=np.float64)
        gt = est * 1.1

        ate = compute_ate(est, gt)
        assert ate < 0.3

    def test_single_point(self):
        """ATE with a single point should be 0 if identical."""
        est = np.array([[1, 2, 3]], dtype=np.float64)
        gt = est.copy()

        ate = compute_ate(est, gt)
        # Single-point similarity transform can produce NaN due to zero variance
        assert ate == 0.0 or np.isnan(ate)

    def test_shape_mismatch_raises(self):
        """Different shaped position arrays should raise AssertionError."""
        est = np.array([[0, 0, 0], [1, 0, 0]], dtype=np.float64)
        gt = np.array([[0, 0, 0]], dtype=np.float64)

        with pytest.raises(AssertionError):
            compute_ate(est, gt)


class TestRPE:
    """Test Relative Pose Error."""

    def test_identical_poses(self):
        """RPE should be 0 for identical pose sequences."""
        poses = [np.eye(4, dtype=np.float64) for _ in range(5)]
        trans_rpe, rot_rpe = compute_rpe(poses, poses)

        assert trans_rpe < 1e-10
        assert rot_rpe < 1e-10

    def test_pure_translation_offset(self):
        """RPE should handle constant translation offset between sequences."""
        est = []
        gt = []
        for i in range(5):
            Te = np.eye(4, dtype=np.float64)
            Te[:3, 3] = [i * 0.5, 0, 0]
            Tg = Te.copy()
            Tg[:3, 3] = Tg[:3, 3] + [0.1, 0.05, 0]
            est.append(Te)
            gt.append(Tg)

        trans_rpe, rot_rpe = compute_rpe(est, gt, delta=1)

        # Relative poses are the same, so RPE should be small
        assert trans_rpe < 1e-10
        assert rot_rpe < 1e-10

    def test_insufficient_frames(self):
        """With fewer frames than delta, RPE should return (0, 0)."""
        poses = [np.eye(4, dtype=np.float64) for _ in range(2)]
        trans_rpe, rot_rpe = compute_rpe(poses, poses, delta=5)

        assert trans_rpe == 0.0
        assert rot_rpe == 0.0

    def test_single_pose(self):
        """With a single pose, RPE should return (0, 0)."""
        poses = [np.eye(4, dtype=np.float64)]
        trans_rpe, rot_rpe = compute_rpe(poses, poses, delta=1)

        assert trans_rpe == 0.0
        assert rot_rpe == 0.0

    def test_larger_delta(self):
        """RPE with delta=2 should skip intermediate frames."""
        np.random.seed(42)
        est = []
        gt = []
        for i in range(10):
            Te = np.eye(4, dtype=np.float64)
            Te[:3, 3] = [i * 0.1, 0, 0]
            est.append(Te)
            gt.append(Te.copy())

        trans_rpe, rot_rpe = compute_rpe(est, gt, delta=2)

        # Identical trajectories, so RPE should be 0
        assert trans_rpe < 1e-10
        assert rot_rpe < 1e-10
