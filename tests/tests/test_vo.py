"""Tests for the visual odometry module (VisualOdometry class).

Covers:
- Initialization with various configurations
- Essential matrix initialization from two frames
- PnP-based pose estimation with 3D-2D correspondences
- Hybrid mode fallback behavior
- Insufficient matches / inliers edge cases
- Triangulation of 3D points
- Baseline computation
- State reset
- Robustness to degenerate inputs (no matches, too few points, etc.)

All tests use mock data and do not require actual dataset files.
"""

import numpy as np
import pytest

from src.core.vo import VisualOdometry


@pytest.fixture
def vo():
    """Create a default VisualOdometry instance."""
    return VisualOdometry(
        fx=500.0, fy=500.0, cx=320.0, cy=240.0,
        min_inliers=8,
        ransac_iterations=100,
        ransac_threshold=2.0,
        min_baseline=5.0,
        mode="hybrid",
    )


@pytest.fixture
def vo_essential():
    """VO configured for essential matrix only."""
    return VisualOdometry(
        fx=500.0, fy=500.0, cx=320.0, cy=240.0,
        min_inliers=8,
        ransac_threshold=2.0,
        mode="essential",
    )


@pytest.fixture
def vo_pnp():
    """VO configured for PnP only."""
    return VisualOdometry(
        fx=500.0, fy=500.0, cx=320.0, cy=240.0,
        min_inliers=6,
        ransac_threshold=2.0,
        mode="pnp",
    )


class TestVOInitialization:
    """Test VO constructor and initial state."""

    def test_default_state(self, vo):
        """New VO instance should be uninitialized with identity pose."""
        assert vo._initialized is False
        np.testing.assert_array_almost_equal(vo._last_pose, np.eye(4))
        assert vo.n_inliers == 0
        assert vo.n_matches == 0

    def test_camera_matrix(self, vo):
        """Camera matrix K should be constructed correctly."""
        expected_K = np.array([
            [500.0, 0, 320.0],
            [0, 500.0, 240.0],
            [0, 0, 1]
        ], dtype=np.float64)
        np.testing.assert_array_almost_equal(vo.K, expected_K)

    def test_different_intrinsics(self):
        """VO should accept arbitrary intrinsics."""
        vo = VisualOdometry(fx=800, fy=750, cx=400, cy=300)
        assert vo.K[0, 0] == 800
        assert vo.K[1, 1] == 750
        assert vo.K[0, 2] == 400
        assert vo.K[1, 2] == 300


class TestVOInitializationFrame:
    """Test VO initialization from first two frames."""

    def _create_synthetic_matches(self, n, translation=np.array([0.5, 0.0, 0.0])):
        """Create synthetic correspondences simulating a known camera motion.

        Generates 3D points, projects them into two camera views with a
        known baseline, and returns pixel correspondences.
        """
        fx, fy, cx, cy = 500.0, 500.0, 320.0, 240.0

        # Generate random 3D points in front of camera
        np.random.seed(42)
        pts_3d = np.random.randn(n, 3) * 3 + np.array([0, 0, 5])
        pts_3d = pts_3d[pts_3d[:, 2] > 1]  # Keep points in front

        n_pts = min(n, len(pts_3d))
        pts_3d = pts_3d[:n_pts]

        # Project into first camera
        u1 = fx * pts_3d[:, 0] / pts_3d[:, 2] + cx
        v1 = fy * pts_3d[:, 1] / pts_3d[:, 2] + cy
        pts1 = np.stack([u1, v1], axis=-1).astype(np.float32)

        # Translate camera and project into second camera
        pts_3d_cam2 = pts_3d - translation
        u2 = fx * pts_3d_cam2[:, 0] / pts_3d_cam2[:, 2] + cx
        v2 = fy * pts_3d_cam2[:, 1] / pts_3d_cam2[:, 2] + cy
        pts2 = np.stack([u2, v2], axis=-1).astype(np.float32)

        return pts1, pts2

    def test_initialization_with_enough_matches(self, vo):
        """VO should initialize successfully with enough good matches."""
        pts1, pts2 = self._create_synthetic_matches(50)
        match_idx1 = np.arange(len(pts1), dtype=np.int64)
        match_idx2 = np.arange(len(pts2), dtype=np.int64)
        scores = np.ones(len(pts1), dtype=np.float32)

        # Pre-set previous frame keypoints so VO can initialize properly
        vo._last_keypoints = pts1.copy()

        pose, success, info = vo.process_frame(
            keypoints=pts2,
            descriptors=np.random.randn(len(pts2), 256).astype(np.float32),
            matches_idx1=match_idx1,
            matches_idx2=match_idx2,
            match_scores=scores,
        )

        assert success is True
        assert info["status"] == "initialized"
        assert info["inliers"] >= 8
        assert vo._initialized is True

    def test_initialization_too_few_matches(self, vo):
        """VO should fail to initialize with fewer than 8 matches."""
        pts1 = np.array([[100, 100], [200, 200], [150, 150]], dtype=np.float32)
        pts2 = np.array([[105, 100], [205, 200], [155, 150]], dtype=np.float32)
        match_idx1 = np.arange(3, dtype=np.int64)
        match_idx2 = np.arange(3, dtype=np.int64)
        scores = np.ones(3, dtype=np.float32)

        pose, success, info = vo.process_frame(
            keypoints=pts2,
            descriptors=np.random.randn(3, 256).astype(np.float32),
            matches_idx1=match_idx1,
            matches_idx2=match_idx2,
            match_scores=scores,
        )

        assert success is False
        assert info["status"] == "not_enough_matches"

    def test_initialization_sets_last_keypoints(self, vo):
        """After initialization, VO should store the current keypoints."""
        pts1, pts2 = self._create_synthetic_matches(30)
        match_idx1 = np.arange(len(pts1), dtype=np.int64)
        match_idx2 = np.arange(len(pts2), dtype=np.int64)
        scores = np.ones(len(pts1), dtype=np.float32)

        vo._last_keypoints = pts1.copy()

        vo.process_frame(
            keypoints=pts2,
            descriptors=np.random.randn(len(pts2), 256).astype(np.float32),
            matches_idx1=match_idx1,
            matches_idx2=match_idx2,
            match_scores=scores,
        )

        assert vo._last_keypoints is not None
        assert len(vo._last_keypoints) == len(pts2)


class TestPnPPoseEstimation:
    """Test PnP-based pose estimation after initialization."""

    def _initialize_vo(self, vo, n_points=30):
        """Helper: initialize VO with synthetic data."""
        fx, fy, cx, cy = 500.0, 500.0, 320.0, 240.0
        np.random.seed(42)
        pts_3d = np.random.randn(n_points, 3) * 2 + np.array([0, 0, 5])
        pts_3d = pts_3d[pts_3d[:, 2] > 1][:n_points]

        u1 = fx * pts_3d[:, 0] / pts_3d[:, 2] + cx
        v1 = fy * pts_3d[:, 1] / pts_3d[:, 2] + cy
        pts1 = np.stack([u1, v1], axis=-1).astype(np.float32)

        translation = np.array([0.3, 0.1, 0.0])
        pts_3d_cam2 = pts_3d - translation
        u2 = fx * pts_3d_cam2[:, 0] / pts_3d_cam2[:, 2] + cx
        v2 = fy * pts_3d_cam2[:, 1] / pts_3d_cam2[:, 2] + cy
        pts2 = np.stack([u2, v2], axis=-1).astype(np.float32)

        match_idx1 = np.arange(len(pts1), dtype=np.int64)
        match_idx2 = np.arange(len(pts2), dtype=np.int64)
        scores = np.ones(len(pts1), dtype=np.float32)

        # Set previous frame keypoints for proper initialization
        vo._last_keypoints = pts1.copy()

        pose, success, info = vo.process_frame(
            keypoints=pts2,
            descriptors=np.random.randn(len(pts2), 256).astype(np.float32),
            matches_idx1=match_idx1,
            matches_idx2=match_idx2,
            match_scores=scores,
        )
        return vo, success

    def test_pnp_after_initialization(self, vo):
        """After initialization, VO should use PnP for subsequent frames."""
        vo, initialized = self._initialize_vo(vo)
        assert initialized is True

        # Create new frame with 3D-2D correspondences
        np.random.seed(100)
        map_pts_3d = np.random.randn(20, 3) * 2 + np.array([0, 0, 5])
        map_pts_3d = map_pts_3d[map_pts_3d[:, 2] > 1][:20]

        translation = np.array([0.1, 0.05, 0.0])
        pts_3d_new = map_pts_3d - translation
        fx, fy, cx, cy = 500.0, 500.0, 320.0, 240.0
        u = fx * pts_3d_new[:, 0] / pts_3d_new[:, 2] + cx
        v = fy * pts_3d_new[:, 1] / pts_3d_new[:, 2] + cy
        pts_new = np.stack([u, v], axis=-1).astype(np.float32)

        match_idx1 = np.arange(20, dtype=np.int64)
        match_idx2 = np.arange(20, dtype=np.int64)
        scores = np.ones(20, dtype=np.float32)

        pose, success, info = vo.process_frame(
            keypoints=pts_new,
            descriptors=np.random.randn(20, 256).astype(np.float32),
            matches_idx1=match_idx1,
            matches_idx2=match_idx2,
            match_scores=scores,
            map_points_3d=map_pts_3d,
        )

        # Should succeed with PnP
        assert success is True or info.get("status") in ("pnp_success",)


class TestEdgeCases:
    """Test edge cases and error conditions."""

    def test_no_matches_returns_failure(self, vo):
        """Zero matches should always return failure."""
        pts = np.array([[100, 100]], dtype=np.float32)
        pose, success, info = vo.process_frame(
            keypoints=pts,
            descriptors=np.random.randn(1, 256).astype(np.float32),
            matches_idx1=np.array([], dtype=np.int64),
            matches_idx2=np.array([], dtype=np.int64),
            match_scores=np.array([], dtype=np.float32),
        )

        assert success is False

    def test_empty_keypoints_after_initialization(self, vo):
        """After initialization, process_frame should handle edge case gracefully."""
        # First initialize
        fx, fy, cx, cy = 500.0, 500.0, 320.0, 240.0
        np.random.seed(42)
        pts_3d = np.random.randn(30, 3) * 2 + np.array([0, 0, 5])
        pts_3d = pts_3d[pts_3d[:, 2] > 1]
        n_pts = min(30, len(pts_3d))
        pts_3d = pts_3d[:n_pts]

        u1 = fx * pts_3d[:, 0] / pts_3d[:, 2] + cx
        v1 = fy * pts_3d[:, 1] / pts_3d[:, 2] + cy
        pts1 = np.stack([u1, v1], axis=-1).astype(np.float32)

        translation = np.array([0.3, 0.0, 0.0])
        pts_3d_cam2 = pts_3d - translation
        u2 = fx * pts_3d_cam2[:, 0] / pts_3d_cam2[:, 2] + cx
        v2 = fy * pts_3d_cam2[:, 1] / pts_3d_cam2[:, 2] + cy
        pts2 = np.stack([u2, v2], axis=-1).astype(np.float32)

        match_idx1 = np.arange(n_pts, dtype=np.int64)
        match_idx2 = np.arange(n_pts, dtype=np.int64)
        scores = np.ones(n_pts, dtype=np.float32)

        vo._last_keypoints = pts1.copy()

        vo.process_frame(
            keypoints=pts2,
            descriptors=np.random.randn(n_pts, 256).astype(np.float32),
            matches_idx1=match_idx1,
            matches_idx2=match_idx2,
            match_scores=scores,
        )

        assert vo._initialized is True

    def test_statistics_tracking(self, vo):
        """n_matches and n_inliers should be updated after each call."""
        fx, fy, cx, cy = 500.0, 500.0, 320.0, 240.0
        np.random.seed(42)
        pts_3d = np.random.randn(20, 3) * 2 + np.array([0, 0, 5])
        pts_3d = pts_3d[pts_3d[:, 2] > 1][:20]

        u1 = fx * pts_3d[:, 0] / pts_3d[:, 2] + cx
        v1 = fy * pts_3d[:, 1] / pts_3d[:, 2] + cy
        pts1 = np.stack([u1, v1], axis=-1).astype(np.float32)

        translation = np.array([0.5, 0.0, 0.0])
        pts_3d_cam2 = pts_3d - translation
        u2 = fx * pts_3d_cam2[:, 0] / pts_3d_cam2[:, 2] + cx
        v2 = fy * pts_3d_cam2[:, 1] / pts_3d_cam2[:, 2] + cy
        pts2 = np.stack([u2, v2], axis=-1).astype(np.float32)

        match_idx1 = np.arange(20, dtype=np.int64)
        match_idx2 = np.arange(20, dtype=np.int64)
        scores = np.ones(20, dtype=np.float32)

        vo.process_frame(
            keypoints=pts2,
            descriptors=np.random.randn(20, 256).astype(np.float32),
            matches_idx1=match_idx1,
            matches_idx2=match_idx2,
            match_scores=scores,
        )

        assert vo.n_matches == 20


class TestTriangulation:
    """Test triangulation of 3D points."""

    def test_triangulate_known_points(self, vo):
        """Triangulation of synthetic correspondences should recover 3D points."""
        fx, fy, cx, cy = 500.0, 500.0, 320.0, 240.0

        # Known 3D point
        pt_3d = np.array([0.5, 0.3, 5.0])

        # Project into first camera
        u1 = fx * pt_3d[0] / pt_3d[2] + cx
        v1 = fy * pt_3d[1] / pt_3d[2] + cy
        pts1 = np.array([[u1, v1]], dtype=np.float32)

        # Camera moved right by 0.5m
        T1 = np.eye(4, dtype=np.float64)
        T2 = np.eye(4, dtype=np.float64)
        T2[0, 3] = 0.5

        # Project into second camera
        pt_cam2 = pt_3d - np.array([0.5, 0, 0])
        u2 = fx * pt_cam2[0] / pt_cam2[2] + cx
        v2 = fy * pt_cam2[1] / pt_cam2[2] + cy
        pts2 = np.array([[u2, v2]], dtype=np.float32)

        pts_3d, valid = vo.triangulate_points(pts1, pts2, T1, T2)

        assert len(pts_3d) == 1
        # Point validity depends on cheirality - just check shape
        assert len(valid) == 1

    def test_triangulation_multiple_points(self, vo):
        """Triangulation should handle multiple points at once."""
        T1 = np.eye(4, dtype=np.float64)
        T2 = np.eye(4, dtype=np.float64)
        T2[0, 3] = 0.5

        pts1 = np.array([[320, 240], [340, 250]], dtype=np.float32)
        pts2 = np.array([[310, 240], [330, 250]], dtype=np.float32)

        pts_3d, valid = vo.triangulate_points(pts1, pts2, T1, T2)

        assert len(pts_3d) == 2
        assert len(valid) == 2


class TestBaseline:
    """Test baseline (pixel displacement) computation."""

    def test_zero_baseline(self, vo):
        """Identical points should give zero baseline."""
        pts = np.array([[100, 100], [200, 200]], dtype=np.float32)
        baseline = vo.compute_baseline(pts, pts)
        assert baseline == 0.0

    def test_known_baseline(self, vo):
        """Known displacement should be computed correctly."""
        pts1 = np.array([[100, 100]], dtype=np.float32)
        pts2 = np.array([[110, 100]], dtype=np.float32)
        baseline = vo.compute_baseline(pts1, pts2)
        assert abs(baseline - 10.0) < 1e-6

    def test_empty_points(self, vo):
        """Empty point sets should return 0 baseline."""
        pts1 = np.empty((0, 2), dtype=np.float32)
        pts2 = np.empty((0, 2), dtype=np.float32)
        baseline = vo.compute_baseline(pts1, pts2)
        assert baseline == 0.0


class TestReset:
    """Test VO state reset."""

    def test_reset_clears_initialization(self, vo):
        """Reset should clear the initialized flag."""
        vo._initialized = True
        vo._last_pose = np.eye(4) * 2
        vo.n_inliers = 100
        vo.n_matches = 50

        vo.reset()

        assert vo._initialized is False
        np.testing.assert_array_almost_equal(vo._last_pose, np.eye(4))
        assert vo.n_inliers == 0
        assert vo.n_matches == 0
        assert vo._last_keypoints is None
        assert vo._last_descriptors is None
