"""Tests for the mapping module (MapManager, MapPoint, Keyframe, OccupancyGrid)."""

import numpy as np
import pytest

from src.core.mapping import MapManager, MapPoint, Keyframe, OccupancyGrid


class TestMapPoint:
    def test_default_construction(self):
        pt = MapPoint(position=np.array([1, 2, 3], dtype=np.float64))
        np.testing.assert_array_equal(pt.position, [1, 2, 3])
        assert pt.n_observations == 0
        assert pt.is_outlier is False

    def test_full_construction(self):
        pt = MapPoint(
            position=np.array([0, 0, 5], dtype=np.float64),
            n_observations=2,
        )
        assert pt.n_observations == 2


class TestKeyframe:
    def test_construction(self):
        kp = np.array([[100, 100]], dtype=np.float32)
        kf = Keyframe(frame_id=0, pose=np.eye(4, dtype=np.float64), keypoints=kp)
        assert kf.frame_id == 0
        assert kf.pose.shape == (4, 4)
        assert kf.is_selected is True

    def test_with_descriptors(self):
        desc = np.random.randn(10, 256).astype(np.float32)
        kf = Keyframe(
            frame_id=1, pose=np.eye(4, dtype=np.float64),
            keypoints=np.random.randn(10, 2).astype(np.float32),
            descriptors=desc, timestamp=1.5,
        )
        assert kf.descriptors is not None


class TestMapManagerBasic:
    def test_empty_map(self):
        mgr = MapManager()
        assert mgr.n_points == 0
        assert mgr.n_keyframes == 0

    def test_add_keyframe(self):
        mgr = MapManager()
        kp = np.array([[100, 100]], dtype=np.float32)
        kf_id = mgr.add_keyframe(frame_id=0, pose=np.eye(4, dtype=np.float64), keypoints=kp)
        assert kf_id == 0
        assert mgr.n_keyframes == 1

    def test_add_multiple_keyframes(self):
        mgr = MapManager()
        pose = np.eye(4, dtype=np.float64)
        kp = np.array([[100, 100]], dtype=np.float32)
        ids = []
        for i in range(5):
            pose[0, 3] = float(i)
            ids.append(mgr.add_keyframe(frame_id=i, pose=pose.copy(), keypoints=kp))
        assert ids == [0, 1, 2, 3, 4]

    def test_sliding_window_eviction(self):
        mgr = MapManager(sliding_window_size=3)
        pose = np.eye(4, dtype=np.float64)
        kp = np.array([[100, 100]], dtype=np.float32)
        for i in range(6):
            pose[0, 3] = float(i)
            mgr.add_keyframe(frame_id=i, pose=pose.copy(), keypoints=kp)
        assert mgr.n_keyframes == 3

    def test_add_map_points(self):
        mgr = MapManager()
        positions = np.array([[0, 0, 5], [1, 1, 5]], dtype=np.float64)
        pids = mgr.add_map_points(positions, [0, 0], [0, 1])
        assert len(pids) == 2
        assert mgr.n_points == 2

    def test_points_array(self):
        mgr = MapManager()
        positions = np.array([[0, 0, 5], [1, 1, 5]], dtype=np.float64)
        mgr.add_map_points(positions, [0, 0], [0, 1])
        assert mgr.points_array.shape == (2, 3)

    def test_points_array_empty(self):
        assert MapManager().points_array.shape == (0, 3)

    def test_points_array_excludes_outliers(self):
        mgr = MapManager()
        positions = np.array([[0, 0, 5], [1, 1, 5], [2, 2, 5]], dtype=np.float64)
        mgr.add_map_points(positions, [0, 0, 0], [0, 1, 2])
        mgr._points[1].is_outlier = True
        assert mgr.points_array.shape == (2, 3)


class TestCorrespondences:
    def test_no_correspondences(self):
        mgr = MapManager()
        kp = np.array([[100, 100]], dtype=np.float32)
        desc = np.random.randn(1, 256).astype(np.float32)
        pts_3d, pts_2d, _ = mgr.find_3d_2d_correspondences(
            kp, desc, reference_kf_id=0,
            match_indices_ref=np.array([0], dtype=np.int64),
            match_indices_curr=np.array([0], dtype=np.int64),
        )
        assert len(pts_3d) == 0

    def test_found(self):
        mgr = MapManager()
        mgr.add_map_points(np.array([[0, 0, 5]], dtype=np.float64), [0], [0])
        kp = np.array([[100, 100], [150, 150]], dtype=np.float32)
        desc = np.random.randn(2, 256).astype(np.float32)
        pts_3d, pts_2d, _ = mgr.find_3d_2d_correspondences(
            kp, desc, reference_kf_id=0,
            match_indices_ref=np.array([0], dtype=np.int64),
            match_indices_curr=np.array([1], dtype=np.int64),
        )
        assert len(pts_3d) == 1
        np.testing.assert_array_almost_equal(pts_3d[0], [0, 0, 5])
        np.testing.assert_array_almost_equal(pts_2d[0], [150, 150])

    def test_outlier_excluded(self):
        mgr = MapManager()
        mgr.add_map_points(np.array([[0, 0, 5]], dtype=np.float64), [0], [0])
        mgr._points[0].is_outlier = True
        kp = np.array([[100, 100]], dtype=np.float32)
        desc = np.random.randn(1, 256).astype(np.float32)
        pts_3d, _, _ = mgr.find_3d_2d_correspondences(
            kp, desc, reference_kf_id=0,
            match_indices_ref=np.array([0], dtype=np.int64),
            match_indices_curr=np.array([0], dtype=np.int64),
        )
        assert len(pts_3d) == 0


class TestKeyframeSelection:
    def test_no_keyframes_always_select(self):
        """First frame (no keyframes yet) should always be selected."""
        mgr = MapManager()
        pose = np.eye(4, dtype=np.float64)
        kp = np.array([[100, 100]], dtype=np.float32)
        assert mgr.should_select_keyframe(pose, kp, frames_since_last_keyframe=0) is True

    def test_forced_keyframe(self):
        mgr = MapManager()
        mgr.add_keyframe(frame_id=0, pose=np.eye(4, dtype=np.float64),
                         keypoints=np.array([[100, 100]], dtype=np.float32))
        result = mgr.should_select_keyframe(
            np.eye(4, dtype=np.float64), np.array([[100, 100]], dtype=np.float32),
            max_frames_since_last=15, frames_since_last_keyframe=15,
        )
        assert result is True

    def test_translation_threshold(self):
        mgr = MapManager()
        mgr.add_keyframe(frame_id=0, pose=np.eye(4, dtype=np.float64),
                         keypoints=np.array([[100, 100]], dtype=np.float32))
        mgr._last_keyframe_pose = np.eye(4, dtype=np.float64)
        pose = np.eye(4, dtype=np.float64)
        pose[0, 3] = 0.5
        # Must have frames_since_last >= 5 to bypass minimum gap
        result = mgr.should_select_keyframe(
            pose, np.array([[100, 100]], dtype=np.float32),
            min_keyframe_distance=0.1, frames_since_last_keyframe=5,
        )
        assert result is True

    def test_no_keyframe_when_stationary(self):
        mgr = MapManager()
        mgr.add_keyframe(frame_id=0, pose=np.eye(4, dtype=np.float64),
                         keypoints=np.array([[100, 100]], dtype=np.float32))
        mgr._last_keyframe_pose = np.eye(4, dtype=np.float64)
        pose = np.eye(4, dtype=np.float64)
        pose[0, 3] = 0.01
        result = mgr.should_select_keyframe(
            pose, np.array([[100, 100]], dtype=np.float32),
            min_keyframe_distance=0.1, frames_since_last_keyframe=5,
        )
        assert result is False

    def test_minimum_gap_enforced(self):
        mgr = MapManager()
        mgr.add_keyframe(frame_id=0, pose=np.eye(4, dtype=np.float64),
                         keypoints=np.array([[100, 100]], dtype=np.float32))
        mgr._last_keyframe_pose = np.eye(4, dtype=np.float64)
        pose = np.eye(4, dtype=np.float64)
        pose[0, 3] = 10.0
        result = mgr.should_select_keyframe(
            pose, np.array([[100, 100]], dtype=np.float32),
            min_keyframe_distance=0.1, frames_since_last_keyframe=2,
        )
        assert result is False


class TestPointFiltering:
    def test_filter_within_capacity(self):
        mgr = MapManager(max_points=10)
        mgr.add_map_points(np.array([[0, 0, 5]], dtype=np.float64), [0], [0])
        assert mgr.filter_points() == 0

    def test_filter_over_capacity(self):
        """Points exceeding capacity should be marked as outliers."""
        mgr = MapManager(max_points=5)  # Start with room for 5
        positions = np.array([[0, 0, i] for i in range(5)], dtype=np.float64)
        mgr.add_map_points(positions, [0]*5, list(range(5)))
        assert mgr.n_points == 5

        # Now lower the effective capacity and trigger filtering
        n_removed = mgr.filter_points(max_points=2)
        assert n_removed == 3  # 3 marked as outliers
        assert mgr.n_points == 2  # Only 2 non-outliers left


class TestCapacityManagement:
    def test_max_points_enforcement(self):
        mgr = MapManager(max_points=3)
        positions = np.array([[0, 0, i] for i in range(4)], dtype=np.float64)
        mgr.add_map_points(positions, [0]*4, list(range(4)))
        assert mgr.n_points_removed > 0

    def test_clear_map(self):
        mgr = MapManager()
        mgr.add_map_points(np.array([[0, 0, 5]], dtype=np.float64), [0], [0])
        mgr.add_keyframe(frame_id=0, pose=np.eye(4, dtype=np.float64),
                         keypoints=np.array([[100, 100]], dtype=np.float32))
        mgr.clear()
        assert mgr.n_points == 0
        assert mgr.n_keyframes == 0


class TestOccupancyGrid:
    def test_add_and_query(self):
        grid = OccupancyGrid(cell_size=1.0)
        pts = np.array([[0.5, 0.5, 0.5], [0.3, 0.3, 0.3], [0.7, 0.7, 0.7]], dtype=np.float64)
        grid.add_points(pts)
        assert grid.n_cells == 1
        assert grid.n_points == 3

    def test_prune(self):
        grid = OccupancyGrid(cell_size=1.0, max_cells=5)
        for i in range(20):
            grid.add_points(np.array([[float(i), 0.5, 0.5]], dtype=np.float64))
        assert grid.n_cells <= 5

    def test_clear(self):
        grid = OccupancyGrid()
        grid.add_points(np.array([[0.5, 0.5, 0.5]], dtype=np.float64))
        grid.clear()
        assert grid.n_cells == 0


class TestUpdateLastKeypoints:
    def test_stores_copy(self):
        mgr = MapManager()
        kp = np.array([[100, 100]], dtype=np.float32)
        mgr.update_last_keypoints(kp)
        kp[0, 0] = 999
        assert mgr._last_keypoints[0, 0] == 100.0
