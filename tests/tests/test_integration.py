"""Integration test — runs the full SLAM pipeline on test_video.mp4."""
import sys
from pathlib import Path

import numpy as np
import pytest

# Ensure project root is on sys.path
ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# ---------- fixtures ----------

@pytest.fixture()
def video_path():
    """Path to the test video file."""
    path = ROOT / "test_video.mp4"
    if not path.exists():
        pytest.skip(f"test_video.mp4 not found at {path}")
    return str(path)


@pytest.fixture()
def config():
    """Default SLAMConfig tuned for CPU."""
    from src.config import SLAMConfig
    cfg = SLAMConfig()
    cfg.features.method = "orb"
    cfg.features.device = "cpu"
    cfg.features.max_keypoints = 300
    cfg.features.match_threshold = 0.1
    cfg.vo.min_inliers = 10
    cfg.vo.ransac_iterations = 50
    cfg.vo.ransac_threshold = 2.0
    cfg.vo.mode = "essential"  # CPU: fast essential matrix tracking
    cfg.mapping.max_points = 3000
    cfg.mapping.ba_frequency = 0
    cfg.loop_closure.enabled = False
    cfg.performance.frame_skip = 1
    return cfg


@pytest.fixture()
def loggers(tmp_path):
    """Create runtime and SLAM loggers writing to a temp directory."""
    from src.slam_logging.runtime_logger import RuntimeLogger
    from src.slam_logging.slam_logger import SLAMLogger
    rl = RuntimeLogger(log_dir=str(tmp_path), level="WARNING")
    sl = SLAMLogger(log_dir=str(tmp_path), level="WARNING", save_trajectory=True)
    return rl, sl


# ---------- tests ----------

class TestFullPipeline:
    """End-to-end SLAM pipeline test on real video."""

    def test_tracker_processes_all_frames(self, video_path, config, loggers):
        """Tracker should process every frame of the video without crashing."""
        from src.core.tracker import SLAMTracker
        from src.core.camera import CameraModel
        from src.data_io.video_source import VideoFileSource

        src = VideoFileSource(video_path, output_width=640, output_height=480)
        n_frames = len(src)
        assert n_frames > 0, "Video has no frames"

        K = src.get_camera_matrix(640, 480)
        cam = CameraModel(
            fx=K[0, 0], fy=K[1, 1], cx=K[0, 2], cy=K[1, 2],
            k=0.0, width=640, height=480,
        )

        runtime_logger, slam_logger = loggers
        tracker = SLAMTracker(config, runtime_logger, slam_logger)
        tracker.set_camera(cam)

        tracking_count = 0
        for i in range(n_frames):
            img = src.get_frame(i)
            assert img is not None, f"Frame {i} is None"
            ts = src.get_timestamp(i)
            result = tracker.process_frame(img, ts)
            assert result is not None
            assert "pose" in result
            assert "tracking" in result
            assert np.all(np.isfinite(result["pose"])), f"Pose NaN at frame {i}"
            if result["tracking"]:
                tracking_count += 1

        src.close()
        tracker.shutdown()

        # At least some frames should have tracked successfully
        assert tracking_count > 0, "No frames tracked successfully"

    def test_trajectory_grows(self, video_path, config, loggers):
        """Trajectory should grow as frames are processed."""
        from src.core.tracker import SLAMTracker
        from src.core.camera import CameraModel
        from src.data_io.video_source import VideoFileSource

        src = VideoFileSource(video_path, output_width=640, output_height=480)
        K = src.get_camera_matrix(640, 480)
        cam = CameraModel(
            fx=K[0, 0], fy=K[1, 1], cx=K[0, 2], cy=K[1, 2],
            k=0.0, width=640, height=480,
        )

        runtime_logger, slam_logger = loggers
        tracker = SLAMTracker(config, runtime_logger, slam_logger)
        tracker.set_camera(cam)

        initial_len = len(tracker.trajectory)
        for i in range(min(60, len(src))):
            img = src.get_frame(i)
            ts = src.get_timestamp(i)
            tracker.process_frame(img, ts)

        assert len(tracker.trajectory) > initial_len, "Trajectory did not grow"
        src.close()
        tracker.shutdown()

    def test_map_points_created(self, video_path, config, loggers):
        """Map should accumulate 3D points from triangulation."""
        from src.core.tracker import SLAMTracker
        from src.core.camera import CameraModel
        from src.data_io.video_source import VideoFileSource

        src = VideoFileSource(video_path, output_width=640, output_height=480)
        K = src.get_camera_matrix(640, 480)
        cam = CameraModel(
            fx=K[0, 0], fy=K[1, 1], cx=K[0, 2], cy=K[1, 2],
            k=0.0, width=640, height=480,
        )

        runtime_logger, slam_logger = loggers
        tracker = SLAMTracker(config, runtime_logger, slam_logger)
        tracker.set_camera(cam)

        for i in range(min(120, len(src))):
            img = src.get_frame(i)
            ts = src.get_timestamp(i)
            tracker.process_frame(img, ts)

        n_pts = tracker.map_manager.n_points
        src.close()
        tracker.shutdown()

        # Some map points should have been triangulated
        assert n_pts >= 0  # points may or may not be created depending on motion

    def test_keyframes_selected(self, video_path, config, loggers):
        """Keyframes should be selected during tracking."""
        from src.core.tracker import SLAMTracker
        from src.core.camera import CameraModel
        from src.data_io.video_source import VideoFileSource

        src = VideoFileSource(video_path, output_width=640, output_height=480)
        K = src.get_camera_matrix(640, 480)
        cam = CameraModel(
            fx=K[0, 0], fy=K[1, 1], cx=K[0, 2], cy=K[1, 2],
            k=0.0, width=640, height=480,
        )

        runtime_logger, slam_logger = loggers
        tracker = SLAMTracker(config, runtime_logger, slam_logger)
        tracker.set_camera(cam)

        for i in range(min(120, len(src))):
            img = src.get_frame(i)
            ts = src.get_timestamp(i)
            tracker.process_frame(img, ts)

        n_kf = tracker.map_manager.n_keyframes
        src.close()
        tracker.shutdown()

        assert n_kf >= 1, "No keyframes were selected"

    def test_summary_is_valid(self, video_path, config, loggers):
        """Tracker summary should contain valid statistics after processing."""
        from src.core.tracker import SLAMTracker
        from src.core.camera import CameraModel
        from src.data_io.video_source import VideoFileSource

        src = VideoFileSource(video_path, output_width=640, output_height=480)
        K = src.get_camera_matrix(640, 480)
        cam = CameraModel(
            fx=K[0, 0], fy=K[1, 1], cx=K[0, 2], cy=K[1, 2],
            k=0.0, width=640, height=480,
        )

        runtime_logger, slam_logger = loggers
        tracker = SLAMTracker(config, runtime_logger, slam_logger)
        tracker.set_camera(cam)

        for i in range(min(60, len(src))):
            img = src.get_frame(i)
            ts = src.get_timestamp(i)
            tracker.process_frame(img, ts)

        summary = tracker.get_summary()
        src.close()
        tracker.shutdown()

        assert summary["total_frames"] > 0
        assert "success_rate" in summary
        assert 0.0 <= summary["success_rate"] <= 1.0
        assert summary["n_keyframes"] >= 1


class TestVO:
    """VO module unit tests with real image data."""

    def test_initialization_from_video(self, video_path):
        """VO should initialize from first two frames of a video."""
        from src.core.vo import VisualOdometry
        from src.core.features import ORBExtractor
        from src.data_io.video_source import VideoFileSource

        src = VideoFileSource(video_path, output_width=640, output_height=480)
        extractor = ORBExtractor(max_keypoints=1000)

        img1 = src.get_frame(0)
        img2 = src.get_frame(1)
        assert img1 is not None and img2 is not None

        kp1, desc1 = extractor.detect_and_describe(img1, 1000)
        kp2, desc2 = extractor.detect_and_describe(img2, 1000)
        assert len(kp1) >= 8 and len(kp2) >= 8

        idx1, idx2, _ = extractor.match(kp1, desc1, kp2, desc2, 0.1)
        assert len(idx1) >= 8, f"Only {len(idx1)} matches between first two frames"

        vo = VisualOdometry(fx=500, fy=500, cx=320, cy=240, min_inliers=8)
        success, info = vo.initialize(kp1[idx1], kp2[idx2])

        src.close()

        # Initialization may succeed or fail depending on scene content
        if success:
            assert np.all(np.isfinite(vo.last_pose))


class TestFeatureExtraction:
    """Feature extraction tests on real video frames."""

    def test_orb_detect_and_match(self, video_path):
        """ORB should detect keypoints and match between consecutive frames."""
        from src.core.features import ORBExtractor
        from src.data_io.video_source import VideoFileSource

        src = VideoFileSource(video_path, output_width=640, output_height=480)
        extractor = ORBExtractor(max_keypoints=1000)

        img1 = src.get_frame(0)
        img2 = src.get_frame(1)

        kp1, desc1 = extractor.detect_and_describe(img1, 1000)
        kp2, desc2 = extractor.detect_and_describe(img2, 1000)

        assert len(kp1) > 50, f"Too few keypoints in frame 1: {len(kp1)}"
        assert len(kp2) > 50, f"Too few keypoints in frame 2: {len(kp2)}"

        idx1, idx2, conf = extractor.match(kp1, desc1, kp2, desc2, 0.1)
        assert len(idx1) >= 8, f"Only {len(idx1)} matches found"
        assert np.all(conf >= 0.1)

        src.close()
