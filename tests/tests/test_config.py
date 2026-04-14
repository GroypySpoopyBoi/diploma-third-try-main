"""Tests for configuration management.

Covers:
- Default values for all config dataclasses
- Intrinsic scaling (normalized -> pixel coordinates)
- YAML save/load roundtrip
- Dictionary-based construction with partial overrides
- Error handling for missing files and invalid input
- to_dict() serialization completeness
- Subsection config independence
"""

import tempfile
from pathlib import Path

import yaml
import pytest

from src.config import (
    SLAMConfig,
    CameraConfig,
    SourceConfig,
    FeaturesConfig,
    VOConfig,
    MappingConfig,
    LoopClosureConfig,
    LoggingConfig,
    EvaluationConfig,
    GUIConfig,
    PerformanceConfig,
)


class TestCameraConfig:
    """Test camera configuration."""

    def test_default_values(self):
        """Test default camera parameters match TUM dataset."""
        cam = CameraConfig()

        assert abs(cam.fx_norm - 0.349153) < 1e-6
        assert abs(cam.fy_norm - 0.436593) < 1e-6
        assert abs(cam.cx_norm - 0.493140) < 1e-6
        assert abs(cam.cy_norm - 0.499021) < 1e-6
        assert abs(cam.k - 0.933271) < 1e-6
        assert cam.sensor_width == 1280
        assert cam.sensor_height == 1024

    def test_scaled_intrinsics(self):
        """Test that intrinsics scale correctly with resolution."""
        cam = CameraConfig(width=640, height=480)

        expected_fx = 0.349153 * 640
        expected_fy = 0.436593 * 480
        expected_cx = 0.493140 * 640
        expected_cy = 0.499021 * 480

        assert abs(cam.fx - expected_fx) < 1e-6
        assert abs(cam.fy - expected_fy) < 1e-6
        assert abs(cam.cx - expected_cx) < 1e-6
        assert abs(cam.cy - expected_cy) < 1e-6

    def test_scaled_intrinsics_different_resolution(self):
        """Test intrinsic scaling at a non-default resolution."""
        cam = CameraConfig(width=1280, height=960)

        assert abs(cam.fx - 0.349153 * 1280) < 1e-6
        assert abs(cam.fy - 0.436593 * 960) < 1e-6

    def test_intrinsics_are_readonly_properties(self):
        """Test that fx, fy, cx, cy are computed properties, not stored."""
        cam = CameraConfig()
        # Setting fx directly should not work (it's a property)
        with pytest.raises(AttributeError):
            cam.fx = 100.0


class TestSLAMConfig:
    """Test main configuration."""

    def test_default_config(self):
        """Test that default config has reasonable values."""
        config = SLAMConfig()

        assert config.camera.width == 640
        assert config.camera.height == 480
        assert config.features.max_keypoints == 2048
        assert config.vo.min_inliers == 30
        assert config.mapping.max_points == 50000
        assert config.loop_closure.enabled is True
        assert config.gui.enabled is True
        assert config.performance.frame_skip == 1
        assert config.output_dir == "output"

    def test_yaml_roundtrip(self):
        """Test saving and loading config from YAML preserves all values."""
        config = SLAMConfig()
        config.features.max_keypoints = 4096
        config.vo.min_inliers = 50
        config.mapping.ba_frequency = 5
        config.performance.frame_skip = 3

        with tempfile.NamedTemporaryFile(suffix=".yaml", delete=False) as f:
            config.save(f.name)
            loaded = SLAMConfig.from_yaml(f.name)

        assert loaded.features.max_keypoints == 4096
        assert loaded.vo.min_inliers == 50
        assert loaded.mapping.ba_frequency == 5
        assert loaded.performance.frame_skip == 3
        assert loaded.camera.width == 640

    def test_from_dict(self):
        """Test creating config from dictionary with partial data."""
        data = {
            "camera": {"width": 320, "height": 240},
            "features": {"max_keypoints": 512},
        }

        config = SLAMConfig.from_dict(data)

        assert config.camera.width == 320
        assert config.camera.height == 240
        assert config.features.max_keypoints == 512
        # Unspecified values should use defaults
        assert config.vo.min_inliers == 30
        assert config.camera.fx_norm == 0.349153

    def test_from_dict_empty_data(self):
        """Test that from_dict with empty dict returns defaults."""
        config = SLAMConfig.from_dict({})

        assert config.camera.width == 640
        assert config.features.max_keypoints == 2048
        assert config.vo.min_inliers == 30

    def test_from_dict_none_data(self):
        """Test that from_dict with None returns defaults."""
        config = SLAMConfig.from_dict(None)

        assert config.camera.width == 640
        assert config.features.max_keypoints == 2048

    def test_missing_file_raises_exception(self):
        """Test that loading non-existent file raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            SLAMConfig.from_yaml("/nonexistent/path/config.yaml")

    def test_to_dict_contains_all_sections(self):
        """Test that to_dict() serializes every config section."""
        config = SLAMConfig()
        d = config.to_dict()

        expected_keys = {
            "camera", "source", "features", "vo", "mapping",
            "loop_closure", "logging", "evaluation", "gui",
            "performance", "output_dir",
        }
        assert set(d.keys()) == expected_keys

    def test_to_dict_values_match_attributes(self):
        """Test that to_dict() values match the actual config attributes."""
        config = SLAMConfig()
        config.camera.width = 800
        config.vo.ransac_threshold = 5.0

        d = config.to_dict()

        assert d["camera"]["width"] == 800
        assert d["vo"]["ransac_threshold"] == 5.0

    def test_load_project_config_yaml(self):
        """Test loading the project's config.yaml from disk."""
        project_root = Path(__file__).parent.parent
        config_path = project_root / "config.yaml"

        if config_path.exists():
            config = SLAMConfig.from_yaml(config_path)
            # Spot-check a few values from the actual file
            assert config.camera.width == 640
            assert config.features.method == "orb"  # ORB is the default (fast, reliable)
            assert config.vo.mode == "hybrid"
            assert config.mapping.ba_frequency == 0
        else:
            pytest.skip("config.yaml not found")

    def test_subsection_configs_are_independent(self):
        """Test that modifying one subsection doesn't affect others."""
        config1 = SLAMConfig()
        config2 = SLAMConfig()

        config1.features.max_keypoints = 100
        config1.vo.min_inliers = 99

        assert config2.features.max_keypoints == 2048
        assert config2.vo.min_inliers == 30


class TestSourceConfig:
    """Test source configuration."""

    def test_defaults(self):
        """Test default source settings."""
        src = SourceConfig()
        assert src.type == "dataset"
        assert src.dataset_path == ""
        assert src.video_path == ""
        assert src.camera_index == 0

    def test_camera_source(self):
        """Test camera source configuration."""
        src = SourceConfig(type="camera", camera_index=1)
        assert src.type == "camera"
        assert src.camera_index == 1


class TestFeaturesConfig:
    """Test feature extraction configuration."""

    def test_defaults(self):
        """Test default feature settings."""
        feat = FeaturesConfig()
        assert feat.method == "lightglue"
        assert feat.max_keypoints == 2048
        assert feat.match_threshold == 0.2
        assert feat.use_gpu is True
        assert feat.device == "auto"

    def test_alternative_method(self):
        """Test switching to a different feature method."""
        feat = FeaturesConfig(method="aliked", max_keypoints=512)
        assert feat.method == "aliked"
        assert feat.max_keypoints == 512


class TestVOConfig:
    """Test visual odometry configuration."""

    def test_defaults(self):
        """Test default VO settings."""
        vo = VOConfig()
        assert vo.min_inliers == 30
        assert vo.ransac_iterations == 100
        assert vo.ransac_threshold == 2.0
        assert vo.min_baseline == 10.0
        assert vo.mode == "hybrid"

    def test_valid_modes(self):
        """Test all valid VO modes."""
        for mode in ("essential", "pnp", "hybrid"):
            vo = VOConfig(mode=mode)
            assert vo.mode == mode


class TestMappingConfig:
    """Test mapping configuration."""

    def test_defaults(self):
        """Test default mapping settings."""
        m = MappingConfig()
        assert m.type == "semi_dense"
        assert m.max_points == 50000
        assert m.ba_frequency == 10
        assert m.local_ba is True
        assert m.local_ba_window == 20

    def test_ba_disabled(self):
        """Test mapping with bundle adjustment disabled."""
        m = MappingConfig(ba_frequency=0)
        assert m.ba_frequency == 0


class TestLoopClosureConfig:
    """Test loop closure configuration."""

    def test_defaults(self):
        """Test default loop closure settings."""
        lc = LoopClosureConfig()
        assert lc.enabled is True
        assert lc.method == "netvlad"
        assert lc.min_temporal_gap == 50
        assert lc.threshold == 0.7
        assert lc.pose_graph_optimization is True

    def test_disabled(self):
        """Test loop closure disabled."""
        lc = LoopClosureConfig(enabled=False)
        assert lc.enabled is False


class TestLoggingConfig:
    """Test logging configuration."""

    def test_defaults(self):
        """Test default logging settings."""
        log = LoggingConfig()
        assert log.level == "INFO"
        assert log.log_dir == "logs"
        assert log.save_slam_logs is True
        assert log.save_trajectory is True


class TestEvaluationConfig:
    """Test evaluation configuration."""

    def test_defaults(self):
        """Test default evaluation settings."""
        ev = EvaluationConfig()
        assert ev.run_evaluation is True
        assert "ate" in ev.metrics
        assert "rpe" in ev.metrics
        assert "drift" in ev.metrics
        assert ev.compare_baselines is True


class TestGUIConfig:
    """Test GUI configuration."""

    def test_defaults(self):
        """Test default GUI settings."""
        gui = GUIConfig()
        assert gui.enabled is True
        assert gui.update_rate == 10
        assert gui.show_trajectory is True
        assert gui.point_size == 2.0


class TestPerformanceConfig:
    """Test performance configuration."""

    def test_defaults(self):
        """Test default performance settings."""
        perf = PerformanceConfig()
        assert perf.target_fps == 30
        assert perf.async_feature_extraction is True
        assert perf.num_workers == 4
        assert perf.frame_skip == 1
        assert perf.profile is False
