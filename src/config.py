"""Configuration management for the SLAM system."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class CameraConfig:
    """Camera intrinsic parameters."""
    width: int = 640
    height: int = 480
    fx_norm: float = 0.349153
    fy_norm: float = 0.436593
    cx_norm: float = 0.493140
    cy_norm: float = 0.499021
    k: float = 0.933271
    sensor_width: int = 1280
    sensor_height: int = 1024

    @property
    def fx(self) -> float:
        """Focal length x in pixels at processing resolution."""
        return self.fx_norm * self.width

    @property
    def fy(self) -> float:
        """Focal length y in pixels at processing resolution."""
        return self.fy_norm * self.height

    @property
    def cx(self) -> float:
        """Principal point x in pixels at processing resolution."""
        return self.cx_norm * self.width

    @property
    def cy(self) -> float:
        """Principal point y in pixels at processing resolution."""
        return self.cy_norm * self.height


@dataclass
class SourceConfig:
    """Video source settings."""
    type: str = "dataset"  # "dataset", "video", "camera"
    dataset_path: str = ""
    video_path: str = ""
    camera_index: int = 0


@dataclass
class FeaturesConfig:
    """Feature extraction settings."""
    method: str = "lightglue"
    max_keypoints: int = 2048
    match_threshold: float = 0.2
    use_gpu: bool = True
    device: str = "auto"  # "auto", "cuda", "mps", "cpu"


@dataclass
class VOConfig:
    """Visual odometry settings."""
    min_inliers: int = 30
    ransac_iterations: int = 100
    ransac_threshold: float = 2.0
    min_baseline: float = 10.0
    mode: str = "hybrid"  # "essential", "pnp", "hybrid"


@dataclass
class MappingConfig:
    """Mapping settings."""
    type: str = "semi_dense"  # "sparse", "semi_dense", "dense"
    max_points: int = 50000
    min_triangulation_angle: float = 2.0  # degrees
    max_reprojection_error: float = 3.0  # pixels
    ba_frequency: int = 10
    local_ba: bool = True
    local_ba_window: int = 20


@dataclass
class LoopClosureConfig:
    """Loop closure settings."""
    enabled: bool = True
    method: str = "netvlad"  # "netvlad", "dictionary", "appearance"
    min_temporal_gap: int = 50
    threshold: float = 0.7
    pose_graph_optimization: bool = True


@dataclass
class LoggingConfig:
    """Logging settings."""
    level: str = "INFO"
    log_dir: str = "logs"
    save_slam_logs: bool = True
    save_trajectory: bool = True
    format: str = "[{time:YYYY-MM-DD HH:mm:ss}] [{level}] {message}"


@dataclass
class EvaluationConfig:
    """Evaluation settings."""
    run_evaluation: bool = True
    metrics: list[str] = field(default_factory=lambda: ["ate", "rpe", "drift"])
    compare_baselines: bool = True
    baseline_dir: str = "Monocular Visual Odometry Dataset"


@dataclass
class GUIConfig:
    """GUI settings."""
    enabled: bool = True
    update_rate: int = 10
    show_trajectory: bool = True
    show_map_points: bool = True
    show_camera_model: bool = True
    point_size: float = 2.0
    color_by_depth: bool = False
    show_fps: bool = True


@dataclass
class PerformanceConfig:
    """Performance settings."""
    target_fps: int = 30
    async_feature_extraction: bool = True
    num_workers: int = 4
    frame_skip: int = 1
    profile: bool = False


@dataclass
class SLAMConfig:
    """Main configuration container."""
    camera: CameraConfig = field(default_factory=CameraConfig)
    source: SourceConfig = field(default_factory=SourceConfig)
    features: FeaturesConfig = field(default_factory=FeaturesConfig)
    vo: VOConfig = field(default_factory=VOConfig)
    mapping: MappingConfig = field(default_factory=MappingConfig)
    loop_closure: LoopClosureConfig = field(default_factory=LoopClosureConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    gui: GUIConfig = field(default_factory=GUIConfig)
    performance: PerformanceConfig = field(default_factory=PerformanceConfig)
    output_dir: str = "output"

    @classmethod
    def from_yaml(cls, path: str | Path) -> SLAMConfig:
        """Load configuration from YAML file."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")

        with open(path, "r", encoding="utf-8") as f:
            data: dict[str, Any] = yaml.safe_load(f) or {}

        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SLAMConfig:
        """Create configuration from dictionary."""
        if not isinstance(data, dict):
            data = {}

        def _build_subconfig(config_cls: type, section_data: Any) -> Any:
            """Build a subconfig from dict data, merging with defaults."""
            if not isinstance(section_data, dict):
                return config_cls()
            valid_fields = {f.name for f in fields(config_cls)}
            merged: dict[str, Any] = {
                f.name: f.default_factory() if callable(f.default_factory) else f.default
                for f in fields(config_cls)
            }
            merged.update({k: v for k, v in section_data.items() if k in valid_fields})
            return config_cls(**merged)

        return cls(
            camera=_build_subconfig(CameraConfig, data.get("camera")),
            source=_build_subconfig(SourceConfig, data.get("source")),
            features=_build_subconfig(FeaturesConfig, data.get("features")),
            vo=_build_subconfig(VOConfig, data.get("vo")),
            mapping=_build_subconfig(MappingConfig, data.get("mapping")),
            loop_closure=_build_subconfig(LoopClosureConfig, data.get("loop_closure")),
            logging=_build_subconfig(LoggingConfig, data.get("logging")),
            evaluation=_build_subconfig(EvaluationConfig, data.get("evaluation")),
            gui=_build_subconfig(GUIConfig, data.get("gui")),
            performance=_build_subconfig(PerformanceConfig, data.get("performance")),
            output_dir=data.get("output_dir", "output"),
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert configuration to dictionary."""
        return {
            "camera": {f.name: getattr(self.camera, f.name) for f in fields(self.camera)},
            "source": {f.name: getattr(self.source, f.name) for f in fields(self.source)},
            "features": {f.name: getattr(self.features, f.name) for f in fields(self.features)},
            "vo": {f.name: getattr(self.vo, f.name) for f in fields(self.vo)},
            "mapping": {f.name: getattr(self.mapping, f.name) for f in fields(self.mapping)},
            "loop_closure": {f.name: getattr(self.loop_closure, f.name) for f in fields(self.loop_closure)},
            "logging": {f.name: getattr(self.logging, f.name) for f in fields(self.logging)},
            "evaluation": {f.name: getattr(self.evaluation, f.name) for f in fields(self.evaluation)},
            "gui": {f.name: getattr(self.gui, f.name) for f in fields(self.gui)},
            "performance": {f.name: getattr(self.performance, f.name) for f in fields(self.performance)},
            "output_dir": self.output_dir,
        }

    def save(self, path: str | Path) -> None:
        """Save configuration to YAML file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, allow_unicode=True)
