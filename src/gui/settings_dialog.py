"""Settings dialog for SLAM application."""

from __future__ import annotations

from PyQt6 import QtWidgets
from PyQt6.QtCore import Qt

from src.config import SLAMConfig


class SettingsDialog(QtWidgets.QDialog):
    """Settings dialog for configuring SLAM parameters."""

    def __init__(
        self,
        config: SLAMConfig,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.config = config
        self.setWindowTitle("SLAM Settings")
        self.setMinimumSize(500, 600)
        self._setup_ui()

    def _setup_ui(self) -> None:
        """Build the settings dialog UI."""
        layout = QtWidgets.QVBoxLayout(self)

        # Tabs
        tabs = QtWidgets.QTabWidget()

        # --- Camera tab ---
        camera_tab = QtWidgets.QWidget()
        camera_layout = QtWidgets.QFormLayout(camera_tab)

        self._cam_width = QtWidgets.QSpinBox()
        self._cam_width.setRange(160, 1920)
        self._cam_width.setValue(self.config.camera.width)
        camera_layout.addRow("Processing Width:", self._cam_width)

        self._cam_height = QtWidgets.QSpinBox()
        self._cam_height.setRange(120, 1080)
        self._cam_height.setValue(self.config.camera.height)
        camera_layout.addRow("Processing Height:", self._cam_height)

        self._cam_fx = QtWidgets.QDoubleSpinBox()
        self._cam_fx.setRange(0.01, 2.0)
        self._cam_fx.setDecimals(6)
        self._cam_fx.setValue(self.config.camera.fx_norm)
        camera_layout.addRow("FX (normalized):", self._cam_fx)

        self._cam_fy = QtWidgets.QDoubleSpinBox()
        self._cam_fy.setRange(0.01, 2.0)
        self._cam_fy.setDecimals(6)
        self._cam_fy.setValue(self.config.camera.fy_norm)
        camera_layout.addRow("FY (normalized):", self._cam_fy)

        self._cam_k = QtWidgets.QDoubleSpinBox()
        self._cam_k.setRange(0, 2.0)
        self._cam_k.setDecimals(6)
        self._cam_k.setValue(self.config.camera.k)
        camera_layout.addRow("Distortion K:", self._cam_k)

        tabs.addTab(camera_tab, "Camera")

        # --- Features tab ---
        features_tab = QtWidgets.QWidget()
        features_layout = QtWidgets.QFormLayout(features_tab)

        self._feat_method = QtWidgets.QComboBox()
        self._feat_method.addItems(["lightglue", "orb"])
        idx = self._feat_method.findText(self.config.features.method)
        if idx >= 0:
            self._feat_method.setCurrentIndex(idx)
        features_layout.addRow("Feature Method:", self._feat_method)

        self._feat_max_kp = QtWidgets.QSpinBox()
        self._feat_max_kp.setRange(100, 10000)
        self._feat_max_kp.setSingleStep(100)
        self._feat_max_kp.setValue(self.config.features.max_keypoints)
        features_layout.addRow("Max Keypoints:", self._feat_max_kp)

        self._feat_threshold = QtWidgets.QDoubleSpinBox()
        self._feat_threshold.setRange(0.0, 1.0)
        self._feat_threshold.setSingleStep(0.05)
        self._feat_threshold.setValue(self.config.features.match_threshold)
        features_layout.addRow("Match Threshold:", self._feat_threshold)

        self._feat_gpu = QtWidgets.QCheckBox("Use GPU")
        self._feat_gpu.setChecked(self.config.features.use_gpu)
        features_layout.addRow("", self._feat_gpu)

        tabs.addTab(features_tab, "Features")

        # --- VO tab ---
        vo_tab = QtWidgets.QWidget()
        vo_layout = QtWidgets.QFormLayout(vo_tab)

        self._vo_min_inliers = QtWidgets.QSpinBox()
        self._vo_min_inliers.setRange(8, 200)
        self._vo_min_inliers.setValue(self.config.vo.min_inliers)
        vo_layout.addRow("Min Inliers:", self._vo_min_inliers)

        self._vo_ransac_iter = QtWidgets.QSpinBox()
        self._vo_ransac_iter.setRange(10, 1000)
        self._vo_ransac_iter.setValue(self.config.vo.ransac_iterations)
        vo_layout.addRow("RANSAC Iterations:", self._vo_ransac_iter)

        self._vo_ransac_thresh = QtWidgets.QDoubleSpinBox()
        self._vo_ransac_thresh.setRange(0.5, 10.0)
        self._vo_ransac_thresh.setValue(self.config.vo.ransac_threshold)
        vo_layout.addRow("RANSAC Threshold (px):", self._vo_ransac_thresh)

        tabs.addTab(vo_tab, "Visual Odometry")

        # --- Mapping tab ---
        mapping_tab = QtWidgets.QWidget()
        mapping_layout = QtWidgets.QFormLayout(mapping_tab)

        self._map_type = QtWidgets.QComboBox()
        self._map_type.addItems(["sparse", "semi_dense", "dense"])
        idx = self._map_type.findText(self.config.mapping.type)
        if idx >= 0:
            self._map_type.setCurrentIndex(idx)
        mapping_layout.addRow("Map Type:", self._map_type)

        self._map_max_points = QtWidgets.QSpinBox()
        self._map_max_points.setRange(1000, 500000)
        self._map_max_points.setSingleStep(5000)
        self._map_max_points.setValue(self.config.mapping.max_points)
        mapping_layout.addRow("Max Points:", self._map_max_points)

        self._map_ba_freq = QtWidgets.QSpinBox()
        self._map_ba_freq.setRange(0, 100)
        self._map_ba_freq.setValue(self.config.mapping.ba_frequency)
        mapping_layout.addRow("BA Frequency:", self._map_ba_freq)

        tabs.addTab(mapping_tab, "Mapping")

        # --- Loop Closure tab ---
        lc_tab = QtWidgets.QWidget()
        lc_layout = QtWidgets.QFormLayout(lc_tab)

        self._lc_enabled = QtWidgets.QCheckBox("Enable Loop Closure")
        self._lc_enabled.setChecked(self.config.loop_closure.enabled)
        lc_layout.addRow("", self._lc_enabled)

        self._lc_threshold = QtWidgets.QDoubleSpinBox()
        self._lc_threshold.setRange(0.0, 1.0)
        self._lc_threshold.setSingleStep(0.05)
        self._lc_threshold.setValue(self.config.loop_closure.threshold)
        lc_layout.addRow("Threshold:", self._lc_threshold)

        self._lc_min_gap = QtWidgets.QSpinBox()
        self._lc_min_gap.setRange(10, 500)
        self._lc_min_gap.setValue(self.config.loop_closure.min_temporal_gap)
        lc_layout.addRow("Min Temporal Gap:", self._lc_min_gap)

        tabs.addTab(lc_tab, "Loop Closure")

        # --- Performance tab ---
        perf_tab = QtWidgets.QWidget()
        perf_layout = QtWidgets.QFormLayout(perf_tab)

        self._perf_target_fps = QtWidgets.QSpinBox()
        self._perf_target_fps.setRange(1, 120)
        self._perf_target_fps.setValue(self.config.performance.target_fps)
        perf_layout.addRow("Target FPS:", self._perf_target_fps)

        self._perf_frame_skip = QtWidgets.QSpinBox()
        self._perf_frame_skip.setRange(1, 10)
        self._perf_frame_skip.setValue(self.config.performance.frame_skip)
        perf_layout.addRow("Frame Skip:", self._perf_frame_skip)

        self._perf_workers = QtWidgets.QSpinBox()
        self._perf_workers.setRange(1, 16)
        self._perf_workers.setValue(self.config.performance.num_workers)
        perf_layout.addRow("Worker Threads:", self._perf_workers)

        tabs.addTab(perf_tab, "Performance")

        layout.addWidget(tabs)

        # Buttons
        button_box = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok |
            QtWidgets.QDialogButtonBox.StandardButton.Cancel |
            QtWidgets.QDialogButtonBox.StandardButton.RestoreDefaults
        )
        button_box.accepted.connect(self.accept)
        button_box.rejected.connect(self.reject)
        button_box.button(QtWidgets.QDialogButtonBox.StandardButton.RestoreDefaults).clicked.connect(
            self._restore_defaults
        )
        layout.addWidget(button_box)

    def _restore_defaults(self) -> None:
        """Restore default settings."""
        self._cam_width.setValue(640)
        self._cam_height.setValue(480)
        self._cam_fx.setValue(0.349153)
        self._cam_fy.setValue(0.436593)
        self._cam_k.setValue(0.933271)
        self._feat_max_kp.setValue(2048)
        self._feat_threshold.setValue(0.2)
        self._vo_min_inliers.setValue(30)
        self._vo_ransac_iter.setValue(100)
        self._vo_ransac_thresh.setValue(2.0)
        self._map_max_points.setValue(50000)
        self._map_ba_freq.setValue(10)
        self._lc_threshold.setValue(0.7)
        self._lc_min_gap.setValue(50)
        self._perf_target_fps.setValue(30)
        self._perf_frame_skip.setValue(1)

    def apply_to_config(self) -> SLAMConfig:
        """Apply dialog values to config."""
        self.config.camera.width = self._cam_width.value()
        self.config.camera.height = self._cam_height.value()
        self.config.camera.fx_norm = self._cam_fx.value()
        self.config.camera.fy_norm = self._cam_fy.value()
        self.config.camera.k = self._cam_k.value()

        self.config.features.method = self._feat_method.currentText()
        self.config.features.max_keypoints = self._feat_max_kp.value()
        self.config.features.match_threshold = self._feat_threshold.value()
        self.config.features.use_gpu = self._feat_gpu.isChecked()

        self.config.vo.min_inliers = self._vo_min_inliers.value()
        self.config.vo.ransac_iterations = self._vo_ransac_iter.value()
        self.config.vo.ransac_threshold = self._vo_ransac_thresh.value()

        self.config.mapping.type = self._map_type.currentText()
        self.config.mapping.max_points = self._map_max_points.value()
        self.config.mapping.ba_frequency = self._map_ba_freq.value()

        self.config.loop_closure.enabled = self._lc_enabled.isChecked()
        self.config.loop_closure.threshold = self._lc_threshold.value()
        self.config.loop_closure.min_temporal_gap = self._lc_min_gap.value()

        self.config.performance.target_fps = self._perf_target_fps.value()
        self.config.performance.frame_skip = self._perf_frame_skip.value()
        self.config.performance.num_workers = self._perf_workers.value()

        return self.config
