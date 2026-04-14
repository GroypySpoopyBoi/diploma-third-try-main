"""Main application window.

Integrates all components:
- Video source selection
- SLAM processing pipeline
- 3D visualization
- Settings dialog
- Status bar with metrics
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from PyQt6 import QtWidgets, QtCore
from PyQt6.QtCore import Qt, QTimer, pyqtSignal, QObject, QThread
from PyQt6.QtGui import QImage, QPixmap

from src.config import SLAMConfig
from src.core.camera import CameraModel
from src.core.tracker import SLAMTracker
from src.gui.visualization3d import Visualization3D
from src.gui.settings_dialog import SettingsDialog
from src.gui.source_dialog import SourceSelectionDialog
from src.data_io.video_source import create_video_source, VideoSource
from src.slam_logging.runtime_logger import RuntimeLogger
from src.slam_logging.slam_logger import SLAMLogger


class SLAMWorker(QObject):
    """SLAM worker — processes one frame per timer tick inside its own thread."""

    frame_processed = pyqtSignal(dict)
    trajectory_updated = pyqtSignal(list)
    map_updated = pyqtSignal(object)
    grid_updated = pyqtSignal(object, object, float)  # centers, densities, cell_size
    processing_complete = pyqtSignal()
    error_occurred = pyqtSignal(str)

    def __init__(
        self, config, video_source, camera_model,
        runtime_logger, slam_logger, source_type: str,
    ):
        super().__init__()
        self.config = config
        self.video_source = video_source
        self.camera_model = camera_model
        self.runtime_logger = runtime_logger
        self.slam_logger = slam_logger
        self.source_type = source_type
        # Only apply undistortion when we have real calibration (dataset source)
        # with photometric data.  Video/camera sources use approximate intrinsics
        # and should NOT be undistorted.
        self._apply_undistortion = (
            source_type == "dataset"
            and camera_model is not None
            and (camera_model.pcalib is not None or camera_model.vignette is not None)
        )

        self.tracker: SLAMTracker | None = None
        self._frame_idx = 0
        self._n_frames = 0
        self._last_emit_time = 0.0
        self._timer: QTimer | None = None  # created in thread after moveToThread

    # ------------------------------------------------------------------ #
    # Called from main thread — just stores params, actual init in thread
    # ------------------------------------------------------------------ #

    def init(self) -> None:
        """Store params. Called before moveToThread."""
        pass  # everything already in __init__

    @QtCore.pyqtSlot()
    def start_processing(self) -> None:
        """Called AFTER moveToThread, inside the worker thread."""
        self.tracker = SLAMTracker(
            self.config, self.runtime_logger, self.slam_logger,
        )
        if self.camera_model is not None:
            self.tracker.set_camera(self.camera_model)
        self._frame_idx = 0
        self._n_frames = len(self.video_source) if self.video_source else 0

        # Timer with a small delay to allow GUI event loop to process
        self._timer = QTimer()
        self._timer.timeout.connect(self._process_next_frame)
        self._timer.start(1)  # 1ms — as fast as possible without starving GUI

    @QtCore.pyqtSlot()
    def _process_next_frame(self) -> None:
        if self.tracker is None or self.video_source is None:
            self._timer.stop()
            self.processing_complete.emit()
            return

        if self._frame_idx >= self._n_frames:
            self._timer.stop()
            self.processing_complete.emit()
            return

        try:
            image = self.video_source.get_frame(self._frame_idx)
            if image is None:
                self._timer.stop()
                self.processing_complete.emit()
                return

            timestamp = self.video_source.get_timestamp(self._frame_idx)

            if self._apply_undistortion and self.camera_model is not None:
                try:
                    image = self.camera_model.undistort_image(image, apply_photometric=True)
                except Exception:
                    pass

            result = self.tracker.process_frame(image, timestamp)

        except Exception as e:
            import traceback
            tb = traceback.format_exc()
            print(f"Frame {self._frame_idx} error: {e}\n{tb}")
            self.error_occurred.emit(f"Frame {self._frame_idx}: {e}")
            self._frame_idx += self.config.performance.frame_skip
            return

        result["frame_idx"] = self._frame_idx
        result["n_frames"] = self._n_frames
        result["image"] = image.copy() if image is not None else None
        self.frame_processed.emit(result)

        # Heavier signals — throttle to avoid blocking the GUI thread
        # (data grows over time, so update less frequently)
        now = time.perf_counter()
        if now - self._last_emit_time > 1.0:  # every 1 second
            try:
                traj = []
                for T in self.tracker.trajectory[-30:]:
                    if np.all(np.isfinite(T)):
                        traj.append(T.copy())
                if traj:
                    self.trajectory_updated.emit(traj)
            except Exception:
                pass

            try:
                pts = self.tracker.map_points
                if len(pts) > 0:
                    # Subsample aggressively for display
                    step = max(1, len(pts) // 3000)
                    self.map_updated.emit(pts[::step].copy())
            except Exception:
                pass

            # Emit voxel grid data — only top-density cells
            try:
                grid = self.tracker.map_manager.grid
                centers, densities = grid.get_dense_cells(min_density=5)
                if len(centers) > 0:
                    self.grid_updated.emit(centers.copy(), densities.copy(), grid.cell_size)
            except Exception:
                pass

            self._last_emit_time = now

        # Advance frame index: frame_skip=0 → advance by 1 (every frame),
        # frame_skip=1 → advance by 2 (every 2nd frame), etc.
        self._frame_idx += 1 + self.config.performance.frame_skip

    @QtCore.pyqtSlot()
    def stop(self) -> None:
        if self._timer is not None:
            self._timer.stop()


class MainWindow(QtWidgets.QMainWindow):
    """Main SLAM application window."""

    def __init__(self, config: SLAMConfig) -> None:
        super().__init__()
        self.config = config
        self.tracker: SLAMTracker | None = None
        self.video_source: VideoSource | None = None
        self.camera_model: CameraModel | None = None
        self.runtime_logger: RuntimeLogger | None = None
        self.slam_logger: SLAMLogger | None = None
        self._worker: SLAMWorker | None = None
        self._processing = False
        self._paused = False
        self._current_frame_id = 0
        self._current_pixmap: QPixmap | None = None
        self._worker_thread: QThread | None = None

        self._setup_ui()
        self._setup_timer()

    def _setup_ui(self) -> None:
        self.setWindowTitle("Monocular VO/SLAM")
        self.setMinimumSize(1200, 800)

        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        main_layout = QtWidgets.QVBoxLayout(central)

        toolbar = QtWidgets.QToolBar()
        self.addToolBar(toolbar)

        self._start_action = toolbar.addAction("▶ Start")
        self._start_action.triggered.connect(self._start_processing)

        self._pause_action = toolbar.addAction("⏸ Pause")
        self._pause_action.triggered.connect(self._toggle_pause)
        self._pause_action.setEnabled(False)

        self._stop_action = toolbar.addAction("⏹ Stop")
        self._stop_action.triggered.connect(self._stop_processing)
        self._stop_action.setEnabled(False)

        toolbar.addSeparator()
        self._source_action = toolbar.addAction("📁 Select Source")
        self._source_action.triggered.connect(self._select_source)
        toolbar.addSeparator()
        self._settings_action = toolbar.addAction("⚙ Settings")
        self._settings_action.triggered.connect(self._open_settings)
        toolbar.addSeparator()
        self._source_label = QtWidgets.QLabel("No source selected")
        toolbar.addWidget(self._source_label)

        splitter = QtWidgets.QSplitter(Qt.Orientation.Horizontal)

        video_group = QtWidgets.QGroupBox("Video Feed")
        video_layout = QtWidgets.QVBoxLayout(video_group)
        self._video_label = QtWidgets.QLabel()
        self._video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._video_label.setMinimumSize(640, 480)
        self._video_label.setStyleSheet("background-color: black;")
        self._video_label.setText("No video feed")
        video_layout.addWidget(self._video_label)
        self._video_info = QtWidgets.QLabel("Frame: 0 / 0")
        video_layout.addWidget(self._video_info)
        splitter.addWidget(video_group)

        self._viz_3d = Visualization3D()
        splitter.addWidget(self._viz_3d)
        splitter.setSizes([640, 560])
        main_layout.addWidget(splitter)

        self._status_fps = QtWidgets.QLabel("FPS: 0")
        self._status_points = QtWidgets.QLabel("Points: 0")
        self._status_keyframes = QtWidgets.QLabel("Keyframes: 0")
        self._status_tracking = QtWidgets.QLabel("Status: IDLE")
        self._status_tracking.setStyleSheet("color: gray;")
        self.statusBar().addWidget(self._status_fps)
        self.statusBar().addWidget(self._status_points)
        self.statusBar().addWidget(self._status_keyframes)
        self.statusBar().addPermanentWidget(self._status_tracking)

        self._progress = QtWidgets.QProgressBar()
        self._progress.setMaximumWidth(200)
        self._progress.setVisible(False)
        self.statusBar().addPermanentWidget(self._progress)

    def _setup_timer(self) -> None:
        self._status_timer = QTimer(self)
        self._status_timer.timeout.connect(self._update_status)
        self._status_timer.start(500)

    def _select_source(self) -> None:
        from src.data_io.video_source import CameraSource
        cameras = CameraSource.list_cameras()
        dialog = SourceSelectionDialog(self, cameras)
        if dialog.exec() == QtWidgets.QDialog.DialogCode.Accepted:
            valid, error = dialog.validate()
            if not valid:
                QtWidgets.QMessageBox.warning(self, "Invalid Source", error)
                return
            src = dialog.get_source_config()
            self._source_label.setText(f"Source: {src['source_type']}")
            self.config.source.type = src["source_type"]
            if "dataset_path" in src:
                self.config.source.dataset_path = src["dataset_path"]
            if "video_path" in src:
                self.config.source.video_path = src["video_path"]
            if "camera_index" in src:
                self.config.source.camera_index = src["camera_index"]

    def _open_settings(self) -> None:
        dialog = SettingsDialog(self.config, self)
        if dialog.exec() == QtWidgets.QDialog.DialogCode.Accepted:
            dialog.apply_to_config()
            config_path = Path(__file__).parent.parent.parent / "config.yaml"
            self.config.save(config_path)

    def _start_processing(self) -> None:
        if not self.config.source.type:
            QtWidgets.QMessageBox.warning(self, "No Source", "Please select a video source first.")
            return

        log_dir = str(Path(__file__).parent.parent.parent / "logs")
        self.runtime_logger = RuntimeLogger(log_dir=log_dir, level=self.config.logging.level)
        self.slam_logger = SLAMLogger(
            log_dir=log_dir, level=self.config.logging.level,
            save_trajectory=self.config.logging.save_trajectory,
        )

        try:
            self.video_source = create_video_source(
                source_type=self.config.source.type,
                dataset_path=self.config.source.dataset_path,
                video_path=self.config.source.video_path,
                camera_index=self.config.source.camera_index,
                output_width=self.config.camera.width,
                output_height=self.config.camera.height,
            )
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "Error", f"Failed to open video source:\n{e}")
            return

        K = self.video_source.get_camera_matrix(self.config.camera.width, self.config.camera.height)
        if K is not None:
            self.camera_model = CameraModel(
                fx=K[0, 0], fy=K[1, 1], cx=K[0, 2], cy=K[1, 2],
                k=self.config.camera.k,
                width=self.config.camera.width, height=self.config.camera.height,
            )

        # Create thread + worker
        self._worker_thread = QThread()
        self._worker = SLAMWorker(
            self.config, self.video_source, self.camera_model,
            self.runtime_logger, self.slam_logger,
            source_type=self.config.source.type,
        )
        self._worker.moveToThread(self._worker_thread)

        # Signals (QueuedConnection — thread-safe)
        self._worker.frame_processed.connect(self._on_frame_processed, type=Qt.ConnectionType.QueuedConnection)
        self._worker.trajectory_updated.connect(self._on_trajectory_updated, type=Qt.ConnectionType.QueuedConnection)
        self._worker.map_updated.connect(self._on_map_updated, type=Qt.ConnectionType.QueuedConnection)
        self._worker.grid_updated.connect(self._on_grid_updated, type=Qt.ConnectionType.QueuedConnection)
        self._worker.processing_complete.connect(self._on_processing_complete, type=Qt.ConnectionType.QueuedConnection)
        self._worker.error_occurred.connect(self._on_worker_error, type=Qt.ConnectionType.QueuedConnection)

        # Start thread, then trigger worker via queued connection
        self._worker_thread.started.connect(self._worker.start_processing, type=Qt.ConnectionType.QueuedConnection)
        self._worker_thread.start()

        self._start_action.setEnabled(False)
        self._pause_action.setEnabled(True)
        self._stop_action.setEnabled(True)
        self._processing = True
        self._paused = False

        n_frames = len(self.video_source)
        if n_frames > 0:
            self._progress.setMaximum(n_frames)
            self._progress.setValue(0)
            self._progress.setVisible(True)

        self._status_tracking.setText("Status: RUNNING")
        self._status_tracking.setStyleSheet("color: green;")

    def _toggle_pause(self) -> None:
        self._paused = not self._paused
        if self._worker is not None:
            if self._paused:
                self._worker.stop()
            else:
                if self._worker._timer is not None:
                    self._worker._timer.start(0)
        if self._paused:
            self._pause_action.setText("▶ Resume")
            self._status_tracking.setText("Status: PAUSED")
            self._status_tracking.setStyleSheet("color: orange;")
        else:
            self._pause_action.setText("⏸ Pause")
            self._status_tracking.setText("Status: RUNNING")
            self._status_tracking.setStyleSheet("color: green;")

    def _stop_processing(self) -> None:
        self._processing = False
        self._paused = False

        if self._worker is not None:
            self._worker.stop()

        if self._worker_thread is not None:
            self._worker_thread.quit()
            if not self._worker_thread.wait(3000):
                self._worker_thread.terminate()
                self._worker_thread.wait(1000)

        if self.tracker is not None:
            try:
                summary = self.tracker.get_summary()
                print(f"\nSLAM Summary:")
                print(f"  Frames: {summary['total_frames']}")
                print(f"  Success: {summary['success_rate']:.1%}")
                print(f"  Keyframes: {summary['n_keyframes']}")
                print(f"  Points: {summary['n_map_points']}")
            except Exception:
                pass
            try:
                self.tracker.shutdown()
            except Exception:
                pass

        if self.video_source is not None:
            try:
                self.video_source.close()
            except Exception:
                pass

        self._start_action.setEnabled(True)
        self._pause_action.setEnabled(False)
        self._stop_action.setEnabled(False)
        self._pause_action.setText("⏸ Pause")
        self._progress.setVisible(False)
        self._status_tracking.setText("Status: STOPPED")
        self._status_tracking.setStyleSheet("color: red;")

    # --- Signal handlers (GUI thread) ---

    def _on_frame_processed(self, result: dict) -> None:
        frame_idx = result.get("frame_idx", 0)
        tracking = result.get("tracking", False)
        status = result.get("status", "unknown")
        inliers = result.get("inliers", 0)

        self._current_frame_id = frame_idx + 1
        n_frames = result.get("n_frames", 0)
        if n_frames > 0:
            self._video_info.setText(f"Frame: {self._current_frame_id} / {n_frames}")
            self._progress.setValue(frame_idx + 1)

        # Get tracker from worker for status display
        if self._worker is not None and self._worker.tracker is not None:
            self.tracker = self._worker.tracker

        image = result.get("image")
        if image is not None:
            self._display_frame(image, result)

        if tracking:
            self._status_tracking.setText(f"Status: TRACKING ({inliers})")
            self._status_tracking.setStyleSheet("color: green;")
        else:
            self._status_tracking.setText(f"Status: {status}")
            self._status_tracking.setStyleSheet("color: red;")

    def _on_trajectory_updated(self, trajectory: list) -> None:
        try:
            if trajectory:
                self._viz_3d.update_trajectory(trajectory)
                if self.tracker and trajectory:
                    self._viz_3d.update_current_pose(trajectory[-1])
        except Exception:
            pass

    def _on_map_updated(self, points) -> None:
        try:
            if points is not None and len(points) > 0:
                self._viz_3d.update_map_points(points)
        except Exception:
            pass

    def _on_grid_updated(self, centers, densities, cell_size) -> None:
        try:
            if centers is not None and len(centers) > 0:
                self._viz_3d.update_voxel_grid(centers, densities, cell_size)
        except Exception:
            pass

    def _on_processing_complete(self) -> None:
        self._processing = False
        self._status_tracking.setText("Status: COMPLETE")
        self._status_tracking.setStyleSheet("color: blue;")
        self._pause_action.setEnabled(False)
        self._stop_action.setEnabled(True)

    def _on_worker_error(self, msg: str) -> None:
        QtWidgets.QMessageBox.warning(self, "SLAM Error", msg)

    def _display_frame(self, image: np.ndarray, result: dict) -> None:
        import cv2
        if image is None:
            return

        if len(image.shape) == 2:
            display_img = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        else:
            display_img = image.copy()

        display_img = np.ascontiguousarray(display_img)

        # Draw tracked keypoints on the video feed
        tracking = result.get("tracking", False)
        color = (0, 255, 0) if tracking else (0, 0, 255)

        # Only draw a subset of keypoints for performance (max 200)
        if tracking and self.tracker is not None and self.tracker.last_keypoints is not None:
            kp = self.tracker.last_keypoints
            step = max(1, len(kp) // 200)
            for i in range(0, len(kp), step):
                x, y = int(kp[i, 0]), int(kp[i, 1])
                if 0 <= x < display_img.shape[1] and 0 <= y < display_img.shape[0]:
                    cv2.circle(display_img, (x, y), 2, (0, 255, 255), -1)

        cv2.putText(display_img, f"Status: {result.get('status', '?')}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        if "inliers" in result:
            cv2.putText(display_img, f"Inliers: {result['inliers']}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(display_img, f"Frame: {self._current_frame_id}",
                    (10, display_img.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        h, w, ch = display_img.shape
        q_image = QImage(
            display_img.tobytes(), w, h, ch * w,
            QImage.Format.Format_BGR888,
        )
        self._current_pixmap = QPixmap.fromImage(q_image)
        scaled = self._current_pixmap.scaled(
            self._video_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self._video_label.setPixmap(scaled)

    def _update_status(self) -> None:
        if self.runtime_logger is not None:
            fps = self.runtime_logger.get_fps()
            self._status_fps.setText(f"FPS: {fps:.1f}")

        # Get tracker from worker for status display
        if self._worker is not None and self._worker.tracker is not None:
            self.tracker = self._worker.tracker

        if self.tracker is not None:
            self._status_points.setText(f"Points: {self.tracker.map_manager.n_points}")
            self._status_keyframes.setText(f"Keyframes: {self.tracker.map_manager.n_keyframes}")
            if self.runtime_logger is not None:
                fps = self.runtime_logger.get_fps()
                self._viz_3d.set_fps(fps)

    def closeEvent(self, event) -> None:
        if self._processing:
            self._stop_processing()
        event.accept()
