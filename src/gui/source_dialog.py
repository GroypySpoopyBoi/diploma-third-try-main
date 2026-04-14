"""Source selection dialog for choosing video input.

Supports:
- TUM dataset sequence
- Video file (MP4, AVI, etc.)
- Live camera / capture card
"""

from __future__ import annotations

from pathlib import Path

from PyQt6 import QtWidgets
from PyQt6.QtCore import Qt


class SourceSelectionDialog(QtWidgets.QDialog):
    """Dialog for selecting video source type and configuration."""

    def __init__(
        self,
        parent: QtWidgets.QWidget | None = None,
        available_cameras: list[dict] | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Select Video Source")
        self.setMinimumWidth(500)
        self._available_cameras = available_cameras or []
        self._setup_ui()

    def _setup_ui(self) -> None:
        """Build the dialog UI."""
        layout = QtWidgets.QVBoxLayout(self)

        # Source type selection
        type_group = QtWidgets.QGroupBox("Source Type")
        type_layout = QtWidgets.QVBoxLayout(type_group)

        self._radio_dataset = QtWidgets.QRadioButton("TUM Dataset Sequence")
        self._radio_video = QtWidgets.QRadioButton("Video File (MP4, AVI, etc.)")
        self._radio_camera = QtWidgets.QRadioButton("Camera / Capture Card")
        self._radio_dataset.setChecked(True)

        type_layout.addWidget(self._radio_dataset)
        type_layout.addWidget(self._radio_video)
        type_layout.addWidget(self._radio_camera)

        layout.addWidget(type_group)

        # Dataset path
        self._dataset_group = QtWidgets.QGroupBox("Dataset Path")
        dataset_layout = QtWidgets.QHBoxLayout(self._dataset_group)

        self._dataset_path = QtWidgets.QLineEdit()
        self._dataset_path.setPlaceholderText("Path to sequence folder (e.g., sequence_01)")
        dataset_layout.addWidget(self._dataset_path)

        self._dataset_browse = QtWidgets.QPushButton("Browse...")
        self._dataset_browse.clicked.connect(self._browse_dataset)
        dataset_layout.addWidget(self._dataset_browse)

        layout.addWidget(self._dataset_group)

        # Video file
        self._video_group = QtWidgets.QGroupBox("Video File")
        self._video_group.setEnabled(False)
        video_layout = QtWidgets.QHBoxLayout(self._video_group)

        self._video_path = QtWidgets.QLineEdit()
        self._video_path.setPlaceholderText("Path to video file")
        video_layout.addWidget(self._video_path)

        self._video_browse = QtWidgets.QPushButton("Browse...")
        self._video_browse.clicked.connect(self._browse_video)
        video_layout.addWidget(self._video_browse)

        layout.addWidget(self._video_group)

        # Camera selection
        self._camera_group = QtWidgets.QGroupBox("Camera")
        self._camera_group.setEnabled(False)
        camera_layout = QtWidgets.QFormLayout(self._camera_group)

        self._camera_combo = QtWidgets.QComboBox()
        if self._available_cameras:
            for cam in self._available_cameras:
                self._camera_combo.addItem(
                    f"Camera {cam['index']}: {cam.get('description', 'Unknown')}",
                    cam["index"],
                )
        else:
            self._camera_combo.addItem("Camera 0", 0)
            self._camera_combo.addItem("Camera 1", 1)
            self._camera_combo.addItem("Camera 2", 2)
        camera_layout.addRow("Camera:", self._camera_combo)

        # Camera resolution
        res_layout = QtWidgets.QHBoxLayout()
        self._cam_res_width = QtWidgets.QSpinBox()
        self._cam_res_width.setRange(320, 1920)
        self._cam_res_width.setValue(640)
        self._cam_res_width.setSuffix(" px")
        res_layout.addWidget(self._cam_res_width)

        res_layout.addWidget(QtWidgets.QLabel("×"))

        self._cam_res_height = QtWidgets.QSpinBox()
        self._cam_res_height.setRange(240, 1080)
        self._cam_res_height.setValue(480)
        self._cam_res_height.setSuffix(" px")
        res_layout.addWidget(self._cam_res_height)

        camera_layout.addRow("Resolution:", res_layout)

        layout.addWidget(self._camera_group)

        # Connect radio buttons
        self._radio_dataset.toggled.connect(self._on_source_type_changed)
        self._radio_video.toggled.connect(self._on_source_type_changed)
        self._radio_camera.toggled.connect(self._on_source_type_changed)

        # Buttons
        button_box = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok |
            QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        button_box.accepted.connect(self.accept)
        button_box.rejected.connect(self.reject)
        layout.addWidget(button_box)

        # Refresh camera list button
        refresh_btn = QtWidgets.QPushButton("Refresh Camera List")
        refresh_btn.clicked.connect(self._refresh_cameras)
        layout.addWidget(refresh_btn)

    def _on_source_type_changed(self) -> None:
        """Enable/disable relevant groups based on selection."""
        self._dataset_group.setEnabled(self._radio_dataset.isChecked())
        self._video_group.setEnabled(self._radio_video.isChecked())
        self._camera_group.setEnabled(self._radio_camera.isChecked())

    def _browse_dataset(self) -> None:
        """Open folder selection dialog."""
        path = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select Dataset Sequence", "",
        )
        if path:
            self._dataset_path.setText(path)

    def _browse_video(self) -> None:
        """Open file selection dialog."""
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select Video File",
            "",
            "Video Files (*.mp4 *.avi *.mkv *.mov);;All Files (*)",
        )
        if path:
            self._video_path.setText(path)

    def _refresh_cameras(self) -> None:
        """Rescan available cameras."""
        from src.data_io.video_source import CameraSource

        self._camera_combo.clear()
        cameras = CameraSource.list_cameras()

        if cameras:
            for cam in cameras:
                self._camera_combo.addItem(
                    f"Camera {cam['index']}",
                    cam["index"],
                )
        else:
            self._camera_combo.addItem("No cameras found", -1)

    def get_source_config(self) -> dict:
        """Get selected source configuration.

        Returns:
            Dict with source_type, dataset_path/video_path/camera_index
        """
        if self._radio_dataset.isChecked():
            return {
                "source_type": "dataset",
                "dataset_path": self._dataset_path.text(),
            }
        elif self._radio_video.isChecked():
            return {
                "source_type": "video",
                "video_path": self._video_path.text(),
            }
        else:
            return {
                "source_type": "camera",
                "camera_index": self._camera_combo.currentData() or 0,
                "camera_width": self._cam_res_width.value(),
                "camera_height": self._cam_res_height.value(),
            }

    def validate(self) -> tuple[bool, str]:
        """Validate selected source.

        Returns:
            Tuple of (is_valid, error_message)
        """
        if self._radio_dataset.isChecked():
            path = self._dataset_path.text().strip()
            if not path:
                return False, "Please select a dataset sequence path"
            if not Path(path).exists():
                return False, f"Path does not exist: {path}"
            if not (Path(path) / "camera.txt").exists():
                return False, "camera.txt not found in sequence folder"

        elif self._radio_video.isChecked():
            path = self._video_path.text().strip()
            if not path:
                return False, "Please select a video file"
            if not Path(path).exists():
                return False, f"Video file not found: {path}"

        elif self._radio_camera.isChecked():
            camera_index = self._camera_combo.currentData()
            if camera_index is None or camera_index < 0:
                return False, "No camera selected"

        return True, ""
