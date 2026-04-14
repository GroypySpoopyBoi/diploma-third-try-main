"""Video source abstraction.

Unified interface for:
- TUM dataset sequences
- Video files (MP4, AVI, etc.)
- Live cameras (webcam, capture cards)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray


class VideoSource(ABC):
    @abstractmethod
    def get_frame(self, index: int) -> NDArray[np.uint8] | None:
        ...

    @abstractmethod
    def __len__(self) -> int:
        ...

    @abstractmethod
    def get_timestamp(self, index: int) -> float | None:
        ...

    @abstractmethod
    def get_camera_matrix(self, width: int, height: int) -> NDArray[np.float64] | None:
        ...

    @abstractmethod
    def close(self) -> None:
        ...


class DatasetSource(VideoSource):
    """TUM dataset sequence."""

    def __init__(self, sequence_path: str | Path, output_width: int = 640, output_height: int = 480) -> None:
        from src.data_io.dataset import TUMSequence
        self._sequence = TUMSequence(sequence_path)
        self._width = output_width
        self._height = output_height

    def get_frame(self, index: int) -> NDArray[np.uint8] | None:
        frame = self._sequence.get_frame(index)
        if frame is None:
            return None
        if frame.shape[1] != self._width or frame.shape[0] != self._height:
            frame = cv2.resize(frame, (self._width, self._height), interpolation=cv2.INTER_AREA)
        return frame

    def __len__(self) -> int:
        return len(self._sequence)

    def get_timestamp(self, index: int) -> float | None:
        return self._sequence.get_timestamp(index)

    def get_camera_matrix(self, width: int, height: int) -> NDArray[np.float64] | None:
        return self._sequence.get_camera_matrix(width, height)

    def close(self) -> None:
        pass


class VideoFileSource(VideoSource):
    """Video file (MP4, AVI, etc.)."""

    # Default FOV for wide-angle FPV drone cameras (~100° horizontal is common).
    DEFAULT_FOV_H = 100.0

    def __init__(
        self,
        video_path: str | Path,
        output_width: int = 640,
        output_height: int = 480,
        fov_horizontal: float | None = None,
    ) -> None:
        self._path = Path(video_path)
        if not self._path.exists():
            raise FileNotFoundError(f"Video file not found: {self._path}")

        self._cap = cv2.VideoCapture(str(self._path))
        if not self._cap.isOpened():
            raise ValueError(f"Could not open video: {self._path}")

        self._frame_count = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self._fps = self._cap.get(cv2.CAP_PROP_FPS) or 30.0
        self._native_width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self._native_height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._fov_horizontal = fov_horizontal if fov_horizontal is not None else self.DEFAULT_FOV_H

        # Target processing resolution
        self._output_width = output_width
        self._output_height = output_height
        self._need_resize = (
            self._native_width != output_width or self._native_height != output_height
        )

    def get_frame(self, index: int) -> NDArray[np.uint8] | None:
        # Sequential read is much faster than seek.  If the requested frame
        # is the next one, just read it.  Otherwise seek.
        expected = int(self._cap.get(cv2.CAP_PROP_POS_FRAMES))
        if expected != index:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ret, frame = self._cap.read()
        if not ret:
            return None
        if len(frame.shape) == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Resize to target processing resolution so that intrinsics match
        if self._need_resize:
            frame = cv2.resize(frame, (self._output_width, self._output_height),
                               interpolation=cv2.INTER_AREA)
        return frame

    def __len__(self) -> int:
        return self._frame_count

    def get_timestamp(self, index: int) -> float | None:
        if self._fps <= 0:
            return None
        return index / self._fps

    def get_camera_matrix(self, width: int, height: int) -> NDArray[np.float64] | None:
        # Pinhole approximation from horizontal FOV.
        # Vertical FOV derived from aspect ratio (square pixels assumed).
        aspect = height / max(width, 1)
        fov_vertical = self._fov_horizontal * aspect
        fx = width / (2.0 * np.tan(np.radians(self._fov_horizontal / 2)))
        fy = height / (2.0 * np.tan(np.radians(fov_vertical / 2)))
        cx = width / 2.0
        cy = height / 2.0
        return np.array([
            [fx, 0, cx],
            [0, fy, cy],
            [0, 0, 1],
        ], dtype=np.float64)

    def close(self) -> None:
        if self._cap.isOpened():
            self._cap.release()


class CameraSource(VideoSource):
    """Live camera (webcam, capture card)."""

    def __init__(
        self,
        camera_index: int = 0,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        fov_horizontal: float = 70.0,
    ) -> None:
        self._cap = cv2.VideoCapture(camera_index, cv2.CAP_ANY)
        if not self._cap.isOpened():
            raise ValueError(f"Could not open camera {camera_index}")

        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._cap.set(cv2.CAP_PROP_FPS, fps)

        self._camera_index = camera_index
        self._width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self._height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._fps = self._cap.get(cv2.CAP_PROP_FPS) or fps
        self._fov_horizontal = fov_horizontal
        self._frame_idx = 0
        self._start_time = cv2.getTickCount()

    def get_frame(self, index: int = 0) -> NDArray[np.uint8] | None:
        ret, frame = self._cap.read()
        if not ret:
            return None
        self._frame_idx += 1
        if len(frame.shape) == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return frame

    def __len__(self) -> int:
        return -1  # streaming

    def get_timestamp(self, index: int = 0) -> float | None:
        return (cv2.getTickCount() - self._start_time) / cv2.getTickFrequency()

    def get_camera_matrix(self, width: int, height: int) -> NDArray[np.float64] | None:
        aspect = height / max(width, 1)
        fov_vertical = self._fov_horizontal * aspect
        fx = width / (2.0 * np.tan(np.radians(self._fov_horizontal / 2)))
        fy = height / (2.0 * np.tan(np.radians(fov_vertical / 2)))
        cx = width / 2.0
        cy = height / 2.0
        return np.array([
            [fx, 0, cx],
            [0, fy, cy],
            [0, 0, 1],
        ], dtype=np.float64)

    @staticmethod
    def list_cameras() -> list[dict[str, int | str]]:
        cameras = []
        cap = cv2.VideoCapture(0, cv2.CAP_ANY)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                cameras.append({"index": 0, "description": "Default Camera"})
            cap.release()
        return cameras

    def close(self) -> None:
        if self._cap.isOpened():
            self._cap.release()


def create_video_source(
    source_type: str,
    dataset_path: str = "",
    video_path: str = "",
    camera_index: int = 0,
    output_width: int = 640,
    output_height: int = 480,
    fov_horizontal: float | None = None,
) -> VideoSource:
    """Factory function to create the appropriate video source."""
    if source_type == "dataset":
        return DatasetSource(dataset_path, output_width, output_height)
    elif source_type == "video":
        return VideoFileSource(
            video_path,
            output_width=output_width,
            output_height=output_height,
            fov_horizontal=fov_horizontal,
        )
    elif source_type == "camera":
        return CameraSource(camera_index, output_width, output_height,
                            fov_horizontal=fov_horizontal or 70.0)
    else:
        raise ValueError(f"Unknown source type: {source_type}")
