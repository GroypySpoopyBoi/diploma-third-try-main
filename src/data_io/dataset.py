"""TUM Dataset reader.

Reads sequences from the TUM MonoVO dataset format:
- camera.txt: Camera intrinsics
- pcalib.txt: Photometric calibration LUT
- times.txt: Frame timestamps
- groundtruthSync.txt: Ground truth poses
- vignette.png: Vignette mask
- *.jpg: Image frames
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
from numpy.typing import NDArray


class TUMSequence:
    """Represents a single TUM dataset sequence."""

    def __init__(self, sequence_path: str | Path) -> None:
        self.path = Path(sequence_path)
        if not self.path.exists():
            raise FileNotFoundError(f"Sequence path not found: {self.path}")

        self._camera_params = self._read_camera()
        self._pcalib = self._read_pcalib()
        self._times = self._read_times()
        self._groundtruth = self._read_groundtruth()
        self._vignette = self._read_vignette()

        # Find all image files
        self._images = sorted(self.path.glob("*.jpg"))
        if not self._images:
            # Try ZIP
            zip_path = self.path / "images.zip"
            if zip_path.exists():
                import zipfile
                with zipfile.ZipFile(zip_path, "r") as zf:
                    self._image_names = sorted(zf.namelist())
                self._use_zip = True
            else:
                raise ValueError(f"No images found in {self.path}")
        else:
            self._use_zip = False

    def _read_camera(self) -> dict[str, float]:
        """Read camera.txt file.

        Format:
        Line 1: fx_norm fy_norm cx_norm cy_norm k (equidistant fisheye model)
        Line 2: sensor_width sensor_height
        Line 3: crop parameters
        Line 4: output_width output_height
        """
        camera_path = self.path / "camera.txt"
        if not camera_path.exists():
            raise FileNotFoundError(f"camera.txt not found in {self.path}")

        with open(camera_path, "r") as f:
            lines = f.read().strip().split("\n")

        params = {}

        # Filter out comment lines (starting with #) and blank lines
        filtered_lines = []
        for line in lines:
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                filtered_lines.append(stripped)

        if len(filtered_lines) < 2:
            raise ValueError(
                f"camera.txt in {self.path} is malformed: expected at least 2 data lines, "
                f"got {len(filtered_lines)} after filtering comments"
            )

        # Line 1: normalized intrinsics + distortion
        parts = filtered_lines[0].split()
        if len(parts) < 5:
            raise ValueError(
                f"camera.txt line 1 must have at least 5 values (fx_norm fy_norm cx_norm cy_norm k), "
                f"got {len(parts)}: {filtered_lines[0]}"
            )
        params["fx_norm"] = float(parts[0])
        params["fy_norm"] = float(parts[1])
        params["cx_norm"] = float(parts[2])
        params["cy_norm"] = float(parts[3])
        params["k"] = float(parts[4])

        # Line 2: sensor resolution
        parts = filtered_lines[1].split()
        if len(parts) < 2:
            raise ValueError(
                f"camera.txt line 2 must have at least 2 values (sensor_width sensor_height), "
                f"got {len(parts)}: {filtered_lines[1]}"
            )
        params["sensor_width"] = int(parts[0])
        params["sensor_height"] = int(parts[1])

        # Line 4: output resolution (if exists in filtered lines)
        if len(filtered_lines) >= 4:
            parts = filtered_lines[3].split()
            if len(parts) >= 2:
                params["output_width"] = int(parts[0])
                params["output_height"] = int(parts[1])

        return params

    def _read_pcalib(self) -> NDArray[np.float64] | None:
        """Read pcalib.txt photometric calibration LUT.

        Returns 256-entry lookup table for intensity-dependent distortion correction.
        """
        pcalib_path = self.path / "pcalib.txt"
        if not pcalib_path.exists():
            return None

        with open(pcalib_path, "r") as f:
            values = f.read().strip().split()

        return np.array([float(v) for v in values], dtype=np.float64)

    def _read_times(self) -> dict[int, tuple[float, float]]:
        """Read times.txt file.

        Format: frame_index unix_timestamp exposure_time
        """
        times_path = self.path / "times.txt"
        if not times_path.exists():
            return {}

        times = {}
        with open(times_path, "r") as f:
            for line_num, line in enumerate(f, start=1):
                stripped = line.strip()
                # Skip blank lines and comments
                if not stripped or stripped.startswith("#"):
                    continue
                parts = stripped.split()
                if len(parts) >= 3:
                    try:
                        idx = int(parts[0])
                        timestamp = float(parts[1])
                        exposure = float(parts[2])
                        times[idx] = (timestamp, exposure)
                    except ValueError:
                        # Skip malformed lines gracefully
                        pass

        return times

    def _read_groundtruth(self) -> dict[float, tuple[NDArray[np.float64], NDArray[np.float64]]]:
        """Read groundtruthSync.txt.

        Format: timestamp x y z qx qy qz qw

        Quaternion order in the file is [qx, qy, qz, qw] (TUM standard).
        This is stored as-is and should be interpreted as (qx, qy, qz, qw)
        throughout the codebase.

        Returns:
            Dict mapping timestamp -> (position_xyz, quaternion_qxyzw)
        """
        gt_path = self.path / "groundtruthSync.txt"
        if not gt_path.exists():
            return {}

        groundtruth = {}
        with open(gt_path, "r") as f:
            for line_num, line in enumerate(f, start=1):
                stripped = line.strip()
                # Skip blank lines and comment lines
                if not stripped or stripped.startswith("#"):
                    continue

                parts = stripped.split()
                if len(parts) < 8:
                    continue

                # Skip lines containing NaN
                if "nan" in stripped.lower():
                    continue

                try:
                    timestamp = float(parts[0])
                    position = np.array(
                        [float(parts[1]), float(parts[2]), float(parts[3])],
                        dtype=np.float64,
                    )
                    # TUM format stores quaternion as qx qy qz qw
                    quaternion = np.array(
                        [float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])],
                        dtype=np.float64,
                    )
                    groundtruth[timestamp] = (position, quaternion)
                except ValueError:
                    # Skip lines with unparseable numeric values
                    pass

        return groundtruth

    def _read_vignette(self) -> NDArray[np.float64] | None:
        """Read vignette.png mask for photometric calibration."""
        vignette_path = self.path / "vignette.png"
        if not vignette_path.exists():
            return None

        vignette = cv2.imread(str(vignette_path), cv2.IMREAD_GRAYSCALE)
        if vignette is None:
            return None

        # Normalize to [0, 1]
        return vignette.astype(np.float64) / 255.0

    @property
    def has_groundtruth(self) -> bool:
        """Check if this sequence has ground truth data."""
        return len(self._groundtruth) > 0

    def __len__(self) -> int:
        """Get number of frames in sequence."""
        if self._use_zip:
            return len(self._image_names)
        return len(self._images)

    def get_frame(self, index: int) -> NDArray[np.uint8] | None:
        """Get grayscale image frame.

        Args:
            index: Frame index (0-based)

        Returns:
            Grayscale image as numpy array, or None if not found
        """
        if index < 0 or index >= len(self):
            return None

        if self._use_zip:
            import zipfile
            zip_path = self.path / "images.zip"
            with zipfile.ZipFile(zip_path, "r") as zf:
                data = zf.read(self._image_names[index])
                img_array = np.frombuffer(data, dtype=np.uint8)
                img = cv2.imdecode(img_array, cv2.IMREAD_GRAYSCALE)
        else:
            img = cv2.imread(str(self._images[index]), cv2.IMREAD_GRAYSCALE)

        return img

    def get_timestamp(self, index: int) -> float | None:
        """Get timestamp for a frame.

        Args:
            index: Frame index

        Returns:
            Unix timestamp or None
        """
        if index in self._times:
            return self._times[index][0]
        return None

    def get_groundtruth_pose(self, timestamp: float) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
        """Get ground truth pose for a given timestamp.

        Args:
            timestamp: Unix timestamp

        Returns:
            Tuple of (position, quaternion) or None if not available
        """
        # Find closest timestamp (within 10ms tolerance)
        best_match = None
        best_diff = float("inf")
        for ts, pose in self._groundtruth.items():
            diff = abs(ts - timestamp)
            if diff < best_diff and diff < 0.01:  # 10ms tolerance
                best_diff = diff
                best_match = pose
        return best_match

    @property
    def camera_params(self) -> dict[str, float]:
        """Get camera intrinsic parameters."""
        return self._camera_params

    @property
    def pcalib(self) -> NDArray[np.float64] | None:
        """Get photometric calibration LUT."""
        return self._pcalib

    @property
    def vignette(self) -> NDArray[np.float64] | None:
        """Get vignette mask."""
        return self._vignette

    @property
    def groundtruth(self) -> dict[float, tuple[NDArray[np.float64], NDArray[np.float64]]]:
        """Get all ground truth poses."""
        return self._groundtruth

    def get_camera_matrix(self, width: int, height: int) -> NDArray[np.float64]:
        """Build 3x3 camera intrinsic matrix for given resolution.

        Scales normalized intrinsics to the target resolution. If the target
        resolution differs from the sensor resolution recorded in camera.txt,
        the normalized values are still valid because they represent ratios
        (focal_length / sensor_dimension, principal_point / sensor_dimension).

        Args:
            width: Target image width
            height: Target image height

        Returns:
            3x3 camera matrix
        """
        fx = self._camera_params["fx_norm"] * width
        fy = self._camera_params["fy_norm"] * height
        cx = self._camera_params["cx_norm"] * width
        cy = self._camera_params["cy_norm"] * height

        return np.array([
            [fx, 0, cx],
            [0, fy, cy],
            [0, 0, 1]
        ], dtype=np.float64)

    def get_undistorted_camera_matrix(self, width: int, height: int) -> NDArray[np.float64]:
        """Build a 3x3 camera intrinsic matrix for undistorted images.

        When images have been undistorted (e.g. via cv2.fisheye.undistortImage),
        the distortion coefficient is effectively zero. This method returns the
        same intrinsics as get_camera_matrix but is semantically distinct and
        can be used to signal that no distortion model should be applied.

        For the TUM equidistant fisheye model, after undistortion the principal
        point and focal lengths remain the same; only the distortion is removed.

        Args:
            width: Target image width
            height: Target image height

        Returns:
            3x3 camera matrix for undistorted images
        """
        return self.get_camera_matrix(width, height)
