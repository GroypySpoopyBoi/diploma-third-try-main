"""Camera model with undistortion and photometric calibration.

Implements the equidistant (fisheye) camera model used by the TUM dataset:
- Radial undistortion using the polynomial model from DSO
- Optional OpenCV fisheye model as an alternative
- Photometric calibration using precomputed LUT (pcalib.txt)
- Vignette correction
"""

from __future__ import annotations

from enum import Enum
from typing import Optional

import cv2
import numpy as np
from numpy.typing import NDArray


class DistortionModel(str, Enum):
    """Supported distortion models."""

    DSO_POLYNOMIAL = "dso_polynomial"
    """DSO-style polynomial: r_d = r_u * (1 + k * r_u^2)."""

    OPENCV_FISHEYE = "opencv_fisheye"
    """OpenCV fisheye model using cv2.fisheye.undistortPoints."""


class CameraModel:
    """Equidistant fisheye camera model with photometric calibration."""

    def __init__(
        self,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        k: float,
        width: int,
        height: int,
        pcalib: NDArray[np.float64] | None = None,
        vignette: NDArray[np.float64] | None = None,
        distortion_model: DistortionModel = DistortionModel.DSO_POLYNOMIAL,
        # Additional OpenCV fisheye coefficients (used only when distortion_model == OPENCV_FISHEYE)
        k2: float = 0.0,
        k3: float = 0.0,
        k4: float = 0.0,
    ) -> None:
        """Initialize camera model.

        Args:
            fx, fy: Focal lengths in pixels
            cx, cy: Principal point in pixels
            k: Fisheye distortion coefficient (k1)
            width, height: Image dimensions
            pcalib: Photometric calibration LUT (256 entries)
            vignette: Vignette mask (normalized [0, 1])
            distortion_model: Which distortion model to use
            k2, k3, k4: Additional fisheye coefficients for OpenCV model
        """
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
        self.k = k
        self.width = width
        self.height = height
        self.pcalib = pcalib
        self.vignette = vignette
        self.distortion_model = distortion_model
        self.k2 = k2
        self.k3 = k3
        self.k4 = k4

        # Cache for undistortion remap maps
        self._map1: Optional[NDArray[np.float32]] = None
        self._map2: Optional[NDArray[np.float32]] = None

        # Cache OpenCV fisheye distortion coefficients array
        self._fisheye_D: Optional[NDArray[np.float64]] = None

    @property
    def K(self) -> NDArray[np.float64]:
        """3x3 camera intrinsic matrix."""
        return np.array([
            [self.fx, 0, self.cx],
            [0, self.fy, self.cy],
            [0, 0, 1]
        ], dtype=np.float64)

    @property
    def K_inv(self) -> NDArray[np.float64]:
        """Inverse of camera intrinsic matrix."""
        return np.array([
            [1.0 / self.fx, 0, -self.cx / self.fx],
            [0, 1.0 / self.fy, -self.cy / self.fy],
            [0, 0, 1]
        ], dtype=np.float64)

    # ------------------------------------------------------------------ #
    #  DSO-style polynomial distortion helpers                            #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _dso_distort_radius(r_u: float, k: float) -> float:
        """Compute distorted radius from undistorted radius (DSO polynomial model).

        Args:
            r_u: Undistorted normalized radius
            k: Distortion coefficient

        Returns:
            Distorted normalized radius
        """
        return r_u * (1.0 + k * r_u ** 2)

    # ------------------------------------------------------------------ #
    #  OpenCV fisheye distortion helpers                                  #
    # ------------------------------------------------------------------ #

    def _get_fisheye_D(self) -> NDArray[np.float64]:
        """Return the OpenCV fisheye distortion coefficients vector."""
        if self._fisheye_D is None:
            self._fisheye_D = np.array([self.k, self.k2, self.k3, self.k4], dtype=np.float64)
        return self._fisheye_D

    def _build_fisheye_remap(self) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        """Build remap maps using OpenCV's fisheye undistortPoints.

        Returns:
            (map_x, map_y) for cv2.remap
        """
        K = self.K

        cols, rows = np.meshgrid(
            np.arange(self.width, dtype=np.float64),
            np.arange(self.height, dtype=np.float64),
        )

        # Shape: (H*W, 1, 2) as required by cv2.fisheye.undistortPoints
        distorted_pts = np.stack([cols.ravel(), rows.ravel()], axis=-1).astype(np.float64)
        distorted_pts = distorted_pts.reshape(-1, 1, 2)

        # undistortPoints maps distorted -> undistorted pixel coordinates
        undistorted_pts = cv2.fisheye.undistortPoints(
            distorted_pts,
            K,
            self._get_fisheye_D(),
            R=None,
            P=K,  # output in the same intrinsic frame
        )  # shape: (H*W, 1, 2)

        undistorted_pts = undistorted_pts.reshape(self.height, self.width, 2).astype(np.float32)

        map_x = undistorted_pts[:, :, 0]
        map_y = undistorted_pts[:, :, 1]
        return map_x, map_y

    # ------------------------------------------------------------------ #
    #  Remap map generation (unified)                                     #
    # ------------------------------------------------------------------ #

    def _ensure_remap(self) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        """Ensure that remap maps are computed and cached.

        Returns:
            (map_x, map_y) where for each output (undistorted) pixel (u, v),
            map_x[v, u], map_y[v, u] give the corresponding source (distorted)
            pixel coordinates to sample from.
        """
        if self._map1 is not None:
            return self._map1, self._map2  # type: ignore[return-value]

        cols, rows = np.meshgrid(
            np.arange(self.width, dtype=np.float64),
            np.arange(self.height, dtype=np.float64),
        )

        if self.distortion_model == DistortionModel.OPENCV_FISHEYE:
            map_x, map_y = self._build_fisheye_remap()
        else:
            # DSO polynomial model (default)
            # Output normalized coordinates (undistorted)
            x_u = (cols - self.cx) / self.fx
            y_u = (rows - self.cy) / self.fy
            r_u = np.sqrt(x_u ** 2 + y_u ** 2)

            # Forward distortion: r_d = r_u * (1 + k * r_u^2)
            # This maps undistorted -> distorted (what cv2.remap needs)
            r_d = r_u * (1.0 + self.k * r_u ** 2)

            scale = np.where(r_u > 1e-10, r_d / r_u, 1.0)
            map_x = (x_u * scale * self.fx + self.cx).astype(np.float32)
            map_y = (y_u * scale * self.fy + self.cy).astype(np.float32)

        self._map1 = map_x
        self._map2 = map_y
        return map_x, map_y

    # ------------------------------------------------------------------ #
    #  Point-level undistortion (for sparse feature use)                  #
    # ------------------------------------------------------------------ #

    def undistort_point(self, uv: NDArray[np.float64]) -> NDArray[np.float64]:
        """Undistort a single 2D point.

        Args:
            uv: 2D point [u, v] in distorted pixel coordinates

        Returns:
            Undistorted 2D point [u, v]
        """
        if self.distortion_model == DistortionModel.OPENCV_FISHEYE:
            K = self.K
            pt = uv.astype(np.float64).reshape(1, 1, 2)
            undistorted = cv2.fisheye.undistortPoints(
                pt, K, self._get_fisheye_D(), R=None, P=K,
            )
            return undistorted[0, 0]

        # DSO polynomial model:
        # The distortion function r_d = r_u * (1 + k * r_u^2) is monotonic for k > 0.
        # To undistort (given distorted r_d, find r_u), we use Newton's method.
        x = (uv[0] - self.cx) / self.fx
        y = (uv[1] - self.cy) / self.fy
        r_d = np.sqrt(x ** 2 + y ** 2)

        if r_d < 1e-10:
            return uv.copy()

        # Newton iteration: solve f(r_u) = r_u * (1 + k * r_u^2) - r_d = 0
        r_u = r_d  # initial guess
        k = self.k
        for _ in range(10):
            f = r_u * (1.0 + k * r_u ** 2) - r_d
            f_prime = 1.0 + 3.0 * k * r_u ** 2
            if abs(f_prime) < 1e-15:
                break
            r_u -= f / f_prime
            if abs(f) < 1e-12:
                break

        r_u = max(r_u, 0.0)
        scale = r_u / r_d if r_d > 1e-10 else 1.0

        u_new = x * scale * self.fx + self.cx
        v_new = y * scale * self.fy + self.cy
        return np.array([u_new, v_new], dtype=np.float64)

    # ------------------------------------------------------------------ #
    #  Image undistortion                                                 #
    # ------------------------------------------------------------------ #

    def undistort_image(
        self,
        image: NDArray[np.uint8],
        apply_photometric: bool = True,
    ) -> NDArray[np.uint8]:
        """Undistort entire image with optional photometric calibration.

        For the TUM equidistant fisheye model, the distortion is:
            r_distorted = r_undistorted * (1 + k * r_undistorted^2)

        For cv2.remap we need the INVERSE mapping: given an undistorted
        output pixel, find the corresponding distorted input pixel.
        This is computed by the forward distortion function.

        Args:
            image: Input distorted grayscale image
            apply_photometric: Whether to apply photometric correction

        Returns:
            Undistorted image
        """
        map_x, map_y = self._ensure_remap()

        undistorted = cv2.remap(
            image,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

        if apply_photometric:
            undistorted = self.apply_photometric_calibration(undistorted)

        return undistorted

    # ------------------------------------------------------------------ #
    #  Photometric calibration                                            #
    # ------------------------------------------------------------------ #

    def apply_photometric_calibration(
        self,
        image: NDArray[np.uint8],
    ) -> NDArray[np.uint8]:
        """Apply photometric calibration to image.

        This includes:
        1. Intensity response correction using pcalib LUT
        2. Vignette correction

        Args:
            image: Input grayscale image [0, 255]

        Returns:
            Calibrated image
        """
        calibrated = image.astype(np.float64)

        # Apply pcalib (intensity response correction)
        if self.pcalib is not None:
            # pcalib maps input intensity -> corrected intensity.
            # Use cv2.LUT which safely handles uint8 -> float64 lookup
            # without out-of-range indexing issues.
            if self.pcalib.dtype != np.uint8:
                # Build a uint8 LUT by clipping and rounding to [0, 255]
                pcalib_8u = np.clip(np.round(self.pcalib), 0, 255).astype(np.uint8)
                calibrated = cv2.LUT(image, pcalib_8u).astype(np.float64)
            else:
                calibrated = cv2.LUT(image, self.pcalib).astype(np.float64)

        # Apply vignette correction
        if self.vignette is not None:
            if self.vignette.shape != calibrated.shape:
                vignette_resized = cv2.resize(
                    self.vignette,
                    (self.width, self.height),
                    interpolation=cv2.INTER_LINEAR,
                )
            else:
                vignette_resized = self.vignette

            # Avoid division by very small values
            vignette_safe = np.where(vignette_resized > 0.01, vignette_resized, 0.01)
            calibrated = calibrated / vignette_safe

        # Normalize to [0, 255] and convert back to uint8
        calibrated = np.clip(calibrated, 0, 255).astype(np.uint8)
        return calibrated

    # ------------------------------------------------------------------ #
    #  3D <-> 2D projection helpers                                      #
    # ------------------------------------------------------------------ #

    def project_point(self, point_3d: NDArray[np.float64]) -> NDArray[np.float64]:
        """Project a 3D point to image plane (undistorted).

        Args:
            point_3d: 3D point [X, Y, Z] in camera coordinates

        Returns:
            2D pixel coordinates [u, v]
        """
        if point_3d[2] <= 0:
            return np.array([-1.0, -1.0], dtype=np.float64)  # Behind camera

        x = point_3d[0] / point_3d[2]
        y = point_3d[1] / point_3d[2]

        u = x * self.fx + self.cx
        v = y * self.fy + self.cy

        return np.array([u, v], dtype=np.float64)

    def unproject_point(
        self,
        uv: NDArray[np.float64],
        depth: float = 1.0,
    ) -> NDArray[np.float64]:
        """Unproject a 2D pixel to 3D ray (undistorted model).

        Args:
            uv: 2D pixel coordinates [u, v]
            depth: Assumed depth for the point

        Returns:
            3D point [X, Y, Z] in camera coordinates
        """
        x = (uv[0] - self.cx) / self.fx
        y = (uv[1] - self.cy) / self.fy

        return np.array([x * depth, y * depth, depth], dtype=np.float64)

    def unproject_ray(self, uv: NDArray[np.float64]) -> NDArray[np.float64]:
        """Get unnormalized 3D ray direction from pixel.

        Args:
            uv: 2D pixel coordinates [u, v]

        Returns:
            Unit ray direction [dx, dy, dz]
        """
        x = (uv[0] - self.cx) / self.fx
        y = (uv[1] - self.cy) / self.fy

        ray = np.array([x, y, 1.0], dtype=np.float64)
        norm = np.linalg.norm(ray)
        if norm > 1e-10:
            ray /= norm

        return ray

    # ------------------------------------------------------------------ #
    #  Factory                                                            #
    # ------------------------------------------------------------------ #

    @classmethod
    def from_tum_sequence(
        cls,
        sequence,
        width: int = 640,
        height: int = 480,
        distortion_model: DistortionModel = DistortionModel.DSO_POLYNOMIAL,
    ) -> "CameraModel":
        """Create CameraModel from TUMSequence.

        Args:
            sequence: TUMSequence instance
            width: Output width
            height: Output height
            distortion_model: Which distortion model to use

        Returns:
            CameraModel instance
        """
        params = sequence.camera_params
        fx = params["fx_norm"] * width
        fy = params["fy_norm"] * height
        cx = params["cx_norm"] * width
        cy = params["cy_norm"] * height

        return cls(
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            k=params["k"],
            width=width,
            height=height,
            pcalib=sequence.pcalib,
            vignette=sequence.vignette,
            distortion_model=distortion_model,
        )
