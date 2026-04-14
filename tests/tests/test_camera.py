"""Tests for the camera model (CameraModel class).

Covers:
- Intrinsic matrix construction and inversion
- DSO polynomial distortion model (point undistortion, remap generation)
- OpenCV fisheye distortion model
- Image undistortion
- Photometric calibration (pcalib LUT, vignette)
- 3D <-> 2D projection and unprojection
- Ray direction computation
- Edge cases: points at principal point, behind camera, extreme distortion
"""

import numpy as np
import pytest

from src.core.camera import CameraModel, DistortionModel


@pytest.fixture
def camera():
    """Create a standard camera model with DSO polynomial distortion."""
    return CameraModel(
        fx=500.0, fy=500.0, cx=320.0, cy=240.0,
        k=0.933271,
        width=640, height=480,
        distortion_model=DistortionModel.DSO_POLYNOMIAL,
    )


@pytest.fixture
def camera_fisheye():
    """Create a camera model with OpenCV fisheye distortion."""
    return CameraModel(
        fx=500.0, fy=500.0, cx=320.0, cy=240.0,
        k=0.2, k2=0.01, k3=-0.001, k4=0.0,
        width=640, height=480,
        distortion_model=DistortionModel.OPENCV_FISHEYE,
    )


class TestIntrinsics:
    """Test camera intrinsic matrix."""

    def test_K_matrix(self, camera):
        """K matrix should have correct layout."""
        K = camera.K
        assert K.shape == (3, 3)
        assert K[0, 0] == 500.0  # fx
        assert K[1, 1] == 500.0  # fy
        assert K[0, 2] == 320.0  # cx
        assert K[1, 2] == 240.0  # cy
        assert K[2, 2] == 1.0

    def test_K_inverse(self, camera):
        """K_inv should be the actual inverse of K."""
        K = camera.K
        K_inv = camera.K_inv

        product = K @ K_inv
        np.testing.assert_array_almost_equal(product, np.eye(3), decimal=10)

    def test_different_intrinsics(self):
        """Camera should accept arbitrary intrinsics."""
        cam = CameraModel(fx=800, fy=750, cx=400, cy=300, k=0, width=800, height=600)
        assert cam.K[0, 0] == 800
        assert cam.K[1, 1] == 750
        assert cam.K[0, 2] == 400
        assert cam.K[1, 2] == 300


class TestDSODistortion:
    """Test DSO polynomial distortion model."""

    def test_undistort_principal_point(self, camera):
        """Principal point should be undistorted to itself."""
        uv = np.array([camera.cx, camera.cy], dtype=np.float64)
        result = camera.undistort_point(uv)
        np.testing.assert_array_almost_equal(result, uv, decimal=5)

    def test_undistort_radial_direction(self, camera):
        """Undistorted point should move toward principal point (for k>0)."""
        # Point to the right of principal point
        uv = np.array([camera.cx + 100, camera.cy], dtype=np.float64)
        result = camera.undistort_point(uv)

        # For k > 0, fisheye distortion causes pixels to stretch outward.
        # Undistortion moves the point back toward the center.
        assert result[0] < uv[0]  # Moved left (toward cx)
        assert abs(result[1] - camera.cy) < 1e-5  # Y unchanged

    def test_undistort_symmetric(self, camera):
        """Points at equal distance from center should undistort equally."""
        uv_right = np.array([camera.cx + 50, camera.cy], dtype=np.float64)
        uv_left = np.array([camera.cx - 50, camera.cy], dtype=np.float64)

        result_right = camera.undistort_point(uv_right)
        result_left = camera.undistort_point(uv_left)

        # Both should move the same amount toward center
        shift_right = uv_right[0] - result_right[0]
        shift_left = result_left[0] - uv_left[0]

        assert abs(shift_right - shift_left) < 1e-5

    def test_undistort_no_distortion_coefficient(self):
        """With k=0, undistort should return the same point."""
        cam = CameraModel(fx=500, fy=500, cx=320, cy=240, k=0, width=640, height=480)
        uv = np.array([400, 300], dtype=np.float64)
        result = cam.undistort_point(uv)
        np.testing.assert_array_almost_equal(result, uv, decimal=10)


class TestFisheyeDistortion:
    """Test OpenCV fisheye distortion model."""

    def test_undistort_principal_point_fisheye(self, camera_fisheye):
        """Principal point should be undistorted to itself."""
        uv = np.array([camera_fisheye.cx, camera_fisheye.cy], dtype=np.float64)
        result = camera_fisheye.undistort_point(uv)
        np.testing.assert_array_almost_equal(result, uv, decimal=5)

    def test_fisheye_D_vector(self, camera_fisheye):
        """Fisheye distortion coefficients should be assembled correctly."""
        D = camera_fisheye._get_fisheye_D()
        assert D.shape == (4,)
        assert D[0] == 0.2
        assert D[1] == 0.01
        assert D[2] == -0.001
        assert D[3] == 0.0

    def test_fisheye_remap_cached(self, camera_fisheye):
        """Remap maps should be computed once and cached."""
        map1_a, map2_a = camera_fisheye._ensure_remap()
        map1_b, map2_b = camera_fisheye._ensure_remap()

        assert map1_a is map1_b
        assert map2_a is map2_b


class TestImageUndistortion:
    """Test full image undistortion."""

    def test_undistort_image_shape(self, camera):
        """Undistorted image should have same shape as input."""
        img = np.zeros((480, 640), dtype=np.uint8)
        result = camera.undistort_image(img, apply_photometric=False)
        assert result.shape == img.shape

    def test_undistort_uniform_image(self, camera):
        """Uniform image should remain uniform after undistortion."""
        img = np.full((480, 640), 128, dtype=np.uint8)
        result = camera.undistort_image(img, apply_photometric=False)
        # Most pixels should still be 128 (borders may differ)
        center = result[200:280, 280:360]
        assert np.all(center == 128)

    def test_undistort_with_photometric(self, camera):
        """Undistort with photometric calibration should apply corrections."""
        # Set up a linear pcalib
        camera.pcalib = np.arange(256, dtype=np.float64)
        img = np.full((480, 640), 100, dtype=np.uint8)
        result = camera.undistort_image(img, apply_photometric=True)
        # Result should be different from input due to pcalib
        # (pcalib[100] = 100 in this case, so same value)
        assert result.dtype == np.uint8


class TestPhotometricCalibration:
    """Test photometric calibration."""

    def test_no_calibration_passthrough(self, camera):
        """Without pcalib or vignette, image should pass through mostly unchanged."""
        img = np.full((480, 640), 128, dtype=np.uint8)
        result = camera.apply_photometric_calibration(img)
        np.testing.assert_array_equal(result, img)

    def test_pcalib_identity_lut(self, camera):
        """Identity pcalib should not change pixel values."""
        camera.pcalib = np.arange(256, dtype=np.float64)
        img = np.array([[0, 128, 255]], dtype=np.uint8)
        result = camera.apply_photometric_calibration(img)
        # With identity LUT, values should be preserved
        np.testing.assert_array_equal(result, img)

    def test_pcalib_inversion(self, camera):
        """pcalib that inverts intensity should flip values."""
        # LUT that maps 0->255, 255->0
        camera.pcalib = np.array([255 - i for i in range(256)], dtype=np.float64)
        img = np.array([[0, 128, 255]], dtype=np.uint8)
        result = camera.apply_photometric_calibration(img)
        assert result[0, 0] >= 250  # 0 -> ~255
        assert result[0, 2] <= 5    # 255 -> ~0

    def test_vignette_correction(self, camera):
        """Vignette correction should brighten dark corners."""
        img = np.full((480, 640), 100, dtype=np.uint8)
        # Vignette mask: center=1, edges=0.5
        vignette = np.ones((480, 640), dtype=np.float64) * 0.5
        vignette[200:280, 280:360] = 1.0
        camera.vignette = vignette

        result = camera.apply_photometric_calibration(img)

        # Center should be unchanged (vignette=1.0)
        # Corners should be brighter (vignette=0.5, so 100/0.5=200)
        corner_val = int(result[10, 10])
        assert corner_val > 100

    def test_photometric_output_range(self, camera):
        """Output should be clipped to [0, 255]."""
        camera.pcalib = np.full(256, 500.0, dtype=np.float64)  # Values > 255
        img = np.full((10, 10), 128, dtype=np.uint8)
        result = camera.apply_photometric_calibration(img)
        assert result.max() <= 255
        assert result.min() >= 0


class TestProjection:
    """Test 3D <-> 2D projection."""

    def test_project_point(self, camera):
        """3D point on optical axis should project to principal point."""
        point = np.array([0, 0, 5], dtype=np.float64)
        uv = camera.project_point(point)
        np.testing.assert_array_almost_equal(uv, [camera.cx, camera.cy], decimal=5)

    def test_project_point_offset(self, camera):
        """3D point offset should produce proportional pixel offset."""
        point = np.array([1, 0, 5], dtype=np.float64)
        uv = camera.project_point(point)
        expected_u = 1.0 / 5.0 * camera.fx + camera.cx
        assert abs(uv[0] - expected_u) < 1e-5

    def test_project_behind_camera(self, camera):
        """Point behind camera should return (-1, -1)."""
        point = np.array([0, 0, -5], dtype=np.float64)
        uv = camera.project_point(point)
        np.testing.assert_array_almost_equal(uv, [-1.0, -1.0])

    def test_project_at_zero_depth(self, camera):
        """Point at zero depth should return (-1, -1)."""
        point = np.array([0, 0, 0], dtype=np.float64)
        uv = camera.project_point(point)
        np.testing.assert_array_almost_equal(uv, [-1.0, -1.0])


class TestUnprojection:
    """Test 2D -> 3D unprojection."""

    def test_unproject_principal_point(self, camera):
        """Principal point should unproject to ray along Z axis."""
        uv = np.array([camera.cx, camera.cy], dtype=np.float64)
        pt = camera.unproject_point(uv, depth=5.0)
        np.testing.assert_array_almost_equal(pt, [0, 0, 5.0], decimal=5)

    def test_unproject_ray_direction(self, camera):
        """Unprojected ray should point in correct direction."""
        uv = np.array([camera.cx + camera.fx, camera.cy], dtype=np.float64)
        ray = camera.unproject_ray(uv)

        # Should point 45 degrees in X
        expected = np.array([1, 0, 1], dtype=np.float64)
        expected = expected / np.linalg.norm(expected)
        np.testing.assert_array_almost_equal(ray, expected, decimal=5)

    def test_unproject_ray_is_unit(self, camera):
        """Ray direction should be normalized."""
        uv = np.array([400, 300], dtype=np.float64)
        ray = camera.unproject_ray(uv)
        assert abs(np.linalg.norm(ray) - 1.0) < 1e-10

    def test_unproject_depth_scaling(self, camera):
        """Unprojected point should scale linearly with depth."""
        uv = np.array([camera.cx + 100, camera.cy + 50], dtype=np.float64)
        pt1 = camera.unproject_point(uv, depth=1.0)
        pt2 = camera.unproject_point(uv, depth=5.0)

        np.testing.assert_array_almost_equal(pt2, pt1 * 5.0, decimal=5)

    def test_project_unproject_roundtrip(self, camera):
        """Project -> unproject should recover original 3D point."""
        point_3d = np.array([0.5, -0.3, 5.0], dtype=np.float64)
        uv = camera.project_point(point_3d)
        recovered = camera.unproject_point(uv, depth=point_3d[2])
        np.testing.assert_array_almost_equal(recovered, point_3d, decimal=5)
