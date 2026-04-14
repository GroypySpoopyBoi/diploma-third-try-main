"""3D visualization with occupancy grid obstacles.

Displays:
- Camera trajectory (gradient-colored line)
- Map points (sparse point cloud)
- Occupancy grid cells (colored cubes by density = obstacle signal)
- Camera frustums for recent poses
"""

from __future__ import annotations

import numpy as np
import pyqtgraph.opengl as gl
from PyQt6 import QtWidgets
from numpy.typing import NDArray
from PyQt6.QtCore import Qt, QTimer


class Visualization3D(QtWidgets.QWidget):
    """3D visualization with voxel grid obstacle display."""

    def __init__(
        self,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)

        self._trajectory_points: list[NDArray[np.float64]] = []
        self._map_points: NDArray[np.float64] | None = None
        self._current_camera_pose: NDArray[np.float64] | None = None
        self._camera_frustums: list[gl.GLLinePlotItem] = []
        self._voxel_scatter_item: gl.GLScatterPlotItem | None = None
        self._voxel_count: int = 0

        # Layout
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.gl_view = gl.GLViewWidget()
        self.gl_view.setBackgroundColor((30, 30, 30, 255))
        self.gl_view.setCameraPosition(distance=10, elevation=30, azimuth=0)
        layout.addWidget(self.gl_view)

        # Grid floor
        grid = gl.GLGridItem()
        grid.setSize(x=20, y=20, z=20)
        grid.setSpacing(x=1, y=1, z=1)
        self.gl_view.addItem(grid)

        # Axes
        axes = gl.GLAxisItem()
        axes.setSize(x=2, y=2, z=2)
        self.gl_view.addItem(axes)

        # Trajectory line
        self._trajectory_item = gl.GLLinePlotItem(
            pos=np.zeros((0, 3), dtype=np.float32),
            color=(0, 1, 0, 1), width=2, antialias=True,
        )
        self.gl_view.addItem(self._trajectory_item)

        # Map points
        self._map_points_item = gl.GLScatterPlotItem(
            pos=np.zeros((0, 3), dtype=np.float32),
            size=1.5, color=(1, 1, 1, 0.6), pxMode=True,
        )
        self.gl_view.addItem(self._map_points_item)

        # FPS label
        self._fps_label = QtWidgets.QLabel("FPS: 0 | Points: 0 | Cells: 0")
        self._fps_label.setStyleSheet(
            "color: white; background: rgba(0,0,0,0.5); padding: 4px;"
        )
        layout.addWidget(self._fps_label)

        self._update_timer = QTimer(self)
        self._update_timer.timeout.connect(self._on_update)
        self._update_timer.start(100)

        self.setWindowTitle("3D Map — Monocular SLAM")
        self.resize(800, 600)

    # ------------------------------------------------------------------ #
    #  Public API
    # ------------------------------------------------------------------ #

    def update_trajectory(self, trajectory: list[NDArray[np.float64]]) -> None:
        """Update trajectory display with gradient-colored line.

        Poses are world-to-camera SE(3): X_cam = R @ X_world + t.
        Camera position in world coords: X_cam_world = -R^T @ t.
        """
        self._trajectory_points = []
        for T in trajectory:
            R = T[:3, :3]
            t = T[:3, 3]
            # Camera position in world coordinates
            cam_pos = -(R.T @ t)
            self._trajectory_points.append(cam_pos.copy())

        if len(self._trajectory_points) > 1:
            positions = np.array(self._trajectory_points, dtype=np.float32)
            n = len(positions)
            colors = np.zeros((n, 4), dtype=np.float32)
            for i in range(n):
                t = i / max(n - 1, 1)
                # Green → Yellow → Red
                if t < 0.5:
                    s = t / 0.5
                    colors[i] = [s, 1.0, 0.0, 1.0]
                else:
                    s = (t - 0.5) / 0.5
                    colors[i] = [1.0, 1.0 - s, 0.0, 1.0]

            self._trajectory_item.setData(pos=positions, color=colors, width=2)

        # Camera frustums for recent poses (limit to 3 for performance)
        n_frustums = min(3, len(trajectory))
        if n_frustums > 0:
            self._update_camera_frustums(trajectory[-n_frustums:])

        self.auto_view()

    def update_map_points(self, points: NDArray[np.float64]) -> None:
        """Update sparse map points display."""
        if len(points) == 0:
            self._map_points_item.setData(pos=np.zeros((0, 3), dtype=np.float32))
            self._map_points = None
            return

        max_display = 10000
        if len(points) > max_display:
            step = max(1, len(points) // max_display)
            points = points[::step]

        positions = points.astype(np.float32)
        colors = np.ones((len(positions), 4), dtype=np.float32) * [1, 1, 1, 0.5]

        self._map_points_item.setData(
            pos=positions, size=1.5, color=colors, pxMode=True,
        )
        self._map_points = points

    def update_voxel_grid(
        self,
        cell_centers: NDArray[np.float64],
        densities: NDArray[np.int64],
        cell_size: float = 0.5,
    ) -> None:
        """Update voxel grid obstacle display using efficient scatter plot.

        Cells are colored by density:
        - Low (3-5 pts):    green (free space with some points)
        - Medium (6-15 pts): yellow (potential obstacle)
        - High (16+ pts):    red (likely obstacle)
        """
        # Remove old voxel scatter item
        if hasattr(self, '_voxel_scatter_item') and self._voxel_scatter_item is not None:
            try:
                self.gl_view.removeItem(self._voxel_scatter_item)
            except Exception:
                pass

        if len(cell_centers) == 0:
            self._voxel_scatter_item = None
            self._voxel_count = 0
            return

        # Limit displayed cells for performance
        max_cells = 2000
        if len(cell_centers) > max_cells:
            order = np.argsort(-densities)[:max_cells]
            cell_centers = cell_centers[order]
            densities = densities[order]

        # Use a single GLScatterPlotItem instead of thousands of mesh items
        positions = cell_centers.astype(np.float32)
        n = len(positions)
        sizes = np.ones(n, dtype=np.float32) * cell_size * 1.5

        # Vectorized color computation by density
        colors = np.zeros((n, 4), dtype=np.float32)
        d = densities.astype(np.int64)

        # Low density (3-5): green
        mask_low = d < 6
        colors[mask_low] = [0.4, 0.9, 0.4, 0.5]

        # Medium density (6-14): yellow
        mask_med = (d >= 6) & (d < 15)
        colors[mask_med] = [1.0, 1.0, 0.0, 0.7]

        # High density (15-29): orange
        mask_high = (d >= 15) & (d < 30)
        colors[mask_high] = [1.0, 0.6, 0.0, 0.8]

        # Very high density (30+): red
        mask_very = d >= 30
        colors[mask_very] = [1.0, 0.0, 0.0, 0.9]

        self._voxel_scatter_item = gl.GLScatterPlotItem(
            pos=positions,
            size=sizes,
            color=colors,
            pxMode=False,
        )
        self.gl_view.addItem(self._voxel_scatter_item)
        self._voxel_count = n

    def update_current_pose(self, pose: NDArray[np.float64]) -> None:
        self._current_camera_pose = pose.copy()

    def set_fps(self, fps: float) -> None:
        n_pts = len(self._map_points) if self._map_points is not None else 0
        self._fps_label.setText(
            f"FPS: {fps:.1f} | Points: {n_pts} | Voxel cells: {self._voxel_count}"
        )

    def auto_view(self) -> None:
        """Adjust camera to show all data."""
        all_points = []

        if self._trajectory_points:
            all_points.extend(self._trajectory_points)

        if self._map_points is not None:
            all_points.extend(self._map_points.tolist())

        if not all_points:
            return

        points = np.array(all_points, dtype=np.float64)
        center = points.mean(axis=0)
        extent = points.ptp(axis=0).max()

        distance = max(extent * 2.5, 5.0)
        self.gl_view.setCameraPosition(
            distance=distance,
            elevation=30,
            azimuth=0,
        )

    def reset(self) -> None:
        """Reset all visualization."""
        self._trajectory_points.clear()
        self._map_points = None
        self._current_camera_pose = None

        self._trajectory_item.setData(pos=np.zeros((0, 3), dtype=np.float32))
        self._map_points_item.setData(pos=np.zeros((0, 3), dtype=np.float32))

        # Remove voxel scatter
        if hasattr(self, '_voxel_scatter_item') and self._voxel_scatter_item is not None:
            try:
                self.gl_view.removeItem(self._voxel_scatter_item)
            except Exception:
                pass
            self._voxel_scatter_item = None
            self._voxel_count = 0

        for frustum in self._camera_frustums:
            try:
                self.gl_view.removeItem(frustum)
            except Exception:
                pass
        self._camera_frustums.clear()

    # ------------------------------------------------------------------ #
    #  Internal helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _density_color(density: int) -> tuple[float, float, float, float]:
        """Color a voxel cell by point density."""
        if density < 3:
            return (0.2, 0.8, 0.2, 0.3)
        elif density < 6:
            return (0.4, 0.9, 0.4, 0.5)
        elif density < 15:
            return (1.0, 1.0, 0.0, 0.7)
        elif density < 30:
            return (1.0, 0.6, 0.0, 0.8)
        else:
            return (1.0, 0.0, 0.0, 0.9)

    def _update_camera_frustums(
        self,
        recent_poses: list[NDArray[np.float64]],
    ) -> None:
        for frustum in self._camera_frustums:
            try:
                self.gl_view.removeItem(frustum)
            except Exception:
                pass
        self._camera_frustums.clear()

        for pose in recent_poses:
            frustum = self._create_frustum(pose)
            self.gl_view.addItem(frustum)
            self._camera_frustums.append(frustum)

    @staticmethod
    def _create_frustum(
        pose: NDArray[np.float64],
        scale: float = 0.4,
    ) -> gl.GLLinePlotItem:
        """Camera frustum wireframe.

        ``pose`` is world-to-camera SE(3).  Frustum vertices are defined in
        camera-local coordinates, so we need the inverse (camera-to-world):
            X_world = R^T @ X_cam_local  +  (-R^T @ t)
        """
        # Inverse of world-to-camera: camera-to-world
        R_T = pose[:3, :3].T          # rotation inverse (transpose)
        t_inv = -(R_T @ pose[:3, 3])  # translated origin in world coords

        vertices = np.array([
            [0, 0, 0],
            [-scale * 0.5, -scale * 0.375, scale],
            [scale * 0.5, -scale * 0.375, scale],
            [scale * 0.5, scale * 0.375, scale],
            [-scale * 0.5, scale * 0.375, scale],
        ], dtype=np.float32)

        vertices_world = (R_T @ vertices.T + t_inv.reshape(3, 1)).T

        edges = [
            (0, 1), (0, 2), (0, 3), (0, 4),
            (1, 2), (2, 3), (3, 4), (4, 1),
        ]
        lines = []
        for i, j in edges:
            lines.append(vertices_world[i])
            lines.append(vertices_world[j])

        return gl.GLLinePlotItem(
            pos=np.array(lines, dtype=np.float32),
            color=(0, 0.8, 0, 0.7),
            width=1, antialias=True, mode="lines",
        )

    def _on_update(self) -> None:
        pass  # Periodic hook for custom updates
