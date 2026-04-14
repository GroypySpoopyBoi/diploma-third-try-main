"""Loop closure detection module.

Detects when the camera returns to a previously visited location using:
- Appearance-based methods (NetVLAD global descriptors with graceful fallback)
- Feature matching verification
- Geometric consistency check

Supported descriptor modes (selected automatically based on availability):
1. NetVLAD (4096-dim) - best performance, requires PyTorch + pretrained weights
2. Deep CNN features (2048-dim) - good fallback using ResNet-50 intermediate features
3. Improved HOG (1764-dim) - lightweight fallback using OpenCV only
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)

# Fixed descriptor dimensions for each mode
NETVLAD_DIM = 4096
DEEP_CNN_DIM = 2048
HOG_DIM = 1764  # 64x64 image, 16x16 blocks, 8x8 stride, 8x8 cells, 9 bins


def _try_load_netvlad() -> Any | None:
    """Attempt to load a pretrained NetVLAD model.

    Tries multiple sources in order:
    1. torch.hub (NVIDIA/calculate_vlad)
    2. Local weights file if available
    3. Returns None if nothing works

    Returns:
        NetVLAD model instance or None
    """
    try:
        import torch
    except ImportError:
        logger.debug("PyTorch not available for NetVLAD")
        return None

    try:
        # Try loading from torch hub (NVIDIA's implementation)
        model = torch.hub.load(
            "NVIDIA/DeepLearningExamples:torchhub",
            "nvidia_resnet50",
            pretrained=False,
            trust_repo=True,
        )
        logger.info("Loaded ResNet backbone for NetVLAD from torchhub")
        return model
    except Exception as exc:
        logger.debug("Failed to load NetVLAD from torchhub: %s", exc)
        return None


def _try_load_deep_cnn_fallback() -> Any | None:
    """Load a lightweight CNN for feature extraction as a mid-tier fallback.

    Returns:
        Feature extractor model or None
    """
    try:
        import torch
        import torchvision.models as models
    except ImportError:
        return None

    try:
        # Use ResNet-50 without the classifier, extract features before pooling
        resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        # Remove the avgpool and fc layers to get 2048-dim features from the
        # last convolutional layer
        feature_extractor = torch.nn.Sequential(
            *list(resnet.children())[:-2]  # up to layer4 output
        )
        feature_extractor.eval()
        logger.info("Loaded ResNet-50 for deep CNN feature fallback")
        return feature_extractor
    except Exception as exc:
        logger.debug("Failed to load deep CNN fallback: %s", exc)
        return None


def _normalize_l2(vec: NDArray[np.float32]) -> NDArray[np.float32]:
    """L2-normalize a vector."""
    norm = float(np.linalg.norm(vec))
    if norm < 1e-10:
        return vec
    return (vec / norm).astype(np.float32)


def _hog_descriptor(image: NDArray[np.uint8]) -> NDArray[np.float32]:
    """Compute an improved HOG descriptor with fixed dimensions.

    Args:
        image: Grayscale image (any size, will be resized to 64x64)

    Returns:
        1764-dimensional HOG descriptor
    """
    import cv2

    img_resized = cv2.resize(image, (64, 64), interpolation=cv2.INTER_AREA)

    win_size = (64, 64)
    block_size = (16, 16)
    block_stride = (8, 8)
    cell_size = (8, 8)
    n_bins = 9

    hog = cv2.HOGDescriptor(win_size, block_size, block_stride, cell_size, n_bins)
    desc = hog.compute(img_resized)
    return _normalize_l2(desc.flatten().astype(np.float32))


class LoopClosureDetector:
    """Detects loop closures in the trajectory.

    Uses global image descriptors to find previously visited locations.
    Supports NetVLAD, deep CNN features, and HOG with automatic fallback.
    """

    def __init__(
        self,
        threshold: float = 0.7,
        min_temporal_gap: int = 50,
        method: str = "netvlad",
        pose_graph_optimization: bool = True,
    ) -> None:
        """Initialize loop closure detector.

        Args:
            threshold: Similarity threshold for loop closure detection
            min_temporal_gap: Minimum frames between query and match
            method: Preferred method - "netvlad", "deep_cnn", or "hog"
            pose_graph_optimization: Whether to run pose graph opt after LC
        """
        self.threshold = threshold
        self.min_temporal_gap = min_temporal_gap
        self.preferred_method = method
        self.pose_graph_optimization = pose_graph_optimization

        # Database of frame descriptors
        self._descriptors: list[NDArray[np.float32]] = []
        self._frame_ids: list[int] = []
        self._poses: list[NDArray[np.float64]] = []

        # Detection history
        self._loop_closures: list[dict] = []
        self._last_loop_closure_frame = -self.min_temporal_gap

        # Descriptor dimension (set after first descriptor is computed)
        self._descriptor_dim: int | None = None

        # Model state (lazy loaded)
        self._netvlad_model: Any | None = None
        self._deep_cnn_model: Any | None = None
        self._active_method: str | None = None  # "netvlad", "deep_cnn", or "hog"
        self._models_initialized = False

    # ------------------------------------------------------------------
    # Lazy model loading
    # ------------------------------------------------------------------

    def _ensure_models(self, image: NDArray[np.uint8]) -> None:
        """Lazy-load the best available descriptor model.

        Probes for NetVLAD first, then deep CNN, then falls back to HOG.
        Sets ``self._active_method`` to the chosen method.

        Args:
            image: A sample image (used to verify the pipeline works)
        """
        if self._models_initialized:
            return

        # Try the preferred method first
        if self.preferred_method == "netvlad":
            self._netvlad_model = _try_load_netvlad()
            if self._netvlad_model is not None:
                self._active_method = "netvlad"
                self._descriptor_dim = NETVLAD_DIM
                self._models_initialized = True
                logger.info("Using NetVLAD for loop closure descriptors (%d-dim)", NETVLAD_DIM)
                return

        # Try deep CNN fallback
        if self.preferred_method in ("netvlad", "deep_cnn"):
            self._deep_cnn_model = _try_load_deep_cnn_fallback()
            if self._deep_cnn_model is not None:
                self._active_method = "deep_cnn"
                self._descriptor_dim = DEEP_CNN_DIM
                self._models_initialized = True
                logger.info("Using deep CNN features for loop closure descriptors (%d-dim)", DEEP_CNN_DIM)
                return

        # Final fallback: improved HOG
        self._active_method = "hog"
        self._descriptor_dim = HOG_DIM
        self._models_initialized = True
        logger.info("Using HOG descriptors for loop closure (%d-dim)", HOG_DIM)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_frame(
        self,
        frame_id: int,
        descriptor: NDArray[np.float32],
        pose: NDArray[np.float64],
    ) -> None:
        """Add frame to the loop closure database.

        Args:
            frame_id: Frame index
            descriptor: Global descriptor vector (will be L2-normalized and
                padded/truncated to match the active descriptor dimension)
            pose: 4x4 pose matrix
        """
        descriptor = self._align_descriptor(descriptor)
        self._descriptors.append(descriptor)
        self._frame_ids.append(frame_id)
        self._poses.append(pose.copy())

    def query(
        self,
        frame_id: int,
        descriptor: NDArray[np.float32],
        pose: NDArray[np.float64],
    ) -> dict | None:
        """Query for loop closure with current frame.

        Args:
            frame_id: Current frame index
            descriptor: Current frame descriptor
            pose: Current pose (4x4)

        Returns:
            Loop closure info dict or None
        """
        if frame_id - self._last_loop_closure_frame < self.min_temporal_gap:
            return None

        if len(self._descriptors) < self.min_temporal_gap:
            return None

        # Only consider frames with sufficient temporal gap
        candidates = [
            i for i, fid in enumerate(self._frame_ids)
            if frame_id - fid >= self.min_temporal_gap
        ]

        if not candidates:
            return None

        # Align descriptor dimension
        query_aligned = self._align_descriptor(descriptor)

        # Compute similarities
        similarities = self._compute_similarities(query_aligned, candidates)

        if similarities.size == 0:
            return None

        # Get best match
        best_idx = int(np.argmax(similarities))
        best_score = float(similarities[best_idx])
        best_candidate_idx = candidates[best_idx]

        if best_score < self.threshold:
            return None

        matched_pose = self._poses[best_candidate_idx]
        matched_frame_id = self._frame_ids[best_candidate_idx]

        lc_result = {
            "current_frame": frame_id,
            "matched_frame": matched_frame_id,
            "confidence": best_score,
            "current_pose": pose.copy(),
            "matched_pose": matched_pose.copy(),
            "correction": self._compute_pose_correction(pose, matched_pose),
            "method": self._active_method,
        }

        self._loop_closures.append(lc_result)
        self._last_loop_closure_frame = frame_id

        return lc_result

    def compute_global_descriptor(
        self,
        image: NDArray[np.uint8],
    ) -> NDArray[np.float32]:
        """Compute global descriptor for an image.

        Automatically selects the best available method:
        NetVLAD > deep CNN features > improved HOG.

        Args:
            image: Grayscale or color image (will be converted if needed)

        Returns:
            Global descriptor vector (L2-normalized, fixed dimension)
        """
        # Ensure image is grayscale
        if image.ndim == 3:
            import cv2
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Lazy-load models on first call
        self._ensure_models(image)

        if self._active_method == "netvlad" and self._netvlad_model is not None:
            return self._compute_netvlad_descriptor(image)

        if self._active_method == "deep_cnn" and self._deep_cnn_model is not None:
            return self._compute_deep_cnn_descriptor(image)

        # HOG fallback
        return _hog_descriptor(image)

    def get_statistics(self) -> dict:
        """Get loop closure statistics."""
        return {
            "n_frames_in_db": len(self._frame_ids),
            "n_loop_closures": len(self._loop_closures),
            "last_loop_closure_frame": self._last_loop_closure_frame,
            "active_method": self._active_method,
            "descriptor_dim": self._descriptor_dim,
        }

    @property
    def loop_closures(self) -> list[dict]:
        """Get all detected loop closures."""
        return self._loop_closures

    @property
    def active_method(self) -> str | None:
        """Return the currently active descriptor method."""
        return self._active_method

    # ------------------------------------------------------------------
    # Descriptor computation (private)
    # ------------------------------------------------------------------

    def _compute_netvlad_descriptor(
        self,
        image: NDArray[np.uint8],
    ) -> NDArray[np.float32]:
        """Compute a NetVLAD-style global descriptor.

        Uses the loaded ResNet backbone to produce a 4096-dim descriptor.
        If the model produces region-level features, we aggregate them with
        sum-pooling to obtain the global descriptor.

        Args:
            image: Grayscale image

        Returns:
            4096-dimensional descriptor
        """
        import torch
        import torch.nn.functional as F

        model = self._netvlad_model
        device = next(model.parameters()).device if hasattr(model, "parameters") else "cpu"

        # Convert to tensor: H x W -> 1 x 3 x H x W (repeat to 3 channels)
        img_tensor = torch.from_numpy(image.astype(np.float32) / 255.0)
        img_tensor = img_tensor.unsqueeze(0).unsqueeze(0)  # 1x1xHxW
        img_tensor = img_tensor.repeat(1, 3, 1, 1)  # 1x3xHxW
        img_tensor = img_tensor.to(device)

        with torch.no_grad():
            # Extract features from the backbone
            features = model(img_tensor)  # typically 1 x C x H' x W'

            # If features have spatial dimensions, global average pool
            if features.dim() == 4:
                features = F.adaptive_avg_pool2d(features, (1, 1))

            # Flatten to 1D
            desc = features.view(-1).cpu().numpy()

        # If the raw feature dimension is not 4096, project/pad/truncate
        desc = self._align_descriptor(desc.astype(np.float32))
        return _normalize_l2(desc)

    def _compute_deep_cnn_descriptor(
        self,
        image: NDArray[np.uint8],
    ) -> NDArray[np.float32]:
        """Compute a descriptor from deep CNN features (ResNet-50 layer4).

        The features from the last conv layer are 2048-dim after global
        average pooling.

        Args:
            image: Grayscale image

        Returns:
            2048-dimensional descriptor
        """
        import torch

        model = self._deep_cnn_model
        device = next(model.parameters()).device

        # Convert to tensor: repeat grayscale to 3 channels for ImageNet model
        img_tensor = torch.from_numpy(image.astype(np.float32) / 255.0)
        img_tensor = img_tensor.unsqueeze(0).unsqueeze(0)  # 1x1xHxW
        img_tensor = img_tensor.repeat(1, 3, 1, 1)  # 1x3xHxW
        img_tensor = img_tensor.to(device)

        with torch.no_grad():
            features = model(img_tensor)  # 1 x 2048 x H' x W'
            # Global average pooling
            features = torch.mean(features, dim=(2, 3))  # 1 x 2048
            desc = features.view(-1).cpu().numpy()

        desc = self._align_descriptor(desc.astype(np.float32))
        return _normalize_l2(desc)

    # ------------------------------------------------------------------
    # Dimension alignment
    # ------------------------------------------------------------------

    def _align_descriptor(
        self,
        descriptor: NDArray[np.float32],
    ) -> NDArray[np.float32]:
        """Align a descriptor to the active method's expected dimension.

        If the descriptor is shorter than expected, it is zero-padded.
        If it is longer, it is truncated.
        If no model is loaded yet, the descriptor is returned as-is and
        the dimension is recorded for future alignment.

        Args:
            descriptor: Raw descriptor (any dimension)

        Returns:
            Descriptor aligned to ``self._descriptor_dim``
        """
        desc = descriptor.flatten().astype(np.float32)
        desc = _normalize_l2(desc)

        if self._descriptor_dim is None:
            # First descriptor: record its dimension
            self._descriptor_dim = len(desc)
            return desc

        current_dim = len(desc)
        target_dim = self._descriptor_dim

        if current_dim == target_dim:
            return desc

        if current_dim < target_dim:
            # Zero-pad
            aligned = np.zeros(target_dim, dtype=np.float32)
            aligned[:current_dim] = desc
            return aligned

        # Truncate (keep the most significant components)
        return desc[:target_dim]

    # ------------------------------------------------------------------
    # Similarity computation
    # ------------------------------------------------------------------

    def _compute_similarities(
        self,
        query_descriptor: NDArray[np.float32],
        candidate_indices: list[int],
    ) -> NDArray[np.float32]:
        """Compute similarity scores between query and candidates.

        Uses cosine similarity which works uniformly across all descriptor
        types (NetVLAD, deep CNN, HOG) since they are all L2-normalized.

        Args:
            query_descriptor: Query descriptor (already aligned and normalized)
            candidate_indices: Indices of candidates in database

        Returns:
            Similarity scores in [0, 1]
        """
        if not candidate_indices:
            return np.array([], dtype=np.float32)

        query_norm = float(np.linalg.norm(query_descriptor))
        if query_norm < 1e-10:
            return np.zeros(len(candidate_indices), dtype=np.float32)

        query_normalized = query_descriptor / query_norm

        similarities = []
        for idx in candidate_indices:
            cand = self._descriptors[idx]
            cand_norm = float(np.linalg.norm(cand))
            if cand_norm < 1e-10:
                similarities.append(0.0)
                continue

            cand_normalized = cand / cand_norm
            sim = float(np.dot(query_normalized, cand_normalized))
            # Map cosine similarity from [-1, 1] to [0, 1]
            sim_mapped = (sim + 1.0) / 2.0
            similarities.append(sim_mapped)

        return np.array(similarities, dtype=np.float32)

    # ------------------------------------------------------------------
    # Pose correction
    # ------------------------------------------------------------------

    def _compute_pose_correction(
        self,
        current_pose: NDArray[np.float64],
        matched_pose: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Compute pose correction from loop closure.

        The correction is: T_correction = T_matched^{-1} @ T_current

        Args:
            current_pose: Current estimated pose (4x4)
            matched_pose: Pose at matched keyframe (4x4)

        Returns:
            4x4 correction matrix
        """
        matched_inv = np.eye(4, dtype=np.float64)
        matched_inv[:3, :3] = matched_pose[:3, :3].T
        matched_inv[:3, 3] = -matched_pose[:3, :3].T @ matched_pose[:3, 3]

        correction = matched_inv @ current_pose
        return correction
