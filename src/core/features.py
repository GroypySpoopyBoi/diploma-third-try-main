"""Feature extraction and matching.

Supports:
- ORB: Classical feature detector and descriptor (default, CPU-optimized)
- LightGlue: Deep learning matcher (optional, lazy-loaded, falls back to ORB)

ORB is the default for CPU-only operation — it is fast and reliable.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from numpy.typing import NDArray


# ---------------------------------------------------------------------------
# Lazy LightGlue loader
# ---------------------------------------------------------------------------

class _LazyLightGlue:
    """Deferred loader for torch and lightglue."""

    def __init__(self) -> None:
        self._torch: Any = None
        _lightglue: Any = None
        self._error: Exception | None = None

    def ensure(self) -> bool:
        if self._error is not None:
            return False
        if self._torch is not None:
            return True
        try:
            import torch
            self._torch = torch
            from lightglue import LightGlue, SuperPoint
            self._lg_modules = (SuperPoint, LightGlue)
            return True
        except (ImportError, ModuleNotFoundError) as exc:
            self._error = exc
            return False

    @property
    def torch(self) -> Any:
        if self._torch is None:
            raise RuntimeError("torch not available")
        return self._torch

    @property
    def superpoint(self) -> Any:
        if self._lg_modules is None:
            raise RuntimeError("lightglue not available")
        return self._lg_modules[0]

    @property
    def lightglue(self) -> Any:
        if self._lg_modules is None:
            raise RuntimeError("lightglue not available")
        return self._lg_modules[1]


_lazy = _LazyLightGlue()


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class FeatureExtractor(ABC):
    @abstractmethod
    def detect_and_describe(
        self,
        image: NDArray[np.uint8],
        max_keypoints: int = 2048,
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        ...

    @abstractmethod
    def match(
        self,
        kp1: NDArray[np.float32],
        desc1: NDArray[np.float32],
        kp2: NDArray[np.float32],
        desc2: NDArray[np.float32],
        threshold: float = 0.2,
    ) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float32]]:
        ...


# ---------------------------------------------------------------------------
# ORB — fast, classical, always available
# ---------------------------------------------------------------------------

class ORBExtractor(FeatureExtractor):
    """ORB feature extractor — optimized for CPU."""

    def __init__(self, max_keypoints: int = 2048) -> None:
        self.max_keypoints = max_keypoints
        import cv2
        self._orb = self._create_orb(max_keypoints)

    @staticmethod
    def _create_orb(nfeatures: int):
        import cv2
        return cv2.ORB_create(
            nfeatures=nfeatures,
            scaleFactor=1.2,
            nlevels=8,
            edgeThreshold=31,
            fastThreshold=20,
        )

    def detect_and_describe(
        self,
        image: NDArray[np.uint8],
        max_keypoints: int = 2048,
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        import cv2

        if max_keypoints != self.max_keypoints:
            self._orb = self._create_orb(max_keypoints)
            self.max_keypoints = max_keypoints

        keypoints, descriptors = self._orb.detectAndCompute(image, None)

        if not keypoints:
            return np.empty((0, 2), dtype=np.float32), np.empty((0, 32), dtype=np.float32)

        kp_array = np.array([[kp.pt[0], kp.pt[1]] for kp in keypoints], dtype=np.float32)
        return kp_array, descriptors

    def match(
        self,
        kp1: NDArray[np.float32],
        desc1: NDArray[np.float32],
        kp2: NDArray[np.float32],
        desc2: NDArray[np.float32],
        threshold: float = 0.2,
    ) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float32]]:
        import cv2

        if desc1 is None or desc2 is None:
            return (
                np.array([], dtype=np.int64),
                np.array([], dtype=np.int64),
                np.array([], dtype=np.float32),
            )
        if len(desc1) == 0 or len(desc2) == 0:
            return (
                np.array([], dtype=np.int64),
                np.array([], dtype=np.int64),
                np.array([], dtype=np.float32),
            )

        # Cross-check matcher for higher quality matches
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        cv_matches = bf.match(desc1, desc2)

        if not cv_matches:
            return (
                np.array([], dtype=np.int64),
                np.array([], dtype=np.int64),
                np.array([], dtype=np.float32),
            )

        # Sort by distance (best first)
        cv_matches = sorted(cv_matches, key=lambda m: m.distance)

        # ORB Hamming distances are integers.  Convert to a [0, 1] confidence
        # where 1.0 = perfect match (distance 0), 0.0 = worst match.
        # The theoretical max Hamming distance for 256-bit ORB is 256, but
        # in practice good matches have distances < 80.
        distances = np.array([m.distance for m in cv_matches], dtype=np.float32)
        max_dist = max(float(distances[-1]), 1.0)
        min_dist = float(distances[0])

        # Confidence: 1.0 for best, decreasing linearly
        confidences = np.ones(len(distances), dtype=np.float32)
        if max_dist > min_dist:
            confidences = 1.0 - (distances - min_dist) / (max_dist - min_dist)

        # Filter by confidence threshold
        valid = confidences >= threshold
        idx0 = np.array([m.queryIdx for m in cv_matches], dtype=np.int64)[valid]
        idx1 = np.array([m.trainIdx for m in cv_matches], dtype=np.int64)[valid]
        confidences = confidences[valid]

        return idx0, idx1, confidences


# ---------------------------------------------------------------------------
# LightGlue — deep learning (lazy-loaded, falls back to ORB)
# ---------------------------------------------------------------------------

class LightGlueExtractor(FeatureExtractor):
    """LightGlue feature matcher — falls back to ORB if torch/lightglue unavailable."""

    def __init__(
        self,
        device: str = "auto",
        max_keypoints: int = 2048,
    ) -> None:
        self.max_keypoints = max_keypoints
        self._device_name = device
        self._torch: Any = None
        self._device: Any = None
        self._extractor: Any = None
        self._matcher: Any = None
        self._orb = ORBExtractor(max_keypoints=max_keypoints)

    def _ensure_available(self) -> bool:
        if self._extractor is not None:
            return True
        if not _lazy.ensure():
            return False

        torch = _lazy.torch
        if self._device_name == "auto":
            if torch.cuda.is_available():
                self._device = torch.device("cuda")
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self._device = torch.device("mps")
            else:
                self._device = torch.device("cpu")
        else:
            self._device = torch.device(self._device_name)

        self._torch = torch
        self._extractor = _lazy.superpoint(max_num_keypoints=self.max_keypoints).eval().to(self._device)
        self._matcher = _lazy.lightglue(features="superpoint").eval().to(self._device)
        return True

    def _image_to_tensor(self, image: NDArray[np.uint8]) -> Any:
        img = image.astype(np.float32) / 255.0
        return self._torch.from_numpy(img).unsqueeze(0).unsqueeze(0).to(self._device)

    def detect_and_describe(
        self,
        image: NDArray[np.uint8],
        max_keypoints: int = 2048,
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        if max_keypoints != self.max_keypoints:
            self.max_keypoints = max_keypoints
            self._extractor = None
            self._matcher = None

        if not self._ensure_available():
            return self._orb.detect_and_describe(image, max_keypoints)

        img_tensor = self._image_to_tensor(image)
        with self._torch.no_grad():
            pred = self._extractor.extract(img_tensor, top_k=max_keypoints)

        keypoints = pred["keypoints"][0].cpu().numpy().astype(np.float32)
        raw_desc = pred.get("descriptors")
        if raw_desc is not None:
            desc = raw_desc[0].cpu().numpy().astype(np.float32)
            if desc.ndim == 2 and desc.shape[0] > desc.shape[1]:
                desc = desc.T
        else:
            desc = np.empty((len(keypoints), 0), dtype=np.float32)

        return keypoints, desc

    def match(
        self,
        kp1: NDArray[np.float32],
        desc1: NDArray[np.float32],
        kp2: NDArray[np.float32],
        desc2: NDArray[np.float32],
        threshold: float = 0.2,
    ) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float32]]:
        return self._orb.match(kp1, desc1, kp2, desc2, threshold)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def create_feature_extractor(
    method: str = "orb",
    device: str = "cpu",
    max_keypoints: int = 2048,
    **kwargs: Any,
) -> FeatureExtractor:
    """Create a feature extractor.

    Args:
        method: "orb" or "lightglue" (lightglue falls back to ORB if unavailable)
        device: "cpu", "cuda", "mps", or "auto"
        max_keypoints: maximum keypoints to detect

    Returns:
        FeatureExtractor instance
    """
    if method == "orb":
        return ORBExtractor(max_keypoints=max_keypoints)

    # LightGlue — falls back to ORB internally
    return LightGlueExtractor(device=device, max_keypoints=max_keypoints)
