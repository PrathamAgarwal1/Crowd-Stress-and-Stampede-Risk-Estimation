"""
density_estimator.py
---------------------
WHY: We need to know HOW MANY people are in each region of the frame.
Instead of training from scratch, we use two approaches:
  1. YOLOv8 (pretrained) — direct person detection, easy to explain at viva.
  2. Gaussian density map — overlays dot annotations into a smooth density field
     (used in academic crowd counting research).

For the demo we default to YOLOv8 because it works on ANY video without
needing a labelled dataset, and the bounding boxes are visually satisfying.
"""

import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple

# ── Optional heavy imports ──────────────────────────────────────────────────
try:
    from ultralytics import YOLO
    _YOLO_AVAILABLE = True
except ImportError:
    _YOLO_AVAILABLE = False
    print("[DensityEstimator] ultralytics not installed — falling back to HOG detector.")


@dataclass
class Detection:
    bbox: Tuple[int, int, int, int]   # x1, y1, x2, y2
    confidence: float
    cx: int = field(init=False)
    cy: int = field(init=False)

    def __post_init__(self):
        x1, y1, x2, y2 = self.bbox
        self.cx = (x1 + x2) // 2
        self.cy = (y1 + y2) // 2


# ── Detector back-ends ───────────────────────────────────────────────────────

class YOLODetector:
    """Wraps YOLOv8-nano for fast person detection."""

    def __init__(self, model_name: str = "yolov8n.pt", conf_thresh: float = 0.4):
        if not _YOLO_AVAILABLE:
            raise ImportError("Install ultralytics: pip install ultralytics")
        self.model = YOLO(model_name)
        self.conf = conf_thresh

    def detect(self, frame: np.ndarray) -> List[Detection]:
        results = self.model(frame, classes=[0], conf=self.conf, verbose=False)[0]
        detections = []
        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            detections.append(Detection(bbox=(x1, y1, x2, y2), confidence=conf))
        return detections


class HOGDetector:
    """
    OpenCV's built-in HOG + SVM person detector.
    No GPU needed, works out-of-the-box.
    Less accurate than YOLO but zero extra installs.
    """

    def __init__(self):
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def detect(self, frame: np.ndarray) -> List[Detection]:
        # Resize to speed up detection
        scale = 0.5
        small = cv2.resize(frame, (0, 0), fx=scale, fy=scale)
        rects, weights = self.hog.detectMultiScale(
            small, winStride=(8, 8), padding=(4, 4), scale=1.05
        )
        detections = []
        for i, (x, y, w, h) in enumerate(rects):
            # Scale back to original resolution
            x1, y1 = int(x / scale), int(y / scale)
            x2, y2 = int((x + w) / scale), int((y + h) / scale)
            detections.append(Detection(
                bbox=(x1, y1, x2, y2),
                confidence=float(weights[i]) if len(weights) else 0.5
            ))
        return detections


# ── Density map generation ───────────────────────────────────────────────────

def build_density_map(
    detections: List[Detection],
    frame_shape: Tuple[int, int],
    sigma: float = 15.0,
    grid_size: int = 8,
) -> np.ndarray:
    """
    Convert a list of person detections to a smooth density map.

    Algorithm:
      1. Place a Gaussian 'blob' at each detected person's centre.
      2. Sum all blobs → density map (higher = more people).
      3. Optionally pool into a coarser grid for heatmap rendering.

    WHY Gaussian? It models the spatial uncertainty of each person's
    position and creates visually smooth heatmaps for the demo.
    """
    H, W = frame_shape[:2]
    density = np.zeros((H, W), dtype=np.float32)

    for det in detections:
        cx, cy = det.cx, det.cy
        if 0 <= cx < W and 0 <= cy < H:
            density[cy, cx] += 1.0

    # Convolve with Gaussian kernel to spread each point
    if detections:
        ksize = int(6 * sigma) | 1   # must be odd
        density = cv2.GaussianBlur(density, (ksize, ksize), sigma)

    return density


def density_to_grid(density: np.ndarray, grid_size: int = 8) -> np.ndarray:
    """
    Downsample density map to a coarse grid.
    Each cell value = average density in that region.
    Useful for computing per-zone stress scores.
    """
    H, W = density.shape
    rows = H // grid_size
    cols = W // grid_size
    grid = np.zeros((rows, cols), dtype=np.float32)

    for r in range(rows):
        for c in range(cols):
            patch = density[r * grid_size:(r + 1) * grid_size,
                            c * grid_size:(c + 1) * grid_size]
            grid[r, c] = patch.mean()

    return grid


def draw_detections(frame: np.ndarray, detections: List[Detection]) -> np.ndarray:
    """Draw bounding boxes and count on frame."""
    out = frame.copy()
    for det in detections:
        x1, y1, x2, y2 = det.bbox
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.circle(out, (det.cx, det.cy), 3, (0, 0, 255), -1)

    count = len(detections)
    cv2.putText(out, f"Count: {count}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
    return out


# ── Convenience factory ──────────────────────────────────────────────────────

def get_detector(prefer_yolo: bool = True):
    if prefer_yolo and _YOLO_AVAILABLE:
        print("[DensityEstimator] Using YOLOv8-nano detector.")
        return YOLODetector()
    print("[DensityEstimator] Using HOG detector (fallback).")
    return HOGDetector()
