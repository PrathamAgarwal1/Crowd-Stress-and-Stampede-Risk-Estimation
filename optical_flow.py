"""
optical_flow.py
---------------
WHY: Density alone doesn't predict stampedes. A dense but orderly crowd
(stadium exit queue) is safer than a medium-density crowd moving in
chaotic directions (panic). Optical flow captures MOTION — speed and
direction coherence — giving us the second axis of our risk model.

We use Farneback Dense Optical Flow (OpenCV built-in):
  - Dense = every pixel gets a flow vector (vs sparse which only tracks corners)
  - No ML model needed, runs in real time on CPU
  - Output: 2-channel array (dx, dy) per pixel

Key motion features we extract:
  1. Mean speed       — average magnitude of motion vectors
  2. Speed variance   — is motion uniform or chaotic?
  3. Direction entropy— are people moving the same way or diverging?
  4. Flow field       — visualised as HSV image (hue=direction, value=speed)
"""

import cv2
import numpy as np
from typing import Tuple, Optional


# ── Core optical flow computation ────────────────────────────────────────────

def compute_farneback_flow(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
) -> np.ndarray:
    """
    Compute dense optical flow between two grayscale frames.

    Returns:
        flow: (H, W, 2) array where flow[y,x] = (dx, dy) displacement.

    Farneback parameters (tuned for crowd video):
      pyr_scale=0.5  → halve size each pyramid level
      levels=3       → 3 pyramid levels (handles large motion)
      winsize=15     → smoothing window (larger = smoother but less detail)
      iterations=3   → per-level iterations
      poly_n=5       → pixel neighbourhood for polynomial expansion
      poly_sigma=1.2 → Gaussian std for polynomial expansion
    """
    flow = cv2.calcOpticalFlowFarneback(
        prev_gray, curr_gray,
        None,
        pyr_scale=0.5,
        levels=3,
        winsize=15,
        iterations=3,
        poly_n=5,
        poly_sigma=1.2,
        flags=0,
    )
    return flow


# ── Feature extraction ───────────────────────────────────────────────────────

def extract_motion_features(flow: np.ndarray) -> dict:
    """
    Summarise a flow field into scalar motion features.

    Returns dict with:
      mean_speed      — average pixel displacement per frame
      speed_variance  — variance of speeds (high = chaotic)
      direction_entropy — Shannon entropy of motion directions (high = chaos)
      max_speed       — maximum local speed (detects sudden surges)
    """
    dx, dy = flow[..., 0], flow[..., 1]
    magnitude = np.sqrt(dx**2 + dy**2)
    angle = np.arctan2(dy, dx)   # radians in [-π, π]

    mean_speed = float(magnitude.mean())
    speed_var = float(magnitude.var())
    max_speed = float(magnitude.max())

    # Direction entropy: bin angles into 8 sectors
    hist, _ = np.histogram(angle, bins=8, range=(-np.pi, np.pi))
    hist = hist.astype(float)
    hist /= (hist.sum() + 1e-9)
    entropy = float(-np.sum(hist * np.log2(hist + 1e-9)))   # max = log2(8) = 3.0

    return {
        "mean_speed": mean_speed,
        "speed_variance": speed_var,
        "max_speed": max_speed,
        "direction_entropy": entropy,
    }


def flow_to_motion_map(flow: np.ndarray, grid_size: int = 8) -> np.ndarray:
    """
    Convert raw flow to a coarse grid of motion scores (same shape as density grid).
    Each cell = mean speed in that region.
    """
    magnitude = np.sqrt(flow[..., 0]**2 + flow[..., 1]**2)
    H, W = magnitude.shape
    rows, cols = H // grid_size, W // grid_size
    motion_grid = np.zeros((rows, cols), dtype=np.float32)
    for r in range(rows):
        for c in range(cols):
            patch = magnitude[r * grid_size:(r + 1) * grid_size,
                              c * grid_size:(c + 1) * grid_size]
            motion_grid[r, c] = patch.mean()
    return motion_grid


# ── Visualisation ─────────────────────────────────────────────────────────────

def flow_to_hsv_image(flow: np.ndarray) -> np.ndarray:
    """
    Render optical flow as an HSV image:
      Hue    → direction of motion (colour wheel)
      Value  → speed (brighter = faster)
      Saturation → fixed at 255

    This is the standard academic visualisation for optical flow.
    """
    h, w = flow.shape[:2]
    hsv = np.zeros((h, w, 3), dtype=np.uint8)
    hsv[..., 1] = 255   # full saturation

    magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    hsv[..., 0] = angle * 180 / np.pi / 2          # hue: 0-180
    hsv[..., 2] = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)

    rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return rgb


def draw_flow_arrows(
    frame: np.ndarray,
    flow: np.ndarray,
    step: int = 20,
    scale: float = 3.0,
) -> np.ndarray:
    """
    Draw motion arrows on the frame (sampled on a grid).
    Useful for showing direction of movement at viva.
    """
    out = frame.copy()
    h, w = flow.shape[:2]

    for y in range(step, h - step, step):
        for x in range(step, w - step, step):
            dx, dy = flow[y, x]
            speed = np.sqrt(dx**2 + dy**2)
            if speed < 0.5:   # ignore near-zero motion
                continue
            end = (int(x + dx * scale), int(y + dy * scale))
            # Colour by speed: slow=blue, fast=red
            colour_ratio = min(speed / 10.0, 1.0)
            colour = (int(255 * (1 - colour_ratio)), 50, int(255 * colour_ratio))
            cv2.arrowedLine(out, (x, y), end, colour, 1, tipLength=0.3)

    return out


# ── Frame preprocessing helper ───────────────────────────────────────────────

def to_gray(frame: np.ndarray) -> np.ndarray:
    """Convert BGR frame to grayscale for optical flow."""
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
