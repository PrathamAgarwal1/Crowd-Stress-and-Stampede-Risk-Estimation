"""
risk_engine.py
--------------
WHY THIS IS THE CORE MODULE:
A crowd becomes dangerous when TWO conditions meet simultaneously:
  1. HIGH DENSITY  — not enough personal space, compression forces build up
  2. CHAOTIC MOTION — people pushing in conflicting directions (panic signal)

Neither alone is sufficient:
  - High density + calm motion  → concert crowd (manageable)
  - Low density + chaotic motion → scattered individuals (not dangerous)
  - High density + chaotic motion → STAMPEDE RISK

Our stress score formula captures this multiplicative interaction:

    stress(x,y) = α·norm_density(x,y) + β·norm_speed(x,y) + γ·entropy_penalty(x,y)

Where:
  α, β, γ are tunable weights (default 0.4, 0.4, 0.2)
  All inputs are normalised to [0, 1] before combining
  entropy_penalty ∝ direction_entropy (high entropy = people moving all directions)

Risk levels:
  0.0 – 0.3 → LOW    (green)
  0.3 – 0.6 → MEDIUM (yellow)
  0.6 – 0.8 → HIGH   (orange)
  0.8 – 1.0 → CRITICAL (red)
"""

import cv2
import numpy as np
from typing import Tuple, Optional
import matplotlib
matplotlib.use("Agg")   # non-interactive backend for server use
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from dataclasses import dataclass


RISK_LEVELS = {
    "LOW":      (0.0, 0.3,  (0, 200, 0)),
    "MEDIUM":   (0.3, 0.6,  (0, 165, 255)),
    "HIGH":     (0.6, 0.8,  (0, 69, 255)),
    "CRITICAL": (0.8, 1.01, (0, 0, 220)),
}


@dataclass
class FrameRiskResult:
    stress_map: np.ndarray        # (H, W) float in [0,1]
    heatmap_bgr: np.ndarray       # colourised heatmap, same size as original frame
    overall_score: float          # scalar summary for the whole frame
    risk_label: str               # LOW / MEDIUM / HIGH / CRITICAL
    density_score: float
    motion_score: float
    entropy_score: float


# ── Normalisation helpers ─────────────────────────────────────────────────────

def _safe_normalize(arr: np.ndarray, clip_percentile: float = 98) -> np.ndarray:
    """
    Normalise array to [0,1] using percentile clipping to avoid
    single bright pixels dominating the scale.
    """
    arr = arr.astype(np.float32)
    hi = np.percentile(arr, clip_percentile)
    if hi < 1e-6:
        return np.zeros_like(arr)
    return np.clip(arr / hi, 0.0, 1.0)


def _entropy_map(flow: np.ndarray, grid_size: int = 8) -> np.ndarray:
    """
    Compute per-cell direction entropy. High entropy → people moving in all
    directions → panic-like behaviour.
    Returns array of same spatial resolution as density/motion grids.
    """
    dx, dy = flow[..., 0], flow[..., 1]
    angle = np.arctan2(dy, dx)
    H, W = angle.shape
    rows, cols = H // grid_size, W // grid_size
    entropy_grid = np.zeros((rows, cols), dtype=np.float32)

    for r in range(rows):
        for c in range(cols):
            patch = angle[r * grid_size:(r + 1) * grid_size,
                          c * grid_size:(c + 1) * grid_size].ravel()
            hist, _ = np.histogram(patch, bins=8, range=(-np.pi, np.pi))
            hist = hist.astype(float)
            s = hist.sum()
            if s > 0:
                hist /= s
            e = -np.sum(hist * np.log2(hist + 1e-9))
            entropy_grid[r, c] = e / 3.0   # normalise: max entropy log2(8)=3

    return entropy_grid


# ── Main stress score computation ─────────────────────────────────────────────

def compute_stress_map(
    density_map: np.ndarray,
    motion_map: np.ndarray,
    flow: Optional[np.ndarray] = None,
    alpha: float = 0.4,
    beta: float = 0.4,
    gamma: float = 0.2,
    grid_size: int = 8,
) -> np.ndarray:
    """
    Combine density and motion grids into a single stress score map.

    Args:
        density_map: (H, W) raw density (from Gaussian blobs or YOLO grid)
        motion_map:  (H, W) raw speed grid (from optical flow)
        flow:        (H, W, 2) raw flow for entropy calculation
        alpha:       weight for density component
        beta:        weight for motion speed component
        gamma:       weight for direction entropy component

    Returns:
        stress: (rows, cols) grid with values in [0, 1]
    """
    # ── Downsample density_map to grid if needed ──────────────────────────
    H, W = density_map.shape[:2]
    rows, cols = H // grid_size, W // grid_size

    if density_map.shape != (rows, cols):
        # It's a full-res density map — pool it
        d_grid = np.zeros((rows, cols), np.float32)
        for r in range(rows):
            for c in range(cols):
                d_grid[r, c] = density_map[
                    r * grid_size:(r + 1) * grid_size,
                    c * grid_size:(c + 1) * grid_size
                ].mean()
    else:
        d_grid = density_map.astype(np.float32)

    if motion_map.shape != (rows, cols):
        m_grid = cv2.resize(motion_map, (cols, rows), interpolation=cv2.INTER_AREA)
    else:
        m_grid = motion_map.astype(np.float32)

    # ── Normalise both grids ──────────────────────────────────────────────
    d_norm = _safe_normalize(d_grid)
    m_norm = _safe_normalize(m_grid)

    # ── Entropy component ─────────────────────────────────────────────────
    if flow is not None:
        e_grid = _entropy_map(flow, grid_size)
        e_norm = _safe_normalize(e_grid)
    else:
        e_norm = np.zeros_like(d_norm)
        gamma = 0.0
        alpha = alpha / (alpha + beta)
        beta  = 1.0 - alpha

    # ── Weighted sum ──────────────────────────────────────────────────────
    stress = alpha * d_norm + beta * m_norm + gamma * e_norm
    stress = np.clip(stress, 0.0, 1.0)
    return stress


# ── Heatmap rendering ─────────────────────────────────────────────────────────

def stress_to_heatmap(
    stress_grid: np.ndarray,
    target_size: Tuple[int, int],   # (W, H) — OpenCV order
    alpha: float = 0.6,
) -> np.ndarray:
    """
    Convert stress grid to a colour-coded heatmap image.

    Colour scheme:
      Green  → Low risk
      Yellow → Medium risk
      Orange → High risk
      Red    → Critical risk

    Uses matplotlib's RdYlGn_r colormap (red-yellow-green reversed).
    """
    # Scale grid to [0, 255] for colormap application
    stress_uint8 = (stress_grid * 255).astype(np.uint8)

    # Apply COLORMAP_JET: blue=low, green=mid, red=high
    heatmap = cv2.applyColorMap(stress_uint8, cv2.COLORMAP_JET)

    # Resize to match original frame
    W, H = target_size
    heatmap = cv2.resize(heatmap, (W, H), interpolation=cv2.INTER_CUBIC)

    return heatmap


def overlay_heatmap(frame: np.ndarray, heatmap: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Blend heatmap over original frame."""
    return cv2.addWeighted(frame, 1 - alpha, heatmap, alpha, 0)


def draw_risk_zones(frame: np.ndarray, stress_grid: np.ndarray) -> np.ndarray:
    """Draw coloured zone outlines on the frame based on risk level."""
    out = frame.copy()
    H, W = frame.shape[:2]
    rows, cols = stress_grid.shape
    cell_h, cell_w = H // rows, W // cols

    for r in range(rows):
        for c in range(cols):
            score = stress_grid[r, c]
            label, colour = classify_risk(score)
            if label in ("HIGH", "CRITICAL"):
                x1, y1 = c * cell_w, r * cell_h
                x2, y2 = x1 + cell_w, y1 + cell_h
                cv2.rectangle(out, (x1, y1), (x2, y2), colour, 2)
                cv2.putText(out, label[:1], (x1 + 4, y1 + 16),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1)
    return out


# ── Risk classification ───────────────────────────────────────────────────────

def classify_risk(score: float) -> Tuple[str, Tuple[int, int, int]]:
    """Map a scalar stress score to a risk label and BGR colour."""
    for label, (lo, hi, colour) in RISK_LEVELS.items():
        if lo <= score < hi:
            return label, colour
    return "CRITICAL", (0, 0, 220)


def frame_summary(stress_grid: np.ndarray) -> Tuple[float, str]:
    """
    Produce a single scalar + label for the whole frame.
    We use the 90th percentile (not mean) to be sensitive to local hot-spots.
    """
    score = float(np.percentile(stress_grid, 90))
    label, _ = classify_risk(score)
    return score, label


# ── matplotlib heatmap (for Streamlit display) ────────────────────────────────

def render_matplotlib_heatmap(stress_grid: np.ndarray, title: str = "Stress Heatmap") -> np.ndarray:
    """
    Render a publication-quality heatmap using matplotlib.
    Returns BGR image suitable for Streamlit st.image().
    """
    fig, ax = plt.subplots(figsize=(6, 4), dpi=100)
    cmap = plt.get_cmap("RdYlGn_r")
    im = ax.imshow(stress_grid, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    plt.colorbar(im, ax=ax, label="Stress Score")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Grid Column")
    ax.set_ylabel("Grid Row")

    fig.tight_layout()
    fig.canvas.draw()

    # Convert to numpy RGB
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    buf = rgba[..., :3]  # Drop alpha channel

    return cv2.cvtColor(buf, cv2.COLOR_RGB2BGR)
