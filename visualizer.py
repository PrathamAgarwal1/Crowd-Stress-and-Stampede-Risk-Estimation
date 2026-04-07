"""
visualizer.py
-------------
Helper functions for compositing final output frames and
building the timeline chart shown in Streamlit.
"""

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from typing import List, Tuple


RISK_COLOURS_BGR = {
    "LOW":      (0, 200, 0),
    "MEDIUM":   (0, 165, 255),
    "HIGH":     (0, 69, 255),
    "CRITICAL": (0, 0, 220),
}


def make_composite_frame(
    original: np.ndarray,
    detection_frame: np.ndarray,
    flow_frame: np.ndarray,
    heatmap_overlay: np.ndarray,
    risk_label: str,
    score: float,
) -> np.ndarray:
    """
    Create a 2×2 grid showing all four visualisations in one image.
    Great for the Streamlit demo and viva explanation.

    Layout:
      [Original]      [Detections]
      [Optical Flow]  [Risk Heatmap]
    """
    H, W = original.shape[:2]

    def resize(img):
        return cv2.resize(img, (W, H))

    top    = np.hstack([resize(original), resize(detection_frame)])
    bottom = np.hstack([resize(flow_frame), resize(heatmap_overlay)])
    grid   = np.vstack([top, bottom])

    # Risk banner at the bottom
    banner_h = 36
    colour = RISK_COLOURS_BGR.get(risk_label, (128, 128, 128))
    banner = np.full((banner_h, grid.shape[1], 3), colour, dtype=np.uint8)
    text = f"RISK: {risk_label}  |  Score: {score:.2f}"
    cv2.putText(banner, text, (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    return np.vstack([grid, banner])


def plot_risk_timeline(
    timestamps: List[float],
    scores: List[float],
    labels: List[str],
) -> np.ndarray:
    """
    Plot stress score over time as a line chart.
    Returns BGR image for Streamlit display.
    """
    fig, ax = plt.subplots(figsize=(8, 3), dpi=100)
    ax.plot(timestamps, scores, color="#e63946", linewidth=2, label="Stress Score")
    ax.axhline(0.6, color="orange", linestyle="--", linewidth=1, label="High Risk Threshold")
    ax.axhline(0.8, color="red",    linestyle="--", linewidth=1, label="Critical Threshold")
    ax.fill_between(timestamps, scores, alpha=0.15, color="#e63946")
    ax.set_xlabel("Time (s)", fontsize=10)
    ax.set_ylabel("Stress Score", fontsize=10)
    ax.set_title("Crowd Stress Over Time", fontsize=12, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.canvas.draw()

    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    buf = rgba[..., :3]  # Drop alpha channel
    plt.close(fig)
    return cv2.cvtColor(buf, cv2.COLOR_RGB2BGR)


def add_label_overlay(frame: np.ndarray, text: str, position: str = "top-left") -> np.ndarray:
    """Add a semi-transparent label to a frame corner."""
    out = frame.copy()
    h, w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    thickness = 1
    (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
    padding = 6

    if position == "top-left":
        x, y = padding, th + padding
    elif position == "top-right":
        x, y = w - tw - padding, th + padding
    else:
        x, y = padding, th + padding

    # Dark background rectangle
    cv2.rectangle(out, (x - padding, y - th - padding),
                  (x + tw + padding, y + padding),
                  (0, 0, 0), cv2.FILLED)
    cv2.putText(out, text, (x, y), font, font_scale, (255, 255, 255), thickness)
    return out
