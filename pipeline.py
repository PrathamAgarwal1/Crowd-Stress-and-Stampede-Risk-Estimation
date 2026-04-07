"""
pipeline.py
-----------
The orchestrator that wires together:
  frame_extractor → density_estimator → optical_flow → risk_engine → visualizer

This is what both the Jupyter notebook and Streamlit app call.
Keeping the pipeline in one place means notebook experiments and the
web app always use identical logic.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional, Callable
from dataclasses import dataclass, field

from frame_extractor  import extract_frames, get_video_metadata
from density_estimator import get_detector, build_density_map, draw_detections
from optical_flow      import (compute_farneback_flow, extract_motion_features,
                                 flow_to_hsv_image, draw_flow_arrows, to_gray,
                                 flow_to_motion_map)
from risk_engine       import (compute_stress_map, stress_to_heatmap, overlay_heatmap,
                                  draw_risk_zones, frame_summary, render_matplotlib_heatmap)
from visualizer        import make_composite_frame, plot_risk_timeline, add_label_overlay


@dataclass
class FrameResult:
    index: int
    timestamp: float
    original: np.ndarray
    detection_frame: np.ndarray
    density_map: np.ndarray
    flow_frame: np.ndarray
    flow_viz: np.ndarray           # HSV colour wheel image
    stress_grid: np.ndarray
    heatmap_overlay: np.ndarray
    composite: np.ndarray
    person_count: int
    risk_score: float
    risk_label: str
    motion_features: dict = field(default_factory=dict)


@dataclass
class PipelineResult:
    metadata: dict
    frames: List[FrameResult]
    timeline_chart: np.ndarray

    @property
    def scores(self):
        return [f.risk_score for f in self.frames]

    @property
    def timestamps(self):
        return [f.timestamp for f in self.frames]

    @property
    def labels(self):
        return [f.risk_label for f in self.frames]

    @property
    def max_risk_frame(self) -> FrameResult:
        return max(self.frames, key=lambda f: f.risk_score)


def run_pipeline(
    video_path: str,
    fps_sample: int = 1,
    use_yolo: bool = True,
    grid_size: int = 8,
    alpha: float = 0.4,
    beta: float = 0.4,
    gamma: float = 0.2,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> PipelineResult:
    """
    Full end-to-end pipeline.

    Args:
        video_path:        Path to input video.
        fps_sample:        Sample 1 frame every N seconds.
        use_yolo:          Use YOLOv8 detector (else HOG fallback).
        grid_size:         Spatial grid cell size in pixels.
        alpha/beta/gamma:  Stress formula weights (density/motion/entropy).
        progress_callback: Called with (current, total) for progress bars.

    Returns:
        PipelineResult with all per-frame data.
    """
    # ── Setup ──────────────────────────────────────────────────────────────
    meta = get_video_metadata(video_path)
    detector = get_detector(prefer_yolo=use_yolo)
    frames_raw = extract_frames(video_path, fps_sample=fps_sample)

    results: List[FrameResult] = []
    prev_gray: Optional[np.ndarray] = None

    total = len(frames_raw)

    for i, (idx, frame) in enumerate(frames_raw):
        if progress_callback:
            progress_callback(i + 1, total)

        timestamp = idx * fps_sample   # approximate seconds

        # ── 1. Person detection ─────────────────────────────────────────
        detections = detector.detect(frame)
        det_frame = draw_detections(frame, detections)
        det_frame = add_label_overlay(det_frame, "DETECTION")

        # ── 2. Density map ──────────────────────────────────────────────
        density_map = build_density_map(detections, frame.shape)

        # ── 3. Optical flow ─────────────────────────────────────────────
        curr_gray = to_gray(frame)
        flow = None
        flow_viz = np.zeros_like(frame)
        motion_feats = {"mean_speed": 0, "speed_variance": 0,
                        "max_speed": 0, "direction_entropy": 0}

        if prev_gray is not None:
            flow = compute_farneback_flow(prev_gray, curr_gray)
            flow_hsv = flow_to_hsv_image(flow)
            flow_viz = draw_flow_arrows(flow_hsv, flow)
            flow_viz = add_label_overlay(flow_viz, "OPTICAL FLOW")
            motion_feats = extract_motion_features(flow)
        else:
            flow_viz = add_label_overlay(frame.copy(), "OPTICAL FLOW (waiting)")

        prev_gray = curr_gray

        # ── 4. Motion grid ──────────────────────────────────────────────
        if flow is not None:
            motion_grid = flow_to_motion_map(flow, grid_size)
        else:
            H, W = frame.shape[:2]
            motion_grid = np.zeros((H // grid_size, W // grid_size), np.float32)

        # ── 5. Stress map ───────────────────────────────────────────────
        stress_grid = compute_stress_map(
            density_map, motion_grid, flow,
            alpha=alpha, beta=beta, gamma=gamma,
            grid_size=grid_size,
        )

        # ── 6. Heatmap overlay ──────────────────────────────────────────
        W_f, H_f = frame.shape[1], frame.shape[0]
        heatmap = stress_to_heatmap(stress_grid, (W_f, H_f))
        heatmap_overlay = overlay_heatmap(frame, heatmap)
        heatmap_overlay = draw_risk_zones(heatmap_overlay, stress_grid)

        score, label = frame_summary(stress_grid)
        heatmap_overlay = add_label_overlay(
            heatmap_overlay, f"HEATMAP | {label} ({score:.2f})"
        )

        # ── 7. Composite ────────────────────────────────────────────────
        composite = make_composite_frame(
            frame, det_frame, flow_viz, heatmap_overlay, label, score
        )

        results.append(FrameResult(
            index=idx,
            timestamp=timestamp,
            original=frame,
            detection_frame=det_frame,
            density_map=density_map,
            flow_frame=flow_viz,
            flow_viz=flow_viz,
            stress_grid=stress_grid,
            heatmap_overlay=heatmap_overlay,
            composite=composite,
            person_count=len(detections),
            risk_score=score,
            risk_label=label,
            motion_features=motion_feats,
        ))

    # ── Timeline chart ──────────────────────────────────────────────────────
    timestamps = [r.timestamp for r in results]
    scores     = [r.risk_score for r in results]
    labels     = [r.risk_label for r in results]
    timeline   = plot_risk_timeline(timestamps, scores, labels)

    return PipelineResult(metadata=meta, frames=results, timeline_chart=timeline)
