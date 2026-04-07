"""
frame_extractor.py
------------------
WHY: Raw video is too heavy to process frame-by-frame in real time.
We sample 1 frame per second (or every N frames) to reduce compute
while still capturing temporal changes in crowd behavior.
"""

import cv2
import os
import numpy as np
from pathlib import Path


def extract_frames(video_path: str, output_dir: str = None, fps_sample: int = 1) -> list:
    """
    Extract frames from video at a given sampling rate.
    Also handles directory of images if video_path is a directory.
    """
    if os.path.isdir(video_path):
        import glob
        image_files = glob.glob(os.path.join(video_path, "*.jpg")) + glob.glob(os.path.join(video_path, "*.png"))
        # Sort by actual number in filename if possible
        import re
        def extra_num(s):
            res = re.findall(r'\d+', os.path.basename(s))
            return int(res[-1]) if res else 0
        image_files.sort(key=extra_num)
        
        video_fps = 1.0  # mock fps
        frame_interval = max(1, int(video_fps * fps_sample))
        total_frames = len(image_files)
        
        if output_dir:
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            
        frames = []
        sampled_idx = 0
        for i, img_path in enumerate(image_files):
            if i % frame_interval == 0:
                frame = cv2.imread(img_path)
                if frame is not None:
                    frames.append((sampled_idx, frame))
                    if output_dir:
                        cv2.imwrite(os.path.join(output_dir, f"frame_{sampled_idx:04d}.jpg"), frame)
                    sampled_idx += 1
        print(f"[FrameExtractor] Directory loaded. Total images: {total_frames} | Sampled: {len(frames)} frames")
        return frames

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    video_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_interval = max(1, int(video_fps * fps_sample))   # skip this many raw frames
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if output_dir:
        Path(output_dir).mkdir(parents=True, exist_ok=True)

    frames = []
    raw_idx = 0
    sampled_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if raw_idx % frame_interval == 0:
            frames.append((sampled_idx, frame))
            if output_dir:
                cv2.imwrite(os.path.join(output_dir, f"frame_{sampled_idx:04d}.jpg"), frame)
            sampled_idx += 1

        raw_idx += 1

    cap.release()
    print(f"[FrameExtractor] Video FPS: {video_fps:.1f} | "
          f"Total raw frames: {total_frames} | "
          f"Sampled: {len(frames)} frames (every {fps_sample}s)")
    return frames


def get_video_metadata(video_path: str) -> dict:
    """Return basic metadata about a video file or directory of images."""
    if os.path.isdir(video_path):
        import glob
        image_files = glob.glob(os.path.join(video_path, "*.jpg")) + glob.glob(os.path.join(video_path, "*.png"))
        if not image_files:
            return {"fps": 1.0, "width": 0, "height": 0, "total_frames": 0, "duration_sec": 0}
        import cv2
        img = cv2.imread(image_files[0])
        h, w = img.shape[:2] if img is not None else (0, 0)
        return {
            "fps": 1.0,
            "width": w,
            "height": h,
            "total_frames": len(image_files),
            "duration_sec": len(image_files)
        }

    cap = cv2.VideoCapture(video_path)
    meta = {
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "total_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "duration_sec": int(cap.get(cv2.CAP_PROP_FRAME_COUNT) / (cap.get(cv2.CAP_PROP_FPS) or 25)),
    }
    cap.release()
    return meta
