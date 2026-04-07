# 🚨 CrowdSafe — AI Crowd Stress & Stampede Risk Estimation

> **College Project** | Computer Vision + Deep Learning | CNN + Optical Flow + Streamlit

---

## 📁 Project Structure

```
crowd_risk/
├── app.py                      ← Streamlit dashboard (run this)
├── requirements.txt
├── notebooks/
│   └── model_dev.ipynb         ← Step-by-step development notebook
├── src/
│   ├── __init__.py
│   ├── frame_extractor.py      ← Video → sampled frames
│   ├── density_estimator.py    ← YOLOv8 detection + Gaussian density maps
│   ├── optical_flow.py         ← Farneback dense optical flow + features
│   ├── risk_engine.py          ← Stress formula + heatmap rendering
│   ├── visualizer.py           ← Composite view + timeline chart
│   └── pipeline.py             ← Orchestrator (connects all modules)
├── sample_videos/              ← Put your test videos here
└── outputs/                    ← Saved results
```

---

## 🚀 Quick Start

```bash
# 1. Clone / unzip the project
cd crowd_risk

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch Streamlit dashboard
streamlit run app.py

# 4. (Optional) Run Jupyter notebook
jupyter notebook notebooks/model_dev.ipynb
```

---

## 📊 Pipeline Overview

```
VIDEO FILE
    │
    ▼  (1 frame/sec sampling)
FRAME EXTRACTION
    │
    ├──────────────────────────────┐
    ▼                              ▼
CNN BRANCH                   OPTICAL FLOW BRANCH
(YOLOv8-nano)                (Farneback Dense)
    │                              │
Person Bboxes              dx, dy per pixel
    │                              │
Gaussian Density Map         Motion Grid
(σ=15, per-pixel)         (mean speed per cell)
    │                              │
    └──────────────┬───────────────┘
                   │        + Direction Entropy Grid
                   ▼
         STRESS SCORE FORMULA
         stress = 0.4·density + 0.4·motion + 0.2·entropy
                   │
                   ▼
            RISK HEATMAP
         (JET colormap overlay)
                   │
                   ▼
         STREAMLIT DASHBOARD
```

---

## 🧮 Stress Formula Explained

```python
stress(x,y) = α·norm_density(x,y) + β·norm_speed(x,y) + γ·entropy(x,y)
```

| Component | Meaning | Formula |
|---|---|---|
| `norm_density` | Normalised person count in cell | Gaussian blobs summed, clipped at 98th percentile |
| `norm_speed` | Normalised motion magnitude | `√(dx² + dy²)` per pixel, averaged per cell |
| `entropy` | Direction chaos (0=orderly, 1=chaos) | Shannon entropy of 8-bin angle histogram |

**Risk Levels:**
| Score | Level | Colour |
|---|---|---|
| 0.0 – 0.3 | LOW | Green |
| 0.3 – 0.6 | MEDIUM | Orange |
| 0.6 – 0.8 | HIGH | Dark Orange |
| 0.8 – 1.0 | CRITICAL | Red (pulsing) |

---

## 📚 Recommended Datasets (Kaggle)

| Dataset | Best For |
|---|---|
| `nicktehrany/shanghaitech-crowd-counting` | Density estimation training |
| `fmena14/crowd_counting` | Simple demo, beginner-friendly |
| Any crowd video from Pexels/Pixabay | Optical flow demo |

---

## 🎤 Viva Q&A Cheat Sheet

**Q: Why YOLOv8 instead of training a custom CNN?**
A: YOLOv8 is pretrained on 80 COCO classes including 'person'. Fine-tuning or training from scratch would require a labelled crowd dataset and days of GPU time. For this project's scope, transfer learning gives us state-of-the-art accuracy without that overhead.

**Q: Why Farneback optical flow instead of deep learning optical flow?**
A: Farneback runs in ~30ms on CPU with no training needed. Deep methods (RAFT, FlowNet) are more accurate but need GPU and are overkill for crowd motion. The difference in output quality doesn't justify the complexity for our use case.

**Q: Why Gaussian density maps?**
A: Each detected person contributes a probability mass centred at their position. Nearby people's blobs overlap and reinforce each other, naturally representing crowding. The sigma parameter controls how wide each person's influence zone is.

**Q: Why 90th percentile for frame summary instead of mean?**
A: Mean averaging would dilute localised danger zones. If one corner of the frame has score 0.9 but the rest is 0.1, mean=0.1 tells you nothing useful. 90th percentile is sensitive to hot-spots.

**Q: How would you make this real-time?**
A: (1) Reduce frame resolution to 320×240. (2) Use YOLOv8-nano (fastest variant). (3) Run detection and flow in separate threads. (4) Use GPU. Current pipeline processes ~2-3 fps on CPU at 640×480.

---

## 🔧 Tuning Parameters

| Parameter | Effect | Recommended |
|---|---|---|
| `fps_sample` | Speed vs temporal detail | 1 (demo), 2 (fast) |
| `grid_size` | Heatmap resolution | 8 (balanced) |
| `alpha` | Density importance | 0.4 |
| `beta` | Motion importance | 0.4 |
| `gamma` | Entropy importance | 0.2 |
| YOLO `conf_thresh` | Detection sensitivity | 0.4 |
| Gaussian `sigma` | Density blob size | 15px |
