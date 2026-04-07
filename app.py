"""
app.py — Streamlit Frontend
============================
Run with:  streamlit run app.py

This dashboard lets you:
  1. Upload a crowd video (or use webcam)
  2. Adjust pipeline parameters via sidebar
  3. View all four visualisations side-by-side
  4. See the risk timeline chart
  5. Get alerted when critical risk zones are detected
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import cv2
import numpy as np
import tempfile
import time
from pathlib import Path

import streamlit as st
from streamlit_option_menu import option_menu   # pip install streamlit-option-menu

from pipeline import run_pipeline, PipelineResult

# ─────────────────────────────────────────────────────────────────────────────
#  Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CrowdSafe — AI Stampede Risk Estimator",
    page_icon="🚨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
#  Custom CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');

  html, body, [class*="css"] { font-family: 'IBM Plex Sans', sans-serif; }

  .main-header {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    padding: 2rem 2.5rem;
    border-radius: 12px;
    margin-bottom: 1.5rem;
  }
  .main-header h1 { color: #f72585; font-size: 2rem; margin: 0; }
  .main-header p  { color: #adb5bd; margin: 0.3rem 0 0; font-size: 0.95rem; }

  .risk-card {
    border-radius: 10px;
    padding: 1rem 1.4rem;
    margin: 0.4rem 0;
    font-family: 'IBM Plex Mono', monospace;
    font-weight: 600;
    font-size: 1.1rem;
    color: white;
  }
  .risk-LOW      { background: #2d6a4f; }
  .risk-MEDIUM   { background: #d4a017; }
  .risk-HIGH     { background: #d4521a; }
  .risk-CRITICAL { background: #c1121f; animation: pulse 1s infinite; }

  @keyframes pulse {
    0%, 100% { opacity: 1; }
    50%       { opacity: 0.7; }
  }

  .metric-box {
    background: #1a1a2e;
    border: 1px solid #333;
    border-radius: 8px;
    padding: 0.8rem 1rem;
    text-align: center;
  }
  .metric-box .val { font-size: 1.6rem; font-weight: 600; color: #f72585; }
  .metric-box .lbl { font-size: 0.75rem; color: #888; margin-top: 2px; }

  .section-header {
    border-left: 4px solid #f72585;
    padding-left: 10px;
    font-size: 1rem;
    font-weight: 600;
    margin: 1rem 0 0.5rem;
    color: #e0e0e0;
  }
  .stProgress > div > div { background: #f72585 !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
#  Header
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
  <h1>🚨 CrowdSafe</h1>
  <p>AI-Based Crowd Stress & Stampede Risk Estimation · CNN + Optical Flow</p>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
#  Sidebar — parameters
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://i.imgur.com/placeholder.png", use_column_width=True)   # replace with logo
    st.markdown("### ⚙️ Pipeline Settings")

    fps_sample = st.slider("Sample every N seconds", 1, 5, 1,
                           help="Higher = faster processing, lower temporal resolution")
    use_yolo   = st.checkbox("Use YOLOv8 (recommended)", value=True,
                              help="Uncheck to use OpenCV HOG detector (no GPU needed)")
    grid_size  = st.select_slider("Grid cell size (px)", [4, 8, 16, 32], value=8,
                                   help="Smaller = finer heatmap, slower processing")

    st.markdown("---")
    st.markdown("### 🎛️ Stress Formula Weights")
    alpha = st.slider("α — Density weight",  0.0, 1.0, 0.4, 0.05)
    beta  = st.slider("β — Motion weight",   0.0, 1.0, 0.4, 0.05)
    gamma = st.slider("γ — Entropy weight",  0.0, 1.0, 0.2, 0.05)

    total_w = alpha + beta + gamma
    if abs(total_w - 1.0) > 0.05:
        st.warning(f"Weights sum to {total_w:.2f}. Ideally they should sum to 1.0.")

    st.markdown("---")
    st.markdown("### ⚠️ Alert Thresholds")
    high_thresh     = st.slider("HIGH risk threshold",     0.0, 1.0, 0.60, 0.05)
    critical_thresh = st.slider("CRITICAL risk threshold", 0.0, 1.0, 0.80, 0.05)

    st.markdown("---")
    st.markdown("**Formula:**")
    st.code(f"stress = {alpha}·density + {beta}·motion + {gamma}·entropy", language="")


# ─────────────────────────────────────────────────────────────────────────────
#  Input source
# ─────────────────────────────────────────────────────────────────────────────
tab_upload, tab_webcam, tab_dataset = st.tabs(["📁 Upload Video", "📷 Live Webcam", "📁 Local Dataset"])

video_path_to_process = None

with tab_dataset:
    st.info("📊 Process the uploaded local image dataset (ShanghaiTech/part_B test images).")
    if st.button("▶ Process Local Dataset"):
        video_path_to_process = 'data/ShanghaiTech/part_B/test_data/images'

with tab_upload:
    uploaded = st.file_uploader(
        "Upload a crowd video (MP4, AVI, MOV)",
        type=["mp4", "avi", "mov", "mkv"],
    )
    if uploaded:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(uploaded.read())
        video_path_to_process = tfile.name
        st.video(uploaded)

with tab_webcam:
    st.info("🎥 Webcam mode captures 30 seconds of live footage and processes it.")
    if st.button("▶ Start Webcam Capture (30s)"):
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            st.error("No webcam found.")
        else:
            tfile_wc = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            fps_wc = 15
            w_wc = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h_wc = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            writer = cv2.VideoWriter(tfile_wc.name, fourcc, fps_wc, (w_wc, h_wc))

            placeholder = st.empty()
            bar = st.progress(0)
            start = time.time()
            duration = 30

            while time.time() - start < duration:
                ret, frame = cap.read()
                if not ret:
                    break
                writer.write(frame)
                elapsed = time.time() - start
                bar.progress(min(elapsed / duration, 1.0))
                # Show live preview (every 5th frame)
                if int(elapsed * fps_wc) % 5 == 0:
                    placeholder.image(
                        cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                        channels="RGB", use_column_width=True
                    )

            cap.release()
            writer.release()
            video_path_to_process = tfile_wc.name
            st.success("Webcam capture complete. Click 'Analyse' below.")


# ─────────────────────────────────────────────────────────────────────────────
#  Run analysis
# ─────────────────────────────────────────────────────────────────────────────
if video_path_to_process:
    st.markdown("---")
    if st.button("🔍 Analyse Video", type="primary", use_container_width=True):

        progress_bar  = st.progress(0)
        status_text   = st.empty()

        def update_progress(current, total):
            progress_bar.progress(current / total)
            status_text.text(f"Processing frame {current}/{total}...")

        with st.spinner("Running AI pipeline..."):
            result: PipelineResult = run_pipeline(
                video_path=video_path_to_process,
                fps_sample=fps_sample,
                use_yolo=use_yolo,
                grid_size=grid_size,
                alpha=alpha,
                beta=beta,
                gamma=gamma,
                progress_callback=update_progress,
            )

        progress_bar.empty()
        status_text.empty()

        # ── Store in session state ────────────────────────────────────────
        st.session_state["result"] = result


# ─────────────────────────────────────────────────────────────────────────────
#  Results display
# ─────────────────────────────────────────────────────────────────────────────
if "result" in st.session_state:
    result: PipelineResult = st.session_state["result"]

    # ── Summary metrics ───────────────────────────────────────────────────
    st.markdown('<div class="section-header">📊 Summary</div>', unsafe_allow_html=True)

    max_score  = max(result.scores)
    mean_score = sum(result.scores) / len(result.scores)
    max_count  = max(f.person_count for f in result.frames)
    worst_label = result.max_risk_frame.risk_label

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f'<div class="metric-box"><div class="val">{max_score:.2f}</div><div class="lbl">Peak Stress Score</div></div>', unsafe_allow_html=True)
    with col2:
        st.markdown(f'<div class="metric-box"><div class="val">{mean_score:.2f}</div><div class="lbl">Average Stress</div></div>', unsafe_allow_html=True)
    with col3:
        st.markdown(f'<div class="metric-box"><div class="val">{max_count}</div><div class="lbl">Max People Detected</div></div>', unsafe_allow_html=True)
    with col4:
        st.markdown(f'<div class="metric-box"><div class="val">{len(result.frames)}</div><div class="lbl">Frames Analysed</div></div>', unsafe_allow_html=True)

    # ── Alert banner ──────────────────────────────────────────────────────
    if max_score >= critical_thresh:
        st.markdown(f'<div class="risk-card risk-CRITICAL">🚨 CRITICAL RISK DETECTED — Peak score: {max_score:.2f}. Immediate intervention recommended!</div>', unsafe_allow_html=True)
    elif max_score >= high_thresh:
        st.markdown(f'<div class="risk-card risk-HIGH">⚠️ HIGH RISK DETECTED — Peak score: {max_score:.2f}. Monitor situation closely.</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="risk-card risk-LOW">✅ Risk within safe limits — Peak score: {max_score:.2f}.</div>', unsafe_allow_html=True)

    # ── Timeline chart ────────────────────────────────────────────────────
    st.markdown('<div class="section-header">📈 Risk Timeline</div>', unsafe_allow_html=True)
    timeline_rgb = cv2.cvtColor(result.timeline_chart, cv2.COLOR_BGR2RGB)
    st.image(timeline_rgb, use_column_width=True)

    # ── Frame explorer ────────────────────────────────────────────────────
    st.markdown('<div class="section-header">🔬 Frame Explorer</div>', unsafe_allow_html=True)

    frame_idx = st.slider(
        "Select frame",
        0, len(result.frames) - 1, 0,
        format="Frame %d"
    )

    fr = result.frames[frame_idx]

    # ── Risk badge for current frame ──────────────────────────────────────
    level_cls = fr.risk_label
    st.markdown(
        f'<div class="risk-card risk-{level_cls}">Frame {frame_idx} | '
        f't={fr.timestamp}s | Risk: {fr.risk_label} | '
        f'Score: {fr.risk_score:.3f} | People: {fr.person_count}</div>',
        unsafe_allow_html=True,
    )

    # ── Four-panel display ────────────────────────────────────────────────
    c1, c2 = st.columns(2)
    with c1:
        st.caption("🎥 Original Frame")
        st.image(cv2.cvtColor(fr.original, cv2.COLOR_BGR2RGB), use_column_width=True)

        st.caption("🌡️ Risk Heatmap Overlay")
        st.image(cv2.cvtColor(fr.heatmap_overlay, cv2.COLOR_BGR2RGB), use_column_width=True)

    with c2:
        st.caption("👤 Person Detection")
        st.image(cv2.cvtColor(fr.detection_frame, cv2.COLOR_BGR2RGB), use_column_width=True)

        st.caption("💨 Optical Flow (Arrow Overlay)")
        st.image(cv2.cvtColor(fr.flow_frame, cv2.COLOR_BGR2RGB), use_column_width=True)

    # ── Matplotlib heatmap ────────────────────────────────────────────────
    from risk_engine import render_matplotlib_heatmap
    st.markdown('<div class="section-header">🗺️ Spatial Stress Grid</div>', unsafe_allow_html=True)
    mpl_heatmap = render_matplotlib_heatmap(fr.stress_grid, f"Frame {frame_idx} — Stress Heatmap")
    st.image(cv2.cvtColor(mpl_heatmap, cv2.COLOR_BGR2RGB), use_column_width=True)

    # ── Motion features ───────────────────────────────────────────────────
    st.markdown('<div class="section-header">🔢 Motion Features</div>', unsafe_allow_html=True)
    mf = fr.motion_features
    mc1, mc2, mc3, mc4 = st.columns(4)
    mc1.metric("Mean Speed",       f"{mf.get('mean_speed', 0):.2f} px/f")
    mc2.metric("Speed Variance",   f"{mf.get('speed_variance', 0):.2f}")
    mc3.metric("Max Speed",        f"{mf.get('max_speed', 0):.2f} px/f")
    mc4.metric("Direction Entropy",f"{mf.get('direction_entropy', 0):.2f} / 3.0")

    # ── Composite download ────────────────────────────────────────────────
    st.markdown('<div class="section-header">⬇️ Export</div>', unsafe_allow_html=True)
    composite_rgb = cv2.cvtColor(fr.composite, cv2.COLOR_BGR2RGB)
    st.image(composite_rgb, caption="Composite view (all 4 panels)", use_column_width=True)

    # Encode to PNG for download
    _, buffer = cv2.imencode(".png", fr.composite)
    st.download_button(
        "Download Composite Frame",
        data=buffer.tobytes(),
        file_name=f"crowdsafe_frame_{frame_idx}.png",
        mime="image/png",
    )

# ─────────────────────────────────────────────────────────────────────────────
#  Footer
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<center style='color:#555; font-size:0.8rem;'>"
    "CrowdSafe · AI Crowd Risk Estimation · Built with OpenCV + YOLOv8 + Streamlit"
    "</center>",
    unsafe_allow_html=True,
)
