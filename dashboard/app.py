"""Unified Streamlit Web Dashboard for the AI Smart Traffic Management System."""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

# Ensure project root is on sys.path when launched via `streamlit run dashboard/app.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import LANES
from database import TrafficDatabase
from detection import DetectionBox, FrameDetections, TrafficDetector
from main import SmartTrafficEngine
from signal_controller import SignalState

st.set_page_config(
    page_title="AI Smart Traffic Management System",
    page_icon="🚦",
    layout="wide",
)

COLOR_BADGE = {
    SignalState.RED: ("🔴 RED", "#dc2626"),
    SignalState.YELLOW: ("🟡 YELLOW", "#d97706"),
    SignalState.GREEN: ("🟢 GREEN", "#16a34a"),
}


def _generate_synthetic_frame(tick: int, inject_ambulance: bool = False) -> tuple[np.ndarray, FrameDetections]:
    """Generate a synthetic CCTV frame + detections for live demo without hardware."""
    frame = np.full((420, 720, 3), (38, 42, 50), dtype=np.uint8)
    cv2.line(frame, (0, 210), (720, 210), (90, 95, 105), 2)
    cv2.line(frame, (360, 0), (360, 420), (90, 95, 105), 2)
    cv2.putText(frame, f"DEMO CCTV FEED | TICK {tick}", (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 220, 220), 2)

    x_shift = (tick * 25) % 540
    car_box = (40 + x_shift, 120, 140 + x_shift, 185)
    bike_box = (80 + (x_shift // 2), 250, 145 + (x_shift // 2), 320)
    cv2.rectangle(frame, (car_box[0], car_box[1]), (car_box[2], car_box[3]), (255, 180, 0), -1)
    cv2.rectangle(frame, (bike_box[0], bike_box[1]), (bike_box[2], bike_box[3]), (0, 220, 255), -1)

    det = FrameDetections(
        vehicles=[
            DetectionBox("car", 0.91, car_box),
            DetectionBox("bike", 0.87, bike_box),
        ],
        vehicle_counts={"car": 2 + (tick % 3), "bike": 3, "bus": 1 if tick % 4 == 0 else 0, "truck": 0},
    )

    if inject_ambulance:
        amb_box = (460, 240, 620, 330)
        cv2.rectangle(frame, (amb_box[0], amb_box[1]), (amb_box[2], amb_box[3]), (255, 255, 255), -1)
        cv2.putText(frame, "AMBULANCE", (475, 295), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        det.ambulances.append(DetectionBox("ambulance", 0.93, amb_box))

    return frame, det


def main() -> None:
    st.title("🚦 AI Smart Traffic Management System")
    st.caption("Congestion Control • No-Helmet & ANPR Enforcement • Emergency Vehicle Green Corridor")

    if "engine" not in st.session_state:
        st.session_state.engine = SmartTrafficEngine()
    if "tick" not in st.session_state:
        st.session_state.tick = 0

    engine: SmartTrafficEngine = st.session_state.engine
    db: TrafficDatabase = engine.db

    with st.sidebar:
        st.header("Feed & Simulation Controls")
        mode = st.radio("Input Source", ["Demo Simulation", "Upload Video", "Webcam (Index 0)"])
        active_lane = st.selectbox("Primary Monitored Lane", LANES, index=0)
        inject_ambulance = st.checkbox("Simulate Ambulance in Primary Lane", value=False)
        run_step = st.button("Process Next Frame / Step", type="primary")
        auto_run = st.checkbox("Auto-Refresh (1s)", value=False)

        uploaded_video_path = None
        if mode == "Upload Video":
            uploaded = st.file_uploader("Upload Traffic Video", type=["mp4", "avi", "mov"])
            if uploaded is not None:
                tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
                tmp.write(uploaded.read())
                uploaded_video_path = tmp.name

    annotated_frame = None
    alert = None

    if run_step or auto_run:
        st.session_state.tick += 1
        tick = st.session_state.tick

        if mode == "Demo Simulation":
            frame, syn_det = _generate_synthetic_frame(tick, inject_ambulance=inject_ambulance)
            lane_counts_other = {
                lane: {"car": 1 + (i % 3), "bike": 2, "bus": 0, "truck": 0}
                for i, lane in enumerate(LANES)
                if lane != active_lane
            }
            precomputed = {active_lane: syn_det}
            for lane, counts in lane_counts_other.items():
                precomputed[lane] = FrameDetections(vehicle_counts=counts)
            res = engine.process_intersection_frames(
                {active_lane: frame}, dt=1.0, precomputed_detections=precomputed
            )
            annotated_frame = res["annotated_frames"].get(active_lane, frame)
            alert = res["emergency_alert"]
        else:
            src = 0 if mode == "Webcam (Index 0)" else uploaded_video_path
            if src is not None:
                cap = cv2.VideoCapture(src)
                if cap.isOpened():
                    ret, frame = cap.read()
                    cap.release()
                    if ret:
                        res = engine.process_intersection_frames({active_lane: frame}, dt=1.0)
                        annotated_frame = res["annotated_frames"].get(active_lane, frame)
                        alert = res["emergency_alert"]

    # 3. Emergency Alert Banner
    if alert is not None or engine.signal_controller.emergency_active:
        em_lane = alert.lane if alert else engine.signal_controller.emergency_lane
        em_conf = f" (Confidence: {alert.confidence:.2f})" if alert else ""
        st.error(
            f"🚨 **EMERGENCY ALERT — GREEN CORRIDOR ACTIVE** | Ambulance detected in **{em_lane}**{em_conf}. "
            "All other lanes held RED after 3s clearance.",
            icon="🚑",
        )

    # Top row: (1) Live Annotated CCTV Feed + (2) Real-time 4-Way Traffic Light Status
    col_feed, col_signals = st.columns([3, 2])

    with col_feed:
        st.subheader("1. Live Annotated CCTV Feed")
        if annotated_frame is not None:
            rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
            st.image(rgb, use_container_width=True)
        else:
            st.info("Click **Process Next Frame / Step** or enable **Auto-Refresh** in the sidebar to start.")

    with col_signals:
        st.subheader("2. Real-Time 4-Way Signal Status")
        states = engine.signal_controller.get_states()
        grid_cols = st.columns(2)
        for idx, lane in enumerate(LANES):
            st_obj = states[lane]
            label, hex_color = COLOR_BADGE[st_obj.state]
            timer_display = (
                "HOLD"
                if (engine.signal_controller.emergency_active and st_obj.state == SignalState.GREEN)
                else f"{st_obj.remaining_sec:.1f}s"
            )
            with grid_cols[idx % 2]:
                st.markdown(
                    f"""
                    <div style="border:2px solid {hex_color}; border-radius:10px; padding:12px; margin-bottom:10px; background:#111827;">
                        <div style="font-size:16px; font-weight:700; color:#f9fafb;">{lane} Lane</div>
                        <div style="font-size:20px; font-weight:800; color:{hex_color}; margin:4px 0;">{label}</div>
                        <div style="font-size:14px; color:#d1d5db;">Countdown: <b>{timer_display}</b></div>
                        <div style="font-size:12px; color:#9ca3af;">Score: {st_obj.congestion_score:.1f} | Next Green: {st_obj.allocated_green_sec:.0f}s</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # Bottom row: (4) Live Table of Logged 'No Helmet' Violations + Cropped Evidence
    st.subheader("4. Logged 'No Helmet' Violations & ANPR Evidence")
    violations = db.get_violations(limit=25)
    if violations:
        df = pd.DataFrame(violations)[["id", "plate_number", "violation_type", "lane", "confidence", "timestamp"]]
        st.dataframe(df, use_container_width=True, hide_index=True)

        st.markdown("**Recent Evidence Snapshots**")
        ev_cols = st.columns(4)
        for i, rec in enumerate(violations[:4]):
            with ev_cols[i]:
                img_path = rec.get("plate_crop_path") or rec.get("evidence_path")
                if img_path and Path(img_path).exists():
                    st.image(img_path, caption=f"{rec['plate_number']} ({rec['timestamp']})", use_container_width=True)
    else:
        st.info("No 'No Helmet' violations logged yet.")

    if auto_run:
        time.sleep(1.0)
        st.rerun()


if __name__ == "__main__":
    main()
