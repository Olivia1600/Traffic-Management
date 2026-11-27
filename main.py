"""Central edge-processing engine tying all 4 Smart Traffic pipelines together."""

from __future__ import annotations

import argparse
from typing import Dict, List, Optional

import cv2
import numpy as np

from anpr_violation import ViolationANPRProcessor
from config import LANES
from database import TrafficDatabase
from detection import FrameDetections, TrafficDetector
from emergency_handler import EmergencyAlert, EmergencyHandler
from signal_controller import AdaptiveSignalController


class SmartTrafficEngine:
    """Orchestrates Vision, Adaptive Signal Control, ANPR Violation, and Emergency Override."""

    def __init__(
        self,
        db: Optional[TrafficDatabase] = None,
        detector: Optional[TrafficDetector] = None,
        signal_controller: Optional[AdaptiveSignalController] = None,
        violation_processor: Optional[ViolationANPRProcessor] = None,
        emergency_handler: Optional[EmergencyHandler] = None,
    ) -> None:
        self.db = db or TrafficDatabase()
        self.detector = detector or TrafficDetector()
        self.signal_controller = signal_controller or AdaptiveSignalController()
        self.violation_processor = violation_processor or ViolationANPRProcessor(db=self.db)
        self.emergency_handler = emergency_handler or EmergencyHandler(db=self.db)

    def process_intersection_frames(
        self,
        lane_frames: Dict[str, np.ndarray],
        dt: float = 1.0,
        precomputed_detections: Optional[Dict[str, FrameDetections]] = None,
    ) -> Dict:
        """Process one tick across up to 4 lane feeds and return unified state."""
        detections_by_lane: Dict[str, FrameDetections] = {}
        annotated_frames: Dict[str, np.ndarray] = {}
        per_lane_counts: Dict[str, Dict[str, int]] = {}
        new_violations: List[Dict] = []

        for lane in LANES:
            frame = lane_frames.get(lane)
            if frame is None:
                detections_by_lane[lane] = FrameDetections()
                per_lane_counts[lane] = {"car": 0, "bike": 0, "bus": 0, "truck": 0}
                continue

            det = (
                precomputed_detections[lane]
                if precomputed_detections and lane in precomputed_detections
                else self.detector.detect(frame)
            )
            detections_by_lane[lane] = det
            per_lane_counts[lane] = det.vehicle_counts
            annotated_frames[lane] = self.detector.annotate_frame(frame, det)

            logged = self.violation_processor.process_frame(frame, det, lane=lane)
            new_violations.extend(logged)

        # 1. Priority Check (Interrupt): Ambulance > 0.75 confidence
        alert: Optional[EmergencyAlert] = self.emergency_handler.check_lanes(detections_by_lane)
        if alert is not None:
            self.signal_controller.trigger_emergency(alert.lane)
        elif self.signal_controller.emergency_active:
            self.signal_controller.clear_emergency()

        # 2. Adaptive Congestion Control
        self.signal_controller.update_vehicle_counts(per_lane_counts)
        self.signal_controller.step(dt=dt)

        return {
            "signal_states": self.signal_controller.get_states(),
            "emergency_alert": alert,
            "new_violations": new_violations,
            "annotated_frames": annotated_frames,
            "detections": detections_by_lane,
        }


def run_cli(source: str = "0") -> None:
    """Run the edge-processing loop with an OpenCV display window."""
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    engine = SmartTrafficEngine()

    if not cap.isOpened():
        print(f"Unable to open video source: {source}")
        return

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            result = engine.process_intersection_frames({"North": frame}, dt=0.1)
            annotated = result["annotated_frames"].get("North", frame)
            dashboard_img = engine.signal_controller.render_signal_dashboard()

            cv2.imshow("Smart Traffic - Live Feed", annotated)
            cv2.imshow("Smart Traffic - 4-Way Signals", dashboard_img)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AI Smart Traffic Management Edge Engine")
    parser.add_argument("--source", default="0", help="Video file path or camera index")
    args = parser.parse_args()
    run_cli(args.source)
