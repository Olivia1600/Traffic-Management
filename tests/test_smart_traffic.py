"""Verification tests for the AI Smart Traffic Management System."""

from __future__ import annotations

import numpy as np

from anpr_violation import ViolationANPRProcessor, compute_iou, format_plate_text
from database import TrafficDatabase
from detection import DetectionBox, FrameDetections, TrafficDetector
from emergency_handler import EmergencyHandler
from main import SmartTrafficEngine
from signal_controller import AdaptiveSignalController, SignalState


class _FakeOCRReader:
    def readtext(self, image):
        return [([[0, 0], [100, 0], [100, 30], [0, 30]], "KA-01-AB-1234", 0.94)]


def test_adaptive_signal_timing_and_transitions():
    ctrl = AdaptiveSignalController()
    # Low traffic -> clamped to T_min = 10s
    assert ctrl.calculate_green_duration({"car": 1, "bike": 1}) == 10.0
    # Moderate traffic: (2*3 + 3*2 + 2*1) = 14 -> 14 * 2.5 = 35.0s
    assert ctrl.calculate_green_duration({"bus": 2, "car": 3, "bike": 2}) == 35.0
    # Heavy traffic -> clamped to T_max = 60s
    assert ctrl.calculate_green_duration({"truck": 10, "bus": 5}) == 60.0

    # Normal cycle: North GREEN (10s) -> 3s YELLOW -> East GREEN
    ctrl.step(10.0)
    states = ctrl.get_states()
    assert states["North"].state == SignalState.YELLOW
    assert states["North"].remaining_sec == 3.0

    ctrl.step(3.0)
    states = ctrl.get_states()
    assert states["North"].state == SignalState.RED
    assert states["East"].state == SignalState.GREEN

    # Visual dashboard renders valid BGR image
    img = ctrl.render_signal_dashboard()
    assert img.shape == (360, 640, 3)


def test_emergency_preemption_and_logging(tmp_path):
    db = TrafficDatabase(tmp_path / "test_em.db")
    ctrl = AdaptiveSignalController()
    em = EmergencyHandler(db=db, conf_threshold=0.75)

    # North is currently GREEN; ambulance arrives in South with conf 0.88
    lane_dets = {
        "North": FrameDetections(),
        "East": FrameDetections(),
        "South": FrameDetections(
            ambulances=[DetectionBox("ambulance", 0.88, (100, 100, 250, 220))]
        ),
        "West": FrameDetections(),
    }

    alert = em.check_lanes(lane_dets)
    assert alert is not None and alert.lane == "South"
    ctrl.trigger_emergency(alert.lane)

    # Active North lane must transition to YELLOW for 3s clearance
    states = ctrl.get_states()
    assert states["North"].state == SignalState.YELLOW
    assert states["North"].remaining_sec == 3.0
    assert states["South"].state == SignalState.RED

    # After 3s clearance, South turns GREEN and holds
    ctrl.step(3.0)
    states = ctrl.get_states()
    assert states["North"].state == SignalState.RED
    assert states["South"].state == SignalState.GREEN

    # Hold continues while ambulance remains
    ctrl.step(15.0)
    assert ctrl.get_states()["South"].state == SignalState.GREEN

    # Clear ambulance -> DB event closed and normal cycle resumes
    lane_dets["South"] = FrameDetections()
    assert em.check_lanes(lane_dets) is None
    ctrl.clear_emergency()
    assert not ctrl.emergency_active

    events = db.get_emergency_events()
    assert len(events) == 1
    assert events[0]["lane"] == "South"
    assert events[0]["status"] == "CLEARED"


def test_no_helmet_iou_anpr_and_sqlite_logging(tmp_path):
    assert compute_iou((0, 0, 100, 100), (50, 50, 150, 150)) > 0.1
    assert compute_iou((0, 0, 50, 50), (200, 200, 250, 250)) == 0.0
    assert format_plate_text("KA 01 AB 1234") == "KA01AB1234"

    db = TrafficDatabase(tmp_path / "test_anpr.db")
    ev_dir = tmp_path / "evidence"
    processor = ViolationANPRProcessor(
        db=db,
        evidence_dir=ev_dir,
        ocr_reader=_FakeOCRReader(),
    )

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    det = FrameDetections(
        riders=[DetectionBox("rider", 0.90, (100, 80, 200, 260))],
        helmets=[],  # No helmet overlap!
        plates=[DetectionBox("license_plate", 0.92, (120, 270, 220, 310))],
    )

    records = processor.process_frame(frame, det, lane="North")
    assert len(records) == 1
    assert records[0]["plate_number"] == "KA01AB1234"
    assert records[0]["violation_type"] == "No Helmet"

    db_rows = db.get_violations()
    assert len(db_rows) == 1
    assert db_rows[0]["plate_number"] == "KA01AB1234"
    assert (ev_dir / f"violation_{records[0]['evidence_path'].split('violation_')[-1]}").exists()


def test_end_to_end_engine_step(tmp_path):
    db = TrafficDatabase(tmp_path / "e2e.db")
    detector = TrafficDetector(
        vehicle_model_path=tmp_path / "missing1.pt",
        helmet_model_path=tmp_path / "missing2.pt",
        plate_model_path=tmp_path / "missing3.pt",
        ambulance_model_path=tmp_path / "missing4.pt",
    )
    engine = SmartTrafficEngine(
        db=db,
        detector=detector,
        violation_processor=ViolationANPRProcessor(
            db=db, evidence_dir=tmp_path / "ev", ocr_reader=_FakeOCRReader()
        ),
    )

    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    pre = {
        "North": FrameDetections(
            vehicles=[DetectionBox("car", 0.9, (10, 10, 80, 80))],
            vehicle_counts={"car": 3, "bike": 2, "bus": 1, "truck": 0},
        )
    }
    out = engine.process_intersection_frames({"North": frame}, dt=1.0, precomputed_detections=pre)
    assert out["signal_states"]["North"].state == SignalState.GREEN
    assert out["emergency_alert"] is None
