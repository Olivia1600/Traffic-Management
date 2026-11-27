"""YOLOv8 vision & detection module for vehicles, riders, helmets, plates, and ambulances."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from config import (
    AMBULANCE_MODEL_PATH,
    HELMET_MODEL_PATH,
    PLATE_MODEL_PATH,
    VEHICLE_MODEL_PATH,
)

BBox = Tuple[int, int, int, int]

# COCO class IDs from yolov8n.pt mapped to normalized traffic categories
COCO_VEHICLE_MAP = {
    2: "car",
    3: "bike",       # motorcycle
    5: "bus",
    7: "truck",
}

CLASS_COLORS = {
    "car": (255, 180, 0),
    "bike": (0, 220, 255),
    "bus": (255, 100, 100),
    "truck": (180, 100, 255),
    "rider": (255, 255, 0),
    "helmet": (0, 255, 0),
    "no_helmet": (0, 0, 255),
    "license_plate": (255, 0, 255),
    "ambulance": (0, 69, 255),
}


@dataclass
class DetectionBox:
    """Single object detection result."""

    label: str
    confidence: float
    bbox: BBox


@dataclass
class FrameDetections:
    """Structured detections extracted from a single video frame."""

    vehicles: List[DetectionBox] = field(default_factory=list)
    riders: List[DetectionBox] = field(default_factory=list)
    helmets: List[DetectionBox] = field(default_factory=list)
    no_helmets: List[DetectionBox] = field(default_factory=list)
    plates: List[DetectionBox] = field(default_factory=list)
    ambulances: List[DetectionBox] = field(default_factory=list)
    vehicle_counts: Dict[str, int] = field(
        default_factory=lambda: {"car": 0, "bike": 0, "bus": 0, "truck": 0}
    )


class TrafficDetector:
    """Multi-model YOLOv8 detector for traffic, helmet, plate, and ambulance classes."""

    def __init__(
        self,
        vehicle_model_path: Path | str = VEHICLE_MODEL_PATH,
        helmet_model_path: Path | str = HELMET_MODEL_PATH,
        plate_model_path: Path | str = PLATE_MODEL_PATH,
        ambulance_model_path: Path | str = AMBULANCE_MODEL_PATH,
        conf_threshold: float = 0.35,
    ) -> None:
        self.conf_threshold = conf_threshold
        self.vehicle_model = self._load_model(vehicle_model_path)
        self.helmet_model = self._load_model(helmet_model_path)
        self.plate_model = self._load_model(plate_model_path)
        self.ambulance_model = self._load_model(ambulance_model_path)

    @staticmethod
    def _load_model(path: Path | str):
        p = Path(path)
        if not p.exists():
            return None
        from ultralytics import YOLO

        return YOLO(str(p))

    def detect(self, frame: np.ndarray) -> FrameDetections:
        """Run all available YOLOv8 models on a BGR frame."""
        result = FrameDetections()

        if self.vehicle_model is not None:
            for box in self._run_yolo(self.vehicle_model, frame):
                raw = box.label.lower()
                if raw in ("motorcycle", "motorbike", "bicycle"):
                    norm = "bike"
                elif raw in ("car", "bus", "truck"):
                    norm = raw
                elif "ambulance" in raw:
                    result.ambulances.append(
                        DetectionBox("ambulance", box.confidence, box.bbox)
                    )
                    continue
                else:
                    continue

                result.vehicles.append(DetectionBox(norm, box.confidence, box.bbox))
                result.vehicle_counts[norm] = result.vehicle_counts.get(norm, 0) + 1

        if self.helmet_model is not None:
            for box in self._run_yolo(self.helmet_model, frame):
                lbl = box.label.lower().replace(" ", "_").replace("-", "_")
                if "no_helmet" in lbl or "without_helmet" in lbl:
                    result.no_helmets.append(
                        DetectionBox("no_helmet", box.confidence, box.bbox)
                    )
                elif "helmet" in lbl:
                    result.helmets.append(
                        DetectionBox("helmet", box.confidence, box.bbox)
                    )
                elif "rider" in lbl or "person" in lbl:
                    result.riders.append(
                        DetectionBox("rider", box.confidence, box.bbox)
                    )

        if self.plate_model is not None:
            for box in self._run_yolo(self.plate_model, frame):
                result.plates.append(
                    DetectionBox("license_plate", box.confidence, box.bbox)
                )

        if self.ambulance_model is not None:
            for box in self._run_yolo(self.ambulance_model, frame):
                if "ambulance" in box.label.lower():
                    result.ambulances.append(
                        DetectionBox("ambulance", box.confidence, box.bbox)
                    )

        return result

    def _run_yolo(self, model, frame: np.ndarray) -> List[DetectionBox]:
        preds = model(frame, conf=self.conf_threshold, verbose=False)
        boxes: List[DetectionBox] = []
        if not preds:
            return boxes
        res = preds[0]
        names = res.names or {}
        for b in res.boxes:
            cls_id = int(b.cls[0])
            conf = float(b.conf[0])
            x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
            label = str(names.get(cls_id, cls_id))
            boxes.append(DetectionBox(label=label, confidence=conf, bbox=(x1, y1, x2, y2)))
        return boxes

    @staticmethod
    def annotate_frame(frame: np.ndarray, detections: FrameDetections) -> np.ndarray:
        """Draw bounding boxes and confidence labels on a copy of the frame."""
        canvas = frame.copy()
        all_boxes = (
            detections.vehicles
            + detections.riders
            + detections.helmets
            + detections.no_helmets
            + detections.plates
            + detections.ambulances
        )
        for det in all_boxes:
            x1, y1, x2, y2 = det.bbox
            color = CLASS_COLORS.get(det.label, (200, 200, 200))
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            text = f"{det.label} {det.confidence:.2f}"
            cv2.putText(
                canvas,
                text,
                (x1, max(18, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
            )
        return canvas
