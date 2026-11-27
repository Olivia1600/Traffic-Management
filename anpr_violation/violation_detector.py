"""No-Helmet violation detection and ANPR (Automatic Number Plate Recognition)."""

from __future__ import annotations

import re
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from config import EVIDENCE_DIR, HELMET_IOU_THRESHOLD
from database import TrafficDatabase
from detection.detector import BBox, DetectionBox, FrameDetections

PLATE_PATTERN = re.compile(r"[A-Z]{2}[0-9]{1,2}[A-Z]{1,3}[0-9]{3,4}")


def compute_iou(box_a: BBox, box_b: BBox) -> float:
    """Compute Intersection-over-Union (IoU) between two (x1, y1, x2, y2) boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    inter_w = max(0, ix2 - ix1)
    inter_h = max(0, iy2 - iy1)
    inter_area = inter_w * inter_h
    if inter_area == 0:
        return 0.0

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0 else 0.0


def _box_center(box: BBox) -> Tuple[float, float]:
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def _center_distance(box_a: BBox, box_b: BBox) -> float:
    ca = _box_center(box_a)
    cb = _box_center(box_b)
    return float(np.hypot(ca[0] - cb[0], ca[1] - cb[1]))


def has_helmet_overlap(
    rider_box: BBox,
    helmet_boxes: List[DetectionBox],
    iou_threshold: float = HELMET_IOU_THRESHOLD,
) -> bool:
    """Return True if any helmet box overlaps the rider box above iou_threshold."""
    for h in helmet_boxes:
        if compute_iou(rider_box, h.bbox) >= iou_threshold:
            return True
    return False


def preprocess_plate(plate_img: np.ndarray) -> np.ndarray:
    """Preprocess cropped license plate for higher OCR accuracy."""
    if plate_img.size == 0:
        return plate_img
    upscaled = cv2.resize(plate_img, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(upscaled, cv2.COLOR_BGR2GRAY) if upscaled.ndim == 3 else upscaled
    filtered = cv2.bilateralFilter(gray, 9, 75, 75)
    _, thresh = cv2.threshold(filtered, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return thresh


def format_plate_text(raw_text: str) -> str:
    """Normalize OCR output into standard Indian plate format when possible."""
    cleaned = re.sub(r"[^A-Z0-9]", "", raw_text.upper())
    match = PLATE_PATTERN.search(cleaned)
    return match.group(0) if match else (cleaned or "UNKNOWN")


class ViolationANPRProcessor:
    """Detects no-helmet riders, crops plates, runs EasyOCR, saves evidence & logs to SQLite."""

    def __init__(
        self,
        db: Optional[TrafficDatabase] = None,
        evidence_dir: Path | str = EVIDENCE_DIR,
        iou_threshold: float = HELMET_IOU_THRESHOLD,
        cooldown_sec: float = 10.0,
        ocr_reader=None,
    ) -> None:
        self.db = db or TrafficDatabase()
        self.evidence_dir = Path(evidence_dir)
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        self.iou_threshold = iou_threshold
        self.cooldown_sec = cooldown_sec
        self._ocr_reader = ocr_reader
        self._last_logged: Dict[str, float] = {}

    def _get_ocr(self):
        if self._ocr_reader is None:
            import easyocr

            self._ocr_reader = easyocr.Reader(["en"], gpu=False, verbose=False)
        return self._ocr_reader

    def extract_plate_text(self, plate_crop: np.ndarray) -> Tuple[str, float]:
        """Run EasyOCR on a preprocessed license plate crop."""
        if plate_crop.size == 0:
            return "UNKNOWN", 0.0
        processed = preprocess_plate(plate_crop)
        reader = self._get_ocr()
        results = reader.readtext(processed)
        if not results:
            return "UNKNOWN", 0.0
        best = max(results, key=lambda r: float(r[2]))
        text = format_plate_text(str(best[1]))
        return text, float(best[2])

    def find_no_helmet_violators(self, detections: FrameDetections) -> List[DetectionBox]:
        """Return rider boxes lacking helmet overlap, plus explicit no_helmet detections."""
        violators = list(detections.no_helmets)
        for rider in detections.riders:
            if not has_helmet_overlap(rider.bbox, detections.helmets, self.iou_threshold):
                violators.append(rider)
        return violators

    @staticmethod
    def match_nearest_plate(
        violator_box: BBox, plates: List[DetectionBox], max_distance: float = 350.0
    ) -> Optional[DetectionBox]:
        """Associate the closest detected license plate to a no-helmet rider."""
        if not plates:
            return None
        nearest = min(plates, key=lambda p: _center_distance(violator_box, p.bbox))
        if _center_distance(violator_box, nearest.bbox) <= max_distance:
            return nearest
        return None

    def process_frame(
        self,
        frame: np.ndarray,
        detections: FrameDetections,
        lane: str = "Unknown",
    ) -> List[Dict]:
        """Check for no-helmet violations, run ANPR, save evidence, and log to SQLite."""
        violators = self.find_no_helmet_violators(detections)
        logged_records: List[Dict] = []
        h, w = frame.shape[:2]
        now_ts = time.time()

        for violator in violators:
            plate_det = self.match_nearest_plate(violator.bbox, detections.plates)
            plate_number = "UNKNOWN"
            ocr_conf = 0.0
            plate_crop = np.empty((0, 0, 3), dtype=np.uint8)

            if plate_det is not None:
                x1, y1, x2, y2 = plate_det.bbox
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                if x2 > x1 and y2 > y1:
                    plate_crop = frame[y1:y2, x1:x2]
                    plate_number, ocr_conf = self.extract_plate_text(plate_crop)

            # Deduplicate identical plate within cooldown window
            dedup_key = f"{lane}:{plate_number}"
            if plate_number != "UNKNOWN" and (now_ts - self._last_logged.get(dedup_key, 0.0)) < self.cooldown_sec:
                continue
            self._last_logged[dedup_key] = now_ts

            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            evidence_path = self.evidence_dir / f"violation_{stamp}.jpg"
            annotated = frame.copy()
            vx1, vy1, vx2, vy2 = violator.bbox
            cv2.rectangle(annotated, (vx1, vy1), (vx2, vy2), (0, 0, 255), 3)
            cv2.putText(
                annotated,
                f"NO HELMET | {plate_number}",
                (vx1, max(20, vy1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2,
            )
            cv2.imwrite(str(evidence_path), annotated)

            plate_crop_path_str = ""
            if plate_crop.size > 0:
                plate_crop_path = self.evidence_dir / f"plate_{stamp}.jpg"
                cv2.imwrite(str(plate_crop_path), plate_crop)
                plate_crop_path_str = str(plate_crop_path)

            ts_human = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            record_id = self.db.log_violation(
                plate_number=plate_number,
                violation_type="No Helmet",
                evidence_path=str(evidence_path),
                plate_crop_path=plate_crop_path_str,
                lane=lane,
                confidence=ocr_conf or violator.confidence,
                timestamp=ts_human,
            )
            logged_records.append(
                {
                    "id": record_id,
                    "plate_number": plate_number,
                    "violation_type": "No Helmet",
                    "lane": lane,
                    "confidence": round(ocr_conf or violator.confidence, 2),
                    "evidence_path": str(evidence_path),
                    "plate_crop_path": plate_crop_path_str,
                    "timestamp": ts_human,
                }
            )

        return logged_records
