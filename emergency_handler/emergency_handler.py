"""Emergency vehicle detection validation and priority override event logging."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional

from config import AMBULANCE_CONF_THRESHOLD
from database import TrafficDatabase
from detection.detector import FrameDetections


@dataclass
class EmergencyAlert:
    """Represents an active or newly detected emergency vehicle."""

    lane: str
    confidence: float
    active: bool = True


class EmergencyHandler:
    """Monitors per-lane detections for ambulances (conf > 0.75) and logs overrides."""

    def __init__(
        self,
        db: Optional[TrafficDatabase] = None,
        conf_threshold: float = AMBULANCE_CONF_THRESHOLD,
    ) -> None:
        self.db = db or TrafficDatabase()
        self.conf_threshold = conf_threshold
        self._active_lane: Optional[str] = None
        self._active_event_id: Optional[int] = None
        self._started_monotonic: Optional[float] = None
        self._last_confidence: float = 0.0

    @property
    def active_lane(self) -> Optional[str]:
        return self._active_lane

    @property
    def is_emergency_active(self) -> bool:
        return self._active_lane is not None

    def check_lanes(self, lane_detections: Dict[str, FrameDetections]) -> Optional[EmergencyAlert]:
        """Inspect all lanes for ambulances above confidence threshold.

        Returns an EmergencyAlert when an ambulance is present, or None when clear.
        Automatically logs start and end of emergency override events to SQLite.
        """
        best_lane: Optional[str] = None
        best_conf: float = 0.0

        for lane, det in lane_detections.items():
            for amb in det.ambulances:
                if amb.confidence > self.conf_threshold and amb.confidence > best_conf:
                    best_lane = lane
                    best_conf = amb.confidence

        if best_lane is not None:
            self._last_confidence = best_conf
            if self._active_lane != best_lane:
                # Close previous event if switching lanes
                self._close_active_event()
                self._active_lane = best_lane
                self._started_monotonic = time.monotonic()
                self._active_event_id = self.db.log_emergency_start(
                    lane=best_lane, confidence=best_conf
                )
            return EmergencyAlert(lane=best_lane, confidence=best_conf, active=True)

        # No ambulance detected in any lane
        if self._active_lane is not None:
            self._close_active_event()
        return None

    def _close_active_event(self) -> None:
        if self._active_event_id is not None and self._started_monotonic is not None:
            duration = max(0.0, time.monotonic() - self._started_monotonic)
            self.db.log_emergency_end(self._active_event_id, duration_sec=duration)
        self._active_lane = None
        self._active_event_id = None
        self._started_monotonic = None

    def get_recent_events(self, limit: int = 20) -> List[Dict]:
        return self.db.get_emergency_events(limit=limit)
