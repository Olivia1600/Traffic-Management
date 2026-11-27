"""Adaptive 4-way traffic signal controller with Emergency Vehicle Preemption."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from config import LANES, T_MAX, T_MIN, T_YELLOW, TIME_PER_UNIT, VEHICLE_WEIGHTS


class SignalState(str, Enum):
    RED = "RED"
    YELLOW = "YELLOW"
    GREEN = "GREEN"


@dataclass
class LaneStatus:
    """Live state of a single intersection lane."""

    lane: str
    state: SignalState
    remaining_sec: float
    allocated_green_sec: float
    congestion_score: float
    vehicle_counts: Dict[str, int]


class AdaptiveSignalController:
    """4-way adaptive traffic signal engine with ambulance priority interrupt."""

    def __init__(
        self,
        lanes: Tuple[str, ...] = LANES,
        t_min: float = T_MIN,
        t_max: float = T_MAX,
        t_yellow: float = T_YELLOW,
        time_per_unit: float = TIME_PER_UNIT,
        weights: Optional[Dict[str, float]] = None,
    ) -> None:
        self.lanes = list(lanes)
        self.t_min = t_min
        self.t_max = t_max
        self.t_yellow = t_yellow
        self.time_per_unit = time_per_unit
        self.weights = weights or dict(VEHICLE_WEIGHTS)

        self.current_index: int = 0
        self.phase: SignalState = SignalState.GREEN
        self.remaining_sec: float = t_min

        # Emergency preemption state
        self.emergency_active: bool = False
        self.emergency_lane: Optional[str] = None
        self._preempt_clearance_lane: Optional[str] = None
        self._preempt_clearance_remaining: float = 0.0

        self.lane_counts: Dict[str, Dict[str, int]] = {
            lane: {"car": 0, "bike": 0, "bus": 0, "truck": 0} for lane in self.lanes
        }
        self.lane_scores: Dict[str, float] = {lane: 0.0 for lane in self.lanes}
        self.lane_green_times: Dict[str, float] = {lane: t_min for lane in self.lanes}

    def compute_congestion_score(self, counts: Dict[str, int]) -> float:
        """Compute weighted congestion score from vehicle counts."""
        score = 0.0
        for vehicle_type, count in counts.items():
            w = self.weights.get(vehicle_type.lower(), 1.0)
            score += max(0, int(count)) * w
        return score

    def calculate_green_duration(self, counts: Dict[str, int]) -> float:
        """T_green = max(T_min, min(T_max, Vehicle_Weight * Time_per_Unit))."""
        score = self.compute_congestion_score(counts)
        raw = score * self.time_per_unit
        return round(max(self.t_min, min(self.t_max, raw)), 1)

    def update_vehicle_counts(self, per_lane_counts: Dict[str, Dict[str, int]]) -> None:
        """Update vehicle counts and recalculate target green durations for all lanes."""
        for lane in self.lanes:
            counts = per_lane_counts.get(lane, {})
            self.lane_counts[lane] = {
                "car": int(counts.get("car", 0)),
                "bike": int(counts.get("bike", 0)),
                "bus": int(counts.get("bus", 0)),
                "truck": int(counts.get("truck", 0)),
            }
            self.lane_scores[lane] = self.compute_congestion_score(self.lane_counts[lane])
            self.lane_green_times[lane] = self.calculate_green_duration(self.lane_counts[lane])

    def trigger_emergency(self, lane: str) -> None:
        """Initiate emergency preemption for `lane` with 3s yellow clearance if needed."""
        if lane not in self.lanes:
            return
        if self.emergency_active and self.emergency_lane == lane:
            return

        self.emergency_active = True
        self.emergency_lane = lane
        active_lane = self.lanes[self.current_index]

        if active_lane != lane and self.phase == SignalState.GREEN:
            self._preempt_clearance_lane = active_lane
            self._preempt_clearance_remaining = self.t_yellow
        else:
            self._preempt_clearance_lane = None
            self._preempt_clearance_remaining = 0.0
            self.current_index = self.lanes.index(lane)
            self.phase = SignalState.GREEN

    def clear_emergency(self) -> None:
        """Release emergency hold and resume normal adaptive cycle from the cleared lane."""
        if not self.emergency_active:
            return
        cleared_lane = self.emergency_lane
        self.emergency_active = False
        self.emergency_lane = None
        self._preempt_clearance_lane = None
        self._preempt_clearance_remaining = 0.0
        if cleared_lane in self.lanes:
            self.current_index = self.lanes.index(cleared_lane)
        self.phase = SignalState.GREEN
        self.remaining_sec = self.lane_green_times[self.lanes[self.current_index]]

    def step(self, dt: float = 1.0) -> None:
        """Advance signal timers by `dt` seconds."""
        if dt <= 0:
            return

        if self.emergency_active and self.emergency_lane is not None:
            if self._preempt_clearance_lane is not None:
                self._preempt_clearance_remaining -= dt
                if self._preempt_clearance_remaining <= 0:
                    self._preempt_clearance_lane = None
                    self._preempt_clearance_remaining = 0.0
                    self.current_index = self.lanes.index(self.emergency_lane)
                    self.phase = SignalState.GREEN
            else:
                self.current_index = self.lanes.index(self.emergency_lane)
                self.phase = SignalState.GREEN
            return

        self.remaining_sec -= dt
        while self.remaining_sec <= 0:
            overflow = -self.remaining_sec
            if self.phase == SignalState.GREEN:
                self.phase = SignalState.YELLOW
                self.remaining_sec = self.t_yellow - overflow
            else:
                self.current_index = (self.current_index + 1) % len(self.lanes)
                self.phase = SignalState.GREEN
                next_lane = self.lanes[self.current_index]
                self.remaining_sec = self.lane_green_times[next_lane] - overflow

    def get_states(self) -> Dict[str, LaneStatus]:
        """Return current SignalState and countdown for all 4 lanes."""
        statuses: Dict[str, LaneStatus] = {}
        active_lane = self.lanes[self.current_index]

        for lane in self.lanes:
            if self.emergency_active and self.emergency_lane is not None:
                if self._preempt_clearance_lane is not None:
                    if lane == self._preempt_clearance_lane:
                        state = SignalState.YELLOW
                        rem = max(0.0, round(self._preempt_clearance_remaining, 1))
                    else:
                        state = SignalState.RED
                        rem = 0.0
                else:
                    if lane == self.emergency_lane:
                        state = SignalState.GREEN
                        rem = 999.0  # Held green until ambulance clears
                    else:
                        state = SignalState.RED
                        rem = 0.0
            else:
                if lane == active_lane:
                    state = self.phase
                    rem = max(0.0, round(self.remaining_sec, 1))
                else:
                    state = SignalState.RED
                    rem = 0.0

            statuses[lane] = LaneStatus(
                lane=lane,
                state=state,
                remaining_sec=rem,
                allocated_green_sec=self.lane_green_times[lane],
                congestion_score=self.lane_scores[lane],
                vehicle_counts=dict(self.lane_counts[lane]),
            )
        return statuses

    def format_terminal_status(self) -> str:
        """Human-readable terminal dashboard snapshot."""
        states = self.get_states()
        lines = ["=== 4-WAY ADAPTIVE TRAFFIC SIGNAL STATUS ==="]
        if self.emergency_active:
            lines.append(f"[EMERGENCY OVERRIDE] Green Corridor -> {self.emergency_lane}")
        for lane in self.lanes:
            st = states[lane]
            timer = "HOLD" if (self.emergency_active and st.state == SignalState.GREEN) else f"{st.remaining_sec:4.1f}s"
            lines.append(
                f"  {lane:<6} | {st.state.value:<6} | Timer: {timer:<6} | "
                f"Score: {st.congestion_score:4.1f} | Next Green: {st.allocated_green_sec:4.1f}s"
            )
        return "\n".join(lines)

    def render_signal_dashboard(self, width: int = 640, height: int = 360) -> np.ndarray:
        """Render an OpenCV visual dashboard showing 4-way signal lights and countdowns."""
        canvas = np.full((height, width, 3), (24, 28, 36), dtype=np.uint8)
        states = self.get_states()

        header = "EMERGENCY OVERRIDE: GREEN CORRIDOR" if self.emergency_active else "ADAPTIVE TRAFFIC SIGNAL CONTROLLER"
        header_color = (0, 80, 255) if self.emergency_active else (230, 230, 230)
        cv2.putText(canvas, header, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.72, header_color, 2)

        card_w = (width - 60) // 2
        card_h = (height - 80) // 2
        positions = [(20, 55), (40 + card_w, 55), (20, 70 + card_h), (40 + card_w, 70 + card_h)]
        color_map = {
            SignalState.RED: (40, 40, 220),
            SignalState.YELLOW: (0, 210, 255),
            SignalState.GREEN: (60, 210, 60),
        }

        for lane, (x, y) in zip(self.lanes, positions):
            st = states[lane]
            cv2.rectangle(canvas, (x, y), (x + card_w, y + card_h), (45, 52, 66), -1)
            cv2.rectangle(canvas, (x, y), (x + card_w, y + card_h), color_map[st.state], 2)
            cv2.circle(canvas, (x + 32, y + 38), 16, color_map[st.state], -1)
            cv2.putText(canvas, f"{lane}: {st.state.value}", (x + 60, y + 44), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            timer_txt = "HOLD" if (self.emergency_active and st.state == SignalState.GREEN) else f"{st.remaining_sec:.1f}s"
            cv2.putText(canvas, f"Timer: {timer_txt}", (x + 20, y + 82), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (210, 210, 210), 1)
            cv2.putText(
                canvas,
                f"Score: {st.congestion_score:.1f} | Green: {st.allocated_green_sec:.0f}s",
                (x + 20, y + 112),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (170, 185, 205),
                1,
            )

        return canvas
