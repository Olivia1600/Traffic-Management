"""SQLite database layer for violation and emergency override logging."""

from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import DB_PATH


class TrafficDatabase:
    """Thread-safe SQLite wrapper for traffic violations and emergency events."""

    def __init__(self, db_path: Path | str = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS violations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    plate_number TEXT NOT NULL,
                    violation_type TEXT NOT NULL,
                    lane TEXT NOT NULL DEFAULT 'Unknown',
                    confidence REAL NOT NULL DEFAULT 0.0,
                    evidence_path TEXT NOT NULL,
                    plate_crop_path TEXT NOT NULL DEFAULT '',
                    timestamp TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS emergency_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    lane TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    status TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    ended_at TEXT,
                    duration_sec REAL
                )
                """
            )
            conn.commit()

    def log_violation(
        self,
        plate_number: str,
        violation_type: str = "No Helmet",
        evidence_path: str = "",
        plate_crop_path: str = "",
        lane: str = "Unknown",
        confidence: float = 0.0,
        timestamp: Optional[str] = None,
    ) -> int:
        ts = timestamp or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO violations
                    (plate_number, violation_type, lane, confidence, evidence_path, plate_crop_path, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (plate_number, violation_type, lane, float(confidence), evidence_path, plate_crop_path, ts),
            )
            conn.commit()
            return int(cur.lastrowid)

    def get_violations(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM violations ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def log_emergency_start(
        self,
        lane: str,
        confidence: float,
        started_at: Optional[str] = None,
    ) -> int:
        ts = started_at or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO emergency_events (lane, confidence, status, started_at)
                VALUES (?, ?, 'ACTIVE', ?)
                """,
                (lane, float(confidence), ts),
            )
            conn.commit()
            return int(cur.lastrowid)

    def log_emergency_end(
        self,
        event_id: int,
        duration_sec: float,
        ended_at: Optional[str] = None,
    ) -> None:
        ts = ended_at or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE emergency_events
                SET status = 'CLEARED', ended_at = ?, duration_sec = ?
                WHERE id = ?
                """,
                (ts, round(float(duration_sec), 2), event_id),
            )
            conn.commit()

    def get_emergency_events(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM emergency_events ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]
