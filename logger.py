"""
utils/logger.py
---------------
Thread-safe CSV violation logger — extended with camera_id support.

CSV columns:
  timestamp | camera_id | event_type | details | severity

Usage:
    from utils.logger import ViolationLogger
    logger = ViolationLogger()
    logger.log("CAM-01", "NO_FACE", "face_count=0")
"""

import csv
import os
import threading
from datetime import datetime


SEVERITY_MAP = {
    "NO_FACE"        : "HIGH",
    "MULTIPLE_FACES" : "CRITICAL",
    "PHONE_DETECTED" : "CRITICAL",
    "LOOKING_AWAY"   : "MEDIUM",
    "LOW_LIGHT"      : "LOW",
    "CAMERA_ERROR"   : "HIGH",
}

CSV_COLUMNS = ["timestamp", "camera_id", "event_type", "details", "severity"]


class ViolationLogger:
    """
    Appends structured violation records to a CSV file.

    Features:
    - Thread-safe (multiple CameraThreads write simultaneously)
    - Per-camera, per-event-type cooldown to prevent log spam
    - Optional snapshot saving (caller passes the frame)
    """

    def __init__(self,
                 log_dir        : str   = "logs",
                 filename       : str   = "violations.csv",
                 cooldown_seconds: float = 3.0,
                 save_snapshots : bool  = True,
                 snapshot_dir   : str   = "logs/snapshots"):
        os.makedirs(log_dir, exist_ok=True)
        if save_snapshots:
            os.makedirs(snapshot_dir, exist_ok=True)

        self.csv_path       = os.path.join(log_dir, filename)
        self.cooldown       = cooldown_seconds
        self.save_snapshots = save_snapshots
        self.snapshot_dir   = snapshot_dir
        self._lock          = threading.Lock()

        # Cooldown tracking:  key = (camera_id, event_type) → last datetime
        self._last_logged: dict[tuple, datetime] = {}

        self._init_csv()

    # ── Init ────────────────────────────────────────────────────────────

    def _init_csv(self):
        if not os.path.exists(self.csv_path):
            with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=CSV_COLUMNS).writeheader()
            print(f"[Logger] Created: {self.csv_path}")

    # ── Log a violation ─────────────────────────────────────────────────

    def log(self, camera_id: str, event_type: str,
            details: str = "", frame=None) -> bool:
        """
        Write a violation record if cooldown has elapsed.

        Args:
            camera_id  : Unique camera identifier (e.g. "CAM-01")
            event_type : Violation category (see SEVERITY_MAP)
            details    : Extra context string
            frame      : Optional numpy BGR frame — saved as snapshot

        Returns:
            True  if the event was written to CSV
            False if suppressed by cooldown
        """
        import numpy as np   # lazy import to keep module lightweight

        now = datetime.now()
        key = (camera_id, event_type)

        with self._lock:
            last = self._last_logged.get(key)
            if last and (now - last).total_seconds() < self.cooldown:
                return False   # throttled

            severity = SEVERITY_MAP.get(event_type, "LOW")
            row = {
                "timestamp" : now.strftime("%Y-%m-%d %H:%M:%S"),
                "camera_id" : camera_id,
                "event_type": event_type,
                "details"   : details,
                "severity"  : severity,
            }

            with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=CSV_COLUMNS).writerow(row)

            self._last_logged[key] = now
            print(f"[Logger] [{camera_id}] [{severity}] {event_type}: {details}")

            # ── Optional snapshot ──────────────────────────────────────
            if self.save_snapshots and frame is not None:
                import cv2
                ts   = now.strftime("%Y%m%d_%H%M%S")
                name = f"{camera_id}_{event_type}_{ts}.jpg"
                path = os.path.join(self.snapshot_dir, name)
                cv2.imwrite(path, frame)

            return True

    # ── Read helpers ────────────────────────────────────────────────────

    def read_all(self) -> list[dict]:
        """Return all records as list of dicts (thread-safe)."""
        if not os.path.exists(self.csv_path):
            return []
        with self._lock:
            with open(self.csv_path, "r", encoding="utf-8") as f:
                return list(csv.DictReader(f))

    def get_stats(self) -> dict:
        """
        Returns:
            {
              "total"       : int,
              "by_type"     : {event_type: count},
              "by_camera"   : {camera_id: count},
              "by_severity" : {severity: count},
            }
        """
        records  = self.read_all()
        by_type  : dict[str, int] = {}
        by_cam   : dict[str, int] = {}
        by_sev   : dict[str, int] = {"CRITICAL": 0, "HIGH": 0,
                                      "MEDIUM"  : 0, "LOW" : 0}

        for r in records:
            etype = r.get("event_type", "?")
            cam   = r.get("camera_id",  "?")
            sev   = r.get("severity",   "LOW")
            by_type[etype] = by_type.get(etype, 0) + 1
            by_cam [cam  ] = by_cam .get(cam,   0) + 1
            by_sev [sev  ] = by_sev .get(sev,   0) + 1

        return {
            "total"       : len(records),
            "by_type"     : by_type,
            "by_camera"   : by_cam,
            "by_severity" : by_sev,
        }

    def clear(self):
        """Reset the CSV to header-only (used by Flask DELETE /api/logs)."""
        with self._lock:
            with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=CSV_COLUMNS).writeheader()
        print("[Logger] Log cleared.")
