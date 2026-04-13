"""
rule_engine.py
--------------
Combines outputs from all detectors into structured ViolationEvents
using a priority-based rule set.

Severity levels (highest → lowest):
  CRITICAL   - Multiple faces, phone detected
  HIGH       - No face visible
  MEDIUM     - Looking away from screen
  LOW        - Low light, minor anomalies
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional


# ─────────────────────────────────────────────────────────────────────────────
#  Data class for a single violation event
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ViolationEvent:
    camera_id  : str
    event_type : str
    severity   : str              # CRITICAL | HIGH | MEDIUM | LOW
    details    : str
    alert_msg  : str
    timestamp  : datetime = field(default_factory=datetime.now)


# ─────────────────────────────────────────────────────────────────────────────
#  Rule Engine
# ─────────────────────────────────────────────────────────────────────────────

class RuleEngine:
    """
    Evaluates detector outputs against predefined rules and returns
    a list of ViolationEvents (may be empty if no violations).

    Usage:
        engine = RuleEngine()
        events = engine.evaluate(
            camera_id   = "CAM-01",
            face_result = face_detector.detect(frame),
            pose_result = pose_estimator.estimate(frame),
            obj_result  = obj_detector.detect(frame),
            brightness  = frame.mean(),
        )
    """

    # ── Rule definitions ─────────────────────────────────────────────
    # Each rule is a tuple:  (event_type, severity, alert_msg_template)
    RULES = {
        # Face rules
        "NO_FACE"        : ("NO_FACE",        "HIGH",     "⚠ NO FACE DETECTED"),
        "MULTIPLE_FACES" : ("MULTIPLE_FACES",  "CRITICAL", "🚨 MULTIPLE FACES"),
        # Pose rules
        "LOOKING_AWAY"   : ("LOOKING_AWAY",    "MEDIUM",   "⚠ LOOKING AWAY"),
        # Object rules
        "PHONE_DETECTED" : ("PHONE_DETECTED",  "CRITICAL", "🚨 PHONE DETECTED"),
        # Environment rules
        "LOW_LIGHT"      : ("LOW_LIGHT",       "LOW",      "⚠ LOW LIGHT"),
        "CAMERA_ERROR"   : ("CAMERA_ERROR",    "HIGH",     "⚠ CAMERA ERROR"),
    }

    def __init__(self, low_light_threshold: float = 30.0):
        self.low_light_threshold = low_light_threshold

    # ------------------------------------------------------------------ #

    def evaluate(self,
                 camera_id  : str,
                 face_result: dict,
                 pose_result: dict,
                 obj_result : dict,
                 brightness : float = 255.0) -> list[ViolationEvent]:
        """
        Run all rules against detector outputs.

        Returns a (possibly empty) list of ViolationEvent objects,
        ordered by severity (CRITICAL first).
        """
        events: list[ViolationEvent] = []

        # ── Rule 1: No face detected ──────────────────────────────────
        if face_result.get("violation") == "NO_FACE":
            events.append(self._make_event(
                camera_id, "NO_FACE",
                f"face_count={face_result.get('count', 0)}"
            ))

        # ── Rule 2: Multiple faces ────────────────────────────────────
        elif face_result.get("violation") == "MULTIPLE_FACES":
            events.append(self._make_event(
                camera_id, "MULTIPLE_FACES",
                f"face_count={face_result.get('count', 0)}"
            ))

        # ── Rule 3: Looking away ──────────────────────────────────────
        if pose_result.get("violation") == "LOOKING_AWAY":
            yaw   = pose_result.get("yaw", 0)
            pitch = pose_result.get("pitch", 0)
            events.append(self._make_event(
                camera_id, "LOOKING_AWAY",
                f"yaw={yaw}° pitch={pitch}°"
            ))

        # ── Rule 4: Phone detected ────────────────────────────────────
        if obj_result.get("violation") == "PHONE_DETECTED":
            items = ", ".join(
                d["class"] for d in obj_result.get("detections", [])
                if d["class"].lower() == "cell phone"
            )
            events.append(self._make_event(
                camera_id, "PHONE_DETECTED",
                f"detected={items}"
            ))

        # ── Rule 5: Low light ─────────────────────────────────────────
        if brightness < self.low_light_threshold:
            events.append(self._make_event(
                camera_id, "LOW_LIGHT",
                f"brightness={brightness:.1f}"
            ))

        # Sort: CRITICAL first, then HIGH, MEDIUM, LOW
        priority = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3}
        events.sort(key=lambda e: priority.get(e.severity, 9))

        return events

    # ------------------------------------------------------------------ #

    def _make_event(self, camera_id: str, rule_key: str,
                    details: str) -> ViolationEvent:
        rule = self.RULES[rule_key]
        return ViolationEvent(
            camera_id  = camera_id,
            event_type = rule[0],
            severity   = rule[1],
            alert_msg  = rule[2],
            details    = details,
        )

    # ── Convenience: human-readable summary of events ─────────────────
    @staticmethod
    def top_message(events: list[ViolationEvent]) -> Optional[str]:
        """Return the alert message of the highest-priority event, or None."""
        return events[0].alert_msg if events else None
