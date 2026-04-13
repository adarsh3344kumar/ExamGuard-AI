"""
face_detection.py
-----------------
OpenCV Haar Cascade face detector — optimised for CCTV / RTSP frames.

Violations:
  NO_FACE        - zero faces detected in frame
  MULTIPLE_FACES - more than one face detected
"""

import cv2
import numpy as np


class FaceDetector:
    """Lightweight Haar Cascade face detector for real-time CCTV processing."""

    def __init__(self,
                 scale_factor  : float = 1.1,
                 min_neighbors : int   = 5,
                 min_face_size : tuple = (60, 60)):
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self.scale_factor  = scale_factor
        self.min_neighbors = min_neighbors
        self.min_face_size = min_face_size

    def detect(self, frame: np.ndarray) -> dict:
        """
        Detect faces in a BGR frame.

        Returns:
            {
                "faces"     : list of (x,y,w,h),
                "count"     : int,
                "violation" : None | "NO_FACE" | "MULTIPLE_FACES",
                "alert_msg" : str | None,
            }
        """
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray  = cv2.equalizeHist(gray)   # helps in low-light CCTV footage

        raw   = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor = self.scale_factor,
            minNeighbors= self.min_neighbors,
            minSize     = self.min_face_size,
            flags       = cv2.CASCADE_SCALE_IMAGE,
        )
        faces = list(raw) if len(raw) > 0 else []
        count = len(faces)

        violation = None
        alert_msg = None
        if count == 0:
            violation = "NO_FACE"
            alert_msg = "⚠ NO FACE"
        elif count > 1:
            violation = "MULTIPLE_FACES"
            alert_msg = f"🚨 MULTI-FACE ({count})"

        return {"faces": faces, "count": count,
                "violation": violation, "alert_msg": alert_msg}

    def draw(self, frame: np.ndarray, faces: list,
             violation: str = None) -> np.ndarray:
        """Draw face bounding boxes — green (ok) or red (violation)."""
        color = (0, 0, 255) if violation == "MULTIPLE_FACES" else (0, 220, 90)
        for x, y, w, h in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, "FACE", (x, y - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        return frame
