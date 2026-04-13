"""
head_pose.py
------------
Mediapipe FaceMesh + OpenCV solvePnP head pose estimator.

Violation:
  LOOKING_AWAY - head yaw > ±threshold or pitch > ±threshold
"""

import cv2
import numpy as np
import mediapipe as mp


class HeadPoseEstimator:
    MODEL_POINTS_3D = np.array([
        (0.0,    0.0,    0.0),
        (0.0,  -330.0,  -65.0),
        (-225.0, 170.0, -135.0),
        (225.0,  170.0, -135.0),
        (-150.0, -150.0, -125.0),
        (150.0,  -150.0, -125.0),
    ], dtype=np.float64)

    LANDMARK_IDS = [1, 152, 263, 33, 287, 57]

    def __init__(self,
                 yaw_threshold  : float = 25.0,
                 pitch_threshold: float = 20.0,
                 max_faces      : int   = 1):
        self.yaw_threshold   = yaw_threshold
        self.pitch_threshold = pitch_threshold
        self._mp_mesh        = mp.solutions.face_mesh
        self.face_mesh       = self._mp_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=max_faces,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def estimate(self, frame: np.ndarray) -> dict:
        """Run head pose estimation; return dict with yaw, pitch, violation."""
        h, w = frame.shape[:2]
        rgb  = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res  = self.face_mesh.process(rgb)

        empty = {"yaw": None, "pitch": None,
                 "violation": None, "alert_msg": None, "landmarks": None}

        if not res.multi_face_landmarks:
            return empty

        lms = res.multi_face_landmarks[0].landmark
        pts = np.array([[lms[i].x * w, lms[i].y * h]
                        for i in self.LANDMARK_IDS], dtype=np.float64)

        focal = w
        cam_mat = np.array([[focal, 0, w/2],
                             [0, focal, h/2],
                             [0, 0, 1]], dtype=np.float64)
        dist    = np.zeros((4, 1), dtype=np.float64)

        ok, rvec, _ = cv2.solvePnP(
            self.MODEL_POINTS_3D, pts, cam_mat, dist,
            flags=cv2.SOLVEPNP_ITERATIVE
        )
        if not ok:
            return empty

        rot_mat, _ = cv2.Rodrigues(rvec)
        angles, *_ = cv2.RQDecomp3x3(rot_mat)
        pitch = angles[0] * 360
        yaw   = angles[1] * 360

        violation = None
        alert_msg = None
        if abs(yaw) > self.yaw_threshold or abs(pitch) > self.pitch_threshold:
            violation = "LOOKING_AWAY"
            if   yaw   >  self.yaw_threshold  : d = "RIGHT"
            elif yaw   < -self.yaw_threshold  : d = "LEFT"
            elif pitch >  self.pitch_threshold: d = "DOWN"
            else                              : d = "UP"
            alert_msg = f"⚠ LOOKING {d}"

        return {"yaw": round(yaw, 1), "pitch": round(pitch, 1),
                "violation": violation, "alert_msg": alert_msg,
                "landmarks": pts.tolist()}

    def draw_landmarks(self, frame: np.ndarray, result: dict) -> np.ndarray:
        if result.get("landmarks"):
            for pt in result["landmarks"]:
                cv2.circle(frame, (int(pt[0]), int(pt[1])), 3, (255, 200, 0), -1)
        return frame

    def __del__(self):
        try:
            self.face_mesh.close()
        except Exception:
            pass
