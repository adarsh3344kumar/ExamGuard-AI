"""
object_detection.py
-------------------
Wraps YOLOv8 (ultralytics) for real-time object detection.
Focused on detecting "cell phone" to flag cheating attempts.

Model: yolov8n.pt (nano — fastest, auto-downloaded on first run)
Class : "cell phone" (COCO class index 67)

Violation triggered:
  - PHONE_DETECTED : Cell phone visible with confidence >= threshold
"""

import os
import cv2
import numpy as np
from ultralytics import YOLO


class ObjectDetector:
    """
    YOLOv8-based object detector filtered for exam-relevant objects.
    Currently monitors for: cell phones.
    """

    # COCO class names we want to flag
    FLAGGED_CLASSES = {"cell phone"}

    def __init__(self, model_name: str = "yolov8n.pt",
                 confidence: float = 0.5,
                 models_dir: str = "models"):
        """
        Args:
            model_name  : YOLOv8 model variant (n/s/m/l/x — nano is fastest)
            confidence  : Minimum detection confidence (0–1)
            models_dir  : Directory to cache downloaded weights
        """
        self.confidence = confidence
        os.makedirs(models_dir, exist_ok=True)

        model_path = os.path.join(models_dir, model_name)

        # Load model (downloads automatically if not present)
        print(f"[ObjectDetector] Loading model: {model_name}  (may download on first run)")
        self.model = YOLO(model_path if os.path.exists(model_path) else model_name)

        # Move cache to models dir if newly downloaded
        if not os.path.exists(model_path):
            downloaded = model_name  # ultralytics saves in cwd
            if os.path.exists(downloaded):
                import shutil
                shutil.move(downloaded, model_path)

        # Get the model's class name list (COCO 80 classes)
        self.class_names = self.model.names  # dict {idx: name}
        print(f"[ObjectDetector] Ready. Monitoring: {self.FLAGGED_CLASSES}")

    # ------------------------------------------------------------------ #
    def detect(self, frame: np.ndarray) -> dict:
        """
        Run inference on a BGR frame.

        Returns:
            {
                "detections" : list of {class, confidence, bbox},
                "violation"  : None | "PHONE_DETECTED",
                "alert_msg"  : str | None,
            }
        """
        # Run YOLOv8 inference (verbose=False suppresses per-frame logs)
        results = self.model(frame, conf=self.confidence, verbose=False)

        detections = []
        has_violation = False
        flagged_items = set()

        for result in results:
            for box in result.boxes:
                class_idx  = int(box.cls[0])
                class_name = self.class_names.get(class_idx, "unknown")
                conf       = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                detections.append({
                    "class"     : class_name,
                    "confidence": round(conf, 3),
                    "bbox"      : (x1, y1, x2, y2),
                })

                if class_name.lower() in self.FLAGGED_CLASSES:
                    has_violation = True
                    flagged_items.add(class_name)

        violation = "PHONE_DETECTED" if has_violation else None
        alert_msg = None
        if has_violation:
            items_str = ", ".join(flagged_items).upper()
            alert_msg = f"⚠ {items_str} DETECTED"

        return {
            "detections": detections,
            "violation" : violation,
            "alert_msg" : alert_msg,
        }

    def draw(self, frame: np.ndarray, detections: list) -> np.ndarray:
        """
        Draw bounding boxes for all detections.
        Flagged objects (phone) are drawn in red; others in grey.
        """
        for det in detections:
            class_name = det["class"]
            conf       = det["confidence"]
            x1, y1, x2, y2 = det["bbox"]

            is_flagged = class_name.lower() in self.FLAGGED_CLASSES
            color      = (0, 0, 255) if is_flagged else (180, 180, 180)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            label = f"{class_name} {conf:.2f}"
            cv2.putText(
                frame, label,
                (x1, y1 - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2,
            )

        return frame
