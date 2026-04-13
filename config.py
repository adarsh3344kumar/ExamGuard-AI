"""
config.py
---------
Central configuration for the Smart Exam CCTV Proctoring System.

HOW TO FIND YOUR RTSP URL:
─────────────────────────────────────────────────────────────────────
Most IP cameras follow one of these patterns:

  Hikvision  : rtsp://admin:password@192.168.1.64:554/Streaming/Channels/101
  Dahua      : rtsp://admin:password@192.168.1.108:554/cam/realmonitor?channel=1&subtype=0
  Reolink    : rtsp://admin:password@192.168.1.200:554/h264Preview_01_main
  Generic    : rtsp://username:password@<camera_ip>:554/stream1
  Axis       : rtsp://root:password@192.168.1.10/axis-media/media.amp

For testing without a real camera use:
  - A video file  : "sample_exam.mp4"
  - Webcam        : 0   (integer, not RTSP — testing only)
  - IP Webcam app : rtsp://192.168.x.x:8080/h264_ulaw.sdp  (Android)
─────────────────────────────────────────────────────────────────────
"""

# ─────────────────────────────────────────────────────────────────────────────
#  CAMERA DEFINITIONS
#  Each entry is a dict with at a minimum: "id" and "url"
# ─────────────────────────────────────────────────────────────────────────────

CAMERAS = [
    {
        "id"         : "CAM-01",
        "name"       : "Hall - Front Row",
        "url"        : "rtsp://admin:admin123@192.168.1.100:554/stream1",
        "enabled"    : True,
    },
    {
        "id"         : "CAM-02",
        "name"       : "Hall - Back Row",
        "url"        : "rtsp://admin:admin123@192.168.1.101:554/stream1",
        "enabled"    : True,
    },
    # ── Testing / Demo entries ─────────────────────────────────────────
    # Uncomment and replace with your actual URLs, or use a local file:
    #
    # {
    #     "id"    : "CAM-TEST",
    #     "name"  : "Local Video File (Testing)",
    #     "url"   : "sample_exam.mp4",   # put a .mp4 in the project root
    #     "enabled": True,
    # },
    #
    # {
    #     "id"    : "CAM-WEBCAM",
    #     "name"  : "USB Webcam (Testing)",
    #     "url"   : 0,                    # integer 0 for default webcam
    #     "enabled": True,
    # },
]


# ─────────────────────────────────────────────────────────────────────────────
#  STREAM & CAPTURE SETTINGS
# ─────────────────────────────────────────────────────────────────────────────

STREAM = {
    # Resolution to request from camera (actual resolution depends on camera)
    "frame_width"  : 1280,
    "frame_height" : 720,

    # Resize frames to this before running detection (faster processing)
    "process_width" : 640,
    "process_height": 360,

    # Run YOLO every N frames (higher = faster, less frequent phone detection)
    "yolo_every_n_frames": 5,

    # Run head pose every N frames
    "pose_every_n_frames": 2,

    # Max frames to buffer in the internal queue per camera
    "queue_maxsize": 2,

    # Target display FPS for the grid window
    "display_fps_target": 25,
}


# ─────────────────────────────────────────────────────────────────────────────
#  RECONNECT SETTINGS
# ─────────────────────────────────────────────────────────────────────────────

RECONNECT = {
    # Seconds to wait before trying to reconnect after a stream drops
    "initial_delay_sec"  : 3,

    # Exponential back-off multiplier (delay doubles each failed attempt)
    "backoff_multiplier" : 2,

    # Maximum wait between reconnect attempts
    "max_delay_sec"      : 60,

    # Number of consecutive frame-read failures before declaring stream dead
    "max_read_failures"  : 30,
}


# ─────────────────────────────────────────────────────────────────────────────
#  DETECTION THRESHOLDS
# ─────────────────────────────────────────────────────────────────────────────

DETECTION = {
    # ── Face detector (Haar Cascade) ──────────────────────────────────
    "face_scale_factor": 1.1,
    "face_min_neighbors": 5,
    "face_min_size"    : (60, 60),   # pixels

    # ── Head pose (Mediapipe) ─────────────────────────────────────────
    "yaw_threshold_deg"  : 25.0,    # left / right head turn limit
    "pitch_threshold_deg": 20.0,    # up / down head tilt limit

    # ── Object detection (YOLOv8) ────────────────────────────────────
    "yolo_model"      : "yolov8n.pt",   # nano model — fastest on CPU
    "yolo_confidence" : 0.50,           # minimum detection confidence
    "models_dir"      : "models",

    # ── Low-light threshold (frame mean brightness 0–255) ────────────
    "low_light_threshold": 30,
}


# ─────────────────────────────────────────────────────────────────────────────
#  VIOLATION LOGGING
# ─────────────────────────────────────────────────────────────────────────────

LOGGING = {
    "log_dir"      : "logs",
    "csv_filename" : "violations.csv",

    # Seconds before the same event type from the same camera is logged again
    "cooldown_sec" : 3.0,

    # Save a snapshot image on each logged violation
    "save_snapshots": True,
    "snapshot_dir"  : "logs/snapshots",
}


# ─────────────────────────────────────────────────────────────────────────────
#  FLASK DASHBOARD
# ─────────────────────────────────────────────────────────────────────────────

FLASK = {
    "host" : "0.0.0.0",
    "port" : 5000,
    "debug": False,   # Set True only during development
}


# ─────────────────────────────────────────────────────────────────────────────
#  DISPLAY / HUD
# ─────────────────────────────────────────────────────────────────────────────

DISPLAY = {
    # Grid layout columns (cameras arranged in N columns)
    "grid_cols": 2,

    # Tile size in the grid window (each camera feed is resized to this)
    "tile_width" : 640,
    "tile_height": 360,

    # Window title
    "window_title": "Smart Exam CCTV Proctor",
}
