# 📹 Smart Exam CCTV Proctoring System

[![Python](https://img.shields.io/badge/Python-3.9+-blue?logo=python)](https://python.org)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8+-green?logo=opencv)](https://opencv.org)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-ultralytics-orange)](https://ultralytics.com)
[![Mediapipe](https://img.shields.io/badge/Mediapipe-0.10+-red)](https://mediapipe.dev)
[![Flask](https://img.shields.io/badge/Flask-3.0+-black?logo=flask)](https://flask.palletsprojects.com)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

A real-time, multi-camera AI exam proctoring system using RTSP/CCTV streams. Detects cheating behavior using face detection, head pose estimation, and YOLOv8 object detection (cell phones). Logs all violations to CSV and provides a live web dashboard.

---

## 🖼️ Architecture

```
RTSP Cameras
   │
   ├─ CameraThread(CAM-01) ─┐
   ├─ CameraThread(CAM-02)  │  Auto-reconnect + frame queue
   └─ CameraThread(CAM-N)  ─┘
           │
           ▼
   ┌───────────────────────────┐
   │       Main Loop           │
   │  FaceDetector   (every frame)     │
   │  HeadPoseEstimator (every 2fr)   │
   │  ObjectDetector  (every 5fr)     │
   │  RuleEngine      (combines)      │
   │  ViolationLogger (CSV+snapshot)  │
   └───────────────────────────┘
           │
           ▼
   OpenCV Grid Window + Flask Dashboard (port 5000)
```

---

## 📁 Project Structure

```
smart-exam-cctv/
├── main.py                  ← Multi-camera main loop (run this)
├── camera_manager.py        ← RTSP threads + auto-reconnect
├── face_detection.py        ← OpenCV Haar Cascade
├── head_pose.py             ← Mediapipe FaceMesh + solvePnP
├── object_detection.py      ← YOLOv8 singleton (shared across threads)
├── rule_engine.py           ← Combines detector outputs → ViolationEvents
├── app.py                   ← Flask API + live dashboard
├── config.py                ← ⭐ ALL settings here (RTSP URLs, thresholds)
├── requirements.txt
├── README.md
│
├── utils/
│   ├── __init__.py
│   └── logger.py            ← Thread-safe CSV logger + snapshot saver
│
├── templates/
│   └── dashboard.html       ← Dark-mode live dashboard
│
├── logs/
│   ├── violations.csv       ← Auto-appended violation log
│   └── snapshots/           ← JPEG snapshots saved on each violation
│
└── models/
    └── yolov8n.pt           ← Auto-downloaded on first run (~6 MB)
```

---

## ⚡ Quick Start

### 1. Clone / download the project
```bash
git clone https://github.com/YOUR_USERNAME/smart-exam-cctv.git
cd smart-exam-cctv
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure your cameras
Edit **`config.py`** — replace the example RTSP URLs with your camera URLs:
```python
CAMERAS = [
    {
        "id"  : "CAM-01",
        "name": "Hall - Front Row",
        "url" : "rtsp://admin:password@192.168.1.100:554/stream1",
        "enabled": True,
    },
    {
        "id"  : "CAM-02",
        "name": "Hall - Back Row",
        "url" : "rtsp://admin:password@192.168.1.101:554/stream1",
        "enabled": True,
    },
]
```

### 4. Run the proctoring system
```bash
python main.py
```

### 5. Run the dashboard (separate terminal)
```bash
python app.py
```
Open: **http://localhost:5000**

---

## 📡 How to Find Your RTSP URL

| Brand | RTSP URL Pattern |
|-------|-----------------|
| **Hikvision** | `rtsp://admin:pass@192.168.1.64:554/Streaming/Channels/101` |
| **Dahua** | `rtsp://admin:pass@192.168.1.108:554/cam/realmonitor?channel=1&subtype=0` |
| **Reolink** | `rtsp://admin:pass@192.168.1.200:554/h264Preview_01_main` |
| **Axis** | `rtsp://root:pass@192.168.1.10/axis-media/media.amp` |
| **Generic** | `rtsp://username:password@CAMERA_IP:554/stream1` |
| **Android IP Webcam** | `rtsp://192.168.x.x:8080/h264_ulaw.sdp` |

**Tools to discover RTSP URLs:**
- [ONVIF Device Manager](https://sourceforge.net/projects/onvifdm/) (Windows)
- [ISPY / Agent DVR](https://www.ispyconnect.com/)
- Camera's own web UI (usually at `http://CAMERA_IP`)

**Testing without a real camera:**
```python
# In config.py — use a local video file
{"id": "CAM-TEST", "url": "sample_exam.mp4", "enabled": True}

# Or use webcam (integer index)
{"id": "CAM-USB", "url": 0, "enabled": True}
```

---

## 🚨 Violation Types & Rules

| Rule | Trigger | Severity |
|------|---------|----------|
| `NO_FACE` | Zero faces in frame | HIGH |
| `MULTIPLE_FACES` | 2+ faces detected | CRITICAL |
| `LOOKING_AWAY` | Head yaw > ±25° or pitch > ±20° | MEDIUM |
| `PHONE_DETECTED` | Cell phone found by YOLOv8 | CRITICAL |
| `LOW_LIGHT` | Frame brightness < 30 | LOW |
| `CAMERA_ERROR` | Stream read failure | HIGH |

---

## 🌐 Flask API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | HTML Dashboard |
| `GET` | `/api/logs` | All violations (JSON) |
| `GET` | `/api/logs?camera_id=CAM-01` | Filter by camera |
| `GET` | `/api/logs?event_type=PHONE_DETECTED` | Filter by type |
| `GET` | `/api/logs?severity=CRITICAL` | Filter by severity |
| `GET` | `/api/stats` | Summary statistics |
| `GET` | `/api/cameras` | Camera metadata |
| `DELETE` | `/api/logs` | Clear all logs |

---

## ⌨️ Keyboard Controls (OpenCV window)

| Key | Action |
|-----|--------|
| `Q` / `ESC` | Quit |
| `S` | Save snapshots of all current frames |
| `P` | Pause / resume display |

---

## ⚙️ Configuration Reference (`config.py`)

```python
# Processing resolution (smaller = faster)
STREAM["process_width"]  = 640
STREAM["process_height"] = 360

# Detection frequency
STREAM["yolo_every_n_frames"] = 5   # YOLO runs every 5 frames
STREAM["pose_every_n_frames"] = 2   # Pose runs every 2 frames

# Head pose thresholds
DETECTION["yaw_threshold_deg"]   = 25.0   # left/right
DETECTION["pitch_threshold_deg"] = 20.0   # up/down

# YOLO confidence
DETECTION["yolo_confidence"] = 0.50

# Log cooldown (seconds between identical events from same camera)
LOGGING["cooldown_sec"] = 3.0

# Grid display
DISPLAY["grid_cols"] = 2   # cameras per row
```

---

## 📊 Sample Output

```
============================================================
  Smart Exam CCTV Proctoring System  v2.0
  Cameras configured: 2
  Press Q/ESC to quit,  S=snapshot all,  P=pause display
============================================================

[Init] Loading YOLOv8 …
[Init] Creating per-camera detectors …
[Init] Starting camera threads …
[CAM-01] Connecting → rtsp://admin:admin123@192.168.1.100:554/stream1
[CAM-02] Connecting → rtsp://admin:admin123@192.168.1.101:554/stream1
[CAM-01] Stream ONLINE ✓
[CAM-02] Stream ONLINE ✓

[Logger] [CAM-01] [CRITICAL] MULTIPLE_FACES: face_count=2
[Logger] [CAM-02] [MEDIUM]   LOOKING_AWAY: yaw=31.5° pitch=-3.2°
[Logger] [CAM-01] [CRITICAL] PHONE_DETECTED: detected=cell phone

Session ended | Total violations: 3
By type   : {'MULTIPLE_FACES': 1, 'LOOKING_AWAY': 1, 'PHONE_DETECTED': 1}
By camera : {'CAM-01': 2, 'CAM-02': 1}
```

---

## 🔧 Performance Tips

| Tip | Setting |
|-----|---------|
| Reduce `process_width/height` | `config.py → STREAM` |
| Increase `yolo_every_n_frames` | Run YOLO less often on slow CPUs |
| Use `yolov8n.pt` (nano) | Fastest model on CPU |
| GPU acceleration | Install PyTorch with CUDA |
| Reduce `grid_cols` | Less rendering overhead |

---

## 🤝 Contributing

Pull requests are welcome! Please open an issue first for major changes.

## 📄 License

MIT License — see [LICENSE](LICENSE)
