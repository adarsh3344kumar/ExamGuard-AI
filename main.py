"""
main.py
-------
Smart Exam CCTV Proctoring System — Main Entry Point

Architecture:
  ┌──────────────────────────────────────────────────┐
  │  CameraManager                                   │
  │    ├─ CameraThread(CAM-01) ← RTSP stream 1      │
  │    ├─ CameraThread(CAM-02) ← RTSP stream 2      │
  │    └─ CameraThread(CAM-N)  ← RTSP stream N      │
  └──────────────────────────────────────────────────┘
          │  (frames)
          ▼
  ┌──────────────────────────────────────────────────┐
  │  Main Loop (this file)                           │
  │    ├─ FaceDetector    (per camera, every frame)  │
  │    ├─ HeadPoseEstimator (every pose_skip frames) │
  │    ├─ ObjectDetector  (shared, every yolo_skip)  │
  │    ├─ RuleEngine      (combines outputs)         │
  │    ├─ ViolationLogger (CSV + snapshots)          │
  │    └─ Grid display    (OpenCV tiled window)      │
  └──────────────────────────────────────────────────┘

Controls (in the display window):
  Q / ESC — Quit
  S       — Save snapshots of all current frames
  P       — Pause / resume display (detection continues)

Run:
    python main.py
"""

import cv2
import time
import os
import sys
import numpy as np

import config
from camera_manager   import CameraManager, CameraStatus
from face_detection   import FaceDetector
from head_pose        import HeadPoseEstimator
from object_detection import ObjectDetector
from rule_engine      import RuleEngine
from utils.logger     import ViolationLogger


# ─────────────────────────────────────────────────────────────────────────────
#  Load settings from config.py
# ─────────────────────────────────────────────────────────────────────────────

STREAM     = config.STREAM
DETECT     = config.DETECTION
LOG_CFG    = config.LOGGING
DISP       = config.DISPLAY

PROCESS_W  = STREAM["process_width"]
PROCESS_H  = STREAM["process_height"]
YOLO_SKIP  = STREAM["yolo_every_n_frames"]
POSE_SKIP  = STREAM["pose_every_n_frames"]
TILE_W     = DISP["tile_width"]
TILE_H     = DISP["tile_height"]
GRID_COLS  = DISP["grid_cols"]

# Snapshot dir
SNAP_DIR   = os.path.abspath(LOG_CFG["snapshot_dir"])
os.makedirs(SNAP_DIR,               exist_ok=True)
os.makedirs(LOG_CFG["log_dir"],     exist_ok=True)
os.makedirs(DETECT["models_dir"],   exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
#  Colour palette
# ─────────────────────────────────────────────────────────────────────────────

C_OK       = (0,   210,  90)    # green
C_WARN     = (0,   200, 255)    # amber
C_CRITICAL = (0,    40, 255)    # red
C_INFO     = (180, 180, 200)    # grey
C_PANEL    = (12,   14,  26)    # dark navy


# ─────────────────────────────────────────────────────────────────────────────
#  HUD helpers
# ─────────────────────────────────────────────────────────────────────────────

def _overlay_rect(img, x, y, w, h, color=C_PANEL, alpha=0.60):
    """Semi-transparent filled rectangle."""
    ov = img.copy()
    cv2.rectangle(ov, (x, y), (x + w, y + h), color, -1)
    cv2.addWeighted(ov, alpha, img, 1 - alpha, 0, img)


def _severity_color(severity: str):
    return {
        "CRITICAL": C_CRITICAL,
        "HIGH"    : C_CRITICAL,
        "MEDIUM"  : C_WARN,
        "LOW"     : C_INFO,
    }.get(severity, C_INFO)


def draw_camera_tile(frame: np.ndarray,
                     cam_id  : str,
                     cam_name: str,
                     status  : CameraStatus,
                     fps     : float,
                     face_result: dict,
                     pose_result: dict,
                     obj_result : dict,
                     events      : list) -> np.ndarray:
    """
    Render a single camera tile:
      - Resize to TILE_W × TILE_H
      - Draw face boxes, landmark dots, YOLO boxes
      - Top panel: camera ID, status badge, FPS
      - Bottom bar: top violation message
    """
    tile = cv2.resize(frame, (TILE_W, TILE_H))

    # ── Scale factor for detection boxes → tile size ───────────────────
    orig_h, orig_w = frame.shape[:2]
    sx = TILE_W / orig_w
    sy = TILE_H / orig_h

    # ── Draw face boxes ────────────────────────────────────────────────
    face_color = (C_CRITICAL if face_result.get("violation") == "MULTIPLE_FACES"
                  else C_OK)
    for (x, y, w, h) in face_result.get("faces", []):
        x1, y1 = int(x * sx), int(y * sy)
        x2, y2 = int((x + w) * sx), int((y + h) * sy)
        cv2.rectangle(tile, (x1, y1), (x2, y2), face_color, 2)
        cv2.putText(tile, "FACE", (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, face_color, 1)

    # ── Draw pose landmarks ────────────────────────────────────────────
    for pt in (pose_result.get("landmarks") or []):
        cv2.circle(tile, (int(pt[0] * sx), int(pt[1] * sy)), 3, (255, 200, 0), -1)

    # ── Draw YOLO boxes ────────────────────────────────────────────────
    for det in obj_result.get("detections", []):
        flagged = det["class"].lower() in ObjectDetector.FLAGGED_CLASSES
        col     = C_CRITICAL if flagged else (160, 160, 160)
        x1, y1, x2, y2 = det["bbox"]
        cv2.rectangle(tile,
                      (int(x1 * sx), int(y1 * sy)),
                      (int(x2 * sx), int(y2 * sy)), col, 2)
        cv2.putText(tile, f"{det['class']} {det['confidence']:.2f}",
                    (int(x1 * sx), int(y1 * sy) - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1)

    # ── Top panel ──────────────────────────────────────────────────────
    _overlay_rect(tile, 0, 0, TILE_W, 36)
    online     = status == CameraStatus.ONLINE
    stat_color = C_OK if online else C_CRITICAL
    stat_text  = "● ONLINE" if online else f"● {status.value}"

    cv2.putText(tile, f"{cam_id}  {cam_name}",
                (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, C_INFO, 1)
    cv2.putText(tile, stat_text,
                (TILE_W - 140, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, stat_color, 1)
    cv2.putText(tile, f"FPS:{fps:.1f}",
                (TILE_W - 220, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, C_INFO, 1)

    # ── Bottom alert bar ───────────────────────────────────────────────
    if events:
        top = events[0]
        bar_color = _severity_color(top.severity)
        _overlay_rect(tile, 0, TILE_H - 34, TILE_W, 34, color=(20, 10, 10))
        cv2.putText(tile, top.alert_msg,
                    (10, TILE_H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.60, bar_color, 2)
    else:
        _overlay_rect(tile, 0, TILE_H - 28, TILE_W, 28, color=(5, 20, 10))
        cv2.putText(tile, "✓ No violations",
                    (10, TILE_H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.48, C_OK, 1)

    return tile


def build_grid(tiles: list[np.ndarray], cols: int) -> np.ndarray:
    """Arrange tiles into an N-column grid image."""
    if not tiles:
        return np.zeros((TILE_H, TILE_W, 3), dtype=np.uint8)

    rows = []
    for i in range(0, len(tiles), cols):
        row_tiles = tiles[i : i + cols]
        # Pad last row if incomplete
        while len(row_tiles) < cols:
            row_tiles.append(np.zeros((TILE_H, TILE_W, 3), dtype=np.uint8))
        rows.append(np.hstack(row_tiles))

    return np.vstack(rows)


def draw_offline_tile(cam_id: str, cam_name: str,
                      status: CameraStatus) -> np.ndarray:
    """Placeholder tile for offline/connecting cameras."""
    tile = np.zeros((TILE_H, TILE_W, 3), dtype=np.uint8)
    cv2.rectangle(tile, (0, 0), (TILE_W - 1, TILE_H - 1), (40, 40, 60), 2)
    cv2.putText(tile, cam_id,
                (TILE_W // 2 - 40, TILE_H // 2 - 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (60, 60, 90), 2)
    cv2.putText(tile, cam_name,
                (TILE_W // 2 - len(cam_name) * 5, TILE_H // 2 + 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (60, 60, 90), 1)
    cv2.putText(tile, status.value,
                (TILE_W // 2 - 55, TILE_H // 2 + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.60, C_CRITICAL, 2)
    return tile


# ─────────────────────────────────────────────────────────────────────────────
#  Per-camera state tracker
# ─────────────────────────────────────────────────────────────────────────────

class CameraState:
    """Tracks per-camera frame counter and cached detection results."""
    def __init__(self):
        self.frame_count   = 0
        self.face_result   = {"faces": [], "count": 0, "violation": None,
                               "alert_msg": None}
        self.pose_result   = {"yaw": None, "pitch": None, "violation": None,
                               "alert_msg": None, "landmarks": None}
        self.obj_result    = {"detections": [], "violation": None,
                               "alert_msg": None}
        self.events        = []
        self.fps           = 0.0
        self._fps_counter  = 0
        self._fps_timer    = time.time()
        self._last_frame   = None

    def tick_fps(self):
        self._fps_counter += 1
        now = time.time()
        if now - self._fps_timer >= 1.0:
            self.fps = self._fps_counter / (now - self._fps_timer)
            self._fps_counter = 0
            self._fps_timer   = now


# ─────────────────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 65)
    print("  Smart Exam CCTV Proctoring System  v2.0")
    print(f"  Cameras configured: {len(config.CAMERAS)}")
    print("  Press Q/ESC to quit,  S=snapshot all,  P=pause display")
    print("=" * 65)

    # ── Shared detectors (singletons) ─────────────────────────────────
    print("\n[Init] Loading YOLOv8 …")
    obj_detector = ObjectDetector.get_instance(
        model_name = DETECT["yolo_model"],
        confidence = DETECT["yolo_confidence"],
        models_dir = DETECT["models_dir"],
    )

    print("[Init] Creating per-camera detectors …")
    # Each camera gets its own face + pose detector (not shared — stateful)
    face_detectors: dict[str, FaceDetector]      = {}
    pose_estimators: dict[str, HeadPoseEstimator] = {}
    cam_states: dict[str, CameraState]            = {}

    for cam_cfg in config.CAMERAS:
        if not cam_cfg.get("enabled", True):
            continue
        cid = cam_cfg["id"]
        face_detectors [cid] = FaceDetector(
            scale_factor  = DETECT["face_scale_factor"],
            min_neighbors = DETECT["face_min_neighbors"],
            min_face_size = tuple(DETECT["face_min_size"]),
        )
        pose_estimators[cid] = HeadPoseEstimator(
            yaw_threshold   = DETECT["yaw_threshold_deg"],
            pitch_threshold = DETECT["pitch_threshold_deg"],
        )
        cam_states[cid] = CameraState()

    rule_engine = RuleEngine(low_light_threshold=DETECT["low_light_threshold"])
    logger      = ViolationLogger(
        log_dir         = LOG_CFG["log_dir"],
        filename        = LOG_CFG["csv_filename"],
        cooldown_seconds= LOG_CFG["cooldown_sec"],
        save_snapshots  = LOG_CFG["save_snapshots"],
        snapshot_dir    = LOG_CFG["snapshot_dir"],
    )

    # ── Start camera threads ───────────────────────────────────────────
    print("[Init] Starting camera threads …")
    cam_manager = CameraManager(
        camera_configs = config.CAMERAS,
        stream_cfg     = config.STREAM,
        reconnect_cfg  = config.RECONNECT,
    )
    cam_manager.start_all()
    cameras = cam_manager.get_all()

    print(f"[Init] {len(cameras)} camera thread(s) started. Waiting for streams …\n")
    time.sleep(2)   # brief pause — let threads attempt first connection

    # ── State ──────────────────────────────────────────────────────────
    paused     = False
    total_viol = 0
    start_time = time.time()

    # ── Main loop ──────────────────────────────────────────────────────
    while True:
        tiles = []

        for cam_id, cam_thread in cameras.items():
            state  = cam_states[cam_id]
            status = cam_thread.status

            # ── Try to get a fresh frame ───────────────────────────────
            frame, ok = cam_thread.get_frame()

            if not ok or frame is None:
                # Use last known frame or offline placeholder
                if state._last_frame is not None and status == CameraStatus.ONLINE:
                    frame = state._last_frame
                else:
                    tiles.append(draw_offline_tile(
                        cam_id, cam_thread.cam_name, status))
                    continue

            state._last_frame = frame
            state.frame_count += 1
            state.tick_fps()

            if paused:
                # Show last rendered tile without re-running detection
                tiles.append(draw_camera_tile(
                    frame, cam_id, cam_thread.cam_name, status,
                    state.fps, state.face_result, state.pose_result,
                    state.obj_result, state.events
                ))
                continue

            # ── Resize for processing (faster detection) ───────────────
            proc = cv2.resize(frame, (PROCESS_W, PROCESS_H))

            # ── Brightness check ───────────────────────────────────────
            brightness = proc.mean()

            # ── Face detection (every frame) ───────────────────────────
            state.face_result = face_detectors[cam_id].detect(proc)

            # ── Head pose (every POSE_SKIP frames) ────────────────────
            if state.frame_count % POSE_SKIP == 0:
                state.pose_result = pose_estimators[cam_id].estimate(proc)

            # ── YOLO (every YOLO_SKIP frames) ─────────────────────────
            if state.frame_count % YOLO_SKIP == 0:
                state.obj_result = obj_detector.detect(proc)

            # ── Rule engine ────────────────────────────────────────────
            state.events = rule_engine.evaluate(
                camera_id  = cam_id,
                face_result= state.face_result,
                pose_result= state.pose_result,
                obj_result = state.obj_result,
                brightness = brightness,
            )

            # ── Log violations ─────────────────────────────────────────
            for ev in state.events:
                logged = logger.log(
                    camera_id  = ev.camera_id,
                    event_type = ev.event_type,
                    details    = ev.details,
                    frame      = frame,   # saved as snapshot if enabled
                )
                if logged:
                    total_viol += 1

            # ── Build tile ─────────────────────────────────────────────
            tile = draw_camera_tile(
                frame, cam_id, cam_thread.cam_name, status,
                state.fps, state.face_result, state.pose_result,
                state.obj_result, state.events,
            )
            tiles.append(tile)

        # ── Compose grid ───────────────────────────────────────────────
        grid = build_grid(tiles, GRID_COLS)

        # ── Global header bar ──────────────────────────────────────────
        elapsed = time.time() - start_time
        header  = np.zeros((44, grid.shape[1], 3), dtype=np.uint8)
        header[:] = (12, 14, 26)
        online_count = sum(1 for c in cameras.values()
                           if c.status == CameraStatus.ONLINE)
        hdr_text = (f"  Smart Exam CCTV Proctor  │  "
                    f"Cameras: {online_count}/{len(cameras)} online  │  "
                    f"Violations: {total_viol}  │  "
                    f"Time: {int(elapsed//60):02d}:{int(elapsed%60):02d}  │  "
                    f"{'⏸ PAUSED' if paused else '▶ LIVE'}")
        cv2.putText(header, hdr_text,
                    (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.52, C_WARN, 1)
        display = np.vstack([header, grid])

        cv2.imshow(DISP["window_title"], display)

        # ── Key controls ───────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF

        if key in (ord('q'), ord('Q'), 27):
            print("\n[Exit] User quit.")
            break

        elif key in (ord('s'), ord('S')):
            ts = time.strftime("%Y%m%d_%H%M%S")
            for cam_id, state in cam_states.items():
                if state._last_frame is not None:
                    path = os.path.join(SNAP_DIR, f"{cam_id}_manual_{ts}.jpg")
                    cv2.imwrite(path, state._last_frame)
                    print(f"[Snapshot] {path}")

        elif key in (ord('p'), ord('P')):
            paused = not paused
            print(f"[Paused] {'YES' if paused else 'NO'}")

    # ── Cleanup ────────────────────────────────────────────────────────
    cam_manager.stop_all()
    cv2.destroyAllWindows()

    stats = logger.get_stats()
    print("\n" + "=" * 65)
    print(f"  Session ended | Total violations: {stats['total']}")
    print(f"  By type  : {stats['by_type']}")
    print(f"  By camera: {stats['by_camera']}")
    print(f"  Log      : {os.path.abspath(LOG_CFG['log_dir'])}/violations.csv")
    print("=" * 65)


if __name__ == "__main__":
    main()
