"""
camera_manager.py
-----------------
Manages individual CCTV/RTSP camera streams using threads.

Each CameraThread:
  - Opens an RTSP stream via OpenCV
  - Decodes frames into a queue (max 2 frames to avoid staleness)
  - Auto-reconnects with exponential back-off on failure
  - Exposes status: CONNECTING | ONLINE | OFFLINE | RECONNECTING | STOPPED

Usage:
    cam = CameraThread(config={"id": "CAM-01", "url": "rtsp://..."})
    cam.start()
    frame, ok = cam.get_frame()   # None if not yet available
    cam.stop()
"""

import cv2
import time
import threading
import logging
import queue
from enum import Enum
import numpy as np

# Module-level logger (does not conflict with utils/logger.py CSV logger)
log = logging.getLogger("CameraManager")
logging.basicConfig(
    level=logging.INFO,
    format="[%(levelname)s] %(name)s: %(message)s"
)


# ─────────────────────────────────────────────────────────────────────────────
#  Status enum
# ─────────────────────────────────────────────────────────────────────────────

class CameraStatus(Enum):
    CONNECTING   = "CONNECTING"
    ONLINE       = "ONLINE"
    RECONNECTING = "RECONNECTING"
    OFFLINE      = "OFFLINE"
    STOPPED      = "STOPPED"


# ─────────────────────────────────────────────────────────────────────────────
#  CameraThread
# ─────────────────────────────────────────────────────────────────────────────

class CameraThread(threading.Thread):
    """
    Runs in its own thread to continuously read frames from an RTSP stream.
    Provides a non-blocking get_frame() method for the main loop.
    """

    def __init__(self, config: dict,
                 frame_width : int = 1280,
                 frame_height: int = 720,
                 queue_maxsize: int = 2,
                 reconnect_initial_delay: float = 3.0,
                 reconnect_backoff: float = 2.0,
                 reconnect_max_delay: float = 60.0,
                 max_read_failures: int = 30):
        """
        Args:
            config : dict with at least "id" and "url" keys
        """
        super().__init__(daemon=True)
        self.cam_id   = config["id"]
        self.cam_name = config.get("name", self.cam_id)
        self.url      = config["url"]

        self.frame_width    = frame_width
        self.frame_height   = frame_height
        self.queue_maxsize  = queue_maxsize

        # Reconnect policy
        self._init_delay    = reconnect_initial_delay
        self._backoff       = reconnect_backoff
        self._max_delay     = reconnect_max_delay
        self._max_failures  = max_read_failures

        # Internal state
        self._status        = CameraStatus.CONNECTING
        self._status_lock   = threading.Lock()
        self._frame_queue   = queue.Queue(maxsize=queue_maxsize)
        self._stop_event    = threading.Event()
        self._cap           = None

        # Stats
        self.total_frames   = 0
        self.total_failures = 0
        self.connected_at   = None

    # ── Public API ─────────────────────────────────────────────────────

    @property
    def status(self) -> CameraStatus:
        with self._status_lock:
            return self._status

    @property
    def is_online(self) -> bool:
        return self.status == CameraStatus.ONLINE

    def get_frame(self) -> tuple[np.ndarray | None, bool]:
        """
        Non-blocking frame fetch.
        Returns (frame, True) if a fresh frame is available,
                (None, False) otherwise.
        """
        try:
            frame = self._frame_queue.get_nowait()
            return frame, True
        except queue.Empty:
            return None, False

    def stop(self):
        """Signal the thread to stop and release resources."""
        self._stop_event.set()
        log.info(f"[{self.cam_id}] Stop requested.")

    # ── Thread main loop ───────────────────────────────────────────────

    def run(self):
        delay = self._init_delay

        while not self._stop_event.is_set():
            log.info(f"[{self.cam_id}] Connecting → {self.url}")
            self._set_status(CameraStatus.CONNECTING)

            connected = self._open_stream()

            if not connected:
                self._set_status(CameraStatus.OFFLINE)
                log.warning(f"[{self.cam_id}] Failed to open stream. "
                            f"Retrying in {delay:.0f}s …")
                self._sleep_interruptible(delay)
                delay = min(delay * self._backoff, self._max_delay)
                continue

            # ── Successfully connected ─────────────────────────────────
            delay = self._init_delay    # reset back-off
            self._set_status(CameraStatus.ONLINE)
            self.connected_at = time.time()
            log.info(f"[{self.cam_id}] Stream ONLINE ✓")

            consecutive_failures = 0

            while not self._stop_event.is_set():
                ret, frame = self._cap.read()

                if not ret or frame is None:
                    consecutive_failures += 1
                    self.total_failures += 1

                    if consecutive_failures >= self._max_failures:
                        log.warning(
                            f"[{self.cam_id}] {consecutive_failures} "
                            "consecutive read failures — reconnecting …"
                        )
                        break  # exit inner loop → reconnect

                    time.sleep(0.05)
                    continue

                # ── Good frame ─────────────────────────────────────────
                consecutive_failures = 0
                self.total_frames += 1

                # Discard stale frame if queue full
                if self._frame_queue.full():
                    try:
                        self._frame_queue.get_nowait()
                    except queue.Empty:
                        pass

                self._frame_queue.put(frame)

        # ── Cleanup ────────────────────────────────────────────────────
        self._release()
        self._set_status(CameraStatus.STOPPED)
        log.info(f"[{self.cam_id}] Thread stopped.")

    # ── Internals ──────────────────────────────────────────────────────

    def _open_stream(self) -> bool:
        """Open the RTSP (or file/webcam) stream. Returns True on success."""
        self._release()

        # RTSP optimisation flags to reduce latency
        if isinstance(self.url, str) and self.url.lower().startswith("rtsp"):
            self._cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
            # Use TCP transport (more reliable than UDP for exam environments)
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        else:
            # Local file or webcam integer index
            self._cap = cv2.VideoCapture(self.url)

        if not self._cap.isOpened():
            return False

        # Request resolution
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  self.frame_width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
        self._cap.set(cv2.CAP_PROP_FPS, 25)

        return True

    def _release(self):
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

    def _set_status(self, new_status: CameraStatus):
        with self._status_lock:
            self._status = new_status

    def _sleep_interruptible(self, seconds: float):
        """Sleep that can be interrupted by stop_event."""
        deadline = time.time() + seconds
        while time.time() < deadline:
            if self._stop_event.is_set():
                break
            time.sleep(0.2)


# ─────────────────────────────────────────────────────────────────────────────
#  CameraManager  — manages the pool of CameraThreads
# ─────────────────────────────────────────────────────────────────────────────

class CameraManager:
    """
    Creates and manages a pool of CameraThread instances,
    one per camera defined in config.CAMERAS.
    """

    def __init__(self, camera_configs: list[dict],
                 stream_cfg: dict, reconnect_cfg: dict):
        self._cameras: dict[str, CameraThread] = {}

        for cam_cfg in camera_configs:
            if not cam_cfg.get("enabled", True):
                log.info(f"Skipping disabled camera: {cam_cfg['id']}")
                continue

            thread = CameraThread(
                config=cam_cfg,
                frame_width  = stream_cfg.get("frame_width",  1280),
                frame_height = stream_cfg.get("frame_height", 720),
                queue_maxsize= stream_cfg.get("queue_maxsize", 2),
                reconnect_initial_delay = reconnect_cfg.get("initial_delay_sec", 3),
                reconnect_backoff       = reconnect_cfg.get("backoff_multiplier", 2),
                reconnect_max_delay     = reconnect_cfg.get("max_delay_sec", 60),
                max_read_failures       = reconnect_cfg.get("max_read_failures", 30),
            )
            self._cameras[cam_cfg["id"]] = thread

    def start_all(self):
        """Start all camera threads."""
        for cam in self._cameras.values():
            cam.start()
            log.info(f"Started CameraThread: {cam.cam_id} ({cam.cam_name})")

    def stop_all(self):
        """Signal all threads to stop and wait for them."""
        for cam in self._cameras.values():
            cam.stop()
        for cam in self._cameras.values():
            cam.join(timeout=5)
        log.info("All camera threads stopped.")

    def get_all(self) -> dict[str, CameraThread]:
        return self._cameras

    def get_status_report(self) -> list[dict]:
        """Return status of every camera (used by Flask /api/cameras)."""
        return [
            {
                "id"            : cam.cam_id,
                "name"          : cam.cam_name,
                "status"        : cam.status.value,
                "total_frames"  : cam.total_frames,
                "total_failures": cam.total_failures,
                "connected_at"  : (cam.connected_at.__str__()
                                   if cam.connected_at else None),
            }
            for cam in self._cameras.values()
        ]
