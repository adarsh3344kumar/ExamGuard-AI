"""
app.py
------
Flask REST API + Live Dashboard for Smart Exam CCTV Proctoring System.

Endpoints:
  GET  /                      → HTML dashboard
  GET  /api/logs              → Violation records (filterable)
  GET  /api/stats             → Global + per-camera statistics
  GET  /api/cameras           → Camera online/offline status
  DELETE /api/logs            → Clear violation log

Run:
    python app.py
    Open: http://localhost:5000
"""

import os
import json
import config
from flask import Flask, jsonify, render_template, request
from utils.logger import ViolationLogger

app = Flask(__name__)

# Reads the same CSV that main.py writes to
logger = ViolationLogger(
    log_dir          = config.LOGGING["log_dir"],
    filename         = config.LOGGING["csv_filename"],
    cooldown_seconds = 0,
    save_snapshots   = False,
)


# ── Camera status registry ────────────────────────────────────────────────────
# In production this would be populated from a shared state manager.
# Here we provide metadata so the dashboard can list all configured cameras.

_CAMERA_META = {
    cam["id"]: {"id": cam["id"], "name": cam.get("name", cam["id"]),
                "url_hint": str(cam["url"])[:30] + "…",
                "enabled": cam.get("enabled", True)}
    for cam in config.CAMERAS
}


# ─────────────────────────────────────────────────────────────────────────────

@app.route("/")
def dashboard():
    return render_template("dashboard.html")


@app.route("/api/logs", methods=["GET"])
def get_logs():
    """
    Returns violation records as JSON.
    Query params: camera_id, event_type, severity, limit
    """
    records  = logger.read_all()
    cam_id   = request.args.get("camera_id",  "").upper()
    etype    = request.args.get("event_type", "").upper()
    severity = request.args.get("severity",   "").upper()
    limit    = int(request.args.get("limit", 500))

    if cam_id  : records = [r for r in records if r.get("camera_id")   == cam_id]
    if etype   : records = [r for r in records if r.get("event_type")  == etype]
    if severity: records = [r for r in records if r.get("severity")    == severity]

    records = list(reversed(records))[:limit]
    return jsonify({"success": True, "count": len(records), "records": records})


@app.route("/api/stats", methods=["GET"])
def get_stats():
    stats = logger.get_stats()
    return jsonify({"success": True, **stats})


@app.route("/api/cameras", methods=["GET"])
def get_cameras():
    """Return list of configured cameras with static metadata."""
    cameras = list(_CAMERA_META.values())
    return jsonify({"success": True, "count": len(cameras), "cameras": cameras})


@app.route("/api/logs", methods=["DELETE"])
def clear_logs():
    try:
        logger.clear()
        return jsonify({"success": True, "message": "Logs cleared."})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    host = config.FLASK["host"]
    port = config.FLASK["port"]
    print("=" * 55)
    print(f"  CCTV Proctor Dashboard  →  http://localhost:{port}")
    print("=" * 55)
    app.run(host=host, port=port, debug=config.FLASK["debug"])
