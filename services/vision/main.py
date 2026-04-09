"""
main.py — Vision Service entry point

Pipeline:
  Video frame → Detector (every N frames) → Re-ID Tracker → Motion Analyzer
  → Kafka producer (equipment.detections + equipment.events)

Detection backends (set DETECTION_BACKEND in .env):
  roboflow   — Roboflow hosted API
  yolov8     — Local YOLOv8 detection model (boxes only)
  yolov8seg  — Local YOLOv8-seg model / besti.pt (boxes + masks) ← recommended
  mock       — Synthetic detections for offline testing

When yolov8seg is used each Track carries a segmentation mask which is
forwarded to MotionAnalyzer.update() so flow is computed only on the
actual object pixels — not the whole bounding-box rectangle.

Also serves annotated frames as MJPEG on http://0.0.0.0:8001/video
"""
from __future__ import annotations

import datetime
import json
import os
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Dict

_root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
if _root not in sys.path:
    sys.path.insert(0, _root)

import _path_setup  # noqa: F401
import cv2
import numpy as np
from loguru import logger

from config import settings
from detector import Detection, build_detector
from kafka_producer import KafkaProducer
from motion_analyzer import MotionAnalyzer
from tracker import ReIDTracker


# ── Global latest annotated frame (shared with MJPEG server) ─
_latest_frame: bytes = b""
_frame_lock = threading.Lock()


# ── MJPEG HTTP server ─────────────────────────────────────────

class MJPEGHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/video":
            self.send_response(404)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        try:
            while True:
                with _frame_lock:
                    frame_data = _latest_frame
                if frame_data:
                    self.wfile.write(b"--frame\r\n")
                    self.wfile.write(b"Content-Type: image/jpeg\r\n\r\n")
                    self.wfile.write(frame_data)
                    self.wfile.write(b"\r\n")
                time.sleep(0.033)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, *args):
        pass


def start_mjpeg_server(port: int = 8001):
    server = HTTPServer(("0.0.0.0", port), MJPEGHandler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    logger.info(f"MJPEG server running on http://0.0.0.0:{port}/video")


# ── Annotation helpers ────────────────────────────────────────

# Colors for every class in the 13-class besti.pt model (BGR)
CLASS_COLORS = {
    "worker":          (0,   200, 255),
    "static_crane":    (255, 100,   0),
    "hanging_head":    (0,   255, 128),
    "crane":           (200,   0, 255),
    "roller":          (0,   128, 255),
    "bulldozer":       (255, 255,   0),
    "excavator":       (0,    80, 200),
    "dump_truck":      (0,   200, 200),
    "wheel_loader":    (180,   0, 180),
    "pump_truck":      (0,   255, 255),
    "concrete_mixer":  (0,   140, 255),
    "pile_driving":    (255,   0, 128),
    "other_vehicle":   (120, 120, 120),
}

ACTIVITY_COLORS = {
    "DIGGING":  (0,   200, 255),
    "SWINGING": (0,   255, 200),
    "DUMPING":  (0,    80, 255),
    "MOVING":   (200, 255,   0),
    "WAITING":  (120, 120, 120),
    "PRESENT":  (255, 200,   0),
}

MASK_ALPHA = 0.35   # transparency for segmentation mask overlay


def annotate_frame(
    frame: np.ndarray,
    tracks_data: list,
    frame_idx: int,
    fps: float,
) -> np.ndarray:
    out     = frame.copy()
    overlay = frame.copy()
    ts      = frame_idx / max(fps, 1)

    for item in tracks_data:
        tid      = item["track_id"]
        cls      = item["equipment_type"]
        bbox     = item["bbox"]
        is_active = item["is_active"]
        activity  = item["activity"]
        mask_np   = item.get("_mask")   # internal key, not serialised to Kafka

        x1, y1 = int(bbox["x1"]), int(bbox["y1"])
        x2, y2 = int(bbox["x2"]), int(bbox["y2"])
        color   = CLASS_COLORS.get(cls, (200, 200, 200))

        # Draw segmentation mask fill when available
        if mask_np is not None:
            mask_bool = mask_np > 127
            overlay[mask_bool] = (
                np.array(color, dtype=np.float32) * MASK_ALPHA
                + overlay[mask_bool].astype(np.float32) * (1 - MASK_ALPHA)
            ).astype(np.uint8)
            contours, _ = cv2.findContours(
                mask_np, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(out, contours, -1, color, 2)

        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)

        status    = "ACTIVE" if is_active else "IDLE"
        # Extract just the number from track_id (e.g., "excavator_004" → "#004")
        match = re.search(r'_([0-9]+)$', tid)
        short_id = f"#{match.group(1)}" if match else tid
        label     = f"{cls}_{short_id} | {activity} | {status}"
        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (x1, y1 - lh - 8), (x1 + lw + 6, y1), color, -1)
        cv2.putText(out, label, (x1 + 3, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

    # Blend mask overlay
    out = cv2.addWeighted(overlay, MASK_ALPHA, out, 1 - MASK_ALPHA, 0)

    ts_label = f"Frame {frame_idx} | {ts:.1f}s"
    cv2.putText(out, ts_label, (10, out.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
    return out


# ── Event tracker ─────────────────────────────────────────────

class StateTracker:
    def __init__(self):
        self._states:      Dict[str, str]   = {}
        self._state_start: Dict[str, float] = {}

    def update(self, track_id: str, activity: str, ts: float):
        prev = self._states.get(track_id)
        if prev != activity:
            duration = ts - self._state_start.get(track_id, ts)
            event = {
                "timestamp": datetime.datetime.utcnow().isoformat() + "Z",
                "track_id":  track_id,
                "event":     "STATE_CHANGE",
                "from":      prev,
                "to":        activity,
                "duration_seconds": round(duration, 2),
            }
            self._states[track_id]      = activity
            self._state_start[track_id] = ts
            return event
        return None


# ── Main pipeline ─────────────────────────────────────────────

def run():
    logger.info("Vision Service starting...")
    logger.info(f"Detection backend: {settings.detection_backend}")
    start_mjpeg_server(port=8001)

    detector      = build_detector()
    tracker       = ReIDTracker()
    kafka         = KafkaProducer()
    state_tracker = StateTracker()

    motion_analyzers: Dict[str, MotionAnalyzer] = {}
    video_writer = None  # Will be initialized after cap opens

    cap = cv2.VideoCapture(settings.video_path)
    if not cap.isOpened():
        logger.error(f"Cannot open video: {settings.video_path}")
        sys.exit(1)

    fps   = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    logger.info(f"Video: {total} frames @ {fps:.1f} FPS — {settings.video_path}")
    logger.info(f"Inference every {settings.infer_every_n_frames} frames")

    # Setup video writer to save processed output
    data_dir = os.path.join(_root, "data")
    os.makedirs(data_dir, exist_ok=True)
    video_name = os.path.splitext(os.path.basename(settings.video_path))[0]
    output_path = os.path.join(data_dir, f"{video_name}_processed.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video_writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    logger.info(f"Saving processed video to: {output_path}")

    frame_idx       = 0
    last_detections = []

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                logger.info("Video ended — looping")
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                frame_idx = 0
                continue

            if frame_idx % settings.infer_every_n_frames == 0:
                last_detections = detector.detect(frame)

            active_tracks = tracker.update(frame, last_detections)

            timestamp  = datetime.datetime.utcnow().isoformat() + "Z"
            tracks_data = []

            # Collect raw motion results
            raw_results = []
            for track in active_tracks:
                tid = track.track_id
                cls = track.equipment_type

                if tid not in motion_analyzers:
                    motion_analyzers[tid] = MotionAnalyzer(
                        tid,
                        idle_confirm=settings.idle_confirm_frames,
                    )

                result = motion_analyzers[tid].update(
                    frame,
                    track.bbox,
                    cls,
                    mask=track.mask,
                )
                raw_results.append(result)

            # Apply cross-object interaction check
            from motion_analyzer import cross_object_check
            final_results = cross_object_check(raw_results)

            # Map back to tracks
            result_by_tid = {r.track_id: r for r in final_results}

            for track in active_tracks:
                tid = track.track_id
                cls = track.equipment_type
                result = result_by_tid[tid]

                detection_msg = {
                    "timestamp":      timestamp,
                    "frame_idx":      frame_idx,
                    "track_id":       tid,
                    "equipment_type": cls,
                    "confidence":     round(track.confidence, 3),
                    "bbox": {
                        "x1": round(track.bbox[0], 1),
                        "y1": round(track.bbox[1], 1),
                        "x2": round(track.bbox[2], 1),
                        "y2": round(track.bbox[3], 1),
                    },
                    "is_active": result.is_active,
                    "activity":  result.activity,
                    "motion": {
                        "flow_magnitude":    round(result.mask_flow,    2),
                        "arm_region_flow":   round(result.angle_delta,   2),
                        "body_region_flow":  round(result.aspect_delta,  2),
                        "bbox_displacement": round(result.bbox_displacement, 2),
                        "mask_used":         result.mask_used,
                    },
                    # Internal key for annotation only — stripped before Kafka send
                    "_mask": track.mask,
                }

                # Send to Kafka (without internal keys)
                kafka_msg = {k: v for k, v in detection_msg.items() if not k.startswith("_")}
                kafka.send(settings.kafka_topic_detections, kafka_msg, key=tid)

                event = state_tracker.update(tid, result.activity, frame_idx / fps)
                if event:
                    kafka.send(settings.kafka_topic_events, event, key=tid)
                    logger.debug(f"State change: {tid} {event['from']} → {event['to']}")

                tracks_data.append(detection_msg)

            # Clean up stale analyzers
            active_ids = {t.track_id for t in active_tracks}
            for tid in [t for t in motion_analyzers if t not in active_ids]:
                del motion_analyzers[tid]

            # Annotate and publish to MJPEG
            annotated = annotate_frame(frame, tracks_data, frame_idx, fps)
            _, jpeg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
            with _frame_lock:
                global _latest_frame
                _latest_frame = jpeg.tobytes()

            # Save to output video file
            video_writer.write(annotated)

            frame_idx += 1

            if frame_idx % 100 == 0:
                logger.info(f"Frame {frame_idx} | Active tracks: {len(active_tracks)}")
                kafka.flush()

    except KeyboardInterrupt:
        logger.info("Shutting down Vision Service...")
    finally:
        # Cleanup resources
        if video_writer:
            video_writer.release()
            logger.info(f"Video saved to: {output_path}")
        cap.release()
        logger.info("Vision Service stopped")


if __name__ == "__main__":
    run()
