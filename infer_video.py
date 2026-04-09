"""
YOLOv8m-seg — Video Inference Script
Model  : mocs_yolov8seg7  (13 construction-site classes)
Task   : instance segmentation
imgsz  : 640
Usage  : python infer_video.py
"""

import cv2
import numpy as np
from pathlib import Path
import torch
import os
os.environ["YOLO_OFFLINE"] = "1"
from ultralytics import YOLO

# ── PyTorch 2.6+ compatibility: allow loading weights without restrictions ───
_original_torch_load = torch.load

def _patched_torch_load(f, *args, **kwargs):
    """Fallback to weights_only=False if the file fails with weights_only=True"""
    if 'weights_only' not in kwargs:
        kwargs['weights_only'] = False
    return _original_torch_load(f, *args, **kwargs)

torch.load = _patched_torch_load

# ── Paths ────────────────────────────────────────────────────────────────────
MODEL_PATH = "./besti.pt"   # ← adjust to your model path
VIDEO_IN   = "./data/input_video.mp4"   # ← input video path
VIDEO_OUT  = "./data/output_video.mp4"  # ← output video path

# ── Config ───────────────────────────────────────────────────────────────────
CONF_THRESHOLD  = 0.35   # min confidence to show a detection
IOU_THRESHOLD   = 0.45   # NMS IoU threshold
SHOW_PREVIEW    = True   # show live window while processing (set False on headless)
MASK_ALPHA      = 0.40   # transparency of the filled segmentation mask

# ── Class colours (BGR) — one per class index ────────────────────────────────
CLASS_COLORS = [
    (0,   200, 255),   # 0  Worker          — yellow-orange
    (255, 100,   0),   # 1  Static crane     — blue
    (0,   255, 128),   # 2  Hanging head     — green
    (200,   0, 255),   # 3  Crane            — purple
    (0,   128, 255),   # 4  Roller           — orange
    (255, 255,   0),   # 5  Bulldozer        — cyan
    (0,   80,  200),   # 6  Excavator        — dark orange
    (0,   200, 200),   # 7  Truck            — gold
    (180,   0, 180),   # 8  Loader           — dark purple
    (0,   255, 255),   # 9  Pump truck       — bright cyan
    (0,   140, 255),   # 10 Concrete mixer   — sky blue
    (255,   0, 128),   # 11 Pile driving     — pink
    (120, 120, 120),   # 12 Other vehicle    — grey
]

# ── Load model ───────────────────────────────────────────────────────────────
print("Loading model …")
model = YOLO(MODEL_PATH)
print(f"  Task   : {model.task}")
print(f"  Classes: {list(model.names.values())}\n")


def draw_results(frame: np.ndarray, result) -> np.ndarray:
    """Overlay masks, boxes, and labels on a single frame."""
    overlay = frame.copy()
    h, w = frame.shape[:2]

    boxes  = result.boxes
    masks  = result.masks  # None if no detections

    if boxes is None or len(boxes) == 0:
        return frame

    for i, box in enumerate(boxes):
        cls_id = int(box.cls[0])
        conf   = float(box.conf[0])
        label  = f"{model.names[cls_id]} {conf:.2f}"
        color  = CLASS_COLORS[cls_id % len(CLASS_COLORS)]

        # ── Segmentation mask ────────────────────────────────────────────────
        if masks is not None and i < len(masks.data):
            mask_tensor = masks.data[i]          # shape: (H_mask, W_mask)
            mask_np     = mask_tensor.cpu().numpy()
            mask_resized = cv2.resize(mask_np, (w, h), interpolation=cv2.INTER_NEAREST)
            mask_bool    = mask_resized > 0.5

            overlay[mask_bool] = (
                np.array(color, dtype=np.float32) * MASK_ALPHA
                + overlay[mask_bool].astype(np.float32) * (1 - MASK_ALPHA)
            ).astype(np.uint8)

            # mask contour
            contours, _ = cv2.findContours(
                mask_bool.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(frame, contours, -1, color, 2)

        # ── Bounding box ─────────────────────────────────────────────────────
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # ── Label background + text ──────────────────────────────────────────
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        ty = max(y1 - 4, th + 4)
        cv2.rectangle(frame, (x1, ty - th - 4), (x1 + tw + 4, ty + baseline), color, -1)
        cv2.putText(
            frame, label,
            (x1 + 2, ty - 2),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55,
            (0, 0, 0), 1, cv2.LINE_AA
        )

    # Blend mask overlay with frame
    frame = cv2.addWeighted(overlay, MASK_ALPHA, frame, 1 - MASK_ALPHA, 0)
    return frame


def main():
    cap = cv2.VideoCapture(VIDEO_IN)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {VIDEO_IN}")

    fps    = cap.get(cv2.CAP_PROP_FPS) or 25
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(VIDEO_OUT, fourcc, fps, (width, height))

    print(f"Video : {width}×{height}  {fps:.1f} fps  {total} frames")
    print(f"Output: {VIDEO_OUT}\n")

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # ── Run inference ────────────────────────────────────────────────────
        results = model.predict(
            source    = frame,
            imgsz     = 640,
            conf      = CONF_THRESHOLD,
            iou       = IOU_THRESHOLD,
            device    = 'cpu',       # Use 'cpu' (no CUDA available)
            verbose   = False,
        )

        annotated = draw_results(frame.copy(), results[0])

        # ── HUD: frame counter ───────────────────────────────────────────────
        cv2.putText(
            annotated,
            f"Frame {frame_idx+1}/{total}",
            (10, 28),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7,
            (255, 255, 255), 2, cv2.LINE_AA
        )

        writer.write(annotated)

        if SHOW_PREVIEW:
            cv2.imshow("YOLOv8-seg — Construction Site", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("Stopped by user.")
                break

        frame_idx += 1
        if frame_idx % 50 == 0:
            print(f"  Processed {frame_idx}/{total} frames …")

    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    print(f"\nDone! Saved → {VIDEO_OUT}")


if __name__ == "__main__":
    main()
