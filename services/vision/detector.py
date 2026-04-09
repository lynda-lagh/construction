"""
detector.py — Detection backend abstraction
Supports:
  - roboflow   : Roboflow hosted API
  - yolov8     : Local YOLOv8 detection model  (bounding boxes only)
  - yolov8seg  : Local YOLOv8 segmentation model (besti.pt — masks + boxes)
  - mock       : Synthetic detections for local testing

Usage:
    detector = build_detector()
    predictions = detector.detect(frame)  # List[Detection]
"""
from __future__ import annotations

import base64
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional

import _path_setup  # noqa: F401
import cv2
import numpy as np
import requests
import torch
from loguru import logger

from config import settings


@dataclass
class Detection:
    """Normalised detection output — backend-agnostic."""
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float
    # Optional: binary mask (H×W uint8, same size as source frame).
    # Populated only by YOLOv8SegDetector; None for all other backends.
    mask: Optional[np.ndarray] = field(default=None, repr=False)

    @property
    def bbox(self) -> tuple:
        return (self.x1, self.y1, self.x2, self.y2)

    @property
    def center(self) -> tuple:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1


# ── Class name normalisation ──────────────────────────────────────────────────
# Covers both the 3-class pipeline (excavator / dump_truck / wheel_loader)
# AND the 13-class construction-site segmentation model (besti.pt).

EQUIPMENT_CLASSES = {"excavator", "dump_truck", "wheel_loader"}

# Extended aliases: raw model class name → normalised pipeline name.
# besti.pt classes: Worker, Static crane, Hanging head, Crane, Roller,
#                   Bulldozer, Excavator, Truck, Loader, Pump truck,
#                   Concrete mixer, Pile driving, Other vehicle
# STRICT class names per requirements:
# Static crane, Hanging head, Crane, Roller, Bulldozer, Excavator,
# Loader (wheel_loader), Pump truck, Concrete mixer, Pile driving, Other vehicles
CLASS_ALIASES = {
    # --- standard detection classes ---
    "excavator":        "excavator",
    "dump truck":       "dump_truck",
    "dumptruck":        "dump_truck",
    "dump_truck":       "dump_truck",
    "wheel loader":     "wheel_loader",
    "wheelloader":      "wheel_loader",
    "wheel_loader":     "wheel_loader",
    "loader":           "wheel_loader",  # besti.pt 'Loader' → wheel_loader
    # --- besti.pt (13-class seg) → STRICT pipeline names ---
    "static crane":     "static_crane",
    "static_crane":     "static_crane",
    "hanging head":     "hanging_head",
    "hanging_head":     "hanging_head",
    "crane":            "crane",
    "roller":           "roller",
    "bulldozer":        "bulldozer",
    "truck":            "dump_truck",          # yolov8n generic 'truck' → dump_truck
    "pump truck":       "pump_truck",
    "pump_truck":       "pump_truck",
    "concrete mixer":   "concrete_mixer",
    "concrete_mixer":   "concrete_mixer",
    "pile driving":     "pile_driving",
    "pile_driving":     "pile_driving",
    "other vehicle":    "other_vehicle",       # Keep as other_vehicle per requirements
    "other_vehicle":    "other_vehicle",
    "other vehicles":   "other_vehicle",
}

# Full set of classes accepted downstream (motion analyzer, tracker, Kafka).
ALL_EQUIPMENT_CLASSES = EQUIPMENT_CLASSES | {
    "static_crane", "hanging_head", "crane", "roller",
    "bulldozer", "pump_truck", "concrete_mixer", "pile_driving",
    "other_vehicle",
}


def normalise_class(raw: str) -> Optional[str]:
    key = raw.lower().strip()
    if key == "worker":
        return None  # Filter out workers only
    return CLASS_ALIASES.get(key, key if key in ALL_EQUIPMENT_CLASSES else None)


def _repair_ultralytics_segment_head(model: torch.nn.Module) -> None:
    try:
        from ultralytics.nn.modules.head import Segment, Detect
        for module in model.model.modules():
            if isinstance(module, Segment) and not hasattr(module, "detect"):
                module.detect = Detect.forward
    except Exception:
        pass


# ── Abstract base ─────────────────────────────────────────────────────────────

class BaseDetector(ABC):
    @abstractmethod
    def detect(self, frame: np.ndarray) -> List[Detection]:
        ...


# ── Roboflow API backend ──────────────────────────────────────────────────────

class RoboflowDetector(BaseDetector):
    def __init__(self, api_key: str, endpoint: str, yolo_model_path: Optional[str] = None):
        self.api_key = api_key
        self.endpoint = endpoint
        self.yolo_model_path = yolo_model_path
        self.yolo_model = None
        if yolo_model_path:
            import torch
            from ultralytics import YOLO

            # Patch torch.load for PyTorch 2.6+ compatibility
            original_torch_load = torch.load
            def _patched_torch_load(f, *args, **kwargs):
                kwargs.setdefault("weights_only", False)
                return original_torch_load(f, *args, **kwargs)
            torch.load = _patched_torch_load

            try:
                self.yolo_model = YOLO(yolo_model_path)
                _repair_ultralytics_segment_head(self.yolo_model)
            finally:
                torch.load = original_torch_load
        logger.info(f"RoboflowDetector initialized: {endpoint}")

    def detect(self, frame: np.ndarray) -> List[Detection]:
        _, buf = cv2.imencode(".jpg", frame)
        b64 = base64.b64encode(buf).decode("utf-8")

        try:
            resp = requests.post(
                f"{self.endpoint}?api_key={self.api_key}",
                data=b64,
                headers={"Content-Type": "application/x-www-form-urlencoded"},
                timeout=5,
            )
            resp.raise_for_status()
            preds = resp.json().get("predictions", [])
            results = self._parse(preds)
            
            # If Roboflow returned results, enhance with segmentation masks
            if results and self.yolo_model:
                return self._add_masks_from_yolo(frame, results)
            elif results:
                return results
            # Fall through to YOLO fallback if Roboflow returned empty
        except requests.RequestException as e:
            logger.warning(f"Roboflow API error: {e}")
        
        # Fallback: use local YOLO model for detection + segmentation
        if self.yolo_model:
            logger.info("Falling back to local YOLO model for detection")
            return self._detect_with_yolo(frame)
        
        return []

    def _add_masks_from_yolo(self, frame: np.ndarray, results: List[Detection]) -> List[Detection]:
        """Add segmentation masks from YOLO to Roboflow detections via IoU matching."""
        yolo_results = self.yolo_model(frame, conf=0.25, iou=0.45)
        yolo_dets = []
        for r in yolo_results:
            boxes = r.boxes
            masks = r.masks
            for i, box in enumerate(boxes):
                cls_id = int(box.cls[0])
                cls_name = r.names[cls_id]
                cls = normalise_class(cls_name)
                if cls is None:
                    continue
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                mask_img = None
                if masks is not None and i < len(masks.data):
                    mask_tensor = masks.data[i].cpu().numpy()
                    mask_resized = cv2.resize(mask_tensor, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)
                    mask_img = (mask_resized > 0.5).astype(np.uint8) * 255
                yolo_dets.append({
                    'bbox': (x1, y1, x2, y2),
                    'mask': mask_img,
                    'class': cls
                })
        
        # Assign masks to Roboflow detections via IoU matching
        for det in results:
            best_iou = 0
            best_mask = None
            for yolo_det in yolo_dets:
                if yolo_det['class'] == det.class_name:
                    iou = self._calculate_iou(det.x1, det.y1, det.x2, det.y2, yolo_det['bbox'][0], yolo_det['bbox'][1], yolo_det['bbox'][2], yolo_det['bbox'][3])
                    if iou > best_iou:
                        best_iou = iou
                        best_mask = yolo_det['mask']
            det.mask = best_mask
        
        return results

    def _detect_with_yolo(self, frame: np.ndarray) -> List[Detection]:
        """Fallback: detect and segment using local YOLO model."""
        yolo_results = self.yolo_model(frame, conf=0.25, iou=0.45)
        results = []
        for r in yolo_results:
            boxes = r.boxes
            masks = r.masks
            for i, box in enumerate(boxes):
                cls_id = int(box.cls[0])
                cls_name = r.names[cls_id]
                cls = normalise_class(cls_name)
                if cls is None:
                    continue
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                mask_img = None
                if masks is not None and i < len(masks.data):
                    mask_tensor = masks.data[i].cpu().numpy()
                    mask_resized = cv2.resize(mask_tensor, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)
                    mask_img = (mask_resized > 0.5).astype(np.uint8) * 255
                results.append(Detection(
                    class_name=cls,
                    confidence=float(box.conf[0]),
                    x1=x1, y1=y1, x2=x2, y2=y2,
                    mask=mask_img,
                ))
        return results

    def _parse(self, preds: list) -> List[Detection]:
        results = []
        for p in preds:
            cls = normalise_class(p.get("class", ""))
            if cls is None:
                continue
            cx, cy = p.get("x", 0), p.get("y", 0)
            w, h = p.get("width", 0), p.get("height", 0)
            results.append(Detection(
                class_name=cls,
                confidence=p.get("confidence", 0),
                x1=cx - w / 2,
                y1=cy - h / 2,
                x2=cx + w / 2,
                y2=cy + h / 2,
            ))
        return results

    def _calculate_iou(self, x1a, y1a, x2a, y2a, x1b, y1b, x2b, y2b):
        inter_x1 = max(x1a, x1b)
        inter_y1 = max(y1a, y1b)
        inter_x2 = min(x2a, x2b)
        inter_y2 = min(y2a, y2b)
        inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
        area_a = (x2a - x1a) * (y2a - y1a)
        area_b = (x2b - x1b) * (y2b - y1b)
        union_area = area_a + area_b - inter_area
        return inter_area / union_area if union_area > 0 else 0

class YOLOv8Detector(BaseDetector):
    def __init__(self, model_path: str, conf_threshold: float = 0.4, segmentation_model_path: Optional[str] = None):
        try:
            import os
            import torch
            os.environ.setdefault("YOLO_OFFLINE", "1")
            
            # Patch torch.load to use weights_only=False before importing YOLO
            original_torch_load = torch.load
            def _patched_torch_load(f, *args, **kwargs):
                kwargs.setdefault("weights_only", False)
                return original_torch_load(f, *args, **kwargs)
            torch.load = _patched_torch_load
            
            try:
                from ultralytics import YOLO
                self.model = YOLO(model_path)
                self.conf = conf_threshold
                self.seg_model = None
                
                # Optionally load segmentation model for mask generation within bounding boxes
                if segmentation_model_path:
                    try:
                        self.seg_model = YOLO(segmentation_model_path)
                        _repair_ultralytics_segment_head(self.seg_model)
                        logger.info(f"YOLOv8Detector with segmentation enhancement: {segmentation_model_path}")
                    except Exception as e:
                        logger.warning(f"Failed to load segmentation model: {e}")
                
                logger.info(f"YOLOv8Detector (detection) initialized: {model_path}")
            finally:
                torch.load = original_torch_load
                
        except Exception as e:
            logger.error(f"Failed to load YOLO model: {e}")
            raise

    def detect(self, frame: np.ndarray) -> List[Detection]:
        results = self.model(frame, conf=self.conf, verbose=False)
        detections = []
        
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                cls_name = r.names[cls_id]
                cls = normalise_class(cls_name)
                if cls is None:
                    continue
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                
                # Get segmentation mask if available
                mask_img = None
                if self.seg_model:
                    mask_img = self._get_segmentation_mask(frame, x1, y1, x2, y2, cls)
                
                detections.append(Detection(
                    class_name=cls,
                    confidence=float(box.conf[0]),
                    x1=x1, y1=y1, x2=x2, y2=y2,
                    mask=mask_img,
                ))
        return detections

    def _get_segmentation_mask(self, frame: np.ndarray, x1: float, y1: float, x2: float, y2: float, cls: str) -> Optional[np.ndarray]:
        """Extract segmentation mask for a bounding box region using segmentation model."""
        try:
            frame_h, frame_w = frame.shape[:2]
            # Crop region slightly padded
            margin = 10
            crop_x1 = max(0, int(x1) - margin)
            crop_y1 = max(0, int(y1) - margin)
            crop_x2 = min(frame_w, int(x2) + margin)
            crop_y2 = min(frame_h, int(y2) + margin)
            
            crop = frame[crop_y1:crop_y2, crop_x1:crop_x2]
            
            # Run segmentation on crop
            seg_results = self.seg_model(crop, conf=0.25, verbose=False)
            full_mask = np.zeros((frame_h, frame_w), dtype=np.uint8)
            
            for r in seg_results:
                boxes = r.boxes
                masks = r.masks
                
                for i, box in enumerate(boxes):
                    cls_id = int(box.cls[0])
                    cls_name = r.names[cls_id]
                    seg_cls = normalise_class(cls_name)
                    
                    # Only use this mask if it matches the detection class
                    if seg_cls == cls and masks is not None and i < len(masks.data):
                        mask_tensor = masks.data[i].cpu().numpy()
                        mask_resized = cv2.resize(mask_tensor, (crop_x2 - crop_x1, crop_y2 - crop_y1), interpolation=cv2.INTER_NEAREST)
                        mask_binary = (mask_resized > 0.5).astype(np.uint8) * 255
                        full_mask[crop_y1:crop_y2, crop_x1:crop_x2] = np.maximum(full_mask[crop_y1:crop_y2, crop_x1:crop_x2], mask_binary)
            
            return full_mask if full_mask.any() else None
        except Exception as e:
            logger.debug(f"Segmentation mask extraction failed: {e}")
            return None


# ── YOLOv8-seg local segmentation backend (besti.pt) ─────────────────────────

class YOLOv8SegDetector(BaseDetector):
    """
    Uses a YOLOv8 *segmentation* model (e.g. besti.pt).

    Each Detection gets a full-resolution binary `mask` (uint8, 0/255)
    in addition to the bounding box.  The mask is used by MotionAnalyzer
    to restrict optical-flow computation to the actual object pixels,
    giving far more accurate arm-zone / body-zone flow estimates.
    """

    def __init__(self, model_path: str, conf_threshold: float = 0.35):
        import os
        os.environ.setdefault("YOLO_OFFLINE", "1")
        try:
            from ultralytics import YOLO

            # Patch torch.load / safe globals for PyTorch 2.6+ model checkpoints.
            original_torch_load = torch.load
            def _patched_torch_load(f, *args, **kwargs):
                kwargs.setdefault("weights_only", False)
                return original_torch_load(f, *args, **kwargs)
            torch.load = _patched_torch_load

            try:
                from ultralytics.nn.tasks import SegmentationModel
                from ultralytics.nn.modules.head import Segment
                from torch.nn.modules.container import Sequential
                from ultralytics.nn.modules.conv import Conv
                torch.serialization.add_safe_globals([SegmentationModel, Segment, Sequential, Conv])
            except Exception:
                pass

            try:
                self.model = YOLO(model_path)
                _repair_ultralytics_segment_head(self.model)
            finally:
                torch.load = original_torch_load

            self.conf = conf_threshold
            logger.info(
                f"YOLOv8SegDetector initialized: {model_path}  "
                f"task={self.model.task}  "
                f"classes={list(self.model.names.values())}"
            )
            if self.model.task != "segment":
                logger.warning(
                    "Model task is not 'segment' — mask data will be unavailable. "
                    "Use a -seg model for full mask support."
                )
        except Exception as e:
            logger.error(f"Failed to load YOLOv8-seg model: {e}")
            raise

    def detect(self, frame: np.ndarray) -> List[Detection]:
        frame_h, frame_w = frame.shape[:2]
        results = self.model(frame, conf=self.conf, verbose=False)
        detections = []

        for r in results:
            boxes = r.boxes
            masks = r.masks   # None if model is detection-only

            if boxes is None:
                continue

            for i, box in enumerate(boxes):
                cls_id = int(box.cls[0])
                cls_name = r.names[cls_id]
                cls = normalise_class(cls_name)
                if cls is None:
                    continue

                x1, y1, x2, y2 = box.xyxy[0].tolist()

                # Build full-resolution binary mask when available
                mask_img: Optional[np.ndarray] = None
                if masks is not None and i < len(masks.data):
                    mask_tensor = masks.data[i].cpu().numpy()  # (H_m, W_m) float
                    mask_resized = cv2.resize(
                        mask_tensor, (frame_w, frame_h),
                        interpolation=cv2.INTER_NEAREST,
                    )
                    mask_img = (mask_resized > 0.5).astype(np.uint8) * 255

                detections.append(Detection(
                    class_name=cls,
                    confidence=float(box.conf[0]),
                    x1=x1, y1=y1, x2=x2, y2=y2,
                    mask=mask_img,
                ))

        return detections


# ── Custom / placeholder backend ──────────────────────────────────────────────

class CustomDetector(BaseDetector):
    """Placeholder for a future custom-trained model."""
    def __init__(self, model_path: str):
        logger.warning("CustomDetector is a placeholder — no model loaded")
        self.model_path = model_path

    def detect(self, frame: np.ndarray) -> List[Detection]:
        logger.warning("CustomDetector.detect() not implemented")
        return []


# ── Mock detector (for local testing without any model) ───────────────────────

class MockDetector(BaseDetector):
    """
    Deterministic mock detector for local testing when no model or API key
    is available. Generates synthetic detections that move across the frame
    so the full motion/tracking/Kafka pipeline can be validated end-to-end.
    """
    def __init__(self):
        logger.warning(
            "⚠️  Using MockDetector — no real detections. "
            "Set ROBOFLOW_API_KEY or DETECTION_BACKEND=yolov8seg for real results."
        )
        self._frame = 0

    def detect(self, frame: np.ndarray) -> List[Detection]:
        h, w = frame.shape[:2]
        self._frame += 1
        t = self._frame / 30.0

        import math
        detections = []

        ex = int(w * 0.25 + 30 * math.sin(t * 0.5))
        ey = int(h * 0.4)
        detections.append(Detection(
            class_name="excavator", confidence=0.91,
            x1=ex - 80, y1=ey - 60, x2=ex + 80, y2=ey + 60,
        ))

        tx = int((w * 0.6 + t * 20) % w)
        ty = int(h * 0.6)
        detections.append(Detection(
            class_name="dump_truck", confidence=0.87,
            x1=tx - 70, y1=ty - 40, x2=tx + 70, y2=ty + 40,
        ))

        return detections


# ── Factory ───────────────────────────────────────────────────────────────────

def build_detector(backend: str = None) -> BaseDetector:
    """
    Build and return the appropriate detector.

    backend options:
        roboflow   — Roboflow hosted API (requires ROBOFLOW_API_KEY in .env)
        yolov8     — Local YOLOv8 detection model  (boxes only)
        yolov8seg  — Local YOLOv8-seg model, e.g. besti.pt (boxes + masks) ← recommended
        mock       — Synthetic detections for offline testing
    """
    backend = backend or settings.detection_backend
    logger.info(f"Building detector backend: {backend}")

    if backend == "roboflow":
        api_key = settings.roboflow_api_key
        if not api_key:
            logger.warning(
                "ROBOFLOW_API_KEY is not set. Falling back to MockDetector."
            )
            return MockDetector()
        return RoboflowDetector(
            api_key=api_key,
            endpoint=settings.roboflow_model_endpoint,
            yolo_model_path=settings.yolo_model_path,
        )

    elif backend == "yolov8":
        return YOLOv8Detector(
            model_path=settings.yolo_model_path,
            segmentation_model_path=settings.yolo_segmentation_model_path or None,
        )

    elif backend == "yolov8seg":
        return YOLOv8SegDetector(model_path=settings.yolo_segmentation_model_path)

    elif backend == "custom":
        return CustomDetector(model_path=settings.yolo_model_path)

    elif backend == "mock":
        return MockDetector()

    else:
        raise ValueError(
            f"Unknown detection backend: {backend!r}. "
            "Choose from: roboflow | yolov8 | yolov8seg | mock"
        )
