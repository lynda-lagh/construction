"""
tracker.py — Re-ID Tracker

Two-stage matching:
1. IoU matching (fast, handles normal movement)
2. Appearance embedding fallback (handles re-entry after occlusion)

Track IDs are stable strings: "excavator_001", "dump_truck_002", etc.
Tracks are held for MAX_AGE frames after last detection before deletion.

Mask support: when a Detection carries a segmentation mask (from besti.pt /
YOLOv8SegDetector) the mask is stored on the Track and forwarded to the
MotionAnalyzer for more accurate optical-flow zone computation.
"""
from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from loguru import logger

from detector import Detection


MAX_AGE             = 30    # frames to keep a lost track alive
IOU_THRESHOLD       = 0.1   # minimum IoU for primary match (lowered for moving objects)
APPEARANCE_THRESHOLD = 0.4  # cosine distance threshold for fallback match


@dataclass
class Track:
    """Represents a tracked equipment instance."""
    track_id:       str
    equipment_type: str
    bbox:           Tuple[float, float, float, float]   # x1, y1, x2, y2
    confidence:     float
    age:            int                  = 0
    hits:           int                  = 1
    first_seen:     float                = field(default_factory=time.time)
    last_seen:      float                = field(default_factory=time.time)
    appearance:     Optional[np.ndarray] = field(default=None, repr=False)
    # Latest segmentation mask (H×W uint8 0/255). None for bbox-only backends.
    mask:           Optional[np.ndarray] = field(default=None, repr=False)
    # Motion prediction
    velocity:       Tuple[float, float] = field(default=(0.0, 0.0))  # (vx, vy) in pixels/frame
    # Class stability: lock class after N hits to prevent YOLO flickering
    _class_confirmed: bool = field(default=False, repr=False)
    _class_history:   Dict[str, int] = field(default_factory=lambda: defaultdict(int), repr=False)


class ReIDTracker:
    """
    Maintains stable track IDs across frames.

    Usage:
        tracker = ReIDTracker()
        tracks = tracker.update(frame, detections)
        for track in tracks:
            print(track.track_id, track.bbox, track.mask)
    """

    def __init__(self):
        self._tracks: Dict[str, Track] = {}
        self._class_counters: Dict[str, int] = defaultdict(int)

    # ── Public API ───────────────────────────────────────────

    def update(self, frame: np.ndarray, detections: List[Detection]) -> List[Track]:
        # Age existing tracks and decay velocity
        for t in self._tracks.values():
            t.age += 1
            # Decay velocity when not matched (helps with prediction but prevents runaway)
            t.velocity = (t.velocity[0] * 0.9, t.velocity[1] * 0.9)

        if not detections:
            self._prune_old_tracks()
            return self._active_tracks()

        # Stage 1: IoU matching
        unmatched_dets, matched_ids = self._iou_match(detections)

        # Stage 2: Appearance matching for unmatched detections
        remaining_dets = []
        for det in unmatched_dets:
            embedding = self._compute_appearance(frame, det)
            match_id  = self._appearance_match(embedding, det.class_name)
            if match_id:
                self._update_track(match_id, det, embedding)
                matched_ids.add(match_id)
            else:
                remaining_dets.append((det, embedding))

        # Create new tracks for truly unmatched detections
        for det, embedding in remaining_dets:
            self._create_track(det, embedding)

        self._prune_old_tracks()
        return self._active_tracks()

    @property
    def track_count(self) -> int:
        return len(self._tracks)

    # ── Internal matching ─────────────────────────────────────

    def _iou_match(
        self, detections: List[Detection]
    ) -> Tuple[List[Detection], set]:
        unmatched  = []
        matched_ids = set()

        for det in detections:
            best_iou = IOU_THRESHOLD
            best_id  = None

            for tid, track in self._tracks.items():
                if tid in matched_ids:
                    continue
                
                # Match purely by position (ignore class names - track keeps first class forever)
                # Check IoU with current track bbox
                iou = _compute_iou(det.bbox, track.bbox)
                
                # Also check IoU with predicted bbox (motion compensation)
                if track.velocity != (0.0, 0.0):
                    pred_bbox = self._predict_bbox(track)
                    pred_iou = _compute_iou(det.bbox, pred_bbox)
                    iou = max(iou, pred_iou)  # Use the better of current or predicted
                
                if iou > best_iou:
                    best_iou = iou
                    best_id  = tid

            if best_id:
                embedding = self._compute_appearance(None, det)
                self._update_track(best_id, det, embedding)
                matched_ids.add(best_id)
            else:
                unmatched.append(det)

        return unmatched, matched_ids

    def _appearance_match(
        self, embedding: np.ndarray, class_name: str
    ) -> Optional[str]:
        if embedding is None:
            return None

        best_dist = APPEARANCE_THRESHOLD
        best_id   = None

        for tid, track in self._tracks.items():
            if track.age == 0:
                continue
            if track.appearance is None:
                continue
            
            # Match purely by appearance (ignore class - track keeps first class forever)
            dist = _cosine_distance(embedding, track.appearance)
            if dist < best_dist:
                best_dist = dist
                best_id   = tid

        return best_id

    # ── Track lifecycle ───────────────────────────────────────

    def _create_track(self, det: Detection, embedding: Optional[np.ndarray]):
        # Check for duplicate: existing track at same position (even if different class)
        DUPLICATE_IOU_THRESHOLD = 0.5
        for tid, track in self._tracks.items():
            iou = _compute_iou(det.bbox, track.bbox)
            if iou > DUPLICATE_IOU_THRESHOLD:
                # This is likely the same object, match to existing track
                logger.debug(
                    f"Duplicate prevention: {det.class_name} detection matched to {tid} "
                    f"(IoU={iou:.2f})"
                )
                self._update_track(tid, det, embedding)
                return
        
        # No duplicate found, create new track
        self._class_counters[det.class_name] += 1
        track_id = f"{det.class_name}_{self._class_counters[det.class_name]:03d}"
        track = Track(
            track_id       = track_id,
            equipment_type = det.class_name,
            bbox           = (det.x1, det.y1, det.x2, det.y2),
            confidence     = det.confidence,
            appearance     = embedding,
            mask           = det.mask,   # None for non-seg backends
        )
        # Initialize class history
        track._class_history[det.class_name] = 1
        self._tracks[track_id] = track
        logger.debug(f"New track: {track_id}  mask={'yes' if det.mask is not None else 'no'}")

    def _update_track(
        self, track_id: str, det: Detection, embedding: Optional[np.ndarray]
    ):
        track = self._tracks[track_id]
        
        # Track what YOLO detected this frame (for debugging only)
        # Class name NEVER changes - track keeps first detected class forever
        if det.class_name != track.equipment_type:
            logger.debug(
                f"Track {track_id}: YOLO says '{det.class_name}' but keeping '{track.equipment_type}'"
            )
        
        # Calculate velocity for motion prediction
        if track.age == 0:  # Only update velocity when track was active last frame
            old_cx = (track.bbox[0] + track.bbox[2]) / 2
            old_cy = (track.bbox[1] + track.bbox[3]) / 2
            new_cx = (det.x1 + det.x2) / 2
            new_cy = (det.y1 + det.y2) / 2
            track.velocity = (new_cx - old_cx, new_cy - old_cy)
        
        track.bbox      = (det.x1, det.y1, det.x2, det.y2)
        track.confidence = det.confidence
        track.age       = 0
        track.hits     += 1
        track.last_seen = time.time()
        track.mask      = det.mask   # always update to latest mask

        if embedding is not None:
            if track.appearance is not None:
                track.appearance = 0.8 * track.appearance + 0.2 * embedding
            else:
                track.appearance = embedding

    def _predict_bbox(self, track: Track) -> Tuple[float, float, float, float]:
        """Predict where the track bbox will be based on velocity."""
        x1, y1, x2, y2 = track.bbox
        vx, vy = track.velocity
        width = x2 - x1
        height = y2 - y1
        
        # Predict center position
        cx = (x1 + x2) / 2 + vx
        cy = (y1 + y2) / 2 + vy
        
        # Return predicted bbox
        return (cx - width/2, cy - height/2, cx + width/2, cy + height/2)

    def _prune_old_tracks(self):
        to_delete = [tid for tid, t in self._tracks.items() if t.age > MAX_AGE]
        for tid in to_delete:
            logger.debug(f"Track expired: {tid}")
            del self._tracks[tid]

    def _active_tracks(self) -> List[Track]:
        return [t for t in self._tracks.values() if t.age == 0]

    # ── Appearance embedding ──────────────────────────────────

    @staticmethod
    def _compute_appearance(
        frame: Optional[np.ndarray], det: Detection
    ) -> Optional[np.ndarray]:
        if frame is None:
            return None
        fh, fw = frame.shape[:2]
        x1 = max(0, int(det.x1))
        y1 = max(0, int(det.y1))
        x2 = min(fw, int(det.x2))
        y2 = min(fh, int(det.y2))
        if x2 <= x1 or y2 <= y1:
            return None
        crop = frame[y1:y2, x1:x2]
        hsv  = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
        hist = cv2.normalize(hist, hist).flatten()
        return hist.astype(np.float32)


# ── Utility functions ─────────────────────────────────────────

def _compute_iou(bbox_a: Tuple, bbox_b: Tuple) -> float:
    ax1, ay1, ax2, ay2 = bbox_a
    bx1, by1, bx2, by2 = bbox_b
    ix1 = max(ax1, bx1);  iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2);  iy2 = min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union  = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom < 1e-8:
        return 1.0
    return 1.0 - float(np.dot(a, b) / denom)
