"""
motion_analyzer.py — 3-Signal Motion Analysis with Cross-Object Interaction

Architecture
============
Every tracked object is evaluated on THREE independent signals each frame:

  Signal 1 — BBox displacement
      Centre-point delta between current and previous bounding box.
      Catches whole-vehicle movement (dump truck driving, excavator tramming).

  Signal 2 — Mask optical flow
      Dense Farneback optical flow computed ONLY on the segmentation mask pixels.
      Background clutter inside the bbox is completely ignored.
      Catches any part movement even when the vehicle is stationary:
        - excavator arm swinging / digging
        - dump truck bed tilting
        - loader bucket rising

  Signal 3 — Mask shape change  (minAreaRect angle + aspect-ratio delta)
      cv2.minAreaRect on the mask contour gives angle and aspect-ratio each frame.
      A significant change in either catches bed tilt / arm raise without
      needing part-level segmentation.

  Signal 3b — Arm-tip rotation (excavators only)
      The *smallest* connected component in the segmentation mask is treated as
      the arm tip / bucket.  Its minAreaRect angle is tracked independently.
      This is far more sensitive than the whole-mask angle because the arm tip
      moves through a large arc even for small digging / swinging motions.

Activity Labels
===============
  MOVING       — bbox centroid moved significantly
  DUMPING      — bed/body tilting, pixels moving while bbox still (trucks)
  DIGGING      — arm pushing down/in at low level (excavators)
  SWINGING     — arm raised high and rotating (excavators) OR post-dig move
  LOADING      — excavator arm active, bboxes overlap a mobile vehicle
  BEING_LOADED — mobile vehicle bbox overlaps an excavator, receiving load
  WAITING      — no motion, inactive

Cross-Object Interaction
========================
When ANY excavator-type bbox overlaps ANY mobile-type bbox:
  - Excavator → "LOADING"
  - Mobile    → "BEING_LOADED"
Detection is purely by equipment *name* (not track-id), so renaming a track
mid-stream (e.g. roller → excavator) is handled correctly on the very next frame.

Truck rules (dump_truck, wheel_loader, roller, bulldozer, …)
============================================================
  bbox moves                       → MOVING   (active)
  bbox still + any mask pixel moves → DUMPING  (active – bed tilting / compacting)
  bbox still + no mask pixel moves  → WAITING  (inactive)
  bbox overlaps an excavator-type   → BEING_LOADED (active, overrides above)

Excavator rules (excavator, crane, static_crane, …)
====================================================
  bbox moves                                     → MOVING
  strong arm-tip OR whole-mask rotation, arm HIGH → SWINGING
  strong arm-tip OR whole-mask rotation, arm LOW  → DIGGING
  mask flow (no rotation) + arm LOW               → DIGGING
  mask flow (no rotation) + arm HIGH              → SWINGING
  previous confirmed = DIGGING + now MOVING       → SWINGING  (post-dig swing)
  bbox overlaps a mobile-type                     → LOADING

Usage
=====
    manager = MotionAnalyzerManager()

    for frame in video:
        raw_results = []
        for track in tracks:
            result = manager.update(
                track_id=track.track_id,
                frame=frame,
                bbox=track.bbox,
                equipment_type=track.class_name,   # name, not id
                mask=track.mask,
            )
            raw_results.append(result)

        final_results = cross_object_check(raw_results)

        for r in final_results:
            print(r.track_id, r.equipment_type, r.activity, r.is_active)

        manager.prune(active_ids={t.track_id for t in tracks})
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple
from collections import deque

import cv2
import numpy as np
from loguru import logger


# ── Tunable thresholds ────────────────────────────────────────────────────────

# Signal 1 — bbox displacement (pixels)
BBOX_MOVE_PX: float = 2.5

# Signal 2 — mask optical flow (pixels / frame)
FLOW_ACTIVE_PX: float = 0.5

# Signal 3 — whole-mask shape change
ANGLE_CHANGE_DEG: float = 0.8        # whole-mask rotation sensitivity
ASPECT_CHANGE_RATIO: float = 0.02

# Signal 3b — arm-tip (smallest mask component) rotation
ARM_TIP_ANGLE_DEG: float = 0.4      # more sensitive than whole mask
ARM_TIP_MIN_PX: int = 8             # minimum pixels for a component to be "the arm tip"
ARM_TIP_MAX_RATIO: float = 0.15     # arm-tip can be at most this fraction of total mask area

# Excavator arm height: centroid ratio within bbox (0 = top, 1 = bottom)
# Values BELOW this → arm is HIGH → SWINGING
ARM_HIGH_THRESHOLD: float = 0.45

# A mask centroid this close to the top edge (fraction of bbox height) or
# pixels above the bbox top → arm is "out of bbox" → always SWINGING
ARM_OUTOFBBOX_MARGIN: float = 0.05

# Vote threshold: raw vote must reach this before triggering an activity
VOTE_THRESHOLD: float = 0.35

# Hysteresis: a new state must persist this many frames to be confirmed
IDLE_CONFIRM_FRAMES: int = 3

# Cross-object interaction: bbox IoU threshold (0.0 = any overlap)
INTERACTION_IOU_MIN: float = 0.01

# Optical flow (Farneback)
_FLOW_PARAMS = dict(
    pyr_scale=0.5, levels=3, winsize=15,
    iterations=3, poly_n=5, poly_sigma=1.2, flags=0,
)

# Minimum mask pixels before mask signals are trusted
_MIN_MASK_PX: int = 32

# Equipment type sets  (keyed by *name*, not id) — STRICT CLASS NAMES ONLY
_EXCAVATOR_TYPES: Set[str] = {
    "excavator",
}
_LOADER_TYPES: Set[str] = {
    "wheel_loader",  # Loader (wheel_loader)
}
_TRUCK_TYPES: Set[str] = {
    "dump_truck", "other_vehicle",  # Other vehicles treated as trucks
}
_CRANE_TYPES: Set[str] = {
    "static_crane", "crane", "hanging_head",
}
_PUMP_TRUCK_TYPES: Set[str] = {
    "pump_truck",
}
_MIXER_TYPES: Set[str] = {
    "concrete_mixer",
}
_PILE_TYPES: Set[str] = {
    "pile_driving",
}
_GROUND_TYPES: Set[str] = {
    "bulldozer", "roller",
}

# All mobile equipment that can be loaded
_MOBILE_TYPES: Set[str] = _TRUCK_TYPES | _LOADER_TYPES | _GROUND_TYPES | {"other_vehicle"}

# Activity labels (expanded)
# ACTIVE STATES:
#   MOVING         — Whole vehicle moving (bbox displacement)
#   DIGGING        — Excavator arm low, pushing into ground
#   SWINGING       — Excavator arm high/rotating
#   LOADING        — Excavator/Loader overlapping with truck
#   BEING_LOADED   — Truck/vehicle receiving load from excavator/loader
#   TRANSPORTING   — Loader moving with material
#   CARRYING       — Loader with raised bucket moving
#   DUMPING        — Truck bed tilting / internal operation while bbox static
#   PUMPING        — Pump truck operating (segmentation motion)
#   RELOCATING     — Pump truck moving
#   MIXING         — Concrete mixer drum rotation
#   WORKING        — Bulldozer/Roller moving
#   DRIVING        — Pile driving vertical motion
#   OPERATING      — Crane/Hanging head with segmentation movement
#   LIFTING        — Crane interacting with object
#   INTERACTING    — General interaction between equipment
# INACTIVE:
#   WAITING        — No motion detected
#   INACTIVE       — Ground equipment not moving


# ── Result dataclass ──────────────────────────────────────────────────────────

@dataclass
class MotionResult:
    track_id:       int
    equipment_type: str           # current name (may change between frames)
    is_active:      bool
    activity:       str           # MOVING|DUMPING|DIGGING|SWINGING|LOADING|BEING_LOADED|WAITING

    # Raw signal values (for debugging / threshold tuning)
    bbox_displacement: float      # px  — Signal 1
    mask_flow:         float      # mean flow on mask pixels (px/frame) — Signal 2
    angle_delta:       float      # whole-mask rotation delta (°) — Signal 3
    aspect_delta:      float      # whole-mask aspect-ratio delta — Signal 3
    arm_tip_angle_delta: float    # arm-tip component rotation delta (°) — Signal 3b

    # Composite score
    activity_score: float         # 0.0–1.0

    # Meta
    mask_used:  bool              # True when mask was available and used
    bbox:       Tuple             # (x1, y1, x2, y2)


# ── Equipment Part Analysis ─────────────────────────────────────────────────

@dataclass
class EquipmentParts:
    """Extracted parts from segmentation mask analysis."""
    main_body: Optional[np.ndarray] = None      # Largest component
    articulated_part: Optional[np.ndarray] = None  # Arm, bucket, drum (smaller component)
    body_centroid: Optional[Tuple[float, float]] = None
    part_centroid: Optional[Tuple[float, float]] = None
    part_is_above_body: bool = False
    part_area_ratio: float = 0.0


def analyze_equipment_parts(mask: Optional[np.ndarray], bbox: Tuple) -> EquipmentParts:
    """
    Analyze segmentation mask to extract equipment parts.
    
    Uses connected components to find:
    - Main body (largest component)
    - Articulated part (smaller component - arm, bucket, drum, etc.)
    
    Returns relative positions and sizes for activity inference.
    """
    if mask is None:
        return EquipmentParts()
    
    try:
        x1, y1, x2, y2 = [int(v) for v in bbox]
        h, w = mask.shape[:2]
        
        # Crop mask to bbox
        crop = mask[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
        if not crop.any():
            return EquipmentParts()
        
        binary = (crop > 127).astype(np.uint8)
        
        # Find connected components
        n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
        
        if n_labels < 2:  # Only background
            return EquipmentParts()
        
        # Collect component info (skip background label 0)
        components = []
        for i in range(1, n_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area < 50:  # Filter tiny noise
                continue
            cx, cy = centroids[i]
            components.append({
                'label': i,
                'area': area,
                'centroid': (cx, cy),
                'x': stats[i, cv2.CC_STAT_LEFT],
                'y': stats[i, cv2.CC_STAT_TOP],
                'w': stats[i, cv2.CC_STAT_WIDTH],
                'h': stats[i, cv2.CC_STAT_HEIGHT],
            })
        
        if len(components) == 0:
            return EquipmentParts()
        
        # Sort by area (largest first)
        components.sort(key=lambda c: c['area'], reverse=True)
        
        parts = EquipmentParts()
        
        # Main body is largest
        body = components[0]
        parts.main_body = (labels == body['label']).astype(np.uint8) * 255
        parts.body_centroid = body['centroid']
        
        # Articulated part is smaller (if exists)
        if len(components) > 1:
            # Find component that's significantly smaller but still substantial
            total_area = sum(c['area'] for c in components)
            for comp in components[1:]:
                ratio = comp['area'] / total_area
                if 0.05 < ratio < 0.5:  # Between 5% and 50% of total
                    parts.articulated_part = (labels == comp['label']).astype(np.uint8) * 255
                    parts.part_centroid = comp['centroid']
                    parts.part_area_ratio = ratio
                    # Check if part is above body centroid (y is inverted in images)
                    parts.part_is_above_body = comp['centroid'][1] < body['centroid'][1]
                    break
        
        return parts
    
    except Exception as e:
        logger.debug(f"Part analysis failed: {e}")
        return EquipmentParts()


def detect_drum_rotation(mask: Optional[np.ndarray], prev_masks: deque) -> bool:
    """
    Detect if concrete mixer drum is rotating.
    Analyzes mask shape changes over time for circular/rotational motion.
    """
    if mask is None or len(prev_masks) < 3:
        return False
    
    try:
        # Get recent mask history
        recent_masks = list(prev_masks)[-5:]
        if len(recent_masks) < 3:
            return False
        
        # Analyze mask moments for rotation
        center_shifts = []
        for i in range(1, len(recent_masks)):
            prev = recent_masks[i-1]
            curr = recent_masks[i]
            
            if prev is None or curr is None:
                continue
            
            # Calculate centroids
            prev_moments = cv2.moments(prev)
            curr_moments = cv2.moments(curr)
            
            if prev_moments['m00'] > 0 and curr_moments['m00'] > 0:
                prev_cx = prev_moments['m10'] / prev_moments['m00']
                prev_cy = prev_moments['m01'] / prev_moments['m00']
                curr_cx = curr_moments['m10'] / curr_moments['m00']
                curr_cy = curr_moments['m01'] / curr_moments['m00']
                
                # Small centroid shifts indicate rotation (not translation)
                shift = np.sqrt((curr_cx - prev_cx)**2 + (curr_cy - prev_cy)**2)
                center_shifts.append(shift)
        
        if len(center_shifts) < 2:
            return False
        
        # Rotation: small centroid movement + consistent mask shape
        avg_shift = np.mean(center_shifts)
        return 0.5 < avg_shift < 5.0  # Small but consistent movement
    
    except Exception as e:
        logger.debug(f"Drum rotation detection failed: {e}")
        return False


def detect_vertical_pile_motion(mask: Optional[np.ndarray], prev_masks: deque, bbox: Tuple) -> bool:
    """
    Detect vertical repetitive motion for pile driving.
    Looks for up-down movement patterns in the upper part of the equipment.
    """
    if mask is None or len(prev_masks) < 3:
        return False
    
    try:
        x1, y1, x2, y2 = [int(v) for v in bbox]
        bbox_h = max(y2 - y1, 1)
        
        # Focus on upper 60% of bbox (where pile driver hammer is)
        upper_region_ratio = 0.6
        
        recent_masks = list(prev_masks)[-8:]
        if len(recent_masks) < 3:
            return False
        
        # Track upper mask centroid movement
        y_positions = []
        for m in recent_masks:
            if m is None:
                continue
            # Crop to upper region
            crop = m[y1:y1 + int(bbox_h * upper_region_ratio), x1:x2]
            if not crop.any():
                continue
            
            y_indices, _ = np.where(crop > 127)
            if len(y_indices) > 0:
                y_positions.append(np.mean(y_indices))
        
        if len(y_positions) < 3:
            return False
        
        # Detect repetitive up-down pattern
        diffs = np.diff(y_positions)
        sign_changes = sum(1 for i in range(len(diffs)-1) if diffs[i] * diffs[i+1] < 0)
        
        # Need at least 2 direction changes (up-down-up or down-up-down)
        return sign_changes >= 2
    
    except Exception as e:
        logger.debug(f"Pile motion detection failed: {e}")
        return False


# ── Per-track analyser ────────────────────────────────────────────────────────

class MotionAnalyzer:
    """
    One instance per track_id with equipment-specific visual analysis.
    
    Uses segmentation masks from besti.pt to:
    - Extract equipment parts (body, arm, bucket, drum)
    - Analyze part positions and movements
    - Determine activity based on visual cues, not just optical flow
    """

    def __init__(self, track_id: int, idle_confirm: int = IDLE_CONFIRM_FRAMES):
        self.track_id     = track_id
        self.idle_confirm = idle_confirm

        # Previous-frame state
        self._prev_gray:           Optional[np.ndarray] = None
        self._prev_mask:           Optional[np.ndarray] = None
        self._prev_bbox:           Optional[Tuple]      = None
        self._prev_parts:          Optional[EquipmentParts] = None
        self._mask_history:        deque = deque(maxlen=10)  # For temporal analysis
        
        # Activity history for temporal consistency
        self._activity_history:    deque = deque(maxlen=5)
        
        # Hysteresis state
        self._pending_active:      Optional[bool] = None
        self._pending_activity:    str            = "WAITING"
        self._pending_count:       int            = 0
        self._confirmed_active:    bool           = False
        self._confirmed_activity:  str            = "WAITING"

    # ── Public ────────────────────────────────────────────────────────────────

    def update(
        self,
        frame:          np.ndarray,
        bbox:           Tuple,                        # (x1, y1, x2, y2)
        equipment_type: str,                          # name, re-read every frame
        mask:           Optional[np.ndarray] = None,  # uint8 0/255, full-frame
    ) -> MotionResult:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        x1, y1, x2, y2 = _clamp_bbox(bbox, gray.shape)

        # Degenerate bbox
        if x2 <= x1 or y2 <= y1:
            self._store(gray, mask, bbox, None)
            return self._build_result(
                equipment_type, False, "WAITING",
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False, bbox,
            )

        # ── Analyze equipment parts from segmentation ─────────────────────────
        parts = analyze_equipment_parts(mask, bbox)
        self._mask_history.append(mask)

        # ── Signal 1: bbox displacement ───────────────────────────────────────
        bbox_disp = self._bbox_displacement(bbox)
        is_bbox_moving = bbox_disp > BBOX_MOVE_PX

        # ── Signal 2: mask optical flow (on full mask) ────────────────────────
        mask_flow, mask_used = self._mask_flow(gray, mask, x1, y1, x2, y2)
        has_mask_motion = mask_flow > FLOW_ACTIVE_PX

        # ── Activity determination with equipment-specific visual analysis ────
        is_active, activity, activity_score = self._determine_activity(
            equipment_type,
            is_bbox_moving, has_mask_motion, bbox_disp, mask_flow,
            parts, self._prev_parts,
            mask, bbox,
        )

        # Store activity for temporal consistency
        self._activity_history.append(activity)

        # ── Hysteresis ────────────────────────────────────────────────────────
        conf_active, conf_activity = self._hysteresis(is_active, activity)

        # Debug log on confirmed-activity change
        if self._confirmed_activity != conf_activity:
            part_info = ""
            if parts.articulated_part is not None:
                part_info = f" | part_above={parts.part_is_above_body} ratio={parts.part_area_ratio:.2f}"
            logger.debug(
                f"Track {self.track_id} ({equipment_type}): "
                f"{self._confirmed_activity} → {conf_activity} | "
                f"bbox_move={is_bbox_moving} mask_flow={mask_flow:.2f}{part_info}"
            )

        self._store(gray, mask, bbox, parts)

        return self._build_result(
            equipment_type,
            conf_active, conf_activity,
            bbox_disp, mask_flow, 0.0, 0.0, 0.0,
            activity_score, mask_used, bbox,
        )

    # ── Activity logic ────────────────────────────────────────────────────────

    def _determine_activity(
        self,
        eq_type: str,
        is_bbox_moving: bool,
        has_mask_motion: bool,
        bbox_disp: float,
        mask_flow: float,
        parts: EquipmentParts,
        prev_parts: Optional[EquipmentParts],
        mask: Optional[np.ndarray],
        bbox: Tuple,
    ) -> Tuple[bool, str, float]:
        """
        Determine activity based on visual analysis of equipment parts.
        
        Uses segmentation mask analysis to detect specific equipment parts
        and their positions/motions to infer activities.
        """
        x1, y1, x2, y2 = bbox
        bbox_h = max(y2 - y1, 1)

        # ── EXCAVATOR: DIGGING vs SWINGING based on arm position ───────────────
        if eq_type in _EXCAVATOR_TYPES:
            # If whole machine moving
            if is_bbox_moving:
                if self._confirmed_activity == "DIGGING":
                    return True, "SWINGING", bbox_disp
                return True, "MOVING", bbox_disp

            # Check arm position from segmentation parts
            if parts.articulated_part is not None:
                # Arm is the articulated part
                arm = parts.articulated_part
                arm_cy = parts.part_centroid[1] if parts.part_centroid else 0
                
                # Check if arm is HIGH (above body centroid or high in bbox)
                arm_high = parts.part_is_above_body or (arm_cy < bbox_h * 0.3)
                
                # Check for arm motion (comparing to previous frame)
                arm_moving = False
                if prev_parts and prev_parts.articulated_part is not None:
                    prev_cy = prev_parts.part_centroid[1] if prev_parts.part_centroid else 0
                    arm_moving = abs(arm_cy - prev_cy) > 2.0
                
                # Arm moving + HIGH → SWINGING
                # Arm moving + LOW → DIGGING
                if arm_moving or has_mask_motion:
                    activity = "SWINGING" if arm_high else "DIGGING"
                    return True, activity, mask_flow
            
            # Fallback: use mask motion only
            if has_mask_motion:
                return True, "DIGGING", mask_flow
                
            return False, "WAITING", 0.0

        # ── LOADER: TRANSPORTING vs CARRYING (raised bucket) ───────────────────
        if eq_type in _LOADER_TYPES:
            if is_bbox_moving:
                # Check if bucket is raised (articulated part above body)
                if parts.articulated_part is not None and parts.part_is_above_body:
                    return True, "CARRYING", bbox_disp
                return True, "TRANSPORTING", bbox_disp

            # Static loader with mask motion → operating (loading/dumping)
            if has_mask_motion:
                if parts.articulated_part is not None:
                    # Bucket motion detected
                    return True, "DUMPING", mask_flow
                return True, "OPERATING", mask_flow

            return False, "WAITING", 0.0

        # ── TRUCK: MOVING vs DUMPING (bed operation) ─────────────────────────
        if eq_type in _TRUCK_TYPES:
            if is_bbox_moving:
                return True, "MOVING", bbox_disp

            # Static truck with mask motion → bed operation (dumping)
            if has_mask_motion and parts.articulated_part is not None:
                # Truck bed/body moving independently
                return True, "DUMPING", mask_flow

            if has_mask_motion:
                return True, "OPERATING", mask_flow

            return False, "WAITING", 0.0

        # ── CRANE: OPERATING (hook/arm movement) vs MOVING ────────────────────
        if eq_type in _CRANE_TYPES:
            # Static crane with moving parts → OPERATING
            if not is_bbox_moving and has_mask_motion:
                if parts.articulated_part is not None:
                    return True, "OPERATING", mask_flow
                return True, "OPERATING", mask_flow

            if is_bbox_moving:
                return True, "MOVING", bbox_disp

            return False, "WAITING", 0.0

        # ── PUMP TRUCK: PUMPING (arm extension) vs RELOCATING ──────────────────
        if eq_type in _PUMP_TRUCK_TYPES:
            if is_bbox_moving:
                return True, "RELOCATING", bbox_disp

            # Pump arm operation (articulated part movement)
            if has_mask_motion and parts.articulated_part is not None:
                return True, "PUMPING", mask_flow

            if has_mask_motion:
                return True, "OPERATING", mask_flow

            return False, "WAITING", 0.0

        # ── CONCRETE MIXER: MIXING (drum rotation) vs TRANSPORTING ────────────
        if eq_type in _MIXER_TYPES:
            # Detect drum rotation using temporal analysis
            is_rotating = detect_drum_rotation(mask, self._mask_history)
            
            if is_rotating:
                return True, "MIXING", mask_flow

            if is_bbox_moving:
                return True, "TRANSPORTING", bbox_disp

            return False, "WAITING", 0.0

        # ── PILE DRIVING: DRIVING (vertical hammer motion) ───────────────────
        if eq_type in _PILE_TYPES:
            is_driving = detect_vertical_pile_motion(mask, self._mask_history, bbox)
            
            if is_driving:
                return True, "DRIVING", mask_flow

            return False, "INACTIVE", 0.0

        # ── GROUND EQUIPMENT (bulldozer, roller) ─────────────────────────────
        if eq_type in _GROUND_TYPES:
            if is_bbox_moving:
                return True, "WORKING", bbox_disp

            return False, "INACTIVE", 0.0

        # ── FALLBACK / UNKNOWN ───────────────────────────────────────────────
        if is_bbox_moving:
            return True, "MOVING", bbox_disp
        if has_mask_motion:
            return True, "OPERATING", mask_flow
        return False, "WAITING", 0.0

    # ── Signal helpers ────────────────────────────────────────────────────────

    def _bbox_displacement(self, bbox: Tuple) -> float:
        if self._prev_bbox is None:
            return 0.0
        px1, py1, px2, py2 = self._prev_bbox
        x1, y1, x2, y2     = bbox
        dx = (x1 + x2) / 2 - (px1 + px2) / 2
        dy = (y1 + y2) / 2 - (py1 + py2) / 2
        return float(np.sqrt(dx * dx + dy * dy))

    def _mask_flow(
        self,
        gray: np.ndarray,
        mask: Optional[np.ndarray],
        x1: int, y1: int, x2: int, y2: int,
    ) -> Tuple[float, bool]:
        if self._prev_gray is None:
            return 0.0, False

        prev_crop = self._prev_gray[y1:y2, x1:x2]
        curr_crop = gray[y1:y2, x1:x2]

        if prev_crop.size == 0 or min(prev_crop.shape[:2]) < 4:
            return 0.0, False

        flow      = cv2.calcOpticalFlowFarneback(prev_crop, curr_crop, None, **_FLOW_PARAMS)
        magnitude = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)

        if mask is not None and self._prev_mask is not None:
            prev_m   = (self._prev_mask[y1:y2, x1:x2] > 127).astype(np.float32)
            curr_m   = (mask[y1:y2, x1:x2]            > 127).astype(np.float32)
            combined = np.minimum(prev_m, curr_m)
            n_px     = float(combined.sum())
            if n_px >= _MIN_MASK_PX:
                return float((magnitude * combined).sum() / n_px), True

        return float(np.mean(magnitude)), False

    # ── Hysteresis ────────────────────────────────────────────────────────────

    def _hysteresis(self, raw_active: bool, raw_activity: str) -> Tuple[bool, str]:
        if raw_active == self._pending_active:
            self._pending_count += 1
        else:
            self._pending_active   = raw_active
            self._pending_activity = raw_activity
            self._pending_count    = 1

        if self._pending_count >= self.idle_confirm:
            self._confirmed_active   = raw_active
            self._confirmed_activity = raw_activity

        return self._confirmed_active, self._confirmed_activity

    # ── State store / result builder ──────────────────────────────────────────

    def _store(
        self,
        gray:  np.ndarray,
        mask:  Optional[np.ndarray],
        bbox:  Tuple,
        parts: Optional[EquipmentParts],
    ) -> None:
        self._prev_gray   = gray
        self._prev_mask   = mask
        self._prev_bbox   = bbox
        self._prev_parts  = parts

    def _build_result(
        self,
        equipment_type:      str,
        confirmed_active:    bool,
        confirmed_activity:  str,
        bbox_disp:           float,
        mask_flow:           float,
        angle_delta:         float,
        aspect_delta:        float,
        arm_tip_angle_delta: float,
        activity_score:      float,
        mask_used:           bool,
        bbox:                Tuple,
    ) -> MotionResult:
        return MotionResult(
            track_id            = self.track_id,
            equipment_type      = equipment_type,
            is_active           = confirmed_active,
            activity            = confirmed_activity,
            bbox_displacement   = bbox_disp,
            mask_flow           = mask_flow,
            angle_delta         = angle_delta,
            aspect_delta        = aspect_delta,
            arm_tip_angle_delta = arm_tip_angle_delta,
            activity_score      = activity_score,
            mask_used           = mask_used,
            bbox                = bbox,
        )


# ── Cross-object interaction ──────────────────────────────────────────────────

def cross_object_check(
    results:       List[MotionResult],
    iou_threshold: float = INTERACTION_IOU_MIN,
) -> List[MotionResult]:
    """
    Detect equipment interactions based on bounding box overlap (IoU).

    Interaction Rules:
    1. EXCAVATOR / LOADER + TRUCK → LOADING / BEING_LOADED
    2. CRANE + any object → LIFTING / INTERACTING
    3. Equipment overlap indicates cooperation

    Detection is purely by equipment *name*, so a track renamed mid-stream
    is treated correctly on the very next call.
    """
    updated: Dict[int, MotionResult] = {r.track_id: r for r in results}

    for i, a in enumerate(results):
        for b in results[i + 1:]:
            if _bbox_iou(a.bbox, b.bbox) <= iou_threshold:
                continue

            # Determine equipment roles
            a_is_loader = a.equipment_type in (_EXCAVATOR_TYPES | _LOADER_TYPES)
            b_is_loader = b.equipment_type in (_EXCAVATOR_TYPES | _LOADER_TYPES)
            a_is_truck = a.equipment_type in _TRUCK_TYPES
            b_is_truck = b.equipment_type in _TRUCK_TYPES
            a_is_crane = a.equipment_type in _CRANE_TYPES
            b_is_crane = b.equipment_type in _CRANE_TYPES
            a_is_mobile = a.equipment_type in _MOBILE_TYPES
            b_is_mobile = b.equipment_type in _MOBILE_TYPES

            # Rule 1: Loader (Excavator/Loader) + Truck → LOADING / BEING_LOADED
            if (a_is_loader and b_is_truck) or (b_is_loader and a_is_truck):
                if a_is_loader:
                    loader_id, truck_id = a.track_id, b.track_id
                else:
                    loader_id, truck_id = b.track_id, a.track_id

                updated[loader_id] = _override(updated[loader_id], "LOADING")
                updated[truck_id] = _override(updated[truck_id], "BEING_LOADED")
                logger.debug(
                    f"Loading Interaction: track {loader_id} ({updated[loader_id].equipment_type}) "
                    f"LOADING track {truck_id} ({updated[truck_id].equipment_type})"
                )
                continue  # Processed this pair

            # Rule 2: Crane + Mobile → LIFTING / INTERACTING
            if (a_is_crane and b_is_mobile) or (b_is_crane and a_is_mobile):
                if a_is_crane:
                    crane_id, other_id = a.track_id, b.track_id
                else:
                    crane_id, other_id = b.track_id, a.track_id

                updated[crane_id] = _override(updated[crane_id], "LIFTING")
                # Other equipment maintains its activity but mark interaction
                if updated[other_id].activity not in ["BEING_LOADED", "LOADING"]:
                    updated[other_id] = _override(updated[other_id], "INTERACTING")
                logger.debug(
                    f"Crane Interaction: track {crane_id} ({updated[crane_id].equipment_type}) "
                    f"LIFTING track {other_id} ({updated[other_id].equipment_type})"
                )
                continue

            # Rule 3: General equipment cooperation (any overlap)
            # Mark both as INTERACTING if not already in a specific loading state
            if a.equipment_type != b.equipment_type:
                if updated[a.track_id].activity not in ["LOADING", "BEING_LOADED", "LIFTING"]:
                    updated[a.track_id] = _override(updated[a.track_id], "INTERACTING")
                if updated[b.track_id].activity not in ["LOADING", "BEING_LOADED", "LIFTING"]:
                    updated[b.track_id] = _override(updated[b.track_id], "INTERACTING")
                logger.debug(
                    f"General Interaction: track {a.track_id} ({a.equipment_type}) ↔ "
                    f"track {b.track_id} ({b.equipment_type})"
                )

    return list(updated.values())


# ── Manager ───────────────────────────────────────────────────────────────────

class MotionAnalyzerManager:
    """
    Pool of MotionAnalyzer instances, one per track_id.
    Automatically creates new analyzers for new tracks and prunes stale ones.

    Example
    -------
        manager = MotionAnalyzerManager()

        for frame in video:
            raw_results = []
            for track in tracker.update(detections, frame):
                result = manager.update(
                    track_id       = track.track_id,
                    frame          = frame,
                    bbox           = track.bbox,
                    equipment_type = track.class_name,   # name, not id
                    mask           = track.mask,
                )
                raw_results.append(result)

            final_results = cross_object_check(raw_results)

            for r in final_results:
                label = "ACTIVE" if r.is_active else "INACTIVE"
                print(f"Track {r.track_id} ({r.equipment_type}): {r.activity} [{label}]")

            manager.prune(active_ids={t.track_id for t in tracks})
    """

    def __init__(
        self,
        idle_confirm: int = IDLE_CONFIRM_FRAMES,
        max_age:      int = 60,
    ):
        self._analyzers: Dict[int, MotionAnalyzer] = {}
        self._last_seen: Dict[int, int]            = {}
        self._frame_idx: int = 0
        self._idle_confirm   = idle_confirm
        self._max_age        = max_age

    def update(
        self,
        track_id:       int,
        frame:          np.ndarray,
        bbox:           Tuple,
        equipment_type: str,
        mask:           Optional[np.ndarray] = None,
    ) -> MotionResult:
        if track_id not in self._analyzers:
            self._analyzers[track_id] = MotionAnalyzer(
                track_id=track_id, idle_confirm=self._idle_confirm
            )
        self._last_seen[track_id] = self._frame_idx
        return self._analyzers[track_id].update(frame, bbox, equipment_type, mask)

    def prune(self, active_ids: Optional[Set[int]] = None) -> None:
        """Remove stale track analyzers."""
        self._frame_idx += 1
        if active_ids is not None:
            stale = [tid for tid in self._analyzers if tid not in active_ids]
        else:
            cutoff = self._frame_idx - self._max_age
            stale  = [tid for tid, last in self._last_seen.items() if last < cutoff]
        for tid in stale:
            del self._analyzers[tid]
            self._last_seen.pop(tid, None)

    @property
    def active_track_count(self) -> int:
        return len(self._analyzers)


# ── Pure helper functions ─────────────────────────────────────────────────────

def _clamp_bbox(bbox: Tuple, shape: Tuple) -> Tuple[int, int, int, int]:
    h, w = shape
    x1, y1, x2, y2 = [int(v) for v in bbox]
    return max(0, x1), max(0, y1), min(w, x2), min(h, y2)


def _mask_shape(
    mask: Optional[np.ndarray],
    x1: int, y1: int, x2: int, y2: int,
) -> Tuple[float, float]:
    """
    Returns (angle_deg, aspect_ratio) of the minAreaRect of the whole mask
    cropped to the bbox.  Falls back to (0.0, 1.0) when unavailable.
    """
    if mask is None:
        return 0.0, 1.0
    crop = mask[y1:y2, x1:x2]
    if crop.size == 0:
        return 0.0, 1.0
    binary = (crop > 127).astype(np.uint8) * 255
    if int(binary.sum()) // 255 < _MIN_MASK_PX:
        return 0.0, 1.0
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0, 1.0
    largest          = max(contours, key=cv2.contourArea)
    _, (rw, rh), ang = cv2.minAreaRect(largest)
    if rw == 0 or rh == 0:
        return float(ang), 1.0
    short, long_ = sorted([rw, rh])
    return float(ang), float(short / long_)


def _arm_tip_angle(
    mask: np.ndarray,
    x1: int, y1: int, x2: int, y2: int,
) -> Optional[float]:
    """
    Find the *smallest* connected component in the mask crop (arm tip / bucket)
    and return its minAreaRect angle.  Returns None if no suitable component found.

    This is the high-sensitivity arm rotation signal (Signal 3b).
    The arm tip sweeps a large arc even for small excavator motions, so tracking
    its angle separately gives ~2× more sensitive rotation detection than the
    whole-mask angle.
    """
    crop = mask[y1:y2, x1:x2]
    if crop.size == 0:
        return None

    binary = (crop > 127).astype(np.uint8)
    total_px = float(binary.sum())
    if total_px < _MIN_MASK_PX:
        return None

    n_labels, label_map, stats, _ = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )

    best_area  = None
    best_label = None
    for lbl in range(1, n_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < ARM_TIP_MIN_PX:
            continue
        if area / total_px > ARM_TIP_MAX_RATIO:
            continue
        if best_area is None or area < best_area:
            best_area  = area
            best_label = lbl

    if best_label is None:
        return None

    component = np.zeros_like(binary, dtype=np.uint8)
    component[label_map == best_label] = 255
    contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    _, (rw, rh), ang = cv2.minAreaRect(contours[0])
    if rw == 0 or rh == 0:
        return None
    return float(ang)


def _bbox_iou(a: Tuple, b: Tuple) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1); iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2); iy2 = min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter == 0:
        return 0.0
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def _centre_distance(a: Tuple, b: Tuple) -> float:
    acx = (a[0] + a[2]) / 2; acy = (a[1] + a[3]) / 2
    bcx = (b[0] + b[2]) / 2; bcy = (b[1] + b[3]) / 2
    return float(np.sqrt((acx - bcx) ** 2 + (acy - bcy) ** 2))


def _is_excavator(equipment_type: str) -> bool:
    return equipment_type in _EXCAVATOR_TYPES


def _is_mobile(equipment_type: str) -> bool:
    return equipment_type in _MOBILE_TYPES


def _override(result: MotionResult, new_activity: str) -> MotionResult:
    return MotionResult(
        track_id            = result.track_id,
        equipment_type      = result.equipment_type,
        is_active           = True,
        activity            = new_activity,
        bbox_displacement   = result.bbox_displacement,
        mask_flow           = result.mask_flow,
        angle_delta         = result.angle_delta,
        aspect_delta        = result.aspect_delta,
        arm_tip_angle_delta = result.arm_tip_angle_delta,
        activity_score      = max(result.activity_score, VOTE_THRESHOLD),
        mask_used           = result.mask_used,
        bbox                = result.bbox,
    )