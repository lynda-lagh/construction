"""
time_tracker.py — Per-equipment active/idle time accumulator

Consumes equipment.detections from Kafka.
Maintains running totals per track_id.
Publishes summary to equipment.analytics every PUBLISH_INTERVAL seconds.
"""
from __future__ import annotations

import datetime
import time
from dataclasses import dataclass, field
from typing import Dict


PUBLISH_INTERVAL = 2.0   # seconds between analytics publishes
MAX_GAP_SECONDS = 5.0    # gap larger than this resets the "continuous" timer


@dataclass
class EquipmentStats:
    track_id: str
    equipment_type: str
    frame_id: int = 0
    first_seen: float = field(default_factory=time.time)
    last_seen: float = field(default_factory=time.time)
    active_seconds: float = 0.0
    idle_seconds: float = 0.0
    last_is_active: bool = False
    last_activity: str = "WAITING"
    last_publish: float = field(default_factory=time.time)

    @property
    def total_seconds(self) -> float:
        return self.active_seconds + self.idle_seconds

    @property
    def utilization_pct(self) -> float:
        if self.total_seconds < 0.1:
            return 0.0
        return round(self.active_seconds / self.total_seconds * 100, 2)

    def _track_id_to_equipment_id(self) -> str:
        """Convert track_id like 'excavator_001' to 'EX-001'."""
        import re
        # Extract class prefix and number
        match = re.match(r'^(\w+?)_?(\d+)$', self.track_id)
        if match:
            class_name = match.group(1).upper()[:2]  # First 2 letters uppercase
            number = match.group(2)
            return f"{class_name}-{number.zfill(3)}"
        # Fallback: just uppercase first 2 chars
        return self.track_id.upper()[:6]

    def _get_motion_source(self) -> str:
        """Determine motion source based on activity."""
        arm_activities = ["DIGGING", "SWINGING", "CARRYING", "OPERATING"]
        body_activities = ["MOVING", "TRANSPORTING", "WORKING", "RELOCATING"]
        
        if self.last_activity in arm_activities:
            return "arm_only"
        elif self.last_activity in body_activities:
            return "full_body"
        else:
            return "none"

    def to_analytics_msg(self) -> dict:
        """Generate expected Kafka payload format."""
        # Format timestamp as HH:MM:SS.mmm
        total_secs = int(self.total_seconds)
        hours = total_secs // 3600
        mins = (total_secs % 3600) // 60
        secs = total_secs % 60
        millis = int((self.total_seconds - total_secs) * 1000)
        timestamp_str = f"{hours:02d}:{mins:02d}:{secs:02d}.{millis:03d}"
        
        return {
            "track_id": self.track_id,  # Required for Kafka key
            "frame_id": self.frame_id,
            "equipment_id": self._track_id_to_equipment_id(),
            "equipment_class": self.equipment_type,
            "timestamp": timestamp_str,
            "utilization": {
                "current_state": "ACTIVE" if self.last_is_active else "IDLE",
                "current_activity": self.last_activity,
                "motion_source": self._get_motion_source(),
            },
            "time_analytics": {
                "total_tracked_seconds": round(self.total_seconds, 2),
                "total_active_seconds": round(self.active_seconds, 2),
                "total_idle_seconds": round(self.idle_seconds, 2),
                "utilization_percent": self.utilization_pct,
            }
        }


class TimeTracker:
    """
    Processes detection messages and accumulates time per track.

    Usage:
        tracker = TimeTracker()
        msgs_to_publish = tracker.process(detection_msg)
    """

    def __init__(self):
        self._stats: Dict[str, EquipmentStats] = {}

    def process(self, msg: dict) -> list[dict]:
        """
        Update time accumulators from a detection message.
        Returns a list of analytics messages ready to publish (may be empty).
        """
        tid = msg["track_id"]
        now = time.time()
        is_active = msg.get("is_active", False)
        activity = msg.get("activity", "WAITING")
        equipment_type = msg.get("equipment_type", "unknown")
        frame_id = msg.get("frame_idx", 0)

        if tid not in self._stats:
            self._stats[tid] = EquipmentStats(
                track_id=tid,
                equipment_type=equipment_type,
                frame_id=frame_id,
                last_is_active=is_active,
                last_activity=activity,
            )
            return []

        stats = self._stats[tid]
        stats.frame_id = frame_id  # Update frame_id
        elapsed = now - stats.last_seen

        # Guard against huge gaps (e.g. service restart or long pause)
        if elapsed > MAX_GAP_SECONDS:
            elapsed = 0.0

        # Accumulate time based on PREVIOUS state (state was active/idle for `elapsed`)
        if stats.last_is_active:
            stats.active_seconds += elapsed
        else:
            stats.idle_seconds += elapsed

        stats.last_seen = now
        stats.last_is_active = is_active
        stats.last_activity = activity

        # Publish summary at interval
        to_publish = []
        if now - stats.last_publish >= PUBLISH_INTERVAL:
            to_publish.append(stats.to_analytics_msg())
            stats.last_publish = now

        return to_publish

    def all_stats(self) -> list[dict]:
        return [s.to_analytics_msg() for s in self._stats.values()]

    def get_stats(self, track_id: str) -> dict | None:
        s = self._stats.get(track_id)
        return s.to_analytics_msg() if s else None
