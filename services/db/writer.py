"""
writer.py — Async batch writer to TimescaleDB

Batches detection rows and flushes every BATCH_SIZE or FLUSH_INTERVAL seconds.
Uses upsert for equipment_sessions to update totals without duplicates.
"""
from __future__ import annotations

import asyncio
import datetime
from typing import List

from loguru import logger
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.dialects.postgresql import insert as pg_insert

from config import settings
from models import Base, DetectionRecord, EquipmentSession, StateTransition


BATCH_SIZE = 50
FLUSH_INTERVAL = 3.0   # seconds


class DBWriter:
    def __init__(self):
        self._engine = create_async_engine(settings.database_url, echo=False)
        self._detection_queue: List[dict] = []
        self._event_queue: List[dict] = []
        self._session_updates: dict[str, dict] = {}  # track_id → latest analytics

    async def init(self):
        """Verify DB connection (schema created by init.sql)."""
        async with self._engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        logger.info("DB connection verified")

    async def queue_detection(self, msg: dict):
        self._detection_queue.append(msg)
        if len(self._detection_queue) >= BATCH_SIZE:
            await self.flush_detections()

    async def queue_event(self, msg: dict):
        self._event_queue.append(msg)

    async def queue_session_update(self, analytics_msg: dict):
        tid = analytics_msg["track_id"]
        self._session_updates[tid] = analytics_msg

    async def flush_detections(self):
        if not self._detection_queue:
            return
        batch = self._detection_queue[:]
        self._detection_queue.clear()

        async with AsyncSession(self._engine) as session:
            async with session.begin():
                rows = []
                for msg in batch:
                    motion = msg.get("motion", {})
                    rows.append({
                        "time": datetime.datetime.utcnow(),
                        "track_id": msg["track_id"],
                        "equipment_type": msg["equipment_type"],
                        "activity": msg.get("activity"),
                        "is_active": msg.get("is_active"),
                        "confidence": msg.get("confidence"),
                        "bbox": msg.get("bbox"),
                        "flow_magnitude": motion.get("flow_magnitude"),
                        "arm_region_flow": motion.get("arm_region_flow"),
                        "body_region_flow": motion.get("body_region_flow"),
                        "bbox_displacement": motion.get("bbox_displacement"),
                        "frame_idx": msg.get("frame_idx"),
                    })
                await session.execute(
                    DetectionRecord.__table__.insert(), rows
                )
        logger.debug(f"Flushed {len(batch)} detection rows")

    async def flush_events(self):
        if not self._event_queue:
            return
        batch = self._event_queue[:]
        self._event_queue.clear()

        async with AsyncSession(self._engine) as session:
            async with session.begin():
                rows = [
                    {
                        "time": datetime.datetime.utcnow(),
                        "track_id": e["track_id"],
                        "from_state": e.get("from"),
                        "to_state": e.get("to"),
                        "duration_seconds": e.get("duration_seconds"),
                    }
                    for e in batch
                ]
                await session.execute(StateTransition.__table__.insert(), rows)
        logger.debug(f"Flushed {len(batch)} state transition events")

    async def flush_sessions(self):
        if not self._session_updates:
            return
        updates = list(self._session_updates.values())
        self._session_updates.clear()

        async with AsyncSession(self._engine) as session:
            async with session.begin():
                for msg in updates:
                    # Support both old and new analytics message formats
                    equipment_type = msg.get("equipment_type") or msg.get("equipment_class", "unknown")
                    time_stats = msg.get("time_analytics", {})
                    active_seconds = time_stats.get("total_active_seconds", msg.get("active_seconds", 0))
                    idle_seconds = time_stats.get("total_idle_seconds", msg.get("idle_seconds", 0))
                    
                    stmt = pg_insert(EquipmentSession).values(
                        track_id=msg["track_id"],
                        equipment_type=equipment_type,
                        first_seen=datetime.datetime.utcnow(),
                        last_seen=datetime.datetime.utcnow(),
                        active_seconds=active_seconds,
                        idle_seconds=idle_seconds,
                    ).on_conflict_do_update(
                        index_elements=["track_id"],
                        set_={
                            "last_seen": datetime.datetime.utcnow(),
                            "active_seconds": active_seconds,
                            "idle_seconds": idle_seconds,
                        }
                    )
                    await session.execute(stmt)

    async def periodic_flush(self):
        """Background task: flush queues on a timer."""
        while True:
            await asyncio.sleep(FLUSH_INTERVAL)
            try:
                await self.flush_detections()
                await self.flush_events()
                await self.flush_sessions()
            except Exception as e:
                logger.error(f"Flush error: {e}")
