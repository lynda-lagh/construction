"""
routes.py — REST API routes

GET  /api/equipment          → list all tracked equipment + current stats
GET  /api/equipment/{id}     → single equipment session detail
GET  /api/utilization        → aggregate utilization summary
GET  /api/detections/recent  → last N detection events
GET  /health                 → liveness probe
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine, async_sessionmaker

from config import settings

router = APIRouter()

_engine = create_async_engine(settings.database_url, echo=False)
_SessionLocal = async_sessionmaker(_engine, expire_on_commit=False)


async def get_db() -> AsyncSession:
    async with _SessionLocal() as session:
        yield session


@router.get("/health")
async def health():
    return {"status": "ok"}


@router.get("/api/equipment")
async def list_equipment(db: AsyncSession = Depends(get_db)):
    """All equipment sessions with utilization."""
    result = await db.execute(text("""
        SELECT track_id, equipment_type, first_seen, last_seen,
               active_seconds, idle_seconds,
               CASE WHEN (active_seconds + idle_seconds) > 0
                    THEN ROUND((active_seconds / (active_seconds + idle_seconds) * 100)::NUMERIC, 1)
                    ELSE 0
               END AS utilization_pct
        FROM equipment_sessions
        ORDER BY last_seen DESC
    """))
    rows = result.mappings().all()
    return [dict(r) for r in rows]


@router.get("/api/equipment/{track_id}")
async def get_equipment(track_id: str, db: AsyncSession = Depends(get_db)):
    result = await db.execute(text("""
        SELECT track_id, equipment_type, first_seen, last_seen,
               active_seconds, idle_seconds,
               CASE WHEN (active_seconds + idle_seconds) > 0
                    THEN ROUND((active_seconds / (active_seconds + idle_seconds) * 100)::NUMERIC, 1)
                    ELSE 0
               END AS utilization_pct
        FROM equipment_sessions
        WHERE track_id = :tid
    """), {"tid": track_id})
    row = result.mappings().first()
    if not row:
        raise HTTPException(status_code=404, detail="Track not found")
    return dict(row)


@router.get("/api/utilization")
async def utilization_summary(db: AsyncSession = Depends(get_db)):
    """Fleet-wide aggregate."""
    result = await db.execute(text("""
        SELECT
            COUNT(*) AS total_equipment,
            ROUND(AVG(
                CASE WHEN (active_seconds + idle_seconds) > 0
                     THEN active_seconds / (active_seconds + idle_seconds) * 100
                     ELSE 0
                END
            )::NUMERIC, 1) AS avg_utilization_pct,
            ROUND(SUM(active_seconds)::NUMERIC, 0) AS fleet_active_seconds,
            ROUND(SUM(idle_seconds)::NUMERIC, 0)   AS fleet_idle_seconds
        FROM equipment_sessions
    """))
    row = result.mappings().first()
    return dict(row) if row else {}


@router.get("/api/detections/recent")
async def recent_detections(limit: int = 50, db: AsyncSession = Depends(get_db)):
    result = await db.execute(text("""
        SELECT time, track_id, equipment_type, activity, is_active,
               confidence, flow_magnitude, arm_region_flow, body_region_flow
        FROM detections
        ORDER BY time DESC
        LIMIT :limit
    """), {"limit": min(limit, 500)})
    rows = result.mappings().all()
    return [dict(r) for r in rows]


@router.get("/api/activity/timeline/{track_id}")
async def activity_timeline(track_id: str, db: AsyncSession = Depends(get_db)):
    """State transitions timeline for a specific track."""
    result = await db.execute(text("""
        SELECT time, from_state, to_state, duration_seconds
        FROM state_transitions
        WHERE track_id = :tid
        ORDER BY time DESC
        LIMIT 100
    """), {"tid": track_id})
    rows = result.mappings().all()
    return [dict(r) for r in rows]
