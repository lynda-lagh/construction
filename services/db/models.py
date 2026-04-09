"""
models.py — SQLAlchemy ORM models matching init.sql schema
"""
from datetime import datetime
from sqlalchemy import Column, String, Boolean, Float, Integer, JSON
from sqlalchemy.orm import DeclarativeBase
from sqlalchemy.dialects.postgresql import TIMESTAMP


class Base(DeclarativeBase):
    pass


class DetectionRecord(Base):
    __tablename__ = "detections"

    time = Column(TIMESTAMP(timezone=True), primary_key=True, default=datetime.utcnow)
    track_id = Column(String, primary_key=True)
    equipment_type = Column(String, nullable=False)
    activity = Column(String)
    is_active = Column(Boolean)
    confidence = Column(Float)
    bbox = Column(JSON)
    flow_magnitude = Column(Float)
    arm_region_flow = Column(Float)
    body_region_flow = Column(Float)
    bbox_displacement = Column(Float)
    frame_idx = Column(Integer)


class EquipmentSession(Base):
    __tablename__ = "equipment_sessions"

    track_id = Column(String, primary_key=True)
    equipment_type = Column(String, nullable=False)
    first_seen = Column(TIMESTAMP(timezone=True))
    last_seen = Column(TIMESTAMP(timezone=True))
    active_seconds = Column(Float, default=0)
    idle_seconds = Column(Float, default=0)


class StateTransition(Base):
    __tablename__ = "state_transitions"

    time = Column(TIMESTAMP(timezone=True), primary_key=True, default=datetime.utcnow)
    track_id = Column(String, primary_key=True)
    from_state = Column(String)
    to_state = Column(String, nullable=False)
    duration_seconds = Column(Float)
