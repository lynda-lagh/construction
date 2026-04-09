-- ============================================================
-- Equipment Utilization System — TimescaleDB Schema
-- Runs automatically on first container start
-- ============================================================

CREATE EXTENSION IF NOT EXISTS timescaledb;

-- ── Detection events (hypertable for time-series) ───────────
CREATE TABLE IF NOT EXISTS detections (
    time             TIMESTAMPTZ      NOT NULL,
    track_id         TEXT             NOT NULL,
    equipment_type   TEXT             NOT NULL,
    activity         TEXT,            -- DIGGING | SWINGING | DUMPING | WAITING | MOVING
    is_active        BOOLEAN,
    confidence       DOUBLE PRECISION,
    bbox             JSONB,
    flow_magnitude   DOUBLE PRECISION,
    arm_region_flow  DOUBLE PRECISION,
    body_region_flow DOUBLE PRECISION,
    bbox_displacement DOUBLE PRECISION,
    frame_idx        INTEGER
);

SELECT create_hypertable('detections', 'time', if_not_exists => TRUE);

CREATE INDEX IF NOT EXISTS idx_detections_track_id ON detections (track_id, time DESC);

-- ── Equipment session totals ─────────────────────────────────
CREATE TABLE IF NOT EXISTS equipment_sessions (
    track_id        TEXT             PRIMARY KEY,
    equipment_type  TEXT             NOT NULL,
    first_seen      TIMESTAMPTZ,
    last_seen       TIMESTAMPTZ,
    active_seconds  DOUBLE PRECISION DEFAULT 0,
    idle_seconds    DOUBLE PRECISION DEFAULT 0
);

-- Utilization view (computed on query)
CREATE OR REPLACE VIEW equipment_utilization AS
SELECT
    track_id,
    equipment_type,
    first_seen,
    last_seen,
    active_seconds,
    idle_seconds,
    ROUND((active_seconds + idle_seconds)::NUMERIC, 1) AS total_seconds,
    CASE
        WHEN (active_seconds + idle_seconds) > 0
        THEN ROUND((active_seconds / (active_seconds + idle_seconds) * 100)::NUMERIC, 1)
        ELSE 0
    END AS utilization_pct
FROM equipment_sessions;

-- ── State transition events ──────────────────────────────────
CREATE TABLE IF NOT EXISTS state_transitions (
    time             TIMESTAMPTZ      NOT NULL,
    track_id         TEXT             NOT NULL,
    from_state       TEXT,
    to_state         TEXT             NOT NULL,
    duration_seconds DOUBLE PRECISION  -- how long previous state lasted
);

SELECT create_hypertable('state_transitions', 'time', if_not_exists => TRUE);
