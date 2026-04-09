"""
ws_relay.py — Kafka → WebSocket relay

Runs as a background asyncio task.
Consumes equipment.analytics from Kafka and broadcasts to all
connected WebSocket clients in real time.
"""
from __future__ import annotations

import asyncio
import json
from typing import Set

from confluent_kafka import Consumer, KafkaError
from fastapi import WebSocket
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential

from config import settings


class WSRelay:
    """
    Manages active WebSocket connections and broadcasts Kafka messages.

    Usage:
        relay = WSRelay()
        asyncio.create_task(relay.start())   # in FastAPI startup

        # In WebSocket endpoint:
        await relay.connect(websocket)
        try:
            await websocket.receive_text()   # keep open
        finally:
            relay.disconnect(websocket)
    """

    def __init__(self):
        self._clients: Set[WebSocket] = set()
        self._latest: dict = {}   # track_id → latest analytics snapshot

    def connect(self, ws: WebSocket):
        self._clients.add(ws)
        logger.info(f"WS client connected. Total: {len(self._clients)}")

    def disconnect(self, ws: WebSocket):
        self._clients.discard(ws)
        logger.info(f"WS client disconnected. Total: {len(self._clients)}")

    def get_snapshot(self) -> list:
        """Return the latest known state of all equipment (for new connections)."""
        return list(self._latest.values())

    async def broadcast(self, message: dict):
        """Send message to all connected clients."""
        if not self._clients:
            return
        data = json.dumps(message)
        dead = set()
        for ws in self._clients:
            try:
                await ws.send_text(data)
            except Exception:
                dead.add(ws)
        for ws in dead:
            self._clients.discard(ws)

    @retry(stop=stop_after_attempt(15), wait=wait_exponential(min=2, max=15))
    def _make_consumer(self) -> Consumer:
        c = Consumer({
            "bootstrap.servers": settings.kafka_bootstrap_servers,
            "group.id": "ws-relay",
            "auto.offset.reset": "latest",
            "enable.auto.commit": True,
        })
        c.subscribe([settings.kafka_topic_analytics])
        logger.info("WS relay Kafka consumer connected")
        return c

    async def start(self):
        """Background task: consume Kafka and broadcast to WS clients."""
        loop = asyncio.get_event_loop()
        consumer = self._make_consumer()

        logger.info("WS relay started")
        while True:
            msg = await loop.run_in_executor(None, lambda: consumer.poll(0.5))
            if msg is None:
                continue
            if msg.error():
                if msg.error().code() != KafkaError._PARTITION_EOF:
                    logger.warning(f"WS relay Kafka error: {msg.error()}")
                continue
            try:
                data = json.loads(msg.value().decode("utf-8"))
                tid = data.get("track_id")
                if tid:
                    self._latest[tid] = data
                await self.broadcast(data)
            except Exception as e:
                logger.error(f"WS relay error: {e}")
