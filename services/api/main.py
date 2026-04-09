"""
main.py — API Service (FastAPI)

Endpoints:
  REST:      GET /api/equipment, /api/utilization, /api/detections/recent
  WebSocket: ws://host:8000/ws  (live analytics stream from Kafka)
  Video:     Proxied from vision service MJPEG at /video
"""
import asyncio
from contextlib import asynccontextmanager

import os
import sys

# Add project root to sys.path so we can import _path_setup
_root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
if _root not in sys.path:
    sys.path.insert(0, _root)

import _path_setup  # noqa: F401 — adds project root to sys.path
import httpx
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from loguru import logger

from config import settings
from routes import router
from ws_relay import WSRelay

relay = WSRelay()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Modern lifespan context manager — replaces the deprecated startup event."""
    logger.info("API Service starting up...")
    task = asyncio.create_task(relay.start())
    logger.info("WS relay task started")
    yield
    task.cancel()
    logger.info("API Service shutting down")


app = FastAPI(
    title="Equipment Utilization API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    relay.connect(websocket)

    snapshot = relay.get_snapshot()
    if snapshot:
        import json
        await websocket.send_text(json.dumps({"type": "snapshot", "data": snapshot}))

    try:
        while True:
            await asyncio.sleep(25)
            await websocket.send_text('{"type":"ping"}')
    except WebSocketDisconnect:
        relay.disconnect(websocket)
    except Exception as e:
        logger.warning(f"WS connection closed: {e}")
        relay.disconnect(websocket)


@app.get("/video")
async def video_proxy():
    """Proxy MJPEG stream from vision service so UI stays same-origin."""
    vision_url = "http://localhost:8001/video"

    async def stream():
        try:
            async with httpx.AsyncClient(timeout=None) as client:
                async with client.stream("GET", vision_url) as response:
                    async for chunk in response.aiter_bytes(chunk_size=4096):
                        yield chunk
        except Exception as e:
            logger.warning(f"Video proxy error: {e}")

    return StreamingResponse(
        stream(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


app.include_router(router)
