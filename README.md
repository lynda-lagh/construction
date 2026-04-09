# 🏗️ Equipment Utilization & Activity Classification System

Real-time computer vision system for tracking construction equipment activity using YOLO, optical flow, Kafka, and TimescaleDB.

---

## 🚀 Quick Setup

### 1. Download Required Files

Due to file size limits, videos and models are hosted on Google Drive:

**📁 [Download Input Video & Model Files](https://drive.google.com/drive/folders/17Lvq1s3jl_nnQINn5zcWzhYKsaBP4Abd?usp=drive_link)**

After downloading:
1. Place `input_video.mp4` in the `data/` folder
2. Place `besti.pt` (YOLO segmentation model) in the project root
3. The processed output videos show how the system works

### 2. Clone & Configure

```bash
git clone https://github.com/lynda-lagh/construction.git
cd construction

# Copy environment template
cp .env.example .env

# Edit .env with your paths (optional)
```

### 3. Run with Docker

```bash
docker-compose up --build
```

---

## Architecture

```
Video Input
    │
    ▼
┌─────────────────────────────────────┐
│  Vision Service  (services/vision/) │
│  • Detector (Roboflow/YOLO/Mock)    │
│  • Re-ID Tracker (IoU + Appearance) │
│  • Motion Analyzer (Dual-zone flow) │
│  • MJPEG stream on :8001/video      │
└────────────┬────────────────────────┘
             │ Kafka: equipment.detections
             │        equipment.events
             ▼
    ┌─────────────────┐
    │   Apache Kafka  │
    └──┬──────────┬───┘
       │          │
       ▼          ▼
┌──────────┐ ┌──────────────┐
│Analytics │ │  DB Writer   │
│ Service  │ │  Service     │
│time track│ │TimescaleDB   │
└────┬─────┘ └──────────────┘
     │ Kafka: equipment.analytics
     ▼
┌─────────────┐      ┌──────────────────┐
│ API Service │─WS──▶│  React UI        │
│ FastAPI     │─REST─▶│  LEFT: Video     │
│ :8000       │      │  RIGHT: Dashboard│
└─────────────┘      └──────────────────┘
```

### Kafka Topics

| Topic | Producer | Consumer | Content |
|---|---|---|---|
| `equipment.detections` | Vision | Analytics, DB | Per-frame detection + motion data |
| `equipment.events` | Vision | DB | State transition events |
| `equipment.analytics` | Analytics | API (WS relay) | Utilization summaries (every 2s) |

### Re-ID Strategy

Two-stage tracker:
1. **IoU matching** — fast primary match, threshold 0.3
2. **HSV histogram embedding** — fallback for re-entry after occlusion, cosine distance < 0.4
3. Track IDs held for 30 frames after last detection (preserves dwell time across occlusions)

### Motion Analysis

Region-based dual-zone optical flow (Farneback):

```
┌─────────────────────┐
│  ARM ZONE (top 40%) │  threshold: 3.0 px/frame
│─────────────────────│
│  BODY ZONE (bot 60%)│  threshold: 1.5 px/frame
└─────────────────────┘
```

Activity rules:
- `arm > 3.0 AND body < 1.5` → **DIGGING** or **SWINGING**
- `arm > 3.0 AND body > 3.0` → **DUMPING**
- `arm < 1.5 AND body > 5.0` → **MOVING**
- `bbox_displacement > 5px` → **MOVING** (trucks/loaders)
- all below threshold (8 consecutive frames) → **WAITING** (IDLE)

8-frame hysteresis prevents single-frame glitches from flipping state.

---

## Setup

### Prerequisites

- Docker + Docker Compose
- Python 3.11+ (for local development)
- Node.js 20+ (for UI development)

### Step 1 — Clone and configure

```bash
git clone <repo-url>
cd equipment-utilization
cp .env.example .env
```

Edit `.env` and set your values:

```bash
# Choose detection backend: roboflow | yolov8 | mock
DETECTION_BACKEND=roboflow
ROBOFLOW_API_KEY=your_key_here

# Or use mock for testing without any model:
DETECTION_BACKEND=mock
```

### Step 2 — Add your video

```bash
cp /path/to/your/video.mp4 data/input_video.mp4
```

### Step 3A — Full Docker deployment (recommended)

```bash
docker-compose up --build
```

Services start on:
- UI Dashboard: http://localhost:3000
- API: http://localhost:8000
- API Docs: http://localhost:8000/docs
- Video stream: http://localhost:8000/video

### Step 3B — Local development (infrastructure in Docker, services local)

Start infrastructure only:

```bash
docker-compose up -d kafka zookeeper timescaledb
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run each service in a separate terminal from the **project root**:

```bash
# Terminal 1 — Vision
cd services/vision && python main.py

# Terminal 2 — Analytics
cd services/analytics && python main.py

# Terminal 3 — DB Writer
cd services/db && python main.py

# Terminal 4 — API
cd services/api && uvicorn main:app --reload --port 8000

# Terminal 5 — UI
cd ui && npm install && npm start
```

**Important:** Always run services from their own directory (`cd services/vision`) — `_path_setup.py` walks upward to find the root `config.py` automatically.

---

## Configuration Reference

| Variable | Default | Description |
|---|---|---|
| `DETECTION_BACKEND` | `roboflow` | `roboflow` / `yolov8` / `mock` |
| `ROBOFLOW_API_KEY` | _(empty)_ | Your Roboflow API key (falls back to mock if empty) |
| `ROBOFLOW_MODEL_ENDPOINT` | acid-dataset/2 | Roboflow serverless endpoint |
| `YOLO_MODEL_PATH` | `yolov8n.pt` | Path to local YOLO weights |
| `VIDEO_PATH` | `../../data/input_video.mp4` | Input video (relative to service dir) |
| `INFER_EVERY_N_FRAMES` | `15` | Run detector every N frames (~2/sec at 30fps) |
| `FLOW_THRESHOLD` | `2.0` | Overall optical flow threshold (px/frame) |
| `IDLE_CONFIRM_FRAMES` | `8` | Frames before confirming IDLE state |
| `KAFKA_BOOTSTRAP_SERVERS` | `localhost:29092` | Kafka broker address |
| `DATABASE_URL` | postgres@localhost | TimescaleDB connection string |

---

## Detection Backends

### Option 1: Roboflow API (default)

Uses the `acid-dataset/2` model via Roboflow serverless API. Set `ROBOFLOW_API_KEY` in `.env`. If the key is missing or invalid, the system automatically falls back to Mock mode with a warning.

### Option 2: YOLOv8 local

```bash
DETECTION_BACKEND=yolov8
YOLO_MODEL_PATH=path/to/your/model.pt
```

Download a pre-trained model:
```bash
pip install ultralytics
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"
```


## API Reference

| Endpoint | Method | Description |
|---|---|---|
| `/api/equipment` | GET | All tracked equipment + utilization |
| `/api/equipment/{track_id}` | GET | Single equipment detail |
| `/api/utilization` | GET | Fleet-wide aggregate stats |
| `/api/detections/recent?limit=50` | GET | Latest detection events |
| `/api/activity/timeline/{track_id}` | GET | State transition history |
| `/ws` | WebSocket | Live analytics stream |
| `/video` | GET | MJPEG video stream (proxied from vision) |
| `/health` | GET | Liveness probe |

### Development URLs

| Service | URL | Description |
|---|---|---|
| **React UI** | http://localhost:3000 | Live equipment dashboard |
| **FastAPI Docs** | http://localhost:8000/docs | Interactive API documentation (Swagger UI) |
| **FastAPI ReDoc** | http://localhost:8000/redoc | Alternative API documentation |
| **Kafka UI (Kafdrop)** | http://localhost:9000 | Browse topics, messages, consumer groups |
| **Vision MJPEG** | http://localhost:8001/video | Raw annotated video stream |

---

## Project Structure

```
equipment-utilization/
├── config.py                    ← Single shared config (pydantic-settings)
├── _path_setup.py               ← Shared import helper (copied to each service)
├── requirements.txt             ← Single global requirements file
├── docker-compose.yml
├── .env                         ← Your local config (not committed)
├── .env.example                 ← Template
├── data/
│   └── input_video.mp4          ← Your video goes here
├── services/
│   ├── vision/
│   │   ├── main.py              ← Video loop + MJPEG server
│   │   ├── detector.py          ← 3 backends: Roboflow / YOLOv8 / Mock
│   │   ├── tracker.py           ← Re-ID (IoU + appearance embedding)
│   │   ├── motion_analyzer.py   ← Dual-zone optical flow + hysteresis
│   │   ├── kafka_producer.py    ← Publishes to Kafka
│   │   └── Dockerfile
│   ├── analytics/
│   │   ├── main.py              ← Kafka consumer + publisher
│   │   ├── time_tracker.py      ← Active/idle time accumulation
│   │   ├── kafka_consumer.py    ← Reusable consumer wrapper
│   │   └── Dockerfile
│   ├── db/
│   │   ├── main.py              ← Async Kafka consumer → DB writer
│   │   ├── writer.py            ← Batch async writer (SQLAlchemy)
│   │   ├── models.py            ← ORM models
│   │   ├── migrations/init.sql  ← TimescaleDB schema + hypertables
│   │   └── Dockerfile
│   └── api/
│       ├── main.py              ← FastAPI app + WebSocket + video proxy
│       ├── routes.py            ← REST endpoints
│       ├── ws_relay.py          ← Kafka → WebSocket bridge
│       └── Dockerfile
└── ui/
    ├── src/
    │   ├── App.jsx              ← Split-panel layout
    │   ├── components/
    │   │   ├── VideoFeed.jsx    ← LEFT: MJPEG stream
    │   │   ├── Dashboard.jsx    ← RIGHT: charts + metrics
    │   │   └── EquipmentCard.jsx
    │   └── hooks/
    │       └── useWebSocket.js  ← Live WebSocket data hook
    ├── package.json
    ├── nginx.conf
    └── Dockerfile
```

---

## Troubleshooting


1. Start Docker infrastructure (one terminal):

powershell
cd <project-root>
docker-compose up -d timescaledb kafka zookeeper kafdrop
2. Start services (separate terminals):

Terminal A — Vision:

powershell
cd <project-root>\services\vision
python main.py
Terminal B — Analytics:

powershell
cd <project-root>\services\analytics
python main.py
Terminal C — DB Writer:

powershell
cd <project-root>\services\db
python main.py
Terminal D — API:

powershell
cd <project-root>\services\api
uvicorn main:app --reload --port 8000
Terminal E — UI:

powershell
cd <project-root>\ui
npm start
3. Open browser: http://localhost:3000