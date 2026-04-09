# Setup & Run Commands — Equipment Utilization System

> **Note:** Replace `<project-root>` with your actual project path (e.g., `C:\Users\YourName\Downloads\project` on Windows or `~/project` on Linux/Mac)

## Quick Start (Docker - Recommended for Submission)

### Start All Services (One Command)
```bash
cd <project-root>
docker-compose up --build
```

### Start Only Infrastructure (Development Mode)
```bash
cd <project-root>
docker-compose up zookeeper kafka timescaledb
```

---

## Development Mode (Local Python Services)

Run each service in a separate terminal:

### Terminal 1 — Infrastructure (Docker)
```powershell
cd <project-root>
docker-compose up zookeeper kafka timescaledb kafdrop
```

### Terminal 2 — Vision Service
```powershell
cd <project-root>\services\vision
python main.py
```

### Terminal 3 — Analytics Service
```powershell
cd <project-root>\services\analytics
python main.py
```

### Terminal 4 — DB Writer Service
```powershell
cd <project-root>\services\db
python main.py
```

### Terminal 5 — API Service
```powershell
cd <project-root>\services\api
uvicorn main:app --reload --port 8000
```

### Terminal 6 — UI
```powershell
cd <project-root>\ui
npm start
```

### Open Browser

| Service | URL |
|---------|-----|
| React UI (Dashboard) | http://localhost:3000 |
| FastAPI Swagger Docs | http://localhost:8000/docs |
| FastAPI ReDoc | http://localhost:8000/redoc |
| Kafka UI (Kafdrop) | http://localhost:9000 |
| Vision MJPEG Stream | http://localhost:8001/video |
| API Health Check | http://localhost:8000/health |

---

## Verification Commands

### Check Kafka Topics
```bash
docker exec -it project-kafka-1 kafka-topics --bootstrap-server localhost:9092 --list
```

### Check Database
```bash
docker exec -it project-timescaledb-1 psql -U equipuser -d equipdb -c "SELECT * FROM equipment_utilization;"
```

### Check Vision Service (MJPEG Stream)
```
http://localhost:8001/video
```

### Check API Health
```
curl http://localhost:8000/health
```

### Browse Kafka Topics (Kafdrop)
```
http://localhost:9000
```
Topics: `equipment.detections`, `equipment.analytics`, `equipment.events`

---

## Shutdown Commands

### Stop All Docker Services
```bash
cd <project-root>
docker-compose down
```

### Stop with Volume Removal (Clean Database)
```bash
cd <project-root>
docker-compose down -v
```

### Stop Local Python Services
Press `Ctrl+C` in each terminal window.

---

## Environment Setup (First Time)

### 1. Create Python Virtual Environment
```powershell
cd <project-root>
python -m venv eaglos
eaglos\Scripts\activate
pip install -r requirements.txt
```

### 2. Install UI Dependencies
```powershell
cd <project-root>\ui
npm install
```

### 3. Copy Environment File
```powershell
cd <project-root>
copy .env.example .env
# Edit .env with your settings
```

---

## Complete Run Sequence (Development)

Execute in this exact order:

```powershell
# Step 1: Start Infrastructure (Terminal 1)
cd <project-root>
docker-compose up zookeeper kafka timescaledb

# Step 2: Wait 30 seconds for Kafka to be ready

# Step 3: Start Vision (Terminal 2)
cd <project-root>\services\vision
python main.py

# Step 4: Start Analytics (Terminal 3)
cd <project-root>\services\analytics
python main.py

# Step 5: Start DB Writer (Terminal 4)
cd <project-root>\services\db
python main.py

# Step 6: Start API (Terminal 5)
cd <project-root>\services\api
uvicorn main:app --reload --port 8000

# Step 7: Start UI (Terminal 6)
cd <project-root>\ui
npm start

# Step 8: Open Browser
start http://localhost:3000
```

---

## Demo Recording Commands

### Record with Windows Game Bar
```powershell
# Press Win + Alt + R to start recording
# Press Win + Alt + R to stop
# Video saved to: C:\Users\<your-username>\Videos\Captures\
```

### Record with OBS Studio (Advanced)
1. Download OBS Studio
2. Add "Display Capture" source
3. Set output to MP4 or GIF
4. Record 2-3 minutes of system running

---

## Troubleshooting Commands

### Reset Everything (Nuclear Option)
```powershell
cd <project-root>
docker-compose down -v
# Remove and recreate virtual environment
rmdir /s /q eaglos
python -m venv eaglos
eaglos\Scripts\activate
pip install -r requirements.txt
cd ui
npm install
```

### Check Port Usage
```powershell
# Check if ports are in use
netstat -ano | findstr :8000
netstat -ano | findstr :3000
netstat -ano | findstr :5433
netstat -ano | findstr :29092
```

### Kill Process on Port
```powershell
# Find PID
netstat -ano | findstr :8000
# Kill process
taskkill /PID <PID> /F
```

### View Kafka Messages
```bash
docker exec -it project-kafka-1 kafka-console-consumer --bootstrap-server localhost:9092 --topic equipment.detections --from-beginning
```

---

## Summary for Submission

**For graders, the ONLY command needed:**
```bash
docker-compose up --build
```

Then open: http://localhost:3000
