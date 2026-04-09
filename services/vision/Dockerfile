FROM python:3.11-slim

WORKDIR /app

# System deps for OpenCV headless
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libsm6 libxext6 libxrender-dev libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install from single global requirements file (build context is project root)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY services/vision/ .

CMD ["python", "main.py"]
