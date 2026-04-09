"""
config.py — Shared settings (single source of truth)

Lives at project ROOT. All services import it via _path_setup.
Searches for .env file starting from this file's directory upwards,
so it works regardless of which directory the service is run from.
"""
import os
from pydantic import Field
from pydantic_settings import BaseSettings

# Resolve .env path relative to THIS file (project root), not the CWD.
# This ensures `python services/vision/main.py` and `cd services/vision && python main.py`
# both find the root .env correctly.
_ROOT = os.path.dirname(os.path.abspath(__file__))
_ENV_FILE = os.path.join(_ROOT, ".env")


class Settings(BaseSettings):
    # Detection
    detection_backend: str = Field("roboflow", env="DETECTION_BACKEND")
    roboflow_api_key: str = Field("", env="ROBOFLOW_API_KEY")
    roboflow_model_endpoint: str = Field(
        "https://serverless.roboflow.com/acid-dataset/2",
        env="ROBOFLOW_MODEL_ENDPOINT",
    )
    yolo_model_path: str = Field("yolov8n.pt", env="YOLO_MODEL_PATH")
    yolo_segmentation_model_path: str = Field("", env="YOLO_SEGMENTATION_MODEL_PATH")

    # Video
    video_path: str = Field("../../data/input_video.mp4", env="VIDEO_PATH")
    infer_every_n_frames: int = Field(15, env="INFER_EVERY_N_FRAMES")

    # Motion
    flow_threshold: float = Field(2.0, env="FLOW_THRESHOLD")
    idle_confirm_frames: int = Field(8, env="IDLE_CONFIRM_FRAMES")

    # Kafka
    kafka_bootstrap_servers: str = Field("localhost:29092", env="KAFKA_BOOTSTRAP_SERVERS")
    kafka_topic_detections: str = Field("equipment.detections")
    kafka_topic_events: str = Field("equipment.events")
    kafka_topic_analytics: str = Field("equipment.analytics")

    # Database
    database_url: str = Field(
        "postgresql+asyncpg://equipuser:equippass@localhost:5433/equipdb",
        env="DATABASE_URL",
    )

    model_config = {
        "env_file": _ENV_FILE,
        "env_file_encoding": "utf-8",
        "extra": "ignore",
    }


settings = Settings()
