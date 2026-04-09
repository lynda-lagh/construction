"""
kafka_producer.py — Kafka producer wrapper with retry logic
"""
import json
from typing import Any, Dict

from confluent_kafka import Producer
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential

from config import settings


class KafkaProducer:
    def __init__(self):
        self._producer: Producer = self._connect()

    @retry(stop=stop_after_attempt(10), wait=wait_exponential(min=1, max=10))
    def _connect(self) -> Producer:
        producer = Producer({"bootstrap.servers": settings.kafka_bootstrap_servers})
        logger.info(f"Kafka producer connected: {settings.kafka_bootstrap_servers}")
        return producer

    def send(self, topic: str, message: Dict[str, Any], key: str = None):
        try:
            self._producer.produce(
                topic=topic,
                value=json.dumps(message).encode("utf-8"),
                key=key.encode("utf-8") if key else None,
                callback=self._delivery_report,
            )
            self._producer.poll(0)
        except Exception as e:
            logger.error(f"Kafka send error on {topic}: {e}")

    def flush(self):
        self._producer.flush()

    @staticmethod
    def _delivery_report(err, msg):
        if err:
            logger.warning(f"Kafka delivery failed: {err}")
