"""
kafka_consumer.py — Reusable Kafka consumer with retry logic
"""
import json
from typing import Callable

from confluent_kafka import Consumer, KafkaError, KafkaException
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential

from config import settings


class KafkaConsumer:
    def __init__(self, group_id: str, topics: list[str]):
        self._group_id = group_id
        self._topics = topics
        self._consumer = self._connect()

    @retry(stop=stop_after_attempt(15), wait=wait_exponential(min=2, max=15))
    def _connect(self) -> Consumer:
        consumer = Consumer({
            "bootstrap.servers": settings.kafka_bootstrap_servers,
            "group.id": self._group_id,
            "auto.offset.reset": "latest",
            "enable.auto.commit": True,
        })
        consumer.subscribe(self._topics)
        logger.info(f"Kafka consumer connected | group={self._group_id} | topics={self._topics}")
        return consumer

    def consume(self, handler: Callable[[dict], None], timeout: float = 1.0):
        """Blocking consume loop. Calls handler(message_dict) for each message."""
        logger.info("Starting consume loop...")
        try:
            while True:
                msg = self._consumer.poll(timeout)
                if msg is None:
                    continue
                if msg.error():
                    if msg.error().code() == KafkaError._PARTITION_EOF:
                        continue
                    raise KafkaException(msg.error())
                try:
                    data = json.loads(msg.value().decode("utf-8"))
                    handler(data)
                except json.JSONDecodeError as e:
                    logger.warning(f"JSON decode error: {e}")
                except Exception as e:
                    logger.error(f"Handler error: {e}")
        finally:
            self._consumer.close()
