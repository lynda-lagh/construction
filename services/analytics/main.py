"""
main.py — Analytics Service

Consumes: equipment.detections
Produces: equipment.analytics (summary published every 2s per track)
"""
import os
import sys

# Add project root to sys.path so we can import _path_setup
_root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
if _root not in sys.path:
    sys.path.insert(0, _root)

import _path_setup  # noqa: F401 — adds project root to sys.path
import json
from confluent_kafka import Producer
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential

from config import settings
from kafka_consumer import KafkaConsumer
from time_tracker import TimeTracker


class AnalyticsService:
    def __init__(self):
        self.tracker = TimeTracker()
        self.consumer = KafkaConsumer(
            group_id="analytics-service",
            topics=[settings.kafka_topic_detections],
        )
        self.producer = self._connect_producer()

    @retry(stop=stop_after_attempt(10), wait=wait_exponential(min=1, max=8))
    def _connect_producer(self) -> Producer:
        p = Producer({"bootstrap.servers": settings.kafka_bootstrap_servers})
        logger.info("Analytics producer connected")
        return p

    def _publish(self, msg: dict):
        self.producer.produce(
            topic=settings.kafka_topic_analytics,
            value=json.dumps(msg).encode("utf-8"),
            key=msg["track_id"].encode("utf-8"),
        )
        self.producer.poll(0)

    def handle_detection(self, msg: dict):
        analytics_msgs = self.tracker.process(msg)
        for analytics in analytics_msgs:
            self._publish(analytics)
            # Handle both old and new message formats
            time_stats = analytics.get("time_analytics", {})
            active = time_stats.get("total_active_seconds", analytics.get("active_seconds", 0))
            idle = time_stats.get("total_idle_seconds", analytics.get("idle_seconds", 0))
            util = time_stats.get("utilization_percent", analytics.get("utilization_pct", 0))
            logger.debug(
                f"{analytics['track_id']} | "
                f"active={active:.0f}s "
                f"idle={idle:.0f}s "
                f"util={util:.1f}%"
            )

    def run(self):
        logger.info("Analytics Service started")
        self.consumer.consume(self.handle_detection)


if __name__ == "__main__":
    AnalyticsService().run()
