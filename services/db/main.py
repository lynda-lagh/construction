"""
main.py — DB Writer Service

Consumes: equipment.detections, equipment.events, equipment.analytics
Writes to TimescaleDB in async batches.
"""
import asyncio
import json
import os
import sys

# Add project root to sys.path so we can import _path_setup
_root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
if _root not in sys.path:
    sys.path.insert(0, _root)

import _path_setup  # noqa: F401 — adds project root to sys.path

from confluent_kafka import Consumer, KafkaError
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential

from config import settings
from writer import DBWriter


@retry(stop=stop_after_attempt(15), wait=wait_exponential(min=2, max=15))
def make_consumer() -> Consumer:
    c = Consumer({
        "bootstrap.servers": settings.kafka_bootstrap_servers,
        "group.id": "db-writer-service",
        "auto.offset.reset": "latest",
        "enable.auto.commit": True,
    })
    c.subscribe([
        settings.kafka_topic_detections,
        settings.kafka_topic_events,
        settings.kafka_topic_analytics,
    ])
    logger.info("DB writer consumer connected")
    return c


async def consume_loop(writer: DBWriter, consumer: Consumer):
    loop = asyncio.get_event_loop()
    while True:
        # poll is blocking — run in executor to not block async loop
        msg = await loop.run_in_executor(None, lambda: consumer.poll(0.5))
        if msg is None:
            continue
        if msg.error():
            if msg.error().code() != KafkaError._PARTITION_EOF:
                logger.error(f"Kafka error: {msg.error()}")
            continue

        try:
            data = json.loads(msg.value().decode("utf-8"))
            topic = msg.topic()

            if topic == settings.kafka_topic_detections:
                await writer.queue_detection(data)
            elif topic == settings.kafka_topic_events:
                await writer.queue_event(data)
            elif topic == settings.kafka_topic_analytics:
                await writer.queue_session_update(data)
        except Exception as e:
            logger.error(f"Error processing message: {e}")


async def main():
    logger.info("DB Writer Service starting...")
    writer = DBWriter()
    await writer.init()

    consumer = make_consumer()

    # Run consume loop and periodic flush concurrently
    await asyncio.gather(
        consume_loop(writer, consumer),
        writer.periodic_flush(),
    )


if __name__ == "__main__":
    asyncio.run(main())
