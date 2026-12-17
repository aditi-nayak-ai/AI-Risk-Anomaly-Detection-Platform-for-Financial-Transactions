
import json
import logging
import random
import signal
import time
from uuid import uuid4
from datetime import datetime, timezone

from kafka import KafkaProducer
from kafka.errors import KafkaError

from streaming.config import KAFKA_BOOTSTRAP_SERVERS, TOPIC_NAME


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)

running = True


def stop_producer(signum, frame):
    global running
    logger.info("Shutdown signal received.")
    running = False


def generate_transaction():
    return {
        "event_id": str(uuid4()),
        "user_id": random.randint(100, 110),
        "amount": round(random.uniform(100, 100000), 2),
        "merchant": random.choice(
            ["Amazon", "Flipkart", "CryptoX", "Walmart"]
        ),
        "country": random.choice(["IN", "SG", "AE", "US"]),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def create_producer():
    return KafkaProducer(
        bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
        value_serializer=lambda value: json.dumps(value).encode("utf-8"),
        acks="all",
        retries=5,
        max_in_flight_requests_per_connection=1,
    )


def main():
    global running

    signal.signal(signal.SIGINT, stop_producer)
    signal.signal(signal.SIGTERM, stop_producer)

    producer = None

    try:
        producer = create_producer()
        logger.info("Connected to Kafka at %s", KAFKA_BOOTSTRAP_SERVERS)

        while running:
            transaction = generate_transaction()

            try:
                future = producer.send(TOPIC_NAME, value=transaction)
                metadata = future.get(timeout=10)

                logger.info(
                    "Transaction delivered | topic=%s | partition=%s | offset=%s",
                    metadata.topic,
                    metadata.partition,
                    metadata.offset,
                )

            except KafkaError:
                logger.exception("Transaction delivery failed.")

            time.sleep(1)

    except Exception:
        logger.exception("Kafka producer encountered an error.")

    finally:
        if producer is not None:
            producer.flush(timeout=10)
            producer.close(timeout=10)

        logger.info("Kafka producer stopped.")


if __name__ == "__main__":
    main()
