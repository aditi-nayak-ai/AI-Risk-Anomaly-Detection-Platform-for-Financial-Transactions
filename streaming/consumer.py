
import json
import logging
import signal
import threading

from kafka import KafkaConsumer
from kafka.errors import KafkaError
from kafka.structs import OffsetAndMetadata, TopicPartition

from streaming.config import (
    KAFKA_BOOTSTRAP_SERVERS,
    TOPIC_NAME,
    GROUP_ID,
)
from api.predict import predict_and_store
from db.database import initialize_database


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)

stop_event = threading.Event()


def handle_shutdown(signum, frame):
    logger.info("Shutdown signal received.")
    stop_event.set()


def main():
    signal.signal(signal.SIGINT, handle_shutdown)
    signal.signal(signal.SIGTERM, handle_shutdown)

    consumer = None

    try:
        # Ensure database schema is ready before consuming messages.
        initialize_database()
        logger.info("Database initialization completed.")

        consumer = KafkaConsumer(
            TOPIC_NAME,
            bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
            group_id=GROUP_ID,
            value_deserializer=lambda value: json.loads(
                value.decode("utf-8")
            ),
            auto_offset_reset="earliest",
            enable_auto_commit=False,
        )

        logger.info(
            "Kafka consumer started | topic=%s | group=%s",
            TOPIC_NAME,
            GROUP_ID,
        )

        while not stop_event.is_set():
            records = consumer.poll(timeout_ms=1000)

            for partition, messages in records.items():
                for message in messages:

                    if stop_event.is_set():
                        break

                    try:
                        transaction = message.value

                        result = predict_and_store(transaction)

                        topic_partition = TopicPartition(
                            message.topic,
                            message.partition,
                        )

                        consumer.commit(
                            offsets={
                                topic_partition: OffsetAndMetadata(
                                    message.offset + 1,
                                    "",
                                )
                            }
                        )

                        logger.info(
                            "Transaction processed and offset committed | "
                            "partition=%s | offset=%s | result=%s",
                            message.partition,
                            message.offset,
                            result,
                        )

                    except Exception:
                        logger.exception(
                            "Transaction processing or offset commit failed. "
                            "Message may be processed again."
                        )
                        stop_event.set()
                        break

                if stop_event.is_set():
                    break

    except KafkaError:
        logger.exception("Kafka connection or consumer error.")

    except Exception:
        logger.exception("Unexpected consumer error.")

    finally:
        if consumer is not None:
            consumer.close()

        logger.info("Kafka consumer stopped.")


if __name__ == "__main__":
    main()
