import os

KAFKA_BOOTSTRAP_SERVERS = os.getenv(
    "KAFKA_BOOTSTRAP_SERVERS",
    "localhost:9092",
)

TOPIC_NAME = os.getenv(
    "KAFKA_TOPIC",
    "transactions",
)

GROUP_ID = os.getenv(
    "KAFKA_GROUP_ID",
    "transaction-anomaly-detector",
)